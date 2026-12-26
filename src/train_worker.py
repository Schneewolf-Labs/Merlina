#!/usr/bin/env python
"""
Standalone training worker for distributed (multi-GPU) training.

Launched via:
    accelerate launch --num_processes N --mixed_precision bf16 \
        src/train_worker.py --config-path /tmp/config.json --job-id job_123 \
        --progress-file /tmp/progress.jsonl --db-path ./data/jobs.db

This script is the entry point for each DDP process spawned by accelerate.
Only rank 0 writes progress updates to the progress file and SQLite DB.
"""

import argparse
import json
import os
import sys
import gc
import signal
import logging
import time
from pathlib import Path

# Ensure project root is on sys.path
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch

try:
    import wandb
except ImportError:
    wandb = None

from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

try:
    from transformers import AutoModelForImageTextToText as AutoModelForVLM
except ImportError:
    try:
        from transformers import AutoModelForVision2Seq as AutoModelForVLM
    except ImportError:
        AutoModelForVLM = None

from peft import LoraConfig
from grimoire import GrimoireTrainer, TrainingConfig as GrimoireTrainingConfig, TrainerCallback
from grimoire.losses import SFTLoss, ORPOLoss, DPOLoss, SimPOLoss, CPOLoss, IPOLoss, KTOLoss
from src.prompt_budget import (
    budget_splits, record_reports, tokenize_sft_row, tokenize_preference_row, tokenize_kto_row,
)

from dataset_handlers import (
    DatasetPipeline,
    HuggingFaceLoader,
    LocalFileLoader,
    UploadedDatasetLoader,
    formatter_options,
    get_formatter,
)
from dataset_handlers.formatters import get_chat_template_for_format
from dataset_handlers.factory import create_loader_from_config

from src.job_manager import JobManager
from src.model_refs import is_store_ref, resolve_model_ref, restore_adapter_base_ref
from src.model_families import (
    attach_chat_encoder,
    build_model_load_kwargs,
    has_chat_encoder,
    resolve_target_modules,
)
from src.trainer_metrics import NonFiniteLossGuard, extract_extra_metrics, finite_or_none
from src.model_card import generate_wandb_run_name
from src.utils import (
    apply_weight_overlay,
    build_grimoire_config,
    configure_cuda_sdpa_backends,
    copy_aux_tokenizer_files,
    patch_transformers_moe_device_strategies,
    fix_vlm_state_dict_on_disk,
)
from src.checkpoint_policy import (
    resolve_save_steps,
    epoch_end_saves,
    describe as describe_save_steps,
)

logger = logging.getLogger(__name__)

# VLM architecture detection patterns
_VLM_ARCH_PATTERNS = ['ForConditionalGeneration', 'ForVision', 'ImageText']

# Flag set by SIGTERM handler for graceful stop
_stop_requested = False


def _detect_is_vlm(model_name: str) -> bool:
    """Detect if a model is a VLM by checking its config for vision components."""
    try:
        auto_config = AutoConfig.from_pretrained(resolve_model_ref(model_name), trust_remote_code=True)
        if hasattr(auto_config, 'vision_config') or hasattr(auto_config, 'visual'):
            return True
        architectures = getattr(auto_config, 'architectures', []) or []
        if architectures:
            arch = architectures[0]
            if any(p in arch for p in _VLM_ARCH_PATTERNS):
                return True
    except Exception as e:
        logger.debug(f"Could not auto-detect model type for {model_name}: {e}")
    return False


def _build_fsdp_meta_skeleton(
    auto_model_cls,
    model_path: str,
    *,
    torch_dtype,
    attn_implementation: str,
):
    """Build a zero-RAM ``meta``-device model skeleton for non-zero FSDP ranks.

    Transformers >= 5.x's refactored ``from_pretrained()`` materializes full
    weights on every rank even when ``FSDP_CPU_RAM_EFFICIENT_LOADING=true``.
    Using ``accelerate.init_empty_weights()`` keeps all parameters on ``meta``
    (0 bytes of CPU RAM) while keeping small non-persistent buffers (e.g. RoPE
    ``inv_freq``) on CPU. ``FSDP(..., sync_module_states=True)`` then
    broadcasts rank 0's loaded weights (and any weight overlay) to all ranks.

    Returns ``None`` if the checkpoint declares a native ``quantization_config``
    (which must go through ``from_pretrained`` quantization hooks).
    """
    from accelerate import init_empty_weights

    auto_cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    if getattr(auto_cfg, "quantization_config", None) is not None:
        return None
    with init_empty_weights():
        model = auto_model_cls.from_config(
            auto_cfg,
            dtype=torch_dtype,
            attn_implementation=attn_implementation,
            trust_remote_code=True,
        )
    if hasattr(model, "tie_weights"):
        model.tie_weights()
    dtype_plan = model._get_dtype_plan(torch_dtype) if hasattr(model, "_get_dtype_plan") else {}
    if dtype_plan:
        for mod_name, mod in model.named_modules():
            if any(pat in mod_name for pat in dtype_plan):
                mod.to(dtype=torch.float32)
    return model


def _get_auto_model_class(model_name: str, model_type: str = "auto"):
    """Return the appropriate AutoModel class for loading."""
    if model_type == "vlm":
        is_vlm = True
    elif model_type == "causal_lm":
        is_vlm = False
    else:
        is_vlm = _detect_is_vlm(model_name)

    if is_vlm:
        if AutoModelForVLM is None:
            raise ImportError("No VLM auto-model class found in your transformers version.")
        logger.info("Model type: VLM — using %s", getattr(AutoModelForVLM, '__name__', 'AutoModelForVLM'))
        return AutoModelForVLM, True
    else:
        logger.info("Model type: Causal LM — using AutoModelForCausalLM")
        return AutoModelForCausalLM, False


def _matches_freeze_patterns(name: str, patterns) -> bool:
    """Return True if parameter ``name`` matches any freeze pattern.

    Uses the same semantics as ``GrimoireTrainer._apply_freeze_modules``:
    glob patterns (``*``, ``?``, ``[``) use ``fnmatchcase``, plain strings use
    substring matching.
    """
    if not patterns:
        return False
    import fnmatch

    return any(
        fnmatch.fnmatchcase(name, pat)
        if any(ch in pat for ch in "*?[")
        else (pat in name)
        for pat in patterns
    )


def _pick_cpu_offload_dir(required_bytes: int) -> str | None:
    """Choose a writable local directory with enough free space for an offload file."""
    import shutil
    import tempfile

    margin = 2 * 1024**3 if required_bytes >= 1024**3 else 64 * 1024**2
    candidates = [
        os.environ.get("TMPDIR"),
        tempfile.gettempdir(),
        "/tmp",
        "/workspace",
        os.getcwd(),
    ]
    seen = set()
    best_dir = None
    best_free = -1
    for cand in candidates:
        if not cand:
            continue
        norm = os.path.realpath(cand)
        if norm in seen or not os.path.isdir(norm) or not os.access(norm, os.W_OK):
            continue
        seen.add(norm)
        try:
            free = shutil.disk_usage(norm).free
        except OSError:
            continue
        if free >= required_bytes + margin and free > best_free:
            best_dir = norm
            best_free = free
    return best_dir


def _offload_frozen_cpu_embeddings_for_fsdp(
    model,
    *,
    job_id: str,
    global_rank: int,
    freeze_modules=None,
    use_lora: bool = False,
    modules_to_save=None,
):
    """Keep frozen oversized CPU-capable embeddings (e.g. Qwen4 PLE n-gram tables)
    resident in shared CPU memory instead of sharding/all-gathering them on GPU.

    ``Qwen4MoeTextNGramEmbedding.forward()`` explicitly runs ``self.ngram_embedding``
    on ``self.ngram_embedding.weight.device`` and transfers only the small looked-up
    activations back to GPU. Keeping a frozen 38 GiB n-gram table out of FSDP saves
    ~48 GiB/GPU of sharded + all-gather VRAM and avoids CUDA allocator thrashing.

    To avoid multiplying host RAM by ``world_size``, rank 0 writes the tensor once to
    a local file, drops its private copy, and every rank maps the same shared
    page-cache backing via ``torch.UntypedStorage.from_file(..., shared=True)``.

    Returns ``(offloaded_modules, temp_files)``.
    """
    import torch.distributed as dist

    targets = []
    save_mods = set(modules_to_save or [])
    for mod_name, mod in model.named_modules():
        if type(mod).__name__ != "Qwen4MoeTextNGramEmbedding":
            continue
        emb = getattr(mod, "ngram_embedding", None)
        if not isinstance(emb, torch.nn.Embedding):
            continue
        param_name = f"{mod_name}.ngram_embedding.weight"
        lora_frozen = use_lora and not any(
            s in param_name for s in save_mods
        )
        is_frozen = (
            not emb.weight.requires_grad
            or _matches_freeze_patterns(param_name, freeze_modules)
            or lora_frozen
        )
        if is_frozen:
            targets.append((param_name, emb))

    if not targets:
        return [], []

    targets.sort(key=lambda item: item[0])

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", world_size))
    if world_size > 1 and local_world_size != world_size:
        logger.warning(
            "Skipping shared-file CPU embedding offload on multi-node FSDP "
            "(WORLD_SIZE=%d != LOCAL_WORLD_SIZE=%d)",
            world_size,
            local_world_size,
        )
        return [], []

    is_dist = dist.is_available() and dist.is_initialized()
    offloaded_modules = []
    temp_files = []

    for idx, (param_name, emb) in enumerate(targets):
        shape = tuple(emb.weight.shape)
        dtype = emb.weight.dtype
        nbytes = emb.weight.numel() * emb.weight.element_size()

        path = None
        if global_rank == 0:
            if emb.weight.device.type == "meta":
                logger.warning(
                    "Cannot CPU-offload %s: weight is on meta device on rank 0",
                    param_name,
                )
            else:
                out_dir = _pick_cpu_offload_dir(nbytes)
                if out_dir is None:
                    logger.warning(
                        "Skipping CPU offload for %s (%.2f GiB): insufficient free disk space",
                        param_name,
                        nbytes / (1024**3),
                    )
                else:
                    safe_job = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(job_id))
                    path = os.path.join(out_dir, f"merlina_fsdp_cpu_offload_{safe_job}_{idx}.bin")
                    t0 = time.monotonic()
                    w_bytes = emb.weight.detach().contiguous().cpu().view(torch.uint8).reshape(-1)
                    chunk = 64 * 1024 * 1024
                    with open(path, "wb") as f:
                        for off in range(0, w_bytes.numel(), chunk):
                            f.write(memoryview(w_bytes[off : off + chunk].numpy()))
                    del w_bytes
                    # Release rank 0's private copy before mapping the shared backing
                    emb.weight = torch.nn.Parameter(
                        torch.empty(0, dtype=dtype), requires_grad=False
                    )
                    gc.collect()
                    logger.info(
                        "Wrote frozen CPU-offloaded embedding %s (%.2f GiB) to %s in %.1fs",
                        param_name,
                        nbytes / (1024**3),
                        path,
                        time.monotonic() - t0,
                    )

        if is_dist:
            path_box = [path]
            dist.broadcast_object_list(path_box, src=0)
            path = path_box[0]

        if path is None:
            continue

        storage = torch.UntypedStorage.from_file(path, shared=True, nbytes=nbytes)
        shared_tensor = torch.empty(0, dtype=dtype).set_(storage, 0, shape)
        emb.weight = torch.nn.Parameter(shared_tensor, requires_grad=False)
        offloaded_modules.append(emb)
        temp_files.append(path)

    if is_dist and offloaded_modules:
        dist.barrier()

    if global_rank == 0 and offloaded_modules:
        total_gib = sum(
            m.weight.numel() * m.weight.element_size() for m in offloaded_modules
        ) / (1024**3)
        logger.info(
            "FSDP CPU embedding offload active for %d module(s) (%.2f GiB kept in shared CPU RAM)",
            len(offloaded_modules),
            total_gib,
        )

    return offloaded_modules, temp_files


def _configure_fsdp_cpu_offload_plugin(
    offloaded_modules,
    *,
    mixed_precision: str,
    gradient_accumulation_steps: int,
):
    """Attach CPU-offloaded modules to Accelerate's singleton FSDP plugin.

    Sets ``fsdp_plugin.ignored_modules`` so FSDP excludes the offloaded
    embeddings from sharding/all-gather/device placement, and wraps
    ``fsdp_plugin.param_init_fn`` so child FSDP wrappers (which receive
    ``ignored_states=ignored_params`` rather than ``ignored_modules`` in
    PyTorch FSDP) do not call ``to_empty(device=cuda)`` on them on non-zero
    ranks when ``cpu_ram_efficient_loading=True``.
    """
    if not offloaded_modules:
        return None
    from accelerate import Accelerator

    accel = Accelerator(
        mixed_precision=mixed_precision,
        gradient_accumulation_steps=gradient_accumulation_steps,
    )
    fsdp_plugin = getattr(accel.state, "fsdp_plugin", None)
    if fsdp_plugin is None:
        return None

    existing = list(fsdp_plugin.ignored_modules or []) if not isinstance(fsdp_plugin.ignored_modules, str) else []
    fsdp_plugin.ignored_modules = existing + list(offloaded_modules)

    orig_param_init_fn = getattr(fsdp_plugin, "param_init_fn", None)
    if orig_param_init_fn is not None:
        protected = {sub for mod in offloaded_modules for sub in mod.modules()}

        def _preserve_cpu_offload_param_init(
            module,
            _orig=orig_param_init_fn,
            _protected=protected,
        ):
            if module in _protected:
                return module
            return _orig(module)

        fsdp_plugin.param_init_fn = _preserve_cpu_offload_param_init

    return fsdp_plugin


def _cleanup_offload_files(temp_files, *, is_main: bool) -> None:
    """Remove temporary shared-mmap offload files on rank 0 (best-effort)."""
    if not is_main or not temp_files:
        return
    for path in list(temp_files):
        try:
            if path and os.path.exists(path):
                os.unlink(path)
                logger.info("Removed temporary FSDP CPU offload file: %s", path)
        except OSError as exc:
            logger.warning("Could not remove temporary offload file %s: %s", path, exc)
    temp_files.clear()


def _cleanup_training_resources(model, trainer):
    """Clean up training resources to free GPU memory."""
    try:
        if trainer is not None:
            del trainer
        if model is not None:
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _do_hub_upload(config, final_output_dir: str, training_mode: str, job_id: str, job_manager, was_stopped: bool = False):
    """Upload model to HuggingFace Hub (subprocess version, no WebSocket)."""
    from huggingface_hub import HfApi
    from peft import PeftModel
    from src.model_card import generate_model_readme, upload_model_readme, upload_config_image
    from src.hf_namespaces import resolve_hub_repo_id

    api = HfApi()
    target_repo_id = resolve_hub_repo_id(
        config.output_name, getattr(config, "hf_namespace", None)
    )
    repo_url = api.create_repo(
        repo_id=target_repo_id,
        token=config.hf_token,
        private=config.hf_hub_private,
        exist_ok=True,
    )
    # create_repo() resolves a bare name against the token's account, but
    # upload_folder() does not — always upload to the fully-qualified id it
    # hands back, or the upload 404s under an org namespace.
    full_repo_id = getattr(repo_url, "repo_id", None) or target_repo_id
    logger.info(f"Repository ready: {full_repo_id}")

    if config.use_lora and config.merge_lora_before_upload:
        try:
            logger.info("Merging LoRA adapter with base model on CPU...")
            base_path = resolve_model_ref(config.base_model)
            auto_cls, _ = _get_auto_model_class(base_path, getattr(config, "model_type", "auto"))
            base = auto_cls.from_pretrained(
                base_path,
                low_cpu_mem_usage=True,
                torch_dtype=torch.bfloat16,
                device_map="cpu",
                trust_remote_code=True,
            )
            merged = PeftModel.from_pretrained(base, final_output_dir, device_map="cpu")
            merged = merged.merge_and_unload()

            # Save locally, fix VLM key issues, then upload
            import tempfile, shutil as _shutil
            _, is_vlm = _get_auto_model_class(base_path, getattr(config, "model_type", "auto"))
            merge_dir = tempfile.mkdtemp(prefix="merlina_merge_")
            merged.save_pretrained(merge_dir)
            tokenizer = AutoTokenizer.from_pretrained(final_output_dir)
            tokenizer.save_pretrained(merge_dir)

            if is_vlm:
                fixed = fix_vlm_state_dict_on_disk(
                    merge_dir,
                    base_model_name=config.base_model,
                    is_vlm=True,
                )
                if fixed:
                    logger.info("VLM state dict issues fixed before upload")

            api.upload_folder(
                folder_path=merge_dir,
                repo_id=full_repo_id,
                token=config.hf_token,
                commit_message=f"Upload merged model ({training_mode})",
            )
            _shutil.rmtree(merge_dir, ignore_errors=True)
            del merged, base
            gc.collect()
        except Exception as e:
            logger.warning(f"CPU merge failed ({e}), uploading adapter only")
            api.upload_folder(
                folder_path=final_output_dir,
                repo_id=full_repo_id,
                token=config.hf_token,
                commit_message=f"Upload LoRA adapter ({training_mode})",
            )
    else:
        api.upload_folder(
            folder_path=final_output_dir,
            repo_id=full_repo_id,
            token=config.hf_token,
            commit_message=f"Upload model ({training_mode})",
        )

    readme_content = generate_model_readme(config, training_mode)
    upload_model_readme(full_repo_id, readme_content, config.hf_token)

    # Optionally publish the shareable config image (QR + PNG metadata).
    # Best-effort and self-gated on config.share_config_image.
    upload_config_image(full_repo_id, config, config.hf_token)

    logger.info(f"Model published at: https://huggingface.co/{full_repo_id}")
    if job_manager:
        final_status = "stopped" if was_stopped else "completed"
        job_manager.update_job(job_id, status=final_status, progress=1.0, output_dir=final_output_dir)


def _do_store_publish(config, final_output_dir: str, training_mode: str, job_id: str, job_manager):
    """publish_to_store for DDP runs (rank 0, inline): merge on CPU first when
    merge_lora_before_upload, then push to models/<name>."""
    import shutil as _shutil
    import tempfile
    from src.store_publish import publish_to_store

    name = getattr(config, "store_model_name", None) or str(config.output_name).rsplit("/", 1)[-1]
    merge_dir = None
    try:
        if config.use_lora and config.merge_lora_before_upload:
            from src.gguf_exporter import merge_lora_to_directory
            merge_dir = tempfile.mkdtemp(prefix="merlina_store_merge_")
            merge_lora_to_directory(config.base_model, Path(final_output_dir), Path(merge_dir),
                                    model_type=getattr(config, "model_type", "auto"))
        result = {"status": "success", **publish_to_store(
            final_output_dir, name, merged_dir=merge_dir, config=config, training_mode=training_mode)}
    except Exception as e:
        logger.error(f"Store publish failed: {e}", exc_info=True)
        result = {"status": "failed", "error": str(e)}
    finally:
        if merge_dir:
            _shutil.rmtree(merge_dir, ignore_errors=True)
    if job_manager:
        try:
            job = job_manager.get_job(job_id)
            metrics = dict(job.metrics or {}) if job else {}
            metrics["store_publish"] = result
            job_manager.update_job(job_id, metrics=metrics)
        except Exception:
            logger.exception("Could not record the store publish result")


def _sigterm_handler(signum, frame):
    """Handle SIGTERM for graceful shutdown."""
    global _stop_requested
    _stop_requested = True
    logger.info("SIGTERM received — will stop after current step")


class FileProgressCallback(TrainerCallback):
    """
    Callback that writes training progress to a JSONL file.

    Only rank 0 should instantiate this callback so that a single
    process writes to the shared progress file.
    """

    def __init__(self, job_id: str, progress_file: str, job_manager: JobManager = None):
        self.job_id = job_id
        self.progress_file = progress_file
        self.job_manager = job_manager

    def _write(self, record: dict):
        """Append a JSON line to the progress file."""
        try:
            with open(self.progress_file, "a") as f:
                f.write(json.dumps(record) + "\n")
        except Exception as e:
            logger.debug(f"Failed to write progress: {e}")

    def on_step_end(self, trainer, step, loss, metrics):
        """Record first-step heartbeat and check for stop requests."""
        if step == 1 and trainer.max_steps:
            progress = min(0.3 + 0.6 * (step / trainer.max_steps), 0.9)
            record = {
                "type": "metrics",
                "current_step": step,
                "total_steps": trainer.max_steps,
                "progress": progress,
            }
            if loss is not None:
                record["loss"] = float(loss)
            self._write(record)
            if self.job_manager:
                update_data = {
                    "current_step": step,
                    "total_steps": trainer.max_steps,
                    "progress": progress,
                }
                if loss is not None:
                    update_data["loss"] = float(loss)
                self.job_manager.update_job(self.job_id, **update_data)

        global _stop_requested
        if _stop_requested:
            logger.info(f"Stop requested for job {self.job_id} — stopping training")
            trainer.request_stop()
            self._write({
                "type": "status",
                "status": "stopping",
                "message": "Stop requested — saving checkpoint...",
            })

        # Also check DB for stop_requested (in case parent updated it)
        if self.job_manager:
            job = self.job_manager.get_job(self.job_id)
            if job and job.stop_requested:
                logger.info(f"Stop requested (via DB) for job {self.job_id}")
                trainer.request_stop()

    def on_log(self, trainer, metrics):
        """Write training metrics."""
        record = {"type": "metrics"}

        if "train/loss" in metrics:
            record["loss"] = float(metrics["train/loss"])
        if "train/learning_rate" in metrics:
            record["learning_rate"] = float(metrics["train/learning_rate"])
        if trainer.global_step:
            record["current_step"] = trainer.global_step
        if trainer.max_steps:
            record["total_steps"] = trainer.max_steps
            record["progress"] = min(0.3 + 0.6 * (trainer.global_step / trainer.max_steps), 0.9)

        gpu_memory = None
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.max_memory_allocated() / (1024**3)
            record["gpu_memory"] = gpu_memory

        # Every other metric the loss function logged (ORPO nll/or loss,
        # preference rewards and margins, ...), so they outlive stdout.
        extra = extract_extra_metrics(metrics)
        if extra:
            record["extra"] = extra

        self._write(record)

        # Also update DB
        if self.job_manager and trainer.global_step:
            update_data = {}
            if "loss" in record:
                update_data["loss"] = record["loss"]
            if "learning_rate" in record:
                update_data["learning_rate"] = record["learning_rate"]
            if "current_step" in record:
                update_data["current_step"] = record["current_step"]
            if "total_steps" in record:
                update_data["total_steps"] = record["total_steps"]
            if "progress" in record:
                update_data["progress"] = record["progress"]
            if update_data:
                self.job_manager.update_job(self.job_id, **update_data)
            if "loss" in record or extra:
                self.job_manager.add_metric(
                    self.job_id,
                    step=trainer.global_step,
                    loss=record.get("loss"),
                    learning_rate=record.get("learning_rate"),
                    gpu_memory_used=gpu_memory,
                    extra=extra or None,
                )

    def on_evaluate(self, trainer, metrics):
        """Write eval metrics."""
        record = {"type": "eval"}
        eval_loss = finite_or_none(metrics.get("eval/loss"))
        extra = extract_extra_metrics(metrics)
        if eval_loss is not None:
            record["eval_loss"] = eval_loss
        if extra:
            record["extra"] = extra
        if eval_loss is None and not extra:
            return
        if trainer.global_step:
            record["current_step"] = trainer.global_step
        self._write(record)
        if self.job_manager:
            if eval_loss is not None:
                self.job_manager.update_job(self.job_id, eval_loss=eval_loss)
            if trainer.global_step:
                self.job_manager.record_eval_metric(
                    self.job_id, step=trainer.global_step,
                    eval_loss=eval_loss, extra=extra or None,
                )


class EvalMemoryTeardownCallback(TrainerCallback):
    """Release the eval pass's CUDA cache back to the shared pool before
    training resumes (worker-side twin of
    src.training_runner.EvalMemoryTeardownCallback — same fix, this is the
    trainer the subprocess path actually runs).

    Eval leaves a multi-GB reserved-but-unallocated gap in the caching
    allocator; on a unified-memory machine (DGX Spark) that gap is host RAM
    the OS can't use, and it's what pushed free RAM under the memory
    guard's soft floor right after eval. Only wired in when the guard is
    active. Unlike FileProgressCallback this is added on *every* DDP rank —
    each process owns its own allocator cache.
    """

    def on_evaluate(self, trainer, metrics):
        from src.memory_guard import reclaim_cuda_cache
        reclaim_cuda_cache(context="post-eval teardown")


class NonFiniteLossGuardCallback(TrainerCallback):
    """Abort training across all ranks after consecutive non-finite loss steps."""

    def __init__(self, max_consecutive: int | None = None):
        self._guard = NonFiniteLossGuard(max_consecutive=max_consecutive)

    def on_step_end(self, trainer, step, loss, metrics):
        self._guard.check(step, loss, distributed=True)


def run_worker(args):
    """Main training logic executed by each DDP process."""
    # Install SIGTERM handler
    signal.signal(signal.SIGTERM, _sigterm_handler)

    # Determine rank early (set by accelerate launch)
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    global_rank = int(os.environ.get("RANK", 0))
    is_main = global_rank == 0

    if is_main:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    else:
        logging.basicConfig(level=logging.WARNING)

    # Load config — wrap in try/except so failures are reported to the
    # progress file (the parent monitor relies on it).
    try:
        with open(args.config_path, "r") as f:
            config_dict = json.load(f)

        # Import TrainingConfig from merlina. This triggers module-level
        # initialization (FastAPI app, DB, etc.) which is harmless in the
        # subprocess context. An alternative is a shared models module, but
        # this keeps the Pydantic model as the single source of truth.
        from merlina import TrainingConfig
        from pydantic import TypeAdapter
        config = TypeAdapter(TrainingConfig).validate_python(config_dict)
    except Exception as e:
        logger.error(f"Failed to load training config: {e}", exc_info=True)
        if is_main:
            # Each report is guarded independently: the progress file may be
            # gone (e.g. parent died and cleaned up) and the DB may be locked
            # — one failing must not stop the other from recording the error.
            try:
                with open(args.progress_file, "a") as f:
                    f.write(json.dumps({"type": "error", "error": f"Config load failed: {e}"}) + "\n")
            except Exception:
                logger.exception("Could not write config-load error to progress file")
            try:
                jm = JobManager(db_path=args.db_path)
                jm.update_job(args.job_id, status="failed", error=str(e))
            except Exception:
                logger.exception("Could not record config-load failure in job DB")
        return

    logger.info(f"Worker started: rank={global_rank}, local_rank={local_rank}")

    # Only rank 0 updates the DB and progress file
    job_manager = None
    run_provenance = None
    if is_main and args.db_path:
        job_manager = JobManager(db_path=args.db_path)
        job_manager.update_job(args.job_id, status="initializing", progress=0.0)
        from src.provenance import collect_provenance, record_job_provenance
        run_provenance = record_job_provenance(
            job_manager, args.job_id, collect_provenance(extra={"runner": "local_worker"})
        )

    # Load uploaded datasets from temp directory (if any)
    uploaded_datasets = {}
    if args.uploaded_datasets_dir and os.path.isdir(args.uploaded_datasets_dir):
        meta_path = os.path.join(args.uploaded_datasets_dir, "meta.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r") as f:
                meta = json.load(f)
            for dataset_id, info in meta.items():
                file_path = os.path.join(args.uploaded_datasets_dir, info["filename"])
                if os.path.exists(file_path):
                    with open(file_path, "rb") as f:
                        content = f.read()
                    uploaded_datasets[dataset_id] = {
                        "content": content,
                        "filename": info["filename"],
                        "size": len(content),
                    }

    model = None
    trainer = None
    offload_temp_files = []

    # Unified-memory protection (DGX Spark / Grace-Blackwell): cap the CUDA
    # allocator and watch free system RAM so a spike fails this rank's job
    # instead of taking the whole machine down. No-op on discrete GPUs.
    from src.memory_guard import TrainingMemoryGuard
    memory_guard = TrainingMemoryGuard(args.job_id)

    try:
        memory_guard.install()
        patch_transformers_moe_device_strategies()
        configure_cuda_sdpa_backends()

        # ---- Model loading ----
        if is_main and job_manager:
            job_manager.update_job(args.job_id, status="loading_model", progress=0.1)

        if config.hf_token:
            os.environ["HF_TOKEN"] = config.hf_token

        # Determine dtype
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
            torch_dtype = torch.bfloat16
        else:
            torch_dtype = torch.float16

        # Attention implementation
        attn_implementation = config.attn_implementation
        if attn_implementation == "auto":
            if torch.cuda.is_available():
                cc = torch.cuda.get_device_capability()
                if cc[0] >= 8:
                    try:
                        import flash_attn  # noqa: F401
                        attn_implementation = "flash_attention_2"
                    except ImportError:
                        attn_implementation = "sdpa"
                else:
                    attn_implementation = "sdpa"
            else:
                attn_implementation = "eager"
        logger.info(f"Attention implementation: {attn_implementation}")

        # Quantization config
        bnb_config = None
        if config.use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_use_double_quant=True,
            )

        # The parent pulls store: refs before launching, so every rank hits the cache.
        model_path = resolve_model_ref(config.base_model)
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        attach_chat_encoder(tokenizer, model_path)

        model_type = getattr(config, "model_type", "auto")
        auto_model_cls, is_vlm = _get_auto_model_class(model_path, model_type)

        is_fsdp = (
            getattr(config, "multi_gpu_strategy", "auto") == "fsdp"
            or os.environ.get("ACCELERATE_USE_FSDP", "").lower() == "true"
        )
        if is_fsdp:
            # Avoid transformers 5.x auto-downloading/mutating Hub kernels inside
            # model.train() after FSDP has already wrapped layers across ranks.
            os.environ.setdefault("USE_HUB_KERNELS", "0")
            # Initialize torch.distributed via Accelerate's PartialState BEFORE
            # from_pretrained() so transformers' is_fsdp_enabled() returns True
            # and fsdp_cpu_ram_efficient_loading loads weights only on local rank 0
            # (leaving non-zero ranks on meta device until sync_module_states).
            from accelerate import PartialState
            PartialState()
            # Under FSDP, load on CPU with low_cpu_mem_usage=True (and let
            # transformers/accelerate handle cpu_ram_efficient_loading +
            # sync_module_states). Pinning the full model onto every GPU here
            # would OOM before FSDP can shard it.
            device_map = None
            logger.info(f"Loading model on CPU for FSDP sharding (local_rank={local_rank})")
        else:
            # KEY FIX: In DDP mode, each process loads the full model on its own GPU.
            # device_map="auto" would spread across GPUs, breaking DDP.
            device_map = {"": local_rank}
            logger.info(f"Loading model on device cuda:{local_rank} (DDP mode)")

        fsdp_cpu_efficient = (
            is_fsdp
            and bnb_config is None
            and os.environ.get("FSDP_CPU_RAM_EFFICIENT_LOADING", "").lower() in ("1", "true", "yes")
        )
        model = None
        if fsdp_cpu_efficient and global_rank != 0:
            try:
                model = _build_fsdp_meta_skeleton(
                    auto_model_cls,
                    model_path,
                    torch_dtype=torch_dtype,
                    attn_implementation=attn_implementation,
                )
                if model is not None:
                    logger.warning(
                        "FSDP CPU-RAM-efficient loading: initialized meta skeleton on rank=%d "
                        "(0 B weight RAM; rank 0 will broadcast weights via sync_module_states)",
                        global_rank,
                    )
            except Exception as e:
                logger.warning(
                    "FSDP meta skeleton init failed on rank=%d (%s); falling back to from_pretrained",
                    global_rank,
                    e,
                )
                model = None

        if model is None:
            model = auto_model_cls.from_pretrained(
                model_path,
                **build_model_load_kwargs(
                    attn_implementation=attn_implementation,
                    device_map=device_map,
                    torch_dtype=torch_dtype,
                    bnb_config=bnb_config,
                ),
            )

        if getattr(config, "weight_overlay", None):
            apply_weight_overlay(model, config.weight_overlay)

        fsdp_offloaded_modules = []
        if is_fsdp and bnb_config is None:
            fsdp_offloaded_modules, offload_temp_files = _offload_frozen_cpu_embeddings_for_fsdp(
                model,
                job_id=args.job_id,
                global_rank=global_rank,
                freeze_modules=getattr(config, "freeze_modules", None),
                use_lora=config.use_lora,
                modules_to_save=getattr(config, "modules_to_save", None),
            )

        # LoRA setup
        peft_config = None
        if config.use_lora:
            peft_config = LoraConfig(
                r=config.lora_r,
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=resolve_target_modules(
                    config.target_modules or None, getattr(model.config, "model_type", None)),
                modules_to_save=config.modules_to_save or None,
            )

        # ---- Dataset loading ----
        if is_main and job_manager:
            job_manager.update_job(args.job_id, status="loading_dataset", progress=0.2)

        loader = create_loader_from_config(
            source_config=config.dataset.source,
            uploaded_datasets=uploaded_datasets,
            hf_token=config.hf_token,
        )

        additional_loaders = []
        if config.dataset.additional_sources:
            for extra_source in config.dataset.additional_sources:
                extra_loader = create_loader_from_config(
                    source_config=extra_source,
                    uploaded_datasets=uploaded_datasets,
                    hf_token=config.hf_token,
                )
                extra_mapping = extra_source.column_mapping if hasattr(extra_source, "column_mapping") else None
                extra_convert = config.dataset.convert_messages_format
                additional_loaders.append((extra_loader, extra_mapping, extra_convert))

        eval_loader = None
        eval_column_mapping = None
        if getattr(config.dataset, "eval_source", None):
            logger.info("Creating loader for explicit eval dataset")
            eval_loader = create_loader_from_config(
                source_config=config.dataset.eval_source,
                uploaded_datasets=uploaded_datasets,
                hf_token=config.hf_token,
            )
            eval_column_mapping = (
                config.dataset.eval_source.column_mapping
                or config.dataset.column_mapping
            )

        formatter = get_formatter(
            format_type=config.dataset.format.format_type,
            custom_templates=config.dataset.format.custom_templates,
            tokenizer=tokenizer if config.dataset.format.format_type == "tokenizer" else None,
            **formatter_options(config.dataset.format),
        )

        # eval_steps=0 turns evaluation off completely. Hold nothing back in that case —
        # an eval split that is never scored is just training data thrown away.
        evals_disabled = not config.eval_steps
        if evals_disabled:
            logger.info("eval_steps=0 — evaluation disabled; training on the full dataset")

        training_mode = config.training_mode.lower()
        already_tokenized = False

        if training_mode == "sft":
            from src.conversation_sft import prepare_local_sft_datasets
            train_dataset, eval_dataset, already_tokenized = prepare_local_sft_datasets(
                config=config,
                tokenizer=tokenizer,
                loader=loader,
                additional_loaders=additional_loaders if additional_loaders else None,
                eval_loader=eval_loader,
                eval_column_mapping=eval_column_mapping,
                formatter=formatter,
                evals_disabled=evals_disabled,
                job_manager=job_manager if is_main else None,
                job_id=args.job_id if is_main else None,
            )
        else:
            pipeline = DatasetPipeline(
                loader=loader,
                formatter=formatter,
                column_mapping=config.dataset.column_mapping,
                test_size=0.0 if evals_disabled else config.dataset.test_size,
                max_samples=config.dataset.max_samples,
                seed=config.seed,
                shuffle=config.shuffle_dataset,
                training_mode=config.training_mode,
                convert_messages_format=config.dataset.convert_messages_format,
                tokenizer=tokenizer,
                additional_loaders=additional_loaders if additional_loaders else None,
                deduplicate=config.dataset.deduplicate,
                dedupe_strategy=config.dataset.dedupe_strategy,
                system_prompt=config.dataset.system_prompt,
                system_prompt_mode=config.dataset.system_prompt_mode,
                eval_loader=eval_loader,
                eval_column_mapping=eval_column_mapping,
                eval_convert_messages_format=config.dataset.convert_messages_format,
            )
            train_dataset, eval_dataset = pipeline.prepare()

        if is_main and job_manager:
            job_manager.update_job(args.job_id, status="training", progress=0.3)

        # ---- Tokenize based on training mode ----
        PREFERENCE_MODES = {"orpo", "dpo", "simpo", "cpo", "ipo"}

        if training_mode == "sft":
            loss_fn = SFTLoss()
            if not already_tokenized:
                train_dataset, eval_dataset, _budget_reports = budget_splits(
                    train_dataset, eval_dataset, tokenizer, config, training_mode)
                record_reports(job_manager, args.job_id, _budget_reports)
                train_dataset = train_dataset.map(
                    lambda x: tokenize_sft_row(
                        x, tokenizer, max_length=config.max_length,
                        max_prompt_length=config.max_prompt_length,
                        prompt_truncation=config.prompt_truncation,
                    ),
                    remove_columns=train_dataset.column_names,
                )
                if eval_dataset is not None:
                    eval_dataset = eval_dataset.map(
                        lambda x: tokenize_sft_row(
                            x, tokenizer, max_length=config.max_length,
                            max_prompt_length=config.max_prompt_length,
                            prompt_truncation=config.prompt_truncation,
                        ),
                        remove_columns=eval_dataset.column_names,
                    )
        elif training_mode == "kto":
            loss_fn = KTOLoss(beta=config.beta)
            from datasets import Dataset as HFDataset, concatenate_datasets

            def _split_to_kto(dataset):
                positive_rows, negative_rows = [], []
                for row in dataset:
                    positive_rows.append({"prompt": row["prompt"], "response": row["chosen"], "label": True})
                    rejected = row.get("rejected", "")
                    if rejected and str(rejected).strip():
                        negative_rows.append({"prompt": row["prompt"], "response": rejected, "label": False})
                parts = [HFDataset.from_list(positive_rows)]
                if negative_rows:
                    parts.append(HFDataset.from_list(negative_rows))
                return concatenate_datasets(parts).shuffle(seed=config.seed)

            train_dataset = _split_to_kto(train_dataset)
            if eval_dataset is not None:
                eval_dataset = _split_to_kto(eval_dataset)
            train_dataset, eval_dataset, _budget_reports = budget_splits(
                train_dataset, eval_dataset, tokenizer, config, training_mode)
            record_reports(job_manager, args.job_id, _budget_reports)
            train_dataset = train_dataset.map(
                lambda x: tokenize_kto_row(
                    x, tokenizer, max_length=config.max_length,
                    max_prompt_length=config.max_prompt_length,
                    prompt_truncation=config.prompt_truncation,
                ),
                remove_columns=train_dataset.column_names,
            )
            if eval_dataset is not None:
                eval_dataset = eval_dataset.map(
                    lambda x: tokenize_kto_row(
                        x, tokenizer, max_length=config.max_length,
                        max_prompt_length=config.max_prompt_length,
                        prompt_truncation=config.prompt_truncation,
                    ),
                    remove_columns=eval_dataset.column_names,
                )
        elif training_mode in PREFERENCE_MODES:
            if training_mode == "orpo":
                loss_fn = ORPOLoss(beta=config.beta)
            elif training_mode == "dpo":
                loss_fn = DPOLoss(beta=config.beta, label_smoothing=config.label_smoothing)
            elif training_mode == "simpo":
                loss_fn = SimPOLoss(beta=config.beta, gamma=config.gamma)
            elif training_mode == "cpo":
                loss_fn = CPOLoss(beta=config.beta, label_smoothing=config.label_smoothing)
            elif training_mode == "ipo":
                loss_fn = IPOLoss(beta=config.beta)
            train_dataset, eval_dataset, _budget_reports = budget_splits(
                train_dataset, eval_dataset, tokenizer, config, training_mode)
            record_reports(job_manager, args.job_id, _budget_reports)
            train_dataset = train_dataset.map(
                lambda x: tokenize_preference_row(
                    x, tokenizer, max_length=config.max_length,
                    max_prompt_length=config.max_prompt_length,
                    prompt_truncation=config.prompt_truncation,
                ),
                remove_columns=train_dataset.column_names,
            )
            if eval_dataset is not None:
                eval_dataset = eval_dataset.map(
                    lambda x: tokenize_preference_row(
                        x, tokenizer, max_length=config.max_length,
                        max_prompt_length=config.max_prompt_length,
                        prompt_truncation=config.prompt_truncation,
                    ),
                    remove_columns=eval_dataset.column_names,
                )
        else:
            raise ValueError(f"Unknown training mode: {training_mode}")

        # ---- Build trainer ----
        if torch_dtype == torch.bfloat16:
            mixed_precision = "bf16"
        elif torch_dtype == torch.float16:
            mixed_precision = "fp16"
        else:
            mixed_precision = "no"

        # W&B config (only rank 0)
        wandb_run_name = None
        wandb_project = None
        log_with = None
        if config.use_wandb and is_main and wandb is not None:
            # Preflight only *warns* when no W&B key is present, promising that "training will
            # proceed but metrics won't be logged". Enabling the tracker anyway breaks that
            # promise: accelerate initialises wandb, which raises
            # `UsageError: api_key not configured (no-tty)` and kills the run after the model and
            # dataset have already been loaded. Degrade to no logging instead, so the warning is
            # true and a missing key costs metrics rather than the whole job.
            try:
                if config.wandb_key:
                    wandb.login(key=config.wandb_key)
                elif not getattr(wandb.api, "api_key", None):
                    # Covers ~/.netrc and a prior `wandb login`, not just the env var.
                    raise RuntimeError("no W&B API key available")
                wandb_run_name = config.wandb_run_name or generate_wandb_run_name(config)
                wandb_project = config.wandb_project or "merlina-training"
                log_with = "wandb"
            except Exception as e:
                logger.warning(
                    f"use_wandb is set but W&B could not be initialised ({e}); "
                    "continuing without W&B logging"
                )
                wandb_run_name = None
                wandb_project = None
                log_with = None

        output_dir = f"./results/{args.job_id}"

        # Compute eval_steps
        eval_steps = None
        total_steps = None
        if config.eval_steps:
            if config.eval_steps < 1:
                import math
                num_gpus = int(os.environ.get("WORLD_SIZE", 1))
                effective_batch = config.batch_size * config.gradient_accumulation_steps * num_gpus
                steps_per_epoch = math.ceil(len(train_dataset) / effective_batch)
                total_steps = steps_per_epoch * config.num_epochs
                eval_steps = max(1, int(total_steps * config.eval_steps))
            else:
                eval_steps = int(config.eval_steps)

        _save_steps = resolve_save_steps(
            getattr(config, "save_steps", None), eval_steps, total_steps)
        logger.info(describe_save_steps(_save_steps))

        grimoire_config = build_grimoire_config(
            GrimoireTrainingConfig,
            output_dir=output_dir,
            num_epochs=config.num_epochs,
            batch_size=config.batch_size,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            warmup_ratio=config.warmup_ratio,
            max_grad_norm=config.max_grad_norm,
            max_length=config.max_length,
            mixed_precision=mixed_precision,
            gradient_checkpointing=config.gradient_checkpointing,
            torch_compile=config.torch_compile,
            optimizer=config.optimizer_type,
            lr_scheduler=config.lr_scheduler_type,
            disable_dropout=(training_mode in PREFERENCE_MODES or training_mode == "kto"),
            use_liger=config.use_liger,
            freeze_modules=getattr(config, "freeze_modules", None),
            neftune_alpha=config.neftune_alpha,
            logging_steps=config.logging_steps,
            eval_steps=eval_steps,
            eval_on_start=config.eval_on_start,
            save_steps=_save_steps,
            save_on_epoch_end=epoch_end_saves(getattr(config, "save_steps", None)),
            save_total_limit=2,
            seed=config.seed,
            run_name=wandb_run_name if config.use_wandb else config.output_name,
            log_with=log_with,
            project_name=wandb_project,
            wandb_tags=config.wandb_tags or [],
            wandb_notes=config.wandb_notes,
            # Adafactor settings
            adafactor_relative_step=config.adafactor_relative_step,
            adafactor_scale_parameter=config.adafactor_scale_parameter,
            adafactor_warmup_init=config.adafactor_warmup_init,
            adafactor_decay_rate=config.adafactor_decay_rate,
            adafactor_beta1=config.adafactor_beta1,
            adafactor_clip_threshold=config.adafactor_clip_threshold,
        )

        callbacks = [NonFiniteLossGuardCallback()]
        from src.remote.checkpoints import remote_checkpoint_callback
        durable_checkpoint = remote_checkpoint_callback(args.job_id, job_manager)
        if durable_checkpoint is not None:
            callbacks.append(durable_checkpoint)
        if is_main:
            callbacks.append(
                FileProgressCallback(args.job_id, args.progress_file, job_manager)
            )
        if memory_guard.active:
            callbacks.append(EvalMemoryTeardownCallback())

        if fsdp_offloaded_modules:
            _configure_fsdp_cpu_offload_plugin(
                fsdp_offloaded_modules,
                mixed_precision=mixed_precision,
                gradient_accumulation_steps=config.gradient_accumulation_steps,
            )

        trainer = GrimoireTrainer(
            model=model,
            tokenizer=tokenizer,
            config=grimoire_config,
            loss_fn=loss_fn,
            train_dataset=train_dataset,
            # Explicitly None when evals are off, so a trainer that would otherwise evaluate
            # at epoch boundaries has nothing to evaluate on.
            eval_dataset=None if evals_disabled else eval_dataset,
            peft_config=peft_config,
            callbacks=callbacks,
        )

        memory_guard.set_trainer(trainer)

        # Capture W&B URL
        if is_main and config.use_wandb and wandb is not None and wandb.run is not None:
            wandb_url = wandb.run.get_url()
            logger.info(f"W&B run URL: {wandb_url}")
            if job_manager:
                job_manager.update_job(args.job_id, wandb_url=wandb_url)

        # ---- Train ----
        logger.info("Starting training")
        trainer.train()

        was_stopped = trainer.stopped_early

        # ---- Save model (collective across all ranks; rank 0 writes files) ----
        if is_main and job_manager:
            job_manager.update_job(args.job_id, status="saving", progress=0.9)

        # Embed chat template if needed before saving tokenizer
        format_type = config.dataset.format.format_type
        has_template = (
            (hasattr(tokenizer, "chat_template") and tokenizer.chat_template is not None)
            or has_chat_encoder(tokenizer)
        )
        if not has_template and format_type != "tokenizer":
            chat_template = get_chat_template_for_format(format_type)
            if chat_template:
                tokenizer.chat_template = chat_template

        final_output_dir = f"./models/{config.output_name}"
        # Must run on ALL ranks: grimoire's save_model() executes distributed
        # barriers and (under FSDP) collective state-dict gathering before
        # rank 0 writes the checkpoint to disk.
        trainer.save_model(final_output_dir)

        final_step = trainer.global_step
        final_max_steps = trainer.max_steps

        # Release model/trainer references on ALL ranks so any shared CPU-offload
        # mmap backing file can be unlinked before Hub upload starts.
        memory_guard.set_trainer(None)  # drop the guard's reference so del works
        del trainer, model
        trainer = None
        model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if offload_temp_files:
            import torch.distributed as dist
            if dist.is_available() and dist.is_initialized():
                dist.barrier()
            _cleanup_offload_files(offload_temp_files, is_main=is_main)

        if is_main:
            copy_aux_tokenizer_files(model_path, final_output_dir)
            if is_store_ref(config.base_model):
                restore_adapter_base_ref(final_output_dir, config.base_model)
            if run_provenance is not None:
                from src.provenance import write_provenance
                write_provenance(final_output_dir, run_provenance)

            # Write completion to progress file. Best-effort: the model is
            # already saved, so a missing/unwritable progress file (e.g. the
            # parent died and its temp dir is gone) must not fail the job —
            # the DB status updates below are the source of truth.
            try:
                with open(args.progress_file, "a") as f:
                    f.write(json.dumps({
                        "type": "completed",
                        "was_stopped": was_stopped,
                        "output_dir": final_output_dir,
                        "final_step": final_step,
                        "final_max_steps": final_max_steps,
                    }) + "\n")
            except Exception:
                logger.exception("Could not write completion to progress file")

            # Handle Hub upload (inline — no websocket needed in subprocess)
            if config.push_to_hub and config.hf_token:
                if job_manager:
                    job_manager.update_job(args.job_id, status="uploading", progress=0.95)
                try:
                    _do_hub_upload(config, final_output_dir, training_mode, args.job_id, job_manager, was_stopped)
                except Exception as upload_err:
                    logger.error(f"Upload failed: {upload_err}", exc_info=True)
                    logger.info(f"Model saved locally at: {final_output_dir}")
                    if job_manager:
                        # Training succeeded, so the job is completed; the upload
                        # error is stored separately so the UI can flag it.
                        job_manager.update_job(
                            args.job_id,
                            status="completed",
                            progress=1.0,
                            output_dir=final_output_dir,
                            upload_error=str(upload_err) or repr(upload_err),
                        )
            else:
                if job_manager:
                    final_status = "stopped" if was_stopped else "completed"
                    final_progress = 1.0 if not was_stopped else (
                        final_step / final_max_steps if final_max_steps else 0.9
                    )
                    job_manager.update_job(
                        args.job_id,
                        status=final_status,
                        progress=final_progress,
                        output_dir=final_output_dir,
                    )

            if is_main and getattr(config, "publish_to_store", False) and not was_stopped:
                _do_store_publish(config, final_output_dir, training_mode, args.job_id, job_manager)

            # Finish wandb
            if config.use_wandb and wandb is not None and wandb.run is not None:
                wandb.finish()

    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        if is_main:
            # Guard every reporting step independently. A secondary failure
            # here (locked DB, deleted progress dir, wandb teardown error)
            # used to escape the handler, masking the original exception and
            # leaving the job stuck in a non-terminal status.
            try:
                if job_manager:
                    # Record where the artifacts live even though the run failed. A crash
                    # part-way through usually leaves an intact periodic checkpoint, and
                    # without output_dir on the record nothing can find it — the GPU hours
                    # sit stranded on disk while the API reports no artifacts.
                    failed_output_dir = f"./results/{args.job_id}"
                    try:
                        from .checkpoint_rescue import find_resumable_adapter
                        recoverable = find_resumable_adapter(failed_output_dir) is not None
                    except Exception:
                        recoverable = False
                    if recoverable:
                        logger.info(
                            "Recoverable checkpoint found under %s — recording output_dir so "
                            "the adapter can still be uploaded.", failed_output_dir,
                        )
                        job_manager.update_job(
                            args.job_id, status="failed", error=str(e),
                            output_dir=failed_output_dir,
                        )
                    else:
                        job_manager.update_job(args.job_id, status="failed", error=str(e))
            except Exception:
                logger.exception("Could not record training failure in job DB")
            try:
                with open(args.progress_file, "a") as f:
                    f.write(json.dumps({"type": "error", "error": str(e)}) + "\n")
            except Exception:
                logger.exception("Could not write training failure to progress file")
            try:
                if config.use_wandb and wandb is not None and wandb.run is not None:
                    wandb.finish(exit_code=1)
            except Exception:
                logger.debug("wandb.finish failed during error handling", exc_info=True)

    finally:
        try:
            memory_guard.shutdown()
        except Exception:
            logger.exception("Memory guard shutdown failed")
        _cleanup_training_resources(model, trainer)
        _cleanup_offload_files(offload_temp_files, is_main=is_main)


def main():
    parser = argparse.ArgumentParser(description="Merlina distributed training worker")
    parser.add_argument("--config-path", required=True, help="Path to training config JSON")
    parser.add_argument("--job-id", required=True, help="Job identifier")
    parser.add_argument("--progress-file", required=True, help="Path to write progress JSONL")
    parser.add_argument("--db-path", default="./data/jobs.db", help="Path to SQLite database")
    parser.add_argument("--uploaded-datasets-dir", default=None, help="Path to uploaded datasets temp dir")
    args = parser.parse_args()

    run_worker(args)


if __name__ == "__main__":
    main()
