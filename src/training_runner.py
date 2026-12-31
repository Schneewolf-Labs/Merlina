"""
Enhanced Training Runner with WebSocket updates and better error handling.

This module provides the core training functionality for Merlina, including:
- Model loading with quantization support
- Dataset preparation and formatting
- Multiple training modes: SFT, ORPO, DPO, SimPO, CPO, IPO, KTO
- WebSocket progress updates
- Background HuggingFace Hub uploads
- Weights & Biases integration
"""

import os
import gc
import sys
import json
import shutil
import tempfile
import subprocess
import torch
import wandb
import logging
import asyncio
import threading
from pathlib import Path
from typing import Optional, Any

from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoProcessor,
    AutoTokenizer,
    BitsAndBytesConfig,
)

try:
    # transformers v5+ renamed AutoModelForVision2Seq to AutoModelForImageTextToText
    from transformers import AutoModelForImageTextToText as AutoModelForVLM
except ImportError:
    try:
        from transformers import AutoModelForVision2Seq as AutoModelForVLM
    except ImportError:
        AutoModelForVLM = None
from peft import LoraConfig
from grimoire import GrimoireTrainer, TrainingConfig, TrainerCallback
from grimoire.losses import SFTLoss, ORPOLoss, DPOLoss, SimPOLoss, CPOLoss, IPOLoss, KTOLoss
from src.prompt_budget import (
    budget_splits, record_reports, tokenize_sft_row, tokenize_preference_row, tokenize_kto_row,
)

from huggingface_hub import HfApi
from src.model_card import generate_model_readme, upload_model_readme, generate_wandb_run_name, upload_config_image
from src.hf_namespaces import resolve_hub_repo_id
from src.worker_monitor import monitor_worker

from dataset_handlers import (
    DatasetPipeline,
    formatter_options,
    get_formatter,
    get_chat_template_for_format,
    create_loader_from_config
)
from src.job_manager import JobManager
from src.config_manager import strip_secrets
from src.trainer_metrics import NonFiniteLossGuard, extract_extra_metrics, finite_or_none
from src.memory_guard import reclaim_cuda_cache
from src.websocket_manager import websocket_manager
from src.preflight_checks import is_local_model_path
from src.model_refs import is_store_ref, resolve_model_ref, restore_adapter_base_ref
from src.model_families import (
    attach_chat_encoder,
    build_model_load_kwargs,
    has_chat_encoder,
    resolve_target_modules,
)
from src.checkpoint_policy import (
    resolve_save_steps,
    epoch_end_saves,
    describe as describe_save_steps,
)
from src.utils import (
    apply_weight_overlay,
    build_grimoire_config,
    configure_cuda_sdpa_backends,
    copy_aux_tokenizer_files,
    patch_transformers_moe_device_strategies,
    get_num_gpus,
)

logger = logging.getLogger(__name__)

# VLM architecture detection patterns
_VLM_ARCH_PATTERNS = ['ForConditionalGeneration', 'ForVision', 'ImageText']


def _detect_is_vlm(model_name: str) -> bool:
    """Detect if a model is a VLM by checking its config for vision components."""
    try:
        auto_config = AutoConfig.from_pretrained(resolve_model_ref(model_name), trust_remote_code=True)
        # Check for vision config (most reliable indicator)
        if hasattr(auto_config, 'vision_config') or hasattr(auto_config, 'visual'):
            return True
        # Check architecture name patterns
        architectures = getattr(auto_config, 'architectures', []) or []
        if architectures:
            arch = architectures[0]
            if any(p in arch for p in _VLM_ARCH_PATTERNS):
                return True
    except Exception as e:
        logger.debug(f"Could not auto-detect model type for {model_name}: {e}")
    return False


def _get_auto_model_class(model_name: str, model_type: str = "auto"):
    """Return the appropriate AutoModel class for loading.

    Args:
        model_name: HuggingFace model ID or local path.
        model_type: "auto" (detect), "causal_lm", or "vlm".

    Returns:
        (auto_model_class, is_vlm) tuple.
    """
    if model_type == "vlm":
        is_vlm = True
    elif model_type == "causal_lm":
        is_vlm = False
    else:
        # Auto-detect
        is_vlm = _detect_is_vlm(model_name)

    if is_vlm:
        if AutoModelForVLM is None:
            raise ImportError(
                "No VLM auto-model class found in your transformers version. "
                "Upgrade transformers or use model_type='causal_lm'."
            )
        logger.info("Model type: VLM — using %s", getattr(AutoModelForVLM, '__name__', 'AutoModelForVLM'))
        return AutoModelForVLM, True
    else:
        logger.info("Model type: Causal LM — using AutoModelForCausalLM")
        return AutoModelForCausalLM, False


def _save_processor(base_model: str, output_dir: str) -> bool:
    """Save the processor (image processor, etc.) from the base model to the output directory.

    For VLMs, the processor includes preprocessor_config.json and other files
    needed by AutoProcessor (e.g., image_processor, chat_template_processor).
    Without these files, users cannot load the model with AutoProcessor.from_pretrained().

    Returns True if a processor was saved, False otherwise.
    """
    try:
        processor = AutoProcessor.from_pretrained(resolve_model_ref(base_model), trust_remote_code=True)
        # AutoProcessor falls back to bare tokenizers when no preprocessor_config
        # is present. We only want to claim success when we got a real
        # multi-modal processor (image and/or video processor attached).
        has_image_processor = getattr(processor, "image_processor", None) is not None
        has_video_processor = getattr(processor, "video_processor", None) is not None
        if not (has_image_processor or has_video_processor):
            logger.warning(
                f"AutoProcessor for {base_model} returned {type(processor).__name__} "
                "with no image/video processor — skipping save (VLM inputs may not work)."
            )
            return False
        processor.save_pretrained(output_dir)
        logger.info(f"✅ Processor saved to {output_dir} ({type(processor).__name__})")
        return True
    except Exception as e:
        logger.warning(f"Failed to save processor for {base_model}: {e}")
        return False


def _save_generation_config(base_model: str, output_dir: str) -> bool:
    """Copy generation_config.json from the base model to the output directory.

    For LoRA training, GrimoireTrainer only saves the adapter weights and tokenizer.
    The generation_config.json (which controls sampling defaults, eos_token_id, etc.)
    is not included. Without it, the merged model may use incorrect generation defaults.

    Returns True if generation config was saved, False otherwise.
    """
    try:
        from transformers import GenerationConfig
        gen_config = GenerationConfig.from_pretrained(resolve_model_ref(base_model), trust_remote_code=True)
        gen_config.save_pretrained(output_dir)
        logger.info(f"✅ Generation config saved to {output_dir}")
        return True
    except Exception as e:
        logger.debug(f"No generation config to save for {base_model}: {e}")
        return False


def _run_background_upload(
    config: Any,
    final_output_dir: str,
    training_mode: str,
    job_id: str,
    job_manager: JobManager,
    event_loop=None,
    is_vlm: bool = False,
    *,
    merge_artifact: Optional["_MergeArtifact"] = None,
    is_diffusion: bool = False,
) -> None:
    """
    Run HuggingFace Hub upload in a background thread.

    The (heavy) LoRA merge now happens synchronously in the queue worker
    via :func:`_perform_sync_merge`; this thread receives the merged dir
    via ``merge_artifact`` and only does network I/O. If the sync merge
    failed, falls back to uploading the LoRA adapter on its own.

    Args:
        config: Training configuration
        final_output_dir: Path to saved model
        training_mode: Training method name (sft, orpo, dpo, simpo, cpo,
            ipo, diffusion_qwen_image, diffusion_qwen_edit, diffusion_sdxl)
        job_id: Job identifier
        job_manager: JobManager for status updates
        event_loop: Event loop for WebSocket updates
        is_vlm: Whether the model is a vision-language model
        merge_artifact: Pre-merged checkpoint produced by the sync merge
            step. ``path=None`` indicates the merge failed and we should
            fall back to adapter-only upload.
        is_diffusion: Whether this is a diffusion-LoRA upload. Skips merge
            logic entirely (diffusion LoRAs are uploaded as plain folders),
            uses a diffusers-tagged README, and emits a diffusion-shaped
            usage hint in the logs.
    """
    try:
        logger.info(f"🚀 Starting background upload for job {job_id}")
        job_manager.update_job(job_id, status="uploading")

        send_websocket_update(
            websocket_manager.send_status_update(
                job_id=job_id,
                status="uploading",
                progress=0.95
            ),
            event_loop
        )

        api = HfApi()
        repo_visibility = "private" if config.hf_hub_private else "public"

        # Resolve the namespace (org or user account) the repo belongs to.
        # config.output_name is a bare model name; without the prefix the
        # upload lands in — or 404s against — the wrong namespace.
        target_repo_id = resolve_hub_repo_id(
            config.output_name, getattr(config, "hf_namespace", None)
        )

        # Create or get the repository
        repo_url = api.create_repo(
            repo_id=target_repo_id,
            token=config.hf_token,
            private=config.hf_hub_private,
            exist_ok=True
        )
        # Use the fully-qualified repo_id (with namespace) from create_repo —
        # create_repo resolves a bare name against the token's account, but
        # upload_folder does not, which is what caused 404s on upload.
        full_repo_id = getattr(repo_url, "repo_id", None) or target_repo_id
        logger.info(f"📦 Repository ready: {full_repo_id}")

        # Diffusion LoRAs are uploaded as plain folders — no merge path
        # exists (would require loading a 38 GiB transformer just to bake
        # the LoRA in, which we'd rather not do here), and the folder
        # already contains pytorch_lora_weights.safetensors + samples/.
        if is_diffusion:
            logger.info(f"📤 Uploading diffusion LoRA to HuggingFace Hub as {repo_visibility} repository...")
            logger.info(f"   Repository: {full_repo_id}")
            api.upload_folder(
                folder_path=final_output_dir,
                repo_id=full_repo_id,
                token=config.hf_token,
                commit_message=f"Upload diffusion LoRA trained with Merlina ({training_mode})",
            )
            logger.info("✅ Diffusion LoRA uploaded successfully!")
            logger.info(f"💡 To use: pipe.load_lora_weights('{full_repo_id}')")
        # Handle LLM/VLM upload based on whether LoRA was used and merge preference
        elif config.use_lora and config.merge_lora_before_upload:
            # The merge already happened synchronously upstream. Use the
            # shared artifact dir directly. If the merge failed, drop
            # back to adapter-only upload — same fallback as before, just
            # signaled differently now.
            if merge_artifact is not None and merge_artifact.path is not None:
                merge_dir = merge_artifact.path
                logger.info(f"📤 Uploading pre-merged model from {merge_dir} ({repo_visibility})")
                logger.info(f"   Repository: {full_repo_id}")
                api.upload_folder(
                    folder_path=str(merge_dir),
                    repo_id=full_repo_id,
                    token=config.hf_token,
                    commit_message=f"Upload merged model trained with Merlina ({training_mode})",
                )
                logger.info(f"✅ Merged model uploaded successfully!")
            else:
                merge_err = (
                    merge_artifact.error if merge_artifact and merge_artifact.error
                    else "merge artifact unavailable"
                )
                logger.warning(f"⚠️ Sync merge unavailable ({merge_err}) — uploading LoRA adapter only")
                api.upload_folder(
                    folder_path=final_output_dir,
                    repo_id=full_repo_id,
                    token=config.hf_token,
                    commit_message=f"Upload LoRA adapter trained with Merlina ({training_mode})"
                )
                logger.info(f"✅ LoRA adapter uploaded successfully!")
                logger.info(f"💡 To use: PeftModel.from_pretrained('{config.base_model}', '{full_repo_id}')")

        else:
            # For adapter-only or full model uploads, use upload_folder() directly
            # This doesn't require loading the model into memory at all
            if config.use_lora:
                logger.info(f"📤 Uploading LoRA adapter to HuggingFace Hub as {repo_visibility} repository...")
                commit_msg = f"Upload LoRA adapter trained with Merlina ({training_mode})"
            else:
                logger.info(f"📤 Uploading full model to HuggingFace Hub as {repo_visibility} repository...")
                commit_msg = f"Upload model trained with Merlina ({training_mode})"

            logger.info(f"   Repository: {full_repo_id}")

            # Upload the entire model directory directly - no model loading needed!
            api.upload_folder(
                folder_path=final_output_dir,
                repo_id=full_repo_id,
                token=config.hf_token,
                commit_message=commit_msg
            )

            if config.use_lora:
                logger.info(f"✅ LoRA adapter uploaded successfully!")
                logger.info(f"💡 To use: PeftModel.from_pretrained('{config.base_model}', '{full_repo_id}')")
            else:
                logger.info(f"✅ Model uploaded successfully!")

        # Generate and upload README with model card
        hub_url = f"https://huggingface.co/{full_repo_id}"
        logger.info(f"🎉 Model published at: {hub_url}")
        logger.info("📝 Generating model card README...")
        readme_content = generate_model_readme(
            config, training_mode, is_vlm=is_vlm, is_diffusion=is_diffusion,
        )
        upload_model_readme(full_repo_id, readme_content, config.hf_token)

        # Optionally publish the shareable config image (QR + PNG metadata).
        # Best-effort and self-gated on config.share_config_image.
        upload_config_image(full_repo_id, config, config.hf_token)

        # Record the upload in the per-model sidecar so the Export UI
        # can show "already uploaded ✓" and surface history.
        try:
            from .upload_state import record_upload
            artifact_labels = []
            if is_diffusion:
                artifact_labels.append("diffusion_lora")
            elif config.use_lora and config.merge_lora_before_upload and merge_artifact and merge_artifact.path:
                artifact_labels.append("merged")
            elif config.use_lora:
                artifact_labels.append("adapter")
            else:
                artifact_labels.append("full_model")
            artifact_labels.append("readme")
            record_upload(
                Path(final_output_dir),
                repo_id=full_repo_id,
                repo_url=hub_url,
                private=config.hf_hub_private,
                commit_message=f"Upload via Merlina ({training_mode})",
                artifacts=artifact_labels,
                status="success",
            )
        except Exception as exc:
            logger.warning("Could not persist upload_state.json: %s", exc)

        # Update job status after successful upload (clear any prior upload_error)
        logger.info(f"✅ Background upload completed for job {job_id}")
        job_manager.update_job(job_id, status="completed", progress=1.0, output_dir=final_output_dir, upload_error="")

        send_websocket_update(
            websocket_manager.send_completion(
                job_id=job_id,
                output_dir=final_output_dir
            ),
            event_loop
        )

    except Exception as upload_error:
        error_msg = str(upload_error)
        logger.error(f"❌ Background upload failed for job {job_id}: {error_msg}", exc_info=True)
        logger.warning("⚠️ Training completed successfully, but upload failed")
        logger.info(f"💾 Model saved locally at: {final_output_dir}")

        # Record the failure too so the Export UI can show it.
        try:
            from .upload_state import record_upload
            record_upload(
                Path(final_output_dir),
                repo_id=resolve_hub_repo_id(
                    getattr(config, "output_name", ""),
                    getattr(config, "hf_namespace", None),
                ),
                repo_url="",
                private=getattr(config, "hf_hub_private", True),
                commit_message=f"Upload via Merlina ({training_mode})",
                artifacts=[],
                status="failed",
                error=error_msg,
            )
        except Exception as exc:
            logger.warning("Could not persist failed upload_state.json: %s", exc)

        # Mark as completed — training succeeded. Store the upload error separately
        # so the user can see what went wrong and retry.
        job_manager.update_job(
            job_id,
            status="completed",
            progress=1.0,
            output_dir=final_output_dir,
            upload_error=error_msg
        )

        send_websocket_update(
            websocket_manager.send_completion(
                job_id=job_id,
                output_dir=final_output_dir,
                upload_error=error_msg
            ),
            event_loop
        )
    finally:
        # Always release our refcount on the shared merged dir so the
        # last consumer (this thread or the GGUF thread) cleans it up.
        if merge_artifact is not None:
            merge_artifact.release()


# Re-exported for backwards compatibility — the implementation lives in
# src/merge_artifact.py so the test suite can exercise it without
# importing the full training stack.
from .merge_artifact import MergeArtifact as _MergeArtifact  # noqa: E402


def _perform_sync_merge(
    config: Any,
    final_output_dir: str,
    job_id: str,
    job_manager: JobManager,
    event_loop=None,
    is_vlm: bool = False,
    *,
    num_consumers: int,
) -> _MergeArtifact:
    """
    Merge LoRA → base model on the queue worker thread (NOT in background).

    Runs synchronously so the queue worker does not release the slot
    until the (RAM-heavy, ~14GB for 7B in bf16) merge is done. This
    prevents the next training job from racing for system RAM and
    crashing both. Pure-disk steps (HF upload, GGUF convert/quantize)
    still run in background threads — those are lightweight enough that
    they don't compete with active training.

    Returns a :class:`_MergeArtifact` whose ``path`` is the merged dir on
    success, or whose ``error`` is set on failure (consumers handle that
    gracefully — uploads fall back to adapter-only, GGUF skips).
    """
    from .gguf_exporter import merge_lora_to_directory

    merge_dir = tempfile.mkdtemp(prefix="merlina_merge_")
    logger.info("🔀 Merging LoRA on CPU (sync, queue blocked) → %s", merge_dir)

    # Cosmetic status update — frontend renders "merging" badge.
    try:
        job_manager.update_job(job_id, status="merging")
    except Exception:
        pass

    if websocket_manager is not None:
        send_websocket_update(
            websocket_manager.send_status_update(
                job_id=job_id,
                status="merging",
                progress=getattr(config, "_progress_at_save", 0.95),
            ),
            event_loop,
        )

    try:
        merge_lora_to_directory(
            base_model=config.base_model,
            adapter_dir=Path(final_output_dir),
            output_dir=Path(merge_dir),
            model_type=getattr(config, "model_type", "auto"),
            is_vlm=is_vlm,
        )
        logger.info("✅ Sync merge complete in %s", merge_dir)
        return _MergeArtifact(Path(merge_dir), num_consumers=num_consumers)
    except Exception as exc:
        logger.warning("⚠️ Sync LoRA merge failed: %s", exc)
        # Clean the partial dir immediately; consumers won't get a path.
        shutil.rmtree(merge_dir, ignore_errors=True)
        return _MergeArtifact(
            None,
            num_consumers=num_consumers,
            error=f"LoRA merge failed: {exc}",
        )


def _store_publish_name(config: Any) -> str:
    return getattr(config, "store_model_name", None) or str(config.output_name).rsplit("/", 1)[-1]


def _run_background_store_publish(
    config: Any,
    final_output_dir: str,
    training_mode: str,
    job_id: str,
    job_manager: JobManager,
    is_vlm: bool = False,
    *,
    merge_artifact: Optional["_MergeArtifact"] = None,
    is_diffusion: bool = False,
) -> None:
    """Publish the output to the model store (``publish_to_store``). Runs in a
    background thread next to the Hub upload / GGUF export; the result goes
    into the job's ``store_publish`` metric and the model's upload history."""
    from src.store_publish import publish_to_store
    try:
        merged_dir = None
        if config.use_lora and config.merge_lora_before_upload and not is_diffusion:
            if merge_artifact is None or merge_artifact.path is None:
                raise RuntimeError("merge failed: " + str(
                    merge_artifact.error if merge_artifact and merge_artifact.error else "no merged model"))
            merged_dir = merge_artifact.path
        result = publish_to_store(final_output_dir, _store_publish_name(config), merged_dir=merged_dir,
                                  config=config, training_mode=training_mode, is_vlm=is_vlm,
                                  is_diffusion=is_diffusion)
        logger.info(f"📦 Published to the model store as {result['ref']}")
        _record_store_publish(job_manager, job_id, {"status": "success", **result})
    except Exception as e:
        logger.error(f"❌ Store publish failed for job {job_id}: {e}", exc_info=True)
        _record_store_publish(job_manager, job_id, {"status": "failed", "error": str(e)})
    finally:
        if merge_artifact is not None:
            merge_artifact.release()


def _record_store_publish(job_manager: JobManager, job_id: str, result: dict) -> None:
    try:
        job = job_manager.get_job(job_id)
        metrics = dict(job.metrics or {}) if job else {}
        metrics["store_publish"] = result
        job_manager.update_job(job_id, metrics=metrics)
    except Exception:
        logger.exception("Could not record the store publish result")


def _run_background_gguf_export(
    config: Any,
    final_output_dir: str,
    job_id: str,
    job_manager: JobManager,
    event_loop=None,
    is_vlm: bool = False,
    *,
    merge_artifact: Optional["_MergeArtifact"] = None,
) -> None:
    """
    Run llama.cpp convert + quantize in a background thread.

    The (heavy) LoRA merge is now done synchronously by the queue worker
    via :func:`_perform_sync_merge` and handed in via ``merge_artifact``,
    so this thread only does the lightweight convert/quantize work that
    won't compete with active training for VRAM/RAM.

    Failures are attached to the job record via ``gguf_error`` and
    surfaced as a non-fatal warning.
    """
    from .gguf_exporter import (
        GGUFExportError,
        ProgressEvent,
        export_gguf_artifacts,
    )
    from .llama_cpp_resolver import resolve_llama_cpp

    output_name = getattr(config, "output_name", "model")
    gguf_dir = os.path.join(final_output_dir, "gguf")
    os.makedirs(gguf_dir, exist_ok=True)

    def _progress(event: ProgressEvent) -> None:
        if websocket_manager is None:
            return
        send_websocket_update(
            websocket_manager.send_gguf_progress(
                job_id=job_id,
                stage=event.stage,
                message=event.message,
                quant_type=event.quant_type,
                current=event.current,
                total=event.total,
                artifact_path=event.artifact_path,
                error=event.error,
            ),
            event_loop,
        )

    try:
        resolution = resolve_llama_cpp()
        if not resolution.available:
            hint = resolution.warnings[0] if resolution.warnings else "llama.cpp not available"
            logger.warning("Skipping GGUF export: %s", hint)
            job_manager.update_job(job_id, gguf_error=hint)
            _progress(ProgressEvent(stage="error", message=hint, error=hint))
            return

        # Pick the source dir: merged checkpoint for LoRA jobs, original
        # output dir for full fine-tunes.
        if getattr(config, "use_lora", True):
            if merge_artifact is None or merge_artifact.path is None:
                err = (
                    merge_artifact.error if merge_artifact and merge_artifact.error
                    else "no merged checkpoint available"
                )
                msg = f"GGUF export skipped: {err}"
                logger.warning(msg)
                job_manager.update_job(job_id, gguf_error=msg)
                _progress(ProgressEvent(stage="error", message=msg, error=err))
                return
            source_dir = merge_artifact.path
        else:
            source_dir = Path(final_output_dir)

        result = export_gguf_artifacts(
            source_dir=source_dir,
            output_dir=Path(gguf_dir),
            output_name=output_name,
            quant_types=getattr(config, "gguf_quant_types", ["Q4_K_M"]),
            resolution=resolution,
            keep_fp16=getattr(config, "keep_gguf_fp16", False),
            base_model=getattr(config, "base_model", None),
            callback=_progress,
        )

        if not result.artifacts:
            msg = "GGUF export produced no artifacts"
            logger.warning(msg)
            job_manager.update_job(job_id, gguf_error=msg)
            return

        if result.failed_quants:
            warn = (
                f"GGUF export partial: produced {len(result.artifacts)} "
                f"artifact(s); failed quants: {', '.join(result.failed_quants)}"
            )
            logger.warning(warn)
            job_manager.update_job(job_id, gguf_error=warn)
        else:
            # Clear any prior error on full success
            job_manager.update_job(job_id, gguf_error="")

        logger.info(
            "GGUF export finished for job %s: %d artifact(s) in %s",
            job_id,
            len(result.artifacts),
            gguf_dir,
        )

    except GGUFExportError as exc:
        logger.warning("GGUF export aborted for job %s: %s", job_id, exc)
        job_manager.update_job(job_id, gguf_error=str(exc))
        _progress(ProgressEvent(stage="error", message=str(exc), error=str(exc)))
    except Exception as exc:
        logger.exception("Unexpected error during GGUF export for job %s", job_id)
        job_manager.update_job(job_id, gguf_error=f"unexpected error: {exc}")
        _progress(ProgressEvent(stage="error", message=str(exc), error=str(exc)))
    finally:
        if merge_artifact is not None:
            merge_artifact.release()


def send_websocket_update(coro, loop=None):
    """Schedule a websocket_manager coroutine from a sync (worker) thread.

    Uses ``loop`` when given, else the loop bound at server startup.
    """
    websocket_manager.schedule(coro, loop)


class WebSocketCallback(TrainerCallback):
    """
    Custom callback to send training metrics via WebSocket and handle stop requests.

    Uses Grimoire's TrainerCallback interface:
        on_step_end(trainer, step, loss, metrics)
        on_log(trainer, metrics)
        on_evaluate(trainer, metrics)
    """

    def __init__(self, job_id: str, job_manager: JobManager, event_loop=None):
        self.job_id = job_id
        self.job_manager = job_manager
        self.event_loop = event_loop

    def on_step_end(self, trainer, step, loss, metrics):
        """Called at the end of each training step to check for stop requests"""
        job = self.job_manager.get_job(self.job_id)
        if job and job.stop_requested:
            logger.info(f"Stop requested for job {self.job_id} - gracefully stopping training")
            trainer.request_stop()

            send_websocket_update(
                websocket_manager.send_status_update(
                    job_id=self.job_id,
                    status="stopping",
                    progress=step / trainer.max_steps if trainer.max_steps else 0.5,
                    current_step=step,
                    total_steps=trainer.max_steps,
                    message="Stop requested - saving checkpoint..."
                ),
                self.event_loop
            )

    def on_log(self, trainer, metrics):
        """Called when trainer logs metrics"""
        update_data = {}

        gpu_memory = None
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.max_memory_allocated() / (1024**3)

        if "train/loss" in metrics:
            update_data["loss"] = float(metrics["train/loss"])

        if "train/learning_rate" in metrics:
            update_data["learning_rate"] = float(metrics["train/learning_rate"])

        if trainer.global_step:
            update_data["current_step"] = trainer.global_step

        if trainer.max_steps:
            update_data["total_steps"] = trainer.max_steps
            progress = 0.3 + (0.6 * (trainer.global_step / trainer.max_steps))
            update_data["progress"] = min(progress, 0.9)

        # Every other metric the loss function logged (ORPO nll/or loss,
        # preference rewards and margins, ...), persisted alongside the loss.
        extra = extract_extra_metrics(metrics)

        if update_data:
            # Mirror status into the JobManager DB so HTTP /jobs reads it.
            # The websocket already announces status="training" below, but
            # the polled GET endpoint reads from the DB which never gets
            # the status update otherwise — leaves jobs stuck at whatever
            # the previous status was (e.g. "caching_embeddings" for the
            # diffusion path) for the entire training run.
            self.job_manager.update_job(self.job_id, status="training", **update_data)

            if trainer.global_step and ("loss" in update_data or extra):
                self.job_manager.add_metric(
                    self.job_id,
                    step=trainer.global_step,
                    loss=update_data.get("loss"),
                    eval_loss=update_data.get("eval_loss"),
                    learning_rate=update_data.get("learning_rate"),
                    gpu_memory_used=gpu_memory,
                    extra=extra or None,
                )

            send_websocket_update(
                websocket_manager.send_status_update(
                    job_id=self.job_id,
                    status="training",
                    progress=update_data.get("progress", 0.5),
                    current_step=update_data.get("current_step"),
                    total_steps=update_data.get("total_steps"),
                    loss=update_data.get("loss"),
                    eval_loss=update_data.get("eval_loss"),
                    learning_rate=update_data.get("learning_rate"),
                    gpu_memory=gpu_memory,
                    extra_metrics=extra or None,
                ),
                self.event_loop
            )

    def on_evaluate(self, trainer, metrics):
        """Called after evaluation completes"""
        eval_loss = finite_or_none(metrics.get("eval/loss"))
        extra = extract_extra_metrics(metrics)
        if eval_loss is not None:
            self.job_manager.update_job(self.job_id, eval_loss=eval_loss)
        if trainer.global_step and (eval_loss is not None or extra):
            self.job_manager.record_eval_metric(
                self.job_id, step=trainer.global_step,
                eval_loss=eval_loss, extra=extra or None,
            )


def _teardown_eval_memory() -> None:
    """Give the eval pass's CUDA cache back to the OS before training
    resumes. Module-level (not a callback method) so it stays testable when
    the grimoire base class is mocked out."""
    reclaim_cuda_cache(context="post-eval teardown")


class EvalMemoryTeardownCallback(TrainerCallback):
    """Tear down the eval pass's CUDA cache before training resumes.

    Evaluation allocates its own batch and logit buffers; when it ends the
    caching allocator keeps that memory reserved. On a unified-memory
    machine (DGX Spark) the reserved-but-idle cache is host RAM the OS
    can't use — the multi-GB reserved/allocated gap right after eval is
    exactly what pushed free RAM under the memory guard's soft floor and
    got jobs stopped at their first eval. Only wired in when the memory
    guard is active (on discrete GPUs the allocator reuses its cache and
    emptying it mid-run just costs a sync).
    """

    def on_evaluate(self, trainer, metrics):
        _teardown_eval_memory()


class NonFiniteLossGuardCallback(TrainerCallback):
    """Abort training after consecutive non-finite loss steps."""

    def __init__(self, max_consecutive: Optional[int] = None):
        self._guard = NonFiniteLossGuard(max_consecutive=max_consecutive)

    def on_step_end(self, trainer, step, loss, metrics):
        self._guard.check(step, loss, distributed=False)


# Trainer-side attribute names that commonly hold strong references back to
# the model, optimizer state, or accelerator hooks. Clearing these before
# `del trainer` is what actually lets `gc` reclaim the model — without it,
# a partially-constructed trainer (e.g. when GrimoireTrainer.__init__ OOMs
# inside prepare_model_for_kbit_training) keeps the model alive past the
# finally block and the next queued job hits CUDA OOM at model load.
_TRAINER_REF_ATTRS = (
    "optimizer", "lr_scheduler", "scheduler",
    "accelerator", "_accelerator",
    "train_dataloader", "eval_dataloader",
    "model", "ref_model", "_model",
    "callbacks",
)

# Sub-module attributes an Atelier adapter may hold. The adapter itself
# isn't an nn.Module, so we walk these to find the actual CUDA tensors.
_DIFFUSION_ADAPTER_SUBMODULE_ATTRS = (
    "transformer", "unet", "model",
    "vae", "text_encoder", "text_encoder_2",
    "image_encoder",
)


def _release_cuda_tensors(obj: Any) -> None:
    """Replace any CUDA-resident param/buffer .data on ``obj`` with an empty
    CPU tensor, and null out .grad.

    This guarantees the CUDA storage is dropped even when external code
    (gradient-checkpointing hooks, accelerator state, peft wrappers,
    callbacks) keeps the Parameter/Buffer objects themselves alive past
    `del model`. Without this, `gc.collect()` + `empty_cache()` cannot
    reclaim the VRAM and the next queued job OOMs.

    Safe to call on partially-constructed models (e.g. after peft's
    prepare_model_for_kbit_training has half-cast params to fp32).
    """
    try:
        params_iter = getattr(obj, "parameters", None)
        if callable(params_iter):
            for p in params_iter(recurse=True):
                try:
                    if p.device.type == "cuda":
                        p.data = torch.empty(0, device="cpu")
                    if p.grad is not None:
                        p.grad = None
                except Exception:
                    continue
        buffers_iter = getattr(obj, "buffers", None)
        if callable(buffers_iter):
            for b in buffers_iter(recurse=True):
                try:
                    if b.device.type == "cuda":
                        b.data = torch.empty(0, device="cpu")
                except Exception:
                    continue
    except Exception:
        # Cleanup is best-effort; never let a partial model's broken
        # __getattr__ mask the original training failure.
        pass


def _cleanup_training_resources(model: Optional[Any], trainer: Optional[Any]) -> None:
    """
    Clean up training resources to free GPU memory.

    Drops trainer-internal references that would otherwise pin the model,
    then forcibly releases the model's CUDA storage by replacing param +
    buffer .data with empty CPU tensors. This is required because the
    naive `del model; gc.collect(); empty_cache()` sequence does *not*
    free VRAM when something (peft hooks, accelerator state, a partially
    initialized trainer) still references the Parameter objects.

    Works on:
        * transformers/grimoire models (nn.Module)
        * Artemis VLM models (nn.Module)
        * Atelier diffusion adapters (non-Module wrappers with sub-models
          like `.transformer`, `.vae`, `.text_encoder`)

    Args:
        model: The model or diffusion adapter to clean up (can be None)
        trainer: The trainer object to clean up (can be None)
    """
    try:
        # 1. Drop trainer-internal references first so the trainer stops
        #    pinning the model + optimizer state.
        if trainer is not None:
            for attr in _TRAINER_REF_ATTRS:
                try:
                    if hasattr(trainer, attr):
                        setattr(trainer, attr, None)
                except Exception:
                    continue
            try:
                del trainer
            except Exception:
                pass
            logger.debug("Trainer cleaned up")

        # 2. Forcibly release CUDA tensors on the model itself.
        if model is not None:
            _release_cuda_tensors(model)
            # Atelier adapter case: walk its sub-models too.
            for attr in _DIFFUSION_ADAPTER_SUBMODULE_ATTRS:
                sub = getattr(model, attr, None)
                if sub is not None and sub is not model:
                    _release_cuda_tensors(sub)
            try:
                del model
            except Exception:
                pass
            logger.debug("Model cleaned up")

        # 3. Multiple gc passes to break circular refs created by hooks /
        #    callbacks / accelerator state.
        for _ in range(3):
            gc.collect()

        # 4. Release CUDA caching allocator memory back to the driver.
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
            logger.debug("GPU memory cleaned up")

    except Exception as cleanup_error:
        logger.debug(f"Error during cleanup (non-fatal): {cleanup_error}")


def _get_distributed_gpu_count(config: Any) -> int:
    """
    Determine how many GPUs should participate in distributed training.

    Returns the count based on explicit gpu_ids or CUDA device count.
    Returns 0 if CUDA is not available.
    """
    if not torch.cuda.is_available():
        return 0
    if config.gpu_ids is not None:
        return len(config.gpu_ids)
    return torch.cuda.device_count()


def _serialize_uploaded_datasets(uploaded_datasets: dict, tmp_dir: str) -> Optional[str]:
    """
    Save in-memory uploaded datasets to a temp directory so the subprocess can access them.

    Returns the directory path, or None if there are no uploaded datasets.
    """
    if not uploaded_datasets:
        return None

    ds_dir = os.path.join(tmp_dir, "uploaded_datasets")
    os.makedirs(ds_dir, exist_ok=True)

    meta = {}
    for dataset_id, entry in uploaded_datasets.items():
        filename = entry.get("filename", f"{dataset_id}.json")
        file_path = os.path.join(ds_dir, filename)
        content = entry.get("content", b"")
        if isinstance(content, bytes):
            with open(file_path, "wb") as f:
                f.write(content)
        else:
            with open(file_path, "w") as f:
                f.write(str(content))
        meta[dataset_id] = {"filename": filename}

    with open(os.path.join(ds_dir, "meta.json"), "w") as f:
        json.dump(meta, f)

    return ds_dir


def _write_fsdp_accelerate_config(
    tmp_dir: str,
    *,
    num_gpus: int,
    mixed_precision: str,
    transformer_layer_cls: Optional[str] = None,
) -> str:
    """Write an accelerate FSDP configuration YAML for multi-GPU sharded training."""
    import yaml

    fsdp_cfg: dict[str, Any] = {
        "fsdp_auto_wrap_policy": "TRANSFORMER_BASED_WRAP",
        "fsdp_backward_prefetch": "BACKWARD_PRE",
        "fsdp_cpu_ram_efficient_loading": True,
        "fsdp_forward_prefetch": True,
        "fsdp_offload_params": False,
        "fsdp_sharding_strategy": "FULL_SHARD",
        "fsdp_state_dict_type": "FULL_STATE_DICT",
        "fsdp_sync_module_states": True,
        "fsdp_use_orig_params": True,
    }
    if transformer_layer_cls:
        fsdp_cfg["fsdp_transformer_layer_cls_to_wrap"] = transformer_layer_cls

    accel_cfg = {
        "compute_environment": "LOCAL_MACHINE",
        "debug": False,
        "distributed_type": "FSDP",
        "downcast_bf16": "no",
        "fsdp_config": fsdp_cfg,
        "machine_rank": 0,
        "main_training_function": "main",
        "mixed_precision": mixed_precision,
        "num_machines": 1,
        "num_processes": num_gpus,
        "rdzv_backend": "static",
        "same_network": True,
        "use_cpu": False,
    }
    fsdp_path = os.path.join(tmp_dir, "fsdp_config.yaml")
    with open(fsdp_path, "w") as f:
        yaml.safe_dump(accel_cfg, f, sort_keys=False)
    return fsdp_path


def run_training_distributed(
    job_id: str,
    config: Any,
    job_manager: JobManager,
    uploaded_datasets: dict,
    event_loop: Optional[asyncio.AbstractEventLoop] = None,
) -> None:
    """
    Launch training as a subprocess via ``accelerate launch`` for multi-GPU DDP or FSDP.

    This is the multi-GPU alternative to ``run_training_sync``.  It serialises
    the training configuration and uploaded datasets to temporary files, spawns
    ``accelerate launch --multi_gpu --num_processes N src/train_worker.py``,
    and monitors a JSONL progress file to relay updates back to the WebSocket
    and job manager.

    Args:
        job_id: Unique job identifier.
        config: Training configuration (Pydantic model).
        job_manager: JobManager for persistence.
        uploaded_datasets: In-memory uploaded dataset dict.
        event_loop: Event loop for WebSocket updates.
    """
    num_gpus = _get_distributed_gpu_count(config)
    logger.info(f"Launching distributed training for job {job_id} with {num_gpus} GPUs")

    # Run files live under the data dir, NOT tempfile.mkdtemp(): the config
    # and progress file must survive an API restart so the restarted server
    # can re-attach to a still-running worker (src/worker_reattach.py). /tmp
    # is also actively hostile here — systemd PrivateTmp and tmp cleaners
    # delete it out from under a worker that outlives its parent.
    run_dir = Path(job_manager.db_path).parent / "worker_runs" / job_id
    run_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = str(run_dir)
    config_path = os.path.join(tmp_dir, "config.json")
    progress_file = os.path.join(tmp_dir, "progress.jsonl")
    proc = None
    wg_lease = None

    try:
        job_manager.update_job(job_id, status="initializing", progress=0.0)
        send_websocket_update(
            websocket_manager.send_status_update(job_id=job_id, status="initializing", progress=0.0),
            event_loop,
        )

        # Acquire a leased Witchgrid reservation (no-op when WITCHGRID_URL is
        # unset or inside a remote Witchgrid worker) so the cluster will not
        # schedule inference jobs onto this node while training runs.
        from config import settings as _app_settings
        from src.witchgrid_lease import acquire_local_training_lease
        wg_lease = acquire_local_training_lease(
            _app_settings,
            job_id,
            run_dir=tmp_dir,
            gpu_ids=getattr(config, "gpu_ids", None),
            reason=f"{getattr(config, 'output_name', job_id)} ({getattr(config, 'training_mode', 'train')})",
        )

        # Pull a store: (or MODEL_MIRROR'd) base model once, here, so the DDP
        # ranks all find it in the cache instead of queueing on the pull lock
        # past NCCL timeouts.
        resolve_model_ref(config.base_model)   # no-op unless store: or MODEL_MIRROR

        # Serialize config without credentials: the file outlives the run.
        # The worker gets them through its environment instead (see below),
        # and its TrainingConfig validator reads them from there.
        with open(config_path, "w") as f:
            json.dump(strip_secrets(config.model_dump()), f)

        # Serialize uploaded datasets to disk
        ds_dir = _serialize_uploaded_datasets(uploaded_datasets, tmp_dir)

        # Create empty progress file
        open(progress_file, "w").close()

        # Determine mixed precision for accelerate flag
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
            accel_mp = "bf16"
        else:
            accel_mp = "fp16"

        # Build accelerate launch command
        worker_script = os.path.join(os.path.dirname(__file__), "train_worker.py")
        db_path = str(job_manager.db_path)

        use_fsdp = getattr(config, "multi_gpu_strategy", "auto") == "fsdp" and num_gpus > 1
        if use_fsdp:
            fsdp_cfg_path = _write_fsdp_accelerate_config(
                tmp_dir,
                num_gpus=num_gpus,
                mixed_precision=accel_mp,
                transformer_layer_cls=getattr(config, "fsdp_transformer_layer_cls", None),
            )
            cmd = [
                sys.executable, "-m", "accelerate.commands.launch",
                "--config_file", fsdp_cfg_path,
            ]
        else:
            cmd = [
                sys.executable, "-m", "accelerate.commands.launch",
                "--num_processes", str(num_gpus),
                "--mixed_precision", accel_mp,
            ]
            # --multi_gpu is only valid (and only meaningful) with >1 process.
            # With num_gpus == 1 this launches an ordinary single-process run in
            # its own subprocess — which is what isolates training from the API
            # event loop (see _make_training_callback in merlina.py).
            if num_gpus > 1:
                cmd.append("--multi_gpu")
        cmd += [
            worker_script,
            "--config-path", config_path,
            "--job-id", job_id,
            "--progress-file", progress_file,
            "--db-path", db_path,
        ]
        if ds_dir:
            cmd.extend(["--uploaded-datasets-dir", ds_dir])

        # Set up environment
        env = os.environ.copy()
        # Unbuffer the worker's stdout so tqdm progress bars and log lines
        # stream to the captured pipe live, instead of arriving in one burst
        # when the block buffer flushes (the "1% ... then 100%" artifact).
        env["PYTHONUNBUFFERED"] = "1"
        if config.hf_token:
            env["HF_TOKEN"] = config.hf_token
        if config.wandb_key:
            env["WANDB_API_KEY"] = config.wandb_key
        if config.gpu_ids is not None:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in config.gpu_ids)
        # Prevent CUDA caching allocator fragmentation (e.g. multi-GiB FSDP
        # all-gather blocks sitting reserved-but-unallocated between steps).
        env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        if num_gpus > 1:
            # Surface NCCL collective errors instead of hanging silently until
            # the 30-minute default watchdog timeout.
            env.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
            env.setdefault("NCCL_DEBUG", "WARN")

        logger.info(f"Launching: {' '.join(cmd)}")

        # Start subprocess in its own process group for clean signal handling
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        # Record the worker so a restarted API can find it again instead of
        # orphaning it (see reattach_orphaned_workers in src/worker_reattach.py).
        try:
            job_manager.update_job(job_id, worker_pid=proc.pid, progress_file=progress_file)
        except Exception:
            logger.exception(f"Could not persist worker pid for job {job_id}")

        # Start a thread to log subprocess stdout and mirror it to worker.log
        # so unexpected exits can surface the trailing lines in job.error.
        worker_log_path = os.path.join(tmp_dir, "worker.log")

        def _log_stdout():
            try:
                log_fh = open(worker_log_path, "a", encoding="utf-8", errors="replace")
            except OSError:
                log_fh = None
            try:
                for raw_line in proc.stdout:
                    line = raw_line.decode("utf-8", errors="replace").rstrip()
                    if line:
                        logger.info(f"[worker] {line}")
                        if log_fh is not None:
                            log_fh.write(line + "\n")
                            log_fh.flush()
            finally:
                if log_fh is not None:
                    log_fh.close()

        log_thread = threading.Thread(target=_log_stdout, daemon=True)
        log_thread.start()

        # Relay progress / stop requests until the worker exits, then
        # reconcile the DB and clean up the run dir (src/worker_monitor.py).
        monitor_worker(
            job_id, proc.pid, progress_file, job_manager, event_loop,
            is_alive=lambda: proc.poll() is None,
            returncode=lambda: proc.returncode,
        )

        log_thread.join(timeout=5)

    except Exception as e:
        logger.error(f"Distributed training failed for job {job_id}: {e}", exc_info=True)
        job_manager.update_job(job_id, status="failed", error=str(e))
        send_websocket_update(
            websocket_manager.send_error(job_id=job_id, error=str(e)),
            event_loop,
        )

    finally:
        if proc is not None and proc.poll() is None:
            # The monitor itself raised while the worker is still alive. Keep
            # the pid record and run files: deleting the progress file under
            # a live worker destroys its only error-reporting channel, and
            # dropping the pid makes it unfindable after the next restart.
            logger.warning(
                f"Worker for job {job_id} still running (pid {proc.pid}); "
                f"leaving run files in place: {tmp_dir}"
            )
        else:
            # Normal path: monitor_worker already reconciled the DB and removed
            # the run dir, so this is a no-op. It matters when the launch
            # itself failed before a monitor ever ran.
            if wg_lease is not None:
                wg_lease.release(run_dir=tmp_dir)
            try:
                job_manager.update_job(job_id, worker_pid=None)
            except Exception:
                pass
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _resolve_sibling_runner(config: Any):
    """Pick the right model-family runner for this job, or None for the
    default in-line text path.

    Two dispatch signals (in order of precedence):
      1. ``config.model_type`` — explicit family selector. Values: 'auto',
         'causal_lm', 'vlm', 'diffusion'. 'auto' / 'causal_lm' fall
         through to the text path; 'vlm' / 'diffusion' dispatch to the
         sibling runner.
      2. ``config.training_mode`` — legacy prefix sniff for backward
         compatibility. 'vlm_*' → VLM, 'diffusion_*' → diffusion.

    Imports are lazy so jobs that don't need a heavy backend don't pay
    the import cost (diffusers + atelier alone is ~1.5s and a fair bit of
    VRAM-side state).
    """
    model_type = (getattr(config, "model_type", None) or "auto").lower()
    training_mode = (getattr(config, "training_mode", "") or "").lower()

    if model_type == "vlm" or training_mode.startswith("vlm_"):
        from src.training_runner_vlm import run_vlm_training_sync
        return run_vlm_training_sync

    if model_type == "diffusion" or training_mode.startswith("diffusion_"):
        from src.training_runner_diffusion import run_diffusion_training_sync
        return run_diffusion_training_sync

    return None


def run_training_sync(
    job_id: str,
    config: Any,
    job_manager: JobManager,
    uploaded_datasets: dict,
    event_loop: Optional[asyncio.AbstractEventLoop] = None
) -> None:
    """
    Run training job with enhanced monitoring and WebSocket updates.

    Supports multiple training modes (SFT, ORPO, DPO, SimPO, CPO, IPO, KTO)
    with optional LoRA adapters.

    Args:
        job_id: Unique job identifier for tracking
        config: Training configuration containing all hyperparameters
        job_manager: JobManager instance for persistence and status updates
        uploaded_datasets: Dictionary mapping dataset IDs to uploaded content
        event_loop: Event loop for WebSocket updates (optional, for async context)

    Note:
        This function handles cleanup of GPU resources in all cases (success,
        failure, or interruption) to prevent OOM errors in subsequent jobs.
    """
    # Acquire a leased Witchgrid reservation (no-op when WITCHGRID_URL is
    # unset or inside a remote Witchgrid worker). Acquired before sibling
    # dispatch so VLM and diffusion local runs are protected too.
    wg_lease = None
    try:
        from config import settings as _app_settings
        from src.witchgrid_lease import acquire_local_training_lease
        wg_lease = acquire_local_training_lease(
            _app_settings,
            job_id,
            gpu_ids=getattr(config, "gpu_ids", None),
            reason=f"{getattr(config, 'output_name', job_id)} ({getattr(config, 'training_mode', 'train')})",
        )
    except Exception as lease_err:
        logger.error(f"Training failed for job {job_id}: {lease_err}")
        job_manager.update_job(job_id, status="failed", error=str(lease_err))
        send_websocket_update(
            websocket_manager.send_error(job_id=job_id, error=str(lease_err)),
            event_loop,
        )
        return

    # Dispatch to a parallel runner if this job belongs to a different
    # model family (VLM / diffusion / future engines). The text-mode
    # path below is the default if nothing matches.
    sibling_runner = _resolve_sibling_runner(config)
    if sibling_runner is not None:
        try:
            return sibling_runner(
                job_id=job_id,
                config=config,
                job_manager=job_manager,
                uploaded_datasets=uploaded_datasets,
                event_loop=event_loop,
            )
        finally:
            if wg_lease is not None:
                wg_lease.release()

    # Initialize resources to None for proper cleanup tracking
    model = None
    trainer = None

    # Unified-memory protection (DGX Spark / Grace-Blackwell): on those
    # machines GPU and system RAM are one pool, so a memory spike crashes
    # the whole box instead of raising a clean CUDA OOM. The guard caps the
    # CUDA allocator and watches free system RAM, stopping or aborting the
    # job before the OS starves. No-op on discrete-GPU systems.
    from src.memory_guard import TrainingMemoryGuard

    def _memory_guard_notify(level: str, message: str) -> None:
        send_websocket_update(
            websocket_manager.send_status_update(
                job_id=job_id,
                status="training" if level == "warning" else "error",
                message=message,
            ),
            event_loop,
        )

    memory_guard = TrainingMemoryGuard(job_id, notify=_memory_guard_notify)

    try:
        # Update job status
        job_manager.update_job(job_id, status="initializing", progress=0.0)

        from src.provenance import collect_provenance, record_job_provenance, write_provenance
        run_provenance = record_job_provenance(
            job_manager, job_id, collect_provenance(extra={"runner": "local_sync"})
        )

        memory_guard.install()

        # Send WebSocket update
        send_websocket_update(
            websocket_manager.send_status_update(
                job_id=job_id,
                status="initializing",
                progress=0.0
            ),
            event_loop
        )

        # Set visible GPUs if specified
        if config.gpu_ids is not None:
            from src.gpu_utils import get_gpu_manager
            gpu_manager = get_gpu_manager()
            gpu_manager.set_visible_devices(config.gpu_ids)
            logger.info(f"Using GPUs: {config.gpu_ids}")

        # NOTE: Do NOT create a bare Accelerator() here — it initializes a global
        # AcceleratorState singleton that conflicts with GrimoireTrainer's Accelerator
        # (which needs mixed_precision). The trainer creates its own accelerator.

        # Configure Weights & Biases
        wandb_run_name = None
        wandb_project = None

        if config.use_wandb:
            # Login to wandb if key provided
            if config.wandb_key:
                wandb.login(key=config.wandb_key)

            # Generate W&B run name if not provided
            wandb_run_name = config.wandb_run_name
            if not wandb_run_name:
                wandb_run_name = generate_wandb_run_name(config)
                logger.info(f"Auto-generated W&B run name: {wandb_run_name}")

            # Set W&B project name (default if not specified)
            wandb_project = config.wandb_project or "merlina-training"
            logger.info(f"W&B Project: {wandb_project}, Run: {wandb_run_name}")

            # NOTE: Do NOT call wandb.init() here — Grimoire's Accelerator handles
            # the full wandb lifecycle via init_trackers(). Calling it here creates
            # a conflict where accelerate gets a stale run handle and metrics don't log.
            # The wandb URL is captured after trainer creation below.

        # Set HF token if provided
        if config.hf_token:
            os.environ['HF_TOKEN'] = config.hf_token

        # Determine dtype based on GPU capability
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
            torch_dtype = torch.bfloat16
        else:
            torch_dtype = torch.float16

        # Determine attention implementation with smart fallback
        attn_implementation = config.attn_implementation

        if attn_implementation == "auto":
            # Auto-select best available implementation
            if torch.cuda.is_available():
                compute_cap = torch.cuda.get_device_capability()[0]

                # Try flash_attention_2 for Ampere+ GPUs (compute capability >= 8)
                if compute_cap >= 8:
                    try:
                        import flash_attn  # noqa: F401
                        attn_implementation = "flash_attention_2"
                        logger.info("Auto-selected flash_attention_2 (Ampere+ GPU detected)")
                    except ImportError:
                        logger.warning("flash_attn not available, trying sdpa")
                        attn_implementation = "sdpa"
                else:
                    # For older GPUs, use sdpa or eager
                    attn_implementation = "sdpa"
                    logger.info(f"Auto-selected sdpa (GPU compute capability {compute_cap} < 8)")
            else:
                # CPU fallback
                attn_implementation = "eager"
                logger.info("Auto-selected eager (CPU mode)")
        else:
            # User explicitly selected an implementation
            logger.info(f"Using user-selected attention: {attn_implementation}")

        logger.info(f"Using {torch_dtype} with {attn_implementation}")

        # Setup quantization
        bnb_config = None
        if config.use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_use_double_quant=True,
            )

        # Load model and tokenizer
        patch_transformers_moe_device_strategies()
        configure_cuda_sdpa_backends()
        job_manager.update_job(job_id, status="loading_model", progress=0.1)

        # Determine if loading from object storage, a local path or HuggingFace.
        # store: refs are pulled into the local model cache here (once per
        # generation); config.base_model keeps the ref for cards and uploads.
        if is_store_ref(config.base_model):
            model_source = "object storage"
        elif is_local_model_path(config.base_model):
            model_source = "local directory"
        else:
            model_source = "HuggingFace Hub"
        logger.info(f"Loading model from {model_source}: {config.base_model}")

        send_websocket_update(
            websocket_manager.send_status_update(
                job_id=job_id,
                status="loading_model",
                progress=0.1,
                message=f"Loading model from {model_source}"
            ),
            event_loop
        )

        model_path = resolve_model_ref(config.base_model)
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True
        )

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        attach_chat_encoder(tokenizer, model_path)

        model_type = getattr(config, 'model_type', 'auto')
        auto_model_cls, is_vlm = _get_auto_model_class(model_path, model_type)

        # Single-GPU rigs: pin everything to cuda:0 to avoid accelerate's auto-dispatch
        # spilling MoE experts to CPU (bnb 4-bit refuses any CPU/disk-resident modules).
        if torch.cuda.is_available() and torch.cuda.device_count() == 1:
            device_map = {"": 0}
        else:
            device_map = "auto"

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

        # Note: prepare_model_for_kbit_training is handled by GrimoireTrainer
        # when peft_config is provided, so we don't call it here.

        # Setup LoRA (only if enabled)
        peft_config = None
        if config.use_lora:
            lora_task_type = getattr(config, 'lora_task_type', 'CAUSAL_LM')
            peft_config = LoraConfig(
                r=config.lora_r,
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                bias="none",
                task_type=lora_task_type,
                target_modules=resolve_target_modules(
                    config.target_modules, getattr(model.config, "model_type", None)),
                modules_to_save=config.modules_to_save if config.modules_to_save else None
            )
            logger.info(f"LoRA enabled with rank={config.lora_r}, alpha={config.lora_alpha}")
        else:
            logger.info("LoRA disabled - training full model")

        # Load and prepare dataset
        job_manager.update_job(job_id, status="loading_dataset", progress=0.2)

        send_websocket_update(
            websocket_manager.send_status_update(
                job_id=job_id,
                status="loading_dataset",
                progress=0.2
            ),
            event_loop
        )

        logger.info(f"Loading dataset with config: {config.dataset.source.source_type}")

        # Create primary loader using factory
        loader = create_loader_from_config(
            source_config=config.dataset.source,
            uploaded_datasets=uploaded_datasets,
            hf_token=config.hf_token
        )

        # Create additional loaders if configured
        additional_loaders = []
        if config.dataset.additional_sources:
            logger.info(f"Creating loaders for {len(config.dataset.additional_sources)} additional dataset(s)")
            for extra_source in config.dataset.additional_sources:
                extra_loader = create_loader_from_config(
                    source_config=extra_source,
                    uploaded_datasets=uploaded_datasets,
                    hf_token=config.hf_token
                )
                extra_mapping = extra_source.column_mapping if hasattr(extra_source, 'column_mapping') else None
                extra_convert = config.dataset.convert_messages_format
                additional_loaders.append((extra_loader, extra_mapping, extra_convert))

        # Create explicit eval loader if configured (skips the random split)
        eval_loader = None
        eval_column_mapping = None
        if getattr(config.dataset, 'eval_source', None):
            logger.info("Creating loader for explicit eval dataset")
            eval_loader = create_loader_from_config(
                source_config=config.dataset.eval_source,
                uploaded_datasets=uploaded_datasets,
                hf_token=config.hf_token
            )
            eval_column_mapping = (config.dataset.eval_source.column_mapping
                                   or config.dataset.column_mapping)

        # Get formatter
        formatter = get_formatter(
            format_type=config.dataset.format.format_type,
            custom_templates=config.dataset.format.custom_templates,
            tokenizer=tokenizer if config.dataset.format.format_type == 'tokenizer' else None,
            **formatter_options(config.dataset.format),
        )

        # eval_steps=0 turns evaluation off.
        evals_disabled = not config.eval_steps
        if evals_disabled:
            logger.info("eval_steps=0 — evaluation disabled")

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
                job_manager=job_manager,
                job_id=job_id,
            )
        else:
            # Create pipeline and prepare dataset
            pipeline = DatasetPipeline(
                loader=loader,
                formatter=formatter,
                column_mapping=config.dataset.column_mapping,
                test_size=config.dataset.test_size,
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

        # Setup training arguments
        job_manager.update_job(job_id, status="training", progress=0.3)

        send_websocket_update(
            websocket_manager.send_status_update(
                job_id=job_id,
                status="training",
                progress=0.3
            ),
            event_loop
        )

        output_dir = f"./results/{job_id}"

        # Choose training mode and tokenize dataset accordingly
        logger.info(f"Using training mode: {training_mode}")

        # Preference-based methods that all use tokenize_preference
        PREFERENCE_MODES = {"orpo", "dpo", "simpo", "cpo", "ipo"}

        if training_mode == "sft":
            logger.info("Configuring SFT (Supervised Fine-Tuning)")
            loss_fn = SFTLoss()

            if not already_tokenized:
                # Tokenize: concatenate prompt+chosen, mask prompt tokens in labels
                train_dataset, eval_dataset, _budget_reports = budget_splits(
                    train_dataset, eval_dataset, tokenizer, config, training_mode)
                record_reports(job_manager, job_id, _budget_reports)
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
            logger.info("Configuring KTO (Kahneman-Tversky Optimization)")
            loss_fn = KTOLoss(beta=config.beta)

            # KTO uses unpaired binary feedback: each example has a response + label (True/False)
            # Split chosen/rejected pairs into separate examples with binary labels
            from datasets import Dataset as HFDataset, concatenate_datasets

            def _split_to_kto(dataset):
                """Split paired chosen/rejected into unpaired KTO examples."""
                positive_rows = []
                negative_rows = []

                for row in dataset:
                    prompt = row["prompt"]
                    # Chosen → positive example
                    positive_rows.append({
                        "prompt": prompt,
                        "response": row["chosen"],
                        "label": True,
                    })
                    # Rejected → negative example (if present and non-empty)
                    rejected = row.get("rejected", "")
                    if rejected and str(rejected).strip():
                        negative_rows.append({
                            "prompt": prompt,
                            "response": rejected,
                            "label": False,
                        })

                parts = [HFDataset.from_list(positive_rows)]
                if negative_rows:
                    parts.append(HFDataset.from_list(negative_rows))
                    logger.info(f"KTO split: {len(positive_rows)} positive + {len(negative_rows)} negative examples")
                else:
                    logger.info(f"KTO: {len(positive_rows)} positive examples (no rejected responses)")

                return concatenate_datasets(parts).shuffle(seed=config.seed)

            train_dataset = _split_to_kto(train_dataset)
            eval_dataset = _split_to_kto(eval_dataset)

            # Tokenize: prompt+response with binary label
            train_dataset, eval_dataset, _budget_reports = budget_splits(
                train_dataset, eval_dataset, tokenizer, config, training_mode)
            record_reports(job_manager, job_id, _budget_reports)
            train_dataset = train_dataset.map(
                lambda x: tokenize_kto_row(
                    x, tokenizer, max_length=config.max_length,
                    max_prompt_length=config.max_prompt_length,
                    prompt_truncation=config.prompt_truncation,
                ),
                remove_columns=train_dataset.column_names,
            )
            eval_dataset = eval_dataset.map(
                lambda x: tokenize_kto_row(
                    x, tokenizer, max_length=config.max_length,
                    max_prompt_length=config.max_prompt_length,
                    prompt_truncation=config.prompt_truncation,
                ),
                remove_columns=eval_dataset.column_names,
            )
        elif training_mode in PREFERENCE_MODES:
            # Create appropriate loss function for each preference method
            if training_mode == "orpo":
                logger.info("Configuring ORPO (Odds Ratio Preference Optimization)")
                loss_fn = ORPOLoss(beta=config.beta)
            elif training_mode == "dpo":
                logger.info("Configuring DPO (Direct Preference Optimization)")
                loss_fn = DPOLoss(beta=config.beta, label_smoothing=config.label_smoothing)
            elif training_mode == "simpo":
                logger.info("Configuring SimPO (Simple Preference Optimization)")
                loss_fn = SimPOLoss(beta=config.beta, gamma=config.gamma)
            elif training_mode == "cpo":
                logger.info("Configuring CPO (Contrastive Preference Optimization)")
                loss_fn = CPOLoss(beta=config.beta, label_smoothing=config.label_smoothing)
            elif training_mode == "ipo":
                logger.info("Configuring IPO (Identity Preference Optimization)")
                loss_fn = IPOLoss(beta=config.beta)

            # Tokenize: chosen and rejected pairs with prompt masking
            train_dataset, eval_dataset, _budget_reports = budget_splits(
                train_dataset, eval_dataset, tokenizer, config, training_mode)
            record_reports(job_manager, job_id, _budget_reports)
            train_dataset = train_dataset.map(
                lambda x: tokenize_preference_row(
                    x, tokenizer, max_length=config.max_length,
                    max_prompt_length=config.max_prompt_length,
                    prompt_truncation=config.prompt_truncation,
                ),
                remove_columns=train_dataset.column_names,
            )
            eval_dataset = eval_dataset.map(
                lambda x: tokenize_preference_row(
                    x, tokenizer, max_length=config.max_length,
                    max_prompt_length=config.max_prompt_length,
                    prompt_truncation=config.prompt_truncation,
                ),
                remove_columns=eval_dataset.column_names,
            )
        else:
            raise ValueError(f"Unknown training mode: {training_mode}. Supported: sft, orpo, dpo, simpo, cpo, ipo, kto")

        # Determine mixed precision setting
        if torch_dtype == torch.bfloat16:
            mixed_precision = "bf16"
        elif torch_dtype == torch.float16:
            mixed_precision = "fp16"
        else:
            mixed_precision = "no"

        # Convert eval_steps: <1 means ratio (e.g. 0.2 = every 20%), >=1 means absolute steps
        eval_steps = None
        total_steps = None
        if config.eval_steps:
            if config.eval_steps < 1:
                import math
                num_gpus = get_num_gpus()
                effective_batch = config.batch_size * config.gradient_accumulation_steps * num_gpus
                steps_per_epoch = math.ceil(len(train_dataset) / effective_batch)
                total_steps = steps_per_epoch * config.num_epochs
                eval_steps = max(1, int(total_steps * config.eval_steps))
                logger.info(
                    f"Eval steps: {eval_steps} (ratio={config.eval_steps}, "
                    f"dataset={len(train_dataset)}, batch={config.batch_size}, "
                    f"grad_accum={config.gradient_accumulation_steps}, "
                    f"num_gpus={num_gpus}, "
                    f"epochs={config.num_epochs}, total_steps={total_steps})"
                )
            else:
                eval_steps = int(config.eval_steps)

        _save_steps = resolve_save_steps(
            getattr(config, "save_steps", None), eval_steps, total_steps)
        logger.info(describe_save_steps(_save_steps))

        grimoire_config = build_grimoire_config(
            TrainingConfig,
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
            log_with="wandb" if config.use_wandb else None,
            project_name=wandb_project,
            wandb_tags=config.wandb_tags or [],
            wandb_notes=config.wandb_notes,
            **(
                {
                    "adafactor_relative_step": config.adafactor_relative_step,
                    "adafactor_scale_parameter": config.adafactor_scale_parameter,
                    "adafactor_warmup_init": config.adafactor_warmup_init,
                    "adafactor_decay_rate": config.adafactor_decay_rate,
                    "adafactor_beta1": config.adafactor_beta1,
                    "adafactor_clip_threshold": config.adafactor_clip_threshold,
                }
                if config.optimizer_type == "adafactor"
                else {}
            ),
        )

        callbacks = [WebSocketCallback(job_id, job_manager, event_loop), NonFiniteLossGuardCallback()]
        from src.remote.checkpoints import remote_checkpoint_callback
        durable_checkpoint = remote_checkpoint_callback(job_id, job_manager)
        if durable_checkpoint is not None:
            callbacks.append(durable_checkpoint)
        if memory_guard.active:
            callbacks.append(EvalMemoryTeardownCallback())

        trainer = GrimoireTrainer(
            model=model,
            tokenizer=tokenizer,
            config=grimoire_config,
            loss_fn=loss_fn,
            train_dataset=train_dataset,
            eval_dataset=None if evals_disabled else eval_dataset,
            peft_config=peft_config,
            callbacks=callbacks,
        )

        # Let the memory guard request a graceful stop once a trainer exists
        memory_guard.set_trainer(trainer)

        # Capture W&B run URL after trainer init (accelerator owns the wandb run)
        if config.use_wandb and wandb.run is not None:
            wandb_url = wandb.run.get_url()
            logger.info(f"W&B run URL: {wandb_url}")
            job_manager.update_job(job_id, wandb_url=wandb_url)

        # Train
        logger.info("Starting training")
        trainer.train()

        # Check if training was stopped early
        was_stopped = trainer.stopped_early

        # Save model
        save_status = "saving_stopped" if was_stopped else "saving"
        job_manager.update_job(job_id, status=save_status, progress=0.9)

        send_websocket_update(
            websocket_manager.send_status_update(
                job_id=job_id,
                status="saving",
                progress=0.9
            ),
            event_loop
        )

        # If the model doesn't have a chat template and we used a known format,
        # embed that format's chat template into the tokenizer so the saved/uploaded
        # model carries it for inference.
        format_type = config.dataset.format.format_type
        has_existing_template = (
            (hasattr(tokenizer, 'chat_template') and tokenizer.chat_template is not None)
            or has_chat_encoder(tokenizer)
        )
        if not has_existing_template and format_type != 'tokenizer':
            chat_template = get_chat_template_for_format(format_type)
            if chat_template:
                tokenizer.chat_template = chat_template
                logger.info(
                    f"Applied '{format_type}' chat template to tokenizer "
                    f"(base model had no chat template)"
                )

        final_output_dir = f"./models/{config.output_name}"
        trainer.save_model(final_output_dir)
        copy_aux_tokenizer_files(model_path, final_output_dir)
        restore_adapter_base_ref(final_output_dir, config.base_model if is_store_ref(config.base_model) else None)
        write_provenance(final_output_dir, run_provenance)

        # For VLMs, save the processor (image processor, preprocessor_config.json, etc.)
        # and generation config from the base model so the output directory has
        # everything needed for inference.
        if is_vlm:
            _save_processor(config.base_model, final_output_dir)
            _save_generation_config(config.base_model, final_output_dir)

        # Capture step info before cleanup
        final_step = trainer.global_step
        final_max_steps = trainer.max_steps

        # Clean up trainer and model to free VRAM before potential merge/upload
        # This prevents OOM when loading the model again for merging
        logger.info("🧹 Cleaning up training resources to free VRAM...")
        # Drop the memory guard's trainer reference first — otherwise it
        # keeps the trainer (and model) alive past the del below.
        memory_guard.set_trainer(None)
        del trainer, model
        # Set to None so the finally block's _cleanup_training_resources
        # doesn't hit NameError after del
        model = None
        trainer = None
        gc.collect()
        torch.cuda.empty_cache()
        logger.info("✅ VRAM freed successfully")

        # ---- Decide which post-training pipelines run ----
        is_distributed = torch.distributed.is_initialized()
        is_main_process = (not is_distributed) or (torch.distributed.get_rank() == 0)

        wants_upload = bool(config.push_to_hub) and is_main_process
        wants_gguf = bool(getattr(config, "export_gguf", False)) and not was_stopped and is_main_process
        if config.push_to_hub and not is_main_process:
            logger.info("⏭️ Skipping HuggingFace upload (not main process in distributed training)")
        if getattr(config, "export_gguf", False) and not is_main_process:
            logger.info("⏭️ Skipping GGUF export (not main process in distributed training)")

        if wants_upload and not config.hf_token:
            logger.warning("⚠️ push_to_hub enabled but no HF token provided - skipping upload")
            logger.info("💡 Provide HF_TOKEN in .env or via hf_token parameter to enable uploads")
            wants_upload = False

        # Compute who actually needs the merged checkpoint. Upload only
        # needs it when merge_lora_before_upload=True; GGUF needs it
        # whenever LoRA was used.
        wants_store = bool(getattr(config, "publish_to_store", False)) and is_main_process
        upload_needs_merge = wants_upload and config.use_lora and config.merge_lora_before_upload
        gguf_needs_merge = wants_gguf and config.use_lora
        store_needs_merge = wants_store and config.use_lora and config.merge_lora_before_upload
        consumers = sum((upload_needs_merge, gguf_needs_merge, store_needs_merge))

        # ---- Sync merge step (queue blocks here on purpose) ----
        # The merge can hold ~14GB of system RAM for a 7B model in bf16
        # and briefly initialize CUDA for some custom architectures.
        # Doing it synchronously stops the next queued job from racing
        # for those resources. The downstream HF upload and llama.cpp
        # convert/quantize stages stay in background threads — they're
        # pure network or CPU/disk and don't compete with active training.
        merge_artifact: Optional["_MergeArtifact"] = None
        if consumers > 0:
            merge_artifact = _perform_sync_merge(
                config,
                final_output_dir,
                job_id,
                job_manager,
                event_loop=event_loop,
                is_vlm=is_vlm,
                num_consumers=consumers,
            )

        # ---- Background upload ----
        upload_thread_started = False
        try:
            if wants_upload:
                logger.info("📤 Starting background upload thread...")
                upload_thread = threading.Thread(
                    target=_run_background_upload,
                    args=(config, final_output_dir, training_mode, job_id, job_manager, event_loop, is_vlm),
                    kwargs={"merge_artifact": merge_artifact if upload_needs_merge else None},
                    name=f"UploadThread-{job_id}",
                    daemon=False,  # Non-daemon to allow upload completion
                )
                upload_thread.start()
                upload_thread_started = True
                logger.info(f"📤 Background upload thread started for job {job_id}")
        except Exception as upload_setup_err:
            logger.error(f"❌ Failed to start upload for job {job_id}: {upload_setup_err}", exc_info=True)
            logger.warning("⚠️ Training completed successfully, but upload could not be started")
            job_manager.update_job(job_id, upload_error=str(upload_setup_err))
            # The upload thread won't run — release its hold on the merge artifact.
            if upload_needs_merge and merge_artifact is not None:
                merge_artifact.release()

        # ---- Background publish to the model store ----
        try:
            if wants_store:
                threading.Thread(
                    target=_run_background_store_publish,
                    args=(config, final_output_dir, training_mode, job_id, job_manager, is_vlm),
                    kwargs={"merge_artifact": merge_artifact if store_needs_merge else None},
                    name=f"StorePublishThread-{job_id}",
                    daemon=False,
                ).start()
        except Exception as store_setup_err:
            logger.error(f"❌ Failed to start store publish for job {job_id}: {store_setup_err}")
            _record_store_publish(job_manager, job_id, {"status": "failed", "error": str(store_setup_err)})
            if store_needs_merge and merge_artifact is not None:
                merge_artifact.release()

        # ---- Background GGUF export ----
        try:
            if wants_gguf:
                logger.info("🔮 Starting background GGUF export thread...")
                gguf_thread = threading.Thread(
                    target=_run_background_gguf_export,
                    args=(config, final_output_dir, job_id, job_manager, event_loop, is_vlm),
                    kwargs={"merge_artifact": merge_artifact if gguf_needs_merge else None},
                    name=f"GGUFExportThread-{job_id}",
                    daemon=False,
                )
                gguf_thread.start()
        except Exception as gguf_setup_err:
            logger.error(
                f"❌ Failed to start GGUF export for job {job_id}: {gguf_setup_err}",
                exc_info=True,
            )
            job_manager.update_job(job_id, gguf_error=str(gguf_setup_err))
            if gguf_needs_merge and merge_artifact is not None:
                merge_artifact.release()

        # Mark as completed or stopped (unless upload thread is running - it will handle final status)
        if upload_thread_started:
            # Upload thread is running in background - it will mark job as completed when done
            # For now, mark as "uploading" so the UI shows correct status
            logger.info(f"📤 Training finished, upload running in background for job {job_id}")
            # Note: _run_background_upload already sets status to "uploading"
        else:
            # No upload - mark as completed/stopped immediately
            final_status = "stopped" if was_stopped else "completed"
            final_progress = 1.0 if not was_stopped else (final_step / final_max_steps if final_max_steps else 0.9)

            job_manager.update_job(
                job_id,
                status=final_status,
                progress=final_progress,
                output_dir=final_output_dir
            )

            send_websocket_update(
                websocket_manager.send_completion(
                    job_id=job_id,
                    output_dir=final_output_dir
                ),
                event_loop
            )

            if was_stopped:
                logger.info(f"Training stopped early for job {job_id} at step {final_step}/{final_max_steps}")
            else:
                logger.info(f"Training completed for job {job_id}")

        # Finish wandb run to mark it as complete
        if config.use_wandb and wandb.run is not None:
            wandb.finish()
            logger.info("W&B run finished successfully")

    except Exception as e:
        logger.error(f"Training failed for job {job_id}: {str(e)}", exc_info=True)
        job_manager.update_job(job_id, status="failed", error=str(e))

        send_websocket_update(
            websocket_manager.send_error(
                job_id=job_id,
                error=str(e)
            ),
            event_loop
        )

        # Finish wandb run even on failure to mark it as crashed
        try:
            if config.use_wandb and wandb.run is not None:
                wandb.finish(exit_code=1)
                logger.info("W&B run finished (marked as failed)")
        except Exception as wandb_error:
            logger.debug(f"Could not finish W&B run on failure: {wandb_error}")

    finally:
        # Stop the watchdog and drop its trainer reference before cleanup
        memory_guard.shutdown()
        # Ensure GPU memory is freed even on error
        # This prevents OOM errors in subsequent training jobs
        _cleanup_training_resources(model, trainer)
        if wg_lease is not None:
            wg_lease.release()
