"""
Pre-flight Validation for Training Jobs

Validates configuration, resources, and dependencies before starting training.
Performs checks for GPU availability, VRAM requirements, disk space, model access,
dataset configuration, and API tokens.
"""

import torch
import json
import logging
import os
from typing import Dict, List, Tuple, Any, Optional
from pathlib import Path
import psutil

from .utils import get_num_gpus, calculate_effective_batch_size
from .constants import (
    MAX_RECOMMENDED_LORA_RANK,
    MIN_EFFECTIVE_BATCH_SIZE,
    MAX_EFFECTIVE_BATCH_SIZE,
    MAX_RECOMMENDED_LEARNING_RATE,
    FLASH_ATTENTION_MIN_COMPUTE_CAP,
    get_disk_space_estimate,
    is_gated_model,
)

logger = logging.getLogger(__name__)


def get_model_size_from_name(model_name: str) -> Optional[float]:
    """
    Extract model size in billions from model name.

    Kept as a thin re-export — the implementation (and the much better
    config-based sizing) lives in src/vram_estimator.py.
    """
    from .vram_estimator import get_model_size_from_name as _impl
    return _impl(model_name)


def is_local_model_path(model_path: str) -> bool:
    """
    Determine if model_path is a local directory or a HuggingFace model ID.

    Args:
        model_path: Model identifier (local path or HF repo ID)

    Returns:
        True if it's a local path, False if it's a HuggingFace model ID
    """
    # store:<name> refs live in object storage, not on this disk
    if model_path.startswith("store:"):
        return False

    # Check for path indicators
    path = Path(model_path)

    # If it starts with ./ or ../ or /, it's definitely a path
    if model_path.startswith('./') or model_path.startswith('../') or model_path.startswith('/'):
        return True

    # If it contains backslashes (Windows paths)
    if '\\' in model_path:
        return True

    # If it contains path separators beyond a single slash (org/model format)
    # and has more than one slash, likely a path
    if model_path.count('/') > 1:
        return True

    # If it exists as a directory AND contains model files, it's a local path
    # This handles cases like "models" which could be either a directory or HF username
    if path.exists() and path.is_dir():
        # Check for typical model files
        has_model_files = (
            (path / "config.json").exists() or
            (path / "pytorch_model.bin").exists() or
            (path / "model.safetensors").exists() or
            any(path.glob("*.safetensors")) or
            any(path.glob("pytorch_model*.bin"))
        )
        if has_model_files:
            return True

    # Otherwise, assume it's a HuggingFace model ID (org/model or just model)
    return False


class ValidationError(Exception):
    """Raised when validation fails"""
    pass


class PreflightValidator:
    """
    Validates training configuration and system resources before starting training.
    Provides detailed error messages and warnings.
    """

    def __init__(self):
        self.warnings: List[str] = []
        self.errors: List[str] = []

    def validate_all(self, config: Any) -> Tuple[bool, Dict[str, Any]]:
        """
        Run all validation checks.

        Args:
            config: TrainingConfig instance

        Returns:
            Tuple of (is_valid, results_dict)
        """
        self.warnings = []
        self.errors = []

        results = {
            "valid": True,
            "warnings": [],
            "errors": [],
            "checks": {}
        }

        # Skip the LLM-specific checks (VRAM math via causal-LM size
        # tables, model-access via transformers AutoConfig, dataset
        # column validation, lora_r vs max_length warnings, "training
        # without 4-bit" advisory) when the job is a diffusion run.
        # Those checks are all written against the LLM training shape
        # and produce false-positive warnings for diffusion submits.
        # The diffusion runner has its own validation (dataset_jsonl_path
        # exists, adapter loads, LoRA targets resolve) inside the runner.
        is_diffusion = self._is_diffusion(config)

        is_remote = self._is_remote(config)

        if is_remote:
            checks: list = [
                ("Remote Config", lambda: self._check_remote_config(config)),
                ("Model Access", lambda: self._check_model_access(config)),
                ("Dataset Config", lambda: self._check_dataset_config(config)),
                ("Training Config", lambda: self._check_training_config(config)),
                ("Tokens", lambda: self._check_tokens(config)),
            ]
        else:
            checks: list = [
                ("GPU", self._check_gpu),
                ("Disk Space", lambda: self._check_disk_space(config)),
                ("Tokens", lambda: self._check_tokens(config)),
                ("Kernels", lambda: {"linear_attention": self._check_linear_attention_kernels(config)}),
                ("Dependencies", self._check_dependencies),
            ]
            if not is_diffusion:
                checks[1:1] = [
                    ("VRAM", lambda: self._check_vram(config)),
                    ("Model Access", lambda: self._check_model_access(config)),
                    ("Dataset Config", lambda: self._check_dataset_config(config)),
                    ("Training Config", lambda: self._check_training_config(config)),
                ]
            else:
                checks.append(("Diffusion Config", lambda: self._check_diffusion_config(config)))

        for check_name, check_func in checks:
            try:
                check_result = check_func()
                results["checks"][check_name] = {
                    "status": "pass" if check_result else "fail",
                    "details": check_result if isinstance(check_result, dict) else {}
                }
            except Exception as e:
                self.errors.append(f"{check_name} check failed: {str(e)}")
                results["checks"][check_name] = {
                    "status": "error",
                    "error": str(e)
                }

        # Compile results
        results["warnings"] = self.warnings
        results["errors"] = self.errors
        results["valid"] = len(self.errors) == 0

        return results["valid"], results

    def _is_diffusion(self, config: Any) -> bool:
        """Detect diffusion-mode jobs the same way training_runner does."""
        model_type = (getattr(config, "model_type", None) or "auto").lower()
        training_mode = (getattr(config, "training_mode", "") or "").lower()
        return model_type == "diffusion" or training_mode.startswith("diffusion_")

    def _is_remote(self, config: Any) -> bool:
        """Detect remote-execution jobs (run on rented compute)."""
        remote = getattr(config, "remote", None)
        return bool(remote and getattr(remote, "enabled", False))

    def _check_remote_config(self, config: Any) -> Dict[str, Any]:
        """Validate remote-execution prerequisites without provisioning."""
        from config import settings
        from src.remote.plan import check_remote_compatible

        details: Dict[str, Any] = {"provider": config.remote.provider}

        if config.remote.provider == "tinker":
            return self._check_tinker_config(config, settings, details)

        if config.remote.provider == "runpod" and not getattr(settings, "runpod_api_key", None):
            self.errors.append(
                "Remote execution requires RUNPOD_API_KEY in the server's .env "
                "(instances are provisioned on your own RunPod account)."
            )

        for problem in check_remote_compatible(config):
            self.errors.append(problem)

        from src.remote.plan import remote_artifact_location
        location = remote_artifact_location(settings)
        if location.error:
            self.errors.append(location.error)
        elif location.kind == "s3":
            # This branch only constructs a store; it never contacts storage or
            # calls the Hub. Reuse address validation without requiring HF auth.
            from src.remote.artifacts import ArtifactStoreError, store_for_job
            try:
                store_for_job(config, "preflight")
            except ArtifactStoreError as error:
                self.errors.append(str(error))
        elif location.kind == "hf_hub":
            if not config.hf_token and not config.remote.artifact_repo:
                self.errors.append(
                    "Configure ARTIFACT_STORE=external or provide an HF token / "
                    "remote.artifact_repo for the private HuggingFace artifact store."
                )

        if is_local_model_path(config.base_model):
            self.errors.append(
                f"Base model '{config.base_model}' is a local path, which remote workers "
                "can't reach. Push it with `merlina models push <dir> <name>` and use "
                "store:<name>, or use a HuggingFace Hub id."
            )
        if getattr(config, "publish_to_store", False):
            try:
                from src.remote.artifacts import model_store
                if getattr(model_store(), "tier", None) == "internal":
                    self.errors.append("publish_to_store on a remote run needs ARTIFACT_STORE=external "
                                       "(the merge worker publishes straight to R2).")
            except Exception as e:
                self.errors.append(f"publish_to_store: {e}")
        if str(config.base_model).startswith("store:"):
            from src.model_refs import remote_store_description
            try:
                remote_store_description(config.base_model)
            except Exception as e:
                self.errors.append(f"Base model '{config.base_model}': {e}")

        return details

    def _check_tinker_config(self, config: Any, settings: Any, details: Dict[str, Any]) -> Dict[str, Any]:
        """Tinker is a hosted API: no instances, no artifact store, SFT/DPO only.

        Datasets are tokenized on this machine, so local/uploaded sources are
        fine; the base model must be one Tinker hosts (a HuggingFace id).
        """
        from src.remote.providers.tinker import (build_tinker_plan, check_tinker_compatible,
                                                 format_usd, hf_model_id, is_free_tier,
                                                 live_enabled, resolve_cost_cap)

        problems = check_tinker_compatible(config)
        self.errors.extend(problems)
        if is_local_model_path(config.base_model) or str(config.base_model).startswith("store:"):
            self.errors.append(
                f"Base model '{config.base_model}' is not a HuggingFace id. Tinker trains "
                "only the base models it hosts."
            )
        details["hf_tokenizer"] = hf_model_id(config.base_model)
        details["free_tier"] = is_free_tier(config.base_model)
        fmt = (config.dataset.format.format_type or "").lower()
        if fmt in ("chatml", "llama3", "mistral", "qwen3", "custom"):
            self.warnings.append(
                f"format_type '{fmt}' renders rows with Merlina's built-in template, not the "
                f"chat template of '{hf_model_id(config.base_model)}'. Use format_type='tokenizer' "
                "to train in the format the model is served with.")
        live = details["live_enabled"] = live_enabled(settings)
        cap, cap_source = resolve_cost_cap(config, settings)
        details["cost_cap_usd"], details["cost_cap_source"] = cap, cap_source
        plan = build_tinker_plan(config, settings=settings) if not problems else None
        if plan is not None:
            details["est_cost_usd_upper"] = plan.est_cost_usd_upper
            details["tokens_exact"] = plan.tokens_exact

        if not live:
            self.warnings.append(
                "Tinker live runs are disabled (TINKER_LIVE_ENABLED is not set): this job "
                "will record a dry-run plan and stop without calling the Tinker API."
            )
            return details

        if not getattr(settings, "tinker_api_key", None):
            self.errors.append("Tinker runs require TINKER_API_KEY in the server's .env.")
        if cap is None:
            self.errors.append(
                "Live Tinker runs need a cost cap: set remote.max_cost_usd on the job or "
                "TINKER_MAX_COST_USD in the server's .env. Without one the run is refused."
            )
        elif plan is not None:
            cap_text = f"{format_usd(cap)} cost cap ({cap_source} setting)"
            if plan.free_tier:
                self.warnings.append(
                    f"Free-tier Tinker model '{config.base_model}': priced at $0 (LoRA rank <= 64). "
                    "Tinker's own free-tier limits still apply.")
            elif plan.pricing is None:
                self.errors.append(
                    f"No Tinker list price is known for '{config.base_model}', so the {cap_text} "
                    "can't be enforced and a live run is refused."
                )
            elif plan.est_cost_usd_upper is None:
                self.warnings.append(
                    f"Tinker cost can't be estimated from the config alone; the job tokenizes the "
                    f"dataset first and is refused if the estimate exceeds the {cap_text} or "
                    "can't be computed."
                )
            elif plan.est_cost_usd_upper > cap:
                self.errors.append(
                    f"Estimated Tinker cost up to {format_usd(plan.est_cost_usd_upper)} exceeds the "
                    f"{cap_text}. Raise the cap or shrink the run (max_samples, num_epochs, max_length)."
                )
            else:
                self.warnings.append(
                    f"Estimated Tinker cost up to {format_usd(plan.est_cost_usd_upper)}"
                    f"{'' if plan.tokens_exact else ' (every row at max_length)'}, within the "
                    f"{cap_text}. The run stops with state saved if its running estimate reaches the cap."
                )
        self.warnings.append(
            "Live Tinker run: the tokenized training data (prompts and responses) is sent to "
            "Thinking Machines' servers, and the trained weights stay there."
        )
        return details

    def _check_diffusion_config(self, config: Any) -> Dict[str, Any]:
        """Lightweight diffusion-specific sanity checks.

        Just surfaces the obvious "this job is going to fail at runtime"
        cases — does the dataset_jsonl_path exist if set, do we have any
        dataset source at all, do the targets look plausible. The real
        validation happens in the runner once Atelier loads the adapter.
        """
        import os
        details: Dict[str, Any] = {}

        # Need at least one dataset source.
        has_jsonl = bool(getattr(config, "dataset_jsonl_path", None))
        has_name = bool(getattr(config, "dataset_name", None))
        if not has_jsonl and not has_name:
            self.warnings.append(
                "Diffusion job without dataset_jsonl_path or dataset_name. "
                "An uploaded image dataset is also acceptable; otherwise the "
                "runner will fail at _materialize_image_dataset."
            )

        if has_jsonl:
            jsonl = os.path.expanduser(config.dataset_jsonl_path)
            if not os.path.exists(jsonl):
                self.errors.append(
                    f"dataset_jsonl_path does not exist: {jsonl} "
                    "(paths are resolved on the machine running Merlina, not the "
                    "API client — remote clients should upload via POST "
                    "/dataset/upload-images or use dataset_name instead)"
                )
            else:
                details["dataset_jsonl_path"] = jsonl

        # LoRA rank sanity (different threshold than LLM — high rank is
        # routine for diffusion, no need to warn at 64+).
        lora_rank = getattr(config, "lora_rank", None) or getattr(config, "lora_r", None)
        if lora_rank and lora_rank > 512:
            self.warnings.append(
                f"Diffusion LoRA rank ({lora_rank}) is very high; 32–256 is the usual range. "
                "Higher ranks risk overfit on small image corpora."
            )

        details["model_type"] = "diffusion"
        return details

    def _check_gpu(self) -> Dict[str, Any]:
        """Check GPU availability and capabilities"""
        if not torch.cuda.is_available():
            self.errors.append("CUDA is not available. GPU training requires CUDA.")
            return {"available": False}

        gpu_count = torch.cuda.device_count()
        gpu_info = []

        for i in range(gpu_count):
            props = torch.cuda.get_device_properties(i)
            gpu_info.append({
                "id": i,
                "name": props.name,
                "compute_capability": f"{props.major}.{props.minor}",
                "total_memory_gb": props.total_memory / (1024**3)
            })

            # Check compute capability for flash attention using constant
            if props.major < FLASH_ATTENTION_MIN_COMPUTE_CAP:
                self.warnings.append(
                    f"GPU {i} ({props.name}) has compute capability {props.major}.{props.minor}. "
                    f"Flash Attention 2 requires {FLASH_ATTENTION_MIN_COMPUTE_CAP}.0+ (Ampere or newer). "
                    "Will fall back to eager attention."
                )

        logger.info(f"Found {gpu_count} GPU(s): {[g['name'] for g in gpu_info]}")

        # Unified-memory detection (DGX Spark / Grace-Blackwell, GH200, Jetson)
        from src.memory_guard import detect_unified_memory
        unified = detect_unified_memory()
        if unified.is_unified:
            self.warnings.append(
                f"Unified-memory system detected ({unified.reason}): GPU and system RAM "
                "share one pool, so a training memory spike can freeze the whole machine "
                "instead of raising a clean CUDA OOM. Merlina's memory guard will cap the "
                "CUDA allocator and stop training if free system RAM runs low "
                "(see MEMORY_GUARD_* settings in .env)."
            )

        return {
            "available": True,
            "count": gpu_count,
            "devices": gpu_info,
            "unified_memory": unified.to_dict()
        }

    def _check_vram(self, config: Any) -> Dict[str, Any]:
        """Check if available VRAM is sufficient with detailed estimation.

        Uses the architecture-aware estimator in src/vram_estimator.py: the
        model's real config.json (local dir or HF Hub cache) supplies hidden
        size, layer count, and — critically — vocab size, so the estimate
        reflects what actually OOMs (logits memory, activations, reference
        models) instead of a name-regex guess.
        """
        if not torch.cuda.is_available():
            return {"skipped": "No GPU available"}

        from .vram_estimator import estimate_vram, get_model_profile, suggest_reductions

        hf_token = getattr(config, "hf_token", None) or os.getenv("HF_TOKEN")
        profile = get_model_profile(config.base_model, hf_token=hf_token)

        if profile is None:
            self.warnings.append(
                f"Could not determine the size of '{config.base_model}' (no "
                "readable config.json and no size in the name). Please ensure "
                "you have sufficient GPU memory."
            )
            # Without a model profile the crude batch×sequence guard is the
            # only protection left, so apply it here.
            batch_seq_product = config.batch_size * config.max_length
            if batch_seq_product > 8192:
                self.warnings.append(
                    f"Large batch×sequence product ({config.batch_size}×{config.max_length}"
                    f"={batch_seq_product}). This may cause OOM. Consider reducing "
                    f"batch_size to 1 or max_length to {4096 // config.batch_size}."
                )
            return {"estimate_unavailable": True, "model_size_detected": False}

        # Check available VRAM
        gpu = torch.cuda.get_device_properties(0)
        available_vram = gpu.total_memory / (1024**3)

        # On unified-memory systems (DGX Spark / Grace-Blackwell) the GPU
        # reports the whole shared pool as device memory, but part of it is
        # already used by the OS and other processes, and the memory guard
        # reserves a slice for the host. Budget against what's actually
        # free, not the raw pool size — an over-optimistic estimate here is
        # what lets a job launch that later crashes the entire machine.
        from src.memory_guard import detect_unified_memory, effective_reserve_gb
        unified = detect_unified_memory()
        if unified.is_unified:
            try:
                from config import get_settings
                reserve_setting = float(get_settings().memory_guard_reserve_gb)
            except Exception:
                from src.memory_guard import DEFAULT_RESERVE_GB
                reserve_setting = DEFAULT_RESERVE_GB
            reserve = effective_reserve_gb(available_vram, reserve_setting)
            system_available = psutil.virtual_memory().available / (1024**3)
            available_vram = max(0.0, min(available_vram - reserve, system_available - reserve))

        # Architecture-aware estimation with per-component breakdown
        estimate = estimate_vram(
            profile,
            batch_size=config.batch_size,
            max_length=config.max_length,
            training_mode=getattr(config, "training_mode", "orpo"),
            use_4bit=config.use_4bit,
            use_lora=config.use_lora,
            lora_r=getattr(config, "lora_r", 64),
            target_modules=getattr(config, "target_modules", None),
            modules_to_save=getattr(config, "modules_to_save", None),
            gradient_checkpointing=getattr(config, "gradient_checkpointing", False),
            optimizer_type=getattr(config, "optimizer_type", "paged_adamw_8bit"),
            attn_implementation=getattr(config, "attn_implementation", "auto"),
            use_liger=getattr(config, "use_liger", False),
        )
        estimated_vram = estimate.total_gb
        model_size = round((profile.num_params or 0) / 1e9, 1)

        # Warn about full precision memory usage
        if not config.use_4bit:
            self.warnings.append(
                f"Training without 4-bit quantization will require significantly more VRAM (~{estimated_vram:.1f}GB estimated). "
                "Consider enabling 4-bit quantization to reduce memory usage."
            )

        # Check if sufficient. Suggestions are ranked by which component
        # actually dominates the estimate (activations vs logits vs states).
        if available_vram < estimated_vram:
            suggestion_text = ", ".join(suggest_reductions(estimate, config))
            self.errors.append(
                f"Insufficient VRAM: Training ~{model_size}B model requires ~{estimated_vram:.1f}GB "
                f"(largest consumer: {estimate.dominant_component()} at "
                f"~{estimate.breakdown.get(estimate.dominant_component(), 0):.1f}GB), "
                f"but only {available_vram:.1f}GB available. Try: {suggestion_text}."
            )
        elif available_vram < estimated_vram * 1.2:
            suggestion_text = ", ".join(suggest_reductions(estimate, config)[:2])
            self.warnings.append(
                f"VRAM is tight: ~{estimated_vram:.1f}GB estimated, {available_vram:.1f}GB available. "
                f"Training may fail. Consider: {suggestion_text}."
            )

        if estimate.confidence == "low":
            self.warnings.append(
                f"VRAM estimate is low-confidence: could not read config.json for "
                f"'{config.base_model}', so the architecture was guessed from the name."
            )

        return {
            "available_gb": round(available_vram, 2),
            "estimated_required_gb": round(estimated_vram, 2),
            "model_size_billions": model_size,
            "breakdown_gb": {k: round(v, 2) for k, v in estimate.breakdown.items()},
            "confidence": estimate.confidence,
            "notes": estimate.notes,
            "model_profile": profile.to_dict(),
            "sufficient": available_vram >= estimated_vram,
            "unified_memory": unified.is_unified
        }

    def _check_linear_attention_kernels(self, config: Any) -> None:
        """Warn when a hybrid linear-attention model will train on the reference path.

        Qwen3.5/3.6/3.8 and friends interleave linear-attention layers with full-attention ones.
        Those layers have a fused training path that is off unless both optional kernels are
        installed, and nothing in the loss curve reveals which path ran — a run that takes seven
        times longer than it needs to looks entirely normal.

        Measured on ReAligned-Qwen3.5-4B, 4096 tokens, batch 1, gradient checkpointing on,
        steady-state step after warm-up:

            torch fallback         13.67 s/step
            fla + causal_conv1d     1.84 s/step     7.4x

        Equivalence checked on identical input: cosine 0.99996 in float64, differences at bf16
        round-off.
        """
        from .vram_estimator import get_model_profile

        hf_token = getattr(config, "hf_token", None) or os.getenv("HF_TOKEN")
        try:
            profile = get_model_profile(config.base_model, hf_token=hf_token)
        except Exception:
            return
        if not profile or profile.linear_attention_layers <= 0:
            return

        missing = []
        for module, hint in (
            ("fla", "pip install flash-linear-attention"),
            ("causal_conv1d", "pip install --no-build-isolation causal-conv1d"),
        ):
            try:
                __import__(module)
            except ImportError:
                missing.append((module, hint))
        if not missing:
            return

        names = ", ".join(m for m, _ in missing)
        hints = "; ".join(h for _, h in missing)
        self.warnings.append(
            f"{config.base_model} has {profile.linear_attention_layers} linear-attention layers, "
            f"but {names} is not installed, so training falls back to the reference "
            f"implementation (~7x slower per step, measured). Install with: {hints}"
        )

    def _check_disk_space(self, config: Any) -> Dict[str, Any]:
        """Check available disk space for model checkpoints."""
        output_dir = Path(f"./models/{config.output_name}")
        output_dir.parent.mkdir(parents=True, exist_ok=True)

        # Get disk usage with error handling for unusual filesystems
        try:
            disk_usage = psutil.disk_usage(str(output_dir.parent))
            available_gb = disk_usage.free / (1024**3)
        except (OSError, IOError) as e:
            self.warnings.append(
                f"Could not check disk space at {output_dir.parent}: {e}"
            )
            return {"error": str(e)}

        # Estimate space needed using constants
        estimated_space = get_disk_space_estimate(config.base_model)

        if available_gb < estimated_space:
            self.errors.append(
                f"Insufficient disk space: Need ~{estimated_space}GB, "
                f"but only {available_gb:.1f}GB available at {output_dir.parent}"
            )
        elif available_gb < estimated_space * 1.5:
            self.warnings.append(
                f"Low disk space: {available_gb:.1f}GB available. "
                f"Training may require ~{estimated_space}GB for checkpoints and final model."
            )

        return {
            "available_gb": available_gb,
            "estimated_required_gb": estimated_space,
            "sufficient": available_gb >= estimated_space
        }

    def _check_model_access(self, config: Any) -> Dict[str, Any]:
        """Check if model is accessible (local path or HuggingFace)"""
        model_path = config.base_model
        remote = getattr(config, "remote", None)
        if (remote is not None and getattr(remote, "enabled", False)
                and getattr(remote, "provider", None) == "tinker" and isinstance(model_path, str)):
            # Tinker ids carry a variant suffix (org/Model:peft:65536:free); the
            # tokenizer and config the run loads live in the bare HF repo.
            from src.remote.providers.tinker import hf_model_id
            model_path = hf_model_id(model_path)
        if isinstance(model_path, str) and model_path.startswith("store:"):
            return self._check_store_model(model_path)
        is_local = is_local_model_path(model_path)

        if is_local:
            # Validate local model path
            model_dir = Path(model_path)

            if not model_dir.exists():
                self.errors.append(
                    f"Local model path '{model_path}' does not exist. "
                    "Please provide a valid directory path."
                )
                return {
                    "model": model_path,
                    "is_local": True,
                    "exists": False,
                    "has_config": False
                }

            if not model_dir.is_dir():
                self.errors.append(
                    f"Local model path '{model_path}' is not a directory."
                )
                return {
                    "model": model_path,
                    "is_local": True,
                    "exists": True,
                    "has_config": False
                }

            # Check for required model files
            config_file = model_dir / "config.json"
            if not config_file.exists():
                self.warnings.append(
                    f"Local model path '{model_path}' does not contain config.json. "
                    "This may cause loading issues."
                )

            return {
                "model": model_path,
                "is_local": True,
                "exists": True,
                "has_config": config_file.exists()
            }
        else:
            # HuggingFace model ID. In offline mode the Hub is unreachable,
            # so the model must already be in the local cache — an uncached
            # id is a guaranteed download failure, caught here instead of
            # mid-job. Gated-model token checks only matter when a download
            # could actually happen, so they're skipped offline.
            from src.local_models import is_model_cached, offline_mode_active

            if offline_mode_active():
                cached = is_model_cached(model_path)
                if not cached:
                    # A MODEL_MIRROR copy (pulled before, or still reachable in
                    # the store) loads without the Hub.
                    from src.model_mirror import mirror_enabled, mirror_name
                    from src.model_refs import cached_ref_path
                    cached = mirror_enabled() and bool(
                        cached_ref_path(f"store:{mirror_name(model_path)}"))
                if not cached:
                    self.errors.append(
                        f"Offline mode is enabled but model '{model_path}' was not found "
                        "in the local HuggingFace cache. Download it first (disable offline "
                        "mode), use a local directory path, or pick a model from GET /models/local."
                    )
                return {
                    "model": model_path,
                    "is_local": False,
                    "offline_mode": True,
                    "cached": cached
                }

            # Online: check for gated models using constants
            model_is_gated = is_gated_model(model_path)

            if model_is_gated and not config.hf_token:
                self.errors.append(
                    f"Model '{model_path}' is gated and requires a HuggingFace token. "
                    "Please provide hf_token in the configuration or set HF_TOKEN environment variable."
                )

            return {
                "model": model_path,
                "is_local": False,
                "is_gated": model_is_gated,
                "has_token": bool(config.hf_token or os.getenv("HF_TOKEN"))
            }

    def _check_store_model(self, ref: str) -> Dict[str, Any]:
        """A store: base model must exist in the store, or be cached locally
        when the store is unreachable (the loader falls back to the cache)."""
        from src.model_refs import ModelRefError, cached_ref_path, store_name
        try:
            name = store_name(ref)
        except ModelRefError as e:
            self.errors.append(str(e))
            return {"model": ref, "store": True, "exists": False}
        try:
            from src.remote.artifacts import model_store
            store = model_store()
            exists = store.exists(name)
        except FileNotFoundError:
            exists = False
        except Exception as e:
            cached = cached_ref_path(ref)
            if cached:
                self.warnings.append(f"Model store unreachable ({e}); training will use the "
                                     f"cached copy of {ref}.")
                return {"model": ref, "store": True, "exists": True, "cached": True}
            self.errors.append(f"Can't reach the model store for {ref} ({e}) and it isn't cached.")
            return {"model": ref, "store": True, "exists": False}
        if not exists:
            hint = (f" or `merlina models mirror {name[3:]}`" if name.startswith("hf/") else "")
            self.errors.append(f"No model {name!r} in the store (models/{name}). Push it with "
                               f"`merlina models push <dir> {name}`{hint}.")
        return {"model": ref, "store": True, "exists": exists}

    def _hf_mirror_available(self, source: Any) -> bool:
        """Whether a missing/gated HF dataset would still load from its
        internal-store mirror (mirroring on, and a mirrored copy exists)."""
        if source is None:
            return False
        try:
            from dataset_handlers.factory import default_internal_store, default_prefer_internal
            from dataset_handlers.internal_store import LATEST
            from dataset_handlers.mirror import mirror_name
            if not (getattr(source, "prefer_internal", False) or default_prefer_internal()):
                return False
            store = default_internal_store()
            if store is None:
                return False
            name = mirror_name(source.repo_id, getattr(source, "config_name", None),
                               getattr(source, "split", None) or "train")
            return store.exists(name, LATEST)
        except Exception as e:
            logger.debug(f"Mirror lookup failed: {e}")
            return False

    def _check_hf_dataset_resolves(self, repo_id: str, hf_token: Optional[str], label: str,
                                   source: Any = None) -> None:
        """Verify an HF Hub dataset id actually resolves before GPU time is spent.

        Unresolvable repos are hard errors (this is exactly the case where a
        job would otherwise fail — or worse, silently fall back — at load
        time), unless mirroring is on and the internal store holds a copy:
        the loader serves the mirror when the Hub can't resolve the repo.
        Network / hub outages only warn, so offline setups serving from the
        local HF cache aren't blocked.
        """
        try:
            from huggingface_hub import HfApi
            from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError
        except ImportError:
            self.warnings.append(
                f"huggingface_hub not importable — could not verify that {label} "
                f"'{repo_id}' exists on the Hub."
            )
            return

        def mirrored(problem: str) -> bool:
            if not self._hf_mirror_available(source):
                return False
            self.warnings.append(
                f"{label} '{repo_id}' is {problem} on the HuggingFace Hub; training will "
                "use the mirrored copy in the internal dataset store.")
            return True

        try:
            HfApi().dataset_info(repo_id, token=hf_token or None, timeout=10.0)
        except GatedRepoError:
            if mirrored("gated"):
                return
            self.errors.append(
                f"{label} '{repo_id}' is gated and the provided hf_token does not "
                "grant access. Accept the dataset's terms on huggingface.co and/or "
                "provide a valid hf_token."
            )
        except RepositoryNotFoundError:
            if mirrored("not found"):
                return
            self.errors.append(
                f"{label} '{repo_id}' does not resolve on the HuggingFace Hub. "
                "Check the id for typos, or provide hf_token if it is a private "
                "dataset."
            )
        except Exception as e:
            self.warnings.append(
                f"Could not verify {label} '{repo_id}' on the Hub "
                f"({type(e).__name__}: {e}). If the dataset is not already in the "
                "local HF cache, the job will fail at load time."
            )

    def _check_dataset_config(self, config: Any) -> Dict[str, Any]:
        """Validate dataset configuration"""
        dataset_source = config.dataset.source
        hf_token = getattr(config, "hf_token", None)

        # Diffusion-only dataset fields on a text-mode job would be silently
        # ignored by every text runner — the job would train on
        # dataset.source (or nothing) instead of the corpus the user named.
        # TrainingConfig validation resolves/rejects these for API submits;
        # this catches configs that reached the validator some other way.
        cfg_dataset_name = getattr(config, "dataset_name", None)
        if cfg_dataset_name and cfg_dataset_name != dataset_source.repo_id:
            self.errors.append(
                f"dataset_name ('{cfg_dataset_name}') is set but this text-mode job "
                f"would train on dataset.source ('{dataset_source.repo_id}'). "
                "Set dataset.source.repo_id to the intended dataset."
            )
        if getattr(config, "dataset_jsonl_path", None):
            self.errors.append(
                "dataset_jsonl_path is a diffusion-only field and is ignored by "
                "text training modes — use dataset.source instead."
            )

        if dataset_source.source_type == "huggingface":
            if not dataset_source.repo_id:
                self.errors.append(
                    "No dataset configured: HuggingFace dataset requires "
                    "dataset.source.repo_id (there is no default dataset)."
                )
            else:
                self._check_hf_dataset_resolves(
                    dataset_source.repo_id, hf_token, "Dataset", source=dataset_source
                )

        elif dataset_source.source_type == "local_file":
            if not dataset_source.file_path:
                self.errors.append("Local file dataset requires file_path")
            elif not Path(dataset_source.file_path).exists():
                self.errors.append(f"Dataset file not found: {dataset_source.file_path}")

        elif dataset_source.source_type == "upload":
            if not dataset_source.dataset_id:
                self.errors.append("Upload dataset requires dataset_id")

        elif dataset_source.source_type == "internal":
            self._check_internal_dataset_source(dataset_source, remote=self._is_remote(config))

        else:
            self.errors.append(f"Invalid dataset source_type: {dataset_source.source_type}")

        # Additional / eval sources: same resolution guarantee as the primary.
        extra_sources = list(getattr(config.dataset, "additional_sources", None) or [])
        eval_source = getattr(config.dataset, "eval_source", None)
        if eval_source is not None:
            extra_sources.append(eval_source)
        for extra in extra_sources:
            source_type = getattr(extra, "source_type", None)
            if source_type == "huggingface":
                repo_id = getattr(extra, "repo_id", None)
                if not repo_id:
                    self.errors.append("Additional HuggingFace dataset source requires repo_id")
                else:
                    self._check_hf_dataset_resolves(repo_id, hf_token, "Additional dataset", source=extra)
            elif source_type == "local_file":
                file_path = getattr(extra, "file_path", None)
                if not file_path:
                    self.errors.append("Additional local file dataset source requires file_path")
                elif not Path(file_path).exists():
                    self.errors.append(f"Additional dataset file not found: {file_path}")
            elif source_type == "internal":
                self._check_internal_dataset_source(extra, remote=self._is_remote(config))
            elif source_type == "upload" and not getattr(extra, "dataset_id", None):
                self.errors.append("Additional upload dataset source requires dataset_id")

        # Check format
        dataset_format = config.dataset.format

        if dataset_format.format_type == "custom":
            if not dataset_format.custom_templates:
                self.errors.append("Custom format requires custom_templates")

        return {
            "source_type": dataset_source.source_type,
            "format_type": dataset_format.format_type
        }

    def _check_internal_dataset_source(self, source: Any, *, remote: bool) -> None:
        """Check availability and remote export policy without revealing store errors."""
        from dataset_handlers.internal_store import parse_swl_uri, InternalStoreError
        from dataset_handlers.factory import default_internal_store
        from src.remote.inputs import pinned_internal_uri, RemoteInputError
        uri = getattr(source, "uri", None) or getattr(source, "repo_id", None) or ""
        try:
            name, revision = pinned_internal_uri(uri) if remote else parse_swl_uri(uri)
        except (InternalStoreError, RemoteInputError):
            self.errors.append("Internal dataset requires a valid "
                               + ("non-private pinned swl:// URI" if remote else "swl:// URI"))
            return
        try:
            store = default_internal_store()
            if store is None:
                self.errors.append("Internal dataset storage is not configured")
                return
            manifest = store.get_manifest(name, revision)
            if manifest.name != name or (remote and manifest.rev != revision):
                self.errors.append("Internal dataset manifest does not match its requested revision")
            if remote and manifest.is_private():
                self.errors.append("Private internal datasets cannot be exported to remote workers")
            if remote and manifest.format != "parquet":
                self.errors.append("Remote internal datasets require Parquet format")
        except Exception:
            # Store exceptions can include source addresses, paths and keys.
            self.errors.append("Internal dataset revision is unavailable")

    def _base_model_type(self, config: Any) -> Optional[str]:
        """The base model's `model_type`, from a local/cached config.json or the store. None if unknown."""
        from src.model_families import model_type_of
        base = getattr(config, "base_model", None)
        if not isinstance(base, str):
            return None
        if base.startswith("store:"):
            try:
                from src.model_refs import cached_ref_path, store_name
                cached = cached_ref_path(base)
                if cached:
                    return model_type_of(cached)
                from src.remote.artifacts import model_store
                return json.loads(model_store().read_file(store_name(base), "config.json")).get("model_type")
            except Exception as e:
                logger.debug(f"Store config lookup failed for {base}: {e}")
                return None
        return model_type_of(base)

    def _check_model_family(self, config: Any) -> None:
        """Architecture-specific requirements (see src/model_families.py)."""
        from src.model_families import DEEPSEEK_V4
        if self._base_model_type(config) != DEEPSEEK_V4:
            return
        dataset = getattr(config, "dataset", None)
        fmt = getattr(getattr(dataset, "format", None), "format_type", None)
        if fmt and fmt not in ("tokenizer", "raw"):
            self.errors.append(
                f"DeepSeek-V4 has no chat template of its own; train with format 'tokenizer' "
                f"(it renders with DeepSeek's reference encoder, as vLLM does) or 'raw' for "
                f"pre-rendered rows, not {fmt!r}.")
        if not self._is_remote(config):
            from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
            if DEEPSEEK_V4 not in CONFIG_MAPPING_NAMES:
                import transformers
                self.errors.append(
                    f"transformers {transformers.__version__} can't load DeepSeek-V4; "
                    "upgrade to 5.20.1 or later (pip install -U 'transformers>=5.20.1').")
        if getattr(config, "use_lora", True) and getattr(config, "use_4bit", False):
            self.warnings.append(
                "DeepSeek-V4 checkpoints are FP8; 4-bit loading re-quantizes them with bitsandbytes, "
                "which hasn't been validated for this architecture.")

    def _check_training_config(self, config: Any) -> Dict[str, Any]:
        """Validate training hyperparameters using configurable thresholds."""
        issues = []
        self._check_model_family(config)

        # Check LoRA config using constants (only when LoRA is enabled)
        if getattr(config, "use_lora", True):
            if config.lora_r > MAX_RECOMMENDED_LORA_RANK:
                self.warnings.append(
                    f"LoRA rank ({config.lora_r}) is very high. Consider using 64-128 for most cases."
                )

            if config.lora_r < 8:
                self.warnings.append(
                    f"LoRA rank ({config.lora_r}) is very low. "
                    "This may limit model capacity. Consider using at least 16-32 for meaningful adaptation."
                )

            # Check LoRA alpha ratio
            if config.lora_alpha < config.lora_r:
                self.warnings.append(
                    f"LoRA alpha ({config.lora_alpha}) is less than rank ({config.lora_r}). "
                    "Typically alpha should be 1-2x the rank for stable training."
                )

        # Check batch size and gradient accumulation using constants
        effective_batch_size = calculate_effective_batch_size(
            config.batch_size, config.gradient_accumulation_steps
        )
        if effective_batch_size < MIN_EFFECTIVE_BATCH_SIZE:
            self.warnings.append(
                f"Effective batch size ({effective_batch_size}) is very small. "
                "Consider increasing gradient_accumulation_steps for more stable training."
            )

        if effective_batch_size > MAX_EFFECTIVE_BATCH_SIZE:
            self.warnings.append(
                f"Effective batch size ({effective_batch_size}) is very large. "
                "This may require significant memory and could lead to worse generalization."
            )

        # Check learning rate using constants
        if config.learning_rate > MAX_RECOMMENDED_LEARNING_RATE:
            self.warnings.append(
                f"Learning rate ({config.learning_rate}) is high for fine-tuning. "
                "Consider using 1e-5 to 1e-4 for LoRA fine-tuning."
            )

        if config.learning_rate < 1e-7:
            self.warnings.append(
                f"Learning rate ({config.learning_rate}) is very low. "
                "Training may be extremely slow or not converge."
            )

        # ===== Sequence Length Checks =====
        # max_prompt_length=None is "auto": each row's prompt gets max_length minus its
        # response (response capped at half), measured on the real data at train time.
        max_prompt_length = getattr(config, "max_prompt_length", None)
        if max_prompt_length:
            if max_prompt_length >= config.max_length:
                self.errors.append(
                    f"max_prompt_length ({max_prompt_length}) must be less than "
                    f"max_length ({config.max_length})"
                )

            completion_length = config.max_length - max_prompt_length
            if completion_length < 128:
                self.warnings.append(
                    f"Completion length is only {completion_length} tokens "
                    f"(max_length {config.max_length} - max_prompt_length {max_prompt_length}). "
                    "This may truncate responses during training."
                )
        else:
            completion_length = None

        # ===== Output Name Validation =====
        output_name = config.output_name
        if output_name:
            import re
            # Check for invalid characters
            if not re.match(r'^[a-zA-Z0-9._-]+$', output_name):
                hint = (
                    " To upload under an organization, leave the org out of the "
                    "name and set the HuggingFace namespace instead."
                    if "/" in output_name else ""
                )
                self.errors.append(
                    f"Output name '{output_name}' contains invalid characters. "
                    "Use only letters, numbers, underscores, hyphens, and periods."
                    + hint
                )

            # Check length
            if len(output_name) > 100:
                self.warnings.append(
                    f"Output name is very long ({len(output_name)} chars). "
                    "Consider using a shorter name to avoid path length issues."
                )

            if len(output_name) < 3:
                self.warnings.append(
                    f"Output name '{output_name}' is very short. "
                    "Consider using a more descriptive name."
                )

        # ===== Liger Kernel availability =====
        if getattr(config, "use_liger", False):
            try:
                import liger_kernel  # noqa: F401
            except ImportError:
                self.errors.append(
                    "use_liger is enabled but the 'liger-kernel' package is not installed. "
                    "Install with: pip install liger-kernel"
                )

        return {
            "effective_batch_size": effective_batch_size,
            # None in auto mode: the prompt/response split is decided per row at train time.
            "completion_length": completion_length,
            "lora_enabled": config.use_lora,
            "issues": issues
        }

    def _check_tokens(self, config: Any) -> Dict[str, Any]:
        """Check for required API tokens"""
        checks = {}

        # W&B token
        if config.use_wandb:
            wandb_key = config.wandb_key or os.getenv("WANDB_API_KEY")
            if not wandb_key:
                self.warnings.append(
                    "W&B logging enabled but no WANDB_API_KEY found. "
                    "Training will proceed but metrics won't be logged to W&B."
                )
            checks["wandb"] = bool(wandb_key)

        # HF token
        if config.push_to_hub:
            hf_token = config.hf_token or os.getenv("HF_TOKEN")
            if not hf_token:
                self.errors.append(
                    "Push to HuggingFace Hub enabled but no hf_token provided. "
                    "Provide hf_token in config or set HF_TOKEN environment variable."
                )
            checks["huggingface"] = bool(hf_token)

            namespace_check = self._check_hf_namespace(config, hf_token)
            if namespace_check is not None:
                checks["huggingface_namespace"] = namespace_check

        return checks

    def _check_hf_namespace(self, config: Any, hf_token: Optional[str]) -> Optional[Dict[str, Any]]:
        """Verify the requested upload namespace is one the token can push to.

        Best-effort and warning-only: a network hiccup here must not block a
        training run. Returns None when there's nothing to check.
        """
        namespace = getattr(config, "hf_namespace", None)
        if not namespace or not hf_token:
            return None

        from src.hf_namespaces import list_namespaces, normalize_namespace, resolve_hub_repo_id

        namespace = normalize_namespace(namespace)
        result: Dict[str, Any] = {
            "namespace": namespace,
            "repo_id": resolve_hub_repo_id(config.output_name, namespace),
        }

        try:
            available = list_namespaces(hf_token)
        except Exception as exc:
            logger.debug(f"Could not verify HuggingFace namespace: {exc}")
            result["verified"] = False
            return result

        names = {entry["name"] for entry in available.get("namespaces", [])}
        writable = {
            entry["name"] for entry in available.get("namespaces", [])
            if entry.get("can_write", True)
        }
        result["verified"] = True

        if namespace not in names:
            self.warnings.append(
                f"HuggingFace namespace '{namespace}' is not one of this token's "
                f"namespaces ({', '.join(sorted(names)) or 'none'}). The upload "
                "will likely fail — pick an org you belong to."
            )
            result["accessible"] = False
        elif namespace not in writable:
            self.warnings.append(
                f"Your role in '{namespace}' looks read-only. The upload may be "
                "rejected — you need write access to create repos there."
            )
            result["accessible"] = True
            result["writable"] = False
        else:
            result["accessible"] = True
            result["writable"] = True

        return result

    def _check_dependencies(self) -> Dict[str, Any]:
        """Check for required dependencies"""
        issues = []

        # Check torch version (>= 2.5.0 required for transformers 5.x)
        torch_version = tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2])
        if torch_version < (2, 5):
            self.errors.append(
                f"PyTorch {torch.__version__} is too old. Requires >= 2.5.0 for "
                "transformers 5.x (set_submodule support). Upgrade with:\n"
                "  pip install torch torchvision torchaudio --index-url "
                "https://download.pytorch.org/whl/cu128"
            )

        # Check torch/torchvision version mismatch
        try:
            import torchvision
            tv_torch = torchvision._C_tests if False else None  # just need the import
            # torchvision encodes expected torch version in its build
            tv_version = torchvision.__version__.split('+')[0]
            torch_base = torch.__version__.split('+')[0]
            # Quick sanity check: try calling a torchvision op
            try:
                torch.ops.torchvision.nms  # noqa: B018
            except (RuntimeError, AttributeError):
                self.errors.append(
                    f"torchvision {torchvision.__version__} is incompatible with "
                    f"torch {torch.__version__}. Reinstall them together:\n"
                    "  pip install torch torchvision torchaudio --index-url "
                    "https://download.pytorch.org/whl/cu128"
                )
        except ImportError:
            pass

        # Check for flash attention (optional but recommended)
        try:
            import flash_attn
            flash_available = True
        except ImportError:
            flash_available = False
            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                if props.major >= 8:
                    self.warnings.append(
                        "Flash Attention not installed but GPU supports it. "
                        "Install with: pip install flash-attn --no-build-isolation"
                    )

        # Check for xformers (optional)
        try:
            import xformers
            xformers_available = True
        except ImportError:
            xformers_available = False

        llama_cpp_info = self._check_llama_cpp()

        return {
            "flash_attention": flash_available,
            "xformers": xformers_available,
            "llama_cpp": llama_cpp_info,
            "issues": issues
        }

    def _check_llama_cpp(self) -> Dict[str, Any]:
        """
        Report llama.cpp availability. Purely informational — missing binaries
        surface as a single warning so GGUF export / synthetic-data features
        can be grayed out in the UI without blocking training.
        """
        from .llama_cpp_resolver import resolve_llama_cpp

        resolution = resolve_llama_cpp()

        if not resolution.available:
            # Only propagate the top-level hint, not the per-binary noise.
            if resolution.warnings:
                self.warnings.append(resolution.warnings[0])

        return resolution.to_dict()


def validate_config(config: Any) -> Tuple[bool, Dict[str, Any]]:
    """
    Convenience function to validate a training config.

    Args:
        config: TrainingConfig instance

    Returns:
        Tuple of (is_valid, results_dict)
    """
    validator = PreflightValidator()
    return validator.validate_all(config)
