"""
Shared utility functions for Merlina training system.

This module consolidates common utilities used across multiple modules
to avoid code duplication and ensure consistency.
"""

import json
import os
import re
import torch
import logging
from collections import OrderedDict
from dataclasses import fields as dataclass_fields, is_dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)


# Opt-in grimoire features exposed via Merlina's config. Each entry maps the
# kwarg name to the value it takes when the user hasn't enabled the feature —
# if the installed grimoire lacks the field AND the user actively set it, we
# raise instead of silently dropping.
_GRIMOIRE_OPT_IN_FEATURES: dict[str, Any] = {
    "torch_compile": False,
    "use_liger": False,
    "neftune_alpha": None,
    "eval_on_start": False,
    "freeze_modules": None,
}


def build_grimoire_config(config_cls, **kwargs):
    """Instantiate grimoire's TrainingConfig, tolerating older grimoire versions.

    Merlina exposes training flags (e.g. torch_compile, use_liger) that newer
    grimoire releases accept as TrainingConfig fields. If the installed
    grimoire predates those fields, passing them raises TypeError. This helper
    filters kwargs to the fields actually declared on the supplied dataclass.

    Safety rule: if the user *explicitly* enabled an opt-in feature (see
    ``_GRIMOIRE_OPT_IN_FEATURES``) that the installed grimoire does not
    support, we raise a clear RuntimeError rather than silently ignoring the
    request. Defaults are dropped quietly with a debug log.
    """
    if not is_dataclass(config_cls):
        raise TypeError(f"Expected a dataclass, got {config_cls!r}")

    supported = {f.name for f in dataclass_fields(config_cls)}
    unsupported = set(kwargs) - supported

    enabled_but_missing = [
        name
        for name in unsupported
        if name in _GRIMOIRE_OPT_IN_FEATURES
        and kwargs[name] != _GRIMOIRE_OPT_IN_FEATURES[name]
    ]
    if enabled_but_missing:
        raise RuntimeError(
            "Installed grimoire TrainingConfig is missing fields that you "
            f"enabled: {sorted(enabled_but_missing)}. Upgrade grimoire or "
            "disable these features in your training config."
        )

    if unsupported:
        logger.debug(
            "Dropping grimoire TrainingConfig kwargs not supported by the "
            "installed version: %s",
            sorted(unsupported),
        )

    filtered = {k: v for k, v in kwargs.items() if k in supported}
    return config_cls(**filtered)


def get_num_gpus() -> int:
    """
    Get the number of GPUs available for training.

    Returns:
        Number of available GPUs, minimum of 1 for calculations
        that require at least one device.
    """
    if torch.cuda.is_available():
        return max(1, torch.cuda.device_count())
    return 1


def calculate_effective_batch_size(
    batch_size: int,
    gradient_accumulation_steps: int,
    num_gpus: Optional[int] = None
) -> int:
    """
    Calculate the effective batch size accounting for gradient accumulation and multiple GPUs.

    The effective batch size determines the actual number of samples used for
    each parameter update, which is important for training dynamics.

    Formula: effective_batch_size = per_device_batch_size × gradient_accumulation_steps × num_gpus

    Args:
        batch_size: Per-device batch size (samples per forward pass per GPU)
        gradient_accumulation_steps: Number of steps to accumulate gradients before update
        num_gpus: Number of GPUs (defaults to auto-detection via get_num_gpus())

    Returns:
        The effective batch size for training

    Examples:
        >>> calculate_effective_batch_size(4, 8, 1)  # 4 * 8 * 1 = 32
        32
        >>> calculate_effective_batch_size(2, 4, 2)  # 2 * 4 * 2 = 16
        16
    """
    if num_gpus is None:
        num_gpus = get_num_gpus()
    return batch_size * gradient_accumulation_steps * num_gpus


def get_gpu_memory_gb(device_id: int = 0) -> Optional[float]:
    """
    Get total GPU memory in gigabytes for a specific device.

    Args:
        device_id: CUDA device index (default: 0)

    Returns:
        Total GPU memory in GB, or None if CUDA is not available
    """
    if not torch.cuda.is_available():
        return None

    try:
        props = torch.cuda.get_device_properties(device_id)
        return props.total_memory / (1024 ** 3)
    except Exception as e:
        logger.warning(f"Failed to get GPU memory for device {device_id}: {e}")
        return None


def get_current_gpu_memory_usage_gb(device_id: int = 0) -> Optional[float]:
    """
    Get current GPU memory usage in gigabytes.

    Args:
        device_id: CUDA device index (default: 0)

    Returns:
        Current GPU memory usage in GB, or None if CUDA is not available
    """
    if not torch.cuda.is_available():
        return None

    try:
        return torch.cuda.max_memory_allocated(device_id) / (1024 ** 3)
    except Exception as e:
        logger.warning(f"Failed to get GPU memory usage for device {device_id}: {e}")
        return None


def get_torch_dtype():
    """
    Determine the optimal torch dtype based on GPU capability.

    Returns bfloat16 for Ampere+ GPUs (compute capability >= 8),
    otherwise returns float16.

    Returns:
        torch.dtype: Either torch.bfloat16 or torch.float16
    """
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16


def supports_flash_attention() -> bool:
    """
    Check if the current GPU supports Flash Attention 2.

    Flash Attention 2 requires compute capability >= 8 (Ampere or newer).

    Returns:
        True if Flash Attention 2 is supported
    """
    if not torch.cuda.is_available():
        return False

    compute_cap = torch.cuda.get_device_capability()[0]
    return compute_cap >= 8


# ---------------------------------------------------------------------------
# VLM state-dict key validation / fixing
# ---------------------------------------------------------------------------

_NESTED_LM_RE = re.compile(r"(\.language_model){2,}")


def _fix_key(key: str) -> str:
    """Collapse repeated .language_model nesting and fix misplaced visual prefix."""
    key = _NESTED_LM_RE.sub(".language_model", key)
    if ".language_model.visual." in key:
        key = key.replace(".language_model.visual.", ".visual.", 1)
    return key


def fix_vlm_state_dict_on_disk(
    model_dir: str,
    base_model_name: str | None = None,
    *,
    is_vlm: bool = True,
) -> bool:
    """Validate saved safetensors for VLM key-naming bugs and fix in-place.

    After a PEFT merge-and-unload on VLM architectures (e.g. Qwen3.5-VL),
    save_pretrained can produce:
      - Triple-nested language_model keys
      - Visual keys under model.language_model.visual instead of model.visual
      - Missing multimodal weights (visual encoder, MTP head)

    This function detects those problems and fixes the safetensors files on
    disk so they match the base model's key layout.

    Args:
        model_dir:  Path to the saved model directory (contains safetensors).
        base_model_name:  HF repo id or local path of the base model.
                          Used to graft missing visual/MTP weights.
        is_vlm:  If False, skips all checks (fast no-op for text-only models).

    Returns:
        True if any fixes were applied, False if the model was already correct.
    """
    from safetensors.torch import load_file, save_file

    if not is_vlm:
        return False

    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    single_shard = os.path.join(model_dir, "model.safetensors")

    if os.path.exists(index_path):
        with open(index_path) as f:
            index = json.load(f)
        all_keys = set(index["weight_map"].keys())
        sharded = True
    elif os.path.exists(single_shard):
        tensors = load_file(single_shard)
        all_keys = set(tensors.keys())
        sharded = False
    else:
        return False

    # --- Detect problems ---
    has_nesting = any(_NESTED_LM_RE.search(k) for k in all_keys)
    has_misplaced_visual = any(".language_model.visual." in k for k in all_keys)
    needs_key_fix = has_nesting or has_misplaced_visual

    # Check for missing keys by comparing against base model index
    missing_keys: dict[str, str] = {}  # key -> base shard file
    if base_model_name:
        try:
            base_index_path = _base_model_file(
                base_model_name, "model.safetensors.index.json",
                os.path.join(model_dir, "_base_index"),
            )
            with open(base_index_path) as f:
                base_index = json.load(f)
            # Build expected keys after fixing
            fixed_keys = {_fix_key(k) for k in all_keys} if needs_key_fix else all_keys
            for base_key, base_shard in base_index["weight_map"].items():
                if base_key not in fixed_keys:
                    missing_keys[base_key] = base_shard
        except Exception as e:
            logger.warning(f"Could not check base model for missing keys: {e}")

    if not needs_key_fix and not missing_keys:
        return False

    logger.info(f"VLM state dict issues detected — fixing in-place")
    if needs_key_fix:
        logger.info(f"  Key nesting: {has_nesting}, misplaced visual: {has_misplaced_visual}")
    if missing_keys:
        logger.info(f"  Missing keys from base model: {len(missing_keys)}")

    # --- Fix keys in safetensors ---
    if sharded:
        _fix_sharded(model_dir, index, needs_key_fix, missing_keys, base_model_name)
    else:
        _fix_single(model_dir, tensors, needs_key_fix, missing_keys, base_model_name)

    # Clean up temp base index
    import shutil
    base_idx_dir = os.path.join(model_dir, "_base_index")
    if os.path.isdir(base_idx_dir):
        shutil.rmtree(base_idx_dir, ignore_errors=True)

    return True


def _fix_sharded(model_dir, index, needs_key_fix, missing_keys, base_model_name):
    """Fix key names across sharded safetensors and graft missing keys."""
    from safetensors.torch import load_file, save_file

    # Fix existing shards
    if needs_key_fix:
        new_weight_map = {}
        shard_files = set(index["weight_map"].values())
        for shard_name in shard_files:
            shard_path = os.path.join(model_dir, shard_name)
            tensors = load_file(shard_path)
            fixed = OrderedDict()
            for key, tensor in tensors.items():
                fixed[_fix_key(key)] = tensor
            save_file(fixed, shard_path)
            for new_key in fixed:
                new_weight_map[new_key] = shard_name
            del tensors, fixed
        index["weight_map"] = new_weight_map

    # Graft missing keys from base model
    if missing_keys and base_model_name:
        grafted = _graft_missing_keys(model_dir, missing_keys, base_model_name)
        # Append grafted keys to the last shard
        if grafted:
            shard_names = sorted(set(index["weight_map"].values()))
            last_shard_name = shard_names[-1]
            last_shard_path = os.path.join(model_dir, last_shard_name)
            existing = load_file(last_shard_path)
            merged = OrderedDict(sorted({**existing, **grafted}.items()))
            save_file(merged, last_shard_path)
            for key in grafted:
                index["weight_map"][key] = last_shard_name
            # Update total size
            extra_size = sum(t.nelement() * t.element_size() for t in grafted.values())
            index["metadata"]["total_size"] = index["metadata"].get("total_size", 0) + extra_size
            del existing, merged

    # Write updated index
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    with open(index_path, "w") as f:
        json.dump(index, f, indent=2, sort_keys=True)


def _fix_single(model_dir, tensors, needs_key_fix, missing_keys, base_model_name):
    """Fix key names in a single safetensors file and graft missing keys."""
    from safetensors.torch import save_file

    fixed = OrderedDict()
    if needs_key_fix:
        for key, tensor in tensors.items():
            fixed[_fix_key(key)] = tensor
    else:
        fixed = OrderedDict(tensors)

    if missing_keys and base_model_name:
        grafted = _graft_missing_keys(model_dir, missing_keys, base_model_name)
        fixed.update(grafted)

    save_file(OrderedDict(sorted(fixed.items())), os.path.join(model_dir, "model.safetensors"))


def _base_model_file(base_model_name: str, filename: str, local_dir: str) -> str:
    """Path to one file of the base model: from its directory when it is a
    local path or a ``store:`` ref (pulled into the model cache), else
    downloaded from the Hub."""
    from src.model_refs import resolve_model_ref
    resolved = resolve_model_ref(base_model_name)
    if os.path.isdir(resolved):
        path = os.path.join(resolved, filename)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{filename} not found in {resolved}")
        return path
    from huggingface_hub import hf_hub_download
    return hf_hub_download(resolved, filename=filename, local_dir=local_dir)


def _graft_missing_keys(model_dir, missing_keys, base_model_name):
    """Download and return missing tensors from the base model."""
    from safetensors.torch import load_file

    grafted = {}
    # Group missing keys by their source shard
    shard_to_keys: dict[str, list[str]] = {}
    for key, shard in missing_keys.items():
        shard_to_keys.setdefault(shard, []).append(key)

    cache_dir = os.path.join(model_dir, "_base_shards")
    for shard_name, keys in shard_to_keys.items():
        try:
            shard_path = _base_model_file(base_model_name, shard_name, cache_dir)
            shard_tensors = load_file(shard_path)
            for key in keys:
                if key in shard_tensors:
                    grafted[key] = shard_tensors[key]
                    logger.info(f"  Grafted {key} from base model")
                else:
                    logger.warning(f"  Key {key} not found in base shard {shard_name}")
            del shard_tensors
        except Exception as e:
            logger.warning(f"  Failed to download base shard {shard_name}: {e}")

    # Clean up downloaded shards
    import shutil
    if os.path.isdir(cache_dir):
        shutil.rmtree(cache_dir, ignore_errors=True)

    return grafted


def apply_weight_overlay(model: torch.nn.Module, overlay_path: str) -> int:
    """Apply named tensor overrides from a ``.safetensors`` file to ``model``.

    Used to patch selected weights (for example, an unquantized or recalibrated
    head/layer overlay) onto a base checkpoint before freezing or FSDP wrapping.
    Parameters residing on the ``meta`` device (non-rank-0 ranks under FSDP
    ``cpu_ram_efficient_loading``) are skipped cleanly so rank 0 broadcasts the
    patched weights during ``sync_module_states``.
    """
    from safetensors.torch import load_file

    if not os.path.isfile(overlay_path):
        raise FileNotFoundError(f"Weight overlay file not found: {overlay_path}")

    overlay = load_file(overlay_path, device="cpu")
    params = dict(model.named_parameters(remove_duplicate=False))
    buffers = dict(model.named_buffers(remove_duplicate=False))

    applied = 0
    skipped_meta = 0
    unmatched = []
    with torch.no_grad():
        for key, tensor in overlay.items():
            target = params.get(key)
            if target is None:
                target = buffers.get(key)
            if target is None:
                unmatched.append(key)
                continue
            if tuple(target.shape) != tuple(tensor.shape):
                raise ValueError(
                    f"Weight overlay shape mismatch for '{key}': "
                    f"overlay has {tuple(tensor.shape)}, model has {tuple(target.shape)}"
                )
            if target.device.type == "meta":
                skipped_meta += 1
                continue
            target.data.copy_(tensor.to(device=target.device, dtype=target.dtype))
            applied += 1

    if unmatched:
        logger.warning(
            "Weight overlay %s had %d unmatched key(s) (first 5: %s)",
            overlay_path, len(unmatched), unmatched[:5],
        )
    logger.info(
        "Applied weight overlay %s: %d tensor(s) updated%s",
        overlay_path,
        applied,
        f" ({skipped_meta} meta-device tensor(s) skipped for FSDP broadcast)" if skipped_meta else "",
    )
    return applied


def copy_aux_tokenizer_files(model_path: str, output_dir: str) -> None:
    """Preserve auxiliary tokenizer and processor files (e.g. ``tokenizer-compat/``) on save.

    Some model families (such as Qwen4) ship companion tokenizer compatibility
    directories and multimodal processor configs/modules alongside their
    checkpoint that ``tokenizer.save_pretrained()`` does not copy.
    """
    import fnmatch
    import shutil

    companion_patterns = (
        "preprocessor_config.json",
        "processor_config.json",
        "video_preprocessor_config.json",
        "processing_*.py",
    )
    allow_patterns = ["tokenizer-compat/*", *companion_patterns]

    src_root = None
    if os.path.isdir(model_path):
        src_root = model_path
    else:
        try:
            from huggingface_hub import snapshot_download
            try:
                src_root = snapshot_download(
                    model_path,
                    allow_patterns=allow_patterns,
                    local_files_only=True,
                )
            except Exception:
                src_root = None

            # Fresh remote workers often download only weights + tokenizer files
            # via AutoModel/AutoTokenizer, omitting tokenizer-compat/ and VLM
            # processor configs from the local cache. Fetch those small text
            # files on demand (best-effort; offline runs simply skip).
            has_any_aux = bool(
                src_root
                and (
                    os.path.isdir(os.path.join(src_root, "tokenizer-compat"))
                    or any(
                        any(fnmatch.fnmatch(fn, pat) for pat in companion_patterns)
                        for fn in os.listdir(src_root)
                    )
                )
            )
            if not has_any_aux:
                src_root = snapshot_download(
                    model_path,
                    allow_patterns=allow_patterns,
                    local_files_only=False,
                )
        except Exception:
            return

    if not src_root or not os.path.isdir(src_root):
        return

    compat_src = os.path.join(src_root, "tokenizer-compat")
    if os.path.isdir(compat_src):
        compat_dst = os.path.join(output_dir, "tokenizer-compat")
        if not os.path.exists(compat_dst):
            shutil.copytree(compat_src, compat_dst)
            logger.info("Preserved tokenizer-compat/ from %s into %s", model_path, output_dir)

    copied_companion = []
    for entry in sorted(os.listdir(src_root)):
        if not any(fnmatch.fnmatch(entry, pat) for pat in companion_patterns):
            continue
        src_file = os.path.join(src_root, entry)
        dst_file = os.path.join(output_dir, entry)
        if os.path.isfile(src_file) and not os.path.exists(dst_file):
            shutil.copy2(src_file, dst_file)
            copied_companion.append(entry)
    if copied_companion:
        logger.info(
            "Preserved auxiliary processor file(s) from %s into %s: %s",
            model_path, output_dir, ", ".join(copied_companion),
        )


def patch_transformers_moe_device_strategies() -> bool:
    """Guard ``transformers.integrations.moe`` CUDA/ROCm strategies on PyTorch <= 2.8.

    ``transformers>=5.27`` reads ``properties.memory_clock_rate`` and
    ``properties.memory_bus_width`` in ``_cuda_strategy`` / ``_rocm_strategy``
    to choose between ``batched_mm`` and ``grouped_mm``. Those attributes were
    added to ``torch._C._CudaDeviceProperties`` in PyTorch 2.9; on PyTorch 2.8
    they raise ``AttributeError`` on the first MoE forward pass. Falling back
    to bandwidth ``0`` matches transformers' own ``_xpu_strategy`` behavior and
    keeps native ``grouped_mm`` active during training.
    """
    try:
        from functools import lru_cache
        import transformers.integrations.moe as moe
    except Exception:
        return False

    strategies = getattr(moe, "_DEVICE_STRATEGIES", None)
    if not isinstance(strategies, dict):
        return False

    @lru_cache
    def _safe_cuda_strategy(device: torch.device) -> tuple[float, bool]:
        props = torch.cuda.get_device_properties(device)
        clock = getattr(props, "memory_clock_rate", 0)
        bus = getattr(props, "memory_bus_width", 0)
        bandwidth = 2 * clock * 1e3 * bus / 8
        return bandwidth, torch.cuda.get_device_capability(device)[0] in (9, 10)

    @lru_cache
    def _safe_rocm_strategy(device: torch.device) -> tuple[float, bool]:
        props = torch.cuda.get_device_properties(device)
        capability = torch.cuda.get_device_capability(device)
        transfers_per_clock = 2
        if capability >= (10, 0) and not getattr(props, "is_integrated", False):
            transfers_per_clock = 16
        elif (9, 4) <= capability < (10, 0):
            transfers_per_clock = 4
        clock = getattr(props, "memory_clock_rate", 0)
        bus = getattr(props, "memory_bus_width", 0)
        bandwidth = transfers_per_clock * clock * 1e3 * bus / 8
        return bandwidth, False

    if "cuda" in strategies:
        moe._cuda_strategy = _safe_cuda_strategy
        strategies["cuda"] = _safe_cuda_strategy
    if "rocm" in strategies:
        moe._rocm_strategy = _safe_rocm_strategy
        strategies["rocm"] = _safe_rocm_strategy
    return True


def configure_cuda_sdpa_backends() -> bool:
    """Disable cuDNN SDPA on Hopper/Blackwell GPUs to avoid backward NaN bugs.

    PyTorch >= 2.11 prefers the cuDNN SDPA backend by default on SM90+ GPUs
    (H100/H200/B200/B300), and enables ``head_dim <= 256`` in cuDNN >= 9.10.
    Upstream cuDNN SDPA backward has confirmed silent NaN regressions in
    ``grad_q`` when an explicit ``attn_mask`` is passed:

    - ``pytorch/pytorch#196678`` / ``#199731`` (cuDNN <= 9.25 on Hopper SM90):
      ``seq_len % 128 == 64`` with low-LSE / fully-masked query rows overflows
      ``exp(0 - lse)`` on the padded half of the last 128-wide key tile.
    - ``pytorch/pytorch#200406`` (cuDNN <= 9.26 on Blackwell SM100/SM103):
      ``head_dim == 256`` with a boolean ``attn_mask`` returns NaN ``grad_q``.

    Disabling ``cudnn_sdp`` keeps FlashAttention and Memory-Efficient (CUTLASS)
    SDPA active at full Tensor Core speed without altering attention masks.
    Set ``MERLINA_ENABLE_CUDNN_SDP=1`` to opt back into cuDNN SDPA.
    """
    if os.environ.get("MERLINA_ENABLE_CUDNN_SDP", "").lower() in ("1", "true", "yes"):
        return False
    if not torch.cuda.is_available():
        return False
    enable_fn = getattr(torch.backends.cuda, "enable_cudnn_sdp", None)
    if enable_fn is None:
        return False
    try:
        major, minor = torch.cuda.get_device_capability()
    except Exception:
        return False
    if major < 9:
        return False
    enable_fn(False)
    cudnn_ver = torch.backends.cudnn.version() if hasattr(torch.backends, "cudnn") else None
    logger.info(
        "Disabled cuDNN SDPA backend on SM%d%d (cuDNN %s) to avoid backward NaN "
        "regressions with explicit attn_mask (pytorch#196678, pytorch#200406); "
        "Flash/Efficient SDPA remains active. Set MERLINA_ENABLE_CUDNN_SDP=1 to override.",
        major, minor, cudnn_ver,
    )
    return True

