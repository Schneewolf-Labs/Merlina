"""
Build the piecemeal stage plan for a remote run.

A plan answers three questions before any money is spent:
  1. What does this model actually need (MoE-aware sizing)?
  2. Which instance shape should the train stage rent?
  3. Where should the merge happen — locally, on a separate big-disk
     instance, or nowhere (adapter-only, the sane default for 1T-class
     models whose merged weights would be terabytes)?

The same function backs the ``POST /remote/plan`` preview endpoint and
the orchestrator's actual execution, so what you preview is what runs.
"""

from __future__ import annotations

import logging
from typing import Any, List, Optional

from .sizing import (
    FALLBACK_GPU_CATALOG,
    estimate_disk_gb,
    estimate_train_vram_gb,
    fetch_model_specs,
    pick_instance,
)
from .spec import GpuOffer, ModelSpecs, RemotePlan, StagePlan

logger = logging.getLogger(__name__)

# Above this native-weight footprint, "auto" merge strategy skips merging:
# the merged model would need to be re-downloaded/re-uploaded whole, and
# adapter-only artifacts are the practical format for very large bases.
AUTO_MERGE_MAX_WEIGHTS_GB = 80.0


class RemotePlanError(ValueError):
    """The requested remote run cannot be planned."""


def remote_artifact_location(settings):
    """The resolved artifact location, or ``None`` for a bare settings object."""
    resolve = getattr(settings, "artifact_location", None)
    if callable(resolve):
        return resolve()
    from config import resolve_artifact_location
    return resolve_artifact_location(settings)


def check_remote_compatible(config: Any) -> List[str]:
    """
    Return blocking problems that make a config unrunnable remotely.

    HF sources load directly; other sources are snapshotted into the job's
    artifact store before provisioning. That store must be operator-owned S3,
    local files must sit inside REMOTE_LOCAL_DATA_ROOTS, private names are
    refused, and internal revisions must be pinned.
    """
    from config import settings
    from .inputs import (RemoteInputError, allowed_local_file, check_upload_name,
                         require_operator_store)
    problems: List[str] = []
    dataset = getattr(config, "dataset", None)
    sources = []
    if dataset is not None:
        sources.append(dataset.source)
        sources.extend(getattr(dataset, "additional_sources", []) or [])
        if getattr(dataset, "eval_source", None) is not None:
            sources.append(dataset.eval_source)
    for src in sources:
        kind = getattr(src, "source_type", "huggingface")
        if kind == "internal":
            from .inputs import pinned_internal_uri
            try:
                pinned_internal_uri(getattr(src, "uri", None) or "")
                if getattr(src, "split", "train") != "train":
                    problems.append("Remote internal datasets support only the train split.")
            except ValueError:
                problems.append("Internal datasets require a pinned swl://name@revision URI.")
        elif kind == "local_file":
            if not getattr(src, "file_path", None):
                problems.append("local_file datasets require a file_path for staging.")
            else:
                try:
                    allowed_local_file(src.file_path)
                except RemoteInputError as error:
                    problems.append(str(error))
        elif kind == "upload":
            if not getattr(src, "dataset_id", None):
                problems.append("upload datasets require a dataset_id for staging.")
            else:
                try:
                    check_upload_name(src.dataset_id)
                except RemoteInputError as error:
                    problems.append(str(error))
        elif kind != "huggingface":
            problems.append("Unsupported remote dataset source type.")
    overlay_path = getattr(config, "weight_overlay", None)
    if overlay_path:
        try:
            resolved_overlay = allowed_local_file(overlay_path)
            if resolved_overlay.suffix.lower() != ".safetensors":
                problems.append("Remote weight_overlay must be a .safetensors file.")
        except RemoteInputError as error:
            problems.append(str(error))
    location = remote_artifact_location(settings)
    provider_name = getattr(getattr(config, "remote", None), "provider", None)
    if location is not None and location.tier == "internal" and provider_name != "witchgrid":
        problems.append("ARTIFACT_STORE=internal is LAN-only, so remote workers cannot reach "
                        "it. Remote runs need ARTIFACT_STORE=external (or hf_hub).")
    if any(getattr(src, "source_type", "huggingface") != "huggingface" for src in sources) or overlay_path:
        try:
            require_operator_store(location if location is not None else "hf_hub")
        except RemoteInputError as error:
            problems.append(str(error))
    mode = (getattr(config, "training_mode", "") or "").lower()
    if mode.startswith("vlm_") or mode.startswith("diffusion_"):
        problems.append(
            f"training_mode '{mode}' is not supported on remote workers yet "
            "(text-LLM modes only)."
        )
    return problems


def build_remote_plan(
    config: Any,
    *,
    offers: Optional[List[GpuOffer]] = None,
    model_specs: Optional[ModelSpecs] = None,
    job_id: Optional[str] = None,
) -> RemotePlan:
    """
    Produce a :class:`RemotePlan` from a TrainingConfig with ``remote`` set.

    ``offers`` should be live provider offers when available; the static
    fallback catalog is used otherwise (preview without an API key).
    Raises :class:`RemotePlanError` when the run can't be planned.
    """
    remote = config.remote
    warnings: List[str] = []

    problems = check_remote_compatible(config)
    if problems:
        raise RemotePlanError(" ".join(problems))

    if model_specs is None:
        try:
            model_specs = fetch_model_specs(config.base_model, hf_token=config.hf_token)
        except Exception as e:
            raise RemotePlanError(
                f"Could not read config.json for '{config.base_model}' from the Hub "
                f"(needed for sizing): {e}"
            ) from e

    if model_specs.total_params_b is None:
        warnings.append(
            "Model config is missing standard size fields — sizing falls back to "
            "conservative defaults; consider setting remote.gpu_type_id explicitly."
        )

    use_lora = bool(getattr(config, "use_lora", True))
    vram_gb = estimate_train_vram_gb(
        model_specs,
        use_4bit=config.use_4bit,
        lora_r=getattr(config, "lora_r", 64) or 64,
        batch_size=getattr(config, "batch_size", 1) or 1,
        max_length=getattr(config, "max_length", 2048) or 2048,
        gradient_checkpointing=bool(getattr(config, "gradient_checkpointing", False)),
        training_mode=(config.training_mode or "orpo").lower(),
        use_lora=use_lora,
        target_modules=getattr(config, "target_modules", None),
        modules_to_save=getattr(config, "modules_to_save", None),
        optimizer_type=getattr(config, "optimizer_type", None) or "paged_adamw_8bit",
        attn_implementation=getattr(config, "attn_implementation", None) or "auto",
        use_liger=bool(getattr(config, "use_liger", False)),
    )
    disk_gb = estimate_disk_gb(model_specs, full_finetune=not use_lora)

    requested_strategy = getattr(config, "multi_gpu_strategy", "auto")
    if requested_strategy == "fsdp" or (not use_lora and requested_strategy != "single"):
        multi_gpu_parallelism = "fsdp"
    elif requested_strategy == "ddp":
        multi_gpu_parallelism = "ddp"
    else:
        multi_gpu_parallelism = "model_parallel"

    if remote.provider == "witchgrid":
        if offers is None:
            raise RemotePlanError(
                "Witchgrid provider requires live cluster offers from WITCHGRID_URL; "
                "could not reach Witchgrid."
            )
        if not offers:
            raise RemotePlanError(
                "No live, unreserved Witchgrid GPUs declaring the merlina-worker local "
                "service are currently available."
            )
        catalog = offers
    else:
        catalog = offers or FALLBACK_GPU_CATALOG

    try:
        decision = pick_instance(
            vram_gb,
            disk_gb,
            catalog,
            cloud_type=remote.cloud_type,
            max_cost_per_hr=remote.max_cost_per_hr,
            gpu_type_id=remote.gpu_type_id,
            gpu_count=remote.gpu_count,
            multi_gpu_parallelism=multi_gpu_parallelism,
        )
    except ValueError as e:
        raise RemotePlanError(str(e)) from e
    if model_specs.is_moe:
        decision.rationale.append(
            f"MoE model: ~{model_specs.total_params_b:.0f}B total / "
            f"~{model_specs.active_params_b:.0f}B active parameters."
        )
    if not offers and remote.provider != "witchgrid":
        warnings.append(
            "Sized against the static GPU catalog (no live provider offers) — "
            "prices and availability are approximate."
        )

    if use_lora:
        train_artifacts_out = ["adapter"]
    elif getattr(config, "push_to_hub", False) or getattr(config, "publish_to_store", False):
        # Full fine-tunes publish directly from the training worker to avoid
        # double-uploading tens/hundreds of GB through the job artifact store.
        train_artifacts_out = []
    else:
        train_artifacts_out = ["model"]

    stages = [StagePlan(
        name="train",
        target="remote",
        sizing=decision,
        artifacts_out=train_artifacts_out,
    )]

    if not use_lora:
        warnings.append(
            "Full fine-tuning produces a standalone model; LoRA merge stage skipped."
        )
    else:
        merge_target, merge_notes = _resolve_merge_target(remote.merge_strategy, model_specs)
        if merge_target != "skip":
            stages.append(StagePlan(
                name="merge",
                target=merge_target,
                artifacts_in=["adapter"],
                artifacts_out=["merged"],
                notes=merge_notes,
            ))
        else:
            warnings.extend(merge_notes)

    return RemotePlan(
        job_id=job_id,
        model_specs=model_specs,
        stages=stages,
        warnings=warnings,
    )


def _resolve_merge_target(strategy: str, specs: ModelSpecs):
    """Decide where (or whether) the LoRA merge happens."""
    weights_gb = None
    if specs.weight_bytes_total:
        weights_gb = specs.weight_bytes_total / 1024 ** 3
    elif specs.total_params_b:
        weights_gb = specs.total_params_b * 2.0

    if strategy == "skip":
        return "skip", ["Merge skipped by request — the run produces an adapter only."]
    if strategy == "local":
        notes = ["Merge runs on the control plane after the adapter is pulled."]
        if weights_gb and weights_gb > AUTO_MERGE_MAX_WEIGHTS_GB:
            notes.append(
                f"Warning: base weights are ~{weights_gb:.0f} GB — the local merge "
                "needs that much RAM/disk (CPU bf16 reload)."
            )
        return "local", notes
    if strategy == "remote":
        return "remote", [
            "Merge runs on a separate provisioned instance (no GPU needed — "
            "sized for RAM and disk)."
        ]

    # "auto"
    if weights_gb is not None and weights_gb > AUTO_MERGE_MAX_WEIGHTS_GB:
        return "skip", [
            f"Auto merge strategy: base weights ~{weights_gb:.0f} GB exceed the "
            f"{AUTO_MERGE_MAX_WEIGHTS_GB:.0f} GB auto-merge limit, so the run is "
            "adapter-only. Set remote.merge_strategy='remote' to merge on a "
            "big-disk instance anyway."
        ]
    return "local", ["Auto merge strategy: base is small enough to merge locally."]
