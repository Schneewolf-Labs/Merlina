"""
MoE-aware model sizing and instance selection for remote runs.

Reads the model's actual ``config.json`` including DeepSeek-V3-style MoE
fields, so a 1T-parameter MoE like Kimi-K2 (7168 hidden, ~32B active)
sizes correctly. VRAM itself is estimated by the shared
``src/vram_estimator.py`` (the same estimator local pre-flight uses);
this module adds the MoE-aware parameter counting, disk sizing, and
instance selection. Only ``huggingface_hub`` is needed; never
torch/transformers.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from .spec import GpuOffer, ModelSpecs, SizingDecision

if TYPE_CHECKING:
    from src.vram_estimator import ModelProfile

logger = logging.getLogger(__name__)

# Bytes per parameter for bf16 checkpoint downloads (disk sizing).
BYTES_PER_PARAM_BF16 = 2.0

CUDA_CONTEXT_GB_PER_GPU = 2.0   # CUDA context + framework overhead per GPU
USABLE_VRAM_FRACTION = 0.94     # never plan to the last byte of a GPU


# Static fallback so /remote/plan works without a provider API key.
# Prices are rough on-demand secure-cloud figures; live offers from the
# provider always take precedence when available.
FALLBACK_GPU_CATALOG: List[GpuOffer] = [
    GpuOffer("NVIDIA GeForce RTX 4090", "RTX 4090", 24, 0.69, 0.44, 8),
    GpuOffer("NVIDIA RTX A6000", "RTX A6000", 48, 0.79, 0.49, 8),
    GpuOffer("NVIDIA L40S", "L40S", 48, 1.10, 0.79, 8),
    GpuOffer("NVIDIA A100 80GB PCIe", "A100 80GB", 80, 1.79, 1.19, 8),
    GpuOffer("NVIDIA H100 80GB HBM3", "H100 80GB", 80, 2.99, 1.99, 8),
    GpuOffer("NVIDIA H200", "H200 141GB", 141, 3.99, 3.45, 8),
    GpuOffer("NVIDIA B200", "B200 192GB", 192, 5.99, 4.99, 8),
]


def parse_model_specs(model_id: str, config: Dict[str, Any],
                      weight_bytes_total: Optional[int] = None) -> ModelSpecs:
    """
    Build :class:`ModelSpecs` from a parsed ``config.json`` dict.

    Handles both dense decoders and DeepSeek-V3-style MoE configs (which
    Kimi-K2 uses): ``n_routed_experts`` / ``num_experts`` routed experts,
    ``num_experts_per_tok`` active, optional shared experts, and a number
    of leading dense layers (``first_k_dense_replace``).
    """
    # Some configs nest the decoder under text_config (VLMs)
    text_cfg = config.get("text_config", config)

    def _get(*names, default=None):
        for n in names:
            if text_cfg.get(n) is not None:
                return text_cfg[n]
        return default

    hidden = _get("hidden_size", "n_embd", "d_model")
    layers = _get("num_hidden_layers", "n_layer", "num_layers")
    heads = _get("num_attention_heads", "n_head")
    kv_heads = _get("num_key_value_heads", default=heads)
    head_dim = _get("head_dim")
    if head_dim is None and hidden and heads:
        head_dim = hidden // heads

    specs = ModelSpecs(
        model_id=model_id,
        hidden_size=hidden,
        num_layers=layers,
        vocab_size=_get("vocab_size"),
        intermediate_size=_get("intermediate_size", "n_inner"),
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        tie_word_embeddings=bool(_get("tie_word_embeddings", default=False)),
        architectures=list(config.get("architectures") or []),
        num_routed_experts=_get("n_routed_experts", "num_experts", "num_local_experts"),
        num_experts_per_tok=_get("num_experts_per_tok", "num_experts_per_token"),
        num_shared_experts=_get("n_shared_experts"),
        moe_intermediate_size=_get("moe_intermediate_size"),
        first_k_dense_layers=_get("first_k_dense_replace", default=0) or 0,
        kv_lora_rank=_get("kv_lora_rank"),
        qk_rope_head_dim=_get("qk_rope_head_dim"),
        max_position_embeddings=_get("max_position_embeddings", "n_positions"),
        weight_bytes_total=weight_bytes_total,
    )

    specs.total_params_b = _estimate_params_b(specs, active_only=False)
    specs.active_params_b = _estimate_params_b(specs, active_only=True)
    return specs


def _estimate_params_b(specs: ModelSpecs, active_only: bool) -> Optional[float]:
    """Estimate decoder parameter count (in billions) from config fields."""
    h, L, v = specs.hidden_size, specs.num_layers, specs.vocab_size
    if not (h and L and v):
        return None

    embed = v * h * (1 if specs.tie_word_embeddings else 2)

    kv_dim = (specs.num_key_value_heads or specs.num_attention_heads or 0) * (specs.head_dim or 0)
    q_dim = (specs.num_attention_heads or 0) * (specs.head_dim or 0)
    if q_dim and kv_dim:
        attn = h * q_dim + 2 * h * kv_dim + q_dim * h   # q, k, v, o
    else:
        attn = 4 * h * h

    inter = specs.intermediate_size or 4 * h
    dense_mlp = 3 * h * inter   # gated MLP: gate, up, down

    if specs.is_moe:
        moe_inter = specs.moe_intermediate_size or inter
        expert = 3 * h * moe_inter
        n_routed = specs.num_experts_per_tok if active_only else specs.num_routed_experts
        n_routed = n_routed or 0
        shared = (specs.num_shared_experts or 0) * expert
        router = h * (specs.num_routed_experts or 0)
        moe_mlp = n_routed * expert + shared + router

        dense_layers = min(specs.first_k_dense_layers, L)
        moe_layers = L - dense_layers
        mlp_total = dense_layers * dense_mlp + moe_layers * moe_mlp
    else:
        mlp_total = L * dense_mlp

    total = embed + L * attn + mlp_total
    return total / 1e9


def fetch_model_specs(model_id: str, hf_token: Optional[str] = None,
                      revision: Optional[str] = None) -> ModelSpecs:
    """
    Fetch ``config.json`` (and the safetensors index, when present) from
    the HuggingFace Hub, or from object storage for a ``store:`` ref, and
    parse it into :class:`ModelSpecs`.
    """
    if str(model_id).startswith("store:"):
        from src.model_refs import store_name
        from .artifacts import model_store
        return store_model_specs(model_store(), store_name(model_id))

    from huggingface_hub import hf_hub_download

    config_path = hf_hub_download(model_id, "config.json", token=hf_token, revision=revision)
    with open(config_path) as f:
        config = json.load(f)

    weight_bytes = None
    try:
        index_path = hf_hub_download(model_id, "model.safetensors.index.json", token=hf_token,
                                     revision=revision)
        with open(index_path) as f:
            index = json.load(f)
        weight_bytes = (index.get("metadata") or {}).get("total_size")
    except Exception:
        pass  # single-file or non-safetensors repos have no index

    return parse_model_specs(model_id, config, weight_bytes)


def store_model_specs(store, name: str) -> ModelSpecs:
    """``ModelSpecs`` from a stored model's ``config.json`` and safetensors index."""
    config = json.loads(store.read_file(name, "config.json"))
    weight_bytes = None
    try:
        index = json.loads(store.read_file(name, "model.safetensors.index.json"))
        weight_bytes = (index.get("metadata") or {}).get("total_size")
    except FileNotFoundError:
        pass
    if not weight_bytes:
        weight_bytes = sum(f["size"] for f in store.files(name)
                           if f["path"].endswith(".safetensors")) or None
    return parse_model_specs(f"store:{name}", config, weight_bytes)


def specs_to_profile(specs: ModelSpecs) -> "ModelProfile":
    """
    Adapt MoE-aware :class:`ModelSpecs` into the shared
    :class:`src.vram_estimator.ModelProfile` so remote sizing runs through
    the same estimator as local pre-flight and ``POST /estimate/vram``.

    The shared estimator derives parameter counts for dense decoders only,
    so the total comes from here (exact safetensors bytes when known, else
    the MoE-aware count). For MoE models the per-token MLP width is the
    *active* expert width (routed-per-token + shared), which is what drives
    activation memory.
    """
    from src.vram_estimator import ModelProfile

    if specs.weight_bytes_total:
        num_params = specs.weight_bytes_total / 2.0   # bf16/fp16 checkpoints
        exact = True
    else:
        num_params = (specs.total_params_b or 1.0) * 1e9
        exact = False

    intermediate = specs.intermediate_size
    if specs.is_moe and specs.moe_intermediate_size:
        active_experts = (specs.num_experts_per_tok or 0) + (specs.num_shared_experts or 0)
        if active_experts:
            intermediate = active_experts * specs.moe_intermediate_size

    has_config = bool(specs.hidden_size and specs.num_layers and specs.vocab_size)
    return ModelProfile(
        model_id=specs.model_id,
        num_params=num_params,
        hidden_size=specs.hidden_size,
        num_hidden_layers=specs.num_layers,
        num_attention_heads=specs.num_attention_heads,
        num_key_value_heads=specs.num_key_value_heads,
        head_dim=specs.head_dim,
        intermediate_size=intermediate,
        vocab_size=specs.vocab_size,
        tie_word_embeddings=specs.tie_word_embeddings,
        source="hub_config" if has_config else "unknown",
        params_exact=exact,
    )


def estimate_train_vram_gb(
    specs: ModelSpecs,
    *,
    use_4bit: bool = True,
    lora_r: int = 64,
    batch_size: int = 1,
    max_length: int = 2048,
    gradient_checkpointing: bool = True,
    preference_mode: bool = False,
    training_mode: Optional[str] = None,
    use_lora: bool = True,
    target_modules: Optional[List[str]] = None,
    modules_to_save: Optional[List[str]] = None,
    optimizer_type: str = "paged_adamw_8bit",
    attn_implementation: str = "auto",
    use_liger: bool = False,
) -> float:
    """
    Estimate total VRAM (GB) for a training run, across all GPUs.

    Delegates to the shared architecture-aware estimator
    (:func:`src.vram_estimator.estimate_vram`) — the same model local
    pre-flight uses — fed with the MoE-aware profile from
    :func:`specs_to_profile`. ``training_mode`` wins over the legacy
    ``preference_mode`` flag when given.
    """
    from src.vram_estimator import estimate_vram

    mode = training_mode or ("orpo" if preference_mode else "sft")
    estimate = estimate_vram(
        specs_to_profile(specs),
        batch_size=batch_size,
        max_length=max_length,
        training_mode=mode,
        use_4bit=use_4bit,
        use_lora=use_lora,
        lora_r=lora_r,
        target_modules=target_modules,
        modules_to_save=modules_to_save,
        gradient_checkpointing=gradient_checkpointing,
        optimizer_type=optimizer_type,
        attn_implementation=attn_implementation,
        use_liger=use_liger,
    )
    return round(estimate.total_gb, 1)


# ---------------------------------------------------------------------------
# Serve-time (vLLM) sizing
# ---------------------------------------------------------------------------

GIB = 1024 ** 3
# KV cache is held in bf16/fp16 by default (vLLM --kv-cache-dtype auto).
KV_BYTES_PER_ELEMENT = 2
# Used when config.json lacks the attention fields needed to compute the
# per-token KV footprint. 1 MiB/token is more than any common dense or GQA
# decoder needs (Llama-3-70B: 0.31 MiB; Qwen2.5-72B: 0.31 MiB; a 27B
# Gemma: ~0.48 MiB), so unknown models are over- rather than under-sized.
DEFAULT_KV_BYTES_PER_TOKEN = 1024 ** 2
# Activations, sampler buffers and CUDA graphs on top of weights + KV:
# a floor plus a fraction of the weights (larger models capture larger
# graphs). Per-GPU CUDA context is accounted for by pick_instance.
SERVE_OVERHEAD_FLOOR_GB = 2.0
SERVE_OVERHEAD_WEIGHT_FRACTION = 0.05
# Room for one LoRA adapter's weights and vLLM's LoRA buffers.
SERVE_LORA_ALLOWANCE_GB = 2.0


def kv_bytes_per_token(specs: ModelSpecs) -> int:
    """
    KV-cache bytes one token occupies across all layers.

    - MLA (``kv_lora_rank`` set): one compressed latent of
      ``kv_lora_rank + qk_rope_head_dim`` per layer.
    - Otherwise: K and V per KV head, ``2 * kv_heads * head_dim`` per layer.
    - Missing fields: :data:`DEFAULT_KV_BYTES_PER_TOKEN` (conservative).
    """
    layers = specs.num_layers
    if layers and specs.kv_lora_rank:
        width = specs.kv_lora_rank + (specs.qk_rope_head_dim or 0)
        return int(layers * width * KV_BYTES_PER_ELEMENT)
    kv_heads = specs.num_key_value_heads or specs.num_attention_heads
    if layers and kv_heads and specs.head_dim:
        return int(layers * 2 * kv_heads * specs.head_dim * KV_BYTES_PER_ELEMENT)
    return DEFAULT_KV_BYTES_PER_TOKEN


def serve_weights_gb(specs: ModelSpecs) -> float:
    """
    Weight memory at the checkpoint's REAL on-disk size.

    The safetensors index ``total_size`` is what vLLM loads, so FP8/FP4
    checkpoints (e.g. a ~167 GB FP8 MoE) size at their actual bytes instead
    of the bf16 assumption training sizing makes. Without an index, fall
    back to bf16 bytes for the estimated parameter count.
    """
    if specs.weight_bytes_total:
        return specs.weight_bytes_total / GIB
    return (specs.total_params_b or 1.0) * 1e9 * BYTES_PER_PARAM_BF16 / GIB


def serve_vram_breakdown(specs: ModelSpecs, max_model_len: int, max_num_seqs: int,
                         *, lora: bool = False) -> Dict[str, Any]:
    """Component breakdown behind :func:`estimate_serve_vram_gb` (GiB)."""
    weights = serve_weights_gb(specs)
    kv_tokens = max(1, int(max_model_len)) * max(1, int(max_num_seqs))
    kv = kv_bytes_per_token(specs) * kv_tokens / GIB
    overhead = max(SERVE_OVERHEAD_FLOOR_GB, weights * SERVE_OVERHEAD_WEIGHT_FRACTION)
    lora_gb = SERVE_LORA_ALLOWANCE_GB if lora else 0.0
    total = weights + kv + overhead + lora_gb
    return {
        "weights_gb": round(weights, 1),
        "weights_exact": bool(specs.weight_bytes_total),
        "kv_cache_gb": round(kv, 1),
        "kv_bytes_per_token": kv_bytes_per_token(specs),
        "kv_tokens": kv_tokens,
        "overhead_gb": round(overhead, 1),
        "lora_gb": lora_gb,
        "total_gb": round(total, 1),
    }


def estimate_serve_vram_gb(specs: ModelSpecs, max_model_len: int, max_num_seqs: int,
                           *, lora: bool = False) -> float:
    """
    Estimate total VRAM (GiB, across all GPUs) to serve a model with vLLM.

    weights (real checkpoint bytes) + a KV-cache allowance for
    ``max_num_seqs`` concurrent sequences at full ``max_model_len`` +
    runtime overhead (+ a LoRA allowance). The KV term is the worst case;
    vLLM pages KV, so it only *needs* room for one full sequence to start,
    but a plan that can't hold the requested concurrency is a plan that
    queues requests.
    """
    return serve_vram_breakdown(specs, max_model_len, max_num_seqs, lora=lora)["total_gb"]


def tensor_parallel_counts(specs: Optional[ModelSpecs], max_count: int = 8) -> List[int]:
    """GPU counts vLLM tensor parallelism can use for this model.

    vLLM requires the attention heads to divide evenly across GPUs; powers
    of two are what providers sell. Unknown head counts allow all of them.
    """
    counts = [c for c in (1, 2, 4, 8) if c <= max_count]
    heads = specs.num_attention_heads if specs else None
    if heads:
        counts = [c for c in counts if heads % c == 0] or [1]
    return counts


def estimate_disk_gb(
    specs: ModelSpecs,
    *,
    merge_stage: bool = False,
    full_finetune: bool = False,
) -> float:
    """
    Disk needed on the instance: base weights download + checkpoints.
    A merge stage or full fine-tune holds base + full saved weights simultaneously.
    """
    gib = 1024 ** 3
    if specs.weight_bytes_total:
        weights_gb = specs.weight_bytes_total / gib
    else:
        weights_gb = (specs.total_params_b or 1.0) * BYTES_PER_PARAM_BF16

    base_overhead = 30.0  # container image, pip cache, datasets, logs
    if full_finetune:
        # Full fine-tuning holds base weights in HF cache + full saved checkpoint
        # + HF/xet download/upload staging chunks simultaneously.
        return round(weights_gb * 3.2 + 40.0, 0)
    if merge_stage:
        return round(weights_gb * 2.3 + base_overhead, 0)
    # Training keeps the HF download + adapter checkpoints (small)
    return round(weights_gb * 1.1 + 10.0 + base_overhead, 0)


def pick_instance(
    vram_required_gb: float,
    disk_required_gb: float,
    offers: List[GpuOffer],
    *,
    cloud_type: str = "secure",
    max_cost_per_hr: Optional[float] = None,
    gpu_type_id: Optional[str] = None,
    gpu_count: Optional[int] = None,
    gpu_counts: Optional[List[int]] = None,
    multi_gpu_parallelism: str = "model_parallel",
) -> SizingDecision:
    """
    Choose the cheapest feasible (gpu_type, count) for a training stage.

    Feasibility is model-parallel aware: one GPU big enough wins outright;
    otherwise layers shard across N GPUs (single process, device_map=auto)
    and the *sum* of usable VRAM must cover the requirement, minus
    per-GPU runtime overhead. Explicit ``gpu_type_id``/``gpu_count``
    overrides skip the search but still get a feasibility check.
    ``gpu_counts`` restricts the search to those counts (vLLM tensor
    parallelism needs a count that divides the attention heads).

    Raises ``ValueError`` when nothing fits (or the explicit pick can't).
    """
    rationale = [f"Need ~{vram_required_gb:.0f} GB VRAM and ~{disk_required_gb:.0f} GB disk."]

    def usable(offer: GpuOffer, count: int) -> float:
        return (offer.vram_gb * USABLE_VRAM_FRACTION - CUDA_CONTEXT_GB_PER_GPU) * count

    if gpu_type_id:
        offer = next((o for o in offers if o.gpu_type_id == gpu_type_id), None)
        if offer is None:
            offer = GpuOffer(gpu_type_id, gpu_type_id, vram_gb=0)
        count = gpu_count or 1
        if offer.vram_gb and usable(offer, count) < vram_required_gb:
            raise ValueError(
                f"Explicit pick {count}× {gpu_type_id} has ~{usable(offer, count):.0f} GB "
                f"usable VRAM but the run needs ~{vram_required_gb:.0f} GB."
            )
        price = offer.price_per_hr(cloud_type)
        rationale.append(f"Using explicit instance selection: {count}× {gpu_type_id}.")
        return SizingDecision(
            gpu_type_id=gpu_type_id,
            gpu_count=count,
            cloud_type=cloud_type,
            vram_required_gb=vram_required_gb,
            disk_required_gb=disk_required_gb,
            est_cost_per_hr=price * count if price is not None else None,
            parallelism="single_gpu" if count == 1 else multi_gpu_parallelism,
            rationale=rationale,
        )

    best: Optional[SizingDecision] = None
    best_vram: Optional[float] = None
    for offer in offers:
        if not offer.available:
            continue
        price = offer.price_per_hr(cloud_type)
        if price is None:
            continue  # not sold on this cloud type
        for count in range(1, max(offer.max_gpu_count, 1) + 1):
            if gpu_counts is not None and count not in gpu_counts:
                continue
            if usable(offer, count) < vram_required_gb:
                continue
            cost = price * count if price is not None else None
            if max_cost_per_hr is not None and cost is not None and cost > max_cost_per_hr:
                break  # more GPUs only cost more
            candidate = SizingDecision(
                gpu_type_id=offer.gpu_type_id,
                gpu_count=count,
                cloud_type=cloud_type,
                vram_required_gb=vram_required_gb,
                disk_required_gb=disk_required_gb,
                est_cost_per_hr=cost,
                parallelism="single_gpu" if count == 1 else multi_gpu_parallelism,
                rationale=list(rationale),
            )
            candidate_vram = offer.vram_gb * count
            if _is_better(candidate, best, candidate_vram=candidate_vram, best_vram=best_vram):
                best = candidate
                best_vram = candidate_vram
            break  # smallest feasible count for this type found

    if best is None:
        budget = f" under ${max_cost_per_hr:.2f}/hr" if max_cost_per_hr is not None else ""
        raise ValueError(
            f"No available instance type fits ~{vram_required_gb:.0f} GB VRAM{budget}. "
            "Consider 4-bit quantization, a shorter max_length, or raising the budget."
        )

    best.rationale.append(
        f"Picked {best.gpu_count}× {best.gpu_type_id} ({best.parallelism}), "
        + (f"~${best.est_cost_per_hr:.2f}/hr." if best.est_cost_per_hr is not None else "price unknown.")
    )
    return best


def _is_better(
    candidate: SizingDecision,
    best: Optional[SizingDecision],
    *,
    candidate_vram: Optional[float] = None,
    best_vram: Optional[float] = None,
) -> bool:
    if best is None:
        return True
    c_cost = candidate.est_cost_per_hr
    b_cost = best.est_cost_per_hr
    if c_cost is not None and b_cost is not None and c_cost != b_cost:
        return c_cost < b_cost
    if (c_cost is None) != (b_cost is None):
        return c_cost is not None  # prefer known prices
    if candidate.gpu_count != best.gpu_count:
        return candidate.gpu_count < best.gpu_count
    if candidate_vram is not None and best_vram is not None and candidate_vram != best_vram:
        return candidate_vram < best_vram
    return False
