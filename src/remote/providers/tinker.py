"""
Tinker (Thinking Machines Lab) provider: hosted LoRA training, SFT and DPO only.

Tinker is not an instance rental. There is no machine to provision, poll or
terminate: the control plane tokenizes the dataset locally and sends
``forward_backward`` / ``optim_step`` calls to Tinker's hosted trainer, which
keeps the LoRA weights server-side. So this provider sits next to RunPod
rather than inside the instance/worker pipeline:

* :class:`TinkerProvider` satisfies the :class:`ComputeProvider` factory
  contract, but every instance method raises a clear :class:`ProviderError`.
* :func:`build_tinker_plan` is the dry run: model, mode, LoRA/optimizer
  mapping, step and token budget, and an estimated cost. It never calls the
  Tinker API. ``POST /remote/plan`` returns it.
* :func:`run_training_tinker` is the job runner (dispatched from
  ``merlina._make_training_callback``). With ``TINKER_LIVE_ENABLED`` unset
  (the default) it only records a dry-run plan, with exact token counts from
  the model's HF tokenizer when it can load one, then stops.

Safety: the ``tinker`` SDK is imported lazily, and :meth:`TinkerProvider.service_client`
is the single place an SDK client gets created. It refuses unless live runs
are enabled *and* ``TINKER_API_KEY`` is set, so no test and no default
configuration can reach the paid API.

SDK reference: https://tinker-docs.thinkingmachines.ai/ (DPO follows the
tinker-cookbook recipe: reference logprobs from a sampling-client snapshot of
the initial weights, loss via ``forward_backward_custom``).
"""

from __future__ import annotations

import importlib
import logging
import math
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..spec import GpuOffer, InstanceSpec, RemoteInstance
from .base import ComputeProvider, ProviderError

logger = logging.getLogger(__name__)

SUPPORTED_MODES = ("sft", "dpo")
ATTN_MODULES = {"q_proj", "k_proj", "v_proj", "o_proj"}
MLP_MODULES = {"gate_proj", "up_proj", "down_proj"}

# Train/prefill list prices, USD per 1M tokens, at each model's shortest
# context tier (promotional discounts included as listed). Estimates only:
# Tinker bills from its own meter. Keyed by the lower-cased model name
# without org prefix or ":peft:..." suffix.
PRICING_AS_OF = "2026-10-19"
PRICING_URL = "https://thinkingmachines.ai/tinker/pricing/"
TINKER_PRICES_PER_MTOK: Dict[str, Dict[str, float]] = {
    "inkling-2-mini": {"prefill": 0.15, "train": 0.75},
    "inkling-2-small": {"prefill": 0.30, "train": 1.50},
    "qwen3.5-4b": {"prefill": 0.33, "train": 0.737},
    "qwen3.5-9b": {"prefill": 0.30, "train": 1.463},
    "qwen3.5-9b-base": {"prefill": 0.30, "train": 1.463},
    "qwen3.8-27b": {"prefill": 0.6975, "train": 4.103},
    "qwen3.6-35b-a3b": {"prefill": 0.45, "train": 1.177},
    "qwen3.5-35b-a3b-base": {"prefill": 0.54, "train": 1.177},
    "qwen3.5-397b-a17b": {"prefill": 1.65, "train": 6.60},
    "qwen3-8b": {"prefill": 0.195, "train": 0.44},
    "gpt-oss-120b": {"prefill": 0.33, "train": 0.737},
    "gpt-oss-20b": {"prefill": 0.18, "train": 0.396},
    "kimi-k2.6": {"prefill": 2.205, "train": 4.84},
    "deepseek-v4.1-flash": {"prefill": 0.60, "train": 4.98},
    "glm-5.3": {"prefill": 3.78, "train": 14.58},
    "glm-5.3-flash": {"prefill": 0.84, "train": 5.58},
}
# Tiers above this context length cost more than the prices listed above.
SHORT_CONTEXT_TIER_TOKENS = 32768
# forward_backward_custom runs an extra forward pass (~1.5x the FLOPs of a
# plain forward_backward); forward work is billed at the training rate.
CUSTOM_LOSS_COST_FACTOR = 1.5

_HOSTED_MSG = (
    "Tinker is a hosted training API, not an instance rental: it has no "
    "instances to provision, inspect, proxy or terminate."
)


class TinkerUnsupportedConfig(ProviderError):
    """The config asks for something Tinker can't do (mode, quantization, ...)."""


class TinkerLiveDisabled(ProviderError):
    """A Tinker API call was attempted while live runs are disabled."""


class TinkerStopped(Exception):
    """The user requested a stop; not an error."""


def live_enabled(settings: Any = None) -> bool:
    """Whether paid Tinker API calls are allowed (``TINKER_LIVE_ENABLED``; off by default)."""
    if settings is None:
        from config import settings as app_settings
        settings = app_settings
    return bool(getattr(settings, "tinker_live_enabled", False))


# --------------------------------------------------------------------------
# Compatibility + planning (pure, no SDK)
# --------------------------------------------------------------------------

def check_tinker_compatible(config: Any) -> List[str]:
    """Blocking reasons a config can't run on Tinker (empty list = OK)."""
    problems: List[str] = []
    mode = (getattr(config, "training_mode", "") or "").lower()
    if mode not in SUPPORTED_MODES:
        problems.append(
            f"training_mode '{mode}' is not supported on Tinker. The Tinker provider "
            f"supports only {', '.join(m.upper() for m in SUPPORTED_MODES)}; run "
            f"{mode.upper() or 'this mode'} locally or with remote.provider='runpod'."
        )
    if not getattr(config, "use_lora", True):
        problems.append(
            "Full fine-tuning (use_lora=false) is not supported on Tinker: it trains "
            "LoRA adapters only. Set use_lora=true."
        )
    if getattr(config, "use_4bit", False):
        problems.append(
            "4-bit quantized training (use_4bit=true) is not supported on Tinker: it "
            "trains LoRA against its own hosted weights. Set use_4bit=false."
        )
    return problems


def _price_key(base_model: str) -> str:
    return str(base_model).split("/")[-1].split(":")[0].lower()


def lookup_price(base_model: str) -> Optional[Dict[str, float]]:
    """Known Tinker list prices for a model (USD per 1M tokens), or None."""
    return TINKER_PRICES_PER_MTOK.get(_price_key(base_model))


def _lora_targets(config: Any) -> Tuple[Dict[str, Any], List[str]]:
    """Map Merlina's per-module LoRA targets onto Tinker's coarse switches."""
    targets = set(getattr(config, "target_modules", None) or [])
    to_save = set(getattr(config, "modules_to_save", None) or [])
    lora = {
        "rank": int(getattr(config, "lora_r", 32)),
        "train_attn": bool(targets & ATTN_MODULES),
        "train_mlp": bool(targets & MLP_MODULES),
        "train_unembed": "lm_head" in targets or "lm_head" in to_save,
    }
    warnings: List[str] = []
    if not (lora["train_attn"] or lora["train_mlp"] or lora["train_unembed"]):
        warnings.append("target_modules names no attention/MLP projections; training "
                        "attention and MLP (Tinker's default).")
        lora["train_attn"] = lora["train_mlp"] = True
    unmapped = targets - ATTN_MODULES - MLP_MODULES - {"lm_head"}
    if unmapped:
        warnings.append(f"target_modules {sorted(unmapped)} have no Tinker equivalent and are ignored.")
    if targets & ATTN_MODULES and targets & ATTN_MODULES != ATTN_MODULES:
        warnings.append("Tinker adapts all attention projections or none; partial attention "
                        "target_modules are widened to all of them.")
    if targets & MLP_MODULES and targets & MLP_MODULES != MLP_MODULES:
        warnings.append("Tinker adapts all MLP projections or none; partial MLP "
                        "target_modules are widened to all of them.")
    if to_save - {"lm_head"}:
        warnings.append(f"modules_to_save {sorted(to_save - {'lm_head'})} are not supported "
                        "on Tinker and are ignored (only lm_head maps, via train_unembed).")
    if getattr(config, "lora_alpha", None) not in (None, 32):
        warnings.append("lora_alpha is not configurable on Tinker and is ignored.")
    return lora, warnings


@dataclass
class DatasetStats:
    """Token counts from a tokenized dataset (exact, not estimated)."""
    num_examples: int                 # SFT rows, or DPO pairs
    train_tokens_per_epoch: int       # all positions sent to forward_backward
    reference_tokens: int = 0         # DPO: tokens scored once by the reference model
    truncated_rows: int = 0
    skipped_rows: int = 0


@dataclass
class TinkerPlan:
    """Dry-run report: what a Tinker run would do and roughly cost. No API calls."""
    provider: str
    live_enabled: bool
    base_model: str
    training_mode: str
    lora: Dict[str, Any]
    optimizer: Dict[str, Any]
    num_epochs: int
    examples_per_step: int
    num_examples: Optional[int]
    steps_per_epoch: Optional[int]
    total_steps: Optional[int]
    tokens_exact: bool
    train_tokens: Optional[int]
    reference_prefill_tokens: Optional[int]
    pricing: Optional[Dict[str, Any]]
    est_cost_usd: Optional[float]
    est_cost_usd_upper: Optional[float]
    api_calls: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def build_tinker_plan(config: Any, *, settings: Any = None,
                      dataset_stats: Optional[DatasetStats] = None) -> TinkerPlan:
    """
    Plan a Tinker run without touching the network.

    With ``dataset_stats`` (from :func:`tokenize_rows`) token counts and cost
    are exact-ish; without, they are upper bounds from ``dataset.max_samples``
    x ``max_length``, or unknown when ``max_samples`` is unset.
    Raises :class:`TinkerUnsupportedConfig` for configs Tinker can't run.
    """
    problems = check_tinker_compatible(config)
    if problems:
        raise TinkerUnsupportedConfig(" ".join(problems))

    mode = config.training_mode.lower()
    is_dpo = mode == "dpo"
    lora, warnings = _lora_targets(config)
    epochs = int(config.num_epochs)
    per_step = max(1, int(config.batch_size) * int(config.gradient_accumulation_steps))
    max_length = int(config.max_length)

    remote = getattr(config, "remote", None)
    if remote is not None and (getattr(remote, "gpu_type_id", None) or getattr(remote, "gpu_count", None)):
        warnings.append("remote.gpu_type_id / gpu_count are ignored: Tinker schedules its own hardware.")
    if getattr(config, "optimizer_type", "adamw").lower() not in ("adamw_torch", "adamw_hf", "adamw", "paged_adamw_8bit",
                                                                 "paged_adamw_32bit", "adamw_8bit"):
        warnings.append(f"optimizer_type '{config.optimizer_type}' is not available on Tinker; using AdamW.")
    if getattr(config, "eval_steps", None):
        warnings.append("Evaluation is not run on Tinker; the eval split is unused.")
    if is_dpo and getattr(config, "label_smoothing", 0.0):
        warnings.append("label_smoothing is applied as conservative DPO (cDPO).")
    if getattr(config, "push_to_hub", False):
        warnings.append("push_to_hub is not performed for Tinker runs; weights stay in Tinker "
                        "(tinker:// paths are recorded on the job).")
    if max_length > SHORT_CONTEXT_TIER_TOKENS:
        warnings.append(f"max_length {max_length} may need a longer-context Tinker model "
                        "variant, which is billed at a higher training rate.")

    # ---- sizes ----
    if dataset_stats is not None:
        num_examples: Optional[int] = dataset_stats.num_examples
        train_tokens: Optional[int] = dataset_stats.train_tokens_per_epoch * epochs
        ref_tokens: Optional[int] = dataset_stats.reference_tokens if is_dpo else 0
        tokens_exact = True
        if dataset_stats.truncated_rows:
            warnings.append(f"{dataset_stats.truncated_rows} rows exceed max_length={max_length} "
                            "and will be truncated.")
        if dataset_stats.skipped_rows:
            warnings.append(f"{dataset_stats.skipped_rows} rows have an empty response and are skipped.")
    else:
        tokens_exact = False
        num_examples = getattr(getattr(config, "dataset", None), "max_samples", None)
        if num_examples:
            seqs = num_examples * (2 if is_dpo else 1)
            train_tokens = seqs * max_length * epochs
            ref_tokens = seqs * max_length if is_dpo else 0
            warnings.append("Token counts are upper bounds (every row at max_length); the job's "
                            "dry run tokenizes the dataset for exact numbers.")
        else:
            train_tokens = ref_tokens = None
            warnings.append("Dataset size unknown (dataset.max_samples unset): steps and cost "
                            "can't be estimated here. Submit the job with live runs disabled "
                            "to get an exact dry-run report.")

    steps_per_epoch = math.ceil(num_examples / per_step) if num_examples else None
    total_steps = steps_per_epoch * epochs if steps_per_epoch else None

    # ---- cost ----
    price = lookup_price(config.base_model)
    pricing = None
    est = est_upper = None
    if price is None:
        warnings.append(f"No Tinker list price known for '{config.base_model}'; cost not "
                        f"estimated (see {PRICING_URL}).")
    else:
        pricing = {"usd_per_mtok": dict(price), "as_of": PRICING_AS_OF, "source": PRICING_URL}
        if train_tokens is not None:
            train_cost = train_tokens * price["train"] / 1e6
            ref_cost = (ref_tokens or 0) * price["prefill"] / 1e6
            est = round(train_cost + ref_cost, 6)
            est_upper = round(train_cost * (CUSTOM_LOSS_COST_FACTOR if is_dpo else 1.0) + ref_cost, 6)

    optimizer = {
        "type": "adamw",
        "learning_rate": float(config.learning_rate),
        "beta1": float(getattr(config, "adam_beta1", 0.9)),
        "beta2": float(getattr(config, "adam_beta2", 0.999)),
        "eps": float(getattr(config, "adam_epsilon", 1e-8)),
        "weight_decay": float(getattr(config, "weight_decay", 0.0)),
        "grad_clip_norm": float(getattr(config, "max_grad_norm", 0.0)),
        "lr_schedule": _schedule_kind(getattr(config, "lr_scheduler_type", "constant"), warnings),
        "warmup_steps": int(round((total_steps or 0) * float(getattr(config, "warmup_ratio", 0.0)))),
    }
    if is_dpo:
        optimizer["dpo_beta"] = float(config.beta)
        optimizer["label_smoothing"] = float(getattr(config, "label_smoothing", 0.0))

    n = total_steps if total_steps is not None else "N"
    api_calls = [
        "ServiceClient(api_key=TINKER_API_KEY)",
        "get_server_capabilities() (check the base model is hosted)",
        (f"create_lora_training_client(base_model={config.base_model!r}, rank={lora['rank']}, "
         f"train_attn={lora['train_attn']}, train_mlp={lora['train_mlp']}, "
         f"train_unembed={lora['train_unembed']})"),
    ]
    if is_dpo:
        api_calls += [
            "save_weights_and_get_sampling_client() (frozen reference policy)",
            f"compute_logprobs x {2 * num_examples if num_examples else '2N'} (reference, once per sequence)",
            f"forward_backward_custom(dpo_loss) x {n}",
        ]
    else:
        api_calls.append(f"forward_backward(cross_entropy) x {n}")
    api_calls += [f"optim_step(AdamParams) x {n}",
                  f"save_state({config.output_name!r})",
                  f"save_weights_for_sampler({config.output_name!r})"]

    return TinkerPlan(
        provider="tinker",
        live_enabled=live_enabled(settings),
        base_model=config.base_model,
        training_mode=mode,
        lora=lora,
        optimizer=optimizer,
        num_epochs=epochs,
        examples_per_step=per_step,
        num_examples=num_examples,
        steps_per_epoch=steps_per_epoch,
        total_steps=total_steps,
        tokens_exact=tokens_exact,
        train_tokens=train_tokens,
        reference_prefill_tokens=ref_tokens,
        pricing=pricing,
        est_cost_usd=est,
        est_cost_usd_upper=est_upper,
        api_calls=api_calls,
        warnings=warnings,
    )


def _schedule_kind(kind: str, warnings: List[str]) -> str:
    kind = (kind or "constant").lower()
    if kind in ("cosine", "linear", "constant"):
        return kind
    if kind == "constant_with_warmup":
        return "constant"
    warnings.append(f"lr_scheduler_type '{kind}' is not implemented for Tinker; using cosine.")
    return "cosine"


def learning_rate_at(step: int, total_steps: int, base_lr: float, warmup_steps: int, kind: str) -> float:
    """LR for 0-based ``step``: linear warmup, then constant/linear/cosine decay to 0."""
    if warmup_steps and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    if kind == "constant":
        return base_lr
    span = max(1, total_steps - warmup_steps)
    progress = min(1.0, (step - warmup_steps) / span)
    if kind == "linear":
        return base_lr * (1.0 - progress)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


# --------------------------------------------------------------------------
# Tokenization (pure; any HF-style tokenizer with .encode)
# --------------------------------------------------------------------------

@dataclass
class TokenizedSequence:
    """``tokens`` is the full sequence; ``weights`` aligns with ``tokens[1:]`` (the targets)."""
    tokens: List[int]
    weights: List[float]

    @property
    def model_input(self) -> List[int]:
        return self.tokens[:-1]

    @property
    def targets(self) -> List[int]:
        return self.tokens[1:]


def _encode(tokenizer: Any, text: str) -> List[int]:
    # Formatted prompts already carry any BOS/special tokens from the template.
    return list(tokenizer.encode(text or "", add_special_tokens=False))


def build_sequence(prompt_ids: Sequence[int], completion_ids: Sequence[int],
                   max_length: int) -> Tuple[TokenizedSequence, bool]:
    """Prompt + completion with loss only on the completion; fits ``max_length``.

    Over-long rows keep the END of the prompt, and the completion is capped at
    half the window (Merlina's auto prompt budget).
    """
    p, c = list(prompt_ids), list(completion_ids)
    truncated = False
    if len(p) + len(c) > max_length:
        truncated = True
        c = c[:max(max_length - len(p), max_length // 2)]
        keep = max_length - len(c)
        p = p[-keep:] if keep > 0 else []
    full = p + c
    weights_full = [0.0] * len(p) + [1.0] * len(c)
    return TokenizedSequence(tokens=full, weights=weights_full[1:]), truncated


def tokenize_rows(rows: Sequence[Dict[str, Any]], tokenizer: Any, mode: str,
                  max_length: int) -> Tuple[List[Any], DatasetStats]:
    """Formatted rows -> SFT sequences, or DPO (chosen, rejected) pairs, plus stats."""
    mode = mode.lower()
    examples: List[Any] = []
    train_tokens = truncated_rows = skipped = 0
    for row in rows:
        prompt_ids = _encode(tokenizer, row.get("prompt", ""))
        chosen_ids = _encode(tokenizer, row.get("chosen", ""))
        if not chosen_ids:
            skipped += 1
            continue
        if mode == "dpo":
            rejected_ids = _encode(tokenizer, row.get("rejected", "") or "")
            if not rejected_ids:
                skipped += 1
                continue
            chosen, t1 = build_sequence(prompt_ids, chosen_ids, max_length)
            rejected, t2 = build_sequence(prompt_ids, rejected_ids, max_length)
            examples.append((chosen, rejected))
            train_tokens += len(chosen.weights) + len(rejected.weights)
            truncated_rows += int(t1 or t2)
        else:
            seq, t = build_sequence(prompt_ids, chosen_ids, max_length)
            examples.append(seq)
            train_tokens += len(seq.weights)
            truncated_rows += int(t)
    ref_tokens = sum(len(c.tokens) + len(r.tokens) for c, r in examples) if mode == "dpo" else 0
    return examples, DatasetStats(
        num_examples=len(examples),
        train_tokens_per_epoch=train_tokens,
        reference_tokens=ref_tokens,
        truncated_rows=truncated_rows,
        skipped_rows=skipped,
    )


# --------------------------------------------------------------------------
# Provider (SDK access lives here and only here)
# --------------------------------------------------------------------------

def _import_tinker():
    try:
        return importlib.import_module("tinker")
    except ImportError as e:
        raise ProviderError(
            "The Tinker provider needs the `tinker` SDK for live runs: pip install tinker"
        ) from e


class TinkerProvider(ComputeProvider):
    """Hosted-API provider. Instance methods raise; use plan() / service_client()."""
    name = "tinker"

    def __init__(self, api_key: Optional[str] = None, *, settings: Any = None):
        self._api_key = api_key
        self._settings = settings

    # ---- ComputeProvider contract: not applicable to a hosted API ----

    def provision(self, spec: InstanceSpec) -> RemoteInstance:
        raise ProviderError(_HOSTED_MSG)

    def get_instance(self, instance_id: str) -> RemoteInstance:
        raise ProviderError(_HOSTED_MSG)

    def terminate(self, instance_id: str) -> None:
        raise ProviderError(_HOSTED_MSG)

    def list_gpu_offers(self) -> List[GpuOffer]:
        raise ProviderError(_HOSTED_MSG + " Use POST /remote/plan for a Tinker dry run.")

    def proxy_url(self, instance: RemoteInstance, port: int) -> Optional[str]:
        raise ProviderError(_HOSTED_MSG)

    # ---- Tinker-specific ----

    @property
    def live_enabled(self) -> bool:
        return live_enabled(self._settings)

    def plan(self, config: Any, dataset_stats: Optional[DatasetStats] = None) -> TinkerPlan:
        return build_tinker_plan(config, settings=self._settings, dataset_stats=dataset_stats)

    def service_client(self):
        """Create a ``tinker.ServiceClient``. The only gate to the paid API."""
        if not self.live_enabled:
            raise TinkerLiveDisabled(
                "Tinker live runs are disabled. Set TINKER_LIVE_ENABLED=true in .env to "
                "allow paid API calls (review the dry-run plan first)."
            )
        if not self._api_key:
            raise ProviderError("Tinker live runs require TINKER_API_KEY in .env.")
        return _import_tinker().ServiceClient(api_key=self._api_key)


def check_model_hosted(service: Any, base_model: str) -> None:
    """Fail fast if Tinker doesn't host ``base_model`` (skipped if the listing is unavailable)."""
    try:
        caps = service.get_server_capabilities()
        models = getattr(caps, "supported_models", None) or []
        names = {getattr(m, "model_name", None) or getattr(m, "name", None) or str(m) for m in models}
    except Exception as e:  # deprecated/changed endpoint: don't block on the check itself
        logger.warning("Could not list Tinker models (%s); skipping the hosted-model check", e)
        return
    if names and base_model not in names:
        raise ProviderError(
            f"Tinker does not host base model '{base_model}'. Available: {', '.join(sorted(names))}"
        )


# --------------------------------------------------------------------------
# Training loops (live only)
# --------------------------------------------------------------------------

def _datum(types: Any, seq: TokenizedSequence):
    return types.Datum(
        model_input=types.ModelInput.from_ints(tokens=seq.model_input),
        loss_fn_inputs={"weights": seq.weights, "target_tokens": seq.targets},
    )


def _batches(n: int, per_step: int, epochs: int, seed: int, shuffle: bool):
    rng = random.Random(seed)
    for _ in range(epochs):
        order = list(range(n))
        if shuffle:
            rng.shuffle(order)
        for i in range(0, n, per_step):
            yield order[i:i + per_step]


def reference_logprob_sum(logprobs: Sequence[Optional[float]], weights: Sequence[float]) -> float:
    """Weighted sum of a reference model's logprobs over the target positions.

    ``compute_logprobs`` scores the full sequence; position 0 has no logprob,
    so ``logprobs[1:]`` lines up with ``weights``.
    """
    return float(sum((lp or 0.0) * w for lp, w in zip(list(logprobs)[1:], weights)))


def make_dpo_loss_fn(weights: List[List[float]], ref_sums: List[float], beta: float,
                     label_smoothing: float = 0.0) -> Callable:
    """DPO loss for ``forward_backward_custom`` over interleaved [c0, r0, c1, r1, ...] data."""

    def dpo_loss(data, logprobs_list):
        import torch
        import torch.nn.functional as F

        seq = [torch.dot(lp.float(), torch.tensor(w, dtype=torch.float32))
               for lp, w in zip(logprobs_list, weights)]
        chosen = torch.stack(seq[0::2])
        rejected = torch.stack(seq[1::2])
        ref = torch.tensor(ref_sums, dtype=torch.float32)
        chosen_ratio = chosen - ref[0::2]
        rejected_ratio = rejected - ref[1::2]
        logits = beta * (chosen_ratio - rejected_ratio)
        losses = -(1 - label_smoothing) * F.logsigmoid(logits) - label_smoothing * F.logsigmoid(-logits)
        loss = losses.mean()
        metrics = {
            "dpo_loss": float(loss.detach()),
            "accuracy": float((logits > 0).float().mean()),
            "margin": float((chosen_ratio - rejected_ratio).mean().detach()),
            "chosen_reward": float((beta * chosen_ratio).mean().detach()),
            "rejected_reward": float((beta * rejected_ratio).mean().detach()),
        }
        return loss, metrics

    return dpo_loss


def _train_loop(*, types: Any, training_client: Any, examples: List[Any], plan: TinkerPlan,
                config: Any, job_id: str, job_manager: Any, event_loop: Any,
                reference_client: Any = None) -> None:
    is_dpo = plan.training_mode == "dpo"
    opt = plan.optimizer
    total = plan.total_steps or 1
    ref_cache: Dict[int, Tuple[float, float]] = {}   # pair index -> (chosen, rejected) ref sums

    for step, batch in enumerate(_batches(len(examples), plan.examples_per_step, plan.num_epochs,
                                          int(getattr(config, "seed", 42)),
                                          bool(getattr(config, "shuffle_dataset", True)))):
        job = job_manager.get_job(job_id)
        if job is not None and job.stop_requested:
            raise TinkerStopped()
        lr = learning_rate_at(step, total, opt["learning_rate"], opt["warmup_steps"], opt["lr_schedule"])
        adam = types.AdamParams(learning_rate=lr, beta1=opt["beta1"], beta2=opt["beta2"],
                                eps=opt["eps"], weight_decay=opt["weight_decay"],
                                grad_clip_norm=opt["grad_clip_norm"])
        extra: Dict[str, Any] = {}
        if is_dpo:
            missing = [i for i in batch if i not in ref_cache]
            futures = [(i, reference_client.compute_logprobs(types.ModelInput.from_ints(tokens=s.tokens)))
                       for i in missing for s in examples[i]]
            for k in range(0, len(futures), 2):
                i = futures[k][0]
                c, r = examples[i]
                ref_cache[i] = (reference_logprob_sum(futures[k][1].result(), c.weights),
                                reference_logprob_sum(futures[k + 1][1].result(), r.weights))
            seqs = [s for i in batch for s in examples[i]]
            refs = [v for i in batch for v in ref_cache[i]]
            loss_fn = make_dpo_loss_fn([s.weights for s in seqs], refs, opt["dpo_beta"],
                                       opt.get("label_smoothing", 0.0))
            fb = training_client.forward_backward_custom([_datum(types, s) for s in seqs], loss_fn)
            optim = training_client.optim_step(adam)
            result = fb.result()
            metrics = dict(getattr(result, "metrics", None) or {})
            loss = metrics.get("dpo_loss")
            extra = {k: v for k, v in metrics.items() if k != "dpo_loss"}
        else:
            seqs = [examples[i] for i in batch]
            fb = training_client.forward_backward([_datum(types, s) for s in seqs], "cross_entropy")
            optim = training_client.optim_step(adam)
            result = fb.result()
            metrics = dict(getattr(result, "metrics", None) or {})
            weight = sum(sum(s.weights) for s in seqs) or 1.0
            loss = metrics["loss:sum"] / weight if "loss:sum" in metrics else None
        optim.result()

        done = step + 1
        job_manager.add_metric(job_id, step=done, loss=loss, learning_rate=lr, extra=extra or None)
        job_manager.update_job(job_id, current_step=done, total_steps=total, loss=loss,
                               learning_rate=lr, progress=0.1 + 0.8 * done / total)
        _ws(event_loop, job_id, "training", 0.1 + 0.8 * done / total,
            f"Tinker step {done}/{total}" + (f" loss={loss:.4f}" if loss is not None else ""))


# --------------------------------------------------------------------------
# Job runner
# --------------------------------------------------------------------------

def _ws(event_loop: Any, job_id: str, status: str, progress: Optional[float], message: str) -> None:
    try:
        from src.websocket_manager import websocket_manager
        websocket_manager.schedule(
            websocket_manager.send_status_update(job_id=job_id, status=status,
                                                 progress=progress, message=message),
            event_loop,
        )
    except Exception:  # live updates are best-effort
        logger.debug("WebSocket update failed for %s", job_id, exc_info=True)


def _set_status(job_manager: Any, event_loop: Any, job_id: str, status: str,
                progress: Optional[float], message: str, **fields) -> None:
    job_manager.update_job(job_id, status=status, progress=progress, **fields)
    _ws(event_loop, job_id, status, progress, message)


def load_hf_tokenizer(config: Any):
    """The base model's HF tokenizer, for dry-run token counts (no Tinker call)."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(config.base_model, token=getattr(config, "hf_token", None))


def load_formatted_rows(config: Any, uploaded_datasets: Optional[dict], tokenizer: Any) -> List[Dict[str, Any]]:
    """Load + format the training split locally with Merlina's dataset pipeline."""
    from dataset_handlers import DatasetPipeline, get_formatter
    from dataset_handlers.factory import create_loader_from_config

    ds = config.dataset
    loader = create_loader_from_config(source_config=ds.source, uploaded_datasets=uploaded_datasets,
                                       hf_token=config.hf_token)
    additional = []
    for extra in getattr(ds, "additional_sources", None) or []:
        extra_loader = create_loader_from_config(source_config=extra, uploaded_datasets=uploaded_datasets,
                                                 hf_token=config.hf_token)
        additional.append((extra_loader, getattr(extra, "column_mapping", None),
                           ds.convert_messages_format))
    fmt = ds.format.format_type
    formatter = get_formatter(format_type=fmt, custom_templates=ds.format.custom_templates,
                              tokenizer=tokenizer if fmt == "tokenizer" else None)
    pipeline = DatasetPipeline(
        loader=loader,
        formatter=formatter,
        column_mapping=ds.column_mapping,
        test_size=0.0,                  # no evals on Tinker: train on everything
        max_samples=ds.max_samples,
        seed=config.seed,
        shuffle=config.shuffle_dataset,
        training_mode=config.training_mode,
        convert_messages_format=ds.convert_messages_format,
        additional_loaders=additional or None,
        deduplicate=ds.deduplicate,
        dedupe_strategy=ds.dedupe_strategy,
        system_prompt=ds.system_prompt,
        system_prompt_mode=ds.system_prompt_mode,
        tokenizer=tokenizer,
    )
    train_dataset, _ = pipeline.prepare()
    return [dict(row) for row in train_dataset]


def run_training_tinker(
    job_id: str,
    config: Any,
    job_manager: Any,
    uploaded_datasets: Optional[dict] = None,
    event_loop: Any = None,
    *,
    provider: Optional[TinkerProvider] = None,
    settings: Any = None,
    tokenizer_loader: Callable[[Any], Any] = load_hf_tokenizer,
    rows_loader: Callable[[Any, Optional[dict], Any], List[Dict[str, Any]]] = load_formatted_rows,
) -> None:
    """
    Run (or, by default, dry-run) a Tinker job. Never raises; outcomes land on the job.

    Live runs disabled -> tokenize locally, record ``metrics.tinker_plan``, status ``stopped``.
    Live runs enabled  -> train on Tinker, record ``metrics.tinker`` (tinker:// paths),
    status ``completed``.
    """
    if settings is None:
        from config import settings as app_settings
        settings = app_settings
    if provider is None:
        provider = TinkerProvider(getattr(settings, "tinker_api_key", None), settings=settings)

    try:
        _set_status(job_manager, event_loop, job_id, "initializing", 0.0, "Planning Tinker run")
        plan = provider.plan(config)       # rejects unsupported modes before any work

        if not provider.live_enabled:
            try:
                tokenizer = tokenizer_loader(config)
                rows = rows_loader(config, uploaded_datasets, tokenizer)
                _, stats = tokenize_rows(rows, tokenizer, config.training_mode, config.max_length)
                plan = provider.plan(config, dataset_stats=stats)
            except Exception as e:
                logger.warning("Tinker dry run for %s could not tokenize the dataset: %s", job_id, e)
                plan.warnings.append(f"Exact token counts unavailable ({e}); figures are estimates.")
            job_manager.update_job(job_id, metrics={"tinker_plan": plan.to_dict()})
            _set_status(job_manager, event_loop, job_id, "stopped", 0.0,
                        "Tinker dry run complete (live runs disabled)",
                        error="Dry run only: Tinker live runs are disabled, so no API calls were "
                              "made. The plan is in this job's metrics (tinker_plan). Set "
                              "TINKER_LIVE_ENABLED=true to run for real.")
            return

        types = _import_tinker().types
        service = provider.service_client()
        check_model_hosted(service, config.base_model)
        _set_status(job_manager, event_loop, job_id, "loading_model", 0.02, "Creating Tinker LoRA client")
        training_client = service.create_lora_training_client(
            base_model=config.base_model, rank=plan.lora["rank"], seed=int(config.seed),
            train_mlp=plan.lora["train_mlp"], train_attn=plan.lora["train_attn"],
            train_unembed=plan.lora["train_unembed"],
        ).result()

        _set_status(job_manager, event_loop, job_id, "loading_dataset", 0.05, "Tokenizing dataset")
        tokenizer = training_client.get_tokenizer()
        rows = rows_loader(config, uploaded_datasets, tokenizer)
        examples, stats = tokenize_rows(rows, tokenizer, config.training_mode, config.max_length)
        if not examples:
            raise ProviderError("No usable training rows after tokenization.")
        plan = provider.plan(config, dataset_stats=stats)
        job_manager.update_job(job_id, metrics={"tinker_plan": plan.to_dict()},
                               total_steps=plan.total_steps)

        reference_client = None
        if plan.training_mode == "dpo":
            reference_client = training_client.save_weights_and_get_sampling_client(
                name=f"{config.output_name}-reference").result()

        _set_status(job_manager, event_loop, job_id, "training", 0.1, "Training on Tinker")
        stopped = False
        try:
            _train_loop(types=types, training_client=training_client, examples=examples, plan=plan,
                        config=config, job_id=job_id, job_manager=job_manager,
                        event_loop=event_loop, reference_client=reference_client)
        except TinkerStopped:
            stopped = True

        _set_status(job_manager, event_loop, job_id, "saving", 0.92, "Saving weights on Tinker")
        state = training_client.save_state(name=config.output_name).result()
        result: Dict[str, Any] = {"state_path": getattr(state, "path", None)}
        if not stopped:
            sampler = training_client.save_weights_for_sampler(name=config.output_name).result()
            result["sampler_weights_path"] = getattr(sampler, "path", None)
        job_manager.update_job(job_id, metrics={"tinker_plan": plan.to_dict(), "tinker": result})
        if stopped:
            _set_status(job_manager, event_loop, job_id, "stopped", None,
                        "Stopped; Tinker state saved for resume")
        else:
            _set_status(job_manager, event_loop, job_id, "completed", 1.0, "Tinker training complete")
    except Exception as e:
        logger.error("Tinker job %s failed: %s", job_id, e, exc_info=not isinstance(e, ProviderError))
        try:
            _set_status(job_manager, event_loop, job_id, "failed", None, f"Tinker run failed: {e}",
                        error=str(e))
        except Exception:
            logger.exception("Could not record failure for Tinker job %s", job_id)
