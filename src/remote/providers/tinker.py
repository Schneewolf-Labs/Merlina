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

Money: live runs fail closed on cost. The effective cap is the job's
``remote.max_cost_usd``, else the server's ``TINKER_MAX_COST_USD``; with
neither, or when the plan's upper-bound estimate exceeds it (or can't be
computed), the run is refused before ``service_client()`` is called. The
estimate is re-checked with Tinker's own token counts before the first
step, and ``_train_loop`` keeps a running estimate (same price table and
formula) that stops the run, state saved, before a step would pass the cap.
These are list-price estimates; Tinker bills from its own meter.

Data: a live run sends the tokenized training rows to Thinking Machines.

Rendering: dry runs and live runs render and tokenize rows identically, on
this machine, with the base model's HuggingFace tokenizer (the Tinker model id
minus any ``:peft:...`` / ``:free`` suffix). With ``format_type="tokenizer"``
the model's own chat template is required: a missing or failing template is
an error, never a silent fallback to plain text. Once the training client
exists, the HF tokenizer's ids are cross-checked against Tinker's tokenizer
(when the SDK can load one) and a mismatch fails the run before step 1.

Free tier: model ids with a ``:free`` suffix are priced at $0 (no cost cap
needed; the running guard still runs, against a $0 cap) and allow LoRA rank
<= 64.

Hung calls: every SDK future the run waits on is bounded (setup calls by
``TINKER_SETUP_TIMEOUT_SECONDS``, training calls by
``TINKER_STEP_TIMEOUT_SECONDS``), and an HTTP 402 is reported as a billing
block rather than a generic failure.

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
ALL_LINEAR = "all-linear"   # Tinker: attention + MLP + unembedding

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
# Free-tier model variants (":free" suffix) cost nothing and cap the LoRA rank.
FREE_TIER_SUFFIX = "free"
FREE_TIER_MAX_RANK = 64
FREE_TIER_PRICE: Dict[str, float] = {"prefill": 0.0, "train": 0.0}
# Merlina's built-in templates: not the model's own chat template, so the plan
# warns when a Tinker job uses one ("tokenizer" renders the model's own; "raw" none).
_HARDCODED_FORMATS = {"chatml", "llama3", "mistral", "qwen3", "custom"}

_HOSTED_MSG = (
    "Tinker is a hosted training API, not an instance rental: it has no "
    "instances to provision, inspect, proxy or terminate."
)


class TinkerUnsupportedConfig(ProviderError):
    """The config asks for something Tinker can't do (mode, quantization, ...)."""


class TinkerLiveDisabled(ProviderError):
    """A Tinker API call was attempted while live runs are disabled."""


class TinkerCostCapExceeded(ProviderError):
    """A live run was refused before any API call: no cost cap, no estimate, or over the cap."""


class TinkerUnresponsive(ProviderError):
    """Tinker didn't answer a call in time (e.g. the account is billing-blocked or rate-limited)."""

    def __init__(self, message: str = "", *, what: Optional[str] = None,
                 seconds: Optional[float] = None):
        super().__init__(message)
        self.what = what
        self.seconds = seconds


class TinkerTokenizerMismatch(ProviderError):
    """The local HF tokenizer and Tinker's tokenizer disagree on token ids."""


# --------------------------------------------------------------------------
# Model ids
# --------------------------------------------------------------------------

def hf_model_id(base_model: str) -> str:
    """The HuggingFace repo behind a Tinker model id.

    Tinker ids may carry a variant suffix after the repo name
    (``org/Model:peft:65536``, ``org/Model:peft:65536:free``); the tokenizer and
    config live in the bare ``org/Model`` repo.
    """
    return str(base_model).split(":", 1)[0]


def model_variant(base_model: str) -> List[str]:
    """The ``:``-separated suffix parts of a Tinker model id (``[]`` for a bare id)."""
    return [p for p in str(base_model).split(":")[1:] if p]


def is_free_tier(base_model: str) -> bool:
    """Whether a Tinker model id names the free tier (a ``:free`` suffix part)."""
    return FREE_TIER_SUFFIX in (p.lower() for p in model_variant(base_model))


class TinkerStopped(Exception):
    """The run stopped early without an error: a user stop request, or the
    running cost guard (``reason`` then explains why; it lands on the job)."""

    def __init__(self, reason: Optional[str] = None):
        super().__init__(reason or "")
        self.reason = reason


def live_enabled(settings: Any = None) -> bool:
    """Whether paid Tinker API calls are allowed (``TINKER_LIVE_ENABLED``; off by default)."""
    if settings is None:
        from config import settings as app_settings
        settings = app_settings
    return bool(getattr(settings, "tinker_live_enabled", False))


def resolve_cost_cap(config: Any, settings: Any = None) -> Tuple[Optional[float], Optional[str]]:
    """The effective spend cap for a Tinker run, and where it came from.

    ``remote.max_cost_usd`` on the job wins; otherwise the server default
    ``TINKER_MAX_COST_USD``. ``(None, None)`` means no cap, which live runs refuse.
    Free-tier models (``:free``) need no cap: with none set they get a $0 cap
    (source ``"free_tier"``), so the cost guard still runs and would stop the
    run if a step were ever priced above zero.
    """
    job_cap = getattr(getattr(config, "remote", None), "max_cost_usd", None)
    if job_cap is not None:
        return float(job_cap), "job"
    if settings is None:
        from config import settings as app_settings
        settings = app_settings
    server_cap = getattr(settings, "tinker_max_cost_usd", None)
    if server_cap is not None:
        return float(server_cap), "server"
    if is_free_tier(getattr(config, "base_model", "") or ""):
        return 0.0, "free_tier"
    return None, None


def resolve_checkpoint_ttl_seconds(
    config: Any, settings: Any = None
) -> Tuple[Optional[int], Optional[str]]:
    """Effective checkpoint TTL in seconds: ``remote.checkpoint_ttl_seconds``, else server default."""
    remote = getattr(config, "remote", None)
    job_ttl = getattr(remote, "checkpoint_ttl_seconds", None) if remote is not None else None
    if job_ttl is not None:
        return int(job_ttl), "job"
    if settings is None:
        from config import settings as app_settings
        settings = app_settings
    server_ttl = getattr(settings, "tinker_checkpoint_ttl_seconds", None)
    if server_ttl is not None:
        return int(server_ttl), "server"
    return None, None


# Plans and running totals are rounded to 6 decimals; don't trip on that.
_COST_EPSILON = 1e-6


def format_usd(amount: float) -> str:
    """Dollars for messages; small amounts keep enough digits to be distinguishable."""
    return f"${amount:.2f}" if abs(amount) >= 1 else f"${amount:.4f}"


def cost_cap_problem(plan: "TinkerPlan") -> Optional[str]:
    """Why a live run with this plan must not start (None = within the cap).

    Fails closed: no cap, no price, or no size estimate all refuse, because
    then nothing bounds what the run could bill.
    """
    if plan.cost_cap_usd is None:
        return ("Live Tinker runs need a cost cap: set remote.max_cost_usd on the job or "
                "TINKER_MAX_COST_USD in the server's .env. Nothing was sent to Tinker.")
    if plan.pricing is None:
        return (f"No Tinker list price is known for '{plan.base_model}', so the "
                f"{format_usd(plan.cost_cap_usd)} cost cap can't be enforced. Live run refused; "
                "nothing was sent to Tinker.")
    if plan.est_cost_usd_upper is None:
        return ("The run's cost can't be estimated (the dataset couldn't be tokenized locally and "
                "dataset.max_samples is unset), so the cost cap can't be checked. Set "
                "dataset.max_samples for an upper bound, or make the base model's HuggingFace "
                "tokenizer loadable. Nothing was sent to Tinker.")
    if plan.est_cost_usd_upper > plan.cost_cap_usd + _COST_EPSILON:
        return (f"Estimated cost up to {format_usd(plan.est_cost_usd_upper)} exceeds the "
                f"{format_usd(plan.cost_cap_usd)} cost cap ({plan.cost_cap_source} setting). Raise "
                "remote.max_cost_usd / TINKER_MAX_COST_USD, or shrink the run (max_samples, "
                "num_epochs, max_length). Nothing was sent to Tinker.")
    return None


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
    base_model = getattr(config, "base_model", "") or ""
    rank = int(getattr(config, "lora_r", 0) or 0)
    if is_free_tier(base_model) and rank > FREE_TIER_MAX_RANK:
        problems.append(
            f"lora_r={rank} is above the Tinker free tier's maximum LoRA rank of "
            f"{FREE_TIER_MAX_RANK} ('{base_model}'). Set lora_r to {FREE_TIER_MAX_RANK} or less, "
            "or use the paid model id (without ':free')."
        )
    return problems


def _price_key(base_model: str) -> str:
    return str(base_model).split("/")[-1].split(":")[0].lower()


def lookup_price(base_model: str) -> Optional[Dict[str, float]]:
    """Known Tinker list prices for a model (USD per 1M tokens), or None.

    Free-tier ids (``:free``) are $0 whatever the model.
    """
    if is_free_tier(base_model):
        return dict(FREE_TIER_PRICE)
    return TINKER_PRICES_PER_MTOK.get(_price_key(base_model))


def _lora_targets(config: Any) -> Tuple[Dict[str, Any], List[str]]:
    """Map Merlina's per-module LoRA targets onto Tinker's coarse switches.

    ``"all-linear"`` in ``target_modules`` means what it means on Tinker: attention, MLP and
    the unembedding (``lm_head``). PEFT's ``"all-linear"`` excludes the output layer, so the
    plan says so when it is used. Otherwise ``lm_head`` is trained only when
    ``target_modules`` or ``modules_to_save`` names it; ``lora["train_unembed_reason"]``
    says which, or how to turn it on.
    """
    targets = set(getattr(config, "target_modules", None) or [])
    to_save = set(getattr(config, "modules_to_save", None) or [])
    all_linear = ALL_LINEAR in targets
    lora = {
        "rank": int(getattr(config, "lora_r", 32)),
        "train_attn": all_linear or bool(targets & ATTN_MODULES),
        "train_mlp": all_linear or bool(targets & MLP_MODULES),
        "train_unembed": all_linear or "lm_head" in targets or "lm_head" in to_save,
    }
    if all_linear:
        reason = f"on: target_modules has '{ALL_LINEAR}' (on Tinker: attention + MLP + unembedding)"
    elif "lm_head" in targets:
        reason = "on: target_modules has 'lm_head'"
    elif "lm_head" in to_save:
        reason = "on: modules_to_save has 'lm_head'"
    else:
        reason = (f"off: lm_head is not trained. To train it (Tinker's train_unembed), add 'lm_head' "
                  f"to target_modules, or use '{ALL_LINEAR}' for attention + MLP + unembedding.")
    lora["train_unembed_reason"] = reason
    warnings: List[str] = []
    if all_linear:
        warnings.append(f"target_modules '{ALL_LINEAR}' trains attention, MLP and the unembedding "
                        "(lm_head) on Tinker; locally PEFT's 'all-linear' excludes lm_head.")
    if not (lora["train_attn"] or lora["train_mlp"] or lora["train_unembed"]):
        warnings.append("target_modules names no attention/MLP projections; training "
                        "attention and MLP (Tinker's default).")
        lora["train_attn"] = lora["train_mlp"] = True
    unmapped = targets - ATTN_MODULES - MLP_MODULES - {"lm_head", ALL_LINEAR}
    if unmapped:
        warnings.append(f"target_modules {sorted(unmapped)} have no Tinker equivalent and are ignored.")
    if not all_linear and targets & ATTN_MODULES and targets & ATTN_MODULES != ATTN_MODULES:
        warnings.append("Tinker adapts all attention projections or none; partial attention "
                        "target_modules are widened to all of them.")
    if not all_linear and targets & MLP_MODULES and targets & MLP_MODULES != MLP_MODULES:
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
    truncated_rows: int = 0           # rows that lost prompt and/or response tokens
    skipped_rows: int = 0             # empty response, or no response token left after truncation
    prompts_truncated: int = 0        # rows whose prompt was cut (or dropped, in drop mode)
    responses_truncated: int = 0      # rows whose response was cut at max_length
    dropped_rows: int = 0             # prompt_truncation="drop": rows removed for not fitting
    prompt_budget: Optional[Dict[str, Any]] = None   # the same report the local runners store
    conversations: Optional[Dict[str, Any]] = None   # messages rows: see tinker_conversations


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
    cost_cap_usd: Optional[float] = None           # effective cap (job, else server default)
    cost_cap_source: Optional[str] = None          # "job" | "server" | None
    cost_check: Optional[str] = None               # why a live run would be refused, or None
    checkpoint_ttl_seconds: Optional[int] = None   # effective checkpoint TTL, or None (no expiry)
    checkpoint_ttl_source: Optional[str] = None    # "job" | "server" | None
    free_tier: bool = False                        # ":free" model id: $0, rank <= 64
    rendering: Dict[str, Any] = field(default_factory=dict)   # tokenizer / template / effort
    prompt_budget: Optional[Dict[str, Any]] = None  # truncation report (exact runs only)
    conversations: Optional[Dict[str, Any]] = None  # messages rows: per-turn mask report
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
    free = is_free_tier(config.base_model)
    rendering = rendering_info(config)
    if rendering["format_type"] in _HARDCODED_FORMATS:
        warnings.append(
            f"format_type '{rendering['format_type']}' renders rows with Merlina's built-in "
            f"'{rendering['format_type']}' template, not the model's own chat template. Use "
            "format_type='tokenizer' to train in the format the model is served with.")

    # ---- sizes ----
    if dataset_stats is not None:
        num_examples: Optional[int] = dataset_stats.num_examples
        train_tokens: Optional[int] = dataset_stats.train_tokens_per_epoch * epochs
        ref_tokens: Optional[int] = dataset_stats.reference_tokens if is_dpo else 0
        tokens_exact = True
        if dataset_stats.prompt_budget and (dataset_stats.truncated_rows or dataset_stats.dropped_rows):
            from src.prompt_budget import format_report
            warnings.append(format_report(dataset_stats.prompt_budget))
        if dataset_stats.skipped_rows:
            warnings.append(f"{dataset_stats.skipped_rows} rows have an empty response (or none left "
                            "after truncation) and are skipped.")
        conv = dataset_stats.conversations
        if conv is not None:
            from .tinker_conversations import format_report as format_conversations, has_notes
            if has_notes(conv):
                warnings.append(format_conversations(conv))
            if getattr(config, "max_prompt_length", None):
                warnings.append("max_prompt_length is ignored for conversation (messages) rows: "
                                "they are fitted whole into max_length, never cut inside an "
                                "assistant turn.")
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
        if free:
            pricing["free_tier"] = True
            est = est_upper = 0.0           # $0 per token: the size doesn't matter
        elif train_tokens is not None:
            # One formula for the headline, the cap check and the running guard
            # in _train_loop (DPO's custom loss included).
            est = est_upper = round(step_cost_usd(price, train_tokens, ref_tokens or 0, is_dpo), 6)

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

    cap, cap_source = resolve_cost_cap(config, settings)
    ttl, ttl_source = resolve_checkpoint_ttl_seconds(config, settings)
    plan = TinkerPlan(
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
        cost_cap_usd=cap,
        cost_cap_source=cap_source,
        checkpoint_ttl_seconds=ttl,
        checkpoint_ttl_source=ttl_source,
        free_tier=free,
        rendering=rendering,
        prompt_budget=dataset_stats.prompt_budget if dataset_stats is not None else None,
        conversations=dataset_stats.conversations if dataset_stats is not None else None,
        api_calls=api_calls,
        warnings=warnings,
    )
    plan.cost_check = cost_cap_problem(plan)
    return plan


def rendering_info(config: Any) -> Dict[str, Any]:
    """How rows are rendered and tokenized; identical for dry and live runs."""
    fmt = getattr(getattr(getattr(config, "dataset", None), "format", None), "format_type", None)
    effort = getattr(getattr(getattr(config, "dataset", None), "format", None), "reasoning_effort", None)
    return {
        "tokenizer": hf_model_id(config.base_model),
        "format_type": (fmt or "chatml").lower(),
        "chat_template": "required" if (fmt or "").lower() == "tokenizer" else "not used",
        "reasoning_effort": effort,
        "prompt_truncation": getattr(config, "prompt_truncation", None) or "keep_end",
        "max_prompt_length": getattr(config, "max_prompt_length", None),
        "train_on": train_on_setting(config),   # which assistant turns of messages rows train
    }


def train_on_setting(config: Any) -> str:
    """Resolve ``train_on`` for Tinker (``remote.train_on`` if set, else ``dataset.train_on``)."""
    from .tinker_conversations import DEFAULT_TRAIN_ON
    remote = getattr(config, "remote", None)
    remote_fields = getattr(remote, "model_fields_set", None) or set()
    remote_val = getattr(remote, "train_on", None)
    if remote_val and ("train_on" in remote_fields or remote_val != DEFAULT_TRAIN_ON):
        return str(remote_val)
    ds_val = getattr(getattr(config, "dataset", None), "train_on", None)
    return str(ds_val) if ds_val else (str(remote_val) if remote_val else DEFAULT_TRAIN_ON)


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
                   max_length: int, *, prompt_budget: Optional[int] = None,
                   prompt_truncation: Optional[str] = None,
                   bos_token_id: Optional[int] = None) -> Tuple[TokenizedSequence, bool]:
    """Prompt + completion with loss only on the completion; fits ``max_length``.

    Same rules as the local runners (:mod:`src.prompt_budget`): the prompt is
    cut to ``prompt_budget`` (default: the auto budget, ``max_length`` minus
    the completion, which may claim at most half the window) keeping its end
    (``keep_end``, a leading BOS kept) or its start (``keep_start``), then the
    whole sequence is cut to ``max_length``. Returns ``(sequence, truncated)``.
    """
    from src.prompt_budget import _grimoire_mode, _truncate, resolve_prompt_budget

    p, c = list(prompt_ids), list(completion_ids)
    budget = prompt_budget if prompt_budget is not None else resolve_prompt_budget(len(c), max_length, None)
    p = _truncate(p, budget, bos_token_id, _grimoire_mode(prompt_truncation))
    full = (p + c)[:max_length]
    truncated = len(full) < len(prompt_ids) + len(completion_ids)
    n_prompt = min(len(p), len(full))
    weights_full = [0.0] * n_prompt + [1.0] * (len(full) - n_prompt)
    return TokenizedSequence(tokens=full, weights=weights_full[1:]), truncated


def tokenize_rows(rows: Sequence[Dict[str, Any]], tokenizer: Any, mode: str,
                  max_length: int, *, max_prompt_length: Optional[int] = None,
                  prompt_truncation: Optional[str] = None) -> Tuple[List[Any], DatasetStats]:
    """Formatted rows -> SFT sequences, or DPO (chosen, rejected) pairs, plus stats.

    Over-long rows are fitted exactly like the local runners do it
    (``max_prompt_length`` / ``prompt_truncation``, see :mod:`src.prompt_budget`):
    each row's prompt budget comes from the same report, DPO pairs share one
    budget sized for the longer response, and ``drop`` removes rows whose
    prompt doesn't fit. ``stats.prompt_budget`` is that report.
    """
    from src.prompt_budget import build_report, public_report

    mode = mode.lower()
    is_dpo = mode == "dpo"
    bos = getattr(tokenizer, "bos_token_id", None)
    encoded: List[Tuple[List[int], List[List[int]]]] = []
    skipped = 0
    for row in rows:
        prompt_ids = _encode(tokenizer, row.get("prompt", ""))
        responses = [_encode(tokenizer, row.get("chosen", "") or "")]
        if is_dpo:
            responses.append(_encode(tokenizer, row.get("rejected", "") or ""))
        if not all(responses):
            skipped += 1
            continue
        encoded.append((prompt_ids, responses))

    report = build_report([len(p) for p, _ in encoded],
                          [max(len(r) for r in rs) for _, rs in encoded],
                          max_length, max_prompt_length, prompt_truncation or "keep_end")
    dropped = set(report["dropped"])

    examples: List[Any] = []
    train_tokens = truncated_rows = responses_cut = 0
    for i, (prompt_ids, responses) in enumerate(encoded):
        if i in dropped:
            continue
        built = [build_sequence(prompt_ids, r, max_length, prompt_budget=report["budgets"][i],
                                prompt_truncation=prompt_truncation, bos_token_id=bos)
                 for r in responses]
        seqs = [seq for seq, _ in built]
        if not all(any(seq.weights) for seq in seqs):
            skipped += 1            # no response token survived truncation: nothing to train on
            continue
        truncated_rows += int(any(t for _, t in built))
        responses_cut += int(any(len(seq.tokens) < min(len(prompt_ids), report["budgets"][i]) + len(r)
                                 for seq, r in zip(seqs, responses)))
        examples.append(tuple(seqs) if is_dpo else seqs[0])
        train_tokens += sum(len(seq.weights) for seq in seqs)

    ref_tokens = sum(len(c.tokens) + len(r.tokens) for c, r in examples) if is_dpo else 0
    return examples, DatasetStats(
        num_examples=len(examples),
        train_tokens_per_epoch=train_tokens,
        reference_tokens=ref_tokens,
        truncated_rows=truncated_rows,
        skipped_rows=skipped,
        prompts_truncated=report["prompts_truncated"],
        responses_truncated=responses_cut,
        dropped_rows=report["rows_dropped"],
        prompt_budget=public_report(report),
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


# A billing-blocked account gets HTTP 402 on training calls, and the SDK
# retries those forever ("job is paused due to billing status");
# ``APIFuture.result(timeout=...)`` doesn't bound it. So setup calls run on a
# watchdog thread, and a run that can't start fails instead of hanging.
SETUP_TIMEOUT_SECONDS = 300
# Training calls (forward_backward, optim_step, reference scoring, saves) get
# the same treatment: a 402/429 the SDK keeps retrying must not hang the job.
STEP_TIMEOUT_SECONDS = 1800
# After a training call times out, one save_state is attempted under this
# shorter timeout so the steps already taken aren't lost.
RESCUE_SAVE_TIMEOUT_SECONDS = 120

_BILLING_URL = "https://tinker.thinkingmachines.ai/billing/balance"
_NOTHING_TRAINED = "Nothing was trained."


def _within(seconds: float, what: str, fn: Callable[[], Any], *,
            consequence: str = _NOTHING_TRAINED) -> Any:
    """``fn()`` on a daemon thread; :class:`TinkerUnresponsive` if it takes longer than ``seconds``."""
    import threading

    box: Dict[str, Any] = {}

    def run():
        try:
            box["value"] = fn()
        except BaseException as e:  # re-raised on the caller's thread
            box["error"] = e

    worker = threading.Thread(target=run, name=f"tinker-{what}", daemon=True)
    worker.start()
    worker.join(seconds)
    if worker.is_alive():
        # The worker can't be cancelled: it stays blocked (one daemon thread per
        # timed-out call) until the SDK gives up or the process exits.
        raise TinkerUnresponsive(
            f"Tinker didn't answer '{what}' within {seconds:g}s. If the account is blocked for "
            "billing (HTTP 402) or rate-limited (429), its SDK retries indefinitely: check "
            f"{_BILLING_URL}. {consequence}", what=what, seconds=seconds)
    if "error" in box:
        raise box["error"]
    return box.get("value")


def _result(future: Any, seconds: float, what: str, consequence: str) -> Any:
    """``future.result()``, bounded by ``seconds`` (see :func:`_within`)."""
    return _within(seconds, what, future.result, consequence=consequence)


def is_billing_error(error: BaseException) -> bool:
    """Whether ``error`` (or anything in its cause chain) is Tinker's HTTP 402."""
    seen = set()
    current: Optional[BaseException] = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if getattr(current, "status_code", None) == 402 or type(current).__name__ == "BillingError":
            return True
        current = current.__cause__ or current.__context__
    return False


def billing_blocked_message(error: BaseException) -> str:
    return (f"Tinker refused the request with HTTP 402 (billing blocked): the account can't be "
            f"billed, e.g. no payment method or no credit left. Check {_BILLING_URL}, then "
            f"resubmit the job. Tinker said: {error}")


def match_hosted_model(base_model: str, hosted: Sequence[str]) -> Tuple[Optional[str], Optional[str]]:
    """Find ``base_model`` in Tinker's capability list: ``(match, note)``.

    1. An exact match is a match, no note.
    2. Otherwise ids are compared on their HF repo (:func:`hf_model_id`, the
       part before the first ``:``, case-insensitively). Tinker serves variants under suffixed ids
       (``org/Model:peft:65536``), and its listing doesn't necessarily name every
       variant a training client accepts (e.g. ``:free``), so a same-repo
       variant is accepted with a note listing what *is* listed; Tinker checks
       the exact id when the training client is created.
    3. No listed id for the repo: ``(None, None)``, Tinker doesn't host it.
    """
    if base_model in hosted:
        return base_model, None
    repo = hf_model_id(base_model).lower()
    variants = sorted(n for n in hosted if hf_model_id(n).lower() == repo)
    if variants:
        return variants[0], (
            f"Tinker's model list doesn't name '{base_model}' verbatim; it lists "
            f"{', '.join(variants)} for that model. Using '{base_model}' as given; Tinker checks "
            "the exact id when the training client is created.")
    return None, None


def check_model_hosted(service: Any, base_model: str,
                       timeout: float = SETUP_TIMEOUT_SECONDS) -> Optional[str]:
    """Fail fast if Tinker doesn't host ``base_model`` (skipped if the listing is unavailable).

    Matching is :func:`match_hosted_model`. Returns a note for the plan when
    the match was by repo rather than exact, else None.
    """
    try:
        caps = _within(timeout, "get_server_capabilities", service.get_server_capabilities)
        models = getattr(caps, "supported_models", None) or []
        names = {getattr(m, "model_name", None) or getattr(m, "name", None) or str(m) for m in models}
        names.discard(None)
    except TinkerUnresponsive:
        raise   # no answer at all: the training calls won't get one either
    except Exception as e:  # deprecated/changed endpoint: don't block on the check itself
        if is_billing_error(e):
            raise
        logger.warning("Could not list Tinker models (%s); skipping the hosted-model check", e)
        return None
    if not names:
        return None
    match, note = match_hosted_model(base_model, sorted(names))
    if match is None:
        raise ProviderError(
            f"Tinker does not host base model '{base_model}'. Available: {', '.join(sorted(names))}"
        )
    if note:
        logger.warning(note)
    return note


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
    so ``logprobs[1:]`` lines up with ``weights``. A missing (``None``) or
    absent logprob at a position that carries loss weight means the two are
    misaligned, which would silently skew every DPO reward, so it raises.
    """
    shifted = list(logprobs)[1:]
    if len(shifted) < len(weights) and any(weights[len(shifted):]):
        raise ProviderError(
            f"Reference logprobs cover {len(shifted)} target positions but the sequence has "
            f"{len(weights)} weighted targets; refusing to score a misaligned sequence."
        )
    total = 0.0
    for i, (lp, w) in enumerate(zip(shifted, weights)):
        if not w:
            continue
        if lp is None:
            raise ProviderError(
                f"Reference logprob missing at target position {i + 1} (weight {w}); the "
                "reference scores don't line up with the sequence."
            )
        total += lp * w
    return float(total)


def step_cost_usd(price: Dict[str, float], train_tokens: int, reference_tokens: int,
                  is_dpo: bool) -> float:
    """Estimated cost of one step, with the same formula as the plan's upper bound."""
    train = train_tokens * price["train"] / 1e6
    if is_dpo:
        train *= CUSTOM_LOSS_COST_FACTOR
    return train + reference_tokens * price["prefill"] / 1e6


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
                reference_client: Any = None, cost: Optional[Dict[str, float]] = None,
                step_timeout: float = STEP_TIMEOUT_SECONDS) -> None:
    """Run every step. ``cost["spent_usd"]`` accumulates the estimated spend.

    Every future is waited on for at most ``step_timeout`` seconds; past that
    the run fails with :class:`TinkerUnresponsive` instead of hanging.

    Running cost guard: before each step (including its reference scoring),
    the step's estimated cost is added to what has been spent; if that would
    pass ``plan.cost_cap_usd`` the loop raises :class:`TinkerStopped` with a
    reason, so the caller saves state and stops.
    """
    is_dpo = plan.training_mode == "dpo"
    opt = plan.optimizer
    total = plan.total_steps or 1
    ref_cache: Dict[int, Tuple[float, float]] = {}   # pair index -> (chosen, rejected) ref sums
    if cost is None:
        cost = {}
    cost.setdefault("spent_usd", 0.0)
    price = (plan.pricing or {}).get("usd_per_mtok")
    cap = plan.cost_cap_usd

    for step, batch in enumerate(_batches(len(examples), plan.examples_per_step, plan.num_epochs,
                                          int(getattr(config, "seed", 42)),
                                          bool(getattr(config, "shuffle_dataset", True)))):
        job = job_manager.get_job(job_id)
        if job is not None and job.stop_requested:
            raise TinkerStopped()
        if price is not None:
            if is_dpo:
                step_train = sum(len(s.weights) for i in batch for s in examples[i])
                step_ref = sum(len(s.tokens) for i in batch if i not in ref_cache for s in examples[i])
            else:
                step_train, step_ref = sum(len(examples[i].weights) for i in batch), 0
            step_cost = step_cost_usd(price, step_train, step_ref, is_dpo)
            if cap is not None and cost["spent_usd"] + step_cost > cap + _COST_EPSILON:
                raise TinkerStopped(
                    f"Stopped before step {step + 1}/{total}: its estimated cost "
                    f"({format_usd(step_cost)}) would take the run past the {format_usd(cap)} cost cap "
                    f"({format_usd(cost['spent_usd'])} spent so far, estimated)."
                )
            cost["spent_usd"] += step_cost
        lr = learning_rate_at(step, total, opt["learning_rate"], opt["warmup_steps"], opt["lr_schedule"])
        adam = types.AdamParams(learning_rate=lr, beta1=opt["beta1"], beta2=opt["beta2"],
                                eps=opt["eps"], weight_decay=opt["weight_decay"],
                                grad_clip_norm=opt["grad_clip_norm"])
        extra: Dict[str, Any] = {}
        lost = (f"Training stopped at step {step + 1}/{total}; weights from this run were not saved "
                "(the last completed step is in the job's metrics).")

        def wait(future: Any, what: str) -> Any:
            return _result(future, step_timeout, f"{what} (step {step + 1}/{total})", lost)

        if is_dpo:
            missing = [i for i in batch if i not in ref_cache]
            futures = [(i, reference_client.compute_logprobs(types.ModelInput.from_ints(tokens=s.tokens)))
                       for i in missing for s in examples[i]]
            for k in range(0, len(futures), 2):
                i = futures[k][0]
                c, r = examples[i]
                ref_cache[i] = (reference_logprob_sum(wait(futures[k][1], "compute_logprobs"), c.weights),
                                reference_logprob_sum(wait(futures[k + 1][1], "compute_logprobs"),
                                                      r.weights))
            seqs = [s for i in batch for s in examples[i]]
            refs = [v for i in batch for v in ref_cache[i]]
            loss_fn = make_dpo_loss_fn([s.weights for s in seqs], refs, opt["dpo_beta"],
                                       opt.get("label_smoothing", 0.0))
            fb = training_client.forward_backward_custom([_datum(types, s) for s in seqs], loss_fn)
            optim = training_client.optim_step(adam)
            result = wait(fb, "forward_backward_custom")
            metrics = dict(getattr(result, "metrics", None) or {})
            loss = metrics.get("dpo_loss")
            extra = {k: v for k, v in metrics.items() if k != "dpo_loss"}
        else:
            seqs = [examples[i] for i in batch]
            fb = training_client.forward_backward([_datum(types, s) for s in seqs], "cross_entropy")
            optim = training_client.optim_step(adam)
            result = wait(fb, "forward_backward")
            metrics = dict(getattr(result, "metrics", None) or {})
            weight = sum(sum(s.weights) for s in seqs) or 1.0
            loss = metrics["loss:sum"] / weight if "loss:sum" in metrics else None
        wait(optim, "optim_step")

        done = step + 1
        if price is not None:
            extra["est_cost_usd_spent"] = round(cost["spent_usd"], 6)
        job_manager.add_metric(job_id, step=done, loss=loss, learning_rate=lr, extra=extra or None)
        job_manager.update_job(job_id, current_step=done, total_steps=total, loss=loss,
                               learning_rate=lr, progress=0.1 + 0.8 * done / total)
        _ws(event_loop, job_id, "training", 0.1 + 0.8 * done / total,
            f"Tinker step {done}/{total}" + (f" loss={loss:.4f}" if loss is not None else ""))


# --------------------------------------------------------------------------
# Restart reconciliation
# --------------------------------------------------------------------------

# Statuses run_training_tinker moves through while it owns the job.
TINKER_ACTIVE_STATUSES = frozenset({"initializing", "loading_model", "loading_dataset",
                                    "training", "saving", "stopping"})
TINKER_RESTART_ERROR = (
    "Interrupted by a server restart; Tinker state may exist under its tinker:// paths. "
    "The run did not finish."
)


def _is_tinker_job(job: Any) -> bool:
    remote = (getattr(job, "config", None) or {}).get("remote") or {}
    return bool(remote.get("enabled")) and remote.get("provider") == "tinker"


def fail_interrupted_tinker_jobs(job_manager: Any, *, created_before: Optional[float] = None) -> List[str]:
    """Mark Tinker jobs left mid-run by a restart as failed; returns their ids.

    A Tinker run is driven by a thread in the API process (no subprocess, no
    rented instance), so it can't survive a restart and nothing else will
    ever finish the job. ``created_before`` (this process's start time) keeps
    a job submitted after startup from being swept up with the orphans.
    """
    from datetime import datetime

    failed: List[str] = []
    try:
        jobs = job_manager.list_jobs(limit=100000)
    except Exception:
        logger.exception("Could not list jobs for the Tinker restart scan")
        return failed
    for job in jobs:
        if job.status not in TINKER_ACTIVE_STATUSES or not _is_tinker_job(job):
            continue
        if created_before is not None:
            try:
                if datetime.fromisoformat(str(job.created_at)).timestamp() >= created_before:
                    continue
            except ValueError:
                pass        # unparseable timestamp: it predates us as far as we can tell
        try:
            job_manager.update_job(job.job_id, status="failed", error=TINKER_RESTART_ERROR)
            failed.append(job.job_id)
        except Exception:
            logger.exception("Could not mark interrupted Tinker job %s failed", job.job_id)
    if failed:
        logger.warning("Marked %d interrupted Tinker job(s) failed after restart: %s", len(failed), failed)
    return failed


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


def training_run_id(training_client: Any) -> Optional[str]:
    """The Tinker training run behind a client: its ``model_id`` (the ``<run>`` in
    ``tinker://<run>/...``). Every checkpoint this job saves lives under it."""
    value = getattr(training_client, "model_id", None)
    return str(value) if value else None


def run_id_from_path(path: Optional[str]) -> Optional[str]:
    """``tinker://<run>/...`` -> ``<run>`` (None for anything else)."""
    if isinstance(path, str) and path.startswith("tinker://"):
        return path[len("tinker://"):].split("/", 1)[0] or None
    return None


def load_hf_tokenizer(config: Any):
    """The base model's HF tokenizer (Tinker suffix stripped). No Tinker call.

    Dry runs and live runs both render and tokenize with it, so the plan
    describes exactly what a live run sends.
    """
    from transformers import AutoTokenizer
    repo = hf_model_id(config.base_model)
    tokenizer = AutoTokenizer.from_pretrained(repo, token=getattr(config, "hf_token", None))
    try:   # code-backed chat encoders for families whose HF repo ships no jinja template
        from src.model_families import attach_chat_encoder
        tokenizer = attach_chat_encoder(tokenizer, repo)
    except Exception as e:
        logger.debug("No chat encoder attached for %s: %s", repo, e)
    return tokenizer


# --------------------------------------------------------------------------
# Token ids as Tinker makes them
# --------------------------------------------------------------------------
#
# For thinkingmachines/* models Tinker does not tokenize with the HF tokenizer: its SDK's
# get_tokenizer() returns a tml tokenizer, and tinker-cookbook's renderers use the same
# tml-renderers tokenizers. The HF tokenizer renders the same *text*, but its pre-tokenizer
# splits some punctuation runs differently (" ++++ +" is [" ", "++++", " +"] for HF and
# [" ++", "++", " +"] for tml), so training on HF ids would teach the model id sequences it is
# never served with. Text is therefore rendered with the HF chat template and encoded with
# Tinker's tokenizer when one is available locally (no API call).

def _tml_family_tokenizer(repo: str) -> Tuple[Optional[Any], Optional[str]]:
    """Tinker's tokenizer for a thinkingmachines/* repo, from locally installed packages."""
    try:   # what the tinker SDK's own get_tokenizer() uses for these models
        from tml_tokenizers.tinker_tokenizers import get_tinker_tokenizer
        tok = get_tinker_tokenizer(repo)
        raw = getattr(tok, "tml_tokenizer", tok)
        if tok is not None and callable(getattr(raw, "encode_ordinary", None)) \
                and callable(getattr(raw, "encode_special", None)):
            return raw, f"tml_tokenizers ({type(raw).__name__})"
    except Exception as e:
        logger.debug("tml_tokenizers unavailable for %s: %s", repo, e)
    try:   # what tinker-cookbook's get_tokenizer() builds (same family mapping)
        tokenizers = importlib.import_module("tml_renderers.tokenizers")
        name = repo.split("/", 1)[-1]
        cls = ("H200kBaseChatTokenizer" if name in ("Inkling-2-Small", "Inkling-2-Mini")
               else "O200kBaseChatTokenizer" if name.startswith("Inkling") else None)
        if cls is not None:
            return getattr(tokenizers, cls)(), f"tml_renderers ({cls})"
    except Exception as e:
        logger.debug("tml_renderers unavailable for %s: %s", repo, e)
    return None, None


class TinkerIdsTokenizer:
    """An HF tokenizer whose ids come from Tinker's tokenizer.

    Everything but token ids is the HF tokenizer's (chat template, special-token strings,
    ``name_or_path``, ...), so rendering is unchanged. ``encode`` splits text on the HF
    tokenizer's added-token strings: each one becomes Tinker's special-token id
    (``encode_special``, by full string or bare name), everything between them is encoded
    with ``encode_ordinary``. Added-token strings Tinker doesn't know stay plain text.

    Not picklable (Tinker's tokenizer isn't), so keep it out of anything ``datasets`` pickles
    or hashes (``Dataset.map`` with ``num_proc``): render text with the HF tokenizer there and
    encode with this one afterwards.
    """

    def __init__(self, hf: Any, tml: Any, source: str):
        self._hf = hf
        self._tml = tml
        self.tinker_ids_source = source
        strings = set(_special_strings(hf))
        decoder = getattr(hf, "added_tokens_decoder", None)
        if isinstance(decoder, dict):
            strings |= {str(getattr(t, "content", "")) for t in decoder.values() if getattr(t, "content", "")}
        self._ids: Dict[str, int] = {}
        for s in sorted(strings, key=len, reverse=True):
            try:
                self._ids[s] = _encode_special(lambda t: int(self._tml.encode_special(t)), s)
            except Exception:
                pass            # unknown to Tinker: encoded as text
        self._strings = {v: k for k, v in self._ids.items()}
        import re
        self._pattern = re.compile("(" + "|".join(re.escape(t) for t in self._ids) + ")") if self._ids else None

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):     # not delegated: avoids recursion before __init__ finishes
            raise AttributeError(name)
        return getattr(self._hf, name)

    def encode(self, text: str, add_special_tokens: bool = False, **_: Any) -> List[int]:
        ids: List[int] = []
        parts = self._pattern.split(text or "") if self._pattern else [text or ""]
        for i, part in enumerate(parts):
            if not part:
                continue
            ids.extend([self._ids[part]] if i % 2 else list(self._tml.encode_ordinary(part)))
        return ids

    def __call__(self, texts: Any, add_special_tokens: bool = False, **_: Any) -> Dict[str, Any]:
        if isinstance(texts, str):
            return {"input_ids": self.encode(texts)}
        return {"input_ids": [self.encode(t) for t in texts]}

    def decode(self, ids: Sequence[int], **_: Any) -> str:
        out: List[str] = []
        run: List[int] = []
        for t in list(ids):
            if t in self._strings:
                if run:
                    out.append(str(self._tml.decode(run)))
                    run = []
                out.append(self._strings[t])
            else:
                run.append(int(t))
        if run:
            out.append(str(self._tml.decode(run)))
        return "".join(out)

    def convert_tokens_to_ids(self, tokens: Any) -> Any:
        if isinstance(tokens, str):
            return self._ids.get(tokens)
        return [self._ids.get(t) for t in tokens]

    def _id_of(self, attr: str) -> Optional[int]:
        token = getattr(self._hf, attr, None)
        return self._ids.get(str(token)) if token else None

    @property
    def bos_token_id(self) -> Optional[int]:
        return self._id_of("bos_token")

    @property
    def eos_token_id(self) -> Optional[int]:
        return self._id_of("eos_token")


def with_tinker_ids(tokenizer: Any, repo: str) -> Any:
    """``tokenizer`` with Tinker's token ids when Tinker uses its own tokenizer for ``repo``
    and it is installed locally; otherwise ``tokenizer`` unchanged."""
    if not str(repo).lower().startswith("thinkingmachines/") or isinstance(tokenizer, TinkerIdsTokenizer):
        return tokenizer
    tml, source = _tml_family_tokenizer(repo)
    return TinkerIdsTokenizer(tokenizer, tml, source) if tml is not None else tokenizer


def token_ids_source(tokenizer: Any, repo: str) -> Tuple[str, Optional[str]]:
    """``(description, warning)`` for where a run's token ids come from."""
    if isinstance(tokenizer, TinkerIdsTokenizer):
        return f"Tinker's tokenizer, {tokenizer.tinker_ids_source} (text rendered by the HF chat template)", None
    if str(repo).lower().startswith("thinkingmachines/"):
        return ("HF tokenizer", (
            f"Tinker tokenizes '{repo}' with its own tokenizer (tml-renderers / tml-tokenizers), "
            "which isn't installed here, so token ids come from the HF tokenizer. It splits some "
            "punctuation runs differently (e.g. ' ++++ +'); a live run's tokenizer check would "
            "fail on such rows. Install tinker-cookbook (it brings tml-renderers)."))
    return "HF tokenizer", None


class LoadedRows(list):
    """Rows from :func:`load_formatted_rows`, plus ``notes`` for the plan."""
    notes: List[str]

    def __init__(self, rows=(), notes: Optional[List[str]] = None):
        super().__init__(rows)
        self.notes = list(notes or [])


def _pipeline(config: Any, uploaded_datasets: Optional[dict], tokenizer: Any, convert_messages: bool):
    from dataset_handlers import DatasetPipeline, formatter_options, get_formatter

    ds = config.dataset
    fmt = ds.format.format_type
    loader, additional = _dataset_loaders(config, uploaded_datasets, convert_messages)
    formatter = get_formatter(format_type=fmt, custom_templates=ds.format.custom_templates,
                              tokenizer=tokenizer if fmt == "tokenizer" else None,
                              **formatter_options(ds.format), strict=True)
    return DatasetPipeline(
        loader=loader,
        formatter=formatter,
        column_mapping=ds.column_mapping,
        test_size=0.0,                  # no evals on Tinker: train on everything
        max_samples=ds.max_samples,
        seed=config.seed,
        shuffle=config.shuffle_dataset,
        training_mode=config.training_mode,
        convert_messages_format=convert_messages,
        additional_loaders=additional or None,
        deduplicate=ds.deduplicate,
        dedupe_strategy=ds.dedupe_strategy,
        system_prompt=ds.system_prompt,
        system_prompt_mode=ds.system_prompt_mode,
        tokenizer=tokenizer,
    )


def load_formatted_rows(config: Any, uploaded_datasets: Optional[dict], tokenizer: Any) -> List[Dict[str, Any]]:
    """Load + format the training split locally with Merlina's dataset pipeline.

    ``format_type="tokenizer"`` renders with the model's chat template in
    strict mode: a missing template, or one that fails on a row, is an error
    rather than a silent fallback to plain concatenated text.

    With ``format_type="tokenizer"`` the dataset is loaded once without converting
    ``messages`` rows; conversation rows (see :func:`conversation_rows`) are returned as
    they are, anything else is formatted from that same load.
    """
    ds = config.dataset
    if (ds.format.format_type or "").lower() != "tokenizer" or not ds.convert_messages_format:
        train_dataset, _ = _pipeline(config, uploaded_datasets, tokenizer, ds.convert_messages_format).prepare()
        return LoadedRows(dict(row) for row in train_dataset)

    pipeline = _pipeline(config, uploaded_datasets, tokenizer, False)
    try:
        raw = pipeline._load_combined()     # loaded and column-mapped, messages not converted
    except Exception as e:
        # e.g. sources with different schemas. The regular path converts messages rows
        # source by source, i.e. flattens them; say so rather than doing it quietly.
        note = (f"Couldn't load the dataset as one table to look for conversation (messages) rows "
                f"({e}); it was loaded the regular way, which flattens messages rows into one "
                "prompt and one completion.")
        logger.warning("Tinker: %s", note)
        train_dataset, _ = _pipeline(config, uploaded_datasets, tokenizer, True).prepare()
        return LoadedRows((dict(row) for row in train_dataset), notes=[note])
    conversations = conversation_rows(raw, config)
    if conversations is not None:
        return LoadedRows(conversations)
    # Not messages rows, so conversion would have been a no-op: format this same load.
    return LoadedRows(dict(row) for row in pipeline._finalize(raw))


def _dataset_loaders(config: Any, uploaded_datasets: Optional[dict], convert_messages: bool):
    from dataset_handlers.factory import create_loader_from_config

    ds = config.dataset
    loader = create_loader_from_config(source_config=ds.source, uploaded_datasets=uploaded_datasets,
                                       hf_token=config.hf_token)
    additional = []
    for extra in getattr(ds, "additional_sources", None) or []:
        extra_loader = create_loader_from_config(source_config=extra, uploaded_datasets=uploaded_datasets,
                                                 hf_token=config.hf_token)
        additional.append((extra_loader, getattr(extra, "column_mapping", None), convert_messages))
    return loader, additional


def _with_system_prompt(messages: List[Dict[str, Any]], text: str, mode: str) -> List[Dict[str, Any]]:
    """``dataset.system_prompt`` applied to a message list (``fill_empty`` / ``replace_all``)."""
    msgs = [dict(m) for m in messages]
    if msgs and msgs[0].get("role") == "system":
        if mode == "replace_all" or not str(msgs[0].get("content") or "").strip():
            msgs[0]["content"] = text
    else:
        msgs.insert(0, {"role": "system", "content": text})
    return msgs


def conversation_rows(raw: Any, config: Any) -> Optional[List[Dict[str, Any]]]:
    """Message-list rows for the Tinker conversation path, or None for flat datasets.

    ``raw`` is the loaded, column-mapped dataset (messages not converted). SFT: rows with a
    ``messages`` column (OpenAI roles, ``tool_calls``, tool results, ``reasoning_content``)
    and an optional ``tools`` column. DPO: ``prompt`` as a message list plus ``chosen`` /
    ``rejected``. ``max_samples`` and ``system_prompt`` apply as on the flat path;
    ``deduplicate`` does not (the plan notes it). The shape is read from the column names
    and the first row. Rows are returned unrendered; :func:`prepare_dataset` renders them.
    """
    from dataset_handlers.messages_converter import has_messages_format
    from .tinker_conversations import _is_message_list

    ds = config.dataset
    if not len(raw):
        return None
    mode = config.training_mode.lower()
    columns = set(raw.column_names)
    if mode == "dpo":
        if "prompt" not in columns or not _is_message_list(raw[0]["prompt"]):
            if has_messages_format(raw):
                raise ProviderError(
                    "DPO on Tinker can't use `messages` rows: they have no rejected response. "
                    "Give DPO rows as `prompt` (a message list) plus `chosen` and `rejected` (each "
                    "a string, an assistant message, or a message list).")
            return None
        keep = ("prompt", "chosen", "rejected", "tools")
        key = "prompt"
    else:
        if not has_messages_format(raw):
            return None
        keep = ("messages", "tools")
        key = "messages"
    if ds.max_samples and len(raw) > ds.max_samples:
        raw = raw.select(range(ds.max_samples))
    rows = [{k: row[k] for k in keep if k in columns} for row in raw]
    if ds.system_prompt:
        for row in rows:
            row[key] = _with_system_prompt(row[key], ds.system_prompt, ds.system_prompt_mode)
    logger.info("Tinker: %d conversation rows (%s); rendering each whole with the chat template",
                len(rows), key)
    return rows


@dataclass
class PreparedDataset:
    """Rendered + tokenized training data: what a live run sends, and what a dry run measures."""
    tokenizer: Any
    rows: List[Dict[str, Any]]
    examples: List[Any]
    stats: DatasetStats
    notes: List[str] = field(default_factory=list)
    samples: Optional[List[str]] = None   # rendered texts for the parity check (conversation rows)
    token_ids: str = "HF tokenizer"       # where the ids come from (plan rendering.token_ids)

    def parity_samples(self) -> List[str]:
        """Every rendered sequence: the tokenizer check before step 1 covers all rows."""
        return self.samples if self.samples is not None else _parity_samples(self.rows, limit=len(self.rows))

    def check_rows(self, tolerance: Optional[float]) -> None:
        """Raise ``PromptTruncationError`` when too many rows lose tokens (flat) or turns."""
        if self.stats.conversations is not None:
            from .tinker_conversations import check_report
            check_report(self.stats.conversations, tolerance)
        else:
            from src.prompt_budget import check_truncation
            check_truncation(self.stats.prompt_budget, tolerance)


def conversation_renderer(config: Any, tokenizer: Any):
    """The renderer for messages rows: the model's chat template with the job's options."""
    from .tinker_conversations import ConversationRenderer

    fmt_cfg = config.dataset.format
    if (fmt_cfg.format_type or "").lower() != "tokenizer":
        raise ProviderError(
            "Conversation (messages) rows on Tinker are rendered with the model's own chat "
            f"template: set dataset.format.format_type='tokenizer' (got '{fmt_cfg.format_type}').")
    if not getattr(tokenizer, "merlina_chat_encoder", None) and not getattr(tokenizer, "chat_template", None):
        raise ProviderError(
            f"Tokenizer '{getattr(tokenizer, 'name_or_path', 'unknown')}' has no chat_template, so "
            "conversation rows can't be rendered with role and end-of-turn tokens.")
    effort = getattr(fmt_cfg, "reasoning_effort", None)
    thinking = getattr(fmt_cfg, "enable_thinking", None)
    return ConversationRenderer(
        tokenizer=tokenizer,
        template_kwargs={"reasoning_effort": effort} if effort is not None else {},
        enable_thinking=True if thinking is None else bool(thinking),
        auto_detect_thinking=bool(getattr(fmt_cfg, "auto_detect_thinking", True)),
    )


def tokenize_conversation_rows(rows: Sequence[Dict[str, Any]], tokenizer: Any, config: Any):
    """Messages rows -> ``(examples, DatasetStats, samples)`` (see :mod:`.tinker_conversations`)."""
    from .tinker_conversations import tokenize_conversations

    mode = config.training_mode.lower()
    examples, report, samples = tokenize_conversations(
        rows, conversation_renderer(config, tokenizer), mode, int(config.max_length),
        train_on=train_on_setting(config),
        prompt_truncation=getattr(config, "prompt_truncation", None))
    seqs = [s for ex in examples for s in (ex if mode == "dpo" else (ex,))]
    return examples, DatasetStats(
        num_examples=len(examples),
        train_tokens_per_epoch=sum(len(s.weights) for s in seqs),
        reference_tokens=sum(len(s.tokens) for s in seqs) if mode == "dpo" else 0,
        truncated_rows=report["rows_cut_to_fit"],
        dropped_rows=report["rows_dropped_too_long"],
        conversations=report,
    ), samples


def _template_text(tokenizer: Any) -> str:
    template = getattr(tokenizer, "chat_template", None)
    if isinstance(template, dict):
        return " ".join(str(v) for v in template.values())
    return str(template or "")


def prepare_dataset(config: Any, uploaded_datasets: Optional[dict], *,
                    tokenizer_loader: Callable[[Any], Any],
                    rows_loader: Callable[[Any, Optional[dict], Any], List[Dict[str, Any]]]) -> PreparedDataset:
    """Render the training split with the base model's HF chat template and tokenize it with
    the ids Tinker uses (:func:`with_tinker_ids`; the HF tokenizer's own ids when Tinker's
    tokenizer isn't installed, with a plan note).

    The one code path for dry runs and live runs. Raises if the tokenizer
    can't be loaded (live runs need it; dry runs report it).
    """
    repo = hf_model_id(config.base_model)
    try:
        tokenizer = tokenizer_loader(config)
    except Exception as e:
        raise ProviderError(
            f"Couldn't load the HuggingFace tokenizer for '{repo}' ({e}). Tinker runs render and "
            "tokenize the dataset on this machine with the base model's own tokenizer, so it "
            "must be loadable (set hf_token for gated repos)."
        ) from e
    notes: List[str] = []
    hf_tokenizer = tokenizer
    tokenizer = with_tinker_ids(tokenizer, repo)
    ids_from, ids_warning = token_ids_source(tokenizer, repo)
    if ids_warning:
        notes.append(ids_warning)
    fmt = (config.dataset.format.format_type or "").lower()
    effort = getattr(config.dataset.format, "reasoning_effort", None)
    if fmt == "tokenizer" and effort is None and "reasoning_effort" in _template_text(tokenizer):
        notes.append(
            f"The chat template of '{repo}' takes a reasoning_effort and none is set "
            "(dataset.format.reasoning_effort), so rows are rendered at the template's default effort.")
    # Rows are rendered (text only) with the HF tokenizer: the loader formats inside
    # datasets.map(num_proc>1), which pickles the formatter and its tokenizer, and Tinker's
    # tokenizer can't be pickled. The text is the same either way (TinkerIdsTokenizer renders
    # with the HF template); ids come from ``tokenizer`` below, outside any map.
    rows = rows_loader(config, uploaded_datasets, hf_tokenizer)
    notes.extend(getattr(rows, "notes", None) or [])
    from .tinker_conversations import is_conversation_row
    if rows and is_conversation_row(rows[0]):
        examples, stats, samples = tokenize_conversation_rows(rows, tokenizer, config)
        if getattr(config.dataset, "deduplicate", False):
            notes.append("dataset.deduplicate is not applied to conversation (messages) rows.")
        prepared = PreparedDataset(tokenizer=tokenizer, rows=rows, examples=examples, stats=stats,
                                   notes=notes, samples=samples, token_ids=ids_from)
    else:
        examples, stats = tokenize_rows(rows, tokenizer, config.training_mode, config.max_length,
                                        max_prompt_length=getattr(config, "max_prompt_length", None),
                                        prompt_truncation=getattr(config, "prompt_truncation", None))
        prepared = PreparedDataset(tokenizer=tokenizer, rows=rows, examples=examples, stats=stats,
                                   notes=notes, token_ids=ids_from)
    if tokenizer is not hf_tokenizer:
        texts = prepared.parity_samples()
        differ = sum(1 for t in texts if _encode(hf_tokenizer, t) != _encode(tokenizer, t))
        if differ:
            notes.append(f"{differ} of {len(texts)} rendered sequences tokenize differently with the HF "
                         "tokenizer (it splits some punctuation runs differently); training uses Tinker's "
                         "ids, as its own pipeline does.")
    return prepared


MAX_PREVIEW_ROWS = 50


def preview_rendering(config: Any, num_rows: int, uploaded_datasets: Optional[dict] = None, *,
                      tokenizer_loader: Callable[[Any], Any] = load_hf_tokenizer,
                      rows_loader: Callable[[Any, Optional[dict], Any], List[Dict[str, Any]]] = load_formatted_rows,
                      ) -> Dict[str, Any]:
    """Render the first ``num_rows`` rows exactly as a run would, with trained spans marked.

    Same tokenizer, rendering and truncation as :func:`prepare_dataset`, applied one row at a
    time. Each sequence comes back as ``segments``: the decoded token runs with
    ``trained: true/false``, so what carries loss is visible before anything is submitted.
    Never calls Tinker. Raises :class:`ProviderError` if the tokenizer or data can't be loaded.
    """
    from .tinker_conversations import (ConversationError, fit_conversation, is_conversation_row,
                                       render_row, segments)

    n = max(0, min(int(num_rows), MAX_PREVIEW_ROWS))
    if n == 0:
        raise ProviderError("preview_rows must be at least 1.")
    cfg = config.model_copy(deep=True)
    cfg.dataset.max_samples = min(n, cfg.dataset.max_samples or n)
    repo = hf_model_id(cfg.base_model)
    try:
        hf_tokenizer = tokenizer_loader(cfg)
        tokenizer = with_tinker_ids(hf_tokenizer, repo)
    except Exception as e:
        raise ProviderError(f"Couldn't load the HuggingFace tokenizer for '{repo}' ({e}).") from e
    try:   # rendered with the HF tokenizer, encoded with Tinker's ids (see prepare_dataset)
        rows = list(rows_loader(cfg, uploaded_datasets, hf_tokenizer))[:n]
    except Exception as e:
        raise ProviderError(f"Couldn't load or render the dataset: {e}") from e
    mode = cfg.training_mode.lower()
    max_length = int(cfg.max_length)
    truncation = getattr(cfg, "prompt_truncation", None)

    def sequence(label: Optional[str], tokens: Sequence[int], weights: Sequence[float],
                 status: str) -> Dict[str, Any]:
        return {"label": label, "status": status, "tokens": len(tokens),
                "trained_tokens": int(sum(1 for w in weights if w)),
                "segments": segments(tokenizer, tokens, weights)}

    out: List[Dict[str, Any]] = []
    conversation = bool(rows) and is_conversation_row(rows[0])
    renderer = conversation_renderer(cfg, tokenizer) if conversation else None
    for i, row in enumerate(rows):
        entry: Dict[str, Any] = {"row": i, "sequences": [], "error": None}
        if conversation:
            try:
                rendered = render_row(renderer, row, mode, train_on_setting(cfg))
            except ConversationError as e:
                entry["error"] = str(e)
                out.append(entry)
                continue
            for label, conv in rendered:
                fitted, status = fit_conversation(conv, max_length, "drop" if mode == "dpo" else truncation)
                if fitted is None:        # shown whole, nothing trained
                    entry["sequences"].append(sequence(label, conv.tokens, [0.0] * (len(conv.tokens) - 1),
                                                       status))
                else:
                    entry["sequences"].append(sequence(label, fitted.tokens, fitted.token_weights()[1:],
                                                       status))
        else:
            examples, stats = tokenize_rows([row], tokenizer, mode, max_length,
                                            max_prompt_length=getattr(cfg, "max_prompt_length", None),
                                            prompt_truncation=truncation)
            if not examples:
                entry["error"] = ("dropped: the prompt doesn't fit" if stats.dropped_rows
                                  else "skipped: empty response, or none left after truncation")
            else:
                status = "cut" if stats.truncated_rows else "ok"
                seqs = examples[0] if mode == "dpo" else (examples[0],)
                for label, seq in zip(("chosen", "rejected"), seqs):
                    entry["sequences"].append(sequence(label, seq.tokens, seq.weights, status))
        out.append(entry)
    return {"tokenizer": repo, "token_ids": token_ids_source(tokenizer, repo)[0], "row_kind": "conversation" if conversation else "prompt_completion",
            "train_on": train_on_setting(cfg) if conversation else None,
            "max_length": max_length, "rows": out}


# A fixed probe with digits, whitespace runs, code and non-Latin text: the
# places where two "compatible" tokenizers most often disagree.
TOKENIZER_PROBE = ("Merlina tokenizer probe: 12345 + 6789 = 19134.\n\tdef f(x):\n\t\treturn x ** 2  "
                   "# Ünïcødé, 漢字, emoji 🙂 and  double  spaces.")


@dataclass
class ParityResult:
    """What :func:`check_tokenizer_parity` compared (it raises on any mismatch)."""
    plain_segments: int
    special_tokens: int
    special_check: str          # "matched" or "skipped: <why>"

    def summary(self) -> str:
        return (f"plain text matched ({self.plain_segments} segments); "
                f"special tokens {self.special_check}")


def _special_strings(tokenizer: Any) -> List[str]:
    """The special-token strings a (HF) tokenizer knows, longest first."""
    found: set = set()
    decoder = getattr(tokenizer, "added_tokens_decoder", None)
    if isinstance(decoder, dict):
        for tok in decoder.values():
            content = getattr(tok, "content", None)
            if content and getattr(tok, "special", True):
                found.add(str(content))
    for tok in getattr(tokenizer, "all_special_tokens", None) or []:
        if tok:
            found.add(str(tok))
    return sorted(found, key=len, reverse=True)


def split_special(text: str, specials: Sequence[str]) -> Tuple[List[str], List[str]]:
    """Split ``text`` on special-token strings: ``(plain_segments, specials_found)``."""
    import re
    if not specials:
        return ([text] if text else []), []
    pattern = re.compile("(" + "|".join(re.escape(t) for t in specials) + ")")
    plain: List[str] = []
    found: List[str] = []
    for i, part in enumerate(pattern.split(text)):
        if not part:
            continue
        (found if i % 2 else plain).append(part)
    return plain, found


def _local_special_id(tokenizer: Any, token: str) -> Optional[int]:
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(convert):
        try:
            value = convert(token)
            if isinstance(value, int):
                return value
        except Exception:
            pass
    ids = _encode(tokenizer, token)
    return ids[0] if len(ids) == 1 else None


def _encode_special(fn: Callable[[str], int], token: str) -> int:
    """``encode_special`` by the full string, else by bare name.

    tml tokenizers name control tokens without their delimiters
    (``"message_user"`` for ``<|message_user|>``).
    """
    try:
        return int(fn(token))
    except Exception:
        if token.startswith("<|") and token.endswith("|>") and len(token) > 4:
            return int(fn(token[2:-2]))
        raise


def _remote_special_lookup(tokenizer: Any) -> Tuple[Optional[Callable[[str], int]], str]:
    """How Tinker's tokenizer maps a special-token string to its id, if it can.

    Tinker's tml tokenizers (thinkingmachines/* models) encode text with
    ``encode_ordinary``, so special-token strings are *not* recognized in
    ``encode()``; they expose ``encode_special`` instead (on the tokenizer or
    on its ``tml_tokenizer``). HF tokenizers have ``convert_tokens_to_ids``.
    """
    for owner, label in ((tokenizer, "encode_special"),
                         (getattr(tokenizer, "tml_tokenizer", None), "tml_tokenizer.encode_special")):
        fn = getattr(owner, "encode_special", None) if owner is not None else None
        if callable(fn):
            return (lambda t, fn=fn: _encode_special(fn, t)), label
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(convert):
        return (lambda t: int(convert(t))), "convert_tokens_to_ids"
    return None, "no special-token lookup on Tinker's tokenizer"


def _mismatch(what: str, a: List[int], b: List[int]) -> TinkerTokenizerMismatch:
    i = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return TinkerTokenizerMismatch(
        f"The local HuggingFace tokenizer and Tinker's tokenizer disagree on {what}: "
        f"{len(a)} vs {len(b)} tokens, first difference at token {i} "
        f"(local {a[i:i + 5]} vs Tinker {b[i:i + 5]}). Training on these ids would not "
        "match what the model sees; nothing was trained.")


def check_tokenizer_parity(local: Any, remote: Any, samples: Sequence[str] = ()) -> ParityResult:
    """Raise :class:`TinkerTokenizerMismatch` unless both tokenizers agree.

    Two separate checks, because Tinker's tokenizers for some models encode
    special-token *strings* as plain text (``encode_ordinary``) while the HF
    tokenizer maps them to single ids, so whole rendered strings can't be
    compared directly:

    1. **Plain text.** ``samples`` (rendered training text) are split on the
       local tokenizer's special-token strings; every plain segment, and the
       fixed :data:`TOKENIZER_PROBE`, must encode to the same ids on both.
    2. **Special tokens.** Each special token found in the samples must map
       to the same id: local ``convert_tokens_to_ids`` vs Tinker's
       ``encode_special`` / ``tml_tokenizer.encode_special`` /
       ``convert_tokens_to_ids``. If Tinker's tokenizer has none of those,
       this part is skipped (reported in ``special_check``).
    """
    specials = _special_strings(local)
    segments: List[Tuple[str, str]] = [("the fixed probe string", TOKENIZER_PROBE)]
    seen_specials: List[str] = []
    for n, text in enumerate([t for t in samples if t], start=1):
        plain, found = split_special(text, specials)
        segments += [(f"plain text of rendered training sample {n}", seg) for seg in plain]
        for token in found:
            if token not in seen_specials:
                seen_specials.append(token)

    for what, text in segments:
        a, b = _encode(local, text), _encode(remote, text)
        if a != b:
            raise _mismatch(what, a, b)

    if not seen_specials:
        return ParityResult(len(segments), 0, "skipped: no special tokens in the samples")
    lookup, how = _remote_special_lookup(remote)
    if lookup is None:
        return ParityResult(len(segments), 0, f"skipped: {how}")
    for token in seen_specials:
        mine = _local_special_id(local, token)
        try:
            theirs = lookup(token)
        except Exception as e:
            raise TinkerTokenizerMismatch(
                f"Tinker's tokenizer doesn't know the special token {token!r} the chat template "
                f"renders ({how}: {e}); nothing was trained.") from e
        if mine != theirs:
            raise TinkerTokenizerMismatch(
                f"The local HuggingFace tokenizer and Tinker's tokenizer give the special token "
                f"{token!r} different ids (local {mine} vs Tinker {theirs}, via {how}); nothing "
                "was trained.")
    return ParityResult(len(segments), len(seen_specials), f"matched ({len(seen_specials)} via {how})")


def _parity_samples(rows: Sequence[Dict[str, Any]], limit: int = 2) -> List[str]:
    out: List[str] = []
    for row in rows[:limit]:
        prompt = row.get("prompt") or ""
        out += [prompt + (row.get(k) or "") for k in ("chosen", "rejected") if row.get(k)]
    return out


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

    Both modes first render and tokenize the dataset locally with the base
    model's HF tokenizer (:func:`prepare_dataset`); a live run trains on
    exactly those tokens.

    Live runs disabled -> record ``metrics.tinker_plan``, status ``stopped``.
    Live runs enabled  -> fail (nothing sent) if the data can't be prepared,
    too many prompts would be truncated, or the cost cap is missing/exceeded
    (see module docstring); then check Tinker hosts the model, create the
    client, cross-check tokenizers, train, and record ``metrics.tinker``
    (tinker:// paths, estimated spend), status ``completed`` (or ``stopped``
    with state saved on a stop request or at the cost cap).
    """
    if settings is None:
        from config import settings as app_settings
        settings = app_settings
    if provider is None:
        provider = TinkerProvider(getattr(settings, "tinker_api_key", None), settings=settings)

    plan: Optional[TinkerPlan] = None
    # metrics.tinker: run_id as soon as the training client exists, then the tinker:// paths.
    tinker_result: Dict[str, Any] = {}
    from src.provenance import collect_provenance
    run_provenance = collect_provenance(extra={"runner": "tinker"})

    def metrics() -> Dict[str, Any]:
        out: Dict[str, Any] = {"tinker_plan": plan.to_dict(), "provenance": run_provenance}
        if tinker_result:
            out["tinker"] = dict(tinker_result)
        return out

    try:
        _set_status(job_manager, event_loop, job_id, "initializing", 0.0, "Planning Tinker run")
        plan = provider.plan(config)       # rejects unsupported modes before any work
        live = provider.live_enabled

        if live and plan.cost_cap_usd is None:
            # Fail closed before loading or tokenizing anything.
            raise TinkerCostCapExceeded(plan.cost_check)

        # Render + tokenize locally. No Tinker call: this is the whole dry run,
        # and exactly the tokens a live run trains on.
        _set_status(job_manager, event_loop, job_id, "loading_dataset", 0.01,
                    "Rendering and tokenizing the dataset")
        prepared: Optional[PreparedDataset] = None
        truncation_problem: Optional[str] = None
        try:
            prepared = prepare_dataset(config, uploaded_datasets, tokenizer_loader=tokenizer_loader,
                                       rows_loader=rows_loader)
            plan = provider.plan(config, dataset_stats=prepared.stats)
            plan.rendering["token_ids"] = prepared.token_ids
            plan.warnings.extend(prepared.notes)
            from src.prompt_budget import PromptTruncationError
            try:
                prepared.check_rows(getattr(config, "prompt_truncation_tolerance", None))
            except PromptTruncationError as e:
                truncation_problem = str(e)
        except Exception as e:
            if live:
                raise ProviderError(f"Preparing the dataset failed: {e} Nothing was sent to Tinker.") from e
            logger.warning("Tinker dry run for %s could not render/tokenize the dataset: %s", job_id, e)
            plan.warnings.append(f"Exact token counts unavailable ({e}); figures are estimates. A live "
                                 "run would fail here, before anything is sent to Tinker.")

        if not live:
            if truncation_problem:
                plan.warnings.append(f"A live run would be refused: {truncation_problem}")
            job_manager.update_job(job_id, metrics=metrics())
            _set_status(job_manager, event_loop, job_id, "stopped", 0.0,
                        "Tinker dry run complete (live runs disabled)",
                        error="Dry run only: Tinker live runs are disabled, so no API calls were "
                              "made. The plan is in this job's metrics (tinker_plan). Set "
                              "TINKER_LIVE_ENABLED=true to run for real.")
            return

        job_manager.update_job(job_id, metrics=metrics(),
                               total_steps=plan.total_steps)
        if truncation_problem:
            raise ProviderError(truncation_problem + " Nothing was sent to Tinker.")
        if not prepared.examples:
            raise ProviderError("No usable training rows after tokenization. Nothing was sent to Tinker.")
        if plan.cost_check:
            raise TinkerCostCapExceeded(plan.cost_check)

        # ---- first point where anything reaches Tinker ----
        types = _import_tinker().types
        service = provider.service_client()
        timeout = float(getattr(settings, "tinker_setup_timeout_seconds", None) or SETUP_TIMEOUT_SECONDS)
        step_timeout = float(getattr(settings, "tinker_step_timeout_seconds", None) or STEP_TIMEOUT_SECONDS)
        hosted_note = check_model_hosted(service, config.base_model, timeout)
        if hosted_note:
            plan.warnings.append(hosted_note)
        _set_status(job_manager, event_loop, job_id, "loading_model", 0.02, "Creating Tinker LoRA client")
        training_client = _within(timeout, "create_lora_training_client", lambda: service.create_lora_training_client(
            base_model=config.base_model, rank=plan.lora["rank"], seed=int(config.seed),
            train_mlp=plan.lora["train_mlp"], train_attn=plan.lora["train_attn"],
            train_unembed=plan.lora["train_unembed"],
        ).result())
        # Recorded first, so even a run that fails from here on can be cleaned up by its id.
        tinker_result["run_id"] = training_run_id(training_client)
        job_manager.update_job(job_id, metrics=metrics())

        # The ids were made by the HF tokenizer; make sure Tinker's agrees.
        try:
            tinker_tokenizer = _within(timeout, "get_tokenizer", training_client.get_tokenizer)
        except Exception as e:
            plan.rendering["tokenizer_parity"] = f"not checked: Tinker's tokenizer unavailable ({e})"
            plan.warnings.append(
                f"Couldn't load Tinker's tokenizer to cross-check token ids ({e}); training on ids "
                f"from the HuggingFace tokenizer for '{hf_model_id(config.base_model)}'.")
            logger.warning("Tinker job %s: tokenizer parity not checked: %s", job_id, e)
        else:
            parity = check_tokenizer_parity(prepared.tokenizer, tinker_tokenizer,
                                            prepared.parity_samples())
            plan.rendering["tokenizer_parity"] = parity.summary()
            if parity.special_check.startswith("skipped"):
                plan.warnings.append(
                    f"Tokenizer cross-check: plain text matched, but special-token ids were not "
                    f"compared ({parity.special_check}).")
        job_manager.update_job(job_id, metrics=metrics())
        examples = prepared.examples

        def save_wait(future: Any, what: str) -> Any:
            return _result(future, step_timeout, what,
                           "The run did not finish; weights from this run may not have been saved.")

        reference_client = None
        if plan.training_mode == "dpo":
            reference_client = save_wait(training_client.save_weights_and_get_sampling_client(
                name=f"{config.output_name}-reference"), "save_weights_and_get_sampling_client")

        save_kwargs: Dict[str, Any] = {"name": config.output_name}
        if plan.checkpoint_ttl_seconds is not None:
            save_kwargs["ttl_seconds"] = int(plan.checkpoint_ttl_seconds)

        _set_status(job_manager, event_loop, job_id, "training", 0.1, "Training on Tinker")
        stopped = False
        stop_reason: Optional[str] = None
        cost: Dict[str, float] = {"spent_usd": 0.0}
        rescued_state: Any = None
        try:
            _train_loop(types=types, training_client=training_client, examples=examples, plan=plan,
                        config=config, job_id=job_id, job_manager=job_manager,
                        event_loop=event_loop, reference_client=reference_client, cost=cost,
                        step_timeout=step_timeout)
        except TinkerStopped as stop:
            stopped, stop_reason = True, stop.reason
        except TinkerUnresponsive as hung:
            # Like a user stop: keep the steps already taken if Tinker still answers a save.
            _set_status(job_manager, event_loop, job_id, "saving", None,
                        "Tinker stopped answering; trying to save state")
            try:
                rescued_state = _result(training_client.save_state(**save_kwargs),
                                        RESCUE_SAVE_TIMEOUT_SECONDS, "save_state (after the hang)",
                                        "The training state was not saved.")
            except Exception as save_error:
                logger.warning("Tinker job %s: rescue save failed: %s", job_id, save_error)
                raise hung
            stopped = True
            stop_reason = (f"Tinker didn't answer '{hung.what}' within {hung.seconds:g}s (billing "
                           f"blocked or rate-limited? check {_BILLING_URL}). The run was stopped "
                           "there.")

        _set_status(job_manager, event_loop, job_id, "saving", 0.92, "Saving weights on Tinker")
        state = rescued_state if rescued_state is not None else \
            save_wait(training_client.save_state(**save_kwargs), "save_state")
        tinker_result["state_path"] = getattr(state, "path", None)
        tinker_result["est_cost_usd_spent"] = round(cost["spent_usd"], 6)
        if plan.checkpoint_ttl_seconds is not None:
            tinker_result["checkpoint_ttl_seconds"] = int(plan.checkpoint_ttl_seconds)
        if not stopped:
            sampler = save_wait(training_client.save_weights_for_sampler(**save_kwargs),
                                "save_weights_for_sampler")
            tinker_result["sampler_weights_path"] = getattr(sampler, "path", None)
        if not tinker_result.get("run_id"):
            tinker_result["run_id"] = run_id_from_path(tinker_result.get("state_path"))
        job_manager.update_job(job_id, metrics=metrics())
        if stop_reason:
            _set_status(job_manager, event_loop, job_id, "stopped", None,
                        "Stopped early; Tinker state saved for resume",
                        error=stop_reason + " Tinker state was saved for resume.")
        elif stopped:
            _set_status(job_manager, event_loop, job_id, "stopped", None,
                        "Stopped; Tinker state saved for resume")
        else:
            _set_status(job_manager, event_loop, job_id, "completed", 1.0, "Tinker training complete")
    except Exception as e:
        message = billing_blocked_message(e) if is_billing_error(e) else str(e)
        logger.error("Tinker job %s failed: %s", job_id, message,
                     exc_info=not isinstance(e, ProviderError) and not is_billing_error(e))
        try:
            if plan is not None:
                # Keep the plan the run got to so the user can see the numbers (and the
                # run id, if a training client was created, so its checkpoints can be found).
                job_manager.update_job(job_id, metrics=metrics())
            _set_status(job_manager, event_loop, job_id, "failed", None, f"Tinker run failed: {message}",
                        error=message)
        except Exception:
            logger.exception("Could not record failure for Tinker job %s", job_id)
