# merlina.py
"""
Merlina - Magical Model Training Backend
ORPO training for LLMs with a delightful interface
"""

import os
import gc
import asyncio
import torch
import logging
import json
import re
import threading
from datetime import datetime
from typing import Literal, Optional, Dict, Any, List, Union
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel, Field, field_validator, model_validator

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import PeftModel

# Import our custom dataset handling module
from dataset_handlers import (
    DatasetPipeline,
    get_formatter,
    create_loader_from_config,
    LoaderCreationError
)

# Import new modules for persistence, WebSockets, and validation
from src.job_manager import JobManager
from src.websocket_manager import websocket_manager
from src.preflight_checks import validate_config
from src.config_manager import ConfigManager, strip_secrets
from src.job_queue import JobQueue, JobPriority
from src.gpu_utils import get_gpu_manager
from src.presets import get_preset, get_all_presets
from src.local_models import list_local_models
from src.disk_manager import (
    analyze_artifacts,
    analyze_disk,
    analyze_hf_cache,
    clear_wandb_runs,
    delete_gguf_files,
    delete_hf_repos,
    delete_models,
    run_cleanup,
)

# Import configuration
from config import settings, resolve_hf_token, resolve_wandb_key, env_secret_status

# Import version information
from version import __version__, get_version_info

# Setup logging
logging.basicConfig(level=getattr(logging, settings.log_level.upper()))
logger = logging.getLogger(__name__)

# OpenAPI tag metadata — groups endpoints in Swagger UI / ReDoc
openapi_tags = [
    {
        "name": "System",
        "description": "Health checks, version info, server capabilities, and statistics.",
    },
    {
        "name": "Training",
        "description": "Validate configurations and submit training jobs "
                       "(ORPO, DPO, SimPO, CPO, IPO, KTO, SFT, and VLM/diffusion modes).",
    },
    {
        "name": "Jobs",
        "description": "Track, manage, retry, stop, and delete training jobs; "
                       "fetch metrics, configs, and generated samples.",
    },
    {
        "name": "Queue",
        "description": "Job queue status and positions. Jobs run with configurable "
                       "concurrency and priority (low/normal/high).",
    },
    {
        "name": "GPU",
        "description": "GPU discovery, availability, and selection recommendations.",
    },
    {
        "name": "Presets",
        "description": "Paper-backed recommended hyperparameters per training mode.",
    },
    {
        "name": "Datasets",
        "description": "Load, preview, format, inspect, upload, and manage datasets "
                       "from HuggingFace Hub, local files, or direct uploads.",
    },
    {
        "name": "Configs",
        "description": "Save, load, export, import, and share training configurations.",
    },
    {
        "name": "Models",
        "description": "Local model discovery, tokenizer preloading, layer detection, "
                       "artifact management, HuggingFace Hub uploads, and GGUF exports.",
    },
    {
        "name": "Merging",
        "description": "Merge models with Kessel (mergekit-style recipes) into a new local model.",
    },
    {
        "name": "Inference",
        "description": "Load trained models and chat with them for quick evaluation.",
    },
    {
        "name": "Diffusion",
        "description": "Diffusion image-LoRA browsing and one-off image generation.",
    },
    {
        "name": "Storage",
        "description": "Object-storage tiers (internal / external / artifacts): browse, "
                       "measure, sync between tiers and delete prefixes. Private data is "
                       "never copied from the private tier to a shared one.",
    },
    {
        "name": "Disk & Cleanup",
        "description": "Disk usage analysis and cleanup of checkpoints, caches, "
                       "artifacts, and expired uploads. Destructive operations are "
                       "dry-run unless explicitly applied.",
    },
]

# FastAPI app
app = FastAPI(
    title=settings.app_name,
    description=(
        "Merlina is a magical LLM training system ✨\n\n"
        "Fine-tune language models with LoRA adapters using ORPO, DPO, SimPO, "
        "CPO, IPO, KTO, or SFT — plus Artemis VLM and diffusion image-LoRA "
        "training modes. Merlina handles dataset loading and formatting, "
        "pre-flight validation, job queueing, real-time progress updates, and "
        "publishing to the HuggingFace Hub.\n\n"
        "### Highlights\n"
        "- **Training jobs**: submit via `POST /train`, monitor via "
        "`GET /status/{job_id}` or the `/ws/{job_id}` WebSocket\n"
        "- **Datasets**: load from HuggingFace Hub, local files, or uploads; "
        "preview raw and formatted samples before training\n"
        "- **Pre-flight checks**: `POST /validate` catches configuration "
        "problems before any GPU time is spent\n"
        "- **Exports**: merge LoRA adapters, upload to HuggingFace Hub, and "
        "export GGUF quantizations\n\n"
        "### Real-time updates (WebSocket)\n"
        "Not part of the OpenAPI spec, but available:\n"
        "- `WS /ws/{job_id}` — live training status, metrics, completion, and "
        "error events\n"
        "- `WS /ws-inference` — streaming token generation for loaded "
        "inference models\n"
    ),
    version=__version__,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_tags=openapi_tags,
    contact={
        "name": "Schneewolf Labs",
        "url": "https://github.com/Schneewolf-Labs/Merlina",
    },
    license_info={
        "name": "MIT License",
        "url": "https://github.com/Schneewolf-Labs/Merlina/blob/main/LICENSE",
    },
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _warm_training_runner_import():
    """Pre-import the heavy training stack (grimoire, TRL-adjacent deps).

    src.training_runner is imported lazily inside the training callback, on
    the queue worker thread. Warming it at startup means the first job after
    a server start doesn't spend its first ~seconds importing, and the
    import's GIL churn doesn't compete with live request handling.
    Failure is tolerated (e.g. test servers that mock the ML stack).
    """
    try:
        import src.training_runner  # noqa: F401
        logger.info("Training modules pre-loaded")
    except Exception as e:
        logger.warning(f"Training module pre-load failed (will import lazily on demand): {e}")


@app.on_event("startup")
async def _preload_training_modules():
    threading.Thread(
        target=_warm_training_runner_import,
        name="TrainingRunnerWarmup",
        daemon=True,
    ).start()


@app.on_event("startup")
async def _reconcile_jobs_after_restart():
    """Re-adopt training workers that survived a server restart.

    Training runs in a detached subprocess, so a restart doesn't kill it.
    This scan re-attaches a monitor to workers that are still alive (progress
    keeps flowing, /stop keeps working) and marks jobs whose worker is gone
    as failed instead of leaving them presenting as "training" forever.
    """
    loop = asyncio.get_running_loop()
    # Worker threads publish WebSocket updates through this loop.
    websocket_manager.bind_loop(loop)

    def _run():
        try:
            from src.worker_reattach import reattach_orphaned_workers
            reattach_orphaned_workers(job_manager, event_loop=loop)
        except Exception as e:
            logger.warning(f"Worker reattach scan failed: {e}")
        try:
            # Session threads never survive a restart; the reconciler below
            # terminates their pods once the dead controller's lease lapses.
            orphaned = _inference_sessions.fail_orphans(
                "Merlina restarted while this session was active; its instance is "
                "terminated by the remote reconciler.", created_before=_PROCESS_STARTED_AT)
            if orphaned:
                logger.warning(f"Marked {len(orphaned)} orphaned remote inference session(s) failed")
        except Exception:
            logger.exception("Could not reconcile remote inference sessions after restart")
        try:
            # Tinker runs are driven by a thread in this process, which a restart
            # kills; the remote reconciler below doesn't track them (no instances).
            from src.remote.providers.tinker import fail_interrupted_tinker_jobs
            fail_interrupted_tinker_jobs(job_manager, created_before=_PROCESS_STARTED_AT)
        except Exception:
            logger.exception("Could not reconcile interrupted Tinker jobs after restart")
        try:
            # Startup pass, then periodic passes while remote work is outstanding:
            # a run whose lease was still valid at restart must be re-checked.
            from src.remote.cleanup import start_reconciler
            _remote_reconciler["thread"], _remote_reconciler["stop"] = start_reconciler(job_manager, settings)
        except Exception:
            logger.exception("Remote reconciler failed to start; remote resources may keep billing")

    threading.Thread(target=_run, name="WorkerReattach", daemon=True).start()


_remote_reconciler: dict = {}


@app.on_event("shutdown")
async def _stop_remote_reconciler():
    stop = _remote_reconciler.get("stop")
    if stop is not None:
        stop.set()


# Backwards-compatible redirects for the old documentation URLs
@app.get("/api/docs", include_in_schema=False)
async def legacy_docs_redirect():
    return RedirectResponse(url="/docs")


@app.get("/api/redoc", include_in_schema=False)
async def legacy_redoc_redirect():
    return RedirectResponse(url="/redoc")

# Initialize job manager with persistent storage
job_manager = JobManager(db_path=settings.database_path)

# Initialize job queue with configurable concurrency
job_queue = JobQueue(max_concurrent_jobs=settings.max_concurrent_jobs, job_manager=job_manager, name="local")

# Remote jobs run on rented compute, not the local GPU, so they get their
# own queue and don't block (or get blocked by) local training slots.
remote_job_queue = JobQueue(
    max_concurrent_jobs=settings.remote_max_concurrent_jobs, job_manager=job_manager,
    name="remote",
)


def _queue_holding(job_id: str):
    """The queue that currently has this job queued or running, if any."""
    for queue in (job_queue, remote_job_queue):
        if queue.is_tracking(job_id):
            return queue
    return None

# Initialize config manager
config_manager = ConfigManager(config_dir=str(settings.data_dir / "configs"))

# Global storage for uploaded datasets (still in-memory, could be persisted later)
# Thread-safe access via lock
# Structure: dataset_id -> {"content": bytes, "filename": str, "uploaded_at": datetime, "size": int}
uploaded_datasets = {}
_uploaded_datasets_lock = threading.Lock()

# Default TTL for uploaded datasets (24 hours)
UPLOAD_TTL_HOURS = 24

# Global cache for preloaded tokenizers (for preview functionality)
# Thread-safe access via lock
tokenizer_cache = {}  # model_name -> tokenizer instance
_tokenizer_cache_lock = threading.Lock()


def _new_job_id() -> str:
    """Generate a unique job id.

    The timestamp keeps ids readable/sortable; the random suffix prevents
    UNIQUE-constraint failures when two jobs are created within the same
    second (e.g. a double-clicked submit button).
    """
    import uuid
    return f"job_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"

# Get the directory where this script is located
SCRIPT_DIR = Path(__file__).parent.resolve()

# Check if frontend files exist in configured directory
FRONTEND_DIR = settings.frontend_dir if settings.frontend_dir.is_absolute() else SCRIPT_DIR / settings.frontend_dir
if not FRONTEND_DIR.exists():
    # Also check current directory
    if (SCRIPT_DIR / "index.html").exists():
        FRONTEND_DIR = SCRIPT_DIR
    else:
        logger.warning(f"Frontend files not found. Please create a 'frontend' directory with index.html, styles.css, and script.js")

# Pydantic models for dataset configuration
class DatasetSource(BaseModel):
    """Configuration for dataset source"""
    source_type: str = Field(..., description="Type of dataset source: huggingface, internal, local_file, upload")

    # For HuggingFace datasets
    repo_id: Optional[str] = Field(None, description="HuggingFace repository ID")
    split: str = Field("train", description="Dataset split to use")

    # For the internal dataset store (S3/MinIO/R2)
    uri: Optional[str] = Field(
        None,
        description="Internal store address, e.g. 'swl://athanorlite-dpo' or "
                    "'swl://athanorlite-dpo@2026-10-08'. Used when source_type='internal'."
    )
    config_name: Optional[str] = Field(
        None,
        description="HuggingFace dataset configuration / subset name (the `name` "
                    "argument to load_dataset, e.g. 'high_quality'). Leave empty for "
                    "the dataset's default configuration."
    )

    # For local file datasets
    file_path: Optional[str] = Field(None, description="Path to local dataset file")
    file_format: Optional[str] = Field(None, description="File format: json, jsonl, csv, parquet")

    # For uploaded datasets (handled separately via upload endpoint)
    dataset_id: Optional[str] = Field(None, description="ID of previously uploaded dataset")

    # Streaming mode for large HuggingFace datasets
    streaming: bool = Field(
        False,
        description="Use streaming mode for HuggingFace datasets. Streams rows in batches instead of "
                    "loading the entire dataset into memory at once. Recommended for datasets with 100k+ rows."
    )
    streaming_batch_size: int = Field(
        10000,
        ge=100,
        le=100000,
        description="Number of rows to buffer per batch when streaming. Higher values are faster but use more memory."
    )

    # Per-source column mapping (overrides DatasetConfig.column_mapping for this source)
    column_mapping: Optional[dict] = Field(
        None,
        description="Map this dataset's columns to expected names (system, prompt, chosen, rejected)"
    )


class DatasetFormat(BaseModel):
    """Configuration for dataset formatting"""
    format_type: str = Field("chatml", description="Format type: chatml, llama3, mistral, qwen3, tokenizer, custom, raw (no formatting)")

    # For custom format
    custom_templates: Optional[dict] = Field(
        None,
        description="Custom templates (required if format_type is 'custom')"
    )

    # For qwen3 format
    enable_thinking: Optional[bool] = Field(
        True,
        description="Enable thinking mode for Qwen3 format (default: True)"
    )

    # Per-row thinking detection (applies to qwen3 and tokenizer formats whose
    # chat_template supports the enable_thinking kwarg). When True, the
    # formatter renders each row's prompt with enable_thinking matched to
    # whether the row actually carries reasoning content (reasoning column or
    # <think>...</think> embedded in prompt/response). This bakes the empty-
    # <think></think> wrapper into the *prompt prefix* for non-reasoning rows
    # so the model never learns to emit a closing </think> as part of its
    # answer (the failure mode behind the broken hybrid thinking gate in
    # A3-Instruct). When False, the static enable_thinking flag is used for
    # every row (legacy behavior).
    auto_detect_thinking: bool = Field(
        True,
        description=(
            "Auto-detect <think> per row: reasoning column or embedded "
            "<think>...</think> in prompt/response data sets enable_thinking "
            "per row, so the model never trains on the empty-<think></think> "
            "wrapper that the chat template auto-injects on non-reasoning "
            "rows. When off, uses the static enable_thinking flag for all rows."
        )
    )

    # Passed to the model's chat template as `reasoning_effort` (format_type
    # "tokenizer" only). Templates that read it render it into the prompt;
    # Inkling's, for example, emits a "Thinking effort level: <n>" system
    # header and defaults to 0.9 when unset. None keeps the template default.
    reasoning_effort: Optional[Union[float, str]] = Field(
        None,
        description=(
            "Reasoning effort passed to the chat template as `reasoning_effort` "
            "(format_type='tokenizer' only). A number (Inkling: 0.0-0.99) or a level "
            "name the template knows (Inkling: none/minimal/low/medium/high/xhigh/max). "
            "Unset keeps the template's own default. Templates that don't use it ignore it."
        )
    )

    @field_validator("reasoning_effort", mode="before")
    @classmethod
    def _numeric_effort(cls, value):
        # "0.0" from a form or CLI is a number, not a level name the template would reject.
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return None
            try:
                return float(text)
            except ValueError:
                return text
        return value


class DatasetConfig(BaseModel):
    """Complete dataset configuration"""
    source: DatasetSource = Field(
        default_factory=lambda: DatasetSource(
            source_type="huggingface",
            split="train"
        ),
        description="Primary dataset source configuration. There is no default "
                    "dataset — repo_id (or file_path / dataset_id) must be set, "
                    "otherwise validation and pre-flight fail rather than "
                    "silently training on an unintended corpus."
    )

    additional_sources: list[DatasetSource] = Field(
        default_factory=list,
        description="Additional dataset sources to concatenate with the primary source"
    )

    eval_source: Optional[DatasetSource] = Field(
        None,
        description="Optional explicit evaluation dataset. When set, it is used as "
                    "the eval split verbatim and the random `test_size` split is "
                    "skipped (the full primary source is used for training). Useful "
                    "for held-out / cross-distribution evaluation."
    )

    format: DatasetFormat = Field(
        default=DatasetFormat(format_type="chatml"),
        description="Dataset format configuration"
    )

    # Optional: model name for tokenizer-based formatting in preview
    model_name: Optional[str] = Field(None, description="Model name (required for tokenizer format preview)")

    # Column mapping for the primary source (if dataset uses different column names)
    column_mapping: Optional[dict] = Field(
        None,
        description="Map primary dataset columns to expected names (system, prompt, chosen, rejected). "
                    "Additional sources use their own column_mapping field."
    )

    # Messages format conversion
    convert_messages_format: bool = Field(
        True,
        description="Automatically detect and convert messages format to standard format"
    )

    # Per-turn loss masking for multi-turn / tool-calling SFT (`messages` rows with format_type='tokenizer')
    train_on: Literal["all_assistant", "last_assistant"] = Field(
        "all_assistant",
        description="For SFT `messages` (multi-turn / tool-call) rows with format_type='tokenizer', "
                    "which assistant turns carry loss: every one ('all_assistant') or only the last "
                    "('last_assistant'). System, user and tool turns and tool schemas never do."
    )

    # Deduplication
    deduplicate: bool = Field(False, description="Remove duplicate samples before training")
    dedupe_strategy: str = Field(
        "prompt_chosen",
        description="Deduplication strategy: 'prompt', 'chosen', 'prompt_chosen', or 'exact'"
    )

    # Additional options
    test_size: float = Field(0.01, ge=0.001, le=0.5, description="Fraction of data for evaluation")
    max_samples: Optional[int] = Field(None, description="Limit dataset size (for testing)")

    # System prompt override
    system_prompt: Optional[str] = Field(None, description="Override the system prompt for all dataset rows")
    system_prompt_mode: str = Field(
        "fill_empty",
        description="How to apply system_prompt: 'fill_empty' (only rows with empty/missing system) or 'replace_all' (all rows)"
    )

    # Training mode (affects schema validation)
    training_mode: str = Field("orpo", description="Training mode: 'sft', 'orpo', 'dpo', 'simpo', 'cpo', 'ipo', or 'kto'. For SFT/KTO, rejected column is optional.")


class RemoteComputeConfig(BaseModel):
    """
    Remote execution settings — run this job on rented compute instead of
    the local GPU. Instances are provisioned on YOUR provider account
    (bring-your-own API key, configured server-side via RUNPOD_API_KEY);
    Merlina orchestrates, polls progress, moves artifacts, and tears the
    instances down.

    ``provider="tinker"`` is different: Tinker (Thinking Machines Lab) is a
    hosted LoRA training API, not an instance rental. Only SFT and DPO are
    supported there, the instance/merge fields below are ignored, and live
    runs stay disabled until TINKER_LIVE_ENABLED=true (dry-run plan only).
    Live Tinker runs also need a cost cap (``max_cost_usd`` or the server's
    TINKER_MAX_COST_USD) and send the tokenized dataset to Thinking Machines.
    """
    enabled: bool = Field(False, description="Run this job on remote rented compute or a Witchgrid cluster")
    provider: Literal["runpod", "tinker", "witchgrid"] = Field(
        "runpod",
        description="Compute provider: 'runpod' (rented GPU instances), 'tinker' "
                    "(hosted LoRA API; SFT/DPO only, dry-run unless TINKER_LIVE_ENABLED), "
                    "or 'witchgrid' (self-hosted Witchgrid lab cluster via native local_services)"
    )
    gpu_type_id: Optional[str] = Field(
        None,
        description="Explicit GPU type (provider id, e.g. 'NVIDIA H200'). "
                    "Leave unset to let the sizing advisor pick the cheapest fit."
    )
    gpu_count: Optional[int] = Field(None, ge=1, le=8, description="GPUs on the instance")
    cloud_type: Literal["secure", "community"] = Field(
        "secure", description="Provider cloud tier (community is cheaper, less isolated)"
    )
    container_disk_gb: Optional[int] = Field(
        None, ge=20, description="Container disk override (default: sized from the model)"
    )
    volume_gb: Optional[int] = Field(None, ge=0, description="Persistent volume size (optional)")
    max_cost_per_hr: Optional[float] = Field(
        None, gt=0, description="Reject instance picks above this hourly cost"
    )
    max_runtime_hours: float = Field(
        48.0, gt=0, le=168,
        description="Hard cap — instances are terminated when this elapses"
    )
    max_cost_usd: Optional[float] = Field(
        None, gt=0,
        description="Tinker only: spend cap in USD for the whole run (overrides the server's "
                    "TINKER_MAX_COST_USD). A live run is refused if its estimated cost exceeds "
                    "it, and stops (state saved) if the running estimate would pass it. Live "
                    "Tinker runs with no cap at all are refused."
    )
    checkpoint_ttl_seconds: Optional[int] = Field(
        None, ge=60,
        description="Tinker only: optional TTL in seconds for saved training-state and sampler "
                    "checkpoints (overrides TINKER_CHECKPOINT_TTL_SECONDS). Useful for smoke and "
                    "ablation runs so temporary checkpoints expire automatically instead of "
                    "accruing storage charges."
    )
    train_on: Literal["all_assistant", "last_assistant"] = Field(
        "all_assistant",
        description="Tinker only: for `messages` (multi-turn / tool-call) rows, which assistant "
                    "turns carry loss: every one ('all_assistant') or only the last "
                    "('last_assistant'). System, user and tool turns and tool schemas never do."
    )
    merge_strategy: Literal["auto", "local", "remote", "skip"] = Field(
        "auto",
        description="Where the LoRA merge runs: 'local' (control plane), 'remote' "
                    "(separate big-disk instance), 'skip' (adapter-only), or 'auto' "
                    "(local for small bases, skip for very large ones)"
    )
    artifact_repo: Optional[str] = Field(
        None,
        description="HF repo for stage artifact handoff (default: private "
                    "<you>/merlina-run-<job_id>)"
    )
    worker_image: Optional[str] = Field(
        None, description="Worker container image override (default from settings)"
    )
    keep_instance_on_failure: bool = Field(
        False,
        description="Keep the instance alive after a failure for debugging. "
                    "It keeps billing until YOU terminate it."
    )
    upload_hold_hours: float = Field(
        2.0, ge=0, le=48,
        description="If pushing the trained weights off the instance keeps failing, "
                    "keep the instance (and keep retrying) for up to this long before "
                    "giving up. It bills meanwhile, within max_runtime_hours. "
                    "0 gives up after a few quick retries."
    )


def _clean_hf_namespace(value: Optional[str]) -> Optional[str]:
    """Normalize and validate a user-supplied HuggingFace namespace.

    Returns ``None`` for blank input. Raises ``ValueError`` (surfaced by
    Pydantic as a 422) if the namespace isn't a legal Hub owner name, so a
    typo fails at request time instead of after hours of training.

    Callers must skip the assignment when the value is already ``None`` —
    writing to the field marks it as explicitly set, which the upload
    endpoint uses to tell "not specified" from "clear the namespace".
    """
    from src.hf_namespaces import is_valid_name, normalize_namespace

    cleaned = normalize_namespace(value)
    if cleaned and not is_valid_name(cleaned):
        raise ValueError(
            f"Invalid HuggingFace namespace '{cleaned}'. Use only letters, "
            "numbers, hyphens, underscores, and periods (no slashes)."
        )
    return cleaned


# Pydantic models
class TrainingConfig(BaseModel):
    # Model settings
    base_model: str = Field(
        "meta-llama/Meta-Llama-3-8B-Instruct",
        description="Base model to fine-tune (HuggingFace model ID or local directory path)"
    )
    output_name: str = Field(..., description="Name for the output model")
    
    # LoRA settings
    use_lora: bool = Field(True, description="Enable LoRA (Low-Rank Adaptation)")
    lora_r: int = Field(64, ge=8, le=256)
    lora_alpha: int = Field(32, ge=8, le=256)
    lora_dropout: float = Field(0.05, ge=0.0, le=0.5)
    target_modules: list[str] = Field(
        default=['up_proj', 'down_proj', 'gate_proj', 'k_proj', 'q_proj', 'v_proj', 'o_proj']
    )
    modules_to_save: list[str] = Field(
        default=[],
        description="Modules to fully fine-tune (e.g., embed_tokens, lm_head). Not LoRA-adapted, but saved with adapter."
    )
    lora_task_type: str = Field(
        "CAUSAL_LM",
        description="PEFT task type for LoRA: 'CAUSAL_LM' (text generation, default), 'SEQ_2_SEQ_LM' (encoder-decoder), or 'FEATURE_EXTRACTION' (embeddings only)"
    )

    # Training hyperparameters
    learning_rate: float = Field(5e-6, ge=1e-8, le=1e-3)
    num_epochs: int = Field(2, ge=1, le=10)
    batch_size: int = Field(1, ge=1, le=8)
    gradient_accumulation_steps: int = Field(16, ge=1, le=128)
    # These ceilings are not hardware limits, they are guesses that predate long-context
    # models. A 4096-token prompt cap silently truncates 30% of a real agentic dataset
    # (RaifuWars Warrior: mean 3,513 prompt tokens, p95 5,329), and truncation runs from the
    # right — which for tool-calling data removes the legal action list the answer must be
    # drawn from. The model is then trained to name options it was never shown, and nothing
    # reports it. Raised to the context lengths current bases actually support; VRAM remains
    # the real constraint and is checked separately.
    max_length: int = Field(2048, ge=512, le=131072)
    # Unset (the default) means "auto": each row's prompt gets max_length minus that row's
    # response, with the response capped at half the window. A fixed 1024 default used to
    # cut 6k-token agent transcripts down to their system prompt on every row. By default
    # (prompt_truncation=keep_end) over-long prompts keep their END (latest turns + header).
    max_prompt_length: Optional[int] = Field(
        None, ge=256, le=131072,
        description=(
            "Prompt token budget. Leave unset for auto (max_length minus each row's response, "
            "response capped at half). What happens to over-long prompts is set by "
            "prompt_truncation."
        ),
    )
    prompt_truncation: Literal["keep_end", "keep_start", "drop"] = Field(
        "keep_end",
        description=(
            "What happens to a prompt longer than its budget. keep_end (default) cuts from the "
            "start and keeps the latest turns and the generation header the response follows; "
            "keep_start keeps the beginning (completion-style data); drop removes the row."
        ),
    )
    prompt_truncation_tolerance: float = Field(
        0.10, ge=0.0, le=1.0,
        description=(
            "Largest fraction of training rows whose prompt may be truncated before the job "
            "fails with a report instead of training. 1.0 disables the check."
        ),
    )

    # Model type
    model_type: str = Field(
        "auto",
        description=(
            "Model type: 'auto' (detect from config), 'causal_lm' (text-only LLM), "
            "'vlm' (vision-language model), or 'diffusion' (image LoRA via Atelier)"
        )
    )

    # Training mode
    training_mode: str = Field(
        "orpo",
        description=(
            "Training mode: 'sft', 'orpo', 'dpo', 'simpo', 'cpo', 'ipo', 'kto', "
            "'vlm_stage1' (Artemis projector-only alignment), 'vlm_stage2' "
            "(Artemis full multimodal instruction FFT), 'diffusion_qwen_image' "
            "(Qwen-Image T2I LoRA), 'diffusion_qwen_edit' (Qwen-Image-Edit LoRA), "
            "or 'diffusion_sdxl' (SDXL LoRA)"
        )
    )

    # Preference optimization parameters
    beta: float = Field(0.1, ge=0.01, le=10.0, description="Beta parameter for preference optimization (ORPO, DPO, SimPO, CPO, IPO, KTO)")
    label_smoothing: float = Field(0.0, ge=0.0, le=0.5, description="Label smoothing for DPO/CPO loss")
    gamma: float = Field(0.5, ge=0.0, le=5.0, description="SimPO reward margin between chosen and rejected")

    # Artemis VLM (Project Artemis multimodal) — used when training_mode starts
    # with 'vlm_'. All fields are Optional with sensible defaults; text-mode
    # requests can ignore this block entirely.
    vision_model_id: Optional[str] = Field(
        None,
        description="HF id of the source VLM whose vision tower is grafted (default: Qwen/Qwen3-VL-2B-Instruct)"
    )
    stage: Optional[str] = Field(
        None,
        description="Artemis training stage: 'stage1' (projector-only alignment) or 'stage2' (full multimodal FFT). Defaults to 'stage1'."
    )
    unfreeze_vision_top_n: Optional[int] = Field(
        None, ge=0, le=48,
        description="During stage1, additionally unfreeze the top N vision blocks (0 keeps the entire ViT frozen)"
    )
    image_token_id: Optional[int] = Field(
        None,
        description="Token id of <|image_pad|> in the A-series tokenizer (default 22 for A1/A2's repurposed reserved-token layout)"
    )
    min_pixels: Optional[int] = Field(
        None, ge=64,
        description="Image processor lower bound on H*W pixels after resize (default 32*32)"
    )
    max_pixels: Optional[int] = Field(
        None, ge=4096,
        description="Image processor upper bound on H*W pixels after resize (default 512*512)"
    )
    image_column: Optional[str] = Field(
        None,
        description="Dataset column holding the PIL image (default 'image')"
    )
    caption_column: Optional[str] = Field(
        None,
        description="Dataset column holding the caption/target string (default 'caption')"
    )
    instruction: Optional[str] = Field(
        None,
        description="User-side instruction paired with each image (default 'Describe this image.')"
    )
    streaming: Optional[bool] = Field(
        None,
        description=(
            "Stream the source HF dataset and materialize only `dataset.max_samples` rows. "
            "Essential for huge sharded webdataset corpora (BLIP3o-Pretrain-Long-Caption has "
            "2891 shards; without streaming the entire corpus downloads before any "
            "max_samples cap takes effect). Images are stored once as JPEG bytes; PIL decode "
            "stays lazy at training time."
        )
    )

    # Atelier diffusion fields (Qwen-Image / Qwen-Image-Edit / SDXL) — used
    # when training_mode starts with 'diffusion_'. All fields are Optional
    # so text-mode / VLM-mode requests can ignore this block entirely.
    model_name: Optional[str] = Field(
        None,
        description="HF repo id of the diffusion model to fine-tune (e.g. 'Qwen/Qwen-Image'). Falls back to base_model if unset."
    )
    image_resolution: Optional[int] = Field(
        None, ge=256, le=2048,
        description="Square resolution (px) at which images are cached + trained. Default 1024."
    )
    lora_rank: Optional[int] = Field(
        None, ge=4, le=256,
        description="LoRA rank for diffusion training (defaults to lora_r if unset)."
    )
    lora_target_modules: Optional[list[str]] = Field(
        None,
        description="LoRA target modules; defaults are adapter-specific (typically [to_k,to_q,to_v,to_out.0])."
    )
    lora_use_dora: Optional[bool] = Field(
        None,
        description=(
            "Use DoRA (Weight-Decomposed Low-Rank Adaptation) instead of plain LoRA. "
            "Decomposes the LoRA update into magnitude + direction; meaningfully better "
            "quality on small aesthetic datasets at ~5-10% extra step time. "
            "Diffusion only; ignored on text/VLM jobs. Requires peft>=0.10."
        )
    )
    mid_training_samples: Optional[bool] = Field(
        None,
        description=(
            "Render preview images at every checkpoint during diffusion training "
            "(not just at the end). Each save_steps boundary fires a sample subprocess "
            "against the current LoRA snapshot, writing to samples/step-{N}/. Lets the "
            "user watch the model converge in near-real-time. Pauses training briefly "
            "while sampling runs (~30-60s per checkpoint). Diffusion only; "
            "defaults to True when unset, pass False to disable for faster wall-clock."
        )
    )
    dataset_jsonl_path: Optional[str] = Field(
        None,
        description=(
            "Absolute path to a JSONL of {prompt, image} (or {prompt, chosen, rejected}) "
            "rows for diffusion training. Resolved on the machine running Merlina — a "
            "remote API client cannot point this at files on its own host. Remote clients "
            "should POST /dataset/upload-images (which returns a server-side jsonl_path "
            "to use here) or use dataset_name instead."
        )
    )
    dataset_name: Optional[str] = Field(
        None,
        description=(
            "HF Hub dataset id for diffusion training (alternative to dataset_jsonl_path "
            "/ uploads). Works from any client since the server downloads it from the Hub."
        )
    )
    dataset_split: Optional[str] = Field(
        None,
        description="HF split when dataset_name is used (default 'train')."
    )
    sample_prompts: Optional[list[str]] = Field(
        None,
        description="Override the default post-training sample prompts. List of prompt strings rendered after training completes; visible in the job's sample gallery."
    )
    sample_num_steps: Optional[int] = Field(
        None, ge=4, le=100,
        description="Diffusion sampling steps for post-training preview images (default 25)."
    )

    # Dataset configuration
    dataset: DatasetConfig = Field(
        default_factory=lambda: DatasetConfig(),
        description="Dataset configuration"
    )

    # Priority 1 settings (main UI)
    seed: int = Field(42, ge=0, le=99999, description="Random seed for reproducibility")
    max_grad_norm: float = Field(0.3, ge=0.1, le=5.0, description="Gradient clipping threshold")

    # Optional settings
    warmup_ratio: float = Field(0.05, ge=0.0, le=0.5)
    eval_steps: float = Field(
        0.2, ge=0,
        description="Evaluation cadence. 0 disables evaluation entirely — no eval split is held "
                    "back and the full dataset is used for training; <1 = ratio of total steps; "
                    ">=1 = absolute step count."
    )
    save_steps: Optional[float] = Field(
        None, ge=0,
        description="Intermediate checkpoint cadence. None follows eval_steps; 0 disables "
                    "intermediate checkpoints (final model only); <1 = ratio of total steps; "
                    ">=1 = absolute step count. Set 0 on unified-memory boards, where the "
                    "full-model checkpoint write can trip the memory guard."
    )
    use_4bit: bool = Field(True, description="Use 4-bit quantization")
    use_wandb: bool = Field(True, description="Log to Weights & Biases")
    push_to_hub: bool = Field(False, description="Push to HuggingFace Hub")
    publish_to_store: bool = Field(
        False,
        description="After training, publish the model to the model store (models/<name>, "
                    "loadable as store:<name>); merged first when merge_lora_before_upload")
    store_model_name: Optional[str] = Field(
        None, description="Name under models/ for publish_to_store (default: output_name)")
    merge_lora_before_upload: bool = Field(True, description="Merge LoRA with base model before uploading (if False, uploads LoRA adapter only)")
    hf_hub_private: bool = Field(True, description="Make HuggingFace Hub repository private")
    hf_namespace: Optional[str] = Field(
        None,
        description="HuggingFace namespace (org or username) to upload under. "
                    "Empty uploads to the token's own account. Ignored when "
                    "output_name already contains a namespace."
    )
    hf_token: Optional[str] = Field(None, description="HuggingFace token for pushing")
    wandb_key: Optional[str] = Field(None, description="Weights & Biases API key")

    # GGUF export (llama.cpp)
    export_gguf: bool = Field(
        False,
        description="After training, merge and export the model to one or more GGUF files via llama.cpp"
    )
    gguf_quant_types: list[str] = Field(
        default_factory=lambda: ["Q4_K_M"],
        description="GGUF quantization types to produce. Supported: F16, Q8_0, Q6_K, Q5_K_M, Q5_K_S, Q4_K_M, Q4_K_S, Q3_K_M, Q2_K"
    )
    keep_gguf_fp16: bool = Field(
        False,
        description="Retain the intermediate fp16 GGUF after quantization (also kept automatically if F16 is in gguf_quant_types)"
    )

    # Priority 2 settings (advanced)
    shuffle_dataset: bool = Field(True, description="Shuffle training data")
    weight_decay: float = Field(0.01, ge=0.0, le=0.5, description="L2 regularization strength")
    lr_scheduler_type: str = Field("cosine", description="Learning rate scheduler type")
    gradient_checkpointing: bool = Field(False, description="Enable gradient checkpointing to save VRAM")
    logging_steps: int = Field(1, ge=1, le=100, description="Log metrics every N steps")

    # Optimizer settings
    optimizer_type: str = Field(
        "paged_adamw_8bit",
        description="Optimizer type (paged_adamw_8bit, paged_adamw_32bit, adamw_8bit, adamw_torch, adamw_hf, adafactor, sgd, muon)"
    )
    adam_beta1: float = Field(0.9, ge=0.8, le=0.99, description="Adam beta1 parameter (first moment decay)")
    adam_beta2: float = Field(0.999, ge=0.9, le=0.9999, description="Adam beta2 parameter (second moment decay)")
    adam_epsilon: float = Field(1e-8, ge=1e-9, le=1e-6, description="Adam epsilon for numerical stability")

    # Adafactor-specific settings
    adafactor_relative_step: bool = Field(False, description="Use relative step size instead of explicit learning rate")
    adafactor_scale_parameter: bool = Field(False, description="Scale parameter by RMS of parameter tensor")
    adafactor_warmup_init: bool = Field(False, description="Time-dependent warmup initialization (requires relative_step=True)")
    adafactor_decay_rate: float = Field(-0.8, ge=-1.0, le=0.0, description="Coefficient for computing running averages of squared gradient")
    adafactor_beta1: Optional[float] = Field(None, ge=0.0, le=1.0, description="Momentum coefficient (None disables momentum)")
    adafactor_clip_threshold: float = Field(1.0, ge=0.1, le=10.0, description="Threshold for root-mean-square gradient clipping")

    # Attention settings
    attn_implementation: str = Field(
        "auto",
        description="Attention implementation (auto, flash_attention_2, sdpa, eager)"
    )

    # Grimoire kernel/regularization features
    use_liger: bool = Field(
        False,
        description="Patch model with Liger Kernel fused ops (RMSNorm, RoPE, SwiGLU) for faster, lower-VRAM training"
    )
    torch_compile: bool = Field(
        False,
        description="Wrap model with torch.compile for fused kernels (PyTorch 2.x)"
    )
    neftune_alpha: Optional[float] = Field(
        None,
        ge=0.0,
        le=20.0,
        description="NEFTune noise scale for embedding noise regularization (e.g. 5.0). None disables it."
    )
    eval_on_start: bool = Field(
        False,
        description="Run an evaluation pass before training begins (baseline metrics)"
    )

    # GPU settings
    gpu_ids: Optional[list[int]] = Field(
        None,
        description="List of GPU indices to use for training (e.g., [0] or [0, 1]). If None, uses all available GPUs or CUDA_VISIBLE_DEVICES"
    )
    multi_gpu_strategy: Literal["auto", "ddp", "fsdp", "single"] = Field(
        "auto",
        description=(
            "Multi-GPU strategy: "
            "'auto' (DDP when >1 GPU, single-process otherwise), "
            "'ddp' (force Distributed Data Parallel via accelerate launch), "
            "'fsdp' (Fully Sharded Data Parallel via accelerate launch — recommended for multi-GPU full fine-tuning), "
            "'single' (single-process with device_map=auto, for model parallelism)"
        )
    )
    fsdp_transformer_layer_cls: Optional[str] = Field(
        None,
        description=(
            "Optional transformer decoder layer class name for FSDP wrapping "
            "(auto-detected from model._no_split_modules if omitted)"
        )
    )
    freeze_modules: Optional[list[str]] = Field(
        None,
        description=(
            "Optional list of parameter-name patterns (substrings or globs) to freeze before training "
            "(e.g., ['vision_tower', 'embed_tokens', 'lm_head'])"
        )
    )
    weight_overlay: Optional[str] = Field(
        None,
        description=(
            "Optional path to a .safetensors weight overlay file applied to the base model "
            "before freezing and training"
        )
    )

    # Remote execution (rented compute)
    remote: Optional[RemoteComputeConfig] = Field(
        None,
        description="Run this job on remote rented compute (see RemoteComputeConfig)"
    )

    # Weights & Biases settings
    wandb_project: Optional[str] = Field(None, description="W&B project name (default: 'merlina-training')")
    wandb_run_name: Optional[str] = Field(None, description="W&B run name (auto-generated if not provided)")
    wandb_tags: Optional[list[str]] = Field(None, description="W&B tags for organizing runs")
    wandb_notes: Optional[str] = Field(None, description="Notes about this training run")

    # Config sharing
    share_config: bool = Field(
        True,
        description=(
            "Embed the (secret-stripped) training config in the uploaded "
            "model's README so others can reproduce the training run. "
            "Disable to keep your hyperparameters private."
        ),
    )
    share_config_image: bool = Field(
        False,
        description=(
            "Publish a merlina_config.png alongside the model — a scannable "
            "QR code of the (secret-stripped) training config that also "
            "carries the full config in its PNG metadata. Lets others "
            "reproduce the run by scanning or loading the image, without the "
            "giant JSON block in the README. Independent of share_config."
        ),
    )

    @model_validator(mode="after")
    def _fill_secrets_from_env(self):
        """
        Fall back to server-side ``.env`` secrets when not provided in the
        request. Keeps tokens out of HTTP bodies when the server has them
        configured locally.
        """
        self.hf_token = resolve_hf_token(self.hf_token)
        self.wandb_key = resolve_wandb_key(self.wandb_key)
        return self

    @model_validator(mode="after")
    def _normalize_hf_namespace(self):
        """Trim the namespace (tolerating a pasted profile URL) and validate it."""
        if self.hf_namespace is not None:
            self.hf_namespace = _clean_hf_namespace(self.hf_namespace)
        return self

    @model_validator(mode="after")
    def _validate_gguf_quant_types(self):
        """Normalize + validate requested GGUF quant types (uppercase, dedup)."""
        if not self.export_gguf:
            return self
        from src.gguf_exporter import normalize_quant_types
        try:
            self.gguf_quant_types = normalize_quant_types(self.gguf_quant_types)
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        if not self.gguf_quant_types:
            raise ValueError(
                "export_gguf is enabled but gguf_quant_types is empty — "
                "pick at least one (e.g. 'Q4_K_M')."
            )
        return self

    def _is_diffusion_job(self) -> bool:
        mode = (self.model_type or "auto").lower()
        train_mode = (self.training_mode or "").lower()
        return mode == "diffusion" or train_mode.startswith("diffusion_")

    @model_validator(mode="after")
    def _resolve_dataset_name_for_text_modes(self):
        """Make ``dataset_name`` count for every training mode.

        ``dataset_name`` / ``dataset_split`` started as diffusion-only fields;
        text-mode runners only read ``dataset.source``. A text-mode request
        that set ``dataset_name`` used to be accepted and then silently
        trained on whatever ``dataset.source`` held instead. Now:

        - If the primary ``dataset.source`` is unset, ``dataset_name`` is
          mapped into it (as a HuggingFace source).
        - If both are set and disagree, the request is rejected instead of
          picking one silently.
        """
        if self._is_diffusion_job() or not self.dataset_name:
            return self

        src = self.dataset.source
        src_specified = bool(src.repo_id or src.file_path or src.dataset_id or src.uri)
        is_internal = self.dataset_name.startswith("swl://")
        if not src_specified:
            if is_internal:
                self.dataset.source = DatasetSource(
                    source_type="internal",
                    uri=self.dataset_name,
                    split=self.dataset_split or "train",
                )
            else:
                self.dataset.source = DatasetSource(
                    source_type="huggingface",
                    repo_id=self.dataset_name,
                    split=self.dataset_split or "train",
                )
        else:
            matches = (
                (src.source_type == "internal" and src.uri == self.dataset_name)
                if is_internal else
                (src.source_type == "huggingface" and src.repo_id == self.dataset_name)
            ) and (not self.dataset_split or self.dataset_split == src.split)
            if not matches:
                described = src.repo_id or src.file_path or src.dataset_id or src.uri
                raise ValueError(
                    f"dataset_name ('{self.dataset_name}') and dataset.source "
                    f"({src.source_type}: '{described}') disagree — it is ambiguous "
                    "which corpus to train on. For text training modes set "
                    "dataset.source.repo_id, or drop dataset.source and pass only "
                    "dataset_name."
                )
        return self

    @model_validator(mode="after")
    def _reject_diffusion_only_dataset_fields(self):
        """``dataset_jsonl_path`` has no consumer outside the diffusion runner.

        Accepting it on a text-mode job means the named data is silently
        ignored and training proceeds on ``dataset.source`` — fail loudly
        instead.
        """
        if not self._is_diffusion_job() and self.dataset_jsonl_path:
            raise ValueError(
                "dataset_jsonl_path is only supported for diffusion training "
                "modes. For text modes, set dataset.source (HuggingFace repo, "
                "local file, or uploaded dataset id) instead."
            )
        return self

    @model_validator(mode="after")
    def _normalize_diffusion_mode(self):
        """Suppress LLM-only knobs that don't apply to the diffusion path.

        - ``use_4bit`` (bitsandbytes 4-bit quantization) is an LLM-trainer
          setting; the diffusion path uses bf16 / cpu-offload entirely
          differently. Forcing it off here both keeps the runner honest
          and stops the LLM preflight validator from warning "training
          without 4-bit" on every diffusion submit.
        - ``export_gguf`` similarly doesn't apply — diffusion LoRAs ship
          as safetensors and there's no GGUF path in 2.0.
        """
        mode = (self.model_type or "auto").lower()
        train_mode = (self.training_mode or "").lower()
        is_diffusion = mode == "diffusion" or train_mode.startswith("diffusion_")
        if is_diffusion:
            self.use_4bit = False
            self.export_gguf = False
        return self

class JobResponse(BaseModel):
    job_id: str
    status: str
    message: str

class JobStatus(BaseModel):
    job_id: str
    status: str
    progress: float
    current_step: Optional[int] = None
    total_steps: Optional[int] = None
    loss: Optional[float] = None
    error: Optional[str] = None
    upload_error: Optional[str] = None
    gguf_error: Optional[str] = None
    wandb_url: Optional[str] = None
    queue_position: Optional[int] = None
    queue_state: Optional[str] = None


# === Inference Models ===

class InferenceLoadRequest(BaseModel):
    """Request to load a model for inference"""
    model_name: str = Field(..., description="HuggingFace model ID, local path, or name of a trained model in models/ directory")
    use_4bit: bool = Field(True, description="Load with 4-bit quantization (transformers backend only)")
    hf_token: Optional[str] = Field(None, description="HuggingFace token for gated models")

    # llama.cpp / GGUF backend
    backend: str = Field(
        "transformers",
        description="Inference backend: 'transformers' (base + LoRA on GPU) or 'llama_cpp' (GGUF via llama-server)"
    )
    gguf_path: Optional[str] = Field(
        None,
        description="Absolute path to a GGUF file. Required when backend='llama_cpp'. If omitted, the resolver looks for a manifest under ./models/{model_name}/gguf/"
    )
    gguf_quant_type: Optional[str] = Field(
        None,
        description="Preferred GGUF quant type when the model has multiple manifest entries (e.g. 'Q4_K_M'). Ignored if gguf_path is set."
    )
    llama_server_port: int = Field(
        8080,
        ge=1024,
        le=65535,
        description="Port to bind llama-server on (llama_cpp backend only)"
    )
    n_gpu_layers: int = Field(
        -1,
        ge=-1,
        le=999,
        description="Layers to offload to GPU for llama-server. -1 = all layers (recommended if VRAM allows), 0 = CPU only."
    )
    context_size: int = Field(
        4096,
        ge=256,
        le=131072,
        description="Context window for llama-server"
    )

    @model_validator(mode="after")
    def _fill_hf_token_from_env(self):
        self.hf_token = resolve_hf_token(self.hf_token)
        return self

    @model_validator(mode="after")
    def _validate_backend(self):
        self.backend = (self.backend or "transformers").lower()
        if self.backend not in {"transformers", "llama_cpp"}:
            raise ValueError(
                f"Unknown inference backend '{self.backend}'. "
                "Expected 'transformers' or 'llama_cpp'."
            )
        return self

class InferenceChatRequest(BaseModel):
    """Request to chat with the loaded model"""
    messages: list[dict] = Field(..., description="Chat messages in OpenAI format [{role, content}]")
    max_new_tokens: int = Field(512, ge=1, le=4096, description="Maximum tokens to generate")
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    top_p: float = Field(0.9, ge=0.0, le=1.0)
    top_k: int = Field(50, ge=0, le=200)
    repetition_penalty: float = Field(1.1, ge=1.0, le=2.0)
    do_sample: bool = Field(True, description="Use sampling (False = greedy decoding)")


# ===== Export / re-upload request models =====

class ModelUploadRequest(BaseModel):
    """Kick off a post-hoc HuggingFace Hub upload for an existing model."""
    repo_id: Optional[str] = Field(
        None,
        description="Override the Hub repo ID. Defaults to the model directory name."
    )
    hf_namespace: Optional[str] = Field(
        None,
        description="Namespace (org or username) to upload under. Ignored when "
                    "repo_id already contains one."
    )
    private: bool = Field(True, description="Create/update repo as private")
    commit_message: Optional[str] = Field(None, description="Commit message")
    hf_token: Optional[str] = Field(None, description="HuggingFace token; falls back to env")
    include_adapter: bool = Field(True, description="Include LoRA adapter files if present")
    include_merged: bool = Field(
        False,
        description="Include merged full model weights (will merge on the fly if LoRA)"
    )
    include_gguf: bool = Field(False, description="Include everything under gguf/")
    include_readme: bool = Field(True, description="Include README.md if present")
    base_model: Optional[str] = Field(
        None,
        description="Base model override (used for merge + model card if adapter_config missing)"
    )
    model_type: str = Field("auto", description="'auto' | 'causal_lm' | 'vlm'")
    tags: Optional[List[str]] = Field(None, description="Extra tags for the generated README")
    license: Optional[str] = Field(None, description="SPDX license identifier for the README")
    description: Optional[str] = Field(None, description="Free-form description for the README")

    @model_validator(mode="after")
    def _fill_hf_token_from_env(self):
        self.hf_token = resolve_hf_token(self.hf_token)
        if self.hf_namespace is not None:
            self.hf_namespace = _clean_hf_namespace(self.hf_namespace)
        return self


class ModelGgufExportRequest(BaseModel):
    """Kick off a post-hoc GGUF export for an existing model."""
    quant_types: List[str] = Field(
        default_factory=lambda: ["Q4_K_M"],
        description="GGUF quant types to produce (F16, Q8_0, Q6_K, Q5_K_M, Q5_K_S, Q4_K_M, Q4_K_S, Q3_K_M, Q2_K)"
    )
    keep_fp16: bool = Field(False, description="Keep intermediate fp16 GGUF")
    base_model: Optional[str] = Field(
        None,
        description="Base model override (used when adapter_config.json is missing)"
    )
    model_type: str = Field("auto", description="'auto' | 'causal_lm' | 'vlm'")

    @model_validator(mode="after")
    def _normalize_quants(self):
        from src.gguf_exporter import normalize_quant_types
        self.quant_types = normalize_quant_types(self.quant_types)
        if not self.quant_types:
            raise ValueError("Pick at least one GGUF quant type (e.g. 'Q4_K_M').")
        return self


def _get_inference_device(model):
    """Get the correct input device for a model loaded with device_map='auto'."""
    if hasattr(model, 'hf_device_map'):
        # Pick the device of the first module
        first_device = next(iter(model.hf_device_map.values()))
        return torch.device(first_device)
    return model.device


# Global inference model state (one model at a time)
_inference_state = {
    "model": None,
    "tokenizer": None,
    "model_name": None,
    "is_lora": False,
    "base_model_name": None,
    "use_4bit": False,
    # llama.cpp / GGUF backend
    "backend": "transformers",       # "transformers" | "llama_cpp"
    "llama_server": None,            # Optional[LlamaServerProcess]
    "gguf_path": None,               # Optional[str] — absolute path of active GGUF
    "gguf_quant_type": None,         # Optional[str]
}
_inference_lock = threading.Lock()

# Serializes /inference/load requests. Loads used to be implicitly serialized
# by blocking the event loop; now that they run in the threadpool, this lock
# keeps two concurrent loads from racing each other for VRAM.
_inference_load_lock = threading.Lock()


def _unload_current_inference() -> Optional[str]:
    """
    Tear down whichever inference backend is active. Caller must NOT hold
    ``_inference_lock`` — this function acquires it. Returns the name of
    the previously loaded model, or ``None`` if nothing was loaded.
    """
    with _inference_lock:
        prev_backend = _inference_state.get("backend")
        prev_name = _inference_state.get("model_name")
        llama_server = _inference_state.get("llama_server")

        if _inference_state.get("model") is not None:
            _inference_state["model"] = None
        _inference_state["tokenizer"] = None
        _inference_state["model_name"] = None
        _inference_state["is_lora"] = False
        _inference_state["base_model_name"] = None
        _inference_state["use_4bit"] = False
        _inference_state["backend"] = "transformers"
        _inference_state["llama_server"] = None
        _inference_state["gguf_path"] = None
        _inference_state["gguf_quant_type"] = None

    # Stop subprocess outside the lock so a slow shutdown doesn't block
    # concurrent status queries.
    if llama_server is not None:
        try:
            llama_server.stop()
        except Exception:
            logger.exception("Error while stopping llama-server")

    if prev_backend != "llama_cpp":
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return prev_name

# Mount static files for frontend
if FRONTEND_DIR.exists():
    @app.get("/", include_in_schema=False)
    async def serve_frontend():
        """Serve the main HTML page"""
        return FileResponse(FRONTEND_DIR / "index.html")
    
    # Mount the frontend directory to serve static files
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    # Serve uploaded image-dataset thumbnails so the diffusion training form
    # can render previews after a drag-drop upload. The directory is created
    # on demand by /dataset/upload-images; mounting it here is harmless even
    # before the first upload (StaticFiles tolerates missing dirs lazily as
    # of fastapi 0.95+ via check_dir=False).
    uploads_root = Path("./uploads")
    uploads_root.mkdir(parents=True, exist_ok=True)
    app.mount("/uploads", StaticFiles(directory=str(uploads_root), check_dir=False),
              name="uploads")

    # Serve post-training sample images (diffusion path writes to
    # ./models/<output_name>/samples/). Mounting the whole models tree is
    # the minimum-friction way — the UI fetches via
    # /model-files/<output_name>/samples/sample_NN.png.
    models_root = Path("./models")
    models_root.mkdir(parents=True, exist_ok=True)
    app.mount("/model-files", StaticFiles(directory=str(models_root), check_dir=False),
              name="model-files")
    
    # Also serve CSS, JS modules, and images from root for simplicity
    @app.get("/styles.css", include_in_schema=False)
    async def serve_css():
        return FileResponse(FRONTEND_DIR / "styles.css", media_type="text/css")

    @app.get("/js/{file_path:path}", include_in_schema=False)
    async def serve_js_modules(file_path: str):
        """Serve JavaScript modules from js/ directory"""
        js_file = FRONTEND_DIR / "js" / file_path
        if js_file.exists() and js_file.is_file():
            return FileResponse(js_file, media_type="application/javascript")
        return {"error": "File not found"}

    @app.get("/css/{file_path:path}", include_in_schema=False)
    async def serve_css_modules(file_path: str):
        """Serve CSS files from css/ directory"""
        css_file = FRONTEND_DIR / "css" / file_path
        if css_file.exists() and css_file.is_file():
            return FileResponse(css_file, media_type="text/css")
        raise HTTPException(status_code=404, detail="CSS file not found")

    @app.get("/merlina.png", include_in_schema=False)
    async def serve_logo():
        return FileResponse(FRONTEND_DIR / "merlina.png", media_type="image/png")

    @app.get("/favicon.ico", include_in_schema=False)
    async def serve_favicon():
        return FileResponse(FRONTEND_DIR / "favicon.ico", media_type="image/x-icon")
else:
    @app.get("/", include_in_schema=False)
    async def root():
        return {
            "name": "Merlina",
            "version": __version__,
            "description": "Magical Model Training Backend",
            "message": "Frontend not found. Please add index.html, styles.css, and script.js to the 'frontend' directory"
        }

# API Endpoints
@app.get("/health", tags=["System"], summary="Health check")
async def health_check():
    """
    Health check endpoint for load balancers and monitoring.

    Returns:
        - status: "healthy" or "degraded"
        - cuda_available: Whether CUDA/GPU is available
        - database: Database connection status
        - queue: Job queue status
        - uptime_seconds: Approximate uptime (if tracked)
    """
    health_status = "healthy"
    checks = {}

    # Check CUDA availability
    try:
        cuda_available = torch.cuda.is_available()
        gpu_count = torch.cuda.device_count() if cuda_available else 0
        checks["cuda"] = {
            "available": cuda_available,
            "gpu_count": gpu_count
        }
    except Exception as e:
        checks["cuda"] = {"available": False, "error": str(e)}
        health_status = "degraded"

    # Check database connectivity
    try:
        db_stats = await asyncio.to_thread(job_manager.get_stats)
        checks["database"] = {
            "connected": True,
            "total_jobs": db_stats.get("total_jobs", 0)
        }
    except Exception as e:
        checks["database"] = {"connected": False, "error": str(e)}
        health_status = "degraded"

    # Check job queue
    try:
        queue_stats = job_queue.get_queue_stats()
        checks["queue"] = {
            "running": True,
            "queued_jobs": queue_stats.get("queued", 0),
            "running_jobs": queue_stats.get("running", 0)
        }
    except Exception as e:
        checks["queue"] = {"running": False, "error": str(e)}
        health_status = "degraded"

    # Check disk space (warn if low)
    try:
        import psutil
        disk = psutil.disk_usage(str(settings.models_dir.parent))
        free_gb = disk.free / (1024**3)
        checks["disk"] = {
            "free_gb": round(free_gb, 2),
            "warning": free_gb < 10
        }
        if free_gb < 5:
            health_status = "degraded"
    except Exception as e:
        checks["disk"] = {"error": str(e)}

    return {
        "status": health_status,
        "version": __version__,
        "checks": checks
    }


@app.get("/api", tags=["System"], summary="API overview")
async def api_info():
    """Overview of the API with pointers to the most commonly used endpoints."""
    return {
        "name": "Merlina",
        "version": __version__,
        "description": "Magical Model Training Backend",
        "endpoints": {
            "POST /train": "Start a new training job",
            "GET /status/{job_id}": "Get job status",
            "GET /jobs": "List all jobs",
            "GET /version": "Get version information",
            "GET /health": "Health check for monitoring",
            "GET /docs": "Interactive API documentation (Swagger UI)",
            "GET /redoc": "API documentation (ReDoc)",
            "GET /openapi.json": "OpenAPI specification"
        }
    }

@app.get("/version", tags=["System"], summary="Version information")
async def get_version():
    """Get detailed version information"""
    return get_version_info()


@app.get("/env/secrets", tags=["System"], summary="Server-side secret availability")
async def get_env_secrets_status():
    """
    Report which secrets are configured on the server via .env or environment.

    Does NOT return the secret values — only booleans. The frontend uses this
    to show which tokens are already available server-side so users don't
    have to paste them into the UI.
    """
    return env_secret_status()


class HFNamespacesRequest(BaseModel):
    """Ask the Hub which namespaces a token may publish to."""
    hf_token: Optional[str] = Field(
        None,
        description="HuggingFace token. Falls back to HF_TOKEN in the server's .env."
    )

    @model_validator(mode="after")
    def _fill_hf_token_from_env(self):
        self.hf_token = resolve_hf_token(self.hf_token)
        return self


@app.post("/hf/namespaces", tags=["System"], summary="List HuggingFace namespaces for a token")
async def list_hf_namespaces(request: HFNamespacesRequest):
    """
    List the namespaces (the token owner's account plus every organization
    they belong to) that a HuggingFace token can publish models to.

    The UI uses this to offer an org picker at upload time — uploading with a
    bare model name silently targets the personal account, which is what makes
    org uploads 404.
    """
    from src.hf_namespaces import HFNamespaceError, list_namespaces

    try:
        return await asyncio.to_thread(list_namespaces, request.hf_token)
    except HFNamespaceError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.warning(f"Failed to list HuggingFace namespaces: {exc}")
        raise HTTPException(status_code=502, detail=f"Could not list namespaces: {exc}")


@app.get("/llama-cpp/status", tags=["System"], summary="llama.cpp availability")
async def get_llama_cpp_status():
    """
    Report whether llama.cpp is resolvable so the UI can enable/disable
    GGUF export controls without running the full preflight validator.

    Returns the resolution dict (binaries list, source, warnings). Never
    raises — a missing llama.cpp is not an error, just a disabled feature.
    """
    from src.llama_cpp_resolver import resolve_llama_cpp
    from src.gguf_exporter import SUPPORTED_QUANT_TYPES, DEFAULT_QUANT_TYPES

    resolution = resolve_llama_cpp().to_dict()
    resolution["supported_quant_types"] = list(SUPPORTED_QUANT_TYPES)
    resolution["default_quant_types"] = list(DEFAULT_QUANT_TYPES)
    return resolution


@app.get("/presets", tags=["Presets"], summary="List presets for all training modes")
async def list_presets():
    """List recommended presets for all training modes."""
    return get_all_presets()


@app.get("/presets/{training_mode}", tags=["Presets"], summary="Get preset for a training mode")
async def get_training_preset(training_mode: str):
    """Get recommended hyperparameters for a training mode.

    Returns paper-backed defaults for learning_rate, beta, epochs, etc.
    """
    preset = get_preset(training_mode)
    if preset is None:
        raise HTTPException(
            status_code=404,
            detail=f"No preset for training mode '{training_mode}'. "
                   f"Available: sft, orpo, dpo, simpo, cpo, ipo, kto"
        )
    return preset


@app.post("/validate", response_model=dict, tags=["Training"], summary="Validate a training configuration")
async def validate_training_config(config: TrainingConfig):
    """
    Validate training configuration before starting.
    Checks GPU, VRAM, disk space, model access, etc.
    """
    try:
        # Run validation in thread pool to avoid blocking when GPU is busy
        is_valid, results = await asyncio.wait_for(
            asyncio.to_thread(validate_config, config),
            timeout=30.0  # 30 second timeout
        )
        return {
            "valid": is_valid,
            "results": results
        }
    except asyncio.TimeoutError:
        logger.warning("Validation timed out - GPU may be busy with training")
        return {
            "valid": True,
            "results": {
                "valid": True,
                "warnings": ["Validation timed out - GPU busy with training. Some checks were skipped."],
                "errors": [],
                "checks": {"note": "Validation skipped due to timeout"}
            }
        }
    except Exception as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/remote/offers")
async def list_remote_gpu_offers(provider: str = "runpod"):
    """
    List rentable GPU types (with pricing) from a compute provider.
    Requires the provider's API key in server settings (e.g. RUNPOD_API_KEY).
    """
    from dataclasses import asdict
    from src.remote.providers import ProviderError, get_provider, provider_api_key

    try:
        prov = get_provider(provider, api_key=provider_api_key(settings, provider), settings=settings)
        offers = await asyncio.to_thread(prov.list_gpu_offers)
        return {"provider": provider, "offers": [asdict(o) for o in offers]}
    except ProviderError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/remote/plan")
async def preview_remote_plan(
    config: TrainingConfig,
    preview_rows: int = Query(
        0, ge=0, le=50,
        description="Tinker only: also render the first N dataset rows exactly as a run would "
                    "(model's HF tokenizer, same truncation) and return them under `preview`, "
                    "each as text segments marked trained / not trained, with token counts. "
                    "Loads the tokenizer and data locally; never calls Tinker."),
):
    """
    Preview the remote run plan for a config without provisioning anything:
    MoE-aware sizing, the instance the advisor would rent, estimated cost
    per hour, and where each pipeline stage (train/merge) would run.

    Uses live provider offers when an API key is configured, otherwise a
    static catalog (prices approximate).
    """
    from src.remote.plan import RemotePlanError, build_remote_plan
    from src.remote.providers import ProviderError, get_provider, provider_api_key

    if not (config.remote and config.remote.enabled):
        raise HTTPException(
            status_code=400,
            detail="Config has no remote execution enabled — set remote.enabled=true."
        )

    if config.remote.provider == "tinker":
        # Hosted API: nothing to size or rent. The plan is a pure dry run —
        # it never calls Tinker, even when TINKER_LIVE_ENABLED is set.
        from src.remote.providers.tinker import build_tinker_plan, preview_rendering
        try:
            plan = await asyncio.to_thread(build_tinker_plan, config, settings=settings)
        except ProviderError as e:
            raise HTTPException(status_code=400, detail=str(e))
        result = plan.to_dict()
        if preview_rows:
            # The plan stands on its own; a data problem is reported next to it.
            try:
                result["preview"] = await asyncio.to_thread(
                    preview_rendering, config, preview_rows, uploaded_datasets)
            except Exception as e:
                logger.warning(f"Tinker plan preview failed: {e}")
                result["preview"] = {"error": str(e), "rows": []}
        return result

    if preview_rows:
        raise HTTPException(status_code=400,
                            detail="preview_rows is only supported for remote.provider='tinker'.")

    offers = None
    cred = provider_api_key(settings, config.remote.provider)
    if cred:
        try:
            prov = get_provider(config.remote.provider, api_key=cred, settings=settings)
            offers = await asyncio.to_thread(prov.list_gpu_offers)
        except ProviderError as e:
            logger.warning(f"Could not fetch live GPU offers for plan preview: {e}")

    try:
        plan = await asyncio.to_thread(build_remote_plan, config, offers=offers)
        return plan.to_dict()
    except RemotePlanError as e:
        raise HTTPException(status_code=400, detail=str(e))


# ===== Remote inference sessions (vLLM on rented GPUs) =====
#
# Train remotely -> serve the adapter/merged model on a rented GPU behind an
# OpenAI-compatible API -> point an eval harness at base_url -> stop. Sessions
# persist in the jobs DB (their own table); the API key lives in memory only.

from src.remote.inference import RemoteInferenceRequest  # noqa: E402  (pydantic only)
from src.model_refs import ModelRefError, resolve_model_ref  # noqa: E402
from src.model_families import attach_chat_encoder  # noqa: E402
from src.remote.sessions import InferenceSessionStore  # noqa: E402

_inference_sessions = InferenceSessionStore(settings.database_path)
_PROCESS_STARTED_AT = datetime.now().timestamp()   # older sessions have no live controller


async def _live_gpu_offers(provider_name: str):
    """Live provider offers when credentials are configured; None falls back to the static catalog."""
    from src.remote.providers import ProviderError, get_provider, provider_api_key
    cred = provider_api_key(settings, provider_name)
    if not cred:
        return None
    try:
        prov = get_provider(provider_name, api_key=cred, settings=settings)
        return await asyncio.to_thread(prov.list_gpu_offers)
    except ProviderError as e:
        logger.warning(f"Could not fetch live GPU offers: {e}")
        return None


async def _plan_inference_session(request: RemoteInferenceRequest):
    from src.remote.inference import build_serve_plan
    from src.remote.lifecycle import RemoteLifecycle
    from src.remote.plan import RemotePlanError

    offers = await _live_gpu_offers(request.provider)
    try:
        return await asyncio.to_thread(
            build_serve_plan, request, offers=offers, job_manager=job_manager,
            lifecycle=RemoteLifecycle(job_manager.db_path), settings=settings,
        )
    except RemotePlanError as e:
        raise HTTPException(status_code=400, detail=str(e))


def _launch_inference_session(session_id: str, request: RemoteInferenceRequest, plan) -> None:
    """Drive a session on its own thread (sessions hold for hours, so they
    don't take a slot in the remote training queue)."""
    from src.remote.orchestrator import run_inference_remote
    threading.Thread(
        target=run_inference_remote,
        args=(session_id, request, _inference_sessions),
        kwargs={"plan": plan, "job_manager": job_manager},
        name=f"RemoteInference-{session_id}",
        daemon=True,
    ).start()


def _session_view(session, *, include_key: bool) -> dict:
    from src.remote.sessions import api_key_for
    data = session.to_public_dict()
    if include_key:
        key = None if session.is_terminal else api_key_for(session.session_id)
        data["api_key"] = key
        if session.base_url and key:
            data["openai"] = {
                "base_url": session.base_url,
                "model": session.served_model_name,
                "example": (f"curl {session.base_url}/chat/completions "
                            "-H \"Authorization: Bearer $API_KEY\" -H 'Content-Type: application/json' "
                            f"-d '{{\"model\": \"{session.served_model_name}\", "
                            "\"messages\": [{\"role\": \"user\", \"content\": \"Hello\"}]}'"),
            }
    return data


@app.get("/remote/inference/sources", tags=["Remote Inference"],
         summary="What a remote inference session can serve, besides HF repos")
async def remote_inference_sources():
    """Models pushed with ``merlina models push`` (``store_model``), and
    completed remote training jobs (``job_id``) with the artifacts they left
    in their store. ``store_error`` explains an unavailable model store."""
    from src.remote.artifacts import ArtifactStoreError, model_store
    from src.remote.inference import _job_artifacts
    from src.remote.lifecycle import RemoteLifecycle

    def _sources():
        store_models, store_error, store_tier = [], None, None
        try:
            store = model_store()
            store_tier = getattr(store, "tier", None)
            store_models = store.list_artifacts()
        except ArtifactStoreError as e:
            store_error = str(e)
        except Exception as e:
            store_error = f"Could not list models/ in the artifact store: {e}"
        lifecycle = RemoteLifecycle(job_manager.db_path)
        jobs = []
        for job in job_manager.list_jobs(status="completed", limit=200):
            cfg = job.config or {}
            if not (cfg.get("remote") or {}).get("enabled"):
                continue
            artifacts = [a for a in _job_artifacts(lifecycle, job.job_id)
                         if a in ("adapter", "merged")]
            if artifacts:
                jobs.append({"job_id": job.job_id, "output_name": cfg.get("output_name"),
                             "base_model": cfg.get("base_model"), "artifacts": artifacts,
                             "created_at": job.created_at})
        return {"store_models": store_models, "store_tier": store_tier,
                "store_error": store_error, "jobs": jobs}

    return await asyncio.to_thread(_sources)


class RemoteChatRequest(BaseModel):
    messages: List[Dict[str, Any]] = Field(..., min_length=1)
    max_tokens: int = Field(512, ge=1, le=8192)
    temperature: float = Field(0.7, ge=0, le=2)
    model: Optional[str] = Field(None, description="Served model name (default: the session's)")


@app.post("/remote/inference/{session_id}/chat", tags=["Remote Inference"],
          summary="Send one chat completion to a ready session")
async def chat_remote_inference(session_id: str, body: RemoteChatRequest):
    """A server-side hop to the session's OpenAI endpoint, so the web UI can
    try a model without the browser calling the rented instance (or holding
    its key). Non-streaming."""
    import urllib.error
    import urllib.request
    from src.remote.sessions import api_key_for

    session = await asyncio.to_thread(_inference_sessions.get, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Inference session {session_id} not found")
    key = api_key_for(session_id)
    if session.status != "ready" or not session.base_url or not key:
        raise HTTPException(status_code=409, detail=f"Session is {session.status}, not ready")
    payload = {"model": body.model or session.served_model_name, "messages": body.messages,
               "max_tokens": body.max_tokens, "temperature": body.temperature}

    def _call():
        req = urllib.request.Request(
            f"{session.base_url}/chat/completions", data=json.dumps(payload).encode(),
            # RunPod's proxy (Cloudflare) rejects urllib's default User-Agent
            # with error 1010, so name ourselves.
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                     "User-Agent": f"merlina/{__version__}"})
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            raise HTTPException(status_code=502, detail=f"Endpoint returned {e.code}: {detail}")
        except (urllib.error.URLError, TimeoutError) as e:
            raise HTTPException(status_code=502, detail=f"Endpoint unreachable: {e}")

    return await asyncio.to_thread(_call)


@app.post("/remote/inference/plan", tags=["Remote Inference"],
          summary="Dry-run a remote inference session (no provisioning)")
async def plan_remote_inference(request: RemoteInferenceRequest):
    """
    Size, price and time-box a remote inference session without renting
    anything: GPU type and count, tensor parallelism, $/hr, estimated VRAM
    (weights at real checkpoint size + KV cache + overhead), the effective
    deadline and the maximum total cost. Approve spend from this, then POST
    the same body to ``/remote/inference``.
    """
    plan = await _plan_inference_session(request)
    return plan.to_dict()


@app.post("/remote/inference", tags=["Remote Inference"],
          summary="Start a remote inference session")
async def start_remote_inference(request: RemoteInferenceRequest):
    """
    Rent a GPU instance and serve a model (HF repo, or a remote training
    job's adapter/merged artifact) with vLLM behind an OpenAI-compatible API.
    Poll ``GET /remote/inference/{session_id}`` until ``status == "ready"``
    for ``base_url`` and ``api_key``. The instance is always terminated on
    stop, idle timeout, ``max_runtime_hours`` or ``max_total_cost_usd``.
    """
    if not settings.runpod_api_key:
        raise HTTPException(status_code=400, detail="Remote inference needs RUNPOD_API_KEY in .env")
    active = await asyncio.to_thread(_inference_sessions.count_active)
    if active >= settings.remote_max_inference_sessions:
        raise HTTPException(
            status_code=409,
            detail=f"{active} inference session(s) already active "
                   f"(REMOTE_MAX_INFERENCE_SESSIONS={settings.remote_max_inference_sessions}); "
                   "stop one first.")
    plan = await _plan_inference_session(request)

    from src.remote.sessions import new_session_id
    session_id = new_session_id()
    await asyncio.to_thread(_inference_sessions.create, session_id, request.model_dump())
    await asyncio.to_thread(_inference_sessions.update, session_id, plan=plan.to_dict(),
                            served_model_name=plan.served_model_name)
    _launch_inference_session(session_id, request, plan)
    cost = (f"~${plan.sizing.est_cost_per_hr:.2f}/hr" if plan.sizing.est_cost_per_hr
            else "price unknown")
    return {
        "session_id": session_id,
        "status": "queued",
        "plan": plan.to_dict(),
        "message": (f"Summoning {plan.sizing.gpu_count}x {plan.sizing.gpu_type_id} ({cost}) to "
                    f"serve '{plan.served_model_name}'; it will be dismissed within "
                    f"{plan.effective_max_hours:g} h at the latest."),
    }


@app.get("/remote/inference", tags=["Remote Inference"], summary="List remote inference sessions")
async def list_remote_inference(limit: int = 100):
    """All sessions, newest first. Never includes API keys."""
    sessions = await asyncio.to_thread(_inference_sessions.list, max(1, min(limit, 1000)))
    return {"sessions": [_session_view(s, include_key=False) for s in sessions]}


@app.get("/remote/inference/{session_id}", tags=["Remote Inference"],
         summary="Get a remote inference session (base_url + api_key)")
async def get_remote_inference(session_id: str):
    """Session status. Once ``ready``: ``base_url`` (OpenAI-compatible, ends in
    ``/v1``), ``served_model_name`` and the session's ``api_key``."""
    session = await asyncio.to_thread(_inference_sessions.get, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Inference session {session_id} not found")
    return _session_view(session, include_key=True)


@app.post("/remote/inference/{session_id}/stop", tags=["Remote Inference"],
          summary="Stop a remote inference session")
async def stop_remote_inference(session_id: str):
    """Request a stop; the controller terminates the instance within one poll interval."""
    session = await asyncio.to_thread(_inference_sessions.get, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Inference session {session_id} not found")
    if not session.is_terminal:
        session = await asyncio.to_thread(_inference_sessions.request_stop, session_id)
    return _session_view(session, include_key=False)


@app.post("/estimate/vram", response_model=dict, tags=["Training"], summary="Estimate training VRAM for a configuration")
async def estimate_training_vram_endpoint(config: TrainingConfig):
    """
    Architecture-aware VRAM estimate for a training configuration.

    Reads the model's real config.json (local directory or HuggingFace Hub,
    cache-aware) and returns a per-component breakdown: weights, LoRA/optimizer
    states, activations, logits memory, reference model, and overhead. Does not
    require a GPU — the UI calls this before submitting a job.
    """
    from src.vram_estimator import estimate_vram, get_model_profile

    def _estimate():
        hf_token = config.hf_token or os.getenv("HF_TOKEN")
        profile = get_model_profile(config.base_model, hf_token=hf_token)
        if profile is None:
            return None
        return estimate_vram(
            profile,
            batch_size=config.batch_size,
            max_length=config.max_length,
            training_mode=config.training_mode,
            use_4bit=config.use_4bit,
            use_lora=config.use_lora,
            lora_r=config.lora_r,
            target_modules=config.target_modules,
            modules_to_save=config.modules_to_save,
            gradient_checkpointing=config.gradient_checkpointing,
            optimizer_type=config.optimizer_type,
            attn_implementation=config.attn_implementation,
            use_liger=config.use_liger,
        )

    try:
        estimate = await asyncio.wait_for(asyncio.to_thread(_estimate), timeout=20.0)
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="VRAM estimation timed out")
    except Exception as e:
        logger.error(f"VRAM estimation error: {e}")
        raise HTTPException(status_code=400, detail=str(e))

    if estimate is None:
        return {
            "available": False,
            "reason": (
                f"Could not determine the architecture of '{config.base_model}' "
                "(no readable config.json and no size in the name)."
            ),
        }

    result = estimate.to_dict()
    result["available"] = True

    # Include what the GPU can actually offer when one is present, so the UI
    # can show estimate-vs-capacity in the same place.
    try:
        if torch.cuda.is_available():
            result["gpu_total_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / (1024**3), 2
            )
    except Exception:
        pass

    return result


def _make_training_callback(event_loop):
    """Create a training callback that auto-selects single-process or DDP.

    Returns a callback suitable for JobQueue.submit().
    """
    def training_callback(job_id: str, config_dict: dict):
        # Imported here so the heavy training stack (grimoire, peft, etc.)
        # loads on the queue worker thread — importing it on the API event
        # loop would freeze every endpoint until the import finishes.
        from src.training_runner import run_training_sync, run_training_distributed, _get_distributed_gpu_count
        from pydantic import TypeAdapter
        config_obj = TypeAdapter(TrainingConfig).validate_python(config_dict)

        if config_obj.remote and config_obj.remote.enabled and config_obj.remote.provider == "tinker":
            # Hosted API, not an instance rental: its own runner, which stays
            # a dry run unless TINKER_LIVE_ENABLED is set.
            from src.remote.providers.tinker import run_training_tinker
            logger.info(f"Dispatching job {job_id} to Tinker")
            run_training_tinker(job_id, config_obj, job_manager, uploaded_datasets, event_loop)
            return

        if config_obj.remote and config_obj.remote.enabled:
            from src.remote.orchestrator import run_training_remote
            logger.info(f"Dispatching job {job_id} to remote execution "
                        f"(provider={config_obj.remote.provider})")
            run_training_remote(
                job_id, config_obj, job_manager, uploaded_datasets, event_loop
            )
            return

        strategy = config_obj.multi_gpu_strategy
        num_gpus = _get_distributed_gpu_count(config_obj)
        # Run training in a subprocess whenever a GPU is present, even for a
        # single GPU. The subprocess path (run_training_distributed ->
        # accelerate launch -> train_worker.py) isolates the heavy, GIL-holding
        # model-load + train loop from the API event loop, so /health, /status,
        # and /jobs/*/stop stay responsive *during* training. Running in-thread
        # (the old num_gpus > 1 gate) froze every endpoint for the whole run.
        # strategy == "single" is the escape hatch back to in-thread execution.
        use_subprocess = strategy != "single" and num_gpus >= 1

        if use_subprocess:
            if num_gpus > 1:
                mode = "FSDP" if strategy == "fsdp" else "DDP"
            else:
                mode = "single-GPU subprocess"
            logger.info(
                f"Using {mode} training with {num_gpus} GPU(s) "
                f"(strategy={strategy})"
            )
            run_training_distributed(
                job_id, config_obj, job_manager, uploaded_datasets, event_loop
            )
        else:
            run_training_sync(
                job_id, config_obj, job_manager, uploaded_datasets, event_loop
            )

    return training_callback


@app.post("/train", response_model=JobResponse, tags=["Training"], summary="Submit a training job")
async def create_training_job(config: TrainingConfig, priority: Optional[str] = "normal"):
    """
    Create and queue a training job.
    Runs pre-flight validation before queueing.

    Args:
        config: Training configuration
        priority: Job priority (low, normal, high) - default: normal
    """
    # Run pre-flight validation in a thread pool to avoid blocking when GPU is busy
    # This prevents timeouts when queuing jobs while training is running
    try:
        is_valid, validation_results = await asyncio.wait_for(
            asyncio.to_thread(validate_config, config),
            timeout=30.0  # 30 second timeout for validation
        )
    except asyncio.TimeoutError:
        # Validation timed out (likely GPU busy with training)
        # Allow queuing with a warning instead of blocking
        logger.warning("Validation timed out - GPU may be busy. Queueing job without full validation.")
        is_valid = True
        validation_results = {
            "valid": True,
            "warnings": ["Pre-flight validation skipped (timeout) - GPU busy with training"],
            "errors": []
        }

    if not is_valid:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Training configuration validation failed",
                "errors": validation_results.get("errors", []),
                "warnings": validation_results.get("warnings", [])
            }
        )

    # Parse priority
    priority_map = {
        "low": JobPriority.LOW,
        "normal": JobPriority.NORMAL,
        "high": JobPriority.HIGH
    }
    job_priority = priority_map.get(priority.lower(), JobPriority.NORMAL)

    # Get the current event loop for WebSocket updates
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    # Build the callback BEFORE creating the job record: everything that can
    # fail should fail while no job row exists yet, so the client never sees
    # a lost response for a job that was actually created. (The heavy
    # training-stack import happens inside the callback, on the queue worker
    # thread — never on this event loop.)
    training_callback = _make_training_callback(loop)

    # Create job in database
    job_id = _new_job_id()
    await asyncio.to_thread(job_manager.create_job, job_id, config.model_dump())

    # From this point the job exists server-side: any internal failure must
    # still produce a JSON body that names the job, never a broken response.
    try:
        # Submit job to queue (remote jobs have their own queue so they never
        # contend with local-GPU slots)
        is_remote = bool(config.remote and config.remote.enabled)
        target_queue = remote_job_queue if is_remote else job_queue
        position = target_queue.submit(
            job_id=job_id,
            config=config.model_dump(),
            callback=training_callback,
            priority=job_priority
        )
    except Exception as e:
        logger.error(f"Failed to queue job {job_id}: {e}", exc_info=True)
        try:
            await asyncio.to_thread(
                job_manager.update_job, job_id, status="failed", error=f"Failed to queue job: {e}"
            )
        except Exception:
            logger.exception(f"Could not mark job {job_id} as failed after queue error")
        raise HTTPException(
            status_code=500,
            detail={
                "message": f"Job {job_id} was created but could not be queued",
                "job_id": job_id,
                "error": str(e),
            }
        )

    # Return response with warnings if any. Position can be None if an idle
    # worker picked the job up before we read it — that means it started.
    queue_label = "remote queue" if is_remote else "queue"
    if position is None:
        message = f"Training spell cast! Job {job_id} started immediately."
    else:
        message = f"Training spell cast! Job {job_id} queued at position {position} ({queue_label})."
    if validation_results.get("warnings"):
        message += f" Note: {len(validation_results['warnings'])} warning(s) detected."

    return JobResponse(
        job_id=job_id,
        status="queued",
        message=message
    )

@app.get("/status/{job_id}", response_model=JobStatus, tags=["Training"], summary="Get training job status")
async def get_job_status(job_id: str):
    """Get status of a training job with queue information"""
    job = await asyncio.to_thread(job_manager.get_job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    # Get queue status
    queue_status = job_queue.get_status(job_id)

    return JobStatus(
        job_id=job_id,
        status=job.status,
        progress=job.progress,
        current_step=job.current_step,
        total_steps=job.total_steps,
        loss=job.loss,
        error=job.error,
        upload_error=job.upload_error,
        gguf_error=job.gguf_error,
        wandb_url=job.wandb_url,
        queue_position=queue_status.get("position"),
        queue_state=queue_status.get("state")
    )

@app.get("/jobs", tags=["Jobs"], summary="List all jobs")
async def list_jobs():
    """List all jobs"""
    jobs_list = await asyncio.to_thread(job_manager.list_jobs)
    return {
        job.job_id: {
            "status": job.status,
            "progress": job.progress,
            "name": (job.config or {}).get("output_name") or None,
            "upload_error": job.upload_error or None,
        }
        for job in jobs_list
    }


@app.get("/jobs/history", tags=["Jobs"], summary="Get paginated job history")
async def get_job_history(limit: int = 50, offset: int = 0, status: Optional[str] = None):
    """
    Get job history with pagination.
    Now persisted across server restarts!
    """
    jobs_list = await asyncio.to_thread(job_manager.list_jobs, status=status, limit=limit, offset=offset)
    return {
        "jobs": [
            {
                "job_id": job.job_id,
                "status": job.status,
                "progress": job.progress,
                "created_at": job.created_at,
                "updated_at": job.updated_at,
                "output_dir": job.output_dir,
                "error": job.error,
                "upload_error": job.upload_error,
                "gguf_error": job.gguf_error,
                "config_summary": {
                    "base_model": job.config.get("base_model", ""),
                    "output_name": job.config.get("output_name", ""),
                    "training_mode": job.config.get("training_mode", ""),
                } if job.config else None
            }
            for job in jobs_list
        ],
        "count": len(jobs_list)
    }


@app.get("/jobs/{job_id}/config", tags=["Jobs"], summary="Get a job's training configuration")
async def get_job_config(job_id: str):
    """
    Get the training configuration used for a specific job.
    Useful for reusing a previous job's config as a starting point for a new training run.
    """
    job = await asyncio.to_thread(job_manager.get_job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    # Credentials (hf_token, wandb_key) are stored with the job so retries
    # work, but must never travel back out over the API.
    return {
        "status": "success",
        "job_id": job_id,
        "config": strip_secrets(job.config) if job.config else job.config
    }


@app.get("/jobs/{job_id}/metrics", tags=["Jobs"], summary="Get a job's training metrics")
async def get_job_metrics(job_id: str):
    """Get detailed metrics for a job"""
    job = await asyncio.to_thread(job_manager.get_job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    metrics = await asyncio.to_thread(job_manager.get_metrics, job_id)
    return {
        "job_id": job_id,
        "metrics": metrics,
        "count": len(metrics)
    }


@app.post("/jobs/{job_id}/retry", response_model=JobResponse, tags=["Jobs"], summary="Retry a failed or stopped job")
async def retry_job(job_id: str, priority: Optional[str] = "normal"):
    """
    Retry a failed or stopped job with the same configuration.
    Creates a new job using the original job's config.
    """
    job = await asyncio.to_thread(job_manager.get_job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    if job.status not in ("failed", "stopped"):
        raise HTTPException(
            status_code=400,
            detail=f"Only failed or stopped jobs can be retried. Job is '{job.status}'."
        )

    if (job.config or {}).get("type") == "merge":
        raise HTTPException(status_code=400, detail="Merge jobs are resubmitted from the Merge page (POST /merge)")

    if not job.config:
        raise HTTPException(
            status_code=400,
            detail="Job has no stored configuration to retry."
        )

    # Re-submit using the stored config via the existing train endpoint logic
    from pydantic import TypeAdapter
    config = TypeAdapter(TrainingConfig).validate_python(job.config)

    # Parse priority
    priority_map = {
        "low": JobPriority.LOW,
        "normal": JobPriority.NORMAL,
        "high": JobPriority.HIGH
    }
    job_priority = priority_map.get(priority.lower(), JobPriority.NORMAL)

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    # As in /train: build the callback before the job record exists.
    training_callback = _make_training_callback(loop)

    # Create new job
    new_job_id = _new_job_id()
    await asyncio.to_thread(job_manager.create_job, new_job_id, config.model_dump())

    try:
        position = job_queue.submit(
            job_id=new_job_id,
            config=config.model_dump(),
            callback=training_callback,
            priority=job_priority
        )
    except Exception as e:
        logger.error(f"Failed to queue retry job {new_job_id}: {e}", exc_info=True)
        try:
            await asyncio.to_thread(
                job_manager.update_job, new_job_id, status="failed", error=f"Failed to queue job: {e}"
            )
        except Exception:
            logger.exception(f"Could not mark job {new_job_id} as failed after queue error")
        raise HTTPException(
            status_code=500,
            detail={
                "message": f"Job {new_job_id} was created but could not be queued",
                "job_id": new_job_id,
                "error": str(e),
            }
        )

    return JobResponse(
        job_id=new_job_id,
        status="queued",
        message=f"Retrying spell! New job {new_job_id} queued at position {position} (retry of {job_id})."
    )


def _dispatch_merge_gated(
    job_id: str,
    config,
    *,
    needs_merge: bool,
    merge,
    work,
    on_error,
    thread_name: str,
) -> Optional[int]:
    """
    Run ``work(merge_artifact)`` in a background thread, gating the RAM-heavy
    LoRA merge on a job-queue slot.

    The CPU bf16 merge holds ~2 bytes/param of system RAM (≈24 GB for a 12B
    model). Post-training merges run on the queue worker so they can't race
    the next job's startup for that memory (see ``_perform_sync_merge``);
    this helper gives on-demand merges (job re-upload, post-hoc upload and
    GGUF export) the same guarantee by submitting them to the job queue with
    HIGH priority. The slot is released as soon as the merge finishes —
    ``work`` (network upload, GGUF convert/quantize) runs in a plain
    background thread because it doesn't compete with training for RAM.

    Args:
        job_id: Job to run under (queue tracking + status updates).
        config: Stored config for the queue record.
        needs_merge: When False, ``work(None)`` is spawned immediately and
            no queue slot is taken.
        merge: Zero-arg callable returning a MergeArtifact. Runs on the
            queue worker thread.
        work: One-arg callable receiving the MergeArtifact (or None). Runs
            in a background thread.
        on_error: One-arg callable receiving the exception, for failures
            outside merge/work's own error handling.
        thread_name: Name for the background work thread.

    Returns:
        The queue position when the merge was queued, else None.
    """
    def _spawn(merge_artifact):
        def _thread_body():
            try:
                work(merge_artifact)
            except Exception as exc:
                on_error(exc)
        threading.Thread(target=_thread_body, name=thread_name, daemon=False).start()

    if not needs_merge:
        _spawn(None)
        return None

    def _queue_callback(_jid, _cfg):
        try:
            _spawn(merge())
        except Exception as exc:
            on_error(exc)

    return job_queue.submit(job_id, config, _queue_callback, JobPriority.HIGH)


class UploadJobRequest(BaseModel):
    hf_token: Optional[str] = Field(
        None,
        description="HuggingFace API token. Optional if HF_TOKEN is set in the server's .env"
    )
    output_name: Optional[str] = Field(None, description="Override repository name (defaults to original output_name)")
    hf_namespace: Optional[str] = Field(
        None,
        description="Namespace (org or username) to upload under. Send null "
                    "explicitly to publish to the token's own account; omit the "
                    "field to keep the namespace the job was trained with."
    )
    merge_lora_before_upload: bool = Field(True, description="Merge LoRA with base model before uploading")
    hf_hub_private: bool = Field(True, description="Make HuggingFace Hub repository private")

    @model_validator(mode="after")
    def _fill_hf_token_from_env(self):
        self.hf_token = resolve_hf_token(self.hf_token)
        if self.hf_namespace is not None:
            self.hf_namespace = _clean_hf_namespace(self.hf_namespace)
        return self


@app.post("/jobs/{job_id}/upload", response_model=JobResponse, tags=["Jobs"], summary="Upload a job's model to HuggingFace Hub")
async def upload_job(job_id: str, request: UploadJobRequest):
    """
    Upload or re-upload a completed/stopped job's model to HuggingFace Hub.
    The job must have saved model artifacts (output_dir must exist).
    """
    job = await asyncio.to_thread(job_manager.get_job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    # 'failed' is allowed because a run that died part-way usually leaves an intact periodic
    # checkpoint, and those GPU hours are worth recovering. The artifacts still have to exist —
    # the checks below reject a failure that never got as far as writing one.
    if job.status not in ("completed", "stopped", "failed"):
        raise HTTPException(
            status_code=400,
            detail=f"Only completed, stopped or failed jobs can be uploaded. Job is '{job.status}'."
        )

    if not job.output_dir:
        raise HTTPException(
            status_code=400,
            detail="Job has no saved model artifacts (output_dir is missing)."
        )

    output_dir = job.output_dir
    if not os.path.isdir(output_dir):
        raise HTTPException(
            status_code=400,
            detail=f"Model directory not found: {output_dir}. The model files may have been deleted."
        )

    # A failed run has no finalised model directory, only ``checkpoint-<step>`` subdirs holding
    # accelerate state dicts. Extract the newest one into a real PEFT adapter so the rest of the
    # upload path — which expects an adapter directory — works unchanged.
    if job.status == "failed":
        from src.checkpoint_rescue import extract_adapter, find_resumable_adapter

        ckpt = find_resumable_adapter(output_dir)
        if ckpt is None:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Job failed and no checkpoint containing LoRA weights was found under "
                    f"{output_dir}. Nothing to recover."
                ),
            )
        rescue_dir = os.path.join(output_dir, "rescued_adapter")
        try:
            from pydantic import TypeAdapter as _TA
            _cfg = _TA(TrainingConfig).validate_python(job.config) if job.config else None
            await asyncio.to_thread(extract_adapter, ckpt, rescue_dir, _cfg)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Could not extract an adapter from {ckpt}: {exc}",
            )
        logger.info("Recovered adapter from %s for failed job %s", ckpt, job_id)
        output_dir = rescue_dir

    if not job.config:
        raise HTTPException(
            status_code=400,
            detail="Job has no stored configuration."
        )

    # Build a config object with upload-relevant fields from the original config,
    # overridden by the request parameters
    from pydantic import TypeAdapter
    config = TypeAdapter(TrainingConfig).validate_python(job.config)

    # Apply upload overrides
    if not request.hf_token:
        raise HTTPException(
            status_code=400,
            detail="No HuggingFace token available. Provide hf_token in the request "
                   "or set HF_TOKEN in the server's .env file."
        )
    config.hf_token = request.hf_token
    config.merge_lora_before_upload = request.merge_lora_before_upload
    config.hf_hub_private = request.hf_hub_private
    if request.output_name:
        config.output_name = request.output_name
    # Distinguish "not specified" (keep the job's namespace) from an explicit
    # null (publish to the token's own account).
    if "hf_namespace" in request.model_fields_set:
        config.hf_namespace = request.hf_namespace

    training_mode = config.training_mode

    # Get event loop for WebSocket updates
    try:
        event_loop = asyncio.get_running_loop()
    except RuntimeError:
        event_loop = None

    # Clear any previous upload error before retrying
    await asyncio.to_thread(job_manager.update_job, job_id, upload_error="")

    # Diffusion jobs need the is_diffusion flag so the helper skips the
    # LLM merge path and the model card renders for diffusers.
    is_diffusion = (
        getattr(config, "model_type", "") == "diffusion"
        or training_mode.lower().startswith("diffusion_")
    )

    # _run_background_upload no longer merges on its own — it expects a
    # pre-merged artifact from _perform_sync_merge and otherwise falls back
    # to uploading the LoRA adapter only.
    needs_merge = (
        not is_diffusion
        and bool(config.use_lora)
        and config.merge_lora_before_upload
    )

    # Resolved lazily (may fetch the base model's config) and cached so the
    # merge and the upload agree on the answer.
    _vlm_cache: dict = {}

    def _is_vlm() -> bool:
        if "value" not in _vlm_cache:
            value = False
            if not is_diffusion:
                try:
                    value = _resolve_is_vlm(
                        getattr(config, "model_type", "auto") or "auto",
                        config.base_model,
                    )
                except Exception:
                    value = False
            _vlm_cache["value"] = value
        return _vlm_cache["value"]

    def _merge():
        # Imported on the worker thread — the heavy training stack must
        # never be imported on the API event loop.
        from src.training_runner import _perform_sync_merge
        return _perform_sync_merge(
            config, output_dir, job_id, job_manager,
            event_loop=event_loop,
            is_vlm=_is_vlm(),
            num_consumers=1,
        )

    def _upload(merge_artifact):
        from src.training_runner import _run_background_upload
        _run_background_upload(
            config, output_dir, training_mode, job_id, job_manager,
            event_loop, _is_vlm(),
            merge_artifact=merge_artifact,
            is_diffusion=is_diffusion,
        )

    def _on_error(exc):
        logger.error(f"Re-upload failed for job {job_id}: {exc}", exc_info=exc)
        # Training itself succeeded — keep the job completed, surface the
        # upload failure separately so the user can retry.
        job_manager.update_job(job_id, status="completed", upload_error=str(exc))

    position = _dispatch_merge_gated(
        job_id, job.config,
        needs_merge=needs_merge,
        merge=_merge,
        work=_upload,
        on_error=_on_error,
        thread_name=f"UploadThread-{job_id}",
    )

    if position is not None:
        logger.info(
            f"📤 Merge + upload queued for job {job_id} -> {config.output_name} "
            f"(position {position})"
        )
        return JobResponse(
            job_id=job_id,
            status="queued",
            message=(
                f"Upload queued at position {position} for {config.output_name}. "
                "The LoRA merge waits for a free training slot, then the merged "
                "model is pushed to HuggingFace Hub."
            )
        )

    logger.info(f"📤 Background upload started for job {job_id} -> {config.output_name}")

    return JobResponse(
        job_id=job_id,
        status="uploading",
        message=f"Upload started for {config.output_name}. Model is being pushed to HuggingFace Hub."
    )


@app.post("/jobs/{job_id}/stop", tags=["Jobs"], summary="Stop or cancel a job")
async def stop_job(job_id: str):
    """
    Cancel or stop a job.
    - For queued jobs: Removes from queue immediately
    - For running jobs: Graceful stop after current step
    """
    job = await asyncio.to_thread(job_manager.get_job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    # Queued: the queue drops it and records "cancelled" immediately.
    active_queue = _queue_holding(job_id)
    if active_queue is not None and active_queue.get_status(job_id).get("state") == "queued":
        if active_queue.cancel(job_id):
            logger.info(f"Job {job_id} cancelled from queue")
            return {
                "status": "success",
                "message": f"Job {job_id} removed from queue",
                "job_id": job_id,
                "was_queued": True
            }

    # Running: set the stop flag. Everything that executes a job polls it -
    # the in-thread trainer callback, the subprocess worker and its monitor
    # (which escalates SIGTERM -> SIGKILL), a re-attached monitor after an
    # API restart, and the remote orchestrator (which adds its own
    # provisioning/downloading/merging statuses).
    stoppable_statuses = [
        "training", "loading_model", "loading_dataset", "initializing",
        "saving", "stopping",
        "provisioning", "downloading", "merging",
    ]
    if active_queue is not None or job.status in stoppable_statuses:
        if await asyncio.to_thread(job_manager.request_stop, job_id):
            logger.info(f"Stop requested for running job {job_id}")
            return {
                "status": "success",
                "message": f"Stop request sent to job {job_id}. Training will stop after current step.",
                "job_id": job_id,
                "was_queued": False
            }

    # Job is not in a stoppable state
    return {
        "status": "warning",
        "message": f"Job {job_id} is in state '{job.status}' and cannot be stopped",
        "job_id": job_id
    }


@app.delete("/jobs/{job_id}", tags=["Jobs"], summary="Delete a job")
async def delete_job(job_id: str):
    """Delete a specific job and its metrics"""
    success = await asyncio.to_thread(job_manager.delete_job, job_id)
    if not success:
        raise HTTPException(status_code=404, detail="Job not found")

    # A deleted job must not still be waiting to run: drop its queue entry so
    # it stops showing up in queue listings and its config (which can hold an
    # HF token) is released. A worker that grabbed the entry first sees the
    # missing record and skips execution.
    removed_from_queue = job_queue.remove(job_id)
    if removed_from_queue:
        logger.info(f"Deleted job {job_id} was queued - removed from queue")

    return {
        "status": "success",
        "message": f"Job {job_id} deleted successfully",
        "job_id": job_id,
        "removed_from_queue": removed_from_queue
    }


@app.delete("/jobs", tags=["Jobs"], summary="Delete all jobs")
async def clear_all_jobs():
    """Delete all jobs and metrics"""
    count = await asyncio.to_thread(job_manager.clear_all_jobs)

    # Same reasoning as the single-job delete: every record is gone, so no
    # queued job can still run.
    removed_from_queue = job_queue.remove_all_queued()

    return {
        "status": "success",
        "message": f"Cleared all jobs ({count} jobs deleted)",
        "deleted_count": count,
        "removed_from_queue": removed_from_queue
    }


@app.websocket("/ws/{job_id}")
async def websocket_endpoint(websocket: WebSocket, job_id: str):
    """
    WebSocket endpoint for real-time training updates.
    Connect to receive live status updates, metrics, and progress.
    """
    await websocket_manager.connect(websocket, job_id)
    try:
        # Send initial status
        job = await asyncio.to_thread(job_manager.get_job, job_id)
        if job:
            await websocket.send_json({
                "type": "status_update",
                "job_id": job_id,
                "status": job.status,
                "progress": job.progress,
                "current_step": job.current_step,
                "total_steps": job.total_steps,
                "loss": job.loss,
                "eval_loss": job.eval_loss
            })

        # Keep connection alive and listen for messages
        while True:
            try:
                # Wait for any messages from client (heartbeat, etc.)
                await websocket.receive_text()
                # Echo back as heartbeat acknowledgment
                await websocket.send_json({"type": "heartbeat", "status": "ok"})
            except WebSocketDisconnect:
                break
    except Exception as e:
        logger.error(f"WebSocket error for job {job_id}: {e}")
    finally:
        await websocket_manager.disconnect(websocket, job_id)


@app.get("/stats", tags=["System"], summary="Database and system statistics")
async def get_stats():
    """Get database and system statistics"""
    return {
        "database": await asyncio.to_thread(job_manager.get_stats),
        "websockets": {
            "total_connections": websocket_manager.get_connection_count()
        },
        "queue": job_queue.get_queue_stats()
    }


def _job_status_map() -> dict:
    """Map ``job_id -> status`` for every job, for disk cleanup safety checks.

    The cleanup engine uses this to refuse to prune checkpoints belonging to a
    job that is still active (training / queued / loading).
    """
    return {j.job_id: j.status for j in job_manager.list_jobs(limit=100000)}


# Job statuses that are NOT terminal — their output model must be protected.
_ACTIVE_JOB_STATUSES = {
    "queued", "initializing", "loading_model", "loading_dataset", "training", "running",
}


def _protected_model_names() -> set:
    """Names of saved models that must not be deleted.

    A model is protected if it's the output of a still-running job or currently
    loaded in the inference server — deleting either would break live state.
    """
    protected = set()
    for j in job_manager.list_jobs(limit=100000):
        if j.status in _ACTIVE_JOB_STATUSES and j.output_dir:
            protected.add(os.path.basename(j.output_dir.rstrip("/")))
    try:
        with _inference_lock:
            loaded = _inference_state.get("model_name")
        if loaded:
            protected.add(os.path.basename(str(loaded).rstrip("/")))
    except Exception:  # noqa: BLE001 — inference state is best-effort here
        pass
    protected.discard("")
    return protected


@app.get("/disk/analysis", tags=["Disk & Cleanup"], summary="Analyze disk usage of results and models")
def disk_analysis(keep: int = 1):
    """Read-only breakdown of results/ and models/ disk usage.

    Sync endpoint on purpose: walking large results/models trees can take
    seconds to minutes, so it runs in the threadpool, not on the event loop.

    ``keep`` controls how many checkpoints per job are treated as keepers when
    computing the reclaimable estimate (default 1 = keep only the latest). Each
    saved model is annotated with ``protected`` (in use by a job or inference).
    """
    keep = max(1, keep)
    analysis = analyze_disk(
        Path(settings.results_dir),
        Path(settings.models_dir),
        _job_status_map(),
        keep=keep,
    )
    protected = _protected_model_names()
    for item in analysis.get("models", {}).get("items", []):
        item["protected"] = item["name"] in protected
    return analysis


class DiskCleanupRequest(BaseModel):
    keep: int = Field(1, ge=1, description="Keep the newest N checkpoints per job")
    purge_failed: bool = Field(False, description="Delete the entire results dir of FAILED jobs")
    apply: bool = Field(False, description="Actually delete (False = dry-run preview)")


@app.post("/disk/cleanup", tags=["Disk & Cleanup"], summary="Prune old checkpoints")
def disk_cleanup(req: DiskCleanupRequest):
    """Prune old checkpoints. Dry-run unless ``apply=true``.

    Sync endpoint on purpose — deleting multi-GB checkpoints must not block
    the event loop.

    Never touches active jobs. Returns the list of (would-be) deletions and the
    total bytes freed.
    """
    return run_cleanup(
        Path(settings.results_dir),
        _job_status_map(),
        keep=req.keep,
        purge_failed=req.purge_failed,
        apply=req.apply,
    )


@app.get("/disk/hf-cache", tags=["Disk & Cleanup"], summary="Scan the HuggingFace cache")
async def disk_hf_cache(stale_days: int = 90):
    """Read-only scan of the HuggingFace cache (~/.cache/huggingface/hub).

    This cache is shared across every HF tool on the machine, so it's analysis
    only — repos largest-first, with last-accessed dates and a stale flag for
    anything untouched in ``stale_days`` days.
    """
    return await asyncio.to_thread(analyze_hf_cache, max(1, stale_days))


class HFCacheDeleteRequest(BaseModel):
    repos: list[dict] = Field(default_factory=list,
                              description="Repos to delete, each {repo_id, repo_type}")
    apply: bool = Field(False, description="Actually delete (False = dry-run preview)")


@app.post("/disk/hf-cache/delete", tags=["Disk & Cleanup"], summary="Delete HuggingFace cache repos")
async def disk_hf_cache_delete(req: HFCacheDeleteRequest):
    """Delete selected HF cache repos via huggingface_hub. Dry-run unless apply.

    The caller picks repos explicitly — there is no automatic pruning, since
    Merlina can't know which models other tools still depend on.
    """
    return await asyncio.to_thread(delete_hf_repos, req.repos, req.apply)


class ModelDeleteRequest(BaseModel):
    names: list[str] = Field(default_factory=list, description="Model dir names under models/ to delete")
    apply: bool = Field(False, description="Actually delete (False = dry-run preview)")


@app.post("/disk/models/delete", tags=["Disk & Cleanup"], summary="Delete saved models")
def disk_models_delete(req: ModelDeleteRequest):
    """Delete saved models by name. Dry-run unless ``apply``.

    Sync endpoint on purpose — deleting multi-GB model dirs must not block
    the event loop.

    Refuses any model that is an active job's output or currently loaded for
    inference. Deletion is permanent for models that were never pushed to the
    Hub — the UI warns accordingly.
    """
    return delete_models(_models_root(), req.names, apply=req.apply,
                         protected=_protected_model_names())


def _models_root() -> Path:
    """Absolute path to the models directory."""
    md = settings.models_dir
    return md if md.is_absolute() else SCRIPT_DIR / md


def _loaded_gguf_path() -> Optional[str]:
    """Absolute path of the GGUF currently loaded for inference, if any."""
    try:
        with _inference_lock:
            return _inference_state.get("gguf_path")
    except Exception:  # noqa: BLE001
        return None


@app.get("/disk/artifacts", tags=["Disk & Cleanup"], summary="List derived artifacts (GGUF, W&B logs)")
async def disk_artifacts():
    """Read-only breakdown of derived artifacts: GGUF exports + W&B run logs."""
    wandb_dir = SCRIPT_DIR / "wandb"
    return await asyncio.to_thread(analyze_artifacts, _models_root(), wandb_dir, _loaded_gguf_path())


class GGUFDeleteRequest(BaseModel):
    files: list[dict] = Field(default_factory=list, description="GGUF files to delete, each {model, file}")
    apply: bool = Field(False, description="Actually delete (False = dry-run preview)")


@app.post("/disk/artifacts/gguf/delete", tags=["Disk & Cleanup"], summary="Delete GGUF exports")
def disk_gguf_delete(req: GGUFDeleteRequest):
    """Delete GGUF exports by {model, file}. Dry-run unless ``apply``.

    Sync endpoint on purpose — deleting multi-GB GGUF files must not block
    the event loop.

    GGUF is always regenerable from the saved model; refuses one that is
    currently loaded for inference.
    """
    return delete_gguf_files(_models_root(), req.files, apply=req.apply,
                             loaded_gguf=_loaded_gguf_path())


class WandbClearRequest(BaseModel):
    apply: bool = Field(False, description="Actually delete (False = dry-run preview)")


@app.post("/disk/artifacts/wandb/clear", tags=["Disk & Cleanup"], summary="Clear local W&B run logs")
def disk_wandb_clear(req: WandbClearRequest):
    """Delete local W&B run logs except the active run. Dry-run unless apply.

    Sync endpoint on purpose — log-dir deletion must not block the event loop.
    """
    return clear_wandb_runs(SCRIPT_DIR / "wandb", apply=req.apply)


# ── Storage tiers (object storage) ──────────────────────────────────────────
# Sync runs are background threads tracked in memory; one per
# (src tier, src bucket, dst tier, dst bucket).
_storage_jobs: dict[str, dict] = {}
_storage_active_pairs: dict[tuple, str] = {}
_storage_lock = threading.Lock()
_STORAGE_JOBS_KEEP = 50


def _storage_http(e: Exception) -> HTTPException:
    """Map a storage-layer exception to an HTTP error (no credentials are ever
    part of these messages)."""
    import storage_tiers
    if isinstance(e, (storage_tiers.StorageNotFound, FileNotFoundError)):
        return HTTPException(status_code=404, detail=str(e) or "Not found")
    if isinstance(e, storage_tiers.StorageTierError):
        return HTTPException(status_code=400, detail=str(e))
    if storage_tiers._is_access_denied(e):
        return HTTPException(status_code=403, detail="Access denied by the storage provider")
    return HTTPException(status_code=502, detail=f"Storage error: {type(e).__name__}: {e}")


def _storage_call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001 — mapped to a clean HTTP error
        raise _storage_http(e)


def _storage_tier_or_400(name: str, bucket: Optional[str] = None):
    import storage_tiers
    return _storage_call(lambda: storage_tiers.get_tier(name).with_bucket(bucket or None))


def _storage_busy(tier: str, bucket: str) -> Optional[str]:
    """Id of a running sync touching ``tier``/``bucket``, if any."""
    with _storage_lock:
        for (st_, sb, dt, db), jid in _storage_active_pairs.items():
            if (st_, sb) == (tier, bucket) or (dt, db) == (tier, bucket):
                return jid
    return None


@app.get("/storage/tiers", tags=["Storage"], summary="List object-storage tiers")
def storage_tiers_list(usage: bool = False):
    """Configured tiers with default bucket(s), endpoint host, privacy and
    whether an admin key is configured. Never returns credentials.
    ``usage=true`` also totals each tier's default bucket (lists every object)."""
    import storage_tiers
    out = []
    for tier in storage_tiers.get_tiers().values():
        d = tier.describe()
        if usage and tier.configured:
            try:
                d["usage"] = storage_tiers.du(tier)
            except Exception as e:  # noqa: BLE001 — report per tier, don't fail the list
                d["usage_error"] = f"{type(e).__name__}: {e}"
        out.append(d)
    return {"tiers": out}


@app.get("/storage/buckets", tags=["Storage"], summary="List buckets on a tier's endpoint")
def storage_buckets(tier: str):
    """Buckets visible to the tier's admin key (or normal key). When listing is
    denied, the configured bucket(s) are returned with ``ok=false`` and a
    ``hint`` naming the setting that would allow it."""
    import storage_tiers
    return _storage_call(storage_tiers.list_buckets, _storage_tier_or_400(tier))


@app.get("/storage/buckets/info", tags=["Storage"], summary="Bucket region, creation date and flags")
def storage_bucket_info(tier: str, bucket: str):
    import storage_tiers
    return _storage_call(storage_tiers.bucket_info, _storage_tier_or_400(tier), bucket)


class StorageBucketCreateRequest(BaseModel):
    model_config = {"extra": "forbid"}
    tier: str
    name: str = Field(..., description="New bucket name (S3 naming rules)")


@app.post("/storage/buckets", tags=["Storage"], summary="Create a bucket")
def storage_bucket_create(req: StorageBucketCreateRequest):
    """Uses the tier's admin key when configured. Returns ``ok=false`` with a
    message (and a ``hint``) when the name is invalid or the key may not."""
    import storage_tiers
    return _storage_call(storage_tiers.make_bucket, _storage_tier_or_400(req.tier), req.name)


class StorageBucketDeleteRequest(BaseModel):
    model_config = {"extra": "forbid"}
    tier: str
    name: str
    confirm_name: Optional[str] = Field(None, description="The bucket name, typed back")
    empty_first: bool = Field(False, description="Delete all objects first if not empty")
    dry_run: bool = Field(False, description="Only report object count and size")


@app.post("/storage/buckets/delete", tags=["Storage"], summary="Delete a bucket")
def storage_bucket_delete(req: StorageBucketDeleteRequest):
    """Refuses configured Merlina buckets. Requires ``confirm_name`` to equal
    the bucket name, and refuses a non-empty bucket unless ``empty_first``.
    ``dry_run`` returns the object count and size for the confirmation."""
    import storage_tiers
    t = _storage_tier_or_400(req.tier)
    if not req.dry_run:
        busy = _storage_busy(t.name, req.name)
        if busy:
            raise HTTPException(status_code=409, detail=f"A sync involving this bucket is running ({busy})")
    return _storage_call(storage_tiers.delete_bucket, t, req.name, confirm_name=req.confirm_name,
                         empty_first=req.empty_first, dry_run=req.dry_run)


@app.get("/storage/ls", tags=["Storage"], summary="List one level of a bucket")
def storage_ls(tier: str, prefix: str = "", bucket: Optional[str] = None, search: str = "",
               sort: Literal["name", "size", "mtime"] = "name",
               order: Literal["asc", "desc"] = "asc", offset: int = 0, limit: int = 200):
    """Delimiter-style listing (sub-prefixes + objects with size and mtime),
    filtered by ``search`` within this level, sorted and paginated."""
    import storage_tiers
    t = _storage_tier_or_400(tier, bucket)
    return _storage_call(storage_tiers.ls, t, prefix, search=search, sort=sort, order=order,
                         offset=offset, limit=limit)


@app.get("/storage/du", tags=["Storage"], summary="Object count and bytes under a prefix")
def storage_du(tier: str, prefix: str = "", bucket: Optional[str] = None):
    import storage_tiers
    return _storage_call(storage_tiers.du, _storage_tier_or_400(tier, bucket), prefix)


@app.get("/storage/object", tags=["Storage"], summary="Object details")
def storage_object(tier: str, key: str, bucket: Optional[str] = None):
    """Size, mtime, content type, ETag and user metadata (including the
    ``sha256`` written by sync)."""
    import storage_tiers
    return _storage_call(storage_tiers.object_info, _storage_tier_or_400(tier, bucket), key)


@app.get("/storage/preview", tags=["Storage"], summary="Inline preview of an object")
def storage_preview(tier: str, key: str, bucket: Optional[str] = None):
    """Text (first 256 KiB), safetensors header, or parquet schema + first
    rows — each read with range requests, never the whole object."""
    import storage_tiers
    return _storage_call(storage_tiers.preview, _storage_tier_or_400(tier, bucket), key)


@app.get("/storage/download", tags=["Storage"], summary="Download an object")
def storage_download(tier: str, key: str, bucket: Optional[str] = None):
    """Streams the object through the server in chunks. Always proxied (no
    presigned URLs): the private tier is LAN-only, and a presigned URL would
    hand the browser the key id."""
    from urllib.parse import quote
    from fastapi.responses import StreamingResponse
    import storage_tiers
    info, chunks = _storage_call(storage_tiers.open_download, _storage_tier_or_400(tier, bucket), key)
    fallback = "".join(c if c.isalnum() or c in "._-" else "_" for c in info["name"]) or "download"
    headers = {
        "Content-Disposition": f"attachment; filename=\"{fallback}\"; filename*=UTF-8''{quote(info['name'])}",
        "Content-Length": str(info["size"]),
    }
    return StreamingResponse(chunks, media_type=info.get("content_type") or "application/octet-stream",
                             headers=headers)


class StorageSyncRequest(BaseModel):
    # No allow_private here on purpose: the private guard has no API override.
    model_config = {"extra": "forbid"}

    src: str = Field(..., description="Source tier")
    dst: str = Field(..., description="Destination tier")
    src_bucket: Optional[str] = Field(None, description="Source bucket (default: the tier's)")
    dst_bucket: Optional[str] = Field(None, description="Destination bucket (default: the tier's)")
    prefix: str = Field("", description="Key prefix to sync ('' = whole bucket)")
    dry_run: bool = Field(True, description="Plan only (returned synchronously)")
    move: bool = Field(False, description="Delete sources after every copy is verified")
    verify: bool = Field(False, description="Hash objects to confirm identity")
    overwrite: bool = Field(False, description="Recopy even identical objects")


def _storage_run_sync(job_id: str, src, dst, req: StorageSyncRequest, pair: tuple, cancel):
    import storage_tiers
    job = _storage_jobs[job_id]

    def progress(p):
        with _storage_lock:
            job["progress"] = p

    try:
        res = storage_tiers.sync(src, dst, req.prefix, dry_run=False, move=req.move,
                                 verify=req.verify, overwrite=req.overwrite,
                                 progress_cb=progress, cancel=cancel)
        with _storage_lock:
            job["result"] = res.to_dict()
            job["state"] = ("cancelled" if cancel.is_set()
                            else "completed" if res.ok else "failed")
    except Exception as e:  # noqa: BLE001
        logger.exception("storage sync failed")
        with _storage_lock:
            job["state"] = "failed"
            job["error"] = f"{type(e).__name__}: {e}"
    finally:
        with _storage_lock:
            job["finished_at"] = datetime.now().isoformat()
            if _storage_active_pairs.get(pair) == job_id:
                del _storage_active_pairs[pair]


@app.post("/storage/sync", tags=["Storage"], summary="Plan or start a sync between tiers/buckets")
def storage_sync(req: StorageSyncRequest):
    """``dry_run`` (the default) returns the plan — to_copy / skipped / refused
    with byte totals — synchronously. A real run starts a background job and
    returns its id; poll ``GET /storage/sync/{id}``. Only one sync may run per
    source/destination bucket pair. Objects refused by the private guard (any
    bucket on a private tier -> any bucket on a shared tier) are reported and
    never copied; there is no override here."""
    import storage_tiers
    src = _storage_tier_or_400(req.src, req.src_bucket)
    dst = _storage_tier_or_400(req.dst, req.dst_bucket)
    if src.name == dst.name and src.bucket == dst.bucket:
        raise HTTPException(status_code=400, detail="Source and destination must differ (tier or bucket)")
    _storage_call(storage_tiers.norm_prefix, req.prefix)
    if req.dry_run:
        res = _storage_call(storage_tiers.sync, src, dst, req.prefix, dry_run=True, move=req.move,
                            verify=req.verify, overwrite=req.overwrite)
        return {"dry_run": True, "plan": res.to_dict()}

    import uuid
    pair = (src.name, src.bucket, dst.name, dst.bucket)
    with _storage_lock:
        running = _storage_active_pairs.get(pair)
        if running:
            raise HTTPException(status_code=409,
                                detail=f"A {src.name}:{src.bucket} -> {dst.name}:{dst.bucket} sync is already running ({running})")
        job_id = f"sync_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        cancel = threading.Event()
        _storage_jobs[job_id] = {
            "id": job_id, "state": "running", "src": src.name, "dst": dst.name,
            "src_bucket": src.bucket, "dst_bucket": dst.bucket,
            "prefix": req.prefix, "move": req.move, "verify": req.verify or req.move,
            "overwrite": req.overwrite, "started_at": datetime.now().isoformat(),
            "finished_at": None, "progress": {"phase": "planning"}, "result": None,
            "error": None, "_cancel": cancel,
        }
        _storage_active_pairs[pair] = job_id
        # Bound memory: drop the oldest finished jobs.
        finished = [k for k, v in _storage_jobs.items() if v["state"] != "running"]
        for k in finished[:-_STORAGE_JOBS_KEEP]:
            _storage_jobs.pop(k, None)
    threading.Thread(target=_storage_run_sync, args=(job_id, src, dst, req, pair, cancel),
                     name=f"storage-{job_id}", daemon=True).start()
    return {"dry_run": False, "id": job_id, "state": "running"}


def _storage_job_view(job: dict) -> dict:
    return {k: v for k, v in job.items() if not k.startswith("_")}


@app.get("/storage/sync", tags=["Storage"], summary="List recent sync jobs")
def storage_sync_list():
    with _storage_lock:
        return {"jobs": [_storage_job_view(j) for j in reversed(list(_storage_jobs.values()))]}


@app.get("/storage/sync/{job_id}", tags=["Storage"], summary="Get sync job progress")
def storage_sync_status(job_id: str):
    """State (running/completed/failed/cancelled), progress (phase, objects and
    bytes done/total, current key) and, once finished, the full result."""
    with _storage_lock:
        job = _storage_jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Unknown sync job")
        return _storage_job_view(job)


@app.post("/storage/sync/{job_id}/cancel", tags=["Storage"], summary="Cancel a running sync")
def storage_sync_cancel(job_id: str):
    """Stops after the current object; a partially-written multipart upload is
    abandoned, and a ``move`` deletes nothing."""
    with _storage_lock:
        job = _storage_jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Unknown sync job")
        if job["state"] == "running":
            job["_cancel"].set()
        return _storage_job_view(job)


class StorageDeleteRequest(BaseModel):
    tier: str
    bucket: Optional[str] = Field(None, description="Bucket (default: the tier's)")
    prefix: str = Field(..., description="Non-empty prefix; the whole bucket is refused")
    confirm: bool = Field(False, description="Must be true to delete")
    dry_run: bool = Field(False, description="Preview what would be deleted")


@app.post("/storage/delete", tags=["Storage"], summary="Delete every object under a prefix")
def storage_delete(req: StorageDeleteRequest):
    """Permanently deletes objects under ``prefix``. Requires ``confirm: true``
    (or ``dry_run: true`` for a preview). An empty prefix is always refused.
    Refused while a sync involving the bucket is running."""
    import storage_tiers
    t = _storage_tier_or_400(req.tier, req.bucket)
    if not req.dry_run:
        busy = _storage_busy(t.name, t.bucket)
        if busy:
            raise HTTPException(status_code=409,
                                detail=f"A sync involving '{t.name}:{t.bucket}' is running ({busy})")
    return _storage_call(storage_tiers.delete, t, req.prefix, confirm=req.confirm, dry_run=req.dry_run)


@app.get("/queue/status", tags=["Queue"], summary="Get queue status and statistics")
async def get_queue_status():
    """
    Get overall queue status and statistics.

    Returns information about:
    - Number of queued jobs
    - Number of running jobs
    - Available worker slots
    - Queue configuration
    """
    stats = job_queue.get_queue_stats()
    queued_jobs = job_queue.list_queued_jobs()
    running_jobs = job_queue.list_running_jobs()

    return {
        "stats": stats,
        "queued_jobs": queued_jobs,
        "running_jobs": running_jobs
    }


@app.get("/queue/jobs", tags=["Queue"], summary="List queued and running jobs")
async def list_queue_jobs():
    """
    List all jobs in the queue (queued and running).

    Returns detailed information about queue position and status.
    """
    return {
        "queued": job_queue.list_queued_jobs(),
        "running": job_queue.list_running_jobs()
    }


# GPU management endpoints
@app.get("/gpu/list", tags=["GPU"], summary="List all GPUs")
async def list_gpus():
    """
    List all available GPUs with detailed information.

    Returns information about each GPU including:
    - Index
    - Name
    - Memory (total, free, used)
    - Utilization
    - Temperature
    - Power usage
    - Compute capability
    """
    try:
        gpu_manager = get_gpu_manager()

        if not gpu_manager.is_cuda_available():
            return {
                "status": "no_cuda",
                "message": "CUDA is not available on this system",
                "gpus": []
            }

        gpus = gpu_manager.list_gpus()

        return {
            "status": "success",
            "gpus": [gpu.to_dict() for gpu in gpus],
            "count": len(gpus)
        }

    except Exception as e:
        logger.error(f"Failed to list GPUs: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/gpu/available", tags=["GPU"], summary="List GPUs with sufficient free memory")
async def get_available_gpus(min_free_memory_mb: int = 4000):
    """
    Get list of available GPUs with sufficient free memory.

    Args:
        min_free_memory_mb: Minimum free memory in MB (default: 4000)

    Returns:
        List of GPU indices that meet the memory requirement
    """
    try:
        gpu_manager = get_gpu_manager()

        if not gpu_manager.is_cuda_available():
            return {
                "status": "no_cuda",
                "available_gpus": [],
                "message": "CUDA is not available"
            }

        available = gpu_manager.get_available_gpus(min_free_memory_mb)

        return {
            "status": "success",
            "available_gpus": available,
            "count": len(available),
            "min_free_memory_mb": min_free_memory_mb
        }

    except Exception as e:
        logger.error(f"Failed to get available GPUs: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/gpu/recommended", tags=["GPU"], summary="Get the recommended GPU for training")
async def get_recommended_gpu():
    """
    Get the recommended GPU for training.
    Returns the GPU with the most free memory.
    """
    try:
        gpu_manager = get_gpu_manager()

        if not gpu_manager.is_cuda_available():
            raise HTTPException(status_code=404, detail="CUDA is not available")

        recommended = gpu_manager.get_recommended_gpu()

        if recommended is None:
            raise HTTPException(status_code=404, detail="No GPUs available")

        gpu = gpu_manager.get_gpu_info(recommended)

        return {
            "status": "success",
            "recommended_index": recommended,
            "gpu": gpu.to_dict()
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get recommended GPU: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/gpu/{index}", tags=["GPU"], summary="Get details for a specific GPU")
async def get_gpu_info(index: int):
    """
    Get detailed information about a specific GPU.

    Args:
        index: GPU index (0-based)
    """
    try:
        gpu_manager = get_gpu_manager()

        if not gpu_manager.is_cuda_available():
            raise HTTPException(status_code=404, detail="CUDA is not available")

        gpu = gpu_manager.get_gpu_info(index)

        if not gpu:
            raise HTTPException(status_code=404, detail=f"GPU {index} not found")

        return {
            "status": "success",
            "gpu": gpu.to_dict()
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get GPU info: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Dataset management endpoints


def _build_additional_loaders(config: DatasetConfig, hf_token=None):
    """
    Build the list of (loader, column_mapping, convert_messages_format) tuples
    for DatasetPipeline.additional_loaders from a DatasetConfig's
    additional_sources. Returns None when there are no extras, matching the
    pipeline's default.
    """
    if not config.additional_sources:
        return None
    extras = []
    for extra_source in config.additional_sources:
        extra_loader = create_loader_from_config(
            source_config=extra_source,
            uploaded_datasets=uploaded_datasets,
            hf_token=hf_token,
        )
        extras.append((
            extra_loader,
            extra_source.column_mapping,
            config.convert_messages_format,
        ))
    return extras


@app.post("/dataset/preview", tags=["Datasets"], summary="Preview raw dataset samples")
def preview_dataset(config: DatasetConfig, offset: int = 0, limit: int = 10):
    """Preview dataset without formatting.

    Sync endpoint on purpose: dataset loading can hit the network (HF Hub)
    and block for a long time, so FastAPI must run it in the threadpool
    instead of on the event loop.
    """
    try:
        # Create loader using factory
        try:
            loader = create_loader_from_config(
                source_config=config.source,
                uploaded_datasets=uploaded_datasets,
                hf_token=resolve_hf_token(None)
            )
        except LoaderCreationError as e:
            if "not found" in str(e):
                raise HTTPException(status_code=404, detail=str(e))
            raise HTTPException(status_code=400, detail=str(e))

        # Get formatter (just for pipeline, we'll preview raw)
        # For tokenizer format, we can't preview without a model, so use chatml as default
        formatter_type = config.format.format_type
        if formatter_type == 'tokenizer':
            logger.warning("Cannot preview with 'tokenizer' format without loading the model. Using 'chatml' for preview.")
            formatter_type = 'chatml'

        formatter = get_formatter(
            format_type=formatter_type,
            custom_templates=config.format.custom_templates,
            enable_thinking=config.format.enable_thinking,
            auto_detect_thinking=config.format.auto_detect_thinking,
            reasoning_effort=config.format.reasoning_effort,
        )

        # Create pipeline (includes any additional datasets the user added)
        pipeline = DatasetPipeline(
            loader=loader,
            formatter=formatter,
            column_mapping=config.column_mapping,
            test_size=config.test_size,
            max_samples=config.max_samples,
            training_mode=config.training_mode,
            convert_messages_format=config.convert_messages_format,
            system_prompt=config.system_prompt,
            system_prompt_mode=config.system_prompt_mode,
            additional_loaders=_build_additional_loaders(config, hf_token=resolve_hf_token(None)),
        )

        # Preview raw data with offset and limit
        samples, total_count = pipeline.preview(num_samples=limit, offset=offset)

        return {
            "status": "success",
            "samples": samples,
            "num_samples": len(samples),
            "total_count": total_count,
            "offset": offset,
            "limit": limit
        }

    except Exception as e:
        logger.error(f"Dataset preview failed: {e}")
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/dataset/preview-formatted", tags=["Datasets"], summary="Preview formatted dataset samples")
def preview_formatted_dataset(config: DatasetConfig, offset: int = 0, limit: int = 5):
    """Preview dataset with formatting applied.

    Sync endpoint on purpose — see preview_dataset.
    """
    try:
        # Create loader using factory
        try:
            loader = create_loader_from_config(
                source_config=config.source,
                uploaded_datasets=uploaded_datasets,
                hf_token=resolve_hf_token(None)
            )
        except LoaderCreationError as e:
            if "not found" in str(e):
                raise HTTPException(status_code=404, detail=str(e))
            raise HTTPException(status_code=400, detail=str(e))

        # Get formatter
        formatter_type = config.format.format_type

        # For tokenizer format, check if we have a cached tokenizer (thread-safe)
        if formatter_type == 'tokenizer':
            with _tokenizer_cache_lock:
                cached_tokenizer = tokenizer_cache.get(config.model_name) if config.model_name else None

            if cached_tokenizer is not None:
                # Use the cached tokenizer
                logger.info(f"Using cached tokenizer for preview: {config.model_name}")
                formatter = get_formatter(
                    format_type='tokenizer',
                    tokenizer=cached_tokenizer,
                    enable_thinking=config.format.enable_thinking,
                    auto_detect_thinking=config.format.auto_detect_thinking,
                    reasoning_effort=config.format.reasoning_effort,
                )
            elif config.model_name:
                # Load it rather than quietly previewing a different format. Silently substituting
                # chatml shows the user a preview that does not match what training will build,
                # and for a tool-calling dataset it fails outright, because rendering a tool call
                # needs the model's own template. Same cache the preload endpoint fills, so this
                # costs a download once and is free afterwards.
                logger.info(f"Loading tokenizer for preview: {config.model_name}")
                try:
                    model_path = resolve_model_ref(config.model_name)
                    loaded = attach_chat_encoder(
                        AutoTokenizer.from_pretrained(model_path, trust_remote_code=True), model_path)
                    with _tokenizer_cache_lock:
                        tokenizer_cache[config.model_name] = loaded
                    formatter = get_formatter(
                        format_type='tokenizer', tokenizer=loaded,
                        enable_thinking=config.format.enable_thinking,
                        auto_detect_thinking=config.format.auto_detect_thinking,
                        reasoning_effort=config.format.reasoning_effort,
                    )
                except Exception as exc:
                    logger.warning(
                        f"Could not load tokenizer for {config.model_name} ({exc}); "
                        "previewing with 'chatml' instead."
                    )
                    formatter_type = 'chatml'
                    formatter = get_formatter(
                        format_type=formatter_type,
                        custom_templates=config.format.custom_templates,
                        enable_thinking=config.format.enable_thinking,
                        auto_detect_thinking=config.format.auto_detect_thinking,
                        reasoning_effort=config.format.reasoning_effort,
                    )
            else:
                # No model to load one from -- the substitution is the only option left, but say
                # so plainly, since the preview will not match training.
                logger.warning(
                    "'tokenizer' format requested with no model_name; previewing with 'chatml'. "
                    "The preview will not match what training builds."
                )
                formatter_type = 'chatml'
                formatter = get_formatter(
                    format_type=formatter_type,
                    custom_templates=config.format.custom_templates,
                    enable_thinking=config.format.enable_thinking,
                    auto_detect_thinking=config.format.auto_detect_thinking,
                    reasoning_effort=config.format.reasoning_effort,
                )
        else:
            formatter = get_formatter(
                format_type=formatter_type,
                custom_templates=config.format.custom_templates,
                enable_thinking=config.format.enable_thinking,
                auto_detect_thinking=config.format.auto_detect_thinking,
            )

        # Create pipeline (includes any additional datasets the user added)
        pipeline = DatasetPipeline(
            loader=loader,
            formatter=formatter,
            column_mapping=config.column_mapping,
            test_size=config.test_size,
            max_samples=config.max_samples,
            training_mode=config.training_mode,
            convert_messages_format=config.convert_messages_format,
            system_prompt=config.system_prompt,
            system_prompt_mode=config.system_prompt_mode,
            additional_loaders=_build_additional_loaders(config, hf_token=resolve_hf_token(None)),
        )

        # Preview formatted data with offset and limit
        samples, total_count = pipeline.preview_formatted(num_samples=limit, offset=offset)

        return {
            "status": "success",
            "samples": samples,
            "num_samples": len(samples),
            "total_count": total_count,
            "offset": offset,
            "limit": limit
        }

    except Exception as e:
        logger.error(f"Dataset preview failed: {e}")
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/dataset/stats", tags=["Datasets"], summary="Compute dataset statistics")
def get_dataset_stats(config: DatasetConfig):
    """Compute dataset statistics: row count, avg lengths, token estimates, class balance.

    Sync endpoint on purpose — see preview_dataset.
    """
    try:
        try:
            loader = create_loader_from_config(
                source_config=config.source,
                uploaded_datasets=uploaded_datasets
            )
        except LoaderCreationError as e:
            if "not found" in str(e):
                raise HTTPException(status_code=404, detail=str(e))
            raise HTTPException(status_code=400, detail=str(e))

        formatter_type = config.format.format_type
        if formatter_type == 'tokenizer':
            formatter_type = 'chatml'

        formatter = get_formatter(
            format_type=formatter_type,
            custom_templates=config.format.custom_templates,
            enable_thinking=config.format.enable_thinking,
            auto_detect_thinking=config.format.auto_detect_thinking,
            reasoning_effort=config.format.reasoning_effort,
        )

        pipeline = DatasetPipeline(
            loader=loader,
            formatter=formatter,
            column_mapping=config.column_mapping,
            test_size=config.test_size,
            max_samples=config.max_samples,
            training_mode=config.training_mode,
            convert_messages_format=config.convert_messages_format,
            system_prompt=config.system_prompt,
            system_prompt_mode=config.system_prompt_mode,
            additional_loaders=_build_additional_loaders(config, hf_token=resolve_hf_token(None)),
        )

        stats = pipeline.compute_stats()
        return {"status": "success", **stats}

    except Exception as e:
        logger.error(f"Dataset stats failed: {e}")
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/dataset/columns", tags=["Datasets"], summary="Inspect dataset columns for mapping")
def get_dataset_columns(config: DatasetConfig):
    """
    Get column names and sample data from dataset for mapping.
    Returns available columns and a few sample rows.

    Sync endpoint on purpose — see preview_dataset.
    """
    try:
        # Create loader using factory
        try:
            loader = create_loader_from_config(
                source_config=config.source,
                uploaded_datasets=uploaded_datasets
            )
        except LoaderCreationError as e:
            if "not found" in str(e):
                raise HTTPException(status_code=404, detail=str(e))
            raise HTTPException(status_code=400, detail=str(e))

        # Load dataset
        logger.info("Loading dataset to inspect columns...")
        dataset = loader.load()

        # Get column names
        columns = dataset.column_names

        # Get a few sample rows
        num_samples = min(3, len(dataset))
        samples = [dict(row) for row in dataset.select(range(num_samples))]

        return {
            "status": "success",
            "columns": columns,
            "samples": samples,
            "total_rows": len(dataset)
        }

    except Exception as e:
        logger.error(f"Failed to get dataset columns: {e}")
        raise HTTPException(status_code=400, detail=str(e))


from fastapi import File, Form, UploadFile as FastAPIUploadFile

@app.post("/dataset/upload-file", tags=["Datasets"], summary="Upload a dataset file")
async def upload_dataset_file(file: FastAPIUploadFile = File(...)):
    """Upload a dataset file and return dataset ID"""
    try:
        # Read file content
        content = await file.read()

        # Generate dataset ID
        import hashlib

        dataset_id = f"upload_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{hashlib.md5(content).hexdigest()[:8]}"

        # Store in memory with metadata (in production, save to disk/S3)
        with _uploaded_datasets_lock:
            uploaded_datasets[dataset_id] = {
                "content": content,
                "filename": file.filename,
                "uploaded_at": datetime.now(),
                "size": len(content)
            }

        logger.info(f"Uploaded dataset: {file.filename} -> {dataset_id}")

        return {
            "status": "success",
            "dataset_id": dataset_id,
            "filename": file.filename,
            "size": len(content)
        }

    except Exception as e:
        logger.error(f"Dataset upload failed: {e}")
        raise HTTPException(status_code=400, detail=str(e))


class PromoteUploadRequest(BaseModel):
    name: str = Field(..., description="Dataset name in the internal store (swl://<name>)")
    private: bool = Field(False, description="Keep this dataset out of `datasets promote` to the external tier")


@app.post("/dataset/uploads/{dataset_id}/store", tags=["Datasets"],
          summary="Save an uploaded dataset into the internal store")
async def store_uploaded_dataset(dataset_id: str, request: PromoteUploadRequest):
    """Uploads live in server memory and expire; this writes one into the
    internal dataset store as ``swl://<name>@<rev>`` (rev = content hash), so
    it survives restarts and can be trained on by ``swl://`` address,
    including from remote runs."""
    from dataset_handlers.factory import get_store
    from dataset_handlers.internal_store import InternalStoreError
    from dataset_handlers.put import put_dataset

    with _uploaded_datasets_lock:
        entry = uploaded_datasets.get(dataset_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Upload {dataset_id} not found (it may have expired)")
    content = entry["content"] if isinstance(entry, dict) else entry[0]
    filename = entry["filename"] if isinstance(entry, dict) else entry[1]
    store = get_store("internal")
    if store is None:
        raise HTTPException(status_code=400, detail="The internal dataset store is not configured")

    def _put():
        import tempfile
        suffix = Path(filename or "data.jsonl").suffix or ".jsonl"
        with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
            tmp.write(content)
            tmp.flush()
            return put_dataset(store, tmp.name, request.name, private=request.private,
                               source={"uploaded_filename": Path(filename or "").name})
    try:
        name, rev, created = await asyncio.to_thread(_put)
    except InternalStoreError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"uri": f"swl://{name}@{rev}", "name": name, "rev": rev, "created": created}


@app.get("/dataset/uploads", tags=["Datasets"], summary="List uploaded datasets")
async def list_uploaded_datasets():
    """List all uploaded datasets with TTL information"""
    from datetime import timedelta

    now = datetime.now()
    datasets_list = []

    with _uploaded_datasets_lock:
        for dataset_id, entry in uploaded_datasets.items():
            # Handle both old and new format
            if isinstance(entry, dict):
                uploaded_at = entry.get("uploaded_at", now)
                expires_at = uploaded_at + timedelta(hours=UPLOAD_TTL_HOURS)
                ttl_remaining = max(0, (expires_at - now).total_seconds())

                datasets_list.append({
                    "dataset_id": dataset_id,
                    "filename": entry["filename"],
                    "size": entry["size"],
                    "uploaded_at": uploaded_at.isoformat(),
                    "expires_at": expires_at.isoformat(),
                    "ttl_remaining_seconds": int(ttl_remaining)
                })
            else:
                # Legacy tuple format
                content, filename = entry
                datasets_list.append({
                    "dataset_id": dataset_id,
                    "filename": filename,
                    "size": len(content),
                    "uploaded_at": None,
                    "expires_at": None,
                    "ttl_remaining_seconds": None
                })

    return {"datasets": datasets_list}


class DiffusionGenerateRequest(BaseModel):
    """Body for POST /diffusion/generate — the LoRA test playground."""
    base_model: str = Field(..., description="HF repo id or local path of the base diffusion model")
    lora_name: str = Field(..., description="Directory name under ./models/ that contains the trained LoRA")
    adapter: str = Field("qwen_image", description="Adapter family: qwen_image | qwen_edit | sdxl")
    prompt: str = Field(..., description="Text prompt")
    width: int = Field(1024, ge=256, le=2048)
    height: int = Field(1024, ge=256, le=2048)
    num_steps: int = Field(25, ge=4, le=100)
    guidance_scale: float = Field(4.0, ge=0.0, le=20.0)
    seed: int = Field(0, ge=0)


@app.get("/diffusion/loras", tags=["Diffusion"], summary="List trained diffusion LoRAs")
async def list_diffusion_loras():
    """List trained LoRAs under ./models/ that look like diffusers checkpoints
    (contain pytorch_lora_weights.safetensors). Powers the playground picker.
    """
    models_root = Path("./models")
    if not models_root.exists():
        return {"loras": []}
    loras = []
    for child in sorted(models_root.iterdir()):
        if not child.is_dir():
            continue
        weights = child / "pytorch_lora_weights.safetensors"
        if weights.exists():
            stat = weights.stat()
            loras.append({
                "name": child.name,
                "path": str(child.resolve()),
                "size_bytes": stat.st_size,
                "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
            })
    return {"loras": loras}


# Serializes /diffusion/generate. Generations used to be implicitly
# serialized by blocking the event loop; now that they run in the
# threadpool, this lock keeps concurrent requests from fighting for VRAM.
_diffusion_generate_lock = threading.Lock()


@app.post("/diffusion/generate", tags=["Diffusion"], summary="Generate an image with a trained LoRA")
def diffusion_generate(req: DiffusionGenerateRequest):
    """Run a one-off diffusion inference in a subprocess.

    Reuses ``scripts/generate_diffusion_samples.py`` with a single-prompt
    list so the same code path drives both post-training previews and the
    playground. Returns a URL to the generated PNG.

    Sync endpoint on purpose: the subprocess can run for up to 30 minutes,
    so FastAPI must run this in the threadpool, never on the event loop.
    """
    if not _diffusion_generate_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=409,
            detail="Another diffusion generation is already in progress",
        )
    try:
        return _diffusion_generate_locked(req)
    finally:
        _diffusion_generate_lock.release()


def _diffusion_generate_locked(req: DiffusionGenerateRequest):
    """Body of /diffusion/generate; caller holds ``_diffusion_generate_lock``."""
    import subprocess
    import sys
    import hashlib

    lora_dir = _resolve_model_dir(req.lora_name)
    rel_lora_name = lora_dir.relative_to(_resolve_models_dir().resolve()).as_posix()

    # Each request gets its own output dir under the LoRA so users can
    # browse history later via /model-files/<name>/playground/<id>/.
    req_id = f"play_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{hashlib.md5(req.prompt.encode()).hexdigest()[:6]}"
    out_dir = lora_dir / "playground" / req_id
    out_dir.mkdir(parents=True, exist_ok=True)

    script = Path(__file__).resolve().parent / "scripts" / "generate_diffusion_samples.py"
    if not script.exists():
        raise HTTPException(status_code=500, detail="sample generator script missing")

    cmd = [
        sys.executable, str(script),
        "--base-model", resolve_model_ref(req.base_model),
        "--lora-dir", str(lora_dir),
        "--out-dir", str(out_dir),
        "--adapter", req.adapter,
        "--prompts", json.dumps([req.prompt]),
        "--num-steps", str(req.num_steps),
        "--guidance-scale", str(req.guidance_scale),
        "--width", str(req.width),
        "--height", str(req.height),
        "--seed", str(req.seed or 42),
    ]
    logger.info(f"[playground] {' '.join(cmd)}")

    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30 * 60)
    if res.returncode != 0:
        logger.error(f"[playground] subprocess exit {res.returncode}: {res.stderr[-500:]}")
        raise HTTPException(
            status_code=500,
            detail=f"diffusion subprocess failed (exit {res.returncode}). Last stderr:\n{res.stderr[-500:]}",
        )

    image_url = f"/model-files/{rel_lora_name}/playground/{req_id}/sample_00.png"
    return {
        "status": "success",
        "image_url": image_url,
        "request_id": req_id,
        "prompt": req.prompt,
    }


@app.get("/dataset/preview-images", tags=["Datasets"], summary="Preview an image dataset")
async def preview_image_dataset(
    jsonl_path: str,
    limit: int = 24,
    offset: int = 0,
    image_column: Optional[str] = None,
    caption_column: Optional[str] = None,
):
    """Read N rows from an image-dataset JSONL and return thumbnails + captions.

    Image paths in the JSONL can be absolute or relative; relative paths
    are resolved against the JSONL's parent dir (same convention the
    diffusion runner uses). The returned ``image_url`` routes through
    ``/dataset/image-content`` so the same path-safety rules apply.

    Args:
        jsonl_path:     absolute path to the JSONL.
        limit:          how many rows to return (default 24, max 200).
        offset:         skip the first N rows for pagination.
        image_column:   override the image-bearing key. Default tries
                        'image' → 'chosen' → 'rejected' in order.
        caption_column: override the text-bearing key. Default tries
                        'prompt' then 'caption' (the VLM convention).
    """
    jsonl = Path(os.path.expanduser(jsonl_path)).resolve()
    if not jsonl.exists() or not jsonl.is_file():
        raise HTTPException(status_code=404, detail=f"JSONL not found: {jsonl}")
    limit = max(1, min(int(limit), 200))
    offset = max(0, int(offset))

    # Probe order: caller-specified column wins, otherwise fall back to
    # the conventional names (diffusion uses image/prompt, Artemis VLM
    # uses image/caption, DPO-shaped uses chosen/rejected).
    img_keys = [image_column] if image_column else ["image", "chosen", "rejected"]
    cap_keys = [caption_column] if caption_column else ["prompt", "caption"]

    rows_out = []
    total = 0
    try:
        with open(jsonl) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row_index = total
                total += 1
                if row_index < offset:
                    continue
                if len(rows_out) >= limit:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                img_field = next(
                    (k for k in img_keys if k in row and isinstance(row[k], str)),
                    None,
                )
                if img_field is None:
                    continue
                caption_field = next((k for k in cap_keys if k in row), None)
                raw_path = row[img_field]
                # Resolve relative paths against the JSONL's dir.
                p = Path(os.path.expanduser(raw_path))
                if not p.is_absolute():
                    p = (jsonl.parent / p).resolve()
                else:
                    p = p.resolve()
                rows_out.append({
                    "row_index":      row_index,
                    "prompt":         (row.get(caption_field) or "") if caption_field else "",
                    "image_path":     str(p),
                    "image_url":      (
                        f"/dataset/image-content?path={p}&jsonl_path={jsonl}"
                    ),
                    "image_field":    img_field,
                    "caption_field":  caption_field,
                })
    except OSError as e:
        raise HTTPException(status_code=400, detail=f"could not read JSONL: {e}")

    return {
        "jsonl_path":     str(jsonl),
        "image_column":   image_column,
        "caption_column": caption_column,
        "total":          total,
        "offset":         offset,
        "limit":          limit,
        "returned":       len(rows_out),
        "rows":           rows_out,
    }


@app.get("/dataset/image-content", tags=["Datasets"], summary="Fetch an image from an image dataset")
async def dataset_image_content(path: str, jsonl_path: str):
    """Serve a single image file from an image dataset.

    Path-safety: the requested ``path`` must resolve under the
    ``jsonl_path``'s parent directory. Stops the endpoint from being
    used as an arbitrary local-file reader.
    """
    requested = Path(os.path.expanduser(path)).resolve()
    jsonl = Path(os.path.expanduser(jsonl_path)).resolve()
    if not jsonl.exists():
        raise HTTPException(status_code=404, detail="jsonl_path does not exist")
    # Allow files under the JSONL's parent OR under ./uploads (uploaded datasets).
    allowed_roots = [jsonl.parent, Path("./uploads").resolve()]
    if not any(
        str(requested).startswith(str(root) + os.sep) or requested == root
        for root in allowed_roots
    ):
        raise HTTPException(
            status_code=403,
            detail=(
                f"path is outside the allowed roots ({[str(r) for r in allowed_roots]}); "
                "the dataset preview endpoint only serves images under the JSONL's "
                "directory or ./uploads/ to prevent arbitrary file access."
            ),
        )
    if not requested.exists() or not requested.is_file():
        raise HTTPException(status_code=404, detail=f"image not found: {requested}")

    # Heuristic content type — Image() in the manifest is open enough that we
    # don't need to be picky; rely on the extension for the MIME hint.
    ext = requested.suffix.lower().lstrip(".")
    media_type = {
        "png":  "image/png",
        "jpg":  "image/jpeg",
        "jpeg": "image/jpeg",
        "webp": "image/webp",
        "gif":  "image/gif",
        "bmp":  "image/bmp",
    }.get(ext, "application/octet-stream")
    return FileResponse(str(requested), media_type=media_type)


class SaveJsonlRow(BaseModel):
    row_index: int = Field(..., description="Original row index in the source JSONL")
    prompt:    str = Field(..., description="New caption / prompt text")


class SaveJsonlRequest(BaseModel):
    jsonl_path:    str               = Field(..., description="Path to the JSONL file being edited")
    edits:         list[SaveJsonlRow] = Field(default_factory=list,
                                              description="Caption edits (overwrites the caption_column field at each row_index)")
    deletes:       list[int]         = Field(default_factory=list,
                                             description="Row indices to drop from the JSONL")
    caption_column: Optional[str]    = Field(None, description="Column to write captions to (default 'prompt'; pass 'caption' for VLM-style datasets)")


@app.post("/dataset/save-jsonl", tags=["Datasets"], summary="Save edits to an image-dataset JSONL")
async def save_jsonl_edits(req: SaveJsonlRequest):
    """Apply caption edits + row deletions to an image-dataset JSONL.

    Rewrites the JSONL in place; preserves all non-edited fields per row.
    A `.bak` copy is written next to the file the first time it's edited
    so a misclick is recoverable.
    """
    import shutil
    jsonl = Path(os.path.expanduser(req.jsonl_path)).resolve()
    if not jsonl.exists() or not jsonl.is_file():
        raise HTTPException(status_code=404, detail=f"JSONL not found: {jsonl}")

    # First-edit backup
    backup = jsonl.with_suffix(jsonl.suffix + ".bak")
    if not backup.exists():
        shutil.copy2(jsonl, backup)
        logger.info(f"backup created: {backup}")

    edits_by_idx = {e.row_index: e.prompt for e in req.edits}
    deletes = set(req.deletes)
    # Caption column override — defaults to 'prompt' (diffusion convention);
    # pass 'caption' for VLM-style datasets so the edit writes to the column
    # the VLM runner actually reads.
    caption_field = req.caption_column or "prompt"

    new_rows: list[dict] = []
    total_in = 0
    kept = 0
    edited = 0
    with open(jsonl) as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            total_in += 1
            if i in deletes:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                # Keep malformed rows unchanged rather than silently dropping
                new_rows.append({"_raw": line})
                kept += 1
                continue
            if i in edits_by_idx:
                row[caption_field] = edits_by_idx[i]
                edited += 1
            new_rows.append(row)
            kept += 1

    # Atomic rewrite via .tmp then rename
    tmp = jsonl.with_suffix(jsonl.suffix + ".tmp")
    with open(tmp, "w") as f:
        for r in new_rows:
            if "_raw" in r and len(r) == 1:
                f.write(r["_raw"] + "\n")
            else:
                f.write(json.dumps(r) + "\n")
    tmp.replace(jsonl)

    logger.info(f"saved JSONL edits: {jsonl} (edited={edited} deleted={len(deletes)} kept={kept})")
    return {
        "status":  "success",
        "jsonl_path": str(jsonl),
        "backup":     str(backup),
        "total_before": total_in,
        "total_after":  kept,
        "edited":   edited,
        "deleted":  len(deletes),
    }


@app.get("/jobs/{job_id}/samples", tags=["Jobs"], summary="Get a diffusion job's sample images")
async def get_job_samples(job_id: str):
    """Return generated sample images for a diffusion training job.

    Diffusion runs write sample images under ``./models/<output_name>/samples/``:
      - Flat ``samples.json`` + ``sample_NN.png`` at the root: the final
        post-training batch.
      - ``samples/step-{N}/samples.json``: a snapshot taken mid-training at
        global step N (populated when mid_training_samples is enabled).

    Response:
      - ``samples``: the latest available batch (final if present, else
        the highest-step snapshot). Kept for back-compat with the
        post-training gallery.
      - ``steps``: every snapshot grouped by step, ordered oldest → newest,
        with the final batch (when present) appended as ``"final"``.
    """
    job = await asyncio.to_thread(job_manager.get_job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"job {job_id} not found")

    output_name = (job.config or {}).get("output_name")
    if not output_name:
        return {"samples": [], "steps": [], "reason": "no output_name in job config"}

    models_dir = _resolve_models_dir().resolve()
    model_dir = (models_dir / output_name).resolve()
    try:
        rel_output_name = model_dir.relative_to(models_dir).as_posix()
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid output_name: {output_name}")
    if model_dir == models_dir:
        raise HTTPException(status_code=400, detail=f"Invalid output_name: {output_name}")

    samples_dir = model_dir / "samples"
    if not samples_dir.exists():
        return {"samples": [], "steps": [],
                "reason": "no samples generated yet (job may still be running or wasn't a diffusion run)"}

    def _load_batch(batch_dir: Path, url_subpath: str) -> Optional[dict]:
        """Read a samples.json from batch_dir and resolve URLs against url_subpath."""
        manifest = batch_dir / "samples.json"
        if not manifest.exists():
            return None
        try:
            data = json.loads(manifest.read_text())
        except Exception:
            return None
        batch_root = batch_dir.resolve()
        items = []
        for prompt, fname in zip(data.get("prompts", []), data.get("files", [])):
            candidate = (batch_root / fname).resolve()
            try:
                rel_fname = candidate.relative_to(batch_root).as_posix()
            except ValueError:
                continue
            if candidate.is_file():
                items.append({
                    "prompt": prompt,
                    "url": f"/model-files/{rel_output_name}/samples/{url_subpath}{rel_fname}".replace("//", "/"),
                })
        return {
            "samples":     items,
            "adapter":     data.get("adapter"),
            "base_model":  data.get("base_model"),
            "lora_dir":    data.get("lora_dir"),
        }

    steps = []
    for step_dir in sorted(samples_dir.glob("step-*"),
                           key=lambda p: int(p.name.split("-", 1)[1]) if p.name.split("-", 1)[1].isdigit() else 0):
        if not step_dir.is_dir():
            continue
        try:
            step_num = int(step_dir.name.split("-", 1)[1])
        except (IndexError, ValueError):
            continue
        batch = _load_batch(step_dir, f"{step_dir.name}/")
        if batch and batch["samples"]:
            steps.append({"step": step_num, **batch})

    final_batch = _load_batch(samples_dir, "")
    if final_batch and final_batch["samples"]:
        steps.append({"step": "final", **final_batch})

    latest = steps[-1] if steps else {"samples": []}

    return {
        "samples":      latest.get("samples", []),
        "adapter":      latest.get("adapter"),
        "base_model":   latest.get("base_model"),
        "lora_dir":     latest.get("lora_dir"),
        "output_name":  output_name,
        "steps":        steps,
    }


@app.post("/dataset/upload-images", tags=["Datasets"], summary="Upload an image dataset")
async def upload_image_dataset(
    files: list[FastAPIUploadFile] = File(...),
    captions: str = Form("{}"),
):
    """Upload a folder of images + their captions for diffusion training.

    Materializes the upload to disk and writes a JSONL with ``{prompt, image}``
    rows that the diffusion training runner can consume directly via
    ``dataset_jsonl_path``.

    Body:
        files     — multipart: one or more image files
        captions  — multipart Form: JSON string {filename: caption}; any
                    file without a caption defaults to the filename stem.

    Returns:
        {jsonl_path, image_count, batch_id, preview: [{filename, caption, url}]}
    """
    import hashlib

    try:
        caption_map = json.loads(captions) if captions else {}
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=400, detail=f"captions must be JSON: {e}")

    if not files:
        raise HTTPException(status_code=400, detail="no files uploaded")

    batch_id = f"images_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{hashlib.md5(str(len(files)).encode()).hexdigest()[:6]}"
    base_dir = Path("./uploads") / batch_id
    images_dir = base_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    preview = []
    for f in files:
        # Sanitize filename — strip path components users might've smuggled in
        safe_name = Path(f.filename).name
        if not safe_name:
            continue
        target = images_dir / safe_name
        content = await f.read()
        target.write_bytes(content)
        caption = caption_map.get(f.filename, "") or caption_map.get(safe_name, "")
        if not caption:
            caption = Path(safe_name).stem.replace("_", " ").replace("-", " ")
        rows.append({"image": str(target.resolve()), "prompt": caption})
        preview.append({
            "filename": safe_name,
            "caption": caption,
            "url": f"/uploads/{batch_id}/images/{safe_name}",
        })

    jsonl_path = base_dir / "train.jsonl"
    with open(jsonl_path, "w") as jf:
        for r in rows:
            jf.write(json.dumps(r) + "\n")

    logger.info(f"Image dataset upload: batch={batch_id} count={len(rows)} → {jsonl_path}")

    return {
        "status": "success",
        "batch_id": batch_id,
        "jsonl_path": str(jsonl_path.resolve()),
        "image_count": len(rows),
        "preview": preview[:48],  # first 48 thumbnails are enough for the UI
    }


@app.post("/dataset/cleanup", tags=["Datasets"], summary="Clean up expired uploaded datasets")
async def cleanup_expired_uploads():
    """
    Clean up expired uploaded datasets based on TTL.
    Removes datasets older than UPLOAD_TTL_HOURS (default: 24 hours).
    """
    from datetime import timedelta

    now = datetime.now()
    expired_ids = []
    freed_bytes = 0

    with _uploaded_datasets_lock:
        for dataset_id, entry in list(uploaded_datasets.items()):
            if isinstance(entry, dict):
                uploaded_at = entry.get("uploaded_at")
                if uploaded_at:
                    age = now - uploaded_at
                    if age > timedelta(hours=UPLOAD_TTL_HOURS):
                        expired_ids.append(dataset_id)
                        freed_bytes += entry.get("size", 0)

        # Remove expired datasets
        for dataset_id in expired_ids:
            del uploaded_datasets[dataset_id]
            logger.info(f"Cleaned up expired upload: {dataset_id}")

    return {
        "status": "success",
        "cleaned_count": len(expired_ids),
        "cleaned_ids": expired_ids,
        "freed_bytes": freed_bytes,
        "freed_mb": round(freed_bytes / (1024 * 1024), 2)
    }


@app.delete("/dataset/uploads/{dataset_id}", tags=["Datasets"], summary="Delete an uploaded dataset")
async def delete_uploaded_dataset(dataset_id: str):
    """Delete a specific uploaded dataset"""
    with _uploaded_datasets_lock:
        if dataset_id not in uploaded_datasets:
            raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found")

        entry = uploaded_datasets[dataset_id]
        size = entry.get("size", 0) if isinstance(entry, dict) else len(entry[0])
        del uploaded_datasets[dataset_id]

    logger.info(f"Deleted uploaded dataset: {dataset_id}")
    return {
        "status": "success",
        "message": f"Dataset '{dataset_id}' deleted",
        "freed_bytes": size
    }


def _cleanup_failed_job_artifacts_sync(max_age_hours: int) -> dict:
    """Blocking implementation of /cleanup/artifacts — DB reads plus a
    directory walk + rmtree per job, run off the event loop via to_thread."""
    import shutil
    from datetime import timedelta

    cleaned_dirs = []
    freed_bytes = 0
    errors = []

    # Get failed/stopped jobs older than max_age
    cutoff = datetime.now() - timedelta(hours=max_age_hours)

    failed_jobs = job_manager.list_jobs(status="failed", limit=1000)
    stopped_jobs = job_manager.list_jobs(status="stopped", limit=1000)

    for job in failed_jobs + stopped_jobs:
        try:
            # Parse job creation time
            if job.created_at:
                job_time = datetime.fromisoformat(job.created_at.replace('Z', '+00:00').replace('+00:00', ''))
                if job_time > cutoff:
                    continue  # Skip recent jobs

            # Check for results directory
            results_dir = Path(f"./results/{job.job_id}")
            if results_dir.exists():
                dir_size = sum(f.stat().st_size for f in results_dir.rglob('*') if f.is_file())
                shutil.rmtree(results_dir)
                cleaned_dirs.append(str(results_dir))
                freed_bytes += dir_size
                logger.info(f"Cleaned up results directory: {results_dir}")

        except Exception as e:
            errors.append(f"Error cleaning {job.job_id}: {str(e)}")
            logger.warning(f"Failed to clean up job {job.job_id}: {e}")

    return {
        "status": "success",
        "cleaned_directories": cleaned_dirs,
        "cleaned_count": len(cleaned_dirs),
        "freed_bytes": freed_bytes,
        "freed_mb": round(freed_bytes / (1024 * 1024), 2),
        "errors": errors if errors else None
    }


@app.post("/cleanup/artifacts", tags=["Disk & Cleanup"], summary="Clean up artifacts from failed jobs")
async def cleanup_failed_job_artifacts(max_age_hours: int = 72):
    """
    Clean up training artifacts from failed jobs.

    Args:
        max_age_hours: Delete artifacts from failed jobs older than this (default: 72 hours)

    This removes:
    - Results directories for failed/stopped jobs
    - Incomplete model checkpoints
    """
    return await asyncio.to_thread(_cleanup_failed_job_artifacts_sync, max_age_hours)


def _get_cleanup_status_sync() -> dict:
    """Blocking implementation of /cleanup/status — DB reads plus a directory
    walk per failed/stopped job, run off the event loop via to_thread."""
    from datetime import timedelta

    now = datetime.now()

    # Check expired uploads
    expired_uploads = []
    with _uploaded_datasets_lock:
        for dataset_id, entry in uploaded_datasets.items():
            if isinstance(entry, dict):
                uploaded_at = entry.get("uploaded_at")
                if uploaded_at:
                    age = now - uploaded_at
                    if age > timedelta(hours=UPLOAD_TTL_HOURS):
                        expired_uploads.append({
                            "dataset_id": dataset_id,
                            "filename": entry["filename"],
                            "size": entry["size"],
                            "age_hours": round(age.total_seconds() / 3600, 1)
                        })

    # Check failed job artifacts
    failed_jobs = job_manager.list_jobs(status="failed", limit=100)
    stopped_jobs = job_manager.list_jobs(status="stopped", limit=100)

    cleanable_artifacts = []
    for job in failed_jobs + stopped_jobs:
        results_dir = Path(f"./results/{job.job_id}")
        if results_dir.exists():
            try:
                dir_size = sum(f.stat().st_size for f in results_dir.rglob('*') if f.is_file())
                cleanable_artifacts.append({
                    "job_id": job.job_id,
                    "status": job.status,
                    "path": str(results_dir),
                    "size_mb": round(dir_size / (1024 * 1024), 2)
                })
            except Exception:
                pass

    return {
        "expired_uploads": {
            "count": len(expired_uploads),
            "items": expired_uploads,
            "total_bytes": sum(u["size"] for u in expired_uploads)
        },
        "failed_job_artifacts": {
            "count": len(cleanable_artifacts),
            "items": cleanable_artifacts,
            "total_mb": sum(a["size_mb"] for a in cleanable_artifacts)
        }
    }


@app.get("/cleanup/status", tags=["Disk & Cleanup"], summary="Get cleanable resource summary")
async def get_cleanup_status():
    """
    Get information about cleanable resources.
    Shows expired uploads and failed job artifacts that can be cleaned.
    """
    return await asyncio.to_thread(_get_cleanup_status_sync)


# ===== Config Management Endpoints =====

class SaveConfigRequest(BaseModel):
    """Request to save a training configuration"""
    name: str = Field(..., description="Name for the configuration")
    config: dict = Field(..., description="Training configuration to save")
    description: str = Field("", description="Optional description of the configuration")
    tags: list[str] = Field(default_factory=list, description="Optional tags for categorization")
    validate_schema: bool = Field(
        True,
        description=(
            "Validate the config against the TrainingConfig Pydantic model "
            "before saving. Catches typo'd field names and produces a "
            "normalized payload that's safe to import on any Merlina "
            "instance running the same major version."
        ),
    )


@app.post("/configs/save", tags=["Configs"], summary="Save a training configuration")
async def save_config(request: SaveConfigRequest):
    """
    Save a training configuration for later reuse.

    The configuration is saved as a JSON file in data/configs/ directory.
    By default the payload is validated against ``TrainingConfig`` so the
    saved file is importable by any Merlina instance — fields are
    normalized, defaults filled in, and credentials stripped.
    """
    try:
        filepath = config_manager.save_config(
            name=request.name,
            config=request.config,
            description=request.description,
            tags=request.tags,
            validate=request.validate_schema,
        )

        logger.info(f"Saved configuration: {request.name}")

        return {
            "status": "success",
            "message": f"Configuration '{request.name}' saved successfully",
            "filepath": filepath
        }

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Failed to save configuration: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to save configuration: {str(e)}")


@app.get("/configs/list", tags=["Configs"], summary="List saved configurations")
async def list_configs(tag: Optional[str] = None):
    """
    List all saved training configurations.

    Args:
        tag: Optional tag to filter configurations
    """
    try:
        configs = config_manager.list_configs(tag=tag)
        return {
            "status": "success",
            "configs": configs,
            "count": len(configs)
        }

    except Exception as e:
        logger.error(f"Failed to list configurations: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to list configurations: {str(e)}")


@app.get("/configs/{name}", tags=["Configs"], summary="Load a saved configuration")
async def get_config(name: str, include_metadata: bool = False):
    """
    Load a saved training configuration.

    Args:
        name: Name of the configuration to load
        include_metadata: If True, include metadata in response (default: False)
    """
    try:
        if include_metadata:
            config = config_manager.load_config(name)
        else:
            config = config_manager.get_config_without_metadata(name)

        return {
            "status": "success",
            "config": config
        }

    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Configuration '{name}' not found")
    except Exception as e:
        logger.error(f"Failed to load configuration: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to load configuration: {str(e)}")


@app.delete("/configs/{name}", tags=["Configs"], summary="Delete a saved configuration")
async def delete_config(name: str):
    """
    Delete a saved training configuration.

    Args:
        name: Name of the configuration to delete
    """
    try:
        deleted = config_manager.delete_config(name)

        if deleted:
            logger.info(f"Deleted configuration: {name}")
            return {
                "status": "success",
                "message": f"Configuration '{name}' deleted successfully"
            }
        else:
            raise HTTPException(status_code=404, detail=f"Configuration '{name}' not found")

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete configuration: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to delete configuration: {str(e)}")


class ExportConfigRequest(BaseModel):
    """Request to export a configuration"""
    name: str = Field(..., description="Name of the configuration to export")
    output_path: str = Field(..., description="Path to export the configuration to")


@app.post("/configs/export", tags=["Configs"], summary="Export a configuration to a file")
async def export_config(request: ExportConfigRequest):
    """
    Export a configuration to a specific file path.
    """
    try:
        filepath = config_manager.export_config(request.name, request.output_path)

        logger.info(f"Exported configuration '{request.name}' to {filepath}")

        return {
            "status": "success",
            "message": f"Configuration exported to {filepath}",
            "filepath": filepath
        }

    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Configuration '{request.name}' not found")
    except Exception as e:
        logger.error(f"Failed to export configuration: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to export configuration: {str(e)}")


class ImportConfigRequest(BaseModel):
    """Request to import a configuration"""
    filepath: str = Field(..., description="Path to the configuration file to import")
    name: Optional[str] = Field(None, description="Optional name for the imported config")


@app.post("/configs/import", tags=["Configs"], summary="Import a configuration from a file")
async def import_config(request: ImportConfigRequest):
    """
    Import a configuration from an external file.
    """
    try:
        if not Path(request.filepath).exists():
            raise HTTPException(status_code=404, detail=f"File not found: {request.filepath}")

        saved_path = config_manager.import_config(request.filepath, request.name)

        logger.info(f"Imported configuration from {request.filepath}")

        return {
            "status": "success",
            "message": "Configuration imported successfully",
            "filepath": saved_path
        }

    except HTTPException:
        raise
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Failed to import configuration: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to import configuration: {str(e)}")


@app.post("/configs/decode-image", tags=["Configs"], summary="Decode a config from a Merlina config image")
async def decode_config_image(file: FastAPIUploadFile = File(...)):
    """
    Decode a training config from a Merlina config image (merlina_config.png).

    Reads the config envelope from the PNG's tEXt metadata (lossless), or
    falls back to decoding the embedded QR code. Returns the envelope under
    ``config`` so the frontend can drop it straight into the form — same
    shape as ``GET /configs/{name}``.
    """
    try:
        content = await file.read()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not read uploaded file: {e}")

    from src.config_image import extract_config_envelope_from_png

    envelope = extract_config_envelope_from_png(content)
    if not envelope:
        raise HTTPException(
            status_code=422,
            detail=(
                "No Merlina training config found in this image. Make sure it's "
                "a merlina_config.png (the config lives in the PNG metadata or "
                "the QR code)."
            ),
        )

    name = ""
    meta = envelope.get("_metadata") if isinstance(envelope, dict) else None
    if isinstance(meta, dict):
        name = meta.get("name") or ""

    logger.info(f"Decoded training config from image '{file.filename}' (name: {name or 'n/a'})")
    return {"status": "success", "config": envelope, "name": name}


class DecodeConfigTextRequest(BaseModel):
    """Request to decode a pasted Merlina config code"""
    payload: str = Field(
        ...,
        description=(
            "A `merlina-config-v1:` code (as published in a Merlina model "
            "card or QR code), or raw config-envelope JSON."
        ),
    )


@app.post("/configs/decode-text", tags=["Configs"], summary="Decode a pasted config code")
async def decode_config_text(request: DecodeConfigTextRequest):
    """
    Decode a training config from a pasted ``merlina-config-v1:`` code.

    This is the text twin of ``POST /configs/decode-image``: model cards
    published with ``share_config`` carry the whole (secret-stripped) config
    as one compact line, so reproducing a run is a copy-paste away. Raw
    envelope JSON is accepted too. Returns the envelope under ``config``,
    same shape as ``GET /configs/{name}``.
    """
    from src.config_image import decode_config_payload

    envelope = decode_config_payload(request.payload)
    if not envelope:
        raise HTTPException(
            status_code=422,
            detail=(
                "That doesn't look like a Merlina config. Paste the "
                "`merlina-config-v1:...` code from a model card, or the "
                "config JSON itself."
            ),
        )

    name = ""
    meta = envelope.get("_metadata")
    if isinstance(meta, dict):
        name = meta.get("name") or ""

    logger.info(f"Decoded pasted training config (name: {name or 'n/a'})")
    return {"status": "success", "config": envelope, "name": name}


# ===== Model Preload Endpoints =====

class ModelPreloadRequest(BaseModel):
    """Request to preload a model's tokenizer"""
    model_name: str = Field(..., description="HuggingFace model ID")
    hf_token: Optional[str] = Field(None, description="HuggingFace API token (for gated models)")

    @model_validator(mode="after")
    def _fill_hf_token_from_env(self):
        self.hf_token = resolve_hf_token(self.hf_token)
        return self


@app.post("/model/preload", tags=["Models"], summary="Preload a model's tokenizer")
def preload_model_tokenizer(request: ModelPreloadRequest):
    """
    Preload a model's tokenizer for dataset preview.
    This downloads the model files and caches the tokenizer for fast preview.

    Sync endpoint on purpose: the tokenizer download can hang on a slow
    network, so FastAPI must run it in the threadpool instead of on the
    event loop (a hung load would otherwise freeze the whole API).
    """
    try:
        model_name = request.model_name

        # Check if already cached (thread-safe)
        with _tokenizer_cache_lock:
            cached_tokenizer = tokenizer_cache.get(model_name)

        if cached_tokenizer is not None:
            tokenizer = cached_tokenizer
            logger.info(f"Using cached tokenizer for {model_name}")
        else:
            logger.info(f"Loading tokenizer for {model_name}...")

            # Set HF token if provided
            if request.hf_token:
                os.environ["HF_TOKEN"] = request.hf_token

            # Load tokenizer (this will download model files if needed)
            model_path = resolve_model_ref(model_name)
            tokenizer = attach_chat_encoder(AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=True,
                token=request.hf_token
            ), model_path)

            # Cache the tokenizer (thread-safe)
            with _tokenizer_cache_lock:
                tokenizer_cache[model_name] = tokenizer
            logger.info(f"Tokenizer loaded and cached for {model_name}")

        # Extract useful info about the tokenizer
        has_chat_template = hasattr(tokenizer, 'chat_template') and tokenizer.chat_template is not None
        chat_encoder = getattr(tokenizer, 'merlina_chat_encoder', None)

        return {
            "status": "success",
            "model_name": model_name,
            "vocab_size": tokenizer.vocab_size,
            "model_max_length": tokenizer.model_max_length,
            "has_chat_template": has_chat_template or bool(chat_encoder),
            "chat_template_preview": (str(tokenizer.chat_template)[:200] + "..." if has_chat_template
                                      else f"<{chat_encoder} reference encoder>" if chat_encoder else None),
            "pad_token": tokenizer.pad_token,
            "eos_token": tokenizer.eos_token,
            "bos_token": tokenizer.bos_token,
        }

    except Exception as e:
        logger.error(f"Failed to preload model tokenizer: {e}")
        raise HTTPException(status_code=400, detail=f"Failed to load tokenizer: {str(e)}")


@app.get("/model/cached", tags=["Models"], summary="List cached tokenizers")
async def list_cached_models():
    """List currently cached model tokenizers"""
    return {
        "cached_models": list(tokenizer_cache.keys()),
        "count": len(tokenizer_cache)
    }


@app.get("/models/local", tags=["Models"], summary="List local base models")
async def list_local_base_models():
    """
    List base models available locally for offline training.

    Combines model repos from the HuggingFace cache (previously downloaded),
    full models in Merlina's models directory, and full models in the model
    store (``store:<name>``), so users can pick a base model without the Hub.
    """
    if settings.models_dir.is_absolute():
        models_dir = settings.models_dir
    else:
        models_dir = SCRIPT_DIR / settings.models_dir
    return await asyncio.to_thread(list_local_models, models_dir, include_store=True)


class ModelLayersRequest(BaseModel):
    """Request to detect LoRA-compatible layers in a model"""
    model_name: str = Field(..., description="HuggingFace model ID or local path")
    hf_token: Optional[str] = Field(None, description="HuggingFace API token (for gated models)")

    @model_validator(mode="after")
    def _fill_hf_token_from_env(self):
        self.hf_token = resolve_hf_token(self.hf_token)
        return self


# Cache for model layer detection results
_layer_cache: Dict[str, dict] = {}
_layer_cache_lock = threading.Lock()


@app.post("/model/layers", tags=["Models"], summary="Detect LoRA-compatible layers")
def detect_model_layers(request: ModelLayersRequest):
    """
    Detect LoRA-compatible layers in a model.
    Returns all Linear layer names that can be targeted by LoRA.

    Sync endpoint on purpose: this loads the full model (download + CPU
    deserialization), which must run in the threadpool, never on the
    event loop.
    """
    import torch.nn as nn

    try:
        model_name = request.model_name

        # Check cache first
        with _layer_cache_lock:
            if model_name in _layer_cache:
                logger.info(f"Using cached layer info for {model_name}")
                return _layer_cache[model_name]

        logger.info(f"Detecting layers for {model_name}...")

        # Set HF token if provided
        if request.hf_token:
            os.environ["HF_TOKEN"] = request.hf_token

        # Load model with minimal memory footprint for layer detection
        model = AutoModelForCausalLM.from_pretrained(
            resolve_model_ref(model_name),
            torch_dtype=torch.float16,
            device_map="cpu",  # Load on CPU to minimize GPU memory
            trust_remote_code=True,
            token=request.hf_token,
            low_cpu_mem_usage=True,
        )

        # Find all unique layer name patterns (Linear and Embedding)
        linear_layer_names = set()
        embedding_layer_names = set()
        layer_details = []

        for name, module in model.named_modules():
            # Check for nn.Linear or any linear-like layer (quantized, custom, etc.)
            # Linear layers have in_features and out_features attributes
            is_linear = isinstance(module, nn.Linear) or (
                hasattr(module, 'in_features') and
                hasattr(module, 'out_features') and
                hasattr(module, 'weight')
            )

            # Check for nn.Embedding layers
            is_embedding = isinstance(module, nn.Embedding) or (
                hasattr(module, 'num_embeddings') and
                hasattr(module, 'embedding_dim') and
                hasattr(module, 'weight')
            )

            if is_linear:
                # Extract the layer type name (e.g., "q_proj" from "model.layers.0.self_attn.q_proj")
                layer_type = name.split(".")[-1]
                linear_layer_names.add(layer_type)

                # Collect detailed info for first occurrence of each type
                if not any(d["name"] == layer_type for d in layer_details):
                    layer_details.append({
                        "name": layer_type,
                        "full_path_example": name,
                        "in_features": module.in_features,
                        "out_features": module.out_features,
                        "layer_class": "linear",
                    })

            elif is_embedding:
                layer_type = name.split(".")[-1]
                embedding_layer_names.add(layer_type)

                if not any(d["name"] == layer_type for d in layer_details):
                    layer_details.append({
                        "name": layer_type,
                        "full_path_example": name,
                        "in_features": module.num_embeddings,
                        "out_features": module.embedding_dim,
                        "layer_class": "embedding",
                    })

        # Combine all trainable layers
        all_layer_names = linear_layer_names | embedding_layer_names
        sorted_layers = sorted(all_layer_names)

        # Categorize layers into common groups
        attention_layers = [l for l in sorted_layers if any(x in l for x in ["q_proj", "k_proj", "v_proj", "o_proj", "qkv", "attn"])]
        mlp_layers = [l for l in sorted_layers if any(x in l for x in ["up_proj", "down_proj", "gate_proj", "fc1", "fc2", "mlp", "dense"])]
        # Embedding category: actual nn.Embedding layers + lm_head (output projection)
        embedding_layers = sorted(embedding_layer_names | {l for l in linear_layer_names if "lm_head" in l})
        other_layers = [l for l in sorted_layers if l not in attention_layers + mlp_layers + embedding_layers]

        # Default recommended layers (common LoRA targets - excluding embeddings)
        default_targets = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]
        recommended = [l for l in sorted_layers if l in default_targets]

        # If no standard layers found, recommend attention-like layers
        if not recommended:
            recommended = attention_layers[:4] if attention_layers else sorted_layers[:4]

        result = {
            "status": "success",
            "model_name": model_name,
            "layers": sorted_layers,
            "layer_details": sorted(layer_details, key=lambda x: x["name"]),
            "categories": {
                "attention": attention_layers,
                "mlp": mlp_layers,
                "embedding": embedding_layers,
                "other": other_layers,
            },
            "recommended": recommended,
            "total_layers": len(sorted_layers),
            "total_linear": len(linear_layer_names),
            "total_embedding": len(embedding_layer_names),
        }

        # Cache the result
        with _layer_cache_lock:
            _layer_cache[model_name] = result

        # Clean up model to free memory
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        logger.info(f"Detected {len(linear_layer_names)} linear + {len(embedding_layer_names)} embedding layers in {model_name}")
        return result

    except Exception as e:
        logger.error(f"Failed to detect model layers: {e}")
        raise HTTPException(status_code=400, detail=f"Failed to detect layers: {str(e)}")


# ==================== Inference Endpoints ====================

@app.get("/inference/models", tags=["Inference"], summary="List models available for inference")
async def list_inference_models():
    """List locally trained models available for inference"""
    if settings.models_dir.is_absolute():
        models_dir = settings.models_dir
    else:
        models_dir = SCRIPT_DIR / settings.models_dir
    local_models = []

    if models_dir.exists():
        for model_dir in sorted(models_dir.iterdir()):
            if not model_dir.is_dir():
                continue

            adapter_config_path = model_dir / "adapter_config.json"
            model_info = {
                "name": model_dir.name,
                "path": str(model_dir),
            }

            if adapter_config_path.exists():
                import json as _json
                try:
                    with open(adapter_config_path) as f:
                        adapter_cfg = _json.load(f)
                    model_info["is_lora"] = True
                    model_info["base_model"] = adapter_cfg.get(
                        "base_model_name_or_path", "unknown"
                    )
                    model_info["lora_rank"] = adapter_cfg.get(
                        "r", adapter_cfg.get("lora_alpha")
                    )
                except Exception:
                    model_info["is_lora"] = True
                    model_info["base_model"] = "unknown"
            else:
                # Could be a full model
                model_info["is_lora"] = False
                model_info["base_model"] = None

            # Attach GGUF manifest if the training job produced any.
            gguf_manifest_path = model_dir / "gguf" / "manifest.json"
            if gguf_manifest_path.is_file():
                import json as _json
                try:
                    with open(gguf_manifest_path) as f:
                        manifest = _json.load(f)
                    # Surface just what the UI needs; keep the absolute
                    # file path so the client can round-trip it into
                    # /inference/load without re-reading the manifest.
                    gguf_entries = []
                    for artifact in manifest.get("artifacts", []):
                        filename = artifact.get("filename")
                        gguf_entries.append({
                            "quant_type": artifact.get("quant_type"),
                            "filename": filename,
                            "size_bytes": artifact.get("size_bytes"),
                            "path": artifact.get("path") or (
                                str(model_dir / "gguf" / filename) if filename else None
                            ),
                        })
                    if gguf_entries:
                        model_info["gguf"] = gguf_entries
                except Exception as exc:
                    logger.debug(
                        "Could not read GGUF manifest for %s: %s",
                        model_dir.name, exc,
                    )

            local_models.append(model_info)

    return {"models": local_models}


@app.post("/inference/load", tags=["Inference"], summary="Load a model for inference")
def load_inference_model(request: InferenceLoadRequest):
    """Load a model for inference.

    Sync endpoint on purpose: model loading (download + VRAM transfer) can
    take minutes or hang entirely, so FastAPI must run it in the threadpool
    instead of on the event loop.
    """
    if not _inference_load_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=409,
            detail="Another inference model load is already in progress",
        )
    try:
        return _load_inference_model_locked(request)
    finally:
        _inference_load_lock.release()


def _load_inference_model_locked(request: InferenceLoadRequest):
    """Body of /inference/load; caller holds ``_inference_load_lock``."""

    # Unload any currently-loaded model (either backend).
    _unload_current_inference()

    model_name = request.model_name

    # Resolve the local models directory once — both backends use it.
    if settings.models_dir.is_absolute():
        models_dir = settings.models_dir
    else:
        models_dir = SCRIPT_DIR / settings.models_dir

    # ---------------- llama.cpp / GGUF backend ----------------
    if request.backend == "llama_cpp":
        from src.llama_server import (
            LlamaServerError,
            LlamaServerProcess,
            resolve_gguf_for_model,
        )

        # Resolve the GGUF file. Precedence:
        #   1. explicit absolute path
        #   2. models/{model_name}/gguf/manifest.json (optionally filtered by quant_type)
        if request.gguf_path:
            gguf_path = Path(request.gguf_path).expanduser()
        else:
            gguf_path = resolve_gguf_for_model(
                models_dir,
                model_name,
                preferred_quant=request.gguf_quant_type,
            )
        if not gguf_path or not Path(gguf_path).is_file():
            raise HTTPException(
                status_code=400,
                detail=(
                    f"No GGUF file found for '{model_name}'. Run the training "
                    "job with export_gguf=True, or pass gguf_path explicitly."
                ),
            )

        try:
            server = LlamaServerProcess(
                gguf_path=Path(gguf_path),
                port=request.llama_server_port,
                n_gpu_layers=request.n_gpu_layers,
                context_size=request.context_size,
            )
            server.start()
        except LlamaServerError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        with _inference_lock:
            _inference_state["backend"] = "llama_cpp"
            _inference_state["llama_server"] = server
            _inference_state["model_name"] = model_name
            _inference_state["gguf_path"] = str(gguf_path)
            _inference_state["gguf_quant_type"] = request.gguf_quant_type

        return {
            "status": "loaded",
            "backend": "llama_cpp",
            "model_name": model_name,
            "gguf_path": str(gguf_path),
            "gguf_quant_type": request.gguf_quant_type,
            "server_url": server.base_url,
            "context_size": request.context_size,
            "n_gpu_layers": request.n_gpu_layers,
        }

    # ---------------- transformers backend (existing path) ----------------
    is_lora = False
    base_model_name = None
    local_adapter_path = models_dir / model_name

    has_adapter = (
        local_adapter_path.exists()
        and (local_adapter_path / "adapter_config.json").exists()
    )
    if has_adapter:
        # It's a LoRA adapter from our models/ directory
        import json as _json
        adapter_cfg_path = local_adapter_path / "adapter_config.json"
        with open(adapter_cfg_path) as f:
            adapter_cfg = _json.load(f)
        base_model_name = adapter_cfg.get(
            "base_model_name_or_path"
        )
        if not base_model_name:
            raise HTTPException(
                status_code=400,
                detail="adapter_config.json missing "
                       "base_model_name_or_path",
            )
        is_lora = True
        logger.info(
            f"Loading LoRA adapter '{model_name}' "
            f"on base model '{base_model_name}'"
        )
    else:
        # It's a HuggingFace model ID, a store: ref or a local full model path
        base_model_name = model_name
        logger.info(f"Loading model: {model_name}")

    # A store: base (given directly, or recorded in the adapter's config) is
    # loaded from the local model cache, pulling it first if needed.
    try:
        base_model_name = resolve_model_ref(base_model_name)
    except ModelRefError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        # Determine dtype
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
            torch_dtype = torch.bfloat16
        else:
            torch_dtype = torch.float16

        # Quantization config
        bnb_config = None
        if request.use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_use_double_quant=True,
            )

        # Load tokenizer
        has_local_tokenizer = (
            is_lora
            and (local_adapter_path / "tokenizer_config.json").exists()
        )
        tokenizer_source = (
            str(local_adapter_path) if has_local_tokenizer
            else base_model_name
        )
        tokenizer_kwargs = {"trust_remote_code": True}
        if request.hf_token:
            tokenizer_kwargs["token"] = request.hf_token

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, **tokenizer_kwargs)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Load base model (use AutoModelForCausalLM for inference)
        model_kwargs = {
            "trust_remote_code": True,
            "device_map": "auto",
        }
        if bnb_config:
            model_kwargs["quantization_config"] = bnb_config
        else:
            model_kwargs["torch_dtype"] = torch_dtype
        if request.hf_token:
            model_kwargs["token"] = request.hf_token

        model = AutoModelForCausalLM.from_pretrained(
            base_model_name, **model_kwargs
        )

        # Load LoRA adapter on top
        if is_lora:
            model = PeftModel.from_pretrained(model, str(local_adapter_path))
            logger.info(f"LoRA adapter loaded from {local_adapter_path}")

        model.eval()

        with _inference_lock:
            _inference_state["model"] = model
            _inference_state["tokenizer"] = tokenizer
            _inference_state["model_name"] = model_name
            _inference_state["is_lora"] = is_lora
            _inference_state["base_model_name"] = base_model_name
            _inference_state["use_4bit"] = request.use_4bit
            _inference_state["backend"] = "transformers"

        # Get memory usage
        gpu_mem = None
        if torch.cuda.is_available():
            gpu_mem = f"{torch.cuda.memory_allocated() / 1024**3:.1f} GB"

        return {
            "status": "loaded",
            "backend": "transformers",
            "model_name": model_name,
            "is_lora": is_lora,
            "base_model": base_model_name,
            "use_4bit": request.use_4bit,
            "gpu_memory": gpu_mem,
        }

    except Exception as e:
        logger.error(f"Failed to load inference model: {e}")
        # Clean up on failure
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise HTTPException(
            status_code=400,
            detail=f"Failed to load model: {str(e)}",
        )


@app.post("/inference/unload", tags=["Inference"], summary="Unload the inference model")
def unload_inference_model():
    """Unload the current inference model to free VRAM.

    Sync endpoint on purpose: teardown (GC + CUDA cache clear, or stopping a
    llama-server process) can take a while and must not block the event loop.
    """
    with _inference_lock:
        has_transformers_model = _inference_state.get("model") is not None
        has_llama_server = _inference_state.get("llama_server") is not None
        if not has_transformers_model and not has_llama_server:
            return {"status": "no_model", "message": "No model is currently loaded"}

    prev_name = _unload_current_inference()
    return {
        "status": "unloaded",
        "message": f"Model '{prev_name}' unloaded",
    }


@app.get("/inference/status", tags=["Inference"], summary="Get inference model status")
async def inference_status():
    """Get the current inference model status"""
    with _inference_lock:
        backend = _inference_state.get("backend", "transformers")
        if backend == "llama_cpp":
            server = _inference_state.get("llama_server")
            if server is None or not server.is_running():
                return {"loaded": False}
            return {
                "loaded": True,
                "backend": "llama_cpp",
                "model_name": _inference_state.get("model_name"),
                "gguf_path": _inference_state.get("gguf_path"),
                "gguf_quant_type": _inference_state.get("gguf_quant_type"),
                "server_url": server.base_url,
            }

        if _inference_state.get("model") is None:
            return {"loaded": False}

        gpu_mem = None
        if torch.cuda.is_available():
            gpu_mem = f"{torch.cuda.memory_allocated() / 1024**3:.1f} GB"

        return {
            "loaded": True,
            "backend": "transformers",
            "model_name": _inference_state["model_name"],
            "is_lora": _inference_state["is_lora"],
            "base_model": _inference_state["base_model_name"],
            "use_4bit": _inference_state["use_4bit"],
            "gpu_memory": gpu_mem,
        }


@app.post("/inference/chat", tags=["Inference"], summary="Chat with the loaded model")
async def inference_chat(request: InferenceChatRequest):
    """Generate a response from the loaded model"""
    with _inference_lock:
        backend = _inference_state.get("backend", "transformers")
        model = _inference_state.get("model")
        tokenizer = _inference_state.get("tokenizer")
        llama_server = _inference_state.get("llama_server")
        active_name = _inference_state.get("model_name")

    if backend == "llama_cpp":
        from src.llama_server import LlamaServerError
        if llama_server is None or not llama_server.is_running():
            raise HTTPException(
                status_code=400,
                detail="No llama.cpp model loaded. Use /inference/load first",
            )
        try:
            result = await asyncio.to_thread(
                llama_server.chat,
                request.messages,
                max_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
                repetition_penalty=request.repetition_penalty,
                do_sample=request.do_sample,
            )
        except LlamaServerError as exc:
            logger.error("llama-server chat failed: %s", exc)
            raise HTTPException(status_code=500, detail=str(exc))

        return {
            "response": result["content"],
            "tokens_generated": result.get("completion_tokens"),
            "model_name": active_name,
            "backend": "llama_cpp",
            "finish_reason": result.get("finish_reason"),
        }

    if model is None or tokenizer is None:
        raise HTTPException(
            status_code=400,
            detail="No model loaded. Use /inference/load first",
        )

    def _generate():
        """Run generation in a thread to avoid blocking."""
        text = tokenizer.apply_chat_template(
            request.messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = tokenizer(
            text, return_tensors="pt"
        ).to(_get_inference_device(model))

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=request.max_new_tokens,
                temperature=(
                    request.temperature if request.do_sample
                    else 1.0
                ),
                top_p=(
                    request.top_p if request.do_sample
                    else 1.0
                ),
                top_k=(
                    request.top_k if request.do_sample
                    else 0
                ),
                repetition_penalty=request.repetition_penalty,
                do_sample=request.do_sample,
                pad_token_id=tokenizer.pad_token_id,
            )

        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        return tokenizer.decode(
            new_tokens, skip_special_tokens=True
        ), len(new_tokens)

    try:
        response_text, n_tokens = await asyncio.to_thread(
            _generate
        )

        return {
            "response": response_text,
            "tokens_generated": n_tokens,
            "model_name": active_name,
            "backend": "transformers",
        }

    except Exception as e:
        logger.error(f"Inference failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Generation failed: {str(e)}",
        )


# ==================== Export / Artifacts Endpoints ====================

def _resolve_models_dir() -> Path:
    if settings.models_dir.is_absolute():
        return settings.models_dir
    return SCRIPT_DIR / settings.models_dir


def _resolve_model_dir(name: str) -> Path:
    """Resolve and validate a model name to an absolute dir under ./models/."""
    models_dir = _resolve_models_dir().resolve()
    candidate = (models_dir / name).resolve()
    try:
        candidate.relative_to(models_dir)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid model name: {name}")
    if candidate == models_dir:
        raise HTTPException(status_code=400, detail=f"Invalid model name: {name}")
    if not candidate.is_dir():
        raise HTTPException(status_code=404, detail=f"Model '{name}' not found")
    return candidate


def _infer_base_model(model_dir: Path, override: Optional[str]) -> str:
    """Pick a base model: explicit override → adapter_config.json → raise."""
    if override:
        return override
    cfg_path = model_dir / "adapter_config.json"
    if cfg_path.is_file():
        try:
            with cfg_path.open() as fh:
                cfg = json.load(fh)
            base = cfg.get("base_model_name_or_path")
            if base:
                return base
        except Exception:
            pass
    raise HTTPException(
        status_code=400,
        detail=(
            f"Could not determine base_model for '{model_dir.name}'. "
            "Provide it explicitly in the request body."
        ),
    )


def _resolve_is_vlm(model_type: str, base_model: str) -> bool:
    """Mirror the training path's VLM detection for the post-hoc endpoints.

    ``model_type`` may be "vlm", "causal_lm", or "auto". Auto mode needs a
    ``base_model`` to inspect its config; without one we fall back to text-only.
    """
    if model_type == "vlm":
        return True
    if model_type == "causal_lm":
        return False
    if not base_model:
        return False
    from src.training_runner import _get_auto_model_class
    _, is_vlm = _get_auto_model_class(base_model, "auto")
    return is_vlm


@app.get("/models/{name}/artifacts", tags=["Models"], summary="List a model's artifacts")
async def get_model_artifacts(name: str):
    """List categorized artifacts (files + sizes) for a local model."""
    from src.model_artifacts import inventory_model
    model_dir = _resolve_model_dir(name)
    try:
        inv = inventory_model(model_dir)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return inv.to_dict()


@app.delete("/models/{name}/artifacts", tags=["Models"], summary="Delete a model artifact file")
async def delete_model_artifact(name: str, path: str):
    """
    Delete a single file inside ``./models/{name}/``.

    Refuses paths that escape the model dir or match the protected
    list (``config.json``, ``adapter_config.json``, tokenizer files).
    Empty directories left behind after deletion are cleaned up when
    they're under ``gguf/``.
    """
    from src.model_artifacts import resolve_artifact_path, is_protected
    model_dir = _resolve_model_dir(name)

    if is_protected(model_dir, path):
        raise HTTPException(
            status_code=400,
            detail=f"'{path}' is protected and cannot be deleted via the API.",
        )

    try:
        target = resolve_artifact_path(model_dir, path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if not target.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {path}")
    if not target.is_file():
        raise HTTPException(status_code=400, detail=f"Not a regular file: {path}")

    try:
        target.unlink()
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Could not delete: {exc}")

    # Opportunistically tidy up empty gguf/ subdir.
    gguf_dir = model_dir / "gguf"
    if gguf_dir.is_dir() and not any(gguf_dir.iterdir()):
        gguf_dir.rmdir()

    return {"deleted": path, "model": name}


@app.get("/models/{name}/upload-state", tags=["Models"], summary="Get a model's upload history")
async def get_model_upload_state(name: str):
    """Return upload history + freshness for the Export UI."""
    from src.upload_state import summary_for_api
    model_dir = _resolve_model_dir(name)
    return summary_for_api(model_dir)


@app.post("/models/{name}/upload", tags=["Models"], summary="Upload a model to HuggingFace Hub")
async def upload_existing_model(name: str, request: ModelUploadRequest):
    """
    Kick off a post-hoc HuggingFace Hub upload for an existing model dir.

    Runs in a background thread with a synthetic job record so the
    frontend can subscribe to existing WS progress events. Returns
    ``{job_id}`` immediately.
    """
    from types import SimpleNamespace
    import uuid as _uuid

    model_dir = _resolve_model_dir(name)

    if not request.hf_token:
        raise HTTPException(
            status_code=400,
            detail="No HuggingFace token provided (request body or HF_TOKEN in .env).",
        )

    # Decide whether we need a merge. Merged upload requires LoRA +
    # include_merged=True. Anything else uses the dir as-is.
    has_adapter = (model_dir / "adapter_config.json").is_file()
    needs_merge = has_adapter and request.include_merged

    if not any([request.include_adapter, request.include_merged, request.include_gguf, request.include_readme]):
        raise HTTPException(
            status_code=400,
            detail="Select at least one artifact category to upload.",
        )

    base_model = _infer_base_model(model_dir, request.base_model) if needs_merge else (request.base_model or "")
    if not base_model and request.model_type == "auto":
        # Auto-detection needs a base model. If the caller didn't provide one
        # and we're not merging (so we didn't try to infer above), look it up
        # from adapter_config.json best-effort — failures fall back to text-only.
        try:
            base_model = _infer_base_model(model_dir, None)
        except HTTPException:
            pass
    # May fetch the base model's config from the Hub — keep it off the
    # event loop so a slow/hung download can't freeze the API.
    is_vlm = await asyncio.to_thread(_resolve_is_vlm, request.model_type, base_model)
    repo_id = request.repo_id or name
    # Reported back to the caller so the UI shows where the model actually
    # lands (the upload itself re-resolves this the same way).
    from src.hf_namespaces import resolve_hub_repo_id
    resolved_repo_id = resolve_hub_repo_id(repo_id, request.hf_namespace)

    # Build the allow_patterns for upload_folder based on the
    # include_* flags. We share this with _run_background_upload by
    # passing a config-like object with the fields it reads.
    allow_patterns: List[str] = []
    if request.include_adapter:
        allow_patterns += ["adapter_*", "adapter_config.json"]
    if request.include_gguf:
        allow_patterns += ["gguf/**"]
    if request.include_readme:
        allow_patterns += ["README.md", "readme.md"]
    # Tokenizer + config are near-free to include and are usually desired.
    allow_patterns += [
        "tokenizer*", "special_tokens_map.json", "chat_template.jinja",
        "chat_template.json", "config.json", "generation_config.json",
        "preprocessor_config.json", "processor_config.json", "vocab.json",
        "merges.txt", "added_tokens.json",
    ]

    cfg = SimpleNamespace(
        output_name=repo_id,
        hf_namespace=request.hf_namespace,
        base_model=base_model,
        hf_token=request.hf_token,
        hf_hub_private=request.private,
        use_lora=has_adapter,
        merge_lora_before_upload=needs_merge,
        model_type=request.model_type,
        # Fields consumed by generate_model_readme — provide sane defaults.
        training_mode="post_hoc_upload",
        tags=request.tags or [],
        license=request.license,
        description=request.description,
    )

    # Pull what we can from adapter_config.json so the README shows the LoRA
    # setup the model was trained with. Training-time hyperparameters
    # (learning rate, batch size, etc.) aren't available in the adapter dir;
    # the README simply omits those rows.
    if has_adapter:
        try:
            with (model_dir / "adapter_config.json").open() as fh:
                adapter_cfg = json.load(fh)
            cfg.lora_r = adapter_cfg.get("r")
            cfg.lora_alpha = adapter_cfg.get("lora_alpha")
            cfg.lora_dropout = adapter_cfg.get("lora_dropout")
            tm = adapter_cfg.get("target_modules")
            if isinstance(tm, list):
                cfg.target_modules = tm
        except Exception as exc:
            logger.debug(f"Could not read adapter_config.json for README enrichment: {exc}")

    job_id = f"upload-{_uuid.uuid4().hex[:8]}"
    await asyncio.to_thread(job_manager.create_job, job_id, {
        "type": "post_hoc_upload",
        "model_name": name,
        "repo_id": resolved_repo_id,
        "include_merged": request.include_merged,
        "include_gguf": request.include_gguf,
        "include_adapter": request.include_adapter,
    })

    # Capture the running loop here so the background thread can still
    # schedule WS broadcasts after the handler returns.
    try:
        event_loop = asyncio.get_running_loop()
    except RuntimeError:
        event_loop = None

    def _merge():
        # Imported on the worker thread — the heavy training stack must
        # never be imported on the API event loop.
        from src.training_runner import _perform_sync_merge
        return _perform_sync_merge(
            cfg, str(model_dir), job_id, job_manager,
            event_loop=event_loop,
            is_vlm=is_vlm,
            num_consumers=1,
        )

    def _upload(merge_artifact):
        from src.training_runner import _run_background_upload
        _run_background_upload(
            config=cfg,
            final_output_dir=str(model_dir),
            training_mode="post_hoc_upload",
            job_id=job_id,
            job_manager=job_manager,
            event_loop=event_loop,
            is_vlm=is_vlm,
            merge_artifact=merge_artifact,
        )

    def _on_error(exc):
        logger.error(f"Post-hoc upload failed for {name}: {exc}", exc_info=exc)
        job_manager.update_job(job_id, status="failed", upload_error=str(exc))

    position = _dispatch_merge_gated(
        job_id, cfg,
        needs_merge=needs_merge,
        merge=_merge,
        work=_upload,
        on_error=_on_error,
        thread_name=f"PostHocUpload-{job_id}",
    )
    return {
        "job_id": job_id,
        "model_name": name,
        "repo_id": resolved_repo_id,
        "started": True,
        "queue_position": position,
    }


class ModelStorePublishRequest(BaseModel):
    """Publish an existing model directory to the model store (models/<name>)."""
    store_name: Optional[str] = Field(None, description="Name under models/ (default: the model dir name)")
    merged: bool = Field(False, description="For a LoRA adapter: merge into the base first and publish "
                                            "the full model (otherwise the adapter is published as is)")
    include_gguf: bool = Field(True, description="Include gguf/ exports if present")
    base_model: Optional[str] = Field(None, description="Base model override for the merge")
    model_type: str = Field("auto", description="'auto' | 'causal_lm' | 'vlm'")


@app.post("/models/{name}/publish", tags=["Models"], summary="Publish a model to the model store")
async def publish_model_to_store(name: str, request: ModelStorePublishRequest):
    """Push ``models/<name>`` (optionally merged) to the artifact bucket as
    ``models/<store_name>``, loadable as ``store:<store_name>`` and servable as
    ``model.store_model``. Runs in the background; returns ``{job_id}``; the
    result lands in the job's ``store_publish`` metric and the model's upload
    history."""
    from types import SimpleNamespace
    import uuid as _uuid
    from src.model_refs import ModelRefError, store_name as _check_store_name
    from src.remote.artifacts import ArtifactStoreError, model_store

    model_dir = _resolve_model_dir(name)
    target = request.store_name or name
    try:
        _check_store_name(f"store:{target}")
        await asyncio.to_thread(model_store)
    except (ModelRefError, ArtifactStoreError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    has_adapter = (model_dir / "adapter_config.json").is_file()
    needs_merge = bool(request.merged and has_adapter)
    base_model = _infer_base_model(model_dir, request.base_model) if needs_merge else (request.base_model or "")
    is_vlm = (await asyncio.to_thread(_resolve_is_vlm, request.model_type, base_model)
              if needs_merge else False)
    cfg = SimpleNamespace(output_name=name, base_model=base_model, use_lora=has_adapter,
                          merge_lora_before_upload=needs_merge, model_type=request.model_type)

    job_id = f"publish-{_uuid.uuid4().hex[:8]}"
    await asyncio.to_thread(job_manager.create_job, job_id, {
        "type": "store_publish", "model_name": name, "store_name": target, "merged": needs_merge,
    })
    try:
        event_loop = asyncio.get_running_loop()
    except RuntimeError:
        event_loop = None

    def _merge():
        from src.training_runner import _perform_sync_merge
        return _perform_sync_merge(cfg, str(model_dir), job_id, job_manager,
                                   event_loop=event_loop, is_vlm=is_vlm, num_consumers=1)

    def _publish(merge_artifact):
        from src.store_publish import publish_to_store
        from src.training_runner import _record_store_publish
        job_manager.update_job(job_id, status="uploading", progress=0.5)
        try:
            if needs_merge and (merge_artifact is None or merge_artifact.path is None):
                raise RuntimeError(f"merge failed: {getattr(merge_artifact, 'error', None)}")
            result = publish_to_store(model_dir, target,
                                      merged_dir=merge_artifact.path if merge_artifact else None,
                                      include_gguf=request.include_gguf)
            _record_store_publish(job_manager, job_id, {"status": "success", **result})
            job_manager.update_job(job_id, status="completed", progress=1.0, output_dir=str(model_dir))
        except Exception as e:
            _record_store_publish(job_manager, job_id, {"status": "failed", "error": str(e)})
            job_manager.update_job(job_id, status="failed", error=str(e))
        finally:
            if merge_artifact is not None:
                merge_artifact.release()

    def _on_error(exc):
        logger.error(f"Store publish failed for {name}: {exc}", exc_info=exc)
        job_manager.update_job(job_id, status="failed", error=str(exc))

    position = _dispatch_merge_gated(job_id, cfg, needs_merge=needs_merge, merge=_merge,
                                     work=_publish, on_error=_on_error,
                                     thread_name=f"StorePublish-{job_id}")
    return {"job_id": job_id, "model_name": name, "store_name": target,
            "ref": f"store:{target}", "started": True, "queue_position": position}


@app.post("/models/{name}/export-gguf", tags=["Models"], summary="Export a model to GGUF")
async def export_gguf_for_existing_model(name: str, request: ModelGgufExportRequest):
    """Kick off a post-hoc GGUF export for an existing model dir."""
    from src.llama_cpp_resolver import resolve_llama_cpp
    from types import SimpleNamespace
    import uuid as _uuid

    resolution = resolve_llama_cpp()
    if not resolution.available:
        hint = resolution.warnings[0] if resolution.warnings else "llama.cpp not available"
        raise HTTPException(status_code=400, detail=hint)

    model_dir = _resolve_model_dir(name)
    has_adapter = (model_dir / "adapter_config.json").is_file()
    base_model = _infer_base_model(model_dir, request.base_model) if has_adapter else (request.base_model or "")
    # May fetch the base model's config from the Hub — keep it off the
    # event loop so a slow/hung download can't freeze the API.
    is_vlm = await asyncio.to_thread(_resolve_is_vlm, request.model_type, base_model)

    cfg = SimpleNamespace(
        output_name=name,
        base_model=base_model,
        use_lora=has_adapter,
        model_type=request.model_type,
        gguf_quant_types=request.quant_types,
        keep_gguf_fp16=request.keep_fp16,
    )

    job_id = f"gguf-{_uuid.uuid4().hex[:8]}"
    await asyncio.to_thread(job_manager.create_job, job_id, {
        "type": "post_hoc_gguf",
        "model_name": name,
        "quant_types": request.quant_types,
        "keep_fp16": request.keep_fp16,
    })

    try:
        event_loop = asyncio.get_running_loop()
    except RuntimeError:
        event_loop = None

    def _merge():
        # Imported on the worker thread — the heavy training stack must
        # never be imported on the API event loop.
        from src.training_runner import _perform_sync_merge
        return _perform_sync_merge(
            cfg, str(model_dir), job_id, job_manager,
            event_loop=event_loop,
            is_vlm=is_vlm,
            num_consumers=1,
        )

    def _export(merge_artifact):
        from src.training_runner import _run_background_gguf_export
        _run_background_gguf_export(
            config=cfg,
            final_output_dir=str(model_dir),
            job_id=job_id,
            job_manager=job_manager,
            event_loop=event_loop,
            is_vlm=is_vlm,
            merge_artifact=merge_artifact,
        )
        job_manager.update_job(job_id, status="completed", progress=1.0)

    def _on_error(exc):
        logger.error(f"Post-hoc GGUF export failed for {name}: {exc}", exc_info=exc)
        job_manager.update_job(job_id, status="failed", gguf_error=str(exc))

    position = _dispatch_merge_gated(
        job_id, cfg,
        needs_merge=has_adapter,
        merge=_merge,
        work=_export,
        on_error=_on_error,
        thread_name=f"PostHocGguf-{job_id}",
    )
    return {
        "job_id": job_id,
        "model_name": name,
        "started": True,
        "queue_position": position,
    }


# ---------------------------------------------------------------------------
# Model merging (Kessel)
# ---------------------------------------------------------------------------

_MERGE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class MergeRecipeRequest(BaseModel):
    recipe: Optional[Dict[str, Any]] = Field(
        None, description="mergekit-style recipe as an object (models/slices, merge_method, base_model, parameters, dtype)"
    )
    yaml: Optional[str] = Field(None, description="The same recipe as mergekit YAML text (instead of `recipe`)")


class MergeJobRequest(MergeRecipeRequest):
    output_name: str = Field(..., description="Name of the merged model under models/")
    device: Literal["cpu", "cuda"] = Field("cpu", description="Where Kessel computes each tensor")


def _require_kessel():
    from src.kessel_merge import kessel_available
    if not kessel_available():
        raise HTTPException(
            status_code=501,
            detail="Merging needs Kessel: pip install git+https://github.com/Schneewolf-Labs/kessel",
        )


def _normalize_recipe(request: MergeRecipeRequest):
    from src.kessel_merge import MergeRecipeError, normalize
    try:
        return normalize(request.recipe, request.yaml)
    except MergeRecipeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/merge/methods", tags=["Merging"], summary="List merge methods and their parameters")
async def list_merge_methods():
    """Kessel's merge methods: whether each needs a base model, and its global and per-model parameters."""
    _require_kessel()
    from src.kessel_merge import list_methods
    return {"methods": list_methods()}


@app.post("/merge/preview", tags=["Merging"], summary="Check a merge recipe and render it as YAML")
async def preview_merge(request: MergeRecipeRequest):
    """Parse a recipe (object or YAML) the way the merge will, and return it in both forms."""
    _require_kessel()
    recipe, text = _normalize_recipe(request)
    return {"recipe": recipe, "yaml": text}


@app.post("/merge", tags=["Merging"], summary="Submit a merge job")
async def submit_merge(request: MergeJobRequest):
    """Queue a Kessel merge. The result lands in models/<output_name> when it finishes."""
    _require_kessel()
    import uuid as _uuid

    if not _MERGE_NAME_RE.match(request.output_name):
        raise HTTPException(
            status_code=400,
            detail="output_name: letters, digits, '.', '_' and '-' only (max 128), starting with a letter or digit",
        )
    recipe, text = _normalize_recipe(request)
    out_dir = _resolve_models_dir() / request.output_name
    if out_dir.exists():
        raise HTTPException(status_code=409, detail=f"A model named '{request.output_name}' already exists")
    if request.device == "cuda" and not torch.cuda.is_available():
        raise HTTPException(status_code=400, detail="device=cuda requested but CUDA is not available")

    from src.kessel_merge import describe

    job_id = f"merge-{_uuid.uuid4().hex[:8]}"
    job_config = {
        "type": "merge",
        "training_mode": "merge",
        "output_name": request.output_name,
        "base_model": describe(recipe),
        "merge_recipe": recipe,
        "device": request.device,
    }
    await asyncio.to_thread(job_manager.create_job, job_id, job_config)

    def _run(jid, _cfg):
        from src.kessel_merge import run_merge
        run_merge(jid, recipe, out_dir, job_manager, device=request.device, publish=websocket_manager.publish)

    try:
        position = job_queue.submit(job_id, job_config, _run)
    except (ValueError, RuntimeError) as exc:
        await asyncio.to_thread(job_manager.update_job, job_id, status="failed", error=str(exc))
        raise HTTPException(status_code=503, detail=str(exc))
    return {
        "job_id": job_id,
        "status": "queued",
        "output_name": request.output_name,
        "queue_position": position,
        "yaml": text,
    }


@app.websocket("/ws-inference")
async def inference_stream(websocket: WebSocket):
    """Stream inference tokens via WebSocket"""
    from transformers import TextIteratorStreamer

    await websocket.accept()

    try:
        while True:
            data = await websocket.receive_json()

            with _inference_lock:
                model = _inference_state["model"]
                tokenizer = _inference_state["tokenizer"]

            if model is None or tokenizer is None:
                await websocket.send_json({
                    "type": "error",
                    "message": "No model loaded",
                })
                continue

            messages = data.get("messages", [])
            max_new_tokens = data.get("max_new_tokens", 512)
            temperature = data.get("temperature", 0.7)
            top_p = data.get("top_p", 0.9)
            top_k = data.get("top_k", 50)
            repetition_penalty = data.get("repetition_penalty", 1.1)
            do_sample = data.get("do_sample", True)

            try:
                text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
                inputs = tokenizer(
                    text, return_tensors="pt"
                ).to(_get_inference_device(model))

                streamer = TextIteratorStreamer(
                    tokenizer,
                    skip_prompt=True,
                    skip_special_tokens=True,
                )

                generation_kwargs = {
                    **inputs,
                    "max_new_tokens": max_new_tokens,
                    "temperature": temperature if do_sample else 1.0,
                    "top_p": top_p if do_sample else 1.0,
                    "top_k": top_k if do_sample else 0,
                    "repetition_penalty": repetition_penalty,
                    "do_sample": do_sample,
                    "pad_token_id": tokenizer.pad_token_id,
                    "streamer": streamer,
                }

                # Use an asyncio queue to bridge the
                # blocking streamer and the async websocket
                token_queue = asyncio.Queue()

                def _generate_and_collect():
                    """Generate tokens and push to queue."""
                    try:
                        gen_thread = threading.Thread(
                            target=lambda: model.generate(
                                **generation_kwargs
                            )
                        )
                        gen_thread.start()
                        for text in streamer:
                            asyncio.run_coroutine_threadsafe(
                                token_queue.put(
                                    ("token", text)
                                ),
                                loop,
                            )
                        gen_thread.join()
                    except Exception as exc:
                        asyncio.run_coroutine_threadsafe(
                            token_queue.put(("error", str(exc))),
                            loop,
                        )
                    finally:
                        asyncio.run_coroutine_threadsafe(
                            token_queue.put(("done", None)),
                            loop,
                        )

                loop = asyncio.get_event_loop()
                bg = threading.Thread(
                    target=_generate_and_collect
                )
                bg.start()

                token_count = 0
                while True:
                    msg_type, payload = await token_queue.get()
                    if msg_type == "token":
                        token_count += 1
                        await websocket.send_json({
                            "type": "token",
                            "text": payload,
                        })
                    elif msg_type == "error":
                        await websocket.send_json({
                            "type": "error",
                            "message": payload,
                        })
                        break
                    else:  # done
                        break

                bg.join()
                await websocket.send_json({
                    "type": "done",
                    "tokens_generated": token_count,
                })

            except Exception as e:
                logger.error(f"Streaming inference failed: {e}")
                await websocket.send_json({
                    "type": "error",
                    "message": str(e),
                })

    except WebSocketDisconnect:
        logger.info("Inference WebSocket disconnected")
    except Exception as e:
        logger.error(f"Inference WebSocket error: {e}")


def main():
    """Start the Merlina server. Used by `python merlina.py` and the
    `merlina` console script (see merlina_cli.py)."""
    import uvicorn

    # Determine the URL for display
    display_url = settings.domain or f"http://localhost:{settings.port}"

    logger.info("Starting Merlina - Magical Model Training")
    logger.info(f"Version: {__version__}")
    logger.info(f"Visit {display_url} to access the interface")
    logger.info(f"API documentation: {display_url}/docs")
    logger.info(f"Health check: {display_url}/health")
    logger.info(f"Frontend directory: {FRONTEND_DIR}")
    logger.info(f"Database: {settings.database_path}")
    logger.info(f"Log level: {settings.log_level}")

    # Check torch version compatibility
    torch_version = tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2])
    if torch_version < (2, 5):
        logger.error(
            f"PyTorch {torch.__version__} is too old (need >= 2.5.0). "
            "Run: pip install torch torchvision torchaudio --index-url "
            "https://download.pytorch.org/whl/cu128"
        )

    # GPU startup check
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        gpu_names = [torch.cuda.get_device_name(i) for i in range(gpu_count)]
        logger.info(f"CUDA available: {gpu_count} GPU(s) detected")
        for i, name in enumerate(gpu_names):
            props = torch.cuda.get_device_properties(i)
            mem_gb = props.total_memory / (1024**3)
            logger.info(f"  GPU {i}: {name} ({mem_gb:.1f} GB)")

        if settings.cuda_visible_devices:
            logger.info(f"CUDA_VISIBLE_DEVICES: {settings.cuda_visible_devices}")
    else:
        logger.warning("CUDA not available - GPU training will not work")

    uvicorn.run(app, host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()