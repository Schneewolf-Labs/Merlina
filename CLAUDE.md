# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Merlina (`v3.2.9`, codename **Wishcraft**) is a magical model training system supporting 7 text LLM modes (ORPO, DPO, SimPO, CPO, IPO, KTO, and SFT), vision-language models (Artemis), and diffusion image LoRAs (Atelier). It provides a wizard-themed web interface backed by FastAPI, SQLite job persistence, WebSocket streaming, and Grimoire/Atelier training runners.

**Core Capabilities:**
- **Training:** LoRA / 4-bit QLoRA, multi-GPU FSDP full fine-tuning (`fsdp_full_ft`, `freeze_modules`, `weight_overlays`), Qwen4 PLE CPU offload, cuDNN SDPA SM90+ guard, and native FP8/FP4 model support (e.g. DeepSeek-V4)
- **Datasets:** HuggingFace Hub, internal S3/MinIO/R2 store (`swl://`), uploaded files (JSON/JSONL/CSV/Parquet/images), local paths, automatic `messages` conversion, and tokenizer-native chat formatting
- **Storage & Publishing:** Multi-tier S3/MinIO/R2 storage (`store:<name>`), automatic Hub mirroring, HuggingFace Hub uploads (public/private), and Kessel model merging
- **Remote Execution:** Spend-capped RunPod GPU training & vLLM remote inference, Tinker hosted LoRA training (`merlina tinker export`), and the Wishcraft hosted control plane (`src/hosted/`)
- **Export & Local Inference:** Post-hoc GGUF conversion/quantization via `llama.cpp`, local transformers & `llama-server` chat inference, and disk/artifact management
- **Operations & Reliability:** Persistent SQLite job storage, priority queues, detached subprocess workers with restart reattachment, pre-flight validation, and live WebSocket metrics

## Project Spirit

Merlina is designed to make LLM fine-tuning approachable and delightful, not intimidating. The entire project is themed around a cute anime magician girl who guides you through the training process with charm and style.

The philosophy is simple: **powerful ML training shouldn't require arcane command-line incantations or PhD-level expertise**. Whether you're a researcher experimenting with preference optimization or a hobbyist trying to make your first fine-tuned model, Merlina welcomes you with a friendly interface, clear feedback, and magical animations.

Behind the whimsical wizard theme is a carefully architected system that handles the complex stuff (dataset formatting, memory management, quantization, GPU optimization) so you can focus on what matters: creating better models. The UI is playful, but the engineering is serious.

**Key principles:**
- **Approachable**: No config files to edit, no command-line arguments to memorize
- **Visual**: See your datasets, preview formatting, watch training progress in real-time
- **Safe**: Pre-flight checks catch errors before wasting GPU time
- **Flexible**: Support for multiple dataset sources, formats, and model types
- **Delightful**: Smooth animations, clear status updates, and a touch of magic

When working on Merlina, preserve this spirit. Keep the code clean and well-documented, but remember that the end goal is to make someone smile while they train their model.

## Development Commands

### Running the Application
```bash
python merlina.py
# Access UI at http://localhost:8000
# API docs (Swagger UI) at http://localhost:8000/docs
# OpenAPI spec at http://localhost:8000/openapi.json
```

### Testing
```bash
# Run all tests
python -m pytest tests/

# Run individual test files
python tests/test_tokenizer_formatter.py
python tests/test_dataset_loaders.py
python tests/test_pipeline.py
python tests/test_api_endpoints.py
```

### Installing Dependencies
```bash
pip install -r requirements.txt
```

### Version Management

Merlina uses [Semantic Versioning](https://semver.org/) (SemVer) for version control: `MAJOR.MINOR.PATCH`

**Version Files:**
- `version.py` - Single source of truth for version information
- `CHANGELOG.md` - Detailed change history following [Keep a Changelog](https://keepachangelog.com/)

**Bumping Versions:**
```bash
# Preview changes without applying
python bump_version.py [major|minor|patch] --dry-run

# Bump patch version (1.2.0 -> 1.2.1) for bug fixes
python bump_version.py patch

# Bump minor version (1.2.0 -> 1.3.0) for new features
python bump_version.py minor

# Bump major version (1.2.0 -> 2.0.0) for breaking changes
python bump_version.py major

# Add a release name
python bump_version.py minor --release-name "Feature Name"
```

**What the bump script does:**
1. Updates `version.py` with new version and release date
2. Adds new version section to `CHANGELOG.md`
3. Creates git tag (e.g., `v1.3.0`)
4. Provides next steps for committing and pushing

**Semantic Versioning Rules:**
- **MAJOR (X.0.0)**: Breaking changes, incompatible API changes
  - Example: Removing endpoints, changing data formats, incompatible config changes
- **MINOR (1.X.0)**: New features, backwards-compatible additions
  - Example: New training modes, additional API endpoints, new UI features
- **PATCH (1.2.X)**: Bug fixes, backwards-compatible fixes
  - Example: Bug fixes, performance improvements, documentation updates

**Version Visibility:**
- API exposes version at `GET /version` endpoint
- Frontend displays version in footer (auto-loaded on page load)
- FastAPI docs show version in OpenAPI spec
- Logs include version on startup

**Release Process:**
1. Ensure all changes are committed
2. Run `python bump_version.py [type]` to bump version
3. Edit `CHANGELOG.md` to fill in the changes for the new version
4. Commit: `git commit -am "Bump version to X.Y.Z"`
5. Push: `git push origin <branch>`
6. Push tag: `git push origin vX.Y.Z`
7. Create GitHub release from tag with CHANGELOG excerpt

**Current Version:** See `version.py` or run `python -c "from version import __version__; print(__version__)"`

## Code Architecture

### Core Components

**Backend (merlina.py)**
- FastAPI application serving REST API and static frontend
- Main entry point for the application
- Integrates all modules from `src/` and `dataset_handlers/`
- Background task execution using FastAPI BackgroundTasks

**Source Modules (src/)**
- `job_manager.py` - SQLite persistence for jobs and metrics
- `websocket_manager.py` - Real-time WebSocket connections
- `preflight_checks.py` - Configuration validation
- `training_runner.py` - Enhanced training with callbacks
- `job_queue.py` - Job queue with priority and concurrency control
- `worker_monitor.py` - The one loop that watches a detached training subprocess (progress relay, stop forwarding, exit reconciliation)
- `worker_reattach.py` - Startup scan that re-adopts workers which outlived an API restart

**Dataset Handling Module (dataset_handlers/)**

The dataset system uses a modular strategy pattern with three main abstractions:

1. **DatasetLoader** (base.py, loaders.py)
   - Abstract base class for loading strategies
   - Implementations: `HuggingFaceLoader`, `LocalFileLoader`, `UploadedDatasetLoader`
   - Each loader handles a specific source type (HF Hub, local files, uploaded content)

2. **DatasetFormatter** (base.py, formatters.py)
   - Abstract base class for formatting strategies
   - Implementations: `ChatMLFormatter`, `Llama3Formatter`, `MistralFormatter`, `CustomFormatter`, `TokenizerFormatter`, `RawFormatter`
   - `TokenizerFormatter` is special - it uses the model's native chat template from tokenizer_config.json
   - `RawFormatter` (`format_type: "raw"`, alias `"none"`) applies no chat template - columns pass through verbatim (for pre-formatted or plain-text datasets)
   - Factory function `get_formatter()` creates appropriate formatter instances

3. **DatasetPipeline** (base.py)
   - Orchestrates loading, validation, formatting, and train/test splitting
   - Provides `preview()` for raw data and `preview_formatted()` for formatted samples
   - Handles column mapping to standardize dataset schemas
   - Automatically detects and converts "messages" format datasets (see messages_converter.py)
   - Main interface: `prepare()` returns (train_dataset, eval_dataset)

4. **Messages Format Converter** (messages_converter.py) - New in v1.3
   - Utilities for converting common "messages" format to standard Merlina format
   - Functions: `has_messages_format()`, `convert_messages_to_standard()`, `convert_messages_dataset()`
   - Automatically invoked by DatasetPipeline when messages format is detected and `convert_messages_format=True`
   - Can be toggled on/off via UI checkbox or API parameter

**Frontend (frontend/)**
- Pure HTML/CSS/JS interface (no build step)
- Wizard theme with animations
- Dataset configuration UI with live preview capabilities
- Real-time job status polling

### Key Design Patterns

- **Strategy Pattern**: Interchangeable loaders and formatters
- **Factory Pattern**: `get_formatter()` creates formatter instances
- **Facade Pattern**: `DatasetPipeline` simplifies complex dataset operations
- **Dependency Injection**: Pipeline receives loader and formatter instances

### Dataset Schema

All datasets must have these columns after loading and column mapping:
- `prompt` (required) - User input/question
- `chosen` (required) - Preferred response
- `rejected` (required for ORPO, not used in SFT) - Non-preferred response
- `system` (optional) - System message
- `reasoning` (optional) - Reasoning/thinking process (used by Qwen3 format)

Formatters transform these into chat-formatted strings with proper special tokens.

**Training Mode Requirements**:
- **ORPO Mode**: Requires all three fields (`prompt`, `chosen`, `rejected`) for preference optimization
- **SFT Mode**: Only uses `prompt` and `chosen` fields. The `rejected` field is ignored if present.

**Reasoning Field**: When using the Qwen3 format, if a `reasoning` column is present, it will be wrapped in `<think>` tags and prepended to both the chosen and rejected responses. This allows training models with explicit reasoning steps.

**Messages Format Support** (New in v1.3):

Merlina now automatically detects and converts datasets in the common "messages" format used by many chat datasets:

```json
{
  "messages": [
    {"role": "system", "content": "You are a helpful assistant"},
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "content": "Hi there!"},
    {"role": "user", "content": "How are you?"},
    {"role": "assistant", "content": "I'm doing well!"}
  ]
}
```

**Conversion Logic**:
- System messages are extracted into the `system` field
- All user messages are combined into the `prompt` field (multi-turn conversations separated by double newlines)
- All assistant messages are combined into the `chosen` field (multi-turn responses separated by double newlines)
- The conversion happens automatically after loading and before column mapping (when enabled)
- Best suited for **SFT mode** since the format doesn't include rejected responses
- **Can be toggled on/off**: In the UI, when inspecting dataset columns, if a "messages" column is detected, a toggle checkbox appears to enable/disable automatic conversion
- API parameter: `convert_messages_format` (default: `true`) in DatasetConfig

**Example Conversion**:
```python
# Input (messages format)
{"messages": [
    {"role": "user", "content": "Who developed you?"},
    {"role": "assistant", "content": "I'm a language model finetuned by Schneewolf Labs."}
]}

# Output (standard format)
{
    "prompt": "Who developed you?",
    "chosen": "I'm a language model finetuined by Schneewolf Labs.",
    "system": ""
}
```

**Multi-turn Example**:
```python
# Input (multi-turn messages)
{"messages": [
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "content": "Hi!"},
    {"role": "user", "content": "How are you?"},
    {"role": "assistant", "content": "Great!"}
]}

# Output (combined)
{
    "prompt": "Hello\n\nHow are you?",
    "chosen": "Hi!\n\nGreat!",
    "system": ""
}
```

The messages format is automatically detected and converted with no additional configuration required. Simply load your dataset and Merlina will handle the conversion transparently.

### Model Loading

Merlina supports loading models from two sources:

**1. HuggingFace Hub** (default)
- Use standard HuggingFace model IDs: `"meta-llama/Meta-Llama-3-8B-Instruct"`
- Format: `organization/model-name`
- Automatically downloads models from huggingface.co
- Gated models (like Llama) require `hf_token` in configuration

**2. Local Directory Paths**
- Use absolute paths: `"/home/user/models/my-llama-model"`
- Use relative paths: `"./models/my-model"` or `"../models/my-model"`
- Model directory must contain required files (config.json, model weights)
- Useful for pre-downloaded models or custom fine-tuned models

**Path Detection Logic** (see `src/preflight_checks.py:is_local_model_path()`)
- Paths starting with `/`, `./`, or `../` are treated as local
- Paths with multiple slashes (e.g., `models/sub/folder`) are treated as local
- Paths with backslashes (Windows) are treated as local
- Existing directories with model files (config.json, *.safetensors) are treated as local
- Format `org/model` with single slash is treated as HuggingFace ID

**Pre-flight Validation**:
- Local paths: Validates directory exists and contains config.json
- HuggingFace models: Checks for gated models and required tokens
- Both: Automatically detected via `is_local_model_path()` function

### Model Type Detection (VLM Support)

Merlina supports both text-only LLMs and vision-language models (VLMs). The `model_type` configuration parameter controls which AutoModel class is used for loading:

- **`auto`** (default): Auto-detects by checking the model's config for `vision_config` or VLM architecture patterns (`ForConditionalGeneration`, `ForVision`, `ImageText`). Works for most models.
- **`causal_lm`**: Forces `AutoModelForCausalLM` (text-only LLM).
- **`vlm`**: Forces `AutoModelForVision2Seq` (vision-language model). Use this for models like Qwen-VL, LLaVA, etc. to preserve vision capabilities.

**Why this matters**: Using `AutoModelForCausalLM` on a VLM (e.g., `Qwen3_5ForConditionalGeneration`) causes transformers to load the text-only variant (`Qwen3_5ForCausalLM`), stripping vision components.

**Implementation**: `_detect_is_vlm()` and `_get_auto_model_class()` in `src/training_runner.py`. Both model loading (for training) and model reloading (for LoRA merge before upload) use the correct class.

### Job Queue System

Jobs are managed through a priority queue system with configurable concurrency:

**Job States:**
- `queued` - Job waiting in queue for execution
- `running`/`initializing`/`loading_model`/`loading_dataset`/`training` - Job executing
- `completed` - Job finished successfully
- `failed` - Job failed with error
- `stopped` - Job stopped by user request
- `cancelled` - Job cancelled while in queue

**How it works (src/job_queue.py):**
- One `threading.Condition` guards two dicts: `_pending` (job_id -> `QueuedJob`) and `_running` (job_id -> worker thread). Every read or write of queue state happens under it; there is no separate heap to keep in sync.
- `max_concurrent_jobs` worker threads wait on the condition, pop the best pending job (HIGH first, then submission order) and run its callback. The DB write to `initializing` doubles as the existence check: a job whose row was deleted while it waited never runs.
- `submit()` writes `queued` to the DB *before* the job becomes visible to workers (so it can't overwrite the worker's `initializing`), and raises `ValueError` if the id is already queued or running.
- `cancel()` on a queued job removes it and writes `cancelled` immediately - it never waits for a worker. On a running job it sets `stop_requested` in the DB; whatever is executing the job (in-thread trainer callback, subprocess worker + `worker_monitor`, remote orchestrator) polls that flag.
- `remove()` / `remove_all_queued()` drop queued entries without touching the DB (used after the row was deleted). Removed entries release their config so API tokens don't linger.
- A job already claimed by a worker when its row is deleted may still run; its status writes become no-ops. Deleting a running job's row is not a stop - call `/stop` first.
- `shutdown()` stops accepting work and lets workers finish their current job; anything still queued stays `queued` in the DB for the restart reconciler.
- Local and remote jobs use separate `JobQueue` instances (`job_queue`, `remote_job_queue`); `_queue_holding(job_id)` in `merlina.py` finds the one tracking a job.

**Subprocess monitoring (src/worker_monitor.py):**
- `run_training_distributed` launches `accelerate launch src/train_worker.py` in its own session and records `worker_pid` / `progress_file` on the job, then calls `monitor_worker()`. The same function is used by `worker_reattach.py` after a restart, so the two paths cannot drift.
- The loop: forward a stop request as SIGTERM to the process group (SIGKILL after `STOP_GRACE_SECONDS`), tail the JSONL progress file into `websocket_manager.publish()`, and on exit mark the job `failed` if it is not already in a terminal status, clear the pid, and delete the run directory. Per-iteration errors (e.g. a locked DB) are logged and never end the loop while the worker lives.
- The worker owns its DB writes (status, metrics); the progress file only feeds live WebSocket clients.

**Queue Features:**
- Priority levels: LOW, NORMAL, HIGH (higher priority jobs run first)
- Configurable max concurrent jobs (default: 1)
- Job cancellation support (queued or running)
- Queue position tracking

**Configuration:**
- `MAX_CONCURRENT_JOBS` in `.env` (default: 1)
- Set to 1 for single GPU to prevent OOM
- Increase for multi-GPU systems with sufficient VRAM

**Key Classes:**
- `JobQueue` (src/job_queue.py) - Main queue manager
- `QueuedJob` - Represents a job in the queue
- `JobPriority` - Enum for priority levels

### Training Modes

Merlina supports multiple training modes, selectable via the `training_mode` configuration parameter:

**1. ORPO (Odds Ratio Preference Optimization)** - Default
- Requires: `prompt`, `chosen`, and `rejected` fields
- Combines supervised learning with odds-ratio preference optimization in a single pass — no reference model needed
- Parameters: `beta`

**2. DPO (Direct Preference Optimization)**
- Requires: `prompt`, `chosen`, and `rejected` fields
- Directly optimizes the policy to prefer chosen over rejected responses using log-ratio trick
- Parameters: `beta`, `label_smoothing`

**3. SimPO (Simple Preference Optimization)**
- Requires: `prompt`, `chosen`, and `rejected` fields
- Reference-free DPO variant with length-normalized rewards and configurable margin
- Parameters: `beta`, `gamma`

**4. CPO (Contrastive Preference Optimization)**
- Requires: `prompt`, `chosen`, and `rejected` fields
- Reference-free contrastive learning on preference pairs
- Parameters: `beta`, `label_smoothing`

**5. IPO (Identity Preference Optimization)**
- Requires: `prompt`, `chosen`, and `rejected` fields
- Squared-loss variant of DPO, more robust to noisy preferences
- Parameters: `beta`

**6. KTO (Kahneman-Tversky Optimization)**
- Requires: `prompt` and `chosen` fields. `rejected` is optional.
- Uses prospect theory with unpaired binary feedback (good/bad)
- Automatically splits chosen/rejected pairs into separate positive/negative examples
- Works with SFT-style datasets (all positive) or preference datasets (split into positive/negative)
- Best for: When you have binary feedback signals or want to use preference data without strict pairing
- Parameters: `beta`

**7. SFT (Supervised Fine-Tuning)**
- Requires: `prompt` and `chosen` fields only (rejected field ignored)
- Traditional supervised learning on chosen responses
- Best for: General instruction following, adapting to new tasks, style transfer
- Parameters: Does not use `beta` parameter

**Choosing a Mode**:
- Use **ORPO/DPO/SimPO/CPO/IPO** when you have paired chosen/rejected responses and want preference optimization
- Use **KTO** when you have binary feedback (thumbs up/down) or want to use preference data without strict pairing
- Use **SFT** when you only have good examples or want traditional fine-tuning

### Training Flow

1. User submits training config via POST /train with optional priority
2. Job created with unique job_id and added to queue
3. Worker thread picks up job when slot available
4. `run_training()` executes:
   - Load model and tokenizer with optional 4-bit quantization
   - Create DatasetPipeline with appropriate loader and formatter
   - Call `pipeline.prepare()` to get formatted train/eval datasets
   - Setup LoRA config (if enabled)
   - Choose trainer based on `training_mode`:
     - **Preference Modes (ORPO/DPO/SimPO/CPO/IPO)**: Tokenize chosen/rejected pairs, train with preference loss
     - **KTO Mode**: Split chosen/rejected into unpaired examples with binary labels, train with KTO loss
     - **SFT Mode**: Train with supervised fine-tuning (uses only chosen)
   - Save to ./models/{output_name}
   - Optionally merge and push to HuggingFace Hub
4. Frontend polls GET /status/{job_id} for progress updates

### API Endpoints

**Training**
- POST /train?priority=normal - Submit training job to queue (priority: low/normal/high)
- GET /status/{job_id} - Get job progress and queue status
- GET /jobs - List all jobs
- POST /jobs/{job_id}/stop - Cancel queued job or stop running job

**Queue Management**
- GET /queue/status - Get overall queue statistics and job lists
- GET /queue/jobs - List queued and running jobs with positions

**Dataset Management**
- POST /dataset/preview - Preview raw dataset (10 samples)
- POST /dataset/preview-formatted - Preview with formatting applied (5 samples)
- POST /dataset/upload-file - Upload file, returns dataset_id
- GET /dataset/uploads - List uploaded datasets

## Important Implementation Notes

### Tool-calling datasets

Datasets with a `tools` column and assistant turns carrying `tool_calls` (content is `null`)
require the target model's tokenizer, and `format_type: "tokenizer"` with `model_name` set.

**Never hardcode the tool-call encoding.** It differs between model families, and the difference is
invisible until inference:

- Hermes / Qwen2: `<tool_call>{"name": ..., "arguments": ...}</tool_call>`
- Qwen3.5: `<tool_call><function=name><parameter=key>value</parameter></function></tool_call>`

Train one and prompt the other and the model's calls never parse, while the loss curve looks
completely healthy. `dataset_handlers/tool_calls.py` renders every piece through the tokenizer's
own template and asserts the flattened strings re-template to the native rendering byte for byte;
it raises rather than guessing when no tokenizer is available.

Preview auto-loads the tokenizer when `model_name` is set, caching it the same way
`POST /model/preload` does. Preloading first makes the first preview instant.

Sequence length is worth checking before training on this kind of data: the tool call sits at the
*end* of each example, so a `max_length` below the p100 token count silently truncates the label
and trains on nothing. The default 2048 truncated 100% of one real tool-calling dataset.

### Tokenizer Format

When using `format_type: "tokenizer"`, the system automatically uses the model's native chat template from `tokenizer_config.json`. This is the recommended approach as it ensures format compatibility with the base model.

The TokenizerFormatter:
- Uses `tokenizer.apply_chat_template()` with message dictionaries
- Adds generation prompt for the prompt field
- Extracts proper suffix formatting for chosen/rejected responses
- Falls back to simple concatenation if chat_template is missing

### Memory Management

The training function includes explicit cleanup:
```python
del trainer, model
gc.collect()
torch.cuda.empty_cache()
```

This is critical for running multiple sequential training jobs.

### Unified-Memory Protection (DGX Spark / Grace-Blackwell)

On unified-memory machines (NVIDIA GB10 "DGX Spark", GH200/GB200, Jetson) the
GPU and system RAM share one physical pool. A training memory spike there does
**not** raise a clean CUDA OOM — the allocator grows into RAM the OS needs and
the whole machine locks up or gets OOM-killed. `src/memory_guard.py` defends
against this with three layers, all inert on discrete-GPU systems:

1. **Allocator cap** — `torch.cuda.set_per_process_memory_fraction()` keeps a
   reserve (`MEMORY_GUARD_RESERVE_GB`, default 12 GB, capped at 25% of the
   pool) off-limits, so spikes fail as ordinary catchable OOMs.
2. **Watchdog** — a per-job thread samples free system RAM. Below the soft
   floor (`MEMORY_GUARD_SOFT_FREE_GB`, 8 GB) it first **reclaims** the CUDA
   allocator's reserved-but-unallocated cache (`reclaim_cuda_cache()` —
   post-eval slack is the classic multi-GB offender) and only calls
   `trainer.request_stop()` (graceful, checkpoint saved) if free RAM is
   still under the floor, or if pressure returns within
   `MEMORY_GUARD_RECLAIM_COOLDOWN_SECONDS` (60 s) of the last reclaim.
   Below the hard floor (`MEMORY_GUARD_HARD_FREE_GB`, 3 GB) it raises
   `MemoryPressureAbort` in the training thread with no reclaim attempt.
   Floors auto-scale down on small boards. As a proactive complement, all
   three trainer paths (`training_runner`, `train_worker`,
   `training_runner_vlm`) add an `EvalMemoryTeardownCallback` when the
   guard is active, which empties the allocator cache right after each
   eval pass — so the slack never reads as memory pressure at all.
3. **Forensic log** — every sample is appended and fsync'd to
   `data/memory_guard.log`, so a post-reboot investigation has the memory
   timeline the crashed kernel can't give you. Check this file (and `dmesg`)
   first when diagnosing a Spark that went down mid-training.

Detection is automatic (GPU name match, or GPU total memory ≈ system RAM);
override with `UNIFIED_MEMORY=true/false` in `.env`. Integration points: the
runners create a `TrainingMemoryGuard` per job (`install()` before model load,
`set_trainer()` after trainer construction, `set_trainer(None)` **before**
`del trainer` — the guard holds a strong reference — and `shutdown()` in the
`finally` block). Pre-flight `_check_vram` budgets against actually-free
shared-pool memory minus the reserve on these systems. Tests:
`tests/test_memory_guard.py` (no GPU required).

### 4-bit Quantization

When `use_4bit=True`:
- Uses BitsAndBytesConfig with NF4 quantization
- Model prepared with `prepare_model_for_kbit_training()`
- Significantly reduces VRAM requirements (7B model: ~10GB instead of ~28GB)

### Flash Attention

Automatically enabled for GPUs with compute capability >= 8 (Ampere and newer). Falls back to "eager" attention for older GPUs.

### LoRA Merge with `modules_to_save` (embeddings / repurposed tokens)

Findings from a real run (A0i-12B finetune that repurposed reserved tokenizer
slots for `<think>`/`</think>` instead of resizing the vocab):

- The merge path is `gguf_exporter.merge_lora_to_directory()` (also used by
  `_run_background_upload` when `merge_lora_before_upload=True`): it reloads the
  base on CPU in bf16 and calls
  `PeftModel.from_pretrained(base, adapter).merge_and_unload()`.
- With `modules_to_save=["embed_tokens","lm_head"]`, `merge_and_unload()`
  correctly **replaces** both matrices with the trained copies (not just folds
  LoRA deltas). Verified by row-level diff against the adapter's saved
  `base_model.model.model.embed_tokens.weight` /
  `base_model.model.lm_head.weight`.
- **Benign warning:** PEFT ≥0.19 emits `Model has tie_word_embeddings=True and a
  tied layer is part of the adapter ... ensure_weight_tying not set` whenever
  both `embed_tokens` and `lm_head` are in `modules_to_save`. For an **untied**
  base (`config.tie_word_embeddings=false`, e.g. Mistral-Nemo / A0i) this is a
  false alarm: post-merge `embed_tokens.weight != lm_head.weight`
  (cosine ≈ 0.01) and both keep their independently-trained values. Do **not**
  set `ensure_weight_tying=True` for untied models — that would corrupt
  `lm_head` by tying it back to `embed_tokens`.
- For a **tied** base, having both layers in `modules_to_save` is ambiguous on
  merge — add the tied embedding only once, or verify tying explicitly.
- Repurposed special tokens + a custom `chat_template.jinja` survive the merge
  (tokenizer is saved from the adapter dir, falling back to base). Repurposing
  reserved slots in place keeps token IDs fixed, so the embedding matrix is
  **not** resized.

**Gap / recommendation:** there is no post-merge sanity check before upload.
Add a lightweight guard in `merge_lora_to_directory()` after
`merge_and_unload()`:
- if the base's `tie_word_embeddings` is false, assert input-embedding weights
  are not byte-identical to output-embedding weights (catches accidental tying
  before it reaches the Hub);
- optionally a 1-prompt greedy generation smoke (non-empty, terminates).

### HuggingFace Hub Privacy Control

When pushing models to HuggingFace Hub (`push_to_hub=True`):
- `hf_hub_private=True` (default): Creates **private repository** (only you can access)
- `hf_hub_private=False`: Creates **public repository** (anyone can access)
- Both model and tokenizer are pushed with the same privacy setting
- Requires valid `hf_token` for authentication
- Repository visibility can be changed later on HuggingFace.co

**Best Practices:**
- Use private repositories for proprietary or experimental models
- Use public repositories for open-source contributions
- Never commit HF tokens to version control
- Use tokens with appropriate write permissions

## Remote Execution (src/remote/)

Remote mode turns a locally-running Merlina into a control plane for rented
compute: it provisions instances on the user's own provider account
(bring-your-own `RUNPOD_API_KEY`), runs pipeline stages on them, and tears
them down. Enabled per-job via the `TrainingConfig.remote` block (API-only;
no form UI yet — `form_config.js` emits `remote: null`).

**Architecture — piecemeal stages over an artifact store:**

- `spec.py` — pure dataclasses (GpuOffer, InstanceSpec, ModelSpecs,
  SizingDecision, StagePlan, RemotePlan). Zero ML/HTTP deps.
- `sizing.py` — MoE-aware sizing: reads the model's real `config.json`
  (DeepSeek-V3-style MoE fields → Kimi-K2 sizes correctly at ~1T total /
  ~32B active), adapts it to a `ModelProfile` and estimates VRAM through
  the shared `src/vram_estimator.py` (same estimator as local pre-flight —
  don't fork a second formula here), sizes disk, picks the cheapest
  feasible GPU type/count. Single-GPU fit wins; otherwise model-parallel across N GPUs
  (maps to `multi_gpu_strategy="single"` → `device_map=auto`).
- `plan.py` — builds the stage plan: `train` (remote GPU) → `merge`
  (local / separate instance / skip). `merge_strategy="auto"` skips the
  merge above ~80 GB native weights (adapter-only is the practical format
  for 1T-class bases).
- `artifacts.py` — `ArtifactStore` handoff between stages (`HFHubArtifactStore`:
  private repo per run; `LocalArtifactStore` for tests). Stages never copy
  files to each other directly, which is what lets them run on different
  machines/providers.
- `providers/` — `ComputeProvider` ABC + `RunPodProvider` (REST API v2
  for pods and the GPU catalog; v1 and GraphQL are retired; defensive parsing). Termination is idempotent and always attempted in a
  `finally` (opt-out: `remote.keep_instance_on_failure`). A failing artifact
  push is retried *by the worker* (`worker_entry._push_with_retry`), which holds
  the instance for up to `remote.upload_hold_hours` while the controller stays
  in charge; `push_error` in `/status` is mirrored to the job's `upload_error`.
- `providers/tinker.py` — Tinker (Thinking Machines Lab) is a hosted LoRA
  API, not an instance rental, so it does **not** go through the
  orchestrator: `_make_training_callback` routes `remote.provider="tinker"`
  to `run_training_tinker`, and `/remote/plan` returns `build_tinker_plan`.
  SFT/DPO only. `TinkerProvider.service_client()` is the single gate to the
  paid API and refuses unless `TINKER_LIVE_ENABLED=true` and
  `TINKER_API_KEY` are set; the `tinker` SDK is lazily imported. Live runs
  fail closed on cost: no cap (`remote.max_cost_usd`, else
  `TINKER_MAX_COST_USD`), no estimate, or estimate over the cap → refused
  before `service_client()`; `_train_loop` stops at the cap with state saved.
  Tests (`tests/test_remote_provider_tinker.py`) fake the SDK — never call it.
  Setup calls run under a watchdog (`_within`): a billing-blocked account
  gets 402s the SDK retries forever.
  `providers/tinker_conversations.py` renders `messages` rows (multi-turn,
  tool calls) whole with the chat template and masks loss per assistant
  turn via prefix renders that must be exact token prefixes (never guess).
  No per-model layout overrides: the HF template's text is the truth
  (Inkling: tool declaration first, tool names by `tool_call_id`). For
  `thinkingmachines/*` the text is encoded with Tinker's tokenizer
  (`TinkerIdsTokenizer`, from tml_tokenizers/tml_renderers) when installed,
  since HF ids differ on some punctuation runs; otherwise HF ids + a plan
  warning. `tests/test_tinker_conversations.py` checks tokens and weights
  against the real cookbook renderer (skipped if unavailable).
- `src/tinker_export.py` (CLI `merlina tinker export|ls`) — Tinker run ->
  cookbook download + PEFT conversion -> `models/<name>` on storage tiers
  (`S3ArtifactStore` with each tier's own fs) and/or the Hub -> verify by
  sha256 -> delete every checkpoint of the run on Tinker. Nothing is
  deleted unless every destination verified. Tests fake REST/S3/Hub.
- `orchestrator.py` — `run_training_remote(...)`, the remote sibling of
  `run_training_sync` (dispatched in `_make_training_callback`). Polls the
  worker, mirrors status/metrics into JobManager + WebSockets, enforces
  `max_runtime_hours`, forwards stop requests, pulls the adapter home.
  No torch imports — keep it that way.
- `worker_entry.py` — runs ON the instance (`python -m src.remote.worker_entry`;
  job arrives base64-encoded in `MERLINA_REMOTE_JOB_B64`). Reuses the
  existing training pipeline against a local SQLite DB and serves progress
  over a token-authenticated HTTP endpoint (`X-Merlina-Worker-Token`) that
  the control plane polls through the provider's port proxy — pull-only, so
  the user's machine needs no public address. Module top level must stay
  ML-import-free (heavy imports live inside the stage functions).

**Other touch points:** remote jobs use their own `JobQueue`
(`remote_job_queue`, `REMOTE_MAX_CONCURRENT_JOBS`) so they never contend
with local GPU slots; preflight has a remote branch (`_check_remote_config`)
that skips local GPU/VRAM/disk checks; endpoints `POST /remote/plan`
(preview sizing without provisioning) and `GET /remote/offers`.

**Remote inference (serve stage):** `src/remote/inference.py` (request
models + `build_serve_plan`, backing `POST /remote/inference/plan`),
`run_inference_remote` in `orchestrator.py`, `serve_worker.py` (on the
instance: vLLM subprocess on loopback + API-key proxy on :8001),
`sessions.py` (`remote_inference_sessions` table, in-memory API keys, and
the `with_inference_sessions` bridge the reconciler needs so live serve pods
aren't mistaken for deleted jobs). Serve sizing (`estimate_serve_vram_gb`)
uses real checkpoint bytes + KV cache, not the training estimator.
`Dockerfile.serve` copies only the serve worker's import surface, so keep
`serve_worker.py` stdlib-only, and add any new module it imports to the
Dockerfile (`tests/test_remote_serve_image.py` enforces this). Guide:
`docs/user/remote-inference.md`.

**Limitations (current):** HF Hub datasets/models only (uploads and local
paths don't travel), text-LLM modes only, on-demand instances only (no
spot/resume). Tests: `tests/test_remote_*.py` (all run without network or
GPUs via fake providers/stores/workers). User guide:
`docs/user/remote-training.md`.

### HuggingFace Namespace (Org) Selection

`output_name` is a bare model name — it also names the local directory under
`./models/` — so an upload has to decide *whose* namespace the repo belongs to.
`hf_namespace` (on `TrainingConfig`, `UploadJobRequest`, and
`ModelUploadRequest`) holds the org or account to publish under; empty means the
token owner's personal account. `POST /hf/namespaces` lists what a token can
publish to (account + orgs, with `can_write` flagging read-only memberships) so
the UI can offer a picker instead of asking people to type an org name.

**The rule every upload path follows** (`src/hf_namespaces.py`):

1. `resolve_hub_repo_id(output_name, hf_namespace)` — an `output_name` that
   already contains a `/` wins; otherwise the namespace is prefixed; otherwise
   the bare name is passed through.
2. Call `create_repo()` with that id, then **use the `repo_id` it returns for
   every subsequent call**. `create_repo()` resolves a bare name against the
   token's account, but `upload_folder()` resolves nothing — passing the bare
   name to the upload is what produced
   `RepositoryNotFoundError: 404 ... /api/models/<name>/preupload/main`.

Both upload paths (`src/training_runner.py:_run_background_upload` and
`src/train_worker.py:_do_hub_upload`) do this, and the resolved id is what the
README upload, the config image, and the `upload_state.json` record all use.
Pre-flight (`_check_hf_namespace`) warns — never blocks — when the chosen
namespace isn't one the token belongs to, or when the role there looks
read-only.

## Artemis VLM (Project Artemis — multimodal extension)

The ArtemisVLM model classes live in the **standalone `artemis-vlm` package** ([Schneewolf-Labs/Artemis](https://github.com/Schneewolf-Labs/Artemis)) — a LLaVA-style graft that adds vision-language capability to any A-series (or any `MistralForCausalLM`-class) decoder. The package is `pip install`-ed via `requirements.txt` and imported as `from artemis_vlm import ...`.

Architecture and API documentation is in the Artemis repo's README; this section covers the Merlina-side integration only.

### Architecture (Path B — vision around the decoder, not surgery on it)

- `Qwen3VLVisionModel` (SigLIP-2-based ViT + its patch merger) → fresh 2-layer MLP projector (`vision out_hidden_size → text hidden_size`) → features spliced at `<|image_pad|>` (id 22 in the A-series tokenizer) → the language decoder **byte-for-byte unchanged** (vanilla 1-D RoPE, no MRoPE/DeepStack).
- Deliberately *not* Qwen3-VL's decoder mods — this is the LLaVA chassis with Qwen3-VL's vision tower, sized to A-series dims. The whole point is that the text capabilities (reasoning, tool calling, persona) are preserved by construction: the decoder doesn't change.

### Merlina-side integration (`src/training_runner_vlm.py`)

- `run_vlm_training_sync(job_id, config, ...)` — parallel narrow path to `run_training_sync`. Mirrors the WebSocket / JobManager / GPU-cleanup lifecycle but assembles the VLM from `artemis_vlm.ArtemisVLMForConditionalGeneration.from_a2_and_vision(...)` and uses `artemis_vlm.ArtemisDataCollator` + `artemis_vlm.artemis_loss_fn` with grimoire.
- Early dispatch in `run_training_sync` (`if config.training_mode.lower().startswith("vlm_"): return run_vlm_training_sync(...)`) routes `vlm_stage1` / `vlm_stage2` modes to the VLM runner. Text-mode branches are untouched.
- `_ArtemisImageCaptionAdapter` lazy-decodes HF image-caption datasets. Together with the `streaming: true` option on `TrainingConfig`, it materializes only `dataset.max_samples` rows from the source — essential for huge sharded webdataset corpora like `BLIP3o-Pretrain-Long-Caption` (2891 shards).

### API surface (`merlina.py` Pydantic `TrainingConfig`)

The following fields are accepted when `training_mode` starts with `vlm_`:

- `vision_model_id` (HF id of the source VLM, default `Qwen/Qwen3-VL-2B-Instruct`)
- `stage` (`stage1` | `stage2`)
- `unfreeze_vision_top_n` (default 0)
- `image_token_id` (default 22, matching the A-series repurposed-reserved-token layout)
- `min_pixels` / `max_pixels` (dynamic-resolution caps)
- `image_column` / `caption_column` (override dataset columns)
- `instruction` (user-side prompt paired with each image)
- `streaming` (essential for sharded webdataset corpora — see above)

### Two-stage training recipe

- **Stage-1 — projector alignment**: `set_training_stage("stage1")` → ViT + decoder frozen, only the ~45M projector trains. LLaVA-style hyperparams: `lr ~1e-3`, plain AdamW, cosine, no weight decay, `gradient_checkpointing=False` (Stage-1 doesn't need it — the decoder is frozen so activations are cheaper than you'd think).
- **Stage-2 — multimodal instruction FFT**: `set_training_stage("stage2")` → projector + decoder trainable, ViT frozen. `paged_adamw_8bit`, `gradient_checkpointing=True`, `lr ~5e-6` (lower than text-only FFT — protects more capability axes), single epoch, **with heavy text rehearsal** mixed in via `additional_sources` to keep reasoning / tools / identity alive (same durability recipe that protected A2's identity through tool training).

### Smoke test (`tests/test_artemis_runner.py`)

End-to-end smoke for the Merlina runner glue (synthetic 16-row image+caption set, drives `run_vlm_training_sync`, asserts finite loss + saved checkpoint + terminal `status=completed`). The model-class smoke tests (model assembly, processor, collator, staged-freeze + generate) live in the Artemis repo (`tests/test_artemis_*.py` there) and are run from there. Same `pytest`-collection-skip pattern is used in both.

## Testing Strategy

Tests are structured for independent execution (not using pytest fixtures):
- Each test file can run standalone: `python tests/test_*.py`
- Tests use `sys.path.insert(0, '/path/to/merlina')` for imports
- Fixtures stored in `tests/fixtures/` directory
- Test data: `tests/fixtures/test_dataset.json`

### Frontend Tests

Playwright-based integration tests live in `tests/frontend/` (`test_integration.spec.mjs`, `test_ui.mjs`, `test_api.mjs`, `test_validation.mjs`, `test_theme.mjs`). They drive the real UI against `serve_for_tests.py`, which mocks ML dependencies so the server can boot without torch/transformers.

**When you change anything in `frontend/` (index.html, CSS, or JS), update the corresponding frontend tests in the same change.** This includes:
- Renaming, removing, or restructuring DOM elements — update selectors in the specs
- Changing default states (what's visible/hidden on load) — update the assertions
- Reworking flows (e.g. unifying primary/additional datasets into one list) — rewrite the affected describe blocks rather than leaving them pointing at dead IDs
- Adding new user-facing behavior — add a test for it

Don't land frontend changes that leave the specs referencing IDs or classes that no longer exist. A quick `grep -rn '#old-id' tests/frontend/` before committing catches most of these.

## Common Workflows

### Adding a New Dataset Formatter

1. Create formatter class in `dataset_handlers/formatters.py`:
```python
class NewFormatter(DatasetFormatter):
    def format(self, row: dict) -> dict:
        # Transform row to chat format
        return {"prompt": ..., "chosen": ..., "rejected": ...}

    def get_format_info(self) -> dict:
        return {"format_type": "new_format", ...}
```

2. Add case to `get_formatter()` factory function
3. Update frontend dropdown in `frontend/index.html`
4. Create test in `tests/test_*.py`

### Adding a New Dataset Loader

1. Create loader class in `dataset_handlers/loaders.py`:
```python
class NewLoader(DatasetLoader):
    def load(self) -> Dataset:
        # Load from your source
        return dataset

    def get_source_info(self) -> dict:
        return {"source_type": "new_source", ...}
```

2. Add handling in `run_training()` and preview endpoints in `merlina.py`
3. Update Pydantic models if needed
4. Add UI controls in frontend

### Modifying Training Parameters

ORPO-specific parameters are in the `ORPOConfig` class:
- `beta` - Controls preference optimization strength (higher = stronger preference)
- `max_length` - Total sequence length (prompt + completion)
- `max_prompt_length` - Prompt token budget; `null` (default) = auto, i.e. `max_length` minus each row's response (response capped at half). Over-long prompts keep their end. See `src/prompt_budget.py`.
- `prompt_truncation_tolerance` - Fraction of training rows allowed to lose prompt tokens before the job fails with a report (default 0.1)
- `max_completion_length` - Calculated automatically

LoRA parameters are in `LoraConfig`:
- `r` - Rank (controls adapter size)
- `lora_alpha` - Scaling factor (typically 2x rank)
- `target_modules` - Which layers to apply LoRA (q_proj, v_proj, etc.)

## Core Runtime Subsystems

### Persistent Job Storage (job_manager.py)

Jobs are now stored in SQLite database (`./data/jobs.db`) and persist across server restarts.

**Key classes:**
- `JobManager` - Main interface for job CRUD operations
- `JobRecord` - Dataclass representing a job with all fields

**Important methods:**
- `create_job(job_id, config)` - Create new job
- `update_job(job_id, **kwargs)` - Update job fields
- `get_job(job_id)` - Retrieve job
- `list_jobs(status, limit, offset)` - Query jobs with filtering
- `add_metric(job_id, step, loss, ...)` - Record training metrics
- `get_metrics(job_id)` - Retrieve time-series metrics

**Database schema:**
- `jobs` table - Main job records
- `training_metrics` table - Time-series training data

### WebSocket Real-time Updates (websocket_manager.py)

Live training updates via WebSocket connections.

**Key class:**
- `WebSocketManager` - Manages connections and broadcasts

**Publishing from worker threads:** the server binds its event loop at startup (`websocket_manager.bind_loop(loop)`); any thread can then call `websocket_manager.publish(job_id, message)` or `websocket_manager.schedule(coro)` and the send hops onto the loop. With no loop bound (tests, CLI) messages are dropped silently. The `send_*` coroutines remain for code already on the loop; `training_runner.send_websocket_update(coro, loop)` is a thin wrapper over `schedule`.

**Message types sent to clients:**
- `status_update` - Training status, progress, loss, GPU memory
- `metrics` - Detailed metrics at specific steps
- `completed` - Training finished successfully
- `error` - Training failed with error message

**WebSocket endpoint:**
- `GET /ws/{job_id}` - Connect to receive real-time updates

### Pre-flight Validation (preflight_checks.py)

Validates configuration before training to prevent wasted GPU time.

**Key class:**
- `PreflightValidator` - Runs all validation checks

**Checks performed:**
1. GPU availability and compute capability
2. VRAM estimation vs available memory
3. Disk space for checkpoints
4. Model access and gating (HF token check)
5. Dataset configuration validity
6. Training hyperparameter sanity checks
7. API token validation (W&B, HF)
8. Optional dependency checks (Flash Attention, xformers)

**Returns:**
- List of errors (blocking issues)
- List of warnings (recommendations)
- Detailed check results per category

### Enhanced Training Runner (training_runner.py)

New modular training function with WebSocket integration.

**Key features:**
- `WebSocketCallback` - Custom Grimoire callback (`TrainerCallback`) that broadcasts metrics
- Async WebSocket updates during training
- Better error handling and logging
- GPU memory tracking
- Metric persistence to database

**Functions:**
- `run_training_sync(job_id, config, job_manager, uploaded_datasets)` - Main training function
- Dispatched by the job queue worker (`JobQueue`)

## Project Structure

```
merlina/
├── merlina.py                    # Main FastAPI application
├── merlina_cli.py                # `merlina` CLI (serve, models, datasets, storage, tinker, config)
├── mcp_server.py                 # `merlina-mcp` Model Context Protocol server
├── config.py                     # Configuration management
├── storage_tiers.py              # Multi-tier S3/MinIO/R2 configuration
├── env_migration.py              # 2.x -> 3.x .env migration helper
├── version.py                    # Single source of truth for version metadata
├── bump_version.py               # SemVer bumping helper
├── Dockerfile                    # Training container (PyTorch 2.11 / CUDA 12.8)
├── Dockerfile.serve              # Remote vLLM inference worker container
├── .env                          # User configuration (gitignored)
├── .env.example                  # Configuration template
├── src/                          # Source modules
│   ├── job_manager.py            # Job persistence (SQLite, WAL)
│   ├── job_queue.py              # Priority queue + worker threads
│   ├── worker_monitor.py         # Subprocess progress/stop/exit loop
│   ├── worker_reattach.py        # Re-adopt workers after a restart
│   ├── websocket_manager.py      # WebSocket manager
│   ├── preflight_checks.py       # Pre-flight validation
│   ├── train_worker.py           # Distributed / multi-GPU FSDP training subprocess worker
│   ├── training_runner.py        # Text-LLM training (Grimoire) + sibling dispatcher
│   ├── training_runner_vlm.py    # Artemis VLM training (Grimoire-driven)
│   ├── training_runner_diffusion.py  # Diffusion image-LoRA training (Atelier-driven)
│   ├── gguf_exporter.py          # LoRA merge + GGUF convert/quantize pipeline
│   ├── llama_cpp_resolver.py     # llama.cpp binary discovery
│   ├── llama_server.py           # llama-server subprocess inference backend
│   ├── kessel_merge.py           # Model merging (SLERP/TIES/DARE/linear) + quantized merge
│   ├── disk_manager.py           # Disk analysis & safe deletion
│   ├── model_artifacts.py        # Artifact inventory & safe deletion
│   ├── remote/                   # Remote training & inference (RunPod, Tinker, vLLM, S3 artifacts)
│   └── hosted/                   # Wishcraft hosted control plane (identity, billing, advisor)
├── dataset_handlers/             # Dataset pipeline
│   ├── base.py
│   ├── loaders.py
│   ├── internal_store.py         # S3/MinIO/R2 dataset store (`swl://`)
│   ├── formatters.py
│   ├── messages_converter.py
│   ├── deduplication.py
│   └── factory.py
├── frontend/                     # Web UI (no build step)
├── docs/                         # User guides, developer design docs & runbooks
├── examples/                     # Example scripts & JSON configs
├── tests/                        # Python (pytest) & frontend (Node/Playwright) tests
└── data/                         # Runtime data
    └── jobs.db                   # SQLite database
```

## File Locations

- **Source code:** `src/` directory
- **Models:** `./models/{output_name}/`
- **Training artifacts:** `./results/{job_id}/`
- **Job database:** `./data/jobs.db` (SQLite)
- **Frontend:** `./frontend/`
- **Test fixtures:** `./tests/fixtures/`

## Configuration System

Merlina uses a centralized configuration system (`config.py`) with support for environment variables and `.env` files.

### Configuration Files

**`.env` file** (create from `.env.example`):
```bash
# Copy the example file to get started
cp .env.example .env

# Edit .env with your settings
nano .env
```

**Key Settings:**
- **Server:** `HOST`, `PORT`, `DOMAIN` - Server binding and public URL
- **Paths:** `DATA_DIR`, `MODELS_DIR`, `DATABASE_PATH` - Storage locations
- **External Services:** `WANDB_API_KEY`, `HF_TOKEN` - API keys for W&B and HuggingFace
- **System:** `CUDA_VISIBLE_DEVICES`, `LOG_LEVEL` - GPU selection and logging
- **Security:** `CORS_ORIGINS`, `MAX_UPLOAD_SIZE_MB` - Access control and limits

### Frontend URL Detection

The frontend automatically detects the API URL from the browser's current location using `window.location`. This means:
- Works on `localhost` during development
- Works on any production domain (e.g., `https://merlina.example.com`)
- Works behind reverse proxies
- Automatically handles HTTP/HTTPS and WebSocket protocols

No frontend configuration needed!

## New API Endpoints

**Validation:**
- `POST /validate` - Validate configuration before training
- `POST /estimate/vram` - Architecture-aware VRAM estimate with per-component breakdown (see `src/vram_estimator.py`; reads the model's real config.json, no GPU required)

**Job Management:**
- `GET /jobs/history?status=&limit=&offset=` - Get paginated job history
- `GET /jobs/{job_id}/metrics` - Get detailed training metrics
- `GET /stats` - Database and system statistics

**WebSocket:**
- `WebSocket /ws/{job_id}` - Real-time training updates

## Testing New Features

```bash
# Test validation
python examples/validate_and_train.py

# Monitor training via WebSocket
python examples/websocket_monitor.py <job_id>

# View job history and metrics
python examples/job_history.py
python examples/job_history.py <job_id>
```
