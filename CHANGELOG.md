# Changelog

All notable changes to Merlina will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Job activity at a glance in the sidebar.** The Jobs nav item shows a chip
  with the number of running jobs, and a red "!" when a job has failed since
  you last looked, including runs that trained fine but failed their Hub upload
  (their job card is marked "Upload failed"). Opening Jobs (or having that
  job's modal open) clears it. The job list now refreshes in the background instead of only on page load.
- `GET /jobs` includes `upload_error` for each job.
- **Remote runs no longer lose their weights to one failed push.** The worker
  retries pushing trained weights off the instance, then keeps the instance and
  keeps retrying for up to `remote.upload_hold_hours` (default 2, `0` disables)
  within `max_runtime_hours`. The sidebar "!" lights up while it is still
  fixable. Needs an updated worker image.

### Fixed

- **Hub upload failures in multi-GPU runs are recorded (`src/train_worker.py`).**
  The error was only logged, so the job looked like a clean success.
- Remote jobs no longer report "completed" to live clients while the worker is
  still pushing artifacts.

## [3.2.9] - 2026-12-26

### Fixed

- **Hopper/Blackwell cuDNN SDPA backward NaN guard (`src/utils.py`,
  `src/train_worker.py`, `src/training_runner.py`, `src/training_runner_vlm.py`).** Disable
  `torch.backends.cuda.enable_cudnn_sdp(False)` on SM90+ GPUs by default so
  masked/sparse SDPA attention uses FlashAttention or Memory-Efficient (CUTLASS)
  SDPA instead of the cuDNN SDPA backward kernels affected by `pytorch#196678`
  (`seq_len % 128 == 64` with explicit `attn_mask` and low-LSE / fully-masked
  rows on Hopper) and `pytorch#200406` (`head_dim == 256` with boolean masks on
  Blackwell). Set `MERLINA_ENABLE_CUDNN_SDP=1` to opt back in.

### Added

- **Non-finite loss early-abort guard (`src/trainer_metrics.py`,
  `src/train_worker.py`, `src/training_runner.py`, `src/training_runner_vlm.py`).** Track consecutive
  non-finite (`NaN`/`Inf`) training loss steps (synchronized across ranks via
  `all_reduce(MAX)` under DDP/FSDP) and abort training as `failed` after 2
  consecutive non-finite steps by default (`MERLINA_MAX_NONFINITE_STEPS=0` to
  disable), preventing runaway GPU burn and corrupted uploads.

## [3.2.8] - 2026-12-26

### Changed

- **FSDP shared-CPU offload for frozen PLE n-gram embeddings (`src/train_worker.py`,
  `src/training_runner.py`).** Keep frozen `Qwen4MoeTextNGramEmbedding.ngram_embedding`
  tables resident in shared file-backed CPU memory (`torch.UntypedStorage.from_file(..., shared=True)`)
  and exclude them from FSDP sharding/all-gather via `fsdp_plugin.ignored_modules` plus a
  guarded `param_init_fn` so non-zero ranks under `cpu_ram_efficient_loading` keep the
  shared CPU weight intact. Eliminates tens of GiB/GPU of peak FSDP VRAM pressure and CUDA
  allocator thrashing while preserving bit-exact `FULL_STATE_DICT` checkpoint saves. With
  oversized frozen tables off GPU, restores `fsdp_backward_prefetch=BACKWARD_PRE` and
  enables `fsdp_forward_prefetch=True` to overlap collectives with compute.

## [3.2.7] - 2026-12-25

### Fixed

- **FSDP CUDA allocator fragmentation & peak VRAM (`src/training_runner.py`).**
  Default `PYTORCH_ALLOC_CONF=expandable_segments:True` (and
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`) in distributed training
  subprocesses so large FSDP all-gather blocks (such as multi-GiB embedding /
  PLE layers) do not leave tens of GiB reserved-but-unallocated, and switch
  `fsdp_backward_prefetch` from `BACKWARD_PRE` to `BACKWARD_POST` to avoid
  overlapping large prefetches with live backward activations.

## [3.2.6] - 2026-12-25

### Fixed

- **PEP 668 / Ubuntu 24.04 Python packaging in PyTorch 2.11 Docker image (`Dockerfile`).**
  Added `ENV PIP_BREAK_SYSTEM_PACKAGES=1` and `python3-dev` to both build and
  runtime stages so `pip install` and `causal-conv1d` wheel builds succeed on
  the Ubuntu 24.04 system Python shipped in `pytorch/pytorch:2.11.0-cuda12.8-cudnn9`.

## [3.2.5] - 2026-12-25

### Changed

- **Docker base image upgraded to PyTorch 2.11.0 CUDA 12.8 (`Dockerfile`).**
  Brings native `torch.nn.functional.grouped_mm`, modern Triton for Hopper/Blackwell
  `flash-linear-attention` kernels, native `CudaDeviceProperties.memory_clock_rate`,
  and NCCL 2.26+ while keeping the same CUDA 12.8 driver baseline.

### Fixed

- **Distributed training observability & NCCL diagnostics (`src/training_runner.py`,
  `src/worker_monitor.py`, `src/train_worker.py`).** Set
  `TORCH_NCCL_ASYNC_ERROR_HANDLING=1` and `NCCL_DEBUG=WARN` on multi-GPU launches,
  mirror worker stdout/stderr to `worker.log` so unexpected exits surface trailing
  worker output in `job.error`, and record a step-1 progress heartbeat in
  `ProgressCallback.on_step_end` even when `logging_steps > 1`.

## [3.2.4] - 2026-12-25

### Fixed

- **MoE CUDA/ROCm device-strategy compatibility on PyTorch <= 2.8 (`src/utils.py`,
  `src/train_worker.py`, `src/training_runner.py`).** Guarded
  `transformers.integrations.moe._cuda_strategy` and `_rocm_strategy` when
  `torch._C._CudaDeviceProperties` lacks `memory_clock_rate` / `memory_bus_width`
  (added in PyTorch 2.9), preventing `AttributeError` on the first MoE forward pass
  in PyTorch 2.8 containers while preserving native `grouped_mm` training dispatch.

## [3.2.3] - 2026-12-25

### Fixed

- **Docker worker `brotli` upgrade (`Dockerfile`).** Bumped the explicit `brotli` floor from
  `>=1.1.0` to `>=1.2.0`. The base PyTorch conda image ships `brotli 1.1.0`, whose
  `Decompressor.process()` does not accept the `output_buffer_limit` keyword argument required by
  `httpx2` (`>=2.0`) when decoding brotli-compressed authenticated HuggingFace Hub responses.

## [3.2.2] - 2026-12-25

### Fixed

- **Remote Hub upload namespace resolution (`src/remote/worker_entry.py`, `src/remote/orchestrator.py`).**
  Remote full-FT direct uploads, remote merge uploads, and control-plane Hub publishes now resolve
  `hf_namespace` via `resolve_hub_repo_id()` and pass `create_repo()`'s authoritative `owner/repo`
  id into `upload_folder()`, fixing HTTP 404 failures when `output_name` is a bare model name.
- **Remote worker `HF_TOKEN` forwarding (`src/remote/orchestrator.py`).** `_worker_env()` now
  falls back to the server's configured `HF_TOKEN` via `resolve_hf_token()` when `config.hf_token`
  is omitted on a request.

## [3.2.1] - 2026-12-25

### Added

- **Qwen4 tokenizer dependencies (`requirements.txt`, `pyproject.toml`).** Adds `tiktoken>=0.7.0`
  and `xgrammar>=0.1.0` so custom `tiktoken`-backed tokenizers (including `Qwen/Qwen4-35B-A3B`)
  load cleanly inside the Docker image and fresh installs without dynamic-module import failures.

### Fixed

- **Auxiliary tokenizer and VLM processor preservation (`src/utils.py`).** `copy_aux_tokenizer_files()`
  now fetches `tokenizer-compat/*` and companion processor files (`preprocessor_config.json`,
  `processor_config.json`, `video_preprocessor_config.json`, `processing_*.py`) from HuggingFace
  when absent from a fresh worker's local cache, keeping saved full-FT checkpoints self-contained.
- **Full-FT remote container disk sizing and post-save cache cleanup (`src/remote/sizing.py`,
  `src/remote/worker_entry.py`).** Increases full-FT container disk headroom (`3.2× weights + 40 GB`)
  to accommodate base weights, full checkpoint saves, and `hf_xet` staging simultaneously, and
  reclaims the ephemeral worker's cached base-model downloads (`$HF_HOME/hub/models--*`) after
  full-FT save before pushing to HuggingFace Hub.

## [3.2.0] - 2026-12-25

### Added

- **Multi-GPU FSDP full fine-tuning (local and remote RunPod).** Adds
  `multi_gpu_strategy="fsdp"` (plus `fsdp_transformer_layer_cls`) across `TrainingConfig`, the
  frontend config builder / GPU selector, `training_runner.py` (`accelerate launch` with
  `FULL_SHARD`, `TRANSFORMER_BASED_WRAP`, `FULL_STATE_DICT`, `sync_module_states`,
  `cpu_ram_efficient_loading`, `use_orig_params`), and the remote planner/worker
  (`src/remote/plan.py`, `sizing.py`, `orchestrator.py`, `worker_entry.py`). Remote multi-GPU
  full-FT runs now auto-select FSDP, size container disk for full-weight checkpoints, skip the
  LoRA CPU merge stage when `use_lora=False`, and support direct HuggingFace Hub upload from
  the worker (#192).
- **Selective module freezing (`freeze_modules`) and `.safetensors` weight overlays (`weight_overlay`).**
  Forwards `freeze_modules` to `grimoire-rl>=2.3.0` and adds `apply_weight_overlay()` in
  `src/utils.py` to patch named tensors from a `.safetensors` file onto the base model prior to
  freezing/FSDP wrapping (meta-device safe on non-zero FSDP ranks), with upfront validation and
  remote artifact staging/restoring (#192).

### Changed

- **Require `grimoire-rl>=2.3.0`.** Picks up Grimoire's FSDP prepare-before-optimizer lifecycle,
  collective `save_model()` with `bfloat16`/`float16` dtype preservation, `freeze_modules`,
  Adafactor config wiring, and BF16 zero-row / unrouted-MoE NaN fixes.

### Fixed

- **FSDP distributed `save_model()` deadlock and CPU-RAM-efficient loading (`src/train_worker.py`).**
  Moves `trainer.save_model()` outside `if is_main:` so all ranks join the collective barrier
  and FSDP state-dict gather; initializes `accelerate.PartialState()` before model loading and
  builds a zero-RAM `meta`-device skeleton on non-zero FSDP ranks (`_build_fsdp_meta_skeleton`)
  so only rank 0 loads full weights into CPU RAM before `sync_module_states` broadcasts them;
  and sets `USE_HUB_KERNELS=0` under FSDP to prevent post-wrap layer mutation in `model.train()` (#192).
- **Remote worker container runtime dependencies (`Dockerfile`).** Installs `gcc` and
  `libc6-dev` in Stage 2 so Triton JIT can compile its CUDA driver shim at runtime, and upgrades
  `brotli>=1.1.0` over the base conda image's `1.0.9` (which broke `httpx2`'s `BrotliDecoder`
  on HuggingFace Hub downloads) (#192).

## [3.1.0] - 2026-12-24

### Added

- **Local multi-turn and tool-calling SFT with per-turn assistant loss masking.** Brings parity
  with the Tinker conversation path to local Grimoire SFT runs (`training_mode: "sft"`,
  `format_type: "tokenizer"`). OpenAI `messages` datasets (multi-turn dialogues, `tool_calls`,
  tool results, `reasoning_content`) are rendered once with the model's chat template and
  prefix-validated per assistant turn, masking `labels` with `-100` on every non-trained token.
  Adds shared `dataset.train_on` (`"all_assistant"` | `"last_assistant"`) for both local and
  Tinker runs while keeping `remote.train_on` backwards-compatible, records
  `job.metrics["conversations"]`, and closes parity gaps in `train_worker.py` (`eval_source`,
  `system_prompt`, `system_prompt_mode`, `tokenizer`) (#187).
- **Run provenance tracking.** Captures Merlina version + git commit/dirty flag, Grimoire
  version + editable commit/dirty flag, Python version, and key ML library versions in
  `job.metrics["provenance"]` across `local_sync`, `local_worker`, and `tinker` runs, and
  writes `<output_dir>/merlina_provenance.json` when local training saves an adapter or model
  (#186).
- **Tinker checkpoint TTL and MCP remote planning tools.** Adds optional
  `remote.checkpoint_ttl_seconds` (`>= 60`) and `TINKER_CHECKPOINT_TTL_SECONDS` so temporary
  Tinker checkpoints auto-expire instead of accruing storage charges, and exposes
  `list_remote_gpu_offers` (`GET /remote/offers`) and `plan_remote_training`
  (`POST /remote/plan`, with render/mask preview support) on the MCP server (#188).
- **Tinker: multi-turn and tool-calling rows.** With `format_type: "tokenizer"`, `messages`
  rows (system/user/assistant/tool, assistant `tool_calls`, optional `tools` schemas and
  `reasoning_content`) are no longer flattened on Tinker. Each conversation is rendered once
  with the chat template and loss goes on the assistant turns (`remote.train_on`:
  `"all_assistant"` default, or `"last_assistant"`). Turn spans come from prefix renders that
  must be exact token prefixes; rows where they aren't are errors, never guesses. Rows use the
  model's HF template as is (for Inkling: tool declaration first, tool names looked up by
  `tool_call_id`), which matches tinker-cookbook's `tml_v0` token for token for the same
  conversation (tested). DPO accepts a message-list
  `prompt` with string/message `chosen`/`rejected`. Rows that don't fit `max_length` are
  dropped (a trained turn is never cut) and count against `prompt_truncation_tolerance`.
- **Tinker: run id and plan preview.** Jobs record the Tinker training run id in
  `metrics.tinker.run_id`. `POST /remote/plan?preview_rows=N` (1-50) returns the first N rows
  rendered, split into trained / untrained segments with token counts; it never calls Tinker.
- **Tinker: token ids from Tinker's own tokenizer.** Text is still rendered with the HF chat
  template, but for `thinkingmachines/*` models it is encoded with Tinker's tokenizer when it
  is installed locally (it ships with tinker-cookbook), since the HF tokenizer splits some
  punctuation runs (e.g. `" ++++ +"`) into different ids. Without it the HF ids are used and
  the plan says so. The tokenizer parity check now covers every rendered row.
- **Tinker: `"all-linear"` in `target_modules`** now means attention + MLP + unembedding
  (Tinker's meaning); the plan shows `train_unembed` and why.
- **`dataset.format.reasoning_effort`.** Passed to the model's chat template as
  `reasoning_effort` (format `"tokenizer"`), e.g. Inkling's thinking-effort header. Unset
  keeps the template's default.
- **Tinker provider (SFT/DPO, dry run first).** `remote.provider: "tinker"` trains LoRA
  adapters on Thinking Machines Lab's hosted Tinker API instead of a rented GPU. Merlina
  tokenizes locally and drives `forward_backward` / `optim_step`; DPO uses a frozen
  reference snapshot and `forward_backward_custom`. Other modes, full fine-tuning and 4-bit
  are rejected up front. Live runs are off until `TINKER_LIVE_ENABLED=true`; until then
  `POST /remote/plan` and submitted jobs produce a dry-run plan (steps, tokens, estimated
  cost) without calling the API. The `tinker` SDK is optional and imported only for live runs.
  Live runs need a cost cap (`remote.max_cost_usd`, or `TINKER_MAX_COST_USD` as the server
  default) and fail closed without one. A run whose estimated upper-bound cost exceeds the cap,
  or can't be estimated, is refused before any API call. A running estimate stops training at
  the cap with state saved. A live run sends the tokenized training data to Thinking Machines.
  Tinker jobs interrupted by a server restart are marked failed on startup.
- **`merlina tinker export` / `merlina tinker ls`.** Gets a Tinker run's weights out of Tinker
  and stops paying to store them there: downloads the training checkpoint, converts it to a
  PEFT adapter, publishes it as `models/<name>` to the internal (MinIO) and external (R2)
  tiers and optionally a Hugging Face repo (private by default), verifies each destination by
  sha256, and only then deletes all of the run's checkpoints on Tinker. Private models never
  go to shared tiers or the Hub. `ls` lists stored checkpoints by run.

### Changed

- **Python `>=3.11` requirement and hardened CI.** Drops EOL Python 3.10, updates CI matrices
  to Python 3.11/3.12 with `actions/setup-python@v5`, makes `ruff check . --select=E9,F63,F7,F82`
  a hard CI gate, adds a wheel build + clean-venv smoke test job on PRs, and runs previously
  skipped chat-template/config-image tests in CI (#185).

### Fixed

- **Preserve checkpoint-native `quantization_config` (e.g. FP8) on `transformers >= 5.x`.**
  Explicitly passing `quantization_config=None` to `from_pretrained` overrides a checkpoint's
  own `config.json` quantization config (such as `FineGrainedFP8Config`). Both `training_runner.py`
  and `train_worker.py` now route kwargs through `build_model_load_kwargs()` so
  `quantization_config` is only passed when bitsandbytes is requested (#190).
- **Recognize native Python-backed `apply_chat_template` tokenizers.** Tokenizers such as
  `Qwen4Tokenizer` override `apply_chat_template` in Python while leaving
  `tokenizer.chat_template = None`. `attach_chat_encoder()` now detects these subclasses via
  `merlina_chat_encoder`, `build_conversation_renderer()` accepts them, and adapter saving no
  longer overwrites them with a fallback Jinja template (#190).
- **Post-merge untied-embedding guard.** `_verify_merged_embeddings()` checks after
  `PeftModel.merge_and_unload()` and before `save_pretrained()` that models with
  `tie_word_embeddings=False` do not end up with byte-identical `embed_tokens.weight` and
  `lm_head.weight`, raising `RuntimeError` instead of silently saving a corrupted merge (#186).
- **Test isolation and concurrency fixes.** Isolates pytest from live `data/jobs.db`, repo
  `.env` (via `MERLINA_ENV_FILE=""`), and in-repo `.venv`s (#176, #184), restores temporary
  `sys.modules` mocks in `test_vlm_processor_saving.py` (#188), and fixes a thread-scheduling
  race in `test_cancel_running_job_sets_stop_flag` (#189).
- **Tinker: flat datasets with Tinker's own tokenizer.** For `thinkingmachines/*` models,
  plan previews and dry/live runs on flat (`prompt`/`chosen`/`rejected`) datasets failed with
  "cannot pickle '...H200kBaseChatTokenizer' object": rows were formatted inside a
  multi-process `datasets.map`, which pickled Tinker's tokenizer. Rows are now rendered with
  the HF tokenizer and encoded with Tinker's ids afterwards (same text, same ids).
- **Tinker: live runs train in the model's real chat template.** Live runs tokenized with
  Tinker's `get_tokenizer()`, which for some models (Inkling) has no chat template, and the
  formatter then fell back silently to plain concatenation (no role or end-of-turn tokens).
  Dry and live runs now both render and tokenize with the base model's HuggingFace tokenizer
  (Tinker suffixes like `:peft:65536:free` stripped), so the plan describes exactly what is
  trained. On the Tinker path a missing or failing chat template is an error for
  `format_type: "tokenizer"` (the formatter has a new `strict` mode). Before step 1 the HF
  tokenizer is cross-checked against Tinker's in two parts: plain text (a fixed probe plus the
  text between special tokens in rendered rows) must encode to the same ids, and each special
  token the template renders must map to the same id via Tinker's special-token lookup
  (`encode_special`, by full string or bare name, or `convert_tokens_to_ids`). Tinker's tml
  tokenizers encode special-token strings as plain text, so whole rendered strings aren't
  compared. If Tinker's tokenizer has no special-token lookup, that part is skipped with a plan
  note; if the tokenizer can't be loaded at all, the whole check is skipped with a note.
  Local runners and the subprocess worker now also pass `enable_thinking` /
  `auto_detect_thinking` to the formatter, so every path renders alike (defaults unchanged).
- **Tinker: suffixed and free-tier model ids.** Tokenizer loading, preflight and the
  hosted-model check handle ids like `org/Model:peft:65536:free` (exact match first, then by
  HF repo with a note). `:free` models are planned at $0, need no cost cap, and allow LoRA
  rank <= 64.
- **Tinker: hung calls and billing blocks.** Every training call (`forward_backward`,
  `optim_step`, reference scoring, saves) is bounded by `TINKER_STEP_TIMEOUT_SECONDS`
  (default 1800) so a billing-blocked or rate-limited account doesn't hang the job. After a
  timed-out training step, one `save_state` is tried (120 s); if it works the job ends
  `stopped` with the state path, like a user stop, otherwise `failed`. Each timed-out call
  leaves one blocked daemon thread until the SDK gives up or the server restarts. HTTP 402 is
  reported as "billing blocked".
- **Tinker: prompt truncation follows the local settings.** `max_prompt_length`,
  `prompt_truncation` (`keep_end` default / `keep_start` / `drop`) and
  `prompt_truncation_tolerance` now apply on Tinker exactly as in local training (same
  budgets, same report, stored in the plan's `prompt_budget`).
- **Tinker: plan headline cost includes DPO's custom-loss factor**, matching the cap check
  and the running guard.

- **Tinker runs no longer hang on a billing-blocked account.** Tinker returns 402 to training
  calls and its SDK retries forever, so a live job sat in `loading_model`. Model listing and
  client creation now time out after `TINKER_SETUP_TIMEOUT_SECONDS` (300) and fail the job.
- **Remote mode moved to RunPod's REST API v2.** RunPod has retired REST v1 and is retiring
  GraphQL, which together handled every pod call and the GPU catalog. Pods are now created,
  polled, listed and terminated through `https://api.runpod.io/v2`, and GPU offers come from
  `GET /v2/catalog/gpus`, with stock checked separately for secure and community clouds.
  The inventory scan follows every page, so a pod left by an ambiguous failed create is still
  found by name and torn down. A 5xx on create now always counts as ambiguous; only a 4xx
  proves no pod was made. Restricted API keys need the `pods:read`, `pods:write` and
  `catalog:read` scopes (#175).

## [3.0.1] - 2026-11-12

### Added

- **Model merging.** A new Merge page (and `GET /merge/methods`, `POST /merge/preview`,
  `POST /merge`) merges models with Kessel using mergekit-style recipes: pick a method, a base
  model and models with their parameters in a form generated from Kessel's method list, or
  paste mergekit YAML (slices and per-layer parameter filters included). Each recipe is
  checked as you edit. The merge runs as a job with live progress and lands in `models/`,
  ready for the playground, GGUF export and upload. Needs Kessel with progress callbacks
  (Schneewolf-Labs/kessel#3).
- `GET /jobs` includes each job's name, so job cards keep their names after a reload.

- **DeepSeek-V4 training.** DeepSeek-V4 ships a Python reference encoder instead of a chat
  template; Merlina now renders with that encoder (format `tokenizer`), so training text
  matches vLLM's `deepseek_v4` tokenizer mode, tool calls included. Default LoRA targets
  resolve to the attention projections plus the shared expert (the routed experts are
  fused weights). `scripts/smoke_deepseek_v4.py` checks both on CPU.

### Changed

- Requires transformers 5.20.1 or later (the first release with DeepSeek-V4).

### Security

- Job configs no longer store `hf_token` or `wandb_key`. They were written in plain text to
  `jobs.db` and `data/worker_runs/<job>/config.json`, filled in from `.env` even when the
  request sent none. The server now strips them before storing, and removes any that older
  versions stored the first time it opens the database. A token sent with a request reaches
  the training worker through its environment. Retry fills credentials back in from `.env`;
  a token sent only in the original request is not kept for retry. If your `jobs.db` was
  shared or backed up, rotate the HF token and W&B key.

## [3.0.0] - 2026-10-17 "Wishcraft"

### Upgrading from 2.x

- **Storage settings were renamed.** `S3_*`, `R2_*` and `MERLINA_ARTIFACT_*`
  became `STORAGE_INTERNAL_*`, `STORAGE_EXTERNAL_*`, `ARTIFACT_STORE` and
  `ARTIFACT_PREFIX`. The old names still work as deprecated aliases.
  `merlina config migrate-env` previews the rewrite of your `.env`, and
  `--write` applies it with a backup
  ([details](docs/storage-tiers.md#renamed-settings)).
- **`ARTIFACT_STORE` defaults to `external` when R2 is configured.** Before,
  an unset value always meant private HF repos. Set `ARTIFACT_STORE=hf_hub`
  to keep the old behavior.
- **Remote training checks the artifact store before renting a GPU.** It
  writes, reads back and deletes a probe. Bad keys or a full HF quota now
  fail the job at once, instead of after training.
- **New, all opt-in:**
  - `store:<name>` base models and `merlina models push|mirror`
    ([docs](docs/user/store-models.md));
  - `MODEL_MIRROR` and `publish_to_store`;
  - `merlina datasets put`;
  - remote inference sessions and the Remote GPUs page
    ([docs](docs/user/remote-inference.md)).
- **Database:** new tables and columns are added automatically on first
  start. No manual migration is needed.

### Added / changed

- **Remote inference: train → serve → eval on rented GPUs.**
  `POST /remote/inference` rents a RunPod instance and serves a HF repo, or a
  finished remote training job's adapter (base + vLLM LoRA) or merged
  weights, with vLLM behind an OpenAI-compatible endpoint. Each session gets
  its own API key, enforced on every path by a proxy on the instance.
  `POST /remote/inference/plan` is a dry run that sizes weights at their real
  checkpoint bytes (FP8/FP4-aware) plus a KV-cache allowance, and reports the
  GPU, $/hr, deadline and maximum total cost. Sessions are capped by
  `max_runtime_hours` (default 2, max 24), an optional `max_total_cost_usd`,
  and an optional idle timeout, and the instance is always terminated. They
  reuse the remote lifecycle, so the reconciler cleans up orphaned serve
  pods. New `Dockerfile.serve` image (`REMOTE_SERVE_IMAGE`).
- **3.0 polish.**
  - Remote training probes the artifact store before provisioning (S3 and
    HF).
  - `ARTIFACT_STORE` defaults to the external tier when it's configured.
  - The base-model picker lists store models under "Model Store", and the
    Playground has a "Model Store" source.
  - The MCP `preview_dataset` and `start_training` tools accept
    `source_type='internal'` (`swl://`) and document `store:` base models
    and `publish_to_store`.
  - The Docker and compose comments cover object storage.
- **Remote GPUs in the web UI.** A new section to plan, start, watch, try
  and stop remote inference sessions. Starting takes a fresh plan plus a
  second click that names the GPU and the maximum spend. Each session shows
  live status and spend, plus its endpoint, key, curl example and log tail.
  New endpoints: `GET /remote/inference/sources` (stored models and remote
  jobs that can be served) and `POST /remote/inference/{id}/chat` (one chat
  completion, relayed through the control plane). Sessions now record the
  worker's boot phase.
- **Base models from object storage: `store:<name>`.** Training, the
  Playground, tokenizer preview, layer detection, merges and GGUF export
  accept `store:<name>` for a model pushed with `merlina models push`. The
  first use pulls it into a local cache keyed by generation; later jobs
  reuse it, and when the store is unreachable the newest cached copy is
  used. Adapters, cards and job records keep the reference. Pre-flight
  checks that the model exists, and VRAM estimates and remote sizing read
  `config.json` from the store. VLM key grafting now also works for local
  base models. ([docs](docs/user/store-models.md))
- **Fewer Hub-only dataset paths.**
  - `merlina datasets put <file> <name>` and
    `POST /dataset/uploads/{id}/store` save our own JSON, JSONL, CSV or
    Parquet files as `swl://name@rev`. The revision is the content hash.
    Private datasets can't be written to the external tier.
  - Remote runs honor `DATASET_MIRROR`: HF sources are mirrored on the
    control plane and shipped to the worker, which never calls the Hub.
  - Streaming works from the internal store, and from an existing mirror.
  - VLM and diffusion runs accept `swl://` datasets.
  - `dataset_name="swl://..."` now maps to an internal source instead of
    the HF loader.
- **Publish to the model store.** `publish_to_store` (with a checkbox in the
  training form) publishes the finished model to `models/<name>`, merged
  first when `merge_lora_before_upload` is set. This covers text, DDP, VLM
  and diffusion runs. `POST /models/{name}/publish` publishes an existing
  model, optionally merging it. Remote merge workers publish straight to
  R2. Uploads include `README.md` (also written locally) and `gguf/`, never
  checkpoints, and are recorded with `destination: "store"` in the upload
  history. `merlina models push` now accepts adapter and GGUF directories.
  Model cards name `swl://` datasets.
- **Hub model mirroring.** `merlina models mirror <org/repo>` copies a Hub
  model into the store as `store:hf/<org>/<repo>`, pinned to the commit
  sha and re-published only when the Hub moves. With `MODEL_MIRROR=true`,
  every Hub base model is mirrored on first use and loaded from the store
  after that, which keeps jobs working through Hub outages and deleted
  repos. If mirroring fails, Merlina falls back to the Hub. In offline
  mode, pre-flight accepts a cached mirror.
- **Remote runs with `store:` base models.** Remote training, the remote
  merge stage and remote LoRA serving pull a `store:` base from R2. The
  worker payload names the model store, and workers register it because
  they have no `ARTIFACT_STORE` of their own. Pre-flight refuses the LAN-only
  internal tier. A local base path now gets a hint to push it and use
  `store:<name>`. The serve image includes `src/model_refs.py`, and the
  Docker workflow's PR path filter now covers the store modules.
- **Pre-flight accepts a deleted or gated HF dataset when its mirror
  exists.** With mirroring on (`prefer_internal`), a missing or gated repo
  that has a copy in the internal store is now a warning. Before, it was a
  hard error, although the loader would have served the mirror.
- **Serve models from object storage, no Hub repo needed.**
  `merlina models push <dir> <name>` uploads a model directory to the
  artifact bucket under `models/<name>`. Files are hashed in place and
  uploaded in parallel, and the new generation is published atomically.
  `{"model": {"store_model": "<name>"}}` then serves it. The plan sizes the
  model from the stored `config.json` and index, and the instance pulls the
  files in parallel with per-file sha256 checks. Job-artifact pulls on serve
  instances are parallel too.
- **Persist every metric the trainer logs**, not just the total loss.
  ORPO's NLL and odds-ratio loss, preference rewards, reward margin and
  accuracy (and whatever any other loss function logs) are stored per step
  in a new `extra` field on `training_metrics`, alongside evaluation metrics
  for the same step. `GET /jobs/{job_id}/metrics` returns them, and the job
  loss chart gains a "More metrics" selector to plot any of them. Existing
  databases are migrated in place; older rows report `extra: {}`.
- Start the 3.0.0 development cycle with the release name **Wishcraft** and
  align the source package version with the shared `version.py` metadata.
- Add the [Merlina 3 plan](docs/dev/merlina-3.md): reliable rented compute,
  S3/R2 artifacts, a planned managed service at `merlina.swl.ai`, prepaid
  execution, and an agent-guided model-building workflow.
- Add verified, manifest-based S3-compatible artifact handoffs and periodic
  checkpoint publication; stage uploaded, local and pinned internal datasets
  for remote workers, including explicit evaluation data.
- Persist remote launch intents, resource ownership, leases and cancellation;
  provide independent inventory reconciliation and cleanup after controller loss.
- Add a separate hosted app with account/project isolation, bounded uploads,
  hashed sessions and expiring job-scoped artifact capabilities.
- Add opt-in USD prepaid reservations, signed Stripe payment confirmation,
  measured/current-price quotes, metered settlement and durable result recovery.
- Add the Wishcraft managed studio and optional project-aware LLM advisor.
  Advisor plan approval creates a draft; paid execution still requires a separate
  quote approval. Evaluation records are user-reported observations.
- This is an unpublished development implementation. New SQLite tables are
  additive; hosted data is separate from the self-hosted API. Paid execution and
  advisor calls are disabled by default. Real infrastructure validation and the
  [pilot launch gates](docs/operations/hosted-pilot.md) remain outstanding.
- **Storage settings are role-named** ([docs](docs/storage-tiers.md#renamed-settings)).
  - Tiers: `STORAGE_INTERNAL_*` / `STORAGE_EXTERNAL_*` (endpoint, bucket, keys,
    region, optional admin keys) replace `S3_*` / `R2_*`.
  - Datasets: `DATASET_TIER` replaces `DATASET_STORE`, and `DATASET_MIRROR`
    replaces `PREFER_INTERNAL`.
  - Artifacts: `ARTIFACT_STORE=hf_hub|external|internal` plus `ARTIFACT_BUCKET`
    / `ARTIFACT_PREFIX` point artifacts at a tier instead of repeating its keys
    in `MERLINA_ARTIFACT_*`.
  - The old names keep working as deprecated aliases, with one warning naming
    them. `merlina config migrate-env` (dry run unless `--write`) renames them
    in a `.env` and collapses duplicate artifact keys.
  - Remote workers still receive `MERLINA_ARTIFACT_*` keys unchanged.
  - Remote runs refuse `ARTIFACT_STORE=internal`, which is LAN-only.
- Add **storage tiers** ([docs](docs/storage-tiers.md)): browse, measure, sync
  and prune the internal, external and artifact object stores through
  `merlina storage ...`, `/storage/*` and the web UI's Object storage section.
  Sync streams objects in chunks, stores a SHA-256 as object metadata, skips
  identical objects, and with `--move` deletes sources only after every copy is
  verified. Private data (private manifests or private-marker paths) is never
  copied from the private tier to a shared one. This includes remote-training
  artifacts whose recorded training data isn't provably public. The only
  override is the CLI's `--allow-private`.
  Buckets are first-class: list, create (with S3 name rules) and delete them
  (configured buckets are protected, and you type the name to confirm). You
  can browse any bucket on a tier's endpoint, with filter, sort and paging, and
  preview objects: text, safetensors headers and parquet heads, all read with
  range requests. Downloads stream through the server. Optional per-tier admin
  keys (`STORAGE_INTERNAL_ADMIN_*`, `STORAGE_EXTERNAL_ADMIN_*`) are used only
  for bucket-level operations.

### Changed
- **Job execution core rewritten for correct concurrency** (`src/job_queue.py`, `src/job_manager.py`, `src/websocket_manager.py`, new `src/worker_monitor.py`, `src/worker_reattach.py`): the queue now keeps all state (pending + running) under a single condition variable instead of a `PriorityQueue` plus three separately-locked side tables. Cancelling or deleting a queued job is a plain removal — no tombstones left for a worker to skip, no stale config (with API tokens) kept alive. Submitting a job id that is already queued or running raises instead of silently overwriting the entry. `shutdown()` no longer deadlocks when work is still queued. `JobManager.update_job()` takes `**fields` validated against the schema (unknown columns raise), enables WAL once at init instead of on every connection, and schema migrations are table-driven. The WebSocket manager gains `bind_loop()` / `publish()` so worker threads and the subprocess monitor publish without threading an event-loop reference through every call.
- **One worker monitor loop** (`src/worker_monitor.py`): the progress-tailing / stop-forwarding / exit-reconciling loop that `run_training_distributed` and the post-restart re-attach path each had their own copy of is now a single `monitor_worker()`. It survives transient DB errors while the worker is alive, escalates SIGTERM → SIGKILL after the grace window exactly once, and marks a job failed whenever its worker exits without a terminal status (the old distributed path only did this for a non-zero exit code, so a worker exiting 0 mid-run left the job "training" forever).

### Fixed
- **Long prompts are no longer silently cut to their first 1024 tokens** (`src/prompt_budget.py`). `max_prompt_length` defaulted to 1024 and truncation kept the *start* of the prompt, so long agent transcripts were reduced to their system prompt plus tool schemas: the user turn, the tool results and the generation header were dropped, with no warning. Now:
  - over-long prompts keep their **end** (plus BOS), in SFT, KTO and every preference mode. Merlina passes `prompt_truncation="keep_end"` to grimoire when the installed version supports it, and otherwise uses a local encoder with the same semantics.
  - `max_prompt_length` defaults to **auto** (`null`): each row's prompt gets `max_length` minus its response, and the response may claim at most half of `max_length`. Preference pairs reserve room for the longer response, so chosen and rejected keep identical prompts.
  - before training, every split is measured. Prompt/response token percentiles and truncation counts are logged and stored on the job as `metrics.prompt_budget`. If more than `prompt_truncation_tolerance` (default 10%) of training rows would lose prompt tokens, the job fails with a report and how to fix it; set the tolerance to 1.0 to train anyway.
  - the UI's Max Prompt Length is blank (auto) by default and accepts long-context values.
- **Cancelling a queued job now takes effect immediately.** Previously `POST /jobs/{id}/stop` on a queued job only flagged it; the DB kept saying `queued` until a worker popped the entry — behind a multi-hour run that meant a cancelled job reported as queued for hours. The job is now recorded `cancelled` at the moment of the request.
- `POST /jobs/{id}/stop` resolves which queue (local or remote) holds the job with one lookup instead of probing each queue's status in turn.

### Tests
- `tests/test_worker_monitor.py` (new): exit reconciliation, SIGTERM forwarding and SIGKILL escalation, progress relay, DB-error resilience — all without GPUs. `tests/test_queue.py` gains cases for immediate cancel, stop-flag on running jobs, duplicate submit, and shutdown with a backlog.

## [2.2.0] - 2026-08-14 "Fused Kernels"

### Added
- **Remote execution mode (`src/remote/`)**: run training on rented compute with your own provider API key — Merlina provisions the instance, runs the job, streams progress home, and tears the instance down. Bring-your-own-RunPod-key (`RUNPOD_API_KEY` in `.env`); you pay the provider directly.
  - **Piecemeal stage pipeline**: a remote run is a plan of stages (`train` → `merge`) that hand off through a durable artifact store (private HF Hub repo per run by default), so each stage can run on a *different* machine — train on an 8-GPU pod, merge on a cheap big-disk box, or skip the merge entirely and ship the adapter (`remote.merge_strategy: auto|local|remote|skip`).
  - **MoE-aware sizing advisor** (`src/remote/sizing.py`): reads the model's real `config.json` (DeepSeek-V3-style MoE fields included), estimates VRAM through the shared architecture-aware estimator (`src/vram_estimator.py`, fed MoE-aware parameter counts) and disk from actual weight sizes, and picks the cheapest feasible GPU type/count from live provider offers. Correctly sizes 1T-class MoEs like Kimi-K2 (~570 GB 4-bit weights → multi-GPU model-parallel pick). Preview via `POST /remote/plan` without provisioning anything; `GET /remote/offers` lists rentable GPUs with prices.
  - **Remote worker** (`src/remote/worker_entry.py`): instance-side entry point that reuses the existing training pipeline (`run_training_sync` / DDP) against a local job DB and serves progress over a token-authenticated HTTP endpoint the control plane polls — your machine needs no public address. Big models shard across the instance's GPUs via the existing `device_map=auto` path.
  - **Safety rails**: instances are terminated in a `finally` (opt-out via `remote.keep_instance_on_failure` for debugging), `remote.max_runtime_hours` hard-caps the spend, `remote.max_cost_per_hr` constrains the instance pick, stop requests forward to the worker for a graceful checkpoint before teardown.
  - Remote jobs run in their own queue (`REMOTE_MAX_CONCURRENT_JOBS`, default 2) so they never block local-GPU slots; pre-flight validation skips local GPU/VRAM/disk checks for remote jobs and validates provider key, Hub-reachable datasets, and Hub-hosted base models instead.
  - API-only for now (`TrainingConfig.remote` block); form UI is a follow-up. New deps: `requests` (explicit), `scripts/remote_worker_bootstrap.sh` for bare PyTorch pods, guide at `docs/user/remote-training.md`.
- **Fused-kernel check for hybrid linear-attention models** (`src/preflight_checks.py`, `src/vram_estimator.py`): Qwen3.5/3.6/3.8 and friends interleave linear-attention layers with full-attention ones, and transformers has a fused training path for them — gated on **both** `flash-linear-attention` and `causal_conv1d`, so having one is the same as having neither. Nothing in the loss curve, the output, or the logs reveals which path ran, so a job that takes seven times longer than it needs to looks entirely normal. Measured on ReAligned-Qwen3.5-4B at 4096 tokens, batch 1, gradient checkpointing, steady state after warm-up: **13.67 s/step on the reference path, 1.84 s/step fused (7.4x)**, equivalence cosine 0.99996 in float64. `ModelProfile` now carries `linear_attention_layers`, counted from the model's own `layer_types` rather than a name heuristic, and pre-flight warns (never errors — the kernels are optional and a build can fail for unrelated reasons) naming the missing module and its install command. Tests: `tests/test_linear_attention_kernels.py`.
- **Linear-attention kernels shipped in the Docker image** (`Dockerfile`, `requirements.txt`): `flash-linear-attention` is pure Python plus Triton and moves into requirements; `causal_conv1d` compiles CUDA from source and needs `nvcc`, which the `-runtime` base image does not ship, so it is built as a wheel in a `-devel` first stage with only the wheel copied forward — the final image stays on `-runtime` instead of carrying the whole toolkit. The wheel build is best-effort: an architecture or CUDA combination that cannot build it still yields a working image, just a slower one, and the pre-flight warning above makes that visible at submission time rather than silent.
- **Architecture-aware VRAM estimation** (`src/vram_estimator.py`): pre-flight's VRAM check no longer guesses from the model *name* with a linear formula — it reads the model's real `config.json` (local directory or HF Hub, cache/offline-aware, exact parameter counts from safetensors metadata) and models each memory component separately: quantization-aware weights (embeddings/lm_head stay bf16 under bitsandbytes), LoRA adapter size computed from the actual `target_modules` (+ full `modules_to_save` copies), optimizer states by `optimizer_type` (8-bit vs 32-bit vs SGD…), GQA/flash-vs-eager/gradient-checkpointing-aware activations, vocab-size-driven logits memory (the dominant term on 128k-vocab models — why "the same 8B" OOMs on Llama-3 but not Mistral), the 2× forward batch of paired preference modes (ORPO/DPO/…), and the frozen reference model DPO/KTO load when LoRA is off. Insufficient-VRAM errors now name the dominant component and rank suggestions by what would actually help (e.g. `gradient_checkpointing` when activations dominate, `use_liger` when logits do). The name-pattern fallback remains for models with no readable config. New `POST /estimate/vram` endpoint returns the full breakdown (no GPU required), and the training form's pre-submit dialog now shows the server-side breakdown instead of the old client-side guess (which remains as an offline fallback). Tests: `tests/test_vram_estimator.py`.
- **HuggingFace organization selection for uploads**: `TrainingConfig` (and both upload request models) now take an `hf_namespace` — the org or account a model is published under — and a new `POST /hf/namespaces` endpoint lists the namespaces a token can actually publish to (the account itself plus every org, flagging read-only memberships). The training form, the per-job upload modal, and the Export → Hub panel each get an "Upload To" dropdown with a **Check Orgs** button that fills it from the token. Pre-flight warns when the chosen namespace isn't one the token belongs to, or when your role there looks read-only. Tests: `tests/test_hf_namespaces.py`, `tests/test_hf_namespace_api.py`, plus the namespace blocks in `tests/frontend/test_form_config.mjs` and `tests/frontend/test_integration.spec.mjs`.
- **Config code sharing (`merlina-config-v1:…`)**: the model card's "Reproduce this training run" section now leads with a single-line, gzip+base64 encoded copy of the training config (the same wire format the QR image carries) instead of a wall of JSON. New `POST /configs/decode-text` endpoint and a *Load Config → From Code* button decode a pasted code straight into the form; raw envelope JSON (fenced or not) is accepted too, so pasting the README's JSON block still works. Decoding is bounded against oversized/decompression-bomb payloads. Tests: `tests/test_config_image.py`, `tests/test_share_config_readme.py`, and the "Load config from code" block in `tests/frontend/test_integration.spec.mjs`.

### Changed
- **Slimmer shared training config**: null-valued fields are now pruned from the shared config envelope (a dumped `TrainingConfig` is mostly nulls — every knob belonging to a training family the run didn't use), and the README's JSON block is collapsed inside a `<details>` element beneath the config code. Pruning is lossless: the pruned payload re-validates to a byte-identical `TrainingConfig`, and it shrinks the QR image's payload too.

### Fixed
- **A missing W&B key killed the run instead of just the metrics**: pre-flight *warns* when `use_wandb` is set with no key available, promising "training will proceed but metrics won't be logged". The worker did not honour that — it set `log_with="wandb"` regardless, accelerate initialised wandb, and the job died with `UsageError: api_key not configured (no-tty)` **after** the model and dataset had loaded. Since `use_wandb` defaults to true, any machine without a key hit this on its first job. The worker now resolves a usable key first (consulting `wandb.api.api_key`, so `~/.netrc` and a prior `wandb login` count, not just the env var) and falls back to no tracker when there isn't one. Tests: `tests/test_wandb_missing_key.py`.
- **Memory guard stopped healthy training right after eval on unified-memory machines**: an eval pass leaves a multi-GB reserved-but-unallocated gap in the CUDA caching allocator (a real Spark run: 68.8 GB reserved vs 61.4 GB allocated), and on a shared pool that idle cache is host RAM the OS can't see — free RAM dipped under the watchdog's soft floor and the job was gracefully stopped at ~20% for pressure that was pure allocator slack. Two-part fix: (1) all three trainer paths (`training_runner`, `train_worker`, `training_runner_vlm`) now add an `EvalMemoryTeardownCallback` when the guard is active, releasing the eval cache back to the pool right after each evaluation; (2) the watchdog itself now reclaims the allocator cache and re-checks before requesting a stop at the soft floor — escalating only if free RAM stays under the floor, or if pressure returns within `MEMORY_GUARD_RECLAIM_COOLDOWN_SECONDS` (default 60) of the last reclaim. The hard floor still aborts immediately with no reclaim attempt. Tests: `tests/test_memory_guard.py`. the training worker's upload path passed the bare `output_name` straight to `upload_folder()`. `create_repo()` resolves a bare name against the token's account, but `upload_folder()` resolves nothing — so the repo was created (in the wrong namespace, or found in the right one) and the upload then failed with `RepositoryNotFoundError: 404 ... /api/models/<name>/preupload/main`, leaving the trained model only on local disk. Uploads now resolve the target namespace up front and use the fully-qualified `repo_id` that `create_repo()` returns for every subsequent call (folder upload, README, config image, upload-state record). An `output_name` that already contains an explicit `org/name` still wins over the selected namespace.
- **A deleted job could still be trained**: deleting a job removed its database record but left it sitting in the queue, so a worker would later pick it up and start a full training run for a job the user had already thrown away — writing status updates to a record that no longer existed. The queue worker now verifies the job record still exists (and that the entry wasn't dropped) before executing anything, and `DELETE /jobs/{id}` clears the job's queue entry, releasing the stored config (which can hold an `hf_token`) instead of keeping it alive in a stale queue item. `DELETE /jobs` does the same for every queued job, so "Clear All Jobs" no longer leaves phantom entries in `/queue/status`. Both responses now report `removed_from_queue`. Tests: `tests/test_queue.py`, `tests/test_api_comprehensive.py`.
- **`dataset_name` silently ignored by non-diffusion training modes**: `dataset_name`/`dataset_split` were only read by the diffusion runner, so a text-mode (SFT/ORPO/DPO/…) request that named its corpus via `dataset_name` was accepted and then trained on whatever `dataset.source` held — previously the hardcoded default repo. `TrainingConfig` now maps `dataset_name` into `dataset.source` when the primary source is unset, and rejects the request when both are set and disagree. `dataset_jsonl_path` on a text-mode job is likewise rejected instead of silently ignored. Round-trips through `model_dump()` (the `/jobs/{id}/retry` path) stay valid.
- **Pre-flight passed configs whose dataset never resolves**: `_check_dataset_config` now verifies every HuggingFace dataset source (primary, additional, and eval) actually resolves on the Hub — not-found and gated repos are hard errors, while network/hub outages only warn so cached/offline datasets still work. A missing `repo_id` and stray diffusion-only dataset fields on text jobs are also hard errors.
- **API restart orphaned the training worker and deleted its progress file**: worker run files (config + progress JSONL) now live under `data/worker_runs/<job_id>/` instead of a `tempfile.mkdtemp()` directory (which systemd PrivateTmp / tmp cleaners could delete under a live worker), and the worker's pid + progress-file path are persisted in the jobs DB. On startup the server reconciles: still-alive workers are re-adopted by a monitor (`src/worker_reattach.py`) that keeps tailing progress, forwards `/stop` requests (SIGTERM→SIGKILL escalation), and finalizes the job when the worker exits; jobs whose worker is gone are marked `failed` with a retry hint instead of presenting as "training" forever. `/jobs/{id}/stop` now falls back to setting the DB stop flag when the in-memory queue has lost track of a job. Cleanup no longer deletes run files while the worker is still alive.
- **Worker error handler could itself raise, destroying the original exception**: every reporting step in `train_worker.py`'s failure/finalization paths (job-DB update, progress-file write, `wandb.finish`, memory-guard shutdown, completion record) is now guarded independently, so a secondary failure (locked DB, vanished progress dir) can't mask the real error or leave the job stuck in a non-terminal status.
- **`GET /jobs/{id}/config` returned `hf_token` and `wandb_key` in plaintext**: the endpoint now strips credential fields (via the same `strip_secrets` rule used for saved configs and model cards) before responding. The stored config keeps them so `/jobs/{id}/retry` still works.
- **Hardcoded default dataset**: `DatasetConfig.source` no longer defaults to `schneewolflabs/Athanorlite-DPO`, so a request missing its dataset config fails validation/pre-flight instead of silently training on a real repo. The MCP `start_training` tool's `dataset_repo_id` is now a required argument for the same reason.

## [2.1.1] - 2026-07-23

### Fixed
- **API going unresponsive during single-GPU training**: single-GPU jobs ran `run_training_sync` in a thread-pool executor, so the GIL-holding model load + train loop starved uvicorn's event loop — `/health`, `/status`, and `/jobs/{id}/stop` all hung for the entire run. Single-GPU jobs now route through the same subprocess path used for multi-GPU (`run_training_distributed` → `accelerate launch` → `train_worker.py`), which already handles progress-file tailing and stop forwarding; `--multi_gpu` is now conditional on `num_gpus > 1` so a 1-GPU launch is a plain single-process subprocess. `strategy="single"` still forces the old in-thread path.
- **Training subprocess stdout buffering**: `PYTHONUNBUFFERED=1` is now set in the worker environment so tqdm/log progress streams live to the captured pipe instead of flushing in one burst at the end (the "1% ... 100%" artifact).



## [2.1.0] - 2026-07-23 "Workshop"

### Added
- **Unified-memory protection for DGX Spark / Grace-Blackwell** (`src/memory_guard.py`): on machines where GPU and system RAM share one pool (GB10 "DGX Spark", GH200/GB200, Jetson), a training memory spike used to freeze or crash the entire machine instead of raising a catchable CUDA OOM. Merlina now auto-detects unified-memory systems (by GPU name or by the GPU claiming ≥90% of system RAM; override with `UNIFIED_MEMORY=true/false`) and, for every training job: caps the CUDA allocator via `set_per_process_memory_fraction` so spikes fail as ordinary OOMs with a reserve kept for the OS (`MEMORY_GUARD_RESERVE_GB`, default 12 GB); runs a watchdog that gracefully stops training (checkpoint saved) when free system RAM drops below a soft floor (`MEMORY_GUARD_SOFT_FREE_GB`, default 8 GB) and aborts the job below a hard floor (`MEMORY_GUARD_HARD_FREE_GB`, default 3 GB); and appends an fsync'd memory timeline to `data/memory_guard.log` so a post-reboot investigation has the "last lines before death" that a hard crash never leaves behind. Wired into the text, VLM, and diffusion runners plus the DDP subprocess worker; pre-flight checks now report unified-memory systems and budget VRAM against actually-free shared-pool memory (minus the reserve) instead of the raw pool size. Everything is inert on discrete-GPU machines. Tests: `tests/test_memory_guard.py`.
- **HuggingFace dataset subset/config selection**: dataset sources now accept an optional `config_name` (HuggingFace's `load_dataset(name=...)` argument), so you can pick a specific configuration/subset of a multi-config dataset (e.g. the `high_quality` config of `schneewolflabs/Alembic-DPO`). Threaded through `DatasetSource`, both HF loaders (regular + streaming), and the loader factory; surfaced as a "Subset / Config" field on each dataset card and shown in the reproducibility model card. When left blank, the dataset's default configuration loads exactly as before. Tests: `tests/test_dataset_config_name.py` and the `config_name` round-trip case in `tests/frontend/test_form_config.mjs`.
- **MCP server** (`mcp_server.py`, `merlina-mcp` command): exposes the Merlina REST API as [Model Context Protocol](https://modelcontextprotocol.io) tools so an LLM agent (Claude Desktop, Claude Code, Cursor, …) can queue training jobs, monitor progress, preview datasets, and manage the GPU queue conversationally. Tools include `start_training`, `get_job_status`/`get_job_history`/`get_job_metrics`, `stop_job`, `queue_status`, `validate_training_config`, `preview_dataset`, `list_local_models`, `list_gpus`, and `get_stats`. It's a thin HTTP client to a running Merlina server (no torch import), configured via `MERLINA_API_URL` (default `http://localhost:8000`). New optional extra `merlina[mcp]` (adds `mcp[cli]` + `httpx`), docs at `docs/user/mcp.md`, and `tests/test_mcp_server.py`.
- **Shareable config as a QR image** (`src/config_image.py`): optional `share_config_image` toggle in the HuggingFace Hub upload section publishes a `merlina_config.png` alongside the model — a scannable QR code that also carries the full (secret-stripped) training config in its PNG metadata. Lets others reproduce a run by scanning or loading the image, without the giant JSON block in the README. New `POST /configs/decode-image` endpoint plus a *Load Config → From Image* button decode the config back into the form (lossless via PNG metadata, with an optional OpenCV QR fallback). Independent of `share_config`, so you can publish the image instead of, in addition to, or without the README JSON. Adds `qrcode` to requirements (pure-Python, Pillow-only).
- **Offline support for choosing LLMs** (#80): new `GET /models/local` endpoint lists base models already on disk (HuggingFace cache + full models in `./models`), surfaced in the UI as a "Local Models" picker with inline suggestions on the base-model input. New `OFFLINE_MODE` setting exports `HF_HUB_OFFLINE`/`TRANSFORMERS_OFFLINE` so training, preview, and dataset loading resolve entirely from the local cache, and pre-flight checks now fail fast when a HuggingFace model id isn't cached while offline.
- **pip packaging** (`pyproject.toml`): Merlina is now installable as a package — `pip install merlina` (extras: `[vlm]`, `[diffusion]`, `[all]`, `[dev]`) with a `merlina` console command (`merlina serve`, `merlina --version`, see `merlina_cli.py`). The wheel bundles the web frontend; the missing-torch case prints install instructions instead of a traceback.
- **PyPI publish workflow** (`.github/workflows/publish.yml`): builds, smoke-tests, and publishes on GitHub releases via PyPI trusted publishing (requires one-time trusted-publisher registration on pypi.org).
- **Docker support**: `Dockerfile` on the official PyTorch CUDA 12.8 runtime image, `docker-compose.yml` with NVIDIA GPU passthrough and persistent volumes, `.dockerignore`, and a GHCR build/push workflow (`.github/workflows/docker.yml`) publishing `ghcr.io/schneewolf-labs/merlina`.
- **RunPod support**: `scripts/runpod_setup.sh` one-line setup for PyTorch pods (persists state to `/workspace`) and a deployment guide (`docs/user/runpod.md`) covering both the script and the GHCR image as a custom template.
- **Google Colab notebook** (`notebooks/Merlina_Colab.ipynb`): runs the full UI on a free Colab GPU via Colab's built-in port proxy.

### Changed
- README Quick Start now offers pip / Docker / RunPod / Colab / from-source install paths.
- `merlina.py`'s `__main__` startup block is now a callable `main()` (used by both `python merlina.py` and the `merlina` console script). No behavior change.

### Fixed
- **`/train` intermittently losing its response after the job was created**: the heavy training stack (`src/training_runner` → grimoire/TRL chain) was imported lazily *inside* the request handler, after the job row already existed — on the first submission after a server start the import could stall the response long enough for clients/proxies to give up, making the UI report failure for a job that was actually queued. The import is now pre-warmed on server startup and, as a belt-and-braces measure, built off the event loop *before* the job record is created (same fix applied to `/jobs/{id}/retry`). Any failure after job creation now returns a JSON error naming the `job_id` instead of a bodiless 500, and the job is marked `failed`.
- **Job queue submit race**: `JobQueue.submit()` handed the job to the worker queue before registering its own tracking and writing `status="queued"` — an idle worker could grab the job instantly, leaving a stale "queued" tracking entry forever and overwriting the worker's `initializing` status with `queued`. Registration and the DB write now happen before enqueueing, with rollback if either fails. Tests: `tests/test_queue.py` (tests 7–8).
- **Job id collisions on rapid submits**: job ids were second-granularity timestamps, so two submissions in the same second (e.g. a double-clicked submit) hit the SQLite UNIQUE constraint and returned an unhandled 500. Ids now carry a short random suffix (`job_YYYYMMDD_HHMMSS_abc123`).
- **Frontend resilience to lost `/train` responses**: the API client now distinguishes an empty or non-JSON response body from other failures, and on a lost response (timeout, network drop, empty body) the job manager checks the server's job list — if the job was created anyway it recovers it and opens monitoring instead of reporting a spurious failure. Tests: `tests/frontend/test_api.mjs` (`MerlinaAPI.fetch body handling`).
- **Heavy endpoints no longer block the API event loop**: a single slow or hung model/tokenizer/dataset load used to freeze `/health` and every other endpoint, because the load ran synchronously inside an `async def` handler. Endpoints that do heavy blocking work (`/model/preload`, `/model/layers`, `/inference/load`, `/inference/unload`, `/dataset/preview`, `/dataset/preview-formatted`, `/dataset/stats`, `/dataset/columns`, `/diffusion/generate`, and the disk analysis/cleanup/delete endpoints) are now plain `def` handlers so FastAPI runs them in its threadpool. The `/train` and `/jobs/{id}/retry` path no longer imports the heavy training stack (grimoire, peft, wandb) on the event loop — that import now happens on the queue worker thread — and the post-hoc upload/GGUF-export endpoints resolve VLM detection (which may fetch a model config from the Hub) via `asyncio.to_thread`. Since `/inference/load` and `/diffusion/generate` can now run concurrently with other requests, each is guarded by a lock that returns HTTP 409 when an identical operation is already in flight (previously they were only serialized as a side effect of freezing the API). Regression tests: `tests/test_event_loop_blocking.py`, including a live check that `/health` answers while a model load is blocked mid-flight.

## [2.0.3] - 2026-06-02

### Added
- **Disk manager** (`src/disk_manager.py`, `frontend/js/disk.js`): monitor and clean up model checkpoints, training artifacts, and cached data directly from the UI. Includes `scripts/cleanup_checkpoints.py` for CLI use.
- **Training method selector moved to training tab**: "What are you training?" full block (description, Apply Suggested Settings, preset notes) now lives at the top of Step 3. Dataset tab retains a compact select-only control.



## [2.0.2] - 2026-06-02

### Added
-

### Changed
-

### Fixed
-



## [2.0.1] - 2026-05-29 "Workshop"

### Fixed
- **GPU memory leak after failed training jobs**. When a job died mid-load — e.g. `prepare_model_for_kbit_training` OOMing inside `GrimoireTrainer.__init__` on a 25B MoE — the previous job's ~46 GiB of CUDA tensors stayed allocated and the next queued job hit `CUDA out of memory` at model load. Root cause: a partially-constructed trainer (optimizer / accelerator / dataloader / `trainer.model` attrs) kept strong references to model parameters past the `finally` block's `del model; gc.collect(); empty_cache()`, so the caching allocator couldn't release the memory. Fix: `_cleanup_training_resources` in `src/training_runner.py` now (a) nulls a known set of trainer ref-holding attributes (`optimizer`, `lr_scheduler`, `accelerator`, `train_dataloader`, `eval_dataloader`, `model`, `ref_model`, `callbacks`) before `del trainer`, and (b) forcibly replaces every CUDA-resident `param.data` / `buffer.data` with an empty CPU tensor before `del model`, guaranteeing the CUDA storage is dropped even when peft hooks / accelerator state / callbacks still hold the `Parameter` objects. For Atelier diffusion adapters (which aren't `nn.Module` themselves) the helper now walks known sub-model attributes (`transformer`, `unet`, `model`, `vae`, `text_encoder`, `text_encoder_2`, `image_encoder`) and releases each. Three `gc.collect()` passes break circular refs created by gradient-checkpointing hooks. The shared helper is used by all three runners (text / VLM / diffusion), so Atelier and Artemis benefit automatically.
- **Single-GPU MoE 4-bit load failures**: `device_map="auto"` was occasionally spilling MoE experts to CPU on single-GPU rigs even with plenty of headroom, after which bnb 4-bit refused the dispatch with "Some modules are dispatched on the CPU or the disk." Now uses `device_map={"": 0}` whenever `torch.cuda.device_count() == 1`, bypassing the auto-dispatcher's conservative per-module estimates. Multi-GPU setups still get `"auto"` for sharding.

### Added
- **`tests/test_cleanup.py`**: 14 unit tests for `_cleanup_training_resources` and the new `_release_cuda_tensors` helper. Cover the None-safety / partial-trainer / mixed CPU+CUDA / broken-iterator / adapter-self-reference / weakref-collection cases. CPU-only — runs under the existing conftest torch mock via sentinel-based reassignment checks.

## [2.0.0] - 2026-05-24 "Workshop"

### Added
- **Diffusion training is now a first-class Merlina backend** via [Atelier](https://github.com/Schneewolf-Labs/atelier). Three new training modes — `diffusion_qwen_image` (Qwen-Image text-to-image LoRA), `diffusion_qwen_edit` (Qwen-Image-Edit image-to-image LoRA), `diffusion_sdxl` (SDXL LoRA) — accepted by the existing `TrainingConfig` and dispatched to a new `src/training_runner_diffusion.py` runner. Same job lifecycle / WebSocket / preflight surface as the text + VLM paths.
- **`src/training_runner_diffusion.py`**: parallel narrow path mirroring `run_vlm_training_sync`'s contract but the body is Atelier-driven — loads an Atelier `ModelAdapter` (`QwenImageAdapter` / `QwenEditAdapter` / `SDXLAdapter`), runs `cache_embeddings` to pre-compute text + image embeddings (with the staged-load pattern so encoders + transformer don't have to coexist in VRAM during the cache pass), frees encoders, moves the transformer onto the GPU, then drives `AtelierTrainer` with `FlowMatchingLoss` + LoRA. Reuses the existing `WebSocketCallback` unchanged — Atelier's callback fire loop is duck-typed so the same callback object works across both engines.
- **Generalized dispatch**: the `training_mode.startswith("vlm_")` if-statement in `run_training_sync` is now a `_resolve_sibling_runner(config)` helper that picks a parallel runner by (a) explicit `model_type` (new `'diffusion'` value joins `'vlm'`) or (b) legacy `training_mode` prefix sniffing for backward compatibility. Easy to extend further: add a new `model_type` value and a `training_runner_<x>.py`, register both in the helper.
- **`TrainingConfig` (Pydantic) gains diffusion fields** — all `Optional` so text-mode / VLM-mode requests are unaffected:
  - `model_name` (HF repo id of the diffusion model; falls back to `base_model` if unset)
  - `image_resolution` (square cache + train resolution, default 1024)
  - `lora_rank` (overrides `lora_r` for diffusion runs)
  - `lora_target_modules` (DiT/UNet target list, e.g. `["to_k","to_q","to_v","to_out.0"]`)
  - `dataset_jsonl_path` / `dataset_name` / `dataset_split` (three ways to source the image+caption corpus)
- **Frontend: diffusion picker + form**: `🧠 Model Type` gains a `Diffusion / Image LoRA` option, the `Training Method` dropdown groups text vs diffusion modes under `<optgroup>`s, and a new `🎨 Diffusion Settings` panel (image resolution, LoRA rank override, target modules, dataset JSONL path, HF dataset name) shows when a `diffusion_*` mode is selected.
- **`atelier` + `diffusers>=0.34` added to `requirements.txt`** — pulled via git URL the same way `grimoire-rl` is.
- **`tests/test_diffusion_dispatch.py`** — lightweight unit tests for the `_resolve_sibling_runner` routing, the diffusion mode registry shape, and the new Pydantic field surface. No model weights needed (heavy end-to-end tests live elsewhere and skip under pytest, mirroring `test_artemis_runner.py`).

### Changed
- **Major version bump (1.8.1 → 2.0.0)**. The job dispatcher now reads `model_type` as a first-class engine selector (was: `training_mode` prefix only). Existing text-mode + VLM jobs (no `model_type` set, or `model_type='auto'`/`'causal_lm'`/`'vlm'`) continue to dispatch to the correct runner unchanged — no breaking change for stored configs or external API consumers using the v1 surface. The prefix-sniff fallback (`vlm_*`, `diffusion_*`) means in-flight VLM configs keep working.

### Notes
- Diffusion training currently produces a LoRA at `./models/<output_name>/` in diffusers `pytorch_lora_weights.safetensors` format — directly loadable by `pipeline.load_lora_weights(...)` for inference, drag-droppable into ComfyUI / A1111. GGUF export and HF Hub upload for diffusion LoRAs are out-of-scope for 2.0 (the existing post-hoc upload endpoint can ship the saved directory manually).
- The Atelier QwenImage adapter loads the 38 GiB Qwen-Image transformer to CPU first by default (`defer_transformer=True`) and only moves it to GPU after `free_encoders()` reclaims the ~14 GiB Qwen-VL text encoder. This keeps peak VRAM = max(encoders, transformer) instead of their sum — important on 48 GB cards. Merlina's diffusion runner honors this dance.

### ✨ EPIC additions (the wizard-hat goes ON)

- **Drag-drop image-caption dataset upload** (`/dataset/upload-images` + new `frontend/js/diffusion.js`). Drop a folder of images onto the Diffusion Settings panel → thumbnails appear in a grid with editable caption textareas under each → "Save & Use Dataset" uploads everything, writes the JSONL on the server, and auto-fills the `dataset_jsonl_path` so the training submit Just Works. Filenames default to captions; the user only types if they want to. Replaces the bare "type a JSONL path" text input as the primary flow (advanced users can still expand the collapsed JSONL / HF-name section).
- **Post-training sample image gallery**. After training completes, a new `_generate_post_training_samples` helper spawns `scripts/generate_diffusion_samples.py` as a subprocess (fresh diffusers pipeline, doesn't contend with anything for VRAM since the training process already released the transformer), renders 4 preview images from a curated default prompt set, writes them + a `samples.json` manifest to `./models/<output_name>/samples/`. The job-detail modal grows a `🎨 Sample Renders` section that fetches `/jobs/{job_id}/samples` on open + again on completion, and renders the gallery with the prompts as captions. Mid-training previews remain a 2.0.1 follow-up (needs proper VRAM scheduling to avoid OOM).
- **Inference Playground for diffusion LoRAs** (merged into the existing Inference section via a "Model kind" toggle — was a separate nav entry pre-merge). Pick base model + a trained LoRA from `./models/`, type a prompt, hit `✨ Conjure Image`. `POST /diffusion/generate` runs the same subprocess script with a single-prompt list, returns a URL to the PNG, and the playground shows it inline with cache busting. `GET /diffusion/loras` powers the LoRA picker by scanning `./models/` for `pytorch_lora_weights.safetensors` files. Per-request output dirs (`./models/<name>/playground/<id>/`) so generation history is browsable later.
- **Pydantic config**: new Optional fields `sample_prompts` (override the default preview prompts) and `sample_num_steps` (denoise step count for the previews). Both ignored on text/VLM jobs.
- **Static mounts**: `/uploads` (for image dataset thumbnails) and `/model-files` (for sample previews + playground outputs) so the frontend can fetch images directly without needing a per-file API endpoint.

### 🛠 Fixes surfaced by the first live diffusion training

Four bugs landed in follow-up commits after the first end-to-end POST /train submit. All from real runs:

- **LoRA save format** (Atelier-side, [Schneewolf-Labs/atelier#4](https://github.com/Schneewolf-Labs/atelier/pull/4)): `QwenImageAdapter.save_lora` was writing keys in the legacy diffusers layout (`base_model.model.…lora.down/up.weight`) that modern `pipe.load_lora_weights` couldn't load — every Atelier-trained LoRA was unloadable until the converter was dropped + the PEFT wrapper prefix explicitly stripped. Cascades into Merlina's post-training samples + playground inference (both would have failed). Merlina pulls atelier from main, so the fix lands on next install.
- **Relative image paths**: `_materialize_image_dataset` opened `row["image"]` from the runner's cwd instead of resolving against the JSONL's parent dir. JSONLs with paths like `images/<flame_id>.png` blew up with FileNotFoundError. Fixed to resolve relative paths for `image`, `chosen`, and `rejected` keys against the JSONL's dir.
- **Exception-handler masking the original error**: failure-path WebSocket call missed the required `progress=` positional, so any real exception turned into a `TypeError` that buried the cause in the logs. Now passes `progress=0.0`.
- **Job status stuck at the previous stage during training**: `WebSocketCallback.on_log` sent `status="training"` to the websocket but didn't mirror it into the JobManager DB, so HTTP `/jobs` kept reporting whatever the previous status was. Now includes `status="training"` in the `job_manager.update_job()` call.

### 🪄 Preflight + Pydantic gating (no more LLM-shaped noise on diffusion submits)

- `validate_config` gates the LLM-centric checks (VRAM math via causal-LM size tables, model access via transformers AutoConfig, dataset columns, "training without 4-bit" advisory) behind `not is_diffusion(config)`. A small `_check_diffusion_config` runs in their place: warns on missing dataset source, errors on nonexistent `dataset_jsonl_path`, warns at LoRA rank > 512 (vs the LLM threshold of 64). GPU / Disk / Tokens / Deps still run for both paths.
- New `_normalize_diffusion_mode` Pydantic validator on `TrainingConfig` forces `use_4bit=False` + `export_gguf=False` when `model_type='diffusion'` or `training_mode` starts with `diffusion_`. Saves having to remember to send the right shape from API clients; the UI's diffusion form doesn't surface these knobs anyway.

### 📂 Image dataset preview + inline editing

Dataset editing is a first-class 2.0 feature. Image datasets had no persistent preview path — once you uploaded or pointed at a JSONL, the only "preview" was the in-flight blob: URLs from the drag-drop session. And the existing `/dataset/preview` is text-shaped (returns rows as strings), so an image dataset showed up as a list of file paths.

- **`GET /dataset/preview-images?jsonl_path=…&limit=&offset=&image_column=&caption_column=`** — reads the JSONL, returns rows with `prompt` + resolved `image_path` + `image_url`. Pagination (24/page default). Probe order: `image` → `chosen` → `rejected` for images, `prompt` → `caption` for text — covers diffusion AND Artemis VLM (image+caption) shapes without configuration. `image_column` / `caption_column` query params override for datasets with non-standard column names.
- **`GET /dataset/image-content?path=…&jsonl_path=…`** — serves a single image file. **Path-safety**: the requested path must resolve under the JSONL's parent dir OR under `./uploads/`. Endpoint isn't an arbitrary local-file reader.
- **`POST /dataset/save-jsonl`** — applies `edits` (overwrite captions at specified row_indexes) + `deletes` (drop rows entirely). Atomic rewrite via `.tmp` + rename. Creates a `.bak` next to the file on first edit so misclicks are recoverable. `caption_column` field lets VLM edits write to `caption` instead of `prompt`.
- **Frontend**: 👁 Preview & Edit button next to the JSONL path input. Editable thumbnail grid (24/page) with pagination + dirty-state counter + delete-mark toggles + caption textareas. Visual cues: edited captions get a purple border; deleted rows go red + dimmed + restorable. Image dataset section is now visible for both diffusion AND VLM modes (was diffusion-only); diffusion-only sub-fields (rank/targets/resolution) stay hidden in VLM mode.

## [1.8.1] - 2026-05-29

### Added
- **Artemis VLM Stage 2 dataset reader** (`_load_image_caption_dataset` gains an ArtemisMix-shape branch with a length filter)
- **A3 checkpoint loader for vlm_stage2** — continue from an existing A3 checkpoint instead of rebuilding the projector + decoder graft

(Released without a CHANGELOG entry on main; this entry added retroactively when 2.0.0 rebased on top.)

## [1.8.0] - 2026-05-24 "Artemis Extract"

### Changed
- **Artemis VLM module extracted to a standalone package**: the model classes (`ArtemisVLMConfig`, `ArtemisVLMForConditionalGeneration`, `ArtemisVLMProjector`, `ArtemisVLMProcessor`, `ArtemisDataCollator`, `artemis_loss_fn`) now live in the dedicated [`Schneewolf-Labs/Artemis`](https://github.com/Schneewolf-Labs/Artemis) repo (package name `artemis-vlm`, apache-2.0). Merlina's `src/artemis_vlm.py` is deleted; `src/training_runner_vlm.py` now imports from the external package (`from artemis_vlm import ...`).
- **Merlina's `requirements.txt` gains `artemis-vlm @ git+https://github.com/Schneewolf-Labs/Artemis.git`** as a dependency. The package is only loaded when `training_mode` starts with `vlm_`, so text-mode users pay no runtime cost beyond the install.
- **Tests reorganized**: the four model-class hardware-smoke tests (`test_artemis_vlm.py`, `test_artemis_processor.py`, `test_artemis_collator.py`, `test_artemis_stage_gen.py`) moved to the Artemis repo's `tests/`. The Merlina-side runner-glue smoke (`tests/test_artemis_runner.py`) stays here — it tests `src/training_runner_vlm.py`, which is Merlina-specific orchestration.
- **`CLAUDE.md` Artemis section** updated to point at the external repo for model/architecture documentation, and now describes only the Merlina-side integration surface (`run_vlm_training_sync`, dispatch hook, Pydantic fields, runner glue).

### Why
Merlina is training infrastructure (FastAPI app, job queue, WebSocket); the VLM model classes are a library others should be able to consume without depending on Merlina. The original consolidation in v1.6.0 was the fastest path to a working pipeline, but it bound the model definitions to internal infra. Spinning them out is the right long-term shape: `flammenai/Mahou-2-VLM` (planned) can `pip install artemis-vlm` and graft onto Mahou-1.5 without pulling in Merlina's FastAPI app.

### Migration notes
- No API-level change: `POST /train` with `training_mode: "vlm_stage1"` or `"vlm_stage2"` works exactly the same. All Artemis Pydantic fields (`vision_model_id`, `stage`, `image_column`, `streaming`, etc.) are unchanged.
- The currently-running Stage-1 process (started under v1.7.1) is unaffected — `src.artemis_vlm` was already loaded into its Python memory before this refactor. Future restarts pick up the external package automatically via the new requirement.
- Users with a local clone should `pip install -r requirements.txt` after pulling to install the `artemis-vlm` dependency.

## [1.7.1] - 2026-05-20

### Added
- **Streaming support in the VLM dataset loader** (`_load_image_caption_dataset`): new `streaming: Optional[bool]` field on the Pydantic `TrainingConfig`. When set with a bounded `dataset.max_samples`, the runner uses `load_dataset(..., streaming=True).take(N)` and materializes only those N rows into an Arrow-backed `Dataset` via `from_generator`, with image bytes stored once through the `Image()` feature so PIL decode stays lazy at training time. The whole-corpus shard download is bypassed entirely.

### Fixed
- **Huge sharded webdataset corpora are now actually usable**: previously, pointing `vlm_stage1` at `BLIP3o/BLIP3o-Pretrain-Long-Caption` (2,891 webdataset shards) caused `load_dataset()` to download every shard before `.select(range(max_samples))` could take effect — projected ~7 hours of download for 25k usable samples, with ~1TB of disk burned on shards we'd never see. With `streaming: true`, that same 25k materializes in ~36 seconds. The non-streaming path is unchanged (still the right choice for small, single-file datasets).

## [1.7.0] - 2026-05-20 "Artemis Runner"

### Added
- **Artemis VLM training is now wired through Merlina's `/train` API**: two new training modes — `vlm_stage1` (projector-only alignment on image-caption corpora) and `vlm_stage2` (full multimodal instruction FFT) — accepted by the existing `TrainingConfig` and dispatched to a new `src/training_runner_vlm.py` runner. The text-mode `run_training_sync` is unchanged; VLM modes are handled by an early-dispatch branch that delegates to `run_vlm_training_sync(...)`.
- **`src/training_runner_vlm.py`**: parallel narrow path mirroring `run_training_sync`'s contracts (WebSocketCallback, JobManager status updates, GPU cleanup in all exit paths) but the body is multimodal-specific. Assembles `ArtemisVLMForConditionalGeneration.from_a2_and_vision(...)`, builds `ArtemisVLMProcessor`, lazy-decodes images through an internal `_ArtemisImageCaptionAdapter` (so BLIP3o-scale corpora don't have to fit in RAM), hands a custom `ArtemisDataCollator` to `GrimoireTrainer`, and uses `artemis_loss_fn` so the model's internal CE drives training. `set_training_stage()` is honored via grimoire's `requires_grad`-filtered optimizer — no manual param-group plumbing.
- **`TrainingConfig` (Pydantic, API layer) gains Artemis fields** — all `Optional` with sensible defaults so text-mode requests are unaffected:
  - `vision_model_id` (default `Qwen/Qwen3-VL-2B-Instruct`)
  - `stage` (`stage1` | `stage2`, default `stage1`)
  - `unfreeze_vision_top_n` (default 0)
  - `image_token_id` (default 22, matching A1/A2's repurposed-reserved-token layout)
  - `min_pixels` / `max_pixels` (dynamic-resolution caps)
  - `image_column` / `caption_column` (dataset column overrides)
  - `instruction` (user-side prompt paired with each image)
- **`tests/test_artemis_runner.py`** — end-to-end smoke for the runner glue: a synthetic 16-row image+caption set, the full `run_vlm_training_sync` path, asserts finite decreasing loss + `models/<name>/` checkpoint + terminal `status=completed`. Same `pytest`-collection skip pattern as the other Artemis tests; meant to be run as `python tests/test_artemis_runner.py` on the GB10.

### Notes
- Stage-1/Stage-2 are full-FT runs (no LoRA), so the post-training LoRA-merge / GGUF-export / HF-upload pipelines from the text runner are intentionally NOT wired into the VLM path yet — the saved checkpoint at `./models/<output_name>/` is the final artifact and can be uploaded with the existing post-hoc `/models/{name}/upload` endpoint. Wiring the full upload pipeline into the VLM runner is a follow-up after a real Stage-1 / Stage-2 pair has been shipped.

## [1.6.0] - 2026-05-20 "Project Artemis"

### Added
- **Project Artemis — multimodal VLM scaffolding** (`src/artemis_vlm.py`): a LLaVA-style graft adding vision-language capability to A-series (or any `MistralForCausalLM`-class) decoders. Path B by design — vision is composed *around* the decoder rather than modifying it, so the underlying text capabilities (reasoning, tools, identity) are preserved by construction.
  - `ArtemisVLMConfig` — composite config (`Qwen3VLVisionConfig` + text config + `image_token_id`/`video_token_id`).
  - `ArtemisVLMForConditionalGeneration` — composes Qwen3-VL's vision tower + a fresh 2-layer MLP projector (`vision out_hidden → text hidden`) + an unmodified language model. `from_a2_and_vision(a2_path, vision_model=...)` helper assembles without double-instantiating the decoder. `set_training_stage("stage1"|"stage2", unfreeze_vision_top_n=0)` toggles requires_grad for the two-stage recipe. `prepare_inputs_for_generation` injects the image only at step 0 so `generate()` works through standard `GenerationMixin`.
  - `ArtemisVLMProcessor` — wraps `Qwen2VLImageProcessor` with `patch/temporal/merge` sourced from the model's `vision_config` (prevents the Qwen2-VL `patch=14` vs Qwen3-VL `patch=16` per-patch-dim drift). Mirrors `Qwen3VLProcessor.__call__` expansion: each `<|image_pad|>` is replaced with `grid_thw.prod() // merge_size**2` copies, matching the model's merged feature count. `max_pixels` caps dynamic-resolution token blow-up on large images.
  - `ArtemisDataCollator` — multimodal batching: per-example processor run, prefix-trick label masking (prompt + every `<|image_pad|>` → -100), batch padding, flat `pixel_values` concat, per-image `image_grid_thw` stack. Produces a dict ready for `model(**batch)` with `labels`.
  - `artemis_loss_fn(model, batch, training)` — grimoire-compatible `(loss, metrics)` adapter; the collator's labels drive the standard CausalLM loss.
- **Four standalone tests** in `tests/test_artemis_*.py` validate (1) model assembly + merged vision-path shape + forward, (2) chat-template ↔ `<|image_pad|>` expansion round-trip on a real image, (3) batched multimodal training step with finite loss, (4) staged-freeze param counts + multimodal `generate()` + the loss adapter.
- **`CLAUDE.md`** gains an Artemis VLM section documenting the Path-B architecture, public API, and two-stage training recipe, plus a LoRA-merge / `modules_to_save` / repurposed-tokens note in *Important Implementation Notes* (lessons surfaced during the v1.5.x VLM-fix line of work).

### Notes
- The `training_runner` multimodal switch (selecting `ArtemisVLM` + `ArtemisDataCollator` + `artemis_loss_fn` + `set_training_stage` in the live training path) and image loading in `dataset_handlers` are intentionally **not in this PR** — they are data-coupled and will ship alongside the first real Stage-1/Stage-2 runs.

## [1.5.1] - 2026-05-15

### Fixed
- **VLM processor save no longer silently writes a bare tokenizer**: `AutoProcessor.from_pretrained` on an adapter directory (no `preprocessor_config.json`) returns just the tokenizer wrapped as a "processor". The merge fallback chain in `gguf_exporter.merge_lora_to_directory` and `training_runner._save_processor` now rejects results that lack an `image_processor`/`video_processor` and falls through to the base model, so VLM uploads actually contain processor config.
- **Post-hoc upload + GGUF export endpoints auto-detect VLMs**: `/models/{name}/upload` and `/models/{name}/export-gguf` previously used a strict `request.model_type == "vlm"` check, which silently treated `model_type="auto"` (the UI default) as text-only — skipping the VLM processor save and the visual-weight grafting in the merge. They now share the training-time `_get_auto_model_class` detection via a new `_resolve_is_vlm()` helper.
- **`generate_model_readme` no longer crashes on post-hoc uploads**: the function used to access training-only fields (`batch_size`, `learning_rate`, etc.) directly, which raised `AttributeError` on the minimal `SimpleNamespace` built by post-hoc endpoints. Each config row is now guarded with `getattr` and skipped when absent, so post-hoc readmes contain just the fields we know.
- **Silent failures are now visible**: `_save_processor` failures (e.g., missing `Pillow`/`torchvision`) log at WARNING instead of DEBUG.

### Added
- **`Pillow` listed in `requirements.txt`** and `torchvision` called out as a VLM requirement in `README.md`. Without these, image processors fail to load.
- **Post-hoc upload enriches READMEs from `adapter_config.json`**: LoRA rank, alpha, dropout, and target modules are pulled from the adapter config when generating the model card for a re-uploaded LoRA checkpoint.



## [1.5.0] - 2026-04-18 "Liger Familiar"

### Added
- **Multi-GPU DDP training**: When multiple GPUs are available, training now launches as a subprocess via `accelerate launch` for proper Distributed Data Parallel. New `multi_gpu_strategy` config field (`auto`/`ddp`/`single`) and UI selector. Includes a standalone `src/train_worker.py` entry point with file-based progress reporting and graceful SIGTERM stop.
- **Upload / re-upload to HuggingFace Hub for finished jobs**: New `POST /jobs/{job_id}/upload` endpoint and "Upload to Hub" button in the job monitor lets you push trained artifacts after a job has completed or stopped — no retraining required. Configurable token, repo name, merge preference, and privacy per upload.
- **Muon optimizer**: Select `muon` from the optimizer dropdown to use Grimoire's native MomentUm Orthogonalized by Newton-Schulz implementation, with `muon_momentum` config field (default `0.95`).
- **Full Adafactor configuration**: Exposes `relative_step`, `scale_parameter`, `warmup_init`, `decay_rate`, `beta1`, and `clip_threshold` through Pydantic config, training runners, and frontend UI with conditional show/hide based on optimizer selection.
- **Liger Kernel support**: New `use_liger` flag patches the model with Grimoire's Liger Kernel fused ops (RMSNorm, RoPE, SwiGLU) for faster, lower-VRAM training on Llama, Mistral, Qwen, Gemma, and Phi family models. Pre-flight check verifies the `liger-kernel` package is installed when enabled.
- **torch.compile integration**: New `torch_compile` flag wraps the model with `torch.compile` for fused PyTorch 2.x kernels.
- **NEFTune regularization**: New `neftune_alpha` field exposes Grimoire's embedding-noise regularization (set e.g. `5.0` to enable, leave empty to disable).
- **Eval-on-start**: New `eval_on_start` flag runs an initial baseline evaluation pass before training begins.
- New "🦁 Grimoire Optimizations" section in the training UI exposing all of the above.
- W&B run name suffixes (`-liger`, `-compile`) when these features are enabled.
- **Server-side secrets**: HF and W&B tokens can now be set in `.env` and clients may omit them from request bodies. New `GET /env/secrets` endpoint (booleans only) and frontend hint marking token inputs optional when the server already has them.
- **System prompt override**: New per-job system prompt override with `fill_empty` (only fill missing) and `replace_all` (overwrite every sample) modes.
- **Persistent job names**: `/jobs` now returns the stored `output_name` so the sidebar shows friendly names (e.g. `Hemlock2-Coder-7B`) instead of raw job IDs after page or server reloads.
- **Torch version pre-flight checks**: Startup warning and pre-flight check verify `torch >= 2.5.0` and torchvision compatibility.
- **Decoupled upload errors**: Upload failures no longer mark a successful training run as `failed`. Upload errors are stored in a new `upload_error` field (DB migration included), surfaced as a warning banner in the UI with a retry button.
- Favicon generated from `merlina.png`.

### Changed
- HuggingFace Hub uploads now save the merged model to disk first, then push via `upload_folder`, instead of streaming through `push_to_hub`. This enables the new VLM state-dict repair pass before upload.
- `torch`, `torchvision`, `torchaudio`, and `xformers` removed from `requirements.txt`. GPU environments (RunPod, Colab, etc.) ship a CUDA-matched torch build; letting pip upgrade torch independently broke `torchvision::nms`. README documents the correct `--index-url` install.
- Model cards now include `pipeline_tag` in YAML frontmatter (`image-text-to-text` for VLMs, `text-generation` for LLMs) plus VLM-specific tags so HuggingFace classifies and surfaces models correctly.
- Replaced deprecated `torch_dtype` with `dtype` in `from_pretrained` calls.
- Added `.env` to `.gitignore`.

### Fixed
- **VLM state dict on merge+upload**: After PEFT `merge_and_unload` on VLM architectures (e.g. Qwen3.5-VL), `save_pretrained` could produce triple-nested `language_model` keys, misplaced visual prefixes, and missing MTP/visual weights. New `fix_vlm_state_dict_on_disk()` validates and repairs the saved safetensors before upload.
- **VLMs unloadable with `AutoProcessor.from_pretrained()`**: Processor and `preprocessor_config.json` are now copied from the base model and saved/uploaded alongside the merged model.
- **VLM `generation_config.json`** is now saved from the base model so merged VLMs use the correct `eos_token_id` and other generation defaults.
- **VLMs misclassified as text-only on HuggingFace** even with vision weights present — fixed via the model card `pipeline_tag` change above.
- **HF Hub `404 Repository Not Found` on upload**: `upload_folder()` was being called with the bare `output_name` instead of the namespace-prefixed `repo_id` returned by `create_repo()`.
- **Adafactor kwargs leaked to other optimizers**: Adafactor-specific keyword arguments are now only passed to `TrainingConfig` when the optimizer is actually `adafactor`, preventing crashes with `adamw_8bit_paged` and friends.
- **Multi-GPU was doubling steps and producing NaN loss**: Direct multi-GPU runs without `accelerate launch` caused incorrect optimization-step accounting and NaN loss from `device_map="auto"` sharding. Fixed by the new DDP subprocess path.
- **`train_worker` crash modes**: Guarded `import wandb` for environments without it, propagate `was_stopped` to the upload step so stopped jobs aren't marked `completed`, guarded `eval_dataset.map()` against `None` when `test_size` produces no eval split, and wrapped config loading in `try/except` so failures land in the progress file/DB instead of crashing silently.
- **`UnboundLocalError` masquerading as a training failure**: `del trainer, model` left names unbound for the `finally` block, causing the outer `except` to record a successful run as failed. Variables are now reassigned to `None` after `del` and upload setup is wrapped in its own `try/except`.
- **Upload button invisible**: Replaced undefined `--accent-gold` CSS variable with `--wizard-yellow`, and ensured all jobs are tracked in `activeJobs` on load so status is available when opening details from the sidebar.
- **`multi_gpu_strategy` accepted invalid values**: Now typed as `Literal["auto", "ddp", "single"]` so Pydantic rejects bad input at validation time. Shared `_make_training_callback()` between `/train` and `/jobs/{job_id}/retry` to eliminate divergent behavior.



## [1.4.1] - 2026-03-28

### Fixed
- **VLM loading on transformers v5+**: `AutoModelForVision2Seq` was removed in transformers v5. Now imports `AutoModelForImageTextToText` (v5+) with fallback to `AutoModelForVision2Seq` (v4).
- Bumped minimum `transformers` requirement to `>=5.0.0`.

## [1.4.0] - 2026-03-24 "Crystal Ball"

### Added
- **VLM Support**: Auto-detects vision-language models (Qwen-VL, LLaVA, etc.) and loads with correct `AutoModelForVision2Seq` class, preserving vision capabilities. Manual override via `model_type` dropdown (Auto/CausalLM/VLM).
- **Suggested Settings Presets**: Paper-backed recommended hyperparameters for all 7 training methods. "Apply Suggested Settings" button fills in optimal learning rate, beta, epochs, etc. per method. Available via `GET /presets/{mode}` API.
- **Multi-Dataset Concatenation**: Add multiple HuggingFace datasets to combine for training. Each additional source supports its own column mapping. All sources concatenated before formatting and splitting.
- **Dataset Deduplication**: Remove duplicate samples before training with configurable strategies (prompt, chosen, prompt+chosen, exact match). Toggle in Advanced Options.
- **Dataset Previewer Navigation**: Browse dataset samples one at a time with Prev/Next buttons, jump-to-index, and position indicator. Preview endpoints support `offset`/`limit` pagination.
- **Section Navigation UI**: Sticky tabbed banner (Model, Dataset, Training, Jobs) replaces scrolling through one long page. Auto-switches to Jobs tab after submitting training.
- **Output Name Generator**: "Generate" button creates model names from base model + dataset + training method (e.g. `Qwen2.5-7B-Instruct-MyDataset-ORPO`).
- Per-source `column_mapping` field on `DatasetSource` for multi-dataset workflows.
- `GET /presets` endpoint listing all available presets.

### Changed
- SimPO suggested beta is 2.0 (was defaulting to 0.1, matching DPO — 20x too low per the SimPO paper).
- IPO suggested beta is 0.01 (was 0.1 — IPO's beta has inverted meaning, smaller = stronger margin).
- SFT suggested learning rate is 2e-4 for LoRA (was 5e-6 — LoRA rates should be ~10x full fine-tuning).
- KTO suggested batch_size is 4 (per-step batch must be >= 4 for stable KL estimation per the KTO paper).
- All preference methods suggest 1 epoch and lora_dropout=0 (paper consensus: preference methods overfit fast, dropout interferes with preference signal).
- Jobs section is always accessible via nav tab (no longer auto-hidden when empty).

### Fixed
- VLM models (e.g. `Qwen3_5ForConditionalGeneration`) were silently loaded as text-only `Qwen3_5ForCausalLM`, stripping vision components. Fixed in both training and LoRA merge paths.



## [1.3.0] - 2026-03-14 "Seven Spells"

### Added
- **Messages Format Support**: Automatic detection and conversion of the common "messages" chat dataset format
  - Multi-turn conversation support (user/assistant turns combined with double newlines)
  - System message extraction into dedicated `system` field
  - Toggleable via UI checkbox or `convert_messages_format` API parameter (enabled by default)
  - New module: `dataset_handlers/messages_converter.py`
- **DPO Mode** (Direct Preference Optimization): Log-ratio preference learning with `beta` and `label_smoothing` parameters
- **SimPO Mode** (Simple Preference Optimization): Reference-free DPO variant with length-normalized rewards and configurable `gamma` margin
- **CPO Mode** (Contrastive Preference Optimization): Reference-free contrastive learning with `label_smoothing` support
- **IPO Mode** (Identity Preference Optimization): Squared-loss DPO variant, more robust to noisy preferences
- **KTO Mode** (Kahneman-Tversky Optimization): Binary feedback optimization using prospect theory; works with unpaired data and optional rejected responses
- Dynamic hyperparameter UI: `gamma` field appears for SimPO, `label_smoothing` for DPO/CPO
- Messages format detection banner in dataset preview UI
- Example scripts for messages format usage
- Test coverage for messages format conversion and toggle behavior

### Changed
- Training mode selector expanded from 2 modes to 7 (ORPO, SFT, DPO, SimPO, CPO, IPO, KTO)
- `TrainingConfig` now accepts `beta`, `label_smoothing`, and `gamma` hyperparameters
- Dataset preview endpoints enhanced with messages format detection and conversion
- Frontend dynamically adapts parameter fields based on selected training mode



### Planned
- Semantic versioning system
- Version tracking and changelog management
- Automated version bumping tools

## [1.2.0] - 2024-12-15 "Magical Memories"

### Added
- **SFT Mode**: New Supervised Fine-Tuning mode alongside ORPO
  - Train with only chosen responses (rejected field not required)
  - Traditional supervised learning for instruction following
  - Configurable via `training_mode` parameter
- Dynamic UI that adapts based on selected training mode
- `SFTTrainer` integration from TRL library

### Changed
- Dataset requirements now flexible based on training mode
- UI displays relevant fields based on ORPO vs SFT mode selection
- Training pipeline automatically selects appropriate trainer

### Documentation
- Updated CLAUDE.md with training mode documentation
- Added SFT vs ORPO usage guidelines

## [1.1.0] - 2024-11-30 "Persistent Power"

### Added
- **Persistent Job Storage**: SQLite database for job history
  - `JobManager` class for CRUD operations
  - Job history survives server restarts
  - Training metrics time-series storage
- **Real-time WebSocket Updates**: Live training progress
  - WebSocket connections per job
  - Real-time status, metrics, and GPU memory updates
  - `WebSocketManager` for connection handling
- **Pre-flight Validation**: Configuration validation before training
  - GPU availability and VRAM checks
  - Disk space validation
  - Model access and gating checks
  - Dataset configuration validation
  - Hyperparameter sanity checks
- **Job Queue System**: Priority-based job queue
  - Configurable concurrent job limit
  - Priority levels: LOW, NORMAL, HIGH
  - Queue position tracking
  - Job cancellation support
- **Local Model Support**: Load models from local directories
  - Absolute and relative path support
  - Automatic path detection
  - Pre-flight validation for local paths
- **HuggingFace Hub Privacy Control**: Public/private repository selection
  - `hf_hub_private` parameter
  - Configurable during push_to_hub

### Changed
- Training logic moved to modular `training_runner.py`
- Enhanced error handling and logging
- GPU memory tracking during training
- Configuration system centralized in `config.py`

### Added - API Endpoints
- `POST /validate` - Validate configuration
- `GET /jobs/history` - Paginated job history
- `GET /jobs/{job_id}/metrics` - Detailed training metrics
- `GET /stats` - Database and system statistics
- `WebSocket /ws/{job_id}` - Real-time training updates
- `GET /queue/status` - Queue statistics
- `POST /jobs/{job_id}/stop` - Cancel/stop jobs

### Added - Files
- `src/job_manager.py` - Job persistence layer
- `src/websocket_manager.py` - WebSocket management
- `src/preflight_checks.py` - Configuration validation
- `src/training_runner.py` - Enhanced training logic
- `src/job_queue.py` - Job queue management
- `data/jobs.db` - SQLite database (runtime)

### Documentation
- Comprehensive v1.1 feature documentation in CLAUDE.md
- Example scripts for new features
- WebSocket integration guide

## [1.0.0] - 2024-11-01 "Magical Beginnings"

### Added
- **Initial Release**: ORPO training system
- **Dataset Pipeline**: Modular loader and formatter system
  - `DatasetLoader` abstraction (HuggingFace, Local, Upload)
  - `DatasetFormatter` abstraction (ChatML, Llama3, Mistral, Tokenizer)
  - `DatasetPipeline` orchestration
- **Web UI**: Wizard-themed interface
  - Dataset configuration and preview
  - Training job submission
  - Status polling and progress tracking
- **Training Features**:
  - ORPO (Odds Ratio Preference Optimization)
  - LoRA adapter support
  - 4-bit quantization for memory efficiency
  - Flash Attention support (Ampere GPUs and newer)
- **Model Support**:
  - HuggingFace Hub model loading
  - Automatic tokenizer chat template detection
  - Multi-format support (ChatML, Llama3, Mistral, etc.)
- **Dataset Sources**:
  - HuggingFace Hub datasets
  - Local JSON/JSONL files
  - Direct file upload
- **API Endpoints**:
  - `POST /train` - Submit training job
  - `GET /status/{job_id}` - Job status
  - `POST /dataset/preview` - Raw dataset preview
  - `POST /dataset/preview-formatted` - Formatted preview
  - `POST /dataset/upload-file` - File upload
- **Configuration**:
  - Environment variable support (.env)
  - Flexible training parameters
  - GPU selection and optimization settings

### Core Components
- `merlina.py` - FastAPI application
- `dataset_handlers/` - Dataset pipeline
  - `base.py` - Abstract interfaces
  - `loaders.py` - Dataset loaders
  - `formatters.py` - Format strategies
  - `validators.py` - Validation logic
- `frontend/` - Web interface (HTML/CSS/JS)
- `config.py` - Configuration management

### Documentation
- `CLAUDE.md` - Comprehensive development guide
- `README.md` - User documentation
- `.env.example` - Configuration template
- Example training scripts

---

## Version Categories

- **Added**: New features
- **Changed**: Changes in existing functionality
- **Deprecated**: Soon-to-be removed features
- **Removed**: Removed features
- **Fixed**: Bug fixes
- **Security**: Security vulnerability fixes

## Semantic Versioning Guide

- **MAJOR (X.0.0)**: Breaking changes, incompatible API changes
- **MINOR (1.X.0)**: New features, backwards-compatible additions
- **PATCH (1.0.X)**: Bug fixes, backwards-compatible fixes

## Links

- [Keep a Changelog](https://keepachangelog.com/)
- [Semantic Versioning](https://semver.org/)
- [Merlina Repository](https://github.com/Schneewolf-Labs/Merlina)
