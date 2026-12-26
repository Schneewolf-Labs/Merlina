# Remote Training on Rented Compute ☁️🧙‍♀️

> This guide describes the current self-hosted workflow. The planned
> [Merlina 3 hosted experience](../dev/merlina-3.md) will manage provider
> setup and charge users for execution through Merlina. Self-hosted S3/R2
> artifact handoff is available (see [durable remote artifacts](../dev/artifact-storage.md));
> only the hosted service and billing remain planned.

Train models bigger than your GPUs. Remote mode turns your local Merlina
into a control plane: give it your RunPod API key and it provisions a GPU
instance on **your** account, runs the training there, streams progress
back into the normal Merlina UI/API, pulls the trained adapter home, and
terminates the instance. You pay the provider directly — Merlina just
orchestrates.

> This is different from [running Merlina *on* a pod](runpod.md). Remote
> mode keeps Merlina (and your job history) local and rents machines
> per-job.

## Setup

1. Create a RunPod API key: https://www.runpod.io/console/user/settings.
   Merlina uses RunPod's REST API v2, so a restricted key needs the
   `pods:read`, `pods:write` and `catalog:read` scopes.
2. Add it to your `.env`:
   ```bash
   RUNPOD_API_KEY=rpa_...
   HF_TOKEN=hf_...   # needed: artifacts travel via a private HF repo
   ```
3. Restart Merlina.

## Running a remote job

Add a `remote` block to your training config and submit as usual:

```json
POST /train
{
  "base_model": "mistralai/Mistral-Nemo-Instruct-2407",
  "output_name": "you/my-finetune",
  "training_mode": "sft",
  "use_4bit": true,
  "dataset": {
    "source": {"source_type": "huggingface", "repo_id": "you/my-dataset"}
  },
  "remote": {
    "enabled": true,
    "max_runtime_hours": 12,
    "max_cost_per_hr": 5.0
  }
}
```

Leave the GPU choice out and the **sizing advisor** picks the cheapest
instance that fits: it reads the model's real `config.json` (MoE-aware —
a 1T-parameter Kimi-K2 with 32B active params sizes correctly), estimates
VRAM and disk, and selects GPU type/count from live RunPod offers. Or
pick explicitly with `"gpu_type_id": "NVIDIA H200", "gpu_count": 8`.

Preview the plan first — no money is spent:

```
POST /remote/plan      → sizing, instance pick, est. $/hr, stage layout
GET  /remote/offers    → rentable GPU types with current prices
```

Progress streams into the same job status / WebSocket / metrics endpoints
as local runs. Stop a remote job the normal way (`POST /jobs/{id}/stop`);
the worker checkpoints gracefully and the instance is terminated.

## The piecemeal pipeline

A remote run is a plan of **stages** that hand artifacts to each other
through a durable store (a private HF repo per run, e.g.
`you/merlina-run-job_x`). Because stages only communicate through the
store, each one can run on a different machine:

| Stage | Runs on | Needs | Output |
|---|---|---|---|
| `train` | provisioned GPU instance | VRAM | `adapter` artifact (small) |
| `merge` | control plane, separate instance, or skipped | RAM + disk, **no GPU** | `merged` weights |

`remote.merge_strategy` controls the merge:

- `auto` (default) — merge locally for small bases; **skip for very large
  ones** (>~80 GB native weights), producing an adapter-only run
- `local` — merge on your machine after the adapter is pulled
- `remote` — provision a second, cheaper big-disk instance to merge
  (this is how you merge a model whose weights don't fit your home rig)
- `skip` — adapter-only, always

For 1T-class models (Kimi-K2 and friends) adapter-only is the practical
choice: the trained adapter is a few GB, while merged weights would be
~2 TB to move around. Inference stacks can apply the adapter directly.

## Safety rails

- Instances are **always terminated** when the run ends, fails, or is
  stopped (set `remote.keep_instance_on_failure: true` to keep a failed
  instance for debugging — it keeps billing until *you* kill it).
- **Failed uploads don't throw away the run.** If pushing the trained weights
  off the instance fails, the worker retries a few times, then keeps the
  instance and tries again every 5 minutes for up to `upload_hold_hours`
  (default 2). The job shows an upload error meanwhile, so you can free up Hub
  quota or wait out an outage. The instance bills while it is held; stop the
  job to give up early, or set `upload_hold_hours: 0` to never hold. After that
  the instance is terminated and unpushed weights are lost. Restarting Merlina
  during the hold also ends the run.
- `max_runtime_hours` (default 48) hard-caps the run, including any upload hold.
- `max_cost_per_hr` rejects instance picks above your budget.
- The worker's status endpoint is token-authenticated; provider proxy
  URLs alone aren't enough to read or control your run.

## Current limitations

- Uploads, local files and internal datasets need S3/R2 artifact storage,
  and local files must sit inside `REMOTE_LOCAL_DATA_ROOTS` (see
  [portable remote datasets](../dev/remote-inputs.md)); otherwise use HF Hub
  datasets. The base model must be on the HuggingFace Hub.
- Text-LLM training modes only (no VLM / diffusion remote runs yet).
- Spot/interruptible instances aren't used yet (no mid-run resume).
- Configure via API/config JSON — the form UI is a follow-up.

## Tinker (hosted LoRA training) — SFT and DPO, dry run first

`remote.provider: "tinker"` sends the job to
[Tinker](https://tinker-docs.thinkingmachines.ai/) (Thinking Machines Lab)
instead of renting a GPU. Tinker hosts the base models and the trainer;
Merlina loads, formats and tokenizes your dataset **locally** and drives
the run with `forward_backward` / `optim_step` calls. There is no instance,
so the GPU, disk, merge and artifact-store settings above don't apply, and
local/uploaded datasets work without S3.

```bash
# .env
TINKER_API_KEY=tml-...
TINKER_LIVE_ENABLED=false   # default: dry runs only, no API calls
TINKER_MAX_COST_USD=25      # default spend cap per live run (required unless the job sets one)
```

> **Your training data leaves this machine on a live run.** Tokenizing
> happens locally, but every training example (prompt and response tokens,
> including uploaded and private datasets) is sent to Thinking Machines'
> servers to train on, and the trained weights stay there. Dry runs send
> nothing. Don't run data on Tinker that you aren't allowed to share with a
> third-party processor.

- **Modes:** `sft` and `dpo` only. ORPO, SimPO, CPO, IPO, KTO, full
  fine-tuning (`use_lora: false`) and 4-bit (`use_4bit: true` — set it to
  `false`) are rejected with an explanation.
- **Dry run:** `POST /remote/plan` with `remote.provider: "tinker"` returns
  the model, mode, LoRA mapping, step count, token budget and an estimated
  cost from Tinker's list prices. It never calls Tinker. Submitting a job
  while `TINKER_LIVE_ENABLED` is off tokenizes the dataset with the model's
  HuggingFace tokenizer, stores an exact plan in the job's
  `metrics.tinker_plan`, and stops.
- **Rendering (dry and live runs alike):** rows are rendered and tokenized on
  this machine with the base model's HuggingFace tokenizer: the Tinker model
  id with any variant suffix removed (`org/Model:peft:65536:free` loads
  `org/Model`). A live run trains on exactly the tokens the dry run counted.
  Use `dataset.format.format_type: "tokenizer"` to train in the model's own
  chat template (the plan and preflight warn on `chatml`/`llama3`/... because
  those are Merlina's built-in templates, not the model's). With
  `"tokenizer"`, a tokenizer with no chat template, or a template that fails
  on a row, **fails the job**; there is no fallback to plain text. Choose
  `format_type: "raw"` for pre-rendered text. After the Tinker training
  client is created, its tokenizer is cross-checked against the HF one
  before step 1, in two parts. **Plain text:** a fixed probe string and the
  text between special tokens in the first rendered rows must encode to the
  same ids. **Special tokens:** every special token the template renders
  must map to the same id, via Tinker's lookup (`encode_special`, tried with
  the full `<|...|>` string and then the bare name, or
  `convert_tokens_to_ids`). Whole rendered strings are not compared, because
  Tinker's tokenizers for `thinkingmachines/*` models encode special-token
  *strings* as plain text. Any difference fails the run. If Tinker's
  tokenizer has no special-token lookup, the special-token part is skipped
  with a plan warning; if it can't be loaded at all, the whole check is
  skipped with a warning. The plan's `rendering` block shows the tokenizer,
  format, effort and the parity result.
- **Reasoning effort:** `dataset.format.reasoning_effort` is passed to the
  chat template as `reasoning_effort` (format `"tokenizer"` only). Inkling's
  template renders it as a `Thinking effort level: <n>` system header and
  defaults to 0.9 when unset; set e.g. `0.0` or `"low"` to train at the effort
  you will serve with. The plan warns when the template takes an effort and
  none is set. Templates that don't use it ignore it (`enable_thinking` is
  still passed as before).
- **Long rows:** prompts are fitted exactly as in local training:
  `max_prompt_length` (unset = auto: `max_length` minus the row's response,
  which may claim at most half) and `prompt_truncation` (`keep_end`, the
  default, keeps the end of the prompt; `keep_start` keeps the system prompt
  and tool schemas at the start; `drop` skips rows that don't fit). The
  plan's `prompt_budget` holds the same truncation report the local runners
  store, and a live run is refused (nothing sent) when more than
  `prompt_truncation_tolerance` of the rows would lose prompt tokens.
- **Multi-turn and tool-calling rows (SFT):** with `format_type:
  "tokenizer"`, rows with a `messages` list (OpenAI roles `system` / `user`
  / `assistant` / `tool`, assistant `tool_calls`, tool results with
  `tool_call_id` / `name`, optional `reasoning_content`) and an optional
  `tools` column (function schemas) are **not flattened** on Tinker. Each
  conversation is rendered once with the model's chat template (`tools`,
  `reasoning_effort` and `enable_thinking` passed through), and loss goes on
  the assistant turns: `remote.train_on: "all_assistant"` (default) trains
  every assistant turn, `"last_assistant"` only the last. A turn's trained
  tokens run from its role header (unless the template puts the header in
  the generation prompt, as ChatML does) through its end-of-turn tokens,
  exactly as for single-turn rows; system and user turns, tool results and
  tool schemas carry no loss, and messages after the last assistant turn are
  dropped. Turns are found by rendering each prefix of the conversation and
  requiring it to be an exact token prefix of the whole rendering. Some
  templates render an earlier turn differently depending on what follows
  it: Qwen3-style templates drop `reasoning_content` from assistant turns
  before the last user message. Such rows can't be masked honestly and are
  **errors**, not guesses (`train_on: "last_assistant"` usually works for
  them, since the last turn is never rewritten). Store tool-call `arguments`
  and `tools` as JSON strings or objects; null values inside them are
  flagged in the plan, since a schema merged across rows fills missing keys
  with null. `dataset.deduplicate` is not applied to these rows; column
  mappings, `max_samples`, additional sources and `system_prompt` are.
- **Inkling and tinker-cookbook:** rows render with the model's HF chat
  template, unchanged. For Inkling that puts the tool declaration first
  (before any system message) and resolves a tool result's name from its
  `tool_call_id`. The test suite checks this against tinker-cookbook's
  `tml_v0` renderer: the same conversation gives identical tokens and loss
  weights.
- **Token ids:** for `thinkingmachines/*` models, the rendered text is
  encoded with Tinker's own tokenizer when it is available locally (it comes
  with tinker-cookbook). The HF tokenizer splits some punctuation runs
  differently (e.g. `" ++++ +"`), and the ids have to be the ones Tinker
  trains on. Without Tinker's tokenizer the HF ids are used and the plan
  carries a warning; the plan's `rendering.token_ids` says which was used,
  and a note counts the rows whose ids differ.
- **DPO with messages:** give `prompt` as a message list and `chosen` /
  `rejected` as a string, an assistant message, or a message list (e.g. a
  tool call, its result, and the answer). Only the response's assistant
  messages are trained; earlier assistant turns in the prompt are context.
  DPO rows with only a `messages` column are rejected (they have no
  rejected response).
- **Long conversations:** a trained turn is never cut. With
  `prompt_truncation: "keep_end"` (default) or `"drop"`, a conversation
  longer than `max_length` is dropped; with `"keep_start"` it keeps the
  start up to the end of the last assistant turn that fits whole (dropped if
  none fits). DPO pairs that don't fit are dropped. `max_prompt_length` does
  not apply. Rows dropped, cut, or failing to render all count against
  `prompt_truncation_tolerance`; above it a live run is refused before
  anything is sent. The plan's `conversations` block has the counts, token
  percentiles and the first errors.
- **Preview the render before submitting:** `POST
  /remote/plan?preview_rows=N` (1-50) also loads the first N rows and
  returns them under `preview`, rendered and tokenized exactly as a run
  would: per sequence, `segments` of text marked `trained: true/false`, with
  token counts and a status (`ok` / `cut` / `dropped`). It loads the HF
  tokenizer and the data locally and never calls Tinker. A data problem is
  reported as `preview.error` next to the plan.
- **LoRA targets and the unembedding:** `target_modules` map onto Tinker's
  `train_attn` / `train_mlp` / `train_unembed`. The unembedding (`lm_head`)
  is off unless `target_modules` (or `modules_to_save`) names `lm_head`;
  `"all-linear"` in `target_modules` means attention + MLP + unembedding, as
  on Tinker (PEFT's local `"all-linear"` excludes `lm_head`). The plan's
  `lora.train_unembed_reason` says which setting turned it on, or how to.
- **Free tier:** model ids ending in `:free` (e.g.
  `thinkingmachines/Inkling-2-Mini:peft:65536:free`) are planned at $0 and
  need no cost cap (the running guard still runs, against $0). They allow
  LoRA rank (`lora_r`) up to 64; higher is rejected up front.
- **Model ids with suffixes:** the hosted-model check matches the id exactly
  first; failing that, it accepts an id whose HuggingFace repo (the part
  before the first `:`) is listed by Tinker under another variant, and notes
  the listed variants in the plan. Tinker validates the exact id when the
  training client is created.
- **Live run:** set `TINKER_LIVE_ENABLED=true`. Weights stay in Tinker; the
  job records the Tinker run id (`metrics.tinker.run_id`) and the
  `tinker://` paths for the saved state and the sampler weights in
  `metrics.tinker` (Merlina can't resume from the state yet). Get them out with
  `merlina tinker export` (below).
- **Exporting and freeing Tinker storage:** Tinker bills for storing
  checkpoints (USD 0.10 per GB-month as of 2026-12, about 5.5 GiB per
  Inkling-2-Mini LoRA run). `merlina tinker export <run id | tinker://...> <name>`
  downloads the run's training checkpoint (`weights/final` unless you name
  another), converts it to a PEFT adapter with tinker-cookbook, publishes it
  as `models/<name>` to the `internal` and `external` tiers (or the tiers
  you pick with `--to`) and, with `--hf-repo`, to a Hugging Face repo
  (private unless `--hf-public`). It checks every destination's files
  against local sha256s, and only then deletes **all** of the run's
  checkpoints on Tinker (`--keep-on-tinker` skips that). If anything fails,
  nothing is deleted. `--private` (or a private-marker name) refuses shared
  tiers and the Hub. `--dry-run` shows the plan. `merlina tinker ls` lists
  what the account stores on Tinker, by run. It needs `pip install tinker
  tinker-cookbook`. Downloading a training checkpoint starts a Tinker
  session, so it fails (after a timeout) while the account is blocked for
  billing; listing and deleting still work then.
- **Billing-blocked or rate-limited accounts:** Tinker answers training calls
  with HTTP 402 (or 429) and its SDK may retry them forever. A live run waits
  `TINKER_SETUP_TIMEOUT_SECONDS` (300) for model listing and client
  creation, and `TINKER_STEP_TIMEOUT_SECONDS` (1800) for each training call
  (`forward_backward`, `optim_step`, reference scoring, saves), then stops
  waiting with a pointer to the billing page. When a training step times
  out, Merlina tries one `save_state` (120 s timeout): if Tinker answers,
  the job ends `stopped` with the state path in `metrics.tinker`, like a
  user stop; if not, it ends `failed`. A timed-out call can't be cancelled:
  it leaves one blocked daemon thread in the server until the SDK gives up
  or the server restarts. A 402 that does surface as an error is reported
  as "billing blocked".
- **Cost cap (required for live runs):** set `remote.max_cost_usd` on the
  job, or `TINKER_MAX_COST_USD` in `.env` as the default (the job value
  wins, in either direction). Live runs **fail closed**: with no cap at
  all, the job fails before anything is sent to Tinker. Before any API
  call, Merlina tokenizes the dataset with the HuggingFace tokenizer and
  refuses the run if the plan's upper-bound estimate (`est_cost_usd_upper`)
  exceeds the cap. It also refuses if no estimate is possible: an unpriced
  model, or (dry runs only; live runs need it) a tokenizer that won't load
  with `dataset.max_samples` unset. During training a running estimate (same prices and formula)
  stops the run before any step that would pass the cap; state is saved
  and the job ends `stopped` with the reason. The plan (`POST /remote/plan`,
  `metrics.tinker_plan`) shows `cost_cap_usd`, `cost_cap_source` and
  `cost_check`. Preflight reports the same. These are estimates from list
  prices (short-context tier). Tinker bills from its own meter, so treat
  the cap as a guard rail and also set a limit in Tinker's console.
- **Restarts:** a Tinker run is driven from inside the Merlina process. If
  the server restarts mid-run, the job is marked `failed` on startup.
  Whatever state was saved may still exist under its `tinker://` paths.
- DPO follows the tinker-cookbook recipe: the reference policy is a frozen
  snapshot of the initial weights, scored once per sequence; the loss runs
  through `forward_backward_custom` (allow up to ~1.5x the SFT train cost;
  the plan's `est_cost_usd` and `est_cost_usd_upper` both include this, the
  same formula the cap check and the running guard use).
- `target_modules` map coarsely onto Tinker's switches (attention / MLP /
  unembed); `lora_alpha`, `modules_to_save` other than `lm_head`, evals and
  `push_to_hub` are not applied (the plan lists every ignored setting).

## How it works (one paragraph)

The control plane builds the plan, creates the instance with the job
description in its environment, and polls a small authenticated HTTP
endpoint the worker exposes through the provider's port proxy — so your
machine never needs to be reachable from the internet. On the instance,
the worker runs the exact same training pipeline as local Merlina
(including multi-GPU model-parallel sharding via `device_map=auto` for
models that don't fit one GPU), pushes the adapter to the artifact repo,
and reports done; the control plane pulls the adapter into `./models/`,
runs or skips the merge per plan, and tears everything down.

## Next: serve and evaluate it

A finished remote job's adapter (or remote-merged weights) can be served
straight from its artifact store on a rented GPU, behind an
OpenAI-compatible endpoint, for evals. Pass
`{"model": {"job_id": "<job_id>"}}` to `POST /remote/inference`. See
[Remote Inference](remote-inference.md).
