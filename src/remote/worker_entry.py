"""
Remote worker entry point — runs ON the provisioned instance.

Launched as the instance's start command (``python -m
src.remote.worker_entry``). Decodes its job from the environment, exposes
a tiny token-authenticated HTTP status API for the control plane to poll,
executes exactly one pipeline stage, pushes the stage's output artifacts
to the artifact store, and then idles until the control plane terminates
the instance.

Stages:
  train — runs the standard Merlina training pipeline (run_training_sync
          or DDP via run_training_distributed) against a local SQLite
          job DB, then pushes ``models/<output_name>`` as the "adapter"
          artifact.
  merge — pulls the "adapter" artifact, merges it into the base model on
          CPU (``merge_lora_to_directory``), and pushes/publishes the
          result. Needs RAM and disk, not GPU — this is the stage you run
          on a different, cheaper machine.
  serve — launches vLLM behind an API-key proxy and holds in the
          ``serving`` state until stopped (``src/remote/serve_worker.py``).
          Runs in the slim vLLM-based serve image, so everything it touches
          must stay stdlib + artifact-store code.

The module top level imports no ML libraries, so the status server and
payload handling are unit-testable anywhere; heavy imports happen inside
the stage functions on the instance.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import re
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

from src.job_manager import JobManager
from src.remote.artifacts import store_from_description
from src.remote.worker_client import (
    BOOTSTRAP_TOKEN_HEADER,
    STATE_DONE,
    STATE_FAILED,
    STATE_PUSHING,
    STATE_RUNNING,
    STATE_STANDBY,
    STATE_STARTING,
    TOKEN_HEADER,
    WORKER_PORT,
)

logger = logging.getLogger(__name__)

JOB_ENV_VAR = "MERLINA_REMOTE_JOB_B64"
TOKEN_ENV_VAR = "MERLINA_WORKER_TOKEN"
MODE_ENV_VAR = "MERLINA_WORKER_MODE"
BOOTSTRAP_TOKEN_ENV_VAR = "MERLINA_WORKER_BOOTSTRAP_TOKEN"
DEFAULT_DB_PATH = "./data/worker_jobs.db"
# Env vars the orchestrator may forward via POST /start in standby mode
# (excluding CUDA_VISIBLE_DEVICES / PORT which the local service manager owns).
_STANDBY_SKIP_ENV = frozenset({
    "CUDA_VISIBLE_DEVICES",
    "PORT",
    JOB_ENV_VAR,
    TOKEN_ENV_VAR,
    MODE_ENV_VAR,
    BOOTSTRAP_TOKEN_ENV_VAR,
})

# Once training is done, this instance holds the only copy of the weights, so
# a failed push is retried: a few quick attempts for blips, then every
# HOLD_RETRY_S for up to ``upload_hold_hours`` so an outage or a full quota can
# be fixed. The control plane still enforces max_runtime_hours throughout.
QUICK_RETRY_DELAYS_S = (15.0, 60.0, 180.0)
HOLD_RETRY_S = 300.0
STOP_CHECK_S = 5.0


class WorkerState:
    """Thread-safe worker state shared with the status server."""

    def __init__(self, job_id: str, stage: str):
        self.job_id = job_id
        self.stage = stage
        self._lock = threading.Lock()
        self._state = STATE_STARTING
        self._error: Optional[str] = None
        self._push_error: Optional[str] = None
        self._artifacts: List[str] = []
        self._serve: Dict[str, Any] = {}
        self._serve_probe = None

    def set_state(self, state: str) -> None:
        with self._lock:
            self._state = state

    def fail(self, error: str) -> None:
        with self._lock:
            self._state = STATE_FAILED
            self._error = error

    def set_push_error(self, error: Optional[str]) -> None:
        """Report that the instance is being held for a failing push."""
        with self._lock:
            self._push_error = error

    def add_artifact(self, name: str) -> None:
        with self._lock:
            self._artifacts.append(name)

    def set_serve(self, **fields: Any) -> None:
        """Merge serve-stage details into the ``serve`` block of /status."""
        with self._lock:
            self._serve.update(fields)

    def set_serve_probe(self, probe) -> None:
        """A callable returning live serve stats, merged in at snapshot time."""
        with self._lock:
            self._serve_probe = probe

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            snap = {
                "state": self._state,
                "error": self._error,
                "push_error": self._push_error,
                "artifacts": list(self._artifacts),
            }
            serve, probe = dict(self._serve), self._serve_probe
        if probe is not None:
            try:
                serve.update(probe())
            except Exception:
                logger.debug("serve probe failed", exc_info=True)
        if serve:
            snap["serve"] = serve
        return snap


def build_status_payload(state: WorkerState, job_manager: Optional[JobManager],
                         since_step: int = 0) -> Dict[str, Any]:
    """Compose the /status response the orchestrator's client expects."""
    payload = state.snapshot()
    payload["job"] = {}
    payload["new_metrics"] = []
    if job_manager is not None:
        job = job_manager.get_job(state.job_id)
        if job is not None:
            payload["job"] = {
                "status": job.status,
                "progress": job.progress,
                "current_step": job.current_step,
                "total_steps": job.total_steps,
                "loss": job.loss,
                "eval_loss": job.eval_loss,
                "learning_rate": job.learning_rate,
                "error": job.error,
                "checkpoint_publication": (job.metrics or {}).get("checkpoint_publication"),
            }
        payload["new_metrics"] = [
            m for m in job_manager.get_metrics(state.job_id)
            if (m.get("step") or 0) > since_step
        ]
    return payload


def make_handler(state: WorkerState, job_manager: Optional[JobManager], token: str):
    """Build the request handler class bound to this worker's state."""

    class StatusHandler(BaseHTTPRequestHandler):
        # Provider HTTP proxies make these URLs reachable by anyone who can
        # guess an instance id, so every endpoint requires the run token.

        def _authorized(self) -> bool:
            return bool(token) and self.headers.get(TOKEN_HEADER) == token

        def _respond(self, code: int, body: Dict[str, Any]) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if not self._authorized():
                self._respond(401, {"error": "unauthorized"})
                return
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                self._respond(200, {"ok": True, "job_id": state.job_id,
                                    "stage": state.stage,
                                    "state": state.snapshot()["state"]})
            elif parsed.path == "/status":
                qs = parse_qs(parsed.query)
                try:
                    since_step = int(qs.get("since_step", ["0"])[0])
                except ValueError:
                    since_step = 0
                self._respond(200, build_status_payload(state, job_manager, since_step))
            else:
                self._respond(404, {"error": "not found"})

        def do_POST(self):
            if not self._authorized():
                self._respond(401, {"error": "unauthorized"})
                return
            if urlparse(self.path).path == "/stop":
                if job_manager is not None:
                    job_manager.request_stop(state.job_id)
                logger.info("Stop requested by control plane")
                self._respond(200, {"ok": True})
            else:
                self._respond(404, {"error": "not found"})

        def log_message(self, fmt, *args):  # quiet the default stderr spam
            logger.debug("status server: " + fmt, *args)

    return StatusHandler


def start_status_server(state: WorkerState, job_manager: Optional[JobManager],
                        token: str, port: int = WORKER_PORT) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("0.0.0.0", port), make_handler(state, job_manager, token))
    thread = threading.Thread(target=server.serve_forever, daemon=True,
                              name="merlina-worker-status")
    thread.start()
    logger.info("Worker status server listening on :%d", port)
    return server


def decode_job_payload(env: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    env = env if env is not None else os.environ
    raw = env.get(JOB_ENV_VAR)
    if not raw:
        raise RuntimeError(f"{JOB_ENV_VAR} is not set — this process must be "
                           "launched by the Merlina remote orchestrator.")
    return json.loads(base64.b64decode(raw))


# ---------------------------------------------------------------------------
# Stage implementations (heavy imports stay inside)
# ---------------------------------------------------------------------------

def _load_training_config(config_dict: Dict[str, Any]):
    """Validate the config dict against the canonical Pydantic model.

    Same pattern as src/train_worker.py: importing merlina triggers app
    module init, which is harmless in a worker process and keeps
    TrainingConfig as the single source of truth.
    """
    from pydantic import TypeAdapter
    from merlina import TrainingConfig
    return TypeAdapter(TrainingConfig).validate_python(config_dict)


def _resolve_store(payload: Dict[str, Any]):
    store = store_from_description(
        payload["artifact_store"],
        token=payload["config"].get("hf_token") or os.environ.get("HF_TOKEN"),
    )
    if store.kind == "s3":
        from src.remote.s3_artifacts import artifact_metadata
        store.metadata = artifact_metadata(payload["config"])
    return store


def _push_with_retry(push: Callable[[], Any], what: str, payload: Dict[str, Any],
                     job_manager: JobManager, state: WorkerState) -> Any:
    """Run ``push`` until it succeeds, holding the instance while it fails.

    Raises once the hold window closes, or when the user stops the job during
    the hold (stopping a failing upload means giving up on it). A stop from
    before the hold only asked training to end early, so the quick retries
    still run.
    """
    hold_s = float(payload.get("upload_hold_hours") or 0) * 3600
    hold_until: Optional[float] = None
    attempt = 0
    while True:
        attempt += 1
        try:
            result = push()
        except Exception as e:
            error = str(e) or repr(e)
            if attempt <= len(QUICK_RETRY_DELAYS_S):
                delay = QUICK_RETRY_DELAYS_S[attempt - 1]
                logger.warning("Pushing %s failed (attempt %d): %s; retrying in %.0fs",
                               what, attempt, error, delay)
                time.sleep(delay)
                continue
            now = time.monotonic()
            if hold_until is None:
                hold_until = now + hold_s
            if now >= hold_until:
                raise RuntimeError(
                    f"Training finished, but pushing {what} failed {attempt} times: {error}") from e
            delay = min(HOLD_RETRY_S, hold_until - now)
            logger.error("Pushing %s failed (attempt %d): %s; holding the instance, retrying in %.0fs",
                         what, attempt, error, delay)
            state.set_push_error(
                f"{error} (attempt {attempt}; still retrying, instance kept for up to "
                f"{(hold_until - now) / 3600:.1f} more hours)")
            if _stopped_while_waiting(delay, payload["job_id"], job_manager):
                raise RuntimeError(
                    f"Training finished, but the job was stopped while pushing {what} "
                    f"was failing: {error}") from e
        else:
            state.set_push_error(None)
            return result


def _stopped_while_waiting(seconds: float, job_id: str, job_manager: JobManager) -> bool:
    end = time.monotonic() + seconds
    while True:
        job = job_manager.get_job(job_id)
        if job is not None and job.stop_requested:
            return True
        remaining = end - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(STOP_CHECK_S, remaining))


def run_train_stage(payload: Dict[str, Any], job_manager: JobManager,
                    state: WorkerState) -> None:
    # Persist only portable references; worker paths exist for the training
    # lifetime and never enter the reproducibility record.
    import tempfile
    from .inputs import restore_remote_inputs
    store = _resolve_store(payload)
    with tempfile.TemporaryDirectory(prefix="merlina-worker-input-") as temporary:
        runtime_config = restore_remote_inputs(payload["config"], store, Path(temporary))
        _run_train_with_inputs(payload, runtime_config, job_manager, state)


def _cleanup_hf_model_cache_after_full_ft(hf_home: Optional[Path] = None) -> int:
    """Reclaim cached base-model weights on ephemeral remote workers after full-FT save.

    Full fine-tuning saves a standalone checkpoint into ``./models/<output_name>``
    and copies any auxiliary tokenizer/processor files during the save phase.
    Removing the cached base-model downloads under ``$HF_HOME/hub/models--*``
    before pushing to HuggingFace Hub frees ~1x full model size of scratch disk
    for ``hf_xet`` upload staging. Best-effort: failures are logged and ignored.
    """
    import shutil

    if hf_home is None:
        env_home = os.environ.get("HF_HOME")
        if not env_home:
            return 0
        root = Path(env_home)
    else:
        root = hf_home
    hub_dir = root / "hub"
    if not hub_dir.is_dir():
        return 0

    reclaimed = 0
    for entry in sorted(hub_dir.glob("models--*")):
        if not entry.is_dir():
            continue
        try:
            size = sum(f.stat().st_size for f in entry.rglob("*") if f.is_file())
            shutil.rmtree(entry, ignore_errors=False)
            reclaimed += size
            logger.info("Reclaimed %.2f GiB from ephemeral HF model cache %s",
                        size / (1024 ** 3), entry.name)
        except Exception as exc:
            logger.warning("Could not clean up HF cache %s: %s", entry, exc)
    return reclaimed


def _push_dir_to_hub(local_dir: Path, config_dict: Dict[str, Any]) -> str:
    """Create the target Hub repo (honoring ``hf_namespace``) and upload ``local_dir``.

    Returns the authoritative fully-qualified ``owner/repo`` id.
    """
    from huggingface_hub import HfApi
    from src.hf_namespaces import resolve_hub_repo_id

    token = config_dict.get("hf_token") or os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    requested_repo_id = resolve_hub_repo_id(
        config_dict["output_name"],
        config_dict.get("hf_namespace"),
    )
    repo_url = api.create_repo(
        requested_repo_id,
        private=config_dict.get("hf_hub_private", True),
        exist_ok=True,
    )
    returned_id = getattr(repo_url, "repo_id", None)
    full_repo_id = returned_id if isinstance(returned_id, str) and returned_id else requested_repo_id
    api.upload_folder(
        folder_path=str(local_dir),
        repo_id=full_repo_id,
        commit_message="Upload from Merlina remote run",
    )
    return full_repo_id


def _run_train_with_inputs(payload, runtime_config, job_manager, state):
    job_id = payload["job_id"]
    config = _load_training_config(runtime_config)
    job_manager.create_job(job_id, payload["config"])
    state.set_state(STATE_RUNNING)

    from src.training_runner import (
        _get_distributed_gpu_count,
        run_training_distributed,
        run_training_sync,
    )

    num_gpus = _get_distributed_gpu_count(config)
    if config.multi_gpu_strategy in ("ddp", "fsdp") and num_gpus > 1:
        run_training_distributed(job_id, config, job_manager, {}, None)
    else:
        run_training_sync(job_id, config, job_manager, {}, None)

    job = job_manager.get_job(job_id)
    if job is None or job.status == "failed":
        raise RuntimeError(job.error if job else "training produced no job record")

    output_dir = Path("./models") / config.output_name
    if not output_dir.is_dir():
        raise RuntimeError(f"Training finished but no output at {output_dir}")

    if not getattr(config, "use_lora", True):
        _cleanup_hf_model_cache_after_full_ft()

    state.set_state(STATE_PUSHING)

    def retry(push, what):
        return _push_with_retry(push, what, payload, job_manager, state)

    artifacts_out = payload.get("artifacts_out")
    if artifacts_out is None:
        artifacts_out = ["adapter"]
    if artifacts_out:
        store = _resolve_store(payload)
        for artifact in artifacts_out:
            retry(lambda a=artifact: store.push_dir(output_dir, a), f"artifact {artifact!r}")
            state.add_artifact(artifact)
    if payload.get("direct_push_to_hub"):
        full_repo_id = retry(
            lambda: _push_dir_to_hub(output_dir, payload["config"]), "the model to the Hub")
        state.add_artifact(f"hub:{full_repo_id}")
    if payload.get("publish_store"):
        from src.store_publish import publish_to_store
        config_dict = payload["config"]
        name = config_dict.get("store_model_name") or str(config_dict["output_name"]).rsplit("/", 1)[-1]
        result = retry(
            lambda: publish_to_store(output_dir, name,
                                     store=store_from_description(payload["publish_store"])),
            "the model to the model store")
        state.add_artifact(result["ref"])


def run_merge_stage(payload: Dict[str, Any], job_manager: JobManager,
                    state: WorkerState) -> None:
    job_id = payload["job_id"]
    config_dict = payload["config"]
    job_manager.create_job(job_id, config_dict)
    state.set_state(STATE_RUNNING)

    store = _resolve_store(payload)
    work_dir = Path("./merge_work")
    adapter_dir = work_dir / "adapter"
    merged_dir = work_dir / "merged"

    artifacts_in = payload.get("artifacts_in") or ["adapter"]
    store.pull_dir(artifacts_in[0], adapter_dir)

    from src.gguf_exporter import merge_lora_to_directory  # heavy: lazy
    merge_lora_to_directory(
        config_dict["base_model"],
        adapter_dir,
        merged_dir,
        model_type=config_dict.get("model_type", "auto"),
    )

    state.set_state(STATE_PUSHING)

    def retry(push, what):
        return _push_with_retry(push, what, payload, job_manager, state)

    if config_dict.get("push_to_hub"):
        # Publish straight to the user's target repo — re-shipping a merged
        # model through the artifact store would double the upload.
        full_repo_id = retry(
            lambda: _push_dir_to_hub(merged_dir, config_dict), "the merged model to the Hub")
        state.add_artifact(f"hub:{full_repo_id}")
    else:
        for artifact in payload.get("artifacts_out") or ["merged"]:
            retry(lambda a=artifact: store.push_dir(merged_dir, a), f"artifact {artifact!r}")
            state.add_artifact(artifact)
    if payload.get("publish_store"):
        from src.store_publish import publish_to_store
        name = config_dict.get("store_model_name") or str(config_dict["output_name"]).rsplit("/", 1)[-1]
        result = retry(
            lambda: publish_to_store(merged_dir, name,
                                     store=store_from_description(payload["publish_store"])),
            "the merged model to the model store")
        state.add_artifact(result["ref"])

    job_manager.update_job(job_id, status="completed", progress=1.0,
                           output_dir=str(merged_dir))


def run_serve_stage(payload: Dict[str, Any], job_manager: JobManager,
                    state: WorkerState) -> None:
    from src.remote.serve_worker import run_serve_stage as _run
    _run(payload, job_manager, state)


STAGE_RUNNERS = {
    "train": run_train_stage,
    "merge": run_merge_stage,
    "serve": run_serve_stage,
}


def _execute_stage(
    payload: Dict[str, Any],
    job_manager: JobManager,
    state: WorkerState,
    *,
    stage_runners: Optional[Dict[str, Callable]] = None,
) -> None:
    """Execute one remote worker stage, recording terminal state or error."""
    runners = stage_runners or STAGE_RUNNERS
    job_id = payload["job_id"]
    stage = payload["stage"]
    runner = runners.get(stage)
    if runner is None:
        state.fail(f"Unknown stage {stage!r}")
        return
    logger.info("Remote worker starting stage %r for job %s", stage, job_id)
    try:
        if payload.get("model_store"):
            # store: base models resolve against the store the control plane named.
            from src.model_refs import register_store
            register_store(store_from_description(payload["model_store"]))
        runner(payload, job_manager, state)
        state.set_state(STATE_DONE)
        logger.info("Stage %r complete", stage)
    except Exception as e:
        logger.error("Stage %r failed: %s", stage, e, exc_info=True)
        state.fail(str(e))


def _safe_job_db_path(job_id: str, db_dir: Optional[Path] = None) -> str:
    safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(job_id))[:80] or "job"
    base = db_dir or Path("./data/worker_runs")
    base.mkdir(parents=True, exist_ok=True)
    return str(base / f"remote_{safe_id}.db")


class StandbyController:
    """Single-use standby controller for Witchgrid ``local_services`` workers.

    Starts idle in ``STATE_STANDBY`` with an unauthenticated ``GET /health``
    probe (required by Witchgrid's service readiness checker), accepts a
    single ``POST /start`` carrying ``{"payload": ..., "token": ..., "env": ...}``
    (optionally gated by ``X-Merlina-Bootstrap-Token``), and then exposes
    ``GET /status`` and ``POST /stop`` behind ``X-Merlina-Worker-Token``.
    """

    def __init__(
        self,
        *,
        bootstrap_token: Optional[str] = None,
        db_dir: Optional[Path] = None,
        stage_runners: Optional[Dict[str, Callable]] = None,
    ):
        self._lock = threading.Lock()
        self.bootstrap_token = bootstrap_token or ""
        self.db_dir = db_dir
        self.stage_runners = stage_runners or STAGE_RUNNERS
        self.state = WorkerState("", "")
        self.state.set_state(STATE_STANDBY)
        self.token: Optional[str] = None
        self.job_manager: Optional[JobManager] = None
        self.claimed: bool = False
        self.worker_thread: Optional[threading.Thread] = None

    def is_authorized(self, header_token: Optional[str]) -> bool:
        with self._lock:
            return bool(self.claimed and self.token and header_token == self.token)

    def check_bootstrap_auth(self, header_token: Optional[str]) -> bool:
        if not self.bootstrap_token:
            return True
        return header_token == self.bootstrap_token

    def claim_and_start(
        self,
        payload: Dict[str, Any],
        token: str,
        env_overrides: Optional[Dict[str, Any]] = None,
    ) -> tuple[int, Dict[str, Any]]:
        if not isinstance(payload, dict):
            return 400, {"error": "payload must be a JSON object"}
        job_id = payload.get("job_id")
        stage = payload.get("stage")
        if not isinstance(job_id, str) or not job_id.strip():
            return 400, {"error": "payload.job_id is required"}
        if not isinstance(stage, str) or stage not in self.stage_runners:
            return 400, {"error": f"unknown stage {stage!r}"}
        if not isinstance(token, str) or not token.strip():
            return 400, {"error": "token is required"}

        with self._lock:
            if self.claimed:
                return 409, {"error": "worker already claimed"}
            self.claimed = True
            self.token = token
            self.state.job_id = job_id
            self.state.stage = stage
            self.state.set_state(STATE_STARTING)
            if isinstance(env_overrides, dict):
                for key, val in env_overrides.items():
                    if not isinstance(key, str) or key in _STANDBY_SKIP_ENV or val is None:
                        continue
                    os.environ[key] = str(val)
            db_path = os.environ.get("MERLINA_WORKER_DB") or _safe_job_db_path(job_id, self.db_dir)
            self.job_manager = JobManager(db_path=db_path)
            jm = self.job_manager
            thread = threading.Thread(
                target=_execute_stage,
                args=(payload, jm, self.state),
                kwargs={"stage_runners": self.stage_runners},
                name=f"merlina-standby-{job_id}",
                daemon=True,
            )
            self.worker_thread = thread
            thread.start()

        return 200, {"ok": True, "job_id": job_id, "stage": stage}

    def request_stop(self) -> None:
        with self._lock:
            jm = self.job_manager
            job_id = self.state.job_id
        if jm is not None and job_id:
            jm.request_stop(job_id)


def make_standby_handler(controller: StandbyController):
    """Build the HTTP request handler for ``--standby`` mode."""

    class StandbyHandler(BaseHTTPRequestHandler):
        def _respond(self, code: int, body: Dict[str, Any]) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> Optional[Dict[str, Any]]:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return None
            if length < 0 or length > 16 * 1024 * 1024:
                return None
            raw = self.rfile.read(length) if length else b"{}"
            try:
                parsed = json.loads(raw.decode("utf-8"))
                return parsed if isinstance(parsed, dict) else None
            except Exception:
                return None

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                snap = controller.state.snapshot()
                self._respond(200, {
                    "ok": True,
                    "status": "ok",
                    "mode": "standby",
                    "claimed": controller.claimed,
                    "job_id": controller.state.job_id or None,
                    "stage": controller.state.stage or None,
                    "state": snap["state"],
                })
                return
            if parsed.path == "/status":
                if not controller.is_authorized(self.headers.get(TOKEN_HEADER)):
                    self._respond(401, {"error": "unauthorized"})
                    return
                qs = parse_qs(parsed.query)
                try:
                    since_step = int(qs.get("since_step", ["0"])[0])
                except ValueError:
                    since_step = 0
                self._respond(200, build_status_payload(
                    controller.state, controller.job_manager, since_step
                ))
                return
            self._respond(404, {"error": "not found"})

        def do_POST(self):
            parsed = urlparse(self.path)
            if parsed.path == "/start":
                if not controller.check_bootstrap_auth(self.headers.get(BOOTSTRAP_TOKEN_HEADER)):
                    self._respond(401, {"error": "unauthorized"})
                    return
                body = self._read_json_body()
                if body is None:
                    self._respond(400, {"error": "invalid JSON body"})
                    return
                code, reply = controller.claim_and_start(
                    body.get("payload"),
                    body.get("token"),
                    body.get("env"),
                )
                self._respond(code, reply)
                return
            if parsed.path == "/stop":
                if not controller.is_authorized(self.headers.get(TOKEN_HEADER)):
                    self._respond(401, {"error": "unauthorized"})
                    return
                controller.request_stop()
                logger.info("Stop requested by control plane")
                self._respond(200, {"ok": True})
                return
            self._respond(404, {"error": "not found"})

        def log_message(self, fmt, *args):
            logger.debug("standby status server: " + fmt, *args)

    return StandbyHandler


def start_standby_server(
    controller: StandbyController,
    port: int = WORKER_PORT,
    host: str = "0.0.0.0",
) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_standby_handler(controller))
    thread = threading.Thread(
        target=server.serve_forever,
        daemon=True,
        name="merlina-standby-worker",
    )
    thread.start()
    logger.info("Standby worker server listening on %s:%d", host, port)
    return server


def main(argv: Optional[List[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    parser = argparse.ArgumentParser(description="Merlina remote training worker")
    parser.add_argument(
        "--standby",
        action="store_true",
        help="Start in standby mode (Witchgrid local_service): serve /health and wait for POST /start",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="HTTP status/control port (defaults to $PORT or 8000)",
    )
    args = parser.parse_args(argv)

    # Mark this process as a remote worker so local-training Witchgrid lease
    # hooks do not attempt to acquire a duplicate reservation.
    os.environ["MERLINA_REMOTE_WORKER"] = "1"

    standby = args.standby or os.environ.get(MODE_ENV_VAR, "").strip().lower() == "standby"
    port = args.port if args.port is not None else int(os.environ.get("PORT", str(WORKER_PORT)))

    if standby:
        controller = StandbyController(
            bootstrap_token=os.environ.get(BOOTSTRAP_TOKEN_ENV_VAR),
        )
        server = start_standby_server(controller, port=port)
        stop_event = threading.Event()

        def _handle_sig(signum, _frame):
            logger.info("Standby worker received signal %s; shutting down", signum)
            controller.request_stop()
            stop_event.set()

        signal.signal(signal.SIGTERM, _handle_sig)
        signal.signal(signal.SIGINT, _handle_sig)
        try:
            while not stop_event.wait(30):
                pass
        finally:
            server.shutdown()
            server.server_close()
        return

    payload = decode_job_payload()
    token = os.environ.get(TOKEN_ENV_VAR, "")
    if not token:
        raise RuntimeError(f"{TOKEN_ENV_VAR} is not set — refusing to serve "
                           "an unauthenticated status endpoint.")

    job_id = payload["job_id"]
    stage = payload["stage"]
    if stage not in STAGE_RUNNERS:
        raise RuntimeError(f"Unknown stage {stage!r}")

    db_path = os.environ.get("MERLINA_WORKER_DB", DEFAULT_DB_PATH)
    job_manager = JobManager(db_path=db_path)
    state = WorkerState(job_id, stage)
    start_status_server(state, job_manager, token, port=port)

    _execute_stage(payload, job_manager, state)

    # Stay alive so the control plane can read the terminal state and any
    # error; it terminates the instance when it's done with us.
    while True:
        time.sleep(30)


if __name__ == "__main__":
    main()
