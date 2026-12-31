"""Unit & integration tests for Witchgrid leased reservations (Phase 1)."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

from src.witchgrid_lease import (
    LEASE_FILENAME,
    REMOTE_WORKER_ENV,
    WitchgridClient,
    WitchgridConflictError,
    WitchgridError,
    WitchgridLease,
    acquire_local_training_lease,
    adopt_persisted_lease,
    load_persisted_lease_info,
    release_persisted_lease,
)
from src.worker_monitor import monitor_worker
from src.worker_reattach import reattach_orphaned_workers


class _FakeWitchgridCP:
    """In-process HTTP mock of Witchgrid's reservation endpoints."""

    def __init__(self, *, required_token: Optional[str] = None):
        self.required_token = required_token
        self.lock = threading.Lock()
        self.reservations: Dict[str, Dict[str, Any]] = {}
        self.requests: List[Dict[str, Any]] = []
        self.next_id = 1
        self.force_conflict: Optional[Dict[str, Any]] = None
        self.evicted_on_create: List[Dict[str, Any]] = []
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def _make_handler(self):
        cp = self

        class Handler(BaseHTTPRequestHandler):
            def _send(self, code: int, body: Any) -> None:
                raw = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _read_json(self) -> Any:
                length = int(self.headers.get("Content-Length", "0") or "0")
                if not length:
                    return {}
                return json.loads(self.rfile.read(length).decode())

            def _check_auth(self) -> bool:
                if not cp.required_token:
                    return True
                if self.headers.get("Authorization") != f"Bearer {cp.required_token}":
                    self._send(401, {"error": "unauthorized"})
                    return False
                return True

            def do_GET(self):
                if not self._check_auth():
                    return
                with cp.lock:
                    cp.requests.append({"method": "GET", "path": self.path})
                    if self.path.startswith("/api/reservations"):
                        self._send(200, list(cp.reservations.values()))
                        return
                self._send(404, {"error": "not found"})

            def do_POST(self):
                if not self._check_auth():
                    return
                body = self._read_json()
                with cp.lock:
                    cp.requests.append({"method": "POST", "path": self.path, "body": body})
                    if self.path.startswith("/api/nodes/") and self.path.endswith("/reservations"):
                        node_id = self.path.split("/")[3]
                        if cp.force_conflict is not None:
                            self._send(409, cp.force_conflict)
                            return
                        res_id = f"res-{cp.next_id}"
                        cp.next_id += 1
                        res = {
                            "id": res_id,
                            "node_id": node_id,
                            "owner": body.get("owner", "merlina"),
                            "reason": body.get("reason"),
                            "job_id": body.get("job_id"),
                            "gpus": body.get("gpus"),
                            "ttl_s": body.get("ttl_s", 300),
                            "renew_count": 0,
                        }
                        cp.reservations[res_id] = res
                        self._send(
                            201,
                            {
                                "reservation": res,
                                "renewed": False,
                                "evicted": list(cp.evicted_on_create),
                            },
                        )
                        return
                    if self.path.startswith("/api/reservations/") and self.path.endswith("/renew"):
                        res_id = self.path.split("/")[3]
                        res = cp.reservations.get(res_id)
                        if res is None:
                            self._send(404, {"error": "reservation not found"})
                            return
                        res["renew_count"] += 1
                        if "ttl_s" in body:
                            res["ttl_s"] = body["ttl_s"]
                        self._send(200, {"reservation": res})
                        return
                self._send(404, {"error": "not found"})

            def do_DELETE(self):
                if not self._check_auth():
                    return
                with cp.lock:
                    cp.requests.append({"method": "DELETE", "path": self.path})
                    if self.path.startswith("/api/reservations/"):
                        res_id = self.path.split("/")[3]
                        removed = cp.reservations.pop(res_id, None)
                        if removed is None:
                            self._send(404, {"error": "not found"})
                            return
                        self._send(200, {"released": True, "id": res_id})
                        return
                self._send(404, {"error": "not found"})

            def log_message(self, fmt, *args):
                pass

        return Handler


@pytest.fixture
def fake_cp():
    cp = _FakeWitchgridCP(required_token="secret-wg-token")
    try:
        yield cp
    finally:
        cp.close()


def _settings(url: Optional[str], **overrides) -> SimpleNamespace:
    base = {
        "witchgrid_url": url,
        "witchgrid_token": "secret-wg-token",
        "witchgrid_node_id": "spark",
        "witchgrid_evict_on_train": True,
        "witchgrid_lease_whole_node": True,
        "witchgrid_require_lease": False,
        "witchgrid_lease_ttl_seconds": 300,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def test_client_crud_auth_conflict_and_404(fake_cp):
    bad_client = WitchgridClient(fake_cp.url, token="wrong")
    with pytest.raises(WitchgridError) as exc_info:
        bad_client.list_reservations()
    assert exc_info.value.status_code == 401

    client = WitchgridClient(fake_cp.url, token="secret-wg-token")
    created = client.create_reservation("spark", owner="merlina", job_id="job-1", ttl_s=120)
    res_id = created["reservation"]["id"]
    assert res_id == "res-1"
    assert len(client.list_reservations()) == 1

    renewed = client.renew_reservation(res_id, ttl_s=240)
    assert renewed["reservation"]["renew_count"] == 1
    assert renewed["reservation"]["ttl_s"] == 240

    assert client.delete_reservation(res_id) is True
    assert client.delete_reservation(res_id) is False  # 404 allowed

    fake_cp.force_conflict = {"error": "already reserved", "conflicts": [{"id": "res-99"}]}
    with pytest.raises(WitchgridConflictError) as conflict_exc:
        client.create_reservation("spark", owner="merlina")
    assert conflict_exc.value.status_code == 409
    assert conflict_exc.value.conflicts == [{"id": "res-99"}]


def test_lease_heartbeat_persist_and_idempotent_release(fake_cp, tmp_path):
    client = WitchgridClient(fake_cp.url, token="secret-wg-token")
    created = client.create_reservation("spark", job_id="job-hb", ttl_s=60)
    res_id = created["reservation"]["id"]

    lease = WitchgridLease(
        client,
        res_id,
        "spark",
        ttl_s=60,
        job_id="job-hb",
        heartbeat_interval_s=0.05,
    )
    lease_file = lease.persist(tmp_path)
    assert lease_file == tmp_path / LEASE_FILENAME
    info = load_persisted_lease_info(tmp_path)
    assert info is not None and info["reservation_id"] == res_id

    lease.start_heartbeat()
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        with fake_cp.lock:
            if fake_cp.reservations[res_id]["renew_count"] >= 2:
                break
        time.sleep(0.02)
    assert fake_cp.reservations[res_id]["renew_count"] >= 2

    assert lease.release(run_dir=tmp_path) is True
    assert not lease_file.exists()
    assert res_id not in fake_cp.reservations
    # Idempotent second release returns False and makes no second DELETE call.
    assert lease.release(run_dir=tmp_path) is False


def test_acquire_local_training_lease_modes_and_skips(fake_cp, tmp_path, monkeypatch):
    monkeypatch.delenv(REMOTE_WORKER_ENV, raising=False)

    # Unconfigured URL -> no-op.
    assert acquire_local_training_lease(_settings(None), "job-none") is None

    # Inside remote worker -> no-op (prevents double-reservation).
    monkeypatch.setenv(REMOTE_WORKER_ENV, "1")
    assert acquire_local_training_lease(_settings(fake_cp.url), "job-remote") is None
    monkeypatch.delenv(REMOTE_WORKER_ENV, raising=False)

    # Whole-node lease (default for DGX Spark).
    lease = acquire_local_training_lease(
        _settings(fake_cp.url, witchgrid_lease_whole_node=True),
        "job-whole",
        run_dir=tmp_path / "r1",
        gpu_ids=[0, 1],
    )
    assert lease is not None
    try:
        assert lease.gpus is None
        assert fake_cp.reservations[lease.reservation_id]["gpus"] is None
        assert (tmp_path / "r1" / LEASE_FILENAME).is_file()
    finally:
        lease.release(run_dir=tmp_path / "r1")

    # GPU-scoped lease when whole_node=False.
    lease_gpu = acquire_local_training_lease(
        _settings(fake_cp.url, witchgrid_lease_whole_node=False),
        "job-gpu",
        gpu_ids=[1],
    )
    assert lease_gpu is not None
    try:
        assert lease_gpu.gpus == [1]
        assert fake_cp.reservations[lease_gpu.reservation_id]["gpus"] == [1]
    finally:
        lease_gpu.release()

    # Conflict fail-open vs fail-closed.
    fake_cp.force_conflict = {"error": "node busy", "conflicts": [{"id": "other"}]}
    assert acquire_local_training_lease(
        _settings(fake_cp.url, witchgrid_require_lease=False), "job-open"
    ) is None
    with pytest.raises(RuntimeError, match="Failed to acquire required Witchgrid training lease"):
        acquire_local_training_lease(
            _settings(fake_cp.url, witchgrid_require_lease=True), "job-closed"
        )


def test_monitor_worker_reattach_adopts_and_releases_lease(fake_cp, tmp_path, monkeypatch):
    client = WitchgridClient(fake_cp.url, token="secret-wg-token")
    res_id = client.create_reservation("spark", job_id="job-reattach", ttl_s=120)["reservation"]["id"]
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    WitchgridLease(client, res_id, "spark", ttl_s=120, job_id="job-reattach").persist(run_dir)

    progress_file = run_dir / "progress.jsonl"
    progress_file.write_text("", encoding="utf-8")

    # Point config.settings at our fake control plane.
    import config
    monkeypatch.setattr(config.settings, "witchgrid_url", fake_cp.url)
    monkeypatch.setattr(config.settings, "witchgrid_token", "secret-wg-token")

    class DummyJobManager:
        def get_job(self, job_id):
            return SimpleNamespace(status="running", stop_requested=False)

        def update_job(self, job_id, **kwargs):
            pass

    polls = {"n": 0}

    def fake_alive():
        polls["n"] += 1
        return polls["n"] < 2

    monitor_worker(
        job_id="job-reattach",
        pid=999999,
        progress_file=str(progress_file),
        job_manager=DummyJobManager(),
        event_loop=None,
        reattached=True,
        poll_interval=0.01,
        is_alive=fake_alive,
        returncode=lambda: 0,
    )

    # Lease was renewed on adopt and then released when worker exited.
    assert res_id not in fake_cp.reservations
    assert not (run_dir / LEASE_FILENAME).exists()
    renew_calls = [r for r in fake_cp.requests if r["path"].endswith("/renew")]
    delete_calls = [r for r in fake_cp.requests if r["method"] == "DELETE"]
    assert len(renew_calls) >= 1
    assert len(delete_calls) == 1


def test_reattach_orphaned_dead_worker_releases_persisted_lease(fake_cp, tmp_path, monkeypatch):
    client = WitchgridClient(fake_cp.url, token="secret-wg-token")
    res_id = client.create_reservation("spark", job_id="job-dead", ttl_s=120)["reservation"]["id"]
    run_dir = tmp_path / "dead_run"
    run_dir.mkdir()
    WitchgridLease(client, res_id, "spark", ttl_s=120, job_id="job-dead").persist(run_dir)

    progress_file = run_dir / "progress.jsonl"
    progress_file.write_text("", encoding="utf-8")

    import config
    monkeypatch.setattr(config.settings, "witchgrid_url", fake_cp.url)
    monkeypatch.setattr(config.settings, "witchgrid_token", "secret-wg-token")
    monkeypatch.setattr("src.worker_reattach.pid_alive", lambda pid: False)

    updated: List[Dict[str, Any]] = []

    class DummyJobManager:
        def list_jobs(self, limit=500):
            return [
                SimpleNamespace(
                    job_id="job-dead",
                    status="training",
                    worker_pid=424242,
                    progress_file=str(progress_file),
                )
            ]

        def update_job(self, job_id, **kwargs):
            updated.append({"job_id": job_id, **kwargs})

    summary = reattach_orphaned_workers(DummyJobManager())
    assert summary["failed"] == ["job-dead"]
    assert res_id not in fake_cp.reservations
    assert not (run_dir / LEASE_FILENAME).exists()
    assert updated and updated[0]["status"] == "failed"


def test_adopt_and_release_persisted_lease_missing_or_404(fake_cp, tmp_path):
    settings = _settings(fake_cp.url)
    assert adopt_persisted_lease(settings, tmp_path) is None
    assert release_persisted_lease(settings, tmp_path) is False

    # Persisted lease referencing an already-expired reservation returns None cleanly.
    (tmp_path / LEASE_FILENAME).write_text(
        json.dumps({"reservation_id": "res-expired", "node_id": "spark", "ttl_s": 60}),
        encoding="utf-8",
    )
    assert adopt_persisted_lease(settings, tmp_path) is None
