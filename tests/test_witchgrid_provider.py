"""Unit & integration tests for Witchgrid cluster training provider (Phase 2)."""

from __future__ import annotations

import base64
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest
import requests

from src.remote.cleanup import _configured_providers, reconcile_once
from src.remote.lifecycle import RemoteLifecycle
from src.remote.plan import RemotePlanError, build_remote_plan
from src.remote.providers import get_provider, provider_api_key
from src.remote.providers.base import ProviderError, ProvisionRejected
from src.remote.providers.witchgrid import (
    JOB_ENV_VAR,
    TOKEN_ENV_VAR,
    WitchgridProvider,
    format_instance_id,
    parse_instance_id,
)
from src.remote.sizing import ModelSpecs, pick_instance
from src.remote.spec import GpuOffer, InstanceSpec, RemoteInstance
from src.remote.worker_client import (
    BOOTSTRAP_TOKEN_HEADER,
    STATE_DONE,
    STATE_STANDBY,
    TOKEN_HEADER,
    HttpWorkerClient,
)
from src.remote.worker_entry import (
    StandbyController,
    start_standby_server,
)


# ---------------------------------------------------------------------------
# 1. Standby worker HTTP lifecycle (real local ThreadingHTTPServer)
# ---------------------------------------------------------------------------


def test_standby_worker_http_lifecycle_and_auth(tmp_path, monkeypatch):
    seen: Dict[str, Any] = {}
    env_snapshot: Dict[str, Optional[str]] = {}
    orig_cuda = os.environ.get("CUDA_VISIBLE_DEVICES")
    orig_port = os.environ.get("PORT")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("PORT", "18400")
    monkeypatch.delenv("MERLINA_TEST_SAFE_ENV", raising=False)

    def fake_stage(payload, job_manager, state):
        seen["payload"] = payload
        env_snapshot["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES")
        env_snapshot["PORT"] = os.environ.get("PORT")
        env_snapshot["MERLINA_TEST_SAFE_ENV"] = os.environ.get("MERLINA_TEST_SAFE_ENV")
        state.set_state(STATE_DONE)

    controller = StandbyController(
        bootstrap_token="boot-secret",
        db_dir=tmp_path / "worker_dbs",
        stage_runners={"train": fake_stage},
    )
    server = start_standby_server(controller, port=0, host="127.0.0.1")
    base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        # Unauthenticated /health works while in standby.
        health = requests.get(f"{base_url}/health", timeout=5)
        assert health.status_code == 200
        assert health.json()["state"] == STATE_STANDBY

        # /status before claim rejects unauthenticated calls.
        assert requests.get(f"{base_url}/status", timeout=5).status_code == 401

        payload = {"job_id": "job-wg-1", "stage": "train", "config": {}}
        start_body = {
            "payload": payload,
            "token": "worker-bearer-123",
            "env": {
                "MERLINA_TEST_SAFE_ENV": "propagated",
                "CUDA_VISIBLE_DEVICES": "9,9",  # must NOT overwrite agent-set GPU
                "PORT": "9999",                 # must NOT overwrite agent-set PORT
            },
        }

        # Wrong / missing bootstrap token -> 401.
        assert requests.post(f"{base_url}/start", json=start_body, timeout=5).status_code == 401
        assert requests.post(
            f"{base_url}/start",
            json=start_body,
            headers={BOOTSTRAP_TOKEN_HEADER: "nope"},
            timeout=5,
        ).status_code == 401

        # Valid bootstrap -> 200.
        r = requests.post(
            f"{base_url}/start",
            json=start_body,
            headers={BOOTSTRAP_TOKEN_HEADER: "boot-secret"},
            timeout=5,
        )
        assert r.status_code == 200
        assert r.json()["ok"] is True

        # Single-use claim: second /start returns 409.
        r2 = requests.post(
            f"{base_url}/start",
            json=start_body,
            headers={BOOTSTRAP_TOKEN_HEADER: "boot-secret"},
            timeout=5,
        )
        assert r2.status_code == 409

        # Poll via real HttpWorkerClient until STATE_DONE.
        client = HttpWorkerClient(base_url, "worker-bearer-123", timeout=5.0)
        deadline = time.monotonic() + 3.0
        status = None
        while time.monotonic() < deadline:
            status = client.status()
            if status.state == STATE_DONE:
                break
            time.sleep(0.02)
        assert status is not None and status.state == STATE_DONE
        assert seen["payload"] == payload
        assert env_snapshot["MERLINA_TEST_SAFE_ENV"] == "propagated"
        assert env_snapshot["CUDA_VISIBLE_DEVICES"] == "0"
        assert env_snapshot["PORT"] == "18400"

        # /stop requires worker token.
        assert requests.post(f"{base_url}/stop", timeout=5).status_code == 401
        assert requests.post(
            f"{base_url}/stop",
            headers={TOKEN_HEADER: "worker-bearer-123"},
            timeout=5,
        ).status_code == 200
    finally:
        server.shutdown()
        server.server_close()
        monkeypatch.delenv("MERLINA_TEST_SAFE_ENV", raising=False)
        if orig_cuda is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        if orig_port is None:
            os.environ.pop("PORT", None)


# ---------------------------------------------------------------------------
# 2. $0.00/hr sizing & tightest-fit VRAM tie-breaking
# ---------------------------------------------------------------------------


def test_zero_price_offers_and_tightest_fit_vram_tiebreak():
    offers = [
        GpuOffer(
            gpu_type_id="wg:spark:NVIDIA GB10",
            display_name="spark · NVIDIA GB10",
            vram_gb=128.0,
            price_per_hr_secure=0.0,
            price_per_hr_community=0.0,
            max_gpu_count=1,
            available=True,
        ),
        GpuOffer(
            gpu_type_id="wg:rig:NVIDIA RTX 5090",
            display_name="rig · NVIDIA RTX 5090",
            vram_gb=32.0,
            price_per_hr_secure=0.0,
            price_per_hr_community=0.0,
            max_gpu_count=1,
            available=True,
        ),
    ]
    assert offers[0].price_per_hr("secure") == 0.0

    # Small job (20 GB) picks the 32 GB RTX 5090 instead of tying up the 128 GB Spark.
    small = pick_instance(20.0, 50.0, offers)
    assert small.gpu_type_id == "wg:rig:NVIDIA RTX 5090"
    assert small.gpu_count == 1
    assert small.est_cost_per_hr == 0.0

    # Large job (80 GB) picks the 128 GB Spark.
    big = pick_instance(80.0, 50.0, offers)
    assert big.gpu_type_id == "wg:spark:NVIDIA GB10"
    assert big.gpu_count == 1
    assert big.est_cost_per_hr == 0.0


# ---------------------------------------------------------------------------
# 3. build_remote_plan for provider="witchgrid"
# ---------------------------------------------------------------------------


def _fake_training_config(provider: str = "witchgrid"):
    source = SimpleNamespace(source_type="huggingface")
    dataset = SimpleNamespace(source=source, additional_sources=[])
    return SimpleNamespace(
        base_model="Qwen/Qwen2.5-0.5B",
        output_name="test-wg-model",
        hf_token=None,
        training_mode="sft",
        use_lora=True,
        use_4bit=False,
        lora_r=16,
        max_length=1024,
        batch_size=1,
        gradient_accumulation_steps=1,
        num_epochs=1,
        merge_lora_before_upload=False,
        push_to_hub=False,
        model_type="causal_lm",
        dataset=dataset,
        remote=SimpleNamespace(
            enabled=True,
            provider=provider,
            gpu_type_id=None,
            gpu_count=None,
            cloud_type="secure",
            container_disk_gb=None,
            volume_gb=None,
            max_cost_per_hr=None,
            max_runtime_hours=4.0,
            merge_strategy="skip",
            artifact_repo=None,
            worker_image=None,
            keep_instance_on_failure=False,
        ),
    )


def test_build_remote_plan_witchgrid_allows_internal_store_and_never_falls_back_to_runpod(monkeypatch):
    import config

    monkeypatch.setattr(config.settings, "artifact_store", "internal")
    cfg = _fake_training_config("witchgrid")
    specs = ModelSpecs(
        model_id="Qwen/Qwen2.5-0.5B",
        hidden_size=896,
        num_layers=24,
        num_attention_heads=14,
        num_key_value_heads=2,
        intermediate_size=4864,
        vocab_size=151936,
        total_params_b=0.5,
        active_params_b=0.5,
        weight_bytes_total=1_000_000_000,
    )

    # No RunPod fallback when offers is None or [].
    with pytest.raises(RemotePlanError, match="live cluster offers"):
        build_remote_plan(cfg, offers=None, model_specs=specs)
    with pytest.raises(RemotePlanError, match="No live, unreserved Witchgrid GPUs"):
        build_remote_plan(cfg, offers=[], model_specs=specs)

    # With a live Witchgrid offer, ARTIFACT_STORE=internal is accepted and cost is $0/hr.
    spark_offer = GpuOffer(
        gpu_type_id="wg:spark:NVIDIA GB10",
        display_name="spark · NVIDIA GB10",
        vram_gb=128.0,
        price_per_hr_secure=0.0,
        price_per_hr_community=0.0,
        max_gpu_count=1,
        available=True,
    )
    plan = build_remote_plan(cfg, offers=[spark_offer], model_specs=specs)
    train_stage = plan.stage("train")
    assert train_stage is not None and train_stage.sizing is not None
    assert train_stage.sizing.gpu_type_id == "wg:spark:NVIDIA GB10"
    assert train_stage.sizing.est_cost_per_hr == 0.0


# ---------------------------------------------------------------------------
# 4. WitchgridProvider end-to-end (mock CP + real standby worker server)
# ---------------------------------------------------------------------------


class _MockWitchgridServer:
    """In-process mock of Witchgrid CP endpoints for WitchgridProvider tests."""

    def __init__(self, nodes: List[Dict[str, Any]], *, worker_port: int):
        self.lock = threading.Lock()
        self.nodes = nodes
        self.worker_port = worker_port
        self.profiles: Dict[str, Dict[str, Any]] = {}
        self.reservations: Dict[str, Dict[str, Any]] = {}
        self.services: Dict[str, Dict[str, Any]] = {}
        self.next_res = 1
        self.next_svc = 1
        self.fail_spawn = False
        self.spawn_calls: List[Dict[str, Any]] = []
        self.stop_calls: List[Dict[str, Any]] = []
        self.delete_res_calls: List[str] = []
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
                return json.loads(self.rfile.read(length).decode()) if length else {}

            def do_GET(self):
                with cp.lock:
                    if self.path == "/nodes":
                        self._send(200, cp.nodes)
                        return
                    if self.path == "/services":
                        self._send(200, list(cp.services.values()))
                        return
                    if self.path.startswith("/api/reservations"):
                        self._send(200, list(cp.reservations.values()))
                        return
                    if self.path.startswith("/api/profiles/"):
                        name = self.path.split("/api/profiles/", 1)[1]
                        prof = cp.profiles.get(name)
                        if prof is None:
                            self._send(404, {"error": "profile not found"})
                        else:
                            self._send(200, prof)
                        return
                self._send(404, {"error": "not found"})

            def do_POST(self):
                body = self._read_json()
                with cp.lock:
                    if self.path == "/api/profiles":
                        cp.profiles[body["name"]] = body["profile"]
                        self._send(201, {"name": body["name"], "profile": body["profile"]})
                        return
                    if self.path.startswith("/api/nodes/") and self.path.endswith("/reservations"):
                        node_id = self.path.split("/")[3]
                        rid = f"res-{cp.next_res}"
                        cp.next_res += 1
                        res = {
                            "id": rid,
                            "node_id": node_id,
                            "owner": body.get("owner", "merlina"),
                            "gpus": body.get("gpus"),
                            "ttl_s": body.get("ttl_s", 300),
                        }
                        cp.reservations[rid] = res
                        self._send(201, {"reservation": res, "evicted": []})
                        return
                    if self.path.startswith("/api/reservations/") and self.path.endswith("/renew"):
                        rid = self.path.split("/")[3]
                        if rid not in cp.reservations:
                            self._send(404, {"error": "not found"})
                            return
                        self._send(200, {"reservation": cp.reservations[rid]})
                        return
                    if self.path == "/services":
                        cp.spawn_calls.append(body)
                        if cp.fail_spawn:
                            self._send(500, {"error": "spawn exploded"})
                            return
                        sid = f"svc-{cp.next_svc}"
                        cp.next_svc += 1
                        svc = {
                            "id": sid,
                            "node": body["node_id"],
                            "profile": body["profile"],
                            "gpus": body.get("gpus", []),
                            "port": cp.worker_port,
                            "alive": True,
                        }
                        cp.services[sid] = svc
                        self._send(201, svc)
                        return
                    if self.path == "/services/stop":
                        cp.stop_calls.append(body)
                        cp.services.pop(body["id"], None)
                        self._send(200, {"stopped": True})
                        return
                self._send(404, {"error": "not found"})

            def do_DELETE(self):
                with cp.lock:
                    if self.path.startswith("/api/reservations/"):
                        rid = self.path.split("/")[3]
                        cp.delete_res_calls.append(rid)
                        if cp.reservations.pop(rid, None) is None:
                            self._send(404, {"error": "not found"})
                        else:
                            self._send(200, {"released": True})
                        return
                self._send(404, {"error": "not found"})

            def log_message(self, fmt, *args):
                pass

        return Handler


def _sample_nodes() -> List[Dict[str, Any]]:
    return [
        {
            "node_id": "spark",
            "up": True,
            "state": "active",
            "agent_url": "http://127.0.0.1:8766",
            "local_services": [{"name": "merlina-worker", "port": 18400}],
            "reservations": [],
            "hardware": {
                "ram_total_mb": 131072,  # 128 GB unified memory
                "gpus": [{"index": 0, "name": "NVIDIA GB10", "total_mb": 0, "free_mb": 0}],
            },
        },
        {
            "node_id": "rig",
            "up": True,
            "state": "active",
            "agent_url": "http://127.0.0.1:8766",
            "local_services": [{"name": "merlina-worker", "port": 18400}],
            "reservations": [{"id": "res-busy", "gpus": [0]}],  # GPU 0 reserved, GPU 1 free
            "hardware": {
                "gpus": [
                    {"index": 0, "name": "NVIDIA RTX 5090", "uuid": "GPU-0", "total_mb": 32768, "free_mb": 30000},
                    {"index": 1, "name": "NVIDIA RTX 5090", "uuid": "GPU-1", "total_mb": 32768, "free_mb": 31000},
                    {"index": 2, "name": "Navi 21 [Radeon RX 6800 XT]", "uuid": "card0", "total_mb": 16368, "free_mb": 14000},
                    {"index": 3, "name": "AMD RAPHAEL", "uuid": "card1", "total_mb": 512, "free_mb": 480},
                ],
            },
        },
        {
            "node_id": "whole-reserved",
            "up": True,
            "state": "active",
            "agent_url": "http://127.0.0.1:8766",
            "local_services": [{"name": "merlina-worker"}],
            "reservations": [{"id": "res-all", "gpus": None}],
            "hardware": {"gpus": [{"index": 0, "name": "NVIDIA H100", "total_mb": 81920}]},
        },
        {
            "node_id": "no-worker-decl",
            "up": True,
            "state": "active",
            "agent_url": "http://127.0.0.1:8766",
            "local_services": [],
            "reservations": [],
            "hardware": {"gpus": [{"index": 0, "name": "NVIDIA A100", "total_mb": 81920}]},
        },
        {
            "node_id": "draining-node",
            "up": True,
            "state": "draining",
            "agent_url": "http://127.0.0.1:8766",
            "local_services": [{"name": "merlina-worker"}],
            "reservations": [],
            "hardware": {"gpus": [{"index": 0, "name": "NVIDIA A100", "total_mb": 81920}]},
        },
        {
            "node_id": "down-node",
            "up": False,
            "state": "active",
            "agent_url": "http://127.0.0.1:8766",
            "local_services": [{"name": "merlina-worker"}],
            "reservations": [],
            "hardware": {"gpus": [{"index": 0, "name": "NVIDIA A100", "total_mb": 81920}]},
        },
    ]


def _make_spec(gpu_type_id: str, job_id: str = "job-wg-e2e") -> InstanceSpec:
    payload = {"job_id": job_id, "stage": "train", "config": {}}
    return InstanceSpec(
        name=f"merlina-{job_id}-train",
        image="unused-on-witchgrid",
        gpu_type_id=gpu_type_id,
        gpu_count=1,
        container_disk_gb=50,
        env={
            JOB_ENV_VAR: base64.b64encode(json.dumps(payload).encode()).decode(),
            TOKEN_ENV_VAR: "tok-e2e-xyz",
        },
    )


def test_witchgrid_provider_offer_filtering_and_unified_memory():
    cp = _MockWitchgridServer(_sample_nodes(), worker_port=18400)
    try:
        prov = WitchgridProvider(cp.url)
        offers = prov.list_gpu_offers()
        by_id = {o.gpu_type_id: o for o in offers}
        assert set(by_id.keys()) == {"wg:spark:NVIDIA GB10", "wg:rig:NVIDIA RTX 5090"}
        # Unified-memory GB10 falls back to ram_total_mb -> 128.0 GB
        assert by_id["wg:spark:NVIDIA GB10"].vram_gb == 128.0
        assert by_id["wg:spark:NVIDIA GB10"].max_gpu_count == 1
        assert by_id["wg:spark:NVIDIA GB10"].price_per_hr("secure") == 0.0
        # rig GPU 0 is reserved -> only 1 GPU offered
        assert by_id["wg:rig:NVIDIA RTX 5090"].vram_gb == 32.0
        assert by_id["wg:rig:NVIDIA RTX 5090"].max_gpu_count == 1
    finally:
        cp.close()


def test_witchgrid_provider_provision_restart_safe_get_and_terminate(tmp_path):
    ran = threading.Event()

    def fake_stage(payload, job_manager, state):
        ran.set()
        state.set_state(STATE_DONE)

    controller = StandbyController(
        bootstrap_token="wg-boot",
        db_dir=tmp_path / "worker_dbs",
        stage_runners={"train": fake_stage},
    )
    worker_server = start_standby_server(controller, port=0, host="127.0.0.1")
    cp = _MockWitchgridServer(_sample_nodes(), worker_port=worker_server.server_port)
    try:
        prov = WitchgridProvider(
            cp.url,
            bootstrap_token="wg-boot",
            health_timeout_s=5.0,
            health_poll_s=0.02,
        )
        inst = prov.provision(_make_spec("wg:spark:NVIDIA GB10"))
        assert inst.provider == "witchgrid"
        assert inst.status == "running"
        assert inst.cost_per_hr == 0.0
        parsed = parse_instance_id(inst.instance_id)
        assert parsed is not None
        node_id, svc_id, res_id = parsed
        assert node_id == "spark"
        assert "merlina-worker" in cp.profiles
        assert cp.spawn_calls[0]["reservation_id"] == res_id
        assert ran.wait(timeout=3.0)

        # Simulate Merlina control-plane restart: brand-new provider with empty in-memory caches!
        prov_restarted = WitchgridProvider(cp.url, bootstrap_token="wg-boot")
        fetched = prov_restarted.get_instance(inst.instance_id)
        assert fetched.status == "running"
        assert prov_restarted.proxy_url(fetched, 8000) == f"http://127.0.0.1:{worker_server.server_port}"

        listed = prov_restarted.list_instances()
        assert len(listed) == 1
        assert listed[0].instance_id == inst.instance_id

        # Terminate via restarted provider stops service AND deletes reservation.
        prov_restarted.terminate(inst.instance_id)
        assert cp.stop_calls and cp.stop_calls[-1]["id"] == svc_id
        assert res_id in cp.delete_res_calls
        assert cp.services == {}
        assert cp.reservations == {}
        assert prov_restarted.get_instance(inst.instance_id).status == "terminated"
        # Clean up original provider's heartbeat thread.
        prov.terminate(inst.instance_id)
    finally:
        worker_server.shutdown()
        worker_server.server_close()
        cp.close()


def test_witchgrid_provider_rolls_back_reservation_and_service_on_failure(tmp_path):
    # Case 1: spawn fails -> reservation must be released.
    cp = _MockWitchgridServer(_sample_nodes(), worker_port=18400)
    cp.fail_spawn = True
    try:
        prov = WitchgridProvider(cp.url, health_timeout_s=1.0, health_poll_s=0.02)
        with pytest.raises(ProviderError):
            prov.provision(_make_spec("wg:spark:NVIDIA GB10"))
        assert cp.reservations == {}
        assert len(cp.delete_res_calls) == 1
    finally:
        cp.close()

    # Case 2: /start rejected (wrong bootstrap token) -> both service AND reservation rolled back.
    controller = StandbyController(
        bootstrap_token="expected-secret",
        db_dir=tmp_path / "worker_dbs2",
        stage_runners={"train": lambda p, jm, s: s.set_state(STATE_DONE)},
    )
    worker_server = start_standby_server(controller, port=0, host="127.0.0.1")
    cp2 = _MockWitchgridServer(_sample_nodes(), worker_port=worker_server.server_port)
    try:
        prov2 = WitchgridProvider(
            cp2.url,
            bootstrap_token="wrong-secret",
            health_timeout_s=5.0,
            health_poll_s=0.02,
        )
        with pytest.raises(ProviderError, match="rejected /start"):
            prov2.provision(_make_spec("wg:spark:NVIDIA GB10"))
        assert cp2.services == {}
        assert cp2.reservations == {}
        assert len(cp2.stop_calls) == 1
        assert len(cp2.delete_res_calls) == 1
    finally:
        worker_server.shutdown()
        worker_server.server_close()
        cp2.close()


def test_provider_registry_and_reconciler_cleanup(tmp_path):
    cp = _MockWitchgridServer(_sample_nodes(), worker_port=18400)
    try:
        settings = SimpleNamespace(
            runpod_api_key=None,
            witchgrid_url=cp.url,
            witchgrid_token=None,
            witchgrid_worker_profile="merlina-worker",
            witchgrid_evict_on_train=True,
            witchgrid_lease_whole_node=True,
            witchgrid_lease_ttl_seconds=300,
            witchgrid_worker_bootstrap_token=None,
        )
        assert provider_api_key(settings, "witchgrid") == cp.url
        configured = _configured_providers(settings, get_provider)
        assert "witchgrid" in configured
        assert isinstance(configured["witchgrid"], WitchgridProvider)

        # Seed an orphaned Witchgrid service + reservation + expired lifecycle row.
        cp.reservations["res-orphan"] = {"id": "res-orphan", "node_id": "spark", "owner": "merlina"}
        cp.services["svc-orphan"] = {
            "id": "svc-orphan",
            "node": "spark",
            "profile": "merlina-worker",
            "port": 18400,
            "alive": True,
        }
        iid = format_instance_id("spark", "svc-orphan", "res-orphan")

        now = [1000.0]
        db_path = str(tmp_path / "lifecycle.db")
        lifecycle = RemoteLifecycle(db_path, lease_seconds=60.0, clock=lambda: now[0])
        owner = lifecycle.claim("job-orphan", max_runtime_hours=1.0)
        label = lifecycle.intent("job-orphan", owner, "train", "witchgrid")
        lifecycle.record_instance(
            "job-orphan",
            "train",
            label,
            RemoteInstance(instance_id=iid, provider="witchgrid", status="running"),
        )
        # Advance clock past the controller lease so reconciler treats it as abandoned.
        now[0] = 2000.0

        summary = reconcile_once(lifecycle, configured)
        assert "job-orphan" in summary["expired_jobs"]
        assert any(
            r["instance_id"] == iid and r["cleanup_status"] == "terminated"
            for r in summary["resources"]
        )
        assert cp.services == {}
        assert cp.reservations == {}
    finally:
        cp.close()
