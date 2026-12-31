"""
Witchgrid compute provider — native lab cluster training without Docker.

Discovers live, unreserved GPUs from a Witchgrid control plane at $0.00/hr,
acquires a leased node/GPU reservation (optionally evicting inference
services), spawns ``merlina-worker`` via Witchgrid's native ``local_services``
mechanism, bootstraps the standby worker over HTTP (``POST /start``), and
tears down both the service and the reservation cleanly when the stage ends.

Instance IDs are self-describing (``wg:{node_id}:{service_id}:{reservation_id}``)
so ``get_instance`` and ``terminate`` remain accurate across Merlina API
restarts.
"""

from __future__ import annotations

import base64
import json
import logging
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests

from src.witchgrid_lease import (
    WitchgridClient,
    WitchgridConflictError,
    WitchgridError,
    WitchgridLease,
)

from ..spec import GpuOffer, InstanceSpec, RemoteInstance
from ..worker_client import BOOTSTRAP_TOKEN_HEADER
from .base import ComputeProvider, ProviderError, ProvisionRejected

logger = logging.getLogger(__name__)

JOB_ENV_VAR = "MERLINA_REMOTE_JOB_B64"
TOKEN_ENV_VAR = "MERLINA_WORKER_TOKEN"
DEFAULT_WORKER_PROFILE = "merlina-worker"
DEFAULT_WORKER_PORT = 18400
DEFAULT_HEALTH_TIMEOUT_S = 60.0
DEFAULT_HEALTH_POLL_S = 0.5


def format_instance_id(node_id: str, service_id: str, reservation_id: str) -> str:
    return f"wg:{node_id}:{service_id}:{reservation_id}"


def parse_instance_id(instance_id: str) -> Optional[Tuple[str, str, str]]:
    if not isinstance(instance_id, str) or not instance_id.startswith("wg:"):
        return None
    rest = instance_id[3:]
    if ":" not in rest:
        return None
    node_id, tail = rest.split(":", 1)
    if ":" not in tail:
        return None
    service_id, reservation_id = tail.rsplit(":", 1)
    if not (node_id and service_id and reservation_id):
        return None
    return node_id, service_id, reservation_id


def _node_local_services(node: Dict[str, Any]) -> List[Dict[str, Any]]:
    raw = node.get("local_services")
    if isinstance(raw, list):
        return [x for x in raw if isinstance(x, dict)]
    raw_json = node.get("local_services_json")
    if isinstance(raw_json, str) and raw_json.strip():
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, list):
                return [x for x in parsed if isinstance(x, dict)]
        except ValueError:
            pass
    return []


def _node_declares_service(node: Dict[str, Any], service_name: str) -> bool:
    return any(entry.get("name") == service_name for entry in _node_local_services(node))


def _node_reservation_summary(node: Dict[str, Any]) -> Tuple[bool, set[int]]:
    """Return ``(whole_node_reserved, reserved_gpu_indices)`` for a node."""
    whole_node = False
    reserved_gpus: set[int] = set()
    for res in node.get("reservations") or []:
        if not isinstance(res, dict):
            continue
        gpus = res.get("gpus")
        if gpus is None:
            whole_node = True
        elif isinstance(gpus, list):
            for idx in gpus:
                try:
                    reserved_gpus.add(int(idx))
                except (TypeError, ValueError):
                    pass
    return whole_node, reserved_gpus


def _gpu_vram_gb(gpu: Dict[str, Any], hardware: Dict[str, Any]) -> float:
    total_mb = gpu.get("total_mb")
    if total_mb is None:
        total_mb = gpu.get("memory_total_mb")
    try:
        mb = float(total_mb) if total_mb is not None else 0.0
    except (TypeError, ValueError):
        mb = 0.0
    if mb <= 0.0:
        # Unified-memory boxes (e.g. DGX Spark GB10) may report N/A GPU total_mb;
        # fall back to system RAM total_mb so sizing reflects the shared pool.
        ram_mb = hardware.get("ram_total_mb")
        try:
            mb = float(ram_mb) if ram_mb is not None else 0.0
        except (TypeError, ValueError):
            mb = 0.0
    return round(mb / 1024.0, 1) if mb > 0.0 else 0.0


def _gpu_free_mb(gpu: Dict[str, Any]) -> float:
    val = gpu.get("free_mb")
    if val is None:
        val = gpu.get("memory_free_mb")
    try:
        return float(val) if val is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


def _gpu_index(gpu: Dict[str, Any], fallback: int) -> int:
    try:
        return int(gpu.get("index", fallback))
    except (TypeError, ValueError):
        return fallback


def _is_cuda_gpu(gpu: Dict[str, Any], hardware: Dict[str, Any]) -> bool:
    """Return True if a Witchgrid GPU entry looks like a trainable CUDA GPU.

    Filters out non-CUDA DRM/Metal entries (e.g. AMD Navi/iGPU ``card0``/``card1``
    on mixed-vendor hosts, Apple ``metal-0``) and tiny integrated GPUs (< 2 GB).
    """
    uuid = str(gpu.get("uuid") or "").strip().lower()
    if uuid.startswith(("card", "metal-")):
        return False
    name = str(gpu.get("name") or "").strip().lower()
    if any(tok in name for tok in ("radeon", "navi ", "amd ", "apple ", "intel ")):
        return False
    return _gpu_vram_gb(gpu, hardware) >= 2.0


def _agent_host(agent_url: Optional[str]) -> Optional[str]:
    if not agent_url:
        return None
    parsed = urlparse(agent_url)
    return parsed.hostname


class WitchgridProvider(ComputeProvider):
    """ComputeProvider backed by a Witchgrid cluster's native ``local_services``."""

    name = "witchgrid"

    def __init__(
        self,
        base_url: str,
        *,
        token: Optional[str] = None,
        worker_profile: str = DEFAULT_WORKER_PROFILE,
        evict_on_train: bool = True,
        lease_whole_node: bool = True,
        lease_ttl_seconds: int = 300,
        bootstrap_token: Optional[str] = None,
        client: Optional[WitchgridClient] = None,
        session: Optional[requests.Session] = None,
        health_timeout_s: float = DEFAULT_HEALTH_TIMEOUT_S,
        health_poll_s: float = DEFAULT_HEALTH_POLL_S,
    ):
        self.base_url = base_url.rstrip("/")
        self.worker_profile = worker_profile
        self.evict_on_train = bool(evict_on_train)
        self.lease_whole_node = bool(lease_whole_node)
        self.lease_ttl_seconds = int(lease_ttl_seconds)
        self.bootstrap_token = bootstrap_token
        self.health_timeout_s = float(health_timeout_s)
        self.health_poll_s = float(health_poll_s)
        self._session = session or requests.Session()
        self._client = client or WitchgridClient(
            self.base_url, token=token, session=self._session
        )
        self._lock = threading.Lock()
        self._leases: Dict[str, WitchgridLease] = {}
        self._endpoints: Dict[str, str] = {}

    # ---- Offer discovery ----

    def list_gpu_offers(self) -> List[GpuOffer]:
        try:
            nodes = self._client.list_nodes()
        except WitchgridError as exc:
            raise ProviderError(f"Could not list Witchgrid nodes: {exc}") from exc

        offers: List[GpuOffer] = []
        for node in nodes:
            if not isinstance(node, dict):
                continue
            if not node.get("up"):
                continue
            if (node.get("state") or "active") != "active":
                continue
            if not node.get("agent_url"):
                continue
            node_id = str(node.get("node_id") or "")
            if not node_id or not _node_declares_service(node, self.worker_profile):
                continue
            whole_reserved, reserved_gpus = _node_reservation_summary(node)
            if whole_reserved:
                continue

            hardware = node.get("hardware") or {}
            if not isinstance(hardware, dict):
                continue
            gpus = hardware.get("gpus") or []
            if not isinstance(gpus, list) or not gpus:
                continue

            grouped: Dict[str, List[Dict[str, Any]]] = {}
            for pos, gpu in enumerate(gpus):
                if not isinstance(gpu, dict):
                    continue
                if not _is_cuda_gpu(gpu, hardware):
                    continue
                idx = _gpu_index(gpu, pos)
                if idx in reserved_gpus:
                    continue
                gpu_name = str(gpu.get("name") or "GPU").strip() or "GPU"
                grouped.setdefault(gpu_name, []).append(gpu)

            for gpu_name, group in grouped.items():
                vram_gb = min(_gpu_vram_gb(g, hardware) for g in group)
                offers.append(
                    GpuOffer(
                        gpu_type_id=f"wg:{node_id}:{gpu_name}",
                        display_name=f"{node_id} · {gpu_name}",
                        vram_gb=vram_gb,
                        price_per_hr_secure=0.0,
                        price_per_hr_community=0.0,
                        max_gpu_count=len(group),
                        available=True,
                    )
                )
        return offers

    # ---- Provisioning & lifecycle ----

    def _ensure_worker_profile(self) -> None:
        existing = self._client.get_profile(self.worker_profile)
        if existing is not None:
            return
        try:
            self._client.create_profile(
                self.worker_profile,
                {
                    "binary": "local",
                    "local_service": self.worker_profile,
                    "default_port": DEFAULT_WORKER_PORT,
                },
            )
        except WitchgridConflictError:
            # Created concurrently by another caller.
            return

    def _select_target(
        self,
        nodes: List[Dict[str, Any]],
        gpu_type_id: Optional[str],
        gpu_count: int,
    ) -> Tuple[Dict[str, Any], List[int], int]:
        """Resolve ``(node_dict, chosen_gpu_indices, total_gpus_on_node)``."""
        want_node: Optional[str] = None
        want_gpu_name: Optional[str] = None
        if gpu_type_id:
            if gpu_type_id.startswith("wg:"):
                rest = gpu_type_id[3:]
                if ":" in rest:
                    want_node, want_gpu_name = rest.split(":", 1)
                else:
                    want_node = rest
            else:
                # Allow either direct node_id or GPU model name.
                if any(str(n.get("node_id") or "") == gpu_type_id for n in nodes):
                    want_node = gpu_type_id
                else:
                    want_gpu_name = gpu_type_id

        needed = max(1, int(gpu_count or 1))
        for node in nodes:
            if not isinstance(node, dict) or not node.get("up"):
                continue
            if (node.get("state") or "active") != "active" or not node.get("agent_url"):
                continue
            node_id = str(node.get("node_id") or "")
            if not node_id or not _node_declares_service(node, self.worker_profile):
                continue
            if want_node is not None and node_id != want_node:
                continue
            whole_reserved, reserved_gpus = _node_reservation_summary(node)
            if whole_reserved:
                continue
            hardware = node.get("hardware") or {}
            gpus = hardware.get("gpus") or []
            if not isinstance(gpus, list) or not gpus:
                continue

            candidates = []
            for pos, gpu in enumerate(gpus):
                if not isinstance(gpu, dict):
                    continue
                if not _is_cuda_gpu(gpu, hardware):
                    continue
                idx = _gpu_index(gpu, pos)
                if idx in reserved_gpus:
                    continue
                gname = str(gpu.get("name") or "GPU").strip() or "GPU"
                if want_gpu_name is not None and gname != want_gpu_name:
                    continue
                candidates.append((idx, _gpu_free_mb(gpu)))

            if len(candidates) >= needed:
                # Prefer GPUs with the most free VRAM right now.
                candidates.sort(key=lambda item: (-item[1], item[0]))
                chosen = sorted(idx for idx, _ in candidates[:needed])
                return node, chosen, len(gpus)

        raise ProvisionRejected(
            f"No live unreserved Witchgrid node declaring local service {self.worker_profile!r} "
            f"can satisfy {needed}x {gpu_type_id or 'GPU'}."
        )

    def _wait_worker_health(self, worker_url: str) -> None:
        deadline = time.monotonic() + self.health_timeout_s
        last_err: Optional[str] = None
        while True:
            try:
                resp = self._session.get(f"{worker_url}/health", timeout=5.0)
                if resp.ok:
                    return
                last_err = f"HTTP {resp.status_code}"
            except requests.RequestException as exc:
                last_err = str(exc)
            if time.monotonic() >= deadline:
                raise ProviderError(
                    f"Witchgrid worker at {worker_url} did not pass /health within "
                    f"{self.health_timeout_s:.0f}s (last error: {last_err})"
                )
            time.sleep(self.health_poll_s)

    def _bootstrap_worker(
        self,
        worker_url: str,
        payload: Dict[str, Any],
        token: str,
        env: Dict[str, str],
    ) -> None:
        headers = {"Content-Type": "application/json"}
        if self.bootstrap_token:
            headers[BOOTSTRAP_TOKEN_HEADER] = self.bootstrap_token
        try:
            resp = self._session.post(
                f"{worker_url}/start",
                json={"payload": payload, "token": token, "env": dict(env)},
                headers=headers,
                timeout=30.0,
            )
        except requests.RequestException as exc:
            raise ProviderError(f"Failed to bootstrap Witchgrid worker at {worker_url}/start: {exc}") from exc
        if not resp.ok:
            raise ProviderError(
                f"Witchgrid worker rejected /start at {worker_url} (HTTP {resp.status_code}): {resp.text}"
            )

    def provision(self, spec: InstanceSpec) -> RemoteInstance:
        raw_b64 = spec.env.get(JOB_ENV_VAR)
        token = spec.env.get(TOKEN_ENV_VAR)
        if not raw_b64 or not token:
            raise ProvisionRejected(
                f"WitchgridProvider requires {JOB_ENV_VAR} and {TOKEN_ENV_VAR} in InstanceSpec.env."
            )
        try:
            payload = json.loads(base64.b64decode(raw_b64))
        except Exception as exc:
            raise ProvisionRejected(f"Invalid {JOB_ENV_VAR} payload: {exc}") from exc

        job_id = str(payload.get("job_id") or spec.name)
        stage = str(payload.get("stage") or "train")

        try:
            nodes = self._client.list_nodes()
        except WitchgridError as exc:
            raise ProviderError(f"Could not query Witchgrid nodes: {exc}") from exc

        node, chosen_gpus, total_gpus = self._select_target(nodes, spec.gpu_type_id, spec.gpu_count)
        node_id = str(node["node_id"])
        host = _agent_host(node.get("agent_url"))
        if not host:
            raise ProvisionRejected(f"Witchgrid node {node_id!r} has an unusable agent_url.")

        try:
            self._ensure_worker_profile()
        except WitchgridError as exc:
            raise ProviderError(
                f"Failed to ensure Witchgrid profile {self.worker_profile!r}: {exc}"
            ) from exc

        res_gpus: Optional[List[int]] = (
            None if (self.lease_whole_node or len(chosen_gpus) >= total_gpus) else list(chosen_gpus)
        )
        try:
            res_reply = self._client.create_reservation(
                node_id,
                owner="merlina",
                reason=f"remote {stage} {job_id}",
                job_id=job_id,
                gpus=res_gpus,
                ttl_s=self.lease_ttl_seconds,
                evict=self.evict_on_train,
            )
        except WitchgridConflictError as exc:
            raise ProvisionRejected(f"Witchgrid node {node_id!r} reservation conflict: {exc}") from exc
        except WitchgridError as exc:
            raise ProviderError(f"Failed to reserve Witchgrid node {node_id!r}: {exc}") from exc

        reservation = res_reply.get("reservation") or {}
        reservation_id = str(reservation.get("id") or "")
        if not reservation_id:
            raise ProviderError(f"Witchgrid reservation reply missing reservation.id: {res_reply!r}")

        lease = WitchgridLease(
            self._client,
            reservation_id,
            node_id,
            ttl_s=self.lease_ttl_seconds,
            gpus=res_gpus,
            owner="merlina",
            job_id=job_id,
            evicted=res_reply.get("evicted") or [],
        )
        lease.start_heartbeat()

        service_id: Optional[str] = None
        try:
            spawned = self._client.spawn_service(
                {
                    "profile": self.worker_profile,
                    "node_id": node_id,
                    "gpus": chosen_gpus,
                    "reservation_id": reservation_id,
                }
            )
            service_id = str(spawned.get("id") or "")
            port = spawned.get("port")
            if not service_id or not port:
                raise ProviderError(f"Witchgrid spawn reply missing id/port: {spawned!r}")

            worker_url = f"http://{host}:{int(port)}"
            self._wait_worker_health(worker_url)
            self._bootstrap_worker(worker_url, payload, token, spec.env)
        except Exception as exc:
            if service_id:
                try:
                    self._client.stop_service(node_id, service_id, grace_s=5)
                except Exception as stop_exc:
                    logger.warning(
                        "Rollback failed to stop Witchgrid service %s on %s: %s",
                        service_id,
                        node_id,
                        stop_exc,
                    )
            lease.release()
            if isinstance(exc, ProviderError):
                raise
            raise ProviderError(f"Failed to provision Witchgrid worker on {node_id}: {exc}") from exc

        instance_id = format_instance_id(node_id, service_id, reservation_id)
        with self._lock:
            self._leases[instance_id] = lease
            self._endpoints[instance_id] = worker_url

        return RemoteInstance(
            instance_id=instance_id,
            provider=self.name,
            status="running",
            cost_per_hr=0.0,
            gpu_type_id=spec.gpu_type_id,
            gpu_count=len(chosen_gpus),
            raw={
                "name": spec.name,
                "node_id": node_id,
                "service_id": service_id,
                "reservation_id": reservation_id,
                "port": int(port),
                "worker_url": worker_url,
                "gpus": chosen_gpus,
            },
        )

    def _lookup_node_host(self, node_id: str) -> Optional[str]:
        try:
            for node in self._client.list_nodes():
                if isinstance(node, dict) and str(node.get("node_id") or "") == node_id:
                    return _agent_host(node.get("agent_url"))
        except WitchgridError:
            return None
        return None

    def get_instance(self, instance_id: str) -> RemoteInstance:
        parsed = parse_instance_id(instance_id)
        if parsed is None:
            return RemoteInstance(instance_id=instance_id, provider=self.name, status="terminated")
        node_id, service_id, reservation_id = parsed
        try:
            services = self._client.list_services()
        except WitchgridError as exc:
            raise ProviderError(f"Could not query Witchgrid services: {exc}") from exc

        match = None
        for svc in services:
            if not isinstance(svc, dict):
                continue
            svc_node = str(svc.get("node") or svc.get("node_id") or "")
            if str(svc.get("id") or "") == service_id and svc_node == node_id:
                match = svc
                break

        if match is None:
            return RemoteInstance(
                instance_id=instance_id,
                provider=self.name,
                status="terminated",
                cost_per_hr=0.0,
                raw={
                    "node_id": node_id,
                    "service_id": service_id,
                    "reservation_id": reservation_id,
                },
            )

        alive = bool(match.get("alive"))
        status = "running" if alive else "exited"
        port = match.get("port")
        with self._lock:
            worker_url = self._endpoints.get(instance_id)
        if worker_url is None and port:
            host = self._lookup_node_host(node_id)
            if host:
                worker_url = f"http://{host}:{int(port)}"
                with self._lock:
                    self._endpoints[instance_id] = worker_url
        gpus = match.get("gpus") if isinstance(match.get("gpus"), list) else []
        return RemoteInstance(
            instance_id=instance_id,
            provider=self.name,
            status=status,
            cost_per_hr=0.0,
            gpu_count=len(gpus),
            raw={
                "node_id": node_id,
                "service_id": service_id,
                "reservation_id": reservation_id,
                "port": port,
                "worker_url": worker_url,
                "service": match,
            },
        )

    def terminate(self, instance_id: str) -> None:
        parsed = parse_instance_id(instance_id)
        with self._lock:
            lease = self._leases.pop(instance_id, None)
            self._endpoints.pop(instance_id, None)

        if parsed is None:
            if lease is not None:
                lease.release()
            return

        node_id, service_id, reservation_id = parsed
        try:
            self._client.stop_service(node_id, service_id, grace_s=10)
        except WitchgridError as exc:
            if exc.status_code != 404:
                logger.warning(
                    "Witchgrid stop_service(%s, %s) failed during terminate: %s",
                    node_id,
                    service_id,
                    exc,
                )

        if lease is not None:
            lease.release()
        elif reservation_id != "none":
            try:
                self._client.delete_reservation(reservation_id)
            except WitchgridError as exc:
                if exc.status_code != 404:
                    logger.warning(
                        "Witchgrid delete_reservation(%s) failed during terminate: %s",
                        reservation_id,
                        exc,
                    )

    def list_instances(self) -> List[RemoteInstance]:
        try:
            services = self._client.list_services()
            reservations = self._client.list_reservations()
        except WitchgridError as exc:
            raise ProviderError(f"Could not list Witchgrid inventory: {exc}") from exc

        res_by_node: Dict[str, str] = {}
        for res in reservations:
            if isinstance(res, dict) and res.get("owner") == "merlina":
                nid = str(res.get("node_id") or "")
                rid = str(res.get("id") or "")
                if nid and rid and nid not in res_by_node:
                    res_by_node[nid] = rid

        instances: List[RemoteInstance] = []
        for svc in services:
            if not isinstance(svc, dict):
                continue
            if svc.get("profile") != self.worker_profile:
                continue
            node_id = str(svc.get("node") or svc.get("node_id") or "")
            service_id = str(svc.get("id") or "")
            if not (node_id and service_id):
                continue
            reservation_id = res_by_node.get(node_id, "none")
            iid = format_instance_id(node_id, service_id, reservation_id)
            gpus = svc.get("gpus") if isinstance(svc.get("gpus"), list) else []
            instances.append(
                RemoteInstance(
                    instance_id=iid,
                    provider=self.name,
                    status="running" if svc.get("alive") else "exited",
                    cost_per_hr=0.0,
                    gpu_count=len(gpus),
                    raw={
                        "node_id": node_id,
                        "service_id": service_id,
                        "reservation_id": reservation_id,
                        "port": svc.get("port"),
                        "service": svc,
                    },
                )
            )
        return instances

    def proxy_url(self, instance: RemoteInstance, port: int) -> Optional[str]:
        url = (instance.raw or {}).get("worker_url")
        if url:
            return str(url)
        with self._lock:
            cached = self._endpoints.get(instance.instance_id)
        if cached:
            return cached
        refreshed = self.get_instance(instance.instance_id)
        return (refreshed.raw or {}).get("worker_url")
