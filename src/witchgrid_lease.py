"""
Witchgrid cluster reservation client and local-training lease manager.

When ``WITCHGRID_URL`` is configured, Merlina reserves the local Witchgrid
node (or GPU subset) before loading training weights, optionally evicting
running inference services, renews the lease on a background heartbeat thread,
and releases it cleanly when training exits. On unified-memory boxes like
DGX Spark this prevents Witchgrid from starting concurrent inference jobs
that could starve system memory and freeze the machine.

Deliberately free of torch / ML imports so ``worker_monitor`` and
``worker_reattach`` can adopt or release leases across API restarts without
pulling in the training stack.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import requests

logger = logging.getLogger(__name__)

LEASE_FILENAME = "witchgrid_lease.json"
DEFAULT_TIMEOUT_S = 15.0
MIN_TTL_S = 15
MAX_TTL_S = 86400
REMOTE_WORKER_ENV = "MERLINA_REMOTE_WORKER"


class WitchgridError(RuntimeError):
    """A Witchgrid control-plane API call failed."""

    def __init__(self, message: str, *, status_code: Optional[int] = None, body: Any = None):
        super().__init__(message)
        self.status_code = status_code
        self.body = body


class WitchgridConflictError(WitchgridError):
    """A reservation request overlapped an existing reservation (HTTP 409)."""

    def __init__(self, message: str, *, conflicts: Optional[List[Dict[str, Any]]] = None, body: Any = None):
        super().__init__(message, status_code=409, body=body)
        self.conflicts = conflicts or []


class WitchgridClient:
    """Thin synchronous HTTP client for the Witchgrid control plane."""

    def __init__(
        self,
        base_url: str,
        *,
        token: Optional[str] = None,
        timeout: float = DEFAULT_TIMEOUT_S,
        session: Optional[requests.Session] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._session = session or requests.Session()
        self._session.headers.setdefault("Content-Type", "application/json")
        if token:
            self._session.headers["Authorization"] = f"Bearer {token}"

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: Any = None,
        params: Optional[Dict[str, Any]] = None,
        allow_404: bool = False,
        timeout: Optional[float] = None,
    ) -> Any:
        url = f"{self.base_url}{path}"
        try:
            resp = self._session.request(
                method,
                url,
                json=json_body,
                params=params,
                timeout=timeout or self.timeout,
            )
        except requests.RequestException as exc:
            raise WitchgridError(f"Witchgrid request failed ({method} {path}): {exc}") from exc

        if resp.status_code == 404 and allow_404:
            return None

        try:
            body = resp.json() if resp.content else None
        except ValueError:
            body = resp.text

        if resp.status_code == 409:
            err_msg = body.get("error") if isinstance(body, dict) else str(body)
            conflicts = body.get("conflicts") if isinstance(body, dict) else None
            raise WitchgridConflictError(
                f"Witchgrid conflict ({method} {path}): {err_msg}",
                conflicts=conflicts if isinstance(conflicts, list) else [],
                body=body,
            )

        if not resp.ok:
            err_msg = body.get("error") if isinstance(body, dict) else str(body)
            raise WitchgridError(
                f"Witchgrid HTTP {resp.status_code} ({method} {path}): {err_msg}",
                status_code=resp.status_code,
                body=body,
            )
        return body

    # ---- Fleet & services ----

    def list_nodes(self) -> List[Dict[str, Any]]:
        data = self._request("GET", "/nodes")
        return data if isinstance(data, list) else []

    def list_services(self) -> List[Dict[str, Any]]:
        data = self._request("GET", "/services")
        return data if isinstance(data, list) else []

    def get_profile(self, name: str) -> Optional[Dict[str, Any]]:
        data = self._request("GET", f"/api/profiles/{name}", allow_404=True)
        return data if isinstance(data, dict) else None

    def create_profile(self, name: str, profile: Dict[str, Any]) -> Dict[str, Any]:
        data = self._request("POST", "/api/profiles", json_body={"name": name, "profile": profile})
        return data if isinstance(data, dict) else {}

    def spawn_service(self, payload: Dict[str, Any], *, timeout: float = 60.0) -> Dict[str, Any]:
        data = self._request("POST", "/services", json_body=payload, timeout=timeout)
        return data if isinstance(data, dict) else {}

    def stop_service(self, node_id: str, service_id: str, *, grace_s: int = 10) -> Dict[str, Any]:
        data = self._request(
            "POST",
            "/services/stop",
            json_body={"node_id": node_id, "id": service_id, "grace_s": grace_s},
            timeout=max(self.timeout, grace_s + 15.0),
        )
        return data if isinstance(data, dict) else {}

    # ---- Reservations ----

    def list_reservations(self, node_id: Optional[str] = None) -> List[Dict[str, Any]]:
        params = {"node_id": node_id} if node_id else None
        data = self._request("GET", "/api/reservations", params=params)
        return data if isinstance(data, list) else []

    def create_reservation(
        self,
        node_id: str,
        *,
        owner: str = "merlina",
        reason: Optional[str] = None,
        job_id: Optional[str] = None,
        gpus: Optional[Sequence[int]] = None,
        ttl_s: int = 300,
        evict: bool = True,
        grace_s: int = 10,
    ) -> Dict[str, Any]:
        clamped_ttl = max(MIN_TTL_S, min(MAX_TTL_S, int(ttl_s)))
        payload: Dict[str, Any] = {
            "owner": owner,
            "ttl_s": clamped_ttl,
            "evict": bool(evict),
            "grace_s": int(grace_s),
        }
        if reason:
            payload["reason"] = reason
        if job_id:
            payload["job_id"] = job_id
        if gpus is not None:
            payload["gpus"] = [int(g) for g in gpus]
        data = self._request(
            "POST",
            f"/api/nodes/{node_id}/reservations",
            json_body=payload,
            timeout=max(self.timeout, grace_s + 15.0) if evict else self.timeout,
        )
        return data if isinstance(data, dict) else {}

    def renew_reservation(self, reservation_id: str, *, ttl_s: Optional[int] = None) -> Dict[str, Any]:
        payload: Dict[str, Any] = {}
        if ttl_s is not None:
            payload["ttl_s"] = max(MIN_TTL_S, min(MAX_TTL_S, int(ttl_s)))
        data = self._request("POST", f"/api/reservations/{reservation_id}/renew", json_body=payload)
        return data if isinstance(data, dict) else {}

    def delete_reservation(self, reservation_id: str) -> bool:
        data = self._request("DELETE", f"/api/reservations/{reservation_id}", allow_404=True)
        return data is not None


class WitchgridLease:
    """Active leased Witchgrid reservation with background heartbeat renewal."""

    def __init__(
        self,
        client: WitchgridClient,
        reservation_id: str,
        node_id: str,
        *,
        ttl_s: int = 300,
        gpus: Optional[List[int]] = None,
        owner: str = "merlina",
        job_id: Optional[str] = None,
        evicted: Optional[List[Any]] = None,
        renewed: bool = False,
        heartbeat_interval_s: Optional[float] = None,
    ):
        self.client = client
        self.reservation_id = reservation_id
        self.node_id = node_id
        self.ttl_s = max(MIN_TTL_S, min(MAX_TTL_S, int(ttl_s)))
        self.gpus = list(gpus) if gpus is not None else None
        self.owner = owner
        self.job_id = job_id
        self.evicted = list(evicted or [])
        self.renewed = renewed
        self._heartbeat_interval = (
            float(heartbeat_interval_s)
            if heartbeat_interval_s is not None
            else max(5.0, min(self.ttl_s / 3.0, 60.0))
        )
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._released = False
        self._thread: Optional[threading.Thread] = None

    def start_heartbeat(self) -> None:
        with self._lock:
            if self._released or self._thread is not None:
                return
            self._thread = threading.Thread(
                target=self._heartbeat_loop,
                name=f"WitchgridLease-{self.reservation_id}",
                daemon=True,
            )
            self._thread.start()

    def _heartbeat_loop(self) -> None:
        while not self._stop.wait(self._heartbeat_interval):
            try:
                self.client.renew_reservation(self.reservation_id, ttl_s=self.ttl_s)
            except WitchgridError as exc:
                if exc.status_code == 404:
                    logger.warning(
                        "Witchgrid reservation %s on %s no longer exists; stopping heartbeat",
                        self.reservation_id,
                        self.node_id,
                    )
                    return
                logger.warning(
                    "Failed to renew Witchgrid reservation %s on %s: %s",
                    self.reservation_id,
                    self.node_id,
                    exc,
                )
            except Exception as exc:
                logger.warning(
                    "Unexpected error renewing Witchgrid reservation %s: %s",
                    self.reservation_id,
                    exc,
                )

    def stop_heartbeat(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2.0)

    def persist(self, run_dir: str | Path) -> Path:
        path = Path(run_dir) / LEASE_FILENAME
        tmp = path.with_suffix(".json.tmp")
        data = {
            "reservation_id": self.reservation_id,
            "node_id": self.node_id,
            "ttl_s": self.ttl_s,
            "gpus": self.gpus,
            "owner": self.owner,
            "job_id": self.job_id,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(data), encoding="utf-8")
        os.replace(tmp, path)
        return path

    def release(self, run_dir: Optional[str | Path] = None) -> bool:
        with self._lock:
            already = self._released
            self._released = True
        self.stop_heartbeat()
        if run_dir is not None:
            try:
                (Path(run_dir) / LEASE_FILENAME).unlink(missing_ok=True)
            except OSError:
                pass
        if already:
            return False
        try:
            released = self.client.delete_reservation(self.reservation_id)
            logger.info(
                "Released Witchgrid reservation %s on %s (existed=%s)",
                self.reservation_id,
                self.node_id,
                released,
            )
            return released
        except Exception as exc:
            logger.warning(
                "Could not release Witchgrid reservation %s on %s: %s",
                self.reservation_id,
                self.node_id,
                exc,
            )
            return False

    def __enter__(self) -> "WitchgridLease":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


def _client_from_settings(settings: Any) -> Optional[WitchgridClient]:
    url = getattr(settings, "witchgrid_url", None)
    if not url:
        return None
    return WitchgridClient(url, token=getattr(settings, "witchgrid_token", None))


def load_persisted_lease_info(run_dir: str | Path) -> Optional[Dict[str, Any]]:
    path = Path(run_dir) / LEASE_FILENAME
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) and data.get("reservation_id") else None
    except Exception as exc:
        logger.debug("Could not read %s: %s", path, exc)
        return None


def acquire_local_training_lease(
    settings: Any,
    job_id: str,
    *,
    run_dir: Optional[str | Path] = None,
    gpu_ids: Optional[Sequence[int]] = None,
    reason: Optional[str] = None,
    client: Optional[WitchgridClient] = None,
) -> Optional[WitchgridLease]:
    """Acquire a Witchgrid reservation for a local training job.

    No-op (returns ``None``) when ``WITCHGRID_URL`` is unset or when running
    inside a remote Witchgrid worker (where the control plane already holds
    the reservation).
    """
    if os.environ.get(REMOTE_WORKER_ENV):
        return None
    wg_client = client or _client_from_settings(settings)
    if wg_client is None:
        return None

    node_id = getattr(settings, "witchgrid_node_id", None) or socket.gethostname()
    whole_node = bool(getattr(settings, "witchgrid_lease_whole_node", True))
    gpus = None if whole_node or not gpu_ids else [int(g) for g in gpu_ids]
    ttl_s = int(getattr(settings, "witchgrid_lease_ttl_seconds", 300) or 300)
    evict = bool(getattr(settings, "witchgrid_evict_on_train", True))
    require_lease = bool(getattr(settings, "witchgrid_require_lease", False))

    try:
        resp = wg_client.create_reservation(
            node_id,
            owner="merlina",
            reason=reason or f"training job {job_id}",
            job_id=job_id,
            gpus=gpus,
            ttl_s=ttl_s,
            evict=evict,
        )
    except WitchgridError as exc:
        if require_lease:
            raise RuntimeError(
                f"Failed to acquire required Witchgrid training lease on node '{node_id}': {exc}"
            ) from exc
        logger.warning(
            "Could not acquire Witchgrid lease on node '%s' for job %s (continuing because "
            "WITCHGRID_REQUIRE_LEASE=false): %s",
            node_id,
            job_id,
            exc,
        )
        return None

    reservation = resp.get("reservation") or {}
    res_id = reservation.get("id")
    if not res_id:
        msg = f"Witchgrid reservation response missing reservation.id: {resp!r}"
        if require_lease:
            raise RuntimeError(msg)
        logger.warning("%s (continuing because WITCHGRID_REQUIRE_LEASE=false)", msg)
        return None

    evicted = resp.get("evicted") or []
    lease = WitchgridLease(
        wg_client,
        str(res_id),
        node_id,
        ttl_s=ttl_s,
        gpus=gpus,
        owner="merlina",
        job_id=job_id,
        evicted=evicted,
        renewed=bool(resp.get("renewed", False)),
    )
    if run_dir is not None:
        try:
            lease.persist(run_dir)
        except OSError as exc:
            logger.warning("Could not persist Witchgrid lease file in %s: %s", run_dir, exc)
    lease.start_heartbeat()
    logger.info(
        "Acquired Witchgrid reservation %s on %s (scope=%s, ttl=%ds, evicted=%d)",
        lease.reservation_id,
        node_id,
        "whole-node" if gpus is None else f"gpus={gpus}",
        lease.ttl_s,
        len(evicted),
    )
    return lease


def adopt_persisted_lease(
    settings: Any,
    run_dir: Optional[str | Path],
    *,
    client: Optional[WitchgridClient] = None,
) -> Optional[WitchgridLease]:
    """Re-adopt a persisted lease after an API restart so heartbeats continue."""
    if not run_dir:
        return None
    info = load_persisted_lease_info(run_dir)
    if info is None:
        return None
    wg_client = client or _client_from_settings(settings)
    if wg_client is None:
        return None

    res_id = str(info["reservation_id"])
    node_id = str(info.get("node_id") or "")
    ttl_s = int(info.get("ttl_s") or getattr(settings, "witchgrid_lease_ttl_seconds", 300) or 300)
    try:
        wg_client.renew_reservation(res_id, ttl_s=ttl_s)
    except WitchgridError as exc:
        if exc.status_code == 404:
            logger.warning("Persisted Witchgrid lease %s already expired/released before reattach", res_id)
            return None
        logger.warning("Could not immediately renew reattached Witchgrid lease %s: %s", res_id, exc)

    lease = WitchgridLease(
        wg_client,
        res_id,
        node_id,
        ttl_s=ttl_s,
        gpus=info.get("gpus"),
        owner=str(info.get("owner") or "merlina"),
        job_id=info.get("job_id"),
    )
    lease.start_heartbeat()
    logger.info("Re-adopted Witchgrid reservation %s on %s", res_id, node_id)
    return lease


def release_persisted_lease(
    settings: Any,
    run_dir: Optional[str | Path],
    *,
    client: Optional[WitchgridClient] = None,
) -> bool:
    """Best-effort release of a persisted lease whose worker is already dead."""
    if not run_dir:
        return False
    info = load_persisted_lease_info(run_dir)
    if info is None:
        return False
    wg_client = client or _client_from_settings(settings)
    path = Path(run_dir) / LEASE_FILENAME
    try:
        if wg_client is not None:
            return wg_client.delete_reservation(str(info["reservation_id"]))
        return False
    except Exception as exc:
        logger.warning(
            "Could not release orphaned Witchgrid reservation %s: %s",
            info.get("reservation_id"),
            exc,
        )
        return False
    finally:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
