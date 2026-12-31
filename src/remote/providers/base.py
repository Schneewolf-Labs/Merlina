"""
Compute provider abstraction.

A provider knows how to rent machines: create one from an
:class:`~src.remote.spec.InstanceSpec`, report its status, expose an HTTP
proxy URL to reach the worker on it, and tear it down. Stages never talk
to provider APIs directly — they go through this interface, which is what
lets a plan split stages across providers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional

from ..spec import GpuOffer, InstanceSpec, RemoteInstance


class ProviderError(RuntimeError):
    """A compute provider API call failed."""


class ProvisionRejected(ProviderError):
    """The provider definitively refused a create: nothing was provisioned.

    Raise only when the response proves no instance exists (e.g. a 4xx, or an
    explicit error body without an instance id such as "no capacity").
    Timeouts and unparseable responses stay plain ProviderError: ambiguous.
    """


class ComputeProvider(ABC):
    name: str = "abstract"

    @abstractmethod
    def provision(self, spec: InstanceSpec) -> RemoteInstance:
        """Create an instance. Returns immediately; poll with get_instance()."""

    @abstractmethod
    def get_instance(self, instance_id: str) -> RemoteInstance:
        """Fetch current status of an instance."""

    @abstractmethod
    def terminate(self, instance_id: str) -> None:
        """Destroy an instance. Must be idempotent — safe on already-gone ids."""

    def list_instances(self) -> List[RemoteInstance]:
        """Complete account inventory, including each instance's raw name.

        Unsupported inventory is an error, never an empty successful scan.
        """
        raise ProviderError(f"Provider {self.name} does not support inventory reconciliation")

    @abstractmethod
    def list_gpu_offers(self) -> List[GpuOffer]:
        """List rentable GPU types with pricing."""

    @abstractmethod
    def proxy_url(self, instance: RemoteInstance, port: int) -> Optional[str]:
        """Public HTTPS URL that reaches ``port`` on the instance, if any."""


# Settings attribute holding each provider's credential/endpoint.
_API_KEY_SETTINGS = {
    "runpod": "runpod_api_key",
    "tinker": "tinker_api_key",
    "witchgrid": "witchgrid_url",
}


def provider_api_key(settings, name: str) -> Optional[str]:
    """The configured credential/endpoint for provider ``name`` (``None`` when unset)."""
    attr = _API_KEY_SETTINGS.get(name)
    return getattr(settings, attr, None) if attr else None


def get_provider(
    name: str,
    *,
    api_key: Optional[str] = None,
    settings=None,
) -> ComputeProvider:
    """Factory for providers by name."""
    if name == "runpod":
        from .runpod import RunPodProvider
        if not api_key:
            raise ProviderError(
                "RunPod provider requires an API key — set RUNPOD_API_KEY in .env "
                "(create one at https://www.runpod.io/console/user/settings)."
            )
        return RunPodProvider(api_key)
    if name == "tinker":
        # No key needed to construct: dry-run planning works without one. The
        # live path checks for TINKER_API_KEY before any API call.
        from .tinker import TinkerProvider
        return TinkerProvider(api_key)
    if name == "witchgrid":
        from .witchgrid import WitchgridProvider
        cfg = settings
        if cfg is None:
            from config import settings as _default_settings
            cfg = _default_settings
        base_url = api_key or getattr(cfg, "witchgrid_url", None)
        if not base_url:
            raise ProviderError(
                "Witchgrid provider requires WITCHGRID_URL in .env "
                "(e.g. http://witchgrid.lan:8765)."
            )
        return WitchgridProvider(
            base_url,
            token=getattr(cfg, "witchgrid_token", None),
            worker_profile=getattr(cfg, "witchgrid_worker_profile", "merlina-worker"),
            evict_on_train=bool(getattr(cfg, "witchgrid_evict_on_train", True)),
            lease_whole_node=bool(getattr(cfg, "witchgrid_lease_whole_node", True)),
            lease_ttl_seconds=int(getattr(cfg, "witchgrid_lease_ttl_seconds", 300) or 300),
            bootstrap_token=getattr(cfg, "witchgrid_worker_bootstrap_token", None),
        )
    raise ProviderError(
        f"Unknown compute provider: {name!r} (supported: runpod, tinker, witchgrid)"
    )
