"""Run provenance capture for Merlina training jobs.

Records the exact runtime environment — Merlina version and git commit,
Grimoire version and git commit (important when installed editable), Python
version, and key ML package versions — onto each job's ``metrics["provenance"]``
and as ``merlina_provenance.json`` inside saved model/adapter directories.

Pure stdlib (no torch/transformers imports), safe to call on every runner path,
and never fatal if git or package metadata is unavailable.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import logging
import platform
import subprocess
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent

# Packages whose version is relevant to reproducing a training run.
# Checked via importlib.metadata only — never imported.
_TRACKED_PACKAGES = (
    "torch",
    "transformers",
    "peft",
    "accelerate",
    "bitsandbytes",
    "datasets",
    "tinker",
    "tml-renderers",
    "kessel-merge",
)


@lru_cache(maxsize=8)
def _git_info(directory: str) -> Optional[Dict[str, Any]]:
    """Return ``{"commit": <short-sha>, "dirty": <bool>}`` for a git repo, or None."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        ).stdout.strip()
        if not sha:
            return None
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        dirty = bool(status.returncode == 0 and status.stdout.strip())
        return {"commit": sha, "dirty": dirty}
    except Exception:
        return None


def _package_version(dist_name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(dist_name)
    except Exception:
        return None


def _module_git_info(module_name: str) -> Optional[Dict[str, Any]]:
    """Find git commit info for an editable-installed Python package, if any."""
    try:
        spec = importlib.util.find_spec(module_name)
        if spec is None or not spec.origin:
            return None
        origin_dir = str(Path(spec.origin).resolve().parent)
        return _git_info(origin_dir)
    except Exception:
        return None


def collect_provenance(*, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build a JSON-serializable provenance dict for the current runtime."""
    merlina_version: Optional[str] = None
    try:
        from version import __version__ as _v
        merlina_version = str(_v)
    except Exception:
        merlina_version = _package_version("merlina")

    merlina_git = _git_info(str(_REPO_ROOT))
    grimoire_version = _package_version("grimoire-rl")
    grimoire_git = _module_git_info("grimoire")

    packages: Dict[str, str] = {}
    for pkg in _TRACKED_PACKAGES:
        ver = _package_version(pkg)
        if ver:
            packages[pkg] = ver

    prov: Dict[str, Any] = {
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "merlina_version": merlina_version,
        "merlina_commit": merlina_git["commit"] if merlina_git else None,
        "merlina_dirty": merlina_git["dirty"] if merlina_git else None,
        "grimoire_version": grimoire_version,
        "grimoire_commit": grimoire_git["commit"] if grimoire_git else None,
        "grimoire_dirty": grimoire_git["dirty"] if grimoire_git else None,
        "python_version": platform.python_version(),
        "packages": packages,
    }
    if extra:
        prov.update(extra)
    return prov


def record_job_provenance(
    job_manager: Any,
    job_id: str,
    provenance: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Merge ``provenance`` into ``job.metrics["provenance"]`` without clobbering other keys."""
    prov = provenance if provenance is not None else collect_provenance()
    if job_manager is None:
        return prov
    try:
        job = job_manager.get_job(job_id)
        metrics = dict(job.metrics or {}) if job and getattr(job, "metrics", None) else {}
        metrics["provenance"] = prov
        job_manager.update_job(job_id, metrics=metrics)
    except Exception:
        logger.warning("Could not record provenance for job %s", job_id, exc_info=True)
    return prov


def write_provenance(output_dir: str | Path, provenance: Dict[str, Any]) -> Optional[Path]:
    """Persist ``merlina_provenance.json`` into a saved model/adapter directory."""
    try:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        target = out / "merlina_provenance.json"
        target.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return target
    except Exception:
        logger.warning("Could not write merlina_provenance.json to %s", output_dir, exc_info=True)
        return None
