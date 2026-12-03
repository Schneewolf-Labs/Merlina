"""
Export a Tinker LoRA run out of Tinker, then free its storage there.

Tinker keeps trained weights on its servers and bills for storing them
(USD 0.10 per GB-month as of 2026-12; one Inkling-2-Mini LoRA run with a
training and a sampler checkpoint is about 5.5 GiB). :func:`export_run`:

1. lists the run's checkpoints (REST; this works even while the account is
   billing-blocked),
2. downloads its training checkpoint (``weights/final`` unless another is
   named) with tinker-cookbook and converts it to a standard PEFT adapter,
3. publishes the adapter to every destination: storage tiers as
   ``models/<name>`` (``internal`` = MinIO, ``external`` = R2) and/or a
   Hugging Face repo,
4. verifies each destination against the local files' sha256,
5. and only when every destination verified, deletes all of the run's
   checkpoints on Tinker.

A private export goes only to private tiers: never to a shared tier or the
Hub. Names that match a private marker (see
:func:`dataset_handlers.internal_store.is_private_name`) are private too.

``tinker`` and ``tinker_cookbook`` are imported lazily; tests inject fakes.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

PROVENANCE_FILE = "tinker_export.json"
DOWNLOAD_TIMEOUT_SECONDS = 3 * 3600


class TinkerExportError(RuntimeError):
    """The export stopped; nothing was deleted on Tinker."""


@dataclass
class Checkpoint:
    path: str              # tinker://<run>/<type>/<name>
    kind: str              # "training" | "sampler" | ...
    size_bytes: int
    time: str
    base_model: Optional[str] = None


@dataclass
class ExportResult:
    name: str
    run_id: str
    source: str
    base_model: str
    adapter_dir: str
    published: Dict[str, str] = field(default_factory=dict)     # destination -> uri
    deleted: List[str] = field(default_factory=list)
    freed_bytes: int = 0
    dry_run: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


# ── Tinker side ──────────────────────────────────────────────────────────────

def run_id_of(ref: str) -> str:
    """``tinker://<run>/...`` or a bare run id -> the run id."""
    ref = ref.strip()
    if ref.startswith("tinker://"):
        return ref[len("tinker://"):].split("/", 1)[0]
    if not ref or "/" in ref:
        raise TinkerExportError(f"Not a Tinker run id or tinker:// path: {ref!r}")
    return ref


def hf_base_model(base_model: str) -> str:
    """Tinker's model id without its serving suffix (``org/Model:peft:65536:free`` -> ``org/Model``)."""
    return base_model.split(":", 1)[0]


def rest_client(api_key: Optional[str] = None):
    try:
        import tinker
    except ImportError as e:
        raise TinkerExportError("Exporting from Tinker needs the SDK: pip install tinker tinker-cookbook") from e
    return tinker.RestClient(api_key=api_key) if api_key else tinker.RestClient()


def list_checkpoints(rest: Any, run_id: str) -> List[Checkpoint]:
    resp = rest.list_checkpoints(run_id).result()
    return [Checkpoint(path=c.tinker_path, kind=str(c.checkpoint_type), size_bytes=int(c.size_bytes or 0),
                       time=str(c.time), base_model=getattr(c, "base_model", None))
            for c in resp.checkpoints]


def list_runs(rest: Any, page: int = 100) -> Dict[str, List[Checkpoint]]:
    """Every checkpoint this account stores on Tinker, grouped by run id."""
    runs: Dict[str, List[Checkpoint]] = {}
    offset = 0
    while True:
        batch = rest.list_user_checkpoints(limit=page, offset=offset).result().checkpoints
        for c in batch:
            runs.setdefault(run_id_of(c.tinker_path), []).append(
                Checkpoint(path=c.tinker_path, kind=str(c.checkpoint_type), size_bytes=int(c.size_bytes or 0),
                           time=str(c.time), base_model=getattr(c, "base_model", None)))
        if len(batch) < page:
            return runs
        offset += page


def pick_source(checkpoints: Sequence[Checkpoint], ref: str) -> Checkpoint:
    """The training checkpoint to export: the one ``ref`` names, else ``weights/final``, else the newest."""
    if ref.startswith("tinker://") and ref.count("/") > 2:
        for c in checkpoints:
            if c.path == ref:
                if "/weights/" not in c.path:
                    raise TinkerExportError(f"{ref} is a {c.kind} checkpoint; only training "
                                            "checkpoints (tinker://<run>/weights/<name>) can be downloaded.")
                return c
        raise TinkerExportError(f"{ref} is not among the run's checkpoints.")
    training = [c for c in checkpoints if "/weights/" in c.path]
    if not training:
        raise TinkerExportError("The run has no training checkpoint (tinker://<run>/weights/...) to export.")
    for c in training:
        if c.path.endswith("/weights/final"):
            return c
    return max(training, key=lambda c: c.time)


def _within(seconds: float, what: str, fn: Callable[[], Any]) -> Any:
    """``fn()`` on a daemon thread, bounded: a billing-blocked account never answers training calls."""
    box: Dict[str, Any] = {}

    def run():
        try:
            box["value"] = fn()
        except BaseException as e:
            box["error"] = e

    worker = threading.Thread(target=run, name=f"tinker-export-{what}", daemon=True)
    worker.start()
    worker.join(seconds)
    if worker.is_alive():
        raise TinkerExportError(
            f"Tinker didn't finish '{what}' within {seconds:g}s. Downloading a training checkpoint "
            "starts a Tinker session; if the account is blocked for billing it never answers "
            "(https://tinker.thinkingmachines.ai/billing/balance).")
    if "error" in box:
        raise box["error"]
    return box.get("value")


def cookbook_download(tinker_path: str, output_dir: Path) -> None:
    from tinker_cookbook import weights
    weights.download(tinker_path=tinker_path, output_dir=str(output_dir))


def cookbook_convert(base_model: str, raw_dir: Path, peft_dir: Path) -> None:
    from tinker_cookbook import weights
    weights.build_lora_adapter(base_model=base_model, adapter_path=str(raw_dir), output_path=str(peft_dir))


# ── destinations ─────────────────────────────────────────────────────────────

def _digest(path: Path) -> tuple[int, str]:
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
            size += len(chunk)
    return size, h.hexdigest()


def local_files(adapter_dir: Path) -> Dict[str, tuple[int, str]]:
    """Relative path -> (size, sha256) for every file in the adapter directory."""
    return {f.relative_to(adapter_dir).as_posix(): _digest(f)
            for f in sorted(adapter_dir.rglob("*")) if f.is_file() and not f.is_symlink()}


def tier_store(tier: Any, metadata: dict):
    """The ``models/`` model store on one storage tier, with that tier's own credentials."""
    from src.remote.s3_artifacts import S3ArtifactStore
    if not tier.configured:
        raise TinkerExportError(f"Storage tier '{tier.name}' is not configured.")
    return S3ArtifactStore(tier.bucket, "models", fs=tier.fs, metadata=metadata)


def publish_tier(tier: Any, adapter_dir: Path, name: str, metadata: dict,
                 expected: Dict[str, tuple[int, str]]) -> str:
    store = tier_store(tier, metadata)
    files = [(rel, adapter_dir / rel) for rel in expected]
    store.push_files(name, files, workers=4)
    # Independent check: the committed manifest must list exactly our files.
    manifest = store._manifest(name)
    remote = {e["path"]: (e["size"], e["sha256"]) for e in manifest["files"]}
    if remote != expected:
        raise TinkerExportError(f"Tier '{tier.name}' holds different files for models/{name} than were exported.")
    return f"s3://{tier.bucket}/models/{name} ({tier.name})"


def _git_blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def publish_hf(adapter_dir: Path, repo_id: str, *, private: bool, token: Optional[str],
               expected: Dict[str, tuple[int, str]], api: Any = None) -> str:
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi(token=token)
    api.create_repo(repo_id, private=private, exist_ok=True)
    api.upload_folder(folder_path=str(adapter_dir), repo_id=repo_id,
                      commit_message="Export from Tinker (Merlina)")
    info = api.model_info(repo_id, files_metadata=True)
    siblings = {s.rfilename: s for s in info.siblings}
    for rel, (size, sha) in expected.items():
        s = siblings.get(rel)
        if s is None:
            raise TinkerExportError(f"Hugging Face repo {repo_id} is missing {rel} after upload.")
        lfs = getattr(s, "lfs", None)
        lfs_sha = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None
        ok = lfs_sha == sha if lfs_sha else getattr(s, "blob_id", None) == _git_blob_sha1(adapter_dir / rel)
        if not ok:
            raise TinkerExportError(f"Hugging Face repo {repo_id} holds a different {rel} than was exported.")
    return f"https://huggingface.co/{repo_id}"


# ── the export ───────────────────────────────────────────────────────────────

def export_run(
    ref: str,
    *,
    name: str,
    out_dir: Path,
    tiers: Sequence[Any] = (),
    hf_repo: Optional[str] = None,
    hf_private: bool = True,
    hf_token: Optional[str] = None,
    private: bool = False,
    delete: bool = True,
    dry_run: bool = False,
    rest: Any = None,
    download: Callable[[str, Path], None] = cookbook_download,
    convert: Callable[[str, Path, Path], None] = cookbook_convert,
    hf_api: Any = None,
    download_timeout: float = DOWNLOAD_TIMEOUT_SECONDS,
    log: Callable[[str], None] = logger.info,
) -> ExportResult:
    """Export one Tinker run; see the module docstring. Raises :class:`TinkerExportError`."""
    from src.model_refs import store_name
    from dataset_handlers.internal_store import is_private_name

    store_name(f"store:{name}")           # validates the name
    if not tiers and not hf_repo:
        raise TinkerExportError("No destination: name at least one storage tier or a Hugging Face repo.")
    private = private or is_private_name(name)
    if private:
        shared = [t.name for t in tiers if not t.private] + (["huggingface"] if hf_repo else [])
        if shared:
            raise TinkerExportError(f"'{name}' is private; refusing shared destinations: {', '.join(shared)}.")

    rest = rest if rest is not None else rest_client()
    run_id = run_id_of(ref)
    checkpoints = list_checkpoints(rest, run_id)
    if not checkpoints:
        raise TinkerExportError(f"Tinker has no checkpoints for run {run_id}.")
    source = pick_source(checkpoints, ref)
    base_model = source.base_model or next((c.base_model for c in checkpoints if c.base_model), None)
    if not base_model:
        raise TinkerExportError("Tinker didn't report the run's base model.")
    total = sum(c.size_bytes for c in checkpoints)
    result = ExportResult(name=name, run_id=run_id, source=source.path, base_model=base_model,
                          adapter_dir=str(Path(out_dir) / name / "peft"), dry_run=dry_run)
    log(f"Run {run_id}: {len(checkpoints)} checkpoints, {total / 2**30:.1f} GiB on Tinker; exporting {source.path}")
    if dry_run:
        result.published = {t.name: f"s3://{t.bucket}/models/{name}" for t in tiers}
        if hf_repo:
            result.published["huggingface"] = f"https://huggingface.co/{hf_repo}"
        result.deleted = [c.path for c in checkpoints] if delete else []
        result.freed_bytes = total if delete else 0
        return result

    work = Path(out_dir) / name
    raw, peft = work / "tinker", work / "peft"
    if peft.exists():
        log(f"Reusing the converted adapter in {peft}")
    else:
        if not (raw / "adapter_config.json").exists():
            if raw.exists():
                shutil.rmtree(raw)
            raw.mkdir(parents=True)
            log("Downloading from Tinker")
            _within(download_timeout, "download", lambda: download(source.path, raw))
        log("Converting to PEFT")
        convert(hf_base_model(base_model), raw, peft)
    (peft / PROVENANCE_FILE).write_text(json.dumps({
        "tinker_run": run_id, "tinker_path": source.path, "base_model": base_model,
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tinker_checkpoints": [asdict(c) for c in checkpoints],
    }, indent=1) + "\n", encoding="utf-8")
    expected = local_files(peft)
    if "adapter_config.json" not in expected:
        raise TinkerExportError(f"The converted adapter in {peft} has no adapter_config.json.")

    metadata = {"kind": "adapter", "base_model": hf_base_model(base_model), "output_name": name,
                "source": "tinker", "tinker_run": run_id}
    for tier in tiers:
        log(f"Publishing to {tier.name}")
        result.published[tier.name] = publish_tier(tier, peft, name, metadata, expected)
    if hf_repo:
        log(f"Publishing to Hugging Face {hf_repo} ({'private' if hf_private else 'public'})")
        result.published["huggingface"] = publish_hf(peft, hf_repo, private=hf_private, token=hf_token,
                                                      expected=expected, api=hf_api)

    if delete:
        # Everything verified. Re-list: the download may have left an export behind.
        for c in list_checkpoints(rest, run_id):
            rest.delete_checkpoint_from_tinker_path(c.path).result()
            result.deleted.append(c.path)
            result.freed_bytes += c.size_bytes
        left = list_checkpoints(rest, run_id)
        if left:
            raise TinkerExportError(f"Published and verified, but {len(left)} checkpoints are still on Tinker: "
                                    + ", ".join(c.path for c in left))
        log(f"Deleted {len(result.deleted)} checkpoints on Tinker ({result.freed_bytes / 2**30:.1f} GiB)")
        if raw.exists():
            shutil.rmtree(raw)
    return result
