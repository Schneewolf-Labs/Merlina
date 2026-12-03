"""merlina tinker export: Tinker -> PEFT -> tiers/Hub, verified, then deleted on Tinker.

No SDK, network or credentials: Tinker's REST client, the cookbook's
download/convert, S3 and the Hub are all fakes.
"""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import tinker_export as tx

RUN = "aaaa-1111:train:0"
BASE = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


def cp(path, kind, gib, base=BASE, time="2026-12-01 10:00:00+00:00"):
    return SimpleNamespace(tinker_path=f"tinker://{RUN}/{path}", checkpoint_type=kind,
                           size_bytes=int(gib * 2**30), time=time, base_model=base)


class _F:
    def __init__(self, v):
        self.v = v

    def result(self, timeout=None):
        return self.v


class FakeRest:
    def __init__(self, checkpoints):
        self.checkpoints = list(checkpoints)
        self.deleted = []

    def list_checkpoints(self, run_id):
        return _F(SimpleNamespace(checkpoints=[c for c in self.checkpoints if c.tinker_path.startswith(f"tinker://{run_id}/")]))

    def list_user_checkpoints(self, limit=100, offset=0):
        return _F(SimpleNamespace(checkpoints=self.checkpoints[offset:offset + limit]))

    def delete_checkpoint_from_tinker_path(self, path):
        self.deleted.append(path)
        self.checkpoints = [c for c in self.checkpoints if c.tinker_path != path]
        return _F(None)


class FakeS3:
    def __init__(self, corrupt=False):
        self.objects = {}
        self.corrupt = corrupt

    def put_file(self, local, key):
        data = Path(local).read_bytes()
        self.objects[key] = data + b"!" if self.corrupt and key.endswith(".safetensors") else data

    def info(self, key):
        return {"size": len(self.objects[key])}

    def cat_file(self, key, start=None, end=None):
        if key not in self.objects:
            raise FileNotFoundError(key)
        return self.objects[key][start:end]

    def pipe_file(self, key, data):
        self.objects[key] = data

    def get_file(self, key, local):
        Path(local).write_bytes(self.objects[key])

    def ls(self, path, detail=False):
        return sorted({k for k in self.objects if k.startswith(path.rstrip("/") + "/")})


def tier(name, private, fs=None):
    return SimpleNamespace(name=name, private=private, bucket=f"{name}-bucket", configured=True, fs=fs or FakeS3())


def fake_download(path, out):
    out.mkdir(parents=True, exist_ok=True)
    (out / "adapter_config.json").write_text(json.dumps({"r": 8, "lora_alpha": 32}))
    (out / "adapter_model.safetensors").write_bytes(b"tinker-format")


def fake_convert(base, raw, peft):
    assert base == "thinkingmachines/Inkling-2-Mini"      # serving suffix stripped
    peft.mkdir(parents=True)
    (peft / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": base}))
    (peft / "adapter_model.safetensors").write_bytes(b"peft-weights")


class FakeHub:
    def __init__(self, tamper=False):
        self.repos, self.files, self.tamper = {}, {}, tamper

    def create_repo(self, repo_id, private, exist_ok):
        self.repos[repo_id] = private

    def upload_folder(self, folder_path, repo_id, commit_message):
        for f in Path(folder_path).rglob("*"):
            if f.is_file():
                self.files[f.relative_to(folder_path).as_posix()] = f.read_bytes()

    def model_info(self, repo_id, files_metadata):
        sib = []
        for rel, data in self.files.items():
            if self.tamper and rel.endswith(".safetensors"):
                data = data + b"x"
            if rel.endswith(".safetensors"):
                sib.append(SimpleNamespace(rfilename=rel, lfs={"sha256": hashlib.sha256(data).hexdigest()}))
            else:
                blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
                sib.append(SimpleNamespace(rfilename=rel, lfs=None, blob_id=blob))
        return SimpleNamespace(siblings=sib)


def checkpoints():
    return [cp("weights/final", "training", 4.1), cp("sampler_weights/final", "sampler", 1.4),
            cp("weights/000010", "training", 4.1, time="2026-12-01 09:00:00+00:00")]


def run(tmp_path, rest=None, **kw):
    rest = rest or FakeRest(checkpoints())
    kw.setdefault("tiers", [tier("internal", True), tier("external", False)])
    result = tx.export_run(RUN, name="klecks/test", out_dir=tmp_path, rest=rest, download=fake_download,
                           convert=fake_convert, log=lambda m: None, **kw)
    return result, rest


def test_exports_verifies_then_deletes_everything(tmp_path):
    hub = FakeHub()
    result, rest = run(tmp_path, hf_repo="schneewolflabs/test", hf_api=hub)
    assert result.source == f"tinker://{RUN}/weights/final"
    assert set(result.published) == {"internal", "external", "huggingface"}
    assert hub.repos == {"schneewolflabs/test": True}                    # private unless asked
    assert len(rest.deleted) == 3 and not rest.checkpoints
    assert result.freed_bytes == int(4.1 * 2**30) * 2 + int(1.4 * 2**30)
    peft = Path(result.adapter_dir)
    prov = json.loads((peft / tx.PROVENANCE_FILE).read_text())
    assert prov["tinker_run"] == RUN and len(prov["tinker_checkpoints"]) == 3
    assert not (tmp_path / "klecks/test/tinker").exists()                 # raw download cleaned up


def test_each_tier_holds_the_exact_files(tmp_path):
    internal = tier("internal", True)
    result, _ = run(tmp_path, tiers=[internal])
    store = tx.tier_store(internal, {})
    manifest = store._manifest("klecks/test")
    assert manifest["metadata"]["source"] == "tinker"
    assert {f["path"] for f in manifest["files"]} == {"adapter_config.json", "adapter_model.safetensors",
                                                      tx.PROVENANCE_FILE}


@pytest.mark.parametrize("break_it", ["tier", "hub"])
def test_failed_verification_deletes_nothing(tmp_path, break_it):
    tiers = [tier("internal", True, FakeS3(corrupt=break_it == "tier"))]
    rest = FakeRest(checkpoints())
    with pytest.raises(Exception):
        run(tmp_path, rest=rest, tiers=tiers, hf_repo="o/r", hf_api=FakeHub(tamper=break_it == "hub"))
    assert rest.deleted == [] and len(rest.checkpoints) == 3


def test_private_refuses_shared_destinations_before_touching_tinker(tmp_path):
    rest = FakeRest(checkpoints())
    with pytest.raises(tx.TinkerExportError, match="external"):
        run(tmp_path, rest=rest, private=True)
    with pytest.raises(tx.TinkerExportError, match="huggingface"):
        run(tmp_path, rest=rest, tiers=[tier("internal", True)], private=True, hf_repo="o/r")
    result, _ = run(tmp_path, rest=rest, tiers=[tier("internal", True)], private=True)
    assert set(result.published) == {"internal"}


def test_private_name_is_private(tmp_path):
    with pytest.raises(tx.TinkerExportError, match="private"):
        tx.export_run(RUN, name="vps-incident-ir", out_dir=tmp_path, tiers=[tier("external", False)],
                      rest=FakeRest(checkpoints()), download=fake_download, convert=fake_convert)


def test_keep_on_tinker_and_dry_run(tmp_path):
    result, rest = run(tmp_path, delete=False)
    assert rest.deleted == [] and result.published
    result, rest = run(tmp_path / "dry", dry_run=True)
    assert rest.deleted == [] and result.dry_run and len(result.deleted) == 3
    assert not (tmp_path / "dry").exists()


def test_named_checkpoint_and_sampler_refusal(tmp_path):
    rest = FakeRest(checkpoints())
    result = tx.export_run(f"tinker://{RUN}/weights/000010", name="x", out_dir=tmp_path, tiers=[tier("internal", True)],
                           rest=rest, download=fake_download, convert=fake_convert, delete=False)
    assert result.source.endswith("/weights/000010")
    with pytest.raises(tx.TinkerExportError, match="sampler"):
        tx.export_run(f"tinker://{RUN}/sampler_weights/final", name="x", out_dir=tmp_path,
                      tiers=[tier("internal", True)], rest=rest, download=fake_download, convert=fake_convert)


def test_newest_training_checkpoint_without_final(tmp_path):
    rest = FakeRest([cp("weights/000010", "training", 1, time="2026-12-01 09:00"),
                     cp("weights/000020", "training", 1, time="2026-12-01 10:00")])
    result, _ = run(tmp_path, rest=rest, delete=False)
    assert result.source.endswith("/weights/000020")


def test_hung_download_fails_without_deleting(tmp_path):
    import threading
    never = threading.Event()
    rest = FakeRest(checkpoints())
    with pytest.raises(tx.TinkerExportError, match="billing"):
        tx.export_run(RUN, name="x", out_dir=tmp_path, tiers=[tier("internal", True)], rest=rest,
                      download=lambda p, o: never.wait(), convert=fake_convert, download_timeout=0.2)
    assert rest.deleted == []


def test_needs_a_destination_and_a_valid_ref(tmp_path):
    with pytest.raises(tx.TinkerExportError, match="destination"):
        tx.export_run(RUN, name="x", out_dir=tmp_path, rest=FakeRest([]))
    with pytest.raises(tx.TinkerExportError):
        tx.run_id_of("not/a/run")
    assert tx.run_id_of(f"tinker://{RUN}/weights/final") == RUN


def test_list_runs_pages_and_groups():
    other = SimpleNamespace(tinker_path="tinker://bbbb:train:0/weights/final", checkpoint_type="training",
                            size_bytes=5, time="t", base_model=BASE)
    runs = tx.list_runs(FakeRest(checkpoints() + [other]), page=2)
    assert {k: len(v) for k, v in runs.items()} == {RUN: 3, "bbbb:train:0": 1}
