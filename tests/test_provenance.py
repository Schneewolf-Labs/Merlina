"""Tests for run provenance capture and post-merge untied-embedding verification."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from src.gguf_exporter import _verify_merged_embeddings
from src.job_manager import JobManager
from src.provenance import (
    collect_provenance,
    record_job_provenance,
    write_provenance,
)
from src.remote.providers import tinker as tk


class TestCollectProvenance:
    def test_returns_json_serializable_fields(self):
        prov = collect_provenance(extra={"runner": "local_sync"})
        encoded = json.dumps(prov)
        decoded = json.loads(encoded)

        assert decoded["runner"] == "local_sync"
        assert decoded["merlina_version"]
        assert decoded["python_version"] == (
            f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        )
        assert isinstance(decoded["packages"], dict)
        assert "recorded_at" in decoded
        assert "merlina_commit" in decoded
        assert "grimoire_version" in decoded
        assert "grimoire_commit" in decoded

    def test_extra_fields_do_not_mutate_cached_git_info(self):
        first = collect_provenance(extra={"runner": "a"})
        second = collect_provenance(extra={"runner": "b"})
        assert first["runner"] == "a"
        assert second["runner"] == "b"
        assert first["merlina_commit"] == second["merlina_commit"]


class TestRecordAndWriteProvenance:
    def test_record_job_provenance_merges_without_clobbering(self, tmp_path):
        jm = JobManager(db_path=str(tmp_path / "jobs.db"))
        jm.create_job("job-prov-1", config={"base_model": "test/model"})
        jm.update_job("job-prov-1", metrics={"store_publish": {"status": "ok"}})

        prov = record_job_provenance(
            jm, "job-prov-1", {"runner": "local_worker", "merlina_commit": "abc1234"}
        )
        assert prov["runner"] == "local_worker"

        job = jm.get_job("job-prov-1")
        assert job is not None
        assert job.metrics["store_publish"] == {"status": "ok"}
        assert job.metrics["provenance"]["runner"] == "local_worker"
        assert job.metrics["provenance"]["merlina_commit"] == "abc1234"

    def test_record_job_provenance_handles_none_manager(self):
        prov = record_job_provenance(None, "job-none", {"runner": "local_sync"})
        assert prov == {"runner": "local_sync"}

    def test_write_provenance_creates_json_file(self, tmp_path):
        out_dir = tmp_path / "models" / "my-run"
        prov = {"runner": "local_sync", "merlina_version": "3.0.1", "grimoire_commit": "2707f98"}

        target = write_provenance(out_dir, prov)
        assert target == out_dir / "merlina_provenance.json"
        assert target.exists()

        loaded = json.loads(target.read_text(encoding="utf-8"))
        assert loaded == prov

    def test_tinker_dry_run_records_provenance_in_job_metrics(self, tmp_path, monkeypatch):
        import merlina

        jm = JobManager(db_path=str(tmp_path / "jobs.db"))
        cfg = merlina.TrainingConfig(
            base_model="Qwen/Qwen3.5-9B",
            output_name="tinker-prov-test",
            training_mode="sft",
            use_4bit=False,
            dataset={
                "source": {"source_type": "huggingface", "repo_id": "org/data", "split": "train"},
                "format": {"format_type": "chatml"},
            },
            remote={"enabled": True, "provider": "tinker"},
        )
        jm.create_job("job-tinker-prov", config=cfg.model_dump())

        class _CharTok:
            def encode(self, text, add_special_tokens=False):
                return [ord(c) for c in text]

        provider = tk.TinkerProvider(
            settings=SimpleNamespace(
                tinker_live_enabled=False, tinker_api_key="tk-test", tinker_max_cost_usd=None
            )
        )
        tk.run_training_tinker(
            "job-tinker-prov",
            cfg,
            jm,
            event_loop=None,
            provider=provider,
            tokenizer_loader=lambda *_a, **_kw: _CharTok(),
            rows_loader=lambda *_a, **_kw: [{"prompt": "hi", "chosen": "ok"}],
        )

        job = jm.get_job("job-tinker-prov")
        assert job is not None
        assert job.metrics is not None
        assert "tinker_plan" in job.metrics
        assert job.metrics["provenance"]["runner"] == "tinker"
        assert job.metrics["provenance"]["merlina_version"]


class _StubTensor(torch.Tensor):
    """Minimal tensor double compatible with conftest.py's mocked torch.Tensor."""

    def __init__(self, data, shape=(3, 4)):
        self._data = tuple(data)
        self.shape = shape

    def detach(self):
        return self


class TestVerifyMergedEmbeddings:
    @staticmethod
    def _fake_model(*, tie_word_embeddings, in_weight, out_weight):
        return SimpleNamespace(
            config=SimpleNamespace(tie_word_embeddings=tie_word_embeddings),
            get_input_embeddings=lambda: SimpleNamespace(weight=in_weight),
            get_output_embeddings=lambda: SimpleNamespace(weight=out_weight),
        )

    def test_raises_when_untied_base_has_byte_identical_weights(self, monkeypatch):
        monkeypatch.setattr(torch, "equal", lambda a, b: a._data == b._data, raising=False)
        model = self._fake_model(
            tie_word_embeddings=False,
            in_weight=_StubTensor([1, 2, 3]),
            out_weight=_StubTensor([1, 2, 3]),
        )
        with pytest.raises(RuntimeError, match="tie_word_embeddings=False"):
            _verify_merged_embeddings(model)

    def test_allows_distinct_weights_when_untied(self, monkeypatch):
        monkeypatch.setattr(torch, "equal", lambda a, b: a._data == b._data, raising=False)
        model = self._fake_model(
            tie_word_embeddings=False,
            in_weight=_StubTensor([1, 2, 3]),
            out_weight=_StubTensor([1, 2, 4]),
        )
        _verify_merged_embeddings(model)

    def test_allows_identical_weights_when_tied(self, monkeypatch):
        monkeypatch.setattr(torch, "equal", lambda a, b: a._data == b._data, raising=False)
        w = _StubTensor([1, 2, 3])
        model = self._fake_model(
            tie_word_embeddings=True,
            in_weight=w,
            out_weight=w,
        )
        _verify_merged_embeddings(model)

    def test_skips_cleanly_on_non_tensor_mocks(self):
        model = self._fake_model(
            tie_word_embeddings=False,
            in_weight="not-a-tensor",
            out_weight="not-a-tensor",
        )
        _verify_merged_embeddings(model)

    def test_real_torch_tensors_in_clean_subprocess(self):
        """Verify against real torch.Tensor when PyTorch is installed (conftest mocks torch)."""
        repo_root = str(Path(__file__).resolve().parent.parent)
        script = (
            "import sys\n"
            "try:\n"
            "    import torch\n"
            "except ImportError:\n"
            "    sys.exit(42)\n"
            "from types import SimpleNamespace\n"
            "from src.gguf_exporter import _verify_merged_embeddings\n"
            "w = torch.arange(12, dtype=torch.float32).reshape(3, 4)\n"
            "bad = SimpleNamespace(\n"
            "    config=SimpleNamespace(tie_word_embeddings=False),\n"
            "    get_input_embeddings=lambda: SimpleNamespace(weight=w.clone()),\n"
            "    get_output_embeddings=lambda: SimpleNamespace(weight=w.clone()),\n"
            ")\n"
            "try:\n"
            "    _verify_merged_embeddings(bad)\n"
            "except RuntimeError as e:\n"
            "    assert 'tie_word_embeddings=False' in str(e)\n"
            "else:\n"
            "    raise AssertionError('expected RuntimeError for identical untied tensors')\n"
            "good = SimpleNamespace(\n"
            "    config=SimpleNamespace(tie_word_embeddings=False),\n"
            "    get_input_embeddings=lambda: SimpleNamespace(weight=w.clone()),\n"
            "    get_output_embeddings=lambda: SimpleNamespace(weight=w.clone() + 1.0),\n"
            ")\n"
            "_verify_merged_embeddings(good)\n"
        )
        res = subprocess.run(
            [sys.executable, "-c", script],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if res.returncode == 42:
            pytest.skip("PyTorch not installed in this environment")
        assert res.returncode == 0, f"subprocess failed:\nstdout={res.stdout}\nstderr={res.stderr}"
