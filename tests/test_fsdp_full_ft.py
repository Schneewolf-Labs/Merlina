"""Tests for FSDP multi-GPU support, full fine-tuning remote flow, freeze_modules, and weight overlays."""

import json
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from merlina import RemoteComputeConfig, TrainingConfig
from src.model_families import build_model_load_kwargs
from src.remote.inputs import metadata_config, restore_remote_inputs, stage_remote_inputs
from src.remote.orchestrator import _stage_payload
from src.remote.plan import build_remote_plan
from src.remote.sizing import estimate_disk_gb
from src.remote.spec import GpuOffer, ModelSpecs, SizingDecision, StagePlan
from src.training_runner import _write_fsdp_accelerate_config
from src.utils import apply_weight_overlay, build_grimoire_config, copy_aux_tokenizer_files


class _MemoryArtifactStore:
    kind = "s3"

    def __init__(self):
        self.dirs = {}

    def describe(self):
        return {"kind": "s3", "bucket": "test-bucket", "prefix": "runs/test"}

    def push_dir(self, local_dir: Path, name: str):
        local_dir = Path(local_dir)
        self.dirs[name] = {
            p.name: p.read_bytes() for p in local_dir.iterdir() if p.is_file()
        }

    def pull_dir(self, name: str, dest: Path):
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        for fname, content in self.dirs[name].items():
            (dest / fname).write_bytes(content)


class _FakeTensor:
    """Minimal tensor double compatible with Merlina's mocked-torch pytest environment."""

    def __init__(self, shape, device_type="cpu", dtype="bf16", value=0.0):
        self.shape = tuple(shape)
        self.device = MagicMock(type=device_type)
        self.dtype = dtype
        self.value = value
        self.copied = None

        class _Data:
            def __init__(self, outer):
                self._outer = outer

            def copy_(self, src):
                self._outer.copied = src

        self.data = _Data(self)

    def to(self, device=None, dtype=None):
        return _FakeTensor(
            self.shape,
            device_type=getattr(device, "type", self.device.type),
            dtype=dtype or self.dtype,
            value=self.value,
        )


class TestConfigAndUtils:
    def test_training_config_accepts_fsdp_freeze_and_overlay(self):
        cfg = TrainingConfig(
            output_name="full-ft-test",
            use_lora=False,
            multi_gpu_strategy="fsdp",
            fsdp_transformer_layer_cls="Qwen3DecoderLayer",
            freeze_modules=["vision_tower", "embed_tokens", "lm_head"],
            weight_overlay="/tmp/overlay.safetensors",
        )
        assert cfg.multi_gpu_strategy == "fsdp"
        assert cfg.fsdp_transformer_layer_cls == "Qwen3DecoderLayer"
        assert cfg.freeze_modules == ["vision_tower", "embed_tokens", "lm_head"]
        assert cfg.weight_overlay == "/tmp/overlay.safetensors"

    def test_build_grimoire_config_guards_freeze_modules(self):
        @dataclass
        class OldGrimoireConfig:
            output_dir: str = "./out"

        with pytest.raises(RuntimeError, match="freeze_modules"):
            build_grimoire_config(
                OldGrimoireConfig,
                output_dir="./out",
                freeze_modules=["embed_tokens"],
            )

        # Disabled (None) is dropped quietly for backward compatibility
        obj = build_grimoire_config(OldGrimoireConfig, output_dir="./out", freeze_modules=None)
        assert obj.output_dir == "./out"

    def test_build_model_load_kwargs_fsdp_device_map_none(self):
        kwargs = build_model_load_kwargs(
            attn_implementation="sdpa",
            device_map=None,
            torch_dtype="bf16",
        )
        assert "device_map" not in kwargs
        assert kwargs["low_cpu_mem_usage"] is True
        assert kwargs["dtype"] == "bf16"

    def test_apply_weight_overlay_patches_and_skips_meta(self, tmp_path):
        import sys
        import types

        overlay_path = tmp_path / "overlay.safetensors"
        overlay_path.write_bytes(b"fake-safetensors")

        def _fake_safetensors(return_value):
            st_mod = types.ModuleType("safetensors")
            st_torch = types.ModuleType("safetensors.torch")
            st_torch.load_file = MagicMock(return_value=return_value)
            st_mod.torch = st_torch
            return {"safetensors": st_mod, "safetensors.torch": st_torch}

        lm_head_w = _FakeTensor((6, 4), device_type="cpu")
        other_w = _FakeTensor((4, 4), device_type="cpu")
        model = MagicMock()
        model.named_parameters.return_value = [("lm_head.weight", lm_head_w), ("other.weight", other_w)]
        model.named_buffers.return_value = []

        patch_t = _FakeTensor((6, 4), device_type="cpu", value=7.5)
        with patch.dict(sys.modules, _fake_safetensors({"lm_head.weight": patch_t})):
            n = apply_weight_overlay(model, str(overlay_path))
        assert n == 1
        assert lm_head_w.copied is not None
        assert lm_head_w.copied.value == 7.5

        # Meta tensors (non-rank-0 under FSDP cpu_ram_efficient_loading) are skipped cleanly
        meta_w = _FakeTensor((6, 4), device_type="meta")
        meta_model = MagicMock()
        meta_model.named_parameters.return_value = [("lm_head.weight", meta_w)]
        meta_model.named_buffers.return_value = []
        with patch.dict(sys.modules, _fake_safetensors({"lm_head.weight": patch_t})):
            assert apply_weight_overlay(meta_model, str(overlay_path)) == 0
        assert meta_w.copied is None

        # Shape mismatch raises clearly
        bad_t = _FakeTensor((2, 2), device_type="cpu")
        with patch.dict(sys.modules, _fake_safetensors({"lm_head.weight": bad_t})):
            with pytest.raises(ValueError, match="shape mismatch"):
                apply_weight_overlay(model, str(overlay_path))

    def test_copy_aux_tokenizer_files(self, tmp_path):
        src = tmp_path / "base_model"
        (src / "tokenizer-compat").mkdir(parents=True)
        (src / "tokenizer-compat" / "chat_template.jinja").write_text("{{ messages }}")
        (src / "preprocessor_config.json").write_text('{"size": 224}')
        (src / "processing_qwen4.py").write_text("# processor")
        dst = tmp_path / "saved_model"
        dst.mkdir()
        # Existing files must not be overwritten
        (dst / "preprocessor_config.json").write_text('{"size": 512}')

        copy_aux_tokenizer_files(str(src), str(dst))
        assert (dst / "tokenizer-compat" / "chat_template.jinja").read_text() == "{{ messages }}"
        assert (dst / "processing_qwen4.py").read_text() == "# processor"
        assert (dst / "preprocessor_config.json").read_text() == '{"size": 512}'

    def test_copy_aux_tokenizer_files_hf_fallback(self, tmp_path):
        import types
        cached_empty = tmp_path / "cached_empty"
        cached_empty.mkdir()
        fetched = tmp_path / "fetched"
        (fetched / "tokenizer-compat").mkdir(parents=True)
        (fetched / "tokenizer-compat" / "chat_template.jinja").write_text("jinja")
        (fetched / "processor_config.json").write_text("{}")
        dst = tmp_path / "out"
        dst.mkdir()

        calls = []

        def fake_snapshot(repo_id, allow_patterns=None, local_files_only=False):
            calls.append((repo_id, local_files_only))
            return str(cached_empty if local_files_only else fetched)

        fake_hf = types.ModuleType("huggingface_hub")
        fake_hf.snapshot_download = fake_snapshot
        with patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
            copy_aux_tokenizer_files("Qwen/Qwen4-35B-A3B", str(dst))

        assert calls == [("Qwen/Qwen4-35B-A3B", True), ("Qwen/Qwen4-35B-A3B", False)]
        assert (dst / "tokenizer-compat" / "chat_template.jinja").read_text() == "jinja"
        assert (dst / "processor_config.json").read_text() == "{}"

    def test_cleanup_hf_model_cache_after_full_ft(self, tmp_path):
        from src.remote.worker_entry import _cleanup_hf_model_cache_after_full_ft

        hub = tmp_path / "hub"
        model_dir = hub / "models--Qwen--Qwen4-35B-A3B" / "blobs"
        model_dir.mkdir(parents=True)
        (model_dir / "shard.bin").write_bytes(b"x" * 1024)
        ds_dir = hub / "datasets--schneewolflabs--test"
        ds_dir.mkdir(parents=True)
        (ds_dir / "data.parquet").write_bytes(b"y" * 128)

        reclaimed = _cleanup_hf_model_cache_after_full_ft(hf_home=tmp_path)
        assert reclaimed == 1024
        assert not (hub / "models--Qwen--Qwen4-35B-A3B").exists()
        assert ds_dir.exists()

    def test_worker_push_dir_to_hub_honors_hf_namespace(self, tmp_path):
        import types
        from src.remote.worker_entry import _push_dir_to_hub

        calls = {}

        class _FakeRepoUrl:
            def __init__(self, repo_id):
                self.repo_id = repo_id

        class _FakeHfApi:
            def __init__(self, token=None):
                calls["token"] = token

            def create_repo(self, repo_id, private=True, exist_ok=True):
                calls["create_repo"] = (repo_id, private, exist_ok)
                return _FakeRepoUrl(repo_id if "/" in repo_id else f"user/{repo_id}")

            def upload_folder(self, folder_path, repo_id, commit_message=""):
                calls["upload_folder"] = (folder_path, repo_id)

        fake_hf = types.ModuleType("huggingface_hub")
        fake_hf.HfApi = _FakeHfApi

        out_dir = tmp_path / "model"
        out_dir.mkdir()
        with patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
            full_id = _push_dir_to_hub(
                out_dir,
                {
                    "output_name": "Kintsugi-v2-Base-35B-A3B-s1",
                    "hf_namespace": "schneewolflabs",
                    "hf_hub_private": True,
                    "hf_token": "tok_test",
                },
            )
        assert full_id == "schneewolflabs/Kintsugi-v2-Base-35B-A3B-s1"
        assert calls["create_repo"] == ("schneewolflabs/Kintsugi-v2-Base-35B-A3B-s1", True, True)
        assert calls["upload_folder"] == (str(out_dir), "schneewolflabs/Kintsugi-v2-Base-35B-A3B-s1")

        # Bare name with no hf_namespace still resolves to create_repo's returned owner/repo
        calls.clear()
        with patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
            full_id2 = _push_dir_to_hub(
                out_dir,
                {"output_name": "bare-model", "hf_hub_private": True, "hf_token": "tok_test"},
            )
        assert full_id2 == "user/bare-model"
        assert calls["upload_folder"] == (str(out_dir), "user/bare-model")

    def test_write_fsdp_accelerate_config_valid_yaml(self, tmp_path):
        p_auto = _write_fsdp_accelerate_config(str(tmp_path), num_gpus=4, mixed_precision="bf16")
        loaded = yaml.safe_load(Path(p_auto).read_text())
        assert loaded["distributed_type"] == "FSDP"
        assert loaded["num_processes"] == 4
        assert loaded["mixed_precision"] == "bf16"
        assert loaded["fsdp_config"]["fsdp_sharding_strategy"] == "FULL_SHARD"
        assert loaded["fsdp_config"]["fsdp_backward_prefetch"] == "BACKWARD_PRE"
        assert loaded["fsdp_config"]["fsdp_forward_prefetch"] is True
        assert loaded["fsdp_config"]["fsdp_state_dict_type"] == "FULL_STATE_DICT"
        assert loaded["fsdp_config"]["fsdp_use_orig_params"] is True
        assert loaded["fsdp_config"]["fsdp_cpu_ram_efficient_loading"] is True
        assert loaded["fsdp_config"]["fsdp_sync_module_states"] is True
        assert "fsdp_transformer_layer_cls_to_wrap" not in loaded["fsdp_config"]

        p_cls = _write_fsdp_accelerate_config(
            str(tmp_path),
            num_gpus=2,
            mixed_precision="bf16",
            transformer_layer_cls="Qwen4MoeTextDecoderLayer",
        )
        loaded_cls = yaml.safe_load(Path(p_cls).read_text())
        assert loaded_cls["fsdp_config"]["fsdp_transformer_layer_cls_to_wrap"] == "Qwen4MoeTextDecoderLayer"


class TestRemoteFullFTAndFSDP:
    def test_sizing_decision_maps_fsdp_strategy(self):
        d = SizingDecision(
            gpu_type_id="H100",
            gpu_count=4,
            cloud_type="secure",
            vram_required_gb=250.0,
            disk_required_gb=200.0,
            est_cost_per_hr=12.0,
            parallelism="fsdp",
        )
        assert d.multi_gpu_strategy == "fsdp"

    def test_estimate_disk_gb_full_finetune_larger_than_lora(self):
        specs = ModelSpecs(model_id="test/35b", total_params_b=35.0)
        lora_disk = estimate_disk_gb(specs, full_finetune=False)
        ft_disk = estimate_disk_gb(specs, full_finetune=True)
        assert ft_disk > lora_disk + 60.0

    def test_build_remote_plan_full_ft_uses_fsdp_and_skips_merge(self):
        specs = ModelSpecs(
            model_id="test/35b",
            total_params_b=35.0,
            hidden_size=4096,
            num_layers=40,
            num_attention_heads=32,
            num_key_value_heads=8,
            intermediate_size=11008,
            vocab_size=150000,
        )
        offers = [
            GpuOffer(
                gpu_type_id="NVIDIA H100 NVL",
                display_name="H100 NVL",
                vram_gb=94.0,
                price_per_hr_secure=3.19,
                max_gpu_count=8,
                available=True,
            )
        ]
        cfg = TrainingConfig(
            base_model="test/35b",
            output_name="org/full-ft-model",
            use_lora=False,
            use_4bit=False,
            optimizer_type="adafactor",
            gradient_checkpointing=True,
            push_to_hub=True,
            remote=RemoteComputeConfig(enabled=True, gpu_type_id="NVIDIA H100 NVL", gpu_count=4),
        )
        plan = build_remote_plan(cfg, offers=offers, model_specs=specs, job_id="job-ft-1")
        assert [s.name for s in plan.stages] == ["train"]
        train_stage = plan.stage("train")
        assert train_stage.sizing.parallelism == "fsdp"
        assert train_stage.sizing.multi_gpu_strategy == "fsdp"
        assert train_stage.artifacts_out == []
        assert any("LoRA merge stage skipped" in w for w in plan.warnings)

        # When push_to_hub=False and publish_to_store=False, emits ["model"] artifact
        cfg_local = cfg.model_copy(update={"push_to_hub": False, "publish_to_store": False})
        plan_local = build_remote_plan(cfg_local, offers=offers, model_specs=specs, job_id="job-ft-2")
        assert plan_local.stage("train").artifacts_out == ["model"]

    def test_stage_payload_sets_direct_push_for_full_ft(self):
        cfg = TrainingConfig(
            output_name="org/full-ft-model",
            use_lora=False,
            push_to_hub=True,
        )
        stage = StagePlan(name="train", target="remote", artifacts_out=[])
        store = _MemoryArtifactStore()
        payload = _stage_payload("job-1", stage, cfg, store, multi_gpu_strategy="fsdp")
        assert payload["direct_push_to_hub"] is True
        assert payload["config"]["push_to_hub"] is False
        assert payload["config"]["multi_gpu_strategy"] == "fsdp"
        assert payload["artifacts_out"] == []

    def test_weight_overlay_staged_and_restored(self, tmp_path, monkeypatch):
        overlay = tmp_path / "patch.safetensors"
        overlay.write_bytes(b"SAFETENSORS_TEST_BYTES_1234567890")

        from config import settings
        monkeypatch.setattr(settings, "remote_local_data_roots", str(tmp_path))

        store = _MemoryArtifactStore()
        cfg = {
            "base_model": "test/model",
            "weight_overlay": str(overlay),
            "dataset": {"source": {"source_type": "huggingface", "repo_id": "org/ds"}},
        }
        assert "weight_overlay" not in metadata_config(cfg)

        staged = stage_remote_inputs(cfg, {}, store)
        assert staged["weight_overlay"].startswith("artifact://overlay-")

        restored = restore_remote_inputs(staged, store, tmp_path / "worker")
        restored_path = Path(restored["weight_overlay"])
        assert restored_path.is_file()
        assert restored_path.read_bytes() == overlay.read_bytes()

    def test_worker_entry_dispatches_fsdp_and_direct_pushes_hub(self, tmp_path):
        from src.remote.worker_entry import WorkerState, _run_train_with_inputs

        out_dir = Path("./models/org/full-ft-smoke")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text(json.dumps({"model_type": "qwen3"}))

        try:
            job_mgr = MagicMock()
            job_mgr.get_job.return_value = MagicMock(status="completed", error=None)
            state = WorkerState("job-fsdp", "train")
            cfg_dict = TrainingConfig(
                output_name="org/full-ft-smoke",
                use_lora=False,
                multi_gpu_strategy="fsdp",
                hf_token="hf_dummy",
            ).model_dump()
            payload = {
                "job_id": "job-fsdp",
                "stage": "train",
                "config": cfg_dict,
                "artifact_store": {"kind": "s3", "bucket": "b", "prefix": "p"},
                "artifacts_out": [],
                "direct_push_to_hub": True,
            }
            fake_api = MagicMock()
            with patch("src.training_runner._get_distributed_gpu_count", return_value=2), \
                 patch("src.training_runner.run_training_distributed") as mock_dist, \
                 patch("huggingface_hub.HfApi", return_value=fake_api):
                _run_train_with_inputs(payload, cfg_dict, job_mgr, state)

            mock_dist.assert_called_once()
            fake_api.create_repo.assert_called_once_with(
                "org/full-ft-smoke", private=True, exist_ok=True
            )
            fake_api.upload_folder.assert_called_once()
            assert "hub:org/full-ft-smoke" in state.snapshot()["artifacts"]
        finally:
            import shutil
            shutil.rmtree(Path("./models/org"), ignore_errors=True)

    def test_check_remote_compatible_validates_weight_overlay(self, tmp_path, monkeypatch):
        from config import settings
        from src.remote.plan import check_remote_compatible

        monkeypatch.setattr(settings, "remote_local_data_roots", str(tmp_path))
        monkeypatch.setattr(settings, "artifact_store", "external")
        monkeypatch.setattr(settings, "storage_external_endpoint", "https://s3.example.test")
        monkeypatch.setattr(settings, "storage_external_bucket", "bucket")
        monkeypatch.setattr(settings, "storage_external_access_key", "ak")
        monkeypatch.setattr(settings, "storage_external_secret_key", "sk")

        bad_ext = tmp_path / "overlay.bin"
        bad_ext.write_bytes(b"123")
        cfg_bad = TrainingConfig(
            base_model="org/model",
            output_name="out",
            weight_overlay=str(bad_ext),
        )
        problems = check_remote_compatible(cfg_bad)
        assert any(".safetensors" in p for p in problems)

        missing = tmp_path / "missing.safetensors"
        cfg_missing = TrainingConfig(
            base_model="org/model",
            output_name="out",
            weight_overlay=str(missing),
        )
        problems = check_remote_compatible(cfg_missing)
        assert problems

        good = tmp_path / "overlay.safetensors"
        good.write_bytes(b"123")
        cfg_good = TrainingConfig(
            base_model="org/model",
            output_name="out",
            weight_overlay=str(good),
        )
        assert check_remote_compatible(cfg_good) == []

    def test_fsdp_cpu_offload_helpers(self, tmp_path):
        import types
        from src.train_worker import (
            _cleanup_offload_files,
            _configure_fsdp_cpu_offload_plugin,
            _matches_freeze_patterns,
        )

        # Freeze pattern matching (substring + glob)
        assert _matches_freeze_patterns(
            "model.layers.1.ple.ple_embedding.ngram_embedding.weight",
            ["ple_embedding", "lm_head"],
        )
        assert _matches_freeze_patterns(
            "model.layers.1.ple.ple_embedding.ngram_embedding.weight",
            ["*ngram_embedding*"],
        )
        assert not _matches_freeze_patterns(
            "model.layers.1.mlp.gate.weight",
            ["ple_embedding", "lm_head"],
        )

        # Plugin configuration preserves ignored_modules and guards param_init_fn
        protected_mod = MagicMock()
        protected_mod.modules.return_value = [protected_mod]
        other_mod = MagicMock()
        called_with = []

        plugin = MagicMock()
        plugin.ignored_modules = []
        plugin.param_init_fn = lambda m: (called_with.append(m) or m)

        fake_accel = MagicMock()
        fake_accel.state.fsdp_plugin = plugin
        fake_accel_mod = types.ModuleType("accelerate")
        fake_accel_mod.Accelerator = MagicMock(return_value=fake_accel)

        with patch.dict(sys.modules, {"accelerate": fake_accel_mod}):
            ret = _configure_fsdp_cpu_offload_plugin(
                [protected_mod],
                mixed_precision="bf16",
                gradient_accumulation_steps=1,
            )

        assert ret is plugin
        assert protected_mod in plugin.ignored_modules
        assert plugin.param_init_fn(protected_mod) is protected_mod
        assert called_with == []
        assert plugin.param_init_fn(other_mod) is other_mod
        assert called_with == [other_mod]

        # Cleanup removes offload files only on rank 0
        f1 = tmp_path / "offload_0.bin"
        f1.write_bytes(b"1234")
        files = [str(f1)]
        _cleanup_offload_files(files, is_main=False)
        assert f1.exists()
        _cleanup_offload_files(files, is_main=True)
        assert not f1.exists()
        assert files == []

    def test_build_fsdp_meta_skeleton_keeps_params_on_meta_and_ties_weights(self):
        from contextlib import contextmanager
        from types import SimpleNamespace
        from src.train_worker import _build_fsdp_meta_skeleton

        events = []

        @contextmanager
        def fake_init_empty_weights():
            events.append("enter_empty")
            yield
            events.append("exit_empty")

        fp32_mod = MagicMock()
        bf16_mod = MagicMock()
        fake_model = MagicMock()
        fake_model.tie_weights.side_effect = lambda: events.append("tie_weights")
        fake_model._get_dtype_plan.return_value = {"router": "float32"}
        fake_model.named_modules.return_value = [
            ("model.layers.0.router", fp32_mod),
            ("model.layers.0.mlp", bf16_mod),
        ]

        fake_auto_cls = MagicMock()
        fake_auto_cls.from_config.side_effect = lambda cfg, **kw: (
            events.append(("from_config", kw)),
            fake_model,
        )[1]

        plain_cfg = SimpleNamespace(model_type="qwen3")
        with patch("src.train_worker.AutoConfig") as mock_ac, \
             patch("accelerate.init_empty_weights", fake_init_empty_weights):
            mock_ac.from_pretrained.return_value = plain_cfg
            m = _build_fsdp_meta_skeleton(
                fake_auto_cls,
                "org/model",
                torch_dtype="bfloat16",
                attn_implementation="sdpa",
            )

        assert m is fake_model
        # tie_weights must run AFTER exiting init_empty_weights so tied params share identity
        assert events == [
            "enter_empty",
            ("from_config", {"dtype": "bfloat16", "attn_implementation": "sdpa", "trust_remote_code": True}),
            "exit_empty",
            "tie_weights",
        ]
        fp32_mod.to.assert_called_once()
        bf16_mod.to.assert_not_called()

        # Native pre-quantized checkpoints must fall back to from_pretrained
        quant_cfg = SimpleNamespace(model_type="deepseek", quantization_config={"quant_method": "fp8"})
        with patch("src.train_worker.AutoConfig") as mock_ac:
            mock_ac.from_pretrained.return_value = quant_cfg
            assert _build_fsdp_meta_skeleton(
                fake_auto_cls,
                "org/fp8-model",
                torch_dtype="bfloat16",
                attn_implementation="sdpa",
            ) is None






def test_patch_transformers_moe_device_strategies_handles_torch28_props(monkeypatch):
    """MoE CUDA/ROCm strategy must not crash when CudaDeviceProperties lacks memory_clock_rate."""
    import sys
    import src.utils as utils_mod
    from src.utils import patch_transformers_moe_device_strategies

    fake_moe = types.ModuleType("transformers.integrations.moe")
    fake_moe._cuda_strategy = lambda _dev: (_ for _ in ()).throw(AttributeError("memory_clock_rate"))
    fake_moe._rocm_strategy = lambda _dev: (_ for _ in ()).throw(AttributeError("memory_clock_rate"))
    fake_moe._DEVICE_STRATEGIES = {
        "cuda": fake_moe._cuda_strategy,
        "rocm": fake_moe._rocm_strategy,
    }
    fake_integrations = types.ModuleType("transformers.integrations")
    fake_integrations.__path__ = []
    fake_integrations.moe = fake_moe
    fake_transformers = types.ModuleType("transformers")
    fake_transformers.__path__ = []
    fake_transformers.integrations = fake_integrations
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "transformers.integrations", fake_integrations)
    monkeypatch.setitem(sys.modules, "transformers.integrations.moe", fake_moe)

    assert patch_transformers_moe_device_strategies() is True

    fake_props = types.SimpleNamespace(name="H200", total_memory=140 * 1024**3)
    monkeypatch.setattr(utils_mod.torch.cuda, "get_device_properties", lambda _dev: fake_props)
    monkeypatch.setattr(utils_mod.torch.cuda, "get_device_capability", lambda _dev: (9, 0))
    bw, native = fake_moe._DEVICE_STRATEGIES["cuda"](utils_mod.torch.device("cuda:0"))
    assert bw == 0.0
    assert native is True

    rbw, rnative = fake_moe._DEVICE_STRATEGIES["rocm"](utils_mod.torch.device("cuda:0"))
    assert rbw == 0.0
    assert rnative is False


def test_worker_monitor_includes_worker_log_tail_on_unexpected_exit(tmp_path):
    """Unexpected worker exit should include trailing lines from worker.log in job.error."""
    from types import SimpleNamespace
    from src.worker_monitor import _finalize

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    progress_file = str(run_dir / "progress.jsonl")
    (run_dir / "worker.log").write_text("line 1\nNCCL WARN timeout\nRuntimeError: boom\n")

    job_mgr = MagicMock()
    job_mgr.get_job.return_value = SimpleNamespace(status="training")

    _finalize("job-1", 1234, progress_file, job_mgr, None, 143, False)

    job_mgr.update_job.assert_called_once()
    err = job_mgr.update_job.call_args.kwargs["error"]
    assert "exit code 143" in err
    assert "NCCL WARN timeout" in err
    assert "RuntimeError: boom" in err


def test_configure_cuda_sdpa_backends_disables_cudnn_on_sm90_and_sm100(monkeypatch):
    """cuDNN SDPA should be disabled on SM90+/Hopper/Blackwell unless opted back in."""
    import src.utils as utils_mod

    calls = []
    monkeypatch.delenv("MERLINA_ENABLE_CUDNN_SDP", raising=False)
    # Swap in a whole fake torch: patching attributes on the suite-wide MagicMock
    # torch isn't undone cleanly on Python < 3.13 and breaks later tests.
    capability = [None]
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            get_device_capability=lambda: capability[0],
        ),
        backends=types.SimpleNamespace(
            cuda=types.SimpleNamespace(enable_cudnn_sdp=calls.append),
            cudnn=types.SimpleNamespace(version=lambda: 91900),
        ),
    )
    monkeypatch.setattr(utils_mod, "torch", fake_torch)

    # Hopper SM90 -> disabled
    capability[0] = (9, 0)
    assert utils_mod.configure_cuda_sdpa_backends() is True
    assert calls == [False]

    # Blackwell SM100 -> disabled
    calls.clear()
    capability[0] = (10, 0)
    assert utils_mod.configure_cuda_sdpa_backends() is True
    assert calls == [False]

    # Ampere SM86 -> untouched
    calls.clear()
    capability[0] = (8, 6)
    assert utils_mod.configure_cuda_sdpa_backends() is False
    assert calls == []

    # Explicit opt-in override -> untouched
    calls.clear()
    monkeypatch.setenv("MERLINA_ENABLE_CUDNN_SDP", "1")
    capability[0] = (9, 0)
    assert utils_mod.configure_cuda_sdpa_backends() is False
    assert calls == []


def test_nonfinite_loss_guard_aborts_after_consecutive_nans(monkeypatch):
    """NonFiniteLossGuard should reset on finite steps and raise after N consecutive NaNs."""
    from src.trainer_metrics import NonFiniteLossGuard

    guard = NonFiniteLossGuard(max_consecutive=2)
    guard.check(1, 1.2)
    guard.check(2, float("nan"))
    assert guard.consecutive == 1
    guard.check(3, 0.9)
    assert guard.consecutive == 0
    guard.check(4, float("inf"))
    assert guard.consecutive == 1
    with pytest.raises(RuntimeError, match="non-finite loss.*2 consecutive"):
        guard.check(5, float("nan"))

    # Disabled when max_consecutive == 0
    disabled = NonFiniteLossGuard(max_consecutive=0)
    disabled.check(1, float("nan"))
    disabled.check(2, float("nan"))
    disabled.check(3, float("nan"))

    # Env var default override
    monkeypatch.setenv("MERLINA_MAX_NONFINITE_STEPS", "3")
    env_guard = NonFiniteLossGuard()
    assert env_guard.max_consecutive == 3


