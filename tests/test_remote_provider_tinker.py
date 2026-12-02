"""
Tests for the Tinker provider (src/remote/providers/tinker.py) and its wiring.

The `tinker` SDK is never imported for real: live-path tests install a fake
module in sys.modules, and every other test asserts the SDK is not touched.
No network, no API key, no GPU.

Run standalone: python -m pytest tests/test_remote_provider_tinker.py
"""

import sys
import types as pytypes
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import merlina
from src.remote.providers import ProviderError, get_provider
from src.remote.providers import tinker as tk


def make_config(**overrides):
    base = {
        "base_model": "Qwen/Qwen3.5-9B",
        "output_name": "tinker-test",
        "training_mode": "sft",
        "use_4bit": False,
        "dataset": {
            "source": {"source_type": "huggingface", "repo_id": "org/data", "split": "train"},
            "format": {"format_type": "chatml"},
        },
        "remote": {"enabled": True, "provider": "tinker"},
    }
    base.update(overrides)
    return merlina.TrainingConfig(**base)


def live_settings(live=False, key="tk-test-only"):
    return SimpleNamespace(tinker_live_enabled=live, tinker_api_key=key)


class ExplodingSDK(pytypes.ModuleType):
    """Stands in for `tinker` where it must never be used."""

    def __getattr__(self, name):
        raise AssertionError(f"tinker SDK touched ({name}) on a path that must not call it")


@pytest.fixture
def no_sdk(monkeypatch):
    monkeypatch.setitem(sys.modules, "tinker", ExplodingSDK("tinker"))


class CharTokenizer:
    """One token per character: lengths are easy to reason about."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


ROWS = [
    {"prompt": "ab", "chosen": "cde", "rejected": "fg"},
    {"prompt": "hij", "chosen": "k", "rejected": "lm"},
    {"prompt": "no", "chosen": "pq", "rejected": "r"},
]


class FakeJobs:
    def __init__(self):
        self.updates, self.metrics_rows = [], []
        self.stop = False

    def update_job(self, job_id, **fields):
        self.updates.append(fields)

    def add_metric(self, job_id, **kw):
        self.metrics_rows.append(kw)

    def get_job(self, job_id):
        return SimpleNamespace(stop_requested=self.stop)

    def last(self, key):
        for u in reversed(self.updates):
            if key in u:
                return u[key]
        return None


# ---------------------------------------------------------------- config / factory

class TestWiring:
    def test_remote_config_accepts_tinker(self):
        assert make_config().remote.provider == "tinker"

    def test_factory_needs_no_key_for_planning(self):
        prov = get_provider("tinker", api_key=None)
        assert isinstance(prov, tk.TinkerProvider)

    def test_unknown_provider_lists_tinker(self):
        with pytest.raises(ProviderError, match="tinker"):
            get_provider("vastai")

    def test_instance_contract_raises_clearly(self):
        prov = tk.TinkerProvider("k")
        for call in (lambda: prov.provision(None), lambda: prov.get_instance("x"),
                     lambda: prov.terminate("x"), prov.list_gpu_offers, prov.list_instances,
                     lambda: prov.proxy_url(None, 8000)):
            with pytest.raises(ProviderError):
                call()

    def test_settings_default_live_off(self):
        from config import Settings
        assert Settings.model_fields["tinker_live_enabled"].default is False
        assert Settings.model_fields["tinker_api_key"].default is None

    def test_provider_api_key_helper(self):
        from src.remote.providers import provider_api_key
        s = SimpleNamespace(runpod_api_key="rp", tinker_api_key="tk")
        assert provider_api_key(s, "runpod") == "rp"
        assert provider_api_key(s, "tinker") == "tk"
        assert provider_api_key(s, "nope") is None

    def test_training_callback_routes_tinker(self, monkeypatch):
        calls = []
        monkeypatch.setattr(tk, "run_training_tinker", lambda *a, **k: calls.append(a))
        import src.remote.orchestrator as orch
        monkeypatch.setattr(orch, "run_training_remote",
                            lambda *a, **k: pytest.fail("RunPod path used for a Tinker job"))
        merlina._make_training_callback(None)("job_tk", make_config().model_dump())
        assert calls and calls[0][0] == "job_tk"

    def test_runpod_still_routes_to_orchestrator(self, monkeypatch):
        calls = []
        import src.remote.orchestrator as orch
        monkeypatch.setattr(orch, "run_training_remote", lambda *a, **k: calls.append(a))
        monkeypatch.setattr(tk, "run_training_tinker",
                            lambda *a, **k: pytest.fail("Tinker path used for a RunPod job"))
        merlina._make_training_callback(None)("job_rp", make_config(remote={"enabled": True}).model_dump())
        assert calls


# ---------------------------------------------------------------- mode rejection

class TestModeRejection:
    @pytest.mark.parametrize("mode", ["orpo", "simpo", "cpo", "ipo", "kto"])
    def test_unsupported_modes_rejected(self, mode, no_sdk):
        with pytest.raises(tk.TinkerUnsupportedConfig, match=f"'{mode}' is not supported on Tinker"):
            tk.build_tinker_plan(make_config(training_mode=mode), settings=live_settings())

    def test_4bit_rejected(self, no_sdk):
        with pytest.raises(tk.TinkerUnsupportedConfig, match="use_4bit"):
            tk.build_tinker_plan(make_config(use_4bit=True), settings=live_settings())

    def test_full_finetune_rejected(self, no_sdk):
        with pytest.raises(tk.TinkerUnsupportedConfig, match="Full fine-tuning"):
            tk.build_tinker_plan(make_config(use_lora=False), settings=live_settings())

    def test_vlm_mode_rejected(self):
        assert tk.check_tinker_compatible(make_config(training_mode="vlm_stage1"))

    @pytest.mark.parametrize("mode", ["sft", "dpo", "SFT"])
    def test_supported_modes_pass(self, mode):
        assert tk.check_tinker_compatible(make_config(training_mode=mode)) == []

    def test_job_with_unsupported_mode_fails_without_sdk(self, no_sdk):
        jobs = FakeJobs()
        tk.run_training_tinker("j", make_config(training_mode="orpo"), jobs,
                               settings=live_settings(live=True),
                               tokenizer_loader=lambda c: pytest.fail("tokenizer loaded"),
                               rows_loader=lambda *a: pytest.fail("dataset loaded"))
        assert jobs.last("status") == "failed"
        assert "not supported on Tinker" in jobs.last("error")

    def test_preflight_reports_mode_and_4bit(self, monkeypatch):
        from config import settings
        from src.preflight_checks import PreflightValidator
        monkeypatch.setattr(settings, "tinker_live_enabled", False, raising=False)
        v = PreflightValidator()
        v._check_tinker_config(make_config(training_mode="kto", use_4bit=True), settings, {})
        assert any("'kto' is not supported" in e for e in v.errors)
        assert any("use_4bit" in e for e in v.errors)
        assert any("live runs are disabled" in w for w in v.warnings)

    def test_preflight_live_without_key_is_error(self):
        from src.preflight_checks import PreflightValidator
        v = PreflightValidator()
        v._check_tinker_config(make_config(), live_settings(live=True, key=None), {})
        assert any("TINKER_API_KEY" in e for e in v.errors)

    def test_preflight_skips_runpod_requirements(self, monkeypatch):
        from config import settings
        from src.preflight_checks import PreflightValidator
        monkeypatch.setattr(settings, "runpod_api_key", None, raising=False)
        v = PreflightValidator()
        v._check_remote_config(make_config())
        assert not any("RUNPOD_API_KEY" in e for e in v.errors)
        assert not any("artifact" in e.lower() for e in v.errors)


# ---------------------------------------------------------------- plan / dry run

class TestPlan:
    def test_estimate_from_max_samples(self, no_sdk):
        cfg = make_config(num_epochs=2, batch_size=2, gradient_accumulation_steps=4, max_length=1024,
                          dataset={**make_config().dataset.model_dump(), "max_samples": 100})
        plan = tk.build_tinker_plan(cfg, settings=live_settings())
        assert plan.live_enabled is False
        assert plan.examples_per_step == 8
        assert plan.steps_per_epoch == 13 and plan.total_steps == 26
        assert plan.train_tokens == 100 * 1024 * 2 and not plan.tokens_exact
        price = tk.TINKER_PRICES_PER_MTOK["qwen3.5-9b"]["train"]
        assert plan.est_cost_usd == pytest.approx(plan.train_tokens * price / 1e6, abs=1e-6)
        assert plan.est_cost_usd_upper == plan.est_cost_usd
        assert any("forward_backward(cross_entropy) x 26" in c for c in plan.api_calls)

    def test_unknown_size_and_price(self, no_sdk):
        plan = tk.build_tinker_plan(make_config(base_model="org/never-heard-of-it"),
                                    settings=live_settings())
        assert plan.total_steps is None and plan.est_cost_usd is None and plan.pricing is None
        assert any("No Tinker list price" in w for w in plan.warnings)
        assert any("Dataset size unknown" in w for w in plan.warnings)

    def test_dpo_plan_with_exact_stats(self, no_sdk):
        cfg = make_config(training_mode="dpo", beta=0.2, gradient_accumulation_steps=1, num_epochs=1)
        _, stats = tk.tokenize_rows(ROWS, CharTokenizer(), "dpo", max_length=512)
        plan = tk.build_tinker_plan(cfg, settings=live_settings(), dataset_stats=stats)
        assert plan.tokens_exact and plan.num_examples == 3 and plan.total_steps == 3
        assert plan.optimizer["dpo_beta"] == 0.2
        assert plan.reference_prefill_tokens == stats.reference_tokens > 0
        assert plan.est_cost_usd_upper > plan.est_cost_usd       # custom-loss extra forward pass
        assert any("forward_backward_custom" in c for c in plan.api_calls)
        assert any("compute_logprobs x 6" in c for c in plan.api_calls)

    def test_lora_mapping(self, no_sdk):
        plan = tk.build_tinker_plan(make_config(lora_r=16, target_modules=["q_proj", "v_proj"],
                                                modules_to_save=["embed_tokens"]),
                                    settings=live_settings())
        assert plan.lora == {"rank": 16, "train_attn": True, "train_mlp": False, "train_unembed": False}
        assert any("widened" in w for w in plan.warnings)
        assert any("embed_tokens" in w for w in plan.warnings)

    def test_plan_is_json_safe(self, no_sdk):
        import json
        json.dumps(tk.build_tinker_plan(make_config(), settings=live_settings()).to_dict())

    def test_plan_endpoint_never_calls_sdk(self, no_sdk, monkeypatch):
        from fastapi.testclient import TestClient
        monkeypatch.setattr(merlina.settings, "tinker_live_enabled", True, raising=False)
        monkeypatch.setattr(merlina.settings, "tinker_api_key", "tk-test-only", raising=False)
        resp = TestClient(merlina.app).post("/remote/plan", json=make_config(training_mode="dpo").model_dump())
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["provider"] == "tinker" and body["training_mode"] == "dpo"

    def test_plan_endpoint_rejects_orpo(self, no_sdk):
        from fastapi.testclient import TestClient
        resp = TestClient(merlina.app).post("/remote/plan", json=make_config(training_mode="orpo").model_dump())
        assert resp.status_code == 400 and "not supported on Tinker" in resp.json()["detail"]

    def test_lr_schedule(self):
        assert tk.learning_rate_at(0, 10, 1.0, 2, "cosine") == pytest.approx(0.5)
        assert tk.learning_rate_at(2, 10, 1.0, 2, "cosine") == pytest.approx(1.0)
        assert tk.learning_rate_at(10, 10, 1.0, 2, "linear") == pytest.approx(0.0)
        assert tk.learning_rate_at(7, 10, 1.0, 0, "constant") == 1.0


# ---------------------------------------------------------------- tokenization

class TestTokenization:
    def test_sft_weights_mask_prompt(self):
        seq, truncated = tk.build_sequence([1, 2, 3], [4, 5], max_length=10)
        assert not truncated
        assert seq.model_input == [1, 2, 3, 4] and seq.targets == [2, 3, 4, 5]
        assert seq.weights == [0.0, 0.0, 1.0, 1.0]

    def test_truncation_keeps_prompt_end_and_caps_completion(self):
        seq, truncated = tk.build_sequence(list(range(10)), list(range(100, 110)), max_length=8)
        assert truncated and len(seq.tokens) == 8
        assert seq.tokens == [6, 7, 8, 9, 100, 101, 102, 103]

    def test_rows_skip_empty(self):
        rows = ROWS + [{"prompt": "x", "chosen": "", "rejected": "y"}]
        ex, stats = tk.tokenize_rows(rows, CharTokenizer(), "sft", 512)
        assert stats.num_examples == 3 and stats.skipped_rows == 1
        assert stats.train_tokens_per_epoch == sum(len(e.weights) for e in ex)

    def test_reference_sum_aligns_targets(self):
        # position 0 has no logprob; logprobs[1:] align with weights
        assert tk.reference_logprob_sum([None, -1.0, -2.0, -3.0], [0.0, 1.0, 1.0]) == -5.0


# ---------------------------------------------------------------- live gate

class TestLiveGate:
    def test_service_client_refuses_when_disabled(self, no_sdk):
        prov = tk.TinkerProvider("k", settings=live_settings(live=False))
        with pytest.raises(tk.TinkerLiveDisabled, match="TINKER_LIVE_ENABLED"):
            prov.service_client()

    def test_service_client_refuses_without_key(self, no_sdk):
        prov = tk.TinkerProvider(None, settings=live_settings(live=True, key=None))
        with pytest.raises(ProviderError, match="TINKER_API_KEY"):
            prov.service_client()

    def test_missing_sdk_is_clear(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "tinker", None)      # import raises ImportError
        prov = tk.TinkerProvider("k", settings=live_settings(live=True))
        with pytest.raises(ProviderError, match="pip install tinker"):
            prov.service_client()

    def test_dry_run_job_records_exact_plan_without_sdk(self, no_sdk):
        jobs = FakeJobs()
        tk.run_training_tinker("j", make_config(gradient_accumulation_steps=2), jobs,
                               settings=live_settings(live=False),
                               tokenizer_loader=lambda c: CharTokenizer(),
                               rows_loader=lambda c, u, t: ROWS)
        assert jobs.last("status") == "stopped"
        assert "Dry run only" in jobs.last("error")
        plan = jobs.last("metrics")["tinker_plan"]
        assert plan["tokens_exact"] and plan["num_examples"] == 3 and plan["total_steps"] == 4

    def test_dry_run_survives_tokenizer_failure(self, no_sdk):
        def boom(_):
            raise OSError("no tokenizer for you")
        jobs = FakeJobs()
        tk.run_training_tinker("j", make_config(), jobs, settings=live_settings(live=False),
                               tokenizer_loader=boom)
        assert jobs.last("status") == "stopped"
        plan = jobs.last("metrics")["tinker_plan"]
        assert not plan["tokens_exact"]
        assert any("no tokenizer for you" in w for w in plan["warnings"])


# ---------------------------------------------------------------- live path, fake SDK

class _Future:
    def __init__(self, value):
        self.value = value

    def result(self):
        return self.value


class FakeTrainingClient:
    def __init__(self, log):
        self.log = log

    def get_tokenizer(self):
        return CharTokenizer()

    def forward_backward(self, data, loss_fn):
        self.log.append(("forward_backward", len(data), loss_fn))
        return _Future(SimpleNamespace(metrics={"loss:sum": 2.0}))

    def forward_backward_custom(self, data, loss_fn):
        self.log.append(("forward_backward_custom", len(data)))
        return _Future(SimpleNamespace(metrics={"dpo_loss": 0.69, "accuracy": 0.5}))

    def optim_step(self, adam):
        self.log.append(("optim_step", adam.learning_rate))
        return _Future(None)

    def save_weights_and_get_sampling_client(self, name=None):
        self.log.append(("reference", name))
        log = self.log

        class Ref:
            def compute_logprobs(self, model_input):
                log.append(("compute_logprobs",))
                return _Future([None] + [-0.5] * (len(model_input.tokens) - 1))
        return _Future(Ref())

    def save_state(self, name):
        self.log.append(("save_state", name))
        return _Future(SimpleNamespace(path=f"tinker://run/weights/{name}"))

    def save_weights_for_sampler(self, name):
        self.log.append(("save_weights_for_sampler", name))
        return _Future(SimpleNamespace(path=f"tinker://run/sampler_weights/{name}"))


def make_fake_sdk(log):
    mod = pytypes.ModuleType("tinker")

    class ServiceClient:
        def __init__(self, api_key=None, **kw):
            log.append(("ServiceClient", api_key))

        def get_server_capabilities(self):
            return SimpleNamespace(supported_models=[SimpleNamespace(model_name="Qwen/Qwen3.5-9B")])

        def create_lora_training_client(self, **kw):
            log.append(("create_lora_training_client", kw))
            return _Future(FakeTrainingClient(log))

    class ModelInput:
        def __init__(self, tokens):
            self.tokens = tokens

        @classmethod
        def from_ints(cls, tokens):
            return cls(list(tokens))

    mod.ServiceClient = ServiceClient
    mod.types = SimpleNamespace(
        ModelInput=ModelInput,
        Datum=lambda model_input, loss_fn_inputs: SimpleNamespace(model_input=model_input,
                                                                  loss_fn_inputs=loss_fn_inputs),
        AdamParams=lambda **kw: SimpleNamespace(**kw),
    )
    return mod


class TestLivePathWithFakeSDK:
    def _run(self, monkeypatch, cfg, stop=False):
        log = []
        monkeypatch.setitem(sys.modules, "tinker", make_fake_sdk(log))
        jobs = FakeJobs()
        jobs.stop = stop
        tk.run_training_tinker("j", cfg, jobs, settings=live_settings(live=True),
                               rows_loader=lambda c, u, t: ROWS,
                               tokenizer_loader=lambda c: pytest.fail("HF tokenizer used on live path"))
        return log, jobs

    def test_sft(self, monkeypatch):
        log, jobs = self._run(monkeypatch, make_config(gradient_accumulation_steps=2, num_epochs=2,
                                                       lora_r=8))
        assert ("ServiceClient", "tk-test-only") in log
        create = next(e for e in log if e[0] == "create_lora_training_client")[1]
        assert create["base_model"] == "Qwen/Qwen3.5-9B" and create["rank"] == 8
        fbs = [e for e in log if e[0] == "forward_backward"]
        assert len(fbs) == 4 and all(e[2] == "cross_entropy" for e in fbs)
        assert len([e for e in log if e[0] == "optim_step"]) == 4
        assert jobs.last("status") == "completed", jobs.updates
        assert jobs.last("metrics")["tinker"]["sampler_weights_path"].startswith("tinker://")
        assert len(jobs.metrics_rows) == 4 and jobs.metrics_rows[0]["loss"] is not None

    def test_dpo_reference_scored_once_across_epochs(self, monkeypatch):
        log, jobs = self._run(monkeypatch, make_config(training_mode="dpo", gradient_accumulation_steps=2,
                                                       num_epochs=2))
        assert jobs.last("status") == "completed", jobs.updates
        assert len([e for e in log if e[0] == "reference"]) == 1
        assert len([e for e in log if e[0] == "compute_logprobs"]) == 6   # 3 pairs, cached for epoch 2
        customs = [e for e in log if e[0] == "forward_backward_custom"]
        assert len(customs) == 4 and customs[0][1] == 4                     # 2 pairs interleaved
        assert not [e for e in log if e[0] == "forward_backward"]

    def test_stop_saves_state(self, monkeypatch):
        log, jobs = self._run(monkeypatch, make_config(), stop=True)
        assert jobs.last("status") == "stopped"
        assert ("save_state", "tinker-test") in log
        assert not [e for e in log if e[0] in ("forward_backward", "save_weights_for_sampler")]

    def test_unhosted_model_fails(self, monkeypatch):
        log, jobs = self._run(monkeypatch, make_config(base_model="org/not-hosted"))
        assert jobs.last("status") == "failed" and "does not host" in jobs.last("error")
        assert not [e for e in log if e[0] == "create_lora_training_client"]


class TestDpoLossMath:
    def test_loss_matches_reference_formula(self):
        torch = pytest.importorskip("torch")
        if not hasattr(torch, "dot") or type(torch).__name__ == "MagicMock":
            pytest.skip("real torch not available")
        import math
        fn = tk.make_dpo_loss_fn([[1.0, 1.0], [1.0, 1.0]], [-2.0, -2.0], beta=0.5)
        loss, m = fn(None, [torch.tensor([-0.5, -0.5]), torch.tensor([-1.5, -1.5])])
        # chosen ratio = -1 - -2 = 1; rejected = -3 - -2 = -1; logits = 0.5 * 2 = 1
        assert float(loss) == pytest.approx(math.log1p(math.exp(-1.0)), rel=1e-5)
        assert m["accuracy"] == 1.0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
