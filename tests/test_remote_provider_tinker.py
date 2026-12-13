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


def live_settings(live=False, key="tk-test-only", cap=None):
    return SimpleNamespace(tinker_live_enabled=live, tinker_api_key=key, tinker_max_cost_usd=cap)


def job_with_cap(cap, **overrides):
    return make_config(remote={"enabled": True, "provider": "tinker", "max_cost_usd": cap}, **overrides)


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
        # The headline includes the custom-loss extra forward pass, like the cap check and the guard.
        price = tk.lookup_price(cfg.base_model)
        expected = tk.step_cost_usd(price, stats.train_tokens_per_epoch, stats.reference_tokens, True)
        assert plan.est_cost_usd == plan.est_cost_usd_upper == pytest.approx(expected, abs=1e-6)
        plain = (stats.train_tokens_per_epoch * price["train"]
                 + stats.reference_tokens * price["prefill"]) / 1e6
        assert plan.est_cost_usd > plain
        assert any("forward_backward_custom" in c for c in plan.api_calls)
        assert any("compute_logprobs x 6" in c for c in plan.api_calls)

    def test_lora_mapping(self, no_sdk):
        plan = tk.build_tinker_plan(make_config(lora_r=16, target_modules=["q_proj", "v_proj"],
                                                modules_to_save=["embed_tokens"]),
                                    settings=live_settings())
        reason = plan.lora.pop("train_unembed_reason")
        assert plan.lora == {"rank": 16, "train_attn": True, "train_mlp": False, "train_unembed": False}
        assert reason.startswith("off:") and "'lm_head'" in reason and "all-linear" in reason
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

    def test_reference_sum_tolerates_none_at_unweighted_positions(self):
        assert tk.reference_logprob_sum([None, None, -2.0], [0.0, 1.0]) == -2.0

    def test_reference_sum_raises_on_none_at_weighted_position(self):
        with pytest.raises(ProviderError, match="missing at target position 2"):
            tk.reference_logprob_sum([None, -1.0, None, -3.0], [0.0, 1.0, 1.0])

    def test_reference_sum_raises_when_logprobs_too_short(self):
        with pytest.raises(ProviderError, match="misaligned"):
            tk.reference_logprob_sum([None, -1.0], [1.0, 1.0])

    def test_none_reference_logprob_fails_the_dpo_job(self, monkeypatch):
        # A misaligned reference must fail the run, not train on skewed rewards.
        log = []
        sdk = make_fake_sdk(log)
        monkeypatch.setitem(sys.modules, "tinker", sdk)
        monkeypatch.setattr(FakeTrainingClient, "save_weights_and_get_sampling_client",
                            lambda self, name=None: _Future(SimpleNamespace(
                                compute_logprobs=lambda mi: _Future([None] * len(mi.tokens)))))
        jobs = FakeJobs()
        tk.run_training_tinker("j", make_config(training_mode="dpo"), jobs,
                               settings=live_settings(live=True, cap=100.0),
                               tokenizer_loader=lambda c: CharTokenizer(),
                               rows_loader=lambda c, u, t: ROWS)
        assert jobs.last("status") == "failed" and "Reference logprob missing" in jobs.last("error")
        assert not [e for e in log if e[0] == "forward_backward_custom"]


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

    def save_state(self, name, ttl_seconds=None):
        entry = ("save_state", name) if ttl_seconds is None else ("save_state", name, ttl_seconds)
        self.log.append(entry)
        return _Future(SimpleNamespace(path=f"tinker://run/weights/{name}"))

    def save_weights_for_sampler(self, name, ttl_seconds=None):
        entry = (
            ("save_weights_for_sampler", name)
            if ttl_seconds is None
            else ("save_weights_for_sampler", name, ttl_seconds)
        )
        self.log.append(entry)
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


def run_live(monkeypatch, cfg, *, cap=100.0, stop=False, hf_tokenizer=None):
    """Run a live job against the fake SDK; returns (sdk call log, FakeJobs)."""
    log = []
    monkeypatch.setitem(sys.modules, "tinker", make_fake_sdk(log))
    jobs = FakeJobs()
    jobs.stop = stop
    tk.run_training_tinker("j", cfg, jobs, settings=live_settings(live=True, cap=cap),
                           rows_loader=lambda c, u, t: ROWS,
                           tokenizer_loader=lambda c: hf_tokenizer or CharTokenizer())
    return log, jobs


class TestLivePathWithFakeSDK:
    def _run(self, monkeypatch, cfg, stop=False):
        return run_live(monkeypatch, cfg, stop=stop)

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
        # Priced (so the cost check passes) but not in the fake server's model list.
        log, jobs = self._run(monkeypatch, make_config(base_model="Qwen/Qwen3-8B"))
        assert jobs.last("status") == "failed" and "does not host" in jobs.last("error")
        assert not [e for e in log if e[0] == "create_lora_training_client"]

    def test_completed_run_records_estimated_spend(self, monkeypatch):
        log, jobs = self._run(monkeypatch, make_config())
        result = jobs.last("metrics")["tinker"]
        plan = jobs.last("metrics")["tinker_plan"]
        assert result["est_cost_usd_spent"] == pytest.approx(plan["est_cost_usd_upper"], abs=1e-6)
        assert jobs.metrics_rows[-1]["extra"]["est_cost_usd_spent"] == result["est_cost_usd_spent"]


# ---------------------------------------------------------------- cost cap

# Inflated prices for the cost-cap tests ($1 per trained token, $0.30 per
# reference token) so the toy dataset costs whole dollars and the rounding
# tolerance (a micro-dollar) never decides an outcome.
BIG_PRICE = {"prefill": 300_000.0, "train": 1_000_000.0}
# CharTokenizer: per-row weighted targets are len(prompt)+len(chosen)-1.
SFT_ROW_TOKENS = [4, 3, 3]


def sft_cost(tokens):
    return tokens * BIG_PRICE["train"] / 1e6


class OneTokenTokenizer:
    """Undercounts badly: every non-empty text is a single token."""

    def encode(self, text, add_special_tokens=False):
        return [1] if text else []


class TestCostCap:
    @pytest.fixture(autouse=True)
    def big_prices(self, monkeypatch):
        monkeypatch.setitem(tk.TINKER_PRICES_PER_MTOK, "qwen3.5-9b", dict(BIG_PRICE))

    def test_resolve_cap_job_overrides_server(self):
        assert tk.resolve_cost_cap(job_with_cap(5.0), live_settings(cap=1.0)) == (5.0, "job")
        assert tk.resolve_cost_cap(make_config(), live_settings(cap=1.0)) == (1.0, "server")
        assert tk.resolve_cost_cap(make_config(), live_settings()) == (None, None)

    def test_job_cap_must_be_positive(self):
        with pytest.raises(Exception):
            job_with_cap(0)

    def test_settings_default_has_no_cap(self):
        from config import Settings
        assert Settings.model_fields["tinker_max_cost_usd"].default is None

    def test_plan_surfaces_cap_and_check(self, no_sdk):
        cfg = job_with_cap(1e6, dataset={**make_config().dataset.model_dump(), "max_samples": 10})
        plan = tk.build_tinker_plan(cfg, settings=live_settings(cap=1.0)).to_dict()
        assert plan["cost_cap_usd"] == 1e6 and plan["cost_cap_source"] == "job"
        assert plan["est_cost_usd_upper"] <= 1e6 and plan["cost_check"] is None

        uncapped = tk.build_tinker_plan(make_config(), settings=live_settings()).to_dict()
        assert uncapped["cost_cap_usd"] is None and "need a cost cap" in uncapped["cost_check"]

    def test_plan_endpoint_shows_cap(self, no_sdk, monkeypatch):
        from fastapi.testclient import TestClient
        monkeypatch.setattr(merlina.settings, "tinker_max_cost_usd", 7.5, raising=False)
        resp = TestClient(merlina.app).post("/remote/plan", json=make_config().model_dump())
        assert resp.status_code == 200, resp.text
        assert resp.json()["cost_cap_usd"] == 7.5 and resp.json()["cost_cap_source"] == "server"

    def test_live_without_cap_refused_before_any_client(self, no_sdk):
        jobs = FakeJobs()
        tk.run_training_tinker("j", make_config(), jobs, settings=live_settings(live=True),
                               tokenizer_loader=lambda c: pytest.fail("tokenizer loaded"),
                               rows_loader=lambda *a: pytest.fail("dataset loaded"))
        assert jobs.last("status") == "failed"
        assert "need a cost cap" in jobs.last("error") and "TINKER_MAX_COST_USD" in jobs.last("error")

    def test_estimate_over_cap_refused_before_client(self, no_sdk):
        jobs = FakeJobs()
        cap = sft_cost(sum(SFT_ROW_TOKENS)) / 10
        tk.run_training_tinker("j", make_config(num_epochs=1), jobs, settings=live_settings(live=True, cap=cap),
                               tokenizer_loader=lambda c: CharTokenizer(),
                               rows_loader=lambda c, u, t: ROWS)
        assert jobs.last("status") == "failed" and "exceeds the" in jobs.last("error")
        plan = jobs.last("metrics")["tinker_plan"]
        assert plan["tokens_exact"] and plan["cost_check"]
        assert plan["est_cost_usd_upper"] == pytest.approx(sft_cost(sum(SFT_ROW_TOKENS)), abs=1e-6)

    def test_job_cap_overrides_server_default_end_to_end(self, monkeypatch):
        # The server default alone would refuse this run; the job's own cap allows it.
        log, jobs = run_live(monkeypatch, job_with_cap(100.0), cap=1e-9)
        assert jobs.last("status") == "completed", jobs.updates
        assert jobs.last("metrics")["tinker_plan"]["cost_cap_source"] == "job"

    def test_job_cap_can_be_stricter_than_server(self, no_sdk):
        jobs = FakeJobs()
        tk.run_training_tinker("j", job_with_cap(1e-9), jobs, settings=live_settings(live=True, cap=100.0),
                               tokenizer_loader=lambda c: CharTokenizer(),
                               rows_loader=lambda c, u, t: ROWS)
        assert jobs.last("status") == "failed" and "(job setting)" in jobs.last("error")

    def test_unpriced_model_refused(self, no_sdk):
        jobs = FakeJobs()
        tk.run_training_tinker("j", make_config(base_model="org/never-heard-of-it"), jobs,
                               settings=live_settings(live=True, cap=100.0),
                               tokenizer_loader=lambda c: CharTokenizer(),
                               rows_loader=lambda c, u, t: ROWS)
        assert jobs.last("status") == "failed" and "No Tinker list price" in jobs.last("error")

    @pytest.mark.parametrize("max_samples", [None, 3])
    def test_live_without_hf_tokenizer_refused_before_client(self, no_sdk, max_samples):
        # Live runs train on the HF tokenizer's ids, so there is no config-estimate
        # fallback any more: no tokenizer, no run, nothing sent.
        def boom(_):
            raise OSError("gated tokenizer")
        jobs = FakeJobs()
        cfg = make_config(dataset={**make_config().dataset.model_dump(), "max_samples": max_samples})
        tk.run_training_tinker("j", cfg, jobs, settings=live_settings(live=True, cap=1e6),
                               tokenizer_loader=boom, rows_loader=lambda c, u, t: ROWS)
        assert jobs.last("status") == "failed", jobs.updates
        error = jobs.last("error")
        assert "Couldn't load the HuggingFace tokenizer for 'Qwen/Qwen3.5-9B'" in error
        assert "gated tokenizer" in error and "Nothing was sent to Tinker" in error

    def test_tokenizer_mismatch_fails_before_training(self, monkeypatch):
        # The local tokenizer disagrees with Tinker's (CharTokenizer in the fake
        # client): fail after the client exists, before any step or reference call.
        log, jobs = run_live(monkeypatch, make_config(num_epochs=1), cap=1e6,
                             hf_tokenizer=OneTokenTokenizer())
        assert jobs.last("status") == "failed", jobs.updates
        assert "disagree" in jobs.last("error") and "nothing was trained" in jobs.last("error")
        assert any(e[0] == "create_lora_training_client" for e in log)
        assert not [e for e in log if e[0] in ("forward_backward", "optim_step", "reference")]

    def test_running_guard_stops_sft_with_state_saved(self, monkeypatch):
        # Defeat the up-front checks so the running guard is what trips.
        monkeypatch.setattr(tk, "cost_cap_problem", lambda plan: None)
        cap = sft_cost(4 + 3) + sft_cost(1)          # room for steps 1-2, not 3
        cfg = make_config(gradient_accumulation_steps=1, num_epochs=1, shuffle_dataset=False)
        log, jobs = run_live(monkeypatch, cfg, cap=cap)
        assert len([e for e in log if e[0] == "forward_backward"]) == 2
        assert ("save_state", "tinker-test") in log
        assert not [e for e in log if e[0] == "save_weights_for_sampler"]
        assert jobs.last("status") == "stopped"
        assert "cost cap" in jobs.last("error") and "step 3/3" in jobs.last("error")
        spent = jobs.last("metrics")["tinker"]["est_cost_usd_spent"]
        assert spent == pytest.approx(sft_cost(7), abs=1e-9) and spent <= cap

    def test_running_guard_counts_dpo_reference_scoring(self, monkeypatch):
        monkeypatch.setattr(tk, "cost_cap_problem", lambda plan: None)
        price = BIG_PRICE
        # Pair 0: weighted targets 4 + 3, reference tokens 5 + 4.
        pair0 = (7 * price["train"] * tk.CUSTOM_LOSS_COST_FACTOR + 9 * price["prefill"]) / 1e6
        cfg = make_config(training_mode="dpo", gradient_accumulation_steps=1, num_epochs=1,
                          shuffle_dataset=False)
        log, jobs = run_live(monkeypatch, cfg, cap=pair0 * 1.2)
        assert jobs.last("status") == "stopped", jobs.updates
        # The step that would pass the cap made no calls at all, reference scoring included.
        assert len([e for e in log if e[0] == "compute_logprobs"]) == 2
        assert len([e for e in log if e[0] == "forward_backward_custom"]) == 1
        assert jobs.last("metrics")["tinker"]["est_cost_usd_spent"] == pytest.approx(pair0, abs=1e-9)

    def test_dry_run_unaffected_by_missing_cap(self, no_sdk):
        jobs = FakeJobs()
        tk.run_training_tinker("j", make_config(), jobs, settings=live_settings(live=False),
                               tokenizer_loader=lambda c: CharTokenizer(),
                               rows_loader=lambda c, u, t: ROWS)
        assert jobs.last("status") == "stopped" and "Dry run only" in jobs.last("error")
        plan = jobs.last("metrics")["tinker_plan"]
        assert plan["tokens_exact"] and plan["cost_cap_usd"] is None

    def test_dry_run_unaffected_by_cap_exceeded(self, no_sdk):
        jobs = FakeJobs()
        tk.run_training_tinker("j", make_config(), jobs, settings=live_settings(live=False, cap=1e-9),
                               tokenizer_loader=lambda c: CharTokenizer(),
                               rows_loader=lambda c, u, t: ROWS)
        assert jobs.last("status") == "stopped" and "Dry run only" in jobs.last("error")
        assert "exceeds" in jobs.last("metrics")["tinker_plan"]["cost_check"]


class TestPreflightCost:
    def _check(self, cfg, settings):
        from src.preflight_checks import PreflightValidator
        v = PreflightValidator()
        details = v._check_tinker_config(cfg, settings, {})
        return v, details

    def _sized(self, n=100, **kw):
        return make_config(dataset={**make_config().dataset.model_dump(), "max_samples": n}, **kw)

    def test_live_without_cap_is_error(self):
        v, _ = self._check(make_config(), live_settings(live=True))
        assert any("need a cost cap" in e for e in v.errors)

    def test_live_estimate_over_cap_is_error(self):
        v, details = self._check(self._sized(), live_settings(live=True, cap=0.01))
        assert any("exceeds the $0.0100 cost cap (server setting)" in e for e in v.errors)
        assert details["cost_cap_usd"] == 0.01 and details["est_cost_usd_upper"] > 0.01

    def test_live_within_cap_warns_with_estimate_and_data_egress(self):
        v, _ = self._check(self._sized(), live_settings(live=True, cap=500.0))
        assert not v.errors
        assert any("within the $500.00 cost cap" in w for w in v.warnings)
        assert any("sent to Thinking Machines" in w for w in v.warnings)

    def test_live_unknown_size_warns(self):
        v, _ = self._check(make_config(), live_settings(live=True, cap=5.0))
        assert not v.errors
        assert any("can't be estimated from the config alone" in w for w in v.warnings)

    def test_live_unpriced_model_is_error(self):
        v, _ = self._check(make_config(base_model="org/never-heard-of-it"),
                           live_settings(live=True, cap=5.0))
        assert any("No Tinker list price" in e for e in v.errors)

    def test_job_cap_used_in_preflight(self):
        v, details = self._check(self._sized(remote={"enabled": True, "provider": "tinker",
                                                     "max_cost_usd": 0.01}),
                                 live_settings(live=True, cap=500.0))
        assert details["cost_cap_source"] == "job"
        assert any("(job setting)" in e for e in v.errors)

    def test_dry_run_needs_no_cap(self):
        v, _ = self._check(make_config(), live_settings(live=False))
        assert not v.errors
        assert any("live runs are disabled" in w for w in v.warnings)


# ---------------------------------------------------------------- restart reconciliation

class TestRestartReconciliation:
    def _jobs(self, tmp_path):
        from src.job_manager import JobManager
        jm = JobManager(str(tmp_path / "jobs.db"))
        tinker = make_config().model_dump()
        runpod = make_config(remote={"enabled": True}).model_dump()
        local = make_config(remote=None).model_dump()
        for job_id, cfg, status in [
            ("tk_training", tinker, "training"),
            ("tk_saving", tinker, "saving"),
            ("tk_loading", tinker, "loading_dataset"),
            ("tk_queued", tinker, "queued"),
            ("tk_done", tinker, "completed"),
            ("rp_training", runpod, "training"),
            ("local_training", local, "training"),
        ]:
            jm.create_job(job_id, cfg)
            jm.update_job(job_id, status=status)
        return jm

    def test_interrupted_tinker_jobs_marked_failed(self, tmp_path):
        import time
        jm = self._jobs(tmp_path)
        failed = tk.fail_interrupted_tinker_jobs(jm, created_before=time.time() + 60)
        assert sorted(failed) == ["tk_loading", "tk_saving", "tk_training"]
        job = jm.get_job("tk_training")
        assert job.status == "failed"
        assert "interrupted by a server restart" in job.error.lower() and "tinker://" in job.error
        for untouched, status in [("tk_queued", "queued"), ("tk_done", "completed"),
                                  ("rp_training", "training"), ("local_training", "training")]:
            assert jm.get_job(untouched).status == status

    def test_jobs_created_after_startup_are_left_alone(self, tmp_path):
        import time
        jm = self._jobs(tmp_path)
        assert tk.fail_interrupted_tinker_jobs(jm, created_before=time.time() - 3600) == []
        assert jm.get_job("tk_training").status == "training"

    def test_startup_hook_runs_the_scan(self):
        import inspect
        assert "fail_interrupted_tinker_jobs" in inspect.getsource(merlina._reconcile_jobs_after_restart)


# ---------------------------------------------------------------- DPO loss math (real torch)

# tests/conftest.py replaces torch with a MagicMock for the whole session, so
# the loss is checked in a fresh interpreter that imports the real thing.
DPO_CHECK = r"""
import math, sys
try:
    import torch
    torch.dot
except Exception:
    sys.exit(77)
sys.path.insert(0, sys.argv[1])
from src.remote.providers import tinker as tk

def logsig(x):
    return -math.log1p(math.exp(-x))

beta = 0.5
# Interleaved [c0, r0, c1, r1]; zero weights mark prompt (masked) positions.
weights = [[0.0, 1.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]]
values = [[-0.3, -0.7, -1.1], [-0.2, -0.9, -0.4], [-1.3, -0.6, -0.8], [-0.5, -0.25, -0.75]]
ref = [-2.0, -1.0, -0.5, -1.2]

for ls in (0.0, 0.1):
    lps = [torch.tensor(v, dtype=torch.float32, requires_grad=True) for v in values]
    loss, metrics = tk.make_dpo_loss_fn(weights, ref, beta, ls)(None, lps)
    s = [sum(v * w for v, w in zip(vals, ws)) for vals, ws in zip(values, weights)]
    zs = [beta * ((s[2*p] - ref[2*p]) - (s[2*p+1] - ref[2*p+1])) for p in range(2)]
    expected = sum(-(1 - ls) * logsig(z) - ls * logsig(-z) for z in zs) / 2
    assert abs(float(loss) - expected) < 1e-5, (ls, float(loss), expected)
    assert metrics["accuracy"] == sum(z > 0 for z in zs) / 2
    loss.backward()
    for p, z in enumerate(zs):
        dz = (-(1 - ls) * (1 - 1 / (1 + math.exp(-z))) + ls / (1 + math.exp(-z))) / 2
        for k, sign in ((2 * p, 1.0), (2 * p + 1, -1.0)):
            grad = lps[k].grad.tolist()
            for g, w in zip(grad, weights[k]):
                assert abs(g - sign * beta * dz * w) < 1e-5, (ls, k, grad)
                if w == 0.0:
                    assert g == 0.0, ("masked position has gradient", ls, k, grad)
                elif sign > 0:
                    assert g < 0, ("raising a chosen logprob must lower the loss", ls, k, grad)
                else:
                    assert g > 0, ("raising a rejected logprob must raise the loss", ls, k, grad)

# Alignment: score the reference over full sequences exactly as the live loop
# does; a policy identical to the reference must give log 2 and zero margin.
c, _ = tk.build_sequence([1, 2, 3], [4, 5], max_length=16)
r, _ = tk.build_sequence([1, 2, 3], [6, 7, 8], max_length=16)
seqs = [c, r]
target_lps = [[-0.1 * (i + 1) for i in range(len(x.targets))] for x in seqs]
refs = [tk.reference_logprob_sum([None] + lp, x.weights) for lp, x in zip(target_lps, seqs)]
assert refs[0] == sum(lp * w for lp, w in zip(target_lps[0], c.weights))
loss, metrics = tk.make_dpo_loss_fn([x.weights for x in seqs], refs, 0.1)(
    None, [torch.tensor(lp) for lp in target_lps])
assert abs(float(loss) - math.log(2)) < 1e-6 and abs(metrics["margin"]) < 1e-6, (float(loss), metrics)
print("ok")
"""


class TestDpoLossMath:
    def test_dpo_loss_against_closed_form_with_real_torch(self):
        import subprocess
        root = str(Path(__file__).parent.parent)
        proc = subprocess.run([sys.executable, "-c", DPO_CHECK, root], capture_output=True,
                              text=True, timeout=300, cwd=root)
        if proc.returncode == 77:
            pytest.skip("real torch is not importable in a fresh interpreter")
        assert proc.returncode == 0 and "ok" in proc.stdout, proc.stdout + proc.stderr


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))


class TestSetupWatchdog:
    """A billing-blocked account never answers setup calls; the job must fail, not hang."""

    def _hanging_sdk(self, log, hang):
        import threading
        mod = make_fake_sdk(log)
        never = threading.Event()
        Base = mod.ServiceClient

        class Hanging(Base):
            def get_server_capabilities(self):
                if hang == "caps":
                    never.wait()
                return super().get_server_capabilities()

            def create_lora_training_client(self, **kw):
                if hang == "create":
                    never.wait()
                return super().create_lora_training_client(**kw)
        mod.ServiceClient = Hanging
        return mod

    def _run(self, monkeypatch, hang):
        log = []
        monkeypatch.setitem(sys.modules, "tinker", self._hanging_sdk(log, hang))
        jobs = FakeJobs()
        settings = live_settings(live=True, cap=100.0)
        settings.tinker_setup_timeout_seconds = 0.2
        tk.run_training_tinker("j", make_config(), jobs, settings=settings,
                               rows_loader=lambda c, u, t: ROWS, tokenizer_loader=lambda c: CharTokenizer())
        return log, jobs

    @pytest.mark.parametrize("hang", ["caps", "create"])
    def test_unanswered_setup_call_fails_the_job(self, monkeypatch, hang):
        log, jobs = self._run(monkeypatch, hang)
        assert jobs.last("status") == "failed", jobs.updates
        assert "didn't answer" in jobs.last("error") and "billing" in jobs.last("error")
        assert not [e for e in log if e[0] in ("forward_backward", "optim_step")]

    def test_errors_inside_the_watchdog_propagate(self):
        with pytest.raises(ValueError, match="boom"):
            tk._within(1, "x", lambda: (_ for _ in ()).throw(ValueError("boom")))


class TestCheckpointTTL:
    def test_resolve_ttl_job_overrides_server(self):
        srv = SimpleNamespace(tinker_checkpoint_ttl_seconds=3600)
        cfg_default = make_config()
        assert tk.resolve_checkpoint_ttl_seconds(cfg_default, srv) == (3600, "server")

        cfg_job = make_config(
            remote={"enabled": True, "provider": "tinker", "checkpoint_ttl_seconds": 900}
        )
        assert tk.resolve_checkpoint_ttl_seconds(cfg_job, srv) == (900, "job")

        srv_none = SimpleNamespace(tinker_checkpoint_ttl_seconds=None)
        assert tk.resolve_checkpoint_ttl_seconds(cfg_default, srv_none) == (None, None)

    def test_live_run_forwards_ttl_seconds_to_both_saves(self, monkeypatch):
        log = []
        monkeypatch.setitem(sys.modules, "tinker", make_fake_sdk(log))
        jobs = FakeJobs()
        cfg = make_config(
            remote={
                "enabled": True,
                "provider": "tinker",
                "max_cost_usd": 100.0,
                "checkpoint_ttl_seconds": 1800,
            }
        )
        tk.run_training_tinker(
            "job-ttl",
            cfg,
            jobs,
            settings=live_settings(live=True, cap=100.0),
            rows_loader=lambda c, u, t: ROWS,
            tokenizer_loader=lambda c: CharTokenizer(),
        )
        assert jobs.last("status") == "completed", jobs.updates
        assert ("save_state", "tinker-test", 1800) in log
        assert ("save_weights_for_sampler", "tinker-test", 1800) in log
        final_metrics = jobs.last("metrics")
        assert final_metrics["tinker"]["checkpoint_ttl_seconds"] == 1800
        assert final_metrics["tinker_plan"]["checkpoint_ttl_seconds"] == 1800
        assert final_metrics["tinker_plan"]["checkpoint_ttl_source"] == "job"
