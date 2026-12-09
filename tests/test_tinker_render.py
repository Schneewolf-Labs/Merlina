"""
Tinker provider: what actually gets trained.

Covers rendering with the model's own chat template (no silent fallback),
HF-vs-Tinker tokenizer parity, suffixed / free-tier model ids, step-call
timeouts and HTTP 402, reasoning_effort, prompt truncation that follows the
local runners' settings, and the loss mask (completion tokens only, end-of-turn
tokens included).

The `tinker` SDK is faked as in tests/test_remote_provider_tinker.py. The
real-tokenizer check runs in a fresh interpreter (conftest mocks transformers)
and skips when the public Inkling-2-Mini tokenizer can't be loaded.

Run standalone: python -m pytest tests/test_tinker_render.py
"""

import json
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import merlina
from dataset_handlers import ChatTemplateError, get_formatter
from dataset_handlers import formatter_options as tk_formatter_options
from src.prompt_budget import DEFAULT_PROMPT_TRUNCATION, encode_prompt_response_keep_end
from src.remote.providers import ProviderError
from src.remote.providers import tinker as tk
from tests.test_remote_provider_tinker import (ROWS, CharTokenizer, FakeJobs, FakeTrainingClient,
                                               _Future, live_settings, make_config, make_fake_sdk,
                                               no_sdk)  # noqa: F401  (fixture)

FREE = "Qwen/Qwen3.5-9B:peft:65536:free"


# ---------------------------------------------------------------- fake template tokenizer

class TemplateTokenizer:
    """A tiny tokenizer with an Inkling-shaped chat template.

    Special tokens are single ids >= 1000, every other character is its
    ord(). The template reads `reasoning_effort` (default 0.9) like Inkling's.
    """
    SPECIALS = ["<|message_system|>", "<|message_user|>", "<|message_model|>", "<|content_text|>",
                "<|end_message|>", "<|content_model_end_sampling|>"]
    chat_template = "{# fake #}{{ reasoning_effort }}"
    name_or_path = "fake/template"
    bos_token_id = None
    eos_token_id = None

    def __init__(self):
        self.calls = []

    @property
    def all_special_tokens(self):
        return list(self.SPECIALS)

    def convert_tokens_to_ids(self, token):
        return 1000 + self.SPECIALS.index(token)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False,
                            enable_thinking=None, **kwargs):
        self.calls.append(kwargs)
        effort = kwargs.get("reasoning_effort")
        effort = 0.9 if effort is None else effort
        role = {"system": "<|message_system|>", "user": "<|message_user|>",
                "assistant": "<|message_model|>"}
        out, emitted = "", False
        for m in messages:
            if not emitted and m["role"] != "system":
                out += f"<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>"
                emitted = True
            out += f"{role[m['role']]}<|content_text|>{m['content']}<|end_message|>"
            if m["role"] == "assistant":
                out += "<|content_model_end_sampling|>"
        return out

    def encode(self, text, add_special_tokens=False):
        ids, i = [], 0
        while i < len(text):
            for k, tok in enumerate(self.SPECIALS):
                if text.startswith(tok, i):
                    ids.append(1000 + k)
                    i += len(tok)
                    break
            else:
                ids.append(ord(text[i]))
                i += 1
        return ids

    def __call__(self, texts, add_special_tokens=True):
        if isinstance(texts, str):
            return {"input_ids": self.encode(texts)}
        return {"input_ids": [self.encode(t) for t in texts]}


class NoTemplateTokenizer(CharTokenizer):
    chat_template = None
    name_or_path = "fake/no-template"


ROW = {"system": "You are terse.", "prompt": "What is 2+2?", "chosen": "4", "rejected": "5"}
END = "<|end_message|><|content_model_end_sampling|>"


# ---------------------------------------------------------------- 1. strict rendering

class TestStrictRendering:
    def test_strict_formatter_refuses_tokenizer_without_template(self):
        with pytest.raises(ChatTemplateError, match="no chat_template"):
            get_formatter("tokenizer", tokenizer=NoTemplateTokenizer(), strict=True)

    def test_non_strict_keeps_legacy_fallback(self):
        out = get_formatter("tokenizer", tokenizer=NoTemplateTokenizer()).format(ROW)
        assert out["prompt"] == "You are terse.\n\nWhat is 2+2?\n"

    def test_strict_formatter_raises_when_template_fails(self):
        tok = TemplateTokenizer()

        def broken(*a, **k):
            raise RuntimeError("Unknown reasoning_effort: lots")
        tok.apply_chat_template = broken
        with pytest.raises(ChatTemplateError, match="Unknown reasoning_effort"):
            get_formatter("tokenizer", tokenizer=tok, strict=True).format(ROW)

    def test_strict_formatter_rejects_non_prefix_rendering(self):
        tok = TemplateTokenizer()
        real = tok.apply_chat_template
        tok.apply_chat_template = lambda m, **k: ("X" if not k.get("add_generation_prompt") else "") + real(m, **k)
        with pytest.raises(ChatTemplateError, match="does not start with the rendered prompt"):
            get_formatter("tokenizer", tokenizer=tok, strict=True).format(ROW)

    def test_template_rendering_has_role_and_end_tokens(self):
        out = get_formatter("tokenizer", tokenizer=TemplateTokenizer(), strict=True).format(ROW)
        assert out["prompt"].startswith("<|message_system|><|content_text|>You are terse.")
        assert out["chosen"] == "<|message_model|><|content_text|>4" + END
        assert out["rejected"] == "<|message_model|><|content_text|>5" + END

    def _local_dataset(self, tmp_path, fmt, **fmt_kw):
        path = tmp_path / "rows.json"
        path.write_text(json.dumps([ROW, {**ROW, "prompt": "And 3+3?", "chosen": "6"}]))
        dataset = {"source": {"source_type": "local_file", "file_path": str(path), "file_format": "json"},
                   "format": {"format_type": fmt, **fmt_kw}}
        return make_config(dataset=dataset)

    def test_dry_run_with_untemplated_tokenizer_reports_it(self, tmp_path, no_sdk):
        jobs = FakeJobs()
        tk.run_training_tinker("j", self._local_dataset(tmp_path, "tokenizer"), jobs,
                               settings=live_settings(live=False),
                               tokenizer_loader=lambda c: NoTemplateTokenizer())
        plan = jobs.last("metrics")["tinker_plan"]
        assert not plan["tokens_exact"]
        assert any("no chat_template" in w and "A live run would fail" in w for w in plan["warnings"])

    def test_live_run_with_untemplated_tokenizer_fails_before_sdk(self, tmp_path, no_sdk):
        jobs = FakeJobs()
        tk.run_training_tinker("j", self._local_dataset(tmp_path, "tokenizer"), jobs,
                               settings=live_settings(live=True, cap=100.0),
                               tokenizer_loader=lambda c: NoTemplateTokenizer())
        assert jobs.last("status") == "failed"
        assert "no chat_template" in jobs.last("error") and "Nothing was sent" in jobs.last("error")

    def test_raw_format_needs_no_template(self, tmp_path, no_sdk):
        jobs = FakeJobs()
        tk.run_training_tinker("j", self._local_dataset(tmp_path, "raw"), jobs,
                               settings=live_settings(live=False),
                               tokenizer_loader=lambda c: NoTemplateTokenizer())
        plan = jobs.last("metrics")["tinker_plan"]
        assert plan["tokens_exact"] and plan["num_examples"] == 2
        assert plan["rendering"]["chat_template"] == "not used"

    def test_pipeline_renders_with_template_and_effort(self, tmp_path):
        cfg = self._local_dataset(tmp_path, "tokenizer", reasoning_effort=0.0)
        rows = tk.load_formatted_rows(cfg, None, TemplateTokenizer())
        assert all("Thinking effort level: 0.0" in r["prompt"] for r in rows)
        assert all(r["chosen"].endswith(END) for r in rows)

    def test_hardcoded_format_warns_in_plan(self, no_sdk):
        plan = tk.build_tinker_plan(make_config(), settings=live_settings())
        assert any("not the model's own chat template" in w for w in plan.warnings)
        cfg = make_config(dataset={**make_config().dataset.model_dump(), "format": {"format_type": "tokenizer"}})
        plan = tk.build_tinker_plan(cfg, settings=live_settings())
        assert not any("not the model's own chat template" in w for w in plan.warnings)
        assert plan.rendering["chat_template"] == "required"


# ---------------------------------------------------------------- 1. live == dry run, parity

def recording_sdk(log, sent, hosted=("Qwen/Qwen3.5-9B",), tinker_tokenizer=None):
    mod = make_fake_sdk(log)
    Base = mod.ServiceClient

    class Client(FakeTrainingClient):
        def get_tokenizer(self):
            if isinstance(tinker_tokenizer, Exception):
                raise tinker_tokenizer
            return tinker_tokenizer or TemplateTokenizer()

        def forward_backward(self, data, loss_fn):
            sent.extend(data)
            return super().forward_backward(data, loss_fn)

    class Service(Base):
        def get_server_capabilities(self):
            return SimpleNamespace(supported_models=[SimpleNamespace(model_name=n) for n in hosted])

        def create_lora_training_client(self, **kw):
            log.append(("create_lora_training_client", kw))
            return _Future(Client(log))
    mod.ServiceClient = Service
    return mod


def rendered_rows(cfg, tokenizer):
    fmt = get_formatter("tokenizer", tokenizer=tokenizer, strict=True,
                        reasoning_effort=cfg.dataset.format.reasoning_effort)
    return [{**fmt.format(r)} for r in ROWS_WITH_SYSTEM]


ROWS_WITH_SYSTEM = [{**r, "system": "Be brief."} for r in ROWS]


def tokenizer_cfg(**kw):
    return make_config(dataset={**make_config().dataset.model_dump(),
                                "format": {"format_type": "tokenizer", "reasoning_effort": 0.0}}, **kw)


class TestLiveMatchesDryRun:
    def _run(self, monkeypatch, live, cfg=None, **sdk_kw):
        cfg = cfg or tokenizer_cfg(num_epochs=1, shuffle_dataset=False, gradient_accumulation_steps=1)
        log, sent = [], []
        monkeypatch.setitem(sys.modules, "tinker", recording_sdk(log, sent, **sdk_kw))
        jobs = FakeJobs()
        loaded = []
        tk.run_training_tinker("j", cfg, jobs, settings=live_settings(live=live, cap=100.0),
                               tokenizer_loader=lambda c: loaded.append(c.base_model) or TemplateTokenizer(),
                               rows_loader=lambda c, u, t: rendered_rows(c, t))
        return log, sent, jobs, loaded

    def test_live_trains_on_exactly_the_dry_run_tokens(self, monkeypatch):
        _, _, dry_jobs, _ = self._run(monkeypatch, live=False)
        log, sent, jobs, loaded = self._run(monkeypatch, live=True)
        assert jobs.last("status") == "completed", jobs.updates
        assert loaded == ["Qwen/Qwen3.5-9B"]          # the HF tokenizer renders the live run too
        dry, live = dry_jobs.last("metrics")["tinker_plan"], jobs.last("metrics")["tinker_plan"]
        assert dry["train_tokens"] == live["train_tokens"] and dry["tokens_exact"]

        tok = TemplateTokenizer()
        expected = [tok.encode(r["prompt"] + r["chosen"]) for r in rendered_rows(tokenizer_cfg(), tok)]
        got = [d.model_input.tokens + [d.loss_fn_inputs["target_tokens"][-1]] for d in sent]
        assert got == expected
        assert all(1000 in seq and 1001 in seq for seq in got)          # role tokens present
        assert all(seq[-1] == 1005 for seq in got)                       # ends with the end token
        assert live["rendering"]["tokenizer_parity"] == (   # every row is checked
            "plain text matched (25 segments); special tokens matched (6 via convert_tokens_to_ids)")

    def test_tml_style_tokenizer_passes(self, monkeypatch):
        # Like Tinker's tml tokenizers: special-token strings encode as plain text,
        # special ids come from tml_tokenizer.encode_special. Must not fail the run.
        log, sent, jobs, _ = self._run(monkeypatch, live=True, tinker_tokenizer=TmlStyleTokenizer())
        assert jobs.last("status") == "completed", jobs.updates
        parity = jobs.last("metrics")["tinker_plan"]["rendering"]["tokenizer_parity"]
        assert "plain text matched" in parity and "via tml_tokenizer.encode_special" in parity

    def test_plain_text_mismatch_fails(self, monkeypatch):
        log, sent, jobs, _ = self._run(monkeypatch, live=True, tinker_tokenizer=DigitShiftTokenizer())
        assert jobs.last("status") == "failed", jobs.updates
        assert "disagree on the fixed probe string" in jobs.last("error")
        assert not sent and not [e for e in log if e[0] == "optim_step"]

    def test_special_id_mismatch_fails(self, monkeypatch):
        log, sent, jobs, _ = self._run(monkeypatch, live=True, tinker_tokenizer=TmlStyleTokenizer(offset=2000))
        assert jobs.last("status") == "failed", jobs.updates
        assert "different ids" in jobs.last("error") and "<|" in jobs.last("error")
        assert not sent

    def test_no_special_lookup_is_a_plan_note(self, monkeypatch):
        # Plain text agrees, but Tinker's tokenizer offers no way to look up special ids.
        log, sent, jobs, _ = self._run(monkeypatch, live=True, tinker_tokenizer=CharTokenizer())
        assert jobs.last("status") == "completed", jobs.updates
        plan = jobs.last("metrics")["tinker_plan"]
        assert "special tokens skipped" in plan["rendering"]["tokenizer_parity"]
        assert any("special-token ids were not compared" in w for w in plan["warnings"])

    def test_unavailable_tinker_tokenizer_is_a_warning(self, monkeypatch):
        err = ImportError("tml_tokenizers is not installed")
        log, sent, jobs, _ = self._run(monkeypatch, live=True, tinker_tokenizer=err)
        assert jobs.last("status") == "completed", jobs.updates
        plan = jobs.last("metrics")["tinker_plan"]
        assert "not checked" in plan["rendering"]["tokenizer_parity"]
        assert any("tml_tokenizers" in w for w in plan["warnings"])

    def test_parity_helper(self):
        tok = TemplateTokenizer()
        result = tk.check_tokenizer_parity(tok, TemplateTokenizer(), ["<|message_user|>hi<|end_message|>"])
        assert result.plain_segments == 2 and result.special_tokens == 2
        assert result.special_check.startswith("matched")
        result = tk.check_tokenizer_parity(tok, TmlStyleTokenizer(), ["<|message_user|>hi"])
        assert result.special_check == "matched (1 via tml_tokenizer.encode_special)"

    def test_split_special(self):
        plain, found = tk.split_special("<|a|>x<|b|><|a|>yz", ["<|a|>", "<|b|>"])
        assert plain == ["x", "yz"] and found == ["<|a|>", "<|b|>", "<|a|>"]


class TmlStyleTokenizer(CharTokenizer):
    """Tinker's tml tokenizer shape: encode() treats special-token strings as text."""

    def __init__(self, offset=1000):
        bare = [t[2:-2] for t in TemplateTokenizer.SPECIALS]       # tml names: no <| |>

        def encode_special(name):
            if name not in bare:
                raise ValueError(f"Special token not found: {name}")
            return offset + bare.index(name)
        self.tml_tokenizer = SimpleNamespace(encode_special=encode_special)


class DigitShiftTokenizer(CharTokenizer):
    """Disagrees with the local tokenizer on plain text (digits)."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) + (1 if c.isdigit() else 0) for c in text]


# ---------------------------------------------------------------- 2. suffixed ids

class TestSuffixedModelIds:
    def test_hf_model_id_and_variant(self):
        assert tk.hf_model_id("org/M:peft:65536:free") == "org/M"
        assert tk.hf_model_id("org/M") == "org/M"
        assert tk.model_variant("org/M:peft:65536:free") == ["peft", "65536", "free"]

    def test_hf_tokenizer_loaded_from_bare_repo(self, monkeypatch):
        calls = []
        fake = SimpleNamespace(from_pretrained=lambda repo, token=None: calls.append(repo) or TemplateTokenizer())
        monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=fake))
        tk.load_hf_tokenizer(make_config(base_model=FREE))
        assert calls == ["Qwen/Qwen3.5-9B"]

    def test_match_exact_first(self):
        assert tk.match_hosted_model("org/M:peft:65536", ["org/M", "org/M:peft:65536"]) == \
            ("org/M:peft:65536", None)

    def test_match_variant_by_repo_with_note(self):
        match, note = tk.match_hosted_model("org/M:peft:65536:free", ["org/M:peft:65536", "other/X"])
        assert match == "org/M:peft:65536" and "org/M:peft:65536" in note

    def test_bare_id_matches_suffixed_listing(self):
        match, note = tk.match_hosted_model("Org/M", ["org/m:peft:262144"])
        assert match and note

    def test_unknown_model_does_not_match(self):
        assert tk.match_hosted_model("org/M2", ["org/M:peft:65536"]) == (None, None)

    def test_live_run_with_suffixed_id_against_suffixed_listing(self, monkeypatch):
        log, sent = [], []
        monkeypatch.setitem(sys.modules, "tinker",
                            recording_sdk(log, sent, hosted=["Qwen/Qwen3.5-9B:peft:65536"],
                                          tinker_tokenizer=CharTokenizer()))
        jobs = FakeJobs()
        tk.run_training_tinker("j", make_config(base_model=FREE, lora_r=32), jobs,
                               settings=live_settings(live=True),
                               tokenizer_loader=lambda c: CharTokenizer(), rows_loader=lambda c, u, t: ROWS)
        assert jobs.last("status") == "completed", jobs.updates
        create = next(e for e in log if e[0] == "create_lora_training_client")[1]
        assert create["base_model"] == FREE              # sent to Tinker exactly as given
        assert any("doesn't name" in w for w in jobs.last("metrics")["tinker_plan"]["warnings"])

    def test_preflight_model_access_uses_bare_repo(self):
        from src.preflight_checks import PreflightValidator
        details = PreflightValidator()._check_model_access(make_config(base_model=FREE))
        assert details["model"] == "Qwen/Qwen3.5-9B"


# ---------------------------------------------------------------- 3. free tier

class TestFreeTier:
    def test_detection(self):
        assert tk.is_free_tier(FREE) and tk.is_free_tier("org/M:FREE")
        assert not tk.is_free_tier("Qwen/Qwen3.5-9B") and not tk.is_free_tier("org/free-model")

    def test_priced_at_zero_without_a_cap(self, no_sdk):
        plan = tk.build_tinker_plan(make_config(base_model=FREE), settings=live_settings(live=True))
        assert plan.free_tier and plan.pricing["free_tier"]
        assert plan.est_cost_usd == plan.est_cost_usd_upper == 0.0
        assert plan.cost_cap_usd == 0.0 and plan.cost_cap_source == "free_tier"
        assert plan.cost_check is None

    def test_free_tier_even_for_unlisted_model(self, no_sdk):
        plan = tk.build_tinker_plan(make_config(base_model="org/new-model:free"), settings=live_settings())
        assert plan.pricing is not None and plan.est_cost_usd == 0.0 and plan.cost_check is None

    def test_explicit_cap_still_wins(self):
        cfg = make_config(base_model=FREE, remote={"enabled": True, "provider": "tinker", "max_cost_usd": 2.0})
        assert tk.resolve_cost_cap(cfg, live_settings()) == (2.0, "job")

    def test_rank_limit(self, no_sdk):
        with pytest.raises(tk.TinkerUnsupportedConfig, match="maximum LoRA rank of 64"):
            tk.build_tinker_plan(make_config(base_model=FREE, lora_r=128), settings=live_settings())
        tk.build_tinker_plan(make_config(base_model=FREE, lora_r=64), settings=live_settings())
        tk.build_tinker_plan(make_config(lora_r=128), settings=live_settings())   # paid: no limit here

    def test_preflight(self):
        from src.preflight_checks import PreflightValidator
        v = PreflightValidator()
        v._check_tinker_config(make_config(base_model=FREE, lora_r=32), live_settings(live=True), {})
        assert not v.errors, v.errors
        assert any("Free-tier" in w for w in v.warnings)
        v = PreflightValidator()
        v._check_tinker_config(make_config(base_model=FREE, lora_r=128), live_settings(live=True), {})
        assert any("maximum LoRA rank" in e for e in v.errors)

    def test_free_live_run_without_cap_completes(self, monkeypatch):
        log, sent = [], []
        monkeypatch.setitem(sys.modules, "tinker", recording_sdk(log, sent, hosted=[FREE],
                                                                 tinker_tokenizer=CharTokenizer()))
        jobs = FakeJobs()
        tk.run_training_tinker("j", make_config(base_model=FREE, lora_r=64), jobs,
                               settings=live_settings(live=True),
                               tokenizer_loader=lambda c: CharTokenizer(), rows_loader=lambda c, u, t: ROWS)
        assert jobs.last("status") == "completed", jobs.updates
        assert jobs.last("metrics")["tinker"]["est_cost_usd_spent"] == 0.0


# ---------------------------------------------------------------- 3. timeouts, 402

class HangingClient(FakeTrainingClient):
    hang = ()                       # call names whose futures never resolve
    never = threading.Event()

    def _maybe(self, name, value):
        if name in self.hang:
            return SimpleNamespace(result=lambda: self.never.wait())
        return value

    def forward_backward(self, data, loss_fn):
        return self._maybe("forward_backward", super().forward_backward(data, loss_fn))

    def optim_step(self, adam):
        return self._maybe("optim_step", super().optim_step(adam))

    def save_state(self, name):
        return self._maybe("save_state", super().save_state(name))


class TestTimeoutsAndBilling:
    def _run(self, monkeypatch, hang=(), error=None, mode="sft"):
        log = []
        mod = make_fake_sdk(log)
        Base = mod.ServiceClient

        class Client(HangingClient):
            pass
        Client.hang = tuple(hang)

        class Service(Base):
            def create_lora_training_client(self, **kw):
                if error is not None:
                    raise error
                return _Future(Client(log))
        mod.ServiceClient = Service
        monkeypatch.setitem(sys.modules, "tinker", mod)
        monkeypatch.setattr(tk, "RESCUE_SAVE_TIMEOUT_SECONDS", 0.2)
        jobs = FakeJobs()
        settings = live_settings(live=True, cap=100.0)
        settings.tinker_step_timeout_seconds = 0.2
        tk.run_training_tinker("j", make_config(training_mode=mode), jobs, settings=settings,
                               tokenizer_loader=lambda c: CharTokenizer(), rows_loader=lambda c, u, t: ROWS)
        return log, jobs

    @pytest.mark.parametrize("hang", ["forward_backward", "optim_step"])
    def test_hung_step_saves_state_and_stops(self, monkeypatch, hang):
        # Like a user stop: the rescue save_state works, so the job ends stopped with a path.
        log, jobs = self._run(monkeypatch, hang=[hang])
        assert jobs.last("status") == "stopped", jobs.updates
        error = jobs.last("error")
        assert f"didn't answer '{hang}" in error and "0.2s" in error and "saved for resume" in error
        assert jobs.last("metrics")["tinker"]["state_path"].startswith("tinker://")
        assert ("save_state", "tinker-test") in log
        assert not [e for e in log if e[0] == "save_weights_for_sampler"]

    def test_hung_step_and_hung_rescue_save_fails(self, monkeypatch):
        log, jobs = self._run(monkeypatch, hang=["forward_backward", "save_state"])
        assert jobs.last("status") == "failed", jobs.updates
        error = jobs.last("error")
        assert "didn't answer 'forward_backward" in error and "402" in error
        assert "were not saved" in error

    def test_hung_final_save_fails_the_job(self, monkeypatch):
        log, jobs = self._run(monkeypatch, hang=["save_state"])
        assert jobs.last("status") == "failed", jobs.updates
        assert "didn't answer 'save_state'" in jobs.last("error")

    def test_402_is_reported_as_billing_blocked(self, monkeypatch):
        class BillingError(Exception):
            status_code = 402
        log, jobs = self._run(monkeypatch, error=BillingError("Payment Required"))
        assert jobs.last("status") == "failed"
        assert "HTTP 402 (billing blocked)" in jobs.last("error") and "Payment Required" in jobs.last("error")

    def test_402_found_in_cause_chain(self):
        class APIStatusError(Exception):
            def __init__(self, msg, status_code):
                super().__init__(msg)
                self.status_code = status_code
        try:
            try:
                raise APIStatusError("payment required", 402)
            except APIStatusError as inner:
                raise RuntimeError("request failed") from inner
        except RuntimeError as outer:
            assert tk.is_billing_error(outer)
        assert not tk.is_billing_error(APIStatusError("nope", 429))

    def test_402_from_capabilities_is_not_swallowed(self):
        class BillingError(Exception):
            status_code = 402

        def caps():
            raise BillingError("blocked")
        with pytest.raises(BillingError):
            tk.check_model_hosted(SimpleNamespace(get_server_capabilities=caps), "org/M", timeout=5)

    def test_step_timeout_setting_exists(self):
        from config import Settings
        assert Settings.model_fields["tinker_step_timeout_seconds"].default == tk.STEP_TIMEOUT_SECONDS


# ---------------------------------------------------------------- 4. reasoning_effort

class TestReasoningEffort:
    @pytest.mark.parametrize("value, expected", [(None, None), (0.0, 0.0), ("0.5", 0.5), ("low", "low"),
                                                 ("", None)])
    def test_config_field(self, value, expected):
        fmt = merlina.DatasetFormat(format_type="tokenizer", reasoning_effort=value)
        assert fmt.reasoning_effort == expected

    def test_default_is_unset(self):
        assert merlina.DatasetFormat().reasoning_effort is None

    def test_passed_to_template_only_when_set(self):
        tok = TemplateTokenizer()
        get_formatter("tokenizer", tokenizer=tok).format(ROW)
        assert all("reasoning_effort" not in c for c in tok.calls)
        tok = TemplateTokenizer()
        out = get_formatter("tokenizer", tokenizer=tok, reasoning_effort="low").format(ROW)
        assert tok.calls and all(c["reasoning_effort"] == "low" for c in tok.calls)
        assert "Thinking effort level: low" in out["prompt"]

    def test_plan_records_effort_and_notes_template_default(self, monkeypatch, no_sdk):
        cfg = make_config(dataset={**make_config().dataset.model_dump(), "format": {"format_type": "tokenizer"}})
        jobs = FakeJobs()
        tk.run_training_tinker("j", cfg, jobs, settings=live_settings(live=False),
                               tokenizer_loader=lambda c: TemplateTokenizer(),
                               rows_loader=lambda c, u, t: rendered_rows(c, t))
        plan = jobs.last("metrics")["tinker_plan"]
        assert plan["rendering"]["reasoning_effort"] is None
        assert any("template's default effort" in w for w in plan["warnings"])

        jobs = FakeJobs()
        tk.run_training_tinker("j", tokenizer_cfg(), jobs, settings=live_settings(live=False),
                               tokenizer_loader=lambda c: TemplateTokenizer(),
                               rows_loader=lambda c, u, t: rendered_rows(c, t))
        plan = jobs.last("metrics")["tinker_plan"]
        assert plan["rendering"]["reasoning_effort"] == 0.0
        assert not any("template's default effort" in w for w in plan["warnings"])


class ThinkingTemplateTokenizer(TemplateTokenizer):
    """Template that, like Qwen3's, injects an empty think block when thinking is off."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False,
                            enable_thinking=None, **kwargs):
        out = super().apply_chat_template(messages, tokenize=tokenize,
                                          add_generation_prompt=add_generation_prompt, **kwargs)
        self.calls[-1] = {"enable_thinking": enable_thinking, **kwargs}
        return out + ("" if enable_thinking else "<think></think>")


class TestRenderOptionsEverywhere:
    """Local runners, worker, preview and Tinker pass the same rendering options."""

    ROWS = [ROW, {**ROW, "reasoning": "2 plus 2"}, {**ROW, "chosen": "<think>x</think>4"}]

    def test_defaults_are_byte_identical_to_the_old_runner_call(self):
        opts = tk_formatter_options(merlina.DatasetFormat(format_type="tokenizer"))
        assert opts == {"enable_thinking": True, "auto_detect_thinking": True, "reasoning_effort": None}
        old_tok, new_tok = ThinkingTemplateTokenizer(), ThinkingTemplateTokenizer()
        old = get_formatter("tokenizer", tokenizer=old_tok)              # what the runners used to do
        new = get_formatter("tokenizer", tokenizer=new_tok, **opts)
        for row in self.ROWS:
            assert new.format(row) == old.format(row)
        assert new_tok.calls == old_tok.calls                             # same template kwargs too

    def test_non_defaults_reach_the_template(self):
        fmt = merlina.DatasetFormat(format_type="tokenizer", enable_thinking=False,
                                    auto_detect_thinking=False, reasoning_effort="low")
        tok = ThinkingTemplateTokenizer()
        get_formatter("tokenizer", tokenizer=tok, **tk_formatter_options(fmt)).format(self.ROWS[1])
        assert tok.calls and all(c == {"enable_thinking": False, "reasoning_effort": "low"} for c in tok.calls)

    @pytest.mark.parametrize("path", ["src/training_runner.py", "src/train_worker.py",
                                      "src/remote/providers/tinker.py"])
    def test_training_paths_use_the_shared_options(self, path):
        source = (Path(__file__).parent.parent / path).read_text()
        assert "**formatter_options(" in source


# ---------------------------------------------------------------- 5. truncation

class LocalCharTokenizer(CharTokenizer):
    """CharTokenizer that the local runners' encoder can also drive."""
    bos_token_id = None
    eos_token_id = None

    def __call__(self, text, add_special_tokens=True):
        if isinstance(text, str):
            return {"input_ids": self.encode(text)}
        return {"input_ids": [self.encode(t) for t in text]}


LONG = [{"prompt": "SYSTEM-" + "x" * 40 + "-END", "chosen": "abcdef", "rejected": "uvw"},
        {"prompt": "short", "chosen": "ok", "rejected": "no"}]
# The same shape at a max_length TrainingConfig accepts (>= 512).
LONG_512 = [{**LONG[0], "prompt": "SYSTEM-" + "x" * 700 + "-END"}, LONG[1]]


class TestTruncation:
    def test_default_matches_local_default(self):
        assert merlina.TrainingConfig.model_fields["prompt_truncation"].default == DEFAULT_PROMPT_TRUNCATION
        assert tk.rendering_info(make_config())["prompt_truncation"] == "keep_end"

    @pytest.mark.parametrize("mode", ["keep_end", "keep_start"])
    @pytest.mark.parametrize("max_prompt_length", [None, 10])
    def test_same_tokens_as_the_local_encoder(self, mode, max_prompt_length):
        tok = LocalCharTokenizer()
        ex, stats = tk.tokenize_rows(LONG, tok, "sft", 24, max_prompt_length=max_prompt_length,
                                     prompt_truncation=mode)
        from src.prompt_budget import resolve_prompt_budget
        for row, seq in zip(LONG, ex):
            budget = max_prompt_length or resolve_prompt_budget(len(row["chosen"]), 24, None)
            local = encode_prompt_response_keep_end(tok, row["prompt"], row["chosen"], max_length=24,
                                                    max_prompt_length=budget, prompt_truncation=mode)
            assert seq.tokens == local["input_ids"]
            assert seq.weights == [0.0 if l == -100 else 1.0 for l in local["labels"]][1:]
        assert stats.prompts_truncated == 1 and stats.truncated_rows == 1

    def test_keep_start_keeps_the_system_prompt(self):
        ex, _ = tk.tokenize_rows(LONG, CharTokenizer(), "sft", 24, prompt_truncation="keep_start")
        assert "".join(map(chr, ex[0].tokens)).startswith("SYSTEM-")
        ex, _ = tk.tokenize_rows(LONG, CharTokenizer(), "sft", 24)
        assert "".join(map(chr, ex[0].tokens)).startswith("x") and "-END" in "".join(map(chr, ex[0].tokens))

    def test_drop_removes_rows_and_counts_them(self):
        ex, stats = tk.tokenize_rows(LONG, CharTokenizer(), "dpo", 24, prompt_truncation="drop")
        assert len(ex) == 1 and stats.dropped_rows == 1 and stats.prompts_truncated == 1
        assert stats.prompt_budget["truncation_side"] == "drop"

    def test_dpo_pair_shares_one_prompt(self):
        ex, _ = tk.tokenize_rows(LONG, CharTokenizer(), "dpo", 24)
        chosen, rejected = ex[0]
        n = len(chosen.tokens) - len("abcdef")
        assert chosen.tokens[:n] == rejected.tokens[:n]

    def test_explicit_max_prompt_length_cuts_response(self):
        ex, stats = tk.tokenize_rows(LONG, CharTokenizer(), "sft", 24, max_prompt_length=20)
        assert len(ex[0].tokens) == 24 and stats.responses_truncated == 1

    def test_stats_reach_the_plan(self, no_sdk):
        _, stats = tk.tokenize_rows(LONG_512, CharTokenizer(), "sft", 512)
        plan = tk.build_tinker_plan(make_config(max_length=512), settings=live_settings(), dataset_stats=stats)
        assert plan.prompt_budget["prompts_truncated"] == 1
        assert any("Prompt budget" in w for w in plan.warnings)

    def test_tolerance_refuses_live_run_before_sdk(self, no_sdk):
        jobs = FakeJobs()
        tk.run_training_tinker("j", make_config(max_length=512), jobs,
                               settings=live_settings(live=True, cap=100.0),
                               tokenizer_loader=lambda c: CharTokenizer(), rows_loader=lambda c, u, t: LONG_512)
        assert jobs.last("status") == "failed"
        assert "prompt_truncation_tolerance" in jobs.last("error") and "Nothing was sent" in jobs.last("error")

    def test_tolerance_is_a_warning_in_dry_run(self, no_sdk):
        jobs = FakeJobs()
        tk.run_training_tinker("j", make_config(max_length=512), jobs, settings=live_settings(live=False),
                               tokenizer_loader=lambda c: CharTokenizer(), rows_loader=lambda c, u, t: LONG_512)
        assert jobs.last("status") == "stopped"
        assert any("A live run would be refused" in w
                   for w in jobs.last("metrics")["tinker_plan"]["warnings"])

    def test_tolerance_can_be_relaxed(self, monkeypatch):
        log, sent = [], []
        monkeypatch.setitem(sys.modules, "tinker", recording_sdk(log, sent, tinker_tokenizer=CharTokenizer()))
        jobs = FakeJobs()
        tk.run_training_tinker("j", make_config(max_length=512, prompt_truncation_tolerance=1.0), jobs,
                               settings=live_settings(live=True, cap=100.0),
                               tokenizer_loader=lambda c: CharTokenizer(), rows_loader=lambda c, u, t: LONG_512)
        assert jobs.last("status") == "completed", jobs.updates


# ---------------------------------------------------------------- 7. loss mask

class TestLossMask:
    def _trained(self, seq):
        return [t for t, w in zip(seq.targets, seq.weights) if w]

    @pytest.mark.parametrize("mode", ["sft", "dpo"])
    def test_only_completion_tokens_carry_weight(self, mode):
        tok = TemplateTokenizer()
        row = get_formatter("tokenizer", tokenizer=tok, strict=True, reasoning_effort=0.0).format(ROW)
        ex, _ = tk.tokenize_rows([row], tok, mode, 4096)
        seqs = ex[0] if mode == "dpo" else (ex[0],)
        prompt_ids = tok.encode(row["prompt"])
        for seq, key in zip(seqs, ("chosen", "rejected")):
            assert seq.tokens[:len(prompt_ids)] == prompt_ids
            assert self._trained(seq) == tok.encode(row[key])
            assert seq.weights == [0.0] * (len(prompt_ids) - 1) + [1.0] * len(tok.encode(row[key]))
            assert self._trained(seq)[:2] == [1002, 1003]           # model header ...
            assert self._trained(seq)[-2:] == [1004, 1005]          # ... through the end tokens
        # and the split re-joins to the template's own full rendering
        full = tok.apply_chat_template([{"role": "system", "content": ROW["system"]},
                                        {"role": "user", "content": ROW["prompt"]},
                                        {"role": "assistant", "content": ROW["chosen"]}],
                                       reasoning_effort=0.0)
        assert seqs[0].tokens == tok.encode(full)


INKLING_CHECK = r"""
import sys
sys.path.insert(0, sys.argv[1])
try:
    from transformers import AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini", local_files_only=True)
    except Exception:
        tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
    assert tok.chat_template
except Exception as e:
    print("unavailable:", e)
    sys.exit(77)

from dataset_handlers.formatters import get_formatter
from src.remote.providers import tinker as tk

row = {"system": "You are terse.", "prompt": "What is 2+2?", "chosen": "4", "rejected": "5"}
msgs = [{"role": "system", "content": row["system"]}, {"role": "user", "content": row["prompt"]}]
enc = lambda s: tok.encode(s, add_special_tokens=False)
END = "<|end_message|><|content_model_end_sampling|>"

for effort, shown in ((0.0, "0"), ("low", "0.2"), (None, "0.9")):
    out = get_formatter("tokenizer", tokenizer=tok, strict=True, reasoning_effort=effort).format(row)
    assert f"Thinking effort level: {shown}<|end_message|>" in out["prompt"], out["prompt"]
    kw = {} if effort is None else {"reasoning_effort": effort}
    for mode in ("sft", "dpo"):
        ex, stats = tk.tokenize_rows([out], tok, mode, 4096)
        seqs = ex[0] if mode == "dpo" else (ex[0],)
        p = enc(out["prompt"])
        for seq, key in zip(seqs, ("chosen", "rejected")):
            trained = [t for t, w in zip(seq.targets, seq.weights) if w]
            assert seq.tokens[:len(p)] == p
            assert seq.weights == [0.0] * (len(p) - 1) + [1.0] * (len(seq.tokens) - len(p)), seq.weights
            assert trained == enc(out[key])
            assert tok.decode(trained) == "<|message_model|><|content_text|>" + row[key] + END, tok.decode(trained)
            native = tok.apply_chat_template(msgs + [{"role": "assistant", "content": row[key]}],
                                             tokenize=False, **kw)
            assert seq.tokens == enc(native), "split doesn't re-join to the native rendering"
print("ok")
"""


class TestRealInklingTokenizer:
    def test_inkling_render_and_mask(self):
        root = str(Path(__file__).parent.parent)
        try:
            proc = subprocess.run([sys.executable, "-c", INKLING_CHECK, root], capture_output=True,
                                  text=True, timeout=300, cwd=root)
        except subprocess.TimeoutExpired:
            pytest.skip("Inkling-2-Mini tokenizer download timed out")
        if proc.returncode == 77:
            pytest.skip("Inkling-2-Mini tokenizer unavailable: " + proc.stdout.strip()[-200:])
        assert proc.returncode == 0 and "ok" in proc.stdout, proc.stdout + proc.stderr


COOKBOOK_CHECK = r"""
import sys
sys.path.insert(0, sys.argv[1])
try:
    from tinker_cookbook import renderers
    from tinker_cookbook.renderers import TrainOnWhat
    from tinker_cookbook.tokenizer_utils import get_tokenizer as cookbook_tokenizer
    from transformers import AutoTokenizer
    try:
        hf = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini", local_files_only=True)
    except Exception:
        hf = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
    tml = cookbook_tokenizer("thinkingmachines/Inkling-2-Mini")
    renderer = renderers.get_renderer("tml_v0", tml)
except Exception as e:
    print("unavailable:", type(e).__name__, e)
    sys.exit(77)

from dataset_handlers.formatters import get_formatter
from src.remote.providers import tinker as tk

rows = []
for i in range(12):
    rows.append({
        "system": ["", "You are a helpful wizard.", "Reponds en francais. 日本語も可。"][i % 3],
        "prompt": [f"What is {i} + {i}?", "Héllo wörld ✨ 漢字 🙂", "Code:\n\tdef f(x):\n\t\treturn x",
                   "  leading and trailing  "][i % 4],
        "chosen": [f"{i} + {i} = {2 * i}.", "Bonjour 🌍!", "Sure.\n\n```python\nprint(1)\n```",
                   "Trailing newline\n"][i % 4],
        "rejected": "I don't know." if i % 2 else "Nope 🙃",
    })

def cookbook(row, side, effort):
    msgs = ([{"role": "system", "content": row["system"]}] if row["system"] else []) + [
        {"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": row[side]}]
    kw = {} if effort is None else {"effort": effort}
    model_input, weights = renderer.build_supervised_example(msgs, TrainOnWhat.LAST_ASSISTANT_MESSAGE, **kw)
    return model_input.to_ints(), [float(w) for w in weights.tolist()][1:]

compared = 0
for effort in (0.0, None):
    fmt = get_formatter("tokenizer", tokenizer=hf, strict=True, reasoning_effort=effort)
    formatted = [fmt.format(r) for r in rows]
    for mode in ("sft", "dpo"):
        examples, stats = tk.tokenize_rows(formatted, hf, mode, 8192)
        assert len(examples) == len(rows) and not stats.truncated_rows
        for row, ex in zip(rows, examples):
            seqs = ex if mode == "dpo" else (ex,)
            for side, seq in zip(("chosen", "rejected"), seqs):
                ids, weights = cookbook(row, side, effort)
                assert seq.tokens == ids, (effort, mode, side, hf.decode(seq.tokens), tml.decode(ids))
                assert seq.weights == weights, (effort, mode, side)
                compared += 1
    # The tml-style Tinker tokenizer (special tokens encoded as text) passes the parity check.
    result = tk.check_tokenizer_parity(hf, tml, tk._parity_samples(formatted, limit=len(formatted)))
    assert result.special_check.startswith("matched"), result

print(f"ok: {compared} sequences identical to the tml_v0 renderer; parity: {result.summary()}")
"""


class TestCookbookRendererParity:
    """The Tinker tokenize path vs tinker_cookbook's tml_v0 renderer for Inkling (ids + weights)."""

    def test_matches_tml_v0_renderer(self):
        root = str(Path(__file__).parent.parent)
        try:
            proc = subprocess.run([sys.executable, "-c", COOKBOOK_CHECK, root], capture_output=True,
                                  text=True, timeout=300, cwd=root)
        except subprocess.TimeoutExpired:
            pytest.skip("Inkling-2-Mini tokenizer download timed out")
        if proc.returncode == 77:
            pytest.skip("tinker_cookbook or the Inkling-2-Mini tokenizer unavailable: "
                        + proc.stdout.strip()[-200:])
        assert proc.returncode == 0 and "ok:" in proc.stdout, proc.stdout + proc.stderr
        print(proc.stdout.strip().splitlines()[-1])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
