"""
Tinker: multi-turn and tool-call rows with per-assistant-turn loss masks, the training run id,
train_unembed / "all-linear", and the plan's render preview.

Fake chat templates exercise the span logic in-process (conftest mocks transformers). The
tinker-cookbook parity check runs the real Inkling-2-Mini tokenizer and the cookbook's tml_v0
renderer in a fresh interpreter, and skips only when either can't be loaded.

Run standalone: python -m pytest tests/test_tinker_conversations.py
"""

import functools
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import merlina
from src.prompt_budget import PromptTruncationError
from src.remote.providers import ProviderError
from src.remote.providers import tinker as tk
from src.remote.providers import tinker_conversations as tc
from tests.test_remote_provider_tinker import (FakeJobs, FakeTrainingClient, live_settings,  # noqa: F401
                                               make_config, no_sdk)
from tests.test_tinker_render import TemplateTokenizer, recording_sdk


# ---------------------------------------------------------------- fake templates

class ChatMLTokenizer:
    """ChatML-shaped template: the assistant header sits in the generation prompt.

    ``strip_old_reasoning`` mimics Qwen3-style templates, which drop ``reasoning_content``
    from assistant turns before the last user message, i.e. rewrite earlier turns.
    """
    SPECIALS = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"]
    chat_template = "{# fake chatml #}"
    name_or_path = "fake/chatml"
    bos_token_id = None

    def __init__(self, strip_old_reasoning=False):
        self.strip_old_reasoning = strip_old_reasoning
        self.calls = []

    @property
    def all_special_tokens(self):
        return list(self.SPECIALS)

    def convert_tokens_to_ids(self, token):
        return 1000 + self.SPECIALS.index(token)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False,
                            enable_thinking=None, tools=None, **kwargs):
        self.calls.append({"tools": tools, "enable_thinking": enable_thinking, **kwargs})
        if not messages:
            raise ValueError("empty conversation")
        last_user = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
        out = ""
        if tools:
            out += "<|im_start|>system\n# Tools " + json.dumps(tools, sort_keys=True) + "<|im_end|>\n"
        for i, m in enumerate(messages):
            body = m.get("content") or ""
            if m["role"] == "assistant":
                reasoning = m.get("reasoning_content")
                if reasoning and not (self.strip_old_reasoning and i < last_user):
                    body = f"<think>{reasoning}</think>" + body
                for call in m.get("tool_calls") or []:
                    args = call["function"]["arguments"]
                    if not isinstance(args, dict):
                        raise TypeError("arguments must be a mapping")
                    body += "<tool_call>" + json.dumps({"name": call["function"]["name"],
                                                        "arguments": args}, sort_keys=True) + "</tool_call>"
            out += f"<|im_start|>{m['role']}\n{body}<|im_end|>\n"
        if add_generation_prompt:
            out += "<|im_start|>assistant\n"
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

    def decode(self, ids, **kwargs):
        return "".join(self.SPECIALS[t - 1000] if t >= 1000 else chr(t) for t in ids)


class InklingLikeTokenizer:
    """Plain characters, Inkling's block layout: tool declaration first, an effort block
    before the first non-system message, tool headers named from ``name`` or by
    looking the ``tool_call_id`` up (as the HF Inkling template does)."""
    chat_template = "{# fake inkling #}"
    name_or_path = "thinkingmachines/Fake"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False,
                            enable_thinking=None, tools=None, **kwargs):
        if not messages:
            raise ValueError("empty conversation")
        out = f"[T{json.dumps(tools, sort_keys=True)}]" if tools else ""
        effort = False
        for m in messages:
            if not effort and m["role"] != "system":
                out += "[E]"
                effort = True
            if m["role"] == "tool":
                name = m.get("name") or next(
                    (c["function"]["name"] for p in messages for c in p.get("tool_calls") or []
                     if c.get("id") and c["id"] == m.get("tool_call_id")), "")
                out += f"[tool:{name}]{m['content']}[/]"
            elif m["role"] == "assistant":
                calls = "".join(f"<{c['function']['name']}>" for c in m.get("tool_calls") or [])
                out += f"[A]{m.get('content') or ''}{calls}[/][END]"
            else:
                out += f"[{m['role'][0].upper()}]{m['content']}[/]"
        if not effort:
            out += "[E]"
        return out

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids, **kwargs):
        return "".join(chr(t) for t in ids)


def S(t):
    return {"role": "system", "content": t}


def U(t):
    return {"role": "user", "content": t}


def A(t, **kw):
    return {"role": "assistant", "content": t, **kw}


def call(i, name, args):
    return {"id": i, "type": "function", "function": {"name": name, "arguments": args}}


TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
MULTI = {"messages": [S("Be nice."), U("Hi"), A("Hello!"), U("How are you?"), A("Fine.")]}
TOOL_ROW = {"messages": [U("Weather?"), A(None, tool_calls=[call("c1", "get_weather", '{"city": "Oslo"}')]),
                         {"role": "tool", "tool_call_id": "c1", "name": "get_weather", "content": "-3C"},
                         A("It is -3C.")],
            "tools": json.dumps(TOOLS)}


def trained_text(tok, seq):
    """The trained target tokens, decoded per contiguous run."""
    runs, cur = [], []
    for t, w in zip(seq.targets, seq.weights):
        if w:
            cur.append(t)
        elif cur:
            runs.append(tok.decode(cur))
            cur = []
    if cur:
        runs.append(tok.decode(cur))
    return runs


def sft(rows, tok=None, train_on="all_assistant", max_length=4096, truncation=None, **renderer_kw):
    tok = tok or ChatMLTokenizer()
    renderer = tc.ConversationRenderer(tokenizer=tok, **renderer_kw)
    return tc.tokenize_conversations(rows, renderer, "sft", max_length, train_on=train_on,
                                     prompt_truncation=truncation)


# ---------------------------------------------------------------- 1. per-turn masks

class TestPerTurnMask:
    def test_every_assistant_turn_trained_nothing_else(self):
        tok = ChatMLTokenizer()
        (seq,), report, _ = sft([MULTI], tok)
        assert trained_text(tok, seq) == ["Hello!<|im_end|>\n", "Fine.<|im_end|>\n"]
        assert report["assistant_turns_trained"] == 2 and report["rows_trained"] == 1
        # the whole conversation is one sequence, rendered once by the template
        full = tok.apply_chat_template(MULTI["messages"])
        assert seq.tokens == tok.encode(full) and len(seq.weights) == len(seq.tokens) - 1

    def test_last_assistant_only(self):
        tok = ChatMLTokenizer()
        (seq,), report, _ = sft([MULTI], tok, train_on="last_assistant")
        assert trained_text(tok, seq) == ["Fine.<|im_end|>\n"]
        assert report["train_on"] == "last_assistant"

    def test_tool_calls_and_results(self):
        tok = ChatMLTokenizer()
        (seq,), report, _ = sft([TOOL_ROW], tok)
        runs = trained_text(tok, seq)
        assert runs == ['<tool_call>{"arguments": {"city": "Oslo"}, "name": "get_weather"}</tool_call><|im_end|>\n',
                        "It is -3C.<|im_end|>\n"]
        text = tok.decode(seq.tokens)
        assert "# Tools" in text and "-3C<|im_end|>" in text      # schemas and result present ...
        assert not any("Tools" in r or "<|im_start|>tool" in r for r in runs)   # ... never trained
        assert tok.calls[-1]["tools"] == TOOLS                  # JSON-string tools parsed

    def test_reasoning_turns_and_options_reach_the_template(self):
        tok = ChatMLTokenizer()
        row = {"messages": [U("Q"), A("A1", reasoning_content="r1"), U("Q2"), A("A2", reasoning_content="r2")]}
        (seq,), _, _ = sft([row], tok, template_kwargs={"reasoning_effort": 0.0})
        assert trained_text(tok, seq) == ["<think>r1</think>A1<|im_end|>\n", "<think>r2</think>A2<|im_end|>\n"]
        assert all(c["reasoning_effort"] == 0.0 and c["enable_thinking"] is True for c in tok.calls)
        sft([MULTI], tok)
        assert tok.calls[-1]["enable_thinking"] is False      # auto: no reasoning in the row

    def test_template_that_rewrites_earlier_turns_is_an_error_not_a_guess(self):
        tok = ChatMLTokenizer(strip_old_reasoning=True)
        row = {"messages": [U("Q"), A("A1", reasoning_content="r1"), U("Q2"), A("A2", reasoning_content="r2")]}
        examples, report, _ = sft([row], tok)
        assert examples == [] and report["render_errors"] == 1
        assert "not a prefix" in report["errors"][0] and "assistant message 1" in report["errors"][0]
        # the last turn alone is well-defined: its prefix renders like the full conversation
        (seq,), report, _ = sft([row], tok, train_on="last_assistant")
        assert trained_text(tok, seq) == ["<think>r2</think>A2<|im_end|>\n"] and not report["render_errors"]

    def test_single_turn_matches_the_flat_path(self):
        from dataset_handlers import get_formatter
        tok = TemplateTokenizer()      # Inkling-shaped: header inside the completion
        flat = get_formatter("tokenizer", tokenizer=tok, strict=True, reasoning_effort=0.0).format(
            {"system": "You are terse.", "prompt": "What is 2+2?", "chosen": "4"})
        (flat_seq,), _ = tk.tokenize_rows([flat], tok, "sft", 4096)
        (conv_seq,), _, _ = sft([{"messages": [S("You are terse."), U("What is 2+2?"), A("4")]}], tok,
                                template_kwargs={"reasoning_effort": 0.0})
        assert (conv_seq.tokens, conv_seq.weights) == (flat_seq.tokens, flat_seq.weights)

    def test_trailing_turns_after_the_last_assistant_are_dropped(self):
        tok = ChatMLTokenizer()
        (seq,), _, _ = sft([{"messages": MULTI["messages"] + [U("Bye")]}], tok)
        assert "Bye" not in tok.decode(seq.tokens)

    def test_arrow_style_none_fields_are_ignored(self):
        tok = ChatMLTokenizer()
        filled = [{"role": m["role"], "content": m["content"], "tool_calls": None, "name": None,
                   "tool_call_id": None, "reasoning_content": None} for m in MULTI["messages"]]
        (a,), _, _ = sft([{"messages": filled, "tools": None}], tok)
        (b,), _, _ = sft([MULTI], tok)
        assert (a.tokens, a.weights) == (b.tokens, b.weights)

    @pytest.mark.parametrize("messages, message", [
        ([U("x"), {"role": "narrator", "content": "y"}], "unknown role"),
        ([U("x"), A(None, tool_calls=[call("c", "f", "{not json")])], "not valid JSON"),
        ([U("x"), A(None, tool_calls=[call("c", "f", "[1]")])], "JSON object"),
        ([U("x"), A(None)], "no content, reasoning or tool calls"),
        ([U("x"), {"role": "user", "content": "y", "reasoning_content": "z"}], "only assistant"),
        ([S("x"), U("y")], "no assistant message"),
        ("not a list", "non-empty list"),
    ])
    def test_bad_rows_are_counted_errors(self, messages, message):
        examples, report, _ = sft([{"messages": messages}, MULTI])
        assert len(examples) == 1 and report["render_errors"] == 1
        assert message in report["errors"][0] and report["errors"][0].startswith("row 0:")

    def test_train_on_is_validated(self):
        with pytest.raises(ValueError, match="train_on"):
            sft([MULTI], train_on="everything")


# ---------------------------------------------------------------- 2. plain template, Tinker's ids

class TestPlainTemplate:
    """Inkling renders with its HF template as is: no per-model reordering or renaming."""

    def _text(self, row):
        tok = InklingLikeTokenizer()
        (seq,), report, _ = sft([row], tok)
        return tok.decode(seq.tokens), report

    def test_tool_declaration_stays_first(self):
        text, _ = self._text({"messages": [S("Sys"), U("Hi"), A("Yo")], "tools": TOOLS})
        assert text == f"[T{json.dumps(TOOLS, sort_keys=True)}]" + "[S]Sys[/][E][U]Hi[/][A]Yo[/][END]"

    def test_tool_names_resolve_from_the_call_id(self):
        row = {"messages": [U("Hi"), A(None, tool_calls=[call("c1", "get_weather", {})]),
                            {"role": "tool", "tool_call_id": "c1", "content": "ok"}, A("Done")]}
        text, report = self._text(row)
        assert "[tool:get_weather]ok" in text and "tool_results_without_name" not in report

    def test_renderer_has_no_layout_switch(self):
        assert not hasattr(tc, "cookbook_layout")
        assert "layout" not in tc.ConversationRenderer.__dataclass_fields__


class FakeTml:
    """Tinker-style tokenizer: specials only via encode_special (bare names), and a
    pre-tokenizer that splits "++" differently from the HF-style fakes ("++" is one token)."""
    SPECIALS = {"message_user": 5000, "end_message": 5001}

    def encode_ordinary(self, text):
        ids, i = [], 0
        while i < len(text):
            if text.startswith("++", i):
                ids.append(7000)
                i += 2
            else:
                ids.append(ord(text[i]))
                i += 1
        return ids

    def encode_special(self, name):
        return self.SPECIALS[name]

    def decode(self, ids):
        return "".join("++" if t == 7000 else chr(t) for t in ids)


class HFStyle:
    chat_template = "{# x #}"
    name_or_path = "thinkingmachines/Fake"
    bos_token = None
    all_special_tokens = ["<|message_user|>", "<|end_message|>", "<|not_in_tinker|>"]

    def encode(self, text, add_special_tokens=False):
        ids, i = [], 0
        while i < len(text):
            for k, tok in enumerate(self.all_special_tokens):
                if text.startswith(tok, i):
                    ids.append((5000, 5001, 1002)[k])   # same special ids as FakeTml
                    i += len(tok)
                    break
            else:
                ids.append(ord(text[i]))
                i += 1
        return ids

    def apply_chat_template(self, messages, **kw):
        return "".join(f"<|message_user|>{m['content']}<|end_message|>" for m in messages)


class TestTinkerIds:
    def _tok(self):
        return tk.TinkerIdsTokenizer(HFStyle(), FakeTml(), "fake tml")

    def test_specials_and_plain_text_use_tinkers_ids(self):
        tok = self._tok()
        assert tok.encode("<|message_user|>a ++++ b<|end_message|>") == \
            [5000, ord("a"), ord(" "), 7000, 7000, ord(" "), ord("b"), 5001]
        assert tok.decode(tok.encode("<|message_user|>x++<|end_message|>")) == "<|message_user|>x++<|end_message|>"
        assert tok.convert_tokens_to_ids("<|end_message|>") == 5001
        assert tok("<|end_message|>") == {"input_ids": [5001]}

    def test_specials_tinker_doesnt_know_stay_text(self):
        assert self._tok().encode("<|not_in_tinker|>") == [ord(c) for c in "<|not_in_tinker|>"]

    def test_everything_else_is_the_hf_tokenizer(self):
        tok = self._tok()
        assert tok.chat_template == "{# x #}" and tok.name_or_path == "thinkingmachines/Fake"
        assert tok.apply_chat_template([U("q")]) == "<|message_user|>q<|end_message|>"

    def test_only_thinkingmachines_models_are_wrapped(self, monkeypatch):
        monkeypatch.setattr(tk, "_tml_family_tokenizer", lambda repo: (FakeTml(), "fake tml"))
        hf = HFStyle()
        assert tk.with_tinker_ids(hf, "Qwen/Qwen3.5-9B") is hf
        wrapped = tk.with_tinker_ids(hf, "thinkingmachines/Inkling-2-Mini")
        assert isinstance(wrapped, tk.TinkerIdsTokenizer)
        assert tk.with_tinker_ids(wrapped, "thinkingmachines/Inkling-2-Mini") is wrapped
        assert tk.token_ids_source(wrapped, "thinkingmachines/Inkling-2-Mini")[1] is None

    def test_missing_tinker_tokenizer_is_a_plan_note(self, monkeypatch, no_sdk):
        monkeypatch.setattr(tk, "_tml_family_tokenizer", lambda repo: (None, None))
        cfg = make_config(base_model="thinkingmachines/Inkling-2-Mini:peft:65536:free", lora_r=32,
                          dataset={"source": {"source_type": "huggingface", "repo_id": "org/data"},
                                   "format": {"format_type": "raw"}})
        jobs = FakeJobs()
        tk.run_training_tinker("j", cfg, jobs, settings=live_settings(live=False),
                               tokenizer_loader=lambda c: HFStyle(),
                               rows_loader=lambda c, u, t: [{"prompt": "a", "chosen": "b"}])
        plan = jobs.last("metrics")["tinker_plan"]
        assert plan["rendering"]["token_ids"] == "HF tokenizer"
        assert any("isn't installed here" in w for w in plan["warnings"])

    def test_prepare_uses_tinker_ids_and_counts_differences(self, monkeypatch, no_sdk):
        monkeypatch.setattr(tk, "_tml_family_tokenizer", lambda repo: (FakeTml(), "fake tml"))
        cfg = make_config(base_model="thinkingmachines/Inkling-2-Mini", lora_r=32,
                          dataset={"source": {"source_type": "huggingface", "repo_id": "org/data"},
                                   "format": {"format_type": "raw"}})
        rows = [{"prompt": "<|message_user|>x ++++ y<|end_message|>", "chosen": "ok<|end_message|>"},
                {"prompt": "<|message_user|>plain<|end_message|>", "chosen": "fine<|end_message|>"}]
        prepared = tk.prepare_dataset(cfg, None, tokenizer_loader=lambda c: HFStyle(),
                                      rows_loader=lambda c, u, t: rows)
        assert isinstance(prepared.tokenizer, tk.TinkerIdsTokenizer)
        assert 7000 in prepared.examples[0].tokens and 5000 in prepared.examples[0].tokens
        assert prepared.token_ids.startswith("Tinker's tokenizer, fake tml")
        assert any(n.startswith("1 of 2 rendered sequences tokenize differently") for n in prepared.notes)
        assert prepared.parity_samples() == [r["prompt"] + r["chosen"] for r in rows]   # every row


# ---------------------------------------------------------------- 3. truncation + tolerance

LONG = {"messages": [U("q" * 20), A("a" * 20), U("r" * 20), A("b" * 20)]}


class TestTruncation:
    def _len(self, row):
        (seq,), _, _ = sft([row])
        return len(seq.tokens)

    @pytest.mark.parametrize("mode", [None, "keep_end", "drop"])
    def test_rows_that_dont_fit_are_dropped(self, mode):
        examples, report, _ = sft([LONG, MULTI], max_length=self._len(LONG) - 1, truncation=mode)
        assert len(examples) == 1 and report["rows_dropped_too_long"] == 1
        assert report["unusable_fraction"] == 0.5

    def test_keep_start_keeps_whole_turns_only(self):
        tok = ChatMLTokenizer()
        examples, report, _ = sft([LONG], tok, max_length=self._len(LONG) - 1, truncation="keep_start")
        (seq,) = examples
        assert report["rows_cut_to_fit"] == 1
        assert trained_text(tok, seq) == ["a" * 20 + "<|im_end|>\n"]       # first turn whole ...
        assert tok.decode(seq.tokens).endswith("a" * 20 + "<|im_end|>\n")   # ... nothing after it

    def test_keep_start_with_no_whole_turn_drops(self):
        examples, report, _ = sft([LONG], max_length=30, truncation="keep_start")
        assert examples == [] and report["rows_dropped_too_long"] == 1

    def test_tolerance(self):
        _, report, _ = sft([LONG, MULTI, {"messages": [U("x")]}], max_length=self._len(LONG) - 1)
        with pytest.raises(PromptTruncationError) as err:
            tc.check_report(report, 0.1)
        assert "2 of 3 conversation rows" in str(err.value) and "prompt_truncation_tolerance" in str(err.value)
        tc.check_report(report, 1.0)


# ---------------------------------------------------------------- 4. DPO

class TestDPO:
    def _pairs(self, rows, tok=None, max_length=4096):
        renderer = tc.ConversationRenderer(tokenizer=tok or ChatMLTokenizer())
        return tc.tokenize_conversations(rows, renderer, "dpo", max_length)

    @pytest.mark.parametrize("chosen", ["Yes.", A("Yes."), [A("Yes.")]])
    def test_response_shapes(self, chosen):
        tok = ChatMLTokenizer()
        row = {"prompt": [S("Sys"), U("Hi"), A("Hello."), U("Ok?")], "chosen": chosen, "rejected": "No."}
        [(c, r)], report, _ = self._pairs([row], tok)
        assert trained_text(tok, c) == ["Yes.<|im_end|>\n"]       # earlier assistant turn: context
        assert trained_text(tok, r) == ["No.<|im_end|>\n"]
        assert report["train_on"] == "response (DPO)"

    def test_multi_message_response_with_tool_call(self):
        tok = ChatMLTokenizer()
        row = {"prompt": [U("Weather?")], "tools": TOOLS, "rejected": "Can't.",
               "chosen": [A(None, tool_calls=[call("c", "get_weather", {})]),
                          {"role": "tool", "tool_call_id": "c", "content": "-3C"}, A("-3C.")]}
        [(c, r)], _, _ = self._pairs([row], tok)
        assert len(trained_text(tok, c)) == 2 and "-3C<|im_end|>" not in "".join(trained_text(tok, c))

    def test_pairs_that_dont_fit_are_dropped(self):
        row = {"prompt": [U("x" * 50)], "chosen": "y", "rejected": "z"}
        examples, report, _ = self._pairs([row], max_length=40)
        assert examples == [] and report["rows_dropped_too_long"] == 1

    def test_prompt_must_be_a_message_list(self):
        examples, report, _ = self._pairs([{"prompt": [U("x")], "chosen": 5, "rejected": "z"}])
        assert examples == [] and "chosen must be" in report["errors"][0]


# ---------------------------------------------------------------- 5. loading + prepare + runs

def write_rows(tmp_path, rows):
    path = tmp_path / "rows.json"
    path.write_text(json.dumps(rows))
    return {"source_type": "local_file", "file_path": str(path), "file_format": "json"}


def conv_cfg(source=None, fmt="tokenizer", **kw):
    dataset = {"source": source or {"source_type": "huggingface", "repo_id": "org/data", "split": "train"},
               "format": {"format_type": fmt, "reasoning_effort": 0.0}}
    dataset.update(kw.pop("dataset_extra", {}))
    return make_config(dataset=dataset, **kw)


class TestLoading:
    def test_messages_rows_are_kept_unflattened(self, tmp_path):
        cfg = conv_cfg(write_rows(tmp_path, [MULTI, TOOL_ROW]))
        rows = tk.load_formatted_rows(cfg, None, ChatMLTokenizer())
        assert [r["messages"][1]["content"] for r in rows] == ["Hi", None]
        assert json.loads(rows[1]["tools"]) == TOOLS and tc.is_conversation_row(rows[0])

    def test_column_mapping_max_samples_and_system_prompt(self, tmp_path):
        source = write_rows(tmp_path, [{"conversations": [U("a"), A("b")]},
                                       {"conversations": [S("Old"), U("c"), A("d")]},
                                       {"conversations": [U("e"), A("f")]}])
        cfg = conv_cfg(source, dataset_extra={"column_mapping": {"conversations": "messages"},
                                              "max_samples": 2, "system_prompt": "New",
                                              "system_prompt_mode": "fill_empty"})
        rows = tk.load_formatted_rows(cfg, None, ChatMLTokenizer())
        assert len(rows) == 2
        assert rows[0]["messages"][0] == {"role": "system", "content": "New"}
        assert rows[1]["messages"][0]["content"] == "Old"          # fill_empty keeps it

    def test_flat_rows_keep_the_old_path(self, tmp_path):
        cfg = conv_cfg(write_rows(tmp_path, [{"prompt": "p", "chosen": "c"}]))
        rows = tk.load_formatted_rows(cfg, None, ChatMLTokenizer())
        assert rows[0]["prompt"].endswith("<|im_start|>assistant\n") and rows[0]["chosen"] == "c<|im_end|>\n"

    def test_non_tokenizer_format_still_flattens(self, tmp_path):
        cfg = conv_cfg(write_rows(tmp_path, [MULTI]), fmt="chatml")
        rows = tk.load_formatted_rows(cfg, None, ChatMLTokenizer())
        assert isinstance(rows[0]["prompt"], str) and "How are you?" in rows[0]["prompt"]

    def test_null_values_in_tool_json_are_flagged(self):
        # What a schema merged across rows (Arrow structs) looks like: other rows' keys as null.
        merged = {"messages": [U("a"), A(None, tool_calls=[call("1", "f", {"city": "x", "q": None})]), A("ok")],
                  "tools": [{"type": "function", "function": {"name": "f", "description": None,
                                                              "parameters": {"type": "object"}}}]}
        _, report, _ = sft([merged, TOOL_ROW])
        assert report["tool_calls_with_null_arguments"] == 1 and report["tools_with_null_values"] == 1
        assert tc.has_notes(report) and "store them as JSON strings" in tc.format_report(report)
        _, report, _ = sft([TOOL_ROW])
        assert not tc.has_notes(report)

    def test_tool_rows_load_from_a_local_file(self, tmp_path):
        rows = [{"messages": [U("a"), A(None, tool_calls=[call("1", "f", '{"city": "x"}')]), A("ok")]},
                {"messages": [U("b"), A(None, tool_calls=[call("2", "g", '{"q": "y"}')]), A("ok")]}]
        loaded = tk.load_formatted_rows(conv_cfg(write_rows(tmp_path, rows)), None, ChatMLTokenizer())
        _, report, _ = sft(loaded)
        assert report["rows_trained"] == 2 and report["tool_calls_with_null_arguments"] == 0

    @pytest.fixture
    def load_calls(self, monkeypatch):
        calls = []
        real = tk._dataset_loaders

        def counting(*a, **kw):
            loader, additional = real(*a, **kw)
            original = loader.load

            def load(*la, **lkw):
                calls.append(1)
                return original(*la, **lkw)
            loader.load = load
            return loader, additional
        monkeypatch.setattr(tk, "_dataset_loaders", counting)
        return calls

    @pytest.mark.parametrize("rows", [[MULTI, TOOL_ROW], [{"prompt": "p", "chosen": "c"}]],
                             ids=["conversations", "flat"])
    def test_the_dataset_is_loaded_once(self, tmp_path, load_calls, rows):
        loaded = tk.load_formatted_rows(conv_cfg(write_rows(tmp_path, rows)), None, ChatMLTokenizer())
        assert len(loaded) == len(rows) and len(load_calls) == 1

    def test_a_failed_probe_is_a_warning_and_a_plan_note(self, tmp_path, monkeypatch, caplog, no_sdk):
        from dataset_handlers import DatasetPipeline

        def boom(self):
            raise ValueError("schemas differ")
        monkeypatch.setattr(DatasetPipeline, "_load_combined", boom, raising=True)
        cfg = conv_cfg(write_rows(tmp_path, [{"prompt": "p", "chosen": "c"}]))
        with caplog.at_level("WARNING"):
            rows = tk.load_formatted_rows(cfg, None, ChatMLTokenizer())
        assert rows.notes and "schemas differ" in rows.notes[0]
        assert any("schemas differ" in r.getMessage() for r in caplog.records)
        jobs = FakeJobs()
        tk.run_training_tinker("j", cfg, jobs, settings=live_settings(live=False),
                               tokenizer_loader=lambda c: ChatMLTokenizer())
        plan = jobs.last("metrics")["tinker_plan"]
        assert any("schemas differ" in w for w in plan["warnings"]), plan["warnings"]

    def test_dpo_messages_rows_get_a_clear_error(self, tmp_path):
        cfg = conv_cfg(write_rows(tmp_path, [MULTI]), training_mode="dpo")
        with pytest.raises(ProviderError, match="no rejected response"):
            tk.load_formatted_rows(cfg, None, ChatMLTokenizer())

    def test_dpo_prompt_lists_load(self, tmp_path):
        cfg = conv_cfg(write_rows(tmp_path, [{"prompt": [U("x")], "chosen": "y", "rejected": "z"}]),
                       training_mode="dpo")
        rows = tk.load_formatted_rows(cfg, None, ChatMLTokenizer())
        assert rows == [{"prompt": [U("x")], "chosen": "y", "rejected": "z"}]


class TestRuns:
    def test_dry_run_plan_reports_conversations(self, no_sdk):
        jobs = FakeJobs()
        tk.run_training_tinker("j", conv_cfg(max_prompt_length=256), jobs, settings=live_settings(live=False),
                               tokenizer_loader=lambda c: ChatMLTokenizer(),
                               rows_loader=lambda c, u, t: [MULTI, TOOL_ROW, {"messages": [U("x")]}])
        plan = jobs.last("metrics")["tinker_plan"]
        conv = plan["conversations"]
        assert plan["tokens_exact"] and plan["num_examples"] == 2
        assert conv["assistant_turns_trained"] == 4 and conv["render_errors"] == 1
        assert plan["rendering"]["train_on"] == "all_assistant"
        assert any(w.startswith("Conversation rows: 2/3") for w in plan["warnings"])
        assert any("max_prompt_length is ignored" in w for w in plan["warnings"])
        assert any("A live run would be refused" in w for w in plan["warnings"])   # 1/3 > 10%

    def test_conversation_rows_need_the_tokenizer_format(self, no_sdk):
        jobs = FakeJobs()
        tk.run_training_tinker("j", conv_cfg(fmt="chatml"), jobs, settings=live_settings(live=True, cap=100.0),
                               tokenizer_loader=lambda c: ChatMLTokenizer(),
                               rows_loader=lambda c, u, t: [MULTI])
        assert jobs.last("status") == "failed" and "format_type='tokenizer'" in jobs.last("error")

    def test_live_refused_above_tolerance_before_sdk(self, no_sdk):
        jobs = FakeJobs()
        tk.run_training_tinker("j", conv_cfg(), jobs, settings=live_settings(live=True, cap=100.0),
                               tokenizer_loader=lambda c: ChatMLTokenizer(),
                               rows_loader=lambda c, u, t: [MULTI, {"messages": [U("x")]}])
        assert jobs.last("status") == "failed"
        assert "conversation rows" in jobs.last("error") and "Nothing was sent" in jobs.last("error")

    def _live(self, monkeypatch, rows, cfg=None, run_id="run-abc", fail_step=False):
        log, sent = [], []
        sdk = recording_sdk(log, sent, tinker_tokenizer=ChatMLTokenizer())
        monkeypatch.setattr(FakeTrainingClient, "model_id", run_id, raising=False)
        if fail_step:
            monkeypatch.setattr(FakeTrainingClient, "optim_step",
                                lambda self, adam: (_ for _ in ()).throw(RuntimeError("boom")))
        monkeypatch.setitem(sys.modules, "tinker", sdk)
        jobs = FakeJobs()
        tk.run_training_tinker("j", cfg or conv_cfg(num_epochs=1, shuffle_dataset=False,
                                                    gradient_accumulation_steps=1),
                               jobs, settings=live_settings(live=True, cap=100.0),
                               tokenizer_loader=lambda c: ChatMLTokenizer(),
                               rows_loader=lambda c, u, t: rows)
        return log, sent, jobs

    def test_live_sends_the_per_turn_weights(self, monkeypatch):
        _, sent, jobs = self._live(monkeypatch, [MULTI, TOOL_ROW])
        assert jobs.last("status") == "completed", jobs.updates
        (expected_a, expected_b), _, _ = sft([MULTI, TOOL_ROW])
        for datum, exp in zip(sent, (expected_a, expected_b)):
            assert datum.loss_fn_inputs["weights"] == exp.weights
            assert datum.model_input.tokens == exp.model_input
        assert "matched" in jobs.last("metrics")["tinker_plan"]["rendering"]["tokenizer_parity"]

    def test_run_id_recorded_with_the_paths(self, monkeypatch):
        _, _, jobs = self._live(monkeypatch, [MULTI])
        result = jobs.last("metrics")["tinker"]
        assert result["run_id"] == "run-abc"
        assert result["state_path"].startswith("tinker://") and result["sampler_weights_path"]
        # recorded as soon as the client existed, before any training step
        first = next(u["metrics"]["tinker"] for u in jobs.updates if "tinker" in (u.get("metrics") or {}))
        assert first == {"run_id": "run-abc"}

    def test_run_id_survives_a_failed_run(self, monkeypatch):
        _, _, jobs = self._live(monkeypatch, [MULTI], fail_step=True)
        assert jobs.last("status") == "failed"
        assert jobs.last("metrics")["tinker"]["run_id"] == "run-abc"

    def test_run_id_falls_back_to_the_state_path(self, monkeypatch):
        _, _, jobs = self._live(monkeypatch, [MULTI], run_id=None)
        assert jobs.last("metrics")["tinker"]["run_id"] == "run"     # tinker://run/weights/...

    def test_run_id_helpers(self):
        assert tk.training_run_id(SimpleNamespace(model_id="abc")) == "abc"
        assert tk.training_run_id(SimpleNamespace()) is None
        assert tk.run_id_from_path("tinker://r1/weights/final") == "r1"
        assert tk.run_id_from_path("s3://x") is None and tk.run_id_from_path(None) is None

    def test_live_dpo_conversations(self, monkeypatch):
        rows = [{"prompt": [U("Hi")], "chosen": "Yes", "rejected": "No"},
                {"prompt": [U("A"), A("B"), U("C")], "chosen": [A("D")], "rejected": "E"}]
        log, _, jobs = self._live(monkeypatch, rows, cfg=conv_cfg(training_mode="dpo", num_epochs=1,
                                                                  gradient_accumulation_steps=2))
        assert jobs.last("status") == "completed", jobs.updates
        assert len([e for e in log if e[0] == "compute_logprobs"]) == 4
        assert jobs.last("metrics")["tinker_plan"]["conversations"]["rows_trained"] == 2


# ---------------------------------------------------------------- 6. train_unembed / all-linear

class TestUnembed:
    def _lora(self, **kw):
        plan = tk.build_tinker_plan(make_config(**kw), settings=live_settings())
        return plan.lora, plan.warnings, plan.api_calls

    def test_default_is_off_and_says_how_to_turn_it_on(self, no_sdk):
        lora, _, calls = self._lora()
        assert lora["train_unembed"] is False
        assert "add 'lm_head' to target_modules" in lora["train_unembed_reason"]
        assert any("train_unembed=False" in c for c in calls)

    def test_all_linear_is_attention_mlp_and_unembed(self, no_sdk):
        lora, warnings, calls = self._lora(target_modules=["all-linear"])
        assert (lora["train_attn"], lora["train_mlp"], lora["train_unembed"]) == (True, True, True)
        assert "all-linear" in lora["train_unembed_reason"]
        assert any("PEFT's 'all-linear' excludes lm_head" in w for w in warnings)
        assert not any("no Tinker equivalent" in w or "widened" in w for w in warnings)
        assert any("train_unembed=True" in c for c in calls)

    @pytest.mark.parametrize("kw, source", [({"target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "lm_head"]},
                                             "target_modules"),
                                            ({"modules_to_save": ["lm_head"]}, "modules_to_save")])
    def test_lm_head(self, no_sdk, kw, source):
        lora, _, _ = self._lora(**kw)
        assert lora["train_unembed"] and lora["train_unembed_reason"] == f"on: {source} has 'lm_head'"

    def test_client_gets_the_switch(self, monkeypatch):
        log, _, _ = TestRuns()._live(monkeypatch, [MULTI], cfg=conv_cfg(target_modules=["all-linear"]))
        create = next(e for e in log if e[0] == "create_lora_training_client")[1]
        assert (create["train_attn"], create["train_mlp"], create["train_unembed"]) == (True, True, True)


# ---------------------------------------------------------------- 7. plan preview

class TestPreview:
    def _preview(self, cfg, rows, n=5, tok=None):
        tok = tok or ChatMLTokenizer()
        return tk.preview_rendering(cfg, n, tokenizer_loader=lambda c: tok, rows_loader=lambda c, u, t: rows)

    def test_conversation_segments(self, no_sdk):
        out = self._preview(conv_cfg(), [MULTI, {"messages": [U("x")]}])
        assert out["row_kind"] == "conversation" and out["train_on"] == "all_assistant"
        first, bad = out["rows"]
        (seq,) = first["sequences"]
        trained = [s["text"] for s in seq["segments"] if s["trained"]]
        assert trained == ["Hello!<|im_end|>\n", "Fine.<|im_end|>\n"]
        assert "".join(s["text"] for s in seq["segments"]) == ChatMLTokenizer().apply_chat_template(MULTI["messages"])
        assert seq["tokens"] == sum(s["tokens"] for s in seq["segments"]) and seq["status"] == "ok"
        assert seq["trained_tokens"] == sum(s["tokens"] for s in seq["segments"] if s["trained"])
        assert bad["error"] and "no assistant message" in bad["error"]

    def test_flat_segments_and_dropped_rows(self, no_sdk):
        tok = ChatMLTokenizer()
        rows = [{"prompt": "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n", "chosen": "Yo<|im_end|>\n",
                 "rejected": "No<|im_end|>\n"}]
        out = self._preview(make_config(training_mode="dpo"), rows, tok=tok)
        assert out["row_kind"] == "prompt_completion"
        chosen, rejected = out["rows"][0]["sequences"]
        assert [s["text"] for s in chosen["segments"] if s["trained"]] == ["Yo<|im_end|>\n"]
        assert rejected["label"] == "rejected"
        too_long = {"messages": [U("q" * 600), A("a")]}
        long = self._preview(conv_cfg(max_length=512), [too_long])
        (seq,) = long["rows"][0]["sequences"]
        assert seq["status"] == "dropped" and seq["trained_tokens"] == 0

    def test_loads_only_n_rows(self, no_sdk):
        seen = []
        tk.preview_rendering(conv_cfg(dataset_extra={"max_samples": 100}), 3,
                             tokenizer_loader=lambda c: ChatMLTokenizer(),
                             rows_loader=lambda c, u, t: seen.append(c.dataset.max_samples) or [MULTI] * 9)
        assert seen == [3]
        with pytest.raises(ProviderError):
            tk.preview_rendering(conv_cfg(), 0)

    def _client(self, monkeypatch, loader):
        from fastapi.testclient import TestClient
        monkeypatch.setattr(tk, "preview_rendering", functools.partial(
            tk.preview_rendering, tokenizer_loader=lambda c: ChatMLTokenizer(), rows_loader=loader))
        monkeypatch.setattr(merlina.settings, "tinker_live_enabled", True, raising=False)
        monkeypatch.setattr(merlina.settings, "tinker_api_key", "tk-test-only", raising=False)
        return TestClient(merlina.app)

    def test_endpoint(self, no_sdk, monkeypatch):
        client = self._client(monkeypatch, lambda c, u, t: [MULTI, TOOL_ROW])
        body = client.post("/remote/plan?preview_rows=2", json=conv_cfg().model_dump()).json()
        assert body["provider"] == "tinker" and len(body["preview"]["rows"]) == 2
        assert "preview" not in client.post("/remote/plan", json=conv_cfg().model_dump()).json()

    def test_endpoint_reports_data_errors_next_to_the_plan(self, no_sdk, monkeypatch):
        def broken(c, u, t):
            raise FileNotFoundError("no such dataset")
        body = self._client(monkeypatch, broken).post("/remote/plan?preview_rows=1",
                                                      json=conv_cfg().model_dump()).json()
        assert body["provider"] == "tinker" and "no such dataset" in body["preview"]["error"]

    def test_endpoint_rejects_preview_for_runpod(self, no_sdk):
        from fastapi.testclient import TestClient
        cfg = make_config(remote={"enabled": True, "provider": "runpod"})
        resp = TestClient(merlina.app).post("/remote/plan?preview_rows=1", json=cfg.model_dump())
        assert resp.status_code == 400 and "only supported" in resp.json()["detail"]

    def test_endpoint_bounds_preview_rows(self, no_sdk):
        from fastapi.testclient import TestClient
        resp = TestClient(merlina.app).post("/remote/plan?preview_rows=51", json=conv_cfg().model_dump())
        assert resp.status_code == 422


# ---------------------------------------------------------------- 8. tinker-cookbook parity (real)

COOKBOOK_CHECK = r'''
import copy, json, sys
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
from src.remote.providers import tinker_conversations as tc

TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                         "units": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}},
         {"type": "function", "function": {"name": "search", "description": "Web search",
          "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}]

def call(i, name, args, as_string=False):
    return {"id": i, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args) if as_string else args}}

U = lambda t: {"role": "user", "content": t}
A = lambda t, **kw: {"role": "assistant", "content": t, **kw}
S = lambda t: {"role": "system", "content": t}
T = lambda t, cid, name=None: {"role": "tool", "content": t, "tool_call_id": cid, **({"name": name} if name else {})}

ROWS = [
    {"messages": [S("You are a helpful wizard."), U("Hi"), A("Hello!"), U("What is 2+2?"), A("4.")]},
    {"messages": [U("Héllo wörld ✨ 漢字 🙂"), A("Bonjour 🌍!"), U("Code?"), A("```python\nprint(1)\n```"),
                  U("  spaces  "), A("Trailing newline\n")]},
    # reasoning on earlier and final assistant turns (Inkling keeps both; so does tml_v0)
    {"messages": [U("Think first."), A("Done.", reasoning_content="Step 1, then step 2."), U("Again"),
                  A("Done again.", reasoning_content="Second thought.")]},
    {"messages": [S("Use tools when needed."), U("Weather in Paris?"),
                  A(None, tool_calls=[call("c1", "get_weather", {"city": "Paris", "units": "c"})]),
                  T("18C, cloudy", "c1", "get_weather"), A("It's 18C and cloudy in Paris.")],
     "tools": TOOLS},
    {"messages": [U("Weather in Oslo and news?"),
                  A("Checking both.", reasoning_content="Two calls.",
                    tool_calls=[call("a", "get_weather", {"city": "Oslo"}, True),
                                call("b", "search", {"q": "Oslo news"}, True)]),
                  T("-3C", "a", "get_weather"), T("Nothing new.", "b", "search"),
                  A("-3C, and nothing new."), U("Thanks"), A("Any time.")],
     "tools": json.dumps(TOOLS)},
    # tool result without `name`: the HF template looks it up by tool_call_id
    {"messages": [S("Be brief."), U("Weather in Rome?"),
                  A(None, tool_calls=[call("r1", "get_weather", {"city": "Rome"})]),
                  T("25C", "r1"), A("25C.")],
     "tools": TOOLS},
    {"messages": [U("Search"), A(None, tool_calls=[call("n", "search", {"z": 1, "q": {"b": [1, 2], "a": "x"}})]),
                  T("ok", "n", "search"), A("Found it.")], "tools": TOOLS},
    # a trailing user turn carries no loss; both sides drop it
    {"messages": [S("Sys"), U("One"), A("Uno"), U("Two")]},
    # punctuation runs: the HF tokenizer splits these differently from Tinker's
    {"messages": [U("Rate it ++++ + or ? .... !!"), A("C ++++ +, then ? .... done.")]},
    {"messages": [S("You are terse."), U("What is 2+2?"), A("4")]},
]

def to_cookbook(messages, tools):
    """The conversation the HF template renders, in tml_v0's message form: the tool
    declaration first (before any system message), tool names resolved from call ids."""
    names, out = {}, []
    for m in messages:
        m = copy.deepcopy(m)
        if m["role"] == "assistant":
            for c in m.get("tool_calls") or []:
                names[c["id"]] = c["function"]["name"]
            parts = []
            if m.get("reasoning_content"):
                parts.append({"type": "thinking", "thinking": m.pop("reasoning_content")})
            if m.get("content"):
                parts.append({"type": "text", "text": m["content"]})
            m["content"] = parts or ""
        elif m["role"] == "tool" and not m.get("name"):
            m["name"] = names[m["tool_call_id"]]
        out.append(m)
    if tools:
        tools = json.loads(tools) if isinstance(tools, str) else tools
        out.insert(0, {"role": "tool_declare", "content": json.dumps(tools)})
    return out

def cookbook(messages, tools, how):
    model_input, weights = renderer.build_supervised_example(to_cookbook(messages, tools), how, effort=0.0)
    return model_input.to_ints(), [float(w) for w in weights.tolist()][1:]

tok = tk.with_tinker_ids(hf, "thinkingmachines/Inkling-2-Mini")
assert isinstance(tok, tk.TinkerIdsTokenizer), "Tinker's tokenizer should be found locally"
r = tc.ConversationRenderer(tokenizer=tok, template_kwargs={"reasoning_effort": 0.0})
counts = {}
for train_on, how in (("all_assistant", TrainOnWhat.ALL_ASSISTANT_MESSAGES),
                      ("last_assistant", TrainOnWhat.LAST_ASSISTANT_MESSAGE)):
    examples, report, _ = tc.tokenize_conversations(ROWS, r, "sft", 8192, train_on=train_on)
    assert report["rows_trained"] == len(ROWS) and not report["render_errors"], report
    for n, (row, seq) in enumerate(zip(ROWS, examples)):
        ids, weights = cookbook(row["messages"], row.get("tools"), how)
        assert seq.tokens == ids, (train_on, n, tok.decode(seq.tokens), tml.decode(ids))
        assert seq.weights == weights, (train_on, n)
        counts[train_on] = counts.get(train_on, 0) + 1

# A system + tools row starts with the tool declaration, not the system message.
(sys_tools,), _, _ = tc.tokenize_conversations([ROWS[3]], r, "sft", 8192)
text = tok.decode(sys_tools.tokens)
assert text.startswith("<|message_system|>tool_declare"), text[:80]
assert text.index("get_weather") < text.index("Use tools when needed.")

# DPO: only the response is trained; earlier assistant turns in the prompt are context.
DPO = [{"prompt": [S("Use tools."), U("Hi"), A("Hello."), U("Weather in Paris?")],
        "chosen": [A(None, tool_calls=[call("c", "get_weather", {"city": "Paris"})]),
                   T("18C", "c", "get_weather"), A("18C.")],
        "rejected": "I can't check the weather.", "tools": TOOLS},
       {"prompt": [U("2+2?")], "chosen": A("4", reasoning_content="Add."), "rejected": "5"}]
examples, report, _ = tc.tokenize_conversations(DPO, r, "dpo", 8192)
assert report["rows_trained"] == len(DPO), report
dpo = 0
for row, pair in zip(DPO, examples):
    for side, seq in zip(("chosen", "rejected"), pair):
        resp = tc.as_response_messages(row[side], side)
        msgs = [dict(m, trainable=False) for m in row["prompt"]] + [dict(m, trainable=True) for m in resp]
        ids, weights = cookbook(msgs, row.get("tools"), TrainOnWhat.CUSTOMIZED)
        assert (seq.tokens, seq.weights) == (ids, weights), (side, tok.decode(seq.tokens), tml.decode(ids))
        dpo += 1

# A one-turn conversation trains on exactly the tokens the flat path does.
flat = get_formatter("tokenizer", tokenizer=hf, strict=True, reasoning_effort=0.0).format(
    {"system": "You are terse.", "prompt": "What is 2+2?", "chosen": "4"})
(flat_seq,), _ = tk.tokenize_rows([flat], tok, "sft", 8192)
(conv_seq,), _, _ = tc.tokenize_conversations([ROWS[-1]], r, "sft", 8192)
assert (flat_seq.tokens, flat_seq.weights) == (conv_seq.tokens, conv_seq.weights)

# Every rendered conversation passes the parity check against Tinker's tokenizer.
_, _, samples = tc.tokenize_conversations(ROWS, r, "sft", 8192)
assert len(samples) == len(ROWS)
parity = tk.check_tokenizer_parity(tok, tml, samples)
assert parity.special_check.startswith("matched"), parity

print(f"ok: all_assistant {counts['all_assistant']}/{len(ROWS)}, last_assistant "
      f"{counts['last_assistant']}/{len(ROWS)}, dpo {dpo}/{2 * len(DPO)} sequences identical "
      f"(tokens and weights) to tinker-cookbook's tml_v0 at effort 0.0; parity: {parity.summary()}")
'''


class TestCookbookParity:
    """Messages rows vs tinker-cookbook's tml_v0 renderer for Inkling-2-Mini (ids + weights)."""

    def test_matches_tml_v0(self):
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


PUNCTUATION_CHECK = r'''
import sys
sys.path.insert(0, sys.argv[1])
try:
    from tinker_cookbook import renderers
    from tinker_cookbook.renderers import TrainOnWhat
    from tinker_cookbook.tokenizer_utils import get_tokenizer as cookbook_tokenizer
    from transformers import AutoTokenizer
    hf = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini", local_files_only=True)
    tml = cookbook_tokenizer("thinkingmachines/Inkling-2-Mini")
    renderer = renderers.get_renderer("tml_v0", tml)
except Exception as e:
    print("unavailable:", type(e).__name__, e)
    sys.exit(77)

from dataset_handlers.formatters import get_formatter
from src.remote.providers import tinker as tk

RUN = " ++++ +"
raw_tml, _ = tk._tml_family_tokenizer("thinkingmachines/Inkling-2-Mini")
if raw_tml is None:
    print("unavailable: Tinker's Inkling tokenizer")
    sys.exit(77)
hf_ids, tml_ids = hf.encode(RUN, add_special_tokens=False), raw_tml.encode_ordinary(RUN)
assert hf_ids != tml_ids, "the HF and Tinker tokenizers now agree on this run; pick another string"

tok = tk.with_tinker_ids(hf, "thinkingmachines/Inkling-2-Mini")
assert isinstance(tok, tk.TinkerIdsTokenizer)
assert tok.encode(RUN) == tml_ids

# The flat (prompt/chosen) path trains on the ids tml_v0 would produce.
row = {"system": "Be terse.", "prompt": f"Score:{RUN}?", "chosen": f"Fine{RUN} ? ...."}
flat = get_formatter("tokenizer", tokenizer=hf, strict=True, reasoning_effort=0.0).format(row)
(seq,), _ = tk.tokenize_rows([flat], tok, "sft", 4096)
msgs = [{"role": "system", "content": row["system"]}, {"role": "user", "content": row["prompt"]},
        {"role": "assistant", "content": [{"type": "text", "text": row["chosen"]}]}]
model_input, weights = renderer.build_supervised_example(msgs, TrainOnWhat.LAST_ASSISTANT_MESSAGE, effort=0.0)
assert seq.tokens == model_input.to_ints(), (seq.tokens, model_input.to_ints())
assert seq.weights == [float(w) for w in weights.tolist()][1:]
(hf_seq,), _ = tk.tokenize_rows([flat], hf, "sft", 4096)
assert hf_seq.tokens != seq.tokens
print(f"ok: {RUN!r} is {hf_ids} with HF, {tml_ids} with Tinker; flat row matches tml_v0")
'''


class TestPunctuationRuns:
    """The HF tokenizer splits some punctuation runs differently from Tinker's; train on Tinker's ids."""

    def test_flat_rows_use_tinkers_ids(self):
        root = str(Path(__file__).parent.parent)
        try:
            proc = subprocess.run([sys.executable, "-c", PUNCTUATION_CHECK, root], capture_output=True,
                                  text=True, timeout=300, cwd=root)
        except subprocess.TimeoutExpired:
            pytest.skip("Inkling-2-Mini tokenizer load timed out")
        if proc.returncode == 77:
            pytest.skip("Tinker's Inkling tokenizer unavailable: " + proc.stdout.strip()[-200:])
        assert proc.returncode == 0 and "ok:" in proc.stdout, proc.stdout + proc.stderr
        print(proc.stdout.strip().splitlines()[-1])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
