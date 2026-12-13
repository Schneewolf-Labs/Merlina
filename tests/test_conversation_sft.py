"""Tests for local multi-turn & tool-calling SFT with per-turn assistant loss masking."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import merlina
from dataset_handlers import get_formatter
from dataset_handlers.loaders import LocalFileLoader
from src.conversation_sft import (
    apply_system_prompt_to_messages,
    build_conversation_renderer,
    prepare_local_sft_datasets,
    resolve_train_on,
    should_use_conversation_sft,
    tokenize_local_sft_conversations,
)
from src.job_manager import JobManager
from src.prompt_budget import PromptTruncationError
from src.remote.providers import tinker as tk
from src.remote.providers import tinker_conversations as tc
from tests.test_tinker_conversations import ChatMLTokenizer


def _write_jsonl(tmp_path: Path, name: str, rows: list[dict]) -> str:
    path = tmp_path / name
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return str(path)


def _sft_config(file_path: str, **overrides) -> merlina.TrainingConfig:
    ds_overrides = overrides.pop("dataset", {})
    dataset_cfg = {
        "source": {"source_type": "local_file", "file_path": file_path, "file_format": "jsonl"},
        "format": {"format_type": "tokenizer"},
        "test_size": 0.25,
    }
    dataset_cfg.update(ds_overrides)
    base = {
        "base_model": "Qwen/Qwen3-0.6B",
        "output_name": "local-conv-test",
        "training_mode": "sft",
        "max_length": 2048,
        "eval_steps": 0,
        "dataset": dataset_cfg,
    }
    base.update(overrides)
    return merlina.TrainingConfig(**base)


MULTI_TURN_TOOL_ROW = {
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look up a key",
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
            },
        }
    ],
    "messages": [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Check status."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": '{"q": "status"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "green"},
        {"role": "assistant", "content": "All green."},
    ],
}


def _decode_trained_text(tok: ChatMLTokenizer, item: dict) -> str:
    trained_ids = [tid for tid, lbl in zip(item["input_ids"], item["labels"]) if lbl != -100]
    return "".join(chr(i) for i in trained_ids)


def _decode_masked_text(tok: ChatMLTokenizer, item: dict) -> str:
    masked_ids = [tid for tid, lbl in zip(item["input_ids"], item["labels"]) if lbl == -100]
    return "".join(chr(i) for i in masked_ids)


class TestPerTurnMaskingAndParity:
    def test_all_assistant_trains_every_assistant_turn_and_masks_system_user_tools(self):
        tok = ChatMLTokenizer()
        renderer = tc.ConversationRenderer(tokenizer=tok)

        rows, report = tokenize_local_sft_conversations(
            [MULTI_TURN_TOOL_ROW], renderer, max_length=4096, train_on="all_assistant"
        )
        assert len(rows) == 1
        assert report["rows_trained"] == 1
        assert report["assistant_turns_trained"] == 2
        assert report["render_errors"] == 0

        item = rows[0]
        assert len(item["input_ids"]) == len(item["attention_mask"]) == len(item["labels"])
        assert all(m == 1 for m in item["attention_mask"])
        for tid, lbl in zip(item["input_ids"], item["labels"]):
            assert lbl in (-100, tid)

        trained = _decode_trained_text(tok, item)
        masked = _decode_masked_text(tok, item)
        assert "lookup" in trained and "status" in trained
        assert "All green." in trained
        assert "Be brief." in masked and "Be brief." not in trained
        assert "Check status." in masked and "Check status." not in trained
        assert "green" in masked  # tool output masked

    def test_last_assistant_masks_earlier_assistant_turn(self):
        tok = ChatMLTokenizer()
        renderer = tc.ConversationRenderer(tokenizer=tok)

        rows, report = tokenize_local_sft_conversations(
            [MULTI_TURN_TOOL_ROW], renderer, max_length=4096, train_on="last_assistant"
        )
        assert len(rows) == 1
        assert report["assistant_turns_trained"] == 1

        trained = _decode_trained_text(tok, rows[0])
        assert "All green." in trained
        assert "lookup" not in trained

    def test_exact_token_and_shift_parity_with_tinker_conversations(self):
        tok = ChatMLTokenizer()
        renderer = tc.ConversationRenderer(tokenizer=tok)

        for train_on in ("all_assistant", "last_assistant"):
            local_rows, _ = tokenize_local_sft_conversations(
                [MULTI_TURN_TOOL_ROW], renderer, max_length=4096, train_on=train_on
            )
            tinker_seqs, _, _ = tc.tokenize_conversations(
                [MULTI_TURN_TOOL_ROW], renderer, "sft", max_length=4096, train_on=train_on
            )
            local_item = local_rows[0]
            tinker_seq = tinker_seqs[0]

            assert local_item["input_ids"] == tinker_seq.tokens
            # Grimoire shifts labels[:, 1:] to align with logits[:, :-1];
            # Tinker stores weights[1:] for target_tokens = tokens[1:].
            grimoire_shift_mask = [1.0 if lbl != -100 else 0.0 for lbl in local_item["labels"][1:]]
            assert grimoire_shift_mask == tinker_seq.weights

    def test_truncation_keep_start_keeps_whole_turns_and_keep_end_drops(self):
        tok = ChatMLTokenizer()
        renderer = tc.ConversationRenderer(tokenizer=tok)
        full_rows, _ = tokenize_local_sft_conversations([MULTI_TURN_TOOL_ROW], renderer, max_length=4096)
        full_len = len(full_rows[0]["input_ids"])

        # Just under full_len: keep_end drops; keep_start keeps the first assistant turn whole.
        dropped_rows, drop_rep = tokenize_local_sft_conversations(
            [MULTI_TURN_TOOL_ROW], renderer, max_length=full_len - 5, prompt_truncation="keep_end"
        )
        assert dropped_rows == []
        assert drop_rep["rows_dropped_too_long"] == 1

        cut_rows, cut_rep = tokenize_local_sft_conversations(
            [MULTI_TURN_TOOL_ROW], renderer, max_length=full_len - 5, prompt_truncation="keep_start"
        )
        assert len(cut_rows) == 1
        assert cut_rep["rows_cut_to_fit"] == 1
        assert cut_rep["assistant_turns_trained"] == 1
        trained = _decode_trained_text(tok, cut_rows[0])
        assert "lookup" in trained
        assert "All green." not in trained


class TestConfigAndResolution:
    def test_dataset_train_on_flows_to_local_and_tinker(self, tmp_path):
        path = _write_jsonl(tmp_path, "d.jsonl", [MULTI_TURN_TOOL_ROW])
        cfg = _sft_config(path, dataset={"train_on": "last_assistant"})
        assert resolve_train_on(cfg) == "last_assistant"
        assert tk.train_on_setting(cfg) == "last_assistant"

        # Explicit remote.train_on still wins on Tinker for backwards compatibility.
        cfg_override = _sft_config(
            path,
            dataset={"train_on": "all_assistant"},
            remote={"enabled": True, "provider": "tinker", "train_on": "last_assistant"},
        )
        assert tk.train_on_setting(cfg_override) == "last_assistant"

    def test_should_use_conversation_sft_conditions(self, tmp_path):
        path = _write_jsonl(tmp_path, "d.jsonl", [MULTI_TURN_TOOL_ROW])
        assert should_use_conversation_sft(_sft_config(path)) is True
        assert should_use_conversation_sft(_sft_config(path, training_mode="dpo")) is False
        assert should_use_conversation_sft(
            _sft_config(path, dataset={"format": {"format_type": "chatml"}})
        ) is False
        assert should_use_conversation_sft(
            _sft_config(path, dataset={"convert_messages_format": False})
        ) is False

    def test_apply_system_prompt_modes(self):
        msgs = [{"role": "system", "content": "old"}, {"role": "user", "content": "hi"}]
        assert apply_system_prompt_to_messages(msgs, "new", "fill_empty")[0]["content"] == "old"
        assert apply_system_prompt_to_messages(msgs, "new", "replace_all")[0]["content"] == "new"

        no_sys = [{"role": "user", "content": "hi"}]
        out = apply_system_prompt_to_messages(no_sys, "added", "fill_empty")
        assert out[0] == {"role": "system", "content": "added"}


class TestPrepareLocalSftDatasets:
    def test_messages_jsonl_tokenizes_with_per_turn_mask_and_records_metrics(self, tmp_path):
        rows = [
            MULTI_TURN_TOOL_ROW,
            {
                "messages": [
                    {"role": "user", "content": "One"},
                    {"role": "assistant", "content": "Two"},
                    {"role": "user", "content": "Three"},
                    {"role": "assistant", "content": "Four"},
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": "Alpha"},
                    {"role": "assistant", "content": "Beta"},
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": "Gamma"},
                    {"role": "assistant", "content": "Delta"},
                ]
            },
        ]
        path = _write_jsonl(tmp_path, "conv.jsonl", rows)
        cfg = _sft_config(
            path,
            eval_steps=1,
            dataset={"test_size": 0.25, "system_prompt": "Default sys.", "system_prompt_mode": "fill_empty"},
        )
        tok = ChatMLTokenizer()
        loader = LocalFileLoader(path, file_format="jsonl")
        formatter = get_formatter("tokenizer", tokenizer=tok)

        jm = JobManager(db_path=str(tmp_path / "jobs.db"))
        jm.create_job("job-conv-1", config=cfg.model_dump())

        train_ds, eval_ds, already_tok = prepare_local_sft_datasets(
            config=cfg,
            tokenizer=tok,
            loader=loader,
            additional_loaders=None,
            eval_loader=None,
            eval_column_mapping=None,
            formatter=formatter,
            evals_disabled=False,
            job_manager=jm,
            job_id="job-conv-1",
        )

        assert already_tok is True
        assert set(train_ds.column_names) == {"input_ids", "attention_mask", "labels"}
        assert len(train_ds) == 3
        assert eval_ds is not None and len(eval_ds) == 1

        # Verify default system prompt was injected on rows that lacked one, and masked out.
        found_injected = False
        for item in list(train_ds) + list(eval_ds):
            masked = _decode_masked_text(tok, item)
            trained = _decode_trained_text(tok, item)
            if "Default sys." in masked:
                found_injected = True
                assert "Default sys." not in trained
        assert found_injected

        job = jm.get_job("job-conv-1")
        assert job is not None
        assert job.metrics["conversations"]["train"]["rows_trained"] == 3
        assert job.metrics["conversations"]["eval"]["rows_trained"] == 1

    def test_flat_dataset_keeps_standard_path_and_loads_once(self, tmp_path):
        rows = [
            {"prompt": "Hello", "chosen": "World"},
            {"prompt": "Ping", "chosen": "Pong"},
        ]
        path = _write_jsonl(tmp_path, "flat.jsonl", rows)
        cfg = _sft_config(path, eval_steps=0)
        tok = ChatMLTokenizer()

        calls = {"n": 0}
        real_loader = LocalFileLoader(path, file_format="jsonl")

        class _CountingLoader:
            def load(self):
                calls["n"] += 1
                return real_loader.load()

            def get_source_info(self):
                return real_loader.get_source_info()

        formatter = get_formatter("tokenizer", tokenizer=tok)
        train_ds, eval_ds, already_tok = prepare_local_sft_datasets(
            config=cfg,
            tokenizer=tok,
            loader=_CountingLoader(),
            additional_loaders=None,
            eval_loader=None,
            eval_column_mapping=None,
            formatter=formatter,
            evals_disabled=True,
        )

        assert already_tok is False
        assert calls["n"] == 1
        assert len(train_ds) == 2
        assert eval_ds is None

    def test_tolerance_error_when_too_many_rows_dropped(self, tmp_path):
        long_row = {
            "messages": [
                {"role": "user", "content": "x" * 600},
                {"role": "assistant", "content": "ok"},
            ]
        }
        path = _write_jsonl(tmp_path, "long.jsonl", [long_row])
        cfg = _sft_config(path, max_length=512, prompt_truncation_tolerance=0.05)
        tok = ChatMLTokenizer()
        loader = LocalFileLoader(path, file_format="jsonl")
        formatter = get_formatter("tokenizer", tokenizer=tok)

        with pytest.raises(PromptTruncationError):
            prepare_local_sft_datasets(
                config=cfg,
                tokenizer=tok,
                loader=loader,
                additional_loaders=None,
                eval_loader=None,
                eval_column_mapping=None,
                formatter=formatter,
                evals_disabled=True,
            )

    def test_missing_chat_template_raises_clear_error(self, tmp_path):
        path = _write_jsonl(tmp_path, "d.jsonl", [MULTI_TURN_TOOL_ROW])
        cfg = _sft_config(path)

        class _BareTok:
            name_or_path = "bare/model"
            chat_template = None

        with pytest.raises(ValueError, match="has no chat_template"):
            build_conversation_renderer(cfg, _BareTok())
