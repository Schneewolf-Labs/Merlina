"""Regression tests for checkpoint-native quantization loading and native Python chat encoders.

Covers:
1. ``build_model_load_kwargs`` omitting ``quantization_config`` when no bitsandbytes config
   was requested, so transformers >= 5.x does not clobber a checkpoint's own
   ``quantization_config`` (e.g. ``FineGrainedFP8Config``).
2. ``attach_chat_encoder`` recognizing HuggingFace tokenizer subclasses that override
   ``apply_chat_template`` in Python without shipping a Jinja ``chat_template`` string
   (e.g. Qwen4), while leaving plain tokenizers untouched and handling mocked/missing
   ``transformers`` cleanly.
3. ``build_conversation_renderer`` and ``TokenizerFormatter`` accepting code-backed
   chat encoders (``merlina_chat_encoder`` set with ``chat_template=None``) while still
   rejecting tokenizers with neither.
"""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from dataset_handlers.formatters import get_formatter
from src.conversation_sft import (
    build_conversation_renderer,
    tokenize_local_sft_conversations,
)
from src.model_families import (
    _has_native_chat_encoder,
    attach_chat_encoder,
    build_model_load_kwargs,
    has_chat_encoder,
)


def _dummy_config():
    return SimpleNamespace(
        dataset=SimpleNamespace(
            format=SimpleNamespace(
                format_type="tokenizer",
                reasoning_effort=None,
                enable_thinking=None,
                auto_detect_thinking=True,
            )
        )
    )


class TestBuildModelLoadKwargs:
    def test_omits_quantization_config_when_bnb_is_none(self):
        kwargs = build_model_load_kwargs(
            attn_implementation="sdpa",
            device_map={"": 0},
            torch_dtype="bfloat16",
            bnb_config=None,
        )
        assert "quantization_config" not in kwargs
        assert kwargs["dtype"] == "bfloat16"
        assert kwargs["attn_implementation"] == "sdpa"
        assert kwargs["device_map"] == {"": 0}
        assert kwargs["trust_remote_code"] is True

    def test_passes_quantization_config_and_omits_dtype_when_bnb_set(self):
        bnb_sentinel = object()
        kwargs = build_model_load_kwargs(
            attn_implementation="flash_attention_2",
            device_map="auto",
            torch_dtype="bfloat16",
            bnb_config=bnb_sentinel,
        )
        assert kwargs["quantization_config"] is bnb_sentinel
        assert "dtype" not in kwargs
        assert kwargs["attn_implementation"] == "flash_attention_2"
        assert kwargs["device_map"] == "auto"
        assert kwargs["trust_remote_code"] is True


class TestNativeCodeBackedChatEncoder:
    def _install_fake_transformers(self, monkeypatch):
        class FakePreTrainedTokenizerBase:
            chat_template = None

            def apply_chat_template(self, conversation, **kwargs):
                raise ValueError("Cannot use chat template without chat_template")

        class PlainTokenizer(FakePreTrainedTokenizerBase):
            pass

        class NativeEncoderTokenizer(FakePreTrainedTokenizerBase):
            name_or_path = "fake/qwen4-model"

            def apply_chat_template(
                self,
                conversation,
                tools=None,
                tokenize=True,
                add_generation_prompt=False,
                enable_thinking=False,
                **kwargs,
            ):
                parts = []
                for msg in conversation:
                    parts.append(f"<{msg['role']}>{msg.get('content', '')}</{msg['role']}>")
                if add_generation_prompt:
                    parts.append("<assistant>")
                text = "".join(parts)
                return text if not tokenize else [ord(c) for c in text]

            def encode(self, text, add_special_tokens=True):
                return [ord(c) for c in text]

        fake_mod = types.ModuleType("transformers")
        fake_mod.PreTrainedTokenizerBase = FakePreTrainedTokenizerBase
        monkeypatch.setitem(sys.modules, "transformers", fake_mod)
        return FakePreTrainedTokenizerBase, PlainTokenizer, NativeEncoderTokenizer

    def test_recognizes_subclass_overriding_apply_chat_template(self, monkeypatch):
        _, _, NativeEncoderTokenizer = self._install_fake_transformers(monkeypatch)
        tok = NativeEncoderTokenizer()

        result = attach_chat_encoder(tok, model_type="qwen4_moe")

        assert result is tok
        assert type(tok) is NativeEncoderTokenizer
        assert tok.chat_template is None
        assert has_chat_encoder(tok)
        assert tok.merlina_chat_encoder == "qwen4_moe"

    def test_falls_back_to_class_name_when_model_type_missing(self, monkeypatch):
        _, _, NativeEncoderTokenizer = self._install_fake_transformers(monkeypatch)
        tok = NativeEncoderTokenizer()

        attach_chat_encoder(tok)

        assert has_chat_encoder(tok)
        assert tok.merlina_chat_encoder == "NativeEncoderTokenizer"

    def test_does_not_mark_plain_subclass_inheriting_base_method(self, monkeypatch):
        _, PlainTokenizer, _ = self._install_fake_transformers(monkeypatch)
        tok = PlainTokenizer()

        attach_chat_encoder(tok, model_type="llama")

        assert not has_chat_encoder(tok)

    def test_does_not_mark_when_jinja_chat_template_already_present(self, monkeypatch):
        _, _, NativeEncoderTokenizer = self._install_fake_transformers(monkeypatch)
        tok = NativeEncoderTokenizer()
        tok.chat_template = "{{ messages }}"

        attach_chat_encoder(tok, model_type="qwen4_moe")

        assert not has_chat_encoder(tok)

    def test_handles_missing_or_mocked_transformers_gracefully(self, monkeypatch):
        tok = SimpleNamespace(chat_template=None)

        # Missing module
        monkeypatch.setitem(sys.modules, "transformers", None)
        assert _has_native_chat_encoder(tok) is False

        # Non-type PreTrainedTokenizerBase (MagicMock)
        mock_mod = MagicMock()
        mock_mod.PreTrainedTokenizerBase = MagicMock()
        monkeypatch.setitem(sys.modules, "transformers", mock_mod)
        assert _has_native_chat_encoder(tok) is False

        # Stub base class without apply_chat_template (mirrors tests/conftest.py)
        class BareBase:
            pass

        class BareChild(BareBase):
            pass

        bare_mod = types.ModuleType("transformers")
        bare_mod.PreTrainedTokenizerBase = BareBase
        monkeypatch.setitem(sys.modules, "transformers", bare_mod)
        assert _has_native_chat_encoder(BareChild()) is False

    def test_conversation_sft_and_formatter_accept_native_chat_encoder(self, monkeypatch):
        _, _, NativeEncoderTokenizer = self._install_fake_transformers(monkeypatch)
        tok = attach_chat_encoder(NativeEncoderTokenizer(), model_type="qwen4_moe")

        # TokenizerFormatter accepts it without falling back
        formatter = get_formatter("tokenizer", tokenizer=tok)
        assert formatter.has_chat_template is True

        # Conversation SFT renderer accepts it and masks user/trains assistant
        renderer = build_conversation_renderer(_dummy_config(), tok)
        rows, report = tokenize_local_sft_conversations(
            [
                {
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {"role": "assistant", "content": "hello"},
                    ]
                }
            ],
            renderer,
            max_length=1024,
            train_on="all_assistant",
        )
        assert report["rows_trained"] == 1
        assert report["render_errors"] == 0
        trained = "".join(chr(i) for i, lbl in zip(rows[0]["input_ids"], rows[0]["labels"]) if lbl != -100)
        masked = "".join(chr(i) for i, lbl in zip(rows[0]["input_ids"], rows[0]["labels"]) if lbl == -100)
        assert "hello" in trained
        assert "hi" in masked and "hi" not in trained

    def test_conversation_sft_rejects_tokenizer_with_neither_template_nor_encoder(self, monkeypatch):
        _, PlainTokenizer, _ = self._install_fake_transformers(monkeypatch)
        tok = attach_chat_encoder(PlainTokenizer(), model_type="llama")
        tok.name_or_path = "fake/plain"

        with pytest.raises(ValueError, match="has no chat_template"):
            build_conversation_renderer(_dummy_config(), tok)
