"""Flat (prompt/chosen/rejected) datasets with Tinker's own tokenizer.

Regression: Tinker's tokenizer (tml-renderers) can't be pickled, and the flat path formats rows
inside ``datasets.Dataset.map(num_proc>1)``, which pickles the formatter and the tokenizer it
holds. With the ``TinkerIdsTokenizer`` handed to the formatter, plan previews and dry/live job
submissions on flat datasets failed with "cannot pickle '...H200kBaseChatTokenizer' object".
Rows are now rendered with the HF tokenizer and encoded with Tinker's ids afterwards.

Two layers: a fake Tinker tokenizer that refuses to pickle (runs everywhere), and the real
Inkling-2-Mini tokenizers through the real paths, checked against tinker-cookbook's tml_v0
renderer (skipped when tinker-cookbook / tml-renderers or the HF tokenizer aren't available).
"""

import json
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.remote.providers import tinker as tk
from tests.test_tinker_conversations import ChatMLTokenizer, conv_cfg, write_rows

INKLING = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


class UnpicklableTml:
    """Stands in for tml-renderers' tokenizer: real-looking ids, and no pickling."""

    def __init__(self):
        self.specials = {s: 900 + i for i, s in enumerate(ChatMLTokenizer.SPECIALS)}

    def encode_ordinary(self, text):
        return [5000 + ord(c) for c in text]

    def encode_special(self, token):
        return self.specials[token]

    def decode(self, ids):
        return "".join(chr(i - 5000) for i in ids)

    def __reduce__(self):
        raise TypeError(f"cannot pickle '{type(self).__name__}' object")

    __reduce_ex__ = lambda self, protocol: self.__reduce__()   # noqa: E731
    __getstate__ = __reduce__


@pytest.fixture
def unpicklable_tml(monkeypatch):
    monkeypatch.setattr(tk, "_tml_family_tokenizer", lambda repo: (UnpicklableTml(), "fake tml"))


def flat_rows(n=12):
    return [{"prompt": f"Question {i}: is ++++ + fine?", "chosen": f"Yes {i}.", "rejected": f"No {i}."}
            for i in range(n)]


def flat_cfg(tmp_path, mode="sft", n=12):
    return conv_cfg(write_rows(tmp_path, flat_rows(n)), base_model=INKLING, training_mode=mode,
                    shuffle_dataset=False)


def test_the_fake_really_refuses_to_pickle(unpicklable_tml):
    tok = tk.with_tinker_ids(ChatMLTokenizer(), INKLING)
    assert isinstance(tok, tk.TinkerIdsTokenizer)
    with pytest.raises(TypeError, match="cannot pickle"):
        pickle.dumps(tok)


@pytest.mark.parametrize("mode", ["sft", "dpo"])
def test_prepare_dataset_flat_rows(tmp_path, unpicklable_tml, mode):
    """What a dry run and a live run call: the real loader + datasets.map, then Tinker's ids."""
    cfg = flat_cfg(tmp_path, mode)
    prepared = tk.prepare_dataset(cfg, None, tokenizer_loader=lambda c: ChatMLTokenizer(),
                                  rows_loader=tk.load_formatted_rows)
    assert isinstance(prepared.tokenizer, tk.TinkerIdsTokenizer)
    assert prepared.stats.num_examples == 12
    first = prepared.examples[0][0] if mode == "dpo" else prepared.examples[0]
    assert first.tokens[0] == 900                 # <|im_start|>, as Tinker's special id
    assert prepared.tokenizer.decode(first.tokens).startswith("<|im_start|>user\nQuestion 0:")
    assert all(t >= 900 for t in first.tokens)    # every id from the (fake) Tinker tokenizer


def test_preview_flat_rows(tmp_path, unpicklable_tml):
    cfg = flat_cfg(tmp_path)
    out = tk.preview_rendering(cfg, 3, tokenizer_loader=lambda c: ChatMLTokenizer())
    assert out["row_kind"] == "prompt_completion" and out["token_ids"].startswith("Tinker's tokenizer")
    assert [r["error"] for r in out["rows"]] == [None, None, None]
    trained = "".join(s["text"] for s in out["rows"][0]["sequences"][0]["segments"] if s["trained"])
    assert trained == "Yes 0.<|im_end|>\n"


# ---------------------------------------------------------------- real tokenizers

REAL_CHECK = r'''
import json, sys, tempfile
sys.path.insert(0, sys.argv[1])
try:
    import tml_renderers  # noqa: F401
    from tinker_cookbook import renderers
    from tinker_cookbook.renderers import TrainOnWhat
    from tinker_cookbook.tokenizer_utils import get_tokenizer as cookbook_tokenizer
    from transformers import AutoTokenizer
    try:
        AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini", local_files_only=True)
    except Exception:
        AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
    tml = cookbook_tokenizer("thinkingmachines/Inkling-2-Mini")
    renderer = renderers.get_renderer("tml_v0", tml)
except Exception as e:
    print("unavailable:", type(e).__name__, e)
    sys.exit(77)

import merlina
from fastapi.testclient import TestClient
from src.remote.providers import tinker as tk

# Purpura-style rows: flat prompt / chosen / rejected, no system column.
BITS = ["Rate it ++++ + or ? .... !!", "Héllo wörld ✨ 漢字 🙂", "```python\nprint(1)\n```",
        "  two  spaces  ", "Line one\nLine two\n", "x ** 2 == 4; y -= 1", "Ünïcødé — “quotes”",
        "1234567 + 89 = 1234656.", "Tabs\tand\ttabs", "Trailing newline\n"]
ROWS = [{"prompt": f"Story {i}: {BITS[i % 10]} Continue it.",
         "chosen": f"Chapter {i}. {BITS[(i + 3) % 10]} The end.",
         "rejected": f"No. {BITS[(i + 7) % 10]}"} for i in range(20)]
path = tempfile.mkdtemp() + "/flat.json"
json.dump(ROWS, open(path, "w"))

def cfg(mode, **dataset):
    return merlina.TrainingConfig(
        base_model="thinkingmachines/Inkling-2-Mini:peft:65536:free", output_name="flat-check",
        training_mode=mode, use_4bit=False, shuffle_dataset=False, max_length=4096,
        dataset={"source": {"source_type": "local_file", "file_path": path, "file_format": "json"},
                 "format": {"format_type": "tokenizer", "reasoning_effort": 0.0},
                 "max_samples": 64, **dataset},
        remote={"enabled": True, "provider": "tinker"})

def cookbook(row, response):
    msgs = [{"role": "user", "content": row["prompt"], "trainable": False},
            {"role": "assistant", "content": [{"type": "text", "text": response}], "trainable": True}]
    model_input, weights = renderer.build_supervised_example(msgs, TrainOnWhat.CUSTOMIZED, effort=0.0)
    return model_input.to_ints(), [float(w) for w in weights.tolist()][1:]

counts = {}
for mode in ("sft", "dpo"):
    prepared = tk.prepare_dataset(cfg(mode), None, tokenizer_loader=tk.load_hf_tokenizer,
                                  rows_loader=tk.load_formatted_rows)
    assert isinstance(prepared.tokenizer, tk.TinkerIdsTokenizer), prepared.token_ids
    assert prepared.stats.num_examples == len(ROWS), prepared.stats
    n = 0
    for row, ex in zip(ROWS, prepared.examples):
        for side, seq in zip(("chosen", "rejected"), ex if mode == "dpo" else (ex,)):
            ids, weights = cookbook(row, row[side])
            assert seq.tokens == ids, (mode, side, tml.decode(seq.tokens), tml.decode(ids))
            assert seq.weights == weights, (mode, side)
            n += 1
    counts[mode] = n

preview = tk.preview_rendering(cfg("sft"), 1)
assert preview["token_ids"].startswith("Tinker's tokenizer") and preview["rows"][0]["error"] is None
resp = TestClient(merlina.app).post("/remote/plan?preview_rows=1", json=cfg("sft").model_dump())
assert resp.status_code == 200, resp.text
body = resp.json()["preview"]
assert "error" not in body and body["rows"][0]["sequences"], body
print(f"ok: sft {counts['sft']}/{len(ROWS)}, dpo {counts['dpo']}/{2 * len(ROWS)} flat sequences "
      "identical (tokens and weights) to tinker-cookbook's tml_v0 at effort 0.0; preview and "
      "/remote/plan?preview_rows=1 render")
'''


class TestRealTinkerTokenizer:
    """The real Inkling-2-Mini tokenizers through the flat path, the preview and /remote/plan."""

    def test_flat_rows_match_tml_v0(self):
        root = str(Path(__file__).parent.parent)
        try:
            proc = subprocess.run([sys.executable, "-c", REAL_CHECK, root], capture_output=True,
                                  text=True, timeout=600, cwd=root)
        except subprocess.TimeoutExpired:
            pytest.skip("Inkling-2-Mini tokenizer load timed out")
        if proc.returncode == 77:
            pytest.skip("tinker_cookbook / tml_renderers or the Inkling-2-Mini tokenizer unavailable: "
                        + proc.stdout.strip()[-200:])
        assert proc.returncode == 0 and "ok:" in proc.stdout, proc.stdout[-3000:] + proc.stderr[-5000:]
        print(proc.stdout.strip().splitlines()[-1])
