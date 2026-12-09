"""
Tinker: multi-turn and tool-calling rows, rendered whole, with a loss mask per assistant turn.

The flat path (``prompt`` / ``chosen`` strings) has one trained span per row. A conversation
(an OpenAI-style ``messages`` list, optionally with ``tools``) has one per assistant turn, and
flattening it (all user turns into one prompt, all assistant turns into one completion) trains
a dialogue the model never sees. So on the Tinker path such rows are rendered here instead:

1. The whole conversation is rendered once with the model's own chat template (``tools=``,
   ``reasoning_effort`` and ``enable_thinking`` passed through) and tokenized.
2. Each trained assistant turn ``i`` is located by rendering prefixes: ``messages[:i]`` with
   ``add_generation_prompt=True`` gives where the turn starts, ``messages[:i + 1]`` where it
   ends. Both must be exact *token* prefixes of the full rendering; the tokens between them
   (the role header, unless the template puts it in the generation prompt, through the
   end-of-turn tokens) get weight 1. This is the same split PR #180 uses for single-turn rows,
   so a one-turn conversation trains on exactly the tokens the flat path would.
3. Everything else (system, user turns, tool results, tool schemas, untrained assistant turns)
   has weight 0.

**Never guess.** If a prefix is not a token prefix of the full rendering, the template rewrites
earlier turns depending on what follows them (Qwen3-style templates drop ``reasoning_content``
from assistant turns before the last user message; some fold tool results into neighbouring
turns). There is then no honest answer to "which tokens are turn ``i``", so the row is an error
with a message saying so, counted against ``prompt_truncation_tolerance``.

**tinker-cookbook parity (Inkling / tml_v0).** Tinker serves Inkling through tinker-cookbook's
``tml_v0`` renderer, and the HF template disagrees with it on two constructs. Where they
disagree we follow the cookbook (``layout="tml_v0"``, chosen for ``thinkingmachines/Inkling*``):

* *Tool declarations with a system prompt.* The HF template always emits the tool declaration
  first; the cookbook's OpenAI-request conversion (``create_conversation_prefix_with_tools``,
  used by its LiteLLM provider and capture proxy) puts the first system message first, then the
  declaration. The declaration block is still rendered by the HF template (never hand-written);
  it is moved after the first system message, and the move is verified to be a pure
  reordering of the template's own blocks.
* *Tool results without a ``name``.* The HF template looks the tool name up from the matching
  ``tool_call_id``; the cookbook renders the bare tool header. Such results are rendered
  without the ``tool_call_id`` lookup, and the plan counts them.

Messages after the last assistant message carry no loss and are dropped (the cookbook drops
them too). Nothing here imports the Tinker SDK.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

TRAIN_ON_CHOICES = ("all_assistant", "last_assistant")
DEFAULT_TRAIN_ON = "all_assistant"
ROLES = ("system", "user", "assistant", "tool")
_MESSAGE_KEYS = ("role", "content", "tool_calls", "reasoning_content", "name", "tool_call_id")
# Errors kept verbatim in the report (the rest are only counted).
MAX_REPORTED_ERRORS = 5


class ConversationError(ValueError):
    """A row can't be rendered with a trustworthy loss mask; it is skipped and counted."""


def cookbook_layout(hf_repo: str) -> Optional[str]:
    """The tinker-cookbook renderer whose conventions override the HF template, if any."""
    return "tml_v0" if str(hf_repo).lower().startswith("thinkingmachines/inkling") else None


# --------------------------------------------------------------------------
# Row shapes
# --------------------------------------------------------------------------

def _is_message_list(value: Any) -> bool:
    return (isinstance(value, list) and bool(value)
            and all(isinstance(m, dict) and "role" in m for m in value))


def is_conversation_row(row: Dict[str, Any]) -> bool:
    """An SFT ``messages`` row, or a DPO row whose ``prompt`` is a message list."""
    return _is_message_list(row.get("messages")) or _is_message_list(row.get("prompt"))


def _parse_json(value: Any, what: str) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError as e:
            raise ConversationError(f"{what} is a string but not valid JSON ({e})") from e
    return value


def normalize_tools(tools: Any) -> Optional[List[Dict[str, Any]]]:
    """``tools`` as a list of function schemas (a JSON string is parsed), or None when empty."""
    tools = _parse_json(tools, "tools")
    if not tools:
        return None
    if not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools):
        raise ConversationError("tools must be a list of function schemas (OpenAI format)")
    return tools


def _has_null(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, dict):
        return any(_has_null(v) for v in value.values())
    if isinstance(value, list):
        return any(_has_null(v) for v in value)
    return False


def _count(counters: Optional[Dict[str, int]], key: str) -> None:
    if counters is not None:
        counters[key] = counters.get(key, 0) + 1


def _normalize_call(call: Any, where: str) -> Dict[str, Any]:
    if not isinstance(call, dict):
        raise ConversationError(f"{where}: a tool call must be an object")
    fn = call.get("function") if isinstance(call.get("function"), dict) else call
    name = fn.get("name")
    if not isinstance(name, str) or not name:
        raise ConversationError(f"{where}: a tool call has no function name")
    args = _parse_json(fn.get("arguments"), f"{where}: tool call arguments")
    if args is None:
        args = {}
    if not isinstance(args, dict):
        raise ConversationError(f"{where}: tool call arguments must be a JSON object")
    out: Dict[str, Any] = {"type": "function", "function": {"name": name, "arguments": args}}
    if call.get("id"):
        out["id"] = call["id"]
    return out


def normalize_messages(messages: Any, *, layout: Optional[str] = None,
                       counters: Optional[Dict[str, int]] = None) -> List[Dict[str, Any]]:
    """Validate OpenAI-style messages and put them in the shape chat templates expect.

    Arrow-backed datasets fill missing fields with None, so None-valued keys are dropped;
    tool-call arguments stored as JSON strings are parsed (templates index them as mappings).
    """
    if not _is_message_list(messages):
        raise ConversationError("messages must be a non-empty list of {role, content} objects")
    out: List[Dict[str, Any]] = []
    for i, raw in enumerate(messages):
        where = f"message {i}"
        msg = {k: raw[k] for k in _MESSAGE_KEYS if raw.get(k) is not None}
        role = str(msg.get("role", "")).lower()
        if role not in ROLES:
            raise ConversationError(f"{where}: unknown role {msg.get('role')!r} (expected one of "
                                    f"{', '.join(ROLES)})")
        msg["role"] = role
        content = msg.get("content")
        if content is not None and not isinstance(content, (str, list)):
            raise ConversationError(f"{where}: content must be a string, a list of parts or null")
        if role == "assistant":
            calls = msg.get("tool_calls")
            if calls:
                if not isinstance(calls, list):
                    raise ConversationError(f"{where}: tool_calls must be a list")
                msg["tool_calls"] = [_normalize_call(c, where) for c in calls]
                if any(_has_null(c["function"]["arguments"]) for c in msg["tool_calls"]):
                    _count(counters, "tool_calls_with_null_arguments")
            else:
                msg.pop("tool_calls", None)
            if msg.get("reasoning_content") == "":
                msg.pop("reasoning_content")
            if content is None and not msg.get("tool_calls") and not msg.get("reasoning_content"):
                raise ConversationError(f"{where}: an assistant message with no content, "
                                        "reasoning or tool calls")
        else:
            for key in ("tool_calls", "reasoning_content"):
                if msg.get(key):
                    raise ConversationError(f"{where}: only assistant messages can carry {key}")
                msg.pop(key, None)
            if content is None:
                msg["content"] = ""
        if role == "tool" and layout == "tml_v0" and not msg.get("name") and msg.get("tool_call_id"):
            # tinker-cookbook's tml_v0 renders a tool result's header from its `name` only;
            # the HF template would look the name up via tool_call_id. Follow the cookbook.
            msg.pop("tool_call_id")
            _count(counters, "tool_results_without_name")
        out.append(msg)
    return out


def as_response_messages(value: Any, what: str) -> List[Dict[str, Any]]:
    """A DPO ``chosen``/``rejected``: a string, one assistant message, or a message list."""
    if isinstance(value, str):
        if not value:
            raise ConversationError(f"{what} is empty")
        return [{"role": "assistant", "content": value}]
    if isinstance(value, dict):
        return [value]
    if _is_message_list(value):
        return list(value)
    raise ConversationError(f"{what} must be a string, an assistant message or a message list")


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

def _encode(tokenizer: Any, text: str) -> List[int]:
    return list(tokenizer.encode(text or "", add_special_tokens=False))


@dataclass
class ConversationRenderer:
    """Renders conversations with one tokenizer's chat template and fixed options."""
    tokenizer: Any
    template_kwargs: Dict[str, Any] = field(default_factory=dict)  # reasoning_effort, ...
    enable_thinking: bool = True          # static value (auto_detect_thinking off)
    auto_detect_thinking: bool = True     # per row: on iff an assistant turn reasons
    layout: Optional[str] = None          # "tml_v0": follow tinker-cookbook where it differs

    def _thinking(self, messages: Sequence[Dict[str, Any]]) -> bool:
        if not self.auto_detect_thinking:
            return bool(self.enable_thinking)
        for m in messages:
            if m["role"] != "assistant":
                continue
            content = m.get("content")
            if m.get("reasoning_content") or (isinstance(content, str) and "<think>" in content
                                              and "</think>" in content):
                return True
        return False

    def _apply(self, messages: Sequence[Dict[str, Any]], tools: Optional[list],
               add_generation_prompt: bool, thinking: bool) -> str:
        kwargs = dict(self.template_kwargs)
        if tools:
            kwargs["tools"] = tools
        return self.tokenizer.apply_chat_template(
            list(messages), tokenize=False, add_generation_prompt=add_generation_prompt,
            enable_thinking=thinking, **kwargs)

    def render(self, messages: Sequence[Dict[str, Any]], tools: Optional[list],
               add_generation_prompt: bool, thinking: bool) -> str:
        if not (self.layout == "tml_v0" and tools and messages and messages[0]["role"] == "system"):
            return self._apply(messages, tools, add_generation_prompt, thinking)
        # tinker-cookbook order: first system message, then the tool declaration. Every block
        # still comes from the template; we only check it is a pure reordering and move one.
        with_tools = self._apply(messages, tools, add_generation_prompt, thinking)
        without = self._apply(messages, None, add_generation_prompt, thinking)
        # The first system message's own block: rendering it twice adds exactly one copy.
        once = self._apply(messages[:1], None, False, thinking)
        twice = self._apply([messages[0], messages[0]], None, False, thinking)
        system_block = twice[:len(twice) - len(once)]
        if not (with_tools.endswith(without) and twice == system_block + once and system_block):
            raise ConversationError("the chat template's tool declaration or system prompt isn't a "
                                    "separate block, so the declaration can't be placed after the "
                                    "system prompt as tinker-cookbook does")
        declaration = with_tools[:len(with_tools) - len(without)]
        if not without.startswith(system_block):
            raise ConversationError("the system prompt's rendering isn't a prefix of the "
                                    "conversation's, so the tool declaration can't be placed "
                                    "after it as tinker-cookbook does")
        return system_block + declaration + without[len(system_block):]


@dataclass
class RenderedConversation:
    """One conversation: its text, tokens, and the token/char spans that carry loss."""
    text: str
    tokens: List[int]
    spans: List[Tuple[int, int]]          # [start, end) token indices, ascending
    char_spans: List[Tuple[int, int]]     # the same spans in ``text``

    def token_weights(self) -> List[float]:
        weights = [0.0] * len(self.tokens)
        for a, b in self.spans:
            for k in range(a, b):
                weights[k] = 1.0
        return weights


def trained_indices(messages: Sequence[Dict[str, Any]], train_on: str,
                    first: int = 0) -> List[int]:
    """Assistant message indices (at or after ``first``) that carry loss."""
    idx = [i for i, m in enumerate(messages) if m["role"] == "assistant" and i >= first]
    if train_on == "last_assistant":
        return idx[-1:]
    if train_on != "all_assistant":
        raise ValueError(f"train_on must be one of {', '.join(TRAIN_ON_CHOICES)}, got {train_on!r}")
    return idx


def render_conversation(renderer: ConversationRenderer, messages: Sequence[Dict[str, Any]],
                        tools: Optional[list], trained: Iterable[int]) -> RenderedConversation:
    """Render ``messages`` once and locate each trained assistant turn by prefix rendering.

    Raises :class:`ConversationError` unless every prefix used is an exact token prefix
    of the full rendering.
    """
    messages = list(messages)
    trained = sorted(set(trained))
    if not trained:
        raise ConversationError("no assistant message to train on")
    last = trained[-1]
    messages = messages[:last + 1]            # trailing turns carry no loss
    thinking = renderer._thinking(messages)
    tok = renderer.tokenizer
    try:
        text = renderer.render(messages, tools, False, thinking)
    except ConversationError:
        raise
    except Exception as e:
        raise ConversationError(f"the chat template failed on this conversation: {e}") from e
    ids = _encode(tok, text)

    spans: List[Tuple[int, int]] = []
    char_spans: List[Tuple[int, int]] = []
    cursor = 0
    for i in trained:
        try:
            start_text = renderer.render(messages[:i], tools, True, thinking)
            end_text = renderer.render(messages[:i + 1], tools, False, thinking)
        except ConversationError:
            raise
        except Exception as e:
            raise ConversationError(f"the chat template failed rendering the conversation up to "
                                    f"assistant message {i}: {e}") from e
        bounds = []
        for label, part in (("before", start_text), ("through", end_text)):
            part_ids = _encode(tok, part)
            if not text.startswith(part) or ids[:len(part_ids)] != part_ids:
                raise ConversationError(
                    f"rendering the conversation {label} assistant message {i} is not a prefix of "
                    "rendering the whole conversation: the chat template renders earlier turns "
                    "differently depending on what follows (e.g. it drops reasoning from "
                    "assistant turns before the last user message), so which tokens belong to "
                    "this turn can't be determined. Use train_on='last_assistant', or remove "
                    "the construct the template rewrites.")
            bounds.append((len(part_ids), len(part)))
        (a, ca), (b, cb) = bounds
        if b <= a or a < cursor:
            raise ConversationError(f"assistant message {i} renders to no tokens of its own")
        spans.append((a, b))
        char_spans.append((ca, cb))
        cursor = b
    return RenderedConversation(text=text, tokens=ids, spans=spans, char_spans=char_spans)


def fit_conversation(conv: RenderedConversation, max_length: int,
                     prompt_truncation: Optional[str]) -> Tuple[Optional[RenderedConversation], str]:
    """Fit a rendered conversation into ``max_length``: ``(conv or None, "ok"|"cut"|"dropped")``.

    A trained span is never cut. ``keep_start`` keeps the conversation up to the end of the
    last trained turn that fits whole (later turns are dropped); ``keep_end`` (the default) and
    ``drop`` drop the row, since keeping the end would lose the system prompt and tool schemas.
    """
    if len(conv.tokens) <= max_length:
        return conv, "ok"
    if (prompt_truncation or "keep_end") != "keep_start":
        return None, "dropped"
    kept = [(s, c) for s, c in zip(conv.spans, conv.char_spans) if s[1] <= max_length]
    if not kept:
        return None, "dropped"
    end, cend = kept[-1][0][1], kept[-1][1][1]
    return RenderedConversation(text=conv.text[:cend], tokens=conv.tokens[:end],
                                spans=[s for s, _ in kept], char_spans=[c for _, c in kept]), "cut"


# --------------------------------------------------------------------------
# Rows -> sequences
# --------------------------------------------------------------------------

def render_row(renderer: ConversationRenderer, row: Dict[str, Any], mode: str, train_on: str,
               counters: Optional[Dict[str, int]] = None) -> List[Tuple[str, RenderedConversation]]:
    """One row -> ``[(label, conversation)]``: one for SFT, (chosen, rejected) for DPO."""
    tools = normalize_tools(row.get("tools"))
    if tools and _has_null(tools):
        _count(counters, "tools_with_null_values")
    if mode == "dpo":
        if not _is_message_list(row.get("prompt")):
            raise ConversationError("DPO conversation rows need `prompt` as a message list, plus "
                                    "`chosen` and `rejected` (each a string, an assistant message "
                                    "or a message list)")
        out = []
        for side in ("chosen", "rejected"):
            prompt = list(row["prompt"])
            msgs = normalize_messages(prompt + as_response_messages(row.get(side), side),
                                      layout=renderer.layout, counters=counters)
            # Only the response is trained; earlier assistant turns in the prompt are context.
            trained = trained_indices(msgs, "all_assistant", first=len(prompt))
            if not trained:
                raise ConversationError(f"{side} has no assistant message")
            out.append((side, render_conversation(renderer, msgs, tools, trained)))
        return out
    msgs = normalize_messages(row.get("messages"), layout=renderer.layout, counters=counters)
    return [("chosen", render_conversation(renderer, msgs, tools, trained_indices(msgs, train_on)))]


def _percentiles(values: Sequence[int]) -> Dict[str, int]:
    from src.prompt_budget import _percentiles as pct
    return pct(values)


def tokenize_conversations(rows: Sequence[Dict[str, Any]], renderer: ConversationRenderer, mode: str,
                           max_length: int, *, train_on: str = DEFAULT_TRAIN_ON,
                           prompt_truncation: Optional[str] = None):
    """Conversation rows -> ``(examples, report, samples)``.

    ``examples`` are ``TokenizedSequence`` (SFT) or ``(chosen, rejected)`` pairs (DPO), as
    :func:`src.remote.providers.tinker.tokenize_rows` returns. ``report`` counts every row
    that was not trained in full; ``samples`` are rendered texts for the tokenizer parity check.
    DPO pairs that don't fit ``max_length`` are dropped whatever ``prompt_truncation`` says, so
    both sides of a pair always see the same conversation.
    """
    from .tinker import TokenizedSequence

    mode = mode.lower()
    if train_on not in TRAIN_ON_CHOICES:
        raise ValueError(f"train_on must be one of {', '.join(TRAIN_ON_CHOICES)}, got {train_on!r}")
    counters: Dict[str, int] = {}
    examples: List[Any] = []
    samples: List[str] = []
    errors: List[str] = []
    n_errors = dropped = cut = turns = 0
    lengths: List[int] = []
    for n, row in enumerate(rows):
        try:
            rendered = render_row(renderer, row, mode, train_on, counters)
        except ConversationError as e:
            n_errors += 1
            if len(errors) < MAX_REPORTED_ERRORS:
                errors.append(f"row {n}: {e}")
            continue
        lengths.append(max(len(c.tokens) for _, c in rendered))
        truncation = "drop" if mode == "dpo" else prompt_truncation
        fitted = [fit_conversation(c, max_length, truncation) for _, c in rendered]
        if any(status == "dropped" for _, status in fitted):
            dropped += 1
            continue
        cut += int(any(status == "cut" for _, status in fitted))
        seqs = []
        for conv, _ in fitted:
            weights = conv.token_weights()
            seqs.append(TokenizedSequence(tokens=conv.tokens, weights=weights[1:]))
            turns += len(conv.spans)
        if len(samples) < 2:
            samples.extend(conv.text for conv, _ in fitted)
        examples.append(tuple(seqs) if mode == "dpo" else seqs[0])

    rows_n = len(rows)
    unusable = n_errors + dropped + cut
    report = {
        "rows": rows_n,
        "rows_trained": len(examples),
        "train_on": "response (DPO)" if mode == "dpo" else train_on,
        "assistant_turns_trained": turns,
        "render_errors": n_errors,
        "errors": errors,
        "rows_dropped_too_long": dropped,
        "rows_cut_to_fit": cut,
        "max_length": int(max_length),
        "truncation": "drop" if mode == "dpo" else (prompt_truncation or "keep_end"),
        "tokens": _percentiles(lengths),
        "unusable_fraction": (unusable / rows_n) if rows_n else 0.0,
        "tool_results_without_name": counters.get("tool_results_without_name", 0),
        "tool_calls_with_null_arguments": counters.get("tool_calls_with_null_arguments", 0),
        "tools_with_null_values": counters.get("tools_with_null_values", 0),
        "layout": renderer.layout or "chat_template",
    }
    return examples, report, samples


def format_report(report: Dict[str, Any]) -> str:
    """One line for the plan's warnings."""
    t = report["tokens"]
    parts = [f"Conversation rows: {report['rows_trained']}/{report['rows']} trained "
             f"({report['assistant_turns_trained']} assistant turns, train_on={report['train_on']}); "
             f"tokens p50/p95/max = {t['p50']}/{t['p95']}/{t['max']}"]
    if report["render_errors"]:
        parts.append(f"{report['render_errors']} rows could not be rendered with a trustworthy "
                     f"loss mask (first: {report['errors'][0]})")
    if report["rows_dropped_too_long"]:
        parts.append(f"{report['rows_dropped_too_long']} rows dropped: longer than "
                     f"max_length={report['max_length']} (truncation={report['truncation']})")
    if report["rows_cut_to_fit"]:
        parts.append(f"{report['rows_cut_to_fit']} rows cut after the last assistant turn that "
                     "fits (keep_start)")
    if report.get("tool_results_without_name"):
        parts.append(f"{report['tool_results_without_name']} tool results have no `name` and render "
                     "with a bare tool header, as tinker-cookbook's tml_v0 does (add `name` to "
                     "include the tool name)")
    nulls = report.get("tool_calls_with_null_arguments", 0) + report.get("tools_with_null_values", 0)
    if nulls:
        parts.append(f"{nulls} tool calls/schemas contain null values, which are trained as `null`. "
                     "A dataset stored with tool-call arguments or schemas as objects in one merged "
                     "(Arrow) schema gets every other row's keys as null; if that's what these are, "
                     "store them as JSON strings")
    return "; ".join(parts) + "."


def has_notes(report: Dict[str, Any]) -> bool:
    """Whether the report has anything the plan should warn about."""
    return any(report.get(k) for k in ("render_errors", "rows_dropped_too_long", "rows_cut_to_fit",
                                       "tool_results_without_name", "tool_calls_with_null_arguments",
                                       "tools_with_null_values"))


def check_report(report: Dict[str, Any], tolerance: Optional[float]) -> None:
    """Raise ``PromptTruncationError`` when too many rows can't be trained in full.

    Same knob as flat rows (``prompt_truncation_tolerance``): rows that fail to render, are
    dropped for length, or lose turns to ``keep_start`` all count.
    """
    from src.prompt_budget import DEFAULT_TRUNCATION_TOLERANCE, PromptTruncationError
    if tolerance is None:
        tolerance = DEFAULT_TRUNCATION_TOLERANCE
    if report["rows"] and report["unusable_fraction"] > tolerance:
        unusable = report["render_errors"] + report["rows_dropped_too_long"] + report["rows_cut_to_fit"]
        fixes = []
        if report["render_errors"]:
            fixes.append("fix or remove the rows that fail to render (see the plan's conversations "
                         "report for the first errors)")
        if report["rows_dropped_too_long"] or report["rows_cut_to_fit"]:
            fixes.append(f"raise max_length (conversation tokens p99 is {report['tokens']['p99']}, "
                         f"max {report['tokens']['max']})")
        fixes.append("set prompt_truncation_tolerance=1.0 to train on the rest anyway")
        raise PromptTruncationError(
            f"{unusable} of {report['rows']} conversation rows ({report['unusable_fraction']:.0%}) "
            f"can't be trained in full, above the allowed {tolerance:.0%}. "
            + format_report(report) + " To fix: " + "; or ".join(fixes) + ".")


# --------------------------------------------------------------------------
# Preview segments
# --------------------------------------------------------------------------

def _decode(tokenizer: Any, ids: Sequence[int]) -> str:
    try:
        return tokenizer.decode(list(ids), clean_up_tokenization_spaces=False)
    except TypeError:
        return tokenizer.decode(list(ids))


def segments(tokenizer: Any, tokens: Sequence[int], weights: Sequence[float]) -> List[Dict[str, Any]]:
    """Runs of trained / untrained tokens as ``[{text, trained, tokens}]``.

    ``weights`` aligns with ``tokens[1:]`` (the targets), as on ``TokenizedSequence``; the
    first token is never a target. Decoding the exact token runs shows exactly what is trained.
    """
    flags = [False] + [bool(w) for w in weights]
    out: List[Dict[str, Any]] = []
    start = 0
    for k in range(1, len(tokens) + 1):
        if k == len(tokens) or flags[k] != flags[start]:
            out.append({"text": _decode(tokenizer, tokens[start:k]), "trained": flags[start],
                        "tokens": k - start})
            start = k
    return out
