"""Local multi-turn & tool-calling SFT with per-turn assistant loss masking.

Reuses the exact prefix-validated conversation renderer from
:mod:`src.remote.providers.tinker_conversations` (zero Tinker SDK dependency)
so local Grimoire SFT runs on OpenAI ``messages`` datasets (including
multi-turn dialogues, ``tool_calls``, tool responses, and ``reasoning_content``)
render the whole conversation once with the model's chat template and mask
``labels`` with ``-100`` on every non-trained token (system prompt, tool
schemas, user turns, tool results, and—when ``train_on="last_assistant"``—
earlier assistant turns).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.remote.providers.tinker_conversations import (
    ConversationError,
    ConversationRenderer,
    DEFAULT_TRAIN_ON,
    MAX_REPORTED_ERRORS,
    TRAIN_ON_CHOICES,
    _percentiles,
    check_report,
    fit_conversation,
    format_report,
    render_row,
)

logger = logging.getLogger(__name__)


def resolve_train_on(config: Any) -> str:
    """Resolve ``train_on`` for local SFT (``dataset.train_on`` -> ``remote.train_on`` -> default)."""
    ds = getattr(config, "dataset", None)
    ds_val = getattr(ds, "train_on", None)
    if ds_val:
        return str(ds_val)
    remote = getattr(config, "remote", None)
    remote_val = getattr(remote, "train_on", None)
    if remote_val:
        return str(remote_val)
    return DEFAULT_TRAIN_ON


def should_use_conversation_sft(config: Any) -> bool:
    """True when a local job is eligible for whole-conversation SFT masking."""
    mode = (getattr(config, "training_mode", None) or "").lower()
    if mode != "sft":
        return False
    ds = getattr(config, "dataset", None)
    if ds is None:
        return False
    if not getattr(ds, "convert_messages_format", True):
        return False
    fmt_cfg = getattr(ds, "format", None)
    fmt_type = (getattr(fmt_cfg, "format_type", None) or "").lower()
    return fmt_type == "tokenizer"


def apply_system_prompt_to_messages(
    messages: Sequence[Dict[str, Any]],
    text: str,
    mode: str = "fill_empty",
) -> List[Dict[str, Any]]:
    """Apply ``dataset.system_prompt`` to a ``messages`` list (``fill_empty`` / ``replace_all``)."""
    msgs = [dict(m) for m in messages]
    if msgs and str(msgs[0].get("role", "")).lower() == "system":
        if mode == "replace_all" or not str(msgs[0].get("content") or "").strip():
            msgs[0]["content"] = text
    else:
        msgs.insert(0, {"role": "system", "content": text})
    return msgs


def build_conversation_renderer(config: Any, tokenizer: Any) -> ConversationRenderer:
    """Build a :class:`ConversationRenderer` from ``config.dataset.format``."""
    fmt_cfg = config.dataset.format
    if not getattr(tokenizer, "merlina_chat_encoder", None) and not getattr(tokenizer, "chat_template", None):
        raise ValueError(
            f"Tokenizer '{getattr(tokenizer, 'name_or_path', 'unknown')}' has no chat_template, "
            "so conversation (messages) rows cannot be rendered with format_type='tokenizer'."
        )
    effort = getattr(fmt_cfg, "reasoning_effort", None)
    thinking = getattr(fmt_cfg, "enable_thinking", None)
    return ConversationRenderer(
        tokenizer=tokenizer,
        template_kwargs={"reasoning_effort": effort} if effort is not None else {},
        enable_thinking=True if thinking is None else bool(thinking),
        auto_detect_thinking=bool(getattr(fmt_cfg, "auto_detect_thinking", True)),
    )


def tokenize_local_sft_conversations(
    rows: Sequence[Dict[str, Any]],
    renderer: ConversationRenderer,
    max_length: int,
    *,
    train_on: str = DEFAULT_TRAIN_ON,
    prompt_truncation: Optional[str] = None,
    label_pad_token_id: int = -100,
) -> Tuple[List[Dict[str, List[int]]], Dict[str, Any]]:
    """Render and mask ``messages`` rows into Grimoire SFT rows.

    Each returned item has ``input_ids``, ``attention_mask``, and ``labels``,
    where ``labels[k] == input_ids[k]`` iff position ``k`` belongs to a trained
    assistant turn and ``label_pad_token_id`` (``-100``) otherwise. This matches
    Grimoire's causal shift (``logits[:, :-1]`` vs ``labels[:, 1:]``) and is
    token-for-token equivalent to Tinker's per-turn weights.
    """
    if train_on not in TRAIN_ON_CHOICES:
        raise ValueError(f"train_on must be one of {', '.join(TRAIN_ON_CHOICES)}, got {train_on!r}")

    counters: Dict[str, int] = {}
    tokenized: List[Dict[str, List[int]]] = []
    errors: List[str] = []
    n_errors = dropped = cut = turns = 0
    lengths: List[int] = []

    for idx, row in enumerate(rows):
        try:
            rendered = render_row(renderer, row, "sft", train_on, counters)
        except ConversationError as exc:
            n_errors += 1
            if len(errors) < MAX_REPORTED_ERRORS:
                errors.append(f"row {idx}: {exc}")
            continue

        _, conv = rendered[0]
        lengths.append(len(conv.tokens))
        fitted, status = fit_conversation(conv, max_length, prompt_truncation)
        if status == "dropped" or fitted is None:
            dropped += 1
            continue
        if status == "cut":
            cut += 1

        weights = fitted.token_weights()
        labels = [
            tok if w > 0.0 else label_pad_token_id
            for tok, w in zip(fitted.tokens, weights)
        ]
        tokenized.append(
            {
                "input_ids": list(fitted.tokens),
                "attention_mask": [1] * len(fitted.tokens),
                "labels": labels,
            }
        )
        turns += len(fitted.spans)

    rows_n = len(rows)
    unusable = n_errors + dropped + cut
    report: Dict[str, Any] = {
        "rows": rows_n,
        "rows_trained": len(tokenized),
        "train_on": train_on,
        "assistant_turns_trained": turns,
        "render_errors": n_errors,
        "errors": errors,
        "rows_dropped_too_long": dropped,
        "rows_cut_to_fit": cut,
        "max_length": int(max_length),
        "truncation": prompt_truncation or "keep_end",
        "tokens": _percentiles(lengths),
        "unusable_fraction": (unusable / rows_n) if rows_n else 0.0,
        "tool_calls_with_null_arguments": counters.get("tool_calls_with_null_arguments", 0),
        "tools_with_null_values": counters.get("tools_with_null_values", 0),
    }
    return tokenized, report


def record_conversation_reports(
    job_manager: Any,
    job_id: str,
    reports: Dict[str, Any],
) -> None:
    """Merge conversation masking reports into ``job.metrics["conversations"]``."""
    if job_manager is None or not reports:
        return
    try:
        job = job_manager.get_job(job_id)
        metrics = dict((job.metrics if job else None) or {})
        metrics["conversations"] = reports
        job_manager.update_job(job_id, metrics=metrics)
    except Exception:
        logger.debug("Could not store conversation SFT report for job %s", job_id, exc_info=True)


def _extract_conversation_rows(raw_dataset: Any, config: Any) -> List[Dict[str, Any]]:
    columns = set(raw_dataset.column_names)
    keep = tuple(k for k in ("messages", "tools") if k in columns)
    rows = [{k: row[k] for k in keep} for row in raw_dataset]
    sys_prompt = getattr(config.dataset, "system_prompt", None)
    if sys_prompt:
        mode = getattr(config.dataset, "system_prompt_mode", "fill_empty")
        for row in rows:
            row["messages"] = apply_system_prompt_to_messages(row["messages"], sys_prompt, mode)
    return rows


def prepare_local_sft_datasets(
    *,
    config: Any,
    tokenizer: Any,
    loader: Any,
    additional_loaders: Optional[List[Tuple[Any, Any, bool]]],
    eval_loader: Any,
    eval_column_mapping: Optional[dict],
    formatter: Any,
    evals_disabled: bool,
    job_manager: Any = None,
    job_id: Optional[str] = None,
) -> Tuple[Any, Any, bool]:
    """Prepare local SFT train/eval datasets, using per-turn masking for ``messages`` rows.

    Returns ``(train_dataset, eval_dataset, already_tokenized)``:
    - When ``already_tokenized`` is ``True``, ``train_dataset`` (and ``eval_dataset`` if
      present) already hold ``input_ids`` / ``attention_mask`` / ``labels`` with exact
      per-turn assistant loss masking — ready for ``GrimoireTrainer`` + ``SFTLoss``.
    - When ``already_tokenized`` is ``False``, the returned datasets are formatted flat
      prompt/chosen splits ready for the existing ``budget_splits`` + ``tokenize_sft_row``
      path (without double-loading the primary dataset).
    """
    from datasets import Dataset as HFDataset
    from dataset_handlers import DatasetPipeline
    from dataset_handlers.messages_converter import has_messages_format

    ds = config.dataset
    test_size = 0.0 if evals_disabled else ds.test_size

    def _build_pipeline(convert_messages: bool) -> DatasetPipeline:
        extra = (
            [(l, m, convert_messages) for (l, m, _c) in additional_loaders]
            if additional_loaders
            else None
        )
        return DatasetPipeline(
            loader=loader,
            formatter=formatter,
            column_mapping=ds.column_mapping,
            test_size=test_size,
            max_samples=ds.max_samples,
            seed=config.seed,
            shuffle=config.shuffle_dataset,
            training_mode=config.training_mode,
            convert_messages_format=convert_messages,
            tokenizer=tokenizer,
            additional_loaders=extra,
            deduplicate=ds.deduplicate,
            dedupe_strategy=ds.dedupe_strategy,
            system_prompt=ds.system_prompt,
            system_prompt_mode=ds.system_prompt_mode,
            eval_loader=eval_loader,
            eval_column_mapping=eval_column_mapping,
            eval_convert_messages_format=convert_messages,
        )

    if not should_use_conversation_sft(config):
        train_ds, eval_ds = _build_pipeline(ds.convert_messages_format).prepare()
        return train_ds, eval_ds, False

    raw_pipeline = _build_pipeline(convert_messages=False)
    try:
        raw_train = raw_pipeline._load_combined()
    except Exception as exc:
        logger.warning(
            "Local SFT: could not load combined dataset unflattened to inspect for messages rows "
            "(%s); falling back to standard flattening pipeline.",
            exc,
        )
        train_ds, eval_ds = _build_pipeline(ds.convert_messages_format).prepare()
        return train_ds, eval_ds, False

    if not len(raw_train) or not has_messages_format(raw_train):
        # Not messages rows — finalize this already-loaded table without loading twice.
        finalized = raw_pipeline._finalize(raw_train, is_eval=False)
        if eval_loader is not None:
            raw_eval = raw_pipeline._load_and_map_source(
                eval_loader, eval_column_mapping, ds.convert_messages_format
            )
            eval_ds = raw_pipeline._finalize(raw_eval, is_eval=True)
            return finalized, eval_ds, False
        if not test_size:
            return finalized, None, False
        split = finalized.train_test_split(
            test_size=test_size, seed=config.seed, shuffle=config.shuffle_dataset
        )
        return split["train"], split["test"], False

    # ---- Whole-conversation SFT with per-turn assistant loss masking ----
    if ds.max_samples and len(raw_train) > ds.max_samples:
        logger.info("Local conversation SFT: limiting dataset to %d samples", ds.max_samples)
        raw_train = raw_train.select(range(ds.max_samples))

    raw_eval = None
    if eval_loader is not None:
        raw_eval = raw_pipeline._load_and_map_source(eval_loader, eval_column_mapping, False)
        if len(raw_eval) and not has_messages_format(raw_eval):
            raise ValueError(
                "Primary dataset uses `messages` conversation rows, but explicit eval_source "
                "does not have a `messages` column."
            )
    elif test_size and len(raw_train) >= 2:
        split = raw_train.train_test_split(
            test_size=test_size, seed=config.seed, shuffle=config.shuffle_dataset
        )
        raw_train, raw_eval = split["train"], split["test"]

    renderer = build_conversation_renderer(config, tokenizer)
    train_on = resolve_train_on(config)
    prompt_truncation = getattr(config, "prompt_truncation", None)
    tolerance = getattr(config, "prompt_truncation_tolerance", None)

    train_conv_rows = _extract_conversation_rows(raw_train, config)
    train_tokenized, train_report = tokenize_local_sft_conversations(
        train_conv_rows,
        renderer,
        int(config.max_length),
        train_on=train_on,
        prompt_truncation=prompt_truncation,
    )
    logger.info("Local SFT (train) %s", format_report(train_report))

    reports: Dict[str, Any] = {"train": train_report}
    eval_hf = None
    if raw_eval is not None and len(raw_eval):
        eval_conv_rows = _extract_conversation_rows(raw_eval, config)
        eval_tokenized, eval_report = tokenize_local_sft_conversations(
            eval_conv_rows,
            renderer,
            int(config.max_length),
            train_on=train_on,
            prompt_truncation=prompt_truncation,
        )
        logger.info("Local SFT (eval) %s", format_report(eval_report))
        reports["eval"] = eval_report
        if eval_tokenized:
            eval_hf = HFDataset.from_list(eval_tokenized)

    if job_id:
        record_conversation_reports(job_manager, job_id, reports)

    check_report(train_report, tolerance)
    if not train_tokenized:
        first_err = train_report["errors"][0] if train_report["errors"] else (
            f"all {train_report['rows']} rows exceeded max_length={train_report['max_length']}"
        )
        raise ValueError(
            f"No usable conversation rows after rendering/tokenization: {first_err}"
        )

    return HFDataset.from_list(train_tokenized), eval_hf, True
