"""
Dataset formatter implementations for different chat template formats
"""

import logging
from typing import Dict, Optional, Any
from .base import DatasetFormatter

logger = logging.getLogger(__name__)


def _safe_str(value: Any, default: str = '') -> str:
    """
    Safely convert a value to string, handling None and other edge cases.

    Args:
        value: The value to convert
        default: Default value if value is None or empty

    Returns:
        String representation or default
    """
    if value is None:
        return default
    return str(value)


class ChatMLFormatter(DatasetFormatter):
    """
    Format dataset using ChatML template.
    This is the original Merlina format.
    """

    def format(self, row: dict) -> dict:
        """
        Format row using ChatML template.

        Expected input columns: system (optional), prompt, chosen, rejected, reasoning (optional - ignored)
        Output columns: prompt, chosen, rejected
        """
        system = _safe_str(row.get('system'))
        prompt = _safe_str(row.get('prompt'))
        chosen = _safe_str(row.get('chosen'))
        rejected = _safe_str(row.get('rejected'))
        # Note: reasoning column is ignored in ChatML format

        # ChatML format
        system_prefix = f"<|im_start|>system\n{system}<|im_end|>\n" if system.strip() else ""

        return {
            "prompt": f"{system_prefix}<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n",
            "chosen": f"{chosen}<|im_end|>\n",
            "rejected": f"{rejected}<|im_end|>\n"
        }

    def get_format_info(self) -> dict:
        """Get information about the format type"""
        return {
            "format_type": "chatml",
            "description": "ChatML format with <|im_start|> and <|im_end|> tags",
            "example_prompt": "<|im_start|>system\\nYou are a helpful assistant<|im_end|>\\n<|im_start|>user\\nHello<|im_end|>\\n<|im_start|>assistant\\n"
        }


class Llama3Formatter(DatasetFormatter):
    """
    Format dataset using Llama 3 template.
    Uses <|begin_of_text|>, <|start_header_id|>, <|end_header_id|>, <|eot_id|>
    """

    def format(self, row: dict) -> dict:
        """
        Format row using Llama 3 template.

        Expected input columns: system (optional), prompt, chosen, rejected, reasoning (optional - ignored)
        Output columns: prompt, chosen, rejected
        """
        system = _safe_str(row.get('system'))
        prompt = _safe_str(row.get('prompt'))
        chosen = _safe_str(row.get('chosen'))
        rejected = _safe_str(row.get('rejected'))

        # Llama 3 format
        system_part = ""
        if system.strip():
            system_part = f"<|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>"

        formatted_prompt = (
            f"<|begin_of_text|>{system_part}"
            f"<|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|>"
            f"<|start_header_id|>assistant<|end_header_id|>\n\n"
        )

        return {
            "prompt": formatted_prompt,
            "chosen": f"{chosen}<|eot_id|>",
            "rejected": f"{rejected}<|eot_id|>"
        }

    def get_format_info(self) -> dict:
        """Get information about the format type"""
        return {
            "format_type": "llama3",
            "description": "Llama 3 format with special header tags",
            "example_prompt": "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\\n\\nHello<|eot_id|><|start_header_id|>assistant<|end_header_id|>\\n\\n"
        }


class MistralFormatter(DatasetFormatter):
    """
    Format dataset using Mistral Instruct template.
    Uses [INST] and [/INST] tags
    """

    def format(self, row: dict) -> dict:
        """
        Format row using Mistral template.

        Expected input columns: system (optional), prompt, chosen, rejected, reasoning (optional - ignored)
        Output columns: prompt, chosen, rejected
        """
        system = _safe_str(row.get('system'))
        prompt = _safe_str(row.get('prompt'))
        chosen = _safe_str(row.get('chosen'))
        rejected = _safe_str(row.get('rejected'))

        # Combine system and prompt if system exists
        full_prompt = f"{system}\n\n{prompt}" if system.strip() else prompt

        # Mistral format
        formatted_prompt = f"[INST] {full_prompt} [/INST] "

        return {
            "prompt": formatted_prompt,
            "chosen": chosen,
            "rejected": rejected
        }

    def get_format_info(self) -> dict:
        """Get information about the format type"""
        return {
            "format_type": "mistral",
            "description": "Mistral Instruct format with [INST] tags",
            "example_prompt": "[INST] Hello, how are you? [/INST] "
        }


class Qwen3Formatter(DatasetFormatter):
    """
    Format dataset using Qwen 3 template.
    Uses ChatML-style tags (<|im_start|>, <|im_end|>) with optional <think> tags for reasoning.

    Qwen3 models support a thinking mode where the model can show its reasoning process
    inside <think></think> tags before the actual response.
    """

    def __init__(self, enable_thinking: bool = True):
        """
        Initialize Qwen3 formatter.

        Args:
            enable_thinking: If True, adds empty <think> tags to prompt to enable thinking mode.
                           If False, adds <think></think> tags to disable thinking mode.
        """
        self.enable_thinking = enable_thinking

    def format(self, row: dict) -> dict:
        """
        Format row using Qwen3 template.

        Expected input columns: system (optional), prompt, chosen, rejected, reasoning (optional)
        Output columns: prompt, chosen, rejected

        If reasoning is provided, it will be wrapped in <think> tags in the responses.
        """
        system = _safe_str(row.get('system'))
        prompt = _safe_str(row.get('prompt'))
        chosen = _safe_str(row.get('chosen'))
        rejected = _safe_str(row.get('rejected'))
        reasoning = _safe_str(row.get('reasoning'))

        # Qwen3 format (based on ChatML)
        system_prefix = f"<|im_start|>system\n{system}<|im_end|>\n" if system.strip() else ""

        # Build the prompt with thinking mode control
        formatted_prompt = f"{system_prefix}<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"

        # Add thinking control based on enable_thinking flag
        if self.enable_thinking:
            # Leave thinking tags open for the model to fill in
            formatted_prompt += ""  # Model will generate thinking if it wants
        else:
            # Add empty thinking tags to disable thinking mode
            formatted_prompt += "<think>\n\n</think>\n\n"

        # Build chosen and rejected responses
        # If reasoning is provided, wrap it in <think> tags
        if reasoning.strip():
            reasoning_block = f"<think>\n{reasoning}\n</think>\n\n"
            formatted_chosen = f"{reasoning_block}{chosen}<|im_end|>\n"
            formatted_rejected = f"{reasoning_block}{rejected}<|im_end|>\n"
        else:
            formatted_chosen = f"{chosen}<|im_end|>\n"
            formatted_rejected = f"{rejected}<|im_end|>\n"

        return {
            "prompt": formatted_prompt,
            "chosen": formatted_chosen,
            "rejected": formatted_rejected
        }

    def get_format_info(self) -> dict:
        """Get information about the format type"""
        return {
            "format_type": "qwen3",
            "description": f"Qwen3 format with ChatML tags (thinking {'enabled' if self.enable_thinking else 'disabled'})",
            "example_prompt": "<|im_start|>system\\nYou are a helpful assistant<|im_end|>\\n<|im_start|>user\\nHello<|im_end|>\\n<|im_start|>assistant\\n",
            "enable_thinking": self.enable_thinking
        }


class CustomFormatter(DatasetFormatter):
    """
    Format dataset using custom user-defined templates.
    Supports variable substitution with {system}, {prompt}, {chosen}, {rejected}
    """

    def __init__(
        self,
        prompt_template: str,
        chosen_template: str = "{chosen}",
        rejected_template: str = "{rejected}"
    ):
        """
        Initialize custom formatter.

        Args:
            prompt_template: Template for prompt with variables like {system}, {prompt}
            chosen_template: Template for chosen response with {chosen}
            rejected_template: Template for rejected response with {rejected}
        """
        self.prompt_template = prompt_template
        self.chosen_template = chosen_template
        self.rejected_template = rejected_template

    def format(self, row: dict) -> dict:
        """
        Format row using custom templates.

        Expected input columns: system (optional), prompt, chosen, rejected
        Output columns: prompt, chosen, rejected
        """
        system = _safe_str(row.get('system'))
        prompt = _safe_str(row.get('prompt'))
        chosen = _safe_str(row.get('chosen'))
        rejected = _safe_str(row.get('rejected'))

        # Replace variables in templates
        formatted_prompt = self.prompt_template.format(
            system=system,
            prompt=prompt
        )
        formatted_chosen = self.chosen_template.format(chosen=chosen)
        formatted_rejected = self.rejected_template.format(rejected=rejected)

        return {
            "prompt": formatted_prompt,
            "chosen": formatted_chosen,
            "rejected": formatted_rejected
        }

    def get_format_info(self) -> dict:
        """Get information about the format type"""
        return {
            "format_type": "custom",
            "description": "Custom user-defined template format",
            "prompt_template": self.prompt_template,
            "chosen_template": self.chosen_template,
            "rejected_template": self.rejected_template
        }


class RawFormatter(DatasetFormatter):
    """
    Pass dataset columns through verbatim with no chat template applied.

    Use this when the dataset text is already fully formatted (special tokens
    baked in), or for plain-text/completion-style training where no chat
    structure is wanted. The `system` and `reasoning` columns are ignored —
    with no template there is nowhere to place them.
    """

    def format(self, row: dict) -> dict:
        """
        Return prompt/chosen/rejected exactly as they appear in the dataset.

        Expected input columns: prompt, chosen, rejected (system/reasoning ignored)
        Output columns: prompt, chosen, rejected
        """
        return {
            "prompt": _safe_str(row.get('prompt')),
            "chosen": _safe_str(row.get('chosen')),
            "rejected": _safe_str(row.get('rejected'))
        }

    def get_format_info(self) -> dict:
        """Get information about the format type"""
        return {
            "format_type": "raw",
            "description": "No formatting - raw column text passed through verbatim (no chat template)",
            "example_prompt": "Hello, how are you?"
        }


class ChatTemplateError(ValueError):
    """The model's chat template is missing or failed to render a row (strict mode)."""


class TokenizerFormatter(DatasetFormatter):
    """
    Format dataset using the tokenizer's chat template from tokenizer_config.json.
    This automatically uses the correct format for the model being trained.

    ``reasoning_effort`` (optional) is passed to the template as a kwarg, for
    templates that read it (e.g. Inkling's ``Thinking effort level`` header).
    ``None`` leaves the template's own default.

    ``strict=True`` turns every silent fallback into a :class:`ChatTemplateError`:
    a tokenizer without a chat template, a template that raises, or a template
    whose full conversation doesn't start with its own prompt rendering. Paths
    that can't eyeball the result (hosted training) use it, so a row is never
    trained as plain concatenated text without role or end-of-turn tokens.

    Supports per-row `enable_thinking` selection (auto_detect_thinking=True):
    rows that carry reasoning (reasoning column or embedded <think>...</think>)
    are rendered with enable_thinking=True; rows without reasoning are rendered
    with enable_thinking=False. This bakes the empty-<think></think> wrapper
    into the prompt prefix on non-reasoning rows so the model only trains on
    the bare answer instead of learning to emit </think> itself.
    """

    def __init__(self, tokenizer: Any, enable_thinking: bool = True,
                 auto_detect_thinking: bool = True, reasoning_effort: Any = None,
                 strict: bool = False):
        """
        Initialize tokenizer-based formatter.

        Args:
            tokenizer: HuggingFace tokenizer with chat_template support
            enable_thinking: Static fallback flag passed to apply_chat_template
                when auto_detect_thinking is False (or when the row has no
                reasoning and auto-detect is on, we pass False explicitly).
            auto_detect_thinking: Detect reasoning presence per row and override
                enable_thinking accordingly (recommended).
            reasoning_effort: Passed to the chat template as ``reasoning_effort``
                when not None (float or a level name, as the template expects).
            strict: Raise ChatTemplateError instead of falling back to plain
                concatenation when the template is missing or fails.
        """
        self.tokenizer = tokenizer
        self.enable_thinking = enable_thinking
        self.auto_detect_thinking = auto_detect_thinking
        self.reasoning_effort = reasoning_effort
        self.strict = strict
        self.template_kwargs: Dict[str, Any] = {}
        if reasoning_effort is not None:
            self.template_kwargs["reasoning_effort"] = reasoning_effort

        # Check if tokenizer has chat template
        # merlina_chat_encoder: a code-backed apply_chat_template (src/model_families.py)
        if not getattr(tokenizer, 'merlina_chat_encoder', None) and getattr(tokenizer, 'chat_template', None) is None:
            if strict:
                raise ChatTemplateError(
                    f"Tokenizer '{getattr(tokenizer, 'name_or_path', 'unknown')}' has no chat_template, "
                    "so format_type='tokenizer' can't render rows with role and end-of-turn tokens. "
                    "Use a tokenizer that ships a chat template, or choose format_type='raw' with "
                    "pre-rendered text."
                )
            logger.warning(
                "Tokenizer does not have a chat_template. "
                "Falling back to simple concatenation format."
            )
            self.has_chat_template = False
        else:
            self.has_chat_template = True
            logger.info(
                f"Using tokenizer chat template for formatting "
                f"(auto_detect_thinking={auto_detect_thinking}, "
                f"static enable_thinking={enable_thinking})"
            )

    def _row_has_reasoning(self, row: dict) -> bool:
        """Return True iff this row carries reasoning content the model should
        train to fill into a <think> wrapper. Signals (any of):
          - non-empty `reasoning` column
          - <think>...</think> embedded in any of prompt/chosen/rejected/system
        """
        reasoning = _safe_str(row.get('reasoning'))
        if reasoning.strip():
            return True
        for k in ('prompt', 'chosen', 'rejected', 'system'):
            v = _safe_str(row.get(k))
            if '<think>' in v and '</think>' in v:
                return True
        return False

    def _render(self, messages: list, add_generation_prompt: bool, enable_thinking: bool) -> str:
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            **self.template_kwargs,
        )

    def _response_suffix(self, messages: list, formatted_prompt: str, enable_thinking: bool) -> str:
        """The full conversation minus its prompt rendering: the response text the model trains on."""
        full = self._render(messages, False, enable_thinking)
        if self.strict and not full.startswith(formatted_prompt):
            raise ChatTemplateError(
                "the rendered conversation does not start with the rendered prompt, so the "
                "response can't be split off it cleanly"
            )
        return full[len(formatted_prompt):]

    def format(self, row: dict) -> dict:
        """
        Format row using tokenizer's chat template.

        Expected input columns: system (optional), prompt, chosen, rejected, reasoning (optional)
        Output columns: prompt, chosen, rejected
        """
        system = _safe_str(row.get('system'))
        prompt = _safe_str(row.get('prompt'))
        chosen = _safe_str(row.get('chosen'))
        rejected = _safe_str(row.get('rejected'))
        reasoning = _safe_str(row.get('reasoning'))

        # If reasoning is provided, prepend <think> tags to responses so the
        # tokenizer template sees the thinking content inline (used by Qwen3
        # and similar models that support reasoning traces).
        if reasoning.strip():
            thinking_block = f"<think>\n{reasoning}\n</think>\n\n"
            chosen = f"{thinking_block}{chosen}"
            rejected = f"{thinking_block}{rejected}"

        if not self.has_chat_template:
            # Fallback: simple concatenation (reasoning already prepended above)
            system_prefix = f"{system}\n\n" if system.strip() else ""
            return {
                "prompt": f"{system_prefix}{prompt}\n",
                "chosen": chosen,
                "rejected": rejected
            }

        # Per-row enable_thinking selection: when auto-detect is on, render
        # with thinking enabled iff the row carries reasoning content. This
        # keeps the empty-<think></think> wrapper INSIDE the prompt prefix
        # for non-reasoning rows, so the response extraction yields just the
        # bare answer and the model never trains to emit </think> itself.
        if self.auto_detect_thinking:
            row_enable_thinking = self._row_has_reasoning(row)
        else:
            row_enable_thinking = bool(self.enable_thinking)

        # Build message list for prompt (without assistant response)
        messages_prompt = []
        if system.strip():
            messages_prompt.append({"role": "system", "content": system})
        messages_prompt.append({"role": "user", "content": prompt})

        # Format prompt using chat template (without assistant message)
        # We use add_generation_prompt=True to add the assistant prefix
        try:
            formatted_prompt = self._render(messages_prompt, True, row_enable_thinking)
        except Exception as e:
            if self.strict:
                raise ChatTemplateError(f"Chat template failed to render the prompt: {e}") from e
            logger.warning(f"Failed to apply chat template: {e}. Using fallback.")
            system_prefix = f"{system}\n\n" if system.strip() else ""
            formatted_prompt = f"{system_prefix}{prompt}\n"

        # For chosen and rejected, we just need the response content
        # The tokenizer template will handle the closing tags
        # But we need to extract what comes after the generation prompt

        # Get the full conversation with chosen response to extract the suffix format
        messages_chosen = messages_prompt + [{"role": "assistant", "content": chosen}]
        try:
            # Extract just the response part (everything after the prompt)
            formatted_chosen = self._response_suffix(messages_chosen, formatted_prompt, row_enable_thinking)
        except Exception as e:
            if self.strict:
                raise ChatTemplateError(f"Chat template failed to render the chosen response: {e}") from e
            logger.warning(f"Failed to format chosen response: {e}")
            formatted_chosen = chosen

        # Same for rejected
        messages_rejected = messages_prompt + [{"role": "assistant", "content": rejected}]
        try:
            formatted_rejected = self._response_suffix(messages_rejected, formatted_prompt, row_enable_thinking)
        except Exception as e:
            if self.strict:
                raise ChatTemplateError(f"Chat template failed to render the rejected response: {e}") from e
            logger.warning(f"Failed to format rejected response: {e}")
            formatted_rejected = rejected

        return {
            "prompt": formatted_prompt,
            "chosen": formatted_chosen,
            "rejected": formatted_rejected
        }

    def get_format_info(self) -> dict:
        """Get information about the format type"""
        return {
            "format_type": "tokenizer",
            "description": "Uses the tokenizer's chat_template from tokenizer_config.json",
            "has_chat_template": self.has_chat_template,
            "tokenizer_name": getattr(self.tokenizer, 'name_or_path', 'unknown'),
            "reasoning_effort": self.reasoning_effort,
        }


# Jinja2 chat templates for each format type.
# These match the formatting logic in each formatter class and can be
# written into a tokenizer's chat_template field so that the saved model
# carries the correct template for inference.

CHAT_TEMPLATES: Dict[str, str] = {
    # Standard ChatML template — used by Qwen, Yi, and other ChatML models.
    # Sourced from: https://github.com/chujiezheng/chat_templates/blob/main/chat_templates/chatml.jinja
    "chatml": (
        "{% if not add_generation_prompt is defined %}{% set add_generation_prompt = false %}{% endif %}"
        "{% for message in messages %}"
        "{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}"
        "{% endfor %}"
        "{% if add_generation_prompt %}"
        "{{ '<|im_start|>assistant\n' }}"
        "{% endif %}"
    ),
    # Llama 3 Instruct template.
    # Sourced from: https://github.com/chujiezheng/chat_templates/blob/main/chat_templates/llama-3-instruct.jinja
    "llama3": (
        "{% if not add_generation_prompt is defined %}{% set add_generation_prompt = false %}{% endif %}"
        "{{ bos_token }}"
        "{% for message in messages %}"
        "{{'<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n' + message['content'] + '<|eot_id|>'}}"
        "{% endfor %}"
        "{% if add_generation_prompt %}"
        "{{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}"
        "{% endif %}"
    ),
    # Mistral Instruct template with system message support.
    # Sourced from: https://github.com/chujiezheng/chat_templates/blob/main/chat_templates/mistral-instruct.jinja
    "mistral": (
        "{% if messages[0]['role'] == 'system' %}"
        "{% set system_message = messages[0]['content'] + '\n\n' %}"
        "{% set messages = messages[1:] %}"
        "{% else %}"
        "{% set system_message = '' %}"
        "{% endif %}"
        "{{ bos_token + system_message }}"
        "{% for message in messages %}"
        "{% if message['role'] == 'user' %}"
        "{{ '[INST] ' + message['content'] + ' [/INST]' }}"
        "{% elif message['role'] == 'assistant' %}"
        "{{ ' ' + message['content'] + eos_token }}"
        "{% endif %}"
        "{% endfor %}"
    ),
    # Qwen3 template — ChatML-based, same structure as chatml.
    "qwen3": (
        "{% if not add_generation_prompt is defined %}{% set add_generation_prompt = false %}{% endif %}"
        "{% for message in messages %}"
        "{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}"
        "{% endfor %}"
        "{% if add_generation_prompt %}"
        "{{ '<|im_start|>assistant\n' }}"
        "{% endif %}"
    ),
}


def get_chat_template_for_format(format_type: str) -> Optional[str]:
    """
    Get the Jinja2 chat template string for a given format type.

    This is used to embed the chat template into the tokenizer config
    when saving/uploading a model that was trained with a specific format
    but whose base model didn't have a chat template.

    Args:
        format_type: One of 'chatml', 'llama3', 'mistral', 'qwen3'

    Returns:
        Jinja2 chat template string, or None if format has no standard template
    """
    return CHAT_TEMPLATES.get(format_type.lower())


def formatter_options(format_config: Any) -> Dict[str, Any]:
    """The rendering options of a DatasetFormat, as get_formatter() keyword arguments.

    Every training path (local runner, subprocess worker, Tinker) passes these,
    so rows render the same everywhere. A missing attribute falls back to
    get_formatter()'s own default.
    """
    return {
        "enable_thinking": getattr(format_config, "enable_thinking", None),
        "auto_detect_thinking": getattr(format_config, "auto_detect_thinking", True),
        "reasoning_effort": getattr(format_config, "reasoning_effort", None),
    }


def get_formatter(
    format_type: str,
    custom_templates: Optional[dict] = None,
    tokenizer: Optional[Any] = None,
    enable_thinking: Optional[bool] = None,
    auto_detect_thinking: bool = True,
    reasoning_effort: Any = None,
    strict: bool = False,
) -> DatasetFormatter:
    """
    Factory function to get the appropriate formatter.

    Args:
        format_type: One of 'chatml', 'llama3', 'mistral', 'qwen3', 'tokenizer', 'custom', 'raw'
                     ('raw' — alias 'none' — passes columns through with no chat template)
        custom_templates: Required if format_type is 'custom'
                         Dict with keys: prompt_template, chosen_template, rejected_template
        tokenizer: Required if format_type is 'tokenizer'
                  HuggingFace tokenizer with chat_template support
        enable_thinking: Optional for 'qwen3' format - controls thinking mode (default: True).
                        Also serves as the static fallback for 'tokenizer' format when
                        auto_detect_thinking is False.
        auto_detect_thinking: For 'tokenizer' format - render each row's prompt with
                             enable_thinking matched to whether the row carries reasoning
                             (reasoning column or embedded <think>...</think>). Prevents
                             training on the empty-<think></think> wrapper for
                             non-reasoning rows. Default True.
        reasoning_effort: For 'tokenizer' format - passed to the chat template as
                         ``reasoning_effort`` (templates that don't use it ignore it).
                         None keeps the template's default.
        strict: For 'tokenizer' format - raise ChatTemplateError instead of silently
               falling back to plain concatenation when the chat template is
               missing or fails to render a row.

    Returns:
        DatasetFormatter instance

    Raises:
        ValueError: If format_type is invalid or required parameters are missing
    """
    format_type = format_type.lower()

    if format_type == 'chatml':
        return ChatMLFormatter()

    elif format_type in ('raw', 'none'):
        return RawFormatter()

    elif format_type == 'llama3':
        return Llama3Formatter()

    elif format_type == 'mistral':
        return MistralFormatter()

    elif format_type == 'qwen3':
        # Default thinking to True if not specified
        thinking_enabled = enable_thinking if enable_thinking is not None else True
        return Qwen3Formatter(enable_thinking=thinking_enabled)

    elif format_type == 'tokenizer':
        if tokenizer is None:
            raise ValueError("tokenizer required for 'tokenizer' format type")

        static_thinking = enable_thinking if enable_thinking is not None else True
        return TokenizerFormatter(
            tokenizer=tokenizer,
            enable_thinking=static_thinking,
            auto_detect_thinking=auto_detect_thinking,
            reasoning_effort=reasoning_effort,
            strict=strict,
        )

    elif format_type == 'custom':
        if not custom_templates:
            raise ValueError("custom_templates required for 'custom' format type")

        return CustomFormatter(
            prompt_template=custom_templates.get('prompt_template', '{prompt}'),
            chosen_template=custom_templates.get('chosen_template', '{chosen}'),
            rejected_template=custom_templates.get('rejected_template', '{rejected}')
        )

    else:
        raise ValueError(
            f"Invalid format_type: {format_type}. "
            f"Must be one of: chatml, llama3, mistral, qwen3, tokenizer, custom, raw"
        )
