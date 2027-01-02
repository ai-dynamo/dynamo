#  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#  SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import json
import logging
import re
import threading
import weakref
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, TypeAlias

from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
from sglang.srt.entrypoints.openai.protocol import Function as SglangFunction
from sglang.srt.entrypoints.openai.protocol import Tool as SglangTool
from sglang.srt.entrypoints.openai.protocol import ToolChoice as SglangToolChoice
from sglang.srt.entrypoints.openai.protocol import (
    ToolChoiceFuncName as SglangToolChoiceFuncName,
)
from sglang.srt.function_call.core_types import ToolCallItem
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.json_array_parser import JsonArrayParser
from sglang.srt.parser.reasoning_parser import GptOssDetector, ReasoningParser
from xgrammar import StructuralTag, StructuralTagItem

from dynamo.common.utils.engine_response import trailing_stop_prefix_len
from dynamo.common.utils.guided_json import (
    admits_only_empty_object,
    build_required_tool_schema,
)
from dynamo.common.utils.input_params import resolve_thinking_token_budget
from dynamo.llm.exceptions import InvalidArgument
from dynamo.sglang._compat import template_always_reasons

from .responses_history import responses_history_recipients, responses_tools_request
from .sglang_deepseek import DeepSeekRecipeOutputParser
from .sglang_glm import GlmOutputParser
from .sglang_prompt_renderer import (
    KimiK3PromptRenderer,
    PromptRenderer,
    build_prompt_renderer,
    resolve_prompt_renderer,
)
from .sglang_tool_call_markers import (
    _callable_accepts_kwarg,
    _normalize_sglang_parser_name,
    _normalize_sglang_tool_call_parser_name,
    _parser_tokenizer_kwargs,
    tool_call_marker_strings,
    tool_call_marker_token_ids,
)
from .structural_tag_policy import (
    ToolChoiceKind,
    guidance_tool_schema,
    should_attempt_structural_tag,
)
from .thinking import (
    apply_default_thinking_mode_to_template_kwargs,
    glm_prompt_reasoning_open,
)
from .utils import PreprocessError, legacy_guided_decoding, random_call_id

logger = logging.getLogger(__name__)

# Union of parser types used for tool call detection.
# - FunctionCallParser: model-specific format detection (tool_choice="auto")
# - JsonArrayParser: direct JSON array parsing under constrained decoding
#   (tool_choice="required" or named function)
ToolCallParserType: TypeAlias = FunctionCallParser | JsonArrayParser


@dataclass
class SglangPreprocessResult:
    """Result of SGLang preprocessing."""

    prompt_token_ids: list[int]
    tool_call_parser: ToolCallParserType | None
    reasoning_parser: ReasoningParser | None
    guided_decoding: dict[str, Any] | None
    request: dict[str, Any]
    force_reasoning: bool = False
    named_zero_arg_tool: str | None = None
    rendered_image_urls: list[str] | None = None
    positional_tool_history: list[dict[str, Any]] | None = None


# --- force_reasoning detection (mirrors sglang's template_manager) -------
#
# sglang's template_manager sets ``_force_reasoning`` once at startup by
# scanning the chat template for ``<|im_start|>assistant\n<think>\n``
# (the qwen3 pattern). We broaden that to also catch GLM-4.5/5 templates
# which open a thinking block right before the generation prompt.
#
# A static, per-server boolean is plenty: per-request decoding of prompt
# tails adds latency on the hot path with nothing to show for it. The
# per-request reasoning knobs live downstream, matching sglang's API.
_FORCE_REASONING_PATTERNS = (
    # qwen3-family: <|im_start|>assistant\n<think>\n
    re.compile(r"<\|im_start\|>assistant\\n<think>\\n"),
    # GLM-4.5/5 and similar: <|assistant|> followed by an opening <think>
    # within the generation-prompt block. The template often has Jinja
    # expressions (including a '</think>' literal) between the two, so we
    # match the opening tag literally -- '<think>' never matches
    # '</think>' because the '/' breaks the literal prefix.
    re.compile(r"<\|assistant\|>[\s\S]{0,400}?<think>"),
    # generic fallback for non-delimiter-style templates
    re.compile(r"\bassistant\b[\s\S]{0,200}?<think>"),
)


def detect_force_reasoning_from_template(chat_template: str | None) -> bool:
    """Return True if the chat template auto-opens a reasoning block.

    Intended to be called once at processor startup with
    ``tokenizer.chat_template`` and cached on the processor.
    """
    if not chat_template or not isinstance(chat_template, str):
        return False
    for pat in _FORCE_REASONING_PATTERNS:
        if pat.search(chat_template):
            return True
    return False


# Reasoning parsers that default to "thinking on" unless the client
# explicitly opts out via chat_template_kwargs. Mirrors sglang's
# serving_chat._get_reasoning_from_request table.
_THINKING_BY_DEFAULT = {
    "qwen3",
    "glm45",
    "nemotron_3",
    "interns1",
    "kimi_k2",
    "kimi_k3",
}
_THINKING_OPT_IN = {"deepseek-v3", "deepseek-v4", "deepseek-v41", "gemma4"}


def resolve_request_force_reasoning(
    request: dict[str, Any],
    reasoning_parser_name: str | None,
    template_default: bool,
    *,
    template: str | None = None,
) -> bool:
    """Resolve the effective force_reasoning flag for a single request.

    Mirrors sglang.srt.entrypoints.openai.serving_chat._get_reasoning_from_request
    combined with template_manager.force_reasoning:

      * opt-out families (``glm45``/``qwen3``/``kimi_k2``/``kimi_k3``/...): on by
        default, ``chat_template_kwargs.enable_thinking=False`` (or
        ``thinking=False`` for Kimi) disables it.
      * MiniMax-M3 defaults to adaptive, but SGLang still enables the
        reasoning parser unless ``chat_template_kwargs.thinking_mode`` is
        explicitly ``"disabled"``.
      * Mistral is enabled only when ``reasoning_effort`` is present and not
        ``"none"``.
      * opt-in families (``deepseek-v3``/``gemma4``): off by default,
        enabled by ``chat_template_kwargs.{thinking,enable_thinking}=True``.
      * anything else: follow the statically-detected template default.
    """
    reasoning_parser_name = _normalize_sglang_parser_name(reasoning_parser_name)
    if not reasoning_parser_name:
        return False

    # SGLang forces Harmony reasoning regardless of the template's <think> tags.
    if reasoning_parser_name == "gpt-oss":
        return True

    kwargs = (
        request.get("chat_template_kwargs") or request.get("chat_template_args") or {}
    )

    if reasoning_parser_name == "hunyuan":
        # Native Hunyuan serving opens thinking unless explicitly disabled.
        effort = request.get("reasoning_effort", kwargs.get("reasoning_effort"))
        return effort not in ("none", "no_think")

    if reasoning_parser_name == "minimax-m3":
        return kwargs.get("thinking_mode") != "disabled"

    if reasoning_parser_name == "mistral":
        reasoning_effort = request.get("reasoning_effort")
        if reasoning_effort is None:
            reasoning_effort = kwargs.get("reasoning_effort")
        return reasoning_effort is not None and reasoning_effort != "none"

    if (
        reasoning_parser_name == "glm45"
        and isinstance(template, str)
        and template_always_reasons(template)
    ):
        return True

    if reasoning_parser_name in _THINKING_BY_DEFAULT:
        flag_key = (
            "thinking"
            if reasoning_parser_name in {"kimi_k2", "kimi_k3"}
            else "enable_thinking"
        )
        return kwargs.get(flag_key) is not False

    if reasoning_parser_name in _THINKING_OPT_IN:
        flag_key = (
            "thinking"
            if reasoning_parser_name in {"deepseek-v3", "deepseek-v4", "deepseek-v41"}
            else "enable_thinking"
        )
        return kwargs.get(flag_key) is True

    return template_default


def _client_wants_separate_reasoning(request: dict[str, Any]) -> bool:
    """Honor the client's ``separate_reasoning`` flag (default True).

    Matches sglang's ChatCompletionRequest.separate_reasoning: a client
    sending ``separate_reasoning=False`` asks for thinking text to land in
    ``delta.content`` instead of ``delta.reasoning_content``. We implement
    that without disabling the boundary needed for forced tool calls.
    """
    value = request.get("separate_reasoning", True)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() not in ("0", "false", "no", "off")
    return bool(value)


def _effective_reasoning_parser_name(
    request: dict[str, Any], parser_name: str | None, force_reasoning: bool
) -> str | None:
    """Keep a tool response's reasoning boundary even when reasoning is content."""
    tool_choice = request.get("tool_choice", "auto")
    needs_tool_boundary = (
        force_reasoning
        and bool(request.get("tools"))
        and (tool_choice == "required" or _is_named_tool_choice(tool_choice))
    )
    return (
        parser_name
        if _client_wants_separate_reasoning(request) or needs_tool_boundary
        else None
    )


def convert_tools(
    tools: list[dict[str, Any]] | None,
    *,
    structural_tag_schema: str | None = None,
) -> list[SglangTool] | None:
    """Convert OpenAI tool dicts to SGLang Tool objects.

    ``structural_tag_schema`` is set only for the guidance copy. Prompt and
    parser copies retain SGLang's existing omitted-strict representation.
    """
    if not tools:
        return None
    sglang_tools = []
    for tool in tools:
        func = tool.get("function", {})
        # Retain the chat extension when rebuilding tools for template rendering.
        # An explicit function-level false takes precedence over the wrapper alias.
        defer_loading = func.get("defer_loading")
        if defer_loading is None:
            defer_loading = tool.get("defer_loading")
        strict = func.get("strict", False)
        parameters = func.get("parameters")
        if structural_tag_schema is not None:
            parameters, strict = guidance_tool_schema(
                func.get("strict"),
                structural_tag_schema,
                parameters,
                tool_name=func.get("name"),
            )
        sglang_tools.append(
            SglangTool(
                type=tool.get("type", "function"),
                defer_loading=tool.get("defer_loading"),
                function=SglangFunction(
                    name=func.get("name", ""),
                    description=func.get("description"),
                    parameters=parameters,
                    strict=strict,
                    defer_loading=defer_loading,
                ),
            )
        )
    return sglang_tools


def _materialize_messages(messages: list[Any]) -> list[dict[str, Any]]:
    """Convert message objects to plain dicts for apply_chat_template.

    Returns deep-copied dicts so subsequent in-place normalization (e.g.
    _normalize_assistant_tool_call_arguments) does not leak back into
    the caller-owned request object.
    """
    normalized: list[dict[str, Any]] = []
    for msg in messages:
        if hasattr(msg, "model_dump"):
            # model_dump() already returns a fresh dict tree.
            normalized.append(msg.model_dump(exclude_none=False))
        elif isinstance(msg, dict):
            normalized.append(copy.deepcopy(msg))
        else:
            normalized.append(copy.deepcopy(dict(msg)))
    _normalize_assistant_tool_call_arguments(normalized)
    return normalized


def _normalize_assistant_tool_call_arguments(messages: list[dict[str, Any]]) -> None:
    """Parse assistant tool_call ``arguments`` from JSON string to dict in place.

    Some chat templates call ``arguments | items`` on assistant tool_calls,
    which requires ``arguments`` to be a mapping rather than the JSON string
    carried by the OpenAI wire format.  Mirror SGLang native's behaviour
    (``serving_chat.py``) so multi-turn conversations containing prior tool
    calls render correctly.

    Malformed JSON is left untouched so the chat-template error remains
    visible to the caller instead of being silently corrupted.
    """
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        tool_calls = msg.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function")
            if not isinstance(fn, dict):
                continue
            args = fn.get("arguments")
            if not isinstance(args, str) or not args:
                continue
            try:
                fn["arguments"] = json.loads(args)
            except (json.JSONDecodeError, ValueError, TypeError):
                continue


def create_parsers(
    request: dict[str, Any],
    *,
    tool_call_parser_name: str | None,
    reasoning_parser_name: str | None,
    sglang_tools: list[SglangTool] | None = None,
    force_reasoning: bool = False,
    guided_decoding: dict[str, Any] | None = None,
    tokenizer: Any | None = None,
) -> tuple[ToolCallParserType | None, ReasoningParser | None]:
    """Create tool call and reasoning parsers for a request.

    Shared by both the single-process preprocessing path and the pool path
    (which must recreate non-picklable parsers in the main process).

    Output recognition uses the declared catalog when ``allowed_tools``
    restricts generation. This lets the HTTP allowlist reject a parsed call
    to a declared tool outside the subset.

    Required and named choices use the model-specific :class:`FunctionCallParser`
    when the effective guidance is a structural tag. Their JSON fallback keeps
    :class:`JsonArrayParser`. Automatic choices use :class:`FunctionCallParser`.
    """
    if catalog := request.get("chat_template_tools"):
        sglang_tools = convert_tools(catalog)
    elif sglang_tools is None:
        sglang_tools = convert_tools(request.get("tools"))
    tool_choice = request.get("tool_choice", "auto")

    tool_call_parser: ToolCallParserType | None = None
    if sglang_tools and tool_choice != "none":
        if (tool_choice == "required" or _is_named_tool_choice(tool_choice)) and not (
            guided_decoding is not None
            and (
                "structural_tag" in guided_decoding
                or guided_decoding.get("ebnf_full_assistant") is True
            )
        ):
            tool_call_parser = JsonArrayParser()
        elif tool_call_parser_name:
            tool_call_parser_name = _normalize_sglang_tool_call_parser_name(
                tool_call_parser_name
            )
            tool_call_parser = FunctionCallParser(
                tools=sglang_tools,
                tool_call_parser=tool_call_parser_name,
                **_parser_tokenizer_kwargs(FunctionCallParser, tokenizer),
            )

    reasoning_parser = None
    guided_decoding_active = tool_choice == "required" or _is_named_tool_choice(
        tool_choice
    )
    if reasoning_parser_name and (not guided_decoding_active or force_reasoning):
        reasoning_parser_name = _normalize_sglang_parser_name(reasoning_parser_name)
        reasoning_kwargs: dict[str, Any] = {}
        if reasoning_parser_name == "glm45":
            template_kwargs = dict(
                request.get("chat_template_kwargs")
                or request.get("chat_template_args")
                or {}
            )
            # The XPU SGLang 0.5.11 detector lacks this parser option.
            if template_kwargs.get("force_nonempty_content") is True and not (
                _callable_accepts_kwarg(
                    ReasoningParser.DetectorMap["glm45"], "force_nonempty_content"
                )
            ):
                template_kwargs.pop("force_nonempty_content")
            reasoning_kwargs["request"] = ChatCompletionRequest(
                model="",
                messages=[],
                chat_template_kwargs=template_kwargs,
            )
        if _callable_accepts_kwarg(ReasoningParser, "tool_call_parser_active"):
            # Only the Muse tool detector unwraps the channel framing Muse keeps.
            reasoning_kwargs["tool_call_parser_active"] = (
                isinstance(tool_call_parser, FunctionCallParser)
                and tool_call_parser_name == "muse"
            )
        reasoning_parser = ReasoningParser(
            model_type=reasoning_parser_name,
            stream_reasoning=True,
            force_reasoning=force_reasoning,
            **reasoning_kwargs,
            **_parser_tokenizer_kwargs(ReasoningParser, tokenizer),
        )

    return tool_call_parser, reasoning_parser


def _is_named_tool_choice(tool_choice: Any) -> bool:
    return (
        isinstance(tool_choice, dict)
        and tool_choice.get("type") == "function"
        and isinstance(tool_choice.get("function"), dict)
        and bool(tool_choice["function"].get("name"))
    )


def _first_named_tool(tools: list[SglangTool], name: str) -> SglangTool | None:
    """Match SGLang's first declaration when function names repeat."""
    return next((tool for tool in tools if tool.function.name == name), None)


def named_closed_zero_arg_tool(
    request: dict[str, Any], *, sglang_tools: list[SglangTool] | None = None
) -> str | None:
    """Return the named tool when its only valid argument value is ``{}``."""
    tool_choice = request.get("tool_choice", "auto")
    if not _is_named_tool_choice(tool_choice):
        return None
    if sglang_tools is None:
        sglang_tools = convert_tools(request.get("tools"))
    selected = _first_named_tool(sglang_tools or [], tool_choice["function"]["name"])
    if selected is not None and admits_only_empty_object(selected.function.parameters):
        return selected.function.name
    return None


def _guided_output_requires_reasoning(
    request: dict[str, Any],
    force_reasoning: bool,
    reasoning_parser_name: str | None = None,
    guided_decoding: dict[str, Any] | None = None,
) -> bool:
    """Return whether SGLang should reason before guided output."""
    if (
        not force_reasoning
        or (guided_decoding or {}).get("ebnf_full_assistant") is True
    ):
        return False

    tool_choice = request.get("tool_choice", "auto")
    if tool_choice == "required" or _is_named_tool_choice(tool_choice):
        return True

    # Explicit legacy constraints take precedence over response_format.
    if legacy_guided_decoding(request):
        return False

    response_format = request.get("response_format")
    if isinstance(response_format, dict) and response_format.get("type") != "text":
        return reasoning_parser_name != "gpt-oss"

    # An auto tool-call grammar forbids the end-of-thinking marker, so it must
    # also wait for thinking to finish.
    return guided_decoding is not None and "structural_tag" in guided_decoding


def _kimi_k3_named_tool_choice_message(
    request: dict[str, Any],
) -> dict[str, Any] | None:
    """Build the K3 forced-call instruction for a named ``tool_choice``."""
    tool_choice: Any = request.get("tool_choice")
    if not _is_named_tool_choice(tool_choice):
        return None

    return {
        "role": "system",
        "content": (
            "The system is invoked with `tool_choice=specified`.\n"
            f"You MUST call the tool `{tool_choice['function']['name']}` "
            "in the next message."
        ),
    }


def _filter_template_tools(
    request: dict[str, Any],
    *,
    sglang_tools: list[SglangTool] | None,
    exclude_tools_when_tool_choice_none: bool,
    filter_named_choice: bool = True,
) -> list[dict[str, Any]] | None:
    if not sglang_tools:
        return None

    tool_choice = request.get("tool_choice", "auto")
    if exclude_tools_when_tool_choice_none and tool_choice == "none":
        return None

    if filter_named_choice and _is_named_tool_choice(tool_choice):
        chosen_name = tool_choice["function"]["name"]
        selected = [
            tool.model_dump()
            for tool in sglang_tools
            if tool.function.name == chosen_name
        ]
        # The forced function renders eagerly, matching the Rust preprocessor.
        for tool in selected:
            tool.pop("defer_loading", None)
            tool["function"].pop("defer_loading", None)
        return selected

    return [tool.model_dump() for tool in sglang_tools]


def _with_thinking_template_kwargs(
    request: dict[str, Any],
    default_thinking_mode: str | None = None,
) -> dict[str, Any]:
    request = copy.copy(request)
    chat_template_kwargs = dict(
        request.get("chat_template_kwargs") or request.get("chat_template_args") or {}
    )

    # Rust normalization already resolved every thinking control into these
    # kwargs, so nothing here decides one; the deployment default below only
    # applies when the request set none.
    reasoning_effort = request.get("reasoning_effort")
    if reasoning_effort is not None:
        chat_template_kwargs["reasoning_effort"] = reasoning_effort

    chat_template_kwargs = apply_default_thinking_mode_to_template_kwargs(
        chat_template_kwargs,
        default_thinking_mode,
        request_has_root_thinking=request.get("thinking") is not None,
    )

    if chat_template_kwargs:
        request["chat_template_kwargs"] = chat_template_kwargs
    return request


def _call_structure_constraint(
    func: Any,
    *args: Any,
    parallel_tool_calls: Any,
    thinking_mode: bool,
) -> Any:
    """Call SGLang parser APIs across supported signature versions."""
    kwargs: dict[str, Any] = {}
    if _callable_accepts_kwarg(func, "parallel_tool_calls"):
        kwargs["parallel_tool_calls"] = parallel_tool_calls
    if _callable_accepts_kwarg(func, "thinking_mode"):
        kwargs["thinking_mode"] = thinking_mode
    return func(*args, **kwargs)


def _enforce_function_strict_level(parser: FunctionCallParser) -> None:
    """Keep SGLang's native tool envelope active for policy-selected requests."""
    current_level = getattr(parser, "tool_strict_level", None)
    function_level = getattr(type(current_level), "FUNCTION", None)
    if function_level is not None and current_level < function_level:
        parser.tool_strict_level = function_level


def build_tool_call_guided_decoding(
    request: dict[str, Any],
    *,
    tool_call_parser_name: str | None,
    tokenizer: Any | None = None,
    sglang_tools: list[SglangTool] | None,
    structural_tag_mode: str = "off",
    structural_tag_scope: str = "auto",
    structural_tag_schema: str = "auto",
    full_assistant_ebnf_supported: bool = False,
    reasoning_open: bool = False,
) -> dict[str, Any] | None:
    """Build native-SGLang-like tool call constraints for guided decoding."""
    if not sglang_tools:
        return None

    tool_choice: Any = request.get("tool_choice")
    if tool_choice is None:
        # An explicit null means the OpenAI default, same as an omitted field.
        tool_choice = "auto"
    if tool_choice == "none":
        return None

    parallel_tool_calls = request.get("parallel_tool_calls")
    if parallel_tool_calls is None:
        # OpenAI defaults parallel tool calls to enabled. SGLang requires this
        # argument to be a concrete bool rather than None.
        parallel_tool_calls = True
    constraint: Any = None

    is_named_choice = _is_named_tool_choice(tool_choice)
    is_forced_choice = tool_choice == "required" or is_named_choice
    sglang_tool_choice: Any = tool_choice
    if is_named_choice:
        sglang_tool_choice = SglangToolChoice(
            type="function",
            function=SglangToolChoiceFuncName(
                name=tool_choice["function"]["name"],
            ),
        )
    tool_choice_kind: ToolChoiceKind = (
        "required"
        if tool_choice == "required"
        else (
            "named" if is_named_choice else "auto" if tool_choice == "auto" else "other"
        )
    )
    raw_tools = request.get("tools") or []
    attempt_structural_tag = should_attempt_structural_tag(
        mode=structural_tag_mode,
        scope=structural_tag_scope,
        tool_choice_kind=tool_choice_kind,
        has_tools=bool(raw_tools),
        any_explicit_strict=any(
            tool.get("function", {}).get("strict") is True for tool in raw_tools
        ),
        parallel_tool_calls_explicitly_false=(
            "parallel_tool_calls" in request and parallel_tool_calls is False
        ),
    )

    allow_full_assistant_ebnf = (
        full_assistant_ebnf_supported
        and _normalize_sglang_parser_name(tool_call_parser_name) == "glm47"
        and resolve_thinking_token_budget(request) is None
    )
    if allow_full_assistant_ebnf:
        native_tools = (
            convert_tools(raw_tools, structural_tag_schema=structural_tag_schema)
            if attempt_structural_tag
            else sglang_tools
        )
        parser = FunctionCallParser(
            tools=native_tools,
            tool_call_parser="glm47",
            **_parser_tokenizer_kwargs(FunctionCallParser, tokenizer),
        )
        native_constraint = _call_structure_constraint(
            parser.get_structure_constraint,
            sglang_tool_choice,
            parallel_tool_calls=parallel_tool_calls,
            thinking_mode=reasoning_open,
        )
        if (
            isinstance(native_constraint, tuple)
            and len(native_constraint) == 2
            and native_constraint[0] == "full_assistant_ebnf"
            and isinstance(native_constraint[1], str)
            and native_constraint[1].strip()
        ):
            return _serialize_tool_constraint(
                native_constraint, allow_full_assistant_ebnf=True
            )

    if attempt_structural_tag and tool_call_parser_name:
        guidance_tools = convert_tools(
            raw_tools,
            structural_tag_schema=structural_tag_schema,
        )
        if is_named_choice:
            # SGLang's legacy tag builder ignores the name in tool_choice.
            guidance_tools = [
                tool
                for tool in guidance_tools or []
                if tool.function.name == sglang_tool_choice.function.name
            ]
        tool_call_parser_name = _normalize_sglang_tool_call_parser_name(
            tool_call_parser_name
        )
        try:
            parser = FunctionCallParser(
                tools=guidance_tools,
                tool_call_parser=tool_call_parser_name,
                **_parser_tokenizer_kwargs(FunctionCallParser, tokenizer),
            )
            # SGLang's AUTO level returns no structural tag when every tool is
            # strict:false. Dynamo's policy still requires the function envelope;
            # per-tool strict flags continue to control argument enforcement.
            _enforce_function_strict_level(parser)
            constraint = _call_structure_constraint(
                parser.get_structure_constraint,
                sglang_tool_choice,
                parallel_tool_calls=parallel_tool_calls,
                # The backend's reasoning gate consumes the reasoning prefix;
                # this grammar starts with the tool payload after that boundary.
                thinking_mode=False,
            )
        except (
            AttributeError,
            KeyError,
            NotImplementedError,
            RuntimeError,
            TypeError,
            ValueError,
        ):
            # This is a third-party capability probe. Unsupported parser/schema
            # combinations retain the existing forced-choice JSON fallback or,
            # for auto, unconstrained generation.
            constraint = None

    guided_decoding = _serialize_tool_constraint(
        constraint,
        stop_after_first=parallel_tool_calls is False,
    )
    if guided_decoding is not None:
        return guided_decoding

    if is_forced_choice:
        # SGLang nests parameter documents without rebasing their local $refs.
        forced_tools = sglang_tools
        if is_named_choice:
            name = sglang_tool_choice.function.name
            selected = _first_named_tool(sglang_tools, name)
            if selected is None:
                raise InvalidArgument(f"tool_choice names unknown function {name!r}")
            if admits_only_empty_object(selected.function.parameters):
                return {"regex": r"\{\}"}
            forced_tools = [selected]

        try:
            schema = build_required_tool_schema(
                (
                    (tool.function.name, tool.function.parameters)
                    for tool in forced_tools
                ),
                parallel_tool_calls=parallel_tool_calls,
            )
        except ValueError as exc:
            raise InvalidArgument(str(exc)) from exc
        return {"json": schema}
    return _serialize_tool_constraint(constraint)


def _serialize_tool_constraint(
    constraint: Any,
    *,
    stop_after_first: bool = False,
    allow_full_assistant_ebnf: bool = False,
) -> dict[str, Any] | None:
    """Serialize tool guidance for RPC, preserving schemas and single-call limits."""
    if not (isinstance(constraint, tuple) and len(constraint) == 2):
        return None
    if constraint[0] == "json_schema":
        return {"json": constraint[1]}
    if constraint[0] == "full_assistant_ebnf":
        if not allow_full_assistant_ebnf:
            return None
        return {
            "grammar": constraint[1],
            "ebnf_full_assistant": True,
        }
    if constraint[0] != "structural_tag":
        return None

    tag_value = constraint[1]
    # SGLang returns a Pydantic model (LegacyStructuralTagResponseFormat)
    # here. Convert to a plain dict before it hits the RPC layer because
    # msgpack/serde_json cannot serialize BaseModel instances. Dump by alias:
    # the backend reads only "schema"; "schema_" leaves arguments unconstrained.
    if hasattr(tag_value, "model_dump"):
        tag_value = tag_value.model_dump(by_alias=True)
    if stop_after_first and isinstance(tag_value, dict) and "structures" in tag_value:
        tag_value = _legacy_structural_tag_with_one_call(tag_value)
    return {"structural_tag": tag_value}


def _legacy_structural_tag_with_one_call(tag: dict[str, Any]) -> dict[str, Any]:
    """Use XGrammar to convert a legacy tag and stop after its first call."""
    converted = StructuralTag.from_legacy_structural_tag(
        [
            StructuralTagItem(
                begin=structure["begin"],
                schema=structure.get("schema") or {},
                end=structure["end"],
            )
            for structure in tag["structures"]
        ],
        tag["triggers"],
    )
    converted.format.at_least_one = tag.get("at_least_one", False)
    converted.format.stop_after_first = True
    return converted.model_dump()


def build_response_format_guided_decoding(
    request: dict[str, Any],
) -> dict[str, Any] | None:
    """Build Dynamo guided decoding from OpenAI chat response_format."""
    response_format = request.get("response_format")
    if not isinstance(response_format, dict):
        return None

    response_format_type = response_format.get("type")
    if response_format_type == "json_object":
        return {"json": {"type": "object"}}
    if response_format_type == "structural_tag":
        return {"structural_tag": response_format}
    if response_format_type != "json_schema":
        return None

    json_schema = response_format.get("json_schema")
    if isinstance(json_schema, dict):
        schema = json_schema.get("schema")
    else:
        schema = response_format.get("schema")
    if schema is None:
        raise PreprocessError(
            "schema is required for json_schema response format request."
        )
    if not isinstance(schema, dict):
        raise PreprocessError(
            "schema must be a JSON object for json_schema response format request."
        )
    if not isinstance(json_schema, dict):
        # This only the effective schema mutation from SGLang's
        # ChatCompletionRequest.set_json_schema(), not the full response_format
        # normalization into {"json_schema": {"name", "schema", "strict"}}.
        schema = copy.deepcopy(schema)
        properties = schema.get("properties")
        if isinstance(properties, dict):
            properties.pop("strict", None)
    return {"json": schema}


def resolve_responses_template(tokenizer: Any, request: dict[str, Any]) -> str | None:
    """Return the template that selects the Responses native-tools view, or None.

    SGLang loads checkpoints that ship tekken.json without tokenizer.json as a
    mistral-common tokenizer, which renders natively and raises from
    get_chat_template; those requests keep the function-tool view.
    """
    try:
        return tokenizer.get_chat_template(
            chat_template=request.get("chat_template"), tools=request.get("tools")
        )
    except NotImplementedError:
        return None


def preprocess_chat_request(
    request: dict[str, Any],
    *,
    tokenizer,
    tool_call_parser_name: str | None,
    reasoning_parser_name: str | None,
    exclude_tools_when_tool_choice_none: bool = True,
    template_force_reasoning: bool = False,
    default_thinking_mode: str | None = None,
    structural_tag_mode: str = "off",
    structural_tag_scope: str = "auto",
    structural_tag_schema: str = "auto",
    prompt_renderer: PromptRenderer | None = None,
    full_assistant_ebnf_supported: bool = False,
) -> SglangPreprocessResult:
    """Preprocess a chat request using SGLang tokenizer and parser APIs.

    ``template_force_reasoning`` is the static per-server flag derived from
    the chat template (see :func:`detect_force_reasoning_from_template`);
    the effective per-request value combines it with the configured parser and
    request-level thinking controls.

    Synchronous -- suitable for both main-process and worker-process execution.
    """
    resolved_responses_template = None
    if request.get("responses_native_tools") and not (
        exclude_tools_when_tool_choice_none and request.get("tool_choice") == "none"
    ):
        resolved_responses_template = resolve_responses_template(tokenizer, request)
        request = responses_tools_request(request, resolved_responses_template)
    request = _with_thinking_template_kwargs(request, default_thinking_mode)
    legacy_guidance = legacy_guided_decoding(request)
    if prompt_renderer is None:
        prompt_renderer = build_prompt_renderer(
            tokenizer,
            tool_call_parser_name=tool_call_parser_name,
            reasoning_parser_name=reasoning_parser_name,
        )
    prompt_renderer = resolve_prompt_renderer(prompt_renderer, request)
    kimi_k3_bridge = isinstance(prompt_renderer, KimiK3PromptRenderer)
    positional_tool_history = (
        request.get("positional_tool_history") if kimi_k3_bridge else None
    )
    history = (
        positional_tool_history
        if positional_tool_history is not None
        else request.get("messages", [])
    )
    messages = _materialize_messages(history)
    # Phases use assistant ordinals because materialization may split media.
    recipients = responses_history_recipients(request.get("responses_history_phases"))
    for index, message in enumerate(
        m for m in messages if m.get("role") == "assistant"
    ):
        if recipient := recipients.get(str(index)):
            message["recipient"] = recipient

    if kimi_k3_bridge and _is_named_tool_choice(request.get("tool_choice")):
        # K3's encoder cannot express a named choice. Its Rust formatter disables
        # thinking and emits a typed ``tool-choice`` XTML system message; the
        # SGLang tokenizer renders only plain system messages, so carry the same
        # constraint as text.
        chat_template_kwargs = dict(
            request.get("chat_template_kwargs")
            or request.get("chat_template_args")
            or {}
        )
        chat_template_kwargs["thinking"] = False
        chat_template_kwargs["enable_thinking"] = False
        request["chat_template_kwargs"] = chat_template_kwargs
        request.pop("chat_template_args", None)
        named_tool_message = _kimi_k3_named_tool_choice_message(request)
        assert named_tool_message is not None
        messages.append(named_tool_message)

    # Generation mode is independent of whether the client wants reasoning
    # separated into reasoning_content or retained in content.
    force_reasoning = resolve_request_force_reasoning(
        request,
        reasoning_parser_name,
        template_force_reasoning,
        template=getattr(tokenizer, "chat_template", None),
    )

    # Convert tools to SGLang format (done once, shared with parser creation)
    sglang_tools = convert_tools(request.get("tools"))

    # Reject a forced tool_choice that cannot be satisfied by the provided tools.
    # Otherwise the chat template and guided decoding cannot enforce the request.
    tool_choice = request.get("tool_choice", "auto")
    forced_tool_choice = tool_choice == "required" or _is_named_tool_choice(tool_choice)
    if tool_choice == "required" and not sglang_tools:
        raise PreprocessError('tool_choice is "required" but tools is empty')
    if _is_named_tool_choice(tool_choice):
        chosen_name = tool_choice["function"]["name"]
        available_names = {t.function.name for t in (sglang_tools or [])}
        if chosen_name not in available_names:
            raise ValueError(
                f"tool_choice names function {chosen_name!r}, but it is not "
                f"present in tools (available: {sorted(available_names) or 'none'})"
            )

    response_format = request.get("response_format")
    if (
        forced_tool_choice
        and isinstance(response_format, dict)
        and response_format.get("type") == "structural_tag"
    ):
        raise PreprocessError(
            "tool_choice forces a tool call and cannot be combined with a "
            "structural_tag response format"
        )

    catalog = request.get("chat_template_tools")
    template_tools = _filter_template_tools(
        request,
        sglang_tools=convert_tools(catalog) if catalog else sglang_tools,
        exclude_tools_when_tool_choice_none=exclude_tools_when_tool_choice_none,
        filter_named_choice=not kimi_k3_bridge,
    )

    rendered = prompt_renderer.render(
        request,
        messages=messages,
        template_tools=template_tools,
        resolved_responses_template=resolved_responses_template,
    )
    prompt_token_ids = rendered.token_ids
    rendered_image_urls = rendered.image_urls

    # A known GLM prompt state overrides the thinking flags, as in the Rust
    # preprocessor; the request's template kwargs stay as rendered.
    glm_reasoning_parser = (
        _normalize_sglang_parser_name(reasoning_parser_name) == "glm45"
    )
    glm_open = None
    if glm_reasoning_parser or (
        full_assistant_ebnf_supported
        and _normalize_sglang_parser_name(tool_call_parser_name) == "glm47"
    ):
        template_kwargs = (
            request.get("chat_template_kwargs")
            or request.get("chat_template_args")
            or {}
        )
        glm_open = glm_prompt_reasoning_open(
            prompt_token_ids,
            tokenizer,
            # The renderer always adds a generation prompt unless the template
            # kwargs override it, and has no continue_final_message mode.
            add_generation_prompt=template_kwargs.get("add_generation_prompt", True)
            is not False,
            continue_final_message=bool(
                template_kwargs.get("continue_final_message", False)
            ),
        )
        if glm_reasoning_parser and glm_open is not None:
            force_reasoning = glm_open

    response_format_guided_decoding = build_response_format_guided_decoding(request)
    tool_call_guided_decoding = build_tool_call_guided_decoding(
        request,
        tool_call_parser_name=tool_call_parser_name,
        sglang_tools=sglang_tools,
        structural_tag_mode=structural_tag_mode,
        structural_tag_scope=structural_tag_scope,
        structural_tag_schema=structural_tag_schema,
        tokenizer=tokenizer,
        full_assistant_ebnf_supported=full_assistant_ebnf_supported,
        reasoning_open=force_reasoning if glm_open is None else glm_open,
    )
    # This path also never reads the legacy guided_json / guided_regex /
    # guided_grammar / guided_choice fields at all, so those are dropped silently
    # while both other paths honor them (and reject them against a forced choice).
    if (
        response_format_guided_decoding is not None
        and tool_call_guided_decoding is not None
    ):
        if forced_tool_choice:
            logger.warning(
                "response_format guided decoding will be ignored because tool_choice is forced."
            )
        else:
            logger.warning(
                "Tool-call guided decoding will be ignored because response_format already exists."
            )

    # A forced tool choice and a legacy guided_* constrain the same token stream,
    # so honoring the guided_* would drop the tool constraint while the forced-tool
    # parser stays selected. Reject that rather than drop one silently, matching
    # prepost.py and preprocessor/tool_choice.rs.
    #
    # Only when they actually differ. A named zero-argument tool builds
    # {"regex": r"\{\}"} above, and a caller may send exactly that as
    # guided_regex; nothing is displaced, and named_zero_arg_tool below still
    # recognizes it. Rejecting an identical constraint would refuse a request the
    # two paths agree on.
    if (
        legacy_guidance
        and tool_call_guided_decoding is not None
        and legacy_guidance != tool_call_guided_decoding
        and forced_tool_choice
    ):
        raise InvalidArgument(
            "tool_choice forces a tool call and cannot be combined with an "
            "explicit guided_* constraint."
        )

    guided_decoding = (
        tool_call_guided_decoding
        if forced_tool_choice
        else legacy_guidance
        or response_format_guided_decoding
        or tool_call_guided_decoding
    )

    # Match the parser to the installed format, including forced-choice fallback.
    tool_call_parser, reasoning_parser = create_parsers(
        request,
        tool_call_parser_name=tool_call_parser_name,
        reasoning_parser_name=_effective_reasoning_parser_name(
            request, reasoning_parser_name, force_reasoning
        ),
        sglang_tools=sglang_tools,
        force_reasoning=force_reasoning,
        guided_decoding=guided_decoding,
        tokenizer=tokenizer,
    )

    return SglangPreprocessResult(
        prompt_token_ids=prompt_token_ids,
        tool_call_parser=tool_call_parser,
        reasoning_parser=reasoning_parser,
        guided_decoding=guided_decoding,
        request=request,
        rendered_image_urls=rendered_image_urls,
        force_reasoning=force_reasoning,
        positional_tool_history=positional_tool_history,
        named_zero_arg_tool=(
            named_closed_zero_arg_tool(request, sglang_tools=sglang_tools)
            if guided_decoding == {"regex": r"\{\}"}
            else None
        ),
    )


def _random_call_id() -> str:
    return random_call_id()


def _get_history_tool_calls_count(messages: list[dict[str, Any]]) -> int:
    """Count prior assistant tool calls for parser-specific ID generation."""
    count = 0
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        tool_calls = msg.get("tool_calls")
        if isinstance(tool_calls, list):
            count += len(tool_calls)
    return count


def _tool_call_id_for_parser(
    parser_name: str | None,
    name: str,
    index: int,
    history_tool_calls_count: int,
) -> str:
    """Match native SGLang tool-call ID behavior for parser-specific formats.

    ``index`` is the sequential position of this call within the current
    response — callers must pass the same index they use as the dict key
    for the call, so the ID stays consistent with the emitted ``index``
    field.  For ``parse_non_stream`` output, ``ToolCallItem.tool_index``
    can instead reflect the tool-definition position, so it is not safe
    to read here directly.
    """
    if parser_name != "kimi_k2":
        return _random_call_id()
    return f"functions.{name or ''}:{history_tool_calls_count + index}"


def _parse_json_array_buffer(buffer: str) -> list[ToolCallItem]:
    """Parse a JSON array buffer from constrained decoding into ToolCallItems.

    Used as the fallback when JsonArrayParser's streaming parsing missed
    arguments (same chunking-sensitivity issue as FunctionCallParser).
    Mirrors SGLang native's ``orjson.loads`` path in ``_process_tool_calls``.

    The buffer may contain trailing special tokens (e.g. ``<|endoftext|>``)
    from incremental detokenization with ``skip_special_tokens=False``.
    If the full buffer is not valid JSON, we extract the substring between
    the first ``[`` and last ``]`` and retry.
    """
    data = _try_parse_json_array(buffer)
    if data is None:
        return []
    calls: list[ToolCallItem] = []
    for i, tool in enumerate(data):
        if not isinstance(tool, dict):
            continue
        name = tool.get("name", "")
        params = tool.get("parameters")
        if params is None:
            params = tool.get("arguments")
        if params is not None and not isinstance(params, str):
            params = json.dumps(params, ensure_ascii=False)
        calls.append(
            ToolCallItem(
                tool_index=i,
                name=name,
                parameters=params if params is not None else "",
            )
        )
    return calls


def _try_parse_json_array(text: str) -> list | None:
    """Try to parse a JSON array from *text*, tolerating surrounding noise."""
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return data
    except (json.JSONDecodeError, TypeError):
        pass
    # Retry: extract the outermost [...] substring (handles trailing
    # special tokens or leading content text).
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end > start:
        try:
            data = json.loads(text[start : end + 1])
            if isinstance(data, list):
                return data
        except (json.JSONDecodeError, TypeError):
            pass
    return None


def resolve_skip_special_tokens(requested: bool | None, *, has_parser: bool) -> bool:
    """Honor explicit decoding options without hiding parser delimiters."""
    if has_parser:
        return False
    return True if requested is None else requested


class SglangStreamingPostProcessor:
    """Streaming post-processor using SGLang parsers and HF tokenizer detokenization.

    Handles:
    - Incremental detokenization across tokenizer-safe boundaries
    - Reasoning content extraction via SGLang ReasoningParser
    - Tool call parsing via SGLang FunctionCallParser or JsonArrayParser
    """

    # Skip classification is a property of the tokenizer, not the
    # request: classifying every unseen ordinary id costs two standalone
    # decodes, so the cache is shared across processors for the
    # tokenizer's lifetime. Keying weakly on the tokenizer itself (not
    # id(tokenizer)) means the entry dies with it -- no leak, and no
    # stale hit if a later tokenizer reuses the id. Each entry is
    # [spellings, lock, all_special_ids, contextual_prefixes]; the lock
    # makes first-time classification of an id happen once even under
    # concurrent streams. contextual_prefixes records, per id, whether
    # the token contributes an extra leading space after existing text
    # that its standalone spelling hides (see _contextual_leading_prefix).
    _skipped_spelling_caches: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
    _skipped_spelling_caches_lock = threading.Lock()
    # Characters guided JSON can spell outside a string: structural
    # characters, number characters, and the letters of the three
    # literals. Ordinary text composed with a shorter special can
    # spell a longer marker only through these characters.
    _JSON_SPELLABLE_CHARS = frozenset(' \t\r\n[]{},:"0123456789-+.eEtruefalsn')

    def __init__(
        self,
        *,
        tokenizer,
        tool_call_parser: ToolCallParserType | None,
        reasoning_parser: ReasoningParser | None,
        history_tool_calls_count: int = 0,
        sglang_tools: list[SglangTool] | None = None,
        tool_call_parser_name: str | None = None,
        named_zero_arg_tool: str | None = None,
        named_tool: str | None = None,
        eos_token_ids: list[int] | None = None,
        prompt_token_ids: list[int] | None = None,
        stop_strings: set[str] | None = None,
        stop_token_ids: set[int] | None = None,
        skip_special_tokens: bool | None = None,
        guided_json_is_content: bool = False,
        recipe_parser: DeepSeekRecipeOutputParser | None = None,
        native_glm_stream: bool | None = None,
        separate_reasoning: bool = True,
    ) -> None:
        self.tokenizer = tokenizer
        self._recipe_parser = recipe_parser
        self._recipe_pending_ids: list[int] = []
        self.tool_call_parser = tool_call_parser
        self.reasoning_parser = reasoning_parser
        self._separate_reasoning = separate_reasoning
        self.history_tool_calls_count = history_tool_calls_count
        self._sglang_tools = sglang_tools or []
        self._tool_call_parser_name = _normalize_sglang_tool_call_parser_name(
            tool_call_parser_name
        )
        self._named_zero_arg_tool = named_zero_arg_tool
        self._named_tool = named_tool or named_zero_arg_tool
        self._fast_plain_text = tool_call_parser is None and reasoning_parser is None
        self._guided_json_content = False
        # Bare answer JSON is already structured by generation. Keep the original
        # decoding policy, and retain the parser for forced tool-call JSON arrays.
        if guided_json_is_content and not isinstance(tool_call_parser, JsonArrayParser):
            self.tool_call_parser = tool_call_parser = None
            # GPT-OSS still uses Harmony channels without the reasoning gate.
            if reasoning_parser is None or not isinstance(
                reasoning_parser.detector, GptOssDetector
            ):
                self.reasoning_parser = reasoning_parser = None
            self._fast_plain_text = reasoning_parser is None
            self._guided_json_content = self._fast_plain_text
        # Preserve special tokens when a parser is active so tool-call and
        # reasoning delimiters remain visible during incremental decoding.
        self._skip_special_tokens = resolve_skip_special_tokens(
            skip_special_tokens, has_parser=not self._fast_plain_text
        )
        if self._guided_json_content and self._skip_special_tokens:
            # Guided JSON is content, so a special token inside a JSON
            # string value is data and must survive, while framing special
            # tokens outside the JSON value must not leak into the response
            # (#18951). Token-level skipping cannot tell the two apart --
            # the same special token id spells both -- so decode with the
            # markers visible and strip them in _strip_guided_framing,
            # which tracks JSON string state across deltas.
            self._skip_special_tokens = False
            self._strip_guided_framing_markers = True
        else:
            self._strip_guided_framing_markers = False
        self._guided_framing_in_string = False
        self._guided_framing_escaped = False
        self._guided_framing_pending = ""
        self._guided_framing_marker_index: list[Any] | None = None
        self._guided_frame_string_state: tuple[bool, bool, bool] | None = None
        # IDs whose text the framing filter is holding, with their
        # ranges relative to the held text (a range may start before
        # it when one token straddles the hold), the decode context
        # before the first of them, and the source text from that
        # token's range start. A stop found when the held text is
        # released can drop IDs after the stop-completing one, so
        # these IDs are not reportable until the hold resolves --
        # the same reason incremental-decode IDs wait (see
        # undecoded_token_count). Only tracked with stop strings:
        # without them nothing can drop a held ID.
        self._guided_framing_pending_ids: list[int] = []
        self._guided_framing_pending_ranges: list[tuple[int, int]] = []
        self._guided_framing_pending_context_ids: list[int] = []
        self._guided_framing_pending_source_text = ""
        # Spellings of tokens the tokenizer actually skips, discovered
        # from the token ids themselves: all_special_tokens is not
        # always complete (e.g. Qwen3.6 skips <tts_pad> without
        # listing it), so the list alone cannot identify framing.
        self._guided_framing_discovered_markers: set[str] = set()
        # Discovered spellings not yet in the marker trie.
        # Diffing the whole discovered set against the trie on
        # every delta made a stream of distinct one-marker
        # batches quadratic again, so learning queues here and
        # the filter drains only what is new.
        self._guided_framing_unindexed_markers: set[str] = set()
        # Shared per-tokenizer cache (see the class attribute); a
        # tokenizer that cannot be weak-referenced or hashed falls back
        # to a private cache for this request.
        try:
            with self._skipped_spelling_caches_lock:
                cache_entry = self._skipped_spelling_caches.get(tokenizer)
                if cache_entry is None:
                    try:
                        all_special_ids = frozenset(
                            getattr(tokenizer, "all_special_ids", None) or []
                        )
                    except Exception:
                        all_special_ids = frozenset()
                    cache_entry = [{}, threading.Lock(), all_special_ids, {}]
                    self._skipped_spelling_caches[tokenizer] = cache_entry
        except TypeError:
            cache_entry = [{}, threading.Lock(), frozenset(), {}]
        (
            self._skipped_token_spellings,
            self._skipped_token_spellings_lock,
            self._all_special_ids,
            self._contextual_prefixes,
        ) = cache_entry
        if recipe_parser is not None:
            self._skip_special_tokens = False
        # Parsers must see their closing delimiters before display trimming.
        # Prefer the complete declaration over the legacy single-tool closer.
        if isinstance(tool_call_parser, JsonArrayParser):
            detector = tool_call_parser
        elif tool_call_parser is not None:
            detector = tool_call_parser.detector
        else:
            detector = None
        closers = getattr(detector, "tool_close_literals", None)
        if closers is None:
            eot_token = getattr(detector, "eot_token", "")
            closers = [eot_token] if isinstance(eot_token, str) and eot_token else []
        self._tool_close_literals = set(closers)
        # Preserve existing explicit opt-ins, including reasoning-only parsers.
        self._no_stop_trim = any(
            getattr(getattr(parser, "detector", None), "no_stop_trim", False) is True
            for parser in (tool_call_parser, reasoning_parser)
        )
        self._is_json_array_parser = isinstance(tool_call_parser, JsonArrayParser)
        # Required/named guided output may be either bare JSON or
        # reasoning followed by JSON. Delay only the ambiguous bracket-leading
        # prefix so bare JSON does not get trapped as reasoning.
        self._pending_guided_reasoning_parts: list[str] | None = (
            [] if self._is_json_array_parser and reasoning_parser is not None else None
        )
        # The frontend owns text shaping. Keep every stop token in the raw
        # engine stream, but exclude a matched stop suffix when decoding
        # user-visible text.
        self._eos_token_ids = set(eos_token_ids or [])
        self._request_stop_token_ids = set(stop_token_ids or [])
        self._stop_strings = stop_strings or set()
        self._pending_stop_text = ""
        # (offset within _pending_stop_text, delimiter) for delimiter text that
        # was emitted as a token id but is being held as a possible stop-string
        # prefix; it keeps its identity when the text is released.
        self._pending_stop_markers: list[tuple[int, str]] = []
        # A trailing space separated from later punctuation by
        # stripped framing, split across segments (see
        # _track_cleanup_join_across_segments), and the display
        # offsets where a proven cleanup deletion suppresses a
        # stop match starting at that space.
        self._cleanup_join_candidate: dict[str, Any] | None = None
        self._cleanup_suppressed_stop_offsets: set[int] = set()
        self._locally_finished = False
        self._local_stop_reason: str | None = None
        # Decode context, decoded IDs, stop text, hidden stop-token
        # count, and the kept-ID count already resolved from the
        # tokens' original ranges (None: resolve by re-decoding).
        self._local_stop_boundary: (
            tuple[list[int], list[int], str, int, int | None] | None
        ) = None

        # Keep a small, known-complete prompt suffix as decode context. Generated
        # tokens are promoted to context only after they decode without a
        # trailing replacement character, so the boundary never moves into an
        # incomplete byte-fallback sequence.
        self._decode_context_ids = list((prompt_token_ids or [])[-5:])
        self._pending_decode_ids: list[int] = []
        # Generated-token positions parallel to _pending_decode_ids:
        # a hidden stop id between held and current tokens leaves a
        # gap, so held positions cannot be derived by subtraction.
        self._pending_decode_positions: list[int] = []
        self._logprob_context_ids: list[int] = []
        self._pending_logprobs_content: list[dict[str, Any]] = []
        # Token ids parallel to _pending_logprobs_content, so stop-string
        # trimming can tell display-omitted framing special tokens apart
        # from ordinary tokens that spell the same marker.
        self._pending_logprobs_token_ids: list[int] = []
        # Generated-token position of each pending entry, recorded
        # when the score is queued. Matching entries back to a
        # segment by token id from the end associates a scored
        # token held by incremental decoding with a later unscored
        # repeat of the same id when the decode finally releases:
        # mixed scored/unscored frames around a byte-fallback
        # character lost the first occurrence's scores that way.
        self._pending_logprobs_positions: list[int] = []
        self._generated_token_count = 0
        # Each pending entry's span in the filtered display text (see
        # _display_text_len), or None while the token's contribution is
        # not yet known (held incremental decode, a framing marker
        # split across deltas, or a decode whose pieces do not align
        # with the token spellings). Stop trimming uses these actual
        # spans when they are known: matching the suppressed text
        # against spellings can pick the wrong occurrence when an
        # ordinary token and a special token spell the same marker,
        # and its state count grows quadratically when a stop spans a
        # run of one special token preserved inside a JSON string.
        self._pending_logprobs_spans: list[tuple[int, int] | None] = []
        # Entries whose span end is anticipatory because their text is
        # held as a possible framing marker split across deltas:
        # (entry, start, end) with start/end in the coordinates of
        # the next framing input, which begins with the held text.
        # The end is corrected when the held text resolves -- emitted
        # as content or stripped as framing -- before that segment's
        # stop matching runs.
        self._framing_pending_span_entries: list[tuple[dict[str, Any], int, int]] = []
        # Entries sharing one joint fallback span (a cluster that
        # never resynchronized, so every token in it carries the
        # whole region as its span), keyed by entry identity:
        # (shared group info, token position in the group). The
        # span alone cannot say which of the group's scores a
        # boundary inside the region suppresses, so the group is
        # remembered and the score boundary resolved within it
        # when trimming or holding (see _logprobs_after_offset);
        # treating the shared span as crossing dropped every
        # score in a large cleanup batch whose stop sat at the
        # end. Group info is (segment token ids, group start,
        # group size, segment decode context, region text,
        # original range start, framing source map or None,
        # display base, held framing length, framing-hold state
        # or None). The hold state carries a group touching the
        # framing lookahead through the hold: its source map
        # only covers text filtered before the hold, so resolving
        # the hold extends it (see _resolve_framing_pending_spans)
        # instead of leaving the group without metadata and
        # dropping every score when a stop lands in or after the
        # held text.
        self._joint_span_entries: dict[int, tuple[tuple[Any, ...], int]] = {}
        # Length of filtered display text produced so far, including
        # text held as a possible stop-string prefix. Spans and stop
        # boundaries are offsets into this stream.
        self._display_text_len = 0
        self._has_emitted_role: bool = False
        # Tool call accumulation.  SGLang's streaming parser returns
        # deltas (name in one chunk, argument fragments across subsequent
        # chunks).  However, the base detector processes at most one event
        # per call (a name OR an argument diff), and the post-processor
        # calls it only once per token batch.  When multiple tool calls
        # arrive together, later calls may not be detected during streaming.
        # We accumulate all text fed to the parser and, on finish, re-parse
        # the full text to recover any missed tool calls or arguments.
        self._tool_call_ids: dict[int, str] = {}  # tool_index -> call_id
        self._tool_call_names: dict[int, str] = {}  # tool_index -> name
        self._tool_call_args: dict[int, list[str]] = {}  # tool_index -> arg chunks
        # Full text accumulator for robust finish-time re-parse.
        self._tool_text_parts: list[str] = []
        # Delimiter token ids of the active format detector. When known, the
        # parser is opened by the opening id and closed by the closing id;
        # text outside a call bypasses the parser, so delimiters the model
        # spells out of sub-words are content, not calls.
        self._marker_by_id: dict[int, str] = (
            tool_call_marker_token_ids(tokenizer, tool_call_parser_name)
            if recipe_parser is None
            and isinstance(self.tool_call_parser, FunctionCallParser)
            else {}
        )
        self._marker_strings: tuple[str, str] | None = None
        if self._marker_by_id:
            self._marker_strings = tool_call_marker_strings(
                tool_call_parser_name, tokenizer
            )
        self._in_tool_call = False
        # Text since the genuine opening id, as ``(text, delimiters whose id
        # it carries)``. Released to the parser at the genuine closing id (or
        # finish) only if no delimiter inside was spelled from sub-words;
        # otherwise the whole call is content. Tool calls are only emitted at
        # finish, so holding the body changes nothing the client sees.
        self._call_pieces: list[tuple[str, list[str]]] = []
        self._released_whole_call = False
        self._glm_output = (
            GlmOutputParser(
                reasoning_parser=reasoning_parser,
                tool_parser=tool_call_parser,
                tools=self._sglang_tools,
                stream=native_glm_stream,
            )
            if recipe_parser is None
            and native_glm_stream is not None
            and not isinstance(tool_call_parser, JsonArrayParser)
            else None
        )

    def _strip_matched_stop_token_ids(
        self, token_ids: list[int], stop_reason: Any
    ) -> list[int]:
        """Remove only the engine-reported token-stop suffix from display IDs."""
        if not token_ids or self._no_stop_trim:
            return token_ids

        known_stop_ids = self._eos_token_ids | self._request_stop_token_ids
        if isinstance(stop_reason, int) and not isinstance(stop_reason, bool):
            matched_ids = [stop_reason] if stop_reason in known_stop_ids else []
        elif (
            isinstance(stop_reason, list)
            and stop_reason
            and all(
                isinstance(token_id, int)
                and not isinstance(token_id, bool)
                and token_id in known_stop_ids
                for token_id in stop_reason
            )
        ):
            matched_ids = stop_reason
        elif stop_reason is None and token_ids[-1] in self._eos_token_ids:
            # Model EOS is intentionally omitted from the public stop_reason.
            matched_ids = [token_ids[-1]]
        else:
            matched_ids = []

        if (
            matched_ids
            and token_ids[-len(matched_ids) :] == matched_ids
            and (
                not self._tool_close_literals
                or self.tokenizer.decode(matched_ids, skip_special_tokens=False)
                not in self._tool_close_literals
            )
        ):
            del token_ids[-len(matched_ids) :]
        return token_ids

    def _tool_call_id(self, name: str, index: int) -> str:
        return _tool_call_id_for_parser(
            self._tool_call_parser_name,
            name,
            index,
            self.history_tool_calls_count,
        )

    def _decode_ids(self, token_ids: list[int]) -> str:
        if not token_ids:
            return ""
        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=self._skip_special_tokens,
        )

    @staticmethod
    def _is_verified_decode_boundary(
        text: Any, final_text: str, *, long_run_ok: bool = False
    ) -> bool:
        """Whether *text* proves a decode boundary in *final_text*.

        Surviving verbatim at the start of the final text is not
        enough when the text is empty or ends with a short run of
        replacement characters: an incomplete byte sequence
        renders as replacement glyphs (or, sliced past a context
        it hides, as nothing), and those glyphs can coincide with
        genuine replacement characters in the final text while
        the prefix is actually inside the next character, after
        an earlier completion the decoder is temporarily hiding.
        Such a prefix must not rule out earlier completions.

        A run of four or more is different: an incomplete UTF-8
        tail is at most three bytes, so it renders at most three
        glyphs (the bound the cluster segmentation already
        relies on), and a longer run surviving verbatim in the
        final text contains completed, visible replacement
        characters at a genuine position in it. Distrusting
        those too made every probe inside a long genuine
        replacement run walk back the full cluster window
        looking for a boundary that never appears -- hundreds
        of growing-prefix decodes for one coalesced batch. Only
        the search walk-backs pass *long_run_ok*: they need a
        genuine position to rule earlier prefixes out, while
        chunk alignment uses the text length as an exact offset
        and keeps the strict reading.
        """
        return (
            bool(text)
            and final_text.startswith(text)
            and (
                not text.endswith("\ufffd")
                or (long_run_ok and text.endswith("\ufffd" * 4))
            )
        )

    @staticmethod
    def _first_covering_prefix(
        text_of: Any,
        covers_text: Any,
        final_text: str,
        reaching_len: int,
        low: int,
        high: int,
    ) -> int | None:
        """First prefix count in ``[low, high]`` whose decode covers.

        Covering is not monotonic in the prefix count: a whole-run
        byte decoder temporarily hides completed characters when
        the next character starts, punctuation cleanup deletes a
        trailing space, and a combining mark shrinks the text, so
        a prefix can cover the boundary, the next few not, and a
        later one cover again. Bisecting on covering alone rules
        out the completing prefix whenever a probe lands in such
        a dip.

        A prefix whose decode survives verbatim at the start of
        the final text is a verified decode boundary, unless it
        is empty or ends with a replacement character (see
        :meth:`_is_verified_decode_boundary`). Before
        ruling out prefixes at or below a probe that does not
        cover, walk back through the unverified stretch behind
        it -- at most 32 prefixes, the cluster bound -- checking
        each for covering, until a verified boundary settles the
        question: one that has not reached the boundary length
        proves the text had not got there yet, and one that has
        reached it covers (or, in held-framing coordinates where
        reaching does not imply covering, the walk continues
        behind it). An unverified stretch longer than the bound
        is ruled out as before; the search stays logarithmic in
        probes plus the dip widths it actually crosses.
        """
        if low > high:
            return None

        def is_verified(text: Any, final: str) -> bool:
            return SglangStreamingPostProcessor._is_verified_decode_boundary(
                text, final, long_run_ok=True
            )

        if not covers_text(text_of(high)):
            # The boundary may have completed before a dip that
            # still hides it at *high*; look back through the
            # unverified stretch for the completing prefix.
            found = None
            count = high - 1
            while count >= low and high - count <= 32:
                text = text_of(count)
                if covers_text(text):
                    found = count
                    break
                if (
                    text is not None
                    and len(text) < reaching_len
                    and is_verified(text, final_text)
                ):
                    break
                count -= 1
            if found is None:
                return None
            high = found
        ruled_out = low - 1
        while high - ruled_out > 1:
            mid = (ruled_out + high) // 2
            if covers_text(text_of(mid)):
                high = mid
                continue
            found = None
            count = mid
            while count > ruled_out and mid - count < 32:
                text = text_of(count)
                if covers_text(text):
                    found = count
                    break
                if (
                    text is not None
                    and len(text) < reaching_len
                    and is_verified(text, final_text)
                ):
                    break
                count -= 1
            if found is not None:
                high = found
            else:
                ruled_out = mid
        # A dip immediately before the answer can hide an earlier
        # completing prefix the probes never landed on; walk back
        # through the unverified stretch behind it the same way.
        while high > low:
            found = None
            count = high - 1
            while count >= low and high - count <= 32:
                text = text_of(count)
                if covers_text(text):
                    found = count
                    break
                if (
                    text is not None
                    and len(text) < reaching_len
                    and is_verified(text, final_text)
                ):
                    break
                count -= 1
            if found is None:
                break
            high = found
        return high

    @staticmethod
    def _first_verified_reaching_prefix(
        text_of: Any, final_text: str, target: int, high: int
    ) -> int | None:
        """First prefix whose decode is a verified boundary reaching
        *target* characters of *final_text*.

        Same dip problem as :meth:`_first_covering_prefix`: the
        verified boundaries are the prefixes whose decode
        survives verbatim in the final text without ending in a
        replacement character, and a probe inside an unverified
        stretch (a character still forming, a trailing space
        cleanup will delete) must walk back to the verified
        boundary behind it before ruling anything out. *high*
        must itself be a reaching bound: verified, or the full
        final text.

        A replacement-ending prefix that reaches the target is
        only a candidate bound, not a verified one: it may be
        an incomplete next character rendering as glyphs that
        coincide with genuine replacement characters. The
        search therefore continues behind a candidate instead
        of stopping at it. That matters for a long genuine
        replacement run, where every prefix in the run ends
        with a replacement character and distrusting them all
        left the bound at the group end; and a false candidate
        is superseded by the genuine completion behind it,
        whose decode reaches the same length earlier.
        """
        text = text_of(high)
        if text is None or len(text) < target or not final_text.startswith(text):
            return None

        def is_verified(text: Any, final: str) -> bool:
            return SglangStreamingPostProcessor._is_verified_decode_boundary(
                text, final, long_run_ok=True
            )

        ruled_out = 0
        while high - ruled_out > 1:
            mid = (ruled_out + high) // 2
            found = None
            candidate = None
            count = mid
            while count > ruled_out and mid - count < 32:
                text = text_of(count)
                if is_verified(text, final_text):
                    if len(text) >= target:
                        found = count
                    break
                if (
                    text is not None
                    and len(text) >= target
                    and final_text.startswith(text)
                ):
                    candidate = count
                count -= 1
            if found is not None:
                high = found
            elif candidate is not None:
                high = candidate
            else:
                ruled_out = mid
        return high

    def _with_initial_role(self, delta: dict[str, Any]) -> dict[str, Any]:
        if not self._has_emitted_role:
            delta["role"] = "assistant"
            self._has_emitted_role = True
        return delta

    def _incremental_decode(
        self,
        new_token_ids: list[int],
        new_token_positions: list[int] | None = None,
        *,
        flush: bool = False,
    ) -> str:
        """Decode generated tokens without splitting a byte-fallback sequence."""
        self._pending_decode_ids.extend(new_token_ids)
        if new_token_positions is not None:
            self._pending_decode_positions.extend(new_token_positions)
        if not self._pending_decode_ids:
            return ""

        # Snapshot the filter's string state at this frame's
        # start: stop accounting re-decodes prefixes of this
        # frame after the filter has consumed it (and possibly
        # closed the string), and must judge them by the state
        # the frame began in. Text the framing lookahead is
        # holding precedes this frame in the filter input, so
        # the state is the one after that held text, not
        # before it: a held ``"<x`` prefix has already opened
        # the string the frame continues, and judging the
        # frame by the pre-hold state (with a rolling decode
        # context that may hold only ``x``) treated it as
        # outside the string and dropped a quoted space. A
        # held prefix that will strip as a marker contains
        # no quote -- a marker containing one needs a
        # verified offset and never strips by spelling -- so
        # scanning it for string state cannot invent an
        # opener a spelling strip would have removed.
        frame_in_string = self._guided_framing_in_string
        frame_escaped = self._guided_framing_escaped
        for char in self._guided_framing_pending:
            if frame_in_string:
                if frame_escaped:
                    frame_escaped = False
                elif char == "\\":
                    frame_escaped = True
                elif char == '"':
                    frame_in_string = False
            elif char == '"':
                frame_in_string = True
        self._guided_frame_string_state = (frame_in_string, frame_escaped, True)
        context_text = self._decode_ids(self._decode_context_ids)
        decoded_text = self._decode_ids(
            self._decode_context_ids + self._pending_decode_ids
        )
        delta_text = self._adjusted_generated_delta(
            self._decode_context_ids,
            self._pending_decode_ids,
            context_text,
            decoded_text,
        )

        if not flush and (not delta_text or delta_text.endswith("\ufffd")):
            return ""

        # A lone whitespace token's standalone decode can hide
        # part of its contribution (a singleton space decodes
        # to nothing, a double-space special to one space), so
        # promoting it alone to context makes the next delta
        # re-emit the hidden whitespace. Keep the preceding
        # context with it, bounded like the other decode
        # contexts, so the next decode starts from text that
        # already accounts for the token. Whitespace only: an
        # ordinary word piece whose standalone decode hides a
        # leading space (`` n`` spelling ``n``) must not extend
        # the context either, or the next decode's contraction
        # cleanup rewrites the retained text (``do n`` becoming
        # ``don't``) and the length slice eats the apostrophe.
        if len(self._pending_decode_ids) == 1:
            piece = self._verified_token_piece(
                self._pending_decode_ids[0],
                at_stream_start=not self._decode_context_ids,
            )
            if (
                piece
                and not piece.strip()
                and piece != self._decode_ids(self._pending_decode_ids)
            ):
                self._decode_context_ids = (
                    self._decode_context_ids + self._pending_decode_ids
                )[-8:]
            else:
                self._decode_context_ids = self._pending_decode_ids
        else:
            self._decode_context_ids = self._pending_decode_ids
        self._pending_decode_ids = []
        self._pending_decode_positions = []
        return delta_text

    def _adjusted_generated_delta(
        self,
        context_ids: list[int],
        token_ids: list[int],
        context_text: str | None = None,
        decoded_text: str | None = None,
    ) -> str:
        """Text *token_ids* add after *context_ids*, context rewrite aside.

        This is the one delta definition every consumer shares:
        the streamed delta itself, and the prefix decodes stop
        accounting uses to find which token completed a stop.
        Slicing the full decode by the context length in the
        accounting while the stream realigned around a rewritten
        context counted the token after a stop as completing it,
        so its score and id survived into completion usage.
        """
        if context_text is None:
            context_text = self._decode_ids(context_ids)
        if decoded_text is None:
            decoded_text = self._decode_ids(context_ids + token_ids)
        delta_text = decoded_text[len(context_text) :]
        if self._strip_guided_framing_markers and (
            not decoded_text.startswith(context_text) or delta_text[:1].isspace()
        ):
            delta_text = self._guided_delta_after_context_rewrite(
                context_ids, token_ids, context_text, decoded_text, delta_text
            )
        elif not decoded_text.startswith(context_text):
            # Plain chat rewrites a retained whitespace context
            # the same way: ``hello`` + a lone space token (kept
            # with its context, since its standalone decode hides
            # it) + a comma decodes to ``hello,`` once cleanup
            # deletes the space before the comma, and slicing by
            # the old context length ate the comma -- a stop on
            # it never matched and text past the stop streamed.
            # When only whitespace at the context's tail was
            # deleted, what follows the common prefix is the
            # pending contribution. The guard is the retained
            # token itself: a whitespace piece whose standalone
            # decode hides part of it (a lone space stripping
            # to nothing, two spaces to one). Other rewrites
            # keep the old slice. ``hi  `` plus two periods
            # contributes both periods, so a stop on ``.``
            # completes at the first and the second counts
            # post-stop, as in a single-batch decode.
            piece = (
                self._verified_token_piece(context_ids[-1], at_stream_start=False)
                if context_ids
                else None
            )
            if (
                piece
                and not piece.strip()
                and piece != self._decode_ids(context_ids[-1:])
            ):
                common = 0
                for context_char, decoded_char in zip(context_text, decoded_text):
                    if context_char != decoded_char:
                        break
                    common += 1
                if context_text[common:].strip() == "" and common < len(context_text):
                    delta_text = decoded_text[common:]
        return delta_text

    @staticmethod
    def _whitespace_run_end(text: str, pos: int, cache: dict[Any, Any] | None) -> int:
        """End of the whitespace run containing *pos*, cached per run.

        A long ordinary whitespace run is rescanned from every
        position inside it otherwise -- each space matching a
        whitespace-only marker spelling restarted the scan, so
        one gap check was quadratic in the run length. Filling
        the cache for the whole run makes the total scan linear
        across every position the alignment visits.
        """
        if cache is not None and pos in cache:
            return cache[pos]
        end = pos
        while end < len(text) and text[end].isspace():
            end += 1
        if cache is not None:
            for start in range(pos, end):
                cache[start] = end
        return end

    @staticmethod
    def _framing_gap_index(spellings: set[str]) -> dict[str, Any]:
        """Prefix index over marker spellings for gap checks.

        Checking every spelling at every gap is quadratic when
        one batch carries many distinct markers sharing a first
        character (``<|extra_0|>`` .. ``<|extra_n|>``): each of
        the n gaps rescanned all n spellings. The tries walk
        only the text actually present, so a gap costs the
        length of the piece it skips, however many spellings
        were offered. Variants are the spelling and its
        cleanup-trimmed form; the stripped trie records how
        much leading whitespace each variant carries, for a
        variant whose leading whitespace meets the end of a
        whitespace run partway through it.
        """
        trie: dict[str, Any] = {}
        stripped_trie: dict[str, Any] = {}
        whitespace_trie: dict[str, Any] = {}
        first_chars: set[str] = set()
        for spelling in spellings:
            for variant in {spelling, spelling.strip()} - {""}:
                first_chars.add(variant[0])
                if not variant.strip():
                    node = whitespace_trie
                    for char in variant:
                        node = node.setdefault(char, {})
                    node[""] = True
                    continue
                node = trie
                for char in variant:
                    node = node.setdefault(char, {})
                node[""] = True
                stripped = variant.lstrip()
                leading = len(variant) - len(stripped)
                node = stripped_trie
                for char in stripped:
                    node = node.setdefault(char, {})
                node.setdefault("", set()).add(leading)
        return {
            "trie": trie,
            "stripped_trie": stripped_trie,
            "whitespace_trie": whitespace_trie,
            "first_chars": first_chars,
        }

    @classmethod
    def _framing_gap_ends(
        cls,
        text: str,
        pos: int,
        index: dict[str, Any],
        next_char: str = "",
        cache: dict[Any, Any] | None = None,
    ) -> set[int]:
        """Ends of framing pieces starting at *pos* in *text*.

        A gap is whitespace alone, a pending special's spelling
        (or its cleanup-trimmed form) with whitespace around it,
        or the whitespace run up to where *next_char* resumes.
        Only spellings of specials actually in the pending ids
        are offered (via :meth:`_framing_gap_index`), so
        ordinary text that happens to spell a marker is never
        skipped as framing.

        The ends are bounded by the spellings, never by the
        whitespace run length: a spelling with non-whitespace
        can only start at *pos* or where its leading whitespace
        meets the run's end, a whitespace-only spelling ends
        where its own length lands or at the run's end, and
        *next_char* resuming inside a run needs only its first
        and last positions there -- any partition between them
        is reachable by matching display whitespace and
        gapping again. Enumerating every start and resume
        position in the run made each gap check quadratic, as
        did scanning every spelling at each gap.
        """
        ends: set[int] = set()
        ws_end = cls._whitespace_run_end(text, pos, cache)

        def resume_ends(start: int, run_end: int) -> None:
            # First/last positions in (start, run_end) where
            # the display could resume at *next_char*.
            if not next_char or run_end - start < 2:
                return
            key = ("resume", run_end, next_char)
            positions = cache.get(key) if cache is not None else None
            if positions is None:
                # Built for the whole run, whichever position
                # in it asked first, and bisected per window
                # so a long run is scanned once in total.
                run_start = run_end
                while run_start > 0 and text[run_start - 1].isspace():
                    run_start -= 1
                positions = [
                    end for end in range(run_start, run_end) if text[end] == next_char
                ]
                if cache is not None:
                    cache[key] = positions
            first = bisect_right(positions, start)
            if first < len(positions) and positions[first] < run_end:
                ends.add(positions[first])
                ends.add(positions[-1])

        def matched(end: int) -> None:
            ends.add(end)
            trail = cls._whitespace_run_end(text, end, cache)
            ends.add(trail)
            resume_ends(end, trail)

        if ws_end > pos:
            ends.add(ws_end)
            resume_ends(pos, ws_end)
            node = index["whitespace_trie"]
            cursor = pos
            while cursor < ws_end and text[cursor] in node:
                node = node[text[cursor]]
                cursor += 1
                if "" in node:
                    ends.add(cursor)
        # Variants starting exactly at *pos*.
        node = index["trie"]
        cursor = pos
        while cursor < len(text) and text[cursor] in node:
            node = node[text[cursor]]
            cursor += 1
            if "" in node:
                matched(cursor)
        # Variants whose leading whitespace meets the run's
        # end partway through the run: their stripped form
        # starts at the run end, and the start they imply
        # must not precede *pos*.
        if ws_end > pos:
            node = index["stripped_trie"]
            cursor = ws_end
            while cursor < len(text) and text[cursor] in node:
                node = node[text[cursor]]
                cursor += 1
                for leading in node.get("", ()):
                    if ws_end - leading >= pos:
                        matched(cursor)
        return ends

    def _skipped_delta_aligns(
        self,
        decoded_text: str,
        pos: int,
        skipped_delta: str,
        spellings: set[str],
        in_string: bool,
        escaped: bool,
        *,
        in_string_gaps: bool = False,
        verified_starts: frozenset[int] = frozenset(),
    ) -> bool | None:
        """Whether *skipped_delta* is the display of ``decoded_text[pos:]``.

        ``None`` means the search hit its visited-state cap
        without proving either reading; the caller preserves
        the candidate slice then, rather than letting the
        length slice eat a comma the alignment had already
        located.

        Display characters must appear in order; between them,
        framing pieces (see :meth:`_framing_gap_ends`) may
        interrupt -- a marker between a comma and the rest of
        the object must not make the comma unfindable. A gap
        inside a JSON string is data, not framing, so it never
        aligns by default: that is what keeps a special
        token's `` 1`` inside a string value from being
        realigned away when the skipped decode, which drops
        it, is located at the closing quote instead. The
        caller may allow in-string gaps when accepting the
        earliest boundary candidate, whose slice still
        contains the marker whole for the framing filter to
        judge by string state; without that, a shared-prefix
        marker inside a string ate the comma before it the
        same way as outside. Trailing text past the display
        must likewise be framing alone.
        """
        # String state after each display character; gaps do
        # not change it, as the filter strips them whole
        # without scanning inside.
        states = [(in_string, escaped)]
        for char in skipped_delta:
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
            elif char == '"':
                in_string = True
            states.append((in_string, escaped))
        # Matching greedily first is not enough: a marker
        # spelling can share a prefix with the display text
        # after it (``12 `` ahead of ``13]``), and consuming
        # the shared ``1`` as display leaves the gap starting
        # at ``2``, where no spelling matches, so the comma
        # before the marker was eaten again. Every position
        # therefore branches: match the display character, or
        # gap over framing starting there. Which branch goes
        # first is decided by provenance, not by a fixed
        # order: at a verified skipped token's start the gap
        # is the true alignment, and everywhere else the
        # match is. A fixed match-first order entered a run
        # of 512 ordinary ``1`` IDs one digit in credit after
        # gapping over a ``12`` marker's ``2``, then skipped
        # pairs through an ``11`` spelling at the batch end
        # in combinations no path could complete, exhausting
        # the visited-state cap before the valid gap over
        # ``12`` was ever tried; gap-first everywhere would
        # lose the symmetric case, ordinary text spelling a
        # marker ahead of the real one. Following provenance
        # at each position walks the true alignment straight
        # to the end, and the cap below only bounds branches
        # provenance could not decide. Gap ends are computed
        # only when a gap branch is actually reached, and
        # cached per position and next display character:
        # computing them eagerly at every position rescanned
        # a long shared-prefix spelling at each character of
        # the display it resembled. There is no budget on gap
        # landings: a landing on the selected alignment
        # consumes text, so selected gaps are bounded by the
        # text itself, while dead branches are bounded by
        # the visited-state cap. Counting every landing
        # explored against one budget conflated the two and
        # lost the comma again once ambiguous markers made
        # dead landings outnumber the selected ones. The
        # spelling index keeps each gap check from scanning
        # every spelling, and the whitespace-run cache keeps
        # it from rescanning a run.
        gap_index = self._framing_gap_index(spellings)
        first_chars = gap_index["first_chars"]
        cache: dict[Any, Any] = {}
        gap_ends_cache: dict[tuple[int, str], tuple[int, ...]] = {}
        # (pos, index, kind): kind 0 match state, 1 gap
        # evaluation for that state, 2 landing after a gap.
        stack = [(pos, 0, 0)]
        visited: set[tuple[int, int]] = set()
        gap_visited: set[tuple[int, int]] = set()
        work_cap = 8192 + 16 * (len(decoded_text) - pos + len(skipped_delta))
        while stack:
            pos, index, kind = stack.pop()
            if kind == 1:
                if (pos, index) in gap_visited:
                    continue
                gap_visited.add((pos, index))
                next_char = skipped_delta[index] if index < len(skipped_delta) else ""
                ends = gap_ends_cache.get((pos, next_char))
                if ends is None:
                    ends = tuple(
                        sorted(
                            self._framing_gap_ends(
                                decoded_text, pos, gap_index, next_char, cache
                            ),
                            reverse=True,
                        )
                    )
                    gap_ends_cache[(pos, next_char)] = ends
                for end in ends:
                    if end > pos:
                        stack.append((end, index, 2))
                continue
            if (pos, index) in visited:
                continue
            visited.add((pos, index))
            if len(visited) > work_cap:
                return None
            if index == len(skipped_delta) and pos == len(decoded_text):
                return True
            if pos >= len(decoded_text):
                continue
            gap_branch = (pos, index, 1)
            match_branch = (pos + 1, index + 1, 0)
            can_gap = (in_string_gaps or not states[index][0]) and (
                decoded_text[pos].isspace() or decoded_text[pos] in first_chars
            )
            can_match = (
                index < len(skipped_delta) and decoded_text[pos] == skipped_delta[index]
            )
            # Push the less likely branch first; the stack
            # explores the last one pushed. Smallest gap ends
            # are pushed last above for the same reason: a
            # spelling's own end before the whitespace run
            # after it, which the next state can still gap
            # over or match as display whitespace.
            if can_gap and can_match and pos in verified_starts:
                stack.append(match_branch)
                stack.append(gap_branch)
            else:
                if can_gap:
                    stack.append(gap_branch)
                if can_match:
                    stack.append(match_branch)
        return False

    def _verified_skipped_starts(
        self,
        pending_ids: list[int],
        decoded_text: str,
        start_pos: int,
    ) -> frozenset[int]:
        """Starts in *decoded_text* of pending skipped tokens.

        The pending tokens' verified pieces are matched in
        order from *start_pos*, allowing whitespace the
        context expanded into before a piece and a piece's
        whitespace edge cleanup deleted. Matching stops at
        the first piece that does not fit, so every start
        returned is proven by the tokens before it; the
        alignment search uses them only to order its
        branches, never to accept or refuse a gap.
        """
        starts: set[int] = set()
        cursor = start_pos
        whitespace_run_end = -1
        for token_id in pending_ids:
            spelling, skipped = self._token_spelling(token_id)
            piece = (
                self._verified_token_piece(token_id, at_stream_start=False) or spelling
            )
            if not piece:
                if skipped:
                    starts.add(cursor)
                continue
            variants = []
            for variant in (piece, piece.rstrip(), piece.lstrip(), piece.strip()):
                if variant and variant not in variants:
                    variants.append(variant)
            matched: tuple[int, int] | None = None
            for variant in variants:
                if decoded_text.startswith(variant, cursor):
                    matched = (cursor, cursor + len(variant))
                    break
            if matched is None and cursor < len(decoded_text):
                # Only a piece that does not fit at the cursor
                # needs the whitespace run's end, and the run
                # is scanned once: rescanning it for every
                # token in a long ordinary whitespace run made
                # this quadratic in the run length.
                if cursor >= whitespace_run_end:
                    whitespace_run_end = cursor
                    while (
                        whitespace_run_end < len(decoded_text)
                        and decoded_text[whitespace_run_end].isspace()
                    ):
                        whitespace_run_end += 1
                if whitespace_run_end > cursor:
                    for variant in variants:
                        if decoded_text.startswith(variant, whitespace_run_end):
                            matched = (
                                whitespace_run_end,
                                whitespace_run_end + len(variant),
                            )
                            break
            if matched is None:
                break
            if skipped:
                starts.add(matched[0])
            cursor = matched[1]
        return frozenset(starts)

    def _guided_delta_after_context_rewrite(
        self,
        context_ids: list[int],
        pending_ids: list[int],
        context_text: str,
        decoded_text: str,
        delta_text: str,
    ) -> str:
        """Delta when decoding rewrites the framing context's tail.

        Length-slicing assumes the context text survives verbatim
        at the start of the full decode. Punctuation cleanup
        breaks that when the context ends with a framing marker
        spelled ``1 ``: the next frame's comma deletes the
        marker's trailing space inside the context region, so
        slicing by the old context length eats the comma itself
        and ``[1,2]`` reaches the client as ``[12]``. A
        whitespace-only marker split across frames breaks it the
        other way: alone it decodes to one space, in sequence to
        two, and the extra space lands in the next delta where a
        ``stop=" "`` can match framing whitespace.

        The boundary between context and pending text in the
        full decode is where the context, rewritten only in its
        whitespace (cleanup deletions, sequence insertions,
        whitespace expansion), ends and the pending display --
        the decode with specials skipped, which is what the
        framing filter produces outside strings -- begins,
        allowing framing pieces to interrupt that display. The
        furthest such boundary wins: attributing shared
        whitespace to the context is what drops its expansion,
        while the display alignment keeps ordinary whitespace
        the pending ids actually generated. Realigning across
        anything else is refused, so a marker inside a JSON
        string, whose skipped form would locate the display at
        the closing quote and drop the marker's data, keeps the
        length slice. An ordinary context tail can be rewritten
        the same way -- a space token before a comma split
        across frames -- and in guided JSON the comma is
        structural text that must not be eaten either; outside
        guided mode this helper never runs, so the plain-text
        cleanup semantics stop accounting relies on there are
        untouched.
        """
        if not context_ids:
            # No context, no rewrite: the length slice is the
            # pending ids' whole contribution, and realigning
            # it against the skipped decode would drop an
            # ordinary space the skipped sequence strips at
            # its own start.
            return delta_text
        skipped_context = self.tokenizer.decode(context_ids, skip_special_tokens=True)
        skipped_decoded = self.tokenizer.decode(
            context_ids + pending_ids, skip_special_tokens=True
        )
        if skipped_decoded.startswith(skipped_context):
            skipped_delta = skipped_decoded[len(skipped_context) :]
        else:
            # Cleanup deleted whitespace at the display
            # context's tail; the pending display starts where
            # the two skipped decodes diverge.
            skipped_common = 0
            for context_char, decoded_char in zip(skipped_context, skipped_decoded):
                if context_char != decoded_char:
                    break
                skipped_common += 1
            if skipped_context[skipped_common:].strip():
                return delta_text
            skipped_delta = skipped_decoded[skipped_common:]
        common = 0
        for context_char, decoded_char in zip(context_text, decoded_text):
            if context_char != decoded_char:
                break
            common += 1
        # Boundaries where the context's non-whitespace skeleton
        # is complete in the full decode, from the first to the
        # furthest whitespace it can absorb.
        target = [char for char in context_text[common:] if not char.isspace()]
        first_complete: int | None = None
        furthest: int | None = None
        matched = 0
        pos = common
        while True:
            if matched == len(target):
                if first_complete is None:
                    first_complete = pos
                furthest = pos
                if pos >= len(decoded_text) or not decoded_text[pos].isspace():
                    break
                pos += 1
                continue
            if pos >= len(decoded_text):
                break
            char = decoded_text[pos]
            if char.isspace():
                pos += 1
                continue
            if char != target[matched]:
                break
            matched += 1
            pos += 1
        spellings = {
            spelling
            for token_id in pending_ids
            if (spelling := self._skipped_token_spelling(token_id)) is not None
        }
        in_string = False
        escaped = False
        for char in skipped_context:
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
            elif char == '"':
                in_string = True
        frame_state = self._guided_frame_string_state
        if frame_state is not None:
            # The rolling decode context is only the last
            # batch, so a string opened in an earlier frame is
            # invisible in it (context ``x`` inside
            # ``{"v":"x...``), and a string closed there reads
            # as opening in it (context ``x"``). The snapshot
            # is the stream's state at this frame's start,
            # held framing text included (see
            # _incremental_decode); without it, alignment
            # treated the frame as outside the string and
            # advanced past a surviving space of a skipped
            # two-space token, dropping it from the value
            # before the filter could preserve it.
            in_string, escaped = frame_state[0], frame_state[1]
        if first_complete is not None and furthest is not None:
            # The whitespace run after the context skeleton is
            # the context's expansion followed by the pending
            # tokens' own leading whitespace, in that order.
            # The skipped decode cannot always tell them apart:
            # removing the special can leave an ordinary space
            # at the start of the skipped sequence, where the
            # decoder strips it, so the display delta lacks a
            # space the pending ids generated and the furthest
            # boundary would attribute it to the context. The
            # pending tokens' verified leading whitespace
            # locates the boundary inside the run instead.
            pending_leading = 0
            for token_id in pending_ids:
                piece = self._verified_token_piece(token_id, at_stream_start=False)
                if piece is None:
                    pending_leading = 0
                    break
                leading = len(piece) - len(piece.lstrip())
                pending_leading += leading
                if leading < len(piece):
                    break
            # Provenance only matters where a spelling could
            # be mistaken for display text (or the reverse);
            # a distinctive marker's first character never
            # matches the display, so its branch order is
            # already forced and matching pieces in order
            # would be wasted work.
            verified_starts = (
                self._verified_skipped_starts(pending_ids, decoded_text, first_complete)
                if spellings
                and set(skipped_delta)
                & {spelling[:1] for spelling in spellings if spelling}
                else frozenset()
            )
            # A candidate whose alignment search hit its cap
            # is neither proven nor refused. It is kept as a
            # fallback while the other candidates are tried:
            # accepting it preserves the located display (the
            # comma a length slice would eat), while a proven
            # alignment at another boundary still wins.
            unknown: int | None = None
            if pending_leading and pending_leading <= furthest - first_complete:
                preferred = furthest - pending_leading
                preferred_aligns = self._skipped_delta_aligns(
                    decoded_text,
                    preferred,
                    skipped_delta,
                    spellings,
                    in_string,
                    escaped,
                    verified_starts=verified_starts,
                )
                if preferred_aligns:
                    return decoded_text[preferred:]
                if preferred_aligns is None:
                    unknown = preferred
            candidates = {furthest, first_complete}
            leading_ws = len(skipped_delta) - len(skipped_delta.lstrip())
            candidates.add(furthest - leading_ws)
            if skipped_delta:
                located = decoded_text.rfind(
                    skipped_delta, common, furthest + len(skipped_delta)
                )
                if located >= 0:
                    candidates.add(located)
            ordered = sorted(candidates, reverse=True)
            if in_string:
                # Whitespace past the context skeleton inside a
                # string is pending data, not context expansion:
                # locating the skipped display at the closing
                # quote would drop a special token's spaces or
                # piece from the value. Only the first complete
                # boundary (and the preferred attribution above)
                # may realign there, as when cleanup deletes a
                # space before a comma inside the string.
                ordered = [first_complete]
            elif not skipped_delta and decoded_text[furthest:].strip():
                # Nothing displays, and what follows the furthest
                # boundary is a marker piece, not whitespace the
                # context expanded into: attributing its leading
                # space to the context would drop data when the
                # marker sits inside a string the context ids
                # alone no longer show. Keep the whole piece for
                # the filter, which knows the string state.
                ordered = [first_complete]
            for candidate in ordered:
                if not first_complete <= candidate <= furthest:
                    continue
                candidate_aligns = self._skipped_delta_aligns(
                    decoded_text,
                    candidate,
                    skipped_delta,
                    spellings,
                    in_string,
                    escaped,
                    # The earliest boundary's slice contains
                    # any in-string marker whole, so alignment
                    # may gap over it there; later candidates
                    # could jump past string data.
                    in_string_gaps=candidate == first_complete,
                    verified_starts=verified_starts,
                )
                if candidate_aligns:
                    return decoded_text[candidate:]
                if candidate_aligns is None and unknown is None:
                    unknown = candidate
            if unknown is not None:
                return decoded_text[unknown:]
        if in_string or first_complete is not None:
            # Candidates existed but none aligned: the slice is
            # the pending contribution, and locating the
            # display later would drop data the alignment
            # refused to skip (a marker inside a string whose
            # opening quote is in an earlier batch, say).
            return delta_text
        # A decoder that transforms a context character itself
        # (a SentencePiece ``▁`` becoming a space) defeats the
        # skeleton check; the display may still be located past
        # text that is framing alone.
        context_spellings = {
            spelling
            for token_id in context_ids
            if (spelling := self._skipped_token_spelling(token_id)) is not None
        }
        gap_cache: dict[Any, Any] = {}
        if skipped_delta:
            located = decoded_text.find(skipped_delta, common)
            if 0 <= located - common <= 2048 and self._gap_only(
                decoded_text,
                common,
                located,
                context_spellings | spellings,
                gap_cache,
            ):
                return decoded_text[located:]
        else:
            for candidate in range(common + 1, min(len(decoded_text), common + 2048)):
                if self._gap_only(
                    decoded_text, common, candidate, context_spellings, gap_cache
                ) and self._gap_only(
                    decoded_text, candidate, len(decoded_text), spellings, gap_cache
                ):
                    return decoded_text[candidate:]
        return delta_text

    def _gap_only(
        self,
        text: str,
        start: int,
        end: int,
        spellings: set[str],
        cache: dict[Any, Any] | None = None,
    ) -> bool:
        """Whether ``text[start:end]`` is framing pieces alone.

        *cache* is shared across the fallback candidate loop:
        a fresh whitespace-run cache per candidate rescanned
        (and re-filled) the whole run for every candidate,
        quadratic in the run length times the candidate cap.
        """
        stack = [start]
        visited: set[int] = set()
        if cache is None:
            cache = {}
        gap_index = self._framing_gap_index(spellings)
        while stack:
            pos = stack.pop()
            if pos == end:
                return True
            if pos in visited or pos > end:
                continue
            visited.add(pos)
            for gap_end in self._framing_gap_ends(text, pos, gap_index, cache=cache):
                if start < gap_end <= end:
                    stack.append(gap_end)
        return False

    def _count_generated_delta(
        self,
        context_ids: list[int],
        token_ids: list[int],
        context_text: str,
        decoded_text: str,
    ) -> str:
        """Prefix delta for stop accounting, stream-start strip aside.

        A lone ordinary space decodes to nothing under a
        decoder that strips a leading space from a singleton,
        yet in the full sequence it contributes the space a
        stop matched; counting prefixes by their isolated
        decode then credits the next token with completing the
        stop and keeps the token after it in completion usage.
        The first token's verified stream-start piece (see
        :meth:`_verified_token_piece`) restores what the
        singleton decode hid, and only that: a contextual
        marker whose stream-start piece has no leading space
        is not credited with one.
        """
        delta_text = self._adjusted_generated_delta(
            context_ids, token_ids, context_text, decoded_text
        )
        if context_ids or not token_ids:
            return delta_text
        piece = self._verified_token_piece(token_ids[0], at_stream_start=True)
        if not piece or delta_text.startswith(piece):
            return delta_text
        if not delta_text:
            return piece if piece.isspace() else delta_text
        for cut in range(1, len(piece)):
            # Exact suffix only: a longer delta already carries
            # the first token's contribution as the sequence
            # decode transformed it (cleanup turning its two
            # spaces into one before a period, say), and
            # crediting the hidden space again would move the
            # whole prefix off the boundary text.
            if piece[:cut].isspace() and delta_text == piece[cut:]:
                return piece[:cut] + delta_text
        return delta_text

    def _count_tokens_through(
        self, context_ids: list[int], token_ids: list[int], text: str
    ) -> int:
        """Count leading ``token_ids`` whose incremental decode covers ``text``.

        Covering is not monotonic -- a whole-run byte decoder
        hides completed characters while the next one forms, so
        the prefix completing ``text`` can stop covering it for
        a few tokens -- so the search goes through verified
        decode boundaries instead of bisecting on covering alone
        (see :meth:`_first_covering_prefix`).
        """
        context_text = self._decode_ids(context_ids)
        cache: dict[int, str] = {}

        def generated(count: int) -> str:
            if count not in cache:
                decoded = self._decode_ids(context_ids + token_ids[:count])
                cache[count] = self._count_generated_delta(
                    context_ids, token_ids[:count], context_text, decoded
                )
            return cache[count]

        found = self._first_covering_prefix(
            generated,
            lambda decoded: decoded.startswith(text),
            generated(len(token_ids)),
            len(text),
            0,
            len(token_ids),
        )
        return len(token_ids) if found is None else found

    def _build_openai_logprobs(
        self,
        log_probs: list[float],
        top_logprobs: list[list[dict[str, Any]]] | None,
        token_ids: list[int],
    ) -> dict[str, Any] | None:
        if len(log_probs) != len(token_ids):
            return None

        content: list[dict[str, Any]] = []
        for index, (token_id, logprob) in enumerate(zip(token_ids, log_probs)):
            # Slice the bounded context directly; copying every
            # preceding id per token made a long scored batch
            # quadratic before span assignment even started.
            if index >= 4:
                context_token_ids = token_ids[index - 4 : index]
            elif index:
                context_token_ids = (
                    self._logprob_context_ids[index - 4 :] + token_ids[:index]
                )
            else:
                context_token_ids = self._logprob_context_ids[-4:]
            token = self._decode_logprob_token(token_id, None, context_token_ids)
            candidates = top_logprobs[index] if top_logprobs else []
            openai_top_logprobs = []
            for candidate in candidates:
                candidate_token = self._decode_logprob_token(
                    candidate.get("token_id"),
                    candidate.get("token"),
                    context_token_ids,
                )
                candidate_bytes = candidate.get("bytes")
                if candidate_bytes is None:
                    candidate_bytes = (
                        list(candidate_token.encode("utf-8"))
                        if candidate_token
                        else None
                    )
                openai_top_logprobs.append(
                    {
                        "token": candidate_token,
                        "logprob": float(candidate["logprob"]),
                        "bytes": candidate_bytes,
                    }
                )
            content.append(
                {
                    "token": token,
                    "logprob": float(logprob),
                    "bytes": list(token.encode("utf-8")) if token else None,
                    "top_logprobs": openai_top_logprobs,
                }
            )

        return {"content": content, "refusal": None} if content else None

    def _decode_logprob_token(
        self,
        token_id: int | None,
        token: str | None,
        context_token_ids: list[int],
    ) -> str:
        if token is None:
            if token_id is None:
                return ""
            token = self.tokenizer.decode([token_id], skip_special_tokens=False)

        if not token.endswith("\ufffd") or token_id is None:
            return token

        for context_size in range(1, min(len(context_token_ids), 4) + 1):
            context = context_token_ids[-context_size:]
            decoded = self.tokenizer.decode(
                context + [token_id], skip_special_tokens=False
            )
            if decoded.endswith("\ufffd"):
                continue

            clean_end = len(context)
            for context_index in range(len(context) - 1, -1, -1):
                context_token = self.tokenizer.decode(
                    [context[context_index]], skip_special_tokens=False
                )
                if context_token.endswith("\ufffd"):
                    clean_end = context_index
                else:
                    break

            clean_prefix = (
                self.tokenizer.decode(context[:clean_end], skip_special_tokens=False)
                if clean_end
                else ""
            )
            if decoded.startswith(clean_prefix):
                return decoded[len(clean_prefix) :]

            common_prefix_length = 0
            for prefix_char, decoded_char in zip(clean_prefix, decoded):
                if prefix_char != decoded_char:
                    break
                common_prefix_length += 1
            return decoded[common_prefix_length:]

        return ""

    def _is_display_omitted(self, token_id: int) -> bool:
        """Whether display decoding may drop this token (framing special).

        In guided-JSON mode decoding keeps markers visible and
        _strip_guided_framing removes them outside JSON strings, so a
        special token is display-omitted unless it sits inside a string
        value, where it is data. Callers that match against display text
        must consider both readings.
        """
        if not (self._skip_special_tokens or self._strip_guided_framing_markers):
            return False
        return self._skipped_token_spelling(token_id) is not None

    def _token_spelling(self, token_id: int) -> tuple[str, bool]:
        """``(spelling, skipped)`` for *token_id*, cached per tokenizer.

        Identification follows the tokenizer's actual skip behavior --
        ``decode`` with and without ``skip_special_tokens`` -- rather
        than ``all_special_tokens``, which some tokenizers leave
        incomplete for tokens they nevertheless skip. An id the
        tokenizer declares in ``all_special_ids`` is skipped by
        definition, so it needs only the spelling decode; every other
        unseen id still needs both, because an unlisted skipped token
        is exactly the case ``all_special_ids`` cannot rule out. The
        shared cache means each id pays that once per tokenizer, not
        once per request.
        """
        with self._skipped_token_spellings_lock:
            cached = self._skipped_token_spellings.get(token_id)
            if cached is None:
                spelling = self.tokenizer.decode([token_id], skip_special_tokens=False)
                if token_id in self._all_special_ids:
                    # Declared special even when the standalone
                    # spelling is empty: a raw-space token spells
                    # "" alone under a SentencePiece-style decoder
                    # but still contributes its space in context,
                    # and that space is framing outside a string.
                    skipped = True
                else:
                    skipped = bool(spelling) and not self.tokenizer.decode(
                        [token_id], skip_special_tokens=True
                    )
                cached = (spelling, skipped)
                self._skipped_token_spellings[token_id] = cached
            return cached

    def _skipped_token_spelling(self, token_id: int) -> str | None:
        """Spelling of *token_id* if the tokenizer skips it, else None."""
        spelling, skipped = self._token_spelling(token_id)
        return spelling if skipped else None

    def _has_contextual_contribution(self, token_id: int, spelling: str) -> bool:
        """Whether *token_id* contributes more than its spelling in context.

        A distinctive marker (``<|im_end|>``) normally strips by
        spelling, with no offset proof needed. But a
        SentencePiece-style token can contribute `` <|im_end|>``
        after existing text while spelling ``<|im_end|>`` alone;
        stripping only the spelling then leaves its contextual
        space behind, where a ``stop=" "`` can match it. Decoding
        the token twice distinguishes the cases -- the second
        copy sits after existing text -- and the answer is probed
        once per tokenizer and id, like the spelling itself, so
        ordinary framing tokens never pay for offset ranges.
        """
        key = (token_id, "framing")
        with self._skipped_token_spellings_lock:
            if key in self._contextual_prefixes:
                return bool(self._contextual_prefixes[key])
            try:
                doubled = self.tokenizer.decode(
                    [token_id, token_id], skip_special_tokens=False
                )
            except Exception:
                doubled = None
            contextual = doubled != spelling + spelling
            self._contextual_prefixes[key] = contextual
            return contextual

    def _contextual_leading_prefix(self, token_id: int, piece: str) -> str | None:
        """Extra leading space *token_id* contributes after existing text.

        A decoder that strips one leading space from the start of the
        decoded sequence (SentencePiece-style) hides that space in the
        standalone spelling: a double-space token spells ``" "`` alone
        but contributes both spaces after a prompt, and a ``▁foo``
        token spells ``"foo"`` alone but contributes ``" foo"``.
        Accepting the standalone spelling as the token's exact span
        then ends the span one character early, keeping a logprob
        whose second space a stop string suppressed.

        Decoding the token twice distinguishes the cases: the second
        copy sits after existing text, so it spells ``piece`` when
        there is no hidden space and ``" " + piece`` when there is.
        The answer is a property of the tokenizer and token id, so it
        is probed once and shared across requests like the spelling
        classification. ``None`` means the probe was ambiguous (the
        copies interact some other way); callers then verify the
        token's contextual end directly instead of trusting either
        spelling.
        """
        # Keyed by decode mode as well as id: the probe decodes with
        # this request's skip_special_tokens setting, and a spelling
        # that is only partly skipped can classify differently
        # under the other setting.
        key = (token_id, self._skip_special_tokens)
        with self._skipped_token_spellings_lock:
            if key in self._contextual_prefixes:
                return self._contextual_prefixes[key]
            try:
                doubled = self._decode_ids([token_id, token_id])
            except Exception:
                doubled = None
            if doubled == piece + piece:
                prefix: str | None = ""
            elif doubled == piece + " " + piece:
                prefix = " "
            else:
                prefix = None
            self._contextual_prefixes[key] = prefix
            return prefix

    def _verified_token_piece(
        self, token_id: int, *, at_stream_start: bool
    ) -> str | None:
        """The piece *token_id* verifiably contributes, by copy decoding.

        A standalone spelling can hide part of the contribution:
        a double-space token spells one space alone, a ``▁foo``
        token spells ``foo``, and a decoder that inserts the
        contextual space only in a sequence decode spells ``1``
        for a piece that contributes `` 1`` even at stream
        start. Decoding two and three copies separates the
        readings: the third copy's length is the after-text
        piece, the remainder of the doubled decode is the
        stream-start piece, and the second copy must match the
        third or the copies interact some other way and nothing
        is proven. Probed once per tokenizer and id, like the
        spelling classification.
        """
        key = (token_id, "verified-piece")
        with self._skipped_token_spellings_lock:
            cached = self._contextual_prefixes.get(key)
            if cached is None:
                try:
                    doubled = self.tokenizer.decode(
                        [token_id, token_id], skip_special_tokens=False
                    )
                    tripled = self.tokenizer.decode(
                        [token_id, token_id, token_id],
                        skip_special_tokens=False,
                    )
                except Exception:
                    doubled = tripled = None
                pieces: tuple[str | None, str | None] = (None, None)
                if doubled is not None and tripled is not None:
                    after_len = len(tripled) - len(doubled)
                    stream_len = len(doubled) - after_len
                    if after_len >= 0 and stream_len >= 0:
                        stream_piece = doubled[:stream_len]
                        after_piece = tripled[len(doubled) :]
                        if doubled[stream_len:] == after_piece:
                            pieces = (stream_piece, after_piece)
                cached = pieces
                self._contextual_prefixes[key] = cached
            return cached[0] if at_stream_start else cached[1]

    def _verified_whitespace_len(
        self, token_id: int, *, at_stream_start: bool
    ) -> int | None:
        """Length of *token_id*'s verified whitespace contribution."""
        piece = self._verified_token_piece(token_id, at_stream_start=at_stream_start)
        if piece is None or piece.strip():
            return None
        return len(piece)

    def _prefix_delta(
        self,
        token_ids: list[int],
        start: int,
        count: int,
        context_ids: list[int],
        cache: dict[Any, Any],
        context_free_fallback: bool = False,
    ) -> str | None:
        """Text ``token_ids[start:start + count]`` adds after its context.

        The context is the bounded decode context plus the tokens
        before *start*, truncated like the cluster decode context.
        ``None`` when the decoded text does not extend the context
        text, so no delta can be attributed to these tokens.
        Results are cached per (start, count) in *cache*, which the
        caller scopes to one span assignment: cluster attempts that
        share a start reuse each other's prefix decodes instead of
        re-decoding every prefix for every candidate endpoint.

        With *context_free_fallback* (byte-fallback clusters), a
        decode that does not extend the context falls back to
        decoding the tokens alone: a whole-run byte decoder
        temporarily replaces already-completed characters in the
        context when the next character starts, so the contextual
        decode of ``🙂`` + one byte is ``�``, not ``🙂�``, and no
        delta extends the context text -- yet the byte tokens
        alone still decode to the character they form. Callers
        validate the fallback delta against the actual text, so a
        context-dependent contribution cannot slip through it.
        """
        key = (start, count, context_free_fallback)
        if key in cache:
            return cache[key]
        # Only the last few ids form the context; slice them
        # directly instead of copying every preceding token id,
        # which made reconstructing a long scored byte run (one
        # cluster per character, each probing prefixes) quadratic
        # in the batch size.
        if start >= 8:
            context = token_ids[start - 8 : start]
        elif start:
            context = context_ids[start - 8 :] + token_ids[:start]
        else:
            context = context_ids[-8:]
        context_key = ("context", tuple(context))
        if context_key not in cache:
            # Truncating to the last few ids can start the context
            # mid-character; its decode is then replacement
            # characters that any following byte token appears to
            # extend, attributing a replacement character to each
            # byte. Drop leading ids until the context decodes
            # from a clean boundary (a genuine replacement
            # character at the start is dropped too -- it cannot
            # be told apart from a truncated one, and the delta
            # validation against the actual text covers the loss).
            while context:
                context_text = self._decode_ids(context)
                if not context_text.startswith("\ufffd"):
                    break
                context = context[1:]
            else:
                context_text = ""
            cache[context_key] = (context, context_text)
        context, context_text = cache[context_key]
        decoded = self._decode_ids(context + token_ids[start : start + count])
        delta = (
            decoded[len(context_text) :] if decoded.startswith(context_text) else None
        )
        if delta is None and context_free_fallback:
            delta = self._decode_ids(token_ids[start : start + count])
        cache[key] = delta
        return delta

    def _trailing_logprobs_count(
        self, text: str, start: int = 0, end: int | None = None
    ) -> int:
        """Count trailing entries in ``[start, end)`` covering *text*.

        A framing special token inside the trailing span contributes no
        display text, but the same token inside a JSON string value
        spells part of it, so both readings are tried. The reading
        that explains *text* with the fewest display-omitted tokens
        wins -- discarded framing must not be mistaken for the stop
        suffix when an ordinary token spelled it -- and ties go to the
        smallest covering count. Ordinary tokens spelling a marker are
        never omitted and always take part in the text match.

        Dynamic programming over (entry, matched suffix length): the
        state is how much of *text*'s suffix the trailing entries
        processed so far spell, so there are at most ``len(text) + 1``
        states per entry. Callers bound the entry range and text they
        pass in; running this over the whole pending suffix is what
        made a stop spanning a long marker run quadratic.
        """
        if not text:
            return 0
        entries = self._pending_logprobs_content
        token_ids = self._pending_logprobs_token_ids
        if end is None:
            end = len(entries)
        text_len = len(text)

        def omitted(index: int) -> bool:
            return index < len(token_ids) and self._is_display_omitted(token_ids[index])

        # matched suffix length -> fewest omitted tokens included to
        # reach it, for the entries after the current index.
        reachable: dict[int, int] = {0: 0}
        best: tuple[int, int] | None = None  # (omitted included, count)
        for index in range(end - 1, start - 1, -1):
            token = entries[index].get("token")
            is_omitted = omitted(index)
            if not isinstance(token, str):
                if not is_omitted:
                    break
                continue
            next_reachable: dict[int, int] = {}
            for matched, inclusions in reachable.items():
                if is_omitted:
                    # Framing reading: contributes no display text.
                    if inclusions < next_reachable.get(matched, inclusions + 1):
                        next_reachable[matched] = inclusions
                # Included reading: the token must spell the part of
                # *text* just before the already-matched suffix, or
                # straddle its start (extra prefix is before *text*).
                remaining = text_len - matched
                if len(token) <= remaining:
                    if token == text[remaining - len(token) : remaining]:
                        new_matched = matched + len(token)
                    else:
                        continue
                elif token.endswith(text[:remaining]):
                    new_matched = text_len
                else:
                    continue
                new_inclusions = inclusions + (1 if is_omitted else 0)
                if new_inclusions < next_reachable.get(new_matched, new_inclusions + 1):
                    next_reachable[new_matched] = new_inclusions
            reachable = next_reachable
            if not reachable:
                break
            if text_len in reachable:
                count = end - index
                # Empty-spelling entries just before the match belong
                # to the same trailing span.
                before = index
                while (
                    before > start
                    and entries[before - 1].get("token") == ""
                    and not omitted(before - 1)
                ):
                    before -= 1
                    count += 1
                candidate = (reachable[text_len], count)
                if best is None or candidate < best:
                    best = candidate
        return best[1] if best is not None else 0

    def _joint_span_kept_count(
        self, info: tuple[Any, ...], boundary: int
    ) -> int | None:
        """Tokens of a joint-span group whose text ends at or before
        *boundary*, or ``None`` when that cannot be proven.

        The group's shared span preserves the uncertainty -- the
        cluster never resynchronized, so no token owns a proven
        subrange -- but a boundary inside the region does not
        have to drop or hold the whole group. Segmenting chunks
        of at most 32 tokens back from the group end -- each
        chunk's contextual decode validated against the region
        text ending at the chunk's proven offset -- gives each
        token's end relative to the region, walking back while
        every end in a chunk is past the boundary; tokens before
        the chunk containing the boundary end at or before its
        start, hence before the boundary. If chunking back does
        not validate, the first verified decode boundary
        reaching the boundary (a prefix decode surviving
        verbatim in the region text, found without ruling out
        earlier prefixes across a dip) bounds the tokens in
        question from the other side. Anything that still does
        not validate returns ``None`` and the caller keeps the
        conservative count.
        """
        (
            token_ids,
            group_start,
            group_size,
            context_ids,
            region_text,
            range_start,
            source_ends,
            base,
            pending_len,
            hold_state,
        ) = info
        if source_ends is None:
            target = boundary - base - range_start
        else:
            filtered = boundary - base
            if filtered < 0:
                return None
            if filtered < len(source_ends):
                source_offset = source_ends[filtered]
            else:
                # The boundary sits in text that was held by the
                # framing lookahead when the group was recorded;
                # resolving the hold extended the source map over
                # it. Without that extension the boundary cannot
                # be placed in the region.
                if hold_state is None:
                    return None
                extension = hold_state[1]
                index = filtered - len(source_ends)
                if index < len(extension):
                    source_offset = extension[index]
                elif hold_state[2] or (
                    extension
                    and extension[-1] >= pending_len + range_start + len(region_text)
                ):
                    # Past the last mapped position, which already
                    # reaches the region end: every score is kept.
                    return group_size
                else:
                    return None
            target = source_offset - pending_len - range_start
        if target <= 0:
            return 0
        if target >= len(region_text):
            return group_size
        cache: dict[Any, Any] = {}

        def contextual(count: int) -> str | None:
            if not count:
                return ""
            return self._prefix_delta(
                token_ids, group_start, count, context_ids, cache, True
            )

        def accounts_for_region(delta: str | None) -> bool:
            # The group's decode may overshoot the region by text
            # the following tokens delete or hide (a trailing
            # space cleanup removes before the next period), or
            # fall short of it by a character they complete.
            return delta is not None and (
                delta.startswith(region_text) or region_text.startswith(delta)
            )

        standalone = False
        if not accounts_for_region(contextual(group_size)):
            # The bounded decode context rewrites the region's
            # start (cleanup merging it into the context tail);
            # the group alone may still decode to the region.
            if not accounts_for_region(
                self._decode_ids(token_ids[group_start : group_start + group_size])
            ):
                return None
            standalone = True
        text_cache: dict[int, str | None] = {}

        def text_of(count: int) -> str | None:
            if count not in text_cache:
                text_cache[count] = (
                    self._decode_ids(token_ids[group_start : group_start + count])
                    if standalone
                    else contextual(count)
                )
            return text_cache[count]

        pieces = []
        for token_id in token_ids:
            spelling, skipped = self._token_spelling(token_id)
            omitted = skipped and self._skip_special_tokens and source_ends is None
            pieces.append("" if omitted else spelling)
        if standalone:
            cluster_ids = token_ids[group_start : group_start + group_size]
            cluster_pieces = pieces[group_start : group_start + group_size]
            cluster_context: list[int] = []
            cluster_cache: dict[Any, Any] = {}
            cluster_offset = 0
        else:
            cluster_ids = token_ids
            cluster_pieces = pieces
            cluster_context = context_ids
            cluster_cache = cache
            cluster_offset = group_start

        def segment_chunk(end_token: int, end_len: int) -> int | None:
            """Kept count, segmenting chunks back from *end_token*.

            The chunk ending at a verified boundary (the group
            end, or a chunk start whose offset the previous chunk
            proved) is segmented in context and its delta must
            match the region text ending there; that fixes each
            token's end relative to the region. While every end
            in the chunk is past the boundary, the boundary lies
            in an earlier chunk. A chunk starting inside a byte
            character or a cleanup merge may not validate, so
            shorter chunks starting a few tokens earlier are
            tried before giving up.
            """
            while True:
                for size in (32, 29, 30, 31):
                    start_token = max(0, end_token - size)
                    cluster = self._cluster_cumulative(
                        cluster_ids,
                        cluster_offset + start_token,
                        cluster_offset + end_token,
                        cluster_context,
                        cluster_cache,
                        True,
                        cluster_pieces,
                    )
                    if cluster is None:
                        continue
                    cumulative, delta = cluster
                    offset = end_len - len(delta)
                    if not delta or offset < 0 or region_text[offset:end_len] != delta:
                        # The chunk's last token may contribute
                        # text the following tokens delete or hide
                        # (a trailing space cleanup removes before
                        # the next period), so its delta overshoots
                        # the region end. Align the chunk by a
                        # verified decode boundary at its start
                        # instead, and cap ends at the region end.
                        start_text = text_of(start_token)
                        if (
                            start_text is None
                            or len(start_text) > end_len
                            or not (
                                (start_token == 0 and not start_text)
                                or self._is_verified_decode_boundary(
                                    start_text, region_text
                                )
                            )
                        ):
                            continue
                        offset = len(start_text)
                        if delta[: end_len - offset] != region_text[offset:end_len]:
                            continue
                    kept = sum(
                        min(end_len, offset + end) <= target for end in cumulative
                    )
                    if kept or start_token == 0:
                        return start_token + kept
                    end_token = start_token
                    end_len = offset
                    break
                else:
                    return None

        kept = segment_chunk(group_size, len(region_text))
        if kept is not None:
            return kept
        # Chunking back from the group end did not validate
        # (a character or merge spanning every chunk start, say).
        # The first verified decode boundary reaching the target
        # bounds the tokens in question from the other side;
        # segment back from there instead.
        verified_high = None
        for count in range(group_size, max(0, group_size - 32), -1):
            text = text_of(count)
            if (
                text is not None
                and len(text) >= target
                and (
                    self._is_verified_decode_boundary(text, region_text)
                    or (count == group_size and region_text.startswith(text))
                )
            ):
                verified_high = count
                break
        if verified_high is None:
            return None
        verified_end = self._first_verified_reaching_prefix(
            text_of, region_text, target, verified_high
        )
        if verified_end is None:
            return None
        return segment_chunk(verified_end, len(text_of(verified_end) or ""))

    def _logprobs_after_offset(self, boundary: int, suppressed_text: str = "") -> int:
        """Count trailing pending entries whose display span crosses
        or follows *boundary*.

        An entry ending exactly at *boundary* is kept: its text was
        emitted, and a display-omitted token at the boundary (initial
        framing, or framing right after a retained stop) contributed
        nothing past it.

        Entries with a known span are decided by the span alone, in
        one pass. A contiguous group of unknown spans (held
        incremental decode, or text held as a possible split framing
        marker) is bounded by the known spans around it: if the
        boundary falls before the group, the whole group follows it;
        if it falls after the group, the group is kept. Only a
        boundary inside the group's display region needs spelling
        matching, and then only over that group and the part of
        *suppressed_text* inside the region -- never over the whole
        pending suffix, which is how a byte-fallback character
        completing a stop after a long marker run used to send every
        entry through the matcher. A group too large for that, or one
        whose text is not displayed yet, is counted whole: trimming
        or holding its logprobs is conservative, keeping a suppressed
        one would be wrong.
        """
        spans = self._pending_logprobs_spans
        if len(spans) != len(self._pending_logprobs_content):
            return self._trailing_logprobs_count(suppressed_text)
        # Span ends are not quite monotonic in entry order: a score
        # held by the framing filter carries an anticipatory end
        # past the display text, while a hidden stop score queued
        # after it carries an empty span at the display end. The
        # trailing scan below would stop at that empty span and
        # never reach the held entry before it, releasing both
        # after a stop suppresses the held text. Entries are in
        # stream order, so everything from the first entry whose
        # span crosses the boundary onward follows it, whatever
        # the later spans say.
        crossing_count = 0
        crossing_index: int | None = None
        for index, span in enumerate(spans):
            if span is not None and span[1] > boundary:
                crossing_count = len(spans) - index
                crossing_index = index
                break
        if crossing_index is not None:
            span = spans[crossing_index]
            assert span is not None
            if span[0] < boundary < span[1]:
                # The first crossing entry may carry a joint
                # fallback span shared by its whole cluster: the
                # shared span crossing the boundary does not mean
                # every score in the group follows it. Resolve
                # the score boundary within the group; entries
                # before it end at or before the boundary (the
                # group is the first crossing), and entries after
                # it follow the boundary in stream order. A
                # single scored entry resolves the same way --
                # the rest of its group arrived unscored -- and
                # an entry without group metadata, or whose
                # group cannot resolve, is dropped from its
                # position onward without discarding the
                # resolved scores before it.
                run_start = crossing_index
                while run_start > 0 and spans[run_start - 1] == span:
                    run_start -= 1
                run_end = crossing_index
                while run_end + 1 < len(spans) and spans[run_end + 1] == span:
                    run_end += 1
                run_entries = self._pending_logprobs_content[run_start : run_end + 1]
                infos = [
                    self._joint_span_entries.get(id(entry)) for entry in run_entries
                ]
                if any(info is not None for info in infos):
                    kept_by_group: dict[int, int | None] = {}
                    for offset, info in enumerate(infos):
                        if info is not None:
                            group_key = id(info[0])
                            if group_key not in kept_by_group:
                                kept_by_group[group_key] = self._joint_span_kept_count(
                                    info[0], boundary
                                )
                            kept = kept_by_group[group_key]
                            if kept is not None and info[1] < kept:
                                continue
                        return (run_end - run_start - offset + 1) + (
                            len(spans) - run_end - 1
                        )
                    return len(spans) - run_end - 1
        count = 0
        index = len(spans) - 1
        while index >= 0:
            span = spans[index]
            if span is not None:
                if span[1] <= boundary:
                    break
                count += 1
                index -= 1
                continue
            group_end = index
            while index >= 0 and spans[index] is None:
                index -= 1
            group_start = index + 1
            group_size = group_end - group_start + 1
            prev_span = spans[index] if index >= 0 else None
            prev_end = prev_span[1] if prev_span is not None else 0
            if boundary < prev_end:
                # The whole group follows the boundary; keep scanning
                # the known spans before it.
                count += group_size
                continue
            if group_end + 1 < len(spans):
                next_span = spans[group_end + 1]
                assert next_span is not None
                next_start = next_span[0]
            else:
                next_start = self._display_text_len + len(self._guided_framing_pending)
            if boundary >= next_start:
                break
            # The boundary falls inside the group's display region.
            # Entries before the group end at or before it and are
            # kept, so only the group itself is in question.
            region_text_len = next_start - boundary
            if (
                group_end == len(spans) - 1
                and (self._guided_framing_pending or self._pending_decode_ids)
            ) or region_text_len > len(suppressed_text):
                # Part of the group's text is not displayed yet (held
                # byte sequence or possible split marker), so it all
                # follows the boundary.
                return max(count + group_size, crossing_count)
            if group_size * max(1, region_text_len) > 262144:
                return max(count + group_size, crossing_count)
            return max(
                count
                + self._trailing_logprobs_count(
                    suppressed_text[:region_text_len], group_start, group_end + 1
                ),
                crossing_count,
            )
        return max(count, crossing_count)

    def _cluster_cumulative(
        self,
        token_ids: list[int],
        cluster_start: int,
        cluster_end: int,
        context_ids: list[int],
        cache: dict[Any, Any] | None = None,
        context_free_fallback: bool = False,
        pieces: list[str] | None = None,
    ) -> tuple[list[int], str] | None:
        """Cumulative decoded lengths for a mismatched cluster, or ``None``.

        The tokens in ``[cluster_start, cluster_end)`` jointly
        produced some region of the decoded text (byte fallback,
        leading-space stripping, normalization). Decoding their
        prefixes in context recovers the boundary each token
        actually reached. The work is capped -- at most 32 tokens,
        an 8 KiB decoded delta, and a bounded decode context -- so a
        pathological tokenizer cannot make span assignment quadratic.
        Prefix decodes are shared through *cache* across candidate
        endpoints with the same start, so trying every endpoint of a
        cluster costs one decode per prefix, not one per
        (endpoint, prefix) pair.

        A prefix decode is not always a boundary in the cluster's
        final text: byte-fallback tokens for one character decode
        to one replacement character per byte until the last byte
        completes it, so completing the first of two consecutive
        emoji shrinks the decoded prefix from three replacement
        characters to the emoji. Rejecting that shrink spans both
        characters jointly, and a stop on the second then drops
        the first character's logprobs with it. The completed
        prefixes -- prefix decodes that survive verbatim at the
        start of the full cluster decode -- are the boundaries
        that separate consecutive fallback characters, and the
        tokens still inside a character share the end of the
        completed prefix that finishes it.

        A surviving prefix is not automatically completed, though:
        the first two bytes of a replacement character itself
        decode to two replacement characters, which survive
        verbatim when the cluster text really starts with two of
        them, yet that boundary is inside the first character.
        So the boundaries are chosen as a segmentation of the
        cluster: between two completed boundaries, every
        intermediate prefix must still be inside the text being
        formed -- the completed text so far plus a replacement
        tail, or text that merges into the completed prefix
        (a base character awaiting its combining mark) -- and
        never text that has already passed the next boundary or
        fallen behind the last one. The segmentation with the
        most boundaries wins, so a character completed inside
        the cluster is separated whenever the prefixes prove it,
        and a cluster with no such segmentation still rejects
        and falls back to a joint span.
        """
        if cluster_end - cluster_start > 32:
            return None
        if cache is None:
            cache = {}
        prefixes: list[str] = []
        for count in range(1, cluster_end - cluster_start + 1):
            prefix = self._prefix_delta(
                token_ids,
                cluster_start,
                count,
                context_ids,
                cache,
                context_free_fallback,
            )
            if prefix is None or len(prefix) > 8192:
                return None
            prefixes.append(prefix)
        if not prefixes:
            return [], ""
        delta = prefixes[-1]

        # Per-prefix scalars the segmentation checks need, computed
        # once so a cluster of long pieces does not re-compare the
        # decoded text for every candidate boundary pair: each
        # prefix's length, how much of it survives at delta's start
        # (their common prefix, by binary search), and its length
        # without a trailing replacement tail.
        lengths: list[int] = []
        common: list[int] = []
        core_lengths: list[int] = []
        for prefix in prefixes:
            lengths.append(len(prefix))
            low, high = 0, min(len(prefix), len(delta))
            while low < high:
                mid = (low + high + 1) // 2
                if prefix[:mid] == delta[:mid]:
                    low = mid
                else:
                    high = mid - 1
            common.append(low)
            core_lengths.append(len(prefix.rstrip("\ufffd")))

        # Candidate completed boundaries: (tokens consumed, boundary
        # in delta) for each prefix that survives at delta's start,
        # plus the empty start. The full cluster is always one.
        # An empty prefix is not a completed boundary: whole-run
        # replacement can make the first byte decode to nothing
        # over the context, and segmenting there would span that
        # byte empty at the boundary before the character it
        # forms, keeping its score when a stop suppresses it.
        states = [(0, 0)] + [
            (index + 1, lengths[index])
            for index in range(len(prefixes))
            if lengths[index] and common[index] == lengths[index]
        ]

        def intermediate_ok(index: int, base: int, end: int) -> bool:
            """Whether prefix *index* is still inside ``(base, end]``."""
            if common[index] < base and not (
                core_lengths[index] < lengths[index]
                and lengths[index] - core_lengths[index] <= 3
                and core_lengths[index] < end
            ):
                # Already behind the last completed boundary with
                # no incomplete byte tail to explain it: that
                # boundary was not completed, or text was deleted.
                # A replacement tail may sit behind the boundary
                # (whole-run decoding hid the completed text).
                return False
            if lengths[index] == base:
                return True
            if (
                core_lengths[index] < lengths[index]
                and core_lengths[index] < end
                and common[index] >= core_lengths[index]
                and (
                    base <= core_lengths[index]
                    or lengths[index] - core_lengths[index] <= 3
                )
            ):
                # Completed text plus an incomplete byte tail. The
                # core may sit behind the last completed boundary:
                # a whole-run byte decoder temporarily replaces
                # completed characters when the next one starts, so
                # the prefix of ``🙂`` + one byte is ``�`` (or
                # ``a�`` after ASCII), not ``🙂�``. An incomplete
                # UTF-8 tail is at most three bytes, which bounds
                # how much text that replacement can hide.
                return True
            if (
                common[index] >= end
                and lengths[index] - end <= 3
                and not prefixes[index][end:].strip("\ufffd")
            ):
                # Completed text plus a replacement overshoot: a
                # split replacement character spells two of them
                # standalone, so its prefix passes the boundary it
                # completes with the next token.
                return True
            # Text merging into the completed prefix: it diverges
            # from delta before *end* (a base character awaiting a
            # combining mark, a stripped space), rather than
            # already containing the completed text or being a
            # completed prefix of it in its own right.
            return common[index] < end and common[index] < lengths[index]

        def transition_ends(
            start: int, base: int, stop: int, end: int
        ) -> tuple[int, ...]:
            """Cumulative end for each token in one segmentation group.

            Most tokens share the group's completed end, but a
            token that completes a character and also carries the
            next one (a completion byte plus ``X``) proves an
            earlier boundary for the byte tokens before it: they
            end at the character they formed, not at the straddle
            token's end. A replacement tail likewise ends at the
            character it is forming, and merged text at the
            character it merges into.
            """
            ends: list[int] = []
            for index in range(start, stop):
                if (
                    index == stop - 1
                    and common[index] == lengths[index]
                    and lengths[index] >= end
                ):
                    # The group's last token decoded verbatim to
                    # this point: a token spelling two genuine
                    # replacement characters ends after both, not
                    # after the first character it is forming.
                    token_end = lengths[index]
                elif (
                    common[index] == lengths[index]
                    and lengths[index] > base
                    and pieces is not None
                    and pieces[cluster_start + index] == delta[base : lengths[index]]
                ):
                    # The token spells exactly the completed text
                    # since the boundary (two genuine replacement
                    # characters in one token), even though later
                    # tokens in the group form the next character.
                    token_end = lengths[index]
                elif end == base:
                    token_end = base
                elif lengths[index] == 0:
                    # The prefix decode added nothing over the
                    # context -- whole-run replacement hid the
                    # completed text this token is forming the next
                    # character after -- but the token still belongs
                    # to that character, not to the boundary before
                    # it. An empty span there would keep its score
                    # when a stop suppresses the character.
                    token_end = min(end, base + 1)
                elif (
                    core_lengths[index] < lengths[index]
                    and core_lengths[index] < end
                    and (
                        common[index] >= core_lengths[index]
                        or (
                            core_lengths[index]
                            and delta.find(prefixes[index][: core_lengths[index]], base)
                            >= 0
                        )
                    )
                ):
                    # The character being formed ends one past the
                    # completed core, or at the group's first
                    # character when whole-run replacement hid the
                    # completed text before it (core behind base).
                    # A displaced core (``foo`` after hidden ``��``)
                    # sits later in delta than its prefix length.
                    core = prefixes[index][: core_lengths[index]]
                    offset = delta.find(core, base) if core else -1
                    if offset >= 0 and common[index] < core_lengths[index]:
                        # The core can also occur again later in
                        # repeated text (cleanup pairs around a
                        # hidden byte character); the token still
                        # ends inside its own group, never past
                        # the group's completed boundary.
                        token_end = min(end, offset + core_lengths[index] + 1)
                    elif (
                        not core
                        and not common[index]
                        and base < end
                        and delta[base] != "\ufffd"
                        and index < stop - 1
                    ):
                        # The prefix is only a replacement tail, yet
                        # the group's first character is real text
                        # a later token cannot spell (a stripped
                        # space before a split character): this
                        # token carries that character and forms
                        # the next one.
                        token_end = end
                    else:
                        token_end = min(end, max(core_lengths[index] + 1, base + 1))
                else:
                    matched = min(common[index], end)
                    if matched >= end:
                        token_end = end
                    elif lengths[index] == matched:
                        token_end = matched if matched > base else base
                    elif matched == base:
                        token_end = base + 1
                    elif (
                        pieces is not None
                        and cluster_start + index + 1 < len(pieces)
                        and prefixes[index][matched:].isspace()
                        and pieces[cluster_start + index + 1].strip()
                        and delta.startswith(
                            pieces[cluster_start + index + 1].strip(), matched
                        )
                    ):
                        # Tokenizer cleanup deleted this token's
                        # trailing whitespace before the next token's
                        # text (a two-space token before a period
                        # decodes to ``" ."``: one space survives,
                        # the other is removed). The character at
                        # *matched* is the next token's, spelled by
                        # its piece, so this token ends where its
                        # surviving text does; extending one further
                        # assigns it the punctuation and a stop on
                        # that punctuation drops the score for the
                        # space the response retains. The next piece
                        # is compared without its own surrounding
                        # whitespace, which the same cleanup may
                        # delete before the token after it (``"; "``
                        # before a contraction). A byte token
                        # straddling into the next character is not
                        # this: its divergent suffix is a replacement
                        # tail, not whitespace, and it keeps the
                        # merged character below.
                        token_end = matched
                    else:
                        token_end = matched + 1
                if (
                    pieces is not None
                    and "\ufffd" in pieces[cluster_start + index]
                    and token_end <= base < end
                ):
                    # A byte token whose prefix decode sits on
                    # the group's base -- whole-run replacement
                    # hid the completed text before it, so its
                    # core matched nothing in the cluster text --
                    # is forming the character at the base, not
                    # ending empty there. An empty span at the
                    # boundary would keep its score when a stop
                    # suppresses that character.
                    token_end = base + 1
                if (
                    index == stop - 1
                    and index > start
                    and lengths[index] == lengths[index - 1] == end
                    and core_lengths[index] < lengths[index]
                    and pieces is not None
                    and "\ufffd" in pieces[cluster_start + index]
                ):
                    # No text growth over the previous token and a
                    # byte spelling: this token is forming the next
                    # character, which whole-run replacement hid
                    # behind the completed one, so it ends after
                    # that character, not at this boundary.
                    token_end = max(token_end, end + 1)
                ends.append(max(token_end, ends[-1] if ends else base))
            return tuple(ends)

        # Best segmentation from each state to the full cluster:
        # (boundaries, -sum of cumulative ends, cumulative ends).
        # Most boundaries separates the most completed characters;
        # the smallest ends break ties toward the earliest proven
        # boundary for each token.
        best: dict[int, tuple[int, int, tuple[int, ...]]] = {}
        goal = len(states) - 1
        best[goal] = (0, 0, ())
        for state_index in range(goal - 1, -1, -1):
            start, base = states[state_index]
            chosen: tuple[int, int, tuple[int, ...]] | None = None
            for next_index in range(state_index + 1, len(states)):
                if next_index not in best:
                    continue
                stop, end = states[next_index]
                if stop <= start or end < base:
                    continue
                if pieces is not None and any(
                    common[index] == lengths[index] >= end
                    and (
                        lengths[index] > end or 0 < lengths[index + 1] < lengths[index]
                    )
                    and any(
                        "\ufffd" in piece
                        for piece in pieces[
                            cluster_start + index + 1 : cluster_start + stop
                        ]
                    )
                    for index in range(start, stop - 1)
                ):
                    # A token already decoded verbatim to the
                    # group's end, so byte tokens after it are
                    # forming the next character (whole-run
                    # replacement hid it behind the completed
                    # text); segment at the verbatim token instead
                    # of spanning those bytes at this boundary.
                    continue
                if (
                    end == base
                    and pieces is not None
                    and lengths[stop - 1] == base
                    and (
                        stop == start + 1 or lengths[stop - 1] >= lengths[stop - 2] > 0
                    )
                    and all(
                        "\ufffd" in piece
                        for piece in pieces[
                            cluster_start + start : cluster_start + stop
                        ]
                    )
                ):
                    # A single byte token whose prefix decode sits
                    # on the last boundary is forming the next
                    # character (whole-run replacement hid it), not
                    # completing the previous one; segmenting here
                    # spans it empty at the boundary and keeps its
                    # score when a stop suppresses that character.
                    continue
                if end == base and stop != start + 1:
                    # A longer group returning to the same boundary
                    # is only the tail of a byte-fallback character
                    # whose first byte already claimed that boundary
                    # (its standalone replacement character matched
                    # the completed character): every intermediate
                    # prefix is the boundary text plus a replacement
                    # tail. Forming and deleting other text rejects.
                    if any(
                        common[index] < base or core_lengths[index] > base
                        for index in range(start, stop - 1)
                    ):
                        continue
                elif any(
                    not intermediate_ok(index, base, end)
                    for index in range(start, stop - 1)
                ):
                    continue
                boundaries, neg_sum, ends = best[next_index]
                group_ends = transition_ends(start, base, stop, end)
                if any(
                    end_offset < common[index]
                    or end_offset < base
                    or end_offset > end + (1 if index == stop - 1 else 0)
                    for index, end_offset in zip(
                        range(start, stop), group_ends, strict=True
                    )
                ):
                    # A token cannot end before text its own prefix
                    # decode already proves verbatim in the cluster
                    # text. A genuine replacement run before byte
                    # tokens can otherwise collapse every later
                    # token onto the run's boundary with an empty
                    # span there, keeping scores for characters a
                    # stop suppressed. Ends also stay inside the
                    # group (the last token may end one past it,
                    # forming the next character): an end behind
                    # the base makes spans run backwards across
                    # groups, and the first crossing span then
                    # drops scores whose text was retained.
                    # Rejecting the segmentation lets another one
                    # separate the cluster, or the caller spans it
                    # jointly.
                    continue
                candidate = (
                    boundaries + 1,
                    neg_sum - sum(group_ends),
                    group_ends + ends,
                )
                if chosen is None or candidate[:2] > chosen[:2]:
                    chosen = candidate
            if chosen is not None:
                best[state_index] = chosen
        if 0 not in best:
            return None
        return list(best[0][2]), delta

    def _find_cluster(
        self,
        token_ids: list[int],
        pieces: list[str],
        index: int,
        cursor: int,
        original_text: str,
        context_ids: list[int],
        cache: dict[Any, Any],
        prefer_speculative: bool = False,
    ) -> tuple[
        tuple[int, int, list[tuple[int, int]]] | None, tuple[int, int] | None, bool
    ]:
        """Resynchronization search for a mismatched cluster.

        Returns ``(chosen, joint_fallback, speculative)``: *chosen*
        is ``(cluster_end, region_end, spans)`` for the first
        endpoint whose contextual prefix decodes account for the
        region before an anchor occurrence, and *joint_fallback*
        is the first ``(cluster_end, region_end)`` with any anchor
        at all, for the caller to span jointly when nothing
        validates. *speculative* marks a genuine-replacement
        advance: its chunk decode matches the text, but a
        whole-run decoder hiding completed characters behind the
        next character's first byte matches the same way, so the
        advance is only proven once what follows resynchronizes.

        An endpoint whose anchor does not occur in the decoded text
        cannot resynchronize, so it is skipped without decoding:
        a batch of ``▁foo`` tokens after existing text builds
        anchors from standalone spellings (``foofoo...``) that never
        occur in ``" foo foo..."``, and decoding every prefix for
        each such rejected endpoint made an ordinary stop string
        that never matches cost ~200 tokenizer calls for 20 tokens.

        Byte-fallback clusters get a second resync proof that does
        not need an anchor: a prefix whose decode is a completed
        character (no replacement tail) matching the text at the
        cursor. Anchors built from byte pieces are replacement
        characters, which never occur in text the bytes completed,
        so a joined batch of nine byte-fallback emoji had no anchor
        inside the 32-token window at all and the whole remainder
        took one joint span, dropping every visible score when a
        stop landed on the last emoji. Advancing at each completed
        character keeps the window a per-character bound instead
        of a per-run one. The scan only runs while prefix decodes
        are still forming that character (a replacement tail over
        a core that matches the text), so a cluster that diverges
        for other reasons stops paying for prefix decodes and the
        anchor search proceeds as before.
        """
        chosen: tuple[int, int, list[tuple[int, int]]] | None = None
        joint_fallback: tuple[int, int] | None = None
        speculative = False
        speculative_candidate: tuple[int, int, list[tuple[int, int]]] | None = None
        max_cluster_end = min(len(token_ids), index + 32)
        byte_cluster = any("\ufffd" in piece for piece in pieces[index:max_cluster_end])
        completed_scan = byte_cluster

        # Match at the cursor offset instead of slicing out the
        # remaining text: a long scored byte run reconstructs one
        # cluster per character, so copying the remainder for each
        # cluster made the streaming path quadratic in the batch.
        def remaining_startswith(text: str) -> bool:
            return original_text.startswith(text, cursor)

        def stripped_remaining_startswith(text: str) -> bool:
            # ``original_text[cursor:].lstrip("\ufffd").startswith``
            # without the copies. The stripped offset is memoized
            # in the span-assignment cache (one original text per
            # assignment), filling every offset it scans past, so
            # a genuine replacement run is scanned once overall
            # rather than once per cluster.
            offsets = cache.setdefault("replacement_stripped_offsets", {})
            position = cursor
            while position not in offsets:
                if (
                    position >= len(original_text)
                    or original_text[position] != "\ufffd"
                ):
                    offsets[position] = position
                    break
                position += 1
            stripped = offsets[position]
            for scanned in range(cursor, position):
                offsets[scanned] = stripped
            return original_text.startswith(text, stripped)

        def spans_for(cluster_end: int, cumulative: list[int]) -> list[tuple[int, int]]:
            spans = []
            span_start = cursor
            for end_offset in cumulative:
                spans.append((span_start, cursor + end_offset))
                span_start = cursor + end_offset
            return spans

        for cluster_end in range(index + 1, max_cluster_end + 1):
            if completed_scan:
                delta = self._prefix_delta(
                    token_ids,
                    index,
                    cluster_end - index,
                    context_ids,
                    cache,
                    byte_cluster,
                )
                if delta is None or len(delta) > 8192:
                    completed_scan = False
                elif delta and not delta.endswith("\ufffd"):
                    if remaining_startswith(delta):
                        cluster_decode = self._cluster_cumulative(
                            token_ids,
                            index,
                            cluster_end,
                            context_ids,
                            cache,
                            byte_cluster,
                            pieces,
                        )
                        if cluster_decode is not None:
                            cumulative, cluster_delta = cluster_decode
                            if cluster_delta == delta:
                                chosen = (
                                    cluster_end,
                                    cursor + len(delta),
                                    spans_for(cluster_end, cumulative),
                                )
                                break
                    else:
                        completed_scan = False
                elif (
                    delta
                    and remaining_startswith(delta)
                    and len(delta) < cluster_end - index
                ):
                    # A replacement-ending decode shorter than its
                    # token count that matches the text is a genuine
                    # replacement character completed inside the
                    # cluster (its tail shrank into it, or it is the
                    # whole decode), not an incomplete tail: an
                    # incomplete character's tail cannot match the
                    # completed text. Advance here rather than
                    # scanning the whole window for a clean character
                    # that may never come in a genuine run.
                    previous = (
                        self._prefix_delta(
                            token_ids,
                            index,
                            cluster_end - index - 1,
                            context_ids,
                            cache,
                            byte_cluster,
                        )
                        if cluster_end > index + 1
                        else ""
                    )
                    if (
                        previous
                        and len(previous) >= len(delta)
                        and (len(previous) > len(delta) or len(delta) == 1)
                        and cluster_end - index <= 4 * len(delta)
                        and not any(
                            len(piece) > 1 and piece == previous
                            for piece in pieces[index:cluster_end]
                        )
                    ):
                        # The token-count bound and the verbatim-piece
                        # check reject a whole-run decoder replacing
                        # already-completed replacement characters
                        # when the next character starts: that shrink
                        # is not a genuine character completing.
                        cluster_decode = self._cluster_cumulative(
                            token_ids,
                            index,
                            cluster_end,
                            context_ids,
                            cache,
                            byte_cluster,
                            pieces,
                        )
                        if cluster_decode is not None:
                            cumulative, cluster_delta = cluster_decode
                            if cluster_delta == delta:
                                if speculative_candidate is None:
                                    speculative_candidate = (
                                        cluster_end,
                                        cursor + len(delta),
                                        spans_for(cluster_end, cumulative),
                                    )
                                if prefer_speculative:
                                    # Already advancing through a
                                    # genuine replacement run chunk by
                                    # chunk, so this first validated
                                    # candidate is the one returned
                                    # below regardless of what a larger
                                    # cluster would prove. Searching the
                                    # rest of the window anyway cost
                                    # dozens of prefix decodes and
                                    # segmentation attempts per
                                    # character in the interior of a
                                    # long run, on the synchronous
                                    # streaming path.
                                    return (
                                        speculative_candidate,
                                        joint_fallback,
                                        True,
                                    )
                                # Otherwise do not break: a larger
                                # cluster may resynchronize cleanly
                                # (the next character completing
                                # proves where this chunk really
                                # ended), which also refutes a
                                # whole-run decoder hiding completed
                                # characters behind the next
                                # character's first byte.
                elif delta:
                    # Still forming only while the decode is a core
                    # matching the text plus an incomplete byte
                    # tail. A whole-run decoder's tail replaces the
                    # completed characters, so its core is just the
                    # text before the run (often empty); that still
                    # prefixes the remaining text.
                    core = delta.rstrip("\ufffd")
                    if len(delta) - len(core) > 3 or not (
                        remaining_startswith(core)
                        or stripped_remaining_startswith(core)
                    ):
                        # The lstrip reading is whole-run replacement
                        # hiding completed replacement characters
                        # before the core (``��foo`` + one byte
                        # decodes ``foo�``).
                        completed_scan = False
                # An empty delta is still forming; keep scanning.
            if cluster_end == len(token_ids):
                candidates = [len(original_text)]
            else:
                anchor = ""
                for anchor_piece in pieces[cluster_end : cluster_end + 8]:
                    anchor += anchor_piece
                    if len(anchor) >= 16:
                        break
                if not anchor or "\ufffd" in anchor:
                    # Byte pieces spell replacement characters
                    # standalone, but jointly they form the completed
                    # characters, so an anchor containing one does
                    # not prove resynchronization -- in a genuine
                    # replacement-character run it occurs overlapping
                    # the cluster's own text and would end the
                    # cluster after a single byte.
                    continue
                candidates = []
                search_from = cursor
                search_limit = min(len(original_text), cursor + 8192)
                while len(candidates) < 128:
                    found = original_text.find(anchor, search_from, search_limit)
                    if found < 0:
                        break
                    candidates.append(found)
                    search_from = found + 1
            if not candidates:
                continue
            if joint_fallback is None:
                joint_fallback = (cluster_end, candidates[0])
            cluster_decode = self._cluster_cumulative(
                token_ids,
                index,
                cluster_end,
                context_ids,
                cache,
                byte_cluster,
                pieces,
            )
            if cluster_decode is None:
                continue
            cumulative, delta = cluster_decode
            # The cluster's own decode must account for the region
            # text. An empty delta means the cluster contributed
            # nothing and the region belongs to the following tokens
            # (an anchor piece matching after a stripped leading
            # space is not a resync point). A delta shorter than the
            # region leaves a gap (the next token's leading space)
            # for the following tokens to claim.
            if not delta:
                if cursor in candidates:
                    chosen = (
                        cluster_end,
                        cursor,
                        [(cursor, cursor)] * (cluster_end - index),
                    )
                continue
            if original_text[cursor : cursor + len(delta)] != delta:
                continue
            for region_end in candidates:
                if region_end - cursor < len(delta):
                    continue
                # Resume scanning where the delta ended, not at the
                # anchor, so the gap is claimed by the following
                # tokens.
                chosen = (
                    cluster_end,
                    cursor + len(delta),
                    spans_for(cluster_end, cumulative),
                )
                break
            if chosen is not None:
                break
        if (
            chosen is None
            and joint_fallback is None
            and speculative_candidate is None
            and byte_cluster
        ):
            # No anchor and no clean completed character inside the
            # window: a long run of genuine replacement characters
            # (each spelled by its own byte ids) ends every prefix
            # decode in a replacement tail, so the completed scan
            # never fires. A prefix decode that matches the text
            # verbatim still proves those tokens formed exactly
            # that text -- an incomplete character's tail cannot
            # match completed text -- so advance by such a chunk
            # and let the next cluster take the rest of the run.
            # Prefer the largest chunk ending at a completion: the
            # prefix before its last token decoded longer than the
            # chunk (a replacement tail shrinking into the completed
            # character), which proves the chunk ends on a character
            # boundary. A verbatim chunk ending mid-character also
            # matches genuine replacement text -- one byte into the
            # eleventh genuine character decodes to eleven of them
            # -- and advancing there strands the remaining bytes.
            # Without a completion shrink (a character spelled by
            # combined byte tokens), take the first chunk whose
            # decode is shorter than its token count.
            endpoints = list(range(max_cluster_end, index, -1)) + list(
                range(index + 1, max_cluster_end + 1)
            )
            for position, cluster_end in enumerate(endpoints):
                delta = self._prefix_delta(
                    token_ids,
                    index,
                    cluster_end - index,
                    context_ids,
                    cache,
                    byte_cluster,
                )
                if not delta or len(delta) > 8192 or not remaining_startswith(delta):
                    continue
                if cluster_end - index > 4 * len(delta):
                    # More tokens than byte-fallback spelling of
                    # the chunk text can explain: a whole-run
                    # decoder hiding completed characters behind
                    # the next character's first byte also matches
                    # verbatim (``��`` + ``�`` + one byte decodes
                    # to a single ``�``), and advancing there
                    # strands that byte with an empty span at the
                    # run's boundary, keeping its score when a
                    # stop suppresses its character.
                    continue
                if position < len(endpoints) // 2:
                    previous = (
                        self._prefix_delta(
                            token_ids,
                            index,
                            cluster_end - index - 1,
                            context_ids,
                            cache,
                            byte_cluster,
                        )
                        if cluster_end > index + 1
                        else ""
                    )
                    if previous is None or not 1 <= len(previous) - len(delta) <= 3:
                        continue
                    if any(
                        len(piece) > 1 and piece == previous
                        for piece in pieces[index:cluster_end]
                    ):
                        # Same whole-run hiding as the token-count
                        # bound above, within it: the previous
                        # decode is one token's verbatim spelling,
                        # so the shrink is that token's text being
                        # hidden, not a character completing.
                        continue
                elif len(delta) >= cluster_end - index:
                    continue
                else:
                    previous = (
                        self._prefix_delta(
                            token_ids,
                            index,
                            cluster_end - index - 1,
                            context_ids,
                            cache,
                            byte_cluster,
                        )
                        if cluster_end > index + 1
                        else ""
                    )
                    if not previous or len(previous) < len(delta):
                        continue
                    if any(
                        len(piece) > 1 and piece == previous
                        for piece in pieces[index:cluster_end]
                    ):
                        continue
                cluster_decode = self._cluster_cumulative(
                    token_ids,
                    index,
                    cluster_end,
                    context_ids,
                    cache,
                    byte_cluster,
                    pieces,
                )
                if cluster_decode is None:
                    continue
                cumulative, cluster_delta = cluster_decode
                if cluster_delta != delta:
                    continue
                chosen = (
                    cluster_end,
                    cursor + len(delta),
                    spans_for(cluster_end, cumulative),
                )
                speculative = True
                break
        if prefer_speculative and speculative_candidate is not None:
            # Already advancing through a genuine replacement
            # run chunk by chunk: a larger validated cluster
            # spanning the rest of the run segments it by token
            # rather than by character, so keep advancing.
            chosen = speculative_candidate
            speculative = True
        elif chosen is None and speculative_candidate is not None:
            if (
                prefer_speculative
                or joint_fallback is None
                or joint_fallback[0] - index > 32
            ):
                # No validated resynchronization in the window and
                # no joint span small enough to prefer: a long
                # genuine replacement run advances chunk by chunk
                # this way. A joint span within the window is
                # safer than a speculative advance it refutes.
                chosen = speculative_candidate
                speculative = True
        return chosen, joint_fallback, speculative

    def _exact_piece_end(
        self,
        token_ids: list[int],
        index: int,
        piece: str,
        cursor: int,
        original_text: str,
        context_ids: list[int],
        cache: dict[Any, Any],
    ) -> int | None:
        """End offset if *piece*'s contextual span is exact, else ``None``.

        A standalone spelling that matches at the cursor is not
        always the token's whole contribution: a double-space token
        spells one space standalone (the decoder strips one leading
        space) yet contributes both spaces after existing text, so
        the prefix match ends its span after the first space and a
        stop on ``" X"`` keeps its logprob even though the token
        contributed the suppressed second space. Whitespace-leading
        spellings, and spellings that match only with a leading
        space the standalone form hides (``▁foo``), are therefore
        verified against the token's contextual form before the
        match is accepted as an exact span. Byte-fallback and
        combining spellings, whose contextual contribution can merge
        with neighbouring text, are verified by decoding the token
        in context directly.
        """
        if "\ufffd" in piece and index + 1 < len(token_ids):
            next_spelling, _ = self._token_spelling(token_ids[index + 1])
            if "\ufffd" in next_spelling:
                # A replacement-character spelling matching the text
                # does not prove this token contributed the whole
                # character: it may be the first byte of a genuine
                # replacement character (or of the next character),
                # with the following byte tokens completing it.
                # Cluster decoding separates those spans; accepting
                # the exact match strands the remaining bytes in a
                # cluster that starts mid-character.
                return None
        matches = original_text.startswith(piece, cursor)
        spaced = original_text.startswith(" " + piece, cursor)
        first = ord(piece[0])
        suspicious = (
            piece[0].isspace()
            or piece[-1].isspace()
            or "\ufffd" in piece
            or first == 0x200D
            or 0x0300 <= first <= 0x036F
            or 0x1AB0 <= first <= 0x1AFF
            or 0x1DC0 <= first <= 0x1DFF
            or 0x20D0 <= first <= 0x20FF
            or 0xFE00 <= first <= 0xFE2F
        )
        if matches and not suspicious:
            return cursor + len(piece)
        if not matches and not spaced:
            return None
        if piece[0].isspace() or spaced:
            prefix = self._contextual_leading_prefix(token_ids[index], piece)
            if prefix is not None:
                if prefix and (context_ids or index):
                    # After existing text the token contributes the
                    # space its standalone spelling hides; at the
                    # very start of the sequence the decoder strips
                    # it, and the standalone spelling is exact.
                    return cursor + len(piece) + 1 if spaced else None
                return cursor + len(piece) if matches else None
        delta = self._prefix_delta(token_ids, index, 1, context_ids, cache)
        if delta is not None and original_text.startswith(delta, cursor):
            if (context_ids or index) and delta in (piece, " " + piece):
                # The probe was ambiguous, but the contextual form
                # is now verified; remember it so later occurrences
                # of this token do not each pay for a context decode.
                with self._skipped_token_spellings_lock:
                    self._contextual_prefixes[
                        (token_ids[index], self._skip_special_tokens)
                    ] = ("" if delta == piece else " ")
            return cursor + len(delta)
        return None

    def _empty_piece_end(
        self,
        token_ids: list[int],
        index: int,
        pieces: list[str],
        cursor: int,
        original_text: str,
        context_ids: list[int],
        cache: dict[Any, Any],
    ) -> int | None:
        """End offset for an empty standalone spelling, else ``None``.

        An empty spelling is not always an empty contribution: a
        single-space token spells ``""`` standalone (the decoder
        strips its only space) but contributes that space after
        existing text. Giving it an empty span when the next piece
        happens to match at the cursor -- the next token also starts
        with a space -- keeps its logprob when a stop suppresses
        the space it contributed. Verify the contextual form like
        any other whitespace spelling before accepting the empty
        span; ``None`` sends the token through cluster decoding.
        """
        if cursor == len(original_text):
            return cursor
        if original_text[cursor] == " " and (context_ids or index):
            prefix = self._contextual_leading_prefix(token_ids[index], "")
            if prefix == " ":
                return cursor + 1
            if prefix is None:
                delta = self._prefix_delta(token_ids, index, 1, context_ids, cache)
                if delta and original_text.startswith(delta, cursor):
                    if delta == " ":
                        with self._skipped_token_spellings_lock:
                            self._contextual_prefixes[
                                (token_ids[index], self._skip_special_tokens)
                            ] = " "
                    return cursor + len(delta)
                if delta != "":
                    return None
        if (
            index + 1 < len(pieces)
            and pieces[index + 1]
            and original_text.startswith(pieces[index + 1], cursor)
        ):
            return cursor
        return None

    def _token_text_ranges(
        self,
        token_ids: list[int],
        original_text: str,
        source_ends: list[int] | None,
        context_ids: list[int],
    ) -> list[tuple[int, int]]:
        """Each token's range in *original_text*.

        Standalone spellings are verified against the actual decoded
        text, not just its length: a tokenizer that strips a leading
        space standalone and fuses a byte-fallback character can make
        the lengths add up while every boundary is shifted, and spans
        inferred from those lengths keep a logprob whose text the
        stop suppressed.

        Tokens whose piece matches at the cursor keep exact ranges,
        once spellings that can hide part of their contextual
        contribution (a stripped leading space, a byte-fallback
        replacement character) have been verified in context; see
        _exact_piece_end. Where a piece does not match, the
        mismatched tokens form a cluster that resynchronizes at the
        next token whose piece matches again; the cluster's spans
        come from prefix decoding
        in context, or jointly from its region when that does not
        validate, so a boundary inside the region trims or holds the
        whole cluster rather than guessing which token owned the
        suppressed text. Only the cluster loses exact boundaries:
        one byte-fallback character at the end of a long run does
        not discard the whole segment's spans, and clusters on
        either side of an exact run are handled independently.
        """
        pieces = []
        display_omitted = []
        for token_id in token_ids:
            spelling, skipped = self._token_spelling(token_id)
            omitted = skipped and self._skip_special_tokens and source_ends is None
            display_omitted.append(omitted)
            pieces.append("" if omitted else spelling)
        ranges: list[tuple[int, int]] = []
        cache: dict[Any, Any] = {}
        index = 0
        cursor = 0
        # Cluster searches that already failed at a given position,
        # and a cap on backtracking searches, so a tokenizer whose
        # clusters never validate cannot make this loop quadratic.
        backtracked: set[tuple[int, int]] = set()
        backtracks = 0
        # A speculative genuine-replacement advance (see
        # _find_cluster) and where it started, until what follows
        # resynchronizes and proves it. If the next cluster cannot
        # validate, the advance was a whole-run decoder hiding
        # completed characters behind the next character's first
        # byte, and both spans merge into one joint span instead
        # of stranding that byte empty at the run's boundary.
        speculative_start: tuple[int, int] | None = None
        while index < len(token_ids):
            piece = pieces[index]
            if display_omitted[index]:
                # Skipped by display decoding: empty span at the
                # cursor, wherever the next token's text begins.
                ranges.append((cursor, cursor))
                index += 1
                continue
            if piece:
                exact_end = self._exact_piece_end(
                    token_ids, index, piece, cursor, original_text, context_ids, cache
                )
            else:
                exact_end = self._empty_piece_end(
                    token_ids, index, pieces, cursor, original_text, context_ids, cache
                )
            if exact_end is not None:
                ranges.append((cursor, exact_end))
                cursor = exact_end
                index += 1
                if piece.strip("\ufffd"):
                    speculative_start = None
                continue
            # Mismatched cluster starting at *index* / *cursor*.
            chosen, joint_fallback, speculative = self._find_cluster(
                token_ids,
                pieces,
                index,
                cursor,
                original_text,
                context_ids,
                cache,
                prefer_speculative=speculative_start is not None,
            )
            if chosen is None and (index, cursor) not in backtracked:
                # The cluster does not account for the text at the
                # cursor, which can mean the previous token's span
                # ended early -- its contextual contribution extends
                # into this region even though its standalone
                # spelling matched before it. Re-derive the last few
                # tokens as part of the cluster; only a validated
                # resynchronization replaces their ranges, so an
                # exact token before a genuinely inexact cluster
                # keeps its span.
                backtracked.add((index, cursor))
                for start in range(index - 1, max(-1, index - 5), -1):
                    if backtracks >= 8:
                        break
                    backtracks += 1
                    attempt, _, attempt_speculative = self._find_cluster(
                        token_ids,
                        pieces,
                        start,
                        ranges[start][0],
                        original_text,
                        context_ids,
                        cache,
                    )
                    if attempt is None:
                        continue
                    cluster_end, region_end, cluster_spans = attempt
                    if (
                        cluster_end == index
                        and region_end == cursor
                        and (cluster_spans == ranges[start:index])
                    ):
                        continue
                    if region_end <= cursor and cluster_end > index:
                        # Re-deriving earlier tokens must account for
                        # text past the cursor, not consume following
                        # tokens as empty spans over text already
                        # assigned.
                        continue
                    if cluster_end <= index and region_end <= cursor:
                        # No progress past the failed cluster: this
                        # is the same speculative advance that led
                        # here, not a resynchronization.
                        continue
                    start_cursor = ranges[start][0]
                    del ranges[start:]
                    chosen = attempt
                    speculative = attempt_speculative
                    index, cursor = start, start_cursor
                    break
            if chosen is None:
                if joint_fallback is not None:
                    cluster_end, region_end = joint_fallback
                else:
                    cluster_end, region_end = len(token_ids), len(original_text)
                if speculative_start is not None and speculative_start[0] < index:
                    # The speculative advance before this cluster
                    # was not proven: span it jointly with this
                    # cluster so no byte of the character it hid
                    # keeps an empty span at the run's boundary.
                    start, start_cursor = speculative_start
                    del ranges[start:]
                    chosen = (
                        cluster_end,
                        region_end,
                        [(start_cursor, region_end)] * (cluster_end - start),
                    )
                    index, cursor = start, start_cursor
                else:
                    chosen = (
                        cluster_end,
                        region_end,
                        [(cursor, region_end)] * (cluster_end - index),
                    )
                speculative = False
            cluster_end, region_end, cluster_spans = chosen
            if speculative:
                if speculative_start is None:
                    speculative_start = (index, cursor)
            elif cluster_end > index:
                speculative_start = None
            ranges.extend(cluster_spans)
            cursor = region_end
            index = cluster_end
        if cursor < len(original_text) and ranges:
            # Every token is assigned but text remains: some token
            # contributed more than its assigned span (a spelling
            # truncated in a way the exact-match checks cannot see,
            # absorbed by repeated text). Re-derive the trailing
            # tokens from their contextual prefix decodes, expanding
            # backwards until they account for the remaining text
            # exactly; one decode per candidate start bounds the
            # search, and only the successful start pays for its
            # prefix decodes, which the cache already holds.
            for start in range(len(token_ids) - 1, max(-1, len(token_ids) - 33), -1):
                if display_omitted[start]:
                    continue
                start_cursor = ranges[start][0]
                byte_cluster = any("\ufffd" in piece for piece in pieces[start:])
                delta = self._prefix_delta(
                    token_ids,
                    start,
                    len(token_ids) - start,
                    context_ids,
                    cache,
                    byte_cluster,
                )
                if (
                    delta is None
                    or len(delta) != len(original_text) - start_cursor
                    or not original_text.startswith(delta, start_cursor)
                ):
                    continue
                cluster_decode = self._cluster_cumulative(
                    token_ids,
                    start,
                    len(token_ids),
                    context_ids,
                    cache,
                    byte_cluster,
                    pieces,
                )
                if cluster_decode is None:
                    continue
                cumulative, _ = cluster_decode
                spans = []
                span_start = start_cursor
                for end_offset in cumulative:
                    spans.append((span_start, start_cursor + end_offset))
                    span_start = start_cursor + end_offset
                ranges[start:] = spans
                cursor = len(original_text)
                break
            if cursor < len(original_text):
                # Nothing validates: the remaining text belongs to
                # some assigned token, so extend the last
                # non-omitted span over it rather than leaving it
                # unowned, which would keep a logprob whose text a
                # stop in the remainder suppressed.
                for start in range(len(token_ids) - 1, -1, -1):
                    if not display_omitted[start]:
                        ranges[start] = (ranges[start][0], len(original_text))
                        break
        # Cluster segmentation can end a token one character past
        # its cluster's decoded text when whole-run replacement
        # hides the next character it is forming. That anticipatory
        # end is only meaningful while that character exists in
        # this text: at the end of a length-limited response the
        # incomplete bytes render as a single replacement
        # character (EF and EF BF both decode to one U+FFFD under
        # a lossy decoder), and a span past the text made the
        # terminal flush withhold the last byte's score as
        # unresolved framing even though no stop matched. Ranges
        # are offsets into this text, so clamp them to it; held
        # framing text is deferred separately in _assign_logprob_spans.
        text_len = len(original_text)
        return [(min(start, text_len), min(end, text_len)) for start, end in ranges]

    def _resolve_framing_pending_spans(
        self,
        source_ends: list[int],
        base: int,
        filtered_len: int,
        new_pending_start: int | None,
    ) -> None:
        """Correct anticipatory span ends now held framing text has
        been through the filter again.

        Deferred ranges are in this framing input's coordinates. A
        range that no longer overlaps the held suffix resolves to
        where its text landed in the filtered output (the removal
        point, if it was stripped as framing); a range still held
        keeps an anticipatory end past the filtered text and is
        rebased to the next input.
        """
        if not self._framing_pending_span_entries:
            return
        # Carry joint-span groups touching the hold through it:
        # their recorded source map ends where the held text
        # began, so a boundary inside the released text could
        # not be placed in the region and trimming dropped the
        # whole group. Extend each such group's map over this
        # segment's filtered text, in the group's source
        # coordinates, capped once it passes the region end
        # (source offsets increase per filtered character, so
        # the extension is bounded by the region length). A
        # group still held after this segment keeps its updated
        # held start for the next resolution.
        joint_infos: dict[int, tuple[Any, ...]] = {}
        for entry, _, _ in self._framing_pending_span_entries:
            joint = self._joint_span_entries.get(id(entry))
            if joint is not None and joint[0][9] is not None:
                joint_infos[id(joint[0][9])] = joint[0]
        for info in joint_infos.values():
            hold_state = info[9]
            pending_start = hold_state[0]
            if pending_start is None or hold_state[2]:
                continue
            extension = hold_state[1]
            if base != info[7] + len(info[6]) - 1 + len(extension):
                # Display text intervened that this map does not
                # cover; boundaries past the extension stay
                # unresolvable rather than misplaced.
                hold_state[0] = None
                continue
            region_end = info[8] + info[5] + len(info[4])
            for source_end in source_ends[1:]:
                extension.append(pending_start + source_end)
                if extension[-1] > region_end:
                    hold_state[2] = True
                    break
            hold_state[0] = (
                pending_start + new_pending_start
                if new_pending_start is not None and not hold_state[2]
                else None
            )
        index_by_id = {
            id(entry): index
            for index, entry in enumerate(self._pending_logprobs_content)
        }
        still_pending: list[tuple[dict[str, Any], int, int]] = []
        for entry, start, end in self._framing_pending_span_entries:
            index = index_by_id.get(id(entry))
            if index is None:
                continue
            span = self._pending_logprobs_spans[index]
            if span is None:
                continue
            if new_pending_start is None or end <= new_pending_start:
                resolved_end = base + bisect_right(source_ends, end) - 1
                self._pending_logprobs_spans[index] = (
                    span[0],
                    max(span[0], resolved_end),
                )
            else:
                self._pending_logprobs_spans[index] = (
                    span[0],
                    base + filtered_len + (end - new_pending_start),
                )
                still_pending.append(
                    (entry, start - new_pending_start, end - new_pending_start)
                )
        self._framing_pending_span_entries = still_pending

    def _assign_logprob_spans(
        self,
        token_ids: list[int],
        original_text: str,
        filtered_text: str,
        source_ends: list[int] | None,
        pending_len: int,
        base: int,
        token_positions: list[int],
        context_ids: list[int],
        framing_pending_len: int = 0,
    ) -> None:
        """Record each token's actual span in the filtered display text.

        *token_ids* decoded to *original_text*; framing filtering turned
        that into *filtered_text*, with *source_ends* mapping filtered
        lengths back to offsets in the framing input (which prepended
        *pending_len* held characters to *original_text*). A framing
        token stripped outside a JSON string gets an empty span at the
        position where it was removed; the same token inside a string
        keeps its full span, as does an ordinary token spelling the
        same marker -- which is exactly what spelling matching cannot
        tell apart.

        Text held as a possible framing marker split across deltas
        (*framing_pending_len* characters at the end of the framing
        input) is not in *filtered_text* yet. Tokens contributing to
        it get an anticipatory span end past the filtered text, so a
        stop or hold decision in this segment counts them as
        following the boundary, and the end is corrected when the
        held text resolves (see :meth:`_resolve_framing_pending_spans`).
        """
        if not self._stop_strings or not self._pending_logprobs_content:
            return
        if len(self._pending_logprobs_spans) != len(self._pending_logprobs_content):
            return
        if len(self._pending_logprobs_positions) != len(self._pending_logprobs_content):
            return
        ranges = self._token_text_ranges(
            token_ids, original_text, source_ends, context_ids
        )
        input_len = pending_len + len(original_text)
        pending_start = input_len - framing_pending_len if framing_pending_len else None
        spans: list[tuple[int, int]] = []
        deferred: dict[int, tuple[int, int]] = {}
        for token_index, (start, end) in enumerate(ranges):
            input_start = pending_len + start if source_ends is not None else start
            input_end = pending_len + end if source_ends is not None else end
            if source_ends is None:
                span = (base + start, base + end)
            else:
                span = (
                    base + bisect_right(source_ends, input_start) - 1,
                    base + bisect_right(source_ends, input_end) - 1,
                )
            if (
                pending_start is not None
                and input_end >= pending_start
                and (input_end > pending_start or start == end)
            ):
                # Anticipatory end past the filtered text; an
                # empty-piece token at the held suffix may own part
                # of it, so it is deferred whole.
                overlap = input_len - max(input_start, pending_start)
                if start == end:
                    overlap = framing_pending_len
                span = (span[0], base + len(filtered_text) + overlap)
                deferred[token_index] = (
                    input_start - pending_start,
                    input_end - pending_start,
                )
            spans.append(span)
        # Entries carry the generated-token position recorded when
        # they were queued, so a scored token held by incremental
        # decoding keeps its own span even when later unscored
        # frames repeat its id before the decode releases. Matching
        # by id from the end gave the first occurrence's scores the
        # second occurrence's span in mixed scored/unscored frames.
        # Token positions may have gaps where hidden stop ids
        # intervened, so they are passed explicitly rather than
        # derived from the segment start.
        assigned_entries: dict[int, dict[str, Any]] = {}
        if token_positions:
            index_by_position = {
                position: index for index, position in enumerate(token_positions)
            }
            # Positions are queued in generated order, so the
            # entries for this segment are one contiguous slice;
            # scanning every pending entry per segment would be
            # quadratic when scores are held across many frames.
            first_entry = bisect_right(
                self._pending_logprobs_positions, token_positions[0] - 1
            )
            for entry_index in range(
                first_entry, len(self._pending_logprobs_positions)
            ):
                position = self._pending_logprobs_positions[entry_index]
                if position > token_positions[-1]:
                    break
                token_index = index_by_position.get(position)
                if token_index is None:
                    continue
                if (
                    self._pending_logprobs_token_ids[entry_index]
                    != token_ids[token_index]
                ):
                    continue
                assigned_entries[token_index] = self._pending_logprobs_content[
                    entry_index
                ]
                if self._pending_logprobs_spans[entry_index] is None:
                    self._pending_logprobs_spans[entry_index] = spans[token_index]
                    if token_index in deferred:
                        # A deferred entry is only ever recorded
                        # together with setting the span, so an unset
                        # span proves this entry has none yet and
                        # appending cannot duplicate it. Rebuilding
                        # the list to deduplicate anyway made a
                        # scored batch whose joint span overlaps the
                        # framing hold -- every score deferred --
                        # quadratic in a synchronous flush.
                        entry = self._pending_logprobs_content[entry_index]
                        start, end = deferred[token_index]
                        self._framing_pending_span_entries.append((entry, start, end))
        # Remember joint fallback groups -- runs of tokens sharing
        # one non-empty range -- so a boundary inside the region
        # can resolve which of their scores it suppresses instead
        # of dropping the whole group on the shared span. A group
        # touching the framing hold is recorded too, with hold
        # state its source map can be extended through when the
        # held text resolves; skipping it left the group with
        # only the shared span, so a stop in the released text
        # dropped scores for text already returned.
        group_start = 0
        while group_start < len(ranges):
            group_end = group_start + 1
            while group_end < len(ranges) and ranges[group_end] == ranges[group_start]:
                group_end += 1
            range_start, range_end = ranges[group_start]
            if group_end - group_start >= 2 and range_start < range_end:
                hold_state = (
                    [pending_start, [], False]
                    if pending_start is not None
                    and source_ends is not None
                    and any(
                        token_index in deferred
                        for token_index in range(group_start, group_end)
                    )
                    else None
                )
                info = (
                    token_ids,
                    group_start,
                    group_end - group_start,
                    list(context_ids[-8:]),
                    original_text[range_start:range_end],
                    range_start,
                    source_ends,
                    base,
                    pending_len,
                    hold_state,
                )
                for token_index in range(group_start, group_end):
                    entry = assigned_entries.get(token_index)
                    if entry is not None:
                        self._joint_span_entries[id(entry)] = (
                            info,
                            token_index - group_start,
                        )
            group_start = group_end

    def _prune_framing_pending_entries(self) -> None:
        """Forget deferred framing and joint-span entries no longer pending."""
        if self._framing_pending_span_entries or self._joint_span_entries:
            remaining = {id(entry) for entry in self._pending_logprobs_content}
            self._framing_pending_span_entries = [
                item
                for item in self._framing_pending_span_entries
                if id(item[0]) in remaining
            ]
            self._joint_span_entries = {
                entry_id: info
                for entry_id, info in self._joint_span_entries.items()
                if entry_id in remaining
            }

    def _drop_trailing_logprobs(self, count: int) -> None:
        if count:
            del self._pending_logprobs_content[-count:]
            del self._pending_logprobs_token_ids[-count:]
            del self._pending_logprobs_spans[-count:]
            del self._pending_logprobs_positions[-count:]
            self._prune_framing_pending_entries()

    def _take_pending_logprobs(self) -> dict[str, Any] | None:
        if not self._pending_logprobs_content:
            return None

        pending_count = 0
        if self._pending_stop_text:
            boundary = self._display_text_len - len(self._pending_stop_text)
            pending_count = self._logprobs_after_offset(
                boundary, self._pending_stop_text
            )
        # Text held by the framing filter as a possible split marker
        # has not passed through stop matching yet, so the stop
        # matcher cannot hold its scores back: a tokenizer that
        # advertises a framing marker starting with "]" holds an
        # ordinary closing bracket at the end of a guided-JSON
        # batch, and with stop="]," the bracket's logprob would be
        # sent with the earlier content, only for the next batch's
        # comma to complete the stop and suppress the bracket after
        # its score was sent. Keep every entry from the first
        # unresolved framing score onward pending -- including any
        # score queued after it, such as a hidden stop token, whose
        # empty span at the display end would otherwise look
        # releasable -- until the framing filter passes the held
        # text through stop matching and the span resolves. A
        # local stop already found before the held text settles
        # it instead: trimming dropped every score the stop
        # suppresses, and the held text after it will never be
        # released, so holding the survivors for it would lose
        # scores for text already returned (a joint group
        # touching the hold defers every entry in it).
        unresolved_start: int | None = None
        if self._framing_pending_span_entries and not self._locally_finished:
            index_by_id = {
                id(entry): index
                for index, entry in enumerate(self._pending_logprobs_content)
            }
            for entry, _, _ in self._framing_pending_span_entries:
                index = index_by_id.get(id(entry))
                if index is not None and (
                    unresolved_start is None or index < unresolved_start
                ):
                    unresolved_start = index
        for index, span in enumerate(
            self._pending_logprobs_spans[: len(self._pending_logprobs_content)]
        ):
            if (
                not self._locally_finished
                and span is not None
                and span[1] > self._display_text_len
            ):
                # Anticipatory end past the filtered display text:
                # the same unresolved framing hold, seen from the
                # span side.
                if unresolved_start is None or index < unresolved_start:
                    unresolved_start = index
                break
        if unresolved_start is not None:
            pending_count = max(
                pending_count, len(self._pending_logprobs_content) - unresolved_start
            )
        if pending_count:
            content = self._pending_logprobs_content[:-pending_count]
            self._pending_logprobs_content = self._pending_logprobs_content[
                -pending_count:
            ]
            self._pending_logprobs_token_ids = self._pending_logprobs_token_ids[
                -pending_count:
            ]
            self._pending_logprobs_spans = self._pending_logprobs_spans[-pending_count:]
            self._pending_logprobs_positions = self._pending_logprobs_positions[
                -pending_count:
            ]
        else:
            content = self._pending_logprobs_content
            self._pending_logprobs_content = []
            self._pending_logprobs_token_ids = []
            self._pending_logprobs_spans = []
            self._pending_logprobs_positions = []
        self._prune_framing_pending_entries()
        if not content:
            return None
        return {"content": content, "refusal": None}

    @property
    def locally_finished(self) -> bool:
        return self._locally_finished

    @property
    def local_stop_reason(self) -> str | None:
        return self._local_stop_reason

    def post_stop_token_count(self) -> int:
        """Count the latest generated IDs that follow a local stop string.

        The token completing the stop is kept. The count spans IDs withheld by
        incremental decoding and is computed on demand by re-decoding them.
        """
        if self._local_stop_boundary is None:
            return 0
        (
            context_ids,
            decoded_ids,
            stop_text,
            hidden_count,
            resolved_kept,
        ) = self._local_stop_boundary
        kept = (
            resolved_kept
            if resolved_kept is not None
            else self._count_tokens_through(context_ids, decoded_ids, stop_text)
        )
        return len(decoded_ids) - kept + hidden_count

    @property
    def has_pending_stop_text(self) -> bool:
        return bool(self._pending_stop_text)

    @property
    def undecoded_token_count(self) -> int:
        """Count the latest generated IDs whose text is not resolved yet.

        IDs held by incremental decoding and IDs whose text the
        guided-framing filter is holding as a possible split marker
        both wait: a stop string found when that text is released
        can still drop the IDs after the stop-completing one, so
        they are not final. Zero for a request without stop strings.
        """
        if not self._stop_strings:
            return 0
        return len(self._pending_decode_ids) + len(self._guided_framing_pending_ids)

    def _matched_stop_string(self, stop_reason: Any) -> str | None:
        if isinstance(stop_reason, str):
            return stop_reason if stop_reason in self._stop_strings else None

        if isinstance(stop_reason, int) and not isinstance(stop_reason, bool):
            matched_ids = [stop_reason]
        elif (
            isinstance(stop_reason, list)
            and stop_reason
            and all(
                isinstance(token_id, int) and not isinstance(token_id, bool)
                for token_id in stop_reason
            )
        ):
            matched_ids = stop_reason
        else:
            return None

        matched = self.tokenizer.decode(matched_ids, skip_special_tokens=False)
        return matched if matched in self._stop_strings else None

    def _find_stop_string(
        self, text: str, stop_reason: Any, text_start_offset: int = 0
    ) -> tuple[int, str] | None:
        matched = self._matched_stop_string(stop_reason)
        candidates = self._stop_strings
        if matched is not None:
            candidates = {matched, *candidates}

        def first_index(stop: str) -> int:
            index = text.find(stop)
            # A match starting at a space cleanup would have
            # deleted across a framing gap is artificial (see
            # _track_cleanup_join_across_segments); the next
            # occurrence of the same stop still counts.
            while (
                index >= 0
                and text_start_offset + index in self._cleanup_suppressed_stop_offsets
            ):
                index = text.find(stop, index + 1)
            return index

        matches = (
            (index, stop != matched, -len(stop), stop)
            for stop in candidates
            if (index := first_index(stop)) >= 0
        )
        first = min(matches, default=None)
        return (first[0], first[3]) if first is not None else None

    def _update_framing_pending_ids(
        self,
        context_ids: list[int],
        held_ids: list[int],
        token_ids: list[int],
        original_text: str,
        pending_len: int,
        source_ends: list[int],
    ) -> None:
        """Recompute which IDs the framing hold still owns.

        Called after a framing strip that began with *pending_len*
        held characters or ended holding text. Candidates are the
        previously held IDs plus this segment's; a candidate stays
        held while its text range overlaps the new held suffix (an
        empty range at the suffix start may own part of it, so it
        stays whole). Ranges are recomputed only on segments that
        touch the hold, so ordinary guided batches pay nothing.
        """
        if not self._stop_strings:
            return
        previous_ids = self._guided_framing_pending_ids
        if not previous_ids and not self._guided_framing_pending:
            return
        current_ids = held_ids + token_ids
        ranges = self._token_text_ranges(
            current_ids, original_text, source_ends, context_ids
        )
        candidates = list(zip(previous_ids, self._guided_framing_pending_ranges)) + [
            (token_id, (pending_len + start, pending_len + end))
            for token_id, (start, end) in zip(current_ids, ranges)
        ]
        input_len = pending_len + len(original_text)
        pending_start = input_len - len(self._guided_framing_pending)
        remaining = (
            [
                (index, token_id, start, end)
                for index, (token_id, (start, end)) in enumerate(candidates)
                if end > pending_start or (start == end and end >= pending_start)
            ]
            if self._guided_framing_pending
            else []
        )
        if not remaining:
            self._guided_framing_pending_ids = []
            self._guided_framing_pending_ranges = []
            self._guided_framing_pending_context_ids = []
            self._guided_framing_pending_source_text = ""
            return
        first_index, _, first_start, _ = remaining[0]
        if previous_ids:
            base_context = self._guided_framing_pending_context_ids
            source_text = self._guided_framing_pending_source_text + original_text
            source_origin = self._guided_framing_pending_ranges[0][0]
        else:
            base_context = context_ids
            source_text = original_text
            source_origin = pending_len
        # Only the last few IDs before the hold can affect how its
        # text decodes (the same bound _prefix_delta uses for its
        # cluster context). Carrying every ID released since the
        # hold began made successive batches that each end in held
        # text -- ",[1]" releasing one bracket and holding the
        # next, or a stream of "]" holding the last two -- recopy
        # a context growing with the response: quadratic copying
        # for a one-character hold.
        #
        # The bound must land on a verified decode boundary,
        # though: eight IDs can start inside a UTF-8 sequence
        # ('[["éaaaaaa"]]' saved the continuation byte of é), and
        # re-decoding that invalid run at the terminal release
        # renders replacement characters where the original decode
        # had the held brackets, so a stop on the first bracket
        # counted both. A suffix is a boundary only if decoding it
        # with the held IDs extends its own decode by exactly the
        # held source text; prefer eight IDs, then shorter, then
        # longer (a split sequence can also need its lead byte
        # back), bounded so the search itself stays constant work
        # per segment however long the response runs.
        # Only the last 64 preceding IDs can be searched, so
        # slice them instead of copying every released ID of a
        # large batch that happens to end in held text.
        preceding = (
            base_context[-(64 - first_index) :] if first_index < 64 else []
        ) + [
            token_id
            for token_id, _ in candidates[max(0, first_index - 64) : first_index]
        ]
        held_ids = [token_id for _, token_id, _, _ in remaining]
        held_source_text = source_text[first_start - source_origin :]
        preferred = min(8, len(preceding))
        lengths = [preferred]
        lengths.extend(range(preferred - 1, -1, -1))
        lengths.extend(range(preferred + 1, min(len(preceding), 64) + 1))
        context = preceding[-preferred:] if preferred else []
        for length in lengths:
            candidate = preceding[-length:] if length else []
            try:
                candidate_text = self._decode_ids(candidate)
                extended_text = self._decode_ids(candidate + held_ids)
            except Exception:
                continue
            # The held IDs can also complete a character begun
            # before the hold (its last bytes carry empty ranges
            # at the held text), in which case decoding the
            # context alone renders that character as trailing
            # replacement characters and the extended decode
            # replaces them instead of appending after them.
            if held_source_text and extended_text.endswith(held_source_text):
                extended_prefix = extended_text[: -len(held_source_text)]
                if extended_prefix.startswith(candidate_text.rstrip("\ufffd")):
                    context = candidate
                    break
            elif extended_text == candidate_text + held_source_text:
                context = candidate
                break
        self._guided_framing_pending_context_ids = context
        self._guided_framing_pending_ids = held_ids
        self._guided_framing_pending_ranges = [
            (start - pending_start, end - pending_start)
            for _, _, start, end in remaining
        ]
        self._guided_framing_pending_source_text = held_source_text

    def _filter_stop_string_delta(
        self,
        text: str,
        finish_reason: str | None,
        stop_reason: Any,
        marker: str | None = None,
        text_start_offset: int | None = None,
    ) -> tuple[str, int | None, list[tuple[int | None, str]]]:
        """Apply request stop strings to *text*.

        Returns ``(text to emit, stop end, delimiters)``. The stop end is the
        matched stop string's end in *text* after a local stop, else ``None``.
        Each delimiter is ``(offset in the emitted text, delimiter)`` for a
        delimiter whose token id the emitted text carries. *marker* is the
        delimiter of the current segment (see :meth:`process_output`); when
        its text is held back as a possible stop-string prefix, the whole
        delimiter is held and released together with its identity, so the
        parser gate still flips on it. A delimiter whose text cannot be
        located is reported with offset ``None``. *text_start_offset* is
        the offset of the held text plus *text* in the filtered display
        stream, so a matched stop can trim logprobs by their actual
        token spans instead of by spelling.
        """
        held_text = self._pending_stop_text
        held_len = len(held_text)
        positions = list(self._pending_stop_markers)
        unlocated: list[tuple[int | None, str]] = []
        if marker is not None:
            # The segment's delimiter is its last token; text retained from an
            # incomplete byte sequence before it may spell the same delimiter.
            index = text.rfind(marker)
            if index >= 0:
                positions.append((held_len + index, marker))
            else:
                unlocated.append((None, marker))
        text = held_text + text
        self._pending_stop_text = ""
        self._pending_stop_markers = []

        match = self._find_stop_string(text, stop_reason, text_start_offset or 0)
        if match is not None:
            match_index, matched_stop_string = match
            retained_end = match_index
            if self._no_stop_trim or matched_stop_string in self._tool_close_literals:
                retained_end += len(matched_stop_string)
            if text_start_offset is not None:
                suppressed_count = self._logprobs_after_offset(
                    text_start_offset + retained_end, text[retained_end:]
                )
            else:
                suppressed_count = self._trailing_logprobs_count(text[retained_end:])
            self._drop_trailing_logprobs(suppressed_count)
            self._locally_finished = True
            self._local_stop_reason = matched_stop_string
            stop_end = match_index + len(matched_stop_string) - held_len
            released: list[tuple[int | None, str]] = [
                (off, m) for off, m in positions if off + len(m) <= retained_end
            ]
            return text[:retained_end], stop_end, released + unlocated

        if finish_reason or not text or not self._stop_strings:
            return text, None, [(off, m) for off, m in positions] + unlocated

        pending_len = trailing_stop_prefix_len(text, self._stop_strings)
        if pending_len:
            cut = len(text) - pending_len
            # Never split a delimiter between emitted and held text.
            for off, m in positions:
                if off < cut < off + len(m):
                    cut = off
            self._pending_stop_text = text[cut:]
            self._pending_stop_markers = [
                (off - cut, m) for off, m in positions if off >= cut
            ]
            released = [(off, m) for off, m in positions if off < cut]
            return text[:cut], None, released + unlocated
        return text, None, [(off, m) for off, m in positions] + unlocated

    def _parse_reasoning_delta(
        self, delta_text: str, finish_reason: str | None
    ) -> tuple[str | None, str]:
        assert self.reasoning_parser is not None

        pending = self._pending_guided_reasoning_parts
        if pending is None:
            if not delta_text:
                return None, ""
            reasoning_text, normal_text = self.reasoning_parser.parse_stream_chunk(
                delta_text
            )
            return reasoning_text or None, normal_text or ""

        if delta_text:
            pending.append(delta_text)
        buffered = "".join(pending)
        stripped = buffered.lstrip()

        detector = getattr(self.reasoning_parser, "detector", None)
        think_start = getattr(detector, "think_start_token", "")
        starts_reasoning = bool(think_start and stripped.startswith(think_start))
        could_be_partial_start = bool(
            stripped
            and think_start
            and len(stripped) < len(think_start)
            and think_start.startswith(stripped)
        )

        if not finish_reason and (
            not stripped
            or could_be_partial_start
            or (stripped[0] in "[{" and not starts_reasoning)
        ):
            return None, ""

        self._pending_guided_reasoning_parts = None
        if finish_reason and stripped and stripped[0] in "[{" and not starts_reasoning:
            # Accept only a complete bare JSON value. Substring recovery can
            # turn a tool-shaped array inside reasoning into an actual call.
            try:
                json.loads(buffered)
            except json.JSONDecodeError:
                pass
            else:
                return None, buffered
        reasoning_text, normal_text = self.reasoning_parser.parse_stream_chunk(buffered)
        return reasoning_text or None, normal_text or ""

    def process_output(
        self, engine_response: dict[str, Any]
    ) -> dict[str, Any] | list[dict[str, Any]] | None:
        """Process a single engine response chunk into an OpenAI SSE choice dict.

        Args:
            engine_response: Dict with ``token_ids`` and optional ``finish_reason``.

        Returns:
            OpenAI choice dict, ordered choices when a detector drains buffered
            events, or ``None`` if nothing is ready.
        """
        if self._locally_finished:
            return None

        raw_ids = engine_response.get("token_ids")
        token_ids = raw_ids if isinstance(raw_ids, list) else list(raw_ids or [])
        finish_reason = engine_response.get("finish_reason")
        if self._recipe_parser is not None and engine_response.get("aborted"):
            # Already streamed deltas stay visible; do not flush a partial call
            # or turn an engine cancellation into successful tool completion.
            self._recipe_pending_ids.clear()
            return {
                "index": 0,
                "delta": self._with_initial_role({}),
                "finish_reason": finish_reason,
                "logprobs": None,
            }
        stop_reason = engine_response.get("stop_reason")
        log_probs = engine_response.get("log_probs")
        top_logprobs = engine_response.get("top_logprobs")
        stop_terminated = engine_response.get(
            "stop_terminated", finish_reason == "stop"
        )
        generated_ids = token_ids
        if stop_terminated:
            token_ids = self._strip_matched_stop_token_ids(list(token_ids), stop_reason)
        hidden_ids = generated_ids[len(token_ids) :]

        if not self._marker_by_id or not any(
            t in self._marker_by_id for t in token_ids
        ):
            return self._process_segment(
                token_ids,
                log_probs,
                top_logprobs,
                finish_reason,
                stop_reason,
                None,
                generated_ids=generated_ids,
                trailing_ids=[],
                hidden_count=len(hidden_ids),
            )

        # Split the batch at delimiter token ids and run each piece through the
        # (stateful) text pipeline as if the engine had streamed it separately,
        # so the parser gate flips exactly where the model emitted the id.
        segments: list[tuple[list[int], str | None]] = []
        run: list[int] = []
        for token_id in token_ids:
            marker = self._marker_by_id.get(token_id)
            if marker is None:
                run.append(token_id)
                continue
            if run:
                segments.append((run, None))
                run = []
            segments.append(([token_id], marker))
        if run:
            segments.append((run, None))

        # Logprobs may score the retained ids only, or the hidden stop ids too;
        # the hidden ids belong to the last segment.
        scored_count = None
        if log_probs is not None and len(log_probs) in (
            len(token_ids),
            len(generated_ids),
        ):
            scored_count = len(log_probs)
        merged: dict[str, Any] | None = None
        glm_parts: list[tuple[str, list[tuple[int | None, str]]]] = []
        offset = 0
        for index, (ids, marker) in enumerate(segments):
            last = index == len(segments) - 1
            segment_generated = ids + hidden_ids if last else ids
            segment_log_probs = segment_top_logprobs = None
            if scored_count is not None:
                assert log_probs is not None
                scored = (
                    segment_generated if scored_count == len(generated_ids) else ids
                )
                segment_log_probs = log_probs[offset : offset + len(scored)]
                if top_logprobs is not None and len(top_logprobs) == scored_count:
                    segment_top_logprobs = top_logprobs[offset : offset + len(scored)]
            offset += len(ids)
            choice = self._process_segment(
                ids,
                segment_log_probs,
                segment_top_logprobs,
                finish_reason if last else None,
                stop_reason if last else None,
                marker,
                generated_ids=segment_generated,
                trailing_ids=token_ids[offset:],
                hidden_count=len(hidden_ids),
                glm_parts=glm_parts if self._glm_output is not None else None,
            )
            if self._glm_output is not None and (last or self._locally_finished):
                return choice
            assert not isinstance(choice, list)
            merged = self._merge_choices(merged, choice)
            if self._locally_finished:
                break
        return merged

    @staticmethod
    def _merge_choices(
        acc: dict[str, Any] | None, choice: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        if choice is None:
            return acc
        if acc is None:
            return choice
        delta = acc["delta"]
        for key in ("content", "reasoning_content"):
            if choice["delta"].get(key):
                delta[key] = (delta.get(key) or "") + choice["delta"][key]
        if choice["delta"].get("tool_calls"):
            # Only the finishing segment emits tool calls today; merge by
            # index anyway so a later segment can never drop an earlier one.
            by_index = {tc["index"]: tc for tc in delta.get("tool_calls") or []}
            for tc in choice["delta"]["tool_calls"]:
                prev = by_index.get(tc["index"])
                if prev is None:
                    by_index[tc["index"]] = tc
                    continue
                prev_fn, fn = prev["function"], tc["function"]
                prev_fn["name"] = fn.get("name") or prev_fn.get("name")
                prev_fn["arguments"] = (prev_fn.get("arguments") or "") + (
                    fn.get("arguments") or ""
                )
            delta["tool_calls"] = [by_index[i] for i in sorted(by_index)]
        acc["finish_reason"] = choice["finish_reason"]
        logprobs = choice.get("logprobs")
        if logprobs:
            if acc.get("logprobs"):
                acc["logprobs"]["content"].extend(logprobs["content"])
            else:
                acc["logprobs"] = logprobs
        return acc

    def _gate_tool_parser_text(
        self, normal_text: str, markers: list[str], finish_reason: str | None
    ) -> tuple[str, str]:
        """Return ``(text for the parser, text that bypasses it)``.

        *markers* are the delimiters whose token ids this text carries, in
        order; it is empty for ordinary text. The reasoning parser runs first,
        so a delimiter it kept as reasoning does not reach here as normal text
        and does not flip the gate.

        A call is held from its genuine opening id to its genuine closing id
        and released whole, so a delimiter the model spells out of sub-words
        inside the call cannot end it early or start another: such a call is
        returned as content instead of being parsed.
        """
        assert self._marker_strings is not None
        closing = self._marker_strings[1]
        present = [m for m in markers if m in normal_text]
        if present:
            self._call_pieces.append((normal_text, present))
            self._in_tool_call = present[-1] != closing
            if self._in_tool_call and not finish_reason:
                return "", ""
            return self._release_tool_call()
        if self._in_tool_call:
            if normal_text:
                self._call_pieces.append((normal_text, []))
            if finish_reason:
                return self._release_tool_call()
            return "", ""
        return "", normal_text

    def _gate_glm_tool_text(
        self, text: str, positions: list[tuple[int, str]], finish_reason: str | None
    ) -> list[tuple[str, str]]:
        pieces = self._split_at_markers(text, positions)
        return [
            self._gate_tool_parser_text(
                piece, markers, finish_reason if index == len(pieces) - 1 else None
            )
            for index, (piece, markers) in enumerate(pieces)
        ]

    def _parse_tool_call_chunk(self, text: str) -> tuple[str, list[ToolCallItem]]:
        """Stream-parse *text*; with the delimiter gate, *text* is a whole call.

        A released call ends at its closing delimiter id, so whitespace the
        parser emits after the last call is the separator before that
        delimiter, which SGLang 1.0 parsers return when they step through the
        whole chunk at once.
        """
        assert self.tool_call_parser is not None
        parse_segments = getattr(self.tool_call_parser, "parse_stream_segments", None)
        # SGLang 0.5.23 lacks parse_stream_segments. Remove the fallback when
        # min supported version is 1.0.0+.
        if not self._marker_by_id or parse_segments is None:
            return self.tool_call_parser.parse_stream_chunk(text)
        segments = parse_segments(text)
        if len(segments) > 1 and not segments[-1][1] and not segments[-1][0].strip():
            segments = segments[:-1]
        return (
            "".join(segment_text for segment_text, _ in segments),
            [call for _, calls in segments for call in calls],
        )

    def _release_tool_call(self) -> tuple[str, str]:
        """Hand the held call to the parser, or to content if any delimiter
        inside it was spelled from sub-words rather than emitted as its id."""
        assert self._marker_strings is not None
        pieces, self._call_pieces = self._call_pieces, []
        self._in_tool_call = False
        text = "".join(piece for piece, _ in pieces)
        spelled = False
        run = ""
        for piece, markers in pieces:
            if not markers:
                run += piece
                continue
            spelled = spelled or any(m in run for m in self._marker_strings)
            run = ""
            # A delimiter string may occur inside the other one; count what
            # the genuine delimiters themselves contribute.
            for m in self._marker_strings:
                if piece.count(m) != sum(g.count(m) for g in markers):
                    spelled = True
        spelled = spelled or any(m in run for m in self._marker_strings)
        if spelled:
            logger.warning(
                "Tool call contains a delimiter spelled from sub-words; "
                "returning it as content"
            )
            return "", text
        self._released_whole_call = True
        return text, ""

    def _process_segment(
        self,
        token_ids: list[int],
        log_probs: list[float] | None,
        top_logprobs: list[list[dict[str, Any]]] | None,
        finish_reason: str | None,
        stop_reason: Any,
        marker: str | None,
        *,
        generated_ids: list[int],
        trailing_ids: list[int],
        hidden_count: int,
        glm_parts: list[tuple[str, list[tuple[int | None, str]]]] | None = None,
    ) -> dict[str, Any] | list[dict[str, Any]] | None:
        """Run one run of token ids through the stateful text pipeline.

        *marker* is the delimiter whose single token id this segment is, or
        ``None`` for ordinary text; see :meth:`process_output`. *generated_ids*
        is *token_ids* plus, in the batch's last segment, the hidden stop ids
        that ended the batch. *trailing_ids* are the batch's retained ids after
        this segment and *hidden_count* its hidden stop ids: a local stop here
        reports both as following it.
        """
        context_ids = self._decode_context_ids
        held_ids = list(self._pending_decode_ids)
        held_positions = list(self._pending_decode_positions)
        segment_position = self._generated_token_count
        token_positions = list(
            range(segment_position, segment_position + len(token_ids))
        )
        # Hidden stop ids in generated_ids are generated tokens
        # too; reserving their positions keeps a queued stop
        # score from colliding with the next segment's first
        # token position.
        self._generated_token_count += len(token_ids) + max(
            0, len(generated_ids) - len(token_ids)
        )
        decode_attempted = (self._recipe_parser is None or self._stop_strings) and (
            token_ids or finish_reason is not None
        )
        decoded_text = (
            self._incremental_decode(
                token_ids, token_positions, flush=finish_reason is not None
            )
            if decode_attempted
            else ""
        )
        # Incremental decoding holds an incomplete byte sequence back;
        # only a completed decode gives the segment's tokens spans in
        # the display text.
        decoded_complete = decode_attempted and not self._pending_decode_ids
        # A hidden stop token is generated output: score it, but do not display it.
        stop_logprobs: list[dict[str, Any]] = []
        stop_logprob_ids: list[int] = []
        new_logprob_entries = 0
        if log_probs is not None:
            scored_ids = (
                generated_ids if len(log_probs) == len(generated_ids) else token_ids
            )
            openai_logprobs = self._build_openai_logprobs(
                log_probs, top_logprobs, scored_ids
            )
            if openai_logprobs is not None:
                content = openai_logprobs["content"]
                self._pending_logprobs_content.extend(content[: len(token_ids)])
                self._pending_logprobs_token_ids.extend(scored_ids[: len(token_ids)])
                new_logprob_entries = len(content[: len(token_ids)])
                self._pending_logprobs_spans.extend([None] * new_logprob_entries)
                self._pending_logprobs_positions.extend(
                    range(segment_position, segment_position + new_logprob_entries)
                )
                stop_logprobs = content[len(token_ids) :]
                stop_logprob_ids = scored_ids[len(token_ids) :]
        self._logprob_context_ids = (self._logprob_context_ids + token_ids)[-4:]
        # Guided-JSON framing is removed before stop matching, as the
        # token-level skipping did on the base revision: a stop string that
        # matches only inside a framing marker must not cut the marker
        # in half or finish the response. Filtering here also covers
        # the GLM branch below, which returns before _process_text.
        # The source-offset map retains original offsets for the local
        # stop boundary (usage) below and gives each token its actual
        # span in the filtered text for logprob trimming.
        framing_stripped = False
        framing_pending_text = ""
        framing_pre_state = (
            self._guided_framing_in_string,
            self._guided_framing_escaped,
        )
        gated_spellings: set[str] = set()
        ordinary_tail = ""
        original_decoded_text = decoded_text
        framing_pending_len = len(self._guided_framing_pending)
        # Snapshot the framing hold before this segment resolves it:
        # a stop found in the released text drops IDs from the
        # hold, so the stop boundary below must span them. The
        # lists are replaced, never mutated, when the hold updates,
        # so referencing them is a snapshot; copying them on every
        # segment recopied the hold even for batches that never
        # touch it.
        framing_held_ids = self._guided_framing_pending_ids
        framing_held_ranges = self._guided_framing_pending_ranges
        framing_held_context_ids = self._guided_framing_pending_context_ids
        framing_held_source_text = self._guided_framing_pending_source_text
        framing_held_source_origin = (
            self._guided_framing_pending_ranges[0][0]
            if self._guided_framing_pending_ranges
            else 0
        )
        framing_source_ends: list[int] | None = None
        if (
            self._strip_guided_framing_markers
            and self._recipe_parser is None
            and (decoded_text or finish_reason is not None)
        ):
            # Learn framing spellings from the ids in this segment (and
            # any held from the previous one) by the tokenizer's actual
            # skip behavior, so a skipped token missing from
            # all_special_tokens is still stripped outside JSON strings.
            # Every spelling is learned, including one ordinary text
            # could spell ("]]", "1", "true"): those are framing only
            # at the offset their special token generated (see
            # _strip_guided_framing_mapped), so learning them cannot
            # eat the same characters spelled by ordinary tokens.
            for token_id in held_ids + token_ids:
                spelling = self._skipped_token_spelling(token_id)
                if spelling:
                    self._guided_framing_discovered_markers.add(spelling)
                    self._guided_framing_unindexed_markers.add(spelling)
            # The trailing ordinary tokens' spellings, bounded
            # by the filter input they could account for: a
            # possible marker prefix spelled across several
            # ordinary tokens (``"`` then ``<x``) is no more a
            # split special token than one spelled by a single
            # token, and holding it kept the opening quote out
            # of the filter's string state for the next frame.
            # Spellings are already classified above, so this
            # reuses the cache instead of decoding again.
            ordinary_tail = ""
            if token_ids and decoded_text:
                tail_limit = framing_pending_len + len(decoded_text)
                tail_pieces: list[str] = []
                tail_len = 0
                for token_id in reversed(token_ids):
                    spelling, skipped = self._token_spelling(token_id)
                    if skipped:
                        break
                    tail_pieces.append(spelling)
                    tail_len += len(spelling)
                    if tail_len >= tail_limit:
                        break
                ordinary_tail = "".join(reversed(tail_pieces))[-tail_limit:]
            # A marker needing a verified offset (see
            # _strip_guided_framing_mapped) is framing only where
            # its special token generated it. That is rare, so
            # token ranges are computed only when such a token is
            # actually in the segment; the same spelling generated
            # by ordinary tokens in a segment without one is never
            # stripped.
            marker_offsets: frozenset[tuple[int, int, str]] = frozenset()
            # Update the marker index with this segment's
            # spellings first: whether a marker needs a verified
            # offset can depend on the other registered specials
            # it composes with, including a shorter one learned
            # in this very segment.
            gated_marker_spellings = self._guided_framing_index()[8]
            # Registered or not: an unlisted skipped token with an
            # ordinary spelling is identified by the same offset
            # check, where spelling alone could not be trusted.
            gated_spellings = {
                spelling
                for token_id in held_ids + token_ids
                if (spelling := self._skipped_token_spelling(token_id)) is not None
                and (
                    not spelling
                    or spelling in gated_marker_spellings
                    or self._needs_verified_marker_offset(spelling)
                    or self._has_contextual_contribution(token_id, spelling)
                )
            }
            if gated_spellings and decoded_complete:
                marker_offsets = self._framing_marker_offsets(
                    held_ids + token_ids,
                    original_decoded_text,
                    context_ids,
                    framing_pending_len,
                    gated_spellings,
                )
            framing_pending_text = self._guided_framing_pending
            framing_pre_state = (
                self._guided_framing_in_string,
                self._guided_framing_escaped,
            )
            decoded_text, framing_source_ends = self._strip_guided_framing_mapped(
                decoded_text,
                flush=finish_reason is not None,
                ordinary_tail=ordinary_tail,
                marker_offsets=marker_offsets,
            )
            if decoded_complete:
                # Cleanup ran before framing removal, so a space
                # the marker separated from following punctuation
                # survived into the filtered text; remove it only
                # where re-decoding without the framing ids proves
                # cleanup deletes it, before stop matching sees it.
                (
                    decoded_text,
                    framing_source_ends,
                ) = self._cleanup_deleted_space_across_framing(
                    token_ids=held_ids + token_ids,
                    original_text=original_decoded_text,
                    context_ids=context_ids,
                    pending_text=framing_pending_text,
                    filtered_text=decoded_text,
                    source_ends=framing_source_ends,
                    gated_spellings=gated_spellings,
                    ordinary_tail=ordinary_tail,
                    flush=finish_reason is not None,
                    pre_state=framing_pre_state,
                )
            framing_stripped = True
        display_base = self._display_text_len
        text_start_offset = display_base - len(self._pending_stop_text)
        if framing_stripped and framing_source_ends is not None:
            # Held framing text from the previous delta has now
            # resolved (or been held again); correct the anticipatory
            # span ends before this segment's stop matching.
            new_pending_start = (
                framing_pending_len
                + len(original_decoded_text)
                - len(self._guided_framing_pending)
                if self._guided_framing_pending
                else None
            )
            self._resolve_framing_pending_spans(
                framing_source_ends,
                display_base,
                len(decoded_text),
                new_pending_start,
            )
            if decoded_complete:
                self._update_framing_pending_ids(
                    context_ids,
                    held_ids,
                    token_ids,
                    original_decoded_text,
                    framing_pending_len,
                    framing_source_ends,
                )
        if decoded_complete:
            self._assign_logprob_spans(
                held_ids + token_ids,
                original_decoded_text,
                decoded_text,
                framing_source_ends,
                framing_pending_len if framing_stripped else 0,
                display_base,
                token_positions=held_positions + token_positions,
                context_ids=context_ids,
                framing_pending_len=(
                    len(self._guided_framing_pending) if framing_stripped else 0
                ),
            )
            self._display_text_len += len(decoded_text)
        if framing_stripped and decoded_complete and framing_source_ends is not None:
            self._track_cleanup_join_across_segments(
                token_ids=held_ids + token_ids,
                original_text=original_decoded_text,
                context_ids=context_ids,
                pending_text=framing_pending_text,
                filtered_text=decoded_text,
                source_ends=framing_source_ends,
                gated_spellings=gated_spellings,
                ordinary_tail=ordinary_tail,
                flush=finish_reason is not None,
                pre_state=framing_pre_state,
                display_base=display_base,
            )
        delta_text, stop_end, positions = self._filter_stop_string_delta(
            decoded_text,
            finish_reason,
            stop_reason,
            marker,
            text_start_offset=text_start_offset,
        )
        if stop_end is None:
            # Queued after stop-string suppression, which matches display text.
            # A hidden stop token displays nothing: empty span at the end.
            self._pending_logprobs_content.extend(stop_logprobs)
            self._pending_logprobs_token_ids.extend(stop_logprob_ids)
            self._pending_logprobs_spans.extend(
                [(self._display_text_len, self._display_text_len)] * len(stop_logprobs)
            )
            self._pending_logprobs_positions.extend(
                range(
                    segment_position + len(token_ids),
                    segment_position + len(token_ids) + len(stop_logprobs),
                )
            )
        else:
            finish_reason = "stop"
            boundary_context_ids = context_ids
            boundary_ids = held_ids + token_ids + trailing_ids
            resolved_kept: int | None = None
            range_prefix: list[tuple[int, int]] = []
            range_offset = 0
            range_source_end: int | None = None
            if framing_source_ends is not None and framing_held_ids:
                # The stop sits in text released from the framing
                # hold (or after it): the boundary spans the held
                # IDs, whose text precedes this segment's decode.
                filtered_end = max(0, min(stop_end, len(decoded_text)))
                range_source_end = framing_source_ends[filtered_end]
                boundary_text = (framing_held_source_text + original_decoded_text)[
                    : range_source_end - framing_held_source_origin
                ]
                boundary_context_ids = framing_held_context_ids
                boundary_ids = framing_held_ids + boundary_ids
                range_prefix = framing_held_ranges
                range_offset = framing_pending_len
            elif framing_source_ends is not None:
                filtered_end = max(0, min(stop_end, len(decoded_text)))
                range_source_end = framing_source_ends[filtered_end]
                range_offset = framing_pending_len
                unfiltered_end = max(
                    0,
                    min(
                        range_source_end - framing_pending_len,
                        len(original_decoded_text),
                    ),
                )
                boundary_text = original_decoded_text[:unfiltered_end]
            else:
                boundary_text = decoded_text[:stop_end]
                range_source_end = stop_end
            if decoded_complete and range_source_end is not None:
                # Resolve the kept count from the tokens' original
                # ranges instead of re-decoding prefixes: the
                # framing context is bounded (and can start inside
                # a UTF-8 sequence), and prefix decodes are not
                # monotonic under whole-run byte replacement -- a
                # prefix ending inside a later character shrinks
                # back to replacement characters, so bisecting
                # re-decodes for the first prefix covering the
                # stop text can skip the token that completed
                # it. Held ranges are in framing-input coordinates
                # (0 at the held text); this segment's ranges
                # offset by the held length. The token whose
                # range covers the stop end completes it and is
                # kept, with everything before it; trailing IDs
                # follow the stop. Overlapping anticipatory or
                # joint cluster spans can make several ranges
                # cover the stop end; the scan below resolves
                # which of them completed it.
                current_ranges = self._token_text_ranges(
                    held_ids + token_ids,
                    original_decoded_text,
                    framing_source_ends,
                    context_ids,
                )
                ranges = range_prefix + [
                    (range_offset + start, range_offset + end)
                    for start, end in current_ranges
                ]
                covering = [
                    index
                    for index, (start, end) in enumerate(ranges)
                    if start < range_source_end <= end
                ]
                if covering:
                    # A byte character's span can sit on its first
                    # byte while the bytes completing it carry
                    # empty spans at the stop end, so the covering
                    # token is only a lower bound: scan through
                    # that empty run for the first prefix whose
                    # decode actually covers the stop text. The
                    # scan is increasing, so whole-run shrinkage
                    # of intermediate prefixes cannot skip the
                    # completing token the way bisecting did.
                    #
                    # "Covers" is judged on the generated suffix:
                    # the incremental decode after the context,
                    # realigned exactly as the streamed delta was
                    # (see _count_generated_delta). Slicing by
                    # the old context length here consumed a
                    # comma cleanup had shifted into the context
                    # region a second time, so the token after
                    # the stop was counted as completing it.
                    # Punctuation cleanup can also rewrite an
                    # ordinary context tail -- a previous batch
                    # ending "hi  " plus two period IDs decodes
                    # to "hi ." then "hi ..", so only the second
                    # period contributes "." to the output and a
                    # stop on "." completes there, even though
                    # the first prefix already ends with ".".
                    # Only a boundary that includes text released
                    # from the framing hold is in source
                    # coordinates, where ending with the boundary
                    # text is the right test.
                    context_text = self._decode_ids(boundary_context_ids)
                    held_boundary = bool(range_prefix)

                    generated_cache: dict[int, str] = {}

                    def generated(count: int) -> str:
                        if count not in generated_cache:
                            decoded = self._decode_ids(
                                boundary_context_ids + boundary_ids[:count]
                            )
                            delta = self._count_generated_delta(
                                boundary_context_ids,
                                boundary_ids[:count],
                                context_text,
                                decoded,
                            )
                            generated_cache[count] = (
                                context_text + delta if held_boundary else delta
                            )
                        return generated_cache[count]

                    def covers_text(text: str) -> bool:
                        if held_boundary:
                            # The completing token can straddle the
                            # stop end, so the boundary may sit at
                            # the start of the generated suffix
                            # rather than at the end of the decode.
                            return text.endswith(boundary_text) or text[
                                len(context_text) :
                            ].startswith(boundary_text)
                        return text.startswith(boundary_text)

                    def covers(count: int) -> bool:
                        return covers_text(generated(count))

                    def bounded_search(low: int, high: int) -> int | None:
                        # Covering is not monotonic over a joint
                        # span: cleanup removes every standalone
                        # anchor in the cluster window, and a
                        # whole-run byte decoder then hides the
                        # completed stop characters while the next
                        # character forms, so the prefix after the
                        # completing one neither covers nor reaches
                        # the boundary and bisecting on either
                        # predicate skips the completing token,
                        # counting the next character's IDs toward
                        # usage. The verified-boundary search
                        # walks back through that dip before
                        # ruling earlier prefixes out, and stays
                        # logarithmic in prefix decodes (cached
                        # across both searches) instead of decoding
                        # every growing prefix of the joint batch.
                        reaching_len = len(boundary_text) + (
                            len(context_text) if held_boundary else 0
                        )
                        return self._first_covering_prefix(
                            generated,
                            covers_text,
                            generated(high),
                            reaching_len,
                            low,
                            high,
                        )

                    scan_low = covering[0] + 1
                    scan_high = scan_low
                    while scan_high < len(ranges) and (
                        ranges[scan_high] == (range_source_end, range_source_end)
                        or ranges[scan_high][0] < range_source_end
                    ):
                        scan_high += 1
                    if scan_high - scan_low <= 32:
                        # A confirmed cluster: the increasing scan
                        # is bounded by the cluster, and shrinkage
                        # of intermediate prefixes cannot skip the
                        # completing token.
                        for count in range(scan_low, scan_high + 1):
                            if covers(count):
                                resolved_kept = count
                                break
                    else:
                        # A batch-wide joint fallback span (no
                        # anchor in the cluster search window, as
                        # with alternating two-space and period
                        # IDs under punctuation cleanup) makes the
                        # increasing scan decode every growing
                        # prefix -- quadratic copying even with
                        # logprobs disabled. Use the bounded
                        # search instead.
                        resolved_kept = bounded_search(scan_low, scan_high)
                    if resolved_kept is not None and resolved_kept > 1:
                        # Repeated joint spans before the covering
                        # token mean the ranges under-assigned the
                        # early text (a cleanup cluster that never
                        # validated), so the covering token is not
                        # a trustworthy lower bound and the stop
                        # may have completed earlier. The bounded
                        # search over the whole prefix can only
                        # lower the count to a prefix that covers
                        # the boundary, never below the completing
                        # token.
                        joint_before = any(
                            (
                                ranges[index] == ranges[index + 1]
                                and ranges[index][0] < ranges[index][1]
                            )
                            or ranges[index][1] <= ranges[index][0]
                            for index in range(covering[0])
                        )
                        if joint_before:
                            earlier = bounded_search(1, resolved_kept)
                            if earlier is not None:
                                resolved_kept = min(resolved_kept, earlier)
                elif not covering and range_source_end <= 0:
                    resolved_kept = 0
                elif not covering and ranges and range_source_end > ranges[-1][1]:
                    resolved_kept = len(ranges)
            self._local_stop_boundary = (
                boundary_context_ids,
                boundary_ids,
                boundary_text,
                hidden_count,
                resolved_kept,
            )

        if self._recipe_parser is not None:
            # Stop discovery and logprobs remain host-owned. Feed original IDs,
            # retaining the native parser's bounded stop lookbehind across chunks.
            self._recipe_pending_ids.extend(token_ids)
            if (
                (self._pending_decode_ids or self._pending_stop_text)
                and finish_reason is None
                and stop_end is None
            ):
                if self._pending_decode_ids:
                    return None
                # Keep the possible stop suffix, including any token that
                # straddles its boundary, while streaming the safe prefix.
                text = self._decode_ids(self._recipe_pending_ids)
                boundary = len(text) - len(self._pending_stop_text)
                ready = self._count_tokens_through(
                    [], self._recipe_pending_ids, text[:boundary]
                )
                while ready:
                    prefix = self._decode_ids(self._recipe_pending_ids[:ready])
                    if len(prefix) <= boundary and not prefix.endswith("\ufffd"):
                        break
                    ready -= 1
                if not ready:
                    return None
                recipe_ids = self._recipe_pending_ids[:ready]
                self._recipe_pending_ids = self._recipe_pending_ids[ready:]
            else:
                recipe_ids, self._recipe_pending_ids = self._recipe_pending_ids, []
            if stop_end is not None:
                dropped = self.post_stop_token_count() - (
                    len(generated_ids) - len(token_ids)
                )
                recipe_ids = recipe_ids[: len(recipe_ids) - dropped]
                stop_reason = self._local_stop_reason
            return self._process_recipe_output(recipe_ids, finish_reason, stop_reason)

        if self._glm_output is not None:
            if glm_parts is not None:
                # Keep the original chunk boundary for native reasoning while
                # retaining the delimiter positions from token-level decoding.
                glm_parts.append((delta_text, positions))
                if trailing_ids and not self._locally_finished:
                    return None
                positions = []
                offset = 0
                for text, marker_positions in glm_parts:
                    positions.extend(
                        (offset + index, delimiter)
                        for index, delimiter in marker_positions
                        if index is not None
                    )
                    offset += len(text)
                delta_text = "".join(text for text, _ in glm_parts)
            glm_deltas = self._glm_output.parse(
                delta_text,
                finish_reason,
                positions=positions,
                gate=self._gate_glm_tool_text if self._marker_by_id else None,
            )
            effective_finish = finish_reason
            if finish_reason == "stop" and self._glm_output.has_calls:
                effective_finish = "tool_calls"
            if not glm_deltas and not effective_finish:
                return None
            glm_deltas = glm_deltas or [{}]
            choices = []
            for index, glm_delta in enumerate(glm_deltas):
                if not self._separate_reasoning:
                    reasoning = glm_delta.pop("reasoning_content", None)
                    if reasoning:
                        glm_delta["content"] = reasoning + (
                            glm_delta.get("content") or ""
                        )
                for call in glm_delta.get("tool_calls", []):
                    function = call["function"]
                    if function.get("name"):
                        call["id"] = self._tool_call_id(function["name"], call["index"])
                        call["type"] = "function"
                last = index == len(glm_deltas) - 1
                choices.append(
                    {
                        "index": 0,
                        "delta": self._with_initial_role(glm_delta),
                        "finish_reason": effective_finish if last else None,
                        "logprobs": self._take_pending_logprobs() if last else None,
                    }
                )
            return choices[0] if len(choices) == 1 else choices

        # Text released from the stop-string buffer can hold a delimiter
        # together with text that came before or after it; route each part
        # by the gate state at its own delimiter boundary.
        pieces = self._split_at_markers(delta_text, positions)
        merged: dict[str, Any] | None = None
        for index, (text, markers) in enumerate(pieces):
            last = index == len(pieces) - 1
            choice = self._process_text(
                text,
                finish_reason if last else None,
                markers,
                framing_stripped=framing_stripped,
            )
            merged = self._merge_choices(merged, choice)
        return merged

    @staticmethod
    def _split_at_markers(
        text: str, positions: Sequence[tuple[int | None, str]]
    ) -> list[tuple[str, list[str]]]:
        """Cut *text* so each delimiter is its own piece.

        *positions* holds ``(offset, delimiter)`` for the delimiters whose
        token id the text carries. An unknown offset keeps the text whole
        with every delimiter attached, which is the pre-split behaviour.
        """
        if not positions:
            return [(text, [])]
        if any(offset is None for offset, _ in positions):
            return [(text, [m for _, m in positions])]
        located = sorted((o, m) for o, m in positions if o is not None)
        pieces: list[tuple[str, list[str]]] = []
        pos = 0
        for offset, marker in located:
            if offset > pos:
                pieces.append((text[pos:offset], []))
            pieces.append((text[offset : offset + len(marker)], [marker]))
            pos = offset + len(marker)
        if pos < len(text):
            pieces.append((text[pos:], []))
        return pieces

    def _strip_guided_framing(self, text: str, *, flush: bool = False) -> str:
        return self._strip_guided_framing_mapped(text, flush=flush)[0]

    @staticmethod
    def _is_structural_spelling(spelling: str) -> bool:
        return bool(spelling) and all(char in ' \t\r\n[]{},:"' for char in spelling)

    @staticmethod
    def _is_ordinary_spelling(spelling: str) -> bool:
        """Whether ordinary generated text could spell this marker.

        Guided JSON outside a string cannot contain ``<``, ``>`` or
        ``|``, so a marker using one of them (``<|im_end|>``,
        ``<tts_pad>``) cannot collide with ordinary content there
        and may be stripped by spelling. Every other spelling --
        structural characters, digits, letters, other punctuation,
        or a mix such as ``[gMASK]`` or ``1.5`` -- can occur as
        ordinary text, so it is framing only where its special
        token actually generated it.
        """
        return bool(spelling) and not any(char in "<>|" for char in spelling)

    @classmethod
    def _needs_verified_marker_offset(cls, spelling: str) -> bool:
        """Whether stripping this marker needs its generating offset.

        Ordinary spellings can collide with ordinary text (see
        :meth:`_is_ordinary_spelling`). A spelling containing a
        quote can also cross into a JSON string even when another
        character looks distinctive: a registered ``"<tag>"`` is
        exactly an ordinary string value, and testing the full
        match at the opening quote stripped that value before the
        scanner ever entered the string. A segment between
        distinctive characters that guided JSON could spell on
        its own -- the ``]`` in ``]<|end|>``, ``<|end|]`` or
        ``<|a|>]<|b|>``, a leading digit in ``1<|end|>`` -- can
        likewise be ordinary text composed with a shorter
        marker, so stripping the longer spelling by text ate
        the ordinary delimiter. Such a marker is framing only
        at its generating offset too.
        """
        json_segment = any(
            segment and all(char in cls._JSON_SPELLABLE_CHARS for char in segment)
            for segment in re.split(r"[<>|]", spelling)
        )
        return (
            cls._is_ordinary_spelling(spelling)
            or json_segment
            or '"' in spelling
            # A whitespace edge can be deleted by punctuation
            # cleanup in the actual text (``<|end|> `` before a
            # comma decodes without its space), so spelling
            # matching misses the marker and leaks it; the
            # generating offset proves it instead. An ordinary
            # occurrence of the trimmed spelling is then safe too.
            or (bool(spelling.strip()) and spelling != spelling.strip())
        )

    @classmethod
    def _marker_spelling_is_composable(cls, marker: str, known_trie: list[Any]) -> bool:
        """Whether *marker* can be composed across a token boundary.

        The segment check in :meth:`_needs_verified_marker_offset`
        only sees an ordinary piece that is a whole segment
        between distinctive characters. ``<|end]`` has no such
        segment -- ``end]`` mixes the shorter special's letters
        with the bracket -- yet ``<|end`` followed by an ordinary
        ``]`` spells it, and stripping by text ate the bracket.
        The general question is whether the spelling partitions
        into registered specials and ordinary JSON text (at
        either edge, or between specials, with the ordinary
        piece merging into a neighbour's segment): then a text
        match may be that composition rather than this marker's
        own token, so it strips only at its generating offset.
        *known_trie* holds every registered or discovered
        special spelling. The partition search walks that trie
        from each reachable position; a search that exhausts
        its step budget answers yes, gating the marker, rather
        than spending unbounded time in a synchronous flush --
        preserving ordinary text is the safe direction, and the
        marker still strips at its verified offset.
        """
        if not any(char in cls._JSON_SPELLABLE_CHARS for char in marker):
            return False
        children, terminals = known_trie
        length = len(marker)
        # End of the JSON-spellable run containing each position,
        # so an ordinary piece starting there can end anywhere
        # up to it in one interval step.
        run_ends = [0] * (length + 1)
        for index in range(length - 1, -1, -1):
            run_ends[index] = (
                run_ends[index + 1] + 1
                if marker[index] in cls._JSON_SPELLABLE_CHARS
                else 0
            )
        reachable_without = [False] * (length + 1)
        reachable_with = [False] * (length + 1)
        reachable_without[0] = True
        ordinary_covered_until = 0
        steps = 0
        budget = 4096 + 16 * length
        for index in range(length):
            if not (reachable_without[index] or reachable_with[index]):
                continue
            run_end = index + run_ends[index]
            if run_end > index and ordinary_covered_until < run_end:
                for end in range(
                    max(index + 1, ordinary_covered_until + 1), run_end + 1
                ):
                    reachable_with[end] = True
                ordinary_covered_until = run_end
            node = 0
            for end in range(index, length):
                steps += 1
                if steps > budget:
                    return True
                node = children.get((node, marker[end]))
                if node is None:
                    break
                if node in terminals:
                    if reachable_without[index]:
                        reachable_without[end + 1] = True
                    if reachable_with[index]:
                        reachable_with[end + 1] = True
        return reachable_with[length]

    @staticmethod
    def _candidate_index_add(index: list[Any], marker: str) -> None:
        """Add *marker* to the candidate substring index.

        The index is a suffix automaton over the candidate
        spellings: each state records the candidate with a
        prefix ending in that state, and suffix-link children
        connect a state to the states whose end positions it
        shares. Learning a shorter special then finds the
        candidates containing it by walking its spelling and
        collecting that state's subtree, instead of scanning
        every candidate learned so far -- one distinct
        unlisted marker per flush made that scan quadratic
        in the number of discoveries, even for fixed-width
        spellings that cannot contain one another.
        """
        states, candidate_states = index
        if marker in candidate_states:
            return
        end_states = []
        last = 0

        def restore_ancestors(state: int) -> None:
            # Pruning detaches a state from its suffix-link parent. When
            # such a state gains a live descendant, restore its ancestor
            # links so candidate traversal can reach the descendant.
            while state > 0:
                parent = states[state][0]
                if parent < 0:
                    return
                siblings = states[parent][4]
                if siblings is not None and state in siblings:
                    return
                if siblings is None:
                    states[parent][4] = {state}
                else:
                    siblings.add(state)
                state = parent

        for char in marker:
            current = len(states)
            states.append([0, states[last][1] + 1, {}, marker, None])
            end_states.append(current)
            parent = last
            while parent != -1 and char not in states[parent][2]:
                states[parent][2][char] = current
                parent = states[parent][0]
            if parent == -1:
                link = 0
            else:
                target = states[parent][2][char]
                if states[parent][1] + 1 == states[target][1]:
                    link = target
                else:
                    clone = len(states)
                    # A retired target with no live label or
                    # children stays out of the clone's traversal
                    # set: attaching it kept its whole retired
                    # suffix chain connected, so every later
                    # discovery walked that chain and returned
                    # nothing. Its suffix link still points at
                    # the clone below, so restore_ancestors
                    # reconnects it if it gains a live descendant.
                    clone_children = {current}
                    if states[target][3] is not None or states[target][4]:
                        clone_children.add(target)
                    states.append(
                        [
                            states[target][0],
                            states[parent][1] + 1,
                            dict(states[target][2]),
                            None,
                            clone_children,
                        ]
                    )
                    if states[clone][0] >= 0:
                        clone_parent = states[states[clone][0]]
                        if clone_parent[4] is None:
                            clone_parent[4] = {clone}
                        else:
                            clone_parent[4].add(clone)
                    restore_ancestors(states[clone][0])
                    while parent != -1 and states[parent][2].get(char) == target:
                        states[parent][2][char] = clone
                        parent = states[parent][0]
                    old_link = states[target][0]
                    if old_link >= 0 and states[old_link][4] is not None:
                        states[old_link][4].discard(target)
                    states[target][0] = clone
                    link = clone
            states[current][0] = link
            link_state = states[link]
            if link_state[4] is None:
                link_state[4] = {current}
            else:
                link_state[4].add(current)
            restore_ancestors(link)
            last = current
        candidate_states[marker] = end_states

    @staticmethod
    def _prune_candidate_subtree(states: list[Any], root: int) -> tuple[bool, set[str]]:
        """Detach retired states under *root*; return (live, candidates).

        A state is live when its subtree still holds a candidate
        label. The walk is post-order and prunes a whole retired
        chain in one pass: keeping a child merely because it has
        children of its own detached only the deepest dead link
        per lookup, so successive discoveries rescanned the
        chain and the total work was quadratic in its length.
        Edges are also compressed toward a representative whose
        subtree yields the same candidates: every prefix state
        of one long candidate carries its label, so an
        uncompressed walk visits the whole chain to return that
        one candidate, and successive discoveries of longer
        substrings repeat the walk. A state whose candidates
        already appear below one child points straight at that
        child's representative instead; the states in between
        keep their own child sets for lookups that start there,
        removing a candidate clears its label from every state
        at once so a shortcut cannot hide a survivor, and a
        shortcut left pointing at a subtree that later retires
        is pruned by the next walk through it. Candidate sets
        are tracked only up to a small bound -- past it the
        answer itself is large and edges stay uncompressed --
        so the bookkeeping cannot turn a wide subtree quadratic.
        Each detachment is permanent until a reinsertion
        reconnects the state, so retired-state work is charged
        to the edges removed rather than repeated per query.
        """
        found: set[str] = set()
        live: dict[int, bool] = {}
        representative: dict[int, int] = {}
        candidates: dict[int, frozenset[str] | None] = {}
        seen = {root}
        stack: list[tuple[int, Any]] = [(root, iter(states[root][4] or ()))]
        while stack:
            state, children = stack[-1]
            descended = False
            for child in children:
                if child not in seen:
                    seen.add(child)
                    stack.append((child, iter(states[child][4] or ())))
                    descended = True
                    break
            if descended:
                continue
            stack.pop()
            child_set = states[state][4] or ()
            live_children = {child for child in child_set if live.get(child)}
            candidate = states[state][3]
            if candidate is not None:
                found.add(candidate)
            live[state] = candidate is not None or bool(live_children)
            subtree: frozenset[str] | None = frozenset()
            for child in live_children:
                child_candidates = candidates[child]
                if child_candidates is None:
                    subtree = None
                    break
                subtree |= child_candidates
                if len(subtree) > 8:
                    subtree = None
                    break
            if subtree is not None and candidate is not None:
                subtree |= {candidate}
                if len(subtree) > 8:
                    subtree = None
            candidates[state] = subtree
            representative[state] = state
            compressed = {representative[child] for child in live_children}
            if subtree is not None:
                for child in live_children:
                    if candidates[child] == subtree:
                        representative[state] = representative[child]
                        compressed = {representative[state]}
                        break
            states[state][4] = compressed or None
        return live[root], found

    @staticmethod
    def _candidates_containing(index: list[Any], spelling: str) -> set[str]:
        """Candidate spellings that contain *spelling*."""
        states, _candidate_states = index
        node = 0
        for char in spelling:
            node = states[node][2].get(char)
            if node is None:
                return set()
        return SglangStreamingPostProcessor._prune_candidate_subtree(states, node)[1]

    @staticmethod
    def _candidate_index_remove(index: list[Any], marker: str) -> None:
        """Drop a gated candidate and prune newly empty suffix subtrees.

        States remain in the automaton because transitions and future
        suffix links can still target them; only unreachable retired
        states are removed from the suffix-link child index. The
        retired candidate's whole dead subtree and the dead
        ancestor chain above it are detached here, not left for
        later lookups to rescan one link at a time.
        """
        states, candidate_states = index
        removed_states = candidate_states.pop(marker, [])
        for state in removed_states:
            if states[state][3] == marker:
                states[state][3] = None
        for state in removed_states:
            SglangStreamingPostProcessor._prune_candidate_subtree(states, state)
        for state in removed_states:
            while state > 0 and states[state][3] is None and not states[state][4]:
                parent = states[state][0]
                if parent < 0:
                    break
                siblings = states[parent][4]
                if siblings is not None:
                    siblings.discard(state)
                    if not siblings:
                        states[parent][4] = None
                state = parent

    def _guided_framing_index(self, extra_markers: Any = ()) -> list[Any]:
        """The cached framing-marker index, updated with new spellings.

        Layout: ``[markers, marker_trie, max_marker_len,
        prefix_hashes, match_hashes, prefix_nodes,
        prefix_children, known_trie, gated_markers,
        candidate_markers, composability_work,
        candidate_index]``. Only markers
        that strip by spelling join the match trie. Every
        distinct prefix of a non-structural marker is one
        ``prefix_nodes`` entry -- ``[gated_count, total_count,
        representative, second_hash]`` -- shared by every marker
        with that exact prefix, so a hash bucket holds distinct
        prefixes rather than one entry per marker: two gated
        markers sharing a long digit prefix put both spellings
        in every suffix bucket of an ordinary digit run, and
        verifying both at every suffix length was quadratic
        character work in one flush. ``known_trie`` holds every
        marker spelling for the composition check, and
        ``candidate_markers`` are the spelling-stripped markers
        a newly learned shorter special could still compose:
        learning one rechecks the candidates containing it and
        gates any that become composable, removing them from
        the match indexes, because an unlisted longer marker
        can be indexed before the shorter one is ever seen.
        """
        cached = self._guided_framing_marker_index
        if cached is None:
            cached = [
                set(),
                {},
                0,
                {},
                {},
                [[0, 0, "", 0]],
                {},
                [{}, set()],
                set(),
                set(),
                {},
                [[[-1, 0, {}, None, None]], {}],
            ]
            self._guided_framing_marker_index = cached
        (
            markers,
            marker_trie,
            max_marker_len,
            prefix_hashes,
            match_hashes,
            prefix_nodes,
            prefix_children,
            known_trie,
            gated_markers,
            candidate_markers,
            composability_work,
            candidate_index,
        ) = cached
        new_markers = (
            self._guided_framing_unindexed_markers | set(extra_markers)
        ) - markers
        self._guided_framing_unindexed_markers.clear()
        if not markers and not marker_trie and not prefix_hashes:
            new_markers |= {
                marker
                for marker in getattr(self.tokenizer, "all_special_tokens", []) or []
                if isinstance(marker, str) and marker
            }
        if not new_markers:
            return cached
        had_candidates = bool(candidate_markers)
        added_candidates: set[str] = set()
        known_children, known_terminals = known_trie
        for marker in new_markers:
            markers.add(marker)
            node = 0
            for char in marker:
                child = known_children.get((node, char))
                if child is None:
                    child = len(known_children) + 1
                    known_children[(node, char)] = child
                node = child
            known_terminals.add(node)
        for marker in new_markers:
            if self._is_structural_spelling(marker):
                # Structural-only spellings join neither match
                # index (see _strip_guided_framing_mapped); they
                # strip only through a verified offset.
                gated_markers.add(marker)
                continue
            gated = self._needs_verified_marker_offset(
                marker
            ) or self._marker_spelling_is_composable(marker, known_trie)
            max_marker_len = max(max_marker_len, len(marker))
            if gated:
                gated_markers.add(marker)
            else:
                if any(char in self._JSON_SPELLABLE_CHARS for char in marker):
                    candidate_markers.add(marker)
                    added_candidates.add(marker)
                    self._candidate_index_add(candidate_index, marker)
                node = marker_trie
                for depth, char in enumerate(marker, 1):
                    node = node.setdefault(char, {})
                    if depth == 32 and len(marker) > 32:
                        # Long lengths reachable from this
                        # branch, recorded at the bounded-walk
                        # depth: the scan tries only these, not
                        # every registered long length from
                        # unrelated branches.
                        branch = node.setdefault(None, [set(), None])
                        if len(marker) not in branch[0]:
                            branch[0].add(len(marker))
                            branch[1] = None
                node[""] = marker
            # Every distinct prefix, hashed incrementally. A
            # shared prefix updates its one node's counts; the
            # second hash lets the hold check tell a hash
            # collision from a shared prefix without slicing
            # and comparing the suffix at every position.
            prefix_hash = 0
            power = 1
            prefix_hash2 = 0
            power2 = 1
            parent = 0
            for prefix_len, char in enumerate(marker, 1):
                prefix_hash = (prefix_hash + ord(char) * power) & 0xFFFFFFFFFFFFFFFF
                power = power * 131 & 0xFFFFFFFFFFFFFFFF
                prefix_hash2 = (prefix_hash2 + ord(char) * power2) & 0xFFFFFFFFFFFFFFFF
                power2 = power2 * 137 & 0xFFFFFFFFFFFFFFFF
                node_id = prefix_children.get((parent, char))
                if node_id is None:
                    node_id = len(prefix_nodes)
                    prefix_children[(parent, char)] = node_id
                    prefix_nodes.append([0, 0, marker, prefix_hash2])
                    prefix_hashes.setdefault((prefix_len, prefix_hash), []).append(
                        node_id
                    )
                prefix_node = prefix_nodes[node_id]
                prefix_node[0] += gated
                prefix_node[1] += 1
                parent = node_id
            if not gated:
                # The whole-marker hash, for the long-prefix
                # match check in the scan. A list, because two
                # spellings can share a hash key and overwriting
                # one leaked that marker.
                match_hashes.setdefault((len(marker), prefix_hash), []).append(marker)
        cached[2] = max_marker_len
        affected_candidates: set[str] = set()
        if had_candidates:
            for new_marker in new_markers:
                affected_candidates |= self._candidates_containing(
                    candidate_index, new_marker
                )
            # Candidates added in this call were already
            # checked against every new spelling.
            affected_candidates -= added_candidates
        for marker in affected_candidates:
            if marker in gated_markers:
                continue
            # Rechecking a candidate on every shorter special
            # learned inside it is bounded the same way as the
            # search itself: past the budget the marker gates.
            work = composability_work.get(marker, 0) + len(marker)
            composability_work[marker] = work
            if work <= 65536 + 16 * len(marker) and not (
                self._marker_spelling_is_composable(marker, known_trie)
            ):
                continue
            gated_markers.add(marker)
            candidate_markers.discard(marker)
            self._candidate_index_remove(candidate_index, marker)
            composability_work.pop(marker, None)
            parent = 0
            for char in marker:
                parent = prefix_children[(parent, char)]
                prefix_nodes[parent][0] += 1
            marker_hash = 0
            power = 1
            for char in marker:
                marker_hash = (marker_hash + ord(char) * power) & 0xFFFFFFFFFFFFFFFF
                power = power * 131 & 0xFFFFFFFFFFFFFFFF
            bucket = match_hashes.get((len(marker), marker_hash))
            if bucket is not None and marker in bucket:
                bucket.remove(marker)
                if not bucket:
                    del match_hashes[(len(marker), marker_hash)]
            path = []
            node = marker_trie
            for char in marker:
                child = node.get(char)
                if child is None:
                    path = None
                    break
                path.append((node, char, child))
                node = child
            if path is not None:
                node.pop("", None)
                for parent_node, char, child in reversed(path):
                    if child:
                        break
                    del parent_node[char]
        return cached

    @staticmethod
    def _piece_is_framing_marker(piece: str, spelling: str) -> bool:
        """Whether a verified token piece is *spelling* plus whitespace.

        A SentencePiece-style decoder strips a leading space
        standalone, so a special token spelling ``1`` alone
        contributes `` 1`` after existing text and its verified
        range covers both characters. The whole piece is the
        token's contribution -- skipping the id would remove all
        of it -- so the contextual whitespace goes with the
        marker: leaving it behind let a ``stop=" "`` match
        whitespace the client was never meant to see and cut a
        complete object to an empty completion. A spelling that
        itself begins or ends with whitespace (``]] ``) matches
        its piece exactly before any trimming is considered;
        trimming first compared ``]]`` against ``]] `` and let
        the marker leak as invalid JSON.
        """
        if not spelling:
            # Declared special whose standalone spelling the
            # decoder strips entirely (a raw-space token): its
            # contextual contribution is whitespace alone.
            return bool(piece) and piece.isspace()
        if piece == spelling:
            return True
        located = piece.find(spelling)
        return (
            located >= 0
            and (not piece[:located] or piece[:located].isspace())
            and (
                not piece[located + len(spelling) :]
                or piece[located + len(spelling) :].isspace()
            )
        )

    @classmethod
    def _range_is_framing_marker(
        cls, text: str, start: int, end: int, spelling: str
    ) -> bool:
        """Whether ``text[start:end]`` is a framing marker piece.

        The range is checked in place, without slicing it out:
        a long run of special ids inside a string can share one
        range covering most of the batch, and copying that range
        per id to test it was quadratic in the batch length.
        Contextual whitespace beyond a generous bound is not
        proven framing either, which also bounds the scan.
        """
        extra = end - start - len(spelling)
        if extra < 0:
            # Cleanup can delete a spelling's whitespace edge in
            # the actual text: a marker spelled ``1 `` before a
            # comma contributes just ``1`` there, and its verified
            # range covers only that. The range is the special
            # token's own, so the trimmed spelling inside it is
            # framing; a whitespace-only spelling has no trimmed
            # form and never proves a range this way.
            trimmed = spelling.strip()
            if not trimmed or end - start < len(trimmed):
                return False
            piece = text[start:end]
            located = spelling.find(piece)
            return (
                located >= 0
                and not spelling[:located].strip()
                and not spelling[located + len(piece) :].strip()
            )
        if extra > 1024:
            return False
        if extra == 0:
            return text.startswith(spelling, start)
        located = text.find(spelling, start, end)
        return (
            located >= 0
            and (located == start or text[start:located].isspace())
            and (
                located + len(spelling) == end
                or text[located + len(spelling) : end].isspace()
            )
        )

    @staticmethod
    def _marker_piece_match_len(text: str, pos: int, appended: str) -> int | None:
        """Length of *appended* as it appears in *text* at *pos*.

        Punctuation cleanup can delete a marker piece's
        whitespace edge in the batch text -- a piece spelled
        ``1  `` before a comma appears as ``1 `` -- so the
        proven piece does not match verbatim even though the
        offset is right. Accept the piece with a bounded number
        of edge whitespace characters deleted, longest first;
        the deleted characters are not in the text, so the strip
        span covers only what remains.
        """
        if text.startswith(appended, pos):
            return len(appended)
        for trim in range(1, 9):
            if trim >= len(appended):
                break
            if appended[-trim:].isspace():
                candidate = appended[:-trim]
                if candidate.strip() and text.startswith(candidate, pos):
                    return len(candidate)
            if appended[:trim].isspace():
                candidate = appended[trim:]
                if candidate.strip() and text.startswith(candidate, pos):
                    return len(candidate)
        return None

    def _framing_marker_offsets(
        self,
        token_ids: list[int],
        text: str,
        context_ids: list[int],
        pending_len: int,
        spellings: set[str],
    ) -> frozenset[tuple[int, int, str]]:
        """Spans in the framing input where gated markers were generated.

        Each entry is ``(start, end, spelling)``: the whole
        verified contribution of the marker token, contextual
        whitespace included (see :meth:`_piece_is_framing_marker`).
        *text* is this segment's decode of *token_ids* after
        *context_ids*; *pending_len* held framing characters are
        prepended to it in the filter input, so spans include
        them. A token whose exact, unshared range is the marker
        proves its span directly; the shared check comes first,
        because slicing a range shared by a long run of special
        ids copied most of the batch once per id. A range shared
        with neighbours proves nothing about which token owned
        which characters -- punctuation cleanup over a long
        string value gives the whole batch one joint span, and
        the special token after the object then has no span and
        leaks as invalid JSON -- so shared ranges are resolved
        by prefix decoding: the decode up to the token must be a
        prefix of *text* and the token must add its marker piece
        there. Slices between successive unresolved tokens
        partition the segment, so validating them in order is
        linear; a slice the bounded decode context distorts falls
        back to a full prefix decode, capped like the other
        cluster searches so a pathological tokenizer cannot make
        this quadratic. A span that cannot be proven is left
        unset rather than guessed from the spelling's position
        in the text.
        """
        ranges = self._token_text_ranges(token_ids, text, None, context_ids)
        range_counts: dict[tuple[int, int], int] = {}
        for token_range in ranges:
            range_counts[token_range] = range_counts.get(token_range, 0) + 1
        offsets: set[tuple[int, int, str]] = set()
        unresolved: list[tuple[int, str]] = []
        # Verified contributions of the leading whitespace
        # tokens, prefix-summed once: an exact marker range
        # after them may need extending over its contextual
        # whitespace (below), and rescanning the run per
        # marker would be quadratic in a long whitespace run.
        leading_ws_prefix = [0]
        if not context_ids:
            for prior_index, prior_id in enumerate(token_ids):
                prior_spelling, _ = self._token_spelling(prior_id)
                if prior_spelling.strip():
                    break
                length = self._verified_whitespace_len(
                    prior_id, at_stream_start=prior_index == 0
                )
                if length is None:
                    break
                leading_ws_prefix.append(leading_ws_prefix[-1] + length)
        for index, (token_id, (start, end)) in enumerate(zip(token_ids, ranges)):
            spelling = self._skipped_token_spelling(token_id)
            if spelling not in spellings:
                continue
            # A whitespace-only spelling (empty included) never
            # proves its span from the range alone: the range can
            # assign an ordinary token's contextual space to an
            # empty special that contributed nothing, suppressing
            # a stop on that space, and a marker contributing two
            # spaces in sequence can be assigned a one-space range
            # whose other space then triggers the stop it should
            # not. Prefix decoding below proves how much
            # whitespace the special itself contributed.
            if (
                spelling.strip()
                and range_counts[(start, end)] == 1
                and self._range_is_framing_marker(text, start, end, spelling)
            ):
                # The exact range can start after the marker's
                # contextual whitespace when a preceding
                # whitespace token's contribution was deleted
                # by the decoder (an ordinary space at stream
                # start under a leading-strip decoder): the
                # range then assigns the marker's space to that
                # token and it leaks, where a stop can match
                # it. The preceding whitespace tokens' verified
                # contributions say where the marker piece
                # actually begins.
                if (
                    start
                    and index < len(leading_ws_prefix)
                    and text[start - 1].isspace()
                ):
                    expected = leading_ws_prefix[index]
                    piece = self._verified_token_piece(token_id, at_stream_start=False)
                    if (
                        expected < start
                        and piece is not None
                        and piece.startswith(text[expected:start])
                        and not text[expected:start].strip()
                    ):
                        start = expected
                offsets.add((pending_len + start, pending_len + end, spelling))
            else:
                unresolved.append((index, spelling))
        if not unresolved:
            return frozenset(offsets)
        context_text = self._decode_ids(context_ids)
        cache: dict[Any, Any] = {}
        cursor = 0
        last = 0
        failures = 0
        full_decodes = 0
        # Partitions of a leading whitespace run among the
        # whitespace tokens that generated it, computed once
        # per run: prefix decodes distort exactly these spans
        # (a singleton ordinary space decodes to nothing, a
        # double-space special to one space), so neither the
        # delta before a whitespace marker nor its appended
        # piece says where its contribution sits in the run.
        # The verified contribution of each token in the run
        # does, when they sum to the run itself; an ordinary
        # space in the run then keeps its own character for
        # stop matching instead of being assigned to the
        # special beside it.
        run_spans: dict[int, tuple[int, int]] = {}
        run_failures: set[tuple[int, int]] = set()

        def whitespace_run_span(
            index: int, start_index: int, start_cursor: int
        ) -> tuple[int, int] | None:
            if index in run_spans:
                return run_spans[index]
            if (start_index, start_cursor) in run_failures:
                return None
            if start_cursor >= len(text) or not text[start_cursor].isspace():
                return None
            run_end = start_cursor
            while run_end < len(text) and text[run_end].isspace():
                run_end += 1
            spans: dict[int, tuple[int, int]] = {}
            pos = start_cursor
            for token_index in range(start_index, len(token_ids)):
                token_spelling, _ = self._token_spelling(token_ids[token_index])
                if token_spelling.strip():
                    break
                length = self._verified_whitespace_len(
                    token_ids[token_index],
                    at_stream_start=token_index == 0 and not context_ids,
                )
                if length is None or pos + length > run_end:
                    spans = {}
                    break
                spans[token_index] = (pos, pos + length)
                pos += length
            if pos != run_end or index not in spans:
                run_failures.add((start_index, start_cursor))
                return None
            run_spans.update(spans)
            return spans[index]

        for index, spelling in unresolved:
            if failures > 4:
                break
            delta = (
                self._prefix_delta(
                    token_ids, last, index - last, context_ids, cache, True
                )
                if index > last
                else ""
            )
            through = self._prefix_delta(
                token_ids, last, index + 1 - last, context_ids, cache, True
            )
            appended = (
                through[len(delta) :]
                if delta is not None
                and through is not None
                and through.startswith(delta)
                else None
            )
            located = (
                self._piece_is_framing_marker(appended, spelling)
                if appended is not None
                else False
            )
            if (
                not spelling.strip()
                and (delta is None or not delta.strip())
                and (appended is None or not appended.strip())
            ):
                span = whitespace_run_span(index, last, cursor)
                if span is not None:
                    offsets.add(
                        (pending_len + span[0], pending_len + span[1], spelling)
                    )
                    cursor = span[1]
                    last = index + 1
                    continue
            if (
                not spelling.strip()
                and appended
                and appended.isspace()
                and delta is not None
                and text.startswith(delta, cursor)
                and (
                    cursor + len(delta) == len(text)
                    or not text[cursor + len(delta)].isspace()
                )
            ):
                # Cleanup may erase a whitespace special before
                # punctuation. It has no span to strip, so advance
                # past it without spending the bounded failure
                # budget or repeatedly decoding the growing prefix.
                cursor += len(delta)
                last = index + 1
                continue
            if (
                index == 0
                and not context_ids
                and cursor == 0
                and delta == ""
                and appended
                and located
            ):
                # A decoder that inserts the marker's contextual
                # whitespace only in a sequence decode leaves it
                # before the standalone spelling at stream start,
                # where no earlier token could have produced it.
                # The inserted whitespace merges with any the
                # spelling itself starts with, so the leading
                # run before the spelling goes with the marker.
                # A whitespace-only spelling has no such anchor:
                # the run may continue with an ordinary space
                # the stop matcher must still see, so removal
                # is bounded to the special's verified
                # contribution.
                leading = 0
                while leading < min(len(text), 1024) and text[leading].isspace():
                    leading += 1
                rest = appended.lstrip()
                if not rest:
                    verified = self._verified_whitespace_len(
                        token_ids[index], at_stream_start=True
                    )
                    if verified is not None:
                        leading = min(leading, verified)
                if text.startswith(rest, leading) and (leading or rest):
                    offsets.add(
                        (pending_len, pending_len + leading + len(rest), spelling)
                    )
                    cursor = leading + len(rest)
                    last = index + 1
                    continue
            match_len = (
                self._marker_piece_match_len(text, cursor + len(delta), appended)
                if delta is not None and appended is not None and located
                else None
            )
            if appended and appended.isspace() and delta is not None:
                # The appended piece can over- or under-count a
                # whitespace contribution the context decode
                # distorted; the verified length bounds the
                # span so a neighbouring ordinary space is not
                # stripped with the marker.
                verified = self._verified_whitespace_len(
                    token_ids[index],
                    at_stream_start=index == 0 and not context_ids,
                )
                if verified is not None:
                    start = cursor + len(delta)
                    segment = text[start : start + verified]
                    match_len = (
                        verified
                        if len(segment) == verified and not segment.strip()
                        else None
                    )
            if (
                delta is not None
                and match_len is not None
                and text.startswith(delta, cursor)
            ):
                strip_start = pending_len + cursor + len(delta)
                offsets.add((strip_start, strip_start + match_len, spelling))
                cursor += len(delta) + match_len
                last = index + 1
                continue
            # The prefix decode can distort the delta before the
            # marker (a context expansion the slice includes, a
            # singleton strip it hides) while the partition
            # cursor and the preceding tokens' spellings still
            # locate the marker piece in the text. Its verified
            # piece matching there proves the span; without it
            # a second sequence-inserted marker, or whitespace
            # markers after a split first frame, leak.
            partition_positions: list[int] = []
            if delta is not None and text.startswith(delta, cursor):
                partition_positions.append(cursor + len(delta))
            prior_spellings = "".join(
                self._verified_token_piece(
                    token_ids[prior],
                    at_stream_start=prior == 0 and not context_ids,
                )
                or self._token_spelling(token_ids[prior])[0]
                for prior in range(last, index)
            )
            if text.startswith(prior_spellings, cursor):
                partition_positions.append(cursor + len(prior_spellings))
            if index == last:
                partition_positions.append(cursor)
            verified_piece = self._verified_token_piece(
                token_ids[index],
                at_stream_start=index == 0 and not context_ids,
            )
            partition_span: tuple[int, int] | None = None
            for position in dict.fromkeys(partition_positions):
                for piece in (verified_piece, appended):
                    if (
                        piece
                        and self._piece_is_framing_marker(piece, spelling)
                        and text.startswith(piece, position)
                    ):
                        partition_span = (position, position + len(piece))
                        break
                if partition_span is not None:
                    break
            if partition_span is not None:
                offsets.add(
                    (
                        pending_len + partition_span[0],
                        pending_len + partition_span[1],
                        spelling,
                    )
                )
                cursor = partition_span[1]
                last = index + 1
                continue
            if not spelling.strip() and (appended is None or not appended.strip()):
                # Cleanup erased this whitespace-only (or empty)
                # special: it contributes no text, so resolve it
                # as zero-width instead of consuming the bounded
                # full-decode budget. The cursor must first move
                # through the verified text between the last
                # resolved token and this one: advancing only
                # ``last`` left the cursor at an earlier ordinary
                # character, so the next whitespace special was
                # judged at that stale position, also resolved
                # zero-width, and its framing space reached the
                # stop matcher. When neither the slice delta nor
                # the preceding spellings verify at the cursor,
                # the token's position is unproven and the
                # bounded full decode below decides instead.
                advanced = None
                if delta and text.startswith(delta, cursor):
                    advanced = cursor + len(delta)
                elif prior_spellings and text.startswith(prior_spellings, cursor):
                    advanced = cursor + len(prior_spellings)
                elif index == last or (not delta and not prior_spellings):
                    advanced = cursor
                if advanced is not None and (
                    advanced >= len(text) or not text[advanced].isspace()
                ):
                    offsets.add(
                        (pending_len + advanced, pending_len + advanced, spelling)
                    )
                    cursor = advanced
                    last = index + 1
                    continue
            # The bounded context distorted the slice (cleanup or a
            # byte run reaching past it); decode the full prefix.
            # Full decodes are capped too: one per unresolved token
            # would be quadratic in a long joint batch, while slice
            # validation above stays available after the cap.
            if full_decodes > 4:
                failures += 1
                continue
            full_decodes += 1
            before = self._decode_ids(context_ids + token_ids[:index])
            through_text = self._decode_ids(context_ids + token_ids[: index + 1])
            before = (
                before[len(context_text) :] if before.startswith(context_text) else None
            )
            through_text = (
                through_text[len(context_text) :]
                if through_text.startswith(context_text)
                else None
            )
            appended = (
                through_text[len(before) :]
                if before is not None
                and through_text is not None
                and through_text.startswith(before)
                else None
            )
            located = (
                self._piece_is_framing_marker(appended, spelling)
                if appended is not None
                else False
            )
            match_len = (
                self._marker_piece_match_len(text, len(before), appended)
                if before is not None and appended is not None and located
                else None
            )
            if appended and appended.isspace() and before is not None:
                verified = self._verified_whitespace_len(
                    token_ids[index],
                    at_stream_start=index == 0 and not context_ids,
                )
                if verified is not None:
                    segment = text[len(before) : len(before) + verified]
                    match_len = (
                        verified
                        if len(segment) == verified and not segment.strip()
                        else None
                    )
            if before is not None and match_len is not None and text.startswith(before):
                offsets.add(
                    (
                        pending_len + len(before),
                        pending_len + len(before) + match_len,
                        spelling,
                    )
                )
                cursor = len(before) + match_len
                last = index + 1
            else:
                failures += 1
        return frozenset(offsets)

    def _redecoded_framing_text(
        self,
        *,
        token_ids: list[int],
        excluded: set[int],
        context_ids: list[int],
        pending_text: str,
        gated_spellings: set[str],
        ordinary_tail: str,
        flush: bool,
        pre_state: tuple[bool, bool],
    ) -> str | None:
        """Filtered text if *excluded* framing ids never decoded.

        Re-decodes *token_ids* after *context_ids* without the
        excluded ids and framing-strips the result from the
        string state the original segment began in, restoring
        the live filter state afterwards. ``None`` when the
        re-decode does not extend the context decode, so no
        comparison against the streamed text is meaningful.
        """
        kept_ids = [
            token_id
            for index, token_id in enumerate(token_ids)
            if index not in excluded
        ]
        context_text = self._decode_ids(context_ids)
        full_text = self._decode_ids(context_ids + kept_ids)
        if not full_text.startswith(context_text):
            return None
        redecoded = full_text[len(context_text) :]
        post_state = (
            self._guided_framing_in_string,
            self._guided_framing_escaped,
            self._guided_framing_pending,
        )
        try:
            self._guided_framing_in_string, self._guided_framing_escaped = pre_state
            self._guided_framing_pending = ""
            marker_offsets = (
                self._framing_marker_offsets(
                    kept_ids,
                    redecoded,
                    context_ids,
                    len(pending_text),
                    gated_spellings,
                )
                if gated_spellings
                else frozenset()
            )
            stripped, _ = self._strip_guided_framing_mapped(
                pending_text + redecoded,
                flush=flush,
                ordinary_tail=ordinary_tail,
                marker_offsets=marker_offsets,
            )
        finally:
            (
                self._guided_framing_in_string,
                self._guided_framing_escaped,
                self._guided_framing_pending,
            ) = post_state
        return stripped

    def _cleanup_deleted_space_across_framing(
        self,
        *,
        token_ids: list[int],
        original_text: str,
        context_ids: list[int],
        pending_text: str,
        filtered_text: str,
        source_ends: list[int],
        gated_spellings: set[str],
        ordinary_tail: str,
        flush: bool,
        pre_state: tuple[bool, bool],
    ) -> tuple[str, list[int]]:
        """Remove spaces cleanup deletes only across a framing gap.

        Punctuation cleanup runs inside the tokenizer decode,
        before framing removal: in ``[1 <|frame|>,2]`` the
        marker separates the space from the comma, so cleanup
        keeps the space and removing the marker then leaves
        ``[1 ,2]``, where ``stop=" ,"`` truncates a complete
        array. Skipping the framing id before decoding -- the
        merge-base behaviour -- lets cleanup delete the space.
        A space before a stripped span and a non-space after it
        is therefore only a candidate: the segment is
        re-decoded without the verified framing ids in the gap
        (skipped specials whose range lies inside the stripped
        span, which the filter already proved outside a JSON
        string) and the space is removed only when that decode,
        framing-stripped again, is exactly the filtered text
        without the space. A tokenizer without cleanup, a
        second space cleanup would leave behind, and any
        context rewrite the re-decode cannot reproduce all fail
        that check and keep the original text, so an ordinary
        space a stop should match is never eaten on a guess.
        """
        pending_len = len(pending_text)
        input_text = pending_text + original_text
        joins: list[tuple[int, int, int]] = []
        for pos in range(len(filtered_text) - 1):
            if filtered_text[pos] != " " or filtered_text[pos + 1] == " ":
                continue
            space_src = source_ends[pos]
            next_src = source_ends[pos + 2] - 1
            if next_src <= space_src + 1 or space_src < pending_len:
                continue
            if (
                input_text[space_src] != " "
                or input_text[next_src] != filtered_text[pos + 1]
            ):
                continue
            joins.append((pos, space_src + 1, next_src))
        if not joins:
            return filtered_text, source_ends
        ranges = self._token_text_ranges(token_ids, original_text, None, context_ids)

        def excluded_for(subset: list[tuple[int, int, int]]) -> set[int]:
            excluded: set[int] = set()
            for _, gap_start, gap_end in subset:
                start = gap_start - pending_len
                end = gap_end - pending_len
                for index, (token_id, (range_start, range_end)) in enumerate(
                    zip(token_ids, ranges)
                ):
                    if (
                        start <= range_start
                        and range_end <= end
                        and self._skipped_token_spelling(token_id) is not None
                    ):
                        excluded.add(index)
            return excluded

        def probe(excluded: set[int], expected: str) -> bool:
            return (
                self._redecoded_framing_text(
                    token_ids=token_ids,
                    excluded=excluded,
                    context_ids=context_ids,
                    pending_text=pending_text,
                    gated_spellings=gated_spellings,
                    ordinary_tail=ordinary_tail,
                    flush=flush,
                    pre_state=pre_state,
                )
                == expected
            )

        def without_spaces(text: str, positions: list[int]) -> str:
            removed = set(positions)
            return "".join(
                char for index, char in enumerate(text) if index not in removed
            )

        positions = [pos for pos, _, _ in joins]
        excluded = excluded_for(joins)
        if excluded and probe(excluded, without_spaces(filtered_text, positions)):
            ends = list(source_ends)
            for pos in sorted(positions, reverse=True):
                del ends[pos + 1]
            return without_spaces(filtered_text, positions), ends
        if len(joins) > 4:
            # One cumulative re-decode above is the bounded
            # check for a long segment; probing every join in
            # turn would re-decode the segment per join.
            return filtered_text, source_ends
        text = filtered_text
        ends = list(source_ends)
        accepted: set[int] = set()
        shift = 0
        for join in joins:
            pos = join[0] - shift
            join_excluded = excluded_for([join])
            if not join_excluded:
                continue
            expected = text[:pos] + text[pos + 1 :]
            if probe(accepted | join_excluded, expected):
                text = expected
                del ends[pos + 1]
                accepted |= join_excluded
                shift += 1
        return text, ends

    def _track_cleanup_join_across_segments(
        self,
        *,
        token_ids: list[int],
        original_text: str,
        context_ids: list[int],
        pending_text: str,
        filtered_text: str,
        source_ends: list[int],
        gated_spellings: set[str],
        ordinary_tail: str,
        flush: bool,
        pre_state: tuple[bool, bool],
        display_base: int,
    ) -> None:
        """Remember a trailing space a framing gap may separate.

        The same cleanup join split across batches -- ``[1 ``
        and the framing id in one, ``,2]`` in the next, or the
        framing id opening the next batch -- cannot remove the
        space, which the earlier delta already produced. It can
        still stop the artificial ``" ,"`` from matching: when
        punctuation arrives after a stripped framing gap, the
        combined segments are re-decoded without the framing
        ids exactly as in
        :meth:`_cleanup_deleted_space_across_framing`, and only
        a proven cleanup deletion suppresses a stop match
        starting at that space's display offset. The streamed
        text keeps the space (valid JSON whitespace); a
        tokenizer without cleanup, an ordinary comma after an
        ordinary space, and any re-decode that cannot reproduce
        the streamed text all leave stop matching untouched.
        Only requests whose stop strings could match across
        the join retain the candidate segment.
        """
        if not any(
            stop.startswith(" ") and len(stop) > 1 for stop in self._stop_strings
        ):
            self._cleanup_join_candidate = None
            return
        pending_len = len(pending_text)
        processed_end = (
            pending_len + len(original_text) - len(self._guided_framing_pending)
        )
        ranges: list[tuple[int, int]] | None = None

        def excluded_in(gap_start: int, gap_end: int) -> set[int]:
            nonlocal ranges
            if ranges is None:
                ranges = self._token_text_ranges(
                    token_ids, original_text, None, context_ids
                )
            return {
                index
                for index, (token_id, (range_start, range_end)) in enumerate(
                    zip(token_ids, ranges)
                )
                if gap_start - pending_len <= range_start
                and range_end <= gap_end - pending_len
                and self._skipped_token_spelling(token_id) is not None
            }

        candidate = self._cleanup_join_candidate
        if candidate is not None:
            if not filtered_text:
                if flush:
                    self._cleanup_join_candidate = None
                    return
                offset = len(candidate["ids"])
                candidate["excluded"] |= {
                    offset + index for index in excluded_in(pending_len, processed_end)
                }
                candidate["ids"] = candidate["ids"] + token_ids
                candidate["gated"] |= gated_spellings
                candidate["has_gap"] = (
                    candidate["has_gap"]
                    or processed_end > pending_len
                    or bool(self._guided_framing_pending)
                )
                return
            leading_gap_end = source_ends[1] - 1 if len(source_ends) > 1 else 0
            if filtered_text[0] != " " and (
                candidate["has_gap"] or leading_gap_end > 0
            ):
                offset = len(candidate["ids"])
                excluded = candidate["excluded"] | {
                    offset + index for index in excluded_in(0, leading_gap_end)
                }
                expected = candidate["filtered"] + filtered_text
                space_pos = len(candidate["filtered"]) - 1
                expected = expected[:space_pos] + expected[space_pos + 1 :]
                if (
                    self._redecoded_framing_text(
                        token_ids=candidate["ids"] + token_ids,
                        excluded=excluded,
                        context_ids=candidate["context_ids"],
                        pending_text=candidate["pending_text"],
                        gated_spellings=candidate["gated"] | gated_spellings,
                        ordinary_tail=ordinary_tail,
                        flush=flush,
                        pre_state=candidate["pre_state"],
                    )
                    == expected
                ):
                    self._cleanup_suppressed_stop_offsets.add(candidate["space_offset"])
            self._cleanup_join_candidate = None
        if flush or not filtered_text.endswith(" "):
            return
        input_text = pending_text + original_text
        space_src = source_ends[-2] if len(source_ends) >= 2 else 0
        if space_src >= len(input_text) or input_text[space_src] != " ":
            return
        trailing_gap = processed_end > space_src + 1
        self._cleanup_join_candidate = {
            "ids": list(token_ids),
            "context_ids": list(context_ids),
            "excluded": (
                excluded_in(space_src + 1, processed_end) if trailing_gap else set()
            ),
            "filtered": filtered_text,
            "space_offset": display_base + len(filtered_text) - 1,
            "pending_text": pending_text,
            "pre_state": pre_state,
            "gated": set(gated_spellings),
            "has_gap": trailing_gap,
        }

    def _strip_guided_framing_mapped(
        self,
        text: str,
        *,
        flush: bool = False,
        ordinary_tail: str = "",
        marker_offsets: frozenset[tuple[int, int, str]] = frozenset(),
    ) -> tuple[str, list[int]]:
        """Strip framing special tokens outside JSON strings.

        Only used for guided-JSON content (see __init__): markers inside a
        JSON string value are data, markers outside it are framing. A
        trailing partial marker is held back until the next delta decides
        whether it completes, unless *flush* ends the stream or the
        partial suffix was spelled by the segment's trailing ordinary
        tokens (*ordinary_tail* is their combined spelling) and every
        marker it could complete is an ordinary spelling: a special
        token decodes atomically, so a lone ``[`` from an ordinary
        token starts a JSON array even when a registered special token
        such as ``[gMASK]`` starts with the same character, and
        buffering it would delay the first streamed content.

        Returns the filtered text and, for each filtered length, the
        offset just past that prefix in the unfiltered input (including
        any held partial marker prepended from the previous delta), so
        stop matching on filtered text can retain original offsets for
        usage and logprobs.
        """
        # The marker index is cached across deltas: rebuilding
        # it per delta over every registered marker made a
        # stream of one-marker batches quadratic in the marker
        # count, and scanning every same-first-character
        # spelling at each position made one batch of distinct
        # markers quadratic the other way. Only markers that
        # strip by spelling join the match trie, which walks
        # only the text present; the partial-tail check uses
        # prefix hashes instead of a second trie walk, for
        # the reason below.
        offset_spellings = {spelling for _, _, spelling in marker_offsets if spelling}
        # A marker ordinary text could spell (a special token
        # spelled "]]", "1" or "true", say) cannot be told apart
        # from the same characters spelled by ordinary tokens, and
        # stripping by spelling silently rewrites valid JSON -- a
        # registered "1" turned an ordinary 12 into 2. Such a
        # marker is framing only at an offset its special token
        # actually generated (*marker_offsets*, in coordinates
        # including any held text prepended below). A marker using
        # a character guided JSON cannot contain outside a string
        # ("<|im_end|>") cannot collide there, so it still strips
        # by spelling -- unless it also contains a quote, which
        # lets it cross into a string value where those characters
        # are ordinary data ('"<tag>"'), or its spelling composes
        # from a shorter special plus ordinary JSON text. A
        # structural-only marker also never holds a partial tail
        # back, since a lone ordinary bracket is JSON, not half a
        # marker, so it joins neither match index: an all-space
        # special of length m in the trie restarted its walk at
        # every one of n ordinary spaces between JSON elements,
        # an O(n * min(n, m)) flush even when the special id
        # never appeared, for a spelling that only ever strips
        # through a verified offset. Newly discovered spellings
        # join the cached index in place; rebuilding it whenever
        # one marker is learned made a stream of distinct
        # one-marker batches quadratic.
        cached = self._guided_framing_index(offset_spellings)
        (
            _markers,
            marker_trie,
            max_marker_len,
            prefix_hashes,
            match_hashes,
            prefix_nodes,
            *_index_rest,
        ) = cached
        # Proven marker spans strip whole, contextual whitespace
        # included, at exactly the offset their token generated.
        offset_strips: dict[int, int] = {}
        for strip_start, strip_end, _ in marker_offsets:
            if strip_end > offset_strips.get(strip_start, strip_start):
                offset_strips[strip_start] = strip_end
        offset_strip_starts = sorted(offset_strips)
        # No early return when the marker set is still empty: an early
        # chunk can open a JSON string before the first unlisted
        # special token is learned, and the quote/escape state must be
        # tracked from the first chunk or that token is later stripped
        # as framing from inside the string (and the closing quote is
        # then read as an opener, letting trailing framing through).
        text = self._guided_framing_pending + text
        self._guided_framing_pending = ""
        # Positions whose suffix could be a marker split
        # across deltas, found by hashing the bounded tail
        # window's suffixes backwards in one pass. Only a
        # suffix shorter than the longest marker can be a
        # split marker, so the window is that long however
        # large the batch is; checking each position in it
        # with a trie walk was quadratic when the tail was a
        # run of one ordinary character a gated marker is
        # spelled with. Each candidate keeps its suffix hash
        # for the ordinary-tail comparison below, which
        # would otherwise slice and compare the whole suffix
        # at every candidate position in such a run.
        hold_candidates: dict[int, tuple[bool, str, int]] = {}
        ordinary_tail_hashes: dict[int, int] = {}
        bracket_suffix_len = 0
        if not flush and max_marker_len > 1 and prefix_hashes:
            window_start = max(0, len(text) - max_marker_len + 1)
            suffix_hash = 0
            suffix_hash2 = 0
            for pos in range(len(text) - 1, window_start - 1, -1):
                suffix_hash = (ord(text[pos]) + 131 * suffix_hash) & 0xFFFFFFFFFFFFFFFF
                suffix_hash2 = (
                    ord(text[pos]) + 137 * suffix_hash2
                ) & 0xFFFFFFFFFFFFFFFF
                suffix_len = len(text) - pos
                if suffix_len < max_marker_len:
                    entry = prefix_hashes.get((suffix_len, suffix_hash))
                    if entry is not None:
                        # One entry per distinct prefix, however
                        # many markers share it; the second hash
                        # separates a collision from a shared
                        # prefix, so only a genuine double
                        # collision reaches the exact comparison.
                        nodes = [
                            prefix_nodes[node_id]
                            for node_id in entry
                            if prefix_nodes[node_id][3] == suffix_hash2
                        ]
                        if len(nodes) == 1:
                            node = nodes[0]
                            hold_candidates[pos] = (
                                node[0] == node[1],
                                node[2],
                                suffix_hash,
                            )
                        elif nodes:
                            exact = [
                                node
                                for node in nodes
                                if text[pos:] == node[2][:suffix_len]
                            ]
                            if exact:
                                hold_candidates[pos] = (
                                    all(node[0] == node[1] for node in exact),
                                    exact[0][2],
                                    suffix_hash,
                                )
            if hold_candidates and ordinary_tail:
                tail_hash = 0
                for suffix_len in range(
                    1, min(len(ordinary_tail), max_marker_len - 1) + 1
                ):
                    tail_hash = (
                        ord(ordinary_tail[-suffix_len]) + 131 * tail_hash
                    ) & 0xFFFFFFFFFFFFFFFF
                    ordinary_tail_hashes[suffix_len] = tail_hash
            if hold_candidates:
                while (
                    bracket_suffix_len < max_marker_len - 1
                    and bracket_suffix_len < len(text)
                    and text[-1 - bracket_suffix_len] in "[{"
                ):
                    bracket_suffix_len += 1
        out: list[str] = []
        source_ends = [0]
        # Rolling hashes of the text, built only if a match
        # walk runs long (below): a non-gated marker spelled
        # with a long ordinary prefix before its distinctive
        # character (``aaa...<|x|>``) restarted that walk at
        # every character of an ordinary run, the same
        # quadratic as the structural spelling, one index
        # over. Past a bounded walk the remaining lengths
        # are checked by hash and verified exactly, so the
        # walk's cost per position is bounded however long
        # the shared prefix is; distinct short markers keep
        # the trie walk that made them linear.
        text_hashes: list[int] | None = None
        inverse_powers: list[int] | None = None
        i = 0
        while i < len(text):
            if self._guided_framing_in_string:
                char = text[i]
                out.append(char)
                source_ends.append(i + 1)
                if self._guided_framing_escaped:
                    self._guided_framing_escaped = False
                elif char == "\\":
                    self._guided_framing_escaped = True
                elif char == '"':
                    self._guided_framing_in_string = False
                i += 1
                continue
            strip_end = offset_strips.get(i)
            if strip_end is not None and strip_end > i:
                i = strip_end
                continue
            # A spelling match must not cross the start of a
            # verified marker span: punctuation cleanup can
            # delete a verified marker's whitespace edge, so
            # ordinary text before it plus the marker plus the
            # following punctuation spells a longer registered
            # marker in the batch text even though the
            # standalone spellings do not compose, and matching
            # across the span ate the ordinary text and the
            # punctuation. The verified span strips on its
            # own when the scan reaches it.
            match_limit = len(text)
            if offset_strip_starts:
                next_strip = bisect_right(offset_strip_starts, i)
                if next_strip < len(offset_strip_starts):
                    match_limit = offset_strip_starts[next_strip]
            node = marker_trie.get(text[i])
            matched = None
            if node is not None:
                # Longest non-gated marker starting here, by
                # walking the text present, bounded as above.
                cursor = i
                while True:
                    cursor += 1
                    if "" in node and cursor <= match_limit:
                        matched = node[""]
                    if (
                        cursor >= len(text)
                        or cursor >= match_limit
                        or text[cursor] not in node
                    ):
                        break
                    branch = node.get(None) if cursor - i >= 32 else None
                    if branch is not None:
                        if branch[1] is None:
                            branch[1] = sorted(branch[0], reverse=True)
                        long_lengths = branch[1]
                        if text_hashes is None:
                            text_hashes = [0]
                            inverse_powers = [1]
                            power = 1
                            inverse_power = 1
                            inverse_base = pow(131, -1, 1 << 64)
                            for char in text:
                                text_hashes.append(
                                    (text_hashes[-1] + ord(char) * power)
                                    & 0xFFFFFFFFFFFFFFFF
                                )
                                power = power * 131 & 0xFFFFFFFFFFFFFFFF
                                inverse_power = (
                                    inverse_power * inverse_base & 0xFFFFFFFFFFFFFFFF
                                )
                                inverse_powers.append(inverse_power)
                        for length in long_lengths:
                            if i + length > match_limit:
                                continue
                            substring_hash = (
                                text_hashes[i + length] - text_hashes[i]
                            ) * inverse_powers[i] & 0xFFFFFFFFFFFFFFFF
                            for marker in match_hashes.get(
                                (length, substring_hash), ()
                            ):
                                if text.startswith(marker, i):
                                    matched = marker
                                    break
                            if matched is not None and len(matched) == length:
                                break
                        break
                    node = node[text[cursor]]
            if matched is not None:
                i += len(matched)
                continue
            candidate = hold_candidates.get(i)
            if candidate is not None:
                all_gated, representative, suffix_hash = candidate
                suffix_len = len(text) - i
                ordinary_exception = ordinary_tail_hashes.get(
                    suffix_len
                ) == suffix_hash and (suffix_len <= bracket_suffix_len or all_gated)
                # A suffix containing a proven gated special is
                # not held: any longer marker it could complete
                # in a later delta is composed from that special
                # and the text around it, so it strips only at
                # its own offset and the ordinary text here is
                # content. Holding the suffix instead carried
                # the gated spelling into the next delta without
                # its offset, where it leaked as content.
                strip_inside = bisect_right(offset_strip_starts, i) < len(
                    offset_strip_starts
                )
                if (
                    not ordinary_exception
                    and not strip_inside
                    and text[i:] == representative[:suffix_len]
                ):
                    # Possible marker split across deltas; wait
                    # for the rest. The hash hit is verified
                    # against a marker sharing the prefix, so a
                    # collision holds nothing.
                    self._guided_framing_pending = text[i:]
                    break
            char = text[i]
            out.append(char)
            source_ends.append(i + 1)
            if char == '"':
                self._guided_framing_in_string = True
            i += 1
        return "".join(out), source_ends

    def _process_text(
        self,
        delta_text: str,
        finish_reason: str | None,
        markers: list[str],
        *,
        framing_stripped: bool = False,
    ) -> dict[str, Any] | None:
        """Run already stop-filtered text through reasoning and tool parsing.

        *markers* are the delimiters whose token id *delta_text* carries.
        """
        if self._fast_plain_text:
            if self._strip_guided_framing_markers and not framing_stripped:
                delta_text = self._strip_guided_framing(
                    delta_text, flush=finish_reason is not None
                )
            if delta_text:
                return {
                    "index": 0,
                    "delta": self._with_initial_role({"content": delta_text}),
                    "finish_reason": finish_reason,
                    "logprobs": self._take_pending_logprobs(),
                }
            elif finish_reason:
                return {
                    "index": 0,
                    "delta": self._with_initial_role({}),
                    "finish_reason": finish_reason,
                    "logprobs": self._take_pending_logprobs(),
                }
            return None

        # -- Reasoning parsing --
        reasoning_text = None
        normal_text = delta_text

        if self.reasoning_parser and (delta_text or finish_reason):
            reasoning_text, normal_text = self._parse_reasoning_delta(
                delta_text, finish_reason
            )

        # -- Tool call parsing (accumulate deltas) --
        content_text = normal_text
        parser_text = normal_text
        if self.tool_call_parser and self._marker_by_id:
            parser_text, content_text = self._gate_tool_parser_text(
                normal_text, markers, finish_reason
            )

        if self.tool_call_parser and parser_text:
            # Accumulate raw text for finish-time re-parse.
            self._tool_text_parts.append(parser_text)

            if self._is_json_array_parser:
                result = self.tool_call_parser.parse_streaming_increment(
                    parser_text, self._sglang_tools
                )
                parsed_text, tool_calls = result.normal_text, result.calls
            else:
                parsed_text, tool_calls = self._parse_tool_call_chunk(parser_text)
            content_text = parsed_text
            if self._is_json_array_parser:
                # Forced calls may use native markup when JSON guidance is not
                # enforced. Hold it for finish-time recovery, not answer text.
                content_text = ""

            for tc in tool_calls:
                idx = tc.tool_index
                if idx not in self._tool_call_ids:
                    self._tool_call_ids[idx] = self._tool_call_id(tc.name or "", idx)
                if tc.name:
                    self._tool_call_names[idx] = tc.name
                if tc.parameters:
                    self._tool_call_args.setdefault(idx, []).append(tc.parameters)

        # -- Assemble delta --
        delta: dict[str, Any] = {}
        has_content = False

        if content_text:
            delta["content"] = content_text
            has_content = True
        if reasoning_text:
            if self._separate_reasoning:
                delta["reasoning_content"] = reasoning_text
            else:
                delta["content"] = reasoning_text + (delta.get("content") or "")
            has_content = True

        # On finish, re-parse the full accumulated text to recover tool
        # calls or arguments that the streaming parser missed.
        #
        # The streaming parser (BaseFormatDetector.parse_streaming_increment)
        # processes at most one event per invocation — a tool name OR an
        # argument diff — and the post-processor calls it once per token
        # batch.  When multiple tool calls arrive together or the complete
        # JSON lands in a single chunk, later calls (or arguments) may
        # never be detected during streaming.
        #
        # The re-parse uses the accumulated text (not the parser's internal
        # _buffer, which is consumed during streaming) and assigns
        # sequential indices to match the OpenAI API convention.
        if (
            finish_reason
            and self.tool_call_parser is not None
            and self._tool_text_parts
        ):
            # Purge streaming results that don't match any known tool.
            # When guided decoding is not enforced the streaming parser
            # can misidentify words in the prompt (e.g. a person's name)
            # as function names.
            full_text = "".join(self._tool_text_parts)
            # JSON-looking or model-native tool output stays hidden if recovery fails.
            tool_markup = bool(
                re.match(r'\s*(?:\[\s*(?:\{|]|$)|\{\s*(?:"|}|$))', full_text)
            )
            known_names = (
                {self._named_tool}
                if self._named_tool is not None
                else (
                    {t.function.name for t in self._sglang_tools}
                    if self._sglang_tools
                    else set()
                )
            )
            if known_names:
                for idx in list(self._tool_call_names):
                    if self._tool_call_names[idx] not in known_names:
                        del self._tool_call_names[idx]
                        self._tool_call_ids.pop(idx, None)
                        self._tool_call_args.pop(idx, None)

            # Discard malformed (non-JSON) argument fragments that the
            # streaming parser accumulated from mixed content.
            for idx in list(self._tool_call_args):
                combined = "".join(self._tool_call_args[idx])
                if combined:
                    try:
                        json.loads(combined)
                    except (json.JSONDecodeError, ValueError):
                        del self._tool_call_args[idx]

            missing_names = not self._tool_call_names
            missing_args = any(
                idx not in self._tool_call_args for idx in self._tool_call_names
            )
            should_reparse = False
            # A complete early call does not prove streaming saw the whole array.
            # A call released whole by the delimiter gate reaches the
            # streaming parser in one chunk, and that parser reports one
            # event per chunk, so the full text is authoritative.
            if (
                self._is_json_array_parser
                or missing_names
                or missing_args
                or self._released_whole_call
            ):
                # Skip the re-parse when the accumulated text has no
                # tool-call markers.  Avoids wasted `parse_non_stream`
                # work on plain-text responses (common when tools are
                # offered but the model replies without calling any) and
                # guards against detectors that raise on arbitrary input.
                should_reparse = bool(full_text) and (
                    self._is_json_array_parser
                    or self.tool_call_parser.has_tool_call(full_text)
                )

            if should_reparse:
                if self._is_json_array_parser:
                    if (
                        self._named_zero_arg_tool is not None
                        and full_text.strip() == "{}"
                    ):
                        final_calls = [
                            ToolCallItem(
                                tool_index=0,
                                name=self._named_zero_arg_tool,
                                parameters="{}",
                            )
                        ]
                    else:
                        final_calls = _parse_json_array_buffer(full_text)
                    # Secondary fallback: when guided decoding did not
                    # constrain the output (e.g. the backend doesn't
                    # support it), the model may have produced tool calls
                    # in its native format.  Try the model-specific
                    # parser so we don't silently drop them.
                    if (
                        not final_calls
                        and self._tool_call_parser_name
                        and self._sglang_tools
                        # Both Hunyuan dialects start with this prefix. Avoid
                        # scanning the tokenizer vocabulary for ordinary text.
                        and (
                            self._tool_call_parser_name != "hunyuan"
                            or "<tool_calls" in full_text
                        )
                    ):
                        try:
                            fcp = FunctionCallParser(
                                tools=self._sglang_tools,
                                tool_call_parser=self._tool_call_parser_name,
                                **_parser_tokenizer_kwargs(
                                    FunctionCallParser, self.tokenizer
                                ),
                            )
                            native_tool_markup = fcp.has_tool_call(full_text)
                            tool_markup = tool_markup or native_tool_markup
                            if native_tool_markup:
                                _, final_calls = fcp.parse_non_stream(full_text)
                        except (
                            ValueError,
                            KeyError,
                            json.JSONDecodeError,
                            IndexError,
                        ) as e:
                            # Fallback path: model-native tool-call text is
                            # malformed. Log and return no tool calls rather
                            # than crashing the whole response — the primary
                            # JSON-array path has already failed, and the
                            # normal text is still usable.
                            logger.warning(
                                "Native tool-call fallback parse failed (parser=%r): %s",
                                self._tool_call_parser_name,
                                e,
                            )
                            final_calls = []
                else:
                    _, final_calls = self.tool_call_parser.parse_non_stream(full_text)
                # Filter to known tool names (reuse set from above).
                if known_names:
                    final_calls = [tc for tc in final_calls if tc.name in known_names]
                # Re-index sequentially so repeated calls to the same
                # tool get distinct indices (parse_non_stream may assign
                # indices based on the tool-definition position instead).
                # When the re-parse returns results, it is authoritative:
                # clear streaming state first so we don't mix a name from
                # the re-parse with args from streaming at the same index.
                if final_calls:
                    self._tool_call_ids.clear()
                    self._tool_call_names.clear()
                    self._tool_call_args.clear()
                    for seq_idx, tc in enumerate(final_calls):
                        self._tool_call_ids[seq_idx] = self._tool_call_id(
                            tc.name or "", seq_idx
                        )
                        if tc.name:
                            self._tool_call_names[seq_idx] = tc.name
                        if tc.parameters:
                            self._tool_call_args[seq_idx] = [tc.parameters]

            # Do not emit partial tool calls. A streaming parser can detect a
            # tool name before the model finishes malformed JSON; if the
            # finish-time re-parse cannot recover valid arguments, treat the
            # response as plain text instead of surfacing name + empty args.
            dropped_names = []
            for idx in list(self._tool_call_names):
                if not "".join(self._tool_call_args.get(idx, [])):
                    dropped_names.append(self._tool_call_names[idx])
                    del self._tool_call_names[idx]
                    self._tool_call_ids.pop(idx, None)
                    self._tool_call_args.pop(idx, None)
            if dropped_names:
                logger.warning(
                    "Dropping incomplete SGLang tool calls with no valid arguments: %s",
                    dropped_names,
                )

            if self._is_json_array_parser and not self._tool_call_names:
                # Preserve the zero-argument fallback; other forced choices restore
                # only ordinary text, never unrecovered tool markup.
                restore_text = (
                    full_text.strip() != "{}"
                    if self._named_zero_arg_tool is not None
                    else not tool_markup
                )
                if restore_text:
                    delta["content"] = (delta.get("content") or "") + full_text
                    has_content = True

        if finish_reason and self._tool_call_names:
            tool_calls_out: list[dict[str, Any]] = []
            for output_index, idx in enumerate(sorted(self._tool_call_names)):
                tool_calls_out.append(
                    {
                        "index": output_index,
                        "id": self._tool_call_ids[idx],
                        "type": "function",
                        "function": {
                            "name": self._tool_call_names[idx],
                            "arguments": "".join(self._tool_call_args.get(idx, [])),
                        },
                    }
                )
            delta["tool_calls"] = tool_calls_out
            has_content = True

        # Rewrite finish_reason "stop" → "tool_calls" when tool calls were
        # detected, matching the OpenAI API spec and official SGLang behaviour.
        effective_finish = finish_reason
        if finish_reason == "stop" and self._tool_call_names:
            effective_finish = "tool_calls"

        if has_content or effective_finish:
            return {
                "index": 0,
                "delta": self._with_initial_role(delta),
                "finish_reason": effective_finish,
                "logprobs": self._take_pending_logprobs(),
            }

        return None

    def _process_recipe_output(
        self, token_ids: list[int], finish_reason: str | None, stop_reason: Any
    ) -> dict[str, Any] | None:
        assert self._recipe_parser is not None
        if finish_reason is None:
            piece = self._recipe_parser.feed(token_ids)
        else:
            # Token-stop suffixes have already been removed above; string stops
            # must be cut in the native parser before it interprets their IDs.
            piece = self._recipe_parser.finish(
                token_ids,
                {
                    "type": finish_reason,
                    "matched": stop_reason if isinstance(stop_reason, str) else None,
                },
                keep_matched_stop=self._no_stop_trim
                or (
                    isinstance(stop_reason, str)
                    and stop_reason in self._tool_close_literals
                ),
            )
        delta: dict[str, Any] = {}
        if piece.content:
            delta["content"] = piece.content
        if piece.reasoning:
            delta["reasoning_content"] = piece.reasoning
        calls: dict[int, dict[str, Any]] = {}
        for call in piece.tool_calls:
            item = calls.setdefault(
                call.index, {"index": call.index, "function": {"arguments": []}}
            )
            function = item["function"]
            function["arguments"].append(call.arguments)
            if call.name is not None:
                self._tool_call_names[call.index] = call.name
                item.update(
                    id=self._tool_call_id(call.name, call.index), type="function"
                )
                function["name"] = call.name
        if calls:
            for item in calls.values():
                function = item["function"]
                function["arguments"] = "".join(function["arguments"])
            delta["tool_calls"] = list(calls.values())
        if finish_reason == "stop" and self._tool_call_names:
            finish_reason = "tool_calls"
        if not delta and finish_reason is None:
            return None
        return {
            "index": 0,
            "delta": self._with_initial_role(delta),
            "finish_reason": finish_reason,
            "logprobs": self._take_pending_logprobs(),
        }
