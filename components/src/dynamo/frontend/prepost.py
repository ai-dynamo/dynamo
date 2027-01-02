#  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#  SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import logging
import os
import re
import weakref
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from copy import copy, deepcopy
from dataclasses import dataclass
from functools import lru_cache, partial
from typing import TYPE_CHECKING, Any, Protocol, TypeGuard, cast

from vllm.entrypoints.generate.base.protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
)
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionNamedFunction,
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionRequest,
    ChatCompletionToolsParam,
)
from vllm.parser.engine.adapters import ParserEngineToolAdapter
from vllm.parser.engine.parser_engine import ParserEngine
from vllm.reasoning import ReasoningParser
from vllm.reasoning.glm47_moe_reasoning_parser import Glm47MoeParserReasoningAdapter
from vllm.renderers import ChatParams
from vllm.renderers.chat_utils import make_tool_call_id
from vllm.renderers.hf import resolve_chat_template
from vllm.sampling_params import SamplingParams
from vllm.tokenizers import TokenizerLike
from vllm.tool_parsers import ToolParser
from vllm.tool_parsers.structural_tag_registry import (
    get_model_structural_tag,
    limit_to_single_tool_call,
)
from vllm.tool_parsers.utils import get_json_schema_from_tools
from vllm.utils.async_utils import make_async
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.detokenizer import IncrementalDetokenizer
from vllm.v1.structured_output.backend_xgrammar import (
    has_xgrammar_unsupported_json_features,
)
from xgrammar import StructuralTag

from dynamo.common.utils.guided_json import (
    admits_only_empty_object,
    build_required_tool_schema,
    reject_nonprogressing_guided_json_ref_cycles,
)
from dynamo.common.utils.structural_tag import (
    structural_tag_backend_compatible,
    structural_tag_backend_error,
    supports_structural_tag_format,
)
from dynamo.llm.exceptions import InvalidArgument

from .prompt_token_ids import (
    apply_kimi_k3_tool_result_indices,
    truncate_prompt_token_ids,
)
from .responses_history import responses_history_template, responses_tools_request
from .structural_tag_policy import (
    ToolChoiceKind,
    effective_tool_strict,
    guidance_tool_schema,
    should_attempt_structural_tag,
)
from .thinking import (
    apply_default_thinking_mode_to_template_kwargs,
    glm_prompt_reasoning_open,
)
from .token_id_prefix import TokenIdPrefix
from .utils import PreprocessError, legacy_guided_decoding

if TYPE_CHECKING:
    from vllm.config import ModelConfig

logger = logging.getLogger(__name__)


class _Renderer(Protocol):
    """Structural type for vLLM's chat-template renderer."""

    async def render_messages_async(
        self, messages: Any, params: ChatParams
    ) -> tuple[Any, dict[str, Any]]:
        ...


class _EngineBasedStreamingParser(Protocol):
    engine_based_streaming: bool

    def finish_streaming(self) -> DeltaMessage | None:
        ...


@dataclass
class PreprocessResult:
    request_for_sampling: ChatCompletionRequest
    tool_parser: ToolParser | None
    chat_template_kwargs: dict[str, Any]
    engine_prompt: dict[str, Any]
    prompt_token_ids: list[int]
    guided_decoding: dict[str, Any] | None = None
    uses_dynamo_json_tool_call_fallback: bool = False


# One executor per live tokenizer. The id-keyed registry stores only a weak
# reference to the tokenizer, and every lookup verifies object identity. This
# avoids both id reuse and WeakKeyDictionary's referent-based equality.
_ASYNC_TOKENIZER_EXECUTORS: dict[
    int, tuple[weakref.ReferenceType[TokenizerLike], ThreadPoolExecutor]
] = {}
# Fallback for tokenizers that do not support weak references; retains
# entries for the process lifetime (the previous behavior for all tokenizers).
# The tokenizer is stored alongside its executor so its id() cannot be
# recycled by a different tokenizer while the entry lives.
_STRONG_ASYNC_TOKENIZER_EXECUTORS: dict[
    int, tuple[TokenizerLike, ThreadPoolExecutor]
] = {}
SKIP_REQUEST_VALIDATION = os.getenv("DYN_VLLM_SKIP_REQUEST_VALIDATION", "1") == "1"


def _evict_async_tokenizer_executor(
    key: int,
    executor: ThreadPoolExecutor,
    tokenizer_ref: weakref.ReferenceType[TokenizerLike],
) -> None:
    entry = _ASYNC_TOKENIZER_EXECUTORS.get(key)
    if entry is not None and entry[0] is tokenizer_ref:
        del _ASYNC_TOKENIZER_EXECUTORS[key]
    # The tokenizer's last reference may be released by this executor's own
    # worker, so shutdown must not try to join the current thread.
    executor.shutdown(wait=False)


def _reject_non_finite_json(value: str) -> Any:
    raise ValueError(f"non-finite JSON number: {value}")


def _is_named_tool_choice(tool_choice: Any) -> bool:
    """True only for a well-formed named tool choice.

    tool_choice arrives either validated (ChatCompletionNamedToolChoiceParam) or,
    on the DYN_VLLM_SKIP_REQUEST_VALIDATION fast path, as the raw client dict, so
    both shapes are checked. Testing only `not isinstance(tool_choice, str)` would
    classify malformed values such as {} or {"type": "function"} as a forced tool
    choice, which then gates the conflict check below.
    """
    if isinstance(tool_choice, ChatCompletionNamedToolChoiceParam):
        return bool(tool_choice.function.name)
    if isinstance(tool_choice, dict):
        function = tool_choice.get("function")
        return (
            tool_choice.get("type") == "function"
            and isinstance(function, dict)
            and bool(function.get("name"))
        )
    return False


def _named_tool_choice_name(tool_choice: Any) -> str | None:
    """The function a named tool choice selects, or None for any other choice."""
    if not _is_named_tool_choice(tool_choice):
        return None
    if isinstance(tool_choice, ChatCompletionNamedToolChoiceParam):
        return tool_choice.function.name
    return tool_choice["function"]["name"]


# Parsers that write their own markup do not bound the tool name, so cap what
# a drop warning copies from model output.
_MAX_LOGGED_TOOL_NAME_CHARS = 64
_MAX_LOGGED_TOOL_NAMES = 4


def _tool_name_for_log(name: str) -> str:
    if len(name) <= _MAX_LOGGED_TOOL_NAME_CHARS:
        return repr(name)
    return f"{name[:_MAX_LOGGED_TOOL_NAME_CHARS]!r}... ({len(name)} chars)"


def _is_forced_tool_choice(tool_choice: Any) -> bool:
    return tool_choice == "required" or _is_named_tool_choice(tool_choice)


def _typed_tool_choice(tool_choice: Any) -> Any:
    """Normalize a raw named tool choice into the type vLLM's helpers expect.

    vLLM's get_json_schema_from_tools only recognizes a typed
    ChatCompletionNamedToolChoiceParam. On the DYN_VLLM_SKIP_REQUEST_VALIDATION
    fast path tool_choice can still be the raw client dict when the request
    already carries typed tools, and that helper silently returns None for it --
    leaving a named forced tool call with no constraint at all, which is the
    defect this whole path exists to fix. Callers reach this only after
    _is_named_tool_choice has confirmed the shape, so the name is present.
    """
    if isinstance(tool_choice, dict):
        return ChatCompletionNamedToolChoiceParam(
            type="function",
            function=ChatCompletionNamedFunction(name=tool_choice["function"]["name"]),
        )
    return tool_choice


def _has_explicit_output_constraint(request: ChatCompletionRequest) -> bool:
    """Whether the caller set a constraint over the whole generated token stream.

    CONTENT response_format variants (json_object, json_schema) are deliberately
    excluded. The OpenAI spec scopes those to the message the model returns to the
    user, "rather than when the model calls a tool", so a forced tool choice makes
    them unenforceable rather than contradictory -- vLLM drops them for exactly
    this case in ToolParser.adjust_request (response_format = None).

    response_format={"type": "structural_tag"} is NOT a content format: vLLM
    normalizes it into structured_outputs.structural_tag, a grammar over the whole
    token stream, which is the same slot the tool grammar needs. It is counted
    here so a forced choice rejects it instead of silently discarding it.

    guided_* and an explicit structured_outputs have no content scoping either.
    """
    if request.structured_outputs is not None:
        return True
    # Reads response_format too, so this catches the structural_tag variant
    # regardless of which field the caller used to express it.
    extracted = request.extract_structured_outputs()
    if extracted is not None and extracted.structural_tag is not None:
        return True
    request_extra = request.model_extra or {}
    if request_extra.get("guided_choice"):
        return True
    return any(
        request_extra.get(key) is not None
        for key in ("guided_json", "guided_regex", "guided_grammar")
    )


def _tool_is_strict(tool: Any) -> bool:
    return tool.function.strict is True


def _should_build_tool_call_guidance(
    request: ChatCompletionRequest,
    *,
    structural_tag_mode: str,
    structural_tag_scope: str,
) -> bool:
    tool_choice = request.tool_choice or "auto"
    # TODO: a forced tool_choice with no tools is unsatisfiable and should be a
    # 400, not an unconstrained request. preprocessor/tool_choice.rs rejects it
    # (ToolChoiceError::EmptyTools via get_json_schema_from_tools); here and in
    # sglang_prepost.py it returns no constraint and the caller gets a plausible
    # answer that can never contain the tool call they required. vLLM's own
    # "when using tool_choice, tools must be set" validator does not run because
    # the DYN_VLLM_SKIP_REQUEST_VALIDATION fast path uses model_construct.
    if not request.tools:
        return False

    # TODO: preprocessor/structural_tag.rs installs a tool-call BAN structural tag
    # for tool_choice="none" when the mode is on and
    # exclude_tools_when_tool_choice_none is false (apply_tool_call_ban). Neither
    # Python path does. When tools stay in the rendered prompt the model can still
    # see them, so "none" is only a prompt-level suggestion here rather than an
    # enforced guarantee. sglang_prepost.py has the same gap.
    if tool_choice == "none":
        return False
    # An explicit single-call request is enough to attempt structural-tag
    # guidance. Forced-choice JSON guidance also bounds its array schema below.
    explicit_single_call = (
        "parallel_tool_calls" in request.model_fields_set
        and request.parallel_tool_calls is False
    )
    tool_choice_kind: ToolChoiceKind = (
        "required"
        if tool_choice == "required"
        else "named"
        if _is_named_tool_choice(tool_choice)
        else "auto"
        if tool_choice == "auto"
        else "other"
    )
    attempt_structural_tag = should_attempt_structural_tag(
        mode=structural_tag_mode,
        scope=structural_tag_scope,
        tool_choice_kind=tool_choice_kind,
        has_tools=True,
        any_explicit_strict=any(_tool_is_strict(tool) for tool in request.tools),
        parallel_tool_calls_explicitly_false=explicit_single_call,
    )
    # Forced choices retain the generic JSON fallback when structural tags are
    # disabled or unavailable.
    return attempt_structural_tag or _is_forced_tool_choice(tool_choice)


def _request_for_vllm_structural_tag(
    request: ChatCompletionRequest,
    *,
    structural_tag_schema: str,
) -> ChatCompletionRequest:
    tools = []
    for tool in request.tools or []:
        parameters, strict = guidance_tool_schema(
            tool.function.strict,
            structural_tag_schema,
            tool.function.parameters,
            tool_name=tool.function.name,
        )
        tools.append(
            tool.model_copy(
                update={
                    "function": tool.function.model_copy(
                        update={"strict": strict, "parameters": parameters}
                    )
                }
            )
        )
    return request.model_copy(update={"tools": tools})


def _tool_fallback_preserves_schema_policy(
    request: ChatCompletionRequest, schema_mode: str
) -> bool:
    choice = request.tool_choice
    named_tool = (
        choice.function.name
        if isinstance(choice, ChatCompletionNamedToolChoiceParam)
        else None
    )
    return all(
        effective_tool_strict(tool.function.strict, schema_mode)
        for tool in request.tools or []
        if named_tool is None or tool.function.name == named_tool
    )


def _limit_structural_tag_to_single_call(tag: dict[str, Any]) -> None:
    """Limit serialized tags from out-of-tree parser hooks that return a dict.

    Only format children are visited, so argument schemas are left unchanged.
    These three list formats repeat tool calls in vLLM's registered tags.
    """
    if tag.get("type") in (
        "triggered_tags",
        "token_triggered_tags",
        "tags_with_separator",
    ):
        tag["stop_after_first"] = True
    for key in ("format", "content"):
        child = tag.get(key)
        if isinstance(child, dict):
            _limit_structural_tag_to_single_call(child)
    for key in ("elements", "tags"):
        for child in tag.get(key, []):
            _limit_structural_tag_to_single_call(child)


def build_tool_call_guided_decoding(
    request: ChatCompletionRequest,
    tool_parser: ToolParser | None,
    *,
    parser_guided_decoding: dict[str, Any] | None = None,
    structural_tag_mode: str = "off",
    structural_tag_scope: str = "auto",
    structural_tag_schema: str = "auto",
    starts_in_reasoning: bool = False,
) -> dict[str, Any] | None:
    """Build tool-call guidance through vLLM's configured tool parser.

    ``starts_in_reasoning`` is true when generation begins inside a reasoning
    block the prompt opened and the engine does not hold the grammar back until
    that block ends. The structural tag must then accept the reasoning text and
    its end marker before the tool-call section.
    """
    if not _should_build_tool_call_guidance(
        request,
        structural_tag_mode=structural_tag_mode,
        structural_tag_scope=structural_tag_scope,
    ):
        return None

    if structural_tag_mode == "on" and tool_parser is not None:
        request_for_tag = _request_for_vllm_structural_tag(
            request,
            structural_tag_schema=structural_tag_schema,
        )
        try:
            structural_tag_model = getattr(tool_parser, "structural_tag_model", None)
            structural_tag_kwargs = {}
            if structural_tag_model == "hy_v4":
                # HYV4's parser detects checkpoint-specific tokens at construction.
                # Keep its suffix while Dynamo owns activation of the registry path.
                structural_tag_kwargs["token_suffix"] = getattr(
                    tool_parser, "_extractor"
                ).token_suffix
            structural_tag = (
                get_model_structural_tag(
                    model=structural_tag_model,
                    tools=request_for_tag.tools,
                    tool_choice=request_for_tag.tool_choice,
                    reasoning=starts_in_reasoning,
                    **structural_tag_kwargs,
                )
                if structural_tag_model is not None
                # Out-of-tree parser hooks may not take ``reasoning``; keep their
                # call unchanged unless the reasoning prefix is needed.
                else tool_parser.get_structural_tag(request_for_tag, reasoning=True)
                if starts_in_reasoning
                else tool_parser.get_structural_tag(request_for_tag)
            )
        except (
            AttributeError,
            KeyError,
            NotImplementedError,
            RuntimeError,
            TypeError,
            ValueError,
        ):
            # Parser implementations are third-party capability providers. A
            # failed structural-tag build must preserve the pre-existing JSON
            # or unconstrained compatibility path for the request.
            structural_tag = None
        if structural_tag is not None:
            single_call = request.parallel_tool_calls is False
            use_typed_limiter = isinstance(structural_tag, StructuralTag)
            if single_call and use_typed_limiter:
                limit_to_single_tool_call(structural_tag)
            tag_value = (
                structural_tag.model_dump()
                if hasattr(structural_tag, "model_dump")
                else structural_tag
            )
            if single_call and not use_typed_limiter:
                _limit_structural_tag_to_single_call(tag_value)
            return {"structural_tag": tag_value}

    if parser_guided_decoding is not None:
        return parser_guided_decoding

    tool_choice = request.tool_choice or "auto"
    if _is_forced_tool_choice(tool_choice):
        # Parsers that require native tool syntax (e.g. Gemma4Engine, PoolsideV1)
        # leave structured_outputs unset for required/named choices on purpose;
        # forcing a JSON schema conflicts with their wire format and can crash
        # EngineCore under speculative decoding. Only fall back for parsers that
        # advertise JSON support (or when no parser is active).
        if tool_parser is not None and not getattr(
            tool_parser, "supports_required_and_named", True
        ):
            return None
        if tool_choice == "required":
            # vLLM's builder nests each parameter document without rebasing its
            # local $refs and merges every tool's $defs into one map.
            try:
                json_schema = build_required_tool_schema(
                    (
                        (tool.function.name, tool.function.parameters)
                        for tool in request.tools or []
                    ),
                    parallel_tool_calls=request.parallel_tool_calls,
                )
            except ValueError as exc:
                raise InvalidArgument(str(exc)) from exc
            return {"json": json_schema}
        # tool_choice is already the typed named param by here; see
        # _validate_chat_completion_request.
        json_schema = get_json_schema_from_tools(tool_choice, request.tools)
        if json_schema is not None:
            if _is_named_tool_choice(tool_choice) and admits_only_empty_object(
                json_schema
            ):
                return {"regex": r"\{\}"}
            return {"json": json_schema}
    return None


# Convert vLLM structured-output parameters into Dynamo guided-decoding options.
def _guided_decoding_from_structured_outputs(
    structured_outputs: Any,
) -> dict[str, Any] | None:
    if structured_outputs is None:
        return None

    guided_decoding: dict[str, Any]
    if structured_outputs.json is not None:
        guided_decoding = {"json": structured_outputs.json}
    elif structured_outputs.regex is not None:
        guided_decoding = {"regex": structured_outputs.regex}
    elif structured_outputs.choice is not None:
        guided_decoding = {"choice": structured_outputs.choice}
    elif structured_outputs.grammar is not None:
        guided_decoding = {"grammar": structured_outputs.grammar}
    elif structured_outputs.json_object:
        guided_decoding = {"json": {"type": "object"}}
    elif structured_outputs.structural_tag is not None:
        guided_decoding = {"structural_tag": structured_outputs.structural_tag}
    else:
        return None

    if structured_outputs.whitespace_pattern is not None:
        guided_decoding["whitespace_pattern"] = structured_outputs.whitespace_pattern
    return guided_decoding


# Explicit assistant constraints take precedence over automatic tool guidance.
def _build_assistant_guided_decoding(
    request: ChatCompletionRequest,
) -> dict[str, Any] | None:
    guided_decoding = _guided_decoding_from_structured_outputs(
        request.extract_structured_outputs()
    )

    request_extra = request.model_extra or {}
    # Match GuidedDecodingOptions::validate: modifiers are allowed alongside one
    # constraint, but multiple legacy constraints must not be silently discarded.
    legacy_guidance = legacy_guided_decoding(request_extra)
    if legacy_guidance:
        # Legacy guided_* takes precedence over structured_outputs (prior
        # behavior), but as a single constraint.
        # legacy_guided_decoding already carried whitespace_pattern across.
        guided_decoding = legacy_guidance
    return guided_decoding


def _get_async_tokenizer(tokenizer: TokenizerLike) -> Callable[..., Awaitable[Any]]:
    try:
        tokenizer_ref = weakref.ref(tokenizer)
    except TypeError:
        # Tokenizer does not support weak references.
        key = id(tokenizer)
        entry = _STRONG_ASYNC_TOKENIZER_EXECUTORS.get(key)
        if entry is None:
            executor = ThreadPoolExecutor(max_workers=1)
            _STRONG_ASYNC_TOKENIZER_EXECUTORS[key] = (tokenizer, executor)
        else:
            executor = entry[1]
    else:
        key = id(tokenizer)
        entry = _ASYNC_TOKENIZER_EXECUTORS.get(key)
        if entry is None or entry[0]() is not tokenizer:
            executor = ThreadPoolExecutor(max_workers=1)
            tokenizer_ref = weakref.ref(
                tokenizer,
                partial(_evict_async_tokenizer_executor, key, executor),
            )
            _ASYNC_TOKENIZER_EXECUTORS[key] = (tokenizer_ref, executor)
        else:
            executor = entry[1]
    return make_async(tokenizer, executor=executor)


def _materialize_assistant_tool_calls(
    messages: Sequence[Any],
) -> list[dict[str, Any] | Any]:
    # Mistral chat templating expects assistant tool_calls to be materialized
    # as a concrete list of dict-like values. Our validated message models may
    # still carry non-list sequence-like containers here, which can break or
    # mis-render when tokenize=True is used in-template. This helper converts
    # model objects to dicts and normalizes assistant.tool_calls to list when
    # possible, while preserving original values if they are not iterable.
    normalized: list[dict[str, Any] | Any] = []
    for message in messages:
        if hasattr(message, "model_dump"):
            msg: dict[str, Any] | Any = message.model_dump(exclude_none=False)
        else:
            msg = message

        if isinstance(msg, dict) and msg.get("role") == "assistant":
            tool_calls = msg.get("tool_calls")
            if tool_calls is not None and not isinstance(tool_calls, list):
                try:
                    msg["tool_calls"] = list(tool_calls)
                except TypeError:
                    # Keep original object if it is not iterable.
                    pass

        normalized.append(msg)
    return normalized


def _integer_stop_as_stop_token_ids(request: dict[str, Any]) -> dict[str, Any]:
    """Clients may send token IDs in ``stop``; vLLM takes only strings there."""
    stop = request.get("stop")
    if not (
        isinstance(stop, list)
        and stop
        and all(isinstance(item, int) and not isinstance(item, bool) for item in stop)
    ):
        return request
    request = {key: value for key, value in request.items() if key != "stop"}
    request["stop_token_ids"] = [*(request.get("stop_token_ids") or []), *stop]
    return request


# Fully validate nested fields only when the fast path leaves raw dictionaries.
def _validate_chat_completion_request(
    request: dict[str, Any] | ChatCompletionRequest,
) -> ChatCompletionRequest:
    if isinstance(request, ChatCompletionRequest):
        return request
    request = _integer_stop_as_stop_token_ids(request)
    if not SKIP_REQUEST_VALIDATION:
        return ChatCompletionRequest.model_validate(request)

    validated_request = ChatCompletionRequest.model_construct(**request)
    has_unvalidated_tools = validated_request.tools and any(
        not hasattr(tool, "model_dump") for tool in validated_request.tools
    )
    if (
        has_unvalidated_tools
        or isinstance(validated_request.response_format, dict)
        or isinstance(validated_request.structured_outputs, dict)
    ):
        return ChatCompletionRequest.model_validate(request)
    # model_construct leaves tool_choice as the raw client dict. Normalize it
    # here, once, rather than at each consumer: vLLM's helpers branch on the
    # typed ChatCompletionNamedToolChoiceParam, and a dict makes
    # get_json_schema_from_tools silently return None while
    # get_structural_tag raises AttributeError on .model_dump().
    if _is_named_tool_choice(validated_request.tool_choice):
        validated_request.tool_choice = _typed_tool_choice(
            validated_request.tool_choice
        )
    return validated_request


def _reasoning_parser_enabled(
    reasoning_parser_class: type[ReasoningParser] | None,
    chat_template_kwargs: dict[str, Any],
) -> TypeGuard[type[ReasoningParser]]:
    """Whether a reasoning parser runs for this request.

    Single-sourced because three call sites must agree: _prepare_request (which
    lets the parser adjust the sampling request), preprocess_chat_request (which
    must know whether that parser could have rewritten the request's guidance),
    and StreamingPostProcessor (which builds the parser that consumes the result).
    If they drift, the sampling params get adjusted for a parser that then does not
    exist and the model's control markers reach the client as visible text.

    See https://github.com/ai-dynamo/dynamo/issues/8636 for the enable_thinking
    half: when the chat template runs with enable_thinking=False the reasoning
    tags live in the prompt and the generated output carries none.

    GLM is exempt from that half: its template may still open ``<think>`` with
    the flag false, which is only known after render. The gate stays open and
    the rendered prompt decides (see _glm_prompt_reasoning_open).
    """
    return reasoning_parser_class is not None and (
        chat_template_kwargs.get("enable_thinking") is not False
        or issubclass(reasoning_parser_class, Glm47MoeParserReasoningAdapter)
    )


def _glm_prompt_reasoning_open(
    prompt_token_ids: Sequence[int],
    *,
    tokenizer: TokenizerLike,
    reasoning_parser_class: type[ReasoningParser] | None,
    request_for_sampling: ChatCompletionRequest,
) -> bool | None:
    """The rendered GLM prompt's reasoning state, or None if unknown or not GLM.

    vLLM maps both ``glm45`` and ``glm47`` to Glm47MoeParserReasoningAdapter.
    """
    if reasoning_parser_class is None or not issubclass(
        reasoning_parser_class, Glm47MoeParserReasoningAdapter
    ):
        return None
    return glm_prompt_reasoning_open(
        prompt_token_ids,
        tokenizer,
        add_generation_prompt=request_for_sampling.add_generation_prompt,
        continue_final_message=request_for_sampling.continue_final_message,
    )


# Enough trailing prompt tokens to contain any reasoning opener.
_REASONING_START_TAIL_TOKENS = 16


def _prompt_leaves_reasoning_open(
    prompt_token_ids: Sequence[int],
    *,
    tokenizer: TokenizerLike,
    reasoning_parser_class: type[ReasoningParser] | None,
    chat_template_kwargs: dict[str, Any],
    model_config: ModelConfig | None,
    request_for_sampling: ChatCompletionRequest,
) -> bool:
    """Whether the rendered prompt ends with an opened reasoning block.

    Mirrors ``prompt_injected_reasoning_start`` in the Rust preprocessor: the
    prompt (trailing whitespace ignored) must end with the reasoning parser's
    opening marker. A prompt without that marker, e.g. for models that emit
    their own opener, does not start in reasoning.
    """
    glm_open = _glm_prompt_reasoning_open(
        prompt_token_ids,
        tokenizer=tokenizer,
        reasoning_parser_class=reasoning_parser_class,
        request_for_sampling=request_for_sampling,
    )
    if glm_open is not None:
        return glm_open
    if not prompt_token_ids or not _reasoning_parser_enabled(
        reasoning_parser_class, chat_template_kwargs
    ):
        return False
    parser = reasoning_parser_class(
        tokenizer,
        chat_template_kwargs=chat_template_kwargs,
        model_config=model_config,
    )
    start = getattr(parser, "reasoning_start_str", None)
    if not isinstance(start, str) or not start:
        return False
    tail = tokenizer.decode(
        list(prompt_token_ids[-_REASONING_START_TAIL_TOKENS:]),
        skip_special_tokens=False,
    )
    return tail.rstrip().endswith(start)


def _can_start_bare_tool_guidance(
    prompt_token_ids: list[int],
    *,
    tokenizer: TokenizerLike,
    reasoning_parser_class: type[ReasoningParser] | None,
    chat_template_kwargs: dict[str, Any],
    model_config: ModelConfig | None,
    request_for_sampling: ChatCompletionRequest,
) -> bool:
    # A prompt can continue an open reasoning block without ending in its opener.
    glm_open = _glm_prompt_reasoning_open(
        prompt_token_ids,
        tokenizer=tokenizer,
        reasoning_parser_class=reasoning_parser_class,
        request_for_sampling=request_for_sampling,
    )
    if glm_open is not None:
        return not glm_open
    if not _reasoning_parser_enabled(reasoning_parser_class, chat_template_kwargs):
        return True
    parser = reasoning_parser_class(
        tokenizer,
        chat_template_kwargs=chat_template_kwargs,
        model_config=model_config,
    )
    return parser.is_reasoning_end(prompt_token_ids)


def _reasoning_block_until(
    end: str, tokenizer: TokenizerLike, parser: ReasoningParser
) -> dict[str, Any]:
    """Structural-tag element for free reasoning up to and including ``end``.

    When ``end`` is one vocabulary token, match that token rather than its text.
    The grammar would otherwise also accept ``end`` spelled with ordinary tokens,
    which the streaming reasoning parsers do not treat as the end of reasoning,
    so the JSON would stream as reasoning. For the same reason, no other token
    the parser reads as the end of reasoning (a tool-call opener, for example)
    may appear inside the block.
    """
    end_ids = tokenizer.encode(end, add_special_tokens=False)
    if len(end_ids) != 1:
        return {"type": "tag", "begin": "", "content": {"type": "any_text"}, "end": end}
    excluded = set(end_ids) | set(getattr(parser, "reasoning_end_token_ids", ()))
    return {
        "type": "tag",
        "begin": "",
        "content": {"type": "any_tokens", "exclude_tokens": sorted(excluded)},
        "end": {"type": "token", "token": end_ids[0]},
    }


def _response_format_after_reasoning(
    guided_decoding: dict[str, Any],
    prompt_token_ids: Sequence[int],
    *,
    tokenizer: TokenizerLike,
    reasoning_parser_class: type[ReasoningParser] | None,
    chat_template_kwargs: dict[str, Any],
    model_config: ModelConfig | None,
    request_id: str | None = None,
) -> dict[str, Any] | None:
    """A ``response_format`` JSON constraint that starts after the reasoning block.

    vLLM holds a grammar back until reasoning ends only when its engine has a
    reasoning parser. With the parser configured on the frontend only (the
    vLLM chat processor), a prompt that opens reasoning gets the JSON grammar
    from the first token: the model writes the JSON inside the reasoning block
    and ``content`` comes back empty. Accept free text up to the parser's end
    marker, then the JSON, as vLLM's own tool-call structural tags do with
    ``reasoning=True``. Returns None when the constraint should stay as is.
    """
    schema = guided_decoding.get("json")
    if schema is None or set(guided_decoding) != {"json"}:
        return None
    # vLLM checks these features only in a plain JSON constraint, and falls back
    # to another backend or rejects the request. In a structural tag, xgrammar
    # would drop them silently.
    if has_xgrammar_unsupported_json_features(schema):
        return None
    # Same gate as the parser that will read the output: without it, the
    # reasoning block would be returned as content.
    if not prompt_token_ids or not _reasoning_parser_enabled(
        reasoning_parser_class, chat_template_kwargs
    ):
        return None
    parser = reasoning_parser_class(
        tokenizer,
        chat_template_kwargs=chat_template_kwargs,
        model_config=model_config,
    )
    start = parser.reasoning_start_str
    if not isinstance(start, str) or not start:
        return None
    tail = tokenizer.decode(
        list(prompt_token_ids[-_REASONING_START_TAIL_TOKENS:]),
        skip_special_tokens=False,
    )
    if not tail.rstrip().endswith(start):
        return None
    end = parser.reasoning_end_str
    if not isinstance(end, str) or not end:
        logger.warning(
            "request %s: reasoning parser %s has no reasoning end marker: "
            "response_format is constrained from the first token, inside the "
            "reasoning block. Give the worker's engine the same reasoning parser "
            "(--reasoning-parser).",
            request_id,
            reasoning_parser_class.__name__,
        )
        return None
    # The worker rejects these schemas only in ``guided_decoding.json``.
    reject_nonprogressing_guided_json_ref_cycles(schema)
    return {
        "structural_tag": {
            "type": "structural_tag",
            "format": {
                "type": "sequence",
                "elements": [
                    _reasoning_block_until(end, tokenizer, parser),
                    {"type": "json_schema", "json_schema": schema},
                ],
            },
        }
    }


def _resolve_vllm_chat_template(
    tokenizer: TokenizerLike,
    chat_template: str | None,
    tools: list[dict[str, Any]] | None,
    *,
    model_config: ModelConfig | None,
) -> str | None:
    """Resolve vLLM's Jinja chat template, or None for a native renderer.

    Tokenizers without a ``chat_template`` attribute (Mistral, Ergo) render
    messages themselves and have no Jinja template; ``resolve_chat_template``
    expects a Hugging Face tokenizer.
    """
    if not hasattr(tokenizer, "chat_template"):
        return None
    if model_config is None and chat_template is None:
        try:
            return tokenizer.get_chat_template(None, tools=tools)
        except Exception:
            return None
    return resolve_chat_template(
        tokenizer, chat_template, tools, model_config=model_config
    )


def _prepare_request(
    request: dict[str, Any] | ChatCompletionRequest,
    *,
    tokenizer: TokenizerLike,
    tool_parser_class: type[ToolParser] | None,
    reasoning_parser_class: type[ReasoningParser] | None = None,
    model_config: ModelConfig | None = None,
    exclude_tools_when_tool_choice_none: bool = True,
    enable_auto_tool_choice: bool = False,
    default_thinking_mode: str | None = None,
    validated_request: ChatCompletionRequest | None = None,
    guidance_snapshots: dict[str, Any] | None = None,
) -> tuple[ChatCompletionRequest, ToolParser | None, dict[str, Any], Any, ChatParams]:
    """Validate request and build arguments for template rendering.

    Args:
        request: The raw request. Keep it as the caller received it (a dict on
            the pythonized path) so transport-only aliases below are readable.
        validated_request: A pre-validated model when the caller already built
            one (avoids re-validating); semantic fields are read from it while
            transport-only aliases still come from the raw ``request`` dict.

    Returns:
        request_for_sampling: Validated ChatCompletionRequest.
        tool_parser: Instantiated tool parser, or None.
        chat_template_kwargs: Template kwargs (for PreprocessResult).
        messages_for_render: Messages to pass as first arg to render_messages.
        chat_params: ChatParams for render_messages / render_messages_async.
    """
    resolved_responses_template = None
    if (
        isinstance(request, dict)
        and request.get("responses_native_tools")
        and not (
            exclude_tools_when_tool_choice_none and request.get("tool_choice") == "none"
        )
    ):
        # Resolve using the legacy function view so variant/override precedence
        # is unchanged, then switch the whole in-process view together.
        resolved_responses_template = _resolve_vllm_chat_template(
            tokenizer,
            request.get("chat_template"),
            request.get("tools"),
            model_config=model_config,
        )
        selected_request = responses_tools_request(request, resolved_responses_template)
        if selected_request is not request:
            request = selected_request
            validated_request = None

    request_for_sampling = (
        validated_request
        if validated_request is not None
        else _validate_chat_completion_request(request)
    )
    # vLLM renders from the unadjusted request, and parsers that compile
    # response_format into a grammar clear it; the prompt needs the caller's value.
    render_response_format = request_for_sampling.response_format

    tool_parser: ToolParser | None = None
    # With enable_auto_tool_choice the model may emit tool calls even when the
    # client did not supply an explicit `tools` list, so we activate the parser
    # whenever the tool_parser_class is available.
    has_tools = bool(request_for_sampling.tools)
    if tool_parser_class and (has_tools or enable_auto_tool_choice):
        if request_for_sampling.tool_choice != "none":
            tool_parser = tool_parser_class(tokenizer, request_for_sampling.tools)
            request_for_sampling = tool_parser.adjust_request(request_for_sampling)

    # Strip tools from the template when tool_choice=none so the model doesn't
    # see them and generate raw XML tool calls in its response.
    tool_dicts = (
        [tool.model_dump() for tool in request_for_sampling.tools]
        if request_for_sampling.tools
        and not (
            exclude_tools_when_tool_choice_none
            and request_for_sampling.tool_choice == "none"
        )
        else None
    )
    # serde's `alias` is deserialize-only, so pythonize emits the Rust field
    # name `chat_template_args`; read it too or client kwargs are dropped.
    raw_template_args = (
        request.get("chat_template_args") if isinstance(request, dict) else None
    )
    # A copy, because reasoning_effort is written into it below.
    chat_template_kwargs = dict(
        request_for_sampling.chat_template_kwargs or raw_template_args or {}
    )
    # reasoning_effort is a request-level thinking control. Put an explicit
    # value into the kwargs before applying the deployment default so the two
    # cannot produce contradictory template controls.
    if request_for_sampling.reasoning_effort is not None:
        chat_template_kwargs["reasoning_effort"] = request_for_sampling.reasoning_effort
    chat_template_kwargs = apply_default_thinking_mode_to_template_kwargs(
        chat_template_kwargs,
        default_thinking_mode,
        request_has_root_thinking=(
            isinstance(request, dict) and request.get("thinking") is not None
        ),
    )

    # Let the reasoning parser adjust the sampling request, mirroring the tool-parser
    # path above. Parsers that split thinking from the answer on text markers need
    # `skip_special_tokens=False` so those markers survive detokenisation, and they
    # declare that through adjust_request(). Without this call the reasoning channel
    # only works when the *client* happens to send skip_special_tokens=false.
    #
    # Gated identically to StreamingPostProcessor's own parser construction below: if
    # the sampling params were adjusted for a parser that then does not exist, the
    # markers reach the client as visible text.
    #
    # ReasoningParser.adjust_request is `return request` by default, so this is a no-op
    # for parsers that do not need it.
    if _reasoning_parser_enabled(reasoning_parser_class, chat_template_kwargs):
        # Both parsers rewrite the same request, tool first and reasoning here, so a
        # single before/after diff cannot say which one moved the guidance. Splitting
        # it here is the only reason the caller can apply one precedence rule to a
        # reasoning rewrite and a different one to a tool rewrite.
        #
        # Taken inside this gate, not above it: it is read only behind the same
        # _reasoning_parser_enabled() test in the caller, so on the tool-only and
        # no-parser paths it was pure cost. No copy either -- adjust_request()
        # REPLACES request.structured_outputs with a fresh object rather than
        # mutating the one this names, so the plain reference still denotes the
        # pre-adjustment value afterwards. That also makes the caller's `!=` O(1)
        # by identity in the common unchanged case instead of a deep structural walk.
        if guidance_snapshots is not None:
            # Same accessor as adjusted_structured_guidance in the caller,
            # deliberately: this value is only ever compared against that one, and
            # extract_structured_outputs() is a different view.
            guidance_snapshots[
                "after_tool_parser"
            ] = _guided_decoding_from_structured_outputs(
                request_for_sampling.structured_outputs
            )
        # model_config is required, not decorative: the Cohere parsers gate their
        # response_format -> structural_tag rewrite on _model_config.architecture and
        # return the request untouched without it, which made this whole call a no-op
        # for the only shipped parser that overrides adjust_request.
        request_for_sampling = reasoning_parser_class(
            tokenizer,
            chat_template_kwargs=chat_template_kwargs,
            model_config=model_config,
        ).adjust_request(request_for_sampling)

    # Mistral warns that tokenize=False is unsafe for chat templates.
    is_mistral_tokenizer = (
        tokenizer.__class__.__name__ == "MistralTokenizer"
        or "tokenizers.mistral" in tokenizer.__class__.__module__
    )
    tokenize_in_template = is_mistral_tokenizer
    messages_for_render = (
        _materialize_assistant_tool_calls(request_for_sampling.messages)
        if is_mistral_tokenizer
        else request_for_sampling.messages
    )

    if tool_dicts and isinstance(request, dict):
        if catalog := request.get("chat_template_tools"):
            tool_dicts = [
                ChatCompletionToolsParam.model_validate(tool).model_dump()
                for tool in catalog
            ]
        else:
            tool_dicts = request.get("responses_template_tools", tool_dicts)

    chat_template = responses_history_template(
        resolved_responses_template or request_for_sampling.chat_template,
        request.get("responses_history_phases") if isinstance(request, dict) else None,
        lambda: resolved_responses_template
        or _resolve_vllm_chat_template(
            tokenizer,
            request_for_sampling.chat_template,
            tool_dicts,
            model_config=model_config,
        ),
    )
    chat_params = ChatParams(
        chat_template=chat_template,
        chat_template_content_format="auto",
        # Renderer-managed keys last so a nested duplicate can't raise TypeError.
        chat_template_kwargs={
            **chat_template_kwargs,
            "add_generation_prompt": request_for_sampling.add_generation_prompt,
            "continue_final_message": request_for_sampling.continue_final_message,
            "tools": tool_dicts,
            "documents": request_for_sampling.documents,
            "tokenize": tokenize_in_template,
        },
        response_format=render_response_format,
    )

    return (
        request_for_sampling,
        tool_parser,
        chat_template_kwargs,
        messages_for_render,
        chat_params,
    )


async def preprocess_chat_request(
    request: dict[str, Any] | ChatCompletionRequest,
    *,
    tokenizer: TokenizerLike,
    renderer: _Renderer,
    tool_parser_class: type[ToolParser] | None,
    reasoning_parser_class: type[ReasoningParser] | None = None,
    model_config: ModelConfig | None = None,
    exclude_tools_when_tool_choice_none: bool = True,
    enable_auto_tool_choice: bool = False,
    default_thinking_mode: str | None = None,
    structural_tag_mode: str = "off",
    structural_tag_scope: str = "auto",
    structural_tag_schema: str = "auto",
    structural_tag_excludes_reasoning: bool = False,
    backend_defers_grammar: bool = False,
    structural_tag_backend: str | None = None,
    request_id: str | None = None,
) -> PreprocessResult:
    """Render a validated chat request and select its engine guidance and parsers."""
    validated_request = _validate_chat_completion_request(request)
    assistant_guided_decoding = _build_assistant_guided_decoding(validated_request)
    client_structured_guidance = deepcopy(
        _guided_decoding_from_structured_outputs(
            validated_request.extract_structured_outputs()
        )
    )
    is_forced_tool_choice = _is_forced_tool_choice(validated_request.tool_choice)
    # Must be read BEFORE _prepare_request: it calls ToolParser.adjust_request(),
    # which mutates this same request object in place and can set
    # structured_outputs itself. Reading it afterwards would treat a
    # parser-generated constraint as one the caller sent and reject the request.
    has_explicit_output_constraint = _has_explicit_output_constraint(validated_request)
    guidance_snapshots: dict[str, Any] = {}
    (
        request_for_sampling,
        tool_parser,
        chat_template_kwargs,
        messages,
        chat_params,
    ) = _prepare_request(
        request,
        tokenizer=tokenizer,
        tool_parser_class=tool_parser_class,
        reasoning_parser_class=reasoning_parser_class,
        model_config=model_config,
        exclude_tools_when_tool_choice_none=exclude_tools_when_tool_choice_none,
        enable_auto_tool_choice=enable_auto_tool_choice,
        default_thinking_mode=default_thinking_mode,
        validated_request=validated_request,
        guidance_snapshots=guidance_snapshots,
    )

    adjusted_structured_guidance = _guided_decoding_from_structured_outputs(
        request_for_sampling.structured_outputs
    )
    # Either parser's adjust_request() may rewrite the caller's constraint into the
    # form the model actually speaks -- a reasoning parser converting
    # response_format into a structural tag, say. Gating this recompute on
    # tool_parser alone dropped a reasoning parser's rewrite on the floor: the
    # request carried the adjusted constraint but the pre-adjustment copy was
    # forwarded to the engine.
    parser_guided_decoding = (
        adjusted_structured_guidance
        if (
            tool_parser is not None
            or _reasoning_parser_enabled(reasoning_parser_class, chat_template_kwargs)
        )
        and adjusted_structured_guidance != client_structured_guidance
        else None
    )
    positional_history = (
        request.get("positional_tool_history")
        if isinstance(request, dict)
        and getattr(tokenizer, "chat_template", None) is None
        and chat_params.chat_template is None
        else None
    )
    result_indices = (
        request.get("positional_tool_result_indices")
        if positional_history is not None
        else None
    )
    if positional_history is not None:
        messages = positional_history
    if result_indices:
        # Correct indices against the full history before shortening the prompt.
        truncation = chat_params.chat_template_kwargs.get("truncation")
        chat_params.chat_template_kwargs["truncation"] = False

    # Render first: whether generation starts inside a reasoning block depends
    # on the rendered prompt (e.g. a template that ends the generation prompt
    # with an open think tag), and the tool-call grammar must match it.
    _, engine_prompt = await renderer.render_messages_async(messages, chat_params)

    if "prompt_token_ids" in engine_prompt:
        tokens = list(engine_prompt["prompt_token_ids"])
    else:
        async_tokenizer = _get_async_tokenizer(tokenizer)
        encoded = await async_tokenizer(
            engine_prompt["prompt"],
            add_special_tokens=request_for_sampling.add_special_tokens,
        )
        tokens = list(encoded.input_ids)

    if result_indices:
        try:
            tokens = apply_kimi_k3_tool_result_indices(
                tokenizer,
                tokens,
                result_indices,
                result_count=sum(message.get("role") == "tool" for message in messages),
            )
        except PreprocessError as exc:
            raise InvalidArgument(str(exc)) from exc
        tokens = truncate_prompt_token_ids(
            tokenizer,
            tokens,
            {**chat_params.chat_template_kwargs, "truncation": truncation},
        )

    tool_guided_decoding = build_tool_call_guided_decoding(
        request_for_sampling,
        tool_parser,
        parser_guided_decoding=parser_guided_decoding,
        structural_tag_mode=structural_tag_mode,
        structural_tag_scope=structural_tag_scope,
        structural_tag_schema=structural_tag_schema,
        starts_in_reasoning=(
            structural_tag_mode == "on"
            and tool_parser is not None
            and bool(request_for_sampling.tools)
            and not structural_tag_excludes_reasoning
            and _prompt_leaves_reasoning_open(
                tokens,
                tokenizer=tokenizer,
                reasoning_parser_class=reasoning_parser_class,
                chat_template_kwargs=chat_template_kwargs,
                model_config=model_config,
                request_for_sampling=request_for_sampling,
            )
        ),
    )
    # A forced tool choice already claims the decoder's single grammar slot, so a
    # caller-set guided_*/structured_outputs constraint over the same token stream
    # cannot also be honored. Reject it (InvalidArgument -> 400) rather than
    # silently drop it, matching has_explicit_guided_decoding in
    # preprocessor/tool_choice.rs.
    #
    # response_format is NOT part of that test: it is scoped to the message the
    # model returns to the user, not to tool calls, so it is dropped for a forced
    # choice instead of rejected. That matches both preprocessor/tool_choice.rs
    # (which clears gd.json) and vLLM's own ToolParser.adjust_request (which sets
    # response_format = None), and it keeps a request both the OpenAI spec and
    # vLLM accept from returning 400 here.
    if is_forced_tool_choice and has_explicit_output_constraint:
        raise InvalidArgument(
            "tool_choice forces a tool call and cannot be combined with an "
            "explicit guided_* or structured_outputs constraint."
        )
    # Which parser moved the guidance, measured rather than inferred. Both run
    # inside _prepare_request against the same request -- tool first, reasoning
    # second -- so the snapshot taken between them turns one ambiguous diff into
    # two attributable ones:
    #
    #     client -> after_tool_parser   changed by the tool parser
    #     after_tool_parser -> final    changed by the reasoning parser
    #
    # This matters because the two rewrites carry different precedence. A tool
    # parser's rewrite loses to the caller's explicit constraint -- deliberate,
    # pinned by test_assistant_guidance_takes_precedence_over_auto_tool_guidance
    # and the response-format-precedence row of TOOL_GUIDANCE_PARITY_CASES. A
    # reasoning parser's rewrite has to win, or the request carries the parser's
    # structural tag while the engine is handed the pre-adjustment copy, which is
    # the bug this change exists to fix.
    #
    # When both rewrote it there is nothing to arbitrate: the reasoning parser ran
    # last, on the already-tool-adjusted request, so the final value IS the
    # composition. Forwarding it is just forwarding what the request holds.
    # Absent only when no tool parser ran, in which case nothing has touched the
    # request yet and the caller's own constraint is the correct baseline.
    # Absent whenever no reasoning parser ran, because _prepare_request only takes
    # the snapshot when it is about to run one. The default is then a don't-care:
    # the comparison below sits behind the same _reasoning_parser_enabled() test and
    # short-circuits before reading it.
    guidance_after_tool_parser = guidance_snapshots.get(
        "after_tool_parser", client_structured_guidance
    )
    reasoning_rewrote_guidance = (
        _reasoning_parser_enabled(reasoning_parser_class, chat_template_kwargs)
        and adjusted_structured_guidance != guidance_after_tool_parser
    )
    guided_decoding: dict[str, Any] | None
    if reasoning_rewrote_guidance and not is_forced_tool_choice:
        guided_decoding = adjusted_structured_guidance
    elif assistant_guided_decoding is not None and not is_forced_tool_choice:
        guided_decoding = assistant_guided_decoding
        # A JSON response_format applies to the answer. When the engine will not
        # hold it back until reasoning ends, start it after the reasoning block.
        response_format = validated_request.response_format
        response_format_type = response_format.type if response_format else None
        if (
            not backend_defers_grammar
            and not has_explicit_output_constraint
            and response_format_type in ("json_object", "json_schema")
        ):
            guided_decoding = (
                _response_format_after_reasoning(
                    guided_decoding,
                    tokens,
                    tokenizer=tokenizer,
                    reasoning_parser_class=reasoning_parser_class,
                    chat_template_kwargs=chat_template_kwargs,
                    model_config=model_config,
                    request_id=request_id,
                )
                or guided_decoding
            )
    else:
        guided_decoding = tool_guided_decoding
    # Discovery may omit backend metadata during a rolling upgrade. In that
    # case, leave the constraint unchanged for the selected worker to validate.
    if (
        guided_decoding is not None
        and "structural_tag" in guided_decoding
        and supports_structural_tag_format(structural_tag_backend) is False
        and not structural_tag_backend_compatible(
            guided_decoding["structural_tag"], structural_tag_backend
        )
    ):
        # Only replace a generated tool constraint. Caller/reasoning-parser
        # constraints have already won precedence and must never be discarded.
        if (
            guided_decoding is tool_guided_decoding
            and is_forced_tool_choice
            and not reasoning_rewrote_guidance
            # Outlines and LM Format Enforcer can silently drop argument
            # constraints such as numeric bounds when given a JSON schema.
            and structural_tag_backend == "guidance"
            and _tool_fallback_preserves_schema_policy(
                request_for_sampling, structural_tag_schema
            )
            # The generic bare-JSON decoder expects tool arguments from the
            # first output token, even when the engine can defer enforcement.
            and _can_start_bare_tool_guidance(
                tokens,
                tokenizer=tokenizer,
                reasoning_parser_class=reasoning_parser_class,
                chat_template_kwargs=chat_template_kwargs,
                model_config=model_config,
                request_for_sampling=request_for_sampling,
            )
            and (tool_parser is None or tool_parser.supports_required_and_named)
        ):
            fallback = build_tool_call_guided_decoding(
                request_for_sampling, tool_parser
            )
            if fallback is not None and (
                parser_guided_decoding is None or parser_guided_decoding == fallback
            ):
                guided_decoding = tool_guided_decoding = fallback
                # The alternate matches the generic decoder's wire format.
                parser_guided_decoding = None
        if guided_decoding is not None and "structural_tag" in guided_decoding:
            raise InvalidArgument(structural_tag_backend_error(structural_tag_backend))
    # build_tool_call_guided_decoding falls back to Dynamo's generic JSON schema
    # when a forced tool choice has no parser-provided grammar.  That can happen
    # both without a parser and with parsers (for example Hermes) whose
    # adjust_request() leaves structured_outputs unchanged.  In either case the
    # model emits Dynamo's bare JSON wire format, which must bypass the parser's
    # native-syntax decoder during postprocessing.
    uses_dynamo_json_tool_call_fallback = (
        is_forced_tool_choice
        and parser_guided_decoding is None
        and guided_decoding is tool_guided_decoding
        and isinstance(tool_guided_decoding, dict)
        and ("json" in tool_guided_decoding or "regex" in tool_guided_decoding)
    )

    return PreprocessResult(
        request_for_sampling=request_for_sampling,
        tool_parser=tool_parser,
        chat_template_kwargs=chat_template_kwargs,
        engine_prompt=engine_prompt,
        prompt_token_ids=tokens,
        guided_decoding=guided_decoding,
        uses_dynamo_json_tool_call_fallback=uses_dynamo_json_tool_call_fallback,
    )


@lru_cache(maxsize=64)
def _compile_marker_strip_re(strippable: tuple[str, ...]) -> "re.Pattern[str] | None":
    """Alternation over the literals to remove, or None if there are none.

    Memoised: the set is a property of (tokenizer, active parser), so a server
    sees a handful of distinct values, but a StreamingPostProcessor is built per
    request and re.compile over ~15 escaped literals is ~12 us -- worth paying
    once per process rather than once per request.
    """
    if not strippable:
        return None
    # Longest-first so a marker that prefixes another cannot win.
    ordered = sorted(strippable, key=len, reverse=True)
    return re.compile("|".join(re.escape(m) for m in ordered))


class _TokenTextAligner:
    """Pair each output token with the text it decodes to.

    With a stop string, vLLM holds back the last characters of the text but not
    the token ids. Parsers split on ids, so an id that comes before its text
    makes them split at the wrong place. This holds ids back until their text
    arrives, and text back until its token is complete.
    """

    def __init__(
        self,
        tokenizer: TokenizerLike,
        sampling_params: SamplingParams,
        prompt_token_ids: Sequence[int],
    ) -> None:
        # vLLM's own detokenizer without the stop strings, so each token gets
        # exactly the text it has in the output.
        self._detokenizer = IncrementalDetokenizer.from_new_request(
            tokenizer,
            EngineCoreRequest(
                request_id="",
                prompt_token_ids=list(prompt_token_ids),
                mm_features=None,
                sampling_params=SamplingParams(
                    skip_special_tokens=sampling_params.skip_special_tokens,
                    spaces_between_special_tokens=(
                        sampling_params.spaces_between_special_tokens
                    ),
                ),
                pooling_params=None,
                arrival_time=0.0,
                lora_request=None,
                cache_salt=None,
                data_parallel_rank=None,
            ),
        )
        self._held: deque[tuple[int, int]] = deque()  # (token id, text length)
        self._text = ""

    def align(self, output: Any) -> tuple[Any, list[str]]:
        """Return a copy of output with only complete tokens, and their texts."""
        for token_id in output.token_ids or ():
            self._detokenizer.update([token_id], False)
            text = self._detokenizer.get_next_output_text(finished=True, delta=True)
            self._held.append((token_id, len(text)))
        self._text += output.text or ""

        stop_string_matched = isinstance(getattr(output, "stop_reason", None), str)
        token_ids: list[int] = []
        texts: list[str] = []
        position = 0
        while self._held:
            token_id, length = self._held[0]
            # The last output carries all the text there is.
            if not output.finish_reason and position + length > len(self._text):
                break
            self._held.popleft()
            # A token of a trimmed stop string has no text in the output.
            if stop_string_matched and length and position >= len(self._text):
                continue
            token_ids.append(token_id)
            texts.append(self._text[position : position + length])
            position += length
        if output.finish_reason:
            # Never drop text, even if a token decoded differently here.
            if texts:
                texts[-1] += self._text[position:]
            position = len(self._text)

        aligned = copy(output)
        aligned.token_ids = token_ids
        aligned.text = self._text[:position]
        self._text = self._text[position:]
        return aligned, texts


class _StructuredJsonDocument:
    """Finds the end of a structured response's leading JSON document.

    A port of the Rust unified parser's `StructuredJsonDocument::scan`, with the
    same root and boundary rules; offsets are `str` indices. Unlike Rust, a lone
    leading `[` is not held: this path only strips, and a special token such as
    Mistral's `[THINK]` arrives whole in one delta, where it is rejected.
    """

    __slots__ = ("opener", "started", "depth", "in_string", "escaped")

    def __init__(self) -> None:
        self.opener: str | None = None
        self.started = False
        self.depth = 0
        self.in_string = False
        self.escaped = False

    def scan(self, text: str) -> tuple[int, bool]:
        """Return how many leading characters of `text` belong to the document,
        and whether the document has ended (closed, cut off by unquoted markup,
        or never JSON)."""
        for at, character in enumerate(text):
            if not self.started:
                if character in " \r\n\t":
                    continue
                if self.opener is None and character in "{[":
                    self.opener = character
                    continue
                if self.opener is None and character == '"':
                    pass
                elif (self.opener == "{" and character in '"}') or (
                    self.opener == "["
                    and (character in ']{["-tfn' or "0" <= character <= "9")
                ):
                    self.depth = 1
                else:
                    # Not JSON (`42`, `[THINK]`, `{ <tool_call>`): own nothing.
                    return 0, True
                self.started = True
            if self.in_string:
                if self.escaped:
                    self.escaped = False
                elif character == "\\":
                    self.escaped = True
                elif character == '"':
                    self.in_string = False
            elif character == "<":
                # Unquoted markup cannot be JSON; the rest is not the document's.
                return at, True
            elif character == '"':
                self.in_string = True
            elif character in "{[":
                self.depth += 1
            elif character in "}]":
                self.depth -= 1
            if self.depth == 0 and not self.in_string:
                return at + 1, True
        return len(text), False


_GEMMA4_CHANNEL_OPEN = "<|channel>"
_GEMMA4_CHANNEL_CLOSE = "<channel|>"
_GEMMA4_THOUGHT_LABEL = "thought\n"
# Same marker as GEMMA4_EMPTY_THOUGHT_CHANNEL in lib/llm/src/preprocessor.rs.
_GEMMA4_EMPTY_THOUGHT_CHANNEL = (
    f"{_GEMMA4_CHANNEL_OPEN}{_GEMMA4_THOUGHT_LABEL}{_GEMMA4_CHANNEL_CLOSE}"
)


def is_gemma4_parser_pair(
    tool_parser_class: type[ToolParser] | None,
    reasoning_parser_class: type[ReasoningParser] | None,
) -> bool:
    """Whether the deployment pairs vLLM's Gemma 4 tool and reasoning parsers.

    Keyed on parser identity, not model name, like is_gemma4_tool_parser in
    lib/llm/src/preprocessor.rs.
    """
    if tool_parser_class is None or reasoning_parser_class is None:
        return False
    try:
        from vllm.parser.engine.registered_adapters import (
            Gemma4ParserReasoningAdapter,
            Gemma4ParserToolAdapter,
        )
    except ImportError:
        return False
    return issubclass(tool_parser_class, Gemma4ParserToolAdapter) and issubclass(
        reasoning_parser_class, Gemma4ParserReasoningAdapter
    )


def _tool_parser_uses_only_delta(tool_parser: ToolParser | None) -> bool:
    """Recognize the vLLM adapter and engine that only consume delta inputs."""
    if not isinstance(tool_parser, ParserEngineToolAdapter):
        return False

    # The stock adapter forwards history to the engine, whose base method
    # ignores it. An override at either layer may depend on the history.
    engine = getattr(tool_parser, "_parser_engine", None)
    engine_streaming = getattr(engine, "extract_tool_calls_streaming", None)
    return (
        getattr(tool_parser.extract_tool_calls_streaming, "__func__", None)
        is ParserEngineToolAdapter.extract_tool_calls_streaming
        and getattr(engine_streaming, "__func__", None)
        is ParserEngine.extract_tool_calls_streaming
    )


class StreamingPostProcessor:
    def __init__(
        self,
        *,
        tokenizer: TokenizerLike,
        request_for_sampling: ChatCompletionRequest,
        sampling_params: SamplingParams,
        prompt_token_ids: Sequence[int],
        tool_parser: ToolParser | None,
        reasoning_parser_class: type[ReasoningParser] | None,
        chat_template_kwargs: dict[str, Any],
        model_config: ModelConfig | None = None,
        response_reasoning_ended: bool | None = None,
        stream_response: bool = True,
        uses_dynamo_json_tool_call_fallback: bool = False,
        gemma4_parser_pair: bool = False,
        backend_defers_grammar: bool = False,
        tool_catalog_names: frozenset[str] | None = None,
        request_id: str | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.request_id = request_id
        self.request_for_sampling = request_for_sampling
        self.sampling_params = sampling_params
        self.tool_parser = tool_parser
        self._tool_parser_uses_only_delta = _tool_parser_uses_only_delta(tool_parser)
        self.stream_response = stream_response
        self.reasoning_is_done = bool(response_reasoning_ended)
        self._uses_dynamo_json_tool_call_fallback = uses_dynamo_json_tool_call_fallback
        self._backend_defers_grammar = backend_defers_grammar
        self._tool_catalog_names = tool_catalog_names
        # See https://github.com/ai-dynamo/dynamo/issues/8636 —
        # when the chat template runs with enable_thinking=False,
        # the reasoning open/close tags live in the prompt and the generated
        # output carries none — so is_reasoning_end_streaming() never fires,
        # reasoning_is_done stays false, and tool-call markup leaks into
        # reasoning_content. Skip the reasoning parser in that case.
        # `enable_thinking` is the convention adopted across the modern
        # reasoning-capable model families that vLLM supports; templates
        # that don't honor it simply leave it unset (no effect here).
        self.reasoning_parser = (
            reasoning_parser_class(
                tokenizer,
                chat_template_kwargs=chat_template_kwargs,
                model_config=model_config,
            )
            if _reasoning_parser_enabled(reasoning_parser_class, chat_template_kwargs)
            and response_reasoning_ended is not True
            else None
        )
        if self.reasoning_parser is not None:
            if response_reasoning_ended is None:
                self.reasoning_is_done = self.reasoning_parser.is_reasoning_end(
                    prompt_token_ids
                )
            if not self.reasoning_is_done:
                self.reasoning_parser.adjust_initial_state_from_prompt(prompt_token_ids)
        # The parser must still consume hidden reasoning so it cannot leak into
        # content, but neither the parsed reasoning nor its token metadata should
        # be projected into the response when the caller opted out.
        self._suppress_reasoning_output = (
            self.reasoning_parser is not None
            and not request_for_sampling.include_reasoning
        )
        self._fast_plain_text = (
            self.tool_parser is None
            and self.reasoning_parser is None
            and not self._uses_dynamo_json_tool_call_fallback
        )
        self._token_text_aligner = (
            _TokenTextAligner(tokenizer, sampling_params, prompt_token_ids)
            if self._vllm_holds_back_text() and not self._fast_plain_text
            # TODO: a parser that is not engine-based reads one token per call,
            # and aligned chunks can carry several.
            and (
                self.reasoning_parser is None
                or self.reasoning_is_done
                or self.reasoning_parser.engine_based_streaming
            )
            else None
        )
        self._reasoning_parser_streaming_started = False
        self._tool_parser_streaming_started = False

        # Gemma 4 with thinking off may write an empty thought channel itself; strip
        # only that leading channel, like disabled_reasoning_start in preprocessor.rs.
        self._empty_thought_pending = (
            gemma4_parser_pair
            and self._fast_plain_text
            and chat_template_kwargs.get("enable_thinking") is False
        )
        self._empty_thought_text = ""
        self._empty_thought_ids: list[int] = []
        self._empty_thought_channel_ids: list[int] | None = None
        if self._empty_thought_pending and {
            _GEMMA4_CHANNEL_OPEN,
            _GEMMA4_CHANNEL_CLOSE,
        } <= set(getattr(tokenizer, "all_special_tokens", ())):
            self._empty_thought_channel_ids = [
                tokenizer.convert_tokens_to_ids(_GEMMA4_CHANNEL_OPEN),
                *tokenizer.encode(_GEMMA4_THOUGHT_LABEL, add_special_tokens=False),
                tokenizer.convert_tokens_to_ids(_GEMMA4_CHANNEL_CLOSE),
            ]

        # Every ORIGINAL generated token id for this choice, in order (NVBug
        # 6678449b). The count is delegated to the pinned vLLM parser's own
        # `count_reasoning_tokens`, so it is never re-derived from parser output.
        # Deriving it was wrong three ways: the response projections drop or
        # defer it (`_suppress_reasoning_output`, and the non-streaming tool
        # path's terminal-delta buffering); a per-chunk classifier over-counts a
        # chunk carrying both kinds; and re-encoding decoded text drifts from the
        # original ids, because detokenisation is not injective -- one generated
        # id can re-encode to several.
        self._reasoning_token_ids: list[int] = []

        self._control_markers = tuple(
            t for t in getattr(tokenizer, "all_special_tokens", ()) if t
        )

        # Markers that may be removed from user-visible content: the tokenizer's
        # actual special tokens, minus any the active parser owns. Membership in
        # all_special_tokens is the test -- a literal that merely looks like a
        # control token (`<|not_a_real_special_token|>`) is ordinary generated
        # text and must survive. Built once: it cannot change for the lifetime of
        # this postprocessor, and compiled once per process (see the memo above).
        #
        # Gate on the CONFIGURED parser, not on `self.reasoning_parser`. What forces
        # skip_special_tokens=false is the deployment's parser NAME --
        # preprocessor.rs::parser_requires_special_tokens (PRE.1) matches static
        # names only, and vLLM's ParserEngine.adjust_request likewise -- so neither
        # sees this request's enable_thinking or response_reasoning_ended. Those are
        # exactly what null self.reasoning_parser just above, so an instance-keyed
        # gate is a no-op precisely on the requests that still receive raw markers.
        self._marker_strip_re: re.Pattern[str] | None = None
        if reasoning_parser_class is not None or self.tool_parser is not None:
            # A tool parser's own markers are its wire format, consumed
            # downstream; removing them here would blind the tool-start scan.
            owned = set(self._tool_start_markers()) | set(self._tool_end_markers())
            self._marker_strip_re = _compile_marker_strip_re(
                tuple(m for m in self._control_markers if m not in owned)
            )
        # A marker inside a string of a structured response's leading JSON document
        # is literal data; the gate mirrors the Rust parser's `owns_structured_json`.
        response_format = request_for_sampling.response_format
        self._structured_json: _StructuredJsonDocument | None = (
            _StructuredJsonDocument()
            if self._marker_strip_re is not None
            and response_format is not None
            and response_format.type != "text"
            and not _is_forced_tool_choice(request_for_sampling.tool_choice)
            and (self.reasoning_parser is None or self.reasoning_is_done)
            and not uses_dynamo_json_tool_call_fallback
            else None
        )

        self.previous_text = ""
        self._previous_token_ids: TokenIdPrefix = TokenIdPrefix()
        self.in_progress_tool_calls: dict[int, DeltaToolCall] = {}
        # The parser may not constrain the tool name, so enforce a named tool_choice
        # per parser index; only a call's first streaming delta carries its name.
        self._selected_tool_name = (
            _named_tool_choice_name(request_for_sampling.tool_choice)
            if tool_parser is not None or uses_dynamo_json_tool_call_fallback
            else None
        )
        self._accepted_tool_call_indices: dict[int, int] = {}
        self._rejected_tool_call_indices: set[int] = set()
        self._unnamed_tool_call_deltas: dict[int, DeltaToolCall] = {}
        # Per-choice tracking (https://github.com/ai-dynamo/dynamo/issues/8636) of whether a tool_call delta was
        # emitted on that choice, keyed by `output.index`. Required because
        # `n > 1` requests stream multiple choices interleaved; a remap on
        # one choice must not bleed into another. See _remap_finish_reason().
        self._tool_call_choices_emitted: set[int] = set()
        # Buffer for post-reasoning tool text when </think> and <tool_call>
        # arrive in the same chunk.  The streaming tool parser cannot handle
        # this correctly, so we accumulate text here and fall back to the
        # non-streaming extract_tool_calls() once the buffer is complete.
        self._tool_text_buffer: str | None = None
        self._pending_tool_opener = ""
        self._dynamo_json_fallback_chunks: dict[int, list[str]] = {}
        # Whole output of a fallback request whose reasoning is split at the end.
        self._dynamo_json_fallback_raw_chunks: dict[int, list[str]] = {}
        # Reasoning and answer text of the buffered non-streaming tool path.
        self._buffered_reasoning = ""
        self._buffered_content = ""
        # Set when that path falls back to the text split of the whole output.
        self._buffered_text_split = False

    def _vllm_holds_back_text(self) -> bool:
        """Whether vLLM sends token ids before their text (stop strings)."""
        stop = self.sampling_params.stop
        # The request's `stop` may be a plain string: it is copied as is.
        stops = [stop] if isinstance(stop, str) else stop or ()
        return not self.sampling_params.include_stop_str_in_output and any(
            len(s) > 1 for s in stops
        )

    @property
    def previous_token_ids(self) -> TokenIdPrefix:
        return self._previous_token_ids

    @previous_token_ids.setter
    def previous_token_ids(self, value: Sequence[int]) -> None:
        if isinstance(value, TokenIdPrefix):
            self._previous_token_ids = value
        else:
            self._previous_token_ids = TokenIdPrefix(value)

    @property
    def reasoning_token_total(self) -> int:
        """Reasoning tokens for this choice, per the parser's own counter."""
        if self.reasoning_parser is None:
            return 0
        return self.reasoning_parser.count_reasoning_tokens(self._reasoning_token_ids)

    def _decode_dynamo_json_fallback_tool_calls(
        self, text: str
    ) -> list[dict[str, Any]]:
        """Convert Dynamo's JSON fallback wire format into OpenAI tool calls."""
        try:
            tool_calls = json.loads(text, parse_constant=_reject_non_finite_json)
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(
                "Dynamo JSON tool-call fallback was not valid JSON"
            ) from exc

        # Keep catalogued calls visible to the HTTP allowlist, even when
        # the generation constraint only permits a subset.
        known_tool_names = self._tool_catalog_names
        if known_tool_names is None:
            known_tool_names = frozenset(
                tool.function.name for tool in self.request_for_sampling.tools or []
            )
        required_tool_name = self._selected_tool_name
        if required_tool_name is not None:
            tool_calls = [
                {
                    "name": required_tool_name,
                    "parameters": tool_calls,
                }
            ]
        elif not isinstance(tool_calls, list) or not tool_calls:
            raise ValueError(
                "Dynamo JSON tool-call fallback must contain a tool-call array"
            )

        if (
            self.request_for_sampling.parallel_tool_calls is False
            and len(tool_calls) > 1
        ):
            raise ValueError(
                "Dynamo JSON tool-call fallback returned multiple tool calls "
                "when parallel_tool_calls is false"
            )

        parsed_tool_calls: list[dict[str, Any]] = []
        for index, tool_call in enumerate(tool_calls):
            if not isinstance(tool_call, dict):
                raise TypeError(
                    "Dynamo JSON tool-call fallback entries must be objects"
                )
            name = tool_call.get("name")
            if "parameters" not in tool_call:
                raise TypeError(
                    "Dynamo JSON tool-call fallback entries must include parameters"
                )
            parameters = tool_call["parameters"]
            if not isinstance(name, str) or name not in known_tool_names:
                raise ValueError(
                    "Dynamo JSON tool-call fallback named an unavailable tool"
                )
            if required_tool_name is not None and name != required_tool_name:
                raise ValueError(
                    "Dynamo JSON tool-call fallback did not use the required tool"
                )
            parsed_tool_calls.append(
                DeltaToolCall(
                    index=index,
                    type="function",
                    id=make_tool_call_id(),
                    function=DeltaFunctionCall(
                        name=name,
                        arguments=json.dumps(parameters, separators=(",", ":")),
                    ),
                ).model_dump(exclude_none=True)
            )
        return parsed_tool_calls

    def _process_dynamo_json_fallback_tool_calls(
        self, output: Any, *, content: str | None, reasoning: str | None = None
    ) -> dict[str, Any] | None:
        """Buffer answer text for tool JSON while forwarding requested reasoning."""
        chunks = self._dynamo_json_fallback_chunks.setdefault(output.index, [])
        if content:
            chunks.append(content)
        delta: dict[str, Any] = {}
        if reasoning and not self._suppress_reasoning_output:
            delta = {"role": "assistant", "reasoning_content": reasoning}
        if not output.finish_reason:
            return self._build_choice(output, delta) if delta else None

        text = "".join(self._dynamo_json_fallback_chunks.pop(output.index))
        try:
            tool_calls = self._decode_dynamo_json_fallback_tool_calls(text)
        except (TypeError, ValueError):
            if text:
                delta.update(role="assistant", content=text)
            return self._build_choice(output, delta)

        delta.update(role="assistant", tool_calls=tool_calls)
        return self._build_choice(output, delta)

    def _process_dynamo_json_fallback_after_text_split(
        self, output: Any
    ) -> dict[str, Any] | None:
        chunks = self._dynamo_json_fallback_raw_chunks.setdefault(output.index, [])
        chunks.append(output.text or "")
        if not output.finish_reason:
            return None
        assert self.reasoning_parser is not None
        reasoning, content = self.reasoning_parser.extract_reasoning(
            "".join(self._dynamo_json_fallback_raw_chunks.pop(output.index)),
            request=self.request_for_sampling,
        )
        return self._process_dynamo_json_fallback_tool_calls(
            output, content=content, reasoning=reasoning
        )

    def _should_buffer_for_non_streaming_tool_parse(self) -> bool:
        return (
            not self.stream_response
            and self.tool_parser is not None
            and self.request_for_sampling.tool_choice != "none"
        )

    @staticmethod
    def _merge_tool_call(
        existing: DeltaToolCall | None, incoming: DeltaToolCall
    ) -> DeltaToolCall:
        if existing is None:
            if incoming.function and incoming.function.arguments is None:
                incoming.function.arguments = ""
            return incoming
        if incoming.id and not existing.id:
            existing.id = incoming.id
        if incoming.type and not existing.type:
            existing.type = incoming.type
        if incoming.function:
            if existing.function is None:
                existing.function = incoming.function
                if existing.function.arguments is None:
                    existing.function.arguments = ""
            else:
                if incoming.function.name and not existing.function.name:
                    existing.function.name = incoming.function.name
                if incoming.function.arguments:
                    if existing.function.arguments is None:
                        existing.function.arguments = ""
                    existing.function.arguments += incoming.function.arguments
        return existing

    def _is_control_only_content(self, content: str | None) -> bool:
        if not content:
            return True
        stripped = content
        for marker in self._control_markers:
            stripped = stripped.replace(marker, "")
        return stripped.strip() == ""

    def _should_parse_tools(self) -> bool:
        return (
            self.tool_parser is not None
            and self.request_for_sampling.tool_choice != "none"
        )

    def _needs_streaming_token_ids(self) -> bool:
        """Whether any streaming parser can still consume previous_token_ids."""
        if self._tool_text_buffer is not None:
            return False
        if not self.reasoning_is_done and self.reasoning_parser is not None:
            return True
        return (
            not self._tool_parser_uses_only_delta
            and self._should_parse_tools()
            and not self._uses_dynamo_json_tool_call_fallback
        )

    def _tool_parser_terminal_markers(self, names: tuple[str, ...]) -> tuple[str, ...]:
        parser_engine = getattr(self.tool_parser, "_parser_engine", None)
        parser_engine_config = getattr(parser_engine, "parser_engine_config", None)
        terminals = getattr(parser_engine_config, "terminals", None)
        if not isinstance(terminals, dict):
            return ()

        markers: list[str] = []
        for name in names:
            marker = terminals.get(name)
            if isinstance(marker, str) and marker:
                markers.append(marker)
        return tuple(markers)

    def _tool_start_markers(self) -> tuple[str, ...]:
        markers = [
            getattr(self.tool_parser, "tool_call_start_token", None),
            # MistralToolParser names its [TOOL_CALLS] marker bot_token.
            getattr(self.tool_parser, "bot_token", None),
            *self._tool_parser_terminal_markers(("TOOL_START", "FUNC_PREFIX")),
        ]
        return tuple(
            dict.fromkeys(
                marker for marker in markers if isinstance(marker, str) and marker
            )
        )

    def _tool_end_markers(self) -> tuple[str, ...]:
        markers = [
            getattr(self.tool_parser, "tool_call_end_token", None),
            *self._tool_parser_terminal_markers(("TOOL_END", "FUNC_END")),
        ]
        return tuple(
            dict.fromkeys(
                marker for marker in markers if isinstance(marker, str) and marker
            )
        )

    # A text-grammar reasoning parser can only split the stream if the model's
    # content-kind control markers survive detokenisation, which is why
    # ParserEngine.adjust_request forces `skip_special_tokens = False`. But nothing
    # then removes the markers the parser did NOT consume, so terminal ones leak
    # into user-visible content, e.g.:
    #     content = "<|end_message|>408<|end_message|>"
    # As shipped the two settings are mutually exclusive: the default strips the
    # markers before the parser can split (reasoning is silently dropped), and
    # False leaks them into the answer. Keep the markers for the parser, then strip
    # the residue afterwards.
    #
    # Scope is deliberately narrow: only when a parser is actually active (the only
    # case where skip_special_tokens was forced off), and only over literals that
    # are genuinely in `tokenizer.all_special_tokens`. `reasoning` is left untouched
    # -- it is already clean, and rewriting it would risk mangling legitimate text
    # the model quoted.
    def _strip_control_markers(self, text: str | None) -> str | None:
        if not text or self._marker_strip_re is None:
            return text
        return self._marker_strip_re.sub("", text)

    @staticmethod
    def _compose_delta_message(
        reasoning: str | None, content: str | None
    ) -> DeltaMessage | None:
        delta_message = DeltaMessage(reasoning=reasoning, content=content)
        if not delta_message.reasoning and not delta_message.content:
            return None
        return delta_message

    @staticmethod
    def _merge_delta_messages(
        current: DeltaMessage | None,
        incoming: DeltaMessage | None,
    ) -> DeltaMessage | None:
        """Append a parser flush delta to the delta produced for this chunk."""
        if incoming is None:
            return current
        if current is None:
            return incoming
        if incoming.content:
            current.content = (current.content or "") + incoming.content
        if incoming.reasoning:
            current.reasoning = (current.reasoning or "") + incoming.reasoning
        if incoming.tool_calls:
            current.tool_calls = (current.tool_calls or []) + incoming.tool_calls
        return current

    @staticmethod
    def _finish_engine_parser(parser: Any) -> DeltaMessage | None:
        if parser is None or not parser.engine_based_streaming:
            return None
        return cast(_EngineBasedStreamingParser, parser).finish_streaming()

    def _add_tool_call_from_extracted(self, index: int, tool_call: Any) -> None:
        tool_delta = DeltaToolCall(
            index=index,
            type="function",
            id=(tool_call.id if tool_call.id else make_tool_call_id()),
            function=DeltaFunctionCall(
                name=tool_call.function.name,
                arguments=tool_call.function.arguments,
            ),
        )
        existing = self.in_progress_tool_calls.get(index)
        self.in_progress_tool_calls[index] = self._merge_tool_call(existing, tool_delta)

    def _extract_tool_calls_from_text(
        self, text: str, *, saved_reasoning: str | None = None
    ) -> DeltaMessage | None:
        if self.tool_parser is None:
            return self._compose_delta_message(saved_reasoning, None)

        # A buffered parse replaces the streaming path; do not flush stale
        # engine-stream state again when finish_reason is processed.
        self._tool_parser_streaming_started = False
        extracted = self.tool_parser.extract_tool_calls(text, self.request_for_sampling)
        if extracted.tools_called:
            tool_calls = extracted.tool_calls
            if self._selected_tool_name is not None:
                tool_calls = [
                    call
                    for call in tool_calls
                    if call.function.name == self._selected_tool_name
                ]
                dropped_names = [
                    call.function.name
                    for call in extracted.tool_calls
                    if call.function.name != self._selected_tool_name
                ]
                if dropped_names:
                    logger.warning(
                        "request %s: dropping %d tool call(s) that do not match "
                        "the named tool_choice %r: %s%s",
                        self.request_id,
                        len(dropped_names),
                        self._selected_tool_name,
                        ", ".join(
                            _tool_name_for_log(name)
                            for name in dropped_names[:_MAX_LOGGED_TOOL_NAMES]
                        ),
                        ", ..." if len(dropped_names) > _MAX_LOGGED_TOOL_NAMES else "",
                    )
            for i, tool_call in enumerate(tool_calls):
                self._add_tool_call_from_extracted(i, tool_call)
            return self._compose_delta_message(
                saved_reasoning, extracted.content or None
            )

        return self._compose_delta_message(saved_reasoning, extracted.content or None)

    def _extract_tool_calls_streaming(
        self,
        *,
        current_text: str,
        delta_text: str,
        delta_token_ids: list[int],
        current_token_ids: Sequence[int],
    ) -> DeltaMessage | None:
        if self.tool_parser is None:
            return None
        self._tool_parser_streaming_started = True
        return self.tool_parser.extract_tool_calls_streaming(
            previous_text=self.previous_text,
            current_text=current_text,
            delta_text=delta_text,
            previous_token_ids=self.previous_token_ids,
            current_token_ids=current_token_ids,
            delta_token_ids=delta_token_ids,
            request=self.request_for_sampling,
        )

    def _admit_streaming_tool_calls(
        self, tool_calls: list[DeltaToolCall]
    ) -> list[DeltaToolCall]:
        """Keep only deltas of calls to the selected tool, with client indices."""
        admitted: list[DeltaToolCall] = []
        for tool_delta in tool_calls:
            index = tool_delta.index
            if index in self._rejected_tool_call_indices:
                continue
            client_index = self._accepted_tool_call_indices.get(index)
            if client_index is None:
                held = self._unnamed_tool_call_deltas.pop(index, None)
                if held is not None:
                    tool_delta = self._merge_tool_call(held, tool_delta)
                name = tool_delta.function.name if tool_delta.function else None
                if not name:
                    self._unnamed_tool_call_deltas[index] = tool_delta
                    continue
                if name != self._selected_tool_name:
                    self._rejected_tool_call_indices.add(index)
                    logger.warning(
                        "request %s: dropping tool call that does not match the "
                        "named tool_choice %r: %s",
                        self.request_id,
                        self._selected_tool_name,
                        _tool_name_for_log(name),
                    )
                    continue
                client_index = len(self._accepted_tool_call_indices)
                self._accepted_tool_call_indices[index] = client_index
            if client_index != index:
                # Copy: the parser may still hold this delta by its own index.
                tool_delta = tool_delta.model_copy(update={"index": client_index})
            admitted.append(tool_delta)
        return admitted

    def _merge_streaming_tool_calls(self, tool_calls: list[DeltaToolCall]) -> None:
        for tool_delta in tool_calls:
            existing = self.in_progress_tool_calls.get(tool_delta.index)
            merged = self._merge_tool_call(existing, tool_delta)
            self.in_progress_tool_calls[tool_delta.index] = merged

    def _dump_in_progress_tool_calls(self) -> list[dict[str, Any]]:
        return [
            tool_call.model_dump(exclude_none=True)
            for _, tool_call in self.in_progress_tool_calls.items()
        ]

    def _remap_finish_reason(
        self, output_index: int, finish_reason: str | None
    ) -> str | None:
        # Per https://github.com/ai-dynamo/dynamo/issues/8636 — OpenAI ChatCompletion finish_reason must be "tool_calls"
        # when the model called a tool. vLLM stops at <|im_end|> and reports
        # "stop"; remap once a tool_call delta has been emitted on THIS
        # choice. Per-choice tracking is required for `n > 1` requests —
        # choice 0 emitting tool_calls must not remap choice 1's stop.
        # Spec: https://github.com/openai/openai-openapi/blob/master/openapi.yaml
        if finish_reason == "stop" and output_index in self._tool_call_choices_emitted:
            return "tool_calls"
        return finish_reason

    def _emit_tool_calls_choice(self, output: Any) -> dict[str, Any]:
        self._tool_call_choices_emitted.add(output.index)
        choice = {
            "index": output.index,
            "delta": {
                "role": "assistant",
                "tool_calls": self._dump_in_progress_tool_calls(),
            },
            "finish_reason": self._remap_finish_reason(
                output.index, output.finish_reason
            ),
            "logprobs": (None if self._suppress_reasoning_output else output.logprobs),
        }
        self.in_progress_tool_calls.clear()
        return choice

    def _build_choice(self, output: Any, delta: dict[str, Any]) -> dict[str, Any]:
        if delta.get("tool_calls"):
            self._tool_call_choices_emitted.add(output.index)
        # The single strip point. Every choice this class emits passes through here,
        # so the invariant "no unconsumed control marker reaches the client" is
        # enforced once at the funnel rather than at each producer -- stripping at
        # the producers as well only re-scans text that is about to be scanned.
        if isinstance(delta.get("content"), str):
            content = delta["content"]
            if self._structured_json is None or not content:
                stripped = self._strip_control_markers(content)
            else:
                owned, ended = self._structured_json.scan(content)
                if ended:
                    self._structured_json = None
                stripped = content[:owned] + (
                    self._strip_control_markers(content[owned:]) or ""
                )
            if stripped:
                delta["content"] = stripped
            else:
                delta.pop("content", None)
        return {
            "index": output.index,
            "delta": delta,
            "finish_reason": self._remap_finish_reason(
                output.index, output.finish_reason
            ),
            "logprobs": (None if self._suppress_reasoning_output else output.logprobs),
        }

    def _process_non_streaming_tool_output(self, output: Any) -> dict[str, Any] | None:
        delta_token_ids = list(output.token_ids or [])
        delta_text = output.text or ""
        current_text = self.previous_text + delta_text

        # Split reasoning chunk by chunk, as the streaming path does. The
        # streaming parser ends reasoning on the end token's id; the text-only
        # extract_reasoning() would also end it at the same marker spelled with
        # ordinary tokens, and return the rest of the reasoning as content.
        # A parser that is not engine-based may read one token per streaming
        # call (hunyuan_a13b asserts it). On a multi-token chunk (e.g. MTP),
        # split the whole output with extract_reasoning() at the end instead.
        if (
            not self._buffered_text_split
            and not self.reasoning_is_done
            and self.reasoning_parser
            and not self.reasoning_parser.engine_based_streaming
            and len(delta_token_ids) > 1
        ):
            self._buffered_text_split = True
            self.previous_token_ids = self.previous_token_ids.cleared()
        split: DeltaMessage | None = DeltaMessage(content=delta_text)
        if (
            not self.reasoning_is_done
            and self.reasoning_parser
            and not self._buffered_text_split
        ):
            current_token_ids = self.previous_token_ids.extend(delta_token_ids)
            split = self.reasoning_parser.extract_reasoning_streaming(
                self.previous_text,
                current_text,
                delta_text,
                self.previous_token_ids,
                current_token_ids,
                delta_token_ids,
            )
            if self.reasoning_parser.engine_based_streaming:
                reasoning_ended = (
                    self.reasoning_parser.has_engine_confirmed_reasoning_end()
                )
            else:
                reasoning_ended = self.reasoning_parser.is_reasoning_end_streaming(
                    current_token_ids, delta_token_ids
                )
            if reasoning_ended or output.finish_reason:
                split = self._merge_delta_messages(
                    split, self._finish_engine_parser(self.reasoning_parser)
                )
            if reasoning_ended:
                self.reasoning_is_done = True
            self.previous_token_ids = (
                current_token_ids.cleared()
                if reasoning_ended or output.finish_reason
                else current_token_ids
            )
        if split is not None:
            self._buffered_reasoning += split.reasoning or ""
            self._buffered_content += split.content or ""

        self.previous_text = current_text
        if not output.finish_reason:
            return None

        if self._buffered_text_split and self.reasoning_parser:
            reasoning, content = self.reasoning_parser.extract_reasoning(
                current_text,
                request=self.request_for_sampling,
            )
            self._buffered_reasoning = reasoning or ""
            self._buffered_content = content or ""

        saved_reasoning = self._buffered_reasoning or None
        if not self.request_for_sampling.include_reasoning:
            saved_reasoning = None

        delta_message = self._extract_tool_calls_from_text(
            self._buffered_content,
            saved_reasoning=saved_reasoning,
        )
        if delta_message is None:
            if self.in_progress_tool_calls:
                return self._emit_tool_calls_choice(output)
            return self._build_choice(output, {})

        delta: dict[str, Any] = {"role": "assistant"}
        if delta_message.content:
            delta["content"] = delta_message.content
        if delta_message.reasoning:
            delta["reasoning_content"] = delta_message.reasoning
        if self.in_progress_tool_calls:
            delta["tool_calls"] = self._dump_in_progress_tool_calls()
            self.in_progress_tool_calls.clear()
        if len(delta) == 1:
            delta = {}
        return self._build_choice(output, delta)

    def _strip_leading_empty_thought(self, output: Any, delta_text: str) -> str | None:
        """Drop a leading empty Gemma 4 thought channel from the fast path.

        Returns None while the buffered text could still become the channel,
        otherwise the text to emit. Follows strip_leading_reasoning_start_from_stream
        in lib/llm/src/preprocessor.rs: leading whitespace is ignored for
        matching, a full match is removed, and a mismatch or the end of the
        stream flushes the buffer unchanged.
        """
        self._empty_thought_text += delta_text
        self._empty_thought_ids.extend(output.token_ids or [])
        buffered = self._empty_thought_text
        trimmed = buffered.lstrip()
        # The ids decide the bare-label form; once markers were removed the text
        # alone cannot tell an empty channel from an answer starting "thought\n".
        channel_ids = self._empty_thought_channel_ids
        ids = self._empty_thought_ids
        if channel_ids is not None and ids and ids[0] != channel_ids[0]:
            try:
                channel_start = ids.index(channel_ids[0])
            except ValueError:
                channel_start = len(ids)
            # Match lstrip() without treating ordinary text or hidden special
            # tokens before the opener as whitespace.
            prefix = self.tokenizer.decode(
                ids[:channel_start], skip_special_tokens=False
            )
            if prefix.isspace():
                ids = ids[channel_start:]
        ids_complete = (
            channel_ids is not None and ids[: len(channel_ids)] == channel_ids
        )
        ids_partial = (
            channel_ids is not None
            and len(ids) < len(channel_ids)
            and ids == channel_ids[: len(ids)]
        )

        remainder: str | None = None
        if trimmed.startswith(_GEMMA4_EMPTY_THOUGHT_CHANNEL):
            remainder = trimmed[len(_GEMMA4_EMPTY_THOUGHT_CHANNEL) :]
        elif ids_complete and trimmed.startswith(_GEMMA4_THOUGHT_LABEL):
            remainder = trimmed[len(_GEMMA4_THOUGHT_LABEL) :]
        elif not output.finish_reason and (
            _GEMMA4_EMPTY_THOUGHT_CHANNEL.startswith(trimmed)
            # Also hold after the ids are complete: a request `stop` makes
            # vLLM's detokenizer hold text back, so text can lag the ids.
            or (
                (ids_partial or ids_complete)
                and _GEMMA4_THOUGHT_LABEL.startswith(trimmed)
            )
        ):
            return None

        self._empty_thought_pending = False
        self._empty_thought_text = ""
        self._empty_thought_ids = []
        return buffered if remainder is None else remainder

    def process_output(self, output: Any) -> dict[str, Any] | None:
        # BEFORE any branch below: every path must feed the ledger, including
        # the ones that emit nothing for this chunk.
        """Parse one engine chunk into a response choice, or wait for buffered output."""
        if self.reasoning_parser is not None:
            self._reasoning_token_ids.extend(output.token_ids or [])
        if self._token_text_aligner is not None:
            output, _ = self._token_text_aligner.align(output)
            if not output.token_ids and not output.finish_reason:
                return None
        # Fallback JSON skips the reasoning parser unless output may still open
        # with reasoning (GLM prompt state, or a worker that defers the grammar).
        if self._uses_dynamo_json_tool_call_fallback and (
            self.reasoning_parser is None
            or self.reasoning_is_done
            or not (
                isinstance(self.reasoning_parser, Glm47MoeParserReasoningAdapter)
                or self._backend_defers_grammar
            )
        ):
            return self._process_dynamo_json_fallback_tool_calls(
                output, content=output.text
            )
        # A parser that is not engine-based may read one token per streaming
        # call (hunyuan_a13b asserts it), and the tool call waits for the last
        # chunk anyway, so split the whole output with extract_reasoning().
        if (
            self._uses_dynamo_json_tool_call_fallback
            and self.reasoning_parser is not None
            and not self.reasoning_parser.engine_based_streaming
        ):
            return self._process_dynamo_json_fallback_after_text_split(output)
        if (
            not self._uses_dynamo_json_tool_call_fallback
            and self._should_buffer_for_non_streaming_tool_parse()
        ):
            return self._process_non_streaming_tool_output(output)

        # TODO: Emit the role only once per choice here instead of relying on
        # HTTP stream deduplication to remove repeated postprocessor roles.
        delta_token_ids = list(output.token_ids or [])
        # vLLM output_processor already applies stop-token/stop-string trimming
        # to text. Re-detokenizing from token_ids can reintroduce stop markers.
        delta_text = output.text or ""
        delta: dict[str, Any] = {}
        if self._fast_plain_text:
            if self._empty_thought_pending:
                held = self._strip_leading_empty_thought(output, delta_text)
                if held is None:
                    return None
                delta_text = held
            if delta_text:
                delta = {
                    "role": "assistant",
                    "content": delta_text,
                }
            elif output.finish_reason:
                delta = {}
            else:
                return None
            return self._build_choice(output, delta)

        if self._pending_tool_opener:
            delta_text = self._pending_tool_opener + delta_text
            self._pending_tool_opener = ""
            markers = self._tool_start_markers()
            if any(delta_text.startswith(marker) for marker in markers):
                self._tool_text_buffer = ""
                self.previous_token_ids = TokenIdPrefix()
            elif any(marker.startswith(delta_text) for marker in markers):
                if not output.finish_reason:
                    self._pending_tool_opener = delta_text
                    return None
                return self._build_choice(
                    output, {"role": "assistant", "content": delta_text}
                )

        current_text = self.previous_text + delta_text
        current_token_ids = (
            self.previous_token_ids.extend(delta_token_ids)
            if self._needs_streaming_token_ids()
            else self.previous_token_ids
        )

        delta_message: DeltaMessage | None = DeltaMessage(content=delta_text)

        # ------------------------------------------------------------------
        # Drain the tool-text buffer (populated when </think> and <tool_call>
        # arrived in the same chunk).  The streaming tool parser cannot
        # handle that transition correctly, so we accumulate text here and
        # use the non-streaming extract_tool_calls() once complete.
        # ------------------------------------------------------------------
        if self._tool_text_buffer is not None:
            self._tool_text_buffer += delta_text
            # Parse once at the end: with multi-token steps (e.g. MTP) a chunk
            # can close one call and open the next, and splitting the response
            # between this parse and the streaming parser drops or re-indexes
            # the later calls.
            if output.finish_reason:
                buffered_text = self._tool_text_buffer
                self._tool_text_buffer = None
                delta_message = self._extract_tool_calls_from_text(buffered_text)
            else:
                # Still accumulating; emit nothing for this chunk.
                self.previous_text = current_text
                return None

        elif not self.reasoning_is_done and self.reasoning_parser:
            self._reasoning_parser_streaming_started = True
            delta_message = self.reasoning_parser.extract_reasoning_streaming(
                self.previous_text,
                current_text,
                delta_text,
                self.previous_token_ids,
                current_token_ids,
                delta_token_ids,
            )

            # When reasoning ends in this chunk, reset accumulated state.
            # If there is post-reasoning content (e.g. <tool_call> markup),
            # an engine-based tool parser streams it; otherwise buffer it for
            # non-streaming extraction rather than feeding it to a streaming
            # tool parser that cannot handle the combined reasoning-end +
            # tool-start in a single chunk.
            if self.reasoning_parser.engine_based_streaming:
                reasoning_ended = (
                    self.reasoning_parser.has_engine_confirmed_reasoning_end()
                )
            else:
                reasoning_ended = self.reasoning_parser.is_reasoning_end_streaming(
                    current_token_ids, delta_token_ids
                )

            if reasoning_ended:
                delta_message = self._merge_delta_messages(
                    delta_message,
                    self._finish_engine_parser(self.reasoning_parser),
                )
                self._reasoning_parser_streaming_started = False
                self.reasoning_is_done = True
                saved_reasoning = delta_message.reasoning if delta_message else None
                post_content = (delta_message.content if delta_message else None) or ""

                self.previous_text = ""
                self.previous_token_ids = TokenIdPrefix()
                current_text = ""
                current_token_ids = self.previous_token_ids

                tool_start_markers = self._tool_start_markers()
                if self._uses_dynamo_json_tool_call_fallback:
                    delta_message = self._compose_delta_message(
                        saved_reasoning, post_content or None
                    )
                elif (
                    post_content
                    and self._should_parse_tools()
                    and self.tool_parser is not None
                    and self.tool_parser.engine_based_streaming
                ):
                    # An engine-based tool parser holds back an opener split
                    # across steps, so the text after the reasoning end goes to
                    # it with its token IDs. Emitting that text as content here
                    # leaked a partial opener and lost the tool call.
                    current_text = post_content
                    post_content_token_ids = list(
                        self.reasoning_parser.extract_content_ids(delta_token_ids)
                    )
                    if not self._tool_parser_uses_only_delta:
                        current_token_ids = self.previous_token_ids.extend(
                            post_content_token_ids
                        )
                    delta_message = self._merge_delta_messages(
                        self._compose_delta_message(saved_reasoning, None),
                        self._extract_tool_calls_streaming(
                            current_text=current_text,
                            delta_text=current_text,
                            current_token_ids=current_token_ids,
                            delta_token_ids=post_content_token_ids,
                        ),
                    )
                elif post_content and any(
                    marker in post_content for marker in tool_start_markers
                ):
                    # Tool call markup present — buffer for non-streaming
                    # extraction (streaming parser can't handle the combined
                    # reasoning-end + tool-start in a single chunk).
                    self._tool_text_buffer = post_content
                    if output.finish_reason:
                        # If finish_reason is already set, this is the final
                        # chunk; parse buffered text now instead of waiting for
                        # a later call that will never happen.
                        buffered_text = self._tool_text_buffer
                        self._tool_text_buffer = None
                        delta_message = self._extract_tool_calls_from_text(
                            buffered_text,
                            saved_reasoning=saved_reasoning,
                        )
                    else:
                        delta_message = self._compose_delta_message(
                            saved_reasoning,
                            None,
                        )
                else:
                    if post_content and not output.finish_reason:
                        # Hold only the trailing text that can complete a tool opener.
                        # The preceding text can still be streamed immediately.
                        prefix_length = max(
                            (
                                size
                                for marker in tool_start_markers
                                for size in range(1, len(marker))
                                if post_content.endswith(marker[:size])
                            ),
                            default=0,
                        )
                        if prefix_length:
                            self._pending_tool_opener = post_content[-prefix_length:]
                            post_content = post_content[:-prefix_length]
                    delta_message = self._compose_delta_message(
                        reasoning=saved_reasoning,
                        content=post_content if post_content else None,
                    )
            elif (
                delta_message
                and delta_message.content
                and not delta_message.reasoning
                and self._should_parse_tools()
                and not self._uses_dynamo_json_tool_call_fallback
            ):
                # Reasoning parser returned content (not reasoning).
                # The model may have skipped reasoning and gone straight
                # to tool calls (e.g. Mistral [TOOL_CALLS] without
                # [THINK]...[/THINK]).  Let the tool parser decide.
                delta_message = self._extract_tool_calls_streaming(
                    current_text=current_text,
                    delta_text=delta_text,
                    current_token_ids=current_token_ids,
                    delta_token_ids=delta_token_ids,
                )
        else:
            if self._should_parse_tools():
                no_prev_reasoning = (
                    delta_message
                    and delta_message.content
                    and not delta_message.reasoning
                )
                if self.reasoning_is_done or no_prev_reasoning:
                    delta_message = self._extract_tool_calls_streaming(
                        current_text=current_text,
                        delta_text=delta_text,
                        current_token_ids=current_token_ids,
                        delta_token_ids=delta_token_ids,
                    )

        if output.finish_reason:
            if self._reasoning_parser_streaming_started:
                delta_message = self._merge_delta_messages(
                    delta_message,
                    self._finish_engine_parser(self.reasoning_parser),
                )
                self._reasoning_parser_streaming_started = False
            if self._tool_parser_streaming_started:
                delta_message = self._merge_delta_messages(
                    delta_message,
                    self._finish_engine_parser(self.tool_parser),
                )
                self._tool_parser_streaming_started = False

        if self._uses_dynamo_json_tool_call_fallback:
            self.previous_text = current_text
            self.previous_token_ids = (
                current_token_ids.cleared()
                if output.finish_reason or not self._needs_streaming_token_ids()
                else current_token_ids
            )
            return self._process_dynamo_json_fallback_tool_calls(
                output,
                content=delta_message.content if delta_message else None,
                reasoning=delta_message.reasoning if delta_message else None,
            )

        choice = None
        if delta_message is None:
            if self.in_progress_tool_calls:
                choice = self._emit_tool_calls_choice(output)
            elif output.finish_reason:
                choice = self._build_choice(output, {})
        else:
            if delta_message.tool_calls and self._selected_tool_name is not None:
                # Filter before the branches below: a chunk whose calls are all
                # dropped must still reach the finish_reason branch.
                delta_message.tool_calls = self._admit_streaming_tool_calls(
                    delta_message.tool_calls
                )
            if delta_message.tool_calls:
                self._merge_streaming_tool_calls(delta_message.tool_calls)

            reasoning = (
                None if self._suppress_reasoning_output else delta_message.reasoning
            )
            if delta_message.content or reasoning:
                delta = {"role": "assistant"}
                content = delta_message.content
                if self.in_progress_tool_calls and self._is_control_only_content(
                    content
                ):
                    content = None
                if content:
                    delta["content"] = content
                if reasoning:
                    delta["reasoning_content"] = reasoning
                if self.in_progress_tool_calls:
                    delta["tool_calls"] = self._dump_in_progress_tool_calls()
                    self.in_progress_tool_calls.clear()
                if len(delta) > 1:
                    choice = self._build_choice(output, delta)
            elif delta_message.tool_calls:
                if self.in_progress_tool_calls:
                    # Emit each parser delta instead of waiting for a quiet chunk.
                    choice = self._emit_tool_calls_choice(output)
            elif self.in_progress_tool_calls:
                choice = self._emit_tool_calls_choice(output)
            elif output.finish_reason:
                choice = self._build_choice(output, {})

        self.previous_text = current_text
        self.previous_token_ids = (
            current_token_ids.cleared()
            if output.finish_reason or not self._needs_streaming_token_ids()
            else current_token_ids
        )
        return choice
