#  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#  SPDX-License-Identifier: Apache-2.0

"""Parse output with a vLLM parser that the configured parser names stand for.

Some vLLM formats (``hf`` and ``beam``, for example) register reasoning and
tool parser names whose classes expose ``unified_parser_cls``. They select one
``vllm.parser.Parser``, which implements neither of the split interfaces that
``StreamingPostProcessor`` drives. This module uses it as vLLM's chat serving
does: one parser adjusts the rendered request and another one per choice
parses that choice's output through vLLM's ``ChatStreamProcessor``.

vLLM composes such a parser itself only for its response-template classes. For
a plugin class that defines ``unified_parser_cls`` otherwise, ``ParserManager``
returns vLLM's ``DelegatingParser`` over the named classes, which is the parser
vLLM's own server would run for those names.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm.entrypoints.openai.chat_completion.stream_processor import ChatStreamProcessor
from vllm.exceptions import VLLMValidationError
from vllm.parser import Parser, ParserManager
from vllm.reasoning import ReasoningParserManager
from vllm.sampling_params import StructuredOutputsParams
from vllm.tool_parsers import ToolParserManager

from dynamo.common.utils.structural_tag import (
    structural_tag_backend_compatible,
    structural_tag_backend_error,
    supports_structural_tag_format,
)
from dynamo.llm.exceptions import InvalidArgument

from .prepost import (
    _guided_decoding_from_structured_outputs,
    _is_forced_tool_choice,
    _request_for_vllm_structural_tag,
    _should_build_tool_call_guidance,
)
from .utils import legacy_guided_decoding

if TYPE_CHECKING:
    from vllm.config import ModelConfig
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.tokenizers import TokenizerLike


def resolve_unified_parser(
    tool_parser_name: str | None,
    reasoning_parser_name: str | None,
    tokenizer: TokenizerLike,
) -> type[Parser] | None:
    """The unified parser the configured parser names stand for.

    ``None`` when neither name stands for one, so the split parsers serve the
    model as before. Raises ``TypeError``, as vLLM's server does at startup,
    for names vLLM cannot combine or a tokenizer the parser cannot read.
    """
    named_classes = []
    if tool_parser_name:
        named_classes.append(ToolParserManager.get_tool_parser(tool_parser_name))
    if reasoning_parser_name:
        named_classes.append(
            ReasoningParserManager.get_reasoning_parser(reasoning_parser_name)
        )
    if not any(hasattr(cls, "unified_parser_cls") for cls in named_classes):
        return None
    # vLLM selects a named tool parser only with --enable-auto-tool-choice.
    # This frontend runs a named tool parser for every request with tools, as
    # it does for split parsers.
    return ParserManager.get_parser(
        tool_parser_name=tool_parser_name,
        reasoning_parser_name=reasoning_parser_name,
        enable_auto_tools=True,
        tokenizer=tokenizer,
    )


def new_unified_parser(
    parser_class: type[Parser],
    tokenizer: TokenizerLike,
    request: ChatCompletionRequest,
    chat_template_kwargs: dict[str, Any],
    model_config: ModelConfig | None,
) -> Parser:
    """A parser for one request or choice, built as vLLM's chat serving builds it."""
    return parser_class(
        tokenizer,
        request.tools,
        chat_template_kwargs=chat_template_kwargs,
        model_config=model_config,
    )


def adjust_unified_request(
    parser: Parser,
    request: ChatCompletionRequest,
    prompt_token_ids: list[int],
    *,
    structural_tag_mode: str,
    structural_tag_scope: str,
    structural_tag_schema: str,
    structural_tag_backend: str | None,
) -> tuple[ChatCompletionRequest, dict[str, Any] | None]:
    """Let ``parser`` adjust the rendered request, as vLLM's renderer does.

    Returns the adjusted request and the guided decoding it holds, which is all
    the guidance the worker gets.
    """
    parser_class = type(parser)
    if parser_class.tool_parser_cls is None and _is_forced_tool_choice(
        request.tool_choice
    ):
        # Split parsers always constrain a forced call. Without a tool parser
        # this one would return the call as content, unconstrained.
        raise InvalidArgument(
            "A required or named tool_choice needs a tool call parser, but "
            f"{parser_class.__name__} was selected with --reasoning-parser "
            "only. Start the frontend with the same --tool-call-parser."
        )
    client_outputs = (request.structured_outputs, request.response_format)
    legacy_guidance = legacy_guided_decoding(request.model_extra or {})
    legacy_outputs = None
    if legacy_guidance:
        # The parser reads the request's own fields. A legacy constraint takes
        # precedence over them, as it does for split parsers.
        legacy_outputs = StructuredOutputsParams(**legacy_guidance)
        request.structured_outputs = legacy_outputs
        request.response_format = None
    # vLLM's renderer adjusts the request only when this holds. Its Mistral
    # case cannot arise: vLLM pairs a unified parser with no other parser.
    if (
        parser_class.always_adjust_request
        or parser_class.reasoning_parser_cls is not None
        or request.tool_choice != "none"
    ):
        parser.set_prompt_token_ids(prompt_token_ids)
        request = _adjust_request(
            parser,
            request,
            structural_tag_mode=structural_tag_mode,
            structural_tag_scope=structural_tag_scope,
            structural_tag_schema=structural_tag_schema,
        )
    guided_decoding = _guided_decoding_from_structured_outputs(
        request.extract_structured_outputs()
    )
    if (
        guided_decoding is not None
        and "structural_tag" in guided_decoding
        and supports_structural_tag_format(structural_tag_backend) is False
        and not structural_tag_backend_compatible(
            guided_decoding["structural_tag"], structural_tag_backend
        )
    ):
        raise InvalidArgument(structural_tag_backend_error(structural_tag_backend))
    if legacy_outputs is not None and request.structured_outputs == legacy_outputs:
        # The parser kept the legacy constraint, which reaches the worker as
        # guided decoding only, as for split parsers.
        request.structured_outputs, request.response_format = client_outputs
    return request, guided_decoding


def _adjust_request(
    parser: Parser,
    request: ChatCompletionRequest,
    *,
    structural_tag_mode: str,
    structural_tag_scope: str,
    structural_tag_schema: str,
) -> ChatCompletionRequest:
    if structural_tag_mode != "on" or not _should_build_tool_call_guidance(
        request,
        structural_tag_mode=structural_tag_mode,
        structural_tag_scope=structural_tag_scope,
    ):
        return parser.adjust_request(request)
    # Mark the tools strict as the deployment's scope and schema settings say,
    # so the parser constrains their arguments. As for split parsers this is a
    # best effort: a parser that cannot constrain them adjusts the request as
    # the client sent it.
    try:
        adjusted = parser.adjust_request(
            _request_for_vllm_structural_tag(
                request, structural_tag_schema=structural_tag_schema
            )
        )
    except VLLMValidationError:
        return parser.adjust_request(request)
    # The strict tools are for the grammar only; the response is parsed with
    # the client's tools, as for split parsers.
    adjusted.tools = request.tools
    return adjusted


class UnifiedParserPostProcessor:
    """Parse one choice's DELTA outputs with its own unified parser."""

    def __init__(
        self,
        parser: Parser,
        tokenizer: TokenizerLike,
        request: ChatCompletionRequest,
        prompt_token_ids: list[int],
    ) -> None:
        self.tokenizer = tokenizer
        self._parser = parser
        self._prompt_token_ids = prompt_token_ids
        self._stream = ChatStreamProcessor(
            request,
            parser,
            enable_auto_tools=True,
            parser_cls=type(parser),
        )
        self._token_ids: list[int] = []

    @property
    def suppress_reasoning_output(self) -> bool:
        """Whether this choice hides its reasoning, and with it its logprobs."""
        return self._stream.hide_metadata

    @property
    def reasoning_token_total(self) -> int:
        return self._parser.count_reasoning_tokens(self._token_ids)

    def process_output(self, output: Any) -> dict[str, Any] | None:
        token_ids = list(output.token_ids or [])
        self._token_ids.extend(token_ids)
        message, finish_reason = self._stream.step(
            output.text or "",
            token_ids,
            output.finish_reason,
            self._prompt_token_ids,
        )
        delta: dict[str, Any] = {}
        if message is not None:
            if message.reasoning and not self.suppress_reasoning_output:
                delta["reasoning_content"] = message.reasoning
            if message.content:
                delta["content"] = message.content
            if message.tool_calls:
                delta["tool_calls"] = [
                    call.model_dump(exclude_none=True) for call in message.tool_calls
                ]
        if not delta and finish_reason is None:
            return None
        return {
            "index": output.index,
            "delta": delta,
            "finish_reason": finish_reason,
            "logprobs": None if self.suppress_reasoning_output else output.logprobs,
        }
