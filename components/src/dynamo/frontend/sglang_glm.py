# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parse GLM output with the installed SGLang detectors."""

import json
from collections.abc import Callable
from typing import Any

from sglang.srt.function_call.core_types import ToolCallItem


class GlmOutputParser:
    def __init__(
        self,
        *,
        reasoning_parser,
        tool_parser,
        tools,
        stream: bool,
    ):
        self.reasoning_parser = reasoning_parser
        self.tool_parser = tool_parser
        self.tools = {tool.function.name: tool for tool in tools or []}
        self.stream = stream
        self._parse_segments = getattr(tool_parser, "parse_stream_segments", None)
        self._text: list[str] = []
        self._text_length = 0
        self._positions: list[tuple[int, str]] = []
        self._tool_text: list[str] = []
        self._names: dict[int, str] = {}
        self._arguments: dict[int, list[str]] = {}
        self._indices: dict[int, int] = {}
        self.has_calls = False

    def _calls(self, calls) -> list[dict[str, Any]]:
        result = []
        for call in calls:
            index = call.tool_index
            if call.name:
                self._names[index] = call.name
            name = self._names.get(index)
            if not name or name not in self.tools:
                continue
            if index not in self._indices:
                self._indices[index] = len(self._indices)
            if self.stream and self._parse_segments is None:
                self._arguments.setdefault(index, []).append(call.parameters or "")
            function: dict[str, Any] = {"arguments": call.parameters or ""}
            if call.name:
                function["name"] = call.name
            result.append({"index": self._indices[index], "function": function})
        self.has_calls |= bool(result)
        return result

    def _has_malformed_arguments(self, indices: set[int] | None = None) -> bool:
        arguments = (
            self._arguments.values()
            if indices is None
            else (
                self._arguments[index] for index in indices if index in self._arguments
            )
        )
        for parts in arguments:
            try:
                json.loads("".join(parts))
            except (ValueError, RecursionError):
                return True
        return False

    def parse(
        self,
        text: str,
        finish_reason: str | None,
        *,
        positions: list[tuple[int | None, str]] | None = None,
        gate: (
            Callable[[str, list[tuple[int, str]], str | None], list[tuple[str, str]]]
            | None
        ) = None,
    ) -> list[dict[str, Any]]:
        located = [
            (offset, marker) for offset, marker in positions or () if offset is not None
        ]
        if not self.stream:
            self._text.append(text)
            self._positions.extend(
                (self._text_length + offset, marker) for offset, marker in located
            )
            self._text_length += len(text)
            if not finish_reason:
                return []
            text = "".join(self._text)
            located = self._positions

        raw_text = text
        reasoning = ""
        if self.reasoning_parser:
            if self.stream:
                reasoning, text = self.reasoning_parser.parse_stream_chunk(text)
            else:
                reasoning, text = self.reasoning_parser.parse_non_stream(text)
        text = text or ""

        normal_positions = []
        if located and text:
            # GLM reasoning leaves the answer as a slice of the input.
            offset = raw_text.rfind(text)
            if offset < 0 and self.stream and self.reasoning_parser:
                # The native streaming detector can remove its first opening
                # reasoning tag even when that tag occurs inside the answer.
                detector = getattr(self.reasoning_parser, "detector", None)
                opening = getattr(detector, "think_start_token", "")
                if opening and (index := raw_text.find(opening)) >= 0:
                    stripped = raw_text[:index] + raw_text[index + len(opening) :]
                    offset = stripped.rfind(text)
                    if offset >= 0:
                        located = [
                            (pos - len(opening) if pos > index else pos, marker)
                            for pos, marker in located
                        ]
            if offset >= 0:
                normal_positions = [
                    (index - offset, marker)
                    for index, marker in located
                    if offset <= index and index + len(marker) <= offset + len(text)
                ]
            elif text.endswith(raw_text):
                # Streaming reasoning can prepend a buffered text prefix.
                normal_positions = [
                    (len(text) - len(raw_text) + index, marker)
                    for index, marker in located
                ]

        if (
            self.stream
            and finish_reason
            and self.reasoning_parser
            and (flush := getattr(self.reasoning_parser, "parse_stream_end", None))
        ):
            last_reasoning, last_text = flush()
            reasoning = (reasoning or "") + (last_reasoning or "")
            text += last_text or ""

        pieces = gate(text, normal_positions, finish_reason) if gate else [(text, "")]
        if not self.stream:
            content = []
            calls = []
            for parser_text, literal_text in pieces:
                if (
                    parser_text
                    and self.tool_parser
                    and self.tool_parser.has_tool_call(parser_text)
                ):
                    parser_text, parsed = self.tool_parser.parse_non_stream(parser_text)
                    calls.extend(parsed)
                content.append(literal_text + (parser_text or ""))
            for index, call in enumerate(calls):
                call.tool_index = index
            delta: dict[str, Any] = {}
            if reasoning:
                delta["reasoning_content"] = reasoning
            if normal_text := "".join(content):
                delta["content"] = normal_text
            if projected := self._calls(calls):
                delta["tool_calls"] = projected
            return [delta] if delta else []

        delta = {}
        if reasoning:
            delta["reasoning_content"] = reasoning
        deltas = []
        parse_segments = self._parse_segments
        for parser_text, literal_text in pieces:
            segments: list[tuple[str, list[ToolCallItem]]] = [(parser_text, [])]
            if self.tool_parser and (parser_text or (finish_reason and not gate)):
                if parse_segments is None:
                    self._tool_text.append(parser_text)
                    segments = [self.tool_parser.parse_stream_chunk(parser_text)]
                else:
                    segments = parse_segments(parser_text)
            for segment_text, calls in segments or [("", [])]:
                if chunk_content := literal_text + (segment_text or ""):
                    delta["content"] = chunk_content
                literal_text = ""
                if projected := self._calls(calls):
                    delta["tool_calls"] = projected
                if delta:
                    deltas.append(delta)
                    delta = {}
        if delta:
            deltas.append(delta)
        if finish_reason and self.tool_parser:
            if parse_segments is None:
                malformed = self._has_malformed_arguments()
                # Older detectors can leave complete calls buffered at finish.
                for _ in range("".join(self._tool_text).count("</tool_call>") + 1):
                    if malformed:
                        break
                    last_text, last_calls = self.tool_parser.parse_stream_chunk("")
                    if not last_text and not last_calls:
                        break
                    delta = {}
                    if last_text:
                        delta["content"] = last_text
                    if projected := self._calls(last_calls):
                        delta["tool_calls"] = projected
                    if delta:
                        deltas.append(delta)
                    malformed = self._has_malformed_arguments(
                        {call.tool_index for call in last_calls}
                    )
            if flush := getattr(self.tool_parser, "parse_stream_end", None):
                last_text, last_calls = flush()
                delta = {}
                if last_text:
                    delta["content"] = last_text
                if projected := self._calls(last_calls):
                    delta["tool_calls"] = projected
                if delta:
                    deltas.append(delta)
        return deltas
