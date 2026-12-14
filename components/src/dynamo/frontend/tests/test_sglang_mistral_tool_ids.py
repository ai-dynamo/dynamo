# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations


import importlib.abc

import importlib.machinery

import importlib.util

import sys

import types

from typing import Any


import jinja2

import pytest


class _OptionalPkgStubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Provide package/module stubs only when optional runtime deps are absent."""

    def __init__(self, prefixes: tuple[str, ...]):

        self._prefixes = prefixes

    def find_spec(self, fullname: str, path: Any = None, target: Any = None):

        if any(
            fullname == prefix or fullname.startswith(f"{prefix}.")
            for prefix in self._prefixes
        ):
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)

        return None

    def create_module(self, spec: importlib.machinery.ModuleSpec):

        mod = types.ModuleType(spec.name)

        mod.__path__ = []

        if spec.name == "sglang.srt.parser.jinja_template_utils":
            mod.detect_jinja_template_content_format = lambda _tpl: "string"

            mod.process_content_for_template_format = lambda msg, *_a, **_kw: msg

        elif spec.name == "dynamo._core":
            mod._is_kimi_k3_prompt_hint = lambda _hint: False

        else:
            mod.__getattr__ = lambda _attr: type(_attr, (Exception,), {})

        return mod

    def exec_module(self, module: types.ModuleType) -> None:

        pass


_missing_prefixes = tuple(
    pkg
    for pkg in ("sglang", "dynamo._core", "dynamo.llm")
    if importlib.util.find_spec(pkg) is None
)

if _missing_prefixes:
    sys.meta_path.append(_OptionalPkgStubFinder(_missing_prefixes))


from dynamo.frontend.sglang_prompt_renderer import (  # noqa: E402
    JinjaPromptRenderer,
    _truncate_mistral_tool_call_ids,
)

from dynamo.frontend.utils import PreprocessError  # noqa: E402


pytestmark = [pytest.mark.unit, pytest.mark.pre_merge]


MISTRAL_TEMPLATE = """

{%- for message in messages %}

  {%- if message['role'] == 'assistant' and message.get('tool_calls') %}

    {%- for tool_call in message['tool_calls'] %}

      {%- if tool_call['id']|length != 9 %}

        {{- raise_exception('Tool call IDs should be alphanumeric strings with length 9!') }}

      {%- endif %}

      [TOOL_CALLS] {{ tool_call['function']['name'] }} {{ tool_call['id'] }}

    {%- endfor %}

  {%- elif message['role'] == 'tool' %}

    {%- if message['tool_call_id']|length != 9 %}

      {{- raise_exception('Tool call IDs should be alphanumeric strings with length 9!') }}

    {%- endif %}

    [TOOL_RESULTS] {{ message['tool_call_id'] }} {{ message['content'] }}

  {%- endif %}

{%- endfor %}

"""


class _FakeMistralTokenizer:
    def __init__(self, chat_template: str | None = MISTRAL_TEMPLATE):

        self.chat_template = chat_template

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = True,
        chat_template: str | None = None,
        **kwargs: Any,
    ) -> list[int] | str:

        tpl = chat_template if chat_template is not None else self.chat_template

        env = jinja2.Environment()

        env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(
            jinja2.TemplateError(msg)
        )

        rendered = env.from_string(tpl or "").render(messages=messages)

        if not tokenize:
            return rendered

        return [ord(ch) for ch in rendered]


def _sample_multi_turn_messages(call_id: str) -> list[dict[str, Any]]:

    return [
        {"role": "user", "content": "Weather in Paris?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": {"city": "Paris"}},
                }
            ],
        },
        {"role": "tool", "tool_call_id": call_id, "content": "18C"},
    ]


def test_truncate_mistral_tool_call_ids_keeps_last_9_chars_without_mutation():

    long_id = "call_0123456789abcdef"

    messages = _sample_multi_turn_messages(long_id)

    truncated = _truncate_mistral_tool_call_ids(messages)

    assert messages[1]["tool_calls"][0]["id"] == long_id

    assert messages[2]["tool_call_id"] == long_id

    assert truncated[1]["tool_calls"][0]["id"] == "789abcdef"

    assert truncated[2]["tool_call_id"] == "789abcdef"


def test_truncate_mistral_tool_call_ids_preserves_short_ids():

    short_id = "abc123456"

    messages = _sample_multi_turn_messages(short_id)

    truncated = _truncate_mistral_tool_call_ids(messages)

    assert truncated[1]["tool_calls"][0]["id"] == short_id

    assert truncated[2]["tool_call_id"] == short_id


def test_jinja_prompt_renderer_truncates_ids_for_mistral_parser():

    long_id = "call_0123456789abcdef"

    messages = _sample_multi_turn_messages(long_id)

    tokenizer = _FakeMistralTokenizer()

    renderer = JinjaPromptRenderer(tokenizer, tool_call_parser_name="mistral")

    token_ids = renderer.render(
        {"messages": messages},
        messages=messages,
        template_tools=None,
        resolved_responses_template=None,
    )

    rendered = "".join(chr(t) for t in token_ids)

    assert "[TOOL_CALLS] get_weather 789abcdef" in rendered

    assert "[TOOL_RESULTS] 789abcdef 18C" in rendered

    assert messages[1]["tool_calls"][0]["id"] == long_id


def test_jinja_prompt_renderer_does_not_truncate_for_non_mistral_parser():

    long_id = "call_0123456789abcdef"

    messages = _sample_multi_turn_messages(long_id)

    tokenizer = _FakeMistralTokenizer()

    renderer = JinjaPromptRenderer(tokenizer, tool_call_parser_name="hermes")

    with pytest.raises(PreprocessError, match="length 9"):
        renderer.render(
            {"messages": messages},
            messages=messages,
            template_tools=None,
            resolved_responses_template=None,
        )
