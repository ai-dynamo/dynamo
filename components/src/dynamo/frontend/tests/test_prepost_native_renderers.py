# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native renderers (Mistral, Ergo) receive OpenAI messages from prepost."""

from types import SimpleNamespace

import pytest

try:
    import vllm  # noqa: F401
except ImportError:
    pytest.skip("requires vLLM", allow_module_level=True)

from dynamo.frontend.prepost import _prepare_request

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.core,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


@pytest.mark.parametrize(
    "segments, text",
    [(["plan", "", ""], "plan"), (["plan", "", "check"], "plan\ncheck")],
    ids=["reasoning-before-calls", "reasoning-after-a-call"],
)
def test_native_renderer_gets_reasoning_segments_as_text(segments, text):
    calls = [
        {
            "id": f"c{i}",
            "type": "function",
            "function": {"name": "read", "arguments": "{}"},
        }
        for i in range(2)
    ]
    request = {
        "model": "native",
        "messages": [
            {"role": "user", "content": "Read twice"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": calls,
                "reasoning_content": segments,
            },
            {"role": "tool", "tool_call_id": "c0", "content": "a"},
            {"role": "tool", "tool_call_id": "c1", "content": "b"},
        ],
    }
    # Ergo's tokenizer, like Mistral's, has no chat_template.
    _, _, _, rendered, _ = _prepare_request(
        request, tokenizer=SimpleNamespace(), tool_parser_class=None
    )
    assert rendered[1]["reasoning_content"] == text
