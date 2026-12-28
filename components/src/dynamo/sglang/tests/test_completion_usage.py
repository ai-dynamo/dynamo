# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from dynamo.sglang.request_handlers.completion_usage import (
    TerminalReasoningUsage,
    sglang_completion_usage,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.sglang,
    pytest.mark.gpu_0,
    pytest.mark.profiled_vram_gib(0),
    pytest.mark.pre_merge,
]


@pytest.mark.parametrize(
    "first_reasoning,last_reasoning",
    [
        ({"reasoning_tokens": 0}, {"reasoning_tokens": 0}),
        ({}, {}),
        ({"reasoning_tokens": 2}, {}),
    ],
    ids=["zero", "omitted", "partial"],
)
def test_terminal_completion_usage_without_complete_positive_reasoning(
    first_reasoning, last_reasoning
):
    usage = TerminalReasoningUsage(num_choices=2)
    assert usage.record(1, {"completion_tokens": 3, **first_reasoning}) is None

    last = {
        "prompt_tokens": 10,
        "cached_tokens": 2,
        "completion_tokens": 4,
        **last_reasoning,
    }
    totals = usage.record(0, last)
    assert totals == (7, 0)
    assert sglang_completion_usage(last, totals) == {
        "prompt_tokens": 10,
        "completion_tokens": 7,
        "total_tokens": 17,
        "prompt_tokens_details": {"cached_tokens": 2},
    }
