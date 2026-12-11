# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Mapping
from typing import Any


class TerminalReasoningUsage:
    """Collect engine counts before replacing the frontend's request-wide estimate."""

    def __init__(self, num_choices: int) -> None:
        self.num_choices = num_choices
        self.by_index: dict[int, tuple[int, int | None]] = {}

    def record(
        self, index: int, meta_info: Mapping[str, Any]
    ) -> tuple[int, int] | None:
        completion_tokens = meta_info.get("completion_tokens")
        if type(completion_tokens) is not int or completion_tokens < 0:
            return None

        reasoning_tokens = meta_info.get("reasoning_tokens")
        bounded_reasoning = (
            min(reasoning_tokens, completion_tokens)
            if type(reasoning_tokens) is int and reasoning_tokens >= 0
            else None
        )
        self.by_index[index] = (completion_tokens, bounded_reasoning)
        if len(self.by_index) != self.num_choices:
            return None

        completion_total = sum(completion for completion, _ in self.by_index.values())
        # Partial reasoning counts would replace the frontend's request-wide estimate.
        if any(reasoning is None for _, reasoning in self.by_index.values()):
            return completion_total, 0
        return completion_total, sum(
            reasoning or 0 for _, reasoning in self.by_index.values()
        )


def sglang_completion_usage(
    meta_info: Mapping[str, Any], totals: tuple[int, int] | None = None
) -> dict[str, Any] | None:
    """Build Dynamo's completion_usage from SGLang metadata."""
    prompt_tokens = meta_info.get("prompt_tokens")
    completion_tokens = meta_info.get("completion_tokens")
    if prompt_tokens is None or completion_tokens is None:
        return None

    completion_tokens, reasoning_tokens = totals or (completion_tokens, 0)
    usage: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    cached_tokens = meta_info.get("cached_tokens")
    if cached_tokens is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
    if reasoning_tokens:
        usage["completion_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
    return usage
