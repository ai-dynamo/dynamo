# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterator
from typing import TypedDict, TypeVar

Message = TypeVar("Message")


class _RetryRange(TypedDict):
    start: int
    end: int


class ResponsesTruncation(TypedDict):
    input_limit: int
    message_count: int
    retries: list[_RetryRange]


def shorter_histories(
    plan: ResponsesTruncation, messages: list[Message]
) -> Iterator[list[Message]]:
    """Apply the Rust-authored turn ranges to an equivalent renderer history."""
    if len(messages) != plan["message_count"]:
        return
    for cut in plan["retries"]:
        messages = messages[: cut["start"]] + messages[cut["end"] :]
        yield messages
