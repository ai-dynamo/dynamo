# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generic router-to-worker scheduler control wire schema.

Matches ``lib/fpm/src/scheduler_control.rs`` field-for-field for msgpack
interoperability on the ``scheduler-control`` topic.
"""

from __future__ import annotations

import msgspec

SCHEDULER_CONTROL_TOPIC: str = "scheduler-control"
SCHEDULER_CONTROL_VERSION: int = 1


class SchedulerControlMessage(
    msgspec.Struct,
    frozen=True,  # type: ignore[call-arg]
    gc=False,
):
    """One directed router-to-worker runtime scheduler control command."""

    version: int = SCHEDULER_CONTROL_VERSION
    worker_id: str = ""
    dp_rank: int = 0
    seq: int = 0
    scope_kind: str = "request"  # "request", "session", or "program"
    scope_id: str = ""
    action: str = "set_priority"
    priority: int | None = None


def encode_scheduler_control(message: SchedulerControlMessage) -> bytes:
    """Encode a SchedulerControlMessage to msgpack bytes."""
    return msgspec.msgpack.encode(message)


def decode_scheduler_control(payload: bytes) -> SchedulerControlMessage:
    """Decode msgpack bytes into a SchedulerControlMessage."""
    return msgspec.msgpack.decode(payload, type=SchedulerControlMessage)
