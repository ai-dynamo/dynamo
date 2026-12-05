# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generic router-to-worker program control wire schema.

Matches ``lib/fpm/src/program_control.rs`` field-for-field for msgpack
interoperability on the ``program-control`` topic.
"""

from __future__ import annotations

import msgspec

PROGRAM_CONTROL_TOPIC: str = "program-control"
PROGRAM_CONTROL_VERSION: int = 1


class ProgramControlMessage(
    msgspec.Struct,
    frozen=True,  # type: ignore[call-arg]
    gc=False,
):
    """One directed router-to-worker runtime control command."""

    version: int = PROGRAM_CONTROL_VERSION
    worker_id: str = ""
    dp_rank: int = 0
    seq: int = 0
    scope_kind: str = "request"  # "request", "session", or "program"
    scope_id: str = ""
    action: str = "set_priority"
    priority: int | None = None


def encode_program_control(message: ProgramControlMessage) -> bytes:
    """Encode a ProgramControlMessage to msgpack bytes."""
    return msgspec.msgpack.encode(message)


def decode_program_control(payload: bytes) -> ProgramControlMessage:
    """Decode msgpack bytes into a ProgramControlMessage."""
    return msgspec.msgpack.decode(payload, type=ProgramControlMessage)
