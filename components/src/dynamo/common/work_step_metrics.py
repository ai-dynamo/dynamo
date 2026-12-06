# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generic per-request engine work-step telemetry wire schema.

Published on the sibling ``request-work-steps`` event-plane topic so the
existing ``forward-pass-metrics`` N-2 wire schema remains unchanged. Matches
``lib/fpm/src/work_steps.rs`` field-for-field for msgpack interoperability.
"""

from __future__ import annotations

import msgspec

WORK_STEPS_TOPIC: str = "request-work-steps"
WORK_STEPS_VERSION: int = 1


class RequestWorkStep(
    msgspec.Struct,
    frozen=True,  # type: ignore[call-arg]
    gc=False,
):
    """One per-request work record emitted for a completed engine iteration."""

    request_id: str
    phase: str  # "prefill" or "decode"
    scheduled_tokens: int
    computed_tokens: int
    accepted: bool = True


class WorkStepBatch(
    msgspec.Struct,
    frozen=True,  # type: ignore[call-arg]
    gc=False,
):
    """Per-iteration batch of per-request work records."""

    version: int = WORK_STEPS_VERSION
    worker_id: str = ""
    dp_rank: int = 0
    counter_id: int = 0
    iteration_id: int | None = None
    wall_time_ns: int = 0
    steps: tuple[RequestWorkStep, ...] = ()


def encode_work_step_batch(batch: WorkStepBatch) -> bytes:
    """Encode a WorkStepBatch to msgpack bytes."""
    return msgspec.msgpack.encode(batch)


def decode_work_step_batch(payload: bytes) -> WorkStepBatch:
    """Decode msgpack bytes into a WorkStepBatch."""
    return msgspec.msgpack.decode(payload, type=WorkStepBatch)
