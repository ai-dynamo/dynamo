# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for generic router-to-worker scheduler control on vLLM."""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import pytest

from dynamo.common.scheduler_control import SchedulerControlMessage
from dynamo.vllm.schedulers.scheduler_control import SchedulerControlReceiver

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.core,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


def _waiting_req(request_id: str, priority: int = 0, tokens: int = 100):
    return SimpleNamespace(request_id=request_id, priority=priority, tokens=tokens)


def test_scheduler_control_enforces_monotonic_seq_and_reorders_waiting():
    receiver = SchedulerControlReceiver(worker_id="w1", dp_rank=0)

    # Apply live priority updates; older seq must be ignored.
    assert receiver.apply_message(
        SchedulerControlMessage(
            worker_id="w1",
            dp_rank=0,
            seq=2,
            scope_kind="request",
            scope_id="r2",
            action="set_priority",
            priority=500,
        )
    )
    assert not receiver.apply_message(
        SchedulerControlMessage(
            worker_id="w1",
            dp_rank=0,
            seq=1,
            scope_kind="request",
            scope_id="r2",
            action="set_priority",
            priority=10,
        )
    )

    waiting = deque(
        [
            _waiting_req("r1", priority=100, tokens=100),
            _waiting_req("r2", priority=50, tokens=400),
            _waiting_req("r3", priority=200, tokens=100),
        ]
    )
    receiver.reorder_waiting_in_place(waiting)
    assert [r.request_id for r in waiting] == ["r2", "r3", "r1"]

    # With KV-fit backfill (budget=200 tokens), oversized r2 is skipped so r3 and r1 backfill.
    backfilled = receiver.rank_waiting(waiting, can_fit=lambda req: req.tokens <= 200)
    assert [r.request_id for r in backfilled] == ["r3", "r1", "r2"]
