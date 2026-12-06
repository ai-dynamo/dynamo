# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for generic router-to-worker scheduler control on vLLM."""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import pytest

from dynamo.common.scheduler_control import SchedulerControlMessage
from dynamo.vllm.schedulers.scheduler_control import (
    SchedulerControlMixin,
    SchedulerControlReceiver,
)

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


def test_scheduler_control_mixin_reorders_waiting_when_subclassed():
    observed_order = []

    class _FakeBaseScheduler:
        def __init__(self) -> None:
            self._fpm_worker_id = "w-sub"
            self._publisher = SimpleNamespace(_dp_rank=0)
            self._bench_active = False
            self.waiting = deque(
                [
                    _waiting_req("r1", priority=10),
                    _waiting_req("r2", priority=5),
                ]
            )
            self.shutdown_called = False

        def schedule(self, throttle_prefills: bool = False):
            observed_order.append([r.request_id for r in self.waiting])
            return SimpleNamespace(total_num_scheduled_tokens=0)

        def finish_requests(self, request_ids, finished_status):
            return [SimpleNamespace(request_id=rid) for rid in request_ids]

        def shutdown(self) -> None:
            self.shutdown_called = True

    class _SubScheduler(SchedulerControlMixin, _FakeBaseScheduler):
        pass

    sched = _SubScheduler()
    assert sched._scheduler_control is not None
    sched._scheduler_control.apply_message(
        SchedulerControlMessage(
            worker_id="w-sub",
            dp_rank=0,
            seq=1,
            scope_kind="request",
            scope_id="r2",
            action="set_priority",
            priority=999,
        )
    )
    sched.schedule()
    assert observed_order == [["r2", "r1"]]

    sched.finish_requests(["r2"], finished_status=None)
    assert sched._scheduler_control.priority_for("r2", default=0) == 0

    sched.shutdown()
    assert sched.shutdown_called is True
