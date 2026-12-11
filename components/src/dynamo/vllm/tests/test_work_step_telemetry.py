# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for opt-in per-request work-step telemetry."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from dynamo.vllm.schedulers.work_step_telemetry import (
    WorkStepTelemetryCollector,
    WorkStepTelemetryMixin,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.core,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


def _req(request_id: str, num_prompt_tokens: int, num_computed_tokens: int):
    return SimpleNamespace(
        request_id=request_id,
        num_prompt_tokens=num_prompt_tokens,
        num_computed_tokens=num_computed_tokens,
    )


def test_work_step_telemetry_captures_prefill_decode_and_preempted():
    emitted = []
    collector = WorkStepTelemetryCollector(
        worker_id="worker-1",
        dp_rank=0,
        sink=emitted.append,
    )

    scheduler = SimpleNamespace(
        requests={
            # Chunked prefill: prompt=1024, already computed=256 (cache hit), scheduled=512 -> post=768
            "req-prefill": _req("req-prefill", 1024, 768),
            # Decode: prompt=512, pre-step computed=600, scheduled=1 -> post=601
            "req-decode": _req("req-decode", 512, 601),
            # Preempted back to waiting queue before completion
            "req-preempted": _req("req-preempted", 512, 513),
        },
        waiting=[],
    )
    sched_out = SimpleNamespace(
        num_scheduled_tokens={
            "req-prefill": 512,
            "req-decode": 1,
            "req-preempted": 1,
        },
        scheduled_cached_reqs=None,
    )

    collector.capture_scheduled(scheduler, sched_out)

    # Simulate req-preempted being pushed back to waiting during update_from_output.
    scheduler.waiting = [SimpleNamespace(request_id="req-preempted")]
    runner_out = SimpleNamespace(rejected_req_ids=())

    batch = collector.emit_completed(
        scheduler, sched_out, runner_out, wall_time_s=0.012
    )
    assert batch is not None
    assert len(emitted) == 1
    assert batch.worker_id == "worker-1"
    assert batch.dp_rank == 0
    assert batch.counter_id == 1
    assert batch.wall_time_ns == 12_000_000

    by_id = {step.request_id: step for step in batch.steps}
    assert by_id["req-prefill"].phase == "prefill"
    assert by_id["req-prefill"].scheduled_tokens == 512
    assert by_id["req-prefill"].computed_tokens == 256
    assert by_id["req-prefill"].accepted is True

    assert by_id["req-decode"].phase == "decode"
    assert by_id["req-decode"].scheduled_tokens == 1
    assert by_id["req-decode"].computed_tokens == 600
    assert by_id["req-decode"].accepted is True

    assert by_id["req-preempted"].accepted is False


def test_work_step_telemetry_mixin_activates_when_subclassed():
    emitted = []

    class _FakeBaseScheduler:
        def __init__(self) -> None:
            self._fpm_worker_id = "worker-mixin"
            self._publisher = SimpleNamespace(_dp_rank=1)
            self._bench_active = False
            self.requests = {"r1": _req("r1", 128, 128)}
            self.waiting = []
            self.shutdown_called = False

        def schedule(self, throttle_prefills: bool = False):
            return SimpleNamespace(
                total_num_scheduled_tokens=64,
                num_scheduled_tokens={"r1": 64},
                scheduled_cached_reqs=None,
            )

        def update_from_output(self, scheduler_output, model_runner_output):
            return "ok"

        def shutdown(self) -> None:
            self.shutdown_called = True

    class _SubScheduler(WorkStepTelemetryMixin, _FakeBaseScheduler):
        pass

    sched = _SubScheduler(work_step_sink=emitted.append)
    out = sched.schedule()
    assert sched.update_from_output(out, SimpleNamespace(rejected_req_ids=())) == "ok"
    sched.shutdown()

    assert sched.shutdown_called is True
    assert len(emitted) == 1
    assert emitted[0].worker_id == "worker-mixin"
    assert emitted[0].dp_rank == 1
    assert emitted[0].steps[0].request_id == "r1"
    assert emitted[0].steps[0].phase == "prefill"
    assert emitted[0].steps[0].scheduled_tokens == 64
    assert emitted[0].steps[0].computed_tokens == 64
    assert emitted[0].steps[0].accepted is True
