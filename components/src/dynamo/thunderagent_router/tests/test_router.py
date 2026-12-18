# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ThunderAgentScheduler that don't need a Dynamo runtime."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Optional

import pytest

from dynamo.thunderagent_router.program_state import (
    ProgramLifecycle,
    ProgramStatus,
    ReplicaKey,
)
from dynamo.thunderagent_router.router import ThunderAgentConfig, ThunderAgentScheduler

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]


@dataclass
class FakeCapacity:
    """Stand-in for WorkerCapacityProvider with configurable replica state."""

    workers: dict[ReplicaKey, int] = field(default_factory=dict)
    live_workers: Optional[set[int]] = None

    def snapshot(self) -> dict[ReplicaKey, int]:
        return dict(self.workers)

    def live_worker_ids(self) -> set[int]:
        if self.live_workers is not None:
            return set(self.live_workers)
        return {worker_id for worker_id, _ in self.workers}


def make_router(
    capacity_workers: Optional[dict[ReplicaKey, int]] = None,
    config: Optional[ThunderAgentConfig] = None,
) -> tuple[ThunderAgentScheduler, FakeCapacity]:
    capacity = FakeCapacity(workers=capacity_workers or {})
    cfg = config or ThunderAgentConfig(
        scheduler_interval_seconds=0.05,
        resume_timeout_seconds=2.0,
        pause_threshold=0.95,
        soft_demote_threshold=0.80,
    )
    return ThunderAgentScheduler(capacity, cfg), capacity  # type: ignore[arg-type]


def place(router: ThunderAgentScheduler, program_id: str, replica: ReplicaKey) -> None:
    """Put a program on a replica directly: ``assign_worker`` is the guarded back-fill and
    refuses an already-placed program, so it would silently do nothing here."""
    router._table.programs[program_id].assigned_replica = replica


def usage(router: ThunderAgentScheduler):
    """The per-replica usage map the scheduler phases consume."""
    return router._replica_usage_locked(router._capacity.snapshot())


@pytest.mark.asyncio
async def test_first_turn_no_admission_block():
    router, _ = make_router()
    decision = await router.before_request("p1")
    assert decision.was_paused is False
    assert decision.priority_jump == 0.0


@pytest.mark.asyncio
async def test_after_request_records_real_tokens():
    router, _ = make_router()
    await router.before_request("p1")
    await router.after_request("p1", prompt_tokens=120, completion_tokens=30)
    program = router._table.programs["p1"]
    assert program.token_total == 150
    assert program.status == ProgramStatus.ACTING


@pytest.mark.asyncio
async def test_status_snapshot_reports_programs_and_worker_utilization():
    workers = {
        (1, 0): 1000,
        (2, 0): 500,
    }
    router, _ = make_router(capacity_workers=workers)

    await router.before_request("p1", estimated_prompt_tokens=100)
    await router.after_request("p1", prompt_tokens=100, completion_tokens=25)
    await router.before_request("p2", estimated_prompt_tokens=50)

    snapshot = await router.status_snapshot()

    assert snapshot["programs_total"] == 2
    assert snapshot["paused_total"] == 0
    assert snapshot["lifecycle_counts"]["active"] == 2
    assert snapshot["status_counts"]["acting"] == 1
    assert snapshot["status_counts"]["reasoning"] == 1
    assert snapshot["workers"]["1:0"]["worker_id"] == 1
    assert snapshot["workers"]["1:0"]["dp_rank"] == 0
    assert snapshot["workers"]["1:0"]["capacity"] == 1000
    assert snapshot["workers"]["1:0"]["used"] == 225
    assert snapshot["workers"]["1:0"]["active_programs"] == 1
    assert {
        (program["program_id"], program["assigned_worker_id"])
        for program in snapshot["programs"]
    } == {("p1", 1), ("p2", 2)}


@pytest.mark.asyncio
async def test_metrics_snapshot_reports_lifecycle_counters_and_gauges():
    router, _ = make_router(capacity_workers={(1, 0): 1000})

    await router.before_request("p1", estimated_prompt_tokens=100)
    await router.after_request("p1", prompt_tokens=100, completion_tokens=20)
    assert await router.end_program("p1") is True

    async def fail_status_snapshot() -> dict:
        raise AssertionError("metrics_snapshot must not build detailed status rows")

    router.status_snapshot = fail_status_snapshot  # type: ignore[method-assign]

    metrics = await router.metrics_snapshot()

    assert metrics["counters"]["programs_created_total"] == 1
    assert metrics["counters"]["programs_ended_total"] == 1
    assert metrics["counters"]["requests_admitted_total"] == 1
    assert metrics["counters"]["worker_assignments_total"] == 1
    assert metrics["gauges"]["programs_total"] == 0
    assert metrics["gauges"]["paused_total"] == 0
    assert metrics["gauges"]["workers_total"] == 1


@pytest.mark.asyncio
async def test_before_request_records_exact_prompt_estimate_before_admission():
    router, _ = make_router()
    await router.before_request("p1", estimated_prompt_tokens=1234)
    program = router._table.programs["p1"]
    assert program.token_total == 1234
    assert program.status == ProgramStatus.REASONING


@pytest.mark.asyncio
async def test_back_fill_records_the_replica_the_engine_chose():
    """Cold start: no MDC, so admission places nothing and the response decides."""
    router, _ = make_router()
    decision = await router.before_request("p1", estimated_prompt_tokens=100)
    assert decision.assigned_replica_hint is None

    recorded = await router.assign_worker(
        "p1", (7, 2), admission_epoch=decision.admission_epoch
    )

    assert recorded is True
    next_turn = await router.before_request("p1", estimated_prompt_tokens=100)
    assert next_turn.assigned_replica_hint == (7, 2)


@pytest.mark.asyncio
async def test_back_fill_rejects_a_response_without_a_rank():
    """A worker without a rank is not a replica: storing one leaves the program uncounted
    and, with the worker id set, never re-placed. Unplaced keeps admission able to fix it.
    """
    router, capacity = make_router()
    decision = await router.before_request("p1", estimated_prompt_tokens=100)

    recorded = await router.assign_worker(
        "p1", None, admission_epoch=decision.admission_epoch
    )

    assert recorded is False
    assert router._table.programs["p1"].assigned_replica is None

    capacity.workers = {(1, 0): 1000}
    repaired = await router.before_request("p1", estimated_prompt_tokens=100)
    assert repaired.assigned_replica_hint == (1, 0)


@pytest.mark.asyncio
async def test_back_fill_from_a_superseded_turn_is_ignored():
    """Turn N goes out unplaced, the MDC lands, turn N+1 reserves -- then turn N's first
    chunk arrives. Without the epoch check it overwrites the reservation."""
    router, capacity = make_router()
    stale = await router.before_request("p1", estimated_prompt_tokens=100)

    capacity.workers = {(1, 0): 1000}
    await router.before_request("p1", estimated_prompt_tokens=100)
    reserved = router._table.programs["p1"].assigned_replica

    recorded = await router.assign_worker(
        "p1", (9, 9), admission_epoch=stale.admission_epoch
    )

    assert recorded is False
    assert router._table.programs["p1"].assigned_replica == reserved


@pytest.mark.asyncio
async def test_back_fill_does_not_override_an_admission_placement():
    """Admission is authoritative; the response only fills a gap it left."""
    router, _ = make_router(capacity_workers={(1, 0): 1000})
    decision = await router.before_request("p1", estimated_prompt_tokens=100)
    assert decision.assigned_replica_hint == (1, 0)

    recorded = await router.assign_worker(
        "p1", (2, 3), admission_epoch=decision.admission_epoch
    )

    assert recorded is False
    assert router._table.programs["p1"].assigned_replica == (1, 0)


@pytest.mark.asyncio
async def test_stale_worker_assignment_moves_to_replacement():
    router, capacity = make_router(capacity_workers={(1, 0): 1000})
    decision = await router.before_request("p1", estimated_prompt_tokens=100)
    assert decision.assigned_replica_hint == (1, 0)

    capacity.workers = {}
    decision = await router.before_request("p1", estimated_prompt_tokens=100)
    assert decision.assigned_replica_hint == (1, 0)

    capacity.workers = {(2, 0): 1000}
    capacity.live_workers = {1, 2}
    decision = await router.before_request("p1", estimated_prompt_tokens=100)
    assert decision.assigned_replica_hint == (1, 0)

    capacity.live_workers = {2}
    decision = await router.before_request("p1", estimated_prompt_tokens=100)
    assert decision.assigned_replica_hint == (2, 0)
    assert router._stat_worker_assignments == 2


@pytest.mark.asyncio
async def test_stale_replacement_bypasses_new_program_fairness_gate():
    router, capacity = make_router(capacity_workers={(1, 0): 300})
    decision = await router.before_request("active", estimated_prompt_tokens=100)
    assert decision.assigned_replica_hint == (1, 0)

    waiter = asyncio.create_task(
        router.before_request("waiting", estimated_prompt_tokens=100)
    )
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(asyncio.shield(waiter), timeout=0.05)
    assert router._table.programs["waiting"].lifecycle == ProgramLifecycle.PAUSED

    capacity.workers = {(2, 0): 1000}
    capacity.live_workers = {2}
    decision = await router.before_request("active", estimated_prompt_tokens=100)
    assert decision.assigned_replica_hint == (2, 0)

    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter


@pytest.mark.asyncio
async def test_pause_acting_then_before_request_blocks_until_resume():
    cfg = ThunderAgentConfig(
        scheduler_interval_seconds=0.05,
        resume_timeout_seconds=2.0,
    )
    router, _ = make_router(config=cfg)

    await router.before_request("p1")
    place(router, "p1", (0, 0))
    await router.after_request("p1", prompt_tokens=100, completion_tokens=10)
    await router._pause_acting("p1")
    assert router._table.programs["p1"].lifecycle == ProgramLifecycle.PAUSED

    waiter = asyncio.create_task(router.before_request("p1"))
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(asyncio.shield(waiter), timeout=0.05)

    async with router._lock:
        router._resume_program(router._table.programs["p1"], (1, 0))

    decision = await asyncio.wait_for(waiter, timeout=1.0)
    assert decision.was_paused is True
    assert decision.priority_jump == cfg.resume_priority_boost
    assert decision.assigned_replica_hint == (1, 0)
    metrics = await router.metrics_snapshot()
    # One: the resume. The setup placed the program directly, not via assign_worker.
    assert metrics["counters"]["worker_assignments_total"] == 1


@pytest.mark.asyncio
async def test_forced_resume_after_timeout():
    cfg = ThunderAgentConfig(
        scheduler_interval_seconds=10.0,
        resume_timeout_seconds=0.05,
    )
    router, _ = make_router(config=cfg)
    await router.before_request("p1")
    place(router, "p1", (0, 0))
    await router.after_request("p1", prompt_tokens=100, completion_tokens=10)
    await router._pause_acting("p1")
    decision = await router.before_request("p1")
    assert decision.was_paused is True
    assert router._stat_forced_resumes >= 1
    assert router._table.programs["p1"].lifecycle == ProgramLifecycle.ACTIVE


@pytest.mark.asyncio
async def test_new_program_queues_before_first_request_when_capacity_full():
    cfg = ThunderAgentConfig(
        scheduler_interval_seconds=10.0,
        resume_timeout_seconds=2.0,
        pause_threshold=1.0,
        resume_hysteresis=0.0,
    )
    workers = {
        (1, 0): 1000,
    }
    router, _ = make_router(capacity_workers=workers, config=cfg)
    await router.before_request("existing", estimated_prompt_tokens=950)
    place(router, "existing", (1, 0))

    waiter = asyncio.create_task(
        router.before_request("new", estimated_prompt_tokens=100)
    )
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(asyncio.shield(waiter), timeout=0.05)
    assert router._table.programs["new"].lifecycle == ProgramLifecycle.PAUSED

    async with router._lock:
        router._resume_program(router._table.programs["new"], (1, 0))
    decision = await asyncio.wait_for(waiter, timeout=1.0)
    assert decision.was_paused is True


@pytest.mark.asyncio
async def test_cold_start_admits_without_sticky_pin():
    """No MDC visible yet: don't park, let the request through; the
    chunk-loop callback will populate ``assigned_worker_id`` once the
    engine picks a worker."""
    router, _ = make_router(capacity_workers={})
    decision = await router.before_request("cold_start")
    assert decision.was_paused is False
    assert decision.assigned_replica_hint is None
    program = router._table.programs["cold_start"]
    assert program.lifecycle == ProgramLifecycle.ACTIVE


@pytest.mark.asyncio
async def test_soft_demote_marks_borderline_workers():
    cfg = ThunderAgentConfig(
        scheduler_interval_seconds=10.0,
        soft_demote_threshold=0.80,
        pause_threshold=0.95,
    )
    workers = {
        (1, 0): 1000,
    }
    router, _ = make_router(capacity_workers=workers, config=cfg)
    await router.before_request("p1")
    place(router, "p1", (1, 0))
    await router.after_request("p1", prompt_tokens=750, completion_tokens=0)
    await router.before_request("p1")
    place(router, "p1", (1, 0))

    router._apply_soft_demotes(usage(router))
    program = router._table.programs["p1"]
    assert program.soft_demoted_until > time.monotonic()

    await router.after_request("p1", prompt_tokens=860, completion_tokens=2)
    decision = await router.before_request("p1")
    assert decision.priority_jump == cfg.soft_demote_priority_jump
    assert decision.was_soft_demoted is True


@pytest.mark.asyncio
async def test_pause_until_safe_pauses_smallest_acting_first():
    cfg = ThunderAgentConfig(
        pause_threshold=0.80,
        pause_target=0.80,
        acting_token_weight=1.0,
        scheduler_interval_seconds=10.0,
    )
    workers = {
        (1, 0): 1000,
    }
    router, _ = make_router(capacity_workers=workers, config=cfg)

    # Used = 600 + 100 + 2*100 = 900; pausing small leaves 700 <= target.
    for pid, prompt_tokens in [("big", 600), ("small", 100)]:
        await router.before_request(pid)
        place(router, pid, (1, 0))
        await router.after_request(
            pid, prompt_tokens=prompt_tokens, completion_tokens=0
        )

    router._pause_until_safe_locked(usage(router))

    assert router._table.programs["small"].lifecycle == ProgramLifecycle.PAUSED
    assert router._table.programs["big"].lifecycle == ProgramLifecycle.ACTIVE


@pytest.mark.asyncio
async def test_pause_until_safe_is_scoped_to_overloaded_worker():
    cfg = ThunderAgentConfig(
        pause_threshold=0.95,
        pause_target=0.80,
        acting_token_weight=1.0,
        scheduler_interval_seconds=10.0,
    )
    workers = {
        (1, 0): 1000,
        (2, 0): 1000,
    }
    router, _ = make_router(capacity_workers=workers, config=cfg)

    for pid, worker_id, prompt_tokens in [
        ("hot_big", 1, 700),
        ("hot_small", 1, 200),
        ("cold", 2, 700),
    ]:
        await router.before_request(pid)
        place(router, pid, (worker_id, 0))
        await router.after_request(
            pid, prompt_tokens=prompt_tokens, completion_tokens=0
        )

    router._pause_until_safe_locked(usage(router))

    assert router._table.programs["hot_small"].lifecycle == ProgramLifecycle.PAUSED
    assert router._table.programs["hot_big"].lifecycle == ProgramLifecycle.ACTIVE
    assert router._table.programs["cold"].lifecycle == ProgramLifecycle.ACTIVE


@pytest.mark.asyncio
async def test_pause_until_safe_is_scoped_to_one_dp_rank_of_a_worker():
    """Each rank has its own KV pool, so pressure on one must not pause the other."""
    cfg = ThunderAgentConfig(
        pause_threshold=0.95,
        pause_target=0.80,
        acting_token_weight=1.0,
        scheduler_interval_seconds=10.0,
    )
    router, _ = make_router(capacity_workers={(1, 0): 1000, (1, 1): 1000}, config=cfg)

    for pid, dp_rank, prompt_tokens in [
        ("rank0_big", 0, 700),
        ("rank0_small", 0, 200),
        ("rank1", 1, 700),
    ]:
        await router.before_request(pid)
        place(router, pid, (1, dp_rank))
        await router.after_request(
            pid, prompt_tokens=prompt_tokens, completion_tokens=0
        )

    router._pause_until_safe_locked(usage(router))

    assert router._table.programs["rank0_small"].lifecycle == ProgramLifecycle.PAUSED
    assert router._table.programs["rank0_big"].lifecycle == ProgramLifecycle.ACTIVE
    assert router._table.programs["rank1"].lifecycle == ProgramLifecycle.ACTIVE


@pytest.mark.asyncio
async def test_admission_spreads_programs_across_dp_ranks_of_one_worker():
    """Ranks of one worker are separate capacity units, so admission fills both."""
    router, _ = make_router(capacity_workers={(1, 0): 1000, (1, 1): 1000})

    first = await router.before_request("p1", estimated_prompt_tokens=100)
    second = await router.before_request("p2", estimated_prompt_tokens=100)

    assert {first.assigned_replica_hint, second.assigned_replica_hint} == {
        (1, 0),
        (1, 1),
    }

    snapshot = await router.status_snapshot()
    assert snapshot["workers"]["1:0"]["active_programs"] == 1
    assert snapshot["workers"]["1:1"]["active_programs"] == 1


@pytest.mark.asyncio
async def test_pause_drives_util_to_pause_target_not_threshold():
    """Each pause cycle drains util down to pause_target, not just below threshold."""
    cfg = ThunderAgentConfig(
        pause_threshold=0.95,
        pause_target=0.80,
        acting_token_weight=1.0,
        scheduler_interval_seconds=10.0,
    )
    router, _ = make_router(capacity_workers={(1, 0): 1_000_000}, config=cfg)
    for i in range(10):
        pid = f"p{i}"
        await router.before_request(pid)
        place(router, pid, (1, 0))
        await router.after_request(pid, prompt_tokens=100_000, completion_tokens=0)

    router._pause_until_safe_locked(usage(router))

    paused = sum(
        1
        for p in router._table.programs.values()
        if p.lifecycle == ProgramLifecycle.PAUSED
    )
    # 10 programs * (100k tokens + 100 buffer) = 1.0010M; target 0.80M.
    # Each pause releases (100k + 100). Pause 2 -> 0.8008M (still over),
    # pause 3 -> 0.7007M (under). Anything else means over- or under-shoot.
    assert paused == 3, f"paused={paused}"


@pytest.mark.asyncio
async def test_scheduler_tick_resumes_before_pausing_new_overload():
    """Upstream TA ordering: resume old paused work, then pause overload."""
    cfg = ThunderAgentConfig(
        pause_threshold=1.0,
        pause_target=0.80,
        resume_hysteresis=0.0,
        acting_token_weight=1.0,
        acting_decay_tau_seconds=1.0,
        scheduler_interval_seconds=10.0,
    )
    workers = {
        (1, 0): 1000,
    }
    router, capacity = make_router(config=cfg)

    # Capacity is attached after setup so first-turn admission gating does not
    # queue the synthetic programs before the scheduler tick.
    for i in range(10):
        pid = f"p{i}"
        await router.before_request(pid)
        place(router, pid, (1, 0))
        await router.after_request(pid, prompt_tokens=100, completion_tokens=0)
        router._table.programs[pid].acting_since = time.monotonic() - 10.0

    capacity.workers = workers
    await router._scheduler_tick()

    paused = sum(
        1
        for p in router._table.programs.values()
        if p.lifecycle == ProgramLifecycle.PAUSED
    )
    assert paused == 6


@pytest.mark.fault_tolerance
@pytest.mark.asyncio
async def test_cancelled_admission_of_new_program_leaves_no_trace():
    cfg = ThunderAgentConfig(
        scheduler_interval_seconds=1000.0,
        resume_timeout_seconds=0.5,
        pause_threshold=1.0,
        pause_target=1.0,
        resume_hysteresis=0.0,
    )
    router, _ = make_router(capacity_workers={(1, 0): 1000}, config=cfg)

    decision = await router.before_request("existing", estimated_prompt_tokens=850)
    assert decision.assigned_replica_hint == (1, 0)
    assert usage(router)[(1, 0)].used == 950

    waiter = asyncio.create_task(
        router.before_request("new", estimated_prompt_tokens=50)
    )
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(asyncio.shield(waiter), timeout=0.05)
    assert "new" in router._table.paused

    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter

    assert "new" not in router._table.programs
    assert "new" not in router._table.paused

    assert await router.end_program("existing") is True
    decision = await asyncio.wait_for(
        router.before_request("other", estimated_prompt_tokens=50), timeout=1.5
    )
    assert decision.was_paused is False
    assert decision.assigned_replica_hint == (1, 0)

    assignments_before_tick = router._stat_worker_assignments
    await router._scheduler_tick()

    assert "new" not in router._table.programs
    assert usage(router)[(1, 0)].used == 150
    assert router._stat_worker_assignments == assignments_before_tick


@pytest.mark.fault_tolerance
@pytest.mark.asyncio
async def test_cancelled_admission_of_existing_program_restores_prior_turn():
    cfg = ThunderAgentConfig(
        scheduler_interval_seconds=1000.0,
        resume_timeout_seconds=2.0,
    )
    router, _ = make_router(config=cfg)

    await router.before_request("p1")
    place(router, "p1", (1, 0))
    await router.after_request("p1", prompt_tokens=100, completion_tokens=10)
    await router._pause_acting("p1")

    program = router._table.programs["p1"]
    assert program.lifecycle == ProgramLifecycle.PAUSED
    assert program.status == ProgramStatus.ACTING
    assert program.step_count == 1
    assert program.token_total == 110
    assert program.assigned_replica is None
    assert "p1" in router._table.paused
    waiting_before = program.waiting
    acting_since_before = program.acting_since
    assert waiting_before is not None
    assert not waiting_before.is_set()

    waiter = asyncio.create_task(
        router.before_request("p1", estimated_prompt_tokens=500)
    )
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(asyncio.shield(waiter), timeout=0.05)

    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter

    assert router._table.programs["p1"] is program
    assert program.lifecycle == ProgramLifecycle.PAUSED
    assert program.status == ProgramStatus.ACTING
    assert program.step_count == 1
    assert program.token_total == 110
    assert program.assigned_replica is None
    assert program.acting_since == acting_since_before
    assert "p1" in router._table.paused
    assert program.waiting is waiting_before
    assert not program.waiting.is_set()


@pytest.mark.fault_tolerance
@pytest.mark.asyncio
async def test_cancelled_admission_does_not_strand_a_concurrent_waiter():
    cfg = ThunderAgentConfig(
        scheduler_interval_seconds=1000.0,
        resume_timeout_seconds=5.0,
        pause_threshold=1.0,
        pause_target=1.0,
        resume_hysteresis=0.0,
    )
    router, _ = make_router(capacity_workers={(1, 0): 1000}, config=cfg)

    decision = await router.before_request("existing", estimated_prompt_tokens=850)
    assert decision.assigned_replica_hint == (1, 0)

    first = asyncio.create_task(
        router.before_request("shared", estimated_prompt_tokens=50)
    )
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(asyncio.shield(first), timeout=0.05)
    assert "shared" in router._table.paused
    first_program = router._table.programs["shared"]

    second = asyncio.create_task(
        router.before_request("shared", estimated_prompt_tokens=50)
    )
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(asyncio.shield(second), timeout=0.05)
    assert router._table.programs["shared"] is first_program

    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    await asyncio.sleep(0)

    assert "shared" in router._table.programs
    assert "shared" in router._table.paused
    assert router._table.programs["shared"] is not first_program
    assert router._table.programs["shared"].step_count == 1

    assert await router.end_program("existing") is True
    await router._scheduler_tick()

    decision = await asyncio.wait_for(second, timeout=1.5)
    assert decision.was_paused is True
    assert decision.assigned_replica_hint == (1, 0)


@pytest.mark.fault_tolerance
@pytest.mark.asyncio
async def test_cancelled_admission_serializes_a_later_turn():
    cfg = ThunderAgentConfig(
        scheduler_interval_seconds=1000.0,
        resume_timeout_seconds=5.0,
    )
    router, _ = make_router(config=cfg)

    await router.before_request("p1")
    place(router, "p1", (1, 0))
    await router.after_request("p1", prompt_tokens=100, completion_tokens=10)
    await router._pause_acting("p1")
    program = router._table.programs["p1"]

    cancelled = asyncio.create_task(
        router.before_request("p1", estimated_prompt_tokens=500)
    )
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(asyncio.shield(cancelled), timeout=0.05)

    later = asyncio.create_task(
        router.before_request("p1", estimated_prompt_tokens=777)
    )
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(asyncio.shield(later), timeout=0.05)
    assert program.token_total == 500
    assert program.step_count == 2

    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled
    await asyncio.sleep(0)

    assert router._table.programs["p1"] is program
    assert program.token_total == 777
    assert program.step_count == 2
    assert program.lifecycle == ProgramLifecycle.PAUSED

    later.cancel()
    with pytest.raises(asyncio.CancelledError):
        await later

    assert router._table.programs["p1"] is program
    assert program.token_total == 110
    assert program.step_count == 1
    assert program.lifecycle == ProgramLifecycle.PAUSED


@pytest.mark.fault_tolerance
@pytest.mark.asyncio
async def test_two_cancelled_admissions_of_new_program_leave_no_trace():
    cfg = ThunderAgentConfig(
        scheduler_interval_seconds=1000.0,
        resume_timeout_seconds=5.0,
        pause_threshold=1.0,
        pause_target=1.0,
        resume_hysteresis=0.0,
    )
    router, _ = make_router(capacity_workers={(1, 0): 1000}, config=cfg)

    await router.before_request("existing", estimated_prompt_tokens=850)

    first = asyncio.create_task(
        router.before_request("shared", estimated_prompt_tokens=50)
    )
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(asyncio.shield(first), timeout=0.05)

    second = asyncio.create_task(
        router.before_request("shared", estimated_prompt_tokens=75)
    )
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(asyncio.shield(second), timeout=0.05)

    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first

    second.cancel()
    with pytest.raises(asyncio.CancelledError):
        await second

    assert "shared" not in router._table.programs
    assert "shared" not in router._table.paused
    assert "shared" not in router._admission_gates


@pytest.mark.fault_tolerance
@pytest.mark.asyncio
async def test_rollback_completes_when_cancellation_is_redelivered():
    cfg = ThunderAgentConfig(
        scheduler_interval_seconds=1000.0,
        resume_timeout_seconds=5.0,
        pause_threshold=1.0,
        pause_target=1.0,
        resume_hysteresis=0.0,
    )
    router, _ = make_router(capacity_workers={(1, 0): 1000}, config=cfg)

    decision = await router.before_request("existing", estimated_prompt_tokens=850)
    assert decision.assigned_replica_hint == (1, 0)

    waiter = asyncio.create_task(
        router.before_request("new", estimated_prompt_tokens=50)
    )
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(asyncio.shield(waiter), timeout=0.05)
    assert "new" in router._table.paused

    await router._lock.acquire()
    try:
        waiter.cancel()
        await asyncio.sleep(0.01)
        assert "new" in router._table.programs, "rollback should be parked on the lock"
        waiter.cancel()
        await asyncio.sleep(0.01)
        assert "new" in router._table.programs
    finally:
        router._lock.release()

    with pytest.raises(asyncio.CancelledError):
        await waiter

    assert "new" not in router._table.programs
    assert "new" not in router._table.paused


# --- #20923: a paused program larger than the resume ceiling -------------------------
# Defaults: pause_threshold=0.95, resume_hysteresis=0.10, buffer_per_program=100, so a
# 1000-token replica has a resume limit of int(1000 * 0.85) = 850.


async def pause_program(
    router: ThunderAgentScheduler, program_id: str, tokens: int
) -> None:
    """Run one turn of ``tokens`` on a placeholder replica, then pause it as ACTING."""
    await router.before_request(program_id)
    place(router, program_id, (0, 0))
    await router.after_request(program_id, prompt_tokens=tokens, completion_tokens=0)
    assert await router._pause_acting(program_id) is True


async def hold_replica(
    router: ThunderAgentScheduler, program_id: str, replica: ReplicaKey, tokens: int
) -> None:
    """Keep an ACTING program of ``tokens`` on ``replica``."""
    await router.before_request(program_id)
    place(router, program_id, replica)
    await router.after_request(program_id, prompt_tokens=tokens, completion_tokens=0)


async def start_paused_turn(
    router: ThunderAgentScheduler, program_id: str
) -> asyncio.Task:
    """Send the paused program's next turn; it parks in ``before_request`` (REASONING)."""
    waiter = asyncio.create_task(router.before_request(program_id))
    await asyncio.sleep(0)
    assert not waiter.done()
    assert router._table.programs[program_id].status == ProgramStatus.REASONING
    return waiter


@pytest.mark.asyncio
async def test_oversized_paused_program_resumes_on_idle_replica():
    """The #20923 repro: 760 tokens + 100 buffer = 860 > the 850 resume limit."""
    router, _ = make_router({(1, 0): 1000})
    await router.before_request("p1", estimated_prompt_tokens=760)
    await router.before_request("p2", estimated_prompt_tokens=30)

    # Both turns are in flight at 990 tokens. Defer both pauses until completion.
    await router._scheduler_tick()
    for pid, tokens in [("p1", 760), ("p2", 30)]:
        assert router._table.programs[pid].marked_for_pause
        await router.after_request(pid, prompt_tokens=tokens, completion_tokens=0)
        assert router._table.programs[pid].lifecycle == ProgramLifecycle.PAUSED
    await router.end_program("p2")

    waiter = await start_paused_turn(router, "p1")
    await router._scheduler_tick()

    decision = await asyncio.wait_for(waiter, timeout=0.5)
    assert decision.was_paused is True
    assert decision.assigned_replica_hint == (1, 0)
    assert router._stat_forced_resumes == 0
    assert router._table.programs["p1"].lifecycle == ProgramLifecycle.ACTIVE


@pytest.mark.asyncio
async def test_oversized_paused_program_waits_while_replica_non_empty():
    """Capping applies only to an idle replica: 130 used leaves 720 < 860 of room."""
    router, capacity = make_router()
    await pause_program(router, "p1", 760)
    await hold_replica(router, "p2", (1, 0), 30)
    capacity.workers = {(1, 0): 1000}

    await router._scheduler_tick()
    assert router._table.programs["p1"].lifecycle == ProgramLifecycle.PAUSED
    assert router._table.programs["p2"].lifecycle == ProgramLifecycle.ACTIVE

    assert await router.end_program("p2") is True
    await router._scheduler_tick()
    p1 = router._table.programs["p1"]
    assert p1.lifecycle == ProgramLifecycle.ACTIVE
    assert p1.assigned_replica == (1, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("waiting_turn", [True, False], ids=["reasoning", "acting"])
async def test_oversized_paused_program_above_pause_threshold_does_not_repause(
    waiting_turn: bool,
):
    """900 + 100 = 1000 > 950: the replica's sole program must not be re-paused or
    marked by the same tick's pause pass, nor by the next tick."""
    router, capacity = make_router()
    await pause_program(router, "p1", 900)
    capacity.workers = {(1, 0): 1000}
    waiter = await start_paused_turn(router, "p1") if waiting_turn else None

    pauses_before = router._stat_pauses
    for _ in range(2):
        await router._scheduler_tick()
        p1 = router._table.programs["p1"]
        assert p1.lifecycle == ProgramLifecycle.ACTIVE
        assert p1.assigned_replica == (1, 0)
        assert p1.marked_for_pause is False
        assert router._stat_pauses == pauses_before

    if waiter is not None:
        decision = await asyncio.wait_for(waiter, timeout=0.5)
        assert decision.assigned_replica_hint == (1, 0)
        await router.after_request("p1", prompt_tokens=900, completion_tokens=0)
        assert router._table.programs["p1"].lifecycle == ProgramLifecycle.ACTIVE
        assert router._stat_pauses == pauses_before


@pytest.mark.asyncio
async def test_oversized_paused_program_does_not_resume_on_zero_resume_limit():
    """resume_ceiling = 0.80 - 0.80 = 0: no replica has a positive resume limit."""
    cfg = ThunderAgentConfig(
        scheduler_interval_seconds=10.0,
        resume_timeout_seconds=2.0,
        pause_threshold=0.80,
        resume_hysteresis=0.80,
    )
    router, capacity = make_router(config=cfg)
    await pause_program(router, "p1", 760)
    capacity.workers = {(1, 0): 1000}

    await router._scheduler_tick()

    assert router._table.programs["p1"].lifecycle == ProgramLifecycle.PAUSED


@pytest.mark.asyncio
async def test_oversized_unplaceable_program_does_not_starve_smaller_paused_program():
    """A higher-priority program that fits nowhere must not use up the tick's budget."""
    router, capacity = make_router()
    await pause_program(router, "p_big", 760)
    # Each replica has 720 free. Charging 860 against 1440 would leave only
    # 580 for the smaller program, which needs 600.
    await pause_program(router, "p_small", 500)
    await hold_replica(router, "holder1", (1, 0), 30)
    await hold_replica(router, "holder2", (2, 0), 30)
    capacity.workers = {(1, 0): 1000, (2, 0): 1000}
    big_waiter = await start_paused_turn(router, "p_big")  # REASONING: resumed first

    await router._scheduler_tick()

    assert router._table.programs["p_big"].lifecycle == ProgramLifecycle.PAUSED
    p_small = router._table.programs["p_small"]
    assert p_small.lifecycle == ProgramLifecycle.ACTIVE
    assert p_small.assigned_replica in capacity.workers

    big_waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await big_waiter


@pytest.mark.asyncio
async def test_oversized_paused_program_gets_idle_replica_to_itself():
    """Capped at the idle replica's whole limit, nothing else joins it that tick."""
    router, capacity = make_router()
    await pause_program(router, "p_big", 760)
    await pause_program(router, "p_small", 50)
    capacity.workers = {(1, 0): 1000}
    big_waiter = await start_paused_turn(router, "p_big")  # REASONING: resumed first

    await router._scheduler_tick()

    assert router._table.programs["p_big"].lifecycle == ProgramLifecycle.ACTIVE
    assert router._table.programs["p_small"].lifecycle == ProgramLifecycle.PAUSED
    decision = await asyncio.wait_for(big_waiter, timeout=0.5)
    assert decision.assigned_replica_hint == (1, 0)


@pytest.mark.asyncio
async def test_oversized_paused_program_uses_idle_smaller_replica_in_heterogeneous_cluster():
    """The roomiest replica is busy (1200 left of 1700); the idle one (850) is not first
    in room order but is the only one that can take a 1500-token requirement."""
    router, capacity = make_router()
    await pause_program(router, "p_big", 1400)
    await hold_replica(router, "holder", (1, 0), 400)
    capacity.workers = {(1, 0): 2000, (2, 0): 1000}

    await router._scheduler_tick()

    p_big = router._table.programs["p_big"]
    assert p_big.lifecycle == ProgramLifecycle.ACTIVE
    assert p_big.assigned_replica == (2, 0)
    assert router._table.programs["holder"].assigned_replica == (1, 0)


@pytest.mark.asyncio
async def test_oversized_paused_program_does_not_displace_earlier_normal_program():
    """Rooms: R1 = 850 (idle), R2 = R3 = 600. ``s`` (700) fits only R1 and is ahead of
    the oversized ``b`` (900), so ``b`` must not claim R1 first."""
    router, capacity = make_router()
    await pause_program(router, "s", 600)
    await pause_program(router, "b", 800)
    await hold_replica(router, "holder2", (2, 0), 150)
    await hold_replica(router, "holder3", (3, 0), 150)
    capacity.workers = {(1, 0): 1000, (2, 0): 1000, (3, 0): 1000}
    s_waiter = await start_paused_turn(router, "s")  # REASONING: ahead of b

    await router._scheduler_tick()

    s = router._table.programs["s"]
    assert s.lifecycle == ProgramLifecycle.ACTIVE
    assert s.assigned_replica == (1, 0)
    assert router._table.programs["b"].lifecycle == ProgramLifecycle.PAUSED
    decision = await asyncio.wait_for(s_waiter, timeout=0.5)
    assert decision.assigned_replica_hint == (1, 0)


@pytest.mark.asyncio
async def test_oversized_skipped_after_normal_flush_does_not_starve_later_normal_programs():
    """Rooms: R1 = 850 (idle), R2 = R3 = 600. ``s1`` (700) takes R1, so the oversized
    ``b`` (900) finds no idle replica; ``s2`` and ``s3`` (500 each) still resume."""
    router, capacity = make_router()
    await pause_program(router, "s1", 600)
    await pause_program(router, "b", 800)
    await pause_program(router, "s2", 400)
    await pause_program(router, "s3", 400)
    await hold_replica(router, "holder2", (2, 0), 150)
    await hold_replica(router, "holder3", (3, 0), 150)
    capacity.workers = {(1, 0): 1000, (2, 0): 1000, (3, 0): 1000}
    s1_waiter = await start_paused_turn(router, "s1")
    b_waiter = await start_paused_turn(router, "b")

    await router._scheduler_tick()

    programs = router._table.programs
    assert programs["s1"].lifecycle == ProgramLifecycle.ACTIVE
    assert programs["s1"].assigned_replica == (1, 0)
    assert programs["b"].lifecycle == ProgramLifecycle.PAUSED
    assert programs["s2"].lifecycle == ProgramLifecycle.ACTIVE
    assert programs["s2"].assigned_replica == (2, 0)
    assert programs["s3"].lifecycle == ProgramLifecycle.ACTIVE
    assert programs["s3"].assigned_replica == (3, 0)
    decision = await asyncio.wait_for(s1_waiter, timeout=0.5)
    assert decision.assigned_replica_hint == (1, 0)

    b_waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await b_waiter
