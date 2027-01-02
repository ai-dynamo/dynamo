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


@pytest.mark.asyncio
async def test_weighted_greedy_resume_uses_booked_charge():
    for weight, b_tokens, expected_active, expected_usage in [
        (1.25, 100, False, 200),
        (1.0, 100, True, 800),
        (0.5, 400, False, 500),
        (0.5, 100, True, 550),
    ]:
        cfg = ThunderAgentConfig(
            pause_threshold=0.95,
            resume_hysteresis=0.10,
            acting_token_weight=weight,
            buffer_per_program=100,
            scheduler_interval_seconds=10.0,
        )
        router, capacity = make_router(config=cfg)
        await router.before_request("a")
        place(router, "a", (1, 0))
        await router.after_request("a", prompt_tokens=500, completion_tokens=0)
        await router.before_request("b", estimated_prompt_tokens=b_tokens)
        place(router, "b", (1, 0))
        capacity.workers = {(1, 0): 1000}

        assert await router._pause_acting("a")
        tick_usage = usage(router)
        router._greedy_resume_locked(tick_usage)

        assert tick_usage[(1, 0)].used == usage(router)[(1, 0)].used
        assert tick_usage[(1, 0)].used == expected_usage
        assert (
            router._table.programs["a"].lifecycle == ProgramLifecycle.ACTIVE
        ) is expected_active


@pytest.mark.asyncio
async def test_weighted_greedy_resume_packs_largest_weighted_charge_first():
    cfg = ThunderAgentConfig(
        pause_threshold=1.0,
        resume_hysteresis=0.0,
        acting_token_weight=2.0,
        buffer_per_program=100,
        scheduler_interval_seconds=10.0,
        resume_timeout_seconds=1800.0,
    )
    router, capacity = make_router(config=cfg)
    await router.before_request("acting")
    place(router, "acting", (1, 0))
    await router.after_request("acting", prompt_tokens=400, completion_tokens=0)
    assert await router._pause_acting("acting")

    capacity.workers = {(1, 0): 1000, (2, 0): 700}
    reasoning_waiter = asyncio.create_task(
        router.before_request("reasoning", estimated_prompt_tokens=500)
    )
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(asyncio.shield(reasoning_waiter), timeout=0.05)
    assert router._table.programs["reasoning"].lifecycle == ProgramLifecycle.PAUSED
    assert router._table.programs["reasoning"].status == ProgramStatus.REASONING

    tick_usage = usage(router)
    router._greedy_resume_locked(tick_usage)

    assert router._table.programs["acting"].lifecycle == ProgramLifecycle.ACTIVE
    assert router._table.programs["acting"].assigned_replica == (1, 0)
    assert router._table.programs["reasoning"].lifecycle == ProgramLifecycle.ACTIVE
    assert router._table.programs["reasoning"].assigned_replica == (2, 0)
    assert tick_usage[(1, 0)].used == 900
    assert tick_usage[(2, 0)].used == 600
    assert tick_usage[(1, 0)].used == usage(router)[(1, 0)].used
    assert tick_usage[(2, 0)].used == usage(router)[(2, 0)].used

    decision = await reasoning_waiter
    assert router._stat_forced_resumes == 0
    assert decision.was_paused is True
    assert decision.assigned_replica_hint == (2, 0)


@pytest.mark.asyncio
async def test_weighted_greedy_resume_skips_unplaceable_candidate_in_budget():
    for weight, a_tokens, expected_b_usage in ((1.0, 1050, 200), (2.0, 500, 300)):
        cfg = ThunderAgentConfig(
            pause_threshold=1.0,
            resume_hysteresis=0.0,
            acting_token_weight=weight,
            buffer_per_program=100,
            scheduler_interval_seconds=10.0,
        )
        router, capacity = make_router(config=cfg)
        await router.before_request("a")
        place(router, "a", (1, 0))
        await router.after_request("a", prompt_tokens=a_tokens, completion_tokens=0)

        await router.before_request("b")
        place(router, "b", (1, 0))
        await router.after_request("b", prompt_tokens=100, completion_tokens=0)
        await router.before_request("b")
        await router.after_request("b", prompt_tokens=100, completion_tokens=0)

        assert await router._pause_acting("a")
        assert await router._pause_acting("b")
        assert router._table.programs["a"].step_count == 1
        assert router._table.programs["b"].step_count == 2

        capacity.workers = {(1, 0): 650, (2, 0): 650}
        tick_usage = usage(router)
        router._greedy_resume_locked(tick_usage)

        assert router._table.programs["a"].lifecycle == ProgramLifecycle.PAUSED
        assert router._table.programs["b"].lifecycle == ProgramLifecycle.ACTIVE
        assert router._table.programs["b"].assigned_replica == (1, 0)
        assert tick_usage[(1, 0)].used == expected_b_usage
        assert tick_usage[(2, 0)].used == 0
        assert tick_usage[(1, 0)].used == usage(router)[(1, 0)].used


@pytest.mark.asyncio
async def test_weighted_greedy_resume_selects_smallest_weighted_charge_in_group():
    cfg = ThunderAgentConfig(
        pause_threshold=1.0,
        resume_hysteresis=0.0,
        acting_token_weight=2.0,
        buffer_per_program=100,
        scheduler_interval_seconds=10.0,
        resume_timeout_seconds=1800.0,
    )
    router, capacity = make_router(config=cfg)
    await router.before_request("acting")
    place(router, "acting", (1, 0))
    await router.after_request("acting", prompt_tokens=450, completion_tokens=0)
    assert await router._pause_acting("acting")

    capacity.workers = {(1, 0): 1200}
    r1_waiter = asyncio.create_task(
        router.before_request("r1", estimated_prompt_tokens=500)
    )
    r2_waiter = asyncio.create_task(
        router.before_request("r2", estimated_prompt_tokens=500)
    )
    for waiter in (r1_waiter, r2_waiter):
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(asyncio.shield(waiter), timeout=0.05)

    tick_usage = usage(router)
    router._greedy_resume_locked(tick_usage)

    assert router._table.programs["acting"].lifecycle == ProgramLifecycle.PAUSED
    assert router._table.programs["r1"].lifecycle == ProgramLifecycle.ACTIVE
    assert router._table.programs["r2"].lifecycle == ProgramLifecycle.ACTIVE
    assert tick_usage[(1, 0)].used == 1200
    assert tick_usage[(1, 0)].used == usage(router)[(1, 0)].used

    for waiter in (r1_waiter, r2_waiter):
        decision = await waiter
        assert decision.was_paused is True
        assert decision.assigned_replica_hint == (1, 0)
    assert router._stat_forced_resumes == 0


@pytest.mark.asyncio
async def test_weighted_greedy_resume_fills_remaining_room_with_deferred_candidates():
    cfg = ThunderAgentConfig(
        pause_threshold=1.0,
        resume_hysteresis=0.0,
        acting_token_weight=1.2,
        buffer_per_program=100,
        scheduler_interval_seconds=10.0,
    )
    router, capacity = make_router(config=cfg)
    for pid in ("p1", "p2", "p3"):
        await router.before_request(pid)
        place(router, pid, (1, 0))
        await router.after_request(pid, prompt_tokens=250, completion_tokens=0)
        assert await router._pause_acting(pid)
        assert router._table.programs[pid].step_count == 1

    await router.before_request("small")
    place(router, "small", (1, 0))
    await router.after_request("small", prompt_tokens=40, completion_tokens=0)
    await router.before_request("small")
    await router.after_request("small", prompt_tokens=40, completion_tokens=0)
    assert await router._pause_acting("small")
    assert router._table.programs["small"].step_count == 2

    capacity.workers = {(1, 0): 650, (2, 0): 650}
    tick_usage = usage(router)
    router._greedy_resume_locked(tick_usage)

    assert router._table.programs["p1"].lifecycle == ProgramLifecycle.ACTIVE
    assert router._table.programs["p2"].lifecycle == ProgramLifecycle.ACTIVE
    assert router._table.programs["p3"].lifecycle == ProgramLifecycle.PAUSED
    assert router._table.programs["small"].lifecycle == ProgramLifecycle.ACTIVE
    assert sorted(entry.used for entry in tick_usage.values()) == [400, 548]
    for replica, entry in tick_usage.items():
        assert entry.used == usage(router)[replica].used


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
