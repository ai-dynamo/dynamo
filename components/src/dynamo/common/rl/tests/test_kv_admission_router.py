# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for dynamo.common.rl.kv_admission_router."""

from __future__ import annotations

import asyncio

import pytest

from dynamo.common.rl.kv_admission_router import (
    DynamoKVAdmissionController,
    KVAdmissionConfig,
    WorkerKVMetrics,
    parse_worker_kv_metrics,
)


def _mk_controller(
    n_workers: int = 4,
    *,
    use_selection_service: bool = False,
    **cfg_overrides,
) -> tuple[DynamoKVAdmissionController, list[str], list[float]]:
    now = [1000.0]
    addrs = [f"10.0.0.{i + 1}:30000" for i in range(n_workers)]
    cfg = KVAdmissionConfig(
        enable_polling=False,
        use_selection_service=use_selection_service,
        **cfg_overrides,
    )
    ctrl = DynamoKVAdmissionController(addrs, cfg, clock=lambda: now[0])
    return ctrl, addrs, now


def test_parse_sglang_and_vllm_prometheus_metrics():
    sgl_text = """
# HELP sglang:token_usage KV cache token usage
sglang:token_usage{model_name="test-model"} 0.715
sglang:mamba_usage{model_name="test-model"} 0.182
sglang:num_running_reqs{model_name="test-model"} 62
sglang:num_queue_reqs{model_name="test-model"} 3
sglang:num_retracted_reqs{model_name="test-model"} 0
sglang:cache_hit_rate{model_name="test-model"} 0.974
sglang:gen_throughput{model_name="test-model"} 2480.5
"""
    m = parse_worker_kv_metrics(sgl_text, "10.0.0.1:30000")
    assert m.ok
    assert m.kv_usage == pytest.approx(0.715)
    assert m.mamba_usage == pytest.approx(0.182)
    assert m.num_running == 62.0
    assert m.num_queued == 3.0
    assert m.num_retracted == 0.0
    assert m.cache_hit_rate == pytest.approx(0.974)
    assert m.gen_throughput == pytest.approx(2480.5)

    vllm_text = """
vllm:gpu_cache_usage_perc{engine="0"} 0.64
vllm:num_requests_running{engine="0"} 40
vllm:num_requests_waiting{engine="0"} 1
"""
    mv = parse_worker_kv_metrics(vllm_text, "10.0.0.2:8000")
    assert mv.kv_usage == pytest.approx(0.64)
    assert mv.num_running == 40.0
    assert mv.num_queued == 1.0


def test_cold_start_even_spread_and_turn2_zero_hol_blocking():
    async def _run():
        ctrl, addrs, _ = _mk_controller(
            n_workers=4,
            max_sessions_per_worker=16,
            min_sessions_per_worker=4,
            initial_sessions_per_worker=4,
        )
        # Admit 16 Turn-1 sessions -> must spread evenly [4, 4, 4, 4].
        assigned = {}
        for i in range(16):
            sid = f"s-{i}"
            assigned[sid] = await ctrl.admit_or_route(sid)
            await ctrl.release_turn(assigned[sid], sid)

        counts = {a: ctrl._workers[a].active for a in addrs}
        assert all(c == 4 for c in counts.values()), counts

        # 17th Turn-1 session must queue (does not complete immediately).
        t1_task = asyncio.create_task(ctrl.admit_or_route("s-queued"))
        await asyncio.sleep(0.01)
        assert not t1_task.done()

        # Existing Turn-2 session MUST bypass Turn-1 queue with zero blocking!
        t2_addr = await asyncio.wait_for(ctrl.admit_or_route("s-0"), timeout=0.2)
        assert t2_addr == assigned["s-0"]
        await ctrl.release_turn(t2_addr, "s-0")
        assert not t1_task.done()

        # Releasing s-0 frees a slot and immediately wakes s-queued onto s-0's worker.
        ctrl.release_session("s-0")
        woken_addr = await asyncio.wait_for(t1_task, timeout=0.2)
        assert woken_addr == assigned["s-0"]
        await ctrl.shutdown()

    asyncio.run(_run())


def test_turn1_cancellation_does_not_leak_slot():
    async def _run():
        ctrl, addrs, _ = _mk_controller(
            n_workers=2,
            max_sessions_per_worker=8,
            min_sessions_per_worker=2,
            initial_sessions_per_worker=2,
        )
        for i in range(4):
            addr = await ctrl.admit_or_route(f"s-{i}")
            await ctrl.release_turn(addr, f"s-{i}")

        waiter = asyncio.create_task(ctrl.admit_or_route("s-cancel"))
        await asyncio.sleep(0.01)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter

        # Releasing s-0 must leave total active at 3 (no leaked slot for s-cancel).
        ctrl.release_session("s-0")
        assert sum(w.active for w in ctrl._workers.values()) == 3
        next_addr = await asyncio.wait_for(ctrl.admit_or_route("s-after"), timeout=0.2)
        assert next_addr in addrs
        await ctrl.shutdown()

    asyncio.run(_run())


def test_lookahead_kv_prevents_delayed_feedback_siphoning():
    async def _run():
        ctrl, addrs, now = _mk_controller(
            n_workers=4,
            max_sessions_per_worker=128,
            min_sessions_per_worker=16,
            initial_sessions_per_worker=64,
            kv_target=0.72,
        )
        # Place 60 active sessions on workers 0..2 and 52 on worker 3 (which just finished long sessions).
        for idx, count in enumerate([60, 60, 60, 52]):
            for j in range(count):
                ctrl.bind_session(f"w{idx}-s{j}", addrs[idx])

        # Observe live KV: workers 0..2 at 70%, worker 3 temporarily dipped to 52%.
        ctrl.observe_metrics(
            [
                WorkerKVMetrics(addrs[0], kv_usage=0.70, num_running=58),
                WorkerKVMetrics(addrs[1], kv_usage=0.70, num_running=58),
                WorkerKVMetrics(addrs[2], kv_usage=0.70, num_running=58),
                WorkerKVMetrics(addrs[3], kv_usage=0.52, num_running=50),
            ],
            timestamp=now[0],
        )
        assert ctrl.kv_per_session == pytest.approx(2.62 / 232.0, rel=1e-3)
        assert ctrl._workers[addrs[3]].target <= 64  # NEVER balloons to 114!

        for k in range(16):
            t = asyncio.create_task(ctrl.admit_or_route(f"new-{k}"))
            await asyncio.sleep(0.001)
            if t.done():
                await t
            else:
                t.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await t
        # Worker 3 must NOT exceed its MPC target (no siphoning to 100+).
        assert ctrl._workers[addrs[3]].active <= ctrl._workers[addrs[3]].target
        assert max(w.active for w in ctrl._workers.values()) - min(w.active for w in ctrl._workers.values()) <= 5
        await ctrl.shutdown()

    asyncio.run(_run())


def test_mpc_isolates_heavy_worker_without_aimd_windup_or_q2_false_backoff():
    async def _run():
        ctrl, addrs, now = _mk_controller(
            n_workers=4,
            max_sessions_per_worker=128,
            min_sessions_per_worker=16,
            initial_sessions_per_worker=64,
            kv_target=0.72,
            hard_block_kv=0.82,
            sustained_queue_min=8,
            sustained_queue_polls=2,
        )
        for idx in range(4):
            for j in range(60):
                ctrl.bind_session(f"w{idx}-s{j}", addrs[idx])

        # Transient q=3 chunked-prefill tick at 66% KV must NOT trigger backoff or block!
        ctrl.observe_metrics(
            [WorkerKVMetrics(a, kv_usage=0.66, num_running=58, num_queued=3) for a in addrs],
            timestamp=now[0],
        )
        for a in addrs:
            assert not ctrl._is_worker_hard_blocked(ctrl._workers[a])
            assert ctrl._workers[a].target >= 64

        # Worker 0 gets unusually heavy (84% KV) for 10 consecutive polls (20s) while peers stay at 66%.
        for _ in range(10):
            now[0] += 2.0
            ctrl.observe_metrics(
                [
                    WorkerKVMetrics(addrs[0], kv_usage=0.84, num_running=58),
                    WorkerKVMetrics(addrs[1], kv_usage=0.66, num_running=58),
                    WorkerKVMetrics(addrs[2], kv_usage=0.66, num_running=58),
                    WorkerKVMetrics(addrs[3], kv_usage=0.66, num_running=58),
                ],
                timestamp=now[0],
            )

        # Worker 0 shrinks cleanly to floor(0.72 / (0.84/60)) = 51 and is hard-blocked,
        # NEVER ratcheting down to c_min=16 like AIMD windup!
        assert 48 <= ctrl._workers[addrs[0]].target <= 54
        assert ctrl._is_worker_hard_blocked(ctrl._workers[addrs[0]])
        for a in addrs[1:]:
            assert not ctrl._is_worker_hard_blocked(ctrl._workers[a])
            assert ctrl._workers[a].target >= 58
        await ctrl.shutdown()

    asyncio.run(_run())


def test_sleep_and_reprefill_freeze_kbar_and_hold_turn1_only():
    async def _run():
        ctrl, addrs, now = _mk_controller(
            n_workers=2,
            max_sessions_per_worker=128,
            min_sessions_per_worker=16,
            initial_sessions_per_worker=64,
            kv_target=0.72,
        )
        for idx in range(2):
            for j in range(50):
                ctrl.bind_session(f"w{idx}-s{j}", addrs[idx])

        ctrl.observe_metrics(
            [WorkerKVMetrics(a, kv_usage=0.60, num_running=48) for a in addrs],
            timestamp=now[0],
        )
        k_before = ctrl.kv_per_session
        assert k_before == pytest.approx(0.012, rel=1e-3)

        # Colocate sleep: run=0, q=0, kv=0.0 -> k_bar frozen, Turn-1 held, Turn-2 still passes.
        now[0] += 10.0
        ctrl.observe_metrics(
            [WorkerKVMetrics(a, kv_usage=0.0, num_running=0, num_queued=0) for a in addrs],
            timestamp=now[0],
        )
        assert ctrl.kv_per_session == pytest.approx(k_before)
        assert ctrl._engine_paused

        # Wake-up re-prefill: q=30, kv=0.35 -> k_bar STILL frozen, Turn-1 still held.
        now[0] += 10.0
        ctrl.observe_metrics(
            [WorkerKVMetrics(a, kv_usage=0.35, num_running=30, num_queued=15) for a in addrs],
            timestamp=now[0],
        )
        assert ctrl.kv_per_session == pytest.approx(k_before)
        assert ctrl._in_reprefill

        t1 = asyncio.create_task(ctrl.admit_or_route("new-during-reprefill"))
        await asyncio.sleep(0.01)
        assert not t1.done()

        # Partial-rollout resume for already-admitted session passes immediately!
        resumed_addr = await asyncio.wait_for(ctrl.admit_or_route("w0-s0"), timeout=0.2)
        assert resumed_addr == addrs[0]
        await ctrl.release_turn(resumed_addr, "w0-s0")

        # Once re-prefill finishes (q=0, kv=0.60), Turn-1 wakes immediately!
        now[0] += 10.0
        ctrl.observe_metrics(
            [WorkerKVMetrics(a, kv_usage=0.60, num_running=48, num_queued=0) for a in addrs],
            timestamp=now[0],
        )
        woken = await asyncio.wait_for(t1, timeout=0.2)
        assert woken in addrs
        await ctrl.shutdown()

    asyncio.run(_run())


def test_live_rust_selection_service_integration():
    pytest.importorskip("dynamo._core")

    async def _run():
        ctrl, addrs, _ = _mk_controller(
            n_workers=2,
            use_selection_service=True,
            use_kv_events=False,
            enable_prompt_overlap=True,
            max_sessions_per_worker=16,
            min_sessions_per_worker=4,
            initial_sessions_per_worker=4,
        )
        prompt_t1 = list(range(100, 164))
        a1 = await ctrl.admit_or_route("sess-dyn", prompt_ids=prompt_t1)
        assert a1 in addrs
        assert ctrl._selection_service is not None
        assert ctrl._sel_svc_reservations == 1
        assert ctrl._sel_svc_errors == 0

        await ctrl.release_turn(a1, "sess-dyn")

        # Turn 2 must stay sticky to a1 and book a second reservation cleanly.
        a2 = await ctrl.admit_or_route("sess-dyn", prompt_ids=list(range(100, 228)))
        assert a2 == a1
        assert ctrl._sel_svc_reservations == 2
        assert ctrl._sel_svc_errors == 0

        await ctrl.release_turn(a2, "sess-dyn")
        ctrl.release_session("sess-dyn")
        await ctrl.shutdown()

    asyncio.run(_run())
