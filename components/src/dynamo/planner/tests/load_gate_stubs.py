# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stub fleet for the load-gate tests.

``StubFleet`` drives a real ``PlannerScalingState`` (validated
``PlannerConfig``, SLA mode) one load tick at a time. Only the latency
estimates are replaced: each tick states the raw wish of the per-pool
sub-decision (hold, up, down, or a count), so a test controls exactly what
the load gates receive. The gates, ``min_endpoint``, the throughput lower
bound and the GPU budget are the real code.

The "host" applies an emitted decision before the next tick (zero cold
start) unless the tick says ``apply=False``.

Import as ``dynamo.planner.tests.load_gate_stubs``.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Collection, Optional, Union

from dynamo.common.forward_pass_metrics import (
    ForwardPassMetrics,
    ScheduledRequestMetrics,
)
from dynamo.planner.config.planner_config import PlannerConfig
from dynamo.planner.core.state_machine import PlannerScalingState
from dynamo.planner.core.types import (
    EngineCapabilities,
    FpmObservations,
    WorkerCapabilities,
    WorkerCounts,
)

UP = "up"
DOWN = "down"
# Tokens of one forward pass of the stub engines.
PASS_TOKENS = 8192

Wish = Union[None, str, int]


@dataclass
class Tick:
    """What one load tick saw and decided."""

    t: float
    # (prefill, decode): ready replicas the tick ran on, and the targets of
    # the emitted decision (None = no decision).
    ready: tuple[int, int]
    # Replica targets the host holds: ready plus starting.
    expected: tuple[int, int]
    decision: Optional[tuple[Optional[int], Optional[int]]]
    reason: Optional[str]
    reason_prefill: Optional[str]
    reason_decode: Optional[str]
    # Gate output per evaluated pool: (gated target, gate reason); empty when
    # the gates did not run on this tick.
    gate: dict[str, tuple[Optional[int], Optional[str]]]

    @property
    def changed(self) -> bool:
        return self.decision is not None and any(
            target is not None and target != expected
            for target, expected in zip(self.decision, self.expected)
        )

    def gate_reason(self, pool: str = "decode") -> Optional[str]:
        return self.gate[pool][1] if pool in self.gate else None


class StubFleet:
    def __init__(
        self,
        mode: str,
        prefill: int = 0,
        decode: int = 0,
        *,
        gpu: tuple[Optional[int], Optional[int]] = (8, 8),
        tick_s: float = 5.0,
        **config: Any,
    ) -> None:
        settings: dict[str, Any] = dict(
            mode=mode,
            optimization_target="sla",
            enable_load_scaling=True,
            enable_throughput_scaling=False,
            max_gpu_budget=-1,
            ttft_ms=5000.0,
            itl_ms=50.0,
        )
        settings.update(config)
        # PlannerConfig ignores unknown keys: a misspelled or removed field
        # would silently test the default.
        unknown = set(settings) - set(PlannerConfig.model_fields)
        if unknown:
            raise ValueError(f"not PlannerConfig fields: {sorted(unknown)}")
        self.config = PlannerConfig.model_validate(settings)
        capabilities = [
            EngineCapabilities(
                gpu_cost_per_replica=cost, max_num_batched_tokens=PASS_TOKENS
            )
            for cost in gpu
        ]
        self.st = st = PlannerScalingState(
            self.config,
            WorkerCapabilities(prefill=capabilities[0], decode=capabilities[1]),
        )
        self.prefill, self.decode = prefill, decode
        self.tick_s = tick_s
        self.now = 0.0
        self._wish: dict[str, Optional[int]] = {"prefill": None, "decode": None}
        self._gate_out: dict[str, tuple[Optional[int], Optional[str]]] = {}

        def decode_wish(*args: Any) -> Optional[int]:
            return self._wish["decode"]

        if mode == "agg":
            # The sub-decisions that would query the aggregated perf model
            # are stubbed: only its readiness checks are reached.
            st._agg_regression = SimpleNamespace(
                has_sufficient_data=lambda: True, has_valid_engine_limits=lambda: True
            )
        st._prefill_load_decision = lambda *args: self._wish["prefill"]
        st._decode_load_decision = st._agg_decode_scaling = decode_wish
        st._agg_prefill_scaling = decode_wish
        gate = st._gate_pool_wishes

        def recording_gate(wishes: Any) -> Any:
            self._gate_out = dict(gate(wishes))
            return self._gate_out

        st._gate_pool_wishes = recording_gate

    def warm_up(self, seconds: float, flow: tuple[float, float]) -> None:
        """Advance time and report ``flow`` = (arrivals, completions) per
        tick interval without running the planner."""
        for _ in range(int(round(seconds / self.tick_s))):
            self.now += self.tick_s
            self.st.observe_request_flow(self.now, self.tick_s, *flow)

    def _fpms(self, pool: str, count: int, idle: bool) -> dict:
        scheduled = ScheduledRequestMetrics()
        if not idle:
            scheduled = ScheduledRequestMetrics(
                num_decode_requests=4, sum_decode_kv_tokens=4096
            )
        return {
            (f"{pool}-{i}", 0): ForwardPassMetrics(
                worker_id=f"{pool}-{i}",
                dp_rank=0,
                wall_time=0.0 if idle else 0.02,
                scheduled_requests=scheduled,
            )
            for i in range(count)
        }

    def tick(
        self,
        *,
        p: Wish = None,
        d: Wish = None,
        apply: bool = True,
        idle: Collection[str] = (),
        no_fpm: Collection[str] = (),
        expected: Optional[tuple[int, int]] = None,
        pending: tuple[int, int] = (0, 0),
        flow: Optional[tuple[float, float]] = None,
    ) -> Tick:
        """Advance one tick: report the request flow of its interval (when
        given), then run the load decision with the given raw wishes."""
        st = self.st
        self.now += self.tick_s
        st.begin_tick()
        st.observe_clock(self.now)
        if flow is not None:
            st.observe_request_flow(self.now, self.tick_s, *flow)
        ready = {"prefill": self.prefill, "decode": self.decode}
        expected = expected or (self.prefill, self.decode)
        st.observe_worker_counts(
            WorkerCounts(
                ready_num_prefill=self.prefill,
                ready_num_decode=self.decode,
                expected_num_prefill=expected[0],
                expected_num_decode=expected[1],
                pending_num_prefill=pending[0],
                pending_num_decode=pending[1],
            )
        )
        step = {UP: 1, DOWN: -1}
        self._wish = {
            pool: ready[pool] + step[wish] if isinstance(wish, str) else wish
            for pool, wish in (("prefill", p), ("decode", d))
        }
        self._gate_out = {}
        fpms = {
            pool: self._fpms(pool, count, pool in idle)
            if count and pool not in no_fpm
            else None
            for pool, count in ready.items()
        }
        decision = st.advance_load(FpmObservations(**fpms))
        diagnostics = st.diagnostics()
        tick = Tick(
            t=self.now,
            ready=(self.prefill, self.decode),
            expected=expected,
            decision=decision and (decision.num_prefill, decision.num_decode),
            reason=diagnostics.load_decision_reason,
            reason_prefill=diagnostics.load_decision_reason_prefill,
            reason_decode=diagnostics.load_decision_reason_decode,
            gate=dict(self._gate_out),
        )
        if decision is not None and apply:
            if decision.num_prefill is not None:
                self.prefill = decision.num_prefill
            if decision.num_decode is not None:
                self.decode = decision.num_decode
        return tick

    def run(self, seconds: float, **kw: Any) -> list[Tick]:
        return [self.tick(**kw) for _ in range(int(round(seconds / self.tick_s)))]
