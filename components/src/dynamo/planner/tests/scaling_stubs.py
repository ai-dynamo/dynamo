# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stub fleets for the tests of the load gates and of throughput sizing.

``StubFleet`` drives a real ``PlannerScalingState`` (validated
``PlannerConfig``, SLA mode, load scaling only) one load tick at a time.
Only the latency estimates are replaced: each tick states the raw wish of
the per-pool sub-decision (hold, ``UP``, ``DOWN`` or a count). The gates,
``min_endpoint``, the throughput lower bound and the GPU budget are the real
code. The "host" applies an emitted decision before the next tick (zero cold
start) unless the tick says ``apply=False``.

``ThroughputFleet`` enables both loops and also replaces the perf models: a
``StubCapacity`` per pool whose capacity answer a test sets. A tick that
passes ``arrivals`` is also a throughput tick.

Import as ``dynamo.planner.tests.scaling_stubs``.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Collection, Optional, Union

from dynamo.common.forward_pass_metrics import (
    ForwardPassMetrics,
    QueuedRequestMetrics,
    ScheduledRequestMetrics,
)
from dynamo.planner.config.planner_config import PlannerConfig
from dynamo.planner.core.perf_model.ais_adapter import PlannerEngineCapacity
from dynamo.planner.core.state_machine import PlannerScalingState
from dynamo.planner.core.throughput_scaling import _PoolThroughput
from dynamo.planner.core.types import (
    EngineCapabilities,
    FpmObservations,
    ScalingDecision,
    TrafficObservation,
    WorkerCapabilities,
    WorkerCounts,
)

UP = "up"
DOWN = "down"
HOLD = "hold"
# Both pools, for ``tick(idle=ALL)``.
ALL = ("prefill", "decode")
# Tokens of one forward pass of the stub engines.
PASS_TOKENS = 8192
# Throughput interval of a ``ThroughputFleet``.
INTERVAL_S = 60.0
# Global Planner managed allocation: a hold is published as the ready count.
MANAGED: dict[str, Any] = dict(
    environment="global-planner",
    global_planner_namespace="global",
    global_planner_managed_allocation=True,
)

Wish = Union[None, str, int]


@dataclass
class Tick:
    """What one load tick saw and decided."""

    t: float
    # (prefill, decode): ready replicas the tick ran on, and the targets of
    # the emitted decision (None = no decision).
    ready: tuple[int, int]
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
            target is not None and target != ready
            for target, ready in zip(self.decision, self.ready)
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
        assert not unknown, f"not PlannerConfig fields: {sorted(unknown)}"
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
        # FPM publishers (attention-DP ranks) per worker, and the queue each
        # of them reports next to 4096 decode KV tokens in service.
        self.ranks = 1
        self.queued_prefill_tokens = 0
        self.queued_decode_kv = 0
        self._straggler: Collection[str] = ()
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

    def fpms(self, pool: str, count: int, idle: bool = False) -> dict:
        """One forward pass per worker and rank of ``pool``. An idle pool
        reports no work, except its first worker when it has a straggler."""

        def fpm(worker: int, rank: int) -> ForwardPassMetrics:
            scheduled, queued = ScheduledRequestMetrics(), QueuedRequestMetrics()
            works = not idle or (pool in self._straggler and worker == 0)
            if works:
                scheduled = ScheduledRequestMetrics(
                    num_decode_requests=4, sum_decode_kv_tokens=4096
                )
            if works and pool == "prefill" and self.queued_prefill_tokens:
                queued = QueuedRequestMetrics(
                    num_prefill_requests=1,
                    sum_prefill_tokens=self.queued_prefill_tokens,
                )
            if works and pool == "decode" and self.queued_decode_kv:
                queued = QueuedRequestMetrics(
                    num_decode_requests=1, sum_decode_kv_tokens=self.queued_decode_kv
                )
            return ForwardPassMetrics(
                worker_id=f"{pool}-{worker}",
                dp_rank=rank,
                wall_time=0.02 if works else 0.0,
                scheduled_requests=scheduled,
                queued_requests=queued,
            )

        return {
            (f"{pool}-{worker}", rank): fpm(worker, rank)
            for worker in range(count)
            for rank in range(self.ranks)
        }

    def tick(
        self,
        *,
        p: Wish = None,
        d: Wish = None,
        apply: bool = True,
        idle: Collection[str] = (),
        straggler: Collection[str] = (),
        no_fpm: Collection[str] = (),
        expected: Optional[tuple[int, int]] = None,
        pending: tuple[int, int] = (0, 0),
        flow: Optional[tuple[float, float]] = None,
    ) -> Tick:
        """Advance one tick: report the request flow of its interval (when
        given), then run the load decision with the raw wishes ``p`` and
        ``d``. ``idle`` names the pools whose engines report no work,
        ``straggler`` idle pools in which one engine still works, ``no_fpm``
        pools that report nothing."""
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
        self._straggler = straggler
        fpms = {
            pool: self.fpms(pool, count, pool in idle)
            if count and pool not in no_fpm
            else None
            for pool, count in ready.items()
        }
        decision = st.advance_load(FpmObservations(**fpms))
        diagnostics = st.diagnostics()
        tick = Tick(
            t=self.now,
            ready=(self.prefill, self.decode),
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


class StubCapacity:
    """Perf model that answers the capacity query with what a test set.
    ``rps=None`` is a model that cannot answer."""

    def __init__(self) -> None:
        self.rps: Optional[float] = None
        self.answer: dict[str, Any] = {}
        # Attention-DP ranks of one worker that an answer covers.
        self.attention_dp_size = 1

    def set(self, rps: Optional[float], **answer: Any) -> None:
        """``answer``: ``ttft_ms``, ``itl_ms`` and ``eligible`` of the estimate."""
        self.rps, self.answer = rps, answer

    def has_sufficient_data(self) -> bool:
        return True

    def has_valid_engine_limits(self) -> bool:
        return True

    def add_observations(self, fpm_stats: Any) -> None:
        pass

    def find_engine_capacity_rps(
        self, **kwargs: Any
    ) -> Optional[PlannerEngineCapacity]:
        if self.rps is None:
            return None
        answer = {"ttft_ms": None, "itl_ms": None, "eligible": True, **self.answer}
        return PlannerEngineCapacity(rps=self.rps, **answer)


class ThroughputFleet(StubFleet):
    """``StubFleet`` with both loops enabled (60 s throughput interval,
    ``load_predictor="constant"``: the predicted demand is the observed one).

    A tick that states no wish for a pool gets what the real latency
    sub-decision starts with: one replica less for a pool whose engines are
    all idle, a hold otherwise. The aggregated model is ``models["decode"]``.
    """

    def __init__(
        self, mode: str, prefill: int = 0, decode: int = 0, **config: Any
    ) -> None:
        settings: dict[str, Any] = dict(
            enable_throughput_scaling=True,
            throughput_adjustment_interval_seconds=int(INTERVAL_S),
            max_throughput_scaling_replicas=64,
            load_predictor="constant",
        )
        settings.update(config)
        super().__init__(mode, prefill, decode, **settings)
        st = self.st
        self.models = {"prefill": StubCapacity(), "decode": StubCapacity()}
        if mode == "agg":
            st._agg_regression = self.models["decode"]  # type: ignore[assignment]
        else:
            st._prefill_regression = self.models["prefill"]  # type: ignore[assignment]
            st._decode_regression = self.models["decode"]  # type: ignore[assignment]
        self.throughput_reason: Optional[str] = None
        # Of the current tick: the raw wishes and (arrivals, isl, osl) of a
        # throughput interval that ends with it.
        self._raw_wish: dict[str, Wish] = {"prefill": None, "decode": None}
        self._traffic: Optional[tuple[float, float, float]] = None
        st._prefill_load_decision = lambda stats, n: self._raw("prefill", stats, n)  # type: ignore[method-assign]
        st._decode_load_decision = lambda stats, n: self._raw("decode", stats, n)  # type: ignore[method-assign]
        # The aggregated pool's two latency checks both state the decode wish.
        st._agg_prefill_scaling = lambda stats, n, _: self._raw("decode", stats, n)  # type: ignore[method-assign]
        st._agg_decode_scaling = st._decode_load_decision  # type: ignore[method-assign]
        advance_load = st.advance_load

        def advance(obs: FpmObservations) -> Optional[ScalingDecision]:
            # The FPMs are fed before the decisions, and the throughput
            # decision runs first, once per builtin consumer.
            st.observe_fpm(obs)
            if self._traffic is not None:
                for _ in range(2):
                    self.throughput_decision(*self._traffic)
                self.throughput_reason = st.diagnostics().throughput_decision_reason
            return advance_load(obs)

        st.advance_load = advance  # type: ignore[method-assign]

    def throughput_decision(
        self, arrivals: float, isl: float = 1000.0, osl: float = 100.0
    ) -> Optional[ScalingDecision]:
        """Decision of a throughput tick for ``arrivals`` requests."""
        return self.st.advance_throughput_from_prediction(
            TrafficObservation(
                duration_s=INTERVAL_S, num_req=arrivals, isl=isl, osl=osl
            ),
            predicted_num_req=arrivals,
            predicted_isl=isl,
            predicted_osl=osl,
            predicted_kv_hit_rate=None,
        )

    def _raw(self, pool: Any, fpm_stats: Any, num_workers: int) -> Optional[int]:
        """The stubbed latency sub-decision of ``pool``."""
        wish = self._raw_wish[pool]
        if wish is None:
            return self.st._idle_sla_target(fpm_stats, num_workers, pool)
        if wish == HOLD:
            return None
        if wish in (UP, DOWN):
            return num_workers + (1 if wish == UP else -1)
        assert isinstance(wish, int)
        return wish

    def tick(  # type: ignore[override]
        self,
        *,
        arrivals: Optional[float] = None,
        isl: float = 1000.0,
        osl: float = 100.0,
        p: Wish = None,
        d: Wish = None,
        **kw: Any,
    ) -> Tick:
        """One load tick; with ``arrivals`` (requests of the throughput
        interval that ends now) also a throughput tick. The other arguments
        are ``StubFleet.tick``'s."""
        self._raw_wish = {"prefill": p, "decode": d}
        self._traffic = None if arrivals is None else (arrivals, isl, osl)
        return super().tick(**kw)

    def interval(self, arrivals: float, **kw: Any) -> list[Tick]:
        """Load ticks for one throughput interval; the last one is the
        throughput tick, for ``arrivals`` requests in the interval."""
        ticks = self.run(INTERVAL_S - self.tick_s, **kw)
        ticks.append(self.tick(arrivals=arrivals, **kw))
        return ticks

    def pool(self, pool: str = "decode") -> _PoolThroughput:
        return self.st._throughput_pools[pool]

    @property
    def floors(self) -> tuple[int, int]:
        """Stored throughput lower bounds ``(prefill, decode)``."""
        return (self.st._throughput_lower_bound_p, self.st._throughput_lower_bound_d)

    @property
    def targets(self) -> tuple[Optional[int], Optional[int]]:
        """Scale-down targets ``(prefill, decode)``."""
        return (self.pool("prefill").target, self.pool("decode").target)


def rps(value: float) -> float:
    """Arrivals of one throughput interval at ``value`` requests per second."""
    return value * INTERVAL_S
