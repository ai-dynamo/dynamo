# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stub fleet for the tests of throughput scaling next to load scaling.

``ThroughputFleet`` is the ``StubFleet`` of the load-gate tests (a real
``PlannerScalingState``, SLA mode, one load tick at a time) with both loops
enabled. Two things are replaced, everything else is the real code:

- the latency sub-decision of a pool: a tick states its raw wish (``UP``,
  ``DOWN``, ``HOLD`` or a count). A tick that states none gets what the real
  sub-decision starts with: one replica less for a pool whose engines are
  all idle, a hold otherwise;
- the perf models: a ``StubCapacity`` per pool whose capacity answer a test
  sets (``fleet.models``; the aggregated model is ``fleet.models["decode"]``).

The FPMs of a tick are fed to the state before its decisions, as the engine
adapter does. A tick that passes ``arrivals`` is also a throughput tick: like
the builtin plugins, the throughput decision runs first (twice, once per
builtin consumer) and the load decision reads its result. The predicted
demand is the observed one (``load_predictor="constant"``).

The engines of a pool report work unless the tick names the pool in
``idle``; ``straggler`` names idle pools in which one engine still works,
``no_fpm`` pools that report nothing.
"""

from __future__ import annotations

from typing import Any, Collection, Optional

from dynamo.common.forward_pass_metrics import (
    ForwardPassMetrics,
    ScheduledRequestMetrics,
)
from dynamo.planner.core.perf_model.ais_adapter import PlannerEngineCapacity
from dynamo.planner.core.throughput_scaling import PoolThroughput
from dynamo.planner.core.types import (
    FpmObservations,
    ScalingDecision,
    TrafficObservation,
)
from dynamo.planner.tests.load_gate_stubs import DOWN, UP, StubFleet, Tick, Wish

__all__ = ["ALL", "DOWN", "HOLD", "INTERVAL_S", "UP", "StubCapacity", "ThroughputFleet"]

HOLD = "hold"
# Both pools, for ``tick(idle=ALL)``.
ALL = ("prefill", "decode")
INTERVAL_S = 60.0


class StubCapacity:
    """Perf model that answers the capacity query with what a test set.

    ``rps=None`` is a model that cannot answer.
    """

    def __init__(self) -> None:
        self.rps: Optional[float] = None
        self.ttft_ms: Optional[float] = None
        self.itl_ms: Optional[float] = None
        self.eligible = True

    def set(
        self,
        rps: Optional[float],
        *,
        ttft_ms: Optional[float] = None,
        itl_ms: Optional[float] = None,
        eligible: bool = True,
    ) -> None:
        self.rps, self.ttft_ms, self.itl_ms = rps, ttft_ms, itl_ms
        self.eligible = eligible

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
        return PlannerEngineCapacity(
            rps=self.rps,
            ttft_ms=self.ttft_ms,
            itl_ms=self.itl_ms,
            eligible=self.eligible,
        )


class ThroughputFleet(StubFleet):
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
        # Of the current tick: the raw wishes, the pools with a straggler and
        # (arrivals, isl, osl) of a throughput interval that ends with it.
        self._raw_wish: dict[str, Wish] = {"prefill": None, "decode": None}
        self._straggler: Collection[str] = ()
        self._traffic: Optional[tuple[float, float, float]] = None
        st._prefill_load_decision = lambda stats, n: self._raw("prefill", stats, n)  # type: ignore[method-assign]
        st._decode_load_decision = lambda stats, n: self._raw("decode", stats, n)  # type: ignore[method-assign]
        # The aggregated pool's two latency checks both state the decode wish.
        st._agg_prefill_scaling = lambda stats, n, _: self._raw("decode", stats, n)  # type: ignore[method-assign]
        st._agg_decode_scaling = st._decode_load_decision  # type: ignore[method-assign]
        advance_load = st.advance_load

        def advance(obs: FpmObservations) -> Optional[ScalingDecision]:
            st.observe_fpm(obs)
            if self._traffic is not None:
                arrivals, isl, osl = self._traffic
                traffic = TrafficObservation(
                    duration_s=INTERVAL_S, num_req=arrivals, isl=isl, osl=osl
                )
                for _ in range(2):
                    st.advance_throughput_from_prediction(
                        traffic,
                        predicted_num_req=arrivals,
                        predicted_isl=isl,
                        predicted_osl=osl,
                        predicted_kv_hit_rate=None,
                    )
                self.throughput_reason = st.diagnostics().throughput_decision_reason
            return advance_load(obs)

        st.advance_load = advance  # type: ignore[method-assign]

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

    def _fpms(self, pool: str, count: int, idle: bool) -> dict:
        busy = ScheduledRequestMetrics(num_decode_requests=4, sum_decode_kv_tokens=4096)

        def fpm(worker: int) -> ForwardPassMetrics:
            works = not idle or (pool in self._straggler and worker == 0)
            return ForwardPassMetrics(
                worker_id=f"{pool}-{worker}",
                dp_rank=0,
                wall_time=0.02 if works else 0.0,
                scheduled_requests=busy if works else ScheduledRequestMetrics(),
            )

        return {(f"{pool}-{worker}", 0): fpm(worker) for worker in range(count)}

    def tick(  # type: ignore[override]
        self,
        *,
        arrivals: Optional[float] = None,
        isl: float = 1000.0,
        osl: float = 100.0,
        p: Wish = None,
        d: Wish = None,
        straggler: Collection[str] = (),
        **kw: Any,
    ) -> Tick:
        """One load tick with the raw wishes ``p`` and ``d``; with
        ``arrivals`` (requests of the throughput interval that ends now) also
        a throughput tick. The other arguments are ``StubFleet.tick``'s."""
        self._raw_wish = {"prefill": p, "decode": d}
        self._straggler = straggler
        self._traffic = None if arrivals is None else (arrivals, isl, osl)
        return super().tick(**kw)

    def interval(self, arrivals: float, **kw: Any) -> list[Tick]:
        """Load ticks for one throughput interval; the last one is the
        throughput tick, for ``arrivals`` requests in the interval."""
        ticks = self.run(INTERVAL_S - self.tick_s, **kw)
        ticks.append(self.tick(arrivals=arrivals, **kw))
        return ticks

    def pool(self, pool: str = "decode") -> PoolThroughput:
        return self.st._throughput_pools[pool]

    @property
    def floors(self) -> tuple[int, int]:
        """Stored throughput lower bounds ``(prefill, decode)``."""
        return (self.st._throughput_lower_bound_p, self.st._throughput_lower_bound_d)

    @property
    def targets(self) -> tuple[Optional[int], Optional[int]]:
        """Scale-down targets ``(prefill, decode)``."""
        return (self.pool("prefill").target, self.pool("decode").target)
