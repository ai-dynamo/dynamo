# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared builtin planner state and algorithm helpers.

``PlannerScalingState`` owns perf models, worker inventory, throughput floors,
runtime metadata, and the load/throughput scaling calculations used by the
builtin plugin bundle.

This module contains **zero I/O** -- no runtime, connector, subscriber, asyncio,
or Prometheus dependencies.  All external interaction is done by the adapter
layer, which feeds observations into the plugin pipeline and applies decisions
out.

Load-based scaling logic lives in ``load_scaling.py``.
Throughput-based scaling logic lives in ``throughput_scaling.py``.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from typing import TYPE_CHECKING, Literal, Optional

from dynamo.planner.config.planner_config import PlannerConfig, resolve_min_endpoint
from dynamo.planner.core.budget import (
    fit_directional_budget_pair,
    guard_disagg_scaling_budget,
    guard_single_scaling_budget,
    proportional_clamp_pair,
    proportional_clamp_single,
)
from dynamo.planner.core.burst_scaling import BurstScalingMixin
from dynamo.planner.core.load_scaling import EmittedLoadChange, LoadScalingMixin
from dynamo.planner.core.perf_model import PlannerEnginePerfModel
from dynamo.planner.core.request_flow import RequestFlowTracker
from dynamo.planner.core.throughput_scaling import (
    PoolThroughput,
    ThroughputScalingMixin,
)
from dynamo.planner.core.types import (
    FpmObservations,
    ScalingDecision,
    TickDiagnostics,
    TrafficObservation,
    WorkerCapabilities,
    WorkerCounts,
)

if TYPE_CHECKING:
    from dynamo.common.forward_pass_metrics import ForwardPassMetrics
    from dynamo.planner.core.live_signals import LiveSignals

logger = logging.getLogger(__name__)


class _Unset:
    """Sentinel distinguishing an omitted argument from explicit ``None``."""


_UNSET = _Unset()


def normalize_speculative_accept_length(
    accept_length: Optional[float],
    capabilities: WorkerCapabilities,
    config: PlannerConfig,
) -> float:
    """Clamp a speculative accept length to ``[1.0, nextn + 1]``.

    The decode capability's ``speculative_nextn`` takes precedence over the
    config fallback. Returns ``1.0`` when speculation is off or the value is
    missing or not finite.
    """
    d_caps = capabilities.decode
    if d_caps and d_caps.speculative_nextn and d_caps.speculative_nextn > 0:
        nextn = d_caps.speculative_nextn
    else:
        nextn = max(0, int(config.speculative_nextn))
    if nextn <= 0:
        return 1.0
    if accept_length is None or not math.isfinite(accept_length):
        return 1.0
    return min(max(float(accept_length), 1.0), float(nextn + 1))


class PlannerScalingState(BurstScalingMixin, LoadScalingMixin, ThroughputScalingMixin):
    """Shared in-memory scaling state for all planner modes.

    Owns perf models, throughput lower bounds, worker inventory,
    last-value runtime metadata, and all scaling decision logic. It
    deliberately has no runtime dependencies. Load prediction state
    lives in the builtin PREDICT plugin and is passed in explicitly.

    Builtin orchestrator plugins use this class directly as their private
    shared core while the remaining cross-plugin state is being split into
    explicit pipeline artifacts.
    """

    def __init__(
        self,
        config: PlannerConfig,
        capabilities: Optional[WorkerCapabilities] = None,
    ) -> None:
        self._config = config
        self._capabilities = capabilities or WorkerCapabilities()

        self._is_agg = config.mode == "agg"
        self._has_prefill = config.mode in ("disagg", "prefill")
        self._has_decode = config.mode in ("disagg", "decode", "agg")
        self._is_easy = config.optimization_target != "sla"
        # The frontend's Prometheus series for the burst_scaling options
        # (core/live_signals.py). The host attaches and feeds it; None while
        # no option needs it.
        self.live_signals: Optional[LiveSignals] = None
        self._burst_init()

        # Easy mode uses static thresholds -- no perf models needed.
        if not self._is_easy:
            if self._is_agg:
                self._agg_regression = PlannerEnginePerfModel(
                    worker_type="aggregated",
                    config=config,
                    capabilities=self._capabilities.decode,
                )
            else:
                if self._has_prefill:
                    self._prefill_regression = PlannerEnginePerfModel(
                        worker_type="prefill",
                        config=config,
                        capabilities=self._capabilities.prefill,
                    )
                if self._has_decode:
                    self._decode_regression = PlannerEnginePerfModel(
                        worker_type="decode",
                        config=config,
                        capabilities=self._capabilities.decode,
                    )
        self._num_p_workers: int = 0
        self._num_d_workers: int = 0
        self._expected_num_p: Optional[int] = None
        self._expected_num_d: Optional[int] = None
        self._prefill_scaling_in_progress: bool = False
        self._decode_scaling_in_progress: bool = False
        self._pending_num_p = 0
        self._pending_num_d = 0

        self._throughput_lower_bound_p: int = 1
        self._throughput_lower_bound_d: int = 1
        # Per-pool throughput state (see PoolThroughput).
        self._throughput_pools: dict[str, PoolThroughput] = {
            "prefill": PoolThroughput(),
            "decode": PoolThroughput(),
        }
        # Feedforward: (planner time, demand rps) of earlier throughput ticks
        # and the decode residence time of the last one.
        self._demand_history: deque[tuple[float, float]] = deque()
        self._decode_residence_s: Optional[float] = None
        # Feedforward: planner time of the last throughput tick that sized.
        self._throughput_sized_at: Optional[float] = None
        # Feedforward, per load tick: the pools the scale-down target stepped.
        self._throughput_down_pools: set[str] = set()
        # FPMs of the current load tick (engines busy or idle).
        self._load_fpm_observations = FpmObservations()

        # Most recent observed KV hit rate from the router. Runtime metadata like
        # this is intentionally last-value only, not fed through the traffic load
        # predictor. ``None`` means "no observation yet" -> no discount.
        self._last_kv_hit_rate: Optional[float] = None
        # Most recent speculative decode accept length. This uses last-value
        # semantics as runtime metadata; FPM observations remain raw per-forward
        # data and cold start/no observation falls back to 1.0.
        self._last_accept_length: float = 1.0

        # Load-scaling gates. The adapter supplies the planner clock (of the
        # current and of the first tick); nothing here reads wall-clock time.
        self._clock_now_s: Optional[float] = None
        self._clock_start_s: Optional[float] = None
        self._request_flow = RequestFlowTracker()
        self._request_flow_warned: bool = False
        # Planner time until which the cooldown holds each pool.
        self._load_cooldown_until_s: dict[str, float] = {
            "prefill": float("-inf"),
            "decode": float("-inf"),
        }
        # Last committed load-scaling direction (+1 scale-up, -1 scale-down,
        # 0 none) and planner time of that change, per pool, for reversal
        # hysteresis.
        self._load_last_direction: dict[str, int] = {"prefill": 0, "decode": 0}
        self._load_last_direction_s: dict[str, float] = {
            "prefill": float("-inf"),
            "decode": float("-inf"),
        }
        self._load_down_streak: dict[str, int] = {"prefill": 0, "decode": 0}
        # Pools the gates evaluated on the current load tick; the others
        # lose their scale-down streak (``_after_load_decision``).
        self._load_gate_pools: set[str] = set()
        # The last emitted load change (``_reconcile_dropped_load_change``).
        self._load_emitted_from: Optional[EmittedLoadChange] = None
        # Planner time of the last emitted load-driven scale-down per pool.
        self._last_scale_down_s: dict[str, float] = {
            "prefill": float("-inf"),
            "decode": float("-inf"),
        }
        # Current load tick's fresh KV hit rate for the prefill cold-wave veto
        # (distinct from ``_last_kv_hit_rate``, which SLA prediction retains).
        self._current_load_kv_hit_rate: Optional[float] = None

        # Diagnostics scratch fields populated by mixins and read by adapters.
        self._diag_estimated_ttft_ms: Optional[float] = None
        self._diag_estimated_itl_ms: Optional[float] = None
        self._diag_predicted_num_req: Optional[float] = None
        self._diag_predicted_isl: Optional[float] = None
        self._diag_predicted_osl: Optional[float] = None
        self._diag_predicted_kv_hit_rate: Optional[float] = None
        self._diag_engine_rps_prefill: Optional[float] = None
        self._diag_engine_rps_decode: Optional[float] = None
        self._diag_load_reason: Optional[str] = None
        self._diag_throughput_reason: Optional[str] = None
        self._diag_load_reason_prefill: Optional[str] = None
        self._diag_load_reason_decode: Optional[str] = None
        self._diag_throughput_reason_prefill: Optional[str] = None
        self._diag_throughput_reason_decode: Optional[str] = None
        self._diag_load_metadata_available: dict[str, bool] = {}
        self._diag_throughput_metadata_available: dict[str, bool] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update_capabilities(self, capabilities: WorkerCapabilities) -> None:
        """Replace the current worker capabilities."""
        self._capabilities = capabilities
        self._last_accept_length = normalize_speculative_accept_length(
            self._last_accept_length, self._capabilities, self._config
        )
        if self._is_easy:
            return
        if self._is_agg and hasattr(self, "_agg_regression"):
            self._agg_regression.update_capabilities(self._capabilities.decode)
        if (
            self._has_prefill
            and not self._is_agg
            and hasattr(self, "_prefill_regression")
        ):
            self._prefill_regression.update_capabilities(self._capabilities.prefill)
        if (
            self._has_decode
            and not self._is_agg
            and hasattr(self, "_decode_regression")
        ):
            self._decode_regression.update_capabilities(self._capabilities.decode)

    def load_benchmark_fpms(
        self,
        prefill_fpms: Optional[list[ForwardPassMetrics]] = None,
        decode_fpms: Optional[list[ForwardPassMetrics]] = None,
        agg_fpms: Optional[list[ForwardPassMetrics]] = None,
    ) -> None:
        if self._is_easy:
            logger.debug("Skipping benchmark FPM loading in easy mode")
            return
        if agg_fpms and self._is_agg:
            self._agg_regression.load_benchmark_fpms(agg_fpms)
            logger.info(f"Bootstrapped agg perf model with {len(agg_fpms)} FPMs")
        if prefill_fpms and self._has_prefill and not self._is_agg:
            self._prefill_regression.load_benchmark_fpms(prefill_fpms)
            logger.info(
                f"Bootstrapped prefill perf model with {len(prefill_fpms)} FPMs"
            )
        if decode_fpms and self._has_decode and not self._is_agg:
            self._decode_regression.load_benchmark_fpms(decode_fpms)
            logger.info(f"Bootstrapped decode perf model with {len(decode_fpms)} FPMs")

    def begin_tick(self) -> None:
        """Reset per-tick diagnostics before builtin plugins run."""
        self._reset_diag()

    def reset_throughput_lower_bounds(self) -> None:
        """Forget what the last throughput ticks left for load scaling.

        For a planner whose throughput scaling turns off at runtime: load
        scaling would otherwise stay floored at a target nothing updates.
        The feedforward state goes with the bounds.
        """
        self._throughput_lower_bound_p = 1
        self._throughput_lower_bound_d = 1
        for pool in self._throughput_pools.values():
            pool.sizing_rps = None
            pool.demand_rose = False
            pool.target = None
            pool.target_at = None
            pool.load_up_at = None
        self._demand_history.clear()
        self._decode_residence_s = None
        self._throughput_sized_at = None

    def reset_load_gates(self) -> None:
        """Forget the state of the load gates, for a planner whose load
        scaling turns on at runtime: it describes the load ticks before it
        went off. The grace of the "no request flow" warning counts from here."""
        self._load_cooldown_until_s = {
            "prefill": float("-inf"),
            "decode": float("-inf"),
        }
        self._load_last_direction = {"prefill": 0, "decode": 0}
        self._load_last_direction_s = {
            "prefill": float("-inf"),
            "decode": float("-inf"),
        }
        self._load_down_streak = {"prefill": 0, "decode": 0}
        self._load_emitted_from = None
        self._last_scale_down_s = {"prefill": float("-inf"), "decode": float("-inf")}
        self._current_load_kv_hit_rate = None
        self._request_flow = RequestFlowTracker()
        self._clock_start_s = self._clock_now_s

    def observe_clock(self, now_s: float) -> None:
        """Set the planner clock of the current tick (simulated time in replay)."""
        if self._clock_start_s is None:
            self._clock_start_s = now_s
        self._clock_now_s = now_s

    def observe_request_flow(
        self, now_s: float, duration_s: float, arrivals: float, completions: float
    ) -> None:
        """Feed the requests that arrived and completed in the interval of
        ``duration_s`` ending at ``now_s``."""
        self._request_flow.observe(now_s, duration_s, arrivals, completions)

    def observe_request_duration(self, duration_s: float, count: float) -> None:
        """Feed the mean duration of ``count`` requests that just completed."""
        self._request_flow.observe_duration(duration_s, count)

    def recent_request_flow(self) -> Optional[tuple[float, float]]:
        """``(arrivals, completions)`` over the request-flow window; None
        when unknown."""
        if self._clock_now_s is None:
            return None
        return self._request_flow.flow(self._clock_now_s)

    def observe_worker_counts(self, counts: WorkerCounts) -> None:
        self._update_inventory(counts)

    def observe_fpm(self, obs: FpmObservations) -> None:
        if self._is_easy:
            return
        self._observe_fpm(obs)

    def observe_runtime_metadata(
        self,
        *,
        kv_hit_rate: Optional[float] = None,
        accept_length: Optional[float] = None,
    ) -> None:
        """Update last-value runtime metadata without touching prediction history."""
        if kv_hit_rate is not None and not math.isnan(kv_hit_rate):
            self._last_kv_hit_rate = kv_hit_rate
        self._observe_accept_length(accept_length)

    def install_regressions(
        self,
        *,
        prefill: Optional[PlannerEnginePerfModel] = None,
        decode: Optional[PlannerEnginePerfModel] = None,
        agg: Optional[PlannerEnginePerfModel] = None,
    ) -> None:
        if prefill is not None:
            self._prefill_regression = prefill
        if decode is not None:
            self._decode_regression = decode
        if agg is not None:
            self._agg_regression = agg

    def advance_load(
        self,
        obs: FpmObservations,
        *,
        predicted_kv_hit_rate: Optional[float] = None,
        predicted_accept_length: Optional[float] = None,
        observed_kv_hit_rate: Optional[float] | _Unset = _UNSET,
    ) -> Optional[ScalingDecision]:
        self.observe_runtime_metadata(
            kv_hit_rate=predicted_kv_hit_rate,
            accept_length=predicted_accept_length,
        )
        self._current_load_kv_hit_rate = (
            predicted_kv_hit_rate
            if isinstance(observed_kv_hit_rate, _Unset)
            else observed_kv_hit_rate
        )
        self._reconcile_dropped_load_change()
        self._load_gate_pools = set()
        self._throughput_down_pools = set()
        self._load_fpm_observations = obs
        self._expire_feedforward()
        decision = self._advance_load(obs)
        if decision is not None and (self._pending_num_p or self._pending_num_d):
            decision.num_prefill = self._startup_reduction(
                decision.num_prefill, self._num_p_workers, self._pending_num_p
            )
            decision.num_decode = self._startup_reduction(
                decision.num_decode, self._num_d_workers, self._pending_num_d
            )
            if decision.num_prefill is None and decision.num_decode is None:
                decision = None
        self._after_load_decision(decision)
        self._burst_settle_scale_ups(decision)
        return decision

    def _reconcile_dropped_load_change(self) -> None:
        """Give the cooldown back to the pools of the last change when the
        host applied none of it (e.g. a scale-up deferred for draining
        replicas); a partly applied change keeps it. Under Global Planner
        managed allocation the gate state of before a reduction comes back
        too, so a held tick does not withdraw a reduction that is not
        granted yet."""
        emitted_from = self._load_emitted_from
        self._load_emitted_from = None
        if emitted_from is None:
            return
        if emitted_from.startup_reduction_totals is not None:
            totals_now = {
                "prefill": self._num_p_workers + self._pending_num_p,
                "decode": self._num_d_workers + self._pending_num_d,
            }
            expected_now = {
                "prefill": self._expected_num_p,
                "decode": self._expected_num_d,
            }
            for pool, before_total in emitted_from.startup_reduction_totals.items():
                if totals_now[pool] < before_total:
                    return
                expected = expected_now[pool]
                if expected is not None and expected < before_total:
                    return
            if emitted_from.last_direction is not None:
                self._load_last_direction = emitted_from.last_direction
            if emitted_from.last_direction_s is not None:
                self._load_last_direction_s = emitted_from.last_direction_s
            return
        if (self._num_p_workers, self._num_d_workers) != (
            emitted_from.ready_prefill,
            emitted_from.ready_decode,
        ):
            return
        if (
            self._scaling_in_progress("prefill")
            or self._scaling_in_progress("decode")
            or self._pending_num_p
            or self._pending_num_d
        ):
            # Still rolling out: the change was accepted.
            return
        if emitted_from.cooldown_until_s is not None:
            self._load_cooldown_until_s = emitted_from.cooldown_until_s
        if emitted_from.last_direction is not None:
            self._load_last_direction = emitted_from.last_direction
        if emitted_from.last_direction_s is not None:
            self._load_last_direction_s = emitted_from.last_direction_s
        if emitted_from.down_streak is not None:
            self._load_down_streak = emitted_from.down_streak
        if emitted_from.last_scale_down_s is not None:
            self._last_scale_down_s = emitted_from.last_scale_down_s

    @staticmethod
    def _startup_reduction(
        target: Optional[int], ready: int, pending: int
    ) -> Optional[int]:
        # Never turn a scale-up recommendation into a cancellation. Ready-equal
        # targets are meaningful only when there are pending replicas to cancel.
        if target is None or target > ready or target >= ready + pending:
            return None
        return target

    def _startup_disagg_decision(
        self,
        num_p: Optional[int],
        num_d: Optional[int],
        *,
        source: Literal["load", "throughput"],
    ) -> Optional[ScalingDecision]:
        """Budget startup reductions against the unchanged peer's desired count.

        Serving counts remain the input to load/consolidation prediction. Only
        allocation accounting includes pending replicas, and an omitted or up
        recommendation preserves that role's entire allocation.
        """
        targets = (
            self._startup_reduction(num_p, self._num_p_workers, self._pending_num_p),
            self._startup_reduction(num_d, self._num_d_workers, self._pending_num_d),
        )
        if targets == (None, None):
            return None
        p_gpu, d_gpu = self._resolve_disagg_gpu_costs()
        if p_gpu is not None and d_gpu is not None:
            # Adjustable roles may retain their serving replicas to respect the
            # floor; fixed peers retain both serving and pending replicas.
            current_p = self._num_p_workers + (
                self._pending_num_p if targets[0] is None else 0
            )
            current_d = self._num_d_workers + (
                self._pending_num_d if targets[1] is None else 0
            )
            fitted_p, fitted_d = fit_directional_budget_pair(
                current_p,
                current_d,
                targets[0] if targets[0] is not None else current_p,
                targets[1] if targets[1] is not None else current_d,
                p_gpu,
                d_gpu,
                self._config.min_gpu_budget,
                # Reductions cannot need a larger ceiling. The final startup
                # projection checks the hard ceiling and power budget against
                # the actual applied pair; using a floor-only fit here keeps
                # its strict floor (no integer-step tolerance) intact.
                -1,
                self._min_endpoint_for("prefill"),
                self._min_endpoint_for("decode"),
            )
            targets = (
                self._startup_reduction(
                    fitted_p, self._num_p_workers, self._pending_num_p
                )
                if targets[0] is not None
                else None,
                self._startup_reduction(
                    fitted_d, self._num_d_workers, self._pending_num_d
                )
                if targets[1] is not None
                else None,
            )
        if targets == (None, None):
            return None
        if source == "load":
            self._diag_load_reason = "scale_down"
        else:
            self._diag_throughput_reason = "scale"
        return ScalingDecision(num_prefill=targets[0], num_decode=targets[1])

    def advance_throughput_from_prediction(
        self,
        traffic: TrafficObservation,
        *,
        predicted_num_req: Optional[float],
        predicted_isl: Optional[float],
        predicted_osl: Optional[float],
        predicted_kv_hit_rate: Optional[float],
        predicted_accept_length: Optional[float] = None,
    ) -> Optional[ScalingDecision]:
        """Run the throughput decision using PREDICT-stage output.

        The PREDICT plugin owns load prediction history. This method consumes
        only explicit prediction output so PROPOSE never re-runs prediction or
        depends on hidden predictor state.
        """
        self._burst_observe_shape(predicted_isl, predicted_osl, predicted_kv_hit_rate)
        if not self._config.enable_throughput_scaling:
            self._diag_throughput_reason = "disabled"
            return None

        if predicted_num_req is None or predicted_isl is None or predicted_osl is None:
            self._reset_feedforward()
            return None

        self._diag_predicted_num_req = predicted_num_req
        self._diag_predicted_isl = predicted_isl
        self._diag_predicted_osl = predicted_osl
        self._diag_predicted_kv_hit_rate = predicted_kv_hit_rate
        self.observe_runtime_metadata(
            kv_hit_rate=predicted_kv_hit_rate,
            accept_length=predicted_accept_length,
        )

        if traffic.duration_s <= 0:
            logger.warning("Traffic observation has non-positive duration, skipping")
            self._diag_throughput_reason = "no_traffic_data"
            self._reset_feedforward()
            return None

        demand_rps = predicted_num_req / traffic.duration_s
        # burst_scaling.throughput: calibrate the utilization from observed
        # misses, then size for the recent arrival peak.
        self._burst_feedback_update()
        demand_rps = self._burst_demand(demand_rps)
        self._observe_throughput_interval(demand_rps, predicted_osl)
        mode = self._config.mode
        if mode == "agg":
            return self._throughput_agg(
                demand_rps, predicted_isl, predicted_osl, predicted_kv_hit_rate
            )
        if mode == "disagg":
            return self._throughput_disagg(
                demand_rps, predicted_isl, predicted_osl, predicted_kv_hit_rate
            )
        return self._throughput_single(
            demand_rps,
            predicted_isl,
            predicted_osl,
            mode,
            predicted_kv_hit_rate,
        )

    def diagnostics(self) -> TickDiagnostics:
        return self._build_diagnostics()

    def _reset_diag(self) -> None:
        self._diag_estimated_ttft_ms = None
        self._diag_estimated_itl_ms = None
        self._diag_predicted_num_req = None
        self._diag_predicted_isl = None
        self._diag_predicted_osl = None
        self._diag_predicted_kv_hit_rate = None
        self._diag_engine_rps_prefill = None
        self._diag_engine_rps_decode = None
        self._diag_load_reason = None
        self._diag_throughput_reason = None
        self._diag_load_reason_prefill = None
        self._diag_load_reason_decode = None
        self._diag_throughput_reason_prefill = None
        self._diag_throughput_reason_decode = None
        self._diag_load_metadata_available = {}
        self._diag_throughput_metadata_available = {}

    def _build_diagnostics(self) -> TickDiagnostics:
        return TickDiagnostics(
            estimated_ttft_ms=self._diag_estimated_ttft_ms,
            estimated_itl_ms=self._diag_estimated_itl_ms,
            predicted_num_req=self._diag_predicted_num_req,
            predicted_isl=self._diag_predicted_isl,
            predicted_osl=self._diag_predicted_osl,
            predicted_kv_hit_rate=self._diag_predicted_kv_hit_rate,
            engine_rps_prefill=self._diag_engine_rps_prefill,
            engine_rps_decode=self._diag_engine_rps_decode,
            throughput_lower_bound_prefill=self._throughput_lower_bound_p,
            throughput_lower_bound_decode=self._throughput_lower_bound_d,
            load_decision_reason=self._diag_load_reason,
            throughput_decision_reason=self._diag_throughput_reason,
            load_decision_reason_prefill=self._diag_load_reason_prefill,
            load_decision_reason_decode=self._diag_load_reason_decode,
            throughput_decision_reason_prefill=self._diag_throughput_reason_prefill,
            throughput_decision_reason_decode=self._diag_throughput_reason_decode,
            load_metadata_available=dict(self._diag_load_metadata_available),
            throughput_metadata_available=dict(
                self._diag_throughput_metadata_available
            ),
        )

    # ------------------------------------------------------------------
    # Inventory
    # ------------------------------------------------------------------

    def _update_inventory(self, counts: WorkerCounts) -> None:
        if counts.ready_num_prefill is not None:
            self._num_p_workers = counts.ready_num_prefill
        if counts.ready_num_decode is not None:
            self._num_d_workers = counts.ready_num_decode
        self._expected_num_p = counts.expected_num_prefill
        self._expected_num_d = counts.expected_num_decode
        self._prefill_scaling_in_progress = counts.prefill_scaling_in_progress
        self._decode_scaling_in_progress = counts.decode_scaling_in_progress
        self._pending_num_p = counts.pending_num_prefill
        self._pending_num_d = counts.pending_num_decode
        self._burst_observe_inventory()

    def _pending_startup(self, component: str) -> int:
        return self._pending_num_p if component == "prefill" else self._pending_num_d

    def _load_scaling_blocked(self, component: str) -> bool:
        # Startup inventory is only supplied after deployment-wide drain and
        # rollout checks. Decisions are still bounded to reductions below.
        return self._scaling_in_progress(component) and not (
            self._pending_num_p or self._pending_num_d
        )

    def _scaling_in_progress(self, component: str) -> bool:
        if component == "prefill":
            return self._prefill_scaling_in_progress or (
                self._expected_num_p is not None
                and self._expected_num_p != self._num_p_workers
            )
        return self._decode_scaling_in_progress or (
            self._expected_num_d is not None
            and self._expected_num_d != self._num_d_workers
        )

    # ------------------------------------------------------------------
    # FPM / traffic observation
    # ------------------------------------------------------------------

    def _observe_fpm(self, obs: FpmObservations) -> None:
        if self._is_agg:
            if obs.decode:
                self._agg_regression.add_observations(obs.decode)
                logger.info(f"FPM load stats: {len(obs.decode)} agg engines observed")
            return

        if obs.prefill and self._has_prefill:
            self._prefill_regression.add_observations(obs.prefill)
            logger.info(f"FPM load stats: {len(obs.prefill)} prefill engines observed")
        if obs.decode and self._has_decode:
            self._decode_regression.add_observations(obs.decode)
            logger.info(f"FPM load stats: {len(obs.decode)} decode engines observed")

    def _observe_accept_length(self, accept_length: Optional[float]) -> None:
        """Keep the normalized observation, ignoring missing or non-finite values."""
        if accept_length is None or not math.isfinite(accept_length):
            return
        self._last_accept_length = normalize_speculative_accept_length(
            accept_length, self._capabilities, self._config
        )

    def _current_decode_accept_length(self) -> float:
        """Return the stored accept length within the current speculation bounds."""
        return normalize_speculative_accept_length(
            self._last_accept_length, self._capabilities, self._config
        )

    # ------------------------------------------------------------------
    # Budget
    # ------------------------------------------------------------------

    def _resolve_disagg_gpu_costs(self) -> tuple[Optional[int], Optional[int]]:
        """Resolve per-replica GPU costs for prefill and decode."""
        p_gpu = (
            self._capabilities.prefill.resolved_gpu_cost_per_replica
            if self._capabilities.prefill is not None
            else None
        )
        d_gpu = (
            self._capabilities.decode.resolved_gpu_cost_per_replica
            if self._capabilities.decode is not None
            else None
        )
        return p_gpu, d_gpu

    def _min_endpoint_for(self, component: Literal["prefill", "decode"]) -> int:
        """Return the effective floor for a planner component."""

        return resolve_min_endpoint(self._config, component)

    def _apply_single_budget(
        self, desired: int, component: Literal["prefill", "decode"]
    ) -> int:
        caps = (
            self._capabilities.prefill
            if component == "prefill"
            else self._capabilities.decode
        )
        gpu = caps.resolved_gpu_cost_per_replica if caps is not None else None
        if gpu is None:
            return desired
        min_endpoint = self._min_endpoint_for(component)
        return self._budget_clamp(max(desired, min_endpoint), gpu, min_endpoint)

    def _apply_single_scaling_budget(
        self, desired: int, component: Literal["prefill", "decode"]
    ) -> tuple[int, Optional[str]]:
        """Apply the direction-preserving budget policy for builtin scaling."""
        return self._guard_single_throughput_budget(
            desired,
            component,
            min_gpus=self._config.min_gpu_budget,
        )

    def _fit_single_throughput_ceiling(
        self, desired: int, component: Literal["prefill", "decode"]
    ) -> tuple[int, Optional[str]]:
        """Fit a throughput lower bound under the hard GPU ceiling only."""
        return self._guard_single_throughput_budget(desired, component, min_gpus=-1)

    def _guard_single_throughput_budget(
        self,
        desired: int,
        component: Literal["prefill", "decode"],
        *,
        min_gpus: int,
    ) -> tuple[int, Optional[str]]:
        caps = (
            self._capabilities.prefill
            if component == "prefill"
            else self._capabilities.decode
        )
        gpu = caps.resolved_gpu_cost_per_replica if caps is not None else None
        if gpu is None:
            return desired, None
        current = self._num_p_workers if component == "prefill" else self._num_d_workers
        return guard_single_scaling_budget(
            current,
            desired,
            gpu,
            min_gpus,
            self._config.max_gpu_budget,
            self._min_endpoint_for(component),
        )

    def _apply_global_budget(self, num_p: int, num_d: int) -> tuple[int, int]:
        """Apply the GPU budget band (ceiling and optional floor) to
        ``(num_p, num_d)``. Delegates to ``budget.proportional_clamp_pair``
        for the actual math; this method only resolves the per-replica GPU
        costs from capabilities."""
        p_gpu, d_gpu = self._resolve_disagg_gpu_costs()
        if p_gpu is None or d_gpu is None:
            return num_p, num_d

        new_p, new_d = proportional_clamp_pair(
            num_p,
            num_d,
            p_gpu,
            d_gpu,
            self._config.min_gpu_budget,
            self._config.max_gpu_budget,
            self._min_endpoint_for("prefill"),
            self._min_endpoint_for("decode"),
        )
        if (new_p, new_d) != (num_p, num_d):
            old_total = num_p * p_gpu + num_d * d_gpu
            new_total = new_p * p_gpu + new_d * d_gpu
            logger.warning(
                f"GPU budget band [min={self._config.min_gpu_budget}, "
                f"max={self._config.max_gpu_budget}] clamped "
                f"({num_p}P + {num_d}D = {old_total}) -> "
                f"({new_p}P + {new_d}D = {new_total})"
            )
        return new_p, new_d

    def _fit_disagg_throughput_ceiling(self, num_p: int, num_d: int) -> tuple[int, int]:
        """Fit a throughput-bounded pair under the hard GPU ceiling.

        ``min_gpu_budget`` guards an actual scale-down; it is not demand and
        must not inflate a persisted throughput lower bound.  The full budget
        band is enforced later when the combined load/throughput action is
        materialized.
        """
        p_gpu, d_gpu = self._resolve_disagg_gpu_costs()
        if p_gpu is None or d_gpu is None:
            return num_p, num_d

        prefill_min = self._min_endpoint_for("prefill")
        decode_min = self._min_endpoint_for("decode")
        endpoint_recovery = (
            self._num_p_workers < prefill_min or self._num_d_workers < decode_min
        )
        if endpoint_recovery:
            # A runtime endpoint increase is explicit allocation policy and may
            # select a donor to make its minimum footprint fit the hard ceiling.
            new_p, new_d = proportional_clamp_pair(
                max(num_p, prefill_min),
                max(num_d, decode_min),
                p_gpu,
                d_gpu,
                -1,
                self._config.max_gpu_budget,
                prefill_min,
                decode_min,
            )
        else:
            new_p, new_d = fit_directional_budget_pair(
                self._num_p_workers,
                self._num_d_workers,
                num_p,
                num_d,
                p_gpu,
                d_gpu,
                -1,
                self._config.max_gpu_budget,
                prefill_min,
                decode_min,
            )
        if (new_p, new_d) != (num_p, num_d):
            logger.warning(
                "GPU ceiling limited throughput target: current=(%sP, %sD), "
                "proposed=(%sP, %sD), fitted=(%sP, %sD), max=%s",
                self._num_p_workers,
                self._num_d_workers,
                num_p,
                num_d,
                new_p,
                new_d,
                self._config.max_gpu_budget,
            )
        return new_p, new_d

    def _apply_disagg_scaling_budget(
        self,
        num_p: int,
        num_d: int,
        *,
        source: Literal["load", "throughput"],
    ) -> tuple[int, int, Optional[str]]:
        """Apply the direction-preserving budget policy for builtin scaling."""
        p_gpu, d_gpu = self._resolve_disagg_gpu_costs()
        if p_gpu is None or d_gpu is None:
            return num_p, num_d, None

        prefill_min = self._min_endpoint_for("prefill")
        decode_min = self._min_endpoint_for("decode")
        if self._num_p_workers < prefill_min or self._num_d_workers < decode_min:
            # Endpoint floors are explicit runtime policy. Reconcile them even
            # if doing so requires a donor that the ordinary scaling signal did
            # not nominate; startup/runtime validation guarantees feasibility.
            new_p, new_d = proportional_clamp_pair(
                max(num_p, prefill_min),
                max(num_d, decode_min),
                p_gpu,
                d_gpu,
                self._config.min_gpu_budget,
                self._config.max_gpu_budget,
                prefill_min,
                decode_min,
            )
            return new_p, new_d, "gpu_budget_reconcile"

        new_p, new_d, reason = guard_disagg_scaling_budget(
            self._num_p_workers,
            self._num_d_workers,
            num_p,
            num_d,
            p_gpu,
            d_gpu,
            self._config.min_gpu_budget,
            self._config.max_gpu_budget,
            prefill_min,
            decode_min,
        )
        if reason is not None or (new_p, new_d) != (num_p, num_d):
            old_total = self._num_p_workers * p_gpu + self._num_d_workers * d_gpu
            proposed_total = num_p * p_gpu + num_d * d_gpu
            new_total = new_p * p_gpu + new_d * d_gpu
            logger.warning(
                "GPU budget %s policy %s: current=(%sP + %sD = %s), "
                "proposed=(%sP + %sD = %s), final=(%sP + %sD = %s), "
                "band=[min=%s, max=%s]",
                source,
                reason or "gpu_budget_clamped",
                self._num_p_workers,
                self._num_d_workers,
                old_total,
                num_p,
                num_d,
                proposed_total,
                new_p,
                new_d,
                new_total,
                self._config.min_gpu_budget,
                self._config.max_gpu_budget,
            )
        return new_p, new_d, reason

    def _budget_clamp(self, desired: int, gpu_cost: int, min_endpoint: int) -> int:
        """Apply the GPU budget band to a single component's desired replica
        count (agg, prefill-only, or decode-only mode)."""
        new_replicas = proportional_clamp_single(
            desired,
            gpu_cost,
            self._config.min_gpu_budget,
            self._config.max_gpu_budget,
            min_endpoint,
        )
        if new_replicas != desired:
            logger.warning(
                f"GPU budget band [min={self._config.min_gpu_budget}, "
                f"max={self._config.max_gpu_budget}] clamped "
                f"{desired} replicas (= {desired * gpu_cost} GPUs) -> "
                f"{new_replicas} replicas (= {new_replicas * gpu_cost} GPUs)"
            )
        return new_replicas

    # ------------------------------------------------------------------
    # FPM / worker count reconciliation
    # ------------------------------------------------------------------

    @staticmethod
    def _reconcile_fpm_worker_count(
        fpm_stats: dict[tuple[str, int], ForwardPassMetrics], dgd_count: int, label: str
    ) -> bool:
        workers_to_dp: dict[str, set[int]] = {}
        for wid, dp in fpm_stats:
            workers_to_dp.setdefault(wid, set()).add(dp)

        if len(workers_to_dp) != dgd_count:
            logger.warning(
                f"Worker count mismatch: DGD={dgd_count}, FPM={len(workers_to_dp)} for {label}"
            )
            return False

        dp_sizes = {len(dps) for dps in workers_to_dp.values()}
        if len(dp_sizes) > 1:
            logger.warning(f"Inconsistent DP ranks for {label}: {dict(workers_to_dp)}")
            return False

        dp_size = dp_sizes.pop() if dp_sizes else 1
        if len(fpm_stats) != dgd_count * dp_size:
            logger.warning(
                f"Incomplete FPM coverage for {label}: expected {dgd_count}x{dp_size}, got {len(fpm_stats)}"
            )
            return False
        return True

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    @property
    def prefill_regression(self) -> PlannerEnginePerfModel:
        if not self._has_prefill:
            raise AttributeError(f"No prefill regression in mode={self._config.mode}")
        return self._prefill_regression

    @property
    def decode_regression(self) -> PlannerEnginePerfModel:
        if not self._has_decode or self._is_agg:
            raise AttributeError(f"No decode regression in mode={self._config.mode}")
        return self._decode_regression

    @property
    def agg_regression(self) -> PlannerEnginePerfModel:
        if not self._is_agg:
            raise AttributeError(f"No agg regression in mode={self._config.mode}")
        return self._agg_regression

    @property
    def regression(self) -> PlannerEnginePerfModel:
        return self.agg_regression
