# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# mypy: disable-error-code="attr-defined"

"""Throughput-based scaling logic (Prometheus traffic-driven, predictive).

Mixin consumed by ``PlannerScalingState``.  All methods access state via
``self._config``, ``self._capabilities``, and perf models.

With load scaling enabled as well, a throughput tick does not move the
fleet: it stores a lower bound per pool for the load loop. With
``throughput_mode="feedforward"`` that count is also a target the load tick
may step a pool down to; ``LoadScalingMixin._throughput_lifts`` and
``_throughput_scale_down`` decide when the load tick uses either. A pool
whose capacity estimate cannot be used gets neither (``_left_alone``), and
the feedforward mode uses what a throughput tick sized only while that tick
is recent (``_expire_feedforward``).
"""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Optional

from dynamo.planner.config.planner_config import resolve_min_endpoint
from dynamo.planner.core.perf_model import PlannerEngineCapacity
from dynamo.planner.core.types import ScalingDecision

if TYPE_CHECKING:
    from dynamo.common.forward_pass_metrics import ForwardPassMetrics

logger = logging.getLogger(__name__)

_Pool = Literal["prefill", "decode"]

# Earlier throughput ticks the demand reference of the feedforward mode needs.
_DEMAND_REFERENCE_MIN_TICKS = 4
# Shortest window of that reference.
_DEMAND_REFERENCE_MIN_S = 300.0
# Throughput intervals after which the feedforward mode stops using what a
# throughput tick sized.
_FEEDFORWARD_MAX_AGE_INTERVALS = 2


@dataclass
class _PoolThroughput:
    """Throughput-loop state of one pool, next to its stored lower bound."""

    # Attention-DP ranks per worker: the most any worker of the pool has
    # shown in the FPM stream.
    ranks: int = 1
    # Logged once: the rank factor is not applied because the pool's perf
    # model answers per worker.
    rank_factor_dropped: bool = False
    # Per-worker request rate the pool's last sizing used.
    sizing_rps: Optional[float] = None
    # The rest is used by throughput_mode="feedforward" only.
    # The demand of the last throughput tick rose by one replica's share.
    demand_rose: bool = False
    # Replica count the load tick may step down to (None = no target), and
    # the planner time of the throughput tick that sized it.
    target: Optional[int] = None
    target_at: Optional[float] = None
    # Planner time of the last load tick on which the load loop asked for
    # more replicas of the pool (a target sized before it is stale).
    load_up_at: Optional[float] = None


class ThroughputScalingMixin:
    """Traffic-driven throughput-based scaling decisions."""

    # Scratch fields owned by PlannerScalingState, declared here for mypy
    _diag_predicted_num_req: Optional[float]
    _diag_predicted_isl: Optional[float]
    _diag_predicted_osl: Optional[float]
    _diag_predicted_kv_hit_rate: Optional[float]
    _diag_engine_rps_prefill: Optional[float]
    _diag_engine_rps_decode: Optional[float]
    _diag_throughput_reason: Optional[str]
    _diag_throughput_reason_prefill: Optional[str]
    _diag_throughput_reason_decode: Optional[str]
    _diag_throughput_metadata_available: dict[str, bool]
    _throughput_pools: dict[str, _PoolThroughput]
    _demand_history: deque[tuple[float, float]]
    _decode_residence_s: Optional[float]
    _throughput_sized_at: Optional[float]

    def _cap_throughput_replicas(
        self, desired: int, current: int, component: str
    ) -> int:
        """Bound one throughput observation's replica change for a component."""
        limit = self._config.max_throughput_scaling_replicas
        bounded = min(max(desired, max(0, current - limit)), current + limit)
        if bounded != desired:
            logger.warning(
                "Throughput target capped for %s: raw=%s, current=%s, "
                "max_delta=%s, bounded=%s",
                component,
                desired,
                current,
                limit,
                bounded,
            )
        return bounded

    def _throughput_single(
        self,
        demand_rps: float,
        isl: float,
        osl: float,
        component: Literal["prefill", "decode"],
        kv_hit_rate: Optional[float] = None,
    ) -> Optional[ScalingDecision]:
        desired = (
            self._compute_prefill_replicas(demand_rps, isl, osl, kv_hit_rate)
            if component == "prefill"
            else self._compute_decode_replicas(demand_rps, isl, osl)
        )
        current = self._num_p_workers if component == "prefill" else self._num_d_workers
        # ``_compute_*`` returns None when the perf model cannot size this
        # tick; hold at the current count so the endpoint floor still applies.
        model_not_ready = desired is None
        unavailable_reason = self._diag_throughput_reason if model_not_ready else None
        if desired is None:
            desired = current
        desired = self._cap_throughput_replicas(desired, current, component)
        # Endpoint recovery is a hard invariant, not an ordinary throughput
        # movement, so it may exceed the per-observation delta cap.
        desired = max(desired, resolve_min_endpoint(self._config, component))
        requested = desired
        desired, _ceiling_reason = self._fit_single_throughput_ceiling(
            desired,
            component,
        )

        if self._config.enable_load_scaling:
            self._store_throughput_floor(component, desired, unavailable_reason)
            logger.info(
                "Throughput lower bound set to %s for %s",
                self._throughput_floor(component),
                component,
            )
            self._diag_throughput_reason = (
                unavailable_reason
                if model_not_ready
                else "gpu_budget_guard_hold"
                if _ceiling_reason == "gpu_budget_guard_hold"
                else "set_lower_bound"
            )
            return None

        if (self._pending_num_p or self._pending_num_d) and (
            model_not_ready or requested > current
        ):
            if model_not_ready:
                self._diag_throughput_reason = unavailable_reason
            return None
        desired, _budget_reason = self._apply_single_scaling_budget(
            desired,
            component,
        )
        if desired == current and not self._pending_startup(component):
            self._diag_throughput_reason = (
                unavailable_reason
                if model_not_ready
                else _budget_reason or _ceiling_reason or "no_change"
            )
            if self._config.global_planner_managed_allocation and not model_not_ready:
                return (
                    ScalingDecision(num_prefill=desired)
                    if component == "prefill"
                    else ScalingDecision(num_decode=desired)
                )
            return None
        self._diag_throughput_reason = (
            unavailable_reason if model_not_ready else "scale"
        )
        return (
            ScalingDecision(num_prefill=desired)
            if component == "prefill"
            else ScalingDecision(num_decode=desired)
        )

    def _throughput_disagg(
        self,
        demand_rps: float,
        isl: float,
        osl: float,
        kv_hit_rate: Optional[float] = None,
    ) -> Optional[ScalingDecision]:
        num_p = self._compute_prefill_replicas(demand_rps, isl, osl, kv_hit_rate)
        p_reason = self._diag_throughput_reason if num_p is None else None
        num_d = self._compute_decode_replicas(demand_rps, isl, osl)
        d_reason = self._diag_throughput_reason if num_d is None else None
        self._size_scale_down_target("prefill", demand_rps, num_p is not None)
        self._size_scale_down_target("decode", demand_rps, num_d is not None)
        # A pool that is left alone does not stop its partner from being
        # sized; any other pool that cannot be sized holds both.
        partner_holds = any(
            reason is not None and not self._left_alone(reason)
            for reason in (p_reason, d_reason)
        )

        def label_pools(sized: Optional[str]) -> None:
            """Per-pool reasons: why a pool was not sized, else ``sized``
            (None sets no reason for a sized pool)."""
            if p_reason is not None or sized is not None:
                self._diag_throughput_reason_prefill = p_reason or sized
            if d_reason is not None or sized is not None:
                self._diag_throughput_reason_decode = d_reason or sized

        unavailable_reason = (
            "missing_engine_metadata"
            if "missing_engine_metadata" in (p_reason, d_reason)
            else "model_not_ready"
            if "model_not_ready" in (p_reason, d_reason)
            else "capacity_misses_sla"
        )
        # _compute_* records why a pool cannot be sized. When that holds
        # both pools, the other side's computation was still valid but its
        # decision is blocked, so it is labelled "partner_not_ready" to keep
        # per-component diagnostics consistent with the aggregate reason.
        model_not_ready = num_p is None or num_d is None
        label_pools("partner_not_ready" if partner_holds else None)
        # An unsized pool stays at its current count; so does its partner
        # when the tick holds both: acting on the ready side's own estimate
        # would move a tick the perf model cannot size.
        if num_p is None or partner_holds:
            num_p = self._num_p_workers
        if num_d is None or partner_holds:
            num_d = self._num_d_workers

        num_p = self._cap_throughput_replicas(num_p, self._num_p_workers, "prefill")
        num_d = self._cap_throughput_replicas(num_d, self._num_d_workers, "decode")
        # A runtime endpoint increase must recover immediately even when the
        # gap is larger than the throughput delta cap.
        num_p = max(num_p, resolve_min_endpoint(self._config, "prefill"))
        num_d = max(num_d, resolve_min_endpoint(self._config, "decode"))
        bounded_p, bounded_d = num_p, num_d
        if (
            self._pending_num_p or self._pending_num_d
        ) and not self._config.enable_load_scaling:
            if partner_holds:
                # A current-count fallback repairs floors after settlement; it
                # is not demand evidence for cancelling pending capacity.
                self._diag_throughput_reason = unavailable_reason
                return None
            # A pool that is left alone keeps its whole allocation.
            decision = self._startup_disagg_decision(
                num_p if p_reason is None else None,
                num_d if d_reason is None else None,
                source="throughput",
            )
            if model_not_ready:
                self._diag_throughput_reason = unavailable_reason
            return decision
        num_p, num_d = self._fit_disagg_throughput_ceiling(num_p, num_d)
        budget_held = (num_p, num_d) == (self._num_p_workers, self._num_d_workers) and (
            bounded_p,
            bounded_d,
        ) != (self._num_p_workers, self._num_d_workers)

        if not partner_holds:
            label_pools(
                "set_lower_bound" if self._config.enable_load_scaling else "scale"
            )

        if self._config.enable_load_scaling:
            self._store_throughput_floor("prefill", num_p, p_reason)
            self._store_throughput_floor("decode", num_d, d_reason)
            logger.info(
                "Throughput lower bounds set: prefill=%s, decode=%s",
                self._throughput_lower_bound_p,
                self._throughput_lower_bound_d,
            )
            if model_not_ready:
                self._diag_throughput_reason = unavailable_reason
            elif budget_held:
                self._diag_throughput_reason = "gpu_budget_guard_hold"
                self._diag_throughput_reason_prefill = "gpu_budget_guard_hold"
                self._diag_throughput_reason_decode = "gpu_budget_guard_hold"
            else:
                self._diag_throughput_reason = "set_lower_bound"
            return None

        num_p, num_d, budget_reason = self._apply_disagg_scaling_budget(
            num_p, num_d, source="throughput"
        )
        if num_p == self._num_p_workers and num_d == self._num_d_workers:
            hold_reason = budget_reason or (
                "gpu_budget_guard_hold" if budget_held else "no_change"
            )
            # A tick that holds both pools keeps its per-component reasons;
            # relabelling them would hide why the tick held.
            if not partner_holds:
                label_pools(hold_reason)
            self._diag_throughput_reason = (
                unavailable_reason if model_not_ready else hold_reason
            )
            if self._config.global_planner_managed_allocation and not partner_holds:
                # Publish the measured hold of every pool that was sized,
                # never demand for a pool the perf model could not size.
                hold_p = num_p if p_reason is None else None
                hold_d = num_d if d_reason is None else None
                if hold_p is not None or hold_d is not None:
                    return ScalingDecision(num_prefill=hold_p, num_decode=hold_d)
            return None

        self._diag_throughput_reason = (
            unavailable_reason if model_not_ready else "scale"
        )
        # A pool that is left alone gets a count only when a floor or the
        # GPU budget moved it: its current count is not demand.
        if self._left_alone(p_reason) and num_p == self._num_p_workers:
            return ScalingDecision(num_decode=num_d)
        if self._left_alone(d_reason) and num_d == self._num_d_workers:
            return ScalingDecision(num_prefill=num_p)
        return ScalingDecision(num_prefill=num_p, num_decode=num_d)

    def _throughput_agg(
        self,
        demand_rps: float,
        isl: float,
        osl: float,
        kv_hit_rate: Optional[float] = None,
    ) -> Optional[ScalingDecision]:
        unavailable_reason = None
        if demand_rps == 0:
            desired = max(1, resolve_min_endpoint(self._config, "decode"))
        else:
            d_caps = self._capabilities.decode
            max_tokens = d_caps.max_num_batched_tokens if d_caps else None
            max_tokens_available = bool(max_tokens and max_tokens > 0)
            self._diag_throughput_metadata_available["decode"] = (
                max_tokens_available and self._agg_regression.has_valid_engine_limits()
            )
            if not max_tokens_available:
                logger.warning(
                    "max_num_batched_tokens not available for agg throughput"
                )
            capacity = (
                self._agg_regression.find_engine_capacity_rps(
                    isl=isl,
                    osl=osl,
                    ttft_sla_ms=self._config.ttft_ms,
                    itl_sla_ms=self._config.itl_ms,
                    kv_hit_rate=kv_hit_rate,
                    accept_length=self._current_decode_accept_length(),
                )
                if max_tokens_available
                else None
            )
            actual_ttft = (capacity.ttft_ms or 0.0) if capacity is not None else 0.0
            actual_itl = (capacity.itl_ms or 0.0) if capacity is not None else 0.0
            sla_met = (
                capacity is not None
                and capacity.eligible
                and actual_ttft <= self._config.ttft_ms
                and actual_itl <= self._config.itl_ms
            )
            # No rank factor: the aggregated capacity is searched per worker.
            engine_rps = self._sizing_rps(capacity)
            if engine_rps <= 0:
                unavailable_reason = (
                    "model_not_ready"
                    if self._diag_throughput_metadata_available["decode"]
                    else "missing_engine_metadata"
                )
                # No capacity estimate, so the demand division below cannot run;
                # hold at the current count so the endpoint floor still applies.
                self._warn_model_not_ready("Agg")
                self._diag_throughput_reason = unavailable_reason
                desired = self._num_d_workers
            elif not sla_met and self._config.throughput_require_eligible_capacity:
                unavailable_reason = "capacity_misses_sla"
                logger.warning(
                    "Agg capacity misses the SLA (TTFT=%.1fms, ITL=%.1fms), "
                    "not sizing from it",
                    actual_ttft,
                    actual_itl,
                )
                self._diag_throughput_reason = unavailable_reason
                desired = self._num_d_workers
            else:
                if not sla_met:
                    logger.warning(
                        "Agg SLA not fully met: TTFT=%.1fms, ITL=%.1fms",
                        actual_ttft,
                        actual_itl,
                    )

                self._diag_engine_rps_prefill = engine_rps
                self._diag_engine_rps_decode = engine_rps
                self._throughput_pools["decode"].sizing_rps = engine_rps

                desired = max(
                    self._replicas_for(demand_rps, engine_rps),
                    resolve_min_endpoint(self._config, "decode"),
                )
                logger.info(
                    "Agg: %.2f rps / %.2f engine_rps = %s replicas",
                    demand_rps,
                    engine_rps,
                    desired,
                )
        self._size_scale_down_target("decode", demand_rps, unavailable_reason is None)
        desired = self._cap_throughput_replicas(
            desired, self._num_d_workers, "aggregated"
        )
        desired = max(desired, resolve_min_endpoint(self._config, "decode"))
        requested = desired
        desired, _ceiling_reason = self._fit_single_throughput_ceiling(
            desired,
            "decode",
        )

        if self._config.enable_load_scaling:
            self._store_throughput_floor("decode", desired, unavailable_reason)
            logger.info(
                "Agg throughput lower bound set to %s", self._throughput_lower_bound_d
            )
            self._diag_throughput_reason = (
                unavailable_reason
                if unavailable_reason
                else "gpu_budget_guard_hold"
                if _ceiling_reason == "gpu_budget_guard_hold"
                else "set_lower_bound"
            )
            return None

        if self._pending_num_d and (
            unavailable_reason or requested > self._num_d_workers
        ):
            if unavailable_reason:
                self._diag_throughput_reason = unavailable_reason
            return None
        desired, _budget_reason = self._apply_single_scaling_budget(
            desired,
            "decode",
        )
        if desired == self._num_d_workers and not self._pending_num_d:
            self._diag_throughput_reason = (
                unavailable_reason
                if unavailable_reason
                else _budget_reason or _ceiling_reason or "no_change"
            )
            if (
                self._config.global_planner_managed_allocation
                and not unavailable_reason
            ):
                return ScalingDecision(num_decode=desired)
            return None
        self._diag_throughput_reason = unavailable_reason or "scale"
        return ScalingDecision(num_decode=desired)

    def _compute_prefill_replicas(
        self,
        demand_rps: float,
        isl: float,
        osl: float,
        kv_hit_rate: Optional[float] = None,
    ) -> Optional[int]:
        if demand_rps == 0:
            return max(1, resolve_min_endpoint(self._config, "prefill"))
        self._diag_throughput_metadata_available[
            "prefill"
        ] = self._prefill_regression.has_valid_engine_limits()
        capacity = self._prefill_regression.find_engine_capacity_rps(
            isl=isl,
            osl=osl,
            ttft_sla_ms=self._config.ttft_ms,
            kv_hit_rate=kv_hit_rate,
        )
        ttft_ms = (capacity.ttft_ms or 0.0) if capacity is not None else 0.0
        sla_met = (
            capacity is not None
            and capacity.eligible
            and ttft_ms <= self._config.ttft_ms
        )
        engine_rps = self._sizing_rps(capacity, self._capacity_ranks("prefill"))
        if engine_rps <= 0:
            self._warn_model_not_ready("Prefill")
            self._diag_throughput_reason = (
                "model_not_ready"
                if self._diag_throughput_metadata_available["prefill"]
                else "missing_engine_metadata"
            )
            return None
        if not sla_met:
            if self._config.throughput_require_eligible_capacity:
                logger.warning(
                    "Prefill capacity misses the TTFT SLA (%.1fms > %.1fms), "
                    "not sizing the pool from it",
                    ttft_ms,
                    self._config.ttft_ms,
                )
                self._diag_throughput_reason = "capacity_misses_sla"
                return None
            logger.warning(
                f"Prefill TTFT SLA not met: {ttft_ms:.1f}ms > {self._config.ttft_ms:.1f}ms"
            )

        self._diag_engine_rps_prefill = engine_rps
        self._throughput_pools["prefill"].sizing_rps = engine_rps

        result = max(
            self._replicas_for(demand_rps, engine_rps),
            resolve_min_endpoint(self._config, "prefill"),
        )
        logger.info(
            f"Prefill: {demand_rps:.2f} rps / {engine_rps:.2f} = {result}, "
            f"est_ttft={ttft_ms:.1f}ms, isl_raw={isl:.1f}, "
            f"kv_hit_rate={kv_hit_rate or 0.0:.3f}"
        )
        return result

    def _compute_decode_replicas(
        self, demand_rps: float, isl: float, osl: float
    ) -> Optional[int]:
        if demand_rps == 0:
            return max(1, resolve_min_endpoint(self._config, "decode"))
        accept_length = self._current_decode_accept_length()
        self._diag_throughput_metadata_available[
            "decode"
        ] = self._decode_regression.has_valid_engine_limits()
        capacity = self._decode_regression.find_engine_capacity_rps(
            isl=isl,
            osl=osl,
            itl_sla_ms=self._config.itl_ms,
            accept_length=accept_length,
        )
        itl_ms = (capacity.itl_ms or 0.0) if capacity is not None else 0.0
        sla_met = (
            capacity is not None and capacity.eligible and itl_ms <= self._config.itl_ms
        )
        engine_rps = self._sizing_rps(capacity, self._capacity_ranks("decode"))
        if engine_rps <= 0:
            self._warn_model_not_ready("Decode")
            self._diag_throughput_reason = (
                "model_not_ready"
                if self._diag_throughput_metadata_available["decode"]
                else "missing_engine_metadata"
            )
            return None
        if not sla_met:
            if self._config.throughput_require_eligible_capacity:
                logger.warning(
                    "Decode capacity misses the ITL SLA (%.1fms > %.1fms), "
                    "not sizing the pool from it",
                    itl_ms,
                    self._config.itl_ms,
                )
                self._diag_throughput_reason = "capacity_misses_sla"
                return None
            logger.warning(
                f"Decode ITL SLA not met: {itl_ms:.1f}ms > {self._config.itl_ms:.1f}ms"
            )

        self._diag_engine_rps_decode = engine_rps
        self._throughput_pools["decode"].sizing_rps = engine_rps

        result = max(
            self._replicas_for(demand_rps, engine_rps),
            resolve_min_endpoint(self._config, "decode"),
        )
        logger.info(
            f"Decode: {demand_rps:.2f} rps / {engine_rps:.2f} = {result}, "
            f"est_itl={itl_ms:.1f}ms, accept_length={accept_length:.2f}"
        )
        return result

    # ------------------------------------------------------------------
    # Capacity used for sizing
    # ------------------------------------------------------------------

    def _warn_model_not_ready(self, label: str) -> None:
        if self._config.throughput_mode == "feedforward":
            logger.warning(
                "%s perf model not ready, leaving the pool without a throughput "
                "lower bound and scale-down target",
                label,
            )
        else:
            logger.warning(
                "%s perf model not ready, holding at the current replica count "
                "and enforcing the endpoint floor",
                label,
            )

    def _capacity_ranks(self, pool: _Pool) -> int:
        """Attention-DP ranks per worker a per-rank capacity is multiplied by.

        1 when the pool's perf model already answers per worker (it was
        built for more than one rank): the factor would count the ranks
        twice. The pool gets one warning.
        """
        if not self._config.throughput_rank_aware_capacity:
            return 1
        state = self._throughput_pools[pool]
        model = (
            self._prefill_regression if pool == "prefill" else self._decode_regression
        )
        if model.attention_dp_size > 1:
            if not state.rank_factor_dropped:
                state.rank_factor_dropped = True
                logger.warning(
                    "throughput_rank_aware_capacity is not applied to the %s "
                    "pool: its perf model already answers per worker",
                    pool,
                )
            return 1
        return state.ranks

    def _sizing_rps(
        self, capacity: Optional[PlannerEngineCapacity], ranks: int = 1
    ) -> float:
        """Per-worker request rate of a capacity estimate, 0.0 without one.
        ``ranks`` multiplies a per-rank estimate."""
        if capacity is None or capacity.rps <= 0:
            return 0.0
        return capacity.rps * ranks

    def _replicas_for(self, demand_rps: float, engine_rps: float) -> int:
        """Replicas that carry ``demand_rps`` at the target utilization."""
        return math.ceil(
            demand_rps / (engine_rps * self._config.throughput_target_utilization)
        )

    def _observe_dp_ranks(
        self, pool: _Pool, fpm_stats: dict[tuple[str, int], ForwardPassMetrics]
    ) -> None:
        """Remember the most attention-DP ranks a worker of ``pool`` has
        shown in the FPM stream (a tick with some ranks missing does not
        shrink the capacity)."""
        ranks: dict[str, set[int]] = {}
        for worker_id, dp_rank in fpm_stats:
            ranks.setdefault(worker_id, set()).add(dp_rank)
        state = self._throughput_pools[pool]
        state.ranks = max([state.ranks, *(len(r) for r in ranks.values())])

    # ------------------------------------------------------------------
    # Lower bound, and the feedforward mode's state (both loops enabled)
    # ------------------------------------------------------------------

    def _throughput_pool_names(self) -> list[_Pool]:
        """Pools of the feedforward mode (disaggregated or aggregated)."""
        return ["prefill", "decode"] if self._config.mode == "disagg" else ["decode"]

    def _throughput_floor(self, pool: _Pool) -> int:
        if pool == "prefill":
            return self._throughput_lower_bound_p
        return self._throughput_lower_bound_d

    def _neutral_floor(self, pool: _Pool) -> int:
        """Lower bound of a pool the throughput loop does not size."""
        return max(1, resolve_min_endpoint(self._config, pool))

    def _left_alone(self, unsized_reason: Optional[str]) -> bool:
        """A pool that was not sized for ``unsized_reason`` gets nothing from
        the throughput loop on this tick: its lower bound is the neutral
        ``max(1, min_endpoint)``, it has no scale-down target, and its
        partner is sized as usual.

        True for a capacity that misses the SLA
        (``throughput_require_eligible_capacity``), and in feedforward mode
        for a pool the perf model has no answer for. In floor mode the
        latter holds both pools at their current counts.
        """
        if unsized_reason is None:
            return False
        return (
            unsized_reason == "capacity_misses_sla"
            or self._config.throughput_mode == "feedforward"
        )

    def _store_throughput_floor(
        self, pool: _Pool, replicas: int, unsized_reason: Optional[str]
    ) -> None:
        """Store the lower bound of a throughput tick: ``replicas``, or the
        neutral bound for a pool that is left alone (``unsized_reason``:
        why the pool was not sized, None when it was)."""
        if self._left_alone(unsized_reason):
            replicas = self._neutral_floor(pool)
        if pool == "prefill":
            self._throughput_lower_bound_p = replicas
        else:
            self._throughput_lower_bound_d = replicas

    def _reset_feedforward(self) -> None:
        """Feedforward: give every pool what a pool that is left alone has,
        the neutral lower bound, no scale-down target and no demand rise.

        Runs on a throughput tick that sizes nothing and when the last
        sizing is too old (``_expire_feedforward``). The floor mode keeps
        its stored lower bound.
        """
        if self._config.throughput_mode != "feedforward":
            return
        self._throughput_sized_at = None
        for pool in self._throughput_pool_names():
            self._store_throughput_floor(pool, self._neutral_floor(pool), None)
            state = self._throughput_pools[pool]
            state.target = None
            state.demand_rose = False

    def _expire_feedforward(self) -> None:
        """Feedforward: a load tick uses the lower bound, the scale-down
        target and the demand rise of a throughput tick only while that tick
        is at most ``_FEEDFORWARD_MAX_AGE_INTERVALS`` throughput intervals
        old."""
        sized_at, now_s = self._throughput_sized_at, self._clock_now_s
        if sized_at is None or now_s is None:
            return
        max_age_s = (
            _FEEDFORWARD_MAX_AGE_INTERVALS
            * self._config.throughput_adjustment_interval_seconds
        )
        if now_s - sized_at > max_age_s + 1e-9:
            self._reset_feedforward()

    def _size_scale_down_target(
        self, pool: _Pool, demand_rps: float, sized: bool
    ) -> None:
        """Feedforward: refresh the replica count the load tick may step
        ``pool`` down to (``_throughput_scale_down``).

        ``ceil(demand_rps / rate)``, at least ``max(1, min_endpoint)``, with
        ``rate`` = target utilization x the per-worker rate this tick's
        sizing used.
        No target on a tick that did not size the pool (``sized`` False).
        """
        if self._config.throughput_mode != "feedforward":
            return
        state = self._throughput_pools[pool]
        state.target = None
        if not sized:
            return
        # As the sizing at zero demand: the load path cannot wake an empty
        # pool.
        neutral = self._neutral_floor(pool)
        if demand_rps == 0:
            state.target = neutral
        else:
            if state.sizing_rps is None:
                return
            rate = self._config.throughput_target_utilization * state.sizing_rps
            if rate <= 0:
                return
            # With a constant predictor the demand is the arrival count that
            # also gave the observed rate, so the quotient is a whole number
            # of workers in exact arithmetic; do not let rounding add one.
            state.target = max(neutral, math.ceil(demand_rps / rate - 1e-9))
        if self._clock_now_s is not None:
            state.target_at = self._clock_now_s

    def _observe_throughput_interval(self, demand_rps: float, osl: float) -> None:
        """Feedforward: what a throughput tick learns before it sizes the pools.

        ``_throughput_sized_at``: the planner time of this tick, which the
        load ticks measure its age against (``_expire_feedforward``).

        ``_decode_residence_s``: the time a request stays in a decode pool,
        mean output length x ITL target (kept from the last tick that saw
        output). An arrival rate measured over a shorter interval than that
        says little about the decode load (``_decode_residence_ok``).

        ``demand_rose`` of a pool with ``n`` ready replicas: the demand is at
        least one replica's share above its mean over the earlier throughput
        ticks of the demand-reference window, ``demand_rps * n >= mean *
        (n + 1)``; False until ``_DEMAND_REFERENCE_MIN_TICKS`` earlier ticks
        are in that window. The window is ``max(_DEMAND_REFERENCE_MIN_S, 5 x
        throughput_adjustment_interval_seconds)``: one tick more than the
        minimum, because the tick one window back falls on its open end.
        """
        if self._config.throughput_mode != "feedforward":
            return
        if osl > 0:
            self._decode_residence_s = osl * self._config.itl_ms / 1000.0
        now_s = self._clock_now_s
        self._throughput_sized_at = now_s
        history = self._demand_history
        if now_s is None or (history and history[-1][0] == now_s):
            return  # both builtin consumers evaluate the same throughput tick
        horizon = now_s - max(
            _DEMAND_REFERENCE_MIN_S,
            (_DEMAND_REFERENCE_MIN_TICKS + 1)
            * self._config.throughput_adjustment_interval_seconds,
        )
        while history and history[0][0] <= horizon:
            history.popleft()
        known = len(history) >= _DEMAND_REFERENCE_MIN_TICKS
        mean = sum(rps for _, rps in history) / len(history) if known else 0.0
        for pool in self._throughput_pool_names():
            n = self._num_p_workers if pool == "prefill" else self._num_d_workers
            self._throughput_pools[pool].demand_rose = (
                known and n > 0 and demand_rps > 0 and demand_rps * n >= mean * (n + 1)
            )
        history.append((now_s, demand_rps))

    def _decode_residence_ok(self) -> bool:
        """A request leaves a decode pool within one throughput interval
        (unknown counts as not ok)."""
        residence_s = self._decode_residence_s
        return (
            residence_s is not None
            and residence_s <= self._config.throughput_adjustment_interval_seconds
        )
