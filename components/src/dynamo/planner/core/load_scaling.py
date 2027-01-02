# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# mypy: disable-error-code="attr-defined"

"""Load-based scaling logic (FPM-driven, reactive).

Mixin consumed by ``PlannerScalingState``.  All methods access state via
``self._config``, ``self._capabilities``, and perf models.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Optional

from dynamo.planner.config.planner_config import resolve_min_endpoint
from dynamo.planner.core.request_flow import RequestFlowTracker
from dynamo.planner.core.types import FpmObservations, ScalingDecision

if TYPE_CHECKING:
    from dynamo.common.forward_pass_metrics import ForwardPassMetrics

logger = logging.getLogger(__name__)

# -- Easy-mode static thresholds (optimization_target != "sla") -----------
# Prefill: ratio of queued_prefill_tokens / context_length
_PREFILL_THROUGHPUT_SCALE_UP = 1.0  # queued >= context_length
_PREFILL_THROUGHPUT_SCALE_DOWN = 0.1  # queued < context_length / 10
_PREFILL_LATENCY_SCALE_UP = 0.1  # queued >= context_length / 10
_PREFILL_LATENCY_SCALE_DOWN = 0.0  # queued == 0

# Decode/Agg: KV cache utilization (scheduled + queued) / max_kv_tokens
_DECODE_THROUGHPUT_SCALE_UP = 1.0  # util > 100%
_DECODE_THROUGHPUT_SCALE_DOWN = 0.6  # util < 60%
_DECODE_LATENCY_SCALE_UP = 0.4  # util > 40%
_DECODE_LATENCY_SCALE_DOWN = 0.1  # util < 10%

_GATE_HOLD_REASONS = frozenset(
    {
        "scale_cooldown",
        "scale_reversal_cooldown",
        "scale_down_pending_consecutive",
        "scale_down_refused_inflight_growing",
        "scale_down_refused_low_kv_hit_rate",
        "scale_down_spacing",
    }
)
# Measured "hold" reasons. With Global Planner managed allocation these are
# still published as same-count demand, so a hold can cancel older demand.
# A tick a load gate held is such a hold: the planner wants the current count.
_HOLD_REASONS = (
    frozenset({"no_change", "scale_down_refused_consolidation"}) | _GATE_HOLD_REASONS
)

# -- Fixed parameters of the load gates -------------------------------------
# Arrivals the request-flow window needs before the in-flight veto applies:
# a completion ratio over fewer requests is noise.
_INFLIGHT_VETO_MIN_ARRIVALS = 20
# Upper bound of the request-duration-based scale-down spacing.
_REQUEST_DURATION_CAP_S = 600.0
# A host that has reported no request flow after this much planner time, or
# after two throughput intervals when those are longer, gets one warning.
_REQUEST_FLOW_GRACE_S = 300.0


@dataclass
class _PoolWish:
    """One pool's raw load sub-decision, input to the load gates."""

    num_workers: int
    # None = hold.
    desired: Optional[int]
    # The raw decision came from the all-FPM-idle path.
    idle: bool = False
    # Replicas still starting; a wish at or below ``num_workers`` gives them up.
    pending: int = 0

    @property
    def reduces(self) -> bool:
        """The wish shrinks the pool: it removes ready replicas or gives up
        replicas that are still starting."""
        return (
            self.desired is not None
            and self.desired <= self.num_workers
            and self.desired < self.num_workers + self.pending
        )


@dataclass(frozen=True)
class EmittedLoadChange:
    """What an emitted load change started from; the next load tick restores
    it when the host applied none of the change."""

    ready_prefill: int
    ready_decode: int
    cooldown_until_s: Optional[dict[str, float]] = None
    last_direction: Optional[dict[str, int]] = None
    last_direction_s: Optional[dict[str, float]] = None
    # Gate state, kept for a reduction under Global Planner managed
    # allocation only.
    down_streak: Optional[dict[str, int]] = None
    last_scale_down_s: Optional[dict[str, float]] = None
    # For reductions emitted while replicas are still starting, records each
    # reduced pool's pre-decision allocation (ready + pending) so a deferred
    # or dropped startup reduction restores reversal direction state.
    startup_reduction_totals: Optional[dict[str, int]] = None


class LoadScalingMixin:
    """FPM-driven load-based scaling decisions."""

    # Scratch fields owned by PlannerScalingState, declared here for mypy
    _diag_estimated_ttft_ms: Optional[float]
    _diag_estimated_itl_ms: Optional[float]
    _diag_load_reason: Optional[str]
    _diag_load_reason_prefill: Optional[str]
    _diag_load_reason_decode: Optional[str]
    _diag_load_metadata_available: dict[str, bool]
    # Load-gate state owned by PlannerScalingState, declared here for mypy
    _clock_now_s: Optional[float]
    _clock_start_s: Optional[float]
    _request_flow: RequestFlowTracker
    _request_flow_warned: bool
    _load_cooldown_until_s: dict[str, float]
    _load_last_direction: dict[str, int]
    _load_last_direction_s: dict[str, float]
    _load_down_streak: dict[str, int]
    _load_gate_pools: set[str]
    _load_emitted_from: Optional[EmittedLoadChange]
    _last_scale_down_s: dict[str, float]
    _last_kv_hit_rate: Optional[float]
    _current_load_kv_hit_rate: Optional[float]
    # Feedforward state owned by PlannerScalingState
    _throughput_down_pools: set[str]
    _load_fpm_observations: FpmObservations

    # ------------------------------------------------------------------
    # Decision hooks. ``BurstScalingMixin`` overrides them for the
    # ``burst_scaling.load`` options; these are the decisions without them.
    # ------------------------------------------------------------------

    def _scale_up_triggered(
        self, estimates: list[float], sla: float, label: str
    ) -> bool:
        """Every engine estimates a latency above the SLA."""
        return bool(estimates) and all(t > sla for t in estimates)

    def _scale_down_allowed(self, num_workers: int, pool: str) -> bool:
        """A scale-down the latency checks allow may go ahead."""
        return True

    def _idle_sla_target(
        self,
        fpm_stats: dict[tuple[str, int], ForwardPassMetrics],
        num_workers: int,
        component: Literal["prefill", "decode"],
    ) -> Optional[int]:
        if self._config.optimization_target != "sla" or not fpm_stats:
            return None
        if not all(fpm.is_idle() for fpm in fpm_stats.values()):
            return None
        # Idle now is not idle enough when the recent arrival peak needs
        # the replica (burst_scaling.load.scale_down_floor).
        if not self._scale_down_allowed(num_workers, component):
            return None
        # This FPM-driven path cannot wake a pool after its last publisher exits.
        return max(1, resolve_min_endpoint(self._config, component), num_workers - 1)

    def _advance_load(self, obs: FpmObservations) -> Optional[ScalingDecision]:
        if not self._config.enable_load_scaling:
            self._diag_load_reason = "disabled"
            return None
        self._warn_request_flow_never_fed()
        mode = self._config.mode
        if mode == "agg":
            return self._advance_load_agg(obs)
        if mode == "disagg":
            return self._advance_load_disagg(obs)
        return self._advance_load_single(obs, mode)

    def _advance_load_single(
        self, obs: FpmObservations, component: Literal["prefill", "decode"]
    ) -> Optional[ScalingDecision]:
        if self._load_scaling_blocked(component):
            logger.info(f"Scaling in progress for {component}, observing only")
            self._diag_load_reason = "scaling_in_progress"
            return None

        fpm_stats = obs.prefill if component == "prefill" else obs.decode
        num_workers = (
            self._num_p_workers if component == "prefill" else self._num_d_workers
        )

        if not fpm_stats:
            self._diag_load_reason = "no_fpm_data"
            return None
        if not self._reconcile_fpm_worker_count(fpm_stats, num_workers, component):
            self._diag_load_reason = "worker_count_mismatch"
            return None

        easy = self._config.optimization_target != "sla"
        if easy:
            desired = (
                self._prefill_easy_decision(fpm_stats, num_workers)
                if component == "prefill"
                else self._decode_easy_decision(fpm_stats, num_workers)
            )
        else:
            desired = (
                self._prefill_load_decision(fpm_stats, num_workers)
                if component == "prefill"
                else self._decode_load_decision(fpm_stats, num_workers)
            )
        if self._diag_load_reason == "missing_engine_metadata":
            if component == "prefill":
                self._diag_load_reason_prefill = self._diag_load_reason
            else:
                self._diag_load_reason_decode = self._diag_load_reason
        if self._load_gates_enabled():
            desired, gate_reason = self._gate_pool_wishes(
                {
                    component: _PoolWish(
                        num_workers,
                        desired,
                        idle=self._idle_sla_target(fpm_stats, num_workers, component)
                        is not None,
                        pending=self._pending_startup(component),
                    )
                }
            )[component]
            if gate_reason is not None:
                self._diag_load_reason = gate_reason
        # None means "no change" (or no usable signal). Hold at the current
        # count so the floors below still apply, as in the agg and disagg paths.
        load_unchanged = desired is None
        if desired is None:
            desired = num_workers

        if (self._pending_num_p or self._pending_num_d) and desired > num_workers:
            return None
        desired = max(desired, resolve_min_endpoint(self._config, component))
        original_desired = desired
        if self._config.enable_throughput_scaling:
            bound = (
                self._throughput_lower_bound_p
                if component == "prefill"
                else self._throughput_lower_bound_d
            )
            desired = max(desired, bound)

        desired, budget_reason = self._apply_single_scaling_budget(
            desired,
            component,
        )
        if load_unchanged and desired == num_workers:
            # Keep the sub-decision's reason. A ready-equal target would also
            # cancel replicas that are still starting.
            if budget_reason is not None:
                self._diag_load_reason = budget_reason
            if not (
                self._config.global_planner_managed_allocation
                and self._diag_load_reason in _HOLD_REASONS
                and not self._pending_startup(component)
            ):
                return None

        if desired < num_workers + self._pending_startup(component):
            if desired > original_desired:
                self._diag_load_reason = "scale_down_capped_by_throughput"
            else:
                self._diag_load_reason = "scale_down"
        elif desired > num_workers:
            self._diag_load_reason = "scale_up"
        elif not load_unchanged:
            self._diag_load_reason = "no_change"
        if budget_reason is not None:
            self._diag_load_reason = budget_reason

        return (
            ScalingDecision(num_prefill=desired)
            if component == "prefill"
            else ScalingDecision(num_decode=desired)
        )

    def _advance_load_disagg(self, obs: FpmObservations) -> Optional[ScalingDecision]:
        p_stats, d_stats = obs.prefill, obs.decode

        if not p_stats and not d_stats:
            logger.warning("No FPM data for either prefill or decode, skipping")
            self._diag_load_reason = "no_fpm_data"
            self._diag_load_reason_prefill = "no_fpm_data"
            self._diag_load_reason_decode = "no_fpm_data"
            return None
        if self._load_scaling_blocked("prefill") or self._load_scaling_blocked(
            "decode"
        ):
            logger.info("Scaling in progress for disagg deployment, observing only")
            self._diag_load_reason = "scaling_in_progress"
            self._diag_load_reason_prefill = "scaling_in_progress"
            self._diag_load_reason_decode = "scaling_in_progress"
            return None
        if p_stats and not self._reconcile_fpm_worker_count(
            p_stats, self._num_p_workers, "prefill"
        ):
            self._diag_load_reason = "worker_count_mismatch"
            self._diag_load_reason_prefill = "worker_count_mismatch"
            self._diag_load_reason_decode = "worker_count_mismatch"
            return None
        if d_stats and not self._reconcile_fpm_worker_count(
            d_stats, self._num_d_workers, "decode"
        ):
            self._diag_load_reason = "worker_count_mismatch"
            self._diag_load_reason_prefill = "worker_count_mismatch"
            self._diag_load_reason_decode = "worker_count_mismatch"
            return None

        easy = self._config.optimization_target != "sla"

        # Sub-decisions may set self._diag_load_reason to an informative
        # value (e.g. "insufficient_data") before returning None. The
        # per-component aggregation below only emits {scale_up,
        # scale_down, scale_down_capped_by_throughput, no_change}, which
        # would silently overwrite them. Isolate each component's
        # contribution so both can be restored in the no-scaling-needed
        # branch; otherwise sequential sub-decision calls would clobber
        # each other on the shared field.
        p_reason: Optional[str] = None
        p_desired: Optional[int] = None
        if p_stats:
            self._diag_load_reason = None
            p_desired = (
                self._prefill_easy_decision(p_stats, self._num_p_workers)
                if easy
                else self._prefill_load_decision(p_stats, self._num_p_workers)
            )
            p_reason = self._diag_load_reason
            self._diag_load_reason_prefill = p_reason

        d_reason: Optional[str] = None
        d_desired: Optional[int] = None
        if d_stats:
            self._diag_load_reason = None
            d_desired = (
                self._decode_easy_decision(d_stats, self._num_d_workers)
                if easy
                else self._decode_load_decision(d_stats, self._num_d_workers)
            )
            d_reason = self._diag_load_reason
            self._diag_load_reason_decode = d_reason

        p_gate_reason: Optional[str] = None
        d_gate_reason: Optional[str] = None
        if self._load_gates_enabled():
            wishes: dict[str, _PoolWish] = {}
            if p_stats:
                wishes["prefill"] = _PoolWish(
                    self._num_p_workers,
                    p_desired,
                    idle=self._idle_sla_target(p_stats, self._num_p_workers, "prefill")
                    is not None,
                    pending=self._pending_num_p,
                )
            if d_stats:
                wishes["decode"] = _PoolWish(
                    self._num_d_workers,
                    d_desired,
                    idle=self._idle_sla_target(d_stats, self._num_d_workers, "decode")
                    is not None,
                    pending=self._pending_num_d,
                )
            gated = self._gate_pool_wishes(wishes)
            if "prefill" in gated:
                p_desired, p_gate_reason = gated["prefill"]
                if p_gate_reason is not None:
                    p_reason = p_gate_reason
                    self._diag_load_reason_prefill = p_gate_reason
            if "decode" in gated:
                d_desired, d_gate_reason = gated["decode"]
                if d_gate_reason is not None:
                    d_reason = d_gate_reason
                    self._diag_load_reason_decode = d_gate_reason

        if p_stats:
            self._record_load_scale_up("prefill", self._num_p_workers, p_desired)
            target = self._throughput_scale_down(
                "prefill", self._num_p_workers, p_desired
            )
            if target is not None:
                p_desired = target
        if d_stats:
            self._record_load_scale_up("decode", self._num_d_workers, d_desired)
            target = self._throughput_scale_down(
                "decode", self._num_d_workers, d_desired
            )
            if target is not None:
                d_desired = target

        if self._pending_num_p or self._pending_num_d:
            # Preserve raw intent before budget clamps can turn an up request
            # into a ready-equal value that looks like startup cancellation.
            if p_desired is not None and p_desired > self._num_p_workers:
                p_desired = None
            if d_desired is not None and d_desired > self._num_d_workers:
                d_desired = None

        final_p = p_desired if p_desired is not None else self._num_p_workers
        final_d = d_desired if d_desired is not None else self._num_d_workers

        # Enforce bounds first so "no change" comparison is against the
        # post-floor target, not the raw load decision.  Otherwise a load
        # decision of "no change" would skip the floor and let replicas
        # stay below a throughput-scaling lower bound that was raised on
        # a previous (or same) tick.
        original_p, original_d = final_p, final_d
        # Apply throughput floor first and track the post-floor value so we
        # can attribute later lifts to their real source -- throughput
        # capping is a distinct diagnostic from min_endpoint / global-budget
        # lifts, which should not be labelled "scale_down_capped_by_throughput".
        if self._throughput_lifts("prefill", p_desired, self._num_p_workers):
            final_p = max(final_p, self._throughput_lower_bound_p)
        if self._throughput_lifts("decode", d_desired, self._num_d_workers):
            final_d = max(final_d, self._throughput_lower_bound_d)
        post_floor_p, post_floor_d = final_p, final_d

        final_p = max(final_p, resolve_min_endpoint(self._config, "prefill"))
        final_d = max(final_d, resolve_min_endpoint(self._config, "decode"))
        if self._pending_num_p or self._pending_num_d:
            decision = self._startup_disagg_decision(
                final_p if p_desired is not None else None,
                final_d if d_desired is not None else None,
                source="load",
            )
            held_by = p_gate_reason or d_gate_reason
            if decision is None and held_by is not None:
                self._diag_load_reason = held_by
            return decision
        throughput_lifted_proposal = self._config.enable_throughput_scaling and (
            post_floor_p > original_p or post_floor_d > original_d
        )
        if throughput_lifted_proposal:
            final_p, final_d = self._fit_disagg_throughput_ceiling(final_p, final_d)
        final_p, final_d, budget_reason = self._apply_disagg_scaling_budget(
            final_p, final_d, source="load"
        )

        # Per-component reasons
        def _reason(final: int, original: int, post_floor: int, current: int) -> str:
            # Only classify as throughput-capped when the throughput floor
            # itself lifted the load decision; later min_endpoint / budget
            # adjustments don't count.
            floor_capped = post_floor > original and original < current
            if final > current:
                return "scale_up"
            if final < current:
                return (
                    "scale_down_capped_by_throughput" if floor_capped else "scale_down"
                )
            return "scale_down_capped_by_throughput" if floor_capped else "no_change"

        self._diag_load_reason_prefill = (
            p_reason
            if p_reason == "missing_engine_metadata"
            else _reason(
                final_p,
                original_p,
                post_floor_p,
                self._num_p_workers + self._pending_num_p,
            )
        )
        self._diag_load_reason_decode = (
            d_reason
            if d_reason == "missing_engine_metadata"
            else _reason(
                final_d,
                original_d,
                post_floor_d,
                self._num_d_workers + self._pending_num_d,
            )
        )

        # Aggregate reason: prioritise "most interesting" across components.
        _PRIORITY = {
            "scale_up": 4,
            "scale_down_capped_by_throughput": 3,
            "scale_down": 2,
            "no_change": 1,
        }
        self._diag_load_reason = max(
            (self._diag_load_reason_prefill, self._diag_load_reason_decode),
            key=lambda r: _PRIORITY.get(r or "", 0),
        )
        if budget_reason is not None:
            self._diag_load_reason = budget_reason
        # A pool a gate holds keeps the gate's reason, also on a tick where
        # the other pool changes (the aggregate reason is not affected).
        if p_gate_reason is not None and self._diag_load_reason_prefill == "no_change":
            self._diag_load_reason_prefill = p_gate_reason
        if d_gate_reason is not None and self._diag_load_reason_decode == "no_change":
            self._diag_load_reason_decode = d_gate_reason

        if final_p == self._num_p_workers and final_d == self._num_d_workers:
            logger.info("Load-based scaling: no scaling needed")
            # Restore per-component sub-decision reasons that the
            # aggregation step overwrote with "no_change", so operators
            # can tell which side is stalled (e.g. prefill
            # insufficient_data while decode is fine).
            if p_reason is not None and p_reason != "no_change":
                self._diag_load_reason_prefill = p_reason
            if d_reason is not None and d_reason != "no_change":
                self._diag_load_reason_decode = d_reason
            # Aggregate reason: surface the most informative of the two
            # so the non-per-component Enum/HTML view also reflects it. A
            # gate's hold comes before a sub-decision's reason.
            if budget_reason is None:
                for candidate in (p_gate_reason, d_gate_reason, p_reason, d_reason):
                    if candidate is not None and candidate != "no_change":
                        self._diag_load_reason = candidate
                        break
            if self._config.global_planner_managed_allocation:
                # Preserve measured ready-equal demand, but never manufacture
                # demand for a role whose observation/model was unavailable.
                hold_p = (
                    final_p
                    if p_desired is not None or p_reason in _HOLD_REASONS
                    else None
                )
                hold_d = (
                    final_d
                    if d_desired is not None or d_reason in _HOLD_REASONS
                    else None
                )
                if hold_p is not None or hold_d is not None:
                    return ScalingDecision(num_prefill=hold_p, num_decode=hold_d)
            return None

        logger.info(
            f"Load-based disagg scaling: prefill {self._num_p_workers}->{final_p}, "
            f"decode {self._num_d_workers}->{final_d}"
        )
        return ScalingDecision(num_prefill=final_p, num_decode=final_d)

    def _advance_load_agg(self, obs: FpmObservations) -> Optional[ScalingDecision]:
        fpm_stats = obs.decode
        if not fpm_stats:
            self._diag_load_reason = "no_fpm_data"
            return None
        num_workers = self._num_d_workers

        if self._load_scaling_blocked("decode"):
            logger.info(
                f"Scaling in progress ({num_workers} -> {self._expected_num_d}), observing only"
            )
            self._diag_load_reason = "scaling_in_progress"
            return None
        if not self._reconcile_fpm_worker_count(fpm_stats, num_workers, "agg"):
            self._diag_load_reason = "worker_count_mismatch"
            return None

        easy = self._config.optimization_target != "sla"
        idle_target = self._idle_sla_target(fpm_stats, num_workers, "decode")
        if easy or idle_target is not None:
            desired = (
                idle_target
                if idle_target is not None
                else self._agg_easy_decision(fpm_stats, num_workers)
            )
            held_gate_reason: Optional[str] = None
            if self._load_gates_enabled():
                desired, gate_reason = self._gate_pool_wishes(
                    {
                        "decode": _PoolWish(
                            num_workers,
                            desired,
                            idle=idle_target is not None,
                            pending=self._pending_num_d,
                        )
                    }
                )["decode"]
                if gate_reason is not None:
                    self._diag_load_reason = gate_reason
                if desired is None and idle_target is not None:
                    # A gate held the idle scale-down. Hold at the current
                    # count so that min_endpoint and the throughput lower
                    # bound still apply.
                    held_gate_reason = gate_reason
                    desired = num_workers
            self._record_load_scale_up("decode", num_workers, desired)
            target = self._throughput_scale_down("decode", num_workers, desired)
            if target is not None:
                desired = target
            # For agg easy mode, we directly get a single decision
            # _agg_easy_decision already sets _diag_load_reason before returning None
            if desired is None:
                if (
                    self._config.global_planner_managed_allocation
                    and (
                        self._diag_load_reason == "no_change"
                        or self._diag_load_reason in _GATE_HOLD_REASONS
                    )
                    and not self._pending_num_d
                ):
                    if self._diag_load_reason in _GATE_HOLD_REASONS:
                        held_gate_reason = self._diag_load_reason
                    desired = num_workers
                else:
                    return None

            if (self._pending_num_p or self._pending_num_d) and desired > num_workers:
                return None
            original_desired = desired
            desired = max(desired, resolve_min_endpoint(self._config, "decode"))
            if self._throughput_lifts("decode", original_desired, num_workers):
                desired = max(desired, self._throughput_lower_bound_d)
            desired, budget_reason = self._apply_single_scaling_budget(
                desired,
                "decode",
            )
            if held_gate_reason is not None and desired == num_workers:
                # Still held after the floors: keep the gate's reason. A
                # ready-equal target would cancel startups, so it is emitted
                # only as a Global Planner hold with nothing starting.
                self._diag_load_reason = budget_reason or held_gate_reason
                if (
                    self._config.global_planner_managed_allocation
                    and not self._pending_num_d
                ):
                    return ScalingDecision(num_decode=desired)
                return None

            if desired < num_workers + self._pending_num_d:
                if desired > original_desired:
                    self._diag_load_reason = "scale_down_capped_by_throughput"
                else:
                    self._diag_load_reason = "scale_down"
            elif desired > num_workers:
                self._diag_load_reason = "scale_up"
            else:
                self._diag_load_reason = "no_change"
            if budget_reason is not None:
                self._diag_load_reason = budget_reason

            if (
                idle_target is not None
                and desired == num_workers
                and not self._pending_num_d
                and not self._config.global_planner_managed_allocation
            ):
                return None
            logger.info("Agg load scaling: %s -> %s", num_workers, desired)
            return ScalingDecision(num_decode=desired)

        d_caps = self._capabilities.decode
        max_tokens = d_caps.max_num_batched_tokens if d_caps else None
        self._diag_load_metadata_available["decode"] = (
            bool(max_tokens and max_tokens > 0)
            and self._agg_regression.has_valid_engine_limits()
        )
        if not self._agg_regression.has_sufficient_data():
            logger.info(
                f"Agg perf model: insufficient data "
                f"({self._agg_regression.num_observations}/{self._agg_regression.min_observations})"
            )
            self._diag_load_reason = (
                "insufficient_data"
                if self._diag_load_metadata_available["decode"]
                else "missing_engine_metadata"
            )
            return None

        if not max_tokens or max_tokens <= 0:
            logger.warning(
                "max_num_batched_tokens not available, skipping agg prefill scaling"
            )
            self._diag_load_metadata_available["decode"] = False
            self._diag_load_reason = "missing_engine_metadata"
            self._diag_load_reason_decode = "missing_engine_metadata"
            p_desired = None
        else:
            p_desired = self._agg_prefill_scaling(fpm_stats, num_workers, max_tokens)
        # Capture the prefill sub-decision's reason before _agg_decode_scaling
        # potentially overwrites it. ``scale_down_refused_consolidation`` from
        # either side must survive into the dispatcher's final diagnostic stamp.
        p_refused = self._diag_load_reason == "scale_down_refused_consolidation"
        d_desired = self._agg_decode_scaling(fpm_stats, num_workers)
        d_refused = self._diag_load_reason == "scale_down_refused_consolidation"
        any_refused = p_refused or d_refused

        logger.info(
            f"Agg scaling decisions: prefill={p_desired}, decode={d_desired} (current={num_workers})"
        )

        if p_desired is not None and p_desired > num_workers:
            desired = p_desired
        elif d_desired is not None and d_desired > num_workers:
            desired = d_desired
        elif p_desired is None and d_desired is not None and d_desired < num_workers:
            # Prefill signal unavailable: allow decode-only scale-down.
            desired = d_desired
        elif (
            p_desired is not None
            and p_desired < num_workers
            and d_desired is not None
            and d_desired < num_workers
        ):
            desired = max(p_desired, d_desired)
        else:
            # Load scaling sees "no change" -- but the throughput floor may
            # still require scaling up, so keep processing rather than
            # returning early.
            desired = num_workers

        # Both latency checks at or below the ready count give up the
        # replicas that are still starting.
        cancel_startup = (
            not any_refused
            and self._pending_num_d > 0
            and p_desired is not None
            and d_desired is not None
            and p_desired <= num_workers
            and d_desired <= num_workers
        )
        gate_reason = None
        if self._load_gates_enabled():
            gated_desired, gate_reason = self._gate_pool_wishes(
                {
                    "decode": _PoolWish(
                        num_workers,
                        desired,
                        pending=self._pending_num_d if cancel_startup else 0,
                    )
                }
            )["decode"]
            desired = num_workers if gated_desired is None else gated_desired
            # A wish a gate holds keeps the startups.
            cancel_startup = cancel_startup and gate_reason is None
        # The feedforward target steps an aggregated pool down on the idle
        # path only: it needs every engine idle.
        self._record_load_scale_up("decode", num_workers, desired)

        if (self._pending_num_p or self._pending_num_d) and desired > num_workers:
            return None
        original_desired = desired
        desired = max(desired, resolve_min_endpoint(self._config, "decode"))
        if self._throughput_lifts("decode", original_desired, num_workers):
            desired = max(desired, self._throughput_lower_bound_d)
        desired, budget_reason = self._apply_single_scaling_budget(
            desired,
            "decode",
        )

        # Preserve "load wanted to scale down but floor lifted it" as a
        # distinct diagnostic reason even when the net result is no change.
        floor_capped = desired > original_desired and original_desired < num_workers

        if desired == num_workers and not cancel_startup:
            logger.info("Agg scaling: no scaling needed")
            if budget_reason is not None:
                self._diag_load_reason = budget_reason
            elif any_refused and not floor_capped:
                # A sub-decision actively vetoed scale-down on consolidation
                # safety grounds; surface that distinct from "no_change".
                self._diag_load_reason = "scale_down_refused_consolidation"
            else:
                self._diag_load_reason = (
                    "scale_down_capped_by_throughput" if floor_capped else "no_change"
                )
            if gate_reason is not None and budget_reason is None and not floor_capped:
                self._diag_load_reason = gate_reason
            if (
                self._config.global_planner_managed_allocation
                and not self._pending_num_d
            ):
                return ScalingDecision(num_decode=desired)
            return None

        if desired < num_workers + self._pending_num_d:
            self._diag_load_reason = (
                "scale_down_capped_by_throughput" if floor_capped else "scale_down"
            )
        else:  # desired > num_workers (equality returned above)
            self._diag_load_reason = "scale_up"
        if budget_reason is not None:
            self._diag_load_reason = budget_reason

        logger.info(f"Agg load-based scaling: {num_workers} -> {desired}")
        return ScalingDecision(num_decode=desired)

    # ------------------------------------------------------------------
    # Per-engine latency estimation
    # ------------------------------------------------------------------

    def _prefill_load_decision(
        self, fpm_stats: dict[tuple[str, int], ForwardPassMetrics], num_workers: int
    ) -> Optional[int]:
        idle_target = self._idle_sla_target(fpm_stats, num_workers, "prefill")
        if idle_target is not None:
            return idle_target
        p_caps = self._capabilities.prefill
        max_tokens = p_caps.max_num_batched_tokens if p_caps else None
        self._diag_load_metadata_available["prefill"] = (
            bool(max_tokens and max_tokens > 0)
            and self._prefill_regression.has_valid_engine_limits()
        )
        if not self._prefill_regression.has_sufficient_data():
            logger.info(
                f"TTFT perf model: insufficient data "
                f"({self._prefill_regression.num_observations}/{self._prefill_regression.min_observations})"
            )
            self._diag_load_reason = (
                "insufficient_data"
                if self._diag_load_metadata_available["prefill"]
                else "missing_engine_metadata"
            )
            return None
        if num_workers == 0:
            self._diag_load_reason = "insufficient_data"
            return None

        if not max_tokens or max_tokens <= 0:
            logger.warning(
                "max_num_batched_tokens not available, skipping prefill load scaling"
            )
            self._diag_load_metadata_available["prefill"] = False
            self._diag_load_reason = "missing_engine_metadata"
            return None

        kv_hit_rate = self._last_kv_hit_rate
        sensitivity = self._config.load_scaling_down_sensitivity / 100.0
        consolidation = num_workers / (num_workers - 1) if num_workers > 1 else 1.0

        estimates: list[float] = []
        # Consolidation-aware scale-down: re-predict TTFT with the queue
        # scaled by N/(N-1) and check the *queue-induced* portion against
        # ``(SLA - T_own) * sensitivity``. The new request's own forward-pass
        # time (``T_own``) does not shrink with more workers, so it is
        # excluded from the safety-margin budget.
        can_scale_down = num_workers > 1 or self._pending_startup("prefill") > 0
        consolidation_refused = False
        for label, group in self._prefill_regression.query_groups(fpm_stats):
            queued = max(fpm.queued_requests.sum_prefill_tokens for fpm in group)
            est = self._prefill_regression.estimate_queued_prefill_time(
                group,
                max_num_batched_tokens=max_tokens,
                kv_hit_rate=kv_hit_rate,
            )
            if est is not None:
                est_ms = est * 1000
                estimates.append(est_ms)
                logger.info(
                    f"Prefill engine {label}: estimated TTFT {est_ms:.2f}ms "
                    f"(queued={queued}, "
                    f"avg_isl={self._prefill_regression.avg_isl:.1f}, "
                    f"kv_hit_rate={kv_hit_rate if kv_hit_rate is not None else 'n/a'})"
                )

            if can_scale_down:
                t_own_s = self._prefill_regression.estimate_queued_prefill_time(
                    group,
                    max_num_batched_tokens=max_tokens,
                    kv_hit_rate=kv_hit_rate,
                    queue_scale=0.0,
                )
                if t_own_s is None:
                    can_scale_down = False
                    continue
                t_own_ms = t_own_s * 1000
                queue_budget_ms = (self._config.ttft_ms - t_own_ms) * sensitivity
                if queue_budget_ms <= 0:
                    can_scale_down = False
                    consolidation_refused = True
                    continue
                post_est = self._prefill_regression.estimate_queued_prefill_time(
                    group,
                    max_num_batched_tokens=max_tokens,
                    kv_hit_rate=kv_hit_rate,
                    queue_scale=consolidation,
                )
                if post_est is None:
                    can_scale_down = False
                else:
                    queue_induced_ms = post_est * 1000 - t_own_ms
                    if queue_induced_ms >= queue_budget_ms:
                        can_scale_down = False
                        consolidation_refused = True

        if estimates:
            self._diag_estimated_ttft_ms = max(estimates)

        decision = self._scale_decision(
            estimates,
            self._config.ttft_ms,
            num_workers,
            "prefill TTFT",
            resolve_min_endpoint(self._config, "prefill"),
            can_scale_down=can_scale_down,
        )
        if decision is None and consolidation_refused:
            self._diag_load_reason = "scale_down_refused_consolidation"
        return decision

    def _decode_load_decision(
        self, fpm_stats: dict[tuple[str, int], ForwardPassMetrics], num_workers: int
    ) -> Optional[int]:
        idle_target = self._idle_sla_target(fpm_stats, num_workers, "decode")
        if idle_target is not None:
            return idle_target
        self._diag_load_metadata_available[
            "decode"
        ] = self._decode_regression.has_valid_engine_limits()
        if not self._decode_regression.has_sufficient_data():
            logger.info(
                f"ITL perf model: insufficient data "
                f"({self._decode_regression.num_observations}/{self._decode_regression.min_observations})"
            )
            self._diag_load_reason = (
                "insufficient_data"
                if self._diag_load_metadata_available["decode"]
                else "missing_engine_metadata"
            )
            return None
        if num_workers == 0:
            self._diag_load_reason = "insufficient_data"
            return None

        sensitivity = self._config.load_scaling_down_sensitivity / 100.0
        consolidation = num_workers / (num_workers - 1) if num_workers > 1 else 1.0
        d_caps = self._capabilities.decode
        max_kv = d_caps.max_kv_tokens if d_caps else None
        accept_length = self._current_decode_accept_length()

        estimates: list[float] = []
        # Consolidation-aware scale-down. Two safety checks per worker:
        #  1. Hard cache-feasibility: post-consolidation KV must fit within
        #     ``max_kv_tokens``. Exceeding the cache forces request queueing
        #     / block eviction, a non-linear regime the perf model cannot
        #     model, so refuse outright when crossed.
        #  2. SLA check: predicted ITL at the survivor's post-consolidation KV
        #     must stay within ``SLA * sensitivity``. Decouples from cache
        #     size -- engines often saturate latency well before cache.
        can_scale_down = num_workers > 1 or self._pending_startup("decode") > 0
        consolidation_refused = False
        for label, group in self._decode_regression.query_groups(fpm_stats):
            sched_kv = max(fpm.scheduled_requests.sum_decode_kv_tokens for fpm in group)
            queued_kv = max(fpm.queued_requests.sum_decode_kv_tokens for fpm in group)
            est = self._decode_regression.estimate_scheduled_decode_itl(
                group,
                include_queued_decode=True,
            )
            if est is not None:
                est_ms = est * 1000 / accept_length
                estimates.append(est_ms)
                logger.info(
                    f"Decode engine {label}: estimated ITL {est_ms:.2f}ms "
                    f"(sched_kv={sched_kv}, queued_kv={queued_kv}, "
                    f"accept_length={accept_length:.2f})"
                )

            if can_scale_down:
                post_sched_kv = int((sched_kv + queued_kv) * consolidation)
                # (1) cache feasibility
                if max_kv is not None and max_kv > 0 and post_sched_kv >= max_kv:
                    can_scale_down = False
                    consolidation_refused = True
                    continue
                # (2) SLA check via perf model at post-consolidation kv
                post_itl = self._decode_regression.estimate_scheduled_decode_itl(
                    group,
                    decode_scale=consolidation,
                    include_queued_decode=True,
                )
                if post_itl is None:
                    can_scale_down = False
                elif (
                    post_itl * 1000 / accept_length >= self._config.itl_ms * sensitivity
                ):
                    can_scale_down = False
                    consolidation_refused = True

        if estimates:
            self._diag_estimated_itl_ms = max(estimates)

        decision = self._scale_decision(
            estimates,
            self._config.itl_ms,
            num_workers,
            "decode ITL",
            resolve_min_endpoint(self._config, "decode"),
            can_scale_down=can_scale_down,
        )
        if decision is None and consolidation_refused:
            self._diag_load_reason = "scale_down_refused_consolidation"
        return decision

    def _agg_prefill_scaling(
        self,
        fpm_stats: dict[tuple[str, int], ForwardPassMetrics],
        num_workers: int,
        max_tokens: int,
    ) -> Optional[int]:
        if not self._agg_regression.has_live_prefill:
            # Without an FPM-based estimate the TTFT the frontend observed
            # is the only TTFT evidence there is
            # (burst_scaling.load.observed_latency).
            if self._scale_up_triggered([], self._config.ttft_ms, "agg TTFT"):
                return num_workers + 1
            # Hold the pool while TTFT is unknown; a missing sub-decision
            # would allow decode alone to authorize shrinking the shared pool.
            self._diag_load_reason = "scale_down_refused_consolidation"
            return num_workers

        kv_hit_rate = self._last_kv_hit_rate
        sensitivity = self._config.load_scaling_down_sensitivity / 100.0
        consolidation = num_workers / (num_workers - 1) if num_workers > 1 else 1.0

        estimates: list[float] = []
        # Agg-prefill consolidation: queued prefill and decode KV are both
        # absorbed by the survivor (scale both by N/(N-1)). Sensitivity is
        # applied only to the queue-induced portion of TTFT -- ``T_own`` (a
        # zero-queue prefill at the post-consolidation decode_kv) is treated
        # as the fixed cost the new request must pay regardless of N.
        can_scale_down = num_workers > 1 or self._pending_startup("decode") > 0
        consolidation_refused = False
        for _label, group in self._agg_regression.query_groups(fpm_stats):
            # Pre-consolidation prediction uses scheduled-only decode load.
            # Queued decode is modeled only in the consolidation check below.
            est = self._agg_regression.estimate_queued_prefill_time(
                group,
                max_num_batched_tokens=max_tokens,
                kv_hit_rate=kv_hit_rate,
            )
            if est is not None:
                estimates.append(est * 1000)

            if can_scale_down:
                # Post-consolidation: survivors inherit both the killed
                # worker's scheduled AND its queued decode KV (queued
                # migrates and eventually schedules). Use the combined
                # backlog for the steady-state prediction so we don't
                # under-estimate the survivor's prefill TTFT.
                t_own_post = self._agg_regression.estimate_queued_prefill_time(
                    group,
                    max_num_batched_tokens=max_tokens,
                    kv_hit_rate=kv_hit_rate,
                    queue_scale=0.0,
                    decode_scale=consolidation,
                    include_queued_decode=True,
                )
                post_est = self._agg_regression.estimate_queued_prefill_time(
                    group,
                    max_num_batched_tokens=max_tokens,
                    kv_hit_rate=kv_hit_rate,
                    queue_scale=consolidation,
                    decode_scale=consolidation,
                    include_queued_decode=True,
                )
                if t_own_post is None or post_est is None:
                    can_scale_down = False
                else:
                    t_own_ms = t_own_post * 1000
                    queue_budget_ms = (self._config.ttft_ms - t_own_ms) * sensitivity
                    queue_induced_ms = post_est * 1000 - t_own_ms
                    if queue_budget_ms <= 0 or queue_induced_ms >= queue_budget_ms:
                        can_scale_down = False
                        consolidation_refused = True

        if estimates:
            self._diag_estimated_ttft_ms = max(estimates)

        decision = self._scale_decision(
            estimates,
            self._config.ttft_ms,
            num_workers,
            "agg TTFT",
            resolve_min_endpoint(self._config, "decode"),
            can_scale_down=can_scale_down,
        )
        if decision is None and consolidation_refused:
            self._diag_load_reason = "scale_down_refused_consolidation"
            # Return num_workers (not None) so ``_advance_load_agg`` does NOT
            # mistake the safety refusal for a missing prefill signal and grant
            # decode-only scale-down via its line 327 fallback.
            return num_workers
        return decision

    def _agg_decode_scaling(
        self,
        fpm_stats: dict[tuple[str, int], ForwardPassMetrics],
        num_workers: int,
    ) -> Optional[int]:
        sensitivity = self._config.load_scaling_down_sensitivity / 100.0
        consolidation = num_workers / (num_workers - 1) if num_workers > 1 else 1.0
        d_caps = self._capabilities.decode
        max_kv = d_caps.max_kv_tokens if d_caps else None
        accept_length = self._current_decode_accept_length()
        # "expected" estimates the mean over decode passes with and without
        # prefill, instead of a pass that carries a typical prefill.
        expected_itl = self._config.load_agg_itl_estimate == "expected"

        estimates: list[float] = []
        # Agg-decode consolidation. Combined cache pressure (sched_decode_kv
        # + queued_decode_kv + queued_prefill_tokens, since queued prefill
        # eventually becomes decode KV) scaled by N/(N-1). Two safety checks:
        #  1. Hard cache-feasibility against ``max_kv_tokens`` (the perf model
        #     can't model block eviction past the cache).
        #  2. SLA check via ``estimate_scheduled_decode_itl`` at the
        #     post-consolidation combined kv.
        can_scale_down = num_workers > 1 or self._pending_startup("decode") > 0
        consolidation_refused = False
        for _label, group in self._agg_regression.query_groups(fpm_stats):
            sched_kv = max(fpm.scheduled_requests.sum_decode_kv_tokens for fpm in group)
            queued_kv = max(fpm.queued_requests.sum_decode_kv_tokens for fpm in group)
            queued_prefill = max(
                fpm.queued_requests.sum_prefill_tokens for fpm in group
            )
            est = self._agg_regression.estimate_scheduled_decode_itl(
                group,
                include_queued_decode=True,
                expected=expected_itl,
            )
            if est is not None:
                estimates.append(est * 1000 / accept_length)

            if can_scale_down:
                post_combined_kv = int(
                    (sched_kv + queued_kv + queued_prefill) * consolidation
                )
                # (1) cache feasibility
                if max_kv is not None and max_kv > 0 and post_combined_kv >= max_kv:
                    can_scale_down = False
                    consolidation_refused = True
                    continue
                # (2) SLA check via perf model at post-consolidation combined kv
                post_itl = self._agg_regression.estimate_scheduled_decode_itl(
                    group,
                    decode_scale=consolidation,
                    include_queued_decode=True,
                    include_queued_prefill_as_kv=True,
                    expected=expected_itl,
                )
                if post_itl is None:
                    can_scale_down = False
                elif (
                    post_itl * 1000 / accept_length >= self._config.itl_ms * sensitivity
                ):
                    can_scale_down = False
                    consolidation_refused = True

        if estimates:
            self._diag_estimated_itl_ms = max(estimates)

        decision = self._scale_decision(
            estimates,
            self._config.itl_ms,
            num_workers,
            "agg ITL",
            resolve_min_endpoint(self._config, "decode"),
            can_scale_down=can_scale_down,
        )
        if decision is None and consolidation_refused:
            self._diag_load_reason = "scale_down_refused_consolidation"
            # Return num_workers (not None) so ``_advance_load_agg`` does NOT
            # mistake the safety refusal for a missing decode signal in its
            # combine logic.
            return num_workers
        return decision

    # ------------------------------------------------------------------
    # Easy-mode decision methods (optimization_target != "sla")
    # ------------------------------------------------------------------

    def _consolidation_safe_easy_target(
        self, desired: int, ready: int, values: list[float], up_threshold: float
    ) -> int:
        # Cancel startup without removing the last ready FPM publisher.
        desired = max(desired, min(ready, 1))
        # Do not drain a serving worker if redistributing its load would
        # immediately trigger scale-up. Keep this guard after startup settles
        # too; otherwise cancelling pending capacity only delays oscillation.
        if 0 < desired < ready:
            if max(values) * ready / desired >= up_threshold:
                return ready
        return desired

    def _prefill_easy_decision(
        self, fpm_stats: dict[tuple[str, int], ForwardPassMetrics], num_workers: int
    ) -> Optional[int]:
        if num_workers == 0:
            self._diag_load_reason = "insufficient_data"
            return None

        target = self._config.optimization_target
        is_load = target == "load"
        is_latency = target == "latency"

        values: list[float] = []
        if is_load:
            self._diag_load_metadata_available["prefill"] = True
            up_thresh = self._config.prefill_scale_up_queue_tokens
            down_thresh = self._config.prefill_scale_down_queue_tokens
            if up_thresh is None or down_thresh is None:
                logger.warning(
                    "prefill load thresholds not available, skipping prefill scaling"
                )
                self._diag_load_reason = "insufficient_data"
                return None
            for (wid, dp), fpm in fpm_stats.items():
                queued = fpm.queued_requests.sum_prefill_tokens
                values.append(float(queued))
                logger.info(
                    f"Load prefill {wid}:dp{dp}: queued={queued}, "
                    f"scale_up_tokens={up_thresh}, scale_down_tokens={down_thresh}"
                )
        else:
            p_caps = self._capabilities.prefill
            ctx_len = p_caps.context_length if p_caps else None
            if not ctx_len or ctx_len <= 0:
                logger.warning(
                    "context_length not available, skipping easy prefill scaling"
                )
                self._diag_load_metadata_available["prefill"] = False
                self._diag_load_reason = "missing_engine_metadata"
                return None

            self._diag_load_metadata_available["prefill"] = True
            up_thresh = (
                _PREFILL_LATENCY_SCALE_UP
                if is_latency
                else _PREFILL_THROUGHPUT_SCALE_UP
            )
            down_thresh = (
                _PREFILL_LATENCY_SCALE_DOWN
                if is_latency
                else _PREFILL_THROUGHPUT_SCALE_DOWN
            )

            for (wid, dp), fpm in fpm_stats.items():
                queued = fpm.queued_requests.sum_prefill_tokens
                ratio = queued / ctx_len
                values.append(ratio)
                logger.info(
                    f"Easy prefill {wid}:dp{dp}: queued={queued}, "
                    f"context_length={ctx_len}, ratio={ratio:.3f}"
                )

        if not values:
            self._diag_load_reason = "insufficient_data"
            return None

        # Scale up if ANY engine above threshold
        if any(v >= up_thresh for v in values):
            logger.info(
                f"Easy prefill: engine(s) above scale-up threshold "
                f"({up_thresh}), scaling up to {num_workers + 1}"
            )
            return num_workers + 1

        # Scale down if ALL engines below threshold
        if num_workers > 1 or self._pending_startup("prefill"):
            if is_load:
                if all(v <= down_thresh for v in values):
                    desired = max(
                        num_workers - 1,
                        resolve_min_endpoint(self._config, "prefill"),
                    )
                    logger.info(
                        f"Load prefill: all engines at or below scale-down "
                        f"threshold ({down_thresh}), -> {desired}"
                    )
                    return self._consolidation_safe_easy_target(
                        desired, num_workers, values, up_thresh
                    )
            elif is_latency:
                # For latency mode, scale down when ALL queues are empty
                if all(v <= down_thresh for v in values):
                    desired = max(
                        num_workers - 1,
                        resolve_min_endpoint(self._config, "prefill"),
                    )
                    logger.info(
                        f"Easy prefill: all engines at zero queue, -> {desired}"
                    )
                    return self._consolidation_safe_easy_target(
                        desired, num_workers, values, up_thresh
                    )
            else:
                if all(v < down_thresh for v in values):
                    desired = max(
                        num_workers - 1,
                        resolve_min_endpoint(self._config, "prefill"),
                    )
                    logger.info(
                        f"Easy prefill: all engines below scale-down threshold "
                        f"({down_thresh}), -> {desired}"
                    )
                    return self._consolidation_safe_easy_target(
                        desired, num_workers, values, up_thresh
                    )

        self._diag_load_reason = "no_change"
        return None

    def _decode_easy_decision(
        self, fpm_stats: dict[tuple[str, int], ForwardPassMetrics], num_workers: int
    ) -> Optional[int]:
        d_caps = self._capabilities.decode
        max_kv = d_caps.max_kv_tokens if d_caps else None
        if not max_kv or max_kv <= 0:
            logger.warning("max_kv_tokens not available, skipping easy decode scaling")
            self._diag_load_metadata_available["decode"] = False
            self._diag_load_reason = "missing_engine_metadata"
            return None
        self._diag_load_metadata_available["decode"] = True
        if num_workers == 0:
            self._diag_load_reason = "insufficient_data"
            return None

        target = self._config.optimization_target
        is_load = target == "load"
        is_latency = target == "latency"
        if is_load:
            if (
                self._config.decode_scale_up_kv_rate is None
                or self._config.decode_scale_down_kv_rate is None
            ):
                logger.warning(
                    "decode load thresholds not available, skipping decode scaling"
                )
                self._diag_load_reason = "insufficient_data"
                return None
            up_thresh = self._config.decode_scale_up_kv_rate / 100.0
            down_thresh = self._config.decode_scale_down_kv_rate / 100.0
        else:
            up_thresh = (
                _DECODE_LATENCY_SCALE_UP if is_latency else _DECODE_THROUGHPUT_SCALE_UP
            )
            down_thresh = (
                _DECODE_LATENCY_SCALE_DOWN
                if is_latency
                else _DECODE_THROUGHPUT_SCALE_DOWN
            )

        utils: list[float] = []
        for (wid, dp), fpm in fpm_stats.items():
            sched_kv = fpm.scheduled_requests.sum_decode_kv_tokens
            queued_kv = fpm.queued_requests.sum_decode_kv_tokens
            util = (sched_kv + queued_kv) / max_kv
            utils.append(util)
            logger.info(
                f"Easy decode {wid}:dp{dp}: sched_kv={sched_kv}, "
                f"queued_kv={queued_kv}, max_kv={max_kv}, util={util:.3f}"
            )

        if not utils:
            self._diag_load_reason = "insufficient_data"
            return None

        if any(u >= up_thresh if is_load else u > up_thresh for u in utils):
            logger.info(
                f"Easy decode: engine(s) above scale-up threshold "
                f"({up_thresh}), scaling up to {num_workers + 1}"
            )
            return num_workers + 1

        scale_down = (
            all(u <= down_thresh for u in utils)
            if is_load
            else all(u < down_thresh for u in utils)
        )
        if (num_workers > 1 or self._pending_startup("decode")) and scale_down:
            desired = max(num_workers - 1, resolve_min_endpoint(self._config, "decode"))
            logger.info(
                f"Easy decode: all engines below scale-down threshold "
                f"({down_thresh}), -> {desired}"
            )
            return self._consolidation_safe_easy_target(
                desired, num_workers, utils, up_thresh
            )

        self._diag_load_reason = "no_change"
        return None

    def _agg_easy_decision(
        self, fpm_stats: dict[tuple[str, int], ForwardPassMetrics], num_workers: int
    ) -> Optional[int]:
        """Easy-mode decision for agg: uses combined KV utilization including queued prefill."""
        d_caps = self._capabilities.decode
        max_kv = d_caps.max_kv_tokens if d_caps else None
        if not max_kv or max_kv <= 0:
            logger.warning("max_kv_tokens not available, skipping easy agg scaling")
            self._diag_load_metadata_available["decode"] = False
            self._diag_load_reason = "missing_engine_metadata"
            return None
        self._diag_load_metadata_available["decode"] = True
        if num_workers == 0:
            self._diag_load_reason = "insufficient_data"
            return None

        target = self._config.optimization_target
        is_load = target == "load"
        is_latency = target == "latency"
        if is_load:
            if (
                self._config.decode_scale_up_kv_rate is None
                or self._config.decode_scale_down_kv_rate is None
            ):
                logger.warning(
                    "decode load thresholds not available, skipping agg scaling"
                )
                self._diag_load_reason = "insufficient_data"
                return None
            up_thresh = self._config.decode_scale_up_kv_rate / 100.0
            down_thresh = self._config.decode_scale_down_kv_rate / 100.0
        else:
            up_thresh = (
                _DECODE_LATENCY_SCALE_UP if is_latency else _DECODE_THROUGHPUT_SCALE_UP
            )
            down_thresh = (
                _DECODE_LATENCY_SCALE_DOWN
                if is_latency
                else _DECODE_THROUGHPUT_SCALE_DOWN
            )

        utils: list[float] = []
        for (wid, dp), fpm in fpm_stats.items():
            sched_kv = fpm.scheduled_requests.sum_decode_kv_tokens
            queued_kv = fpm.queued_requests.sum_decode_kv_tokens
            queued_prefill = fpm.queued_requests.sum_prefill_tokens
            util = (sched_kv + queued_kv + queued_prefill) / max_kv
            utils.append(util)
            logger.info(
                f"Easy agg {wid}:dp{dp}: sched_kv={sched_kv}, queued_kv={queued_kv}, "
                f"queued_prefill={queued_prefill}, max_kv={max_kv}, util={util:.3f}"
            )

        if not utils:
            self._diag_load_reason = "insufficient_data"
            return None

        if any(u >= up_thresh if is_load else u > up_thresh for u in utils):
            logger.info(
                f"Easy agg: engine(s) above scale-up threshold "
                f"({up_thresh}), scaling up to {num_workers + 1}"
            )
            return num_workers + 1

        scale_down = (
            all(u <= down_thresh for u in utils)
            if is_load
            else all(u < down_thresh for u in utils)
        )
        if (num_workers > 1 or self._pending_startup("decode")) and scale_down:
            desired = max(num_workers - 1, resolve_min_endpoint(self._config, "decode"))
            logger.info(
                f"Easy agg: all engines below scale-down threshold "
                f"({down_thresh}), -> {desired}"
            )
            return self._consolidation_safe_easy_target(
                desired, num_workers, utils, up_thresh
            )

        self._diag_load_reason = "no_change"
        return None

    # ------------------------------------------------------------------
    # SLA-based per-engine latency estimation
    # ------------------------------------------------------------------

    def _scale_decision(
        self,
        estimates: list[float],
        sla: float,
        num_workers: int,
        label: str,
        min_endpoint: int,
        *,
        can_scale_down: bool,
    ) -> Optional[int]:
        """Combine scale-up (latency > SLA on every worker) with the
        caller-precomputed ``can_scale_down`` signal.

        Scale-down checks live in the per-component decision functions because
        they are consolidation-aware:

        - prefill / agg-prefill: re-predict TTFT with ``queued * N/(N-1)``
          (and ``current_decode_kv * N/(N-1)`` for agg) so the new request's
          own compute time is not double-counted.
        - decode / agg-decode: per-worker KV utilisation * ``N/(N-1)`` against
          ``sensitivity`` (i.e. fraction of full cache).

        Both refuse the scale-down when the predicted post-survival metric
        exceeds ``sensitivity``-fraction of capacity, fixing the 2->1
        oscillation where flat-fraction thresholds let scale-down through but
        the survivor immediately violates SLA.
        """
        if not estimates:
            # Without an engine estimate the latency the frontend observed
            # is the only evidence there is
            # (burst_scaling.load.observed_latency).
            if self._scale_up_triggered([], sla, label):
                logger.info(
                    "Load-based %s: observed latency above SLA, scaling up to %s",
                    label,
                    num_workers + 1,
                )
                return num_workers + 1
            self._diag_load_reason = "insufficient_data"
            return None

        logger.info(
            f"Load-based {label}: workers={num_workers}, sla={sla:.1f}ms, "
            f"estimates={[f'{t:.1f}' for t in estimates]}"
        )

        if self._scale_up_triggered(estimates, sla, label):
            scope = "ALL" if all(t > sla for t in estimates) else "observed latency"
            logger.info(
                "Load-based %s: %s above SLA, scaling up to %s",
                label,
                scope,
                num_workers + 1,
            )
            return num_workers + 1

        if can_scale_down and self._scale_down_allowed(
            num_workers, "prefill" if label.startswith("prefill") else "decode"
        ):
            desired = max(num_workers - 1, min_endpoint)
            logger.info(
                f"Load-based {label}: post-consolidation prediction within "
                f"sensitivity, -> {desired}"
            )
            return desired

        self._diag_load_reason = "no_change"
        return None

    # ------------------------------------------------------------------
    # Load gates
    # ------------------------------------------------------------------

    def _load_gates_enabled(self) -> bool:
        cfg = self._config
        return (
            cfg.load_scale_cooldown_seconds > 0
            or cfg.load_scale_reversal_cooldown_seconds > 0
            or cfg.load_scale_down_min_completion_ratio is not None
            or cfg.load_scale_down_spacing_request_factor > 0
            or cfg.load_scale_down_hold_share_ticks > 0
            or cfg.prefill_scale_down_min_kv_hit_rate is not None
        )

    def _pool_gpu_cost(self, component: str) -> int:
        """GPUs of one replica of the pool; an unknown cost counts as one."""
        caps = (
            self._capabilities.prefill
            if component == "prefill"
            else self._capabilities.decode
        )
        gpu = caps.resolved_gpu_cost_per_replica if caps is not None else None
        if gpu is None:
            gpu = (
                self._config.prefill_engine_num_gpu
                if component == "prefill"
                else self._config.decode_engine_num_gpu
            )
        return max(1, int(gpu or 1))

    def _ready_fleet_gpus(self) -> int:
        """GPUs of the currently ready fleet across the pools of this mode."""
        gpus = 0
        if self._has_prefill:
            gpus += self._num_p_workers * self._pool_gpu_cost("prefill")
        if self._has_decode:
            gpus += self._num_d_workers * self._pool_gpu_cost("decode")
        return gpus

    def _prefill_cold_wave_vetoed(self) -> bool:
        """True when the current load tick observed a finite KV hit rate
        strictly below ``prefill_scale_down_min_kv_hit_rate``. Missing or
        non-finite readings fail open without falling back to the retained
        ``_last_kv_hit_rate`` used by SLA prediction."""
        min_kv_hit = self._config.prefill_scale_down_min_kv_hit_rate
        kv_hit = self._current_load_kv_hit_rate
        return (
            min_kv_hit is not None
            and kv_hit is not None
            and math.isfinite(kv_hit)
            and kv_hit < min_kv_hit
        )

    def _gate_pool_wishes(
        self, wishes: dict[str, _PoolWish]
    ) -> dict[str, tuple[Optional[int], Optional[str]]]:
        """Apply the load gates to the raw per-pool load sub-decisions.

        Returns ``(desired, reason)`` per pool: ``desired`` is None when the
        pool holds, ``reason`` names the gate that held it. Order on a
        reduction: in-flight veto, prefill cold-wave KV hit-rate veto, spacing,
        fleet-share hold (an idle pool skips all four); then the pool's
        cooldown and opposite-direction reversal hysteresis cooldown on any
        change that is left.
        """
        cfg = self._config
        self._load_gate_pools.update(wishes)
        fleet_gpus = self._ready_fleet_gpus()
        out: dict[str, tuple[Optional[int], Optional[str]]] = {
            pool: (wish.desired, None) for pool, wish in wishes.items()
        }

        # In-flight work still growing (arrivals outpace completions): the
        # fleet has not seen its steady-state load yet, so do not shrink it.
        inflight_growing = False
        min_ratio = cfg.load_scale_down_min_completion_ratio
        if min_ratio is not None:
            flow = self.recent_request_flow()
            if flow is not None:
                arrivals, completions = flow
                inflight_growing = (
                    arrivals >= _INFLIGHT_VETO_MIN_ARRIVALS
                    and completions < min_ratio * arrivals
                )
        # Cold-prompt wave (current tick's observed KV hit rate below threshold):
        # protect prefill capacity from premature scale-down before/during a miss burst.
        prefill_cold_wave = self._prefill_cold_wave_vetoed()
        now_s = self._clock_now_s
        # A removed replica drains for about one request lifetime while it is
        # still charged: space scale-downs of a pool accordingly.
        down_spacing_s = 0.0
        request_duration_s = self._request_flow.mean_duration_s
        if (
            cfg.load_scale_down_spacing_request_factor > 0
            and request_duration_s is not None
        ):
            down_spacing_s = min(
                cfg.load_scale_down_spacing_request_factor * request_duration_s,
                _REQUEST_DURATION_CAP_S,
            )
        for pool, wish in wishes.items():
            if not wish.reduces:
                self._load_down_streak[pool] = 0
                continue
            if inflight_growing and not wish.idle:
                self._load_down_streak[pool] = 0
                out[pool] = (None, "scale_down_refused_inflight_growing")
                continue
            if pool == "prefill" and prefill_cold_wave and not wish.idle:
                self._load_down_streak[pool] = 0
                out[pool] = (None, "scale_down_refused_low_kv_hit_rate")
                continue
            if (
                down_spacing_s > 0
                and now_s is not None
                and not wish.idle
                and now_s < self._last_scale_down_s[pool] + down_spacing_s - 1e-9
            ):
                self._load_down_streak[pool] = 0
                out[pool] = (None, "scale_down_spacing")
                continue
            self._load_down_streak[pool] += 1
            # One replica is a small share of a large fleet's GPUs: holding
            # it a few ticks costs little, shedding it on one noisy latency
            # check costs requests their SLA. An idle pool goes at once.
            hold_ticks = (
                0
                if wish.idle
                else int(
                    cfg.load_scale_down_hold_share_ticks
                    * fleet_gpus
                    / self._pool_gpu_cost(pool)
                    + 1e-9
                )
            )
            if self._load_down_streak[pool] < hold_ticks:
                out[pool] = (None, "scale_down_pending_consecutive")

        for pool, wish in wishes.items():
            desired = out[pool][0]
            if desired is None or now_s is None:
                continue
            if desired > wish.num_workers:
                wish_dir = 1
            elif wish.reduces:
                wish_dir = -1
            else:
                continue
            if now_s < self._load_cooldown_until_s[pool] - 1e-9:
                out[pool] = (None, "scale_cooldown")
                continue
            if (
                cfg.load_scale_reversal_cooldown_seconds > 0
                and self._load_last_direction[pool] == -wish_dir
                and now_s
                < self._load_last_direction_s[pool]
                + cfg.load_scale_reversal_cooldown_seconds
                - 1e-9
            ):
                out[pool] = (None, "scale_reversal_cooldown")

        for pool, (_, reason) in out.items():
            if reason is not None:
                logger.debug(
                    "Load gate %s holds the %s pool at %s replicas (wish %s)",
                    reason,
                    pool,
                    wishes[pool].num_workers,
                    wishes[pool].desired,
                )
        return out

    def _warn_request_flow_never_fed(self) -> None:
        """Warn once when a gate that reads the request flow runs without it.

        Only a host that fills ``TickInput.request_flow`` feeds it: a live
        planner on its throughput ticks, replay on every tick. Without it
        the in-flight veto and the scale-down spacing never apply.
        """
        cfg = self._config
        if self._request_flow_warned or self._request_flow.fed:
            return
        if (
            cfg.load_scale_down_min_completion_ratio is None
            and cfg.load_scale_down_spacing_request_factor <= 0
        ):
            return
        grace_s = max(
            _REQUEST_FLOW_GRACE_S, 2 * cfg.throughput_adjustment_interval_seconds
        )
        if (
            self._clock_now_s is None
            or self._clock_start_s is None
            or self._clock_now_s - self._clock_start_s < grace_s
        ):
            return
        self._request_flow_warned = True
        logger.warning(
            "load_scale_down_min_completion_ratio or "
            "load_scale_down_spacing_request_factor is set but the planner "
            "has received no request flow in the first %.0f s: the in-flight "
            "veto and the scale-down spacing are off until it does. A live "
            "planner reads the flow with the traffic metrics of throughput "
            "scaling (enable_throughput_scaling) and has none while the "
            "started or the completed request count returns no data",
            grace_s,
        )

    def _after_load_decision(self, decision: Optional[ScalingDecision]) -> None:
        """Start the clocks of the pools an emitted change moves.

        That is the cooldown of each pool that load scaling changes and the
        spacing clock of each pool the change shrinks; the scale-down streaks
        start over. A change is measured against the ready replicas plus the
        ones still starting.
        """
        starting = self._pending_num_p + self._pending_num_d
        moved = (
            {
                pool: target - current
                for pool, target, current in (
                    (
                        "prefill",
                        decision.num_prefill,
                        self._num_p_workers + self._pending_num_p,
                    ),
                    (
                        "decode",
                        decision.num_decode,
                        self._num_d_workers + self._pending_num_d,
                    ),
                )
                if target is not None and target != current
            }
            if decision is not None
            else {}
        )
        # A step to the throughput target is not a change of the load loop.
        by_load = set(moved) - self._settle_throughput_scale_down(moved)
        # "Consecutive" means consecutive load ticks: a pool the gates did not
        # evaluate on this tick (no FPM data, worker-count mismatch, scaling
        # in progress, pool without FPMs) starts its streak over.
        for pool in self._load_down_streak:
            if pool not in self._load_gate_pools:
                self._load_down_streak[pool] = 0
        if not moved:
            return
        # Under Global Planner managed allocation a reduction records the
        # gate state it starts from: ``_reconcile_dropped_load_change``
        # restores it when the reduction is not granted by the next load tick.
        keeps_gates = self._config.global_planner_managed_allocation and any(
            delta < 0 for delta in moved.values()
        )
        streak_before = dict(self._load_down_streak) if keeps_gates else None
        spacing_before = dict(self._last_scale_down_s) if keeps_gates else None
        self._load_down_streak = {"prefill": 0, "decode": 0}
        if self._clock_now_s is None:
            return
        for pool, delta in moved.items():
            if delta < 0:
                self._last_scale_down_s[pool] = self._clock_now_s
        starts_cooldown = bool(by_load) and (
            self._config.load_scale_cooldown_seconds > 0
        )
        starts_reversal = bool(by_load) and (
            self._config.load_scale_reversal_cooldown_seconds > 0
        )
        # A change emitted while replicas are starting does not roll back
        # cooldown/spacing/hold because a cancelled startup leaves ready counts
        # unchanged, but reversal direction tracks total allocation so a
        # deferred or dropped startup reduction cannot leave a false -1
        # direction that delays a later scale-up.
        if not starting and (starts_cooldown or starts_reversal or keeps_gates):
            self._load_emitted_from = EmittedLoadChange(
                ready_prefill=self._num_p_workers,
                ready_decode=self._num_d_workers,
                cooldown_until_s=dict(self._load_cooldown_until_s),
                last_direction=(
                    dict(self._load_last_direction) if starts_reversal else None
                ),
                last_direction_s=(
                    dict(self._load_last_direction_s) if starts_reversal else None
                ),
                down_streak=streak_before,
                last_scale_down_s=spacing_before,
            )
        elif starting and starts_reversal:
            totals_before = {
                "prefill": self._num_p_workers + self._pending_num_p,
                "decode": self._num_d_workers + self._pending_num_d,
            }
            self._load_emitted_from = EmittedLoadChange(
                ready_prefill=self._num_p_workers,
                ready_decode=self._num_d_workers,
                cooldown_until_s=None,
                last_direction=dict(self._load_last_direction),
                last_direction_s=dict(self._load_last_direction_s),
                startup_reduction_totals={
                    pool: totals_before[pool] for pool in by_load
                },
            )
        if starts_cooldown:
            # Per pool: a change of one pool does not hold the other.
            until_s = self._clock_now_s + self._config.load_scale_cooldown_seconds
            for pool in by_load:
                self._load_cooldown_until_s[pool] = until_s
        if starts_reversal:
            for pool in by_load:
                self._load_last_direction[pool] = 1 if moved[pool] > 0 else -1
                self._load_last_direction_s[pool] = self._clock_now_s

    # ------------------------------------------------------------------
    # Throughput next to the load loop: lower bound and feedforward
    # ------------------------------------------------------------------

    def _decode_gated(self, pool: str) -> bool:
        """``pool`` is a decode pool, not the aggregated one: the feedforward
        mode lifts or steps it only while its requests fit in one throughput
        interval (``_decode_residence_ok``)."""
        return pool == "decode" and self._config.mode != "agg"

    def _throughput_lifts(
        self,
        pool: Literal["prefill", "decode"],
        desired: Optional[int],
        num_workers: int,
    ) -> bool:
        """The throughput lower bound applies to ``pool`` on this load tick.

        Floor mode: always. Feedforward: only when the load decision after
        the gates (``desired``) scales the pool up beyond ``min_endpoint``,
        or the demand of the last throughput tick rose by one replica's
        share; never for a decode pool whose requests outlast the interval.
        """
        if not self._config.enable_throughput_scaling:
            return False
        if self._config.throughput_mode != "feedforward":
            return True
        if self._decode_gated(pool) and not self._decode_residence_ok():
            return False
        return (
            desired is not None
            and desired > max(num_workers, resolve_min_endpoint(self._config, pool))
        ) or self._throughput_pools[pool].demand_rose

    def _feedforward_acts_on(self, pool: str) -> bool:
        """The feedforward mode is on and may step ``pool``: a decode pool
        only while its requests fit in one throughput interval."""
        return self._config.throughput_mode == "feedforward" and not (
            self._decode_gated(pool) and not self._decode_residence_ok()
        )

    def _record_load_scale_up(
        self,
        pool: Literal["prefill", "decode"],
        num_workers: int,
        desired: Optional[int],
    ) -> None:
        """Feedforward: stamp the load tick on which the load decision after
        the gates (``desired``) asks for more replicas of ``pool``. A
        scale-down target sized before the stamp is stale."""
        if (
            desired is not None
            and desired > num_workers
            and self._clock_now_s is not None
            and self._feedforward_acts_on(pool)
        ):
            self._throughput_pools[pool].load_up_at = self._clock_now_s

    def _throughput_scale_down(
        self,
        pool: Literal["prefill", "decode"],
        num_workers: int,
        desired: Optional[int],
    ) -> Optional[int]:
        """Feedforward: replica count the throughput target steps ``pool``
        down to on this load tick (``desired``: its load decision after the
        gates); None when the load decision stands.

        The target comes from predicted demand, not from a per-tick latency
        check, so the step skips the load gates.
        """
        if not self._feedforward_acts_on(pool):
            return None
        if desired is not None and desired > num_workers:
            return None
        state = self._throughput_pools[pool]
        if state.target is None:
            return None
        goal = max(
            state.target,
            self._throughput_floor(pool),
            num_workers - self._config.max_throughput_scaling_replicas,
        )
        # No further down than the recent arrival peak allows
        # (burst_scaling.load.scale_down_floor).
        while goal < num_workers and not self._scale_down_allowed(goal + 1, pool):
            goal += 1
        if goal >= num_workers or self._throughput_scale_down_block(pool):
            return None
        self._throughput_down_pools.add(pool)
        return goal

    def _throughput_scale_down_block(self, pool: str) -> bool:
        """The throughput target may not shrink ``pool`` now: the pool is in
        transition, an engine of the deployment is busy, or the load loop
        asked for more replicas of the pool after the target was sized."""
        if self._pending_startup(pool) > 0 or self._scaling_in_progress(pool):
            return True
        # The arrival rate behind the target says nothing about requests
        # still in flight, and nothing else here does: only an idle
        # deployment is known to carry none.
        if self._engines_busy():
            return True
        state = self._throughput_pools[pool]
        return state.load_up_at is not None and (
            state.target_at is None or state.load_up_at >= state.target_at
        )

    def _engines_busy(self) -> bool:
        """Some engine reported work on this load tick. A pool without FPMs
        counts as busy."""
        obs = self._load_fpm_observations
        for pool in self._throughput_pool_names():
            fpm_stats = obs.prefill if pool == "prefill" else obs.decode
            if not fpm_stats or not all(fpm.is_idle() for fpm in fpm_stats.values()):
                return True
        return False

    def _settle_throughput_scale_down(self, moved: dict[str, int]) -> set[str]:
        """Label and return the pools the emitted decision shrinks because of
        the throughput target (``moved``: replica delta per changed pool)."""
        by_target = {
            pool
            for pool, delta in moved.items()
            if delta < 0 and pool in self._throughput_down_pools
        }
        if self._config.mode == "disagg":
            # The aggregated pool has the aggregate reason only.
            if "prefill" in by_target:
                self._diag_load_reason_prefill = "throughput_scale_down"
            if "decode" in by_target:
                self._diag_load_reason_decode = "throughput_scale_down"
        only_target = bool(by_target) and by_target == set(moved)
        if only_target and self._diag_load_reason in (
            "scale_down",
            "scale_down_capped_by_throughput",
        ):
            self._diag_load_reason = "throughput_scale_down"
        return by_target
