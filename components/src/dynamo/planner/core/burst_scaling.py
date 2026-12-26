# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# mypy: disable-error-code="attr-defined"

"""Opt-in scaling options for bursty arrivals (``PlannerConfig.burst_scaling``).

Mixin of ``PlannerScalingState``, ahead of the load and throughput mixins:
it overrides their decision hooks (``_scale_up_triggered``,
``_scale_down_allowed``, ``_target_utilization``).
Every method returns what the planner does without it while its option is
off, so an all-off config decides exactly as before. The only inputs are what a live planner has: the frontend series
in ``self.live_signals`` (see ``core/live_signals.py``), the latest FPM
frames, the replica inventory and the perf model.

Throughput loop (``burst_scaling.throughput``)
  peak_demand    ``_burst_demand``           demand = max(predicted, peak rate)
  sla_feedback   ``_burst_feedback_update``  utilization from observed misses
Load loop (``burst_scaling.load``)
  observed_latency       ``_scale_up_triggered``  frontend latency trigger
  scale_down_floor       ``_scale_down_allowed``      arrival-aware scale-down
Guards of observed_latency / sla_feedback
  feasibility       ``_burst_ttft_judge``     misses no fleet size can fix
  learned_capacity  ``_burst_learn_capacity`` capacity learnt from misses
  effect_check      ``_burst_effect_blocked`` scale-ups that do not help
  min_utilization   ``_burst_backstop``       upper bound of a scale-up
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any, Optional

from dynamo.planner.config.planner_config import BurstScalingConfig

if TYPE_CHECKING:
    from dynamo.planner.core.live_signals import LiveSignals
    from dynamo.planner.core.types import ScalingDecision

logger = logging.getLogger(__name__)

# Seconds (planner clock) a perf-model feasibility verdict is reused.
_JUDGE_TTL_S = 30.0


def _pool_of(label: str) -> str:
    """Pool of a load-loop estimate label ("prefill TTFT", "decode ITL",
    "agg TTFT", ...); the aggregated pool counts as decode."""
    return "prefill" if label.startswith("prefill") else "decode"


class BurstScalingMixin:
    live_signals: Optional[LiveSignals]

    def _burst_init(self) -> None:
        self._burst: BurstScalingConfig = self._config.burst_scaling
        # sla_feedback: utilization in force (None until the first
        # throughput tick), intervals in a row within the SLA, and planner
        # time of the last decrease.
        self._burst_u: Optional[float] = None
        self._burst_fb_good = 0
        self._burst_fb_down_s: float = float("-inf")
        # A replica was starting at some tick since the last throughput tick.
        self._burst_starting_seen = False
        # Planner time each pool's ready count last changed.
        self._burst_last_ready: dict[str, Optional[int]] = {
            "prefill": None,
            "decode": None,
        }
        self._burst_ready_changed_s: dict[str, float] = {
            "prefill": float("-inf"),
            "decode": float("-inf"),
        }
        # Request shape of the last throughput prediction: (isl, osl,
        # kv_hit_rate).
        self._burst_shape: Optional[tuple[float, float, Optional[float]]] = None
        # A throughput tick is evaluated by two builtin consumers (the load
        # and the throughput PROPOSE): stateful updates run once per time.
        self._burst_fb_tick_s: Optional[float] = None
        self._burst_demand_cache: Optional[tuple[Optional[float], float, float]] = None
        # Feasibility: (threshold, window, TTFT SLA) -> (planner time, TTFT
        # edge or None, share).
        self._burst_judge_cache: dict[
            tuple[float, float, float], tuple[float, Optional[float], float]
        ] = {}
        # learned_capacity: pool -> [(per-replica rate, planner time learnt)],
        # oldest first; a later entry holds a higher rate.
        self._burst_capacity: dict[str, list[tuple[float, float]]] = {}
        # effect_check, per (pool, "ttft" | "itl"): the excess over the
        # trigger threshold, the ready count and the arrival rate when the
        # trigger fired (``_burst_proposed``: on this load tick;
        # ``_burst_pending``: for the last scale-up the load decision
        # emitted); scale-ups in a row without effect; planner time the
        # trigger is off until.
        self._burst_proposed: dict[
            tuple[str, str], tuple[float, int, Optional[float]]
        ] = {}
        self._burst_pending: dict[
            tuple[str, str], tuple[float, int, Optional[float]]
        ] = {}
        self._burst_strikes: dict[tuple[str, str], int] = {}
        self._burst_blocked_until: dict[tuple[str, str], float] = {}

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    def _burst_signals(self) -> Optional[LiveSignals]:
        """The frontend series, or None when there are none to trust: every
        option then leaves the decision as it is without it."""
        signals = self.live_signals
        if signals is None or signals.stale:
            return None
        return signals

    def _burst_note(self, key: str, value: Any) -> None:
        """Record what an option computed on this tick."""
        if self.live_signals is not None:
            self.live_signals.notes[key] = value

    def _burst_observe_inventory(self) -> None:
        """Called with every worker-count observation."""
        starting = (
            self._expected_num_p is not None
            and self._expected_num_p > self._num_p_workers
        ) or (
            self._expected_num_d is not None
            and self._expected_num_d > self._num_d_workers
        )
        if starting or self._pending_num_p or self._pending_num_d:
            self._burst_starting_seen = True
        now = self._clock_now_s
        for pool, ready in (
            ("prefill", self._num_p_workers),
            ("decode", self._num_d_workers),
        ):
            last = self._burst_last_ready[pool]
            if last is not None and last != ready and now is not None:
                self._burst_ready_changed_s[pool] = now
            self._burst_last_ready[pool] = ready

    def _burst_observe_shape(
        self, isl: Optional[float], osl: Optional[float], kv_hit_rate: Optional[float]
    ) -> None:
        """Request shape the throughput loop predicted: the fallback of the
        load-loop capacity query while the frontend has completed nothing."""
        if (
            isl is not None
            and osl is not None
            and math.isfinite(isl)
            and math.isfinite(osl)
            and isl > 0
            and osl > 0
        ):
            self._burst_shape = (isl, osl, kv_hit_rate)

    def _target_utilization(self) -> float:
        """Target utilization in force: the one sla_feedback calibrated, or
        the configured one. A calibration is of the throughput loop: it
        goes when throughput scaling is turned off."""
        if (
            self._burst.throughput.sla_feedback
            and self._config.enable_throughput_scaling
            and self._burst_u is not None
        ):
            return self._burst_u
        return self._config.throughput_target_utilization

    def _burst_sizing_utilization(self) -> float:
        u = self._burst.load.sizing_utilization
        return self._target_utilization() if u is None else u

    def _burst_ready(self, pool: str) -> int:
        return self._num_p_workers if pool == "prefill" else self._num_d_workers

    def _burst_engine_rps(self, pool: str) -> Optional[float]:
        """Per-replica capacity of ``pool`` ("decode" also for the
        aggregated pool): the one the last throughput tick sized with, or,
        when the throughput loop has not sized the pool, the perf model's
        answer for the mean request shape the frontend observed."""
        rps = self._throughput_pools[pool].sizing_rps
        if rps is not None and rps > 0:
            return rps
        try:
            if self._config.mode == "agg":
                model = self._agg_regression
            elif pool == "prefill":
                model = self._prefill_regression
            else:
                model = self._decode_regression
            shape = None
            signals = self._burst_signals()
            if signals is not None:
                lengths = signals.shape(self._burst.load.request_shape_window_seconds)
                if lengths is not None:
                    shape = (lengths[0], lengths[1], self._last_kv_hit_rate)
            if shape is None:
                shape = self._burst_shape
            if shape is None:
                return None
            isl, osl, kv_hit_rate = shape
            # The queries of the throughput sizing (core/throughput_scaling.py).
            ttft_sla_ms: Optional[float] = self._config.ttft_ms
            itl_sla_ms: Optional[float] = self._config.itl_ms
            if self._config.mode == "agg":
                capacity = model.find_engine_capacity_rps(
                    isl=isl,
                    osl=osl,
                    ttft_sla_ms=ttft_sla_ms,
                    itl_sla_ms=itl_sla_ms,
                    kv_hit_rate=kv_hit_rate,
                    accept_length=self._current_decode_accept_length(),
                )
            elif pool == "prefill":
                itl_sla_ms = None
                capacity = model.find_engine_capacity_rps(
                    isl=isl,
                    osl=osl,
                    ttft_sla_ms=ttft_sla_ms,
                    kv_hit_rate=kv_hit_rate,
                )
            else:
                ttft_sla_ms = None
                capacity = model.find_engine_capacity_rps(
                    isl=isl,
                    osl=osl,
                    itl_sla_ms=itl_sla_ms,
                    accept_length=self._current_decode_accept_length(),
                )
        except AttributeError:
            return None  # no perf model for this pool
        if capacity is None or capacity.rps <= 0:
            return None
        if self._config.throughput_require_eligible_capacity:
            # As the throughput sizing: a rate that misses the SLA is not a
            # capacity to count on.
            sla_met = (
                capacity.eligible
                and (ttft_sla_ms is None or (capacity.ttft_ms or 0.0) <= ttft_sla_ms)
                and (itl_sla_ms is None or (capacity.itl_ms or 0.0) <= itl_sla_ms)
            )
            if not sla_met:
                return None
        return capacity.rps

    # ------------------------------------------------------------------
    # Guards shared by observed_latency and sla_feedback
    # ------------------------------------------------------------------

    def _burst_idle_ttft_ms(self, isl: float) -> Optional[float]:
        """Perf-model TTFT (ms) of one request of ``isl`` tokens on an idle
        engine of the pool that prefills; None when the model cannot say."""
        name = (
            "_agg_regression" if self._config.mode == "agg" else "_prefill_regression"
        )
        # A planner holds the perf model of the pools it scales only.
        model = getattr(self, name, None)
        if model is None:
            return None
        seconds = model.estimate_idle_prefill_time(
            isl, kv_hit_rate=self._last_kv_hit_rate
        )
        return None if seconds is None else seconds * 1000.0

    def _burst_ttft_judge(
        self, threshold: float, window: float
    ) -> tuple[Optional[float], float]:
        """Feasibility: how the TTFT observed over ``window`` is judged
        given what the perf model says a request costs on an idle engine
        (nothing queued, no decode load): the lowest TTFT any fleet size
        can give it. The input lengths are read over the same window: the
        frontend observes a request's input length with its TTFT, so both
        histograms then hold the same requests.

        Returns ``(edge_s, floor_share)``. The miss share is counted above
        the TTFT bucket edge ``edge_s`` (None = the default, the largest
        edge <= SLA) and ``floor_share`` is subtracted from it.

        * Mean input length feasible (the normal case): default edge;
          ``floor_share`` is the share of the input-length histogram above
          the smallest length edge whose idle prefill takes ``threshold`` *
          limit or longer. A lower bound of the requests no fleet size can
          serve in time: those between the critical length and that edge
          are not counted.
        * Mean input length infeasible: the SLA says nothing about queueing
          any more, so misses are counted against a relaxed bound, the
          smallest TTFT edge >= idle prefill + SLA, with no discount.
          Scaling then still reacts to a growing queue, but not to the part
          of the TTFT that more replicas cannot remove.

        ``(None, 0.0)`` when the model or the series cannot say: the guard
        then changes nothing."""
        signals = self._burst_signals()
        if signals is None or not signals.ttft_edges_s:
            return None, 0.0
        now = self._clock_now_s
        sla_ms = self._config.ttft_ms
        cache_key = (threshold, window, sla_ms)
        cached = self._burst_judge_cache.get(cache_key)
        if (
            cached is not None
            and now is not None
            and 0.0 <= now - cached[0] < _JUDGE_TTL_S
        ):
            return cached[1], cached[2]
        edges = signals.ttft_edges_s
        default_edge = max(
            (e for e in edges if e <= sla_ms / 1000.0 + 1e-9), default=0.0
        )
        limit_ms = threshold * (default_edge * 1000.0 if default_edge > 0 else sla_ms)
        edge_s: Optional[float] = None
        share = 0.0
        note: dict[str, Any] = {}
        mean_isl = signals.mean_isl(window)
        if mean_isl is None and self._burst_shape is not None:
            mean_isl = self._burst_shape[0]
        t_mean = None if mean_isl is None else self._burst_idle_ttft_ms(mean_isl)
        if mean_isl is not None and t_mean is not None:
            note["isl"] = round(mean_isl, 1)
            note["t"] = round(t_mean, 1)
        if t_mean is not None and t_mean >= limit_ms:
            relaxed_s = (t_mean + sla_ms) / 1000.0
            edge_s = next((e for e in edges if e >= relaxed_s - 1e-9), edges[-1])
            note["relaxed"] = edge_s
        else:
            hist = signals.hist("isl", window)
            if hist is not None and hist.count > 0:
                for edge, cum in zip(hist.edges, hist.cum):
                    if edge <= 0:
                        continue
                    t_edge = self._burst_idle_ttft_ms(edge)
                    if t_edge is None:
                        break
                    if t_edge >= limit_ms:
                        share = min(1.0, max(0.0, 1.0 - cum / hist.count))
                        note["edge"] = edge
                        break
            note["share"] = round(share, 4)
        self._burst_note("feasibility", note)
        if now is not None:
            self._burst_judge_cache[cache_key] = (now, edge_s, share)
        return edge_s, share

    def _burst_capacity_value(self, pool: str) -> Optional[float]:
        """learned_capacity: the lowest per-replica arrival rate learnt for
        ``pool`` whose hold has not run out (None when off or there is
        none)."""
        c = self._burst.load
        entries = self._burst_capacity.get(pool)
        if not (c.observed_latency and c.learned_capacity) or not entries:
            return None
        now = self._clock_now_s
        hold = c.learned_capacity_hold_seconds
        if hold > 0 and now is not None:
            entries = [entry for entry in entries if now - entry[1] < hold]
            if not entries:
                del self._burst_capacity[pool]
                return None
            self._burst_capacity[pool] = entries
        return entries[0][0]

    def _burst_learn_capacity(self, pool: str) -> None:
        """learned_capacity: the observed latency broke the SLA with n
        ready replicas. The peak arrival rate of the last window was more
        than n replicas serve within the SLA, whatever the perf model says."""
        c = self._burst.load
        signals = self._burst_signals()
        n = self._burst_ready(pool)
        if signals is None or n < 1:
            return
        stats = signals.rolling_rate_stats(
            "started",
            c.scale_down_floor_window_seconds,
            c.learned_capacity_window_seconds,
        )
        if stats is None or stats.max <= 0:
            return
        learnt = c.learned_capacity_margin * stats.max / n
        old = self._burst_capacity_value(pool)
        now = self._clock_now_s if self._clock_now_s is not None else 0.0
        # A lower rate learnt earlier stands until its own hold runs out;
        # this one then takes over. Without a hold nothing runs out.
        lower = [e for e in self._burst_capacity.get(pool, []) if e[0] < learnt]
        if not lower or c.learned_capacity_hold_seconds > 0:
            self._burst_capacity[pool] = [*lower, (learnt, now)]
        capacity = learnt if old is None else min(learnt, old)
        logger.info(
            "Burst scaling: %s pool missed the SLA at %d replicas with a peak "
            "of %.2f req/s; counting on at most %.3f req/s per replica",
            pool,
            n,
            stats.max,
            capacity,
        )
        self._burst_note(
            "capacity_" + pool,
            {"cap": round(capacity, 3), "n": n, "peak": round(stats.max, 2)},
        )

    def _burst_effect_blocked(
        self, key: tuple[str, str], excess: float, fired: bool
    ) -> bool:
        """effect_check. ``excess`` = trigger value - threshold (> 0 when the
        trigger would fire). True while the trigger is switched off for
        ``key`` because its last scale-ups did not help."""
        c = self._burst.load
        now = self._clock_now_s if self._clock_now_s is not None else 0.0
        if now < self._burst_blocked_until.get(key, float("-inf")):
            return True
        pending = self._burst_pending.get(key)
        if pending is None:
            return False
        excess0, ready0, rate0 = pending
        ready = self._burst_ready(key[0])
        if ready == ready0:
            return False  # the replicas it asked for are not serving yet
        del self._burst_pending[key]
        if ready < ready0:
            return False  # the pool shrank meanwhile: nothing to judge
        if not fired:
            self._burst_strikes[key] = 0
            return False
        signals = self._burst_signals()
        rate = (
            None
            if signals is None
            else signals.rate("started", c.observed_latency_window_seconds)
        )
        if (
            rate0 is not None
            and rate is not None
            and rate > rate0 * (1.0 + c.effect_check_rate_tolerance)
        ):
            return False  # more load than when it fired: inconclusive
        if excess <= excess0 * (1.0 - c.effect_check_gain):
            self._burst_strikes[key] = 0
            return False
        strikes = self._burst_strikes.get(key, 0) + 1
        if strikes < c.effect_check_strikes:
            self._burst_strikes[key] = strikes
            return False
        self._burst_strikes[key] = 0
        self._burst_blocked_until[key] = now + c.effect_check_hold_seconds
        logger.warning(
            "Burst scaling: %d scale-ups of the %s pool in a row did not reduce "
            "the observed %s SLA excess (%.3f -> %.3f at %d -> %d replicas); "
            "observed-latency scale-up disabled for %.0f s",
            c.effect_check_strikes,
            key[0],
            key[1].upper(),
            excess0,
            excess,
            ready0,
            ready,
            c.effect_check_hold_seconds,
        )
        return True

    def _burst_backstop(self, pool: str) -> Optional[int]:
        """The largest pool size an observed-latency scale-up may ask for."""
        c = self._burst.load
        signals = self._burst_signals()
        if c.observed_latency_min_utilization is None or signals is None:
            return None
        stats = signals.rolling_rate_stats(
            "started",
            c.scale_down_floor_window_seconds,
            c.scale_down_floor_history_seconds,
        )
        engine_rps = self._burst_engine_rps(pool)
        if stats is None or engine_rps is None:
            return None
        return max(
            1,
            math.ceil(
                stats.max / (engine_rps * c.observed_latency_min_utilization) - 1e-9
            ),
        )

    # ------------------------------------------------------------------
    # Throughput loop
    # ------------------------------------------------------------------

    def _burst_demand(self, demand_rps: float) -> float:
        """peak_demand: the demand the throughput sizing uses."""
        c = self._burst.throughput
        signals = self._burst_signals()
        if signals is None or not c.peak_demand:
            return demand_rps
        cached = self._burst_demand_cache
        if (
            cached is not None
            and cached[0] == self._clock_now_s
            and cached[1] == demand_rps
        ):
            return cached[2]
        out = demand_rps
        note: dict[str, Any] = {"predicted": round(demand_rps, 3)}
        stats = signals.rolling_rate_stats(
            "started",
            c.peak_demand_window_seconds,
            c.peak_demand_history_seconds,
            c.peak_demand_quantile,
        )
        if stats is not None:
            out = max(out, stats.quantile)
            note["peak"] = round(stats.quantile, 3)
        note["demand"] = round(out, 3)
        self._burst_note("peak_demand", note)
        self._burst_demand_cache = (self._clock_now_s, demand_rps, out)
        return out

    def _burst_feedback_update(self) -> None:
        """sla_feedback: adjust the utilization from the misses observed
        over the last throughput window. Once per throughput tick, before
        sizing."""
        c = self._burst.throughput
        if not c.sla_feedback:
            return
        now = self._clock_now_s
        if now is not None and self._burst_fb_tick_s == now:
            return
        self._burst_fb_tick_s = now
        target = self._config.throughput_target_utilization
        u_max = (
            target
            if c.sla_feedback_max_utilization is None
            else c.sla_feedback_max_utilization
        )
        # Never above the upper bound: a miss must not raise the utilization.
        u_min = min(c.sla_feedback_min_utilization, u_max)
        if self._burst_u is None:
            self._burst_u = min(u_max, max(u_min, target))
        starting = self._burst_starting_seen
        self._burst_starting_seen = False
        signals = self._burst_signals()
        if signals is None:
            # An interval without data is not one within the SLA.
            self._burst_fb_good = 0
            return
        window = c.sla_feedback_window_seconds or float(
            self._config.throughput_adjustment_interval_seconds
        )
        # Whole scrapes, at least three (a histogram window).
        step = signals.scrape_interval_s
        window = max(3, math.ceil(window / step - 1e-9)) * step
        ttft = signals.hist("ttft", window)
        miss = None
        if ttft is not None and ttft.count >= c.sla_feedback_min_requests:
            miss = ttft.miss_share(self._config.ttft_ms / 1000.0)
        floor = None
        if c.sla_feedback_feasibility and miss is not None and ttft is not None:
            # Misses no fleet size can fix do not count against the utilization.
            edge_s, floor = self._burst_ttft_judge(
                c.sla_feedback_feasibility_threshold, window
            )
            if edge_s is not None:
                miss = ttft.share_above(edge_s)
            miss = None if miss is None else max(0.0, miss - floor)
        itl_bad, itl_ok, itl_ms = False, True, None
        if c.sla_feedback_itl:
            itl_ms = signals.mean_itl_ms(window)
            limit_ms = c.sla_feedback_itl_threshold * self._config.itl_ms
            itl_bad = itl_ms is not None and itl_ms > limit_ms
            itl_ok = (
                itl_ms is not None and itl_ms < c.sla_feedback_itl_margin * limit_ms
            )
        before = self._burst_u
        action = "hold"
        if (miss is not None and miss > c.sla_feedback_miss_high) or itl_bad:
            self._burst_fb_good = 0
            if c.sla_feedback_guard_scale_up and starting:
                action = "guard"
            else:
                self._burst_u = max(
                    u_min, self._burst_u * (1.0 - c.sla_feedback_decrease)
                )
                action = "down"
                if now is not None:
                    self._burst_fb_down_s = now
        elif miss is not None and miss < c.sla_feedback_miss_low and itl_ok:
            self._burst_fb_good += 1
            if (
                c.sla_feedback_hold_seconds > 0
                and now is not None
                and now - self._burst_fb_down_s < c.sla_feedback_hold_seconds
            ):
                action = "held"
            elif self._burst_fb_good >= c.sla_feedback_good_intervals:
                self._burst_u = min(u_max, self._burst_u + c.sla_feedback_increase)
                action = "up"
        else:
            self._burst_fb_good = 0
        if self._burst_u != before:
            logger.info(
                "Burst scaling: throughput target utilization %.3f -> %.3f "
                "(TTFT miss share %s, mean ITL %s ms)",
                before,
                self._burst_u,
                "n/a" if miss is None else round(miss, 3),
                "n/a" if itl_ms is None else round(itl_ms, 1),
            )
        self._burst_note(
            "sla_feedback",
            {
                "u": round(self._burst_u, 4),
                "miss": None if miss is None else round(miss, 4),
                "itl": None if itl_ms is None else round(itl_ms, 4),
                "action": action,
                **({} if floor is None else {"floor": round(floor, 4)}),
            },
        )

    # ------------------------------------------------------------------
    # Load loop
    # ------------------------------------------------------------------

    def _scale_up_triggered(
        self, estimates: list[float], sla: float, label: str
    ) -> bool:
        """Scale-up test of the load loop. Without options: every engine's
        estimate is above the SLA. observed_latency: or the latency the
        frontend observed over the last window breaks the SLA."""
        c = self._burst.load
        trigger = bool(estimates) and all(t > sla for t in estimates)
        if not c.observed_latency:
            return trigger
        pool = _pool_of(label)
        kind = "ttft" if "TTFT" in label else "itl"
        key = (pool, kind)
        if trigger:
            # The engines' estimates scale the pool themselves: what the
            # last observed-latency scale-up achieved cannot be told apart.
            self._burst_effect_forget(key, reset_strikes=False)
            return True
        signals = self._burst_signals()
        if signals is None:
            return False
        window = c.observed_latency_window_seconds
        if c.observed_latency_settle and self._clock_now_s is not None:
            # The window must start after the change. It ends at the newest
            # readable scrape, which is further back while the feeder is
            # behind.
            settle_s = window + max(
                (signals.lag_scrapes + 1) * signals.scrape_interval_s,
                signals.readable_lag_s,
            )
            if self._clock_now_s - self._burst_ready_changed_s[pool] < settle_s:
                return False
        # ``value`` > ``limit`` fires. TTFT: the observed miss share (minus
        # the share no fleet size can fix); ITL: mean ITL / SLA.
        observed = (
            self._burst_observed_ttft(signals, window)
            if kind == "ttft"
            else self._burst_observed_itl(signals, window)
        )
        if observed is None:
            # Nothing to judge in a settled window (a quiet interval): the
            # last scale-up's episode is over.
            self._burst_effect_forget(key, reset_strikes=True)
            return False
        value, limit, note = observed
        fired = value > limit
        suppressed = False
        if c.effect_check and self._burst_effect_blocked(key, value - limit, fired):
            note["blocked"] = round(self._burst_blocked_until[key], 1)
            suppressed, fired = fired, False
        if fired and c.observed_latency_min_utilization is not None:
            top = self._burst_backstop(pool)
            if top is not None and self._burst_ready(pool) >= top:
                note["top"] = top
                suppressed, fired = True, False
        if fired:
            if c.learned_capacity:
                self._burst_learn_capacity(pool)
            if c.effect_check:
                # Becomes the baseline if the load decision emits the
                # scale-up (``_burst_settle_scale_ups``).
                self._burst_proposed[key] = (
                    value - limit,
                    self._burst_ready(pool),
                    signals.rate("started", window),
                )
            logger.info(
                "Load-based %s: observed latency breaks the SLA (%s)", label, note
            )
        if fired or suppressed:
            self._burst_note(f"observed_{kind}", note)
        return fired

    def _burst_observed_ttft(
        self, signals: LiveSignals, window: float
    ) -> Optional[tuple[float, float, dict[str, Any]]]:
        """(value, limit, note) of the TTFT trigger; None while the window
        holds too few requests to judge."""
        c = self._burst.load
        hist = signals.hist("ttft", window)
        if hist is None or hist.count < c.observed_latency_min_requests:
            return None
        miss = hist.miss_share(self._config.ttft_ms / 1000.0)
        if miss is None:
            return None
        note: dict[str, Any] = {"ttft_miss": round(miss, 4)}
        value = miss
        if c.observed_latency_feasibility:
            edge_s, floor = self._burst_ttft_judge(
                c.observed_latency_feasibility_threshold, window
            )
            if edge_s is not None:
                relaxed = hist.share_above(edge_s)
                if relaxed is None:
                    return None
                miss = relaxed
                note = {"ttft_miss": round(miss, 4), "edge": edge_s}
            value = miss - floor
            note["floor"] = round(floor, 4)
        return value, c.observed_latency_ttft_miss_share, note

    def _burst_observed_itl(
        self, signals: LiveSignals, window: float
    ) -> Optional[tuple[float, float, dict[str, Any]]]:
        """(value, limit, note) of the ITL trigger; None while the window
        holds no token gap."""
        itl_ms = signals.mean_itl_ms(window)
        if itl_ms is None:
            return None
        return (
            itl_ms / self._config.itl_ms,
            self._burst.load.observed_latency_itl_threshold,
            {"itl_mean": round(itl_ms, 3)},
        )

    def _burst_effect_forget(self, key: tuple[str, str], reset_strikes: bool) -> None:
        """effect_check: drop the baseline of the last scale-up once the
        pool's ready count has moved on from it."""
        pending = self._burst_pending.get(key)
        if pending is None or self._burst_ready(key[0]) == pending[1]:
            return
        del self._burst_pending[key]
        if reset_strikes:
            self._burst_strikes[key] = 0

    def _burst_settle_scale_ups(self, decision: Optional[ScalingDecision]) -> None:
        """effect_check: called with the load decision of a tick. The
        scale-ups the observed latency asked for on this tick become the
        baseline of the effect check only when the decision emits them: one
        held by a cooldown, a starting replica or the GPU budget adds no
        replica whose effect could be judged."""
        proposed, self._burst_proposed = self._burst_proposed, {}
        for key, baseline in proposed.items():
            if key[0] == "prefill":
                target = None if decision is None else decision.num_prefill
                counted = self._num_p_workers + self._pending_num_p
            else:
                target = None if decision is None else decision.num_decode
                counted = self._num_d_workers + self._pending_num_d
            if target is not None and target > counted:
                self._burst_pending[key] = baseline

    def _scale_down_allowed(self, num_workers: int, pool: str) -> bool:
        """scale_down_floor: n - 1 replicas keep enough capacity for the peak
        arrival rate of the recent past. True with the option off or
        without the series / capacity it needs."""
        c = self._burst.load
        signals = self._burst_signals()
        if not c.scale_down_floor or signals is None:
            return True
        stats = signals.rolling_rate_stats(
            "started",
            c.scale_down_floor_window_seconds,
            c.scale_down_floor_history_seconds,
            c.scale_down_floor_quantile,
        )
        engine_rps = self._burst_engine_rps(pool)
        capacity = self._burst_capacity_value(pool)
        if stats is None or (engine_rps is None and capacity is None):
            return True
        demand = stats.quantile
        u = self._burst_sizing_utilization()
        if capacity is None:
            assert engine_rps is not None
            allowed = (num_workers - 1) * engine_rps * u >= demand
        else:
            # Never count on more per replica than was seen to fail.
            per_replica = (
                capacity if engine_rps is None else min(engine_rps * u, capacity)
            )
            allowed = (num_workers - 1) * per_replica >= demand
        if not allowed:
            self._burst_note(
                "floor_" + pool,
                {
                    "peak": round(demand, 2),
                    "n": num_workers,
                    **({} if capacity is None else {"cap": round(capacity, 3)}),
                },
            )
        return allowed
