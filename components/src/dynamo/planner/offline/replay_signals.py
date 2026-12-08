# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replay feeder of ``LiveSignals``: emulates the frontend's Prometheus
series for the ``burst_scaling`` options from what the simulator reports.

Two simulator sources, both delivered in the replay loop:

* the scaling-tick snapshot: requests started and completed since the last
  tick and their mean input / output length (live: increments of the
  frontend's request counters and of the ``_sum`` / ``_count`` of its
  sequence-length histograms);
* the replay telemetry callback: one (TTFT, mean ITL) pair per request that
  completed in a sampling interval (live: one observation of the TTFT
  histogram and one ITL observation per token gap). They are turned into
  bucket counts here and are never visible to the planner as single values.

What the emulation cannot reproduce exactly:

* the frontend observes the TTFT at the first token and the ITL at every
  token; replay learns both when the request completes, so the TTFT is
  back-dated by the decode time and the token gaps are spread over it;
* the requests completed in one sampling interval enter the input-length
  histogram at their mean length (exact for a single length; use a small
  ``burst_scaling.signals.replay_telemetry_interval_ms`` for mixed lengths).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Optional

from dynamo.planner.core.live_signals import LiveSignals

if TYPE_CHECKING:
    from dynamo.planner.config.planner_config import PlannerConfig


class ReplaySignalFeeder:
    """Owns the ``LiveSignals`` of one planner replay."""

    @classmethod
    def create(cls, planner_config: PlannerConfig) -> Optional[ReplaySignalFeeder]:
        """None unless a ``burst_scaling`` option reads the frontend series."""
        burst = getattr(planner_config, "burst_scaling", None)
        if burst is None or not burst.needs_signals:
            return None
        return cls(planner_config)

    def __init__(self, planner_config: PlannerConfig) -> None:
        cfg = planner_config.burst_scaling.signals
        self.telemetry_interval_ms = cfg.replay_telemetry_interval_ms
        self.signals = LiveSignals(
            scrape_interval_s=cfg.scrape_interval_seconds,
            lag_scrapes=cfg.lag_scrapes,
            sla_ttft_ms=getattr(planner_config, "ttft_ms", None),
            sla_itl_ms=getattr(planner_config, "itl_ms", None),
        )
        self._last_tick_s = 0.0
        # (interval_start_s, sampled_at_s, [(ttft_ms, itl_ms | None)],
        #  completions, mean osl, mean isl) since the last scaling tick.
        self._inbox: list[tuple[float, float, list, int, float, float]] = []
        self.telemetry_samples = 0

    @property
    def telemetry_callback(self) -> Callable[[dict[str, Any]], None]:
        return self._on_telemetry

    def _on_telemetry(self, sample: dict[str, Any]) -> None:
        """Replay telemetry callback: keep a sample's completions until the
        next scaling tick (telemetry fires before scaling at one time)."""
        feedback = sample.get("completion_feedback") or {}
        pairs = feedback.get("latency_samples") or []
        if not pairs:
            return
        traffic = sample.get("traffic") or {}
        self._inbox.append(
            (
                sample["interval_start_ms"] / 1000.0,
                sample["sampled_at_ms"] / 1000.0,
                pairs,
                int(feedback.get("latency_population") or len(pairs)),
                float(traffic.get("avg_osl") or 0.0),
                float(traffic.get("avg_isl") or 0.0),
            )
        )

    def observe_tick(self, result: dict[str, Any]) -> None:
        """Take in one scaling tick: counters, lengths and the latency
        observations sampled since the last one."""
        signals = self.signals
        now_s = result["now_ms"] / 1000.0
        traffic = result.get("traffic")
        if traffic is not None:
            started = float(traffic.get("num_req") or 0.0)
            done = float(traffic.get("shape_count") or 0.0)
            isl_sum = done * float(traffic.get("avg_isl") or 0.0)
            osl_sum = done * float(traffic.get("avg_osl") or 0.0)
            for end_s, share in self._scrapes_of(self._last_tick_s, now_s):
                if share == 1.0:
                    signals.add_counts(end_s, started, done)
                    signals.add_mean("isl", end_s, done, isl_sum)
                    signals.add_mean("osl", end_s, done, osl_sum)
                else:
                    signals.add_counts(end_s, started * share, done * share)
                    signals.add_mean("isl", end_s, done * share, isl_sum * share)
                    signals.add_mean("osl", end_s, done * share, osl_sum * share)
        for start_s, end_s, pairs, population, avg_osl, avg_isl in self._inbox:
            middle_s = (start_s + end_s) / 2.0
            if avg_isl > 0:
                signals.observe("isl", middle_s, avg_isl, float(population))
            # The feedback keeps at most 64 pairs per interval (a uniform
            # sample): weight them up to the number of completions.
            weight = population / len(pairs)
            self.telemetry_samples += 1
            for ttft_ms, itl_ms in pairs:
                self._book(middle_s, ttft_ms, itl_ms, avg_osl, weight)
        self._inbox.clear()
        signals.advance(now_s)
        self._last_tick_s = now_s

    def _scrapes_of(self, start_s: float, end_s: float) -> list[tuple[float, float]]:
        """The tick interval ``(start_s, end_s]`` as (end time, share) per
        scrape interval it overlaps. One entry with share 1.0 when the tick
        does not span a scrape (planner cadence == scrape interval)."""
        step = self.signals.scrape_interval_s
        first, last = self.signals.bin_of(start_s + 1e-6), self.signals.bin_of(end_s)
        span = end_s - start_s
        if last <= first or span <= 0:
            return [(end_s, 1.0)]
        out = []
        for k in range(first, last + 1):
            overlap = min(end_s, (k + 1) * step) - max(start_s, k * step)
            if overlap > 0:
                out.append((min(end_s, (k + 1) * step), overlap / span))
        return out

    def _book(
        self,
        completed_s: float,
        ttft_ms: Optional[float],
        itl_ms: Optional[float],
        osl: float,
        weight: float,
    ) -> None:
        """Enter ``weight`` requests that completed at ``completed_s``. A
        request's first token came ``(osl - 1) * itl`` before its
        completion: the TTFT observation is back-dated to it and the token
        gaps are spread over the decode."""
        gaps = max(osl - 1.0, 0.0) if itl_ms is not None else 0.0
        first_token_s = completed_s
        if itl_ms is not None:
            first_token_s = max(completed_s - gaps * itl_ms / 1000.0, 0.0)
        if ttft_ms is not None and weight > 0:
            self.signals.observe("ttft", first_token_s, ttft_ms / 1000.0, weight)
        if itl_ms is not None and weight > 0 and gaps > 0:
            self.signals.add_itl(
                first_token_s, completed_s, itl_ms / 1000.0, gaps * weight
            )
