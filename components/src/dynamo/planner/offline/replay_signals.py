# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replay feeder of ``LiveSignals``: emulates the frontend's Prometheus
series for the ``burst_scaling`` options, and for the feedback of the
whole-fleet policies, from what the simulator reports.

Two simulator sources, both delivered in the replay loop:

* the scaling-tick snapshot: requests started since the last tick, and the
  number and mean output length of those completed (live: increments of
  the frontend's started-request counter and of the ``_sum`` / ``_count``
  of its output-length histogram);
* the replay telemetry callback: one (TTFT, mean ITL) pair per request that
  completed in a sampling interval, and their mean input length (live: one
  observation of the TTFT and of the input-length histogram at the first
  token, and one ITL observation per token gap). They are turned into
  bucket counts here and are never visible to the planner as single values.

What the emulation cannot reproduce exactly:

* the frontend observes the TTFT and the input length at the first token
  and the ITL at every token; replay learns them when the request
  completes, so the TTFT and the input length are back-dated by the decode
  time and the token gaps are spread over it;
* a request whose decode takes longer than a window plus the scrape lag
  therefore enters a scrape that the window no longer covers when replay
  learns of it: with the default 20 s ``observed_latency_window_seconds``
  and one scrape of lag, the TTFT of a request that decodes for more than
  25 s (500 tokens at 50 ms) never reaches the observed-latency trigger. A
  live planner sees that TTFT one scrape after the first token. Replay
  therefore understates what ``observed_latency`` does on traces with long
  outputs;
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
        """None unless a ``burst_scaling`` option or the feedback of a
        whole-fleet policy reads the frontend series."""
        if not planner_config.reads_frontend_series():
            return None
        return cls(planner_config)

    def __init__(self, planner_config: PlannerConfig) -> None:
        cfg = planner_config.burst_scaling.signals
        self.telemetry_interval_ms = cfg.replay_telemetry_interval_ms
        self.signals = LiveSignals(
            scrape_interval_s=cfg.scrape_interval_seconds,
            lag_scrapes=cfg.lag_scrapes,
        )
        self._last_tick_s = 0.0
        # A whole-fleet policy reads every scrape once, as it becomes
        # readable: an observation back-dated into a scrape it has read would
        # be lost to it, and a completion counted in another scrape than its
        # latencies would be judged by those of other requests. For such a
        # policy a request's completion and its observations are entered
        # together, at the end of the telemetry interval it completed in.
        self._at_completion = planner_config.fleet_policy() is not None
        # (interval_start_s, sampled_at_s, [(ttft_ms, itl_ms | None)],
        #  requests the pairs stand for, mean osl, mean isl, ended requests,
        #  completed requests) since the last scaling tick.
        self._inbox: list[tuple[float, float, list, int, float, float, int, int]] = []
        # The ended and the completed requests the telemetry counted up to
        # its last sample.
        self._ended_before = 0
        self._completed_before = 0
        self.telemetry_samples = 0

    @property
    def telemetry_callback(self) -> Callable[[dict[str, Any]], None]:
        return self._on_telemetry

    def _on_telemetry(self, sample: dict[str, Any]) -> None:
        """Replay telemetry callback: keep a sample's completions until the
        next scaling tick (telemetry fires before scaling at one time)."""
        feedback = sample.get("completion_feedback") or {}
        pairs = feedback.get("latency_samples") or []
        # The requests the latency pairs stand for: the completed ones that
        # produced a first token.
        population = int(feedback.get("latency_population") or len(pairs))
        # The frontend counts every request that ends, by status. One that
        # completes without an output token has no latencies here, and one
        # that did not complete has none either.
        completed = population
        counted = feedback.get("completed_requests")
        if counted is not None:
            completed = max(population, int(counted) - self._completed_before)
            self._completed_before = int(counted)
        ended = completed
        counted = feedback.get("terminal_requests")
        if counted is not None:
            ended = max(completed, int(counted) - self._ended_before)
            self._ended_before = int(counted)
        if not pairs and ended <= 0:
            return
        traffic = sample.get("traffic") or {}
        self._inbox.append(
            (
                sample["interval_start_ms"] / 1000.0,
                sample["sampled_at_ms"] / 1000.0,
                pairs,
                population,
                float(traffic.get("avg_osl") or 0.0),
                float(traffic.get("avg_isl") or 0.0),
                ended,
                completed,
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
            osl_sum = done * float(traffic.get("avg_osl") or 0.0)
            if self._at_completion:
                # Completions are entered with their latencies below.
                done = osl_sum = 0.0
            for end_s, share in self._scrapes_of(self._last_tick_s, now_s):
                if share == 1.0:
                    signals.add_started(end_s, started)
                    signals.add_mean("osl", end_s, done, osl_sum)
                else:
                    signals.add_started(end_s, started * share)
                    signals.add_mean("osl", end_s, done * share, osl_sum * share)
        for (
            start_s,
            end_s,
            pairs,
            population,
            avg_osl,
            avg_isl,
            ended,
            completed,
        ) in self._inbox:
            completed_s = end_s if self._at_completion else (start_s + end_s) / 2.0
            signals.add_ended(completed_s, ended, completed)
            if not pairs:
                continue
            # The feedback keeps at most 64 pairs per interval (a uniform
            # sample): weight them up to the number of completions.
            weight = population / len(pairs)
            self.telemetry_samples += 1
            if self._at_completion:
                signals.add_mean("osl", completed_s, population, population * avg_osl)
            for ttft_ms, itl_ms in pairs:
                self._book(completed_s, ttft_ms, itl_ms, avg_osl, avg_isl, weight)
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
        isl: float,
        weight: float,
    ) -> None:
        """Enter ``weight`` requests of ``isl`` input tokens that completed
        at ``completed_s``. A request's first token came ``(osl - 1) * itl``
        before its completion: the TTFT and the input length are back-dated
        to it, as the frontend observes both there, and the token gaps are
        spread over the decode."""
        gaps = max(osl - 1.0, 0.0) if itl_ms is not None else 0.0
        first_token_s = completed_s
        if itl_ms is not None and not self._at_completion:
            first_token_s = max(completed_s - gaps * itl_ms / 1000.0, 0.0)
        if isl > 0 and weight > 0:
            self.signals.observe("isl", first_token_s, isl, weight)
            self.signals.add_mean("isl", first_token_s, weight, isl * weight)
        if ttft_ms is not None and weight > 0:
            self.signals.observe("ttft", first_token_s, ttft_ms / 1000.0, weight)
            self.signals.add_mean(
                "ttft", first_token_s, weight, ttft_ms / 1000.0 * weight
            )
        if itl_ms is not None and weight > 0 and gaps > 0:
            self.signals.add_itl(
                first_token_s, completed_s, itl_ms / 1000.0, gaps * weight
            )
