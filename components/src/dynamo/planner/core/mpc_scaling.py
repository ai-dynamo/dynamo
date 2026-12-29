# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model predictive control for aggregate and disaggregated inference serving.

The capacity model combines prefill work, decode batching and KV-cache limits
into a sustainable request rate, and predicts TTFT and ITL below saturation
from how a worker's attention-DP ranks share their forward passes and from the
requests in flight. Three corrections tie it to the run: capacity from
saturated intervals and forward-pass times, the latency level from measured
over modelled means, and the share of good requests from the latencies of
completed requests. Arrival forecasts use coarse bins, EWMA levels,
change-point detection and statistically significant trends.

Each candidate fleet is evaluated over the cold-start delay plus the planning
horizon. Pending replicas contribute GPU cost immediately and serving capacity
only after they become ready. The objective approximates good requests per
GPU-second with a Dinkelbach ratio objective; a constrained form takes the
smallest fleet that holds a latency target instead.

Scale-up uses the mean arrival forecast and a queue-spike floor that accounts
for the capacity already on its way. Scale-down requires no pending orders and
a saving, under an 80th-percentile forecast, that has paid for the GPU time a
removed worker holds while its requests finish.

Disaggregated serving searches feasible prefill/decode pairs, accounts for
KV transfer, and uses the slower pool as the throughput limit. See
gyms/planner-gym/docs/mpc.md for the model equations and configuration.
"""

from __future__ import annotations

import abc
import logging
import math
from collections import deque
from collections.abc import Callable, Mapping
from typing import Any

from dynamo.planner.core.fleet_signals import (
    aggregate_queue_depth,
    current_replica_target,
)
from dynamo.planner.core.outcome_feedback import (
    COMPLETION_FEEDBACK_INTERVAL_S,
    FadingShare,
    GoodnessCurve,
    OutcomeFeedback,
)
from dynamo.planner.core.types import (
    PlannerEffects,
    ScalingDecision,
    ScheduledTick,
    TickInput,
)

_MAX_CONCURRENCY = 256.0
# Steps of one poll interval planned beyond the startup lag.
_HORIZON_STEPS = 5
# A change of fleet is charged against what it gains, in worker-seconds at the
# going rate of good completions per GPU-second: this many for each worker
# added and for each worker removed. A direction that is switched off is
# priced out.
_SCALE_UP_PRICE = 1.5
_SCALE_DOWN_PRICE = 10.0
_PRICED_OUT = 1e9
# A queue counts as a backlog above this many requests (and, where arrivals
# pass through it, above the arrivals of one poll interval).
_BACKLOG_REQUESTS = 6.0
# The efficiency weight is the goodput per GPU-second of the whole run so far.
_RHO_FLOOR = 1e-6
_RHO_WINDOW_S = 1e8
# Time constant of the measured-over-modelled latency anchor.
_ANCHOR_TAU_S = 30.0


def _roofline_ttft_ms(isl: float, batch_size: float = 1.0) -> float:
    """Analytical TTFT fallback in ms: base + linear(ISL), sublinear in batch.

    Used when the AIS capacity model has no prefill estimate for an ISL, and by
    ``RooflineCapacityModel``.
    """
    base_ttft = 10.0 + 0.2 * max(1.0, isl)
    batch_factor = 1.0 + 0.3 * math.log1p(max(0.0, batch_size - 1))
    return base_ttft * batch_factor


class _ArrivalForecaster:
    """Arrival-rate forecaster over coarse bins.

    ``update`` takes the arrivals of one poll interval. Completed bins of
    ``bin_s`` seconds drive an EWMA level (time constant ``tau_s``) with a
    Poisson change-point reset, and a least-squares trend over
    ``trend_window_s`` that is applied only when significant.
    """

    #: Poisson standard deviations a bin must deviate by to reset the level.
    snap_sigma: float = 2.5
    early_sigma: float = 0.0
    early_factor: float = 1.8

    def __init__(
        self,
        *,
        bin_s: float = 15.0,
        tau_s: float = 30.0,
        trend_window_s: float = 120.0,
        plan_s: float = 55.0,
    ) -> None:
        self._bin_s = max(1e-6, bin_s)
        self._alpha = min(1.0, self._bin_s / max(self._bin_s, tau_s))
        self._plan_s = max(1e-6, plan_s)
        self._history: deque[float] = deque(
            maxlen=max(2, round(trend_window_s / self._bin_s))
        )
        self._level: float | None = None
        self._acc_count = 0.0
        self._acc_time = 0.0

    @property
    def level(self) -> float:
        if self._level is None:
            return self._acc_count / self._acc_time if self._acc_time > 0 else 0.0
        return self._level

    def update(self, count: float, dt: float) -> None:
        self._acc_count += max(0.0, count)
        self._acc_time += max(0.0, dt)
        if self._acc_time + 1e-9 >= self._bin_s:
            self._close_bin()
        elif self._level is not None and self.early_sigma:
            # A change too large to be noise is taken at once, before the bin
            # is full: arrivals so far are far outside what the level explains
            # and differ from it by the given factor. The level starts again
            # from them.
            expected = self._level * self._acc_time
            rate = self._acc_count / self._acc_time
            if abs(self._acc_count - expected) > max(
                self.early_sigma * math.sqrt(max(expected, 1.0)), 8.0
            ) and not (
                self._level / self.early_factor
                <= rate
                <= self._level * self.early_factor
            ):
                self._close_bin(change=True)

    def _close_bin(self, change: bool = False) -> None:
        rate = self._acc_count / self._acc_time
        if self._level is None:
            self._level = rate
        else:
            expected = self._level * self._acc_time
            if change or abs(self._acc_count - expected) > max(
                self.snap_sigma * math.sqrt(max(expected, 1.0)), 5.0
            ):
                self._level = rate  # change point: a real step, not noise
                self._history.clear()
            else:
                self._level = (1.0 - self._alpha) * self._level + self._alpha * rate
        self._history.append(rate)
        self._acc_count = 0.0
        self._acc_time = 0.0

    def _trend_per_s(self) -> float:
        n = len(self._history)
        if n < 4:
            return 0.0
        xs = [i * self._bin_s for i in range(n)]
        ys = list(self._history)
        mx = sum(xs) / n
        my = sum(ys) / n
        sxx = sum((x - mx) ** 2 for x in xs)
        if sxx <= 0:
            return 0.0
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
        sse = sum((y - (my + slope * (x - mx))) ** 2 for x, y in zip(xs, ys))
        se = math.sqrt(max(sse, 1e-12) / (n - 2) / sxx)
        return slope if abs(slope) > 2.0 * se else 0.0

    def forecast(self, steps: int, dt: float) -> tuple[list[float], list[float]]:
        """Mean and 80th-percentile arrival rate for each of ``steps`` plan steps."""
        level = self.level
        slope = self._trend_per_s()
        var = level * (
            self._alpha / ((2.0 - self._alpha) * self._bin_s) + 1.0 / self._plan_s
        )
        spread = 0.84 * math.sqrt(max(0.0, var))
        mean: list[float] = []
        hi: list[float] = []
        for k in range(steps):
            m = level + slope * (k + 1) * dt
            m = min(max(m, 0.5 * level), 2.0 * level) if level > 0 else max(0.0, m)
            mean.append(m)
            hi.append(m + spread)
        return mean, hi


logger = logging.getLogger(__name__)


def _corrected(bias: float, measured: float, model: float, alpha: float = 0.1) -> float:
    """Move ``bias`` a fraction ``alpha`` toward ``measured / model``, held to [0.25, 4]."""
    ratio = min(4.0, max(0.25, measured / model))
    return (1.0 - alpha) * bias + alpha * ratio


class CapacityModel(abc.ABC):
    """Per-worker service-rate model built from prefill and decode step times."""

    #: Fraction of KV memory a worker may fill before the model treats it as
    #: saturated. The simulator preempts and re-prefills above this point.
    kv_fraction: float = 0.9

    def __init__(
        self,
        *,
        max_kv_tokens: int | None = None,
        max_num_seqs: int | None = None,
        prefill_parallelism: int = 1,
        decode_parallelism: int = 1,
        max_batched_tokens: int | None = None,
        prefill_max_batched_tokens: int | None = None,
    ) -> None:
        if prefill_parallelism < 1 or decode_parallelism < 1:
            raise ValueError("attention-DP parallelism must be positive")
        self._max_batched_tokens = max_batched_tokens
        # A prefill pool has its own engine; an aggregated worker has one.
        self._prefill_max_batched_tokens = (
            prefill_max_batched_tokens or max_batched_tokens
        )
        self._group_pass_cache: dict[tuple, tuple[float, float]] = {}
        self.prefill_parallelism = prefill_parallelism
        self.decode_parallelism = decode_parallelism
        # KV capacity, sequence limits and AIS queries describe one
        # attention-DP rank, as Dynamo reports them.
        self._max_kv_tokens = max_kv_tokens
        self._max_concurrency = (
            float(max_num_seqs) if max_num_seqs else _MAX_CONCURRENCY
        )
        self._bias = 1.0

    # ---- engine primitives ------------------------------------------------ #

    @abc.abstractmethod
    def prefill_ms(self, isl: float) -> float:
        """Prefill time (ms) of one request with ``isl`` uncached tokens."""

    @abc.abstractmethod
    def decode_step_ms(self, concurrency: float, isl: float, osl: float) -> float:
        """Time (ms) of one decode step serving ``concurrency`` requests."""

    # ---- derived quantities ----------------------------------------------- #

    def kv_concurrency_cap(self, isl: float, osl: float) -> float:
        if not self._max_kv_tokens:
            return _MAX_CONCURRENCY
        tokens_per_request = max(1.0, isl + osl)
        return max(
            1.0,
            min(
                _MAX_CONCURRENCY,
                self.kv_fraction * self._max_kv_tokens / tokens_per_request,
            ),
        )

    @staticmethod
    def decode_steps(osl: float) -> float:
        """Decode steps of one request: prefill produces its first token."""
        return max(0.0, osl - 1.0)

    def residence_s(
        self, concurrency: float, isl: float, osl: float, kv_hit: float
    ) -> float:
        t_p = self.prefill_ms(isl * (1.0 - kv_hit)) / 1000.0
        t_d = self.decode_step_ms(concurrency, isl, osl) / 1000.0
        return t_p + self.decode_steps(osl) * t_d

    def saturated_concurrency(self, isl: float, osl: float) -> float:
        """Requests a saturated attention-DP rank holds, bounded by KV and sequences."""
        return max(1.0, min(self.kv_concurrency_cap(isl, osl), self._max_concurrency))

    def service_rate(
        self, load_per_worker: float, isl: float, osl: float, kv_hit: float = 0.0
    ) -> float:
        """Sustainable requests/s of one worker (bias applied).

        Capacity is the throughput of a *saturated* worker: a backlog keeps its
        concurrency at the cap, where decode batching is best. Prefill GPU time
        is serial per request; each decode step is shared by ``c`` requests::

            mu = 1 / ( T_p + (osl - 1) * T_d(c_sat) / c_sat )

        Evaluating at the current load's concurrency instead would charge a
        lightly loaded worker almost a full decode step per token and report a
        capacity far below what it sustains once queued work arrives.
        ``load_per_worker`` is accepted for interface symmetry with
        :meth:`itl_ms`; it does not enter the capacity.
        """
        del load_per_worker
        isl = max(1.0, isl)
        osl = max(1.0, osl)
        kv_hit = min(max(kv_hit or 0.0, 0.0), 0.99)
        c = self.saturated_concurrency(isl, osl)
        t_p = self.prefill_ms(isl * (1.0 - kv_hit)) / 1000.0
        t_d = self.decode_step_ms(c, isl, osl) / 1000.0
        return (
            self.decode_parallelism
            * self._bias
            / max(1e-3, t_p + self.decode_steps(osl) * t_d / c)
        )

    def itl_ms(
        self,
        load_per_worker: float,
        isl: float,
        osl: float,
        kv_hit: float = 0.0,
        saturated: bool = False,
        in_flight: float = 0.0,
        window: tuple[float, float] | None = None,
    ) -> float:
        """Mean decode step time (ms).

        Saturated worker (backlog present): every decode step waits behind a
        prefill pass, which takes at most the token budget, so
        ``ITL = T_p + T_d(c_sat)``. Otherwise the processor-sharing form
        ``T_d(c) / (1 - lambda * T_p)`` at the Little's-law concurrency.
        """
        isl = max(1.0, isl)
        osl = max(1.0, osl)
        kv_hit = min(max(kv_hit or 0.0, 0.0), 0.99)
        if saturated:
            uncached = isl * (1.0 - kv_hit)
            t_p = self.prefill_ms(min(uncached, self._max_batched_tokens or uncached))
            return t_p + self.decode_step_ms(
                self.saturated_concurrency(isl, osl), isl, osl
            )
        return self.group_pass(load_per_worker, isl, osl, kv_hit, in_flight, window)[0]

    @staticmethod
    def concurrency(
        steady: float,
        in_flight: float,
        residence_s: float,
        window: tuple[float, float] | None,
    ) -> float:
        """Mean requests on a rank over a window of the plan.

        ``steady`` is what the arrival rate sustains (Little's law) and
        ``in_flight`` what the rank holds now. The requests in flight leave
        over one residence time and the arrivals build up over the same
        time, so the count moves from the one to the other at that pace. A
        short residence gives the steady level within the first step; a long
        one keeps what is in flight for the whole plan, whatever arrives.
        Without a window the larger of the two is taken.
        """
        if window is None:
            return max(in_flight, steady)
        start, end = window
        residence = max(1e-6, residence_s)
        weight = (
            residence
            / max(1e-6, end - start)
            * (math.exp(-start / residence) - math.exp(-end / residence))
        )
        return steady + (in_flight - steady) * weight

    #: Share of a pass's further requests that land on its fullest rank, beyond
    #: an even split over the ranks. Measured on the benchmark's 8-rank workers.
    rank_skew: float = 0.166

    def fullest_rank(self, arrivals: float, ranks: int) -> float:
        """Requests on the fullest rank of a pass that ``arrivals`` requests share."""
        share = (1.0 + self.rank_skew * (ranks - 1)) / ranks
        return 1.0 + share * max(0.0, arrivals - 1.0)

    def prefill_pass_takes(self, isl: float, kv_hit: float = 0.0) -> float:
        """Requests one pass of a prefill worker takes: each rank up to the token budget."""
        isl = max(1.0, isl)
        kv_hit = min(max(kv_hit or 0.0, 0.0), 0.99)
        uncached = max(1.0, isl * (1.0 - kv_hit))
        budget = float(self._prefill_max_batched_tokens or 8.0 * uncached)
        return self.prefill_parallelism * budget / uncached

    def prefill_pass(
        self, load_per_worker: float, isl: float, kv_hit: float = 0.0
    ) -> tuple[float, float, float]:
        """Pass time, waiting time and a request's own prefill time (ms).

        Of a prefill worker below saturation. Its ranks step together as
        well. Requests that arrive during a pass wait for its end and are
        prefilled in the next one, whose length is that of its fullest rank.
        A rank takes at most the token budget of a pass; beyond that every
        rank is full, a pass has its longest duration and requests wait whole
        passes. A prompt beyond the budget takes full passes and then its
        last one, so its own time is that of all its passes.
        """
        isl = max(1.0, isl)
        kv_hit = min(max(kv_hit or 0.0, 0.0), 0.99)
        ranks = self.prefill_parallelism
        uncached = max(1.0, isl * (1.0 - kv_hit))
        budget = float(self._prefill_max_batched_tokens or 8.0 * uncached)
        longest = self.prefill_ms(budget)
        chunks = max(1, math.ceil(uncached / budget))
        rate = max(0.0, load_per_worker)
        length = self.prefill_ms(min(budget, uncached))
        for _ in range(60):
            fullest = self.fullest_rank(rate * length / 1000.0, ranks)
            new = self.prefill_ms(min(budget, fullest * uncached))
            if abs(new - length) < 0.05:
                length = new
                break
            length = 0.5 * (length + new)
        busy = 1.0 - math.exp(-rate * chunks * length / 1000.0)
        wait = busy * length / 2.0
        if length >= longest - 0.1:
            # Requests offered per pass over those it can take.
            takes = self.prefill_pass_takes(isl, kv_hit)
            use = rate * longest / 1000.0 / max(1e-6, takes)
            wait += longest * min(use, 0.98) / (2.0 * (1.0 - min(use, 0.98)))
        own = length
        if chunks > 1:
            last = uncached - (chunks - 1) * budget
            others = self.fullest_rank(rate * length / 1000.0, ranks) - 1.0
            own = (chunks - 1) * longest + self.prefill_ms(
                min(budget, last + others * uncached)
            )
        return length, wait, own

    def group_pass(
        self,
        load_per_worker: float,
        isl: float,
        osl: float,
        kv_hit: float = 0.0,
        in_flight: float = 0.0,
        window: tuple[float, float] | None = None,
    ) -> tuple[float, float]:
        """Mean ITL and TTFT (ms) of an aggregated worker below saturation.

        The attention-DP ranks of a worker run their forward passes as one
        group: a pass ends when its slowest rank ends. A pass that carries a
        prefill on any rank therefore takes that prefill's time, and every
        decoding request of the worker waits for it. Arrivals during a pass
        are prefilled in the next one, side by side on their ranks.

        Passes are of two kinds, decode-only (``d``) and with prefill
        (``t_p + d``). A pass carries a prefill when a request arrived during
        the pass before it, so the share of prefill passes is the stationary
        share of that two-state chain. ITL is the mean pass time. TTFT is the
        rest of the pass in flight plus the request's own prefill passes.
        """
        isl = max(1.0, isl)
        osl = max(1.0, osl)
        kv_hit = min(max(kv_hit or 0.0, 0.0), 0.99)
        ranks = self.decode_parallelism
        uncached = max(1.0, isl * (1.0 - kv_hit))
        budget = float(self._max_batched_tokens or uncached)
        chunks = max(1.0, math.ceil(uncached / budget))
        key = (
            round(load_per_worker, 2),
            round(isl / 16),
            round(osl / 4),
            round(kv_hit, 2),
            round(in_flight),
            window,
            chunks,
        )
        cached = self._group_pass_cache.get(key)
        if cached is not None:
            return cached
        if len(self._group_pass_cache) > 50000:
            self._group_pass_cache.clear()
        chunk_tokens = uncached / chunks
        rate = max(0.0, load_per_worker) * chunks  # prefill chunks per second
        cap = self.saturated_concurrency(isl, osl)
        itl = self.decode_step_ms(1.0, isl, osl)
        d = t_pp = itl
        share = 0.0
        for _ in range(40):
            # Little's law over the decode steps of a request, reached
            # from the requests a rank holds now: those stay until they are
            # done, whatever arrives next.
            residence = self.decode_steps(osl) * itl / 1000.0
            c = min(
                cap,
                max(
                    1.0,
                    self.concurrency(
                        load_per_worker * residence / ranks,
                        in_flight,
                        residence,
                        window,
                    ),
                ),
            )
            d = self.decode_step_ms(c, isl, osl)
            # Requests that arrive during one prefill pass share the next
            # one, and the fullest rank sets its length.
            per_rank = self.fullest_rank(rate * t_pp / 1000.0, ranks)
            t_pp = self.prefill_ms(min(budget, per_rank * chunk_tokens)) + d
            after_decode = 1.0 - math.exp(-rate * d / 1000.0)
            after_prefill = 1.0 - math.exp(-rate * t_pp / 1000.0)
            share = after_decode / (1.0 - after_prefill + after_decode)
            new = share * t_pp + (1.0 - share) * d
            if abs(new - itl) < 0.01:
                itl = new
                break
            itl = 0.5 * (itl + new)
        wait = (share * t_pp * t_pp + (1.0 - share) * d * d) / max(1e-6, 2.0 * itl)
        result = (itl, wait + chunks * t_pp)
        self._group_pass_cache[key] = result
        return result

    # ---- online correction ------------------------------------------------ #

    @property
    def bias(self) -> float:
        return self._bias

    def observe_saturated(
        self,
        measured_rate_per_worker: float,
        load_per_worker: float,
        isl: float,
        osl: float,
        kv_hit: float = 0.0,
        alpha: float = 0.1,
    ) -> None:
        """Fold a saturated-tick measurement into the multiplicative bias.

        Call only when the queue was non-empty across the whole interval, so
        completions per active worker-second measure capacity, not demand.
        """
        if measured_rate_per_worker <= 0:
            return
        model = self.service_rate(load_per_worker, isl, osl, kv_hit) / self._bias
        if model <= 0:
            return
        self._bias = _corrected(self._bias, measured_rate_per_worker, model, alpha)


class AISCapacityModel(CapacityModel):
    """Capacity model over Dynamo's AIS (AISimulate) prefill and decode estimators.

    ``config`` is the canonical AIS performance-model identity of the engine
    whose TTFT the plan predicts (the same mapping the Planner Gym renders into
    the engine's ``ais_perf_config``: model, system, backend, backend_version,
    tp, moe sizes, attention_dp, worker_type, estimation_mode, fallback_policy).
    ``decode_config`` supplies the deployed decode identity in disaggregated
    mode. Aggregate workers reuse one session. Sessions load on first prediction.
    """

    def __init__(
        self,
        config: Mapping[str, Any],
        max_kv_tokens: int | None = None,
        max_num_seqs: int | None = None,
        decode_config: Mapping[str, Any] | None = None,
        max_batched_tokens: int | None = None,
        prefill_max_batched_tokens: int | None = None,
    ) -> None:
        if not config:
            raise ValueError(
                "AISCapacityModel needs the canonical AIS config of the TTFT engine"
            )
        self._config: dict[str, Any] = dict(config)
        self._decode_config = dict(
            decode_config if decode_config is not None else config
        )
        super().__init__(
            max_kv_tokens=max_kv_tokens,
            max_num_seqs=max_num_seqs,
            prefill_parallelism=int(self._config.get("attention_dp", 1)),
            decode_parallelism=int(self._decode_config.get("attention_dp", 1)),
            max_batched_tokens=max_batched_tokens,
            prefill_max_batched_tokens=prefill_max_batched_tokens,
        )
        self.fallbacks = 0  # AIS points the roofline model had to cover
        self._session: Any = None
        self._decode_session: Any = None
        self._prefill_cache: dict[int, float] = {}
        self._decode_cache: dict[tuple[int, int, int], float] = {}

    def _ensure_loaded(self) -> None:
        if self._session is not None:
            return
        # Imported on first use: the roofline model runs without the AIS wrapper.
        from dynamo._internal.ais import create_session

        prefill_session = create_session(dict(self._config))
        decode_session = (
            prefill_session
            if self._decode_config == self._config
            else create_session(dict(self._decode_config))
        )
        self._session, self._decode_session = prefill_session, decode_session

    @staticmethod
    def _bucket(value: float, width: int) -> int:
        return max(width, round(value / width) * width)

    def prefill_ms(self, isl: float) -> float:
        self._ensure_loaded()
        key = self._bucket(isl, 64)
        if key not in self._prefill_cache:
            try:
                self._prefill_cache[key] = float(
                    self._session.predict_prefill(
                        batch_size=1, effective_isl=key, prefix=0
                    )
                )
            except (RuntimeError, ValueError) as exc:
                # AIS (fallback_policy "deny") raises ValueError for points it
                # does not support and RuntimeError when it has no finite
                # latency; the roofline covers those. Anything else propagates.
                self.fallbacks += 1
                logger.warning(
                    "AIS predict_prefill failed for isl=%d (%s); using roofline",
                    key,
                    exc,
                )
                self._prefill_cache[key] = _roofline_ttft_ms(key, 1)
        return self._prefill_cache[key]

    def decode_step_ms(self, concurrency: float, isl: float, osl: float) -> float:
        self._ensure_loaded()
        c = max(1, min(int(_MAX_CONCURRENCY), round(concurrency)))
        key = (c, self._bucket(isl, 256), self._bucket(osl, 16))
        if key not in self._decode_cache:
            try:
                total = float(
                    self._decode_session.predict_decode(
                        batch_size=c, isl=key[1], osl=key[2]
                    )
                )
                # AIS sums the ``osl - 1`` steps after the first token; the
                # bucket floor of 16 keeps the divisor positive.
                self._decode_cache[key] = total / (key[2] - 1)
            except (RuntimeError, ValueError) as exc:
                self.fallbacks += 1
                logger.warning(
                    "AIS predict_decode failed for batch=%d isl=%d osl=%d (%s); "
                    "using roofline",
                    key[0],
                    key[1],
                    key[2],
                    exc,
                )
                self._decode_cache[key] = RooflineCapacityModel.decode_estimate(c)
        return self._decode_cache[key]


class RooflineCapacityModel(CapacityModel):
    """Dependency-free analytical fallback with the same interface."""

    def prefill_ms(self, isl: float) -> float:
        return _roofline_ttft_ms(isl, 1)

    def decode_step_ms(self, concurrency: float, isl: float, osl: float) -> float:
        return self.decode_estimate(concurrency)

    @staticmethod
    def decode_estimate(concurrency: float) -> float:
        return 4.0 + 0.17 * max(0.0, concurrency)


class _PoolBook:
    """Order book of one worker pool: pending replicas and their ready times."""

    def __init__(
        self,
        replicas: int,
        *,
        cold_start_s: float,
        dt: float,
        plan_steps: int,
        lag_steps: int,
    ) -> None:
        self._cold_start_s = cold_start_s
        self._dt = dt
        self._plan_steps = plan_steps
        self._lag_steps = lag_steps
        # Pending orders are [ready_at_s, count].
        self.orders: list[list] = []
        self.t_s = 0.0
        self.ready = replicas
        self.expected = replicas
        # Consecutive ticks at which one replica fewer stayed feasible.
        self.downsize_ticks = 0
        # What one replica fewer has saved, summed while it stayed feasible.
        self.down_credit = 0.0

    @property
    def pending(self) -> int:
        return sum(int(c) for _, c in self.orders)

    def reconcile(self, t_s: float, ready: int, expected: int) -> bool:
        """Align the order book with the harness's starting-worker count.

        Orders that the harness reports as ready are retired oldest-first;
        orders it no longer reports (cancelled by a scale-down we did not
        book, or ready early) are dropped newest-first; starting workers we
        never ordered get a full cold start from now. Returns whether a
        worker came up late: one still starting a tick after its booked time
        joined the fleet in service only now.
        """
        self.t_s, self.ready, self.expected = t_s, ready, expected
        starting = max(0, expected - ready)
        self.orders.sort(key=lambda o: o[0])
        pending = self.pending
        late = False
        if pending > starting:
            surplus = pending - starting
            for order in self.orders:
                if surplus <= 0:
                    break
                if order[0] <= t_s:
                    take = min(order[1], surplus)
                    order[1] -= take
                    surplus -= take
                    late = late or (take > 0 and order[0] < t_s - self._dt - 1e-6)
            for order in reversed(self.orders):
                if surplus <= 0:
                    break
                take = min(order[1], surplus)
                order[1] -= take
                surplus -= take
            self.orders = [o for o in self.orders if o[1] > 0]
        elif pending < starting:
            self.orders.append([t_s + self._cold_start_s, starting - pending])
        return late

    def book(self, t_s: float, target: int) -> None:
        """Record new orders for a scale-up; cancel pending orders for a scale-down."""
        if target > self.expected:
            self.orders.append([t_s + self._cold_start_s, target - self.expected])
        elif target < self.expected:
            to_cancel = self.expected - target
            self.orders.sort(key=lambda o: o[0])
            for order in reversed(self.orders):
                if to_cancel <= 0:
                    break
                take = min(order[1], to_cancel)
                order[1] -= take
                to_cancel -= take
            self.orders = [o for o in self.orders if o[1] > 0]

    def schedule(self, candidate: int) -> list[int]:
        """Active workers in each plan step if the pool's target becomes ``candidate``.

        Pending orders arrive at their booked time; new orders (candidate
        above the provisioned pool) arrive after the cold start; a smaller
        target cancels pending orders newest-first and removes active
        workers at once. An order due at this tick counts from the first
        step; one still starting after its booked time is late and is
        expected at the next step.
        """
        orders = sorted(([o[0], o[1]] for o in self.orders), key=lambda o: o[0])
        base = self.ready
        new = 0
        if candidate >= self.expected:
            new = candidate - self.expected
        else:
            to_cancel = self.expected - candidate
            for order in reversed(orders):
                if to_cancel <= 0:
                    break
                take = min(order[1], to_cancel)
                order[1] -= take
                to_cancel -= take
            orders = [o for o in orders if o[1] > 0]
            base = max(0, base - to_cancel)
        # A starter still reported after its booked time is late: expect it at
        # the next step, and let the observed ready count stand for this one.
        late_at = self.t_s + self._dt
        orders = [[r if r >= self.t_s - 1e-6 else late_at, c] for r, c in orders]
        out = []
        for k in range(self._plan_steps):
            t_k = self.t_s + k * self._dt
            n = base + sum(c for r, c in orders if r <= t_k)
            if new and k >= self._lag_steps:
                n += new
            out.append(max(0, n))  # zero while nothing in the pool is ready
        return out


class MPCAutoscaler:
    """MPC over a capacity model with pending replicas and guarded scale-down."""

    consumes_replay_telemetry = True
    telemetry_interval_s = COMPLETION_FEEDBACK_INTERVAL_S

    def __init__(
        self,
        *,
        capacity_model: CapacityModel,
        mode: str = "agg",
        slo_ttft_ms: float = 200.0,
        slo_itl_ms: float = 50.0,
        gpus_per_worker: int = 1,
        poll_interval_s: float = 5.0,
        min_replicas: int = 1,
        max_replicas: int = 16,
        cold_start_s: float = 30.0,
        rho_scale: float = 1.0,
        patience: float = 1.0,
        target_margin: float | None = None,
        burst_sigma: float = 0.0,
        scale_up: bool = True,
        scale_down: bool = True,
        prefill_gpus_per_worker: int | None = None,
        kv_transfer_gbps: float | None = None,
        kv_bytes_per_token: int | None = None,
        feasible_targets: tuple[tuple[int, int], ...] | None = None,
        short_output_itl: str = "skip",
    ) -> None:
        self._capacity = capacity_model
        self._mode = mode
        self._slo_ttft = slo_ttft_ms
        self._slo_itl = slo_itl_ms
        self._feedback = OutcomeFeedback(
            slo={"ttft_ms": slo_ttft_ms, "itl_ms": slo_itl_ms},
            short_output_itl=short_output_itl,
            window_s=max(poll_interval_s, _RHO_WINDOW_S),
        )
        self._latency_prediction: Any = None
        self._short_output_itl = short_output_itl
        # Share of requests within each objective against the mean latency. A
        # request's ITL is a mean over its own tokens and stays near the mean
        # of its interval; its TTFT does not.
        self._good_ttft = GoodnessCurve(width=0.3)
        self._good_itl = GoodnessCurve(width=0.15)
        # A request of one output token has no ITL: the scorer waives it or
        # counts it as missed. These requests have their share and their own
        # TTFT curve; the two curves above cover the other requests.
        self._short_outputs = FadingShare()
        self._good_ttft_short = GoodnessCurve(width=0.3)
        # Multiplies the efficiency weight: above one the controller gives up
        # more good completions for a GPU-second, below one fewer.
        self._rho_scale = rho_scale
        # A worker is removed once what its removal saves, summed over the
        # decisions since it began to save, has paid for the GPU time the
        # worker holds while its requests finish. ``patience`` scales that
        # price. An addition is taken at once.
        self._patience = patience
        # Either direction can be switched off: the fleet then never grows,
        # or never shrinks, from where the run starts it.
        self._scale_up = scale_up
        self._scale_down = scale_down
        self._scale_up_price = _SCALE_UP_PRICE if scale_up else _PRICED_OUT
        self._scale_down_price = _SCALE_DOWN_PRICE if scale_down else _PRICED_OUT
        # Constrained form: the cheapest fleet whose predicted latency stays
        # within this multiple of the objectives over the horizon. Unset, the
        # fleet is chosen by good completions against GPU time.
        self._target_margin: Any = target_margin
        # A smaller fleet must hold the target with this much room.
        self._down_room = 0.85
        # Measured over modelled latency (log), TTFT and ITL, of the fleet in
        # service: the model then only has to give the ratio between fleets.
        self._anchor = [0.0, 0.0]
        # Outcomes of requests that were in flight at a fleet change belong to
        # neither fleet: they are not learned from until this time.
        self._hold_until = 0.0
        # Decode requests in the latest pass of every rank, summed: the load
        # that is in service now, read without the lag of an arrival rate.
        self._in_flight = 0.0
        # Requests whose outcome the goodness curve has seen. Before it has
        # seen some, the fleet is not reduced on the model's word alone.
        self._learned_requests = 0
        self._warm_up_requests = 30
        # The load the requests that complete now were served under.
        self._load_ema: float | None = None
        self._observed_outcomes: dict[str, Any] | None = None
        # Telemetry delivered since the last decision: a poll interval longer
        # than the telemetry interval spans several samples.
        self._unread_samples: list = []
        self._gpus_per_worker = gpus_per_worker
        self._poll_interval_s = poll_interval_s
        self._min_replicas = min_replicas
        self._max_replicas = max_replicas
        if feasible_targets is None:
            prefills = (
                range(min_replicas, max_replicas + 1) if mode == "disagg" else (0,)
            )
            feasible_targets = tuple(
                (p, d) for p in prefills for d in range(min_replicas, max_replicas + 1)
            )
        self._fleet_targets = tuple(
            (p, d)
            for p, d in feasible_targets
            if min_replicas <= d <= max_replicas
            and (min_replicas <= p <= max_replicas if mode == "disagg" else p == 0)
        )
        if not self._fleet_targets:
            raise ValueError("MPC has no feasible fleet within this run's limits")
        if mode == "agg":
            counts = sorted({d for _, d in self._fleet_targets})
            self._min_replicas, self._max_replicas = counts[0], counts[-1]
            # The aggregate search considers every size between its bounds.
            if len(counts) != counts[-1] - counts[0] + 1:
                raise ValueError(
                    "MPC needs a contiguous range of aggregate fleet sizes"
                )

        self._deadband_fraction = 0.05
        self._shape_tau_s = 60.0

        self._current_replicas: int = self._min_replicas

        # Dinkelbach weight = goodput per GPU-second of the run so far.
        self._rho = _RHO_FLOOR
        self._good_ema: float | None = None
        self._gpu_ema: float | None = None

        self._isl_now: float = 512.0
        self._isl_ema: float | None = None
        self._osl_ema: float = 128.0
        self._osl_seen = False
        self._kv_hit_ema: float = 0.0
        self._kv_hit_seen = False
        # The online bias compares each tick with the one before it.
        self._prev_inflight: float | None = None
        self._prev_queue: int = 0
        self._prev_ready: int = 0
        # Disaggregated pools each carry their own bias: [prefill, decode].
        # The prefill one compares each tick with the one before it: prefill
        # (in flight, queue, ready) and the decode queue.
        self._pool_bias = [1.0, 1.0]
        self._prev_prefill: tuple[float, int, int, int] | None = None
        # The frame each decode rank reported at the previous decision.
        self._counted_passes: dict = {}
        self._traffic_observed = False

        # The planning horizon includes the startup lag.
        self._cold_start_s = max(0.0, cold_start_s)
        self._lag_steps = math.ceil(self._cold_start_s / max(1e-6, poll_interval_s))
        self._plan_steps = self._lag_steps + _HORIZON_STEPS
        self._forecaster = _ArrivalForecaster(
            bin_s=3 * poll_interval_s,
            tau_s=self._cold_start_s or 30.0,
            trend_window_s=120.0,
            plan_s=self._plan_steps * poll_interval_s,
        )
        self._forecaster.early_sigma = burst_sigma

        self._prefill_gpus = prefill_gpus_per_worker or gpus_per_worker
        self._kv_transfer_gbps = kv_transfer_gbps
        self._kv_bytes_per_token = kv_bytes_per_token
        book_kwargs: dict[str, Any] = {
            "cold_start_s": self._cold_start_s,
            "dt": poll_interval_s,
            "plan_steps": self._plan_steps,
            "lag_steps": self._lag_steps,
        }
        # One order book per pool. Aggregated serving has one pool, kept in
        # the decode book.
        self._book_p = _PoolBook(min_replicas, **book_kwargs)
        self._book_d = _PoolBook(self._min_replicas, **book_kwargs)

    # ---- scheduling ------------------------------------------------------- #

    def on_telemetry(self, sample) -> None:
        self._feedback.observe(sample)
        latest = self._feedback.latest
        # A repeated final sample leaves ``latest`` as it was.
        if not self._unread_samples or self._unread_samples[-1][0] is not latest:
            self._unread_samples.append((latest, self._feedback.latest_interval))

    def _observe_outcomes(self, now_s, fleet) -> None:
        self._observed_outcomes = self._feedback.view(now_s)
        prediction = self._latency_prediction
        for sample, interval in self._unread_samples:
            if interval is not None:
                self._observe_shares(sample, interval)
            if prediction is None or interval is None:
                continue
            # Only a steady fleet's outcomes belong to the prediction made
            # for it.
            actual = tuple(
                len(sample["active_" + role + "_ids"]) for role in ("prefill", "decode")
            )
            if (
                prediction[0] != fleet
                or actual != fleet
                or sample["interval_start_ms"] / 1000 < prediction[3]
                or any(
                    sample[state + "_" + role + "_ids"]
                    for state in ("starting", "draining")
                    for role in ("prefill", "decode")
                )
            ):
                continue
            if sample["interval_start_ms"] / 1000 < self._hold_until:
                continue
            traffic = sample["traffic"]
            ttft = traffic["avg_ttft_ms"] if traffic["ttft_count"] else None
            itl = traffic["avg_itl_ms"] if traffic["itl_count"] else None
            if ttft is None:
                continue
            gain = min(1.0, (interval.end_s - interval.start_s) / _ANCHOR_TAU_S)
            for index, measured in ((0, ttft), (1, itl)):
                modelled = prediction[1 + index]
                if measured and modelled > 0:
                    ratio = math.log(min(4.0, max(0.25, measured / modelled)))
                    self._anchor[index] += gain * (ratio - self._anchor[index])
        self._unread_samples.clear()

    def _observe_shares(self, sample, interval) -> None:
        """File a batch of completed requests under the margins of its own means.

        The latency sample is drawn from the requests that completed in the
        interval. The key and the outcome come from the same requests, so the
        record holds whatever the fleet was doing, and however long ago the
        requests arrived.
        """
        self._learned_requests += interval.terminal
        feedback = sample["completion_feedback"]
        pairs = feedback["latency_samples"]
        if not pairs:
            return
        at = sample["sampled_at_ms"] / 1000
        count = len(pairs)
        # The pairs stand for the completions that produced a first token; a
        # completion without one held no objective.
        completed = min(interval.completed, feedback["latency_population"])
        mean_ttft = sum(ttft for ttft, _ in pairs) / count
        # Both kinds of request are recorded under the interval's mean TTFT,
        # each with its own share within the objective: the ITL rule of a
        # one-token request must meet that request's TTFT, not the others'.
        for curve, ttfts in (
            (self._good_ttft, [ttft for ttft, itl in pairs if itl is not None]),
            (self._good_ttft_short, [ttft for ttft, itl in pairs if itl is None]),
        ):
            if ttfts:
                share = len(ttfts) / count
                within = sum(ttft <= self._slo_ttft for ttft in ttfts) / len(ttfts)
                # A request that ended without completing held no objective.
                curve.observe(
                    mean_ttft / self._slo_ttft,
                    within * share * completed,
                    share * interval.terminal,
                    at,
                )
        itls = [itl for _, itl in pairs if itl is not None]
        measured = len(itls) / count * completed
        self._short_outputs.observe(completed - measured, completed, at)
        if not itls:
            return
        within = sum(itl <= self._slo_itl for itl in itls) / len(itls)
        self._good_itl.observe(
            sum(itls) / len(itls) / self._slo_itl, within * measured, measured, at
        )

    def initial_tick(self, start_s: float) -> ScheduledTick:
        return ScheduledTick(
            at_s=start_s,
            need_worker_states=True,
            need_worker_fpm=True,
            need_traffic_metrics=True,
            use_full_traffic_metrics=True,
            traffic_metrics_duration_s=self._poll_interval_s,
        )

    def _effects(self, t_s: float, prefill: int | None, decode: int) -> PlannerEffects:
        return PlannerEffects(
            scale_to=ScalingDecision(num_prefill=prefill, num_decode=decode),
            next_tick=self.initial_tick(t_s + self._poll_interval_s),
        )

    # ---- plant model helpers --------------------------------------------- #

    def _mu(self, rps: float, n: int) -> float:
        """Per-worker service rate (req/s) for the fleet ``n`` offered ``rps``."""
        return self._capacity.service_rate(
            rps / max(1, n), self._isl_now, self._osl_ema, self._kv_hit_ema
        )

    def _prefill_ms(self) -> float:
        return self._capacity.prefill_ms(
            max(1.0, self._isl_now * (1.0 - self._kv_hit_ema))
        )

    def _queue_plan(
        self, forecast_rps: list[float], queue_depth: float, candidate: int
    ) -> list[tuple]:
        """Per-step plan for ``candidate``.

        Each entry is ``(queue_after, ttft_arrivals_ms, served, n_active,
        ttft_served_ms, saturated)``: the backlog after the step, the TTFT a
        request arriving at the end of the step sees, the requests completed
        during the step, the active fleet, the wait the served requests saw,
        and whether the fleet ran with a backlog.
        """
        dt = self._poll_interval_s
        schedule = self._book_d.schedule(candidate)
        queue = float(queue_depth)
        plan = []
        for k in range(self._plan_steps):
            rps = forecast_rps[min(k, len(forecast_rps) - 1)]
            n_active = schedule[k]
            mu = n_active * self._mu(rps, n_active)
            t_p = self._first_token_ms(rps, n_active, k)
            served = min(queue + rps * dt, mu * dt)
            ttft_served = queue / max(1e-6, mu) * 1000.0 + t_p
            # Requests that wait for the next pass are not a backlog: a step
            # is saturated when it cannot serve what it is offered.
            saturated = queue + rps * dt > mu * dt + 0.5
            queue = max(0.0, queue + (rps - mu) * dt)
            plan.append(
                (
                    queue,
                    queue / max(1e-6, mu) * 1000.0 + t_p,
                    served,
                    n_active,
                    ttft_served,
                    saturated,
                )
            )
        return plan

    def _backlog_clears(
        self, forecast_rps: list[float], queue_depth: float, candidate: int
    ) -> bool:
        plan = self._queue_plan(forecast_rps, queue_depth, candidate)
        return plan[-1][0] <= 0.5

    def _warm_start_candidates(self) -> list[int]:
        cur = self._current_replicas
        result: list[int] = []
        seen: set[int] = set()
        for delta in range(self._max_replicas + 1):
            for c in (cur + delta, cur - delta):
                if c in seen or c < self._min_replicas or c > self._max_replicas:
                    continue
                seen.add(c)
                result.append(c)
        return result

    def _good_fraction(self, ttft_ms: float, itl_ms: float) -> float:
        """Expected share of good requests at the predicted mean latencies.

        A request with an ITL is good when it holds both objectives; the two
        shares are learned separately and multiplied. A request of one output
        token has none: as the scorer's policy says, it is good when it holds
        its TTFT, or never.
        """
        margin = math.exp(self._anchor[0]) * ttft_ms / self._slo_ttft
        ttft_ok = self._good_ttft.fraction(margin)
        itl_ok = self._good_itl.fraction(
            math.exp(self._anchor[1]) * itl_ms / self._slo_itl
        )
        short = self._short_outputs.share
        good = (1.0 - short) * ttft_ok * itl_ok
        if self._short_output_itl != "fail":
            good += short * self._good_ttft_short.fraction(margin)
        return good

    def _margin(self, ttft_ms: float, itl_ms: float) -> float:
        """Predicted latency over its objective, the larger of TTFT and ITL."""
        return max(
            math.exp(self._anchor[0]) * ttft_ms / self._slo_ttft,
            math.exp(self._anchor[1]) * itl_ms / self._slo_itl,
        )

    def _plan_margin(
        self,
        n_replicas: int,
        forecast_rps: list[float],
        queue_depth: float,
        start: int = 0,
    ) -> float:
        """Largest margin of the aggregated fleet ``n_replicas`` from step ``start`` on."""
        worst = 0.0
        for k, (_, _, _, n_active, ttft_served, saturated) in enumerate(
            self._queue_plan(forecast_rps, queue_depth, n_replicas)
        ):
            if k < start:
                continue
            rps = forecast_rps[min(k, len(forecast_rps) - 1)]
            worst = max(
                worst,
                self._margin(
                    ttft_served, self._step_itl_ms(rps, n_active, saturated, k)
                ),
            )
        return worst

    def _target_action(
        self,
        forecast_rps: list[float],
        forecast_hi: list[float],
        queue_depth: float,
        expected: int,
        can_downsize: bool,
    ) -> int:
        """The smallest fleet that holds the target margin.

        A larger fleet is taken as soon as the plan needs it. Workers ordered
        now are ready after the cold start, and until then such a fleet runs
        as the current one: what the plan misses there no order can change,
        so a fleet that keeps or adds workers is judged from the step they
        can be ready. A smaller one acts at once and must hold the target
        with room to spare under the upper forecast.
        """
        margins = {}
        need = None
        for n in range(self._min_replicas, self._max_replicas + 1):
            start = self._lag_steps if n >= expected else 0
            margins[n] = self._plan_margin(n, forecast_rps, queue_depth, start)
            if margins[n] <= self._target_margin:
                need = n
                break
        if need is None:
            # No fleet holds the target: the smallest that comes as close as any.
            closest = min(margins.values()) * (1.0 + 1e-6)
            need = min(n for n, margin in margins.items() if margin <= closest)
        if not self._scale_up:
            need = min(need, expected)
        if need >= expected or not can_downsize:
            return max(need, expected)
        room = self._target_margin * self._down_room
        for n in range(need, expected):
            if (
                self._paid(0, expected - n)
                and self._plan_margin(n, forecast_hi, queue_depth) <= room
            ):
                return n
        return expected

    def _residence_s(self) -> float:
        """How long a request that starts now stays in service, at most a minute."""
        return min(60.0, max(2.0 * self._poll_interval_s, self._stay_s()))

    def _stay_s(self) -> float:
        seen = self._observed_outcomes or {}
        itl = seen.get("mean_itl_ms") or self._slo_itl
        ttft = seen.get("mean_ttft_ms") or 0.0
        return (ttft + self._capacity.decode_steps(self._osl_ema) * itl) / 1000.0

    def _window(self, k: int) -> tuple[float, float]:
        """Step ``k`` of the plan, in seconds from now."""
        return (k * self._poll_interval_s, (k + 1) * self._poll_interval_s)

    def _first_token_ms(self, rps: float, n_active: int, k: int = 0) -> float:
        """Time to the first token of a request that does not queue."""
        if n_active < 1:
            return self._prefill_ms()
        return self._capacity.group_pass(
            rps / n_active,
            self._isl_now,
            self._osl_ema,
            self._kv_hit_ema,
            self._per_rank(n_active),
            self._window(k),
        )[1]

    def _per_rank(self, n_active: int) -> float:
        """Requests in flight on one decode rank if ``n_active`` workers share them."""
        return self._in_flight / (max(1, n_active) * self._capacity.decode_parallelism)

    def _observe_in_flight(self, fpm) -> None:
        ranks = ((fpm.decode if fpm is not None else None) or {}).values()
        self._in_flight = float(
            sum(m.scheduled_requests.num_decode_requests for m in ranks)
        )

    def _step_itl_ms(
        self, rps: float, n_active: int, saturated: bool, k: int = 0
    ) -> float:
        return self._capacity.itl_ms(
            rps / max(1, n_active),
            self._isl_now,
            self._osl_ema,
            self._kv_hit_ema,
            saturated=saturated,
            in_flight=self._per_rank(n_active),
            window=self._window(k),
        )

    def _evaluate_candidate(
        self,
        n_replicas: int,
        forecast_rps: list[float],
        queue_depth: float,
        start: int = 0,
    ) -> float:
        """Negative Dinkelbach surrogate: -(good completions - rho * GPU-seconds).

        Over the plan from step ``start`` on.
        """
        dt = self._poll_interval_s
        total = 0.0
        for k, (_, _, served, n_active, ttft_served, saturated) in enumerate(
            self._queue_plan(forecast_rps, queue_depth, n_replicas)
        ):
            if k < start:
                continue
            rps = forecast_rps[min(k, len(forecast_rps) - 1)]
            itl = self._step_itl_ms(rps, n_active, saturated, k)
            total += served * self._good_fraction(ttft_served, itl)
            # The provisioned count is charged, starting workers included.
            total -= self._rho * n_replicas * self._gpus_per_worker * dt
        cost = -total
        delta = n_replicas - self._current_replicas
        worker_second = self._rho * self._gpus_per_worker
        if delta > 0:
            cost += self._scale_up_price * worker_second * delta
        elif delta < 0:
            cost += self._scale_down_price * worker_second * abs(delta)
        return cost

    def _drain_s(self) -> float:
        """How long a removed worker keeps its GPUs: until its longest request is done.

        Output lengths have a long tail, so the last request of a worker stays
        several mean residence times.
        """
        return min(1800.0, 3.0 * self._stay_s())

    def _prefill_drain_s(self) -> float:
        """How long a removed prefill worker keeps its GPUs: its last passes."""
        seen = self._observed_outcomes or {}
        return 3.0 * (seen.get("mean_ttft_ms") or self._slo_ttft) / 1000.0

    def _switch_price(self, prefill: int, decode: int, patience: float) -> float:
        """What a change by these many workers costs, in good completions.

        A worker that is removed holds its GPUs until its requests are done,
        and a worker that is added will be removed again. The change is worth
        taking once the other fleet's advantage has added up to that GPU time
        at the going rate of good completions per GPU-second. A removal taken
        on a shorter advantage loses more to the drain than it saves when the
        load returns, and a longer wait gives away what a steady lower load
        would save.
        """
        return (
            patience
            * self._rho
            * (
                abs(prefill) * self._prefill_gpus * self._prefill_drain_s()
                + abs(decode) * self._gpus_per_worker * self._drain_s()
            )
        )

    def _paid(self, prefill: int, decode: int) -> bool:
        """Whether each pool's credit covers the removal of these many of its workers."""
        return (
            prefill <= 0
            or self._book_p.down_credit
            >= self._switch_price(prefill, 0, self._patience)
        ) and (
            decode <= 0
            or self._book_d.down_credit >= self._switch_price(0, decode, self._patience)
        )

    def _update_rho(self, observed_rps: float, queue_depth: int) -> None:
        """Measured goodput/GPU-second; use the model until completions arrive."""
        dt = self._poll_interval_s
        ready = self._book_d.ready  # zero ready workers complete nothing
        mu = ready * self._mu(observed_rps, ready)
        saturated = queue_depth + observed_rps * dt > mu * dt + 0.5
        self._load_ema = (
            observed_rps
            if self._load_ema is None
            else 0.5 * (self._load_ema + observed_rps)
        )
        ttft = queue_depth / max(1e-6, mu) * 1000.0 + self._first_token_ms(
            self._load_ema, ready
        )
        itl = self._step_itl_ms(self._load_ema, ready, saturated)
        # Labelled with the workers the latencies were modelled for. While a
        # worker is starting that is not the expected fleet, and the
        # latency level does not learn from the prediction.
        self._latency_prediction = (
            (0, ready),
            ttft,
            itl,
            self._book_d.t_s,
        )
        if (
            self._observed_outcomes
            and self._observed_outcomes["terminal_requests"] > 0
            and self._observed_outcomes["gpu_seconds"] > 0
        ):
            self._rho = max(_RHO_FLOOR, self._observed_outcomes["goodput_per_gpu"])
            return
        served = min(queue_depth + observed_rps * dt, mu * dt)
        good = served * self._good_fraction(ttft, itl)
        gpu = max(1, self._book_d.expected) * self._gpus_per_worker * dt
        alpha = dt / _RHO_WINDOW_S
        if self._good_ema is None or self._gpu_ema is None:
            self._good_ema, self._gpu_ema = good, gpu
        else:
            self._good_ema = (1.0 - alpha) * self._good_ema + alpha * good
            self._gpu_ema = (1.0 - alpha) * self._gpu_ema + alpha * gpu
        self._rho = max(_RHO_FLOOR, self._good_ema / max(1e-6, self._gpu_ema))

    # ---- online bias ------------------------------------------------------ #

    def _update_bias(
        self, fpm, ready: int, observed_rps: float, queue_depth: int
    ) -> None:
        """Measure capacity from completions during saturated intervals.

        completions = arrivals - d(queued + running). When the queue stayed
        a backlog across the interval and the ready fleet
        did not change, completions per ready worker-second is a capacity
        sample for the capacity model's bias.
        """
        running = 0
        if fpm is not None:
            for pool in (fpm.prefill, fpm.decode):
                if pool:
                    for m in pool.values():
                        running += m.scheduled_requests.num_prefill_requests
                        running += m.scheduled_requests.num_decode_requests
        inflight = float(queue_depth + running)
        # Requests that wait for the next pass are not a backlog: a queue is
        # one when it holds more than a poll interval's arrivals.
        backlog = max(_BACKLOG_REQUESTS, observed_rps * self._poll_interval_s)
        if (
            self._prev_inflight is not None
            and ready > 0
            and ready == self._prev_ready
            and self._prev_queue > backlog
            and queue_depth > backlog
        ):
            arrivals = observed_rps * self._poll_interval_s
            completions = arrivals - (inflight - self._prev_inflight)
            if completions > 0:
                measured = completions / ready / self._poll_interval_s
                self._capacity.observe_saturated(
                    measured,
                    observed_rps / ready,
                    self._isl_now,
                    self._osl_ema,
                    self._kv_hit_ema,
                )
        self._prev_inflight = inflight
        self._prev_queue = queue_depth
        self._prev_ready = ready

    # ---- control loop ------------------------------------------------------ #

    async def tick(
        self, scheduled_tick: ScheduledTick, tick_input: TickInput
    ) -> PlannerEffects:
        effects, book = await self.decide(scheduled_tick, tick_input)
        book()
        return effects

    async def decide(
        self, scheduled_tick: ScheduledTick, tick_input: TickInput
    ) -> tuple[PlannerEffects, Callable[..., None]]:
        """The fleet for this tick, and the call that books it.

        The tick's observations are taken in here. What follows from the
        decision itself is entered by the returned call alone: the orders of
        the workers it adds, the hold on calibration while the fleet changes,
        the scale-down credit it spends. A decision that is not applied is
        not booked, and the ticks after it plan as if it had not been made.
        One that was applied with other targets is booked with those: the
        call takes them as a ``ScalingDecision``.
        """
        if self._mode == "disagg":
            return self._decide_disagg(scheduled_tick, tick_input)
        t_s = scheduled_tick.at_s
        wc = tick_input.worker_counts
        traffic = tick_input.traffic
        fpm = tick_input.fpm_observations

        if wc is not None:
            self._current_replicas = current_replica_target(
                wc, role="decode", minimum=self._min_replicas
            )
        expected = self._current_replicas
        ready = wc.ready_num_decode if wc is not None else None
        ready = min(expected, ready) if ready is not None else expected
        book = self._book_d
        if book.reconcile(t_s, ready, expected):
            self._hold_until = max(self._hold_until, t_s + self._residence_s())
        self._observe_outcomes(t_s, (0, expected))

        observed_rps = self._observe_traffic(traffic)
        if not self._traffic_observed:
            return self._effects(t_s, None, expected), self._booking(t_s, [])

        # None (no rank reported) counts as no observed backlog.
        queue_depth = aggregate_queue_depth(fpm, pool="all") or 0

        self._observe_in_flight(fpm)
        self._update_bias(fpm, book.ready, observed_rps, queue_depth)
        self._update_rho(observed_rps, queue_depth)
        self._rho *= self._rho_scale

        self._forecaster.update(
            observed_rps * self._poll_interval_s, self._poll_interval_s
        )

        forecast_rps, forecast_hi = self._forecaster.forecast(
            self._plan_steps, self._poll_interval_s
        )

        # Lag-aware queue-spike floor: the smallest target whose
        # plan clears the backlog; never below the provisioned fleet while
        # orders are pending, so a marginal plan cannot cancel them.
        reactive_floor = self._min_replicas
        if self._scale_up and queue_depth > max(
            _BACKLOG_REQUESTS, observed_rps * self._poll_interval_s
        ):
            start = book.expected if book.pending > 0 else self._min_replicas
            floor = self._max_replicas
            for n in range(start, self._max_replicas + 1):
                if self._backlog_clears(forecast_rps, queue_depth, n):
                    floor = n
                    break
            reactive_floor = max(reactive_floor, floor)
        reactive_floor = min(reactive_floor, self._max_replicas)

        # Scale-down rule: eligibility accrues only while no orders
        # are pending and one replica fewer stays feasible under the upper
        # forecast; it takes one cold start of consecutive ticks to unlock.
        held_cost = self._evaluate_candidate(expected, forecast_hi, queue_depth)

        def smaller_is_better(n: int) -> bool:
            """A smaller fleet scores better even if the upper forecast comes true."""
            return self._evaluate_candidate(n, forecast_hi, queue_depth) < held_cost

        eligible = (
            self._scale_down
            and book.pending == 0
            and expected > self._min_replicas
            and self._learned_requests >= self._warm_up_requests
        )
        # What one replica fewer saves over the plan, in good completions.
        saving = float("-inf")
        if eligible and self._target_margin is None:
            saving = held_cost - self._evaluate_candidate(
                expected - 1, forecast_hi, queue_depth
            )
        elif eligible and (
            self._plan_margin(expected - 1, forecast_hi, queue_depth)
            <= self._target_margin * self._down_room
        ):
            saving = (
                self._rho
                * self._gpus_per_worker
                * self._plan_steps
                * self._poll_interval_s
            )
        book.downsize_ticks = book.downsize_ticks + 1 if saving > 0 else 0
        book.down_credit = max(0.0, book.down_credit + saving / self._plan_steps)
        can_downsize = book.downsize_ticks >= max(1, self._lag_steps) and self._paid(
            0, 1
        )

        # Workers ordered now are ready after the cold start, and until then
        # a fleet that adds workers serves as the current one: the fleets are
        # scored from that step on. A reduction serves from the first step and
        # has passed its guards over the whole plan.
        best_cost = float("inf")
        best_action = expected
        current_cost = None
        consecutive_worse = 0

        for n_replicas in self._warm_start_candidates():
            if n_replicas > expected and not self._scale_up:
                continue
            if n_replicas < expected and not (
                can_downsize
                and self._paid(0, expected - n_replicas)
                and smaller_is_better(n_replicas)
            ):
                continue
            cost = self._evaluate_candidate(
                n_replicas, forecast_rps, queue_depth, self._lag_steps
            )
            if n_replicas == expected:
                current_cost = cost
            if cost < best_cost:
                best_cost = cost
                best_action = n_replicas
                consecutive_worse = 0
            else:
                consecutive_worse += 1
                if consecutive_worse >= 4:
                    break

        if current_cost is not None and best_action != expected:
            improvement = (current_cost - best_cost) / max(1e-6, abs(current_cost))
            if improvement < self._deadband_fraction:
                best_action = expected

        if self._target_margin is not None:
            best_action = self._target_action(
                forecast_rps, forecast_hi, queue_depth, expected, can_downsize
            )
        best_action = max(best_action, reactive_floor, self._min_replicas)
        best_action = min(best_action, self._max_replicas)
        return (
            self._effects(t_s, None, best_action),
            self._booking(t_s, [(book, expected, best_action)]),
        )

    def _booking(
        self, t_s: float, pools: list[tuple[_PoolBook, int, int]]
    ) -> Callable[..., None]:
        """The call that books a decision. ``pools`` holds the order book,
        the fleet and the target of each pool, the decode pool last. The
        call takes the decision that was applied where it is not this one;
        a pool that one leaves out keeps its fleet."""

        def book_decision(applied: ScalingDecision | None = None) -> None:
            booked = []
            for book, fleet, target in pools:
                chosen: int | None = target
                if applied is not None:
                    chosen = (
                        applied.num_prefill
                        if book is self._book_p
                        else applied.num_decode
                    )
                booked.append((book, fleet, fleet if chosen is None else chosen))
            changed = [book for book, fleet, target in booked if target != fleet]
            if changed:
                # Added workers join the fleet in service after the cold start.
                adds = any(target > fleet for _, fleet, target in booked)
                joins = self._cold_start_s if adds else 0.0
                self._hold_until = t_s + joins + self._residence_s()
            for book in changed:
                book.downsize_ticks = 0
                book.down_credit = 0.0
            for book, _, target in booked:
                book.book(t_s, target)
            if booked:
                self._current_replicas = booked[-1][2]

        return book_decision

    # ---- disaggregated pools ------------------------------------ #

    def _observe_traffic(self, traffic) -> float:
        """Update the shape EWMAs; return the observed request rate."""
        observed_rps = 0.0
        observed_isl = 512.0
        if traffic is not None:
            duration = traffic.duration_s if traffic.duration_s else 0.0
            num_req = traffic.num_req if traffic.num_req else 0
            if duration > 0:
                self._traffic_observed = True
                observed_rps = num_req / duration
            observed_isl = float(traffic.isl) if traffic.isl else 512.0
            if num_req > 0:
                a = min(1.0, self._poll_interval_s / self._shape_tau_s)
                self._isl_ema = (
                    observed_isl
                    if self._isl_ema is None
                    else (1 - a) * self._isl_ema + a * observed_isl
                )
                if traffic.osl:
                    osl = float(traffic.osl)
                    self._osl_ema = (
                        osl if not self._osl_seen else (1 - a) * self._osl_ema + a * osl
                    )
                    self._osl_seen = True
                if traffic.kv_hit_rate is not None:
                    hit = float(traffic.kv_hit_rate)
                    self._kv_hit_ema = (
                        hit
                        if not self._kv_hit_seen
                        else (1 - a) * self._kv_hit_ema + a * hit
                    )
                    self._kv_hit_seen = True
        self._isl_now = self._isl_ema if self._isl_ema is not None else observed_isl
        return observed_rps

    def _kv_transfer_ms(self) -> float:
        if not self._kv_transfer_gbps or not self._kv_bytes_per_token:
            return 0.0
        bits = self._isl_now * self._kv_bytes_per_token * 8.0
        return bits / (self._kv_transfer_gbps * 1e9) * 1000.0

    def _prefill_work_ms(self) -> float:
        """A request's own time on a prefill worker: every pass of its prompt.

        Without waiting and without batch mates, so a prompt that fits one
        pass takes that pass.
        """
        return self._capacity.prefill_pass(0.0, self._isl_now, self._kv_hit_ema)[2]

    def _mu_prefill(self) -> float:
        """Requests/s one prefill worker sustains: serial prefill plus KV transfer (bias applied)."""
        return self._pool_bias[0] * (
            1000.0
            / max(
                1e-3,
                self._prefill_work_ms() / self._capacity.prefill_parallelism
                + self._kv_transfer_ms(),
            )
        )

    def _mu_decode(self) -> float:
        """Requests/s one decode worker sustains at its KV concurrency cap (bias applied)."""
        isl, osl = max(1.0, self._isl_now), max(1.0, self._osl_ema)
        c = self._capacity.saturated_concurrency(isl, osl)
        t_d = self._decode_step_ms(c, isl, osl) / 1000.0
        return (
            self._capacity.decode_parallelism
            * c
            / max(1e-3, self._capacity.decode_steps(osl) * t_d)
        )

    def _update_pool_bias(
        self, fpm, observed_rps: float, queues: tuple[int, int]
    ) -> None:
        """Correct each pool's model from what that pool measured.

        Prefill is limited by throughput. Requests leave it at ``arrivals -
        d(prefill queued + running)``. When its queue stayed above the
        backlog threshold across the interval and its ready count did not
        change, that throughput per ready worker-second is a capacity sample.
        The sample also needs the decode queue at or below the threshold: a
        prefill worker that cannot hand its requests over is held up by
        decode, and what it then delivers is not its capacity.

        Decode is limited by its step time: the ITL target is reached long
        before a rank fills up and a queue forms. Every decode rank reports
        the time of its latest forward pass and the requests in it, so the
        modelled step time of those batches over the measured one is a
        capacity sample at every decision, at any load.
        """
        dt = self._poll_interval_s
        threshold = _BACKLOG_REQUESTS
        running = sum(
            m.scheduled_requests.num_prefill_requests
            + m.scheduled_requests.num_decode_requests
            for m in ((fpm.prefill if fpm is not None else None) or {}).values()
        )
        prefill = (float(queues[0] + running), queues[0], self._book_p.ready, queues[1])
        before, self._prev_prefill = self._prev_prefill, prefill
        if before is not None:
            inflight, queue, ready, decode_queue = prefill
            delivered = observed_rps * dt - (inflight - before[0])
            if (
                ready > 0
                and ready == before[2]
                and min(queue, before[1]) > max(threshold, observed_rps * dt)
                and max(decode_queue, before[3]) <= threshold
                and delivered > 0
            ):
                self._pool_bias[0] = _corrected(
                    self._pool_bias[0],
                    delivered / ready / dt,
                    self._mu_prefill() / self._pool_bias[0],
                )

        isl, osl = max(1.0, self._isl_now), max(1.0, self._osl_ema)
        measured_ms = modelled_ms = 0.0
        decode = (fpm.decode if fpm is not None else None) or {}
        for rank, m in decode.items():
            # The replay keeps a rank's latest frame until the rank reports
            # again, so a frame counts at the first decision that sees it.
            if self._counted_passes.get(rank) is m:
                continue
            batch = m.scheduled_requests
            # An idle rank reports no pass, and a pass that also prefills is
            # not a decode step.
            if (
                m.wall_time > 0
                and batch.num_decode_requests > 0
                and batch.num_prefill_requests == 0
            ):
                measured_ms += m.wall_time * 1000.0
                modelled_ms += self._capacity.decode_step_ms(
                    batch.num_decode_requests, isl, osl
                )
        self._counted_passes = dict(decode)
        if measured_ms > 0:
            # Capacity is the reciprocal of the step time.
            self._pool_bias[1] = _corrected(
                self._pool_bias[1], modelled_ms, measured_ms
            )

    def _decode_step_ms(self, concurrency: float, isl: float, osl: float) -> float:
        """Decode step time of the decode pool (bias applied)."""
        return self._capacity.decode_step_ms(concurrency, isl, osl) / self._pool_bias[1]

    def _decode_itl_ms(
        self, load_per_worker: float, n_decode: int = 0, k: int = 0
    ) -> float:
        """Decode step time at the pool's concurrency (no prefill on the worker).

        The concurrency in step ``k`` of the plan is that of Little's law at
        the offered load, reached from the requests in flight if ``n_decode``
        workers share them.
        """
        isl, osl = max(1.0, self._isl_now), max(1.0, self._osl_ema)
        cap = self._capacity.saturated_concurrency(isl, osl)
        load_per_rank = load_per_worker / self._capacity.decode_parallelism
        in_flight = self._per_rank(n_decode) if n_decode else 0.0
        window = self._window(k) if n_decode else None
        c = 1.0
        for _ in range(30):
            t_d = self._decode_step_ms(c, isl, osl) / 1000.0
            residence = self._capacity.decode_steps(osl) * t_d
            c_new = min(
                cap,
                max(
                    1.0,
                    self._capacity.concurrency(
                        load_per_rank * residence, in_flight, residence, window
                    ),
                ),
            )
            if abs(c_new - c) < 0.05:
                c = c_new
                break
            c = c_new
        return self._decode_step_ms(c, isl, osl)

    def _disagg_first_token_ms(
        self, rps: float, n_p: int, n_d: int, k: int = 0
    ) -> float:
        """Time to the first token of a request that meets no backlog.

        Its wait for the prefill pass in flight, its own passes, the KV
        transfer and the decode worker's step that produces the token.
        """
        if n_p < 1:
            return self._prefill_work_ms() + self._kv_transfer_ms()
        _, wait, own = self._capacity.prefill_pass(
            rps / n_p, self._isl_now, self._kv_hit_ema
        )
        step = self._decode_itl_ms(rps / max(1, n_d), n_d, k)
        return wait + own + self._kv_transfer_ms() + 1.5 * step

    def _stage_step(
        self,
        rps: float,
        q_p: float,
        q_d: float,
        cap_p: float,
        cap_d: float,
        first_token_ms: float,
        waiting: float = 0.0,
    ) -> tuple[float, float, float, float, bool]:
        """One interval of the prefill -> decode tandem queue.

        Prefill capacity applies to arrivals and to the prefill backlog.
        Decode capacity applies to what prefill hands over and to work already
        waiting at decode, which does not pass through prefill again. Returns
        the two backlogs after the interval, the TTFT of the requests it
        serves, the completed requests, and whether decode ran at capacity.

        ``waiting`` of the prefill queue wait for the pass in flight. They
        are served like the others, but the first-token time already holds
        their wait, so the queue wait is counted without them.
        """
        dt = self._poll_interval_s
        ttft = (
            max(0.0, q_p - waiting) / max(1e-6, cap_p) + q_d / max(1e-6, cap_d)
        ) * 1000.0 + first_token_ms
        prefilled = min(q_p + rps * dt, cap_p * dt)
        offered = q_d + prefilled
        served = min(offered, cap_d * dt)
        return (
            q_p + rps * dt - prefilled,
            offered - served,
            ttft,
            served,
            offered >= cap_d * dt,
        )

    def _pass_waiting(self, queue: float, rps: float) -> float:
        """How many of the measured prefill queue wait for the pass in flight.

        Requests that arrive during a pass are prefilled in the next one. They
        wait without being a backlog, and the first-token time of every fleet
        holds that wait. Their number is that of the fleet in service, at most
        the arrivals of one pass and at most what its next pass takes, so
        it is the same for every pair and an overloaded pool keeps its queue.
        """
        ready = self._book_p.ready
        if ready < 1:
            return 0.0
        length, wait, _ = self._capacity.prefill_pass(
            rps / ready, self._isl_now, self._kv_hit_ema
        )
        return min(
            float(queue),
            rps * min(wait, length) / 1000.0,
            ready * self._capacity.prefill_pass_takes(self._isl_now, self._kv_hit_ema),
        )

    def _plan_disagg(
        self,
        forecast_rps: list[float],
        queues: tuple[float, ...],
        n_p: int,
        n_d: int,
    ) -> list[tuple]:
        """Per-step (backlog_after, ttft_served_ms, served, itl_ms) for the pair.

        ``queues`` is the measured (prefill, decode) queue, the same for
        every pair, and third, when given, how many of the prefill queue wait
        for the pass in flight. The reported backlog is the sum of the two
        queues.
        """
        dt = self._poll_interval_s
        sched_p = self._book_p.schedule(n_p)
        sched_d = self._book_d.schedule(n_d)
        mu_p, mu_d = self._mu_prefill(), self._mu_decode()
        q_p, q_d = float(queues[0]), float(queues[1])
        waiting = float(queues[2]) if len(queues) > 2 else 0.0
        plan = []
        for k in range(self._plan_steps):
            rps = forecast_rps[min(k, len(forecast_rps) - 1)]
            first_token_ms = self._disagg_first_token_ms(rps, sched_p[k], sched_d[k], k)
            q_p, q_d, ttft, served, decode_saturated = self._stage_step(
                rps,
                q_p,
                q_d,
                sched_p[k] * mu_p,
                sched_d[k] * mu_d,
                first_token_ms,
                waiting,
            )
            itl = (
                2.0 * self._slo_itl
                if decode_saturated
                else self._decode_itl_ms(
                    served / dt / max(1, sched_d[k]), sched_d[k], k
                )
            )
            plan.append((q_p + q_d, ttft, served, itl))
        return plan

    def _cost_disagg(
        self,
        forecast_rps: list[float],
        queues: tuple[float, float],
        n_p: int,
        n_d: int,
        plan: list[tuple] | None = None,
        start: int = 0,
    ) -> float:
        """The pair's cost over the plan from step ``start`` on."""
        dt = self._poll_interval_s
        gpu = n_p * self._prefill_gpus + n_d * self._gpus_per_worker
        total = 0.0
        if plan is None:
            plan = self._plan_disagg(forecast_rps, queues, n_p, n_d)
        for _, ttft, served, itl in plan[start:]:
            total += served * self._good_fraction(ttft, itl) - self._rho * gpu * dt
        cost = -total
        prefill_second = self._rho * self._prefill_gpus
        decode_second = self._rho * self._gpus_per_worker
        cost += self._scale_up_price * (
            prefill_second * max(0, n_p - self._book_p.expected)
            + decode_second * max(0, n_d - self._book_d.expected)
        )
        cost += self._scale_down_price * (
            prefill_second * max(0, self._book_p.expected - n_p)
            + decode_second * max(0, self._book_d.expected - n_d)
        )
        return cost

    def _pair_margin(
        self,
        forecast_rps: list[float],
        queues: tuple[float, float],
        n_p: int,
        n_d: int,
        start: int = 0,
    ) -> float:
        """Largest margin of the pair from step ``start`` of the plan on."""
        plan = self._plan_disagg(forecast_rps, queues, n_p, n_d)
        return max(self._margin(ttft, itl) for _, ttft, _, itl in plan[start:])

    def _target_pair(
        self,
        forecast_rps: list[float],
        forecast_hi: list[float],
        queues: tuple[float, float],
        current: tuple[int, int],
        current_is_feasible: bool,
        can_down_p: bool,
        can_down_d: bool,
    ) -> tuple[int, int]:
        """The cheapest pair that holds the target margin.

        While the current pair holds it, only a reduction is considered, and
        it must hold the target with room to spare under the upper forecast.
        """

        def gpus(pair: tuple[int, int]) -> int:
            return pair[0] * self._prefill_gpus + pair[1] * self._gpus_per_worker

        pairs = sorted(
            self._fleet_targets, key=lambda pair: (gpus(pair), sum(pair), pair)
        )
        if current_is_feasible:
            pairs = [
                pair
                for pair in pairs
                if (self._scale_up or (pair[0] <= current[0] and pair[1] <= current[1]))
                and (
                    self._scale_down
                    or (pair[0] >= current[0] and pair[1] >= current[1])
                )
            ]
        target = self._target_margin

        def guarded(pair: tuple[int, int]) -> bool:
            """A pool is reduced only with its guard and its price, or in an exchange."""
            down_p, down_d = pair[0] < current[0], pair[1] < current[1]
            if not (down_p or down_d):
                return True
            if (
                (can_down_p or not down_p)
                and (can_down_d or not down_d)
                and self._paid(current[0] - pair[0], current[1] - pair[1])
            ):
                return True
            return self._reallocation_improves(forecast_hi, queues, pair)

        if not (
            current_is_feasible
            and self._pair_margin(forecast_rps, queues, *current) <= target
        ):
            if current_is_feasible:
                pairs = [pair for pair in pairs if guarded(pair)]
            # Workers ordered now are ready after the cold start: a pair that
            # reduces no pool is judged from then on, one that does at once.
            margins = {
                pair: self._pair_margin(
                    forecast_rps,
                    queues,
                    *pair,
                    start=(
                        self._lag_steps
                        if pair[0] >= current[0] and pair[1] >= current[1]
                        else 0
                    ),
                )
                for pair in pairs
            }
            for pair in pairs:
                if margins[pair] <= target:
                    return pair
            closest = min(margins.values()) * (1.0 + 1e-6)
            return next(pair for pair in pairs if margins[pair] <= closest)
        room = target * self._down_room
        for pair in pairs:
            if gpus(pair) >= gpus(current):
                break
            if pair[0] > current[0] or pair[1] > current[1]:
                continue
            if (
                (pair[0] < current[0] and not can_down_p)
                or (pair[1] < current[1] and not can_down_d)
                or not self._paid(current[0] - pair[0], current[1] - pair[1])
            ):
                continue
            if self._pair_margin(forecast_hi, queues, *pair) <= room:
                return pair
        return current

    def _update_rho_disagg(
        self, observed_rps: float, queues: tuple[float, float]
    ) -> None:
        dt = self._poll_interval_s
        self._load_ema = (
            observed_rps
            if self._load_ema is None
            else 0.5 * (self._load_ema + observed_rps)
        )
        first_token_ms = self._disagg_first_token_ms(
            self._load_ema, self._book_p.ready, self._book_d.ready
        )
        # A pool with no ready worker has no capacity.
        _, _, ttft, served, saturated_d = self._stage_step(
            observed_rps,
            float(queues[0]),
            float(queues[1]),
            self._book_p.ready * self._mu_prefill(),
            self._book_d.ready * self._mu_decode(),
            first_token_ms,
            self._pass_waiting(queues[0], self._load_ema),
        )
        itl = (
            2.0 * self._slo_itl
            if saturated_d
            else self._decode_itl_ms(
                served / dt / max(1, self._book_d.ready), self._book_d.ready
            )
        )
        # Labelled with the ready workers the latencies were modelled for,
        # as in aggregated mode.
        self._latency_prediction = (
            (self._book_p.ready, self._book_d.ready),
            ttft,
            itl,
            self._book_d.t_s,
        )
        if (
            self._observed_outcomes
            and self._observed_outcomes["terminal_requests"] > 0
            and self._observed_outcomes["gpu_seconds"] > 0
        ):
            self._rho = max(_RHO_FLOOR, self._observed_outcomes["goodput_per_gpu"])
            return
        good = served * self._good_fraction(ttft, itl)
        gpu = (
            max(1, self._book_p.expected) * self._prefill_gpus
            + max(1, self._book_d.expected) * self._gpus_per_worker
        ) * dt
        alpha = dt / _RHO_WINDOW_S
        if self._good_ema is None or self._gpu_ema is None:
            self._good_ema, self._gpu_ema = good, gpu
        else:
            self._good_ema = (1.0 - alpha) * self._good_ema + alpha * good
            self._gpu_ema = (1.0 - alpha) * self._gpu_ema + alpha * gpu
        self._rho = max(_RHO_FLOOR, self._good_ema / max(1e-6, self._gpu_ema))

    def _reallocation_improves(
        self,
        forecast: list[float],
        queues: tuple[float, float],
        pair: tuple[int, int],
    ) -> bool:
        """Allow a pool exchange when the coupled plan improves without a new bottleneck."""
        p, d = pair
        current = (self._book_p.expected, self._book_d.expected)
        if (p - current[0]) * (d - current[1]) >= 0:
            return False
        if self._book_p.pending or self._book_d.pending:
            return False
        before = self._plan_disagg(forecast, queues, *current)
        after = self._plan_disagg(forecast, queues, p, d)
        for old, new in zip(before, after):
            if new[0] > old[0] + 1e-6:
                return False
            if new[1] > max(self._slo_ttft, old[1]) + 1e-6:
                return False
            if new[3] > max(self._slo_itl, old[3]) + 1e-6:
                return False
        old_good = sum(s * self._good_fraction(t, i) for _, t, s, i in before)
        new_good = sum(s * self._good_fraction(t, i) for _, t, s, i in after)
        return after[-1][0] < before[-1][0] - 0.5 or new_good > old_good * 1.05 + 1e-6

    def _decide_disagg(
        self, scheduled_tick: ScheduledTick, tick_input: TickInput
    ) -> tuple[PlannerEffects, Callable[..., None]]:
        t_s = scheduled_tick.at_s
        wc = tick_input.worker_counts
        fpm = tick_input.fpm_observations
        lo = self._min_replicas

        exp_p = current_replica_target(wc, role="prefill", minimum=lo)
        exp_d = current_replica_target(wc, role="decode", minimum=lo)
        ready_p = wc.ready_num_prefill if wc is not None else None
        ready_d = wc.ready_num_decode if wc is not None else None
        ready_p = min(exp_p, ready_p) if ready_p is not None else exp_p
        ready_d = min(exp_d, ready_d) if ready_d is not None else exp_d
        late_p = self._book_p.reconcile(t_s, ready_p, exp_p)
        late_d = self._book_d.reconcile(t_s, ready_d, exp_d)
        if late_p or late_d:
            self._hold_until = max(self._hold_until, t_s + self._residence_s())
        self._observe_outcomes(t_s, (exp_p, exp_d))

        observed_rps = self._observe_traffic(tick_input.traffic)
        if not self._traffic_observed:
            return self._effects(t_s, exp_p, exp_d), self._booking(t_s, [])
        # None (no rank reported) counts as no observed backlog.
        q_p = aggregate_queue_depth(fpm, pool="prefill") or 0
        q_d = aggregate_queue_depth(fpm, pool="decode") or 0
        queues = (q_p, q_d)
        queue_depth = q_p + q_d

        self._observe_in_flight(fpm)
        self._update_pool_bias(fpm, observed_rps, queues)
        self._update_rho_disagg(observed_rps, queues)
        self._rho *= self._rho_scale
        self._forecaster.update(
            observed_rps * self._poll_interval_s, self._poll_interval_s
        )
        forecast_rps, forecast_hi = self._forecaster.forecast(
            self._plan_steps, self._poll_interval_s
        )
        # Every plan serves the measured queues; the requests that wait for
        # the pass in flight owe no queue wait.
        queues = (float(q_p), float(q_d), self._pass_waiting(q_p, self._load_ema))  # type: ignore[assignment, arg-type]

        def gpu_cost(n_p: int, n_d: int) -> int:
            return n_p * self._prefill_gpus + n_d * self._gpus_per_worker

        held_cost = self._cost_disagg(forecast_hi, queues, exp_p, exp_d)

        def smaller_is_better(a: int, b: int) -> bool:
            """A smaller pair scores better even if the upper forecast comes true."""
            return self._cost_disagg(forecast_hi, queues, a, b) < held_cost

        for book, other_n, is_p in (
            (self._book_p, exp_d, True),
            (self._book_d, exp_p, False),
        ):
            # What one worker fewer in this pool saves over the plan.
            saving = float("-inf")
            pair = (
                (book.expected - 1, other_n) if is_p else (other_n, book.expected - 1)
            )
            if (
                self._scale_down
                and book.pending == 0
                and book.expected > lo
                and self._learned_requests >= self._warm_up_requests
                and pair in self._fleet_targets
            ):
                if self._target_margin is None:
                    saving = held_cost - self._cost_disagg(forecast_hi, queues, *pair)
                elif (
                    self._pair_margin(forecast_hi, queues, *pair)
                    <= self._target_margin * self._down_room
                ):
                    saving = (
                        self._rho
                        * (self._prefill_gpus if is_p else self._gpus_per_worker)
                        * self._plan_steps
                        * self._poll_interval_s
                    )
            book.downsize_ticks = book.downsize_ticks + 1 if saving > 0 else 0
            book.down_credit = max(0.0, book.down_credit + saving / self._plan_steps)
        can_down_p = self._book_p.downsize_ticks >= max(
            1, self._lag_steps
        ) and self._paid(1, 0)
        can_down_d = self._book_d.downsize_ticks >= max(
            1, self._lag_steps
        ) and self._paid(0, 1)

        current = (exp_p, exp_d)
        current_is_feasible = current in self._fleet_targets
        costs = {}
        plans = {}
        for a, b in self._fleet_targets:
            # A direction that is switched off is not on offer, in an
            # exchange between the pools either.
            if current_is_feasible and (
                (not self._scale_up and (a > exp_p or b > exp_d))
                or (not self._scale_down and (a < exp_p or b < exp_d))
            ):
                continue
            if (a < exp_p or b < exp_d) and current_is_feasible:
                guarded_downsize = (
                    (a >= exp_p or can_down_p)
                    and (b >= exp_d or can_down_d)
                    and self._paid(exp_p - a, exp_d - b)
                    and smaller_is_better(a, b)
                )
                if not guarded_downsize and not self._reallocation_improves(
                    forecast_hi, queues, (a, b)
                ):
                    continue
            # As in aggregated mode, the pairs are compared from the step at
            # which workers ordered now are ready.
            plans[a, b] = self._plan_disagg(forecast_rps, queues, a, b)
            costs[a, b] = self._cost_disagg(
                forecast_rps, queues, a, b, plan=plans[a, b], start=self._lag_steps
            )
        best = min(costs, key=costs.__getitem__)
        best_cost = costs[best]
        current_cost = costs.get(current)
        if (
            current_cost is not None
            and best != current
            and (current_cost - best_cost) / max(1e-6, abs(current_cost))
            < self._deadband_fraction
        ):
            best = current
        if self._target_margin is not None:
            best = self._target_pair(
                forecast_rps,
                forecast_hi,
                queues,
                current,
                current_is_feasible,
                can_down_p,
                can_down_d,
            )
            if best not in plans:
                plans[best] = self._plan_disagg(forecast_rps, queues, *best)
                costs[best] = self._cost_disagg(
                    forecast_rps,
                    queues,
                    *best,
                    plan=plans[best],
                    start=self._lag_steps,
                )

        # Choose a whole feasible pair. Independent per-pool floors can create
        # an impossible allocation that the external limiter would distort.
        mu_p, mu_d = self._mu_prefill(), self._mu_decode()
        backlog_ms = 1000.0 * (
            q_p / max(1e-6, self._book_p.ready * mu_p)
            + q_d / max(1e-6, self._book_d.ready * mu_d)
        )
        if (
            self._scale_up
            and queue_depth > _BACKLOG_REQUESTS
            and backlog_ms > self._slo_ttft
        ):
            clearing = [pair for pair, plan in plans.items() if plan[-1][0] <= 0.5]
            if clearing:
                if best not in clearing:
                    best = min(clearing, key=costs.__getitem__)
            else:
                # Under sustained overload, maximize achievable queue relief;
                # spare capacity in the other pool has no benefit.
                best = min(
                    plans,
                    key=lambda pair: (
                        plans[pair][-1][0],
                        gpu_cost(*pair),
                        costs[pair],
                    ),
                )
        n_p, n_d = best
        return (
            self._effects(t_s, n_p, n_d),
            self._booking(
                t_s, [(self._book_p, exp_p, n_p), (self._book_d, exp_d, n_d)]
            ),
        )

    async def shutdown(self) -> None:
        return None
