# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dynamo-RL: one scaling policy, learned offline, for every case.

Every five seconds a small network scores the changes the fleet could make, and
the policy takes the best-scored change that the case's limits allow. It reads
replay telemetry and the case: load and request shape, queues, latency against
the SLO, the fleet, and the limits. The weights are the same for every case and
the planner has no settings. ``docs/rl.md`` describes the inputs and the
training.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from autoscaling_arena.adapters._regression_bootstrap import _NoopRegressionBootstrap
from autoscaling_arena.policy_contracts import FEEDBACK_TELEMETRY_INTERVAL_S

from dynamo.planner.core.types import (
    PlannerEffects,
    ScalingDecision,
    ScheduledTick,
    TickInput,
)

POLICY = Path(__file__).with_name("rl_policy.npz")
INTERVAL_S = FEEDBACK_TELEMETRY_INTERVAL_S
# Worker changes one decision can make to a pool. The network scores each change
# of each pool; a disaggregated pool uses the inner seven.
CHANGES = (-8, -4, -2, -1, 0, 1, 2, 4, 8)
POOLS = ("prefill", "decode")
# A worker's states in telemetry; the requested workers are the first two.
STATES = ("active", "starting", "draining")
# Share of a smoothed value that its previous value keeps over one interval.
KEEP = 0.6
GOOD_RATE_S, SLOW_RATE_S = 60.0, 300.0
SINCE_CHANGE_S, ELAPSED_S = 600.0, 900.0
WORKER_SCALE = np.float32(math.log1p(32))
BUDGET_SCALE = np.float32(math.log1p(256))
GPU_SCALE = np.float32(8)


def _log(value: float, scale: float) -> float:
    return math.log1p(value) / math.log1p(scale)


def _trend(value: float, previous: float, elapsed_s: float) -> float:
    """Relative change per interval, within -2 to 2."""
    if not elapsed_s:
        return 0.0
    change = (value - previous) / max(1.0, previous) * INTERVAL_S / elapsed_s
    return max(-2.0, min(2.0, change))


def _gelu(values: np.ndarray) -> np.ndarray:
    erf = np.asarray([math.erf(v) for v in (values / math.sqrt(2.0)).tolist()])
    return (values * 0.5 * (1.0 + erf)).astype(np.float32)


class _Network:
    """Residual network with two heads: a score for each change of each pool."""

    def __init__(self, path: Path) -> None:
        with np.load(path) as saved:
            self._weights = {name: saved[name] for name in saved.files}
        # The cases it was trained for, one row each.
        self.settings = self._weights.pop("settings")
        self._blocks = sum(name.endswith(".expand_weight") for name in self._weights)

    def _norm(self, values: np.ndarray, layer: str) -> np.ndarray:
        centred = values - values.mean()
        scale = np.sqrt((centred * centred).mean() + np.float32(1e-5))
        return (
            centred / scale * self._weights[f"{layer}.norm_weight"]
            + self._weights[f"{layer}.norm_bias"]
        )

    def _linear(self, values: np.ndarray, layer: str) -> np.ndarray:
        return (
            self._weights[f"{layer}_weight"] @ values + self._weights[f"{layer}_bias"]
        )

    def __call__(self, inputs: np.ndarray) -> np.ndarray:
        """Scores of the prefill changes (row 0) and of the decode changes (row 1)."""
        hidden = _gelu(self._norm(self._linear(inputs, "input.linear"), "input"))
        for index in range(self._blocks):
            block = f"block{index}"
            wide = _gelu(self._linear(self._norm(hidden, block), f"{block}.expand"))
            hidden = hidden + self._linear(wide, f"{block}.project")
        head = _gelu(self._linear(self._norm(hidden, "head"), "head.hidden"))
        return self._linear(head, "head.output").reshape(2, len(CHANGES))


class RLAutoscaler(_NoopRegressionBootstrap):
    """The learned policy as a replay engine.

    ``feasible_targets`` are the (prefill, decode) fleets that the run's worker
    and GPU limits allow. An aggregated worker is a decode worker, and
    ``prefill_gpus`` is 0.
    """

    consumes_replay_telemetry = True
    telemetry_interval_s = INTERVAL_S

    def __init__(
        self,
        *,
        mode: str,
        feasible_targets: tuple[tuple[int, int], ...],
        gpu_budget: int,
        prefill_gpus: int,
        decode_gpus: int,
        slo_ttft_ms: float,
        slo_itl_ms: float,
        policy: Path = POLICY,
    ) -> None:
        self._disagg = mode == "disagg"
        prefill, decode = zip(*feasible_targets)
        self._minimum = (min(prefill), min(decode))
        self._maximum = (max(prefill), max(decode))
        self._gpus = (prefill_gpus, decode_gpus)
        self._budget = gpu_budget
        self._slo = (slo_ttft_ms, slo_itl_ms)
        self._network = _Network(policy)
        case = np.asarray(
            [self._disagg, *self._slo, *self._maximum, *self._gpus, gpu_budget],
            dtype=np.float32,
        )
        if not np.isclose(self._network.settings, case).all(axis=1).any():
            raise ValueError(
                "Dynamo-RL was not trained for this case's SLO, pool sizes, GPUs "
                f"per worker and GPU budget: {case.tolist()}"
            )
        self._case_inputs = np.concatenate(
            [
                case[:1],
                np.log(case[1:2] / 1000),
                np.log(case[2:3] / 25),
                np.log1p(case[3:5]) / WORKER_SCALE,
                case[5:7] / GPU_SCALE,
                np.log1p(case[7:]) / BUDGET_SCALE,
            ]
        )
        # The telemetry sample a decision is made on.
        self._at_s: float | None = None
        self._final = False
        # Per pool: requested, ready, starting and draining workers.
        self._workers = ((0, 0, 0, 0), (0, 0, 0, 0))
        self._requested = (0, 0)
        self._inputs: np.ndarray | None = None
        # Running values behind the smoothed and remembered inputs.
        self._rps = self._isl = self._osl = self._slow_rps = 0.0
        self._shape_at_s: float | None = None
        self._had_shape = False
        self._start_s: float | None = None
        self._good = self._done = 0.0
        self._counted: tuple[int, int] | None = None
        self._fleet: tuple[int, int] | None = None
        self._changed_s: float | None = None
        self._direction = 0.0

    def _cost(self, workers: tuple[int, int]) -> int:
        return workers[0] * self._gpus[0] + workers[1] * self._gpus[1]

    def _pool(
        self, sample: dict[str, Any], pool: str
    ) -> tuple[float, float, float, bool]:
        """Queued requests, running requests, cache use, and whether they are known."""
        active = set(sample[f"active_{pool}_ids"])
        serving = active | set(sample[f"draining_{pool}_ids"])
        rows = [
            row
            for row in sample[f"{pool}_scheduler_metrics"]
            if row["worker_id"] in serving
        ]
        pending = sample.get(f"router_pending_{pool}_requests")
        known, cache = bool(rows), rows
        if self._disagg:
            known = {
                row["worker_id"] for row in rows
            } == serving and pending is not None
            if pool == "decode":
                known = known and bool(active)
            if not known:
                return 0.0, 0.0, 0.0, False
            # Only ready workers enter a disaggregated pool's cache use.
            cache = [row for row in rows if row["worker_id"] in active]
        return (
            sum(row["waiting_requests"] for row in rows) + pending,
            sum(row["running_requests"] for row in rows),
            sum(row["active_cache_usage"] for row in cache) / len(cache)
            if cache
            else 0.0,
            known,
        )

    def _observe(self, sample: dict[str, Any], now: float) -> np.ndarray:
        traffic = sample["traffic"]
        duration = traffic["duration_s"]
        elapsed = now - self._at_s if self._at_s is not None else 0.0
        if self._start_s is None:
            self._start_s = now

        # Arrival rate and request shape, smoothed over a few intervals.
        previous_rps, previous_isl = self._rps, self._isl
        if duration > 0:
            rate = traffic["arriving_requests"] / duration
            self._rps += (1 - KEEP ** (duration / INTERVAL_S)) * (rate - self._rps)
            self._slow_rps += (1 - math.exp(-duration / SLOW_RATE_S)) * (
                rate - self._slow_rps
            )
        shape = traffic["completed_requests"] > 0
        if shape:
            if self._shape_at_s is None:
                self._isl, self._osl = traffic["avg_isl"], traffic["avg_osl"]
            else:
                weight = 1 - KEEP ** ((now - self._shape_at_s) / INTERVAL_S)
                self._isl += weight * (traffic["avg_isl"] - self._isl)
                self._osl += weight * (traffic["avg_osl"] - self._osl)
            self._shape_at_s = now
        # A disaggregated case compares two measured shapes; an aggregated one
        # also the first with none.
        shape_trend = shape and (self._had_shape or not self._disagg)
        self._had_shape = shape
        shape_age = now - self._shape_at_s if self._shape_at_s is not None else now

        # Completions of about the last minute that met the SLO.
        feedback = sample["completion_feedback"]
        counted = (feedback["good_requests"], feedback["completed_requests"])
        if self._counted is not None:
            fade = math.exp(-elapsed / GOOD_RATE_S)
            self._good = self._good * fade + counted[0] - self._counted[0]
            self._done = self._done * fade + counted[1] - self._counted[1]
        self._counted = counted

        # When the requested fleet last changed, and in which direction.
        if self._fleet is not None and self._requested != self._fleet:
            self._changed_s = now
            self._direction = 1.0 if sum(self._requested) > sum(self._fleet) else -1.0
        self._fleet = self._requested
        since = now - (
            self._changed_s if self._changed_s is not None else self._start_s
        )

        prefill_waiting, prefill_running, prefill_known = 0.0, 0.0, False
        if self._disagg:
            prefill_waiting, prefill_running, _, prefill_known = self._pool(
                sample, "prefill"
            )
        decode_waiting, decode_running, cache_use, decode_known = self._pool(
            sample, "decode"
        )
        ttft_count, itl_count = traffic["ttft_count"], traffic["itl_count"]
        # The 58 inputs, in the order of the training (docs/rl.md lists them).
        measured = [
            # Load, queues and cache use.
            _log(self._rps, 20),
            _log(self._isl, 4096),
            _log(self._osl, 1024),
            _log(prefill_waiting, 50),
            _log(decode_waiting, 50),
            cache_use,
            # Requested, ready, starting and draining workers of each pool, as a
            # share of the pool's maximum.
            *(
                count / maximum if maximum else 0.0
                for pool, maximum in zip(self._workers, self._maximum)
                for count in pool
            ),
            # Whether the arrival rate, the request shape and each pool's
            # scheduler were measured.
            float(duration > 0 or not self._disagg),
            float(shape),
            float(prefill_known),
            float(decode_known),
            _log(prefill_running, 50),
            _log(decode_running, 50),
            # Start-up time left: zero, as the training cases start a worker at once.
            *(0.0, 0.0, 0.0, 0.0),
            _trend(self._rps, previous_rps, elapsed),
            _trend(self._isl, previous_isl, elapsed) if shape_trend else 0.0,
            float(shape_trend),
            # Latency of the last interval against the SLO.
            math.log1p(traffic["avg_ttft_ms"] / self._slo[0]) if ttft_count else 0.0,
            math.log1p(traffic["avg_itl_ms"] / self._slo[1]) if itl_count else 0.0,
            float(ttft_count > 0),
            float(itl_count > 0),
            _log(traffic["completed_requests"] / duration if duration else 0.0, 20),
            _log(ttft_count, 50),
            _log(itl_count, 50),
            _log(shape_age, 60),
            # The last minute, the last fleet change and the last five minutes.
            self._good / self._done if self._done > 0.5 else 1.0,
            float(self._done > 0.5),
            min(1.0, _log(since, SINCE_CHANGE_S)),
            self._direction,
            min(1.0, _log(now - self._start_s, ELAPSED_S)),
            _log(self._slow_rps, 20),
        ]
        prefill, decode = np.asarray(self._workers, dtype=np.float32)
        held = (
            prefill[1:].sum() * np.float32(self._gpus[0])
            + decode[1:].sum() * np.float32(self._gpus[1])
        ) / np.float32(self._budget)
        # Then the case, the GPUs held, and each pool's four worker counts.
        return np.concatenate(
            [
                np.asarray(measured, dtype=np.float32),
                self._case_inputs,
                [held],
                np.log1p(prefill) / WORKER_SCALE,
                np.log1p(decode) / WORKER_SCALE,
            ],
            dtype=np.float32,
        )

    def on_telemetry(self, sample: dict[str, Any]) -> None:
        now = sample["sampled_at_ms"] / 1000.0
        final = sample.get("kind") == "final"
        if self._at_s is not None:
            if final and now == self._at_s:
                return
            if now <= self._at_s or not (
                final or math.isclose(now - self._at_s, INTERVAL_S, abs_tol=1e-7)
            ):
                raise ValueError(
                    "Dynamo-RL reads every five-second telemetry sample, in order"
                )
        workers = []
        for pool, maximum in zip(POOLS, self._maximum):
            # An aggregated case has no prefill pool.
            counts = [
                len(sample[f"{state}_{pool}_ids"]) if maximum else 0 for state in STATES
            ]
            workers.append((counts[0] + counts[1], *counts))
        self._workers = (workers[0], workers[1])
        self._requested = (workers[0][0], workers[1][0])
        self._inputs = self._observe(sample, now)
        self._at_s, self._final = now, final

    def _choices(self) -> dict[int, tuple[int, int]]:
        """Fleets the limits allow, by their place among the scored pairs of changes.

        Removing workers does not pay for adding others in the same decision: a
        draining worker holds its GPUs until telemetry shows it gone.
        """
        requested = self._requested
        resident = (
            requested[0] + self._workers[0][3],
            requested[1] + self._workers[1][3],
        )
        headroom = self._budget - self._cost(resident)
        width = len(CHANGES)
        if self._disagg:
            candidates = {
                p * width + d: (requested[0] + CHANGES[p], requested[1] + CHANGES[d])
                for p in range(1, width - 1)
                for d in range(1, width - 1)
            }
        else:
            # A change past a bound stops at the bound, and of the changes that
            # reach the same fleet only the smallest counts.
            candidates, reached = {}, set()
            for d in sorted(range(width), key=lambda d: abs(CHANGES[d])):
                size = min(
                    max(requested[1] + CHANGES[d], self._minimum[1]), self._maximum[1]
                )
                if size not in reached:
                    reached.add(size)
                    candidates[CHANGES.index(0) * width + d] = (0, size)
        return {
            place: fleet
            for place, fleet in candidates.items()
            if all(
                low <= size <= high
                for low, size, high in zip(self._minimum, fleet, self._maximum)
            )
            and self._cost(fleet) <= self._budget
            and self._cost(
                (max(0, fleet[0] - requested[0]), max(0, fleet[1] - requested[1]))
            )
            <= headroom
        }

    def initial_tick(self, start_s: float) -> ScheduledTick:
        return ScheduledTick(at_s=start_s, need_worker_states=True)

    async def tick(
        self, scheduled_tick: ScheduledTick, tick_input: TickInput
    ) -> PlannerEffects:
        del scheduled_tick
        now = tick_input.now_s
        if (
            self._inputs is None
            or self._final
            or not math.isclose(self._at_s, now, abs_tol=1e-7)
        ):
            raise ValueError(
                "Dynamo-RL decides on the telemetry sample of the same instant"
            )
        counts = tick_input.worker_counts
        for pool, maximum, (requested, ready, _, _) in zip(
            POOLS, self._maximum, self._workers
        ):
            if maximum and (
                getattr(counts, f"expected_num_{pool}") != requested
                or getattr(counts, f"ready_num_{pool}") != ready
            ):
                raise ValueError("Dynamo-RL: worker counts and telemetry differ")
        choices = self._choices()
        if not choices:
            raise ValueError("Dynamo-RL: the fleet is outside the case's limits")
        scores = self._network(self._inputs)
        if not np.isfinite(scores).all():
            raise ValueError("Dynamo-RL: the policy gave an invalid score")
        # A pair's score is the sum of its two changes' scores.
        pairs = (scores[0][:, None] + scores[1][None, :]).ravel()
        allowed = np.full(pairs.shape, -np.inf, dtype=np.float32)
        places = sorted(choices)
        allowed[places] = pairs[places]
        prefill, decode = choices[int(allowed.argmax())]
        return PlannerEffects(
            scale_to=ScalingDecision(
                num_prefill=prefill if self._disagg else None, num_decode=decode
            ),
            next_tick=ScheduledTick(at_s=now + INTERVAL_S, need_worker_states=True),
        )

    async def shutdown(self) -> None:
        return None


__all__ = ["RLAutoscaler"]
