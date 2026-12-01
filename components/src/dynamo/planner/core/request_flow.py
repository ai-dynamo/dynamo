# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Requests entering and leaving the deployment, as the load loop sees them.

Pure bookkeeping with explicit timestamps: the caller supplies the planner
clock, so replay stays deterministic in simulated time.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Optional

# Shortest window the flow is summed over. A host that reports longer
# intervals gets a window of one interval.
_REQUEST_FLOW_WINDOW_S = 60.0
# Completed requests the mean request duration looks back over, roughly.
_REQUEST_DURATION_MEMORY = 200.0


class RequestFlowTracker:
    """Arrivals and completions over a sliding window, and the mean duration
    of recently completed requests."""

    def __init__(self) -> None:
        # (interval end, interval length, arrivals, completions).
        self._samples: deque[tuple[float, float, float, float]] = deque()
        self._mean_duration_s: Optional[float] = None

    @property
    def fed(self) -> bool:
        """An interval was reported at some point."""
        return bool(self._samples)

    @property
    def mean_duration_s(self) -> Optional[float]:
        """Moving mean of the request duration; None until one completed."""
        return self._mean_duration_s

    def observe(
        self, now_s: float, duration_s: float, arrivals: float, completions: float
    ) -> None:
        """Record the requests that arrived and completed in the interval of
        ``duration_s`` ending at ``now_s``."""
        values = (now_s, duration_s, arrivals, completions)
        if not all(math.isfinite(v) for v in values):
            return
        if duration_s < 0 or arrivals < 0 or completions < 0:
            return
        if self._samples and now_s <= self._samples[-1][0]:
            return
        self._samples.append(
            (now_s, float(duration_s), float(arrivals), float(completions))
        )
        horizon = now_s - max(_REQUEST_FLOW_WINDOW_S, duration_s)
        while self._samples[0][0] <= horizon:
            self._samples.popleft()

    def observe_duration(self, duration_s: float, count: float) -> None:
        """Record the mean duration of ``count`` requests that just completed."""
        if not (math.isfinite(duration_s) and math.isfinite(count)):
            return
        if duration_s <= 0 or count <= 0:
            return
        if self._mean_duration_s is None:
            self._mean_duration_s = duration_s
            return
        alpha = 1.0 - math.exp(-count / _REQUEST_DURATION_MEMORY)
        self._mean_duration_s += alpha * (duration_s - self._mean_duration_s)

    def flow(self, now_s: float) -> Optional[tuple[float, float]]:
        """``(arrivals, completions)`` over the window ending at ``now_s``.

        When no report lies inside the window, the latest one alone is the
        flow while it is younger than twice its own interval: one late report
        does not make the flow unknown. None when the flow is unknown:
        nothing was reported, the host stopped reporting, or the latest
        report ends after ``now_s``.
        """
        if not self._samples:
            return None
        latest_s, interval_s, latest_arrivals, latest_completions = self._samples[-1]
        if latest_s > now_s + 1e-9:
            return None
        start_s = now_s - max(_REQUEST_FLOW_WINDOW_S, interval_s)
        arrivals = completions = 0.0
        inside = False
        for end_s, _, sample_arrivals, sample_completions in self._samples:
            if start_s < end_s <= now_s + 1e-9:
                inside = True
                arrivals += sample_arrivals
                completions += sample_completions
        if inside:
            return arrivals, completions
        if now_s - latest_s < 2 * interval_s:
            return latest_arrivals, latest_completions
        return None
