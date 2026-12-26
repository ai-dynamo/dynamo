#  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#  SPDX-License-Identifier: Apache-2.0
"""Python garbage-collector policy of the frontend's main process (off by default).

The frontend's main process holds every in-flight request (the chat request,
its preprocess result and prompt token ids) on top of a large static heap
(imports, tokenizer, parsers). CPython's full (generation 2) collection walks
all of it while holding the GIL, so every stream stalls for the walk. Each knob
is off unless set:

- ``DYN_FRONTEND_GC_THRESHOLD=g0[,g1[,g2]]``: ``gc.set_threshold`` at start.
- ``DYN_FRONTEND_GC_FREEZE_AFTER=N``: after the N-th chat request, collect
  once and move the surviving heap to the permanent generation
  (``gc.freeze``), so later full collections walk only what was allocated
  after the warm-up. An object cycle alive at the freeze is never collected
  afterwards; the heap frozen after warm-up is the frontend's own and lives as
  long as the process. The Python chat processors built into the frontend
  count their requests; a custom chat processor counts its own by calling
  ``note_chat_request()`` at the start of each request, and the native
  ``dynamo`` processor has no Python request path to count.
- ``DYN_FRONTEND_GC_LOG_MS=X``: log every collection of X ms or more, and once
  a minute the collections per generation with their total and longest time.

Preprocess workers do not use the policy: a forked worker restores the
thresholds the process had before the policy, drops the pause log and counts
no requests (a heap frozen before the fork stays frozen there), and a spawned
one never had it.
"""

import gc
import logging
import math
import multiprocessing
import os
import time
from collections.abc import Mapping
from typing import Any

logger = logging.getLogger(__name__)

GC_THRESHOLD_ENV = "DYN_FRONTEND_GC_THRESHOLD"
GC_FREEZE_AFTER_ENV = "DYN_FRONTEND_GC_FREEZE_AFTER"
GC_LOG_MS_ENV = "DYN_FRONTEND_GC_LOG_MS"


def gc_settings(
    environ: Mapping[str, str] | None = None,
) -> tuple[tuple[int, ...] | None, int, float]:
    """(threshold or None, freeze_after, log_ms); a bad value raises at start."""
    env = os.environ if environ is None else environ
    raw = env.get(GC_THRESHOLD_ENV, "").strip()
    threshold: tuple[int, ...] | None = None
    if raw:
        try:
            threshold = tuple(int(v) for v in raw.split(","))
        except ValueError:
            threshold = ()
        if not 1 <= len(threshold) <= 3 or any(v < 0 for v in threshold):
            raise ValueError(
                f"{GC_THRESHOLD_ENV}={raw!r}: one to three non-negative integers, "
                "g0[,g1[,g2]]"
            )
    raw = env.get(GC_FREEZE_AFTER_ENV, "").strip()
    try:
        freeze_after = int(raw) if raw else 0
    except ValueError:
        freeze_after = -1
    if freeze_after < 0:
        raise ValueError(f"{GC_FREEZE_AFTER_ENV}={raw!r}: a non-negative integer")
    raw = env.get(GC_LOG_MS_ENV, "").strip()
    try:
        log_ms = float(raw) if raw else 0.0
    except ValueError:
        log_ms = -1.0
    if not math.isfinite(log_ms) or log_ms < 0:
        raise ValueError(f"{GC_LOG_MS_ENV}={raw!r}: a finite non-negative number of ms")
    return threshold, freeze_after, log_ms


class FrontendGcPolicy:
    """The main process's collector: thresholds, one freeze, a pause log."""

    SUMMARY_S = 60.0

    def __init__(
        self,
        threshold: tuple[int, ...] | None = None,
        freeze_after: int = 0,
        log_ms: float = 0.0,
        gc_module: Any = gc,
        clock: Any = time.perf_counter,
    ):
        self.threshold = threshold
        self.freeze_after = int(freeze_after)
        self.log_ms = float(log_ms)
        self._gc, self._clock = gc_module, clock
        self.requests = 0
        self.frozen: int | None = None
        self._freezing = False
        self._start: float | None = None
        self._previous_threshold: tuple[int, ...] | None = None
        # generation -> [collections, total ms, longest ms]
        self.stats: dict[int, list[float]] = {g: [0, 0.0, 0.0] for g in range(3)}
        self._summary_at = clock()
        self.pid = os.getpid()

    def install(self) -> "FrontendGcPolicy":
        if self.threshold:
            self._previous_threshold = self._gc.get_threshold()
            self._gc.set_threshold(*self.threshold)
        if self.log_ms:
            self._gc.callbacks.append(self._callback)
        if self not in _installed:
            _installed.append(self)
        _register_fork_hook()
        logger.info(
            "Frontend GC policy: threshold=%s freeze_after=%d log_ms=%g",
            ",".join(map(str, self._gc.get_threshold())),
            self.freeze_after,
            self.log_ms,
        )
        return self

    def uninstall(self) -> None:
        """Undo ``install`` (the threshold and the callback); a freeze stays."""
        if self in _installed:
            _installed.remove(self)
        if self._callback in self._gc.callbacks:
            self._gc.callbacks.remove(self._callback)
        if self._previous_threshold is not None:
            self._gc.set_threshold(*self._previous_threshold)
            self._previous_threshold = None

    def _callback(self, phase: str, info: dict[str, Any]) -> None:
        if os.getpid() != self.pid:  # a forked child's collections are its own
            return
        if phase == "start":
            self._start = self._clock()
            return
        if self._start is None:
            return
        ms, self._start = (self._clock() - self._start) * 1000.0, None
        generation = info.get("generation", 2)
        s = self.stats.setdefault(generation, [0, 0.0, 0.0])
        s[0] += 1
        s[1] += ms
        s[2] = max(s[2], ms)
        if ms >= self.log_ms and not self._freezing:
            logger.warning(
                "Frontend GC pause: gen=%d ms=%.1f collected=%d uncollectable=%d "
                "frozen=%d",
                generation,
                ms,
                info.get("collected", 0),
                info.get("uncollectable", 0),
                self.frozen or 0,
            )
        if self._clock() - self._summary_at >= self.SUMMARY_S:
            self._summary_at = self._clock()
            logger.info("%s", self.summary())

    def summary(self) -> str:
        # The frozen count is the one taken at the freeze: gc.get_freeze_count()
        # walks the whole permanent generation while holding the GIL.
        per_gen = " ".join(
            f"gen{g}={int(s[0])}/{s[1]:.0f}ms/max{s[2]:.1f}ms"
            for g, s in sorted(self.stats.items())
        )
        return (
            f"Frontend GC: {per_gen} requests={self.requests} "
            f"frozen={self.frozen or 0} count={self._gc.get_count()}"
        )

    def note_request(self) -> None:
        self.requests += 1
        if (
            self.freeze_after
            and self.frozen is None
            and self.requests >= self.freeze_after
        ):
            self.freeze()

    def freeze(self) -> None:
        start = self._clock()
        self._freezing = True
        try:
            collected = self._gc.collect()
            self._gc.freeze()
        finally:
            self._freezing = False
        self.frozen = self._gc.get_freeze_count()
        logger.info(
            "Frontend GC froze %d objects after %d requests (collect %.1f ms, "
            "%d collected)",
            self.frozen,
            self.requests,
            (self._clock() - start) * 1000.0,
            collected,
        )


_policy: FrontendGcPolicy | None = None
# The policies installed in this process, and whether the fork hook is in place.
_installed: list[FrontendGcPolicy] = []
_fork_hook_registered = False


def _drop_policies_in_fork_child() -> None:
    """In a forked child (a preprocess worker), which runs its own collector:
    undo every installed policy and stop counting requests toward a freeze."""
    global _policy
    for policy in list(_installed):
        policy.uninstall()
        policy.freeze_after = 0
    _policy = None


def _register_fork_hook() -> None:
    """Register ``_drop_policies_in_fork_child`` once per process: a fork hook
    cannot be removed, so one per install would pile up."""
    global _fork_hook_registered
    if not _fork_hook_registered and hasattr(os, "register_at_fork"):
        os.register_at_fork(after_in_child=_drop_policies_in_fork_child)
        _fork_hook_registered = True


def install_frontend_gc_policy(
    environ: Mapping[str, str] | None = None,
) -> FrontendGcPolicy | None:
    """Apply the DYN_FRONTEND_GC_* knobs in the frontend's main process; None
    when no knob is set or in a child process."""
    global _policy
    threshold, freeze_after, log_ms = gc_settings(environ)
    if threshold is None and not freeze_after and not log_ms:
        return None
    if multiprocessing.parent_process() is not None:
        return None
    if _policy is None:
        _policy = FrontendGcPolicy(threshold, freeze_after, log_ms).install()
    return _policy


def uninstall_frontend_gc_policy() -> None:
    global _policy
    if _policy is not None:
        _policy.uninstall()
        _policy = None


def warn_if_chat_requests_uncounted(chat_processor: str, *, native: bool) -> None:
    """Warn that DYN_FRONTEND_GC_FREEZE_AFTER may never take effect: the native
    chat processor has no Python request path to count, and a custom one is
    counted only if it calls ``note_chat_request``."""
    if _policy is None or not _policy.freeze_after:
        return
    if native:
        logger.warning(
            "%s=%d: chat processor %r handles requests without Python, so "
            "nothing counts them and the heap is never frozen",
            GC_FREEZE_AFTER_ENV,
            _policy.freeze_after,
            chat_processor,
        )
    else:
        logger.warning(
            "%s=%d: chat processor %r freezes the heap only if it calls "
            "%s.note_chat_request() at the start of each request",
            GC_FREEZE_AFTER_ENV,
            _policy.freeze_after,
            chat_processor,
            __name__,
        )


def note_chat_request() -> None:
    """Count a chat request toward DYN_FRONTEND_GC_FREEZE_AFTER; a chat
    processor calls it at the start of each request."""
    if _policy is not None and _policy.freeze_after:
        _policy.note_request()
