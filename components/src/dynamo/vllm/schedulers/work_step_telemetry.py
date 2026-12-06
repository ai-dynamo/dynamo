# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in per-request work-step telemetry for vLLM's InstrumentedScheduler.

Emits generic ``WorkStepBatch`` records (defined in
``dynamo.common.work_step_metrics``) over a local ZMQ PUB socket on a sibling
port so ``forward-pass-metrics`` remains untouched and default scheduling
incurs zero overhead when disabled.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from dynamo.common.work_step_metrics import (
    WORK_STEPS_VERSION,
    RequestWorkStep,
    WorkStepBatch,
    encode_work_step_batch,
)

logger = logging.getLogger(__name__)

ENV_ENABLE_WORK_STEPS = "DYN_ENABLE_REQUEST_WORK_STEPS"
ENV_WORK_STEPS_PORT = "DYN_WORK_STEPS_PORT"
DEFAULT_WORK_STEPS_PORT = 20480


def work_steps_enabled() -> bool:
    """Return True when per-request work-step telemetry is explicitly enabled."""
    return os.environ.get(ENV_ENABLE_WORK_STEPS, "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _work_steps_explicitly_disabled() -> bool:
    return os.environ.get(ENV_ENABLE_WORK_STEPS, "").strip().lower() in {
        "0",
        "false",
        "no",
        "off",
    }


@dataclass(frozen=True)
class _PendingStep:
    request_id: str
    phase: str
    scheduled_tokens: int
    computed_tokens: int


class _WorkStepsPublisherThread:
    """Non-blocking background ZMQ PUB publisher for WorkStepBatch frames."""

    MAX_QUEUE = 1024

    def __init__(self, endpoint: str) -> None:
        import zmq

        self._endpoint = endpoint
        self._ctx = zmq.Context.instance()
        self._socket = self._ctx.socket(zmq.PUB)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.bind(endpoint)
        self._queue: queue.Queue[bytes | None] = queue.Queue(maxsize=self.MAX_QUEUE)
        self._stopped = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name="dynamo-work-steps-pub",
            daemon=True,
        )
        self._thread.start()

    def publish(self, batch: WorkStepBatch) -> None:
        if self._stopped.is_set():
            return
        payload = encode_work_step_batch(batch)
        try:
            self._queue.put_nowait(payload)
        except queue.Full:
            # Drop oldest to stay non-blocking on the scheduler hot path;
            # consumers detect gaps via counter_id.
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(payload)
            except queue.Full:
                pass

    def _run(self) -> None:
        while not self._stopped.is_set():
            try:
                payload = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if payload is None:
                break
            try:
                self._socket.send(payload)
            except Exception:
                logger.debug("Failed to publish work-step batch", exc_info=True)
        try:
            self._socket.close(linger=0)
        except Exception:
            pass

    def shutdown(self) -> None:
        if self._stopped.is_set():
            return
        self._stopped.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=1.0)


class WorkStepTelemetryCollector:
    """Captures per-request scheduled/accepted work steps on InstrumentedScheduler."""

    def __init__(
        self,
        *,
        worker_id: str,
        dp_rank: int,
        endpoint: str | None = None,
        sink: Callable[[WorkStepBatch], None] | None = None,
    ) -> None:
        self._worker_id = worker_id
        self._dp_rank = dp_rank
        self._counter_id = 0
        self._iteration_id = 0
        self._pending: dict[int, tuple[_PendingStep, ...]] = {}
        self._publisher: _WorkStepsPublisherThread | None = None
        if sink is not None:
            self._sink = sink
        else:
            if endpoint is None:
                base_port = int(
                    os.environ.get(ENV_WORK_STEPS_PORT, str(DEFAULT_WORK_STEPS_PORT))
                )
                endpoint = f"tcp://*:{base_port + dp_rank}"
            self._publisher = _WorkStepsPublisherThread(endpoint)
            self._sink = self._publisher.publish
            logger.info(
                "WorkStepTelemetryCollector: ZMQ PUB bound on %s (worker_id=%s, dp_rank=%d)",
                endpoint,
                worker_id,
                dp_rank,
            )

    def capture_scheduled(self, scheduler: Any, scheduler_output: Any) -> None:
        """Record per-request phase and token counts at the end of schedule()."""
        num_scheduled = getattr(scheduler_output, "num_scheduled_tokens", None)
        if not num_scheduled:
            return
        requests_map = getattr(scheduler, "requests", {}) or {}
        entries: list[_PendingStep] = []
        for req_id, scheduled_tokens in num_scheduled.items():
            if scheduled_tokens <= 0:
                continue
            req = requests_map.get(req_id)
            if req is None:
                continue
            num_prompt = int(getattr(req, "num_prompt_tokens", 0) or 0)
            num_computed = int(getattr(req, "num_computed_tokens", 0) or 0)
            # ``schedule()`` advances ``num_computed_tokens`` by ``scheduled_tokens``
            # in vLLM's scheduler; recover pre-step computed prefix tokens ``d``.
            pre_computed = max(0, num_computed - int(scheduled_tokens))
            phase = "prefill" if pre_computed < num_prompt else "decode"
            entries.append(
                _PendingStep(
                    request_id=str(req_id),
                    phase=phase,
                    scheduled_tokens=int(scheduled_tokens),
                    computed_tokens=pre_computed,
                )
            )
        if entries:
            self._pending[id(scheduler_output)] = tuple(entries)

    def emit_completed(
        self,
        scheduler: Any,
        scheduler_output: Any,
        model_runner_output: Any,
        wall_time_s: float,
    ) -> WorkStepBatch | None:
        """Emit a WorkStepBatch after update_from_output() completes."""
        pending = self._pending.pop(id(scheduler_output), None)
        if not pending:
            return None

        preempted_ids: set[str] = set()
        cached_reqs = getattr(scheduler_output, "scheduled_cached_reqs", None)
        if cached_reqs is not None:
            for req_id in getattr(cached_reqs, "resumed_req_ids", ()) or ():
                preempted_ids.add(str(req_id))
        # Also mark requests that were rolled back to the waiting queue during update_from_output.
        waiting_ids = {
            str(getattr(req, "request_id", ""))
            for req in (getattr(scheduler, "waiting", None) or ())
        }
        rejected_ids = set(
            str(r)
            for r in (getattr(model_runner_output, "rejected_req_ids", None) or ())
        )

        steps: list[RequestWorkStep] = []
        for entry in pending:
            accepted = (
                entry.request_id not in waiting_ids
                and entry.request_id not in rejected_ids
                and entry.request_id not in preempted_ids
            )
            steps.append(
                RequestWorkStep(
                    request_id=entry.request_id,
                    phase=entry.phase,
                    scheduled_tokens=entry.scheduled_tokens,
                    computed_tokens=entry.computed_tokens,
                    accepted=accepted,
                )
            )

        self._counter_id += 1
        self._iteration_id += 1
        batch = WorkStepBatch(
            version=WORK_STEPS_VERSION,
            worker_id=self._worker_id,
            dp_rank=self._dp_rank,
            counter_id=self._counter_id,
            iteration_id=self._iteration_id,
            wall_time_ns=max(0, int(wall_time_s * 1_000_000_000)),
            steps=tuple(steps),
        )
        self._sink(batch)
        return batch

    def shutdown(self) -> None:
        self._pending.clear()
        if self._publisher is not None:
            self._publisher.shutdown()


class WorkStepTelemetryMixin:
    """Cooperative mixin adding per-request work-step telemetry to InstrumentedScheduler."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        work_step_sink = kwargs.pop("work_step_sink", None)
        super().__init__(*args, **kwargs)
        self._work_step_sched_times: dict[int, float] = {}
        worker_id = str(getattr(self, "_fpm_worker_id", "") or "")
        dp_rank = int(getattr(getattr(self, "_publisher", None), "_dp_rank", 0) or 0)
        if _work_steps_explicitly_disabled():
            self._work_step_telemetry: WorkStepTelemetryCollector | None = None
        else:
            self._work_step_telemetry = WorkStepTelemetryCollector(
                worker_id=worker_id,
                dp_rank=dp_rank,
                sink=work_step_sink,
            )

    def schedule(self, *args: Any, **kwargs: Any) -> Any:
        output = super().schedule(*args, **kwargs)
        if (
            self._work_step_telemetry is not None
            and not getattr(self, "_bench_active", False)
            and getattr(output, "total_num_scheduled_tokens", 0) > 0
        ):
            self._work_step_telemetry.capture_scheduled(self, output)
            self._work_step_sched_times[id(output)] = time.monotonic()
        return output

    def update_from_output(
        self,
        scheduler_output: Any,
        model_runner_output: Any,
    ) -> Any:
        result = super().update_from_output(scheduler_output, model_runner_output)
        if (
            self._work_step_telemetry is not None
            and not getattr(self, "_bench_active", False)
            and getattr(scheduler_output, "total_num_scheduled_tokens", 0) > 0
        ):
            started = self._work_step_sched_times.pop(id(scheduler_output), None)
            wall_time_s = (
                max(0.0, time.monotonic() - started) if started is not None else 0.0
            )
            self._work_step_telemetry.emit_completed(
                self,
                scheduler_output,
                model_runner_output,
                wall_time_s,
            )
        return result

    def shutdown(self) -> None:
        self._work_step_sched_times.clear()
        if self._work_step_telemetry is not None:
            self._work_step_telemetry.shutdown()
        super().shutdown()
