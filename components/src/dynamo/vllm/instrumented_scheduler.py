# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
InstrumentedScheduler -- vLLM AsyncScheduler subclass that emits
ForwardPassMetrics over ZMQ PUB on every forward pass completion.

Scheduling modes
----------------
vLLM's EngineCore has two execution modes selected at startup:

* **Sync** (``batch_queue`` is None, uses ``EngineCore.step``):
  ``schedule() -> execute_model() [blocking] -> update_from_output()``
  One schedule per forward pass, CPU blocks while GPU runs.

* **Async** (``batch_queue_size=2``, uses ``step_with_batch_queue``):
  The engine overlaps scheduling with GPU execution to hide CPU overhead.
  ``schedule(N)`` is called and the batch is submitted, then the engine
  returns early.  On the next loop iteration ``schedule(N+1)`` runs
  (while the GPU is still processing batch N), then the engine blocks
  until batch N completes and calls ``update_from_output(N)``.
  This means ``schedule()`` is called **twice** before the first
  ``update_from_output()``.

  ``AsyncScheduler`` handles this by adding *output placeholders* in
  ``_update_after_schedule()``: ``num_output_placeholders += 1`` keeps
  ``num_new_tokens == 1`` for every running request, so the next
  ``schedule()`` can schedule all requests again without waiting for
  the sampled token from ``update_from_output()``.

Why we extend AsyncScheduler (not Scheduler)
---------------------------------------------
vLLM's ``--scheduler-cls`` only accepts a single class; it does not
auto-select between ``Scheduler`` and ``AsyncScheduler`` based on the
engine mode.  We extend ``AsyncScheduler`` because:

1. If we extended ``Scheduler`` (without placeholders), the second
   ``schedule()`` call in async mode would see ``num_new_tokens == 0``
   for all requests already advanced by ``_update_after_schedule``,
   producing partial batches (e.g. 22/28 split of 50 requests) with
   incorrect per-batch ``sum_decode_kv_tokens`` and other metrics.

2. ``AsyncScheduler`` is a thin wrapper (adds placeholders in
   ``_update_after_schedule`` and decrements them in
   ``_update_request_with_output``).  The placeholder logic is
   harmless in sync mode: placeholders are added and immediately
   consumed within the same step (``0 -> 1 -> 0`` per iteration).

3. A single subclass that works correctly in both sync and async
   engine modes avoids the need for mode detection or two classes.

How metrics are measured
------------------------
* **Emission point**: ``update_from_output()``, called once per
  completed GPU forward pass (after the engine pops the batch result).
  Empty batches (``total_num_scheduled_tokens == 0``) are skipped.
* **scheduled_requests**: extracted from the ``SchedulerOutput``
  parameter passed to ``update_from_output`` (the EngineCore always
  passes the correct output for the batch being processed, even in
  async mode where multiple batches are in flight).
* **queued_requests**: computed from vLLM's waiting queues at emit time.
* **wall_time**: approximates the GPU forward pass time for each batch.
  In steady state, measured as the interval between consecutive
  ``update_from_output()`` calls (accurate because CPU scheduling
  overlaps with GPU execution).  For the first batch after engine idle
  (no previous ``update_from_output``), falls back to a per-batch
  ``schedule()``-to-``update_from_output()`` timestamp recorded via a
  FIFO queue.  ``wall_time`` is ``0.0`` only for heartbeats.

Heartbeats are sent when no frame has gone out for ``HEARTBEAT_INTERVAL``,
including while a long forward pass is running.  They have ``wall_time=0``
and empty ``scheduled_requests``, and carry the latest waiting-queue snapshot.
Extra snapshots run on the scheduler thread at most once per heartbeat
interval, plus when an empty snapshot first gains waiting work. Completed
passes reuse their existing scan. Empty heartbeats are
suppressed while scheduler-visible requests, scheduled batches, or pending
connector work remain.
This does not establish EngineCore idleness or invalidate an idle frame
already cached by Planner.

Serialization and ZMQ send are handled by a background thread
(same approach as vLLM's ZmqEventPublisher) so the scheduler
hot path pays for accumulation, bounded snapshots, a constant-time activity
handoff, and queue.put().

Inject via:
    --scheduler-cls "dynamo.vllm.instrumented_scheduler.InstrumentedScheduler"
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from collections import deque
from collections.abc import Iterable
from itertools import chain, count
from typing import TYPE_CHECKING

import msgspec.structs
import zmq
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput
from vllm.v1.engine.core import EngineCore
from vllm.v1.request import Request, RequestStatus

from dynamo.common.forward_pass_metrics import (
    ForwardPassMetrics,
    QueuedRequestMetrics,
    ScheduledRequestMetrics,
    WelfordAccumulator,
    encode,
)
from dynamo.runtime.logging import configure_dynamo_logging

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.structured_output import StructuredOutputManager

configure_dynamo_logging()
logger = logging.getLogger(__name__)

DEFAULT_FPM_PORT = 20380
ENV_FPM_PORT = "DYN_FORWARDPASS_METRIC_PORT"
ENV_FPM_WORKER_ID = "DYN_FPM_WORKER_ID"
EPHEMERAL_PORT_RANGE_PATH = "/proc/sys/net/ipv4/ip_local_port_range"


def _ephemeral_port_range(
    path: str = EPHEMERAL_PORT_RANGE_PATH,
) -> tuple[int, int] | None:
    """The kernel's ephemeral port range, or None when it cannot be read.

    Absent on non-Linux hosts, where there is nothing to warn about.
    """
    try:
        with open(path) as f:
            low_text, high_text = f.read().split()[:2]
        low, high = int(low_text), int(high_text)
    except Exception:
        logger.debug("Could not read the ephemeral port range", exc_info=True)
        return None
    return (low, high) if low <= high else None


def _warn_if_fpm_ports_ephemeral(
    base_port: int, dp_size: int, path: str = EPHEMERAL_PORT_RANGE_PATH
) -> str | None:
    """Warn once when the FPM port block sits inside the ephemeral range.

    Each DP rank binds ``base_port + dp_rank``, so the block is
    ``base_port`` through ``base_port + dp_size - 1``. If it overlaps the
    range the kernel hands out for outbound connections, an unrelated
    connection can take one of those ports first and the bind fails with
    "Address already in use" -- intermittently, and only under load.
    """
    port_range = _ephemeral_port_range(path)
    if port_range is None:
        return None
    try:
        low, high = port_range
        dp_size = int(dp_size)
        first = base_port
        last = base_port + max(dp_size, 1) - 1
        if last < low or first > high:
            return None
        message = (
            f"FPM ports {first}-{last} overlap this host's ephemeral port range "
            f"{low}-{high}; an outbound connection can take one of them first and "
            f"the publisher bind then fails intermittently. Set "
            f"{ENV_FPM_PORT} to a base below {low}."
        )
        logger.warning(message)
        return message
    except Exception:
        logger.debug("Could not evaluate the FPM port block", exc_info=True)
        return None


# ---------------------------------------------------------------------------
# Background publisher thread
# ---------------------------------------------------------------------------


class _FpmPublisherThread:
    """Background thread that serializes and sends ForwardPassMetrics over ZMQ.

    Also emits a heartbeat when nothing has been sent for HEARTBEAT_INTERVAL.
    Heartbeats carry the latest queue snapshot. Empty heartbeats are suppressed
    while the scheduler reports activity or uncertain completion.
    """

    SHUTDOWN_TIMEOUT: float = 1.0
    HEARTBEAT_INTERVAL: float = 1.0

    def __init__(
        self,
        endpoint: str,
        worker_id: str,
        dp_rank: int,
        max_queue_size: int = 10_000,
    ) -> None:
        """Bind the metrics socket and start publishing."""
        self._queue: queue.Queue[ForwardPassMetrics | None] = queue.Queue(
            maxsize=max_queue_size
        )
        self._seq = count()
        self._worker_id = worker_id
        self._dp_rank = dp_rank
        self._heartbeat_lock = threading.Lock()
        self._heartbeat_state = (QueuedRequestMetrics(), False)

        self._ctx = zmq.Context.instance()
        self._pub = self._ctx.socket(zmq.PUB)
        self._pub.bind(endpoint)
        # Read socket metadata before the publisher thread takes ownership.
        self.endpoint = self._pub.getsockopt_string(zmq.LAST_ENDPOINT)

        self._running = True
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="fpm-zmq-publisher"
        )
        self._thread.start()

    def publish(self, metrics: ForwardPassMetrics) -> None:
        if not self._running:
            return
        try:
            self._queue.put_nowait(metrics)
        except queue.Full:
            pass

    def set_activity(self, active: bool) -> None:
        """Hand off scheduler activity without scanning its mutable queues."""
        with self._heartbeat_lock:
            self._heartbeat_state = (self._heartbeat_state[0], active)

    def set_heartbeat_state(self, queued: QueuedRequestMetrics, active: bool) -> None:
        """Replace the immutable queue snapshot and activity state together."""
        with self._heartbeat_lock:
            self._heartbeat_state = (queued, active)

    def shutdown(self) -> None:
        self._running = False
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=self.SHUTDOWN_TIMEOUT)
        try:
            self._pub.close(linger=0)
        except Exception:
            pass

    def _run(self) -> None:
        """Send completed passes and heartbeats that do not report false idle."""
        last_publish = time.monotonic()

        while self._running or not self._queue.empty():
            try:
                metrics = self._queue.get(timeout=self.HEARTBEAT_INTERVAL)
                if metrics is None:
                    break
            except queue.Empty:
                if time.monotonic() - last_publish < self.HEARTBEAT_INTERVAL:
                    continue
                # Keep the activity handoff and heartbeat send ordered. The
                # socket is nonblocking; mutable queues stay on the scheduler.
                with self._heartbeat_lock:
                    queued, active = self._heartbeat_state
                    metrics = ForwardPassMetrics(
                        worker_id=self._worker_id,
                        dp_rank=self._dp_rank,
                        queued_requests=queued,
                    )
                    if active and metrics.is_idle():
                        continue
                    if self._send(metrics):
                        last_publish = time.monotonic()
                continue

            if self._send(metrics):
                last_publish = time.monotonic()

    def _send(self, metrics: ForwardPassMetrics) -> bool:
        """Serialize and send one frame, returning whether it reached ZMQ."""
        try:
            seq = next(self._seq)
            metrics = msgspec.structs.replace(metrics, counter_id=seq)
            payload = encode(metrics)
            seq_bytes = seq.to_bytes(8, "big")
            self._pub.send_multipart((b"", seq_bytes, payload), flags=zmq.NOBLOCK)
            return True
        except zmq.Again:
            return False
        except Exception:
            logger.warning("FPM publisher send failed", exc_info=True)
            return False


# ---------------------------------------------------------------------------
# Scheduler subclass
# ---------------------------------------------------------------------------


class InstrumentedScheduler(AsyncScheduler):
    running: list[Request]

    def __init__(
        self,
        vllm_config: "VllmConfig",
        kv_cache_config: "KVCacheConfig",
        structured_output_manager: "StructuredOutputManager",
        block_size: int,
        hash_block_size: int | None = None,
        **kwargs,
    ) -> None:
        """Initialize scheduling and live heartbeat tracking."""
        super().__init__(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            structured_output_manager=structured_output_manager,
            block_size=block_size,
            hash_block_size=hash_block_size,
            **kwargs,
        )

        dp_rank = self._resolve_dp_rank(vllm_config.parallel_config)
        self._fpm_worker_id = os.environ.get(ENV_FPM_WORKER_ID, "")
        self._fpm_dp_rank = dp_rank

        self._inflight_outputs: dict[int, SchedulerOutput] = {}
        self._heartbeat_queued = QueuedRequestMetrics()
        self._heartbeat_snapshot_time = float("-inf")
        self._schedule_times: deque[float] = deque()
        self._last_update_time: float = 0.0
        self._prompt_len_per_req: dict[str, int] = {}

        base_port = int(os.environ.get(ENV_FPM_PORT, str(DEFAULT_FPM_PORT)))
        _warn_if_fpm_ports_ephemeral(
            base_port,
            int(getattr(vllm_config.parallel_config, "data_parallel_size", 1) or 1),
        )

        port = base_port + dp_rank
        self._publisher = _FpmPublisherThread(
            f"tcp://*:{port}",
            worker_id=self._fpm_worker_id,
            dp_rank=dp_rank,
        )

        logger.info(
            "InstrumentedScheduler: ZMQ PUB bound on tcp://*:%d "
            "(worker_id=%s, dp_rank=%d)",
            port,
            self._fpm_worker_id,
            dp_rank,
        )

    @staticmethod
    def _resolve_dp_rank(parallel_config) -> int:
        # ``data_parallel_index`` always holds the true global DP rank of the
        # engine process. For dense (non-MoE) models in external DP mode,
        # vLLM resets ``data_parallel_rank`` to 0 in every child process but
        # preserves ``data_parallel_index`` (see ``vllm/v1/engine/core.py``:
        # ``parallel_config.data_parallel_index = dp_rank`` then
        # ``parallel_config.data_parallel_rank = 0``). Reading the rank field
        # would make every DP child compute ``base_port + 0`` and the second
        # ``bind()`` would fail with "Address already in use".
        dp_rank = getattr(parallel_config, "data_parallel_index", None)
        if dp_rank is None:
            dp_rank = getattr(parallel_config, "data_parallel_rank", 0) or 0
        return dp_rank

    # ------------------------------------------------------------------
    # Overrides
    # ------------------------------------------------------------------

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        """Dispatch a step and track it until its matching output is processed."""
        self._mark_heartbeat_busy()
        output = super().schedule(throttle_prefills)
        if output.total_num_scheduled_tokens > 0:
            self._schedule_times.append(time.monotonic())
            # Retain the output so a missing completion cannot reuse its id.
            self._inflight_outputs[id(output)] = output
        self._refresh_heartbeat_state()
        return output

    def add_request(self, request: Request) -> None:
        """Mark arrivals busy before vLLM changes its scheduling queues."""
        self._mark_heartbeat_busy()
        super().add_request(request)
        self._refresh_heartbeat_state(allow_snapshot=False)

    def finish_requests(
        self,
        request_ids: str | Iterable[str] | None,
        finished_status: RequestStatus,
    ) -> list[Request]:
        """Finish requests without forgetting batches still awaiting output."""
        self._mark_heartbeat_busy()
        aborted = super().finish_requests(request_ids, finished_status)
        self._refresh_heartbeat_state()
        return aborted

    def _mark_heartbeat_busy(self) -> None:
        """Suppress idle heartbeats while a scheduler mutation is in progress."""
        self._publisher.set_activity(True)

    def _refresh_heartbeat_state(
        self, queued: QueuedRequestMetrics | None = None, *, allow_snapshot: bool = True
    ) -> None:
        """Reuse completed-pass snapshots and bound additional queue scans."""
        waiting = bool(self.waiting) or bool(self.kv_holding_waiting)
        # vLLM 0.33 (CPU, XPU and enterprise images) has no async_kv_waiting
        # queue; remove the check once they ship 0.34.
        if hasattr(self, "async_kv_waiting"):
            waiting = waiting or bool(self.async_kv_waiting)
        now = time.monotonic()
        if queued is not None:
            self._heartbeat_snapshot_time = now
        elif not waiting:
            queued = QueuedRequestMetrics()
        elif allow_snapshot and (
            now - self._heartbeat_snapshot_time >= self._publisher.HEARTBEAT_INTERVAL
            or (
                self._heartbeat_queued.num_prefill_requests == 0
                and self._heartbeat_queued.num_decode_requests == 0
            )
        ):
            # The first waiting work needs a nonempty snapshot before a long
            # pass. Further steps reuse it until the interval or queue drain.
            queued = self._compute_queued()
            self._heartbeat_snapshot_time = now
        else:
            queued = self._heartbeat_queued
        self._heartbeat_queued = queued
        active = (
            waiting
            or bool(self.running)
            or bool(self._inflight_outputs)
            or super().has_requests()
        )
        self._publisher.set_heartbeat_state(queued, active)

    def shutdown(self) -> None:
        self._publisher.shutdown()
        super().shutdown()

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: "ModelRunnerOutput",
    ):
        """Process a step's output and update its metrics and heartbeat queue."""
        model_output_arrival = (
            time.monotonic() if scheduler_output.total_num_scheduled_tokens > 0 else 0.0
        )
        self._mark_heartbeat_busy()
        result = super().update_from_output(scheduler_output, model_runner_output)
        self._inflight_outputs.pop(id(scheduler_output), None)

        if scheduler_output.total_num_scheduled_tokens > 0:
            t_sched = self._schedule_times.popleft() if self._schedule_times else 0.0
            scheduled = self._extract_scheduled(scheduler_output)
            wall_time = self._iteration_wall_time(model_output_arrival, t_sched)
            self._last_update_time = model_output_arrival

            queued = self._compute_queued()
            self._refresh_heartbeat_state(queued)
            metrics = self._extract_metrics(
                scheduler_output,
                queued,
                wall_time,
                scheduled=scheduled,
            )
            self._publisher.publish(metrics)
        else:
            self._last_update_time = 0.0
            self._refresh_heartbeat_state()

        self._cleanup_finished(scheduler_output)
        return result

    # ------------------------------------------------------------------
    # Metric extraction (single-pass with WelfordAccumulator, no lists)
    # ------------------------------------------------------------------

    def _extract_metrics(
        self,
        output: SchedulerOutput,
        queued: QueuedRequestMetrics | None,
        wall_time: float,
        scheduled: ScheduledRequestMetrics | None = None,
    ) -> ForwardPassMetrics:
        return ForwardPassMetrics(
            worker_id=self._fpm_worker_id,
            dp_rank=self._fpm_dp_rank,
            wall_time=wall_time,
            scheduled_requests=(
                scheduled if scheduled is not None else self._extract_scheduled(output)
            ),
            queued_requests=queued or QueuedRequestMetrics(),
        )

    def _iteration_wall_time(self, now: float, t_sched: float) -> float:
        if self._last_update_time > 0:
            return now - self._last_update_time
        return now - t_sched if t_sched > 0 else 0.0

    def _extract_scheduled(self, output: SchedulerOutput) -> ScheduledRequestMetrics:
        new_reqs: list[NewRequestData] = output.scheduled_new_reqs
        cached: CachedRequestData = output.scheduled_cached_reqs
        num_scheduled = output.num_scheduled_tokens

        num_prefill = 0
        sum_prefill_tokens = 0
        prefill_lengths = WelfordAccumulator()
        sum_prefill_kv_tokens = 0
        decode_kv = WelfordAccumulator()

        for req in new_reqs:
            if self._bench_new_request_counts_as_decode(req.req_id):
                decode_kv.add(req.num_computed_tokens)
                continue
            num_prefill += 1
            sum_prefill_tokens += num_scheduled.get(req.req_id, 0)
            prompt_len = len(req.prompt_token_ids) if req.prompt_token_ids else 0
            prefill_lengths.add(prompt_len)
            sum_prefill_kv_tokens += req.num_computed_tokens
            self._prompt_len_per_req[req.req_id] = prompt_len

        for i, req_id in enumerate(cached.req_ids):
            if cached.is_context_phase(req_id):
                num_prefill += 1
                sum_prefill_tokens += num_scheduled.get(req_id, 0)
                prefill_lengths.add(self._prompt_len_per_req.get(req_id, 0))
                sum_prefill_kv_tokens += cached.num_computed_tokens[i]
            else:
                decode_kv.add(cached.num_computed_tokens[i])

        return ScheduledRequestMetrics(
            num_prefill_requests=num_prefill,
            sum_prefill_tokens=sum_prefill_tokens,
            var_prefill_length=prefill_lengths.variance(),
            sum_prefill_kv_tokens=sum_prefill_kv_tokens,
            num_decode_requests=decode_kv.n,
            sum_decode_kv_tokens=decode_kv.s,
            var_decode_kv_tokens=decode_kv.variance(),
        )

    def _bench_new_request_counts_as_decode(self, req_id: str) -> bool:
        """Whether a newly scheduled request counts as decode instead of prefill.

        False here: a request's first scheduled step is reported as prefill.
        A subclass that admits requests with their KV already in place can
        override it. AISim's FPM hook (``aisim_core.fpm_hooks``) looks this
        method up by name to classify the same requests.
        """
        return False

    def _compute_queued(self) -> QueuedRequestMetrics:
        """Classify requests across vLLM's waiting queues by their next work."""
        prefill = WelfordAccumulator()
        decode_kv = WelfordAccumulator()
        waiting_queues: tuple[Iterable[Request], ...] = (
            self.waiting,
            self.kv_holding_waiting,
        )
        # vLLM 0.33 (CPU, XPU and enterprise images) has no async_kv_waiting
        # queue; remove the check once they ship 0.34.
        if hasattr(self, "async_kv_waiting"):
            waiting_queues += (self.async_kv_waiting,)
        for request in chain.from_iterable(waiting_queues):
            if request.status in (
                RequestStatus.PREEMPTED,
                RequestStatus.WAITING_FOR_REMOTE_KVS,
            ):
                decode_kv.add(request.num_computed_tokens)
            else:
                prefill.add(request.num_tokens)

        return QueuedRequestMetrics(
            num_prefill_requests=prefill.n,
            sum_prefill_tokens=prefill.s,
            var_prefill_length=prefill.variance(),
            num_decode_requests=decode_kv.n,
            sum_decode_kv_tokens=decode_kv.s,
            var_decode_kv_tokens=decode_kv.variance(),
        )

    # ------------------------------------------------------------------
    # State cleanup
    # ------------------------------------------------------------------

    def _cleanup_finished(self, output: SchedulerOutput) -> None:
        for req_id in output.finished_req_ids:
            self._prompt_len_per_req.pop(req_id, None)


# TODO(upstream-vllm): remove once vLLM exposes a way to update scheduler
# identity after engine construction. In snapshot mode the engine is built
# before the Dynamo runtime exists, so the FPM worker_id is baked as "".
def _install_fpm_worker_id_utility() -> None:
    if hasattr(EngineCore, "set_fpm_worker_id"):
        return

    def set_fpm_worker_id(self, new_worker_id: str) -> None:
        scheduler = self.scheduler
        if not isinstance(scheduler, InstrumentedScheduler):
            raise RuntimeError(
                f"scheduler is {type(scheduler).__name__}, not InstrumentedScheduler"
            )
        scheduler._fpm_worker_id = new_worker_id
        scheduler._publisher._worker_id = new_worker_id

    EngineCore.set_fpm_worker_id = set_fpm_worker_id


_install_fpm_worker_id_utility()
