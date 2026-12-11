# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for ``InstrumentedScheduler`` and its FPM publisher.

Covers scheduled- and queued-request classification (including
``self.kv_holding_waiting`` and disaggregated-serving request states), the
``wall_time`` of a completed pass, heartbeats, DP-rank ports, the port-range
warning and the FPM worker-id utility. The production scheduler is heavy to construct (needs a real
``VllmConfig`` + ``KVCacheConfig`` + ``StructuredOutputManager``), so these
tests invoke its methods against a minimal stub built with ``object.__new__``
— this exercises the real function bodies without spinning up vLLM engine
internals.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
import threading
import time
from collections import deque
from itertools import count
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest
import zmq
from vllm.v1.request import RequestStatus  # noqa: E402

# Module-level import: triggers real site-packages ``vllm`` to load before
# pytest's rootpath insertion adds ``components/src/dynamo`` to ``sys.path``
# (which shadows the real ``vllm`` with the ``dynamo.vllm`` submodule for any
# later bare ``import vllm``). Mirrors the pattern in ``test_vllm_unit.py``,
# which imports ``dynamo.vllm.args`` at module level for the same reason.
# If this import is deferred to inside a test body, the real ``vllm`` will
# not be resolvable and ``instrumented_scheduler`` will fail to load with
# ``ModuleNotFoundError`` on its first ``vllm`` import.
import dynamo.vllm.instrumented_scheduler as instrumented_scheduler_module  # noqa: E402
from dynamo.common.forward_pass_metrics import decode  # noqa: E402
from dynamo.vllm.instrumented_scheduler import InstrumentedScheduler  # noqa: E402

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.core,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]

STRUCTURED_OUTPUT_WAITING_STATUS = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR


def _make_request(status, num_tokens: int, num_computed_tokens: int = 0):
    """Build a minimal stand-in for ``vllm.v1.request.Request``.

    Only the three attributes read by ``_compute_queued`` are populated.
    """
    return SimpleNamespace(
        status=status,
        num_tokens=num_tokens,
        num_computed_tokens=num_computed_tokens,
    )


def _run_compute_queued(waiting, kv_holding_waiting):
    """Invoke the real ``InstrumentedScheduler._compute_queued`` on a stub.

    Bypasses ``__init__`` (which needs full vLLM config) and populates only
    the two attributes the method reads.
    """
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub.waiting = waiting
    stub.kv_holding_waiting = kv_holding_waiting
    return InstrumentedScheduler._compute_queued(stub)


class _CachedRequestStub:
    def __init__(self, req_ids=None, num_computed_tokens=None, context_phase_ids=None):
        self.req_ids = req_ids or []
        self.num_computed_tokens = num_computed_tokens or []
        self._context_phase_ids = set(context_phase_ids or [])

    def is_context_phase(self, req_id):
        return req_id in self._context_phase_ids


def _make_new_request(req_id: str, prompt_len: int, num_computed_tokens: int):
    return SimpleNamespace(
        req_id=req_id,
        prompt_token_ids=[0] * prompt_len,
        num_computed_tokens=num_computed_tokens,
    )


def _run_extract_scheduled(new_reqs, num_scheduled_tokens, *, cached=None):
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._prompt_len_per_req = {}
    output = SimpleNamespace(
        scheduled_new_reqs=new_reqs,
        scheduled_cached_reqs=cached or _CachedRequestStub(),
        num_scheduled_tokens=num_scheduled_tokens,
    )
    return InstrumentedScheduler._extract_scheduled(stub, output)


# ---------------------------------------------------------------------------
# scheduled_requests classification
# ---------------------------------------------------------------------------


def test_extract_scheduled_counts_normal_new_requests_as_prefill():
    metrics = _run_extract_scheduled(
        [_make_new_request("req-1", prompt_len=128, num_computed_tokens=0)],
        {"req-1": 128},
    )

    assert metrics.num_prefill_requests == 1
    assert metrics.sum_prefill_tokens == 128
    assert metrics.sum_prefill_kv_tokens == 0
    assert metrics.num_decode_requests == 0
    assert metrics.sum_decode_kv_tokens == 0


def test_extract_scheduled_reports_prefill_kv_reads():
    metrics = _run_extract_scheduled(
        [_make_new_request("req-1", prompt_len=128, num_computed_tokens=32)],
        {"req-1": 96},
    )

    assert metrics.num_prefill_requests == 1
    assert metrics.sum_prefill_tokens == 96
    assert metrics.sum_prefill_kv_tokens == 32
    assert metrics.num_decode_requests == 0


def test_extract_scheduled_aggregates_batched_prefill_kv_reads():
    metrics = _run_extract_scheduled(
        [
            _make_new_request("req-1", prompt_len=128, num_computed_tokens=32),
            _make_new_request("req-2", prompt_len=128, num_computed_tokens=32),
            _make_new_request("req-3", prompt_len=128, num_computed_tokens=32),
        ],
        {"req-1": 96, "req-2": 96, "req-3": 96},
    )

    assert metrics.num_prefill_requests == 3
    assert metrics.sum_prefill_tokens == 288
    assert metrics.sum_prefill_kv_tokens == 96
    assert metrics.var_prefill_length == 0.0


def test_extract_scheduled_counts_a_new_request_as_decode_when_overridden():
    """A subclass can report a newly scheduled request as decode."""

    class KvReadyScheduler(InstrumentedScheduler):
        def _bench_new_request_counts_as_decode(self, req_id: str) -> bool:
            return req_id == "kv-ready"

    stub = KvReadyScheduler.__new__(KvReadyScheduler)
    stub._prompt_len_per_req = {}
    output = SimpleNamespace(
        scheduled_new_reqs=[
            _make_new_request("kv-ready", prompt_len=17, num_computed_tokens=16),
            _make_new_request("fresh", prompt_len=32, num_computed_tokens=0),
        ],
        scheduled_cached_reqs=_CachedRequestStub(),
        num_scheduled_tokens={"kv-ready": 1, "fresh": 32},
    )

    metrics = stub._extract_scheduled(output)

    assert metrics.num_decode_requests == 1
    assert metrics.sum_decode_kv_tokens == 16
    assert metrics.num_prefill_requests == 1
    assert metrics.sum_prefill_tokens == 32
    assert metrics.sum_prefill_kv_tokens == 0


# ---------------------------------------------------------------------------
# self.waiting classification (existing behaviour — regression coverage)
# ---------------------------------------------------------------------------


def test_waiting_new_requests_count_as_queued_prefill():
    q = _run_compute_queued(
        waiting=[
            _make_request(RequestStatus.WAITING, num_tokens=100),
            _make_request(RequestStatus.WAITING, num_tokens=200),
        ],
        kv_holding_waiting=[],
    )
    assert q.num_prefill_requests == 2
    assert q.sum_prefill_tokens == 300
    assert q.num_decode_requests == 0
    assert q.sum_decode_kv_tokens == 0


def test_waiting_preempted_requests_count_as_queued_decode():
    q = _run_compute_queued(
        waiting=[
            _make_request(
                RequestStatus.PREEMPTED, num_tokens=512, num_computed_tokens=480
            ),
            _make_request(
                RequestStatus.PREEMPTED, num_tokens=256, num_computed_tokens=240
            ),
        ],
        kv_holding_waiting=[],
    )
    assert q.num_prefill_requests == 0
    assert q.sum_prefill_tokens == 0
    assert q.num_decode_requests == 2
    # sum_decode_kv_tokens = sum of num_computed_tokens
    assert q.sum_decode_kv_tokens == 720


# ---------------------------------------------------------------------------
# self.kv_holding_waiting classification
# ---------------------------------------------------------------------------


def test_kv_holding_waiting_for_remote_kvs_counts_as_queued_decode():
    """Disagg decode-engine: request has KV being transferred; should count
    as queued decode, not queued prefill.
    """

    q = _run_compute_queued(
        waiting=[],
        kv_holding_waiting=[
            _make_request(
                RequestStatus.WAITING_FOR_REMOTE_KVS,
                num_tokens=1000,
                num_computed_tokens=1000,
            ),
            _make_request(
                RequestStatus.WAITING_FOR_REMOTE_KVS,
                num_tokens=500,
                num_computed_tokens=500,
            ),
        ],
    )
    # Must NOT be classified as prefill.
    assert q.num_prefill_requests == 0
    assert q.sum_prefill_tokens == 0
    # Classified as decode with KV = num_computed_tokens.
    assert q.num_decode_requests == 2
    assert q.sum_decode_kv_tokens == 1500


def test_kv_holding_waiting_for_structured_output_counts_as_queued_prefill():
    """Structured-output grammar compile wait has no KV computed yet; prefill."""

    q = _run_compute_queued(
        waiting=[],
        kv_holding_waiting=[
            _make_request(STRUCTURED_OUTPUT_WAITING_STATUS, num_tokens=128),
        ],
    )
    assert q.num_prefill_requests == 1
    assert q.sum_prefill_tokens == 128
    assert q.num_decode_requests == 0
    assert q.sum_decode_kv_tokens == 0


def test_kv_holding_waiting_for_streaming_req_counts_as_queued_prefill():
    q = _run_compute_queued(
        waiting=[],
        kv_holding_waiting=[
            _make_request(RequestStatus.WAITING_FOR_STREAMING_REQ, num_tokens=64),
        ],
    )
    assert q.num_prefill_requests == 1
    assert q.sum_prefill_tokens == 64
    assert q.num_decode_requests == 0


# ---------------------------------------------------------------------------
# Mixed scenarios -- the realistic disagg decode engine picture
# ---------------------------------------------------------------------------


def test_mixed_disagg_decode_engine_snapshot():
    """Realistic decode-engine snapshot: some local preempts in ``self.waiting``
    plus many ``WAITING_FOR_REMOTE_KVS`` in ``self.kv_holding_waiting``.
    """

    q = _run_compute_queued(
        waiting=[
            _make_request(
                RequestStatus.PREEMPTED, num_tokens=800, num_computed_tokens=780
            ),
        ],
        kv_holding_waiting=[
            _make_request(
                RequestStatus.WAITING_FOR_REMOTE_KVS,
                num_tokens=1024,
                num_computed_tokens=1024,
            ),
            _make_request(
                RequestStatus.WAITING_FOR_REMOTE_KVS,
                num_tokens=2048,
                num_computed_tokens=2048,
            ),
            _make_request(
                RequestStatus.WAITING_FOR_REMOTE_KVS,
                num_tokens=512,
                num_computed_tokens=512,
            ),
        ],
    )
    # 0 queued prefill on the decode engine under healthy disagg.
    assert q.num_prefill_requests == 0
    assert q.sum_prefill_tokens == 0
    # 1 preempted (local decode evicted) + 3 remote-KV-waiting.
    assert q.num_decode_requests == 4
    assert q.sum_decode_kv_tokens == 780 + 1024 + 2048 + 512


def test_mixed_prefill_engine_snapshot():
    """Prefill engine side: all queued work is prefill across both queues."""

    q = _run_compute_queued(
        waiting=[
            _make_request(RequestStatus.WAITING, num_tokens=100),
            _make_request(RequestStatus.WAITING, num_tokens=200),
        ],
        kv_holding_waiting=[
            _make_request(STRUCTURED_OUTPUT_WAITING_STATUS, num_tokens=300),
        ],
    )
    assert q.num_prefill_requests == 3
    assert q.sum_prefill_tokens == 600
    assert q.num_decode_requests == 0


def test_empty_queues():
    q = _run_compute_queued(waiting=[], kv_holding_waiting=[])
    assert q.num_prefill_requests == 0
    assert q.sum_prefill_tokens == 0
    assert q.num_decode_requests == 0
    assert q.sum_decode_kv_tokens == 0
    assert q.var_prefill_length == 0.0
    assert q.var_decode_kv_tokens == 0.0


def test_kv_holding_waiting_counts_each_request_once():
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub.waiting = [
        _make_request(STRUCTURED_OUTPUT_WAITING_STATUS, num_tokens=128),
    ]
    stub.kv_holding_waiting = [
        _make_request(RequestStatus.PREEMPTED, num_tokens=512, num_computed_tokens=480),
        _make_request(
            RequestStatus.WAITING_FOR_REMOTE_KVS,
            num_tokens=1024,
            num_computed_tokens=1024,
        ),
    ]

    q = InstrumentedScheduler._compute_queued(stub)

    assert q.num_prefill_requests == 1
    assert q.sum_prefill_tokens == 128
    assert q.num_decode_requests == 2
    assert q.sum_decode_kv_tokens == 1504


# ---------------------------------------------------------------------------
# Variance correctness across both queues
# ---------------------------------------------------------------------------


def test_variance_spans_both_queues():
    """Variance is computed over the union of both queues, not each in
    isolation. Using lengths 100 and 300 → mean 200, var 10000 (population).
    """

    q = _run_compute_queued(
        waiting=[
            _make_request(RequestStatus.WAITING, num_tokens=100),
        ],
        kv_holding_waiting=[
            _make_request(STRUCTURED_OUTPUT_WAITING_STATUS, num_tokens=300),
        ],
    )
    assert q.num_prefill_requests == 2
    assert q.sum_prefill_tokens == 400
    # Population variance of [100, 300] = 10000.
    assert q.var_prefill_length == pytest.approx(10000.0)


def test_dp_rank_prefers_data_parallel_index():
    """External DP + dense model: vLLM resets ``data_parallel_rank`` to 0 in
    every child but keeps ``data_parallel_index`` as the true global rank.
    The resolver must prefer the index so each DP child gets its own port.
    """
    pc = SimpleNamespace(data_parallel_index=1, data_parallel_rank=0)
    assert InstrumentedScheduler._resolve_dp_rank(pc) == 1


def test_external_dp_schedulers_publish_on_distinct_global_rank_ports(monkeypatch):
    base_port = 20000  # The mocked publisher never binds a socket.
    monkeypatch.setenv(instrumented_scheduler_module.ENV_FPM_PORT, str(base_port))
    monkeypatch.setenv(instrumented_scheduler_module.ENV_FPM_WORKER_ID, "dp-worker")
    monkeypatch.setattr(
        instrumented_scheduler_module.AsyncScheduler, "__init__", lambda *a, **kw: None
    )
    publisher = MagicMock()
    monkeypatch.setattr(instrumented_scheduler_module, "_FpmPublisherThread", publisher)

    for rank in (0, 1):
        config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                data_parallel_index=rank,
                data_parallel_rank=0,
                data_parallel_size=2,
            ),
            additional_config={},
        )
        scheduler = InstrumentedScheduler(config, None, None, block_size=16)
        assert scheduler._fpm_dp_rank == rank

    assert publisher.call_args_list == [
        call(
            f"tcp://*:{base_port + rank}",
            worker_id="dp-worker",
            dp_rank=rank,
        )
        for rank in (0, 1)
    ]


def _recv_fpm_until(sub, predicate, timeout_s: float = 10.0):
    """Decode FPM frames from ``sub`` until one matches ``predicate``."""
    seen = []
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not sub.poll(timeout=200):
            continue
        frame = decode(sub.recv_multipart()[2])
        assert frame is not None
        seen.append(frame)
        if predicate(frame):
            return frame, seen
    pytest.fail(f"no matching FPM frame within {timeout_s}s; saw {seen!r}")


@pytest.mark.timeout(60)
def test_fpm_heartbeat_reports_latest_queued_snapshot(monkeypatch):
    """A heartbeat sent during a long pass must not hide the waiting queue."""
    publisher_cls = instrumented_scheduler_module._FpmPublisherThread
    monkeypatch.setattr(publisher_cls, "HEARTBEAT_INTERVAL", 0.2)
    queued = instrumented_scheduler_module.QueuedRequestMetrics(
        num_prefill_requests=1, sum_prefill_tokens=30000
    )
    publisher = publisher_cls("tcp://127.0.0.1:*", worker_id="w", dp_rank=0)
    sub = None
    try:
        sub = zmq.Context.instance().socket(zmq.SUB)
        sub.setsockopt(zmq.SUBSCRIBE, b"")
        sub.connect(publisher.endpoint)
        publisher.set_heartbeat_state(queued, True)

        busy, seen = _recv_fpm_until(sub, lambda f: f.queued_requests == queued)
        for frame in seen:
            assert frame.wall_time == 0.0
            assert (
                frame.scheduled_requests
                == instrumented_scheduler_module.ScheduledRequestMetrics()
            )
        assert busy.worker_id == "w"
        assert not busy.is_idle()

        publisher.set_heartbeat_state(
            instrumented_scheduler_module.QueuedRequestMetrics(), False
        )
        idle, _ = _recv_fpm_until(sub, lambda f: f.is_idle())
        assert idle.wall_time == 0.0
    finally:
        publisher.shutdown()
        if sub is not None:
            sub.close(linger=0)


@pytest.fixture
def heartbeat_scheduler(monkeypatch):
    """Drive real scheduler instrumentation and publisher frames with a fake clock."""
    clock = {"now": 10.0}
    monkeypatch.setattr(
        instrumented_scheduler_module.time, "monotonic", lambda: clock["now"]
    )
    publisher_cls = instrumented_scheduler_module._FpmPublisherThread
    publisher = publisher_cls.__new__(publisher_cls)
    publisher._running = True
    publisher._heartbeat_lock = threading.Lock()
    publisher._heartbeat_state = (
        instrumented_scheduler_module.QueuedRequestMetrics(),
        False,
    )
    publisher._queue = instrumented_scheduler_module.queue.Queue()
    publisher._seq = count()
    publisher._worker_id = "w"
    publisher._dp_rank = 0
    publisher._pub = MagicMock()

    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub.waiting = deque()
    stub.kv_holding_waiting = deque()
    stub.running = []
    stub.requests = {}
    stub.finished_req_ids = set()
    stub.connector = None
    stub.ec_connector = None
    stub._schedule_times = deque()
    stub._last_update_time = 0.0
    stub._inflight_outputs = {}
    stub._heartbeat_queued = instrumented_scheduler_module.QueuedRequestMetrics()
    stub._heartbeat_snapshot_time = float("-inf")
    stub._cleanup_finished = MagicMock()
    stub._publisher = publisher
    stub._extract_scheduled = (
        lambda output: instrumented_scheduler_module.ScheduledRequestMetrics(
            num_prefill_requests=int(output.total_num_scheduled_tokens > 0),
            sum_prefill_tokens=output.total_num_scheduled_tokens,
        )
    )
    stub._compute_queued = MagicMock(wraps=stub._compute_queued)
    stub._fpm_worker_id = "w"
    stub._fpm_dp_rank = 0
    stub.dropped_streaming_updates = []

    def parent_schedule(self, *_args):
        """Dispatch one waiting request without constructing a vLLM engine."""
        if self.waiting:
            self.running.append(self.waiting.popleft())
        return SimpleNamespace(total_num_scheduled_tokens=30000)

    def parent_finish(self, _request_ids, _finished_status):
        """Remove scheduler-visible requests while batches may still be in flight."""
        aborted = list(self.waiting) + self.running
        self.waiting.clear()
        self.kv_holding_waiting.clear()
        self.running.clear()
        return aborted

    monkeypatch.setattr(
        instrumented_scheduler_module.AsyncScheduler, "schedule", parent_schedule
    )
    monkeypatch.setattr(
        instrumented_scheduler_module.AsyncScheduler,
        "update_from_output",
        lambda *_: None,
    )
    monkeypatch.setattr(
        instrumented_scheduler_module.AsyncScheduler, "finish_requests", parent_finish
    )
    monkeypatch.setattr(
        instrumented_scheduler_module.AsyncScheduler,
        "add_request",
        lambda self, request: self.waiting.append(request),
    )
    monkeypatch.setattr(
        instrumented_scheduler_module.AsyncScheduler,
        "has_unfinished_requests",
        lambda self: bool(self.running or self.waiting or self.kv_holding_waiting),
    )
    monkeypatch.setattr(
        instrumented_scheduler_module.AsyncScheduler,
        "get_request_counts",
        lambda self: (
            len(self.running),
            len(self.waiting) + len(self.kv_holding_waiting),
        ),
    )

    def heartbeat():
        """Run the publisher through one timeout and decode every emitted frame."""
        messages = []
        while not publisher._queue.empty():
            messages.append(publisher._queue.get_nowait())
        steps = iter(messages + [instrumented_scheduler_module.queue.Empty, None])

        def next_message(timeout):
            """Advance the clock at the timeout without sleeping."""
            item = next(steps)
            if item is instrumented_scheduler_module.queue.Empty:
                clock["now"] += publisher.HEARTBEAT_INTERVAL
                raise instrumented_scheduler_module.queue.Empty
            return item

        sent_before = len(publisher._pub.send_multipart.call_args_list)
        with monkeypatch.context() as patch:
            patch.setattr(publisher._queue, "get", next_message)
            publisher._run()
        frames = [
            decode(args.args[0][2])
            for args in publisher._pub.send_multipart.call_args_list[sent_before:]
        ]
        assert all(frame is not None for frame in frames)
        return frames

    return stub, clock, heartbeat


def test_long_pass_without_waiting_never_emits_idle(heartbeat_scheduler):
    """One scheduled request must not produce false idle before its output."""
    stub, _, heartbeat = heartbeat_scheduler
    stub.add_request(_make_request(RequestStatus.WAITING, num_tokens=30000))
    output = stub.schedule()
    assert not stub.waiting
    assert heartbeat() == []
    assert heartbeat() == []

    stub.running.clear()
    stub.update_from_output(output, object())
    frames = heartbeat()
    assert frames[0].wall_time > 0
    assert frames[-1].is_idle()


def test_long_pass_reports_waiting_requests(heartbeat_scheduler):
    """The first long pass reports queued work without a second per-step scan."""
    stub, _, heartbeat = heartbeat_scheduler
    for _ in range(2):
        stub.add_request(_make_request(RequestStatus.WAITING, num_tokens=30000))
    assert stub._compute_queued.call_count == 0
    stub.schedule()
    frames = heartbeat()
    assert len(frames) == 1
    assert not frames[0].is_idle()
    assert frames[0].wall_time == 0
    assert (
        frames[0].scheduled_requests
        == instrumented_scheduler_module.ScheduledRequestMetrics()
    )
    assert frames[0].queued_requests.num_prefill_requests == 1
    assert frames[0].queued_requests.sum_prefill_tokens == 30000


@pytest.mark.parametrize("out_of_order", [False, True])
def test_async_batches_remain_busy_until_matching_outputs(
    heartbeat_scheduler, out_of_order
):
    """Completing one batch, or a duplicate output, cannot drain another batch."""
    stub, _, heartbeat = heartbeat_scheduler
    stub.add_request(_make_request(RequestStatus.WAITING, num_tokens=30000))
    first, second = stub.schedule(), stub.schedule()
    if out_of_order:
        first, second = second, first
    stub.running.clear()
    stub.update_from_output(first, object())
    assert all(not frame.is_idle() for frame in heartbeat())
    stub.update_from_output(first, object())
    assert all(not frame.is_idle() for frame in heartbeat())
    stub.update_from_output(second, object())
    assert heartbeat()[-1].is_idle()


def test_abort_does_not_forget_inflight_batch(heartbeat_scheduler):
    """Removing all requests cannot report idle until the batch returns."""
    stub, _, heartbeat = heartbeat_scheduler
    stub.add_request(_make_request(RequestStatus.WAITING, num_tokens=30000))
    output = stub.schedule()
    stub.finish_requests(["r0"], RequestStatus.FINISHED_ABORTED)
    assert not stub.waiting and not stub.running
    assert heartbeat() == []
    stub.update_from_output(output, object())
    assert heartbeat()[-1].is_idle()


@pytest.mark.parametrize("pending_work", ["retained_request", "kv_push", "ec_push"])
def test_connector_work_prevents_idle_until_drained(heartbeat_scheduler, pending_work):
    """Connector cleanup and pushes remain busy after the last batch returns."""
    stub, _, heartbeat = heartbeat_scheduler
    request = _make_request(RequestStatus.WAITING, num_tokens=30000)
    stub.add_request(request)
    output = stub.schedule()
    stub.running.clear()

    connector = SimpleNamespace(has_pending_push_work=lambda: False)
    if pending_work == "retained_request":
        request.status = RequestStatus.FINISHED_STOPPED
        stub.requests["r0"] = request
        stub.connector = connector
    else:
        connector.has_pending_push_work = lambda: True
        if pending_work == "kv_push":
            stub.connector = connector
        else:
            stub.ec_connector = connector

    assert heartbeat() == []
    stub.update_from_output(output, object())
    assert not stub.waiting and not stub.running and not stub._inflight_outputs
    frames = heartbeat()
    assert len(frames) == 1
    assert frames[0].wall_time > 0
    assert not frames[0].is_idle()
    assert heartbeat() == []

    stub.requests.clear()
    connector.has_pending_push_work = lambda: False
    stub.update_from_output(SimpleNamespace(total_num_scheduled_tokens=0), object())
    frames = heartbeat()
    assert len(frames) == 1
    assert frames[0].is_idle()
    assert frames[0].wall_time == 0
    assert (
        frames[0].scheduled_requests
        == instrumented_scheduler_module.ScheduledRequestMetrics()
    )


def test_failed_output_processing_keeps_heartbeat_busy(
    heartbeat_scheduler, monkeypatch
):
    """A failed output update leaves completion uncertain after an abort."""
    stub, _, heartbeat = heartbeat_scheduler
    stub.add_request(_make_request(RequestStatus.WAITING, num_tokens=30000))
    output = stub.schedule()
    stub.finish_requests(["r0"], RequestStatus.FINISHED_ABORTED)

    def fail_update(*_):
        raise RuntimeError("output processing failed")

    monkeypatch.setattr(
        instrumented_scheduler_module.AsyncScheduler, "update_from_output", fail_update
    )
    with pytest.raises(RuntimeError, match="output processing failed"):
        stub.update_from_output(output, object())
    assert heartbeat() == []


def test_waiting_abort_restores_idle_without_a_scheduled_batch(heartbeat_scheduler):
    """A request aborted before dispatch leaves a genuinely drained scheduler."""
    stub, _, heartbeat = heartbeat_scheduler
    stub.add_request(_make_request(RequestStatus.WAITING, num_tokens=30000))
    # No snapshot is required on arrival: an empty heartbeat is suppressed.
    assert heartbeat() == []
    stub.finish_requests(["r0"], RequestStatus.FINISHED_ABORTED)
    assert heartbeat()[-1].is_idle()


@pytest.mark.parametrize("queue_name", ["kv_holding_waiting", "async_kv_waiting"])
def test_secondary_waiting_queue_prevents_idle(heartbeat_scheduler, queue_name):
    """Supported vLLM secondary waiting queues contribute to heartbeats."""
    stub, _, heartbeat = heartbeat_scheduler
    setattr(
        stub,
        queue_name,
        deque([_make_request(RequestStatus.WAITING, num_tokens=30000)]),
    )
    stub.schedule()
    frames = heartbeat()
    assert frames and all(not frame.is_idle() for frame in frames)
    assert frames[-1].queued_requests.num_prefill_requests == 1


def test_new_long_pass_refreshes_recent_empty_snapshot(heartbeat_scheduler):
    """Waiting load is reported even just after a completed empty snapshot."""
    stub, clock, heartbeat = heartbeat_scheduler
    stub.add_request(_make_request(RequestStatus.WAITING, num_tokens=30000))
    previous = stub.schedule()
    stub.running.clear()
    stub.update_from_output(previous, object())
    clock["now"] += 0.1 * stub._publisher.HEARTBEAT_INTERVAL
    for _ in range(2):
        stub.add_request(_make_request(RequestStatus.WAITING, num_tokens=30000))
    stub.schedule()
    frames = heartbeat()
    assert frames[-1].queued_requests.num_prefill_requests == 1
    assert frames[-1].queued_requests.sum_prefill_tokens == 30000
    assert not frames[-1].is_idle()


def test_heartbeat_extra_scans_are_bounded_and_reuse_output_snapshot(
    heartbeat_scheduler,
):
    """Ordinary scheduling does not scan waiting requests a second time per step."""
    stub, clock, heartbeat = heartbeat_scheduler
    stub.waiting.extend(
        _make_request(RequestStatus.WAITING, num_tokens=30000) for _ in range(30)
    )
    outputs = [stub.schedule() for _ in range(10)]
    assert stub._compute_queued.call_count == 1
    # Even a reused snapshot cannot send false zero while requests remain.
    assert all(not frame.is_idle() for frame in heartbeat())
    stub.schedule()
    assert stub._compute_queued.call_count == 2
    stub.update_from_output(outputs[0], object())
    assert stub._compute_queued.call_count == 3
    clock["now"] += 0.5 * stub._publisher.HEARTBEAT_INTERVAL
    stub.schedule()
    assert stub._compute_queued.call_count == 3


def test_live_fpm_carries_the_publisher_owned_counter(heartbeat_scheduler):
    """The publisher numbers completed passes and heartbeats in send order."""
    stub, clock, heartbeat = heartbeat_scheduler
    stub.add_request(_make_request(RequestStatus.WAITING, num_tokens=30000))
    output = stub.schedule()
    clock["now"] += 0.5
    stub.running.clear()
    stub.update_from_output(output, object())

    frames = heartbeat()

    assert frames[0].wall_time == pytest.approx(0.5)
    assert frames[-1].is_idle()
    assert [frame.counter_id for frame in frames] == list(range(len(frames)))


def test_live_wall_time_is_the_interval_between_output_arrivals(
    heartbeat_scheduler, monkeypatch
):
    """A pass after an idle engine is timed from its schedule() call; a pass
    that follows another output is timed from that output's arrival, which is
    read before vLLM processes the output."""
    stub, clock, heartbeat = heartbeat_scheduler

    def parent_update(*_):
        clock["now"] += 0.05

    monkeypatch.setattr(
        instrumented_scheduler_module.AsyncScheduler,
        "update_from_output",
        parent_update,
    )
    for _ in range(2):
        stub.add_request(_make_request(RequestStatus.WAITING, num_tokens=30000))
    first = stub.schedule()
    clock["now"] += 0.2
    second = stub.schedule()
    clock["now"] += 0.3
    stub.update_from_output(first, object())
    assert stub._last_update_time == pytest.approx(10.5)
    clock["now"] += 0.35
    stub.running.clear()
    stub.update_from_output(second, object())

    passes = [frame.wall_time for frame in heartbeat() if frame.wall_time > 0]

    # schedule() to output for the first pass. Output to output for the
    # second: neither the 0.7 s since its own schedule() nor the 0.35 s since
    # vLLM finished processing the first output.
    assert passes == pytest.approx([0.5, 0.4])


def test_empty_step_restarts_live_wall_time_from_the_schedule_timestamp(
    heartbeat_scheduler,
):
    """After an empty step the next pass is timed from its own schedule()
    call, not from the output before the gap."""
    stub, clock, heartbeat = heartbeat_scheduler
    stub.add_request(_make_request(RequestStatus.WAITING, num_tokens=30000))
    first = stub.schedule()
    clock["now"] += 0.5
    stub.update_from_output(first, object())
    stub.update_from_output(SimpleNamespace(total_num_scheduled_tokens=0), object())
    assert stub._last_update_time == 0.0
    clock["now"] += 5.0
    stub.add_request(_make_request(RequestStatus.WAITING, num_tokens=30000))
    second = stub.schedule()
    clock["now"] += 0.3
    stub.running.clear()
    stub.update_from_output(second, object())

    passes = [frame.wall_time for frame in heartbeat() if frame.wall_time > 0]

    assert passes == pytest.approx([0.5, 0.3])


def test_dp_rank_falls_back_to_rank_when_index_absent():
    pc = SimpleNamespace(data_parallel_rank=2)
    assert InstrumentedScheduler._resolve_dp_rank(pc) == 2


def test_dp_rank_handles_none_rank():
    pc = SimpleNamespace(data_parallel_index=None, data_parallel_rank=None)
    assert InstrumentedScheduler._resolve_dp_rank(pc) == 0


def test_dp_rank_default_zero():
    pc = SimpleNamespace()
    assert InstrumentedScheduler._resolve_dp_rank(pc) == 0


def test_dp_rank_multi_node_start_offset():
    """Multi-node: node 2 runs DP ranks 8..15 with ``--data-parallel-start-rank 8``.
    vLLM spawns each child engine with ``dp_rank = start_rank + local_index``
    (``vllm/v1/engine/utils.py``: ``global_index = start_index + index``) and
    sets ``parallel_config.data_parallel_index = dp_rank`` (``vllm/v1/engine/
    core.py``). The resolver must return the global rank so each child's ZMQ
    port offset matches the parent-side FPM relay subscription, which iterates
    the same global range.
    """
    for global_rank in (8, 9, 15):
        pc = SimpleNamespace(data_parallel_index=global_rank, data_parallel_rank=0)
        assert InstrumentedScheduler._resolve_dp_rank(pc) == global_rank


def test_decode_variance_spans_both_queues():
    """Decode variance mixes local-preempted (``self.waiting``) and
    remote-KV-waiting (``self.kv_holding_waiting``) into one accumulator.
    KV lengths 500 and 1500 → mean 1000, population variance 250000.
    """

    q = _run_compute_queued(
        waiting=[
            _make_request(
                RequestStatus.PREEMPTED, num_tokens=520, num_computed_tokens=500
            ),
        ],
        kv_holding_waiting=[
            _make_request(
                RequestStatus.WAITING_FOR_REMOTE_KVS,
                num_tokens=1500,
                num_computed_tokens=1500,
            ),
        ],
    )
    assert q.num_decode_requests == 2
    assert q.sum_decode_kv_tokens == 2000
    assert q.var_decode_kv_tokens == pytest.approx(250000.0)


# ---------------------------------------------------------------------------
# FPM port block vs. the kernel's ephemeral port range
# ---------------------------------------------------------------------------


def _capture_scheduler_warnings(monkeypatch) -> list:
    """Collect logger.warning calls without depending on logging config."""
    warnings: list = []
    monkeypatch.setattr(
        instrumented_scheduler_module.logger,
        "warning",
        lambda message, *args, **kwargs: warnings.append(str(message)),
    )
    return warnings


def test_fpm_port_warning_fires_once_when_the_block_overlaps(tmp_path, monkeypatch):
    range_file = tmp_path / "ip_local_port_range"
    range_file.write_text("32768\t60999\n")
    warnings = _capture_scheduler_warnings(monkeypatch)

    message = instrumented_scheduler_module._warn_if_fpm_ports_ephemeral(
        32760, 16, path=str(range_file)
    )

    assert message is not None
    assert "32768" in message and "60999" in message
    assert "DYN_FORWARDPASS_METRIC_PORT" in message
    assert warnings == [message]


def test_fpm_port_warning_silent_below_the_range(tmp_path, monkeypatch):
    range_file = tmp_path / "ip_local_port_range"
    range_file.write_text("32768 60999\n")
    warnings = _capture_scheduler_warnings(monkeypatch)

    message = instrumented_scheduler_module._warn_if_fpm_ports_ephemeral(
        instrumented_scheduler_module.DEFAULT_FPM_PORT, 16, path=str(range_file)
    )

    assert message is None
    assert warnings == []


def test_fpm_port_warning_silent_without_the_proc_file(tmp_path, monkeypatch):
    warnings = _capture_scheduler_warnings(monkeypatch)

    message = instrumented_scheduler_module._warn_if_fpm_ports_ephemeral(
        40000, 16, path=str(tmp_path / "absent")
    )

    assert message is None
    assert warnings == []


def test_fpm_port_warning_silent_on_garbage_proc_content(tmp_path, monkeypatch):
    """A readable but unparseable file (corrupt mount, wrong file) must not
    raise and must not warn -- same "cannot check" treatment as a missing
    file."""
    range_file = tmp_path / "ip_local_port_range"
    range_file.write_text("not-a-port\tnumber\n")
    warnings = _capture_scheduler_warnings(monkeypatch)

    message = instrumented_scheduler_module._warn_if_fpm_ports_ephemeral(
        40000, 16, path=str(range_file)
    )

    assert message is None
    assert warnings == []


def test_fpm_port_warning_scales_block_width_with_dp_size(tmp_path, monkeypatch):
    """The checked block is one publisher port per DP rank: [base_port,
    base_port + dp_size - 1]. A base_port one below the ephemeral range's
    start must not warn at dp_size=1 (an off-by-one here would warn at
    exactly this boundary), but the same base_port does warn once dp_size
    is large enough for a rank's port to reach the range."""
    range_file = tmp_path / "ip_local_port_range"
    range_file.write_text("32768\t60999\n")
    warnings = _capture_scheduler_warnings(monkeypatch)

    silent = instrumented_scheduler_module._warn_if_fpm_ports_ephemeral(
        32767, 1, path=str(range_file)
    )

    assert silent is None
    assert warnings == []

    message = instrumented_scheduler_module._warn_if_fpm_ports_ephemeral(
        32767, 16, path=str(range_file)
    )

    assert message is not None
    assert "32767-32782" in message
    assert warnings == [message]


def test_fpm_port_warning_survives_a_non_int_dp_size(tmp_path, monkeypatch):
    """A malformed dp_size must not propagate past this function. Uses a
    real, parseable range file so the failure is reached inside the
    dp_size/block-arithmetic try (not short-circuited earlier by
    _ephemeral_port_range returning None for a missing/garbage file) --
    caught, debug-logged, and treated as "cannot evaluate": silent, not a
    raise."""
    range_file = tmp_path / "ip_local_port_range"
    range_file.write_text("32768\t60999\n")
    warnings = _capture_scheduler_warnings(monkeypatch)

    message = instrumented_scheduler_module._warn_if_fpm_ports_ephemeral(
        20380, "not-an-int", path=str(range_file)
    )

    assert message is None
    assert warnings == []


def test_ephemeral_port_range_reads_the_kernel_pair(tmp_path):
    range_file = tmp_path / "ip_local_port_range"
    range_file.write_text("32768\t60999\n")

    assert instrumented_scheduler_module._ephemeral_port_range(str(range_file)) == (
        32768,
        60999,
    )
    assert (
        instrumented_scheduler_module._ephemeral_port_range(str(tmp_path / "absent"))
        is None
    )


# ---------------------------------------------------------------------------
# FPM worker_id propagation into the EngineCore child (snapshot restore)
# ---------------------------------------------------------------------------

FPM_UTILITY_NAME = "set_fpm_worker_id"


def _fpm_utility():
    from vllm.v1.engine.core import EngineCore

    return getattr(EngineCore, FPM_UTILITY_NAME)


def _fpm_scheduler_stub(worker_id: str = ""):
    """``InstrumentedScheduler`` carrying only the two FPM identity fields."""
    scheduler = object.__new__(InstrumentedScheduler)
    scheduler._fpm_worker_id = worker_id
    scheduler._publisher = SimpleNamespace(_worker_id=worker_id)
    return scheduler


def test_fpm_utility_installed_on_engine_core_base_class():
    """Patched on the base class, so every EngineCore variant inherits it."""
    from vllm.v1.engine.core import EngineCore, EngineCoreProc

    assert FPM_UTILITY_NAME in vars(EngineCore)
    assert hasattr(EngineCoreProc, FPM_UTILITY_NAME)


def test_fpm_utility_install_is_idempotent():
    """A second install must not rebind an already-patched class."""
    before = _fpm_utility()

    instrumented_scheduler_module._install_fpm_worker_id_utility()

    assert _fpm_utility() is before


def test_fpm_utility_updates_scheduler_and_publisher():
    """Active samples use the scheduler's id; idle heartbeats use the publisher's."""
    scheduler = _fpm_scheduler_stub()
    engine_core = SimpleNamespace(scheduler=scheduler)

    _fpm_utility()(engine_core, "8465209922961459")

    assert scheduler._fpm_worker_id == "8465209922961459"
    assert scheduler._publisher._worker_id == "8465209922961459"


def test_fpm_utility_overwrites_a_previously_set_id():
    """A pod may be restored more than once; the id must follow the new runtime."""
    scheduler = _fpm_scheduler_stub(worker_id="1111111111111111")
    engine_core = SimpleNamespace(scheduler=scheduler)

    _fpm_utility()(engine_core, "2222222222222222")

    assert scheduler._fpm_worker_id == "2222222222222222"
    assert scheduler._publisher._worker_id == "2222222222222222"


@pytest.mark.parametrize(
    "scheduler", [None, SimpleNamespace()], ids=["missing", "foreign"]
)
def test_fpm_utility_rejects_non_instrumented_scheduler(scheduler):
    """Raise rather than no-op, so the parent sees the failure."""
    engine_core = SimpleNamespace(scheduler=scheduler)

    with pytest.raises(RuntimeError, match="not InstrumentedScheduler"):
        _fpm_utility()(engine_core, "8465209922961459")


def test_fpm_utility_argument_is_not_msgspec_converted():
    """vLLM converts msgspec.Struct-annotated args; the id must stay a plain str."""
    from inspect import isclass, signature

    import msgspec

    annotation = signature(_fpm_utility()).parameters["new_worker_id"].annotation

    assert not (isclass(annotation) and issubclass(annotation, msgspec.Struct))


@pytest.mark.slow
@pytest.mark.timeout(300)
def test_scheduler_cls_resolution_installs_the_patch():
    """Resolving ``--scheduler-cls`` is what installs the patch in the child.

    Runs in a fresh interpreter: this module already imported the scheduler.
    """
    script = textwrap.dedent(
        """
        from vllm.utils.import_utils import resolve_obj_by_qualname
        from vllm.v1.engine.core import EngineCore

        assert not hasattr(EngineCore, "set_fpm_worker_id"), (
            "patch present before scheduler_cls resolution"
        )

        resolved = resolve_obj_by_qualname(
            "dynamo.vllm.instrumented_scheduler.InstrumentedScheduler"
        )

        assert resolved.__name__ == "InstrumentedScheduler"
        assert hasattr(EngineCore, "set_fpm_worker_id"), (
            "resolving scheduler_cls did not install the FPM worker_id utility"
        )
        """
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=280,
    )

    assert result.returncode == 0, result.stderr


@pytest.mark.timeout(60)
def test_fpm_utility_via_vllm_dispatch_retargets_active_and_heartbeat_ids():
    """Through vLLM's own utility dispatch, both FPM payload kinds carry the new id."""
    import queue

    import zmq
    from vllm.v1.engine import EngineCoreRequestType
    from vllm.v1.engine.core import EngineCoreProc, EngineShutdownState

    ctx = zmq.Context.instance()
    publisher = instrumented_scheduler_module._FpmPublisherThread(
        "tcp://127.0.0.1:*", worker_id="", dp_rank=0
    )
    sub = None
    try:
        sub = ctx.socket(zmq.SUB)
        sub.setsockopt(zmq.SUBSCRIBE, b"")
        sub.connect(publisher.endpoint)

        scheduler = object.__new__(InstrumentedScheduler)
        scheduler._fpm_worker_id = ""
        scheduler._fpm_dp_rank = 0
        scheduler._publisher = publisher
        engine = object.__new__(EngineCoreProc)
        engine.scheduler = scheduler
        engine.shutdown_state = EngineShutdownState.RUNNING
        engine.output_queue = queue.Queue()

        engine._handle_client_request(
            EngineCoreRequestType.UTILITY,
            (0, 7, FPM_UTILITY_NAME, ("8465209922961459",)),
        )

        _client, outputs = engine.output_queue.get_nowait()
        assert outputs.utility_output.failure_message is None
        active = InstrumentedScheduler._extract_metrics(
            scheduler,
            None,
            None,
            0.0,
            scheduled=instrumented_scheduler_module.ScheduledRequestMetrics(),
        )
        assert active.worker_id == "8465209922961459"
        # A heartbeat sent before the utility ran still carries the empty id.
        heartbeat, _ = _recv_fpm_until(
            sub, lambda frame: frame.worker_id == "8465209922961459"
        )
        assert heartbeat.wall_time == 0.0
    finally:
        publisher.shutdown()
        if sub is not None:
            sub.close(linger=0)
