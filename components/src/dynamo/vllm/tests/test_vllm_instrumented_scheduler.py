# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for ``InstrumentedScheduler._compute_queued`` classification.

Focus: correct handling of ``self.kv_holding_waiting`` and disaggregated-serving
request states. The production scheduler is heavy to construct (needs a real
``VllmConfig`` + ``KVCacheConfig`` + ``StructuredOutputManager``), so these
tests invoke ``_compute_queued`` as an unbound method against a minimal stub
built with ``object.__new__`` — this exercises the real function body without
spinning up vLLM engine internals.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import inspect
import json
import logging
import subprocess
import sys
import textwrap
import threading
import time
import uuid
from collections import deque
from copy import deepcopy
from dataclasses import asdict, replace
from itertools import count
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest
import torch
import vllm.v1.core.kv_cache_utils as kv_cache_utils
import zmq
from vllm.config import CUDAGraphMode  # noqa: E402
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core import kv_cache_manager
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.request import Request, RequestStatus  # noqa: E402

try:
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, ManagerConfig

    _HAS_KV_CACHE_GROUPS = True
except ImportError:
    # vLLM 0.33 (enterprise) and 0.34 (CPU/XPU); remove once they ship 0.35.
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheGroupSpec,
        SlidingWindowSpec,
    )

    _HAS_KV_CACHE_GROUPS = False


def _make_full_attention_group(
    layer_names: list[str],
    *,
    block_size: int = 16,
    num_kv_heads: int = 1,
    head_size: int = 8,
    dtype=torch.bfloat16,
):
    if _HAS_KV_CACHE_GROUPS:
        spec = AttentionSpec(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=dtype,
        )
        return KVCacheGroup(
            kv_cache_specs={name: spec for name in layer_names},
            manager_config=ManagerConfig(
                FullAttentionManager, FullAttentionManager.Params()
            ),
            block_size=block_size,
        )
    return KVCacheGroupSpec(
        layer_names=layer_names,
        kv_cache_spec=FullAttentionSpec(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=dtype,
        ),
    )


def _make_sliding_window_group(
    layer_names: list[str],
    *,
    sliding_window: int,
    block_size: int = 16,
    num_kv_heads: int = 1,
    head_size: int = 8,
    dtype=torch.bfloat16,
):
    if _HAS_KV_CACHE_GROUPS:
        spec = AttentionSpec(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=dtype,
        )
        return KVCacheGroup(
            kv_cache_specs={name: spec for name in layer_names},
            manager_config=ManagerConfig(
                SlidingWindowManager,
                SlidingWindowManager.Params(sliding_window=sliding_window),
            ),
            block_size=block_size,
        )
    return KVCacheGroupSpec(
        layer_names=layer_names,
        kv_cache_spec=SlidingWindowSpec(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=dtype,
            sliding_window=sliding_window,
        ),
    )


def _make_mamba_spec(*, block_size: int = 16, mamba_cache_mode: str = "align"):
    # vLLM 0.33 (enterprise) and 0.34 (CPU/XPU) accept mamba_cache_mode on MambaSpec;
    # remove once they ship 0.35.
    extra = (
        {"mamba_cache_mode": mamba_cache_mode}
        if "mamba_cache_mode" in MambaSpec.__dataclass_fields__
        else {}
    )
    return MambaSpec(block_size=block_size, shapes=(), dtypes=(), **extra)


@pytest.fixture(autouse=True)
def _isolate_synthetic_content_env(monkeypatch):
    """Synthetic-prompt content selection and the giant-KV repeat knobs read
    the process environment; tests that want a non-default path set it
    explicitly."""
    monkeypatch.delenv("DYN_BENCH_PREFILL_CONTENT", raising=False)
    monkeypatch.delenv("DYN_BENCH_POOL_TAG", raising=False)
    monkeypatch.delenv("DYN_BENCH_CONTENT_SEED", raising=False)
    monkeypatch.delenv("DYN_BENCH_PREFILL_REAL_SEED", raising=False)
    monkeypatch.delenv("DYN_BENCH_GIANT_KV_THRESHOLD", raising=False)
    monkeypatch.delenv("DYN_BENCH_GIANT_KV_REPEATS", raising=False)


# Module-level import: triggers real site-packages ``vllm`` to load before
# pytest's rootpath insertion adds ``components/src/dynamo`` to ``sys.path``
# (which shadows the real ``vllm`` with the ``dynamo.vllm`` submodule for any
# later bare ``import vllm``). Mirrors the pattern in ``test_vllm_unit.py``,
# which imports ``dynamo.vllm.args`` at module level for the same reason.
# If this import is deferred to inside a test body, the real ``vllm`` will
# not be resolvable and ``instrumented_scheduler`` will fail to load with
# ``ModuleNotFoundError: No module named 'vllm.sampling_params'``.
import dynamo.vllm.instrumented_scheduler as instrumented_scheduler_module  # noqa: E402
from dynamo.common.forward_pass_metrics import decode  # noqa: E402
from dynamo.vllm.benchmark_points import (  # noqa: E402
    BenchmarkPoints,
    PrefillPointCandidate,
)
from dynamo.vllm.instrumented_scheduler import (  # noqa: E402
    EAGER_WARMUP_REASON,
    BenchmarkConfig,
    BenchmarkPoint,
    InstrumentedScheduler,
    SkippedBenchmarkPoint,
    _BenchPhase,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.core,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]

STRUCTURED_OUTPUT_WAITING_STATUS = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR


def _benchmark_capacity(
    *,
    max_model_len: int = 256,
    max_num_scheduled_tokens: int = 10_000,
    max_num_running_reqs: int = 10_000,
    usable_blocks_without_watermark: int = 1_000,
    usable_blocks_with_watermark: int | None = None,
    grid_invariants_digest: str = "a" * 64,
):
    if usable_blocks_with_watermark is None:
        usable_blocks_with_watermark = usable_blocks_without_watermark
    return instrumented_scheduler_module._BenchmarkCapacityEnvelope(
        max_model_len=max_model_len,
        max_num_scheduled_tokens=max_num_scheduled_tokens,
        max_num_running_reqs=max_num_running_reqs,
        usable_blocks_without_watermark=usable_blocks_without_watermark,
        usable_blocks_with_watermark=usable_blocks_with_watermark,
        grid_invariants_digest=grid_invariants_digest,
    )


def _install_test_capacity_preflight(stub, capacity=None):
    capacity = capacity or _benchmark_capacity()
    stub._bench_make_local_capacity = lambda: capacity
    stub._bench_synchronizer = None
    if getattr(stub, "kv_cache_manager", None) is None:
        # Keep a caller's manager: _bench_blocks_per_req reads its coordinator's
        # managers, not the groups installed here.
        stub.kv_cache_manager = SimpleNamespace(
            kv_cache_config=SimpleNamespace(kv_cache_groups=[])
        )
    # ``_bench_build_grid`` re-filters the decode capture list against the
    # negotiated request limit before generating the grid; stubs that don't
    # model captures still need the attribute to exist.
    if not hasattr(stub, "_bench_decode_capture_sizes"):
        stub._bench_decode_capture_sizes = []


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


def _run_extract_scheduled(
    new_reqs,
    num_scheduled_tokens,
    *,
    cached=None,
    bench_decode_ids=None,
):
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._prompt_len_per_req = {}
    stub._bench_active = bench_decode_ids is not None
    stub._bench_phase = (
        _BenchPhase.DECODE_SWEEP if bench_decode_ids is not None else _BenchPhase.IDLE
    )
    stub._bench_active_req_ids = set(bench_decode_ids or [])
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


def test_extract_scheduled_counts_benchmark_decode_new_requests_as_decode():
    metrics = _run_extract_scheduled(
        [
            _make_new_request("__bench_0", prompt_len=17, num_computed_tokens=16),
            _make_new_request("__bench_1", prompt_len=17, num_computed_tokens=16),
        ],
        {"__bench_0": 1, "__bench_1": 1},
        bench_decode_ids={"__bench_0", "__bench_1"},
    )

    assert metrics.num_prefill_requests == 0
    assert metrics.sum_prefill_tokens == 0
    assert metrics.sum_prefill_kv_tokens == 0
    assert metrics.num_decode_requests == 2
    assert metrics.sum_decode_kv_tokens == 32


@pytest.mark.parametrize(
    ("point_type", "num_prefill", "num_decode", "expected"),
    [
        ("prefill", 1, 0, True),
        ("prefill", 0, 1, False),
        ("decode", 0, 1, True),
        ("decode", 1, 0, False),
    ],
)
def test_benchmark_records_only_current_point_forward_pass_type(
    point_type, num_prefill, num_decode, expected
):
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_current_point = BenchmarkPoint(point_type=point_type)
    metrics = SimpleNamespace(
        scheduled_requests=SimpleNamespace(
            num_prefill_requests=num_prefill,
            num_decode_requests=num_decode,
        )
    )

    assert InstrumentedScheduler._bench_should_record_fpm(stub, metrics) is expected


def test_benchmark_wall_time_starts_at_post_go_schedule_timestamp():
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._last_update_time = 10.0

    assert (
        InstrumentedScheduler._iteration_wall_time(
            stub,
            now=20.0,
            t_sched=19.0,
            is_benchmark_point=True,
        )
        == 1.0
    )
    assert (
        InstrumentedScheduler._iteration_wall_time(
            stub,
            now=20.0,
            t_sched=19.0,
            is_benchmark_point=False,
        )
        == 10.0
    )


def test_benchmark_timing_stops_before_vllm_state_update(monkeypatch):
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._schedule_times = deque([10.0])
    stub._last_update_time = 0.0
    stub._bench_active = True
    stub._bench_current_point = BenchmarkPoint(point_type="decode", benchmark_id=1)
    stub._extract_scheduled = MagicMock(
        return_value=instrumented_scheduler_module.ScheduledRequestMetrics(
            num_decode_requests=1
        )
    )
    stub._compute_queued = MagicMock(return_value=None)
    stub._extract_metrics = MagicMock(return_value="metrics")
    stub._publish_or_record_metrics = MagicMock()
    stub._cleanup_finished = MagicMock()
    clock = {"now": 20.0}

    def parent_update(_self, _scheduler_output, _model_runner_output):
        clock["now"] = 30.0
        return "parent-result"

    monkeypatch.setattr(
        instrumented_scheduler_module.AsyncScheduler,
        "update_from_output",
        parent_update,
    )
    monkeypatch.setattr(
        instrumented_scheduler_module.time,
        "monotonic",
        lambda: clock["now"],
    )
    output = SimpleNamespace(total_num_scheduled_tokens=1)

    result = InstrumentedScheduler.update_from_output(stub, output, object())

    assert result == "parent-result"
    assert stub._extract_metrics.call_args.args[2] == 10.0
    assert stub._last_update_time == 20.0


@pytest.mark.parametrize(
    ("phase", "steady", "expected_basis", "expected_start", "expected_wall"),
    [
        ("prefill", False, "schedule_to_output", 19.0, 1.0),
        ("decode", False, "schedule_to_output", 19.0, 1.0),
        ("decode", True, "inter_output", 18.0, 2.0),
    ],
)
@pytest.mark.parametrize("graph_observation", ["observed", "absent", "incomplete"])
@pytest.mark.parametrize("skip_drafts", [None, False, True])
def test_raw_benchmark_sample_observes_dispatch_and_actual_timing_branch(
    monkeypatch,
    phase,
    steady,
    expected_basis,
    expected_start,
    expected_wall,
    graph_observation,
    skip_drafts,
):
    point = BenchmarkPoint(
        phase,
        benchmark_id=7,
        batch_size=4,
        total_prefill_tokens=80,
        expected_cudagraph_mode="FULL",
        expected_capture_size=128,
    )
    stub = _benchmark_save_stub(point, [])
    stub._bench_active = True
    stub._bench_forward_index = 12
    stub._bench_expected_fpms = 2 if steady else 1
    if steady:
        stub._bench_current_fpms.append({"wall_time": 0.5})
    stub._schedule_times = deque([19.0])
    stub._last_update_time = 18.0
    scheduled = instrumented_scheduler_module.ScheduledRequestMetrics(
        num_prefill_requests=4 if phase == "prefill" else 0,
        sum_prefill_tokens=80 if phase == "prefill" else 0,
        num_decode_requests=4 if phase == "decode" else 0,
    )
    stub._extract_scheduled = MagicMock(return_value=scheduled)
    stub._compute_queued = MagicMock(return_value=None)
    stub._cleanup_finished = MagicMock()
    stub._fpm_worker_id = "worker"
    model_output = SimpleNamespace()
    if graph_observation == "observed":
        model_output.cudagraph_stats = SimpleNamespace(
            runtime_mode="NONE",
            num_unpadded_tokens=80,
            num_padded_tokens=80,
            num_paddings=0,
        )
    elif graph_observation == "incomplete":
        model_output.cudagraph_stats = SimpleNamespace(runtime_mode="FULL")
    monkeypatch.setattr(
        instrumented_scheduler_module.AsyncScheduler,
        "update_from_output",
        lambda *_: "parent-result",
    )
    monotonic = MagicMock(return_value=20.0)
    monkeypatch.setattr(instrumented_scheduler_module.time, "monotonic", monotonic)

    scheduler_output = SimpleNamespace(total_num_scheduled_tokens=80)
    if skip_drafts is not None:
        scheduler_output.skip_drafts = skip_drafts
    result = stub.update_from_output(scheduler_output, model_output)

    assert result == "parent-result"
    raw = stub._bench_current_fpms[-1]
    assert raw["wall_time"] == expected_wall
    sample = raw["benchmark_sample"]
    assert sample["sample_index"] == int(steady)
    assert sample["forward_index"] == 12
    assert sample["scheduler_skip_drafts"] is skip_drafts
    assert sample["timing"] == {
        "basis": expected_basis,
        "start_monotonic": expected_start,
        "end_monotonic": 20.0,
    }
    assert sample["cudagraph"] == {
        "status": "observed" if graph_observation == "observed" else "unavailable",
        "runtime_mode": "NONE" if graph_observation == "observed" else None,
        "num_unpadded_tokens": 80 if graph_observation == "observed" else None,
        "num_padded_tokens": 80 if graph_observation == "observed" else None,
        "num_paddings": 0 if graph_observation == "observed" else None,
    }
    # Actual eager execution does not become the grid's expected FULL graph.
    assert point.expected_cudagraph_mode == "FULL"
    monotonic.assert_called_once_with()


def test_power_window_step_interval_ignores_an_empty_step_reset(monkeypatch):
    """An empty step clears _last_update_time; a window repeat is still timed
    from the previous non-empty output, not from its schedule() call."""
    point = BenchmarkPoint("decode", benchmark_id=3, batch_size=1)
    stub = _benchmark_save_stub(point, [{"wall_time": 0.5}])
    stub._bench_active = True
    stub._bench_forward_index = 0
    stub._fpm_worker_id = "worker"
    stub._schedule_times = deque([21.0])
    stub._extract_scheduled = MagicMock(
        return_value=instrumented_scheduler_module.ScheduledRequestMetrics(
            num_decode_requests=1
        )
    )
    stub._compute_queued = MagicMock(return_value=None)
    stub._cleanup_finished = MagicMock()
    # The latency sample's last output arrived at 20.0; the window opened on it.
    stub._last_update_time = 20.0
    stub._bench_last_output_arrival = 20.0
    stub._bench_power_window = instrumented_scheduler_module._BenchPowerWindow(
        point=point,
        gpus=[],
        t0=20.0,
        last_output=20.0,
        deadline=30.0,
        start=[],
    )
    latency_fpms = deepcopy(stub._bench_current_fpms)
    monkeypatch.setattr(
        instrumented_scheduler_module.AsyncScheduler,
        "update_from_output",
        lambda *_: None,
    )
    clock = {"now": 20.7}
    monkeypatch.setattr(
        instrumented_scheduler_module.time, "monotonic", lambda: clock["now"]
    )

    # An empty step between the latency output and the first repeat.
    stub.update_from_output(SimpleNamespace(total_num_scheduled_tokens=0), object())
    assert stub._last_update_time == 0.0
    assert stub._bench_last_output_arrival == 20.0

    clock["now"] = 21.5
    stub.update_from_output(SimpleNamespace(total_num_scheduled_tokens=1), object())

    # Output to output (1.5 s), not schedule to output (0.5 s).
    assert stub._bench_power_window.step_wall_times_s == [1.5]
    assert stub._bench_power_window.last_output == 21.5
    assert stub._bench_last_output_arrival == 21.5
    # The repeat ran through the real output path and is not an FPM sample:
    # the point keeps only its latency sample.
    assert stub._bench_current_fpms == latency_fpms


def test_missing_schedule_timestamp_is_explicit_in_raw_sample(monkeypatch):
    stub = _benchmark_save_stub(BenchmarkPoint("prefill", benchmark_id=1), [])
    stub._bench_active = True
    stub._schedule_times = deque()
    stub._last_update_time = 0.0
    stub._fpm_worker_id = "worker"
    stub._extract_scheduled = MagicMock(
        return_value=instrumented_scheduler_module.ScheduledRequestMetrics(
            num_prefill_requests=1, sum_prefill_tokens=4
        )
    )
    stub._compute_queued = MagicMock(return_value=None)
    stub._cleanup_finished = MagicMock()
    monkeypatch.setattr(
        instrumented_scheduler_module.AsyncScheduler,
        "update_from_output",
        lambda *_: None,
    )
    monkeypatch.setattr(instrumented_scheduler_module.time, "monotonic", lambda: 20.0)
    stub.update_from_output(SimpleNamespace(total_num_scheduled_tokens=4), object())
    raw = stub._bench_current_fpms[0]
    assert raw["wall_time"] == 0.0
    assert raw["benchmark_sample"]["timing"]["start_monotonic"] is None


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
            start_paused=False,
        )
        for rank in (0, 1)
    ]


def test_benchmark_synchronizer_aligns_point_and_shares_run_id():
    endpoint = f"inproc://benchmark-sync-{uuid.uuid4().hex}"
    rank0 = instrumented_scheduler_module._BenchmarkSynchronizer(
        dp_rank=0,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=1,
        endpoint=endpoint,
    )
    rank1 = instrumented_scheduler_module._BenchmarkSynchronizer(
        dp_rank=1,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=1,
        endpoint=endpoint,
    )
    point = BenchmarkPoint(
        point_type="decode",
        benchmark_id=7,
        total_kv_read_tokens=128,
        batch_size=2,
    )
    follower_result = {}
    rank0_fpms = [{"counter_id": 7, "dp_rank": 0, "wall_time": 0.01}]
    rank1_fpms = [{"counter_id": 7, "dp_rank": 1, "wall_time": 0.02}]

    def synchronize_follower():
        follower_result["run_id"] = rank1.synchronize(point)
        follower_result["group"] = rank1.collect_result(point, rank1_fpms)

    follower = threading.Thread(target=synchronize_follower)
    follower.start()
    try:
        coordinator_run_id = rank0.synchronize(point)
        coordinator_group = rank0.collect_result(point, rank0_fpms)
        follower.join(timeout=2)
        assert not follower.is_alive()
        assert follower_result["run_id"] == coordinator_run_id
        assert rank1.run_id == coordinator_run_id
        expected_rank_results = [
            {"dp_rank": 0, "fpms": rank0_fpms},
            {"dp_rank": 1, "fpms": rank1_fpms},
        ]
        assert coordinator_group.rank_results == expected_rank_results
        assert follower_result["group"].rank_results == expected_rank_results
        assert coordinator_group.stop_requested is False
        assert follower_result["group"].stop_requested is False
    finally:
        rank1.close()
        rank0.close()


@pytest.mark.timeout(10)
@pytest.mark.parametrize(
    ("point_type", "sample_reasons", "expected_error"),
    [
        pytest.param(
            "prefill",
            [],
            instrumented_scheduler_module._BenchPointScheduleMismatch,
            id="generated-prefill",
        ),
        pytest.param("prefill", ["explicit"], RuntimeError, id="explicit-prefill"),
        pytest.param("decode", [], RuntimeError, id="decode"),
    ],
)
def test_benchmark_synchronizer_skips_a_mismatched_prefill_point_on_every_rank(
    point_type, sample_reasons, expected_error
):
    endpoint = f"inproc://benchmark-sync-{uuid.uuid4().hex}"
    synchronizer = instrumented_scheduler_module._BenchmarkSynchronizer
    mismatch = instrumented_scheduler_module._BenchPointScheduleMismatch
    kwargs = dict(dp_size=2, master_ip="unused", port=0, timeout=1, endpoint=endpoint)
    rank0 = synchronizer(dp_rank=0, **kwargs)
    rank1 = synchronizer(dp_rank=1, **kwargs)
    point = BenchmarkPoint(
        point_type=point_type,
        benchmark_id=33,
        total_prefill_tokens=16 if point_type == "prefill" else 0,
        total_kv_read_tokens=64,
        batch_size=2,
        sample_reasons=sample_reasons,
    )
    next_point = replace(point, benchmark_id=34)
    follower_errors = []
    follower_run_ids = []

    def synchronize_follower():
        try:
            rank1.synchronize(point, {"scheduled": 1}, "rank 1 mismatch")
        except (mismatch, RuntimeError) as error:
            follower_errors.append(error)
            if isinstance(error, mismatch):
                follower_run_ids.append(rank1.synchronize(next_point))

    follower = threading.Thread(target=synchronize_follower)
    follower.start()
    try:
        with pytest.raises(expected_error, match="rank 1 mismatch"):
            rank0.synchronize(point, {"scheduled": 2})
        if expected_error is mismatch:
            run_id = rank0.synchronize(next_point)
    finally:
        follower.join(timeout=2)
        rank1.close()
        rank0.close()
    assert not follower.is_alive()
    (error,) = follower_errors
    assert isinstance(error, expected_error)
    assert "rank 1 mismatch" in str(error)
    if expected_error is mismatch:
        assert follower_run_ids == [run_id]


def test_benchmark_synchronizer_negotiates_minimum_capacity_and_grid():
    endpoint = f"inproc://benchmark-sync-{uuid.uuid4().hex}"
    rank0 = instrumented_scheduler_module._BenchmarkSynchronizer(
        dp_rank=0,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=1,
        endpoint=endpoint,
    )
    rank1 = instrumented_scheduler_module._BenchmarkSynchronizer(
        dp_rank=1,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=1,
        endpoint=endpoint,
    )
    rank0_capacity = _benchmark_capacity(
        max_model_len=383_168,
        usable_blocks_without_watermark=23_944,
        usable_blocks_with_watermark=23_940,
    )
    rank1_capacity = _benchmark_capacity(
        max_model_len=351_104,
        max_num_scheduled_tokens=8_192,
        usable_blocks_without_watermark=21_940,
        usable_blocks_with_watermark=21_936,
    )
    follower_result = {}

    def run_follower():
        follower_result["capacity"] = rank1.negotiate_capacity(rank1_capacity)
        rank1.synchronize_grid(
            grid_digest="b" * 64,
            expected_points=1_368,
            missing_phases=[],
        )
        follower_result["grid_synchronized"] = True

    follower = threading.Thread(target=run_follower)
    follower.start()
    try:
        common = rank0.negotiate_capacity(rank0_capacity)
        rank0.synchronize_grid(
            grid_digest="b" * 64,
            expected_points=1_368,
            missing_phases=[],
        )
        follower.join(timeout=2)
        assert not follower.is_alive()
        assert common == follower_result["capacity"]
        assert common.max_model_len == 351_104
        assert common.max_num_scheduled_tokens == 8_192
        assert common.usable_blocks_without_watermark == 21_940
        assert common.usable_blocks_with_watermark == 21_936
        assert follower_result["grid_synchronized"] is True
    finally:
        rank1.close()
        rank0.close()


def test_benchmark_synchronizer_rejects_capacity_invariant_mismatch():
    endpoint = f"inproc://benchmark-sync-{uuid.uuid4().hex}"
    rank0 = instrumented_scheduler_module._BenchmarkSynchronizer(
        dp_rank=0,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=1,
        endpoint=endpoint,
    )
    rank1 = instrumented_scheduler_module._BenchmarkSynchronizer(
        dp_rank=1,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=1,
        endpoint=endpoint,
    )
    follower_error = {}

    def run_follower():
        try:
            rank1.negotiate_capacity(
                _benchmark_capacity(grid_invariants_digest="b" * 64)
            )
        except RuntimeError as error:
            follower_error["error"] = error

    follower = threading.Thread(target=run_follower)
    follower.start()
    try:
        with pytest.raises(RuntimeError, match="grid invariants differ"):
            rank0.negotiate_capacity(_benchmark_capacity())
        follower.join(timeout=2)
        assert not follower.is_alive()
        assert "grid invariants differ" in str(follower_error["error"])
    finally:
        rank1.close()
        rank0.close()


def _synchronizer_pair(timeout: float):
    endpoint = f"inproc://benchmark-sync-{uuid.uuid4().hex}"
    ranks = []
    for dp_rank in (0, 1):
        ranks.append(
            instrumented_scheduler_module._BenchmarkSynchronizer(
                dp_rank=dp_rank,
                dp_size=2,
                master_ip="unused",
                port=0,
                timeout=timeout,
                endpoint=endpoint,
            )
        )
    return ranks


@pytest.mark.parametrize("late_rank", [0, 1])
def test_benchmark_synchronizer_capacity_phase_outlasts_the_protocol_timeout(
    monkeypatch, late_rank
):
    """A rank reports capacity only once its host-local warm-up probe is done,
    so the ranks' reports can be far apart; the capacity phase absorbs that
    skew, whichever rank is the late one, while the protocol timeout the
    later phases run on stays short."""
    Synchronizer = instrumented_scheduler_module._BenchmarkSynchronizer
    monkeypatch.setattr(Synchronizer, "CAPACITY_TIMEOUT_SECONDS", 5)
    rank0, rank1 = _synchronizer_pair(timeout=0.2)
    assert rank0.timeout_seconds == 0.2
    assert rank0.capacity_timeout_seconds == 5.0
    delay = 0.6  # past the protocol timeout, inside the capacity budget
    result = {}

    def run(dp_rank, synchronizer):
        if dp_rank == late_rank:
            time.sleep(delay)
        result[dp_rank] = synchronizer.negotiate_capacity(_benchmark_capacity())

    follower = threading.Thread(target=run, args=(1, rank1))
    follower.start()
    try:
        run(0, rank0)
        follower.join(timeout=5)
        assert not follower.is_alive()
        assert result[0] == result[1] == _benchmark_capacity()
    finally:
        rank1.close()
        rank0.close()


def test_benchmark_synchronizer_capacity_phase_is_still_bounded(monkeypatch):
    """The capacity budget never drops below the protocol timeout, and a rank
    whose peer never reports still fails at the budget instead of hanging."""
    Synchronizer = instrumented_scheduler_module._BenchmarkSynchronizer
    monkeypatch.setattr(Synchronizer, "CAPACITY_TIMEOUT_SECONDS", 0)
    rank0, rank1 = _synchronizer_pair(timeout=0.2)
    try:
        assert rank0.capacity_timeout_seconds == 0.2
        with pytest.raises(TimeoutError, match="attention-DP ranks"):
            rank0.negotiate_capacity(_benchmark_capacity())
        with pytest.raises(TimeoutError, match="capacity_result"):
            rank1.negotiate_capacity(_benchmark_capacity())
    finally:
        rank1.close()
        rank0.close()


def _digest_stub(max_num_running_reqs: int):
    """Populate only the attributes ``_bench_grid_invariants_digest`` reads,
    mirroring the activation-time filtering of the decode capture sizes."""
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_config = BenchmarkConfig()
    stub._bench_vocab_size = 0
    stub.block_size = 16
    stub._bench_hash_block_size = 16
    stub.cache_config = SimpleNamespace(block_size=16, enable_prefix_caching=True)
    stub.max_num_running_reqs = max_num_running_reqs
    stub._bench_prefill_cudagraph_mode = "PIECEWISE"
    stub._bench_decode_cudagraph_mode = "FULL"
    stub._bench_cudagraph_capture_sizes = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    stub._bench_prefill_capture_sizes = list(stub._bench_cudagraph_capture_sizes)
    stub._bench_decode_capture_sizes = [
        size
        for size in stub._bench_cudagraph_capture_sizes
        if size <= max_num_running_reqs
    ]
    return stub


def test_capacity_digest_ignores_request_limit_filtered_capture_sizes():
    """Ranks that differ only in ``max_num_running_reqs`` filter different
    decode capture lists at activation. The invariants digest must hash the
    unfiltered configuration so ``common()`` negotiates the minimum instead
    of rejecting the ranks as structurally different."""
    small = _digest_stub(max_num_running_reqs=128)
    large = _digest_stub(max_num_running_reqs=256)
    assert small._bench_decode_capture_sizes != large._bench_decode_capture_sizes

    small_digest = InstrumentedScheduler._bench_grid_invariants_digest(small)
    large_digest = InstrumentedScheduler._bench_grid_invariants_digest(large)
    assert small_digest == large_digest

    common = instrumented_scheduler_module._BenchmarkCapacityEnvelope.common(
        [
            _benchmark_capacity(
                max_num_running_reqs=128, grid_invariants_digest=small_digest
            ),
            _benchmark_capacity(
                max_num_running_reqs=256, grid_invariants_digest=large_digest
            ),
        ]
    )
    assert common.max_num_running_reqs == 128


def test_capacity_digest_tracks_admission_cap():
    stub = _digest_stub(max_num_running_reqs=128)
    manager = SimpleNamespace(block_size=16)
    stub.kv_cache_manager = SimpleNamespace(
        coordinator=SimpleNamespace(single_type_managers=[manager])
    )
    manager.max_admission_blocks_per_request = 32
    initial_digest = stub._bench_grid_invariants_digest()

    manager.max_admission_blocks_per_request = 64

    assert stub._bench_grid_invariants_digest() != initial_digest


def test_benchmark_synchronizer_rejects_grid_mismatch_before_warmup():
    endpoint = f"inproc://benchmark-sync-{uuid.uuid4().hex}"
    rank0 = instrumented_scheduler_module._BenchmarkSynchronizer(
        dp_rank=0,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=1,
        endpoint=endpoint,
    )
    rank1 = instrumented_scheduler_module._BenchmarkSynchronizer(
        dp_rank=1,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=1,
        endpoint=endpoint,
    )
    follower_error = {}

    def run_follower():
        try:
            rank1.synchronize_grid(
                grid_digest="b" * 64,
                expected_points=1_368,
                missing_phases=[],
            )
        except RuntimeError as error:
            follower_error["error"] = error

    follower = threading.Thread(target=run_follower)
    follower.start()
    try:
        with pytest.raises(RuntimeError, match="grid mismatch"):
            rank0.synchronize_grid(
                grid_digest="a" * 64,
                expected_points=1_368,
                missing_phases=[],
            )
        follower.join(timeout=2)
        assert not follower.is_alive()
        assert "grid mismatch" in str(follower_error["error"])
    finally:
        rank1.close()
        rank0.close()


def test_benchmark_synchronizer_shares_timeout_stop_decision():
    endpoint = f"inproc://benchmark-sync-{uuid.uuid4().hex}"
    rank0 = instrumented_scheduler_module._BenchmarkSynchronizer(
        dp_rank=0,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=1,
        endpoint=endpoint,
    )
    rank1 = instrumented_scheduler_module._BenchmarkSynchronizer(
        dp_rank=1,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=1,
        endpoint=endpoint,
    )
    point = BenchmarkPoint(point_type="decode", benchmark_id=1)
    follower_result = {}

    def run_follower():
        rank1.synchronize(point)
        follower_result["group"] = rank1.collect_result(
            point,
            [{"counter_id": 1, "dp_rank": 1}],
            stop_deadline_monotonic=(
                instrumented_scheduler_module.time.monotonic() - 1
            ),
        )

    follower = threading.Thread(target=run_follower)
    follower.start()
    try:
        rank0.synchronize(point)
        coordinator_group = rank0.collect_result(
            point,
            [{"counter_id": 1, "dp_rank": 0}],
        )
        follower.join(timeout=2)
        assert not follower.is_alive()
        assert coordinator_group.stop_requested is True
        assert follower_result["group"].stop_requested is True
    finally:
        rank1.close()
        rank0.close()


def test_benchmark_synchronizer_coordinates_boundary_and_cleanup():
    endpoint = f"inproc://benchmark-sync-{uuid.uuid4().hex}"
    rank0 = instrumented_scheduler_module._BenchmarkSynchronizer(
        dp_rank=0,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=1,
        endpoint=endpoint,
    )
    rank1 = instrumented_scheduler_module._BenchmarkSynchronizer(
        dp_rank=1,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=1,
        endpoint=endpoint,
    )
    follower_result = {}

    def run_follower():
        follower_result["stop"] = rank1.synchronize_boundary(
            2,
            False,
            stop_deadline_monotonic=(
                instrumented_scheduler_module.time.monotonic() - 1
            ),
        )
        rank1.synchronize_cleanup()
        follower_result["cleaned"] = True

    follower = threading.Thread(target=run_follower)
    follower.start()
    try:
        assert rank0.synchronize_boundary(2, False) is True
        rank0.synchronize_cleanup()
        follower.join(timeout=2)
        assert not follower.is_alive()
        assert follower_result == {"stop": True, "cleaned": True}
        assert rank0._cleanup_complete is True
        assert rank1._cleanup_complete is True
    finally:
        rank1.close()
        rank0.close()


def _stage_pair(timeout=1):
    endpoint = f"inproc://benchmark-sync-{uuid.uuid4().hex}"
    rank0 = instrumented_scheduler_module._BenchmarkSynchronizer(
        dp_rank=0,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=timeout,
        endpoint=endpoint,
    )
    rank1 = instrumented_scheduler_module._BenchmarkSynchronizer(
        dp_rank=1,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=timeout,
        endpoint=endpoint,
    )
    return rank0, rank1


def _round(synchronizer, seq, batch, phase, ok):
    """Run one blocking round on a thread so both ranks can be driven from the test."""
    result = {}

    def run():
        try:
            result["view"] = synchronizer.stage_round(seq, batch, phase, ok)
        except Exception as error:  # noqa: BLE001
            result["error"] = error

    thread = threading.Thread(target=run)
    thread.start()
    return thread, result


def _join(thread, result, timeout=2.0):
    thread.join(timeout=timeout)
    assert not thread.is_alive(), "stage round did not complete"
    if "error" in result:
        raise result["error"]
    return result["view"]


def test_benchmark_synchronizer_stage_round_reports_building_until_every_rank_is_done():
    rank0, rank1 = _stage_pair()
    view_cls = instrumented_scheduler_module._BenchmarkStageRound
    try:
        t0, r0 = _round(rank0, 1, 8, "done", True)
        t1, r1 = _round(rank1, 1, 8, "building", None)
        assert _join(t0, r0) == view_cls(all_done=False, ok=None)
        assert _join(t1, r1) == view_cls(all_done=False, ok=None)
        t0, r0 = _round(rank0, 2, 8, "done", True)
        t1, r1 = _round(rank1, 2, 8, "done", True)
        assert _join(t0, r0) == view_cls(all_done=True, ok=True)
        assert _join(t1, r1) == view_cls(all_done=True, ok=True)
    finally:
        rank1.close()
        rank0.close()


@pytest.mark.parametrize("failing_rank", [0, 1])
def test_benchmark_synchronizer_stage_round_fails_the_group_with_one_rank(failing_rank):
    rank0, rank1 = _stage_pair()
    try:
        t0, r0 = _round(rank0, 1, 16, "done", failing_rank != 0)
        t1, r1 = _round(rank1, 1, 16, "done", failing_rank != 1)
        expected = instrumented_scheduler_module._BenchmarkStageRound(
            all_done=True, ok=False
        )
        assert _join(t0, r0) == expected
        assert _join(t1, r1) == expected
    finally:
        rank1.close()
        rank0.close()


def test_benchmark_synchronizer_stage_round_blocks_the_follower_until_rank0_answers():
    """The follower's round returns only when the group view has arrived: a
    late broadcast delays the follower's step instead of letting it idle
    into the next collective while rank 0 has already moved on."""
    rank0, rank1 = _stage_pair()
    try:
        t1, r1 = _round(rank1, 1, 8, "done", True)
        time.sleep(0.2)
        assert t1.is_alive()  # rank 0 has not run its round yet: still blocked
        t0, r0 = _round(rank0, 1, 8, "done", True)
        view = _join(t1, r1)
        assert view.all_done is True and view.ok is True
        assert _join(t0, r0) == view
    finally:
        rank1.close()
        rank0.close()


def test_benchmark_synchronizer_stage_round_times_out_without_a_peer():
    rank0, rank1 = _stage_pair(timeout=0.05)
    try:
        # The follower alone: rank 0 never runs its round.
        with pytest.raises(TimeoutError):
            rank1.stage_round(1, 8, "done", True)
    finally:
        rank1.close()
        rank0.close()
    rank0, rank1 = _stage_pair(timeout=0.05)
    try:
        # Rank 0 alone: the follower never reports.
        with pytest.raises(TimeoutError):
            rank0.stage_round(1, 8, "done", True)
    finally:
        rank1.close()
        rank0.close()


@pytest.mark.parametrize("field, value", [("seq", 2), ("batch", 4)])
def test_benchmark_synchronizer_stage_round_rejects_a_rank_out_of_lockstep(
    field, value
):
    """A follower at another round or another rung is not waited for: the
    ranks have lost lockstep and the group aborts instead of hanging."""
    rank0, rank1 = _stage_pair()
    try:
        follower = {"seq": 1, "batch": 8}
        follower[field] = value
        t1, r1 = _round(rank1, follower["seq"], follower["batch"], "done", True)
        with pytest.raises(RuntimeError, match="not in lockstep"):
            rank0.stage_round(1, 8, "done", True)
        with pytest.raises(RuntimeError):
            _join(t1, r1)
    finally:
        rank1.close()
        rank0.close()


@pytest.mark.parametrize(
    "bad",
    [
        {"all_done": True, "ok": None},
        {"all_done": False, "ok": True},
        {"all_done": "yes", "ok": None},
        {"seq": 2, "all_done": True, "ok": True},
    ],
)
def test_benchmark_synchronizer_stage_round_follower_rejects_an_invalid_result(bad):
    """A malformed ``stage_round_result`` from rank 0 is a protocol error for
    the follower, never a hang: drive the follower directly so a raw reply
    can be substituted for rank 0's real one."""
    rank0, rank1 = _stage_pair()
    try:
        t1, r1 = _round(rank1, 1, 8, "done", True)
        ident, _ = rank0._read_router(0)
        rank0._send_to_all(
            {1: ident},
            {"type": "stage_round_result", "benchmark_id": 0, "seq": 1, **bad},
        )
        with pytest.raises(
            RuntimeError, match="invalid attention-DP warm-up stage round result"
        ):
            _join(t1, r1)
    finally:
        rank1.close()
        rank0.close()


@pytest.mark.parametrize(
    "bad",
    [
        {"phase": "done", "ok": None},
        {"phase": "building", "ok": True},
        {"dp_rank": 5},
    ],
)
def test_benchmark_synchronizer_stage_round_rank0_rejects_a_malformed_status(bad):
    """A malformed raw ``stage_round`` status is rejected by rank 0 like any
    other protocol violation, and the follower is notified instead of being
    left to time out."""
    rank0, rank1 = _stage_pair()
    try:
        rank1._socket.send_json(
            {
                "type": "stage_round",
                "benchmark_id": 0,
                "dp_rank": 1,
                "seq": 1,
                "batch": 8,
                "phase": "done",
                "ok": True,
                **bad,
            }
        )
        with pytest.raises(
            RuntimeError, match="invalid attention-DP warm-up stage status"
        ):
            rank0.stage_round(1, 8, "done", True)
        assert rank1._socket.poll(500)
        reply = rank1._socket.recv_json()
        assert reply["type"] == "error"
    finally:
        rank1.close()
        rank0.close()


def test_benchmark_synchronizer_stage_round_rejects_an_invalid_phase():
    rank0, rank1 = _stage_pair()
    try:
        with pytest.raises(
            ValueError, match="invalid attention-DP warm-up stage phase"
        ):
            rank0.stage_round(1, 8, "parked", None)
        with pytest.raises(ValueError, match="with outcome"):
            rank0.stage_round(1, 8, "done", None)
        with pytest.raises(ValueError, match="with outcome"):
            rank0.stage_round(1, 8, "building", True)
    finally:
        rank1.close()
        rank0.close()


def test_benchmark_synchronizer_close_flushes_after_cleanup():
    synchronizer = instrumented_scheduler_module._BenchmarkSynchronizer.__new__(
        instrumented_scheduler_module._BenchmarkSynchronizer
    )
    synchronizer._socket = MagicMock()
    synchronizer._timeout_ms = 1_000
    synchronizer._cleanup_complete = False
    synchronizer._flush_on_close = False

    synchronizer.close()
    synchronizer._socket.close.assert_called_once_with(linger=0)

    synchronizer._socket.close.reset_mock()
    synchronizer._cleanup_complete = True
    synchronizer.close()
    synchronizer._socket.close.assert_called_once_with(linger=2_000)


def test_benchmark_synchronizer_commits_before_fast_rank_advances():
    endpoint = f"inproc://benchmark-sync-{uuid.uuid4().hex}"
    synchronizers = [
        instrumented_scheduler_module._BenchmarkSynchronizer(
            dp_rank=rank,
            dp_size=3,
            master_ip="unused",
            port=0,
            timeout=1,
            endpoint=endpoint,
        )
        for rank in range(3)
    ]
    rank0, rank1, rank2 = synchronizers
    point = BenchmarkPoint(point_type="decode", benchmark_id=1)
    original_rank2_recv = rank2._recv_follower

    def delay_rank2_group_ack(deadline, benchmark_id, expected_type):
        reply = original_rank2_recv(deadline, benchmark_id, expected_type)
        if expected_type == "group":
            instrumented_scheduler_module.time.sleep(0.05)
        return reply

    rank2._recv_follower = delay_rank2_group_ack
    follower_errors = []

    def run_follower(synchronizer, rank):
        try:
            synchronizer.synchronize(point)
            synchronizer.collect_result(
                point,
                [{"counter_id": 1, "dp_rank": rank}],
            )
            assert synchronizer.synchronize_boundary(2, False) is False
            synchronizer.synchronize_cleanup()
        except Exception as error:  # pragma: no cover - asserted below
            follower_errors.append(error)

    followers = [
        threading.Thread(target=run_follower, args=(rank1, 1)),
        threading.Thread(target=run_follower, args=(rank2, 2)),
    ]
    for follower in followers:
        follower.start()
    try:
        rank0.synchronize(point)
        rank0.collect_result(point, [{"counter_id": 1, "dp_rank": 0}])
        assert rank0.synchronize_boundary(2, False) is False
        rank0.synchronize_cleanup()
        for follower in followers:
            follower.join(timeout=2)
            assert not follower.is_alive()
        assert follower_errors == []
    finally:
        for synchronizer in reversed(synchronizers):
            synchronizer.close()


def test_benchmark_synchronizer_rejects_different_points():
    endpoint = f"inproc://benchmark-sync-{uuid.uuid4().hex}"
    rank0 = instrumented_scheduler_module._BenchmarkSynchronizer(
        dp_rank=0,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=1,
        endpoint=endpoint,
    )
    rank1 = instrumented_scheduler_module._BenchmarkSynchronizer(
        dp_rank=1,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=1,
        endpoint=endpoint,
    )
    coordinator_point = BenchmarkPoint(point_type="prefill", benchmark_id=1)
    follower_point = BenchmarkPoint(
        point_type="prefill", benchmark_id=1, total_kv_read_tokens=16
    )
    follower_error = {}

    def synchronize_follower():
        try:
            rank1.synchronize(follower_point)
        except RuntimeError as error:
            follower_error["error"] = error

    follower = threading.Thread(target=synchronize_follower)
    follower.start()
    try:
        with pytest.raises(RuntimeError, match="point mismatch"):
            rank0.synchronize(coordinator_point)
        follower.join(timeout=2)
        assert not follower.is_alive()
        assert "point mismatch" in str(follower_error["error"])
    finally:
        rank1.close()
        rank0.close()


def test_benchmark_synchronizer_propagates_rank_abort():
    endpoint = f"inproc://benchmark-sync-{uuid.uuid4().hex}"
    rank0 = instrumented_scheduler_module._BenchmarkSynchronizer(
        dp_rank=0,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=1,
        endpoint=endpoint,
    )
    rank1 = instrumented_scheduler_module._BenchmarkSynchronizer(
        dp_rank=1,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=1,
        endpoint=endpoint,
    )
    point = BenchmarkPoint(point_type="decode", benchmark_id=1)

    def abort_follower():
        rank1.synchronize(point)
        rank1.abort("decode[0]: output update failed")

    follower = threading.Thread(target=abort_follower)
    follower.start()
    try:
        rank0.synchronize(point)
        with pytest.raises(RuntimeError, match=r"rank 1 aborted.*decode\[0\]"):
            rank0.collect_result(point, [{"counter_id": 1, "dp_rank": 0}])
        follower.join(timeout=2)
        assert not follower.is_alive()
    finally:
        rank1.close()
        rank0.close()


def test_benchmark_synchronizer_does_not_release_stale_ready_rank():
    endpoint = f"inproc://benchmark-sync-{uuid.uuid4().hex}"
    rank0 = instrumented_scheduler_module._BenchmarkSynchronizer(
        dp_rank=0,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=0.05,
        endpoint=endpoint,
    )
    rank1 = instrumented_scheduler_module._BenchmarkSynchronizer(
        dp_rank=1,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=0.05,
        endpoint=endpoint,
    )
    point = BenchmarkPoint(point_type="decode", benchmark_id=1)
    try:
        with pytest.raises(TimeoutError, match="prepare"):
            rank1.synchronize(point)
        rank1.close()

        with pytest.raises((TimeoutError, instrumented_scheduler_module.zmq.ZMQError)):
            rank0.synchronize(point)
    finally:
        rank1.close()
        rank0.close()


def test_benchmark_synchronizer_gives_armed_rank_time_to_receive_go():
    endpoint = f"inproc://benchmark-sync-{uuid.uuid4().hex}"
    rank0 = instrumented_scheduler_module._BenchmarkSynchronizer(
        dp_rank=0,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=0.05,
        endpoint=endpoint,
    )
    rank1 = instrumented_scheduler_module._BenchmarkSynchronizer(
        dp_rank=1,
        dp_size=2,
        master_ip="unused",
        port=0,
        timeout=0.05,
        endpoint=endpoint,
    )
    point = BenchmarkPoint(point_type="decode", benchmark_id=1)
    original_coordinate_phase = rank0._coordinate_phase

    def delayed_coordinate_phase(*args, **kwargs):
        original_coordinate_phase(*args, **kwargs)
        if kwargs["expected_type"] == "armed":
            instrumented_scheduler_module.time.sleep(0.075)

    rank0._coordinate_phase = delayed_coordinate_phase
    follower_result = {}

    def synchronize_follower():
        follower_result["run_id"] = rank1.synchronize(point)

    follower = threading.Thread(target=synchronize_follower)
    follower.start()
    try:
        coordinator_run_id = rank0.synchronize(point)
        follower.join(timeout=2)
        assert not follower.is_alive()
        assert follower_result["run_id"] == coordinator_run_id
    finally:
        rank1.close()
        rank0.close()


def test_fpm_publisher_drops_benchmark_metrics_until_resumed():
    """Keep benchmark frames out of the publisher until live serving resumes."""
    publisher = instrumented_scheduler_module._FpmPublisherThread.__new__(
        instrumented_scheduler_module._FpmPublisherThread
    )
    publisher._running = True
    publisher._publishing = threading.Event()
    publisher._heartbeat_lock = threading.Lock()
    publisher._heartbeat_state = (
        instrumented_scheduler_module.QueuedRequestMetrics(),
        False,
    )
    publisher._queue = instrumented_scheduler_module.queue.Queue()
    metrics = instrumented_scheduler_module.ForwardPassMetrics()

    publisher.publish(metrics)
    assert publisher._queue.empty()

    publisher.resume()
    publisher.publish(metrics)
    assert publisher._queue.get_nowait() is metrics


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
    publisher = publisher_cls(
        "tcp://127.0.0.1:*", worker_id="w", dp_rank=0, start_paused=True
    )
    sub = None
    try:
        sub = zmq.Context.instance().socket(zmq.SUB)
        sub.setsockopt(zmq.SUBSCRIBE, b"")
        sub.connect(publisher.endpoint)
        publisher.resume()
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
    publisher._publishing = threading.Event()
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
    publisher.resume()

    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub.waiting = deque()
    stub.kv_holding_waiting = deque()
    stub.running = []
    stub.requests = {}
    stub.finished_req_ids = set()
    stub.connector = None
    stub.ec_connector = None
    stub._bench_active = False
    stub._bench_phase = _BenchPhase.IDLE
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


def test_benchmark_requests_never_reach_live_heartbeats(
    heartbeat_scheduler, monkeypatch
):
    """Synthetic batches neither publish frames nor poison resumed activity."""
    stub, _, heartbeat = heartbeat_scheduler
    stub._bench_active = True
    stub._bench_active_warmup = None
    stub._bench_eager_warmup = None
    stub._bench_synchronize_output = lambda _: None
    stub._bench_should_record_scheduled = lambda _: False
    stub._publish_or_record_metrics = MagicMock()
    stub.waiting.append(_make_request(RequestStatus.WAITING, num_tokens=4096))
    stub._publisher._publishing.clear()
    output = stub.schedule()
    stub.update_from_output(output, object())
    stub.finish_requests(["r0"], RequestStatus.FINISHED_ABORTED)
    assert stub._publisher._queue.empty()
    assert not stub._inflight_outputs

    # Exercise the real paused loop without burning a wall-clock interval.
    def remain_paused(timeout):
        stub._publisher._running = False
        return False

    with monkeypatch.context() as patch:
        patch.setattr(stub._publisher._publishing, "wait", remain_paused)
        assert heartbeat() == []
    stub._publisher._running = True
    stub._bench_active = False
    stub._publisher.resume()
    assert heartbeat()[-1].is_idle()


def test_benchmark_fpm_uses_benchmark_id_and_is_not_published():
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_active = True
    stub._bench_current_point = BenchmarkPoint(point_type="decode", benchmark_id=7)
    stub._bench_current_fpms = []
    stub._publisher = MagicMock()
    metrics = instrumented_scheduler_module.ForwardPassMetrics(
        dp_rank=1,
        scheduled_requests=instrumented_scheduler_module.ScheduledRequestMetrics(
            num_decode_requests=2,
            sum_decode_kv_tokens=128,
        ),
    )

    InstrumentedScheduler._publish_or_record_metrics(stub, metrics)

    assert stub._bench_current_fpms[0]["counter_id"] == 7
    assert stub._bench_current_fpms[0]["dp_rank"] == 1
    stub._publisher.publish.assert_not_called()


def test_live_fpm_publishing_resumes_with_publisher_owned_counter():
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_active = False
    stub._publisher = MagicMock()
    metrics = instrumented_scheduler_module.ForwardPassMetrics(counter_id=0)

    InstrumentedScheduler._publish_or_record_metrics(stub, metrics)

    stub._publisher.publish.assert_called_once_with(metrics)


def test_benchmark_output_summary_must_match_point_before_go():
    point = BenchmarkPoint(
        point_type="decode",
        benchmark_id=3,
        total_kv_read_tokens=128,
        batch_size=2,
    )
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    # The synchronized output is the admission step, which runs one token
    # short per request (the steady step reads the full 128 afterwards).
    stub._bench_admission_kv_tokens = 126
    matching = {
        "total_num_scheduled_tokens": 2,
        "num_prefill_requests": 0,
        "sum_prefill_tokens": 0,
        "sum_prefill_kv_tokens": 0,
        "num_decode_requests": 2,
        "sum_decode_kv_tokens": 126,
    }

    assert (
        InstrumentedScheduler._bench_output_validation_error(stub, point, matching)
        is None
    )

    mismatched = dict(matching, num_decode_requests=1)
    error = InstrumentedScheduler._bench_output_validation_error(
        stub, point, mismatched
    )
    assert "benchmark_id=3 SchedulerOutput does not match" in error

    full_context = dict(matching, sum_decode_kv_tokens=128)
    error = InstrumentedScheduler._bench_output_validation_error(
        stub, point, full_context
    )
    assert error is not None, "the admission step must run one token short"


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
# kv_connector_metadata population on benchmark-built SchedulerOutputs
# ---------------------------------------------------------------------------
#
# When a KV connector is configured (e.g. NixlConnector for disagg),
# vLLM's worker-side ``_get_kv_connector_output`` asserts
# ``scheduler_output.kv_connector_metadata is not None`` before calling
# ``bind_connector_metadata``. The parent ``Scheduler.schedule()``
# satisfies that contract by calling ``connector.build_connector_meta(...)``
# on every SchedulerOutput it produces.
#
# ``InstrumentedScheduler`` builds two SchedulerOutputs from scratch
# during ``DYN_BENCHMARK_MODE=decode``:
#
#   1. The synthetic decode batch in ``_bench_inject_fake_decode``.
#   2. The empty drain frame in ``schedule()`` between decode points.
#
# Both must mirror the parent's connector hook or EngineCore dies with
# ``AssertionError`` on the first iteration of the decode sweep.
# (Repro: launching a vLLM disagg decode worker with
# ``--kv-transfer-config '{"kv_connector":"NixlConnector",...}'`` and
# ``DYN_BENCHMARK_MODE=decode`` -- assertion fires before the worker
# can register and the planner never receives ``get_perf_metrics``.)


def _make_decode_sweep_stub(connector, ec_connector=None):
    """Build the minimal stub needed to drive ``schedule()`` into the
    DECODE_SWEEP empty-frame branch without spinning up the parent
    scheduler's vLLM-side state.
    """
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_active = True
    stub._bench_phase = _BenchPhase.DECODE_SWEEP
    stub._bench_active_req_ids = {"__bench_0"}
    stub.kv_cache_manager = MagicMock()
    stub.kv_cache_manager.num_kv_cache_groups = 1
    stub.finished_req_ids = set()
    stub.connector = connector
    stub.ec_connector = ec_connector
    stub._update_after_schedule = MagicMock()
    # Force the empty-frame branch: ``_bench_step`` returns None, drain
    # path is selected because there are active req IDs.
    stub._bench_step = MagicMock(return_value=None)
    # Defensive: if the empty-frame branch isn't taken the test would
    # otherwise fall through to ``_schedule_and_record_time`` which
    # touches real parent state.
    stub._schedule_and_record_time = MagicMock(
        side_effect=AssertionError("empty-frame branch should have returned")
    )
    return stub


def test_decode_sweep_empty_frame_attaches_kv_connector_metadata():
    """Parent's ``build_connector_meta`` must be called on the empty drain
    frame; metadata is then attached to the returned SchedulerOutput.
    """
    sentinel = object()
    connector = MagicMock()
    connector.build_connector_meta = MagicMock(return_value=sentinel)

    stub = _make_decode_sweep_stub(connector=connector)
    out = InstrumentedScheduler.schedule(stub)

    assert out.kv_connector_metadata is sentinel
    connector.build_connector_meta.assert_called_once_with(out)
    # ec_connector is None on the stub; the ec field stays untouched.
    assert out.ec_connector_metadata is None


def test_decode_sweep_empty_frame_attaches_ec_connector_metadata_when_set():
    kv_meta = object()
    ec_meta = object()
    connector = MagicMock()
    connector.build_connector_meta = MagicMock(return_value=kv_meta)
    ec_connector = MagicMock()
    ec_connector.build_connector_meta = MagicMock(return_value=ec_meta)

    stub = _make_decode_sweep_stub(connector=connector, ec_connector=ec_connector)
    out = InstrumentedScheduler.schedule(stub)

    assert out.kv_connector_metadata is kv_meta
    assert out.ec_connector_metadata is ec_meta
    connector.build_connector_meta.assert_called_once_with(out)
    ec_connector.build_connector_meta.assert_called_once_with(out)


def test_decode_sweep_empty_frame_no_connector_leaves_metadata_none():
    """No connector configured (aggregated worker without
    --kv-transfer-config): the empty frame is returned with both
    metadata fields still None -- exercising the ``getattr(..., None)``
    guard in the fix.
    """
    stub = _make_decode_sweep_stub(connector=None)
    out = InstrumentedScheduler.schedule(stub)

    assert out.kv_connector_metadata is None
    assert out.ec_connector_metadata is None


# ---------------------------------------------------------------------------
# Prompt padding in _bench_inject_fake_decode (batch>1 OOB regression)
# ---------------------------------------------------------------------------
#
# vLLM's worker (gpu_model_runner._update_states_after_model_execute) writes
# a ``-1`` placeholder into ``token_ids_cpu[req_idx, num_tokens_no_spec]``
# after every async-scheduling sample, where ``num_tokens_no_spec`` equals
# the request's prompt length. If the synthetic decode prompt is exactly
# ``ctx_len`` long, the placeholder lands at position ``ctx_len`` -- the
# exact slot the next decode iteration's request reads as its input token
# when the InputBatch slot gets reused. The embedding lookup OOBs because
# -1 is out of vocab.
#
# Padding the synthetic prompt by +1 keeps the placeholder write at
# ``ctx_len + 1`` (out of the read range) and leaves position ``ctx_len``
# as a valid token id (0).


def test_bench_inject_fake_decode_pads_prompt_for_async_placeholder():
    """The injected NewRequestData must carry ``ctx_len + 1`` prompt tokens
    (not ``ctx_len``) and ``num_computed_tokens == ctx_len`` so the worker
    reads input at position ``ctx_len`` from a guaranteed-zero prompt slot.

    Bypasses ``Request`` construction by short-circuiting allocate_slots
    on the first iteration -- the function still builds and returns the
    SchedulerOutput when the batch was empty due to KV exhaustion.
    """
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_seq = 0
    stub._bench_active_req_ids = set()
    stub.requests = {}
    stub.running = []
    stub.finished_req_ids = set()
    stub._bench_block_hasher = None
    stub.kv_cache_manager = MagicMock()
    stub.kv_cache_manager.num_kv_cache_groups = 1
    stub.kv_cache_manager.take_new_block_ids = MagicMock(return_value=None)
    stub.connector = None
    stub.ec_connector = None

    captured_num_new_tokens: list[int] = []

    def _allocate_slots(req, num_new_tokens, **kwargs):
        captured_num_new_tokens.append(num_new_tokens)
        return None  # short-circuit the loop body before NewRequestData append

    stub.kv_cache_manager.allocate_slots = _allocate_slots

    InstrumentedScheduler._bench_inject_fake_decode(stub, context_lengths=[16])

    # Critical regression assertion: the +1 padding is applied.
    assert captured_num_new_tokens == [17], (
        f"Expected allocate_slots(req, ctx_len + 1 = 17, ...) to leave room "
        f"for the async-scheduler placeholder write at position ctx_len. "
        f"Got num_new_tokens={captured_num_new_tokens}."
    )


# ---------------------------------------------------------------------------
# Decode-grid sizing must account for the +1-padded allocation
# ---------------------------------------------------------------------------
#
# ``_bench_inject_fake_decode`` allocates ``ctx_len + 1`` tokens per request
# (rounded UP to the next block boundary by the KV cache manager). If
# ``_bench_generate_decode_grid`` keeps sizing ``max_batch`` from a raw
# ``ctx_len`` token count it will under-count blocks per request and the
# allocator will silently truncate the batch on boundary points
# (``KV exhausted at ctx_len=...``). The benchmark would then record the
# point under the wrong (over-stated) batch size.


def _grid_stub_with_kv_capacity(num_gpu_blocks: int, block_size: int):
    """Bypass ``__init__`` and populate only the attributes
    ``_bench_generate_decode_grid`` reads."""
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_grid = []
    stub._bench_config = BenchmarkConfig()
    stub.cache_config = SimpleNamespace(
        num_gpu_blocks=num_gpu_blocks,
        enable_prefix_caching=True,
    )
    stub.block_size = block_size
    stub.max_model_len = 256
    stub.max_num_scheduled_tokens = 10_000
    # Generous so the KV cap (not max_num_running_reqs) drives the boundary.
    stub.max_num_running_reqs = 10_000
    stub._bench_decode_capture_sizes = [8]
    stub._bench_decode_cudagraph_mode = "FULL"
    stub._bench_feasible_max_decode_batch_size = 0
    return stub


def test_decode_grid_sizes_max_batch_from_padded_allocation():
    """Each emitted decode point's ``batch_size`` must be feasible at the
    actual per-request allocation size of
    ``ceil((ctx_len + 1) / block_size)`` blocks. A regression that sized
    the cap from raw ``ctx_len`` would emit batches that the allocator
    truncates -- e.g. ctx_len=block_size yields 2 blocks/req, but the
    old code would advertise ``num_gpu_blocks // 1`` requests.
    """
    block_size = 16
    num_gpu_blocks = 64
    stub = _grid_stub_with_kv_capacity(num_gpu_blocks, block_size)

    InstrumentedScheduler._bench_generate_decode_grid(stub)

    assert len(stub._bench_grid) > 0, "decode grid should produce points"
    for point in stub._bench_grid:
        assert InstrumentedScheduler._bench_decode_point_feasible(
            stub, point.batch_size, point.total_kv_read_tokens
        ), (
            f"point total_kv={point.total_kv_read_tokens} "
            f"batch_size={point.batch_size} exceeds live KV capacity"
        )
    assert stub._bench_feasible_max_decode_batch_size == num_gpu_blocks - 1
    batch_sizes = {point.batch_size for point in stub._bench_grid}
    assert {8, 9, 16, 32, num_gpu_blocks - 1}.issubset(batch_sizes)


def test_decode_grid_first_ctx_yields_block_aligned_capacity():
    """At ``ctx_len == block_size`` the per-request allocation is exactly
    2 blocks (16 prompt + 1 placeholder = 17 tokens, rounded up). The
    grid's largest batch for this ctx must respect that.
    """
    block_size = 16
    num_gpu_blocks = 100
    stub = _grid_stub_with_kv_capacity(num_gpu_blocks, block_size)

    # One of the 100 blocks is the null sentinel, leaving 99 // 2 == 49.
    assert InstrumentedScheduler._bench_decode_point_feasible(stub, 49, 49 * block_size)
    assert not InstrumentedScheduler._bench_decode_point_feasible(
        stub, 50, 50 * block_size
    )


def test_decode_grid_reserves_padding_and_sample_under_model_length():
    """The fake request adds one prompt-padding token and samples one token."""
    stub = _grid_stub_with_kv_capacity(num_gpu_blocks=64, block_size=16)
    stub.max_model_len = 8

    assert InstrumentedScheduler._bench_decode_point_feasible(stub, 1, 6)
    assert not InstrumentedScheduler._bench_decode_point_feasible(stub, 1, 7)
    assert InstrumentedScheduler._bench_max_decode_kv_read_tokens(stub, 1) == 6


def test_decode_grid_accounts_for_all_hybrid_kv_cache_groups():
    """Every KV-cache group allocates from the same physical block pool."""
    block_size = 16
    stub = _grid_stub_with_kv_capacity(num_gpu_blocks=100, block_size=block_size)
    stub.kv_cache_manager = SimpleNamespace(
        coordinator=SimpleNamespace(
            single_type_managers=[
                SimpleNamespace(block_size=16),
                SimpleNamespace(block_size=32),
            ]
        )
    )

    # A 17-token allocation uses 2 + 1 blocks across the two groups.
    assert InstrumentedScheduler._bench_decode_point_feasible(stub, 33, 33 * block_size)
    assert not InstrumentedScheduler._bench_decode_point_feasible(
        stub, 34, 34 * block_size
    )


def test_decode_block_footprint_excludes_cross_attention_groups():
    stub = _grid_stub_with_kv_capacity(num_gpu_blocks=100, block_size=16)
    cross_attention_manager = object.__new__(
        instrumented_scheduler_module.CrossAttentionManager
    )
    cross_attention_manager.block_size = 16
    stub.kv_cache_manager = SimpleNamespace(
        coordinator=SimpleNamespace(
            single_type_managers=[
                SimpleNamespace(block_size=16),
                cross_attention_manager,
            ]
        )
    )

    # The 17 decoder tokens consume two self-attention blocks and zero
    # cross-attention blocks because the synthetic request has no encoder input.
    assert InstrumentedScheduler._bench_blocks_per_req(stub, 17) == 2


def test_decode_grid_leaves_kv_cache_watermark_free():
    block_size = 16
    stub = _grid_stub_with_kv_capacity(num_gpu_blocks=100, block_size=block_size)
    stub.kv_cache_manager = SimpleNamespace(watermark_blocks=3)

    # 100 total - 1 null - 3 watermark leaves 96 blocks, or 48 requests.
    assert InstrumentedScheduler._bench_decode_point_feasible(stub, 48, 48 * block_size)
    assert not InstrumentedScheduler._bench_decode_point_feasible(
        stub, 49, 49 * block_size
    )


def test_decode_grid_uses_live_free_block_count_after_manager_reservations():
    block_size = 16
    stub = _grid_stub_with_kv_capacity(num_gpu_blocks=100, block_size=block_size)
    stub.kv_cache_manager = SimpleNamespace(
        watermark_blocks=3,
        block_pool=SimpleNamespace(get_num_free_blocks=lambda: 90),
    )

    # The pool has already removed null/sink reservations: (90 - 3) // 2.
    assert InstrumentedScheduler._bench_decode_point_feasible(stub, 43, 43 * block_size)
    assert not InstrumentedScheduler._bench_decode_point_feasible(
        stub, 44, 44 * block_size
    )


def test_decode_grid_uses_common_attention_dp_capacity():
    # Regression for a DEP4 GLM-5.2 run where vLLM auto-fit two ranks to
    # 5,987 blocks / 383,168 tokens and two ranks to 5,486 blocks / 351,104
    # tokens. Independent grids had the same count but diverged at point 20:
    # 383,103 versus 351,039 total KV-read tokens.
    larger_rank = _grid_stub_with_kv_capacity(num_gpu_blocks=5_987, block_size=64)
    smaller_rank = _grid_stub_with_kv_capacity(num_gpu_blocks=5_486, block_size=64)
    larger_rank.max_model_len = 383_168
    smaller_rank.max_model_len = 351_104
    capture_sizes = [
        1,
        2,
        4,
        *range(8, 257, 8),
        *range(272, 513, 16),
    ]
    for stub in (larger_rank, smaller_rank):
        stub.max_num_scheduled_tokens = 8_192
        stub.max_num_running_reqs = 1_024
        stub._bench_decode_capture_sizes = capture_sizes
    common = _benchmark_capacity(
        max_model_len=351_104,
        max_num_scheduled_tokens=8_192,
        max_num_running_reqs=1_024,
        usable_blocks_without_watermark=5_485,
        usable_blocks_with_watermark=5_485,
    )
    larger_rank._bench_negotiated_capacity = common
    smaller_rank._bench_negotiated_capacity = common

    InstrumentedScheduler._bench_generate_decode_grid(larger_rank)
    InstrumentedScheduler._bench_generate_decode_grid(smaller_rank)

    larger_grid = [point.__dict__ for point in larger_rank._bench_grid]
    smaller_grid = [point.__dict__ for point in smaller_rank._bench_grid]
    assert larger_grid == smaller_grid
    # Steady-coordinate normalization merges each batch's sub-2B presets into
    # one point, so batch=1 keeps 19 ladder entries and its feasibility
    # boundary sits at index 18.
    assert len(larger_grid) == 1_266
    assert larger_rank._bench_grid[18].total_kv_read_tokens == 351_039

    # The common grid must remain feasible under each rank's original local
    # capacity when the conservative shared envelope is removed.
    for stub in (larger_rank, smaller_rank):
        stub._bench_negotiated_capacity = None
        assert all(
            InstrumentedScheduler._bench_decode_point_feasible(
                stub, point.batch_size, point.total_kv_read_tokens
            )
            for point in stub._bench_grid
        )


@pytest.mark.parametrize(
    ("mode", "prefill_points", "decode_points", "expected_missing_phases"),
    [
        ("prefill", 0, 0, ["prefill"]),
        ("decode", 0, 0, ["decode"]),
        ("agg", 0, 0, ["prefill", "decode"]),
        ("agg", 1, 0, ["decode"]),
        ("agg", 0, 1, ["prefill"]),
        ("agg", 1, 1, []),
    ],
)
def test_benchmark_grid_tracks_each_requested_empty_phase(
    mode, prefill_points, decode_points, expected_missing_phases
):
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_config = BenchmarkConfig(mode=mode)
    stub._bench_explicit_points = None
    stub._bench_grid = deque()
    stub._bench_grid_built = False
    stub._bench_missing_phases = []
    _install_test_capacity_preflight(stub)

    def generate_prefill_grid():
        stub._bench_grid.extend(
            BenchmarkPoint(point_type="prefill") for _ in range(prefill_points)
        )

    def generate_decode_grid():
        stub._bench_grid.extend(
            BenchmarkPoint(point_type="decode") for _ in range(decode_points)
        )

    stub._bench_generate_prefill_grid = generate_prefill_grid
    stub._bench_generate_decode_grid = generate_decode_grid

    InstrumentedScheduler._bench_build_grid(stub)

    assert stub._bench_expected_points == prefill_points + decode_points
    assert stub._bench_missing_phases == expected_missing_phases


def test_benchmark_grid_has_no_point_cap():
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_config = BenchmarkConfig(mode="prefill")
    stub._bench_explicit_points = None
    stub._bench_grid = deque()
    stub._bench_grid_built = False
    stub._bench_missing_phases = []
    stub._bench_grid_error = None
    _install_test_capacity_preflight(stub)

    def generate_prefill_grid():
        stub._bench_grid.extend(
            BenchmarkPoint(point_type="prefill", total_prefill_tokens=index)
            for index in range(1, 4098)
        )

    stub._bench_generate_prefill_grid = generate_prefill_grid

    InstrumentedScheduler._bench_build_grid(stub)

    assert stub._bench_expected_points == 4097
    real_points = [
        point
        for point in stub._bench_grid
        if EAGER_WARMUP_REASON not in point.sample_reasons
    ]
    assert len(real_points) == 4097
    assert [point.benchmark_id for point in real_points] == list(range(1, 4098))
    assert stub._bench_grid_error is None


def test_benchmark_grid_assigns_stable_contiguous_ids_and_digest():
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_config = BenchmarkConfig(mode="prefill")
    stub._bench_explicit_points = None
    stub._bench_grid = deque()
    stub._bench_grid_built = False
    stub._bench_missing_phases = []
    stub._bench_grid_error = None
    _install_test_capacity_preflight(stub)

    def generate_prefill_grid():
        stub._bench_grid.extend(
            [
                BenchmarkPoint(point_type="prefill", total_prefill_tokens=8),
                BenchmarkPoint(point_type="prefill", total_prefill_tokens=16),
            ]
        )

    stub._bench_generate_prefill_grid = generate_prefill_grid

    InstrumentedScheduler._bench_build_grid(stub)

    real_points = [
        point
        for point in stub._bench_grid
        if EAGER_WARMUP_REASON not in point.sample_reasons
    ]
    warmup_points = [
        point
        for point in stub._bench_grid
        if EAGER_WARMUP_REASON in point.sample_reasons
    ]
    # Real points own the contiguous 1..N range (native-artifact contract);
    # discarded eager-warmup replicas take IDs after the real range even
    # though they execute first.
    assert [point.benchmark_id for point in real_points] == [1, 2]
    assert [point.benchmark_id for point in warmup_points] == [3, 4]
    assert len(stub._bench_grid_digest) == 64


def _explicit_grid_stub(mode="agg", points=None):
    stub = _grid_stub_with_kv_capacity(num_gpu_blocks=64, block_size=8)
    stub._bench_config = BenchmarkConfig(mode=mode)
    stub._bench_grid = deque()
    stub._bench_grid_built = False
    stub._bench_missing_phases = []
    stub._bench_hash_block_size = 8
    stub._bench_prefill_capture_sizes = [8, 16]
    stub._bench_prefill_cudagraph_mode = "PIECEWISE"
    stub.num_lookahead_tokens = 0
    stub.num_spec_tokens = 0
    stub._bench_skipped_points = []
    stub._bench_explicit_points = BenchmarkPoints.model_validate(
        points
        or {
            "schema_version": 1,
            "prefill": [
                {
                    "total_prefill_tokens": 8,
                    "total_kv_read_tokens": 0,
                    "batch_size": 1,
                }
            ],
            "decode": [{"total_kv_read_tokens": 16, "batch_size": 1}],
        }
    )
    _install_test_capacity_preflight(stub)
    return stub


@pytest.mark.parametrize(
    ("mode", "expected_points"),
    [
        ("prefill", [("prefill", 8, 0, 1)]),
        ("decode", [("decode", 0, 16, 1)]),
        ("agg", [("prefill", 8, 0, 1), ("decode", 0, 16, 1)]),
    ],
)
def test_explicit_points_replace_generated_grid(mode, expected_points):
    stub = _explicit_grid_stub(mode)

    InstrumentedScheduler._bench_build_grid(stub)

    assert [
        (
            point.point_type,
            point.total_prefill_tokens,
            point.total_kv_read_tokens,
            point.batch_size,
        )
        for point in stub._bench_grid
    ] == expected_points
    assert [point.benchmark_id for point in stub._bench_grid] == list(
        range(1, len(expected_points) + 1)
    )
    assert all("explicit" in point.sample_reasons for point in stub._bench_grid)


def test_empty_explicit_points_are_a_noop():
    stub = _explicit_grid_stub(
        "agg",
        {"schema_version": 1, "prefill": [], "decode": []},
    )

    InstrumentedScheduler._bench_build_grid(stub)

    assert list(stub._bench_grid) == []
    assert stub._bench_expected_points == 0
    assert stub._bench_missing_phases == []


def test_explicit_infeasible_point_reports_source_index():
    stub = _explicit_grid_stub(
        "prefill",
        {
            "schema_version": 1,
            "prefill": [
                {
                    "total_prefill_tokens": 10_001,
                    "total_kv_read_tokens": 0,
                    "batch_size": 1,
                }
            ],
            "decode": [],
        },
    )

    with pytest.raises(ValueError, match=r"prefill\[0\].*infeasible"):
        InstrumentedScheduler._bench_build_grid(stub)


@pytest.mark.core
@pytest.mark.parametrize("kv_read_tokens", [0, 12288])
def test_prefill_feasibility_uses_native_split_with_local_prefix(kv_read_tokens):
    stub = _explicit_grid_stub("prefill")
    stub.need_mamba_block_aligned_split = True
    stub._mamba_block_aligned_split = MagicMock(return_value=128)

    scheduled = stub._bench_prefill_scheduled_tokens_per_req(
        kv_read_tokens + 192, kv_read_tokens
    )

    assert scheduled == 128
    (request, new_tokens), kwargs = stub._mamba_block_aligned_split.call_args
    assert new_tokens == 192
    assert request.num_computed_tokens == 0
    assert request.num_prompt_tokens == request.num_tokens == kv_read_tokens + 192
    assert request.shared_prefix_boundary == 0
    assert kwargs == {"num_new_local_computed_tokens": kv_read_tokens}


@pytest.mark.core
@pytest.mark.parametrize("generated", [False, True])
def test_prefill_grid_rejects_native_split_before_measurement(generated):
    # Plenty of capacity isolates the native KDA split from shared-pool
    # feasibility: four 192-token prompts first schedule four 128-token chunks.
    stub = _explicit_grid_stub("prefill")
    stub.cache_config.num_gpu_blocks = 1024
    stub.cache_config.block_size = 1536
    stub.need_mamba_block_aligned_split = True
    stub._mamba_block_aligned_split = MagicMock(return_value=128)
    candidate = PrefillPointCandidate(
        total_prefill_tokens=768, total_kv_read_tokens=0, batch_size=4
    )

    if generated:
        assert (
            stub._bench_materialize_prefill_candidate(
                candidate, "prefill[273]", generated=True
            )
            is None
        )
    else:
        with pytest.raises(ValueError, match=r"prefill\[273\].*infeasible"):
            stub._bench_materialize_prefill_candidate(candidate, "prefill[273]")

    supported = candidate.model_copy(update={"total_prefill_tokens": 512})
    point = stub._bench_materialize_prefill_candidate(
        supported, "prefill[272]", generated=generated
    )
    assert point is not None
    assert point.total_prefill_tokens == 512
    assert point.batch_size == 4


def test_explicit_decode_respects_scheduled_token_limit():
    stub = _explicit_grid_stub(
        "decode",
        {
            "schema_version": 1,
            "prefill": [],
            "decode": [{"total_kv_read_tokens": 2, "batch_size": 2}],
        },
    )
    # The limit is read through the negotiated capacity envelope, so the
    # constraint must be installed there rather than on the stub attribute.
    _install_test_capacity_preflight(
        stub, _benchmark_capacity(max_num_scheduled_tokens=1)
    )

    with pytest.raises(ValueError, match=r"decode\[0\].*infeasible"):
        InstrumentedScheduler._bench_build_grid(stub)


def test_explicit_runtime_failure_is_not_silently_skipped():
    stub = _explicit_grid_stub("decode")
    InstrumentedScheduler._bench_build_grid(stub)
    point = stub._bench_grid[0]

    with pytest.raises(RuntimeError, match=r"benchmark_id=1.*injection_failed"):
        InstrumentedScheduler._bench_skip_point(stub, point, "injection_failed")


# ---------------------------------------------------------------------------
# Prefill KV-read grid and seed lifecycle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("hash_lookahead", [None, 0, 1, 3])
def test_benchmark_hasher_uses_vllm_hash_granularity(
    monkeypatch, tmp_path, hash_lookahead
):
    parent_init_args = {}

    def fake_parent_init(self, **kwargs):
        parent_init_args.update(kwargs)
        self.block_size = kwargs["block_size"]
        self.cache_config = SimpleNamespace(
            enable_prefix_caching=True,
            prefix_caching_hash_algo="builtin",
        )

    monkeypatch.setattr(
        instrumented_scheduler_module.AsyncScheduler,
        "__init__",
        fake_parent_init,
    )
    monkeypatch.setattr(
        instrumented_scheduler_module,
        "_FpmPublisherThread",
        MagicMock(),
    )
    caching_hash_fn = MagicMock()
    monkeypatch.setattr(
        instrumented_scheduler_module,
        "get_hash_fn_by_name",
        MagicMock(return_value=caching_hash_fn),
    )
    monkeypatch.setattr(
        instrumented_scheduler_module,
        "init_none_hash",
        MagicMock(),
    )
    block_hasher = MagicMock()
    block_hasher_factory = MagicMock(return_value=block_hasher)
    monkeypatch.setattr(
        instrumented_scheduler_module,
        "get_request_block_hasher",
        block_hasher_factory,
    )
    monkeypatch.delenv(
        instrumented_scheduler_module.ENV_FPM_BENCHMARK_OUTPUT_PATH,
        raising=False,
    )

    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_index=0,
            data_parallel_size=1,
            data_parallel_master_ip="127.0.0.1",
        ),
        additional_config={
            "benchmark": {"output_path": str(tmp_path / "benchmark.json")}
        },
    )
    if hash_lookahead is not None:
        vllm_config.num_hash_lookahead_tokens = hash_lookahead
    scheduler = InstrumentedScheduler(
        vllm_config=vllm_config,
        kv_cache_config=object(),
        structured_output_manager=object(),
        block_size=32,
        hash_block_size=16,
    )

    assert parent_init_args["hash_block_size"] == 16
    assert scheduler._bench_hash_block_size == 16
    assert scheduler._bench_block_hasher is block_hasher
    expected_kwargs = (
        {"num_hash_lookahead_tokens": hash_lookahead} if hash_lookahead else {}
    )
    block_hasher_factory.assert_called_once_with(16, caching_hash_fn, **expected_kwargs)


def test_agg_resolves_piecewise_prefill_and_full_decode_capture_views(tmp_path):
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._fpm_dp_rank = 0
    stub.max_num_running_reqs = 8
    stub._bench_hash_block_size = 16
    stub.cache_config = SimpleNamespace(enable_prefix_caching=False)
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            data_parallel_master_ip="127.0.0.1",
        ),
        additional_config={
            "benchmark": {"mode": "agg", "output_path": str(tmp_path / "out.json")}
        },
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            cudagraph_capture_sizes=[1, 2, 4, 8, 16],
            max_cudagraph_capture_size=16,
        ),
        speculative_config=None,
    )

    InstrumentedScheduler._bench_init(stub, vllm_config)

    assert stub._bench_prefill_cudagraph_mode == "PIECEWISE"
    assert stub._bench_prefill_capture_sizes == [1, 2, 4, 8, 16]
    assert stub._bench_decode_cudagraph_mode == "FULL"
    assert stub._bench_decode_capture_sizes == [1, 2, 4, 8]
    assert stub._bench_max_cudagraph_capture_size == 16


def test_cudagraph_disabled_uses_geometric_fallback(tmp_path):
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._fpm_dp_rank = 0
    stub.max_num_running_reqs = 8
    stub._bench_hash_block_size = 16
    stub.cache_config = SimpleNamespace(enable_prefix_caching=False)
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            data_parallel_master_ip="127.0.0.1",
        ),
        additional_config={
            "benchmark": {
                "mode": "prefill",
                "output_path": str(tmp_path / "out.json"),
            }
        },
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.NONE,
            cudagraph_capture_sizes=[],
            max_cudagraph_capture_size=0,
        ),
        speculative_config=None,
    )

    InstrumentedScheduler._bench_init(stub, vllm_config)

    assert stub._bench_prefill_cudagraph_mode == "NONE"
    assert stub._bench_decode_cudagraph_mode == "NONE"
    assert instrumented_scheduler_module._cudagraph_axis_points([], 10) == [
        1,
        2,
        4,
        8,
        10,
    ]


def test_decode_benchmark_rejects_speculative_decoding(tmp_path):
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._fpm_dp_rank = 0
    stub.max_num_running_reqs = 8
    stub._bench_hash_block_size = 16
    stub.cache_config = SimpleNamespace(enable_prefix_caching=False)
    vllm_config = SimpleNamespace(
        additional_config={
            "benchmark": {
                "mode": "decode",
                "output_path": str(tmp_path / "out.json"),
            }
        },
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.NONE,
            cudagraph_capture_sizes=[],
            max_cudagraph_capture_size=0,
        ),
        speculative_config=object(),
    )

    with pytest.raises(ValueError, match="does not yet support speculative"):
        InstrumentedScheduler._bench_init(stub, vllm_config)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("prefill_max_new_token_samples", 1, "must be at least 2"),
        ("prefill_max_kv_read_token_samples", 1, "must be at least 2"),
        ("decode_max_kv_read_token_samples", 1, "must be at least 2"),
        ("decode_max_batch_size_samples", 1, "must be at least 2"),
        ("prefix_max_batch_size_samples", 0, "must be positive"),
    ],
)
def test_benchmark_rejects_invalid_sampling_limits(tmp_path, field, value, message):
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    config = {"output_path": str(tmp_path / "out.json"), field: value}
    vllm_config = SimpleNamespace(additional_config={"benchmark": config})

    with pytest.raises(ValueError, match=message):
        InstrumentedScheduler._bench_init(stub, vllm_config)


def _prefill_grid_stub(
    *,
    block_size: int = 8,
    num_gpu_blocks: int = 64,
):
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_grid = []
    stub._bench_config = BenchmarkConfig()
    stub.max_num_scheduled_tokens = 40
    stub.max_num_running_reqs = 8
    stub.max_model_len = 128
    stub.cache_config = SimpleNamespace(num_gpu_blocks=num_gpu_blocks)
    stub.block_size = block_size
    stub._bench_hash_block_size = block_size
    stub._bench_prefill_capture_sizes = [8, 16]
    stub._bench_prefill_cudagraph_mode = "PIECEWISE"
    stub.num_lookahead_tokens = 0
    stub.num_spec_tokens = 0
    _install_test_capacity_preflight(
        stub,
        _benchmark_capacity(
            max_model_len=stub.max_model_len,
            max_num_scheduled_tokens=stub.max_num_scheduled_tokens,
            max_num_running_reqs=stub.max_num_running_reqs,
            usable_blocks_without_watermark=num_gpu_blocks - 1,
        ),
    )
    return stub


def test_cudagraph_axis_keeps_all_boundaries_and_geometric_tail():
    assert instrumented_scheduler_module._cudagraph_axis_points([1, 2, 4, 8], 32) == [
        1,
        2,
        3,
        4,
        5,
        8,
        9,
        16,
        32,
    ]


def test_uniform_axis_limit_retains_endpoints_and_evenly_removes_middle():
    values = list(range(10))

    assert instrumented_scheduler_module._uniformly_limit_axis(values, 4) == [
        0,
        3,
        6,
        9,
    ]
    assert instrumented_scheduler_module._uniformly_limit_axis(values, 10) == values
    with pytest.raises(ValueError, match="at least 2"):
        instrumented_scheduler_module._uniformly_limit_axis(values, 1)


def test_cudagraph_axis_limit_preserves_eager_tail_below_twenty_percent():
    capture_sizes = list(range(1, 41))
    candidates = instrumented_scheduler_module._cudagraph_axis_points(capture_sizes, 80)

    assert candidates == [*range(1, 42), 80]
    assert instrumented_scheduler_module._limit_cudagraph_axis(
        candidates, capture_sizes, 4
    ) == [1, 40, 41, 80]


def test_cudagraph_axis_limit_preserves_eager_tail_at_twenty_percent():
    capture_sizes = list(range(1, 9))
    candidates = instrumented_scheduler_module._cudagraph_axis_points(capture_sizes, 10)

    assert candidates == list(range(1, 11))
    assert instrumented_scheduler_module._limit_cudagraph_axis(
        candidates, capture_sizes, 5
    ) == [1, 5, 8, 9, 10]


def test_cudagraph_axis_limit_uniformly_samples_tail_above_twenty_percent():
    capture_sizes = [8]
    candidates = instrumented_scheduler_module._cudagraph_axis_points(capture_sizes, 64)

    assert candidates == [8, 9, 16, 32, 64]
    assert instrumented_scheduler_module._limit_cudagraph_axis(
        candidates, capture_sizes, 3
    ) == [8, 16, 64]


def test_cudagraph_axis_appends_exact_non_power_of_two_limit():
    assert instrumented_scheduler_module._cudagraph_axis_points([256], 1000) == [
        256,
        257,
        512,
        1000,
    ]


def test_cudagraph_axis_does_not_add_eager_tail_below_larger_capture():
    assert instrumented_scheduler_module._cudagraph_axis_points([8, 64], 32) == [
        8,
        9,
        32,
    ]


def test_iteration_totals_are_distributed_evenly_and_exactly():
    assert instrumented_scheduler_module._balanced_partition(513, 4) == [
        129,
        128,
        128,
        128,
    ]
    assert instrumented_scheduler_module._balanced_partition(
        40, 3, unit=8, minimum_units=1
    ) == [16, 16, 8]
    assert InstrumentedScheduler._bench_decode_context_lengths(10, 3) == [4, 3, 3]


def test_prefill_grid_uses_total_tokens_and_piecewise_boundaries():
    stub = _prefill_grid_stub()

    InstrumentedScheduler._bench_generate_prefill_grid(stub)

    total_tokens = {point.total_prefill_tokens for point in stub._bench_grid}
    assert total_tokens == {8, 9, 16, 17, 32, 40}
    assert any(point.total_kv_read_tokens == 0 for point in stub._bench_grid)
    assert any(point.total_kv_read_tokens > 0 for point in stub._bench_grid)
    assert all(
        sum(
            InstrumentedScheduler._bench_prefill_new_token_lengths(
                point.total_prefill_tokens, point.batch_size
            )
        )
        == point.total_prefill_tokens
        for point in stub._bench_grid
    )
    post_capture = next(
        point
        for point in stub._bench_grid
        if point.total_prefill_tokens == 9 and point.batch_size == 1
    )
    assert post_capture.expected_capture_size == 16
    assert post_capture.padding_tokens == 7
    assert post_capture.sample_reasons == ["post_capture"]
    eager_tail = next(
        point
        for point in stub._bench_grid
        if point.total_prefill_tokens == 32 and point.batch_size == 1
    )
    assert eager_tail.expected_capture_size is None
    assert eager_tail.expected_cudagraph_mode == "NONE"
    assert eager_tail.sample_reasons == ["eager_tail", "geometric_tail"]
    engine_limit = next(
        point
        for point in stub._bench_grid
        if point.total_prefill_tokens == 40 and point.batch_size == 1
    )
    assert engine_limit.sample_reasons == ["eager_tail", "engine_limit"]


def test_prefill_grid_applies_the_sample_limit_after_block_alignment():
    """Hybrid align mode adds whole-block totals to the new-token axis; the
    configured sample limit bounds the combined axis, so the aligned candidates
    cannot grow the grid past ``prefill_max_new_token_samples``."""
    stub = _prefill_grid_stub(num_gpu_blocks=512)
    stub.max_num_scheduled_tokens = 40
    stub._bench_prefill_capture_sizes = list(range(1, 41))
    stub._bench_config.prefill_max_new_token_samples = 4
    stub._bench_config.prefill_max_kv_read_token_samples = 3
    stub._bench_config.prefix_max_batch_size_samples = 1
    stub.need_mamba_block_aligned_split = True
    stub.cache_config.block_size = stub.block_size
    # whole-block chunks pass the align-mode split unchanged
    stub._mamba_block_aligned_split = lambda request, new_tokens, **_: new_tokens
    block_size = int(stub.block_size)
    aligned = list(range(2 * block_size, 41, block_size))
    assert aligned, "fixture must leave room for whole-block totals"
    assert InstrumentedScheduler._bench_block_aligned_prefill_axis(
        stub, [1, 40], 40
    ) == sorted({1, 40, *aligned})

    InstrumentedScheduler._bench_generate_prefill_grid(stub)

    totals = sorted({point.total_prefill_tokens for point in stub._bench_grid})
    assert len(totals) <= 4


def test_prefill_grid_uniformly_limits_new_tokens_batch_and_kv_axes():
    stub = _prefill_grid_stub(num_gpu_blocks=512)
    stub.max_num_scheduled_tokens = 40
    stub._bench_prefill_capture_sizes = list(range(1, 41))
    stub._bench_config.prefill_max_new_token_samples = 4
    stub._bench_config.prefill_max_kv_read_token_samples = 3
    stub._bench_config.prefix_max_batch_size_samples = 1

    InstrumentedScheduler._bench_generate_prefill_grid(stub)

    assert sorted({point.total_prefill_tokens for point in stub._bench_grid}) == [
        1,
        14,
        27,
        40,
    ]
    assert {point.batch_size for point in stub._bench_grid} == {1}
    for total_tokens in (1, 14, 27, 40):
        points = [
            point.total_kv_read_tokens
            for point in stub._bench_grid
            if point.total_prefill_tokens == total_tokens
        ]
        assert len(points) <= 3
        assert points[0] == InstrumentedScheduler._bench_max_prefill_kv_read_tokens(
            stub, total_tokens, 1
        )
        assert points[-1] == 0


def test_prefill_grid_runs_larger_workload_coordinates_first():
    stub = _prefill_grid_stub(num_gpu_blocks=512)

    InstrumentedScheduler._bench_generate_prefill_grid(stub)

    coordinates = [
        (
            point.total_prefill_tokens,
            point.batch_size,
            point.total_kv_read_tokens,
        )
        for point in stub._bench_grid
    ]
    assert coordinates == sorted(coordinates, reverse=True)


def test_prefill_grid_uses_common_attention_dp_capacity():
    larger_rank = _prefill_grid_stub(num_gpu_blocks=64)
    smaller_rank = _prefill_grid_stub(num_gpu_blocks=48)
    common = _benchmark_capacity(
        max_model_len=96,
        max_num_scheduled_tokens=40,
        max_num_running_reqs=8,
        usable_blocks_without_watermark=47,
        usable_blocks_with_watermark=47,
    )
    larger_rank._bench_negotiated_capacity = common
    smaller_rank._bench_negotiated_capacity = common

    InstrumentedScheduler._bench_generate_prefill_grid(larger_rank)
    InstrumentedScheduler._bench_generate_prefill_grid(smaller_rank)

    larger_grid = [point.__dict__ for point in larger_rank._bench_grid]
    smaller_grid = [point.__dict__ for point in smaller_rank._bench_grid]
    assert larger_grid == smaller_grid

    for stub in (larger_rank, smaller_rank):
        stub._bench_negotiated_capacity = None
        assert all(
            InstrumentedScheduler._bench_prefill_point_feasible(
                stub,
                point.total_prefill_tokens,
                point.batch_size,
                point.total_kv_read_tokens,
            )
            for point in stub._bench_grid
        )


def test_explicit_prefill_point_uses_negotiated_scheduled_token_limit():
    """An explicit point at the negotiated ``max_num_scheduled_tokens`` must
    get identical cudagraph metadata on every rank regardless of the rank's
    local limit — otherwise ``sample_reasons`` (engine_limit vs
    geometric_tail) and therefore the per-point digests diverge."""
    at_limit_rank = _prefill_grid_stub()
    above_limit_rank = _prefill_grid_stub()
    above_limit_rank.max_num_scheduled_tokens = 48
    common = _benchmark_capacity(
        max_model_len=128,
        max_num_scheduled_tokens=40,
        max_num_running_reqs=8,
        usable_blocks_without_watermark=63,
    )
    candidate = PrefillPointCandidate(
        total_prefill_tokens=40, batch_size=1, total_kv_read_tokens=0
    )

    points = []
    for stub in (at_limit_rank, above_limit_rank):
        stub._bench_negotiated_capacity = common
        points.append(
            InstrumentedScheduler._bench_materialize_prefill_candidate(
                stub, candidate, "points[0]"
            )
        )

    assert points[0] == points[1]
    assert "engine_limit" in points[0].sample_reasons
    assert "geometric_tail" not in points[1].sample_reasons


def test_agg_grid_contains_piecewise_prefill_then_full_decode_points():
    stub = _prefill_grid_stub()
    stub._bench_grid = deque()
    stub._bench_grid_built = False
    stub._bench_missing_phases = []
    stub._bench_grid_error = None
    stub._bench_feasible_max_decode_batch_size = 0
    stub._bench_config.mode = "agg"
    stub._bench_explicit_points = None
    stub._bench_decode_capture_sizes = [1, 2, 4, 8]
    stub._bench_decode_cudagraph_mode = "FULL"

    InstrumentedScheduler._bench_build_grid(stub)

    points = list(stub._bench_grid)
    point_types = [point.point_type for point in points]
    first_decode = point_types.index("decode")
    assert all(point_type == "prefill" for point_type in point_types[:first_decode])
    assert all(point_type == "decode" for point_type in point_types[first_decode:])
    assert {
        point.expected_cudagraph_mode
        for point in points
        if point.point_type == "prefill" and point.expected_capture_size is not None
    } == {"PIECEWISE"}
    assert {
        point.expected_cudagraph_mode
        for point in points
        if point.point_type == "prefill" and point.expected_capture_size is None
    } == {"NONE"}
    assert {
        point.expected_cudagraph_mode
        for point in points
        if point.point_type == "decode"
    } == {"FULL"}


def test_agg_eager_warmups_stay_contiguous_with_their_phase():
    """``_bench_pop_next()`` treats a type mismatch at the queue front as
    "phase complete", so eager warmups of both types prepended as a single
    run would end PREFILL_SWEEP at the first decode warmup and DECODE_SWEEP
    at the first real prefill point, silently dropping every real point."""
    stub = _prefill_grid_stub()
    stub._bench_grid = deque()
    stub._bench_grid_built = False
    stub._bench_missing_phases = []
    stub._bench_grid_error = None
    stub._bench_results = []
    stub._bench_feasible_max_decode_batch_size = 0
    stub._bench_config.mode = "agg"
    stub._bench_explicit_points = None
    # Captures end below the feasible max batch so decode also has eager
    # shapes; prefill already has them (max tokens 40 > largest capture 16).
    stub._bench_decode_capture_sizes = [1, 2, 4]
    stub._bench_decode_cudagraph_mode = "FULL"

    InstrumentedScheduler._bench_build_grid(stub)

    points = list(stub._bench_grid)
    warmup_types = {
        point.point_type
        for point in points
        if instrumented_scheduler_module.EAGER_WARMUP_REASON in point.sample_reasons
    }
    assert warmup_types == {"prefill", "decode"}, "need warmups on both phases"

    # Drain the grid exactly as the phase machine does: prefill until the
    # front stops matching, then decode.
    drained = 0
    for phase in ("prefill", "decode"):
        while InstrumentedScheduler._bench_pop_next(stub, phase) is not None:
            drained += 1
    assert not stub._bench_grid, "phase transitions must consume every point"
    assert drained == len(points)


def test_prefill_kv_read_ladder_is_total_block_aligned():
    stub = _prefill_grid_stub(block_size=8)

    points = InstrumentedScheduler._bench_prefill_kv_read_points(stub, 16, 3)

    assert points == [0, 24, 32, 64, 128, 256, 360]
    assert all(total % stub._bench_hash_block_size == 0 for total in points)
    for total in points[1:]:
        per_request = InstrumentedScheduler._bench_prefill_kv_read_lengths(
            stub, total, 3
        )
        assert sum(per_request) == total
        assert max(per_request) - min(per_request) <= stub._bench_hash_block_size


@pytest.mark.parametrize(
    ("num_gpu_blocks", "max_model_len", "infeasible_kv"),
    [(5, 32, 8), (6, 40, 24)],
    ids=["below-full-hit", "above-full-hit"],
)
def test_prefill_kv_read_search_crosses_infeasible_partial_hit(
    num_gpu_blocks, max_model_len, infeasible_kv
):
    stub = _prefill_grid_stub(block_size=16, num_gpu_blocks=num_gpu_blocks)
    stub._bench_hash_block_size = 8
    stub.max_model_len = max_model_len

    assert not stub._bench_prefill_point_feasible(9, 1, infeasible_kv)
    assert stub._bench_prefill_point_feasible(9, 1, 16)
    assert stub._bench_max_prefill_kv_read_tokens(9, 1) == 16


def test_prefill_kv_read_ladder_is_uniformly_limited_with_endpoints():
    stub = _prefill_grid_stub(block_size=8)
    stub._bench_config.prefill_max_kv_read_token_samples = 4

    assert InstrumentedScheduler._bench_prefill_kv_read_points(stub, 16, 3) == [
        0,
        32,
        128,
        360,
    ]


def test_decode_kv_read_ladder_keeps_every_power_of_two_and_exact_maximum():
    stub = _grid_stub_with_kv_capacity(num_gpu_blocks=64, block_size=16)

    # Presets 9 (all ctx=1) and 16 (mixed ctx 1/2) both measure at 18 after
    # the admission clamp, so they normalize into a single steady coordinate;
    # every preset at or above 2 * batch_size keeps its exact value.
    assert InstrumentedScheduler._bench_decode_kv_read_points(stub, 9) == [
        18,
        32,
        64,
        128,
        256,
        512,
        999,
    ]


def test_decode_kv_read_points_are_normalized_steady_coordinates():
    stub = _grid_stub_with_kv_capacity(num_gpu_blocks=64, block_size=16)

    for batch_size in (1, 8, 24):
        points = InstrumentedScheduler._bench_decode_kv_read_points(stub, batch_size)
        assert points, f"batch_size={batch_size} produced an empty ladder"
        assert len(points) == len(set(points))
        assert points[0] == 2 * batch_size
        assert all(
            InstrumentedScheduler._bench_decode_steady_kv_tokens(batch_size, value)
            == value
            for value in points
        ), "normalization must be idempotent: labels equal measured coordinates"


def test_decode_kv_read_points_merge_colliding_sub_2b_presets():
    # Non-power-of-two batch: presets 24 (all ctx=1) and 32 (8 ctx=2 +
    # 16 ctx=1) both measure at 48, a coordinate absent from the raw preset
    # ladder. They must collapse into one point instead of duplicating it.
    stub = _grid_stub_with_kv_capacity(num_gpu_blocks=64, block_size=16)

    assert InstrumentedScheduler._bench_decode_steady_kv_tokens(24, 24) == 48
    assert InstrumentedScheduler._bench_decode_steady_kv_tokens(24, 32) == 48

    points = InstrumentedScheduler._bench_decode_kv_read_points(stub, 24)
    assert 48 in points
    assert 24 not in points
    assert 32 not in points
    assert points.count(48) == 1


def test_decode_kv_read_ladder_boundaries_at_model_len_floor():
    stub = _grid_stub_with_kv_capacity(num_gpu_blocks=64, block_size=16)

    # max_model_len=4 bounds every request to ctx=2, so max_kv is exactly
    # 2 * batch_size and the ladder collapses to that single steady point.
    stub.max_model_len = 4
    assert InstrumentedScheduler._bench_decode_kv_read_points(stub, 4) == [8]

    # Below the two-step floor (ctx=2 needs max(ctx, 2) + 2 slots) no point
    # is feasible: the ladder must be empty rather than emit a normalized
    # coordinate above the validated maximum.
    stub.max_model_len = 3
    assert InstrumentedScheduler._bench_decode_kv_read_points(stub, 4) == []


def test_decode_grid_uniformly_limits_batch_and_kv_axes():
    stub = _grid_stub_with_kv_capacity(num_gpu_blocks=64, block_size=16)
    stub._bench_decode_capture_sizes = list(range(1, 64))
    stub._bench_config.decode_max_batch_size_samples = 4
    stub._bench_config.decode_max_kv_read_token_samples = 3

    InstrumentedScheduler._bench_generate_decode_grid(stub)

    assert sorted({point.batch_size for point in stub._bench_grid}) == [1, 22, 42, 63]
    for batch_size in (1, 22, 42, 63):
        sampled = [
            point.total_kv_read_tokens
            for point in stub._bench_grid
            if point.batch_size == batch_size
        ]
        full_axis = InstrumentedScheduler._bench_decode_kv_read_points(stub, batch_size)
        assert len(sampled) <= 3
        assert sampled[0] == full_axis[0]
        assert sampled[-1] == full_axis[-1]


def test_prefill_kv_read_ladder_falls_back_to_miss_when_cache_is_disabled():
    stub = _prefill_grid_stub(block_size=8)
    stub.cache_config.enable_prefix_caching = False

    assert InstrumentedScheduler._bench_prefill_kv_read_points(stub, 16, 3) == [0]


def test_prefill_batch_axis_keeps_first_configured_number_of_samples():
    stub = _prefill_grid_stub(
        block_size=8,
        num_gpu_blocks=8,
    )

    assert InstrumentedScheduler._bench_prefill_batch_sizes(stub, 10) == [1, 2, 4]

    stub._bench_config.prefix_max_batch_size_samples = 4
    assert InstrumentedScheduler._bench_prefill_batch_sizes(stub, 10) == [
        1,
        2,
        4,
        7,
    ]


def test_prefill_batch_axis_filters_per_request_model_length():
    stub = _prefill_grid_stub()
    stub.max_model_len = 5

    assert not InstrumentedScheduler._bench_prefill_point_feasible(stub, 8, 1, 0)
    assert InstrumentedScheduler._bench_prefill_point_feasible(stub, 8, 2, 0)
    assert InstrumentedScheduler._bench_prefill_batch_sizes(stub, 8) == [2, 4, 8]


def test_prefill_batch_grid_uses_live_free_block_count_after_manager_reservations():
    stub = _prefill_grid_stub(
        block_size=8,
        num_gpu_blocks=100,
    )
    stub.kv_cache_manager = SimpleNamespace(
        block_pool=SimpleNamespace(get_num_free_blocks=lambda: 7)
    )

    # The live pool, rather than configured capacity, determines the legal max.
    assert InstrumentedScheduler._bench_prefill_batch_sizes(stub, 10) == [1, 2, 4]


def test_prefill_kv_read_grid_accounts_for_eagle_cache_block_drop():
    stub = _prefill_grid_stub(block_size=8)
    stub.kv_cache_manager = SimpleNamespace(use_eagle=True)

    assert InstrumentedScheduler._bench_prefill_kv_read_points(stub, 8, 1) == [0]

    points = InstrumentedScheduler._bench_prefill_kv_read_points(stub, 40, 1)
    assert points[0] == 0
    assert all(point % 8 == 0 for point in points)
    assert InstrumentedScheduler._bench_seed_prompt_len(stub, 16) == 24

    # The extra seed block must also fit under max_model_len.
    assert InstrumentedScheduler._bench_prefill_kv_read_points(stub, 9, 1)[-1] == 112


def test_prefill_eagle_kv_read_requires_more_than_one_drop_block_per_request():
    stub = _prefill_grid_stub(block_size=8)
    stub.kv_cache_manager = SimpleNamespace(use_eagle=True)

    assert not InstrumentedScheduler._bench_prefill_point_feasible(stub, 17, 2, 16)
    assert InstrumentedScheduler._bench_prefill_point_feasible(stub, 18, 2, 16)


def test_prefill_eagle_partial_hash_hit_uses_hash_drop_granularity():
    stub = _prefill_grid_stub(block_size=16)
    stub._bench_hash_block_size = 8
    stub.kv_cache_manager = SimpleNamespace(
        use_eagle=True,
        coordinator=SimpleNamespace(enable_partial_hash_hits=True),
    )

    assert InstrumentedScheduler._bench_eagle_cache_drop_tokens(stub) == 8
    assert InstrumentedScheduler._bench_seed_prompt_len(stub, 16) == 24
    assert not InstrumentedScheduler._bench_prefill_point_feasible(stub, 8, 1, 8)
    assert InstrumentedScheduler._bench_prefill_point_feasible(stub, 9, 1, 8)


def test_prefill_fake_seed_feasibility_uses_uncapped_allocation():
    stub = _prefill_grid_stub(block_size=8)
    stub._bench_blocks_per_req = MagicMock(return_value=1)
    stub._bench_usable_blocks = MagicMock(return_value=8)

    assert InstrumentedScheduler._bench_prefill_point_feasible(stub, 8, 1, 8)

    stub._bench_blocks_per_req.assert_any_call(
        8,
        has_cache_hit=False,
        apply_admission_cap=False,
    )


def test_blocks_per_req_counts_only_blocks_beyond_a_cache_hit():
    stub = _prefill_grid_stub(block_size=8)

    assert InstrumentedScheduler._bench_blocks_per_req(stub, 100) == 13
    assert InstrumentedScheduler._bench_blocks_per_req(stub, 100, cached_tokens=64) == 5
    # Only whole cached blocks are shared.
    assert InstrumentedScheduler._bench_blocks_per_req(stub, 100, cached_tokens=60) == 6


def test_prefill_hit_point_fits_cached_seeds_new_blocks_and_reserve():
    stub = _prefill_grid_stub(block_size=8, num_gpu_blocks=31)
    stub.num_lookahead_tokens = 1
    stub.kv_cache_manager.coordinator = SimpleNamespace(
        single_type_managers=[
            SimpleNamespace(block_size=8),
            SimpleNamespace(block_size=8, mamba_cache_mode="align"),
        ]
    )

    # 30 usable blocks. Each request needs 8 seed blocks, 4 new blocks
    # (two attention and two recurrent state), and 3 reserve blocks.
    assert InstrumentedScheduler._bench_prefill_point_feasible(stub, 16, 2, 96)
    assert not InstrumentedScheduler._bench_prefill_point_feasible(stub, 16, 2, 104)


@pytest.mark.parametrize("bounded_replay", [False, True])
def test_prefill_cache_fit_accounts_for_sliding_window_hits(bounded_replay):
    if bounded_replay and not _HAS_KV_CACHE_GROUPS:
        pytest.skip("This vLLM version has no bounded replay")
    stub = _prefill_grid_stub(block_size=16, num_gpu_blocks=881)
    stub.max_model_len = 8192
    window = object.__new__(SlidingWindowManager)
    window.block_size = 16
    window.max_admission_blocks_per_request = 272
    if _HAS_KV_CACHE_GROUPS:
        window.manager_config = ManagerConfig(
            SlidingWindowManager,
            SlidingWindowManager.Params(
                sliding_window=4096, bounded_replay=bounded_replay
            ),
        )
    else:
        group = _make_sliding_window_group(["swa"], sliding_window=4096)
        window.kv_cache_spec = group.kv_cache_spec
    stub.kv_cache_manager.coordinator = SimpleNamespace(
        single_type_managers=[SimpleNamespace(block_size=16), window]
    )

    # Each request adds one block in each cacheable group. A group that
    # replays its window still needs the full admission estimate.
    assert stub._bench_prefill_blocks_per_req(3088, 3072, count_new_blocks=True) == (
        194 if bounded_replay else 2
    )
    assert stub._bench_prefill_point_feasible(
        32, 2, 6144, rows=[[16, 3072], [16, 3072]]
    ) is (not bounded_replay)


def test_prefill_seed_budget_skips_rows_without_cached_tokens():
    stub = _prefill_grid_stub(block_size=128, num_gpu_blocks=94)
    stub.max_model_len = 16384
    stub.max_num_scheduled_tokens = 128
    stub.kv_cache_manager.coordinator = SimpleNamespace(
        single_type_managers=[
            SimpleNamespace(block_size=128),
            SimpleNamespace(block_size=128, mamba_cache_mode="align"),
        ]
    )
    rows = [[16, 8192], [16, 0], [16, 0], [16, 0]]

    # 66 seed blocks for the only prefix, 12 new blocks and 12 reserve blocks.
    assert stub._bench_prefill_point_feasible(64, 4, 8192, rows=rows)
    stub.cache_config.num_gpu_blocks = 90
    assert not stub._bench_prefill_point_feasible(64, 4, 8192, rows=rows)


def test_prefill_schedule_mismatch_retires_requests_and_waits_for_frees():
    stub = _prefill_grid_stub()
    point = BenchmarkPoint(point_type="prefill", total_prefill_tokens=8, batch_size=2)
    stub._bench_active = True
    stub._bench_current_point = point
    stub._bench_sync_pending = True
    stub._bench_skipped_points = []
    stub._bench_cleanup_requests = MagicMock()
    stub._bench_frees_pending = MagicMock(return_value=True)
    stub._update_from_output = MagicMock(return_value={})
    scheduled = instrumented_scheduler_module.ScheduledRequestMetrics(
        num_prefill_requests=1, sum_prefill_tokens=8
    )
    stub._extract_scheduled = MagicMock(return_value=scheduled)

    rejected = SimpleNamespace(total_num_scheduled_tokens=8)
    stub._bench_synchronize_output(rejected)

    assert not stub._bench_sync_pending
    assert not stub._bench_should_record_scheduled(scheduled)
    assert stub._bench_step_prefill() is None
    assert stub._bench_skipped_points == [
        SkippedBenchmarkPoint(point=point, reason="prefill_schedule_mismatch")
    ]
    stub._bench_cleanup_requests.assert_called_once()
    assert stub._bench_current_point is None
    stub.update_from_output(rejected, None)
    assert stub._bench_step_prefill() is None
    stub._bench_frees_pending.assert_called_once()
    stub._bench_cleanup_requests.assert_called_once()
    assert stub._bench_drain_pending


def test_prefill_schedule_mismatch_waits_for_queued_output():
    stub = _prefill_grid_stub()
    stub._bench_active = True
    stub._bench_current_point = BenchmarkPoint(
        point_type="prefill", total_prefill_tokens=8, batch_size=2
    )
    stub._bench_sync_pending = True
    stub._bench_skipped_points = []
    stub._bench_cleanup_requests = MagicMock()
    stub._bench_frees_pending = MagicMock(return_value=False)
    stub._bench_current_fpms = []
    stub._schedule_times = deque()
    stub._bench_pop_next = MagicMock(return_value=None)
    stub._bench_realseed_pending_step = MagicMock(return_value=False)
    stub._bench_stop_at_timeout_boundary = MagicMock(return_value=False)
    stub._update_from_output = MagicMock(return_value={})
    stub._extract_scheduled = MagicMock(
        return_value=instrumented_scheduler_module.ScheduledRequestMetrics(
            num_prefill_requests=1, sum_prefill_tokens=8
        )
    )
    rejected = SimpleNamespace(total_num_scheduled_tokens=8)
    stub._bench_synchronize_output(rejected)

    # A queue of depth three can schedule twice more before this output arrives.
    assert stub._bench_step_prefill() is None
    assert stub._bench_step_prefill() is None
    stub._bench_pop_next.assert_not_called()

    # An equal but unrelated output cannot release the rejected batch.
    stub.update_from_output(SimpleNamespace(total_num_scheduled_tokens=8), None)
    assert stub._bench_step_prefill() is None
    stub._bench_pop_next.assert_not_called()

    stub.update_from_output(rejected, None)
    assert stub._bench_step_prefill() is None
    stub._bench_pop_next.assert_called_once_with("prefill")


def test_mamba_connector_uses_scheduler_per_group_cache_lookup():
    stub = _prefill_grid_stub(block_size=8)
    coordinator = SimpleNamespace(
        find_longest_cache_hit_per_group=MagicMock(return_value=(([], []), (16, 8)))
    )
    stub.kv_cache_manager = SimpleNamespace(
        use_eagle=True,
        coordinator=coordinator,
        get_computed_blocks=MagicMock(side_effect=AssertionError("wrong lookup")),
    )
    stub.connector = object()
    stub.has_mamba_layers = True
    request = SimpleNamespace(block_hashes=[b"hash"], num_tokens=40)

    assert InstrumentedScheduler._bench_eagle_cache_drop_tokens(stub) == 0
    assert InstrumentedScheduler._bench_seed_prompt_len(stub, 16) == 16
    assert InstrumentedScheduler._bench_cached_kv_read_tokens(stub, request) == 16
    coordinator.find_longest_cache_hit_per_group.assert_called_once_with(
        request.block_hashes, request.num_tokens - 1
    )


def test_prefill_kv_read_validation_does_not_record_prefix_cache_stats():
    stub = _prefill_grid_stub(block_size=8)
    coordinator = SimpleNamespace(
        find_longest_cache_hit=MagicMock(return_value=(([],), 16, 0))
    )
    get_computed_blocks = MagicMock(
        side_effect=AssertionError("stats-recording lookup should not be used")
    )
    stub.kv_cache_manager = SimpleNamespace(
        coordinator=coordinator,
        get_computed_blocks=get_computed_blocks,
    )
    stub.connector = None
    stub.has_mamba_layers = False
    request = SimpleNamespace(block_hashes=[b"hash"], num_tokens=40)

    assert InstrumentedScheduler._bench_cached_kv_read_tokens(stub, request) == 16
    coordinator.find_longest_cache_hit.assert_called_once_with(
        request.block_hashes, request.num_tokens - 1
    )
    get_computed_blocks.assert_not_called()


def test_prefill_kv_read_uses_fake_cache_and_measures_immediately():
    point = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=25,
        total_kv_read_tokens=40,
        batch_size=3,
    )
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_grid = deque([point])
    stub._bench_config = SimpleNamespace(mode="prefill")
    stub._bench_active_req_ids = set()
    stub._bench_current_point = None
    stub._bench_current_fpms = []
    stub._bench_drain_pending = False
    stub._bench_seq = 7
    stub._bench_hash_block_size = 8
    stub._schedule_times = deque()
    stub.requests = {}
    stub._bench_sync_pending = False
    stub.kv_cache_manager = SimpleNamespace(new_step_starts=MagicMock())

    calls = []

    def inject(**kwargs):
        calls.append(kwargs)
        stub._bench_active_req_ids.add(f"request-{len(calls)}")
        return len(kwargs["prompt_lens"])

    stub._bench_inject_prefill = inject
    stub._bench_cache_fake_prefixes = MagicMock(return_value=True)

    InstrumentedScheduler._bench_step_prefill(stub)

    # The measured point carries the prefill provenance stamp.
    assert stub._bench_current_point == replace(
        point, sample_reasons=[*point.sample_reasons, "prefill_fake_prefix"]
    )
    assert (
        InstrumentedScheduler._kvwarm_seed_regime(stub, stub._bench_current_point)
        == "fake_prefix"
    )
    seed_salts = stub._bench_cache_fake_prefixes.call_args.kwargs["cache_salts"]
    assert len(seed_salts) == point.batch_size
    assert len(set(seed_salts)) == point.batch_size
    stub._bench_cache_fake_prefixes.assert_called_once_with(
        prefix_lengths=[16, 16, 8],
        cache_salts=seed_salts,
        content_salts=stub._bench_cache_fake_prefixes.call_args.kwargs["content_salts"],
    )
    stub.kv_cache_manager.new_step_starts.assert_called_once_with()
    assert calls == [
        {
            "prompt_lens": [25, 24, 16],
            "max_tokens": 1,
            "cache_salts": seed_salts,
            "expected_kv_read_tokens": [16, 16, 8],
            "content_salts": stub._bench_cache_fake_prefixes.call_args.kwargs[
                "content_salts"
            ],
        }
    ]
    assert stub._bench_sync_pending is True


def _realseed_prefill_stub(point, monkeypatch, seq=0, drop=0, points=None):
    monkeypatch.setenv("DYN_BENCH_PREFILL_REAL_SEED", "on")
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_grid = deque(points if points is not None else [point])
    stub._bench_config = SimpleNamespace(mode="prefill")
    stub._bench_active_req_ids = set()
    stub._bench_current_point = None
    stub._bench_current_fpms = []
    stub._bench_drain_pending = False
    stub._bench_seq = seq
    stub._bench_hash_block_size = 8
    stub._schedule_times = deque()
    stub._bench_skipped_points = []
    stub._bench_results = []
    stub._bench_sync_pending = False
    stub.requests = {}
    stub.kv_cache_manager = SimpleNamespace(new_step_starts=MagicMock())
    stub._bench_eagle_cache_drop_tokens = lambda: drop
    # Injective, prefix-consistent content: a fresh id per salt, repeated.
    ids: dict[str, int] = {}
    stub._salts_requested = []

    def synthetic(salt, n):
        stub._salts_requested.append(salt)
        return [ids.setdefault(salt, 100 + len(ids))] * n

    stub._bench_synthetic_token_ids = synthetic
    stub._bench_cache_fake_prefixes = MagicMock(
        side_effect=AssertionError("fake prefix path must not run under real-seed")
    )
    calls = []

    def inject(**kwargs):
        calls.append(kwargs)
        return len(kwargs["prompt_lens"])

    stub._bench_inject_prefill = inject
    return stub, calls


def _stamped(point, reason="prefill_real_seed"):
    return replace(point, sample_reasons=[*point.sample_reasons, reason])


def test_prefill_real_seed_stages_warms_then_measures(monkeypatch):
    point = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=25,
        total_kv_read_tokens=40,
        batch_size=3,
    )
    stub, calls = _realseed_prefill_stub(point, monkeypatch)

    # Shot 1: staging computes the seeded prefixes (unbooked, one fixed salt
    # per slot); the stamped point is parked.
    InstrumentedScheduler._bench_step_prefill(stub)
    chain = stub._bench_rsc[3]
    assert chain["salts"] == [
        "__bench_rsc_bp3_slot0",
        "__bench_rsc_bp3_slot1",
        "__bench_rsc_bp3_slot2",
    ]
    assert calls == [
        {"prompt_lens": [16, 16, 8], "max_tokens": 1, "cache_salts": chain["salts"]}
    ]
    assert stub._bench_current_point is None
    assert stub._bench_realseed_ready[0] == _stamped(point)
    assert stub._bench_sync_pending is False

    # Shot 2: same-shape warm pass, unbooked; chain depth recorded.
    InstrumentedScheduler._bench_step_prefill(stub)
    assert chain["depth"] == [16, 16, 8]
    warm = calls[1]
    assert warm["prompt_lens"] == [25, 24, 16]
    assert warm["cache_salts"] == chain["salts"]
    assert "expected_kv_read_tokens" not in warm
    prefix_ids = [stub._bench_synthetic_token_ids(s, 1)[0] for s in chain["salts"]]
    for slot, prompt in enumerate(warm["prompt_token_ids_list"]):
        kv = [16, 16, 8][slot]
        assert prompt[:kv] == [prefix_ids[slot]] * kv, "seeded prefix must lead"
        assert len(prompt) == warm["prompt_lens"][slot]
    assert stub._bench_current_point is None
    assert stub._bench_realseed_stage == "measure"

    # Shot 3: measured pass validates the hit; the fresh tail comes from a
    # different salt than the warm tail.
    InstrumentedScheduler._bench_step_prefill(stub)
    measured = calls[2]
    assert measured["prompt_lens"] == [25, 24, 16]
    assert measured["expected_kv_read_tokens"] == [16, 16, 8]
    assert measured["cache_salts"] == chain["salts"]
    assert [p[:8] for p in measured["prompt_token_ids_list"]] == [
        p[:8] for p in warm["prompt_token_ids_list"]
    ]
    assert any("rswarm" in s for s in stub._salts_requested)
    assert any(":rsm:" in s for s in stub._salts_requested)
    assert (
        measured["prompt_token_ids_list"][0][16:]
        != warm["prompt_token_ids_list"][0][16:]
    )
    assert stub._bench_current_point == _stamped(point)
    assert (
        InstrumentedScheduler._kvwarm_seed_regime(stub, stub._bench_current_point)
        == "real_prefix"
    )
    assert stub._bench_sync_pending is True
    assert stub._bench_realseed_ready is None
    assert stub._bench_realseed_stage == "warm"
    stub._bench_cache_fake_prefixes.assert_not_called()
    # Seeded blocks have a producer (the staging/warm passes), so the fake
    # path's same-step hit guard must not be touched here.
    stub.kv_cache_manager.new_step_starts.assert_not_called()


def test_prefill_real_seed_measured_prompt_covers_eagle_drop_block(monkeypatch):
    """Under EAGLE/MTP the lookup drops the last matched block, so the chain
    holds kv+drop tokens and the measured prompt must reproduce all of them
    for the hit to come back as exactly kv."""
    point = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=48,
        total_kv_read_tokens=40,
        batch_size=3,
    )
    stub, calls = _realseed_prefill_stub(point, monkeypatch, drop=8)
    InstrumentedScheduler._bench_step_prefill(stub)  # staging
    assert calls[0]["prompt_lens"] == [24, 24, 16]
    InstrumentedScheduler._bench_step_prefill(stub)  # warm
    InstrumentedScheduler._bench_step_prefill(stub)  # measured
    measured = calls[2]
    chain = stub._bench_rsc[3]
    assert chain["depth"] == [24, 24, 16]
    # new tokens 48 -> [16, 16, 16]; kv 40 -> [16, 16, 8]; prompt = new + kv.
    assert measured["prompt_lens"] == [32, 32, 24]
    assert measured["expected_kv_read_tokens"] == [16, 16, 8]
    prefix_ids = [stub._bench_synthetic_token_ids(s, 1)[0] for s in chain["salts"]]
    for slot, (prompt, seed_len, total) in enumerate(
        zip(measured["prompt_token_ids_list"], [24, 24, 16], [32, 32, 24])
    ):
        assert prompt[:seed_len] == [prefix_ids[slot]] * seed_len
        assert len(prompt) == total
        assert prompt[seed_len] != prefix_ids[slot], "tail is fresh content"


def test_prefill_real_seed_staging_skips_zero_kv_slots(monkeypatch):
    point = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=25,
        total_kv_read_tokens=32,
        batch_size=3,
        rows=[[9, 0], [8, 16], [8, 16]],
    )
    stub, calls = _realseed_prefill_stub(point, monkeypatch)
    InstrumentedScheduler._bench_step_prefill(stub)  # staging
    chain = stub._bench_rsc[3]
    assert calls[0]["prompt_lens"] == [16, 16], "no empty prompt is injected"
    assert calls[0]["cache_salts"] == chain["salts"][1:]
    assert stub._bench_realseed_ready is not None
    InstrumentedScheduler._bench_step_prefill(stub)  # warm
    InstrumentedScheduler._bench_step_prefill(stub)  # measured
    measured = calls[2]
    assert measured["expected_kv_read_tokens"] == [0, 16, 16]
    assert measured["prompt_lens"] == [9, 24, 24]
    assert len(measured["prompt_token_ids_list"][0]) == 9
    assert stub._bench_sync_pending is True


def test_prefill_real_seed_skips_staging_when_chain_is_deep_enough(monkeypatch):
    point = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=25,
        total_kv_read_tokens=40,
        batch_size=3,
    )
    stub, calls = _realseed_prefill_stub(point, monkeypatch)
    chain = InstrumentedScheduler._bench_realseed_chain(stub, 3)
    chain["depth"] = [64, 64, 64]

    InstrumentedScheduler._bench_step_prefill(stub)

    assert calls == [], "a chain deeper than the point computes nothing"
    assert stub._bench_realseed_ready[0] == _stamped(point)
    assert chain["depth"] == [64, 64, 64]
    assert stub._bench_realseed_staged is False


def test_prefill_real_seed_reuses_chain_across_points_of_same_batch(monkeypatch):
    a = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=25,
        total_kv_read_tokens=40,
        batch_size=3,
    )
    b = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=25,
        total_kv_read_tokens=80,
        batch_size=3,
    )
    c = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=25,
        total_kv_read_tokens=24,
        batch_size=3,
    )
    d = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=20,
        total_kv_read_tokens=40,
        batch_size=2,
    )
    stub, calls = _realseed_prefill_stub(a, monkeypatch, points=[a, b, c, d])
    for _ in range(3):  # a: staging, warm, measured
        InstrumentedScheduler._bench_step_prefill(stub)
    stub._bench_current_point = None  # the measured requests have drained
    InstrumentedScheduler._bench_step_prefill(stub)  # b: staging with the same salts
    chain = stub._bench_rsc[3]
    assert calls[3]["prompt_lens"] == [32, 24, 24]
    assert calls[3]["cache_salts"] == chain["salts"]
    for _ in range(2):
        InstrumentedScheduler._bench_step_prefill(stub)
    assert chain["depth"] == [32, 24, 24]
    stub._bench_current_point = None
    n = len(calls)
    InstrumentedScheduler._bench_step_prefill(stub)  # c: shallower, no staging
    assert len(calls) == n and stub._bench_realseed_staged is False
    InstrumentedScheduler._bench_step_prefill(stub)  # c: warm
    InstrumentedScheduler._bench_step_prefill(stub)  # c: measured
    assert calls[-1]["expected_kv_read_tokens"] == [8, 8, 8]
    assert calls[-1]["cache_salts"] == chain["salts"]
    assert chain["depth"] == [32, 24, 24], "depth is never lowered"
    stub._bench_current_point = None
    InstrumentedScheduler._bench_step_prefill(stub)  # d: other batch size, own chain
    assert calls[-1]["cache_salts"] == [
        "__bench_rsc_bp2_slot0",
        "__bench_rsc_bp2_slot1",
    ]
    assert stub._bench_rsc[2]["depth"] == [0, 0]


def test_prefill_real_seed_staging_failure_skips_point(monkeypatch):
    point = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=25,
        total_kv_read_tokens=40,
        batch_size=3,
    )
    stub, calls = _realseed_prefill_stub(point, monkeypatch)
    stub._bench_inject_prefill = MagicMock(return_value=0)

    InstrumentedScheduler._bench_step_prefill(stub)

    skipped = stub._bench_skipped_points[0]
    assert skipped.reason == "real_seed_injection_failed"
    assert (
        InstrumentedScheduler._kvwarm_seed_regime(stub, skipped.point) == "real_prefix"
    )
    assert getattr(stub, "_bench_realseed_ready", None) is None
    assert stub._bench_current_point is None


def test_prefill_real_seed_explicit_point_failure_raises(monkeypatch):
    point = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=25,
        total_kv_read_tokens=40,
        batch_size=3,
        sample_reasons=["explicit"],
    )
    stub, calls = _realseed_prefill_stub(point, monkeypatch)
    stub._bench_inject_prefill = MagicMock(return_value=0)
    with pytest.raises(RuntimeError, match="real_seed_injection_failed"):
        InstrumentedScheduler._bench_step_prefill(stub)


def test_prefill_real_seed_validation_miss_restages_once_then_skips(monkeypatch):
    point = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=25,
        total_kv_read_tokens=40,
        batch_size=3,
    )
    stub, calls = _realseed_prefill_stub(point, monkeypatch)
    InstrumentedScheduler._bench_step_prefill(stub)  # staging
    InstrumentedScheduler._bench_step_prefill(stub)  # warm
    chain = stub._bench_rsc[3]

    def miss(**kwargs):
        calls.append(kwargs)
        return 0 if "expected_kv_read_tokens" in kwargs else len(kwargs["prompt_lens"])

    stub._bench_inject_prefill = miss
    InstrumentedScheduler._bench_step_prefill(stub)  # measured: hit validation misses
    # Healed: the chain is forgotten and re-staged, the point is parked again.
    assert stub._bench_skipped_points == []
    assert calls[-1] == {
        "prompt_lens": [16, 16, 8],
        "max_tokens": 1,
        "cache_salts": chain["salts"],
    }
    assert stub._bench_realseed_ready[0] == _stamped(point)
    assert stub._bench_realseed_stage == "warm"
    InstrumentedScheduler._bench_step_prefill(stub)  # warm again
    InstrumentedScheduler._bench_step_prefill(stub)  # measured misses again -> skip
    assert stub._bench_skipped_points[0].reason == "real_seed_cache_validation_failed"
    assert (
        InstrumentedScheduler._kvwarm_seed_regime(
            stub, stub._bench_skipped_points[0].point
        )
        == "real_prefix"
    )
    assert stub._bench_current_point is None
    assert stub._bench_realseed_ready is None
    assert stub._bench_sync_pending is False


def test_prefill_real_seed_waits_for_each_shot_to_drain(monkeypatch):
    point = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=25,
        total_kv_read_tokens=40,
        batch_size=3,
    )
    stub, calls = _realseed_prefill_stub(point, monkeypatch)

    def inject(**kwargs):
        calls.append(kwargs)
        for i in range(len(kwargs["prompt_lens"])):
            rid = f"req-{len(calls)}-{i}"
            stub._bench_active_req_ids.add(rid)
            stub.requests[rid] = object()
        return len(kwargs["prompt_lens"])

    stub._bench_inject_prefill = inject
    stub._bench_point_deadline = 0.0
    stub._bench_stop_requested = False
    stub._kvwarm_borrowed_ids = set()
    stub.finish_requests = MagicMock()
    stub._bench_transition_to_timeout_done = lambda: False

    InstrumentedScheduler._bench_step_prefill(stub)  # staging injected
    assert len(calls) == 1
    InstrumentedScheduler._bench_step_prefill(stub)  # requests alive: nothing new
    assert len(calls) == 1 and stub._bench_realseed_stage == "warm"
    stub.requests.clear()  # staging requests finished
    InstrumentedScheduler._bench_step_prefill(stub)  # cleanup + drain requested
    assert stub._bench_drain_pending is True and len(calls) == 1
    InstrumentedScheduler._bench_step_prefill(stub)  # drained: warm shot
    assert len(calls) == 2 and stub._bench_realseed_stage == "measure"


def test_prefill_real_seed_parked_point_finishes_before_stop_boundary(monkeypatch):
    point = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=25,
        total_kv_read_tokens=40,
        batch_size=3,
    )
    stub, calls = _realseed_prefill_stub(point, monkeypatch)
    InstrumentedScheduler._bench_step_prefill(stub)  # staging, point parked
    stub._bench_stop_at_timeout_boundary = MagicMock(return_value=True)
    InstrumentedScheduler._bench_step_prefill(stub)  # warm still runs
    InstrumentedScheduler._bench_step_prefill(stub)  # measured still runs
    assert len(calls) == 3 and stub._bench_sync_pending is True
    stub._bench_stop_at_timeout_boundary.assert_not_called()


def test_prefill_real_seed_staging_content_is_measured_prefix(monkeypatch):
    """The staging prompt is built inside _bench_inject_prefill from the
    slot salt; the measured prefix is built in the pending step from the
    same salt. Both must agree token for token (per DP rank)."""
    for dp_rank in (0, 1):
        created = []

        class FakeRequest:
            def __init__(self, request_id, prompt_token_ids, cache_salt, **kwargs):
                self.request_id = request_id
                self.prompt_token_ids = list(prompt_token_ids)
                self.cache_salt = cache_salt
                created.append(self)

        monkeypatch.setattr(instrumented_scheduler_module, "Request", FakeRequest)
        monkeypatch.setattr(
            instrumented_scheduler_module, "SamplingParams", lambda **kwargs: object()
        )
        point = BenchmarkPoint(
            point_type="prefill",
            total_prefill_tokens=25,
            total_kv_read_tokens=40,
            batch_size=3,
        )
        stub, _ = _realseed_prefill_stub(point, monkeypatch)
        del stub._bench_inject_prefill  # use the real one
        del stub._bench_synthetic_token_ids  # use the real generator
        stub._bench_vocab_size = 1000
        stub._fpm_dp_rank = dp_rank
        stub._bench_block_hasher = None
        stub.add_request = MagicMock()
        stub._bench_cached_kv_read_tokens = lambda req: (
            16 if len(req.prompt_token_ids) > 16 else 8
        )

        InstrumentedScheduler._bench_step_prefill(stub)  # staging
        staged = {r.cache_salt: r.prompt_token_ids for r in created}
        created.clear()
        stub._bench_active_req_ids.clear()  # staging requests finished
        InstrumentedScheduler._bench_step_prefill(stub)  # warm
        stub._bench_active_req_ids.clear()
        InstrumentedScheduler._bench_step_prefill(stub)  # measured
        measured = created[-3:]
        for req, kv, total in zip(measured, [16, 16, 8], [25, 24, 16]):
            assert req.prompt_token_ids[:kv] == staged[req.cache_salt][:kv]
            assert len(req.prompt_token_ids) == total
        assert stub._bench_sync_pending is True


def test_prefill_real_seed_switch_parsing(monkeypatch):
    monkeypatch.delenv("DYN_BENCH_PREFILL_REAL_SEED", raising=False)
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    assert InstrumentedScheduler._bench_realseed_on(stub) is False
    for value in ("on", "1", "true", "ON"):
        monkeypatch.setenv("DYN_BENCH_PREFILL_REAL_SEED", value)
        assert InstrumentedScheduler._bench_realseed_on(stub) is True
    monkeypatch.setenv("DYN_BENCH_PREFILL_REAL_SEED", "off")
    assert InstrumentedScheduler._bench_realseed_on(stub) is False


def _realseed_layout_stub(*specs):
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub.kv_cache_manager = SimpleNamespace(
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(
                    kv_cache_spec=type(spec, (), {})()
                    if isinstance(spec, str)
                    else spec
                )
                for spec in specs
            ]
        )
    )
    return stub


@pytest.mark.parametrize("value", [None, "auto", "AUTO"])
def test_prefill_real_seed_auto_follows_recurrent_state_layout(monkeypatch, value):
    """Synthetic prefix blocks carry no recurrent state, so a hybrid layout
    never hits them; auto seeds real KV there and keeps fake seeding for
    attention-only layouts."""
    if value is None:
        monkeypatch.delenv("DYN_BENCH_PREFILL_REAL_SEED", raising=False)
    else:
        monkeypatch.setenv("DYN_BENCH_PREFILL_REAL_SEED", value)
    state_subclass = type("GatedDeltaStateSpec", (MambaSpec,), {})
    hybrid = _realseed_layout_stub("FullAttentionSpec", "MambaSpec")
    hybrid_subclass = _realseed_layout_stub(
        "FullAttentionSpec", state_subclass.__new__(state_subclass)
    )
    dense = _realseed_layout_stub("FullAttentionSpec", "SlidingWindowSpec")
    assert InstrumentedScheduler._bench_realseed_on(hybrid) is True
    assert InstrumentedScheduler._bench_realseed_on(hybrid_subclass) is True
    assert InstrumentedScheduler._bench_realseed_on(dense) is False


@pytest.mark.parametrize(
    ("value", "expected"), [("off", False), ("0", False), ("on", True)]
)
def test_prefill_real_seed_explicit_value_overrides_layout(
    monkeypatch, value, expected
):
    monkeypatch.setenv("DYN_BENCH_PREFILL_REAL_SEED", value)
    hybrid = _realseed_layout_stub("FullAttentionSpec", "MambaSpec")
    dense = _realseed_layout_stub("FullAttentionSpec")
    assert InstrumentedScheduler._bench_realseed_on(hybrid) is expected
    assert InstrumentedScheduler._bench_realseed_on(dense) is expected


@pytest.mark.parametrize(("value", "expected"), [("auto", False), ("on", True)])
def test_prefill_real_seed_auto_stays_off_under_attention_dp(
    monkeypatch, value, expected
):
    monkeypatch.setenv("DYN_BENCH_PREFILL_REAL_SEED", value)
    hybrid = _realseed_layout_stub("FullAttentionSpec", "MambaSpec")
    hybrid._bench_dp_size = 2
    assert InstrumentedScheduler._bench_realseed_on(hybrid) is expected


def test_seed_regime_for_prefill_rows():
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    base = BenchmarkPoint(
        point_type="prefill", total_prefill_tokens=8, total_kv_read_tokens=16
    )
    assert InstrumentedScheduler._kvwarm_seed_regime(stub, base) == "not_applicable"
    real = replace(base, sample_reasons=["prefill_real_seed"])
    fake = replace(base, sample_reasons=["prefill_fake_prefix"])
    assert InstrumentedScheduler._kvwarm_seed_regime(stub, real) == "real_prefix"
    assert InstrumentedScheduler._kvwarm_seed_regime(stub, fake) == "fake_prefix"
    # The stamp is part of the point digest the DP READY handshake compares,
    # so ranks that disagree on the switch fail loudly instead of mixing.
    assert instrumented_scheduler_module._benchmark_point_digest(
        real
    ) != instrumented_scheduler_module._benchmark_point_digest(base)


def test_bench_inject_prefill_uses_explicit_prompt_token_ids(monkeypatch):
    created = []

    class FakeRequest:
        def __init__(self, request_id, prompt_token_ids, cache_salt, **kwargs):
            self.request_id = request_id
            self.prompt_token_ids = prompt_token_ids
            self.cache_salt = cache_salt
            created.append(self)

    monkeypatch.setattr(instrumented_scheduler_module, "Request", FakeRequest)
    monkeypatch.setattr(
        instrumented_scheduler_module, "SamplingParams", lambda **kwargs: object()
    )
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_seq = 4
    stub._bench_block_hasher = None
    stub._bench_active_req_ids = set()
    stub._bench_synthetic_token_ids = MagicMock(
        side_effect=AssertionError("explicit prompts must bypass salt generation")
    )
    stub.add_request = MagicMock()

    injected = InstrumentedScheduler._bench_inject_prefill(
        stub,
        prompt_lens=[3, 2],
        max_tokens=1,
        cache_salts=["seed-0", "seed-1"],
        prompt_token_ids_list=[(7, 7, 9), [5, 6]],
    )

    assert injected == 2
    assert [r.prompt_token_ids for r in created] == [[7, 7, 9], [5, 6]]
    assert [r.cache_salt for r in created] == ["seed-0", "seed-1"]
    with pytest.raises(ValueError, match="prompt_token_ids_list must match"):
        InstrumentedScheduler._bench_inject_prefill(
            stub, prompt_lens=[3], max_tokens=1, prompt_token_ids_list=[[1], [2]]
        )
    with pytest.raises(ValueError, match="entry length"):
        InstrumentedScheduler._bench_inject_prefill(
            stub, prompt_lens=[3], max_tokens=1, prompt_token_ids_list=[[1, 2]]
        )


def test_prefill_fake_cache_validation_miss_skips_measured_point():
    point = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=25,
        total_kv_read_tokens=40,
        batch_size=3,
    )
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_grid = deque([point])
    stub._bench_config = SimpleNamespace(mode="prefill")
    stub._bench_active_req_ids = set()
    stub._bench_current_point = None
    stub._bench_current_fpms = []
    stub._bench_drain_pending = False
    stub._bench_seq = 0
    stub._bench_hash_block_size = 8
    stub._schedule_times = deque()
    stub._bench_skipped_points = []
    stub.kv_cache_manager = SimpleNamespace(new_step_starts=MagicMock())
    stub._bench_cache_fake_prefixes = MagicMock(return_value=True)
    stub._bench_inject_prefill = MagicMock(return_value=0)

    InstrumentedScheduler._bench_step_prefill(stub)

    assert stub._bench_current_point is None
    assert stub._bench_skipped_points[0].reason == "fake_prefix_cache_validation_failed"
    seed_salts = stub._bench_cache_fake_prefixes.call_args.kwargs["cache_salts"]
    stub._bench_inject_prefill.assert_called_once_with(
        prompt_lens=[25, 24, 16],
        max_tokens=1,
        cache_salts=seed_salts,
        expected_kv_read_tokens=[16, 16, 8],
        content_salts=stub._bench_cache_fake_prefixes.call_args.kwargs["content_salts"],
    )


def test_fake_prefix_cache_allocates_caches_and_releases_blocks(monkeypatch):
    created_requests = []

    class FakeRequest:
        def __init__(self, request_id, prompt_token_ids, cache_salt, **kwargs):
            self.request_id = request_id
            self.prompt_token_ids = prompt_token_ids
            self.cache_salt = cache_salt
            created_requests.append(self)

    monkeypatch.setattr(instrumented_scheduler_module, "Request", FakeRequest)
    monkeypatch.setattr(
        instrumented_scheduler_module, "SamplingParams", lambda **kwargs: object()
    )
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_seq = 4
    stub._bench_block_hasher = None
    stub.kv_cache_manager = SimpleNamespace(
        allocate_slots=MagicMock(side_effect=[object(), object(), object()]),
        free=MagicMock(),
        reset_prefix_cache=MagicMock(return_value=True),
    )

    assert InstrumentedScheduler._bench_cache_fake_prefixes(
        stub,
        prefix_lengths=[16, 16, 8],
        cache_salts=["salt-0", "salt-1", "salt-2"],
    )

    assert [req.request_id for req in created_requests] == [
        "__bench_fake_prefix_4",
        "__bench_fake_prefix_5",
        "__bench_fake_prefix_6",
    ]
    assert [len(req.prompt_token_ids) for req in created_requests] == [16, 16, 8]
    assert stub.kv_cache_manager.allocate_slots.call_args_list == [
        call(
            created_requests[0],
            16,
            full_sequence_must_fit=True,
            has_scheduled_reqs=False,
        ),
        call(
            created_requests[1],
            16,
            full_sequence_must_fit=True,
            has_scheduled_reqs=True,
        ),
        call(
            created_requests[2],
            8,
            full_sequence_must_fit=True,
            has_scheduled_reqs=True,
        ),
    ]
    assert stub.kv_cache_manager.free.call_args_list == [
        call(created_requests[0]),
        call(created_requests[1]),
        call(created_requests[2]),
    ]
    stub.kv_cache_manager.reset_prefix_cache.assert_not_called()
    assert stub._bench_seq == 7


def test_fake_prefix_cache_rolls_back_partial_allocation(monkeypatch):
    class FakeRequest:
        def __init__(self, request_id, **kwargs):
            self.request_id = request_id

    monkeypatch.setattr(instrumented_scheduler_module, "Request", FakeRequest)
    monkeypatch.setattr(
        instrumented_scheduler_module, "SamplingParams", lambda **kwargs: object()
    )
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_seq = 0
    stub._bench_block_hasher = None
    stub.kv_cache_manager = SimpleNamespace(
        allocate_slots=MagicMock(side_effect=[object(), None]),
        free=MagicMock(),
        reset_prefix_cache=MagicMock(return_value=True),
    )

    assert not InstrumentedScheduler._bench_cache_fake_prefixes(
        stub,
        prefix_lengths=[8, 8],
        cache_salts=["salt-0", "salt-1"],
    )

    assert stub.kv_cache_manager.free.call_count == 2
    stub.kv_cache_manager.reset_prefix_cache.assert_called_once_with()
    assert stub._bench_seq == 0


def test_fake_prefix_cache_rolls_back_after_allocation_exception(monkeypatch):
    class FakeRequest:
        def __init__(self, request_id, **kwargs):
            self.request_id = request_id

    monkeypatch.setattr(instrumented_scheduler_module, "Request", FakeRequest)
    monkeypatch.setattr(
        instrumented_scheduler_module, "SamplingParams", lambda **kwargs: object()
    )
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_seq = 0
    stub._bench_block_hasher = None
    stub.kv_cache_manager = SimpleNamespace(
        allocate_slots=MagicMock(side_effect=[object(), RuntimeError("allocate")]),
        free=MagicMock(),
        reset_prefix_cache=MagicMock(return_value=True),
    )

    with pytest.raises(RuntimeError, match="allocate"):
        InstrumentedScheduler._bench_cache_fake_prefixes(
            stub,
            prefix_lengths=[8, 8],
            cache_salts=["salt-0", "salt-1"],
        )

    assert stub.kv_cache_manager.free.call_count == 2
    stub.kv_cache_manager.reset_prefix_cache.assert_called_once_with()
    assert stub._bench_seq == 0


def test_benchmark_clear_prefix_cache_is_required_and_idempotent():
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_prefix_cache_cleared = False
    stub.kv_cache_manager = SimpleNamespace(
        reset_prefix_cache=MagicMock(return_value=True)
    )
    stub.deferred_frees = deque()  # nothing fenced

    assert InstrumentedScheduler._bench_clear_prefix_cache(stub) is True
    assert InstrumentedScheduler._bench_clear_prefix_cache(stub) is True

    stub.kv_cache_manager.reset_prefix_cache.assert_called_once_with()
    assert stub._bench_prefix_cache_cleared is True

    failed = InstrumentedScheduler.__new__(InstrumentedScheduler)
    failed._bench_prefix_cache_cleared = False
    failed.deferred_frees = deque()  # nothing fenced
    failed.kv_cache_manager = SimpleNamespace(
        reset_prefix_cache=MagicMock(return_value=False)
    )
    with pytest.raises(RuntimeError, match="failed to clear synthetic prefix cache"):
        InstrumentedScheduler._bench_clear_prefix_cache(failed)


def test_benchmark_abort_clears_synthetic_prefix_cache_before_deactivation():
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_synchronizer = None
    stub._bench_cleanup_requests = MagicMock()
    stub._bench_clear_prefix_cache = MagicMock()
    stub._bench_write_results = MagicMock()
    stub._bench_deactivate = MagicMock()

    InstrumentedScheduler._bench_abort(stub, RuntimeError("benchmark failed"))

    stub._bench_cleanup_requests.assert_called_once_with()
    # An abort has no later benchmark step to retry from, so it must attempt
    # the reset even while released blocks are still fenced.
    stub._bench_clear_prefix_cache.assert_called_once_with(allow_pending=True)
    stub._bench_write_results.assert_called_once_with()
    stub._bench_deactivate.assert_called_once_with(resume_publisher=True)
    assert stub._bench_grid_error == "benchmark failed"


def test_benchmark_abort_is_fail_closed_when_prefix_cleanup_fails():
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_synchronizer = None
    stub._bench_cleanup_requests = MagicMock()
    stub._bench_clear_prefix_cache = MagicMock(
        side_effect=RuntimeError("cache still referenced")
    )
    stub._bench_write_results = MagicMock()
    stub._bench_deactivate = MagicMock()

    with pytest.raises(RuntimeError, match="synthetic prefix-cache cleanup failed"):
        InstrumentedScheduler._bench_abort(stub, RuntimeError("benchmark failed"))

    stub._bench_write_results.assert_called_once_with()
    stub._bench_deactivate.assert_called_once_with(resume_publisher=False)
    assert "cache still referenced" in stub._bench_grid_error


def test_prefill_batch_validation_is_atomic(monkeypatch):
    created_cache_salts = []

    class FakeRequest:
        def __init__(self, request_id, cache_salt, **kwargs):
            self.request_id = request_id
            self.cache_salt = cache_salt
            created_cache_salts.append(cache_salt)

    monkeypatch.setattr(instrumented_scheduler_module, "Request", FakeRequest)
    monkeypatch.setattr(
        instrumented_scheduler_module, "SamplingParams", lambda **kwargs: object()
    )
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_seq = 4
    stub._bench_block_hasher = None
    stub._bench_active_req_ids = set()
    stub._bench_cached_kv_read_tokens = MagicMock(side_effect=[16, 8, 16])
    stub.add_request = MagicMock()

    injected = InstrumentedScheduler._bench_inject_prefill(
        stub,
        prompt_lens=[40, 41, 42],
        max_tokens=1,
        cache_salts=["seed-0", "seed-1", "seed-2"],
        expected_kv_read_tokens=[16, 16, 16],
    )

    assert injected == 0
    assert created_cache_salts == ["seed-0", "seed-1"]
    assert stub._bench_seq == 4
    assert stub._bench_active_req_ids == set()
    stub.add_request.assert_not_called()


def test_benchmark_output_marks_skipped_kv_point_invalid(tmp_path):
    point = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=24,
        total_kv_read_tokens=16,
    )
    output_path = tmp_path / "benchmark.json"
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_vocab_size = 0
    stub._bench_config = BenchmarkConfig(output_path=str(output_path))
    stub._bench_expected_points = 1
    stub._bench_results = []
    stub._bench_skipped_points = [
        SkippedBenchmarkPoint(point=point, reason="seed_cache_validation_failed")
    ]
    stub._bench_missing_phases = []
    stub.max_num_scheduled_tokens = 40
    stub.max_num_running_reqs = 8
    stub.max_model_len = 128
    stub.block_size = 8
    stub.cache_config = SimpleNamespace(num_gpu_blocks=64)

    InstrumentedScheduler._bench_write_results(stub)

    output = json.loads(output_path.read_text())
    assert output["schema_version"] == 2
    assert output["valid"] is False
    assert output["coverage"] == {
        "expected_points": 1,
        "completed_points": 0,
        "skipped_points": 1,
    }
    assert output["skipped_points"] == [
        {
            "point": point.__dict__,
            "kv_seed_regime": "not_applicable",
            "reason": "seed_cache_validation_failed",
        }
    ]
    assert output["missing_phases"] == []


def test_benchmark_timing_excludes_engine_startup_and_sums_measured_groups(
    monkeypatch, tmp_path
):
    timestamps = iter(["2026-07-10T12:00:00Z", "2026-07-10T12:00:09Z"])
    monotonic_times = iter([100.0, 109.0])
    monkeypatch.setattr(
        instrumented_scheduler_module, "_utc_now_rfc3339", lambda: next(timestamps)
    )
    monkeypatch.setattr(
        instrumented_scheduler_module.time,
        "monotonic",
        lambda: next(monotonic_times),
    )

    output_path = tmp_path / "benchmark.json"
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_vocab_size = 0
    stub._bench_config = BenchmarkConfig(output_path=str(output_path))
    stub._bench_start_monotonic = None
    stub._bench_started_at = None
    stub._bench_completed_at = None
    stub._bench_elapsed_seconds = None
    stub._bench_expected_points = 0
    stub._bench_results = []
    stub._bench_skipped_points = []
    stub._bench_missing_phases = ["prefill"]
    stub._bench_iteration_groups = [{"wall_time": 1.25}, {"wall_time": 2.5}]
    stub.max_num_scheduled_tokens = 40
    stub.max_num_running_reqs = 8
    stub.max_model_len = 128
    stub.block_size = 8
    stub.cache_config = SimpleNamespace(num_gpu_blocks=64)

    InstrumentedScheduler._bench_start_timing(stub)
    InstrumentedScheduler._bench_write_results(stub)

    output = json.loads(output_path.read_text())
    assert output["timing"] == {
        "started_at": "2026-07-10T12:00:00Z",
        "completed_at": "2026-07-10T12:00:09Z",
        "benchmark_elapsed_seconds": 9.0,
        "measured_iteration_seconds": 3.75,
    }


def test_benchmark_soft_timeout_stops_after_saving_current_point(monkeypatch):
    point = BenchmarkPoint(
        point_type="decode",
        benchmark_id=1,
        total_kv_read_tokens=48,
        batch_size=3,
    )
    fpms = [
        {
            "scheduled_requests": {
                "num_decode_requests": 3,
                "sum_decode_kv_tokens": 48,
            }
        }
    ]
    stub = _benchmark_save_stub(point, fpms)
    stub._bench_config = BenchmarkConfig(timeout=1)
    stub._bench_start_monotonic = 0.0
    stub._bench_deadline_monotonic = 1.0
    stub._bench_expected_points = 2
    stub._bench_stop_requested = False
    stub._bench_stop_reason = None
    stub._bench_drain_pending = True
    stub._bench_phase = _BenchPhase.DECODE_SWEEP
    monkeypatch.setattr(instrumented_scheduler_module.time, "monotonic", lambda: 2.0)

    InstrumentedScheduler._bench_save_current_point(stub)

    assert len(stub._bench_results) == 1
    assert stub._bench_stop_requested is True
    assert stub._bench_stop_reason == "timeout"
    assert InstrumentedScheduler._bench_transition_to_timeout_done(stub) is True
    assert stub._bench_phase == _BenchPhase.DONE
    assert stub._bench_drain_pending is False


def test_benchmark_soft_timeout_is_checked_before_next_point(monkeypatch):
    completed_point = BenchmarkPoint(point_type="decode", benchmark_id=1, batch_size=1)
    next_point = BenchmarkPoint(point_type="decode", benchmark_id=2, batch_size=2)
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_config = BenchmarkConfig(timeout=1)
    stub._bench_start_monotonic = 0.0
    stub._bench_deadline_monotonic = 1.0
    stub._bench_expected_points = 2
    stub._bench_results = [
        instrumented_scheduler_module.BenchmarkPointResult(
            point=completed_point, fpms=[]
        )
    ]
    stub._bench_skipped_points = []
    stub._bench_grid = deque([next_point])
    stub._bench_synchronizer = None
    stub._bench_stop_requested = False
    stub._bench_stop_reason = None
    stub._bench_drain_pending = False
    stub._bench_phase = _BenchPhase.DECODE_SWEEP
    monkeypatch.setattr(instrumented_scheduler_module.time, "monotonic", lambda: 2.0)

    assert InstrumentedScheduler._bench_stop_at_timeout_boundary(stub, "decode")

    assert list(stub._bench_grid) == [next_point]
    assert stub._bench_phase == _BenchPhase.DONE
    assert stub._bench_stop_reason == "timeout"


def test_benchmark_done_coordinates_cleanup_and_deactivates_before_publish():
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_phase = _BenchPhase.DONE
    calls = MagicMock()
    stub._bench_start_timing = MagicMock()
    stub._bench_build_grid = MagicMock()
    stub._bench_clear_prefix_cache = MagicMock(return_value=True)  # nothing fenced
    stub._bench_synchronizer = MagicMock()
    stub._bench_finish_timing = MagicMock()
    stub._bench_deactivate = MagicMock()
    stub._bench_write_results = MagicMock()
    calls.attach_mock(stub._bench_clear_prefix_cache, "clear")
    calls.attach_mock(stub._bench_synchronizer.synchronize_cleanup, "sync_cleanup")
    calls.attach_mock(stub._bench_finish_timing, "finish")
    calls.attach_mock(stub._bench_deactivate, "deactivate")
    calls.attach_mock(stub._bench_write_results, "write")

    InstrumentedScheduler._bench_step(stub)

    assert calls.mock_calls == [
        call.clear(),
        call.sync_cleanup(),
        call.finish(),
        call.deactivate(),
        call.write(),
    ]


def test_benchmark_output_marks_timeout_result_partial_and_usable(tmp_path):
    point = BenchmarkPoint(point_type="decode", benchmark_id=1, batch_size=1)
    fpm = {"counter_id": 1, "dp_rank": 0, "wall_time": 0.25}
    output_path = tmp_path / "benchmark.json"
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_vocab_size = 0
    stub._bench_config = BenchmarkConfig(output_path=str(output_path), timeout=1)
    stub._bench_expected_points = 2
    stub._bench_results = [
        instrumented_scheduler_module.BenchmarkPointResult(point=point, fpms=[fpm])
    ]
    stub._bench_iteration_groups = [
        {
            "benchmark_id": 1,
            "point": point.__dict__,
            "expected_dp_ranks": [0],
            "complete": True,
            "wall_time": 0.25,
            "rank_results": [{"dp_rank": 0, "fpms": [fpm]}],
        }
    ]
    stub._bench_skipped_points = []
    stub._bench_missing_phases = []
    stub._bench_stop_reason = "timeout"
    stub._bench_started_at = "2026-07-13T12:00:00Z"
    stub._bench_completed_at = "2026-07-13T12:00:01Z"
    stub._bench_start_monotonic = 0.0
    stub._bench_elapsed_seconds = 1.0
    stub.max_num_scheduled_tokens = 40
    stub.max_num_running_reqs = 8
    stub.max_model_len = 128
    stub.block_size = 8
    stub.cache_config = SimpleNamespace(num_gpu_blocks=64)

    InstrumentedScheduler._bench_write_results(stub)

    output = json.loads(output_path.read_text())
    assert output["status"] == "partial"
    assert output["valid"] is False
    assert output["usable"] is True
    assert output["stop_reason"] == "timeout"
    assert output["coverage"] == {
        "expected_points": 2,
        "completed_points": 1,
        "skipped_points": 0,
    }

    stub._bench_expected_points = 3
    stub._bench_skipped_points = [
        SkippedBenchmarkPoint(
            point=BenchmarkPoint(point_type="decode", benchmark_id=2),
            reason="shape mismatch",
        )
    ]
    InstrumentedScheduler._bench_write_results(stub)
    output_with_skip = json.loads(output_path.read_text())
    assert output_with_skip["status"] == "partial"
    assert output_with_skip["usable"] is False


def test_benchmark_output_marks_requested_empty_phase_invalid(tmp_path):
    output_path = tmp_path / "benchmark.json"
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_vocab_size = 0
    stub._bench_config = BenchmarkConfig(mode="decode", output_path=str(output_path))
    stub._bench_expected_points = 0
    stub._bench_results = []
    stub._bench_skipped_points = []
    stub._bench_missing_phases = ["decode"]
    stub.max_num_scheduled_tokens = 40
    stub.max_num_running_reqs = 8
    stub.max_model_len = 8
    stub.block_size = 16
    stub.cache_config = SimpleNamespace(num_gpu_blocks=64)

    InstrumentedScheduler._bench_write_results(stub)

    output = json.loads(output_path.read_text())
    assert output["coverage"] == {
        "expected_points": 0,
        "completed_points": 0,
        "skipped_points": 0,
    }
    assert output["missing_phases"] == ["decode"]
    assert output["valid"] is False


def _benchmark_save_stub(point: BenchmarkPoint, fpms: list[dict]):
    for fpm in fpms:
        fpm.setdefault("counter_id", point.benchmark_id)
        fpm.setdefault("dp_rank", 0)
        fpm.setdefault("wall_time", 0.01)
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_grid_digest = None
    stub._bench_current_point = point
    stub._bench_current_fpms = fpms
    stub._bench_expected_fpms = 1
    stub._bench_results = []
    stub._bench_iteration_groups = []
    stub._bench_skipped_points = []
    stub._bench_synchronizer = None
    stub._bench_dp_size = 1
    stub._fpm_dp_rank = 0
    return stub


def test_prefill_point_with_measured_kv_mismatch_is_skipped():
    point = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=24,
        total_kv_read_tokens=16,
    )
    stub = _benchmark_save_stub(
        point,
        [
            {
                "scheduled_requests": {
                    "num_prefill_requests": 1,
                    "sum_prefill_tokens": 24,
                    "sum_prefill_kv_tokens": 8,
                }
            }
        ],
    )

    InstrumentedScheduler._bench_save_current_point(stub)

    assert stub._bench_results == []
    assert stub._bench_skipped_points == [
        SkippedBenchmarkPoint(point=point, reason="measured_kv_read_mismatch")
    ]


def test_prefill_point_with_exact_batch_shape_is_saved():
    point = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=24,
        total_kv_read_tokens=48,
        batch_size=3,
    )
    fpms = [
        {
            "scheduled_requests": {
                "num_prefill_requests": 3,
                "sum_prefill_tokens": 24,
                "sum_prefill_kv_tokens": 48,
            }
        }
    ]
    stub = _benchmark_save_stub(point, fpms)

    InstrumentedScheduler._bench_save_current_point(stub)

    assert stub._bench_results == [
        instrumented_scheduler_module.BenchmarkPointResult(point=point, fpms=fpms)
    ]
    assert stub._bench_skipped_points == []
    assert stub._bench_iteration_groups == [
        {
            "benchmark_id": 0,
            "point": point.__dict__,
            "expected_dp_ranks": [0],
            "complete": True,
            "wall_time": 0.01,
            "rank_results": [{"dp_rank": 0, "fpms": fpms}],
        }
    ]


def _decode_point_and_fpm():
    point = BenchmarkPoint(
        point_type="decode",
        benchmark_id=4,
        total_kv_read_tokens=48,
        batch_size=3,
    )
    fpm = {
        "scheduled_requests": {
            "num_decode_requests": 3,
            "sum_decode_kv_tokens": 48,
        }
    }
    return point, fpm


def test_benchmark_point_rejects_multiple_fpms():
    # Two FPMs under one benchmark_id means the point isolation broke: abort.
    point, fpm = _decode_point_and_fpm()
    stub = _benchmark_save_stub(point, [fpm.copy() for _ in range(2)])

    with pytest.raises(RuntimeError, match="exactly one FPM"):
        InstrumentedScheduler._bench_save_current_point(stub)


def test_benchmark_point_with_no_fpm_is_skipped_not_aborted():
    # The deadline passed before a single FPM was recorded (first pass at a
    # fresh giant shape, kernel JIT): a group-synchronized skip, not a sweep abort.
    point, _ = _decode_point_and_fpm()
    stub = _benchmark_save_stub(point, [])

    InstrumentedScheduler._bench_save_current_point(stub)

    assert stub._bench_results == []
    assert stub._bench_skipped_points == [
        SkippedBenchmarkPoint(point=point, reason="no_fpm_before_deadline")
    ]


def test_decode_point_with_no_fpm_stops_waiting_at_deadline(monkeypatch):
    point = BenchmarkPoint(
        point_type="decode",
        benchmark_id=4,
        total_kv_read_tokens=48,
        batch_size=3,
    )
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_drain_if_pending = MagicMock(return_value=False)
    stub._bench_active_req_ids = {"request"}
    stub._bench_current_point = point
    stub._bench_current_fpms = []
    stub._bench_point_deadline = 1.0
    stub._bench_save_current_point = MagicMock(
        side_effect=RuntimeError("exactly one FPM")
    )
    monkeypatch.setattr(instrumented_scheduler_module.time, "monotonic", lambda: 2.0)

    with pytest.raises(RuntimeError, match="exactly one FPM"):
        InstrumentedScheduler._bench_step_decode(stub)
    stub._bench_save_current_point.assert_called_once_with()


def test_prefill_point_with_measured_batch_size_mismatch_is_skipped():
    point = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=48,
        total_kv_read_tokens=32,
        batch_size=3,
    )
    stub = _benchmark_save_stub(
        point,
        [
            {
                "scheduled_requests": {
                    "num_prefill_requests": 2,
                    "sum_prefill_tokens": 48,
                    "sum_prefill_kv_tokens": 32,
                }
            }
        ],
    )

    InstrumentedScheduler._bench_save_current_point(stub)

    assert stub._bench_results == []
    assert stub._bench_skipped_points == [
        SkippedBenchmarkPoint(point=point, reason="measured_batch_size_mismatch")
    ]


def test_decode_point_with_exact_shape_is_saved():
    point = BenchmarkPoint(point_type="decode", total_kv_read_tokens=48, batch_size=3)
    fpms = [
        {
            "scheduled_requests": {
                "num_decode_requests": 3,
                "sum_decode_kv_tokens": 48,
            }
        }
    ]
    stub = _benchmark_save_stub(point, fpms)

    InstrumentedScheduler._bench_save_current_point(stub)

    assert stub._bench_results == [
        instrumented_scheduler_module.BenchmarkPointResult(point=point, fpms=fpms)
    ]
    assert stub._bench_skipped_points == []


def test_decode_point_with_measured_batch_size_mismatch_is_skipped():
    point = BenchmarkPoint(point_type="decode", total_kv_read_tokens=48, batch_size=3)
    stub = _benchmark_save_stub(
        point,
        [
            {
                "scheduled_requests": {
                    "num_decode_requests": 2,
                    "sum_decode_kv_tokens": 32,
                }
            }
        ],
    )

    InstrumentedScheduler._bench_save_current_point(stub)

    assert stub._bench_results == []
    assert stub._bench_skipped_points == [
        SkippedBenchmarkPoint(point=point, reason="measured_batch_size_mismatch")
    ]


def test_decode_point_with_measured_context_mismatch_is_skipped():
    point = BenchmarkPoint(point_type="decode", total_kv_read_tokens=48, batch_size=3)
    stub = _benchmark_save_stub(
        point,
        [
            {
                "scheduled_requests": {
                    "num_decode_requests": 3,
                    "sum_decode_kv_tokens": 47,
                }
            }
        ],
    )

    InstrumentedScheduler._bench_save_current_point(stub)

    assert stub._bench_results == []
    assert stub._bench_skipped_points == [
        SkippedBenchmarkPoint(point=point, reason="measured_decode_context_mismatch")
    ]


def test_zero_request_decode_injection_is_skipped_immediately():
    point = BenchmarkPoint(point_type="decode", total_kv_read_tokens=48, batch_size=3)
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_drain_if_pending = MagicMock(return_value=False)
    stub._bench_active_req_ids = set()
    stub._bench_grid = deque([point])
    stub._bench_current_point = None
    stub._bench_current_fpms = []
    stub._bench_skipped_points = []
    stub.deferred_frees = deque()  # nothing fenced
    stub._bench_cleanup_requests = MagicMock()
    stub._bench_inject_fake_decode = MagicMock(
        return_value=SimpleNamespace(total_num_scheduled_tokens=0)
    )

    output = InstrumentedScheduler._bench_step_decode(stub)

    assert output is None
    assert stub._bench_current_point is None
    # The fake-injection path stamps the KV seed regime before skipping.
    expected_point = replace(point, sample_reasons=["kvwarm_fake_fallback"])
    assert stub._bench_skipped_points == [
        SkippedBenchmarkPoint(point=expected_point, reason="decode_injection_failed")
    ]
    # The admission step is injected one token short of the coordinate.
    stub._bench_inject_fake_decode.assert_called_once_with([15, 15, 15])
    stub._bench_cleanup_requests.assert_called_once_with()


# ---------------------------------------------------------------------------
# Steady-state decode measurement (two-step points)
# ---------------------------------------------------------------------------


def _steady_injection_stub(point: BenchmarkPoint):
    """Populate only what the injection branch of ``_bench_step_decode``
    reads; the injection itself is captured."""
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_drain_pending = False
    stub._bench_active_req_ids = set()
    stub._bench_grid = deque([point])
    stub._bench_current_point = None
    stub._bench_current_fpms = []
    stub.deferred_frees = deque()  # nothing fenced
    stub._bench_stop_at_timeout_boundary = MagicMock(return_value=False)
    stub._bench_inject_fake_decode = MagicMock(
        return_value=SimpleNamespace(total_num_scheduled_tokens=point.batch_size)
    )
    return stub


def test_decode_injection_admits_one_token_short():
    point = BenchmarkPoint(
        point_type="decode", benchmark_id=5, total_kv_read_tokens=128, batch_size=2
    )
    stub = _steady_injection_stub(point)

    output = InstrumentedScheduler._bench_step_decode(stub)

    assert output is not None
    stub._bench_inject_fake_decode.assert_called_once_with([63, 63])
    assert stub._bench_admission_kv_tokens == 126
    assert stub._bench_extra_steps_left == 1
    assert stub._bench_expected_fpms == 2
    # No clamping: the point keeps its grid coordinate.
    assert stub._bench_current_point.total_kv_read_tokens == 128
    assert "context_clamped" not in stub._bench_current_point.sample_reasons
    assert stub._bench_sync_pending is True


def test_decode_ctx1_point_is_clamped_and_recorded_at_measured_coordinate():
    # total_kv == batch_size means every request targets a 1-token context,
    # which cannot give up a token for the admission step.
    point = BenchmarkPoint(
        point_type="decode", benchmark_id=6, total_kv_read_tokens=4, batch_size=4
    )
    stub = _steady_injection_stub(point)

    output = InstrumentedScheduler._bench_step_decode(stub)

    assert output is not None
    stub._bench_inject_fake_decode.assert_called_once_with([1, 1, 1, 1])
    assert stub._bench_admission_kv_tokens == 4
    # The steady step reads ctx=2 per request; the point is recorded at the
    # coordinate it actually measures.
    assert stub._bench_current_point.total_kv_read_tokens == 8
    assert "context_clamped" in stub._bench_current_point.sample_reasons
    assert stub._bench_current_point.benchmark_id == 6


def test_steady_step_dispatch_then_wait_then_save():
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_drain_pending = False
    stub._bench_active_req_ids = {"__bench_0"}
    stub._bench_current_fpms = []
    stub._bench_extra_steps_left = 1
    stub._bench_expected_fpms = 2
    stub._bench_point_deadline = 0.0
    steady_output = object()
    stub._bench_make_steady_step = MagicMock(return_value=steady_output)

    assert InstrumentedScheduler._bench_step_decode(stub) is steady_output
    assert stub._bench_extra_steps_left == 0

    # Only the admission FPM has arrived: keep waiting, no save.
    stub._bench_save_current_point = MagicMock()
    stub._bench_current_fpms = [{"admission": True}]
    assert InstrumentedScheduler._bench_step_decode(stub) is None
    stub._bench_save_current_point.assert_not_called()

    # Second (steady) FPM arrived: save and enter drain.
    stub._bench_current_fpms = [{"admission": True}, {"steady": True}]
    stub._bench_cleanup_requests = MagicMock()
    stub._bench_transition_to_timeout_done = MagicMock(return_value=False)
    assert InstrumentedScheduler._bench_step_decode(stub) is None
    stub._bench_save_current_point.assert_called_once_with()
    assert stub._bench_drain_pending is True


def test_steady_step_unavailable_waits_out_the_deadline():
    import time

    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_drain_pending = False
    stub._bench_active_req_ids = {"__bench_0"}
    stub._bench_current_fpms = [{"admission": True}]
    stub._bench_extra_steps_left = 1
    stub._bench_expected_fpms = 2
    stub._bench_point_deadline = 0.0  # no deadline yet -> not timed out
    stub._bench_make_steady_step = MagicMock(return_value=None)
    stub._bench_save_current_point = MagicMock()

    # Builder failed: no dispatch, no save, state intact for a retry.
    assert InstrumentedScheduler._bench_step_decode(stub) is None
    stub._bench_save_current_point.assert_not_called()
    assert stub._bench_extra_steps_left == 1

    # Once the deadline passes, the point flows into the normal save path
    # (where the admission-only FPM fails shape validation and the group
    # skips together).
    stub._bench_point_deadline = time.monotonic() - 1.0
    stub._bench_cleanup_requests = MagicMock()
    stub._bench_transition_to_timeout_done = MagicMock(return_value=False)
    assert InstrumentedScheduler._bench_step_decode(stub) is None
    stub._bench_save_current_point.assert_called_once_with()


def test_make_steady_step_builds_production_shaped_output():
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    requests = [
        SimpleNamespace(
            request_id=f"__bench_{index}",
            num_computed_tokens=63 + index,
            num_output_tokens=0,
            num_output_placeholders=1,
            is_finished=lambda: False,
        )
        for index in range(2)
    ]
    stub.running = requests
    stub._bench_active_req_ids = {r.request_id for r in requests}
    blocks = MagicMock()
    blocks.get_block_ids.return_value = None
    kv = MagicMock()
    kv.allocate_slots.return_value = blocks
    kv.num_kv_cache_groups = 1
    stub.kv_cache_manager = kv
    stub.num_lookahead_tokens = 0
    stub.needs_kv_cache_zeroing = False
    stub.finished_req_ids = set()
    stub.connector = None
    stub.ec_connector = None

    output = InstrumentedScheduler._bench_make_steady_step(stub)

    assert output.scheduled_new_reqs == []
    cached = output.scheduled_cached_reqs
    assert cached.req_ids == ["__bench_0", "__bench_1"]
    assert cached.new_token_ids == []
    assert cached.num_computed_tokens == [63, 64]
    assert cached.num_output_tokens == [1, 1]
    assert output.total_num_scheduled_tokens == 2
    assert output.num_scheduled_tokens == {"__bench_0": 1, "__bench_1": 1}
    kv.allocate_slots.assert_any_call(
        requests[0], 1, num_lookahead_tokens=0, delay_cache_blocks=True
    )
    blocks.get_block_ids.assert_called_with(allow_none=True)


def test_make_steady_step_returns_none_when_kv_exhausted():
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    request = SimpleNamespace(
        request_id="__bench_0",
        num_computed_tokens=63,
        num_output_tokens=0,
        num_output_placeholders=1,
        is_finished=lambda: False,
    )
    stub.running = [request]
    stub._bench_active_req_ids = {"__bench_0"}
    kv = MagicMock()
    kv.allocate_slots.return_value = None
    stub.kv_cache_manager = kv
    stub.num_lookahead_tokens = 0

    assert InstrumentedScheduler._bench_make_steady_step(stub) is None


def _steady_fpm(sum_kv: int, batch: int, bench_id: int = 1, rank: int = 0) -> dict:
    return {
        "counter_id": bench_id,
        "dp_rank": rank,
        "wall_time": 1.0,
        "scheduled_requests": {
            "num_decode_requests": batch,
            "sum_decode_kv_tokens": sum_kv,
        },
    }


def test_save_records_only_the_steady_fpm():
    point = BenchmarkPoint(
        point_type="decode", benchmark_id=1, total_kv_read_tokens=128, batch_size=2
    )
    admission = _steady_fpm(126, 2)
    steady = _steady_fpm(128, 2)
    stub = _benchmark_save_stub(point, [admission, steady])
    stub._bench_expected_fpms = 2

    InstrumentedScheduler._bench_save_current_point(stub)

    assert len(stub._bench_results) == 1
    # the kept sample is marked as a recorded steady step
    (fpm,) = stub._bench_results[0].fpms
    assert {k: v for k, v in fpm.items() if k != "benchmark_measurement"} == {
        **steady,
        "kvwarm_steady_sample": True,
    }
    assert fpm["benchmark_measurement"]["estimate"]["raw_sample_indices"] == [1]
    assert stub._bench_skipped_points == []


def test_save_admission_only_fpm_becomes_validation_skip():
    point = BenchmarkPoint(
        point_type="decode", benchmark_id=1, total_kv_read_tokens=128, batch_size=2
    )
    stub = _benchmark_save_stub(point, [_steady_fpm(126, 2)])
    stub._bench_expected_fpms = 2  # steady FPM never arrived

    InstrumentedScheduler._bench_save_current_point(stub)

    assert stub._bench_results == []
    assert stub._bench_skipped_points == [
        SkippedBenchmarkPoint(point=point, reason="measured_decode_context_mismatch")
    ]


@pytest.mark.timeout(60)
def test_two_step_group_skip_traverses_barrier_without_deadlock():
    """One rank misses its steady FPM while the other has both: the short
    rank must still enter collect_result so the whole group leaves the
    barrier together and skips the point consistently."""
    import time

    endpoint = f"inproc://benchmark-sync-{uuid.uuid4().hex}"
    rank0 = instrumented_scheduler_module._BenchmarkSynchronizer(
        dp_rank=0, dp_size=2, master_ip="unused", port=0, timeout=5, endpoint=endpoint
    )
    rank1 = instrumented_scheduler_module._BenchmarkSynchronizer(
        dp_rank=1, dp_size=2, master_ip="unused", port=0, timeout=5, endpoint=endpoint
    )
    point = BenchmarkPoint(
        point_type="decode", benchmark_id=1, total_kv_read_tokens=128, batch_size=2
    )

    def build(rank, synchronizer, fpms):
        stub = _benchmark_save_stub(point, fpms)
        stub._bench_expected_fpms = 2
        stub._bench_synchronizer = synchronizer
        stub._bench_dp_size = 2
        stub._fpm_dp_rank = rank
        stub._bench_deadline_monotonic = time.monotonic() + 30.0
        return stub

    # rank0 timed out with only the admission FPM; rank1 got both.
    stub0 = build(0, rank0, [_steady_fpm(126, 2, rank=0)])
    stub1 = build(1, rank1, [_steady_fpm(126, 2, rank=1), _steady_fpm(128, 2, rank=1)])

    errors: dict[int, Exception] = {}

    def save(rank, stub):
        try:
            InstrumentedScheduler._bench_save_current_point(stub)
        except Exception as error:  # pragma: no cover - failure diagnostics
            errors[rank] = error

    follower = threading.Thread(target=save, args=(1, stub1))
    follower.start()
    try:
        save(0, stub0)
        follower.join(timeout=10)
        assert not follower.is_alive(), "rank1 deadlocked in collect_result"
    finally:
        rank1.close()
        rank0.close()

    assert errors == {}
    for stub in (stub0, stub1):
        assert stub._bench_results == []
        assert [s.reason for s in stub._bench_skipped_points] == [
            "measured_decode_context_mismatch"
        ]


def test_steady_fpm_gate_only_fires_for_two_step_decode_points():
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._last_update_time = 100.0
    stub._bench_current_point = BenchmarkPoint(point_type="decode")
    stub._bench_expected_fpms = 2
    stub._bench_current_fpms = [{"admission": True}]
    assert InstrumentedScheduler._bench_steady_fpm_expected(stub) is True

    stub._bench_current_fpms = []  # admission FPM not recorded yet
    assert InstrumentedScheduler._bench_steady_fpm_expected(stub) is False

    stub._bench_current_fpms = [{"admission": True}]
    stub._bench_expected_fpms = 1  # single-step point
    assert InstrumentedScheduler._bench_steady_fpm_expected(stub) is False

    stub._bench_expected_fpms = 2
    stub._bench_current_point = BenchmarkPoint(point_type="prefill")
    assert InstrumentedScheduler._bench_steady_fpm_expected(stub) is False

    stub._bench_current_point = BenchmarkPoint(point_type="decode")
    stub._last_update_time = 0.0  # previous update was an empty step
    assert InstrumentedScheduler._bench_steady_fpm_expected(stub) is False


# ---------------------------------------------------------------------------
# Synthetic-prompt randomization (salt-paired random token ids)
# ---------------------------------------------------------------------------


def _vocab_stub(vocab_size: int, dp_rank: int = 0):
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_vocab_size = vocab_size
    stub._fpm_dp_rank = dp_rank
    return stub


def test_synthetic_token_ids_are_salt_deterministic_and_in_vocab():
    stub = _vocab_stub(151_000)

    first = InstrumentedScheduler._bench_synthetic_token_ids(stub, "salt-a", 64)
    second = InstrumentedScheduler._bench_synthetic_token_ids(stub, "salt-a", 64)
    other = InstrumentedScheduler._bench_synthetic_token_ids(stub, "salt-b", 64)

    assert first == second, "same salt must reproduce the same sequence"
    assert first != other
    assert all(1 <= token < 151_000 for token in first)
    assert len(set(first)) > 1, "prompts must not be constant"


def test_synthetic_token_ids_prefix_stability_pairs_seed_with_request():
    """The fake prefix-cache pairing invariant: the seed request draws
    ``prefix_tokens`` ids and the measuring request draws its full prompt
    from the SAME salt, so the seed must be a strict prefix of the prompt --
    otherwise the block hashes cannot match and every kv>0 point dies with
    ``fake_prefix_cache_validation_failed``."""
    stub = _vocab_stub(151_000)

    seed = InstrumentedScheduler._bench_synthetic_token_ids(stub, "pair-salt", 48)
    prompt = InstrumentedScheduler._bench_synthetic_token_ids(stub, "pair-salt", 320)

    assert prompt[:48] == seed


def test_synthetic_token_ids_decorrelate_across_dp_ranks():
    """Lockstep keeps salts identical on every attention-DP rank; the rank
    must be mixed into the seed so DEP expert routing is not fed the same
    token stream N times over."""
    rank0 = _vocab_stub(151_000, dp_rank=0)
    rank1 = _vocab_stub(151_000, dp_rank=1)

    tokens0 = InstrumentedScheduler._bench_synthetic_token_ids(rank0, "same", 64)
    tokens1 = InstrumentedScheduler._bench_synthetic_token_ids(rank1, "same", 64)

    assert tokens0 != tokens1


def test_synthetic_token_ids_fall_back_to_zeros_without_vocab():
    for vocab_size in (0, 1):
        stub = _vocab_stub(vocab_size)
        tokens = InstrumentedScheduler._bench_synthetic_token_ids(stub, "s", 8)
        assert tokens == [0] * 8
    # Stubs without the attribute (legacy construction paths) also fall back.
    bare = InstrumentedScheduler.__new__(InstrumentedScheduler)
    assert InstrumentedScheduler._bench_synthetic_token_ids(bare, "s", 4) == [0] * 4


def test_seed_and_measuring_request_share_block_hashes():
    """End-to-end pairing through vLLM's real block hasher: the seeded
    prefix request and the (longer) measuring request must produce identical
    hashes for every full prefix block, with the same cache salt."""
    block_size = 16
    caching_hash_fn = instrumented_scheduler_module.get_hash_fn_by_name("sha256")
    instrumented_scheduler_module.init_none_hash(caching_hash_fn)
    hasher = instrumented_scheduler_module.get_request_block_hasher(
        block_size, caching_hash_fn
    )
    stub = _vocab_stub(151_000)
    salt = "block-hash-salt"
    prefix_tokens = 64  # 4 full blocks
    prompt_len = 128

    seed_req = instrumented_scheduler_module.Request(
        request_id="__bench_fake_prefix_0",
        prompt_token_ids=InstrumentedScheduler._bench_synthetic_token_ids(
            stub, salt, prefix_tokens
        ),
        sampling_params=instrumented_scheduler_module.SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=hasher,
        cache_salt=salt,
    )
    measuring_req = instrumented_scheduler_module.Request(
        request_id="__bench_0",
        prompt_token_ids=InstrumentedScheduler._bench_synthetic_token_ids(
            stub, salt, prompt_len
        ),
        sampling_params=instrumented_scheduler_module.SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=hasher,
        cache_salt=salt,
    )

    seed_hashes = list(seed_req.block_hashes)
    measuring_hashes = list(measuring_req.block_hashes)
    assert len(seed_hashes) == prefix_tokens // block_size
    assert measuring_hashes[: len(seed_hashes)] == seed_hashes


def test_kvwarm_point_need_is_one_plus_repeats(monkeypatch):
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    # Admission writes at the injected length, then one steady write per
    # repeated step: default repeats 3 -> need 4. The figure does not depend
    # on the point, because every real-KV point runs the repeats.
    assert InstrumentedScheduler._kvwarm_point_need(stub) == 4
    monkeypatch.setenv("DYN_BENCH_GIANT_KV_REPEATS", "5")
    assert InstrumentedScheduler._kvwarm_point_need(stub) == 6
    # Repeats floor at one steady step: two positions at minimum.
    monkeypatch.setenv("DYN_BENCH_GIANT_KV_REPEATS", "0")
    assert InstrumentedScheduler._kvwarm_point_need(stub) == 2


def test_kvwarm_covers_requires_ready_chains_deep_enough():
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._kvwarm_plan = {2: 100}
    stub._kvwarm_building = False
    stub._kvwarm_stage_batch = 2
    stub._kvwarm_chain_ids = ["c0", "c1"]
    stub._kvwarm_chain_prompts = {"c0": [1] * 50, "c1": [1] * 50}
    point = SimpleNamespace(batch_size=2, total_kv_read_tokens=10_000)
    # injected + need (1 + default repeats 3) must fit inside every chain's
    # prompt depth.
    assert InstrumentedScheduler._kvwarm_covers(stub, point, [46, 46])
    assert not InstrumentedScheduler._kvwarm_covers(stub, point, [47, 46])
    # A fleet still under construction never covers.
    stub._kvwarm_building = True
    assert not InstrumentedScheduler._kvwarm_covers(stub, point, [10, 10])
    stub._kvwarm_building = False
    # Fewer live chains than the point's batch never covers.
    wide = SimpleNamespace(batch_size=3, total_kv_read_tokens=10_000)
    assert not InstrumentedScheduler._kvwarm_covers(stub, wide, [10, 10, 10])


def _kvwarm_text_stub():
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_grid_digest = "grid-digest"
    stub._fpm_dp_rank = 0
    stub._kvwarm_load_texts = lambda: ["alpha", "bravo", "charlie", "delta"]
    stub._kvwarm_tokenizer = lambda: SimpleNamespace(
        encode=lambda text, add_special_tokens=False: [ord(c) for c in text]
    )
    return stub


def test_kvwarm_chain_tokens_are_deterministic_and_extend_monotonically():
    first = InstrumentedScheduler._kvwarm_chain_token_ids(_kvwarm_text_stub(), 1, 6)
    again = InstrumentedScheduler._kvwarm_chain_token_ids(_kvwarm_text_stub(), 1, 6)
    assert first == again and len(first) >= 6
    # Deepening the same chain only extends: the shallow draw stays a strict
    # prefix (prefix-cache generational extension depends on this).
    stub = _kvwarm_text_stub()
    shallow = InstrumentedScheduler._kvwarm_chain_token_ids(stub, 2, 4)
    deep = InstrumentedScheduler._kvwarm_chain_token_ids(stub, 2, 12)
    assert deep[: len(shallow)] == shallow
    other = InstrumentedScheduler._kvwarm_chain_token_ids(_kvwarm_text_stub(), 3, 6)
    assert other != first


def test_synthetic_content_pool_windows_share_prefix_across_lengths(monkeypatch):
    monkeypatch.setenv("DYN_BENCH_PREFILL_CONTENT", "sharegpt")
    monkeypatch.delenv("DYN_BENCH_POOL_TAG", raising=False)
    monkeypatch.delenv("DYN_BENCH_CONTENT_SEED", raising=False)
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_vocab_size = 1_000
    stub._fpm_dp_rank = 0
    stub._bench_prefill_pool = list(range(1, 1_001))
    short = InstrumentedScheduler._bench_synthetic_token_ids(stub, "s", 48)
    long = InstrumentedScheduler._bench_synthetic_token_ids(stub, "s", 320)
    # Window start depends only on the seed: any two lengths are strict
    # prefixes -- the invariant the fake prefix-cache pairing relies on.
    assert long[:48] == short
    # Wrap-around past the pool end preserves both length and the invariant.
    wrapped = InstrumentedScheduler._bench_synthetic_token_ids(stub, "s", 1_500)
    assert len(wrapped) == 1_500 and wrapped[:320] == long


def test_synthetic_content_chain_mode_routes_through_kvwarm_chains(monkeypatch):
    monkeypatch.setenv("DYN_BENCH_PREFILL_CONTENT", "sharegpt_chain")
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_vocab_size = 1_000
    stub._fpm_dp_rank = 0
    seen = []
    stub._kvwarm_chain_token_ids = lambda idx, depth: (
        seen.append((idx, depth)) or [7] * depth
    )
    out = InstrumentedScheduler._bench_synthetic_token_ids(stub, "salt", 9)
    assert out == [7] * 9
    ((idx, depth),) = seen
    # Derived chain indices stay clear of the grid's own chain range and are
    # deterministic per seed.
    assert depth == 9 and 20_000_000 <= idx < 21_000_000
    InstrumentedScheduler._bench_synthetic_token_ids(stub, "salt", 9)
    assert seen[1] == (idx, 9)


def test_content_pool_is_built_once_and_guards_small_datasets(monkeypatch):
    monkeypatch.setenv("DYN_BENCH_PREFILL_CONTENT", "sharegpt")
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_vocab_size = 1_000
    stub._fpm_dp_rank = 0
    calls = []
    stub._kvwarm_load_texts = lambda: calls.append(1) or ["x" * 5_000]
    stub._kvwarm_tokenizer = lambda: SimpleNamespace(
        encode=lambda text, add_special_tokens=False: [1] * len(text)
    )
    InstrumentedScheduler._bench_synthetic_token_ids(stub, "a", 16)
    InstrumentedScheduler._bench_synthetic_token_ids(stub, "b", 16)
    assert calls == [1]
    tiny = InstrumentedScheduler.__new__(InstrumentedScheduler)
    tiny._bench_vocab_size = 1_000
    tiny._fpm_dp_rank = 0
    tiny._kvwarm_load_texts = lambda: ["too small"]
    tiny._kvwarm_tokenizer = lambda: SimpleNamespace(
        encode=lambda text, add_special_tokens=False: [1] * len(text)
    )
    with pytest.raises(RuntimeError, match="pool too small"):
        InstrumentedScheduler._bench_synthetic_token_ids(tiny, "a", 16)


def test_kvwarm_decode_reorder_pins_warmup_replicas_first():
    real = [
        BenchmarkPoint(point_type="decode", total_kv_read_tokens=kv, batch_size=b)
        for b, kv in ((8, 128), (8, 4096), (16, 256))
    ]
    replica = replace(real[0], sample_reasons=["eager_warmup"])
    ordered = InstrumentedScheduler._kvwarm_order_decode_points([*real, replica])
    assert ordered[0] is replica
    assert [(p.batch_size, p.total_kv_read_tokens) for p in ordered[1:]] == [
        (16, 256),
        (8, 4096),
        (8, 128),
    ]


def test_eager_warmup_points_dedupe_and_flag():
    EAGER_WARMUP_REASON = instrumented_scheduler_module.EAGER_WARMUP_REASON
    grid = [
        BenchmarkPoint(
            point_type="decode",
            batch_size=513,
            total_kv_read_tokens=513,
            expected_capture_size=None,
        ),
        BenchmarkPoint(
            point_type="decode",
            batch_size=513,
            total_kv_read_tokens=2048,
            expected_capture_size=None,
        ),
        BenchmarkPoint(
            point_type="decode",
            batch_size=512,
            total_kv_read_tokens=512,
            expected_capture_size=512,
        ),
        BenchmarkPoint(
            point_type="prefill",
            batch_size=1,
            total_prefill_tokens=1024,
            total_kv_read_tokens=0,
            expected_capture_size=None,
        ),
        BenchmarkPoint(
            point_type="prefill",
            batch_size=2,
            total_prefill_tokens=1024,
            total_kv_read_tokens=4096,
            expected_capture_size=None,
        ),
        BenchmarkPoint(
            point_type="prefill",
            batch_size=1,
            total_prefill_tokens=256,
            total_kv_read_tokens=0,
            expected_capture_size=256,
        ),
    ]
    stub = SimpleNamespace(_bench_grid=grid)
    replicas = InstrumentedScheduler._bench_eager_warmup_points(stub)

    assert [(p.point_type, p.batch_size, p.total_prefill_tokens) for p in replicas] == [
        ("decode", 513, 0),
        ("prefill", 1, 1024),
    ]
    assert all(p.sample_reasons == [EAGER_WARMUP_REASON] for p in replicas)
    # originals untouched
    assert all(EAGER_WARMUP_REASON not in p.sample_reasons for p in grid)


def test_warmup_replica_with_failed_validation_is_discarded_not_skipped():
    """A warmup replica whose FPM fails shape validation must be discarded:
    recording it in skipped_points would mark the whole artifact unusable
    even though every real measurement succeeded."""
    point = BenchmarkPoint(
        point_type="decode",
        benchmark_id=9,
        total_kv_read_tokens=48,
        batch_size=3,
        sample_reasons=[instrumented_scheduler_module.EAGER_WARMUP_REASON],
    )
    stub = _benchmark_save_stub(
        point,
        [
            {
                "scheduled_requests": {
                    "num_decode_requests": 3,
                    "sum_decode_kv_tokens": 47,  # mismatch -> validation failure
                }
            }
        ],
    )

    InstrumentedScheduler._bench_save_current_point(stub)

    assert stub._bench_results == []
    assert stub._bench_skipped_points == []
    assert stub._bench_current_point is None
    record = stub._bench_warmup_evidence[0]
    assert record.kind == "eager_shape"
    assert record.status == "failed"
    assert record.requested_shape["total_kv_read_tokens"] == 48
    assert record.validation == {
        "status": "failed",
        "reason": "measured_decode_context_mismatch",
        "scope": "attention_dp_group",
        "failed_dp_rank": 0,
    }


def test_warmup_replica_injection_failure_is_discarded_not_skipped():
    """A warmup replica that dies BEFORE producing an FPM (decode injection
    shortfall) must also stay out of skipped-point accounting: every
    ``_bench_skip_point`` caller shares the central warmup exemption."""
    point = BenchmarkPoint(
        point_type="decode",
        benchmark_id=9,
        total_kv_read_tokens=48,
        batch_size=3,
        sample_reasons=[instrumented_scheduler_module.EAGER_WARMUP_REASON],
    )
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_drain_if_pending = MagicMock(return_value=False)
    stub._bench_active_req_ids = set()
    stub._bench_grid = deque([point])
    stub._bench_current_point = None
    stub._bench_current_fpms = []
    stub._bench_skipped_points = []
    stub._bench_results = []
    stub.deferred_frees = deque()  # nothing fenced
    stub._bench_cleanup_requests = MagicMock()
    stub._bench_inject_fake_decode = MagicMock(
        return_value=SimpleNamespace(total_num_scheduled_tokens=0)
    )

    output = InstrumentedScheduler._bench_step_decode(stub)

    assert output is None
    assert stub._bench_current_point is None
    assert stub._bench_skipped_points == []
    stub._bench_cleanup_requests.assert_called_once_with()
    record = stub._bench_warmup_evidence[0]
    assert record.status == "failed"
    assert record.validation == {
        "status": "not_performed",
        "reason": "decode_injection_failed",
    }


def test_skip_point_exempts_warmup_replicas_on_every_path():
    """The exemption lives in ``_bench_skip_point`` itself, so fake-prefix,
    injection, and validation failures are all covered; real points still
    book a skipped entry."""
    warmup = BenchmarkPoint(
        point_type="prefill",
        benchmark_id=1,
        total_prefill_tokens=64,
        batch_size=1,
        sample_reasons=[instrumented_scheduler_module.EAGER_WARMUP_REASON],
    )
    real = BenchmarkPoint(
        point_type="prefill",
        benchmark_id=2,
        total_prefill_tokens=64,
        batch_size=1,
    )
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_skipped_points = []
    stub._bench_results = []

    for reason in (
        "fake_prefix_cache_allocation_failed",
        "prefill_injection_failed",
        "measured_batch_size_mismatch",
    ):
        InstrumentedScheduler._bench_skip_point(stub, warmup, reason)
    assert stub._bench_skipped_points == []

    InstrumentedScheduler._bench_skip_point(stub, real, "prefill_injection_failed")
    assert stub._bench_skipped_points == [
        SkippedBenchmarkPoint(point=real, reason="prefill_injection_failed")
    ]


@pytest.mark.parametrize("injected", [0, 1])
def test_global_warmup_records_completion_without_claiming_configured_steps(injected):
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_config = BenchmarkConfig(warmup_iterations=5)
    stub._bench_results = []
    stub._bench_active_req_ids = set()
    stub._bench_current_fpms = []
    stub._bench_cleanup_requests = MagicMock()
    stub.requests = {}

    def inject(**_kwargs):
        if injected:
            stub._bench_active_req_ids.add("warmup")
        return injected

    stub._bench_inject_prefill = inject
    stub._bench_step_warmup()
    record = stub._bench_warmup_evidence[0]
    assert record.requested_shape == {"prompt_lengths": [256], "max_tokens": 5}
    if injected:
        # One completed prefill can terminate on EOS; configured max_tokens=5
        # is not evidence of five decode forwards having run.
        scheduled = instrumented_scheduler_module.ScheduledRequestMetrics(
            num_prefill_requests=1, sum_prefill_tokens=256
        )
        stub._bench_forward_index = 1
        stub._bench_observe_warmup(scheduled)
        stub._bench_step_warmup()
        assert record.status == "completed"
        assert record.observed_forward_count == 1
        assert record.first_scheduled_requests.sum_prefill_tokens == 256
        assert record.last_scheduled_requests.num_decode_requests == 0
        assert record.forward_index_end == 1
        assert record.validation == {"status": "not_performed", "reason": None}
    else:
        assert record.status == "failed"
        assert record.observed_forward_count == 0
        assert record.validation["reason"] == "warmup_injection_failed"


def test_real_prefix_preparation_records_attempt_order(monkeypatch):
    point = BenchmarkPoint(
        "prefill", total_prefill_tokens=25, total_kv_read_tokens=40, batch_size=3
    )
    stub, _ = _realseed_prefill_stub(point, monkeypatch)
    for _ in range(3):
        stub._bench_step_prefill()
        stub._bench_forward_index += 1
    records = stub._bench_warmup_evidence
    assert [record.kind for record in records] == [
        "real_prefix_seed",
        "real_prefix_shape",
    ]
    assert [
        (record.forward_index_start, record.forward_index_end) for record in records
    ] == [(0, 1), (1, 2)]
    assert all(record.status == "completed" for record in records)
    assert all(record.validation["status"] == "not_performed" for record in records)


# ---------------------------------------------------------------------------
# KV warm-up lifecycle hardening (review follow-ups)
# ---------------------------------------------------------------------------


def _kvwarm_no_dataset_resolution():
    raise AssertionError("the gate test must not resolve the real dataset")


def _kvwarm_gate_stub(*, state_groups=(), experts=8, ep=True, prefix=True):
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(enable_expert_parallel=ep),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(num_experts=experts), hf_text_config=None
        ),
    )
    stub.cache_config = SimpleNamespace(enable_prefix_caching=prefix)
    groups = [
        SimpleNamespace(kv_cache_spec=type(name, (), {})()) for name in state_groups
    ]
    stub.kv_cache_manager = SimpleNamespace(
        kv_cache_config=SimpleNamespace(kv_cache_groups=groups)
    )
    # Host-local inputs the gate proves: a pool that holds one chain at the
    # depth cap (max_model_len - 4 = 60 tokens) and a tokenizer. The dataset
    # itself is never resolved here (that would download it); tests that
    # exercise the real loader point it at a temporary dump.
    stub.max_model_len = 64
    stub._kvwarm_resolve_dataset = _kvwarm_no_dataset_resolution
    stub._kvwarm_load_texts = lambda: ["alpha " * 20, "bravo " * 20]
    stub._kvwarm_tokenizer = lambda: SimpleNamespace(
        encode=lambda text, add_special_tokens=False: [ord(c) for c in text]
    )
    return stub


def _kvwarm_native_gate_stub(*, experts=8, ep=False, prefix=False):
    stub = _kvwarm_gate_stub(experts=experts, ep=ep, prefix=prefix)
    stub.kv_cache_manager.kv_cache_config.kv_cache_groups = [
        _make_full_attention_group(["0"]),
        _make_sliding_window_group(["1"], sliding_window=512),
        _make_sliding_window_group(["2"], sliding_window=4, block_size=4),
    ]
    return stub


@pytest.mark.core
@pytest.mark.parametrize("experts,ep,prefix", [(8, False, False), (8, True, True)])
def test_kvwarm_sliding_window_uses_native_prefills_without_ep_or_prefix_cache(
    experts, ep, prefix
):
    stub = _kvwarm_native_gate_stub(experts=experts, ep=ep, prefix=prefix)

    assert stub._kvwarm_warm_eligible()
    assert stub._kvwarm_native
    assert stub._kvwarm_meta["initialization_strategy"] == "native_exact_context"


@pytest.mark.core
def test_kvwarm_native_skips_dense_attention_only_layouts():
    # Dense attention-only models are content-insensitive: synthetic KV is
    # correct by construction, so native prefill would add cost and no fidelity.
    stub = _kvwarm_native_gate_stub(experts=0, ep=False, prefix=False)

    assert not stub._kvwarm_warm_eligible()
    assert not stub._kvwarm_native
    assert stub._kvwarm_meta["skip_reason"] == "dense_model_content_insensitive"
    assert "initialization_strategy" not in stub._kvwarm_meta


@pytest.mark.core
def test_kvwarm_native_reads_experts_from_the_text_config():
    # Inkling's HF config: no top-level expert keys, text_config.n_routed_experts.
    stub = _kvwarm_native_gate_stub(ep=False, prefix=False)
    stub.vllm_config.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(),
        hf_text_config=SimpleNamespace(n_routed_experts=256),
    )

    assert stub._kvwarm_warm_eligible()
    assert stub._kvwarm_native


def _with_state_group(stub):
    stub.kv_cache_manager.kv_cache_config.kv_cache_groups.append(
        SimpleNamespace(kv_cache_spec=type("MambaSpec", (), {})())
    )
    return stub


@pytest.mark.core
@pytest.mark.parametrize("experts", [8, 0])
def test_kvwarm_native_admits_recurrent_state_layouts(experts):
    stub = _with_state_group(_kvwarm_native_gate_stub(experts=experts, ep=False))

    assert stub._kvwarm_warm_eligible()
    assert stub._kvwarm_native
    assert stub._kvwarm_meta["initialization_strategy"] == "native_exact_context"


@pytest.mark.core
def test_kvwarm_native_admits_full_attention_plus_state_without_windows():
    # GLM-5.3-Flash / Qwen3-Next shape: full (or MLA) attention + KDA/Mamba state.
    stub = _kvwarm_gate_stub(experts=8, ep=False, prefix=False)
    stub.kv_cache_manager.kv_cache_config.kv_cache_groups = [
        _make_full_attention_group(["0"]),
        SimpleNamespace(kv_cache_spec=type("MambaSpec", (), {})()),
    ]

    assert stub._kvwarm_warm_eligible()
    assert stub._kvwarm_native


@pytest.mark.core
def test_kvwarm_random_kda_keeps_shared_chain_for_state_layouts():
    stub = _with_state_group(_kvwarm_native_gate_stub(experts=8, ep=True, prefix=True))
    stub._bench_random_kda = True

    stub._kvwarm_warm_eligible()

    assert not stub._kvwarm_native
    assert "initialization_strategy" not in stub._kvwarm_meta


@pytest.mark.core
def test_kvwarm_native_wins_over_hybrid_live_state(caplog):
    stub = _with_state_group(_kvwarm_native_gate_stub(experts=8, ep=True, prefix=True))
    stub._bench_hybrid_live_state = True

    with caplog.at_level(
        logging.INFO, logger=instrumented_scheduler_module.logger.name
    ):
        assert stub._kvwarm_warm_eligible()

    assert stub._kvwarm_native
    assert any("live-state" in record.getMessage() for record in caplog.records)


@pytest.mark.core
def test_kvwarm_native_rejects_unsupported_spec_with_state():
    stub = _with_state_group(_kvwarm_native_gate_stub(experts=8, ep=True, prefix=True))
    stub.kv_cache_manager.kv_cache_config.kv_cache_groups.append(
        SimpleNamespace(kv_cache_spec=type("ChunkedLocalAttentionSpec", (), {})())
    )

    stub._kvwarm_warm_eligible()

    assert not stub._kvwarm_native


@pytest.mark.core
def test_kvwarm_native_stage_prefills_exact_heterogeneous_contexts():
    contexts = (513, 512)  # Admission lengths (ctx - 1) of contexts 514 and 513.
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._kvwarm_native = True
    stub._kvwarm_seq = 0
    stub._kvwarm_chain_ids = []
    stub._kvwarm_chain_prompts = {}
    stub._fpm_dp_rank = 0
    stub._bench_block_hasher = None
    stub._kvwarm_chain_token_ids = lambda index, depth: [index + 1] * depth
    stub.add_request = MagicMock()
    point = BenchmarkPoint(
        point_type="decode",
        benchmark_id=5,
        batch_size=2,
        total_kv_read_tokens=sum(contexts) + 2,
    )

    stub._kvwarm_start_stage(2, max(contexts), point=point)

    requests = [call_.args[0] for call_ in stub.add_request.call_args_list]
    assert [len(request.prompt_token_ids) for request in requests] == list(contexts)
    assert [request.num_computed_tokens for request in requests] == [0, 0]
    assert len({request.cache_salt for request in requests}) == 2
    first_salts = {request.cache_salt for request in requests}
    stub._kvwarm_chain_ids = []
    stub._kvwarm_chain_prompts = {}
    stub.add_request.reset_mock()

    stub._kvwarm_start_stage(2, max(contexts), point=replace(point, benchmark_id=6))

    assert first_salts.isdisjoint(
        call_.args[0].cache_salt for call_ in stub.add_request.call_args_list
    )


@pytest.mark.core
def test_kvwarm_native_plan_prices_one_fleet_and_rebuilds_each_point():
    stub = _kvwarm_planner_stub(usable_blocks=4)
    stub._kvwarm_native = True
    points = [
        BenchmarkPoint(
            point_type="decode",
            benchmark_id=index,
            batch_size=2,
            total_kv_read_tokens=2 * context,
        )
        for index, context in enumerate((31, 17, 2), start=1)
    ]
    stub._bench_grid = deque(points)

    stub._kvwarm_prepare("decode")

    assert not stub._kvwarm_plan_covers(points[0])  # Six blocks including repeats.
    assert stub._kvwarm_plan_covers(points[1])  # Four native blocks, no shadows.
    assert stub._kvwarm_plan_covers(points[2])
    stub._bench_active_req_ids = set()
    stub._bench_current_point = None
    stub._bench_soft_timeout_elapsed = lambda: False
    stub._bench_frees_pending = lambda: False
    stub._kvwarm_shed_chains = MagicMock()
    stub._kvwarm_start_stage = MagicMock()
    stub._kvwarm_stage_batch = 2
    stub._kvwarm_stage_point = points[1]
    stub._kvwarm_chain_ids = []  # Previous point was promoted and retired.
    stub._bench_grid = deque([points[2]])

    assert stub._kvwarm_step_busy()
    stub._kvwarm_start_stage.assert_called_once_with(2, 1, point=points[2])


@pytest.mark.core
@pytest.mark.parametrize("fail_first_warmup", [False, True])
def test_kvwarm_native_grid_numbering_preserves_each_execution(
    monkeypatch, fail_first_warmup
):
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    points = {
        "schema_version": 1,
        "prefill": [],
        "decode": [
            {"batch_size": batch, "total_kv_read_tokens": context}
            for batch, context in ((1, 1), (2, 9), (1, 7), (20, 40), (2, 33), (1, 7))
        ],
    }
    stubs = []
    for rank, num_blocks in enumerate((64, 96)):
        stub = _explicit_grid_stub("decode", points)
        gate = _kvwarm_native_gate_stub()
        stub.vllm_config = gate.vllm_config
        stub._kvwarm_load_texts = gate._kvwarm_load_texts
        stub._kvwarm_tokenizer = gate._kvwarm_tokenizer
        stub._kvwarm_resolve_dataset = _kvwarm_no_dataset_resolution
        stub.max_model_len = 64
        stub.block_size = stub._bench_hash_block_size = 16
        stub.cache_config = SimpleNamespace(enable_prefix_caching=False, block_size=16)
        stub._bench_decode_capture_sizes = []
        stub._bench_decode_cudagraph_mode = "NONE"
        stub._bench_cudagraph_capture_sizes = []
        stub._bench_vocab_size = 0
        config = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=[],
            kv_cache_groups=list(gate.kv_cache_manager.kv_cache_config.kv_cache_groups),
        )
        stub.kv_cache_manager = kv_cache_manager.KVCacheManager(
            config,
            max_model_len=stub.max_model_len,
            scheduler_block_size=16,
            hash_block_size=16,
            max_in_flight_tokens=16,
            enable_caching=False,
        )
        # Exercise the real capacity/eligibility probe, preparation, numbering,
        # and dispatch. Only dataset/tokenizer I/O and engine execution are doubles.
        del stub._bench_make_local_capacity
        stub._fpm_dp_rank = rank
        stub._bench_active_req_ids = set()
        stub._bench_current_point = None
        stub._bench_results = []
        stub._bench_drain_pending = False
        stub._bench_phase = _BenchPhase.DECODE_SWEEP
        stub._bench_start_timing = lambda: None
        stub._bench_soft_timeout_elapsed = lambda: False
        stub._bench_stop_at_timeout_boundary = lambda phase: False
        stub._bench_inject_fake_decode = MagicMock(
            side_effect=AssertionError("numbered native point fell back to fake decode")
        )
        stub._bench_block_hasher = None
        stub._schedule_times = deque()
        stub.deferred_frees = deque()
        stub.requests = {}
        stub.running = []
        stub.finished_req_ids = set()
        # Read on vLLM 0.33 (CPU, XPU, enterprise images); remove once they ship 0.34.
        stub.use_v2_model_runner = True
        stub.needs_kv_cache_zeroing = False
        stub.connector = stub.ec_connector = None
        stub.sched_step_seq = 0
        stubs.append(stub)

    common = instrumented_scheduler_module._BenchmarkCapacityEnvelope.common(
        [stub._bench_make_local_capacity() for stub in stubs]
    )
    histories = []
    for stub in stubs:
        sync = MagicMock()
        sync.negotiate_capacity.return_value = common
        sync.stage_round.side_effect = lambda seq, batch, phase, ok: SimpleNamespace(
            all_done=phase == "done", ok=ok
        )
        stub._bench_synchronizer = sync

        def add_request(request, stub=stub):
            stub.requests[request.request_id] = request
            stub.running.append(request)

        def finish_requests(req_ids, stub=stub):
            for req_id in req_ids:
                request = stub.requests.pop(req_id)
                stub.kv_cache_manager.free(request)
                if request in stub.running:
                    stub.running.remove(request)

        stub.add_request = add_request
        stub._bench_finish_requests = finish_requests
        stub._bench_build_grid()
        grid = list(stub._bench_grid)
        assert stub._kvwarm_meta["warm_eligible"]
        assert stub._kvwarm_meta["initialization_strategy"] == "native_exact_context"
        assert [(p.batch_size, p.total_kv_read_tokens) for p in grid] == [
            (1, 1),
            (2, 9),  # Eager replicas retain their original order.
            (2, 33),
            (2, 9),
            (1, 7),
            (1, 7),
            (1, 1),
            (20, 40),
            (20, 40),  # Warmup and real point cannot fit repeated native writes.
        ]
        assert [p.benchmark_id for p in grid] == [7, 8, 1, 2, 3, 4, 5, 9, 6]
        payload = json.dumps(
            [asdict(point) for point in grid], sort_keys=True, separators=(",", ":")
        ).encode()
        assert stub._bench_grid_digest == hashlib.sha256(payload).hexdigest()
        sync.synchronize_grid.assert_called_once_with(
            grid_digest=stub._bench_grid_digest, expected_points=6, missing_phases=[]
        )
        seen_requests = set()
        seen_salts = set()
        history = []
        for index, point in enumerate(grid):
            if point.batch_size == 20:
                # Planned fallbacks stay synthetic; this test only dispatches
                # the eligible points (fallback execution has separate coverage).
                assert not stub._kvwarm_plan_covers(point)
                assert not stub._kvwarm_step_busy()
                assert stub._bench_grid.popleft() is point
                continue
            # Start through the same state-machine entry as schedule(), without
            # preassigning IDs or mocking coverage/the native stage start.
            assert stub._bench_step() is None
            assert stub._kvwarm_building, "numbered point must start a native stage"
            assert stub._kvwarm_plan_covers(point)
            assert len(stub._kvwarm_plan) == len(grid)
            injected = [
                max(1, length - 1)
                for length in stub._bench_decode_context_lengths(
                    point.total_kv_read_tokens, point.batch_size
                )
            ]
            requests = [stub.requests[req_id] for req_id in stub._kvwarm_chain_ids]
            assert [len(request.prompt_token_ids) for request in requests] == injected
            assert all(request.num_computed_tokens == 0 for request in requests)
            req_ids = {request.request_id for request in requests}
            salts = {request.cache_salt for request in requests}
            assert seen_requests.isdisjoint(req_ids)
            assert seen_salts.isdisjoint(salts)
            seen_requests.update(req_ids)
            seen_salts.update(salts)
            for request, length in zip(requests, injected):
                assert stub.kv_cache_manager.allocate_slots(request, length) is not None
                request.num_computed_tokens = length
                request.append_output_token_ids(7)
                request.status = RequestStatus.RUNNING
            if fail_first_warmup and index == 0:
                # A failed replica must not demote the later measured execution
                # at identical coordinates, even though both began with ID zero.
                requests[0].num_computed_tokens += 1
                assert stub._bench_step() is None
                assert not stub._kvwarm_plan_covers(point)
                assert stub._kvwarm_plan_covers(grid[6])
                assert stub._bench_grid.popleft() is point
                continue
            assert stub._bench_step() is None  # Park and settle the real prefill.
            assert not stub._kvwarm_building
            output = stub._bench_step()
            assert output is not None
            assert output.scheduled_new_reqs == []
            assert output.scheduled_cached_reqs.num_computed_tokens == injected
            assert set(output.scheduled_cached_reqs.req_ids) == req_ids
            assert stub._kvwarm_seed_regime(stub._bench_current_point) == "real_kv"
            history.append((point.benchmark_id, injected))
            # Advance native state before retiring it: an independent repetition
            # must receive fresh prefills, never these already-advanced requests.
            for request in requests:
                request.num_computed_tokens += 1
                request.append_output_token_ids(7)
            stub._bench_cleanup_requests()
            stub._bench_current_point = None
        assert not stub.requests
        assert stub.kv_cache_manager.block_pool.get_num_free_blocks() == (
            stub.kv_cache_manager.kv_cache_config.num_blocks - 1
        )
        assert stub._kvwarm_meta["points_fake_fallback"] == 0
        assert stub._kvwarm_meta["capacity_fallbacks"] == [
            {
                "benchmark_id": benchmark_id,
                "batch": 20,
                "total_kv_read_tokens": 40,
                "depth": 1,
                "required_blocks": 80,
                "usable_blocks": 63,
            }
            for benchmark_id in (9, 6)
        ]
        histories.append((history, sync.stage_round.call_args_list))
    assert stubs[0]._bench_grid_digest == stubs[1]._bench_grid_digest
    assert stubs[0]._kvwarm_plan == stubs[1]._kvwarm_plan
    assert histories[0] == histories[1]


def _kvwarm_native_resume_stub():
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._kvwarm_native = True
    stub._kvwarm_chain_ids = ["chain-a", "chain-b"]
    stub._kvwarm_chain_prompts = {"chain-a": [1] * 3, "chain-b": [2] * 4}
    requests = [
        SimpleNamespace(
            request_id=req_id,
            num_computed_tokens=length,
            num_output_tokens=1,
            num_output_placeholders=0,
            all_token_ids=list(range(length + 1)),
            is_finished=lambda: False,
        )
        for req_id, length in (("chain-a", 3), ("chain-b", 4))
    ]
    stub.requests = {request.request_id: request for request in requests}
    stub.running = []
    stub._bench_active_req_ids = set()
    stub._bench_random_kda = False
    stub._kvwarm_borrowed_ids = set()
    blocks = MagicMock()
    blocks.get_block_ids.return_value = ([11], [21])
    kv = MagicMock()
    kv.allocate_slots.return_value = blocks
    kv.get_block_ids.side_effect = lambda req_id: (
        ([1, 11], [2, 21]) if req_id == "chain-a" else ([3, 12], [4, 22])
    )
    kv.take_kv_cache_block_copies.return_value = ([(8, 9)], ["retained"])
    kv.num_kv_cache_groups = 2
    stub.kv_cache_manager = kv
    stub.sched_step_seq = 10
    stub._free_cow_retained_blocks = MagicMock()
    stub.num_lookahead_tokens = 0
    # Read on vLLM 0.33 (CPU, XPU, enterprise images); remove once they ship 0.34.
    stub.use_v2_model_runner = True
    stub.needs_kv_cache_zeroing = False
    stub.finished_req_ids = set()
    stub.connector = None
    stub.ec_connector = None
    return stub, requests


@pytest.mark.core
@pytest.mark.parametrize("with_state", [False, True])
def test_kvwarm_native_resume_continues_private_requests_and_preserves_runner_state(
    with_state,
):
    stub, requests = _kvwarm_native_resume_stub()
    delta = ([11], [21])
    if with_state:
        # Second group is a Mamba/KDA state group holding one live state block
        # per request; this decode step reuses it, so its delta is empty.
        delta = ([11], [])
        blocks = stub.kv_cache_manager.allocate_slots.return_value
        blocks.get_block_ids.return_value = delta

    output = stub._kvwarm_resume_native()

    assert output.total_num_scheduled_tokens == 2
    # Cached path only: runners rebuild request state just for new requests.
    assert output.scheduled_new_reqs == []
    assert stub.running == requests
    assert all(stub.requests[request.request_id] is request for request in requests)
    assert stub._bench_active_req_ids == {"chain-a", "chain-b"}
    assert stub._kvwarm_chain_ids == []
    assert stub._kvwarm_borrowed_ids == set()
    cached = output.scheduled_cached_reqs
    assert cached.num_computed_tokens == [3, 4]
    # The runner keeps the parked tables and accepts only the appended delta.
    assert cached.new_block_ids == [delta, delta]
    assert output.kv_cache_block_copies == [(8, 9)]
    stub._free_cow_retained_blocks.assert_called_once_with(["retained"], 11)
    assert stub._kvwarm_native_resume_ids == set()


def _kvwarm_native_build_stub():
    stub = _kvwarm_planner_stub(usable_blocks=100)
    stub._kvwarm_native = True
    point = BenchmarkPoint(
        point_type="decode", benchmark_id=1, batch_size=2, total_kv_read_tokens=9
    )
    next_point = replace(point, benchmark_id=2, total_kv_read_tokens=5)
    stub._bench_grid = deque([point, next_point])
    stub._kvwarm_prepare("decode")
    stub._kvwarm_meta_init()["stages"] = []
    stub._kvwarm_stage_point = point
    stub._kvwarm_stage_batch = 2
    stub._kvwarm_building = True
    stub._kvwarm_stage_t0 = time.monotonic()
    stub._kvwarm_chain_ids = ["chain-a", "chain-b"]
    stub._kvwarm_chain_prompts = {"chain-a": [1] * 4, "chain-b": [2] * 3}
    stub.requests = {
        req_id: SimpleNamespace(
            request_id=req_id,
            num_computed_tokens=len(tokens),
            num_output_placeholders=1,
        )
        for req_id, tokens in stub._kvwarm_chain_prompts.items()
    }
    stub.running = list(stub.requests.values())
    stub._kvwarm_native_pool_shortfall = MagicMock(return_value=0)
    stub._bench_active_req_ids = set()
    stub._bench_current_point = None
    stub._bench_soft_timeout_elapsed = lambda: False
    stub._bench_frees_pending = lambda: False
    stub._bench_finish_requests = MagicMock()
    return stub, point, next_point


@pytest.mark.core
def test_kvwarm_native_parks_exact_contexts_until_all_async_outputs_drain():
    stub, point, _ = _kvwarm_native_build_stub()
    assert stub._kvwarm_step_busy()
    assert stub.running == []
    assert stub._kvwarm_building
    assert not stub._kvwarm_covers(point, [4, 3])
    stub._kvwarm_native_pool_shortfall.assert_not_called()

    stub.requests["chain-a"].num_output_placeholders = 0
    assert stub._kvwarm_step_busy()
    assert stub._kvwarm_building
    stub.requests["chain-b"].num_output_placeholders = 0
    assert stub._kvwarm_step_busy()
    assert not stub._kvwarm_building
    assert stub._kvwarm_covers(point, [4, 3])
    assert not stub._kvwarm_covers(point, [3, 3])
    assert not stub._kvwarm_step_busy()


@pytest.mark.core
@pytest.mark.parametrize("failure", ["overshoot", "vanished", "capacity", "timeout"])
def test_kvwarm_native_failure_releases_fleet_and_preserves_other_contexts(failure):
    stub, point, next_point = _kvwarm_native_build_stub()
    for request in stub.requests.values():
        request.num_output_placeholders = 0
    if failure == "overshoot":
        stub.requests["chain-a"].num_computed_tokens += 1
    elif failure == "vanished":
        del stub.requests["chain-a"]
    elif failure == "capacity":
        stub._kvwarm_native_pool_shortfall.return_value = 1
    else:
        stub._bench_soft_timeout_elapsed = lambda: True

    assert stub._kvwarm_step_busy()

    stub._bench_finish_requests.assert_called_once_with(["chain-a", "chain-b"])
    assert stub._kvwarm_chain_ids == []
    assert not stub._kvwarm_plan_covers(point)
    assert stub._kvwarm_plan_covers(next_point)
    assert stub._kvwarm_meta_init()["stages"][0]["failed"]
    assert stub._kvwarm_meta_init()["stages"][0]["benchmark_id"] == point.benchmark_id
    assert not stub._kvwarm_step_busy()  # The failed context is not rebuilt.


@pytest.mark.core
def test_kvwarm_native_dp_waits_for_peers_and_demotes_only_the_failed_context():
    stub, point, next_point = _kvwarm_native_build_stub()
    for request in stub.requests.values():
        request.num_output_placeholders = 0
    sync = MagicMock()
    stub._bench_synchronizer = sync
    sync.stage_round.side_effect = [
        SimpleNamespace(all_done=False),
        SimpleNamespace(all_done=True, ok=False),
        SimpleNamespace(all_done=False),
    ]

    assert stub._kvwarm_step_busy()  # Locally ready, still waiting for peer.
    assert stub._kvwarm_plan_covers(point)
    assert stub._kvwarm_stage_local[:2] == (2, True)
    assert stub._kvwarm_step_busy()  # Peer failed; group demotes this point.
    assert not stub._kvwarm_plan_covers(point)
    assert stub._kvwarm_plan_covers(next_point)
    assert stub._kvwarm_chain_ids == []
    assert not stub._kvwarm_step_busy()
    stub._bench_finish_requests.assert_called_once_with(["chain-a", "chain-b"])


@pytest.mark.core
def test_kvwarm_native_capacity_counts_resident_blocks_not_evicted_placeholders():
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._kvwarm_chain_ids = ["chain"]
    stub._kvwarm_chain_prompts = {"chain": [1] * 8}
    stub._kvwarm_native_required_blocks = lambda contexts: 4
    group = SimpleNamespace(
        req_to_blocks={
            "chain": [SimpleNamespace(is_null=True)] * 20
            + [SimpleNamespace(is_null=False)] * 2
        }
    )
    stub.kv_cache_manager = SimpleNamespace(
        coordinator=SimpleNamespace(single_type_managers=[group]),
        block_pool=SimpleNamespace(get_num_free_blocks=lambda: 1),
    )

    assert stub._kvwarm_native_pool_shortfall() == 1


@pytest.mark.core
def test_kvwarm_native_capacity_uses_sliding_window_admission_caps():
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub.max_model_len = 1024
    stub.num_lookahead_tokens = 0
    stub.kv_cache_manager = SimpleNamespace(
        coordinator=SimpleNamespace(
            single_type_managers=[
                SimpleNamespace(block_size=16),
                SimpleNamespace(block_size=4, max_admission_blocks_per_request=4),
            ]
        )
    )

    # 511 prefilled tokens + admission + three steady writes; the full
    # group holds 33 blocks, while the native finite window needs only four.
    assert stub._kvwarm_native_required_blocks([511]) == 37


@pytest.mark.core
@pytest.mark.parametrize(
    "modes",
    [("none",), ("align",), ("align", "align")],
    ids=["none", "align", "two_align"],
)
def test_kvwarm_native_capacity_counts_mamba_state_blocks(modes):
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    full = SimpleNamespace(block_size=16)
    # Three state blocks per request and state group in every mode: align holds
    # 2 + 0 speculative + 1 checkpoint; "none" (block size = max_model_len)
    # holds 1 + 2 speculative.
    states = [
        (
            SimpleNamespace(
                block_size=16,
                mamba_cache_mode="align",
                num_speculative_blocks=0,
                kv_cache_spec=SimpleNamespace(num_prefill_checkpoint_blocks=1),
            )
            if mode == "align"
            else SimpleNamespace(
                block_size=4096, mamba_cache_mode="none", num_speculative_blocks=2
            )
        )
        for mode in modes
    ]
    stub.kv_cache_manager = SimpleNamespace(
        coordinator=SimpleNamespace(single_type_managers=[full, *states])
    )
    stub.block_size = 16
    stub.num_lookahead_tokens = 0
    stub._kvwarm_giant_repeats = lambda: 3
    stub._bench_capacity_limit = lambda name: 4096

    # Per request: ceil((ctx + 1 + 3) / 16) full-attention blocks + 3 state
    # blocks per state group. Each align group adds one block per stage: a
    # prefill ending on a hash boundary inside a Mamba block registers its own
    # partial tail, and the first decode's admission check asks that group for
    # one block more than it allocates; the coordinator sums the asks.
    state_blocks = 3 * len(modes)
    expected = (3 + state_blocks) + (1 + state_blocks) + modes.count("align")
    assert stub._kvwarm_native_required_blocks([31, 12]) == expected


@pytest.mark.core
@pytest.mark.parametrize("after_admission", [False, True])
@pytest.mark.parametrize("allocation_raises", [False, True])
def test_kvwarm_native_failed_resume_remains_owned_for_cleanup(
    allocation_raises, after_admission
):
    stub, _ = _kvwarm_native_resume_stub()
    if after_admission:
        stub._kvwarm_resume_native()
    stub.kv_cache_manager.allocate_slots.return_value = None
    if allocation_raises:
        stub.kv_cache_manager.allocate_slots.side_effect = RuntimeError(
            "allocation failed"
        )
    stub._bench_finish_requests = MagicMock()
    stub._schedule_times = deque()
    with pytest.raises(RuntimeError, match="allocation failed"):
        if after_admission:
            stub._bench_make_steady_step()
        else:
            stub._kvwarm_resume_native()
    assert stub._bench_active_req_ids == {"chain-a", "chain-b"}
    stub.kv_cache_manager.block_pool.free_blocks.assert_called_once_with(["retained"])

    stub._bench_cleanup_requests()

    assert stub._bench_active_req_ids == set()
    assert stub._kvwarm_native_resume_ids == set()
    assert set(stub._bench_finish_requests.call_args.args[0]) == {"chain-a", "chain-b"}


@pytest.mark.core
@pytest.mark.parametrize("after_native", [False, True])
def test_kvwarm_synthetic_fallback_releases_copies_after_failed_steady_allocation(
    after_native,
):
    stub, requests = _kvwarm_native_resume_stub()
    if after_native:
        stub._kvwarm_resume_native()
        stub._bench_finish_requests = MagicMock()
        stub._schedule_times = deque()
        stub._bench_cleanup_requests()
    # The next fleet uses synthetic fallback, even on a native-capable layout.
    stub.running = requests
    stub._bench_active_req_ids = {request.request_id for request in requests}
    stub._free_cow_retained_blocks.reset_mock()
    blocks = stub.kv_cache_manager.allocate_slots.return_value
    stub.kv_cache_manager.allocate_slots.side_effect = [blocks, None]
    stub.kv_cache_manager.take_kv_cache_block_copies.return_value = (
        [(31, 32)],
        ["fallback-retained"],
    )

    assert stub._bench_make_steady_step() is None
    stub.kv_cache_manager.block_pool.free_blocks.assert_called_once_with(
        ["fallback-retained"]
    )
    stub._free_cow_retained_blocks.assert_not_called()
    assert stub._bench_active_req_ids == {request.request_id for request in requests}


@pytest.mark.core
def test_kvwarm_native_decode_dispatch_uses_real_continuation_and_provenance():
    stub, requests = _kvwarm_native_resume_stub()
    point = BenchmarkPoint(
        point_type="decode", benchmark_id=7, batch_size=2, total_kv_read_tokens=9
    )
    for request, context in zip(requests, (4, 3), strict=True):
        request.num_computed_tokens = context
        request.all_token_ids = list(range(context + 1))
        stub._kvwarm_chain_prompts[request.request_id] = list(range(context))
    stub._kvwarm_stage_point = point
    stub._kvwarm_stage_batch = 2
    stub._kvwarm_building = False
    stub._kvwarm_plan = {stub._kvwarm_plan_key(point): 4}
    stub._bench_grid = deque([point])
    stub._bench_current_point = None
    stub._bench_drain_pending = False
    stub._bench_frees_pending = lambda: False
    stub._bench_stop_at_timeout_boundary = lambda phase: False
    stub.max_model_len = 8192

    output = stub._bench_step_decode()

    assert output.scheduled_new_reqs == []
    assert output.scheduled_cached_reqs.num_computed_tokens == [4, 3]
    assert stub._bench_admission_kv_tokens == 7
    assert stub._bench_expected_fpms == 4  # Discard admission, measure three steps.
    assert stub._kvwarm_seed_regime(stub._bench_current_point) == "real_kv"
    assert stub._kvwarm_meta["points_real_kv"] == 1


@pytest.mark.core
def test_kvwarm_native_decode_records_stage_prompt_evidence():
    stub, requests = _kvwarm_native_resume_stub()
    point = BenchmarkPoint(
        point_type="decode", benchmark_id=7, batch_size=2, total_kv_read_tokens=9
    )
    stage_prompts = []
    for request, context in zip(requests, (4, 3), strict=True):
        request.num_computed_tokens = context
        request.all_token_ids = list(range(context + 1))
        stage_prompts.append(list(range(10, 10 + context)))
        stub._kvwarm_chain_prompts[request.request_id] = stage_prompts[-1]
    stub._kvwarm_stage_point = point
    stub._kvwarm_stage_batch = 2
    stub._kvwarm_building = False
    stub._kvwarm_plan = {stub._kvwarm_plan_key(point): 4}
    stub._bench_grid = deque([point])
    stub._bench_current_point = None
    stub._bench_drain_pending = False
    stub._bench_frees_pending = lambda: False
    stub._bench_stop_at_timeout_boundary = lambda phase: False
    stub.max_model_len = 8192

    assert stub._bench_step_decode() is not None

    # The stage prompts are the injected input. The admission token is a
    # sampled continuation, which prompt evidence does not cover.
    expected = InstrumentedScheduler.__new__(InstrumentedScheduler)
    expected._bench_record_prompt_evidence(stage_prompts)
    assert stub._bench_prompt_evidence == expected._bench_prompt_evidence
    assert stub._bench_prompt_evidence["status"] == "recorded"
    assert [row["num_tokens"] for row in stub._bench_prompt_evidence["requests"]] == [
        4,
        3,
    ]


def _kvwarm_uncovered_dispatch_stub(warm_eligible, skip_reason=None):
    """Native-layout decode dispatch of a point no warm-up stage covers."""
    stub, _ = _kvwarm_native_resume_stub()
    point = BenchmarkPoint(
        point_type="decode", benchmark_id=7, batch_size=2, total_kv_read_tokens=9
    )
    # The gate's verdict as ``_kvwarm_warm_eligible`` leaves it before dispatch.
    stub._kvwarm_meta_init().update(
        warm_eligible=warm_eligible, skip_reason=skip_reason
    )
    stub._kvwarm_eligible_cache = warm_eligible
    stub._kvwarm_covers = lambda point, lengths: False
    stub._bench_inject_fake_decode = MagicMock(
        return_value=SimpleNamespace(total_num_scheduled_tokens=point.batch_size)
    )
    stub._bench_grid = deque([point])
    stub._bench_current_point = None
    stub._bench_drain_pending = False
    stub._bench_frees_pending = lambda: False
    stub._bench_stop_at_timeout_boundary = lambda phase: False
    stub.max_model_len = 8192
    return stub


@pytest.mark.core
def test_kvwarm_gate_skipped_decode_point_records_skip_regime(monkeypatch):
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    stub = _kvwarm_uncovered_dispatch_stub(False, "dense_model_content_insensitive")

    assert stub._bench_step_decode() is not None

    point = stub._bench_current_point
    stub._bench_inject_fake_decode.assert_called_once_with([4, 3])
    assert "kvwarm_fake_fallback" not in point.sample_reasons
    assert "kvwarm_real_kv" not in point.sample_reasons
    assert stub._kvwarm_seed_regime(point) == "skip:dense_model_content_insensitive"
    assert stub._kvwarm_meta["points_gate_skipped"] == 1
    assert stub._kvwarm_meta["points_fake_fallback"] == 0


@pytest.mark.core
def test_kvwarm_eligible_capacity_fallback_still_records_fake_fallback(monkeypatch):
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    stub = _kvwarm_uncovered_dispatch_stub(True)
    # Capacity fallback: the planner zeroed the depth of a point the gate accepted.
    stub._kvwarm_plan = {stub._kvwarm_plan_key(stub._bench_grid[0]): 0}

    assert stub._bench_step_decode() is not None

    point = stub._bench_current_point
    stub._bench_inject_fake_decode.assert_called_once_with([4, 3])
    assert "kvwarm_fake_fallback" in point.sample_reasons
    assert stub._kvwarm_seed_regime(point) == "fake_fallback"
    assert stub._kvwarm_meta["points_fake_fallback"] == 1
    assert stub._kvwarm_meta["points_gate_skipped"] == 0


@pytest.mark.core
def test_kvwarm_group_skip_labels_decode_points_like_the_ineligible_rank(
    monkeypatch,
):
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    # Attention-DP: rank 0's own gate failed and rank 1's passed; the
    # negotiated envelope carries the group verdict to both.
    ranks = [
        _kvwarm_uncovered_dispatch_stub(False, "dataset_empty"),
        _kvwarm_uncovered_dispatch_stub(True),
    ]
    points = []
    for stub in ranks:
        stub._bench_dp_size = 2
        stub._bench_negotiated_capacity = SimpleNamespace(kvwarm_eligible=False)
        stub._kvwarm_prepare("decode")

        assert stub._bench_step_decode() is not None

        points.append(stub._bench_current_point)
        assert stub._kvwarm_meta["points_gate_skipped"] == 1
        assert stub._kvwarm_meta["points_fake_fallback"] == 0
    # Ranks compare whole points: the READY/RESULT digests and the rank merge.
    assert points[0] == points[1]
    assert ranks[0]._kvwarm_seed_regime(points[0]) == "skip:dataset_empty"
    assert ranks[1]._kvwarm_seed_regime(points[1]) == "skip:peer_ineligible"


@pytest.mark.core
@pytest.mark.parametrize("context,repeats", [(124, 3), (125, 2), (126, 1)])
def test_kvwarm_native_dp_dispatch_caps_repeats_by_negotiated_model_length(
    context, repeats, monkeypatch
):
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    capacities = [_benchmark_capacity(max_model_len=limit) for limit in (128, 256)]
    negotiated = instrumented_scheduler_module._BenchmarkCapacityEnvelope.common(
        capacities
    )
    point = BenchmarkPoint(
        point_type="decode",
        benchmark_id=1,
        batch_size=2,
        total_kv_read_tokens=2 * context,
    )
    dispatches = []
    for capacity in capacities:
        stub, _ = _kvwarm_native_resume_stub()
        stub.max_model_len = capacity.max_model_len
        stub._bench_negotiated_capacity = negotiated
        stub.requests = {}
        for req_id in stub._kvwarm_chain_ids:
            tokens = [1] * (context - 1)
            request = Request(
                request_id=req_id,
                prompt_token_ids=tokens,
                sampling_params=SamplingParams(max_tokens=8, ignore_eos=True),
                pooling_params=None,
            )
            request.num_computed_tokens = len(tokens)
            request.append_output_token_ids(17)
            stub.requests[req_id] = request
            stub._kvwarm_chain_prompts[req_id] = tokens
        stub._kvwarm_stage_point = point
        stub._kvwarm_stage_batch = point.batch_size
        stub._kvwarm_building = False
        stub._kvwarm_plan = {stub._kvwarm_plan_key(point): context - 1}
        stub._bench_grid = deque([point])
        stub._bench_current_point = None
        stub._bench_drain_pending = False
        stub._bench_point_deadline = 0.0
        stub._bench_frees_pending = lambda: False
        stub._bench_stop_at_timeout_boundary = lambda phase: False
        stub._bench_save_current_point = MagicMock()
        stub._bench_finish_requests = MagicMock()
        stub._bench_transition_to_timeout_done = lambda: False
        stub._schedule_times = deque()

        forwards = []
        # Drive admission, steady forwards, and entry into result collection
        # with real vLLM Request and SchedulerOutput types, without GPU execution.
        for _ in range(5):
            output = stub._bench_step_decode()
            if output is None:
                stub._bench_save_current_point.assert_called_once_with()
                assert stub._bench_drain_pending
                break
            stub._bench_save_current_point.assert_not_called()
            assert output.total_num_scheduled_tokens == point.batch_size
            forwards.append(output.scheduled_cached_reqs.num_computed_tokens)
            for request in stub.running:
                request.num_computed_tokens += 1
                request.append_output_token_ids(17)
            stub._bench_current_fpms.append({})
        else:
            pytest.fail("decode point did not reach result collection")
        dispatches.append(forwards)

    expected = [[context - 1 + step] * point.batch_size for step in range(1 + repeats)]
    assert dispatches == [expected, expected]


@pytest.mark.core
def test_kvwarm_native_capacity_fallback_saves_available_steady_samples(monkeypatch):
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    monkeypatch.setenv("DYN_BENCH_GIANT_KV_THRESHOLD", "0")
    monkeypatch.setenv("DYN_BENCH_GIANT_KV_REPEATS", "3")
    point = BenchmarkPoint(
        point_type="decode", benchmark_id=1, batch_size=1, total_kv_read_tokens=14
    )
    stub = _benchmark_save_stub(point, [])
    config = KVCacheConfig(
        num_blocks=3,  # The null block leaves two usable blocks.
        kv_cache_tensors=[],
        kv_cache_groups=[
            _make_full_attention_group(["0"]),
            _make_sliding_window_group(["1"], sliding_window=512),
        ],
    )
    stub.kv_cache_manager = kv_cache_manager.KVCacheManager(
        config,
        max_model_len=128,
        scheduler_block_size=16,
        hash_block_size=16,
        max_in_flight_tokens=16,
        enable_caching=False,
    )
    stub.max_model_len = 128
    stub.num_lookahead_tokens = 0
    stub.cache_config = SimpleNamespace(enable_prefix_caching=False, block_size=16)
    stub.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(num_experts=8)),
        parallel_config=SimpleNamespace(enable_expert_parallel=False),
    )
    stub._kvwarm_probe_content = lambda: None
    stub._bench_random_kda = False
    stub._bench_grid = deque([point])
    stub._bench_active_req_ids = set()
    stub._bench_current_point = None
    stub._bench_drain_pending = False
    stub.deferred_frees = deque()
    stub._bench_stop_at_timeout_boundary = lambda phase: False
    stub._bench_seq = 0
    stub._bench_block_hasher = None
    stub._bench_synthetic_token_ids = lambda salt, length: [1] * length
    stub.requests = {}
    stub.running = []
    stub.finished_req_ids = set()
    stub.connector = None
    stub.ec_connector = None
    # Read on vLLM 0.33 (CPU, XPU, enterprise images); remove once they ship 0.34.
    stub.use_v2_model_runner = True
    stub.needs_kv_cache_zeroing = False
    stub.sched_step_seq = 0
    stub._bench_point_deadline = 0.0
    stub._schedule_times = deque()
    stub._bench_transition_to_timeout_done = lambda: False

    def finish_requests(req_ids):
        for req_id in req_ids:
            stub.kv_cache_manager.free(stub.requests.pop(req_id))
        stub.running = []

    stub._bench_finish_requests = finish_requests
    stub._kvwarm_prepare("decode")
    assert stub._kvwarm_native
    assert not stub._kvwarm_plan_covers(point)

    # Real CPU allocator and request bookkeeping; only worker outputs are
    # supplied here. The final repeat crosses the 16-token block boundary.
    for context in (13, 14, 15):
        output = stub._bench_step_decode()
        assert output is not None
        contexts = (
            [request.num_computed_tokens for request in output.scheduled_new_reqs]
            if output.scheduled_new_reqs
            else output.scheduled_cached_reqs.num_computed_tokens
        )
        assert contexts == [context]
        for request in stub.running:
            request.num_computed_tokens += 1
            request.append_output_token_ids(7)
        stub._bench_current_fpms.append(
            {
                "counter_id": point.benchmark_id,
                "dp_rank": 0,
                "wall_time": 1.0,
                "scheduled_requests": {
                    "num_decode_requests": 1,
                    "sum_decode_kv_tokens": context,
                },
            }
        )

    assert stub._bench_expected_fpms == 4
    assert stub.kv_cache_manager.block_pool.get_num_free_blocks() == 0
    assert stub._bench_step_decode() is None
    assert stub._bench_results == []
    stub._bench_point_deadline = time.monotonic() - 1
    assert stub._bench_step_decode() is None
    assert len(stub._bench_results) == 1
    result = stub._bench_results[0]
    assert result.fpms[0]["kvwarm_giant_median_of"] == 2
    assert stub._kvwarm_seed_regime(result.point) == "fake_fallback"
    assert stub._bench_skipped_points == []
    assert stub._bench_active_req_ids == set()
    assert stub.requests == {}
    assert stub.kv_cache_manager.block_pool.get_num_free_blocks() == 2


def _kvwarm_sharegpt_file(tmp_path, bodies):
    """Write a ShareGPT-shaped dump whose conversations all land in the
    collection half of the hash split (``_kvwarm_load_texts`` keeps only
    bodies whose sha256 first byte is even)."""
    items = []
    for body in bodies:
        assert hashlib.sha256(body.encode()).digest()[0] % 2 == 0, body
        items.append({"conversations": [{"from": "human", "value": body}]})
    path = tmp_path / "sharegpt.json"
    path.write_text(json.dumps(items), encoding="utf-8")
    return str(path)


def _kvwarm_collection_bodies(count, length=80):
    bodies = []
    seed = 0
    while len(bodies) < count:
        body = (f"conversation {seed} " * length)[:length]
        seed += 1
        if hashlib.sha256(body.encode()).digest()[0] % 2 == 0:
            bodies.append(body)
    return bodies


@pytest.mark.core
def test_kvwarm_gate_rejects_state_layers_outside_native_layouts(monkeypatch):
    # A chunked-local group keeps this hybrid off the native path, and shared
    # chains cannot supply its recurrent state without random or live-state mode.
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    stub = _kvwarm_gate_stub(state_groups=("ChunkedLocalAttentionSpec", "MambaSpec"))
    assert InstrumentedScheduler._kvwarm_warm_eligible(stub) is False
    assert not stub._kvwarm_native
    assert stub._kvwarm_meta["skip_reason"] == "hybrid_state_layers_unsupported"


@pytest.mark.parametrize("ep", [True, False])
def test_kvwarm_gate_admits_pure_attention_moe(monkeypatch, ep):
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    stub = _kvwarm_gate_stub(state_groups=("FullAttentionSpec",), ep=ep)
    assert InstrumentedScheduler._kvwarm_warm_eligible(stub) is True
    assert stub._kvwarm_native is False
    assert stub._kvwarm_meta["skip_reason"] is None


@pytest.mark.parametrize(
    "experts,prefix,reason",
    [
        (0, True, "dense_model_content_insensitive"),
        (8, False, "prefix_caching_disabled"),
    ],
)
def test_kvwarm_pure_tp_keeps_content_and_prefix_requirements(
    monkeypatch, experts, prefix, reason
):
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    stub = _kvwarm_gate_stub(
        state_groups=("FullAttentionSpec",), experts=experts, ep=False, prefix=prefix
    )
    assert InstrumentedScheduler._kvwarm_warm_eligible(stub) is False
    assert stub._kvwarm_meta["skip_reason"] == reason


def test_kvwarm_gate_disables_warmup_when_dataset_unavailable(monkeypatch):
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    stub = _kvwarm_gate_stub()

    def _boom():
        raise RuntimeError("no egress")

    stub._kvwarm_load_texts = _boom
    assert InstrumentedScheduler._kvwarm_warm_eligible(stub) is False
    assert stub._kvwarm_meta["skip_reason"] == "dataset_unavailable: no egress"


def test_kvwarm_gate_proves_every_host_local_input_up_front(monkeypatch):
    """Dataset content, tokenizer construction and pool depth are decided at
    eligibility time, where the verdict still travels in the capacity
    envelope, instead of surfacing as an exception from the first stage
    build on one rank."""
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    empty = _kvwarm_gate_stub()
    empty._kvwarm_load_texts = lambda: []
    assert InstrumentedScheduler._kvwarm_warm_eligible(empty) is False
    assert empty._kvwarm_meta["skip_reason"] == "dataset_empty"

    no_tokenizer = _kvwarm_gate_stub()

    def _missing():
        raise OSError("tokenizer files missing")

    no_tokenizer._kvwarm_tokenizer = _missing
    assert InstrumentedScheduler._kvwarm_warm_eligible(no_tokenizer) is False
    assert no_tokenizer._kvwarm_meta["skip_reason"] == (
        "tokenizer_unavailable: tokenizer files missing"
    )

    # A chain draws every conversation at most once, so the pool must hold
    # one chain at the depth cap: 240 tokens cannot reach 1024 - 4.
    shallow = _kvwarm_gate_stub()
    shallow.max_model_len = 1024
    assert InstrumentedScheduler._kvwarm_warm_eligible(shallow) is False
    assert shallow._kvwarm_meta["skip_reason"] == (
        "content_too_shallow: 240 tokens < 1020"
    )


def test_kvwarm_gate_probe_parses_once_and_stops_at_the_depth_cap(
    monkeypatch, tmp_path
):
    """The gate parses the dataset through the real loader (cached for the
    stage builds, never parsed twice) and tokenizes only until the pool is
    shown to hold one chain at the cap."""
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    bodies = _kvwarm_collection_bodies(6)
    path = _kvwarm_sharegpt_file(tmp_path, bodies)
    stub = _kvwarm_gate_stub()
    stub.max_model_len = 4 + 2 * len(bodies[0]) + 1  # cap needs three bodies
    stub._kvwarm_resolve_dataset = lambda: path
    del stub._kvwarm_load_texts
    encoded = []

    def _encode(text, add_special_tokens=False):
        encoded.append(text)
        return [1] * len(text)

    stub._kvwarm_tokenizer = lambda: SimpleNamespace(encode=_encode)
    assert InstrumentedScheduler._kvwarm_warm_eligible(stub) is True
    assert encoded == bodies[:3]
    meta = stub._kvwarm_meta
    assert meta["skip_reason"] is None
    assert meta["dataset"]["conversations"] == len(bodies)
    assert meta["dataset"]["path"] == path
    # Cached: the stage builds reuse the parsed pool without touching the
    # file again.
    (tmp_path / "sharegpt.json").unlink()
    assert InstrumentedScheduler._kvwarm_load_texts(stub) == bodies
    assert stub._kvwarm_texts == bodies


def test_kvwarm_gate_reads_an_empty_dump_as_dataset_empty(monkeypatch, tmp_path):
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    path = tmp_path / "empty.json"
    path.write_text("[]", encoding="utf-8")
    stub = _kvwarm_gate_stub()
    stub._kvwarm_resolve_dataset = lambda: str(path)
    del stub._kvwarm_load_texts
    assert InstrumentedScheduler._kvwarm_warm_eligible(stub) is False
    assert stub._kvwarm_meta["skip_reason"] == "dataset_empty"


@pytest.mark.core
@pytest.mark.parametrize("random_kda", [False, True])
def test_kvwarm_seed_regime_vocabulary(monkeypatch, random_kda):
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_random_kda = random_kda
    stub._kvwarm_meta = {"warm_eligible": True, "skip_reason": None}
    decode = BenchmarkPoint(point_type="decode", total_kv_read_tokens=64, batch_size=2)
    prefill = BenchmarkPoint(
        point_type="prefill", total_prefill_tokens=64, batch_size=1
    )
    regime = InstrumentedScheduler._kvwarm_seed_regime
    assert regime(stub, prefill) == "not_applicable"
    assert regime(stub, decode) == "unstamped"
    assert regime(stub, replace(decode, sample_reasons=["kvwarm_real_kv"])) == (
        "real_attention_kv_random_kda" if random_kda else "real_kv"
    )
    assert regime(stub, replace(decode, sample_reasons=["kvwarm_fake_fallback"])) == (
        "fake_attention_kv_random_kda" if random_kda else "fake_fallback"
    )
    stub._kvwarm_meta = {
        "warm_eligible": False,
        "skip_reason": "prefix_caching_disabled",
    }
    assert regime(stub, decode) == "skip:prefix_caching_disabled"
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "off")
    assert regime(stub, decode) == "legacy"


def test_kvwarm_release_heavy_state_drops_benchmark_only_memory():
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._kvwarm_chain_ids = []
    stub._kvwarm_texts = ["x"] * 10
    stub._kvwarm_tok = object()
    stub._kvwarm_token_cache = {1: ([1, 2], 0, [0])}
    stub._kvwarm_chain_prompts = {"c": [1]}
    stub._bench_prefill_pool = [1] * 100
    InstrumentedScheduler._kvwarm_release_heavy_state(stub)
    assert stub._kvwarm_texts is None
    assert stub._kvwarm_tok is None
    assert stub._kvwarm_token_cache is None
    assert stub._bench_prefill_pool is None


def test_kvwarm_partial_chain_loss_fails_the_stage():
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._kvwarm_chain_ids = ["chain-a", "chain-b"]
    stub._kvwarm_chain_prompts = {"chain-a": [1] * 8, "chain-b": [1] * 8}
    stub.requests = {
        "chain-b": SimpleNamespace(request_id="chain-b", num_computed_tokens=2)
    }
    stub.running = []
    stub._kvwarm_plan = {4: 64}
    stub._kvwarm_stage_batch = 4
    stub._kvwarm_building = True
    stub._bench_synchronizer = None
    meta = {"stages": []}
    stub._kvwarm_meta_init = lambda: meta
    stub._kvwarm_shed_chains = MagicMock()

    assert InstrumentedScheduler._kvwarm_monitor_build(stub) is True
    assert stub._kvwarm_plan[4] == 0
    stub._kvwarm_shed_chains.assert_called_once_with()
    assert meta["stages"] == [{"batch": 4, "failed": True, "vanished": 1}]


def test_capacity_envelope_folds_kvwarm_eligibility():
    Envelope = instrumented_scheduler_module._BenchmarkCapacityEnvelope
    base = dict(
        max_model_len=1024,
        max_num_scheduled_tokens=512,
        max_num_running_reqs=64,
        usable_blocks_without_watermark=100,
        usable_blocks_with_watermark=90,
        grid_invariants_digest="0" * 64,
    )
    eligible = Envelope(**base, kvwarm_eligible=True)
    ineligible = Envelope(**base, kvwarm_eligible=False)
    assert Envelope.common([eligible, eligible]).kvwarm_eligible is True
    assert Envelope.common([eligible, ineligible]).kvwarm_eligible is False
    # Older peers that do not report the field are treated as eligible.
    assert Envelope.from_dict(base).kvwarm_eligible is True
    with pytest.raises(RuntimeError, match="kvwarm_eligible"):
        Envelope.from_dict({**base, "kvwarm_eligible": "yes"})


def test_kvwarm_prepare_follows_peer_ineligibility(monkeypatch):
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    meta = {"warm_eligible": True, "skip_reason": None}
    stub._kvwarm_meta_init = lambda: meta
    stub._kvwarm_warm_eligible = lambda: True
    stub._bench_negotiated_capacity = SimpleNamespace(kvwarm_eligible=False)
    stub._bench_grid = deque()
    InstrumentedScheduler._kvwarm_prepare(stub, "decode")
    assert meta["skip_reason"] == "peer_ineligible"
    assert stub._kvwarm_eligible_cache is False


def _kvwarm_planner_stub(usable_blocks, groups=1, block_size=16):
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    meta = {"warm_eligible": True, "skip_reason": None}
    stub._kvwarm_meta_init = lambda: meta
    stub._kvwarm_warm_eligible = lambda: True
    stub._bench_synchronizer = None
    stub._bench_negotiated_capacity = None
    stub.max_model_len = 8192
    stub.num_lookahead_tokens = 0
    stub.cache_config = SimpleNamespace(block_size=block_size)
    stub.kv_cache_manager = SimpleNamespace(
        coordinator=SimpleNamespace(
            single_type_managers=[
                SimpleNamespace(block_size=block_size) for _ in range(groups)
            ]
        )
    )
    stub._bench_blocks_per_req = lambda depth, **_: groups * -(-depth // block_size)
    stub._bench_usable_blocks = lambda batch, reserve_watermark=False: usable_blocks
    return stub


def test_kvwarm_shadow_tail_blocks_worst_case():
    stub = _kvwarm_planner_stub(usable_blocks=0)
    # ctx one slot short of a boundary: 1 block for the admission write plus
    # ceil(headroom / block_size) for the steady steps.
    assert InstrumentedScheduler._kvwarm_shadow_tail_blocks(stub, 3) == 2
    assert InstrumentedScheduler._kvwarm_shadow_tail_blocks(stub, 1) == 2  # floor 2
    assert InstrumentedScheduler._kvwarm_shadow_tail_blocks(stub, 20) == 3
    two = _kvwarm_planner_stub(usable_blocks=0, groups=2)
    assert InstrumentedScheduler._kvwarm_shadow_tail_blocks(two, 3) == 4


def test_kvwarm_prepare_reserves_shadow_tail_blocks(monkeypatch):
    """A rung whose chains exactly fill the pool must leave room for the
    shadows' private tail blocks, or injection dies with
    "Cannot get N free blocks from the pool" (seen at batch=1024 on B200)."""
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    monkeypatch.setenv("DYN_BENCH_GIANT_KV_REPEATS", "3")
    batch, ctx = 4, 1000
    want = ctx + 1 + 3  # max(ctx) + 1 + repeats of steady-write headroom
    chain_blocks = -(-want // 16) * batch  # 63 blocks per chain, 252 total
    stub = _kvwarm_planner_stub(usable_blocks=chain_blocks)
    stub._bench_grid = deque(
        [
            BenchmarkPoint(
                point_type="decode",
                total_kv_read_tokens=batch * ctx,
                batch_size=batch,
            )
        ]
    )
    InstrumentedScheduler._kvwarm_prepare(stub, "decode")
    depth = stub._kvwarm_plan[batch]
    tail = InstrumentedScheduler._kvwarm_shadow_tail_blocks(stub, 3)
    assert tail == 2
    assert depth > 8
    assert depth < want, "chains alone filling the pool must be trimmed"
    assert (stub._bench_blocks_per_req(depth) + tail) * batch <= chain_blocks
    # The trimmed stage can no longer serve the point: it falls back to fake
    # injection instead of crashing the run.
    point = stub._bench_grid[-1]
    assert not InstrumentedScheduler._kvwarm_plan_covers(stub, point)


@pytest.mark.core
@pytest.mark.parametrize("ctx", [2, 1000])
def test_kvwarm_does_not_build_a_stage_over_budget_at_the_depth_floor(ctx, monkeypatch):
    # Four one-block chains fit, but the private tail block each shadow takes
    # at these contexts (exact per-rung reserve, one block per group here)
    # raises the warmup bound to eight. Reaching depth 8 (or starting below
    # it) must not mark the short point as covered by real KV.
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    stub = _kvwarm_planner_stub(usable_blocks=7)
    short = BenchmarkPoint(point_type="decode", batch_size=4, total_kv_read_tokens=8)
    deepest = replace(short, total_kv_read_tokens=4 * ctx)
    stub._bench_grid = deque([deepest, short] if ctx > 2 else [short])
    original_points = list(stub._bench_grid)

    stub._kvwarm_prepare("decode")

    assert stub._kvwarm_plan[4] == 0
    assert not stub._kvwarm_plan_covers(short)
    assert list(stub._bench_grid) == original_points
    assert stub._kvwarm_meta_init()["capacity_fallbacks"] == [
        {
            "batch": 4,
            "depth": min(ctx + 4, 8),
            "required_blocks": 8,
            "usable_blocks": 7,
        }
    ]
    stub._bench_active_req_ids = set()
    stub._bench_current_point = None
    stub._bench_synchronizer = None
    stub._bench_soft_timeout_elapsed = lambda: False
    stub._bench_frees_pending = lambda: False
    stub._kvwarm_start_stage = MagicMock()
    assert stub._kvwarm_step_busy() is False
    stub._kvwarm_start_stage.assert_not_called()

    fitted = _kvwarm_planner_stub(usable_blocks=12)
    fitted._bench_grid = deque([short])
    fitted._kvwarm_prepare("decode")
    assert fitted._kvwarm_plan_covers(short)
    assert "capacity_fallbacks" not in fitted._kvwarm_meta_init()


def test_kvwarm_plan_trims_depth_by_the_negotiated_pool(monkeypatch):
    """Every rank must derive the same plan, so the pool that trims a rung's
    depth is the group's negotiated figure, not this rank's own."""
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    monkeypatch.setenv("DYN_BENCH_GIANT_KV_REPEATS", "3")
    batch, ctx = 4, 1000
    want = ctx + 1 + 3
    chain_blocks = -(-want // 16) * batch
    stub = _kvwarm_planner_stub(usable_blocks=10**6)  # this rank: plenty
    stub._bench_negotiated_capacity = _benchmark_capacity(
        max_model_len=8192,
        usable_blocks_without_watermark=chain_blocks,
        usable_blocks_with_watermark=chain_blocks,
    )
    point = BenchmarkPoint(
        point_type="decode", total_kv_read_tokens=batch * ctx, batch_size=batch
    )
    stub._bench_grid = deque([point])
    InstrumentedScheduler._kvwarm_prepare(stub, "decode")
    depth = stub._kvwarm_plan[batch]
    tail = InstrumentedScheduler._kvwarm_shadow_tail_blocks(stub, 3)
    assert depth < want
    assert (stub._bench_blocks_per_req(depth) + tail) * batch <= chain_blocks
    # Without a negotiated envelope the local pool applies and the rung fits.
    local = _kvwarm_planner_stub(usable_blocks=10**6)
    local._bench_grid = deque([point])
    InstrumentedScheduler._kvwarm_prepare(local, "decode")
    assert local._kvwarm_plan[batch] == want


def test_kvwarm_plan_depth_cap_follows_the_negotiated_model_length(monkeypatch):
    """The plan caps chain depth by the group's model length, not this
    rank's, so every rank plans the same rungs; the gate's content probe
    uses the same cap (``_kvwarm_depth_cap``)."""
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    stub = _kvwarm_planner_stub(usable_blocks=10**6)
    stub.max_model_len = 8192
    stub._bench_negotiated_capacity = _benchmark_capacity(max_model_len=128)
    point = BenchmarkPoint(
        point_type="decode", total_kv_read_tokens=1_000, batch_size=1
    )
    stub._bench_grid = deque([point])
    assert InstrumentedScheduler._kvwarm_depth_cap(stub) == 124
    InstrumentedScheduler._kvwarm_prepare(stub, "decode")
    assert stub._kvwarm_plan[1] == 124
    stub._bench_negotiated_capacity = None
    assert InstrumentedScheduler._kvwarm_depth_cap(stub) == 8188


@pytest.mark.parametrize("ctx", [12, 13, 14, 15])
def test_kvwarm_plan_depth_covers_the_shadow_span_at_block_boundaries(ctx):
    """The plan margin, ``_kvwarm_point_need`` and the block check in
    ``_kvwarm_register_shadow`` must reserve the same ``injected + 1 +
    repeats`` span for every real-KV point (all of them run the repeated
    steady steps). A plan that budgeted a single steady step for non-giant
    points let ``_kvwarm_covers`` accept the rung's deepest point while its
    shadow needed one block more than the chain held whenever the chain
    depth landed on a block boundary -- a fatal 'too shallow' mid-run."""
    block_size = 16
    stub = _kvwarm_planner_stub(usable_blocks=10**6, block_size=block_size)
    # Default (non-giant) settings from the autouse fixture: repeats 3.
    repeats = InstrumentedScheduler._kvwarm_giant_repeats(stub)
    assert repeats == 3
    # batch=1: the point's context is ctx + 1 and it is admitted at ctx.
    point = BenchmarkPoint(
        point_type="decode", total_kv_read_tokens=ctx + 1, batch_size=1
    )
    stub._bench_grid = deque([point])
    InstrumentedScheduler._kvwarm_prepare(stub, "decode")
    depth = stub._kvwarm_plan[1]
    assert depth >= ctx + 1 + repeats
    assert InstrumentedScheduler._kvwarm_plan_covers(stub, point)
    # Live-chain coverage agrees with the plan for a chain of exactly that depth.
    stub._kvwarm_building = False
    stub._kvwarm_stage_batch = 1
    stub._kvwarm_chain_ids = ["chain"]
    stub._kvwarm_chain_prompts = {"chain": [1] * depth}
    assert InstrumentedScheduler._kvwarm_covers(stub, point, [ctx])
    # ...and so does the shadow's block check, with the headroom the point
    # will actually run (repeats steady steps) and a chain holding only the
    # blocks its prompt needs.
    chain = [_FakeBlock(i) for i in range(-(-depth // block_size))]
    mgr = _FakeManager(chain, cow=False)
    stub.kv_cache_manager = SimpleNamespace(
        block_pool=_FakePool(),
        coordinator=SimpleNamespace(single_type_managers=[mgr]),
    )
    table, _ = InstrumentedScheduler._kvwarm_register_shadow(
        stub, "shadow", "chain", ctx, repeats
    )
    assert len(table[0]) == -(-(ctx + 1 + repeats) // block_size)


def test_kvwarm_shadow_block_check_rejects_a_single_steady_step_margin():
    """The former non-giant plan built a 16-token chain (one block) for a rung
    whose deepest point is admitted at 13 tokens; a shadow that runs the
    default three steady steps writes positions 13..16, and position 16 needs
    a second block the chain never held."""
    stub, mgr, pool, chain = _shadow_stub(cow=False)
    mgr.req_to_blocks["chain"] = chain[:1]
    with pytest.raises(RuntimeError, match="too shallow"):
        InstrumentedScheduler._kvwarm_register_shadow(stub, "shadow", "chain", 13, 3)


def _fenced_frees(*, pending: bool) -> deque:
    """``Scheduler.deferred_frees`` shape: ``(fence_seq, blocks)`` entries
    that ``update_from_output`` drains once the fenced step is processed."""
    return deque([(3, [])]) if pending else deque()


def _kvwarm_busy_stub(point: BenchmarkPoint, *, chains=("chain-a",)):
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._kvwarm_plan = {4: 64, 2: 64}
    stub._bench_active_req_ids = set()
    stub._bench_current_point = None
    stub._bench_grid = deque([point])
    stub._bench_deadline_monotonic = None
    stub._bench_stop_requested = False
    stub._kvwarm_chain_ids = list(chains)
    stub._kvwarm_building = False
    stub._bench_synchronizer = None
    stub._kvwarm_start_stage = MagicMock()
    stub.deferred_frees = _fenced_frees(pending=False)

    def shed():
        # Like ``_kvwarm_shed_chains``: only a fleet that still holds chains
        # can leave blocks behind the fence; an empty shed is a no-op.
        if stub._kvwarm_chain_ids:
            stub.deferred_frees = _fenced_frees(pending=True)
        stub._kvwarm_chain_ids = []
        stub._kvwarm_stage_batch = None

    stub._kvwarm_shed_chains = MagicMock(side_effect=shed)
    return stub


def test_kvwarm_step_busy_stops_building_after_soft_timeout():
    point = BenchmarkPoint(point_type="decode", total_kv_read_tokens=256, batch_size=4)
    stub = _kvwarm_busy_stub(point)
    stub._bench_deadline_monotonic = 0.0  # already elapsed
    stub._kvwarm_shed_chains = MagicMock()  # parked chains: freed at once
    assert InstrumentedScheduler._kvwarm_step_busy(stub) is False
    stub._kvwarm_shed_chains.assert_called_once_with()
    stub._kvwarm_start_stage.assert_not_called()


def test_kvwarm_step_busy_yields_one_idle_step_while_shed_blocks_are_fenced():
    """A shed whose blocks are still behind the deferred-free fence hands the
    step to the real scheduler (True) so the in-flight output can drain them;
    the fake-fallback point proceeds (False) once the fence is clear."""
    point = BenchmarkPoint(point_type="decode", total_kv_read_tokens=4096, batch_size=4)
    stub = _kvwarm_busy_stub(point)
    stub._kvwarm_plan_covers = lambda pt: False  # fake-fallback point

    assert InstrumentedScheduler._kvwarm_step_busy(stub) is True
    stub._kvwarm_shed_chains.assert_called_once_with()
    stub._kvwarm_start_stage.assert_not_called()

    stub.deferred_frees.clear()  # update_from_output drained the fence
    assert InstrumentedScheduler._kvwarm_step_busy(stub) is False
    stub._kvwarm_shed_chains.assert_called_once_with()


def test_kvwarm_stage_switch_waits_for_fenced_frees_before_building():
    """Switching rungs sheds the old fleet; the next fleet is launched only
    once the old fleet's blocks have actually returned to the pool."""
    point = BenchmarkPoint(point_type="decode", total_kv_read_tokens=64, batch_size=2)
    stub = _kvwarm_busy_stub(point)
    stub._kvwarm_plan_covers = lambda pt: True
    stub._kvwarm_stage_batch = 4

    assert InstrumentedScheduler._kvwarm_step_busy(stub) is True
    stub._kvwarm_start_stage.assert_not_called()

    stub.deferred_frees.clear()
    assert InstrumentedScheduler._kvwarm_step_busy(stub) is True
    stub._kvwarm_start_stage.assert_called_once_with(2, 64)
    assert stub._kvwarm_shed_chains.call_count == 2


class _FakeBlock:
    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_cnt = 1
        self.is_null = False


class _FakePool:
    """``BlockPool`` reference semantics: ``touch`` is +1, ``get_new_blocks``
    hands out blocks at ref 1, ``free_blocks`` is -1 and a block joins the
    free queue only when it reaches 0 (a free past 0 is a double free)."""

    def __init__(self, next_id=1000):
        self.next_id = next_id
        self.touched = []
        self.freed = []
        self.free_queue = []

    def touch(self, blocks):
        self.touched.extend(blocks)
        for b in blocks:
            b.ref_cnt += 1

    def get_new_blocks(self, n):
        out = []
        for _ in range(n):
            out.append(_FakeBlock(self.next_id))
            self.next_id += 1
        return out

    def free_blocks(self, ordered_blocks):
        for b in ordered_blocks:
            assert b.ref_cnt > 0, f"double free of block {b.block_id}"
            b.ref_cnt -= 1
            self.freed.append(b)
            if b.ref_cnt == 0:
                self.free_queue.append(b)


class _FakeManager:
    """``SingleTypeKVCacheManager`` surface used by shadow registration.
    ``_apply_cow`` mirrors vLLM's: the table slot is redirected to the CoW
    block, which takes the retention ref, and the (source, cow) pair waits
    for ``take_pending_cow_copies``."""

    block_size = 16

    def __init__(self, chain_blocks, cow=True):
        self.req_to_blocks = {"chain": chain_blocks}
        self.num_cached_block = {}
        self.cows = []
        self._pending_cow_copies = []
        if cow:
            self._apply_cow = self._cow

    def _cow(self, req_id, idx, src, dst):
        assert self.req_to_blocks[req_id][idx] is src
        self.req_to_blocks[req_id][idx] = dst
        self._pending_cow_copies.append((src, dst))
        dst.ref_cnt += 1
        self.cows.append((src.block_id, dst.block_id))

    def take_pending_cow_copies(self):
        pending, self._pending_cow_copies = self._pending_cow_copies, []
        return pending

    def pop_blocks_for_free(self, req_id):
        self.num_cached_block.pop(req_id, None)
        return self.req_to_blocks.pop(req_id, [])


def _take_kv_cache_block_copies(manager):
    """``KVCacheManager.take_kv_cache_block_copies``: drain every manager's
    pending (source, cow) pairs into copy descriptors plus the retained
    endpoints (both blocks of every pair)."""
    pending = []
    for mgr in manager.coordinator.single_type_managers:
        pending.extend(mgr.take_pending_cow_copies())
    copies = [(src.block_id, dst.block_id) for src, dst in pending]
    return copies, [block for pair in pending for block in pair]


def _shadow_stub(cow=True):
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    chain = [_FakeBlock(i) for i in range(10)]  # 160 tokens
    mgr = _FakeManager(chain, cow=cow)
    pool = _FakePool()
    manager = SimpleNamespace(
        block_pool=pool, coordinator=SimpleNamespace(single_type_managers=[mgr])
    )
    if cow:
        # A vLLM whose managers fork with ``_apply_cow`` also drains the forks
        # at the manager level; older ones offer neither.
        manager.take_kv_cache_block_copies = lambda: _take_kv_cache_block_copies(
            manager
        )
    stub.kv_cache_manager = manager
    stub.cache_config = SimpleNamespace(block_size=16)
    return stub, mgr, pool, chain


def test_kvwarm_shadow_registration_shares_prefix_and_forks_tail_with_cow():
    stub, mgr, pool, chain = _shadow_stub(cow=True)
    # ctx=40 -> 2 shared full blocks, writes at 40..43 land in block 2 only
    table, zero_ids = InstrumentedScheduler._kvwarm_register_shadow(
        stub, "shadow", "chain", 40, 3
    )
    # Shared prefix takes the shadow's ref; the CoW source takes the hit-ref
    # that the retained release after the copy will consume (production
    # semantics: the source is a prefix-cache hit of the request).
    assert [b.block_id for b in pool.touched] == [0, 1, 2]
    assert all(chain[i].ref_cnt == 2 for i in range(3))
    assert mgr.cows == [(2, 1000)]
    assert table == ([0, 1, 1000],)
    assert zero_ids == []
    assert mgr.num_cached_block["shadow"] == 2


def test_kvwarm_shadow_registration_zero_fills_tail_without_cow():
    stub, mgr, pool, chain = _shadow_stub(cow=False)
    # ctx=47 with headroom 3 -> writes 47..50 span blocks 2 and 3
    table, zero_ids = InstrumentedScheduler._kvwarm_register_shadow(
        stub, "shadow", "chain", 47, 3
    )
    assert table == ([0, 1, 1000, 1001],)
    assert zero_ids == [1000, 1001]
    assert [b.block_id for b in mgr.req_to_blocks["chain"]] == list(range(10))


def test_kvwarm_shadow_registration_takes_tail_before_touching_prefix():
    """A pool that cannot supply the private tail must fail before any chain
    block is over-referenced (a leaked ref breaks reset_prefix_cache)."""
    stub, mgr, pool, chain = _shadow_stub(cow=True)

    def exhausted(n):
        raise ValueError(f"Cannot get {n} free blocks from the pool")

    pool.get_new_blocks = exhausted
    with pytest.raises(ValueError, match="free blocks"):
        InstrumentedScheduler._kvwarm_register_shadow(stub, "shadow", "chain", 40, 3)
    assert pool.touched == []
    assert all(b.ref_cnt == 1 for b in chain)
    assert "shadow" not in mgr.req_to_blocks


def test_kvwarm_shadow_pool_shortfall_matches_tail_arithmetic():
    stub, mgr, pool, chain = _shadow_stub(cow=True)
    pool.get_num_free_blocks = lambda: 3
    # ctx=40 -> writes 40..43 need block 2 only (1 fresh); ctx=47 -> writes
    # 47..50 span blocks 2 and 3 (2 fresh): 3 fresh blocks in total.
    assert InstrumentedScheduler._kvwarm_shadow_pool_shortfall(stub, [40, 47], 3) == 0
    pool.get_num_free_blocks = lambda: 2
    assert InstrumentedScheduler._kvwarm_shadow_pool_shortfall(stub, [40, 47], 3) == 1
    # Without the pool API the check is skipped rather than guessed.
    del pool.get_num_free_blocks
    assert InstrumentedScheduler._kvwarm_shadow_pool_shortfall(stub, [40, 47], 3) == 0


def test_kvwarm_shadow_registration_keeps_positional_table_for_sliding_window():
    """An admission cap bounds resident blocks, not the positional table: a
    sliding-window group keeps absolute positions (null placeholders included),
    so the shadow at ctx=152 forks table index 9, never the last ``cap`` entries."""
    stub, mgr, pool, chain = _shadow_stub(cow=True)
    mgr.max_admission_blocks_per_request = 4
    mgr.kv_cache_spec = SimpleNamespace(participates_in_prefix_caching=True)
    table, zero_ids = InstrumentedScheduler._kvwarm_register_shadow(
        stub, "shadow", "chain", 152, 3
    )
    assert table == ([0, 1, 2, 3, 4, 5, 6, 7, 8, 1000],)
    assert mgr.cows == [(9, 1000)]
    assert zero_ids == []
    assert mgr.num_cached_block["shadow"] == 9


def test_kvwarm_shadow_registration_forks_circular_tail_table():
    """GLM5-Next's k-pool tail: one circularly reused block per request
    (admission cap 1, excluded from prefix caching). The chain holds a single
    block whatever its depth; the shadow shares nothing and forks that block."""
    stub, mgr, pool, chain = _shadow_stub(cow=True)
    mgr.req_to_blocks["chain"] = chain[:1]
    mgr.block_size = 4
    mgr.max_admission_blocks_per_request = 1
    mgr.kv_cache_spec = SimpleNamespace(participates_in_prefix_caching=False)
    assert stub._bench_blocks_per_req(152, apply_admission_cap=True) == 1
    table, zero_ids = InstrumentedScheduler._kvwarm_register_shadow(
        stub, "shadow", "chain", 152, 3
    )
    assert table == ([1000],)
    assert mgr.cows == [(0, 1000)]
    assert zero_ids == []
    assert mgr.num_cached_block["shadow"] == 0


class _FakeMambaSpec:
    """Spec whose class name carries "Mamba", the key of the recurrent-group checks."""


class MambaManager(_FakeManager):
    def __init__(self, chain_blocks, cow=True):
        super().__init__(chain_blocks, cow=cow)
        self.kv_cache_spec = _FakeMambaSpec()


def test_kvwarm_live_state_shadow_forks_the_recurrent_read_slot_at_a_boundary():
    """At an exact block boundary vLLM reads the previous state at
    ceil(ctx/bs)-1, one position below ctx//bs. The live-state fork must cover
    that read slot too (``recurrent_shadow_range``), or the shadow starts from a
    pruned checkpoint: ctx=32, bs=16 -> positions 1..2 forked from the live block 9."""
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    chain = [_FakeBlock(i) for i in range(10)]
    mgr = MambaManager(chain, cow=True)
    pool = _FakePool()
    stub.kv_cache_manager = SimpleNamespace(
        block_pool=pool, coordinator=SimpleNamespace(single_type_managers=[mgr])
    )
    stub.cache_config = SimpleNamespace(block_size=16)
    stub._bench_hybrid_live_state = True
    stub._bench_random_kda = False
    table, zero_ids = InstrumentedScheduler._kvwarm_register_shadow(
        stub, "shadow", "chain", 32, 3
    )
    assert table == ([0, 1000, 1001],)
    assert mgr.cows == [(9, 1000), (9, 1001)]
    assert zero_ids == []
    assert mgr.num_cached_block["shadow"] == 1
    # the per-context reserve and the pool-shortfall mirror agree on the span
    assert InstrumentedScheduler._kvwarm_shadow_tail_blocks_for(stub, 32, 3) == 2
    assert InstrumentedScheduler._kvwarm_shadow_pool_shortfall(stub, [32], 3) == 0


class KpoolTailManager(_FakeManager):
    """Matches the circular-table predicate (admission cap, spec excluded from
    prefix caching); its ``SimpleNamespace`` spec is not a Mamba spec, so the
    live-state predicate does not match."""


def test_kvwarm_live_state_keeps_circular_kpool_geometry():
    """With live-state on, the k-pool tail (one circular block, admission cap 1,
    excluded from prefix caching) must keep its ring geometry: fork the single
    block, never walk ``recurrent_shadow_range`` positions (65 entries at ctx 255)."""
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    chain = [_FakeBlock(0)]
    mgr = KpoolTailManager(chain, cow=True)
    mgr.block_size = 4
    mgr.max_admission_blocks_per_request = 1
    mgr.kv_cache_spec = SimpleNamespace(participates_in_prefix_caching=False)
    pool = _FakePool()
    stub.kv_cache_manager = SimpleNamespace(
        block_pool=pool, coordinator=SimpleNamespace(single_type_managers=[mgr])
    )
    stub.cache_config = SimpleNamespace(block_size=16)
    stub._bench_hybrid_live_state = True
    stub._bench_random_kda = False
    table, zero_ids = InstrumentedScheduler._kvwarm_register_shadow(
        stub, "shadow", "chain", 255, 3
    )
    assert table == ([1000],)
    assert mgr.cows == [(0, 1000)]
    assert zero_ids == []
    assert InstrumentedScheduler._kvwarm_shadow_tail_blocks_for(stub, 255, 3) == 1
    assert InstrumentedScheduler._kvwarm_shadow_pool_shortfall(stub, [255], 3) == 0
    assert InstrumentedScheduler._kvwarm_shadow_tail_blocks(stub, 3) == 2


def _newer_vllm_shadow_stub(manager_cls, chain_len, cap=None):
    """Shadow stub on newer vLLM: the manager has no kv_cache_spec, and its group,
    found through kv_cache_group_id, names the manager class."""
    stub, mgr, pool, chain = _shadow_stub(cow=True)
    mgr.req_to_blocks["chain"] = chain[:chain_len]
    mgr.kv_cache_group_id = 0
    if cap is not None:
        mgr.max_admission_blocks_per_request = cap
    stub.kv_cache_manager.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(
                kv_cache_specs={"l0": object()},
                manager_cls=manager_cls,
                prefix_cacheable=False,
            )
        ]
    )
    return stub, mgr, pool, chain


def test_kvwarm_shadow_registration_forks_the_ring_block_on_newer_vllm():
    """CircularBufferManager claims one ring block per request and has no
    admission cap. Walking positions at ctx 64 with headroom 2 would need 5
    blocks of 16 tokens, so the shadow must fork the ring block instead."""
    stub, mgr, pool, chain = _newer_vllm_shadow_stub(CircularBufferManager, 1)
    table, zero_ids = InstrumentedScheduler._kvwarm_register_shadow(
        stub, "shadow", "chain", 64, 2
    )
    assert table == ([1000],)
    assert mgr.cows == [(0, 1000)]
    assert zero_ids == []
    assert stub._kvwarm_circular_table_manager(mgr)
    assert InstrumentedScheduler._kvwarm_shadow_tail_blocks_for(stub, 64, 2) == 1
    assert stub._bench_blocks_per_req(152, apply_admission_cap=True) == 1


def test_kvwarm_bounded_replay_window_keeps_its_positional_table_on_newer_vllm():
    """A bounded-replay sliding window is left out of prefix caching like a
    ring, but its table stays positional: the shadow at ctx 40 shares blocks
    0 and 1 and forks block 2."""
    stub, mgr, pool, chain = _newer_vllm_shadow_stub(SlidingWindowManager, 4, cap=4)
    assert not stub._kvwarm_circular_table_manager(mgr)
    table, zero_ids = InstrumentedScheduler._kvwarm_register_shadow(
        stub, "shadow", "chain", 40, 3
    )
    assert table == ([0, 1, 1000],)
    assert mgr.cows == [(2, 1000)]
    assert zero_ids == []
    assert InstrumentedScheduler._kvwarm_shadow_tail_blocks_for(stub, 40, 3) == 1


def test_kvwarm_plan_keeps_kimi_long_context_real_kv_coverage(monkeypatch):
    """Kimi K3 TP8/DCP8 layout (three align-mode recurrent groups, block 1536;
    one attention group, effective block 12288): a 1M-token batch-8 point must
    stay on real-KV warm-up. The resident recurrent estimate is the allocator's
    (align pair + prefill checkpoint), not a token-proportional retention term."""
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    monkeypatch.setenv("DYN_BENCH_GIANT_KV_REPEATS", "3")
    stub = _kvwarm_planner_stub(usable_blocks=2144)
    del stub._bench_blocks_per_req  # exercise the real footprint arithmetic
    stub.max_model_len = 1048576
    stub.block_size = 12288
    stub.cache_config = SimpleNamespace(block_size=12288)
    managers = [
        SimpleNamespace(
            block_size=1536,
            mamba_cache_mode="align",
            num_speculative_blocks=0,
            kv_cache_spec=SimpleNamespace(num_prefill_checkpoint_blocks=1),
        )
        for _ in range(3)
    ]
    managers.append(SimpleNamespace(block_size=12288))
    stub.kv_cache_manager = SimpleNamespace(
        coordinator=SimpleNamespace(single_type_managers=managers)
    )
    context = 1_000_000
    point = BenchmarkPoint(
        point_type="decode",
        benchmark_id=1,
        batch_size=8,
        total_kv_read_tokens=8 * context,
    )
    stub._bench_grid = deque([point])
    stub._kvwarm_prepare("decode")
    assert stub._bench_blocks_per_req(context + 4, resident_chain=True) == 91
    assert stub._kvwarm_plan[8] == context + 4
    assert stub._kvwarm_plan_covers(point)


def test_kvwarm_reserve_uses_the_admission_context_at_a_block_boundary(monkeypatch):
    """The shadow is admitted at ctx-1 with ``repeats`` steady steps. At a block
    boundary the recurrent read slot moves one position down, so the reserve
    must be taken at that geometry: ctx 33 -> admission 32 needs 3 private
    blocks (1 attention + recurrent positions 1..2), not the 2 that
    ``(33, 1 + repeats)`` suggests. A pool that fits only the smaller reserve
    must NOT admit the warm stage at the measured depth."""
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    monkeypatch.setenv("DYN_BENCH_GIANT_KV_REPEATS", "3")
    stub = _kvwarm_planner_stub(usable_blocks=37, groups=2)
    stub._bench_hybrid_live_state = True
    stub._bench_random_kda = False
    stub.kv_cache_manager.coordinator.single_type_managers[
        1
    ].kv_cache_spec = _FakeMambaSpec()
    assert InstrumentedScheduler._kvwarm_shadow_tail_blocks_for(stub, 32, 3) == 3
    assert InstrumentedScheduler._kvwarm_shadow_tail_blocks_for(stub, 33, 4) == 2
    point = BenchmarkPoint(
        point_type="decode", benchmark_id=1, batch_size=4, total_kv_read_tokens=4 * 33
    )
    stub._bench_grid = deque([point])
    stub._kvwarm_prepare("decode")
    # depth 37 with the 3-block reserve needs (6 + 3) * 4 = 36 > 35 (0.95 pool):
    # the rung is trimmed below the point instead of admitting an underfunded stage
    assert stub._kvwarm_plan[4] < 37
    assert not stub._kvwarm_plan_covers(point)


def _dp_planner_stub(monkeypatch, points, usable_blocks=100):
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    stub = _kvwarm_planner_stub(usable_blocks=usable_blocks)
    stub._bench_dp_size = 2
    stub._bench_expected_points = sum(
        EAGER_WARMUP_REASON not in p.sample_reasons for p in points
    )
    stub._bench_grid = deque(points)
    return stub


def test_kvwarm_dp_filter_rejects_uncovered_explicit_points(monkeypatch):
    covered = BenchmarkPoint(
        point_type="decode",
        benchmark_id=1,
        batch_size=1,
        total_kv_read_tokens=16,
        sample_reasons=["explicit"],
    )
    deep = BenchmarkPoint(
        point_type="decode",
        benchmark_id=2,
        batch_size=3,
        total_kv_read_tokens=1500,
        sample_reasons=["explicit"],
    )
    stub = _dp_planner_stub(monkeypatch, [covered, deep])
    with pytest.raises(
        RuntimeError, match=r"explicit decode point.*batch=3, total_kv_read_tokens=1500"
    ):
        stub._kvwarm_prepare("decode")


def test_kvwarm_dp_filter_counts_only_real_points(monkeypatch):
    covered = BenchmarkPoint(
        point_type="decode", benchmark_id=1, batch_size=1, total_kv_read_tokens=16
    )
    replica = replace(covered, benchmark_id=3, sample_reasons=[EAGER_WARMUP_REASON])
    deep = BenchmarkPoint(
        point_type="decode", benchmark_id=2, batch_size=3, total_kv_read_tokens=1500
    )
    stub = _dp_planner_stub(monkeypatch, [covered, deep, replica])
    stub._kvwarm_prepare("decode")
    kept = list(stub._bench_grid)
    assert [(p.batch_size, p.total_kv_read_tokens) for p in kept] == [(1, 16), (1, 16)]
    assert stub._bench_expected_points == 1
    # IDs are left to ``_bench_build_grid``, which numbers the final order.
    assert {p.benchmark_id for p in kept} == {1, 3}


def test_kvwarm_dp_filter_marks_decode_missing_when_nothing_is_covered(monkeypatch):
    """Attention-DP keeps real-KV decode points only. When the plan covers none of
    them the decode phase is gone, and the artifact must not report a complete,
    usable run with zero decode measurements."""
    deep = BenchmarkPoint(
        point_type="decode", benchmark_id=1, batch_size=3, total_kv_read_tokens=1500
    )
    stub = _dp_planner_stub(monkeypatch, [deep])
    stub._bench_missing_phases = []
    stub._kvwarm_prepare("decode")
    assert list(stub._bench_grid) == []
    assert stub._bench_expected_points == 0
    assert stub._bench_missing_phases == ["decode"]


@pytest.mark.core
def test_kvwarm_dp_filter_rebases_native_plan_without_dropped_points(monkeypatch):
    """Attention-DP removes the native points the plan cannot cover before
    ``_bench_build_grid`` assigns public IDs, so only the remaining executions
    keep plan entries, and a dropped point's capacity fallback has no ID."""
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    monkeypatch.setenv("DYN_BENCH_GIANT_KV_REPEATS", "3")
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    _install_test_capacity_preflight(
        stub, _benchmark_capacity(usable_blocks_without_watermark=4)
    )
    stub._bench_config = BenchmarkConfig(mode="decode")
    stub._bench_explicit_points = None
    stub._bench_grid = deque()
    stub._bench_grid_built = False
    stub._bench_missing_phases = []
    stub._bench_dp_size = 2
    stub.num_lookahead_tokens = 0
    stub._bench_blocks_per_req = lambda tokens, **_: -(-tokens // 16)
    # No align-mode state group, so native stages need no extra headroom.
    stub.kv_cache_manager.coordinator = SimpleNamespace(single_type_managers=[])
    stub._kvwarm_warm_eligible = lambda: True
    stub._kvwarm_native = True
    points = [
        BenchmarkPoint(
            point_type="decode",
            benchmark_id=0,
            batch_size=2,
            total_kv_read_tokens=2 * context,
        )
        for context in (31, 17, 2)
    ]
    stub._bench_generate_decode_grid = lambda: stub._bench_grid.extend(points)
    stub._bench_eager_warmup_points = lambda: []

    stub._bench_build_grid()

    grid = list(stub._bench_grid)
    # Context 31 needs six blocks with its repeated writes; the pool has four.
    assert [(p.benchmark_id, p.total_kv_read_tokens) for p in grid] == [(1, 34), (2, 4)]
    assert stub._bench_expected_points == 2
    assert sorted(stub._kvwarm_plan) == [(1, 2, 34), (2, 2, 4)]
    assert all(stub._kvwarm_plan_covers(point) for point in grid)
    assert stub._kvwarm_meta["capacity_fallbacks"] == [
        {
            "benchmark_id": None,
            "batch": 2,
            "total_kv_read_tokens": 62,
            "depth": 30,
            "required_blocks": 6,
            "usable_blocks": 4,
        }
    ]


def test_giant_fake_off_by_batch_correction_requires_a_steady_sample():
    """The admission step also measures ``declared - batch``; only a recorded steady
    sample (``kvwarm_steady_sample``, set by both save paths) may be accepted at the
    measured coordinate. A giant fake point that reached its deadline with the
    admission FPM alone is a validation skip, not a decode measurement."""
    stub = SimpleNamespace(
        _kvwarm_giant_threshold=lambda: 1000, _kvwarm_flag_on=lambda: True
    )
    point = BenchmarkPoint(
        point_type="decode",
        benchmark_id=1,
        batch_size=2,
        total_kv_read_tokens=2000,
        sample_reasons=["kvwarm_fake_fallback"],
    )
    scheduled = {"num_decode_requests": 2, "sum_decode_kv_tokens": 1998}
    admission_only = {"scheduled_requests": scheduled}
    assert (
        InstrumentedScheduler._bench_fpm_validation_failure(stub, point, admission_only)
        == "measured_decode_context_mismatch"
    )
    steady = {"scheduled_requests": scheduled, "kvwarm_steady_sample": True}
    assert (
        InstrumentedScheduler._bench_fpm_validation_failure(stub, point, steady) is None
    )
    # the median marker alone is not the steady evidence
    median_only = {"scheduled_requests": scheduled, "kvwarm_giant_median_of": 3}
    assert (
        InstrumentedScheduler._bench_fpm_validation_failure(stub, point, median_only)
        == "measured_decode_context_mismatch"
    )


def _giant_fake_point():
    return BenchmarkPoint(
        point_type="decode",
        benchmark_id=1,
        batch_size=2,
        total_kv_read_tokens=2000,
        sample_reasons=["kvwarm_fake_fallback"],
    )


def test_two_fpm_save_path_records_the_steady_sample_at_the_measured_coordinate(
    monkeypatch,
):
    """`DYN_BENCH_GIANT_KV_REPEATS=1` (or a pool/model-length limit) reduces a giant
    fake point to admission plus one steady step. That path keeps the steady FPM
    and must mark it as recorded, so the off-by-batch correction accepts it and the
    point is saved at the measured coordinate."""
    monkeypatch.setenv("DYN_BENCH_GIANT_KV_THRESHOLD", "1000")
    scheduled = {"num_decode_requests": 2, "sum_decode_kv_tokens": 1998}
    stub = _benchmark_save_stub(
        _giant_fake_point(),
        [
            {"scheduled_requests": dict(scheduled), "wall_time": 0.5},
            {"scheduled_requests": dict(scheduled), "wall_time": 0.02},
        ],
    )
    stub._bench_expected_fpms = 2

    InstrumentedScheduler._bench_save_current_point(stub)

    assert stub._bench_skipped_points == []
    (result,) = stub._bench_results
    assert result.point.total_kv_read_tokens == 1998
    assert "giant_fake_off_by_batch" in result.point.sample_reasons
    (fpm,) = result.fpms
    assert fpm["wall_time"] == 0.02, "the admission step is scaffolding"
    assert fpm["kvwarm_steady_sample"] is True


def test_off_by_batch_correction_rekeys_every_rank_measurement(monkeypatch):
    """Each rank keys its measurement evidence at the declared coordinate before
    the group exchange. The merge rejects a point_key that differs from the group
    point, so the correction must re-key every rank's evidence -- including the
    copies a follower receives from the coordinator."""
    monkeypatch.setenv("DYN_BENCH_GIANT_KV_THRESHOLD", "1000")
    scheduled = {"num_decode_requests": 2, "sum_decode_kv_tokens": 1998}
    key = instrumented_scheduler_module.benchmark_content_point_key
    declared = key(dataclasses.asdict(_giant_fake_point()))
    peer = {
        "counter_id": 1,
        "dp_rank": 0,
        "wall_time": 0.02,
        "scheduled_requests": dict(scheduled),
        "kvwarm_steady_sample": True,
        "benchmark_measurement": {"point_key": declared},
    }
    stub = _benchmark_save_stub(
        _giant_fake_point(),
        [
            {"scheduled_requests": dict(scheduled), "dp_rank": 1, "wall_time": 0.5},
            {"scheduled_requests": dict(scheduled), "dp_rank": 1, "wall_time": 0.02},
        ],
    )
    stub._bench_expected_fpms = 2
    stub._bench_dp_size = 2
    stub._fpm_dp_rank = 1
    stub._bench_deadline_monotonic = None
    stub._bench_synchronizer = SimpleNamespace(
        collect_result=lambda point, fpms, **_: (
            instrumented_scheduler_module._BenchmarkGroupResult(
                rank_results=json.loads(
                    json.dumps(
                        [{"dp_rank": 0, "fpms": [peer]}, {"dp_rank": 1, "fpms": fpms}]
                    )
                ),
                stop_requested=False,
            )
        )
    )

    InstrumentedScheduler._bench_save_current_point(stub)

    (group,) = stub._bench_iteration_groups
    assert group["point"]["total_kv_read_tokens"] == 1998
    measured = key(group["point"])
    assert measured != declared
    assert [
        result["fpms"][0]["benchmark_measurement"]["point_key"]
        for result in group["rank_results"]
    ] == [measured, measured]
    (fpm,) = stub._bench_results[0].fpms
    assert fpm["benchmark_measurement"]["point_key"] == measured


def test_two_fpm_save_path_skips_an_admission_only_giant_sample(monkeypatch):
    monkeypatch.setenv("DYN_BENCH_GIANT_KV_THRESHOLD", "1000")
    scheduled = {"num_decode_requests": 2, "sum_decode_kv_tokens": 1998}
    stub = _benchmark_save_stub(
        _giant_fake_point(), [{"scheduled_requests": dict(scheduled)}]
    )
    stub._bench_expected_fpms = 2

    InstrumentedScheduler._bench_save_current_point(stub)

    assert stub._bench_results == []
    assert [s.reason for s in stub._bench_skipped_points] == [
        "measured_decode_context_mismatch"
    ]


@pytest.mark.core
@pytest.mark.parametrize(
    "warmup,reasons,accepted",
    [
        ("on", ["kvwarm_fake_fallback"], True),
        ("on", [], True),
        ("on", ["kvwarm_real_kv"], False),
        ("off", [], False),
    ],
    ids=["fake_fallback", "gate_skipped", "real_kv", "legacy"],
)
def test_giant_off_by_batch_correction_accepts_every_synthetic_warmup_point(
    monkeypatch, warmup, reasons, accepted
):
    """Gate-skipped points run the same synthetic injection and giant repeats as
    fake fallbacks but carry no stamp; the correction still accepts them, and
    still rejects real-KV and legacy points."""
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", warmup)
    monkeypatch.setenv("DYN_BENCH_GIANT_KV_THRESHOLD", "1000")
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    point = replace(_giant_fake_point(), sample_reasons=reasons)
    steady = {
        "scheduled_requests": {"num_decode_requests": 2, "sum_decode_kv_tokens": 1998},
        "kvwarm_steady_sample": True,
    }

    assert stub._bench_fpm_validation_failure(point, steady) == (
        None if accepted else "measured_decode_context_mismatch"
    )


def test_kvwarm_shadow_registration_rejects_too_shallow_chain():
    stub, mgr, pool, chain = _shadow_stub()
    with pytest.raises(RuntimeError, match="too shallow"):
        InstrumentedScheduler._kvwarm_register_shadow(stub, "shadow", "chain", 158, 3)


def test_kvwarm_chain_parks_only_after_in_flight_tokens_drain():
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    chain = SimpleNamespace(
        request_id="chain-a", num_computed_tokens=8, num_output_placeholders=1
    )
    stub._kvwarm_chain_ids = ["chain-a"]
    stub._kvwarm_chain_prompts = {"chain-a": [1] * 8}
    stub.requests = {"chain-a": chain}
    stub.running = [chain]
    stub._kvwarm_building = True
    stub._kvwarm_stage_batch = 1
    stub._bench_synchronizer = None
    stub._kvwarm_meta_init = lambda: {"stages": []}
    # In flight: parked at once (no new steps get scheduled) but the stage
    # stays pending until the in-flight token lands.
    assert InstrumentedScheduler._kvwarm_monitor_build(stub) is True
    assert stub.running == []
    assert stub._kvwarm_building is True
    # Drained: the stage completes.
    chain.num_output_placeholders = 0
    assert InstrumentedScheduler._kvwarm_monitor_build(stub) is True
    assert stub._kvwarm_building is False


# ---------------------------------------------------------------------------
# Attention-DP: a stage's verdict is the group's, never one rank's
# ---------------------------------------------------------------------------
#
# Under attention-DP every rank builds the same rung (the plan comes from the
# negotiated envelope) but a chain can vanish, or the pool can fall short of
# the shadows' tails, on one rank only. Zeroing the plan there alone would
# send that rank to fake injection while its peers inject real KV: READY
# summaries differ and the sweep aborts. The outcome is therefore settled
# through a round every rank runs at the same point of every idle
# decode-sweep step, before its forward: ranks block only together, and the
# group settles the rung in the same step everywhere.


def _kvwarm_group_stage_stub(*, chains=("chain-a", "chain-b"), synchronizer=None):
    point = BenchmarkPoint(point_type="decode", total_kv_read_tokens=256, batch_size=4)
    stub = _kvwarm_busy_stub(point, chains=chains)
    stub._kvwarm_plan = {4: 128}  # covers the point: max(63) + 1 + 3 <= 128
    stub._bench_synchronizer = MagicMock() if synchronizer is None else synchronizer
    if synchronizer is None:
        stub._bench_synchronizer.timeout_seconds = 10.0
    stub._kvwarm_building = True
    stub._kvwarm_stage_batch = 4
    stub._kvwarm_stage_t0 = time.monotonic()
    stub._kvwarm_chain_prompts = {chain: [1] * 8 for chain in chains}
    stub.requests = {
        chain: SimpleNamespace(
            request_id=chain, num_computed_tokens=8, num_output_placeholders=0
        )
        for chain in chains
    }
    stub.running = []
    meta = {"stages": []}
    stub._kvwarm_meta_init = lambda: meta
    stub._kvwarm_stage_shadow_shortfall = lambda batch: 0
    return stub, meta


def _round_views(*views):
    """side_effect for a mocked ``stage_round``: one group view per step."""
    return [instrumented_scheduler_module._BenchmarkStageRound(*view) for view in views]


def test_kvwarm_stage_is_settled_by_the_group_round_in_the_same_step():
    stub, meta = _kvwarm_group_stage_stub()
    sync = stub._bench_synchronizer
    # Step 1: this rank's build completes while a peer is still building.
    # Step 2: every rank is done and the verdict is ok.
    sync.stage_round.side_effect = _round_views((False, None), (True, True))

    assert InstrumentedScheduler._kvwarm_step_busy(stub) is True
    assert stub._kvwarm_building is False
    assert stub._kvwarm_stage_local[:2] == (4, True)
    assert meta["stages"] == []
    assert InstrumentedScheduler._kvwarm_step_busy(stub) is True
    assert stub._kvwarm_stage_local is None
    assert [entry["batch"] for entry in meta["stages"]] == [4]
    assert meta["stages"][0]["depth"] == 8 and "failed" not in meta["stages"][0]
    assert sync.stage_round.call_args_list == [
        call(1, 4, "done", True),
        call(2, 4, "done", True),
    ]
    # Step 3: nothing pending; the point flow resumes from shared state, and
    # the round still runs (phase "none") so every rank stays in step.
    sync.stage_round.side_effect = _round_views((False, None))
    assert InstrumentedScheduler._kvwarm_step_busy(stub) is False
    assert sync.stage_round.call_args_list[-1] == call(3, 4, "none", None)
    assert stub._kvwarm_plan[4] == 128
    stub._kvwarm_shed_chains.assert_not_called()


def test_kvwarm_round_keeps_a_building_rank_in_step():
    """A rank still building reports "building" and hands the step to the
    real scheduler; the round runs on every step regardless."""
    stub, meta = _kvwarm_group_stage_stub()
    stub.requests["chain-a"].num_computed_tokens = 2  # still building
    sync = stub._bench_synchronizer
    sync.stage_round.side_effect = _round_views((False, None), (False, None))

    assert InstrumentedScheduler._kvwarm_step_busy(stub) is True
    assert InstrumentedScheduler._kvwarm_step_busy(stub) is True
    assert stub._kvwarm_building is True and stub._kvwarm_stage_local is None
    assert sync.stage_round.call_args_list == [
        call(1, 4, "building", None),
        call(2, 4, "building", None),
    ]
    assert meta["stages"] == []


def test_kvwarm_group_fallback_zeroes_the_plan_and_sheds_a_healthy_fleet():
    stub, meta = _kvwarm_group_stage_stub()
    sync = stub._bench_synchronizer
    sync.stage_round.side_effect = _round_views((False, None), (True, False))

    assert (
        InstrumentedScheduler._kvwarm_step_busy(stub) is True
    )  # 1: done ok, peers pending
    assert InstrumentedScheduler._kvwarm_step_busy(stub) is True  # 2: the group says no
    assert stub._kvwarm_plan[4] == 0
    stub._kvwarm_shed_chains.assert_called_once_with()
    (entry,) = meta["stages"]
    assert entry["batch"] == 4 and entry["failed"] is True
    assert entry["group_fallback"] is True
    # The rung's points now take fake injection: the shed blocks drain behind
    # the fence first, then the fake path proceeds; each step still rounds.
    sync.stage_round.side_effect = _round_views((False, None), (False, None))
    assert InstrumentedScheduler._kvwarm_step_busy(stub) is True  # 3: fence
    stub.deferred_frees.clear()
    assert InstrumentedScheduler._kvwarm_step_busy(stub) is False  # 4: fake path
    assert sync.stage_round.call_args_list[-2:] == [
        call(3, None, "none", None),
        call(4, None, "none", None),
    ]
    stub._kvwarm_start_stage.assert_not_called()


def test_kvwarm_local_stage_failure_is_reported_done_and_not_ok():
    stub, meta = _kvwarm_group_stage_stub()
    del stub.requests["chain-a"]  # vanished during the build
    sync = stub._bench_synchronizer
    sync.stage_round.side_effect = _round_views((False, None), (True, False))

    assert InstrumentedScheduler._kvwarm_step_busy(stub) is True
    # Survivors are released at once, but the plan waits for the group; the
    # status still names the rung the fleet was built for.
    stub._kvwarm_shed_chains.assert_called_once_with()
    assert stub._kvwarm_stage_local[:2] == (4, False)
    assert sync.stage_round.call_args_list == [call(1, 4, "done", False)]
    assert stub._kvwarm_plan[4] == 128 and meta["stages"] == []
    assert InstrumentedScheduler._kvwarm_step_busy(stub) is True
    assert stub._kvwarm_plan[4] == 0
    assert meta["stages"] == [
        {"batch": 4, "failed": True, "vanished": 1, "group_fallback": True}
    ]


def test_kvwarm_stage_pool_shortfall_fails_the_rung_for_the_group():
    """The per-point pool check of injection would skip a point on one rank
    alone; under attention-DP the rung's worst case is checked once the
    fleet is parked and goes into the group verdict through the round."""
    stub, meta = _kvwarm_group_stage_stub()
    stub._kvwarm_stage_shadow_shortfall = lambda batch: 3
    sync = stub._bench_synchronizer
    sync.stage_round.side_effect = _round_views((True, False))

    assert InstrumentedScheduler._kvwarm_step_busy(stub) is True
    assert sync.stage_round.call_args_list == [call(1, 4, "done", False)]
    # Once for the local failure, once more when the group falls back.
    assert stub._kvwarm_shed_chains.call_count == 2
    assert meta["stages"] == [
        {"batch": 4, "failed": True, "pool_shortfall": 3, "group_fallback": True}
    ]


def test_kvwarm_soft_timeout_mid_build_abandons_the_stage_through_the_round():
    """A rank that reaches the soft timeout while its fleet is still building
    closes the stage as failed and keeps rounding, so peers are never left
    waiting for a report that will not come."""
    stub, meta = _kvwarm_group_stage_stub()
    stub.requests["chain-a"].num_computed_tokens = 2  # still building
    stub._bench_deadline_monotonic = 0.0  # soft timeout elapsed
    sync = stub._bench_synchronizer
    sync.stage_round.side_effect = _round_views((True, False))

    assert InstrumentedScheduler._kvwarm_step_busy(stub) is True
    assert sync.stage_round.call_args_list == [call(1, 4, "done", False)]
    assert meta["stages"] == [
        {"batch": 4, "failed": True, "soft_timeout": True, "group_fallback": True}
    ]
    stub._kvwarm_start_stage.assert_not_called()


def test_kvwarm_stage_settles_locally_without_a_synchronizer():
    stub, meta = _kvwarm_group_stage_stub()
    stub._bench_synchronizer = None
    stub._kvwarm_stage_shadow_shortfall = MagicMock()

    assert InstrumentedScheduler._kvwarm_step_busy(stub) is True
    assert stub._kvwarm_stage_local is None
    assert [entry["batch"] for entry in meta["stages"]] == [4]
    stub._kvwarm_stage_shadow_shortfall.assert_not_called()
    assert InstrumentedScheduler._kvwarm_step_busy(stub) is False


def test_kvwarm_round_delays_the_follower_step_until_the_group_view_arrives():
    """The delayed-decision regression: rank 0's group view is broadcast
    later than any follower poll would have been. With a round the
    follower's step cannot complete until the view arrives, so both ranks
    settle the rung in the same step and resume the point flow on the same
    step; neither can idle into a collective the other has already left."""
    rank0, rank1 = _stage_pair(timeout=5)
    send_to_all = rank0._send_to_all

    def delayed_send(identities, message):
        time.sleep(0.3)
        send_to_all(identities, message)

    rank0._send_to_all = delayed_send
    stubs = [_kvwarm_group_stage_stub(synchronizer=sync)[0] for sync in (rank0, rank1)]
    sequences = {0: [], 1: []}
    finished = {0: [], 1: []}

    def drive(rank, stub):
        for _step in range(3):
            sequences[rank].append(InstrumentedScheduler._kvwarm_step_busy(stub))
            finished[rank].append(time.monotonic())

    threads = [
        threading.Thread(target=drive, args=(rank, stub))
        for rank, stub in enumerate(stubs)
    ]
    started = time.monotonic()
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
            assert not thread.is_alive()
        # Step 1: both builds complete and the round settles the rung at once;
        # steps 2 and 3: nothing pending, the point flow resumes. Identical.
        assert sequences[0] == sequences[1] == [True, False, False]
        for stub in stubs:
            assert stub._kvwarm_stage_local is None and stub._kvwarm_plan[4] == 128
        # The follower's first step ended only after the delayed broadcast,
        # within the same instant as rank 0's.
        assert finished[1][0] - started >= 0.25
        assert abs(finished[1][0] - finished[0][0]) < 0.2
    finally:
        rank1.close()
        rank0.close()


def test_kvwarm_stage_shadow_shortfall_takes_the_rung_worst_case(monkeypatch):
    monkeypatch.setenv("DYN_BENCH_GIANT_KV_REPEATS", "3")
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._kvwarm_plan = {4: 128, 2: 128}
    stub._bench_grid = deque(
        [
            BenchmarkPoint(point_type="decode", total_kv_read_tokens=256, batch_size=4),
            BenchmarkPoint(point_type="decode", total_kv_read_tokens=188, batch_size=4),
            BenchmarkPoint(point_type="decode", total_kv_read_tokens=64, batch_size=2),
        ]
    )
    seen = []

    def shortfall(injected, headroom):
        seen.append((list(injected), headroom))
        return 5 if injected[0] == 46 else 0

    stub._kvwarm_shadow_pool_shortfall = shortfall
    assert InstrumentedScheduler._kvwarm_stage_shadow_shortfall(stub, 4) == 5
    # Only this rung's covered points, with the full repeat count as headroom.
    assert seen == [([63] * 4, 3), ([46] * 4, 3)]


# ---------------------------------------------------------------------------
# Benchmark request retirement goes through the scheduler's abort path
# ---------------------------------------------------------------------------
#
# Chains and benchmark requests are retired with ``finish_requests`` +
# ``RequestStatus.FINISHED_ABORTED`` (vllm/v1/core/sched/scheduler.py): it
# drops them from the waiting, skipped and running queues and runs
# ``_free_request`` (KV-connector and encoder-cache callbacks,
# ``finished_req_ids`` for the worker, the deferred-free fence, the
# ``self.requests`` removal). Editing those structures by hand skipped every
# callback and left a chain still queued in ``waiting`` mid-build to be
# re-admitted against a ``self.requests`` entry that no longer existed.


def test_kvwarm_shed_chains_aborts_every_chain_through_finish_requests():
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub.finish_requests = MagicMock()
    stub._kvwarm_chain_ids = ["chain-a", "chain-b"]
    stub._kvwarm_chain_prompts = {"chain-a": [1] * 8, "chain-b": [1] * 8}
    stub._kvwarm_stage_batch = 2
    stub._kvwarm_building = True

    InstrumentedScheduler._kvwarm_shed_chains(stub)

    stub.finish_requests.assert_called_once_with(
        ["chain-a", "chain-b"], RequestStatus.FINISHED_ABORTED
    )
    assert stub._kvwarm_chain_ids == []
    assert stub._kvwarm_chain_prompts == {}
    assert stub._kvwarm_stage_batch is None
    assert stub._kvwarm_building is False

    # Nothing left to shed: the abort path is not entered at all.
    InstrumentedScheduler._kvwarm_shed_chains(stub)
    stub.finish_requests.assert_called_once()


def test_bench_cleanup_finishes_live_requests_and_forgets_borrowed_shadows():
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub.finish_requests = MagicMock()
    stub._bench_active_req_ids = {"__bench_0", "__bench_1", "__bench_2"}
    # __bench_2 already left through vLLM's own finish path.
    stub.requests = {"__bench_0": object(), "__bench_1": object()}
    stub._kvwarm_borrowed_ids = {"__bench_1", "__bench_9"}
    stub._schedule_times = deque([1.0])
    stub._bench_extra_steps_left = 2

    InstrumentedScheduler._bench_cleanup_requests(stub)

    ids, status = stub.finish_requests.call_args.args
    assert sorted(ids) == ["__bench_0", "__bench_1"]
    assert status is RequestStatus.FINISHED_ABORTED
    assert stub._bench_active_req_ids == set()
    assert stub._kvwarm_borrowed_ids == {"__bench_9"}
    assert len(stub._schedule_times) == 0
    assert stub._bench_extra_steps_left == 0


# ---------------------------------------------------------------------------
# Deferred-free fence: nothing draws from the pool while released blocks
# are still owed to it
# ---------------------------------------------------------------------------
#
# With ``defer_block_free`` (async scheduling on a KV consumer) the parent's
# ``_free_request_blocks`` parks the blocks of a request whose last step is
# still in flight in ``deferred_frees``; ``update_from_output`` returns them
# to the pool once that step's output is processed. A shed or cleanup that
# lands in this window must yield one idle step instead of injecting into a
# pool that is short of those blocks, and the prefix-cache reset must wait
# for them (a block with ref_cnt > 0 makes ``reset_prefix_cache`` fail).


def test_bench_step_decode_waits_for_fenced_frees_before_injecting():
    point = BenchmarkPoint(point_type="decode", total_kv_read_tokens=48, batch_size=3)
    stub = _steady_injection_stub(point)
    stub.deferred_frees = _fenced_frees(pending=True)

    assert InstrumentedScheduler._bench_step_decode(stub) is None
    stub._bench_inject_fake_decode.assert_not_called()
    stub._bench_stop_at_timeout_boundary.assert_not_called()
    assert list(stub._bench_grid) == [point]

    stub.deferred_frees.clear()
    assert InstrumentedScheduler._bench_step_decode(stub) is not None
    stub._bench_inject_fake_decode.assert_called_once_with([15, 15, 15])


def test_bench_done_step_idles_until_fenced_frees_drain():
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_phase = _BenchPhase.DONE
    stub._bench_start_timing = MagicMock()
    stub._bench_build_grid = MagicMock()
    stub._bench_clear_prefix_cache = MagicMock(return_value=False)
    stub._bench_synchronizer = MagicMock()
    stub._bench_finish_timing = MagicMock()
    stub._bench_deactivate = MagicMock()
    stub._bench_write_results = MagicMock()

    assert InstrumentedScheduler._bench_step(stub) is None

    stub._bench_clear_prefix_cache.assert_called_once_with()
    stub._bench_synchronizer.synchronize_cleanup.assert_not_called()
    stub._bench_finish_timing.assert_not_called()
    stub._bench_deactivate.assert_not_called()
    stub._bench_write_results.assert_not_called()
    assert stub._bench_phase == _BenchPhase.DONE


def test_clear_prefix_cache_waits_for_fenced_frees_and_tolerates_a_fenced_abort():
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_prefix_cache_cleared = False
    stub.kv_cache_manager = SimpleNamespace(
        reset_prefix_cache=MagicMock(return_value=False)
    )
    stub.deferred_frees = _fenced_frees(pending=True)

    # DONE step: no attempt while blocks are fenced; the step idles instead.
    assert InstrumentedScheduler._bench_clear_prefix_cache(stub) is False
    stub.kv_cache_manager.reset_prefix_cache.assert_not_called()

    # Abort: try anyway; a failure with fenced blocks is reported, not fatal
    # (the abort re-raises its own error, which ends the engine core).
    assert (
        InstrumentedScheduler._bench_clear_prefix_cache(stub, allow_pending=True)
        is False
    )
    stub.kv_cache_manager.reset_prefix_cache.assert_called_once_with()
    assert stub._bench_prefix_cache_cleared is False

    # Nothing fenced and still failing: a leak, which raises.
    stub.deferred_frees.clear()
    with pytest.raises(RuntimeError, match="failed to clear"):
        InstrumentedScheduler._bench_clear_prefix_cache(stub, allow_pending=True)

    # Drained and the reset succeeds: cleared, and the flag keeps its meaning.
    stub.kv_cache_manager.reset_prefix_cache.return_value = True
    assert InstrumentedScheduler._bench_clear_prefix_cache(stub) is True
    assert stub._bench_prefix_cache_cleared is True


def test_schedule_advances_the_deferred_free_fence_for_benchmark_steps():
    """Benchmark-built outputs bypass the parent's ``schedule()``, which is
    where ``sched_step_seq`` advances for every non-empty step (matched by
    ``processed_step_seq`` in ``update_from_output``). Without the mirror a
    request retired while its benchmark step is still in flight compares as
    already processed and is freed at once instead of behind the fence."""
    stub = _make_decode_sweep_stub(connector=None)
    stub._bench_synchronize_output = MagicMock()
    stub._schedule_times = deque()
    stub.defer_block_free = True
    stub.sched_step_seq = 5

    stub._bench_step = MagicMock(
        return_value=SimpleNamespace(total_num_scheduled_tokens=3)
    )
    InstrumentedScheduler.schedule(stub)
    assert stub.sched_step_seq == 6
    stub._update_after_schedule.assert_called_once()

    # An empty benchmark output (injection shortfall) advances nothing, like
    # the parent's 0-token steps.
    stub._bench_step = MagicMock(
        return_value=SimpleNamespace(total_num_scheduled_tokens=0)
    )
    InstrumentedScheduler.schedule(stub)
    assert stub.sched_step_seq == 6

    # Without the fence the counter is never touched.
    stub.defer_block_free = False
    stub._bench_step = MagicMock(
        return_value=SimpleNamespace(total_num_scheduled_tokens=3)
    )
    InstrumentedScheduler.schedule(stub)
    assert stub.sched_step_seq == 6


# ---------------------------------------------------------------------------
# Shadow registration: all-or-nothing across KV-cache groups, and the full
# reference lifecycle of one shadow
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("failure", ["pool_exhausted", "too_shallow"])
def test_kvwarm_shadow_registration_unwinds_earlier_groups_on_failure(failure):
    """Hybrid layouts register one shadow per KV-cache group. A failure in a
    later group must leave no trace of the earlier ones: their tails go back
    to the pool and their chain blocks keep exactly the chain's reference
    (an over-referenced chain block breaks reset_prefix_cache)."""
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    chain_a = [_FakeBlock(i) for i in range(10)]
    chain_b = [_FakeBlock(100 + i) for i in range(10)]
    mgr_a = _FakeManager(chain_a, cow=True)
    mgr_b = _FakeManager(chain_b, cow=True)
    pool = _FakePool()
    stub.kv_cache_manager = SimpleNamespace(
        block_pool=pool,
        coordinator=SimpleNamespace(single_type_managers=[mgr_a, mgr_b]),
    )
    stub.cache_config = SimpleNamespace(block_size=16)
    if failure == "pool_exhausted":
        take = pool.get_new_blocks

        def get_new_blocks(n):
            if pool.next_id > 1000:  # the first group's tail is already out
                raise ValueError(f"Cannot get {n} free blocks from the pool")
            return take(n)

        pool.get_new_blocks = get_new_blocks
        expected = pytest.raises(ValueError, match="free blocks")
    else:
        mgr_b.req_to_blocks["chain"] = chain_b[:2]
        expected = pytest.raises(RuntimeError, match="too shallow")

    with expected:
        InstrumentedScheduler._kvwarm_register_shadow(stub, "shadow", "chain", 40, 3)

    # ctx=40, headroom 3: one private tail block per group. The first group's
    # tail was taken and is back in the pool; the second was never taken.
    assert [b.block_id for b in pool.freed] == [1000]
    assert pool.free_queue == pool.freed
    assert pool.touched == []
    assert all(b.ref_cnt == 1 for b in chain_a + chain_b)
    for mgr in (mgr_a, mgr_b):
        assert "shadow" not in mgr.req_to_blocks
        assert "shadow" not in mgr.num_cached_block
        assert mgr.cows == []
        assert mgr.take_pending_cow_copies() == []


@pytest.mark.parametrize("cow", [True, False])
def test_kvwarm_shadow_lifecycle_returns_every_reference(cow):
    """Reference accounting of one shadow from registration to chain release,
    step by step against vLLM 0.28:

    1. ``_kvwarm_register_shadow``: shared prefix +1 (``BlockPool.touch``);
       fresh tail block at ref 1 (``BlockPool.get_new_blocks``). With CoW the
       source tail block gets +1 (the hit-ref a partial prefix hit carries in
       production) and the fresh block +1 retention
       (``SingleTypeKVCacheManager._apply_cow``).
    2. Retention release (CoW only): ``_kvwarm_inject_borrowed`` drains
       ``KVCacheManager.take_kv_cache_block_copies`` right after registration
       and returns both endpoints through ``BlockPool.free_blocks`` (-1 each);
       the copies themselves ride on the admission step.
    3. Shadow release: ``finish_requests`` -> ``_free_request`` ->
       ``_free_request_blocks`` -> ``KVCacheManager.free`` ->
       ``SingleTypeKVCacheManager.free`` =
       ``free_blocks(reversed(pop_blocks_for_free(req_id)))``.
    4. Chain release: the same path for the chain.

    Afterwards every block sits at ref 0 exactly once: nothing was freed
    past 0 and nothing stays referenced (which would fail
    ``reset_prefix_cache``)."""
    stub, mgr, pool, chain = _shadow_stub(cow=cow)
    # ctx=40 -> blocks 0,1 shared; the shadow writes 40..43 in block 2 only.
    ctx, headroom = 40, 3

    # 1. registration
    table, zero_ids = InstrumentedScheduler._kvwarm_register_shadow(
        stub, "shadow", "chain", ctx, headroom
    )
    shadow_blocks = mgr.req_to_blocks["shadow"]
    src, fresh = chain[2], shadow_blocks[2]
    assert shadow_blocks[:2] == chain[:2] and fresh is not src
    assert table == ([0, 1, fresh.block_id],)
    assert [b.ref_cnt for b in chain[:2]] == [2, 2]
    if cow:
        assert (src.ref_cnt, fresh.ref_cnt) == (2, 2)
        assert zero_ids == []
        # 2. retention release
        copies = InstrumentedScheduler._kvwarm_take_cow_copies(stub)
        assert copies == [(src.block_id, fresh.block_id)]
        assert (src.ref_cnt, fresh.ref_cnt) == (1, 1)
        assert pool.free_queue == []
        assert mgr.take_pending_cow_copies() == []
    else:
        assert (src.ref_cnt, fresh.ref_cnt) == (1, 1)
        assert zero_ids == [fresh.block_id]

    # 3. shadow release
    pool.free_blocks(reversed(mgr.pop_blocks_for_free("shadow")))
    assert "shadow" not in mgr.num_cached_block
    assert fresh.ref_cnt == 0 and pool.free_queue == [fresh]
    assert [b.ref_cnt for b in chain] == [1] * len(chain)

    # 4. chain release
    pool.free_blocks(reversed(mgr.pop_blocks_for_free("chain")))
    assert all(b.ref_cnt == 0 for b in chain)
    assert mgr.req_to_blocks == {}
    assert sorted(b.block_id for b in pool.free_queue) == sorted(
        b.block_id for b in [*chain, fresh]
    )
    assert len(pool.free_queue) == len(chain) + 1


def _kvwarm_injection_stub(chain_ids):
    """Everything ``_kvwarm_inject_borrowed`` reads, over the fake pool and a
    CoW manager; every chain owns ten blocks (160 tokens) at ref 1, parked."""
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    chains = {
        chain_id: [_FakeBlock(100 * index + i) for i in range(10)]
        for index, chain_id in enumerate(chain_ids)
    }
    mgr = _FakeManager(chains[chain_ids[0]], cow=True)
    mgr.req_to_blocks = dict(chains)
    pool = _FakePool()
    pool.get_num_free_blocks = lambda: 10
    manager = SimpleNamespace(
        block_pool=pool,
        coordinator=SimpleNamespace(single_type_managers=[mgr]),
        num_kv_cache_groups=1,
    )
    manager.take_kv_cache_block_copies = lambda: _take_kv_cache_block_copies(manager)
    stub.kv_cache_manager = manager
    stub.cache_config = SimpleNamespace(block_size=16)
    stub._kvwarm_chain_ids = list(chain_ids)
    stub._kvwarm_chain_prompts = {chain_id: list(range(160)) for chain_id in chain_ids}
    stub.requests = {
        chain_id: SimpleNamespace(request_id=chain_id) for chain_id in chain_ids
    }
    stub.running = []
    stub.finished_req_ids = set()
    stub._bench_seq = 0
    stub._bench_active_req_ids = set()
    stub._kvwarm_borrowed_ids = set()
    stub._bench_block_hasher = None
    stub._bench_extra_steps_left = 3
    stub.connector = None
    stub.ec_connector = None
    stub.defer_block_free = True
    stub.deferred_frees = deque()
    stub._free_cow_retained_blocks = MagicMock()
    return stub, mgr, pool, chains


def test_kvwarm_inject_borrowed_releases_cow_retentions_before_the_step_runs():
    """Under ``defer_block_free`` the parent's ``_free_cow_retained_blocks``
    would park the retention release behind the fence and drain it in the
    admission step's ``update_from_output`` -- inside the steady step's
    measured window. The injection releases it at once instead: the chain
    and the shadow's own table keep both endpoints alive until the point's
    untimed cleanup."""
    stub, mgr, pool, chains = _kvwarm_injection_stub(["chain-a"])
    chain = chains["chain-a"]

    output = InstrumentedScheduler._kvwarm_inject_borrowed(stub, [40])

    shadow = mgr.req_to_blocks["__bench_0"]
    src, cow = chain[2], shadow[2]
    assert output.total_num_scheduled_tokens == 1
    assert output.kv_cache_block_copies == [(src.block_id, cow.block_id)]
    assert output.scheduled_new_reqs[0].block_ids == ([0, 1, cow.block_id],)
    assert output.scheduled_new_reqs[0].num_computed_tokens == 40
    assert len(output.scheduled_new_reqs[0].prompt_token_ids) == 41
    # Retentions released here (-1 each); the chain still owns the source and
    # the shadow's table still owns the fork, so nothing reaches the pool.
    assert pool.freed == [src, cow]
    assert (src.ref_cnt, cow.ref_cnt) == (1, 1)
    assert pool.free_queue == []
    assert mgr.take_pending_cow_copies() == []
    assert list(stub.deferred_frees) == []
    stub._free_cow_retained_blocks.assert_not_called()
    assert stub._bench_active_req_ids == {"__bench_0"}
    assert stub._kvwarm_borrowed_ids == {"__bench_0"}
    assert stub.requests["__bench_0"].status == RequestStatus.RUNNING


def test_kvwarm_inject_borrowed_drops_queued_copies_when_a_later_shadow_fails():
    """A failure while registering the second shadow leaves the first one's
    fork queued in the manager. The step it would have ridden on is never
    built, so the injection drops the queue and releases the retentions;
    the abort path's cleanup then finds every block at exactly the chain's
    and the shadow's own references and the prefix-cache reset succeeds."""
    stub, mgr, pool, chains = _kvwarm_injection_stub(["chain-a", "chain-b"])
    chain_a, chain_b = chains["chain-a"], chains["chain-b"]
    take = pool.get_new_blocks

    def get_new_blocks(n):
        if pool.next_id > 1000:  # the first shadow's tail is already out
            raise ValueError(f"Cannot get {n} free blocks from the pool")
        return take(n)

    pool.get_new_blocks = get_new_blocks

    with pytest.raises(ValueError, match="free blocks"):
        InstrumentedScheduler._kvwarm_inject_borrowed(stub, [40, 40])

    cow = mgr.req_to_blocks["__bench_0"][2]
    assert mgr.take_pending_cow_copies() == []
    # First shadow: shared prefix +1, source hit-ref released, fork held by
    # the shadow's table only.
    assert [b.ref_cnt for b in chain_a] == [2, 2, 1] + [1] * 7
    assert cow.ref_cnt == 1
    # Second shadow: nothing registered, its chain untouched.
    assert "__bench_1" not in mgr.req_to_blocks
    assert all(b.ref_cnt == 1 for b in chain_b)
    assert stub._bench_active_req_ids == {"__bench_0"}

    # The abort path: finish the shadows, shed the chains, reset the cache.
    def finish_requests(req_ids, status):
        assert status is RequestStatus.FINISHED_ABORTED
        for req_id in req_ids:
            pool.free_blocks(reversed(mgr.pop_blocks_for_free(req_id)))
            stub.requests.pop(req_id, None)

    stub.finish_requests = finish_requests
    stub._schedule_times = deque()
    stub._kvwarm_stage_batch = 2
    stub._kvwarm_building = False
    stub._bench_prefix_cache_cleared = False
    every_block = [*chain_a, *chain_b, cow]
    stub.kv_cache_manager.reset_prefix_cache = lambda: all(
        b.ref_cnt == 0 for b in every_block
    )

    InstrumentedScheduler._bench_cleanup_requests(stub)
    assert InstrumentedScheduler._bench_clear_prefix_cache(stub, allow_pending=True)
    assert stub._bench_prefix_cache_cleared is True
    assert sorted(b.block_id for b in pool.free_queue) == sorted(
        b.block_id for b in every_block
    )
    assert len(pool.free_queue) == len(every_block)


# ---------------------------------------------------------------------------
# Fake decode injection commits its blocks to the prefix cache in the
# untimed window
# ---------------------------------------------------------------------------


def test_bench_inject_fake_decode_caches_blocks_before_the_request_runs():
    """``allocate_slots(..., delay_cache_blocks=True)`` leaves the prefix-cache
    commit to the caller. The injection must do it right there, after the
    allocation and before the request joins ``running``: otherwise the async
    scheduler commits every block inside the admission step's
    ``update_from_output`` and that CPU loop is booked into the steady step's
    inter-update wall time."""
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_seq = 0
    stub._bench_active_req_ids = set()
    stub.requests = {}
    stub.finished_req_ids = set()
    stub._bench_block_hasher = None
    stub.connector = None
    stub.ec_connector = None
    stub.kv_cache_manager = MagicMock()
    stub.kv_cache_manager.num_kv_cache_groups = 1
    stub.kv_cache_manager.take_new_block_ids = MagicMock(return_value=None)

    order: list[str] = []

    class _Running(list):
        def append(self, req):
            order.append("running")
            super().append(req)

    stub.running = _Running()
    blocks = MagicMock()
    blocks.get_block_ids.return_value = ([0, 1],)

    def allocate_slots(req, num_new_tokens, **kwargs):
        order.append("allocate")
        assert kwargs.get("delay_cache_blocks") is True
        return blocks

    def cache_blocks(req, num_computed_tokens):
        order.append("cache")
        # The full context, not the padded prompt, is what the request has
        # computed and what its block hashes may be committed for.
        assert num_computed_tokens == req.num_computed_tokens == 16

    stub.kv_cache_manager.allocate_slots = allocate_slots
    stub.kv_cache_manager.cache_blocks = cache_blocks

    output = InstrumentedScheduler._bench_inject_fake_decode(stub, context_lengths=[16])

    assert order == ["allocate", "cache", "running"]
    assert output.total_num_scheduled_tokens == 1
    assert stub._bench_active_req_ids == {"__bench_0"}
    assert stub.requests["__bench_0"].status == RequestStatus.RUNNING


def test_hybrid_decode_capacity_reserves_state_turnover_and_prefill_checkpoints():
    """A long-context batch can fit MLA while exhausting the shared state pool."""
    stub = _grid_stub_with_kv_capacity(num_gpu_blocks=2145, block_size=12288)
    stub.max_model_len = 1048576
    stub.max_num_running_reqs = 32
    managers = [
        SimpleNamespace(
            block_size=1536,
            mamba_cache_mode="align",
            num_speculative_blocks=0,
            kv_cache_spec=SimpleNamespace(num_prefill_checkpoint_blocks=1),
        )
        for _ in range(3)
    ]
    managers.append(SimpleNamespace(block_size=12288))  # already DCP-resolved
    stub.kv_cache_manager = SimpleNamespace(
        coordinator=SimpleNamespace(single_type_managers=managers)
    )
    context = 1048573
    assert stub._bench_blocks_per_req(context + 1) == 95  # 86 attention + 9 state
    assert stub._bench_decode_point_feasible(22, 22 * context)
    assert not stub._bench_decode_point_feasible(23, 23 * context)


@pytest.mark.parametrize("context", [1, 15, 16, 17, 40])
def test_random_kda_shadow_keeps_attention_prefix_but_owns_sparse_state(context):
    stub, attention, pool, chain = _shadow_stub(cow=True)
    stub._bench_random_kda = True
    state_chain = [_FakeBlock(900)]  # a deep chain retains one current state
    kda = _FakeManager(state_chain)
    kda.kv_cache_spec = _make_mamba_spec(block_size=16, mamba_cache_mode="align")
    pool.null_block = _FakeBlock(0)
    pool.null_block.is_null = True
    stub.kv_cache_manager.coordinator.single_type_managers.append(kda)
    table, zero_ids = stub._kvwarm_register_shadow("shadow", "chain", context, 3)
    first, end = instrumented_scheduler_module.recurrent_shadow_range(context, 3, 16)
    assert table[1][:first] == [0] * first
    assert len(table[1]) == end
    assert table[1][first:] == zero_ids
    assert all(block_id >= 1000 for block_id in zero_ids)
    assert 900 not in table[1]
    assert state_chain[0].ref_cnt == 1
    assert kda.cows == []
    assert pool.null_block.ref_cnt == 1
    assert table[0][: context // 16] == [b.block_id for b in chain[: context // 16]]
    assert set(table[0]).isdisjoint(zero_ids)


def test_random_kda_state_manager_resolves_specs_through_group_binding():
    """Newer vLLM managers carry kv_cache_group_id and no kv_cache_spec; the
    random-state predicate must resolve them like the state-group detection."""
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_random_kda = True
    state = _make_mamba_spec(block_size=16, mamba_cache_mode="align")
    groups = [
        SimpleNamespace(kv_cache_specs={"mla": object()}, layer_names=["mla"]),
        SimpleNamespace(kv_cache_specs={"kda": state}, layer_names=["kda"]),
    ]
    attention = SimpleNamespace(kv_cache_group_id=0, block_size=16)
    kda = SimpleNamespace(kv_cache_group_id=1, block_size=16)
    stub.kv_cache_manager = SimpleNamespace(
        kv_cache_config=SimpleNamespace(kv_cache_groups=groups),
        coordinator=SimpleNamespace(single_type_managers=[attention, kda]),
    )
    assert not stub._kvwarm_random_state_manager(attention)
    assert stub._kvwarm_random_state_manager(kda)
    assert stub._kvwarm_random_state_resolved()
    # A state manager that cannot be bound to its group must not admit random mode.
    kda.kv_cache_group_id = None
    assert not stub._kvwarm_random_state_manager(kda)
    assert not stub._kvwarm_random_state_resolved()


@pytest.mark.parametrize(
    "manager_name,base,reach,policy",
    [
        ("FullAttentionManager", None, 0, "full"),
        ("RSWAManager", "full_base", 0, "full"),
        ("SinkFullAttentionManager", "full_base", 0, "full"),
        ("SlidingWindowManager", object, 127, "window"),
        ("DFlashSlidingWindowManager", object, 127, "window"),
        ("CircularBufferManager", object, 0, "other"),
    ],
)
def test_kv_group_policy_reads_the_manager_policy_on_newer_vllm(
    manager_name, base, reach, policy
):
    """Newer vLLM groups carry no kv_cache_spec; the policy comes from the
    group's manager class (subclasses included) and its sliding-window reach."""
    full = instrumented_scheduler_module.FullAttentionManager
    if base is None:
        manager_cls = full
    else:
        manager_cls = type(manager_name, (full if base == "full_base" else base,), {})
    group = SimpleNamespace(
        kv_cache_specs={"l0": object()},
        manager_cls=manager_cls,
        sliding_window_reach=reach,
    )
    assert instrumented_scheduler_module._kv_group_policy(group) == policy


def test_random_kda_allows_hybrid_warm_chains_without_expert_parallelism(monkeypatch):
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP", "on")
    stub = _kvwarm_gate_stub(state_groups=("FullAttentionSpec", "MambaSpec"), ep=False)
    # The random-state gate counts vLLM's single-type managers, one per group.
    stub.kv_cache_manager.coordinator = SimpleNamespace(
        single_type_managers=[
            SimpleNamespace(kv_cache_spec=group.kv_cache_spec)
            for group in stub.kv_cache_manager.kv_cache_config.kv_cache_groups
        ]
    )
    stub._bench_random_kda = True
    assert stub._kvwarm_warm_eligible()
    assert stub._kvwarm_meta["skip_reason"] is None


# --------------------------------------------------------------------------
# Engine provenance (AIC-1950)
# --------------------------------------------------------------------------


class _ProvenanceBackend(enum.Enum):
    """Stands in for vLLM's AttentionBackendEnum: a plain Enum whose value is
    a class path, so json.dumps() raises on it and only ``.name`` is usable."""

    FLASHINFER_MLA = "vllm.v1.attention.backends.mla.flashinfer.FlashInferMLA"


class _ProvenanceQuantMode(enum.IntEnum):
    """Stands in for KVQuantMode: an IntEnum that would silently serialise as
    a bare integer."""

    FP8_PER_TENSOR = 1


class _ProvenanceDtype:
    """Stands in for a torch dtype: not JSON-serialisable, str() is
    ``torch.<name>``."""

    def __str__(self) -> str:
        return "torch.bfloat16"


class _ProvenanceNumpyScalar:
    """Stands in for a numpy/torch scalar: has ``.item()``, but str() would
    produce a wrapper repr rather than the bare value."""

    def __init__(self, value):
        self._value = value

    def item(self):
        return self._value

    def __str__(self) -> str:
        return f"array({self._value})"


@dataclasses.dataclass
class _ProvenanceEplbConfig:
    window_size: int = 100
    num_redundant_experts: int = 0


class MLAAttentionSpec(SimpleNamespace):
    """The class name is the payload: the provenance block records
    ``type(spec).__name__`` for every KV cache group."""


class UniformTypeKVCacheSpecs(SimpleNamespace):
    """Stands in for vLLM's wrapper spec: same class name as the real type,
    so ``type(spec).__name__`` reports it accurately. Its own dtype/
    head_size/num_kv_heads stay unset -- real values live in the wrapped
    ``kv_cache_specs``."""


class _ExplodingConfig:
    """Any attribute read raises, which getattr(..., default) does not
    swallow: exercises the capture_error path."""

    def __getattr__(self, name):
        raise RuntimeError("boom")


def _provenance_vllm_config(
    *,
    with_indexer: bool = True,
    with_layout: bool = True,
):
    hf_config = SimpleNamespace(model_type="deepseek_v32")
    if with_indexer:
        hf_config.index_topk = 2048
        hf_config.index_n_heads = 64
        hf_config.index_head_dim = 128
    attention_config = SimpleNamespace(
        backend=_ProvenanceBackend.FLASHINFER_MLA,
        backend_per_kind={"mla_attention": _ProvenanceBackend.FLASHINFER_MLA},
        mla_prefill_backend=None,
        flash_attn_version=3,
        use_trtllm_attention=None,
        indexer_kv_dtype="auto",
        resolve_indexer_kv_dtype=lambda default: default,
    )
    cache_config = SimpleNamespace(
        cache_dtype="fp8_ds_mla",
        block_size=64,
        enable_prefix_caching=True,
        num_gpu_blocks=1234,
    )
    spec = MLAAttentionSpec(
        dtype=_ProvenanceDtype(),
        head_size=576,
        num_kv_heads=1,
        block_size=64,
        kv_quant_mode=_ProvenanceQuantMode.FP8_PER_TENSOR,
    )
    kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec)],
        kv_cache_layout="LBNHC" if with_layout else None,
    )
    model_config = SimpleNamespace(
        dtype=_ProvenanceDtype(),
        max_model_len=163840,
        architectures=["DeepseekV32ForCausalLM"],
        model="/weights/dsv32",
        quantization="modelopt_fp4",
        model_arch_config=SimpleNamespace(
            quantization_config={"quant_method": "modelopt_fp4", "group_size": 16}
        ),
        hf_config=hf_config,
    )
    vllm_config = SimpleNamespace(
        model_config=model_config,
        cache_config=cache_config,
        attention_config=attention_config,
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=8192,
            max_num_seqs=256,
            async_scheduling=True,
            enable_chunked_prefill=True,
            long_prefill_token_threshold=0,
        ),
        parallel_config=SimpleNamespace(
            data_parallel_size=16,
            data_parallel_rank=3,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=2,
            decode_context_parallel_size=1,
            enable_expert_parallel=True,
            enable_eplb=False,
            all2all_backend="deepep_low_latency",
            eplb_config=_ProvenanceEplbConfig(),
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            cudagraph_capture_sizes=[8, 2, 1, 0],
            max_cudagraph_capture_size=8,
        ),
        speculative_config=None,
        quant_config=None,
    )
    return vllm_config, kv_cache_config


def test_json_safe_coerces_enums_dtypes_and_dataclasses():
    coerce = instrumented_scheduler_module._json_safe

    assert coerce(_ProvenanceBackend.FLASHINFER_MLA) == "FLASHINFER_MLA"
    assert coerce(_ProvenanceQuantMode.FP8_PER_TENSOR) == "FP8_PER_TENSOR"
    assert coerce(_ProvenanceDtype()) == "bfloat16"
    assert coerce(_ProvenanceEplbConfig()) == {
        "window_size": 100,
        "num_redundant_experts": 0,
    }
    assert coerce({"a": [1, _ProvenanceBackend.FLASHINFER_MLA]}) == {
        "a": [1, "FLASHINFER_MLA"]
    }
    assert coerce(None) is None
    assert coerce(True) is True
    assert coerce(7) == 7
    assert coerce("plain") == "plain"
    json.dumps(coerce({"nested": _ProvenanceEplbConfig()}))
    # Sets/frozensets: hash order is per-process and would break Task 2's
    # cross-rank equality check, so they must come back sorted.
    assert coerce({3, 1, 2}) == [1, 2, 3]
    assert coerce(frozenset({"b", "a", "c"})) == ["a", "b", "c"]
    # Mixed types aren't mutually comparable (int < str raises); falls back
    # to sorting by str(), still deterministic.
    assert coerce({1, "a"}) == [1, "a"]
    # numpy/torch scalars: .item() before the str() fallback.
    assert coerce(_ProvenanceNumpyScalar(42)) == 42


@pytest.mark.parametrize("hash_lookahead", [None, 0, 3])
def test_bench_capture_engine_records_requested_engine_facts(hash_lookahead):
    vllm_config, kv_cache_config = _provenance_vllm_config()
    if hash_lookahead is not None:
        vllm_config.num_hash_lookahead_tokens = hash_lookahead

    engine = instrumented_scheduler_module._bench_capture_engine(
        vllm_config,
        kv_cache_config,
        cudagraph_mode="FULL_AND_PIECEWISE",
        cudagraph_capture_sizes=[1, 2, 8],
        # Deliberately different from the fixture's vllm_config.parallel_
        # config.data_parallel_rank (3): proves data_parallel_rank in the
        # emitted block comes from this parameter, not from re-reading
        # parallel_config, which vLLM zeroes for dense-model DP children.
        dp_rank=7,
    )

    assert engine["attention"] == {
        "backend_requested": "FLASHINFER_MLA",
        "backend_per_kind": {"mla_attention": "FLASHINFER_MLA"},
        "mla_prefill_backend_requested": None,
        "flash_attn_version": 3,
        "use_trtllm_attention": None,
        "indexer_kv_dtype": "fp8",
        "indexer_kv_dtype_configured": "auto",
        "backend_resolved": None,
        "mla_prefill_backend_resolved": None,
        "resolution": "pending_worker_probe",
        "indexer": {
            "index_topk": 2048,
            "index_n_heads": 64,
            "index_head_dim": 128,
        },
    }
    assert engine["kv_cache"] == {
        "cache_dtype": "fp8_ds_mla",
        "block_size": 64,
        "enable_prefix_caching": True,
        "num_hash_lookahead_tokens": hash_lookahead or 0,
        "kv_cache_layout": "LBNHC",
        "groups": [
            {
                "type": "MLAAttentionSpec",
                "dtype": "bfloat16",
                "head_size": 576,
                "num_kv_heads": 1,
                "block_size": 64,
                "kv_quant_mode": "FP8_PER_TENSOR",
            }
        ],
    }
    assert engine["quantization"] == {
        "method": "modelopt_fp4",
        "checkpoint_config": {"quant_method": "modelopt_fp4", "group_size": 16},
        "quant_config_class": None,
    }
    assert engine["scheduler"] == {
        "max_num_batched_tokens": 8192,
        "max_num_seqs": 256,
        "async_scheduling": True,
        "enable_chunked_prefill": True,
        "long_prefill_token_threshold": 0,
    }
    assert engine["model"] == {
        "dtype": "bfloat16",
        "model_type": "deepseek_v32",
        "architectures": ["DeepseekV32ForCausalLM"],
        "model": "/weights/dsv32",
    }
    assert engine["parallel"] == {
        "data_parallel_size": 16,
        "data_parallel_rank": 7,
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "prefill_context_parallel_size": 2,
        "decode_context_parallel_size": 1,
        "enable_expert_parallel": True,
        "enable_eplb": False,
        "all2all_backend": "deepep_low_latency",
        "eplb_config": {"window_size": 100, "num_redundant_experts": 0},
    }
    assert engine["speculative"] is None
    assert engine["graph"] == {
        "cudagraph_mode": "FULL_AND_PIECEWISE",
        "cudagraph_capture_sizes": [1, 2, 8],
        "resolution": "pre_resolution",
    }
    assert engine["resolved"] is None
    assert engine["resolution"] == "pending_worker_probe"
    assert set(engine["versions"]) == {
        "vllm",
        "vllm_build_commit",
        "dynamo",
        "python",
    }
    assert isinstance(engine["versions"]["python"], str)
    json.dumps(engine)


@pytest.mark.parametrize("size", [None, 1, 2])
def test_bench_capture_engine_preserves_observed_decode_context_parallel_size(size):
    vllm_config, kv_cache_config = _provenance_vllm_config()
    if size is None:
        del vllm_config.parallel_config.decode_context_parallel_size
    else:
        vllm_config.parallel_config.decode_context_parallel_size = size
    engine = instrumented_scheduler_module._bench_capture_engine(
        vllm_config,
        kv_cache_config,
        cudagraph_mode="FULL_AND_PIECEWISE",
        cudagraph_capture_sizes=[1, 2, 8],
        dp_rank=7,
    )
    assert engine["parallel"]["decode_context_parallel_size"] == size


def test_bench_capture_engine_omits_absent_optional_blocks():
    """An unresolved kv_cache_layout is omitted, and a model without a sparse
    indexer has no indexer topology."""
    vllm_config, kv_cache_config = _provenance_vllm_config(
        with_indexer=False, with_layout=False
    )

    engine = instrumented_scheduler_module._bench_capture_engine(
        vllm_config,
        kv_cache_config,
        cudagraph_mode="FULL_AND_PIECEWISE",
        cudagraph_capture_sizes=[1, 2, 8],
        dp_rank=7,
    )

    assert "kv_cache_layout" not in engine["kv_cache"]
    assert "indexer" not in engine["attention"]
    assert engine["attention"]["indexer_kv_dtype"] is None


def test_bench_capture_engine_fans_out_uniform_type_kv_cache_specs_wrapper():
    """A group whose spec is vLLM's UniformTypeKVCacheSpecs wrapper has no
    dtype/head_size/num_kv_heads of its own; fan out the wrapped specs into
    a ``specs`` list instead of just recording nulls (M5)."""
    vllm_config, kv_cache_config = _provenance_vllm_config()
    wrapped_a = MLAAttentionSpec(
        dtype=_ProvenanceDtype(),
        head_size=576,
        num_kv_heads=1,
        block_size=64,
        kv_quant_mode=_ProvenanceQuantMode.FP8_PER_TENSOR,
    )
    wrapped_b = MLAAttentionSpec(
        dtype=_ProvenanceDtype(),
        head_size=512,
        num_kv_heads=2,
        block_size=64,
    )
    wrapper = UniformTypeKVCacheSpecs(
        block_size=64,
        kv_cache_specs={"layer.0": wrapped_a, "layer.1": wrapped_b},
    )
    kv_cache_config.kv_cache_groups = [SimpleNamespace(kv_cache_spec=wrapper)]

    engine = instrumented_scheduler_module._bench_capture_engine(
        vllm_config,
        kv_cache_config,
        cudagraph_mode="FULL_AND_PIECEWISE",
        cudagraph_capture_sizes=[1, 2, 8],
        dp_rank=7,
    )

    assert engine["kv_cache"]["groups"] == [
        {
            "type": "UniformTypeKVCacheSpecs",
            "dtype": None,
            "head_size": None,
            "num_kv_heads": None,
            "block_size": 64,
            "specs": [
                {
                    "type": "MLAAttentionSpec",
                    "dtype": "bfloat16",
                    "head_size": 576,
                    "num_kv_heads": 1,
                    "block_size": 64,
                    "kv_quant_mode": "FP8_PER_TENSOR",
                },
                {
                    "type": "MLAAttentionSpec",
                    "dtype": "bfloat16",
                    "head_size": 512,
                    "num_kv_heads": 2,
                    "block_size": 64,
                },
            ],
        }
    ]
    json.dumps(engine)


@pytest.mark.parametrize(
    "window,chunk,non_causal",
    [(None, None, False), (512, None, False), (None, 128, False), (None, None, True)],
)
def test_bench_capture_engine_records_full_attention_retention(
    window, chunk, non_causal
):
    vllm_config, kv_cache_config = _provenance_vllm_config()
    if _HAS_KV_CACHE_GROUPS:
        spec = type("FullAttentionSpec", (SimpleNamespace,), {})(
            block_size=16,
            num_kv_heads=2,
            head_size=32,
            dtype=torch.bfloat16,
            sliding_window=window,
            attention_chunk_size=chunk,
            non_causal=non_causal,
        )
    else:
        spec = FullAttentionSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=32,
            dtype=torch.bfloat16,
            sliding_window=window,
            attention_chunk_size=chunk,
            non_causal=non_causal,
        )
    kv_cache_config.kv_cache_groups = [SimpleNamespace(kv_cache_spec=spec)]
    engine = instrumented_scheduler_module._bench_capture_engine(
        vllm_config,
        kv_cache_config,
        cudagraph_mode="NONE",
        cudagraph_capture_sizes=[],
        dp_rank=0,
    )
    observed = engine["kv_cache"]["groups"][0]
    assert "capture_error" not in engine
    assert observed["type"] == "FullAttentionSpec"
    assert observed["sliding_window"] == window
    assert observed["attention_chunk_size"] == chunk
    assert observed["non_causal"] is non_causal
    json.dumps(engine)


def test_bench_capture_engine_preserves_absent_and_wrapped_retention():
    vllm_config, kv_cache_config = _provenance_vllm_config()
    if _HAS_KV_CACHE_GROUPS:
        full = type("FullAttentionSpec", (SimpleNamespace,), {})(
            block_size=16,
            num_kv_heads=2,
            head_size=32,
            dtype=torch.bfloat16,
            sliding_window=None,
            attention_chunk_size=None,
            non_causal=False,
        )
    else:
        full = FullAttentionSpec(
            block_size=16, num_kv_heads=2, head_size=32, dtype=torch.bfloat16
        )
    older = SimpleNamespace(block_size=16)
    wrapper = UniformTypeKVCacheSpecs(
        block_size=16, kv_cache_specs={"full": full, "older": older}
    )
    kv_cache_config.kv_cache_groups = [SimpleNamespace(kv_cache_spec=wrapper)]
    engine = instrumented_scheduler_module._bench_capture_engine(
        vllm_config,
        kv_cache_config,
        cudagraph_mode="NONE",
        cudagraph_capture_sizes=[],
        dp_rank=0,
    )
    observed = engine["kv_cache"]["groups"][0]
    assert "capture_error" not in engine
    assert observed["specs"][0]["sliding_window"] is None
    assert observed["specs"][0]["attention_chunk_size"] is None
    assert observed["specs"][0]["non_causal"] is False
    for key in ("sliding_window", "attention_chunk_size", "non_causal"):
        assert key not in observed
        assert key not in observed["specs"][1]
    json.dumps(engine)


def test_bench_capture_engine_reports_failed_retention_observation():
    class UnreadableSpec:
        @property
        def sliding_window(self):
            raise RuntimeError("retention unavailable")

    vllm_config, kv_cache_config = _provenance_vllm_config()
    kv_cache_config.kv_cache_groups = [SimpleNamespace(kv_cache_spec=UnreadableSpec())]
    engine = instrumented_scheduler_module._bench_capture_engine(
        vllm_config,
        kv_cache_config,
        cudagraph_mode="NONE",
        cudagraph_capture_sizes=[],
        dp_rank=0,
    )
    assert engine["capture_error"] == "retention unavailable"
    json.dumps(engine)


def test_bench_capture_engine_records_capture_error_instead_of_raising():
    engine = instrumented_scheduler_module._bench_capture_engine(
        _ExplodingConfig(),
        None,
        cudagraph_mode="NONE",
        cudagraph_capture_sizes=[],
        dp_rank=None,
    )

    assert engine == {"capture_error": "boom"}


def test_benchmark_output_includes_engine_and_observed_warmup(tmp_path):
    output_path = tmp_path / "benchmark.json"
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_vocab_size = 0
    stub._bench_config = BenchmarkConfig(output_path=str(output_path))
    stub._bench_expected_points = 0
    stub._bench_results = []
    stub._bench_skipped_points = []
    stub._bench_missing_phases = []
    stub.max_num_scheduled_tokens = 40
    stub.max_num_running_reqs = 8
    stub.max_model_len = 128
    stub.block_size = 8
    stub.cache_config = SimpleNamespace(num_gpu_blocks=64)
    stub._bench_engine = {"versions": {"vllm": "0.28.0"}, "resolved": None}
    stub._bench_begin_warmup("global", {"prompt_lengths": [256], "max_tokens": 5})
    stub._bench_observe_warmup(
        instrumented_scheduler_module.ScheduledRequestMetrics(
            num_prefill_requests=1, sum_prefill_tokens=256
        )
    )
    stub._bench_forward_index += 1
    stub._bench_finish_warmup()

    InstrumentedScheduler._bench_write_results(stub)

    output = json.loads(output_path.read_text())
    assert output["schema_version"] == 2
    assert output["engine"] == {"versions": {"vllm": "0.28.0"}, "resolved": None}
    warmup = output["warmup_evidence"]
    assert warmup["status"] == "recorded"
    assert len(warmup["records"]) == 1
    record = warmup["records"][0]
    assert record["observed_forward_count"] == 1
    assert record["first_scheduled_requests"]["sum_prefill_tokens"] == 256
    assert record["last_scheduled_requests"]["num_decode_requests"] == 0
    assert record["forward_index_start"] == 0
    assert record["forward_index_end"] == 1
    assert record["validation"]["status"] == "not_performed"


def test_benchmark_output_omits_engine_block_when_not_captured(tmp_path):
    output_path = tmp_path / "benchmark.json"
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_vocab_size = 0
    stub._bench_config = BenchmarkConfig(output_path=str(output_path))
    stub._bench_expected_points = 0
    stub._bench_results = []
    stub._bench_skipped_points = []
    stub._bench_missing_phases = []
    stub.max_num_scheduled_tokens = 40
    stub.max_num_running_reqs = 8
    stub.max_model_len = 128
    stub.block_size = 8
    stub.cache_config = SimpleNamespace(num_gpu_blocks=64)

    InstrumentedScheduler._bench_write_results(stub)

    assert "engine" not in json.loads(output_path.read_text())


def test_bench_init_wires_engine_capture_into_written_results(tmp_path, monkeypatch):
    """Drives the real ``_bench_init`` (not ``_bench_capture_engine`` called
    directly) end to end into a real ``_bench_write_results``. The other
    engine-provenance tests all call ``_bench_capture_engine`` directly or
    hand-set ``stub._bench_engine``, so none of them would notice if the
    ``_bench_init`` call site were ever deleted; this one would."""
    monkeypatch.setenv("DYN_BENCH_CONTENT_SEED", "accepted-campaign-seed")
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._fpm_dp_rank = 7
    stub.max_num_running_reqs = 8
    stub._bench_hash_block_size = 16
    stub.cache_config = SimpleNamespace(enable_prefix_caching=False, num_gpu_blocks=64)
    stub.kv_cache_config = SimpleNamespace(kv_cache_groups=[])
    output_path = tmp_path / "out.json"
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            data_parallel_master_ip="127.0.0.1",
        ),
        additional_config={
            "benchmark": {"mode": "agg", "output_path": str(output_path)}
        },
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.NONE,
            cudagraph_capture_sizes=[],
            max_cudagraph_capture_size=0,
        ),
        speculative_config=None,
    )

    InstrumentedScheduler._bench_init(stub, vllm_config)

    assert isinstance(stub._bench_engine, dict)
    assert stub._bench_engine["graph"] == {
        "cudagraph_mode": "NONE",
        "cudagraph_capture_sizes": [],
        "resolution": "pre_resolution",
    }
    # The I2 regression this test exists for: the rank in the capture must
    # equal the same self._fpm_dp_rank the rest of the artifact uses, not a
    # field vLLM may have zeroed on parallel_config.
    assert stub._bench_engine["parallel"]["data_parallel_rank"] == 7
    assert set(stub._bench_engine["versions"]) == {
        "vllm",
        "vllm_build_commit",
        "dynamo",
        "python",
    }

    stub.max_num_scheduled_tokens = 40
    stub.max_model_len = 128
    stub.block_size = 8

    InstrumentedScheduler._bench_write_results(stub)

    # _bench_init suffixes output_path with "_dp<rank>" for dp_rank > 0, so
    # the actual artifact is not at the original tmp_path / "out.json".
    with open(stub._bench_config.output_path) as f:
        output = json.load(f)
    assert output["engine"]["parallel"]["data_parallel_rank"] == 7
    assert output["engine"]["parallel"]["data_parallel_rank"] == output["dp"]["rank"]
    assert output["measurement_protocol"]["content_seed"] == "accepted-campaign-seed"
    monkeypatch.setenv("DYN_BENCH_CONTENT_SEED", "changed-after-startup")
    assert (
        stub._bench_measurement_protocol()["content_seed"] == "accepted-campaign-seed"
    )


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
    """At dp_size <= 1 no _BenchmarkSynchronizer is ever constructed (see
    _bench_init's ``if self._bench_dp_size > 1:`` gate), so the checked
    block at dp_size=1 is just the lone publisher port [base_port,
    base_port] -- not [base_port, base_port + 1]. A base_port one below the
    ephemeral range's start must not warn at dp_size=1 (an off-by-one here
    would warn at exactly this boundary), but the same base_port does warn
    once dp_size is large enough for the real synchronizer port to reach
    the range."""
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
    assert "32767-32783" in message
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
# Benchmark measurement protocol and reproducible subset content
# ---------------------------------------------------------------------------


def _measurement_injection_stub(seq: int, dp_rank: int = 0):
    stub = _vocab_stub(4096, dp_rank=dp_rank)
    stub._bench_seq = seq
    stub._bench_grid_digest = f"grid-{seq}"
    stub._bench_block_hasher = None
    stub._bench_active_req_ids = set()
    stub._bench_config = BenchmarkConfig()
    stub.requests = {}
    stub.running = []
    stub.finished_req_ids = set()
    stub.connector = None
    stub.ec_connector = None
    stub.add_request = MagicMock()
    stub.kv_cache_manager = MagicMock()
    stub.kv_cache_manager.num_kv_cache_groups = 1
    stub.kv_cache_manager.use_eagle = False
    stub.kv_cache_manager.take_new_block_ids.return_value = None
    stub.kv_cache_manager.allocate_slots.return_value.get_block_ids.return_value = (
        [0, 1],
    )
    return stub


def _inject_measurement_prompts(stub, phase):
    if phase == "prefill":
        stub._bench_inject_prefill(prompt_lens=[32, 31], max_tokens=1)
        return [
            args.args[0].prompt_token_ids for args in stub.add_request.call_args_list
        ]
    output = stub._bench_inject_fake_decode(context_lengths=[16, 17])
    return [request.prompt_token_ids for request in output.scheduled_new_reqs]


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_measured_prompt_content_is_independent_of_grid_and_request_history(phase):
    full_grid = _measurement_injection_stub(seq=500)
    subset = _measurement_injection_stub(seq=1)
    full_grid._bench_current_point = BenchmarkPoint(phase, benchmark_id=100)
    subset._bench_current_point = BenchmarkPoint(phase, benchmark_id=1)

    actual_full = _inject_measurement_prompts(full_grid, phase)
    actual_subset = _inject_measurement_prompts(subset, phase)

    # This checks real Request/NewRequestData content, not a proposed seed.
    assert actual_full == actual_subset
    assert full_grid._bench_prompt_evidence == subset._bench_prompt_evidence
    assert actual_full[0] != actual_full[1]


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_measured_prompt_content_changes_with_rank_or_explicit_seed(phase):
    original = _measurement_injection_stub(seq=0)
    other_rank = _measurement_injection_stub(seq=0, dp_rank=1)
    other_seed = _measurement_injection_stub(seq=0)
    other_seed._bench_content_seed = "campaign-second-draw"

    actual = _inject_measurement_prompts(original, phase)
    assert actual != _inject_measurement_prompts(other_rank, phase)
    assert actual != _inject_measurement_prompts(other_seed, phase)


def test_real_kv_chain_content_does_not_depend_on_grid_selection():
    full_grid = _kvwarm_text_stub()
    subset = _kvwarm_text_stub()
    full_grid._bench_grid_digest = "full-grid"
    subset._bench_grid_digest = "subset"

    assert full_grid._kvwarm_chain_token_ids(1, 20) == subset._kvwarm_chain_token_ids(
        1, 20
    )
    prefix = subset._kvwarm_chain_token_ids(1, 7)
    assert prefix == full_grid._kvwarm_chain_token_ids(1, 20)[:7]
    subset._fpm_dp_rank = 1
    subset._kvwarm_token_cache = None
    assert full_grid._kvwarm_chain_token_ids(1, 20) != subset._kvwarm_chain_token_ids(
        1, 20
    )


def test_real_seed_measured_tail_is_independent_of_request_history(monkeypatch):
    point = BenchmarkPoint(
        "prefill", total_prefill_tokens=25, total_kv_read_tokens=40, batch_size=3
    )
    measured = []
    for seq in (0, 500):
        stub, calls = _realseed_prefill_stub(point, monkeypatch, seq=seq)
        del stub._bench_synthetic_token_ids
        stub._bench_vocab_size = 4096
        stub._fpm_dp_rank = 0
        stub._bench_step_prefill()  # stage
        stub._bench_step_prefill()  # same-shape warmup
        stub._bench_step_prefill()  # measurement
        measured.append(calls[-1]["prompt_token_ids_list"])
    assert measured[0] == measured[1]


@pytest.fixture
def realseed_prefix_cache(monkeypatch):
    """Real vLLM request hashes/cache metadata; no model or KV tensors."""
    # Not a module-level import: tests/report_pytest_markers.py collects this file
    # with vLLM stubbed, and a stub for this module would satisfy the vLLM probe
    # in test_vllm_dcp_kv_events.py.
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", sha256("test-root"), raising=False)

    def build(point, *, drop=0, seq=0, block_size=32, hash_lookahead=0):
        if (
            hash_lookahead
            and "num_hash_lookahead_tokens"
            not in inspect.signature(kv_cache_utils.get_request_block_hasher).parameters
        ):
            pytest.skip("lookahead block hashing requires vLLM 0.33+")
        hash_kwargs = (
            {"num_hash_lookahead_tokens": hash_lookahead} if hash_lookahead else {}
        )
        stub, _ = _realseed_prefill_stub(point, monkeypatch, seq=seq, drop=drop)
        del stub._bench_inject_prefill
        del stub._bench_synthetic_token_ids
        stub.block_size = block_size
        stub._bench_hash_block_size = block_size
        stub._bench_vocab_size = 4096
        stub._bench_content_seed = "0"
        stub._fpm_dp_rank = 0
        stub.num_hash_lookahead_tokens = hash_lookahead
        stub._bench_block_hasher = kv_cache_utils.get_request_block_hasher(
            block_size, sha256, **hash_kwargs
        )
        kv_mgr_kwargs = dict(hash_kwargs)
        # vLLM 0.33 (enterprise) and 0.34 (CPU/XPU) accept use_eagle; vLLM 0.35
        # removed EAGLE block dropping (vllm-project/vllm#66234).
        if "use_eagle" in inspect.signature(KVCacheManager.__init__).parameters:
            kv_mgr_kwargs["use_eagle"] = bool(drop)
        elif drop:
            pytest.skip("EAGLE block dropping removed in vLLM 0.35+")
        stub.kv_cache_manager = KVCacheManager(
            KVCacheConfig(
                num_blocks=2048,
                kv_cache_tensors=[],
                kv_cache_groups=[
                    _make_full_attention_group(
                        ["layer"],
                        block_size=block_size,
                        num_kv_heads=1,
                        head_size=1,
                        dtype=torch.bfloat16,
                    )
                ],
            ),
            max_model_len=4096,
            scheduler_block_size=block_size,
            hash_block_size=block_size,
            enable_caching=True,
            **kv_mgr_kwargs,
        )
        stub.add_request = lambda req: stub.requests.__setitem__(req.request_id, req)
        stub._bench_results = []
        stub._bench_iteration_groups = []
        stub._bench_grid_digest = "test-grid"
        stub._bench_synchronizer = None
        stub._bench_dp_size = 1
        stub._bench_soft_timeout_elapsed = lambda: False
        return stub

    return build


def _complete_realseed_cache_shot(stub):
    """Complete only CPU cache bookkeeping and save a synthetic FPM shape."""
    manager = stub.kv_cache_manager
    requests = list(stub.requests.values())
    hits = []
    for req in requests:
        blocks, num_cached, _ = manager.get_computed_blocks(req)
        hits.append(num_cached)
        assert (
            manager.allocate_slots(
                req,
                req.num_tokens - num_cached,
                num_new_computed_tokens=num_cached,
                new_computed_blocks=blocks,
            )
            is not None
        )
    for req in requests:
        manager.free(req)
    manager.new_step_starts()
    stub.requests.clear()
    stub._bench_active_req_ids.clear()
    point = stub._bench_current_point
    if point is not None:
        stub._bench_current_fpms = [
            {
                "counter_id": point.benchmark_id,
                "dp_rank": 0,
                "wall_time": 0.01,
                "scheduled_requests": {
                    "num_prefill_requests": len(requests),
                    "sum_prefill_tokens": sum(req.num_tokens for req in requests)
                    - sum(hits),
                    "sum_prefill_kv_tokens": sum(hits),
                },
            }
        ]
        stub._bench_save_current_point()
    return requests, hits


@pytest.mark.parametrize("num_spec_tokens", [0, 1, 3])
@pytest.mark.parametrize(
    "rows",
    [
        [[1, 16]],
        [[1, 16], [2, 0]],
        [[1, 0]],
        [[2, 16]],
    ],
)
def test_prefill_grid_excludes_cached_single_token_speculative_admissions(
    num_spec_tokens, rows
):
    grid = _prefill_grid_stub(block_size=16, num_gpu_blocks=2048)
    grid.num_spec_tokens = num_spec_tokens
    grid.num_hash_lookahead_tokens = 0
    grid.kv_cache_manager.use_eagle = False
    padded = num_spec_tokens > 0 and any(new == 1 and kv > 0 for new, kv in rows)

    assert grid._bench_prefill_point_feasible(
        sum(new for new, _ in rows),
        len(rows),
        sum(kv for _, kv in rows),
        rows=rows,
    ) == (not padded)
    assert grid._bench_seed_prompt_len(16) == 16
    assert grid._bench_seed_prompt_len(0) == 0


@pytest.mark.parametrize(
    ("drop", "hash_lookahead", "new_tokens", "kv_read_tokens"),
    [(16, 0, 1, 16), (16, 0, 16, 64), (0, 1, 1, 16), (0, 3, 3, 64)],
)
def test_prefill_grid_rejects_eagle_points_without_a_measurable_tail(
    drop, hash_lookahead, new_tokens, kv_read_tokens
):
    grid = _prefill_grid_stub(block_size=16, num_gpu_blocks=2048)
    grid.max_model_len = 4096
    grid.kv_cache_manager.use_eagle = bool(drop)
    grid.num_hash_lookahead_tokens = hash_lookahead
    _install_test_capacity_preflight(grid, _benchmark_capacity(max_model_len=4096))
    assert not grid._bench_prefill_point_feasible(new_tokens, 1, kv_read_tokens)


@pytest.mark.parametrize(
    ("drop", "hash_lookahead", "new_tokens", "kv_read_tokens"),
    [
        (0, 0, 1, 16),
        (0, 0, 16, 64),
        (16, 0, 17, 16),
        (16, 0, 32, 1024),
        (0, 1, 2, 16),
        (0, 1, 16, 64),
        (0, 3, 4, 64),
        (0, 3, 32, 1024),
    ],
)
def test_prefill_seed_preserves_exact_kv_reads_at_eagle_block_boundary(
    realseed_prefix_cache, kv_read_tokens, drop, hash_lookahead, new_tokens
):
    grid = _prefill_grid_stub(block_size=16, num_gpu_blocks=2048)
    grid.max_model_len = 4096
    grid.kv_cache_manager.use_eagle = bool(drop)
    grid.num_hash_lookahead_tokens = hash_lookahead
    _install_test_capacity_preflight(grid, _benchmark_capacity(max_model_len=4096))
    assert grid._bench_prefill_point_feasible(new_tokens, 1, kv_read_tokens)

    point = BenchmarkPoint(
        "prefill",
        total_prefill_tokens=new_tokens,
        total_kv_read_tokens=kv_read_tokens,
        batch_size=1,
    )
    scheduler = realseed_prefix_cache(
        point, drop=drop, block_size=16, hash_lookahead=hash_lookahead
    )
    del scheduler._bench_eagle_cache_drop_tokens
    scheduler._bench_realseed_stage_point(point, [kv_read_tokens], [new_tokens])
    seeded, _ = _complete_realseed_cache_shot(scheduler)
    seed_len = kv_read_tokens + drop + hash_lookahead
    assert [request.num_tokens for request in seeded] == [seed_len]

    shots = []
    for _ in ("warm", "measure"):
        assert scheduler._bench_realseed_pending_step()
        requests, hits = _complete_realseed_cache_shot(scheduler)
        assert hits == [kv_read_tokens]
        assert requests[0].num_tokens - hits[0] == new_tokens
        assert requests[0].prompt_token_ids[:seed_len] == seeded[0].prompt_token_ids
        shots.append(requests[0].prompt_token_ids)

    if hash_lookahead:
        assert shots[0][seed_len:] != shots[1][seed_len:]

    assert scheduler._bench_skipped_points == []
    assert len(scheduler._bench_results) == 1


@pytest.mark.parametrize("hash_lookahead", [0, 1, 3])
def test_fake_prefix_lookahead_preserves_mixed_zero_and_cached_rows(
    monkeypatch, realseed_prefix_cache, hash_lookahead
):
    point = BenchmarkPoint(
        "prefill",
        batch_size=2,
        total_prefill_tokens=48,
        total_kv_read_tokens=32,
        rows=[[16, 0], [32, 32]],
    )
    scheduler = realseed_prefix_cache(
        point, block_size=16, hash_lookahead=hash_lookahead
    )
    del scheduler._bench_cache_fake_prefixes
    monkeypatch.setenv("DYN_BENCH_PREFILL_REAL_SEED", "off")
    scheduler._bench_step_prefill()
    requests, hits = _complete_realseed_cache_shot(scheduler)
    assert hits == [0, 32]
    assert [request.num_tokens - hit for request, hit in zip(requests, hits)] == [
        16,
        32,
    ]
    assert scheduler._bench_skipped_points == []
    assert len(scheduler._bench_results) == 1


@pytest.mark.parametrize("content", ["random", "zeros", "sharegpt"])
@pytest.mark.parametrize("drop", [0, 32])
def test_real_seed_aligned_zero_kv_repeats_keep_content_and_miss_cache(
    monkeypatch, realseed_prefix_cache, content, drop
):
    """Block alignment can collapse several native points to the same KV=0 row."""
    monkeypatch.setenv("DYN_BENCH_PREFILL_CONTENT", content)
    point = BenchmarkPoint(
        "prefill", total_prefill_tokens=8192, total_kv_read_tokens=0, batch_size=4
    )
    stub = realseed_prefix_cache(point, drop=drop)
    if content == "zeros":
        stub._bench_vocab_size = 1
    elif content == "sharegpt":
        stub._bench_prefill_pool = [7] * 4096
    measured = []
    evidence = []
    salts = []
    for benchmark_id in (11, 12, 13):
        stub._bench_realseed_stage_point(
            replace(point, benchmark_id=benchmark_id), [0] * 4, [2048] * 4
        )
        assert stub._bench_realseed_staged is False
        assert stub._bench_realseed_pending_step()  # untimed shape warmup
        warm, warm_hits = _complete_realseed_cache_shot(stub)
        assert warm_hits == [0] * 4
        assert stub._bench_realseed_pending_step()  # measured injection
        assert stub._bench_realseed_ready is None
        assert stub._bench_current_point is not None
        evidence.append(stub._bench_prompt_evidence)
        requests, hits = _complete_realseed_cache_shot(stub)
        assert hits == [0] * 4
        measured.append([req.prompt_token_ids for req in requests])
        salts.extend(req.cache_salt for req in warm + requests)
    assert stub._bench_skipped_points == []
    assert [result.point.benchmark_id for result in stub._bench_results] == [11, 12, 13]
    assert measured[0] == measured[1] == measured[2]
    if content != "random":
        expected = 0 if content == "zeros" else 7
        assert all(set(prompt) == {expected} for prompt in measured[0])
    assert evidence[0] == evidence[1] == evidence[2]
    assert len(set(salts)) == 24  # warm and measured requests are all isolated


@pytest.mark.parametrize("content", ["random", "zeros", "sharegpt"])
@pytest.mark.parametrize(("drop", "hash_lookahead"), [(0, 0), (32, 0), (0, 1), (0, 3)])
def test_real_seed_mixed_slots_isolate_zero_kv_and_reuse_seeded_prefix(
    monkeypatch, realseed_prefix_cache, content, drop, hash_lookahead
):
    monkeypatch.setenv("DYN_BENCH_PREFILL_CONTENT", content)
    new_tokens = [128, 32 + drop]
    point = BenchmarkPoint(
        "prefill",
        total_prefill_tokens=sum(new_tokens),
        total_kv_read_tokens=64,
        batch_size=2,
        rows=[[new_tokens[0], 0], [new_tokens[1], 64]],
    )
    stub = realseed_prefix_cache(point, drop=drop, hash_lookahead=hash_lookahead)
    if content == "zeros":
        stub._bench_vocab_size = 1
    elif content == "sharegpt":
        stub._bench_prefill_pool = [7] * 4096
    prompts = []
    zero_salts = []
    for benchmark_id in (1, 2, 3):
        stub._bench_realseed_stage_point(
            replace(point, benchmark_id=benchmark_id), [0, 64], new_tokens
        )
        if benchmark_id == 1:
            seeded, _ = _complete_realseed_cache_shot(stub)
            assert len(seeded) == 1  # zero-KV slot never seeds an empty prompt
        else:
            assert not stub.requests  # reuse the existing real prefix
        chain = stub._bench_rsc[2]
        for stage in ("warm", "measure"):
            assert stub._bench_realseed_pending_step()
            requests, hits = _complete_realseed_cache_shot(stub)
            assert hits == [0, 64]
            assert requests[1].cache_salt == chain["salts"][1]
            assert requests[0].cache_salt != chain["salts"][0]
            zero_salts.append(requests[0].cache_salt)
            if stage == "measure":
                prompts.append([req.prompt_token_ids for req in requests])
    assert stub._bench_skipped_points == []
    assert [result.point.benchmark_id for result in stub._bench_results] == [1, 2, 3]
    assert prompts[0] == prompts[1] == prompts[2]
    if content != "random":
        expected = 0 if content == "zeros" else 7
        assert all(set(prompt) == {expected} for prompt in prompts[0])
    assert len(set(zero_salts)) == 6


def test_real_seed_mixed_slots_restage_evicted_positive_prefix(realseed_prefix_cache):
    point = BenchmarkPoint(
        "prefill",
        benchmark_id=1,
        total_prefill_tokens=160,
        total_kv_read_tokens=64,
        batch_size=2,
        rows=[[128, 0], [32, 64]],
    )
    stub = realseed_prefix_cache(point)
    stub._bench_realseed_stage_point(point, [0, 64], [128, 32])
    _complete_realseed_cache_shot(stub)  # seed the positive-KV slot
    assert stub._bench_realseed_pending_step()
    warm, _ = _complete_realseed_cache_shot(stub)
    assert stub.kv_cache_manager.reset_prefix_cache()

    assert stub._bench_realseed_pending_step()  # miss: re-stage once
    assert stub._bench_realseed_retried is True
    assert stub._bench_results == []
    assert stub._bench_skipped_points == []
    seeded, _ = _complete_realseed_cache_shot(stub)
    assert len(seeded) == 1
    assert stub._bench_realseed_pending_step()
    retried_warm, warm_hits = _complete_realseed_cache_shot(stub)
    assert warm_hits == [0, 64]
    assert [req.prompt_token_ids for req in warm] == [
        req.prompt_token_ids for req in retried_warm
    ]
    assert warm[0].cache_salt != retried_warm[0].cache_salt
    assert stub._bench_realseed_pending_step()
    _, hits = _complete_realseed_cache_shot(stub)
    assert hits == [0, 64]
    assert stub._bench_realseed_retried is False
    assert stub._bench_skipped_points == []
    assert [result.point.benchmark_id for result in stub._bench_results] == [1]


def test_benchmark_engine_versions_preserves_unavailable_metadata(monkeypatch):
    class UnavailableMetadata:
        def __getattr__(self, name):
            raise RuntimeError("metadata unavailable")

    def missing_package(name):
        raise RuntimeError("package metadata unavailable")

    monkeypatch.setattr(instrumented_scheduler_module, "vllm", UnavailableMetadata())
    monkeypatch.setattr(
        instrumented_scheduler_module, "vllm_envs", UnavailableMetadata()
    )
    monkeypatch.setattr(
        instrumented_scheduler_module, "_package_version", missing_package
    )
    actual = instrumented_scheduler_module._bench_engine_versions()
    assert actual["vllm"] is None
    assert actual["vllm_build_commit"] is None
    assert actual["dynamo"] is None
    assert isinstance(actual["python"], str)


def test_real_seed_eager_warmup_does_not_reuse_measured_tail(monkeypatch):
    point = BenchmarkPoint(
        "prefill", total_prefill_tokens=25, total_kv_read_tokens=40, batch_size=3
    )
    measured = []
    for reasons in ([], [EAGER_WARMUP_REASON]):
        stub, calls = _realseed_prefill_stub(
            replace(point, sample_reasons=reasons), monkeypatch
        )
        del stub._bench_synthetic_token_ids
        stub._bench_vocab_size = 4096
        stub._fpm_dp_rank = 0
        stub._bench_step_prefill()
        stub._bench_step_prefill()
        stub._bench_step_prefill()
        measured.append(calls[-1]["prompt_token_ids_list"])
    for normal, warmup, kv in zip(*measured, [16, 16, 8], strict=True):
        assert normal[:kv] == warmup[:kv]
        assert normal[kv:] != warmup[kv:]


@pytest.mark.parametrize(
    "walls,expected,method,indices",
    [
        ([0.01], 1, "single_step", [0]),
        ([0.1, 0.03], 2, "last_step", [1]),
        ([0.1, 0.03, 0.5, 0.02], 4, "adjacent_upper_median", [1, 2, 3]),
    ],
)
def test_measurement_evidence_preserves_raw_steps_and_stalls(
    walls, expected, method, indices
):
    point = BenchmarkPoint(
        "decode", benchmark_id=7, total_kv_read_tokens=48, batch_size=3
    )
    fpms = [
        {
            "wall_time": wall,
            "benchmark_sample": {
                "sample_index": index,
                "forward_index": 10 + index,
                "timing": {
                    "basis": "inter_output" if index else "schedule_to_output",
                    "start_monotonic": 100.0 + index,
                    "end_monotonic": 100.0 + index + wall,
                },
                "cudagraph": {
                    "status": "observed",
                    "runtime_mode": f"mode-{index}",
                    "num_unpadded_tokens": 3,
                    "num_padded_tokens": 4,
                    "num_paddings": 1,
                },
            },
            "scheduled_requests": {
                "num_decode_requests": 3,
                "sum_decode_kv_tokens": 48,
            },
        }
        for index, wall in enumerate(walls)
    ]
    stub = _benchmark_save_stub(point, fpms)
    stub._bench_grid_digest = "captured-grid"
    stub._bench_expected_fpms = expected
    stub._bench_record_prompt_evidence([[3, 4], [5, 6], [7, 8]])
    stub._bench_save_current_point()

    retained = stub._bench_results[0].fpms[0]
    evidence = retained["benchmark_measurement"]
    assert [sample["wall_time"] for sample in evidence["raw_fpms"]] == walls
    assert evidence["estimate"] == {"method": method, "raw_sample_indices": indices}
    assert evidence["expected_internal_samples"] == expected
    assert evidence["preparation"]["grid_digest"] == "captured-grid"
    assert all("benchmark_measurement" not in sample for sample in evidence["raw_fpms"])
    assert "benchmark_sample" not in retained
    # The steady-step marker belongs to the retained estimate, not to raw samples.
    assert retained.get("kvwarm_steady_sample", False) is (method != "single_step")
    assert all("kvwarm_steady_sample" not in sample for sample in evidence["raw_fpms"])
    assert [
        sample["benchmark_sample"]["sample_index"] for sample in evidence["raw_fpms"]
    ] == list(range(len(walls)))
    assert [
        sample["benchmark_sample"]["cudagraph"]["runtime_mode"]
        for sample in evidence["raw_fpms"]
    ] == [f"mode-{index}" for index in range(len(walls))]
    # Serialization must not recurse when the estimate was a raw sample.
    assert json.loads(json.dumps(stub._bench_iteration_groups))[0]["complete"]
    if expected == 4:
        assert retained["wall_time"] == 0.03
        assert 0.5 in [sample["wall_time"] for sample in evidence["raw_fpms"]]
    # The raw snapshot must not alias later mutations of the retained sample.
    retained["scheduled_requests"]["sum_decode_kv_tokens"] = 999
    assert evidence["raw_fpms"][0]["scheduled_requests"]["sum_decode_kv_tokens"] == 48


def test_prompt_evidence_does_not_claim_observed_decode_continuations():
    stub = _measurement_injection_stub(seq=0)
    output = stub._bench_inject_fake_decode(context_lengths=[16, 17])
    # vLLM's async CPU placeholders are not actual consumed GPU token IDs.
    for request in stub.requests.values():
        request._all_token_ids.append(-1)
    protocol = stub._bench_measurement_protocol()
    assert protocol["input_evidence_scope"] == "injected_prompt_token_ids"
    assert "sampled_continuation_token_ids" in protocol["unobserved"]
    assert "kv_cache_tensors" in protocol["unobserved"]
    assert stub._bench_prompt_evidence["status"] == "recorded"
    assert [row["num_tokens"] for row in stub._bench_prompt_evidence["requests"]] == [
        17,
        18,
    ]
    assert [len(row.prompt_token_ids) for row in output.scheduled_new_reqs] == [17, 18]


@pytest.mark.parametrize("different", ["seed", "content", "pool_tag", "hash_lookahead"])
def test_grid_invariants_include_measurement_content_policy(different, monkeypatch):
    first = _digest_stub(max_num_running_reqs=8)
    first._bench_vocab_size = 4096
    original = first._bench_grid_invariants_digest()
    if different == "seed":
        first._bench_content_seed = "second-content-draw"
    elif different == "content":
        monkeypatch.setenv("DYN_BENCH_PREFILL_CONTENT", "sharegpt")
    elif different == "hash_lookahead":
        first.num_hash_lookahead_tokens = 3
    else:
        monkeypatch.setenv("DYN_BENCH_POOL_TAG", "different-pool")
    assert first._bench_grid_invariants_digest() != original


def test_benchmark_content_key_ignores_grid_annotations_but_keeps_shape():
    point = BenchmarkPoint(
        "prefill", benchmark_id=9, total_prefill_tokens=32, batch_size=2
    )
    subset = replace(point, benchmark_id=1, sample_reasons=["explicit"])
    key = instrumented_scheduler_module.benchmark_content_point_key
    assert key(dataclasses.asdict(point)) == key(dataclasses.asdict(subset))
    assert key(dataclasses.asdict(point)) != key(
        dataclasses.asdict(replace(point, batch_size=4))
    )
    assert key(dataclasses.asdict(point)) != key(
        dataclasses.asdict(replace(point, rows=[[1, 0], [31, 0]]))
    )


def test_fake_prefix_content_is_stable_and_matches_measured_request():
    point = BenchmarkPoint(
        "prefill", total_prefill_tokens=25, total_kv_read_tokens=40, batch_size=3
    )
    prompts = []
    cache_salts = []
    for seq in (0, 500):
        stub = _measurement_injection_stub(seq)
        stub._bench_grid = deque([point])
        stub._bench_drain_pending = False
        stub._bench_current_point = None
        stub._bench_current_fpms = []
        stub._bench_hash_block_size = 8
        stub._bench_skipped_points = []
        stub._schedule_times = deque()
        stub._bench_cached_kv_read_tokens = MagicMock(side_effect=[16, 16, 8])
        stub._bench_step_prefill()
        seeds = [
            args.args[0] for args in stub.kv_cache_manager.allocate_slots.call_args_list
        ]
        measured = [args.args[0] for args in stub.add_request.call_args_list]
        assert len(seeds) == len(measured) == 3
        for seed, request, kv in zip(seeds, measured, [16, 16, 8], strict=True):
            assert seed.prompt_token_ids == request.prompt_token_ids[:kv]
            assert seed.cache_salt == request.cache_salt
        prompts.append([request.prompt_token_ids for request in measured])
        cache_salts.append([request.cache_salt for request in measured])
    assert prompts[0] == prompts[1]
    assert cache_salts[0] != cache_salts[1], "allocation identities stay independent"


def _record_benchmark_content_salts(stub) -> list[str]:
    """Wrap the stub's real synthetic-prompt generator so every content salt
    it receives is recorded, in call order."""
    salts: list[str] = []
    generate = stub._bench_synthetic_token_ids

    def recording(salt, length):
        salts.append(salt)
        return generate(salt, length)

    stub._bench_synthetic_token_ids = recording
    return salts


def _inject_benchmark_batch(stub, phase, lengths) -> None:
    if phase == "prefill":
        stub._bench_inject_prefill(prompt_lens=lengths, max_tokens=1)
    else:
        stub._bench_inject_fake_decode(context_lengths=lengths)


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_benchmark_seed_digest_keeps_slot_salts_fixed_length(phase):
    """Each slot's content salt carries one fixed-length digest of the batch
    shape. Embedding the shape itself made every salt O(B) long, so seeding a
    batch of B requests did O(B^2) work."""
    salts_by_batch = {}
    for batch in (4, 512):
        lengths = [1] * batch
        stub = _measurement_injection_stub(seq=0)
        salts = _record_benchmark_content_salts(stub)

        _inject_benchmark_batch(stub, phase, lengths)

        shape = json.dumps(lengths, separators=(",", ":"))
        digest = hashlib.sha256(shape.encode()).hexdigest()
        assert salts == [f"{phase}:{digest}:slot{index}" for index in range(batch)]
        salts_by_batch[batch] = salts
    # The same slot in a batch 128 times larger has a salt of the same length.
    assert len(salts_by_batch[512][3]) == len(salts_by_batch[4][3])


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_benchmark_seed_digest_is_deterministic_per_shape_and_slot(phase):
    def salts_for(lengths, seq):
        stub = _measurement_injection_stub(seq=seq)
        salts = _record_benchmark_content_salts(stub)
        _inject_benchmark_batch(stub, phase, lengths)
        return salts

    first = salts_for([32, 31, 30], seq=0)

    # The same shape after an unrelated request history: identical salts.
    assert salts_for([32, 31, 30], seq=500) == first
    # Every slot of a batch has its own salt.
    assert len(set(first)) == 3
    # A different shape changes every slot's salt, even where a length matches.
    other = salts_for([30, 31, 32], seq=0)
    assert all(mine != theirs for mine, theirs in zip(first, other, strict=True))


def test_benchmark_seed_digest_leaves_explicit_prefill_salts_alone():
    """Only the fallback salt carries the digest: explicit content salts (the
    fake-prefix pairing) and cache salts reach the generator unchanged."""
    stub = _measurement_injection_stub(seq=0)
    salts = _record_benchmark_content_salts(stub)

    stub._bench_inject_prefill(
        prompt_lens=[8, 8],
        max_tokens=1,
        cache_salts=["cache-0", "cache-1"],
        content_salts=["content-0", "content-1"],
    )
    stub._bench_inject_prefill(
        prompt_lens=[8, 8], max_tokens=1, cache_salts=["cache-2", "cache-3"]
    )

    assert salts == ["content-0", "content-1", "cache-2", "cache-3"]


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_benchmark_seed_digest_hashes_the_shape_once_per_batch(phase, monkeypatch):
    """The batch shape is digested once per batch, not once per slot. The salts
    come out the same either way, so count the SHA-256 calls over the shape."""
    lengths = [1] * 64
    shape_bytes = json.dumps(lengths, separators=(",", ":")).encode()
    real_sha256 = hashlib.sha256
    shape_hashes = []

    def counting_sha256(data=b"", *args, **kwargs):
        if data == shape_bytes:
            shape_hashes.append(1)
        return real_sha256(data, *args, **kwargs)

    monkeypatch.setattr(hashlib, "sha256", counting_sha256)
    _inject_benchmark_batch(_measurement_injection_stub(seq=0), phase, lengths)

    assert len(shape_hashes) == 1, "the shape is digested once per batch"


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

    from dynamo.common.forward_pass_metrics import decode

    ctx = zmq.Context.instance()
    # Keep publishing paused until the subscriber connects and the worker ID is set.
    publisher = instrumented_scheduler_module._FpmPublisherThread(
        "tcp://127.0.0.1:*", worker_id="", dp_rank=0, start_paused=True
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
        publisher.resume()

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
        assert sub.poll(timeout=5000), "no idle heartbeat within 5s"
        heartbeat = decode(sub.recv_multipart()[2])
        assert heartbeat is not None
        assert heartbeat.worker_id == "8465209922961459"
    finally:
        publisher.shutdown()
        if sub is not None:
            sub.close(linger=0)


# ---------------------------------------------------------------------------
# Power window (--benchmark-power-window-s)
# ---------------------------------------------------------------------------

POWER_KEYS = {
    "status",
    "unavailable_reason",
    "gpu_energy",
    "window_s",
    "window_iterations",
    "kv_drift_tokens",
    "step_wall_times_s",
}


def _unavailable(reason):
    return {
        "status": "unavailable",
        "unavailable_reason": reason,
        "gpu_energy": [],
        "window_s": None,
        "window_iterations": None,
        "kv_drift_tokens": None,
        "step_wall_times_s": None,
    }


def test_power_block_measures_the_counter_delta_in_wms():
    block = instrumented_scheduler_module._bench_power_block(
        [("GPU-a", 1_000), ("GPU-b", 5_000)],
        [("GPU-a", 701_000), ("GPU-b", 655_000)],
        window_s=1.25,
        window_iterations=2,
        kv_drift_tokens=320,
        step_wall_times_s=[0.03, 0.031],
        min_window_s=1.0,
    )

    # NVML counts mJ, which is W*ms: 700 J over 1.25 s is 560 W on GPU-a.
    assert block == {
        "status": "measured",
        "unavailable_reason": None,
        "gpu_energy": [
            {"gpu_uuid": "GPU-a", "energy_wms": 700_000.0},
            {"gpu_uuid": "GPU-b", "energy_wms": 650_000.0},
        ],
        "window_s": 1.25,
        "window_iterations": 2,
        "kv_drift_tokens": 320,
        "step_wall_times_s": [0.03, 0.031],
    }


@pytest.mark.parametrize(
    ("start", "end", "window_s", "iterations", "reason"),
    [
        ([("GPU-a", 900)], [("GPU-a", 100)], 1.5, 3, "counter_wrap"),
        ([("GPU-a", 900)], [("GPU-a", 900)], 1.5, 3, "counter_not_advancing"),
        ([("GPU-a", 0)], [("GPU-a", 900)], 0.999, 3, "window_below_minimum"),
        ([("GPU-a", 0)], [("GPU-a", 900)], float("nan"), 3, "window_below_minimum"),
        ([("GPU-a", 0)], [("GPU-a", 900)], 1.5, 0, "window_below_minimum"),
    ],
)
def test_power_block_reports_unavailable_without_zero_fill(
    start, end, window_s, iterations, reason
):
    block = instrumented_scheduler_module._bench_power_block(
        start,
        end,
        window_s=window_s,
        window_iterations=iterations,
        kv_drift_tokens=0,
        step_wall_times_s=[0.03],
        min_window_s=1.0,
    )

    assert set(block) == POWER_KEYS
    assert block == _unavailable(reason)


def _power_round(synchronizer, seq, want, ok):
    """Run one blocking power round on a thread so both ranks can be driven."""
    result = {}

    def run():
        try:
            result["view"] = synchronizer.power_round(7, seq, want, ok)
        except Exception as error:  # noqa: BLE001
            result["error"] = error

    thread = threading.Thread(target=run)
    thread.start()
    return thread, result


def test_power_round_gives_every_rank_the_group_view():
    rank0, rank1 = _stage_pair()
    try:
        # One rank still below the minimum keeps every rank iterating.
        t0, r0 = _power_round(rank0, 0, False, True)
        t1, r1 = _power_round(rank1, 0, True, True)
        assert _join(t0, r0) == _join(t1, r1) == (True, True)
        # One rank that cannot run the next iteration stops the group.
        t0, r0 = _power_round(rank0, 1, True, False)
        t1, r1 = _power_round(rank1, 1, True, True)
        assert _join(t0, r0) == _join(t1, r1) == (True, False)
        # A rank at another round has left lockstep.
        t0, r0 = _power_round(rank0, 2, False, True)
        t1, r1 = _power_round(rank1, 3, False, True)
        with pytest.raises(RuntimeError, match="not in lockstep"):
            _join(t0, r0)
        with pytest.raises(RuntimeError, match="not in lockstep"):
            _join(t1, r1)
    finally:
        rank1.close()
        rank0.close()


class _PowerClock:
    def __init__(self):
        self.now = 100.0

    def monotonic(self):
        return self.now


def _power_window_stub(monkeypatch, point, *, energy=None):
    """Scheduler stub that has just recorded ``point``'s latency sample."""
    clock = _PowerClock()
    monkeypatch.setattr(instrumented_scheduler_module, "time", clock)
    readings = iter(energy or [[("GPU-a", 1_000)], [("GPU-a", 801_000)]])

    def read(gpus):
        reading = next(readings)
        if isinstance(reading, Exception):
            raise reading
        return reading

    monkeypatch.setattr(instrumented_scheduler_module, "_bench_read_gpu_energy", read)
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_config = BenchmarkConfig(power_window_s=1.0)
    stub._bench_current_point = point
    stub._bench_current_fpms = [{}]
    stub._bench_expected_fpms = 1
    stub._bench_synchronizer = None
    stub._bench_power_gpus = [("GPU-a", object())]
    stub._bench_power_gpu_reason = None
    stub._bench_point_result_timeout_seconds = 8.0
    stub._bench_last_output_arrival = 0.0
    stub._bench_active_req_ids = {"r0", "r1"}
    stub.requests = {
        "r0": SimpleNamespace(num_computed_tokens=64),
        "r1": SimpleNamespace(num_computed_tokens=64),
    }
    return stub, clock


def _run_power_window(stub, clock, *, iteration_s, max_passes=100):
    """Drive the window: an issued iteration completes ``iteration_s`` later."""
    outputs = []
    for _ in range(max_passes):
        if not stub._bench_power_window_pending():
            return outputs
        output = stub._bench_power_window_step()
        if output is not None:
            outputs.append(output)
            # Window iterations never become FPM samples.
            assert not stub._bench_should_record_scheduled(
                instrumented_scheduler_module.ScheduledRequestMetrics(
                    num_decode_requests=2
                )
            )
            # schedule() advances the issued requests (_update_after_schedule).
            for request in stub.requests.values():
                request.num_computed_tokens += 1
            clock.now += iteration_s
            stub._bench_power_step_completed(clock.now)
    raise AssertionError("power window did not finish")


def _decode_steps(stub, *, fail_after=None):
    """Decode repeats whose slot allocation is ``step<n>``; the step output is
    built only for allocations the group goes ahead with."""
    allocated = []
    built = []

    def allocate(point):
        if fail_after is not None and len(allocated) >= fail_after:
            return None, "kv_capacity_exhausted"
        allocated.append(f"step{len(allocated) + 1}")
        return (allocated[-1], {}), None

    def output(name, new_blocks):
        built.append(name)
        return name

    stub._bench_power_decode_step = allocate
    stub._bench_steady_step_output = output
    return allocated, built


def test_decode_power_window_repeats_until_the_minimum_and_records_drift(
    monkeypatch,
):
    point = BenchmarkPoint(
        point_type="decode", benchmark_id=5, total_kv_read_tokens=128, batch_size=2
    )
    stub, clock = _power_window_stub(monkeypatch, point)
    allocated, built = _decode_steps(stub)

    outputs = _run_power_window(stub, clock, iteration_s=0.3)

    # Decided at 0.0, 0.3, 0.6 and 0.9 s; the round at 1.2 s stops the window.
    assert outputs == ["step1", "step2", "step3", "step4"]
    # The allocation made for the stopping round is dropped without building
    # a step: no zeroing list, copy or connector metadata is consumed.
    assert allocated == [*outputs, "step5"]
    assert built == outputs
    assert stub._bench_power_window is None
    assert stub._bench_power_result == {
        "status": "measured",
        "unavailable_reason": None,
        "gpu_energy": [{"gpu_uuid": "GPU-a", "energy_wms": 800_000.0}],
        "window_s": pytest.approx(1.2),
        "window_iterations": 4,
        "kv_drift_tokens": 8,
        # One output-to-output interval per completed repeat, in order.
        "step_wall_times_s": pytest.approx([0.3, 0.3, 0.3, 0.3]),
    }


def test_power_window_first_interval_starts_at_the_latency_output(monkeypatch):
    """The first repeat's interval runs from the latency sample's last output,
    so it also covers the window's opening round and NVML start read."""
    point = BenchmarkPoint(
        point_type="decode", benchmark_id=6, total_kv_read_tokens=128, batch_size=2
    )
    stub, clock = _power_window_stub(monkeypatch, point)
    stub._bench_last_output_arrival = clock.now - 0.5
    _decode_steps(stub)

    _run_power_window(stub, clock, iteration_s=0.3)

    assert stub._bench_power_result["step_wall_times_s"] == pytest.approx(
        [0.8, 0.3, 0.3, 0.3]
    )


def test_power_window_iteration_cap_reports_window_below_minimum(monkeypatch):
    monkeypatch.setattr(
        instrumented_scheduler_module, "FPM_POWER_MAX_WINDOW_ITERATIONS", 3
    )
    point = BenchmarkPoint(point_type="decode", total_kv_read_tokens=128, batch_size=2)
    stub, clock = _power_window_stub(monkeypatch, point)
    _decode_steps(stub)

    outputs = _run_power_window(stub, clock, iteration_s=0.3)

    assert len(outputs) == 3
    assert stub._bench_power_result == _unavailable("window_below_minimum")


def test_power_window_stops_when_a_repeat_cannot_be_built(monkeypatch):
    point = BenchmarkPoint(point_type="decode", total_kv_read_tokens=128, batch_size=2)
    stub, clock = _power_window_stub(monkeypatch, point)
    _decode_steps(stub, fail_after=2)

    outputs = _run_power_window(stub, clock, iteration_s=0.3)

    assert len(outputs) == 2
    assert stub._bench_power_result == _unavailable("kv_capacity_exhausted")


def test_nvml_permission_error_maps_to_its_reason():
    pynvml = pytest.importorskip("pynvml")
    error = pynvml.NVMLError(pynvml.NVML_ERROR_NO_PERMISSION)
    assert instrumented_scheduler_module._bench_nvml_reason(error) == (
        "nvml_permission"
    )


def test_power_window_nvml_failure_keeps_the_group_iterating(monkeypatch):
    """Runs without pynvml: the start-read failure is injected directly."""
    point = BenchmarkPoint(point_type="decode", total_kv_read_tokens=128, batch_size=2)
    stub, clock = _power_window_stub(
        monkeypatch,
        point,
        energy=[
            instrumented_scheduler_module._BenchPowerUnavailable("nvml_permission")
        ],
    )
    _decode_steps(stub)

    outputs = _run_power_window(stub, clock, iteration_s=0.3)

    # The other ranks run the same iterations, so this one must too.
    assert len(outputs) == 4
    assert stub._bench_power_result == _unavailable("nvml_permission")


def test_power_window_is_skipped_when_the_latency_sample_is_incomplete(monkeypatch):
    point = BenchmarkPoint(point_type="decode", total_kv_read_tokens=128, batch_size=2)
    stub, clock = _power_window_stub(monkeypatch, point)
    stub._bench_expected_fpms = 2
    _decode_steps(stub)

    assert _run_power_window(stub, clock, iteration_s=0.3) == []
    assert stub._bench_power_result == _unavailable("latency_sample_incomplete")


def test_prefill_point_without_a_sample_at_its_deadline_joins_the_power_round(
    monkeypatch,
):
    """A rank still waiting for its prefill FPM at the deadline must not save
    (send ``result``) while its peers open the window (send ``power_round``)."""
    point = BenchmarkPoint(
        point_type="prefill", total_prefill_tokens=16, total_kv_read_tokens=0
    )
    stub, clock = _power_window_stub(monkeypatch, point)
    stub._bench_current_fpms = []
    stub._bench_drain_pending = False
    stub._bench_point_deadline = clock.now
    stub.deferred_frees = deque()
    rounds = []
    stub._bench_power_round = lambda point, seq, want, ok: rounds.append(ok) or (
        want,
        ok,
    )
    saved = []

    def save():
        saved.append(stub._bench_take_power_result())
        stub._bench_current_point = None

    stub._bench_save_current_point = save

    # Requests are still alive: the rank joins the opening round first.
    assert InstrumentedScheduler._bench_step_prefill(stub) is None
    assert (rounds, saved) == ([False], [])
    assert InstrumentedScheduler._bench_step_prefill(stub) is None
    assert saved == [_unavailable("latency_sample_incomplete")]


def _prefill_power_stub():
    stub = _vocab_stub(vocab_size=1000)
    stub._bench_hash_block_size = 16
    stub.kv_cache_manager = None
    return stub


def test_prefill_power_repeat_keeps_prefix_and_salt_with_a_fresh_suffix(
    monkeypatch,
):
    point = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=16,
        total_kv_read_tokens=32,
        batch_size=2,
    )
    stub = _prefill_power_stub()
    latency_prompts = [
        stub._bench_synthetic_token_ids(f"latency:slot{slot}", 24) for slot in (0, 1)
    ]
    window = SimpleNamespace(
        dispatched=1, prompts=latency_prompts, salts=["seed-0", "seed-1"]
    )
    calls = []

    def build(prompt_lens, max_tokens, **kwargs):
        calls.append((prompt_lens, max_tokens, kwargs))
        return ["req0", "req1"], kwargs["prompt_token_ids_list"]

    stub._bench_build_prefill_requests = build

    requests, cause = stub._bench_power_prefill_requests(point, window)
    window.dispatched = 2
    stub._bench_power_prefill_requests(point, window)

    assert (requests, cause) == (["req0", "req1"], None)
    (lens, max_tokens, first), (_, _, second) = calls
    assert lens == [24, 24] and max_tokens == 1
    assert first["cache_salts"] == second["cache_salts"] == ["seed-0", "seed-1"]
    assert first["expected_kv_read_tokens"] == [16, 16]
    for slot, latency in enumerate(latency_prompts):
        repeat1 = first["prompt_token_ids_list"][slot]
        repeat2 = second["prompt_token_ids_list"][slot]
        assert repeat1[:16] == repeat2[:16] == latency[:16]
        assert repeat1[16:] != latency[16:]
        assert repeat1[16:] != repeat2[16:]


def test_prefill_power_repeat_cache_miss_reports_prefill_cache_mismatch(
    monkeypatch,
):
    point = BenchmarkPoint(
        point_type="prefill",
        total_prefill_tokens=16,
        total_kv_read_tokens=32,
        batch_size=2,
    )
    stub = _prefill_power_stub()
    stub._bench_build_prefill_requests = lambda *args, **kwargs: None
    window = SimpleNamespace(dispatched=0, prompts=[[1] * 24, [2] * 24], salts=None)

    assert stub._bench_power_prefill_requests(point, window) == (
        None,
        "prefill_cache_mismatch",
    )


def _prefill_save_fpms():
    return [
        {
            "scheduled_requests": {
                "num_prefill_requests": 1,
                "sum_prefill_tokens": 24,
                "sum_prefill_kv_tokens": 0,
            }
        }
    ]


def test_power_block_rides_in_the_local_and_group_fpm_copies():
    point = BenchmarkPoint(
        point_type="prefill", total_prefill_tokens=24, total_kv_read_tokens=0
    )
    stub = _benchmark_save_stub(point, _prefill_save_fpms())
    measured = {
        "status": "measured",
        "unavailable_reason": None,
        "gpu_energy": [{"gpu_uuid": "GPU-a", "energy_wms": 5.0}],
        "window_s": 1.1,
        "window_iterations": 9,
        "kv_drift_tokens": 0,
        "step_wall_times_s": [0.1] * 9,
    }
    stub._bench_power_result = measured

    InstrumentedScheduler._bench_save_current_point(stub)

    local = stub._bench_results[0].fpms[0]
    group = stub._bench_iteration_groups[0]["rank_results"][0]["fpms"][0]
    assert local["power"] == group["power"] == measured
    assert stub._bench_power_result is None
    # Window time never reaches the latency of the point.
    assert stub._bench_iteration_groups[0]["wall_time"] == 0.01


def _power_artifact(tmp_path, *, power_window_s, power_result):
    """Save one prefill point and write the rank artifact."""
    point = BenchmarkPoint(
        point_type="prefill", total_prefill_tokens=24, total_kv_read_tokens=0
    )
    output_path = tmp_path / "benchmark.json"
    stub = _benchmark_save_stub(point, _prefill_save_fpms())
    stub._bench_config = BenchmarkConfig(
        output_path=str(output_path), power_window_s=power_window_s
    )
    stub._bench_power_result = power_result
    stub._bench_vocab_size = 0
    stub._bench_expected_points = 1
    stub._bench_missing_phases = []
    stub.max_num_scheduled_tokens = 40
    stub.max_num_running_reqs = 8
    stub.max_model_len = 128
    stub.block_size = 8
    stub.cache_config = SimpleNamespace(num_gpu_blocks=64)
    InstrumentedScheduler._bench_save_current_point(stub)
    InstrumentedScheduler._bench_write_results(stub)
    output = json.loads(output_path.read_text())
    local = output["results"][0]["fpms"][0]
    group = output["iteration_groups"][0]["rank_results"][0]["fpms"][0]
    return output, local, group


def test_disabled_power_window_writes_schema_2_without_power(tmp_path):
    output, local, group = _power_artifact(
        tmp_path, power_window_s=0.0, power_result=None
    )

    assert output["schema_version"] == 2
    assert "power" not in local and "power" not in group
    assert "power_window_s" not in output["config"]


def test_enabled_power_window_that_failed_writes_schema_3_unavailable(tmp_path):
    output, local, group = _power_artifact(
        tmp_path, power_window_s=1.0, power_result=_unavailable("nvml_error")
    )

    assert output["schema_version"] == 3
    assert output["config"]["power_window_s"] == 1.0
    assert local["power"] == group["power"] == _unavailable("nvml_error")


def _dp_parallel(**overrides):
    config = {
        "world_size": 2,
        "data_parallel_rank_local": 1,
        "data_parallel_index": 1,
        "assigned_physical_gpu_ids": None,
        "distributed_executor_backend": "mp",
        "data_parallel_backend": "mp",
        "nnodes_within_dp": 1,
    }
    config.update(overrides)
    return SimpleNamespace(**config)


@pytest.mark.parametrize(
    ("overrides", "visible", "expected"),
    [
        # vLLM keeps the full CUDA_VISIBLE_DEVICES in every DP engine core and
        # offsets the worker's local rank by dp_local_rank * world_size.
        # Results are CUDA ordinals in this process, not NVML indices.
        ({"data_parallel_rank_local": 0}, "4,5,6,7", [0, 1]),
        ({}, "4,5,6,7", [2, 3]),
        ({}, None, [2, 3]),
        ({}, "", [2, 3]),
        ({}, "GPU-a,GPU-b,GPU-c,GPU-d", [2, 3]),
        ({"data_parallel_rank_local": None}, "4,5,6,7", [2, 3]),
        # An assigned id names a CUDA_VISIBLE_DEVICES entry by value.
        ({"assigned_physical_gpu_ids": [3, 2, 1, 0]}, "0,1,2,3", [1, 0]),
        ({"assigned_physical_gpu_ids": [3, 2, 1, 0]}, "3,2,1,0", [2, 3]),
        ({"assigned_physical_gpu_ids": [3, 2, 1, 0]}, None, [1, 0]),
    ],
)
def test_power_window_reads_the_gpus_of_its_own_dp_rank(overrides, visible, expected):
    parallel = _dp_parallel(**overrides)

    assert (
        instrumented_scheduler_module._bench_power_device_ids(parallel, visible)
        == expected
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"distributed_executor_backend": "ray"},
        {"distributed_executor_backend": "external_launcher"},
        {"data_parallel_backend": "ray"},
        {"nnodes_within_dp": 2},
    ],
)
def test_power_window_has_no_gpu_mapping_without_a_local_layout(overrides):
    with pytest.raises(
        instrumented_scheduler_module._BenchPowerUnavailable,
        match="gpu_mapping_unavailable",
    ):
        instrumented_scheduler_module._bench_power_device_ids(
            _dp_parallel(**overrides), "0,1,2,3"
        )


@pytest.mark.parametrize(
    ("overrides", "visible"),
    [
        ({}, "0,1"),
        ({"assigned_physical_gpu_ids": [0, 1]}, "0,1,2,3"),
        # Assigned id 4 is not visible to this process.
        ({"assigned_physical_gpu_ids": [0, 1, 2, 4]}, "0,1,2,3"),
        # vLLM would match these through NVML indices.
        ({"assigned_physical_gpu_ids": [0, 1, 2, 3]}, "GPU-a,GPU-b,GPU-c,GPU-d"),
    ],
)
def test_power_window_gpu_mapping_rejects_an_unresolvable_layout(overrides, visible):
    with pytest.raises(
        instrumented_scheduler_module._BenchPowerUnavailable,
        match="gpu_mapping_unavailable",
    ):
        instrumented_scheduler_module._bench_power_device_ids(
            _dp_parallel(**overrides), visible
        )


def _fake_nvml(monkeypatch, accessible):
    """pynvml stand-in that opens only ``accessible`` UUIDs, never by index."""
    opened = []
    shutdowns = []

    def by_uuid(uuid_value):
        if uuid_value not in accessible:
            raise RuntimeError(f"no permission for {uuid_value}")
        opened.append(uuid_value)
        return f"handle-{uuid_value}"

    def by_index(index):
        raise AssertionError("GPUs must be opened by UUID, not NVML index")

    fake = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: shutdowns.append(True),
        shutdowns=shutdowns,
        nvmlDeviceGetHandleByUUID=by_uuid,
        nvmlDeviceGetHandleByIndex=by_index,
        NVMLError=type("NVMLError", (Exception,), {}),
    )
    monkeypatch.setattr(instrumented_scheduler_module, "pynvml", fake)
    return opened


def test_power_window_opens_the_gpu_cuda_reports_for_the_worker(monkeypatch):
    # CUDA ordinal 0 is the B200 at NVML index 1; the H200 at NVML index 0 is
    # inaccessible and must not be opened or scanned.
    cuda_uuids = {0: "GPU-b200", 1: "GPU-h200"}
    monkeypatch.setattr(
        instrumented_scheduler_module, "_bench_cuda_device_uuid", cuda_uuids.__getitem__
    )
    opened = _fake_nvml(monkeypatch, accessible={"GPU-b200"})

    gpus = instrumented_scheduler_module._bench_open_power_gpus([0])

    assert gpus == [("GPU-b200", "handle-GPU-b200")]
    assert opened == ["GPU-b200"]


def test_power_window_without_a_cuda_identity_has_no_gpu_mapping(monkeypatch):
    def no_driver(ordinal):
        raise OSError("libcuda.so.1: cannot open shared object file")

    monkeypatch.setattr(
        instrumented_scheduler_module, "_bench_cuda_device_uuid", no_driver
    )
    opened = _fake_nvml(monkeypatch, accessible={"GPU-a"})

    with pytest.raises(
        instrumented_scheduler_module._BenchPowerUnavailable,
        match="gpu_mapping_unavailable",
    ):
        instrumented_scheduler_module._bench_open_power_gpus([0])
    assert opened == []


def test_power_window_open_failure_releases_nvml(monkeypatch):
    monkeypatch.setattr(
        instrumented_scheduler_module, "_bench_cuda_device_uuid", {0: "GPU-a"}.get
    )
    _fake_nvml(monkeypatch, accessible=set())

    with pytest.raises(instrumented_scheduler_module._BenchPowerUnavailable):
        instrumented_scheduler_module._bench_open_power_gpus([0])
    assert instrumented_scheduler_module.pynvml.shutdowns == [True]


def test_benchmark_deactivation_releases_nvml(monkeypatch):
    from dynamo.vllm import gc_policy

    monkeypatch.setattr(gc_policy, "stop_gc_policy", lambda: None)
    _fake_nvml(monkeypatch, accessible={"GPU-a"})
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub._bench_synchronizer = None
    stub._schedule_times = deque()
    stub._kvwarm_release_heavy_state = lambda: None
    stub._bench_power_gpus = [("GPU-a", "handle-GPU-a")]

    stub._bench_deactivate(resume_publisher=False)

    assert stub._bench_power_gpus is None
    assert instrumented_scheduler_module.pynvml.shutdowns == [True]


def test_power_window_uses_vllm_local_gpu_index_when_present():
    """vLLM 0.33+ owns the worker-to-GPU rule; the 0.32.0 mirror is a fallback."""
    parallel = _dp_parallel(
        data_parallel_rank_local=0,
        get_local_gpu_index=lambda local_rank: local_rank + 2,
    )

    assert instrumented_scheduler_module._bench_power_device_ids(
        parallel, "4,5,6,7"
    ) == [2, 3]
    # A non-local layout stays unmapped: there the method returns the bare
    # local rank, which names no GPU of this process.
    with pytest.raises(
        instrumented_scheduler_module._BenchPowerUnavailable,
        match="gpu_mapping_unavailable",
    ):
        instrumented_scheduler_module._bench_power_device_ids(
            _dp_parallel(
                distributed_executor_backend="ray",
                get_local_gpu_index=lambda local_rank: local_rank,
            ),
            "0,1",
        )


def test_decode_power_window_closes_a_repeat_past_its_deadline(monkeypatch):
    """A repeat that never completes no longer spins the rank: past the
    point's result timeout the window closes as window_step_timeout."""
    point = BenchmarkPoint(point_type="decode", total_kv_read_tokens=128, batch_size=2)
    stub, clock = _power_window_stub(monkeypatch, point)
    _decode_steps(stub)

    assert stub._bench_power_window_step() == "step1"
    clock.now += 2.0
    # The window has elapsed: the group stops and waits for step1.
    assert stub._bench_power_window_step() is None
    assert stub._bench_power_window.stopping
    clock.now += 5.9
    assert stub._bench_power_window_step() is None
    assert stub._bench_power_window is not None

    clock.now = 108.0  # 8 s after step1 was issued
    assert stub._bench_power_window_step() is None
    assert stub._bench_power_window is None
    assert stub._bench_power_result == _unavailable("window_step_timeout")


def test_overdue_rank_refuses_the_next_repeat_and_stops_the_group(monkeypatch):
    """With dp > 1 the overdue rank tells its peers in the next round instead
    of leaving them to time out in it."""
    point = BenchmarkPoint(point_type="decode", total_kv_read_tokens=128, batch_size=2)
    stub, clock = _power_window_stub(monkeypatch, point)
    stub._bench_config = BenchmarkConfig(power_window_s=30.0)
    _decode_steps(stub)
    rounds = []

    def group_round(point, seq, want, ok):
        rounds.append((seq, want, ok))
        return True, ok  # a peer still wants the window to go on

    stub._bench_power_round = group_round

    assert stub._bench_power_window_step() == "step1"
    clock.now += 8.0
    assert stub._bench_power_window_step() is None

    # Opening, step1, the refusal, then the closing round.
    assert rounds == [
        (0, True, True),
        (1, True, True),
        (2, True, False),
        (3, False, True),
    ]
    assert stub._bench_power_window is None
    assert stub._bench_power_result == _unavailable("window_step_timeout")


def test_prefill_power_window_retires_a_repeat_past_its_deadline(monkeypatch):
    point = BenchmarkPoint(
        point_type="prefill", total_prefill_tokens=16, total_kv_read_tokens=0
    )
    stub, clock = _power_window_stub(monkeypatch, point)
    stub._bench_config = BenchmarkConfig(power_window_s=30.0)
    stub.requests = {}
    stub._bench_active_req_ids = set()
    stub._bench_last_prefill = ([[1] * 16], None)
    stub.deferred_frees = deque()
    stub._bench_power_prefill_requests = lambda point, window: (
        [SimpleNamespace(request_id=f"repeat{window.dispatched}")],
        None,
    )

    def admit(requests):
        for request in requests:
            stub.requests[request.request_id] = request
            stub._bench_active_req_ids.add(request.request_id)

    stub._bench_admit_requests = admit
    finished = []

    def finish(req_ids):
        finished.extend(req_ids)
        for req_id in req_ids:
            stub.requests.pop(req_id)

    stub._bench_finish_requests = finish

    stub._bench_power_window_step()
    assert list(stub.requests) == ["repeat0"]
    clock.now += 8.0
    stub._bench_power_window_step()

    assert finished == ["repeat0"] and stub.requests == {}
    assert stub._bench_power_window is None
    assert stub._bench_power_result == _unavailable("window_step_timeout")


def test_prefill_power_window_prepares_the_next_repeat_while_one_runs(monkeypatch):
    point = BenchmarkPoint(
        point_type="prefill", total_prefill_tokens=16, total_kv_read_tokens=0
    )
    stub, clock = _power_window_stub(monkeypatch, point)
    stub.requests = {}
    stub._bench_active_req_ids = {"latency"}
    stub._bench_last_prefill = ([[1] * 16], None)
    stub._bench_seq = 0
    stub.deferred_frees = deque(["fenced"])
    prepared = []

    def prepare(point, window):
        prepared.append(window.dispatched)
        return [SimpleNamespace(request_id=f"repeat{window.dispatched}")], None

    stub._bench_power_prefill_requests = prepare
    stub.add_request = lambda request: stub.requests.update(
        {request.request_id: request}
    )

    # The window opens only after the latency sample's frees drained.
    assert stub._bench_power_window_step() is None
    assert stub._bench_power_window is None
    stub.deferred_frees.clear()

    stub._bench_power_window_step()
    window = stub._bench_power_window
    assert list(stub.requests) == ["repeat0"]
    for repeat in range(1, 10):
        # While repeat N runs, repeat N+1 is decided (or the stop); nothing
        # else is admitted.
        stub._bench_power_window_step()
        assert prepared == list(range(repeat + 1)) or window.stopping
        assert len(stub.requests) == 1
        rounds = window.rounds
        clock.now += 0.4
        stub.requests.clear()
        stub._bench_power_step_completed(clock.now)
        stub._bench_power_window_step()
        if stub._bench_power_window is None:
            break
        # Admitted right after the drain, without another round in between.
        assert window.rounds == rounds
        assert list(stub.requests) == [f"repeat{repeat}"]
        # Finished repeats are pruned: only the one in flight stays tracked.
        assert stub._bench_active_req_ids == {f"repeat{repeat}"}

    # Each decision is taken one repeat ahead, while the previous repeat runs:
    # repeats decided at 0.0, 0.0, 0.4 and 0.8 s; the decision at 1.2 s stops,
    # and the window closes when the last repeat drains at 1.6 s.
    result = stub._bench_power_result
    assert result is not None and result["status"] == "measured"
    assert result["window_iterations"] == 4
    assert result["window_s"] == pytest.approx(1.6)


def test_power_window_extends_a_kvwarm_shadow_past_its_headroom():
    """A full-attention shadow outgrows its private tail through the KV-cache
    manager, leaves the chain's shared prefix alone, and gives every block back."""
    manager = kv_cache_manager.KVCacheManager(
        KVCacheConfig(
            num_blocks=32,
            kv_cache_tensors=[],
            kv_cache_groups=[_make_full_attention_group(["0"])],
        ),
        max_model_len=512,
        scheduler_block_size=16,
        hash_block_size=16,
        max_in_flight_tokens=16,
        enable_caching=False,
    )
    free_before = manager.block_pool.get_num_free_blocks()
    chain = Request("chain", [1] * 160, SamplingParams(max_tokens=1), None)
    assert manager.allocate_slots(chain, 160) is not None
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub.kv_cache_manager = manager
    stub.cache_config = SimpleNamespace(block_size=16)
    stub._bench_random_kda = False
    stub._bench_hybrid_live_state = False
    InstrumentedScheduler._kvwarm_register_shadow(stub, "shadow", "chain", 40, 3)
    stub._kvwarm_take_cow_copies()
    shadow = Request("shadow", [1] * 41, SamplingParams(max_tokens=100), None)
    shadow.status = RequestStatus.RUNNING
    # Admission plus three steady steps used up the private tail.
    shadow.num_computed_tokens = 44
    stub.running = [shadow]
    stub._bench_active_req_ids = {"shadow"}
    stub._kvwarm_borrowed_ids = {"shadow"}
    stub.num_lookahead_tokens = 0
    table = manager.coordinator.single_type_managers[0].req_to_blocks["shadow"]
    shared = list(table[:2])

    for _ in range(40):
        reqs, _new_blocks = stub._bench_allocate_steady_step(power_window=True)
        assert reqs == [shadow]
        shadow.num_computed_tokens += 1

    table = manager.coordinator.single_type_managers[0].req_to_blocks["shadow"]
    assert table[:2] == shared
    assert len(table) == 6  # slots for 84 tokens
    manager.free(shadow)
    manager.free(chain)
    assert manager.block_pool.get_num_free_blocks() == free_before


def test_power_window_keeps_shadows_unextended_on_other_layouts():
    point = BenchmarkPoint(point_type="decode", total_kv_read_tokens=64, batch_size=1)
    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    shadow = SimpleNamespace(request_id="shadow", is_finished=lambda: False)
    stub.running = [shadow]
    stub._bench_active_req_ids = {"shadow"}
    stub._kvwarm_borrowed_ids = {"shadow"}
    stub.kv_cache_manager = SimpleNamespace(
        coordinator=SimpleNamespace(single_type_managers=[SimpleNamespace()])
    )

    assert stub._bench_power_decode_step(point) == (None, "kvwarm_shadow_headroom")
