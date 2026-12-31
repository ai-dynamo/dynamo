# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the per-request detail of vLLM's forward pass metrics."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from vllm.sampling_params import SamplingParams
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.request import Request, RequestStatus

from dynamo.common.forward_pass_metrics import (
    ForwardPassMetrics,
    KvLoad,
    PrefillProgress,
    RequestDetail,
    decode,
    encode,
)
from dynamo.vllm import request_detail
from dynamo.vllm.request_detail import RequestDetailTracker

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.core,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]

LOADING = RequestStatus.WAITING_FOR_REMOTE_KVS


def _loading(name: str, external: int, status=LOADING) -> Request:
    """A request whose load brings ``external`` tokens after 16 cached ones."""
    request = Request(f"{name}-1a2b3c4d", [0] * 1000, SamplingParams(), None)
    request.status = status
    request.num_computed_tokens = 16 + external
    request.prefill_stats.set(
        num_prompt_tokens=1000,
        num_local_cached_tokens=16,
        num_external_cached_tokens=external,
    )
    return request


def _output(new=(), cached=(), scheduled=None):
    """``cached`` holds (request ID, computed tokens, whether it still prefills)."""
    prefills = {request_id for request_id, _, prefill in cached if prefill}
    return SimpleNamespace(
        scheduled_new_reqs=[
            SimpleNamespace(req_id=request_id, num_computed_tokens=computed)
            for request_id, computed in new
        ],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[request_id for request_id, _, _ in cached],
            num_computed_tokens=[computed for _, computed, _ in cached],
            is_context_phase=prefills.__contains__,
        ),
        num_scheduled_tokens=scheduled or {},
    )


def test_a_load_is_reported_when_it_starts_and_when_it_finishes():
    tracker = RequestDetailTracker()
    request = _loading("a", 256)
    queued = _loading("b", 0, status=RequestStatus.WAITING)

    tracker.observe_loads([request, queued], set(), 10.0)
    assert tracker.take(_output(), 10.0).kv_loads == [KvLoad("a", 256, 10.0)]
    tracker.observe_loads([request], set(), 10.5)
    assert tracker.take(_output(), 10.5).kv_loads == []
    # vLLM knows that the load is done before it changes the request's status.
    tracker.observe_loads([request], {request.request_id}, 11.0)
    assert tracker.take(_output(), 11.0).kv_loads == [KvLoad("a", 256, 10.0, 11.0)]
    tracker.observe_loads([], set(), 11.5)
    assert tracker.take(_output(), 11.5).kv_loads == []


def test_a_load_between_two_passes_is_reported_once_with_both_times():
    tracker = RequestDetailTracker()
    tracker.observe_loads([_loading("a", 256)], set(), 10.0)
    tracker.observe_loads([], set(), 11.0)
    assert tracker.take(_output(), 12.0).kv_loads == [KvLoad("a", 256, 10.0, 11.0)]


def test_a_load_cut_short_by_an_abort_never_finishes():
    tracker = RequestDetailTracker()
    request = _loading("a", 256)
    tracker.observe_loads([request], set(), 10.0)
    tracker.take(_output(), 10.0)
    request.status = RequestStatus.FINISHED_ABORTED
    tracker.observe_loads([], set(), 11.0)
    assert tracker.take(_output(), 11.0).kv_loads == []


def test_a_load_without_statistics_counts_all_computed_tokens():
    request = _loading("a", 256)
    request.take_prefill_stats()
    tracker = RequestDetailTracker()
    tracker.observe_loads([request], set(), 10.0)
    assert tracker.take(_output(), 10.0).kv_loads == [KvLoad("a", 272, 10.0)]


def test_prefills_are_new_requests_and_later_chunks_but_not_decodes():
    output = _output(
        new=[("a-1a2b3c4d", 32)],
        cached=[("b-1a2b3c4d", 512, True), ("c-1a2b3c4d", 90, False)],
        scheduled={"a-1a2b3c4d": 100, "b-1a2b3c4d": 200, "c-1a2b3c4d": 1},
    )
    assert RequestDetailTracker().take(output, 5.0) == RequestDetail(
        prefills=[PrefillProgress("a", 100, 32), PrefillProgress("b", 200, 512)],
        kv_loads=[],
        end_time=5.0,
    )


@pytest.mark.parametrize("randomized", [True, False])
def test_the_request_id_is_the_one_dynamo_sent(monkeypatch, randomized):
    """Against vLLM's own function, so that a new ID format fails here."""
    monkeypatch.setattr(
        request_detail.vllm_envs,
        "VLLM_DISABLE_REQUEST_ID_RANDOMIZATION",
        not randomized,
        raising=False,
    )
    sent = "5f0c7c1e-3d0a-4a8e-9b1a-2f6d8c1b7e90"
    request = SimpleNamespace(request_id=sent, external_req_id=None)
    InputProcessor.assign_request_id(request)
    assert (request.request_id != sent) == randomized
    assert request_detail._dynamo_request_id(request.request_id) == sent


def test_metrics_with_and_without_detail_round_trip():
    detail = RequestDetail(
        prefills=[PrefillProgress("a", 100, 32)],
        kv_loads=[KvLoad("b", 256, 10.0), KvLoad("c", 64, 9.0, 10.5)],
        end_time=10.5,
    )
    for metrics in (ForwardPassMetrics(), ForwardPassMetrics(request_detail=detail)):
        assert decode(encode(metrics)) == metrics
