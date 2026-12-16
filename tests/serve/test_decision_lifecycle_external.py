# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise a dedicated, already running serialized decision deployment.

Use the DYNAMO_DECISION_TEST_* settings from test_decisions_external.py.
For the disconnect and overload probe, set the frontend's
DYN_SYSTEMONE_MAX_INFLIGHT_BRANCHES and the client's
DYNAMO_DECISION_LIFECYCLE_BRANCH_LIMIT to 64. Expose the frontend's /metrics
endpoint. The selected model must have no unrelated traffic during the probe.
Optionally set DYNAMO_DECISION_WORKER_METRICS_URL to check engine idle
separately using the sole worker's /metrics endpoint.
"""

import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.client import HTTPConnection, HTTPSConnection
from urllib.parse import urlsplit

import pytest
import requests

from tests.serve.test_decisions_external import (
    external_decision_server as external_decision_server,
)
from tests.utils.decision_api import (
    assert_chat_decode,
    assert_decision_body,
    assert_decision_usage,
    assert_request_headers,
    decision_payload,
    expected_decision_output_tokens,
)
from tests.utils.engine_metrics import SGLangMetricsChecker, VllmMetricsChecker
from tests.utils.prometheus import find_metric_samples

pytestmark = [
    pytest.mark.post_merge,
    pytest.mark.gpu_0,
    pytest.mark.integration,
    pytest.mark.fault_tolerance,
    pytest.mark.timeout(180),
    pytest.mark.skipif(
        not os.environ.get("DYNAMO_DECISION_TEST_URL", "").strip(),
        reason="Set DYNAMO_DECISION_TEST_URL for a dedicated serialized deployment",
    ),
]

_COMPLETED_BRANCHES = "dynamo_frontend_systemone_cached_tokens_count"
_LOG = logging.getLogger(__name__)


@pytest.fixture
def serialized_server(external_decision_server):
    base_url, model, profile = external_decision_server
    if profile not in ("sglang", "vllm_causal"):
        pytest.skip("This probe targets the serialized causal engines")
    return base_url, model, profile


def _route(dialect):
    return "/v1/decisions" if dialect == "oai" else "/v1/systemone"


def _vectors(body, dialect):
    if dialect == "oai":
        choice, predicate, score = body["answers"]
        return (
            [row["probability"] for row in choice["probabilities"]],
            [predicate["probability"]],
            [row["probability"] for row in score["probabilities"]],
        )
    choice, predicate, score = body["answers"].values()
    return (
        list(choice["probabilities"].values()),
        [predicate["noul"]],
        list(score["probabilities"].values()),
    )


def _decision_result(response, model, profile, dialect):
    assert response.status_code == 200, response.text
    assert_request_headers(response)
    body = response.json()
    assert_decision_body(
        body,
        model,
        dialect,
        expected_output_tokens=expected_decision_output_tokens(profile, 3),
    )
    return body


def _chat_events(response):
    for line in response.iter_lines(chunk_size=1):
        if line == b"data: [DONE]":
            yield None
            return
        if line.startswith(b"data: "):
            yield json.loads(line[6:])


def _assert_chat_finishes(events, max_tokens):
    choices, usage, done = [], None, False
    for event in events:
        if event is None:
            done = True
            break
        choices.extend(choice for choice in event["choices"] if choice["finish_reason"])
        usage = event.get("usage") or usage
    assert done, "Chat stream did not reach its terminal frame"
    assert usage is not None, "Chat stream did not report usage"
    assert_chat_decode({"choices": choices, "usage": usage})
    assert usage["completion_tokens"] == max_tokens


@pytest.mark.parametrize("dialect", ("oai", "systemone"))
def test_serialized_decision_scores_during_chat(serialized_server, dialect):
    base_url, model, profile = serialized_server
    url = base_url + _route(dialect)
    abs_tol, rel_tol = (1e-5, 1e-4) if profile == "vllm_causal" else (5e-4, 1e-3)
    payload = decision_payload(model, dialect, execution_profile=profile)
    chat = {
        "model": model,
        "messages": [{"role": "user", "content": "List kinds of trees."}],
        "chat_template_kwargs": {"enable_thinking": False},
        "max_tokens": 48,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    baseline = _decision_result(
        requests.post(url, json=payload, timeout=30), model, profile, dialect
    )
    with ThreadPoolExecutor(max_workers=1) as executor:
        for _ in range(3):
            with requests.post(
                f"{base_url}/v1/chat/completions", json=chat, stream=True, timeout=30
            ) as stream:
                stream.raise_for_status()
                events = _chat_events(stream)
                for event in events:
                    if event is not None and any(
                        choice["delta"].get("content") for choice in event["choices"]
                    ):
                        break
                else:
                    pytest.fail(
                        "Chat produced no content before the decision submission"
                    )
                # Dispatch the decision as soon as chat emits a decoded token.
                pending = executor.submit(requests.post, url, json=payload, timeout=30)
                _assert_chat_finishes(events, chat["max_tokens"])
            actual = _decision_result(
                pending.result(timeout=30), model, profile, dialect
            )
            assert actual["usage"]["input_tokens"] == baseline["usage"]["input_tokens"]
            for observed, expected in zip(
                _vectors(actual, dialect), _vectors(baseline, dialect)
            ):
                assert observed == pytest.approx(expected, abs=abs_tol, rel=rel_tol)


def _completed_branches(base_url, model):
    response = requests.get(f"{base_url}/metrics", timeout=2)
    response.raise_for_status()
    samples = find_metric_samples(response.text, _COMPLETED_BRANCHES, {"model": model})
    assert len(samples) == 1, f"Expected one {_COMPLETED_BRANCHES} sample for {model}"
    return int(samples[0])


def _wait_for_partial_completion(base_url, model, baseline, limit):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        completed = _completed_branches(base_url, model) - baseline
        assert 0 <= completed < limit, f"Unexpected completed branch count: {completed}"
        if completed:
            return completed
        time.sleep(0.005)
    pytest.fail("No completed decision branch before the observation deadline")


def _assert_overload(response, dialect, status):
    assert response.status_code == status, response.text
    assert_request_headers(response)
    assert response.headers["retry-after"] == "1"
    body = response.json()
    error = body["error"] if dialect == "oai" else body
    assert error["code"] == "rate_limit_exceeded", body


def _recover(base_url, payload, overload_status):
    start = time.monotonic()
    deadline = start + 10
    while (remaining := deadline - time.monotonic()) > 0:
        response = requests.post(
            f"{base_url}/v1/decisions", json=payload, timeout=remaining
        )
        if response.status_code == 200:
            _LOG.info(
                "Decision recovery succeeded %.3fs after disconnect",
                time.monotonic() - start,
            )
            return response
        _assert_overload(response, "oai", overload_status)
        time.sleep(0.02)
    pytest.fail("Decision capacity did not recover within 10 seconds")


def _assert_worker_idle(profile):
    worker_metrics = os.environ.get("DYNAMO_DECISION_WORKER_METRICS_URL")
    if worker_metrics:
        checker_type = (
            SGLangMetricsChecker if profile == "sglang" else VllmMetricsChecker
        )
        checker = checker_type(port_env="")
        checker.url = worker_metrics
        checker.wait_for_scheduler()
        _LOG.info(
            "Observed zero running and waiting requests in worker scheduler metrics"
        )


def test_disconnect_during_saturation_recovers(serialized_server):
    limit = int(os.environ.get("DYNAMO_DECISION_LIFECYCLE_BRANCH_LIMIT", "0"))
    if not limit:
        pytest.skip(
            "Set DYNAMO_DECISION_LIFECYCLE_BRANCH_LIMIT to the frontend branch cap"
        )
    assert 32 <= limit <= 128, "Use a dedicated frontend branch cap of 32 to 128"
    status = int(os.environ.get("DYNAMO_DECISION_LIFECYCLE_OVERLOAD_STATUS", "529"))
    base_url, model, profile = serialized_server
    short = decision_payload(model, execution_profile=profile)
    probe = short["questions"][1]
    recovery = {**short, "questions": [probe]}
    held = {
        **short,
        "questions": [probe]
        + [{**probe, "name": f"urgent-{index}"} for index in range(1, limit)],
    }
    warmup = requests.post(f"{base_url}/v1/decisions", json=recovery, timeout=30)
    assert warmup.status_code == 200, warmup.text
    baseline = _completed_branches(base_url, model)
    endpoint = urlsplit(base_url)
    connection_type = HTTPSConnection if endpoint.scheme == "https" else HTTPConnection
    # Keep the request socket open independently of the overload probes.
    with closing(connection_type(endpoint.hostname, endpoint.port, timeout=10)) as conn:
        conn.request(
            "POST",
            _route("oai"),
            json.dumps(held),
            {"Content-Type": "application/json"},
        )
        partial = _wait_for_partial_completion(base_url, model, baseline, limit)
        for dialect in ("oai", "systemone"):
            payload = decision_payload(model, dialect, execution_profile=profile)
            response = requests.post(
                base_url + _route(dialect), json=payload, timeout=2
            )
            _assert_overload(response, dialect, status)

    response = _recover(base_url, recovery, status)
    assert_request_headers(response)
    body = response.json()
    assert len(body["answers"]) == 1 and body["answers"][0]["name"] == probe["name"]
    assert_decision_usage(
        body["usage"],
        "oai",
        expected_output_tokens=expected_decision_output_tokens(profile, 1),
    )
    completed = _completed_branches(base_url, model) - baseline
    _LOG.info(
        "Completed %d of %d interrupted branches (and one recovery branch)",
        completed - 1,
        limit,
    )
    assert partial + 1 <= completed < limit + 1, f"Completed {completed} branches"
    cached_tokens = body["usage"]["input_tokens_details"]["cached_tokens"]
    _LOG.info("Repeated one-question probe reported %d cached tokens", cached_tokens)
    assert cached_tokens == 0
    _assert_worker_idle(profile)
