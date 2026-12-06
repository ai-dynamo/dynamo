# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression test for unified-backend workers' OTLP exporter pipeline.

Where the JSONL smoke test only asserts the tracing subscriber
installed, this test asserts spans actually travel over OTLP/gRPC to a
collector — the strongest signal that the export pipeline is wired
end-to-end. Boots an in-process gRPC collector, runs a sample worker,
curls the frontend, and asserts the `engine.generate` span arrived
with its attributes intact.
"""

from __future__ import annotations

import json
import os
import sys
import time

import pytest
import requests
from opentelemetry.proto.trace.v1 import trace_pb2

from tests.frontend.conftest import (
    SampleUnifiedWorkerProcess,
    wait_for_http_completions_ready,
)
from tests.frontend.test_request_tracing_logs import _send_chat_completions
from tests.utils.constants import QWEN
from tests.utils.managed_process import DynamoFrontendProcess, ManagedProcess
from tests.utils.otel import (
    get_engine_generate_roles,
    get_span_attribute,
    has_complete_span_chain,
    wait_for_engine_generate_count,
)

pytest_plugins = ("tests.utils.otel_plugin",)

TEST_MODEL = QWEN

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.gpu_0,
    pytest.mark.post_merge,
    pytest.mark.parallel,
    pytest.mark.model(TEST_MODEL),
    pytest.mark.timeout(180),
]


@pytest.fixture
def sample_worker_with_python_routers(
    request,
    runtime_services_dynamic_ports,
    dynamo_dynamic_ports,
    predownload_tokenizers,
    otlp_collector,
    tmp_path,
):
    """Serve HTTP through real global/standalone Python routers and a CPU worker."""
    _, otlp_port = otlp_collector
    ports = dynamo_dynamic_ports
    global_namespace = "otlp-global"
    pool_namespace = "otlp-pool"
    config_path = tmp_path / "global-router.json"
    config_path.write_text(
        json.dumps(
            {
                "mode": "agg",
                "num_agg_pools": 1,
                "agg_pool_dynamo_namespaces": [pool_namespace],
                "agg_pool_selection_strategy": {
                    "ttft_min_ms": 1,
                    "ttft_max_ms": 1000,
                    "ttft_resolution": 1,
                    "itl_min_ms": 1,
                    "itl_max_ms": 100,
                    "itl_resolution": 1,
                    "agg_pool_mapping": [[0]],
                },
            }
        ),
        encoding="utf-8",
    )
    otel_env = {
        "OTEL_EXPORT_ENABLED": "1",
        "DYN_LOGGING_JSONL": "1",
        # The Python binding's client_request spans are emitted at INFO.
        "DYN_LOG": "info",
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": f"http://127.0.0.1:{otlp_port}",
        "OTEL_BSP_SCHEDULE_DELAY": "100",
        "OTEL_SERVICE_NAME": "dynamo-python-router-test",
    }

    with (
        DynamoFrontendProcess(
            request,
            frontend_port=ports.frontend_port,
            # Namespace alone sets runtime identity; namespace-prefix filters
            # discovery so the frontend cannot bypass the Python routers.
            extra_args=["--namespace-prefix", global_namespace],
            extra_env=otel_env,
        ),
        ManagedProcess(
            command=[
                sys.executable,
                "-m",
                "dynamo.global_router",
                "--config",
                str(config_path),
                "--model-name",
                QWEN,
                "--namespace",
                global_namespace,
            ],
            env={
                **os.environ,
                **otel_env,
                "DYN_SYSTEM_PORT": str(ports.system_ports[1]),
            },
            log_dir=f"{request.node.name}_global_router",
            display_output=True,
            display_name="global-router",
            terminate_all_matching_process_names=False,
        ),
        SampleUnifiedWorkerProcess(
            request,
            frontend_port=ports.frontend_port,
            system_port=ports.system_ports[0],
            model_name=QWEN,
            extra_args=[
                "--namespace",
                pool_namespace,
                "--max-tokens",
                "1000",
                "--delay",
                "0.05",
            ],
            extra_env=otel_env,
        ),
        ManagedProcess(
            command=[
                sys.executable,
                "-m",
                "dynamo.router",
                "--endpoint",
                f"{pool_namespace}.sample.generate",
                "--router-block-size",
                "16",
            ],
            env={
                **os.environ,
                **otel_env,
                "DYN_NAMESPACE": pool_namespace,
                "DYN_SYSTEM_PORT": str(ports.system_ports[2]),
            },
            log_dir=f"{request.node.name}_standalone_router",
            display_output=True,
            display_name="standalone-router",
            terminate_all_matching_process_names=False,
        ),
    ):
        wait_for_http_completions_ready(frontend_port=ports.frontend_port, model=QWEN)
        yield ports.frontend_port


def _send_chat_completions_with_headers(
    port: int,
    *,
    headers: dict[str, str],
    model: str = TEST_MODEL,
    max_tokens: int = 5,
    stream: bool = False,
) -> requests.Response:
    request_headers = {"Content-Type": "application/json", **headers}
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": max_tokens,
        "stream": stream,
    }
    return requests.post(
        f"http://localhost:{port}/v1/chat/completions",
        headers=request_headers,
        json=payload,
        stream=stream,
        timeout=60,
    )


def test_unified_worker_exports_engine_generate_span_over_otlp(
    request,
    runtime_services_dynamic_ports,
    dynamo_dynamic_ports,
    predownload_tokenizers,
    otlp_collector,
):
    """Aggregated unified worker must export the `engine.generate` span
    over OTLP to the collector — proves the full export pipeline works,
    not just the subscriber install.
    """
    collector, otlp_port = otlp_collector

    # Only the traces endpoint is wired to our collector. The default
    # logs endpoint is left at localhost:4317; if nothing's listening,
    # the logs batch processor drops silently (no extra noise in the
    # worker log).
    otel_env = {
        "OTEL_EXPORT_ENABLED": "1",
        "DYN_LOGGING_JSONL": "1",
        "DYN_LOG": "warn",
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": f"http://127.0.0.1:{otlp_port}",
        "OTEL_SERVICE_NAME": "dynamo-unified-worker-test",
    }

    ports = dynamo_dynamic_ports
    frontend_port = ports.frontend_port
    system_port = ports.system_ports[0]

    with DynamoFrontendProcess(
        request,
        frontend_port=frontend_port,
        extra_env=otel_env,
        terminate_all_matching_process_names=False,
    ):
        with SampleUnifiedWorkerProcess(
            request,
            frontend_port=frontend_port,
            system_port=system_port,
            model_name=TEST_MODEL,
            component="sample",
            disaggregation_mode="agg",
            extra_env=otel_env,
            worker_id="sample-agg-otlp",
        ):
            wait_for_http_completions_ready(
                frontend_port=frontend_port, model=TEST_MODEL
            )

            resp = _send_chat_completions(frontend_port, model=TEST_MODEL, max_tokens=5)
            assert (
                resp.status_code == 200
            ), f"curl failed: {resp.status_code} {resp.text!r}"

            # Poll until both worker and full-lifetime route spans flush
            # (~5s default batch delay).
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                spans = collector.snapshot()
                if any(s.name == "engine.generate" for s in spans) and any(
                    s.name == "router.route_request" for s in spans
                ):
                    break
                time.sleep(0.5)

    eg_spans = collector.engine_generate_spans()
    assert eg_spans, (
        "OTLP collector received zero `engine.generate` spans. The worker "
        "either failed to install the tracing subscriber or the OTLP "
        "exporter is not wired. Check lib/bindings/python/rust/backend.rs."
    )

    # Verify auto-span attributes round-tripped through OTLP.
    span = eg_spans[0]
    assert (
        get_span_attribute(span, "disagg_role") == "agg"
    ), f"expected disagg_role=agg, got {get_span_attribute(span, 'disagg_role')!r}"
    assert get_span_attribute(span, "model") is not None, "missing `model` attribute"
    assert (
        get_span_attribute(span, "input_tokens") is not None
    ), "missing `input_tokens` attribute"

    same_trace = [s for s in collector.snapshot() if s.trace_id == span.trace_id]
    route_spans = [s for s in same_trace if s.name == "router.route_request"]
    assert route_spans, "missing frontend `router.route_request` span"
    route_span = route_spans[0]
    assert route_span.kind == trace_pb2.Span.SPAN_KIND_CLIENT
    assert get_span_attribute(route_span, "request.attempt") == "0"
    assert get_span_attribute(route_span, "migration.is_retry") == "false"
    assert get_span_attribute(route_span, "request.outcome") == "success"

    worker_spans = [
        s
        for s in same_trace
        if s.name == "handle_payload" and s.parent_span_id == route_span.span_id
    ]
    assert (
        worker_spans
    ), "worker `handle_payload` must be a remote child of the frontend route span"
    worker_span = worker_spans[0]
    assert worker_span.kind == trace_pb2.Span.SPAN_KIND_SERVER
    assert span.parent_span_id == worker_span.span_id
    assert (
        route_span.end_time_unix_nano >= worker_span.end_time_unix_nano
    ), "route span ended before worker request handling completed"
    assert (
        route_span.end_time_unix_nano >= span.end_time_unix_nano
    ), "route span ended before worker generation completed"


def test_client_cancellation_keeps_request_spans_unset(
    request,
    runtime_services_dynamic_ports,
    dynamo_dynamic_ports,
    predownload_tokenizers,
    otlp_collector,
):
    collector, otlp_port = otlp_collector
    trace_id = "33333333333333333333333333333333"
    traceparent = f"00-{trace_id}-4444444444444444-01"

    otel_env = {
        "OTEL_EXPORT_ENABLED": "1",
        "DYN_LOGGING_JSONL": "1",
        "DYN_LOG": "warn",
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": f"http://127.0.0.1:{otlp_port}",
        "OTEL_BSP_SCHEDULE_DELAY": "100",
        "OTEL_SERVICE_NAME": "dynamo-unified-worker-cancellation-test",
    }

    ports = dynamo_dynamic_ports
    frontend_port = ports.frontend_port
    system_port = ports.system_ports[0]

    with DynamoFrontendProcess(
        request,
        frontend_port=frontend_port,
        extra_env=otel_env,
        terminate_all_matching_process_names=False,
    ):
        with SampleUnifiedWorkerProcess(
            request,
            frontend_port=frontend_port,
            system_port=system_port,
            model_name=TEST_MODEL,
            component="sample",
            disaggregation_mode="agg",
            extra_args=["--max-tokens", "1000", "--delay", "0.05"],
            extra_env=otel_env,
            worker_id="sample-agg-otlp-cancellation",
        ):
            wait_for_http_completions_ready(
                frontend_port=frontend_port, model=TEST_MODEL
            )
            collector.clear()

            response = _send_chat_completions_with_headers(
                frontend_port,
                headers={
                    "traceparent": traceparent,
                    "x-request-id": "otlp-client-cancellation",
                },
                model=TEST_MODEL,
                max_tokens=1000,
                stream=True,
            )
            assert response.status_code == 200
            first_data_line = next(
                (line for line in response.iter_lines() if line.startswith(b"data:")),
                None,
            )
            assert (
                first_data_line is not None
            ), "stream produced no data before cancellation"
            response.close()

            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline:
                spans = collector.spans_for_trace_id(trace_id)
                names = {span.name for span in spans}
                if {"http-request", "router.route_request", "handle_payload"} <= names:
                    break
                time.sleep(0.2)

    spans = collector.spans_for_trace_id(trace_id)
    roots = [span for span in spans if span.name == "http-request"]
    routes = [span for span in spans if span.name == "router.route_request"]
    workers = [span for span in spans if span.name == "handle_payload"]

    assert len(roots) == 1, f"expected one root span, got {len(roots)}"
    assert len(routes) == 1, f"expected one route span, got {len(routes)}"
    assert len(workers) == 1, f"expected one worker span, got {len(workers)}"

    root = roots[0]
    route = routes[0]
    worker = workers[0]
    assert root.status.code == trace_pb2.Status.STATUS_CODE_UNSET
    assert route.status.code == trace_pb2.Status.STATUS_CODE_UNSET
    assert worker.status.code == trace_pb2.Status.STATUS_CODE_UNSET
    assert get_span_attribute(root, "request.outcome") == "cancelled"
    assert get_span_attribute(route, "request.outcome") == "cancelled"
    assert route.parent_span_id == root.span_id
    assert worker.parent_span_id == route.span_id
    assert any(
        event.name == "request cancellation received" for event in worker.events
    ), "worker span is missing its upstream cancellation event"


@pytest.mark.parametrize("request_plane", ["tcp"], indirect=True)
@pytest.mark.parametrize("event_plane", ["zmq"], indirect=True)
@pytest.mark.parametrize("num_system_ports", [3], indirect=True)
@pytest.mark.parametrize("cancel", [False, True], ids=["complete", "cancel"])
def test_python_routers_preserve_trace_and_worker_cancellation(
    sample_worker_with_python_routers,
    otlp_collector,
    cancel,
):
    """Cross real Python/PyO3 routers; inspect exported spans before teardown."""
    collector, _ = otlp_collector
    trace_id = "55555555555555555555555555555555"
    inbound_span_id = "6666666666666666"
    request_id = "otlp-python-router"
    with _send_chat_completions_with_headers(
        sample_worker_with_python_routers,
        headers={
            "traceparent": f"00-{trace_id}-{inbound_span_id}-01",
            "x-request-id": request_id,
        },
        max_tokens=1000 if cancel else 5,
        stream=True,
    ) as response:
        assert response.status_code == 200, response.text
        data_lines = (
            line for line in response.iter_lines() if line.startswith(b"data:")
        )
        for line in data_lines:
            assert line != b"data: [DONE]", "stream finished without a generated token"
            chunk = json.loads(line.removeprefix(b"data:"))
            if any(
                choice.get("delta", {}).get("content") for choice in chunk["choices"]
            ):
                break
        else:
            pytest.fail("no generated token before cancellation")
        if not cancel:
            assert b"data: [DONE]" in list(data_lines), "stream did not finish"

    # Natural completion takes ~50s in the cancellation case. Requiring the
    # worker's exported span within 20s, while all services are still alive,
    # excludes natural completion and teardown-induced cancellation.
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        spans = collector.spans_for_trace_id(trace_id)
        roots = [span for span in spans if span.name == "http-request"]
        kv_routes = [span for span in spans if span.name == "kv_router.route_request"]
        if (
            sum(span.name == "router.route_request" for span in spans) == 2
            and len(kv_routes) == 1
            and sum(span.name == "handle_payload" for span in spans) == 3
            and len(roots) == 1
            and has_complete_span_chain(
                spans, span_id=kv_routes[0].span_id, ancestor_id=roots[0].span_id
            )
        ):
            break
        time.sleep(0.2)

    routes = [span for span in spans if span.name == "router.route_request"]
    kv_routes = [span for span in spans if span.name == "kv_router.route_request"]
    handlers = [span for span in spans if span.name == "handle_payload"]
    assert len(roots) == 1, f"expected one HTTP span, got {len(roots)}"
    assert len(routes) == 2, f"expected frontend/global route spans, got {len(routes)}"
    assert len(kv_routes) == 1, "missing downstream KV route span"
    assert (
        len(handlers) == 3
    ), f"expected global/local/worker handler spans, got {handlers}"
    root = roots[0]
    assert root.parent_span_id == bytes.fromhex(inbound_span_id)

    route = kv_routes[0]
    assert has_complete_span_chain(
        spans, span_id=route.span_id, ancestor_id=root.span_id
    ), "KV route is not a descendant of the inbound HTTP span"

    assert route.kind == trace_pb2.Span.SPAN_KIND_CLIENT
    workers = [span for span in handlers if span.parent_span_id == route.span_id]
    assert len(workers) == 1, "worker is not a child of the Python route"
    worker = workers[0]
    outcome = "cancelled" if cancel else "success"
    assert get_span_attribute(root, "request.outcome") == outcome
    assert get_span_attribute(route, "request.outcome") == outcome
    for span in [*routes, route, *handlers]:
        assert get_span_attribute(span, "request_id") == get_span_attribute(
            root, "request_id"
        ), f"{span.name} did not preserve the inbound request ID"
    if cancel:
        assert any(
            event.name == "request cancellation received" for event in worker.events
        ), "cancellation did not reach the downstream worker through Python routers"

    dispatches = [
        span
        for span in spans
        if span.name == "client_request"
        and get_span_attribute(span, "operation") == "kv_router.generate_from_request"
    ]
    assert len(dispatches) == 1, "missing real PyO3 KvRouter dispatch span"
    dispatch = dispatches[0]
    assert route.parent_span_id == dispatch.span_id
    assert get_span_attribute(dispatch, "request_id") == get_span_attribute(
        root, "request_id"
    )
    assert get_span_attribute(dispatch, "x_request_id") == request_id


def test_unsampled_traceparent_does_not_export_spans_over_otlp(
    request,
    runtime_services_dynamic_ports,
    dynamo_dynamic_ports,
    predownload_tokenizers,
    otlp_collector,
):
    collector, otlp_port = otlp_collector
    trace_id = "11111111111111111111111111111111"
    traceparent = f"00-{trace_id}-2222222222222222-00"

    otel_env = {
        "OTEL_EXPORT_ENABLED": "1",
        "DYN_LOGGING_JSONL": "1",
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": f"http://127.0.0.1:{otlp_port}",
        "OTEL_SERVICE_NAME": "dynamo-unified-worker-unsampled-test",
    }

    ports = dynamo_dynamic_ports
    frontend_port = ports.frontend_port
    system_port = ports.system_ports[0]

    with DynamoFrontendProcess(
        request,
        frontend_port=frontend_port,
        extra_env=otel_env,
        terminate_all_matching_process_names=False,
    ):
        with SampleUnifiedWorkerProcess(
            request,
            frontend_port=frontend_port,
            system_port=system_port,
            model_name=TEST_MODEL,
            component="sample",
            disaggregation_mode="agg",
            extra_env=otel_env,
            worker_id="sample-agg-otlp-unsampled",
        ):
            wait_for_http_completions_ready(
                frontend_port=frontend_port, model=TEST_MODEL
            )
            collector.clear()

            resp = _send_chat_completions_with_headers(
                frontend_port,
                headers={"traceparent": traceparent},
                model=TEST_MODEL,
                max_tokens=5,
            )
            assert (
                resp.status_code == 200
            ), f"curl failed: {resp.status_code} {resp.text!r}"

            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                if collector.spans_for_trace_id(trace_id):
                    break
                time.sleep(0.5)

    spans = collector.spans_for_trace_id(trace_id)
    assert not spans, (
        "unsampled traceparent exported spans: " f"{[span.name for span in spans]}"
    )


@pytest.mark.parametrize(
    ("sampler_arg", "request_count", "expected_min", "expected_max"),
    [
        ("0", 20, 0, 0),
        ("0.1", 200, 5, 45),
        ("1", 20, 20, None),
    ],
    ids=["ratio-0", "ratio-0.1", "ratio-1"],
)
def test_traceidratio_sampler_controls_otlp_exports(
    request,
    runtime_services_dynamic_ports,
    dynamo_dynamic_ports,
    predownload_tokenizers,
    otlp_collector,
    sampler_arg,
    request_count,
    expected_min,
    expected_max,
):
    collector, otlp_port = otlp_collector

    otel_env = {
        "OTEL_EXPORT_ENABLED": "1",
        "DYN_LOGGING_JSONL": "1",
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": f"http://127.0.0.1:{otlp_port}",
        "OTEL_SERVICE_NAME": f"dynamo-unified-worker-sampler-{sampler_arg}",
        "OTEL_TRACES_SAMPLER": "parentbased_traceidratio",
        "OTEL_TRACES_SAMPLER_ARG": sampler_arg,
        "OTEL_BSP_SCHEDULE_DELAY": "1000",
    }

    ports = dynamo_dynamic_ports
    frontend_port = ports.frontend_port
    system_port = ports.system_ports[0]

    with DynamoFrontendProcess(
        request,
        frontend_port=frontend_port,
        extra_env=otel_env,
        terminate_all_matching_process_names=False,
    ):
        with SampleUnifiedWorkerProcess(
            request,
            frontend_port=frontend_port,
            system_port=system_port,
            model_name=TEST_MODEL,
            component="sample",
            disaggregation_mode="agg",
            extra_env=otel_env,
            worker_id=f"sample-agg-otlp-sampler-{sampler_arg}",
        ):
            wait_for_http_completions_ready(
                frontend_port=frontend_port, model=TEST_MODEL
            )
            collector.clear()

            for _ in range(request_count):
                resp = _send_chat_completions(
                    frontend_port, model=TEST_MODEL, max_tokens=1
                )
                assert (
                    resp.status_code == 200
                ), f"curl failed: {resp.status_code} {resp.text!r}"

            count = wait_for_engine_generate_count(
                collector,
                min_count=expected_min if expected_max is None else expected_max + 1,
            )

    assert count >= expected_min
    if expected_max is not None:
        assert count <= expected_max


@pytest.mark.parametrize("num_system_ports", [2], indirect=True)
def test_disagg_decode_span_links_to_prefill_span(
    request,
    runtime_services_dynamic_ports,
    dynamo_dynamic_ports,
    predownload_tokenizers,
    otlp_collector,
):
    """Disaggregated mode: the decode-side `engine.generate` span must
    carry an OTel Link pointing at the prefill-side span. This regression-
    tests the typed `worker_trace_link` round-trip:
        prefill EngineAdapter writes `chunk.worker_trace_link`
        → PrefillRouter copies it onto `PreprocessedRequest.migration_link`
        → decode EngineAdapter reads it and calls `add_link(...)`.
    """
    collector, otlp_port = otlp_collector

    otel_env = {
        "OTEL_EXPORT_ENABLED": "1",
        "DYN_LOGGING_JSONL": "1",
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": f"http://127.0.0.1:{otlp_port}",
        "OTEL_SERVICE_NAME": "dynamo-unified-disagg-test",
    }

    ports = dynamo_dynamic_ports
    frontend_port = ports.frontend_port
    prefill_system_port, decode_system_port = (
        ports.system_ports[0],
        ports.system_ports[1],
    )

    with DynamoFrontendProcess(
        request,
        frontend_port=frontend_port,
        extra_env=otel_env,
        terminate_all_matching_process_names=False,
    ):
        with SampleUnifiedWorkerProcess(
            request,
            frontend_port=frontend_port,
            system_port=prefill_system_port,
            model_name=TEST_MODEL,
            component="sample-prefill",
            disaggregation_mode="prefill",
            extra_env=otel_env,
            worker_id="sample-prefill",
            wait_for_frontend_model=False,
        ):
            with SampleUnifiedWorkerProcess(
                request,
                frontend_port=frontend_port,
                system_port=decode_system_port,
                model_name=TEST_MODEL,
                component="sample-decode",
                disaggregation_mode="decode",
                extra_env=otel_env,
                worker_id="sample-decode",
            ):
                wait_for_http_completions_ready(
                    frontend_port=frontend_port, model=TEST_MODEL
                )

                resp = _send_chat_completions(
                    frontend_port, model=TEST_MODEL, max_tokens=5
                )
                assert (
                    resp.status_code == 200
                ), f"curl failed: {resp.status_code} {resp.text!r}"

                # Wait for prefill/decode engine.generate AND at least one
                # `sample.tokens` child span — the child is exported in a
                # separate batch and can lag the parent.
                deadline = time.monotonic() + 30.0
                while time.monotonic() < deadline:
                    roles = get_engine_generate_roles(collector)
                    if {"prefill", "decode"}.issubset(roles) and collector.has_span(
                        "sample.tokens"
                    ):
                        break
                    time.sleep(0.5)

    eg_spans = collector.engine_generate_spans()
    # Single curl ⇒ at most one span per role; if there were retries the
    # last would win, which is fine for this regression test.
    by_role = {get_span_attribute(s, "disagg_role"): s for s in eg_spans}
    assert (
        "prefill" in by_role
    ), f"no prefill engine.generate span; got roles {set(by_role)}"
    assert (
        "decode" in by_role
    ), f"no decode engine.generate span; got roles {set(by_role)}"

    prefill_span = by_role["prefill"]
    decode_span = by_role["decode"]

    assert decode_span.links, (
        "decode-side engine.generate span has no Links — the typed "
        "`worker_trace_link` round-trip is broken. Check EngineAdapter "
        "decode-read at lib/backends/common/src/adapter.rs."
    )
    link_span_ids = {link.span_id for link in decode_span.links}
    assert prefill_span.span_id in link_span_ids, (
        f"decode Link span_ids {[link.span_id.hex() for link in decode_span.links]} "
        f"don't include prefill span_id {prefill_span.span_id.hex()}"
    )

    # Engine-author child spans MUST nest under engine.generate, not be
    # siblings. The sample engine opens `sample.tokens` via
    # telemetry.start_span() — its parent_span_id must equal the decode
    # engine.generate span_id.
    sample_token_spans = [
        s
        for s in collector.snapshot()
        if s.name == "sample.tokens"
        and s.trace_id == decode_span.trace_id
        and s.parent_span_id == decode_span.span_id
    ]
    assert sample_token_spans, (
        "no `sample.tokens` child span nesting under decode engine.generate "
        f"(decode trace_id={decode_span.trace_id.hex()} "
        f"span_id={decode_span.span_id.hex()}). Likely causes: "
        "OTel global TracerProvider not registered "
        "(see lib/runtime/src/logging.rs), or Context.start_span hit the "
        "NoOp path (bridge not installed)."
    )
