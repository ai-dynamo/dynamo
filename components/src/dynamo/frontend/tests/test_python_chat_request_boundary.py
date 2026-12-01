# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the HTTP-to-Python chat boundary without model assets or inference.

Python-only conversion tests cannot detect Serde's arbitrary-precision numbers
becoming private marker dictionaries through ``pythonize``. Use the real Rust
HTTP frontend and PythonChatEngine, with a capturing Python engine in place of
preprocessing and generation. Memory discovery needs neither etcd nor NATS.
"""

import asyncio
import json
import time
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import aiohttp
import pytest
import pytest_asyncio

from dynamo.llm import (
    EngineType,
    EntrypointArgs,
    ModelInput,
    ModelType,
    PythonAsyncEngine,
    WorkerType,
    make_engine,
    register_model,
    run_input,
)
from dynamo.runtime import DistributedRuntime

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.integration,
    pytest.mark.gpu_0,
    pytest.mark.timeout(60),
    pytest.mark.asyncio(loop_scope="module"),
]


@dataclass
class RequestCapture:
    base_url: str
    model: str
    client: aiohttp.ClientSession
    requests: list[dict[str, Any]]
    backend_requests: list[dict[str, Any]]


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def python_chat_capture(unused_tcp_port_factory):
    """Share one runtime and event loop; restore environment at module teardown."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        for name, value in {
            "CUDA_VISIBLE_DEVICES": "",
            "NVIDIA_VISIBLE_DEVICES": "void",
            "DYN_DISCOVERY_BACKEND": "mem",
            "DYN_REQUEST_PLANE": "tcp",
            "DYN_EVENT_PLANE": "zmq",
            "DYN_HEALTH_CHECK_ENABLED": "false",
            "DYN_SYSTEM_PORT": "0",
            "HF_HUB_OFFLINE": "1",
        }.items():
            monkeypatch.setenv(name, value)

        loop = asyncio.get_running_loop()
        runtime = DistributedRuntime(loop, "mem", "tcp", event_plane="zmq")
        namespace = f"python-chat-boundary-{uuid4().hex}"
        model = "python-chat-boundary"
        endpoint = runtime.endpoint(f"{namespace}.backend.generate")
        captured = []
        backend_requests = []
        tasks = []

        async def forbidden_backend(request, context):
            backend_requests.append(request)
            raise AssertionError("The boundary test must not generate model tokens")
            yield {}  # Keep the backend contract an async generator.

        async def capture_chat(request, context=None):
            captured.append(request)
            yield {
                "id": f"chatcmpl-{uuid4().hex}",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "cpu"},
                        "finish_reason": "stop",
                    }
                ],
            }

        async def chat_factory(instance_id, model_config, routed_engine):
            return PythonAsyncEngine(capture_chat, loop)

        try:
            tasks.append(
                asyncio.ensure_future(endpoint.serve_endpoint(forbidden_backend))
            )
            await register_model(
                ModelInput.Tokens,
                ModelType.Chat,
                endpoint,
                "__no_model_assets__",
                model_name=model,
                worker_type=WorkerType.Aggregated,
                skip_model_assets=True,
            )
            http_port = unused_tcp_port_factory()
            args = EntrypointArgs(
                EngineType.Dynamic,
                model_name=model,
                namespace=namespace,
                http_host="127.0.0.1",
                http_port=http_port,
                http_metrics_port=unused_tcp_port_factory(),
                chat_engine_factory=chat_factory,
            )
            engine = await make_engine(runtime, args)
            server_task = asyncio.ensure_future(run_input(runtime, "http", engine))
            tasks.append(server_task)
            base_url = f"http://127.0.0.1:{http_port}"
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=10)
            ) as client:
                # Registration/listener startup is asynchronous. Only readiness is
                # polled; the four boundary requests below each run exactly once.
                async with asyncio.timeout(30):
                    while True:
                        if server_task.done():
                            await server_task
                            pytest.fail(
                                "The HTTP frontend exited before becoming ready"
                            )
                        try:
                            async with client.get(f"{base_url}/v1/models") as response:
                                models = await response.json()
                                if response.status == 200 and any(
                                    row["id"] == model for row in models["data"]
                                ):
                                    break
                        except aiohttp.ClientConnectorError:
                            # The server has not bound its loopback listener yet.
                            await asyncio.sleep(0.01)
                            continue
                        await asyncio.sleep(0.01)
                yield RequestCapture(
                    base_url, model, client, captured, backend_requests
                )
        finally:
            runtime.shutdown()
            for task in tasks:
                task.cancel()
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for result in results:
                if isinstance(result, BaseException) and not isinstance(
                    result, asyncio.CancelledError
                ):
                    raise result


def _numeric_schema():
    return {
        "type": "object",
        "properties": {
            "value": {
                "type": "integer",
                "const": 42,
                "minimum": 0,
                "maximum": 9007199254740993,
            },
            "fraction": {"type": "number", "const": 0.125},
            # This is genuine user JSON, not an encoded numeric value. A fix
            # that recursively unwraps marker-looking maps would corrupt it.
            "literal": {
                "const": {"kind": "literal", "$serde_json::private::Number": "10"}
            },
        },
        "additionalProperties": False,
    }


async def _capture_request(server, responses_api, stream, schema):
    body = {
        "model": server.model,
        "temperature": 0.001,
        "stream": stream,
        "chat_template_kwargs": {"max_thinking_tokens": 64},
    }
    function = {"name": "probe", "parameters": schema}
    if responses_api:
        path = "/v1/responses"
        body.update(
            input="CPU boundary only",
            max_output_tokens=8,
            tools=[{"type": "function", **function}],
        )
    else:
        path = "/v1/chat/completions"
        body.update(
            messages=[{"role": "user", "content": "CPU boundary only"}],
            max_tokens=8,
            tools=[{"type": "function", "function": function}],
        )
    case = f"{path} stream={stream}"
    previous_count = len(server.requests)
    async with server.client.post(f"{server.base_url}{path}", json=body) as response:
        response_text = await response.text()
        assert response.status == 200, (case, response_text)
        if stream:
            assert response.content_type == "text/event-stream", case
            assert "cpu" in response_text, (case, response_text)
        else:
            assert not json.loads(response_text).get("error"), (case, response_text)

    assert len(server.requests) == previous_count + 1, case
    assert server.backend_requests == [], case
    return server.requests[-1]


def _assert_numeric_fields(captured):
    schema = captured["tools"][0]["function"]["parameters"]
    value = schema["properties"]["value"]
    assert value["const"] == 42
    assert value["minimum"] == 0
    assert value["maximum"] == 9007199254740993
    assert all(type(value[key]) is int for key in ("const", "minimum", "maximum"))
    fraction = schema["properties"]["fraction"]["const"]
    assert fraction == 0.125
    assert type(fraction) is float
    assert captured["temperature"] == pytest.approx(0.001, abs=1e-9)
    assert type(captured["temperature"]) is float
    template_args = captured["chat_template_args"]
    assert template_args["max_thinking_tokens"] == 64
    assert type(template_args["max_thinking_tokens"]) is int


@pytest.mark.parametrize(
    "responses_api,stream",
    [(False, False), (False, True), (True, False), (True, True)],
    ids=["chat-unary", "chat-sse", "responses-unary", "responses-sse"],
)
async def test_python_chat_boundary_preserves_numeric_and_opaque_json(
    python_chat_capture, responses_api, stream
):
    """Each HTTP route independently gates numeric and opaque-object delivery."""
    schema = _numeric_schema()
    captured = await _capture_request(
        python_chat_capture, responses_api, stream, schema
    )
    _assert_numeric_fields(captured)
    assert captured["tools"][0]["function"]["parameters"] == schema


class _KnownReservedMarkerCollapse(AssertionError):
    """Only the observed pre-existing HTTP reserved-key collapse is expected."""


@pytest.mark.xfail(
    strict=True,
    raises=_KnownReservedMarkerCollapse,
    reason=(
        "Pre-existing HTTP serde_json/arbitrary_precision Value deserialization "
        "treats a reserved first $serde_json::private::Number key as a number"
    ),
)
async def test_python_chat_boundary_preserves_single_reserved_marker_object(
    python_chat_capture,
):
    """Keep the desired object contract visible independently of numeric gates.

    The actual new-core HTTP capture returns integer10 for this singleton map.
    Before the fix, pythonize could re-emit that Number as the same-looking map;
    the old Python capture therefore did not prove input-object preservation.
    Do not normalize marker maps: a future HTTP fix should turn this into XPASS.
    """
    schema = _numeric_schema()
    expected = {"$serde_json::private::Number": "10"}
    schema["properties"]["literal"]["const"] = expected
    captured = await _capture_request(python_chat_capture, False, False, schema)
    # HTTP/API failures and ordinary numeric regressions are real failures,
    # never hidden by the narrowly typed expected-failure marker below.
    _assert_numeric_fields(captured)
    actual = captured["tools"][0]["function"]["parameters"]["properties"]["literal"][
        "const"
    ]
    if type(actual) is int and actual == 10:
        raise _KnownReservedMarkerCollapse(
            f"HTTP Value input collapsed desired object {expected!r} to {actual!r}"
        )
    assert actual == expected
