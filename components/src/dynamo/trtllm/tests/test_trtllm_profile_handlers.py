# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for TensorRT-LLM runtime profiling controls."""

import asyncio
from threading import get_ident
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, create_autospec

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip(
        "Skipping: CUDA not available (tensorrt_llm import requires GPU).",
        allow_module_level=True,
    )
from dynamo.trtllm import metrics
from dynamo.trtllm.args import parse_args
from dynamo.trtllm.engine import TensorRTLLMEngine
from dynamo.trtllm.request_handlers import handler_base
from dynamo.trtllm.request_handlers.handler_base import HandlerBase
from dynamo.trtllm.workers import llm_worker

pytestmark = [
    pytest.mark.unit,
    pytest.mark.trtllm,
    pytest.mark.pre_merge,
    pytest.mark.gpu_1,
    pytest.mark.core,
]

# Importing TensorRT-LLM requires CUDA. These mocked tests run in the
# sequential single-GPU stage and do not initialize a model.


class _ConcreteHandler(HandlerBase):
    async def generate(self, request, context):
        yield {}


@pytest.fixture
def handler():
    handler = _ConcreteHandler.__new__(_ConcreteHandler)
    handler.engine = SimpleNamespace(
        llm=SimpleNamespace(start_profile=Mock(), stop_profile=Mock())
    )
    return handler


@pytest.fixture
def profile_routes(handler):
    runtime = Mock(spec=["register_engine_http_handler", "system_status_server_url"])
    runtime.system_status_server_url.return_value = "http://localhost:9090"
    llm_worker._register_profile_routes(runtime, handler)
    return {
        route: callback
        for (route, callback), _ in runtime.register_engine_http_handler.call_args_list
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["start_profile", "stop_profile"])
@pytest.mark.parametrize("body", [{}, None])
async def test_profile_call_runs_off_event_loop(handler, method, body):
    event_loop_thread = get_ident()
    engine_call = getattr(handler.engine.llm, method)

    def check_thread():
        assert get_ident() != event_loop_thread

    engine_call.side_effect = check_thread

    assert (await getattr(handler, method)(body))["status"] == "ok"
    engine_call.assert_called_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("confirms_completion", "message"),
    [(False, "Profiling stop requested"), (True, "Profiling stopped")],
)
async def test_stop_profile_reports_backend_guarantee(
    handler, monkeypatch, confirms_completion, message
):
    request_module = SimpleNamespace()
    if confirms_completion:
        request_module.PROFILE_STOP_TIMEOUT = "Stop timeout"
    monkeypatch.setattr(handler_base, "trtllm_request", request_module)

    assert await handler.stop_profile(None) == {"status": "ok", "message": message}
    handler.engine.llm.stop_profile.assert_called_once_with()


@pytest.mark.asyncio
async def test_start_profile_forwards_all_parameters(handler, tmp_path):
    body = {
        "output_dir": str(tmp_path),
        "num_steps": 1,
        "start_step": 0,
        "activities": ["cpu", "GPU", "CUDA", "cuda_profiler"],
        "with_stack": True,
        "record_shapes": True,
        "profile_memory": False,
        "profile_prefix": "é" * 100,
    }

    assert await handler.start_profile(body) == {
        "status": "ok",
        "message": "Profiling started",
    }
    handler.engine.llm.start_profile.assert_called_once_with(**body)


@pytest.mark.asyncio
async def test_start_profile_accepts_nullable_parameters(handler):
    body = dict(output_dir=None, num_steps=None, activities=None, profile_prefix=None)

    assert (await handler.start_profile(body))["status"] == "ok"
    handler.engine.llm.start_profile.assert_called_once_with(**body)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("output_dir", ""),
        ("output_dir", 1),
        ("output_dir", "path\0suffix"),
        ("num_steps", 0),
        ("num_steps", -1),
        ("num_steps", True),
        ("num_steps", 1.5),
        ("start_step", -1),
        ("start_step", False),
        ("start_step", None),
        ("start_step", "1"),
        ("activities", []),
        ("activities", "CPU"),
        ("activities", 1),
        ("activities", ["UNKNOWN"]),
        ("activities", ["XPU"]),
        ("activities", ["CPU", 1]),
        ("with_stack", "true"),
        ("record_shapes", 1),
        ("profile_memory", None),
        ("profile_prefix", ""),
        ("profile_prefix", 1),
        ("profile_prefix", "../escape"),
        ("profile_prefix", "sub/trace"),
        ("profile_prefix", "sub\\trace"),
        ("profile_prefix", "trace..json"),
        ("profile_prefix", "trace\0"),
        ("profile_prefix", "é" * 101),
    ],
)
async def test_start_profile_rejects_invalid_parameter_values(handler, name, value):
    result = await handler.start_profile({name: value})

    assert result["status"] == "error"
    assert name in result["message"]
    handler.engine.llm.start_profile.assert_not_called()


@pytest.mark.asyncio
async def test_start_profile_rejects_unknown_parameters(handler):
    result = await handler.start_profile({"typo": True, "extra": 1})

    assert result == {
        "status": "error",
        "message": "Unsupported profiling parameter(s): extra, typo",
    }
    handler.engine.llm.start_profile.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["start_profile", "stop_profile"])
@pytest.mark.parametrize("body", [[], "invalid", False])
async def test_profile_rejects_non_object_body(handler, method, body):
    result = await getattr(handler, method)(body)

    assert result == {"status": "error", "message": "Expected a JSON object"}
    getattr(handler.engine.llm, method).assert_not_called()


@pytest.fixture
def older_start_profile(handler):
    def start_profile(output_dir=None, num_steps=None, start_step=0, activities=None):
        pass

    handler.engine.llm.start_profile = create_autospec(start_profile)
    return handler.engine.llm.start_profile


@pytest.mark.asyncio
async def test_start_profile_with_older_signature(
    handler, older_start_profile, tmp_path
):
    result = await handler.start_profile({"output_dir": str(tmp_path), "num_steps": 5})

    assert result == {"status": "ok", "message": "Profiling started"}
    older_start_profile.assert_called_once_with(output_dir=str(tmp_path), num_steps=5)
    older_start_profile.reset_mock()

    result = await handler.start_profile({"with_stack": False})

    assert result["status"] == "error"
    assert "installed TensorRT-LLM version" in result["message"]
    assert "with_stack" in result["message"]
    older_start_profile.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("activities", [["MEM"], ["CPU", "MEM"], ["CPU", "mem"]])
async def test_start_profile_rejects_mem_with_older_signature(
    handler, older_start_profile, activities
):
    assert await handler.start_profile({"activities": activities}) == {
        "status": "error",
        "message": (
            "Unsupported profiling activity in the installed TensorRT-LLM version: MEM"
        ),
    }
    older_start_profile.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("opaque", [False, True], ids=["kwargs-wrapper", "opaque"])
async def test_start_profile_rejects_mem_without_explicit_capability(handler, opaque):
    engine_start = handler.engine.llm.start_profile

    def wrapped_start_profile(**kwargs):
        engine_start(**kwargs)

    if opaque:
        wrapped_start_profile.__signature__ = object()  # type: ignore[attr-defined]
    handler.engine.llm.start_profile = wrapped_start_profile

    assert await handler.start_profile({"activities": ["MEM"]}) == {
        "status": "error",
        "message": (
            "Unsupported profiling activity in the installed TensorRT-LLM version: MEM"
        ),
    }
    engine_start.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("activities", [["MEM"], ["CPU", "MEM"]])
async def test_start_profile_accepts_mem_with_newer_signature(handler, activities):
    def start_profile(
        output_dir=None,
        num_steps=None,
        start_step=0,
        activities=None,
        with_stack=False,
        record_shapes=False,
        profile_memory=False,
        profile_prefix=None,
    ):
        pass

    handler.engine.llm.start_profile = create_autospec(start_profile)

    assert await handler.start_profile({"activities": activities}) == {
        "status": "ok",
        "message": "Profiling started",
    }
    handler.engine.llm.start_profile.assert_called_once_with(activities=activities)


@pytest.mark.asyncio
@pytest.mark.parametrize("signature_error", [TypeError, ValueError])
async def test_start_profile_without_signature_metadata(
    handler, monkeypatch, signature_error
):
    signature = Mock(side_effect=signature_error("No signature metadata"))
    monkeypatch.setattr(handler_base, "inspect", SimpleNamespace(signature=signature))
    body = {"num_steps": 2, "activities": ["CPU"]}

    assert (await handler.start_profile(body))["status"] == "ok"
    signature.assert_called_once_with(handler.engine.llm.start_profile)
    handler.engine.llm.start_profile.assert_called_once_with(**body)


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["start_profile", "stop_profile"])
async def test_profile_method_is_unavailable(handler, method):
    delattr(handler.engine.llm, method)

    result = await getattr(handler, method)({})

    assert result["status"] == "error"
    assert method in result["message"]
    assert "installed TensorRT-LLM version" in result["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["start_profile", "stop_profile"])
@pytest.mark.parametrize("engine_present", [False, True])
async def test_profile_engine_is_uninitialized(
    handler, profile_routes, method, engine_present
):
    handler.engine = TensorRTLLMEngine({}) if engine_present else None

    response = await profile_routes[f"control/{method}"](
        {"method": "POST", "path": "", "body": {}}
    )

    assert response == {
        "status": 503,
        "body": {"status": "error", "message": "Engine not initialized"},
    }
    assert await getattr(handler, method)({}) == response["body"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "message"),
    [
        ("start_profile", "Profiling already in progress"),
        ("stop_profile", "Trace flush failed"),
    ],
)
async def test_profile_engine_exception(handler, method, message):
    getattr(handler.engine.llm, method).side_effect = RuntimeError(message)

    assert await getattr(handler, method)({}) == {"status": "error", "message": message}


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["start_profile", "stop_profile"])
@pytest.mark.parametrize(
    "method", ["GET", "HEAD", "OPTIONS", "PUT", "DELETE", "post", "PoSt"]
)
async def test_profile_routes_require_post(handler, profile_routes, action, method):
    response = await profile_routes[f"control/{action}"](
        {"method": method, "path": "", "body": {}}
    )

    assert response == {
        "status": 405,
        "body": {"status": "error", "message": "Method not allowed; use POST"},
    }
    getattr(handler.engine.llm, action).assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["start_profile", "stop_profile"])
async def test_profile_routes_reject_subpaths(handler, profile_routes, action):
    response = await profile_routes[f"control/{action}"](
        {"method": "POST", "path": "extra", "body": {}}
    )

    assert response == {
        "status": 404,
        "body": {"status": "error", "message": "Route not found"},
    }
    getattr(handler.engine.llm, action).assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["start_profile", "stop_profile"])
@pytest.mark.parametrize(
    ("executor", "error_message"),
    [
        (
            SimpleNamespace(
                request_queue=object(),
                _profile_control_executor=object(),
                _request_sender=None,
            ),
            "Runtime profiling on the TensorRT-LLM IPC proxy requires a single-owner "
            "request sender. Launch the worker with TRTLLM_PROXY_BATCH_REQUESTS=1 "
            "or use an RPC orchestrator.",
        ),
        (
            SimpleNamespace(
                request_queue=object(),
                _profile_control_executor=None,
                _request_sender=object(),
            ),
            "Runtime profiling is unavailable on this attached TensorRT-LLM IPC proxy.",
        ),
        (
            SimpleNamespace(
                request_queue=object(),
                _profile_control_executor=object(),
                _request_sender=object(),
            ),
            None,
        ),
        (SimpleNamespace(_profile_control_executor=object()), None),
    ],
    ids=["ipc-without-sender", "attached-ipc", "ipc-with-sender", "non-ipc"],
)
async def test_profile_routes_require_safe_ipc_sender(
    handler, profile_routes, action, executor, error_message
):
    handler.engine.llm._executor = executor
    engine_call = getattr(handler.engine.llm, action)
    response = await profile_routes[f"control/{action}"](
        {"method": "POST", "path": "", "body": {}}
    )

    if error_message is not None:
        assert response == {
            "status": 503,
            "body": {"status": "error", "message": error_message},
        }
        assert await getattr(handler, action)({}) == response["body"]
        engine_call.assert_not_called()
    else:
        assert response["status"] == 200
        assert response["body"]["status"] == "ok"
        engine_call.assert_called_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["start_profile", "stop_profile"])
@pytest.mark.parametrize("overrides_profile", [False, True])
async def test_profile_routes_require_executor_implementation(
    handler, profile_routes, monkeypatch, action, overrides_profile
):
    class GenerationExecutor:
        def start_profile(self):
            pass

        def stop_profile(self):
            pass

    class LegacyRayExecutor(GenerationExecutor):
        pass

    class RayExecutor(GenerationExecutor):
        def start_profile(self):
            pass

        def stop_profile(self):
            pass

    monkeypatch.setattr(handler_base, "GenerationExecutor", GenerationExecutor)
    executor_type = RayExecutor if overrides_profile else LegacyRayExecutor
    handler.engine.llm._executor = executor_type()
    engine_call = getattr(handler.engine.llm, action)

    response = await profile_routes[f"control/{action}"](
        {"method": "POST", "path": "", "body": {}}
    )

    if overrides_profile:
        assert response["status"] == 200
        assert response["body"]["status"] == "ok"
        engine_call.assert_called_once_with()
    else:
        assert response == {
            "status": 503,
            "body": {
                "status": "error",
                "message": (
                    "Runtime profiling is not supported on LegacyRayExecutor "
                    "in the installed TensorRT-LLM version"
                ),
            },
        }
        engine_call.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "body", "error", "status"),
    [
        ("start_profile", {"num_steps": 5}, None, 200),
        ("start_profile", {"num_steps": 0}, None, 400),
        ("start_profile", {"unsupported": True}, None, 400),
        ("start_profile", [], None, 400),
        ("stop_profile", [], None, 400),
        ("stop_profile", {"unsupported": True}, None, 400),
        (
            "start_profile",
            {},
            RuntimeError("Profiling is already in progress (or a pending start)"),
            409,
        ),
        ("stop_profile", {}, TimeoutError("Stop timed out"), 504),
        ("stop_profile", {}, RuntimeError("Confirmed backend stop timeout"), 504),
        ("stop_profile", {}, RuntimeError("Trace flush failed"), 500),
        ("start_profile", {}, TimeoutError("Start timed out"), 500),
    ],
)
async def test_profile_routes_map_post_status(
    handler, profile_routes, monkeypatch, action, body, error, status
):
    monkeypatch.setattr(
        handler_base,
        "trtllm_request",
        SimpleNamespace(PROFILE_STOP_TIMEOUT="Confirmed backend stop timeout"),
    )
    engine_call = getattr(handler.engine.llm, action)
    engine_call.side_effect = error
    response = await profile_routes[f"control/{action}"](
        {"method": "POST", "path": "", "body": body}
    )

    assert response["status"] == status
    assert response["body"]["status"] == ("ok" if status == 200 else "error")
    if status == 200:
        engine_call.assert_called_once_with(**body)
    elif error is None:
        engine_call.assert_not_called()
    else:
        assert response["body"]["message"] == str(error)
        engine_call.assert_called_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "cause", "status"),
    [
        ("start_profile", RuntimeError("Profiling is already in progress"), 409),
        ("stop_profile", TimeoutError("Stop timed out"), 504),
        ("stop_profile", ValueError("Trace export failed"), 500),
    ],
)
async def test_profile_routes_map_rpc_errors(
    handler, profile_routes, action, cause, status
):
    if handler_base.RPCError is None:
        pytest.skip("TensorRT-LLM RPC error types are unavailable")
    getattr(handler.engine.llm, action).side_effect = handler_base.RPCError(
        "Wrapped worker error", cause=cause
    )

    response = await profile_routes[f"control/{action}"](
        {"method": "POST", "path": "", "body": {}}
    )

    assert response == {
        "status": status,
        "body": {"status": "error", "message": str(cause)},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["start_profile", "stop_profile"])
@pytest.mark.parametrize("unavailable", ["engine", "api"])
async def test_profile_routes_return_503_when_unavailable(
    handler, profile_routes, action, unavailable
):
    if unavailable == "engine":
        handler.engine = None
    else:
        delattr(handler.engine.llm, action)

    response = await profile_routes[f"control/{action}"](
        {"method": "POST", "path": "", "body": {}}
    )
    assert response == {"status": 503, "body": await getattr(handler, action)({})}
    assert response["body"]["status"] == "error"


@pytest.mark.asyncio
@pytest.mark.parametrize("system_url", [None, "http://localhost:9090"])
@pytest.mark.parametrize(
    "publish_metrics", [False, True], ids=["no-publisher", "publisher"]
)
async def test_init_llm_worker_registers_profile_routes_before_serving(
    handler, monkeypatch, publish_metrics, system_url
):
    config = parse_args(["--model", "fake-model", "--gpus-per-node", "1"])
    config.publish_metrics = publish_metrics
    config.publish_kv_events = False
    config.publish_forward_pass_metrics = False

    runtime = Mock(
        spec=[
            "endpoint",
            "register_engine_route",
            "register_engine_http_handler",
            "system_status_server_url",
        ]
    )
    runtime.system_status_server_url.return_value = system_url
    endpoint = runtime.endpoint.return_value
    endpoint.connection_id.return_value = 1
    endpoint.first_token_source = AsyncMock()
    endpoint.serve_endpoint = AsyncMock()

    engine_context = MagicMock()
    engine = Mock(spec=TensorRTLLMEngine)
    engine_context.__aenter__.return_value = engine
    engine.get_attention_dp_size.return_value = 1
    engine.get_kv_cache_capacity.return_value = None
    publisher_context = MagicMock()
    publisher = publisher_context.__aenter__.return_value
    get_publisher = Mock(return_value=publisher_context)
    handler_factory = Mock()
    handler_factory.return_value.get_request_handler.return_value = handler

    monkeypatch.setattr(llm_worker, "is_snapshot_enabled", lambda: False)
    monkeypatch.setattr(llm_worker, "tokenizer_factory", Mock(return_value=None))
    monkeypatch.setattr(llm_worker, "dump_config", Mock())
    monkeypatch.setattr(llm_worker, "LLMBackendMetrics", Mock())
    monkeypatch.setattr(llm_worker, "MetricsCollector", Mock())
    monkeypatch.setattr(metrics, "AdditionalMetricsCollector", Mock())
    monkeypatch.setattr(llm_worker, "get_llm_engine", Mock(return_value=engine_context))
    monkeypatch.setattr(llm_worker, "get_publisher", get_publisher)
    monkeypatch.setattr(llm_worker, "RequestHandlerFactory", handler_factory)
    monkeypatch.setattr(llm_worker, "register_engine_metrics_callback", Mock())
    monkeypatch.setattr(llm_worker, "register_model", AsyncMock())
    monkeypatch.setattr(llm_worker, "register_model_taint_route", Mock())

    await llm_worker.init_llm_worker(runtime, config, asyncio.Event())

    handler_config = handler_factory.return_value.get_request_handler.call_args.args[0]
    if publish_metrics:
        get_publisher.assert_called_once()
        assert handler_config.publisher is publisher
    else:
        get_publisher.assert_not_called()
        assert handler_config.publisher is None

    endpoint.serve_endpoint.assert_awaited_once()
    assert endpoint.serve_endpoint.call_args.args == (handler.generate,)
    expected_routes = (
        ["control/start_profile", "control/stop_profile"] if system_url else []
    )
    runtime.register_engine_route.assert_not_called()
    assert [
        route for (route, _), _ in runtime.register_engine_http_handler.call_args_list
    ] == expected_routes
    assert [
        name
        for name, _, _ in runtime.mock_calls
        if name in {"register_engine_http_handler", "endpoint().serve_endpoint"}
    ] == [
        *(["register_engine_http_handler"] * len(expected_routes)),
        "endpoint().serve_endpoint",
    ]
