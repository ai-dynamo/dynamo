# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for TensorRT-LLM runtime profiling controls."""

import asyncio
from threading import get_ident
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, call, create_autospec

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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "message"),
    [("start_profile", "Profiling started"), ("stop_profile", "Profiling stopped")],
)
@pytest.mark.parametrize("body", [{}, None])
async def test_profile_call_runs_off_event_loop(handler, method, message, body):
    event_loop_thread = get_ident()
    engine_call = getattr(handler.engine.llm, method)

    def check_thread():
        assert get_ident() != event_loop_thread

    engine_call.side_effect = check_thread

    assert await getattr(handler, method)(body) == {"status": "ok", "message": message}
    engine_call.assert_called_once_with()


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
async def test_profile_engine_is_uninitialized(handler, method, engine_present):
    handler.engine = TensorRTLLMEngine({}) if engine_present else None

    assert await getattr(handler, method)({}) == {
        "status": "error",
        "message": "Engine not initialized",
    }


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
@pytest.mark.parametrize(
    "publish_metrics", [False, True], ids=["no-publisher", "publisher"]
)
async def test_init_llm_worker_registers_profile_routes_before_serving(
    handler, monkeypatch, publish_metrics
):
    config = parse_args(["--model", "fake-model", "--gpus-per-node", "1"])
    config.publish_metrics = publish_metrics
    config.publish_kv_events = False
    config.publish_forward_pass_metrics = False

    runtime = Mock(spec=["endpoint", "register_engine_route"])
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
    assert runtime.register_engine_route.call_args_list == [
        call("control/start_profile", handler.start_profile),
        call("control/stop_profile", handler.stop_profile),
    ]
    assert [
        name
        for name, _, _ in runtime.mock_calls
        if name in {"register_engine_route", "endpoint().serve_endpoint"}
    ] == [
        "register_engine_route",
        "register_engine_route",
        "endpoint().serve_endpoint",
    ]
