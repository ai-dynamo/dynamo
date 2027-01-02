# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for OmniStageWorker.

No GPU, no vllm_omni — uses mock StageEngine matching AsyncOmni.generate() signature.
"""

import asyncio
import uuid
from contextlib import closing, suppress
from multiprocessing.shared_memory import SharedMemory
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml

from dynamo.vllm.tests.test_structured_output_validation import (
    native_validation_config as native_validation_config,
)

try:
    from PIL import Image
    from vllm.exceptions import VLLMValidationError
    from vllm_omni.entrypoints.async_omni import AsyncOmni

    from dynamo.llm.exceptions import InvalidArgument
    from dynamo.vllm.omni.stage_worker import (
        OmniStageWorker,
        _create_engine,
        _ensure_stage_connectors,
        _normalize_single_stage_runtime_devices,
        _prepare_connector_payload,
        _Proxy,
        _stage_config_to_dict,
        _uses_nixl_connector,
    )
    from dynamo.vllm.omni.utils import _build_sampling_params, shm_deserialize
except ImportError:
    pytest.skip("vLLM omni dependencies not available", allow_module_level=True)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.multimodal,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.profiled_vram_gib(0),
    pytest.mark.timeout(180),  # 0-GiB unit tests, floor 180s
]


class _MockEngine:
    """Satisfies StageEngine Protocol — matches AsyncOmni interface."""

    engine = None  # satisfies StageEngine.engine

    def __init__(self, output=None):
        self.abort = AsyncMock()
        self.received_prompt = None
        self.received_request_id = None
        self.received_sampling_params_list = None
        self._output = output or {"output": "mock", "finished": True}

    def generate(self, prompt, request_id="", *, sampling_params_list=None):
        self.received_prompt = prompt
        self.received_request_id = request_id
        self.received_sampling_params_list = sampling_params_list

        async def _gen():
            yield self._output

        return _gen()

    async def get_tokenizer(self):
        return None


class _ErrorEngine:
    def generate(self, prompt, request_id="", *, sampling_params_list=None):
        async def _gen():
            raise RuntimeError("engine exploded")
            yield  # make it an async generator

        return _gen()


class _MockContext:
    def __init__(self):
        self.request_id = str(uuid.uuid4())
        self.signal = asyncio.get_running_loop().create_future()
        self.stopped = False
        self.killed = False

    def stop(self, *, killed=False):
        self.stopped = not killed
        self.killed = killed
        if not self.signal.done():
            self.signal.set_result(True)

    def id(self):
        return self.request_id

    def is_stopped(self):
        return self.stopped

    def is_killed(self):
        return self.killed

    def async_killed_or_stopped(self):
        return self.signal


def _make_stage_config(**overrides):
    defaults = dict(
        stage_type="llm",
        final_output=False,
        final_output_type="text",
        engine_input_source=[],
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _make_worker(
    engine=None, stage_config=None, connectors=None, stage_id=0, output_modalities=None
):
    return OmniStageWorker(
        engine=engine or _MockEngine(),
        stage_config=stage_config or _make_stage_config(),
        connectors=connectors or {},
        stage_id=stage_id,
        output_modalities=output_modalities,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("routed", [False, True], ids=["direct", "stage0"])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("enum_values", [("ok",), ()], ids=["valid", "invalid"])
async def test_json_schema_without_supported_stage_rejected_before_engine_dispatch(
    routed, streaming, enum_values
):
    engine = _MockEngine()
    worker = _make_worker(engine=engine)
    request = {
        "messages": [{"role": "user", "content": "Respond with JSON"}],
        "stream": streaming,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": {"type": "string", "enum": list(enum_values)},
            },
        },
    }
    if routed:
        request["request_id"] = "json-schema-request"

    with pytest.raises(InvalidArgument) as caught:
        _ = [chunk async for chunk in worker.generate(request, _MockContext())]

    assert str(caught.value) == (
        "response_format.type=json_schema is not supported by this "
        "Dynamo vLLM-Omni configuration"
    )
    assert engine.received_prompt is None
    assert engine.received_request_id is None


def _json_schema_request(*, valid=True, streaming=False, routed=True):
    request = {
        "messages": [{"role": "user", "content": "Respond with JSON"}],
        "stream": streaming,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": {
                    "type": "object",
                    "properties": {
                        "value": {"type": "string", "enum": ["ok"] if valid else []}
                    },
                    "required": ["value"],
                    "additionalProperties": False,
                },
            },
        },
    }
    if routed:
        request["request_id"] = "json-schema-request"
    return request


def _schema_stage_config(**overrides):
    fields = dict(
        stage_id=0,
        stage_type="llm",
        is_comprehension=True,
        final_output=True,
        final_output_type="text",
    )
    fields.update(overrides)
    return _make_stage_config(**fields)


@pytest.mark.asyncio
@pytest.mark.parametrize("routed", [False, True], ids=["direct", "stage0"])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("valid", [False, True], ids=["invalid", "valid"])
async def test_json_schema_native_validation_without_sampling_defaults(
    native_validation_config, routed, streaming, valid
):
    from vllm.config import StructuredOutputsConfig
    from vllm.sampling_params import StructuredOutputsParams

    model, tokenizer = native_validation_config
    received = []
    engine = _MockEngine()
    original_generate = engine.generate

    def generate(prompt, *, request_id, sampling_params_list):
        async def stream():
            params = sampling_params_list[0]
            received.append(params)
            params.verify(
                model, None, StructuredOutputsConfig(backend="xgrammar"), tokenizer
            )
            async for chunk in original_generate(
                prompt, request_id=request_id, sampling_params_list=sampling_params_list
            ):
                yield chunk

        return stream()

    engine.generate = generate
    worker = _make_worker(
        engine=engine, stage_config=_schema_stage_config(), output_modalities=["text"]
    )
    request = _json_schema_request(valid=valid, streaming=streaming, routed=routed)
    response = worker.generate(request, _MockContext())
    if valid:
        chunks = [chunk async for chunk in response]
        assert len(chunks) == 1
        assert "shm_meta" in chunks[0]
        assert "sampling_params_list" not in chunks[0]
    else:
        with pytest.raises(
            InvalidArgument,
            match="^Invalid JSON schema: enum array must not be empty$",
        ):
            _ = [chunk async for chunk in response]
    assert len(received) == 1
    assert isinstance(received[0].structured_outputs, StructuredOutputsParams)
    assert (
        received[0].structured_outputs.json
        == request["response_format"]["json_schema"]["schema"]
    )


@pytest.mark.asyncio
async def test_json_schema_does_not_leak_into_next_request_or_stage(
    native_validation_config,
):
    from vllm.config import StructuredOutputsConfig

    model, tokenizer = native_validation_config
    engine = _MockEngine()
    original_generate = engine.generate

    def generate(prompt, *, request_id, sampling_params_list):
        async def stream():
            if sampling_params_list is not None:
                sampling_params_list[0].verify(
                    model, None, StructuredOutputsConfig(backend="xgrammar"), tokenizer
                )
            async for chunk in original_generate(
                prompt, request_id=request_id, sampling_params_list=sampling_params_list
            ):
                yield chunk

        return stream()

    engine.generate = generate
    connector = MagicMock()
    connector.put.return_value = (True, 0, {"name": "text-result"})
    worker = _make_worker(
        engine=engine,
        stage_config=_schema_stage_config(),
        connectors={("0", "1"): connector},
        output_modalities=["text"],
    )

    constrained = [
        chunk async for chunk in worker.generate(_json_schema_request(), _MockContext())
    ]
    first_params = engine.received_sampling_params_list[0]
    assert first_params.structured_outputs is not None
    assert "sampling_params_list" not in constrained[0]
    assert "response_format" not in constrained[0]
    assert "response_format" not in constrained[0]["original_prompt"]

    with pytest.raises(InvalidArgument, match="^Invalid JSON schema:"):
        _ = [
            chunk
            async for chunk in worker.generate(
                _json_schema_request(valid=False), _MockContext()
            )
        ]

    request = {"messages": [{"role": "user", "content": "ordinary text"}]}
    _ = [chunk async for chunk in worker.generate(request, _MockContext())]
    assert engine.received_sampling_params_list is None


@pytest.mark.asyncio
async def test_json_schema_engine_failure_propagates_without_error_chunk():
    failure = RuntimeError("private-schema-compiler-diagnostic")
    engine = _MockEngine()

    async def generate(*args, **kwargs):
        raise failure
        yield

    engine.generate = generate
    worker = _make_worker(
        engine=engine, stage_config=_schema_stage_config(), output_modalities=["text"]
    )

    with pytest.raises(RuntimeError) as caught:
        _ = [
            chunk
            async for chunk in worker.generate(_json_schema_request(), _MockContext())
        ]

    assert caught.value is failure


@pytest.mark.parametrize("killed", [False, True], ids=["stopped", "killed"])
async def test_cancelled_request_skips_preprocessing_and_generation(killed):
    context = _MockContext()
    context.stop(killed=killed)

    engine = _MockEngine()
    worker = _make_worker(engine=engine, output_modalities=["image"])
    with patch("dynamo.vllm.omni.stage_worker.parse_omni_request") as parse:
        request = {"request_id": "routed", "prompt": "a dog"}
        assert [c async for c in worker.generate(request, context)] == []

    parse.assert_not_called()
    assert engine.received_prompt is None
    engine.abort.assert_not_called()


async def test_disconnect_during_preprocessing_skips_generation():
    context = _MockContext()
    engine = _MockEngine()
    connector = MagicMock()

    async def fetch(*args, **kwargs):
        context.stop()
        return {"engine_inputs": {"prompt": "x"}}

    connector.get = fetch
    worker = _make_worker(engine=engine, stage_id=1, connectors={("0", "1"): connector})
    request = {"request_id": "routed", "stage_connector_refs": {"0": {"ref": "x"}}}
    assert [c async for c in worker.generate(request, context)] == []
    assert engine.received_prompt is None
    engine.abort.assert_not_called()


@pytest.mark.parametrize("reason", ["stop", "kill", "concurrent-drop"])
async def test_disconnect_aborts_silent_generation(reason):
    drop_stream = reason == "concurrent-drop"
    context = _MockContext()
    engine = _MockEngine()
    closed = asyncio.Event()
    aborted = asyncio.Event()

    async def generate(*args, **kwargs):
        try:
            context.stop(killed=reason == "kill")
            await asyncio.Event().wait()
            yield {}
        finally:
            closed.set()

    async def abort(request_id):
        if drop_stream:
            consumer.cancel()
            await asyncio.sleep(0)
        assert not closed.is_set()
        aborted.set()

    engine.generate = generate
    engine.abort.side_effect = abort
    connector = MagicMock()
    worker = _make_worker(engine=engine, connectors={("0", "1"): connector})
    async with asyncio.timeout(2):
        consumer = asyncio.create_task(anext(worker.generate({"prompt": "x"}, context)))
        with pytest.raises(
            asyncio.CancelledError if drop_stream else StopAsyncIteration
        ):
            await consumer

    engine.abort.assert_awaited_once_with(context.id())
    assert aborted.is_set()
    assert closed.is_set()
    connector.put.assert_not_called()


@pytest.mark.parametrize("drop_stream", [False, True], ids=["stop", "concurrent-drop"])
async def test_async_omni_cancellation_drains_one_abort(drop_stream):
    context = _MockContext()
    engine = MagicMock(spec=AsyncOmni)
    engine.abort = AsyncMock(side_effect=TimeoutError)
    drained = asyncio.Event()

    async def generate(*args, **kwargs):
        context.stop()
        try:
            await asyncio.Event().wait()
            yield {}
        except asyncio.CancelledError:
            # AsyncOmni.generate() performs its own bounded abort on cancellation.
            if drop_stream:
                consumer.cancel()
            await asyncio.sleep(0)
            drained.set()
            raise

    engine.generate = generate
    worker = _make_worker(engine=engine)
    async with asyncio.timeout(2):
        consumer = asyncio.create_task(anext(worker.generate({"prompt": "x"}, context)))
        with pytest.raises(
            asyncio.CancelledError if drop_stream else StopAsyncIteration
        ):
            await consumer

    engine.abort.assert_not_called()
    assert drained.is_set()


@pytest.mark.parametrize("destination", ["1", "router"])
async def test_disconnect_during_put_releases_unpublished_output(destination):
    context = _MockContext()
    connector = MagicMock()

    async def put(*args, **kwargs):
        context.stop(killed=True)
        return True, 0, {"ref": "x"}

    connector.put = put
    worker = _make_worker(connectors={("0", destination): connector})
    assert [c async for c in worker.generate({"prompt": "x"}, context)] == []
    connector.cleanup.assert_called_once_with(context.id())


@pytest.mark.parametrize("destination", ["1", "router"])
async def test_disconnect_during_put_releases_transfer_buffer(destination):
    context = _MockContext()
    pending = set()

    def put(source, target, request_id, data):
        pending.add((request_id, source, target))
        context.stop()
        return True, 1, {}

    async def cleanup(request_id, from_stage=None, to_stage=None):
        pending.discard((request_id, from_stage, to_stage))

    connector = SimpleNamespace(put=put, cleanup=cleanup)
    worker = _make_worker(connectors={("0", destination): connector})
    assert [c async for c in worker.generate({"prompt": "x"}, context)] == []
    assert context.is_stopped()
    assert not pending


async def test_disconnect_during_shm_write_unlinks_unpublished_output():
    context = _MockContext()
    worker = _make_worker()

    def write(payload, *, name):
        context.stop()
        return {"name": segment.name, "size": 1}

    with (
        closing(SharedMemory(create=True, size=1)) as segment,
        patch("dynamo.vllm.omni.stage_worker.shm_write_bytes", side_effect=write),
    ):
        try:
            assert [c async for c in worker.generate({"prompt": "x"}, context)] == []
            with pytest.raises(FileNotFoundError):
                SharedMemory(name=segment.name).close()
        finally:
            with suppress(FileNotFoundError):
                segment.unlink()


async def test_direct_input_path():
    """Stage 0 direct path: engine receives the full request dict as prompt."""
    engine = _MockEngine()
    worker = _make_worker(engine=engine)
    request = {"engine_inputs": {"prompt": "hello"}, "sampling_params_list": None}

    context = _MockContext()
    chunks = [chunk async for chunk in worker.generate(request, context)]

    engine.abort.assert_not_called()
    assert context.signal.cancelled()
    # Direct path (no request_id, no stage_connector_refs) passes the whole request as prompt.
    assert engine.received_prompt == request
    assert shm_deserialize(chunks[0]["shm_meta"]) == engine._output


@pytest.mark.asyncio
async def test_stage_connector_refs_input_path():
    """Stage N>0: engine receives output fetched from connector via stage_connector_refs."""
    engine = _MockEngine()
    fetched_prompt = {"prior_token_ids": [1, 2, 3]}

    in_connector = MagicMock()
    in_connector.get.return_value = {"engine_inputs": fetched_prompt}

    out_connector = MagicMock()
    out_connector.put.return_value = (True, 0, {"name": "ref1", "size": 10})

    worker = _make_worker(
        engine=engine,
        connectors={("0", "1"): in_connector, ("1", "2"): out_connector},
        stage_id=1,
    )
    request = {
        "request_id": "req-1",
        "original_prompt": {"prompt": "hello"},
        "stage_connector_refs": {"0": {"name": "ref0", "size": 5}},
    }

    chunks = [chunk async for chunk in worker.generate(request, _MockContext())]

    in_connector.get.assert_called_once_with(
        "0", "1", "req-1", metadata={"name": "ref0", "size": 5}
    )
    assert engine.received_prompt == fetched_prompt
    assert len(chunks) == 1
    assert chunks[0]["stage_connector_refs"]["1"] == {"name": "ref1", "size": 10}
    assert chunks[0]["stage_connector_refs"]["0"] == {"name": "ref0", "size": 5}
    assert chunks[0]["original_prompt"] == {"prompt": "hello"}


@pytest.mark.parametrize("stop_before_submit", [False, True], ids=["submit", "stop"])
async def test_stage_connector_refs_builds_engine_core_request(stop_before_submit):
    """Stage N>0 without processor: upstream with .outputs builds OmniEngineCoreRequest."""
    engine = _MockEngine()

    # Mock upstream output that looks like a real RequestOutput (has .outputs[0].token_ids)
    mock_output = SimpleNamespace(
        outputs=[SimpleNamespace(token_ids=[100, 200, 300])],
        prompt_token_ids=[1, 2],
    )

    in_connector = MagicMock()
    in_connector.get.return_value = (
        mock_output  # raw object, not {"engine_inputs": ...}
    )

    out_connector = MagicMock()
    out_connector.put.return_value = (True, 0, {"name": "ref1"})

    worker = _make_worker(
        engine=engine,
        connectors={("0", "1"): in_connector, ("1", "2"): out_connector},
        stage_id=1,
        stage_config=_make_stage_config(
            default_sampling_params={"temperature": 0.9, "max_tokens": 100},
        ),
    )
    engine.engine = MagicMock()
    request = {
        "request_id": "req-ecr",
        "original_prompt": {"prompt": "hello"},
        "stage_connector_refs": {"0": {"name": "ref0"}},
    }

    context = _MockContext()
    if stop_before_submit:
        asyncio.get_running_loop().call_soon(context.stop)
    with patch.object(
        worker,
        "_build_engine_core_request_from_upstream",
        wraps=worker._build_engine_core_request_from_upstream,
    ) as build:
        chunks = [chunk async for chunk in worker.generate(request, context)]

    build.assert_called_once()
    engine.engine.output_processors[0].add_request.assert_not_called()
    if stop_before_submit:
        assert chunks == []
        assert engine.received_prompt is None
        out_connector.put.assert_not_called()
    else:
        assert list(engine.received_prompt.prompt_token_ids) == [100, 200, 300]
        assert engine.received_prompt.external_req_id == request["request_id"]


@pytest.mark.asyncio
async def test_stage_connector_refs_with_processor():
    """Stage N>0 with processor: v0.20 processors receive direct source outputs."""
    engine = _MockEngine()
    fetched_output = {"latents": [0.1, 0.2]}
    processed_prompt = {"diffusion_input": True}

    in_connector = MagicMock()
    in_connector.get.return_value = {"engine_inputs": fetched_output}

    out_connector = MagicMock()
    out_connector.put.return_value = (True, 0, {"name": "ref1"})

    processor_calls = []

    def mock_processor(source_outputs, original_prompt, requires_mm):
        processor_calls.append(
            {
                "source_outputs": source_outputs,
                "original_prompt": original_prompt,
                "requires_mm": requires_mm,
            }
        )
        return [processed_prompt]

    cfg = _make_stage_config(
        stage_type="llm",
        final_output=False,
        custom_process_input_func=None,
        engine_input_source=[0],
        requires_multimodal_data=False,
    )
    worker = OmniStageWorker(
        engine=engine,
        stage_config=cfg,
        connectors={("0", "1"): in_connector, ("1", "2"): out_connector},
        stage_id=1,
    )
    worker._processor = mock_processor

    request = {
        "request_id": "req-proc",
        "original_prompt": {"prompt": "hi", "height": 480},
        "stage_connector_refs": {"0": {"name": "ref0"}},
    }

    chunks = [chunk async for chunk in worker.generate(request, _MockContext())]

    assert len(processor_calls) == 1
    assert processor_calls[0]["source_outputs"] == [fetched_output]
    assert processor_calls[0]["original_prompt"] == {"prompt": "hi", "height": 480}
    assert processor_calls[0]["requires_mm"] is False
    assert engine.received_prompt == processed_prompt
    assert chunks[0]["stage_connector_refs"]["1"] == {"name": "ref1"}


def test_process_stage_inputs_ignores_var_kwargs_for_dispatch():
    """Source-output processors with **kwargs should not get a fourth positional arg."""
    fetched_output = {"latents": [0.1, 0.2]}
    processed_prompt = {"diffusion_input": True}
    processor_calls = []

    def mock_processor(source_outputs, original_prompt, requires_mm, **kwargs):
        processor_calls.append(
            {
                "source_outputs": source_outputs,
                "original_prompt": original_prompt,
                "requires_mm": requires_mm,
                "kwargs": kwargs,
            }
        )
        return [processed_prompt]

    worker = OmniStageWorker(
        engine=_MockEngine(),
        stage_config=_make_stage_config(
            custom_process_input_func=None,
            engine_input_source=[0],
            requires_multimodal_data=False,
        ),
        connectors={},
        stage_id=1,
    )
    worker._processor = mock_processor

    prompt = worker._process_stage_inputs(
        [_Proxy(engine_outputs=[fetched_output])],
        {"prompt": "hi"},
    )

    assert len(processor_calls) == 1
    assert processor_calls[0]["source_outputs"] == [fetched_output]
    assert processor_calls[0]["kwargs"] == {}
    assert prompt == [processed_prompt]


@pytest.mark.asyncio
async def test_stage_connector_refs_with_stage_list_processor():
    """Stage-list transition processors still receive proxies and sources."""
    engine = _MockEngine()
    fetched_output = {"latents": [0.1, 0.2]}
    processed_prompt = {"stage_list_input": True}

    in_connector = MagicMock()
    in_connector.get.return_value = {"engine_inputs": fetched_output}

    out_connector = MagicMock()
    out_connector.put.return_value = (True, 0, {"name": "ref1"})

    processor_calls = []

    def mock_processor(stage_list, engine_input_source, prompt, requires_mm):
        processor_calls.append(
            {
                "stage_list": stage_list,
                "engine_input_source": engine_input_source,
                "prompt": prompt,
                "requires_mm": requires_mm,
            }
        )
        return [processed_prompt]

    cfg = _make_stage_config(
        stage_type="llm",
        final_output=False,
        custom_process_input_func=None,
        engine_input_source=[0],
        requires_multimodal_data=True,
    )
    worker = OmniStageWorker(
        engine=engine,
        stage_config=cfg,
        connectors={("0", "1"): in_connector, ("1", "2"): out_connector},
        stage_id=1,
    )
    worker._processor = mock_processor

    request = {
        "request_id": "req-stage-list-proc",
        "original_prompt": {"prompt": "hi"},
        "stage_connector_refs": {"0": {"name": "ref0"}},
    }

    chunks = [chunk async for chunk in worker.generate(request, _MockContext())]

    assert len(processor_calls) == 1
    assert processor_calls[0]["stage_list"][0].engine_outputs == [fetched_output]
    assert processor_calls[0]["engine_input_source"] == [0]
    assert processor_calls[0]["prompt"] == [{"prompt": "hi"}]
    assert processor_calls[0]["requires_mm"] is True
    assert engine.received_prompt == processed_prompt
    assert chunks[0]["stage_connector_refs"]["1"] == {"name": "ref1"}


@pytest.mark.asyncio
async def test_engine_error_yields_error_chunk():
    """Engine raises → yields {error: ..., finished: True}, no crash."""
    worker = _make_worker(engine=_ErrorEngine())
    request = {"engine_inputs": {"prompt": "hello"}}

    chunks = [chunk async for chunk in worker.generate(request, _MockContext())]

    assert any("error" in c for c in chunks)
    assert any(c.get("finished") for c in chunks)


@pytest.mark.asyncio
async def test_connector_put_failure_yields_error():
    """connector.put() returning ok=False → yields error, stops."""
    mock_connector = MagicMock()
    mock_connector.get.return_value = {"engine_inputs": {"x": 1}}
    mock_connector.put.return_value = (False, 0, {})

    worker = _make_worker(
        connectors={("1", "2"): mock_connector},
        stage_id=1,
    )
    request = {
        "request_id": "req-fail",
        "stage_connector_refs": {"0": {"name": "ref0"}},
    }
    with patch.object(
        worker, "_fetch_stage_inputs", return_value=[_Proxy(engine_outputs=[{"x": 1}])]
    ):
        chunks = [chunk async for chunk in worker.generate(request, _MockContext())]

    assert chunks == [{"error": "connector.put() failed", "finished": True}]


# ── _fetch_stage_inputs method unit tests ──────────────────


def _make_worker_at_stage(stage_id, connectors, engine_input_source=None):
    cfg = _make_stage_config(engine_input_source=engine_input_source or [stage_id - 1])
    return OmniStageWorker(
        engine=_MockEngine(),
        stage_config=cfg,
        connectors=connectors,
        stage_id=stage_id,
    )


def test_fetch_stage_inputs_calls_correct_connector():
    meta0 = {"name": "ref0"}
    connector = MagicMock()
    connector.get.return_value = {"engine_inputs": {"tok": [1, 2]}}

    worker = _make_worker_at_stage(
        1, connectors={("0", "1"): connector}, engine_input_source=[0]
    )
    result = worker._fetch_stage_inputs({0: meta0}, "r1")

    connector.get.assert_called_once_with("0", "1", "r1", metadata=meta0)
    assert result is not None
    assert result[0].engine_outputs == [{"tok": [1, 2]}]


def test_fetch_stage_inputs_restores_dynamic_completion_attrs():
    meta0 = {"name": "ref0"}
    fetched_output = SimpleNamespace(outputs=[SimpleNamespace(token_ids=[3])])
    multimodal_output = {"hidden_states": {"layers": {0: [0.1], 24: [0.2]}}}
    connector = MagicMock()
    connector.get.return_value = {
        "engine_inputs": fetched_output,
        "_dynamo_completion_output_attrs": [
            {
                "cumulative_token_ids": [1, 2, 3],
                "multimodal_output": multimodal_output,
            },
        ],
    }

    worker = _make_worker_at_stage(
        1, connectors={("0", "1"): connector}, engine_input_source=[0]
    )
    result = worker._fetch_stage_inputs({0: meta0}, "r1")

    completion = result[0].engine_outputs[0].outputs[0]
    assert completion.cumulative_token_ids == [1, 2, 3]
    assert completion.multimodal_output == multimodal_output


def test_fetch_stage_inputs_adds_cumulative_token_ids_when_missing():
    meta0 = {"name": "ref0"}
    fetched_output = SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1, 2, 3])])
    connector = MagicMock()
    connector.get.return_value = {"engine_inputs": fetched_output}

    worker = _make_worker_at_stage(
        1, connectors={("0", "1"): connector}, engine_input_source=[0]
    )
    result = worker._fetch_stage_inputs({0: meta0}, "r1")

    completion = result[0].engine_outputs[0].outputs[0]
    assert completion.cumulative_token_ids == [1, 2, 3]


def test_prepare_connector_payload_preserves_dynamic_completion_attrs():
    multimodal_output = {"hidden_states": {"layers": {0: [0.1], 24: [0.2]}}}
    output = SimpleNamespace(
        outputs=[
            SimpleNamespace(
                token_ids=[12],
                cumulative_token_ids=(10, 11, 12),
                multimodal_output=multimodal_output,
            ),
        ]
    )

    payload = _prepare_connector_payload(output)

    assert payload["engine_inputs"] is output
    assert payload["_dynamo_completion_output_attrs"] == [
        {
            "cumulative_token_ids": [10, 11, 12],
            "multimodal_output": multimodal_output,
        },
    ]


def test_prepare_connector_payload_promotes_request_multimodal_output():
    multimodal_output = {"ids": {"prior_image": [1, 2, 3]}}
    completion = SimpleNamespace(token_ids=[12], cumulative_token_ids=(10, 11, 12))
    output = SimpleNamespace(
        request_output=SimpleNamespace(outputs=[completion]),
        multimodal_output=multimodal_output,
    )

    payload = _prepare_connector_payload(output)

    assert completion.multimodal_output == multimodal_output
    assert payload["_dynamo_completion_output_attrs"] == [
        {
            "cumulative_token_ids": [10, 11, 12],
            "multimodal_output": multimodal_output,
        },
    ]


def test_prepare_connector_payload_preserves_empty_attr_positions():
    output = SimpleNamespace(outputs=[SimpleNamespace(token_ids=[12])])

    payload = _prepare_connector_payload(output)

    assert payload["engine_inputs"] is output
    assert payload["_dynamo_completion_output_attrs"] == [{}]


def test_stage_connectors_without_config_file():
    resolved_path = _ensure_stage_connectors(None, [])
    assert resolved_path is None
    assert not _uses_nixl_connector(resolved_path, [])


def test_ensure_stage_connectors_adds_missing_shared_memory_edge(tmp_path):
    config_path = tmp_path / "glm_image.yaml"
    config_path.write_text(
        """
stages:
  - stage_id: 0
  - stage_id: 1
""".lstrip()
    )
    stage_configs = [
        SimpleNamespace(stage_id=0, engine_input_source=[]),
        SimpleNamespace(stage_id=1, engine_input_source=[0]),
    ]

    resolved_path = _ensure_stage_connectors(str(config_path), stage_configs)

    assert resolved_path != str(config_path)
    with open(resolved_path) as f:
        resolved = yaml.safe_load(f)
    assert "connector_of_shared_memory" in resolved["connectors"]
    stage_1 = next(stage for stage in resolved["stages"] if stage["stage_id"] == 1)
    assert stage_1["input_connectors"]["from_stage_0"] == ("connector_of_shared_memory")


def test_ensure_stage_connectors_rejects_non_mapping_connectors(tmp_path):
    config_path = tmp_path / "glm_image.yaml"
    config_path.write_text(
        """
connectors:
  - not-a-mapping
stages:
  - stage_id: 0
  - stage_id: 1
""".lstrip()
    )
    stage_configs = [
        SimpleNamespace(stage_id=0, engine_input_source=[]),
        SimpleNamespace(stage_id=1, engine_input_source=[0]),
    ]

    with pytest.raises(ValueError, match="connector_of_shared_memory"):
        _ensure_stage_connectors(str(config_path), stage_configs)


def test_stage_config_to_dict_includes_engine_input_source():
    result = _stage_config_to_dict(
        SimpleNamespace(
            engine_args=SimpleNamespace(model_stage="dit"),
            engine_input_source=[0],
            final_output_type="image",
        ),
        "diffusion",
    )

    assert result["engine_input_source"] == [0]


def test_stage_config_to_dict_preserves_runtime_devices():
    result = _stage_config_to_dict(
        SimpleNamespace(
            engine_args=SimpleNamespace(model_stage="dit"),
            runtime=SimpleNamespace(devices="1"),
            final_output_type="image",
        ),
        "diffusion",
    )

    assert result["runtime"]["devices"] == "1"


def test_single_stage_runtime_devices_normalized_when_visibility_is_narrowed(
    monkeypatch,
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    stage_arg = {
        "stage_id": 0,
        "stage_type": "diffusion",
        "runtime": {"devices": "1"},
    }

    _normalize_single_stage_runtime_devices(stage_arg)

    assert stage_arg["runtime"]["devices"] == "0"


def test_single_stage_runtime_devices_preserve_visible_subset(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    stage_arg = {
        "stage_id": 0,
        "stage_type": "diffusion",
        "runtime": {"devices": "1"},
    }

    _normalize_single_stage_runtime_devices(stage_arg)

    assert stage_arg["runtime"]["devices"] == "1"


def test_single_stage_runtime_devices_normalized_for_xpu_visibility(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("ZE_AFFINITY_MASK", "2")
    stage_arg = {
        "stage_id": 0,
        "stage_type": "diffusion",
        "runtime": {"devices": "2"},
    }

    _normalize_single_stage_runtime_devices(stage_arg)

    assert stage_arg["runtime"]["devices"] == "0"


def test_single_stage_runtime_devices_preserve_xpu_visible_subset(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("ZE_AFFINITY_MASK", "0,1")
    stage_arg = {
        "stage_id": 0,
        "stage_type": "diffusion",
        "runtime": {"devices": "1"},
    }

    _normalize_single_stage_runtime_devices(stage_arg)

    assert stage_arg["runtime"]["devices"] == "1"


def test_fetch_stage_inputs_raises_on_missing_connector():
    worker = _make_worker_at_stage(1, connectors={}, engine_input_source=[0])
    with pytest.raises(RuntimeError, match="no connector for edge"):
        worker._fetch_stage_inputs({0: {"name": "ref0"}}, "r1")


def test_fetch_stage_inputs_raises_on_missing_ref():
    worker = _make_worker_at_stage(
        1, connectors={("0", "1"): MagicMock()}, engine_input_source=[0]
    )
    with pytest.raises(RuntimeError, match="no connector ref"):
        worker._fetch_stage_inputs({}, "r1")  # ref for stage 0 missing


def test_build_sampling_params_user_overrides_yaml_defaults():
    """User overrides applied on top of YAML defaults via setattr; unspecified keys preserved."""
    stage_config = SimpleNamespace(
        stage_type="diffusion",
        default_sampling_params={
            "num_inference_steps": 20,
            "guidance_scale": 5.0,
            "height": 480,
            "width": 832,
        },
    )
    result = _build_sampling_params(
        stage_config,
        {"num_inference_steps": 50},
    )
    assert result is not None
    sp = result[0]
    assert sp.num_inference_steps == 50  # user override wins
    assert sp.guidance_scale == 5.0  # YAML default preserved


def _llm_stage_with_sampling_defaults():
    return SimpleNamespace(
        stage_type="llm",
        default_sampling_params={
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "min_p": 0.05,
        },
    )


@pytest.mark.parametrize(
    ("temperature", "expected"),
    [
        (0.0, (0.0, 1.0, 0, 0.0)),
        # vLLM raises 0 < temperature < 0.01 to 0.01, so this is not greedy.
        (1e-6, (0.01, 0.8, 20, 0.05)),
    ],
    ids=["greedy", "tiny-temperature"],
)
def test_build_sampling_params_llm_applies_vllm_post_init_after_overrides(
    temperature, expected
):
    result = _build_sampling_params(
        _llm_stage_with_sampling_defaults(), {"temperature": temperature}
    )
    assert result is not None
    sp = result[0]
    assert (sp.temperature, sp.top_p, sp.top_k, sp.min_p) == expected


def test_build_sampling_params_llm_rejects_out_of_range_greedy_values():
    with pytest.raises(VLLMValidationError, match="top_p"):
        _build_sampling_params(
            _llm_stage_with_sampling_defaults(), {"temperature": 0.0, "top_p": 0.0}
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "upstream",
    [
        {"engine_inputs": {"prompt": "hi"}},
        SimpleNamespace(outputs=[SimpleNamespace(token_ids=[100, 200, 300])]),
    ],
    ids=["raw-prompt", "upstream-tokens"],
)
async def test_invalid_sampling_override_raises_invalid_argument(upstream):
    engine = _MockEngine()
    in_connector = MagicMock()
    in_connector.get.return_value = upstream
    stage_config = _llm_stage_with_sampling_defaults()
    stage_config.engine_input_source = [0]
    worker = OmniStageWorker(
        engine=engine,
        stage_config=stage_config,
        connectors={("0", "1"): in_connector},
        stage_id=1,
    )
    request = {
        "request_id": "req-invalid-top-p",
        "original_prompt": {"prompt": "hi"},
        "stage_connector_refs": {"0": {"name": "ref0"}},
        "sampling_params_list": {"temperature": 0.0, "top_p": 0.0},
    }

    with pytest.raises(InvalidArgument, match="top_p"):
        _ = [chunk async for chunk in worker.generate(request, _MockContext())]

    assert engine.received_prompt is None


def test_build_sampling_params_no_defaults_returns_none():
    """No default_sampling_params on stage_config -> returns None."""
    stage_config = SimpleNamespace(stage_type="llm")
    assert _build_sampling_params(stage_config, None) is None
    assert _build_sampling_params(stage_config, {}) is None


@pytest.mark.asyncio
async def test_image_request_with_default_sampling_params():
    """Image stage with default_sampling_params builds typed params from YAML defaults + overrides."""
    engine = _MockEngine()
    worker = OmniStageWorker(
        engine=engine,
        stage_config=_make_stage_config(
            stage_type="diffusion",
            final_output=True,
            default_sampling_params={
                "num_inference_steps": 20,
                "guidance_scale": 1.5,
                "height": 1024,
                "width": 1024,
            },
        ),
        connectors={},
        stage_id=0,
        output_modalities=["image"],
    )
    request = {
        "request_id": "img-req-1",
        "prompt": "a red apple",
        "size": "1024x1024",
    }

    chunks = [chunk async for chunk in worker.generate(request, _MockContext())]

    assert not any("error" in c for c in chunks)
    assert engine.received_sampling_params_list is not None


@pytest.mark.asyncio
async def test_routed_video_request_passes_negative_prompt_to_engine():
    engine = _MockEngine()
    worker = OmniStageWorker(
        engine=engine,
        stage_config=_make_stage_config(
            stage_type="diffusion",
            final_output=True,
            default_sampling_params={"num_inference_steps": 4, "guidance_scale": 3.0},
        ),
        connectors={},
        stage_id=0,
        output_modalities=["video"],
    )
    request = {
        "request_id": "video-negative-prompt-req",
        "model": "test-model",
        "prompt": "a small boat",
        "size": "320x192",
        "nvext": {"num_frames": 9, "negative_prompt": "blurry, distorted"},
    }

    chunks = [chunk async for chunk in worker.generate(request, _MockContext())]

    assert not any("error" in c for c in chunks)
    assert engine.received_prompt["prompt"] == "a small boat"
    assert engine.received_prompt["negative_prompt"] == "blurry, distorted"


@pytest.mark.asyncio
async def test_sampling_params_propagate_in_stage_output():
    """Non-final stage must include sampling_params_list in its output for downstream stages."""
    engine = _MockEngine()
    in_connector = MagicMock()
    in_connector.get.return_value = {"engine_inputs": {"latents": [1, 2]}}
    out_connector = MagicMock()
    out_connector.put.return_value = (True, 0, {"name": "ref1"})

    # Stage 1: non-final, receives stage_connector_refs from stage 0
    worker = _make_worker(
        engine=engine,
        connectors={("0", "1"): in_connector, ("1", "2"): out_connector},
        stage_id=1,
        stage_config=_make_stage_config(final_output=False),
    )
    request = {
        "request_id": "req-sp",
        "original_prompt": {"prompt": "hi"},
        "stage_connector_refs": {"0": {"name": "ref0"}},
        "sampling_params_list": {
            "num_inference_steps": 42,
            "height": 480,
            "width": 832,
        },
    }

    with patch(
        "dynamo.vllm.omni.stage_worker._build_sampling_params", return_value=None
    ):
        chunks = [chunk async for chunk in worker.generate(request, _MockContext())]

    assert len(chunks) == 1
    assert chunks[0].get("sampling_params_list") == {
        "num_inference_steps": 42,
        "height": 480,
        "width": 832,
    }


@pytest.mark.asyncio
async def test_final_stage_router_connector_sends_object_payload_wrapper():
    """Final->router connector path should send object payload (not tensor-encoded blobs)."""
    last_result = SimpleNamespace(
        outputs=[SimpleNamespace(token_ids=[7], cumulative_token_ids=[7])],
        final_output_type="text",
    )
    engine = _MockEngine(output=last_result)
    router_connector = MagicMock()
    router_connector.put.return_value = (True, 16, {"rdma": "meta"})

    worker = _make_worker(
        engine=engine,
        connectors={("0", "router"): router_connector},
        stage_id=0,
        stage_config=_make_stage_config(final_output=True),
    )

    chunks = [
        chunk async for chunk in worker.generate({"prompt": "hello"}, _MockContext())
    ]

    assert len(chunks) == 1
    assert chunks[0] == {
        "stage_connector_refs": {"0": {"rdma": "meta"}},
        "finished": True,
    }

    router_connector.put.assert_called_once()
    sent_payload = router_connector.put.call_args.args[3]
    assert isinstance(sent_payload, dict)
    assert sent_payload["engine_inputs"] is last_result
    assert "_dynamo_completion_output_attrs" in sent_payload


@pytest.mark.asyncio
async def test_fetch_stage_inputs_accepts_deserialized_object_payload():
    """Upstream connector payload can be the deserialized object directly."""
    fetched_output = SimpleNamespace(outputs=[SimpleNamespace(token_ids=[4, 5])])
    connector = MagicMock()
    connector.get.return_value = fetched_output

    worker = _make_worker_at_stage(
        1,
        connectors={("0", "1"): connector},
        engine_input_source=[0],
    )
    stage_list = await worker._fetch_stage_inputs({0: {"name": "ref0"}}, "req-obj")

    assert len(stage_list) == 1
    restored = stage_list[0].engine_outputs[0]
    assert restored is fetched_output
    assert restored.outputs[0].cumulative_token_ids == [4, 5]


def _single_stage_deploy_config(stage_config, deploy_config_path=None):
    """Run _create_engine with AsyncOmni stubbed, returning the deploy dict it wrote."""
    captured = {}

    def _fake_async_omni(**kwargs):
        with open(kwargs["deploy_config"]) as handle:
            captured.update(yaml.safe_load(handle))
        return MagicMock()

    pipeline = SimpleNamespace(
        model_type="pipe",
        stages=(SimpleNamespace(stage_id=0),),
        default_deploy_config_name=None,
    )
    pipeline.get_stage = lambda stage_id: pipeline.stages[0] if stage_id == 0 else None

    factory = MagicMock()
    factory.get_pipeline_config.return_value = pipeline

    with (
        patch("dynamo.vllm.omni.stage_worker.AsyncOmni", _fake_async_omni),
        patch("dynamo.vllm.omni.stage_worker.StageConfigFactory", factory),
        patch("dynamo.vllm.omni.stage_worker.register_pipeline"),
        patch("dynamo.vllm.omni.stage_worker.replace", lambda obj, **kw: obj),
        patch.dict("dynamo.vllm.omni.stage_worker.OMNI_PIPELINES", {}, clear=False),
    ):
        _create_engine("model", stage_config, "llm", 0, False, deploy_config_path)

    return captured, factory


def test_create_engine_carries_runtime_env_into_deploy_config():
    deploy, _ = _single_stage_deploy_config(
        SimpleNamespace(
            engine_args=SimpleNamespace(model_stage="talker"),
            runtime=SimpleNamespace(devices="0", env={"OMP_NUM_THREADS": "4"}),
            final_output_type="audio",
        )
    )

    entry = deploy["stages"][0]
    assert entry["env"] == {"OMP_NUM_THREADS": "4"}
    assert entry["devices"] == "0"


def test_create_engine_omits_env_when_stage_declares_none():
    deploy, _ = _single_stage_deploy_config(
        SimpleNamespace(
            engine_args=SimpleNamespace(model_stage="talker"),
            runtime=SimpleNamespace(devices="0"),
            final_output_type="audio",
        )
    )

    assert "env" not in deploy["stages"][0]


@pytest.mark.parametrize(
    "pipeline,stage_id,model_stage,sampling",
    [
        ("qwen3_tts", 1, "code2wav", {"temperature": 0.0, "max_tokens": 8}),
        ("wan2_2_ti2v", 0, "dit", {"num_inference_steps": 3}),
        ("glm_image", 1, "dit", {"num_inference_steps": 3}),
    ],
)
def test_create_engine_preserves_resolved_stage_config(
    monkeypatch, tmp_path, pipeline, stage_id, model_stage, sampling
):
    from vllm_omni.config.pipeline_registry import OMNI_PIPELINES

    from dynamo.vllm.omni.utils import resolve_stage_configs

    model = str(tmp_path)
    (tmp_path / "config.json").write_text('{"model_type": "qwen3_tts"}')
    deploy_path = tmp_path / "deploy.yaml"
    deploy_path.write_text(
        yaml.safe_dump(
            {
                "pipeline": pipeline,
                "async_chunk": False,
                "stages": [{"stage_id": i} for i in range(stage_id)]
                + [
                    {
                        "stage_id": stage_id,
                        "devices": "0",
                        "env": {"OMP_NUM_THREADS": "4"},
                        "default_sampling_params": sampling,
                    }
                ],
            }
        )
    )
    _, stages = resolve_stage_configs(
        model, trust_remote_code=False, deploy_config_path=str(deploy_path)
    )
    stage = stages[stage_id]
    assert stage.engine_args.model_stage == model_stage
    assert stage.engine_input_source == ([0] if stage_id else [])
    params = _build_sampling_params(stage, None)[0]
    for name, value in sampling.items():
        assert getattr(params, name) == value

    if pipeline == "glm_image":
        source_image = Image.new("RGB", (32, 32))
        worker = _make_worker(stage_config=stage, stage_id=stage_id)
        upstream = _Proxy(
            engine_outputs=[
                SimpleNamespace(outputs=[SimpleNamespace(cumulative_token_ids=[1])])
            ]
        )
        prompt = {
            "prompt": "Turn the image blue",
            "height": 32,
            "width": 32,
            "multi_modal_data": {"image": source_image},
        }
        result = worker._process_stage_inputs([upstream], prompt)
        assert result["pil_image"] is source_image

    resolved = []

    def capture_engine(**kwargs):
        _, single_stage = resolve_stage_configs(
            kwargs["model"],
            trust_remote_code=kwargs["trust_remote_code"],
            deploy_config_path=kwargs["deploy_config"],
        )
        resolved.extend(single_stage)
        return MagicMock()

    monkeypatch.setattr("dynamo.vllm.omni.stage_worker.AsyncOmni", capture_engine)
    registry_before = set(OMNI_PIPELINES)
    _create_engine(model, stage, stage.stage_type, stage_id, False, str(deploy_path))
    assert set(OMNI_PIPELINES) == registry_before
    assert len(resolved) == 1
    actual = resolved[0]
    assert actual.stage_id == 0
    assert actual.engine_args.model_stage == model_stage
    assert actual.runtime.devices == "0"
    assert actual.runtime.env == {"OMP_NUM_THREADS": "4"}
    assert actual.engine_input_source == []
    for name, value in sampling.items():
        assert actual.default_sampling_params[name] == value
