# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Request-scoped NVTX ranges around the SGLang engine call.

``worker.handler.prepare:<role>`` must close right before ``async_generate`` and
``worker.engine.first_output:<role>`` must open there, carry the SGLang ``rid`` as
``engine_rid`` and close on the first raw engine chunk, before response
processing, or on any early exit. The NVTX
binding is replaced by a recorder, so no profiler or built ``dynamo._core`` is
needed.
"""

import asyncio
import json
from contextlib import aclosing, asynccontextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from dynamo.common.constants import DisaggregationMode
from dynamo.common.utils import nvtx_utils
from dynamo.sglang.protocol import (
    PreprocessedRequest,
    SamplingOptions,
    SglangMultimodalRequest,
    StopConditions,
)
from dynamo.sglang.request_handlers.llm.decode_handler import DecodeWorkerHandler
from dynamo.sglang.request_handlers.llm.diffusion_handler import DiffusionWorkerHandler
from dynamo.sglang.request_handlers.llm.prefill_handler import PrefillWorkerHandler
from dynamo.sglang.request_handlers.multimodal.worker_handler import (
    MultimodalPrefillWorkerHandler,
    MultimodalWorkerHandler,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.sglang,
    pytest.mark.core,
    pytest.mark.gpu_0,
    pytest.mark.profiled_vram_gib(0),
    pytest.mark.pre_merge,
]

_ENGINE_RID = "engine-rid"


class _Recorder:
    def __init__(self) -> None:
        self.log: list[tuple] = []

    def mark(self, stage, request_id, attrs=None):
        self.log.append(("mark", stage, request_id, attrs))

    def range(self, stage, request_id, attrs=None):
        self.log.append(("start", stage, request_id, attrs))
        log = self.log

        class _Range:
            def end(self_inner):  # noqa: N805
                log.append(("end", stage, request_id))

        return _Range()


@pytest.fixture
def nvtx_log(monkeypatch):
    rec = _Recorder()
    # Request ranges follow REQUEST_ENABLED (DYN_NVTX alone), not ENABLED.
    monkeypatch.setattr(nvtx_utils, "REQUEST_ENABLED", True)
    monkeypatch.setattr(nvtx_utils, "_core_api", (rec.mark, rec.range))
    return rec.log


def _context():
    return SimpleNamespace(
        id=lambda: "request-id",
        trace_id="trace-id",
        trace_headers=lambda: None,
        is_stopped=lambda: False,
        notify_first_token=lambda: None,
    )


class _Engine:
    """async_generate snapshots the NVTX log at call time."""

    def __init__(self, log: list, chunks: list[Any]) -> None:
        self.log = log
        self.chunks = chunks
        self.log_at_call: list[tuple] | None = None

    async def async_generate(self, **kwargs: Any):
        self.log_at_call = list(self.log)

        async def stream():
            for chunk in self.chunks:
                yield chunk

        return stream()


def _chunk(output_ids: list[int], finish_reason: Any = None) -> dict[str, Any]:
    """One SGLang stream_output chunk."""
    return {
        "output_ids": output_ids,
        "meta_info": {"id": _ENGINE_RID, "finish_reason": finish_reason},
    }


_STOP = {"type": "length", "length": 1}


@asynccontextmanager
async def _no_cancellation_monitor(*args, **kwargs):
    task = asyncio.create_task(asyncio.Event().wait())
    try:
        yield task
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def _stub_common(handler: Any) -> None:
    handler._get_input_param = lambda request: {"input_ids": [1, 2, 3]}
    handler._resolve_lora = lambda request: None
    handler._priority_kwargs = lambda priority: {}
    handler.enable_trace = False
    handler.shutdown_event = None
    handler._cancellation_monitor = _no_cancellation_monitor


def _decode_handler(engine: Any, mode: DisaggregationMode, monkeypatch):
    monkeypatch.setattr(
        "dynamo.sglang.request_handlers.llm.decode_handler.new_sglang_request_id",
        lambda: _ENGINE_RID,
    )
    handler = DecodeWorkerHandler.__new__(DecodeWorkerHandler)
    handler.engine = engine
    handler.serving_mode = mode
    handler.use_sglang_tokenizer = False
    handler._first_token_source = None
    handler._enable_frontend_decoding = False
    handler._mm_hashes_supported = False
    handler._mm_routing_labels_supported = False
    handler._routed_experts_kwargs = {}
    _stub_common(handler)
    handler._build_sampling_params = lambda request: {"max_new_tokens": 1}
    handler._build_logprob_kwargs = lambda request: {}
    handler._metadata_uploader_from_request = lambda request: None
    return handler


_DISAGG_REQUEST = {
    "bootstrap_info": {
        "bootstrap_host": "127.0.0.1",
        "bootstrap_port": 8998,
        "bootstrap_room": 42,
    }
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode,role,request_body",
    [
        (DisaggregationMode.AGGREGATED, "aggregated", {}),
        (DisaggregationMode.DECODE, "decode", _DISAGG_REQUEST),
    ],
)
async def test_decode_handler_ranges_wrap_engine_call(
    nvtx_log, monkeypatch, mode, role, request_body
):
    engine = _Engine(nvtx_log, [_chunk([1]), _chunk([2], _STOP)])
    handler = _decode_handler(engine, mode, monkeypatch)
    prepare = f"worker.handler.prepare:{role}"
    first = f"worker.engine.first_output:{role}"

    stream = handler.generate(dict(request_body), _context())
    async with aclosing(stream):
        await anext(stream)
        assert engine.log_at_call == [
            ("start", prepare, "request-id", None),
            ("end", prepare, "request-id"),
            ("start", first, "request-id", {"engine_rid": _ENGINE_RID}),
        ]
        assert nvtx_log.count(("end", first, "request-id")) == 1

    assert nvtx_log == [
        ("start", prepare, "request-id", None),
        ("end", prepare, "request-id"),
        ("start", first, "request-id", {"engine_rid": _ENGINE_RID}),
        ("end", first, "request-id"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_body",
    [
        pytest.param({}, id="sglang"),
        # The native /generate path validates inside _native_generate_stream, so
        # first_output must open only after that call returns.
        pytest.param(
            {"extra_args": {"sglang_tito": {"sampling_params": {}}}}, id="native"
        ),
    ],
)
async def test_decode_handler_closes_prepare_when_setup_fails(
    nvtx_log, monkeypatch, request_body
):
    engine = _Engine(nvtx_log, [])
    handler = _decode_handler(engine, DisaggregationMode.DECODE, monkeypatch)

    # Disaggregated decode without bootstrap_info raises before the engine call.
    with pytest.raises(RuntimeError, match="bootstrap_info"):
        async for _ in handler.generate(request_body, _context()):
            pass

    assert engine.log_at_call is None
    assert nvtx_log == [
        ("start", "worker.handler.prepare:decode", "request-id", None),
        ("end", "worker.handler.prepare:decode", "request-id"),
    ]


@pytest.mark.asyncio
async def test_prefill_handler_ranges_end_on_early_close(nvtx_log, monkeypatch):
    monkeypatch.setattr(
        "dynamo.sglang.request_handlers.llm.prefill_handler.new_sglang_request_id",
        lambda: _ENGINE_RID,
    )
    engine = _Engine(nvtx_log, [])
    handler = PrefillWorkerHandler.__new__(PrefillWorkerHandler)
    handler.engine = engine
    handler.config = SimpleNamespace(server_args=SimpleNamespace())
    handler.bootstrap_host = "127.0.0.1"
    handler.bootstrap_port = 8998
    handler.use_sglang_tokenizer = False
    handler._generate_bootstrap_room = lambda: 42
    _stub_common(handler)

    stream = handler.generate(
        {"request": {}, "sampling_params": {"max_new_tokens": 16}}, _context()
    )
    async with aclosing(stream):
        # Bootstrap info is yielded before any engine output exists. The engine stream
        # is lazy, so first_output opens only once consumption starts, which an early
        # close after the bootstrap never reaches.
        assert "disaggregated_params" in await anext(stream)

    prepare = "worker.handler.prepare:prefill"
    assert nvtx_log == [
        ("start", prepare, "request-id", None),
        ("end", prepare, "request-id"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode,role,request_body",
    [
        (DisaggregationMode.AGGREGATED, "aggregated", {}),
        (DisaggregationMode.DECODE, "decode", _DISAGG_REQUEST),
    ],
)
async def test_decode_first_output_ends_before_metadata_upload(
    nvtx_log, monkeypatch, mode, role, request_body
):
    # The empty chunk is skipped and the terminal one waits on a metadata upload;
    # neither may count as engine latency.
    engine = _Engine(nvtx_log, [_chunk([]), _chunk([1], _STOP)])
    handler = _decode_handler(engine, mode, monkeypatch)
    first = f"worker.engine.first_output:{role}"
    log_at_upload: list[tuple] = []

    async def upload_choice(index, meta_info):
        log_at_upload.extend(nvtx_log)

    handler._metadata_uploader_from_request = lambda request: SimpleNamespace(
        upload_choice=upload_choice
    )

    outputs = [out async for out in handler.generate(dict(request_body), _context())]

    assert [out["token_ids"] for out in outputs] == [[1]]
    assert log_at_upload[-1] == ("end", first, "request-id")
    assert nvtx_log.count(("end", first, "request-id")) == 1


@pytest.mark.asyncio
async def test_diffusion_handler_ranges_wrap_engine_call(nvtx_log):
    engine = _Engine(nvtx_log, [_chunk([1], _STOP)])
    handler = DiffusionWorkerHandler.__new__(DiffusionWorkerHandler)
    handler.engine = engine
    handler.serving_mode = DisaggregationMode.AGGREGATED
    handler.use_sglang_tokenizer = False
    _stub_common(handler)
    handler._build_sampling_params = lambda request: {"max_new_tokens": 1}

    outputs = [out async for out in handler.generate({}, _context())]

    assert [out["token_ids"] for out in outputs] == [[1]]
    prepare = "worker.handler.prepare:aggregated"
    first = "worker.engine.first_output:aggregated"
    assert engine.log_at_call == [
        ("start", prepare, "request-id", None),
        ("end", prepare, "request-id"),
        ("start", first, "request-id", None),
    ]
    assert nvtx_log[3:] == [("end", first, "request-id")]


def _multimodal_request() -> SglangMultimodalRequest:
    return SglangMultimodalRequest(
        request=PreprocessedRequest(
            token_ids=[1, 2, 3],
            stop_conditions=StopConditions(max_tokens=1),
            sampling_options=SamplingOptions(),
        ),
        multimodal_inputs=[],
    )


@pytest.mark.asyncio
async def test_multimodal_decode_handler_ranges_wrap_engine_call(nvtx_log, monkeypatch):
    engine = _Engine(
        nvtx_log,
        [{"output_ids": [7], "meta_info": {"finish_reason": {"type": "stop"}}}],
    )
    handler = MultimodalWorkerHandler.__new__(MultimodalWorkerHandler)
    handler.engine = engine
    handler.serving_mode = DisaggregationMode.DECODE
    handler.config = SimpleNamespace(server_args=SimpleNamespace())
    handler.enable_trace = False
    handler._get_bootstrap_from_prefill = AsyncMock(
        return_value={
            "bootstrap_host": "127.0.0.1",
            "bootstrap_port": 8998,
            "bootstrap_room": 42,
        }
    )
    context = _context()
    monkeypatch.setattr(
        "dynamo.sglang.request_handlers.multimodal.worker_handler.new_sglang_request_id",
        lambda: _ENGINE_RID,
    )

    outputs = [
        json.loads(out)
        async for out in handler.generate(_multimodal_request(), context)
    ]

    assert outputs and "error" not in outputs[0]
    prepare = "worker.handler.prepare:decode"
    first = "worker.engine.first_output:decode"
    assert engine.log_at_call == [
        ("start", prepare, "request-id", None),
        ("end", prepare, "request-id"),
        ("start", first, "request-id", {"engine_rid": _ENGINE_RID}),
    ]
    assert nvtx_log[3:] == [("end", first, "request-id")]


@asynccontextmanager
async def _never_cancels(request_id_future, context):
    task = asyncio.create_task(asyncio.Event().wait())
    try:
        yield task
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


@pytest.mark.asyncio
async def test_multimodal_prefill_first_output_opens_when_consumed(
    nvtx_log, monkeypatch
):
    monkeypatch.setattr(
        "dynamo.sglang.request_handlers.multimodal.worker_handler.new_sglang_request_id",
        lambda: _ENGINE_RID,
    )
    handler = MultimodalPrefillWorkerHandler.__new__(MultimodalPrefillWorkerHandler)
    handler.bootstrap_host = "127.0.0.1"
    handler.bootstrap_port = 8998
    handler._consume_tasks = set()
    handler.embeddings_processor = SimpleNamespace(release_embeddings=lambda _: None)
    handler._validate_and_parse_disagg_request = lambda request: request
    handler._generate_bootstrap_room = lambda: 42
    handler._cancellation_monitor = _never_cancels
    log_at_engine_read: list[tuple] = []

    async def start_prefill(request, bootstrap_room, rid=None, context=None):
        async def results():
            log_at_engine_read.extend(nvtx_log)
            yield {"meta_info": {"id": rid}}

        return results(), None

    async def wait_for_registration(rid):
        pass

    handler._start_prefill_generation = start_prefill
    handler._wait_for_request_registration = wait_for_registration
    context = _context()
    context.async_killed_or_stopped = lambda: asyncio.create_task(
        asyncio.Event().wait()
    )

    outputs = [
        json.loads(out)
        async for out in handler.generate(SimpleNamespace(sampling_params={}), context)
    ]

    assert outputs[0]["bootstrap_room"] == 42
    prepare = "worker.handler.prepare:prefill"
    first = "worker.engine.first_output:prefill"
    assert log_at_engine_read == [
        ("start", prepare, "request-id", None),
        ("end", prepare, "request-id"),
        ("start", first, "request-id", {"engine_rid": _ENGINE_RID}),
    ]
    assert nvtx_log[3:] == [("end", first, "request-id")]
