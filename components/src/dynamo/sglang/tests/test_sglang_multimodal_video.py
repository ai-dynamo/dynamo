# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import builtins
import errno
import importlib
import json
import re
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import torch

from dynamo.common.constants import DisaggregationMode
from dynamo.llm.exceptions import InvalidArgument
from dynamo.sglang.protocol import (
    DisaggSglangMultimodalRequest,
    MultiModalGroup,
    MultiModalInput,
    PreprocessedRequest,
    SamplingOptions,
    SglangMultimodalRequest,
    StopConditions,
)
from dynamo.sglang.request_handlers.multimodal import encode_worker_handler as ewh
from dynamo.sglang.request_handlers.multimodal import worker_handler
from dynamo.sglang.request_handlers.multimodal.encode_worker_handler import (
    _NVDEC_SHIM_FPS,
    Modality,
    MultimodalEncodeWorkerHandler,
    _install_nvdec_video_metadata_shim,
)
from dynamo.sglang.request_handlers.multimodal.worker_handler import (
    EmbeddingsProcessor,
    MultimodalPrefillWorkerHandler,
    MultimodalWorkerHandler,
    _build_mm_items,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.sglang,
    pytest.mark.multimodal,
    pytest.mark.gpu_0,
    pytest.mark.profiled_vram_gib(0),
    pytest.mark.pre_merge,
    pytest.mark.skipif(Modality is None, reason="SGLang Modality is required"),
]


@pytest.mark.timeout(5)
@pytest.mark.parametrize(
    "module_path",
    [
        "sglang.srt.utils.video_decoder",
        "sglang.srt.disaggregation.encoder.preprocessor",
        "sglang.srt.disaggregation.encode_server",
        "sglang.srt.multimodal.processors.base_processor",
        "sglang.srt.utils",
    ],
)
@pytest.mark.parametrize(
    "error",
    [
        MemoryError("Cannot allocate memory"),
        OSError(errno.ENOMEM, "Cannot allocate memory"),
        OSError(errno.EMFILE, "Too many open files"),
        OSError(errno.ENFILE, "Too many open files in system"),
    ],
)
def test_video_passthrough_install_preserves_import_resource_fault(
    monkeypatch, module_path, error
):
    real_import = builtins.__import__
    wrapper_module = SimpleNamespace(VideoDecoderWrapper=type("VideoWrapper", (), {}))

    def import_wrapper(name, *args, **kwargs):
        if name == "sglang.srt.utils.video_decoder":
            if name == module_path:
                raise error
            return wrapper_module
        return real_import(name, *args, **kwargs)

    def import_module(name):
        if name == module_path:
            raise error
        return SimpleNamespace(__name__=name)

    monkeypatch.setattr(ewh, "SGLANG_VIDEO_DECODER_AVAILABLE", True)
    monkeypatch.setattr(builtins, "__import__", import_wrapper)
    monkeypatch.setattr(importlib, "import_module", import_module)
    with pytest.raises(type(error)) as raised:
        ewh._install_load_video_passthrough()
    assert raised.value is error


class _FakeContext:
    def __init__(self, context_id: str, trace_id: str | None = None):
        self.trace_id = trace_id
        self._context_id = context_id
        self._cancelled = asyncio.Event()

    def id(self) -> str:
        return self._context_id

    def async_killed_or_stopped(self) -> asyncio.Task[bool]:
        return asyncio.create_task(self._cancelled.wait())

    def cancel(self) -> None:
        self._cancelled.set()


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


def test_extract_media_inputs_supports_video_urls():
    handler = MultimodalEncodeWorkerHandler.__new__(MultimodalEncodeWorkerHandler)

    image_items, video_urls = handler._extract_media_inputs(
        {
            "multi_modal_data": {
                "video_url": [
                    {"Url": "https://example.com/clip.mp4"},
                    "file:///tmp/local.mp4",
                ]
            }
        }
    )

    assert image_items == []
    assert video_urls == ["https://example.com/clip.mp4", "file:///tmp/local.mp4"]


def test_extract_media_inputs_supports_mixed_image_and_video():
    handler = MultimodalEncodeWorkerHandler.__new__(MultimodalEncodeWorkerHandler)

    image_items, video_urls = handler._extract_media_inputs(
        {
            "multi_modal_data": {
                "image_url": [{"Url": "https://example.com/image.png"}],
                "video_url": [{"Url": "https://example.com/clip.mp4"}],
            }
        }
    )

    assert image_items == [{"Url": "https://example.com/image.png"}]
    assert video_urls == ["https://example.com/clip.mp4"]


@pytest.mark.asyncio
async def test_encode_media_uses_sglang_0_5_19_pipeline():
    embeddings = torch.ones((4, 8))
    preprocess_result = SimpleNamespace(grid_thw=[[1, 2, 2]])
    encode_context = SimpleNamespace(
        preprocess_result=preprocess_result,
        aux_data={"example": "value"},
    )
    calls = []

    class _Encoder:
        async def _prepare_encode_context(
            self, requests, modality, *, use_global_cache
        ):
            calls.append((requests, modality, use_global_cache))
            return encode_context

        async def _compute_embedding(self, context, *, keep_on_gpu):
            assert context is encode_context
            assert keep_on_gpu is False
            return embeddings

    handler = MultimodalEncodeWorkerHandler.__new__(MultimodalEncodeWorkerHandler)
    handler.encoder = _Encoder()

    grid_thw, result, aux_data = await handler._encode_media(
        ["https://example.com/image.png"], Modality.IMAGE
    )

    assert grid_thw == [[1, 2, 2]]
    assert result is embeddings
    assert aux_data == {"example": "value"}
    requests, modality, use_global_cache = calls[0]
    assert requests[0]["mm_items"] == ["https://example.com/image.png"]
    assert modality == Modality.IMAGE
    assert use_global_cache is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("make_error", "image", "classified"),
    [
        pytest.param(
            lambda: OSError("broken data stream when reading image file"),
            True,
            True,
            id="raw-pillow-error",
        ),
        pytest.param(lambda: RuntimeError("CUDA error"), True, False, id="fault"),
        pytest.param(
            lambda: OSError("broken data stream when reading image file"),
            False,
            False,
            id="video",
        ),
    ],
)
async def test_encode_media_classifies_image_decode_errors(
    make_error, image, classified
):
    """MMEncoder hides the Pillow error in ``__context__``; it is still a 400."""
    error = make_error()

    class _Encoder:
        async def _prepare_encode_context(
            self, requests, modality, *, use_global_cache
        ):
            try:
                raise error
            except Exception as e:
                raise RuntimeError(f"Failed to process mm items: {e}")

        async def _compute_embedding(self, context, *, keep_on_gpu):
            raise AssertionError("encoding should fail before compute")

    handler = MultimodalEncodeWorkerHandler.__new__(MultimodalEncodeWorkerHandler)
    handler.encoder = _Encoder()
    modality = Modality.IMAGE if image else Modality.VIDEO

    with pytest.raises((InvalidArgument, RuntimeError)) as caught:
        await handler._encode_media(["data:image/png;base64,iVBORw0KGgo="], modality)

    if classified:
        assert type(caught.value) is InvalidArgument
        assert str(caught.value) == (
            "Invalid or truncated image data: the image could not be decoded"
        )
        assert caught.value.__cause__ is error
    else:
        assert type(caught.value) is RuntimeError
        assert caught.value.__context__ is error


@pytest.mark.multimodal
def test_extract_media_inputs_rejects_multimodal_cache_uuid():
    handler = MultimodalEncodeWorkerHandler.__new__(MultimodalEncodeWorkerHandler)

    with pytest.raises(ValueError, match="supported only by the vLLM backend"):
        handler._extract_media_inputs(
            {
                "multi_modal_uuids": {"image_url": ["cached-image"]},
            }
        )


@pytest.mark.asyncio
async def test_build_mm_items_routes_video_to_video_data():
    embeddings = torch.arange(24, dtype=torch.float16).reshape(6, 4)

    class _FakeEmbeddingsProcessor:
        async def process_embeddings(self, request):
            return embeddings, 17

        @staticmethod
        def release_embeddings(tensor_id):
            raise AssertionError("successful construction transfers tensor ownership")

        @staticmethod
        def create_multimodal_image_item(
            embeddings,
            image_grid_thw,
        ):
            return EmbeddingsProcessor.create_multimodal_image_item(
                embeddings,
                image_grid_thw,
            )

        @staticmethod
        def create_multimodal_video_item(
            embeddings,
            video_grid_thw,
            second_per_grid_ts=None,
            video_timestamps=None,
        ):
            return EmbeddingsProcessor.create_multimodal_video_item(
                embeddings,
                video_grid_thw,
                second_per_grid_ts=second_per_grid_ts,
                video_timestamps=video_timestamps,
            )

    request = SglangMultimodalRequest(
        request=PreprocessedRequest(
            token_ids=[151652, 151656, 151653],
            stop_conditions=StopConditions(max_tokens=32),
            sampling_options=SamplingOptions(temperature=0.0),
        ),
        multimodal_inputs=[
            MultiModalGroup(
                multimodal_input=MultiModalInput(),
                video_grid_thw=[2, 3, 4],
                second_per_grid_ts=0.5,
                video_timestamps=[0.25, 0.75],
                num_mm_tokens=6,
            )
        ],
    )

    image_items, video_items, combined_embeddings, tensor_id = await _build_mm_items(
        request, _FakeEmbeddingsProcessor()
    )

    assert tensor_id == 17
    assert torch.equal(combined_embeddings, embeddings)
    assert image_items == []
    assert len(video_items) == 1

    mm_item = video_items[0]
    assert mm_item["modality"] == "VIDEO"
    assert torch.equal(mm_item["video_grid_thw"], torch.tensor([[2, 3, 4]]))
    assert torch.equal(
        mm_item["second_per_grid_ts"], torch.tensor([0.5], dtype=torch.float32)
    )
    assert mm_item["video_timestamps"] == [[0.25, 0.75]]


@pytest.mark.asyncio
async def test_multimodal_prefill_starts_before_returning_bootstrap():
    handler = MultimodalPrefillWorkerHandler.__new__(MultimodalPrefillWorkerHandler)
    handler.bootstrap_host = "prefill-host"
    handler.bootstrap_port = 1234
    handler._consume_tasks = set()
    handler.embeddings_processor = SimpleNamespace(release_embeddings=lambda _: None)
    events = []

    handler._validate_and_parse_disagg_request = lambda request: request
    handler._generate_bootstrap_room = lambda: 17

    async def start_prefill(request, bootstrap_room, rid=None, context=None):
        events.append(("start", bootstrap_room, rid))

        async def results():
            events.append(("iterate", None))
            yield {"meta_info": {"id": "request-id"}}

        return results(), None

    async def wait_for_registration(rid):
        events.append(("registered", rid))

    handler._start_prefill_generation = start_prefill
    handler._wait_for_request_registration = wait_for_registration
    handler._cancellation_monitor = _never_cancels

    request = SimpleNamespace(sampling_params={})
    stream = handler.generate(request, _FakeContext("request-id"))
    bootstrap = json.loads(await anext(stream))

    assert events == [
        ("start", 17, "request-id"),
        ("registered", "request-id"),
        ("iterate", None),
    ]
    assert bootstrap == {
        "bootstrap_host": "prefill-host",
        "bootstrap_port": 1234,
        "bootstrap_room": 17,
    }

    with pytest.raises(StopAsyncIteration):
        await anext(stream)
    assert events == [
        ("start", 17, "request-id"),
        ("registered", "request-id"),
        ("iterate", None),
    ]


@pytest.mark.asyncio
async def test_multimodal_prefill_releases_embeddings_when_submission_fails(
    monkeypatch,
):
    handler = MultimodalPrefillWorkerHandler.__new__(MultimodalPrefillWorkerHandler)
    handler.bootstrap_host = "prefill-host"
    handler.bootstrap_port = 1234
    handler.enable_trace = False

    released = []
    handler.embeddings_processor = SimpleNamespace(release_embeddings=released.append)

    async def build_mm_items(request, embeddings_processor):
        return [], [], torch.empty(0), 23

    class FailingEngine:
        async def async_generate(self, **kwargs):
            raise RuntimeError("submission failed")

    handler.engine = FailingEngine()
    handler.config = SimpleNamespace(server_args=SimpleNamespace())
    monkeypatch.setattr(worker_handler, "_build_mm_items", build_mm_items)

    request = DisaggSglangMultimodalRequest(
        request=SglangMultimodalRequest(
            request=PreprocessedRequest(
                token_ids=[1, 2, 3],
                stop_conditions=StopConditions(),
                sampling_options=SamplingOptions(),
            )
        ),
        sampling_params={"max_new_tokens": 1},
    )

    with pytest.raises(RuntimeError, match="submission failed"):
        await handler._start_prefill_generation(request, 17)

    assert released == [23]


def _thinking_budget_prefill_request(sampling_params, budget=32):
    return DisaggSglangMultimodalRequest(
        request=SglangMultimodalRequest(
            request=PreprocessedRequest(
                token_ids=[1, 2, 3],
                require_reasoning=True,
                stop_conditions=StopConditions(max_thinking_tokens=budget),
                sampling_options=SamplingOptions(),
            )
        ),
        sampling_params=sampling_params,
    )


def _thinking_budget_prefill_handler(engine):
    handler = MultimodalPrefillWorkerHandler.__new__(MultimodalPrefillWorkerHandler)
    handler.bootstrap_host = "prefill-host"
    handler.bootstrap_port = 1234
    handler.enable_trace = False
    handler.engine = engine
    handler.config = SimpleNamespace(
        server_args=SimpleNamespace(
            enable_strict_thinking=True,
            reasoning_parser="qwen3",
            skip_tokenizer_init=False,
            grammar_backend="xgrammar",
        )
    )
    handler.embeddings_processor = SimpleNamespace(release_embeddings=lambda _: None)
    return handler


@pytest.mark.asyncio
async def test_multimodal_prefill_overwrites_forwarded_thinking_budget(monkeypatch):
    captured = {}

    class RecordingEngine:
        async def async_generate(self, require_reasoning=False, **kwargs):
            captured.update(kwargs)
            captured["require_reasoning"] = require_reasoning
            return iter(())

    async def build_mm_items(request, embeddings_processor):
        return [], [], None, None

    handler = _thinking_budget_prefill_handler(RecordingEngine())
    monkeypatch.setattr(worker_handler, "_build_mm_items", build_mm_items)
    request = _thinking_budget_prefill_request(
        {"custom_params": {"thinking_budget": -1}, "max_new_tokens": 1}
    )

    await handler._start_prefill_generation(request, 17)

    assert captured["sampling_params"]["custom_params"] == {"thinking_budget": 32}
    assert captured["require_reasoning"] is True


@pytest.mark.asyncio
async def test_multimodal_prefill_propagates_invalid_request_errors():
    handler = MultimodalPrefillWorkerHandler.__new__(MultimodalPrefillWorkerHandler)
    handler.bootstrap_host = "prefill-host"
    handler.bootstrap_port = 1234
    handler._consume_tasks = set()
    handler._validate_and_parse_disagg_request = lambda request: request
    handler._generate_bootstrap_room = lambda: 17

    async def reject_request(*_args, **_kwargs):
        raise InvalidArgument("thinking_token_budget is not supported")

    handler._start_prefill_or_cancel = reject_request

    stream = handler.generate(
        SimpleNamespace(sampling_params={}), _FakeContext("request-id")
    )
    with pytest.raises(InvalidArgument, match="thinking_token_budget"):
        await anext(stream)


@pytest.mark.asyncio
async def test_multimodal_decode_treats_prefill_errors_as_server_failures():
    handler = MultimodalWorkerHandler.__new__(MultimodalWorkerHandler)

    async def prefill_error():
        yield json.dumps(
            {
                "finish_reason": "error",
                "error": "thinking_token_budget is not supported",
            }
        )

    async def generate(*_args, **_kwargs):
        return prefill_error()

    handler.prefill_client = SimpleNamespace(generate=generate)
    request = SglangMultimodalRequest(
        request=PreprocessedRequest(
            token_ids=[1, 2, 3],
            stop_conditions=StopConditions(max_tokens=1),
            sampling_options=SamplingOptions(),
        )
    )

    with pytest.raises(RuntimeError, match="thinking_token_budget"):
        await handler._get_bootstrap_from_prefill(request, {})


@pytest.mark.asyncio
async def test_multimodal_prefill_rejects_custom_logit_processor():
    handler = _thinking_budget_prefill_handler(SimpleNamespace())
    request = _thinking_budget_prefill_request(
        {"custom_logit_processor": "serialized-processor"}
    )

    with pytest.raises(InvalidArgument, match="custom_logit_processor"):
        await handler._start_prefill_generation(request, 17)


@pytest.mark.asyncio
async def test_multimodal_prefill_rejects_forwarded_budget_without_canonical_value():
    handler = _thinking_budget_prefill_handler(SimpleNamespace())
    request = _thinking_budget_prefill_request(
        {"custom_params": {"thinking_budget": 32}},
        budget=None,
    )

    with pytest.raises(InvalidArgument, match="requires a canonical"):
        await handler._start_prefill_generation(request, 17)


@pytest.mark.asyncio
async def test_multimodal_prefill_rejects_empty_engine_stream():
    handler = MultimodalPrefillWorkerHandler.__new__(MultimodalPrefillWorkerHandler)
    released = []
    handler.embeddings_processor = SimpleNamespace(release_embeddings=released.append)

    async def wait_for_registration(rid):
        return None

    handler._wait_for_request_registration = wait_for_registration
    handler._cancellation_monitor = _never_cancels

    async def empty_results():
        if False:
            yield None

    owns_tensor = asyncio.Event()
    request_started = asyncio.Event()

    with pytest.raises(RuntimeError, match="ended before producing a result"):
        await handler._consume_results(
            empty_results(),
            23,
            "request-id",
            _FakeContext("request-id"),
            owns_tensor,
            request_started,
        )

    assert owns_tensor.is_set()
    assert request_started.is_set()
    assert released == [23]


_SGLANG_VALIDATION_ERROR = "logit_bias must has keys in [0, 151935], got 999999."


async def _sglang_rejected_results():
    if False:
        yield None
    raise ValueError(_SGLANG_VALIDATION_ERROR)


@pytest.mark.asyncio
@pytest.mark.timeout(10)
async def test_multimodal_prefill_rejects_invalid_request_before_bootstrap():
    handler = MultimodalPrefillWorkerHandler.__new__(MultimodalPrefillWorkerHandler)
    handler.bootstrap_host = "prefill-host"
    handler.bootstrap_port = 1234
    handler._consume_tasks = set()
    released = []
    handler.embeddings_processor = SimpleNamespace(release_embeddings=released.append)
    handler._validate_and_parse_disagg_request = lambda request: request
    handler._generate_bootstrap_room = lambda: 17

    async def start_prefill(request, bootstrap_room, rid=None, context=None):
        return _sglang_rejected_results(), 23

    async def wait_for_registration(rid):
        await asyncio.Event().wait()

    handler._start_prefill_generation = start_prefill
    handler._wait_for_request_registration = wait_for_registration
    handler._cancellation_monitor = _never_cancels

    stream = handler.generate(
        SimpleNamespace(sampling_params={}), _FakeContext("request-id")
    )
    with pytest.raises(InvalidArgument, match=re.escape(_SGLANG_VALIDATION_ERROR)):
        await anext(stream)

    assert released == [23]


@pytest.mark.asyncio
async def test_multimodal_prefill_rejects_invalid_request_after_registration():
    handler = MultimodalPrefillWorkerHandler.__new__(MultimodalPrefillWorkerHandler)
    released = []
    handler.embeddings_processor = SimpleNamespace(release_embeddings=released.append)

    async def wait_for_registration(rid):
        return None

    handler._wait_for_request_registration = wait_for_registration
    handler._cancellation_monitor = _never_cancels
    owns_tensor = asyncio.Event()
    request_started = asyncio.Event()

    with pytest.raises(InvalidArgument, match=re.escape(_SGLANG_VALIDATION_ERROR)):
        await handler._consume_results(
            _sglang_rejected_results(),
            23,
            "request-id",
            _FakeContext("request-id"),
            owns_tensor,
            request_started,
        )

    assert owns_tensor.is_set()
    assert request_started.is_set()
    assert released == [23]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "serving_mode", [DisaggregationMode.AGGREGATED, DisaggregationMode.DECODE]
)
async def test_multimodal_worker_rejects_invalid_request(serving_mode):
    handler = MultimodalWorkerHandler.__new__(MultimodalWorkerHandler)
    handler.serving_mode = serving_mode
    handler.config = SimpleNamespace(server_args=SimpleNamespace())
    handler.enable_trace = False
    handler.embeddings_processor = None
    handler._get_bootstrap_from_prefill = AsyncMock(
        return_value={
            "bootstrap_host": "prefill.invalid",
            "bootstrap_port": 1,
            "bootstrap_room": 42,
        }
    )
    handler.engine = SimpleNamespace(
        async_generate=AsyncMock(return_value=_sglang_rejected_results())
    )
    request = SglangMultimodalRequest(
        request=PreprocessedRequest(
            token_ids=[1, 2, 3],
            stop_conditions=StopConditions(max_tokens=1),
            sampling_options=SamplingOptions(),
        )
    )

    with pytest.raises(InvalidArgument, match=re.escape(_SGLANG_VALIDATION_ERROR)):
        await anext(handler.generate(request, _FakeContext("request-id")))


@pytest.mark.asyncio
async def test_multimodal_decode_raises_invalid_argument_from_prefill():
    handler = MultimodalWorkerHandler.__new__(MultimodalWorkerHandler)
    handler.serving_mode = DisaggregationMode.DECODE
    handler.config = SimpleNamespace(server_args=SimpleNamespace())

    async def prefill_stream():
        if False:
            yield None
        raise InvalidArgument(_SGLANG_VALIDATION_ERROR)

    handler.prefill_client = SimpleNamespace(
        generate=AsyncMock(return_value=prefill_stream())
    )
    handler.engine = SimpleNamespace(async_generate=AsyncMock())
    request = SglangMultimodalRequest(
        request=PreprocessedRequest(
            token_ids=[1, 2, 3],
            stop_conditions=StopConditions(max_tokens=1),
            sampling_options=SamplingOptions(),
        )
    )

    with pytest.raises(InvalidArgument, match=re.escape(_SGLANG_VALIDATION_ERROR)):
        await anext(handler.generate(request, _FakeContext("request-id")))

    handler.prefill_client.generate.assert_awaited_once()
    handler.engine.async_generate.assert_not_called()


@pytest.mark.asyncio
async def test_multimodal_prefill_cancellation_awaits_consumer_cleanup():
    handler = MultimodalPrefillWorkerHandler.__new__(MultimodalPrefillWorkerHandler)
    handler.bootstrap_host = "prefill-host"
    handler.bootstrap_port = 1234
    handler._consume_tasks = set()
    released = []
    handler.embeddings_processor = SimpleNamespace(release_embeddings=released.append)

    handler._validate_and_parse_disagg_request = lambda request: request
    handler._generate_bootstrap_room = lambda: 17
    result_stopped = asyncio.Event()

    async def results():
        try:
            await asyncio.Event().wait()
            yield {}
        finally:
            result_stopped.set()

    async def start_prefill(request, bootstrap_room, rid=None, context=None):
        return results(), 23

    async def wait_for_registration(rid):
        return None

    handler._start_prefill_generation = start_prefill
    handler._wait_for_request_registration = wait_for_registration
    handler._cancellation_monitor = _never_cancels

    request = SimpleNamespace(sampling_params={})
    stream = handler.generate(request, _FakeContext("request-id"))
    await anext(stream)
    await stream.aclose()

    assert result_stopped.is_set()
    assert released == [23]
    assert not handler._consume_tasks


@pytest.mark.asyncio
async def test_multimodal_prefill_cancels_registered_rid_before_first_result():
    rid = "dynamo-request-id"
    abort_calls = []
    result_stopped = asyncio.Event()

    class _TokenizerManager:
        def __init__(self):
            self.rid_to_state = {}

        def abort_request(self, *, rid, abort_all):
            abort_calls.append((rid, abort_all))

    tokenizer_manager = _TokenizerManager()
    handler = MultimodalPrefillWorkerHandler.__new__(MultimodalPrefillWorkerHandler)
    handler.engine = SimpleNamespace(tokenizer_manager=tokenizer_manager)
    handler.shutdown_event = None
    handler.embeddings_processor = SimpleNamespace(release_embeddings=lambda _: None)

    async def results():
        tokenizer_manager.rid_to_state[rid] = object()
        try:
            await asyncio.Event().wait()
            yield {}
        finally:
            result_stopped.set()

    owns_tensor = asyncio.Event()
    request_started = asyncio.Event()
    context = _FakeContext(rid)
    consumer = asyncio.create_task(
        handler._consume_results(
            results(),
            None,
            rid,
            context,
            owns_tensor,
            request_started,
        )
    )

    await asyncio.wait_for(request_started.wait(), timeout=1)
    context.cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(consumer, timeout=1)

    assert abort_calls == [(rid, False)]
    assert result_stopped.is_set()


@pytest.mark.asyncio
async def test_multimodal_prefill_cleanup_awaits_consumers_before_engine_shutdown():
    handler = MultimodalPrefillWorkerHandler.__new__(MultimodalPrefillWorkerHandler)
    handler.publisher = None
    handler._abort_tasks = set()
    events = []

    async def consumer():
        try:
            await asyncio.Event().wait()
        finally:
            events.append("consumer stopped")

    task = asyncio.create_task(consumer())
    await asyncio.sleep(0)
    handler._consume_tasks = {task}
    handler.engine = SimpleNamespace(shutdown=lambda: events.append("engine shutdown"))

    await handler.cleanup_async()

    assert events == ["consumer stopped", "engine shutdown"]
    assert not handler._consume_tasks


@pytest.mark.asyncio
async def test_build_mm_items_releases_embeddings_when_validation_fails():
    embeddings = torch.zeros((1, 4), dtype=torch.float16)
    released_tensor_ids = []

    class _FakeEmbeddingsProcessor:
        async def process_embeddings(self, request):
            return embeddings, 17

        @staticmethod
        def create_multimodal_image_item(embeddings, image_grid_thw):
            raise AssertionError("validation should fail before item construction")

        @staticmethod
        def create_multimodal_video_item(
            embeddings,
            video_grid_thw,
            second_per_grid_ts=None,
            video_timestamps=None,
        ):
            raise AssertionError("validation should fail before item construction")

        @staticmethod
        def release_embeddings(tensor_id):
            released_tensor_ids.append(tensor_id)
            raise RuntimeError("release failed")

    request = SglangMultimodalRequest(
        request=PreprocessedRequest(
            token_ids=[151652, 151656, 151653],
            stop_conditions=StopConditions(max_tokens=32),
            sampling_options=SamplingOptions(temperature=0.0),
        ),
        multimodal_inputs=[
            MultiModalGroup(
                multimodal_input=MultiModalInput(),
                image_grid_thw=[1, 1, 1],
                num_mm_tokens=2,
            )
        ],
    )

    with pytest.raises(
        ValueError, match="Encoded token counts exceed received embedding rows"
    ):
        await _build_mm_items(request, _FakeEmbeddingsProcessor())

    assert released_tensor_ids == [17]


@pytest.mark.asyncio
async def test_build_mm_items_releases_embeddings_when_item_construction_fails():
    embeddings = torch.zeros((1, 4), dtype=torch.float16)
    released_tensor_ids = []

    class _FakeEmbeddingsProcessor:
        async def process_embeddings(self, request):
            return embeddings, 17

        @staticmethod
        def create_multimodal_image_item(embeddings, image_grid_thw):
            raise ValueError("image item construction failed")

        @staticmethod
        def create_multimodal_video_item(
            embeddings,
            video_grid_thw,
            second_per_grid_ts=None,
            video_timestamps=None,
        ):
            raise AssertionError("image item construction should run")

        @staticmethod
        def release_embeddings(tensor_id):
            released_tensor_ids.append(tensor_id)
            raise RuntimeError("release failed")

    request = SglangMultimodalRequest(
        request=PreprocessedRequest(
            token_ids=[151652, 151656, 151653],
            stop_conditions=StopConditions(max_tokens=32),
            sampling_options=SamplingOptions(temperature=0.0),
        ),
        multimodal_inputs=[
            MultiModalGroup(
                multimodal_input=MultiModalInput(),
                image_grid_thw=[1, 1, 1],
                num_mm_tokens=1,
            )
        ],
    )

    with pytest.raises(ValueError, match="image item construction failed"):
        await _build_mm_items(request, _FakeEmbeddingsProcessor())

    assert released_tensor_ids == [17]


async def test_nvdec_video_metadata_shim_stamps_valid_metadata():
    """The metadata shim gives pre-decoded ndarray frames a valid metadata dict.

    SGLang's ``preprocess_video`` returns ``(frames, None)`` for a pre-decoded
    ndarray, and transformers >= 5.12 strict-rejects the resulting
    ``video_metadata=[None]``. ``_install_nvdec_video_metadata_shim`` wraps it so
    the ndarray carries a valid dict instead (validated end-to-end on gpu-ts
    against the real MMEncoder pipeline: before FAIL -> after PASS).
    """
    try:
        encoder_preprocessor = importlib.import_module(
            "sglang.srt.disaggregation.encoder.preprocessor"
        )
    except ImportError:
        encoder_preprocessor = pytest.importorskip(
            "sglang.srt.disaggregation.encode_server"
        )
    saved = encoder_preprocessor.preprocess_video
    try:
        _install_nvdec_video_metadata_shim()
        assert getattr(
            encoder_preprocessor.preprocess_video, "_dynamo_nvdec_shim", False
        )

        # Idempotent: a second install must not double-wrap.
        wrapped = encoder_preprocessor.preprocess_video
        _install_nvdec_video_metadata_shim()
        assert encoder_preprocessor.preprocess_video is wrapped

        frames = np.zeros((5, 8, 8, 3), dtype=np.uint8)
        video, meta = await encoder_preprocessor.preprocess_video(frames)
        assert video is frames
        assert meta == {
            "fps": _NVDEC_SHIM_FPS,
            "duration": 5 / _NVDEC_SHIM_FPS,
            "total_num_frames": 5,
            "frames_indices": [0, 1, 2, 3, 4],
            "video_backend": "nvdec",
        }

        # Non-ndarray inputs keep None metadata (the shim only touches pixels).
        _, meta_none = await encoder_preprocessor.preprocess_video("not-an-array")
        assert meta_none is None
    finally:
        encoder_preprocessor.preprocess_video = saved


# ---------------------------------------------------------------------------
# Unsupported-codec preflight in _maybe_nvdec_decoder.
# ---------------------------------------------------------------------------


def _bare_handler():
    """Handler skeleton for exercising _maybe_nvdec_decoder in isolation."""
    from dynamo.common.http.url_validator import UrlValidationPolicy
    from dynamo.sglang.request_handlers.multimodal.encode_worker_handler import (
        MultimodalEncodeWorkerHandler,
    )

    handler = object.__new__(MultimodalEncodeWorkerHandler)
    handler._url_policy = UrlValidationPolicy.from_env()
    return handler


def _selective_import(present: set[str]):
    """Fake importlib.import_module for the preflight's real-import probe:
    decoder modules import only when listed in `present` (a broken native
    install behaves exactly like an absent one -- ImportError either way)."""
    real = importlib.import_module

    def fake(name, *args, **kwargs):
        if name in ("torchcodec", "decord"):
            if name in present:
                return object()
            raise ImportError(f"No module named '{name}' (or broken install)")
        return real(name, *args, **kwargs)

    return fake


@pytest.mark.asyncio
async def test_vp9_without_software_decoder_is_actionable(monkeypatch):
    """A VP9 request on an image with neither torchcodec nor decord must fail
    HERE with guidance, not deep inside SGLang with the video payload repr
    embedded in a bare "No module named 'decord'" (observed on a real image).

    Raising through _maybe_nvdec_decoder also proves the broad fallback
    except-clause does not swallow the preflight error and pass the bytes on
    anyway.
    """
    import dynamo.sglang.request_handlers.multimodal.encode_worker_handler as ewh
    from dynamo.common.multimodal.codec_errors import MissingMediaDecoderError
    from dynamo.common.utils.install_media_decoders import VALIDATED_SPECS

    async def fake_validate(url, policy):
        return url

    async def fake_fetch(url, timeout, policy=None, max_bytes=None):
        return b"vp9-bytes"

    monkeypatch.setattr(ewh, "validate_media_url", fake_validate)
    monkeypatch.setattr(ewh, "fetch_bytes", fake_fetch)
    monkeypatch.setattr(ewh, "probe_video_codec", lambda b: "vp9")
    monkeypatch.setattr(ewh, "should_use_nvdec", lambda c: False)
    monkeypatch.setattr(ewh.importlib, "import_module", _selective_import(set()))

    handler = _bare_handler()
    with pytest.raises(MissingMediaDecoderError) as exc_info:
        await handler._maybe_nvdec_decoder("https://example.com/clip.webm")

    msg = str(exc_info.value)
    assert "'vp9'" in msg
    assert VALIDATED_SPECS["decord2"] in msg
    assert "install_media_decoders sglang" in msg


@pytest.mark.asyncio
async def test_vp9_with_software_decoder_passes_bytes_through(monkeypatch):
    """With decord importable the preflight stays silent and the validated
    bytes are handed to SGLang exactly as before."""
    import dynamo.sglang.request_handlers.multimodal.encode_worker_handler as ewh

    async def fake_validate(url, policy):
        return url

    async def fake_fetch(url, timeout, policy=None, max_bytes=None):
        return b"vp9-bytes"

    monkeypatch.setattr(ewh, "validate_media_url", fake_validate)
    monkeypatch.setattr(ewh, "fetch_bytes", fake_fetch)
    monkeypatch.setattr(ewh, "probe_video_codec", lambda b: "vp9")
    monkeypatch.setattr(ewh, "should_use_nvdec", lambda c: False)
    monkeypatch.setattr(ewh.importlib, "import_module", _selective_import({"decord"}))

    handler = _bare_handler()
    result = await handler._maybe_nvdec_decoder("https://example.com/clip.webm")

    assert result == b"vp9-bytes"


@pytest.mark.asyncio
@pytest.mark.timeout(5)
@pytest.mark.parametrize("module", ["torchcodec", "decord"])
@pytest.mark.parametrize(
    "error",
    [
        MemoryError("Cannot allocate memory"),
        OSError(errno.ENOMEM, "Cannot allocate memory"),
        OSError(errno.EMFILE, "Too many open files"),
        OSError(errno.ENFILE, "Too many open files in system"),
    ],
)
async def test_video_preflight_preserves_decoder_import_resource_fault(
    monkeypatch, module, error
):
    url = "https://example.com/clip.webm"
    monkeypatch.setattr(ewh, "validate_media_url", AsyncMock(return_value=url))
    monkeypatch.setattr(ewh, "fetch_bytes", AsyncMock(return_value=b"vp9-bytes"))
    monkeypatch.setattr(ewh, "probe_video_codec", lambda _content: "vp9")
    monkeypatch.setattr(ewh, "should_use_nvdec", lambda _codec: False)
    errors = [error] if module == "torchcodec" else [ImportError("absent"), error]
    import_decoder = Mock(side_effect=errors)
    monkeypatch.setattr(ewh.importlib, "import_module", import_decoder)

    with pytest.raises(type(error)) as raised:
        await _bare_handler()._maybe_nvdec_decoder(url)

    assert raised.value is error
    expected_modules = (
        ["torchcodec"] if module == "torchcodec" else ["torchcodec", "decord"]
    )
    assert [args.args[0] for args in import_decoder.call_args_list] == expected_modules


@pytest.mark.asyncio
@pytest.mark.timeout(5)
@pytest.mark.parametrize(
    "error",
    [
        MemoryError("Cannot allocate memory"),
        OSError(errno.ENOMEM, "Cannot allocate memory"),
        OSError(errno.EMFILE, "Too many open files"),
        OSError(errno.ENFILE, "Too many open files in system"),
    ],
)
async def test_nvdec_resource_fault_skips_software_fallback(monkeypatch, error):
    url = "https://example.com/clip.mp4"
    monkeypatch.setattr(ewh, "validate_media_url", AsyncMock(return_value=url))
    monkeypatch.setattr(ewh, "fetch_bytes", AsyncMock(return_value=b"h264-bytes"))
    monkeypatch.setattr(ewh, "probe_video_codec", lambda _content: "h264")
    monkeypatch.setattr(ewh, "should_use_nvdec", lambda _codec: True)

    def fail_decoder(_content):
        raise error

    monkeypatch.setattr(ewh, "NvdecVideoDecoder", fail_decoder)
    software_available = Mock(return_value=False)
    monkeypatch.setattr(ewh, "_software_video_decoder_imports", software_available)

    with pytest.raises(type(error)) as caught:
        await _bare_handler()._maybe_nvdec_decoder(url)

    assert caught.value is error
    software_available.assert_not_called()


@pytest.mark.asyncio
async def test_remote_video_fetch_honors_configured_media_limit(monkeypatch):
    import dynamo.sglang.request_handlers.multimodal.encode_worker_handler as ewh
    from dynamo.common.http.media_reference import DYN_MM_MAX_FILE_SIZE_MB

    monkeypatch.setenv(DYN_MM_MAX_FILE_SIZE_MB, "1")
    fetch = AsyncMock(return_value=b"vp9-bytes")
    monkeypatch.setattr(ewh, "fetch_bytes", fetch)
    monkeypatch.setattr(ewh, "probe_video_codec", lambda b: "vp9")
    monkeypatch.setattr(ewh, "should_use_nvdec", lambda c: False)
    monkeypatch.setattr(ewh.importlib, "import_module", _selective_import({"decord"}))

    handler = _bare_handler()
    await handler._maybe_nvdec_decoder("https://example.com/clip.webm")

    assert fetch.await_args.kwargs["max_bytes"] == 1024 * 1024


@pytest.mark.asyncio
async def test_multimodal_decode_rejects_parallel_sampling_before_prefill_handoff():
    """Reject multimodal n greater than one before contacting prefill."""
    handler = MultimodalWorkerHandler.__new__(MultimodalWorkerHandler)
    handler.serving_mode = DisaggregationMode.DECODE
    prefill_called = False

    class _PrefillClient:
        async def generate(self, *args, **kwargs):
            """Fail if decode reaches the prefill handoff."""
            nonlocal prefill_called
            prefill_called = True
            raise AssertionError("prefill handoff ran before validation")

    handler.prefill_client = _PrefillClient()
    request = SglangMultimodalRequest(
        request=PreprocessedRequest(
            token_ids=[1, 2, 3],
            stop_conditions=StopConditions(max_tokens=1),
            sampling_options=SamplingOptions(n=2),
        )
    )

    with pytest.raises(
        InvalidArgument, match="disaggregated serving supports only n=1"
    ):
        await anext(handler.generate(request, _FakeContext("request-id")))

    assert not prefill_called


@pytest.mark.asyncio
async def test_multimodal_prefill_rejects_parallel_sampling_before_generation():
    """Reject multimodal n greater than one before allocating a bootstrap room."""
    handler = MultimodalPrefillWorkerHandler.__new__(MultimodalPrefillWorkerHandler)
    handler.bootstrap_host = "prefill.invalid"
    handler.bootstrap_port = 1234
    handler._consume_tasks = set()
    bootstrap_allocated = False
    request = SimpleNamespace(sampling_params={"n": 2})
    handler._validate_and_parse_disagg_request = lambda _: request

    def generate_bootstrap_room():
        """Fail if prefill allocates a bootstrap room."""
        nonlocal bootstrap_allocated
        bootstrap_allocated = True
        raise AssertionError("bootstrap room allocated before validation")

    handler._generate_bootstrap_room = generate_bootstrap_room

    stream = handler.generate(request, _FakeContext("request-id"))
    with pytest.raises(
        InvalidArgument, match="disaggregated serving supports only n=1"
    ):
        await anext(stream)
    assert not bootstrap_allocated


@pytest.mark.asyncio
async def test_multimodal_decode_preserves_position_metadata_without_embeddings():
    """Decode needs M-RoPE grids/timing even though only prefill receives features."""
    handler = MultimodalWorkerHandler.__new__(MultimodalWorkerHandler)
    handler.config = SimpleNamespace(server_args=SimpleNamespace())
    handler.enable_trace = False
    handler._get_bootstrap_from_prefill = AsyncMock(
        return_value={
            "bootstrap_host": "prefill.invalid",
            "bootstrap_port": 1,
            "bootstrap_room": 42,
        }
    )

    token_ids_at_first_output = []

    async def output():
        token_ids_at_first_output.append(request.request.token_ids)
        yield {"output_ids": [7], "meta_info": {"finish_reason": {"type": "stop"}}}

    handler.engine = SimpleNamespace(async_generate=AsyncMock(return_value=output()))
    prompt = [1, 2, 3]
    request = SglangMultimodalRequest(
        request=PreprocessedRequest(
            token_ids=prompt,
            stop_conditions=StopConditions(max_tokens=1),
            sampling_options=SamplingOptions(),
        ),
        multimodal_inputs=[
            MultiModalGroup(image_grid_thw=[1, 4, 4], num_mm_tokens=4),
            MultiModalGroup(image_grid_thw=[1, 6, 6], num_mm_tokens=9),
            MultiModalGroup(
                video_grid_thw=[2, 4, 4],
                num_mm_tokens=8,
                second_per_grid_ts=0.5,
                video_timestamps=[0.0, 0.5],
            ),
        ],
    )
    result = [
        item async for item in handler._generate_disaggregated(request, lambda: None)
    ]
    assert result
    kwargs = handler.engine.async_generate.call_args.kwargs
    assert kwargs["input_ids"] == prompt
    assert token_ids_at_first_output == [[]]
    image = kwargs["image_data"][0]
    video = kwargs["video_data"][0]
    assert image["image_grid_thw"].tolist() == [[1, 4, 4], [1, 6, 6]]
    assert video["video_grid_thw"].tolist() == [[2, 4, 4]]
    assert video["second_per_grid_ts"].tolist() == [0.5]
    assert video["video_timestamps"] == [[0.0, 0.5]]
    for item in (image, video):
        assert item["format"] == "processor_output"
        assert "precomputed_embeddings" not in item
        assert "feature" not in item
        assert isinstance(item["hash"], int)
    assert image["hash"] != video["hash"]
