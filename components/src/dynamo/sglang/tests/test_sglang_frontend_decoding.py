# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import gc
import inspect
import json
import weakref
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any, AsyncGenerator, Dict
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import torch
from PIL import Image

from dynamo._core import _raise_routed_http_error
from dynamo.common.constants import DisaggregationMode, EmbeddingTransferMode
from dynamo.common.http.url_validator import UrlValidationError
from dynamo.common.memory.multimodal_embedding_cache_manager import (
    MultimodalEmbeddingCacheManager,
)
from dynamo.common.multimodal import TransferRequest
from dynamo.llm import HttpError
from dynamo.llm.exceptions import DynamoException, InvalidArgument, RoutedEngineError
from dynamo.sglang import _compat
from dynamo.sglang.backend_args import DynamoSGLangConfig
from dynamo.sglang.request_handlers.handler_base import BaseWorkerHandler
from dynamo.sglang.request_handlers.llm.decode_handler import (
    DecodeWorkerHandler,
    FrontendDecodedVideo,
)
from dynamo.sglang.request_handlers.llm.prefill_handler import PrefillWorkerHandler
from dynamo.sglang.request_handlers.multimodal import (
    encode_worker_handler as encode_module,
)
from dynamo.sglang.request_handlers.multimodal.encode_worker_handler import (
    Modality,
    MultimodalEncodeWorkerHandler,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.sglang,
    pytest.mark.multimodal,
    pytest.mark.gpu_0,
    pytest.mark.profiled_vram_gib(0),
    pytest.mark.pre_merge,
]


def _make_config(
    *,
    frontend_decoding: bool = False,
    multimodal_encode_worker: bool = False,
    multimodal_worker: bool = False,
    dedicated_mm_encoder: bool = False,
) -> DynamoSGLangConfig:
    # ConfigBase has no kwargs __init__; sibling tests (test_backend_args.py)
    # construct via no-arg + setattr.
    config = DynamoSGLangConfig()
    config.use_sglang_tokenizer = False
    config.multimodal_encode_worker = multimodal_encode_worker
    config.multimodal_worker = multimodal_worker
    config.enable_multimodal = bool(
        multimodal_encode_worker or multimodal_worker or dedicated_mm_encoder
    )
    config.dedicated_mm_encoder = dedicated_mm_encoder
    config.embedding_transfer_mode = EmbeddingTransferMode.NIXL_WRITE
    config.embedding_worker = False
    config.image_diffusion_worker = False
    config.video_generation_worker = False
    config.enable_rl = False
    config.frontend_decoding = frontend_decoding
    return config


def test_validate_accepts_frontend_decoding_with_encode_worker():
    config = _make_config(frontend_decoding=True, multimodal_encode_worker=True)

    config.validate()

    assert config.enable_multimodal is True


def test_validate_rejects_frontend_decoding_with_multimodal_worker():
    config = _make_config(frontend_decoding=True, multimodal_worker=True)
    with pytest.raises(ValueError, match="not supported on internal EPD workers"):
        config.validate()


def test_validate_rejects_frontend_decoding_with_dedicated_mm_encoder():
    config = _make_config(frontend_decoding=True, dedicated_mm_encoder=True)
    with pytest.raises(ValueError, match="not supported on internal EPD workers"):
        config.validate()


def test_validate_accepts_frontend_decoding_alone():
    config = _make_config(frontend_decoding=True)
    config.validate()


@pytest.mark.asyncio
async def test_encode_worker_prepares_mixed_url_and_decoded_images_in_order():
    handler = MultimodalEncodeWorkerHandler.__new__(MultimodalEncodeWorkerHandler)
    handler._embedding_cache = MultimodalEmbeddingCacheManager(1024 * 1024)
    handler._decoded_content_hash_warning_emitted = False
    decoded_metadata = {
        "shape": [4, 4, 3],
        "dtype": "UINT8",
        "content_hash": "0123456789abcdef",
    }
    decoded_image = Image.new("RGB", (4, 4), (255, 0, 0))
    handler._image_loader = SimpleNamespace(
        load_image_batch=AsyncMock(return_value=[decoded_image])
    )

    image_items, video_urls = handler._extract_media_inputs(
        {
            "multi_modal_data": {
                "image_url": [
                    {"Url": "https://example.com/image.png"},
                    {"Decoded": decoded_metadata},
                ]
            }
        }
    )
    image_inputs, cache_keys, prechecked_entries = await handler._prepare_image_inputs(
        image_items
    )

    assert image_inputs == ["https://example.com/image.png", decoded_image]
    assert cache_keys == [
        handler._url_hash("https://example.com/image.png"),
        "0123456789abcdef",
    ]
    assert prechecked_entries == {1: None}
    assert video_urls == []
    handler._image_loader.load_image_batch.assert_awaited_once_with(
        [{"Decoded": decoded_metadata}]
    )


@pytest.mark.asyncio
async def test_encode_worker_rejects_decoded_images_without_frontend_decoding():
    handler = MultimodalEncodeWorkerHandler.__new__(MultimodalEncodeWorkerHandler)
    handler._embedding_cache = None
    handler._decoded_content_hash_warning_emitted = False
    handler._image_loader = None

    with pytest.raises(RuntimeError, match="--frontend-decoding is not enabled"):
        await handler._prepare_image_inputs(
            [{"Decoded": {"shape": [4, 4, 3], "dtype": "UINT8"}}]
        )


@pytest.mark.asyncio
@pytest.mark.skipif(Modality is None, reason="SGLang Modality is required")
async def test_encode_worker_caches_frontend_decoded_image(caplog):
    handler = MultimodalEncodeWorkerHandler.__new__(MultimodalEncodeWorkerHandler)
    handler._decoded_content_hash_warning_emitted = False
    handler._missing_video_cache_key_config_warned = False
    handler._cache_publisher = None
    handler._embedding_cache = MultimodalEmbeddingCacheManager(1024 * 1024)
    handler.image_token_id = 42
    handler.video_token_id = None
    handler._max_input_token_id = 41

    content_hash = "7a9bbcb11a898630"
    decoded_metadata = {
        "shape": [4, 4, 3],
        "dtype": "UINT8",
        "content_hash": content_hash,
    }
    decoded_image = Image.new("RGB", (4, 4), (0, 255, 0))
    handler._image_loader = SimpleNamespace(
        load_image_batch=AsyncMock(return_value=[decoded_image])
    )
    handler.encoder = SimpleNamespace(
        _encode=AsyncMock(
            return_value=(
                torch.tensor([1, 2, 2]),
                torch.arange(12, dtype=torch.float32).reshape(4, 3),
                None,
            )
        )
    )

    transfer_future = asyncio.get_running_loop().create_future()
    transfer_future.set_result(None)

    class _EmbeddingSender:
        async def send_embeddings(self, embeddings):
            return (
                TransferRequest(
                    embeddings_shape=list(embeddings.shape),
                    embedding_dtype_str=str(embeddings.dtype),
                    serialized_request={"kind": "test"},
                ),
                transfer_future,
            )

    class _PdWorkerClient:
        def __init__(self):
            self.request = None

        async def round_robin(self, request_json, context=None):
            self.request = json.loads(request_json)

            async def responses():
                yield json.dumps({"token_ids": [7], "finished": True, "text": ""})

            return responses()

    handler.embedding_sender = _EmbeddingSender()
    handler.pd_worker_client = _PdWorkerClient()

    raw_request = {
        "token_ids": [1, handler.image_token_id, 2],
        "stop_conditions": {"max_tokens": 8},
        "sampling_options": {"temperature": 0.0},
        "multi_modal_data": {
            "image_url": [{"Decoded": decoded_metadata}],
        },
    }

    first_outputs = [
        output async for output in handler.generate(raw_request, context=None)
    ]
    second_outputs = [
        output async for output in handler.generate(raw_request, context=None)
    ]

    assert first_outputs == [{"token_ids": [7]}]
    assert second_outputs == first_outputs
    handler._image_loader.load_image_batch.assert_awaited_once_with(
        [{"Decoded": decoded_metadata}]
    )
    handler.encoder._encode.assert_awaited_once_with([decoded_image], Modality.IMAGE)
    assert handler._embedding_cache.get(content_hash) is not None
    assert "bypass the Dynamo embedding cache" not in caplog.text

    pd_request = handler.pd_worker_client.request
    assert pd_request["request"]["token_ids"] == [1, 42, 42, 42, 42, 2]
    assert pd_request["multimodal_inputs"][0]["image_grid_thw"] == [1, 2, 2]
    assert pd_request["multimodal_inputs"][0]["num_mm_tokens"] == 4
    assert "Decoded" not in json.dumps(pd_request)


@pytest.mark.asyncio
@pytest.mark.skipif(Modality is None, reason="SGLang Modality is required")
@pytest.mark.parametrize("failure_stage", ["call", "stream"])
@pytest.mark.parametrize(
    "failure",
    [
        ValueError("worker failed"),
        TypeError("worker failed"),
        InvalidArgument("invalid media"),
        415,
    ],
)
async def test_encode_worker_relay_preserves_client_errors(failure_stage, failure):
    handler = MultimodalEncodeWorkerHandler.__new__(MultimodalEncodeWorkerHandler)
    handler.image_token_id = None
    handler.video_token_id = None
    handler._max_input_token_id = 100
    handler._embedding_cache = None
    handler._extract_media_inputs = Mock(return_value=([], []))
    handler._prepare_image_inputs = AsyncMock(return_value=([], [], {}))
    failures = []

    def fail():
        try:
            if isinstance(failure, int):
                _raise_routed_http_error(
                    failure, "private media detail", routed_engine=False
                )
            raise failure
        except (DynamoException, ValueError, TypeError) as error:
            failures.append(error)
            raise

    async def round_robin(payload, context=None):
        if failure_stage == "call":
            fail()

        async def responses():
            yield json.dumps({"token_ids": [7], "finished": False, "text": ""})
            fail()

        return responses()

    handler.pd_worker_client = SimpleNamespace(round_robin=round_robin)
    expected = (
        RoutedEngineError
        if isinstance(failure, int)
        else InvalidArgument
        if isinstance(failure, InvalidArgument)
        else RuntimeError
    )
    request = {
        "token_ids": [1, 2],
        "stop_conditions": {"max_tokens": 8},
        "sampling_options": {"temperature": 0.0},
    }
    outputs = []
    with pytest.raises(expected) as raised:
        async for output in handler.generate(request, context=None):
            outputs.append(output)
    assert outputs == ([{"token_ids": [7]}] if failure_stage == "stream" else [])
    if expected is RuntimeError:
        assert raised.value.__cause__ is failures[0]
    else:
        assert raised.value is failures[0]


@pytest.mark.asyncio
async def test_encode_worker_rejects_unknown_oov_token_before_loading_media():
    handler = MultimodalEncodeWorkerHandler.__new__(MultimodalEncodeWorkerHandler)
    handler.image_token_id = 32000
    handler.video_token_id = None
    handler._max_input_token_id = 31999
    handler._prepare_image_inputs = AsyncMock()
    raw_request = {
        "token_ids": [1, 32000, 2**32 - 1],
        "stop_conditions": {"max_tokens": 8},
        "sampling_options": {"temperature": 0.0},
        "multi_modal_data": {"image_url": [{"Url": "https://example.com/image.png"}]},
    }

    with pytest.raises(HttpError, match="4294967295"):
        async for _ in handler.generate(raw_request, context=None):
            pass

    handler._prepare_image_inputs.assert_not_awaited()


@pytest.mark.asyncio
async def test_encode_worker_missing_decoded_hash_bypasses_cache_and_warns_once(caplog):
    handler = MultimodalEncodeWorkerHandler.__new__(MultimodalEncodeWorkerHandler)
    handler._decoded_content_hash_warning_emitted = False
    handler._embedding_cache = MultimodalEmbeddingCacheManager(1024 * 1024)
    decoded_metadata = {"shape": [4, 4, 3], "dtype": "UINT8"}
    decoded_image = Image.new("RGB", (4, 4), (0, 0, 255))
    handler._image_loader = SimpleNamespace(
        load_image_batch=AsyncMock(return_value=[decoded_image])
    )

    for _ in range(2):
        (
            image_inputs,
            cache_keys,
            prechecked_entries,
        ) = await handler._prepare_image_inputs([{"Decoded": decoded_metadata}])
        assert image_inputs == [decoded_image]
        assert cache_keys == [None]
        assert prechecked_entries == {}

    warning = "descriptor has a missing or invalid canonical content_hash"
    assert caplog.text.count(warning) == 1
    assert "compatible Dynamo versions" in caplog.text


@pytest.mark.asyncio
async def test_encode_worker_skips_image_cache_keys_when_cache_is_disabled():
    handler = MultimodalEncodeWorkerHandler.__new__(MultimodalEncodeWorkerHandler)
    handler._embedding_cache = None
    handler._decoded_content_hash_warning_emitted = False
    handler._image_loader = None
    handler._url_hash = Mock(side_effect=AssertionError("URL hash must not run"))

    image_inputs, cache_keys, prechecked_entries = await handler._prepare_image_inputs(
        [{"Url": "data:image/png;base64," + "A" * 4096}]
    )

    assert image_inputs == ["data:image/png;base64," + "A" * 4096]
    assert cache_keys == [None]
    assert prechecked_entries == {}
    handler._url_hash.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", ["not-json", {"token_ids": "bad"}, []])
async def test_encode_worker_rejects_malformed_handoff_before_loading(payload):
    handler = MultimodalEncodeWorkerHandler.__new__(MultimodalEncodeWorkerHandler)
    handler._prepare_image_inputs = AsyncMock()

    with pytest.raises(
        RuntimeError, match="Invalid SGLang encode worker handoff"
    ) as error:
        async for _ in handler.generate(payload, context=None):
            pass

    assert isinstance(error.value.__cause__, (ValueError, TypeError))
    handler._prepare_image_inputs.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mm_data",
    [0, [], 1, {"image_url": 1}, {"video_url": 1}],
)
async def test_encode_worker_rejects_malformed_media_groups(mm_data):
    handler = MultimodalEncodeWorkerHandler.__new__(MultimodalEncodeWorkerHandler)
    handler._prepare_image_inputs = AsyncMock()
    request = {
        "token_ids": [1],
        "stop_conditions": {"max_tokens": 8},
        "sampling_options": {"temperature": 0.0},
        "multi_modal_data": mm_data,
    }

    with pytest.raises(RuntimeError):
        async for _ in handler.generate(request, context=None):
            pass
    handler._prepare_image_inputs.assert_not_called()


@pytest.mark.parametrize("mm_data", [None, {}, {"image_url": []}])
def test_encode_worker_keeps_missing_media_client_error(mm_data):
    handler = MultimodalEncodeWorkerHandler.__new__(MultimodalEncodeWorkerHandler)
    with pytest.raises(InvalidArgument):
        handler._extract_media_inputs({"multi_modal_data": mm_data})


def test_encode_worker_keeps_cache_uuid_client_error():
    handler = MultimodalEncodeWorkerHandler.__new__(MultimodalEncodeWorkerHandler)
    with pytest.raises(ValueError, match="Cache UUIDs are supported only"):
        handler._extract_media_inputs({"multi_modal_uuids": {"image": ["cached"]}})


def test_encode_worker_keeps_unsupported_decoded_video_client_error():
    handler = MultimodalEncodeWorkerHandler.__new__(MultimodalEncodeWorkerHandler)
    with pytest.raises(ValueError, match="Frontend-decoded"):
        handler._extract_media_inputs(
            {"multi_modal_data": {"video_url": [{"Decoded": {"shape": [2, 4, 4, 3]}}]}}
        )


def test_encode_worker_keeps_video_url_policy_error(monkeypatch):
    handler = MultimodalEncodeWorkerHandler.__new__(MultimodalEncodeWorkerHandler)
    error = UrlValidationError("video URL is blocked")
    monkeypatch.setattr(encode_module, "extract_media_urls", Mock(side_effect=error))

    with pytest.raises(UrlValidationError) as raised:
        handler._extract_media_inputs({"multi_modal_data": {"video_url": ["blocked"]}})
    assert raised.value is error


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", [ValueError("invalid image"), InvalidArgument("invalid image")]
)
async def test_encode_worker_keeps_image_loading_client_error(error):
    handler = MultimodalEncodeWorkerHandler.__new__(MultimodalEncodeWorkerHandler)
    handler._embedding_cache = None
    handler._image_loader = SimpleNamespace(
        load_image_batch=AsyncMock(side_effect=error)
    )

    with pytest.raises(type(error)) as raised:
        await handler._prepare_image_inputs([{"Decoded": {"shape": [4, 4, 3]}}])
    assert raised.value is error


@pytest.mark.asyncio
@pytest.mark.parametrize("media_key", ["image_url", "video_url"])
async def test_encode_worker_rejects_ambiguous_media_variant(media_key):
    handler = MultimodalEncodeWorkerHandler.__new__(MultimodalEncodeWorkerHandler)
    handler._embedding_cache = None
    handler._decoded_content_hash_warning_emitted = False
    handler._image_loader = None
    request = {
        "multi_modal_data": {
            media_key: [
                {
                    "Url": "https://example.com/media",
                    "Decoded": {"shape": [4, 4, 3], "dtype": "UINT8"},
                }
            ]
        }
    }

    message = f"Unsupported {media_key[:-4]} data variant"
    if media_key == "image_url":
        image_items, _ = handler._extract_media_inputs(request)
        with pytest.raises(RuntimeError, match=message):
            await handler._prepare_image_inputs(image_items)
    else:
        with pytest.raises(RuntimeError, match="Unsupported video_url item"):
            handler._extract_media_inputs(request)


@pytest.mark.asyncio
@pytest.mark.skipif(Modality is None, reason="SGLang Modality is required")
async def test_encode_worker_releases_decoded_image_before_streaming():
    handler = MultimodalEncodeWorkerHandler.__new__(MultimodalEncodeWorkerHandler)
    handler._decoded_content_hash_warning_emitted = False
    handler._missing_video_cache_key_config_warned = False
    handler._cache_publisher = None
    handler._embedding_cache = None
    handler.image_token_id = 42
    handler.video_token_id = None
    handler._max_input_token_id = 41

    class _ImageLoader:
        image_ref = None

        async def load_image_batch(self, items):
            image = Image.new("RGB", (4, 4), (1, 2, 3))
            self.image_ref = weakref.ref(image)
            return [image]

    class _Encoder:
        async def _encode(self, media_inputs, modality):
            assert len(media_inputs) == 1
            assert isinstance(media_inputs[0], Image.Image)
            assert modality == Modality.IMAGE
            return (
                torch.tensor([1, 2, 2]),
                torch.arange(12, dtype=torch.float32).reshape(4, 3),
                None,
            )

    transfer_future = asyncio.get_running_loop().create_future()
    transfer_future.set_result(None)

    class _EmbeddingSender:
        async def send_embeddings(self, embeddings):
            return (
                TransferRequest(
                    embeddings_shape=list(embeddings.shape),
                    embedding_dtype_str=str(embeddings.dtype),
                    serialized_request={"kind": "test"},
                ),
                transfer_future,
            )

    image_loader = _ImageLoader()

    class _PdWorkerClient:
        async def round_robin(self, request_json, context=None):
            gc.collect()
            assert image_loader.image_ref is not None
            assert image_loader.image_ref() is None

            async def responses():
                yield json.dumps({"token_ids": [7], "finished": True, "text": ""})

            return responses()

    handler._image_loader = image_loader
    handler.encoder = _Encoder()
    handler.embedding_sender = _EmbeddingSender()
    handler.pd_worker_client = _PdWorkerClient()

    raw_request = {
        "token_ids": [1, handler.image_token_id, 2],
        "stop_conditions": {"max_tokens": 8},
        "sampling_options": {"temperature": 0.0},
        "multi_modal_data": {
            "image_url": [
                {
                    "Decoded": {
                        "shape": [4, 4, 3],
                        "dtype": "UINT8",
                        "content_hash": "0123456789abcdef",
                    }
                }
            ]
        },
    }

    outputs = [output async for output in handler.generate(raw_request, context=None)]
    assert outputs == [{"token_ids": [7]}]


class _Context:
    id_value: str = "test-request"
    trace_id: str = "test-trace"

    def id(self) -> str:
        return self.id_value

    def is_stopped(self) -> bool:
        return False


def _new_decode_handler(*, enable_frontend_decoding: bool):
    """Build a DecodeWorkerHandler without invoking sgl.Engine.

    Mirrors the pattern in test_sglang_decode_handler.py — bypass __init__ and
    manually set the few attributes the methods we exercise actually read.
    """
    handler = DecodeWorkerHandler.__new__(DecodeWorkerHandler)
    handler.use_sglang_tokenizer = False
    handler.enable_trace = False
    handler.serving_mode = DisaggregationMode.AGGREGATED
    handler.config = SimpleNamespace(
        server_args=SimpleNamespace(served_model_name="test-model"),
        dynamo_args=SimpleNamespace(enable_rl=False),
    )
    handler._default_sampling_params = {}
    handler._routed_experts_kwargs = {}
    handler._enable_frontend_decoding = enable_frontend_decoding
    handler._first_token_source = None
    handler._image_loader = None
    handler._video_loader = None
    handler._mm_hashes_supported = False
    handler._mm_routing_labels_supported = False

    @asynccontextmanager
    async def no_cancellation_monitor(*args, **kwargs):
        async def wait_forever():
            await asyncio.Future()

        task = asyncio.create_task(wait_forever())
        try:
            yield task
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    handler._cancellation_monitor = no_cancellation_monitor

    handler._get_input_param = lambda req: {"input_ids": req.get("token_ids", [])}
    handler._resolve_lora = lambda req: None
    handler._priority_kwargs = lambda priority: {}

    return handler


async def _empty_stream() -> AsyncGenerator[Dict[str, Any], None]:
    if False:  # pragma: no cover — never yields
        yield {}


@pytest.mark.parametrize(("frame_indices", "frame_count"), [([120], 1), ([0, 0], 2)])
def test_frontend_decoded_video_falls_back_to_duration_fps(frame_indices, frame_count):
    frames = np.zeros((frame_count, 4, 4, 3), dtype=np.uint8)
    video = FrontendDecodedVideo(
        frames,
        {"fps": 24.0, "duration": 10.0, "frames_indices": frame_indices},
    )

    assert video.avg_fps == frame_count / 10.0


@pytest.mark.parametrize(
    "metadata",
    [
        {"fps": "bad", "duration": 1.0, "frames_indices": [0, 24]},
        {"fps": 24.0, "duration": [1], "frames_indices": [0, 24]},
        {"fps": 24.0, "duration": 1.0, "frames_indices": [0, "bad"]},
    ],
)
def test_frontend_decoded_video_rejects_invalid_timing_metadata(metadata):
    frames = np.zeros((2, 4, 4, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="timing metadata") as raised:
        FrontendDecodedVideo(frames, metadata)
    assert isinstance(raised.value.__cause__, (TypeError, ValueError))


@pytest.mark.parametrize("fps", [0, -1, float("nan"), float("inf")])
def test_frontend_decoded_video_rejects_invalid_fps(fps):
    frames = np.zeros((2, 4, 4, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="valid fps"):
        FrontendDecodedVideo(frames, {"fps": fps, "frames_indices": [0, 24]})


@pytest.mark.asyncio
async def test_aggregated_fd_off_passes_media_url_strings():
    """Without frontend decoding, media URL items pass through as strings."""
    handler = _new_decode_handler(enable_frontend_decoding=False)

    captured: Dict[str, Any] = {}

    async def fake_async_generate(**kwargs):
        captured.update(kwargs)
        return _empty_stream()

    handler.engine = SimpleNamespace(async_generate=fake_async_generate)

    request = {
        "token_ids": [1, 2, 3],
        "multi_modal_data": {
            "image_url": [{"Url": "https://example.com/a.jpg"}],
            "audio_url": [{"Url": "https://example.com/a.wav"}],
        },
    }

    async for _ in handler.generate(request, _Context()):
        pass

    assert captured["image_data"] == ["https://example.com/a.jpg"]
    assert captured["audio_data"] == ["https://example.com/a.wav"]


@pytest.mark.asyncio
async def test_aggregated_forwards_grouped_mm_hashes_in_sglang_item_order():
    handler = _new_decode_handler(enable_frontend_decoding=False)
    handler._mm_hashes_supported = True
    handler._mm_routing_labels_supported = False
    captured: Dict[str, Any] = {}

    async def fake_async_generate(**kwargs):
        captured.update(kwargs)
        return _empty_stream()

    handler.engine = SimpleNamespace(async_generate=fake_async_generate)
    request = {
        "token_ids": [1, 2, 3],
        "multi_modal_data": {
            "image_url": ["https://example.com/a.jpg"],
            "video_url": ["https://example.com/a.mp4"],
        },
        "extra_args": {
            "mm_hashes_by_modality": {
                "video": ["video-a"],
                "image": ["image-a"],
            }
        },
    }

    async for _ in handler.generate(request, _Context()):
        pass

    assert captured["mm_hashes"] == ["image-a", "video-a"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode",
    [
        DisaggregationMode.AGGREGATED,
        DisaggregationMode.PREFILL,
        DisaggregationMode.DECODE,
    ],
)
@pytest.mark.parametrize(
    "labels_case",
    ["supported", "unsupported", "malformed", "namespace_missing", "events_disabled"],
)
async def test_handlers_forward_scoped_routing_labels(
    mode, labels_case, unused_tcp_port, monkeypatch
):
    handler = (
        _new_prefill_handler()
        if mode == DisaggregationMode.PREFILL
        else _new_decode_handler(enable_frontend_decoding=False)
    )
    handler.serving_mode = mode
    captured: Dict[str, Any] = {}

    async def fake_async_generate(**kwargs):
        if labels_case == "unsupported":
            assert "mm_routing_labels" not in kwargs
        captured.update(kwargs)
        return _empty_stream()

    # Declare the engine's optional arguments; an older engine lacks the labels.
    # The recorder still captures the complete handler call.
    accepted = ["cache_salt"]
    if labels_case != "unsupported":
        accepted.append("mm_routing_labels")
    fake_async_generate.__signature__ = inspect.Signature(
        [
            inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=None)
            for name in accepted
        ]
    )
    engine = SimpleNamespace(
        async_generate=fake_async_generate,
        tokenizer_manager=SimpleNamespace(mm_processor=object()),
    )
    monkeypatch.delenv("SGLANG_MM_SKIP_COMPUTE_HASH", raising=False)
    monkeypatch.setattr(
        _compat,
        "BlockStored",
        SimpleNamespace(
            __struct_fields__=(
                () if labels_case == "namespace_missing" else ("request_cache_salt",)
            )
        ),
    )
    handler.config.serving_mode = mode
    handler.config.dynamo_args.max_output_tokens = None
    handler.config.dynamo_args.use_sglang_tokenizer = False
    handler.config.server_args.kv_events_config = (
        None if labels_case == "events_disabled" else '{"format": "dynamo"}'
    )
    BaseWorkerHandler.__init__(handler, engine, handler.config)
    handler._mm_hashes_supported = False
    salt = "tenant-a"
    request = {
        "token_ids": [1, 2, 3],
        "routing": {"cache_salt": salt},
        "bootstrap_info": {
            "bootstrap_host": "prefill.invalid",
            "bootstrap_port": unused_tcp_port,
            "bootstrap_room": 7,
        },
        "multi_modal_data": {
            "image_url": ["https://example.com/a.jpg"],
            "video_url": ["https://example.com/a.mp4"],
        },
        "extra_args": {
            "mm_hashes_by_modality": {
                "video": ["video-a"],
                "image": ["image-a"] if labels_case != "malformed" else [12],
            }
        },
    }
    routed_request = (
        {"request": request, "sampling_params": {}}
        if mode == DisaggregationMode.PREFILL
        else request
    )
    async for _ in handler.generate(routed_request, _Context()):
        pass

    assert captured["cache_salt"] == salt
    assert captured["image_data"] == ["https://example.com/a.jpg"]
    assert captured["video_data"] == ["https://example.com/a.mp4"]
    if labels_case == "supported":
        assert captured["mm_routing_labels"] == ["image-a", "video-a"]
    else:
        assert "mm_routing_labels" not in captured
    assert "mm_hashes" not in captured


@pytest.mark.asyncio
async def test_aggregated_fd_on_loads_decoded_variants_to_pil():
    """With --frontend-decoding, Decoded items are loaded via ImageLoader and
    forwarded as PIL Images (not strings) to engine.async_generate."""
    handler = _new_decode_handler(enable_frontend_decoding=True)

    decoded_metadata = {
        "shape": [4, 4, 3],
        "dtype": "uint8",
        "agent_metadata": "stub",
        "remote_descriptor": "stub",
    }
    pil_stub = Image.new("RGB", (4, 4), (255, 0, 0))

    image_loader = SimpleNamespace(
        load_image_batch=AsyncMock(return_value=[pil_stub]),
    )
    handler._image_loader = image_loader

    captured: Dict[str, Any] = {}

    async def fake_async_generate(**kwargs):
        captured.update(kwargs)
        return _empty_stream()

    handler.engine = SimpleNamespace(async_generate=fake_async_generate)

    request = {
        "token_ids": [1, 2, 3],
        "image_cache_scope": "session-42",
        "multi_modal_data": {"image_url": [{"Decoded": decoded_metadata}]},
    }

    async for _ in handler.generate(request, _Context()):
        pass

    image_loader.load_image_batch.assert_awaited_once_with(
        [{"Decoded": decoded_metadata}], cache_scope="session-42"
    )
    assert captured["image_data"] == [pil_stub]


@pytest.mark.asyncio
async def test_aggregated_fd_on_loads_decoded_video_frames():
    handler = _new_decode_handler(enable_frontend_decoding=True)
    frames = np.zeros((4, 4, 4, 3), dtype=np.uint8)
    metadata = {
        "fps": 24.0,
        "duration": 10.0,
        "frames_indices": [0, 80, 160, 239],
        "total_num_frames": 240,
    }
    video_loader = SimpleNamespace(
        load_video_batch=AsyncMock(return_value=[(frames, metadata)])
    )
    handler._image_loader = SimpleNamespace(load_image_batch=AsyncMock())
    handler._video_loader = video_loader

    captured: Dict[str, Any] = {}

    async def fake_async_generate(**kwargs):
        captured.update(kwargs)
        return _empty_stream()

    handler.engine = SimpleNamespace(async_generate=fake_async_generate)
    decoded_metadata = {"shape": [2, 4, 4, 3], "dtype": "uint8"}
    request = {
        "token_ids": [1, 2, 3],
        "multi_modal_data": {"video_url": [{"Decoded": decoded_metadata}]},
    }

    async for _ in handler.generate(request, _Context()):
        pass

    video_loader.load_video_batch.assert_awaited_once_with(
        [{"Decoded": decoded_metadata}]
    )
    assert len(captured["video_data"]) == 1
    video = captured["video_data"][0]
    assert isinstance(video, np.ndarray)
    assert video.avg_fps == pytest.approx(72 / 239)
    np.testing.assert_array_equal(video.get_frames_at([0, 1]), frames[[0, 1]])


@pytest.mark.asyncio
async def test_aggregated_fd_on_no_images_passes_none():
    """FD on, but request has no images — image_data must be None (not [])."""
    handler = _new_decode_handler(enable_frontend_decoding=True)
    handler._image_loader = SimpleNamespace(
        load_image_batch=AsyncMock(
            side_effect=AssertionError(
                "load_image_batch must not run when there are no images"
            )
        ),
    )

    captured: Dict[str, Any] = {}

    async def fake_async_generate(**kwargs):
        captured.update(kwargs)
        return _empty_stream()

    handler.engine = SimpleNamespace(async_generate=fake_async_generate)

    request = {"token_ids": [1, 2, 3], "multi_modal_data": {}}

    async for _ in handler.generate(request, _Context()):
        pass

    assert captured["image_data"] is None


class _GenerateRecorder:
    """Stands in for ``sgl.Engine``, recording each ``async_generate`` call.

    ``calls`` holds one keyword-argument dict per call, so a test can assert both
    what reached the engine and that the engine was reached exactly once. The
    ``**kwargs`` signature accepts whatever keyword arguments a call site passes,
    so the recorder stays compatible as those call sites evolve.
    """

    def __init__(self) -> None:
        self.calls: list[Dict[str, Any]] = []

    async def async_generate(
        self, **kwargs: Any
    ) -> AsyncGenerator[Dict[str, Any], None]:
        self.calls.append(kwargs)
        return _empty_stream()


@pytest.fixture
def session_agent_context() -> Dict[str, Any]:
    """Request fields carrying a session id, rebuilt for each test.

    The nested ``agent_context`` mapping reaches the handler by reference, so
    each test needs its own copy.
    """
    return {"agent_context": {"session_id": "s-1"}}


def _enable_session_radix_cache(handler: Any) -> None:
    """Enable the former session-radix path on the test handler.

    The core-contract tests below run with the flag on because that is the most
    demanding state: if any code ever reads the flag again, on is the state that
    would re-enable the removed path. No production code reads it today.
    """
    handler.enable_session_radix_cache = True
    handler.config = SimpleNamespace(
        server_args=SimpleNamespace(
            served_model_name="test-model", enable_session_radix_cache=True
        ),
        dynamo_args=SimpleNamespace(enable_rl=False),
    )


def _new_prefill_handler() -> PrefillWorkerHandler:
    """Build a PrefillWorkerHandler without invoking sgl.Engine."""
    handler = PrefillWorkerHandler.__new__(PrefillWorkerHandler)
    handler.use_sglang_tokenizer = False
    handler.enable_trace = False
    handler.serving_mode = DisaggregationMode.PREFILL
    handler.config = SimpleNamespace(
        server_args=SimpleNamespace(
            served_model_name="test-model",
            enable_strict_thinking=True,
            reasoning_parser="qwen3",
            skip_tokenizer_init=False,
            grammar_backend="xgrammar",
        ),
        dynamo_args=SimpleNamespace(enable_rl=False),
    )
    handler._default_sampling_params = {}
    handler.bootstrap_host = "127.0.0.1"
    handler.bootstrap_port = 1234
    handler._generate_bootstrap_room = lambda: 7
    handler._consume_tasks = set()

    @asynccontextmanager
    async def no_cancellation_monitor(*args, **kwargs):
        async def wait_forever():
            await asyncio.Future()

        task = asyncio.create_task(wait_forever())
        try:
            yield task
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    handler._cancellation_monitor = no_cancellation_monitor

    handler._get_input_param = lambda req: {"input_ids": req.get("token_ids", [])}
    handler._resolve_lora = lambda req: None
    handler._priority_kwargs = lambda priority: {}

    return handler


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode",
    [
        DisaggregationMode.AGGREGATED,
        DisaggregationMode.PREFILL,
        DisaggregationMode.DECODE,
    ],
)
async def test_cache_salt_reaches_engine(mode, unused_tcp_port):
    handler = (
        _new_prefill_handler()
        if mode == DisaggregationMode.PREFILL
        else _new_decode_handler(enable_frontend_decoding=False)
    )
    handler.serving_mode = mode
    recorder = _GenerateRecorder()
    handler.engine = recorder
    request = {
        "token_ids": [1, 2, 3],
        "routing": {"cache_salt": "tenant-a"},
        "extra_args": {"nvext": {"cache_salt": "body-salt"}},
        "bootstrap_info": {
            "bootstrap_host": "prefill.invalid",
            "bootstrap_port": unused_tcp_port,
            "bootstrap_room": 7,
        },
    }
    routed_request = (
        {"request": request, "sampling_params": {}}
        if mode == DisaggregationMode.PREFILL
        else request
    )

    async for _ in handler.generate(routed_request, _Context()):
        pass

    assert len(recorder.calls) == 1
    assert recorder.calls[0]["cache_salt"] == "tenant-a"

    del request["routing"]
    del request["extra_args"]
    async for _ in handler.generate(routed_request, _Context()):
        pass

    assert len(recorder.calls) == 2
    assert "cache_salt" not in recorder.calls[1]


@pytest.mark.asyncio
async def test_aggregated_decode_omits_session_params_for_agent_context(
    session_agent_context: Dict[str, Any],
):
    """Aggregated decode must not turn ``agent_context.session_id`` into
    ``session_params``.
    """
    handler = _new_decode_handler(enable_frontend_decoding=False)
    _enable_session_radix_cache(handler)
    recorder = _GenerateRecorder()
    handler.engine = recorder

    request = {
        "token_ids": [1, 2, 3],
        "multi_modal_data": {},
        **session_agent_context,
    }

    async for _ in handler.generate(request, _Context()):
        pass

    assert len(recorder.calls) == 1
    captured = recorder.calls[0]
    assert captured["input_ids"] == [1, 2, 3]
    assert "session_params" not in captured


@pytest.mark.asyncio
async def test_disaggregated_decode_omits_session_params_for_agent_context(
    session_agent_context: Dict[str, Any],
):
    """Disaggregated decode must not attach ``session_params`` either.

    ``DecodeWorkerHandler.generate`` reaches the engine through a separate
    disaggregated branch, so that call site needs its own coverage.
    """
    handler = _new_decode_handler(enable_frontend_decoding=False)
    handler.serving_mode = DisaggregationMode.DECODE
    _enable_session_radix_cache(handler)
    recorder = _GenerateRecorder()
    handler.engine = recorder

    request = {
        "token_ids": [1, 2, 3],
        "multi_modal_data": {},
        "bootstrap_info": {
            "bootstrap_host": "127.0.0.1",
            "bootstrap_port": 1234,
            "bootstrap_room": 7,
        },
        **session_agent_context,
    }

    async for _ in handler.generate(request, _Context()):
        pass

    assert len(recorder.calls) == 1
    captured = recorder.calls[0]
    assert captured["input_ids"] == [1, 2, 3]
    assert captured["bootstrap_room"] == 7
    assert "session_params" not in captured


@pytest.mark.asyncio
async def test_prefill_omits_session_params_for_agent_context(
    session_agent_context: Dict[str, Any],
):
    """Prefill must not attach ``session_params`` either.

    ``PrefillWorkerHandler.generate`` has its own engine call site, so it needs
    coverage independent of the decode handler.
    """
    handler = _new_prefill_handler()
    _enable_session_radix_cache(handler)
    recorder = _GenerateRecorder()
    handler.engine = recorder

    request = {
        "token_ids": [1, 2, 3],
        "sampling_options": {},
        "stop_conditions": {},
        **session_agent_context,
    }

    async for _ in handler.generate(request, _Context()):
        pass

    assert len(recorder.calls) == 1
    captured = recorder.calls[0]
    assert captured["input_ids"] == [1, 2, 3]
    assert "session_params" not in captured


@pytest.mark.asyncio
async def test_prefill_forwards_thinking_budget_on_first_token():
    handler = _new_prefill_handler()
    recorder = _GenerateRecorder()
    handler.engine = recorder

    request = {
        "token_ids": [1, 2, 3],
        "require_reasoning": True,
        "sampling_options": {},
        "stop_conditions": {"max_thinking_tokens": 0},
    }

    async for _ in handler.generate(request, _Context()):
        pass

    assert len(recorder.calls) == 1
    captured = recorder.calls[0]
    assert captured["sampling_params"] == {
        "custom_params": {"thinking_budget": 0},
        "n": 1,
        "max_new_tokens": 1,
    }
    assert captured["require_reasoning"] is True
