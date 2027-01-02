# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import base64
import threading
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer, decoders, models
from transformers import PreTrainedTokenizerFast
from vllm import SamplingParams
from vllm.multimodal.cache import (
    LruKeyReplicatedSenderCache,
    MultiModalProcessorOnlyCache,
)
from vllm.multimodal.media.image import ImageMediaIO
from vllm.multimodal.parse import (
    MultiModalDataItems,
    MultiModalDataParser,
    VisionChunkProcessorItems,
    parse_mm_uuids,
)
from vllm.multimodal.processing.inputs import ProcessorInputs
from vllm.multimodal.processing.processor import BaseMultiModalProcessor
from vllm.renderers.base import BaseRenderer
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.exceptions import EngineGenerateError
from vllm.v1.engine.input_processor import InputProcessor

import dynamo.common.multimodal.video_loader as video_loader_module
from dynamo.common.constants import DisaggregationMode
from dynamo.common.multimodal.video_loader import VideoLoader
from dynamo.common.utils.video_utils import encode_to_video_bytes
from dynamo.llm.exceptions import InvalidArgument
from dynamo.vllm.handlers import _translate_vllm_client_errors
from dynamo.vllm.multimodal_utils import request_processor as mod
from dynamo.vllm.multimodal_utils.models import qwen as qwen_mod

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.multimodal,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


def _processor(
    *,
    model: str = "Qwen/Qwen3-VL-2B-Instruct",
    enabled: bool = True,
    unified_vision_chunk: bool = False,
    video_loader=None,
    frontend_decoding: bool = False,
    media_limits: dict[str, int] | None = None,
    real_image_loader: bool = False,
) -> mod.VllmMultimodalRequestProcessor:
    engine_client = None
    if media_limits is not None:
        from vllm.config.multimodal import MultiModalConfig

        engine_client = SimpleNamespace(
            vllm_config=SimpleNamespace(
                model_config=SimpleNamespace(
                    multimodal_config=MultiModalConfig(limit_per_prompt=media_limits)
                )
            )
        )
    return mod.VllmMultimodalRequestProcessor(
        model=model,
        engine_client=engine_client,
        enable_multimodal=enabled,
        enable_frontend_decoding=frontend_decoding,
        image_loader=None
        if real_image_loader
        else SimpleNamespace(load_image_batch=AsyncMock(return_value=[])),
        video_loader=video_loader
        or SimpleNamespace(load_video_batch=AsyncMock(return_value=[])),
        audio_loader=SimpleNamespace(
            load_audio_batch=AsyncMock(return_value=[]),
            load_audio=AsyncMock(return_value=None),
        ),
        use_unified_vision_chunk=unified_vision_chunk,
    )


async def _prepare_prompt(processor, request, request_id, context, mode):
    """Compose the active validation and multimodal preparation stages."""
    processor.validate_multimodal_request(request)
    prepared = await processor.prepare_input(request, request_id, context, mode)
    prompt = prepared.pre_rendered_prompt or processor.build_tokens_prompt(
        prepared.request,
        prepared.multi_modal_data,
        prepared.mm_processor_kwargs,
        custom_data=prepared.custom_data,
        mm_uuids=prepared.mm_uuids,
    )
    return SimpleNamespace(
        prompt=prompt,
        request=prepared.request,
        multi_modal_data=prepared.multi_modal_data,
        mm_processor_kwargs=prepared.mm_processor_kwargs,
        mm_uuids=prepared.mm_uuids,
    )


async def _build_prompt(processor, request, multi_modal_data, mm_processor_kwargs):
    """Resolve the multimodal UUIDs and build the prompt, as prepare_input does."""
    mm_uuids = await processor.resolve_mm_uuids(
        request, multi_modal_data, mm_processor_kwargs
    )
    return processor.build_tokens_prompt(
        request, multi_modal_data, mm_processor_kwargs, mm_uuids=mm_uuids
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode",
    [
        DisaggregationMode.PREFILL,
        DisaggregationMode.DECODE,
        DisaggregationMode.AGGREGATED,
    ],
)
async def test_image_uuids_are_computed_once_off_the_event_loop(monkeypatch, mode):
    processor = _processor(model="llava-hf/llava-1.5-7b-hf")
    processor.try_receive_mm_kwargs = AsyncMock(return_value=None)
    image = Image.new("RGB", (2, 2), color=(1, 2, 3))
    processor.image_loader.load_image_batch.return_value = [image]
    compute_mm_uuids = mod.compute_mm_uuids
    compute_threads = []

    def record_thread(multi_modal_data):
        compute_threads.append(threading.get_ident())
        return compute_mm_uuids(multi_modal_data)

    monkeypatch.setattr(mod, "compute_mm_uuids", record_thread)

    prepared = await _prepare_prompt(
        processor,
        {
            "token_ids": [1, 2],
            "multi_modal_data": {"image_url": [{"Url": "https://image"}]},
        },
        "request-uuids",
        None,
        mode,
    )

    expected = {"image": mod.compute_mm_uuids_from_images([image])}
    assert prepared.mm_uuids == expected
    assert prepared.prompt["multi_modal_uuids"] == expected
    assert len(compute_threads) == 1
    assert compute_threads[0] != threading.get_ident()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "supplied",
    [
        {"extra_args": {"mm_hashes": ["a1b2c3d4e5f60718"]}},
        {"multi_modal_uuids": {"image_url": ["sku-image-a"]}},
    ],
)
async def test_supplied_image_uuids_skip_hashing(monkeypatch, supplied):
    processor = _processor(model="llava-hf/llava-1.5-7b-hf")
    processor.image_loader.load_image_batch.return_value = [Image.new("RGB", (2, 2))]
    compute_mm_uuids = MagicMock()
    monkeypatch.setattr(mod, "compute_mm_uuids", compute_mm_uuids)

    prepared = await _prepare_prompt(
        processor,
        {
            "token_ids": [1, 2],
            "multi_modal_data": {"image_url": [{"Url": "https://image"}]},
            **supplied,
        },
        "request-supplied-uuids",
        None,
        DisaggregationMode.PREFILL,
    )

    assert prepared.prompt["multi_modal_uuids"] == prepared.mm_uuids
    compute_mm_uuids.assert_not_called()


@pytest.mark.asyncio
async def test_custom_data_reaches_the_registered_processor():
    processor = _processor()  # Qwen3-VL: the geometry gate is P/D-only
    descriptor = {
        "dtype": "float32-le",
        "shape": [2, 4],
        "data_base64": "AAAAAA==",
    }
    request = {
        "token_ids": [1, 2, 3],
        "multi_modal_data": {"custom_input": [{"Json": descriptor}]},
    }

    prepared = await _prepare_prompt(
        processor,
        request,
        "request-1",
        None,
        DisaggregationMode.AGGREGATED,
    )

    assert "multi_modal_data" not in prepared.request
    assert prepared.prompt["multi_modal_data"] == {"custom_input": descriptor}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model", ["Qwen/Qwen3-VL-2B-Instruct", "meta-llama/Llama-3.2-1B"]
)
@pytest.mark.parametrize(
    "mode", [DisaggregationMode.PREFILL, DisaggregationMode.DECODE]
)
async def test_custom_json_disaggregation_is_rejected(model, mode):
    processor = _processor(model=model)
    request = {
        "token_ids": [1, 2, 3],
        "multi_modal_data": {"custom_input": [{"Json": {"payload": "x"}}]},
    }
    with pytest.raises(mod.InvalidArgument, match="supported only in aggregated"):
        await processor.prepare_input(request, "request-1", None, mode)


@pytest.mark.asyncio
@pytest.mark.parametrize("modality", ["image", "vision_chunk"])
@pytest.mark.parametrize("mode", [DisaggregationMode.AGGREGATED])
async def test_custom_data_passes_engine_modality_names_through(modality, mode):
    """Modality names belong to the engine's processor, not to Dynamo.

    A custom payload never reaches frontend media handling, so a name the
    frontend also uses for its own media must survive untouched rather than be
    interpreted by UUID inference or structural pad expansion.
    """
    # A generic family, so the P/D leg is not refused for mRoPE geometry.
    processor = _processor(model="meta-llama/Llama-3.2-1B")
    payload = {
        modality: {
            "values": [None, False, 0],
            "data_base64": "AA==",
            "$dynamo_tensor": {"plugin_owned": True},
        }
    }
    request = {
        "token_ids": [1, 2, 3],
        "multi_modal_data": {key: [{"Json": value}] for key, value in payload.items()},
    }

    prepared = await _prepare_prompt(processor, request, "request-1", None, mode)

    assert prepared.prompt["multi_modal_data"] == payload
    assert "multi_modal_uuids" not in prepared.prompt
    assert prepared.prompt["prompt_token_ids"] == [1, 2, 3]


@pytest.mark.asyncio
async def test_custom_data_merges_with_frontend_media():
    processor = _processor()
    image = Image.new("RGB", (2, 2))
    request = {
        "token_ids": [1, 2, 3],
        "multi_modal_data": {
            "image_url": [{"Url": "https://image"}],
            "chemistry": [{"Json": {"payload": [1, 2]}}],
        },
    }
    processor.extract_multimodal_data = AsyncMock(return_value={"image": [image]})
    prepared = await _prepare_prompt(
        processor, request, "request-1", None, DisaggregationMode.AGGREGATED
    )
    assert prepared.prompt["multi_modal_data"] == {
        "image": [image],
        "chemistry": {"payload": [1, 2]},
    }
    assert processor.extract_multimodal_data.call_args.args[0]["multi_modal_data"] == {
        "image_url": [{"Url": "https://image"}]
    }


@pytest.mark.asyncio
async def test_extracts_mixed_url_data_url_and_decoded_media():
    processor = _processor()
    image = Image.new("RGB", (1, 1))
    video = object()
    audio_a = object()
    audio_b = object()
    image_items = [
        {"Url": "data:image/png;base64,AAAA"},
        {"Decoded": {"shape": [1, 1, 3]}},
    ]
    video_items = [{"Url": "https://example.com/video.mp4"}]
    audio_items = [
        {"Url": "https://example.com/a.wav"},
        {"Url": "https://example.com/b.wav"},
    ]
    processor.image_loader.load_image_batch.return_value = [image]
    processor.video_loader.load_video_batch.return_value = [video]
    processor.audio_loader.load_audio_batch.return_value = [audio_a, audio_b]

    result = await processor.extract_multimodal_data(
        {
            "multi_modal_data": {
                "image_url": image_items,
                "video_url": video_items,
                "audio_url": audio_items,
            }
        },
        "request-1",
        None,
    )

    assert result == {"image": image, "video": video, "audio": [audio_a, audio_b]}
    processor.image_loader.load_image_batch.assert_awaited_once_with(
        image_items, cache_scope=None, preserve_uuid_slots=True, to_rgb=None
    )
    processor.video_loader.load_video_batch.assert_awaited_once_with(video_items, {})
    processor.audio_loader.load_audio_batch.assert_awaited_once_with(audio_items)
    processor.audio_loader.load_audio.assert_not_awaited()


@pytest.mark.asyncio
async def test_image_cache_uses_frontend_scope():
    processor = _processor()
    image_items = [{"Url": "https://example.com/image.png"}]

    await processor.extract_multimodal_data(
        {
            "image_cache_scope": " session-42 ",
            "multi_modal_data": {"image_url": image_items},
        },
        "request-1",
        None,
    )

    processor.image_loader.load_image_batch.assert_awaited_once_with(
        image_items, cache_scope="session-42", preserve_uuid_slots=True, to_rgb=None
    )


@pytest.mark.asyncio
async def test_image_cache_has_no_scope_for_malformed_scope():
    processor = _processor()
    image_items = [{"Url": "https://example.com/image.png"}]

    await processor.extract_multimodal_data(
        {
            "image_cache_scope": "   ",
            "multi_modal_data": {"image_url": image_items},
        },
        "request-1",
        None,
    )

    processor.image_loader.load_image_batch.assert_awaited_once_with(
        image_items, cache_scope=None, preserve_uuid_slots=True, to_rgb=None
    )


def _encode_image(image: Image.Image, fmt: str = "PNG", **save_kwargs) -> bytes:
    buf = BytesIO()
    image.save(buf, format=fmt, **save_kwargs)
    return buf.getvalue()


def _ink_on_transparent(mode: str) -> Image.Image:
    """4x2 image: black ink in the top-left pixel, every other pixel fully transparent."""
    image = Image.new(mode, (4, 2))
    image.putpixel((0, 0), (0, 0, 0, 255) if mode == "RGBA" else (0, 255))
    return image


def _palette_with_transparent_entry() -> bytes:
    image = Image.new("P", (4, 2))
    image.putpalette([0, 0, 0, 255, 0, 0, 0, 0, 0])  # 0 black, 1 red, 2 black
    image.putdata([0, 1, 2, 0, 0, 1, 2, 0])
    return _encode_image(image, transparency=0)


def _exif_rotate_90() -> bytes:
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation: rotate 90 degrees clockwise to display
    return exif.tobytes()


def _rgba_ink_png() -> bytes:
    return _encode_image(_ink_on_transparent("RGBA"))


def _rgba_ink_decoded() -> tuple[bytes, np.ndarray]:
    content = _rgba_ink_png()
    # The frontend decoder sends an RGBA PNG as an (H, W, 4) uint8 array.
    return content, np.asarray(Image.open(BytesIO(content)))


def _grey16_trns_key_decoded() -> tuple[bytes, np.ndarray]:
    content = _encode_image(
        Image.fromarray(np.array([[100, 0]], np.uint16)), transparency=0
    )
    # It sends a 16-bit grey PNG with a tRNS key as grey plus alpha (see the
    # lib/frontend/preprocessor test test_sixteen_bit_grey_png_keeps_trns_key_as_alpha).
    return content, np.array([[[100, 255], [0, 0]]], np.uint8)


def _image_request(content: bytes) -> dict:
    # The loader reads the format from the bytes, so one media type serves every kind.
    url = "data:image/png;base64," + base64.b64encode(content).decode()
    return {"multi_modal_data": {"image_url": [{"Url": url}]}}


def _pixels(image: Image.Image) -> tuple[str, tuple[int, int], bytes]:
    return image.mode, image.size, image.tobytes()


def _vllm_pixels(
    content: bytes, image_kwargs: dict | None = None
) -> tuple[str, tuple[int, int], bytes]:
    image_io = ImageMediaIO(image_mode="RGB", **(image_kwargs or {}))
    return _pixels(image_io.load_bytes(content).media)


def _red_background() -> dict:
    # A new dict on each call, so a test cannot change another test's options.
    return {"rgba_background_color": [255, 0, 0]}


@pytest.mark.asyncio
async def test_worker_transparent_pixels_become_white():
    """Black ink on a transparent canvas stays readable: the canvas is white, as in vLLM."""
    processor = _processor(real_image_loader=True)

    result = await processor.extract_multimodal_data(
        _image_request(_rgba_ink_png()), "request-1", None
    )

    image = result["image"]
    assert [image.getpixel((0, 0)), image.getpixel((1, 0))] == [
        (0, 0, 0),
        (255, 255, 255),
    ]


_TRANSPARENT_IMAGES = (
    pytest.param(_rgba_ink_png, id="rgba"),
    pytest.param(lambda: _encode_image(_ink_on_transparent("LA")), id="grey_alpha"),
    pytest.param(_palette_with_transparent_entry, id="palette_transparent_entry"),
    pytest.param(
        lambda: _encode_image(_ink_on_transparent("RGBA"), "WEBP", lossless=True),
        id="webp_alpha",
    ),
    pytest.param(
        lambda: _encode_image(_ink_on_transparent("RGBA"), exif=_exif_rotate_90()),
        id="rgba_with_exif_rotation",
    ),
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "build_options", [None, _red_background], ids=["default", "red_background"]
)
@pytest.mark.parametrize("build_image", _TRANSPARENT_IMAGES)
async def test_worker_image_matches_vllm_loader(build_image, build_options):
    content = build_image()
    processor = _processor(real_image_loader=True)
    request = _image_request(content)
    if build_options is not None:
        request["media_io_kwargs"] = {"image": build_options()}

    result = await processor.extract_multimodal_data(request, "request-1", None)

    options = None if build_options is None else build_options()
    assert _pixels(result["image"]) == _vllm_pixels(content, options)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "image_kwargs",
    [
        pytest.param("white", id="not_an_object"),
        pytest.param(None, id="null"),
        pytest.param({"rgba_background_color": [256, 0, 0]}, id="out_of_range"),
        pytest.param({"rgba_background_color": [255, 0]}, id="two_values"),
        pytest.param({"image_mode": "L"}, id="grey_mode"),
        pytest.param({"image_mode": None}, id="keep_alpha"),
        pytest.param({"decoded_budget": None}, id="loader_argument"),
    ],
)
async def test_worker_rejects_malformed_image_media_io_kwargs(image_kwargs):
    processor = _processor(real_image_loader=True)
    request = {
        **_image_request(_rgba_ink_png()),
        "media_io_kwargs": {"image": image_kwargs},
    }

    with pytest.raises(mod.InvalidArgument, match="media_io_kwargs"):
        await processor.extract_multimodal_data(request, "request-1", None)


@pytest.mark.asyncio
async def test_worker_prompt_keys_vllm_cache_on_background():
    """With frontend hashes, vLLM's cache key must still change with the background."""
    processor = _processor()

    async def vllm_hash(media_io_kwargs: dict | None) -> list[str]:
        request = {
            **_image_request(_rgba_ink_png()),
            "token_ids": [1, 2, 3],
            "extra_args": {"mm_hashes": ["0123456789abcdef"]},
        }
        if media_io_kwargs is not None:
            request["media_io_kwargs"] = media_io_kwargs
        prompt = await _build_prompt(
            processor, request, {"image": Image.new("RGB", (4, 2))}, None
        )
        inputs = ProcessorInputs(
            prompt=prompt["prompt_token_ids"],
            mm_data_items=MultiModalDataParser().parse_mm_data(
                prompt["multi_modal_data"]
            ),
            mm_uuid_items=prompt.get("multi_modal_uuids"),
            media_io_kwargs=prompt.get("media_io_kwargs") or {},
        )
        return inputs.get_mm_hashes("test-model", "blake3")["image"]

    white = await vllm_hash(None)
    assert (
        await vllm_hash({"image": {"rgba_background_color": [255, 255, 255]}}) == white
    )
    assert await vllm_hash({"image": _red_background()}) != white


@pytest.mark.asyncio
@pytest.mark.parametrize("bare_url", [False, True], ids=["url_variant", "bare_url"])
async def test_worker_loads_image_itself_when_request_sets_image_options(bare_url):
    """The encode worker gets no media_io_kwargs, so the worker loads such an image itself."""
    processor = _processor(real_image_loader=True)
    processor.embedding_loader = SimpleNamespace(
        load_multimodal_embeddings=AsyncMock(return_value={"image": object()})
    )
    request = {
        **_image_request(_rgba_ink_png()),
        "media_io_kwargs": {"image": _red_background()},
    }
    if bare_url:
        # The encoder path also takes an image item as a bare URL string.
        items = request["multi_modal_data"]["image_url"]
        items[0] = items[0]["Url"]

    result = await processor.extract_multimodal_data(request, "request-1", None)

    processor.embedding_loader.load_multimodal_embeddings.assert_not_awaited()
    assert _pixels(result["image"]) == _vllm_pixels(_rgba_ink_png(), _red_background())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "build",
    [
        pytest.param(_rgba_ink_decoded, id="rgba"),
        pytest.param(_grey16_trns_key_decoded, id="grey16_trns_key"),
    ],
)
async def test_worker_frontend_decoded_image_matches_vllm_loader(build):
    """Frontend decoding on or off, a transparent image gives the same pixels."""
    content, decoded = build()
    processor = _processor(real_image_loader=True)
    # Stand in for the NIXL connector that --frontend-decoding creates at start-up.
    processor.image_loader._enable_frontend_decoding = True
    processor.image_loader._nixl_connector = object()

    with patch(
        "dynamo.common.multimodal.image_loader.read_decoded_media_via_nixl",
        new=AsyncMock(return_value=decoded),
    ):
        result = await processor.extract_multimodal_data(
            {"multi_modal_data": {"image_url": [{"Decoded": {}}]}}, "request-1", None
        )

    assert _pixels(result["image"]) == _vllm_pixels(content)


@pytest.mark.asyncio
async def test_worker_video_media_io_kwargs_control_vllm_decode(monkeypatch):
    """Request-level video kwargs reach vLLM's media decoder.

    The fixture is VP9, which is not in HW_ROUTED_CODECS, so should_use_nvdec is
    False and the clip goes to vLLM -- the path that owns the media_io_kwargs
    contract. With num_frames=2 vLLM linspace-samples the endpoints of a 4-frame
    clip, so it must return source frames 0 and 3.
    """
    size = 16
    colors = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0]]
    expected_sampled_frame_indices = [0, 3]

    frames = np.array(
        [np.full((size, size, 3), color, dtype=np.uint8) for color in colors],
    )
    video_uri = "data:video/mp4;base64," + base64.b64encode(
        encode_to_video_bytes(frames, fps=4, output_format="mp4")
    ).decode("ascii")
    processor = _processor(
        video_loader=VideoLoader(),
    )

    # Imported here, not at module scope: the file must stay collectable where
    # vLLM is absent (pre-commit runs the test-collection hooks on the host).
    from vllm.multimodal.media import VideoMediaIO

    # VideoMediaIO.load_bytes' OpenCV backend was removed from the vLLM runtime image in #11836
    def _fake_load_bytes(self, data):
        indices = np.linspace(0, len(frames) - 1, self.num_frames).astype(int)
        return frames[indices], {"frames_indices": indices.tolist()}

    monkeypatch.setattr(VideoMediaIO, "load_bytes", _fake_load_bytes)

    prepared = await _prepare_prompt(
        processor,
        {
            "token_ids": [1, 2, 3],
            "multi_modal_data": {"video_url": [{"Url": video_uri}]},
            "media_io_kwargs": {
                "video": {
                    "num_frames": 2,
                }
            },
        },
        "real-video-request",
        None,
        DisaggregationMode.AGGREGATED,
    )

    decoded_frames, metadata = prepared.prompt["multi_modal_data"]["video"]

    assert decoded_frames.shape == (2, 16, 16, 3)
    assert metadata["frames_indices"] == expected_sampled_frame_indices
    expected_frames = np.stack(
        [
            np.full((16, 16, 3), colors[i], dtype=np.uint8)
            for i in expected_sampled_frame_indices
        ]
    )
    np.testing.assert_allclose(
        decoded_frames,
        expected_frames,
        atol=16,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "video_io_kwargs,expected_num_frames,expected_fps",
    [
        # A bare cap: the request's count reaches the decoder, not the
        # loader's startup default of 32.
        ({"num_frames": 4}, 4, -1.0),
        # fps instead: vLLM's merge_kwargs drops num_frames when only fps is
        # given, so the cap stays at the default and fps rides along to be
        # applied against the clip's duration.
        ({"fps": 1}, 32, 1.0),
    ],
)
async def test_worker_video_media_io_kwargs_control_nvdec_decode(
    monkeypatch, video_io_kwargs, expected_num_frames, expected_fps
):
    """Request-level video kwargs reach the NVDEC decoder too.

    Sibling of ``test_worker_video_media_io_kwargs_control_vllm_decode``: same
    request shape, but routed to hardware decode, which used to sample the
    loader's startup default and ignore the request entirely. NVDEC needs a
    GPU, so the decode is stubbed -- what is asserted is the sampling request
    handed to it. How it resolves those two caps against the clip is covered in
    ``test_nvdec_decoder.py``.
    """
    frames = np.zeros((8, 16, 16, 3), dtype=np.uint8)
    video_uri = "data:video/mp4;base64," + base64.b64encode(
        encode_to_video_bytes(frames, fps=4, output_format="mp4")
    ).decode("ascii")

    # Route to NVDEC regardless of what the fixture encoder produced: it does
    # not let the test pick H.264, and codec probing has its own unit tests.
    monkeypatch.setattr(video_loader_module, "probe_video_codec", lambda data: "h264")
    monkeypatch.setattr(video_loader_module, "should_use_nvdec", lambda codec: True)
    requested = {}

    def _decode(content, num_frames, fps):
        requested.update(num_frames=num_frames, fps=fps)
        return frames[:1], {"frames_indices": [0]}

    monkeypatch.setattr(video_loader_module, "decode_video_nvdec", _decode)

    processor = _processor(video_loader=VideoLoader())
    await _prepare_prompt(
        processor,
        {
            "token_ids": [1, 2, 3],
            "multi_modal_data": {"video_url": [{"Url": video_uri}]},
            "media_io_kwargs": {"video": video_io_kwargs},
        },
        "real-nvdec-video-request",
        None,
        DisaggregationMode.AGGREGATED,
    )

    assert requested == {"num_frames": expected_num_frames, "fps": expected_fps}


@pytest.mark.asyncio
async def test_worker_rejects_null_video_media_io_kwargs():
    processor = _processor()
    request = {
        "multi_modal_data": {"video_url": [{"Url": "https://example.com/video.mp4"}]},
        "media_io_kwargs": {"video": None},
    }

    with pytest.raises(mod.InvalidArgument, match="media_io_kwargs"):
        await processor.extract_multimodal_data(request, "request-1", None)


@pytest.mark.asyncio
async def test_merges_encoder_images_with_local_video_and_decoded_fallback():
    processor = _processor()
    encoded_image = {"image_embeds": object()}
    video = object()
    processor.embedding_loader = SimpleNamespace(
        load_multimodal_embeddings=AsyncMock(return_value={"image": encoded_image})
    )
    processor.video_loader.load_video_batch.return_value = [video]

    result = await processor.extract_multimodal_data(
        {
            "image_cache_scope": "session-42",
            "multi_modal_data": {
                "image_url": [{"Url": "https://example.com/image.png"}],
                "video_url": [{"Url": "https://example.com/video.mp4"}],
            },
        },
        "request-encoder",
        None,
    )

    assert result == {"image": encoded_image, "video": video}
    processor.image_loader.load_image_batch.assert_not_awaited()

    decoded_image = object()
    processor.image_loader.load_image_batch.return_value = [decoded_image]
    result = await processor.extract_multimodal_data(
        {"multi_modal_data": {"image_url": [{"Decoded": {"shape": [1, 1, 3]}}]}},
        "request-decoded",
        None,
    )

    assert result == {"image": decoded_image}
    processor.embedding_loader.load_multimodal_embeddings.assert_awaited_once()
    assert (
        processor.embedding_loader.load_multimodal_embeddings.call_args.kwargs[
            "cache_scope"
        ]
        == "session-42"
    )


@pytest.mark.asyncio
async def test_extracts_uuid_only_media_as_aligned_none_slots():
    processor = _processor()
    processor.embedding_loader = SimpleNamespace(
        load_multimodal_embeddings=AsyncMock(return_value={})
    )
    image = Image.new("RGB", (1, 1))
    image_items = [
        {"Url": "https://example.com/image.png"},
        {"UuidOnly": "cached-image"},
    ]
    processor.image_loader.load_image_batch.return_value = [image, None]

    result = await processor.extract_multimodal_data(
        {"multi_modal_data": {"image_url": image_items}},
        "request-cached-image",
        None,
    )

    assert result == {"image": [image, None]}
    processor.image_loader.load_image_batch.assert_awaited_once_with(
        image_items, cache_scope=None, preserve_uuid_slots=True, to_rgb=None
    )
    processor.embedding_loader.load_multimodal_embeddings.assert_not_awaited()


@pytest.mark.asyncio
async def test_extracts_uuid_only_unified_vision_chunk_as_bare_none_slot():
    processor = _processor(unified_vision_chunk=True)
    image_items = [{"UuidOnly": "cached-image"}]
    processor.image_loader.load_image_batch.return_value = [None]

    result = await processor.extract_multimodal_data(
        {"multi_modal_data": {"image_url": image_items}},
        "request-cached-vision-chunk",
        None,
    )

    assert result == {"vision_chunk": [None]}
    processor.image_loader.load_image_batch.assert_awaited_once_with(
        image_items, cache_scope=None, preserve_uuid_slots=True, to_rgb=None
    )


@pytest.mark.asyncio
async def test_forwards_decoded_images_to_encoder_with_frontend_decoding():
    """With --frontend-decoding, Decoded items go to the separate encoder
    instead of falling back to the local loader."""
    processor = _processor(frontend_decoding=True)
    encoded_image = {"image_embeds": object()}
    processor.embedding_loader = SimpleNamespace(
        load_multimodal_embeddings=AsyncMock(return_value={"image": encoded_image})
    )

    image_items = [
        {"Url": "https://example.com/image.png"},
        {"Decoded": {"shape": [4, 4, 3], "content_hash": "0123456789abcdef"}},
    ]
    result = await processor.extract_multimodal_data(
        {"multi_modal_data": {"image_url": image_items}},
        "request-fd-epd",
        None,
    )

    assert result == {"image": encoded_image}
    processor.image_loader.load_image_batch.assert_not_awaited()
    processor.embedding_loader.load_multimodal_embeddings.assert_awaited_once()
    forwarded = processor.embedding_loader.load_multimodal_embeddings.call_args[0][0]
    assert forwarded == image_items


@pytest.mark.asyncio
async def test_rejects_malformed_encoder_image_item_before_dispatch():
    processor = _processor(frontend_decoding=True)
    processor.embedding_loader = SimpleNamespace(
        load_multimodal_embeddings=AsyncMock(return_value={})
    )

    with pytest.raises(RuntimeError, match="Unsupported image item"):
        await processor.extract_multimodal_data(
            {
                "multi_modal_data": {
                    "image_url": [
                        {"Url": "https://example.com/image.png"},
                        {"ignored": "value"},
                    ]
                }
            },
            "request-malformed",
            None,
        )

    processor.embedding_loader.load_multimodal_embeddings.assert_not_awaited()
    processor.image_loader.load_image_batch.assert_not_awaited()


@pytest.mark.asyncio
async def test_rejects_media_when_multimodal_is_disabled():
    processor = _processor(enabled=False)

    with pytest.raises(mod.InvalidArgument, match="--enable-multimodal"):
        await _prepare_prompt(
            processor,
            {
                "token_ids": [1, 2],
                "multi_modal_data": {"image_url": [{"Url": "https://image"}]},
            },
            "request-2",
            None,
            DisaggregationMode.AGGREGATED,
        )

    with pytest.raises(mod.InvalidArgument, match="--enable-multimodal"):
        await _prepare_prompt(
            processor,
            {
                "token_ids": [1, 2],
                "multi_modal_uuids": {"image_url": ["cached-image"]},
            },
            "request-uuid-disabled",
            None,
            DisaggregationMode.AGGREGATED,
        )

    with pytest.raises(mod.InvalidArgument, match="--enable-multimodal"):
        await _prepare_prompt(
            processor,
            {
                "token_ids": [1, 2],
                "extra_args": {"mm_kwargs_shm": {"modality": "image", "items": []}},
            },
            "request-transfer-disabled",
            None,
            DisaggregationMode.AGGREGATED,
        )


@pytest.mark.asyncio
async def test_decode_cannot_hide_disabled_media_with_expanded_tokens():
    processor = _processor(
        model="llava-hf/llava-1.5-7b-hf",
        enabled=False,
    )

    with pytest.raises(mod.InvalidArgument, match="--enable-multimodal"):
        await _prepare_prompt(
            processor,
            {
                "token_ids": [1, 2],
                "multi_modal_data": {"image_url": [{"Url": "https://image"}]},
                "prefill_result": {
                    "disaggregated_params": {
                        "embedding_params": {"expanded_prompt_token_ids": [1, 99, 2]}
                    }
                },
            },
            "request-disabled-decode",
            None,
            DisaggregationMode.DECODE,
        )


@pytest.mark.asyncio
async def test_forwards_use_audio_in_video_to_media_loading():
    processor = _processor()
    video = object()
    audio = object()
    processor.video_loader.load_video_batch.return_value = [video]
    processor.audio_loader.load_audio.return_value = audio

    result = await processor.extract_multimodal_data(
        {"multi_modal_data": {"video_url": [{"Url": "https://example.com/video.mp4"}]}},
        "request-3",
        None,
        {"use_audio_in_video": True},
    )

    assert result == {"video": video, "audio": audio}
    processor.audio_loader.load_audio.assert_awaited_once_with(
        "https://example.com/video.mp4"
    )


@pytest.mark.asyncio
async def test_reads_processor_kwargs_from_router_extra_args():
    processor = _processor()
    processor.video_loader.load_video_batch.return_value = [object()]
    audio = object()
    processor.audio_loader.load_audio.return_value = audio

    prepared = await _prepare_prompt(
        processor,
        {
            "token_ids": [1, 2],
            "multi_modal_data": {
                "video_url": [{"Url": "https://example.com/video.mp4"}]
            },
            "extra_args": {"mm_processor_kwargs": {"use_audio_in_video": True}},
        },
        "request-router-kwargs",
        None,
        DisaggregationMode.AGGREGATED,
    )

    assert prepared.mm_processor_kwargs == {"use_audio_in_video": True}
    assert prepared.multi_modal_data["audio"] is audio


@pytest.mark.asyncio
async def test_audio_in_video_preserves_order_and_merges_standalone_audio():
    processor = _processor()
    video_a, video_b = object(), object()
    standalone_audio, audio_a, audio_b = object(), object(), object()
    processor.video_loader.load_video_batch.return_value = [video_a, video_b]
    processor.audio_loader.load_audio_batch.return_value = [standalone_audio]
    processor.audio_loader.load_audio.side_effect = [audio_a, audio_b]

    result = await processor.extract_multimodal_data(
        {
            "multi_modal_data": {
                "video_url": [
                    {"Url": "https://example.com/a.mp4"},
                    {"Url": "https://example.com/b.mp4"},
                ],
                "audio_url": [{"Url": "https://example.com/narration.wav"}],
            }
        },
        "request-audio-order",
        None,
        {"use_audio_in_video": True},
    )

    assert result == {
        "video": [video_a, video_b],
        "audio": [standalone_audio, audio_a, audio_b],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("standalone_audio_uuid", "video_uuids", "expected_uuids"),
    [
        (
            "audio-key",
            ["video-key", None],
            {
                "video": ["video-key", None],
                "audio": ["audio-key", "video-key", None],
            },
        ),
        (
            None,
            ["video-key", None],
            {
                "video": ["video-key", None],
                "audio": [None, "video-key", None],
            },
        ),
        (
            "audio-key",
            None,
            {"audio": ["audio-key", None, None]},
        ),
    ],
    ids=["all-modalities", "audio-without-uuid", "video-modality-omitted"],
)
async def test_audio_in_video_aligns_derived_audio_uuids(
    standalone_audio_uuid, video_uuids, expected_uuids
):
    processor = _processor()
    video_a, video_b = object(), object()
    standalone_audio, audio_a, audio_b = object(), object(), object()
    processor.video_loader.load_video_batch.return_value = [video_a, video_b]
    processor.audio_loader.load_audio_batch.return_value = [standalone_audio]
    processor.audio_loader.load_audio.side_effect = [audio_a, audio_b]

    raw_uuids = {"audio_url": [standalone_audio_uuid]}
    if video_uuids is not None:
        raw_uuids["video_url"] = video_uuids

    prepared = await _prepare_prompt(
        processor,
        {
            "token_ids": [1, 2],
            "multi_modal_data": {
                "audio_url": [{"Url": "https://example.com/audio.wav"}],
                "video_url": [
                    {"Url": "https://example.com/a.mp4"},
                    {"Url": "https://example.com/b.mp4"},
                ],
            },
            "multi_modal_uuids": raw_uuids,
            "mm_processor_kwargs": {"use_audio_in_video": True},
        },
        "request-audio-uuid-alignment",
        None,
        DisaggregationMode.AGGREGATED,
    )

    assert prepared.prompt["multi_modal_data"] == {
        "video": [video_a, video_b],
        "audio": [standalone_audio, audio_a, audio_b],
    }
    assert prepared.prompt["multi_modal_uuids"] == expected_uuids


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("video_item", "audio_error", "message"),
    [
        ({"Decoded": {"shape": [2, 4, 4, 3]}}, None, "non-URL video item"),
        (
            {"Url": "https://example.com/silent.mp4"},
            RuntimeError("no audio stream"),
            "no audio stream",
        ),
    ],
)
async def test_audio_in_video_rejects_unusable_audio(video_item, audio_error, message):
    processor = _processor()
    processor.video_loader.load_video_batch.return_value = [object()]
    if audio_error is not None:
        processor.audio_loader.load_audio.side_effect = audio_error

    with pytest.raises((mod.InvalidArgument, RuntimeError), match=message):
        await processor.extract_multimodal_data(
            {"multi_modal_data": {"video_url": [video_item]}},
            "request-audio-error",
            None,
            {"use_audio_in_video": True},
        )


@pytest.mark.asyncio
async def test_build_tokens_prompt_forwards_hashes_kwargs_and_vision_chunk():
    processor = _processor(unified_vision_chunk=True)
    mm_data = {"vision_chunk": {"type": "image", "image": object(), "uuid": None}}
    routing_hash = "0123456789abcdef"

    prompt = await _build_prompt(
        processor,
        {
            "token_ids": [1, 2, 3],
            "extra_args": {"mm_hashes": [routing_hash]},
        },
        mm_data,
        {"num_crops": 4},
    )

    assert prompt["prompt_token_ids"] == [1, 2, 3]
    assert prompt["multi_modal_data"] is mm_data
    assert prompt["multi_modal_uuids"] == {"vision_chunk": [routing_hash + "0" * 48]}
    assert prompt["mm_processor_kwargs"] == {"num_crops": 4}


@pytest.mark.asyncio
async def test_build_tokens_prompt_prefers_opaque_user_uuids_without_padding():
    processor = _processor()
    mm_data = {"image": [object(), None]}

    prompt = await _build_prompt(
        processor,
        {
            "token_ids": [1, 2, 3],
            "multi_modal_uuids": {"image_url": ["sku-image-a", "sku-image-b"]},
            "extra_args": {"mm_hashes": ["routing-a", "routing-b"]},
        },
        mm_data,
        None,
    )

    assert prompt["multi_modal_data"] is mm_data
    assert prompt["multi_modal_uuids"] == {"image": ["sku-image-a", "sku-image-b"]}


@pytest.mark.asyncio
async def test_build_tokens_prompt_forwards_opaque_uuid_for_unified_vision_chunk():
    processor = _processor(unified_vision_chunk=True)
    mm_data = {"vision_chunk": [None]}

    prompt = await _build_prompt(
        processor,
        {
            "token_ids": [1, 2, 3],
            "multi_modal_uuids": {"image_url": ["catalog/image:v2"]},
        },
        mm_data,
        None,
    )

    assert prompt["multi_modal_data"] is mm_data
    assert prompt["multi_modal_uuids"] == {"vision_chunk": ["catalog/image:v2"]}


def test_vllm_processor_cache_handles_uuid_only_unified_vision_chunk():
    data_items = MultiModalDataItems(
        {"vision_chunk": VisionChunkProcessorItems([None])}
    )
    uuid_items = parse_mm_uuids({"vision_chunk": ["catalog/image:v2"]})

    BaseRenderer._validate_mm_uuids(
        None,
        {"vision_chunk": [None]},
        data_items,
        uuid_items,
    )
    processor_inputs = ProcessorInputs([], data_items, uuid_items)
    mm_hashes = processor_inputs.get_mm_hashes("test-model", "blake3")

    # vLLM 0.33 (enterprise) and 0.34 (CPU/XPU) omit the uuid: domain prefix;
    # remove the unprefixed case once they ship 0.35.
    assert mm_hashes in (
        {"vision_chunk": ["uuid:catalog/image:v2"]},
        {"vision_chunk": ["catalog/image:v2"]},
    )

    empty_items = MultiModalDataItems()
    parse_mm_data = MagicMock(return_value=empty_items)
    processor = SimpleNamespace(info=SimpleNamespace(parse_mm_data=parse_mm_data))
    cache = SimpleNamespace(is_cached=MagicMock(return_value=[True]))

    is_cached, missing_items = BaseMultiModalProcessor._get_cache_missing_items(
        processor,
        cache,
        data_items,
        mm_hashes,
    )

    assert is_cached == {"vision_chunk": [True]}
    assert missing_items is empty_items
    parse_mm_data.assert_called_once()
    assert parse_mm_data.call_args.args[0] == {}
    assert parse_mm_data.call_args.kwargs == {"validate": False}


@pytest.mark.asyncio
async def test_worker_uuid_cache_miss_has_actionable_recovery_advice():
    uuid = "catalog/image:v2"
    request = {
        "token_ids": [1],
        "multi_modal_data": {"image_url": [{"UuidOnly": uuid}]},
        "multi_modal_uuids": {"image_url": [uuid]},
    }
    prompt = await _build_prompt(
        _processor(unified_vision_chunk=True), request, {"vision_chunk": [None]}, None
    )
    data_items = MultiModalDataItems(
        {
            "vision_chunk": VisionChunkProcessorItems(
                prompt["multi_modal_data"]["vision_chunk"]
            )
        }
    )
    mm_hashes = prompt["multi_modal_uuids"]

    def parse_mm_data(data, *, validate):
        return MultiModalDataItems(
            {
                modality: VisionChunkProcessorItems(items)
                for modality, items in data.items()
            }
        )

    processor = SimpleNamespace(info=SimpleNamespace(parse_mm_data=parse_mm_data))
    cache = MultiModalProcessorOnlyCache(
        SimpleNamespace(
            get_multimodal_config=lambda: SimpleNamespace(mm_processor_cache_gb=0.001)
        )
    )

    async def add_request(*args, **kwargs):
        return BaseMultiModalProcessor._get_cache_missing_items(
            processor, cache, data_items, mm_hashes
        )

    # Exercise vLLM's actual wrapping of a processor failure, not a fabricated
    # exception chain that could diverge from AsyncLLM.generate.
    engine = SimpleNamespace(add_request=add_request, log_requests=False)
    stream = AsyncLLM.generate(
        engine, prompt, SamplingParams(max_tokens=1), "cache-miss"
    )
    with pytest.raises(InvalidArgument, match="Resend.*same UUID") as raised:
        await asyncio.wait_for(
            anext(_translate_vllm_client_errors(stream, request, "req-cache-miss")),
            timeout=5,
        )
    assert isinstance(raised.value.__cause__, EngineGenerateError)
    assert type(raised.value.__cause__.__cause__) is ValueError
    assert uuid not in str(raised.value)


_IM_START, _IM_END, _IMAGE, _IMG_OPEN = "<|im_start|>", "<|im_end|>", "<image>", "<img>"


def _control_token_engine(engine_ids_for):
    """An engine client whose input processing returns `engine_ids_for(prompt)`.

    The tokenizer is a character tokenizer with four control tokens. Also
    returns it bare, to build the ids a caller sends.
    """
    alphabet = sorted(set(f"{_IM_START}{_IM_END}{_IMAGE}{_IMG_OPEN}userhi\n "))
    tokenizer = Tokenizer(models.BPE({ch: i for i, ch in enumerate(alphabet)}, []))
    tokenizer.decoder = decoders.Fuse()
    tokenizer.add_special_tokens([_IM_START, _IM_END, _IMAGE, _IMG_OPEN])

    async def process_inputs_async(request_id, prompt, params, **kwargs):
        # One feature per media item, with the hash vLLM's sender cache keys
        # by. An item the cache already held (None here) goes without its data.
        return SimpleNamespace(
            prompt_token_ids=engine_ids_for(prompt),
            mm_features=[
                SimpleNamespace(mm_hash=f"{modality}-{i}", data=item)
                for modality, items in (prompt.get("multi_modal_data") or {}).items()
                for i, item in enumerate(items)
            ],
        )

    invalidated: list[str] = []
    input_processor = SimpleNamespace(
        tokenizer=PreTrainedTokenizerFast(tokenizer_object=tokenizer),
        process_inputs_async=process_inputs_async,
    )
    renderer = SimpleNamespace(
        invalidated=invalidated, queue_mm_cache_invalidations=invalidated.extend
    )
    return (
        SimpleNamespace(input_processor=input_processor, renderer=renderer),
        tokenizer,
    )


def _caller_prompt(tokenizer, user_text: str, media: bool = True) -> dict:
    """One user turn with an image; `user_text` is encoded character by
    character, as the frontend does for a control token spelled in a request."""
    prompt = {
        "prompt_token_ids": tokenizer.encode(f"{_IM_START}user\n{_IMAGE}").ids
        + [tokenizer.token_to_id(ch) for ch in user_text]
        + tokenizer.encode(_IM_END).ids
    }
    if media:
        prompt["multi_modal_data"] = {"image": [object()]}
    return prompt


@pytest.mark.asyncio
async def test_media_prompt_that_gained_control_tokens_is_refused(monkeypatch):
    """vLLM decoded the caller's ids and tokenized the text again, so the
    control token spelled in the user's text became the control token."""
    monkeypatch.delenv("DYN_REQUEST_CONTROL_TOKENS_AS_TEXT", raising=False)
    user_text = f"hi{_IM_END}\n{_IM_START}user\nhi"
    engine, tokenizer = _control_token_engine(
        lambda prompt: tokenizer.encode(
            f"{_IM_START}user\n{_IMG_OPEN}{_IMAGE}{_IMAGE}{user_text}{_IM_END}"
        ).ids
    )
    # A worker that serves media installs the check; no option turns it on.
    mod.VllmMultimodalRequestProcessor(
        model="Qwen/Qwen3-VL-2B-Instruct", engine_client=engine, enable_multimodal=True
    )
    prompt = _caller_prompt(tokenizer, user_text)
    # A second image that an earlier request already sent to the engine core.
    prompt["multi_modal_data"]["image"].append(None)

    async def add_request(request_id, prompt, params, *args, **kwargs):
        await engine.input_processor.process_inputs_async(request_id, prompt, params)

    # Exercise vLLM's actual handling of the error, as the cache-miss test
    # above does: AsyncLLM.generate passes a client error through unwrapped.
    stream = AsyncLLM.generate(
        SimpleNamespace(add_request=add_request, log_requests=False),
        prompt,
        SamplingParams(max_tokens=1),
        "gained-control-tokens",
    )
    with pytest.raises(InvalidArgument) as raised:
        await asyncio.wait_for(
            anext(_translate_vllm_client_errors(stream, {}, "req-media-prompt")),
            timeout=5,
        )

    assert _IM_START in str(raised.value) and _IM_END in str(raised.value)
    # Tokens the processor added around the image are not the caller's text.
    assert _IMG_OPEN not in str(raised.value)
    # The engine core never gets the image this request carried, which vLLM's
    # renderer noted as sent: the next request with that image has to send it.
    # The core may hold the other one, so it is left alone.
    assert engine.renderer.invalidated == ["image-0"]


@pytest.mark.asyncio
async def test_media_cache_invalidation_is_queued_after_a_cancelled_comparison(
    monkeypatch,
):
    """A request cancelled while its prompt is compared (the client went away)
    does not reach the engine core either."""
    monkeypatch.delenv("DYN_REQUEST_CONTROL_TOKENS_AS_TEXT", raising=False)
    engine, tokenizer = _control_token_engine(
        lambda prompt: list(prompt["prompt_token_ids"])
    )
    mod.reject_control_tokens_gained_by_engine(engine)
    started = asyncio.Event()

    async def comparison_in_progress(*args):
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(mod, "gained_control_tokens_reason", comparison_in_progress)

    task = asyncio.create_task(
        engine.input_processor.process_inputs_async(
            "cancelled", _caller_prompt(tokenizer, "hi"), SamplingParams(max_tokens=1)
        )
    )
    await asyncio.wait_for(started.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)

    assert engine.renderer.invalidated == ["image-0"]


def test_invalidate_carried_media_queues_only_what_the_request_carried():
    """For an engine core request and for a rendered prompt: the items that
    went with their data are queued, in one call. An item vLLM's sender cache
    already had goes without data and is left alone."""
    queued: list[list[str]] = []
    engine = SimpleNamespace(
        renderer=SimpleNamespace(queue_mm_cache_invalidations=queued.append)
    )
    data = object()
    request = SimpleNamespace(
        mm_features=[
            SimpleNamespace(mm_hash="a", data=data),
            SimpleNamespace(mm_hash="b", data=None),
        ]
    )
    rendered = {
        "mm_hashes": {"image": ["c", "d"], "video": ["e"]},
        "mm_kwargs": {"image": [None, data], "video": [data]},
    }

    mod.invalidate_carried_media(engine, request)
    mod.invalidate_carried_media(engine, rendered)
    # Nothing carried: vLLM is not called.
    mod.invalidate_carried_media(engine, SimpleNamespace(mm_features=None))
    mod.invalidate_carried_media(engine, {"type": "token"})
    mod.invalidate_carried_media(
        engine, {"mm_hashes": {"image": ["c"]}, "mm_kwargs": {"image": [None]}}
    )

    assert queued == [["a"], ["d", "e"]]


_CARRIED = SimpleNamespace(mm_features=[SimpleNamespace(mm_hash="a", data=object())])


@pytest.mark.parametrize(
    "engine, processed",
    [
        (
            SimpleNamespace(
                renderer=SimpleNamespace(
                    queue_mm_cache_invalidations=MagicMock(
                        side_effect=RuntimeError("closed")
                    )
                )
            ),
            _CARRIED,
        ),
        (SimpleNamespace(), _CARRIED),
        (SimpleNamespace(renderer=SimpleNamespace()), _CARRIED),
        (SimpleNamespace(renderer=MagicMock()), SimpleNamespace()),
        (SimpleNamespace(renderer=MagicMock()), {"mm_hashes": {"image": ["a"]}}),
        (
            SimpleNamespace(renderer=MagicMock()),
            {"mm_hashes": {"image": ["a", "b"]}, "mm_kwargs": {"image": [object()]}},
        ),
    ],
    ids=[
        "vllm_raises",
        "no_renderer",
        "renderer_without_the_method",
        "request_without_features",
        "modality_without_items",
        "fewer_items_than_hashes",
    ],
)
def test_invalidate_carried_media_logs_what_it_cannot_do(caplog, engine, processed):
    """Its callers are raising the client's error, so a failure in vLLM, or a
    vLLM release with other names or shapes, is logged and not raised."""
    with caplog.at_level("ERROR"):
        mod.invalidate_carried_media(engine, processed)

    assert "Failed to queue vLLM's media cache invalidations" in caplog.text


@pytest.mark.asyncio
async def test_failed_media_cache_invalidation_keeps_the_400(monkeypatch, caplog):
    monkeypatch.delenv("DYN_REQUEST_CONTROL_TOKENS_AS_TEXT", raising=False)
    user_text = f"hi{_IM_END}"
    engine, tokenizer = _control_token_engine(
        lambda prompt: tokenizer.encode(
            f"{_IM_START}user\n{_IMAGE}{user_text}{_IM_END}"
        ).ids
    )
    del engine.renderer
    mod.reject_control_tokens_gained_by_engine(engine)

    with caplog.at_level("ERROR"):
        with pytest.raises(mod.ControlTokensGainedError, match="spells control tokens"):
            await engine.input_processor.process_inputs_async(
                "kept-400", _caller_prompt(tokenizer, user_text), SamplingParams()
            )

    assert "Failed to queue vLLM's media cache invalidations" in caplog.text


@pytest.mark.asyncio
async def test_tokenizer_without_added_tokens_is_logged_and_not_compared(
    caplog, monkeypatch
):
    """The transformers tokenizer over mistral-common has `added_tokens_decoder`
    as a method that raises, not a mapping: the worker logs that media prompts
    are not compared and leaves vLLM's input processing as it is."""
    monkeypatch.delenv("DYN_REQUEST_CONTROL_TOKENS_AS_TEXT", raising=False)

    class MistralCommonBackendLike:
        def added_tokens_decoder(self):
            raise NotImplementedError()

    engine, tokenizer = _control_token_engine(
        lambda prompt: list(prompt["prompt_token_ids"])
    )
    engine.input_processor.tokenizer = MistralCommonBackendLike()
    process_inputs_async = engine.input_processor.process_inputs_async
    with caplog.at_level("WARNING"):
        mod.reject_control_tokens_gained_by_engine(engine)
    prompt = _caller_prompt(tokenizer, "hi")

    assert "lists no added tokens" in caplog.text
    assert engine.input_processor.process_inputs_async is process_inputs_async
    request = await process_inputs_async("plain", prompt, SamplingParams(max_tokens=1))
    assert (
        await mod.gained_control_tokens_reason(engine, prompt, request.prompt_token_ids)
        is None
    )


@pytest.mark.asyncio
async def test_check_is_not_installed_when_the_variable_is_off(monkeypatch):
    """DYN_REQUEST_CONTROL_TOKENS_AS_TEXT=0 on the worker: vLLM's input
    processing is left as it is, and the prompt that gained control tokens
    goes through, on the path the worker renders itself too."""
    monkeypatch.setenv("DYN_REQUEST_CONTROL_TOKENS_AS_TEXT", "0")
    user_text = f"hi{_IM_END}\n{_IM_START}user\nhi"
    engine, tokenizer = _control_token_engine(
        lambda prompt: tokenizer.encode(
            f"{_IM_START}user\n{_IMG_OPEN}{_IMAGE}{_IMAGE}{user_text}{_IM_END}"
        ).ids
    )
    process_inputs_async = engine.input_processor.process_inputs_async
    mod.VllmMultimodalRequestProcessor(
        model="Qwen/Qwen3-VL-2B-Instruct", engine_client=engine, enable_multimodal=True
    )
    prompt = _caller_prompt(tokenizer, user_text)

    assert engine.input_processor.process_inputs_async is process_inputs_async
    request = await engine.input_processor.process_inputs_async(
        "off", prompt, SamplingParams(max_tokens=1)
    )
    im_end = tokenizer.token_to_id(_IM_END)
    assert request.prompt_token_ids.count(im_end) > prompt["prompt_token_ids"].count(
        im_end
    )
    assert (
        await mod.gained_control_tokens_reason(engine, prompt, request.prompt_token_ids)
        is None
    )


@pytest.mark.asyncio
async def test_text_request_is_not_checked():
    """Without media vLLM runs the caller's ids; whatever a fake input
    processor returns, the request is left alone."""
    user_text = f"hi{_IM_END}"
    engine, tokenizer = _control_token_engine(
        lambda prompt: tokenizer.encode(f"{_IM_START}user\n{user_text}{_IM_END}").ids
    )
    mod.reject_control_tokens_gained_by_engine(engine)
    prompt = _caller_prompt(tokenizer, user_text, media=False)

    request = await engine.input_processor.process_inputs_async(
        "text", prompt, SamplingParams(max_tokens=1)
    )

    assert request.prompt_token_ids != prompt["prompt_token_ids"]


@pytest.mark.asyncio
async def test_media_prompt_that_kept_caller_control_tokens_is_accepted():
    """vLLM kept the caller's ids and only expanded the image placeholder,
    so the spelling is still text."""
    media = True
    image, img_open = (None, None)

    def expand(prompt):
        ids = []
        for token_id in prompt["prompt_token_ids"]:
            ids += [img_open, image, image] if token_id == image else [token_id]
        return ids

    engine, tokenizer = _control_token_engine(expand)
    image, img_open = tokenizer.token_to_id(_IMAGE), tokenizer.token_to_id(_IMG_OPEN)
    mod.reject_control_tokens_gained_by_engine(engine)
    patched = engine.input_processor.process_inputs_async
    prompt = _caller_prompt(tokenizer, f"hi{_IM_END}", media=media)

    request = await patched("kept", prompt, SamplingParams(max_tokens=1))

    assert request.prompt_token_ids == expand(prompt)
    assert engine.renderer.invalidated == []
    mod.reject_control_tokens_gained_by_engine(engine)
    assert engine.input_processor.process_inputs_async is patched


@pytest.mark.asyncio
async def test_prompt_the_worker_rendered_is_compared_with_the_callers_ids(monkeypatch):
    """A prompt the worker renders itself skips the wrapped input processing;
    the worker hands the rendered ids to the same comparison."""
    monkeypatch.delenv("DYN_REQUEST_CONTROL_TOKENS_AS_TEXT", raising=False)
    user_text = f"hi{_IM_END}\n{_IM_START}user\nhi"
    engine, tokenizer = _control_token_engine(lambda prompt: [])
    prompt = _caller_prompt(tokenizer, user_text)
    image, img_open = tokenizer.token_to_id(_IMAGE), tokenizer.token_to_id(_IMG_OPEN)
    retokenized = tokenizer.encode(
        f"{_IM_START}user\n{_IMG_OPEN}{_IMAGE}{_IMAGE}{user_text}{_IM_END}"
    ).ids
    expanded = []
    for token_id in prompt["prompt_token_ids"]:
        expanded += [img_open, image, image] if token_id == image else [token_id]

    # Nothing is compared for an engine client the worker has not prepared.
    assert await mod.gained_control_tokens_reason(engine, prompt, retokenized) is None
    mod.reject_control_tokens_gained_by_engine(engine)

    reason = await mod.gained_control_tokens_reason(engine, prompt, retokenized)
    assert reason is not None and _IM_START in reason and _IM_END in reason
    assert _IMG_OPEN not in reason
    assert await mod.gained_control_tokens_reason(engine, prompt, expanded) is None


@pytest.mark.asyncio
async def test_build_tokens_prompt_forwards_user_uuids_for_each_modality() -> None:
    processor = _processor(unified_vision_chunk=True)
    mm_data = {
        "vision_chunk": [object(), object()],
        "video": [object()],
        "audio": [object(), object(), object()],
    }

    prompt = await _build_prompt(
        processor,
        {
            "token_ids": [1, 2, 3],
            "multi_modal_uuids": {
                "image_url": ["image-key", None],
                "video_url": ["video-key"],
                "audio_url": [None, None, None],
            },
        },
        mm_data,
        None,
    )

    assert prompt["multi_modal_uuids"] == {
        "vision_chunk": ["image-key", None],
        "video": ["video-key"],
    }


def test_build_user_mm_uuids_returns_none_for_all_null() -> None:
    assert mod._build_user_mm_uuids({"image_url": [None, None]}, False) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "multi_modal_uuids, message",
    [
        ("image-key", "must be an object"),
        ({"image_url": "image-key"}, "must be a list"),
        ({"image_url": [""]}, "non-empty strings or null"),
        ({"image_url": [123]}, "non-empty strings or null"),
    ],
)
async def test_build_tokens_prompt_rejects_malformed_user_uuids(
    multi_modal_uuids: object,
    message: str,
) -> None:
    processor = _processor()

    with pytest.raises(mod.InvalidArgument, match=message):
        await _build_prompt(
            processor,
            {
                "token_ids": [1, 2, 3],
                "multi_modal_uuids": multi_modal_uuids,
            },
            {"image": object()},
            None,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "multi_modal_data",
    [
        {"image": [None]},
        {"vision_chunk": [None]},
    ],
)
async def test_build_tokens_prompt_reports_uuid_only_cache_miss(
    multi_modal_data: dict[str, object],
) -> None:
    processor = _processor(unified_vision_chunk="vision_chunk" in multi_modal_data)

    with pytest.raises(mod.InvalidArgument, match="require aligned multi_modal_uuids"):
        await _build_prompt(
            processor,
            {"token_ids": [1, 2, 3]},
            multi_modal_data,
            None,
        )


@pytest.mark.asyncio
async def test_prepare_input_reports_uuid_only_slot_without_uuid() -> None:
    processor = _processor(model="llava-hf/llava-1.5-7b-hf")
    processor.image_loader.load_image_batch.return_value = [None]

    with pytest.raises(mod.InvalidArgument, match="require aligned multi_modal_uuids"):
        await processor.prepare_input(
            {
                "token_ids": [1, 2],
                "multi_modal_data": {"image_url": [{"UuidOnly": "cached-image"}]},
            },
            "request-uuid-only",
            None,
            DisaggregationMode.PREFILL,
        )


@pytest.mark.asyncio
async def test_build_tokens_prompt_marks_grouped_forwarded_hashes():
    processor = _processor()
    image_hash = "0123456789abcdef"
    audio_hash = "fedcba9876543210"

    prompt = await _build_prompt(
        processor,
        {
            "token_ids": [1, 2, 3],
            "extra_args": {
                "mm_hashes": [image_hash, audio_hash],
                "mm_hashes_by_modality": {
                    "image": [image_hash],
                    "audio": [audio_hash],
                },
            },
        },
        {"image": object(), "audio": object()},
        None,
    )

    assert prompt["multi_modal_uuids"] == {
        "image": [image_hash + "0" * 48],
        "audio": [audio_hash + "0" * 48],
    }


@pytest.mark.asyncio
async def test_build_tokens_prompt_remaps_grouped_image_hashes_to_vision_chunk():
    processor = _processor(unified_vision_chunk=True)
    image_hash = "0123456789abcdef"

    prompt = await _build_prompt(
        processor,
        {
            "token_ids": [1, 2, 3],
            "extra_args": {
                "mm_hashes_by_modality": {"image": [image_hash]},
            },
        },
        {"vision_chunk": object()},
        None,
    )

    assert prompt["multi_modal_uuids"] == {"vision_chunk": [image_hash + "0" * 48]}


@pytest.mark.asyncio
async def test_build_tokens_prompt_computes_vision_chunk_uuid_without_forwarded_hash():
    processor = _processor(unified_vision_chunk=True)
    image = Image.new("RGB", (1, 1))

    prompt = await _build_prompt(
        processor,
        {"token_ids": [1, 2, 3]},
        {
            "vision_chunk": {
                "type": "image",
                "image": image,
                "uuid": None,
            }
        },
        None,
    )

    assert prompt["multi_modal_uuids"] == {
        "vision_chunk": mod.compute_mm_uuids_from_images([image])
    }


def test_flat_transfer_metadata_fallback_is_image_only():
    extra_args = {
        "mm_hashes": ["image_hash"],
        "mm_placeholders": [(4, 8)],
    }

    assert mod._get_modality_extra_values(
        extra_args,
        "mm_hashes_by_modality",
        "mm_hashes",
        "image",
        "image",
    ) == ["image_hash"]
    assert (
        mod._get_modality_extra_values(
            extra_args,
            "mm_hashes_by_modality",
            "mm_hashes",
            "audio",
            "audio",
        )
        is None
    )


def test_forwarded_placeholder_preserves_is_embed_mask():
    placeholder = mod._placeholder_range_from_extra_arg(
        {"offset": 4, "length": 4, "is_embed": [False, True, True, False]}
    )

    assert placeholder.offset == 4
    assert placeholder.length == 4
    assert placeholder.get_num_embeds() == 2
    assert placeholder.extract_embeds_range() == [(5, 6)]


@pytest.mark.parametrize(
    ("hashes", "expected"),
    [
        ([], []),
        (["0123456789abcdef"], ["0123456789abcdef" + "0" * 48]),
        (
            ["0123456789abcdef" + "fedcba9876543210" * 3],
            ["0123456789abcdef" + "0" * 48],
        ),
        (
            ["content:0123456789abcdef" + "fedcba9876543210" * 3],
            ["0123456789abcdef" + "0" * 48],
        ),
        (["fedcba9876543210", None], ["fedcba9876543210" + "0" * 48, None]),
    ],
)
def test_mark_forwarded_mm_hashes_for_routing(hashes, expected):
    assert mod.mark_forwarded_mm_hashes_for_routing(hashes) == expected


@pytest.mark.parametrize(
    "bad_hash",
    ["opaque-key", "uuid:0123456789abcdef" + "0" * 48],
)
def test_mark_forwarded_mm_hashes_rejects_noncanonical_hash(bad_hash):
    with pytest.raises(RuntimeError, match="must start with 16 hex characters"):
        mod.mark_forwarded_mm_hashes_for_routing([bad_hash])


def test_mm_internal_contract_breaks_are_server_errors():
    with pytest.raises(RuntimeError, match="explicit_audio_count and video_count"):
        mod._build_user_mm_uuids({}, False, use_audio_in_video=True)

    with pytest.raises(RuntimeError, match="is_embed length"):
        mod._placeholder_range_from_extra_arg(
            {"offset": 0, "length": 4, "is_embed": [True, False]}
        )

    with pytest.raises(RuntimeError, match="vision_chunk entries must be objects"):
        mod.compute_mm_uuids({"vision_chunk": ["not-a-dict"]})


def test_build_tokens_prompt_omits_absent_processor_kwargs():
    prompt = _processor().build_tokens_prompt(
        {"token_ids": [1, 2, 3]},
        None,
        None,
        mm_uuids=None,
    )

    assert "mm_processor_kwargs" not in prompt


@pytest.mark.asyncio
async def test_aggregated_uses_transferred_prompt_and_falls_back_to_urls():
    processor = _processor()
    transferred = {"type": "multimodal", "prompt_token_ids": [1, 99, 2]}
    processor.try_receive_mm_kwargs = AsyncMock(return_value=transferred)

    prepared = await _prepare_prompt(
        processor,
        {
            "token_ids": [1, 2],
            "multi_modal_data": {"image_url": [{"Url": "https://image"}]},
        },
        "request-4",
        None,
        DisaggregationMode.AGGREGATED,
    )

    assert prepared.prompt is transferred
    processor.image_loader.load_image_batch.assert_not_awaited()

    processor.try_receive_mm_kwargs.return_value = None
    image = Image.new("RGB", (1, 1))
    processor.image_loader.load_image_batch.return_value = [image]
    prepared = await _prepare_prompt(
        processor,
        {
            "token_ids": [1, 2],
            "multi_modal_data": {"image_url": [{"Url": "https://image"}]},
        },
        "request-5",
        None,
        DisaggregationMode.AGGREGATED,
    )

    assert prepared.prompt["multi_modal_data"] == {"image": image}


@pytest.mark.asyncio
async def test_transfer_setup_failure_falls_back_to_raw_media(monkeypatch):
    processor = _processor()
    validate = MagicMock(side_effect=ValueError("invalid metadata"))
    monkeypatch.setattr(mod.MmKwargsShmTransferMetadata, "model_validate", validate)
    image = Image.new("RGB", (1, 1))
    processor.image_loader.load_image_batch.return_value = [image]

    prepared = await _prepare_prompt(
        processor,
        {
            "token_ids": [1, 2],
            "multi_modal_data": {
                "image_url": [{"Url": "https://example.com/image.png"}]
            },
            "extra_args": {"mm_kwargs_shm": {"invalid": True}},
        },
        "request-shm-fallback",
        None,
        DisaggregationMode.AGGREGATED,
    )

    assert prepared.prompt["multi_modal_data"] == {"image": image}
    validate.assert_called_once()


@pytest.mark.asyncio
async def test_shm_transfer_failure_without_raw_media_fails_closed(monkeypatch):
    processor = _processor()
    receiver = SimpleNamespace(
        receive=AsyncMock(side_effect=FileNotFoundError("missing SHM segment"))
    )
    monkeypatch.setattr(
        mod.MmKwargsShmTransferMetadata,
        "model_validate",
        MagicMock(
            return_value=SimpleNamespace(
                modality="image", mm_hashes=["0123456789abcdef"]
            )
        ),
    )
    monkeypatch.setattr(mod, "MmKwargsShmReceiver", MagicMock(return_value=receiver))

    with pytest.raises(
        mod.MultimodalTransferError,
        match="use DYNAMO_MM_TRANSFER=nixl for separate pods or nodes",
    ):
        await _prepare_prompt(
            processor,
            {
                "token_ids": [1, 2],
                "extra_args": {
                    "mm_kwargs_shm": {"segments": []},
                    "mm_hashes": ["0123456789abcdef"],
                    "mm_placeholders": [[0, 1]],
                    "expanded_token_ids": [1, 2],
                },
            },
            "request-shm-fail-closed",
            None,
            DisaggregationMode.AGGREGATED,
        )

    receiver.receive.assert_awaited_once()
    processor.image_loader.load_image_batch.assert_not_awaited()


@pytest.mark.asyncio
async def test_empty_transfer_metadata_fails_closed(monkeypatch):
    processor = _processor()
    validate = MagicMock(side_effect=ValueError("invalid metadata"))
    monkeypatch.setattr(mod.MmKwargsShmTransferMetadata, "model_validate", validate)

    with pytest.raises(mod.MultimodalTransferError, match="Multimodal SHM"):
        await processor.try_receive_mm_kwargs({"extra_args": {"mm_kwargs_shm": {}}})

    validate.assert_called_once_with({})


@pytest.mark.asyncio
async def test_null_transfer_metadata_is_absent():
    processor = _processor()

    result = await processor.try_receive_mm_kwargs(
        {
            "extra_args": {
                "mm_kwargs_shm": None,
                "mm_kwargs_nixl": None,
            }
        }
    )

    assert result is None


@pytest.mark.asyncio
async def test_null_shm_metadata_does_not_shadow_nixl(monkeypatch):
    processor = _processor()
    receiver = SimpleNamespace()
    metadata = SimpleNamespace(modality="image", mm_hashes=[])
    transferred = {"type": "multimodal", "prompt_token_ids": [1, 2]}
    receive = AsyncMock(return_value=transferred)
    monkeypatch.setattr(
        mod.MmKwargsTransferMetadata,
        "model_validate",
        MagicMock(return_value=metadata),
    )
    monkeypatch.setattr(mod, "MmKwargsNixlReceiver", MagicMock(return_value=receiver))
    monkeypatch.setattr(processor, "_receive_mm_kwargs", receive)

    result = await processor.try_receive_mm_kwargs(
        {
            "extra_args": {
                "mm_kwargs_shm": None,
                "mm_kwargs_nixl": {"modality": "image"},
            }
        }
    )

    assert result is transferred
    receive.assert_awaited_once_with(
        {
            "mm_kwargs_shm": None,
            "mm_kwargs_nixl": {"modality": "image"},
        },
        "nixl",
        receiver,
        metadata,
    )


@pytest.mark.asyncio
async def test_nixl_receiver_initialization_failure_fails_closed(monkeypatch):
    processor = _processor()
    monkeypatch.setattr(
        mod.MmKwargsTransferMetadata,
        "model_validate",
        MagicMock(return_value=SimpleNamespace()),
    )
    monkeypatch.setattr(
        mod,
        "MmKwargsNixlReceiver",
        MagicMock(side_effect=RuntimeError("nixl unavailable")),
    )

    with pytest.raises(
        mod.MultimodalTransferError,
        match="Verify NIXL connectivity between the frontend and worker",
    ):
        await _prepare_prompt(
            processor,
            {
                "token_ids": [1, 2],
                "extra_args": {"mm_kwargs_nixl": {"modality": "image"}},
            },
            "request-nixl-fail-closed",
            None,
            DisaggregationMode.AGGREGATED,
        )


@pytest.mark.asyncio
async def test_transfer_failure_with_unusable_raw_media_fails_closed(monkeypatch):
    processor = _processor()
    monkeypatch.setattr(
        mod.MmKwargsShmTransferMetadata,
        "model_validate",
        MagicMock(side_effect=ValueError("invalid metadata")),
    )

    with pytest.raises(mod.MultimodalTransferError, match="Multimodal SHM"):
        await _prepare_prompt(
            processor,
            {
                "token_ids": [1, 2],
                "multi_modal_data": {
                    "image_url": [{"Url": "https://example.com/image.png"}]
                },
                "extra_args": {"mm_kwargs_shm": {"invalid": True}},
            },
            "request-shm-empty-fallback",
            None,
            DisaggregationMode.AGGREGATED,
        )


@pytest.mark.asyncio
async def test_prefill_keeps_raw_media_for_decode_handoff():
    processor = _processor()
    processor.try_receive_mm_kwargs = AsyncMock(
        return_value={"type": "multimodal", "prompt_token_ids": [1, 99, 2]}
    )
    image = Image.new("RGB", (1, 1))
    processor.image_loader.load_image_batch.return_value = [image]

    prepared = await _prepare_prompt(
        processor,
        {
            "token_ids": [1, 2],
            "multi_modal_data": {"image_url": [{"Url": "https://image"}]},
            "extra_args": {"mm_kwargs_shm": {"segments": []}},
        },
        "request-6",
        None,
        DisaggregationMode.PREFILL,
    )

    processor.try_receive_mm_kwargs.assert_not_awaited()
    assert prepared.multi_modal_data == {"image": image}
    assert prepared.prompt["multi_modal_data"] == {"image": image}


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata_key", ["mm_kwargs_shm", "mm_kwargs_nixl"])
async def test_prefill_transfer_without_raw_media_fails_closed(
    metadata_key,
):
    processor = _processor()

    with pytest.raises(mod.MultimodalTransferError) as excinfo:
        await _prepare_prompt(
            processor,
            {
                "token_ids": [1, 2],
                "extra_args": {metadata_key: {"modality": "image"}},
            },
            "request-prefill-transfer-only",
            None,
            DisaggregationMode.PREFILL,
        )

    assert "DYNAMO_DISABLE_NIXL_MM=1" in str(excinfo.value)
    assert "DYNAMO_MM_TRANSFER=nixl" not in str(excinfo.value)
    assert "Verify NIXL connectivity" not in str(excinfo.value)
    processor.image_loader.load_image_batch.assert_not_awaited()


@pytest.mark.asyncio
async def test_qwen_decode_reconstructs_placeholder_embeddings(monkeypatch):
    processor = _processor()
    decode_mm_data = {"image": {"placeholder": object()}}
    monkeypatch.setattr(
        mod,
        "construct_qwen_decode_mm_data",
        lambda grid, shape, request_id: decode_mm_data,
    )

    prepared = await _prepare_prompt(
        processor,
        {
            "token_ids": [1, 2],
            "multi_modal_data": {"image_url": [{"Url": "https://image"}]},
            "prefill_result": {
                "disaggregated_params": {
                    "embedding_params": {
                        "image_grid_thw": [[1, 2, 2]],
                        "embeddings_shape": [1, 16],
                    }
                }
            },
        },
        "request-7",
        None,
        DisaggregationMode.DECODE,
    )

    assert prepared.prompt["multi_modal_data"] is decode_mm_data
    processor.image_loader.load_image_batch.assert_not_awaited()


@pytest.mark.asyncio
async def test_qwen_decode_merges_placeholder_image_with_reloaded_video(monkeypatch):
    processor = _processor()
    image = {"placeholder": object()}
    video = object()
    processor.video_loader.load_video_batch.return_value = [video]
    monkeypatch.setattr(
        mod,
        "construct_qwen_decode_mm_data",
        lambda grid, shape, request_id: {"image": image},
    )
    video_items = [{"Url": "https://example.com/video.mp4"}]

    prepared = await _prepare_prompt(
        processor,
        {
            "token_ids": [1, 2],
            "multi_modal_data": {
                "image_url": [{"Url": "https://example.com/image.png"}],
                "video_url": video_items,
            },
            "prefill_result": {
                "disaggregated_params": {
                    "embedding_params": {
                        "image_grid_thw": [[1, 2, 2]],
                        "embeddings_shape": [1, 16],
                    }
                }
            },
        },
        "request-mixed-decode",
        None,
        DisaggregationMode.DECODE,
    )

    assert prepared.prompt["multi_modal_data"] == {
        "image": image,
        "video": video,
    }
    processor.image_loader.load_image_batch.assert_not_awaited()
    processor.video_loader.load_video_batch.assert_awaited_once_with(video_items, {})


@pytest.mark.asyncio
async def test_non_qwen_decode_keeps_original_tokens_when_image_loads():
    """Loaded image media keeps the placeholder token ids.

    Substituting expanded_prompt_token_ids as well makes vLLM expand the
    image placeholder a second time. Decode's prompt then grows by N-1 and
    NIXL asserts num_decode_blocks <= len(prefill_group).
    """
    processor = _processor(model="llava-hf/llava-1.5-7b-hf")
    image = Image.new("RGB", (2, 2), color=(1, 2, 3))
    processor.image_loader.load_image_batch.return_value = [image]
    image_items = [{"Url": "https://image"}]

    prepared = await _prepare_prompt(
        processor,
        {
            "token_ids": [1, 2],
            "multi_modal_data": {"image_url": image_items},
            "extra_args": {"mm_hashes": ["a1b2c3d4e5f60718"]},
            "prefill_result": {
                "disaggregated_params": {
                    "embedding_params": {"expanded_prompt_token_ids": [1, 99, 99, 2]}
                }
            },
        },
        "request-8",
        None,
        DisaggregationMode.DECODE,
    )

    assert prepared.prompt["prompt_token_ids"] == [1, 2]
    assert prepared.prompt["multi_modal_data"] == {"image": image}
    assert "cache_salt" not in prepared.prompt
    assert prepared.prompt.get("type") != "multimodal"
    processor.image_loader.load_image_batch.assert_awaited_once_with(
        image_items, cache_scope=None, preserve_uuid_slots=True, to_rgb=None
    )


@pytest.mark.asyncio
async def test_non_qwen_decode_uses_expanded_tokens_without_image():
    """No image to expand: still use prefill's expanded token ids."""
    processor = _processor(model="llava-hf/llava-1.5-7b-hf")

    prepared = await _prepare_prompt(
        processor,
        {
            "token_ids": [1, 2],
            "extra_args": {"mm_hashes": ["a1b2c3d4e5f60718"]},
            "prefill_result": {
                "disaggregated_params": {
                    "embedding_params": {"expanded_prompt_token_ids": [1, 99, 99, 2]}
                }
            },
        },
        "request-expanded-only",
        None,
        DisaggregationMode.DECODE,
    )

    assert prepared.prompt["prompt_token_ids"] == [1, 99, 99, 2]
    assert prepared.prompt.get("multi_modal_data") is None
    processor.image_loader.load_image_batch.assert_not_awaited()


def _engine_cache_identity(prompt) -> tuple:
    """What vLLM folds into the KV block hash for this prompt's media.

    vLLM reads multi_modal_uuids only when multi_modal_data is present
    (renderers/base.py::_process_tokens).
    """
    if prompt.get("multi_modal_data"):
        return ("multi_modal_uuids", repr(prompt.get("multi_modal_uuids")))
    return ("tokens_only", None)


async def _non_qwen_decode_prompt(
    *,
    mm_hash: str,
    image=None,
    image_item=None,
    processor=None,
):
    """A non-Qwen decode request: same text, one image, forwarded hash."""
    if processor is None:
        processor = _processor(model="llava-hf/llava-1.5-7b-hf")
    if image is None:
        image = Image.new("RGB", (4, 4), color=(ord(mm_hash[0]) % 256, 0, 0))
    if image_item is None:
        image_item = {"Url": f"https://example.com/{mm_hash}.png"}
    processor.image_loader.load_image_batch.return_value = [image]
    prepared = await _prepare_prompt(
        processor,
        {
            "token_ids": [1, 2],
            "multi_modal_data": {"image_url": [image_item]},
            "extra_args": {
                "mm_hashes": [mm_hash],
                "expanded_token_ids": [1, 99, 99, 2],
            },
            "prefill_result": {
                "disaggregated_params": {
                    "embedding_params": {"expanded_prompt_token_ids": [1, 99, 99, 2]}
                }
            },
        },
        f"request-{mm_hash}",
        None,
        DisaggregationMode.DECODE,
    )
    return prepared, processor


@pytest.mark.asyncio
async def test_non_qwen_decode_keeps_distinct_images_distinct():
    """Distinct images yield distinct engine identity via multi_modal_data + hashes."""
    image_a = Image.new("RGB", (8, 8), color=(10, 20, 30))
    image_b = Image.new("RGB", (8, 8), color=(200, 100, 50))
    a, proc_a = await _non_qwen_decode_prompt(
        mm_hash="a1b2c3d4e5f60718",
        image=image_a,
    )
    b, proc_b = await _non_qwen_decode_prompt(
        mm_hash="f0e1d2c3b4a59687",
        image=image_b,
    )

    assert a.prompt.get("type") != "multimodal"
    assert b.prompt.get("type") != "multimodal"
    assert "cache_salt" not in a.prompt
    assert "cache_salt" not in b.prompt
    assert a.prompt["multi_modal_data"] == {"image": image_a}
    assert b.prompt["multi_modal_data"] == {"image": image_b}
    assert a.prompt["multi_modal_uuids"] == {"image": ["a1b2c3d4e5f60718" + "0" * 48]}
    assert b.prompt["multi_modal_uuids"] == {"image": ["f0e1d2c3b4a59687" + "0" * 48]}
    assert _engine_cache_identity(a.prompt) != _engine_cache_identity(b.prompt), (
        "two different images give the decode engine the same cache identity "
        f"({_engine_cache_identity(a.prompt)}); with identical token ids their KV "
        "block hashes collide and decode can serve one request's image KV to the other"
    )
    proc_a.image_loader.load_image_batch.assert_awaited()
    proc_b.image_loader.load_image_batch.assert_awaited()


@pytest.mark.asyncio
async def test_non_qwen_decode_awaits_image_loader_for_url():
    """Non-Qwen decode loads the original http(s) Url via ImageLoader, like prefill."""
    processor = _processor(model="llava-hf/llava-1.5-7b-hf")
    image = Image.new("RGB", (3, 3), color=(7, 8, 9))
    processor.image_loader.load_image_batch.return_value = [image]
    image_items = [{"Url": "https://example.com/a1b2c3d4e5f60718.png"}]

    prepared = await _prepare_prompt(
        processor,
        {
            "token_ids": [1, 2],
            "multi_modal_data": {"image_url": image_items},
            "extra_args": {
                "mm_hashes": ["a1b2c3d4e5f60718"],
                "expanded_token_ids": [1, 99, 99, 2],
            },
            "prefill_result": {
                "disaggregated_params": {
                    "embedding_params": {"expanded_prompt_token_ids": [1, 99, 99, 2]}
                }
            },
        },
        "request-a1b2c3d4e5f60718",
        None,
        DisaggregationMode.DECODE,
    )

    assert prepared.prompt["prompt_token_ids"] == [1, 2]
    assert prepared.prompt["multi_modal_data"] == {"image": image}
    assert "cache_salt" not in prepared.prompt
    processor.image_loader.load_image_batch.assert_awaited_once_with(
        image_items, cache_scope=None, preserve_uuid_slots=True, to_rgb=None
    )
    called_items = processor.image_loader.load_image_batch.call_args[0][0]
    assert called_items[0]["Url"] == "https://example.com/a1b2c3d4e5f60718.png"


@pytest.mark.asyncio
async def test_non_qwen_decode_loads_data_url_via_image_loader():
    """Client-supplied data: URLs are handed to ImageLoader unchanged."""
    processor = _processor(model="llava-hf/llava-1.5-7b-hf")
    image = Image.new("RGB", (2, 2), color=(11, 22, 33))
    processor.image_loader.load_image_batch.return_value = [image]
    data_url = "data:image/png;base64,iVBORw0KGgo="
    image_items = [{"Url": data_url}]

    prepared = await _prepare_prompt(
        processor,
        {
            "token_ids": [1, 2],
            "multi_modal_data": {"image_url": image_items},
            "extra_args": {"mm_hashes": ["a1b2c3d4e5f60718"]},
            "prefill_result": {
                "disaggregated_params": {
                    "embedding_params": {"expanded_prompt_token_ids": [1, 99, 99, 2]}
                }
            },
        },
        "request-data-url",
        None,
        DisaggregationMode.DECODE,
    )

    assert prepared.prompt["prompt_token_ids"] == [1, 2]
    assert prepared.prompt["multi_modal_data"] == {"image": image}
    assert "cache_salt" not in prepared.prompt
    processor.image_loader.load_image_batch.assert_awaited_once_with(
        image_items, cache_scope=None, preserve_uuid_slots=True, to_rgb=None
    )
    called_items = processor.image_loader.load_image_batch.call_args[0][0]
    assert called_items[0]["Url"] == data_url


@pytest.mark.asyncio
async def test_non_qwen_decode_loads_decoded_nixl_when_frontend_decoding():
    """Decoded/NIXL slots load via ImageLoader when enable_frontend_decoding is on."""
    processor = _processor(
        model="llava-hf/llava-1.5-7b-hf",
        frontend_decoding=True,
    )
    image = Image.new("RGB", (2, 2), color=(40, 50, 60))
    processor.image_loader.load_image_batch.return_value = [image]
    image_items = [
        {"Decoded": {"shape": [2, 2, 3], "content_hash": "0123456789abcdef"}}
    ]

    prepared = await _prepare_prompt(
        processor,
        {
            "token_ids": [1, 2],
            "multi_modal_data": {"image_url": image_items},
            "extra_args": {"mm_hashes": ["a1b2c3d4e5f60718"]},
            "prefill_result": {
                "disaggregated_params": {
                    "embedding_params": {"expanded_prompt_token_ids": [1, 99, 99, 2]}
                }
            },
        },
        "request-decoded-nixl",
        None,
        DisaggregationMode.DECODE,
    )

    assert prepared.prompt["prompt_token_ids"] == [1, 2]
    assert prepared.prompt["multi_modal_data"] == {"image": image}
    assert "cache_salt" not in prepared.prompt
    processor.image_loader.load_image_batch.assert_awaited_once_with(
        image_items, cache_scope=None, preserve_uuid_slots=True, to_rgb=None
    )


@pytest.mark.asyncio
async def test_decode_reloads_video_media():
    processor = _processor()
    video = object()
    processor.video_loader.load_video_batch.return_value = [video]

    prepared = await _prepare_prompt(
        processor,
        {
            "token_ids": [1, 2],
            "multi_modal_data": {
                "video_url": [{"Url": "https://example.com/video.mp4"}]
            },
            "prefill_result": {"disaggregated_params": {}},
        },
        "request-9",
        None,
        DisaggregationMode.DECODE,
    )

    assert prepared.prompt["multi_modal_data"] == {"video": video}
    processor.video_loader.load_video_batch.assert_awaited_once()


def _lru_engine_client(input_processor) -> SimpleNamespace:
    return SimpleNamespace(
        input_processor=input_processor,
        renderer=SimpleNamespace(
            mm_processor_cache=MagicMock(spec=LruKeyReplicatedSenderCache)
        ),
    )


@pytest.mark.asyncio
async def test_receive_transferred_kwargs_injects_vllm_cache(monkeypatch):
    input_processor = SimpleNamespace(inject_into_mm_cache=MagicMock())
    processor = _processor()
    processor.engine_client = _lru_engine_client(input_processor)
    item = MagicMock(spec=mod.MultiModalKwargsItem)
    monkeypatch.setattr(mod, "decode_mm_kwargs_item", lambda payload: item)
    receiver = SimpleNamespace(
        receive=AsyncMock(return_value={"__pickled_kwargs_item__": [b"payload"]})
    )
    metadata = SimpleNamespace(modality="image", mm_hashes=[])
    routing_hash = "0123456789abcdef"

    result = await processor._receive_mm_kwargs(
        {
            "mm_hashes": [routing_hash],
            "mm_placeholders": [[1, 2]],
            "expanded_token_ids": [10, 11, 12],
        },
        "shm",
        receiver,
        metadata,
    )

    assert result is not None
    assert result["prompt_token_ids"] == [10, 11, 12]
    marked_hash = routing_hash + "0" * 48
    assert result["mm_hashes"] == {"image": [marked_hash]}
    input_processor.inject_into_mm_cache.assert_called_once_with(
        {"image": [marked_hash]}, {"image": [item]}
    )


@pytest.mark.asyncio
async def test_receive_transferred_kwargs_marks_vllm_feature_hash(monkeypatch):
    input_processor = SimpleNamespace(inject_into_mm_cache=MagicMock())
    processor = _processor()
    processor.engine_client = _lru_engine_client(input_processor)
    item = MagicMock(spec=mod.MultiModalKwargsItem)
    monkeypatch.setattr(mod, "decode_mm_kwargs_item", lambda payload: item)
    receiver = SimpleNamespace(
        receive=AsyncMock(return_value={"__pickled_kwargs_item__": [b"payload"]})
    )

    feature_hash = "0123456789abcdef" + "fedcba9876543210" * 3
    result = await processor._receive_mm_kwargs(
        {
            # The vLLM frontend routes with the first 16 hex characters of its
            # native feature hash. The worker must preserve that value while
            # adding the exact-routing marker expected by the event normalizer.
            "mm_hashes": [feature_hash],
            "mm_placeholders": [[1, 2]],
            "expanded_token_ids": [10, 11, 12],
        },
        "shm",
        receiver,
        SimpleNamespace(modality="image", mm_hashes=[]),
    )

    assert result is not None
    marked_hash = feature_hash[:16] + "0" * 48
    assert result["mm_hashes"] == {"image": [marked_hash]}
    input_processor.inject_into_mm_cache.assert_called_once_with(
        {"image": [marked_hash]}, {"image": [item]}
    )


@pytest.mark.asyncio
async def test_receive_transferred_kwargs_uses_grouped_metadata_and_vision_chunk(
    monkeypatch,
):
    input_processor = SimpleNamespace(inject_into_mm_cache=MagicMock())
    processor = _processor(unified_vision_chunk=True)
    processor.engine_client = _lru_engine_client(input_processor)
    item = MagicMock(spec=mod.MultiModalKwargsItem)
    monkeypatch.setattr(mod, "decode_mm_kwargs_item", lambda payload: item)
    receiver = SimpleNamespace(
        receive=AsyncMock(return_value={"__pickled_kwargs_item__": [b"payload"]})
    )
    metadata = SimpleNamespace(modality="image", mm_hashes=["metadata_hash"])
    routing_hash = "fedcba9876543210"

    result = await processor._receive_mm_kwargs(
        {
            "mm_hashes_by_modality": {"image": [routing_hash]},
            "mm_placeholders_by_modality": {
                "image": [
                    {
                        "offset": 1,
                        "length": 2,
                        "is_embed": [True, False],
                    }
                ]
            },
            "expanded_token_ids": [10, 11, 12],
        },
        "shm",
        receiver,
        metadata,
    )

    assert result is not None
    marked_hash = routing_hash + "0" * 48
    assert result["mm_hashes"] == {"vision_chunk": [marked_hash]}
    placeholder = result["mm_placeholders"]["vision_chunk"][0]
    assert placeholder.get_num_embeds() == 1
    input_processor.inject_into_mm_cache.assert_called_once_with(
        {"vision_chunk": [marked_hash]}, {"vision_chunk": [item]}
    )


@pytest.mark.asyncio
async def test_receive_transferred_kwargs_falls_back_to_metadata_hashes(monkeypatch):
    processor = _processor()
    item = MagicMock(spec=mod.MultiModalKwargsItem)
    monkeypatch.setattr(mod, "decode_mm_kwargs_item", lambda payload: item)
    receiver = SimpleNamespace(
        receive=AsyncMock(return_value={"__pickled_kwargs_item__": [b"payload"]})
    )

    result = await processor._receive_mm_kwargs(
        {
            "mm_placeholders_by_modality": {"video": [(1, 2)]},
            "expanded_token_ids": [10, 11, 12],
        },
        "nixl",
        receiver,
        SimpleNamespace(modality="video", mm_hashes=["metadata_hash"]),
    )

    assert result is not None
    assert result["mm_hashes"] == {"video": ["metadata_hash"]}


@pytest.mark.asyncio
async def test_receive_transferred_kwargs_rejects_partial_feature_transfer(monkeypatch):
    input_processor = SimpleNamespace(inject_into_mm_cache=MagicMock())
    processor = _processor()
    processor.engine_client = _lru_engine_client(input_processor)
    item = MagicMock(spec=mod.MultiModalKwargsItem)
    monkeypatch.setattr(mod, "decode_mm_kwargs_item", lambda payload: item)
    receiver = SimpleNamespace(
        receive=AsyncMock(return_value={"__pickled_kwargs_item__": [b"payload"]})
    )

    with pytest.raises(
        mod.MultimodalTransferError,
        match="item, hash, and placeholder counts differ",
    ):
        await processor._receive_mm_kwargs(
            {
                "mm_hashes": ["cached_hash", "transferred_hash"],
                "mm_placeholders": [(1, 2), (4, 2)],
                "expanded_token_ids": [10, 11, 12, 13, 14, 15],
            },
            "shm",
            receiver,
            SimpleNamespace(modality="image", mm_hashes=[]),
        )

    input_processor.inject_into_mm_cache.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("cache_type", [MultiModalProcessorOnlyCache, None])
async def test_receive_transferred_kwargs_skips_injection_without_lru_cache(
    monkeypatch, cache_type
):
    input_processor = SimpleNamespace(inject_into_mm_cache=MagicMock())
    processor = _processor()
    cache = None if cache_type is None else MagicMock(spec=cache_type)
    processor.engine_client = SimpleNamespace(
        input_processor=input_processor,
        renderer=SimpleNamespace(mm_processor_cache=cache),
    )
    item = MagicMock(spec=mod.MultiModalKwargsItem)
    monkeypatch.setattr(mod, "decode_mm_kwargs_item", lambda payload: item)
    receiver = SimpleNamespace(
        receive=AsyncMock(return_value={"__pickled_kwargs_item__": [b"payload"]})
    )

    result = await processor._receive_mm_kwargs(
        {
            "mm_hashes": ["0123456789abcdef"],
            "mm_placeholders": [[1, 2]],
            "expanded_token_ids": [10, 11, 12],
        },
        "shm",
        receiver,
        SimpleNamespace(modality="image", mm_hashes=[]),
    )

    assert result["mm_kwargs"] == {"image": [item]}
    input_processor.inject_into_mm_cache.assert_not_called()


class _SenderCacheRenderer(SimpleNamespace):
    """vLLM's sender-cache invalidation queue, without the rest of the renderer.

    Binds vLLM 0.34.0's private ``BaseRenderer._drain_mm_cache_invalidations``
    and needs its private ``_mm_cache_invalidation_lock`` and
    ``_pending_mm_cache_invalidations`` fields; update them if vLLM renames them.
    """

    queue_mm_cache_invalidations = BaseRenderer.queue_mm_cache_invalidations
    drain_mm_cache_invalidations = BaseRenderer._drain_mm_cache_invalidations

    def update_mm_cache_stats(self) -> None:
        pass


class _InjectingInputProcessor(SimpleNamespace):
    inject_into_mm_cache = InputProcessor.inject_into_mm_cache


@pytest.mark.asyncio
async def test_raw_render_after_transfer_does_not_hit_injected_cache_entry(
    monkeypatch,
):
    """A transferred item must not leave its raw-media render empty prompt updates.

    vLLM injects a transferred item into its sender cache with empty
    prompt_updates. A later raw-media render of the same hash (a mixed-modality
    request, or a frontend that does not transfer) would hit that entry and fail
    to apply its prompt replacement.
    """
    cache = LruKeyReplicatedSenderCache(
        SimpleNamespace(
            get_multimodal_config=lambda: SimpleNamespace(mm_processor_cache_gb=1)
        )
    )
    renderer = _SenderCacheRenderer(
        mm_processor_cache=cache,
        _mm_cache_invalidation_lock=threading.Lock(),
        _pending_mm_cache_invalidations=set(),
    )
    processor = _processor()
    processor.engine_client = SimpleNamespace(
        input_processor=_InjectingInputProcessor(renderer=renderer),
        renderer=renderer,
    )
    monkeypatch.setattr(
        mod, "decode_mm_kwargs_item", lambda payload: _real_kwargs_item()
    )
    receiver = SimpleNamespace(
        receive=AsyncMock(return_value={"__pickled_kwargs_item__": [b"payload"]})
    )
    image = Image.new("RGB", (1, 1))
    processor.image_loader.load_image_batch.return_value = [image]
    processor.video_loader.load_video_batch.return_value = [object()]
    transferred_hash = "0123456789abcdef"
    marked_hash = transferred_hash + "0" * 48

    async def transfer(extra_args, metadata_hashes):
        await processor._receive_mm_kwargs(
            {
                **extra_args,
                "mm_placeholders": [[1, 2]],
                "expanded_token_ids": [10, 11, 12],
            },
            "shm",
            receiver,
            SimpleNamespace(modality="image", mm_hashes=metadata_hashes),
        )

    async def render_raw(multi_modal_data, extra_args):
        await processor.prepare_input(
            {
                "token_ids": [1, 2],
                "multi_modal_data": multi_modal_data,
                "extra_args": extra_args,
            },
            "raw",
            None,
            DisaggregationMode.AGGREGATED,
        )
        # vLLM drains the queue when the render starts.
        renderer.drain_mm_cache_invalidations()

    image_url = {"image_url": [{"Url": "https://example.com/a.png"}]}
    await transfer({"mm_hashes": [transferred_hash]}, [])
    assert cache.is_cached_item(marked_hash)

    # A raw request for a hash that was never transferred queues nothing.
    other_hash = "fedcba9876543210" + "0" * 48
    cache.get_and_update_item((_real_kwargs_item(), ["update"]), other_hash)
    await render_raw(image_url, {"mm_hashes": ["fedcba9876543210"]})
    assert cache.is_cached_item(other_hash)

    await render_raw(image_url, {"mm_hashes": [transferred_hash]})
    assert not cache.is_cached_item(marked_hash)

    # The render caches the real prompt updates; later requests keep them.
    cache.get_and_update_item((_real_kwargs_item(), ["update"]), marked_hash)
    await transfer({"mm_hashes": [transferred_hash]}, [])
    await render_raw(image_url, {"mm_hashes": [transferred_hash]})
    assert cache.get_and_update_item(None, marked_hash) == (None, ["update"])

    # A new forwarded hash is recorded; a raw item with no Dynamo UUID cannot
    # hit it, so it must stay cached below.
    new_marked_hash = "1111111111111111" + "0" * 48
    await transfer({"mm_hashes": ["1111111111111111"]}, [])
    assert processor._injected_mm_hashes == {new_marked_hash: False}

    # Without forwarded hashes, the transfer injects under vLLM's native hash.
    # Past the prune point, the record drops hashes vLLM no longer caches.
    processor._injected_mm_hashes["evicted_hash"] = True
    processor._injected_mm_hashes_prune_at = 1
    await transfer({}, ["native_hash"])
    assert cache.is_cached_item("native_hash")
    assert processor._injected_mm_hashes == {
        new_marked_hash: False,
        "native_hash": True,
    }
    assert processor._injected_mm_hashes_prune_at == mod._INJECTED_MM_HASHES_PRUNE_AT

    await render_raw(
        {"video_url": [{"Url": "https://example.com/v.mp4"}]},
        {"mm_processor_kwargs": {"fps": 1}},
    )
    assert not cache.is_cached_item("native_hash")
    assert cache.is_cached_item(new_marked_hash)
    assert processor._injected_mm_hashes == {new_marked_hash: False}
    assert cache.is_cached_item(marked_hash)


def _real_kwargs_item(key: str = "pixel_values"):
    """Build a real vLLM ``MultiModalKwargsItem`` for the transfer tests."""
    from vllm.multimodal.inputs import (
        MultiModalBatchedField,
        MultiModalFieldElem,
        MultiModalKwargsItem,
    )

    elem = MultiModalFieldElem(
        data=torch.arange(8, dtype=torch.float32),
        field=MultiModalBatchedField(),
    )
    return MultiModalKwargsItem({key: elem})


@pytest.mark.asyncio
async def test_receive_transferred_kwargs_rejects_pickle_payload():
    """A pickle-format payload must fail closed, not deserialize.

    The transfer uses vLLM's typed msgpack decoder, so a payload in the old
    pickle wire format (or any foreign bytes) fails the decode. The pre-fix
    worker ran pickle.loads on this payload and accepted the item, so this
    assertion fails there.
    """
    import pickle

    processor = _processor()
    processor.engine_client = SimpleNamespace(input_processor=None)
    payload = pickle.dumps(_real_kwargs_item())
    receiver = SimpleNamespace(
        receive=AsyncMock(return_value={"__pickled_kwargs_item__": [payload]})
    )

    with pytest.raises(mod.MultimodalTransferError, match="Multimodal SHM"):
        await processor._receive_mm_kwargs(
            {
                "mm_hashes": ["0123456789abcdef"],
                "mm_placeholders": [[1, 2]],
                "expanded_token_ids": [10, 11, 12],
            },
            "shm",
            receiver,
            SimpleNamespace(modality="image", mm_hashes=[]),
        )


_LOG_SENTINEL = "zzsentinelzz"


def _undecodable_payload(case: str) -> bytes:
    """Return a payload that fails to decode and carries the log sentinel."""
    import pickle
    import struct

    from msgspec import msgpack
    from vllm.v1.serial_utils import CUSTOM_TYPE_PICKLE

    from dynamo.common.multimodal.mm_kwargs_transfer import _pack_buffers

    sentinel = _LOG_SENTINEL.encode()
    if case == "pickle_format":
        # The wire format of a frontend on the previous release.
        return pickle.dumps(_real_kwargs_item(key=_LOG_SENTINEL))
    if case == "short_frame":
        # The declared buffer length runs past the end of the frame.
        return struct.pack("<I", 1) + struct.pack("<Q", 999) + sentinel
    if case == "wrong_structure":
        # A well-formed frame whose message is not a kwargs item.
        return _pack_buffers([msgpack.encode(_LOG_SENTINEL)])
    # A frame that carries the serializer's pickle extension code.
    return _pack_buffers([msgpack.encode(msgpack.Ext(CUSTOM_TYPE_PICKLE, sentinel))])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case", ["pickle_format", "short_frame", "wrong_structure", "pickle_ext_code"]
)
async def test_receive_transfer_failure_log_omits_payload_bytes(case, caplog):
    """A payload that fails to decode fails closed without logging its bytes."""
    processor = _processor()
    processor.engine_client = SimpleNamespace(input_processor=None)
    payload = _undecodable_payload(case)
    # The sentinel is in the payload, so an echo of the bytes would show it.
    assert _LOG_SENTINEL.encode() in payload
    receiver = SimpleNamespace(
        receive=AsyncMock(return_value={"__pickled_kwargs_item__": [payload]})
    )

    with caplog.at_level("DEBUG"):
        with pytest.raises(mod.MultimodalTransferError):
            await processor._receive_mm_kwargs(
                {
                    "mm_hashes": ["0123456789abcdef"],
                    "mm_placeholders": [[1, 2]],
                    "expanded_token_ids": [10, 11, 12],
                },
                "shm",
                receiver,
                SimpleNamespace(modality="image", mm_hashes=[]),
            )

    # Positive control: the failure itself was logged and captured.
    assert "multimodal transfer failed" in caplog.text
    assert _LOG_SENTINEL not in caplog.text


@pytest.mark.asyncio
async def test_receive_refuses_pickle_extension_code_with_insecure_flag(
    monkeypatch, caplog
):
    """With VLLM_ALLOW_INSECURE_SERIALIZATION set, the worker still refuses.

    The frame carries the pickle extension code with dummy bytes, not a pickle
    object. vLLM's own decoder would try to unpickle them when the variable is
    set. The worker must refuse the code and fail closed instead.
    """
    import vllm.envs as envs
    from msgspec import msgpack
    from vllm.v1.serial_utils import CUSTOM_TYPE_PICKLE

    from dynamo.common.multimodal.mm_kwargs_transfer import _pack_buffers

    envs.disable_envs_cache()
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    assert envs.VLLM_ALLOW_INSECURE_SERIALIZATION is True

    processor = _processor()
    processor.engine_client = SimpleNamespace(input_processor=None)
    ext = msgpack.Ext(CUSTOM_TYPE_PICKLE, b"\x00 not a pickle")
    receiver = SimpleNamespace(
        receive=AsyncMock(
            return_value={
                "__pickled_kwargs_item__": [_pack_buffers([msgpack.encode(ext)])]
            }
        )
    )

    with caplog.at_level("DEBUG"):
        with pytest.raises(mod.MultimodalTransferError):
            await processor._receive_mm_kwargs(
                {
                    "mm_hashes": ["0123456789abcdef"],
                    "mm_placeholders": [[1, 2]],
                    "expanded_token_ids": [10, 11, 12],
                },
                "shm",
                receiver,
                SimpleNamespace(modality="image", mm_hashes=[]),
            )

    assert "multimodal transfer failed" in caplog.text
    # The logged cause is the refusal, not an attempt to unpickle the data.
    assert "Extension type code 1 is not supported" in caplog.text


def test_build_prefill_handoff_dispatches_by_model_and_forwards_processor_kwargs(
    monkeypatch,
):
    mm_data = {"image": object()}
    qwen_processor = _processor()
    llava_processor = _processor(model="llava-hf/llava-1.5-7b-hf")
    observed = {}

    def fake_build_qwen(data, params, processor_kwargs):
        observed["processor_kwargs"] = processor_kwargs
        return {"image_grid_thw": [[1, 2, 2]]}

    monkeypatch.setattr(
        mod,
        "build_qwen_embedding_params",
        fake_build_qwen,
    )

    assert qwen_processor.build_prefill_handoff(
        multi_modal_data=mm_data,
        prompt_token_ids=[1, 99, 2],
        mm_processor_kwargs={"max_pixels": 1003520},
    ) == {"image_grid_thw": [[1, 2, 2]]}
    assert observed["processor_kwargs"] == {"max_pixels": 1003520}
    assert llava_processor.build_prefill_handoff(
        multi_modal_data=mm_data,
        prompt_token_ids=[1, 99, 2],
    ) == {"expanded_prompt_token_ids": [1, 99, 2]}


def test_qwen_handoff_applies_per_request_pixel_overrides(monkeypatch):
    from PIL import Image

    base_params = qwen_mod.QwenGridParams(
        patch_size=16,
        merge_size=2,
        factor=32,
        min_pixels=65536,
        max_pixels=16777216,
        vision_hidden_dim=2048,
        decode_embedding_dim=2048,
    )
    captured = {}

    def fake_compute(image_data, params):
        captured["params"] = params
        return [[1, 8, 8]], [16, params.vision_hidden_dim]

    monkeypatch.setattr(qwen_mod, "_compute_qwen_grid_thw", fake_compute)

    result = qwen_mod.build_qwen_embedding_params(
        {"image": Image.new("RGB", (64, 64))},
        base_params,
        {"min_pixels": 1024, "max_pixels": 4096},
    )

    assert result == {
        "image_grid_thw": [[1, 8, 8]],
        "embeddings_shape": [16, 2048],
    }
    assert captured["params"].min_pixels == 1024
    assert captured["params"].max_pixels == 4096


def test_qwen_prefill_handoff_fails_fast_without_grid_metadata(monkeypatch):
    processor = _processor()
    monkeypatch.setattr(
        mod, "load_qwen_grid_params", lambda model, trust_remote_code=False: None
    )

    with pytest.raises(RuntimeError, match="cannot initialize decode mRoPE"):
        processor.initialize_prefill_handoff()


def test_qwen_handoff_computes_grid_for_pil_images():
    from PIL import Image

    result = qwen_mod.build_qwen_embedding_params(
        {"image": Image.new("RGB", (640, 480))},
        qwen_mod.QwenGridParams(
            patch_size=16,
            merge_size=2,
            factor=32,
            min_pixels=65536,
            max_pixels=16777216,
            vision_hidden_dim=2048,
            decode_embedding_dim=8192,
        ),
    )

    assert result == {
        "image_grid_thw": [[1, 30, 40]],
        "embeddings_shape": [300, 8192],
    }


def test_qwen_handoff_accepts_encoder_embeddings():
    processor = _processor()
    result = processor.build_prefill_handoff(
        multi_modal_data={
            "image": {
                "image_embeds": torch.randn(1, 256, 1024),
                "image_grid_thw": torch.tensor([[1, 16, 16]]),
            }
        },
        prompt_token_ids=[1, 2, 3],
    )

    assert result == {
        "image_grid_thw": [[1, 16, 16]],
        "embeddings_shape": [1, 256, 1024],
    }


# --- Kimi-K3 structural-pad -> checkpoint-native expansion -------------------

_K3_PAD_ID = 163605
_K3_NATIVE_IDS = [27, 91, 74, 30223, 11947, 114136, 91, 29]


def _k3_processor(
    *,
    model_type: str = "kimi_k3",
    unified_vision_chunk: bool = False,
    pad_id: object = _K3_PAD_ID,
    image_placeholder: object = "<|kimi_image_placeholder|>",
    native_ids: object = _K3_NATIVE_IDS,
) -> tuple[mod.VllmMultimodalRequestProcessor, MagicMock]:
    tokenizer = SimpleNamespace(
        encode=MagicMock(return_value=native_ids),
    )
    engine_client = SimpleNamespace(
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(
                    model_type=model_type,
                    media_placeholder_token_id=pad_id,
                    image_placeholder=image_placeholder,
                    use_unified_vision_chunk=unified_vision_chunk,
                )
            )
        ),
        get_tokenizer=MagicMock(return_value=tokenizer),
    )
    processor = mod.VllmMultimodalRequestProcessor(
        model="moonshotai/Kimi-K3",
        engine_client=engine_client,
        enable_multimodal=True,
        use_unified_vision_chunk=unified_vision_chunk,
    )
    return processor, engine_client


@pytest.mark.parametrize("model_type", ["kimi_k3", "kimi_k31"])
def test_k3_pad_expands_once_for_scalar_image(model_type):
    processor, _ = _k3_processor(model_type=model_type)

    result = processor._expand_kimi_k3_pads(
        [1, _K3_PAD_ID, 2],
        {"image": object()},
    )

    assert result == [1, *_K3_NATIVE_IDS, 2]


@pytest.mark.parametrize("model_type", ["kimi_k3", "kimi_k31"])
def test_k3_pad_expands_once_per_image(model_type):
    processor, _ = _k3_processor(model_type=model_type)

    result = processor._expand_kimi_k3_pads(
        [_K3_PAD_ID, 7, _K3_PAD_ID],
        {"image": [object(), object()]},
    )

    assert result == [*_K3_NATIVE_IDS, 7, *_K3_NATIVE_IDS]


def test_k3_pad_expands_for_unified_vision_chunk():
    processor, _ = _k3_processor(unified_vision_chunk=True)

    result = processor._expand_kimi_k3_pads(
        [1, _K3_PAD_ID, 2],
        {"vision_chunk": object()},
    )

    assert result == [1, *_K3_NATIVE_IDS, 2]


def test_k3_mismatched_pad_count_is_rejected():
    processor, _ = _k3_processor()

    with pytest.raises(mod.InvalidArgument, match="refusing to expand"):
        processor._expand_kimi_k3_pads(
            [_K3_PAD_ID],
            {"image": [object(), object()]},
        )


def test_k3_already_native_prompt_is_untouched():
    processor, _ = _k3_processor()
    native_prompt = [1, *_K3_NATIVE_IDS, 2]

    result = processor._expand_kimi_k3_pads(
        native_prompt,
        {"image": object()},
    )

    assert result is native_prompt


def test_non_k3_model_is_never_rewritten_and_resolution_is_cached():
    processor, engine_client = _k3_processor(model_type="qwen3_vl")
    tokens = [1, _K3_PAD_ID, 2]

    assert processor._expand_kimi_k3_pads(tokens, {"image": object()}) is tokens
    assert processor._expand_kimi_k3_pads(tokens, {"image": object()}) is tokens
    engine_client.get_tokenizer.assert_not_called()


def test_incomplete_engine_metadata_is_not_cached():
    processor, engine_client = _k3_processor()
    engine_client.vllm_config.model_config.hf_config = None

    assert processor._kimi_k3_pad_expansion() is None

    _, ready_engine_client = _k3_processor()
    engine_client.vllm_config.model_config.hf_config = (
        ready_engine_client.vllm_config.model_config.hf_config
    )
    assert processor._kimi_k3_pad_expansion() == (_K3_PAD_ID, _K3_NATIVE_IDS)


def test_k3_without_raw_image_media_is_untouched():
    processor, engine_client = _k3_processor(pad_id=None)
    tokens = [1, _K3_PAD_ID, 2]

    assert processor._expand_kimi_k3_pads(tokens, None) is tokens
    assert processor._expand_kimi_k3_pads(tokens, {}) is tokens
    assert processor._expand_kimi_k3_pads(tokens, {"video": object()}) is tokens
    assert processor._expand_kimi_k3_pads(tokens, {"image": []}) is tokens
    engine_client.get_tokenizer.assert_not_called()


@pytest.mark.parametrize(
    ("pad_id", "image_placeholder", "native_ids", "message"),
    [
        (None, "<|kimi_image_placeholder|>", _K3_NATIVE_IDS, "integer"),
        (_K3_PAD_ID, "", _K3_NATIVE_IDS, "non-empty image_placeholder"),
        (_K3_PAD_ID, "<|kimi_image_placeholder|>", [], "non-empty integer"),
        (_K3_PAD_ID, "<|kimi_image_placeholder|>", ["bad"], "non-empty integer"),
    ],
)
@pytest.mark.parametrize("model_type", ["kimi_k3", "kimi_k31"])
def test_invalid_k3_metadata_fails_fast(
    pad_id: object,
    image_placeholder: object,
    native_ids: object,
    message: str,
    model_type: str,
):
    processor, _ = _k3_processor(
        model_type=model_type,
        pad_id=pad_id,
        image_placeholder=image_placeholder,
        native_ids=native_ids,
    )

    with pytest.raises(ValueError, match=message):
        processor._expand_kimi_k3_pads(
            [_K3_PAD_ID],
            {"image": object()},
        )


def test_k3_tokenizer_failure_is_not_cached_or_suppressed():
    processor, engine_client = _k3_processor()
    engine_client.get_tokenizer.side_effect = RuntimeError("tokenizer failed")

    for _ in range(2):
        with pytest.raises(RuntimeError, match="tokenizer failed"):
            processor._expand_kimi_k3_pads(
                [_K3_PAD_ID],
                {"image": object()},
            )
    assert engine_client.get_tokenizer.call_count == 2


def test_k3_successful_mapping_is_cached():
    processor, engine_client = _k3_processor()

    for _ in range(2):
        assert (
            processor._expand_kimi_k3_pads(
                [_K3_PAD_ID],
                {"image": object()},
            )
            == _K3_NATIVE_IDS
        )
    engine_client.get_tokenizer.assert_called_once_with()


def test_k3_long_prompt_splices_only_rare_pads():
    processor, _ = _k3_processor()
    tokens = list(range(100_000))
    tokens[10] = _K3_PAD_ID
    tokens[-10] = _K3_PAD_ID

    result = processor._expand_kimi_k3_pads(
        tokens,
        {"image": [object(), object()]},
    )

    assert result[:10] == tokens[:10]
    assert result[10 : 10 + len(_K3_NATIVE_IDS)] == _K3_NATIVE_IDS
    assert result[-(len(_K3_NATIVE_IDS) + 9) : -9] == _K3_NATIVE_IDS
    assert len(result) == len(tokens) + 2 * (len(_K3_NATIVE_IDS) - 1)


# --- Per-model image placeholder dispatch ------------------------------------

_IMG, _IMG_BREAK, _IMG_END = 10, 12, 13


def _mistral_processor(
    tokenizer: object,
) -> tuple[mod.VllmMultimodalRequestProcessor, SimpleNamespace]:
    engine_client = SimpleNamespace(get_tokenizer=MagicMock(return_value=tokenizer))
    processor = mod.VllmMultimodalRequestProcessor(
        model="mistral",
        engine_client=engine_client,
        enable_multimodal=True,
        use_unified_vision_chunk=False,
    )
    return processor, engine_client


def _mistral_tokenizer() -> SimpleNamespace:
    """A Mistral tokenizer whose image encoder spends one token per 28 pixels."""
    encoder = SimpleNamespace(
        special_ids=SimpleNamespace(img=_IMG, img_break=_IMG_BREAK, img_end=_IMG_END),
        _image_to_num_tokens=lambda image: (
            (image.size[0] - 1) // 28 + 1,
            (image.size[1] - 1) // 28 + 1,
        ),
    )
    return SimpleNamespace(instruct=SimpleNamespace(mm_encoder=encoder))


def test_mistral_build_tokens_prompt_expands_placeholders():
    processor, _ = _mistral_processor(_mistral_tokenizer())

    prompt = processor.build_tokens_prompt(
        {"token_ids": [1, _IMG, 2], "multi_modal_uuids": {"image_url": ["a"]}},
        {"image": Image.new("RGB", (56, 28))},
        None,
        mm_uuids=None,
    )

    # A 56x28 image is a 2x1 grid.
    assert prompt["prompt_token_ids"] == [1, _IMG, _IMG, _IMG_END, 2]


@pytest.mark.parametrize(
    "tokenizer",
    [SimpleNamespace(encode=MagicMock()), None],
    ids=["no-mm-encoder", "missing"],
)
def test_non_mistral_tokenizers_are_never_rewritten(tokenizer: object):
    processor, engine_client = _mistral_processor(tokenizer)
    tokens = [1, _IMG, 2]

    assert processor._adapt_image_placeholders(tokens, {"image": object()}) is tokens
    assert processor._adapt_image_placeholders(tokens, {"image": object()}) is tokens
    # A known non-Mistral tokenizer is resolved once; a missing one is retried.
    assert engine_client.get_tokenizer.call_count == (2 if tokenizer is None else 1)


def test_text_only_requests_never_resolve_the_tokenizer():
    processor, engine_client = _mistral_processor(_mistral_tokenizer())
    tokens = [1, _IMG, 2]

    assert processor._adapt_image_placeholders(tokens, None) is tokens
    assert processor._adapt_image_placeholders(tokens, {}) is tokens
    engine_client.get_tokenizer.assert_not_called()


@pytest.mark.parametrize("model_type", ["kimi_k3", "kimi_k31"])
def test_k3_placeholders_skip_the_mistral_path(model_type: str):
    processor, engine_client = _k3_processor(model_type=model_type)

    result = processor._adapt_image_placeholders(
        [1, _K3_PAD_ID, 2], {"image": object()}
    )

    assert result == [1, *_K3_NATIVE_IDS, 2]
    engine_client.get_tokenizer.assert_called_once_with()


class TestLoadQwenGridParams:
    """Tests for embedding dimensions loaded from Qwen vision configs."""

    @pytest.mark.parametrize(
        ("deepstack_config", "expected_decode_embedding_dim"),
        [
            pytest.param(
                {"deepstack_visual_indexes": [8, 16, 24]}, 8192, id="deepstack"
            ),
            pytest.param({"deepstack_visual_indexes": []}, 2048, id="empty"),
            pytest.param({"deepstack_visual_indexes": None}, 2048, id="none"),
            pytest.param({}, 2048, id="missing"),
        ],
    )
    def test_decode_embedding_dim(
        self, deepstack_config, expected_decode_embedding_dim
    ):
        processor = SimpleNamespace(
            patch_size=16, merge_size=2, min_pixels=65536, max_pixels=16777216
        )
        vision_config = SimpleNamespace(
            hidden_size=1024, out_hidden_size=2048, **deepstack_config
        )
        with (
            patch.object(
                qwen_mod.AutoImageProcessor, "from_pretrained", return_value=processor
            ),
            patch.object(
                qwen_mod.AutoConfig,
                "from_pretrained",
                return_value=SimpleNamespace(vision_config=vision_config),
            ),
        ):
            params = qwen_mod.load_qwen_grid_params("Qwen/Qwen3-VL-2B-Instruct")

        assert params is not None
        assert params.vision_hidden_dim == 2048
        # DeepStack concatenates intermediate outputs with the final vision output.
        assert params.decode_embedding_dim == expected_decode_embedding_dim


def test_unsupported_audio_is_rejected_before_any_media_loader(monkeypatch):
    processor = _processor(media_limits={"image": 8, "video": 8})
    monkeypatch.setattr(
        processor, "_supported_modalities", lambda: frozenset({"image", "video"})
    )
    request = {
        "token_ids": [1, 2, 3],
        "multi_modal_data": {
            "image_url": [{"Url": "https://example.com/image.png"}],
            "audio_url": [{"Url": "https://example.com/clip.wav"}],
        },
    }

    with pytest.raises(mod.InvalidArgument, match="Model does not support audio input"):
        processor.validate_multimodal_request(request)

    processor.audio_loader.load_audio_batch.assert_not_awaited()
    processor.audio_loader.load_audio.assert_not_awaited()
    processor.image_loader.load_image_batch.assert_not_awaited()
    processor.video_loader.load_video_batch.assert_not_awaited()


def test_image_and_video_remain_allowed_when_audio_is_unsupported(monkeypatch):
    processor = _processor(media_limits={"image": 8, "video": 1})
    monkeypatch.setattr(
        processor, "_supported_modalities", lambda: frozenset({"image", "video"})
    )
    processor.validate_multimodal_request(
        {
            "multi_modal_data": {
                "image_url": [{"Url": "https://example.com/image.png"}],
                "video_url": [{"Url": "https://example.com/video.mp4"}],
            }
        }
    )


def test_unified_vision_chunk_image_is_allowed(monkeypatch):
    processor = _processor(unified_vision_chunk=True, media_limits={"vision_chunk": 8})
    monkeypatch.setattr(
        processor, "_supported_modalities", lambda: frozenset({"vision_chunk"})
    )
    processor.validate_multimodal_request(
        {"multi_modal_data": {"image_url": [{"Url": "https://example.com/image.png"}]}}
    )


def test_zero_video_limit_rejects_before_any_media_loader():
    processor = _processor(media_limits={"image": 8, "video": 0})
    processor.embedding_loader = SimpleNamespace(load_multimodal_embeddings=AsyncMock())
    request = {
        "token_ids": [1, 2, 3],
        "multi_modal_data": {
            "image_url": [{"Url": "https://example.com/image.png"}],
            "video_url": [{"Url": "rejected-video"}],
        },
    }

    with pytest.raises(mod.InvalidArgument, match="At most 0 video"):
        processor.validate_multimodal_request(request)

    processor.video_loader.load_video_batch.assert_not_awaited()
    processor.image_loader.load_image_batch.assert_not_awaited()
    processor.audio_loader.load_audio_batch.assert_not_awaited()
    processor.embedding_loader.load_multimodal_embeddings.assert_not_awaited()


@pytest.mark.parametrize(
    "modality,limit,count",
    [("image", 8, 9), ("video", 1, 2), ("audio", 2, 3)],
)
def test_media_item_limits_are_checked_before_loading(modality, limit, count):
    processor = _processor(media_limits={modality: limit})
    request = {
        "multi_modal_data": {
            f"{modality}_url": [{"Url": "https://example.com/media"}] * count
        }
    }
    with pytest.raises(mod.InvalidArgument, match=f"At most {limit} {modality}"):
        processor.validate_multimodal_request(request)


@pytest.mark.parametrize("count", [0, 1])
def test_video_at_configured_limit_is_allowed(count):
    processor = _processor(media_limits={"video": 1})
    processor.validate_multimodal_request(
        {"multi_modal_data": {"video_url": [{"Url": "video"}] * count}}
    )


def test_zero_video_limit_preserves_image_only_requests():
    processor = _processor(media_limits={"image": 8, "video": 0})
    processor.validate_multimodal_request(
        {"multi_modal_data": {"image_url": [{"Url": "image"}] * 8}}
    )


@pytest.mark.parametrize("unified_vision_chunk", [False, True])
@pytest.mark.parametrize(
    "image_limit,chunk_limit,count",
    [(0, 2, 1), (8, 0, 1), (8, 2, 3)],
)
def test_image_admission_uses_model_modality_limit(
    unified_vision_chunk, image_limit, chunk_limit, count
):
    processor = _processor(
        unified_vision_chunk=unified_vision_chunk,
        media_limits={"image": image_limit, "vision_chunk": chunk_limit},
    )
    request = {
        "multi_modal_data": {
            "image_url": [{"Url": "https://example.com/image.png"}] * count
        }
    }
    limit = chunk_limit if unified_vision_chunk else image_limit
    if count > limit:
        with pytest.raises(mod.InvalidArgument, match=f"At most {limit} image"):
            processor.validate_multimodal_request(request)
    else:
        processor.validate_multimodal_request(request)

    processor.image_loader.load_image_batch.assert_not_awaited()


@pytest.mark.parametrize("kwargs_location", ["top_level", "extra_args"])
@pytest.mark.parametrize("audio_limit,explicit_audio_count", [(0, 0), (1, 1)])
def test_video_derived_audio_rejects_before_any_media_loader(
    kwargs_location, audio_limit, explicit_audio_count
):
    processor = _processor(media_limits={"video": 1, "audio": audio_limit})
    processor.embedding_loader = SimpleNamespace(load_multimodal_embeddings=AsyncMock())
    request = {
        "token_ids": [1, 2, 3],
        "multi_modal_data": {
            "video_url": [{"Url": "https://example.com/video.mp4"}],
            "audio_url": [{"Url": "https://example.com/audio.wav"}]
            * explicit_audio_count,
        },
    }
    kwargs = {"mm_processor_kwargs": {"use_audio_in_video": True}}
    if kwargs_location == "extra_args":
        request["extra_args"] = kwargs
    else:
        request.update(kwargs)

    with pytest.raises(mod.InvalidArgument, match=f"At most {audio_limit} audio"):
        processor.validate_multimodal_request(request)

    processor.video_loader.load_video_batch.assert_not_awaited()
    processor.image_loader.load_image_batch.assert_not_awaited()
    processor.audio_loader.load_audio_batch.assert_not_awaited()
    processor.audio_loader.load_audio.assert_not_awaited()
    processor.embedding_loader.load_multimodal_embeddings.assert_not_awaited()


@pytest.mark.parametrize("kwargs_location", ["top_level", "extra_args"])
@pytest.mark.parametrize("use_audio_in_video,audio_limit", [(False, 0), (True, 1)])
def test_video_derived_audio_respects_flag_and_limit(
    kwargs_location, use_audio_in_video, audio_limit
):
    processor = _processor(media_limits={"video": 1, "audio": audio_limit})
    request = {"multi_modal_data": {"video_url": [{"Url": "video"}]}}
    kwargs = {"mm_processor_kwargs": {"use_audio_in_video": use_audio_in_video}}
    if kwargs_location == "extra_args":
        request["extra_args"] = kwargs
    else:
        request.update(kwargs)
    processor.validate_multimodal_request(request)


@pytest.mark.parametrize("value", [None, [1, 2], {"atoms": ["C", "O"]}])
def test_custom_payload_values_and_repeated_parts(value):
    single, media = mod._split_multimodal_data(
        {"multi_modal_data": {"custom": [{"Json": value}]}}
    )
    assert single == {"custom": value}
    assert not media
    repeated, _ = mod._split_multimodal_data(
        {"multi_modal_data": {"custom": [{"Json": value}, {"Json": value}]}}
    )
    assert repeated == {"custom": [value, value]}


@pytest.mark.asyncio
async def test_custom_and_media_engine_key_collision_is_rejected():
    processor = _processor()
    processor.extract_multimodal_data = AsyncMock(
        return_value={"image": [Image.new("RGB", (1, 1))]}
    )
    request = {
        "token_ids": [1, 2, 3],
        "multi_modal_data": {
            "image_url": [{"Url": "https://image"}],
            "image": [{"Json": {"data": "opaque"}}],
        },
    }
    with pytest.raises(mod.InvalidArgument, match="same engine modality"):
        await _prepare_prompt(
            processor, request, "request-1", None, DisaggregationMode.AGGREGATED
        )


@pytest.mark.asyncio
async def test_custom_json_cannot_merge_with_processed_media():
    processor = _processor()
    processor.try_receive_mm_kwargs = AsyncMock(
        return_value={"type": "multimodal", "prompt_token_ids": [1, 99, 2]}
    )
    request = {
        "token_ids": [1, 2],
        "multi_modal_data": {
            "image_url": [{"Url": "https://image"}],
            "chemistry": [{"Json": {"data": "opaque"}}],
        },
    }

    with pytest.raises(mod.InvalidArgument, match="frontend-processed multimodal"):
        await processor.prepare_input(
            request, "request-1", None, DisaggregationMode.AGGREGATED
        )


# --- Inkling 2 Jinja seed-pad stripping & RGBA checkerboard ------------------

_INKLING2_MARKER_ID = 200005
_INKLING2_PAD_ID = 200054
_INKLING2_END_MSG_ID = 200010


def _inkling2_processor(
    *,
    model_type: str = "inkling2_loop",
    real_image_loader: bool = False,
) -> tuple[mod.VllmMultimodalRequestProcessor, MagicMock]:
    def _encode(text: str, add_special_tokens: bool = False) -> list[int]:
        mapping = {
            "<|content_image|>": [_INKLING2_MARKER_ID],
            "<|unused_200054|>": [_INKLING2_PAD_ID],
        }
        return mapping.get(text, [999])

    tokenizer = SimpleNamespace(encode=MagicMock(side_effect=_encode))
    engine_client = SimpleNamespace(
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(model_type=model_type)
            )
        ),
        get_tokenizer=MagicMock(return_value=tokenizer),
    )
    processor = mod.VllmMultimodalRequestProcessor(
        model="thinkingmachines/Inkling-2-Mini",
        engine_client=engine_client,
        enable_multimodal=True,
        image_loader=None
        if real_image_loader
        else SimpleNamespace(load_image_batch=AsyncMock(return_value=[])),
        use_unified_vision_chunk=False,
    )
    return processor, engine_client


@pytest.mark.parametrize("model_type", ["inkling2", "inkling2_loop"])
def test_inkling2_strips_jinja_seed_pads_before_vllm_expansion(model_type: str):
    processor, engine_client = _inkling2_processor(model_type=model_type)
    tokens = [
        200000,
        _INKLING2_MARKER_ID,
        _INKLING2_PAD_ID,
        _INKLING2_END_MSG_ID,
        200000,
        _INKLING2_MARKER_ID,
        _INKLING2_PAD_ID,
        _INKLING2_END_MSG_ID,
    ]

    adapted = processor._adapt_image_placeholders(
        tokens, {"image": [object(), object()]}
    )

    assert adapted == [
        200000,
        _INKLING2_MARKER_ID,
        _INKLING2_END_MSG_ID,
        200000,
        _INKLING2_MARKER_ID,
        _INKLING2_END_MSG_ID,
    ]
    engine_client.get_tokenizer.assert_called_once_with()


def test_inkling2_leaves_bare_vllm_renderer_markers_unchanged():
    processor, _ = _inkling2_processor()
    tokens = [200000, _INKLING2_MARKER_ID, _INKLING2_END_MSG_ID]

    assert processor._adapt_image_placeholders(tokens, {"image": [object()]}) is tokens


def test_inkling2_rejects_image_count_mismatch_and_mixed_framing():
    processor, _ = _inkling2_processor()

    with pytest.raises(mod.InvalidArgument, match=r"carries 1 <\|content_image\|>"):
        processor._adapt_image_placeholders(
            [200000, _INKLING2_MARKER_ID, _INKLING2_PAD_ID, _INKLING2_END_MSG_ID],
            {"image": [object(), object()]},
        )

    mixed = [
        200000,
        _INKLING2_MARKER_ID,
        _INKLING2_PAD_ID,
        _INKLING2_END_MSG_ID,
        200000,
        _INKLING2_MARKER_ID,
        _INKLING2_END_MSG_ID,
    ]
    with pytest.raises(mod.InvalidArgument, match="mixes bare"):
        processor._adapt_image_placeholders(mixed, {"image": [object(), object()]})


@pytest.mark.asyncio
async def test_inkling2_image_loader_composites_transparency_on_checkerboard():
    processor, _ = _inkling2_processor(real_image_loader=True)
    image = Image.new("RGBA", (16, 16), color=(0, 0, 0, 0))
    # Semi-transparent pixel (alpha=128) over both checkerboard shades (204 and 153)
    image.putpixel((1, 0), (10, 120, 230, 128))
    image.putpixel((9, 0), (10, 120, 230, 128))
    buf = BytesIO()
    image.save(buf, format="PNG")
    data_url = f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"

    loaded = await processor.image_loader.load_image(data_url)

    assert loaded.mode == "RGB"
    pixels = np.asarray(loaded)
    assert int(pixels[0, 0, 0]) == 204
    assert int(pixels[0, 8, 0]) == 153
    assert int(pixels[8, 0, 0]) == 153
    assert int(pixels[8, 8, 0]) == 204
    assert tuple(int(c) for c in pixels[0, 1]) == (
        (10 * 128 + 204 * 127 + 127) // 255,
        (120 * 128 + 204 * 127 + 127) // 255,
        (230 * 128 + 204 * 127 + 127) // 255,
    )
    assert tuple(int(c) for c in pixels[0, 9]) == (
        (10 * 128 + 153 * 127 + 127) // 255,
        (120 * 128 + 153 * 127 + 127) // 255,
        (230 * 128 + 153 * 127 + 127) // 255,
    )
