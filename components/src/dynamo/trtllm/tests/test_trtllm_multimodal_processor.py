# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""process_openai_request must let client-error types from image and embedding
loading propagate (so the frontend returns a 4xx) instead of swallowing them to
None."""

import asyncio
import base64
import http.server
import io
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call

import numpy as np
import pytest
import pytest_asyncio
import soundfile as sf
import torch
from PIL import Image
from safetensors.torch import save as safetensors_save

# multimodal_processor imports tensorrt_llm, whose import needs CUDA. -m selection
# happens after collection, so this module is still imported on the CPU-only step;
# skip at collection there to avoid an ImportError. GPU runs it via the gpu_1 marker.
if not torch.cuda.is_available():
    pytest.skip(
        "CUDA/GPU not available, but tensorrt_llm import and the test require GPU.",
        allow_module_level=True,
    )

from tensorrt_llm import SamplingParams
from tensorrt_llm.inputs.registry import create_input_processor_with_hash

import dynamo.common.http as dynamo_http
from dynamo.common.http import HttpConfigurationError, HttpStatusError, HttpTimeoutError
from dynamo.common.http.aiohttp_client import AiohttpClient
from dynamo.common.http.base import HttpClient
from dynamo.common.http.url_validator import UrlValidationError, UrlValidationPolicy
from dynamo.llm.exceptions import InvalidArgument
from dynamo.trtllm import audio_loader as trt_audio
from dynamo.trtllm import multimodal_processor as mmp
from dynamo.trtllm.multimodal_processor import MultimodalRequestProcessor

pytestmark = [
    pytest.mark.unit,
    pytest.mark.trtllm,
    pytest.mark.multimodal,
    pytest.mark.pre_merge,
    pytest.mark.gpu_1,
]

# Intentionally unprofiled: these import-heavy, zero-VRAM tests run in the
# sequential GPU stage so TensorRT-LLM initialization is shared.


def test_image_loader_uses_trtllm_configured_limit(monkeypatch) -> None:
    image_loader = MagicMock()
    monkeypatch.setattr(mmp, "ImageLoader", image_loader)

    MultimodalRequestProcessor(
        model_type="multimodal",
        model_dir="unused",
        max_file_size_mb=200,
        tokenizer=MagicMock(),
    )

    image_loader.assert_called_once_with(
        enable_frontend_decoding=False,
        max_bytes=200 * 1024 * 1024,
    )


@pytest.fixture
def audio_registry(monkeypatch):
    monkeypatch.setattr(
        mmp,
        "MULTIMODAL_PLACEHOLDER_REGISTRY",
        SimpleNamespace(
            is_valid=lambda model_type, modality: model_type == "multimodal"
            and modality == "audio"
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("source_type", ["data", "https"])
async def test_audio_is_forwarded_to_trtllm_processor(
    source_type, monkeypatch, audio_registry
) -> None:
    clips = [
        (np.array([0.125, -0.25, 0.5], dtype=np.float32), 16000),
        (np.array([-0.5, 0.25, -0.125, 0.75], dtype=np.float32), 8000),
    ]
    audio_bytes = []
    for samples, sample_rate in clips:
        wav = io.BytesIO()
        sf.write(wav, samples, sample_rate, format="WAV", subtype="PCM_16")
        audio_bytes.append(wav.getvalue())
    if source_type == "data":
        urls = [
            "data:audio/wav;base64," + base64.b64encode(content).decode()
            for content in audio_bytes
        ]
    else:
        urls = ["https://example.com/first.wav", "https://example.com/second.wav"]
        monkeypatch.setattr(
            trt_audio, "validate_media_url", AsyncMock(side_effect=urls)
        )
        fetch = AsyncMock(side_effect=audio_bytes)
        monkeypatch.setattr(trt_audio, "fetch_bytes", fetch)

    processor = MultimodalRequestProcessor(
        model_type="multimodal",
        model_dir="unused",
        max_file_size_mb=10,
        tokenizer=MagicMock(),
    )
    result = await processor.process_openai_request(
        {
            "token_ids": [1, 2],
            "extra_args": {"formatted_prompt": "Transcribe <|audio|> then <|audio|>"},
            "multi_modal_data": {"audio_url": [{"Url": url} for url in urls]},
        },
        embeddings=None,
        ep_disaggregated_params=None,
    )

    assert result["prompt"] == "Transcribe <|audio|> then <|audio|>"
    assert "prompt_token_ids" not in result
    decoded = result["multi_modal_data"]["audio"]
    assert len(decoded) == len(clips)
    for (waveform, sample_rate), (samples, expected_rate) in zip(
        decoded, clips, strict=True
    ):
        np.testing.assert_array_equal(waveform, samples)
        assert sample_rate == expected_rate
    if source_type == "https":
        assert fetch.await_args_list == [
            call(
                url,
                30.0,
                policy=processor._url_policy,
                max_bytes=processor.max_file_size_bytes,
            )
            for url in urls
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("channels", [1, 2], ids=["mono", "stereo"])
@pytest.mark.parametrize("exceeds_limit", [False, True], ids=["at_limit", "over_limit"])
async def test_audio_loader_enforces_decoded_sample_limit(
    channels, exceeds_limit, monkeypatch
) -> None:
    max_samples = 64
    monkeypatch.setattr(trt_audio.AudioLoader, "_MAX_DECODED_SAMPLES", max_samples)
    frames = max_samples // channels + int(exceeds_limit)
    samples = np.full((frames, channels), 0.25, dtype=np.float32)
    clip = io.BytesIO()
    sf.write(clip, samples, 16000, format="FLAC", subtype="PCM_16")
    content = clip.getvalue()
    loader = trt_audio.AudioLoader(1024, UrlValidationPolicy.from_env())
    assert len(content) < 1024
    url = "data:audio/flac;base64," + base64.b64encode(content).decode()

    if exceeds_limit:
        with pytest.raises(HttpStatusError, match="Audio is too long") as excinfo:
            await loader.load_audio_batch([{"Url": url}])
        assert excinfo.value.status == 400
    else:
        [(waveform, sample_rate)] = await loader.load_audio_batch([{"Url": url}])
        assert waveform.size == max_samples
        expected = samples[:, 0] if channels == 1 else samples
        np.testing.assert_allclose(waveform, expected)
        assert sample_rate == 16000


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "code", [1, 2, 17], ids=["bad-content", "system", "allocation"]
)
async def test_audio_loader_distinguishes_soundfile_host_errors(code, monkeypatch):
    clip = io.BytesIO()
    sf.write(clip, np.zeros(16, dtype=np.float32), 16000, format="WAV")
    url = "data:audio/wav;base64," + base64.b64encode(clip.getvalue()).decode()
    loader = trt_audio.AudioLoader(1024, UrlValidationPolicy.from_env())
    error = sf.LibsndfileError(code)
    monkeypatch.setattr(sf, "SoundFile", MagicMock(side_effect=error))

    if code == 1:
        with pytest.raises(HttpStatusError) as excinfo:
            await loader.load_audio_batch([{"Url": url}])
        assert excinfo.value.status == 400
        assert excinfo.value.__cause__ is error
    else:
        with pytest.raises(sf.LibsndfileError) as excinfo:
            await loader.load_audio_batch([{"Url": url}])
        assert excinfo.value is error


@pytest.mark.asyncio
async def test_load_audio_batch_limits_concurrency_and_preserves_order(
    monkeypatch,
) -> None:
    loader = trt_audio.AudioLoader(1024, UrlValidationPolicy.from_env())
    started = [asyncio.Event() for _ in range(6)]
    release = [asyncio.Event() for _ in range(6)]
    finished = [asyncio.Event() for _ in range(6)]
    completion_order = []
    active = 0
    peak = 0

    async def load(index):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        started[index].set()
        try:
            await release[index].wait()
            completion_order.append(index)
            finished[index].set()
            return (index, 16000), "audio item"
        finally:
            active -= 1

    async def decode(content, source):
        return content

    monkeypatch.setattr(loader, "_fetch_audio", load)
    monkeypatch.setattr(loader, "_decode_audio", decode)
    batch = asyncio.create_task(loader.load_audio_batch(list(range(6))))
    try:
        for event in started[:4]:
            await asyncio.wait_for(event.wait(), timeout=5)
        assert active == 4
        assert not started[4].is_set()
        assert not started[5].is_set()

        for index in (3, 4, 5, 2, 1, 0):
            await asyncio.wait_for(started[index].wait(), timeout=5)
            release[index].set()
            await asyncio.wait_for(finished[index].wait(), timeout=5)

        result = await asyncio.wait_for(batch, timeout=5)
        assert peak == 4
        assert completion_order == [3, 4, 5, 2, 1, 0]
        assert result == [(index, 16000) for index in range(6)]
    finally:
        batch.cancel()
        await asyncio.gather(batch, return_exceptions=True)


@pytest.mark.asyncio
async def test_load_audio_batch_bounds_prefetch_and_prioritizes_ready_clips(
    monkeypatch,
):
    loader = trt_audio.AudioLoader(1024, UrlValidationPolicy.from_env())
    fetched = []
    full, admitted, slow = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def fetch(item):
        fetched.append(item)
        if len(fetched) == 4:
            full.set()
        if item:
            await slow.wait()
        return item, "audio item"

    async def decode(content, source):
        return content, 16000

    monkeypatch.setattr(loader, "_fetch_audio", fetch)
    monkeypatch.setattr(loader, "_decode_audio", decode)
    requests = [
        asyncio.create_task(loader.load_audio_batch([i], decode_gate=admitted.wait))
        for i in range(8)
    ]
    try:
        await asyncio.wait_for(full.wait(), timeout=5)
        assert len(fetched) == 4
        admitted.set()
        assert await asyncio.wait_for(requests[0], timeout=5) == [(0, 16000)]
    finally:
        slow.set()
        admitted.set()
        await asyncio.gather(*requests, return_exceptions=True)


@pytest.mark.asyncio
async def test_load_audio_batch_waits_for_first_ready_clip_before_admission(
    monkeypatch,
):
    loader = trt_audio.AudioLoader(1024, UrlValidationPolicy.from_env())
    started = [asyncio.Event() for _ in range(4)]
    ready = [asyncio.Event() for _ in range(4)]
    admitted = asyncio.Event()
    release_earlier = asyncio.Event()

    async def fetch(index):
        if index is None:
            await release_earlier.wait()
        elif index < 4:
            started[index].set()
            await ready[index].wait()
        return index, "audio item"

    async def decode(content, source):
        assert content is None or admitted.is_set()
        return content, 16000

    gate = AsyncMock(side_effect=admitted.set)
    monkeypatch.setattr(loader, "_fetch_audio", fetch)
    monkeypatch.setattr(loader, "_decode_audio", decode)
    # Three other requests hold permits when the batch starts. Its siblings
    # must begin fetching as those permits return, before the first clip is ready.
    earlier = [
        asyncio.create_task(loader.load_audio_batch([None], decode_gate=AsyncMock()))
        for _ in range(3)
    ]
    batch = asyncio.create_task(
        loader.load_audio_batch(list(range(6)), decode_gate=gate)
    )
    try:
        await asyncio.wait_for(started[0].wait(), timeout=5)
        release_earlier.set()
        await asyncio.wait_for(asyncio.gather(*(e.wait() for e in started)), timeout=5)
        gate.assert_not_awaited()
        ready[2].set()
        await asyncio.wait_for(admitted.wait(), timeout=5)
        for event in ready:
            event.set()
        assert await asyncio.wait_for(batch, timeout=5) == [
            (i, 16000) for i in range(6)
        ]
        gate.assert_awaited_once()
    finally:
        for task in [batch, *earlier]:
            task.cancel()
        await asyncio.gather(batch, *earlier, return_exceptions=True)


@pytest.mark.asyncio
async def test_load_audio_batch_cancellation_drains_running_reader(monkeypatch):
    loader = trt_audio.AudioLoader(1024, UrlValidationPolicy.from_env())
    started, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()

    def read(content, source):
        loop.call_soon_threadsafe(started.set)
        assert release.wait(timeout=5)
        return np.zeros(1), 16000

    monkeypatch.setattr(loader, "_fetch_audio", AsyncMock(return_value=(b"", "audio")))
    monkeypatch.setattr(loader, "_read_bounded", read)
    task = asyncio.create_task(loader.load_audio_batch([1], decode_gate=AsyncMock()))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        for _ in range(2):
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)


@pytest.mark.asyncio
async def test_load_audio_batch_cancels_pending_loads_on_error(
    monkeypatch,
) -> None:
    loader = trt_audio.AudioLoader(1024, UrlValidationPolicy.from_env())
    started = asyncio.Event()
    cancelled = asyncio.Event()
    error = HttpStatusError(400, "Invalid audio data", "audio item")

    async def load(item):
        if item == "bad":
            await started.wait()
            raise error
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    monkeypatch.setattr(loader, "_fetch_audio", load)
    with pytest.raises(HttpStatusError) as excinfo:
        await asyncio.wait_for(loader.load_audio_batch(["bad", "blocked"]), timeout=5)
    assert excinfo.value is error
    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_audio_with_embedding_paths_is_rejected_before_loading(
    audio_registry,
) -> None:
    processor = MultimodalRequestProcessor(
        model_type="multimodal",
        model_dir="unused",
        max_file_size_mb=10,
        tokenizer=MagicMock(),
    )
    processor.load_tensor_from_path_or_url = AsyncMock()
    processor.image_loader.load_image_batch = AsyncMock()
    processor.audio_loader.load_audio_batch = AsyncMock()

    with pytest.raises(
        HttpStatusError, match="Audio with precomputed image embeddings"
    ) as excinfo:
        await processor.process_openai_request(
            {
                "extra_args": {"formatted_prompt": "<|audio|> Transcribe this"},
                "multi_modal_data": {
                    "image_url": [
                        {"Url": "https://example.com/image.png"},
                        {"Url": "https://example.com/embedding.safetensors"},
                    ],
                    "audio_url": [{"Url": "https://example.com/speech.wav"}],
                },
            },
            embeddings=None,
            ep_disaggregated_params=None,
        )
    assert excinfo.value.status == 400
    processor.load_tensor_from_path_or_url.assert_not_awaited()
    processor.image_loader.load_image_batch.assert_not_awaited()
    processor.audio_loader.load_audio_batch.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", ["AAAA!!!!", "AAAA"])
async def test_invalid_audio_returns_client_error(payload, audio_registry) -> None:
    processor = MultimodalRequestProcessor(
        model_type="multimodal",
        model_dir="unused",
        max_file_size_mb=10,
        tokenizer=MagicMock(),
    )
    with pytest.raises(HttpStatusError) as excinfo:
        await processor.process_openai_request(
            {
                "extra_args": {"formatted_prompt": "<|audio|> Transcribe this"},
                "multi_modal_data": {
                    "audio_url": [{"Url": "data:audio/wav;base64," + payload}]
                },
            },
            embeddings=None,
            ep_disaggregated_params=None,
        )
    assert excinfo.value.status == 400


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_type,supports_audio",
    [("qwen3_vl", True), ("unknown", True), ("multimodal", False)],
)
async def test_unsupported_audio_returns_client_error_before_loading(
    model_type, supports_audio, audio_registry
) -> None:
    processor = MultimodalRequestProcessor(
        model_type=model_type,
        model_dir="unused",
        max_file_size_mb=10,
        tokenizer=MagicMock(),
        supports_audio=supports_audio,
    )
    processor.audio_loader.load_audio_batch = AsyncMock()

    with pytest.raises(InvalidArgument, match="does not support audio input"):
        await processor.process_openai_request(
            {
                "extra_args": {"formatted_prompt": "Transcribe this"},
                "multi_modal_data": {
                    "audio_url": [{"Url": "https://example.com/speech.wav"}]
                },
            },
            embeddings=None,
            ep_disaggregated_params=None,
        )

    processor.audio_loader.load_audio_batch.assert_not_awaited()


@pytest.mark.asyncio
async def test_audio_with_remote_image_embeddings_fails_closed() -> None:
    processor = MultimodalRequestProcessor(
        model_type="multimodal",
        model_dir="unused",
        max_file_size_mb=10,
        tokenizer=MagicMock(),
    )
    with pytest.raises(HttpStatusError) as excinfo:
        await processor.process_openai_request(
            {"multi_modal_data": {"audio_url": [{"Url": "https://example.com/a.wav"}]}},
            embeddings=object(),
            ep_disaggregated_params=None,
        )
    assert excinfo.value.status == 400


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        UrlValidationError("blocked IP literal"),
        HttpStatusError(415, "Unsupported Media Type", "https://example.com/x.png"),
    ],
)
async def test_client_errors_propagate(error, monkeypatch) -> None:
    # Mock tokenizer skips tokenizer_factory; mock loader forces the failure.
    processor = MultimodalRequestProcessor(
        model_type="multimodal",
        model_dir="unused",
        max_file_size_mb=10,
        tokenizer=MagicMock(),
    )
    processor.image_loader.load_image_batch = AsyncMock(side_effect=error)

    # Images are processed before videos. A typed image error must stop the
    # request before video validation or fetching begins.
    video_validate = AsyncMock()
    video_fetch = AsyncMock()
    monkeypatch.setattr(mmp, "validate_media_url", video_validate)
    monkeypatch.setattr(mmp, "fetch_bytes", video_fetch)

    request = {
        "image_cache_scope": "session-42",
        "multi_modal_data": {
            "image_url": [{"Url": "https://example.com/x.png"}],
            "video_url": [{"Url": "https://example.com/x.mp4"}],
        },
    }
    with pytest.raises(type(error)) as exc_info:
        await processor.process_openai_request(
            request, embeddings=None, ep_disaggregated_params=None
        )

    assert exc_info.value is error
    processor.image_loader.load_image_batch.assert_awaited_once_with(
        [{"Url": "https://example.com/x.png"}],
        cache_scope="session-42",
        decode_gate=None,
    )
    video_validate.assert_not_awaited()
    video_fetch.assert_not_awaited()


@pytest.mark.asyncio
async def test_internal_video_uses_dynamo_fetcher_when_allowed(monkeypatch) -> None:
    monkeypatch.setenv("DYN_MM_ALLOW_INTERNAL", "1")
    processor = MultimodalRequestProcessor(
        model_type="multimodal",
        model_dir="unused",
        max_file_size_mb=10,
        tokenizer=MagicMock(),
    )
    fetch = AsyncMock(return_value=b"video bytes")
    load_video = AsyncMock(return_value=object())
    monkeypatch.setattr(mmp, "fetch_bytes", fetch, raising=False)
    monkeypatch.setattr(mmp, "async_load_video", load_video)
    url = "http://169.254.169.254/latest/meta-data/"

    await processor.process_openai_request(
        {
            "multi_modal_data": {"video_url": [{"Url": url}]},
            "token_ids": [1],
        },
        embeddings=None,
        ep_disaggregated_params=None,
    )

    fetch.assert_awaited_once_with(
        url,
        30.0,
        policy=processor._url_policy,
        max_bytes=processor.max_file_size_bytes,
    )
    assert load_video.await_args.args[0] != url


def test_nvdec_video_data_builds_pt_videodata(monkeypatch) -> None:
    """_nvdec_video_data turns NVDEC's (T,H,W,3) uint8 RGB frames into TRT-LLM's
    VideoData "pt" form: a list of (C,H,W) float32 [0,1] tensors + metadata that
    matches the vendor async_load_video output. Decode is mocked."""
    import numpy as np

    from dynamo.common.multimodal import nvdec_decoder

    n, h, w = 3, 4, 5
    # Mod in the default int dtype, then cast: `uint8_array % 256` raises
    # OverflowError under NumPy 2.x / NEP 50 (256 is out of uint8 range).
    frames_np = (np.arange(n * h * w * 3) % 256).astype(np.uint8).reshape(n, h, w, 3)
    meta = {"total_num_frames": 24, "fps": 12.0, "frames_indices": [0, 8, 16]}
    # _nvdec_video_data imports decode_video_nvdec lazily from this module, so
    # patching the source attribute is picked up on the fresh import.
    monkeypatch.setattr(
        nvdec_decoder,
        "decode_video_nvdec",
        lambda content, num_frames: (frames_np, meta),
    )

    vd = mmp._nvdec_video_data(b"h264-bytes", 3)

    assert isinstance(vd.frames, list) and len(vd.frames) == n
    f0 = vd.frames[0]
    assert isinstance(f0, torch.Tensor)
    assert tuple(f0.shape) == (3, h, w)  # (C, H, W)
    assert f0.dtype == torch.float32
    assert 0.0 <= float(f0.min()) and float(f0.max()) <= 1.0
    expected = torch.from_numpy(frames_np[0].astype("float32") * (1.0 / 255.0)).permute(
        2, 0, 1
    )
    assert torch.allclose(f0, expected, atol=1e-6)
    assert set(vd.metadata) == {
        "total_num_frames",
        "fps",
        "duration",
        "frames_indices",
    }
    assert vd.metadata["total_num_frames"] == 24
    assert vd.metadata["fps"] == 12.0
    assert vd.metadata["duration"] == 24 / 12.0
    assert vd.metadata["frames_indices"] == [0, 8, 16]
    assert vd.audio is None


@pytest.mark.asyncio
async def test_h264_video_routes_through_nvdec(monkeypatch) -> None:
    """H.264 video input is hardware-decoded via NVDEC; the vendor
    async_load_video is bypassed. Other codecs fall back to it (covered by
    test_internal_video_uses_dynamo_fetcher_when_allowed)."""
    monkeypatch.setenv("DYN_MM_ALLOW_INTERNAL", "1")
    processor = MultimodalRequestProcessor(
        model_type="multimodal",
        model_dir="unused",
        max_file_size_mb=10,
        tokenizer=MagicMock(),
    )
    sentinel = object()
    monkeypatch.setattr(mmp, "fetch_bytes", AsyncMock(return_value=b"h264 bytes"))
    monkeypatch.setattr(mmp, "probe_video_codec", lambda content: "h264")
    monkeypatch.setattr(mmp, "should_use_nvdec", lambda codec: codec == "h264")
    nvdec = MagicMock(return_value=sentinel)
    monkeypatch.setattr(mmp, "_nvdec_video_data", nvdec)
    load_video = AsyncMock(return_value=object())
    monkeypatch.setattr(mmp, "async_load_video", load_video)

    await processor.process_openai_request(
        {
            "multi_modal_data": {
                "video_url": [{"Url": "http://169.254.169.254/v.mp4"}]
            },
            "token_ids": [1],
        },
        embeddings=None,
        ep_disaggregated_params=None,
    )

    nvdec.assert_called_once()  # the NVDEC transform ran ...
    assert nvdec.call_args.args[0] == b"h264 bytes"
    load_video.assert_not_awaited()  # ... and the vendor decoder was bypassed


@pytest.mark.asyncio
async def test_video_is_decoded_after_the_decode_gate(monkeypatch) -> None:
    monkeypatch.setenv("DYN_MM_ALLOW_INTERNAL", "1")
    processor = MultimodalRequestProcessor(
        model_type="multimodal",
        model_dir="unused",
        max_file_size_mb=10,
        tokenizer=MagicMock(),
    )
    order = []

    async def fetch(*args, **kwargs):
        order.append("fetch")
        return b"h264 bytes"

    def nvdec(content, num_frames):
        order.append("decode")
        return object()

    async def gate():
        order.append("gate")

    monkeypatch.setattr(mmp, "fetch_bytes", fetch)
    monkeypatch.setattr(mmp, "probe_video_codec", lambda content: "h264")
    monkeypatch.setattr(mmp, "should_use_nvdec", lambda codec: True)
    monkeypatch.setattr(mmp, "_nvdec_video_data", nvdec)

    await processor.process_openai_request(
        {
            "multi_modal_data": {
                "video_url": [{"Url": "http://169.254.169.254/v.mp4"}]
            },
            "token_ids": [1],
        },
        embeddings=None,
        ep_disaggregated_params=None,
        decode_gate=gate,
    )

    assert order == ["fetch", "gate", "decode"]


@pytest.mark.asyncio
async def test_cancelled_video_load_waits_for_native_decoder(monkeypatch):
    monkeypatch.setenv("DYN_MM_ALLOW_INTERNAL", "1")
    processor = MultimodalRequestProcessor(
        "multimodal", "unused", 10, tokenizer=MagicMock()
    )
    started, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()

    def decode(*args):
        loop.call_soon_threadsafe(started.set)
        assert release.wait(timeout=5)

    monkeypatch.setattr(mmp, "fetch_bytes", AsyncMock(return_value=b"video"))
    monkeypatch.setattr(mmp, "probe_video_codec", lambda content: "h264")
    monkeypatch.setattr(mmp, "should_use_nvdec", lambda codec: True)
    monkeypatch.setattr(mmp, "_nvdec_video_data", decode)
    request = {
        "multi_modal_data": {"video_url": [{"Url": "http://127.0.0.1/v.mp4"}]},
        "token_ids": [1],
    }
    task = asyncio.create_task(
        processor.process_openai_request(request, None, None, decode_gate=AsyncMock())
    )
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)


@pytest.mark.asyncio
async def test_embedding_file_is_loaded_after_the_decode_gate(monkeypatch) -> None:
    monkeypatch.setenv("DYN_MM_ALLOW_INTERNAL", "1")
    processor = MultimodalRequestProcessor(
        model_type="multimodal",
        model_dir="unused",
        max_file_size_mb=10,
        tokenizer=MagicMock(),
    )
    order = []
    content = safetensors_save({"embedding": torch.zeros(2, 3)})

    async def fetch(*args, **kwargs):
        order.append("fetch")
        return content

    load = mmp.safetensors_load

    def recording_load(data):
        order.append("load")
        return load(data)

    async def gate():
        order.append("gate")

    monkeypatch.setattr(mmp, "fetch_bytes", fetch)
    monkeypatch.setattr(mmp, "safetensors_load", recording_load)

    tensor = await processor.load_tensor_from_path_or_url(
        "http://169.254.169.254/embedding.safetensors", gate
    )

    assert order == ["fetch", "gate", "load"]
    assert tensor.shape == (2, 3)


def _decoded_frames(n: int = 2, h: int = 4, w: int = 5) -> np.ndarray:
    """(N, H, W, 3) uint8 RGB frames, as a video decoder returns them."""
    # Mod in the default int dtype, then cast (NumPy 2.x / NEP 50).
    return (np.arange(n * h * w * 3) % 256).astype(np.uint8).reshape(n, h, w, 3)


def _pt_video(frames_u8: np.ndarray):
    """VideoData in the float [0,1] (C, H, W) form both decode paths return."""
    nchw = torch.from_numpy(frames_u8.astype("float32") * (1.0 / 255.0)).permute(
        0, 3, 1, 2
    )
    return mmp.VideoData(
        frames=list(torch.unbind(nchw.contiguous(), dim=0)),
        metadata={
            "total_num_frames": 24,
            "fps": 12.0,
            "duration": 2.0,
            "frames_indices": list(range(len(frames_u8))),
        },
        audio=None,
    )


@pytest.fixture
def image_video_processor(monkeypatch):
    """Factory for a processor of ``model_type`` whose image loader returns one
    PIL image and whose input processor asks for ``video_format`` video (None:
    no preference).

    The test media URLs are link-local ``http://`` URLs. The processor reads the
    URL policy when it is built, so remote and internal URLs are allowed before
    any processor is built."""
    monkeypatch.setenv("DYN_MM_ALLOW_INTERNAL", "1")
    monkeypatch.setenv("DYN_MM_ALLOW_REMOTE_URLS", "1")

    def make(video_format: str | None, model_type: str = "multimodal"):
        processor = MultimodalRequestProcessor(
            model_type=model_type,
            model_dir="unused",
            max_file_size_mb=10,
            tokenizer=MagicMock(),
        )
        image = Image.new("RGB", (5, 4), (200, 30, 30))
        processor.image_loader.load_image_batch = AsyncMock(return_value=[image])
        ip = MagicMock()
        ip.config = SimpleNamespace(model_type="test_vl")  # not in TRT-LLM's registry
        ip.get_mm_token_ids.return_value = None
        ip.get_num_tokens_per_image.return_value = 4
        ip.get_preferred_media_io_kwargs.return_value = (
            {"image": {"format": "np"}, "video": {"format": video_format}}
            if video_format
            else {}
        )
        processor.input_processor = ip
        return processor, image

    return make


def _route_video(monkeypatch, path: str, video) -> None:
    """Send the next video through NVDEC or the vendor loader, returning ``video``."""
    monkeypatch.setattr(mmp, "fetch_bytes", AsyncMock(return_value=b"video bytes"))
    monkeypatch.setattr(mmp, "probe_video_codec", lambda content: "h264")
    monkeypatch.setattr(mmp, "should_use_nvdec", lambda codec: path == "nvdec")
    monkeypatch.setattr(mmp, "_nvdec_video_data", MagicMock(return_value=video))
    monkeypatch.setattr(mmp, "async_load_video", AsyncMock(return_value=video))


_IMAGE_URL = "http://169.254.169.254/i.png"
_VIDEO_URL = "http://169.254.169.254/v.mp4"


def _request(image: bool = True, video: bool = True, video_first: bool = False) -> dict:
    """A request as the frontend forwards it: media in ``multi_modal_data``,
    their message order in ``multi_modal_order``, chat structure in
    ``extra_args.messages``."""
    parts, mm_data = [], {}
    if image:
        mm_data["image_url"] = [{"Url": _IMAGE_URL}]
        parts.append({"type": "image_url", "image_url": {"url": _IMAGE_URL}})
    if video:
        mm_data["video_url"] = [{"Url": _VIDEO_URL}]
        parts.insert(
            0 if video_first else len(parts),
            {"type": "video_url", "video_url": {"url": _VIDEO_URL}},
        )
    order = [{"modality": part["type"], "index": 0} for part in parts]
    parts.append({"type": "text", "text": "What colors are these?"})
    return {
        "multi_modal_data": mm_data,
        "multi_modal_order": order,
        "token_ids": [1, 2, 3],
        "extra_args": {"messages": [{"role": "user", "content": parts}]},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["nvdec", "vendor"])
@pytest.mark.parametrize("image", [True, False], ids=["with_image", "video_only"])
async def test_video_is_handed_over_as_uint8(
    path, image, image_video_processor, monkeypatch
) -> None:
    """Videos go over as the uint8 (N, H, W, 3) array the model asks for,
    holding exactly the decoded pixels, with or without an image, as
    trtllm-serve sends them, so a clip reaches the model in the same form in
    both kinds of request. Next to an image, Qwen3-VL also needs this: it
    rescales images and videos together and rejects a PIL image next to float
    [0,1] video frames. The image and the metadata are untouched."""
    processor, pil_image = image_video_processor("np")
    frames_u8 = _decoded_frames()
    source = _pt_video(frames_u8)
    _route_video(monkeypatch, path, source)

    processed = await processor.process_openai_request(
        _request(image=image), embeddings=None, ep_disaggregated_params=None
    )

    mm_data = processed["multi_modal_data"]
    assert mm_data.get("image") == ([pil_image] if image else None)
    (video,) = mm_data["video"]
    assert isinstance(video.frames, np.ndarray)
    assert video.frames.dtype == np.uint8
    assert np.array_equal(video.frames, frames_u8)
    assert video.metadata == source.metadata
    assert isinstance(source.frames[0], torch.Tensor)  # the input is not modified
    assert ("mm_item_order" in processed) == image


@pytest.mark.asyncio
@pytest.mark.parametrize("image", [True, False], ids=["with_image", "video_only"])
async def test_video_conversion_runs_off_the_event_loop(
    image, image_video_processor, monkeypatch
) -> None:
    """Converting a clip takes CPU time that grows with its frame count, so it
    must not hold up other requests on the worker's event loop."""
    processor, _ = image_video_processor("np")
    _route_video(monkeypatch, "nvdec", _pt_video(_decoded_frames()))
    convert, threads = mmp._video_frames_to_uint8, []

    def spy(video):
        threads.append(threading.get_ident())
        return convert(video)

    monkeypatch.setattr(mmp, "_video_frames_to_uint8", spy)

    await processor.process_openai_request(
        _request(image=image), embeddings=None, ep_disaggregated_params=None
    )

    assert threads and threading.get_ident() not in threads


@pytest.mark.asyncio
async def test_image_only_request_keeps_pil_images(
    image_video_processor, monkeypatch
) -> None:
    processor, image = image_video_processor("np")

    processed = await processor.process_openai_request(
        _request(video=False), embeddings=None, ep_disaggregated_params=None
    )

    assert processed["multi_modal_data"] == {"image": [image]}
    assert "mm_item_order" not in processed
    processor.input_processor.get_preferred_media_io_kwargs.assert_not_called()


@pytest.mark.asyncio
async def test_video_only_request_keeps_float_frames_without_a_preference(
    image_video_processor, monkeypatch
) -> None:
    processor, _ = image_video_processor(None)
    source = _pt_video(_decoded_frames())
    _route_video(monkeypatch, "nvdec", source)

    processed = await processor.process_openai_request(
        _request(image=False), embeddings=None, ep_disaggregated_params=None
    )

    assert processed["multi_modal_data"]["video"][0] is source
    assert "mm_item_order" not in processed


@pytest.mark.asyncio
async def test_uint8_video_next_to_an_image_is_passed_through(
    image_video_processor, monkeypatch
) -> None:
    processor, _ = image_video_processor("np")
    source = mmp.VideoData(
        frames=_decoded_frames(), metadata={"total_num_frames": 2}, audio=None
    )
    _route_video(monkeypatch, "nvdec", source)

    processed = await processor.process_openai_request(
        _request(), embeddings=None, ep_disaggregated_params=None
    )

    assert processed["multi_modal_data"]["video"][0] is source


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_type", ["qwen2_vl", "qwen2_5_vl", "exaone4_5", "minicpmv4_6"]
)
async def test_image_and_video_request_is_rejected_for_a_shared_rescale_flag(
    model_type, image_video_processor, monkeypatch
) -> None:
    """These models' processors take one rescale flag for images and videos,
    so next to float frames the PIL image would go in unscaled (Qwen2/2.5-VL).
    Refuse the request, before the video is fetched."""
    processor, _ = image_video_processor(None, model_type)
    _route_video(monkeypatch, "nvdec", _pt_video(_decoded_frames()))

    with pytest.raises(InvalidArgument) as excinfo:
        await processor.process_openai_request(
            _request(), embeddings=None, ep_disaggregated_params=None
        )

    assert "cannot take an image and a video in the same request" in str(excinfo.value)
    mmp.fetch_bytes.assert_not_awaited()


@pytest.mark.asyncio
async def test_single_modality_requests_are_served_for_a_shared_rescale_flag(
    image_video_processor, monkeypatch
) -> None:
    processor, image = image_video_processor(None, "qwen2_5_vl")
    source = _pt_video(_decoded_frames())
    _route_video(monkeypatch, "nvdec", source)

    image_only = await processor.process_openai_request(
        _request(video=False), embeddings=None, ep_disaggregated_params=None
    )
    video_only = await processor.process_openai_request(
        _request(image=False), embeddings=None, ep_disaggregated_params=None
    )

    assert image_only["multi_modal_data"] == {"image": [image]}
    assert video_only["multi_modal_data"]["video"] == [source]
    assert "mm_item_order" not in image_only and "mm_item_order" not in video_only


@pytest.mark.asyncio
@pytest.mark.parametrize("model_type", ["glm5_next", "NemotronH_Nano_VL_V2"])
async def test_image_and_video_request_keeps_float_frames_for_other_models(
    model_type, image_video_processor, monkeypatch
) -> None:
    """Other models that do not ask for uint8 video get the decoded frames,
    and the item order as the frontend sends it."""
    processor, image = image_video_processor(None, model_type)
    source = _pt_video(_decoded_frames())
    _route_video(monkeypatch, "nvdec", source)

    processed = await processor.process_openai_request(
        _request(video_first=True), embeddings=None, ep_disaggregated_params=None
    )

    assert processed["multi_modal_data"]["image"] == [image]
    assert processed["multi_modal_data"]["video"][0] is source
    assert isinstance(source.frames[0], torch.Tensor)
    assert [(e["modality"], e["index"]) for e in processed["mm_item_order"]] == [
        ("video", 0),
        ("image", 0),
    ]


def test_video_frames_to_uint8_round_trips_every_value() -> None:
    """Every uint8 value survives the 1/255 scaling both decode paths apply,
    and each frame lands in its own place in the output."""
    # 360 values a frame: four distinct frames (384, with w=16, would repeat
    # every other one), and every value in each channel.
    frames_u8 = _decoded_frames(n=4, h=8, w=15)
    source = _pt_video(frames_u8)
    before = [f.clone() for f in source.frames]

    video = mmp._video_frames_to_uint8(source)

    assert video.frames.shape == (4, 8, 15, 3)
    assert np.array_equal(video.frames, frames_u8)
    assert video.metadata == source.metadata and video.audio is source.audio
    assert all(torch.equal(a, b) for a, b in zip(before, source.frames))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "video_first, expected",
    [
        (False, [("image", 0), ("video", 0)]),
        (True, [("video", 0), ("image", 0)]),
    ],
    ids=["image_first", "video_first"],
)
async def test_image_and_video_request_carries_the_prompt_item_order(
    video_first, expected, image_video_processor, monkeypatch
) -> None:
    """TRT-LLM matches each item to its tokens and embeddings through
    ``mm_item_order`` when a request has more than one modality."""
    processor, _ = image_video_processor("np")
    _route_video(monkeypatch, "nvdec", _pt_video(_decoded_frames()))

    processed = await processor.process_openai_request(
        _request(video_first=video_first),
        embeddings=None,
        ep_disaggregated_params=None,
    )

    assert [(e["modality"], e["index"]) for e in processed["mm_item_order"]] == expected


@pytest.mark.asyncio
async def test_item_order_follows_the_models_modality_grouping(
    image_video_processor, monkeypatch
) -> None:
    """A chat template that writes all image placeholders before the video ones
    (TRT-LLM's ``prompt_modality_order``) decides the order, not the messages."""
    processor, _ = image_video_processor("np")
    _route_video(monkeypatch, "nvdec", _pt_video(_decoded_frames()))
    monkeypatch.setattr(
        mmp.MULTIMODAL_PLACEHOLDER_REGISTRY,
        "get_prompt_modality_order",
        lambda model_type: ("image", "video", "audio"),
    )

    processed = await processor.process_openai_request(
        _request(video_first=True), embeddings=None, ep_disaggregated_params=None
    )

    assert [e["modality"] for e in processed["mm_item_order"]] == ["image", "video"]


@pytest.mark.asyncio
async def test_an_item_order_that_does_not_match_the_loaded_items_is_rejected(
    image_video_processor, monkeypatch
) -> None:
    """Unless the order names each loaded item once, the items' prompt
    positions are unknown; reject the request instead of letting TRT-LLM fail
    on it."""
    processor, _ = image_video_processor("np")
    _route_video(monkeypatch, "nvdec", _pt_video(_decoded_frames()))
    request = _request()
    request["multi_modal_order"].pop(0)  # the order leaves the image out

    with pytest.raises(InvalidArgument) as excinfo:
        await processor.process_openai_request(
            request, embeddings=None, ep_disaggregated_params=None
        )
    assert "does not name each loaded item exactly once" in str(excinfo.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "video_format, model_type", [("np", "multimodal"), (None, "glm5_next")]
)
async def test_image_and_video_request_without_an_item_order_is_rejected(
    video_format, model_type, image_video_processor, monkeypatch
) -> None:
    """A frontend that does not send ``multi_modal_order`` gets its own 400,
    not the one for models that cannot take the mix."""
    processor, _ = image_video_processor(video_format, model_type)
    _route_video(monkeypatch, "nvdec", _pt_video(_decoded_frames()))
    request = _request()
    del request["multi_modal_order"]

    with pytest.raises(InvalidArgument) as excinfo:
        await processor.process_openai_request(
            request, embeddings=None, ep_disaggregated_params=None
        )
    assert "the request has no multi_modal_order" in str(excinfo.value)
    assert "cannot take an image and a video" not in str(excinfo.value)


def test_item_order_maps_each_frontend_modality_by_name() -> None:
    """The frontend names each item by its content part type; ``<m>_url``
    becomes TRT-LLM's ``<m>``, so a new modality needs no change here."""
    order = mmp._mm_item_order(
        [
            {"modality": "audio_url", "index": 0},
            {"modality": "image_url", "index": 1},
            {"modality": "image_url", "index": 0},
        ],
        {"image": 2, "audio": 1},
    )

    assert order == [
        {"modality": "audio", "index": 0},
        {"modality": "image", "index": 1},
        {"modality": "image", "index": 0},
    ]


_IMAGE_TOKEN, _VIDEO_TOKEN = 900, 901


def _with_placeholders(request: dict) -> dict:
    """Give ``request`` token_ids with one placeholder per media part, in
    message order, as the chat template writes them."""
    token_of = {"image_url": _IMAGE_TOKEN, "video_url": _VIDEO_TOKEN}
    parts = request["extra_args"]["messages"][0]["content"]
    request["token_ids"] = (
        [1] + [token_of[p["type"]] for p in parts if p["type"] in token_of] + [2, 3]
    )
    return request


class _ExpandingInputProcessor:
    """Stands in for a Qwen-VL input processor under TRT-LLM's hashing wrapper:
    each image placeholder expands to 3 tokens and each video placeholder to 5."""

    TOKENS = {_IMAGE_TOKEN: 3, _VIDEO_TOKEN: 5}

    def __init__(self) -> None:
        self.multimodal_hashing_supported = None

    def __call__(self, inputs, sampling_params):
        ids = [
            t for t in inputs["prompt_token_ids"] for _ in range(self.TOKENS.get(t, 1))
        ]
        return ids, {"multimodal_data": {}}

    def get_num_tokens_per_image(self, *, image, **kwargs) -> int:
        return self.TOKENS[_IMAGE_TOKEN]

    def get_num_tokens_per_video(self, *, video, **kwargs) -> int:
        return self.TOKENS[_VIDEO_TOKEN]

    def get_vocab_size(self) -> int:
        return 1000

    def get_mm_token_ids(self) -> torch.Tensor:
        return torch.tensor(list(self.TOKENS), dtype=torch.int32)

    def get_mm_special_token_ids(self):
        return None


@pytest.mark.asyncio
async def test_image_and_video_request_after_single_modality_requests_passes_trtllm_hashing(
    image_video_processor, monkeypatch
) -> None:
    """A worker sees image-only and video-only requests first, which settles
    TRT-LLM's hashing as supported; after that a failure in it is raised and
    stops the engine. Image + video requests, in either order, must then hash
    with every item at its own tokens."""
    processor, _ = image_video_processor("np")
    _route_video(monkeypatch, "nvdec", _pt_video(_decoded_frames()))
    input_processor = _ExpandingInputProcessor()
    hashed = create_input_processor_with_hash(input_processor)

    async def run(request):
        inputs = await processor.process_openai_request(
            _with_placeholders(request), embeddings=None, ep_disaggregated_params=None
        )
        return inputs, hashed(inputs, SamplingParams())

    await run(_request(video=False))
    await run(_request(image=False))
    assert input_processor.multimodal_hashing_supported is True

    token_of = {"image": _IMAGE_TOKEN, "video": _VIDEO_TOKEN}
    for video_first in (False, True):
        inputs, (ids, extra) = await run(_request(video_first=video_first))
        mm_input = extra["multimodal_input"]
        placed = [
            ids[pos : pos + n]
            for pos, n in zip(
                mm_input.multimodal_positions, mm_input.multimodal_lengths
            )
        ]
        expected = []
        for e in inputs["mm_item_order"]:
            token = token_of[e["modality"]]
            expected.append([token] * input_processor.TOKENS[token])
        assert placed == expected

    # Without the order TRT-LLM rejects mixed-modality inputs.
    inputs.pop("mm_item_order")
    with pytest.raises(ValueError, match="require prompt-ordered item metadata"):
        hashed(inputs, SamplingParams())


@pytest.mark.asyncio
async def test_malformed_video_data_uri_is_rejected() -> None:
    uri = "data:video/mp4;base64,AAAA!!!!"
    processor = MultimodalRequestProcessor(
        model_type="multimodal",
        model_dir="unused",
        max_file_size_mb=10,
        tokenizer=MagicMock(),
    )
    with pytest.raises(HttpStatusError) as excinfo:
        await processor.process_openai_request(
            {"multi_modal_data": {"video_url": [{"Url": uri}]}, "token_ids": [1]},
            embeddings=None,
            ep_disaggregated_params=None,
        )
    assert excinfo.value.status == 400


@pytest.mark.asyncio
async def test_percent_escaped_base64_video_data_uri_is_accepted(monkeypatch) -> None:
    processor = MultimodalRequestProcessor(
        model_type="multimodal",
        model_dir="unused",
        max_file_size_mb=10,
        tokenizer=MagicMock(),
    )
    monkeypatch.setattr(mmp, "probe_video_codec", lambda content: "h264")
    monkeypatch.setattr(mmp, "should_use_nvdec", lambda codec: True)
    nvdec = MagicMock(return_value=object())
    monkeypatch.setattr(mmp, "_nvdec_video_data", nvdec)
    monkeypatch.setattr(mmp, "async_load_video", AsyncMock(return_value=object()))

    raw = b"\xfb\x00"  # encodes to "+wA=", whose '+' a client may send as %2B
    encoded = base64.b64encode(raw).decode().replace("+", "%2B")
    await processor.process_openai_request(
        {
            "multi_modal_data": {
                "video_url": [{"Url": f"data:video/mp4;base64,{encoded}"}]
            },
            "token_ids": [1],
        },
        embeddings=None,
        ep_disaggregated_params=None,
    )
    assert nvdec.call_args.args[0] == raw


@pytest.mark.asyncio
async def test_video_data_uri_exactly_at_the_size_limit_is_accepted(
    monkeypatch,
) -> None:
    """The bound is on the decoded length, so a payload at the limit is not
    rejected by base64 expansion or padding."""
    processor = MultimodalRequestProcessor(
        model_type="multimodal",
        model_dir="unused",
        max_file_size_mb=1,
        tokenizer=MagicMock(),
    )
    monkeypatch.setattr(mmp, "probe_video_codec", lambda content: "h264")
    monkeypatch.setattr(mmp, "should_use_nvdec", lambda codec: True)
    nvdec = MagicMock(return_value=object())
    monkeypatch.setattr(mmp, "_nvdec_video_data", nvdec)
    monkeypatch.setattr(mmp, "async_load_video", AsyncMock(return_value=object()))

    raw = b"x" * processor.max_file_size_bytes
    uri = "data:video/mp4;base64," + base64.b64encode(raw).decode()
    await processor.process_openai_request(
        {"multi_modal_data": {"video_url": [{"Url": uri}]}, "token_ids": [1]},
        embeddings=None,
        ep_disaggregated_params=None,
    )
    assert len(nvdec.call_args.args[0]) == processor.max_file_size_bytes


@pytest.mark.asyncio
async def test_oversized_video_data_uri_is_rejected() -> None:
    processor = MultimodalRequestProcessor(
        model_type="multimodal",
        model_dir="unused",
        max_file_size_mb=1,
        tokenizer=MagicMock(),
    )
    uri = "data:video/mp4;base64," + base64.b64encode(b"x" * (2 * 1024 * 1024)).decode()
    with pytest.raises(HttpStatusError) as excinfo:
        await processor.process_openai_request(
            {"multi_modal_data": {"video_url": [{"Url": uri}]}, "token_ids": [1]},
            embeddings=None,
            ep_disaggregated_params=None,
        )
    assert excinfo.value.status == 400
    assert "maximum allowed size" in str(excinfo.value)


@pytest.mark.asyncio
async def test_vp9_video_reports_an_unsupported_codec_error(monkeypatch) -> None:
    """VP9 has no decoder in this image, and the request must say so.

    The TensorRT-LLM images ship no cv2, and TensorRT-LLM decodes video through
    it (`_load_video_by_cv2`). NVDEC covers H.264/H.265 only, so VP8/VP9/AV1 have
    no decode path at all here -- a documented consequence of the codec-compliant
    build, not an accident.

    Assert the failure rather than leave the gap untested, the approach NVIDIA
    DALI took when it trimmed its own FFmpeg build (NVIDIA/DALI#6352). Without
    this, a base-image bump that quietly reintroduced cv2 -- or a routing change
    that sent VP9 somewhere unexpected -- would go unnoticed, since no test
    exercises a codec this image cannot decode.

    The contract asserted is what a client sees: HTTP 400 naming the video,
    not a 500 or a hang.

    Confirmed against a real TensorRT-LLM image (1.3.0rc22, no cv2 installed),
    which returned exactly:

        HTTP 400 ... Failed to load video (<url>): OpenCV (cv2) is required for
        video decoding but is not installed. Install it with
        `pip install opencv-python-headless`.

    Only the prefix and the 400 are ours (`multimodal_processor.py`); the rest is
    TensorRT-LLM's own guard, so this asserts the wording we own and that the
    upstream reason is *preserved* rather than swallowed -- not the vendor's
    exact phrasing, which any version bump may reword.
    """
    monkeypatch.setenv("DYN_MM_ALLOW_INTERNAL", "1")
    processor = MultimodalRequestProcessor(
        model_type="multimodal",
        model_dir="unused",
        max_file_size_mb=10,
        tokenizer=MagicMock(),
    )
    monkeypatch.setattr(mmp, "fetch_bytes", AsyncMock(return_value=b"vp9 bytes"))
    monkeypatch.setattr(mmp, "probe_video_codec", lambda content: "vp9")
    # Real routing: only H.264/H.265 are hardware-decoded.
    monkeypatch.setattr(
        mmp, "should_use_nvdec", lambda codec: codec in ("h264", "hevc")
    )
    nvdec = MagicMock()
    monkeypatch.setattr(mmp, "_nvdec_video_data", nvdec)
    # The vendor loader failing on an image with no cv2, reproducing the message
    # observed on hardware verbatim. Our handler catches bare `Exception`, so the
    # type is immaterial -- the message is what reaches the client.
    upstream_error = ImportError(
        "OpenCV (cv2) is required for video decoding but is not installed. "
        "Install it with `pip install opencv-python-headless`."
    )
    monkeypatch.setattr(mmp, "async_load_video", AsyncMock(side_effect=upstream_error))

    with pytest.raises(HttpStatusError) as excinfo:
        await processor.process_openai_request(
            {
                "multi_modal_data": {
                    "video_url": [{"Url": "http://169.254.169.254/v.webm"}]
                },
                "token_ids": [1],
            },
            embeddings=None,
            ep_disaggregated_params=None,
        )

    # Contract change with the actionable-error work: a missing DECODER is
    # deployment configuration, not a bad request, so this is now a 500 (the
    # ImportError wrap classifies it), not the generic 400.
    assert excinfo.value.status == 500
    message = str(excinfo.value)
    # Ours: the prefix and the offending URL, so the client knows which input failed.
    assert "Failed to load video" in message
    assert "http://169.254.169.254/v.webm" in message
    # The upstream reason is preserved verbatim rather than swallowed. Asserted as
    # "whatever the cause said survives", not as specific vendor wording.
    assert str(upstream_error) in message
    # And the actionable guidance is present alongside it.
    assert "install_media_decoders trtllm" in message

    nvdec.assert_not_called()  # VP9 must never take the hardware path


@pytest.mark.asyncio
async def test_video_error_never_echoes_an_inline_media_payload(
    monkeypatch,
) -> None:
    """A data: video URL carries the whole payload inline, so it must never be
    echoed back in the error.

    Measured on the real TRT-LLM image before this bound existed: a 250 KB
    inline video produced a 683,213-character message -- the payload twice
    (once from our text, once from HttpStatusError's own format string), about
    1500x the 457 characters of actionable guidance -- returned to the client
    and written to every log sink that recorded the failure.
    """
    import base64

    payload = base64.b64encode(b"\x00" * (64 * 1024)).decode()
    url = f"data:video/mp4;base64,{payload}"

    processor = MultimodalRequestProcessor(
        model_type="multimodal",
        model_dir="unused",
        max_file_size_mb=10,
        tokenizer=MagicMock(),
    )
    monkeypatch.setattr(
        mmp,
        "async_load_video",
        AsyncMock(side_effect=ImportError("OpenCV (cv2) is required")),
    )

    with pytest.raises(HttpStatusError) as exc_info:
        await processor.process_openai_request(
            {
                "multi_modal_data": {"video_url": [{"Url": url}]},
                "token_ids": [1],
            },
            embeddings=None,
            ep_disaggregated_params=None,
        )

    message = str(exc_info.value)
    assert payload not in message
    assert payload not in str(exc_info.value.url)
    # Still identifies the source by type and size, and stays actionable.
    assert "data:video/mp4" in message
    assert "payload elided" in message
    assert "install_media_decoders trtllm" in message
    assert len(message) < 2_000, f"error message is unbounded: {len(message)} chars"


@pytest.mark.asyncio
async def test_video_missing_decoder_error_is_actionable(monkeypatch) -> None:
    """cv2 absent: the vendor loader's ImportError must surface as guidance
    naming the bounded spec and installer, not a bare module error."""
    from dynamo.common.utils.install_media_decoders import VALIDATED_SPECS

    monkeypatch.setenv("DYN_MM_ALLOW_INTERNAL", "1")
    processor = MultimodalRequestProcessor(
        model_type="multimodal",
        model_dir="unused",
        max_file_size_mb=10,
        tokenizer=MagicMock(),
    )
    fetch = AsyncMock(return_value=b"video bytes")
    load_video = AsyncMock(
        side_effect=ImportError("OpenCV (cv2) is required for video decoding")
    )
    monkeypatch.setattr(mmp, "fetch_bytes", fetch, raising=False)
    monkeypatch.setattr(mmp, "async_load_video", load_video)

    with pytest.raises(HttpStatusError) as exc_info:
        await processor.process_openai_request(
            {
                "multi_modal_data": {
                    "video_url": [{"Url": "http://169.254.169.254/x.mp4"}]
                },
                "token_ids": [1],
            },
            embeddings=None,
            ep_disaggregated_params=None,
        )

    # A missing decoder is a deployment gap: 500, never the generic 400.
    assert exc_info.value.status == 500
    msg = str(exc_info.value)
    assert VALIDATED_SPECS["opencv-python-headless"] in msg
    assert "install_media_decoders trtllm" in msg
    # The vendor loader's own text survives as the cause.
    assert "OpenCV (cv2) is required for video decoding" in msg


@pytest.mark.asyncio
async def test_video_through_an_untrusted_proxy_is_not_a_client_error(
    monkeypatch,
) -> None:
    """The shared client refuses a fetch that an untrusted proxy would carry.

    That is deployment configuration, not a bad request, so the type must
    reach the caller: the bindings map an exception with no status to a 500.
    The generic video handler used to wrap it in a 400. This drives the real
    fetch: the public IP literal needs no DNS lookup, and the proxy check
    refuses the fetch before any connection.
    """
    from dynamo.common.http import HttpConfigurationError, close_http_client

    for name in (
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "no_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "DYN_MM_ALLOW_INTERNAL",
        "DYN_MM_TRUST_EGRESS_PROXY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:3128")
    processor = MultimodalRequestProcessor(
        model_type="multimodal",
        model_dir="unused",
        max_file_size_mb=10,
        tokenizer=MagicMock(),
    )

    try:
        with pytest.raises(HttpConfigurationError) as exc_info:
            await processor.process_openai_request(
                {
                    "multi_modal_data": {
                        "video_url": [{"Url": "https://93.184.216.34/v.mp4"}]
                    },
                    "token_ids": [1],
                },
                embeddings=None,
                ep_disaggregated_params=None,
            )
    finally:
        await close_http_client()

    assert not isinstance(exc_info.value, HttpStatusError)
    assert "DYN_MM_TRUST_EGRESS_PROXY" in str(exc_info.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_extra, expected",
    [
        ({"mm_processor_kwargs": {"num_crops": 4}}, {"num_crops": 4}),
        ({"extra_args": {"mm_processor_kwargs": {"num_crops": 4}}}, {"num_crops": 4}),
        ({}, {}),
        # Explicit top-level {} wins over extra_args.
        (
            {
                "mm_processor_kwargs": {},
                "extra_args": {"mm_processor_kwargs": {"num_crops": 9}},
            },
            {},
        ),
    ],
)
async def test_mm_processor_kwargs_forwarded(request_extra, expected) -> None:
    """Overrides reach the engine inputs from either location; absent yields {},
    which TRT-LLM's processor requires instead of None."""
    processor = MultimodalRequestProcessor(
        model_type="multimodal",
        model_dir="unused",
        max_file_size_mb=10,
        tokenizer=MagicMock(),
    )

    processed = await processor.process_openai_request(
        {"token_ids": [1, 2, 3], **request_extra},
        embeddings=None,
        ep_disaggregated_params=None,
    )

    assert processed["mm_processor_kwargs"] == expected


@pytest.mark.asyncio
async def test_mm_processor_kwargs_non_object_is_rejected() -> None:
    """A non-object value is a client error, not a silently ignored field."""
    processor = MultimodalRequestProcessor(
        model_type="multimodal",
        model_dir="unused",
        max_file_size_mb=10,
        tokenizer=MagicMock(),
    )

    with pytest.raises(HttpStatusError) as excinfo:
        await processor.process_openai_request(
            {"token_ids": [1, 2, 3], "mm_processor_kwargs": "invalid"},
            embeddings=None,
            ep_disaggregated_params=None,
        )

    assert excinfo.value.status == 400


@pytest.mark.asyncio
async def test_expanded_prompt_len_skipped_when_kwargs_override() -> None:
    """Overridden requests get no sizing hint: the calculator is neither
    override-aware nor guaranteed non-mutating."""
    processor = MultimodalRequestProcessor(
        model_type="multimodal",
        model_dir="unused",
        max_file_size_mb=10,
        tokenizer=MagicMock(),
    )
    ip = MagicMock()
    ip.get_mm_token_ids.return_value = None
    ip.get_num_tokens_per_image.return_value = 4
    processor.input_processor = ip

    processed = await processor.process_openai_request(
        {"token_ids": [1, 2, 3], "mm_processor_kwargs": {"max_pixels": 1024}},
        embeddings=None,
        ep_disaggregated_params=None,
    )

    assert "expanded_prompt_len" not in processed
    ip.get_num_tokens_per_image.assert_not_called()


@pytest.mark.asyncio
async def test_expanded_prompt_len_left_to_engine_when_request_has_video(
    image_video_processor, monkeypatch
) -> None:
    """The estimate counts image tokens only. With a video as well it would
    drop the video's tokens and size max_tokens past the context, so a request
    with video gets no hint, as a video-only request already does."""
    processor, _ = image_video_processor("np")
    _route_video(monkeypatch, "nvdec", _pt_video(_decoded_frames()))

    mixed = await processor.process_openai_request(
        _request(), embeddings=None, ep_disaggregated_params=None
    )
    image_only = await processor.process_openai_request(
        _request(video=False), embeddings=None, ep_disaggregated_params=None
    )

    assert "expanded_prompt_len" not in mixed
    assert image_only["expanded_prompt_len"] == 3 + 4  # 3 text ids + 4 image tokens
    processor.input_processor.get_num_tokens_per_image.assert_called_once()


@pytest.mark.asyncio
async def test_epd_non_object_kwargs_raises_client_error() -> None:
    """The disaggregated path must raise the same 400 as the aggregated one.

    Yielding an error payload instead reads as a normal encoder response, so the
    caller surfaces a client mistake as an internal failure.
    """
    from dynamo.trtllm.encode_helper import EncodeHelper

    # URLs come from the processor, not the request; the engine must report an
    # available encoder, or the flow short-circuits before the kwargs check.
    processor = MagicMock()
    processor.extract_prompt_and_media_from_request.return_value = (
        "describe",
        ["http://example.invalid/a.png"],
        [],
    )
    engine = MagicMock()
    engine.encoder_available = True

    with pytest.raises(HttpStatusError) as excinfo:
        async for _ in EncodeHelper.process_encode_request(
            request={
                "token_ids": [1, 2, 3],
                "messages": [{"role": "user", "content": "describe"}],
                "mm_processor_kwargs": "invalid",
            },
            multimodal_processor=processor,
            connector=None,
            tokenizer=MagicMock(),
            model_dir="unused",
            model_type="multimodal",
            engine=engine,
        ):
            pass

    assert excinfo.value.status == 400


async def _cache_keys_for(request, url):
    """Run the real cache path and return the key it looked up."""
    from dynamo.trtllm.multimodal import embedding_fetcher as ef

    seen = []
    cache = MagicMock()
    cache.get.side_effect = lambda h: seen.append(h) or None
    cache.set = MagicMock()

    async def _encode(_req):
        raise AssertionError("encode should not run in this test")

    with pytest.raises(Exception):
        await ef._fetch_embeddings_with_cache([url], request, cache, _encode)
    return seen[0]


@pytest.mark.asyncio
async def test_embedding_cache_key_does_not_collide_with_plain_url() -> None:
    """`url + salt` collided when a URL ended with another request's overrides."""
    overrides = {"max_soft_tokens": 70}
    salt = json.dumps(overrides, sort_keys=True, default=str)
    url = "http://example.invalid/a.png"

    salted = await _cache_keys_for({"mm_processor_kwargs": overrides}, url)
    lookalike = await _cache_keys_for({}, url + salt)

    assert salted != lookalike


@pytest.mark.asyncio
async def test_embedding_cache_key_unchanged_without_overrides() -> None:
    """No overrides must hash exactly the URL, so existing entries stay valid."""
    from dynamo.trtllm.multimodal.hasher import MultimodalHasher

    url = "http://example.invalid/a.png"
    key = await _cache_keys_for({}, url)
    assert key == MultimodalHasher.hash_bytes(url.encode())


@pytest.mark.asyncio
async def test_cached_path_rejects_non_object_kwargs_on_hit() -> None:
    """A cache hit must not mask a malformed value with a 200."""
    from dynamo.trtllm.multimodal import embedding_fetcher as ef

    url = "http://example.invalid/a.png"
    cache = MagicMock()
    # Pre-seeded so a plain-URL hash would hit and return early.
    cache.get.return_value = MagicMock(tensor=torch.zeros(1))

    async def _encode(_req):
        raise AssertionError("encode must not run")

    with pytest.raises(HttpStatusError) as excinfo:
        await ef._fetch_embeddings_with_cache(
            [url], {"mm_processor_kwargs": "invalid"}, cache, _encode
        )

    assert excinfo.value.status == 400
    cache.get.assert_not_called()


def test_extract_prompt_and_media_from_request_uses_multi_modal_data() -> None:
    """Frontend-stripped extra_args.messages still resolve images from multi_modal_data."""
    processor = MultimodalRequestProcessor(
        model_type="multimodal",
        model_dir="unused",
        max_file_size_mb=10,
        tokenizer=MagicMock(),
    )
    data_url = "data:image/png;base64,AAAA"
    https_url = "https://example.com/img.png"
    text, image_urls, embedding_paths = processor.extract_prompt_and_media_from_request(
        {
            "extra_args": {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "describe"},
                            {"type": "image_url", "image_url": {"url": ""}},
                            {
                                "type": "image_url",
                                "image_url": {"url": https_url},
                            },
                        ],
                    }
                ]
            },
            "multi_modal_data": {"image_url": [{"Url": data_url}, {"Url": https_url}]},
        }
    )
    assert text == "describe"
    assert image_urls == [data_url, https_url]
    assert embedding_paths == []


def test_extract_prompt_and_media_from_request_classifies_signed_safetensors() -> None:
    processor = MultimodalRequestProcessor(
        model_type="multimodal",
        model_dir="unused",
        max_file_size_mb=10,
        tokenizer=MagicMock(),
    )
    signed = "https://host/embedding.SAFETENSORS?sig=abc"
    _, image_urls, embedding_paths = processor.extract_prompt_and_media_from_request(
        {
            "extra_args": {"messages": []},
            "multi_modal_data": {"image_url": [{"Url": signed}]},
        }
    )
    assert image_urls == []
    assert embedding_paths == [signed]


def test_extract_prompt_and_media_from_request_keeps_message_fallback() -> None:
    processor = MultimodalRequestProcessor(
        model_type="multimodal",
        model_dir="unused",
        max_file_size_mb=10,
        tokenizer=MagicMock(),
    )
    url = "https://example.com/legacy.png"
    _, image_urls, _ = processor.extract_prompt_and_media_from_request(
        {
            "extra_args": {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": url}},
                        ],
                    }
                ]
            }
        }
    )
    assert image_urls == [url]


def test_extract_prompt_and_media_from_request_empty_or_malformed_mm_data() -> None:
    processor = MultimodalRequestProcessor(
        model_type="multimodal",
        model_dir="unused",
        max_file_size_mb=10,
        tokenizer=MagicMock(),
    )
    fallback = "https://example.com/fallback.png"
    request = {
        "extra_args": {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "hi"},
                        {"type": "image_url", "image_url": {"url": fallback}},
                    ],
                }
            ]
        }
    }
    for mm_data in ({}, {"image_url": "not-a-list"}, {"image_url": [None, 1, {}]}):
        request["multi_modal_data"] = mm_data
        (
            text,
            image_urls,
            embedding_paths,
        ) = processor.extract_prompt_and_media_from_request(request)
        assert text == "hi"
        assert image_urls == [fallback]
        assert embedding_paths == []


# --- Embedding URLs: the shared HTTP client applies the destination policy ---

_EMBEDDING = torch.arange(6, dtype=torch.float32).reshape(2, 3)
_PUBLIC_URL = "https://8.8.8.8/emb.safetensors"
_EGRESS_ENV = (
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "DYN_MM_ALLOW_INTERNAL",
    "DYN_MM_TRUST_EGRESS_PROXY",
    "DYN_HTTP_TIMEOUT",
)


def _embedding_processor(max_file_size_mb: int = 10) -> MultimodalRequestProcessor:
    return MultimodalRequestProcessor(
        model_type="multimodal",
        model_dir="unused",
        max_file_size_mb=max_file_size_mb,
        tokenizer=MagicMock(),
    )


def _embedding_request(url: str) -> dict:
    return {
        "multi_modal_data": {"image_url": [{"Url": url}]},
        "extra_args": {"formatted_prompt": "describe"},
        "token_ids": [1],
    }


@pytest.fixture
def clean_egress_env(monkeypatch):
    """No ambient proxy, internal-access opt-in, or timeout override."""
    for name in _EGRESS_ENV:
        monkeypatch.delenv(name, raising=False)


@pytest_asyncio.fixture
async def shared_client(monkeypatch, clean_egress_env):
    """A fresh real client in place of the process-wide one."""
    client = AiohttpClient()
    monkeypatch.setattr(dynamo_http, "_default", client)
    yield client
    await client.close()


@pytest.fixture
def embedding_server():
    """Serve one body on loopback and record each requested path.

    ``chunks`` and ``gap`` send the body in pieces, ``gap`` seconds apart.
    ``stall`` sends one byte and then nothing more.
    """
    state = SimpleNamespace(
        body=safetensors_save({"mm_embeddings": _EMBEDDING}),
        hits=[],
        url="",
        chunks=1,
        gap=0.0,
        stall=False,
    )
    done = threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - http.server API
            state.hits.append(self.path)
            self.send_response(200)
            self.send_header("Content-Length", str(len(state.body)))
            self.end_headers()
            try:
                if state.stall:
                    self.wfile.write(state.body[:1])
                    done.wait(10)
                    return
                size = -(-len(state.body) // state.chunks)
                for start in range(0, len(state.body), size):
                    time.sleep(state.gap)
                    self.wfile.write(state.body[start : start + size])
            except (BrokenPipeError, ConnectionResetError):
                pass  # the client stopped reading at its size cap

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    ).start()
    state.url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield state
    finally:
        done.set()
        server.shutdown()
        server.server_close()


@pytest.fixture
def short_embedding_timeouts(monkeypatch):
    """A 4 s budget and a 1 s read timeout, so that a timing test runs fast.

    Both stay under 5 s, the value from which aiohttp rounds a timeout up to a
    whole second.
    """
    monkeypatch.setattr(mmp, "_EMBEDDING_FETCH_MIN_TIMEOUT_S", 4.0)
    monkeypatch.setattr(mmp, "_EMBEDDING_FETCH_MIN_RATE", 1 << 40)
    monkeypatch.setattr(mmp, "_EMBEDDING_FETCH_READ_TIMEOUT_S", 1.0)


class _ScriptedClient(HttpClient):
    """The real policy checks and redirect loop of HttpClient, over a scripted
    network: ``responses`` maps a URL to ``(body, redirect_to)``."""

    def __init__(self, responses):
        super().__init__()
        self.responses = responses
        self.calls = []

    async def _fetch_simple(
        self, url, timeout, *, max_bytes=None, policy=None, read_timeout=None
    ):
        raise AssertionError("an embedding fetch must carry a policy")

    async def _fetch_body_or_redirect(
        self, url, timeout, *, max_bytes=None, policy=None, read_timeout=None
    ):
        self.calls.append((url, timeout, max_bytes, read_timeout))
        return self.responses[url]

    async def close(self):
        return None


@pytest.mark.asyncio
async def test_embedding_url_loads_from_an_allowed_host(
    embedding_server, shared_client
) -> None:
    """Control for the next test: the same server and client, a looser policy."""
    processor = _embedding_processor()
    processor._url_policy = UrlValidationPolicy(allow_http=True, allow_private_ips=True)

    loaded = await processor.load_tensor_from_path_or_url(
        f"{embedding_server.url}/emb.safetensors"
    )

    assert torch.equal(loaded, _EMBEDDING)
    assert embedding_server.hits == ["/emb.safetensors"]


@pytest.mark.asyncio
async def test_embedding_url_to_a_blocked_address_is_rejected(
    embedding_server, shared_client
) -> None:
    processor = _embedding_processor()
    processor._url_policy = UrlValidationPolicy(allow_http=True)

    with pytest.raises(UrlValidationError, match="blocked range"):
        await processor.load_tensor_from_path_or_url(
            f"{embedding_server.url}/emb.safetensors"
        )
    assert embedding_server.hits == []


@pytest.mark.asyncio
async def test_embedding_over_the_size_cap_is_rejected(
    embedding_server, shared_client
) -> None:
    embedding_server.body = b"\0" * (2 * 1024 * 1024)
    processor = _embedding_processor(max_file_size_mb=1)
    processor._url_policy = UrlValidationPolicy(allow_http=True, allow_private_ips=True)

    with pytest.raises(UrlValidationError, match="1048576 byte download limit"):
        await processor.load_tensor_from_path_or_url(
            f"{embedding_server.url}/big.safetensors"
        )


@pytest.mark.asyncio
async def test_embedding_url_to_a_public_address_loads(
    monkeypatch, clean_egress_env
) -> None:
    body = safetensors_save({"mm_embeddings": _EMBEDDING})
    client = _ScriptedClient({_PUBLIC_URL: (body, None)})
    monkeypatch.setattr(dynamo_http, "_default", client)

    loaded = await _embedding_processor().load_tensor_from_path_or_url(_PUBLIC_URL)

    assert torch.equal(loaded, _EMBEDDING)
    # The whole-request budget, the processor's size cap, and the read timeout.
    assert client.calls == [(_PUBLIC_URL, 300.0, 10 * 1024 * 1024, 300.0)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("max_file_size_mb", "budget_s"),
    # 300 s up to an 18.75 MiB cap. Above it, the cap at 64 KiB/s.
    [(1, 300.0), (18, 300.0), (19, 304.0), (50, 800.0)],
)
async def test_embedding_fetch_budget_scales_with_the_size_cap(
    monkeypatch, clean_egress_env, max_file_size_mb, budget_s
) -> None:
    body = safetensors_save({"mm_embeddings": _EMBEDDING})
    client = _ScriptedClient({_PUBLIC_URL: (body, None)})
    monkeypatch.setattr(dynamo_http, "_default", client)

    await _embedding_processor(max_file_size_mb).load_tensor_from_path_or_url(
        _PUBLIC_URL
    )

    cap = max_file_size_mb * 1024 * 1024
    # The read timeout stays at 300 s whatever the cap.
    assert client.calls == [(_PUBLIC_URL, budget_s, cap, 300.0)]


@pytest.mark.asyncio
async def test_a_stalled_embedding_url_fails_at_the_read_timeout(
    embedding_server, shared_client, short_embedding_timeouts
) -> None:
    """A server that stops sending fails at the read timeout, not at the
    whole-request budget."""
    embedding_server.stall = True
    processor = _embedding_processor()
    processor._url_policy = UrlValidationPolicy(allow_http=True, allow_private_ips=True)

    start = time.monotonic()
    with pytest.raises(RuntimeError, match="Failed to load tensor") as excinfo:
        await processor.load_tensor_from_path_or_url(
            f"{embedding_server.url}/emb.safetensors"
        )
    elapsed = time.monotonic() - start

    assert isinstance(excinfo.value.__context__, HttpTimeoutError)
    assert elapsed < 2.5, f"waited {elapsed:.2f} s, the whole 4 s budget"


@pytest.mark.asyncio
async def test_a_slow_steady_embedding_download_completes(
    embedding_server, shared_client, short_embedding_timeouts
) -> None:
    """The read timeout bounds each wait for bytes, not the whole download."""
    embedding_server.chunks, embedding_server.gap = 15, 0.1
    processor = _embedding_processor()
    processor._url_policy = UrlValidationPolicy(allow_http=True, allow_private_ips=True)

    start = time.monotonic()
    loaded = await processor.load_tensor_from_path_or_url(
        f"{embedding_server.url}/emb.safetensors"
    )
    elapsed = time.monotonic() - start

    assert torch.equal(loaded, _EMBEDDING)
    # Longer than the 1 s read timeout, and within the 4 s budget.
    assert elapsed > 1.0


@pytest.mark.asyncio
async def test_embedding_redirect_to_a_public_address_is_followed(
    monkeypatch, clean_egress_env
) -> None:
    final = "https://9.9.9.9/emb.safetensors"
    body = safetensors_save({"mm_embeddings": _EMBEDDING})
    client = _ScriptedClient({_PUBLIC_URL: (None, final), final: (body, None)})
    monkeypatch.setattr(dynamo_http, "_default", client)

    loaded = await _embedding_processor().load_tensor_from_path_or_url(_PUBLIC_URL)

    assert torch.equal(loaded, _EMBEDDING)
    assert [call[0] for call in client.calls] == [_PUBLIC_URL, final]


@pytest.mark.asyncio
async def test_embedding_redirect_to_a_blocked_address_is_rejected(
    monkeypatch, clean_egress_env
) -> None:
    blocked = "https://127.0.0.1/emb.safetensors"
    body = safetensors_save({"mm_embeddings": _EMBEDDING})
    client = _ScriptedClient({_PUBLIC_URL: (None, blocked), blocked: (body, None)})
    monkeypatch.setattr(dynamo_http, "_default", client)

    with pytest.raises(UrlValidationError, match="blocked range"):
        await _embedding_processor().load_tensor_from_path_or_url(_PUBLIC_URL)
    assert [call[0] for call in client.calls] == [_PUBLIC_URL]


@pytest.mark.asyncio
async def test_embedding_url_must_name_a_safetensors_file(monkeypatch) -> None:
    fetch = AsyncMock()
    monkeypatch.setattr(mmp, "fetch_bytes", fetch)
    processor = _embedding_processor()

    for url in ("https://8.8.8.8/e.pt", "https://8.8.8.8/e.bin", "https://8.8.8.8/e"):
        with pytest.raises(RuntimeError):
            await processor.load_tensor_from_path_or_url(url)
    fetch.assert_not_awaited()


@pytest.mark.asyncio
async def test_rejected_embedding_url_is_a_client_error_in_the_aggregated_path(
    embedding_server, shared_client
) -> None:
    """It must leave process_openai_request, not become a None return.

    The bridge maps a ValueError, such as UrlValidationError, to
    InvalidArgument (a 4xx). A None return becomes a RuntimeError (a 500).
    """
    processor = _embedding_processor()
    processor._url_policy = UrlValidationPolicy(allow_http=True)
    url = f"{embedding_server.url}/{'a' * 200_000}.safetensors"

    with pytest.raises(UrlValidationError) as excinfo:
        await processor.process_openai_request(
            _embedding_request(url), embeddings=None, ep_disaggregated_params=None
        )

    assert isinstance(excinfo.value, ValueError)
    assert len(str(excinfo.value)) < 1000
    assert embedding_server.hits == []


@pytest.mark.asyncio
async def test_proxy_fault_is_a_server_error_in_the_aggregated_path(
    monkeypatch, shared_client
) -> None:
    """With neither a ValueError base nor a status, the bridge reports a 500."""
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.internal:3128")
    url = f"https://8.8.8.8/{'a' * 200_000}.safetensors"

    with pytest.raises(HttpConfigurationError) as excinfo:
        await _embedding_processor().process_openai_request(
            _embedding_request(url), embeddings=None, ep_disaggregated_params=None
        )

    assert not isinstance(excinfo.value, ValueError)
    assert not hasattr(excinfo.value, "status")
    assert len(str(excinfo.value)) < 1000


@pytest.mark.asyncio
async def test_rejected_embedding_url_is_raised_by_the_encode_worker(
    embedding_server, shared_client
) -> None:
    from dynamo.trtllm.encode_helper import EncodeHelper

    processor = _embedding_processor()
    processor._url_policy = UrlValidationPolicy(allow_http=True)

    with pytest.raises(UrlValidationError):
        async for _ in EncodeHelper.process_encode_request(
            request=_embedding_request(f"{embedding_server.url}/emb.safetensors"),
            multimodal_processor=processor,
            connector=MagicMock(),
        ):
            pass
    assert embedding_server.hits == []


@pytest.mark.asyncio
async def test_proxy_fault_is_an_error_payload_from_the_encode_worker(
    monkeypatch, shared_client
) -> None:
    """The prefill worker reads an exception from the encode worker as a
    ValueError, which the client gets as a 400. It turns an error payload into
    a RuntimeError, which the client gets as a 500."""
    from dynamo.trtllm.encode_helper import EncodeHelper

    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.internal:3128")
    url = f"https://8.8.8.8/{'a' * 200_000}.safetensors"

    responses = [
        response
        async for response in EncodeHelper.process_encode_request(
            request=_embedding_request(url),
            multimodal_processor=_embedding_processor(),
            connector=MagicMock(),
        )
    ]

    assert len(responses) == 1
    assert "DYN_MM_TRUST_EGRESS_PROXY" in responses[0]["error"]
    assert len(responses[0]["error"]) < 1000
    with pytest.raises(RuntimeError, match="EncodeHandler error"):
        await EncodeHelper.read_embeddings_from_encode_response(
            responses[0], MagicMock()
        )
