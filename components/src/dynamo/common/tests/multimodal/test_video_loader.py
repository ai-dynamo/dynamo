# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import logging
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import numpy as np
import pytest

from dynamo import nixl_connect
from dynamo.common.http import HttpConfigurationError, HttpStatusError
from dynamo.common.http.url_validator import UrlValidationError, UrlValidationPolicy
from dynamo.common.multimodal import codec_errors
from dynamo.common.multimodal import video_loader as video_loader_module
from dynamo.common.multimodal.codec_errors import MissingMediaDecoderError
from dynamo.common.multimodal.video_loader import VideoLoader
from dynamo.common.utils.install_media_decoders import VALIDATED_SPECS

from dynamo.common.http.media_reference import DYN_MM_MAX_FILE_SIZE_MB  # isort: skip

try:
    import vllm.envs as vllm_envs
    from vllm.multimodal.video_decoders import VideoSourceMetadata, VideoTargetMetadata
except ImportError:
    VideoSourceMetadata = VideoTargetMetadata = None

try:
    from vllm.multimodal.video_decoders.base import charge_sampled_frames
except ImportError:
    charge_sampled_frames = None

pytestmark = [
    pytest.mark.unit,
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
]


@pytest.fixture
def vllm_video():
    """Skip where vLLM is absent, such as the SGLang image."""
    pytest.importorskip("vllm.multimodal.media")


@pytest.fixture
def frontend_video_loader():
    loader = VideoLoader(max_decoded_bytes=24)
    loader._enable_frontend_decoding = True
    loader._nixl_connector = object()
    return loader


@pytest.fixture
def frontend_video_item():
    return {
        "shape": [1, 2, 2, 3],
        "metadata": {"fps": 3.0, "frames_indices": [0], "total_num_frames": 1},
    }


# A presigned URL is a bearer credential for its lifetime: its signature must
# reach neither the worker log nor the error body returned to the client.
_SIGNATURE = "0123456789abcdef" * 16
_SIGNED_URL = (
    "https://bucket.s3.amazonaws.com/{name}?X-Amz-Algorithm=AWS4-HMAC-SHA256"
    "&X-Amz-Credential=AKIAEXAMPLE%2F20260101%2Fus-east-1%2Fs3%2Faws4_request"
    f"&X-Amz-Expires=900&X-Amz-SignedHeaders=host&X-Amz-Signature={_SIGNATURE}"
)


@pytest.mark.asyncio
async def test_load_video_rejects_http_by_default():
    """Wiring smoke: VideoLoader plumbs ``url_policy`` to the validator.

    Validator behavior is covered in ``test_url_validator.py``;
    per-hop SSRF revalidation in ``http/test_http_backends.py``.
    """
    loader = VideoLoader(url_policy=UrlValidationPolicy())

    with pytest.raises(UrlValidationError, match="not allowed"):
        await loader.load_video("http://example.com/x.mp4")


@pytest.mark.asyncio
async def test_load_video_logs_rejected_data_url_bounded(monkeypatch, caplog):
    monkeypatch.setenv("DYN_MM_MAX_DATA_URL_MB", "1")
    oversized = "data:video/mp4;base64," + "A" * (1024 * 1024)
    loader = VideoLoader(url_policy=UrlValidationPolicy())

    with caplog.at_level(logging.ERROR):
        with pytest.raises(UrlValidationError, match="exceeds"):
            await loader.load_video(oversized)

    assert "URL rejected loading video" in caplog.text
    assert "payload elided" in caplog.text
    assert max(len(record.getMessage()) for record in caplog.records) < 1024


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "client_error",
    [
        UrlValidationError("blocked host"),
        HttpStatusError(415, "Unsupported Media Type", "https://example.com/x.mp4"),
    ],
)
async def test_load_video_preserves_client_error(client_error):
    loader = VideoLoader()
    loader._load_video_with_vllm = AsyncMock(  # type: ignore[method-assign]
        side_effect=client_error
    )

    with pytest.raises(type(client_error)) as exc_info:
        await loader.load_video("https://example.com/x.mp4")

    assert exc_info.value is client_error


@pytest.mark.asyncio
async def test_load_video_uses_vllm_media_connector():
    loader = VideoLoader()
    # data: scheme is in the default allowlist regardless of env flags.
    loader._url_policy = UrlValidationPolicy()
    frames = np.arange(24, dtype=np.uint8).reshape(1, 2, 4, 3)[:, :, ::-1, :]
    metadata = {"fps": 4.0, "frames_indices": [0], "total_num_frames": 1}
    loader._load_video_with_vllm = AsyncMock(  # type: ignore[method-assign]
        return_value=(frames, metadata)
    )

    loaded_frames, loaded_metadata = await loader.load_video(
        "data:video/webm;base64,Zm9v"
    )

    assert loaded_frames.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(loaded_frames, np.ascontiguousarray(frames))
    assert loaded_metadata == metadata


@pytest.mark.asyncio
async def test_http_fetch_honors_configured_media_limit(monkeypatch):
    monkeypatch.setenv(DYN_MM_MAX_FILE_SIZE_MB, "1")
    loader = VideoLoader(
        url_policy=UrlValidationPolicy(allow_http=True, allow_private_ips=True)
    )
    frames = np.zeros((1, 2, 2, 3), dtype=np.uint8)
    metadata = {"fps": 1.0, "frames_indices": [0], "total_num_frames": 1}
    mock_fetch = AsyncMock(return_value=b"video")
    mock_decode = AsyncMock(return_value=(frames, metadata))
    monkeypatch.setattr(video_loader_module, "fetch_bytes", mock_fetch)
    monkeypatch.setattr(
        loader,
        "_create_vllm_video_io",
        lambda kwargs=None: SimpleNamespace(_dynamo_explicit_sampling=False),
    )
    monkeypatch.setattr(loader, "_decode_video_bytes", mock_decode)

    await loader._load_video_with_vllm("https://example.com/limited.mp4")

    assert mock_fetch.await_args.kwargs["max_bytes"] == 1024 * 1024


@pytest.mark.asyncio
async def test_load_video_batch_uses_url_loader():
    loader = VideoLoader()
    first = (
        np.zeros((1, 2, 2, 3), dtype=np.uint8),
        {"fps": 2.0, "frames_indices": [0], "total_num_frames": 1},
    )
    second = (
        np.ones((1, 2, 2, 3), dtype=np.uint8),
        {"fps": 2.0, "frames_indices": [0], "total_num_frames": 1},
    )
    loader.load_video = AsyncMock(side_effect=[first, second])  # type: ignore[method-assign]

    videos = await loader.load_video_batch(
        [
            {"Url": "https://example.com/one.mp4"},
            {"Url": "https://example.com/two.mp4"},
        ]
    )

    np.testing.assert_array_equal(videos[0][0], first[0])
    np.testing.assert_array_equal(videos[1][0], second[0])
    assert videos[0][1] == first[1]
    assert videos[1][1] == second[1]


@pytest.mark.asyncio
async def test_load_video_batch_rejects_decoded_variant_without_frontend_decoding():
    loader = VideoLoader(enable_frontend_decoding=False)

    with pytest.raises(ValueError, match="enable_frontend_decoding=False"):
        await loader.load_video_batch([{"Decoded": {"shape": [1, 2, 2, 3]}}])


@pytest.mark.asyncio
async def test_load_video_batch_rejects_later_malformed_item_before_loading():
    loader = VideoLoader()
    loader.load_video = AsyncMock()  # type: ignore[method-assign]

    with pytest.raises(ValueError, match="index 1"):
        await loader.load_video_batch([{"Url": "https://example.com/one.mp4"}, {}])

    loader.load_video.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "client_error",
    [
        UrlValidationError("blocked host"),
        HttpStatusError(415, "Unsupported Media Type", "https://example.com/x.mp4"),
    ],
)
async def test_load_video_batch_prioritizes_typed_client_error(client_error):
    loader = VideoLoader()
    loader.load_video = AsyncMock(  # type: ignore[method-assign]
        side_effect=[RuntimeError("decode failed"), client_error]
    )

    with pytest.raises(type(client_error)) as exc_info:
        await loader.load_video_batch(
            [
                {"Url": "https://example.com/bad.mp4"},
                {"Url": "https://example.com/unsupported.mp4"},
            ]
        )

    assert exc_info.value is client_error


@pytest.mark.asyncio
async def test_load_video_batch_preserves_value_error():
    loader = VideoLoader()
    client_error = ValueError("invalid num_frames")
    loader.load_video = AsyncMock(side_effect=client_error)  # type: ignore[method-assign]

    with pytest.raises(ValueError) as exc_info:
        await loader.load_video_batch([{"Url": "https://example.com/bad.mp4"}])

    assert exc_info.value is client_error


@pytest.mark.asyncio
async def test_load_video_batch_reads_decoded_variant_with_metadata(monkeypatch):
    loader = VideoLoader(enable_frontend_decoding=False)
    loader._enable_frontend_decoding = True
    loader._nixl_connector = object()

    decoded_item = {
        "shape": [1, 2, 2, 3],
        "metadata": {"fps": 3.0, "frames_indices": [0], "total_num_frames": 1},
    }
    frames = np.arange(12, dtype=np.uint8).reshape(1, 2, 2, 3)
    read_decoded = AsyncMock(return_value=(frames, decoded_item["metadata"]))
    monkeypatch.setattr(
        video_loader_module, "read_decoded_media_via_nixl", read_decoded
    )

    videos = await loader.load_video_batch([{"Decoded": decoded_item}])

    np.testing.assert_array_equal(videos[0][0], np.ascontiguousarray(frames))
    assert videos[0][1] == decoded_item["metadata"]
    read_decoded.assert_awaited_once_with(
        loader._nixl_connector,
        decoded_item,
        return_metadata=True,
    )


@pytest.mark.asyncio
async def test_frontend_video_rejects_oversized_receive_before_allocation(
    monkeypatch, frontend_video_loader, frontend_video_item
):
    frontend_video_item["shape"] = [3, 2, 2, 3]
    read_decoded = AsyncMock()
    monkeypatch.setattr(
        video_loader_module, "read_decoded_media_via_nixl", read_decoded
    )

    with pytest.raises(HttpStatusError) as exc_info:
        await frontend_video_loader._load_decoded_video(frontend_video_item)

    assert exc_info.value.status == 413
    read_decoded.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid_metadata",
    [
        {"shape": None},
        {"shape": [1, 2, 3]},
        {"shape": [1, 2, 2, 4]},
        {"shape": [0, 2, 2, 3]},
        {"shape": [-1, 2, 2, 3]},
        {"shape": [True, 2, 2, 3]},
        {"shape": [1.0, 2, 2, 3]},
        {"dtype": "float32"},
        {"dtype": None},
    ],
)
async def test_frontend_video_validates_rgb_metadata_before_receive(
    monkeypatch, frontend_video_loader, frontend_video_item, invalid_metadata
):
    frontend_video_item.update(invalid_metadata)
    read_decoded = AsyncMock()
    monkeypatch.setattr(
        video_loader_module, "read_decoded_media_via_nixl", read_decoded
    )

    with pytest.raises(ValueError, match="Decoded video"):
        await frontend_video_loader._load_decoded_video(frontend_video_item)

    read_decoded.assert_not_called()


@pytest.mark.asyncio
async def test_frontend_video_batch_shares_receive_budget(
    monkeypatch, frontend_video_loader, frontend_video_item
):
    frames = np.zeros((1, 2, 2, 3), dtype=np.uint8)
    read_decoded = AsyncMock(return_value=(frames, frontend_video_item["metadata"]))
    monkeypatch.setattr(
        video_loader_module, "read_decoded_media_via_nixl", read_decoded
    )

    with pytest.raises(HttpStatusError) as exc_info:
        await frontend_video_loader.load_video_batch(
            [{"Decoded": frontend_video_item} for _ in range(3)]
        )

    assert exc_info.value.status == 413
    assert read_decoded.await_count == 2


@pytest.mark.asyncio
async def test_frontend_video_receive_shares_budget_with_url_decode(
    monkeypatch, frontend_video_loader, frontend_video_item
):
    frontend_video_loader._max_decoded_bytes = 18
    frames = np.zeros((1, 2, 2, 3), dtype=np.uint8)

    async def load_url(*_args):
        video_loader_module._request_video_budget.get().charge(frames.nbytes)
        return frames, frontend_video_item["metadata"]

    monkeypatch.setattr(frontend_video_loader, "load_video", load_url)
    read_decoded = AsyncMock()
    monkeypatch.setattr(
        video_loader_module, "read_decoded_media_via_nixl", read_decoded
    )

    with pytest.raises(HttpStatusError) as exc_info:
        await frontend_video_loader.load_video_batch(
            [
                {"Url": "https://example.com/video.mp4"},
                {"Decoded": frontend_video_item},
            ]
        )

    assert exc_info.value.status == 413
    read_decoded.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["receive", "metadata"])
async def test_frontend_video_releases_budget_after_receive_failure(
    monkeypatch, frontend_video_loader, frontend_video_item, failure
):
    frames = np.zeros((1, 2, 2, 3), dtype=np.uint8)
    failed_result = (
        ValueError("receive failed") if failure == "receive" else (frames, None)
    )
    read_decoded = AsyncMock(
        side_effect=[failed_result, (frames, frontend_video_item["metadata"])]
    )
    monkeypatch.setattr(
        video_loader_module, "read_decoded_media_via_nixl", read_decoded
    )
    budget = video_loader_module.DecodedVideoBudget(24)
    token = video_loader_module._request_video_budget.set(budget)
    try:
        with pytest.raises(ValueError):
            await frontend_video_loader._load_decoded_video(frontend_video_item)
        assert budget.used == 0

        await frontend_video_loader._load_decoded_video(frontend_video_item)
        assert budget.used == frames.nbytes
    finally:
        video_loader_module._request_video_budget.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [None, 0])
async def test_frontend_video_receive_allows_disabled_budget(
    monkeypatch, frontend_video_loader, frontend_video_item, limit
):
    frontend_video_loader._max_decoded_bytes = limit
    frontend_video_item["shape"] = [3, 2, 2, 3]
    frames = np.zeros((3, 2, 2, 3), dtype=np.uint8)
    metadata = {"fps": 3.0, "frames_indices": [0, 1, 2], "total_num_frames": 3}
    read_decoded = AsyncMock(return_value=(frames, metadata))
    monkeypatch.setattr(
        video_loader_module, "read_decoded_media_via_nixl", read_decoded
    )

    loaded, _ = await frontend_video_loader._load_decoded_video(frontend_video_item)

    np.testing.assert_array_equal(loaded, frames)
    read_decoded.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.timeout(10)
@pytest.mark.parametrize("phase", ["connect", "transfer", "failed-transfer"])
async def test_cancelled_frontend_receive_stops_transfer_before_releasing_budget(
    monkeypatch, frontend_video_loader, frontend_video_item, phase
):
    started = asyncio.Event()
    finish = asyncio.Event()
    budget = video_loader_module.DecodedVideoBudget(12)
    frontend_video_item.update(
        nixl_metadata="metadata", nixl_descriptor={"addr": 1, "size": 12}
    )
    monkeypatch.setattr(
        nixl_connect, "Descriptor", lambda tensor: SimpleNamespace(tensor=tensor)
    )
    descriptor = None

    async def wait_for_completion():
        started.set()
        await finish.wait()

    def cancel():
        assert budget.used == 12
        assert descriptor.tensor.numel() == 12
        if phase == "failed-transfer":
            raise RuntimeError("Operation is errored, unable to cancel the operation.")

    def release(*_args):
        assert budget.used == 12
        assert descriptor.tensor.numel() == 12
        return False

    operation = MagicMock(
        wait_for_completion=AsyncMock(side_effect=wait_for_completion),
        cancel=Mock(side_effect=cancel),
    )
    operation.__enter__.return_value = operation
    operation.__exit__.side_effect = release

    async def begin_read(_metadata, local_descriptor):
        nonlocal descriptor
        descriptor = local_descriptor
        if phase == "connect":
            started.set()
            await finish.wait()
        return operation

    frontend_video_loader._nixl_connector = SimpleNamespace(begin_read=begin_read)
    token = video_loader_module._request_video_budget.set(budget)
    task = asyncio.create_task(
        frontend_video_loader._load_decoded_video(frontend_video_item)
    )
    try:
        await asyncio.wait_for(started.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
        assert budget.used == 0
        expected_cancels = 0 if phase == "connect" else 1
        assert operation.cancel.call_count == expected_cancels
        assert operation.__exit__.call_count == expected_cancels

        finish.set()
        frames, _ = await frontend_video_loader._load_decoded_video(frontend_video_item)
        assert frames.shape == (1, 2, 2, 3)
        assert budget.used == 12
        assert operation.cancel.call_count == expected_cancels
        assert operation.__exit__.call_count == expected_cancels
    finally:
        finish.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        video_loader_module._request_video_budget.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source_fps", "source_duration", "timestamps", "indices", "total_frames"),
    [
        (24.0, 10.0, [0.0, 5.0, 9.0], [0, 120, 216], 240),
        # A short final presentation interval still contains the eighth source frame.
        (8.0, 0.9, [0.0, 0.5, 0.875], [0, 4, 7], 8),
    ],
)
async def test_load_video_batch_normalizes_rust_frontend_metadata(
    monkeypatch, source_fps, source_duration, timestamps, indices, total_frames
):
    loader = VideoLoader(enable_frontend_decoding=False)
    loader._enable_frontend_decoding = True
    loader._nixl_connector = object()

    frames = np.zeros((3, 2, 2, 3), dtype=np.uint8)
    rust_metadata = {
        "Video": {
            "source_fps": source_fps,
            "source_duration": source_duration,
            "sampled_timestamps": timestamps,
        }
    }
    monkeypatch.setattr(
        video_loader_module,
        "read_decoded_media_via_nixl",
        AsyncMock(return_value=(frames, rust_metadata)),
    )

    [(loaded_frames, metadata)] = await loader.load_video_batch(
        [{"Decoded": {"shape": [3, 2, 2, 3]}}]
    )

    np.testing.assert_array_equal(loaded_frames, frames)
    assert metadata == {
        "fps": source_fps,
        "duration": source_duration,
        "frames_indices": indices,
        "total_num_frames": total_frames,
        "video_backend": "dynamo_frontend",
        "do_sample_frames": False,
    }


@pytest.mark.asyncio
async def test_decode_video_bytes_routes_h264_to_nvdec(monkeypatch):
    loader = VideoLoader()
    frames = np.zeros((2, 4, 6, 3), dtype=np.uint8)
    meta = {"fps": 30.0, "frames_indices": [0, 1], "total_num_frames": 2}
    monkeypatch.setattr(video_loader_module, "probe_video_codec", lambda b: "h264")
    monkeypatch.setattr(video_loader_module, "should_use_nvdec", lambda c: True)
    monkeypatch.setattr(
        video_loader_module,
        "decode_video_nvdec",
        lambda content, **kwargs: (frames, meta),
    )
    media_io = _RecordingMediaIO(frames)

    got_frames, got_meta = await loader._decode_video_bytes(b"h264-bytes", media_io)

    np.testing.assert_array_equal(got_frames, frames)
    assert got_meta == meta
    assert media_io.calls == []  # hardware decoded; software untouched


@pytest.mark.asyncio
async def test_decode_video_bytes_routes_royalty_free_to_software(monkeypatch):
    loader = VideoLoader()
    frames = np.zeros((1, 2, 2, 3), dtype=np.uint8)
    monkeypatch.setattr(video_loader_module, "probe_video_codec", lambda b: "vp9")
    monkeypatch.setattr(video_loader_module, "should_use_nvdec", lambda c: False)
    called = {"decode": False}

    def _decode(*a, **k):
        called["decode"] = True

    monkeypatch.setattr(video_loader_module, "decode_video_nvdec", _decode)
    media_io = _RecordingMediaIO(frames)

    result = await loader._decode_video_bytes(b"vp9-bytes", media_io)

    assert result is media_io.result  # VP9 stays on the software path
    assert called["decode"] is False  # NVDEC not invoked
    assert media_io.calls == [b"vp9-bytes"]


@pytest.mark.asyncio
async def test_decode_video_bytes_falls_back_on_nvdec_failure(monkeypatch):
    loader = VideoLoader()
    frames = np.zeros((1, 2, 2, 3), dtype=np.uint8)
    monkeypatch.setattr(video_loader_module, "probe_video_codec", lambda b: "hevc")
    monkeypatch.setattr(video_loader_module, "should_use_nvdec", lambda c: True)

    def _boom(*a, **k):
        raise RuntimeError("nvdec session limit")

    monkeypatch.setattr(video_loader_module, "decode_video_nvdec", _boom)
    media_io = _RecordingMediaIO(frames)

    result = await loader._decode_video_bytes(b"hevc-bytes", media_io)

    assert result is media_io.result  # NVDEC failure falls back, never raises
    assert media_io.calls == [b"hevc-bytes"]


@pytest.mark.vllm
@pytest.mark.multimodal
@pytest.mark.parametrize(
    "env_num_frames,video_backend,expected_loader,expected_num_frames",
    [
        (None, "qwen3_vl", "Qwen3VLVideoBackend", 32),
        (None, None, "VideoBackend", 32),
        ("4", "qwen3_vl", "VideoBackend", 4),
        ("0", "qwen3_vl", "Qwen3VLVideoBackend", 32),
        ("abc", "qwen3_vl", "Qwen3VLVideoBackend", 32),
    ],
)
@pytest.mark.usefixtures("vllm_video")
def test_vllm_video_io_uses_model_sampler(
    monkeypatch, env_num_frames, video_backend, expected_loader, expected_num_frames
):
    getattr_env = vllm_envs.__getattr__
    monkeypatch.setattr(
        vllm_envs, "__getattr__", getattr(getattr_env, "__wrapped__", getattr_env)
    )
    monkeypatch.delenv("VLLM_VIDEO_LOADER_BACKEND", raising=False)
    if env_num_frames is None:
        monkeypatch.delenv("DYN_MM_VIDEO_NUM_FRAMES", raising=False)
    else:
        monkeypatch.setenv("DYN_MM_VIDEO_NUM_FRAMES", env_num_frames)

    media_io = VideoLoader(video_backend=video_backend)._create_vllm_video_io()

    assert type(media_io.video_loader).__name__ == expected_loader
    assert media_io.num_frames == expected_num_frames


@pytest.mark.vllm
@pytest.mark.multimodal
@pytest.mark.usefixtures("vllm_video")
def test_fixed_count_preserves_configured_hardware_video_decoder(monkeypatch):
    getattr_env = vllm_envs.__getattr__
    monkeypatch.setattr(
        vllm_envs, "__getattr__", getattr(getattr_env, "__wrapped__", getattr_env)
    )
    monkeypatch.setenv("DYN_MM_VIDEO_NUM_FRAMES", "8")
    monkeypatch.setenv("VLLM_VIDEO_LOADER_BACKEND", "pynvvideocodec")
    loader = VideoLoader(video_backend="qwen3_vl")
    media_io = loader._create_vllm_video_io()
    assert type(media_io.video_loader).__name__ == "PyNvVideoCodecVideoBackend"
    assert media_io.num_frames == 8


@pytest.mark.vllm
@pytest.mark.multimodal
@pytest.mark.asyncio
@pytest.mark.usefixtures("vllm_video")
@pytest.mark.parametrize("sampler", ["qwen2_vl", "qwen3_vl"])
@pytest.mark.parametrize("explicit_decoder", [None, "opencv"])
@pytest.mark.parametrize("decoded_limit", [100, 1000])
async def test_model_sampling_preserves_configured_hardware_reader(
    monkeypatch, sampler, explicit_decoder, decoded_limit
):
    if decoded_limit < 480:
        _, video_media_io, _ = video_loader_module._require_vllm_video_media()
        if charge_sampled_frames is None or (
            "charging_sampled_frames" not in video_media_io.load_bytes.__code__.co_names
        ):
            pytest.skip("vLLM does not charge sampled frames before decoding")
    monkeypatch.delenv("DYN_MM_VIDEO_NUM_FRAMES", raising=False)
    getattr_env = vllm_envs.__getattr__
    monkeypatch.setattr(
        vllm_envs, "__getattr__", getattr(getattr_env, "__wrapped__", getattr_env)
    )
    monkeypatch.setenv("VLLM_VIDEO_LOADER_BACKEND", "pynvvideocodec")
    loader = VideoLoader(
        video_backend=sampler,
        video_io_defaults={"hw_decoders": 2},
        max_decoded_bytes=decoded_limit,
    )
    request_options = {"backend": explicit_decoder} if explicit_decoder else None
    media_io = loader._create_vllm_video_io(request_options)
    expected_decoder = explicit_decoder or "pynvvideocodec"
    assert media_io.kwargs["backend"] == expected_decoder
    if explicit_decoder is not None:
        assert "hw_decoders" not in media_io.kwargs
    model_loader = video_loader_module.vllm_video.VIDEO_LOADER_REGISTRY.name2class[
        sampler
    ]
    assert type(media_io.video_loader) is model_loader
    monkeypatch.setattr(video_loader_module, "probe_video_codec", lambda _: "vp9")
    monkeypatch.setattr(video_loader_module, "should_use_nvdec", lambda _: False)
    allocated = []

    def decode(
        backend, loader_cls, data, target, sampling_kwargs, backend_kwargs, **kwargs
    ):
        assert backend == expected_decoder
        assert issubclass(loader_cls, model_loader)
        if explicit_decoder is None:
            assert backend_kwargs["hw_decoders"] == 2
        source = loader_cls._prepare_source(VideoSourceMetadata(600, 30, 20))
        indices = loader_cls.compute_frames_index_to_sample(
            source, target, **sampling_kwargs
        )
        assert len(indices) == 40
        if charge_sampled_frames is not None:
            charge_sampled_frames(len(indices), 2, 2)
        frames = np.zeros((len(indices), 2, 2, 3), dtype=np.uint8)
        allocated.append(frames)
        return frames, source, indices, indices

    monkeypatch.setattr(video_loader_module.vllm_video, "decode_video", decode)
    if decoded_limit < 480:
        with pytest.raises(HttpStatusError) as exc_info:
            await loader._decode_video_bytes(b"vp9", media_io)
        assert exc_info.value.status == 413
        assert allocated == []
    else:
        frames, metadata = await loader._decode_video_bytes(b"vp9", media_io)
        assert frames.shape == (40, 2, 2, 3)
        assert metadata["fps"] == 30
        assert len(metadata["frames_indices"]) == 40
        assert media_io.image_io.decoded_budget.request.used == frames.nbytes


@pytest.mark.vllm
@pytest.mark.multimodal
@pytest.mark.usefixtures("vllm_video")
@pytest.mark.parametrize(
    "sampler,request_options,expected_sampler",
    [
        ("qwen3_vl", {"video_backend": "opencv"}, "opencv"),
        (
            "qwen3_vl",
            {"video_backend": "opencv", "uniform_sampling": True},
            "opencv",
        ),
        ("molmo2", {}, "molmo2"),
    ],
)
def test_model_sampling_preserves_other_reader_choices(
    monkeypatch, sampler, request_options, expected_sampler
):
    monkeypatch.delenv("DYN_MM_VIDEO_NUM_FRAMES", raising=False)
    getattr_env = vllm_envs.__getattr__
    monkeypatch.setattr(
        vllm_envs, "__getattr__", getattr(getattr_env, "__wrapped__", getattr_env)
    )
    monkeypatch.setenv("VLLM_VIDEO_LOADER_BACKEND", "pynvvideocodec")
    loader = VideoLoader(video_backend=sampler)

    kwargs = loader.video_io_kwargs(request_options)

    assert kwargs["video_backend"] == expected_sampler
    assert "backend" not in kwargs


@pytest.mark.vllm
@pytest.mark.multimodal
@pytest.mark.usefixtures("vllm_video")
@pytest.mark.parametrize("uniform", [False, True])
@pytest.mark.parametrize("local_backend", ["opencv", "pynvvideocodec"])
def test_forwarded_sampling_policy_overrides_worker_defaults(
    monkeypatch, uniform, local_backend
):
    monkeypatch.delenv("DYN_MM_VIDEO_NUM_FRAMES", raising=False)
    loader = VideoLoader(
        video_backend="qwen3_vl",
        video_io_defaults={
            "video_backend": local_backend,
            "fps": 1,
            "hw_decoders": 2,
        },
    )
    media = loader._create_vllm_video_io({"uniform_sampling": uniform})
    expected = local_backend if uniform else "qwen3_vl"
    backend = video_loader_module.vllm_video.VIDEO_LOADER_REGISTRY.name2class[expected]
    assert type(media.video_loader) is backend
    assert media.kwargs["hw_decoders"] == 2
    options = loader.video_io_kwargs({"uniform_sampling": uniform})
    assert "fps" not in options
    assert "uniform_sampling" not in options


@pytest.mark.timeout(90)  # the subprocess has 60 s
def test_invalid_num_frames_env_does_not_break_import():
    """``NUM_FRAMES_DEFAULT`` is read at import; a bad value falls back to 32."""
    env = dict(os.environ, DYN_MM_VIDEO_NUM_FRAMES="abc")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from dynamo.common.multimodal.video_loader import VideoLoader; "
            "print(VideoLoader.NUM_FRAMES_DEFAULT)",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "32"


@pytest.mark.vllm
@pytest.mark.multimodal
@pytest.mark.asyncio
@pytest.mark.usefixtures("vllm_video")
async def test_data_url_decodes_with_model_sampler(monkeypatch):
    monkeypatch.delenv("DYN_MM_VIDEO_NUM_FRAMES", raising=False)
    loader = VideoLoader(url_policy=UrlValidationPolicy(), video_backend="qwen3_vl")
    seen = {}

    async def _decode(content, media_io, source_url="", request_sampling=False):
        seen["loader"] = type(media_io.video_loader).__name__
        return np.zeros((1, 2, 2, 3), dtype=np.uint8), {}

    monkeypatch.setattr(loader, "_decode_video_bytes", _decode)

    await loader._load_video_with_vllm("data:video/mp4;base64,Zm9v")

    assert seen["loader"] == "Qwen3VLVideoBackend"


@pytest.mark.vllm
@pytest.mark.multimodal
@pytest.mark.parametrize(
    "video_backend,total,source_fps,model_sampled,expected_frames",
    [
        # A 20 s, 30 fps clip: Qwen3-VL samples at 2 fps, 40 frames, not 32.
        ("qwen3_vl", 600, 30.0, True, 40),
        # GLM-GA picks 3 frames of this clip; its load_bytes repeats the last.
        ("glmga", 38, 24.0, True, 4),
        ("clef_omni", 608, 30.0, True, 42),
        ("molmo2", 64, 30.0, True, 64),
        # EmbeddingGemma2 reworks frames in load_bytes: NVDEC stays uniform.
        ("embedding_gemma2", 600, 30.0, False, 32),
    ],
)
@pytest.mark.asyncio
@pytest.mark.usefixtures("vllm_video")
@pytest.mark.parametrize("env_num_frames", [None, "8"])
async def test_nvdec_follows_the_model_sampler(
    monkeypatch,
    video_backend,
    total,
    source_fps,
    model_sampled,
    expected_frames,
    env_num_frames,
):
    """H.264/H.265 on NVDEC get the frames the model sampler would feed."""
    monkeypatch.delenv("DYN_MM_VIDEO_NUM_FRAMES", raising=False)
    if env_num_frames is not None:
        monkeypatch.setenv("DYN_MM_VIDEO_NUM_FRAMES", env_num_frames)
    loader = VideoLoader(video_backend=video_backend)
    media_io = loader._create_vllm_video_io(
        {"uniform_sampling": False} if env_num_frames else None
    )
    monkeypatch.setattr(video_loader_module, "probe_video_codec", lambda b: "h264")
    monkeypatch.setattr(video_loader_module, "should_use_nvdec", lambda c: True)
    selected = {}

    def _decode(
        content,
        num_frames,
        fps,
        select_indices=None,
        pad_to_even=False,
        max_decoded_bytes=None,
        prepare_source_fps=None,
        charge_decoded_bytes=None,
        pad_indices=False,
    ):
        if select_indices is None:
            indices = list(range(num_frames))
        else:
            indices = selected["indices"] = select_indices(total, source_fps)
        count = len(indices) + (pad_to_even and len(indices) & 1)
        metadata_indices = indices + (
            [indices[-1]] if pad_indices and count > len(indices) else []
        )
        return np.zeros((count, 2, 2, 3), dtype=np.uint8), {
            "frames_indices": metadata_indices
        }

    monkeypatch.setattr(video_loader_module, "decode_video_nvdec", _decode)

    frames, metadata = await loader._decode_video_bytes(
        b"h264-bytes", media_io, request_sampling=media_io._dynamo_explicit_sampling
    )

    if model_sampled:
        expected = type(media_io.video_loader).compute_frames_index_to_sample(
            VideoSourceMetadata(total, source_fps, total / source_fps),
            VideoTargetMetadata(32, 2, 300),
        )
        assert selected["indices"] == expected
    else:
        assert "indices" not in selected
    assert frames.shape[0] == expected_frames
    if video_backend == "clef_omni":
        assert len(metadata["frames_indices"]) == 42
        assert metadata["frames_indices"][-2:] == [600, 600]


@pytest.mark.vllm
@pytest.mark.multimodal
@pytest.mark.parametrize(
    "env_num_frames,env_backend,request_kwargs,expected_num_frames",
    [
        (None, None, {"num_frames": 4}, 4),
        (None, None, {"fps": 0.5}, 32),
        (None, None, {"fps": -1}, 32),
        (None, None, {"num_frames": -1}, 32),
        ("4", "qwen3_vl", None, 4),
    ],
)
@pytest.mark.asyncio
@pytest.mark.usefixtures("vllm_video")
async def test_fixed_frame_count_keeps_nvdec_uniform(
    monkeypatch, env_num_frames, env_backend, request_kwargs, expected_num_frames
):
    if env_num_frames is None:
        monkeypatch.delenv("DYN_MM_VIDEO_NUM_FRAMES", raising=False)
    else:
        monkeypatch.setenv("DYN_MM_VIDEO_NUM_FRAMES", env_num_frames)
    if env_backend is None:
        monkeypatch.delenv("VLLM_VIDEO_LOADER_BACKEND", raising=False)
    else:
        monkeypatch.setenv("VLLM_VIDEO_LOADER_BACKEND", env_backend)
    monkeypatch.setattr(video_loader_module, "probe_video_codec", lambda b: "h264")
    monkeypatch.setattr(video_loader_module, "should_use_nvdec", lambda c: True)
    monkeypatch.setattr(
        video_loader_module,
        "read_local_media_bytes",
        AsyncMock(return_value=b"h264-bytes"),
    )
    requested = {}

    def _decode(content, **kwargs):
        requested.update(kwargs)
        return np.zeros((kwargs["num_frames"], 2, 2, 3), dtype=np.uint8), {}

    monkeypatch.setattr(video_loader_module, "decode_video_nvdec", _decode)
    loader = VideoLoader(url_policy=UrlValidationPolicy(), video_backend="qwen3_vl")

    frames, _ = await loader._load_video_with_vllm(
        "data:video/mp4;base64,Zm9v", request_kwargs
    )

    assert "select_indices" not in requested
    assert requested["num_frames"] == expected_num_frames
    assert requested["fps"] == (request_kwargs or {}).get("fps", -1)
    assert frames.shape[0] == expected_num_frames


@pytest.mark.vllm
@pytest.mark.multimodal
@pytest.mark.usefixtures("vllm_video")
def test_nvdec_selector_ignores_software_decoder_options(monkeypatch):
    """``seek_mode`` belongs to torchcodec; NVDEC still follows the model."""
    monkeypatch.delenv("DYN_MM_VIDEO_NUM_FRAMES", raising=False)
    loader = VideoLoader(video_backend="qwen3_vl")
    media_io = loader._create_vllm_video_io({"seek_mode": "exact"})

    select = loader._model_frame_selector(media_io)

    assert len(select(600, 30.0)) == 40


@pytest.mark.vllm
@pytest.mark.multimodal
@pytest.mark.asyncio
@pytest.mark.usefixtures("vllm_video")
async def test_model_sampled_video_over_the_byte_limit_is_413(monkeypatch):
    monkeypatch.delenv("DYN_MM_VIDEO_NUM_FRAMES", raising=False)
    loader = VideoLoader(video_backend="qwen3_vl", max_decoded_bytes=1000)
    media_io = loader._create_vllm_video_io()
    monkeypatch.setattr(video_loader_module, "probe_video_codec", lambda b: "h264")
    monkeypatch.setattr(video_loader_module, "should_use_nvdec", lambda c: True)
    software = []
    monkeypatch.setattr(media_io, "load_bytes", software.append)
    requested = {}

    def _decode(content, **kwargs):
        requested.update(kwargs)
        raise video_loader_module.DecodedVideoTooLargeError("too large")

    monkeypatch.setattr(video_loader_module, "decode_video_nvdec", _decode)

    with pytest.raises(HttpStatusError) as excinfo:
        await loader._decode_video_bytes(b"h264-bytes", media_io)

    assert excinfo.value.status == 413
    assert requested["max_decoded_bytes"] == 1000
    # Software decode would allocate the same frames: no fallback.
    assert software == []


class _RecordingMediaIO:
    """Stub for vLLM's VideoMediaIO: records load_bytes calls."""

    def __init__(self, frames):
        self.result = (frames, {"fps": 1.0})
        self.calls: list[bytes] = []
        self.video_loader = SimpleNamespace()

    def load_bytes(self, content: bytes):
        self.calls.append(content)
        return self.result


class _ImportErrorMediaIO:
    """Stub reproducing vLLM's lazy cv2 import failure on a stripped image."""

    def load_bytes(self, content: bytes):
        raise ModuleNotFoundError("No module named 'cv2'", name="cv2")


@pytest.mark.asyncio
async def test_decode_video_bytes_missing_decoder_is_actionable(
    monkeypatch, carrier_imports
):
    """A bare `No module named 'cv2'` must become the actionable codec error.

    Reproduced on a real runtime image before this existed: the user-visible
    text was `Failed to load video from ...: No module named 'cv2'` -- no
    codec, no remedy.
    """
    loader = VideoLoader()
    monkeypatch.setattr(video_loader_module, "probe_video_codec", lambda b: "vp9")
    monkeypatch.setattr(video_loader_module, "should_use_nvdec", lambda c: False)
    # cv2 genuinely absent, independent of what the test machine has installed.
    carrier_imports()

    with pytest.raises(MissingMediaDecoderError) as exc_info:
        await loader._decode_video_bytes(b"vp9-bytes", _ImportErrorMediaIO())

    msg = str(exc_info.value)
    assert "'vp9'" in msg  # names the codec
    assert VALIDATED_SPECS["opencv-python-headless"] in msg  # bounded spec
    assert "pip install" in msg
    assert "cv2" in msg


class _SystemErrorMediaIO:
    """What a cv2 with no video backend does: fail inside VideoCapture."""

    def load_bytes(self, content: bytes):
        raise SystemError(
            "<class 'cv2.VideoCapture'> returned a result with an exception set"
        )


@pytest.mark.asyncio
async def test_decode_video_bytes_backendless_cv2_is_actionable(
    monkeypatch, carrier_imports
):
    """Translate codec-free OpenCV failures into actionable decoder guidance."""
    loader = VideoLoader()
    monkeypatch.setattr(video_loader_module, "probe_video_codec", lambda b: "vp9")
    monkeypatch.setattr(video_loader_module, "should_use_nvdec", lambda c: False)
    monkeypatch.setattr(video_loader_module, "_cv2_lacks_video_backend", lambda: True)

    carrier_imports(present=("cv2",))
    monkeypatch.setattr(
        codec_errors.importlib.metadata, "version", lambda p: "5.0.0.93"
    )

    with pytest.raises(MissingMediaDecoderError) as exc_info:
        await loader._decode_video_bytes(b"vp9-bytes", _SystemErrorMediaIO())

    msg = str(exc_info.value)
    assert "'vp9'" in msg
    assert "opencv-python-headless==5.0.0.93" in msg
    assert "--force-reinstall" in msg
    assert "video backend" in msg


class _FailedOpenMediaIO:
    """What OpenCV's own video backend raises when VideoCapture opens nothing."""

    def load_bytes(self, content: bytes):
        raise ValueError("Could not open video stream")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "media_io",
    [_ImportErrorMediaIO(), _SystemErrorMediaIO(), _FailedOpenMediaIO()],
    ids=["import", "system", "failed-open"],
)
async def test_undetected_codec_is_client_unsupported_media(monkeypatch, media_io):
    """A non-video payload has no codec. That is client input, not a missing decoder.

    The shipped vLLM image has OpenCV without a video backend, so the same
    failure used to become ``MissingMediaDecoderError`` and HTTP 500. A probed
    codec such as VP9 still takes that path.
    """
    loader = VideoLoader()
    monkeypatch.setattr(video_loader_module, "probe_video_codec", lambda b: None)
    monkeypatch.setattr(video_loader_module, "should_use_nvdec", lambda c: False)
    monkeypatch.setattr(video_loader_module, "_cv2_lacks_video_backend", lambda: True)

    with pytest.raises(HttpStatusError) as exc_info:
        await loader._decode_video_bytes(b"not-a-video", media_io)

    assert exc_info.value.status == 415
    assert exc_info.value.message == "Unsupported video media"


# ISO-BMFF with an MPEG-4 Part 2 brand. No H.264/HEVC/AV1/VP8/VP9 marker.
_MP4V_CONTAINER = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 8
# FLV v1 and the ASF header GUID. The probe names neither flv1 nor WMV2.
_FLV_CONTAINER = b"FLV\x01" + b"\x00" * 8
_ASF_CONTAINER = bytes.fromhex("3026b2758e66cf11a6d900aa0062ce6c") + b"\x00" * 8
_UNNAMED_CONTAINERS = [
    pytest.param(_MP4V_CONTAINER, id="mp4"),
    pytest.param(_FLV_CONTAINER, id="flv"),
    pytest.param(_ASF_CONTAINER, id="asf"),
]


@pytest.mark.asyncio
async def test_failed_open_non_video_is_unsupported_with_backend(monkeypatch):
    """OpenCV can have a video backend and still fail to open a non-video."""
    loader = VideoLoader()
    monkeypatch.setattr(video_loader_module, "probe_video_codec", lambda b: None)
    monkeypatch.setattr(video_loader_module, "should_use_nvdec", lambda c: False)
    monkeypatch.setattr(video_loader_module, "_cv2_lacks_video_backend", lambda: False)

    with pytest.raises(HttpStatusError) as exc_info:
        await loader._decode_video_bytes(
            b"not-a-video", _FailedOpenMediaIO(), "https://example.com/x.mp4"
        )

    assert exc_info.value.status == 415
    assert exc_info.value.url == "https://example.com/x.mp4"
    assert exc_info.value.message == "Unsupported video media"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "media_io",
    [_ImportErrorMediaIO(), _FailedOpenMediaIO()],
    ids=["import", "failed-open"],
)
@pytest.mark.parametrize("content", _UNNAMED_CONTAINERS)
async def test_known_container_without_codec_stays_missing_decoder(
    monkeypatch, media_io, content, carrier_imports
):
    """A real container whose codec the probe does not name stays a missing decoder."""
    loader = VideoLoader()
    monkeypatch.setattr(video_loader_module, "probe_video_codec", lambda b: None)
    monkeypatch.setattr(video_loader_module, "should_use_nvdec", lambda c: False)
    monkeypatch.setattr(video_loader_module, "_cv2_lacks_video_backend", lambda: True)
    carrier_imports(present=("cv2",))
    monkeypatch.setattr(
        codec_errors.importlib.metadata, "version", lambda p: "5.0.0.93"
    )

    with pytest.raises(MissingMediaDecoderError) as exc_info:
        await loader._decode_video_bytes(content, media_io)

    assert "undetected codec" in str(exc_info.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("content", _UNNAMED_CONTAINERS)
async def test_known_container_failed_open_with_backend_is_not_415(
    monkeypatch, content
):
    """A real container OpenCV cannot open is not reported as non-video."""
    loader = VideoLoader()
    monkeypatch.setattr(video_loader_module, "probe_video_codec", lambda b: None)
    monkeypatch.setattr(video_loader_module, "should_use_nvdec", lambda c: False)
    monkeypatch.setattr(video_loader_module, "_cv2_lacks_video_backend", lambda: False)

    with pytest.raises(ValueError, match="Could not open video stream"):
        await loader._decode_video_bytes(content, _FailedOpenMediaIO())


@pytest.mark.asyncio
async def test_unsupported_video_reaches_batch_as_415(monkeypatch, caplog):
    """The 415 survives load_video and the batch aggregate."""
    loader = VideoLoader()
    monkeypatch.setattr(video_loader_module, "probe_video_codec", lambda b: None)
    monkeypatch.setattr(video_loader_module, "should_use_nvdec", lambda c: False)
    monkeypatch.setattr(video_loader_module, "_cv2_lacks_video_backend", lambda: False)

    async def _load(url, media_io_kwargs=None):
        return await loader._decode_video_bytes(
            b"not-a-video", _FailedOpenMediaIO(), url
        )

    loader._load_video_with_vllm = _load  # type: ignore[method-assign]

    with caplog.at_level(logging.DEBUG):
        with pytest.raises(HttpStatusError) as exc_info:
            await loader.load_video_batch([{"Url": "https://example.com/clip.mp4"}])

    assert exc_info.value.status == 415
    assert "URL rejected loading video" not in caplog.text
    assert "Unsupported video loading: 'https://example.com/clip.mp4'" in caplog.text
    assert "Rejecting non-video input supplied as video" in caplog.text
    assert "Could not open video stream" in caplog.text


@pytest.mark.parametrize(
    ("data", "is_container"),
    [
        (b"\x00\x00\x00\x18ftypmp42", True),
        (b"\x1a\x45\xdf\xa3" + b"\x00" * 4, True),
        (b"RIFF" + b"\x00\x00\x00\x00" + b"AVI ", True),
        (b"OggS" + b"\x00" * 4, True),
        (b"\x00\x00\x01\xba" + b"\x00" * 4, True),
        (b"FLV\x01" + b"\x00" * 4, True),
        (bytes.fromhex("3026b2758e66cf11a6d900aa0062ce6c"), True),
        (b"\x47" + b"\x00" * 187 + b"\x47" + b"\x00" * 187 + b"\x47", True),
        (b"not-a-video", False),
        (b"FLV not a file", False),
        (b"RIFF" + b"\x00\x00\x00\x00" + b"WAVE", False),
        (b"\x47just-a-letter", False),
    ],
    ids=[
        "ftyp",
        "ebml",
        "avi",
        "ogg",
        "mpegps",
        "flv",
        "asf",
        "mpegts",
        "bytes",
        "flv-text",
        "wav",
        "letter-g",
    ],
)
def test_video_container_signatures(data, is_container):
    assert video_loader_module._has_video_container(data) is is_container


@pytest.mark.asyncio
async def test_decode_video_bytes_failed_open_value_error_is_actionable(
    monkeypatch, carrier_imports
):
    """Translate OpenCV failed-open errors when its video backend is absent."""
    loader = VideoLoader()
    monkeypatch.setattr(video_loader_module, "probe_video_codec", lambda b: "vp9")
    monkeypatch.setattr(video_loader_module, "should_use_nvdec", lambda c: False)
    monkeypatch.setattr(video_loader_module, "_cv2_lacks_video_backend", lambda: True)

    carrier_imports(present=("cv2",))
    monkeypatch.setattr(
        codec_errors.importlib.metadata, "version", lambda p: "5.0.0.93"
    )

    with pytest.raises(MissingMediaDecoderError) as exc_info:
        await loader._decode_video_bytes(b"vp9-bytes", _FailedOpenMediaIO())

    msg = str(exc_info.value)
    assert "'vp9'" in msg
    assert "opencv-python-headless==5.0.0.93" in msg
    assert "--force-reinstall" in msg
    assert "video backend" in msg


class _InitErrorMediaIO:
    """What a lazily initialised cv2 raises when its own libraries fail to load."""

    def load_bytes(self, content: bytes):
        raise OSError("cv2: libavcodec.so.60: cannot open shared object file")


@pytest.mark.asyncio
async def test_decode_video_bytes_cv2_os_error_is_actionable(
    monkeypatch, carrier_imports
):
    """Keep the remedy visible when cv2 initialisation fails inside the decode."""
    loader = VideoLoader()
    monkeypatch.setattr(video_loader_module, "probe_video_codec", lambda b: "vp9")
    monkeypatch.setattr(video_loader_module, "should_use_nvdec", lambda c: False)
    monkeypatch.setattr(video_loader_module, "_cv2_lacks_video_backend", lambda: True)

    carrier_imports(present=("cv2",))
    monkeypatch.setattr(
        codec_errors.importlib.metadata, "version", lambda p: "5.0.0.93"
    )

    with pytest.raises(MissingMediaDecoderError) as exc_info:
        await loader._decode_video_bytes(b"vp9-bytes", _InitErrorMediaIO())

    msg = str(exc_info.value)
    assert "'vp9'" in msg
    assert "opencv-python-headless==5.0.0.93" in msg
    assert "--force-reinstall" in msg


@pytest.mark.asyncio
async def test_unrelated_os_error_is_not_blamed_on_opencv(monkeypatch):
    """An I/O failure that never mentions the carrier keeps its own error."""
    loader = VideoLoader()
    monkeypatch.setattr(video_loader_module, "probe_video_codec", lambda b: "vp9")
    monkeypatch.setattr(video_loader_module, "should_use_nvdec", lambda c: False)
    monkeypatch.setattr(video_loader_module, "_cv2_lacks_video_backend", lambda: True)

    class _DiskFullMediaIO:
        def load_bytes(self, content: bytes):
            raise OSError("[Errno 28] No space left on device: '/tmp/clip.mp4'")

    with pytest.raises(OSError, match="No space left"):
        await loader._decode_video_bytes(b"vp9-bytes", _DiskFullMediaIO())


@pytest.mark.asyncio
async def test_backendless_cv2_does_not_pre_empt_a_working_decode(monkeypatch):
    """Allow configured video backends to decode before checking OpenCV."""
    loader = VideoLoader()
    monkeypatch.setattr(video_loader_module, "probe_video_codec", lambda b: "vp9")
    monkeypatch.setattr(video_loader_module, "should_use_nvdec", lambda c: False)
    monkeypatch.setattr(video_loader_module, "_cv2_lacks_video_backend", lambda: True)

    frames = np.zeros((2, 4, 4, 3), dtype=np.uint8)

    class _WorkingMediaIO:
        def load_bytes(self, content: bytes):
            return frames, {"frames_indices": [0, 1]}

    decoded, metadata = await loader._decode_video_bytes(
        b"vp9-bytes", _WorkingMediaIO()
    )
    assert decoded is frames
    assert metadata == {"frames_indices": [0, 1]}


@pytest.mark.asyncio
async def test_other_backend_import_error_is_not_blamed_on_opencv(monkeypatch):
    """Preserve import errors from other video backends."""
    loader = VideoLoader()
    monkeypatch.setattr(video_loader_module, "probe_video_codec", lambda b: "vp9")
    monkeypatch.setattr(video_loader_module, "should_use_nvdec", lambda c: False)

    class _PyAvMediaIO:
        def load_bytes(self, content: bytes):
            raise ModuleNotFoundError("No module named 'av'", name="av")

    with pytest.raises(ModuleNotFoundError, match="'av'"):
        await loader._decode_video_bytes(b"vp9-bytes", _PyAvMediaIO())


@pytest.mark.asyncio
async def test_other_backend_system_error_is_not_blamed_on_opencv(monkeypatch):
    """Preserve other backend failures even when OpenCV lacks video support."""
    loader = VideoLoader()
    monkeypatch.setattr(video_loader_module, "probe_video_codec", lambda b: "vp9")
    monkeypatch.setattr(video_loader_module, "should_use_nvdec", lambda c: False)
    monkeypatch.setattr(video_loader_module, "_cv2_lacks_video_backend", lambda: True)

    class _OtherBackendMediaIO:
        def load_bytes(self, content: bytes):
            raise SystemError("torchcodec decoder failed to initialise")

    with pytest.raises(SystemError, match="torchcodec"):
        await loader._decode_video_bytes(b"vp9-bytes", _OtherBackendMediaIO())


@pytest.mark.asyncio
async def test_unrelated_system_error_keeps_its_own_message(monkeypatch):
    """A SystemError from anywhere else must not be blamed on the codec."""
    loader = VideoLoader()
    monkeypatch.setattr(video_loader_module, "probe_video_codec", lambda b: "vp9")
    monkeypatch.setattr(video_loader_module, "should_use_nvdec", lambda c: False)
    monkeypatch.setattr(video_loader_module, "_cv2_lacks_video_backend", lambda: False)

    with pytest.raises(SystemError, match="VideoCapture"):
        await loader._decode_video_bytes(b"vp9-bytes", _SystemErrorMediaIO())


def test_cv2_lacks_video_backend_is_false_when_cv2_absent(monkeypatch):
    """An absent cv2 is not this case: the ImportError path names it better."""
    video_loader_module._cv2_lacks_video_backend.cache_clear()
    monkeypatch.setitem(sys.modules, "cv2", None)
    try:
        assert video_loader_module._cv2_lacks_video_backend() is False
    finally:
        video_loader_module._cv2_lacks_video_backend.cache_clear()


@pytest.mark.asyncio
async def test_load_video_batch_preserves_missing_decoder_error():
    """The batch aggregate wraps failures in a generic Exception; the
    missing-decoder type must survive it (review finding)."""
    loader = VideoLoader()
    err = video_loader_module.video_decoder_missing(
        "vllm", "opencv-python-headless", "cv2", "vp9"
    )
    loader.load_video = AsyncMock(side_effect=err)  # type: ignore[method-assign]

    with pytest.raises(MissingMediaDecoderError) as exc_info:
        await loader.load_video_batch([{"Url": "https://example.com/x.mp4"}])

    assert exc_info.value is err


@pytest.mark.asyncio
async def test_load_video_preserves_missing_decoder_error(monkeypatch):
    """The generic ValueError wrap must not erase the decoder-missing type.

    A missing decoder is deployment configuration, not a bad request, so it
    must not degrade into the ValueError that handlers map to a client error.
    """
    loader = VideoLoader()
    err = video_loader_module.video_decoder_missing(
        "vllm", "opencv-python-headless", "cv2", "vp9"
    )
    loader._load_video_with_vllm = AsyncMock(  # type: ignore[method-assign]
        side_effect=err
    )

    with pytest.raises(MissingMediaDecoderError) as exc_info:
        await loader.load_video("https://example.com/x.mp4")

    assert exc_info.value is err


@pytest.mark.asyncio
async def test_load_video_preserves_a_configuration_error(monkeypatch):
    """An operator fault must not reach the client as a 4xx.

    Same reasoning as the audio loader: the generic ``except Exception`` there
    rewrites unknown errors as ``ValueError``, which maps to ``InvalidArgument``.
    """
    from dynamo.common.multimodal.video_loader import VideoLoader

    loader = VideoLoader.__new__(VideoLoader)

    async def _boom(*args, **kwargs):
        raise HttpConfigurationError("egress proxy is not trusted")

    monkeypatch.setattr(loader, "_load_video_with_vllm", _boom, raising=False)

    with pytest.raises(HttpConfigurationError) as excinfo:
        await loader.load_video("https://example.com/v.mp4")

    assert not isinstance(excinfo.value, ValueError)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "result",
    [
        RuntimeError("Invalid data found when processing input"),
        (np.empty((0, 2, 2, 3), dtype=np.uint8), {}),
    ],
    ids=["decode_error", "empty_clip"],
)
async def test_load_video_failure_keeps_signed_url_out(result, caplog):
    url = _SIGNED_URL.format(name="clip.mp4")
    loader = VideoLoader()
    mock = AsyncMock(side_effect=result) if isinstance(result, Exception) else None
    loader._load_video_with_vllm = mock or AsyncMock(  # type: ignore[method-assign]
        return_value=result
    )

    with caplog.at_level(logging.DEBUG), pytest.raises(ValueError) as exc_info:
        await loader.load_video(url)

    assert _SIGNATURE not in str(exc_info.value)
    assert _SIGNATURE not in caplog.text
    assert "bucket.s3.amazonaws.com/clip.mp4" in str(exc_info.value)


@pytest.mark.asyncio
async def test_load_video_batch_failure_keeps_signed_url_out(caplog):
    url = _SIGNED_URL.format(name="clip.mp4")
    loader = VideoLoader()
    loader._load_video_with_vllm = AsyncMock(  # type: ignore[method-assign]
        side_effect=RuntimeError("Invalid data found when processing input")
    )

    with caplog.at_level(logging.DEBUG), pytest.raises(Exception) as exc_info:
        await loader.load_video_batch([{"Url": url}])

    # The old batch line cut the URL at 80 characters, which kept the start of
    # the query; the signature itself sits further along.
    for text in (str(exc_info.value), caplog.text):
        assert _SIGNATURE not in text
        assert "X-Amz-" not in text


@pytest.mark.vllm
@pytest.mark.multimodal
@pytest.mark.asyncio
@pytest.mark.usefixtures("vllm_video")
async def test_video_batch_shares_budget_and_releases_failed_decode(monkeypatch):
    monkeypatch.delenv("DYN_MM_VIDEO_NUM_FRAMES", raising=False)
    loader = VideoLoader(video_backend="qwen3_vl", max_decoded_bytes=100)
    monkeypatch.setattr(video_loader_module, "probe_video_codec", lambda data: "h264")
    monkeypatch.setattr(video_loader_module, "should_use_nvdec", lambda codec: True)
    monkeypatch.setattr(
        video_loader_module, "read_local_media_bytes", AsyncMock(return_value=b"video")
    )
    seen = []

    def decode(content, **kwargs):
        charge = kwargs["charge_decoded_bytes"]
        seen.append(charge.__self__.request)
        charge(60)
        return np.zeros((1, 4, 5, 3), dtype=np.uint8), {}

    monkeypatch.setattr(video_loader_module, "decode_video_nvdec", decode)
    with pytest.raises(HttpStatusError) as excinfo:
        await loader.load_video_batch([{"Url": "data:video/mp4;base64,eA=="}] * 2)
    assert excinfo.value.status == 413
    assert seen[0] is seen[1]
    assert seen[0].used == 60

    media_io = loader._create_vllm_video_io()
    budget = media_io.image_io.decoded_budget

    def fails_after_charge(content, **kwargs):
        kwargs["charge_decoded_bytes"](60)
        raise RuntimeError("decoder failed")

    def software(content):
        budget.charge(80)
        return np.zeros((1, 4, 5, 3), dtype=np.uint8), {}

    monkeypatch.setattr(video_loader_module, "decode_video_nvdec", fails_after_charge)
    monkeypatch.setattr(media_io, "load_bytes", software)
    await loader._decode_video_bytes(b"video", media_io)
    assert budget.request.used == 80


@pytest.mark.parametrize(
    "backend,total,fps,expected",
    [
        ("qwen3_vl", 600, 0, 50),
        ("clef_omni", 11550, 30, None),
        ("qwen2_vl", 1, 30, 1),
        ("opencv_dynamic", 6, 30, 6),
        ("glmga", 6, 30, 6),
        ("glm46v", 2, 30, 2),
        ("glm5next", 6, 30, 6),
    ],
)
@pytest.mark.vllm
@pytest.mark.multimodal
@pytest.mark.usefixtures("vllm_video")
@pytest.mark.asyncio
async def test_nvdec_uses_model_preparation_and_validation(
    monkeypatch, backend, total, fps, expected
):
    monkeypatch.delenv("DYN_MM_VIDEO_NUM_FRAMES", raising=False)

    class Decoder:
        def __init__(self, *args, **kwargs):
            pass

        def __len__(self):
            return total

        def get_fps(self):
            return fps

        def __getitem__(self, index):
            return np.full((2, 2, 3), index % 256, dtype=np.uint8)

    monkeypatch.setitem(
        sys.modules,
        "PyNvVideoCodec",
        SimpleNamespace(
            SimpleDecoder=Decoder, OutputColorType=SimpleNamespace(RGB="RGB")
        ),
    )
    monkeypatch.setattr(video_loader_module, "probe_video_codec", lambda _: "h264")
    monkeypatch.setattr(video_loader_module, "should_use_nvdec", lambda _: True)
    loader = VideoLoader(video_backend=backend)
    media_io = loader._create_vllm_video_io()

    def no_software(content):
        raise AssertionError("sampler validation must not reach software decoding")

    monkeypatch.setattr(media_io, "load_bytes", no_software)
    if expected is None:
        with pytest.raises(HttpStatusError) as excinfo:
            await loader._decode_video_bytes(b"video", media_io)
        assert excinfo.value.status == 400
    else:
        frames, metadata = await loader._decode_video_bytes(b"video", media_io)
        assert frames.shape[0] == expected
        assert metadata["fps"] == (fps or 24)
        assert len(metadata["frames_indices"]) == expected


@pytest.mark.vllm
@pytest.mark.multimodal
@pytest.mark.asyncio
@pytest.mark.timeout(10)
@pytest.mark.usefixtures("vllm_video")
@pytest.mark.parametrize("decode_fails", [False, True])
async def test_cancelled_decode_keeps_budget_until_thread_finishes(
    monkeypatch, decode_fails
):
    loader = VideoLoader(max_decoded_bytes=100)
    media_io = loader._create_vllm_video_io()
    budget = media_io.image_io.decoded_budget
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    finish = threading.Event()
    released = asyncio.Event()
    original_release = budget.release

    def release():
        original_release()
        loop.call_soon_threadsafe(released.set)

    monkeypatch.setattr(budget, "release", release)
    monkeypatch.setattr(video_loader_module, "probe_video_codec", lambda _: "h264")
    monkeypatch.setattr(video_loader_module, "should_use_nvdec", lambda _: True)

    def decode(content, **kwargs):
        kwargs["charge_decoded_bytes"](60)
        loop.call_soon_threadsafe(started.set)
        assert finish.wait(5)
        if decode_fails:
            raise RuntimeError("decode failed after cancellation")
        return np.zeros((1, 4, 5, 3), dtype=np.uint8), {}

    monkeypatch.setattr(video_loader_module, "decode_video_nvdec", decode)
    software = AsyncMock()
    monkeypatch.setattr(media_io, "load_bytes", software)
    task = asyncio.create_task(loader._decode_video_bytes(b"video", media_io))
    try:
        await asyncio.wait_for(started.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert budget.request.used == 60
        with pytest.raises(video_loader_module.DecodedVideoTooLargeError):
            budget.request.charge(60)
    finally:
        finish.set()
        await asyncio.wait_for(released.wait(), 5)
    assert budget.request.used == 0
    software.assert_not_called()


@pytest.mark.vllm
@pytest.mark.multimodal
@pytest.mark.asyncio
@pytest.mark.timeout(10)
@pytest.mark.usefixtures("vllm_video")
async def test_cancelled_batch_does_not_start_queued_decode(monkeypatch):
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    queued = asyncio.Event()
    finish = threading.Event()
    run_in_executor = loop.run_in_executor
    loader = VideoLoader(max_decoded_bytes=100)
    monkeypatch.setattr(
        video_loader_module, "read_local_media_bytes", AsyncMock(return_value=b"video")
    )
    monkeypatch.setattr(video_loader_module, "probe_video_codec", lambda _: "h264")
    monkeypatch.setattr(video_loader_module, "should_use_nvdec", lambda _: True)
    decode = Mock()
    monkeypatch.setattr(video_loader_module, "decode_video_nvdec", decode)

    def occupy_executor():
        loop.call_soon_threadsafe(started.set)
        assert finish.wait(5)

    with ThreadPoolExecutor(max_workers=1) as executor:
        blocker = run_in_executor(executor, occupy_executor)
        await asyncio.wait_for(started.wait(), 2)

        def submit(_executor, function, *args):
            future = run_in_executor(executor, function, *args)
            queued.set()
            return future

        monkeypatch.setattr(loop, "run_in_executor", submit)
        task = asyncio.create_task(
            loader.load_video_batch([{"Url": "data:video/mp4;base64,eA=="}])
        )
        try:
            await asyncio.wait_for(queued.wait(), 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            finish.set()
            await asyncio.wait_for(blocker, 2)
            await asyncio.wait_for(run_in_executor(executor, lambda: None), 2)
    decode.assert_not_called()


@pytest.mark.vllm
@pytest.mark.multimodal
@pytest.mark.asyncio
@pytest.mark.usefixtures("vllm_video")
async def test_nvdec_preserves_nemotron_audio_source(monkeypatch):
    monkeypatch.delenv("DYN_MM_VIDEO_NUM_FRAMES", raising=False)
    loader = VideoLoader(video_io_defaults={"video_backend": "nemotron_vl"})
    monkeypatch.setattr(video_loader_module, "probe_video_codec", lambda _: "h264")
    monkeypatch.setattr(video_loader_module, "should_use_nvdec", lambda _: True)
    monkeypatch.setattr(
        video_loader_module,
        "decode_video_nvdec",
        lambda content, **kwargs: (np.zeros((1, 2, 2, 3), dtype=np.uint8), {}),
    )
    _, metadata = await loader._decode_video_bytes(
        b"encoded-video-with-audio", loader._create_vllm_video_io()
    )
    assert metadata["original_video_bytes"] == b"encoded-video-with-audio"


@pytest.mark.vllm
@pytest.mark.multimodal
@pytest.mark.usefixtures("vllm_video")
@pytest.mark.parametrize("requested_backend", [None, "pynvvideocodec"])
@pytest.mark.parametrize("configured_backend", ["opencv", "pynvvideocodec"])
def test_explicit_frames_use_the_configured_reader(
    monkeypatch, requested_backend, configured_backend
):
    monkeypatch.delenv("DYN_MM_VIDEO_NUM_FRAMES", raising=False)
    getattr_env = vllm_envs.__getattr__
    monkeypatch.setattr(
        vllm_envs, "__getattr__", getattr(getattr_env, "__wrapped__", getattr_env)
    )
    monkeypatch.setenv("VLLM_VIDEO_LOADER_BACKEND", configured_backend)
    loader = VideoLoader(video_backend="qwen3_vl")
    media_io = loader._create_vllm_video_io(
        {"num_frames": 4, "video_backend": requested_backend}
    )
    assert media_io.num_frames == 4
    expected = video_loader_module.vllm_video.VIDEO_LOADER_REGISTRY.name2class[
        configured_backend
    ]
    assert type(media_io.video_loader) is expected
