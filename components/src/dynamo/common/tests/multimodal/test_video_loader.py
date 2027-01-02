# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import errno
import logging
import sys
import threading
import weakref
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from dynamo.common.http import HttpConfigurationError, HttpStatusError
from dynamo.common.http.url_validator import UrlValidationError, UrlValidationPolicy
from dynamo.common.multimodal import codec_errors
from dynamo.common.multimodal import video_loader as video_loader_module
from dynamo.common.multimodal.codec_errors import MissingMediaDecoderError
from dynamo.common.multimodal.video_loader import VideoLoader
from dynamo.common.utils.install_media_decoders import VALIDATED_SPECS

from dynamo.common.http.media_reference import DYN_MM_MAX_FILE_SIZE_MB  # isort: skip

pytestmark = [
    pytest.mark.unit,
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
]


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
    monkeypatch.setattr(loader, "_create_vllm_video_io", lambda kwargs=None: object())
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

    with pytest.raises(RuntimeError, match="enable_frontend_decoding=False"):
        await loader.load_video_batch([{"Decoded": {"shape": [1, 2, 2, 3]}}])


@pytest.mark.asyncio
async def test_load_video_batch_rejects_later_malformed_item_before_loading():
    loader = VideoLoader()
    loader.load_video = AsyncMock()  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="index 1"):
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


@pytest.mark.parametrize("error_type", [MemoryError, asyncio.CancelledError])
def test_failed_batch_releases_sibling_frames(monkeypatch, error_type):
    loader = VideoLoader()
    refs = []

    async def load(url, _):
        if url == "failed":
            raise error_type()
        frames = np.zeros((1, 2, 2, 3), dtype=np.uint8)
        refs.append(weakref.ref(frames))
        return frames, {}

    monkeypatch.setattr(loader, "load_video", load)
    # Keep the exception alive while checking the other video's frames.
    with pytest.raises(error_type) as _caught:
        asyncio.run(loader.load_video_batch([{"Url": "ok"}, {"Url": "failed"}]))
    assert refs[0]() is None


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
@pytest.mark.parametrize("error", [RuntimeError("nvdec session limit"), MemoryError()])
async def test_decode_video_bytes_falls_back_on_nvdec_failure(monkeypatch, error):
    loader = VideoLoader()
    frames = np.zeros((1, 2, 2, 3), dtype=np.uint8)
    monkeypatch.setattr(video_loader_module, "probe_video_codec", lambda b: "hevc")
    monkeypatch.setattr(video_loader_module, "should_use_nvdec", lambda c: True)

    decode = Mock(side_effect=error)
    monkeypatch.setattr(video_loader_module, "decode_video_nvdec", decode)
    media_io = _RecordingMediaIO(frames)

    result = await loader._decode_video_bytes(b"hevc-bytes", media_io)

    decode.assert_called_once()
    assert result is media_io.result  # NVDEC failure falls back, never raises
    assert media_io.calls == [b"hevc-bytes"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        MemoryError(),
        OSError(errno.EMFILE, "cv2: too many open files"),
        OSError(errno.ENFILE, "file table full"),
        OSError(errno.ENOMEM, "out of memory"),
    ],
)
async def test_video_resource_failure_reaches_batch(monkeypatch, failure):
    loader = VideoLoader()
    monkeypatch.setattr(video_loader_module, "should_use_nvdec", lambda _: False)
    monkeypatch.setattr(video_loader_module, "_cv2_lacks_video_backend", lambda: True)
    media_io = _RecordingMediaIO(None)
    media_io.load_bytes = Mock(side_effect=failure)
    monkeypatch.setattr(loader, "_create_vllm_video_io", lambda _: media_io)
    with pytest.raises(type(failure)) as exc:
        await loader.load_video_batch([{"Url": "data:video/mp4;base64,dmlkZW8="}])
    media_io.load_bytes.assert_called_once_with(b"video")
    assert exc.value is failure


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stage", "error", "software_error"),
    [
        ("should_use_nvdec", MemoryError(), ValueError("decode failed")),
        (
            "decode_video_nvdec",
            OSError(errno.EMFILE, "fd limit"),
            ValueError("decode failed"),
        ),
        ("decode_video_nvdec", MemoryError(), None),  # OpenCV returned no frames.
    ],
)
async def test_failed_software_retry_keeps_nvdec_error(
    monkeypatch, stage, error, software_error
):
    monkeypatch.setattr(video_loader_module, "should_use_nvdec", lambda _: True)
    monkeypatch.setattr(video_loader_module, stage, Mock(side_effect=error))
    media_io = _RecordingMediaIO(np.empty((0, 2, 2, 3), dtype=np.uint8))
    media_io.load_bytes = Mock(side_effect=software_error, return_value=media_io.result)

    with pytest.raises(type(error)) as raised:
        await VideoLoader()._decode_video_bytes(b"video", media_io)
    assert raised.value is error
    assert raised.value.__cause__ is software_error
    media_io.load_bytes.assert_called_once_with(b"video")


@pytest.mark.parametrize("outcome", ["success", "failure", "cancel"])
def test_software_retry_releases_video_input(monkeypatch, outcome):
    loader = VideoLoader()
    release = threading.Event()
    refs = []

    def decode(*args, **kwargs):
        raise MemoryError("NVDEC")

    async def fetch(*args, **kwargs):
        # Unlike bytes, a memoryview supports weak references.
        return memoryview(b"video")

    async def run():
        loop = asyncio.get_running_loop()
        started = asyncio.Event()

        def retry(content):
            refs.append(weakref.ref(content))
            if outcome == "failure":
                raise ValueError("software decode failed")
            if outcome == "cancel":
                loop.call_soon_threadsafe(started.set)
                release.wait(timeout=5)
            return np.zeros((1, 2, 2, 3), dtype=np.uint8), {}

        media_io = _RecordingMediaIO(None)
        media_io.load_bytes = retry
        monkeypatch.setattr(loader, "_create_vllm_video_io", lambda _: media_io)
        batch = loader.load_video_batch([{"Url": "data:video/mp4;base64,dmlkZW8="}])
        if outcome == "cancel":
            task = asyncio.create_task(batch)
            try:
                await asyncio.wait_for(started.wait(), timeout=5)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=5)
            finally:
                release.set()
        elif outcome == "failure":
            with pytest.raises(MemoryError, match="NVDEC"):
                await batch
        else:
            assert len(await batch) == 1

    monkeypatch.setattr(video_loader_module, "read_local_media_bytes", fetch)
    monkeypatch.setattr(video_loader_module, "probe_video_codec", lambda _: "h264")
    monkeypatch.setattr(video_loader_module, "should_use_nvdec", lambda _: True)
    monkeypatch.setattr(video_loader_module, "decode_video_nvdec", decode)
    # asyncio.run waits for the executor thread even though the task was cancelled.
    asyncio.run(run())
    assert refs[0]() is None


@pytest.mark.asyncio
async def test_software_retry_releases_recovered_frames(monkeypatch):
    # An executor future can hold the result independently of the loader.
    async def run_inline(func, *args, **kwargs):
        return func(*args, **kwargs)

    decode = Mock(side_effect=MemoryError)
    monkeypatch.setattr(video_loader_module.asyncio, "to_thread", run_inline)
    monkeypatch.setattr(video_loader_module, "should_use_nvdec", lambda _: True)
    monkeypatch.setattr(video_loader_module, "decode_video_nvdec", decode)
    media_io = _RecordingMediaIO(None)
    media_io.load_bytes = lambda _: (np.zeros((1, 2, 2, 3), dtype=np.uint8), {})

    result = await VideoLoader()._decode_video_bytes(b"video", media_io)
    frames = weakref.ref(result[0])
    del result
    assert frames() is None
    decode.assert_called_once()


@pytest.mark.asyncio
async def test_nvdec_frames_released_before_software_retry(monkeypatch):
    error = MemoryError("stack")
    refs = []
    live_at_retry = []

    def convert():
        frame = np.empty((4, 6, 3), dtype=np.uint8)
        refs.append(weakref.ref(frame))
        raise TypeError("DLPack")

    def decode(content, **kwargs):
        frames = np.empty((2, 4, 6, 3), dtype=np.uint8)
        refs.append(weakref.ref(frames))
        try:
            convert()
        except TypeError:
            raise error

    def retry(content):
        live_at_retry.extend(ref() is not None for ref in refs)
        raise ValueError("software failed")

    monkeypatch.setattr(video_loader_module, "should_use_nvdec", lambda _: True)
    monkeypatch.setattr(video_loader_module, "decode_video_nvdec", decode)
    media_io = _RecordingMediaIO(None)
    media_io.load_bytes = retry
    with pytest.raises(MemoryError) as raised:
        await VideoLoader()._decode_video_bytes(b"video", media_io)
    assert live_at_retry == [False, False]
    assert raised.value is error


class _RecordingMediaIO:
    """Stub for vLLM's VideoMediaIO: records load_bytes calls."""

    def __init__(self, frames):
        self.result = (frames, {"fps": 1.0})
        self.calls: list[bytes] = []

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
