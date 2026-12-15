# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for DynamoMediaConnector and its ImageLoader integration."""

import base64
import sys
import wave
from io import BytesIO
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from PIL import Image

import dynamo.common.multimodal.media_connector as media_connector_module
from dynamo.common.http import HttpStatusError
from dynamo.common.http.url_validator import MediaSizeError, UrlValidationError
from dynamo.common.multimodal.audio_loader import AudioLoader
from dynamo.common.multimodal.image_loader import ImageLoader

try:
    import vllm.multimodal.media.audio as vllm_audio_module
    from vllm.multimodal.media import VideoMediaIO
    from vllm.multimodal.media.audio import AudioMediaIO
    from vllm.multimodal.media.image import ImageMediaIO
    from vllm.utils.import_utils import PlaceholderModule
except ImportError:  # vLLM is optional here; the vllm-marked tests skip without it
    AudioMediaIO = None  # type: ignore[assignment,misc]
    ImageMediaIO = None  # type: ignore[assignment,misc]
    VideoMediaIO = None  # type: ignore[assignment,misc]

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


def _make_pil_image() -> Image.Image:
    return Image.new("RGB", (4, 4), color="blue")


@pytest.mark.vllm
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "client_error",
    [
        UrlValidationError("blocked host"),
        HttpStatusError(415, "Unsupported Media Type", "https://example.com/x.jpg"),
    ],
)
async def test_connector_does_not_fallback_on_client_error(client_error, monkeypatch):
    connector_class = getattr(media_connector_module, "DynamoMediaConnector", None)
    if connector_class is None:
        pytest.skip("vLLM is not installed")

    parent_fetch = AsyncMock()
    monkeypatch.setattr(connector_class.__mro__[1], "fetch_image_async", parent_fetch)
    connector = object.__new__(connector_class)
    connector.media_io_kwargs = {}
    connector.allowed_media_domains = None
    connector._image_loader = AsyncMock()
    connector._image_loader.load_image.side_effect = client_error

    with pytest.raises(type(client_error)) as exc_info:
        await connector.fetch_image_async("https://example.com/x.jpg")

    assert exc_info.value is client_error
    parent_fetch.assert_not_awaited()


@pytest.mark.vllm
@pytest.mark.asyncio
async def test_connector_applies_allowed_media_domains_to_images():
    """vLLM's --allowed-media-domains applies to images, which ImageLoader
    fetches, as it does to audio and video, which vLLM fetches."""
    connector_class = getattr(media_connector_module, "DynamoMediaConnector", None)
    if connector_class is None:
        pytest.skip("vLLM is not installed")

    connector = object.__new__(connector_class)
    connector.media_io_kwargs = {}
    connector.allowed_media_domains = ["example.com"]
    connector._image_loader = AsyncMock()
    connector._image_loader.load_image.return_value = _make_pil_image()

    with pytest.raises(ValueError, match="allowed domains"):
        await connector.fetch_image_async("http://169.254.169.254/latest/meta-data/")
    connector._image_loader.load_image.assert_not_awaited()

    image = await connector.fetch_image_async("https://example.com/x.jpg")
    assert image.size == (4, 4)
    # data: URLs have no domain, so the allowlist does not apply.
    await connector.fetch_image_async("data:image/png;base64,AAAA")


@pytest.mark.vllm
@pytest.mark.asyncio
@pytest.mark.parametrize("fetch", ["fetch_audio_async", "fetch_video_async"])
async def test_connector_rejects_remote_urls_when_disabled(fetch, monkeypatch):
    connector_class = getattr(media_connector_module, "DynamoMediaConnector", None)
    if connector_class is None:
        pytest.skip("vLLM is not installed")

    monkeypatch.setenv("DYN_MM_ALLOW_REMOTE_URLS", "0")
    parent_load = AsyncMock()
    monkeypatch.setattr(connector_class.__mro__[1], "load_from_url_async", parent_load)
    connector = object.__new__(connector_class)
    connector.media_io_kwargs = {}
    connector.decoded_budget = None

    with pytest.raises(UrlValidationError, match="DYN_MM_ALLOW_REMOTE_URLS"):
        await getattr(connector, fetch)("https://example.com/media")

    parent_load.assert_not_awaited()


@pytest.mark.vllm
@pytest.mark.asyncio
@pytest.mark.parametrize("fetch", ["fetch_audio_async", "fetch_video_async"])
@pytest.mark.parametrize(
    "url, error",
    [
        ("https://127.0.0.1/latest/meta-data/", "blocked range"),
        ("https://169.254.169.254/latest/meta-data/", "blocked range"),
        ("http://example.com/media", "http:// URLs are not allowed"),
    ],
)
async def test_connector_applies_url_policy_to_audio_and_video(
    fetch, url, error, monkeypatch
):
    """Audio and video follow the same DYN_MM_* URL rules as images, so the
    default policy refuses private addresses before vLLM downloads them."""
    connector_class = getattr(media_connector_module, "DynamoMediaConnector", None)
    if connector_class is None:
        pytest.skip("vLLM is not installed")

    for var in ("DYN_MM_ALLOW_INTERNAL", "DYN_MM_ALLOW_REMOTE_URLS"):
        monkeypatch.delenv(var, raising=False)
    parent_load = AsyncMock()
    monkeypatch.setattr(connector_class.__mro__[1], "load_from_url_async", parent_load)
    connector = object.__new__(connector_class)
    connector.media_io_kwargs = {}
    connector.decoded_budget = None

    with pytest.raises(UrlValidationError, match=error):
        await getattr(connector, fetch)(url)
    parent_load.assert_not_awaited()

    # data: URLs carry the media inline, so the URL rules don't apply.
    await getattr(connector, fetch)("data:audio/wav;base64,AAAA")
    parent_load.assert_awaited_once()


@pytest.mark.vllm
@pytest.mark.asyncio
@pytest.mark.parametrize("fetch", ["fetch_audio_async", "fetch_video_async"])
async def test_connector_applies_data_url_size_limit(fetch, monkeypatch):
    """Audio and video data: URLs get the DYN_MM_MAX_DATA_URL_MB cap that
    ImageLoader applies to images, before vLLM decodes them."""
    connector_class = getattr(media_connector_module, "DynamoMediaConnector", None)
    if connector_class is None:
        pytest.skip("vLLM is not installed")

    monkeypatch.setenv("DYN_MM_MAX_DATA_URL_MB", "1")
    parent_load = AsyncMock()
    monkeypatch.setattr(connector_class.__mro__[1], "load_from_url_async", parent_load)
    connector = object.__new__(connector_class)
    connector.media_io_kwargs = {}
    connector.decoded_budget = None

    oversized = "data:audio/wav;base64," + "A" * (1024 * 1024)
    with pytest.raises(MediaSizeError, match="DYN_MM_MAX_DATA_URL_MB"):
        await getattr(connector, fetch)(oversized)
    parent_load.assert_not_awaited()

    await getattr(connector, fetch)("data:audio/wav;base64,AAAA")
    parent_load.assert_awaited_once()


def _stub_media_io(max_bytes=None):
    media_io = MagicMock()
    media_io.get_max_bytes.return_value = max_bytes
    media_io.load_bytes.return_value = "decoded"
    return media_io


@pytest.mark.vllm
@pytest.mark.asyncio
@pytest.mark.parametrize("vllm_max_bytes", [None, 1024])
async def test_connector_downloads_remote_media_with_dynamo_fetcher(
    vllm_max_bytes, monkeypatch
):
    """http(s) media is downloaded with dynamo's fetcher, which checks the URL
    policy on every redirect hop, and decoded by vLLM's media_io, so the
    renderer gets the same objects as from vLLM's own download."""
    connector_class = getattr(media_connector_module, "DynamoMediaConnector", None)
    if connector_class is None:
        pytest.skip("vLLM is not installed")

    monkeypatch.setattr(media_connector_module, "validate_media_url", AsyncMock())
    fetch = AsyncMock(return_value=b"media bytes")
    monkeypatch.setattr(media_connector_module, "fetch_bytes", fetch)
    parent_load = AsyncMock()
    monkeypatch.setattr(connector_class.__mro__[1], "load_from_url_async", parent_load)
    connector = object.__new__(connector_class)
    connector.allowed_media_domains = None
    media_io = _stub_media_io(vllm_max_bytes)

    result = await connector.load_from_url_async(
        "https://example.com/clip.mp4", media_io, fetch_timeout=7
    )

    assert result == "decoded"
    media_io.load_bytes.assert_called_once_with(b"media bytes")
    parent_load.assert_not_awaited()
    (url, timeout), kwargs = fetch.await_args
    assert (url, timeout) == ("https://example.com/clip.mp4", 7)
    assert isinstance(kwargs["policy"], media_connector_module.UrlValidationPolicy)
    expected_cap = media_connector_module.max_media_bytes()
    if vllm_max_bytes is not None:
        expected_cap = min(expected_cap, vllm_max_bytes)
    assert kwargs["max_bytes"] == expected_cap


@pytest.mark.vllm
@pytest.mark.multimodal
@pytest.mark.asyncio
@pytest.mark.parametrize("scheme", ["https", "data"])
@pytest.mark.parametrize(
    "content, is_audio_io, expected",
    [
        # The ticket's corrupt.wav: not audio, so a client error (400).
        pytest.param(
            b"NOT_A_VALID_WAV_HEADER_1234567890" * 16,
            True,
            ValueError,
            id="not-audio",
        ),
        # Audio this image may lack a decoder for stays a server error.
        pytest.param(
            b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 32,
            True,
            ImportError,
            id="wav",
        ),
        pytest.param(b"\x0b\x77" + b"\x00" * 32, True, ImportError, id="raw-ac3"),
        # A missing image or video decoder is not an audio question.
        pytest.param(
            b"NOT_A_VALID_WAV_HEADER_1234567890" * 16,
            False,
            ImportError,
            id="not-audio-image-io",
        ),
    ],
)
async def test_connector_missing_audio_decoder_splits_on_signature(
    scheme, content, is_audio_io, expected, monkeypatch
):
    """Without PyAV, vLLM raises ImportError for anything soundfile cannot
    read; only bytes that are not audio become a client error."""
    connector_class = getattr(media_connector_module, "DynamoMediaConnector", None)
    if connector_class is None:
        pytest.skip("vLLM is not installed")

    missing = ImportError("Please install vllm[audio] for audio support")
    monkeypatch.setattr(media_connector_module, "validate_media_url", AsyncMock())
    monkeypatch.setattr(
        media_connector_module, "fetch_bytes", AsyncMock(return_value=content)
    )
    monkeypatch.setattr(
        connector_class.__mro__[1],
        "load_from_url_async",
        AsyncMock(side_effect=missing),
    )
    connector = object.__new__(connector_class)
    connector.allowed_media_domains = None
    media_io = MagicMock(spec=AudioMediaIO if is_audio_io else ImageMediaIO)
    media_io.get_max_bytes.return_value = None
    media_io.load_bytes.side_effect = missing
    if scheme == "data":
        url = "data:audio/wav;base64," + base64.b64encode(content).decode()
    else:
        url = "https://example.com/corrupt.wav"

    with pytest.raises(expected) as exc_info:
        await connector.load_from_url_async(url, media_io)

    if expected is ValueError:
        assert str(exc_info.value) == "Invalid or unsupported audio file."
        assert exc_info.value.__cause__ is missing
    else:
        assert exc_info.value is missing


@pytest.mark.vllm
@pytest.mark.multimodal
@pytest.mark.asyncio
@pytest.mark.parametrize("scheme", ["https", "data"])
@pytest.mark.parametrize("loader_kind", ["frontend", "worker"])
@pytest.mark.parametrize(
    "content, audio_backend",
    [
        pytest.param(
            b"NOT_A_VALID_WAV_HEADER_1234567890" * 16,
            None,
            id="ticket-bytes-without-pyav",
        ),
        pytest.param(
            b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00" + b"\x00" * 16,
            "soundfile",
            id="corrupt-wav-chunk",
        ),
    ],
)
async def test_real_audio_decoder_rejects_invalid_content(
    scheme, loader_kind, content, audio_backend, monkeypatch
):
    connector_class = getattr(media_connector_module, "DynamoMediaConnector", None)
    if connector_class is None:
        pytest.skip("vLLM is not installed")

    monkeypatch.setitem(sys.modules, "av", None)
    monkeypatch.setattr(vllm_audio_module, "av", PlaceholderModule("av"))
    monkeypatch.setattr(vllm_audio_module, "AudioDecoder", None)
    media_io = AudioMediaIO(audio_backend=audio_backend)
    if audio_backend == "soundfile":
        with pytest.raises(vllm_audio_module.soundfile.LibsndfileError):
            media_io.load_bytes(content)

    with pytest.raises(
        ValueError,
        match="Invalid or unsupported audio file"
        if loader_kind == "frontend"
        else None,
    ):
        await _load_test_audio(
            connector_class, scheme, loader_kind, content, media_io, monkeypatch
        )


async def _load_test_audio(
    connector_class, scheme, loader_kind, content, media_io, monkeypatch
):
    monkeypatch.setattr(media_connector_module, "validate_media_url", AsyncMock())
    monkeypatch.setattr(
        media_connector_module, "fetch_bytes", AsyncMock(return_value=content)
    )
    if loader_kind == "frontend":
        loader = connector_class()
    else:
        loader = AudioLoader()
        monkeypatch.setattr(loader, "_create_vllm_audio_io", lambda: media_io)
        monkeypatch.setattr(
            "dynamo.common.multimodal.audio_loader.validate_media_url",
            AsyncMock(side_effect=lambda url, policy: url),
        )
        monkeypatch.setattr(
            "dynamo.common.multimodal.audio_loader.fetch_bytes",
            AsyncMock(return_value=content),
        )

    url = (
        "data:audio/wav;base64," + base64.b64encode(content).decode()
        if scheme == "data"
        else "https://example.com/corrupt.wav"
    )
    if loader_kind == "frontend":
        return await loader.load_from_url_async(url, media_io)
    return await loader.load_audio(url)


@pytest.mark.vllm
@pytest.mark.multimodal
@pytest.mark.asyncio
@pytest.mark.parametrize("scheme", ["https", "data"])
@pytest.mark.parametrize("loader_kind", ["frontend", "worker"])
@pytest.mark.parametrize("code", [2, 17], ids=["system-error", "allocation-failure"])
async def test_audio_loading_preserves_soundfile_host_error(
    scheme, loader_kind, code, monkeypatch
):
    connector_class = getattr(media_connector_module, "DynamoMediaConnector", None)
    if connector_class is None:
        pytest.skip("vLLM is not installed")

    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 16)
    content = buffer.getvalue()
    error = vllm_audio_module.soundfile.LibsndfileError(code)
    media_io = AudioMediaIO()
    monkeypatch.setattr(media_io, "load_bytes", MagicMock(side_effect=error))

    with pytest.raises(type(error)) as exc_info:
        await _load_test_audio(
            connector_class, scheme, loader_kind, content, media_io, monkeypatch
        )
    assert exc_info.value is error


@pytest.mark.vllm
@pytest.mark.asyncio
@pytest.mark.timeout(10)
@pytest.mark.parametrize("source", ["remote", "data", "file"])
@pytest.mark.parametrize("use_async", [True, False], ids=["async", "sync"])
@pytest.mark.parametrize("clip_kind", ["truncated", "whole", *range(8)])
async def test_connector_checks_video_before_decoding(
    source, use_async, clip_kind, monkeypatch, tmp_path
):
    connector_class = getattr(media_connector_module, "DynamoMediaConnector", None)
    if connector_class is None:
        pytest.skip("vLLM is not installed")

    monkeypatch.setenv("DYN_MM_ALLOW_REMOTE_URLS", "1")
    media = Path(__file__).resolve().parents[6] / "lib/frontend/llm/tests/data/media"
    fixture = (
        "240p_10_h264.mp4" if isinstance(clip_kind, int) else "240p_10_h264_frag.mp4"
    )
    content = (media / fixture).read_bytes()
    if clip_kind == "truncated":
        content = content[: content.index(b"moof") - 4]
    elif isinstance(clip_kind, int):
        content = content[: content.index(b"udta") - 4 + clip_kind]
    monkeypatch.setattr(media_connector_module, "validate_media_url", AsyncMock())
    monkeypatch.setattr(
        media_connector_module, "fetch_bytes", AsyncMock(return_value=content)
    )
    connector = object.__new__(connector_class)
    connector.allowed_media_domains = None
    connector.allowed_local_media_path = tmp_path
    connector._media_cache_dir = None
    connector.download_budget = None
    connector.connection = MagicMock()
    connector.connection.get_bytes.return_value = content
    media_io = object.__new__(VideoMediaIO)
    decode = MagicMock(return_value=object())
    media_io.load_bytes = decode

    if source == "remote":
        url = "https://example.com/clip.mp4"
    elif source == "data":
        url = "data:video/mp4;base64," + base64.b64encode(content).decode()
    else:
        clip = tmp_path / "clip.mp4"
        clip.write_bytes(content)
        url = clip.as_uri()

    async def load():
        if use_async:
            return await connector.load_from_url_async(url, media_io)
        return connector.load_from_url(url, media_io)

    if clip_kind == "truncated":
        with pytest.raises(ValueError, match="truncated"):
            await load()
        decode.assert_not_called()
    else:
        assert await load() is decode.return_value
        decode.assert_called_once_with(content)
    assert media_io.load_bytes is decode


@pytest.mark.vllm
@pytest.mark.asyncio
async def test_connector_applies_allowed_media_domains_to_remote_media(monkeypatch):
    """Skipping vLLM's download keeps its --allowed-media-domains check."""
    connector_class = getattr(media_connector_module, "DynamoMediaConnector", None)
    if connector_class is None:
        pytest.skip("vLLM is not installed")

    monkeypatch.setattr(media_connector_module, "validate_media_url", AsyncMock())
    fetch = AsyncMock(return_value=b"media bytes")
    monkeypatch.setattr(media_connector_module, "fetch_bytes", fetch)
    connector = object.__new__(connector_class)
    connector.allowed_media_domains = ["example.com"]

    with pytest.raises(ValueError, match="allowed domains"):
        await connector.load_from_url_async(
            "https://other.example.org/a.wav", _stub_media_io()
        )
    fetch.assert_not_awaited()

    assert (
        await connector.load_from_url_async(
            "https://example.com/a.wav", _stub_media_io()
        )
        == "decoded"
    )


@pytest.mark.vllm
@pytest.mark.asyncio
async def test_connector_leaves_local_files_to_vllm(monkeypatch):
    """A local path passes the DYN_MM_LOCAL_PATH check, then vLLM loads it."""
    connector_class = getattr(media_connector_module, "DynamoMediaConnector", None)
    if connector_class is None:
        pytest.skip("vLLM is not installed")

    validate = AsyncMock()
    monkeypatch.setattr(media_connector_module, "validate_media_url", validate)
    fetch = AsyncMock()
    monkeypatch.setattr(media_connector_module, "fetch_bytes", fetch)
    parent_load = AsyncMock(return_value="from vllm")
    monkeypatch.setattr(connector_class.__mro__[1], "load_from_url_async", parent_load)
    connector = object.__new__(connector_class)

    result = await connector.load_from_url_async("file:///media/a.wav", MagicMock())

    assert result == "from vllm"
    validate.assert_awaited_once()
    fetch.assert_not_awaited()


@pytest.mark.vllm
def test_connector_sync_load_rejects_remote_urls_when_disabled(monkeypatch):
    connector_class = getattr(media_connector_module, "DynamoMediaConnector", None)
    if connector_class is None:
        pytest.skip("vLLM is not installed")

    monkeypatch.setenv("DYN_MM_ALLOW_REMOTE_URLS", "0")
    parent_load = MagicMock()
    monkeypatch.setattr(connector_class.__mro__[1], "load_from_url", parent_load)
    connector = object.__new__(connector_class)

    with pytest.raises(UrlValidationError, match="DYN_MM_ALLOW_REMOTE_URLS"):
        connector.load_from_url("https://example.com/a.wav", MagicMock())

    parent_load.assert_not_called()


@pytest.mark.vllm
@pytest.mark.multimodal
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "background", [None, (255, 0, 0)], ids=["default", "red_background"]
)
@pytest.mark.parametrize("exif_orientation", [None, 6])
async def test_connector_image_matches_vllm_connector(
    exif_orientation, background, monkeypatch
):
    connector_class = getattr(media_connector_module, "DynamoMediaConnector", None)
    if connector_class is None:
        pytest.skip("vLLM is not installed")

    # The loader is a process-wide singleton; build a fresh one for this test.
    monkeypatch.setattr(media_connector_module, "_shared_image_loader", None)
    image = Image.new("RGBA", (4, 2))
    image.putpixel((0, 0), (0, 0, 0, 255))
    exif = Image.Exif()
    if exif_orientation is not None:
        exif[0x0112] = exif_orientation
    buf = BytesIO()
    image.save(buf, format="PNG", exif=exif)
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    media_io_kwargs = None
    if background is not None:
        media_io_kwargs = {"image": {"rgba_background_color": list(background)}}

    loaded = await connector_class(media_io_kwargs=media_io_kwargs).fetch_image_async(
        url
    )

    vllm_connector_class = connector_class.__mro__[1]
    expected = await vllm_connector_class(
        media_io_kwargs=media_io_kwargs
    ).fetch_image_async(url)
    assert (loaded.size, loaded.mode, loaded.tobytes()) == (
        expected.size,
        expected.mode,
        expected.tobytes(),
    )


@pytest.mark.vllm
@pytest.mark.multimodal
@pytest.mark.asyncio
async def test_connector_keeps_rgb_when_options_set_image_mode(monkeypatch):
    """vLLM's Kimi K3 renderer sets image_mode None on every request; the image stays RGB."""
    connector_class = getattr(media_connector_module, "DynamoMediaConnector", None)
    if connector_class is None:
        pytest.skip("vLLM is not installed")
    monkeypatch.setattr(media_connector_module, "_shared_image_loader", None)
    image = Image.new("RGBA", (4, 2))
    image.putpixel((0, 0), (0, 0, 0, 255))
    buf = BytesIO()
    image.save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    connector = connector_class(media_io_kwargs={"image": {"image_mode": None}})

    loaded = await connector.fetch_image_async(url)

    expected = ImageMediaIO(image_mode="RGB").load_bytes(buf.getvalue()).media
    assert (loaded.mode, loaded.tobytes()) == (expected.mode, expected.tobytes())


@pytest.mark.vllm
@pytest.mark.asyncio
@pytest.mark.parametrize("model_type", ["inkling2", "inkling2_loop"])
async def test_connector_uses_inkling2_checkerboard_without_exif_rotation(
    model_type, monkeypatch
):
    from types import SimpleNamespace

    import numpy as np

    connector_class = getattr(media_connector_module, "DynamoMediaConnector", None)
    if connector_class is None:
        pytest.skip("vLLM is not installed")

    monkeypatch.setattr(media_connector_module, "_shared_image_loader", None)
    monkeypatch.setattr(media_connector_module, "_shared_inkling2_image_loader", None)

    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type=model_type),
        multimodal_config=SimpleNamespace(media_io_kwargs=None),
    )
    media_connector_module.configure_vllm_media_connector(model_config)

    image = Image.new("RGBA", (16, 8), color=(0, 0, 0, 0))
    image.putpixel((1, 0), (10, 120, 230, 128))
    image.putpixel((9, 0), (10, 120, 230, 128))
    exif = Image.Exif()
    exif[0x0112] = 6  # 90 CW rotation in EXIF-aware loaders
    buf = BytesIO()
    image.save(buf, format="PNG", exif=exif)
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    inkling_connector = connector_class(
        media_io_kwargs=model_config.multimodal_config.media_io_kwargs
    )
    loaded = await inkling_connector.fetch_image_async(url)

    assert loaded.mode == "RGB"
    assert loaded.size == (16, 8)
    pixels = np.asarray(loaded)
    assert int(pixels[0, 0, 0]) == 204
    assert int(pixels[0, 8, 0]) == 153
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

    # A default connector in the same process must keep vLLM's EXIF rotation
    # and white transparency fill without sharing the Inkling 2 cache.
    default_loaded = await connector_class().fetch_image_async(url)
    assert default_loaded.size == (8, 16)
    assert int(np.asarray(default_loaded)[0, 0, 0]) == 255


class TestImageLoaderCache:
    """Test the ImageLoader LRU cache used by DynamoMediaConnector."""

    def test_cache_put_and_get(self):
        """ImageLoader caches images by URL key."""
        loader = ImageLoader()
        img = _make_pil_image()
        url = "http://example.com/test.jpg"

        loader._cache_put(url.lower(), img)
        assert url.lower() in loader._image_cache
        assert loader._image_cache[url.lower()] is img

    def test_cache_eviction(self):
        """Oldest entry is evicted when cache is full."""
        loader = ImageLoader(cache_size=2)

        img1 = _make_pil_image()
        img2 = _make_pil_image()
        img3 = _make_pil_image()

        loader._cache_put("url1", img1)
        loader._cache_put("url2", img2)
        assert len(loader._image_cache) == 2

        loader._cache_put("url3", img3)
        assert len(loader._image_cache) == 2
        assert "url1" not in loader._image_cache  # evicted
        assert "url3" in loader._image_cache

    def test_cache_no_duplicate(self):
        """Putting the same key twice doesn't create duplicates."""
        loader = ImageLoader(cache_size=2)
        img = _make_pil_image()

        loader._cache_put("url1", img)
        loader._cache_put("url1", img)
        assert len(loader._image_cache) == 1

    def test_cache_size_zero_disables_cache(self):
        """A capacity of zero stores nothing rather than evicting from an empty cache."""
        loader = ImageLoader(cache_size=0)

        loader._cache_put("url1", _make_pil_image())
        loader._cache_put("url2", _make_pil_image())

        assert len(loader._image_cache) == 0
