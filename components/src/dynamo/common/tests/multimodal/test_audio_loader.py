# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import base64
import errno
import logging
from unittest.mock import AsyncMock

import numpy as np
import pytest

from dynamo.common.http import (
    HttpConfigurationError,
    HttpConnectionError,
    HttpStatusError,
    HttpTimeoutError,
)
from dynamo.common.http.url_validator import UrlValidationError, UrlValidationPolicy
from dynamo.common.multimodal import audio_loader as audio_loader_module
from dynamo.common.multimodal.audio_loader import AudioLoader
from dynamo.common.multimodal.codec_errors import MissingMediaDecoderError
from dynamo.common.utils.install_media_decoders import VALIDATED_SPECS

from dynamo.common.http.media_reference import DYN_MM_MAX_FILE_SIZE_MB  # isort: skip

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


def _permissive_http_policy() -> UrlValidationPolicy:
    """Policy that lets existing tests keep using https://example.com/... URLs.

    Private/loopback IPs and DNS checks are bypassed so tests don't depend on
    real DNS resolution of example.com.
    """
    return UrlValidationPolicy(
        allow_http=True,
        allow_private_ips=True,
    )


# A presigned URL is a bearer credential for its lifetime: its signature must
# reach neither the worker log nor the error body returned to the client.
_SIGNATURE = "0123456789abcdef" * 16
_SIGNED_URL = (
    "https://bucket.s3.amazonaws.com/{name}?X-Amz-Algorithm=AWS4-HMAC-SHA256"
    "&X-Amz-Credential=AKIAEXAMPLE%2F20260101%2Fus-east-1%2Fs3%2Faws4_request"
    f"&X-Amz-Expires=900&X-Amz-SignedHeaders=host&X-Amz-Signature={_SIGNATURE}"
)


@pytest.mark.asyncio
async def test_load_audio_rejects_http_by_default():
    """Wiring smoke: AudioLoader plumbs ``url_policy`` to the validator.

    Validator behavior is covered in ``test_url_validator.py``;
    per-hop SSRF revalidation in ``http/test_http_backends.py``.
    """
    loader = AudioLoader(url_policy=UrlValidationPolicy())

    with pytest.raises(UrlValidationError, match="not allowed"):
        await loader.load_audio("http://example.com/x.wav")


@pytest.mark.asyncio
async def test_load_audio_logs_rejected_data_url_bounded(monkeypatch, caplog):
    monkeypatch.setenv("DYN_MM_MAX_DATA_URL_MB", "1")
    oversized = "data:audio/wav;base64," + "A" * (1024 * 1024)
    loader = AudioLoader(url_policy=UrlValidationPolicy())

    with caplog.at_level(logging.ERROR):
        with pytest.raises(UrlValidationError, match="exceeds"):
            await loader.load_audio(oversized)

    assert "URL rejected loading audio" in caplog.text
    assert "payload elided" in caplog.text
    assert max(len(record.getMessage()) for record in caplog.records) < 1024


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "client_error",
    [
        UrlValidationError("blocked host"),
        HttpStatusError(415, "Unsupported Media Type", "https://example.com/x.wav"),
    ],
)
async def test_load_audio_preserves_client_error(client_error):
    loader = AudioLoader()
    loader._load_audio_with_vllm = AsyncMock(  # type: ignore[method-assign]
        side_effect=client_error
    )

    with pytest.raises(type(client_error)) as exc_info:
        await loader.load_audio("https://example.com/x.wav")

    assert exc_info.value is client_error


@pytest.mark.asyncio
async def test_load_audio_uses_vllm_media_connector():
    loader = AudioLoader()
    loader._url_policy = UrlValidationPolicy()
    waveform = np.random.randn(16000).astype(np.float32)
    sr = 44100.0
    loader._load_audio_with_vllm = AsyncMock(  # type: ignore[method-assign]
        return_value=(waveform, sr)
    )

    loaded_waveform, loaded_sr = await loader.load_audio(
        "data:audio/wav;base64,UklGRg=="
    )

    np.testing.assert_array_equal(loaded_waveform, waveform)
    assert loaded_sr == sr


@pytest.mark.asyncio
async def test_load_audio_rejects_empty_waveform():
    loader = AudioLoader(url_policy=_permissive_http_policy())
    loader._load_audio_with_vllm = AsyncMock(  # type: ignore[method-assign]
        return_value=(np.array([], dtype=np.float32), 16000.0)
    )

    with pytest.raises(ValueError, match="empty"):
        await loader.load_audio("https://example.com/empty.wav")


@pytest.mark.asyncio
async def test_http_fetch_honors_configured_media_limit(monkeypatch):
    monkeypatch.setenv(DYN_MM_MAX_FILE_SIZE_MB, "1")
    loader = AudioLoader(url_policy=_permissive_http_policy())
    waveform = np.zeros(8, dtype=np.float32)

    class _MediaIO:
        def load_bytes(self, content):
            return waveform, 16000.0

    mock_fetch = AsyncMock(return_value=b"audio")
    monkeypatch.setattr(audio_loader_module, "fetch_bytes", mock_fetch)
    monkeypatch.setattr(loader, "_create_vllm_audio_io", lambda: _MediaIO())

    await loader._load_audio_with_vllm("https://example.com/limited.wav")

    assert mock_fetch.await_args.kwargs["max_bytes"] == 1024 * 1024


@pytest.mark.asyncio
async def test_load_audio_batch_uses_url_loader():
    loader = AudioLoader()
    first = (np.zeros(8000, dtype=np.float32), 16000.0)
    second = (np.ones(8000, dtype=np.float32), 44100.0)
    loader.load_audio = AsyncMock(side_effect=[first, second])  # type: ignore[method-assign]

    audios = await loader.load_audio_batch(
        [
            {"Url": "https://example.com/one.wav"},
            {"Url": "https://example.com/two.wav"},
        ]
    )

    assert len(audios) == 2
    np.testing.assert_array_equal(audios[0][0], first[0])
    assert audios[0][1] == first[1]
    np.testing.assert_array_equal(audios[1][0], second[0])
    assert audios[1][1] == second[1]


@pytest.mark.asyncio
async def test_load_audio_batch_rejects_malformed_items():
    loader = AudioLoader(enable_frontend_decoding=False)

    with pytest.raises(ValueError, match="Invalid audio multimodal item"):
        await loader.load_audio_batch([{"bad_key": "value"}])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "client_error",
    [
        UrlValidationError("blocked host"),
        HttpStatusError(415, "Unsupported Media Type", "https://example.com/x.wav"),
    ],
)
async def test_load_audio_batch_prioritizes_typed_client_error(client_error):
    loader = AudioLoader()
    loader.load_audio = AsyncMock(  # type: ignore[method-assign]
        side_effect=[RuntimeError("decode failed"), client_error]
    )

    with pytest.raises(type(client_error)) as exc_info:
        await loader.load_audio_batch(
            [
                {"Url": "https://example.com/bad.wav"},
                {"Url": "https://localhost/private.wav"},
            ]
        )

    assert exc_info.value is client_error


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_result",
    [
        RuntimeError("Error opening <_io.BytesIO>: Format not recognised."),
        (np.array([], dtype=np.float32), 16000.0),
    ],
    ids=["undecodable", "empty_waveform"],
)
async def test_load_audio_batch_preserves_invalid_audio_value_error(bad_result):
    """Bad client audio must stay a ValueError through the batch: the bindings
    map ValueError to InvalidArgument (4xx), the generic aggregate to Unknown."""
    good = (np.zeros(8000, dtype=np.float32), 16000.0)

    async def _fetch(url):
        """Return valid audio or simulate a decoder failure."""
        if url.endswith("good.wav"):
            return good
        if isinstance(bad_result, Exception):
            raise bad_result
        return bad_result

    loader = AudioLoader(url_policy=_permissive_http_policy())
    loader._load_audio_with_vllm = _fetch  # type: ignore[method-assign]

    with pytest.raises(ValueError, match="Failed to"):
        await loader.load_audio_batch(
            [
                {"Url": "https://example.com/good.wav"},
                {"Url": "https://example.com/bad.wav"},
            ]
        )


@pytest.mark.asyncio
async def test_load_audio_batch_value_error_outranks_generic_failure():
    """Invalid audio stays a client error even when another item fails."""
    loader = AudioLoader()
    value_error = ValueError("Decoded waveform is empty.")
    loader.load_audio = AsyncMock(  # type: ignore[method-assign]
        side_effect=[RuntimeError("nixl read failed"), value_error]
    )

    with pytest.raises(ValueError) as exc_info:
        await loader.load_audio_batch(
            [
                {"Url": "https://example.com/one.wav"},
                {"Url": "https://example.com/empty.wav"},
            ]
        )

    assert exc_info.value is value_error


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        HttpTimeoutError("Timeout loading https://example.com/bad.wav"),
        HttpConnectionError("Connection error loading https://example.com/bad.wav"),
        "vllm_missing",
    ],
    ids=["fetch_timeout", "connection_error", "vllm_missing"],
)
async def test_load_audio_batch_server_failure_is_not_client_error(
    monkeypatch, failure
):
    """A failed fetch or a missing vLLM says nothing about the audio: it must
    not take the ValueError branch, which the bindings map to InvalidArgument."""
    loader = AudioLoader(url_policy=_permissive_http_policy())
    if failure == "vllm_missing":
        monkeypatch.setattr(audio_loader_module, "AudioMediaIO", None)
    else:
        monkeypatch.setattr(loader, "_create_vllm_audio_io", lambda: object())
        monkeypatch.setattr(
            audio_loader_module, "fetch_bytes", AsyncMock(side_effect=failure)
        )

    with pytest.raises(Exception) as exc_info:
        await loader.load_audio_batch([{"Url": "https://example.com/bad.wav"}])

    assert type(exc_info.value) is Exception


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        MemoryError("Out of memory"),
        OSError(errno.ENOMEM, "Cannot allocate memory"),
        OSError(errno.EMFILE, "Too many open files"),
        OSError(errno.ENFILE, "Too many open files in system"),
    ],
    ids=["memory_error", "enomem", "emfile", "enfile"],
)
async def test_load_audio_batch_resource_failure_is_not_client_error(failure):
    """Host resource exhaustion must remain a server error in a batch."""
    loader = AudioLoader()
    loader._load_audio_with_vllm = AsyncMock(  # type: ignore[method-assign]
        side_effect=failure
    )

    with pytest.raises(Exception, match="Failed to load audio") as exc_info:
        await loader.load_audio_batch([{"Url": "https://example.com/bad.wav"}])

    assert type(exc_info.value) is Exception
    assert str(failure) in str(exc_info.value)


@pytest.mark.asyncio
async def test_load_audio_batch_rejects_decoded_variant_without_frontend_decoding():
    loader = AudioLoader(enable_frontend_decoding=False)

    with pytest.raises(ValueError, match="enable_frontend_decoding=False"):
        await loader.load_audio_batch([{"Decoded": {"shape": [16000]}}])


@pytest.mark.asyncio
async def test_load_audio_batch_reads_decoded_variant(monkeypatch):
    # Construct with enable_frontend_decoding=False to skip real NIXL init,
    # then set the flags directly so the decoded path is exercised.
    loader = AudioLoader(enable_frontend_decoding=False)
    loader._enable_frontend_decoding = True
    loader._nixl_connector = object()

    decoded_item = {
        "shape": [16000],
        "metadata": {"sample_rate": 44100},
    }
    waveform = np.random.randn(16000).astype(np.float32)
    read_decoded = AsyncMock(return_value=(waveform, decoded_item["metadata"]))
    monkeypatch.setattr(
        audio_loader_module, "read_decoded_media_via_nixl", read_decoded
    )

    audios = await loader.load_audio_batch([{"Decoded": decoded_item}])

    assert len(audios) == 1
    np.testing.assert_array_equal(audios[0][0], waveform)
    assert audios[0][1] == 44100.0
    read_decoded.assert_awaited_once_with(
        loader._nixl_connector,
        decoded_item,
        return_metadata=True,
    )


@pytest.mark.asyncio
async def test_load_audio_missing_decoder_is_actionable(carrier_imports):
    """vLLM's own hint here is `pip install vllm[audio]`, which drags in an
    unpinned stack; the wrap must point at the validated bounded install and
    say there is no hardware alternative for audio."""
    loader = AudioLoader()
    # 'av' genuinely absent, independent of what the test machine has
    # installed: _install_hint asks the running interpreter.
    carrier_imports()
    loader._load_audio_with_vllm = AsyncMock(  # type: ignore[method-assign]
        side_effect=ImportError("Please install vllm[audio] for audio support")
    )

    with pytest.raises(MissingMediaDecoderError) as exc_info:
        await loader.load_audio("https://example.com/x.mp3")

    msg = str(exc_info.value)
    assert VALIDATED_SPECS["av"] in msg
    assert "install_media_decoders vllm" in msg
    assert "NVDEC does not decode audio" in msg


def _placeholder_import_error(module: str) -> ImportError:
    """The chain vLLM's lazy-import placeholder raises: a generic
    ImportError from ModuleNotFoundError, raised again while handling the
    first one (ImportError <- MNFE <- ImportError <- MNFE)."""

    def _raise_placeholder() -> None:
        try:
            raise ModuleNotFoundError(f"No module named '{module}'", name=module)
        except ModuleNotFoundError as mnfe:
            raise ImportError("Please install vllm[audio] for audio support") from mnfe

    try:
        _raise_placeholder()
    except ImportError:
        try:
            _raise_placeholder()
        except ImportError as outer:
            return outer
    raise AssertionError("unreachable")


@pytest.mark.asyncio
@pytest.mark.parametrize("module", ["soundfile", "torchcodec"])
async def test_load_audio_missing_decoder_names_module(carrier_imports, caplog, module):
    """A missing decoder module is a server fault, and both the error and the
    log must name the module; vLLM's outer ImportError has name=None."""
    loader = AudioLoader()
    carrier_imports()
    loader._load_audio_with_vllm = AsyncMock(  # type: ignore[method-assign]
        side_effect=_placeholder_import_error(module)
    )

    with caplog.at_level(logging.ERROR):
        with pytest.raises(MissingMediaDecoderError) as exc_info:
            await loader.load_audio("https://example.com/x.mp3")

    assert not isinstance(exc_info.value, ValueError)
    expected = f"failed to import module '{module}': No module named '{module}'"
    assert expected in str(exc_info.value)
    assert expected in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("scheme", ["https", "data"])
@pytest.mark.parametrize(
    "content, expected",
    [
        # The ticket's corrupt.wav: not audio, so a client error (400).
        pytest.param(
            b"NOT_A_VALID_WAV_HEADER_1234567890" * 16, ValueError, id="not-audio"
        ),
        # Audio the image may lack a decoder for stays a server error.
        pytest.param(b"ID3\x04\x00" + b"\x00" * 32, MissingMediaDecoderError, id="mp3"),
        pytest.param(
            b"\x0b\x77" + b"\x00" * 32, MissingMediaDecoderError, id="raw-ac3"
        ),
    ],
)
async def test_load_audio_missing_decoder_splits_on_signature(
    scheme, content, expected, monkeypatch, carrier_imports
):
    carrier_imports()
    loader = AudioLoader(url_policy=_permissive_http_policy())
    missing = ImportError("Please install vllm[audio] for audio support")

    class _MediaIO:
        def load_bytes(self, content):
            raise missing

    connector = AsyncMock()
    connector.load_from_url_async.side_effect = missing
    monkeypatch.setattr(
        audio_loader_module, "fetch_bytes", AsyncMock(return_value=content)
    )
    monkeypatch.setattr(loader, "_create_vllm_audio_io", lambda: _MediaIO())
    monkeypatch.setattr(loader, "_get_vllm_media_connector", lambda: connector)
    if scheme == "data":
        url = "data:audio/wav;base64," + base64.b64encode(content).decode()
    else:
        url = "https://example.com/corrupt.wav"

    with pytest.raises(expected) as exc_info:
        await loader.load_audio(url)

    if expected is ValueError:
        assert "Invalid or unsupported audio file." in str(exc_info.value)


@pytest.mark.asyncio
async def test_load_audio_batch_preserves_missing_decoder_error():
    """The batch aggregate wraps failures in a generic Exception; the
    missing-decoder type must survive it (review finding)."""
    loader = AudioLoader()
    err = audio_loader_module.audio_decoder_missing("vllm")
    loader.load_audio = AsyncMock(side_effect=err)  # type: ignore[method-assign]

    with pytest.raises(MissingMediaDecoderError) as exc_info:
        await loader.load_audio_batch([{"Url": "https://example.com/x.mp3"}])

    assert exc_info.value is err


@pytest.mark.asyncio
async def test_load_audio_preserves_a_configuration_error(monkeypatch):
    """An operator fault must not reach the client as a 4xx.

    ``load_audio`` converts unknown exceptions into ``ValueError``, and
    ``py_err_to_dynamo`` maps ``ValueError`` to ``InvalidArgument``. Measured
    before this was preserved: an ``HttpError`` from the egress-proxy gate
    arrived as ``builtins.ValueError``, so audio clients saw a 4xx for a
    deployment misconfiguration.
    """
    loader = AudioLoader.__new__(AudioLoader)

    async def _boom(url):
        raise HttpConfigurationError("egress proxy is not trusted")

    monkeypatch.setattr(loader, "_load_audio_with_vllm", _boom, raising=False)

    with pytest.raises(HttpConfigurationError) as excinfo:
        await loader.load_audio("https://example.com/a.wav")

    assert not isinstance(excinfo.value, ValueError)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "result",
    [
        RuntimeError("Error opening <_io.BytesIO>: Format not recognised."),
        (np.array([], dtype=np.float32), 16000.0),
    ],
    ids=["decode_error", "empty_waveform"],
)
async def test_load_audio_failure_keeps_signed_url_out(result, caplog):
    url = _SIGNED_URL.format(name="clip.wav")
    loader = AudioLoader(url_policy=_permissive_http_policy())
    mock = AsyncMock(side_effect=result) if isinstance(result, Exception) else None
    loader._load_audio_with_vllm = mock or AsyncMock(  # type: ignore[method-assign]
        return_value=result
    )

    with caplog.at_level(logging.DEBUG), pytest.raises(ValueError) as exc_info:
        await loader.load_audio(url)

    assert _SIGNATURE not in str(exc_info.value)
    assert _SIGNATURE not in caplog.text
    assert "bucket.s3.amazonaws.com/clip.wav" in str(exc_info.value)


@pytest.mark.asyncio
async def test_load_audio_batch_failure_keeps_signed_url_out(caplog):
    url = _SIGNED_URL.format(name="clip.wav")
    loader = AudioLoader(url_policy=_permissive_http_policy())
    loader._load_audio_with_vllm = AsyncMock(  # type: ignore[method-assign]
        side_effect=RuntimeError("Format not recognised.")
    )

    with caplog.at_level(logging.DEBUG), pytest.raises(Exception) as exc_info:
        await loader.load_audio_batch([{"Url": url}])

    # The old batch line cut the URL at 80 characters, which kept the start of
    # the query; the signature itself sits further along.
    for text in (str(exc_info.value), caplog.text):
        assert _SIGNATURE not in text
        assert "X-Amz-" not in text
