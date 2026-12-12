# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import errno
import logging
from typing import Any, Awaitable, Dict, Final, List
from urllib.parse import urlparse

import numpy as np

from dynamo.common.http import (
    HttpConfigurationError,
    HttpConnectionError,
    HttpStatusError,
    HttpTimeoutError,
    fetch_bytes,
)
from dynamo.common.http.url_validator import (
    UrlValidationError,
    UrlValidationPolicy,
    describe_media_source,
    validate_media_url,
)
from dynamo.common.multimodal.codec_errors import (
    MEDIA_SIGNATURE_BYTES,
    SOUNDFILE_ERRORS,
    SOUNDFILE_HOST_ERROR_CODES,
    MissingMediaDecoderError,
    audio_decoder_missing,
    raise_if_not_media,
)
from dynamo.common.multimodal.media_source import decode_data_uri_head
from dynamo.common.utils import nvtx_utils as _nvtx
from dynamo.common.utils.runtime import run_async

from dynamo.common.http.media_reference import max_media_bytes  # isort: skip

logger = logging.getLogger(__name__)

# Constants for multimodal data variants
URL_VARIANT_KEY: Final = "Url"
DECODED_VARIANT_KEY: Final = "Decoded"


def _create_nixl_connector() -> Any:
    try:
        import dynamo.nixl_connect as nixl_connect
    except ImportError as exc:
        raise RuntimeError(
            "NIXL is required for frontend audio decoding; install "
            "dynamo.nixl_connect to enable decoded audio transfers."
        ) from exc

    return nixl_connect.Connector()


async def read_decoded_media_via_nixl(*args: Any, **kwargs: Any) -> Any:
    try:
        from dynamo.common.utils.media_nixl import (
            read_decoded_media_via_nixl as _read_decoded_media_via_nixl,
        )
    except ImportError as exc:
        raise RuntimeError(
            "NIXL media utilities are required for frontend audio decoding."
        ) from exc

    return await _read_decoded_media_via_nixl(*args, **kwargs)


try:
    from vllm.multimodal.media import MediaConnector
    from vllm.multimodal.media.audio import AudioMediaIO
except ImportError:
    MediaConnector = None  # type: ignore[assignment]
    AudioMediaIO = None  # type: ignore[assignment]


class _VllmAudioMediaUnavailable(RuntimeError):
    """vLLM's audio media components are not installed: a deployment fault."""


def _require_vllm_audio_media() -> tuple[Any, Any]:
    """Return vLLM's audio media components, raising if not installed."""
    if MediaConnector is None or AudioMediaIO is None:
        raise _VllmAudioMediaUnavailable(
            "vLLM multimodal media components are required to decode `audio_url` "
            "inputs in the vLLM backend."
        )
    return MediaConnector, AudioMediaIO


class AudioLoader:
    """Async audio loader for multimodal pipelines.

    Delegates URL fetching and decoding to vLLM's ``MediaConnector`` +
    ``AudioMediaIO`` so that the exact same loading logic runs whether the
    request arrives via ``vllm serve`` or through Dynamo.  Returns
    ``(waveform, sample_rate)`` tuples at the native sample rate — vLLM's
    model-specific ``MultiModalDataParser`` handles resampling and channel
    normalization downstream.

    Also supports the NIXL decoded variant for frontend-decoded audio
    transferred via RDMA.
    """

    def __init__(
        self,
        http_timeout: float = 30.0,
        enable_frontend_decoding: bool = False,
        url_policy: UrlValidationPolicy | None = None,
    ) -> None:
        if http_timeout <= 0:
            raise ValueError(f"http_timeout must be positive, got {http_timeout}")
        self._http_timeout = http_timeout
        self._enable_frontend_decoding = enable_frontend_decoding
        self._url_policy = url_policy or UrlValidationPolicy.from_env()
        self._nixl_connector = None
        self._vllm_media_connector = None
        if self._enable_frontend_decoding:
            self._nixl_connector = _create_nixl_connector()
            run_async(self._nixl_connector.warmup)

    def _get_vllm_media_connector(self) -> Any:
        if self._vllm_media_connector is None:
            MediaConnector, _ = _require_vllm_audio_media()
            # Confine vLLM's own local-path access to the same prefix we enforce.
            # Empty string matches vLLM's secure default (no local access).
            allowed = self._url_policy.allowed_local_path or ""
            self._vllm_media_connector = MediaConnector(
                allowed_local_media_path=allowed
            )

        return self._vllm_media_connector

    def _create_vllm_audio_io(self) -> Any:
        _, AudioMediaIO = _require_vllm_audio_media()
        return AudioMediaIO()

    @_nvtx.annotate("mm:audio:load_with_vllm", color="cyan")
    async def _load_audio_with_vllm(self, audio_url: str) -> tuple[np.ndarray, float]:
        normalized_url = await validate_media_url(audio_url, self._url_policy)
        media_io = self._create_vllm_audio_io()

        # HTTP(S) goes through our SSRF-safe fetcher so each redirect hop is
        # revalidated; vLLM's own fetcher honors redirects without re-checking.
        # data: and file:// never touch the network, so vLLM can handle them.
        if urlparse(normalized_url).scheme in ("http", "https"):
            content = await fetch_bytes(
                normalized_url,
                self._http_timeout,
                policy=self._url_policy,
                max_bytes=max_media_bytes(),
            )
            try:
                return await asyncio.to_thread(media_io.load_bytes, content)
            except ImportError as exc:
                # No decoder: a client error only if the bytes are not media;
                # load_audio turns other ImportErrors into MissingMediaDecoderError.
                raise_if_not_media(exc, content)
                raise

        connector = self._get_vllm_media_connector()
        try:
            return await connector.load_from_url_async(
                normalized_url, media_io, fetch_timeout=self._http_timeout
            )
        except ImportError as exc:
            # Local files are operator-controlled and keep the server error.
            if normalized_url[:5].lower() == "data:":
                raise_if_not_media(
                    exc, decode_data_uri_head(normalized_url, MEDIA_SIGNATURE_BYTES)
                )
            raise

    @_nvtx.annotate("mm:audio:load_audio", color="cyan")
    async def load_audio(self, audio_url: str) -> tuple[np.ndarray, float]:
        """Load audio from a URL and return a (waveform, sample_rate) tuple.

        Supports http(s), data: URIs, file:// paths, and bare filesystem paths.
        Audio is loaded at the native sample rate — no resampling is performed.
        """
        try:
            waveform, sr = await self._load_audio_with_vllm(audio_url)
            if waveform.size == 0:
                raise ValueError(
                    f"Failed to decode audio from {describe_media_source(audio_url)}. "
                    "Decoded waveform is empty."
                )
            return waveform, sr
        except FileNotFoundError:
            raise
        except (UrlValidationError, HttpStatusError, HttpConfigurationError):
            # Preserve deliberate client-error verdicts. UrlValidationError is
            # a ValueError, so the generic handler below would otherwise erase
            # its type and prevent the frontend from returning a 4xx.
            logger.error(
                "URL rejected loading audio: '%s'", describe_media_source(audio_url)
            )
            raise
        except (
            HttpTimeoutError,
            HttpConnectionError,
            _VllmAudioMediaUnavailable,
        ) as exc:
            # A failed fetch or a missing vLLM says nothing about the audio:
            # keep the type so it is not reported as a bad request (4xx), which
            # the ValueError below and the batch's ValueError branch would do.
            logger.error(
                "%s loading audio: '%s'",
                type(exc).__name__,
                describe_media_source(audio_url),
            )
            raise
        except ImportError as exc:
            # The image ships no audio decoder (PyAV is deliberately omitted).
            # vLLM's own hint here is "pip install vllm[audio]", which drags in
            # an unpinned stack; point at the validated bounded install
            # instead. NVDEC never decodes audio, so there is no hardware
            # alternative to mention.
            logger.error(
                "No audio decoder available loading '%s'",
                describe_media_source(audio_url),
            )
            raise audio_decoder_missing("vllm", cause=str(exc)) from exc
        except Exception as exc:
            # Host resource exhaustion is a server fault, not invalid audio.
            if (
                (
                    isinstance(exc, SOUNDFILE_ERRORS)
                    and exc.code in SOUNDFILE_HOST_ERROR_CODES
                )
                or isinstance(exc, MemoryError)
                or (
                    isinstance(exc, OSError)
                    and exc.errno in (errno.EMFILE, errno.ENFILE, errno.ENOMEM)
                )
            ):
                raise
            # Bound the URL like the branches above: a signed URL (GCS, S3,
            # Azure SAS) is a bearer credential, and its signature must reach
            # neither the log nor the client's error body.
            source = describe_media_source(audio_url)
            logger.error("Error loading audio from %s: %s", source, exc)
            raise ValueError(f"Failed to load audio from {source}: {exc}") from exc

    async def _load_decoded_audio(
        self, decoded_metadata: Dict[str, Any]
    ) -> tuple[np.ndarray, float]:
        """Read pre-decoded audio via NIXL RDMA."""
        if self._nixl_connector is None:
            raise RuntimeError("NIXL connector is not initialized")

        result = await read_decoded_media_via_nixl(
            self._nixl_connector,
            decoded_metadata,
            return_metadata=True,
        )
        frames, metadata = result
        if metadata is None:
            metadata = {}
        sr = metadata.get("sample_rate", 16000)
        return frames, float(sr)

    async def load_audio_batch(
        self,
        audio_mm_items: List[Dict[str, Any]],
    ) -> List[tuple[np.ndarray, float]]:
        """Load a batch of audio files from multimodal data items.

        Supports two paths:
        1. Url variant: Download and decode audio via vLLM's MediaConnector
        2. Decoded variant: Read pre-decoded audio via NIXL RDMA
           (requires enable_frontend_decoding=True)

        Returns:
            List of (waveform, sample_rate) tuples.

        Raises:
            ValueError: For a malformed item, or a decoded item when frontend
                decoding is disabled. The whole batch is validated before any
                load coroutine is created.
        """
        audio_futures: List[Awaitable[tuple[np.ndarray, float]]] = []

        # Validate the whole batch before creating coroutines so an invalid
        # later item cannot leave earlier load coroutines unawaited.
        for idx, item in enumerate(audio_mm_items):
            if not isinstance(item, dict) or not (
                URL_VARIANT_KEY in item or DECODED_VARIANT_KEY in item
            ):
                raise ValueError(
                    f"Invalid audio multimodal item at index {idx}. "
                    "Expected dict with 'Url' or 'Decoded' key."
                )
            if URL_VARIANT_KEY not in item and not self._enable_frontend_decoding:
                raise ValueError(
                    "Received decoded audio data but enable_frontend_decoding=False. "
                    "Enable frontend decoding to transfer decoded audio via NIXL."
                )

        for item in audio_mm_items:
            if URL_VARIANT_KEY in item:
                url = item[URL_VARIANT_KEY]
                audio_futures.append(self.load_audio(url))
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "Preparing to load audio from URL: %s",
                        describe_media_source(url),
                    )
            else:
                metadata = item[DECODED_VARIANT_KEY]
                audio_futures.append(self._load_decoded_audio(metadata))

        results = await asyncio.gather(*audio_futures, return_exceptions=True)
        loaded_audio: list[tuple[np.ndarray, float]] = []
        collective_exceptions: list[str] = []
        status_error: HttpStatusError | None = None
        url_error: UrlValidationError | None = None
        decoder_error: MissingMediaDecoderError | None = None
        value_error: ValueError | None = None
        for media_item, result in zip(audio_mm_items, results, strict=True):
            if isinstance(result, BaseException):
                if isinstance(result, asyncio.CancelledError):
                    raise result
                source = describe_media_source(
                    media_item.get(URL_VARIANT_KEY, "decoded")
                )
                logger.error("Failed to load audio from %s: %s", source, result)
                collective_exceptions.append(
                    f"Failed to load audio from {source}: {result}\n"
                )
                if status_error is None and isinstance(result, HttpStatusError):
                    status_error = result
                elif url_error is None and isinstance(result, UrlValidationError):
                    url_error = result
                elif decoder_error is None and isinstance(
                    result, MissingMediaDecoderError
                ):
                    decoder_error = result
                elif value_error is None and isinstance(result, ValueError):
                    value_error = result
                continue
            loaded_audio.append(result)

        if status_error is not None:
            raise status_error
        if url_error is not None:
            raise url_error
        if decoder_error is not None:
            # Keep the actionable type: the generic aggregate below would erase
            # it, and a missing decoder is deployment configuration handlers
            # must be able to distinguish from a bad request.
            raise decoder_error
        if value_error is not None:
            # Bad client audio: the bindings map ValueError to InvalidArgument
            # (4xx); the generic aggregate below would become Unknown (5xx).
            raise value_error

        if collective_exceptions:
            raise Exception("".join(collective_exceptions))

        return loaded_audio
