# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import errno
import functools
import logging
import os
import re
from typing import Any, Awaitable, Dict, Final, List
from urllib.parse import urlparse

import numpy as np

from dynamo.common.http import HttpConfigurationError, HttpStatusError, fetch_bytes
from dynamo.common.http.url_validator import (
    UrlValidationError,
    UrlValidationPolicy,
    describe_media_source,
    validate_media_url,
)
from dynamo.common.multimodal.codec_errors import (
    MissingMediaDecoderError,
    video_decoder_missing,
)
from dynamo.common.multimodal.media_source import (
    is_local_media_url,
    read_local_media_bytes,
)
from dynamo.common.multimodal.nvdec_decoder import (
    decode_video_nvdec,
    probe_video_codec,
    should_use_nvdec,
)
from dynamo.common.utils.runtime import run_async

from dynamo.common.http.media_reference import max_media_bytes  # isort: skip

logger = logging.getLogger(__name__)


# OpenCV's own video backend raises this when VideoCapture opens nothing.
_FAILED_OPEN = "Could not open video stream"

# MPEG-TS packets are 188 bytes. One leading 0x47 is the letter "G".
_MPEG_TS_PACKET = 188

# ASF Header Object GUID, little-endian. WMV and WMA use this container, and
# the codec probe does not name their codecs.
_ASF_HEADER = b"\x30\x26\xb2\x75\x8e\x66\xcf\x11\xa6\xd9\x00\xaa\x00\x62\xce\x6c"


def _has_video_container(data: bytes) -> bool:
    """A container signature, including codecs the probe does not name."""
    if len(data) >= 8 and data[4:8] == b"ftyp":
        return True
    if data.startswith(b"\x1a\x45\xdf\xa3"):  # EBML: Matroska, WebM
        return True
    if len(data) >= 12 and data.startswith(b"RIFF") and data[8:12] == b"AVI ":
        return True
    if data.startswith(b"OggS"):
        return True
    if data.startswith(b"\x00\x00\x01\xba"):  # MPEG program stream
        return True
    if data.startswith(b"FLV\x01"):  # FLV version 1, including flv1
        return True
    if data.startswith(_ASF_HEADER):
        return True
    return (
        len(data) >= _MPEG_TS_PACKET * 2 + 1
        and data[0] == 0x47
        and data[_MPEG_TS_PACKET] == 0x47
        and data[_MPEG_TS_PACKET * 2] == 0x47
    )


def _is_non_video(content: bytes, codec: str | None) -> bool:
    """No probed codec and no container signature."""
    return codec is None and not _has_video_container(content)


def _is_failed_open(exc: BaseException) -> bool:
    return isinstance(exc, ValueError) and str(exc) == _FAILED_OPEN


def _unsupported_video_input(url: str, cause: BaseException) -> HttpStatusError:
    """Client input that is not a video."""
    # Operators still need the decoder's own text. Clients see this exact
    # sentence: errors.rs allowlists it as the public message.
    logger.warning("Rejecting non-video input supplied as video: %s", cause)
    return HttpStatusError(415, "Unsupported video media", url)


def _attributable_to_cv2(exc: BaseException, media_io: Any | None = None) -> bool:
    """Identify OpenCV errors without relabeling failures from other video backends."""
    if getattr(exc, "name", None) == "cv2" or "cv2" in str(exc):
        return True
    return _is_failed_open(exc) and (
        (getattr(media_io, "kwargs", None) or {}).get("backend", "opencv") == "opencv"
    )


@functools.lru_cache(maxsize=1)
def _cv2_lacks_video_backend() -> bool:
    """Return whether OpenCV is broken or lacks FFmpeg and GStreamer."""
    try:
        import cv2
    except ImportError:
        return False
    except Exception as exc:  # noqa: BLE001 - broken decoder installs
        if isinstance(exc, MemoryError) or (
            isinstance(exc, OSError)
            and exc.errno in (errno.EMFILE, errno.ENFILE, errno.ENOMEM)
        ):
            raise
        return True
    build_info = cv2.getBuildInformation()
    return not any(
        re.search(rf"^\s*{backend}:\s*YES", build_info, re.MULTILINE | re.IGNORECASE)
        for backend in ("FFMPEG", "GSTREAMER")
    )


URL_VARIANT_KEY: Final = "Url"
DECODED_VARIANT_KEY: Final = "Decoded"


def _create_nixl_connector() -> Any:
    try:
        import dynamo.nixl_connect as nixl_connect
    except ImportError as exc:
        raise RuntimeError(
            "NIXL is required for frontend video decoding; install "
            "dynamo.nixl_connect to enable decoded video transfers."
        ) from exc

    return nixl_connect.Connector()


async def read_decoded_media_via_nixl(*args: Any, **kwargs: Any) -> Any:
    try:
        from dynamo.common.utils.media_nixl import (
            read_decoded_media_via_nixl as _read_decoded_media_via_nixl,
        )
    except ImportError as exc:
        raise RuntimeError(
            "NIXL media utilities are required for frontend video decoding."
        ) from exc

    return await _read_decoded_media_via_nixl(*args, **kwargs)


def _require_vllm_video_media() -> tuple[Any, Any, Any]:
    try:
        from vllm.multimodal.media import MediaConnector, VideoMediaIO
        from vllm.multimodal.media.image import ImageMediaIO
    except ImportError as exc:
        raise RuntimeError(
            "vLLM multimodal media components are required to decode `video_url` "
            "inputs in the vLLM backend."
        ) from exc
    return MediaConnector, VideoMediaIO, ImageMediaIO


class VideoLoader:
    NUM_FRAMES_DEFAULT = int(os.environ.get("DYN_MM_VIDEO_NUM_FRAMES", "32"))

    def __init__(
        self,
        http_timeout: float = 60.0,
        num_frames: int = NUM_FRAMES_DEFAULT,
        enable_frontend_decoding: bool = False,
        url_policy: UrlValidationPolicy | None = None,
    ) -> None:
        self._http_timeout = int(http_timeout)
        self._num_frames = num_frames
        self._enable_frontend_decoding = enable_frontend_decoding
        self._url_policy = url_policy or UrlValidationPolicy.from_env()
        self._nixl_connector = None
        self._vllm_media_connector = None
        if self._enable_frontend_decoding:
            self._nixl_connector = _create_nixl_connector()
            run_async(self._nixl_connector.warmup)

    def _get_vllm_media_connector(self) -> Any:
        if self._vllm_media_connector is None:
            MediaConnector, _, _ = _require_vllm_video_media()
            # Confine vLLM's own local-path access to the same prefix we enforce.
            # Empty string matches vLLM's secure default (no local access).
            allowed = self._url_policy.allowed_local_path or ""
            self._vllm_media_connector = MediaConnector(
                allowed_local_media_path=allowed
            )

        return self._vllm_media_connector

    def _create_vllm_video_io(
        self, media_io_kwargs: Dict[str, Any] | None = None
    ) -> Any:
        _, VideoMediaIO, ImageMediaIO = _require_vllm_video_media()
        video_io_kwargs = VideoMediaIO.merge_kwargs(
            {"num_frames": self._num_frames}, media_io_kwargs or {}
        )
        return VideoMediaIO(
            ImageMediaIO(image_mode="RGB"),
            **video_io_kwargs,
        )

    async def _load_video_with_vllm(
        self, video_url: str, media_io_kwargs: Dict[str, Any] | None = None
    ) -> tuple[np.ndarray, Dict[str, Any]]:
        normalized_url = await validate_media_url(video_url, self._url_policy)
        media_io = self._create_vllm_video_io(media_io_kwargs)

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
            return await self._decode_video_bytes(content, media_io, normalized_url)

        # file:// and data: never touch the network, but they still deserve
        # hardware decode: without this they reach only the software decoder,
        # which the codec-compliant images do not ship, so H.264/H.265 from a
        # local file or data URI would fail despite NVDEC being available and
        # able to decode it. Reading is gated by the same url policy the vLLM
        # connector below uses, so this adds no local-read surface.
        if is_local_media_url(normalized_url):
            content = await read_local_media_bytes(normalized_url, self._url_policy)
            return await self._decode_video_bytes(content, media_io, normalized_url)

        connector = self._get_vllm_media_connector()
        return await connector.load_from_url_async(
            normalized_url, media_io, fetch_timeout=self._http_timeout
        )

    async def _decode_video_bytes(
        self, content: bytes, media_io: Any, source_url: str = ""
    ) -> tuple[np.ndarray, Dict[str, Any]]:
        """Decode video bytes: H.264/H.265 on NVDEC, all else software.

        Bytes with no codec and no container are a client error. A probed
        codec, or a known container, stays a missing-decoder error.

        The NVDEC path honors the two ``media_io_kwargs`` that decide *which*
        frames come back -- ``num_frames`` and ``fps`` -- because it samples
        uniformly just as vLLM does. Backend-specific keys (``video_backend``,
        ``seek_mode``, ...) name decoders NVDEC is not and are ignored for
        H.264/H.265. Only vLLM's video backend owns the full
        ``media_io_kwargs`` contract, so it is reached for royalty-free codecs,
        or for every clip when ``DYN_DISABLE_NVDEC=1``.
        """
        codec = probe_video_codec(content)
        if should_use_nvdec(codec):
            try:
                return await asyncio.to_thread(
                    decode_video_nvdec,
                    content,
                    **self._extract_nvdec_args(media_io),
                )
            except Exception as exc:  # noqa: BLE001 - fall back to software decode
                if isinstance(exc, MemoryError) or (
                    isinstance(exc, OSError)
                    and exc.errno in (errno.EMFILE, errno.ENFILE, errno.ENOMEM)
                ):
                    raise
                logger.warning(
                    "NVDEC decode failed for a %s clip (%s); using software decode",
                    codec,
                    exc,
                )
        try:
            return await asyncio.to_thread(media_io.load_bytes, content)
        except ImportError as exc:
            if not _attributable_to_cv2(exc):
                raise
            if _is_non_video(content, codec):
                raise _unsupported_video_input(source_url, exc) from exc
            raise video_decoder_missing(
                "vllm", "opencv-python-headless", "cv2", codec, cause=str(exc)
            ) from exc
        except (OSError, SystemError, ValueError) as exc:
            if isinstance(exc, OSError) and exc.errno in (
                errno.EMFILE,
                errno.ENFILE,
                errno.ENOMEM,
            ):
                raise
            if not _attributable_to_cv2(exc, media_io):
                raise
            # A failed open is "this is not a video" even when a backend exists.
            # A known container still gets install guidance below.
            if _is_non_video(content, codec) and (
                _is_failed_open(exc) or _cv2_lacks_video_backend()
            ):
                raise _unsupported_video_input(source_url, exc) from exc
            if not _cv2_lacks_video_backend():
                raise
            raise video_decoder_missing(
                "vllm",
                "opencv-python-headless",
                "cv2",
                codec,
                cause=str(exc),
            ) from exc

    def _extract_nvdec_args(self, media_io: Any) -> dict[str, Any]:
        num_frames = getattr(media_io, "num_frames", self._num_frames)
        if not isinstance(num_frames, int) or num_frames < 1:
            num_frames = self._num_frames

        fps = (getattr(media_io, "kwargs", None) or {}).get("fps", -1)
        try:
            fps = float(fps)
        except (TypeError, ValueError):
            logger.warning("Ignoring non-numeric video media_io fps: %r", fps)
            fps = -1.0

        return {
            "num_frames": num_frames,
            "fps": fps,
        }

    async def load_video(
        self, video_url: str, media_io_kwargs: Dict[str, Any] | None = None
    ) -> tuple[np.ndarray, Dict[str, Any]]:
        try:
            frames, metadata = await self._load_video_with_vllm(
                video_url, media_io_kwargs
            )
            if frames.size == 0:
                raise ValueError(
                    "Failed to extract video frames from "
                    f"{describe_media_source(video_url)}. Decoded clip is empty."
                )
            return np.ascontiguousarray(frames), metadata
        except FileNotFoundError:
            raise
        except HttpStatusError as exc:
            # A 415 is the payload, not the URL. Other statuses are the URL.
            action = (
                "Unsupported video loading"
                if exc.status == 415
                else "URL rejected loading video"
            )
            logger.error("%s: '%s'", action, describe_media_source(video_url))
            raise
        except (UrlValidationError, HttpConfigurationError):
            # UrlValidationError is a ValueError, so the generic handler below
            # would otherwise erase its type and prevent a 4xx response.
            logger.error(
                "URL rejected loading video: '%s'", describe_media_source(video_url)
            )
            raise
        except MissingMediaDecoderError:
            # Already actionable (names the codec and the install); a missing
            # decoder is deployment configuration, not a bad request, so keep
            # the type instead of degrading it to the ValueError below.
            logger.error(
                "No decoder available for video: '%s'", describe_media_source(video_url)
            )
            raise
        except Exception as exc:
            if isinstance(exc, MemoryError) or (
                isinstance(exc, OSError)
                and exc.errno in (errno.EMFILE, errno.ENFILE, errno.ENOMEM)
            ):
                raise
            # Bound the URL like the branches above: a signed URL (GCS, S3,
            # Azure SAS) is a bearer credential, and its signature must reach
            # neither the log nor the client's error body.
            source = describe_media_source(video_url)
            logger.error("Error loading video from %s: %s", source, exc)
            raise ValueError(f"Failed to load video from {source}: {exc}") from exc

    async def _load_decoded_video(
        self, decoded_metadata: Dict[str, Any]
    ) -> tuple[np.ndarray, Dict[str, Any]]:
        if self._nixl_connector is None:
            raise RuntimeError("NIXL connector is not initialized")

        frames, metadata = await read_decoded_media_via_nixl(
            self._nixl_connector,
            decoded_metadata,
            return_metadata=True,
        )
        if metadata is None:
            raise ValueError("Decoded video metadata is required")

        return np.ascontiguousarray(frames), self._normalize_frontend_metadata(
            metadata, len(frames)
        )

    @staticmethod
    def _normalize_frontend_metadata(
        metadata: Dict[str, Any], frame_count: int
    ) -> Dict[str, Any]:
        """Convert Rust decoder metadata to vLLM's video metadata contract."""
        if "frames_indices" in metadata:
            return metadata

        rust_metadata = metadata.get("Video", metadata)
        try:
            source_fps = float(rust_metadata["source_fps"])
            source_duration = float(rust_metadata["source_duration"])
            sampled_timestamps = rust_metadata["sampled_timestamps"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "Decoded video metadata does not match the Dynamo frontend format"
            ) from exc

        if source_fps <= 0 or source_duration <= 0:
            raise ValueError("Decoded video source fps and duration must be positive")
        if (
            not isinstance(sampled_timestamps, list)
            or len(sampled_timestamps) != frame_count
        ):
            raise ValueError(
                "Decoded video timestamp count must match the transferred frame count"
            )

        frame_indices = [
            max(0, round(float(timestamp) * source_fps))
            for timestamp in sampled_timestamps
        ]
        # A shortened final interval can round the duration below its last source frame.
        total_num_frames = max(
            frame_count,
            round(source_duration * source_fps),
            max(frame_indices, default=-1) + 1,
        )
        return {
            "fps": source_fps,
            "duration": source_duration,
            "frames_indices": frame_indices,
            "total_num_frames": total_num_frames,
            "video_backend": "dynamo_frontend",
            "do_sample_frames": False,
        }

    async def load_video_batch(
        self,
        video_mm_items: List[Dict[str, Any]],
        media_io_kwargs: Dict[str, Any] | None = None,
    ) -> List[tuple[np.ndarray, Dict[str, Any]]]:
        """Load URL or frontend-decoded videos after validating the full batch.

        Raises ``ValueError`` for malformed items or decoded items when frontend
        decoding is disabled. Validation happens before any load coroutine is
        created so an invalid item cannot leave earlier loads unawaited.
        """
        video_futures: List[Awaitable[tuple[np.ndarray, Dict[str, Any]]]] = []

        # Validate the whole batch before creating coroutines so an invalid
        # later item cannot leave earlier load coroutines unawaited.
        for idx, item in enumerate(video_mm_items):
            if not isinstance(item, dict) or not (
                URL_VARIANT_KEY in item or DECODED_VARIANT_KEY in item
            ):
                raise ValueError(
                    f"Invalid video multimodal item at index {idx}. "
                    "Expected dict with 'Url' or 'Decoded' key."
                )
            if (
                URL_VARIANT_KEY not in item
                and DECODED_VARIANT_KEY in item
                and not self._enable_frontend_decoding
            ):
                raise ValueError(
                    "Received decoded video data but enable_frontend_decoding=False. "
                    "Enable frontend decoding to transfer decoded video frames via NIXL."
                )

        for item in video_mm_items:
            if URL_VARIANT_KEY in item:
                url = item[URL_VARIANT_KEY]
                video_futures.append(self.load_video(url, media_io_kwargs))
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "Preparing to load video from URL: %s",
                        describe_media_source(url),
                    )
            else:
                metadata = item[DECODED_VARIANT_KEY]
                video_futures.append(self._load_decoded_video(metadata))

        results = await asyncio.gather(*video_futures, return_exceptions=True)
        loaded_videos: list[tuple[np.ndarray, Dict[str, Any]]] = []
        collective_exceptions: list[str] = []
        status_error: HttpStatusError | None = None
        url_error: UrlValidationError | None = None
        decoder_error: MissingMediaDecoderError | None = None
        value_error: ValueError | None = None
        for media_item, result in zip(video_mm_items, results):
            if isinstance(result, BaseException):
                if isinstance(result, asyncio.CancelledError):
                    raise result
                source = describe_media_source(
                    media_item.get(URL_VARIANT_KEY, "decoded")
                )
                logger.error("Failed to load video from %s: %s", source, result)
                collective_exceptions.append(
                    f"Failed to load video from {source}: {result}\n"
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
            frames, metadata = result
            loaded_videos.append((np.ascontiguousarray(frames), metadata))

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
            raise value_error

        if collective_exceptions:
            raise Exception("".join(collective_exceptions))

        return loaded_videos
