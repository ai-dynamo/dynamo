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
import functools
import inspect
import logging
import re
import threading
from contextvars import ContextVar
from typing import Any, Awaitable, Callable, Dict, Final, List
from urllib.parse import urlparse

import numpy as np

from dynamo.common.http import HttpConfigurationError, HttpStatusError, fetch_bytes
from dynamo.common.http.url_validator import (
    UrlValidationError,
    UrlValidationPolicy,
    describe_media_source,
    validate_media_url,
)
from dynamo.common.multimodal.codec_errors import MissingMediaDecoderError
from dynamo.common.multimodal.codec_errors import (
    has_video_container as _has_video_container,
)
from dynamo.common.multimodal.codec_errors import video_decoder_missing
from dynamo.common.multimodal.media_source import (
    is_local_media_url,
    read_local_media_bytes,
)
from dynamo.common.multimodal.nvdec_decoder import (
    DecodedVideoBudget,
    DecodedVideoTooLargeError,
    VideoSamplingError,
    decode_video_nvdec,
    probe_video_codec,
    should_use_nvdec,
)
from dynamo.common.utils.media_decoder import (
    DEFAULT_FRONTEND_VIDEO_NUM_FRAMES,
    configured_video_num_frames,
)
from dynamo.common.utils.runtime import run_async

from dynamo.common.http.media_reference import max_media_bytes  # isort: skip

vllm_video: Any
vllm_video_decoders: Any
try:
    import vllm.envs as vllm_envs
    from vllm.multimodal import video as _vllm_video
    from vllm.multimodal import video_decoders as _vllm_video_decoders
except ImportError:  # vLLM is optional in the other backend images.
    vllm_video = vllm_video_decoders = None
else:
    vllm_video = _vllm_video
    vllm_video_decoders = _vllm_video_decoders

logger = logging.getLogger(__name__)

_request_video_budget: ContextVar[DecodedVideoBudget | None] = ContextVar(
    "request_video_budget", default=None
)


class _VideoDecodeBudget:
    def __init__(self, request: DecodedVideoBudget) -> None:
        self.request = request
        self.charged = 0

    def charge(self, size: int) -> None:
        if size > 0:
            self.request.charge(size)
            self.charged += size

    def release(self) -> None:
        self.request.release(self.charged)
        self.charged = 0


class _VideoDecodeWork:
    """Keep an active decoder's reservation until its thread exits."""

    def __init__(self, budget: Any) -> None:
        self._budget = budget
        self._lock = threading.Lock()
        self._is_active = False
        self._is_cancelled = False

    def cancel(self) -> None:
        with self._lock:
            self._is_cancelled = True
            if not self._is_active and isinstance(self._budget, _VideoDecodeBudget):
                self._budget.release()

    def run(self, decode: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            if self._is_cancelled:
                raise asyncio.CancelledError
            self._is_active = True
        try:
            return decode(*args, **kwargs)
        finally:
            with self._lock:
                self._is_active = False
                if self._is_cancelled and isinstance(self._budget, _VideoDecodeBudget):
                    self._budget.release()


# OpenCV's own video backend raises this when VideoCapture opens nothing.
_FAILED_OPEN = "Could not open video stream"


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
    except Exception:  # noqa: BLE001 - a broken import has no usable video backend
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


def portable_video_io_defaults(video_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Return frame sampling options that can be shared with another process."""
    defaults = {
        key: video_kwargs[key]
        for key in (
            "fps",
            "frame_sample_mode",
            "max_duration",
            "max_fps",
            "max_frames",
            "min_frames",
            "num_frames",
            "sampling_fps",
        )
        if key in video_kwargs
    }
    if video_kwargs.get("uniform_sampling") is True or is_uniform_video_backend(
        video_kwargs.get("video_backend")
    ):
        defaults["uniform_sampling"] = True
    return defaults


def has_explicit_video_sampling(media_io_kwargs: Dict[str, Any] | None) -> bool:
    """Whether merged video options specify a frame count or rate."""
    kwargs = media_io_kwargs or {}
    return any(
        isinstance(kwargs.get(key), (int, float))
        and not isinstance(kwargs.get(key), bool)
        and (kwargs[key] > 0 or kwargs[key] == -1)
        for key in ("num_frames", "fps")
    )


def is_uniform_video_backend(name: str | None) -> bool:
    """Whether a registered backend uses vLLM's uniform frame selection."""
    if not name:
        return False
    backend = vllm_video.VIDEO_LOADER_REGISTRY.name2class.get(name)
    return backend is not None and (
        backend.compute_frames_index_to_sample.__func__
        == vllm_video.VideoBackend.compute_frames_index_to_sample.__func__
    )


def uniform_video_backend(video_kwargs: Dict[str, Any]) -> str:
    """Keep a configured uniform decoder when applying frame limits."""
    configured = (
        video_kwargs.get("video_backend") or vllm_envs.VLLM_VIDEO_LOADER_BACKEND
    )
    return configured if is_uniform_video_backend(configured) else "opencv"


# vLLM samplers whose ``load_bytes`` keeps the frames ``compute_frames_index_to_sample``
# picks, so NVDEC can match them; True if it repeats the last frame (vLLM 0.34.0).
_NVDEC_MODEL_SAMPLERS: Final[dict[str, bool]] = {
    "qwen3_vl": False,
    "qwen2_vl": False,
    "opencv_dynamic": False,
    "glm46v": False,
    "glm5next": False,
    "llava_onevision2": False,
    "muse_spark": False,
    "glmga": True,
    "clef_omni": True,
    "molmo2": False,
}


def _nvdec_model_sampler(media_io: Any) -> str | None:
    """The registry name of ``media_io``'s sampler if NVDEC can follow it."""
    loader = getattr(media_io, "video_loader", None)
    if loader is None:
        return None
    if vllm_video is None:
        return None
    for name, cls in vllm_video.VIDEO_LOADER_REGISTRY.name2class.items():
        if type(loader) is cls:
            return name if name in _NVDEC_MODEL_SAMPLERS else None
    return None


_SHORT_CLIP_SAMPLERS: Final = (
    "qwen2_vl",
    "opencv_dynamic",
    "glmga",
    "glm46v",
    "glm5next",
)


@functools.lru_cache(maxsize=len(_SHORT_CLIP_SAMPLERS))
def _short_clip_video_backend(name: str) -> type:
    backend = vllm_video.VIDEO_LOADER_REGISTRY.name2class[name]

    def select(cls, source, target, **kwargs):
        sampling_fps = target.fps
        if name == "glmga":
            sampling_fps = min(sampling_fps, backend._MAX_FPS)
        elif name == "glm46v":
            sampling_fps = backend._DYNAMIC_FPS_THRESHOLDS[30] * kwargs.get(
                "temporal_patch_size", 2
            )
        elif name == "glm5next" and sampling_fps <= 0:
            sampling_fps = backend._DEFAULT_FPS
        short_clip = (
            sampling_fps > 0
            and source.original_fps > 0
            and (
                (
                    name == "qwen2_vl"
                    and source.total_frames_num < kwargs.get("temporal_patch_size", 2)
                )
                or (name != "qwen2_vl" and 0 < source.duration * sampling_fps < 1)
            )
        )
        if not short_clip:
            return backend.compute_frames_index_to_sample(source, target, **kwargs)
        uniform_target = vllm_video_decoders.VideoTargetMetadata(
            target.num_frames, -1, target.max_duration
        )
        return vllm_video.VideoBackend.compute_frames_index_to_sample(
            source, uniform_target
        )

    return type(
        "ShortClipVideoBackend",
        (backend,),
        {"compute_frames_index_to_sample": classmethod(select)},
    )


class VideoLoader:
    # Read by the TensorRT-LLM and SGLang workers; the vLLM path reads
    # DYN_MM_VIDEO_NUM_FRAMES per instance.
    NUM_FRAMES_DEFAULT = (
        configured_video_num_frames() or DEFAULT_FRONTEND_VIDEO_NUM_FRAMES
    )

    def __init__(
        self,
        http_timeout: float = 60.0,
        num_frames: int | None = None,
        enable_frontend_decoding: bool = False,
        url_policy: UrlValidationPolicy | None = None,
        video_backend: str | None = None,
        max_decoded_bytes: int | None = None,
        video_io_defaults: Dict[str, Any] | None = None,
        model_video_sampler: bool = True,
        video_frame_limits: Dict[str, Any] | None = None,
    ) -> None:
        """``video_backend`` names the model's registered vLLM video sampler.

        ``num_frames`` (or ``DYN_MM_VIDEO_NUM_FRAMES``) fixes the frame count.
        Model samplers such as ``qwen3_vl`` ignore a frame count, so a fixed
        count keeps vLLM's uniform sampler and ``video_backend`` is dropped. A
        request whose ``media_io_kwargs`` set a positive ``num_frames`` or
        ``fps`` also gets the uniform sampler. Otherwise frames are chosen as
        ``vllm serve`` chooses them.

        ``max_decoded_bytes`` bounds the frames NVDEC decodes for the model
        sampler, whose frame count grows with the clip's length; a larger clip
        is rejected with HTTP 413.
        """
        self._http_timeout = int(http_timeout)
        self._num_frames = (
            num_frames if num_frames is not None else configured_video_num_frames()
        )
        self._automatic_video_backend = video_backend
        self._video_backend = video_backend if self._num_frames is None else None
        self._model_video_sampler = model_video_sampler
        self._max_decoded_bytes = max_decoded_bytes
        self._video_io_defaults = dict(video_io_defaults or {})
        self._video_frame_limits = dict(video_frame_limits or {})
        if (
            self._video_backend is not None
            and self._video_backend not in _NVDEC_MODEL_SAMPLERS
        ):
            logger.warning(
                "NVDEC samples H.264 and H.265 clips uniformly for the %s video "
                "sampler; other codecs use the sampler, as vllm serve does",
                self._video_backend,
            )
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

    def video_io_kwargs(
        self, media_io_kwargs: Dict[str, Any] | None = None
    ) -> Dict[str, Any]:
        """Merge the options used by decoding and the processor cache."""
        _, VideoMediaIO, _ = _require_vllm_video_media()
        runtime = media_io_kwargs or {}
        sampling_policy = (
            runtime.get("uniform_sampling") if self._model_video_sampler else None
        )
        defaults = dict(self._video_io_defaults)
        if isinstance(sampling_policy, bool):
            for key in portable_video_io_defaults(defaults):
                defaults.pop(key, None)
        defaults = {**self._video_frame_limits, **defaults}
        defaults.setdefault("video_backend", vllm_envs.VLLM_VIDEO_LOADER_BACKEND)
        inherited_decoder = False
        model_backend = (
            self._automatic_video_backend
            if sampling_policy is False
            else self._video_backend
        )
        if model_backend is not None and (
            sampling_policy is False or not self._video_io_defaults.get("video_backend")
        ):
            model_loader = vllm_video.VIDEO_LOADER_REGISTRY.name2class[model_backend]
            configured_decoder = defaults["video_backend"]
            if (
                "backend" not in defaults
                and vllm_video.VIDEO_LOADER_REGISTRY.backend_requires_gpu(
                    configured_decoder
                )
                and "backend" in inspect.signature(model_loader.load_bytes).parameters
            ):
                defaults["backend"] = configured_decoder
                inherited_decoder = True
        if self._num_frames is not None and not isinstance(sampling_policy, bool):
            defaults["num_frames"] = self._num_frames
        kwargs = VideoMediaIO.merge_kwargs(defaults, runtime)
        requested_backend = runtime.get("video_backend")
        retained_backend = (
            requested_backend and kwargs.get("video_backend") == requested_backend
        )
        if inherited_decoder and retained_backend and "backend" not in runtime:
            kwargs.pop("backend", None)
        if sampling_policy is True:
            kwargs["video_backend"] = uniform_video_backend(kwargs)
            if inherited_decoder and "backend" not in runtime:
                kwargs.pop("backend", None)
        elif self._model_video_sampler and has_explicit_video_sampling(kwargs):
            if not retained_backend:
                kwargs["video_backend"] = uniform_video_backend(kwargs)
        elif (
            sampling_policy is False
            and self._model_video_sampler
            and not retained_backend
        ):
            if self._automatic_video_backend is not None:
                kwargs["video_backend"] = self._automatic_video_backend
        elif (
            self._video_backend is not None
            and not self._video_io_defaults.get("video_backend")
            and not retained_backend
        ):
            kwargs["video_backend"] = self._video_backend
        kwargs.pop("uniform_sampling", None)
        return kwargs

    def _create_vllm_video_io(
        self, media_io_kwargs: Dict[str, Any] | None = None
    ) -> Any:
        _, VideoMediaIO, ImageMediaIO = _require_vllm_video_media()
        video_io_kwargs = self.video_io_kwargs(media_io_kwargs)
        image_kwargs: Dict[str, Any] = {"image_mode": "RGB"}
        if self._max_decoded_bytes is not None and self._max_decoded_bytes > 0:
            shared = _request_video_budget.get() or DecodedVideoBudget(
                self._max_decoded_bytes
            )
            image_kwargs["decoded_budget"] = _VideoDecodeBudget(shared)
        media_io = VideoMediaIO(ImageMediaIO(**image_kwargs), **video_io_kwargs)
        media_io._dynamo_explicit_sampling = has_explicit_video_sampling(
            video_io_kwargs
        )
        return media_io

    async def _load_video_with_vllm(
        self, video_url: str, media_io_kwargs: Dict[str, Any] | None = None
    ) -> tuple[np.ndarray, Dict[str, Any]]:
        normalized_url = await validate_media_url(video_url, self._url_policy)
        media_io = self._create_vllm_video_io(media_io_kwargs)
        request_sampling = media_io._dynamo_explicit_sampling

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
            return await self._decode_video_bytes(
                content, media_io, normalized_url, request_sampling
            )

        # file:// and data: never touch the network, but they still deserve
        # hardware decode: without this they reach only the software decoder,
        # which the codec-compliant images do not ship, so H.264/H.265 from a
        # local file or data URI would fail despite NVDEC being available and
        # able to decode it. Reading is gated by the same url policy the vLLM
        # connector below uses, so this adds no local-read surface.
        if is_local_media_url(normalized_url):
            content = await read_local_media_bytes(normalized_url, self._url_policy)
            return await self._decode_video_bytes(
                content, media_io, normalized_url, request_sampling
            )

        connector = self._get_vllm_media_connector()
        return await connector.load_from_url_async(
            normalized_url, media_io, fetch_timeout=self._http_timeout
        )

    async def _decode_video_bytes(
        self,
        content: bytes,
        media_io: Any,
        source_url: str = "",
        request_sampling: bool = False,
    ) -> tuple[np.ndarray, Dict[str, Any]]:
        """Decode video bytes: H.264/H.265 on NVDEC, all else software.

        Bytes with no codec and no container are a client error. A probed
        codec, or a known container, stays a missing-decoder error.

        The NVDEC path honors the two ``media_io_kwargs`` that decide *which*
        frames come back -- ``num_frames`` and ``fps``. It samples uniformly
        just as vLLM does, unless ``_NVDEC_MODEL_SAMPLERS`` lists the model
        sampler, the operator set no ``num_frames`` and the request set no
        ``num_frames`` or ``fps`` (``request_sampling``); then that sampler
        picks the indices NVDEC decodes. Decoder keys (``backend``,
        ``seek_mode``, ...) name decoders NVDEC is not and are ignored for
        H.264/H.265. Only vLLM's video backend owns the full
        ``media_io_kwargs`` contract, so it is reached for royalty-free codecs,
        or for every clip when ``DYN_DISABLE_NVDEC=1``.
        """
        budget = getattr(getattr(media_io, "image_io", None), "decoded_budget", None)
        work = _VideoDecodeWork(budget)
        try:
            return await self._decode_video_with_budget(
                content, media_io, source_url, request_sampling, budget, work
            )
        except asyncio.CancelledError:
            work.cancel()
            raise
        except DecodedVideoTooLargeError as exc:
            if isinstance(budget, _VideoDecodeBudget):
                budget.release()
            raise HttpStatusError(
                413, "Video exceeds the decoded size limit", source_url
            ) from exc
        except BaseException:
            if isinstance(budget, _VideoDecodeBudget):
                budget.release()
            raise

    async def _decode_video_with_budget(
        self,
        content: bytes,
        media_io: Any,
        source_url: str,
        request_sampling: bool,
        budget: Any,
        work: _VideoDecodeWork,
    ) -> tuple[np.ndarray, Dict[str, Any]]:
        codec = probe_video_codec(content)
        if should_use_nvdec(codec):
            sampler = (
                None
                if not self._model_video_sampler or request_sampling
                else _nvdec_model_sampler(media_io)
            )
            logger.debug(
                "NVDEC decoding a %s clip with sampler=%s",
                codec,
                sampler or "uniform",
            )
            try:
                frames, metadata = await asyncio.to_thread(
                    work.run,
                    decode_video_nvdec,
                    content,
                    **self._extract_nvdec_args(media_io, sampler),
                )
                if vllm_video is not None and type(media_io.video_loader) is (
                    vllm_video.VIDEO_LOADER_REGISTRY.name2class.get("nemotron_vl")
                ):
                    metadata["original_video_bytes"] = content
                return frames, metadata
            except VideoSamplingError as exc:
                raise HttpStatusError(
                    400, "Invalid video sampling", source_url
                ) from exc
            except DecodedVideoTooLargeError:
                raise
            except Exception as exc:  # noqa: BLE001 - fall back to software decode
                if isinstance(budget, _VideoDecodeBudget):
                    budget.release()
                logger.warning(
                    "NVDEC decode failed for a %s clip (%s); using software decode",
                    codec,
                    exc,
                )
        software_sampler = _nvdec_model_sampler(media_io)
        if software_sampler is not None and software_sampler in _SHORT_CLIP_SAMPLERS:
            media_io.video_loader = _short_clip_video_backend(software_sampler)()
        try:
            return await asyncio.to_thread(work.run, media_io.load_bytes, content)
        except DecodedVideoTooLargeError:
            raise
        except ImportError as exc:
            if not _attributable_to_cv2(exc):
                raise
            if _is_non_video(content, codec):
                raise _unsupported_video_input(source_url, exc) from exc
            raise video_decoder_missing(
                "vllm", "opencv-python-headless", "cv2", codec, cause=str(exc)
            ) from exc
        except (OSError, SystemError, ValueError) as exc:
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

    def _extract_nvdec_args(
        self, media_io: Any, sampler: str | None = None
    ) -> dict[str, Any]:
        fallback = self._num_frames or DEFAULT_FRONTEND_VIDEO_NUM_FRAMES
        num_frames = getattr(media_io, "num_frames", fallback)
        if not isinstance(num_frames, int) or num_frames < 1:
            num_frames = fallback

        fps = (getattr(media_io, "kwargs", None) or {}).get("fps", -1)
        try:
            fps = float(fps)
        except (TypeError, ValueError):
            logger.warning("Ignoring non-numeric video media_io fps: %r", fps)
            fps = -1.0

        args: dict[str, Any] = {
            "num_frames": num_frames,
            "fps": fps,
        }
        if sampler is not None:
            args["select_indices"] = self._model_frame_selector(media_io)
            args["prepare_source_fps"] = self._model_source_fps(media_io)
            args["pad_to_even"] = _NVDEC_MODEL_SAMPLERS[sampler]
            if sampler == "clef_omni":
                args["pad_indices"] = True
            if self._max_decoded_bytes is not None:
                args["max_decoded_bytes"] = self._max_decoded_bytes
        budget = getattr(getattr(media_io, "image_io", None), "decoded_budget", None)
        if budget is not None:
            args["charge_decoded_bytes"] = budget.charge
        return args

    @staticmethod
    def _model_source_fps(media_io: Any) -> Callable[[int, float], float]:
        def prepare(total: int, fps: float) -> float:
            source = media_io.video_loader._prepare_source(
                vllm_video_decoders.VideoSourceMetadata(
                    total, fps, total / fps if fps > 0 else 0
                )
            )
            return source.original_fps

        return prepare

    @staticmethod
    def _model_frame_selector(media_io: Any) -> Callable[[int, float], list[int]]:
        """Frame indices ``media_io``'s sampler would pick, for the NVDEC branch.

        Rebuilds the target that the sampler's ``load_bytes`` would build from
        ``media_io``. Options of vLLM's software decoders are dropped: NVDEC
        does the decoding, so they do not apply.
        """
        loader = media_io.video_loader
        sampler = _nvdec_model_sampler(media_io)
        if sampler is not None and sampler in _SHORT_CLIP_SAMPLERS:
            loader = _short_clip_video_backend(sampler)()
        load = (
            loader.load_bytes_opencv
            if _nvdec_model_sampler(media_io) == "molmo2"
            else loader.load_bytes
        )
        params = inspect.signature(load).parameters

        def default(name: str, fallback: Any) -> Any:
            param = params.get(name)
            if param is None or param.default is inspect.Parameter.empty:
                return fallback
            return param.default

        kwargs = dict(media_io.kwargs)
        target = vllm_video_decoders.VideoTargetMetadata(
            num_frames=media_io.num_frames,
            fps=kwargs.pop(
                "fps",
                kwargs.pop("sampling_fps", default("fps", default("sampling_fps", -1))),
            ),
            max_duration=kwargs.pop("max_duration", default("max_duration", 300)),
        )
        if _nvdec_model_sampler(media_io) == "molmo2":
            kwargs.setdefault("frame_sample_mode", default("frame_sample_mode", None))
            kwargs.setdefault("max_fps", default("max_fps", 2))
        kwargs.pop("frame_recovery", None)
        kwargs.pop("backend", None)
        decoder_options = {
            name
            for options in vllm_video_decoders._BACKEND_OPTION_DEFAULTS.values()
            for name in options
        }
        sampling_kwargs = {k: v for k, v in kwargs.items() if k not in decoder_options}

        def select(total_frames: int, source_fps: float) -> list[int]:
            source = loader._prepare_source(
                vllm_video_decoders.VideoSourceMetadata(
                    total_frames, source_fps, total_frames / source_fps
                )
            )
            return list(
                loader.compute_frames_index_to_sample(
                    source=source, target=target, **sampling_kwargs
                )
            )

        return select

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
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "Sampled video %s: backend=%s frames_indices=%s",
                    describe_media_source(video_url),
                    metadata.get("video_backend"),
                    metadata.get("frames_indices"),
                )
            return np.ascontiguousarray(frames), metadata
        except FileNotFoundError:
            raise
        except HttpStatusError as exc:
            action = {
                413: "Video too large to decode",
                415: "Unsupported video loading",
            }.get(exc.status, "URL rejected loading video")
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

        shape = decoded_metadata.get("shape")
        if (
            not isinstance(shape, (list, tuple))
            or len(shape) != 4
            or any(
                not isinstance(size, int) or isinstance(size, bool) or size <= 0
                for size in shape
            )
            or shape[-1] != 3
        ):
            raise ValueError(
                "Decoded video shape must be positive RGB [frames, height, width, 3]"
            )
        dtype = decoded_metadata.get("dtype", "uint8")
        if not isinstance(dtype, str) or dtype.lower() != "uint8":
            raise ValueError("Decoded video dtype must be uint8")

        budget = None
        if self._max_decoded_bytes is not None and self._max_decoded_bytes > 0:
            shared = _request_video_budget.get() or DecodedVideoBudget(
                self._max_decoded_bytes
            )
            budget = _VideoDecodeBudget(shared)
            try:
                budget.charge(shape[0] * shape[1] * shape[2] * shape[3])
            except DecodedVideoTooLargeError as exc:
                raise HttpStatusError(
                    413, "Video exceeds the decoded size limit", "decoded"
                ) from exc

        receive_task = asyncio.create_task(
            self._receive_decoded_video(decoded_metadata)
        )
        try:
            return await asyncio.shield(receive_task)
        except asyncio.CancelledError:

            def release_after_receive(task):
                if budget is not None:
                    budget.release()
                if not task.cancelled():
                    task.exception()

            receive_task.add_done_callback(release_after_receive)
            raise
        except BaseException:
            if budget is not None:
                budget.release()
            raise

    async def _receive_decoded_video(
        self, decoded_metadata: Dict[str, Any]
    ) -> tuple[np.ndarray, Dict[str, Any]]:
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

        token = None
        if self._max_decoded_bytes is not None and self._max_decoded_bytes > 0:
            token = _request_video_budget.set(
                DecodedVideoBudget(self._max_decoded_bytes)
            )
        try:
            results = await asyncio.gather(*video_futures, return_exceptions=True)
        finally:
            if token is not None:
                _request_video_budget.reset(token)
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
