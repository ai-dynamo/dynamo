# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An NVDEC-backed decoder that satisfies SGLang's ``VideoDecoderWrapper`` contract.

SGLang chooses which frames a video model sees. ``preprocess_video`` reads the
*source* frame count and frame rate, applies the model's ``vision_config.video``
policy (``fps`` / ``nframes`` / ``min_frames`` / ``max_frames``) via
``smart_nframes``, and only then asks the decoder for those specific frames::

    is_video_obj = isinstance(vr, VideoDecoderWrapper)
    if not is_video_obj:
        return vr, None
    total_frames, video_fps = len(vr), vr.avg_fps
    nframes = smart_nframes(video_config, total_frames=total_frames, video_fps=video_fps)
    idx = np.unique(np.linspace(0, total_frames - 1, num=nframes, dtype=np.int64))
    video = vr.get_frames_as_tensor(idx.tolist())

Handing SGLang a pre-sampled ndarray takes the ``return vr, None`` branch, which
discards that policy: the model gets a backend-global frame count instead of the
count its own config asks for, with no true source metadata. Handing it this
class instead keeps frame selection where it belongs and reports real values.

The gate is ``isinstance``, so subclassing is required -- duck typing does not
pass. Three properties of the upstream class make that safe (verified against
``v0.5.16:python/sglang/srt/utils/video_decoder.py``):

* The module imports cleanly with neither torchcodec nor decord installed --
  ``_BACKEND`` falls back to ``"decord"`` and the import of decord is deferred to
  construction. So the base class is importable in the codec-compliant image even
  though both software decoders are stripped from it.
* ``close()`` touches only ``self._tmp_path`` and ``__del__`` just calls
  ``close()``. ``SimpleDecoder`` needs a file path and reads lazily, so the temp
  file has to outlive construction; recording it in ``_tmp_path`` makes the
  inherited cleanup exactly right.
* Only ``__len__``, ``avg_fps`` and ``get_frames_as_tensor`` are on the
  ``preprocess_video`` path.
"""

from __future__ import annotations

import asyncio
import importlib
import logging
import math
import os
import sys
import tempfile
from dataclasses import dataclass, replace
from typing import Any, Final
from urllib.parse import urlparse
from urllib.request import url2pathname

import numpy as np

from dynamo.common.http import fetch_bytes
from dynamo.common.http.media_reference import max_media_bytes
from dynamo.common.http.url_validator import (
    UrlValidationError,
    UrlValidationPolicy,
    describe_media_source,
    normalize_allowed_domain,
    validate_local_path,
    validate_media_url,
)
from dynamo.common.multimodal.codec_errors import video_decoder_missing
from dynamo.common.multimodal.media_source import (
    is_local_media_url,
    read_local_media_bytes,
)
from dynamo.common.multimodal.nvdec_decoder import (
    DISABLE_ENV,
    _frame_to_rgb_hwc,
    _gpu_id,
    _source_fps,
    nvdec_available,
    probe_video_codec,
    should_use_nvdec,
)
from dynamo.common.utils.env import env_bool

logger = logging.getLogger(__name__)

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

try:
    from sglang.srt.utils.video_decoder import VideoDecoderWrapper

    SGLANG_VIDEO_DECODER_AVAILABLE = True
except (ImportError, OSError):  # SGLang absent (unit tests) or interface moved
    VideoDecoderWrapper = object  # type: ignore[assignment,misc]
    SGLANG_VIDEO_DECODER_AVAILABLE = False

try:
    from dynamo.sglang._compat import get_encoder_preprocessor_modules
except (ImportError, OSError):  # _compat imports sglang.srt at top level
    get_encoder_preprocessor_modules = None  # type: ignore[assignment]

# Latched so the pinned-memory regression warning is emitted once, not per request.
_PIN_MEMORY_WARNED = False


class NvdecVideoDecoder(VideoDecoderWrapper):  # type: ignore[misc,valid-type]
    """Random-access NVDEC decoder over in-memory video bytes.

    Construct from the bytes Dynamo has already fetched and policy-validated, so
    the SSRF checks in ``validate_media_url`` / ``fetch_bytes`` still apply.
    SGLang's own ``_normalize_video_input`` would fetch http(s) with no policy
    check at all, which is why the bytes are passed in rather than the URL.
    """

    def __init__(self, data: bytes, gpu_id: int | None = None) -> None:
        import PyNvVideoCodec as nvc

        if gpu_id is None:
            gpu_id = _gpu_id()

        # SimpleDecoder takes a PATH and reads frames lazily, so the file must
        # outlive __init__. Mirrors what the parent's decord-bytes branch does.
        fd, tmp_path = tempfile.mkstemp(suffix=".mp4")
        try:
            os.write(fd, data)
        finally:
            os.close(fd)

        # Deliberately not calling super().__init__(): it would construct a
        # decord/torchcodec decoder, which this image does not ship. Set the
        # attributes it would have set so inherited members still work --
        # close()/__del__ need _tmp_path, and source_bytes reads the rest.
        self._source = tmp_path
        self._source_bytes = data
        self._source_path: str | None = None
        # Annotated because close() clears it; without this mypy infers `str`
        # from the assignment and rejects the reset.
        self._tmp_path: str | None = tmp_path
        self._num_decode_threads = 1
        self._tc_kwargs: dict[str, Any] = {}
        # Initialized before SimpleDecoder so close() on the construction-failure
        # path (and frame_shape's lazy fallback) can never see them unset.
        self._decoder: Any = None
        self._frame_shape: tuple[int, int] | None = None

        try:
            self._decoder = nvc.SimpleDecoder(
                tmp_path,
                gpu_id=gpu_id,
                output_color_type=nvc.OutputColorType.RGB,
                use_device_memory=False,
            )
            if len(self._decoder) <= 0:
                raise RuntimeError("NVDEC opened the video but reports no frames")
        except Exception:
            # Do not leak the temp file when construction fails -- __del__ never
            # runs for an object whose __init__ raised.
            self.close()
            raise

    # __len__, close and __del__ are defined here rather than inherited. The
    # parent's versions are equivalent, but when SGLang is unavailable the base
    # collapses to `object` (see the import guard above) and inheriting nothing
    # would silently break len() and leak temp files under unit test.

    def __len__(self) -> int:
        return len(self._decoder)

    def close(self) -> None:
        """Release the decoder and the backing temp file.

        Idempotent; safe before _decoder exists. Dropping the SimpleDecoder
        reference frees the NVDEC hardware session promptly instead of waiting
        for the garbage collector.
        """
        self._decoder = None
        tmp_path = getattr(self, "_tmp_path", None)
        if tmp_path is not None:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            self._tmp_path = None

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001 - never raise from a finalizer
            pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    @property
    def avg_fps(self) -> float:
        """True source frame rate. Never 0 -- see ``_source_fps``."""
        return _source_fps(self._decoder)

    @property
    def frame_shape(self) -> tuple[int, int]:
        """``(height, width)`` of decoded frames, matching the parent's contract.

        ``VideoDecoderWrapper._check_batch_size`` unpacks
        ``height, width = self.frame_shape``, so this is a 2-tuple. SGLang's
        video preprocessors read it before pulling frames, so it must not
        trigger a full decode; it falls back to decoding frame 0 only when the
        stream metadata lacks dimensions, and the result is cached either way.
        """
        if self._frame_shape is not None:
            return self._frame_shape
        get_meta = getattr(self._decoder, "get_stream_metadata", None)
        meta = get_meta() if callable(get_meta) else None
        height = getattr(meta, "height", None)
        width = getattr(meta, "width", None)
        if (
            isinstance(height, int)
            and not isinstance(height, bool)
            and isinstance(width, int)
            and not isinstance(width, bool)
            and height > 0
            and width > 0
        ):
            self._frame_shape = (int(height), int(width))
            return self._frame_shape
        shape = self[0].shape
        if len(shape) != 3 or shape[2] != 3:
            raise RuntimeError(
                f"NVDEC frame has unexpected shape {shape}; expected (H,W,3)"
            )
        self._frame_shape = (int(shape[0]), int(shape[1]))
        return self._frame_shape

    def _get_frames_array(self, indices: list[int]) -> np.ndarray:
        """Frames at ``indices`` as an NHWC uint8 numpy array."""
        if not indices:
            raise ValueError("get_frames_at requires at least one index")
        frames = [_frame_to_rgb_hwc(self._decoder[int(i)]) for i in indices]
        arr = np.ascontiguousarray(np.stack(frames)).astype(np.uint8, copy=False)
        if arr.ndim != 4 or arr.shape[-1] != 3:
            raise RuntimeError(
                f"NVDEC frames have unexpected shape {arr.shape}; expected (N,H,W,3)"
            )
        return arr

    def get_frames_at(self, indices: list[int]) -> np.ndarray:
        """Frames at ``indices`` as an NHWC uint8 numpy array."""
        return self._get_frames_array(indices)

    def get_frames_as_tensor(self, indices: list):
        """Frames at ``indices`` as an NHWC uint8 CPU tensor in pinned memory.

        NHWC because ``preprocess_video`` immediately does
        ``video.permute(0, 3, 1, 2)``. Pinned host memory matches the parent's
        decord branch and keeps the tensor off the GPU, which also avoids the
        ``pin_memory()`` failure that a CUDA-resident tensor would raise.
        """
        if torch is None:
            raise ImportError("torch is required for get_frames_as_tensor")
        arr = self._get_frames_array(indices)
        tensor = torch.from_numpy(arr)
        try:
            return tensor.pin_memory()
        except RuntimeError as exc:
            # Pinned host memory is the point of this return type: it lets the
            # downstream host-to-device copy run async instead of staging through
            # a bounce buffer, and it is what the upstream decord branch does.
            # Losing it is a real throughput regression, so say so loudly -- once,
            # since this sits on the per-request path. The only expected cause is
            # a host whose default accelerator is not CUDA (a non-CUDA dev box);
            # on a deployed encode worker, which requires CUDA for NVDEC anyway,
            # this should never fire. Serving unpinned still beats failing the
            # request outright.
            global _PIN_MEMORY_WARNED
            if not _PIN_MEMORY_WARNED:
                _PIN_MEMORY_WARNED = True
                logger.warning(
                    "pin_memory() failed (%s); serving video frames from unpinned "
                    "host memory. Host-to-device transfer is slower than designed "
                    "-- expect reduced encode throughput. This is not expected on "
                    "a CUDA host.",
                    exc,
                )
            return tensor

    def __getitem__(self, idx):
        """Single frame as numpy NHWC uint8, matching the parent's contract."""
        return _frame_to_rgb_hwc(self._decoder[int(idx)])


# SGLang model types whose video preprocessing needs per-frame timestamps from
# ``video_metadata`` (the ``for m in video_metadata: m.get("fps")`` branch in
# sglang.srt.disaggregation.encode_server / base_processor). Routing these
# through NVDEC stays gated pending end-to-end timestamp validation; models on
# the ``video_grid_thw`` path (qwen2.5 family) never read the metadata.
NVDEC_UNSAFE_MODEL_TYPES = frozenset(
    {"qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe", "intern_s2_preview"}
)

# SGLang 1.0.0 model types / multimodal processors that read raw
# ``request_obj.video_data`` URLs or bytes themselves instead of routing
# through ``load_video`` -> ``VideoDecoderWrapper``, so wrapping their inputs
# in ``NvdecVideoDecoder`` would break them.
NVDEC_RAW_VIDEO_MODEL_TYPES = frozenset(
    {
        "dots3_note",
        "moss_vl",
        "bailing_moe_v3_vl",
        "bailingmm_moe_v2_lite",
        "bailingmm",
        "mimo_v2",
        "mimo_v2_flash",
    }
)
NVDEC_RAW_VIDEO_PROCESSORS = frozenset(
    {
        "DotsNoteOmniProcessor",
        "MossVLImageProcessor",
        "BailingMMMultimodalProcessor",
        "MiMoV2Processor",
        "TransformersAutoMultimodalProcessor",
    }
)


def software_video_decoder_imports() -> bool:
    """True when SGLang's software video decoder (torchcodec or decord)
    actually imports -- not merely resolves to a spec."""
    for module in ("torchcodec", "decord"):
        try:
            importlib.import_module(module)
            return True
        # torchcodec raises RuntimeError when its native FFmpeg shared libs are
        # missing -- the same probe SGLang's video_decoder.py runs. Unexpected
        # errors (TypeError and friends) still propagate.
        except (ImportError, OSError, RuntimeError):
            continue
    return False


def engine_model_type(engine: Any) -> str:
    """The engine's HF ``model_type`` (``""`` when it cannot be read)."""
    tokenizer_manager = getattr(engine, "tokenizer_manager", None)
    model_config = getattr(tokenizer_manager, "model_config", None)
    hf_config = getattr(model_config, "hf_config", None)
    return getattr(hf_config, "model_type", "") or ""


def engine_mm_processor_name(engine: Any) -> str:
    """Class name of the engine's loaded multimodal processor (``""`` if absent)."""
    tokenizer_manager = getattr(engine, "tokenizer_manager", None)
    mm_processor = getattr(tokenizer_manager, "mm_processor", None)
    return type(mm_processor).__name__ if mm_processor is not None else ""


def nvdec_video_enabled(model_type: str = "", *, mm_processor_name: str = "") -> bool:
    """Whether video URLs should be routed through NVDEC on this worker."""
    if env_bool(DISABLE_ENV):
        return False
    if not nvdec_available():
        return False
    if (
        model_type in NVDEC_UNSAFE_MODEL_TYPES
        or model_type in NVDEC_RAW_VIDEO_MODEL_TYPES
    ):
        return False
    return mm_processor_name not in NVDEC_RAW_VIDEO_PROCESSORS


DEFAULT_MEDIA_FETCH_TIMEOUT_SECS: Final = 30.0
_MIB: Final = 1024 * 1024


def _extract_allowed_domains(raw: Any) -> frozenset[str] | None:
    """Normalize a raw allowlist value to a ``frozenset``, or ``None``.

    Bare strings/bytes and non-container values (a ``MagicMock`` attribute,
    for one) read as "not configured", never as one domain.
    """
    if (
        raw is None
        or isinstance(raw, (str, bytes))
        or not isinstance(raw, (list, tuple, set, frozenset))
        or not raw
    ):
        return None
    return frozenset(normalize_allowed_domain(domain) for domain in raw)


def _positive_int(raw: Any) -> int | None:
    return (
        raw if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0 else None
    )


def _positive_float(raw: Any) -> float | None:
    return (
        float(raw)
        if isinstance(raw, (int, float))
        and not isinstance(raw, bool)
        and math.isfinite(raw)
        and raw > 0
        else None
    )


def _extract_local_paths(raw: Any) -> tuple[str, ...] | None:
    """Normalize a raw local-path list to a tuple, or ``None`` when unset.

    An explicitly empty list returns ``()`` -- not ``None`` -- so a configured
    allowlist of zero paths fails closed and rejects every local path.
    """
    if (
        raw is None
        or isinstance(raw, (str, bytes))
        or not isinstance(raw, (list, tuple, set, frozenset))
    ):
        return None
    return tuple(p.strip() for p in raw if isinstance(p, str) and p.strip())


@dataclass(frozen=True)
class SglangMediaSecurityPolicy:
    """Effective media-fetch settings configured on an SGLang engine."""

    allowed_domains: frozenset[str] | None = None
    max_file_size_bytes: int | None = None
    timeout: float | None = None
    allow_local_files: bool = True
    allowed_local_paths: tuple[str, ...] | None = None


def engine_media_security_policy(
    engine: Any = None, server_args: Any = None
) -> SglangMediaSecurityPolicy:
    """SGLang's effective media security settings on this worker.

    Reads the same places SGLang 1.0.0 resolves them: the loaded ``media_io``
    module's ``media_url_security_config()`` (or its fallback attributes), the
    server args reachable from the engine, and the runtime context's loaded
    multimodal module. Only modules already in ``sys.modules`` are consulted
    -- resolving the policy must not import SGLang as a side effect.
    """
    media_io = sys.modules.get("sglang.srt.multimodal.media_io")
    config: Any = None
    if media_io is not None:
        get_config = getattr(media_io, "media_url_security_config", None)
        if callable(get_config):
            result = get_config()
            if isinstance(result, (tuple, list)):
                config = result

    def _config_item(index: int) -> Any:
        return config[index] if config is not None and len(config) > index else None

    runtime_context = sys.modules.get("sglang.srt.runtime_context")
    mm = None
    if runtime_context is not None:
        get_mm = getattr(runtime_context, "get_mm", None)
        if callable(get_mm):
            try:
                mm = get_mm()
            except (RuntimeError, LookupError, AttributeError):
                pass

    sources = [
        server_args,
        getattr(engine, "server_args", None),
        getattr(getattr(engine, "tokenizer_manager", None), "server_args", None),
        mm,
    ]

    # allowed_domains: first non-empty set wins.
    allowed_domains: frozenset[str] | None = None
    if media_io is not None:
        allowed_domains = _extract_allowed_domains(
            _config_item(0)
            if config is not None
            else getattr(media_io, "_allowed_media_domains", None)
        )
    if allowed_domains is None:
        for src in sources:
            allowed_domains = _extract_allowed_domains(
                getattr(src, "allowed_media_domains", None)
            )
            if allowed_domains:
                break

    # max_file_size_bytes: the strictest positive cap across all sources wins.
    caps: list[int] = []
    if media_io is not None:
        size_fn = getattr(media_io, "media_url_max_file_size_bytes", None)
        if callable(size_fn):
            cap = _positive_int(size_fn())
        else:
            cap = _positive_int(_config_item(1))
            if cap is not None:
                cap *= _MIB
            else:
                cap = _positive_int(
                    getattr(media_io, "_media_url_max_file_size_bytes", None)
                )
        if cap is not None:
            caps.append(cap)
    for src in sources:
        mb = _positive_int(getattr(src, "media_url_max_file_size_mb", None))
        # 0 means unlimited in SGLang and contributes no extra cap.
        if mb is not None:
            caps.append(mb * _MIB)
    max_file_size_bytes = min(caps) if caps else None

    # timeout: first positive value wins.
    timeout: float | None = None
    if media_io is not None:
        timeout = _positive_float(
            _config_item(2)
            if config is not None
            else getattr(media_io, "_media_url_timeout", None)
        )
    if timeout is None:
        for src in sources:
            timeout = _positive_float(getattr(src, "media_url_timeout", None))
            if timeout is not None:
                break
    if timeout is None and media_io is not None:
        timeout_fn = getattr(media_io, "media_url_timeout", None)
        if callable(timeout_fn):
            try:
                timeout = _positive_float(timeout_fn(DEFAULT_MEDIA_FETCH_TIMEOUT_SECS))
            except (ValueError, TypeError):
                pass

    # allow_local_files: any explicit False wins.
    allow_local_files = True
    if media_io is not None and (
        _config_item(3) is False
        or getattr(media_io, "_allow_local_media_files", None) is False
    ):
        allow_local_files = False
    if allow_local_files:
        for src in sources:
            if getattr(src, "allow_local_media_files", None) is False:
                allow_local_files = False
                break

    # allowed_local_paths: first configured list wins (``()`` fails closed).
    allowed_local_paths: tuple[str, ...] | None = None
    if media_io is not None:
        allowed_local_paths = _extract_local_paths(
            _config_item(5)
            if config is not None
            else getattr(media_io, "_allowed_local_media_paths", None)
        )
    if allowed_local_paths is None:
        for src in sources:
            allowed_local_paths = _extract_local_paths(
                getattr(src, "allowed_local_media_paths", None)
            )
            if allowed_local_paths is not None:
                break

    return SglangMediaSecurityPolicy(
        allowed_domains=allowed_domains,
        max_file_size_bytes=max_file_size_bytes,
        timeout=timeout,
        allow_local_files=allow_local_files,
        allowed_local_paths=allowed_local_paths,
    )


def with_sglang_media_policy(
    policy: UrlValidationPolicy,
    *,
    media_policy: SglangMediaSecurityPolicy | None = None,
    engine: Any = None,
    server_args: Any = None,
) -> UrlValidationPolicy:
    """Intersect ``policy`` with SGLang's effective media security policy.

    Host allowlists intersect (an empty intersection stays ``frozenset()`` --
    it fails closed and rejects every host). Local files are refused only when
    SGLang forbids them (``allow_local_files=False``): like
    ``media_io.py``'s ``_open_local_media_file``, a remote ``allowed_domains``
    list alone does not disable local media. When SGLang configures
    ``allowed_local_paths``, ``resolve_nvdec_video_input`` enforces them
    separately on top of ``policy.allowed_local_path``.
    """
    effective = (
        media_policy
        if media_policy is not None
        else engine_media_security_policy(engine, server_args)
    )

    if effective.allowed_domains is None:
        allowed_domains = policy.allowed_domains
    elif policy.allowed_domains is None:
        allowed_domains = effective.allowed_domains
    else:
        allowed_domains = policy.allowed_domains & effective.allowed_domains

    allowed_local_path = (
        policy.allowed_local_path if effective.allow_local_files else None
    )

    if (
        allowed_domains == policy.allowed_domains
        and allowed_local_path == policy.allowed_local_path
    ):
        return policy
    return replace(
        policy,
        allowed_domains=allowed_domains,
        allowed_local_path=allowed_local_path,
    )


def _validate_sglang_local_paths(
    local_path: str,
    policy: UrlValidationPolicy,
    allowed_local_paths: tuple[str, ...],
) -> None:
    """Require ``local_path`` inside one of SGLang's allowed roots.

    Reuses ``validate_local_path`` per root so symlink resolution and
    ``strict=True`` checking are never duplicated; an empty allowlist
    rejects every path.
    """
    for root in allowed_local_paths:
        try:
            validate_local_path(local_path, replace(policy, allowed_local_path=root))
            return
        except UrlValidationError:
            continue
    raise UrlValidationError(
        f"Path '{describe_media_source(local_path)}' is outside SGLang's "
        "allowed local media paths"
    )


def install_load_video_passthrough(
    *, require_encoder_preprocessor: bool = False
) -> None:
    """Let a pre-constructed decoder survive SGLang's ``load_video``.

    ``load_video`` (sglang.srt.utils.common, v0.5.16) returns
    ``list``/``tuple``/``Tensor``/``ndarray`` untouched, but has no case for an
    object that is already a ``VideoDecoderWrapper``: it falls through to
    ``_normalize_video_input``, which returns ``None`` for that type, and raises
    ``ValueError: Unsupported video input type``. Dynamo hands the engine an
    ``NvdecVideoDecoder`` so SGLang can drive frame selection itself, so teach
    ``load_video`` to pass such objects through.

    Patch the name **as bound in each importing module**: they do
    ``from sglang.srt.utils import load_video``, so rebinding
    ``sglang.srt.utils.load_video`` alone leaves those call sites untouched.
    The encoder preprocessor calls its own ``load_video`` binding, so patch
    that module as well as the multimodal mixin's, media_io's, the shared
    processor's, and the utils bindings. Idempotent; a no-op when SGLang is
    unavailable.

    With ``require_encoder_preprocessor=True`` (the multimodal encode worker),
    a missing encoder-preprocessor patch is warned about specifically: without
    it the decoder reaches ``load_video`` unpatched and the request fails with
    "Unsupported video input type". With ``False`` (plain LLM/VLM workers),
    patching ``multimodal_processor_mixin`` / ``media_io`` / ``base_processor``
    / ``sglang.srt.utils`` is enough, so only a completely unpatched install
    warns.
    """
    if not SGLANG_VIDEO_DECODER_AVAILABLE or VideoDecoderWrapper is object:
        return

    def _wrap(module, orig):
        def _load_video_passthrough(video_file, *args, **kwargs):
            if isinstance(video_file, VideoDecoderWrapper):
                return video_file
            return orig(video_file, *args, **kwargs)

        _load_video_passthrough._dynamo_nvdec_passthrough = True  # type: ignore[attr-defined]
        module.load_video = _load_video_passthrough

    encoder_modules = (
        get_encoder_preprocessor_modules()
        if get_encoder_preprocessor_modules is not None
        else ()
    )
    modules = list(encoder_modules)
    for module_path in (
        "sglang.srt.multimodal.multimodal_processor_mixin",
        "sglang.srt.multimodal.media_io",
        "sglang.srt.multimodal.processors.base_processor",
        "sglang.srt.utils",
        "sglang.srt.utils.common",
    ):
        try:
            modules.append(importlib.import_module(module_path))
        except (ImportError, OSError):
            continue
    seen_names = {module.__name__ for module in modules}
    for name, module in list(sys.modules.items()):
        if (
            module is not None
            and name not in seen_names
            and name.startswith("sglang.srt.multimodal.processors.")
            and getattr(module, "load_video", None) is not None
        ):
            modules.append(module)
            seen_names.add(name)

    patched: list[str] = []
    for module in modules:
        module_path = module.__name__
        orig = getattr(module, "load_video", None)
        if orig is None:
            continue
        if getattr(orig, "_dynamo_nvdec_passthrough", False):
            patched.append(module_path)
            continue
        _wrap(module, orig)
        patched.append(module_path)

    encoder_module_names = {module.__name__ for module in encoder_modules}
    if require_encoder_preprocessor:
        if not encoder_module_names.intersection(patched):
            # Without this one the decoder reaches load_video unpatched and the
            # request fails with "Unsupported video input type" rather than
            # falling back, so make the gap visible instead of waiting for a 400.
            logger.warning(
                "load_video passthrough not installed on encoder preprocessor "
                "(patched: %s); "
                "NVDEC video decoding will not work on this SGLang version",
                patched or "none",
            )
            return
    elif not patched:
        logger.warning(
            "load_video passthrough not installed on any module; "
            "NVDEC video decoding will not work on this SGLang version"
        )
        return
    logger.debug("load_video passthrough installed on: %s", patched)


def _nvdec_decoder_exceptions() -> tuple[type[Exception], ...]:
    """Exception types the NVDEC-fallback path is allowed to swallow.

    Covers construction/decode failures plus PyNvVideoCodec's own
    ``PyNvVCException`` family -- pybind11 classes that subclass ``Exception``
    directly, so they are picked up off the loaded module rather than named.
    """
    exceptions: list[type[Exception]] = [
        RuntimeError,
        OSError,
        ValueError,
        ImportError,
    ]
    nvc = sys.modules.get("PyNvVideoCodec")
    if nvc is not None:
        for name in dir(nvc):
            if name.startswith("PyNvVCException"):
                attr = getattr(nvc, name)
                if isinstance(attr, type) and issubclass(attr, Exception):
                    exceptions.append(attr)
    return tuple(exceptions)


async def resolve_nvdec_video_input(
    url: str,
    url_policy: UrlValidationPolicy,
    *,
    media_policy: SglangMediaSecurityPolicy | None = None,
    request_id: str | None = None,
) -> NvdecVideoDecoder | bytes | None:
    """Resolve one video URL to what SGLang should decode.

    Mirrors the encode worker's ``_maybe_nvdec_decoder``: validate and fetch
    under Dynamo's URL policy together with SGLang's effective media security
    settings (``allowed_media_domains``, file-size cap, fetch timeout, and
    local-file gating), then return an ``NvdecVideoDecoder`` for
    H.264/H.265, the validated bytes for any other codec or a decoder failure,
    or ``None`` for schemes that are never fetched so the caller keeps the URL.
    """
    effective_media = (
        media_policy if media_policy is not None else engine_media_security_policy()
    )
    effective_policy = with_sglang_media_policy(
        url_policy, media_policy=effective_media
    )
    normalized = await validate_media_url(url, effective_policy)
    scheme = urlparse(normalized).scheme
    limit = max_media_bytes()
    if effective_media.max_file_size_bytes is not None:
        limit = min(limit, effective_media.max_file_size_bytes)
    if scheme in ("http", "https"):
        timeout = (
            effective_media.timeout
            if effective_media.timeout is not None
            else DEFAULT_MEDIA_FETCH_TIMEOUT_SECS
        )
        content = await fetch_bytes(
            normalized,
            timeout,
            policy=effective_policy,
            max_bytes=limit,
        )
    elif is_local_media_url(normalized):
        if scheme == "file" and effective_media.allowed_local_paths is not None:
            _validate_sglang_local_paths(
                url2pathname(urlparse(normalized).path),
                effective_policy,
                effective_media.allowed_local_paths,
            )
        content = await read_local_media_bytes(
            normalized, effective_policy, max_bytes=limit
        )
    else:
        return None

    codec = probe_video_codec(content)
    if not should_use_nvdec(codec):
        # SGLang's software path needs torchcodec or decord, which the
        # codec-compliant image strips -- fail here with an actionable
        # error rather than deep in SGLang. A real import, not find_spec:
        # a package whose native libs cannot load has a spec but still
        # fails at decode time.
        if not software_video_decoder_imports():
            raise video_decoder_missing("sglang", "decord2", "decord", codec)
        return content
    try:
        # Constructing the decoder opens the container and reads its frame
        # index, so keep it off the event loop.
        return await asyncio.to_thread(NvdecVideoDecoder, content)
    except _nvdec_decoder_exceptions() as exc:
        # The decoder failed but the validated bytes are here; hand those over
        # instead of making SGLang fetch again -- with the same software-decoder
        # preflight, or a host with broken NVDEC and no software decoder gets
        # the deep payload-blob error back.
        if not software_video_decoder_imports():
            raise video_decoder_missing(
                "sglang", "decord2", "decord", codec, str(exc)
            ) from exc
        logger.warning(
            "Request %s: NVDEC decode failed for video URL (%s); falling back to the fetched bytes",
            request_id or "unknown",
            exc,
        )
        return content


async def resolve_sglang_video_inputs(
    video_urls: list[str] | list[str | bytes | NvdecVideoDecoder] | None,
    *,
    url_policy: UrlValidationPolicy | None = None,
    engine: Any = None,
    server_args: Any = None,
    model_type: str = "",
    mm_processor_name: str = "",
    media_policy: SglangMediaSecurityPolicy | None = None,
    request_id: str | None = None,
) -> list[str] | list[str | bytes | NvdecVideoDecoder] | None:
    """Map video URLs to ``NvdecVideoDecoder``/bytes for the SGLang engine.

    Used by the disaggregated and aggregated LLM paths that hand ``video_data``
    to ``engine.async_generate``; the multimodal encode worker resolves its own
    inputs separately. Returns the input list unchanged when NVDEC is disabled,
    unavailable, or gated for the model type -- preserving the URL-string path
    the engine already handles.
    """
    if not video_urls:
        return video_urls
    if not nvdec_video_enabled(
        model_type or engine_model_type(engine),
        mm_processor_name=mm_processor_name or engine_mm_processor_name(engine),
    ):
        return video_urls
    effective_media = (
        media_policy
        if media_policy is not None
        else engine_media_security_policy(engine, server_args)
    )
    policy = with_sglang_media_policy(
        url_policy if url_policy is not None else UrlValidationPolicy.from_env(),
        media_policy=effective_media,
    )
    resolved: list[str | bytes | NvdecVideoDecoder] = []
    created_decoders: list[NvdecVideoDecoder] = []
    try:
        for item in video_urls:
            if not isinstance(item, str):
                resolved.append(item)
                continue
            resolved_item = await resolve_nvdec_video_input(
                item, policy, media_policy=effective_media, request_id=request_id
            )
            if isinstance(resolved_item, NvdecVideoDecoder):
                created_decoders.append(resolved_item)
            resolved.append(resolved_item if resolved_item is not None else item)
    except BaseException:
        for decoder in created_decoders:
            decoder.close()
        raise
    return resolved
