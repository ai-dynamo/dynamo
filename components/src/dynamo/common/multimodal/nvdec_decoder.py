# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU (NVDEC) video decode for H.264/H.265 via PyNvVideoCodec.

Dual-path companion to the VP8/VP9 in-tree FFmpeg decoders. Royalty-free codecs
(VP8/VP9/AV1) stay on the existing CPU path; H.264/H.265 decode on the GPU
through NVDEC, which links ``libnvcuvid`` at runtime and carries no bundled
software codec. NVDEC does not use SMs beyond a small YUV->RGB conversion, so the
inference-time impact is minimal.

This module is backend-agnostic. Each backend's decode site (vLLM ``VideoLoader``,
TRT-LLM ``multimodal_processor``, SGLang encode worker) routes on the probed codec:

    codec = probe_video_codec(video_bytes)
    if should_use_nvdec(codec):
        frames, meta = decode_video_nvdec(video_bytes, num_frames)
    else:
        frames, meta = <existing decoder>

The returned frames match the existing ``VideoLoader`` contract: a host numpy
array of shape ``(T, H, W, 3)``, dtype ``uint8``, RGB, C-contiguous, plus a
metadata dict ``{"fps", "frames_indices", "total_num_frames"}``.

Gating: NVDEC is used when PyNvVideoCodec is importable and ``DYN_DISABLE_NVDEC``
is not set. When it is unavailable (CPU image, unsupported profile) the caller
raises the actionable unsupported-codec error built by
``common.multimodal.codec_errors``.
"""

from __future__ import annotations

import functools
import importlib.util
import logging
import math
import os
import struct
import tempfile
import warnings

import numpy as np

from dynamo.common.utils.env import env_bool

logger = logging.getLogger(__name__)

DISABLE_ENV = "DYN_DISABLE_NVDEC"
GPU_ID_ENV = "DYN_NVDEC_GPU_ID"

# Used only when the decoder cannot report a source frame rate (see
# _source_fps). Consumers divide by this to build frame timestamps, so it must
# stay non-zero; 30 fps is a common capture rate and keeps timestamps in a
# plausible range rather than failing the request outright.
FALLBACK_FPS = 30.0

# Codecs routed to NVDEC. VP8/VP9/AV1 stay on the existing royalty-free path.
HW_ROUTED_CODECS = frozenset({"h264", "hevc"})

# Container byte markers -> codec id. A video file carries exactly one video
# codec, so the first match wins. Covers ISO-BMFF (mp4/mov) sample-entry fourccs
# and Matroska/WebM CodecID strings. HEVC/AV1 checked before H.264 so a more
# specific marker is not shadowed. This is a routing hint, not a full demux --
# PyNvVideoCodec re-parses the stream authoritatively at decode time.
_CODEC_MARKERS: tuple[tuple[bytes, str], ...] = (
    (b"hev1", "hevc"),
    (b"hvc1", "hevc"),
    (b"V_MPEGH/ISO/HEVC", "hevc"),
    (b"av01", "av1"),
    (b"V_AV1", "av1"),
    (b"avc1", "h264"),
    (b"avc3", "h264"),
    (b"V_MPEG4/ISO/AVC", "h264"),
    (b"vp09", "vp9"),
    (b"V_VP9", "vp9"),
    (b"vp08", "vp8"),
    (b"V_VP8", "vp8"),
)


def probe_video_codec(data: bytes) -> str | None:
    """Best-effort codec identification from container bytes.

    Returns a codec id (``"h264"``/``"hevc"``/``"vp9"``/``"vp8"``/``"av1"``) or
    ``None`` when it can't tell. Scans the whole buffer because an mp4 ``moov``
    (which holds the codec fourcc) may sit at the end of a non-faststart file;
    multimodal clips are small and already in memory.
    """
    if not data:
        return None
    for marker, codec in _CODEC_MARKERS:
        if marker in data:
            return codec
    return None


def _iter_mp4_boxes(buf: memoryview, *, include_incomplete: bool = False):
    """Yield ``(type, payload, complete)`` for ISO-BMFF boxes in ``buf``.

    Stops at a cut header or body; optionally yields the final cut body.
    """
    offset = 0
    while offset + 8 <= len(buf):
        size, box_type = struct.unpack_from(">I4s", buf, offset)
        header = 8
        if size == 1:
            if offset + 16 > len(buf):
                return
            (size,) = struct.unpack_from(">Q", buf, offset + 8)
            header = 16
        elif size == 0:
            size = len(buf) - offset
        if size < header:
            return
        if offset + size > len(buf):
            if include_incomplete:
                yield box_type, buf[offset + header :], False
            return
        yield box_type, buf[offset + header : offset + size], True
        offset += size


def _moov_indexes_a_sample(moov: memoryview) -> bool:
    """True if any ``trak`` in ``moov`` has a non-zero ``stsz``/``stz2`` count."""
    for box, trak, _ in _iter_mp4_boxes(moov):
        if box != b"trak":
            continue
        stbl = trak
        for child in (b"mdia", b"minf", b"stbl"):
            stbl = next((p for b, p, _ in _iter_mp4_boxes(stbl) if b == child), None)
            if stbl is None:
                break
        else:
            for box, payload, _ in _iter_mp4_boxes(stbl):
                # The sample count sits at payload offset 8 in both boxes.
                if box in (b"stsz", b"stz2") and len(payload) >= 12:
                    if struct.unpack_from(">I", payload, 8)[0]:
                        return True
    return False


def _is_mp4_video(data: bytes) -> bool:
    """Recognize video boxes or a non-image brand after complete leading boxes."""
    offset = 0
    video_ftyp = False
    while offset + 8 <= len(data):
        size, box = struct.unpack_from(">I4s", data, offset)
        if box in (b"moov", b"moof"):
            return True
        header = 8
        if size == 1:
            if offset + 16 > len(data):
                return video_ftyp or box == b"ftyp"
            (size,) = struct.unpack_from(">Q", data, offset + 8)
            header = 16
        elif size == 0:
            size = len(data) - offset
        if box == b"ftyp":
            video_ftyp = data[offset + header : offset + header + 4] not in (
                b"avif",
                b"avis",
                b"mif1",
                b"msf1",
                b"heic",
                b"heix",
                b"hevc",
                b"hevx",
                b"jp2 ",
            )
        if size < header or offset + size > len(data):
            break
        offset += size
    return video_ftyp


def _mp4_index_incomplete(data: bytes) -> bool:
    """True for MP4 bytes whose index ends before any sample can be located.

    That is an MP4 with no usable ``moov`` box, or a fragmented MP4 (``moov``
    holds ``mvex``) whose ``moov`` indexes no sample and that has no complete
    ``moof`` box. PyNvVideoCodec 2.2.4 does not raise on these: ``SimpleDecoder``
    kills the process while opening them (SIGSEGV, or SIGABRT from an uncaught
    C++ exception). A fragmented MP4 written without ``empty_moov`` keeps its
    first fragment's samples in ``moov`` and may have no ``moof``; it decodes.
    A cut trailing ``udta`` or ``free`` box is allowed after a complete track
    that indexes samples. Cuts inside the track are still refused.
    Leading padding/media boxes and MP4s without ``ftyp`` are recognized.
    AVIF, HEIF, JPEG 2000 and bytes without a recognizable MP4 header return
    False.
    """
    if not _is_mp4_video(data):
        return False
    moov_seen = moof_seen = False
    for box, payload, complete in _iter_mp4_boxes(
        memoryview(data), include_incomplete=True
    ):
        if not complete:
            return not (
                box == b"moov"
                and _moov_indexes_a_sample(payload)
                and any(
                    child in (b"udta", b"free") and not child_complete
                    for child, _, child_complete in _iter_mp4_boxes(
                        payload, include_incomplete=True
                    )
                )
            )
        if box == b"moof":
            moof_seen = True
        elif box == b"moov" and not moov_seen:
            moov_seen = True
            fragmented = any(b == b"mvex" for b, _, _ in _iter_mp4_boxes(payload))
            if not fragmented or _moov_indexes_a_sample(payload):
                return False
        if moov_seen and moof_seen:
            return False
    return True


def _reject_incomplete_mp4(data: bytes) -> None:
    """Reject MP4 input whose index ends before its first decodable sample."""
    if _mp4_index_incomplete(data):
        raise ValueError("MP4 is truncated before its first decodable sample")


def should_use_nvdec(codec: str | None) -> bool:
    """True if `codec` is one we route to NVDEC and NVDEC is available."""
    return codec in HW_ROUTED_CODECS and nvdec_available()


@functools.lru_cache(maxsize=1)
def nvdec_available() -> bool:
    """True if NVDEC decode can run in this process.

    Cached: PyNvVideoCodec is only installed in GPU images, and the import is the
    reliable signal. ``DYN_DISABLE_NVDEC`` forces the software path. A GPU that is
    absent at decode time still raises and is caught by the caller's fallback.
    """
    if env_bool(DISABLE_ENV):
        return False
    try:
        with warnings.catch_warnings():
            # A third-party deprecation must not decide whether the capability
            # exists. PyNvVideoCodec 2.2.0's __init__ did `from ast import Str`,
            # which warns on Python 3.12; under pytest's filterwarnings=error
            # that warning is *raised*, the import "fails", and this lru_cache
            # then pins False for the whole process -- silently disabling NVDEC
            # for every test in the session (a second import would have
            # succeeded, since the warning is only raised once).
            #
            # 2.2.2 removed that import, so the shipped floor no longer trips
            # this. The suppression is kept because it is not specific to that
            # import: any third-party warning raised here would disable NVDEC
            # for the session, and the only signal would be a debug log.
            warnings.simplefilter("ignore")
            import PyNvVideoCodec  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        # Two very different situations reach here, and they need different
        # log levels. The wheel being absent is normal on CPU-only images, so
        # it stays at debug. The wheel being *installed* but unimportable is a
        # misconfiguration -- almost always a container that did not request
        # the "video" driver capability, so libnvcuvid is not mounted -- and it
        # silently costs H.264/H.265 decode, which the codec-compliant images
        # have no software fallback for. That deserves a warning; keeping it at
        # debug is how this class of failure goes unnoticed.
        if importlib.util.find_spec("PyNvVideoCodec") is None:
            logger.debug(
                "PyNvVideoCodec is not installed; NVDEC decode disabled (%s)", exc
            )
        else:
            logger.warning(
                "PyNvVideoCodec is installed but failed to import (%s); NVDEC "
                "hardware decode is DISABLED. This usually means the container "
                "was not given the 'video' driver capability, so libnvcuvid is "
                "unavailable -- set NVIDIA_DRIVER_CAPABILITIES to include "
                "'video'. H.264/H.265 video input has no software decoder in "
                "the codec-compliant images and will fail until this is fixed.",
                exc,
            )
        return False
    return True


def _gpu_id() -> int:
    raw = os.environ.get(GPU_ID_ENV, "").strip()
    if not raw:
        return 0
    try:
        return int(raw)
    except ValueError:
        logger.warning("invalid %s=%r; using GPU 0", GPU_ID_ENV, raw)
        return 0


def _frame_to_rgb_hwc(frame) -> np.ndarray:
    """Return host ``(H, W, 3)`` uint8 pixels independent of decoder storage.

    With ``use_device_memory=False``, DLPack exposes host memory, so ``.cpu()``
    does not copy and ``.numpy()`` still aliases the decoder's buffer. Copy
    before another decode can reuse that storage. CUDA-to-host transfer and
    dtype conversion already allocate independent storage.
    """
    import torch

    try:
        tensor = torch.from_dlpack(frame)
    except Exception:  # noqa: BLE001 - fall back to the CUDA-array-interface path
        tensor = torch.as_tensor(frame, device="cuda")
    arr = tensor.cpu().numpy()
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    elif tensor.device.type == "cpu":
        arr = arr.copy()
    return arr


def _source_fps(decoder) -> float:
    """Source frame rate for the metadata dict. Never returns 0.

    This value is not cosmetic. ``load_video`` hands ``(frames, metadata)``
    straight to vLLM as ``mm_data["video"]``, and Qwen3-VL turns sampled frame
    indices into timestamps with ``idx / fps`` -- a zero raises
    ZeroDivisionError and the request 500s.

    PyNvVideoCodec exposes the rate as ``get_stream_metadata().average_fps``; older
    probes are kept for other versions, then ``num_frames / duration``, then a
    documented fallback so a future API change degrades timestamp accuracy instead
    of failing requests.
    """
    meta = getattr(decoder, "get_stream_metadata", None)
    if callable(meta):
        try:
            info = meta()
            val = getattr(info, "average_fps", None)
            if val and float(val) > 0:
                return float(val)
            # Derive it when the rate is absent but the span is known.
            frames = float(getattr(info, "num_frames", 0) or 0)
            duration = float(getattr(info, "duration", 0) or 0)
            if frames > 0 and duration > 0:
                return frames / duration
        except Exception:  # noqa: BLE001 - metadata only, never fatal
            pass

    for attr in ("get_fps", "fps", "GetFPS"):
        val = getattr(decoder, attr, None)
        try:
            val = val() if callable(val) else val
            if val and float(val) > 0:
                return float(val)
        except Exception:  # noqa: BLE001 - metadata only, never fatal
            continue

    logger.warning(
        "NVDEC could not determine source fps; falling back to %.1f. Frame "
        "timestamps handed to the model will be approximate.",
        FALLBACK_FPS,
    )
    return FALLBACK_FPS


def _compute_num_frames(
    num_frames: int, target_fps: float, total_frames: int, source_fps: float
) -> int:
    """How many frames to sample: the lower of the two caps, never below 1.

    `target_fps` caps by duration (`total_frames / source_fps`), which is why
    this runs against an already-open clip rather than in the caller.
    """
    n = min(num_frames, total_frames)
    if target_fps > 0:
        n = max(1, min(n, math.floor((total_frames / source_fps) * target_fps)))
    return n


def decode_video_nvdec(
    data: bytes, num_frames: int, gpu_id: int | None = None, fps: float = -1
) -> tuple[np.ndarray, dict]:
    """Decode H.264/H.265 (or any NVDEC-supported codec) bytes to sampled frames.

    Returns ``(frames, metadata)`` where ``frames`` is host numpy
    ``(num_frames, H, W, 3)`` uint8 RGB C-contiguous, uniformly sampled across the
    clip, and ``metadata`` has ``fps``/``frames_indices``/``total_num_frames`` --
    the same contract as ``VideoLoader.load_video``. Raises on decode failure so
    the caller can fall back.

    ``num_frames`` is a cap, and ``fps`` an optional second one: sample at most
    that many frames per second of source, i.e. ``floor(duration * fps)``.
    ``fps <= 0`` (the default) leaves sampling to ``num_frames`` alone.
    """
    import PyNvVideoCodec as nvc

    if gpu_id is None:
        gpu_id = _gpu_id()
    if num_frames < 1:
        raise ValueError(f"num_frames must be >= 1, got {num_frames}")
    _reject_incomplete_mp4(data)

    # SimpleDecoder takes a file PATH (not bytes) and reads frames lazily, so the
    # temp file must stay alive for the whole decode -- keep it inside the context.
    with tempfile.NamedTemporaryFile(suffix=".mp4") as tmp:
        tmp.write(data)
        tmp.flush()
        decoder = nvc.SimpleDecoder(
            tmp.name,
            gpu_id=gpu_id,
            output_color_type=nvc.OutputColorType.RGB,
            use_device_memory=False,
        )
        total = len(decoder)
        if total <= 0:
            raise RuntimeError("NVDEC decode produced no frames")
        source_fps = _source_fps(decoder)
        n = _compute_num_frames(num_frames, fps, total, source_fps)
        indices = np.unique(np.linspace(0, total - 1, n).astype(int))
        frames = [_frame_to_rgb_hwc(decoder[int(i)]) for i in indices]

    stacked = np.ascontiguousarray(np.stack(frames)).astype(np.uint8, copy=False)
    if stacked.ndim != 4 or stacked.shape[-1] != 3:
        raise RuntimeError(
            f"NVDEC frames have unexpected shape {stacked.shape}; expected (T,H,W,3)"
        )
    metadata = {
        "fps": source_fps,
        "frames_indices": indices.tolist(),
        "total_num_frames": int(total),
        # Whether the consumer may still sample these frames. vLLM's own video
        # loader reports `len(frames_indices) == total_num_frames`: true when the
        # loader handed over every source frame, false when it already picked a
        # subset. Qwen3-VL treats a MISSING flag as false, so omitting it here
        # made short clips -- the case where we return everything -- look
        # pre-sampled, and the model's own fps policy never ran. Reported with a
        # reproduction against vLLM 0.26.0's Qwen3-VL processor: the 10-frame
        # fixture yielded video_grid_thw [[5,16,20]] instead of [[2,16,20]].
        #
        # Reported by @Chokoyo on #11836. Note the E2E video tests cannot see
        # this: they assert on what the model says about the clip, which does not
        # change when the frame count does. The unit test is the check that can.
        "do_sample_frames": len(indices) == total,
    }
    return stacked, metadata
