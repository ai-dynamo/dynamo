# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import os
from typing import Any

from dynamo.common.constants import HOST_RESOURCE_ERRNOS

logger = logging.getLogger(__name__)

DEFAULT_FRONTEND_IMAGE_DECODER_MAX_ALLOC = 128 * 1024 * 1024
DYN_MM_VIDEO_NUM_FRAMES = "DYN_MM_VIDEO_NUM_FRAMES"
DEFAULT_FRONTEND_VIDEO_NUM_FRAMES = 32


def is_video_resource_error(exc: BaseException) -> bool:
    """Host memory and file descriptor exhaustion can affect any input."""
    return isinstance(exc, MemoryError) or (
        isinstance(exc, OSError) and exc.errno in HOST_RESOURCE_ERRNOS
    )


def build_frontend_image_decoder_options(
    *,
    max_alloc: int = DEFAULT_FRONTEND_IMAGE_DECODER_MAX_ALLOC,
) -> dict[str, Any]:
    return {"limits": {"max_alloc": max_alloc}}


def _video_num_frames() -> int:
    raw = os.getenv(DYN_MM_VIDEO_NUM_FRAMES, "").strip()
    if not raw:
        return DEFAULT_FRONTEND_VIDEO_NUM_FRAMES

    try:
        value = int(raw)
    except ValueError:
        logger.warning(
            "Ignoring invalid %s=%r; using %s",
            DYN_MM_VIDEO_NUM_FRAMES,
            raw,
            DEFAULT_FRONTEND_VIDEO_NUM_FRAMES,
        )
        return DEFAULT_FRONTEND_VIDEO_NUM_FRAMES

    if value <= 0:
        logger.warning(
            "Ignoring non-positive %s=%r; using %s",
            DYN_MM_VIDEO_NUM_FRAMES,
            raw,
            DEFAULT_FRONTEND_VIDEO_NUM_FRAMES,
        )
        return DEFAULT_FRONTEND_VIDEO_NUM_FRAMES
    return value


def enable_frontend_video_decoding(media_decoder: Any) -> None:
    """Enable video decoding when the Python binding includes FFmpeg support."""
    enable_video = getattr(media_decoder, "enable_video", None)
    if enable_video is None:
        logger.warning(
            "Frontend video decoding is unavailable because this Dynamo Python "
            "binding was built without the `media-ffmpeg` feature"
        )
        return

    enable_video({"max_frames": _video_num_frames()})
