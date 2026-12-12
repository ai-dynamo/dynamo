# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frontend media-decoding discovery configuration for vLLM workers."""

import os
from typing import Any, Optional

from vllm import envs as vllm_envs

from dynamo.common.utils.media_decoder import (
    build_frontend_image_decoder_options,
    enable_frontend_video_decoding,
)
from dynamo.llm import MediaDecoder, MediaFetcher


def create_frontend_media_config(
    enabled: bool,
    *,
    media_io_kwargs: dict[str, dict[str, Any]] | None = None,
) -> tuple[Optional[MediaDecoder], Optional[MediaFetcher]]:
    """Build the legacy-compatible decoder and SSRF-aware fetch policy."""
    if not enabled:
        return None, None

    media_decoder = MediaDecoder()
    media_decoder.enable_image(build_frontend_image_decoder_options())
    # vLLM's own image loader applies EXIF orientation, and the worker receives
    # decoded pixels with no metadata, so the frontend rotates supported EXIF
    # tags (no XMP or PNG eXIf after IDAT; see MediaDecoder.apply_exif_orientation).
    media_decoder.apply_exif_orientation = True
    # OpenCV auto-rotates by the video stream's display angle before returning RGB.
    video = (media_io_kwargs or {}).get("video", {})
    loader = video.get("video_backend") or vllm_envs.VLLM_VIDEO_LOADER_BACKEND
    media_decoder.apply_video_rotation = (
        loader == "opencv" and video.get("backend", "opencv") == "opencv"
    )
    enable_frontend_video_decoding(media_decoder)

    media_fetcher = MediaFetcher()
    media_fetcher.timeout_ms(30000)
    allow_internal = os.getenv("DYN_MM_ALLOW_INTERNAL", "0") == "1"
    media_fetcher.allow_direct_ip(allow_internal)
    media_fetcher.allow_direct_port(allow_internal)
    return media_decoder, media_fetcher
