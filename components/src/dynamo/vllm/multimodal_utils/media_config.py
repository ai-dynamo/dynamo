# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frontend media-decoding discovery configuration for vLLM workers."""

import os
from typing import Optional

from dynamo.common.multimodal.image_loader import INKLING2_MODEL_TYPES
from dynamo.common.utils.media_decoder import (
    build_frontend_image_decoder_options,
    enable_frontend_video_decoding,
)
from dynamo.llm import MediaDecoder, MediaFetcher


def create_frontend_media_config(
    enabled: bool,
    model_type: Optional[str] = None,
) -> tuple[Optional[MediaDecoder], Optional[MediaFetcher]]:
    """Build the legacy-compatible decoder and SSRF-aware fetch policy.

    ``model_type`` is the ``model_type`` of the served model's Hugging Face
    config. It decides whether the frontend turns an image by its EXIF
    orientation, so that the worker gets the image that the model's own image
    loading in vLLM gives.
    """
    if not enabled:
        return None, None

    media_decoder = MediaDecoder()
    media_decoder.enable_image(build_frontend_image_decoder_options())
    # vLLM's own image loader applies EXIF orientation, and the worker receives
    # decoded pixels with no metadata, so the frontend rotates by the EXIF
    # orientation (see MediaDecoder.apply_exif_orientation).
    # Inkling 2 is the exception: its processor in vLLM decodes the encoded
    # bytes itself and does not turn the image, so the frontend must not either.
    media_decoder.apply_exif_orientation = model_type not in INKLING2_MODEL_TYPES
    # That loader turns an image with Pillow (`ImageOps.exif_transpose`), so
    # the frontend reads the orientation where Pillow reads it: more EXIF
    # data than the default, and an XMP packet.
    media_decoder.exif_sources = "pillow"
    enable_frontend_video_decoding(media_decoder)

    media_fetcher = MediaFetcher()
    media_fetcher.timeout_ms(30000)
    allow_internal = os.getenv("DYN_MM_ALLOW_INTERNAL", "0") == "1"
    media_fetcher.allow_direct_ip(allow_internal)
    media_fetcher.allow_direct_port(allow_internal)
    return media_decoder, media_fetcher
