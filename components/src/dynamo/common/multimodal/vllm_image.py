# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""vLLM's image conversion and MediaWithBytes wrapping, shared by worker and connector."""

from typing import Any

from PIL import Image
from vllm.multimodal.image import convert_image_mode, normalize_image
from vllm.multimodal.media import MediaWithBytes

from dynamo.common.multimodal.image_loader import LoadedImage

_DEFAULT_RGBA_BACKGROUND: tuple[int, int, int] = (255, 255, 255)


def vllm_rgb(
    image: Image.Image,
    background: tuple[int, int, int] = _DEFAULT_RGBA_BACKGROUND,
) -> Image.Image:
    """Apply EXIF orientation, then composite transparency, as vLLM's loader does."""
    return convert_image_mode(normalize_image(image), "RGB", background)


def to_vllm_media(
    loaded: LoadedImage,
    background: tuple[int, int, int] = _DEFAULT_RGBA_BACKGROUND,
) -> MediaWithBytes[Image.Image] | Image.Image:
    """Wrap a vLLM-RGB LoadedImage in MediaWithBytes when encoded bytes are available.

    Matches ``ImageMediaIO(image_mode="RGB", rgba_background_color=background).load_bytes``:
    ``io_config`` is set only when RGB mode conversion or transparency compositing
    ran, and remains ``None`` for opaque RGB inputs (including EXIF orientation
    normalization). Returns the bare PIL image when ``original_bytes`` or
    ``source_mode`` is ``None`` (for example, NIXL-transferred decoded images or
    custom decode hooks without pre-conversion metadata).
    """
    if loaded.original_bytes is None or loaded.source_mode is None:
        return loaded.image

    mode_converted = loaded.source_mode != "RGB" or loaded.has_transparency
    io_config: dict[str, Any] | None = (
        {
            "image_mode": "RGB",
            "rgba_background_color": tuple(background),
        }
        if mode_converted
        else None
    )
    return MediaWithBytes(loaded.image, loaded.original_bytes, io_config)


def unwrap_vllm_image(item: Any) -> Any:
    """Return the underlying media object if ``item`` is a ``MediaWithBytes``."""
    return item.media if isinstance(item, MediaWithBytes) else item
