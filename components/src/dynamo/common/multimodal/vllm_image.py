# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""vLLM's image conversion, shared by the vLLM worker and DynamoMediaConnector."""

from PIL import Image
from vllm.multimodal.image import convert_image_mode, normalize_image
from vllm.multimodal.media.image import ImageMediaIO


def vllm_rgb(
    image: Image.Image, background: tuple[int, int, int] = (255, 255, 255)
) -> Image.Image:
    """Apply EXIF orientation, then composite transparency, as vLLM's loader does."""
    return convert_image_mode(normalize_image(image), "RGB", background)


def vllm_image_background(image_kwargs: dict) -> tuple[int, int, int]:
    """The colour these image media_io_kwargs paste transparency on.

    Checked as vLLM checks it, so it raises TypeError or ValueError for
    options vLLM rejects. The workers support no image_mode other than RGB,
    so it rejects any other with ValueError.
    """
    image_io = ImageMediaIO(
        **({"image_mode": "RGB"} | image_kwargs), decoded_budget=None
    )
    if image_io.image_mode != "RGB":
        raise ValueError("image_mode must be 'RGB'")
    return image_io.rgba_background_color
