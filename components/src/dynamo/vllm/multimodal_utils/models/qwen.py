# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
from dataclasses import dataclass, replace
from typing import Any, Dict, Optional

import torch
from PIL import Image
from transformers import AutoConfig, AutoImageProcessor
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
from vllm.config import MultiModalConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class QwenGridParams:
    """Cached Qwen VL image processor parameters for grid_thw computation."""

    patch_size: int
    merge_size: int
    factor: int
    min_pixels: int
    max_pixels: int
    vision_hidden_dim: int
    decode_embedding_dim: int
    do_resize: bool = True
    # In vLLM a request's ``size`` overrides the engine's min_pixels/max_pixels
    # for Qwen3-VL and later, but not for Qwen2-VL and Qwen2.5-VL.
    request_size_overrides_engine_pixels: bool = False


def load_qwen_grid_params(
    model_name: str, trust_remote_code: bool = False
) -> QwenGridParams | None:
    """Load Qwen VL grid parameters from model config.

    Reads AutoImageProcessor and vision_config at init time so that
    grid_thw can be computed from image dimensions alone (no GPU needed).

    Returns None if loading fails (e.g. model not cached locally).
    """
    try:
        processor = AutoImageProcessor.from_pretrained(
            model_name, trust_remote_code=trust_remote_code
        )
        config = AutoConfig.from_pretrained(
            model_name, trust_remote_code=trust_remote_code
        )
        vision_config = config.vision_config

        patch_size: int = processor.patch_size
        merge_size: int = processor.merge_size
        factor = patch_size * merge_size

        # Qwen2/2.5-VL expose min_pixels/max_pixels attributes (transformers v4);
        # transformers v5 and Qwen3-VL drop those attributes and rely on
        # size.shortest_edge / size.longest_edge instead.
        proc_min_pixels = getattr(processor, "min_pixels", None)
        proc_max_pixels = getattr(processor, "max_pixels", None)
        min_pixels: int = (
            proc_min_pixels
            if proc_min_pixels is not None
            else processor.size.get("shortest_edge", factor)
        )
        max_pixels: int = (
            proc_max_pixels
            if proc_max_pixels is not None
            else processor.size.get("longest_edge", factor * factor * 1280)
        )
        vision_hidden_dim: int = getattr(
            vision_config, "out_hidden_size", vision_config.hidden_size
        )
        deepstack_visual_indexes = (
            getattr(vision_config, "deepstack_visual_indexes", []) or []
        )
        decode_embedding_dim = vision_hidden_dim * (1 + len(deepstack_visual_indexes))

        return QwenGridParams(
            patch_size=patch_size,
            merge_size=merge_size,
            factor=factor,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            vision_hidden_dim=vision_hidden_dim,
            decode_embedding_dim=decode_embedding_dim,
            do_resize=getattr(processor, "do_resize", True),
            request_size_overrides_engine_pixels=config.model_type
            not in ("qwen2_vl", "qwen2_5_vl"),
        )
    except (OSError, ValueError) as exc:
        logger.warning(
            "Failed to load Qwen VL image processor for %s: %s. "
            "P/D disaggregation without encode worker will not "
            "produce embedding_params for decode.",
            model_name,
            exc,
            exc_info=True,
        )
        return None


def _with_resize_kwargs(
    grid_params: QwenGridParams,
    request_kwargs: Dict[str, Any],
    mm_config: Optional[MultiModalConfig],
) -> QwenGridParams:
    """Return grid_params with the resize settings vLLM applies to the request.

    vLLM resizes images with the engine's ``--mm-processor-kwargs`` and the
    request's kwargs, so decode must use the same values to reconstruct the
    prefill grid.
    """

    def merge_engine_kwargs(kwargs: Dict[str, Any]) -> Dict[str, Any]:
        if mm_config is not None:
            kwargs = mm_config.merge_mm_processor_kwargs(kwargs)
        return {**kwargs, **(kwargs.get("images_kwargs") or {})}

    # Later levels take precedence. Within a level, min_pixels/max_pixels win
    # over the equivalent size edges, as in the image processor.
    if grid_params.request_size_overrides_engine_pixels:
        levels = [
            merge_engine_kwargs({}),
            request_kwargs,
            request_kwargs.get("images_kwargs") or {},
        ]
    else:
        levels = [merge_engine_kwargs(request_kwargs)]

    overrides: Dict[str, Any] = {}
    for kwargs in levels:
        size = kwargs.get("size") or {}
        if (
            not grid_params.request_size_overrides_engine_pixels
            and size
            and not (
                kwargs.get("min_pixels") is not None
                and kwargs.get("max_pixels") is not None
            )
        ):
            # Qwen2/2.5 replaces size only with a complete pixel-limit pair.
            kwargs = {
                **kwargs,
                "min_pixels": size.get("shortest_edge"),
                "max_pixels": size.get("longest_edge"),
            }
        for name, edge in (
            ("min_pixels", "shortest_edge"),
            ("max_pixels", "longest_edge"),
        ):
            value = kwargs.get(name)
            if value is None:
                value = size.get(edge)
            if value is not None:
                overrides[name] = int(value)
        if kwargs.get("do_resize") is not None:
            overrides["do_resize"] = kwargs["do_resize"]
    return replace(grid_params, **overrides)


def _compute_qwen_grid_thw(
    image_data: Any,
    params: QwenGridParams,
) -> tuple[list[list[int]], list[int]] | tuple[None, None]:
    """Compute image_grid_thw and embeddings_shape from PIL images.

    Uses smart_resize with cached processor parameters — the same
    resize logic that vLLM/transformers uses internally, but without
    the overhead of full image preprocessing (~0.4us vs ~5ms).

    Args:
        image_data: Single PIL.Image.Image or list of them.
        params: Cached grid parameters from load_qwen_grid_params().

    Returns:
        (grid_thw, embeddings_shape) or (None, None) on failure.
        grid_thw: list of [grid_t, grid_h, grid_w] per image.
        embeddings_shape: [total_tokens, decode_embedding_dim].
    """
    if isinstance(image_data, Image.Image):
        images = [image_data]
    elif isinstance(image_data, list):
        images = [img for img in image_data if isinstance(img, Image.Image)]
    else:
        return None, None

    if not images:
        return None, None

    grid_thw: list[list[int]] = []
    total_tokens = 0
    merge_sq = params.merge_size**2

    for img in images:
        w, h = img.size  # PIL is (width, height)
        if params.do_resize:
            h, w = smart_resize(
                h,
                w,
                factor=params.factor,
                min_pixels=params.min_pixels,
                max_pixels=params.max_pixels,
            )
        grid_t = 1  # single image, temporal dim always 1
        grid_h = h // params.patch_size
        grid_w = w // params.patch_size
        grid_thw.append([grid_t, grid_h, grid_w])
        total_tokens += (grid_t * grid_h * grid_w) // merge_sq

    return grid_thw, [total_tokens, params.decode_embedding_dim]


def build_qwen_embedding_params(
    multi_modal_data: Dict[str, Any],
    grid_params: QwenGridParams | None,
    mm_processor_kwargs: Optional[Dict[str, Any]] = None,
    mm_config: Optional[MultiModalConfig] = None,
) -> Dict[str, Any] | None:
    """Build embedding parameters for Qwen VL decode.

    Qwen VL's processor expands image tokens using image_grid_thw for mRoPE
    position initialization. The decode worker needs this metadata even though
    it doesn't re-encode images — the KV cache has the vision context but the
    processor still needs grid dimensions to compute positions.

    Two input paths depending on how prefill processed images:

    1. **Encode worker path** (dict): The encode worker produced embeddings
       via the embedding loader. ``multi_modal_data["image"]`` is a dict with
       ``image_embeds`` (tensor) and ``image_grid_thw`` (tensor/list).
       We extract and serialize them for transfer to decode.

    2. **PIL path** (no encode worker): Prefill loaded images directly as
       PIL.Image objects. We compute grid_thw from image dimensions using
       smart_resize with cached processor parameters (~0.4us per image).

    Args:
        multi_modal_data: The multimodal data dict from prefill processing.
        grid_params: Cached Qwen VL processor parameters, or None if
            loading failed at init time.
        mm_processor_kwargs: Per-request image processor overrides. The
            resize settings must match the prefill processor so decode
            reconstructs the same grid.
        mm_config: The engine's multimodal config, which holds its
            ``--mm-processor-kwargs``.

    Returns:
        Dict with ``image_grid_thw`` and ``embeddings_shape``, or None if
        no image data or parameters are unavailable.
    """
    embedding_params: Dict[str, Any] = {}
    image_data = multi_modal_data.get("image")
    if isinstance(image_data, dict):
        # Path 1: encode worker produced embeddings as a dict
        image_grid_thw = image_data.get("image_grid_thw")
        image_embeds = image_data.get("image_embeds")
        if image_grid_thw is not None:
            embedding_params["image_grid_thw"] = (
                image_grid_thw.tolist()
                if isinstance(image_grid_thw, torch.Tensor)
                else image_grid_thw
            )
        if image_embeds is not None:
            embedding_params["embeddings_shape"] = list(image_embeds.shape)
    elif image_data is not None and grid_params is not None:
        # Path 2: PIL images — compute grid_thw from image dimensions
        grid_thw, embeddings_shape = _compute_qwen_grid_thw(
            image_data,
            _with_resize_kwargs(grid_params, mm_processor_kwargs or {}, mm_config),
        )
        if grid_thw is not None:
            embedding_params["image_grid_thw"] = grid_thw
            embedding_params["embeddings_shape"] = embeddings_shape
    # TODO(DIS-1679): handle np.ndarray from --frontend-decoding NIXL path
    return embedding_params if embedding_params else None
