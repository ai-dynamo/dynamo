# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve the Qwen video processor contract used by vLLM workers."""

import json
import logging
from collections.abc import Callable
from typing import Any, Optional

import transformers
from vllm.config import VllmConfig
from vllm.model_executor.model_loader import get_model_architecture

from dynamo.llm import ModelRuntimeConfig

qwen3_smart_resize: Optional[Callable[..., Any]]
try:
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import (
        smart_resize as _qwen3_smart_resize,
    )
except ImportError:
    qwen3_smart_resize = None
else:
    qwen3_smart_resize = _qwen3_smart_resize

logger = logging.getLogger(__name__)

VLLM_QWEN_VIDEO_PROCESSOR_CONTRACT_RUNTIME_KEY = "vllm_qwen_video_processor_contract"
QWEN_VIDEO_TARGET_BARE = "bare_video_token"
QWEN_VIDEO_TARGET_WRAPPED = "vision_wrapped_video_token"
QWEN_VIDEO_RESIZE_LEGACY_CEIL = "legacy_ceil"
QWEN_VIDEO_RESIZE_ROUND_TIES_EVEN = "round_ties_even"
# The worker lets the model's processor sample a frontend-decoded clip of which
# the frontend kept every frame, as vLLM's own video loader does
# (`VideoLoader._normalize_frontend_metadata` sets `do_sample_frames`). A worker
# that does not publish this passes the frames as they are.
QWEN_VIDEO_FRAME_SAMPLING_COMPLETE_CLIPS = "complete_clips"
QWEN_VIDEO_MODEL_TYPES = {"qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe"}
QWEN_VIDEO_ARCHITECTURES = {
    "Qwen3VLForConditionalGeneration",
    "Qwen3VLMoeForConditionalGeneration",
    "Qwen3_5ForConditionalGeneration",
    "Qwen3_5MoeForConditionalGeneration",
}


def _resolve_qwen_video_resize_mode() -> Optional[str]:
    """Identify the installed Qwen video processor's temporal resize rule."""
    if qwen3_smart_resize is None:
        logger.warning(
            "Exact video-aware KV routing disabled because the installed "
            "Transformers package has no Qwen3 video processor"
        )
        return None
    try:
        result = qwen3_smart_resize(
            num_frames=5,
            height=1120,
            width=3760,
            temporal_factor=2,
            factor=32,
            min_pixels=4096,
            max_pixels=25165824,
        )
    except (TypeError, ValueError) as error:
        logger.warning(
            "Exact video-aware KV routing disabled because the installed Qwen "
            "smart_resize API is unsupported: %s",
            error,
        )
        return None
    if result == (1216, 4096):
        return QWEN_VIDEO_RESIZE_LEGACY_CEIL
    if result == (1120, 3776):
        return QWEN_VIDEO_RESIZE_ROUND_TIES_EVEN
    logger.warning(
        "Exact video-aware KV routing disabled because the installed Qwen "
        "smart_resize behavior is unsupported: %s",
        result,
    )
    return None


def _resolve_vllm_qwen_video_placeholder_target(
    vllm_config: VllmConfig, qwen_processor: type
) -> Optional[str]:
    """Return the Qwen3 video placeholder that vLLM replaces for the served model.

    vLLM 0.35 derives the choice from the Transformers version and stores it in
    a class attribute. vLLM 0.32 to 0.34 decide it in a static method that
    checks the HF processor class. Returns None for any other form.
    """
    model_cls, _ = get_model_architecture(vllm_config.model_config)
    # These are vLLM internals. A missing one means an unsupported vLLM version,
    # or a model implementation without vLLM's Qwen3-VL processor, such as
    # --model-impl transformers.
    factories = getattr(model_cls, "_processor_factory", None)
    processor_class = getattr(factories, "processor", None)
    rule = getattr(processor_class, "_expands_only_video_token", None)
    if callable(rule):
        # vLLM 0.32 to 0.34 read only the type of the argument. Another
        # signature means an unsupported vLLM version.
        try:
            rule = rule(object.__new__(qwen_processor))
        except (AttributeError, TypeError):
            return None
    if not isinstance(rule, bool):
        return None
    return QWEN_VIDEO_TARGET_BARE if rule else QWEN_VIDEO_TARGET_WRAPPED


def _resolve_qwen_video_processor_contract(
    vllm_config: VllmConfig,
) -> Optional[dict[str, str]]:
    """Match the prompt expansion selected by vLLM's Qwen3 processor."""
    hf_config = vllm_config.model_config.hf_config
    if getattr(hf_config, "model_type", None) not in QWEN_VIDEO_MODEL_TYPES:
        return None
    architectures = getattr(hf_config, "architectures", None) or []
    if not QWEN_VIDEO_ARCHITECTURES.intersection(architectures):
        return None
    multimodal_config = vllm_config.model_config.multimodal_config
    if multimodal_config is None:
        return None
    if multimodal_config.mm_processor_kwargs:
        logger.warning(
            "Exact video-aware KV routing disabled because engine-level "
            "mm_processor_kwargs can change the Qwen video token layout"
        )
        return None

    # Some supported vLLM images predate this optional capability query.
    get_video_pruning_spec = getattr(multimodal_config, "get_video_pruning_spec", None)
    if not callable(get_video_pruning_spec):
        logger.warning(
            "Exact video-aware KV routing disabled because the installed vLLM "
            "cannot report video pruning configuration"
        )
        return None
    if get_video_pruning_spec() is not None:
        logger.warning(
            "Exact video-aware KV routing disabled because video pruning "
            "changes the Qwen video token layout"
        )
        return None

    qwen_processor = getattr(transformers, "Qwen3VLProcessor", None)
    if qwen_processor is None:
        logger.warning(
            "Exact video-aware KV routing disabled because the installed "
            "Transformers package has no Qwen3 processor"
        )
        return None
    placeholder_target = _resolve_vllm_qwen_video_placeholder_target(
        vllm_config, qwen_processor
    )
    if placeholder_target is None:
        logger.warning(
            "Exact video-aware KV routing disabled because vLLM's processor for "
            "this model does not report its Qwen3 video placeholder in a known "
            "form (an unsupported vLLM version, or a model implementation such "
            "as --model-impl transformers)"
        )
        return None
    resize_mode = _resolve_qwen_video_resize_mode()
    if resize_mode is None:
        return None
    return {
        "placeholder_target": placeholder_target,
        "resize_mode": resize_mode,
        "frame_sampling": QWEN_VIDEO_FRAME_SAMPLING_COMPLETE_CLIPS,
    }


def publish_vllm_qwen_video_processor_contract(
    runtime_config: ModelRuntimeConfig, vllm_config: VllmConfig
) -> None:
    """Publish exact Qwen video preprocessing behavior for the frontend."""
    contract = _resolve_qwen_video_processor_contract(vllm_config)
    if contract is not None:
        runtime_config.set_engine_specific(
            VLLM_QWEN_VIDEO_PROCESSOR_CONTRACT_RUNTIME_KEY,
            json.dumps(contract),
        )
