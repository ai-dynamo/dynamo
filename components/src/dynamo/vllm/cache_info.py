# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
from typing import Any, Optional

from vllm.config import VllmConfig
from vllm.v1.engine.async_llm import AsyncLLM

logger = logging.getLogger(__name__)

DYNAMO_KV_EVENT_BLOCK_SIZE_KEY = "dynamo_kv_event_block_size"
MAIN_ATTENTION_KV_CACHE_KINDS = {
    "full_attention",
    "mla_attention",
    "sink_full_attention",
}


def get_configured_kv_event_block_size(vllm_config: VllmConfig) -> int:
    """Return the configured KV event block size, falling back to vLLM's cache block size."""
    additional_config = vllm_config.additional_config or {}
    return additional_config.get(
        DYNAMO_KV_EVENT_BLOCK_SIZE_KEY,
        vllm_config.cache_config.block_size,
    )


def select_main_attention_block_size(
    group_metadata: list[dict[str, Any]],
    fallback_block_size: int,
) -> int:
    """Select the main-attention KV block size from engine cache-group metadata."""
    if not group_metadata:
        return fallback_block_size

    for group in group_metadata:
        if group.get("kind") in MAIN_ATTENTION_KV_CACHE_KINDS:
            return group.get("block_size", fallback_block_size)

    return fallback_block_size


def resolve_kv_event_block_size(engine_block_size: int, override: Optional[int]) -> int:
    """Apply the optional ``--kv-event-block-size`` to the engine block size.

    On hybrid layouts the main-attention block can be much larger than the
    granularity at which the engine matches prefixes, so a router hashing at the
    engine block size only sees very long shared prefixes. The override registers
    the model card, and publishes KV events, at a finer block size. It must divide
    ``engine_block_size`` so router hashes stay aligned with engine blocks.
    """
    if override is None:
        return engine_block_size
    if engine_block_size % override != 0:
        raise ValueError(
            f"--kv-event-block-size={override} must divide the engine KV block "
            f"size {engine_block_size}"
        )
    return override


async def configure_kv_event_block_size(
    engine: AsyncLLM,
    vllm_config: VllmConfig,
    override: Optional[int] = None,
) -> int:
    """Fetch engine cache-group metadata and cache the KV event block size on vLLM config.

    ``override`` is the optional ``--kv-event-block-size`` (see
    :func:`resolve_kv_event_block_size`).
    """
    fallback_block_size = vllm_config.cache_config.block_size
    try:
        group_metadata = await engine.engine_core.call_utility_async(
            "get_kv_cache_group_metadata"
        )
    except Exception as e:
        logger.warning(
            "Failed to fetch KV cache group metadata; falling back to "
            "vLLM cache_config.block_size: %s",
            e,
        )
        kv_event_block_size = fallback_block_size
    else:
        kv_event_block_size = select_main_attention_block_size(
            group_metadata,
            fallback_block_size,
        )

    kv_event_block_size = resolve_kv_event_block_size(kv_event_block_size, override)

    if vllm_config.additional_config is None:
        vllm_config.additional_config = {}
    vllm_config.additional_config[DYNAMO_KV_EVENT_BLOCK_SIZE_KEY] = kv_event_block_size
    return kv_event_block_size
