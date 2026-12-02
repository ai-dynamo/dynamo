# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
import os
from typing import Any

from vllm.config import VllmConfig
from vllm.v1.engine.async_llm import AsyncLLM

logger = logging.getLogger(__name__)

DYNAMO_KV_EVENT_BLOCK_SIZE_KEY = "dynamo_kv_event_block_size"
KV_EVENT_BLOCK_SIZE_OVERRIDE_ENV = "DYN_KV_EVENT_BLOCK_SIZE_OVERRIDE"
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


def apply_kv_event_block_size_override(engine_block_size: int) -> int:
    """Apply the optional ``DYN_KV_EVENT_BLOCK_SIZE_OVERRIDE`` to the engine block size.

    On hybrid layouts the main-attention block can be much larger than the
    granularity at which the engine matches prefixes, so a router hashing at the
    registered block size only sees very long shared prefixes. Setting the
    override registers the model card, and publishes KV events, at a finer
    block size.

    Unset (the default) returns ``engine_block_size`` unchanged. The value must
    be a positive integer that divides ``engine_block_size``; anything else
    raises ``ValueError`` so a worker never starts with an inconsistent router
    block size. Only routing metadata changes; model outputs are unaffected.
    """
    raw = os.environ.get(KV_EVENT_BLOCK_SIZE_OVERRIDE_ENV, "").strip()
    if not raw:
        return engine_block_size
    try:
        override = int(raw)
    except ValueError:
        raise ValueError(
            f"{KV_EVENT_BLOCK_SIZE_OVERRIDE_ENV}={raw!r} is not an integer"
        ) from None
    if override <= 0 or engine_block_size % override != 0:
        raise ValueError(
            f"{KV_EVENT_BLOCK_SIZE_OVERRIDE_ENV}={override} must be a positive "
            f"divisor of the engine KV block size {engine_block_size}"
        )
    if override != engine_block_size:
        logger.warning(
            "KV event block size override: engine main-attention block size "
            "%d -> %d tokens (model card and KV event publishers)",
            engine_block_size,
            override,
        )
    return override


async def configure_kv_event_block_size(
    engine: AsyncLLM,
    vllm_config: VllmConfig,
) -> int:
    """Fetch engine cache-group metadata and cache the KV event block size on vLLM config."""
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

    kv_event_block_size = apply_kv_event_block_size_override(kv_event_block_size)

    if vllm_config.additional_config is None:
        vllm_config.additional_config = {}
    vllm_config.additional_config[DYNAMO_KV_EVENT_BLOCK_SIZE_KEY] = kv_event_block_size
    return kv_event_block_size
