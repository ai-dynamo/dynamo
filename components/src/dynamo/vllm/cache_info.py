# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.engine.async_llm import AsyncLLM

logger = logging.getLogger(__name__)

DYNAMO_KV_CACHE_GROUPS_KEY = "dynamo_kv_cache_groups"
DYNAMO_KV_EVENT_BLOCK_SIZE_KEY = "dynamo_kv_event_block_size"
# Runtime metadata of the layout the KV event publisher was set up with.
DYNAMO_RECURRENT_KV_LAYOUT_KEY = "dynamo_recurrent_kv_layout"
MAIN_ATTENTION_KV_CACHE_KINDS = {
    "full_attention",
    "mla_attention",
    "sink_full_attention",
}
RECURRENT_KV_CACHE_KIND = "mamba"
SLIDING_WINDOW_KV_CACHE_KIND = "sliding_window"
# Width of the per-checkpoint group mask in the Rust event normalizer.
MAX_RECURRENT_KV_GROUPS = 32


@dataclass(frozen=True)
class RecurrentKvLayout:
    """What the publisher and the router need to know about a hybrid worker."""

    # Every cache group the publisher joins into checkpoints: the recurrent
    # groups, and the sliding-window groups when those are published too. The
    # router and the publisher read the whole list as "recurrent_groups".
    recurrent_groups: list[int]

    def runtime_metadata(self) -> dict[str, Any]:
        return {"recurrent_groups": self.recurrent_groups}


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


async def configure_kv_event_block_size(
    engine: AsyncLLM,
    vllm_config: VllmConfig,
) -> int:
    """Fetch engine cache-group metadata and cache the KV event block size on vLLM config."""
    fallback_block_size = vllm_config.cache_config.block_size
    group_metadata = None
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

    if vllm_config.additional_config is None:
        vllm_config.additional_config = {}
    vllm_config.additional_config[DYNAMO_KV_EVENT_BLOCK_SIZE_KEY] = kv_event_block_size
    vllm_config.additional_config[DYNAMO_KV_CACHE_GROUPS_KEY] = group_metadata
    return kv_event_block_size


def recurrent_kv_layout(
    vllm_config: VllmConfig, *, enabled: bool = False, window_enabled: bool = False
) -> RecurrentKvLayout | None:
    """Validate the supported engine resume geometry before enabling publication.

    ``enabled`` publishes the recurrent (Mamba) groups' checkpoints and
    ``window_enabled`` the sliding-window groups'. The publisher derives a
    window group's checkpoints from its per-block events: a block where the
    group still holds the whole window ending there.

    The group utility reports physical block sizes, not the coordinator's resolved
    hash and hit units. Equal group sizes plus the explicit configuration checks
    below make those units identical; unsupported or unknown geometries fail closed.
    """
    if not enabled and not window_enabled:
        return None
    metadata = (vllm_config.additional_config or {}).get(DYNAMO_KV_CACHE_GROUPS_KEY)
    if not isinstance(metadata, list) or not metadata:
        raise ValueError("Recurrent KV events require engine KV cache group metadata")
    if any(not isinstance(group, dict) for group in metadata):
        raise ValueError("Recurrent KV events require engine KV cache group metadata")
    groups = [group.get("group_idx") for group in metadata]
    if any(
        type(group) is not int or not 0 <= group <= 0xFFFFFFFF for group in groups
    ) or len(set(groups)) != len(groups):
        raise ValueError("KV cache group ids must be unique unsigned integers")
    recurrent_groups = [
        group["group_idx"]
        for group in metadata
        if group.get("kind") == RECURRENT_KV_CACHE_KIND
    ]
    window_groups = [
        group["group_idx"]
        for group in metadata
        if group.get("kind") == SLIDING_WINDOW_KV_CACHE_KIND
    ]
    # A model with neither kind the options name is left alone, whatever its
    # other groups.
    if not (enabled and recurrent_groups) and not (window_enabled and window_groups):
        return None
    # A checkpoint is where every group can resume: one published without a
    # group the engine has would credit blocks the engine cannot resume from.
    if recurrent_groups and not enabled:
        raise ValueError(
            "The model has recurrent cache groups: sliding-window KV events "
            "(DYN_VLLM_SWA_KV_EVENTS) also require DYN_VLLM_RECURRENT_KV_EVENTS"
        )
    if window_groups and not window_enabled:
        raise ValueError(
            "The model has sliding-window cache groups: recurrent KV events "
            "(DYN_VLLM_RECURRENT_KV_EVENTS) also require DYN_VLLM_SWA_KV_EVENTS"
        )
    supported_kinds = MAIN_ATTENTION_KV_CACHE_KINDS | {
        RECURRENT_KV_CACHE_KIND,
        SLIDING_WINDOW_KV_CACHE_KIND,
    }
    if any(
        not isinstance(group.get("kind"), str) or group["kind"] not in supported_kinds
        for group in metadata
    ):
        raise ValueError(
            "Recurrent KV events support only full-attention, Mamba, and "
            "sliding-window groups; chunked-local, sliding-window MLA, and unknown "
            "groups are unsupported"
        )
    # The publisher learns a window group's size from its events; the engine
    # must report it here too, or the group is not one it can resume from.
    if any(
        type(group.get("sliding_window")) is not int or group["sliding_window"] <= 0
        for group in metadata
        if group["kind"] == SLIDING_WINDOW_KV_CACHE_KIND
    ):
        raise ValueError(
            "Sliding-window KV events require a positive window size for every "
            "sliding-window group"
        )
    checkpoint_groups = sorted(recurrent_groups + window_groups)
    # The publisher joins the groups into one event per complete checkpoint and
    # tracks which groups are resident in a 32-bit mask per checkpoint and tier.
    if len(checkpoint_groups) > MAX_RECURRENT_KV_GROUPS:
        raise ValueError(
            f"Recurrent KV events support at most {MAX_RECURRENT_KV_GROUPS} "
            f"recurrent and sliding-window cache groups; the engine has "
            f"{len(checkpoint_groups)}"
        )
    if not any(group["kind"] in MAIN_ATTENTION_KV_CACHE_KINDS for group in metadata):
        raise ValueError("Recurrent KV events require a full-attention cache group")

    sizes = [group.get("block_size") for group in metadata]
    if any(type(size) is not int or size <= 0 for size in sizes):
        raise ValueError("Recurrent KV events require positive group block sizes")
    unit = get_configured_kv_event_block_size(vllm_config)
    if type(unit) is not int or unit <= 0 or any(size != unit for size in sizes):
        raise ValueError(
            "Recurrent KV events require every cache group and the indexer to use "
            "one common block size; mixed or finer-than-indexer geometry is unsupported"
        )

    # These opt-in capabilities must be known explicitly. Older engine versions
    # without them cannot establish the resume contract from physical sizes alone.
    try:
        cache = vllm_config.cache_config
        prefix_match_unit = cache.prefix_match_unit
        prefix_caching = cache.enable_prefix_caching
        # vLLM 0.35 removed mamba_cache_mode (vllm#63830); prefix caching always aligns.
        mamba_cache_mode = (
            cache.mamba_cache_mode if hasattr(cache, "mamba_cache_mode") else "align"
        )
        parallel = vllm_config.parallel_config
        dcp_size = parallel.decode_context_parallel_size
        pcp_size = parallel.prefill_context_parallel_size
        speculative = vllm_config.speculative_config
        transfer = vllm_config.kv_transfer_config
    except AttributeError as error:
        raise ValueError(
            "Recurrent KV events require vLLM prefix-match, cache-mode, parallel, "
            "speculation, and connector capability fields"
        ) from error
    if prefix_caching is not True:
        raise ValueError("Recurrent KV events require prefix caching")
    if recurrent_groups and mamba_cache_mode != "align":
        raise ValueError(
            "Recurrent KV events require prefix caching and mamba_cache_mode='align'"
        )
    if prefix_match_unit is not None and (
        type(prefix_match_unit) is not int or prefix_match_unit != unit
    ):
        raise ValueError(
            "Recurrent KV events require prefix_match_unit to equal the indexer "
            "block size; finer hash geometry is unsupported"
        )
    if dcp_size != 1 or pcp_size != 1:
        raise ValueError("Recurrent KV events do not yet support context parallelism")
    # With EAGLE a sliding-window hit also needs one more block, which the
    # events do not say.
    if speculative is not None:
        raise ValueError(
            "Recurrent KV events do not yet support EAGLE or speculative decoding"
        )
    if transfer is not None:
        extra = transfer.kv_connector_extra_config
        if (
            transfer.kv_connector != "OffloadingConnector"
            or not isinstance(extra, dict)
            or extra.get("self_describing_kv_events") is not True
            or type(extra.get("blocks_per_chunk")) is not int
            or extra["blocks_per_chunk"] != 1
            or "block_size" in extra
            or extra.get("spec_name") not in (None, "CPUOffloadingSpec")
        ):
            raise ValueError(
                "Recurrent KV events support only OffloadingConnector with "
                "self_describing_kv_events=true, blocks_per_chunk=1, and the "
                "default CPU offloading spec"
            )

    # Under sparse retention (vLLM's default of 0, or a positive interval) a
    # sliding-window group caches only the blocks before some boundaries, so
    # one store can leave out blocks in the middle of its range. The event
    # does not say where, and the publisher would join the blocks on either
    # side. Dense retention caches every block.
    if (
        window_groups
        and getattr(cache, "prefix_cache_retention_interval", None) is not None
    ):
        raise ValueError(
            "Sliding-window KV events require dense prefix-cache retention: "
            "set --prefix-cache-retention-interval None"
        )

    # With no CP, no speculative tail, equal physical group sizes and no finer
    # prefix-match override, vLLM's scheduler LCM, hash GCD and hit alignment
    # are all the indexer block, so the engine can resume at every block
    # whose groups hold their state there. This is intentionally narrower
    # than general HMA. Window checkpoints are joined in the device tier
    # only; the publisher filters a window worker's offload-tier group events.
    return RecurrentKvLayout(recurrent_groups=checkpoint_groups)
