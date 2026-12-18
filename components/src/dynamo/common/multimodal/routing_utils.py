# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Utilities for building multimodal routing metadata from vLLM's mm_features.

Image pads retain the canonical low 30 bits. With a known KV block size,
carry the remaining bits in block_mm_infos as in Rust's
BlockExtraInfo::for_padded_images.
"""

from __future__ import annotations

from typing import Any

# Dynamo's SGLang routing compatibility protocol, also pinned in Rust
# (dynamo_kv_router::protocols::pad_value_for_mm_hash).
MM_PAD_SHIFT_VALUE = 1_000_000
MM_PAD_HASH_MASK = (1 << 30) - 1
_CONTENT_MM_HASH_PREFIX = "content:"


def mm_content_hash_hex(mm_hash: str) -> str:
    """Return a vLLM content hash hex digest without its vLLM 0.35+ domain tag."""
    return mm_hash.removeprefix(_CONTENT_MM_HASH_PREFIX)


def pad_value_for_mm_hash(mm_hash: int) -> int:
    """Canonical per-image pad_value from a routing-side mm_hash (low 30 bits)."""
    return MM_PAD_SHIFT_VALUE + (mm_hash & MM_PAD_HASH_MASK)


def _parse_routing_mm_hash(raw_hash: str) -> int | None:
    """Extract the leading 64-bit routing hash from a vLLM content digest."""
    digest = raw_hash.removeprefix(_CONTENT_MM_HASH_PREFIX)
    if len(digest) < 16:
        return None
    try:
        return int(digest[:16], 16)
    except ValueError:
        return None


def _is_embed_mask(mm_position: Any) -> list[bool] | None:
    is_embed = getattr(mm_position, "is_embed", None)
    if is_embed is None:
        return None
    if hasattr(is_embed, "detach"):
        is_embed = is_embed.detach().cpu().tolist()
    elif hasattr(is_embed, "tolist"):
        is_embed = is_embed.tolist()
    return [bool(value) for value in is_embed]


def build_mm_routing_info_from_features(
    mm_features: list[Any],
    prompt_token_ids: list[int],
    block_size: int | None = None,
) -> dict | None:
    """Build routing-only tokens and optional per-block vLLM image metadata.

    Callers without a block size get the legacy pad-only projection.
    """
    if not mm_features:
        return None

    routing_token_ids = list(prompt_token_ids)
    n_tokens = len(routing_token_ids)
    found = False
    block_hashes: dict[int, list[int]] = {}
    image_blocks: set[int] = set()

    for f in mm_features:
        if f.mm_hash is None:
            continue
        # Hex hash string (bare or `content:`-tagged) -> 64-bit int, then pad_value.
        mm_hash = _parse_routing_mm_hash(f.mm_hash)
        if mm_hash is None:
            continue
        pad = pad_value_for_mm_hash(mm_hash)
        start = f.mm_position.offset
        end = min(start + f.mm_position.length, n_tokens)
        is_embed = _is_embed_mask(f.mm_position)
        if block_size is not None and block_size > 0 and 0 <= start < end:
            for block in range(start // block_size, (end - 1) // block_size + 1):
                block_hashes.setdefault(block, []).append(mm_hash)
                if f.modality == "image":
                    first = max(0, block * block_size - start)
                    last = min(end, (block + 1) * block_size) - start
                    if is_embed is None or any(is_embed[first:last]):
                        image_blocks.add(block)
        if is_embed is None:
            for i in range(start, end):
                routing_token_ids[i] = pad
                found = True
        else:
            for rel_idx, use_pad in enumerate(is_embed[: end - start]):
                if use_pad:
                    routing_token_ids[start + rel_idx] = pad
                    found = True

    if not found:
        return None

    block_mm_infos: list[dict | None] = []
    if image_blocks and block_size:
        block_mm_infos = [None] * ((n_tokens + block_size - 1) // block_size)
        for block in image_blocks:
            # The block hasher sorts labels. Encode the ordinal before filtering.
            objects = [
                {"mm_hash": (h & ~MM_PAD_HASH_MASK) | index, "offsets": []}
                for index, h in enumerate(block_hashes[block])
                if h > MM_PAD_HASH_MASK
            ]
            if objects:
                block_mm_infos[block] = {"mm_objects": objects}

    return {
        "routing_token_ids": routing_token_ids,
        "block_mm_infos": block_mm_infos,
        "expanded_prompt_len": n_tokens,
    }
