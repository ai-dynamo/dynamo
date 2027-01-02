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
    image_token_id: int | None = None,
) -> dict | None:
    """Build routing-only tokens and optional per-block vLLM image metadata.

    Without a block size or resolved image token, keep the pad-only projection.
    """
    if not mm_features:
        return None

    routing_token_ids = list(prompt_token_ids)
    n_tokens = len(routing_token_ids)
    found = False
    block_hashes: dict[int, list[int]] = {}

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
        if (
            image_token_id is not None
            and block_size is not None
            and block_size > 0
            and 0 <= start < end
        ):
            for block in range(start // block_size, (end - 1) // block_size + 1):
                block_hashes.setdefault(block, []).append(mm_hash)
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
    if block_size and image_token_id is not None:
        for block, hashes in block_hashes.items():
            # Match the event converter on the original worker tokens. Kimi
            # vision_chunk and Nemotron video can use the image placeholder.
            start = block * block_size
            if image_token_id not in prompt_token_ids[start : start + block_size]:
                continue
            if not block_mm_infos:
                block_mm_infos = [None] * ((n_tokens + block_size - 1) // block_size)
            # The block hasher sorts labels. Encode the ordinal before filtering.
            objects = [
                {"mm_hash": (h & ~MM_PAD_HASH_MASK) | index, "offsets": []}
                for index, h in enumerate(hashes)
                if h > MM_PAD_HASH_MASK
            ]
            if objects:
                block_mm_infos[block] = {"mm_objects": objects}

    return {
        "routing_token_ids": routing_token_ids,
        "block_mm_infos": block_mm_infos,
        "expanded_prompt_len": n_tokens,
    }
