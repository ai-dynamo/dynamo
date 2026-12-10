# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render Qwen UUID-only slots for an aggregated worker with a peer CPU cache."""

import ipaddress
from typing import Any

import torch

from dynamo.llm.exceptions import InvalidArgument

RESEND = "resend image data"


def _grid(item: Any) -> list[int] | None:
    """The item's Qwen grid, or None for a handle-only item (SHM processor cache)."""
    if item is None or "image_grid_thw" not in item:
        return None
    grid = item["image_grid_thw"].data.flatten().tolist()
    if len(grid) != 3 or any(type(size) is not int or size <= 0 for size in grid):
        raise InvalidArgument("Invalid Qwen image grid")
    return grid


async def render_peer_prompt(
    engine: Any,
    prompt: dict[str, Any],
    refs: list[dict[str, Any] | None],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Use the native renderer for pixels and for ordered Qwen placeholders.

    A local slot whose image the processor cache evicted falls back to the peer source the
    router attached to it.
    """
    try:
        return await _render(engine, prompt, refs)
    except InvalidArgument:
        raise
    except Exception:
        fallback = [
            ref["fallback"] if ref is not None and ref.get("fallback") else ref
            for ref in refs
        ]
        if fallback == refs:
            raise
        return await _render(engine, prompt, fallback)


async def _render(
    engine: Any,
    prompt: dict[str, Any],
    refs: list[dict[str, Any] | None],
) -> tuple[dict[str, Any], dict[str, Any]]:
    images = prompt["multi_modal_data"]["image"]
    if not isinstance(images, list):
        images = [images]
    uuids = prompt["multi_modal_uuids"]["image"]
    if len(refs) != len(images) or len(uuids) != len(images):
        raise InvalidArgument("UUID peer cache image order does not match the prompt")

    raw_indices = []
    grids = []
    transfer_params = {}
    for index, (ref, image, uuid) in enumerate(zip(refs, images, uuids, strict=True)):
        if ref is None:
            raw_indices.append(index)
            grids.append(None)
            continue
        if image is not None or ref["uuid"] != uuid:
            raise InvalidArgument(
                "UUID peer cache reference does not match the image slot"
            )
        if ref.get("local"):
            grid = ref.get("image_grid_thw")
            if grid is None and "transfer" in ref:
                grid = ref["transfer"]["metadata"]["image_grid_thw"]
            grids.append(grid)
            raw_indices.append(index)
            continue
        transfer = ref["transfer"]
        grids.append(transfer["metadata"]["image_grid_thw"])
        try:
            ipaddress.ip_address(transfer["peer_host"])
        except ValueError:
            raise InvalidArgument(
                "UUID peer cache peer host must be an IP address"
            ) from None
        transfer_params[ref["mm_hash"]] = transfer

    renderer = engine.renderer
    # Options such as mm_processor_kwargs feed the processor and the cache hash, so the
    # subset renders below must carry them like the full prompt does.
    options = {
        key: value
        for key, value in prompt.items()
        if key
        not in ("prompt", "prompt_token_ids", "multi_modal_data", "multi_modal_uuids")
    }
    raw = None
    if raw_indices:
        image_token = engine.vllm_config.model_config.hf_config.image_token_id

        async def render_selected(indices, *, skip_mm_cache=False):
            (result,) = await renderer.render_cmpl_async(
                [
                    {
                        **options,
                        "prompt_token_ids": [image_token] * len(indices),
                        "multi_modal_data": {"image": [images[i] for i in indices]},
                        "multi_modal_uuids": {"image": [uuids[i] for i in indices]},
                    }
                ],
                skip_mm_cache=skip_mm_cache,
            )
            return result

        raw = await render_selected(raw_indices)
        for position, index in enumerate(raw_indices):
            grid = _grid(raw["mm_kwargs"]["image"][position])
            if grid is not None:
                grids[index] = grid
        # The replicated sender cache can omit kwargs on a hit. For a
        # retransmitted image, derive just its grid again from the supplied
        # pixels while preserving the native engine-side cache reference.
        retransmitted = [
            i for i in raw_indices if grids[i] is None and images[i] is not None
        ]
        if retransmitted:
            uncached = await render_selected(retransmitted, skip_mm_cache=True)
            for index, item in zip(
                retransmitted, uncached["mm_kwargs"]["image"], strict=True
            ):
                grids[index] = _grid(item)

    if any(grid is None for grid in grids):
        raise InvalidArgument(f"Missing Qwen image grid; {RESEND}")

    (rendered,) = await renderer.render_cmpl_async(
        [
            {
                **prompt,
                "multi_modal_data": {
                    "image": {"image_grid_thw": torch.tensor(grids, dtype=torch.int64)}
                },
            }
        ],
        skip_mm_cache=True,
    )
    items = list(rendered["mm_kwargs"]["image"])
    hashes = rendered["mm_hashes"]["image"]
    for index, ref in enumerate(refs):
        if ref is not None and not ref.get("local"):
            # The native hash covers this request's UUID and media options; a peer entry
            # made under other options is a different embedding.
            if hashes[index] != ref["mm_hash"]:
                raise InvalidArgument(
                    f"Peer embedding does not match the image; {RESEND}"
                )
    if raw is not None:
        for position, index in enumerate(raw_indices):
            items[index] = raw["mm_kwargs"]["image"][position]
            hashes[index] = raw["mm_hashes"]["image"][position]
    rendered["mm_kwargs"]["image"] = items
    return rendered, transfer_params


def fresh_processor_grids(
    prompt: dict[str, Any], rendered: dict[str, Any]
) -> list[list[int] | None]:
    images = prompt["multi_modal_data"]["image"]
    if not isinstance(images, list):
        images = [images]
    return [
        _grid(item) if image is not None else None
        for image, item in zip(images, rendered["mm_kwargs"]["image"], strict=True)
    ]
