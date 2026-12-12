# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for rendering UUID-only image slots from peer embedding caches."""

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from dynamo.llm.exceptions import InvalidArgument
from dynamo.vllm.multimodal_utils.uuid_peer_cache import (
    fresh_processor_grids,
    render_peer_prompt,
)

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.vllm,
    pytest.mark.gpu_0,
    pytest.mark.multimodal,
]

PIXELS_GRID = [1, 4, 4]


def _item(grid: list[int]) -> dict[str, Any]:
    return {"image_grid_thw": SimpleNamespace(data=torch.tensor([grid]))}


class FakeRenderer:
    """Renders pixel images to a fixed grid and metadata items to their own grid."""

    def __init__(self, evicted: frozenset[str] = frozenset()) -> None:
        self.calls: list[tuple[dict[str, Any], bool]] = []
        # UUID-only images the processor cache no longer holds.
        self.evicted = evicted

    async def render_cmpl_async(
        self, prompts: list[dict[str, Any]], skip_mm_cache: bool = False
    ) -> list[dict[str, Any]]:
        (prompt,) = prompts
        self.calls.append((prompt, skip_mm_cache))
        images = prompt["multi_modal_data"]["image"]
        uuids = prompt["multi_modal_uuids"]["image"]
        if isinstance(images, dict):
            # Like vLLM, a metadata-only item hashes as its UUID.
            items = [_item(grid) for grid in images["image_grid_thw"].tolist()]
            hashes = list(uuids)
        else:
            for image, uuid in zip(images, uuids):
                if image is None and uuid in self.evicted:
                    raise ValueError(f"processor cache miss for {uuid}")
            items = [_item(PIXELS_GRID) for _ in images]
            hashes = [f"local-{uuid}" for uuid in uuids]
        return [{"mm_kwargs": {"image": items}, "mm_hashes": {"image": hashes}}]


def _engine(renderer: FakeRenderer) -> Any:
    hf_config = SimpleNamespace(image_token_id=151655)
    vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=hf_config))
    return SimpleNamespace(renderer=renderer, vllm_config=vllm_config)


def _prompt(images: list[Any], uuids: list[str]) -> dict[str, Any]:
    return {
        "prompt_token_ids": [1, 2, 3],
        "multi_modal_data": {"image": images},
        "multi_modal_uuids": {"image": uuids},
    }


def _peer(uuid: str, mm_hash: str, host: str = "127.0.0.1") -> dict[str, Any]:
    return {
        "uuid": uuid,
        "mm_hash": mm_hash,
        "local": False,
        "transfer": {
            "metadata": {"image_grid_thw": [1, 2, 2]},
            "peer_host": host,
            "peer_port": 9000,
            "size_bytes": 1024,
            "shape": [1, 128],
        },
    }


@pytest.mark.asyncio
async def test_mixed_fresh_local_and_peer_slots() -> None:
    renderer = FakeRenderer()
    prompt = {
        **_prompt(["pixels", None, None], ["fresh", "local", "old"]),
        "mm_processor_kwargs": {"max_pixels": 1024},
    }
    refs = [
        None,
        {"uuid": "local", "local": True, "image_grid_thw": [1, 6, 6]},
        # The source worker may run on another node.
        _peer("old", "old", host="10.0.0.2"),
    ]

    rendered, transfer = await render_peer_prompt(_engine(renderer), prompt, refs)

    assert list(transfer) == ["old"]
    assert transfer["old"]["peer_host"] == "10.0.0.2"
    assert rendered["mm_hashes"]["image"] == ["local-fresh", "local-local", "old"]
    # The peer slot keeps the metadata-only item; local slots keep the renderer's.
    grids = [
        item["image_grid_thw"].data.flatten().tolist()
        for item in rendered["mm_kwargs"]["image"]
    ]
    assert grids == [PIXELS_GRID, PIXELS_GRID, [1, 2, 2]]
    assert renderer.calls[-1][1] is True
    # Every render, including the subset of pixel and local slots, keeps the options.
    assert all(
        call["mm_processor_kwargs"] == {"max_pixels": 1024}
        for call, _ in renderer.calls
    )


@pytest.mark.asyncio
async def test_rejects_mismatched_or_unaddressable_references() -> None:
    engine = _engine(FakeRenderer())
    prompt = _prompt([None], ["old"])
    with pytest.raises(InvalidArgument, match="does not match"):
        await render_peer_prompt(engine, prompt, [_peer("other", "h")])
    with pytest.raises(InvalidArgument, match="IP address"):
        await render_peer_prompt(engine, prompt, [_peer("old", "h", host="peer-pod")])
    with pytest.raises(InvalidArgument, match="image order"):
        await render_peer_prompt(engine, prompt, [])


@pytest.mark.asyncio
async def test_rejects_peer_entry_made_under_other_options() -> None:
    engine = _engine(FakeRenderer())
    with pytest.raises(InvalidArgument, match="resend image data"):
        await render_peer_prompt(
            engine, _prompt([None], ["old"]), [_peer("old", "stale")]
        )


@pytest.mark.asyncio
async def test_evicted_local_slot_falls_back_to_its_peer_source() -> None:
    engine = _engine(FakeRenderer(evicted=frozenset({"local"})))
    local = {
        "uuid": "local",
        "local": True,
        "image_grid_thw": [1, 2, 2],
        "fallback": _peer("local", "local"),
    }
    rendered, transfer = await render_peer_prompt(
        engine, _prompt([None], ["local"]), [local]
    )
    assert list(transfer) == ["local"]
    assert rendered["mm_hashes"]["image"] == ["local"]


def test_fresh_processor_grids_report_only_pixel_slots() -> None:
    prompt = _prompt(["pixels", None, "pixels"], ["fresh", "old", "handle"])
    # A handle-only item (SHM processor cache) carries no grid.
    rendered = {"mm_kwargs": {"image": [_item([1, 4, 4]), _item([1, 2, 2]), {}]}}
    assert fresh_processor_grids(prompt, rendered) == [[1, 4, 4], None, None]
