# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""register_model publishes the disaggregated speculative-decoding card keys."""

import asyncio
import json
import pathlib

import pytest

from dynamo.llm import (
    ModelInput,
    ModelRuntimeConfig,
    ModelType,
    WorkerType,
    register_model,
)
from dynamo.runtime import DistributedRuntime

pytestmark = [
    pytest.mark.unit,
    pytest.mark.none,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]

# A local model directory, so the full card path loads without a download.
MODEL_DIR = (
    pathlib.Path(__file__).parents[3]
    / "frontend/llm/tests/data/sample-models/TinyLlama_v1.1"
)


def _runtime_config(decode_first: bool) -> ModelRuntimeConfig:
    config = ModelRuntimeConfig()
    config.decode_first = decode_first
    return config


def _published_cards(store: str) -> list[dict]:
    paths = sorted(pathlib.Path(store).glob("v1/mdc/**/*"))
    return [
        json.loads(path.read_text())["card_json"] for path in paths if path.is_file()
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("skip_model_assets", [True, False], ids=["minimal", "full"])
async def test_register_model_publishes_spec_decode_keys(
    temp_file_store, skip_model_assets
):
    runtime = DistributedRuntime(asyncio.get_running_loop(), "file", "tcp")
    try:
        decoder = runtime.endpoint("test.backend.generate")
        await decoder.register_endpoint_instance()
        await register_model(
            ModelInput.Tokens,
            ModelType.Chat,
            decoder,
            str(MODEL_DIR),
            "target",
            runtime_config=_runtime_config(True),
            worker_type=WorkerType.Decode,
            needs=[[WorkerType.Prefill]],
            self_host_metadata=False,
            skip_model_assets=skip_model_assets,
            model_role="target",
            draft_model="draft",
            disagg_spec_decode={"version": 1, "order": "decode_first"},
        )
        adapter = runtime.endpoint("test.adapter.generate")
        await adapter.register_endpoint_instance()
        await register_model(
            ModelInput.Tokens,
            ModelType.Empty,
            adapter,
            str(MODEL_DIR),
            "draft",
            worker_type=WorkerType.Decode,
            needs=[[WorkerType.Prefill]],
            self_host_metadata=False,
            skip_model_assets=skip_model_assets,
            model_role="draft",
            disagg_spec_decode={"version": 1},
            spec_decode_draft_decoder="dd-0",
        )

        cards = {
            card["display_name"]: card for card in _published_cards(temp_file_store)
        }
        target = cards["target"]
        assert target["model_role"] == "target"
        assert target["draft_model"] == "draft"
        assert target["disagg_spec_decode"] == {"version": 1, "order": "decode_first"}
        # A decode-first target's prefill is optional.
        assert target["needs"] == []
        draft = cards["draft"]
        assert draft["model_role"] == "draft"
        assert "draft_model" not in draft
        assert draft["needs"] == [["prefill"]]
        assert "dynamo.spec_decode/draft_decoder=dd-0" in (
            draft["runtime_config"]["taints"]
        )
    finally:
        runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("skip_model_assets", [True, False], ids=["minimal", "full"])
@pytest.mark.parametrize(
    "decode_first, block, draft_decoder",
    [
        (False, {"version": 1, "order": "decode_first"}, None),
        (True, {"version": 1, "order": "session"}, None),
        (False, {"version": 1, "order": "later"}, None),
        (False, [1], None),
        (False, {"version": 1, "order": "session"}, "a=b"),
    ],
    ids=[
        "order-without-flag",
        "session-with-flag",
        "unknown-order",
        "not-object",
        "bad-id",
    ],
)
async def test_register_model_refuses_bad_spec_decode_keys(
    temp_file_store, skip_model_assets, decode_first, block, draft_decoder
):
    runtime = DistributedRuntime(asyncio.get_running_loop(), "file", "tcp")
    try:
        endpoint = runtime.endpoint("test.backend.generate")
        await endpoint.register_endpoint_instance()
        with pytest.raises(ValueError, match="disagg_spec_decode"):
            await register_model(
                ModelInput.Tokens,
                ModelType.Chat,
                endpoint,
                str(MODEL_DIR),
                "target",
                runtime_config=_runtime_config(decode_first),
                worker_type=WorkerType.Decode,
                needs=[[WorkerType.Prefill]],
                self_host_metadata=False,
                skip_model_assets=skip_model_assets,
                model_role="target",
                draft_model="draft",
                disagg_spec_decode=block,
                spec_decode_draft_decoder=draft_decoder,
            )
        assert _published_cards(temp_file_store) == []
    finally:
        runtime.shutdown()
