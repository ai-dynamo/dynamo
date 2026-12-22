# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import AsyncMock, MagicMock

import pytest

pytest.importorskip(
    "dynamo._core.backend",
    reason="Dynamo native bindings are required",
    exc_type=ImportError,
)

from dynamo.common.backend.engine import RawEngine  # noqa: E402
from dynamo.gcpu.engine import GcpuEngine  # noqa: E402
from dynamo.llm import ModelInput  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.gpu_0, pytest.mark.pre_merge]


async def test_chat_only_registration_does_not_advertise_kv_routing(monkeypatch):
    monkeypatch.setenv("GCPU_API_KEY", "test-key")
    engine, config = await GcpuEngine.from_args(
        [
            "--model",
            "test-model",
            "--served-model-name",
            "public",
            "--discovery-backend",
            "file",
        ]
    )
    assert isinstance(engine, RawEngine)
    assert config.endpoint_types == "chat"
    assert config.model_input == ModelInput.Text
    assert not config.enable_kv_routing
    assert not config.enable_local_indexer
    assert config.discovery_backend == "file"
    assert engine.client.api_key == "test-key"
    engine.client.start = AsyncMock()
    metadata = await engine.start(1)
    assert metadata.model == "test-model"
    assert metadata.served_model_name == "public"
    assert metadata.llm is None


async def test_generate_preserves_chunks_and_rewrites_model():
    bridge = MagicMock()

    async def generate(request, request_id):
        yield {"model": "upstream", "choices": [], "usage": {"total_tokens": 2}}

    bridge.generate = generate
    context = MagicMock()
    context.is_stopped.return_value = False
    engine = GcpuEngine(bridge, "public")
    assert [chunk async for chunk in engine.generate({}, context)] == [
        {"model": "public", "choices": [], "usage": {"total_tokens": 2}}
    ]
