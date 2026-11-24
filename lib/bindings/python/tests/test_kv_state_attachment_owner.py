# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio

import pytest

from dynamo.llm import KvStateAttachmentOwner
from dynamo.runtime import DistributedRuntime

pytestmark = [pytest.mark.unit, pytest.mark.gpu_0, pytest.mark.pre_merge]


@pytest.mark.asyncio
async def test_attachment_owner_deserializes_disk_protocols(monkeypatch):
    monkeypatch.setenv("DYN_SYSTEM_PORT", "-1")
    runtime = DistributedRuntime(
        asyncio.get_running_loop(), "mem", "tcp", event_plane="zmq"
    )
    try:
        endpoint = runtime.endpoint("test.backend.generate")
        domain = f"{'01' * 16}:{'02' * 16}"
        source = {
            "worker_type": "decode",
            "source_control_endpoint": "tcp://worker.example:23280",
        }
        descriptor = {
            "cache_owner_id": f"{domain}/{'03' * 8}/{'04' * 16}",
            "global_dp_rank": 7,
            "kv_state_endpoint": "dyn://test.kv_state_agent.router",
            "indexer_domain_id": domain,
            "kv_block_size": 64,
            "raw_zmq_endpoint": "tcp://worker.example:5557",
            "router_hint_source": source,
        }
        assert isinstance(
            KvStateAttachmentOwner(endpoint, 42, [descriptor]), KvStateAttachmentOwner
        )

        source["remote_fetch_capabilities"] = {"disk": ["kvcr.nixlmosaic.g3.v1"]}
        assert isinstance(
            KvStateAttachmentOwner(endpoint, 42, [descriptor]), KvStateAttachmentOwner
        )

        source["remote_fetch_capabilities"] = {"disk": "kvcr.nixlmosaic.g3.v1"}
        with pytest.raises(Exception, match="expected a sequence"):
            KvStateAttachmentOwner(endpoint, 42, [descriptor])
    finally:
        runtime.shutdown()
