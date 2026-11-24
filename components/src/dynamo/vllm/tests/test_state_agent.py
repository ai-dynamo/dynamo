# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("vllm.config")

from vllm.config import KVTransferConfig  # noqa: E402

from dynamo.common import kv_state_agent  # noqa: E402
from dynamo.common.kv_state_agent import worker_raw_topic  # noqa: E402
from dynamo.vllm import kv_hints, state_agent  # noqa: E402
from dynamo.vllm.cache_info import DYNAMO_KV_EVENT_BLOCK_SIZE_KEY  # noqa: E402

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.router,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.usefixtures("vllm_cpu_platform_when_no_accelerator"),
]


def _owner(slot: str) -> str:
    return f"{'01' * 16}:{'02' * 16}/{'03' * 8}/{slot * 32}"


def _config(mapping: dict[str, str], host: str = "worker-a.example"):
    return SimpleNamespace(
        namespace="ns",
        component="backend",
        endpoint="generate",
        kv_state_endpoint=None,
        engine_args=SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                kv_connector_extra_config={
                    "dynamo_state_agent": {
                        "raw_advertise_host": host,
                        "cache_owner_ids": mapping,
                    }
                }
            ),
            kv_events_config=SimpleNamespace(
                endpoint="tcp://*:5557",
                enable_kv_cache_events=True,
                topic=worker_raw_topic(mapping.values()),
            ),
            enable_prefix_caching=True,
        ),
    )


def _vllm_config(start: int, size: int):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_external_lb=False,
            data_parallel_hybrid_lb=True,
            data_parallel_rank=start,
            data_parallel_size_local=size,
        ),
        cache_config=SimpleNamespace(block_size=64),
        additional_config={},
    )


def test_state_agent_config_rejects_ambiguous_identity_and_host_before_start():
    with pytest.raises(ValueError, match="unique"):
        state_agent.state_agent_settings(_config({"4": _owner("a"), "7": _owner("a")}))
    with pytest.raises(ValueError, match="non-loopback"):
        state_agent.state_agent_settings(_config({"4": _owner("a")}, "127.0.0.1"))
    for invalid in (
        "worker.example:1234",
        "2001:db8::1",
        "[2001:db8::1",
        "[127.0.0.2]",
    ):
        with pytest.raises(ValueError):
            state_agent.state_agent_settings(_config({"4": _owner("a")}, invalid))

    assert (
        state_agent.state_agent_settings(_config({"4": _owner("a")}, "[2001:db8::1]"))
        is not None
    )


def test_state_agent_worker_rejects_recurrent_kv_events(monkeypatch):
    """Recurrent checkpoint events need a direct publisher, so a state-agent
    worker refuses the option at startup."""
    config = _config({"4": _owner("a")})
    config.headless = False
    config.realtime = False
    config.embedding_worker = False
    config.classify_worker = False
    config.disaggregation_mode = state_agent.DisaggregationMode.AGGREGATED

    monkeypatch.delenv("DYN_VLLM_RECURRENT_KV_EVENTS", raising=False)
    state_agent.validate_state_agent_worker(config)

    monkeypatch.setenv("DYN_VLLM_RECURRENT_KV_EVENTS", "1")
    with pytest.raises(ValueError, match="require a direct publisher"):
        state_agent.validate_state_agent_worker(config)

    # A worker without a state agent is not this check's concern.
    config.engine_args.kv_transfer_config.kv_connector_extra_config = {}
    state_agent.validate_state_agent_worker(config)


@pytest.mark.asyncio
async def test_closed_lifecycle_rejects_and_closes_late_owner():
    lifecycle = state_agent.StateAgentLifecycle()
    owner = SimpleNamespace(close=AsyncMock())

    await lifecycle.close()
    with pytest.raises(RuntimeError, match="closed"):
        await lifecycle.install(owner)

    owner.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_closed_lifecycle_bounds_late_owner_cleanup(monkeypatch):
    never_finishes = asyncio.Event()
    lifecycle = state_agent.StateAgentLifecycle()
    owner = SimpleNamespace(close=AsyncMock(side_effect=never_finishes.wait))
    monkeypatch.setattr(kv_state_agent, "_STATE_AGENT_CLOSE_TIMEOUT_SECS", 0.01)

    await lifecycle.close()
    with pytest.raises(RuntimeError, match="closed"):
        await lifecycle.install(owner)

    owner.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_lifecycle_close_has_a_bounded_wait(monkeypatch, caplog):
    never_finishes = asyncio.Event()
    lifecycle = state_agent.StateAgentLifecycle()
    owner = SimpleNamespace(close=AsyncMock(side_effect=never_finishes.wait))
    monkeypatch.setattr(kv_state_agent, "_STATE_AGENT_CLOSE_TIMEOUT_SECS", 0.01)
    await lifecycle.install(owner)

    await lifecycle.close()

    owner.close.assert_awaited_once()
    assert "cleanup timed out" in caplog.text


def test_cli_validates_state_agent_after_vllm_engine_config():
    from dynamo.vllm.args import parse_args

    transfer = {
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "dynamo_state_agent": {
                "raw_advertise_host": "worker-a.example",
                "cache_owner_ids": {"0": _owner("a")},
            }
        },
    }
    events = {
        "publisher": "zmq",
        "topic": "kv-events",
        "endpoint": "tcp://*:5557",
        "enable_kv_cache_events": True,
    }
    config = parse_args(
        [
            "--model",
            "Qwen/Qwen3-0.6B",
            "--kv-transfer-config",
            json.dumps(transfer),
            "--kv-events-config",
            json.dumps(events),
        ]
    )

    assert state_agent.state_agent_settings(config) is not None
    # The worker publishes on its state-agent topic, not the configured one.
    assert config.engine_args.kv_events_config.topic == worker_raw_topic([_owner("a")])


def test_drop_state_agent_section_copies_only_when_the_key_is_set():
    section = {
        "raw_advertise_host": "worker-a.example",
        "cache_owner_ids": {"0": _owner("a")},
    }
    expected = state_agent.StateAgentSettings("worker-a.example", {0: _owner("a")})
    nixl = {"kv_connector": "NixlConnector", "kv_role": "kv_producer"}
    for connector, extra, kept in (
        (
            "OffloadingConnector",
            {"cpu_bytes_to_use": 1, "dynamo_state_agent": section},
            {"cpu_bytes_to_use": 1},
        ),
        (
            "MultiConnector",
            {"connectors": [nixl], "dynamo_state_agent": section},
            {"connectors": [nixl]},
        ),
    ):
        transfer = KVTransferConfig(
            kv_connector=connector, kv_role="kv_both", kv_connector_extra_config=extra
        )
        config = SimpleNamespace(
            engine_args=SimpleNamespace(kv_transfer_config=transfer)
        )
        vllm_config = SimpleNamespace(kv_transfer_config=transfer)
        state_agent.drop_state_agent_section(vllm_config)
        assert vllm_config.kv_transfer_config.kv_connector_extra_config == kept
        assert vllm_config.kv_transfer_config.engine_id == transfer.engine_id
        assert state_agent.state_agent_settings(config) == expected

    transfer = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"cpu_bytes_to_use": 1},
    )
    vllm_config = SimpleNamespace(kv_transfer_config=transfer)
    state_agent.drop_state_agent_section(vllm_config)
    assert vllm_config.kv_transfer_config is transfer
    vllm_config = SimpleNamespace(kv_transfer_config=None)
    state_agent.drop_state_agent_section(vllm_config)
    assert vllm_config.kv_transfer_config is None


@pytest.mark.asyncio
async def test_attachment_owner_preserves_global_rank_and_resolved_endpoint(
    monkeypatch,
):
    captured = {}

    class FakeOwner:
        def __init__(self, endpoint, worker_id, descriptors):
            captured.update(
                endpoint=endpoint, worker_id=worker_id, descriptors=descriptors
            )

        async def start(self):
            captured["started"] = True

    monkeypatch.setattr(state_agent, "KvStateAttachmentOwner", FakeOwner)
    endpoint = SimpleNamespace(connection_id=lambda: 17)
    config = _config(
        {
            "7": _owner("d"),
            "4": _owner("a"),
            "6": _owner("c"),
            "5": _owner("b"),
        }
    )
    config.disaggregation_mode = state_agent.DisaggregationMode.PREFILL
    config.engine_args.kv_transfer_config.kv_connector_extra_config[
        "secondary_tiers"
    ] = [
        {
            "router_capabilities": ["router_hint"],
            "control_advertise_host": "cache-owner.example",
            "control_ports": ["23284", "23285", "23286", "23287"],
        }
    ]
    vllm_config = _vllm_config(4, 4)
    vllm_config.cache_config.block_size = 16
    vllm_config.additional_config[DYNAMO_KV_EVENT_BLOCK_SIZE_KEY] = 32
    owner = await state_agent.start_attachment_owner(
        config,
        endpoint,
        vllm_config,
        image_token_id=99,
        video_token_id=100,
    )

    assert owner is not None
    assert captured["worker_id"] == 17
    assert [item["kv_block_size"] for item in captured["descriptors"]] == [32] * 4
    assert vllm_config.cache_config.block_size == 16
    assert [item["global_dp_rank"] for item in captured["descriptors"]] == [4, 5, 6, 7]
    assert [item["raw_zmq_endpoint"] for item in captured["descriptors"]] == [
        "tcp://worker-a.example:5561",
        "tcp://worker-a.example:5562",
        "tcp://worker-a.example:5563",
        "tcp://worker-a.example:5564",
    ]
    topic = worker_raw_topic([_owner(slot) for slot in "abcd"])
    assert [item["raw_topic"] for item in captured["descriptors"]] == [topic] * 4
    assert [item["image_token_id"] for item in captured["descriptors"]] == [99] * 4
    assert [item["video_token_id"] for item in captured["descriptors"]] == [100] * 4
    # No kvcr tier: the descriptor keeps the durable default.
    assert not any(item["process_local_inventory"] for item in captured["descriptors"])
    assert [item["router_hint_source"] for item in captured["descriptors"]] == [
        {
            "source_control_endpoint": "tcp://cache-owner.example:23284",
            "worker_type": "prefill",
            "topology_domains": {},
        },
        {
            "source_control_endpoint": "tcp://cache-owner.example:23285",
            "worker_type": "prefill",
            "topology_domains": {},
        },
        {
            "source_control_endpoint": "tcp://cache-owner.example:23286",
            "worker_type": "prefill",
            "topology_domains": {},
        },
        {
            "source_control_endpoint": "tcp://cache-owner.example:23287",
            "worker_type": "prefill",
            "topology_domains": {},
        },
    ]
    assert captured["started"] is True


@pytest.mark.asyncio
async def test_attachment_owner_publishes_the_worker_island(monkeypatch):
    captured = {}

    class FakeOwner:
        def __init__(self, endpoint, worker_id, descriptors):
            captured["descriptors"] = descriptors

        async def start(self):
            pass

    monkeypatch.setattr(state_agent, "KvStateAttachmentOwner", FakeOwner)
    config = _config({"0": _owner("a")})
    config.disaggregation_mode = state_agent.DisaggregationMode.PREFILL
    config.engine_args.kv_transfer_config.kv_connector_extra_config[
        "secondary_tiers"
    ] = [
        {
            "type": "kvcr",
            "router_capabilities": ["router_hint"],
            "control_advertise_host": "cache-owner.example",
            "control_ports": ["23280"],
        }
    ]
    await state_agent.start_attachment_owner(
        config,
        SimpleNamespace(connection_id=lambda: 17),
        _vllm_config(0, 1),
        image_token_id=None,
        topology_domains={"rdma-island": "island-1"},
    )

    assert [
        item["router_hint_source"]["topology_domains"]
        for item in captured["descriptors"]
    ] == [{"rdma-island": "island-1"}]
    # An in-process kvcr tier (no service socket) owns process-local inventory.
    assert [item["process_local_inventory"] for item in captured["descriptors"]] == [
        True
    ]


@pytest.mark.asyncio
async def test_attachment_owner_publishes_validated_disk_source_capabilities(
    monkeypatch,
):
    captured = {}

    class FakeOwner:
        def __init__(self, endpoint, worker_id, descriptors):
            captured["descriptors"] = descriptors

        async def start(self):
            pass

    capabilities = {"disk": ["kvcr.nixlmosaic.g3.v1"]}
    monkeypatch.setattr(state_agent, "KvStateAttachmentOwner", FakeOwner)
    modules = {
        "kvcr": SimpleNamespace(
            router_hint_remote_fetch_capabilities=lambda _: capabilities,
            NixlMosaicG3Options=SimpleNamespace,
        ),
        "kvcr.config": SimpleNamespace(KVCRBackendConfigs=SimpleNamespace),
    }
    monkeypatch.setattr(kv_hints, "import_module", modules.__getitem__)
    config = _config({"4": _owner("a"), "5": _owner("b")})
    transfer = config.engine_args.kv_transfer_config
    transfer.kv_connector = "OffloadingConnector"
    transfer.kv_role = "kv_both"
    transfer.kv_connector_extra_config.update(
        spec_name="TieringOffloadingSpec",
        secondary_tiers=[
            {
                "type": "kvcr",
                "router_capabilities": ["router_hint"],
                "control_advertise_host": "cache-owner.example",
                "control_ports": [23284, 23285],
                "nixlmosaic_g3": {"namespace": "cache.hex-v1"},
            },
        ],
    )
    await state_agent.start_attachment_owner(
        config,
        SimpleNamespace(connection_id=lambda: 17),
        _vllm_config(4, 2),
        image_token_id=None,
    )

    assert [
        (
            item["cache_owner_id"],
            item["global_dp_rank"],
            item["router_hint_source"]["source_control_endpoint"],
            item["router_hint_source"]["remote_fetch_capabilities"],
        )
        for item in captured["descriptors"]
    ] == [
        (_owner("a"), 4, "tcp://cache-owner.example:23284", capabilities),
        (_owner("b"), 5, "tcp://cache-owner.example:23285", capabilities),
    ]


@pytest.mark.asyncio
async def test_partial_rank_mapping_is_rejected_before_owner_construction(monkeypatch):
    constructed = False

    class UnexpectedOwner:
        def __init__(self, *_args, **_kwargs):
            nonlocal constructed
            constructed = True

    monkeypatch.setattr(state_agent, "KvStateAttachmentOwner", UnexpectedOwner)
    with pytest.raises(ValueError, match="exactly cover"):
        await state_agent.start_attachment_owner(
            _config({"4": _owner("a")}),
            SimpleNamespace(connection_id=lambda: 17),
            _vllm_config(4, 2),
            image_token_id=None,
        )
    assert constructed is False


@pytest.mark.asyncio
async def test_topic_mismatch_is_rejected_before_owner_construction(monkeypatch):
    monkeypatch.setattr(state_agent, "KvStateAttachmentOwner", None)
    config = _config({"4": _owner("a")})
    config.engine_args.kv_events_config.topic = "kv-events"
    with pytest.raises(ValueError, match="state-agent worker topic"):
        await state_agent.start_attachment_owner(
            config,
            SimpleNamespace(connection_id=lambda: 17),
            _vllm_config(4, 1),
            image_token_id=None,
        )
