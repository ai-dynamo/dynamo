# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TensorRT-LLM's KVCR inventory attachment to the KV state agent, and hint forwarding."""

import json
from types import SimpleNamespace

import pytest

from dynamo.common.constants import (
    KV_HINT_TRANSFER_CAPABILITY_KEY,
    KV_HINT_TRANSFER_SOURCE_CONTROL_ENDPOINTS_RUNTIME_KEY,
    KV_HINT_TRANSFER_WORKER_TYPE_RUNTIME_KEY,
)
from dynamo.common.kv_state_agent import CACHE_OWNER_PATTERN, worker_raw_topic
from dynamo.trtllm import state_agent
from dynamo.trtllm.constants import DisaggregationMode

pytestmark = [
    pytest.mark.unit,
    pytest.mark.trtllm,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]

STREAMING = {"publisher": "zmq", "endpoint": "tcp://*:5557", "topic": ""}


def engine_args(publish_inventory=True, follow_hints=True, **settings):
    kvcr_settings = {
        "advertise_host": "192.0.2.10",
        "control_base_port": 47100,
        "publish_inventory": publish_inventory,
        **settings,
    }
    return {
        "tensor_parallel_size": 1,
        "kv_cache_config": {
            "kv_events_config": dict(STREAMING, enable_kv_cache_events=True)
        },
        "kv_sharing_config": {
            "stores": [{"driver": "kvcr", "settings": kvcr_settings}],
            "checkpoint_name": "qwen3-0.6b",
            "hints": {"accept_from_router": follow_hints},
        },
    }


def plan(args=None, streaming=STREAMING, mode=DisaggregationMode.AGGREGATED):
    return state_agent.plan_kvcr_state_agent(
        engine_args() if args is None else args, streaming, mode, "Qwen/Qwen3-0.6B", 32
    )


class RuntimeConfig:
    def __init__(self):
        self.kv_event_source_mode = None
        self.engine_specific = {}

    def set_engine_specific(self, key, value):
        self.engine_specific[key] = json.loads(value)


def test_no_plan_without_a_kvcr_store_publishing_inventory():
    assert plan({"kv_sharing_config": {"stores": [{"driver": "mooncake"}]}}) is None
    assert plan(engine_args(publish_inventory=False)) is None
    assert plan({}) is None


def test_plan_names_a_new_owner_its_topic_and_the_advertised_endpoints():
    first, second = plan(), plan()
    assert CACHE_OWNER_PATTERN.fullmatch(first.cache_owner_id)
    assert first.cache_owner_id != second.cache_owner_id  # one incarnation per process
    assert first.indexer_domain_id == second.indexer_domain_id  # same KV, same domain
    assert first.cache_owner_id.startswith(first.indexer_domain_id + "/")
    assert first.raw_topic == worker_raw_topic([first.cache_owner_id])
    # The wildcard bind is reached at the store's advertised host.
    assert first.raw_zmq_endpoint == "tcp://192.0.2.10:5557"
    assert first.control_endpoint == "tcp://192.0.2.10:47100"
    assert (first.worker_type, first.kv_block_size, first.follows_hints) == (
        "aggregated",
        32,
        True,
    )
    assert plan(mode=DisaggregationMode.PREFILL).worker_type == "prefill"


def test_the_domain_separates_weights_and_namespaces():
    base = plan().indexer_domain_id
    other_weights = engine_args()
    other_weights["kv_sharing_config"]["checkpoint_name"] = "other"
    other_namespace = engine_args()
    other_namespace["kv_sharing_config"]["stores"][0]["namespace"] = "tenant-b"
    assert plan(other_weights).indexer_domain_id != base
    assert plan(other_namespace).indexer_domain_id != base


@pytest.mark.parametrize(
    "args, streaming, mode, match",
    [
        (engine_args(), None, DisaggregationMode.AGGREGATED, "streaming KV events"),
        (
            {**engine_args(), "tensor_parallel_size": 2},
            STREAMING,
            DisaggregationMode.AGGREGATED,
            "single",
        ),
        (
            engine_args(control_base_port=0),
            STREAMING,
            DisaggregationMode.AGGREGATED,
            "control_base_port",
        ),
        (
            engine_args(advertise_host=""),
            STREAMING,
            DisaggregationMode.AGGREGATED,
            "advertise_host",
        ),
        (
            engine_args(advertise_host="127.0.0.1"),
            STREAMING,
            DisaggregationMode.AGGREGATED,
            "non-loopback",
        ),
        (
            engine_args(),
            {"endpoint": "ipc:///tmp/kv"},
            DisaggregationMode.AGGREGATED,
            "tcp://",
        ),
        (engine_args(), STREAMING, DisaggregationMode.ENCODE, "LLM worker"),
    ],
)
def test_inventory_that_cannot_attach_fails_at_startup(args, streaming, mode, match):
    with pytest.raises(ValueError, match=match):
        plan(args, streaming, mode)


def test_the_engine_publishes_on_the_plans_topic():
    args, attached = engine_args(), plan()
    state_agent.set_raw_topic(args, attached)
    events = args["kv_cache_config"]["kv_events_config"]
    assert (
        events["topic"] == attached.raw_topic and events["endpoint"] == "tcp://*:5557"
    )


def test_registration_routes_on_the_state_agent_and_advertises_kvcr_as_a_hint_source():
    config = RuntimeConfig()
    attached = plan()
    state_agent.apply_runtime_config(config, attached)
    assert config.kv_event_source_mode == "state_agent_v2"
    assert config.engine_specific == {
        KV_HINT_TRANSFER_WORKER_TYPE_RUNTIME_KEY: "aggregated",
        KV_HINT_TRANSFER_SOURCE_CONTROL_ENDPOINTS_RUNTIME_KEY: {
            "0": "tcp://192.0.2.10:47100"
        },
        KV_HINT_TRANSFER_CAPABILITY_KEY: True,
    }


def test_an_engine_that_ignores_hints_advertises_no_hint_source():
    config = RuntimeConfig()
    state_agent.apply_runtime_config(config, plan(engine_args(follow_hints=False)))
    assert config.kv_event_source_mode == "state_agent_v2"
    assert config.engine_specific == {}


def test_the_attachment_is_process_local_trtllm_residency():
    attached = plan()
    (descriptor,) = state_agent.attachment_descriptors(attached, "ns/trtllm/generate")
    assert descriptor["ingress_protocol"] == "trtllm_residency_v1"
    assert descriptor["process_local_inventory"] is True
    assert descriptor["global_dp_rank"] == 0
    assert descriptor["kv_state_endpoint"] == "ns/trtllm/generate"
    assert descriptor["raw_topic"] == attached.raw_topic
    assert descriptor["router_hint_source"] == {
        "source_control_endpoint": "tcp://192.0.2.10:47100",
        "worker_type": "aggregated",
    }


def test_kv_hints_reach_an_engine_that_takes_them():
    hint = {"protocol_version": "0.1", "actions": []}

    def takes_hints(inputs, kv_hints=None):
        pass

    def takes_kwargs(inputs, **kwargs):
        pass

    def older(inputs, sampling_params=None):
        pass

    assert state_agent.kv_hint_kwargs(takes_hints, {"kv_hint": hint}) == {
        "kv_hints": hint
    }
    assert state_agent.kv_hint_kwargs(takes_kwargs, {"kv_hint": hint}) == {
        "kv_hints": hint
    }
    assert state_agent.kv_hint_kwargs(older, {"kv_hint": hint}) == {}
    assert state_agent.kv_hint_kwargs(takes_hints, {}) == {}
    assert state_agent.kv_hint_kwargs(takes_hints, {"kv_hint": "not a hint"}) == {}


@pytest.mark.asyncio
async def test_lifecycle_attaches_once_and_withdraws(monkeypatch):
    created = []

    class Owner:
        def __init__(self, endpoint, worker_id, descriptors):
            self.args = (endpoint, worker_id, descriptors)
            self.started = self.closed = False
            created.append(self)

        async def start(self):
            self.started = True

        async def close(self):
            self.closed = True

    import dynamo.llm

    monkeypatch.setattr(dynamo.llm, "KvStateAttachmentOwner", Owner)
    endpoint = SimpleNamespace(connection_id=lambda: 7)
    lifecycle = state_agent.StateAgentLifecycle(plan())
    await lifecycle.start(endpoint, "ns/trtllm/generate")
    await lifecycle.close()
    await lifecycle.close()  # repeated close is harmless
    (owner,) = created
    assert owner.args[1] == 7 and owner.started and owner.closed
    assert owner.args[2][0]["ingress_protocol"] == "trtllm_residency_v1"

    idle = state_agent.StateAgentLifecycle(None)
    await idle.start(endpoint, "ns/trtllm/generate")
    await idle.close()
    assert len(created) == 1
