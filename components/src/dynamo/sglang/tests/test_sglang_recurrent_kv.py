# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recurrent checkpoint events for hybrid models: layout, config and publisher wiring."""

import json
from types import SimpleNamespace

import pytest

import dynamo.sglang._compat as sglang_compat
import dynamo.sglang.publisher as publisher_mod
import dynamo.sglang.recurrent_kv as recurrent_kv
from dynamo.sglang.publisher import DynamoSglangPublisher
from dynamo.sglang.recurrent_kv import (
    MAMBA_GROUP_IDX,
    RECURRENT_KV_EVENTS_ENV,
    recurrent_kv_events_enabled,
    sglang_recurrent_kv_layout,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.sglang,
    pytest.mark.gpu_0,
    pytest.mark.profiled_vram_gib(0),
    pytest.mark.pre_merge,
]

HYBRID_ARCH = "Qwen3_5ForConditionalGeneration"
ZMQ_CONFIG = '{"publisher": "zmq", "endpoint": "tcp://*:5557", "format": "dynamo"}'


def _server_args(**overrides):
    args = dict(
        kv_events_config=ZMQ_CONFIG,
        page_size=64,
        dcp_size=1,
        disable_radix_cache=False,
    )
    args.update(overrides)
    return SimpleNamespace(**args)


@pytest.fixture
def hybrid_model(monkeypatch):
    """A Qwen3.5-like model as SGLang's model config would describe it."""
    hf_config = SimpleNamespace(architectures=[HYBRID_ARCH])
    model_config = SimpleNamespace(
        hf_config=hf_config,
        hf_text_config=hf_config,
        linear_attn_registry_result=None,
    )
    monkeypatch.setattr(recurrent_kv, "_model_config", lambda server_args: model_config)
    monkeypatch.setattr(
        recurrent_kv, "sglang_mamba_radix_cache_archs", lambda: frozenset({HYBRID_ARCH})
    )
    monkeypatch.setattr(
        recurrent_kv, "sglang_supports_recurrent_checkpoint_events", lambda: True
    )
    return model_config


def test_opt_in_is_read_from_the_environment(monkeypatch):
    monkeypatch.delenv(RECURRENT_KV_EVENTS_ENV, raising=False)
    assert not recurrent_kv_events_enabled()
    monkeypatch.setenv(RECURRENT_KV_EVENTS_ENV, "1")
    assert recurrent_kv_events_enabled()


def test_layout_is_none_unless_enabled(hybrid_model):
    assert sglang_recurrent_kv_layout(_server_args()) is None
    assert sglang_recurrent_kv_layout(_server_args(), enabled=False) is None


def test_layout_is_the_recurrent_group_list_vllm_publishes(hybrid_model):
    layout = sglang_recurrent_kv_layout(_server_args(), enabled=True)

    assert layout is not None
    assert layout.recurrent_groups == [MAMBA_GROUP_IDX]
    assert layout.runtime_metadata() == {"recurrent_groups": [1]}


@pytest.mark.parametrize("page_size,dcp_size", [(16, 1), (64, 1), (32, 2), (128, 1)])
def test_layout_needs_no_particular_page_size(hybrid_model, page_size, dcp_size):
    # SGLang keeps states on lcm(Mamba chunk, page) boundaries and the router
    # credits the checkpoint hashes the worker publishes, so a page below the
    # chunk is fine.
    layout = sglang_recurrent_kv_layout(
        _server_args(page_size=page_size, dcp_size=dcp_size), enabled=True
    )

    assert layout is not None
    assert layout.runtime_metadata() == {"recurrent_groups": [1]}


def test_layout_leaves_a_dense_model_alone(hybrid_model, caplog):
    hybrid_model.hf_config.architectures = ["Qwen3ForCausalLM"]

    assert sglang_recurrent_kv_layout(_server_args(), enabled=True) is None


def test_dense_model_is_left_alone_without_kv_events_or_sglang_support(
    hybrid_model, monkeypatch
):
    hybrid_model.hf_config.architectures = ["Qwen3ForCausalLM"]
    monkeypatch.setattr(
        recurrent_kv, "sglang_supports_recurrent_checkpoint_events", lambda: False
    )

    assert (
        sglang_recurrent_kv_layout(_server_args(kv_events_config=None), enabled=True)
        is None
    )


def test_layout_accepts_hf_layer_types_for_unlisted_architectures(hybrid_model):
    hybrid_model.hf_config.architectures = ["SomeNewHybridForCausalLM"]
    hybrid_model.hf_config.layer_types = ["linear_attention", "full_attention"]

    assert sglang_recurrent_kv_layout(_server_args(), enabled=True) is not None


def test_layout_honors_a_resolved_mamba_cache_for_unlisted_architectures(hybrid_model):
    hybrid_model.hf_config.architectures = ["InklingForConditionalGeneration"]

    layout = sglang_recurrent_kv_layout(
        _server_args(uses_mamba_radix_cache=True), enabled=True
    )

    assert layout is not None
    assert layout.recurrent_groups == [MAMBA_GROUP_IDX]


@pytest.mark.parametrize("uses_mamba", [False, True])
def test_layout_checks_the_registered_cache_type(hybrid_model, uses_mamba):
    hybrid_model.hf_config.architectures = ["CustomForCausalLM"]
    hybrid_model.linear_attn_registry_result = (
        SimpleNamespace(uses_mamba_radix_cache=uses_mamba),
        object(),
    )

    layout = sglang_recurrent_kv_layout(_server_args(), enabled=True)

    assert (layout is not None) is uses_mamba


def test_layout_rejects_disabled_radix_cache(hybrid_model):
    with pytest.raises(ValueError, match="radix cache"):
        sglang_recurrent_kv_layout(_server_args(disable_radix_cache=True), enabled=True)


@pytest.mark.parametrize("config", [None, "", '{"publisher": "null"}'])
def test_hybrid_layout_requires_a_publishing_kv_events_config(hybrid_model, config):
    with pytest.raises(ValueError, match="kv-events-config"):
        sglang_recurrent_kv_layout(_server_args(kv_events_config=config), enabled=True)


def test_hybrid_layout_requires_an_sglang_that_publishes_checkpoints(
    hybrid_model, monkeypatch
):
    monkeypatch.setattr(
        recurrent_kv, "sglang_supports_recurrent_checkpoint_events", lambda: False
    )

    with pytest.raises(ValueError, match="sgl-project/sglang#51647"):
        sglang_recurrent_kv_layout(_server_args(), enabled=True)


def test_kv_events_config_gains_the_publish_flag_when_opted_in(monkeypatch):
    monkeypatch.setattr(
        sglang_compat, "sglang_supports_recurrent_checkpoint_events", lambda: True
    )

    result = sglang_compat.kv_events_config_with_recurrent_checkpoints(
        ZMQ_CONFIG, enabled=True
    )

    assert json.loads(result)["publish_recurrent_checkpoints"] is True
    assert json.loads(result)["format"] == "dynamo"


def test_kv_events_config_is_untouched_without_opt_in_or_publisher(monkeypatch):
    monkeypatch.setattr(
        sglang_compat, "sglang_supports_recurrent_checkpoint_events", lambda: True
    )

    assert (
        sglang_compat.kv_events_config_with_recurrent_checkpoints(
            ZMQ_CONFIG, enabled=False
        )
        == ZMQ_CONFIG
    )
    null_config = '{"publisher": "null"}'
    assert (
        sglang_compat.kv_events_config_with_recurrent_checkpoints(
            null_config, enabled=True
        )
        == null_config
    )
    assert (
        sglang_compat.kv_events_config_with_recurrent_checkpoints(None, enabled=True)
        is None
    )


def test_kv_events_config_is_untouched_on_an_old_sglang(monkeypatch):
    # An SGLang without the field would reject it; the publisher then fails a
    # hybrid model with a message and lets a dense model run.
    monkeypatch.setattr(
        sglang_compat, "sglang_supports_recurrent_checkpoint_events", lambda: False
    )

    assert (
        sglang_compat.kv_events_config_with_recurrent_checkpoints(
            ZMQ_CONFIG, enabled=True
        )
        == ZMQ_CONFIG
    )


def _publisher(
    monkeypatch,
    calls,
    *,
    enable_local_indexer=True,
    inventory=False,
    kv_config=ZMQ_CONFIG,
):
    class FakeKvEventPublisher:
        def __init__(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setattr(publisher_mod, "KvEventPublisher", FakeKvEventPublisher)
    monkeypatch.setattr(publisher_mod, "get_local_ip_auto", lambda: "127.0.0.1")
    monkeypatch.setattr(
        publisher_mod,
        "ZmqEventPublisher",
        SimpleNamespace(
            offset_endpoint_port=staticmethod(
                lambda base_ep, dp_rank: f"tcp://*:{5557 + dp_rank}"
            )
        ),
    )
    monkeypatch.setattr(
        publisher_mod,
        "format_zmq_endpoint",
        lambda endpoint, ip_address: endpoint.replace("*", ip_address),
    )
    monkeypatch.setattr(publisher_mod, "sglang_has_wide_mm_pad_values", lambda: False)
    monkeypatch.setattr(
        publisher_mod, "inventory_sources", lambda engine: ["kvcr"] if inventory else []
    )
    # A non-leader DP-attention node owns one local rank and opens no metrics
    # sockets, so the publisher needs no live engine (as in test_sglang_publisher).
    server_args = SimpleNamespace(
        kv_events_config=kv_config,
        page_size=16,
        dcp_size=1,
        dp_size=2,
        enable_dp_attention=True,
        nnodes=2,
        node_rank=1,
        disable_radix_cache=False,
    )
    config = SimpleNamespace(
        server_args=server_args,
        dynamo_args=SimpleNamespace(
            enable_local_indexer=enable_local_indexer,
            kv_state_endpoint=None,
            use_kv_events=kv_config is not None
            and json.loads(kv_config)["publisher"] != "null",
            recurrent_kv_layout=None,
        ),
    )
    return DynamoSglangPublisher(
        engine=SimpleNamespace(),
        config=config,
        generate_endpoint=SimpleNamespace(),
        component_gauges=SimpleNamespace(),
        kv_worker_id=1234,
    )


@pytest.mark.parametrize("kv_config", [None, '{"publisher": "null"}'])
def test_opted_in_hybrid_requires_events_even_when_setup_skips_kv_init(
    hybrid_model, monkeypatch, kv_config
):
    monkeypatch.setenv(RECURRENT_KV_EVENTS_ENV, "1")

    with pytest.raises(ValueError, match="kv-events-config"):
        _publisher(monkeypatch, [], kv_config=kv_config)


def test_dense_worker_can_start_without_events_when_opted_in(hybrid_model, monkeypatch):
    monkeypatch.setenv(RECURRENT_KV_EVENTS_ENV, "1")
    hybrid_model.hf_config.architectures = ["Qwen3ForCausalLM"]

    publisher = _publisher(monkeypatch, [], kv_config=None)

    assert publisher.dynamo_args.recurrent_kv_layout is None


def test_init_kv_event_publish_passes_the_recurrent_groups_and_records_the_layout(
    hybrid_model, monkeypatch
):
    monkeypatch.setenv(RECURRENT_KV_EVENTS_ENV, "1")
    calls = []
    publisher = _publisher(monkeypatch, calls)

    publishers = publisher.init_kv_event_publish()

    assert len(publishers) == 1
    assert calls[0]["recurrent_groups"] == [MAMBA_GROUP_IDX]
    assert "recurrent_alignment_blocks" not in calls[0]
    assert calls[0]["kv_block_size"] == 16
    assert publisher.dynamo_args.recurrent_kv_layout == {"recurrent_groups": [1]}


def test_init_kv_event_publish_stays_dense_without_opt_in(hybrid_model, monkeypatch):
    monkeypatch.delenv(RECURRENT_KV_EVENTS_ENV, raising=False)
    calls = []
    publisher = _publisher(monkeypatch, calls)

    publisher.init_kv_event_publish()

    assert calls[0]["recurrent_groups"] is None
    assert publisher.dynamo_args.recurrent_kv_layout is None


def test_init_kv_event_publish_leaves_a_dense_model_alone(hybrid_model, monkeypatch):
    monkeypatch.setenv(RECURRENT_KV_EVENTS_ENV, "1")
    hybrid_model.hf_config.architectures = ["Qwen3ForCausalLM"]
    calls = []
    publisher = _publisher(monkeypatch, calls)

    publisher.init_kv_event_publish()

    assert calls[0]["recurrent_groups"] is None
    assert publisher.dynamo_args.recurrent_kv_layout is None


def test_init_kv_event_publish_needs_the_local_indexer(hybrid_model, monkeypatch):
    monkeypatch.setenv(RECURRENT_KV_EVENTS_ENV, "1")
    publisher = _publisher(monkeypatch, [], enable_local_indexer=False)

    with pytest.raises(ValueError, match="local indexer"):
        publisher.init_kv_event_publish()


def test_init_kv_event_publish_rejects_the_state_agent_source(
    hybrid_model, monkeypatch
):
    monkeypatch.setenv(RECURRENT_KV_EVENTS_ENV, "1")
    publisher = _publisher(monkeypatch, [], inventory=True)

    with pytest.raises(ValueError, match="state-agent"):
        publisher.init_kv_event_publish()


def _registration_inputs(register, monkeypatch, layout):
    server_args = SimpleNamespace(
        allow_auto_truncate=False,
        context_length=4096,
        disaggregation_mode=None,
        hicache_write_policy="write_back",
        max_prefill_tokens=None,
        page_size=16,
        speculative_algorithm="NONE",
        speculative_num_steps=None,
    )
    dynamo_args = register.DynamoConfig()
    dynamo_args.enable_local_indexer = True
    dynamo_args.use_kv_events = True
    dynamo_args.recurrent_kv_layout = layout
    engine = SimpleNamespace(
        _scheduler_init_result=SimpleNamespace(scheduler_infos=[{}]),
        tokenizer_manager=SimpleNamespace(
            context_len=4096,
            validate_total_tokens=True,
            num_reserved_tokens=4,
        ),
    )
    capacity = SimpleNamespace(
        max_num_seqs=None,
        max_num_batched_tokens=1024,
        total_kv_blocks=64,
    )
    monkeypatch.setattr(register, "model_card_dp_rank_bounds", lambda _: (0, 1))
    monkeypatch.setattr(register, "get_sglang_worker_group_id", lambda _: None)
    monkeypatch.setattr(
        register, "_get_bootstrap_info_for_config", lambda _: (None, None)
    )
    monkeypatch.setattr(register, "_get_mooncake_runtime_data", lambda _: None)
    monkeypatch.setattr(register, "runtime_capacity", lambda *_: capacity)
    return engine, server_args, dynamo_args


@pytest.mark.asyncio
async def test_registration_advertises_the_recorded_layout(monkeypatch):
    from dynamo.sglang import register

    engine, server_args, dynamo_args = _registration_inputs(
        register, monkeypatch, {"recurrent_groups": [1]}
    )

    runtime_config = await register.get_runtime_config(engine, server_args, dynamo_args)

    assert json.loads(runtime_config.runtime_data["kv_cache_group_layout_v1"]) == {
        "recurrent_groups": [1]
    }


@pytest.mark.asyncio
async def test_registration_advertises_nothing_for_a_dense_worker(monkeypatch):
    from dynamo.sglang import register

    engine, server_args, dynamo_args = _registration_inputs(register, monkeypatch, None)

    runtime_config = await register.get_runtime_config(engine, server_args, dynamo_args)

    assert "kv_cache_group_layout_v1" not in runtime_config.runtime_data
