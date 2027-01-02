# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from dynamo.common.token_budget import TOKEN_BUDGET_RUNTIME_KEY, TokenBudget
from dynamo.sglang.capacity import (
    get_hicache_native_offloading_capacity,
    get_spec_decode_runtime_data,
    kv_event_block_size,
)

# SGLang may be absent or partially stubbed during marker-only collection.
# Keep import errors so the fixture still fails if a registration test runs.
_register_import_error = None
try:
    from dynamo.sglang import register as _register
except ImportError as exc:
    _register = None
    _register_import_error = exc

pytestmark = [
    pytest.mark.unit,
    pytest.mark.sglang,
    pytest.mark.core,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


@pytest.fixture
def register():
    """Provide registration code only to tests that require SGLang."""
    if _register_import_error is not None:
        raise _register_import_error
    return _register


@pytest.mark.parametrize(
    "parser, skip_tokenizer_init, has_engine, has_tokenizer, supports_gate, think_end_ids, expected",
    [
        ("kimi_k3", False, True, True, True, [163588, 39964, 163589], True),
        (None, False, True, True, True, [163588], False),
        ("kimi_k3", True, True, True, True, [163588], None),
        ("kimi_k3", False, False, True, True, [163588], None),
        ("kimi_k3", False, True, False, True, [163588], None),
        ("kimi_k3", False, True, True, False, [163588], None),
        ("kimi_k3", False, True, True, True, [], None),
    ],
)
def test_structural_tag_reasoning_policy_advertises_gate_availability(
    register,
    parser,
    skip_tokenizer_init,
    has_engine,
    has_tokenizer,
    supports_gate,
    think_end_ids,
    expected,
):
    async def async_generate(*, require_reasoning=False):
        pass

    async def legacy_async_generate(*, sampling_params=None):
        pass

    tokenizer = Mock()
    tokenizer.encode.return_value = think_end_ids
    engine = (
        SimpleNamespace(
            tokenizer_manager=SimpleNamespace(
                tokenizer=tokenizer if has_tokenizer else None
            ),
            async_generate=async_generate if supports_gate else legacy_async_generate,
        )
        if has_engine
        else None
    )
    server_args = SimpleNamespace(
        reasoning_parser=parser, skip_tokenizer_init=skip_tokenizer_init
    )
    runtime_config = register.ModelRuntimeConfig()

    register.publish_sglang_structural_tag_reasoning_policy(
        runtime_config, engine, server_args
    )

    key = register.TOOL_CALL_STRUCTURAL_TAG_REASONING_GATE_RUNTIME_KEY
    if expected is None:
        assert key not in runtime_config.runtime_data
    else:
        assert json.loads(runtime_config.runtime_data[key]) is expected


@pytest.mark.parametrize(
    "server_args, expected",
    [
        (SimpleNamespace(page_size=64), 64),
        (SimpleNamespace(page_size=64, dcp_size=1), 64),
        (SimpleNamespace(page_size=64, dcp_size=None), 64),
        (SimpleNamespace(page_size=64, dcp_size=8), 512),
    ],
)
def test_kv_event_block_size_accounts_for_dcp(server_args, expected):
    assert kv_event_block_size(server_args) == expected


def test_spec_decode_runtime_data_uses_speculative_num_steps():
    server_args = SimpleNamespace(
        speculative_num_steps="5",
        speculative_algorithm="EAGLE",
    )

    assert get_spec_decode_runtime_data(server_args) == {
        "nextn": 5,
        "method": "EAGLE",
        "source": "backend_config",
    }


@pytest.mark.parametrize(
    "speculative_num_steps",
    [None, 0, "bad"],
)
def test_spec_decode_runtime_data_ignores_invalid_nextn(speculative_num_steps):
    server_args = SimpleNamespace(
        speculative_num_steps=speculative_num_steps,
        speculative_algorithm="EAGLE",
    )

    assert get_spec_decode_runtime_data(server_args) is None


@pytest.mark.parametrize(
    "speculative_algorithm, expected",
    [
        ("EAGLE", True),
        ("EAGLE3", True),
        ("FROZEN_KV_MTP", True),
        ("DFLASH", False),
        ("NGRAM", False),
        ("STANDALONE", False),
        ("NONE", False),
        (None, False),
        (
            "some_unregistered_algo",
            False,
        ),  # from_string raises -> guarded to False, no crash
    ],
)
def test_eagle_enabled_for_speculative_algorithm(speculative_algorithm, expected):
    # enable_eagle must equal sglang's SpeculativeAlgorithm.is_eagle() -- the SAME predicate the
    # radix cache uses to bigram-key its KV events -- so the KV-router frontend's block-hash window
    # matches the worker's events. EAGLE3 + FROZEN_KV_MTP were previously omitted -> cache-blind.
    # (NEXTN/EAGLE are normalized to EAGLE/FROZEN_KV_MTP in ServerArgs before register sees them.)
    # NOTE: import lazily. register.py does `from sglang.srt.environ import envs`, which is absent in
    # the lint/collection env of the `pytest-marker-report` pre-commit hook (unlike the sglang-free
    # `capacity` module imported at top), so a module-level import breaks that hook's collection.
    from dynamo.sglang.register import _eagle_enabled_for

    assert _eagle_enabled_for(speculative_algorithm) is expected


@pytest.mark.parametrize(
    "allow_auto_truncate, validate_total_tokens, reserved_tokens, expected",
    [
        (
            False,
            True,
            4,
            TokenBudget(252, True, True),
        ),
        (
            True,
            True,
            0,
            TokenBudget(256, False, False),
        ),
        (
            False,
            False,
            0,
            TokenBudget(256, True, False),
        ),
    ],
)
@pytest.mark.parametrize(
    "request_limit",
    [
        # SGLang before sgl-project/sglang#53454 (through 0.5.23).
        {"context_len": 256},
        # SGLang with #53454: the scheduler's max_req_len, and no context_len.
        {"max_req_len": 256},
    ],
    ids=["context_len", "max_req_len"],
)
def test_token_budget_matches_sglang_policy(
    request_limit, allow_auto_truncate, validate_total_tokens, reserved_tokens, expected
):
    from dynamo.sglang.register import _get_token_budget

    engine = SimpleNamespace(
        tokenizer_manager=SimpleNamespace(
            **request_limit,
            validate_total_tokens=validate_total_tokens,
            num_reserved_tokens=reserved_tokens,
        )
    )
    server_args = SimpleNamespace(
        context_length=None,
        allow_auto_truncate=allow_auto_truncate,
    )

    assert _get_token_budget(engine, server_args) == expected


@pytest.mark.parametrize(
    "disaggregation_mode, runtime_supported, worker_flags, capability_expected, reasoning_gate_expected",
    [
        (None, True, {}, False, True),
        ("null", True, {}, False, True),
        ("prefill", False, {}, False, False),
        ("prefill", True, {}, True, True),
        ("decode", True, {}, True, True),
        *[
            pytest.param(
                mode,
                True,
                {"enable_multimodal": True, "frontend_decoding": True},
                False,
                True,
                id=f"frontend-decoded-media-{mode}",
            )
            for mode in ("null", "prefill", "decode")
        ],
        pytest.param(
            "prefill",
            True,
            {"enable_multimodal": True, "multimodal_worker": True},
            False,
            False,
            id="dedicated-multimodal-prefill",
        ),
        pytest.param(
            "decode",
            True,
            {"enable_multimodal": True, "multimodal_worker": True},
            False,
            False,
            id="dedicated-multimodal-decode",
        ),
        pytest.param(
            "encode",
            False,
            {"enable_multimodal": True, "multimodal_encode_worker": True},
            False,
            False,
            id="multimodal-encoder",
        ),
    ],
)
def test_runtime_config_publishes_supported_disagg_capabilities(
    register,
    monkeypatch,
    caplog,
    disaggregation_mode,
    runtime_supported,
    worker_flags,
    capability_expected,
    reasoning_gate_expected,
):
    server_args = SimpleNamespace(
        allow_auto_truncate=False,
        context_length=4096,
        disaggregation_mode=disaggregation_mode,
        max_prefill_tokens=None,
        page_size=16,
        reasoning_parser="kimi_k3",
        skip_tokenizer_init=False,
        speculative_algorithm="NONE",
        speculative_num_steps=None,
    )
    dynamo_args = register.DynamoConfig()
    dynamo_args.enable_local_indexer = False
    for name, value in worker_flags.items():
        setattr(dynamo_args, name, value)
    capacity = SimpleNamespace(
        max_num_seqs=None,
        max_num_batched_tokens=None,
        total_kv_blocks=None,
    )

    monkeypatch.setattr(register, "model_card_dp_rank_bounds", lambda _: (0, 1))
    monkeypatch.setattr(register, "get_sglang_worker_group_id", lambda _: None)
    monkeypatch.setattr(register, "apply_topology_config", lambda _: None)
    monkeypatch.setattr(
        register, "_get_bootstrap_info_for_config", lambda _: (None, None)
    )
    monkeypatch.setattr(register, "get_spec_decode_runtime_data", lambda _: None)
    monkeypatch.setattr(register, "_get_mooncake_runtime_data", lambda _: None)
    monkeypatch.setattr(register, "runtime_capacity", lambda *_: capacity)
    monkeypatch.setattr(
        register, "supports_disagg_prefill_cancel_anytime", lambda _: runtime_supported
    )
    monkeypatch.setattr(
        register,
        "supports_full_assistant_ebnf",
        lambda: True,
    )
    engine = None
    if runtime_supported:

        async def async_generate(*, require_reasoning=False):
            pass

        tokenizer = Mock()
        tokenizer.encode.return_value = [163588, 39964, 163589]
        engine = SimpleNamespace(
            async_generate=async_generate,
            tokenizer_manager=SimpleNamespace(
                tokenizer=tokenizer,
                context_len=4096,
                validate_total_tokens=True,
                num_reserved_tokens=0,
                rid_to_state={},
            ),
            _scheduler_init_result=SimpleNamespace(scheduler_infos=[{}]),
        )

    runtime_config = asyncio.run(
        register.get_runtime_config(engine, server_args, dynamo_args)
    )

    assert (
        TOKEN_BUDGET_RUNTIME_KEY in runtime_config.runtime_data
    ) is runtime_supported
    capability = register.DISAGG_PREFILL_CANCEL_ANYTIME_V1
    assert (capability in runtime_config.runtime_data) is capability_expected
    if capability_expected:
        assert json.loads(runtime_config.runtime_data[capability]) is True
    reasoning_gate = register.TOOL_CALL_STRUCTURAL_TAG_REASONING_GATE_RUNTIME_KEY
    assert (reasoning_gate in runtime_config.runtime_data) is reasoning_gate_expected
    if reasoning_gate in runtime_config.runtime_data:
        assert json.loads(runtime_config.runtime_data[reasoning_gate]) is True
    full_assistant = register.SGLANG_EBNF_FULL_ASSISTANT_CAPABILITY
    assert (full_assistant in runtime_config.runtime_data) is (
        not worker_flags.get("enable_multimodal", False)
    )
    assert "Failed to get runtime config" not in caplog.text


def test_hicache_publishes_native_offloading_capacity():
    server_args = SimpleNamespace(hicache_write_policy="write_back")
    assert get_hicache_native_offloading_capacity(
        server_args,
        {"max_total_num_tokens": 100, "hicache_host_total_tokens": 300},
    ) == {"total_tokens": 300}


@pytest.mark.parametrize(
    "value", [None, False, 0, 0.5, -1, "300", float("inf"), float("nan")]
)
def test_hicache_native_offloading_capacity_ignores_invalid_values(value):
    server_args = SimpleNamespace(hicache_write_policy="write_back")
    assert (
        get_hicache_native_offloading_capacity(
            server_args,
            {"max_total_num_tokens": 100, "hicache_host_total_tokens": value},
        )
        is None
    )


def test_hicache_derives_ratio_based_capacity():
    assert get_hicache_native_offloading_capacity(
        SimpleNamespace(
            enable_hierarchical_cache=True,
            hicache_size=0,
            hicache_write_policy="write_back",
            hicache_ratio=3.0,
            page_size=16,
        ),
        {"max_total_num_tokens": 100},
    ) == {"total_tokens": 304}


@pytest.mark.parametrize(
    "policy, expected",
    [
        ("write_back", 300),
        ("write_through", 200),
        ("write_through_selective", None),
    ],
)
def test_hicache_capacity_accounts_for_write_policy(policy, expected):
    result = get_hicache_native_offloading_capacity(
        SimpleNamespace(hicache_write_policy=policy),
        {"max_total_num_tokens": 100, "hicache_host_total_tokens": 300},
    )

    assert (result or {}).get("total_tokens") == expected


def test_hicache_write_through_ignores_fully_overlapped_host_pool():
    assert (
        get_hicache_native_offloading_capacity(
            SimpleNamespace(hicache_write_policy="write_through"),
            {"max_total_num_tokens": 300, "hicache_host_total_tokens": 100},
        )
        is None
    )


@pytest.mark.asyncio
async def test_hicache_publish_failure_preserves_core_capacity(
    register, monkeypatch, caplog
):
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
    dynamo_args.enable_local_indexer = False
    scheduler_info = {
        "hicache_host_total_tokens": 300,
        "max_total_num_tokens": 1024,
    }
    engine = SimpleNamespace(
        _scheduler_init_result=SimpleNamespace(scheduler_infos=[scheduler_info]),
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

    original_set = register.ModelRuntimeConfig.set_engine_specific

    def fail_hicache_publish(self, key, value):
        if key == register.NATIVE_OFFLOADING_CAPACITY_RUNTIME_KEY:
            raise RuntimeError("publish failed")
        return original_set(self, key, value)

    monkeypatch.setattr(
        register.ModelRuntimeConfig, "set_engine_specific", fail_hicache_publish
    )

    runtime_config = await register.get_runtime_config(engine, server_args, dynamo_args)

    assert runtime_config.total_kv_blocks == 64
    assert runtime_config.max_num_batched_tokens == 1024
    assert json.loads(runtime_config.runtime_data[TOKEN_BUDGET_RUNTIME_KEY]) == {
        "combined_limit": 4092,
        "reject_prompt_overflow": True,
        "reject_total_overflow": True,
    }
    assert (
        "Failed to attach native offloading capacity from SGLang HiCache" in caplog.text
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "child_index, worker_id, expected",
    [
        (None, None, None),  # not a gateway child
        ("0", "10", None),  # child 0 relays the engine's FPM, re-stamped with its id
        ("1", "12", False),  # sibling with its own id (etcd / file discovery)
        ("1", "11", None),  # sibling sharing child 0's id (Kubernetes discovery)
    ],
)
async def test_fpm_publisher_flag_only_on_siblings_with_their_own_id(
    register, monkeypatch, child_index, worker_id, expected
):
    from dynamo.common.forward_pass_metrics import FPM_PUBLISHER_KEY

    if child_index is None:
        monkeypatch.delenv("DYN_SGLANG_GATEWAY_PARENT_PID", raising=False)
        monkeypatch.delenv("DYN_SGLANG_GATEWAY_CHILD_INDEX", raising=False)
    else:
        monkeypatch.setenv("DYN_SGLANG_GATEWAY_PARENT_PID", "4242")
        monkeypatch.setenv("DYN_SGLANG_GATEWAY_CHILD_INDEX", child_index)
    server_args = SimpleNamespace(
        allow_auto_truncate=False,
        context_length=4096,
        disaggregation_mode=None,
        enable_forward_pass_metrics=True,
        # The leader stamps the schedulers' FPM; with Kubernetes discovery every
        # process of the pod shares this id.
        forward_pass_metrics_worker_id="11",
        hicache_write_policy="write_back",
        max_prefill_tokens=None,
        page_size=16,
        speculative_algorithm="NONE",
        speculative_num_steps=None,
    )
    dynamo_args = register.DynamoConfig()
    dynamo_args.enable_local_indexer = False
    engine = SimpleNamespace(
        _scheduler_init_result=SimpleNamespace(
            scheduler_infos=[{"max_total_num_tokens": 1024}]
        ),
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
    monkeypatch.setattr(register, "effective_gateway_workers", lambda *_: 4)
    monkeypatch.setattr(
        register, "_get_bootstrap_info_for_config", lambda _: (None, None)
    )
    monkeypatch.setattr(register, "_get_mooncake_runtime_data", lambda _: None)
    monkeypatch.setattr(register, "runtime_capacity", lambda *_: capacity)

    runtime_config = await register.get_runtime_config(
        engine, server_args, dynamo_args, worker_id=worker_id
    )

    flag = runtime_config.runtime_data.get(FPM_PUBLISHER_KEY)
    assert (None if flag is None else json.loads(flag)) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("gateway_child, expected", [(True, "12"), (False, None)])
async def test_registration_passes_endpoint_id_only_in_gateway_children(
    register, monkeypatch, gateway_child, expected
):
    class StopRegistration(Exception):
        pass

    get_runtime_config = AsyncMock(side_effect=StopRegistration)
    monkeypatch.setattr(register, "get_runtime_config", get_runtime_config)
    monkeypatch.setattr(register, "is_gateway_child", lambda: gateway_child)

    with pytest.raises(StopRegistration):
        await register._register_model_with_runtime_config(
            engine=SimpleNamespace(),
            endpoint=SimpleNamespace(connection_id=lambda: 12),
            server_args=SimpleNamespace(),
            dynamo_args=SimpleNamespace(),
            worker_type=register.WorkerType.Aggregated,
        )

    assert get_runtime_config.await_args.kwargs["worker_id"] == expected


# Expected values follow SGLang MooncakeStore's `config_prefix`: backend tag (when
# not None) then served model name with "/" -> "-", joined with "_".
@pytest.mark.parametrize(
    "extra_config, served_model_name, expected",
    [
        ({}, "Qwen/Qwen3-0.6B", "Qwen-Qwen3-0.6B"),
        ({"extra_backend_tag": "t"}, "Qwen/Qwen3-0.6B", "t_Qwen-Qwen3-0.6B"),
        ({"extra_backend_tag": ""}, "Qwen/Qwen3-0.6B", "_Qwen-Qwen3-0.6B"),
        ({"extra_backend_tag": 7}, "Qwen/Qwen3-0.6B", "7_Qwen-Qwen3-0.6B"),
        ({}, "my-model", "my-model"),
        ({"extra_backend_tag": "t"}, None, "t"),
        ({}, None, None),
    ],
)
def test_mooncake_runtime_data_publishes_sglang_key_prefix(
    register, monkeypatch, extra_config, served_model_name, expected
):
    monkeypatch.setattr(register, "sglang_uses_mla_backend", lambda _: False)
    server_args = SimpleNamespace(
        hicache_storage_backend="mooncake",
        hicache_storage_backend_extra_config=json.dumps(extra_config),
        served_model_name=served_model_name,
        page_size=64,
        tp_size=1,
        pp_size=1,
        speculative_algorithm=None,
    )

    runtime_data = register._get_mooncake_runtime_data(server_args)

    assert runtime_data["key_prefix"] == expected


@pytest.mark.parametrize(
    "extra_config, expected",
    [
        ({}, 256),
        ({"prefetch_threshold": 1024}, 1024),
        # SGLang never loads less than one page.
        ({"prefetch_threshold": 0}, 64),
    ],
)
def test_mooncake_runtime_data_publishes_prefetch_threshold(
    register, monkeypatch, extra_config, expected
):
    monkeypatch.setattr(register, "sglang_uses_mla_backend", lambda _: False)
    server_args = SimpleNamespace(
        hicache_storage_backend="mooncake",
        hicache_storage_backend_extra_config=json.dumps(extra_config),
        served_model_name="model",
        page_size=64,
        tp_size=1,
        pp_size=1,
        speculative_algorithm=None,
    )

    runtime_data = register._get_mooncake_runtime_data(server_args)

    assert runtime_data["prefetch_threshold"] == expected


def test_mooncake_runtime_data_names_keys_by_attention_tp_rank(register, monkeypatch):
    monkeypatch.setattr(register, "sglang_uses_mla_backend", lambda _: False)
    server_args = SimpleNamespace(
        hicache_storage_backend="mooncake",
        hicache_storage_backend_extra_config=None,
        served_model_name="model",
        page_size=64,
        tp_size=8,
        attn_dp_size=4,
        pp_size=1,
        speculative_algorithm=None,
    )

    runtime_data = register._get_mooncake_runtime_data(server_args)

    assert runtime_data["tp_size"] == 2


@pytest.mark.parametrize(
    "filename, content",
    [
        ("extra.json", '{"extra_backend_tag": "équipe"}'),
        ("extra.toml", 'extra_backend_tag = "équipe"\n'),
        ("extra.yaml", "extra_backend_tag: équipe\n"),
        ("extra.yml", "extra_backend_tag: équipe\n"),
    ],
)
def test_mooncake_key_prefix_reads_at_file_extra_config(
    register, monkeypatch, tmp_path, filename, content
):
    """Preserve UTF-8 cache tags even when text reads default to ASCII."""

    def open_with_ascii_default(path, mode="r", **kwargs):
        if "b" not in mode:
            kwargs.setdefault("encoding", "ascii")
        return open(path, mode, **kwargs)

    config_path = tmp_path / filename
    config_path.write_bytes(content.encode("utf-8"))
    monkeypatch.setattr(register, "open", open_with_ascii_default, raising=False)
    monkeypatch.setattr(register, "sglang_uses_mla_backend", lambda _: False)
    server_args = SimpleNamespace(
        hicache_storage_backend="mooncake",
        hicache_storage_backend_extra_config=f"@{config_path}",
        served_model_name="Qwen/Qwen3-0.6B",
        page_size=64,
        tp_size=1,
        pp_size=1,
        speculative_algorithm=None,
    )

    runtime_data = register._get_mooncake_runtime_data(server_args)

    assert runtime_data["extra_backend_tag"] == "équipe"
    assert runtime_data["key_prefix"] == "équipe_Qwen-Qwen3-0.6B"


@pytest.mark.parametrize("filename", ["missing.json", "extra.ini"])
def test_unreadable_at_file_extra_config_is_ignored(register, tmp_path, filename):
    path = tmp_path / filename
    if filename.endswith(".ini"):
        path.write_text("extra_backend_tag = t\n")

    assert register._parse_hicache_storage_extra_config(f"@{path}") == {}


@pytest.mark.parametrize(
    "extra_config, file_tenant, env_tenant, expected",
    [
        (
            {"master_server_address": "master", "tenant_id": " tenant-a "},
            "file",
            "env",
            "tenant-a",
        ),
        ({"tenant_id": "unused"}, "file", "env", "file"),
        (
            {"master_server_address": "master", "tenant_id": None},
            "file",
            "env",
            "default",
        ),
        ({}, None, "  ", "default"),
    ],
)
def test_mooncake_runtime_data_publishes_effective_tenant(
    register, monkeypatch, tmp_path, extra_config, file_tenant, env_tenant, expected
):
    monkeypatch.setattr(register, "envs", SimpleNamespace(MOONCAKE_TENANT_ID=object()))
    monkeypatch.setattr(register, "sglang_uses_mla_backend", lambda _: False)
    monkeypatch.delenv("SGLANG_HICACHE_MOONCAKE_CONFIG_PATH", raising=False)
    monkeypatch.delenv("MOONCAKE_TENANT_ID", raising=False)
    if file_tenant is not None:
        config_path = tmp_path / "mooncake.json"
        config_path.write_text(json.dumps({"tenant_id": file_tenant}))
        monkeypatch.setenv("SGLANG_HICACHE_MOONCAKE_CONFIG_PATH", str(config_path))
    if env_tenant is not None:
        monkeypatch.setenv("MOONCAKE_TENANT_ID", env_tenant)
    args = SimpleNamespace(
        hicache_storage_backend="mooncake",
        hicache_storage_backend_extra_config=json.dumps(extra_config),
        served_model_name="model",
        page_size=4,
    )
    assert register._get_mooncake_runtime_data(args)["tenant_id"] == expected


def test_mooncake_tenant_stays_default_without_upstream_support(register, monkeypatch):
    monkeypatch.setattr(register, "envs", SimpleNamespace())
    monkeypatch.setenv("MOONCAKE_TENANT_ID", "tenant-a")
    assert (
        register._mooncake_tenant_id(
            {"master_server_address": "master", "tenant_id": "tenant-a"}
        )
        == "default"
    )


def test_mooncake_runtime_data_describes_the_direct_linker(register):
    linker = SimpleNamespace(
        enable_unified_cache_external_linker=True,
        unified_cache_external_linker_backend="mooncake",
        hicache_storage_backend=None,
        hicache_storage_backend_extra_config=None,
        model_path="Org/Model",
        served_model_name="served",
        page_size=256,
        tp_size=4,
    )
    data = register._get_mooncake_runtime_data(linker)
    assert data["key_layout"] == "linker"
    # The linker names keys after model_path, HiCache after served_model_name.
    assert data["key_prefix"] == "Org-Model"
    assert data["page_size"] == 256
    assert data["prefetch_threshold"] is None

    # The linker's own config flag wins over the deprecated HiCache extra config.
    linker_with_config = SimpleNamespace(
        enable_unified_cache_external_linker=True,
        unified_cache_external_linker_backend="mooncake",
        unified_cache_external_linker_config={
            "master_server_address": "new",
            "extra_backend_tag": "linker-tag",
        },
        hicache_storage_backend=None,
        hicache_storage_backend_extra_config='{"extra_backend_tag": "old-tag"}',
        model_path="Org/Model",
        served_model_name="served",
    )
    data = register._get_mooncake_runtime_data(linker_with_config)
    assert data["extra_backend_tag"] == "linker-tag"
    assert data["key_prefix"] == "linker-tag_Org-Model"

    # Without the new flag the linker still reads the deprecated extra config.
    legacy_linker = SimpleNamespace(
        enable_unified_cache_external_linker=True,
        unified_cache_external_linker_backend="mooncake",
        unified_cache_external_linker_config=None,
        hicache_storage_backend=None,
        hicache_storage_backend_extra_config='{"extra_backend_tag": "old-tag"}',
        model_path="Org/Model",
        served_model_name="served",
    )
    data = register._get_mooncake_runtime_data(legacy_linker)
    assert data["extra_backend_tag"] == "old-tag"

    hicache = SimpleNamespace(
        hicache_storage_backend="mooncake",
        hicache_storage_backend_extra_config=None,
        model_path="Org/Model",
        served_model_name="served",
    )
    data = register._get_mooncake_runtime_data(hicache)
    assert data["key_layout"] == "hicache"
    assert data["key_prefix"] == "served"

    neither = SimpleNamespace(hicache_storage_backend=None)
    assert register._get_mooncake_runtime_data(neither) is None
