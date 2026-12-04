# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import sys
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from dynamo.vllm.mooncake_store import (
    STORE_WORKER_MODULES,
    VLLM_MOONCAKE_STORE_RUNTIME_KEY,
    get_mooncake_store_runtime_data,
    publish_vllm_mooncake_store_config,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


def _vllm_config(
    kv_transfer_config,
    *,
    model="Qwen/Qwen3-0.6B",
    block_size=16,
    hash_algo="sha256",
    tp_size=2,
    pp_size=1,
    pcp_size=1,
    dcp_size=1,
    use_mla=False,
    num_kv_heads=8,
    use_eagle=False,
    num_hash_lookahead_tokens=0,
    kv_cache_layout=None,
):
    return SimpleNamespace(
        kv_transfer_config=kv_transfer_config,
        model_config=SimpleNamespace(
            model=model,
            use_mla=use_mla,
            get_total_num_kv_heads=lambda: num_kv_heads,
            get_num_kv_heads=lambda parallel_config: (
                1
                if use_mla
                else max(1, num_kv_heads // parallel_config.tensor_parallel_size)
            ),
        ),
        cache_config=SimpleNamespace(
            block_size=block_size,
            prefix_caching_hash_algo=hash_algo,
            kv_cache_layout=kv_cache_layout,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp_size,
            pipeline_parallel_size=pp_size,
            prefill_context_parallel_size=pcp_size,
            decode_context_parallel_size=dcp_size,
        ),
        speculative_config=(
            SimpleNamespace(use_eagle_block_drop=lambda: use_eagle)
            if use_eagle
            else None
        ),
        num_hash_lookahead_tokens=num_hash_lookahead_tokens,
    )


def _mooncake(**extra_config):
    return SimpleNamespace(
        kv_connector="MooncakeStoreConnector",
        kv_role="kv_both",
        kv_connector_extra_config=extra_config,
    )


def _engine_client(kv_cache_groups):
    return SimpleNamespace(
        engine_core=SimpleNamespace(
            call_utility_async=AsyncMock(return_value=kv_cache_groups)
        )
    )


def _install_fake_store_worker(
    monkeypatch, module_path=STORE_WORKER_MODULES[0], **attrs
):
    for name in list(sys.modules):
        if name == "vllm" or name.startswith("vllm."):
            monkeypatch.delitem(sys.modules, name)
    parent = None
    parts = module_path.split(".")
    for idx in range(len(parts)):
        mod = types.ModuleType(".".join(parts[: idx + 1]))
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
        if parent is not None:
            setattr(parent, parts[idx], mod)
        parent = mod
    attrs.setdefault(
        "resolve_store_tp_size", lambda extra_config: extra_config.get("store_tp_size")
    )
    for name, value in attrs.items():
        setattr(parent, name, value)


async def test_direct_mooncake_store_connector_derives_rank_local_metadata(
    monkeypatch, tmp_path
):
    cfg_file = tmp_path / "mooncake.json"
    cfg_file.write_text(json.dumps({"tenant_id": "tenant-alpha"}), encoding="utf-8")
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(cfg_file))
    monkeypatch.setenv("DYN_MOONCAKE_KV_EVENTS_ENDPOINT", "tcp://127.0.0.1:5557")
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)

    vllm_cfg = _vllm_config(
        _mooncake(cache_prefix="prod"), tp_size=4, num_kv_heads=2, use_eagle=True
    )
    engine_client = _engine_client([{"group_idx": 0, "kind": "full_attention"}])

    runtime_config = SimpleNamespace(set_engine_specific=Mock())
    data = await publish_vllm_mooncake_store_config(
        runtime_config, engine_client, vllm_cfg, block_size=32
    )

    assert data == {
        "model_name": "Qwen3-0.6B",
        "block_size": 32,
        "hash_algo": "sha256",
        "none_hash_seed": None,
        "tenant_id": "tenant-alpha",
        "tp_size": 4,
        "pp_size": 1,
        "pcp_size": 1,
        "dcp_size": 1,
        "is_mla_model": False,
        "tp_replication_factor": 2,
        "group_ids": [0],
        "cache_prefix": "prod",
        "store_namespace": "",
        "key_layout": "rank_local",
        "store_shard_count": None,
        "kv_events_endpoint": "tcp://127.0.0.1:5557",
        "enable_lookup": True,
        "use_eagle": True,
        "num_hash_lookahead_tokens": 0,
    }
    engine_client.engine_core.call_utility_async.assert_awaited_once_with(
        "get_kv_cache_group_metadata"
    )
    runtime_config.set_engine_specific.assert_called_once_with(
        VLLM_MOONCAKE_STORE_RUNTIME_KEY, json.dumps(data)
    )


def test_multiconnector_with_store_tp_size_selects_logical_page_layout(monkeypatch):
    _install_fake_store_worker(monkeypatch)
    monkeypatch.delenv("MOONCAKE_CONFIG_PATH", raising=False)
    monkeypatch.delenv("DYN_MOONCAKE_KV_EVENTS_ENDPOINT", raising=False)
    monkeypatch.setenv("PYTHONHASHSEED", "42")

    kv_cfg = SimpleNamespace(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": "NixlConnector", "kv_role": "kv_both"},
                {
                    "kv_connector": "MooncakeStoreConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {
                        "store_tp_size": 4,
                        "cache_prefix": "glm-cluster",
                    },
                },
            ]
        },
    )
    vllm_cfg = _vllm_config(
        kv_cfg,
        model="/models/GLM-5.3/",
        block_size=256,
        hash_algo="sha256_cbor",
        tp_size=4,
        use_mla=True,
        num_hash_lookahead_tokens=1,
    )

    data = get_mooncake_store_runtime_data(vllm_cfg, 1)
    assert data is not None
    assert data["model_name"] == "GLM-5.3"
    assert data["block_size"] == 256
    assert data["hash_algo"] == "sha256_cbor"
    assert data["none_hash_seed"] == "42"
    assert data["tenant_id"] == "default"
    assert data["is_mla_model"] is True
    assert data["tp_replication_factor"] == 4
    assert data["cache_prefix"] == "glm-cluster"
    assert data["key_layout"] == "logical_page"
    assert data["store_shard_count"] == 1
    assert data["enable_lookup"] is True
    assert data["num_hash_lookahead_tokens"] == 1


@pytest.mark.parametrize(
    ("config_kwargs", "store_tp_size", "expected"),
    [
        ({"use_mla": True, "tp_size": 4}, 4, 1),
        ({"num_kv_heads": 8, "tp_size": 4}, 4, 4),
        ({"num_kv_heads": 8, "tp_size": 4}, 8, 8),
        ({"num_kv_heads": 8, "tp_size": 4}, 16, 8),
        ({"num_kv_heads": 2, "tp_size": 4}, 4, 2),
        ({"num_kv_heads": 8, "tp_size": 4}, 12, None),
        ({"num_kv_heads": 8, "tp_size": 4}, 2, None),
        ({"num_kv_heads": 8, "tp_size": 4, "dcp_size": 2}, 4, None),
        ({"num_kv_heads": 8, "tp_size": 4, "pcp_size": 2}, 4, None),
    ],
)
def test_store_shard_count_follows_vllm_store_tp_layout(
    monkeypatch, config_kwargs, store_tp_size, expected
):
    _install_fake_store_worker(monkeypatch)
    vllm_cfg = _vllm_config(_mooncake(store_tp_size=store_tp_size), **config_kwargs)
    data = get_mooncake_store_runtime_data(vllm_cfg, 1)
    if expected is None:
        assert data is None
    else:
        assert data is not None
        assert data["key_layout"] == "logical_page"
        assert data["store_shard_count"] == expected


def test_cross_layer_blocks_fall_back_to_rank_local_store_keys(monkeypatch):
    _install_fake_store_worker(monkeypatch)
    kv_cfg = _mooncake(store_tp_size=4, enable_cross_layers_blocks="True")
    assert get_mooncake_store_runtime_data(_vllm_config(kv_cfg, tp_size=4), 1) is None


@pytest.mark.parametrize("module_path", STORE_WORKER_MODULES)
@pytest.mark.parametrize("nested", [False, True])
def test_auto_cache_prefix_resolves_direct_and_nested_connector(
    monkeypatch, module_path, nested
):
    seen_configs = []

    def fake_resolve(cfg):
        seen_configs.append(cfg)
        extra = cfg.kv_transfer_config.kv_connector_extra_config
        assert extra.get("cache_prefix") == "auto"
        assert "connectors" not in extra
        return "auto-deadbeef"

    _install_fake_store_worker(
        monkeypatch, module_path, _resolve_cache_prefix=fake_resolve
    )

    if nested:
        kv_cfg = SimpleNamespace(
            kv_connector="MultiConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "connectors": [
                    {"kv_connector": "NixlConnector", "kv_role": "kv_both"},
                    {
                        "kv_connector": "MooncakeStoreConnector",
                        "kv_role": "kv_both",
                        "kv_connector_extra_config": {"cache_prefix": "auto"},
                    },
                ]
            },
        )
    else:
        kv_cfg = _mooncake(cache_prefix="auto")

    vllm_cfg = _vllm_config(kv_cfg, kv_cache_layout="HND")
    data = get_mooncake_store_runtime_data(vllm_cfg, 1)
    assert data is not None
    assert data["cache_prefix"] == "auto-deadbeef"
    assert len(seen_configs) == 1
    assert vllm_cfg.kv_transfer_config is kv_cfg
    if nested:
        assert seen_configs[0] is not vllm_cfg


def test_auto_cache_prefix_resolution_failure_omits_metadata(monkeypatch):
    def fail_resolve(_cfg):
        raise ValueError("missing VLLM_IMAGE_TAG")

    _install_fake_store_worker(monkeypatch, _resolve_cache_prefix=fail_resolve)
    kv_cfg = _mooncake(cache_prefix="auto")
    vllm_cfg = _vllm_config(kv_cfg, kv_cache_layout="HND")
    assert get_mooncake_store_runtime_data(vllm_cfg, 1) is None


def test_auto_cache_prefix_needs_the_engine_resolved_kv_cache_layout(monkeypatch):
    resolve = Mock(return_value="auto-deadbeef")
    _install_fake_store_worker(monkeypatch, _resolve_cache_prefix=resolve)
    kv_cfg = _mooncake(cache_prefix="auto")
    assert get_mooncake_store_runtime_data(_vllm_config(kv_cfg), 1) is None
    resolve.assert_not_called()


@pytest.mark.parametrize(
    ("kv_role", "save_decode_cache"),
    [
        ("kv_both", False),
        ("kv_producer", False),
        ("kv_consumer", False),
        ("kv_consumer", True),
    ],
)
def test_enable_lookup_false_propagates_to_metadata(kv_role, save_decode_cache):
    kv_cfg = SimpleNamespace(
        kv_connector="MooncakeStoreConnector",
        kv_role=kv_role,
        kv_connector_extra_config={
            "enable_lookup": False,
            "save_decode_cache": save_decode_cache,
        },
    )
    data = get_mooncake_store_runtime_data(_vllm_config(kv_cfg), 1)
    assert data is not None
    assert data["enable_lookup"] is False


@pytest.mark.parametrize("extra_config", [{}, {"store_tp_size": 4}])
async def test_multi_group_engines_publish_no_metadata(monkeypatch, extra_config):
    _install_fake_store_worker(monkeypatch)
    vllm_cfg = _vllm_config(_mooncake(**extra_config), tp_size=4)
    assert get_mooncake_store_runtime_data(vllm_cfg, 2) is None

    runtime_config = SimpleNamespace(set_engine_specific=Mock())
    groups = [
        {"group_idx": 0, "kind": "full_attention"},
        {"group_idx": 1, "kind": "sliding_window"},
    ]
    assert (
        await publish_vllm_mooncake_store_config(
            runtime_config, _engine_client(groups), vllm_cfg
        )
        is None
    )
    runtime_config.set_engine_specific.assert_not_called()


async def test_publish_skips_engine_query_without_mooncake_and_survives_failures():
    runtime_config = SimpleNamespace(set_engine_specific=Mock())
    engine_client = _engine_client([{"group_idx": 0}])
    non_mooncake = _vllm_config(
        SimpleNamespace(
            kv_connector="NixlConnector",
            kv_role="kv_both",
            kv_connector_extra_config={},
        )
    )
    assert (
        await publish_vllm_mooncake_store_config(
            runtime_config, engine_client, non_mooncake
        )
        is None
    )
    engine_client.engine_core.call_utility_async.assert_not_awaited()

    failing_engine = SimpleNamespace(
        engine_core=SimpleNamespace(
            call_utility_async=AsyncMock(side_effect=RuntimeError("engine down"))
        )
    )
    assert (
        await publish_vllm_mooncake_store_config(
            runtime_config, failing_engine, _vllm_config(_mooncake())
        )
        is None
    )
    runtime_config.set_engine_specific.assert_not_called()


@pytest.mark.parametrize(
    "bad_vllm_cfg",
    [
        _vllm_config(
            SimpleNamespace(
                kv_connector="MultiConnector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "connectors": [
                        {
                            "kv_connector": "MooncakeStoreConnector",
                            "kv_connector_extra_config": "not-a-dict",
                        }
                    ]
                },
            )
        ),
        SimpleNamespace(
            kv_transfer_config=_mooncake(),
            model_config=None,
            cache_config=SimpleNamespace(block_size=16),
        ),
        SimpleNamespace(
            kv_transfer_config=_mooncake(),
            model_config=SimpleNamespace(model="Qwen/Qwen3-0.6B"),
            cache_config=None,
        ),
    ],
)
def test_malformed_or_incomplete_configs_return_none(bad_vllm_cfg):
    assert get_mooncake_store_runtime_data(bad_vllm_cfg, 1) is None


def test_tp_replication_factor_falls_back_on_kv_head_errors():
    vllm_cfg = _vllm_config(_mooncake(), tp_size=4)
    vllm_cfg.model_config.get_total_num_kv_heads = Mock(
        side_effect=ValueError("unavailable")
    )
    data = get_mooncake_store_runtime_data(vllm_cfg, 1)
    assert data is not None
    assert data["tp_replication_factor"] == 1


def test_unsupported_hash_algo_and_non_mooncake_return_none():
    assert (
        get_mooncake_store_runtime_data(
            _vllm_config(_mooncake(), hash_algo="xxhash"), 1
        )
        is None
    )

    non_mooncake = SimpleNamespace(
        kv_connector="NixlConnector",
        kv_role="kv_both",
        kv_connector_extra_config={},
    )
    assert get_mooncake_store_runtime_data(_vllm_config(non_mooncake), 1) is None
