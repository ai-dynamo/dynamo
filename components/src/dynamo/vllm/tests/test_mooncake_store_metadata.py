# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import sys
import types
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from dynamo.vllm.mooncake_store import (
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
    is_hybrid=False,
    has_inner_state=False,
    kv_cache_groups=None,
    kv_cache_config=None,
):
    return SimpleNamespace(
        kv_transfer_config=kv_transfer_config,
        model_config=SimpleNamespace(
            model=model,
            use_mla=use_mla,
            is_hybrid=is_hybrid,
            has_inner_state=has_inner_state,
            kv_cache_groups=kv_cache_groups,
            get_total_num_kv_heads=lambda: num_kv_heads,
        ),
        cache_config=SimpleNamespace(
            block_size=block_size,
            prefix_caching_hash_algo=hash_algo,
        ),
        kv_cache_config=kv_cache_config,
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


def test_direct_mooncake_store_connector_derives_rank_local_metadata(
    monkeypatch, tmp_path
):
    cfg_file = tmp_path / "mooncake.json"
    cfg_file.write_text(json.dumps({"tenant_id": "tenant-alpha"}), encoding="utf-8")
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(cfg_file))
    monkeypatch.setenv("DYN_MOONCAKE_KV_EVENTS_ENDPOINT", "tcp://127.0.0.1:5557")
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)

    kv_cfg = SimpleNamespace(
        kv_connector="MooncakeStoreConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"cache_prefix": "prod"},
    )
    vllm_cfg = _vllm_config(kv_cfg, tp_size=4, num_kv_heads=2, use_eagle=True)

    runtime_config = SimpleNamespace(set_engine_specific=Mock())
    data = publish_vllm_mooncake_store_config(runtime_config, vllm_cfg, block_size=32)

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
        "kv_events_endpoint": "tcp://127.0.0.1:5557",
        "enable_lookup": True,
        "use_eagle": True,
        "num_hash_lookahead_tokens": 0,
    }
    runtime_config.set_engine_specific.assert_called_once_with(
        VLLM_MOONCAKE_STORE_RUNTIME_KEY, json.dumps(data)
    )


def test_multiconnector_with_store_tp_size_selects_logical_page_layout(monkeypatch):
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

    data = get_mooncake_store_runtime_data(vllm_cfg)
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
    assert data["enable_lookup"] is True
    assert data["num_hash_lookahead_tokens"] == 1


def _install_fake_vllm_resolver(monkeypatch, resolver):
    module_names = [
        "vllm",
        "vllm.distributed",
        "vllm.distributed.kv_transfer",
        "vllm.distributed.kv_transfer.kv_connector",
        "vllm.distributed.kv_transfer.kv_connector.v1",
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store",
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker",
    ]
    parent = None
    for name in module_names:
        mod = types.ModuleType(name)
        monkeypatch.setitem(sys.modules, name, mod)
        if parent is not None:
            setattr(parent, name.rsplit(".", 1)[-1], mod)
        parent = mod
    setattr(parent, "_resolve_cache_prefix", resolver)


@pytest.mark.parametrize("nested", [False, True])
def test_auto_cache_prefix_resolves_direct_and_nested_connector(monkeypatch, nested):
    seen_configs = []

    def fake_resolve(cfg):
        seen_configs.append(cfg)
        extra = cfg.kv_transfer_config.kv_connector_extra_config
        assert extra.get("cache_prefix") == "auto"
        assert "connectors" not in extra
        return "auto-deadbeef"

    _install_fake_vllm_resolver(monkeypatch, fake_resolve)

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
        kv_cfg = SimpleNamespace(
            kv_connector="MooncakeStoreConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"cache_prefix": "auto"},
        )

    vllm_cfg = _vllm_config(kv_cfg)
    data = get_mooncake_store_runtime_data(vllm_cfg)
    assert data is not None
    assert data["cache_prefix"] == "auto-deadbeef"
    assert len(seen_configs) == 1
    assert vllm_cfg.kv_transfer_config is kv_cfg
    if nested:
        assert seen_configs[0] is not vllm_cfg


def test_auto_cache_prefix_resolution_failure_omits_metadata(monkeypatch):
    def fail_resolve(_cfg):
        raise ValueError("missing VLLM_IMAGE_TAG")

    _install_fake_vllm_resolver(monkeypatch, fail_resolve)
    kv_cfg = SimpleNamespace(
        kv_connector="MooncakeStoreConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"cache_prefix": "auto"},
    )
    assert get_mooncake_store_runtime_data(_vllm_config(kv_cfg)) is None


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
    data = get_mooncake_store_runtime_data(_vllm_config(kv_cfg))
    assert data is not None
    assert data["enable_lookup"] is False


@pytest.mark.parametrize(
    "hybrid_kwargs",
    [
        {"is_hybrid": True},
        {"has_inner_state": True},
        {"kv_cache_groups": [object(), object()]},
    ],
)
def test_hybrid_models_skip_unverified_rank_local_but_allow_logical_or_explicit_groups(
    hybrid_kwargs,
):
    rank_local = SimpleNamespace(
        kv_connector="MooncakeStoreConnector",
        kv_role="kv_both",
        kv_connector_extra_config={},
    )
    assert (
        get_mooncake_store_runtime_data(_vllm_config(rank_local, **hybrid_kwargs))
        is None
    )

    logical = SimpleNamespace(
        kv_connector="MooncakeStoreConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"store_tp_size": 4},
    )
    logical_data = get_mooncake_store_runtime_data(
        _vllm_config(logical, **hybrid_kwargs)
    )
    assert logical_data is not None
    assert logical_data["key_layout"] == "logical_page"

    explicit_groups = _vllm_config(
        rank_local,
        kv_cache_config=SimpleNamespace(prefix_cacheable_group_ids=[0, 2]),
        **hybrid_kwargs,
    )
    explicit_data = get_mooncake_store_runtime_data(explicit_groups)
    assert explicit_data is not None
    assert explicit_data["group_ids"] == [0, 1]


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
            kv_transfer_config=SimpleNamespace(
                kv_connector="MooncakeStoreConnector",
                kv_role="kv_both",
                kv_connector_extra_config={},
            ),
            model_config=None,
            cache_config=SimpleNamespace(block_size=16),
        ),
        SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                kv_connector="MooncakeStoreConnector",
                kv_role="kv_both",
                kv_connector_extra_config={},
            ),
            model_config=SimpleNamespace(model="Qwen/Qwen3-0.6B"),
            cache_config=None,
        ),
    ],
)
def test_malformed_or_incomplete_configs_return_none(bad_vllm_cfg):
    assert get_mooncake_store_runtime_data(bad_vllm_cfg) is None


def test_tp_replication_factor_falls_back_on_kv_head_errors():
    kv_cfg = SimpleNamespace(
        kv_connector="MooncakeStoreConnector",
        kv_role="kv_both",
        kv_connector_extra_config={},
    )
    vllm_cfg = _vllm_config(kv_cfg, tp_size=4)
    vllm_cfg.model_config.get_total_num_kv_heads = Mock(
        side_effect=ValueError("unavailable")
    )
    data = get_mooncake_store_runtime_data(vllm_cfg)
    assert data is not None
    assert data["tp_replication_factor"] == 1


def test_unsupported_hash_algo_and_non_mooncake_return_none():
    unsupported_algo = SimpleNamespace(
        kv_connector="MooncakeStoreConnector",
        kv_role="kv_both",
        kv_connector_extra_config={},
    )
    assert (
        get_mooncake_store_runtime_data(
            _vllm_config(unsupported_algo, hash_algo="xxhash")
        )
        is None
    )

    non_mooncake = SimpleNamespace(
        kv_connector="NixlConnector",
        kv_role="kv_both",
        kv_connector_extra_config={},
    )
    assert get_mooncake_store_runtime_data(_vllm_config(non_mooncake)) is None
