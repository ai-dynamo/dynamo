# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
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
):
    return SimpleNamespace(
        kv_transfer_config=kv_transfer_config,
        model_config=SimpleNamespace(
            model=model,
            use_mla=use_mla,
            get_total_num_kv_heads=lambda: num_kv_heads,
        ),
        cache_config=SimpleNamespace(
            block_size=block_size,
            prefix_caching_hash_algo=hash_algo,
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
    assert data["num_hash_lookahead_tokens"] == 1


def test_capacity_only_and_unsupported_hash_algo_return_none():
    capacity_only = SimpleNamespace(
        kv_connector="MooncakeStoreConnector",
        kv_role="kv_consumer",
        kv_connector_extra_config={"enable_lookup": False, "save_decode_cache": False},
    )
    assert get_mooncake_store_runtime_data(_vllm_config(capacity_only)) is None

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
