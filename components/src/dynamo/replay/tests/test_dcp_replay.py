# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Check the optional AISim dependency before importing the replay stack.
# ruff: noqa: E402

"""Replay uses DCP timing and logical cache geometry on the Dynamo stack."""

import hashlib
import json
from importlib.resources import files

import pytest

pytest.importorskip("aisim.compiler", reason="AISim is an optional replay dependency")

import pyarrow as pa
import pyarrow.parquet as pq
from aisim.compiler import prediction_to_replay_spec
from aisim.config.cli import CorePredictionConfig
from aisim.sweeper.provider import AdapterReplaySpec, RuntimeHookSpec
from aisim.sweeper.replay import ReplayOutputRequirements

from dynamo.replay.simulation import DynamoReplayRunnerFactory

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.integration,
    pytest.mark.planner,
    pytest.mark.pre_merge,
    pytest.mark.timeout(30),
]


def _write_fpm(root, model, attention_backend, moe_tp):
    # Synthetic timings with deliberately different DCP1 and DCP2 rows.
    version = "0.25.1"
    identity = {
        "model_path": model,
        "system": "b200_sxm",
        "backend": "vllm",
        "backend_version": version,
        "weight_quantization": "bfloat16",
        "gemm_quant_mode": "bfloat16",
        "moe_quant_mode": "bfloat16",
        "fmha_quant_mode": "bfloat16",
        "comm_quant_mode": "half",
        "kv_cache_dtype": "bfloat16",
        "tp": 2,
        "pp": 1,
        "dp": 1,
        "moe_tp": moe_tp,
        "moe_ep": 1,
        "cp": 1,
        "moe_backend": "auto",
        "attention_backend": "auto"
        if attention_backend in (None, "flashinfer")
        else attention_backend,
        "enable_wideep": False,
        "enable_eplb": False,
        "partition_policy": "balanced_v1",
    }
    rows = []
    for dcp in (1, 2):
        for phase, new_tokens, past_kv, latency in (
            ("prefill", 65, 0, 10.0),
            ("prefill", 64, 0, 7.0),
            ("prefill", 33, 32, 6.0),
            ("prefill", 1, 64, 6.0),
            ("decode", 0, 65, 3.0),
            ("decode", 0, 66, 4.0),
            ("decode", 0, 67, 9.0),
        ):
            rows.append(
                {
                    **identity,
                    "cell_id": f"{dcp}-{phase}-{new_tokens}-{past_kv}",
                    "dcp": dcp,
                    "workload_kind": phase,
                    "batch_size": 1,
                    "total_prefill_tokens": new_tokens,
                    "total_kv_read_tokens": past_kv,
                    "latency_ms": latency if dcp == 2 else latency * 10,
                }
            )
    source = files("aisim_core").joinpath("systems", "b200_sxm.yaml")
    (root / source.name).write_bytes(source.read_bytes())
    table = root / "data" / "b200_sxm" / "vllm" / version / "fpm_forward_perf.parquet"
    table.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), table)
    table.with_suffix(".metadata.json").write_text(
        json.dumps(
            {
                "schema_name": "aic_fpm_forward_perf",
                "schema_version": 6,
                "coordinate_system": "iteration_totals_balanced_v1",
                "measurement_policy": "dynamo_native_single_sample_v1",
                "parquet_sha256": hashlib.sha256(table.read_bytes()).hexdigest(),
                "row_count": len(rows),
                **{
                    key: identity[key]
                    for key in ("system", "backend", "backend_version")
                },
            }
        )
    )
    return version


def _write_trace(path, model, time_scale, has_state_cache):
    rows = [
        {
            "schema": "dynamo.agentic_mooncake",
            "version": 2,
            "block_size": 16,
            "hash_id_scope": "local",
            "source": {"format": "fixture", "digest": "dcp-replay"},
        }
    ]
    for name, session, time, hashes in (
        ("seed", "root", 0, [1, 2, 3, 4, 5]),
        ("other", "other", 1, [11, 12, 13, 14, 15]),
        ("prefix-probe", "probe", 50, [1, 2, 3, 4 if has_state_cache else 24, 25]),
        ("affinity-probe", "root", 100, [11, 12, 13, 34, 35]),
    ):
        dependencies = []
        if name == "affinity-probe":
            dependencies = [
                {
                    "request_id": "seed",
                    "trigger": "completion",
                    "delay_ms": 0,
                    "relation": "sequence",
                }
            ]
        rows.append(
            {
                "request_id": name,
                "session_id": session,
                "play_id": "play",
                "model": model,
                "input_length": 65,
                "output_length": 3,
                "hash_ids": hashes,
                "not_before_ms": time * time_scale,
                "dependencies": dependencies,
            }
        )
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.mark.parametrize(
    "model,attention_backend,moe_tp,has_state_cache,dcp",
    [
        pytest.param(
            "meta-llama/Meta-Llama-3.1-70B", None, 1, False, 1, id="dcp1-baseline"
        ),
        pytest.param("meta-llama/Meta-Llama-3.1-70B", None, 1, False, 2, id="dense"),
        pytest.param(
            "deepseek-ai/DeepSeek-V3", "FLASHINFER_MLA", 2, False, 2, id="mla"
        ),
        pytest.param(
            "deepseek-ai/DeepSeek-V3.2", "flashinfer", 2, False, 2, id="sparse"
        ),
        pytest.param("moonshotai/Kimi-K3", "FLASHINFER_MLA", 2, True, 2, id="kimi"),
        pytest.param(
            "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
            None,
            2,
            True,
            2,
            id="nemotron",
        ),
    ],
)
def test_dcp_fpm_replay(
    tmp_path, monkeypatch, model, attention_backend, moe_tp, has_state_cache, dcp
):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    version = _write_fpm(tmp_path, model, attention_backend, moe_tp)
    trace = tmp_path / "requests.jsonl"
    latency_scale = 10 if dcp == 1 else 1
    _write_trace(trace, model, latency_scale, has_state_cache)
    kv_cache = {
        "block_size": 32,
        "prefix_caching": True,
        "capacity": {"type": "fixed", "blocks": 16},
    }
    if has_state_cache:
        kv_cache.update(
            bytes_per_token=8192,
            state_cache={"bytes_per_request": 262144},
        )
    config = CorePredictionConfig.model_validate(
        {
            "engine": {
                "mode": "aggregated",
                "model": model,
                "hardware": "b200_sxm",
                "backend": "vllm",
                "backend_version": version,
                "context_length": 128,
                "ais_perf_model": {
                    "estimation_mode": "fpm_interpolation",
                    "estimator_config": {
                        "fpm_interpolation": {"text_only": True},
                        "correction": {"enabled": False},
                    },
                    "systems_paths": [str(tmp_path)],
                },
                "workers": {
                    "aggregated": {
                        "parallelism": {
                            "tensor": 2,
                            "decode_context": dcp,
                            "moe_tensor": moe_tp,
                            "replicas": 2,
                        },
                        "scheduler": {
                            "max_sequences": 1,
                            # End a prefill pass at the hybrid state checkpoint.
                            "max_batched_tokens": 64 if has_state_cache else 128,
                        },
                        "kv_cache": kv_cache,
                        "timing": {
                            "gemm_quant_mode": "bfloat16",
                            "moe_quant_mode": "bfloat16",
                            "fmha_quant_mode": "bfloat16",
                            "comm_quant_mode": "half",
                            "kvcache_quant_mode": "bfloat16",
                            "attention_backend": attention_backend,
                        },
                    }
                },
            },
            "traffic": {
                "source": {
                    "type": "trace",
                    "format": "agentic_mooncake",
                    "paths": [str(trace)],
                },
                "load": {"type": "trace_timestamps"},
            },
        }
    )
    hook = RuntimeHookSpec(
        provider="dynamo.router",
        kind="placement_policy",
        api_version=1,
        config={
            "router_mode": "kv_router",
            "router_config": {"router_temperature": 0.0, "overlap_score_credit": 10.0},
            "conversation_affinity": {"mode": "session"},
        },
    )
    spec = prediction_to_replay_spec(
        config,
        adapter_specs={"dynamo.router": AdapterReplaySpec(runtime_hooks=(hook,))},
    )
    runner = DynamoReplayRunnerFactory().create(0)
    try:
        report = runner.run(
            spec,
            output_requirements=ReplayOutputRequirements(
                include_raw_report=True, capture_per_request=True
            ),
        ).metadata["native_report"]
    finally:
        runner.close()

    assert report["summary"]["completed_requests"] == 4
    rows = {row["request_id"]: row for row in report["per_request"]}
    cold_prefill_ms = 13.0 if has_state_cache else 10.0
    assert rows["seed"]["ttft_ms"] == pytest.approx(cold_prefill_ms * latency_scale)
    # The two decode passes read 65 and 66 past tokens. Including each
    # current token would pick the 4 and 9 ms rows instead.
    assert rows["seed"]["itl_ms"] == pytest.approx(3.5 * latency_scale)
    routes = {name: row["routing_history"][0] for name, row in rows.items()}
    assert routes["seed"]["logical_worker_id"] != routes["other"]["logical_worker_id"]
    assert (
        routes["prefix-probe"]["logical_worker_id"]
        == routes["seed"]["logical_worker_id"]
    )
    # Three 16-token hashes cover one 32-token block. Hybrid workers need the
    # fourth hash too, to reach the recurrent checkpoint at token 64.
    reused_tokens = 64 if has_state_cache else 32
    assert routes["prefix-probe"]["reported_overlap_tokens"] == reused_tokens
    assert rows["prefix-probe"]["first_admission_reused_input_tokens"] == reused_tokens
    assert rows["prefix-probe"]["ttft_ms"] == pytest.approx(6.0 * latency_scale)
    assert (
        routes["affinity-probe"]["logical_worker_id"]
        == routes["seed"]["logical_worker_id"]
    )
    assert routes["affinity-probe"]["reported_overlap_tokens"] == 0
