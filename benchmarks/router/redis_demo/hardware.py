# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Apply and check the silicon-backed AIS timing model for the AgentX demo."""

import json
import math
from importlib.metadata import version
from pathlib import Path

from aisim_core.data.default_systems import default_systems_path
from aisim_core.sdk import RustForwardPassPerfModel

from dynamo.common.ais_perf_model import engine_perf_config, timing_model
from dynamo.mocker.config import normalize_mocker_config


def configure_ais(engine, model_path):
    """Update one Mocker engine in place and return JSON evidence for the run."""
    root = Path(default_systems_path())
    config = engine_perf_config(
        {
            "model": str(Path(model_path).resolve(strict=True)),
            "system": "gb300",
            "backend": "vllm",
            "backend_version": "0.32.0",
            "tp": 2,
            "moe_tp_size": 2,
            "moe_ep_size": 1,
            "attention_dp": 1,
            "kv_block_size": 64,
            "estimation_mode": "op_level",
            "database_mode": "SILICON",
            "strict_provenance": True,
            "transfer_policy": [],
            "fallback_policy": "deny",
            "systems_paths": [str(root)],
        },
        "aggregated",
    )
    engine.update(
        timing_model=timing_model(config),
        block_size=64,
        speedup_ratio=engine.get("speedup_ratio", 5.0),
        decode_speedup_ratio=1.0,
    )
    # An explicit block count bypasses the native capacity check. Size first.
    uncapped = {k: v for k, v in engine.items() if k != "num_gpu_blocks"}
    resolved = normalize_mocker_config(
        {"engine": uncapped, "gpu_memory_utilization": 0.90}
    )
    capacity = resolved["engine"]["num_gpu_blocks"]
    if (
        capacity < engine.get("num_gpu_blocks", 32768)
        or resolved["tensor_parallel_size"] != 2
    ):
        raise ValueError(
            f"GB300 TP2 cannot supply the requested cache ({capacity} blocks)"
        )
    engine.setdefault("num_gpu_blocks", 32768)
    model = RustForwardPassPerfModel.best_available(config)
    diag = model.diagnostics()
    source = diag["provenance"]
    if (
        diag["readiness"] != "ready"
        or source["selected_estimation_mode"] != "op_level"
        or source["selected_database_mode"] != "SILICON"
        or source["selection_failures"]
        or source["selected_systems_root"] != str(root)
    ):
        raise ValueError(f"Unexpected AIS estimator: {diag}")
    probes = []
    for shape in (
        {"num_prefill_requests": 1, "sum_prefill_tokens": 32768},
        {"num_decode_requests": 8, "sum_decode_kv_tokens": 2097152},
        {
            "num_prefill_requests": 1,
            "sum_prefill_tokens": 640,
            "sum_prefill_kv_tokens": 260000,
            "num_decode_requests": 11,
            "sum_decode_kv_tokens": 1200000,
        },
    ):
        detail = model.estimate_forward_pass_detailed({"scheduled_requests": shape})
        ops = detail["ranks"][0]["operations"]
        sources = {op["name"]: op["source"] for op in ops}
        latency = detail["latency_ms"]
        if not (
            math.isfinite(latency) and latency > 0 and "silicon" in sources.values()
        ) or any(op["details"]["fallbacks"] for op in ops):
            raise ValueError(f"Unexpected AIS timing or operation fallback: {detail}")
        probes.append(
            dict(scheduled=shape, predicted_ms=latency, operation_sources=sources)
        )
    return dict(
        aisim=version("aisim"),
        dataset=json.loads((root / ".aisim-default-systems.json").read_text()),
        diagnostics=diag,
        gpu_memory_utilization=0.90,
        estimated_blocks=capacity,
        configured_blocks=engine["num_gpu_blocks"],
        speedup_ratio=engine["speedup_ratio"],
        probes=probes,
    )
