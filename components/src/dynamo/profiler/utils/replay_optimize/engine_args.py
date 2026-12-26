# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from dynamo.llm import KvRouterConfig
from dynamo.mocker.config import normalize_mocker_config, performance_config

from .constants import AIS_BACKEND_VERSIONS


def _build_candidate_engine_args(
    *,
    base_args: Mapping[str, Any],
    tp_size: int,
    worker_type: Literal["prefill", "decode", "aggregated"],
    backend: str,
    system: str,
    model: str,
) -> dict[str, Any]:
    payload = copy.deepcopy(dict(base_args))
    engine = payload.setdefault("engine", {})
    engine["backend"] = backend
    engine["worker_type"] = worker_type
    payload["tensor_parallel_size"] = tp_size
    perf_config = dict(performance_config(payload) or {})
    perf_config.update(
        model=model, system=system, backend=backend, worker_type=worker_type, tp=tp_size
    )
    perf_config.setdefault("backend_version", AIS_BACKEND_VERSIONS[backend])
    if "block_size" in engine:
        perf_config.setdefault("kv_block_size", engine["block_size"])
    engine["timing_model"] = {
        "type": "external",
        "provider": "ais",
        "config": perf_config,
    }
    return normalize_mocker_config(payload)


def _build_agg_candidate_engine_args(
    *,
    base_args: Mapping[str, Any],
    tp_size: int,
    backend: str,
    system: str,
    model: str,
) -> dict[str, Any]:
    return _build_candidate_engine_args(
        base_args=base_args,
        tp_size=tp_size,
        worker_type="aggregated",
        backend=backend,
        system=system,
        model=model,
    )


def _build_router_config(
    base_router_config: Mapping[str, Any] | None,
    overlap_score_credit: float,
    prefill_load_scale: float,
) -> KvRouterConfig:
    # This optimizer explicitly sweeps the linear policy's two coefficients.
    config = dict(base_router_config or {})
    # KvRouterConfig.to_json() writes the unset path as null, so an absent key
    # and a null one both mean that the caller selected no policy file.
    if config.get("router_policy_config") is None:
        config["router_policy_config"] = str(Path(__file__).with_name("linear.yaml"))
    router_config = KvRouterConfig.from_json(json.dumps(config))
    router_config.overlap_score_credit = overlap_score_credit
    router_config.prefill_load_scale = prefill_load_scale
    return router_config
