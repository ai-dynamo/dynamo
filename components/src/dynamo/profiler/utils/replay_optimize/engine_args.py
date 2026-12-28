# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from dynamo.llm import KvRouterConfig
from dynamo.mocker.config import normalize_mocker_config, performance_config

from .constants import AIS_BACKEND_VERSIONS

# The KvRouterConfig weights the router sweep varies.
_SWEPT_ROUTER_WEIGHTS = ("overlap_score_credit", "prefill_load_scale")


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


def _require_router_weights_apply(
    base_router_config: Mapping[str, Any] | None,
    worker_types: Sequence[str],
) -> None:
    """Fail before a KV-router sweep that would not tune a role it routes.

    A role that names no policy in the caller's policy file runs the default
    worker-selection policy. When that policy has no overlap_score_credit or
    prefill_load_scale parameter, the sweep would still report a winning pair
    for the role.
    """
    router_config = _build_router_config(base_router_config, 1.0, 1.0)
    for worker_type in worker_types:
        try:
            parameters = router_config.policy_parameters(worker_type)
        except ValueError:
            # The role names its own policy, which the caller chose.
            continue
        missing = [name for name in _SWEPT_ROUTER_WEIGHTS if name not in parameters]
        if missing:
            raise ValueError(
                f"the router sweep varies {' and '.join(_SWEPT_ROUTER_WEIGHTS)}, but "
                f"the {worker_type} role runs the default worker-selection policy, "
                f"which has no {' or '.join(missing)} parameter; name "
                f"dynamo-linear-cost-fn or kvcr for worker_selection.{worker_type} "
                "in router.baseRouterConfig.router_policy_config"
            )
