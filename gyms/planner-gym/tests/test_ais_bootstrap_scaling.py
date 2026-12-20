# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Planner AIS bootstrap, run through the gym against real Dynamo."""

from __future__ import annotations

import types
from typing import Any

import pytest

pytest.importorskip(
    "dynamo._core", reason="requires the optional native replay runtime"
)
pytest.importorskip("aisim.replay")
sims = pytest.importorskip("autoscaling_arena.runners.sims")

from dynamo.planner.config.planner_config import PlannerConfig  # noqa: E402
from dynamo.replay import planner as replay_planner  # noqa: E402

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]


def test_planner_bootstrap_is_not_required_when_scaling_is_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        replay_planner,
        "create_session",
        lambda **kwargs: pytest.fail("scaling is disabled; no AIS session"),
    )
    metadata: list[dict[str, Any]] = []
    adapter = types.SimpleNamespace(
        set_bootstrap_metadata=metadata.append,
        install_benchmark_fpms=lambda **kwargs: pytest.fail("nothing to install"),
    )
    # Retune-only is the validated config with both scaling flags off.
    config = PlannerConfig(
        mode="agg",
        optimization_target="sla",
        enable_load_scaling=False,
        enable_throughput_scaling=False,
        retune={
            "interval_seconds": 60,
            "router": {"temperature": {"choices": [0.0, 0.5]}},
        },
    )
    engine_config = {
        "backend": "vllm",
        "system": "h200_sxm",
        "model": "example/model",
        "worker_type": "aggregated",
    }

    sims._bootstrap_ais_regressions(
        adapter,
        types.SimpleNamespace(install_regressions_from_fpms=lambda **kwargs: None),
        config,
        extra_engine_args={
            "engine": {
                "timing_model": {
                    "type": "external",
                    "provider": "ais",
                    "config": engine_config,
                }
            }
        },
        prefill_engine_args=None,
        decode_engine_args=None,
        performance_model_metadata=None,
        benchmark_granularity=8,
    )

    assert metadata == [{"status": "not_required"}]
