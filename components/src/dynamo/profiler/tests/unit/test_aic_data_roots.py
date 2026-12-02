# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AIConfigurator must not leave its data roots set for AISimulate."""

import os
from importlib import resources

import pandas as pd
import pytest
from aiconfigurator_core.sdk.rust_engine_step import _configure_default_data_roots

from dynamo.profiler import rapid
from dynamo.profiler.utils.aic_data_roots import aic_data_roots
from dynamo.profiler.utils.dgdr_v1beta1_types import (
    DynamoGraphDeploymentRequestSpec,
    HardwareSpec,
    SLASpec,
    WorkloadSpec,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.parallel,
    pytest.mark.planner,
]

SYSTEMS = "AICONFIGURATOR_SYSTEMS_PATH"
MODEL_CONFIGS = "AICONFIGURATOR_MODEL_CONFIGS_PATH"


def _aic_roots() -> dict[str, str]:
    package = resources.files("aiconfigurator_core")
    return {
        SYSTEMS: str(package / "systems"),
        MODEL_CONFIGS: str(package / "model_configs"),
    }


def test_roots_point_at_aiconfigurator_only_inside_the_guard(monkeypatch):
    monkeypatch.delenv(SYSTEMS, raising=False)
    monkeypatch.setenv(MODEL_CONFIGS, "/operator/model_configs")
    with aic_data_roots():
        assert {name: os.environ[name] for name in (SYSTEMS, MODEL_CONFIGS)} == (
            _aic_roots()
        )

    # An unset variable is unset again, and a set one has its old value: AISimulate
    # then picks its own default instead of inheriting AIConfigurator's.
    assert SYSTEMS not in os.environ
    assert os.environ[MODEL_CONFIGS] == "/operator/model_configs"


def test_roots_are_restored_when_the_call_fails(monkeypatch):
    monkeypatch.setenv(SYSTEMS, "/aisimulate/systems")
    monkeypatch.delenv(MODEL_CONFIGS, raising=False)

    @aic_data_roots()
    def failing_search():
        assert os.environ[SYSTEMS] == _aic_roots()[SYSTEMS]
        raise RuntimeError("no feasible configuration")

    with pytest.raises(RuntimeError, match="no feasible configuration"):
        failing_search()

    assert os.environ[SYSTEMS] == "/aisimulate/systems"
    assert MODEL_CONFIGS not in os.environ


def test_roots_are_restored_when_a_guarded_function_calls_itself(monkeypatch):
    monkeypatch.setenv(SYSTEMS, "/aisimulate/systems")
    monkeypatch.delenv(MODEL_CONFIGS, raising=False)

    @aic_data_roots()
    def search(depth: int) -> None:
        assert os.environ[SYSTEMS] == _aic_roots()[SYSTEMS]
        if depth:
            search(depth - 1)

    search(1)

    assert os.environ[SYSTEMS] == "/aisimulate/systems"
    assert MODEL_CONFIGS not in os.environ


def test_the_rapid_default_search_leaves_the_roots_as_it_found_them(monkeypatch):
    monkeypatch.delenv(SYSTEMS, raising=False)
    monkeypatch.delenv(MODEL_CONFIGS, raising=False)
    seen: dict[str, str | None] = {}

    def execute_tasks(*args, **kwargs):
        # What AIConfigurator does the first time it prices a step.
        _configure_default_data_roots()
        seen.update({name: os.environ.get(name) for name in (SYSTEMS, MODEL_CONFIGS)})
        latencies = {"agg": {"ttft": 1.0, "tpot": 1.0, "request_latency": 0.0}}
        return "agg", {"agg": pd.DataFrame([{"tp(p)": 1}])}, None, None, latencies, {}

    monkeypatch.setattr(rapid, "build_default_tasks", lambda **_: {})
    monkeypatch.setattr(rapid, "_execute_tasks", execute_tasks)
    monkeypatch.setattr(rapid, "_generate_dgd_from_pick", lambda *_: None)
    dgdr = DynamoGraphDeploymentRequestSpec(
        model="Qwen/Qwen3-32B",
        backend="vllm",
        image="nvcr.io/nvidia/ai-dynamo/dynamo-planner:latest",
        hardware=HardwareSpec(gpuSku="h200_sxm", totalGpus=8, numGpusPerNode=8),
        workload=WorkloadSpec(isl=4000, osl=1000),
        sla=SLASpec(ttft=2000.0, itl=50.0),
    )

    rapid._run_default_sim(
        dgdr,
        "Qwen/Qwen3-32B",
        "h200_sxm",
        "vllm",
        8,
        4000,
        1000,
        2000.0,
        50.0,
        None,
        "default",
    )

    assert seen == _aic_roots()
    assert SYSTEMS not in os.environ
    assert MODEL_CONFIGS not in os.environ
