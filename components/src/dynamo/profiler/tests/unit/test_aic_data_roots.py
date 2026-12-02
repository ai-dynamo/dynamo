# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AIConfigurator must not leave its data roots set for AISimulate."""

import os
from importlib import resources

import pytest

from dynamo.profiler.utils.aic_data_roots import aic_data_roots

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


def test_a_rapid_search_leaves_the_roots_as_it_found_them(monkeypatch):
    """The real default search sets both variables when it runs unguarded."""
    monkeypatch.delenv(SYSTEMS, raising=False)
    monkeypatch.delenv(MODEL_CONFIGS, raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    from aiconfigurator.cli.main import _execute_tasks, build_default_tasks

    @aic_data_roots()
    def search() -> str:
        tasks = build_default_tasks(
            model_path="Qwen/Qwen3-32B",
            total_gpus=2,
            system="h200_sxm",
            backend="vllm",
            isl=128,
            osl=8,
            ttft=100_000.0,
            tpot=100_000.0,
        )
        agg = tasks["agg"]
        agg.pareto_sweep = False
        for name in ("num_gpu", "tp", "pp", "dp", "moe_tp", "moe_ep"):
            setattr(agg, f"agg_{name}_candidates", [1])
        chosen, *_ = _execute_tasks({"agg": agg}, mode="default", top_n=1)
        return chosen

    assert search() == "agg"
    assert SYSTEMS not in os.environ
    assert MODEL_CONFIGS not in os.environ
