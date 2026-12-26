# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A replay must not silently drop Planner settings it does not know."""

import importlib
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

pytest.importorskip("dynamo.planner.config.planner_config")
pytest.importorskip(
    "dynamo._core", reason="requires the optional native replay runtime"
)
sims = pytest.importorskip("autoscaling_arena.runners.sims")
match_config = importlib.import_module("autoscaling_arena.match_config")
match_runner = importlib.import_module("autoscaling_arena.match_runner")

pytestmark = [pytest.mark.pre_merge, pytest.mark.gpu_0, pytest.mark.unit]

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "configs/60traces"
SPEC = importlib.util.spec_from_file_location(
    "prepare_comparison", ROOT / "scripts/prepare_comparison.py"
)
prepare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare)


def _backend(planner_config):
    engine = match_config.EngineConfig(
        system="h200_sxm",
        backend="vllm",
        backend_version="0.19.0",
        ais_backend="vllm",
        ais_backend_version="0.19.0",
        tp_size=1,
        moe_tp_size=1,
        moe_ep_size=1,
        attention_dp_size=1,
        num_gpus=1,
        extra_args={},
    )
    return match_config.SimBackendConfig(
        type="sim",
        substrate="gpt_oss",
        model=match_config.ModelConfig(
            name="openai/gpt-oss-120b", ais_model_path="openai/gpt-oss-120b"
        ),
        engines=match_config.SimEnginesConfig(aggregate=engine),
        topology="agg",
        gpu_budget=8,
        router=match_config.RouterConfig(),
        planner_config=planner_config,
        replay=match_config.ReplayConfig(),
        autoscalers=(),
    )


def _substrate(planner_config):
    return match_runner._sim_planner_config(
        _backend(planner_config), report_filename=Path("planner.html")
    )


def test_unknown_planner_config_keys_are_named():
    substrate = _substrate({"min_endpoint": 2, "not_a_field": 1, "also_unknown": True})

    with pytest.raises(ValueError, match="backend.planner_config") as error:
        sims._as_config(substrate)

    assert "['also_unknown', 'not_a_field']" in str(error.value)
    assert "min_endpoint" not in str(error.value)


def test_runner_defaults_and_planner_fields_are_accepted():
    config = sims._as_config(_substrate({"min_endpoint": 2}))

    assert config.min_endpoint == 2


def test_field_aliases_are_rejected_with_the_field_name():
    # The gym's defaults set load_adjustment_interval_seconds, and the SLO
    # profile sets ttft_ms and itl_ms: the alias would lose to them.
    substrate = _substrate(
        {"ttft": 750.0, "itl": 20.0, "load_adjustment_interval": 30, "not_a_field": 1}
    )

    with pytest.raises(ValueError, match="does not define") as error:
        sims._as_config(substrate)

    message = str(error.value)
    assert "['itl', 'load_adjustment_interval', 'not_a_field', 'ttft']" in message
    assert message.endswith(
        "; use itl_ms for itl; use load_adjustment_interval_seconds for "
        "load_adjustment_interval; use ttft_ms for ttft"
    )


def test_every_aliased_field_accepts_its_own_name():
    # The check above accepts field names only, so each must be a valid input.
    for name, field in sims.PlannerConfig.model_fields.items():
        alias = field.validation_alias
        assert alias is None or name in getattr(alias, "choices", ()), name


def test_planner_config_reports_a_retired_key_itself():
    with pytest.raises(ValueError, match="aic_perf_model is no longer supported"):
        sims._as_config({"mode": "agg", "aic_perf_model": {}})


def test_committed_per_case_settings_are_fields_of_this_planner(tmp_path):
    policy = yaml.safe_load((SOURCE / "comparison.yaml").read_text())
    policy["planners"] = ["planner"]
    catalog = json.loads((SOURCE / "catalog.json").read_text())
    references = [
        {
            "benchmark_id": case["case_id"],
            "trace_sha256": case["trace_sha256"],
            "peak_rss_gib": 3,
            "simulation_wall_s": 60,
        }
        for case in catalog["cases"]
    ]
    jobs = prepare.build_jobs(
        catalog,
        references,
        policy,
        prepare.load_planner_configs(policy, SOURCE),
        prepare.load_autoscaler_configs(policy, SOURCE),
    )
    assert len(jobs) == 60
    trace = tmp_path / "tiny.jsonl"
    trace.write_text(
        '{"timestamp":0,"input_length":16,"output_length":8,"hash_ids":[1]}\n'
    )
    for job in jobs:
        base = yaml.safe_load((SOURCE / f"{job['case_id']}.yaml").read_text())
        path = tmp_path / f"{job['id']}.yaml"
        config = prepare.make_config(base, job, policy, path, tmp_path)
        for entry in config["evaluations"]["traces"]:
            if "path" in entry:
                entry["path"] = str(trace)
            else:
                entry["paths"] = [str(trace)]
        resolved = match_config.parse_match_config(config, source_path=path)
        (run,) = resolved.iter_runs()
        # The mapping a replay of this job hands to the Planner.
        substrate = match_runner._sim_planner_config(
            resolved.backend,
            report_filename=Path("planner.html"),
            profile=match_runner._to_slo_profile(run.slo_profile),
        )
        assert job.get("planner_config", {}).items() <= substrate.items(), job["id"]
        sims._as_config(substrate)


def test_committed_per_case_file_drops_only_keys_this_planner_does_not_define():
    record = json.loads(
        (
            ROOT / "leaderboards/60traces/per-case-planner-config"
            "/per-case-planner-config.json"
        ).read_text()
    )
    fields = set(sims.PlannerConfig.model_fields)
    cases = json.loads((SOURCE / "dynamo-planner-config.json").read_text())["cases"]
    assert cases == {
        row["case_id"]: {
            key: value
            for key, value in row.get("planner_config", {}).items()
            if key in fields
        }
        for row in record["cases"]
    }
