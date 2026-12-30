# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dynamo-RL: its Match Config type, and its decisions on replay telemetry.

The Match Config tests need no Dynamo runtime; the tests that build the planner
skip without it.
"""

from __future__ import annotations

import asyncio
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from autoscaling_arena import match_runner
from autoscaling_arena.match_config import (
    MatchConfigError,
    feasible_worker_targets,
    parse_match_config,
)

pytestmark = [pytest.mark.unit, pytest.mark.gpu_0, pytest.mark.pre_merge]

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "prepare_comparison", ROOT / "scripts/prepare_comparison.py"
)
prepare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare)
CASES = tuple(
    case["case_id"]
    for case in json.loads((ROOT / "configs/60traces/catalog.json").read_text())[
        "cases"
    ]
)
AGGREGATED, DISAGGREGATED = "A-HT-S08", "D-HT-S07"


def comparison_policy() -> dict:
    """The benchmark's policy, read again for each use."""
    return yaml.safe_load((ROOT / "configs/60traces/comparison.yaml").read_text())


def benchmark_config(case: str, tmp_path: Path) -> dict:
    """The Match Config that the benchmark prepares for Dynamo-RL on one case."""
    base = yaml.safe_load((ROOT / f"configs/60traces/{case}.yaml").read_text())
    policy = comparison_policy()
    job = {
        "id": f"{case}-rl",
        "case_id": case,
        "planner": "rl",
        "timeout_s": 60,
        "memory_gib": 8,
        "resources": prepare.case_resources(copy.deepcopy(base), policy),
    }
    config = prepare.make_config(base, job, policy, tmp_path / f"{case}.yaml", tmp_path)
    trace = tmp_path / "tiny.jsonl"
    trace.write_text(
        '{"timestamp":0,"input_length":16,"output_length":8,"hash_ids":[1]}\n'
    )
    for entry in config["evaluations"]["traces"]:
        if "path" in entry:
            entry["path"] = str(trace)
        else:
            entry["paths"] = [str(trace)]
    return config


def planner(case: str, tmp_path: Path):
    """Dynamo-RL as a replay of the benchmark's config would build it."""
    pytest.importorskip(
        "dynamo.planner.core.types",
        reason="building Dynamo-RL requires the optional Dynamo runtime",
    )
    resolved = parse_match_config(
        benchmark_config(case, tmp_path), source_path=tmp_path / f"{case}.yaml"
    )
    backend = resolved.backend
    (autoscaler,) = backend.autoscalers
    factory = match_runner._build_sim_factory(
        autoscaler,
        topology=backend.topology,
        feasible_targets=feasible_worker_targets(backend, autoscaler),
    )
    (profile,) = resolved.sla_profiles
    substrate = match_runner._sim_planner_config(
        backend,
        report_filename=tmp_path / "planner.html",
        profile=match_runner._to_slo_profile(profile),
    )
    return factory(SimpleNamespace(**substrate), None)


def telemetry(
    at: int,
    *,
    prefill: int | None = None,
    decode: int = 1,
    draining: int = 0,
    arriving: int = 0,
    waiting: int = 0,
    ttft_ms: float = 0.0,
    completed: int = 0,
    good: int = 0,
) -> dict:
    """One five-second sample; ``completed`` and ``good`` are totals since the start."""
    sample = {
        "kind": "periodic" if at else "baseline",
        "sampled_at_ms": at * 1000.0,
        "interval_start_ms": max(0, at - 5) * 1000.0,
        "traffic": {
            "duration_s": 5.0 if at else 0.0,
            "arriving_requests": arriving,
            "completed_requests": arriving,
            "avg_isl": 2000.0,
            "avg_osl": 300.0,
            "avg_ttft_ms": ttft_ms,
            "avg_itl_ms": 10.0,
            "ttft_count": arriving,
            "itl_count": arriving,
        },
        "completion_feedback": {"good_requests": good, "completed_requests": completed},
    }
    pools = (
        {"decode": decode}
        if prefill is None
        else {"prefill": prefill, "decode": decode}
    )
    for pool, workers in pools.items():
        sample[f"active_{pool}_ids"] = list(range(workers))
        sample[f"starting_{pool}_ids"] = []
        sample[f"draining_{pool}_ids"] = (
            list(range(workers, workers + draining)) if pool == "decode" else []
        )
        sample[f"router_pending_{pool}_requests"] = 0
        sample[f"{pool}_scheduler_metrics"] = [
            {
                "worker_id": worker,
                "waiting_requests": waiting,
                "running_requests": 8 if arriving else 0,
                "active_cache_usage": 0.5 if arriving else 0.0,
            }
            for worker in range(workers + len(sample[f"draining_{pool}_ids"]))
        ]
    return sample


def decide(engine, sample: dict) -> tuple[int | None, int]:
    """Deliver a sample, then tick at its instant; the fleet the planner asks for."""
    types = pytest.importorskip("dynamo.planner.core.types")
    engine.on_telemetry(sample)
    now = sample["sampled_at_ms"] / 1000
    prefill = len(sample.get("active_prefill_ids", []))
    decode = len(sample["active_decode_ids"])
    counts = types.WorkerCounts(
        ready_num_prefill=prefill,
        ready_num_decode=decode,
        expected_num_prefill=prefill,
        expected_num_decode=decode,
    )
    effects = asyncio.run(
        engine.tick(
            types.ScheduledTick(at_s=now, need_worker_states=True),
            types.TickInput(now_s=now, worker_counts=counts),
        )
    )
    assert effects.next_tick.at_s == now + 5
    return effects.scale_to.num_prefill, effects.scale_to.num_decode


def test_the_benchmark_prepares_dynamo_rl_without_settings(tmp_path):
    config = benchmark_config(AGGREGATED, tmp_path)
    (autoscaler,) = config["backend"]["autoscalers"]
    assert autoscaler == {
        "name": "Dynamo-RL",
        "type": "rl",
        "start": {"decode": 2},
        "config": {},
    }
    resolved = parse_match_config(config, source_path=tmp_path / "match.yaml")
    assert resolved.backend.autoscalers[0].config == {}


@pytest.mark.parametrize(
    "change, message",
    [
        (
            lambda c: c["backend"]["autoscalers"][0].update(config={"step": 1}),
            "Dynamo-RL has no settings",
        ),
        (
            lambda c: c["backend"]["replay"].update(telemetry_sample_interval_s=10),
            "requires 5-second replay telemetry",
        ),
        # A target the policy does not read, and one it reads left to a default.
        (
            lambda c: c["slo_profiles"][0].update(e2e_ms=30000),
            "requires ttft_ms and itl_ms",
        ),
        (
            lambda c: c["slo_profiles"][0].pop("itl_ms"),
            "requires ttft_ms and itl_ms",
        ),
    ],
)
def test_match_config_rejects_what_the_policy_does_not_read(tmp_path, change, message):
    config = benchmark_config(AGGREGATED, tmp_path)
    change(config)
    with pytest.raises(MatchConfigError, match=message):
        parse_match_config(config, source_path=tmp_path / "match.yaml")


def test_every_benchmark_case_is_one_the_policy_was_trained_for(tmp_path):
    """The planner refuses other cases, so a change of a case's limits shows here."""
    settings, policy = set(), comparison_policy()
    for case in CASES:
        base = yaml.safe_load((ROOT / f"configs/60traces/{case}.yaml").read_text())
        resources = prepare.case_resources(base, policy)
        profile = base["slo_profiles"][0]
        key = json.dumps(
            [resources, profile["ttft_ms"], profile["itl_ms"]], sort_keys=True
        )
        # Cases share limits; each distinct set is built once.
        if key not in settings:
            settings.add(key)
            planner(case, tmp_path)
    assert len(settings) > 1


def test_refuses_a_case_it_was_not_trained_for(tmp_path):
    rl = pytest.importorskip("autoscaling_arena.adapters.rl")
    with pytest.raises(ValueError, match="was not trained for this case"):
        rl.RLAutoscaler(
            mode="agg",
            feasible_targets=((0, 1), (0, 2)),
            gpu_budget=2,
            prefill_gpus=0,
            decode_gpus=1,
            slo_ttft_ms=300.0,
            slo_itl_ms=20.0,
        )


def test_aggregated_choices_stop_at_the_bounds_and_wait_for_draining_workers(tmp_path):
    engine = planner(AGGREGATED, tmp_path)  # one to five workers of 8 GPUs, 40 GPUs
    engine.on_telemetry(telemetry(0, decode=2))
    # Four more workers stop at the maximum of five, as do eight more.
    assert sorted(engine._choices().values()) == [(0, n) for n in range(1, 6)]
    engine.on_telemetry(telemetry(5, decode=4, draining=1))
    # The draining worker still holds its GPUs: no worker can be added.
    assert sorted(engine._choices().values()) == [(0, n) for n in range(1, 5)]


def test_disaggregated_choices_fit_the_gpu_budget_together(tmp_path):
    engine = planner(DISAGGREGATED, tmp_path)  # 8 GPUs a worker, 40 GPUs
    engine.on_telemetry(telemetry(0, prefill=1, decode=1))
    assert sorted(engine._choices().values()) == sorted(
        (p, d) for p in (1, 2, 3) for d in (1, 2, 3) if p + d <= 5
    )


# The inputs that the policy's training computes from the three samples below,
# for an aggregated and a disaggregated case, and the fleet it then asks for.
TRAINED = (
    (
        "A-HT-L02",
        # fmt: off
        (0.67131, 0.91385, 0.82325, 0.0, 0.98983, 0.5, 0.0, 0.0, 0.0, 0.0, 0.15789,
         0.15789, 0.0, 0.05263, 1.0, 1.0, 0.0, 1.0, 0.0, 0.88928, 0.0, 0.0, 0.0, 0.0,
         1.1, 0.0, 1.0, 1.09861, 0.18232, 1.0, 1.0, 0.84248, 1.04554, 1.04554, 0.0,
         0.49174, 1.0, 0.0, 1.0, 0.35245, 0.09327, 0.0, 0.69315, 0.69315, 0.0, 0.85678,
         0.0, 1.0, 0.90654, 0.21053, 0.0, 0.0, 0.0, 0.0, 0.39648, 0.39648, 0.0, 0.19824),
        # fmt: on
        None,
        (None, 7),
    ),
    (
        "D-HT-L02",
        # fmt: off
        (0.67131, 0.91385, 0.82325, 0.98983, 0.98983, 0.5, 0.22222, 0.22222, 0.0, 0.0,
         0.16667, 0.16667, 0.0, 0.05556, 1.0, 1.0, 1.0, 1.0, 0.88928, 0.88928, 0.0, 0.0,
         0.0, 0.0, 1.1, 0.0, 1.0, 1.09861, 0.18232, 1.0, 1.0, 0.84248, 1.04554, 1.04554,
         0.0, 0.49174, 1.0, 0.0, 1.0, 0.35245, 0.09327, 1.0, 0.69315, 0.69315, 0.84211,
         0.84211, 1.0, 1.0, 0.90654, 0.42105, 0.4603, 0.4603, 0.0, 0.0, 0.39648, 0.39648,
         0.0, 0.19824),
        # fmt: on
        4,
        (4, 3),
    ),
)


@pytest.mark.parametrize(
    "case, inputs, prefill, fleet", TRAINED, ids=[row[0] for row in TRAINED]
)
def test_inputs_and_decision_are_those_of_the_training(
    tmp_path, case, inputs, prefill, fleet
):
    """A changed input would silently give the policy data it was not trained on."""
    engine = planner(case, tmp_path)
    decide(engine, telemetry(0, prefill=prefill, decode=2))
    decide(
        engine,
        telemetry(
            5,
            prefill=prefill,
            decode=2,
            arriving=40,
            waiting=3,
            ttft_ms=900.0,
            completed=40,
            good=30,
        ),
    )
    overloaded = telemetry(
        10,
        prefill=prefill,
        decode=3,
        draining=1,
        arriving=60,
        waiting=12,
        ttft_ms=4000.0,
        completed=100,
        good=50,
    )
    assert decide(engine, overloaded) == fleet
    assert engine._inputs.tolist() == pytest.approx(list(inputs), abs=1e-5)


def test_reads_every_sample_in_order_and_decides_on_the_current_one(tmp_path):
    engine = planner(AGGREGATED, tmp_path)
    decide(engine, telemetry(0, decode=2))
    with pytest.raises(ValueError, match="every five-second telemetry sample"):
        engine.on_telemetry(telemetry(15, decode=2))
    types = pytest.importorskip("dynamo.planner.core.types")
    late = types.TickInput(
        now_s=5.0,
        worker_counts=types.WorkerCounts(ready_num_decode=2, expected_num_decode=2),
    )
    tick = types.ScheduledTick(at_s=5.0, need_worker_states=True)
    with pytest.raises(ValueError, match="telemetry sample of the same instant"):
        asyncio.run(engine.tick(tick, late))
