# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml
from autoscaling_arena.match_config import (
    MatchConfigError,
    feasible_worker_targets,
    parse_match_config,
)

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "prepare_comparison", ROOT / "scripts/prepare_comparison.py"
)
prepare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare)
RUN_SPEC = importlib.util.spec_from_file_location(
    "run_comparison", ROOT / "scripts/run_comparison.py"
)
run = importlib.util.module_from_spec(RUN_SPEC)
RUN_SPEC.loader.exec_module(run)
# The launcher's own measurement, which the fixture below replaces.
measured_replay_memory_gib = run.replay_memory_gib

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]


@pytest.fixture(autouse=True)
def stand_in_replays_hold_no_memory(monkeypatch):
    """The replays of these tests are stand-ins without a process to measure."""
    monkeypatch.setattr(run, "replay_memory_gib", lambda process: 0.0)


@pytest.fixture
def campaign():
    catalog = json.loads((ROOT / "configs/60traces/catalog.json").read_text())
    policy = yaml.safe_load((ROOT / "configs/60traces/comparison.yaml").read_text())
    references = [
        {
            "benchmark_id": c["case_id"],
            "trace_sha256": c["trace_sha256"],
            "peak_rss_gib": 3,
            "simulation_wall_s": 60,
        }
        for c in catalog["cases"]
    ]
    policy["parallel"].update(
        physical_cores=32,
        memory_gib=256,
        reserve_cores=2,
        reserve_memory_gib=32,
        cores_per_run=2,
        max_parallel_runs=4,
        exclusive_at_memory_gib=64,
    )
    policy["parallel"]["thread_environment"].update(
        RAYON_NUM_THREADS="2", TOKIO_WORKER_THREADS="2"
    )
    planner_configs = prepare.load_planner_configs(policy, ROOT / "configs/60traces")
    autoscaler_configs = prepare.load_autoscaler_configs(
        policy, ROOT / "configs/60traces"
    )
    jobs = prepare.build_jobs(
        catalog, references, policy, planner_configs, autoscaler_configs
    )
    return jobs, policy


def test_selection_covers_all_six_planners_without_paid_jev(campaign):
    jobs, policy = campaign
    assert Counter(j["planner"] for j in jobs) == {
        "mpc": 60,
        "planner": 60,
        "keda": 60,
        "reactive": 60,
        "static": 60,
        "knowline31b": 60,
    }
    assert Counter(j["group"] for j in jobs) == {
        "A-HT": 90,
        "A-LC": 90,
        "D-HT": 90,
        "D-LC": 90,
    }
    assert sum(j["max_calls"] for j in jobs) == 60 * policy["knowline"]["max_calls"]
    batches, blocked = prepare.schedule_batches(jobs, policy["parallel"])
    assert not blocked
    assert sorted(j["id"] for b in batches for j in b) == sorted(j["id"] for j in jobs)
    for batch in batches:
        assert len(batch) <= policy["parallel"]["max_parallel_runs"]
        assert sum(j["planner"] == "knowline31b" for j in batch) <= 1


def test_all_generated_configs_preserve_each_cases_gpu_budget(
    campaign, tmp_path, monkeypatch
):
    jobs, policy = campaign
    monkeypatch.syspath_prepend(str(ROOT / "leaderboards/60traces"))
    served = importlib.import_module("build_leaderboards").KNOWLINE_SERVED_REVISION
    fixture = tmp_path / "tiny.jsonl"
    fixture.write_text(
        '{"timestamp":0,"input_length":16,"output_length":8,"hash_ids":[1]}\n'
    )
    for job in jobs:
        base = yaml.safe_load(
            (ROOT / f"configs/60traces/{job['case_id']}.yaml").read_text()
        )
        path = tmp_path / "configs" / f"{job['id']}.yaml"
        config = prepare.make_config(base, job, policy, path, tmp_path)
        trace = config["evaluations"]["traces"][0]
        if "path" in trace:
            trace["path"] = str(fixture)
        else:
            trace["paths"] = [str(fixture)]
        resolved = parse_match_config(config, source_path=path)
        scaler = resolved.backend.autoscalers[0]
        assert resolved.backend.gpu_budget == base["backend"]["gpu_budget"] + 24
        assert "plus 3 × the largest per-worker GPU cost" in config["description"]
        assert resolved.labels["resource_policy"] == "baseline-plus-3-max-workers"
        assert resolved.expected_runs == 1
        assert resolved.execution.max_parallel_runs == 1
        assert resolved.backend.replay.request_capture == "jsonl"
        # Full traces keep no per-tick planner charts; other matches keep them.
        assert resolved.backend.replay.planner_details is False
        assert resolved.backend.planner_config["report_interval_hours"] is None
        # The whole offered window is scored, with the last fleet charged to its end.
        (planned,) = resolved.iter_runs()
        assert planned.measurement_window["idle_tail_policy"] == "hold_final"
        assert resolved.execution.timeout_s == job["timeout_s"]
        assert resolved.execution.max_memory_mb == (job["memory_gib"] - 1) * 1024
        # Only a planner that changes the fleet is held to the worker limits.
        assert (resolved.backend.worker_limits is None) == (job["planner"] == "static")
        if job["planner"] == "static":
            assert scaler.type == "static"
            assert resolved.backend.replay.telemetry_sample_interval_s == 5
            assert all(
                scaler.config[k] == v
                for k, v in base["backend"]["autoscalers"][0]["config"].items()
            )
            continue
        if job["planner"] == "knowline31b":
            assert scaler.type == "jev" and scaler.name == "KnowLine-31B"
            assert scaler.config["provider"] == "self_hosted"
            assert resolved.labels["model_revision"] == policy["knowline"]["revision"]
            # Publication accepts a new run only at the revision it validates.
            assert policy["knowline"]["revision"] == served
        targets = feasible_worker_targets(resolved.backend, scaler)
        p_cost = (
            resolved.backend.engines.prefill.num_gpus if scaler.start.prefill else 0
        )
        d_cost = (
            resolved.backend.engines.decode or resolved.backend.engines.aggregate
        ).num_gpus
        assert targets
        assert all(
            p * p_cost + d * d_cost <= resolved.backend.gpu_budget
            and 1 <= p + d <= job["resources"]["worker_limits"]["max_total"]
            for p, d in targets
        )
        assert len(targets) >= 1
        assert len(targets) == job["resources"]["feasible_fleet_count"]
        if job["planner"] == "mpc":
            assert scaler.config["cold_start_s"] == 0
            assert scaler.config["slo_ttft_ms"] == base["slo_profiles"][0]["ttft_ms"]
            model = scaler.config["forward_model"]
            if job["group"] == "D-LC":
                assert model["config"]["worker_type"] == "prefill"
                assert model["config"]["tp"] == 4
                assert model["decode_config"]["worker_type"] == "decode"
                assert model["decode_config"]["tp"] == 8
            elif job["group"].startswith("A"):
                assert model["config"] == model["decode_config"]
        if job["planner"] == "knowline31b":
            assert scaler.config["max_calls"] == policy["knowline"]["max_calls"]


def test_batches_respect_memory_cpu_exclusivity_and_report_oversized_jobs(campaign):
    jobs, policy = campaign
    selected = [dict(j) for j in jobs[:5]]
    selected[0].update(memory_gib=174, exclusive=True)
    selected[1].update(memory_gib=300, exclusive=True)
    selected[2].update(memory_gib=30)
    selected[3].update(memory_gib=30)
    parallel = {**policy["parallel"], "physical_cores": 6}
    batches, blocked = prepare.schedule_batches(selected, parallel)
    assert [j["id"] for j in blocked] == [selected[1]["id"]]
    for batch in batches:
        assert sum(j["memory_gib"] for j in batch) <= 224
        assert sum(j["cores"] for j in batch) <= 4
        if any(j["exclusive"] for j in batch):
            assert len(batch) == 1


def test_launcher_rejects_duplicated_jobs_and_config_drift(campaign, tmp_path):
    jobs, policy = campaign
    jobs = [dict(jobs[0])]
    path = tmp_path / "match.yaml"
    path.write_text("first config")
    jobs[0].update(
        config=path.name, config_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
    )
    plan = {
        "jobs": jobs,
        "policy": policy,
        "batches": [[jobs[0]["id"]]],
        "blocked_jobs": [],
    }
    run.validate_plan(plan, tmp_path)
    plan["batches"].append([jobs[0]["id"]])
    with pytest.raises(ValueError, match="more than one batch"):
        run.validate_plan(plan, tmp_path)
    plan["batches"].pop()
    path.write_text("changed config")
    with pytest.raises(ValueError, match="config changed"):
        run.validate_plan(plan, tmp_path)


def test_launcher_rejects_a_memory_oversubscribed_batch(campaign, tmp_path):
    jobs, policy = campaign
    jobs = [dict(j) for j in jobs[:4]]
    for job in jobs:
        job.update(memory_gib=60)
    plan = {
        "jobs": jobs,
        "policy": policy,
        "batches": [[j["id"] for j in jobs]],
        "blocked_jobs": [],
    }
    with pytest.raises(ValueError, match="batch exceeds"):
        run.validate_plan(plan, tmp_path)


def test_linux_launcher_assigns_disjoint_cores_and_caps_threads(
    campaign, tmp_path, monkeypatch
):
    jobs, policy = campaign
    jobs = [dict(j) for j in jobs[:2]]
    for job in jobs:
        job.update(config=f"{job['id']}.yaml", session=f"sessions/{job['id']}")
    plan = {
        "jobs": jobs,
        "policy": policy,
        "batches": [[j["id"] for j in jobs]],
        "blocked_jobs": [],
    }
    monkeypatch.setattr(run.sys, "platform", "linux")
    monkeypatch.setattr(run, "physical_cpu_ids", lambda: list(range(0, 64, 2)))
    monkeypatch.setattr(run, "cpu_capacity", lambda cpus: len(cpus))
    monkeypatch.setattr(run, "memory_capacity", lambda: (256, 240))
    monkeypatch.setattr(run.shutil, "which", lambda name: "/usr/bin/taskset")
    monkeypatch.setattr(
        run.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(total=256 * 1024**3, available=240 * 1024**3),
    )
    calls = []

    def fake_popen(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, poll=lambda: 0)

    monkeypatch.setattr(run.subprocess, "Popen", fake_popen)
    assert run.execute(plan, tmp_path) == 0
    assert [command[2] for command, _ in calls] == ["0,2", "4,6"]
    assert all(kwargs["env"]["OPENBLAS_NUM_THREADS"] == "1" for _, kwargs in calls)
    # The cases pin an engine version that the simulator answers for on request.
    assert all(
        kwargs["env"]["AIC_ALLOW_UNLISTED_VERSIONS"] == "1" for _, kwargs in calls
    )
    assert (
        len({command[command.index("--session-dir") + 1] for command, _ in calls}) == 2
    )


def test_linux_launcher_refuses_insufficient_available_memory(
    campaign, tmp_path, monkeypatch
):
    jobs, policy = campaign
    job = dict(jobs[0], memory_gib=174)
    plan = {
        "jobs": [job],
        "policy": policy,
        "batches": [[job["id"]]],
        "blocked_jobs": [],
    }
    monkeypatch.setattr(run.sys, "platform", "linux")
    monkeypatch.setattr(run, "physical_cpu_ids", lambda: list(range(32)))
    monkeypatch.setattr(run, "cpu_capacity", lambda cpus: len(cpus))
    monkeypatch.setattr(run, "memory_capacity", lambda: (256, 200))
    monkeypatch.setattr(run.shutil, "which", lambda name: "/usr/bin/taskset")
    monkeypatch.setattr(
        run.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(total=256 * 1024**3, available=200 * 1024**3),
    )
    with pytest.raises(RuntimeError, match="requires 206 GiB available"):
        run.execute(plan, tmp_path)


def test_container_limits_override_vm_resources(tmp_path, monkeypatch):
    monkeypatch.setattr(
        run.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(total=32 * 1024**3, available=30 * 1024**3),
    )
    (tmp_path / "memory.max").write_text(str(28 * 1024**3))
    (tmp_path / "memory.current").write_text(str(6 * 1024**3))
    (tmp_path / "memory.stat").write_text(f"inactive_file {2 * 1024**3}\n")
    (tmp_path / "cpu.max").write_text("600000 100000")
    assert run.memory_capacity([tmp_path]) == (28, 24)
    assert run.cpu_capacity(list(range(18)), [tmp_path]) == 6
    assert run.cpu_capacity([0, 1], [tmp_path]) == 2
    (tmp_path / "memory.max").write_text("max")
    (tmp_path / "cpu.max").write_text("max 100000")
    assert run.memory_capacity([tmp_path]) == (32, 30)
    assert run.cpu_capacity(list(range(18)), [tmp_path]) == 18


def test_limits_of_the_launchers_cgroup_and_its_ancestors_apply(tmp_path, monkeypatch):
    monkeypatch.setattr(
        run.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(total=256 * 1024**3, available=240 * 1024**3),
    )
    # The mount is the root of the hierarchy, which has no limit files.
    mount = tmp_path / "cgroup"
    job, step = mount / "job", mount / "job/step"
    step.mkdir(parents=True)
    membership = tmp_path / "membership"
    membership.write_text("0::/job/step\n")
    (job / "memory.max").write_text(str(32 * 1024**3))
    (job / "memory.current").write_text(str(8 * 1024**3))
    (job / "memory.stat").write_text(f"inactive_file {1024**3}\n")
    (job / "cpu.max").write_text("400000 100000")
    (step / "memory.max").write_text("max")
    (step / "cpu.max").write_text("max 100000")
    chain = run.launcher_cgroups(mount, membership)
    assert chain == [step, job, mount]
    assert run.memory_capacity(chain) == (32, 25)
    assert run.cpu_capacity(list(range(32)), chain) == 4
    # Without arguments the capacities are those of the launcher's own cgroups.
    monkeypatch.setattr(run, "launcher_cgroups", lambda: chain)
    assert run.memory_capacity() == (32, 25)
    assert run.cpu_capacity(list(range(32))) == 4
    # The tightest limit of the chain applies.
    (step / "memory.max").write_text(str(16 * 1024**3))
    (step / "memory.current").write_text(str(2 * 1024**3))
    (step / "memory.stat").write_text("inactive_file 0\n")
    (step / "cpu.max").write_text("200000 100000")
    assert run.memory_capacity() == (16, 14)
    assert run.cpu_capacity(list(range(32))) == 2


@pytest.mark.parametrize(
    "membership",
    ["0::/\n", "7:memory:/job\n", "0::/../job\n", "0::/missing\n", None],
    ids=["own_namespace", "cgroup_v1", "outside_the_mount", "not_mounted", "no_file"],
)
def test_the_cgroup_mount_stands_for_a_membership_outside_it(tmp_path, membership):
    mount = tmp_path / "cgroup"
    (mount / "job").mkdir(parents=True)
    (tmp_path / "job").mkdir()
    path = tmp_path / "membership"
    if membership is not None:
        path.write_text(membership)
    assert run.launcher_cgroups(mount, path) == [mount]


@pytest.mark.parametrize("rolling", [False, True])
def test_resume_runs_only_pending_selected_planners_and_keeps_failures(
    campaign, tmp_path, monkeypatch, rolling
):
    jobs, policy = campaign
    selected = [
        dict(job, config=f"{job['id']}.yaml", session=f"sessions/{job['id']}")
        for job in jobs
        if job["case_id"] == "A-HT-S05"
    ]
    states = {j["id"]: "pending" for j in selected}
    states[selected[0]["id"]] = "completed"
    states[selected[1]["id"]] = "failed"
    (tmp_path / "status.json").write_text(
        json.dumps({"jobs": states, "pending_resources": []})
    )
    plan = {
        "jobs": selected,
        "policy": policy,
        "batches": [[j["id"]] for j in selected],
        "blocked_jobs": [],
    }
    monkeypatch.setattr(run.sys, "platform", "linux")
    monkeypatch.setattr(run, "physical_cpu_ids", lambda: list(range(32)))
    monkeypatch.setattr(run, "cpu_capacity", lambda cpus: len(cpus))
    monkeypatch.setattr(run, "memory_capacity", lambda: (256, 240))
    monkeypatch.setattr(run.shutil, "which", lambda name: "/usr/bin/taskset")
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    commands = []

    def launch(command, **kwargs):
        commands.append(command)
        code = 1 if len(commands) == 1 else 0
        return SimpleNamespace(returncode=code, poll=lambda: code)

    monkeypatch.setattr(run.subprocess, "Popen", launch)
    assert (
        run.execute(
            plan,
            tmp_path,
            resume_pending=True,
            planners={"mpc", "planner", "keda", "reactive"},
            keep_going=True,
            rolling=rolling,
        )
        == 1
    )
    after = json.loads((tmp_path / "status.json").read_text())["jobs"]
    assert len(commands) == 2
    assert after[selected[0]["id"]] == "completed"
    assert after[selected[1]["id"]] == "failed"
    assert after[selected[2]["id"]] == "failed"
    assert after[selected[3]["id"]] == "completed"
    assert after[selected[4]["id"]] == "pending"
    assert (
        run.execute(
            plan,
            tmp_path,
            resume_pending=True,
            planners={"mpc", "planner", "keda", "reactive"},
            keep_going=True,
            rolling=rolling,
        )
        == 1
    )
    assert len(commands) == 2  # Neither failures nor completed runs are retried.


def _resumable_plan(campaign, tmp_path, monkeypatch, states):
    """Two jobs of one case with a saved status, on a host that fits them."""
    jobs, policy = campaign
    selected = [
        dict(job, config=f"{job['id']}.yaml", session=f"sessions/{job['id']}")
        for job in jobs
        if job["case_id"] == "A-HT-S05"
    ][:2]
    (tmp_path / "status.json").write_text(
        json.dumps(
            {
                "jobs": {j["id"]: state for j, state in zip(selected, states)},
                "pending_resources": [],
            }
        )
    )
    monkeypatch.setattr(run.sys, "platform", "linux")
    monkeypatch.setattr(run, "physical_cpu_ids", lambda: list(range(32)))
    monkeypatch.setattr(run, "cpu_capacity", lambda cpus: len(cpus))
    monkeypatch.setattr(run, "memory_capacity", lambda: (256, 240))
    monkeypatch.setattr(run.shutil, "which", lambda name: "/usr/bin/taskset")
    plan = {
        "jobs": selected,
        "policy": policy,
        "batches": [[j["id"]] for j in selected],
        "blocked_jobs": [],
    }
    return plan, selected


@pytest.mark.parametrize("rolling", [False, True])
@pytest.mark.parametrize("left", ["running", "interrupted"])
def test_resume_returns_the_jobs_of_a_stopped_launcher_to_the_queue(
    campaign, tmp_path, monkeypatch, rolling, left
):
    plan, selected = _resumable_plan(
        campaign, tmp_path, monkeypatch, [left, "completed"]
    )
    unfinished = selected[0]
    partial = tmp_path / unfinished["session"] / "partial.jsonl"
    partial.parent.mkdir(parents=True)
    partial.write_text("half a replay")
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / f"{unfinished['id']}.log").write_text("stopped here")
    monkeypatch.setattr(run.psutil, "process_iter", lambda attrs: [])
    commands = []

    def launch(command, **kwargs):
        commands.append(command)
        # The replay starts again from an empty session.
        assert not partial.exists()
        return SimpleNamespace(returncode=0, poll=lambda: 0)

    monkeypatch.setattr(run.subprocess, "Popen", launch)
    assert run.execute(plan, tmp_path, resume_pending=True, rolling=rolling) == 0
    after = json.loads((tmp_path / "status.json").read_text())["jobs"]
    assert set(after.values()) == {"completed"}
    assert len(commands) == 1 and str(tmp_path / unfinished["session"]) in commands[0]


def test_resume_leaves_a_replay_that_is_still_alive(campaign, tmp_path, monkeypatch):
    plan, selected = _resumable_plan(
        campaign, tmp_path, monkeypatch, ["running", "pending"]
    )
    session = tmp_path / selected[0]["session"]
    session.mkdir(parents=True)
    alive = SimpleNamespace(pid=4242, info={"cmdline": ["python", str(session)]})
    monkeypatch.setattr(run.psutil, "process_iter", lambda attrs: [alive])
    monkeypatch.setattr(run.subprocess, "Popen", Mock())
    with pytest.raises(ValueError, match="still has a live replay"):
        run.execute(plan, tmp_path, resume_pending=True, rolling=True)
    assert session.exists()
    run.subprocess.Popen.assert_not_called()


@pytest.mark.timeout(30)
@pytest.mark.parametrize("rolling", [False, True])
def test_a_stopped_launcher_stops_its_replays_and_records_them(
    campaign, tmp_path, monkeypatch, rolling
):
    plan, selected = _resumable_plan(
        campaign, tmp_path, monkeypatch, ["pending", "completed"]
    )
    (tmp_path / "status.json").unlink()
    stopped = []
    monkeypatch.setattr(run, "stop_process", stopped.append)
    polls = iter([KeyboardInterrupt()])

    def poll():
        for stop in polls:
            raise stop
        return None

    process = SimpleNamespace(returncode=None, poll=poll)
    monkeypatch.setattr(run.subprocess, "Popen", lambda command, **kwargs: process)
    monkeypatch.setattr(run.time, "sleep", lambda seconds: None)
    with pytest.raises(KeyboardInterrupt):
        run.execute(plan, tmp_path, rolling=rolling)
    after = json.loads((tmp_path / "status.json").read_text())["jobs"]
    assert after[selected[0]["id"]] == "interrupted"
    assert "running" not in after.values()
    # Every replay that was started is stopped: one per batch, both when rolling.
    assert len(stopped) == (2 if rolling else 1)
    assert all(item is process for item in stopped)


@pytest.mark.timeout(30)
@pytest.mark.parametrize("rolling", [False, True])
def test_a_launch_that_fails_part_way_is_returned_to_the_queue(
    campaign, tmp_path, monkeypatch, rolling
):
    plan, selected = _resumable_plan(
        campaign, tmp_path, monkeypatch, ["pending", "pending"]
    )
    (tmp_path / "status.json").unlink()
    first = selected[0]
    log = tmp_path / "logs" / f"{first['id']}.log"

    def refuse(command, **kwargs):
        assert log.exists()
        raise OSError("cannot start a process")

    monkeypatch.setattr(run.subprocess, "Popen", refuse)
    with pytest.raises(OSError, match="cannot start a process"):
        run.execute(plan, tmp_path, rolling=rolling)
    after = json.loads((tmp_path / "status.json").read_text())["jobs"]
    assert after == {first["id"]: "interrupted", selected[1]["id"]: "pending"}
    # The log that the failed launch left does not block the next one.
    monkeypatch.setattr(run.psutil, "process_iter", lambda attrs: [])
    commands = []

    def launch(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0, poll=lambda: 0)

    monkeypatch.setattr(run.subprocess, "Popen", launch)
    assert run.execute(plan, tmp_path, resume_pending=True, rolling=rolling) == 0
    after = json.loads((tmp_path / "status.json").read_text())["jobs"]
    assert set(after.values()) == {"completed"} and len(commands) == 2


def _stop_while_one_replay_runs(campaign, tmp_path, monkeypatch, rolling, exits):
    """Two replays of one batch: the first has exited, then the launcher stops.

    ``exits`` are the answers of the second replay to each look at it.
    """
    plan, selected = _resumable_plan(
        campaign, tmp_path, monkeypatch, ["pending", "pending"]
    )
    (tmp_path / "status.json").unlink()
    plan["batches"] = [[job["id"] for job in selected]]
    monkeypatch.setattr(run, "stop_process", lambda process: None)
    answers = iter(exits)
    processes = iter(
        [
            SimpleNamespace(returncode=0, poll=lambda: 0),
            SimpleNamespace(returncode=None, poll=lambda: next(answers)),
        ]
    )
    monkeypatch.setattr(
        run.subprocess, "Popen", lambda command, **kwargs: next(processes)
    )

    def stop(seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(run.time, "sleep", stop)
    with pytest.raises(KeyboardInterrupt):
        run.execute(plan, tmp_path, rolling=rolling)
    after = json.loads((tmp_path / "status.json").read_text())["jobs"]
    return [after[job["id"]] for job in selected]


@pytest.mark.timeout(30)
@pytest.mark.parametrize("rolling", [False, True])
def test_a_stopped_launcher_keeps_the_outcome_of_a_replay_that_exited(
    campaign, tmp_path, monkeypatch, rolling
):
    # A batch looks at its replays before it waits; a rolling launcher only
    # when it stops, here.
    exits = [None] if rolling else [None, None]
    assert _stop_while_one_replay_runs(
        campaign, tmp_path, monkeypatch, rolling, exits
    ) == ["completed", "interrupted"]


@pytest.mark.timeout(30)
def test_a_stopped_launcher_looks_once_more_for_replays_that_exited(
    campaign, tmp_path, monkeypatch
):
    # The second replay exits between the last look at it and the stop.
    assert _stop_while_one_replay_runs(
        campaign, tmp_path, monkeypatch, False, [None, 1]
    ) == ["completed", "failed"]


def test_a_plan_that_was_launched_needs_the_resume_flag(
    campaign, tmp_path, monkeypatch
):
    plan, _ = _resumable_plan(campaign, tmp_path, monkeypatch, ["pending", "pending"])
    with pytest.raises(ValueError, match="--resume-pending"):
        run.execute(plan, tmp_path, rolling=True)


def test_oversized_cases_remain_pending_when_partial_execution_is_explicit(
    campaign, tmp_path, monkeypatch
):
    _, policy = campaign
    plan = {"jobs": [], "policy": policy, "batches": [], "blocked_jobs": ["large-case"]}
    monkeypatch.setattr(run.sys, "platform", "linux")
    monkeypatch.setattr(run, "physical_cpu_ids", lambda: list(range(32)))
    monkeypatch.setattr(run, "cpu_capacity", lambda cpus: len(cpus))
    monkeypatch.setattr(run, "memory_capacity", lambda: (256, 240))
    monkeypatch.setattr(run.shutil, "which", lambda name: "/usr/bin/taskset")
    with pytest.raises(ValueError, match="allow-blocked"):
        run.execute(plan, tmp_path)
    assert run.execute(plan, tmp_path, allow_blocked=True) == 0
    assert json.loads((tmp_path / "status.json").read_text())["pending_resources"] == [
        "large-case"
    ]


def test_rolling_selection_enforces_reservations_and_prefers_other_cases(campaign):
    jobs, policy = campaign
    parallel = {
        **policy["parallel"],
        "physical_cores": 6,
        "reserve_cores": 0,
        "memory_gib": 28,
        "reserve_memory_gib": 2,
        "max_parallel_runs": 3,
    }
    base = dict(jobs[0], memory_gib=8, cores=2, exclusive=False)
    active = dict(base, id="active", case_id="case-a", planner="knowline31b")
    same = dict(base, id="same", case_id="case-a")
    other = dict(base, id="other", case_id="case-b")
    another_model = dict(other, id="model", planner="knowline31b")
    large = dict(other, id="large", memory_gib=26, exclusive=True)
    assert run.choose_rolling_job([same, other], [active], parallel, 20) == other
    assert (
        run.choose_rolling_job([another_model, large], [active], parallel, 20) is None
    )
    assert run.choose_rolling_job([other], [active, same, base], parallel, 20) is None
    assert run.choose_rolling_job([other], [large], parallel, 20) is None
    assert run.choose_rolling_job([other], [], parallel, 9) is None
    assert run.choose_rolling_job([large], [], parallel, 30) == large
    crowded = [dict(active, memory_gib=19)]
    assert run.choose_rolling_job([other], crowded, parallel, 20) is None


@pytest.mark.timeout(10)
def test_rolling_refills_a_finished_slot_before_other_jobs_finish(
    campaign, tmp_path, monkeypatch
):
    jobs, policy = campaign
    policy = {
        **policy,
        "parallel": {
            **policy["parallel"],
            "physical_cores": 6,
            "reserve_cores": 0,
            "memory_gib": 28,
            "reserve_memory_gib": 2,
            "max_parallel_runs": 3,
        },
    }
    selected = [
        dict(
            jobs[0],
            id=name,
            case_id=name,
            memory_gib=8,
            cores=2,
            exclusive=False,
            config=f"{name}.yaml",
            session=f"sessions/{name}",
        )
        for name in ("a", "b", "c", "d")
    ]
    plan = {
        "jobs": selected,
        "policy": policy,
        "batches": [[job["id"]] for job in selected],
        "blocked_jobs": [],
    }
    monkeypatch.setattr(run.sys, "platform", "linux")
    monkeypatch.setattr(run, "physical_cpu_ids", lambda: list(range(6)))
    monkeypatch.setattr(run, "cpu_capacity", lambda cpus: len(cpus))
    monkeypatch.setattr(run, "memory_capacity", lambda: (30, 28))
    monkeypatch.setattr(run.shutil, "which", lambda name: "/usr/bin/taskset")
    clock = [0]
    launches = []

    def advance(_):
        clock[0] += 1

    def launch(command, **kwargs):
        name = Path(command[5]).stem
        launches.append((name, clock[0], command[2]))
        finish = clock[0] + {"a": 3, "b": 1, "c": 2, "d": 1}[name]
        return SimpleNamespace(
            returncode=0, poll=lambda: 0 if clock[0] >= finish else None
        )

    monkeypatch.setattr(run.time, "sleep", advance)
    monkeypatch.setattr(run.subprocess, "Popen", launch)
    assert run.execute(plan, tmp_path, rolling=True) == 0
    assert launches == [
        ("a", 0, "0,1"),
        ("b", 0, "2,3"),
        ("c", 0, "4,5"),
        ("d", 1, "2,3"),
    ]
    assert set(json.loads((tmp_path / "status.json").read_text())["jobs"].values()) == {
        "completed"
    }


@pytest.mark.timeout(10)
def test_rolling_admission_counts_memory_that_active_replays_will_still_take(
    campaign, tmp_path, monkeypatch
):
    jobs, policy = campaign
    policy = {
        **policy,
        "parallel": {
            **policy["parallel"],
            "physical_cores": 4,
            "reserve_cores": 0,
            "memory_gib": 100,
            "reserve_memory_gib": 10,
            "max_parallel_runs": 2,
        },
    }
    selected = [
        dict(
            jobs[0],
            id=name,
            case_id=name,
            memory_gib=20,
            cores=2,
            exclusive=False,
            config=f"{name}.yaml",
            session=f"sessions/{name}",
        )
        for name in ("a", "b")
    ]
    plan = {
        "jobs": selected,
        "policy": policy,
        "batches": [[job["id"]] for job in selected],
        "blocked_jobs": [],
    }
    monkeypatch.setattr(run.sys, "platform", "linux")
    monkeypatch.setattr(run, "physical_cpu_ids", lambda: list(range(4)))
    monkeypatch.setattr(run, "cpu_capacity", lambda cpus: len(cpus))
    monkeypatch.setattr(run.shutil, "which", lambda name: "/usr/bin/taskset")
    # Other processes hold 51 GiB of the host's 100 GiB.
    resident = {}
    monkeypatch.setattr(
        run, "memory_capacity", lambda: (100, 49 - sum(resident.values()))
    )
    monkeypatch.setattr(run, "replay_memory_gib", lambda process: resident[process.id])
    clock = [0]
    launches = []

    def advance(_):
        clock[0] += 1

    def launch(command, **kwargs):
        name = Path(command[5]).stem
        launches.append((name, clock[0]))
        # A replay starts empty and grows to its reservation.
        resident[name] = 0
        finish = clock[0] + 2

        def poll():
            if clock[0] < finish:
                resident[name] = 20
                return None
            resident.pop(name, None)
            return 0

        return SimpleNamespace(id=name, returncode=0, poll=poll)

    monkeypatch.setattr(run.time, "sleep", advance)
    monkeypatch.setattr(run.subprocess, "Popen", launch)
    assert run.execute(plan, tmp_path, rolling=True) == 0
    # Both reservations with the reserve need 50 GiB: b waits for a to finish.
    assert launches == [("a", 0), ("b", 2)]


@pytest.mark.parametrize(
    "resident_before,available,resident_after,uncommitted",
    [
        # Stable: 49 GiB free, of which the replay will still take 20.
        (0, 49, 0, 29),
        # Grown by 20 GiB between the readings: that memory is no longer free
        # and must not be credited against the reservation as well.
        (0, 29, 20, 9),
        (0, 49, 20, 29),
        # Shrunk between the readings: it will take its reservation again.
        (20, 49, 0, 29),
    ],
)
def test_memory_a_replay_takes_between_two_readings_is_not_free_twice(
    monkeypatch, resident_before, available, resident_after, uncommitted
):
    readings = iter([resident_before, resident_after])
    monkeypatch.setattr(run, "replay_memory_gib", lambda process: next(readings))
    monkeypatch.setattr(run, "memory_capacity", lambda: (100, available))
    active = [({"memory_gib": 20}, SimpleNamespace())]
    assert run.uncommitted_memory_gib(active) == uncommitted


def test_a_page_shared_by_runner_and_worker_is_counted_once(monkeypatch):
    gib = 1024**3

    def member(rss, pss=None, error=None):
        def full():
            if error is not None:
                raise error
            # Without a proportional size the system's record has no `pss`.
            return SimpleNamespace(**({} if pss is None else {"pss": pss}))

        return SimpleNamespace(
            memory_full_info=full, memory_info=lambda: SimpleNamespace(rss=rss)
        )

    # Runner and worker both map 2 GiB: each has it in its resident set.
    worker = member(rss=10 * gib, pss=9 * gib)
    runner = member(rss=3 * gib, pss=2 * gib)
    runner.children = lambda recursive: [worker]
    monkeypatch.setattr(run.psutil, "Process", lambda pid: runner)
    assert measured_replay_memory_gib(SimpleNamespace(pid=1)) == 11
    # Where no proportional size is reported or readable, the resident set.
    assert run.process_memory_bytes(member(rss=3 * gib)) == 3 * gib
    denied = member(rss=3 * gib, error=run.psutil.AccessDenied())
    assert run.process_memory_bytes(denied) == 3 * gib


def test_native_smoke_prepares_every_cpu_planner_on_every_layout(tmp_path, monkeypatch):
    """The host-side smoke check must follow the current comparison policy."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "smoke_comparison", ROOT / "scripts/smoke_comparison.py"
    )
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)
    monkeypatch.setattr(
        "sys.argv", ["smoke_comparison.py", "--output", str(tmp_path / "smoke")]
    )
    assert smoke.main() == 0  # prepares and validates the configs; runs nothing
    names = sorted(p.stem for p in (tmp_path / "smoke").glob("smoke-*.yaml"))
    assert names == sorted(
        f"smoke-{layout}-{planner}"
        for layout in ("A-HT", "A-LC", "D-HT", "D-LC")
        for planner in ("mpc", "planner", "keda", "reactive", "static")
    )


TINY_CASES = ("A-HT-S01", "A-LC-S05", "D-HT-S05", "D-LC-L01")
# How a config error names the job and the per-case file.
JOB_IN_FILE = r"^D-LC-L01-planner \(planner_config of D-LC-L01 in \S*by-case\.json\): "
TINY_TRACE = '{"timestamp":0,"input_length":16,"output_length":8,"hash_ids":[1]}\n'
RUNNER_KEYS = {"report_interval_hours": None, "live_dashboard_port": 0}


def prepare_tiny_campaign(
    tmp_path, monkeypatch, name, planner_configs=None, autoscaler_configs=None
):
    """Run the preparation entry point on four cases with one-request traces.

    ``autoscaler_configs`` maps ``keda_config``, ``reactive_config`` or
    ``dynamo_mpc_config`` to the cases of the file ``<key>.json`` that the
    policy then names.
    """
    source = tmp_path / "source"
    if not source.exists():
        source.mkdir()
        (source / "tiny.jsonl").write_text(TINY_TRACE)
        catalog = json.loads((ROOT / "configs/60traces/catalog.json").read_text())
        catalog["cases"] = [c for c in catalog["cases"] if c["case_id"] in TINY_CASES]
        (source / "catalog.json").write_text(json.dumps(catalog))
        for case in TINY_CASES:
            config = yaml.safe_load(
                (ROOT / f"configs/60traces/{case}.yaml").read_text()
            )
            trace = config["evaluations"]["traces"][0]
            if "path" in trace:
                trace["path"] = "tiny.jsonl"
            else:
                trace["paths"] = ["tiny.jsonl"]
            (source / f"{case}.yaml").write_text(yaml.safe_dump(config))
    # The policy lives outside the case directory: the per-case file is
    # resolved against the policy file.
    policy = yaml.safe_load((ROOT / "configs/60traces/comparison.yaml").read_text())
    for key, _ in prepare.PER_CASE.values():
        policy.pop(key, None)
    directory = tmp_path / f"policy-{name}"
    directory.mkdir()
    if planner_configs is not None:
        policy["dynamo_planner_config"] = "by-case.json"
        (directory / "by-case.json").write_text(
            json.dumps({"schema_version": 1, "cases": planner_configs})
        )
    for key, cases in (autoscaler_configs or {}).items():
        policy[key] = f"{key}.json"
        (directory / f"{key}.json").write_text(
            json.dumps({"schema_version": 1, "cases": cases})
        )
    (directory / "policy.yaml").write_text(yaml.safe_dump(policy))
    references = [
        {
            "benchmark_id": c["case_id"],
            "trace_sha256": c["trace_sha256"],
            "peak_rss_gib": 3,
            "simulation_wall_s": 60,
        }
        for c in json.loads((source / "catalog.json").read_text())["cases"]
    ]
    output = tmp_path / name
    monkeypatch.setattr(prepare, "SOURCE", source)
    monkeypatch.setattr(prepare, "load_references", lambda: references)
    monkeypatch.setattr(
        "sys.argv",
        [
            "prepare_comparison.py",
            "--policy",
            str(directory / "policy.yaml"),
            "--output",
            str(output),
        ],
    )
    prepare.main()
    return output


def test_policy_without_a_per_case_file_prepares_the_same_plan_as_before(
    tmp_path, monkeypatch
):
    output = prepare_tiny_campaign(tmp_path, monkeypatch, "plain")
    plan = json.loads((output / "plan.json").read_text())
    assert "dynamo_planner_config" not in plan["policy"]
    assert len(plan["jobs"]) == 24
    for job in plan["jobs"]:
        assert list(job) == [
            "id",
            "case_id",
            "group",
            "planner",
            "resources",
            "duration_s",
            "trace_sha256",
            "reference_peak_rss_gib",
            "memory_gib",
            "cores",
            "exclusive",
            "timeout_s",
            "max_calls",
            "config",
            "config_sha256",
            "session",
        ]
        text = (output / job["config"]).read_text()
        planner_config = yaml.safe_load(text)["backend"]["planner_config"]
        if job["planner"] != "planner":
            assert planner_config == RUNNER_KEYS
            continue
        minimum = min(job["resources"]["min_workers"].values())
        assert (
            "  planner_config:\n"
            f"    min_endpoint: {minimum}\n"
            "    report_interval_hours: null\n"
            "    live_dashboard_port: 0\n"
        ) in text
        assert planner_config == {"min_endpoint": minimum, **RUNNER_KEYS}


def test_an_interrupted_plan_write_leaves_no_plan(tmp_path, monkeypatch):
    write_text = Path.write_text

    def interrupted(self, text, *args, **kwargs):
        if self.name.startswith("plan.json"):
            write_text(self, text[: len(text) // 2])
            raise OSError("no space left on device")
        return write_text(self, text, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", interrupted)
    with pytest.raises(OSError, match="no space left"):
        prepare_tiny_campaign(tmp_path, monkeypatch, "stopped")
    # Without plan.json the campaign is not prepared, and it prepares again.
    assert not (tmp_path / "stopped/plan.json").exists()
    monkeypatch.setattr(Path, "write_text", write_text)
    prepare.main()
    plan = json.loads((tmp_path / "stopped/plan.json").read_text())
    assert len(plan["jobs"]) == 24
    assert not (tmp_path / "stopped/plan.json.tmp").exists()


def test_per_case_file_changes_only_the_dynamo_jobs(tmp_path, monkeypatch):
    by_case = {
        "A-HT-S01": {},
        "A-LC-S05": {"load_scaling_down_sensitivity": 80},
        "D-HT-S05": {"load_predictor": "constant"},
        "D-LC-L01": {
            "enable_throughput_scaling": True,
            "throughput_target_utilization": 0.6,
        },
    }
    plain = prepare_tiny_campaign(tmp_path, monkeypatch, "plain")
    tuned = prepare_tiny_campaign(tmp_path, monkeypatch, "tuned", by_case)
    before = {j["id"]: j for j in json.loads((plain / "plan.json").read_text())["jobs"]}
    plan = json.loads((tuned / "plan.json").read_text())
    assert plan["policy"]["dynamo_planner_config"] == "by-case.json"
    assert sorted(j["id"] for j in plan["jobs"]) == sorted(before)
    for job in plan["jobs"]:
        data = (tuned / job["config"]).read_bytes()
        assert job["config_sha256"] == hashlib.sha256(data).hexdigest()
        if job["planner"] != "planner":
            assert job == before[job["id"]]
            assert data == (plain / job["config"]).read_bytes()
            continue
        case = by_case[job["case_id"]]
        assert job.pop("planner_config") == case
        assert (job == before[job["id"]]) == (not case)
        assert (data == (plain / job["config"]).read_bytes()) == (not case)
        planner_config = yaml.safe_load(data)["backend"]["planner_config"]
        assert list(planner_config.items()) == list(
            {
                "min_endpoint": min(job["resources"]["min_workers"].values()),
                **case,
                **RUNNER_KEYS,
            }.items()
        )


@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        pytest.param(
            {"D-LC-L01": None},
            ValueError,
            "no planner_config for D-LC-L01",
            id="case_missing",
        ),
        pytest.param(
            {"not-in-the-catalog": {}},
            ValueError,
            "by-case.json: case ids not in the catalog: .'not-in-the-catalog'.",
            id="case_not_in_catalog",
        ),
        pytest.param(
            {"D-LC-L01": ["load_predictor"]},
            ValueError,
            "D-LC-L01: .*a mapping",
            id="not_a_mapping",
        ),
        pytest.param(
            {"D-LC-L01": {"live_dashboard_port": 8080}},
            ValueError,
            "by-case.json: D-LC-L01: keys set by the runner or the resource "
            "policy: .'live_dashboard_port'.",
            id="runner_key",
        ),
        pytest.param(
            {
                "D-LC-L01": {
                    "min_endpoint": 2,
                    "prefill_min_endpoint": 2,
                    "decode_min_endpoint": 2,
                }
            },
            ValueError,
            "D-LC-L01: keys set by the runner or the resource policy: "
            ".'decode_min_endpoint', 'min_endpoint', 'prefill_min_endpoint'.",
            id="resource_policy_keys",
        ),
        pytest.param(
            {"D-LC-L01": {"max_gpu_budget": 8}},
            MatchConfigError,
            JOB_IN_FILE + ".*runner-owned fields .*max_gpu_budget",
            id="match_config_runner_field",
        ),
        pytest.param(
            {"D-LC-L01": {"mode": "agg"}},
            MatchConfigError,
            JOB_IN_FILE + ".*runner-owned fields .*mode",
            id="match_config_mode",
        ),
        pytest.param(
            {"D-LC-L01": {"itl_ms": 1}},
            MatchConfigError,
            JOB_IN_FILE + ".*planner_config.itl_ms conflicts with SLO profile",
            id="slo_conflict",
        ),
        pytest.param(
            {"D-LC-L01": {"ttft_ms": 1}},
            MatchConfigError,
            JOB_IN_FILE + ".*planner_config.ttft_ms conflicts with SLO profile",
            id="slo_conflict_ttft",
        ),
        pytest.param(
            {"D-LC-L01": {"throughput_target_utilization": float("nan")}},
            MatchConfigError,
            JOB_IN_FILE + ".*throughput_target_utilization: numeric values must be "
            "finite",
            id="not_finite",
        ),
    ],
)
def test_per_case_file_errors_stop_the_preparation(
    tmp_path, monkeypatch, change, error, message
):
    # The bad case is the last one: nothing is written for the cases before it.
    by_case = {case: {} for case in TINY_CASES} | change
    by_case = {case: value for case, value in by_case.items() if value is not None}
    with pytest.raises(error, match=message):
        prepare_tiny_campaign(tmp_path, monkeypatch, "bad", by_case)
    assert not (tmp_path / "bad").exists()


def test_config_error_of_another_planner_names_the_job(tmp_path, monkeypatch):
    def fail(data, *, source_path):
        raise MatchConfigError("backend: broken")

    monkeypatch.setattr(prepare, "parse_match_config", fail)
    with pytest.raises(MatchConfigError, match=r"^A-HT-S01-mpc: backend: broken$"):
        prepare_tiny_campaign(tmp_path, monkeypatch, "bad", None)
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize(
    "message",
    [
        "backend: broken",
        "backend.autoscalers[0].config: Planner settings belong in "
        "backend.planner_config",
    ],
    ids=["backend", "autoscaler_config"],
)
def test_other_config_error_of_a_dynamo_job_names_the_job_only(
    tmp_path, monkeypatch, message
):
    def fail(data, *, source_path):
        if data["name"].endswith("-planner"):
            raise MatchConfigError(message)
        return SimpleNamespace(expected_runs=1)

    monkeypatch.setattr(prepare, "parse_match_config", fail)
    by_case = {case: {"load_scaling_down_sensitivity": 50} for case in TINY_CASES}
    with pytest.raises(MatchConfigError) as caught:
        prepare_tiny_campaign(tmp_path, monkeypatch, "bad", by_case)
    assert str(caught.value) == f"A-HT-S01-planner: {message}"
    assert not (tmp_path / "bad").exists()


def test_run_count_error_of_a_dynamo_job_names_the_job_only(tmp_path, monkeypatch):
    monkeypatch.setattr(
        prepare,
        "parse_match_config",
        lambda data, *, source_path: SimpleNamespace(
            expected_runs=1 + data["name"].endswith("-planner")
        ),
    )
    by_case = {case: {} for case in TINY_CASES}
    with pytest.raises(ValueError) as caught:
        prepare_tiny_campaign(tmp_path, monkeypatch, "bad", by_case)
    assert str(caught.value) == "A-HT-S01-planner: expected exactly one isolated run"
    assert not (tmp_path / "bad").exists()


def test_policy_with_a_per_case_file_needs_the_planner_configs(campaign):
    _, policy = campaign
    catalog = json.loads((ROOT / "configs/60traces/catalog.json").read_text())
    assert policy["dynamo_planner_config"]
    with pytest.raises(ValueError, match="names dynamo_planner_config: pass"):
        prepare.build_jobs(catalog, [], policy)
    with pytest.raises(ValueError, match="names dynamo_planner_config: pass"):
        prepare.build_jobs(catalog, [], policy, None)


def test_autoscaler_configs_can_be_left_out_when_the_policy_names_no_file(campaign):
    _, policy = campaign
    for key in ("keda_config", "reactive_config", "dynamo_mpc_config"):
        policy.pop(key, None)
    catalog = json.loads((ROOT / "configs/60traces/catalog.json").read_text())
    references = [
        {
            "benchmark_id": c["case_id"],
            "trace_sha256": c["trace_sha256"],
            "peak_rss_gib": 3,
            "simulation_wall_s": 60,
        }
        for c in catalog["cases"]
    ]
    planner_configs = prepare.load_planner_configs(policy, ROOT / "configs/60traces")
    jobs = prepare.build_jobs(catalog, references, policy, planner_configs)
    assert jobs == prepare.build_jobs(catalog, references, policy, planner_configs, {})
    assert len(jobs) == 360
    assert not any("autoscaler_config" in job for job in jobs)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        pytest.param(b"\xff\xfe{}", "by-case.json: not valid UTF-8", id="not_utf8"),
        pytest.param(b"{", "by-case.json: not valid JSON", id="not_json"),
        pytest.param(b"[]", 'by-case.json: expected a mapping "cases"', id="list"),
        pytest.param(
            b'{"schema_version": 1, "cases": []}',
            'expected a mapping "cases"',
            id="cases_list",
        ),
        pytest.param(
            b'{"cases": {}}', "by-case.json: schema_version must be 1", id="no_version"
        ),
        pytest.param(
            b'{"schema_version": 2, "cases": {}}',
            "schema_version must be 1",
            id="version_2",
        ),
        pytest.param(
            b'{"schema_version": true, "cases": {}}',
            "schema_version must be 1",
            id="version_true",
        ),
        pytest.param(
            b'{"schema_version": 1.0, "cases": {}}',
            "schema_version must be 1",
            id="version_float",
        ),
    ],
)
def test_malformed_per_case_file_is_named(tmp_path, text, message):
    (tmp_path / "by-case.json").write_bytes(text)
    policy = {"dynamo_planner_config": "by-case.json"}
    with pytest.raises(ValueError, match=message):
        prepare.load_planner_configs(policy, tmp_path)


@pytest.mark.parametrize(
    "name",
    ["", 3, ["by-case.json"], "{absolute}", "../by-case.json", "a/../../by-case.json"],
    ids=["empty", "number", "list", "absolute", "parent", "parent_inside"],
)
def test_per_case_file_name_is_a_path_inside_the_policy_directory(tmp_path, name):
    (tmp_path / "by-case.json").write_text('{"schema_version": 1, "cases": {}}')
    if name == "{absolute}":
        name = str(tmp_path / "by-case.json")
    directory = tmp_path / "policy"
    directory.mkdir()
    with pytest.raises(ValueError, match="must be a file path relative to the policy"):
        prepare.load_planner_configs({"dynamo_planner_config": name}, directory)


@pytest.mark.parametrize("kind", ["missing", "directory"])
def test_per_case_file_must_be_a_regular_file(tmp_path, kind):
    if kind == "directory":
        (tmp_path / "by-case.json").mkdir()
    with pytest.raises(ValueError, match="dynamo_planner_config: not a file: .*by-"):
        prepare.load_planner_configs(
            {"dynamo_planner_config": "by-case.json"}, tmp_path
        )


def test_per_case_file_behind_a_link_stays_inside_the_policy_directory(tmp_path):
    text = '{"schema_version": 1, "cases": {}}'
    (tmp_path / "by-case.json").write_text(text)
    directory = tmp_path / "policy"
    (directory / "cases").mkdir(parents=True)
    (directory / "cases/by-case.json").write_text(text)
    (directory / "inside.json").symlink_to("cases/by-case.json")
    (directory / "outside.json").symlink_to("../by-case.json")
    (directory / "parent").symlink_to("..", target_is_directory=True)
    assert (
        prepare.load_planner_configs(
            {"dynamo_planner_config": "inside.json"}, directory
        )
        == {}
    )
    for name in ("outside.json", "parent/by-case.json"):
        with pytest.raises(ValueError, match="resolves outside the policy's directory"):
            prepare.load_planner_configs({"dynamo_planner_config": name}, directory)


def test_committed_per_case_file_covers_exactly_the_catalog(campaign, tmp_path):
    jobs, policy = campaign
    path = ROOT / "configs/60traces" / policy.get("dynamo_planner_config", "")
    cases = json.loads(path.read_text())["cases"]
    catalog = json.loads((ROOT / "configs/60traces/catalog.json").read_text())
    assert len(cases) == 60
    assert sorted(cases) == sorted(c["case_id"] for c in catalog["cases"])
    fixture = tmp_path / "tiny.jsonl"
    fixture.write_text(TINY_TRACE)
    for job in jobs:
        if job["planner"] != "planner":
            assert "planner_config" not in job
            continue
        case = cases[job["case_id"]]
        assert isinstance(case, dict) and job.get("planner_config") == case
        reserved = prepare.RESOURCE_PLANNER_KEYS | set(prepare.RUNNER_PLANNER_CONFIG)
        assert not reserved & set(case)
        base = yaml.safe_load(
            (ROOT / f"configs/60traces/{job['case_id']}.yaml").read_text()
        )
        config_path = tmp_path / f"{job['id']}.yaml"
        config = prepare.make_config(base, job, policy, config_path, tmp_path)
        trace = config["evaluations"]["traces"][0]
        if "path" in trace:
            trace["path"] = str(fixture)
        else:
            trace["paths"] = [str(fixture)]
        # The parser rejects the fields that a Match Config sets elsewhere.
        resolved = parse_match_config(config, source_path=config_path)
        assert resolved.backend.planner_config == {
            "min_endpoint": min(job["resources"]["min_workers"].values()),
            **case,
            **RUNNER_KEYS,
        }


def test_committed_per_case_file_holds_settings_of_the_published_record():
    # Which published keys the file leaves out: test_planner_config_keys.py.
    record = json.loads(
        (
            ROOT / "leaderboards/60traces/per-case-planner-config"
            "/per-case-planner-config.json"
        ).read_text()
    )
    published = {
        row["case_id"]: row.get("planner_config", {}) for row in record["cases"]
    }
    path = ROOT / "configs/60traces/dynamo-planner-config.json"
    cases = json.loads(path.read_text())["cases"]
    assert sorted(cases) == sorted(published)
    for case_id, planner_config in cases.items():
        assert planner_config.items() <= published[case_id].items(), case_id


@pytest.mark.parametrize("planner", ["keda", "reactive"])
def test_committed_autoscaler_file_holds_the_settings_of_the_published_record(planner):
    record = json.loads(
        (
            ROOT / "leaderboards/60traces/per-case-planner-config"
            "/per-case-planner-config.json"
        ).read_text()
    )["autoscalers"][planner]
    policy = yaml.safe_load((ROOT / "configs/60traces/comparison.yaml").read_text())
    name = policy[prepare.PER_CASE[planner][0]]
    assert record["settings_file"] == f"configs/60traces/{name}"
    cases = json.loads((ROOT / "configs/60traces" / name).read_text())["cases"]
    assert cases == {row["case_id"]: row["settings"] for row in record["cases"]}


AUTOSCALER_BY_CASE = {
    "keda_config": {
        "A-HT-S01": {"queue_threshold": 2.5, "tolerance": 0.2},
        "A-LC-S05": {},
        "D-HT-S05": {"kv_threshold": 0.5, "scale_down_stabilization_s": 60},
        "D-LC-L01": {},
    },
    "reactive_config": {
        "A-HT-S01": {},
        "A-LC-S05": {"agg_queue_up": 8, "agg_queue_down": 2, "step": 2},
        "D-HT-S05": {},
        "D-LC-L01": {"prefill_queue_up": 2, "decode_kv_up": 0.6, "poll_interval_s": 5},
    },
}


def test_per_case_autoscaler_files_change_only_their_jobs(tmp_path, monkeypatch):
    plain = prepare_tiny_campaign(tmp_path, monkeypatch, "plain")
    before = {j["id"]: j for j in json.loads((plain / "plan.json").read_text())["jobs"]}
    files = {
        "empty": {key: dict.fromkeys(TINY_CASES, {}) for key in AUTOSCALER_BY_CASE},
        "tuned": AUTOSCALER_BY_CASE,
        # One key alone: the jobs of the other controller stay as they were.
        **{key: {key: cases} for key, cases in AUTOSCALER_BY_CASE.items()},
    }
    for name, by_case in files.items():
        output = prepare_tiny_campaign(
            tmp_path, monkeypatch, name, autoscaler_configs=by_case
        )
        plan = json.loads((output / "plan.json").read_text())
        assert sorted(j["id"] for j in plan["jobs"]) == sorted(before)
        assert {j["planner"] for j in plan["jobs"] if "autoscaler_config" in j} == {
            key.removesuffix("_config") for key in by_case
        }
        for job in plan["jobs"]:
            data = (output / job["config"]).read_bytes()
            old = (plain / job["config"]).read_bytes()
            assert job["config_sha256"] == hashlib.sha256(data).hexdigest()
            bounds = yaml.safe_load(old)["backend"]["autoscalers"][0]["config"]
            config = yaml.safe_load(data)["backend"]["autoscalers"][0]["config"]
            if f"{job['planner']}_config" not in by_case:
                assert job == before[job["id"]] and data == old
                continue
            case = by_case[f"{job['planner']}_config"][job["case_id"]]
            applied = job.pop("autoscaler_config")
            assert applied == case
            # Only the configuration hash of a job with settings changes.
            assert (job == before[job["id"]]) == (not case)
            job.pop("config_sha256")
            assert job.items() <= before[job["id"]].items()
            assert (data == old) == (not case)
            assert bounds and set(bounds) <= prepare.RESOURCE_AUTOSCALER_KEYS
            assert list(config.items()) == list({**bounds, **case}.items())


A, D = "A-HT-S01", "D-LC-L01"
RESERVED = r"_config\.json: \S+: keys set by the resource policy: "
# Planner, case, the value of the case in the file, error. An error that
# starts with "config" comes from the Match Config check of the job.
BAD_AUTOSCALER_FILES = [
    ("keda", D, None, r"keda_config\.json: no autoscaler_config for D-LC-L01"),
    ("keda", "other", {}, r"keda_config\.json: case ids not in the catalog: .'other'"),
    ("reactive", D, [1], r"reactive_config\.json: D-LC-L01: config must be a mapping"),
    ("keda", A, {"min_decode": 2, "tolerance": 0.2}, RESERVED + r".'min_decode'.$"),
    ("keda", D, {"max_prefill": 2}, RESERVED + r".'max_prefill'.$"),
    ("reactive", A, {"max_decode": 9}, RESERVED + r".'max_decode'.$"),
    ("reactive", D, {"min_prefill": 2}, RESERVED + r".'min_prefill'.$"),
    ("keda", A, {"step": 2}, "config: unknown fields: .'step'."),
    ("reactive", D, {"tolerance": 0.2}, "config: unknown fields: .'tolerance'."),
    ("reactive", D, {"agg_queue_up": 8}, "config: fields are unused for disagg"),
    ("reactive", A, {"prefill_queue_up": 8}, "config: fields are unused for agg"),
    ("keda", A, {"kv_threshold": 0.5}, "config: fields are unused for agg"),
    ("reactive", A, {"agg_queue_up": 8.0}, "config.agg_queue_up: expected an integer"),
    ("reactive", D, {"step": 0}, "config.step: must be > 0"),
    ("keda", D, {"kv_threshold": 1.5}, "config.kv_threshold: must be <= 1"),
    ("reactive", A, {"agg_queue_down": 5}, "config: agg_queue_down must be <= agg_"),
    ("reactive", D, {"decode_kv_up": 0.2}, "config: decode_kv_down must be <= decode_"),
]


@pytest.mark.parametrize(
    ("planner", "case", "value", "message"),
    BAD_AUTOSCALER_FILES,
    ids=[
        "case_missing",
        "case_not_in_catalog",
        "not_a_mapping",
        "reserved_min_decode",
        "reserved_max_prefill",
        "reserved_max_decode",
        "reserved_min_prefill",
        "keda_unknown_key",
        "reactive_unknown_key",
        "agg_key_on_disagg",
        "disagg_key_on_agg",
        "keda_kv_on_agg",
        "float_for_integer",
        "step_zero",
        "kv_threshold_above_one",
        "agg_down_above_default_up",
        "kv_up_below_default_down",
    ],
)
def test_per_case_autoscaler_file_errors_stop_the_preparation(
    tmp_path, monkeypatch, planner, case, value, message
):
    by_case = dict.fromkeys(TINY_CASES, {}) | {case: value}
    if value is None:
        del by_case[case]
    error = ValueError
    if message.startswith("config"):
        error = MatchConfigError
        message = (
            rf"^{case}-{planner} \(autoscaler_config of {case} in "
            rf"\S*{planner}_config\.json\): backend\.autoscalers\[0\]\.{message}"
        )
    files = {f"{planner}_config": by_case}
    with pytest.raises(error, match=message) as caught:
        prepare_tiny_campaign(tmp_path, monkeypatch, "bad", autoscaler_configs=files)
    assert f"{planner}_config.json" in str(caught.value) and case in str(caught.value)
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("key", ["keda_config", "reactive_config", "dynamo_mpc_config"])
def test_autoscaler_file_is_loaded_like_the_planner_file(campaign, tmp_path, key):
    _, policy = campaign
    catalog = json.loads((ROOT / "configs/60traces/catalog.json").read_text())
    planner_configs = prepare.load_planner_configs(policy, ROOT / "configs/60traces")
    for name, message in [
        ("../by-case.json", f"{key} must be a file path relative to the policy"),
        ("by-case.json", f"{key}: not a file: .*by-case.json"),
    ]:
        with pytest.raises(ValueError, match=message):
            prepare.load_autoscaler_configs({key: name}, tmp_path)
    (tmp_path / "by-case.json").write_text('{"schema_version": 2, "cases": {}}')
    with pytest.raises(ValueError, match="by-case.json: schema_version must be 1"):
        prepare.load_autoscaler_configs({key: "by-case.json"}, tmp_path)
    (tmp_path / "policy").mkdir()
    (tmp_path / "policy/link.json").symlink_to("../by-case.json")
    message = f"{key}: .*link.json resolves outside the policy's directory"
    with pytest.raises(ValueError, match=message):
        prepare.load_autoscaler_configs({key: "link.json"}, tmp_path / "policy")
    # Only ``key`` is named, so that its file is the one reported as missing.
    for other in ("keda_config", "reactive_config", "dynamo_mpc_config"):
        policy.pop(other, None)
    policy[key] = "by-case.json"
    message = f"names {key}: pass the result of load_autoscaler_configs as"
    for missing in (None, {}):
        with pytest.raises(ValueError, match=message):
            prepare.build_jobs(catalog, [], policy, planner_configs, missing)
    # Only the three controllers can have settings here; "planner" would
    # replace planner_configs.
    for planner in ("planner", "static"):
        message = f"not keda, reactive or mpc: .'{planner}'"
        with pytest.raises(ValueError, match=message):
            prepare.build_jobs(catalog, [], policy, planner_configs, {planner: {}})


@pytest.mark.parametrize("planner", ["keda", "reactive"])
def test_committed_autoscaler_file_is_valid_for_every_case(campaign, tmp_path, planner):
    jobs, policy = campaign
    key, field = prepare.PER_CASE[planner]
    # A KeyError here: the committed policy no longer names the file.
    source = ROOT / "configs/60traces" / policy[key]
    cases = json.loads(source.read_text())["cases"]
    catalog = json.loads((ROOT / "configs/60traces/catalog.json").read_text())
    assert len(cases) == 60
    assert sorted(cases) == sorted(c["case_id"] for c in catalog["cases"])
    fixture = tmp_path / "tiny.jsonl"
    fixture.write_text(TINY_TRACE)
    selected = [job for job in jobs if job["planner"] == planner]
    assert len(selected) == 60
    # What each published run ran with; a pending record has no run to compare.
    results = ROOT / "leaderboards/60traces/inputs/results.json"
    published = {
        record["job_id"]: record["report"]["results"][0]["runtime"][field]
        for record in json.loads(results.read_text())["records"]
        if record["saved_status"] == "completed"
    }
    for job in selected:
        case = cases[job["case_id"]]
        assert isinstance(case, dict) and job.get(field) == case
        assert not prepare.RESOURCE_AUTOSCALER_KEYS & set(case)
        base = yaml.safe_load(
            (ROOT / f"configs/60traces/{job['case_id']}.yaml").read_text()
        )
        config_path = tmp_path / f"{job['id']}.yaml"
        config = prepare.make_config(base, job, policy, config_path, tmp_path)
        trace = config["evaluations"]["traces"][0]
        if "path" in trace:
            trace["path"] = str(fixture)
        else:
            trace["paths"] = [str(fixture)]
        written = dict(config["backend"]["autoscalers"][0]["config"])
        # The check of a preparation: its error names the job, the case and the file.
        prepare.check_config(yaml.safe_dump(config), config_path, job, source)
        # Next to the pool bounds of the resource policy, only the case's settings.
        assert set(written) - set(case) <= prepare.RESOURCE_AUTOSCALER_KEYS, job["id"]
        resolved = parse_match_config(config, source_path=config_path)
        assert case.items() <= resolved.backend.autoscalers[0].config.items(), job["id"]
        # The published result ran with exactly this configuration.
        if job["id"] in published:
            ran = published[job["id"]]
            assert resolved.backend.autoscalers[0].config == ran, job["id"]


MPC_BY_CASE = {
    "A-HT-S01": {"patience": 0.3},
    "A-LC-S05": {},
    "D-HT-S05": {"target_margin": 1.25, "scale_down": False},
    "D-LC-L01": {"poll_interval_s": 30, "rho_scale": 0.5},
}


def test_per_case_mpc_file_changes_only_the_mpc_jobs(tmp_path, monkeypatch):
    plain = prepare_tiny_campaign(tmp_path, monkeypatch, "plain")
    before = {j["id"]: j for j in json.loads((plain / "plan.json").read_text())["jobs"]}
    output = prepare_tiny_campaign(
        tmp_path,
        monkeypatch,
        "tuned",
        autoscaler_configs={"dynamo_mpc_config": MPC_BY_CASE},
    )
    plan = json.loads((output / "plan.json").read_text())
    assert sorted(j["id"] for j in plan["jobs"]) == sorted(before)
    assert {j["planner"] for j in plan["jobs"] if "autoscaler_config" in j} == {"mpc"}
    for job in plan["jobs"]:
        data = (output / job["config"]).read_bytes()
        old = (plain / job["config"]).read_bytes()
        assert job["config_sha256"] == hashlib.sha256(data).hexdigest()
        if job["planner"] != "mpc":
            assert job == before[job["id"]] and data == old
            continue
        case = MPC_BY_CASE[job["case_id"]]
        assert job.pop("autoscaler_config") == case
        # Only the configuration hash of a job with settings changes.
        assert (job == before[job["id"]]) == (not case)
        assert (data == old) == (not case)
        prepared = yaml.safe_load(old)["backend"]["autoscalers"][0]["config"]
        config = yaml.safe_load(data)["backend"]["autoscalers"][0]["config"]
        # The case's settings follow the keys that preparation sets itself.
        assert prepare.CASE_MPC_KEYS < set(prepared)
        assert list(config.items()) == list({**prepared, **case}.items())


MPC_RESERVED = (
    r"dynamo_mpc_config\.json: \S+: keys set by the resource policy or the case: "
)


@pytest.mark.parametrize(
    ("case", "value", "message"),
    [
        (D, None, r"dynamo_mpc_config\.json: no autoscaler_config for D-LC-L01"),
        (A, {"max_replicas": 9}, MPC_RESERVED + r".'max_replicas'.$"),
        (D, {"patience": 2, "slo_ttft_ms": 100}, MPC_RESERVED + r".'slo_ttft_ms'.$"),
        (A, {"cold_start_s": 1}, MPC_RESERVED + r".'cold_start_s'.$"),
        (A, {"horizon": 2}, "config: unknown fields: .'horizon'."),
        (D, {"rho_scale": 0}, r"config\.rho_scale: must be > 0"),
        (A, {"scale_down": 3}, r"config\.scale_down: expected true or false"),
        (D, {"forward_model": "other"}, r"config\.forward_model: expected one of"),
    ],
    ids=[
        "case_missing",
        "reserved_max_replicas",
        "reserved_slo",
        "reserved_cold_start",
        "unknown_key",
        "rho_scale_zero",
        "number_for_switch",
        "forward_model",
    ],
)
def test_per_case_mpc_file_errors_stop_the_preparation(
    tmp_path, monkeypatch, case, value, message
):
    by_case = dict.fromkeys(TINY_CASES, {}) | {case: value}
    if value is None:
        del by_case[case]
    error = ValueError
    if message.startswith("config"):
        error = MatchConfigError
        message = (
            rf"^{case}-mpc \(autoscaler_config of {case} in "
            rf"\S*dynamo_mpc_config\.json\): backend\.autoscalers\[0\]\.{message}"
        )
    files = {"dynamo_mpc_config": by_case}
    with pytest.raises(error, match=message) as caught:
        prepare_tiny_campaign(tmp_path, monkeypatch, "bad", autoscaler_configs=files)
    assert "dynamo_mpc_config.json" in str(caught.value) and case in str(caught.value)
    assert not (tmp_path / "bad").exists()


def test_committed_mpc_file_is_valid_for_every_case(campaign, tmp_path):
    jobs, policy = campaign
    # A KeyError here: the committed policy no longer names the file.
    source = ROOT / "configs/60traces" / policy["dynamo_mpc_config"]
    cases = json.loads(source.read_text())["cases"]
    catalog = json.loads((ROOT / "configs/60traces/catalog.json").read_text())
    assert sorted(cases) == sorted(c["case_id"] for c in catalog["cases"])
    fixture = tmp_path / "tiny.jsonl"
    fixture.write_text(TINY_TRACE)
    selected = [job for job in jobs if job["planner"] == "mpc"]
    assert len(selected) == 60
    results = ROOT / "leaderboards/60traces/inputs/results.json"
    published = {
        record["job_id"]: record
        for record in json.loads(results.read_text())["records"]
    }
    for job in selected:
        case = cases[job["case_id"]]
        assert isinstance(case, dict) and job.get("autoscaler_config") == case
        assert not prepare.CASE_MPC_KEYS & set(case)
        base = yaml.safe_load(
            (ROOT / f"configs/60traces/{job['case_id']}.yaml").read_text()
        )
        config_path = tmp_path / f"{job['id']}.yaml"
        config = prepare.make_config(base, job, policy, config_path, tmp_path)
        trace = config["evaluations"]["traces"][0]
        if "path" in trace:
            trace["path"] = str(fixture)
        else:
            trace["paths"] = [str(fixture)]
        written = dict(config["backend"]["autoscalers"][0]["config"])
        # The check of a preparation: its error names the job, the case and the file.
        prepare.check_config(yaml.safe_dump(config), config_path, job, source)
        # Next to what preparation sets itself, only the case's settings.
        assert set(written) - set(case) <= prepare.CASE_MPC_KEYS | {"forward_model"}
        resolved = parse_match_config(config, source_path=config_path)
        assert case.items() <= resolved.backend.autoscalers[0].config.items(), job["id"]
        # The published result ran with these settings: it holds the
        # configuration it ran with. A pending one has no run to compare.
        record = published[job["id"]]
        if record["saved_status"] == "completed":
            ran = record["report"]["results"][0]["runtime"]["autoscaler_config"]
            assert resolved.backend.autoscalers[0].config == ran, job["id"]
