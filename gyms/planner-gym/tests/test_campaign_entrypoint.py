# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check dispatch without a runtime, submitting jobs or running replay."""

import fcntl
import importlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml
from script_imports import SCRIPTS, import_script

campaign = import_script("run_campaign")
parallel = import_script("run_knowline")
prepare = import_script("prepare_comparison")

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]
POLICY = "configs/60traces/comparison.yaml"


@pytest.fixture(autouse=True)
def scripts_on_the_import_path(monkeypatch):
    """`run_campaign.py` imports its sibling scripts when a command needs them."""
    monkeypatch.syspath_prepend(str(SCRIPTS))


@pytest.fixture
def entrypoint(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("PYTHONPATH", "")
    runtime = Mock()
    monkeypatch.setattr(campaign, "check_runtime", runtime)

    def invoke(command, *extra):
        monkeypatch.setattr(
            sys,
            "argv",
            ["run_campaign.py", command, "--workspace", str(tmp_path), *extra],
        )
        campaign.main()

    return invoke, runtime, tmp_path


def test_gpu_submission_does_not_check_the_runtime_on_login_node(
    entrypoint, monkeypatch
):
    invoke, runtime, workspace = entrypoint
    submit = Mock()
    monkeypatch.setattr(campaign, "submit_knowline", submit)
    invoke("knowline", "--account", "test", "--partition", "batch")
    runtime.assert_not_called()
    submit.assert_called_once_with(
        workspace, campaign.GYM / "configs/60traces/comparison.yaml", "test", "batch"
    )


def test_gpu_submission_takes_the_node_shape(entrypoint, monkeypatch):
    invoke, _, workspace = entrypoint
    submit = Mock()
    monkeypatch.setattr(campaign, "submit_knowline", submit)
    invoke(
        "knowline",
        *("--nodes", "3", "--lanes-per-node", "2"),
        *("--node-cpus", "32", "--node-memory-gib", "512"),
    )
    submit.assert_called_once_with(
        workspace,
        campaign.GYM / POLICY,
        None,
        None,
        nodes=3,
        lanes_per_node=2,
        cpu_cores=32,
        memory_gib=512,
    )


@pytest.fixture
def gpu_campaign(monkeypatch, tmp_path):
    """A prepared model and core plan, with `sbatch` replaced by a recorder."""
    core = parallel.core
    monkeypatch.setattr(core, "BASE", tmp_path)
    monkeypatch.setattr(core, "ROOT", tmp_path / "campaign")
    monkeypatch.setattr(parallel, "PLAN", tmp_path / "campaign/parallel-plan.json")
    manifest = tmp_path / "models/KnowLine-31B-Gen1-8f052a8/model-manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("{}")
    cases = [
        {
            "case_id": f"A-HT-L0{i}",
            "group": "A-HT",
            "duration_s": 100 * i,
            "bytes": 0,
            "config": str(tmp_path / f"{i}.yaml"),
        }
        for i in range(1, 7)
    ]
    monkeypatch.setattr(core, "TRACE_DIR", tmp_path / "traces")
    core.TRACE_DIR.mkdir()
    for job in cases:
        Path(job["config"]).write_text("{}")
        job["config_sha256"] = core.digest(job["config"])
        (core.TRACE_DIR / f"{job['case_id']}.jsonl").write_bytes(b"")
    core.save(
        core.ROOT / "plan.json",
        {"cases": cases, "launcher_sha256": core.digest(core.__file__)},
    )
    monkeypatch.setattr(campaign, "knowline_modules", lambda path: (core, parallel))
    monkeypatch.setattr(parallel, "gpu_resource", lambda: "gpu")
    submitted = []

    def sbatch(command, **kwargs):
        if command[0] == "squeue":
            # The array is in the queue: every element under both of its IDs.
            return "".join(f"4242_{i} {4300 + i}\n" for i in range(8))
        submitted.append(command)
        return "4242\n"

    monkeypatch.setattr(campaign.subprocess, "check_output", sbatch)
    return tmp_path, submitted, parallel


def test_gpu_submission_requests_the_node_shape_of_its_plan(gpu_campaign):
    workspace, submitted, parallel = gpu_campaign
    policy = campaign.GYM / POLICY
    campaign.submit_knowline(
        workspace, policy, "team", None, nodes=3, lanes_per_node=2, memory_gib=512
    )
    (command,) = submitted
    assert command[:2] == ["sbatch", "--parsable"]
    assert command[2].startswith("--job-name=planner-knowline-")
    plan = json.loads(parallel.PLAN.read_text())
    assert plan["node"]["gpus"] == 4 and plan["lanes_per_node"] == 2
    # One array task per node queue, all at once, on nodes of the planned shape.
    assert command[3:] == [
        "--array=0-2%3",
        *parallel.node_options(plan["node"], "gpu"),
        "--account=team",
        str(parallel.BATCH),
    ]
    assert {"--cpus-per-task=64", "--mem=512G", "--gres=gpu:4"} <= set(command)
    # The plan keeps the resource, so every successor requests the same nodes.
    assert plan["gpu_resource"] == "gpu"
    receipt = json.loads((workspace / "campaign/submission.json").read_text())
    assert receipt["nodes"] == 3
    assert not (workspace / "campaign/submission-name.json").exists()
    # The receipt prevents a second submission; the plan keeps its node shape.
    campaign.submit_knowline(workspace, policy, "team", None)
    assert len(submitted) == 1
    with pytest.raises(ValueError, match="another value of: lanes_per_node, nodes"):
        campaign.submit_knowline(
            workspace, policy, "team", None, nodes=2, lanes_per_node=4
        )


def test_gpu_submission_stops_before_sbatch_when_the_gpu_resource_is_unknown(
    gpu_campaign, monkeypatch
):
    workspace, submitted, parallel = gpu_campaign

    def unknown():
        raise RuntimeError(parallel.GPU_RESOURCE_UNKNOWN)

    monkeypatch.setattr(parallel, "gpu_resource", unknown)
    with pytest.raises(RuntimeError, match="Set KNOWLINE_GPU_RESOURCE"):
        campaign.submit_knowline(workspace, campaign.GYM / POLICY, None, None)
    assert not submitted and not parallel.PLAN.exists()
    # Naming the resource, here none, lets the same call prepare and submit.
    monkeypatch.setattr(parallel, "gpu_resource", lambda: "")
    campaign.submit_knowline(workspace, campaign.GYM / POLICY, None, None)
    (command,) = submitted
    assert not any(option.startswith("--gres") for option in command)


def test_gpu_submission_defaults_to_the_reference_nodes(gpu_campaign):
    workspace, submitted, parallel = gpu_campaign
    campaign.submit_knowline(workspace, campaign.GYM / POLICY, None, "gpu")
    (command,) = submitted
    assert json.loads(parallel.PLAN.read_text())["node"] == parallel.node_shape(4)
    assert command[3:] == [
        "--array=0-1%2",
        *parallel.node_options(parallel.node_shape(4), "gpu"),
        "--partition=gpu",
        str(parallel.BATCH),
    ]
    assert {"--cpus-per-task=64", "--mem=1900G"} <= set(command)


@pytest.fixture
def submitted_campaign(gpu_campaign, monkeypatch):
    """A submitted campaign of three shards, with `squeue` and `sbatch` replaced."""
    workspace, submitted, parallel = gpu_campaign
    policy = campaign.GYM / POLICY
    campaign.submit_knowline(workspace, policy, "team", "gpu-nodes", nodes=3)
    submitted.clear()
    core = parallel.core
    fixture = SimpleNamespace(root=core.ROOT, core=core, queued="", sbatch=submitted)

    def check_output(command, **kwargs):
        if command[0] == "squeue":
            return fixture.queued
        submitted.append(command)
        return f"{5000 + len(submitted)}\n"

    monkeypatch.setattr(campaign.subprocess, "check_output", check_output)
    fixture.again = lambda: campaign.submit_knowline(
        workspace, policy, "team", "gpu-nodes"
    )
    plan = json.loads(parallel.PLAN.read_text())
    fixture.plan = plan

    def allocation(job, shard, round_number, successor=None):
        directory = core.ROOT / "allocations" / str(job)
        directory.mkdir(parents=True)
        core.save(directory / "started.json", {"shard": shard, "round": round_number})
        if successor is not None:
            core.save(directory / "successor.json", {"job_id": str(successor)})

    fixture.allocation = allocation
    return fixture


def test_a_shard_that_lost_its_job_before_it_queued_a_successor_is_restarted(
    submitted_campaign,
):
    campaign_ = submitted_campaign
    # Shard 0 runs its first round, shard 2 waits in the queue. The task of
    # shard 1 was ended by Slurm before it queued its successor.
    campaign_.queued = "4242_0 4300\n4242_2 4302\n"
    campaign_.again()
    (command,) = campaign_.sbatch
    assert command[:2] == ["sbatch", "--parsable"]
    assert command[2:] == [
        *parallel.node_options(campaign_.plan["node"], "gpu"),
        "--account=team",
        "--partition=gpu-nodes",
        str(parallel.BATCH),
        "1",
        "1",
    ]
    restarts = json.loads((campaign_.root / "shards/01/restarts.json").read_text())
    assert [(job["job_id"], job["round"]) for job in restarts["jobs"]] == [("5001", 1)]
    # The restarted worker is in the queue now: nothing more is submitted.
    campaign_.queued += "5001 5001\n"
    campaign_.again()
    assert len(campaign_.sbatch) == 1


def test_a_restart_continues_after_the_last_round_that_started(submitted_campaign):
    campaign_ = submitted_campaign
    # Shard 1 ran two rounds; the job of its third never started.
    campaign_.allocation(4301, 1, 1, successor=4400)
    campaign_.allocation(4400, 1, 2, successor=4401)
    campaign_.queued = "4242_0 4300\n4242_2 4302\n"
    campaign_.again()
    (command,) = campaign_.sbatch
    assert command[-2:] == ["1", "3"]
    campaign_.sbatch.clear()
    # While that successor is pending, the chain is intact and left alone.
    campaign_.queued += "4401 4401\n"
    campaign_.again()
    assert campaign_.sbatch == []


def test_a_shard_with_a_worker_or_without_work_is_not_restarted(
    submitted_campaign, monkeypatch
):
    campaign_ = submitted_campaign
    core = campaign_.core
    # Nothing of the campaign is in Slurm's list any more.
    campaign_.queued = ""
    # Shard 0 is finished, and a worker of shard 1 holds its lock.
    states = {
        case: {"state": "completed", "attempts": []}
        for case in campaign_.plan["shards"][0]["case_ids"]
    }
    read = core.read_state
    monkeypatch.setattr(core, "read_state", lambda case: states.get(case) or read(case))
    lock_path = campaign_.root / "shards/01/allocation.lock"
    lock_path.parent.mkdir(parents=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        campaign_.again()
    assert [command[-2:] for command in campaign_.sbatch] == [["2", "1"]]
    # A shard that used every round is not given another one.
    campaign_.sbatch.clear()
    campaign_.queued = "5001 5001\n"
    campaign_.allocation(4301, 1, campaign_.plan["max_rounds_per_shard"])
    campaign_.again()
    assert campaign_.sbatch == []


def test_an_unreadable_queue_restarts_nothing(submitted_campaign, monkeypatch):
    campaign_ = submitted_campaign

    def check_output(command, **kwargs):
        if command[0] == "squeue":
            raise subprocess.CalledProcessError(1, command)
        campaign_.sbatch.append(command)
        return "6000\n"

    monkeypatch.setattr(campaign.subprocess, "check_output", check_output)
    with pytest.raises(subprocess.CalledProcessError):
        campaign_.again()
    assert campaign_.sbatch == []


def slurm(monkeypatch, listed, accept=True):
    """Replace `sbatch` and `squeue`; return the commands that reach each.

    ``listed`` is what `squeue` prints for the arrays of a name. Asked for the
    jobs in the queue, it prints the elements of those arrays. Without
    ``accept`` the launcher stops as `sbatch` returns, before it can save its
    receipt.
    """
    calls = {"sbatch": [], "squeue": []}

    def check_output(command, **kwargs):
        calls[command[0]].append(command)
        if command[0] == "squeue" and "--array" in command:
            arrays = sorted(set(listed.split()))
            return "".join(f"{job}_{i} {job}{i}\n" for job in arrays for i in range(8))
        if command[0] == "squeue":
            return listed
        if not accept:
            raise KeyboardInterrupt
        return "4243\n"

    monkeypatch.setattr(campaign.subprocess, "check_output", check_output)
    return calls


def test_gpu_submission_finds_an_array_whose_receipt_was_not_saved(
    gpu_campaign, monkeypatch
):
    workspace, _, _ = gpu_campaign
    policy = campaign.GYM / POLICY
    receipt = workspace / "campaign/submission.json"
    stopped = slurm(monkeypatch, "", accept=False)
    with pytest.raises(KeyboardInterrupt):
        campaign.submit_knowline(workspace, policy, "team", None)
    (command,) = stopped["sbatch"]
    name = command[2].removeprefix("--job-name=")
    assert not receipt.exists()
    # Slurm lists the array's two tasks under the name that was saved first.
    resumed = slurm(monkeypatch, "4242\n4242\n")
    campaign.submit_knowline(workspace, policy, "team", None)
    assert resumed["sbatch"] == []
    assert resumed["squeue"] == [
        ["squeue", "--noheader", "--states=all", f"--name={name}", "--format=%F"]
    ]
    assert json.loads(receipt.read_text())["job_id"] == "4242"
    assert not (workspace / "campaign/submission-name.json").exists()
    # A further call submits nothing: it looks for shards without a job, and
    # the array's tasks are in the queue.
    campaign.submit_knowline(workspace, policy, "team", None)
    assert resumed["sbatch"] == [] and len(resumed["squeue"]) == 2
    assert resumed["squeue"][1][:3] == ["squeue", "--noheader", "--array"]


def test_gpu_submission_repeats_one_that_never_reached_slurm(gpu_campaign, monkeypatch):
    workspace, _, _ = gpu_campaign
    policy = campaign.GYM / POLICY
    stopped = slurm(monkeypatch, "", accept=False)
    with pytest.raises(KeyboardInterrupt):
        campaign.submit_knowline(workspace, policy, "team", None)
    resumed = slurm(monkeypatch, "")
    campaign.submit_knowline(workspace, policy, "team", None)
    # The array keeps its name, so a later look-up still finds it.
    assert [c[2] for c in resumed["sbatch"]] == [stopped["sbatch"][0][2]]
    receipt = json.loads((workspace / "campaign/submission.json").read_text())
    assert receipt["job_id"] == "4243"


def test_gpu_submission_stops_when_an_unlisted_array_has_run(gpu_campaign, monkeypatch):
    workspace, _, _ = gpu_campaign
    policy = campaign.GYM / POLICY
    slurm(monkeypatch, "", accept=False)
    with pytest.raises(KeyboardInterrupt):
        campaign.submit_knowline(workspace, policy, "team", None)
    # A worker of that array started, and the array has left Slurm's listing.
    (workspace / "campaign/allocations/4242").mkdir(parents=True)
    resumed = slurm(monkeypatch, "")
    with pytest.raises(RuntimeError, match="ran without a saved receipt"):
        campaign.submit_knowline(workspace, policy, "team", None)
    assert resumed["sbatch"] == []
    assert not (workspace / "campaign/submission.json").exists()


def test_compute_worker_checks_runtime_before_replay(entrypoint, monkeypatch):
    invoke, runtime, _ = entrypoint
    run = Mock(side_effect=lambda *args: runtime.assert_called_once_with())
    monkeypatch.setattr(
        campaign, "knowline_modules", lambda path: (None, SimpleNamespace(run=run))
    )
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(SystemExit):
        invoke("worker", "--shard", "1", "--round", "2")
    run.assert_not_called()
    monkeypatch.setenv("SLURM_JOB_ID", "7")
    invoke("worker", "--shard", "1", "--round", "2")
    run.assert_called_once_with(1, 2)


def test_cpu_checks_runtime_before_dispatch(entrypoint, monkeypatch):
    invoke, runtime, workspace = entrypoint
    run = Mock(side_effect=lambda *args: runtime.assert_called_once_with())
    monkeypatch.setattr(campaign, "run_cpu", run)
    invoke("cpu")
    run.assert_called_once_with(workspace, campaign.GYM / POLICY, [])
    # A plan for another host takes that host's cores and memory.
    run.reset_mock(side_effect=True)
    invoke("cpu", "--physical-cores", "8", "--memory-gib", "512")
    assert run.call_args.args[2] == ["--physical-cores", 8, "--memory-gib", 512]


def test_publish_needs_the_collected_exports(entrypoint, monkeypatch):
    invoke, _, workspace = entrypoint
    publish = Mock()
    monkeypatch.setattr(campaign, "publish_results", publish)
    with pytest.raises(SystemExit):
        invoke("publish")
    publish.assert_not_called()
    invoke("publish", "--collection", str(workspace / "exports"))
    publish.assert_called_once()


@pytest.fixture
def collected_exports(tmp_path, monkeypatch):
    """One export file for each of the 360 jobs, holding its job and a new source."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    # Keep the publication's lock file out of the machine's temporary directory.
    locks = tmp_path / "locks"
    locks.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(locks))
    cases = json.loads(
        (campaign.GYM / "leaderboards/60traces/inputs/catalog.json").read_text()
    )["cases"]
    collection = tmp_path / "exports"
    for kind, planners in (
        ("cpu", campaign.CPU_PLANNERS),
        ("knowline", ["knowline31b"]),
    ):
        (collection / kind).mkdir(parents=True)
        for case in cases:
            for planner in planners:
                job_id = f"{case['case_id']}-{planner}"
                (collection / kind / f"{job_id}.json").write_text(
                    json.dumps({"job_id": job_id, "source_sha256": "new-" + job_id})
                )
    return collection


def test_publish_rejects_an_export_that_does_not_hold_its_job(
    collected_exports, tmp_path
):
    (collected_exports / "cpu/A-HT-S01-keda.json").write_text("{}")
    with pytest.raises(ValueError, match="does not hold the export of A-HT-S01-keda"):
        campaign.publish_results(collected_exports, tmp_path / "published")
    assert not (tmp_path / "published").exists()


def test_publish_requires_every_saved_result_to_be_replaced(
    collected_exports, tmp_path, monkeypatch
):
    monkeypatch.syspath_prepend(str(campaign.GYM / "leaderboards/60traces"))
    publisher = importlib.import_module("publish_latest")
    # A merge that reports a complete campaign and leaves the saved results.
    monkeypatch.setattr(
        publisher, "refresh", lambda inputs, exports: {"counts": {"completed": 360}}
    )
    with pytest.raises(ValueError, match="kept an earlier result") as error:
        campaign.publish_results(collected_exports, tmp_path / "published")
    assert "A-HT-S01-keda" in str(error.value) and "A-HT-S01-static" in str(error.value)
    assert not (tmp_path / "published").exists()


def test_publish_holds_the_lock_of_its_output(collected_exports, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(campaign.GYM / "leaderboards/60traces"))
    publisher = importlib.import_module("publish_latest")
    timelines = importlib.import_module("extract_timelines")
    output = tmp_path / "published"
    seen = []

    def refresh(inputs, exports):
        # Another publication of the same output would wait here.
        lock = timelines.lock_path(output / "inputs")
        descriptor = os.open(lock, os.O_RDONLY | os.O_CREAT, 0o644)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            seen.append("free")
        except BlockingIOError:
            seen.append("held")
        finally:
            os.close(descriptor)
        return {"counts": {"completed": 0}}

    monkeypatch.setattr(publisher, "refresh", refresh)
    with pytest.raises(ValueError, match="requires all 360"):
        campaign.publish_results(collected_exports, output)
    assert seen == ["held"]


def test_status_does_not_check_the_runtime(entrypoint):
    invoke, runtime, _ = entrypoint
    invoke("status")
    runtime.assert_not_called()


def fake_prepare(monkeypatch):
    """Replace the child scripts; return the policy paths given to preparation."""
    prepared = []

    def invoke(script, *arguments):
        if script != "scripts/prepare_comparison.py":
            return
        _, policy_path, _, output = arguments
        prepared.append(policy_path)
        jobs = [{"planner": p} for p in campaign.CPU_PLANNERS for _ in range(60)]
        output.mkdir()
        (output / "plan.json").write_text(json.dumps({"jobs": jobs}))

    monkeypatch.setattr(campaign, "invoke", invoke)
    return prepared


def test_cpu_policy_copy_resolves_the_per_case_file(monkeypatch, tmp_path):
    source = campaign.GYM / "configs/60traces/comparison.yaml"
    prepared = fake_prepare(monkeypatch)
    campaign.run_cpu(tmp_path, source)

    (policy_path,) = prepared
    assert policy_path == tmp_path / "cpu-policy.yaml"
    policy = yaml.safe_load(policy_path.read_text())
    original = yaml.safe_load(source.read_text())
    assert policy["dynamo_planner_config"] == campaign.PLANNER_CONFIG_COPY
    cases = prepare.load_planner_configs(policy, policy_path.parent)
    assert len(cases) == 60
    assert cases == prepare.load_planner_configs(original, source.parent)


PER_CASE = '{"schema_version": 1, "cases": {}}'


@pytest.mark.parametrize(
    "name",
    ["by-case.json", "cases/by-case.json", "cpu-policy.yaml"],
    ids=["other_name", "subdirectory", "name_of_the_policy_copy"],
)
def test_cpu_policy_copies_the_per_case_file_under_one_name(
    monkeypatch, tmp_path, name
):
    policy_path = tmp_path / "policy/policy.yaml"
    (policy_path.parent / name).parent.mkdir(parents=True, exist_ok=True)
    (policy_path.parent / name).write_text(PER_CASE)
    policy_path.write_text(yaml.safe_dump({"dynamo_planner_config": name}))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    fake_prepare(monkeypatch)

    campaign.run_cpu(workspace, policy_path)

    policy = yaml.safe_load((workspace / "cpu-policy.yaml").read_text())
    assert policy["dynamo_planner_config"] == campaign.PLANNER_CONFIG_COPY
    assert policy["planners"] == list(campaign.CPU_PLANNERS)
    assert (workspace / campaign.PLANNER_CONFIG_COPY).read_text() == PER_CASE
    assert sorted(path.name for path in workspace.iterdir()) == [
        "cpu",
        "cpu-policy.yaml",
        campaign.PLANNER_CONFIG_COPY,
    ]


def test_cpu_policy_in_the_workspace_keeps_its_per_case_file(monkeypatch, tmp_path):
    per_case = tmp_path / campaign.PLANNER_CONFIG_COPY
    per_case.write_text(PER_CASE)
    policy_path = tmp_path / "policy.yaml"
    policy_path.write_text(
        yaml.safe_dump({"dynamo_planner_config": campaign.PLANNER_CONFIG_COPY})
    )
    fake_prepare(monkeypatch)

    campaign.run_cpu(tmp_path, policy_path)

    assert per_case.read_text() == PER_CASE
    policy = yaml.safe_load((tmp_path / "cpu-policy.yaml").read_text())
    assert policy["dynamo_planner_config"] == campaign.PLANNER_CONFIG_COPY


@pytest.mark.parametrize("kind", ["missing", "directory"])
def test_cpu_policy_needs_a_regular_per_case_file(monkeypatch, tmp_path, kind):
    policy_path = tmp_path / "policy/policy.yaml"
    policy_path.parent.mkdir()
    policy_path.write_text(yaml.safe_dump({"dynamo_planner_config": "by-case.json"}))
    if kind == "directory":
        (policy_path.parent / "by-case.json").mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    invoke = Mock()
    monkeypatch.setattr(campaign, "invoke", invoke)

    with pytest.raises(ValueError, match="dynamo_planner_config: not a file: .*by-"):
        campaign.run_cpu(workspace, policy_path)

    invoke.assert_not_called()
    assert list(workspace.iterdir()) == []


@pytest.mark.parametrize(
    "name",
    ["{outside}", "../by-case.json", "cases/../../by-case.json", 3, ""],
    ids=["absolute", "parent", "parent_inside", "number", "empty"],
)
def test_cpu_policy_rejects_a_per_case_file_outside_its_directory(
    monkeypatch, tmp_path, name
):
    outside = tmp_path / "by-case.json"
    outside.write_text('{"schema_version": 1, "cases": {}}')
    if name == "{outside}":
        name = str(outside)
    policy_path = tmp_path / "policy/policy.yaml"
    policy_path.parent.mkdir()
    policy_path.write_text(yaml.safe_dump({"dynamo_planner_config": name}))
    workspace = tmp_path / "policy/workspace"
    workspace.mkdir()
    invoke = Mock()
    monkeypatch.setattr(campaign, "invoke", invoke)

    with pytest.raises(ValueError, match="dynamo_planner_config must be a file path"):
        campaign.run_cpu(workspace, policy_path)

    invoke.assert_not_called()
    assert list(workspace.iterdir()) == []


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("{", "not valid JSON"),
        ('{"schema_version": 2, "cases": {}}', "schema_version must be 1"),
        ('{"schema_version": 1, "cases": []}', 'expected a mapping "cases"'),
        (
            '{"schema_version": 1, "cases": {"A-HT-S01": {"min_endpoint": 2}}}',
            "A-HT-S01: keys set by the runner or the resource policy",
        ),
    ],
    ids=["not_json", "schema_version", "cases_not_a_mapping", "reserved_key"],
)
def test_cpu_policy_error_names_the_per_case_file_the_user_wrote(
    monkeypatch, tmp_path, text, message
):
    policy_path = tmp_path / "policy/policy.yaml"
    policy_path.parent.mkdir()
    per_case = policy_path.parent / "by-case.json"
    per_case.write_text(text)
    policy_path.write_text(yaml.safe_dump({"dynamo_planner_config": "by-case.json"}))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    invoke = Mock()
    monkeypatch.setattr(campaign, "invoke", invoke)

    with pytest.raises(ValueError) as caught:
        campaign.run_cpu(workspace, policy_path)

    assert str(caught.value).startswith(f"{per_case}: ")
    assert message in str(caught.value)
    invoke.assert_not_called()
    assert list(workspace.iterdir()) == []


def test_every_per_case_file_of_preparation_has_a_workspace_copy():
    keys = {key for key, _ in prepare.PER_CASE.values()}
    assert set(campaign.PER_CASE_COPIES) == keys
    assert len(set(campaign.PER_CASE_COPIES.values())) == len(campaign.PER_CASE_COPIES)


def test_cpu_policy_copies_the_keda_reactive_and_mpc_files(monkeypatch, tmp_path):
    names = {
        "keda_config": "keda.json",
        "reactive_config": "tuned/reactive.json",
        "dynamo_mpc_config": "mpc.json",
    }
    policy_path = tmp_path / "policy/policy.yaml"
    (policy_path.parent / "tuned").mkdir(parents=True)
    texts = {
        key: json.dumps({"schema_version": 1, "description": key, "cases": {}})
        for key in names
    }
    for key, name in names.items():
        (policy_path.parent / name).write_text(texts[key])
    policy_path.write_text(yaml.safe_dump(names))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    fake_prepare(monkeypatch)

    campaign.run_cpu(workspace, policy_path)

    policy = yaml.safe_load((workspace / "cpu-policy.yaml").read_text())
    assert "dynamo_planner_config" not in policy
    for key in names:
        assert policy[key] == campaign.PER_CASE_COPIES[key]
        assert (workspace / policy[key]).read_text() == texts[key]


@pytest.mark.parametrize(
    ("reactive", "message"),
    [
        (
            '{"schema_version": 1, "cases": {"A-HT-S01": {"max_decode": 2}}}',
            r"keda-config\.json: A-HT-S01: keys set by the resource policy",
        ),
        (PER_CASE, "reactive_config: .*keda-config.json is where the copy of keda_"),
    ],
    ids=["reserved_key", "place_of_another_copy"],
)
def test_cpu_policy_checks_the_keda_and_reactive_files_first(
    monkeypatch, tmp_path, reactive, message
):
    # The policy is in the workspace, and the Reactive file has the name of
    # the KEDA copy: copying the KEDA file would replace it.
    files = {
        "keda.json": PER_CASE,
        "keda-config.json": reactive,
        "policy.yaml": yaml.safe_dump(
            {"keda_config": "keda.json", "reactive_config": "keda-config.json"}
        ),
    }
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    invoke = Mock()
    monkeypatch.setattr(campaign, "invoke", invoke)

    with pytest.raises(ValueError, match=message):
        campaign.run_cpu(tmp_path, tmp_path / "policy.yaml")

    invoke.assert_not_called()
    assert {p.name: p.read_text() for p in tmp_path.iterdir()} == files


def test_cpu_policy_file_may_have_the_copy_name_of_an_unset_key(monkeypatch, tmp_path):
    # Without keda_config nothing is copied to keda-config.json, so the
    # Reactive file may have that name.
    (tmp_path / "keda-config.json").write_text(PER_CASE)
    (tmp_path / "policy.yaml").write_text(
        yaml.safe_dump({"reactive_config": "keda-config.json"})
    )
    fake_prepare(monkeypatch)

    campaign.run_cpu(tmp_path, tmp_path / "policy.yaml")

    policy = yaml.safe_load((tmp_path / "cpu-policy.yaml").read_text())
    assert policy["reactive_config"] == "reactive-config.json"
    assert "keda_config" not in policy
    for name in ("keda-config.json", "reactive-config.json"):
        assert (tmp_path / name).read_text() == PER_CASE
