# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check dispatch without a runtime, submitting jobs or running replay."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_campaign as campaign

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]
POLICY = "configs/60traces/comparison.yaml"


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
    import run_knowline as parallel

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
    submitted = []

    def sbatch(command, **kwargs):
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
    # One array task per node queue, all at once, on nodes of the planned shape.
    assert command[2:] == [
        "--array=0-2%3",
        "--cpus-per-task=64",
        "--mem=512G",
        "--account=team",
        str(parallel.BATCH),
    ]
    plan = json.loads(parallel.PLAN.read_text())
    assert plan["node"]["gpus"] == 4 and plan["lanes_per_node"] == 2
    receipt = json.loads((workspace / "campaign/submission.json").read_text())
    assert receipt["nodes"] == 3
    # The receipt prevents a second submission; the plan keeps its node shape.
    campaign.submit_knowline(workspace, policy, "team", None)
    assert len(submitted) == 1
    with pytest.raises(ValueError, match="another value of: lanes_per_node, nodes"):
        campaign.submit_knowline(
            workspace, policy, "team", None, nodes=2, lanes_per_node=4
        )


def test_gpu_submission_defaults_to_the_reference_nodes(gpu_campaign):
    workspace, submitted, parallel = gpu_campaign
    campaign.submit_knowline(workspace, campaign.GYM / POLICY, None, "gpu")
    (command,) = submitted
    assert command[2:] == [
        "--array=0-1%2",
        "--cpus-per-task=64",
        "--mem=1900G",
        "--partition=gpu",
        str(parallel.BATCH),
    ]
    assert json.loads(parallel.PLAN.read_text())["node"] == parallel.node_shape(4)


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
    import prepare_comparison as prepare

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
