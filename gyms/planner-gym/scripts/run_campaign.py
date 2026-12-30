#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single entry point for CPU replay, KnowLine execution on GPU nodes and publication."""

from __future__ import annotations

import argparse
import fcntl
import getpass
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

import yaml

GYM = Path(__file__).resolve().parents[1]
CPU_PLANNERS = ("mpc", "planner", "keda", "reactive", "static", "rl")
PLANNER_CONFIG_COPY = "dynamo-planner-config.json"
# Policy keys that name a per-case file, and the name of its workspace copy.
PER_CASE_COPIES = {
    "dynamo_planner_config": PLANNER_CONFIG_COPY,
    "keda_config": "keda-config.json",
    "reactive_config": "reactive-config.json",
    "dynamo_mpc_config": "dynamo-mpc-config.json",
}


def invoke(script, *arguments):
    subprocess.run(
        [sys.executable, str(GYM / script), *map(str, arguments)],
        cwd=GYM,
        check=True,
    )


def check_runtime():
    """Stop before any replay when Dynamo's replay runtime is not installed."""
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "from dynamo.replay import TelemetryOptions, run_trace_replay",
        ],
        capture_output=True,
        text=True,
    )
    if completed.returncode:
        raise RuntimeError(
            "Dynamo's replay runtime is not installed in this environment. "
            "Run scripts/setup_simulation_env.sh first.\n" + completed.stderr[-2000:]
        )


def run_cpu(workspace, policy_path, host=()):
    """Prepare the CPU plan once, then run or resume it.

    ``host`` holds the options of ``prepare_comparison.py`` that describe the
    launch host, for a plan that is prepared on another machine.
    """
    directory = workspace / "cpu"
    plan = directory / "plan.json"
    if not plan.exists():
        from prepare_comparison import (
            load_autoscaler_configs,
            load_planner_configs,
            per_case_path,
        )

        policy = yaml.safe_load(policy_path.read_text())
        policy["planners"] = list(CPU_PLANNERS)
        # Checked before anything is written to the workspace, so that an
        # error names the file the user wrote and not the workspace copy.
        load_planner_configs(policy, policy_path.parent)
        load_autoscaler_configs(policy, policy_path.parent)
        sources = {
            key: per_case_path(policy, policy_path.parent, key)
            for key in PER_CASE_COPIES
        }
        targets = {key: workspace / name for key, name in PER_CASE_COPIES.items()}
        for key, source in sources.items():
            for other, target in targets.items():
                # A copy must not replace the file that another key names. A
                # key that the policy does not set has no copy.
                if source is None or other == key or sources[other] is None:
                    continue
                if source.resolve() == target.resolve():
                    raise ValueError(
                        f"{key}: {source} is where the copy of {other} goes; "
                        "rename the file"
                    )
        for key, source in sources.items():
            if source is None:
                continue
            # The policy copy names a per-case file relative to itself, so
            # the file is copied next to it, under one fixed name.
            if not (targets[key].exists() and source.samefile(targets[key])):
                shutil.copyfile(source, targets[key])
            policy[key] = PER_CASE_COPIES[key]
        selected = workspace / "cpu-policy.yaml"
        selected.write_text(yaml.safe_dump(policy, sort_keys=False))
        invoke(
            "scripts/prepare_comparison.py",
            "--policy",
            selected,
            "--output",
            directory,
            *host,
        )
    saved = json.loads(plan.read_text())
    if len(saved["jobs"]) != 360 or {j["planner"] for j in saved["jobs"]} != set(
        CPU_PLANNERS
    ):
        raise ValueError("Expected the complete 360-job CPU campaign")
    invoke(
        "scripts/run_comparison.py",
        plan,
        "--rolling",
        "--execute",
        "--keep-going",
        *(["--resume-pending"] if (directory / "status.json").exists() else []),
    )
    invoke(
        "leaderboards/60traces/export_completed.py",
        directory,
        workspace / "exports/cpu",
    )


def knowline_modules(workspace):
    # The campaign modules read their locations from the environment on import.
    os.environ["PLANNER_GYM"] = str(GYM)
    os.environ["PLANNER_PYTHON"] = sys.executable
    os.environ["PLANNER_CAMPAIGN_WORKSPACE"] = str(workspace)
    os.environ["KNOWLINE_WORKSPACE"] = str(workspace / "knowline")
    os.environ["KNOWLINE_PARALLEL_PLAN"] = str(
        workspace / "knowline/campaign/parallel-plan.json"
    )
    os.environ["KNOWLINE_BATCH"] = str(GYM / "scripts/knowline.sbatch")
    import knowline_campaign
    import run_knowline

    return knowline_campaign, run_knowline


def queued_array(name):
    """ID of the job array that Slurm lists under ``name``, or None.

    The listing includes the jobs that ended within the scheduler's retention
    time.
    """
    listed = subprocess.check_output(
        ["squeue", "--noheader", "--states=all", "--name=" + name, "--format=%F"],
        text=True,
    ).split()
    return listed[0] if listed else None


def active_jobs():
    """The IDs of this user's jobs that Slurm holds as pending or running.

    An element of a job array is listed under `<array>_<index>` and under the
    ID of its own.
    """
    listed = subprocess.check_output(
        [
            "squeue",
            "--noheader",
            "--array",
            "--user=" + getpass.getuser(),
            "--format=%i %A",
        ],
        text=True,
    )
    return set(listed.split())


def shard_jobs(core, array, shard):
    """The jobs that worked on a shard or were queued for it, and its last round."""
    jobs, last = {f"{array}_{shard}"}, 0
    for started in (core.ROOT / "allocations").glob("*/started.json"):
        record = json.loads(started.read_text())
        if record["shard"] != shard:
            continue
        jobs.add(started.parent.name)
        last = max(last, record["round"])
        successor = started.parent / "successor.json"
        if successor.exists():
            jobs.add(json.loads(successor.read_text())["job_id"])
    restarts = core.ROOT / "shards" / f"{shard:02d}" / "restarts.json"
    if restarts.exists():
        for entry in json.loads(restarts.read_text())["jobs"]:
            jobs.add(entry["job_id"])
            last = max(last, entry["round"])
    return jobs, last


def restart_lost_shards(core, parallel, plan, array, account, partition):
    """Queue a worker for every unfinished shard that no job works on.

    A worker queues its successor once its allocation has started. One that
    Slurm ends before that leaves its shard without a job, and Slurm does not
    restart it. Such a shard gets a new worker here, for its next round. A
    shard whose worker runs, or has a job pending, is left alone: the worker
    holds the shard's lock, and Slurm lists the job. Returns the job queued
    for each restarted shard.
    """
    active = None
    restarted = {}
    for shard, entry in enumerate(plan["shards"]):
        if all(
            core.read_state(case)["state"] in core.TERMINAL
            for case in entry["case_ids"]
        ):
            continue
        shard_root = core.ROOT / "shards" / f"{shard:02d}"
        shard_root.mkdir(parents=True, exist_ok=True)
        with (shard_root / "allocation.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if active is None:
                active = active_jobs()
            jobs, last = shard_jobs(core, array, shard)
            if jobs & active or last >= plan["max_rounds_per_shard"]:
                continue
            job = subprocess.check_output(
                [
                    "sbatch",
                    "--parsable",
                    *parallel.node_options(plan["node"], plan["gpu_resource"]),
                    *(["--account=" + account] if account else []),
                    *(["--partition=" + partition] if partition else []),
                    str(parallel.BATCH),
                    str(shard),
                    str(last + 1),
                ],
                cwd=GYM,
                text=True,
            ).strip()
            # Saved under the lock: the next call finds this job in Slurm's
            # list instead of queueing another one.
            restarts = shard_root / "restarts.json"
            earlier = (
                json.loads(restarts.read_text())["jobs"] if restarts.exists() else []
            )
            core.save(
                restarts,
                {
                    "jobs": [
                        *earlier,
                        {"job_id": job, "round": last + 1, "submitted_at": core.now()},
                    ]
                },
            )
            restarted[shard] = job
    return restarted


def submit_knowline(workspace, policy_path, account, partition, **shape):
    """Prepare the GPU campaign once, then submit one array task per node queue.

    ``shape`` holds the options of ``run_knowline.prepare`` that differ from
    the reference nodes: ``nodes``, ``lanes_per_node``, ``cpu_cores`` and
    ``memory_gib``. A call for a campaign that is already submitted does not
    submit it again; it restarts the shards that lost their job.
    """
    core, parallel = knowline_modules(workspace)
    model = core.BASE / "models/KnowLine-31B-Gen1-8f052a8/model-manifest.json"
    if not model.exists():
        raise FileNotFoundError(
            "Prepare the pinned KnowLine model first; see docs/comparison-60.md"
        )
    if not (core.ROOT / "plan.json").exists():
        core.prepare(policy=yaml.safe_load(policy_path.read_text()))
    prepared = parallel.PLAN.exists()
    if not prepared:
        parallel.prepare(**shape)
    plan = parallel.check_plan()
    queues = len(plan["shards"])
    if prepared:
        # The plan fixes the node shape; a later call cannot change it.
        planned = {
            "lanes_per_node": plan["lanes_per_node"],
            "cpu_cores": plan["node"]["cpu_cores"],
            "memory_gib": plan["node"]["memory_gib"],
        }
        differing = [
            key for key, value in planned.items() if shape.get(key, value) != value
        ]
        # Fewer cases than nodes leave no empty queue.
        cases = sum(len(shard["case_ids"]) for shard in plan["shards"])
        if min(shape.get("nodes", queues), cases) != queues:
            differing.append("nodes")
        if differing:
            raise ValueError(
                f"{parallel.PLAN} was prepared with another value of: "
                + ", ".join(differing)
            )
    receipt = core.ROOT / "submission.json"
    if receipt.exists():
        print(receipt.read_text())
        array = json.loads(receipt.read_text())["job_id"].split(";")[0]
        restarted = restart_lost_shards(core, parallel, plan, array, account, partition)
        if restarted:
            print(json.dumps({"restarted_shards": restarted}))
        print(json.dumps(parallel.aggregate_status()["counts"]))
        return
    # The array's name is saved before the array is submitted. A call that
    # stopped before it saved the receipt leaves the name, and the next call
    # looks the array up instead of submitting a second one.
    named = core.ROOT / "submission-name.json"
    job = None
    if named.exists():
        name = json.loads(named.read_text())["job_name"]
        job = queued_array(name)
        if job is None and any((core.ROOT / "allocations").glob("*")):
            raise RuntimeError(
                f"The array {name} ran without a saved receipt and Slurm no longer "
                "lists it. Check `run_campaign.py status`, then remove "
                f"{named} to submit the campaign again."
            )
    else:
        name = f"planner-knowline-{uuid.uuid4().hex[:8]}"
        core.save(named, {"job_name": name, "created_at": core.now()})
    if job is None:
        job = subprocess.check_output(
            [
                "sbatch",
                "--parsable",
                "--job-name=" + name,
                f"--array=0-{queues - 1}%{queues}",
                *parallel.node_options(plan["node"], plan["gpu_resource"]),
                *(["--account=" + account] if account else []),
                *(["--partition=" + partition] if partition else []),
                str(parallel.BATCH),
            ],
            cwd=GYM,
            text=True,
        ).strip()
    core.save(receipt, {"job_id": job, "submitted_at": core.now(), "nodes": queues})
    named.unlink()
    print(receipt.read_text())


def published_sources(inputs):
    """SHA-256 of the result file behind every published result, by job ID."""
    dynamic = json.loads((inputs / "results.json").read_text())["records"]
    static = json.loads((inputs / "static-latency.json").read_text())["records"]
    return {
        **{record["job_id"]: record["source_sha256"] for record in dynamic},
        **{
            record["result"]["case_id"] + "-static": record["source_sha256"]
            for record in static
        },
    }


def publish_results(collection, output):
    """Publish the collected exports of all 420 runs in place of the saved results."""
    code = GYM / "leaderboards/60traces"
    sys.path.insert(0, str(code))
    from build_leaderboards import stale_pages
    from extract_timelines import exclusive
    from publish_latest import publish, refresh

    cases = {
        c["case_id"]
        for c in json.loads((code / "inputs/catalog.json").read_text())["cases"]
    }
    exported = {}
    for kind, planners in (("cpu", CPU_PLANNERS), ("knowline", ("knowline31b",))):
        expected = {f"{case}-{planner}" for case in cases for planner in planners}
        files = {p.stem: p for p in (collection / kind).glob("*.json")}
        if set(files) != expected:
            raise ValueError(
                f"Expected all completed {kind} exports; missing: {sorted(expected - set(files))}"
            )
        for job_id, path in files.items():
            value = json.loads(path.read_text())
            # The merge passes over a file that names no job, which would keep
            # the saved result of the job the file is named after.
            if value.get("job_id") != job_id:
                raise ValueError(f"{path} does not hold the export of {job_id}")
            exported[job_id] = value.get("source_sha256")
    output.parent.mkdir(parents=True, exist_ok=True)
    # One publication at a time writes `output`: its inputs and its pages are
    # then of one collection. publish_latest.py takes the same lock.
    with (
        exclusive(output / "inputs"),
        tempfile.TemporaryDirectory(
            prefix=".publication-", dir=output.parent
        ) as temporary,
    ):
        stage = Path(temporary)
        shutil.copytree(code / "inputs", stage / "inputs")
        report = refresh(
            stage / "inputs", [collection / "cpu", collection / "knowline"]
        )
        if report["counts"] != {"completed": 420}:
            raise ValueError("Publication requires all 420 validated results")
        published = published_sources(stage / "inputs")
        kept = sorted(job for job in exported if published[job] != exported[job])
        if kept:
            raise ValueError(
                f"Publication kept an earlier result in place of the export of: {kept}"
            )
        # With the inputs, the Traces and Datasets pages are written too, and the
        # time series of a replaced result is dropped.
        trace_view = publish(report, stage, stage / "inputs")
        for path in stage.rglob("*"):
            if path.is_file():
                target = output / path.relative_to(stage)
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(path, target)
        # A page left in the output by an earlier publication is not of this one.
        for path in stale_pages(report, output, trace_view):
            path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("cpu", "knowline", "worker", "collect", "publish", "status")
    )
    parser.add_argument("--workspace", type=Path, default=GYM / "runs/benchmark")
    parser.add_argument(
        "--policy", type=Path, default=GYM / "configs/60traces/comparison.yaml"
    )
    parser.add_argument("--account")
    parser.add_argument("--partition")
    parser.add_argument("--shard", type=int)
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--kind", choices=("cpu", "knowline"))
    parser.add_argument(
        "--collection",
        type=Path,
        help="publish: the directory that holds the cpu and knowline exports",
    )
    parser.add_argument(
        "--physical-cores",
        type=int,
        help="cpu: physical cores of the launch host, when the plan is prepared elsewhere",
    )
    parser.add_argument(
        "--memory-gib",
        type=int,
        help="cpu: RAM of the launch host, when the plan is prepared elsewhere",
    )
    parser.add_argument(
        "--nodes", type=int, help="knowline: GPU nodes that run at once (default 2)"
    )
    parser.add_argument(
        "--lanes-per-node",
        type=int,
        help="knowline: model/replay lanes per node, two GPUs each (default 4)",
    )
    parser.add_argument(
        "--node-cpus", type=int, help="knowline: CPU cores per node (default 64)"
    )
    parser.add_argument(
        "--node-memory-gib",
        type=int,
        help="knowline: GiB RAM per node (default 1900)",
    )
    parser.add_argument("--output", type=Path, default=GYM / "leaderboards/60traces")
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    sys.path.insert(0, str(GYM / "src"))
    os.environ["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(GYM / "src"), os.environ.get("PYTHONPATH")))
    )
    if args.command == "publish":
        if args.collection is None:
            parser.error("publish requires --collection")
        publish_results(args.collection.resolve(), args.output.resolve())
        return
    if args.command == "worker":
        if args.shard is None:
            parser.error("worker requires --shard")
        if sys.platform != "linux":
            parser.error("Replay execution requires Linux")
        if "SLURM_JOB_ID" not in os.environ:
            parser.error("worker runs inside a Slurm allocation of the GPU campaign")
        check_runtime()
        _, parallel = knowline_modules(workspace)
        parallel.run(args.shard, args.round)
        return
    if args.command == "collect":
        if args.kind is None:
            parser.error("collect requires --kind cpu or knowline")
        campaign = workspace / (
            "knowline/campaign" if args.kind == "knowline" else "cpu"
        )
        invoke(
            "leaderboards/60traces/export_completed.py",
            campaign,
            workspace / "exports" / args.kind,
            *(["--knowline"] if args.kind == "knowline" else []),
        )
        return
    if args.command == "status":
        for kind, file in (
            ("cpu", workspace / "cpu/status.json"),
            ("knowline", workspace / "knowline/campaign/parallel-status.json"),
        ):
            print(kind, file.read_text() if file.exists() else "Not started")
        return
    if sys.platform != "linux":
        parser.error(
            "Replay execution requires the configured Linux replay environment"
        )
    workspace.mkdir(parents=True, exist_ok=True)
    with (workspace / f"{args.command}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(
                f"another `run_campaign.py {args.command}` is active in {workspace}"
            )
        if args.command == "cpu":
            check_runtime()
            host = [
                item
                for flag, value in (
                    ("--physical-cores", args.physical_cores),
                    ("--memory-gib", args.memory_gib),
                )
                if value is not None
                for item in (flag, value)
            ]
            run_cpu(workspace, args.policy, host)
        else:
            shape = {
                key: value
                for key, value in (
                    ("nodes", args.nodes),
                    ("lanes_per_node", args.lanes_per_node),
                    ("cpu_cores", args.node_cpus),
                    ("memory_gib", args.node_memory_gib),
                )
                if value is not None
            }
            submit_knowline(
                workspace, args.policy, args.account, args.partition, **shape
            )


if __name__ == "__main__":
    main()
