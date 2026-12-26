# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run a frozen selection with independent model/replay lanes on each GPU node."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import queue
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import knowline_campaign as core
import psutil
from audit_gpu_usage import audit_budget
from autoscaling_arena.jev_report import summarize_decisions

PLAN = Path(os.environ.get("KNOWLINE_PARALLEL_PLAN", core.ROOT / "parallel-plan.json"))
MAX_SERVER_RETRIES = 2
# The nodes the saved results ran on: 64 CPU cores, about 2 TiB RAM and
# eight GPUs for four lanes. Another node shape is a choice of `prepare`.
NODE_CPU_CORES = 64
NODE_MEMORY_GIB = 1900
# Host memory that must be free before a replay starts.
MEMORY_HEADROOM_GIB = 200
BATCH = Path(
    os.environ.get("KNOWLINE_BATCH", Path(__file__).with_name("knowline.sbatch"))
)


GPU_RESOURCE_UNKNOWN = (
    "`scontrol show config` did not report the cluster's resource types "
    "(GresTypes). Set KNOWLINE_GPU_RESOURCE to the resource the cluster "
    "schedules GPUs under, such as gpu, or to an empty value to request none."
)


def node_shape(lanes, cpu_cores=NODE_CPU_CORES, memory_gib=NODE_MEMORY_GIB):
    """What a node of the campaign provides and the memory guards that follow.

    Every lane needs ``GPUS_PER_LANE`` GPUs and two CPU cores. The replay RSS
    guards are those of the reference node, lowered to what a smaller node
    holds after the host headroom: all lanes together, or one case alone.
    """
    for name, value in (
        ("lanes per node", lanes),
        ("CPU cores per node", cpu_cores),
        ("GiB RAM per node", memory_gib),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"Expected a positive integer number of {name}")
    if cpu_cores < 2 * lanes:
        raise ValueError(
            f"{lanes} lanes need {2 * lanes} CPU cores per node, not {cpu_cores}"
        )
    headroom = min(MEMORY_HEADROOM_GIB, memory_gib // 8)
    usable = memory_gib - headroom
    if usable // lanes < 8:
        raise ValueError(
            f"{memory_gib} GiB RAM per node leaves under 8 GiB for each of "
            f"{lanes} lanes"
        )
    return {
        "gpus": core.GPUS_PER_LANE * lanes,
        "cpu_cores": cpu_cores,
        "memory_gib": memory_gib,
        "memory_headroom_gib": headroom,
        "run_memory_gib": min(core.RUN_MEMORY_GIB, usable // lanes),
        "isolated_run_memory_gib": min(core.ISOLATED_RUN_MEMORY_GIB, usable),
    }


def gpu_resource():
    """Generic resource this cluster schedules GPUs under, or "" for none.

    ``KNOWLINE_GPU_RESOURCE`` names it, for example ``gpu`` or ``gpu:h100``,
    and an empty value requests none. Unset, it is ``gpu`` where the cluster's
    Slurm defines that resource type. A cluster that defines none exposes the
    GPUs of an exclusive node without a request, and its partition has to
    hold the nodes of the plan. A cluster whose resource types cannot be read
    is not guessed at: the variable has to say.
    """
    configured = os.environ.get("KNOWLINE_GPU_RESOURCE")
    if configured is not None:
        return configured
    try:
        settings = subprocess.check_output(["scontrol", "show", "config"], text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(GPU_RESOURCE_UNKNOWN) from exc
    for line in settings.splitlines():
        name, _, value = line.partition("=")
        if name.strip() == "GresTypes":
            return "gpu" if "gpu" in value.strip().split(",") else ""
    raise RuntimeError(GPU_RESOURCE_UNKNOWN)


def node_options(node, resource):
    """The `sbatch` options that request this node shape.

    ``resource`` is the plan's ``gpu_resource``. Where the cluster schedules
    GPUs as a resource, the request names the node's GPUs, so an exclusive
    node with fewer of them is not chosen.
    """
    options = [f"--cpus-per-task={node['cpu_cores']}", f"--mem={node['memory_gib']}G"]
    if resource:
        options.append(f"--gres={resource}:{node['gpus']}")
    return options


def assign_shards(cases, lanes_per_node=4, nodes=2):
    """Balance longest cases first across a fixed number of node queues."""
    if type(lanes_per_node) is not int or lanes_per_node < 1:
        raise ValueError("Expected a positive integer number of lanes per node")
    if type(nodes) is not int or nodes < 1:
        raise ValueError("Expected a positive integer node count")
    if not 1 <= len(cases) <= 60 or len({job["case_id"] for job in cases}) != len(
        cases
    ):
        raise ValueError("Expected between one and 60 distinct traces")

    def work(job):
        return job["duration_s"] * (2.02 if job["group"].startswith("D") else 0.67)

    ordered = sorted(
        cases,
        key=lambda job: (
            -work(job),
            -job["bytes"],
            job["case_id"],
        ),
    )
    shards = [{"shard": i, "case_ids": []} for i in range(min(nodes, len(cases)))]
    loads = [0.0] * len(shards)
    for job in ordered:
        owner = min(range(len(shards)), key=lambda i: (loads[i], i))
        shards[owner]["case_ids"].append(job["case_id"])
        loads[owner] += work(job)
    return shards


def prepare(
    *,
    lanes_per_node=4,
    nodes=2,
    cpu_cores=NODE_CPU_CORES,
    memory_gib=NODE_MEMORY_GIB,
):
    if PLAN.exists():
        raise RuntimeError("Parallel plan already exists; inspect before replacing")
    original_path = core.ROOT / "plan.json"
    original = json.loads(original_path.read_text())
    if not core.digest(core.__file__) == original["launcher_sha256"]:
        raise ValueError(
            "scripts/knowline_campaign.py changed since the campaign was prepared"
        )
    for job in original["cases"]:
        if not core.digest(job["config"]) == job["config_sha256"]:
            raise ValueError(
                f"{job['config']}: config changed since the campaign was prepared"
            )
        trace = core.TRACE_DIR / f"{job['case_id']}.jsonl"
        if not trace.stat().st_size == job["bytes"]:
            raise ValueError(f"{trace}: size differs from the prepared campaign")
    node = node_shape(lanes_per_node, cpu_cores, memory_gib)
    shards = assign_shards(original["cases"], lanes_per_node, nodes)
    plan = {
        "created_at": core.now(),
        "model": core.MODEL,
        "model_revision": core.REVISION,
        "shards": shards,
        "maximum_parallel_traces": sum(
            min(lanes_per_node, len(shard["case_ids"])) for shard in shards
        ),
        "maximum_concurrent_nodes": len(shards),
        "lanes_per_node": lanes_per_node,
        "node": node,
        # Read once, where the campaign is prepared: the array and every
        # successor request the same nodes.
        "gpu_resource": gpu_resource(),
        "original_plan_sha256": core.digest(original_path),
        "core_sha256": core.digest(core.__file__),
        "wrapper_sha256": core.digest(__file__),
        "batch_sha256": core.digest(BATCH),
        "round_work_budget_s": 13200,
        "max_rounds_per_shard": 16,
    }
    core.save(PLAN, plan)
    print(
        json.dumps(
            {
                "prepared_shards": len(plan["shards"]),
                "maximum_parallel_traces": plan["maximum_parallel_traces"],
                "maximum_gpus": len(plan["shards"]) * node["gpus"],
                "plan": str(PLAN),
            },
            indent=2,
        ),
        flush=True,
    )


def check_plan():
    plan = json.loads(PLAN.read_text())
    if not core.digest(__file__) == plan["wrapper_sha256"]:
        raise ValueError(
            "scripts/run_knowline.py changed since the parallel plan was prepared"
        )
    if not core.digest(core.__file__) == plan["core_sha256"]:
        raise ValueError(
            "scripts/knowline_campaign.py changed since the parallel plan was prepared"
        )
    if not core.digest(BATCH) == plan["batch_sha256"]:
        raise ValueError(f"{BATCH} changed since the parallel plan was prepared")
    if not core.digest(core.ROOT / "plan.json") == plan["original_plan_sha256"]:
        raise ValueError(
            "the campaign's plan.json changed since the parallel plan was prepared"
        )
    return plan


def recover_case(case):
    """Recover a stopped allocation without losing its successful result or prefix."""
    directory = core.ROOT / "cases" / case
    state = core.read_state(case)
    if state["state"] != "running":
        return
    try:
        rows = core.harvest(directory, state)
    except ValueError as exc:
        # The log of the stopped attempt contradicts the saved decisions. The
        # saved prefix stays and the case fails here, so that no later
        # allocation reads the log again and stops on it before the other
        # cases of the shard.
        state.update(
            state="failed",
            updated_at=core.now(),
            last_error={
                "case_id": case,
                "type": type(exc).__name__,
                "message": f"Decision log rejected: {exc}",
            },
        )
        core.save(directory / "state.json", state)
        return
    attempt = state["attempts"][-1]
    result_path = Path(attempt["directory"]) / "results.json"
    report = json.loads(result_path.read_text()) if result_path.exists() else {}
    results = report.get("results", [])
    ok = (
        report.get("summary", {}).get("status") == "ok"
        and len(results) == 1
        and (results[0].get("status") == "ok")
        and (results[0].get("autoscaler") == "KnowLine-31B")
    )
    if ok:
        try:
            state["budget_audit"] = audit_budget(
                Path(attempt["directory"]) / "session",
                results[0]["runtime"]["gpu_budget"],
            )
        except (ValueError, KeyError, OSError) as exc:
            # A result whose telemetry fails the audit, or cannot be read, is a
            # failed case, not a reason to stop the other cases of the shard.
            state.update(
                state="failed",
                last_error={
                    "case_id": case,
                    "type": type(exc).__name__,
                    "message": f"GPU budget audit rejected the result: {exc}",
                },
            )
        else:
            state.update(
                state="completed",
                result=str(result_path),
                results_sha256=core.digest(result_path),
                completed_at=core.now(),
                decision_summary=summarize_decisions(
                    directory / "saved-decisions.jsonl"
                ),
            )
    else:
        attempt.update(interrupted=True, recovered_at=core.now())
        state.update(state="pending_continuation", saved_decisions=len(rows))
    state["updated_at"] = core.now()
    core.save(directory / "state.json", state)


def shard_status(shard, cases, **details):
    states = {case: core.read_state(case) for case in cases}
    counts = {}
    for row in states.values():
        counts[row["state"]] = counts.get(row["state"], 0) + 1
    value = {
        "updated_at": core.now(),
        "shard": shard,
        "counts": counts,
        "case_ids": cases,
        **details,
    }
    core.save(core.ROOT / "shards" / f"{shard:02d}" / "state.json", value)
    return value


def aggregate_status():
    """One writer publishes campaign status while shards update separate cases."""
    with (core.ROOT / "parallel-status.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        original = json.loads((core.ROOT / "plan.json").read_text())
        states = {
            job["case_id"]: core.read_state(job["case_id"]) for job in original["cases"]
        }
        counts = {}
        for row in states.values():
            counts[row["state"]] = counts.get(row["state"], 0) + 1
        result = {
            "updated_at": core.now(),
            "total": len(original["cases"]),
            "counts": counts,
            "cases": states,
        }
        core.save(core.ROOT / "parallel-status.json", result)
        if counts.get("completed") == len(original["cases"]):
            (core.ROOT / "CAMPAIGN_COMPLETE").write_text(core.now() + "\n")
        return result


def input_ready(job):
    """Whether the expanded trace of a case is staged at its planned size."""
    trace = core.TRACE_DIR / f"{job['case_id']}.jsonl"
    return trace.is_file() and trace.stat().st_size == job["bytes"]


def select_round(active, lanes):
    """The cases one allocation queues, and whether one lane gets the whole node.

    Regular cases share the lanes. A case that exceeded its memory guard runs
    alone, one per allocation, once no regular case can run: either none is
    left or none has its trace staged. It keeps running alone after a timeout
    or a wait for its trace. Cases without their trace stay queued, so a lane
    records the missing input and moves on.
    """
    regular = [
        job for job in active if not core.runs_alone(core.read_state(job["case_id"]))
    ]
    alone = [job for job in active if job not in regular]
    staged = [job for job in alone if input_ready(job)]
    if regular and (not staged or any(input_ready(job) for job in regular)):
        return regular, lanes == 1
    return regular + (staged or alone)[:1], True


def run_lane(
    lane,
    jobs,
    cpus,
    allocation,
    deadline,
    isolated,
    memory_gib=None,
    headroom_gib=MEMORY_HEADROOM_GIB,
):
    """Reuse healthy servers; resume failed calls only after replacing the server.

    ``memory_gib`` is the RSS guard of each replay of this lane and
    ``headroom_gib`` the free host memory a replay needs before it starts.
    """
    process = None
    generation = 0
    errors = []

    def require_headroom():
        # A lane/server startup failure leaves unstarted cases pending for the
        # next allocation instead of labelling them failed runs.
        if psutil.virtual_memory().available < headroom_gib * 1024**3:
            raise RuntimeError("Insufficient host memory headroom before replay")

    try:
        while deadline - time.monotonic() > 240:
            try:
                job = jobs.get_nowait()
            except queue.Empty:
                break
            case = job["case_id"]
            directory = core.ROOT / "cases" / case
            with (directory / "parallel.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                state = core.read_state(case)
                if state["state"] in core.TERMINAL:
                    continue
                if not input_ready(job):
                    state.update(state="waiting_for_data", updated_at=core.now())
                    core.save(directory / "state.json", state)
                    continue
                while deadline - time.monotonic() > 240:
                    if process is not None and process.poll() is not None:
                        process = None
                    if process is None:
                        require_headroom()
                        logs = allocation
                        if generation:
                            logs = (
                                allocation
                                / "server-restarts"
                                / f"lane-{lane}"
                                / f"start-{generation:03d}"
                            )
                            logs.mkdir(parents=True)
                        generation += 1
                        process, port = core.start_server(lane, cpus, logs)
                    # The model server took its share of host memory by now.
                    require_headroom()
                    try:
                        core.run_case(
                            job, lane, cpus, port, deadline, isolated, memory_gib
                        )
                    except (ValueError, OSError) as exc:
                        # A rejected input or result fails this case only. Any
                        # other error ends the lane with its traceback.
                        state = core.read_state(case)
                        try:
                            core.harvest(directory, state)
                        except ValueError:
                            # The decisions of this attempt contradict the
                            # saved ones, which is the error at hand: the
                            # saved prefix stays as it is.
                            pass
                        error = {
                            "case_id": case,
                            "type": type(exc).__name__,
                            "message": str(exc),
                        }
                        if state["state"] != "completed":
                            state.update(
                                state="failed", updated_at=core.now(), last_error=error
                            )
                            core.save(directory / "state.json", state)
                        errors.append(error)
                    state = core.read_state(case)
                    if core.is_server_failure(state):
                        failures = state.get("server_failures", 0) + 1
                        state.update(
                            state=(
                                "pending_server_retry"
                                if failures <= MAX_SERVER_RETRIES
                                else "failed"
                            ),
                            server_failures=failures,
                            updated_at=core.now(),
                        )
                        core.save(directory / "state.json", state)
                        print(
                            f"{core.now()} {case}: replacing server lane {lane}; transport failure {failures}",
                            flush=True,
                        )
                        if failures > MAX_SERVER_RETRIES:
                            errors.append(
                                {
                                    "case_id": case,
                                    "type": "ServerRetryLimit",
                                    "message": str(state["last_error"]),
                                }
                            )
                    # A timed-out replay can leave an inference in flight. Never
                    # hand that server to another case, even if /health is OK.
                    if state["state"] != "completed":
                        core.stop_server(process)
                        process = None
                    if state["state"] != "pending_server_retry":
                        break
    finally:
        core.stop_server(process)
    return errors


def run(shard, round_number):
    started = time.monotonic()
    plan = check_plan()
    if (
        not 0 <= shard < len(plan["shards"])
        or not 1 <= round_number <= plan["max_rounds_per_shard"]
    ):
        raise ValueError("Invalid shard or continuation round")
    shard_root = core.ROOT / "shards" / f"{shard:02d}"
    shard_root.mkdir(parents=True, exist_ok=True)
    with (shard_root / "allocation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        names = plan["shards"][shard]["case_ids"]
        for name in names:
            recover_case(name)
        status = shard_status(shard, names, round=round_number)
        original = json.loads((core.ROOT / "plan.json").read_text())
        jobs = {job["case_id"]: job for job in original["cases"]}
        active = [
            jobs[name]
            for name in names
            if core.read_state(name)["state"] not in core.TERMINAL
        ]
        if not active:
            aggregate_status()
            print("Shard is finished:", status["counts"], flush=True)
            return
        allocation = core.ROOT / "allocations" / os.environ["SLURM_JOB_ID"]
        allocation.mkdir(parents=True)
        node = plan["node"]
        lanes = plan["lanes_per_node"]
        if psutil.virtual_memory().total < node["memory_gib"] * 1024**3:
            raise RuntimeError(
                f"This campaign was prepared for nodes with {node['memory_gib']} GiB RAM"
            )
        gpu_inventory = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
        )
        if len(gpu_inventory.strip().splitlines()) < node["gpus"]:
            raise RuntimeError(
                f"Expected {node['gpus']} visible GPUs: "
                f"{core.GPUS_PER_LANE} for each of the {lanes} lanes"
            )
        allocated = core.allocated_gpus()
        if allocated is not None and len(allocated) < node["gpus"]:
            raise RuntimeError(
                f"Expected {node['gpus']} allocated GPUs; "
                f"CUDA_VISIBLE_DEVICES lists {len(allocated)}"
            )
        (allocation / "gpus.csv").write_text(gpu_inventory)
        core.save(
            allocation / "started.json",
            {
                "started_at": core.now(),
                "shard": shard,
                "round": round_number,
                "host": os.uname().nodename,
                "case_ids": names,
            },
        )
        if round_number < plan["max_rounds_per_shard"]:
            successor = subprocess.check_output(
                [
                    "sbatch",
                    "--parsable",
                    *(
                        ["--account=" + os.environ["SLURM_JOB_ACCOUNT"]]
                        if os.environ.get("SLURM_JOB_ACCOUNT")
                        else []
                    ),
                    *(
                        ["--partition=" + os.environ["SLURM_JOB_PARTITION"]]
                        if os.environ.get("SLURM_JOB_PARTITION")
                        else []
                    ),
                    *node_options(node, plan["gpu_resource"]),
                    f"--dependency=afterany:{os.environ['SLURM_JOB_ID']}",
                    str(BATCH),
                    str(shard),
                    str(round_number + 1),
                ],
                text=True,
            ).strip()
            core.save(
                allocation / "successor.json",
                {"job_id": successor, "shard": shard, "round": round_number + 1},
            )
        else:
            successor = None
        cpus = sorted(os.sched_getaffinity(0))[: node["cpu_cores"]]
        if len(cpus) < 2 * lanes:
            raise RuntimeError(
                f"{lanes} lanes need {2 * lanes} allocated CPU cores, not {len(cpus)}"
            )
        deadline = started + plan["round_work_budget_s"]
        chosen, isolated = select_round(active, lanes)
        active_lanes = 1 if isolated else min(lanes, len(chosen))
        width = len(cpus) // active_lanes
        pending = queue.Queue()
        for job in chosen:
            pending.put(job)
        errors = []
        failures = []
        with ThreadPoolExecutor(max_workers=active_lanes) as pool:
            futures = [
                pool.submit(
                    run_lane,
                    lane,
                    pending,
                    cpus[lane * width : (lane + 1) * width],
                    allocation,
                    deadline,
                    isolated,
                    node["isolated_run_memory_gib" if isolated else "run_memory_gib"],
                    node["memory_headroom_gib"],
                )
                for lane in range(active_lanes)
            ]
            for future in futures:
                try:
                    errors.extend(future.result())
                except Exception as exc:  # noqa: BLE001 - raised again below.
                    # The other lanes finish and the shard saves its summary
                    # before the allocation fails with this lane's traceback.
                    failures.append(exc)
                    errors.append({"type": type(exc).__name__, "message": str(exc)})
                    print(errors[-1], flush=True)
        status = shard_status(
            shard, names, round=round_number, job_id=os.environ["SLURM_JOB_ID"]
        )
        aggregate_status()
        unfinished = any(
            core.read_state(name)["state"] not in core.TERMINAL for name in names
        )
        core.save(
            allocation / "finished.json",
            {"finished_at": core.now(), "counts": status["counts"], "errors": errors},
        )
        if not unfinished and successor is not None:
            subprocess.run(["scancel", successor], check=True)
        if unfinished and successor is None:
            core.save(
                shard_root / "ALLOCATION_LIMIT_REACHED.json",
                {"at": core.now(), "counts": status["counts"]},
            )
        print(json.dumps(status), flush=True)
        if failures:
            raise ExceptionGroup("Lanes of the shard stopped on an error", failures)
        if errors:
            raise RuntimeError("Shard encountered errors; inspect its case states")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "run", "status"])
    parser.add_argument("--shard", type=int)
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--lanes-per-node", type=int, default=4)
    parser.add_argument("--nodes", type=int, default=2)
    parser.add_argument("--node-cpus", type=int, default=NODE_CPU_CORES)
    parser.add_argument("--node-memory-gib", type=int, default=NODE_MEMORY_GIB)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(
            lanes_per_node=args.lanes_per_node,
            nodes=args.nodes,
            cpu_cores=args.node_cpus,
            memory_gib=args.node_memory_gib,
        )
    elif args.command == "status":
        print(json.dumps(aggregate_status()["counts"]))
    else:
        if args.shard is None:
            parser.error("run requires --shard")
        if "SLURM_JOB_ID" not in os.environ:
            parser.error("run must be started inside a Slurm allocation")
        run(args.shard, args.round)
