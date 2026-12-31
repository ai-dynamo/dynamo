#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the short or the comprehensive simulation suite, with the session scheduler or another one.

It runs the cells of suites.yaml that can run, and names what the others wait for. It writes each
cell's records and does not score them: ../scoring/score.py does.
"""

from __future__ import annotations

import argparse
import bisect
import copy
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent
SCHEDULE_FILES = ("schedule.json", "templates.jsonl", "hints.jsonl")
# The session scheduler writes its decision logs to the folder that this variable names.
SCHEDULER_LOG_DIR = "DYN_SESSION_SCHEDULER_LOG_DIR"


def load_cells(config: dict[str, Any], suite: str, scheduler: str = "m1") -> list[dict[str, Any]]:
    """The cells of a suite, one per row and seed, with their inputs and needs. A row that only
    changes the session scheduler's own settings has no cells for the others."""
    cells = []
    for row in config["cells"]:
        if scheduler not in row.get("schedulers", [scheduler]):
            continue
        for seed in row.get(suite, []):
            cell = {**config["defaults"], "speed_table": config["speed_table"], **row}
            suffix = "" if scheduler == "m1" else f".{scheduler}"
            cell.update(id=f"{row['name']}-s{seed}{suffix}", seed=seed, scheduler=scheduler)
            cell["folder"] = f"schedules/{row['schedule']}-s{seed}"
            cell["inputs"] = [
                *config["engine_inputs"],
                cell["speed_table"],
                *(f"{cell['folder']}/{name}" for name in SCHEDULE_FILES),
            ]
            cell["needs"] = row.get("needs", [])
            cells.append(cell)
    return cells


def load_checksums(path: Path) -> dict[str, str]:
    """Read a file in the format of sha256sum."""
    lines = [line for line in path.read_text().splitlines() if line and line[0] != "#"]
    return {name: digest for digest, name in (line.split(maxsplit=1) for line in lines)}


def blockers(cell: dict, config: dict, checksums: dict[str, str]) -> list[str]:
    """What stops a cell from running: a need that is not met, or an input that does not exist."""
    return [
        *(need for need in cell["needs"] if not config["needs"][need]["available"]),
        *(f"no input {name}" for name in cell["inputs"] if name not in checksums),
    ]


def check_inputs(cells: list[dict], checksums: dict[str, str], inputs: Path) -> list[str]:
    """Compare the inputs of these cells with their checksums and return what is wrong."""
    wrong = []
    for name in sorted({name for cell in cells for name in cell["inputs"]} & checksums.keys()):
        path = inputs / name
        if not path.is_file():
            wrong.append(f"missing: {name}")
            continue
        digest = hashlib.sha256()
        with path.open("rb") as file:
            while block := file.read(1 << 20):
                digest.update(block)
        if digest.hexdigest() != checksums[name]:
            wrong.append(f"checksum mismatch: {name}")
    return wrong


def set_values(target: Any, values: dict[str, Any]) -> None:
    """Replace values by dotted path. A number is a position in a list."""
    for path, value in values.items():
        *parents, last = path.split(".")
        node = target
        for key in parents:
            if key == "advanced":
                node = node.setdefault(key, {})
            else:
                node = node[int(key) if isinstance(node, list) else key]
        node[int(last) if isinstance(node, list) else last] = value


def cell_promises(cell: dict, config: dict, inputs: Path) -> dict[str, Any]:
    """The session scheduler's policy for this cell. Its tiers, targets, goals and wait limits are
    what every scheduler is judged by."""
    entry = config["policies"][cell["policy"]]
    policy = yaml.safe_load((HERE / entry["base"]).read_text())
    set_values(policy, entry["set"])
    policy["request_classifier"]["parameters"]["speed_table"] = str(inputs / cell["speed_table"])
    return policy


def cell_policy(cell: dict, config: dict, inputs: Path, out: Path) -> dict[str, Any]:
    """The router policy file of the cell's scheduler."""
    promises = cell_promises(cell, config, inputs)
    if cell["scheduler"] == "m1":
        return promises
    policy = yaml.safe_load((HERE / config["schedulers"][cell["scheduler"]]["policy"]).read_text())
    set_values(policy, cell.get("settings", {}).get(cell["scheduler"], {}))
    if cell["scheduler"] == "policy-classes":
        tiers = promises["request_classifier"]["parameters"]["tiers"]
        classes = {entry["name"]: entry for entry in promises["policy_classes"]}
        for entry in policy["policy_classes"]:
            name = tiers[entry["name"]].get("class", promises["default_policy_class"])
            targets = ("slo_ttft_ms", "slo_itl_ms")
            entry.update({key: classes[name][key] for key in targets if key in classes[name]})
    if cell["scheduler"] == "duru":
        table = yaml.safe_load((inputs / cell["speed_table"]).read_text())
        (out / "duru-calibration.json").write_text(json.dumps(duru_calibration(table)))
        policy["request_classifier"]["parameters"]["calibration_path"] = str(
            out / "duru-calibration.json"
        )
    return policy


def duru_calibration(table: dict[str, Any]) -> dict[str, Any]:
    """The step times of a request that runs alone, in Duru's format, from a speed table.

    Prefill: rows are the new tokens of a step, columns the tokens already in its context. A cached
    token costs `prefix_weight` of a new one. Decode: one running turn, by its context length.
    """
    tokens, seconds = table["prefill_tokens"], table["prefill_s"]

    def prefill_ms(work: float) -> float:
        i = min(max(bisect.bisect_left(tokens, work), 1), len(tokens) - 1)
        share = (work - tokens[i - 1]) / (tokens[i] - tokens[i - 1])
        return 1e3 * (seconds[i - 1] + share * (seconds[i] - seconds[i - 1]))

    contexts = [int(context) for context in table["decode_context"]]
    new = [int(count) for count in tokens if count > 0]
    alone = table["decode_s"][: len(contexts)]
    return {
        "prefill": {
            "P": new,
            "D": [0, *contexts],
            "wall_ms": [
                [prefill_ms(count + table["prefix_weight"] * old) for old in (0, *contexts)]
                for count in new
            ],
        },
        "decode": {
            "grid": [{"K": k, "wall_ms": 1e3 * wall} for k, wall in zip(contexts, alone)]
        },
    }


def cell_schedule(cell: dict, config: dict, inputs: Path, out: Path) -> Path:
    """The cell's users, beside its records: the reports read the tier of a user who was never
    served from it. For another scheduler, only the policy class of the users differs."""
    folder = inputs / cell["folder"]
    copy_to = out / "schedule"
    copy_to.mkdir(exist_ok=True)
    as_is = cell["scheduler"] == "m1"
    for name in SCHEDULE_FILES if as_is else SCHEDULE_FILES[1:]:
        if not (copy_to / name).is_symlink():
            (copy_to / name).symlink_to((folder / name).resolve())
    if as_is:
        return copy_to / "schedule.json"
    user_class = config["schedulers"][cell["scheduler"]]["user_class"]
    schedule = json.loads((folder / "schedule.json").read_text())
    for user in schedule["plan"]:
        user["cls"] = user["tier"] if user_class == "tier" else user_class
    (copy_to / "schedule.json").write_text(json.dumps(schedule))
    return copy_to / "schedule.json"


def cell_engine(cell: dict, config: dict, inputs: Path) -> dict[str, Any]:
    def resolve(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: resolve(item) for key, item in value.items()}
        if isinstance(value, str) and value.startswith("@"):
            return str(inputs / value[1:])
        return value

    engine = copy.deepcopy(config["engine"])
    set_values(engine, copy.deepcopy(config["sizes"][cell["size"]]))
    return resolve(engine)


def scheduler_log_folder(out: Path) -> Path:
    """An unused folder for the scheduler's logs. It appends to its files, so the logs of an earlier
    try that did not finish are kept under another name."""
    folder = out / "scheduler"
    if folder.exists():
        number = 1
        while (kept := out / f"scheduler.unfinished-{number}").exists():
            number += 1
        folder.rename(kept)
    return folder


def write_records(out: Path, metrics: dict[str, Any], metadata: dict[str, Any]) -> None:
    """Write one line per request to requests.jsonl, and the rest of the report to report.json."""
    native = dict(metadata["native_report"])
    requests = native.pop("per_request")
    if not requests:
        raise RuntimeError("the replay returned no per-request records")
    with (out / "requests.jsonl").open("w") as file:
        for request in requests:
            file.write(json.dumps(request) + "\n")
    # Last, and under another name first, so that a report.json is always a finished cell.
    partial = out / "report.json.partial"
    report = {"metrics": metrics, "metadata": {**metadata, "native_report": native}}
    partial.write_text(json.dumps(report))
    partial.rename(out / "report.json")


def run_cell(cell: dict, config: dict, inputs: Path, out: Path) -> None:
    """Run one cell in this process, through AISimulate's public config and Dynamo's runner."""
    from aisim.compiler import prediction_to_replay_spec
    from aisim.config.cli import CorePredictionConfig
    from aisim.config_adapter import resolve_config_adapters
    from aisim.predict import compile_prediction_adapters
    from aisim.sweeper.replay import ReplayOutputRequirements
    from dynamo.replay.simulation import DynamoReplayRunnerFactory

    os.environ[SCHEDULER_LOG_DIR] = str(scheduler_log_folder(out))
    policy_path = out / "policy.yaml"
    policy = cell_policy(cell, config, inputs, out)
    policy_path.write_text(yaml.safe_dump(policy, sort_keys=False))
    promises = cell_promises(cell, config, inputs)
    (out / "promises.yaml").write_text(yaml.safe_dump(promises, sort_keys=False))
    engine = cell_engine(cell, config, inputs)
    engine["fpm_profile"] = json.loads(Path(engine["fpm_profile"]).read_text())
    prediction = CorePredictionConfig.model_validate(
        {
            # The users schedule replaces this traffic.
            "traffic": {
                "source": {"type": "synthetic", "input_tokens": 1024, "output_tokens": 128},
                "load": {"type": "concurrency", "concurrency": 1},
                "stop": {"requests": 1},
            },
            "engine": engine,
        }
    )
    spec = prediction_to_replay_spec(
        prediction,
        adapter_specs=compile_prediction_adapters(
            prediction,
            {"router": {"policy": "kv_router", "policy_config": str(policy_path)}},
            resolve_config_adapters(["dynamo.router"]),
            stack="dynamo",
        ),
    )
    # Settings of the replay spec that the prediction config has no field for.
    spec.workload["max_sim_time_ms"] = cell["hours"] * 3_600_000.0
    prefill = spec.backend_deployment.prefill_engine_args
    prefill["speedup_ratio"] = prefill.get("speedup_ratio", 1.0) / config["prefill_time_factor"]
    for hook in spec.runtime_hooks:
        if hook.provider == "dynamo.router":
            hook.config["router_config"]["shared_cache_type"] = "vllm_mooncake"

    runner = DynamoReplayRunnerFactory(
        users_schedule=str(cell_schedule(cell, config, inputs, out)),
        refusal_log_path=str(out / "refusals.jsonl"),
        overlap_refresh_after_s=config["overlap_refresh_after_s"],
    ).create(0)
    try:
        report = runner.run(
            spec,
            output_requirements=ReplayOutputRequirements(
                include_raw_report=True, capture_per_request=True
            ),
        )
    finally:
        runner.close()
    write_records(out, report.metrics, report.metadata)


def start_cell(cell: dict, args: argparse.Namespace) -> bool:
    """Run one cell in its own process. Return whether it finished."""
    out = args.out / cell["id"]
    if (out / "report.json").exists():
        print(f"{cell['id']}: already done, skipped", flush=True)
        return True
    out.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, __file__, "--suite", args.suite, "--cell", cell["id"]]
    command += ["--scheduler", args.scheduler, "--inputs", str(args.inputs), "--out", str(args.out)]
    command += [f"--have={need}" for need in args.have]
    command += [f"--hours={args.hours}"] if args.hours else []
    with (out / "run.log").open("w") as log:
        code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
    print(f"{cell['id']}: {'done' if code == 0 else f'FAILED, see {out}/run.log'}", flush=True)
    return code == 0


def print_plan(cells: list[dict], config: dict, blocked: dict[str, list[str]]) -> None:
    for cell in cells:
        state = "blocked" if blocked[cell["id"]] else "runnable"
        print(
            f"{state:9}{cell['id']:40} case {cell['case']}  {cell['size']:16}"
            f"silver wait {cell['wait_s']:>3} s  "
            + (cell["policy"] if cell["scheduler"] == "m1" else cell["scheduler"])
        )
        for reason in blocked[cell["id"]]:
            print(f"{'':11}{reason}")
    count = sum(not reasons for reasons in blocked.values())
    print(f"\n{len(cells)} cells, {count} runnable")
    missing = [need for need, entry in config["needs"].items() if not entry["available"]]
    used = {need for cell in cells for need in cell["needs"]}
    for need in missing:
        if need in used:
            print(f"- {need}: {config['needs'][need]['text']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("short", "comprehensive"), required=True)
    parser.add_argument(
        "--scheduler",
        choices=("m1", "policy-classes", "thunderagent", "duru"),
        default="m1",
        help="m1 is the session scheduler (default)",
    )
    parser.add_argument("--inputs", type=Path, help="folder with the input files")
    parser.add_argument("--out", type=Path, help="folder for the records, one subfolder per cell")
    parser.add_argument("--jobs", type=int, default=1, help="cells to run at once")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and run nothing")
    parser.add_argument("--cell", help="run this cell only")
    parser.add_argument("--hours", type=float, help="simulate this long instead of the cell's hours")
    parser.add_argument(
        "--have",
        action="append",
        default=[],
        metavar="NEED",
        help="your build has this need of suites.yaml, though no public one does; may be repeated",
    )
    args = parser.parse_args()
    if not args.dry_run and not (args.inputs and args.out):
        parser.error("--inputs and --out are required unless --dry-run is given")
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    args.inputs = args.inputs and args.inputs.resolve()
    args.out = args.out and args.out.resolve()

    config = yaml.safe_load((HERE / "suites.yaml").read_text())
    checksums = load_checksums(HERE / "inputs.sha256")
    for need in args.have:
        if need not in config["needs"]:
            parser.error(f"unknown need {need}: suites.yaml has {', '.join(config['needs'])}")
        config["needs"][need]["available"] = True
    cells = load_cells(config, args.suite, args.scheduler)
    if args.hours:
        for cell in cells:
            cell["hours"] = args.hours
    if args.cell:
        cells = [cell for cell in cells if cell["id"] == args.cell]
        if not cells:
            parser.error(f"no cell {args.cell} for {args.scheduler} in the {args.suite} suite")
    blocked = {cell["id"]: blockers(cell, config, checksums) for cell in cells}
    runnable = [cell for cell in cells if not blocked[cell["id"]]]

    single = bool(args.cell and runnable and not args.dry_run)
    if not single:
        print_plan(cells, config, blocked)
    if args.inputs:
        wrong = check_inputs(cells if args.dry_run else runnable, checksums, args.inputs)
        if wrong:
            print("\nInputs are not the expected ones:", *wrong, sep="\n  ", file=sys.stderr)
            return 1
    if args.dry_run:
        return 0
    if not runnable:
        print("\nNothing to run.", file=sys.stderr)
        return 1
    if single:
        out = args.out / args.cell
        out.mkdir(parents=True, exist_ok=True)
        run_cell(runnable[0], config, args.inputs, out)
        return 0
    with ThreadPoolExecutor(args.jobs) as pool:
        finished = list(pool.map(lambda cell: start_cell(cell, args), runnable))
    print(f"{sum(finished)} of {len(runnable)} cells finished, {len(cells) - len(runnable)} blocked")
    return 0 if all(finished) else 1


if __name__ == "__main__":
    sys.exit(main())
