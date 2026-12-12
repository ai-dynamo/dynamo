# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLI entrypoint for Global Router Gym."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from global_router_gym.loaders import load_execution_target, load_scenario
from global_router_gym.schema import ExecutionTarget, ScenarioSpec
from global_router_gym.validation import validate_scenario, validate_scenario_for_target


def _default_scenarios_dir() -> Path:
    # Works both from source checkout (`gyms/global-router-gym/scenarios`) and CWD
    pkg_root = Path(__file__).resolve().parents[2]
    candidate = pkg_root / "scenarios"
    if candidate.is_dir():
        return candidate
    return Path.cwd() / "scenarios"


def _cmd_list_scenarios(args: argparse.Namespace) -> int:
    scenarios_dir = Path(args.dir) if args.dir else _default_scenarios_dir()
    if not scenarios_dir.is_dir():
        print(f"No scenarios directory found at {scenarios_dir}", file=sys.stderr)
        return 1
    files = sorted(scenarios_dir.glob("*.yaml"))
    for path in files:
        spec = load_scenario(path)
        regions = ",".join(spec.topology.regions)
        models = sorted({p.model for p in spec.fleet.pools})
        print(
            f"{path.name:<46} pools={len(spec.fleet.pools):<2} "
            f"regions=[{regions}] models={models} events={len(spec.events)}"
        )
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    spec = load_scenario(args.scenario)
    if args.target:
        target = load_execution_target(args.target)
        res = validate_scenario_for_target(spec, target, raise_on_error=False)
    else:
        res = validate_scenario(spec)

    for warn in res.warnings:
        print(f"WARN: {warn}", file=sys.stderr)
    for err in res.errors:
        print(f"ERROR: {err}", file=sys.stderr)

    if not res.ok:
        print(f"Validation FAILED ({len(res.errors)} error(s)).", file=sys.stderr)
        return 1

    print(
        f"Validation OK: scenario={spec.name!r} pools={len(spec.fleet.pools)} "
        f"streams={len(spec.traffic.streams)} events={len(spec.events)} "
        f"skipped_events={len(res.skipped_events)}"
    )
    return 0


def _cmd_export_json_schema(args: argparse.Namespace) -> int:
    schemas = {
        "ScenarioSpec": ScenarioSpec.model_json_schema(),
        "ExecutionTarget": ExecutionTarget.model_json_schema(),
    }
    output = json.dumps(schemas, indent=2) + "\n"
    if args.output:
        Path(args.output).write_text(output, encoding="utf-8")
    else:
        print(output, end="")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="global-router-gym",
        description="Scenario-driven evaluation framework for Dynamo Global Router.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    list_p = sub.add_parser(
        "list-scenarios", help="List available scenario YAML files."
    )
    list_p.add_argument("--dir", help="Override scenarios directory.")
    list_p.set_defaults(func=_cmd_list_scenarios)

    val_p = sub.add_parser(
        "validate",
        help="Validate a ScenarioSpec and optional ExecutionTarget compatibility.",
    )
    val_p.add_argument("scenario", help="Path to scenario YAML/JSON.")
    val_p.add_argument("--target", help="Optional path to ExecutionTarget YAML/JSON.")
    val_p.set_defaults(func=_cmd_validate)

    schema_p = sub.add_parser(
        "export-schema",
        help="Export JSON Schema for ScenarioSpec and ExecutionTarget.",
    )
    schema_p.add_argument("--output", help="Output file path (stdout if omitted).")
    schema_p.set_defaults(func=_cmd_export_json_schema)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
