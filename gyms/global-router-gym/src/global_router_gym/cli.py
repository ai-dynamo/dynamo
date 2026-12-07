# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLI entrypoint for Global Router Gym."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from global_router_gym.infra import export_cdk_environment_config
from global_router_gym.live_runner import run_live_scenario
from global_router_gym.loaders import load_execution_target, load_scenario
from global_router_gym.schema import ExecutionTarget, ScenarioSpec
from global_router_gym.scorecard import format_report_summary
from global_router_gym.trace_bridge import (
    bridge_jsonl_trace_to_agentic_mooncake,
    synthesize_agentic_mooncake_rows,
    write_agentic_mooncake,
)
from global_router_gym.validation import validate_scenario, validate_scenario_for_target
from global_router_gym.virtual_runner import compile_sim_config, run_virtual_scenario


def _default_scenarios_dir() -> Path:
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
    for path in sorted(scenarios_dir.glob("*.yaml")):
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


def _cmd_run(args: argparse.Namespace) -> int:
    spec = load_scenario(args.scenario)
    target = load_execution_target(args.target)
    if target.mode == "virtual_replay":
        if args.dry_run:
            cfg = compile_sim_config(
                spec,
                target,
                max_sessions_per_cohort=args.max_sessions,
                duration_override_ms=args.duration_ms,
            )
            print(
                f"Dry run compiled virtual_replay SimConfig: pools={len(cfg['pools'])} "
                f"sessions={len(cfg['sessions'])} events={len(cfg['events'])} "
                f"replicas_per_region={cfg['ingress_replicas_per_region']}"
            )
            return 0
        report = run_virtual_scenario(
            spec,
            target,
            output_dir=args.output,
            max_sessions_per_cohort=args.max_sessions,
            duration_override_ms=args.duration_ms,
        )
        print(format_report_summary(report))
        print(f"Report written to {Path(args.output) / 'report.json'}")
        return 0 if report.passed else 1

    report, plans = run_live_scenario(
        spec,
        target,
        output_dir=args.output,
        dry_run=args.dry_run,
        max_sessions_per_cohort=args.max_sessions,
        duration_override_ms=args.duration_ms,
    )
    if args.dry_run:
        print(f"Dry run compiled {len(plans)} regional cohort plan(s):")
        for plan in plans:
            print(
                f"  - {plan.cohort_id} ({plan.client_region} -> {plan.endpoint_url}): "
                f"{' '.join(plan.aiperf_command)}"
            )
        return 0

    assert report is not None
    print(format_report_summary(report))
    print(f"Report written to {Path(args.output) / 'report.json'}")
    return 0 if report.passed else 1


def _cmd_export_cdk(args: argparse.Namespace) -> int:
    spec = load_scenario(args.scenario)
    cfg = export_cdk_environment_config(
        spec,
        account=args.account,
        stack_prefix=args.stack_prefix,
        image_tag=args.image_tag,
    )
    text = json.dumps(cfg, indent=2) + "\n"
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"Exported PR #18331-compatible CDK environment config to {out}")
    else:
        print(text, end="")
    return 0


def _cmd_bridge_trace(args: argparse.Namespace) -> int:
    spec = load_scenario(args.scenario)
    stream = next((s for s in spec.traffic.streams if s.id == args.stream), None)
    if stream is None:
        print(f"Stream {args.stream!r} not found in {args.scenario}", file=sys.stderr)
        return 1
    if args.input:
        out = bridge_jsonl_trace_to_agentic_mooncake(
            args.input, args.output, stream=stream, block_size=args.block_size
        )
    else:
        header, rows = synthesize_agentic_mooncake_rows(
            stream, block_size=args.block_size
        )
        out = write_agentic_mooncake(args.output, header, rows)
    print(f"Wrote Agentic Mooncake trace to {out}")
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

    run_p = sub.add_parser(
        "run",
        help="Execute a scenario against an ExecutionTarget.",
    )
    run_p.add_argument("scenario", help="Path to scenario YAML/JSON.")
    run_p.add_argument(
        "--target", required=True, help="Path to ExecutionTarget YAML/JSON."
    )
    run_p.add_argument(
        "--output", default="runs/latest", help="Output directory for artifacts."
    )
    run_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve infra and print cohort plans without firing load.",
    )
    run_p.add_argument(
        "--max-sessions",
        type=int,
        default=None,
        help="Cap sessions per regional cohort (smoke testing).",
    )
    run_p.add_argument(
        "--duration-ms", type=float, default=None, help="Override scenario duration_ms."
    )
    run_p.set_defaults(func=_cmd_run)

    cdk_p = sub.add_parser(
        "export-cdk-config",
        help="Compile a ScenarioSpec into PR #18331 CDK environment JSON.",
    )
    cdk_p.add_argument("scenario", help="Path to scenario YAML/JSON.")
    cdk_p.add_argument("--account", required=True, help="AWS account ID.")
    cdk_p.add_argument(
        "--stack-prefix", default="sachal-gr", help="Stack/table name prefix."
    )
    cdk_p.add_argument(
        "--image-tag", default="tested-revision", help="Container image tag."
    )
    cdk_p.add_argument("--output", help="Output JSON path (stdout if omitted).")
    cdk_p.set_defaults(func=_cmd_export_cdk)

    bridge_p = sub.add_parser(
        "bridge-trace",
        help="Export a stream or JSONL trace to AISim Agentic Mooncake JSONL.",
    )
    bridge_p.add_argument("scenario", help="Path to scenario YAML/JSON.")
    bridge_p.add_argument("--stream", required=True, help="Stream ID in scenario.")
    bridge_p.add_argument(
        "--input", help="Optional source JSONL trace to convert (otherwise synthesize)."
    )
    bridge_p.add_argument(
        "--output", required=True, help="Output Agentic Mooncake JSONL path."
    )
    bridge_p.add_argument(
        "--block-size", type=int, default=64, help="KV cache block size."
    )
    bridge_p.set_defaults(func=_cmd_bridge_trace)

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
