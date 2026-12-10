#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run Custom and BFCL against an existing endpoint and package their evidence."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tarfile
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
PROFILES_FILE = REPO_ROOT / "benchmarks/tool_calling/e2e_verifier/profiles.json"
SUITES = ("custom", "bfcl")


@dataclass(frozen=True)
class RunContext:
    base_url: str
    model: str
    runtime: str
    deployment: str
    request_contract: dict[str, Any]
    verifier_commit: str
    profile: str = "qualification"


def _load_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def read_result(path: Path, suite: str, context: RunContext) -> dict[str, Any]:
    """Read one result, distinguishing missing evidence from a skipped suite."""
    try:
        result = _load_object(path)
    except (OSError, ValueError) as exc:
        return {"execution_status": "result unavailable", "error": str(exc)}
    expected = {
        "suite": suite,
        "model": context.model,
        "runtime": context.runtime,
        "profile": context.profile,
    }
    if any(result.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{suite}: result identity does not match this run")
    return result


def _cell(value: Any) -> str:
    return (
        str(value if value is not None else "—").replace("|", r"\|").replace("\n", " ")
    )


def _selected(suite: str, result: dict[str, Any]) -> Any:
    summary = result.get("summary") or {}
    coverage = result.get("coverage") or {}
    # Planned reports have zero summary totals but retain the selected coverage.
    if suite == "custom" and "generic_record_count" in coverage:
        return sum(
            coverage.get(f"{group}_record_count", 0)
            for group in ("generic", "model_specific", "complete_profile", "capability")
        )
    return coverage.get("resolved_case_count", summary.get("total", "—"))


def render_summary(context: RunContext, results: dict[str, dict[str, Any]]) -> str:
    """Render separate suite scores without promoting partial results to scores."""
    lines = [
        "### Tool-calling verification",
        "",
        f"- Model: `{_cell(context.model)}`",
        f"- Runtime: `{_cell(context.runtime)}`",
        f"- Deployment: {_cell(context.deployment)}",
        f"- Verifier commit: `{context.verifier_commit}`",
        f"- Qualification profile: `{context.profile}`",
        f"- Custom request contract: `{json.dumps(context.request_contract, sort_keys=True)}`",
        "",
        "| Suite | Execution | Completed / selected | Passed / selected | Score | Verdict |",
        "|---|---|---:|---:|---:|---|",
    ]
    details = []
    for suite in SUITES:
        result = results[suite]
        state = result.get("execution_status", "unknown")
        summary = result.get("summary") or {}
        selected = _selected(suite, result)
        score = summary.get("score")
        valid_score = (
            state == "complete"
            and isinstance(score, (int, float))
            and not isinstance(score, bool)
            and math.isfinite(score)
            and 0 <= score <= 1
        )
        completed = f'{summary.get("completed", "—")}/{selected}'
        passed = (
            f'{summary.get("passed", "—")}/{selected}' if state == "complete" else "—"
        )
        percentage = f"{score:.2%}" if valid_score else "—"
        lines.append(
            "| "
            + " | ".join(
                _cell(value)
                for value in (
                    suite,
                    state,
                    completed,
                    passed,
                    percentage,
                    result.get("verdict"),
                )
            )
            + " |"
        )
        coverage = result.get("coverage") or {}
        if suite == "custom" and "suite" in result:
            details.extend(
                [
                    f'- Custom case profile: `{coverage.get("resolved_case_profile", "unavailable")}`',
                    f'- Custom capabilities: `{json.dumps(coverage.get("applied_capabilities", []))}`',
                ]
            )
        selection = (result.get("provenance") or {}).get(
            "selection_hash", "unavailable"
        )
        details.append(f"- {suite} selection hash: `{selection}`")
        if summary.get("failure_categories"):
            categories = json.dumps(summary["failure_categories"], sort_keys=True)
            details.append(f"- {suite} failure categories: `{categories}`")
        if result.get("error"):
            details.append(f'- {suite} execution issue: {_cell(result["error"])}')
    lines.extend(
        [
            "",
            *details,
            "",
            "- Artifacts: **replace with uploaded HTML report and JSON evidence links**.",
            "- Applicability/limitations: **state profile fit and any unresolved limits**.",
            "",
        ]
    )
    return "\n".join(lines)


def _run_suite(
    suite: str,
    args: argparse.Namespace,
    context: RunContext,
    output_dir: Path,
    timeout: float,
) -> int:
    command = [
        sys.executable,
        "-m",
        "benchmarks.tool_calling.e2e_verifier",
        "--suite",
        suite,
        "--profile",
        context.profile,
        "--base-url",
        context.base_url,
        "--model",
        context.model,
        "--runtime",
        context.runtime,
        "--output-dir",
        str(output_dir / suite),
    ]
    if suite == "custom":
        command.extend(
            ["--request-contract-json", json.dumps(context.request_contract)]
        )
    if args.dry_run:
        command.append("--dry-run")
    print(f"{'Planning' if args.dry_run else 'Running'} {suite}...", flush=True)
    with (output_dir / f"{suite}-cli.log").open("w", encoding="utf-8") as log:
        try:
            return subprocess.run(
                command,
                cwd=REPO_ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                check=False,
            ).returncode
        except (OSError, subprocess.TimeoutExpired) as exc:
            log.write(f"\nVerifier execution failed: {exc}\n")
            return 2


def run(args: argparse.Namespace) -> int:
    """Attempt both suites and retain reports even when one suite cannot run."""
    contract = json.loads(args.request_contract_json)
    if not isinstance(contract, dict):
        raise ValueError("--request-contract-json must contain a JSON object")
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else Path(tempfile.mkdtemp(prefix="dynamo-e2e-"))
    )
    archive = output_dir.parent / f"{output_dir.name}.tar.gz"
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError(f"output directory must be empty: {output_dir}")
    if archive.exists():
        raise ValueError(f"archive already exists: {archive}")
    output_dir.mkdir(parents=True, exist_ok=True)
    context = RunContext(
        base_url=args.base_url,
        model=args.model,
        runtime=args.runtime,
        deployment=args.deployment,
        request_contract=contract,
        verifier_commit=subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=10,
        ).strip(),
    )
    (output_dir / "run-context.json").write_text(
        json.dumps(asdict(context), indent=2) + "\n", encoding="utf-8"
    )
    profile = _load_object(PROFILES_FILE)["profiles"][context.profile]
    results = {}
    succeeded = True
    expected_state = "planned" if args.dry_run else "complete"
    for suite in SUITES:
        returncode = _run_suite(
            suite,
            args,
            context,
            output_dir,
            float(profile[suite]["timeout_seconds"]) + 60,
        )
        try:
            result = read_result(
                output_dir / suite / "suite-result.json", suite, context
            )
        except ValueError as exc:
            result = {"execution_status": "error", "error": str(exc)}
        if returncode and not result.get("error"):
            result["error"] = f"verifier exited {returncode}; see {suite}-cli.log"
        succeeded = (
            succeeded
            and returncode == 0
            and result.get("execution_status") == expected_state
        )
        results[suite] = result
    summary = render_summary(context, results)
    (output_dir / "pr-summary.md").write_text(summary, encoding="utf-8")
    with tarfile.open(archive, "w:gz") as package:
        package.add(output_dir, arcname=output_dir.name)
    if args.dry_run and results["custom"].get("coverage"):
        coverage = results["custom"]["coverage"]
        print(
            f'Custom plan: profile={coverage["resolved_case_profile"]}, '
            f'cases={coverage["resolved_case_count"]}, '
            f'records={_selected("custom", results["custom"])}'
        )
    print(summary)
    print(f"Results: {output_dir}\nPR summary: {output_dir / 'pr-summary.md'}")
    for relative in (
        "custom/site/models/qualification/index.html",
        "custom/suite-result.json",
        "bfcl/suite-result.json",
    ):
        if (output_dir / relative).exists():
            print(f"Evidence: {output_dir / relative}")
    print(f"Archive: {archive}")
    return 0 if succeeded else 2


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--runtime", required=True)
    parser.add_argument(
        "--deployment",
        default="not recorded",
        help="Optional build/parser/checkpoint details for the PR summary",
    )
    parser.add_argument("--request-contract-json", default="{}")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Fresh empty output directory (default: a unique directory under /tmp)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Plan both suites offline"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        return run(parse_args(argv))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
