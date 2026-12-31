#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Score finished cells and compare them with expected.json.

  check_expected.py --out OUT                every cell of expected.json that OUT has
  check_expected.py --out OUT --cell b-s59   this cell only
  check_expected.py --out OUT --update       write the figures of these cells to expected.json

OUT is the folder that run_suite.py wrote to. The exit code is 1 if a figure differs, or if there was
nothing to compare. The figures have the names and the places that they have in score.py's score.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scoring"))

import score  # noqa: E402

EXPECTED = HERE / "expected.json"
# The parts of a score that expected.json keeps.
ON_TIME = ("users", "turns_sent", "offered_turns", "admitted_turns", "turns_owed", "all_tokens_s")
PROMISES = ("new_users", "refused_at_first", "never_let_in", "wait_from_first_try_s", "whole_run")
OUTPUT = ("all_tokens_s", "weighted_all_tokens_s", "weighted_on_time_tokens_s")


def rounded(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [rounded(item) for item in value]
    return round(value, 3) if isinstance(value, float) else value


def figures(scored: dict[str, Any]) -> dict[str, Any]:
    """The figures of a score that expected.json keeps, with shares and times to 3 decimals."""
    tiers = {
        name: {
            "on_time": {key: tier["on_time"][key] for key in ON_TIME},
            "promises": {key: tier["promises"][key] for key in PROMISES},
        }
        for name, tier in scored["tiers"].items()
    }
    return rounded({"tiers": tiers, "output": {key: scored["output"][key] for key in OUTPUT}})


def flat(tree: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """{"a": {"b": 1}} as {"a.b": 1}."""
    found = {}
    for key, value in tree.items():
        found.update(flat(value, f"{prefix}{key}.") if isinstance(value, dict) else {prefix + key: value})
    return found


def score_cell(folder: Path, minutes: str, weights: dict[str, float]) -> dict[str, Any]:
    return score.score_run(
        argparse.Namespace(
            policy=folder / "policy.yaml",
            requests=folder / "requests.jsonl",
            refusals=folder / "refusals.jsonl",
            scheduler_logs=folder / "scheduler",
            schedule=folder / "schedule" / "schedule.json",
            minutes=minutes,
            weights=weights,
        )
    )


def compare(name: str, got: dict[str, Any], expected: dict[str, Any]) -> int:
    """Print the figures of one cell side by side. Return how many differ."""
    got, expected = flat(got), flat(expected)
    names = [*expected, *(key for key in got if key not in expected)]
    differ = [key for key in names if key not in got or key not in expected or got[key] != expected[key]]
    print(f"\n{name}: {f'{len(differ)} of {len(names)} figures differ' if differ else f'all {len(names)} figures match'}")
    print(f"  {'':9}{'figure':52}{'expected':>30}{'got':>30}")
    for key in names:
        mark = "DIFFERS" if key in differ else ""
        print(f"  {mark:9}{key:52}{expected.get(key, 'none')!s:>30}{got.get(key, 'none')!s:>30}")
    return len(differ)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, required=True, help="folder that run_suite.py wrote to")
    parser.add_argument("--cell", help="this cell only")
    parser.add_argument("--update", action="store_true", help="write the figures instead of comparing")
    args = parser.parse_args()
    document = json.loads(EXPECTED.read_text())
    cells = document["cells"]
    if args.cell and args.cell not in cells:
        parser.error(f"expected.json has no {args.cell}. It has {', '.join(cells)}")
    # run_suite.py writes report.json last, so a cell that has one is finished.
    names = [
        name
        for name in cells
        if args.cell in (None, name) and (args.out / name / "report.json").exists()
    ]
    if not names:
        print(f"{args.out} has no finished cell of expected.json", file=sys.stderr)
        return 1
    wrong = 0
    for name in names:
        minutes = cells[name]["minutes"]
        got = {"minutes": minutes, **figures(score_cell(args.out / name, minutes, document["weights"]))}
        if args.update:
            cells[name] = got
            print(f"{name}: updated")
        else:
            wrong += compare(name, got, cells[name]) > 0
    if args.update:
        EXPECTED.write_text(json.dumps(document, indent=2) + "\n")
        return 0
    print(f"\n{len(names) - wrong} of {len(names)} cells match, {len(cells) - len(names)} not compared")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
