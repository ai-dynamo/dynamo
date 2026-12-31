# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of check_expected.py on the scorer's small example run: python3 -m unittest test_check_expected.py"""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import check_expected

EXAMPLE = check_expected.HERE.parent / "scoring/example"


class CheckExpected(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name) / "out"
        cell = self.out / "small-s1"
        (cell / "schedule").mkdir(parents=True)
        for name in ("policy.yaml", "requests.jsonl", "refusals.jsonl", "scheduler"):
            (cell / name).symlink_to(EXAMPLE / name)
        for file in EXAMPLE.glob("*.json*"):
            (cell / "schedule" / file.name).symlink_to(file)
        (cell / "report.json").write_text("{}")
        self.expected = Path(folder.name) / "expected.json"
        self.write({"small-s1": {"minutes": "1-8"}, "not-run-s1": {"minutes": "1-8"}})
        self.check("--update")

    def write(self, cells):
        weights = {"gold": 2, "silver": 1, "bronze": 0.5}
        self.expected.write_text(json.dumps({"weights": weights, "cells": cells}))

    def check(self, *options):
        """The exit code and what was printed."""
        said = io.StringIO()
        command = ["check_expected.py", "--out", str(self.out), *options]
        with (
            mock.patch.object(check_expected, "EXPECTED", self.expected),
            mock.patch.object(sys, "argv", command),
            contextlib.redirect_stdout(said),
            contextlib.redirect_stderr(said),
        ):
            return check_expected.main(), said.getvalue()

    def test_a_match(self):
        code, said = self.check()
        self.assertEqual(code, 0, said)
        self.assertNotIn("DIFFERS", said)
        self.assertIn("1 of 1 cells match, 1 not compared", said)

    def test_a_figure_that_differs(self):
        cells = json.loads(self.expected.read_text())["cells"]
        cells["small-s1"]["tiers"]["gold"]["on_time"]["offered_turns"] += 0.001
        self.write(cells)
        code, said = self.check()
        self.assertEqual(code, 1)
        wrong = [line for line in said.splitlines() if "DIFFERS" in line]
        self.assertEqual(len(wrong), 1, said)
        self.assertIn("tiers.gold.on_time.offered_turns", wrong[0])

    def test_a_figure_that_only_one_side_has(self):
        cells = json.loads(self.expected.read_text())["cells"]
        del cells["small-s1"]["output"]["all_tokens_s"]
        self.write(cells)
        self.assertEqual(self.check()[0], 1)

    def test_nothing_to_compare_is_not_a_match(self):
        self.assertEqual(self.check("--cell", "not-run-s1")[0], 1)

    def test_the_names_are_the_scorers(self):
        cell = json.loads(self.expected.read_text())["cells"]["small-s1"]
        scored = check_expected.score_cell(self.out / "small-s1", "1-8", {"gold": 2})
        for tier, parts in cell["tiers"].items():
            for part, figures in parts.items():
                self.assertLessEqual(set(figures), set(scored["tiers"][tier][part]))


if __name__ == "__main__":
    unittest.main()
