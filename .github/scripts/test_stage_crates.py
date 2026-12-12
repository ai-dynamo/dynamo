# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the publish order in stage_crates.py. They use hand-built package
graphs, never cargo or a registry. No CI job runs them; run them with

    python3 .github/scripts/test_stage_crates.py

or, together with the other script tests,

    python3 -m unittest discover -s .github/scripts -p 'test_*.py'
"""

import importlib.util
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("stage_crates.py")
_spec = importlib.util.spec_from_file_location("stage_crates", SCRIPT)
stage = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stage)


def dep(name, kind=None):
    return {"name": name, "kind": kind}


class TopoOrderTest(unittest.TestCase):
    def test_dev_dependencies_stage_before_their_consumers(self):
        pkgs = {
            "a": {"dependencies": [dep("b", "dev")]},
            "b": {"dependencies": []},
        }
        self.assertEqual(stage.topo_order(pkgs), ["a", "b"])
        self.assertEqual(stage.topo_order(pkgs, dev=True), ["b", "a"])

    def test_a_dev_dependency_cycle_falls_back_to_normal_order(self):
        # main() catches the dev=True error and stages in this normal order.
        pkgs = {
            "a": {"dependencies": [dep("b", "dev")]},
            "b": {"dependencies": [dep("a")]},
        }
        with self.assertRaisesRegex(RuntimeError, "dependency cycle"):
            stage.topo_order(pkgs, dev=True)
        self.assertEqual(stage.topo_order(pkgs), ["a", "b"])


if __name__ == "__main__":
    unittest.main()
