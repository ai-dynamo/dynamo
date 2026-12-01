# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Require released pre-1.6 Grove and LWS graphs with concrete, gate-off expectations."""

import hashlib
import json
import unittest

import capture_compatibility as compatibility
import capture_multinode_history as capture
import yaml

FIXTURES = compatibility.OPERATOR / "internal/controller/testdata/upgrade"


class LegacyMultinodeHistoryTest(unittest.TestCase):
    def test_released_chain_and_locked_inputs(self):
        lineage = json.loads((FIXTURES / "history.lock.json").read_text())
        for program in ("grove", "component"):
            with self.subTest(program=program):
                relative = f"history/1.5.0/sglang/aggregated/multi/{program}/input.yaml"
                directory = (FIXTURES / relative).parent
                data = (FIXTURES / relative).read_bytes()
                provenance = json.loads((directory / "provenance.json").read_text())
                self.assertEqual(capture.RELEASES, provenance["releases"])
                self.assertEqual(
                    list(capture.RELEASES), list(provenance["observations"])
                )
                hashes = {
                    item["workerHash"] for item in provenance["observations"].values()
                }
                self.assertEqual(
                    1, len(hashes), "released takeovers must preserve worker identity"
                )
                digest = hashlib.sha256(data).hexdigest()
                self.assertEqual(digest, lineage["inputs"][relative])
                if lineage["reconciledVersion"] == "1.7.0":
                    self.assertEqual(digest, provenance["inputSHA256"])
                authored = yaml.safe_load((directory / "create.yaml").read_text())
                self.assertEqual(capture.create_dgd(program), authored)

    def test_snapshots_and_goldens_keep_legacy_multinode_templates(self):
        for program in ("grove", "component"):
            for filename in ("input.yaml", "output.yaml"):
                with self.subTest(program=program, filename=filename):
                    path = (
                        FIXTURES
                        / "history/1.5.0/sglang/aggregated/multi"
                        / program
                        / filename
                    )
                    objects = list(yaml.safe_load_all(path.read_text()))
                    dgd = compatibility.dgd_of(objects)
                    self.assertEqual(
                        "1.5.0",
                        dgd["metadata"]["annotations"][compatibility.ORIGIN_ANNOTATION],
                    )
                    observed = capture.observe_multinode(objects)
                    self.assertEqual(
                        ["PodCliqueSet"] if program == "grove" else ["LeaderWorkerSet"],
                        observed["multinodeWorkloads"],
                    )
                    self.assertEqual(
                        3 if program == "grove" else 2,
                        observed["templatesWithoutAliases"],
                    )
                    worker = next(
                        c for c in dgd["spec"]["components"] if c["name"] == "worker"
                    )
                    self.assertEqual(2, worker["multinode"]["nodeCount"])


if __name__ == "__main__":
    unittest.main()
