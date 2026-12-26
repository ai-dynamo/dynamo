# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for plan.py. A wrong rule skips the GPU parity jobs silently."""

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan  # noqa: E402

CONTEXT = """
vllm:
  cuda13.0: {{runtime_image: vllm/vllm-openai, runtime_image_tag: {vllm}}}
  cuda12.9: {{runtime_image: vllm/vllm-openai, runtime_image_tag: old}}
  cuda13.5: {{runtime_image: vllm/vllm-openai, runtime_image_tag: {vllm_nightly}, mocker_parity: false}}
sglang:
  cuda13.0: {{runtime_image: lmsysorg/sglang, runtime_image_tag: {sglang}}}
trtllm:
  cuda13.4: {{runtime_image: nvcr.io/nvidia/tensorrt-llm/release, runtime_image_tag: {trtllm}}}
"""
PINS = {"vllm": "v1", "vllm_nightly": "n1", "sglang": "s1", "trtllm": "t1"}


def run_plan(changed, head_pins=None):
    revisions = {"base": PINS, "head": {**PINS, **(head_pins or {})}}

    def git(*args):
        if args[0] == "diff":
            return "\n".join(changed)
        revision = args[1].split(":")[0]
        return CONTEXT.format(**revisions[revision])

    with mock.patch.object(plan, "git", git):
        return plan.plan("base", "head", "mirror/dockerhub/")


def engines(matrix):
    return [entry["engine"] for entry in matrix]


class PlanTest(unittest.TestCase):
    def test_docs_only_selects_nothing(self):
        self.assertEqual(engines(run_plan(["docs/index.md"])), [])

    def test_pin_bump_selects_that_engine(self):
        matrix = run_plan(["container/context.yaml"], {"sglang": "s2"})
        self.assertEqual(
            matrix,
            [{"engine": "sglang", "image": "mirror/dockerhub/lmsysorg/sglang:s2"}],
        )

    def test_opted_out_image_is_not_used(self):
        self.assertEqual(
            engines(run_plan(["container/context.yaml"], {"vllm_nightly": "n2"})),
            [],
        )
        matrix = run_plan(["container/context.yaml"], {"vllm": "v2"})
        self.assertEqual(
            matrix,
            [{"engine": "vllm", "image": "mirror/dockerhub/vllm/vllm-openai:v2"}],
        )

    def test_mocker_server_selects_that_engine(self):
        self.assertEqual(
            engines(run_plan(["lib/mocker/servers/trtllm/src/server.rs"])),
            ["trtllm"],
        )

    def test_sglang_testkit_test_selects_sglang(self):
        changed = ["lib/sidecar/testkit/tests/sglang_sidecar_mocker.rs"]
        self.assertEqual(engines(run_plan(changed)), ["sglang"])

    def test_shared_code_selects_every_engine(self):
        for path in ("lib/mocker/src/lib.rs", "lib/sidecar/Dockerfile"):
            self.assertEqual(
                engines(run_plan([path])), ["vllm", "sglang", "trtllm"], path
            )

    def test_registry_host_is_not_mirrored(self):
        matrix = run_plan(["container/context.yaml"], {"trtllm": "t2"})
        self.assertEqual(matrix[0]["image"], "nvcr.io/nvidia/tensorrt-llm/release:t2")

    def test_no_base_selects_every_engine(self):
        with mock.patch.object(plan, "git", lambda *_: CONTEXT.format(**PINS)):
            matrix = plan.plan(None, "HEAD", "mirror/dockerhub/")
        self.assertEqual(engines(matrix), ["vllm", "sglang", "trtllm"])


if __name__ == "__main__":
    unittest.main()
