# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for stage_crates.py. `cargo publish` and the clock are mocked, so no
test touches a registry or waits in real time."""

import importlib.util
import subprocess
import unittest
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).with_name("stage_crates.py")
_spec = importlib.util.spec_from_file_location("stage_crates", SCRIPT)
stage = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stage)

BUDGET = stage.INDEX_LAG_BUDGET
INTERVAL = stage.INDEX_LAG_INTERVAL

MANIFEST = "/work/lib/global/discovery-client/Cargo.toml"
VERSION = "1.9.0-dev.20261229"


def unresolved(dep, required_by):
    # cargo's diagnostic from the 2026-12-29 nightly, timestamps removed.
    return f"""    Updating `artifactory` index
   Packaging {required_by} v{VERSION} (/work/lib/global/x)
    Updating `artifactory` index
error: failed to prepare local package for uploading

Caused by:
  failed to select a version for the requirement `{dep} = "^{VERSION}"`
  candidate versions found which didn't match: 1.9.0-dev.20261228, 1.9.0-dev.20261227, 1.9.0-dev.20261226, ...
  location searched: `artifactory` index
  required by package `{required_by} v{VERSION} (/work/lib/global/x)`
  if you are looking for the prerelease package it needs to be specified explicitly
      {dep} = {{ version = "1.9.0-dev.20261228" }}
"""


COMMON_UNRESOLVED = unresolved("dynamo-global-common", "dynamo-global-discovery-client")
CLIENT_UNRESOLVED = unresolved(
    "dynamo-global-discovery-client", "dynamo-global-discovery-service"
)


def package_missing(dep, required_by):
    # cargo's diagnostic when the index has no entry at all for `dep`.
    return f"""    Updating `artifactory` index
   Packaging {required_by} v{VERSION} (/work/lib/global/x)
    Updating `artifactory` index
error: failed to prepare local package for uploading

Caused by:
  no matching package named `{dep}` found
  location searched: `artifactory` index
  required by package `{required_by} v{VERSION} (/work/lib/global/x)`
"""


NEW_CRATE_MISSING = package_missing(
    "dynamo-global-common", "dynamo-global-discovery-client"
)


def auth_failure(code):
    return f"""    Updating `artifactory` index
   Uploading dynamo-global-discovery-client v{VERSION} (/work/lib/global/discovery-client)
error: failed to publish to registry at https://registry.example/api/cargo/repo/index/

Caused by:
  failed to get successful HTTP response from `https://registry.example/api/v1/crates/new`, got {code}
  body:
  {{"errors":[{{"detail":"Unauthorized"}}]}}
"""


class PublishIndexLagTest(unittest.TestCase):
    """publish() waits out index lag only for an internal crate version this run
    staged, within INDEX_LAG_BUDGET of staging it; other failures stay errors."""

    def run_publish(self, outputs, staged, now=0.0):
        """Run publish() with cargo results taken from `outputs` (stderr text,
        or None for success); the last one repeats. Returns (result or
        exception, number of cargo calls, list of sleeps)."""
        clock = {"now": now}
        sleeps = []
        calls = []

        def fake_run(cmd, **kwargs):
            out = outputs[min(len(calls), len(outputs) - 1)]
            calls.append(cmd)
            if out is None:
                return subprocess.CompletedProcess(cmd, 0, "", "")
            return subprocess.CompletedProcess(cmd, 101, "", out)

        def fake_sleep(seconds):
            sleeps.append(seconds)
            clock["now"] += seconds

        with mock.patch.object(
            stage.subprocess, "run", side_effect=fake_run
        ), mock.patch.object(
            stage.time, "monotonic", side_effect=lambda: clock["now"]
        ), mock.patch.object(
            stage.time, "sleep", side_effect=fake_sleep
        ), mock.patch.object(
            stage.sys, "stdout"
        ), mock.patch.object(
            stage.sys, "stderr"
        ):
            try:
                result = stage.publish(MANIFEST, "artifactory", {}, staged=staged)
            except RuntimeError as e:
                result = e
        return result, len(calls), sleeps

    def test_just_staged_version_retried_until_indexed(self):
        # The 2026-12-29 case: about 2 minutes of lag, longer than the old ~30 s bound.
        staged = {"dynamo-global-common": (VERSION, 0.0)}
        outputs = [COMMON_UNRESOLVED] * 4 + [None]
        result, calls, sleeps = self.run_publish(outputs, staged)
        self.assertEqual(result, "published")
        self.assertEqual(calls, 5)
        self.assertEqual(sleeps, [INTERVAL] * 4)

    def test_staged_version_never_indexed_stops_at_budget(self):
        staged = {"dynamo-global-common": (VERSION, 0.0)}
        result, calls, sleeps = self.run_publish([COMMON_UNRESOLVED], staged)
        self.assertIsInstance(result, RuntimeError)
        self.assertEqual(sum(sleeps), BUDGET)
        self.assertEqual(calls, BUDGET // INTERVAL + 1)

    def test_closed_window_fails_at_once(self):
        staged = {"dynamo-global-common": (VERSION, 0.0)}
        result, calls, sleeps = self.run_publish(
            [COMMON_UNRESOLVED], staged, now=BUDGET + 1
        )
        self.assertIsInstance(result, RuntimeError)
        self.assertEqual(calls, 1)
        self.assertEqual(sleeps, [])

    def test_version_not_staged_this_run_fails_at_once(self):
        # The 2026-12-29 discovery-service case: discovery-client never uploaded.
        # The variant stands for a requirement that does not match the staged version.
        for staged in (
            {"dynamo-global-common": (VERSION, 0.0)},
            {"dynamo-global-discovery-client": ("1.9.0-dev.20261228", 0.0)},
        ):
            with self.subTest(staged=staged):
                result, calls, sleeps = self.run_publish([CLIENT_UNRESOLVED], staged)
                self.assertIsInstance(result, RuntimeError)
                self.assertEqual(calls, 1)
                self.assertEqual(sleeps, [])

    def test_first_staged_version_retried_until_indexed(self):
        # The crate's first-ever version: cargo reports the package as missing.
        staged = {"dynamo-global-common": (VERSION, 0.0)}
        outputs = [NEW_CRATE_MISSING] * 4 + [None]
        result, calls, sleeps = self.run_publish(outputs, staged)
        self.assertEqual(result, "published")
        self.assertEqual(calls, 5)
        self.assertEqual(sleeps, [INTERVAL] * 4)

    def test_missing_package_not_staged_keeps_three_attempts(self):
        staged = {"dynamo-global-discovery-client": (VERSION, 0.0)}
        result, calls, sleeps = self.run_publish([NEW_CRATE_MISSING], staged)
        self.assertIsInstance(result, RuntimeError)
        self.assertEqual(calls, 3)
        self.assertEqual(sleeps, [15, 15])

    def test_auth_failure_not_retried(self):
        staged = {"dynamo-global-common": (VERSION, 0.0)}
        for code in (401, 403):
            with self.subTest(code=code):
                result, calls, sleeps = self.run_publish([auth_failure(code)], staged)
                self.assertIsInstance(result, RuntimeError)
                self.assertEqual(calls, 1)
                self.assertEqual(sleeps, [])


if __name__ == "__main__":
    unittest.main()
