# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the real build retry wrapper with fake build, docker, and sleep commands."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("build-with-retry.sh")
# Terminal error of nightly job 152374261487, when the BuildKit pod connection dropped.
DISCONNECT = "ERROR: failed to build: failed to receive status: rpc error: code = Unavailable desc = error reading from server: EOF"
SOLVE_UNAVAILABLE = "ERROR: failed to build: failed to solve: Unavailable: error reading from server: EOF"
STEP_FAILED = 'ERROR: failed to build: failed to solve: process "/bin/sh -c make" did not complete successfully: exit code: 2'

FAKE_BUILD = """#!/usr/bin/env bash
count=0
[ ! -f "$STATE/count" ] || count=$(cat "$STATE/count")
count=$((count + 1))
echo "$count" > "$STATE/count"
echo "build output of attempt $count"
error="$STATE/error-$count"
if [ -s "$error" ]; then
    cat "$error"
    exit 7
fi
"""
FAKE_DOCKER = """#!/usr/bin/env bash
echo "$*" >> "$STATE/docker-calls"
exit "$(cat "$STATE/docker-rc" 2>/dev/null || echo 0)"
"""
FAKE_SLEEP = '#!/usr/bin/env bash\necho "$1" >> "$STATE/delays"\n'


class BuildRetryTest(unittest.TestCase):
    def run_build(self, errors, docker_rc=0, caller=None):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for index, error in enumerate(errors, 1):
                (root / f"error-{index}").write_text(error)
            (root / "docker-rc").write_text(str(docker_rc))
            for name, body in [
                ("build", FAKE_BUILD),
                ("docker", FAKE_DOCKER),
                ("sleep", FAKE_SLEEP),
            ]:
                (root / name).write_text(body)
                (root / name).chmod(0o755)
            log = root / "build.log"
            env = dict(
                os.environ,
                STATE=temp,
                PATH=temp + os.pathsep + os.environ["PATH"],
                SCRIPT=str(SCRIPT),
                LOG=str(log),
                BUILD=str(root / "build"),
            )
            command = ["bash", str(SCRIPT), str(log), str(root / "build")]
            if caller:
                command = ["bash", "-e", "-o", "pipefail", "-c", caller]
            result = subprocess.run(command, env=env, capture_output=True, text=True)

            def lines(name):
                path = root / name
                return path.read_text().splitlines() if path.exists() else []

            return {
                "rc": result.returncode,
                "stdout": result.stdout,
                "builds": int((root / "count").read_text()),
                "delays": lines("delays"),
                "docker": lines("docker-calls"),
                "log": log.read_text(),
            }

    def test_success_runs_once(self):
        r = self.run_build([""])
        self.assertEqual(
            (r["rc"], r["builds"], r["delays"], r["docker"]), (0, 1, [], [])
        )
        self.assertEqual(r["log"], "build output of attempt 1\n")

    def test_lost_connection_recovers(self):
        for error in [DISCONNECT, SOLVE_UNAVAILABLE]:
            with self.subTest(error=error):
                r = self.run_build([error, ""])
                self.assertEqual((r["rc"], r["builds"], r["delays"]), (0, 2, ["10"]))
                self.assertEqual(r["docker"], ["buildx inspect --bootstrap"])
                # The metrics parser reads only the last attempt; the job log keeps both.
                self.assertEqual(r["log"], "build output of attempt 2\n")
                self.assertIn("build output of attempt 1", r["stdout"])
                self.assertIn(error, r["stdout"])

    def test_other_transport_errors_recover(self):
        for error in [
            "ERROR: failed to build: failed to solve: connection reset by peer",
            "ERROR: failed to solve: rpc error: transport is closing",
            "ERROR: failed to push: unexpected status from PUT request: 503 Service Unavailable",
        ]:
            with self.subTest(error=error):
                r = self.run_build([error, ""])
                self.assertEqual((r["rc"], r["builds"], r["delays"]), (0, 2, ["10"]))

    def test_exhaustion_preserves_failure(self):
        r = self.run_build([DISCONNECT] * 3)
        self.assertEqual(
            (r["rc"], r["builds"], r["delays"], len(r["docker"])),
            (7, 3, ["10", "30"], 2),
        )
        self.assertEqual(r["log"], f"build output of attempt 3\n{DISCONNECT}")

    def test_deterministic_errors_do_not_retry(self):
        for error in [
            STEP_FAILED,
            "ERROR: failed to authorize: 401 Unauthorized",
            "ERROR: failed to push: denied: requested access to the resource is denied",
            "ERROR: manifest unknown",
            "No solution found when resolving dependencies",
        ]:
            with self.subTest(error=error):
                r = self.run_build([error])
                self.assertEqual((r["rc"], r["builds"], r["delays"]), (7, 1, []))

    def test_earlier_transient_does_not_mask_terminal_failure(self):
        r = self.run_build([DISCONNECT + "\n" + STEP_FAILED])
        self.assertEqual((r["rc"], r["builds"]), (7, 1))

    def test_build_step_output_does_not_retry(self):
        # BuildKit prefixes step output with "#<step> <time>", so it never starts with ERROR:.
        error = "#77 41.08 ERROR: connection reset by peer\n" + STEP_FAILED
        r = self.run_build([error])
        self.assertEqual((r["rc"], r["builds"]), (7, 1))

    def test_permanent_error_after_retry_stops(self):
        r = self.run_build([DISCONNECT, STEP_FAILED])
        self.assertEqual((r["rc"], r["builds"], r["delays"]), (7, 2, ["10"]))

    def test_failed_inspect_still_retries(self):
        r = self.run_build([DISCONNECT, ""], docker_rc=1)
        self.assertEqual((r["rc"], r["builds"]), (0, 2))

    def test_errexit_caller_receives_status(self):
        # The action step runs under bash -e -o pipefail and must reach its own exit line.
        caller = 'code=0; bash "$SCRIPT" "$LOG" "$BUILD" || code=$?; echo "caller saw $code"; exit "$code"'
        r = self.run_build([STEP_FAILED], caller=caller)
        self.assertEqual(r["rc"], 7)
        self.assertIn("caller saw 7", r["stdout"])


if __name__ == "__main__":
    unittest.main()
