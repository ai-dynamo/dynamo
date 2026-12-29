# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the BuildKit secret selection helper in bash, and the EPP Makefile's
secret selection in make, with synthetic inputs."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HELPER = Path(__file__).with_name("buildkit_secrets.sh")
EPP_MAKEFILE_DIR = (
    Path(__file__).resolve().parents[2] / "deploy/inference-gateway/ext-proc"
)
BASH = shutil.which("bash")
MAKE = shutil.which("make")
WARNING = "IRSA not available for this test"
# Prints the helper's stdout, then each array element on its own line.
DRIVER = """
set -euo pipefail
source "$HELPER"
ARGS=()
case "$MODE" in
  irsa) add_irsa_secret_args ARGS "$WARNING" ;;
  pypi) add_pypi_secret_args ARGS ;;
esac
echo "--"
for arg in "${ARGS[@]}"; do echo "$arg"; done
"""


def bash_version():
    if BASH is None:
        return None
    result = subprocess.run(
        [BASH, "-c", 'echo "${BASH_VERSINFO[0]} ${BASH_VERSINFO[1]}"'],
        capture_output=True,
        text=True,
        check=True,
    )
    return tuple(int(part) for part in result.stdout.split())


def skip_or_fail(test, reason):
    # CI must run these tests; a developer shell without the tool skips them.
    if os.environ.get("CI"):
        test.fail(reason)
    test.skipTest(reason)


class BuildkitSecretsTest(unittest.TestCase):
    def setUp(self):
        # The helper uses `local -n`, which needs bash 4.3 (macOS ships 3.2).
        version = bash_version()
        if version is None or version < (4, 3):
            skip_or_fail(self, f"bash 4.3+ required on PATH, found {version}")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.token = self.root / "token"
        self.token.write_text("token")
        self.netrc = self.root / "dir with space" / "netrc"
        self.netrc.parent.mkdir()
        self.netrc.write_text("machine example")

    def run_helper(self, mode, **env):
        result = subprocess.run(
            [BASH, "-c", DRIVER],
            env={
                "PATH": os.environ["PATH"],
                "HELPER": str(HELPER),
                "MODE": mode,
                "WARNING": WARNING,
                **env,
            },
            capture_output=True,
            text=True,
            check=True,
        )
        output, args = result.stdout.split("--\n")
        return output.splitlines(), args.splitlines()

    def irsa_available(self, **env):
        return (
            subprocess.run(
                [BASH, "-c", 'source "$HELPER"; irsa_credentials_available'],
                env={"PATH": os.environ["PATH"], "HELPER": str(HELPER), **env},
            ).returncode
            == 0
        )

    def irsa_env(self):
        return {
            "AWS_WEB_IDENTITY_TOKEN_FILE": str(self.token),
            "AWS_ROLE_ARN": "arn:aws:iam::0:role/test",
        }

    def pypi_env(self):
        return {
            "PIP_INDEX_URL": "https://pypi.example/simple",
            "UV_DEFAULT_INDEX": "https://pypi.example/simple",
            "NETRC": str(self.netrc),
        }

    def test_irsa_available(self):
        env = self.irsa_env()
        self.assertTrue(self.irsa_available(**env))
        self.assertEqual(
            self.run_helper("irsa", **env),
            (
                [],
                [
                    "--secret",
                    f"id=aws-web-identity-token,src={self.token}",
                    "--secret",
                    "id=aws-role-arn,env=AWS_ROLE_ARN",
                ],
            ),
        )

    def test_irsa_unavailable_warns(self):
        missing = str(self.root / "missing")
        cases = {
            "token unset": {"AWS_ROLE_ARN": "arn:aws:iam::0:role/test"},
            "token file missing": {
                **self.irsa_env(),
                "AWS_WEB_IDENTITY_TOKEN_FILE": missing,
            },
            "role unset": {"AWS_WEB_IDENTITY_TOKEN_FILE": str(self.token)},
            "role empty": {**self.irsa_env(), "AWS_ROLE_ARN": ""},
        }
        for name, env in cases.items():
            with self.subTest(name):
                self.assertFalse(self.irsa_available(**env))
                self.assertEqual(
                    self.run_helper("irsa", **env), ([f"::warning::{WARNING}"], [])
                )

    def test_pypi_all_present(self):
        self.assertEqual(
            self.run_helper("pypi", **self.pypi_env()),
            (
                [],
                [
                    "--secret",
                    "id=pip-index-url,env=PIP_INDEX_URL",
                    "--secret",
                    "id=uv-default-index,env=UV_DEFAULT_INDEX",
                    "--secret",
                    f"id=pypi-netrc,src={self.netrc}",
                ],
            ),
        )

    def test_pypi_incomplete_adds_nothing(self):
        cases = {}
        for var in ("PIP_INDEX_URL", "UV_DEFAULT_INDEX", "NETRC"):
            env = self.pypi_env()
            del env[var]
            cases[f"{var} unset"] = env
        cases["netrc file missing"] = {
            **self.pypi_env(),
            "NETRC": str(self.root / "missing"),
        }
        for name, env in cases.items():
            with self.subTest(name):
                self.assertEqual(self.run_helper("pypi", **env), ([], []))


class EppMakefileSecretsTest(unittest.TestCase):
    def setUp(self):
        if MAKE is None:
            skip_or_fail(self, "make not found on PATH")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.token = Path(temp.name) / "token"
        self.token.write_text("token")
        self.missing = Path(temp.name) / "missing"

    def secret_args(self, token_file):
        # IMAGE_BUILD_CMD=echo prints the Buildx arguments instead of building.
        result = subprocess.run(
            [
                MAKE,
                "-s",
                "-C",
                str(EPP_MAKEFILE_DIR),
                "image-multiarch-push",
                "IMAGE_BUILD_CMD=echo",
                "GIT_TAG=test",
                "USE_SCCACHE=true",
                "SCCACHE_BUCKET=bucket",
                "SCCACHE_REGION=region",
            ],
            env={
                "PATH": os.environ["PATH"],
                "AWS_WEB_IDENTITY_TOKEN_FILE": str(token_file),
                "AWS_ROLE_ARN": "arn:aws:iam::0:role/test",
            },
            capture_output=True,
            text=True,
            check=True,
        )
        args = result.stdout.split()
        self.assertIn("USE_SCCACHE=true", args)
        return [arg for arg in args if arg.startswith("id=aws-")]

    def test_token_file_present(self):
        self.assertEqual(
            self.secret_args(self.token),
            [
                f"id=aws-web-identity-token,src={self.token}",
                "id=aws-role-arn,env=AWS_ROLE_ARN",
            ],
        )

    def test_token_file_missing(self):
        self.assertEqual(self.secret_args(self.missing), [])


if __name__ == "__main__":
    unittest.main()
