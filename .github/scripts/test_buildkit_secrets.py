# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the BuildKit secret selection helper in bash with synthetic inputs."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

HELPER = Path(__file__).with_name("buildkit_secrets.sh")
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


class BuildkitSecretsTest(unittest.TestCase):
    def setUp(self):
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
            ["bash", "-c", DRIVER],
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
                ["bash", "-c", 'source "$HELPER"; irsa_credentials_available'],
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


if __name__ == "__main__":
    unittest.main()
