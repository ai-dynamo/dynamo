# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate both Buildx source-export layouts and the upload action contract."""

import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

DIRECTORY = Path(__file__).parent


class SourceArchiveTest(unittest.TestCase):
    def run_validation(self, files, platforms):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for relative, data in files.items():
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            return subprocess.run(
                [
                    "bash",
                    str(DIRECTORY / "validate-source-archives.sh"),
                    str(root),
                    platforms,
                ],
                capture_output=True,
                text=True,
                timeout=5,
            ).returncode

    def test_multiarch_requires_each_platform_archive(self):
        files = {"linux_amd64/sources.zip": b"amd", "linux_arm64/sources.zip": b"arm"}
        self.assertEqual(self.run_validation(files, "linux/amd64,linux/arm64"), 0)
        del files["linux_arm64/sources.zip"]
        self.assertNotEqual(self.run_validation(files, "linux/amd64,linux/arm64"), 0)

    def test_empty_archive_fails(self):
        self.assertNotEqual(self.run_validation({"sources.zip": b""}, "linux/amd64"), 0)

    def test_single_platform_layouts(self):
        for relative in ("sources.zip", "linux_arm64/sources.zip"):
            with self.subTest(relative=relative):
                self.assertEqual(
                    self.run_validation({relative: b"archive"}, "linux/arm64"), 0
                )

    def test_upload_preserves_architecture_directories_and_fails_if_missing(self):
        action = yaml.safe_load((DIRECTORY / "action.yml").read_text())
        steps = action["runs"]["steps"]
        upload = next(
            step for step in steps if step["name"].startswith("Upload /sources/")
        )
        self.assertEqual(upload["with"]["path"], "/tmp/sources/")
        self.assertEqual(upload["with"]["if-no-files-found"], "error")
        self.assertTrue(upload["with"]["name"].endswith("-sources"))
        extract = next(
            step for step in steps if step["name"].startswith("Extract /sources/")
        )
        self.assertIn("validate-source-archives.sh", extract["run"])
