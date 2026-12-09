# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A normal checkout skips only the opt-in archive, even with cached LFS bytes."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.integration,
    pytest.mark.parallel,
    pytest.mark.timeout(60),
    pytest.mark.skipif(shutil.which("git-lfs") is None, reason="Git LFS is required"),
]

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = (
    "recipes/nemotron-3.5-super-vl-120b-a12b/perf/traces/swe-bench-pro-trace.tar.gz"
)
OTHER = "media/other-lfs.bin"


def git(repo: Path, env: dict[str, str], *args: str) -> str:
    return subprocess.run(
        [
            "git",
            "-c",
            "user.name=Trace Test",
            "-c",
            "user.email=trace-test@example.com",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "filter.lfs.process=git-lfs filter-process",
            "-c",
            "filter.lfs.clean=git-lfs clean -- %f",
            "-c",
            "filter.lfs.smudge=git-lfs smudge -- %f",
            "-c",
            "filter.lfs.required=true",
            *args,
        ],
        cwd=repo,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    ).stdout


@pytest.mark.parametrize("populated", [False, True])
def test_checkout_exclusion_and_explicit_retrieval(
    tmp_path: Path, populated: bool
) -> None:
    env = {
        name: value for name, value in os.environ.items() if not name.startswith("GIT_")
    }
    env.update({"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull})
    origin = tmp_path / "origin"
    origin.mkdir()
    git(origin, env, "init", "-b", "main")
    shutil.copyfile(ROOT / ".lfsconfig", origin / ".lfsconfig")
    (origin / ".gitattributes").write_text(
        f"{ARCHIVE} filter=lfs diff=lfs merge=lfs -text\n"
        f"{OTHER} filter=lfs diff=lfs merge=lfs -text\n"
    )
    archive_bytes = b"tiny opt-in archive fixture\n"
    other_bytes = b"this LFS asset must still hydrate\n"
    for name, payload in ((ARCHIVE, archive_bytes), (OTHER, other_bytes)):
        path = origin / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    git(origin, env, "add", ".")
    git(origin, env, "commit", "-m", "fixture")
    checkout = tmp_path / "checkout"
    # No checkout means an explicitly populated store is present before smudging.
    git(tmp_path, env, "clone", "--no-checkout", str(origin), str(checkout))
    if populated:
        shutil.copytree(origin / ".git/lfs/objects", checkout / ".git/lfs/objects")
    else:
        assert not (checkout / ".git/lfs/objects").exists()
    git(checkout, env, "checkout", "HEAD")
    assert (
        (checkout / ARCHIVE)
        .read_bytes()
        .startswith(b"version https://git-lfs.github.com/spec/v1\n")
    )
    assert (checkout / OTHER).read_bytes() == other_bytes
    git(checkout, env, "lfs", "pull")
    assert (
        (checkout / ARCHIVE)
        .read_bytes()
        .startswith(b"version https://git-lfs.github.com/spec/v1\n")
    )
    git(checkout, env, "lfs", "pull", f"--include={ARCHIVE}", "--exclude=")
    assert (checkout / ARCHIVE).read_bytes() == archive_bytes
    assert (checkout / OTHER).read_bytes() == other_bytes
