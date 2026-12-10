# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep the Rust, container and publication pins on one ModelExpress candidate."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest
import yaml

pytestmark = [
    pytest.mark.core,
    pytest.mark.gpu_0,
    pytest.mark.parallel,
    pytest.mark.pre_merge,
    pytest.mark.unit,
]

ROOT = Path(__file__).resolve().parents[2]
GIT_URL = "https://github.com/ai-dynamo/modelexpress.git"
CRATES = ("modelexpress-client", "modelexpress-common")
LOCKFILES = (ROOT / "Cargo.lock", ROOT / "lib/bindings/python/Cargo.lock")


def _staged(path: Path) -> Path:
    # The component test images ship no container/ directory (.dockerignore).
    if not path.exists():
        pytest.skip(f"{path.relative_to(ROOT)} is not staged in this image")
    return path


def _toml(path: Path) -> dict:
    with _staged(path).open("rb") as handle:
        return tomllib.load(handle)


def _locked_source(lockfile: Path, crate: str) -> tuple[str, str]:
    packages = [p for p in _toml(lockfile)["package"] if p["name"] == crate]
    assert len(packages) == 1, f"{crate} must be locked exactly once in {lockfile}"
    return packages[0]["version"], packages[0]["source"]


def test_rust_container_and_publication_pins_share_one_revision() -> None:
    cargo = _toml(ROOT / "Cargo.toml")
    bindings = _toml(ROOT / "lib/bindings/python/Cargo.toml")
    context = yaml.safe_load(_staged(ROOT / "container/context.yaml").read_text())

    revisions = set()
    for crate in CRATES:
        patch = cargo["patch"]["crates-io"][crate]
        assert patch["git"] == GIT_URL
        assert re.fullmatch(r"[0-9a-f]{40}", patch["rev"])
        assert bindings["patch"]["crates-io"][crate] == patch
        revisions.add(patch["rev"])

        requirement = cargo["workspace"]["dependencies"][crate]["version"]
        assert re.fullmatch(r"\d+\.\d+\.\d+", requirement)
        for lockfile in LOCKFILES:
            version, source = _locked_source(lockfile, crate)
            assert version == requirement
            assert source == f"git+{GIT_URL}?rev={patch['rev']}#{patch['rev']}"

        publication = cargo["workspace"]["metadata"]["artifactory"]["dependencies"][
            crate
        ]
        assert publication["registry"] == "modelexpress"
        assert publication["git-rev"] == patch["rev"]
        assert re.fullmatch(
            rf"={re.escape(requirement)}-rc\.\d+", publication["version"]
        )

    assert len(revisions) == 1, "all ModelExpress crates must use one revision"
    revision = revisions.pop()

    for framework in ("vllm", "sglang"):
        assert context[framework]["modelexpress_git_rev"] == revision
        assert context[framework]["modelexpress_version"] == requirement


def test_runtime_images_install_the_wheel_built_from_the_pinned_revision() -> None:
    templates = ROOT / "container/templates"
    wheel_builder = _staged(templates / "wheel_builder.Dockerfile").read_text()
    assert "modelexpress_git_rev" in wheel_builder
    assert "modelexpress_client/python" in wheel_builder

    for name in ("vllm_runtime.Dockerfile", "sglang_runtime.Dockerfile"):
        runtime = _staged(templates / name).read_text()
        assert "/opt/dynamo/wheelhouse/modelexpress-*.whl" in runtime
        assert (
            "git+https" not in runtime
        ), f"{name} must not install ModelExpress from git"
