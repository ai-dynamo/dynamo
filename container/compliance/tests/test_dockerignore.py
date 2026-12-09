# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Keep uncompiled source and test folders out of root Docker build contexts."""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.post_merge,
    pytest.mark.gpu_0,
    pytest.mark.unit,
]

REPO_ROOT = Path(__file__).resolve().parents[3]

# Folders that the root .dockerignore removes from the build context.
EXCLUDED_DIRS = (
    "deploy/global-discovery-mcs",
    "deploy/helm/charts/platform/tests/upgrade-preflight/helm-upgrade",
    "lib/runtime/examples",
)
# Paths that root-context images still need.
KEPT = (
    "deploy/operator/Dockerfile",
    "deploy/utils",
    "lib/bindings/python/Cargo.lock",
)


def _go_manifests_under_deploy() -> list[str]:
    deploy = REPO_ROOT / "deploy"
    return sorted(
        str(path.relative_to(REPO_ROOT))
        for name in ("go.mod", "go.sum")
        for path in deploy.rglob(name)
    )


def test_dockerignore_excludes_uncompiled_sources() -> None:
    dockerignore = REPO_ROOT / ".dockerignore"
    if dockerignore.exists():
        # Source checkout: the rules exist, and no rule names a kept path.
        rules = {
            line.strip()
            for line in dockerignore.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
        expected = {"deploy/**/go.mod", "deploy/**/go.sum"}
        expected |= {f"{path}/" for path in EXCLUDED_DIRS}
        assert expected <= rules
        for path in KEPT:
            assert path not in rules and f"{path}/" not in rules
        return

    # Image built from the root context: .dockerignore excludes itself, so
    # check the files that Docker copied. A later negation or a broader
    # pattern changes this result.
    missing = [path for path in KEPT if not (REPO_ROOT / path).exists()]
    assert not missing, f"Kept paths are missing from the build context: {missing}"
    present = [path for path in EXCLUDED_DIRS if (REPO_ROOT / path).exists()]
    assert not present, f"Excluded folders reached the build context: {present}"
    manifests = _go_manifests_under_deploy()
    assert not manifests, f"Go manifests reached the build context: {manifests}"
