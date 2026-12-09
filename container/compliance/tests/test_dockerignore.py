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
# Files that root-context images still need. The profiler imports
# deploy.utils.dynamo_deployment.
KEPT = (
    "deploy/operator/Dockerfile",
    "deploy/utils/__init__.py",
    "deploy/utils/dynamo_deployment.py",
    "lib/bindings/python/Cargo.lock",
)


def _go_manifests_under_deploy() -> list[str]:
    deploy = REPO_ROOT / "deploy"
    return sorted(
        str(path.relative_to(REPO_ROOT))
        for name in ("go.mod", "go.sum")
        for path in deploy.rglob(name)
    )


def _is_build_context_copy() -> bool:
    # The root .dockerignore leaves out .git and container/context.yaml. Every
    # source tree, a checkout or a source archive, has container/context.yaml.
    return (
        not (REPO_ROOT / ".git").exists()
        and not (REPO_ROOT / "container" / "context.yaml").exists()
    )


def test_dockerignore_excludes_uncompiled_sources() -> None:
    if not _is_build_context_copy():
        # Source tree: the rules exist, and no rule names a kept file or one
        # of its folders.
        rules = {
            line.strip()
            for line in (REPO_ROOT / ".dockerignore").read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
        expected = {"deploy/**/go.mod", "deploy/**/go.sum"}
        expected |= {f"{path}/" for path in EXCLUDED_DIRS}
        assert expected <= rules
        for path in KEPT:
            names = [path, *(str(parent) for parent in Path(path).parents)]
            for name in names:
                if name != ".":
                    assert name not in rules and f"{name}/" not in rules
        return

    # Copy of the root build context: check the files that Docker copied. A
    # later negation, a broader pattern, or a copied .dockerignore does not
    # change this check.
    missing = [path for path in KEPT if not (REPO_ROOT / path).is_file()]
    assert not missing, f"Kept files are missing from the build context: {missing}"
    present = [path for path in EXCLUDED_DIRS if (REPO_ROOT / path).exists()]
    assert not present, f"Excluded folders reached the build context: {present}"
    manifests = _go_manifests_under_deploy()
    assert not manifests, f"Go manifests reached the build context: {manifests}"
