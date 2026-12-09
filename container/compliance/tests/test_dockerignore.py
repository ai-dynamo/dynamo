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


@pytest.mark.skipif(
    not (REPO_ROOT / ".dockerignore").exists(),
    reason=".dockerignore is excluded from container build contexts",
)
def test_dockerignore_excludes_shipped_lockfiles() -> None:
    rules = {
        line.strip()
        for line in (REPO_ROOT / ".dockerignore").read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    assert {
        "deploy/**/go.mod",
        "deploy/**/go.sum",
        "deploy/helm/charts/platform/tests/upgrade-preflight/helm-upgrade/",
        "deploy/global-discovery-mcs/",
        "lib/runtime/examples/",
    } <= rules
    assert "lib/bindings/python/Cargo.lock" not in rules
    assert "deploy/utils/" not in rules
    assert "deploy/operator/" not in rules
