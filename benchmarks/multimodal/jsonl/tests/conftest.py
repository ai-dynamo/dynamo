# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pytest bootstrap for invocations rooted at benchmarks/pyproject.toml."""

import sys
from pathlib import Path

import pytest

# benchmarks/pyproject.toml defines [tool.pytest.ini_options] with
# --strict-markers and no markers list, so running a bare
# `pytest benchmarks/multimodal/jsonl/tests/...` sets rootdir to benchmarks/,
# omits the repository root from sys.path, and lacks the root marker catalog.
_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_LOCAL_MARKERS = (
    "pre_merge: marks tests to run before merging",
    "gpu_0: marks tests that don't require GPU",
    "unit: marks tests as unit tests",
    "parallel: marks tests that can run in parallel with pytest-xdist",
)


def pytest_configure(config: pytest.Config) -> None:
    registered = {entry.split(":", 1)[0].strip() for entry in config.getini("markers")}
    for spec in _LOCAL_MARKERS:
        if spec.split(":", 1)[0].strip() not in registered:
            config.addinivalue_line("markers", spec)
