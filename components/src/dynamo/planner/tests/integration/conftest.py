# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixtures for Planner tests that use the released AISim operation tables."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def aisim_systems() -> Path:
    """Prepare the release-pinned data before tests exercise it offline."""
    # The fresh process reads the Hub setting before importing huggingface_hub.
    code = """
from aisim_core.data.default_systems import default_systems_path
from aisim_core.data.fetch import Cache
from filelock import FileLock

cache_root = Cache().root
cache_root.mkdir(parents=True, exist_ok=True)
with FileLock(str(cache_root / ".dynamo-test-op-data.lock"), timeout=600):
    print(default_systems_path())
"""
    path = subprocess.check_output(
        [sys.executable, "-c", code],
        env={**os.environ, "HF_HUB_OFFLINE": "0"},
        text=True,
        timeout=630,
    )
    return Path(path.strip())
