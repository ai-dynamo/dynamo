# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the native NOTICES generator.

Run from the repo root with the compliance package on the path:

    PYTHONPATH=container python -m pytest container/compliance/tests/test_native_generator.py
"""

from __future__ import annotations

from pathlib import Path

import pytest
from compliance.generators import native

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]

_YAML = Path(__file__).resolve().parents[1] / "native_packages.yaml"


def test_relative_text_path_resolves_next_to_yaml(tmp_path, monkeypatch):
    """The libzmq notice keeps its exception from any working directory."""
    monkeypatch.chdir(tmp_path)
    native.generate(_YAML, tmp_path, image_filter="dynamo-sidecar")
    notices = (tmp_path / "NOTICES-Native.txt").read_text(encoding="utf-8")
    assert "## libzmq 4.3.4" in notices
    assert "SPECIAL EXCEPTION GRANTED BY COPYRIGHT HOLDERS" in notices
