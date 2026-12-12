# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The launchers of the pinned converters and scalers keep their checks working."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fetch = _load("fetch_and_convert", "reproduction/fetch_and_convert.py")
prepare = _load("prepare_60traces", "scripts/prepare_60traces.py")


@pytest.mark.timeout(30)
@pytest.mark.parametrize("launcher", [fetch, prepare], ids=["converters", "scalers"])
def test_frozen_scripts_run_with_assertions(monkeypatch, launcher):
    monkeypatch.setenv("PYTHONOPTIMIZE", "1")
    check = [sys.executable, "-c", "assert False"]
    # The variable alone would let the failed check pass.
    assert subprocess.run(check, capture_output=True).returncode == 0
    environment = launcher.assertions_enabled_environment()
    assert subprocess.run(check, capture_output=True, env=environment).returncode != 0


def test_an_unfinished_art_download_is_fetched_again(tmp_path):
    projection = tmp_path / fetch.ART_PROJECTION
    sidecar = projection.with_suffix(".source.json")
    projection.write_bytes(b"partial")
    fetch.discard_incomplete_art_projection(tmp_path)
    assert not projection.exists()
    # A projection with its sidecar is a finished download and is reused.
    projection.write_bytes(b"complete")
    sidecar.write_text("{}")
    fetch.discard_incomplete_art_projection(tmp_path)
    assert projection.read_bytes() == b"complete"
