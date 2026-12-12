# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression checks for the narrowly approved PR4 image mutation."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[2] / "inkling-2-mini-rt/verify_runtime.py"
_SPEC = importlib.util.spec_from_file_location("inkling_2_mini_runtime", _PATH)
runtime = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(runtime)

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.post_merge,
    pytest.mark.gpu_0,
    pytest.mark.unit,
]


def _states():
    before = {
        "python": [3, 12],
        "prefix": "/opt/sglang",
        "arch": "amd64",
        "sglang": runtime.SGLANG_REVISION,
        "packages": {
            **runtime.PINS,
            "termplotlib": "0.3.9",
            "sglang-router": "0.3.2",
            "easydict": "1.13",
            "oauthlib": "4.0.0",
            "unchanged-package": "1.0",
        },
        "native": {**runtime.GOLDEN["amd64"], "/package/other.so": "original"},
        "curand": {},
    }
    after = copy.deepcopy(before)
    for name in ("termplotlib", "sglang-router", "easydict"):
        del after["packages"][name]
    return before, after


def test_only_approved_python_changes_are_accepted():
    runtime.validate_changes(*_states())


def test_replacing_the_approved_core_is_rejected():
    before, after = _states()
    after["native"][runtime.CORE] = "new-build-that-would-change-approved-aac"
    with pytest.raises(RuntimeError, match="approved native payload changed"):
        runtime.validate_changes(before, after)


def test_changing_another_protected_native_library_is_rejected():
    before, after = _states()
    after["native"]["/package/other.so"] = "modified"
    with pytest.raises(RuntimeError, match="protected native payload changed"):
        runtime.validate_changes(before, after)


@pytest.mark.parametrize(
    "name,version",
    [("jax", "0.5.0"), ("aisimulate", "0.15.0"), ("unchanged-package", "2.0")],
)
def test_unrelated_resolver_changes_are_rejected(name, version):
    before, after = _states()
    after["packages"][name] = version
    with pytest.raises(RuntimeError):
        runtime.validate_changes(before, after)


def test_upgrading_python_is_rejected():
    before, after = _states()
    after["python"] = [3, 13]
    with pytest.raises(RuntimeError, match="Python 3.12"):
        runtime.validate_changes(before, after)


def test_using_system_python_is_rejected():
    before, after = _states()
    after["prefix"] = "/usr"
    with pytest.raises(RuntimeError, match="SGLang Python environment"):
        runtime.validate_changes(before, after)


def test_losing_the_arm_curand_fix_is_rejected():
    before, after = _states()
    for state in (before, after):
        state["arch"] = "arm64"
        state["native"] = dict(runtime.GOLDEN["arm64"])
        state["curand"] = {
            "curand.h": {"target": "/original/curand.h", "sha256": "original"}
        }
    after["curand"] = {}
    with pytest.raises(RuntimeError, match="lost curand.h"):
        runtime.validate_changes(before, after)


def test_changing_the_arm_header_target_is_rejected():
    before, after = _states()
    for state in (before, after):
        state["arch"] = "arm64"
        state["native"] = dict(runtime.GOLDEN["arm64"])
        state["curand"] = {
            "curand.h": {"target": "/original/curand.h", "sha256": "original"}
        }
    after["curand"]["curand.h"]["target"] = "/different/curand.h"
    with pytest.raises(RuntimeError, match="protected curand payload changed"):
        runtime.validate_changes(before, after)


def test_aac_parser_in_ffmpeg_is_rejected_without_scanning_approved_core():
    surfaces = {
        "encoders": {"libvpx-vp9", "ppm", "rawvideo"},
        "decoders": {"vp8", "vp9", "rawvideo"},
        "parsers": {"ac3", "eac3", "vp8", "vp9", "aac"},
    }
    with pytest.raises(RuntimeError, match="unexpected FFmpeg parsers"):
        runtime.validate_ffmpeg_surfaces(surfaces)


def test_missing_vp9_cannot_make_the_negative_check_pass():
    with pytest.raises(RuntimeError, match="unexpected FFmpeg encoders"):
        runtime.validate_ffmpeg_surfaces(
            {"encoders": set(), "decoders": set(), "parsers": set()}
        )


def test_metadata_parsers_do_not_enable_audio_decoders():
    surfaces = {
        "encoders": {"libvpx-vp9", "ppm", "rawvideo"},
        "decoders": {"vp8", "vp9", "rawvideo"},
        "parsers": {"ac3", "eac3", "vp8", "vp9"},
    }
    runtime.validate_ffmpeg_surfaces(surfaces)
    surfaces["decoders"].add("ac3")
    with pytest.raises(RuntimeError, match="unexpected FFmpeg decoders"):
        runtime.validate_ffmpeg_surfaces(surfaces)
