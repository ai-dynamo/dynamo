# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for endpoint profiling CLI argument forwarding."""

import inspect
import logging
import runpy
import sys
from unittest.mock import patch

import pytest

from dynamo.profiler.utils import profile_prefill

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.unit,
    pytest.mark.planner,
]


@pytest.mark.parametrize("attention_dp_size", [None, 1, 4])
def test_prefill_cli_passes_attention_dp_size(attention_dp_size, monkeypatch, tmp_path):
    argv = [
        "profile_endpoint",
        "--mode",
        "prefill",
        "--model_name",
        "test-model",
        "--url",
        "http://test-endpoint",
        "--num_gpus",
        "4",
        "--work_dir",
        str(tmp_path),
    ]
    if attention_dp_size is not None:
        argv.extend(["--attention_dp_size", str(attention_dp_size)])
    monkeypatch.setattr(sys, "argv", argv)

    # The CLI configures the __main__ logger on every invocation.
    logger = logging.getLogger("__main__")
    with (
        patch(
            "dynamo.profiler.utils.profile_prefill.profile_prefill",
            autospec=True,
        ) as mock_profile_prefill,
        patch.object(logger, "handlers", []),
        patch.object(logger, "level", logger.level),
    ):
        runpy.run_module("dynamo.profiler.profile_endpoint", run_name="__main__")

    mock_profile_prefill.assert_called_once()
    arguments = inspect.signature(profile_prefill.profile_prefill).bind(
        *mock_profile_prefill.call_args.args,
        **mock_profile_prefill.call_args.kwargs,
    )
    arguments.apply_defaults()
    assert arguments.arguments["attention_dp_size"] == (
        1 if attention_dp_size is None else attention_dp_size
    )


@pytest.mark.parametrize(
    "max_context_length,interpolation_granularity,expected_isls",
    [
        pytest.param(616, 8, [100, 101, 102, 103], id="small-range"),
        pytest.param(1412, 8, list(range(100, 900, 100)), id="normal-range"),
    ],
)
def test_profile_prefill_helper_step_clamping(
    monkeypatch,
    tmp_path,
    max_context_length,
    interpolation_granularity,
    expected_isls,
):
    sampled = []

    def fake_get_ttft(isl: int) -> float:
        sampled.append(isl)
        return 10.0

    monkeypatch.setattr(
        profile_prefill, "plot_prefill_interpolation", lambda *args: None
    )

    profile_prefill._profile_prefill_helper(
        work_dir=str(tmp_path),
        num_gpus=1,
        max_context_length=max_context_length,
        interpolation_granularity=interpolation_granularity,
        get_ttft=fake_get_ttft,
    )

    assert sampled == expected_isls


@pytest.mark.parametrize("interpolation_granularity", [0, -1, -8])
def test_profile_prefill_helper_rejects_non_positive_granularity(
    tmp_path,
    interpolation_granularity,
):
    sampled = []

    def fake_get_ttft(isl: int) -> float:
        sampled.append(isl)
        return 10.0

    with pytest.raises(
        ValueError,
        match="interpolation_granularity must be a positive integer",
    ):
        profile_prefill._profile_prefill_helper(
            work_dir=str(tmp_path),
            num_gpus=1,
            max_context_length=16384,
            interpolation_granularity=interpolation_granularity,
            get_ttft=fake_get_ttft,
        )

    assert sampled == []


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("interpolation_granularity", [0, -1])
def test_cli_rejects_non_positive_interpolation_granularity(
    mode,
    interpolation_granularity,
    monkeypatch,
    tmp_path,
    capsys,
):
    argv = [
        "profile_endpoint",
        "--mode",
        mode,
        "--model_name",
        "test-model",
        "--url",
        "http://test-endpoint",
        "--num_gpus",
        "1",
        "--max_kv_tokens",
        "10000",
        "--work_dir",
        str(tmp_path / "unused"),
        "--interpolation_granularity",
        str(interpolation_granularity),
    ]
    monkeypatch.setattr(sys, "argv", argv)

    logger = logging.getLogger("__main__")
    with (
        patch(
            "dynamo.profiler.utils.profile_prefill.profile_prefill",
            autospec=True,
        ) as mock_profile_prefill,
        patch(
            "dynamo.profiler.utils.profile_decode.profile_decode",
            autospec=True,
        ) as mock_profile_decode,
        patch.object(logger, "handlers", []),
        patch.object(logger, "level", logger.level),
        pytest.raises(SystemExit) as exc_info,
    ):
        runpy.run_module("dynamo.profiler.profile_endpoint", run_name="__main__")

    assert exc_info.value.code == 2
    assert "--interpolation_granularity must be a positive integer" in (
        capsys.readouterr().err
    )
    mock_profile_prefill.assert_not_called()
    mock_profile_decode.assert_not_called()
    assert not (tmp_path / "unused").exists()
