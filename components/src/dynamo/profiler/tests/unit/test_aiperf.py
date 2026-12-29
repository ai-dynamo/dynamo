# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the AIPerf command and failure diagnostics."""

import logging
from unittest.mock import MagicMock, patch

import pytest

from dynamo.profiler.utils.aiperf import (
    _get_common_aiperf_cmd,
    benchmark_decode,
    benchmark_prefill,
    get_prefill_ttft,
)

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.unit,
    pytest.mark.planner,
]


def test_common_command_only_uses_supported_ignore_eos_input():
    command = _get_common_aiperf_cmd("artifacts")
    extra_inputs = [
        command[index + 1]
        for index, argument in enumerate(command)
        if argument == "--extra-inputs"
    ]

    assert extra_inputs == ["ignore_eos:true"]


def _failed_process(stdout: str, stderr: str) -> MagicMock:
    process = MagicMock(returncode=1)
    process.communicate.return_value = (stdout, stderr)
    return process


def test_benchmark_prefill_logs_stdout_and_stderr(caplog):
    process = _failed_process("request rejected", "profile failed")

    with (
        patch("dynamo.profiler.utils.aiperf.subprocess.Popen", return_value=process),
        caplog.at_level(logging.ERROR, logger="dynamo.profiler.utils.aiperf"),
    ):
        result = benchmark_prefill(
            100,
            "artifacts",
            "test-model",
            "test-tokenizer",
        )

    assert result is None
    assert "stdout: request rejected" in caplog.text
    assert "stderr: profile failed" in caplog.text


def test_benchmark_decode_logs_stdout_and_stderr(caplog):
    warmup_process = MagicMock(returncode=0)
    warmup_process.communicate.return_value = ("", "")
    profile_process = _failed_process("request rejected", "profile failed")

    with (
        patch(
            "dynamo.profiler.utils.aiperf.subprocess.Popen",
            side_effect=[warmup_process, profile_process],
        ),
        caplog.at_level(logging.ERROR, logger="dynamo.profiler.utils.aiperf"),
    ):
        result = benchmark_decode(
            100,
            10,
            1,
            "artifacts",
            "test-model",
            "test-tokenizer",
        )

    assert result is None
    assert "stdout: request rejected" in caplog.text
    assert "stderr: profile failed" in caplog.text


@pytest.mark.parametrize("warmup_request_count", [0, 3, 12])
def test_benchmark_decode_forwards_warmup_request_count(warmup_request_count):
    process = MagicMock(returncode=0)
    process.communicate.return_value = ("", "")
    expected_result = {"inter_token_latency": {"avg": 1.0}}

    with (
        patch(
            "dynamo.profiler.utils.aiperf.subprocess.Popen",
            return_value=process,
        ) as mock_popen,
        patch(
            "dynamo.profiler.utils.aiperf.get_aiperf_result",
            return_value=expected_result,
        ),
    ):
        result = benchmark_decode(
            100,
            10,
            1,
            "artifacts",
            "test-model",
            "test-tokenizer",
            warmup_request_count=warmup_request_count,
        )

    assert result is expected_result
    assert mock_popen.call_count == 2
    for call in mock_popen.call_args_list:
        command = call.args[0]
        assert command[command.index("--warmup-request-count") + 1] == str(
            warmup_request_count
        )


def test_benchmark_decode_stops_when_warmup_fails(caplog):
    warmup_process = _failed_process("warmup rejected", "warmup failed")

    with (
        patch(
            "dynamo.profiler.utils.aiperf.subprocess.Popen",
            return_value=warmup_process,
        ) as mock_popen,
        caplog.at_level(logging.ERROR, logger="dynamo.profiler.utils.aiperf"),
    ):
        result = benchmark_decode(
            100,
            10,
            1,
            "artifacts",
            "test-model",
            "test-tokenizer",
        )

    assert result is None
    mock_popen.assert_called_once()
    assert "AIPerf warm-up failed with error code: 1" in caplog.text
    assert "stdout: warmup rejected" in caplog.text
    assert "stderr: warmup failed" in caplog.text


@pytest.mark.parametrize(
    "max_ttft, expected",
    [(400.0, 40.0), (240.0, None), (200.0, None), (float("nan"), None)],
    ids=["positive", "zero", "negative", "nan"],
)
def test_dep_prefill_ttft_skips_unusable_samples(caplog, max_ttft, expected):
    result = {
        "time_to_first_token": {"max": max_ttft},
        "inter_token_latency": {"avg": 20.0},
    }

    with (
        patch("dynamo.profiler.utils.aiperf.benchmark_prefill", return_value=result),
        caplog.at_level(logging.WARNING, logger="dynamo.profiler.utils.aiperf"),
    ):
        ttft = get_prefill_ttft(
            100, "artifacts", "test-model", "test-tokenizer", attention_dp_size=2
        )

    assert ttft == (None if expected is None else pytest.approx(expected))
    assert ("isl=100" in caplog.text) == (expected is None)
