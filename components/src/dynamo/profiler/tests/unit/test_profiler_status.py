# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for write_profiler_status()."""

import pytest

from dynamo.profiler.utils.profiler_status import (
    STATUS_FILE_NAME,
    ProfilerStatus,
    write_profiler_status,
)

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.unit,
    pytest.mark.planner,
]


def test_long_error_and_message_stay_on_one_line(tmp_path):
    # The output-copier sidecar reads `error:` and `message:` with
    # `grep "^key:" | sed 's/^key: *//' | tr -d '"' | tr -d "'"`, so anything
    # PyYAML folds onto a continuation line never reaches the DGDR condition.
    long_error = (
        "No profiled layout fits the 8-GPU budget for Qwen/Qwen3-32B-FP8 on h200_sxm: "
        "the smallest layout that meets TTFT 600 ms and TPOT 25 ms needs 16 GPUs. "
        "Raise the GPU budget or relax the latency targets and resubmit the request."
    )
    long_message = "Profiling failed while searching layouts. " * 4
    assert len(long_error) > 200 and len(long_message) > 160

    write_profiler_status(
        str(tmp_path),
        ProfilerStatus.FAILED,
        message=long_message.strip(),
        error=long_error,
    )

    lines = (tmp_path / STATUS_FILE_NAME).read_text().splitlines()
    for key, expected in (("error", long_error), ("message", long_message.strip())):
        matching = [line for line in lines if line.startswith(f"{key}:")]
        assert len(matching) == 1, lines
        value = matching[0][len(f"{key}:") :].strip().strip("'\"")
        assert value == expected, lines
    # Every line is either a top-level key or nothing; no folded continuations.
    assert all(not line.startswith(" ") for line in lines), lines
