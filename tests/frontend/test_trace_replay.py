# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Experimental CPU replay, selected explicitly outside required CI lanes."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.frontend.trace_replay.runner import RunOptions, run

pytestmark = [
    pytest.mark.nightly,
    pytest.mark.skip_in_nightly,
    pytest.mark.gpu_0,
    pytest.mark.integration,
    pytest.mark.core,
    pytest.mark.skipif(
        os.environ.get("DYN_RUN_FRONTEND_REPLAY") != "1",
        reason="experimental replay is opt-in: set DYN_RUN_FRONTEND_REPLAY=1",
    ),
]


@pytest.mark.timeout(300)
@pytest.mark.parametrize(
    "name,count,variable",
    [
        ("deepseek_v41", 7, "DYN_REPLAY_MODEL_DIR"),
        ("deepseek_v41_authored", 7, "DYN_REPLAY_MODEL_DIR"),
        ("gpt_oss", 3, "DYN_REPLAY_GPT_OSS_MODEL_DIR"),
    ],
)
def test_public_corpus_through_real_frontend(
    tmp_path: Path, name: str, count: int, variable: str
) -> None:
    configured = os.environ.get(variable)
    if configured is None:
        pytest.fail(
            f"set {variable} to the hash-verified native model bundle; see trace_replay/README.md"
        )
    corpus = Path(__file__).parent / "trace_replay" / "fixtures" / name
    code, summary = run(
        RunOptions(
            corpus=corpus,
            model_dir=Path(configured),
            output_dir=tmp_path / "replay",
            concurrency=1,
        )
    )
    expected_executions = count * len(RunOptions.modes) * len(RunOptions.schedules)
    assert summary["coverage"]["selected_cases"] == count
    assert summary["coverage"]["executions_completed"] == expected_executions
    assert code == 0, summary
    assert summary["counts"]["pass"] == expected_executions
