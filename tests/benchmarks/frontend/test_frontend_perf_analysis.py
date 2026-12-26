# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for AIPerf result loading in the benchmarks/frontend analysis scripts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

# The analysis scripts import each other by module name, so add their dir to sys.path.
ANALYSIS_DIR = (
    Path(__file__).resolve().parents[3]
    / "benchmarks"
    / "frontend"
    / "scripts"
    / "analysis"
)
sys.path.insert(0, str(ANALYSIS_DIR))

from frontend_perf_analysis import compare_runs, parse_aiperf_json  # noqa: E402
from parsing_util import load_aiperf  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.pre_merge, pytest.mark.gpu_0]

POINT = "c1_isl128"
CONFIG_ONLY = {"input_config": {"loadgen": {"concurrency": 1}}}


def _export(ttft_p50: float, itl_p50: float) -> dict:
    return {
        "time_to_first_token": {"p50": ttft_p50},
        "inter_token_latency": {"p50": itl_p50},
    }


def _write(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def _row(output: str) -> str:
    # Table rows start with the key; the regression summary has "<key>:".
    rows = [line for line in output.splitlines() if line.split()[:1] == [POINT]]
    assert len(rows) == 1, output
    return rows[0]


def test_metadata_only_json_is_not_a_result(tmp_path: Path) -> None:
    _write(tmp_path / "config.json", CONFIG_ONLY)

    assert parse_aiperf_json(tmp_path) is None


def test_result_found_after_metadata_json(tmp_path: Path) -> None:
    # config.json sorts ahead of result.json in the *.json fallback.
    _write(tmp_path / "config.json", CONFIG_ONLY)
    _write(tmp_path / "result.json", _export(120, 12))

    result = parse_aiperf_json(tmp_path)

    assert result is not None
    assert result.ttft_p50_ms == 120
    assert result.itl_p50_ms == 12


def test_recorded_zero_values_are_a_result(tmp_path: Path) -> None:
    _write(tmp_path / "profile_export_aiperf.json", _export(0, 0))

    result = parse_aiperf_json(tmp_path)

    assert result is not None
    assert result.ttft_p50_ms == 0
    assert result.itl_p50_ms == 0


def test_non_object_json_is_skipped(tmp_path: Path) -> None:
    _write(tmp_path / "a_list.json", [1, 2, 3])
    _write(tmp_path / "result.json", _export(120, 12))

    result = parse_aiperf_json(tmp_path)

    assert result is not None
    assert result.ttft_p50_ms == 120


@pytest.mark.parametrize(
    "data",
    [
        {"request_throughput": {"avg": 5}},
        {"time_to_first_token": None, "inter_token_latency": None},
    ],
    ids=["throughput_only", "null_latencies"],
)
def test_export_without_latencies_is_not_a_result(tmp_path: Path, data: dict) -> None:
    _write(tmp_path / "profile_export_aiperf.json", data)

    assert parse_aiperf_json(tmp_path) is None


def test_compare_missing_candidate_result_has_no_verdict(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(
        tmp_path / "baseline" / POINT / "profile_export_aiperf.json", _export(100, 10)
    )
    _write(tmp_path / "candidate" / POINT / "config.json", CONFIG_ONLY)

    compare_runs(tmp_path / "baseline", tmp_path / "candidate")

    row = _row(capsys.readouterr().out)
    assert row.split() == [POINT, "100.00", "-", "-", "10.00", "-", "-", "MISSING"]


@pytest.mark.parametrize(
    "baseline, candidate, expected, summary",
    [
        (
            _export(100, 10),
            {"time_to_first_token": {"p50": 100}},
            "100.00 100.00 +0.0% 10.00 - - OK",
            None,
        ),
        (
            {"ttft": {"avg": 100}},
            _export(100, 10),
            "100.00 100.00 +0.0% - 10.00 - OK",
            None,
        ),
        (
            {"ttft": {"p50": 100}},
            {"itl": {"p50": 10}},
            "100.00 - - - 10.00 - MISSING",
            None,
        ),
        (
            _export(100, 10),
            {"itl": {"p50": 0}},
            "100.00 - - 10.00 0.00 -100.0% IMPROVED",
            None,
        ),
        (
            _export(100, 10),
            {"ttft": {"p50": None}, "itl": {"p50": 20}},
            "100.00 - - 10.00 20.00 +100.0% REGRESSION",
            "TTFT -, ITL +100.0%",
        ),
    ],
    ids=[
        "missing_candidate_itl",
        "missing_baseline_itl",
        "no_overlap",
        "zero_itl",
        "null_ttft",
    ],
)
def test_compare_latency_availability(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    baseline: dict,
    candidate: dict,
    expected: str,
    summary: str | None,
) -> None:
    _write(tmp_path / "baseline" / POINT / "profile_export_aiperf.json", baseline)
    _write(tmp_path / "candidate" / POINT / "profile_export_aiperf.json", candidate)

    compare_runs(tmp_path / "baseline", tmp_path / "candidate")

    output = capsys.readouterr().out
    assert _row(output).split() == [POINT, *expected.split()]
    if summary is not None:
        assert f"{POINT}: {summary}" in output


def test_compare_reports_regression_behind_metadata_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(
        tmp_path / "baseline" / POINT / "profile_export_aiperf.json", _export(100, 10)
    )
    _write(tmp_path / "candidate" / POINT / "config.json", CONFIG_ONLY)
    _write(tmp_path / "candidate" / POINT / "result.json", _export(120, 12))

    compare_runs(tmp_path / "baseline", tmp_path / "candidate")

    row = _row(capsys.readouterr().out)
    assert "REGRESSION" in row
    assert row.count("+20.0%") == 2


def test_report_loader_skips_metadata_named_export(tmp_path: Path) -> None:
    aiperf_dir = tmp_path / "aiperf"
    _write(aiperf_dir / "profile_export_aiperf.json", CONFIG_ONLY)
    _write(aiperf_dir / "profile_results.json", _export(120, 12))

    result = load_aiperf(tmp_path)

    assert result is not None
    assert result.ttft_p50_ms == 120
    assert result.itl_p50_ms == 12


def test_report_loader_metadata_only_is_not_a_result(tmp_path: Path) -> None:
    _write(tmp_path / "aiperf" / "profile_export_aiperf.json", CONFIG_ONLY)

    assert load_aiperf(tmp_path) is None
