# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for CLI argument and ``--config`` parsing in ``dynamo.profiler.__main__``."""

import json
import sys
from unittest.mock import AsyncMock, patch

import pytest
import yaml

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.planner,
    pytest.mark.parallel,
]

try:
    import dynamo.profiler.__main__ as profiler_main
    from dynamo.profiler.utils.profile_common import (
        DEFAULT_DECODE_INTERPOLATION_GRANULARITY,
        DEFAULT_PREFILL_INTERPOLATION_GRANULARITY,
        ProfilerOperationalConfig,
    )
except ImportError:
    pytest.skip("dynamo.llm bindings not available", allow_module_level=True)


class _DummySpec:
    @staticmethod
    def model_validate(data):
        return data


def test_parse_dgdr_spec_prefers_inline_json_before_path_probe(monkeypatch) -> None:
    """Valid inline JSON should be parsed before any filesystem probing."""
    monkeypatch.setattr(profiler_main, "DynamoGraphDeploymentRequestSpec", _DummySpec)

    def _unexpected_probe(_: object) -> bool:
        raise AssertionError("Path.is_file() should not be called for inline JSON")

    monkeypatch.setattr(profiler_main.Path, "is_file", _unexpected_probe)

    spec = {"model": "foo", "request": {"targetQps": 1}}
    parsed = profiler_main._parse_dgdr_spec(json.dumps(spec))

    assert parsed == spec


def test_parse_dgdr_spec_handles_oserror_during_path_probe(monkeypatch) -> None:
    """Path probing errors should not abort JSON parsing fallback."""
    monkeypatch.setattr(profiler_main, "DynamoGraphDeploymentRequestSpec", _DummySpec)

    def _path_too_long(_: object) -> bool:
        raise OSError(36, "File name too long")

    monkeypatch.setattr(profiler_main.Path, "is_file", _path_too_long)

    with pytest.raises(ValueError, match="neither a valid file path nor valid JSON"):
        profiler_main._parse_dgdr_spec("not-json")


def test_parse_dgdr_spec_reads_json_file(monkeypatch, tmp_path) -> None:
    """A file path still works for existing JSON config files."""
    monkeypatch.setattr(profiler_main, "DynamoGraphDeploymentRequestSpec", _DummySpec)

    spec = {"model": "foo", "request": {"targetQps": 1}}
    config_file = tmp_path / "spec.json"
    config_file.write_text(json.dumps(spec))

    parsed = profiler_main._parse_dgdr_spec(str(config_file))

    assert parsed == spec


@pytest.mark.parametrize(
    "flag",
    [
        "--prefill-interpolation-granularity",
        "--decode-interpolation-granularity",
    ],
)
@pytest.mark.parametrize("granularity", [0, -1, -6])
def test_parse_args_rejects_non_positive_interpolation_granularity(
    flag: str,
    granularity: int,
    monkeypatch,
    tmp_path,
    capsys,
) -> None:
    """Main profiler CLI rejects zero/negative granularity before config parsing."""
    unused_output_dir = tmp_path / "unused"
    argv = [
        "profiler",
        "--config",
        json.dumps({"model": "foo"}),
        "--output-dir",
        str(unused_output_dir),
        flag,
        str(granularity),
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with (
        patch.object(profiler_main, "_parse_dgdr_spec") as mock_parse_dgdr_spec,
        pytest.raises(SystemExit) as exc_info,
    ):
        profiler_main._parse_args()

    assert exc_info.value.code == 2
    assert f"{flag} must be a positive integer" in capsys.readouterr().err
    mock_parse_dgdr_spec.assert_not_called()
    assert not unused_output_dir.exists()


@pytest.mark.parametrize(
    "flag",
    [
        "--prefill-interpolation-granularity",
        "--decode-interpolation-granularity",
    ],
)
@pytest.mark.parametrize("granularity", [0, -1])
def test_main_rejects_non_positive_interpolation_granularity_before_run_profile(
    flag: str,
    granularity: int,
    monkeypatch,
    tmp_path,
    capsys,
) -> None:
    """main() exits with code 2 before starting profiling or deployments."""
    output_dir = tmp_path / "out"
    argv = [
        "profiler",
        "--config",
        json.dumps({"model": "foo"}),
        "--output-dir",
        str(output_dir),
        flag,
        str(granularity),
    ]
    monkeypatch.setattr(sys, "argv", argv)

    mock_run_profile = AsyncMock()
    with (
        patch.object(profiler_main, "_parse_dgdr_spec") as mock_parse_dgdr_spec,
        patch.object(profiler_main, "run_profile", mock_run_profile),
        pytest.raises(SystemExit) as exc_info,
    ):
        profiler_main.main()

    assert exc_info.value.code == 2
    assert f"{flag} must be a positive integer" in capsys.readouterr().err
    mock_parse_dgdr_spec.assert_not_called()
    mock_run_profile.assert_not_called()
    assert not (output_dir / "profile_sla.log").exists()
    status = yaml.safe_load((output_dir / "profiler_status.yaml").read_text())
    assert status["status"] == "failed"


@pytest.mark.parametrize(
    "extra_args,expected_prefill,expected_decode",
    [
        (
            [],
            DEFAULT_PREFILL_INTERPOLATION_GRANULARITY,
            DEFAULT_DECODE_INTERPOLATION_GRANULARITY,
        ),
        (
            [
                "--prefill-interpolation-granularity",
                "1",
                "--decode-interpolation-granularity",
                "1",
            ],
            1,
            1,
        ),
        (
            [
                "--prefill-interpolation-granularity",
                "8",
                "--decode-interpolation-granularity",
                "4",
            ],
            8,
            4,
        ),
    ],
)
def test_parse_args_accepts_positive_interpolation_granularities(
    extra_args: list[str],
    expected_prefill: int,
    expected_decode: int,
    monkeypatch,
    tmp_path,
) -> None:
    """Positive granularities (and defaults) continue to parse cleanly."""
    monkeypatch.setattr(profiler_main, "DynamoGraphDeploymentRequestSpec", _DummySpec)
    output_dir = tmp_path / "unused"
    spec = {"model": "foo"}
    argv = [
        "profiler",
        "--config",
        json.dumps(spec),
        "--output-dir",
        str(output_dir),
        *extra_args,
    ]
    monkeypatch.setattr(sys, "argv", argv)

    dgdr, ops = profiler_main._parse_args()

    assert dgdr == spec
    assert ops.prefill_interpolation_granularity == expected_prefill
    assert ops.decode_interpolation_granularity == expected_decode
    assert not output_dir.exists()


@pytest.mark.parametrize(
    "field_name",
    [
        "prefill_interpolation_granularity",
        "decode_interpolation_granularity",
    ],
)
@pytest.mark.parametrize("granularity", [0, -1, -6])
def test_operational_config_rejects_non_positive_interpolation_granularity(
    field_name: str,
    granularity: int,
) -> None:
    """Direct ProfilerOperationalConfig construction rejects non-positive values."""
    with pytest.raises(
        ValueError,
        match=f"{field_name} must be a positive integer",
    ):
        ProfilerOperationalConfig(**{field_name: granularity})


def test_operational_config_accepts_positive_interpolation_granularities() -> None:
    """Direct ProfilerOperationalConfig construction accepts positive values."""
    ops = ProfilerOperationalConfig(
        prefill_interpolation_granularity=1,
        decode_interpolation_granularity=1,
    )
    assert ops.prefill_interpolation_granularity == 1
    assert ops.decode_interpolation_granularity == 1
