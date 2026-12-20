# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from tests.router.mocker_config import MockerConfig

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.router,
]


def test_mocker_config_renders_scalar_and_boolean_flags() -> None:
    config = MockerConfig(
        speedup_ratio=10.0,
        block_size=16,
        enable_prefix_caching=False,
        ais_perf_model=True,
    )

    assert config.to_cli_args() == [
        "--speedup-ratio",
        "10.0",
        "--block-size",
        "16",
        "--no-enable-prefix-caching",
        "--ais-perf-model",
    ]


@pytest.mark.parametrize(
    "value, rendered",
    [
        (
            {"model": "Qwen/Qwen3-32B", "system": "h200_sxm", "backend": "vllm"},
            '{"model": "Qwen/Qwen3-32B", "system": "h200_sxm", "backend": "vllm"}',
        ),
        ("perf-model.yaml", "perf-model.yaml"),
        (Path("configs/perf-model.yaml"), "configs/perf-model.yaml"),
    ],
    ids=["mapping", "text", "path"],
)
def test_mocker_config_renders_ais_perf_model_value(value, rendered: str) -> None:
    # A config is written as inline JSON, a file path as it is.
    assert MockerConfig(ais_perf_model=value).to_cli_args() == [
        "--ais-perf-model",
        rendered,
    ]


def test_mocker_config_rejects_unknown_fields() -> None:
    with pytest.raises(ValueError, match="Unknown mocker config field.*speedup_rato"):
        MockerConfig.from_value({"speedup_rato": 10.0})


def test_mocker_config_renders_spec_decode_flags() -> None:
    # The block is written as inline JSON.
    config = MockerConfig(
        model_name="org/draft",
        model_role="draft",
        disagg_spec_decode={"version": 1},
        spec_decode_draft_decoder="dd-0",
    )

    assert config.to_cli_args() == [
        "--model-name",
        "org/draft",
        "--model-role",
        "draft",
        "--spec-decode-draft-decoder",
        "dd-0",
        "--disagg-spec-decode",
        '{"version": 1}',
    ]


def test_mocker_config_renders_the_session_decoder_wait() -> None:
    config = MockerConfig(
        model_role="target",
        disagg_spec_decode={"version": 1, "order": "session"},
        spec_decode_draft_decoder="dd-0",
        spec_decode_session_wait_ms=250,
    )

    assert config.to_cli_args() == [
        "--model-role",
        "target",
        "--spec-decode-draft-decoder",
        "dd-0",
        "--spec-decode-session-wait-ms",
        "250",
        "--disagg-spec-decode",
        '{"version": 1, "order": "session"}',
    ]


@pytest.mark.parametrize("dp_size", [0, -1])
def test_mocker_config_requires_positive_dp_size(dp_size: int) -> None:
    with pytest.raises(ValueError, match="dp_size must be positive"):
        MockerConfig(dp_size=dp_size)
