# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse

import pytest

from dynamo.frontend.frontend_args import FrontendArgGroup, FrontendConfig

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]


def _config(argv: list[str]) -> FrontendConfig:
    parser = argparse.ArgumentParser()
    FrontendArgGroup().add_arguments(parser)
    return FrontendConfig.from_cli_args(parser.parse_args(argv))


def test_acceptance_timeout_defaults_to_ten_seconds() -> None:
    config = _config([])
    config.validate()
    assert config.spec_decode_acceptance_timeout == 10.0


def test_acceptance_timeout_comes_from_the_flag_or_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DYN_SPEC_DECODE_ACCEPTANCE_TIMEOUT", "2.5")
    assert _config([]).spec_decode_acceptance_timeout == 2.5
    flag = _config(["--spec-decode-acceptance-timeout", "0.5"])
    assert flag.spec_decode_acceptance_timeout == 0.5


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_acceptance_timeout_must_be_a_positive_number_of_seconds(value: str) -> None:
    config = _config(["--spec-decode-acceptance-timeout", value])
    with pytest.raises(ValueError, match="--spec-decode-acceptance-timeout"):
        config.validate()


def test_session_settings_default_to_thirty_seconds_and_no_server_choice() -> None:
    config = _config([])
    config.validate()
    assert config.spec_decode_session_timeout == 30.0
    assert config.spec_decode_choose_draft_prefill is False


def test_session_settings_come_from_the_flags_or_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DYN_SPEC_DECODE_SESSION_TIMEOUT", "3")
    monkeypatch.setenv("DYN_SPEC_DECODE_CHOOSE_DRAFT_PREFILL", "true")
    config = _config([])
    assert config.spec_decode_session_timeout == 3.0
    assert config.spec_decode_choose_draft_prefill is True
    flags = _config(
        [
            "--spec-decode-session-timeout",
            "0.5",
            "--no-spec-decode-choose-draft-prefill",
        ]
    )
    assert flags.spec_decode_session_timeout == 0.5
    assert flags.spec_decode_choose_draft_prefill is False


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_session_timeout_must_be_a_positive_number_of_seconds(value: str) -> None:
    config = _config(["--spec-decode-session-timeout", value])
    with pytest.raises(ValueError, match="--spec-decode-session-timeout"):
        config.validate()
