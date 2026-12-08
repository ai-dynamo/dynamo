# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import json

import pytest

from dynamo.common.configuration.groups.ais_perf_args import (
    AisPerfArgGroup,
    AisPerfConfigBase,
)

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.usefixtures("no_ais_environment"),
]

CONFIG = {
    "model": "example/model",
    "system": "h200_sxm",
    "backend": "vllm",
    "worker_type": "prefill",
}


def _parse(args):
    parser = argparse.ArgumentParser()
    AisPerfArgGroup().add_arguments(parser)
    return AisPerfConfigBase.from_cli_args(parser.parse_args(args))


def test_inline_value_uses_canonical_defaults():
    payload = _parse(["--ais-perf-model", json.dumps(CONFIG)]).ais_perf_kwargs()[
        "config"
    ]
    assert payload["worker_type"] == "prefill"
    assert payload["estimation_mode"] == "auto"
    assert payload["fallback_policy"] == "deny"
    assert not any(name.startswith("aic_") for name in payload)


def test_file_value_preserves_tuning_roots_and_worker_identity(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    path = tmp_path / "perf.yaml"
    path.write_text(
        f"""model: example/model
system: h200_sxm
backend: vllm
worker_type: prefill
estimation_mode: fpm_regression
systems_paths: [{first}, {second}]
estimator_config:
  fpm_regression:
    sampling:
      bins_per_axis: [4, 8]
"""
    )
    payload = _parse(["--ais-perf-model", str(path)]).ais_perf_kwargs()["config"]
    assert payload["worker_type"] == "prefill"
    assert payload["systems_paths"] == [str(first), str(second)]
    assert payload["estimator_config"]["fpm_regression"]["sampling"][
        "bins_per_axis"
    ] == [4, 8]


def test_missing_value_names_the_flag_and_the_variable():
    with pytest.raises(
        ValueError,
        match=(
            "^--router-prefill-load-model=ais requires an AIS perf model: "
            "set --ais-perf-model or DYN_AIS_PERF_MODEL$"
        ),
    ):
        _parse([]).ais_perf_kwargs()


def test_unknown_config_key_is_rejected():
    value = json.dumps({**CONFIG, "typo": True})
    with pytest.raises(ValueError, match="unexpected keyword argument 'typo'"):
        _parse(["--ais-perf-model", value]).ais_perf_kwargs()


def test_conflicting_spellings_are_rejected():
    with pytest.raises(SystemExit):
        _parse(["--ais-mtp-seed", "2", "--aic-mtp-seed", "2"])


@pytest.mark.parametrize("prefix", ["ais", "aic"])
def test_repeated_flag_with_same_spelling_uses_last_value(prefix):
    assert (
        _parse([f"--{prefix}-mtp-seed", "2", f"--{prefix}-mtp-seed", "4"]).ais_mtp_seed
        == 4
    )


@pytest.mark.parametrize(
    "legacy_name", ["DYN_AIC_MTP_SEED", "DYN_AIC_NEXTN_ACCEPT_RATES"]
)
def test_retired_environment_fails_before_constructing_ais_config(
    monkeypatch, legacy_name
):
    monkeypatch.setenv(legacy_name, "7" if legacy_name.endswith("SEED") else "0.5")
    config = _parse(["--ais-perf-model", json.dumps(CONFIG)])
    with pytest.raises(ValueError, match=rf"{legacy_name}.*DYN_AIS_"):
        config.ais_perf_kwargs()


def test_only_ais_environment_is_read(monkeypatch):
    monkeypatch.setenv("DYN_AIC_MTP_SEED", "7")
    assert _parse([]).ais_mtp_seed == 42
    monkeypatch.setenv("DYN_AIS_MTP_SEED", "9")
    assert _parse([]).ais_mtp_seed == 9


# --ais-nextn was removed with the other per-field flags. It stays known to
# the parser only so that it is not read as --ais-nextn-accept-rates.
@pytest.mark.parametrize("flag", ["--ais-nextn", "--aic-nextn"])
def test_removed_nextn_flag_is_not_read_as_accept_rates(flag, capsys):
    with pytest.raises(SystemExit) as error:
        _parse([flag, "2"])

    assert error.value.code == 2
    assert "no longer a flag; set nextn in the AIS perf model config" in (
        capsys.readouterr().err
    )


@pytest.mark.parametrize(
    "flag",
    ["--ais-perf-config", "--ais-backend", "--ais-system", "--ais-tp-size"],
)
def test_removed_flag_is_unrecognized(flag, capsys):
    with pytest.raises(SystemExit) as error:
        _parse([flag, "x"])

    assert error.value.code == 2
    assert f"unrecognized arguments: {flag} x" in capsys.readouterr().err


def test_legacy_router_selector_normalizes_at_cli_boundary():
    from dynamo.common.configuration.groups.kv_router_args import KvRouterArgGroup

    parser = argparse.ArgumentParser()
    KvRouterArgGroup().add_arguments(parser)
    assert (
        parser.parse_args(
            ["--router-prefill-load-model", "aic"]
        ).router_prefill_load_model
        == "ais"
    )


@pytest.mark.parametrize("replacement", [None, "perf_model in each --pools entry"])
def test_help_points_to_the_input_the_component_reads(replacement):
    parser = argparse.ArgumentParser()
    AisPerfArgGroup(replacement=replacement).add_arguments(parser)
    # argparse has no public list of a parser's options.
    texts = {
        option: action.help
        for option, action in parser._option_string_actions.items()
        if action.help is not argparse.SUPPRESS
    }
    new_input = replacement or "--ais-perf-model"

    assert sorted(texts) == [
        "--aic-mtp-seed",
        "--aic-nextn-accept-rates",
        "--ais-mtp-seed",
        "--ais-nextn-accept-rates",
        "--ais-perf-model",
        "--help",
        "--router-prefill-load-worker-type",
        "-h",
    ]
    assert texts["--router-prefill-load-worker-type"].startswith(
        f"Worker type whose config the router takes from {new_input}; "
    )
    if replacement is not None:
        assert replacement in texts["--ais-perf-model"]
        # No text sends the reader to the flag the component does not read.
        assert not [flag for flag, text in texts.items() if "--ais-perf-model" in text]
    else:
        # The flag is not registered with env_var=; its help is where --help
        # names the variable.
        assert "DYN_AIS_PERF_MODEL" in texts["--ais-perf-model"]
