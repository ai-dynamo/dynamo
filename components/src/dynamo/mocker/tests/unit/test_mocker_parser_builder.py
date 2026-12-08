# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``build_mocker_parser``: another mocker's parser, against an explicit env."""

import argparse
import os

import pytest

from dynamo.mocker.args import (
    build_mocker_parser,
    parse_args,
    set_ais_perf_model_source,
)
from tests.utils.ais_perf_model import AIS_PERF_MODEL_ENV

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.parallel,
    pytest.mark.unit,
    pytest.mark.usefixtures("no_ais_environment"),
]


def options(parser):
    """Return ``{option string: dest}`` of every option ``parser`` knows."""
    # argparse has no public list of a parser's options.
    return {
        option: action.dest for option, action in parser._option_string_actions.items()
    }


def test_registers_the_options_parse_args_registers(monkeypatch):
    parsers = []
    parse = argparse.ArgumentParser.parse_args

    def record(parser, *args, **kwargs):
        parsers.append(parser)
        return parse(parser, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(argparse.ArgumentParser, "parse_args", record)
        parse_args([])
    (process_parser,) = parsers

    expected = options(process_parser)
    for option in ("-h", "--help", "--version"):
        del expected[option]
    assert options(build_mocker_parser({})) == expected
    assert "--ais-perf-model" in expected
    assert "--router-mode" in expected


def test_reads_only_the_given_env(monkeypatch):
    # What this process has set: every variable the mocker reads itself, and
    # one of those the router group reads.
    ours = {
        "DYN_DISCOVERY_BACKEND": "file",
        "DYN_REQUEST_PLANE": "nats",
        "DYN_RESPONSE_PLANE": "quic",
        "DYN_EVENT_PLANE": "zmq",
        "DYN_ROUTER_MODE": "kv",
    }
    for name, value in ours.items():
        monkeypatch.setenv(name, value)
    before = dict(os.environ)

    namespace = build_mocker_parser({"DYN_DISCOVERY_BACKEND": "mem"}).parse_args([])

    assert namespace.discovery_backend == "mem"
    assert namespace.request_plane == "tcp"
    assert namespace.response_plane is None
    assert namespace.event_plane is None
    assert namespace.router_mode is None
    assert dict(os.environ) == before


def test_reads_the_argument_list_of_another_mocker(monkeypatch):
    # The variable of the process that reads is not the other mocker's.
    monkeypatch.setenv(AIS_PERF_MODEL_ENV, "ours.yaml")
    parser = build_mocker_parser({})

    namespace, rest = parser.parse_known_args(
        ["--ais-perf-m", "theirs.yaml", "--ais-sys", "h100_sxm", "--not-a-flag", "x"]
    )
    # The other mocker's variable is empty, which counts as unset.
    set_ais_perf_model_source(namespace, "")

    # A removed flag is not a mocker flag any more.
    assert rest == ["--ais-sys", "h100_sxm", "--not-a-flag", "x"]
    assert namespace.ais_perf_model_value == "theirs.yaml"
    assert namespace.ais_perf_model_source == "--ais-perf-model"


@pytest.mark.parametrize("env", ["", "theirs.yaml"])
def test_value_of_another_mocker_comes_from_its_variable(env, monkeypatch):
    monkeypatch.setenv(AIS_PERF_MODEL_ENV, "ours.yaml")
    namespace = build_mocker_parser({}).parse_args([])

    set_ais_perf_model_source(namespace, env)

    assert namespace.ais_perf_model_value == (env or None)
    assert namespace.ais_perf_model_source == (AIS_PERF_MODEL_ENV if env else None)


def test_error_is_an_error_of_the_given_parser():
    class Raising(argparse.ArgumentParser):
        def error(self, message):
            raise ValueError(message)

    parser = build_mocker_parser({}, Raising(add_help=False))

    with pytest.raises(ValueError, match="--ais-perf-model: expected one argument"):
        parser.parse_args(["--ais-perf-model"])
