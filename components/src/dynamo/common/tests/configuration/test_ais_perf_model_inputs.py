# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AIS perf model inputs of the frontend, the routers and squeeze_evolve.

They share one argument group, so each rule is checked once, through the
frontend parser. One test runs in every component: a value builds the config.
"""

import argparse
import json

import pytest

import dynamo.router.args as router_args
from dynamo.frontend.frontend_args import FrontendArgGroup, FrontendConfig
from dynamo.router.args import DynamoRouterArgGroup, DynamoRouterConfig
from dynamo.router.args import parse_args as parse_router_args
from dynamo.squeeze_evolve.args import SqueezeEvolveArgGroup, SqueezeEvolveRunConfig
from dynamo.thunderagent_router.args import (
    ThunderAgentArgGroup,
    ThunderAgentRouterConfig,
)
from tests.utils.ais_perf_model import AIS, IDENTITY, MODEL, NOT_AIS, exactly, expected

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.usefixtures("no_ais_environment"),
]

ENDPOINT = ["--endpoint", "dynamo.prefill.generate"]


def _frontend(args):
    parser = argparse.ArgumentParser()
    FrontendArgGroup().add_arguments(parser)
    return FrontendConfig.from_cli_args(
        parser.parse_args(["--router-mode", "kv", *args])
    )


def _router(args):
    parser = argparse.ArgumentParser()
    DynamoRouterArgGroup().add_arguments(parser)
    return DynamoRouterConfig.from_cli_args(parser.parse_args([*ENDPOINT, *args]))


def _thunderagent_router(args):
    parser = argparse.ArgumentParser()
    ThunderAgentArgGroup().add_arguments(parser)
    return ThunderAgentRouterConfig.from_cli_args(parser.parse_args([*ENDPOINT, *args]))


def _squeeze_evolve(args, ais_perf_model=None):
    """Parse with one tier; ``ais_perf_model`` is written into that tier."""
    tier = {"endpoint": "dynamo.small.generate", "model": MODEL}
    if ais_perf_model is not None:
        tier["ais_perf_model"] = ais_perf_model
    parser = argparse.ArgumentParser()
    SqueezeEvolveArgGroup().add_arguments(parser)
    return SqueezeEvolveRunConfig.from_cli_args(
        parser.parse_args(
            ["--tiers", json.dumps([tier]), "--model-name", "squeeze/test", *args]
        )
    )


# Each entry parses the arguments with the component's own parser and returns
# the config before validate() ran. Only the test that checks how a component
# is wired to the shared group runs in every component.
COMPONENTS = {
    "frontend": _frontend,
    "router": _router,
    "thunderagent_router": _thunderagent_router,
    "squeeze_evolve": _squeeze_evolve,
}
every_component = pytest.mark.parametrize("component", sorted(COMPONENTS))


def _one(**keys):
    """Return inline JSON of one AIS perf model config."""
    return json.dumps({**IDENTITY, **keys})


NEW = ["--ais-perf-model", _one(worker_type="aggregated")]


@every_component
def test_value_builds_config_in_every_component(component):
    if component == "squeeze_evolve":
        # squeeze_evolve reads the value from the tier, not from the flag.
        config = _squeeze_evolve(AIS, ais_perf_model=NEW[1])
    else:
        config = COMPONENTS[component]([*AIS, *NEW])

    config.validate()
    if component == "squeeze_evolve":
        (built,) = config.ais_perf_kwargs_by_tier()
    else:
        built = config.ais_perf_kwargs()

    assert built == expected()


def test_typed_value_wins_over_env(monkeypatch):
    monkeypatch.setenv("DYN_AIS_PERF_MODEL", _one(worker_type="prefill", tp=2))
    from_env = _frontend(AIS)
    typed = _frontend([*AIS, *NEW])

    from_env.validate()
    typed.validate()

    assert from_env.ais_perf_kwargs() == expected(worker_type="prefill", tp=2)
    assert typed.ais_perf_kwargs() == expected()


# The rules that select an entry are tested with dynamo.common.ais_perf_model;
# here the flag and the variable reach them.
def test_worker_type_env_is_used_and_checked(monkeypatch):
    several = json.dumps(
        [{**IDENTITY, "worker_type": name} for name in ("prefill", "aggregated")]
    )
    args = [*AIS, "--ais-perf-model", several]

    monkeypatch.setenv("DYN_ROUTER_PREFILL_LOAD_WORKER_TYPE", "prefill")
    config = _frontend(args)
    config.validate()
    assert config.ais_perf_kwargs() == expected(worker_type="prefill")
    # It is also the worker type of a config that names none.
    unnamed = _frontend([*AIS, "--ais-perf-model", _one()])
    assert unnamed.ais_perf_kwargs() == expected(worker_type="prefill")

    monkeypatch.setenv("DYN_ROUTER_PREFILL_LOAD_WORKER_TYPE", "decode")
    with pytest.raises(ValueError, match="^DYN_ROUTER_PREFILL_LOAD_WORKER_TYPE is "):
        _frontend(args).validate()
    # A typed worker type is used and the variable is not read.
    typed = _frontend([*args, "--router-prefill-load-worker-type", "aggregated"])
    typed.validate()
    assert typed.ais_perf_kwargs() == expected(worker_type="aggregated")

    monkeypatch.setenv("DYN_ROUTER_PREFILL_LOAD_WORKER_TYPE", "")
    with pytest.raises(ValueError, match="it has entries for prefill and aggregated"):
        _frontend(args).validate()


def test_env_only_value_is_ignored_without_ais_load_model(monkeypatch):
    monkeypatch.setenv("DYN_AIS_PERF_MODEL", "/not/a/local/file.yaml")
    monkeypatch.setenv("DYN_ROUTER_PREFILL_LOAD_WORKER_TYPE", "decode")
    config = _frontend(NOT_AIS)

    config.validate()

    assert config.router_prefill_load_model == "none"


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--ais-perf-model", NEW[1]),
        ("--router-prefill-load-worker-type", "prefill"),
    ],
    ids=["perf-model", "worker-type"],
)
def test_flag_without_ais_load_model_is_rejected(flag, value):
    config = _frontend([*NOT_AIS, flag, value])

    with pytest.raises(
        ValueError, match=exactly(f"{flag} requires --router-prefill-load-model=ais")
    ):
        config.validate()


def test_removed_variables_are_not_read(monkeypatch):
    # A process that sets only variables of the removed inputs has no AIS perf
    # model.
    monkeypatch.setenv("DYN_AIS_PERF_CONFIG", NEW[1])
    monkeypatch.setenv("DYN_AIS_BACKEND", "vllm")
    monkeypatch.setenv("DYN_AIS_SYSTEM", "h200_sxm")
    monkeypatch.setenv("DYN_AIS_MODEL_PATH", MODEL)

    with pytest.raises(
        ValueError,
        match=exactly(
            "--router-prefill-load-model=ais requires an AIS perf model: "
            "set --ais-perf-model or DYN_AIS_PERF_MODEL"
        ),
    ):
        config = _frontend(AIS)
        config.validate()
        config.ais_perf_kwargs()


def test_accept_rates_are_checked():
    value = _one(worker_type="aggregated", nextn=2)
    config = _frontend(
        [*AIS, "--ais-perf-model", value, "--ais-nextn-accept-rates", "abc"]
    )

    with pytest.raises(ValueError, match="^ais_nextn_accept_rates must be "):
        config.validate()


def test_router_start_passes_config(monkeypatch):
    # The native class is replaced: only its arguments matter here.
    monkeypatch.setattr(router_args, "AisPerfConfig", dict)

    config = parse_router_args([*ENDPOINT, *AIS, *NEW])

    assert router_args.build_ais_perf_config(config) == expected()
