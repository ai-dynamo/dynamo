# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse

import pytest

from dynamo.frontend.frontend_args import FrontendArgGroup, FrontendConfig
from dynamo.llm import EngineType, EntrypointArgs

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]


@pytest.fixture(autouse=True)
def clear_direct_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "DYN_DIRECT",
        "DYN_DIRECT_BACKEND",
        "DYN_ENGINE_URLS",
        "DYN_ENGINE_SELECTOR",
        "DYN_ENGINE_PORT",
        "DYN_INTERACTIVE",
        "DYN_KSERVE_GRPC_SERVER",
        "DYN_MODEL_NAME",
        "DYN_ROUTER_MODE",
        "DYN_ROUTER_LOAD_AWARE",
        "DYN_ROUTER_POLICY_CONFIG",
    ):
        monkeypatch.delenv(name, raising=False)


def parse_frontend_config(argv: list[str]) -> FrontendConfig:
    parser = argparse.ArgumentParser()
    FrontendArgGroup().add_arguments(parser)
    config = FrontendConfig.from_cli_args(parser.parse_args(argv))
    config.validate()
    return config


def test_direct_mode_uses_in_process_discovery() -> None:
    config = parse_frontend_config(
        ["--direct", "--engine-url", "http://a:30001", "--discovery-backend", "etcd"]
    )
    assert config.discovery_backend == "mem"


def test_engine_urls_on_the_command_line_replace_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DYN_DIRECT", "true")
    monkeypatch.setenv("DYN_ENGINE_URLS", "http://a:30001 http://b:30001")
    assert parse_frontend_config([]).engine_urls == [
        "http://a:30001",
        "http://b:30001",
    ]
    assert parse_frontend_config(
        ["--engine-url", "http://c:30001", "--engine-url", "http://d:30001"]
    ).engine_urls == ["http://c:30001", "http://d:30001"]


def test_direct_mode_needs_an_engine() -> None:
    with pytest.raises(ValueError, match="--direct requires at least one --engine-url"):
        parse_frontend_config(["--direct"])


@pytest.mark.parametrize("mode", ["-i", "--kserve-grpc-server"])
def test_direct_mode_is_http_only(mode: str) -> None:
    with pytest.raises(ValueError, match="--direct is only supported by the HTTP"):
        parse_frontend_config([mode, "--direct", "--engine-url", "http://a:30001"])


def test_engine_urls_require_direct_mode() -> None:
    with pytest.raises(ValueError, match="--engine-url requires --direct"):
        parse_frontend_config(["--engine-url", "http://a:30001"])


@pytest.mark.parametrize("flag", ["--serve-indexer", "--use-remote-indexer"])
def test_direct_mode_has_no_shared_indexer(flag: str) -> None:
    with pytest.raises(ValueError, match=f"--direct cannot be combined with {flag}"):
        parse_frontend_config(
            ["--direct", "--engine-url", "http://a:30001", "--router-mode", "kv", flag]
        )


def test_direct_backend_is_not_checked_by_the_parser() -> None:
    # The linked engine plugins are checked when the frontend starts, not here.
    config = parse_frontend_config(
        ["--direct", "--engine-url", "http://a:30001", "--direct-backend", "toy"]
    )
    assert config.direct_backend == "toy"


def test_an_unknown_direct_backend_fails_when_the_entrypoint_args_are_built() -> None:
    # The frontend builds these before make_engine, so a mistyped engine type fails
    # before any model is fetched.
    urls = ["http://a:30001"]
    with pytest.raises(
        ValueError,
        match=r'--direct-backend: unknown engine type "toy"; available: .*sglang',
    ):
        EntrypointArgs(EngineType.Dynamic, direct_backend="toy", engine_urls=urls)
    EntrypointArgs(EngineType.Dynamic, direct_backend="sglang", engine_urls=urls)
    EntrypointArgs(
        EngineType.Dynamic,
        direct_backend="policy-scheduler",
        engine_urls=["grpc://a:50051"],
    )


@pytest.mark.parametrize(
    ("router_mode", "expected"),
    [
        ([], "round-robin"),
        (["--router-mode", "random"], "random"),
        (["--router-mode", "least-loaded"], "least-loaded"),
    ],
)
def test_policy_scheduler_accepts_supported_router_modes(
    router_mode: list[str], expected: str
) -> None:
    config = parse_frontend_config(
        [
            "--direct",
            "--direct-backend",
            "policy-scheduler",
            "--engine-url",
            "grpc://a:50051",
            *router_mode,
        ]
    )
    assert config.direct_backend == "policy-scheduler"
    assert config.router_mode == expected


def test_policy_scheduler_rejects_other_router_modes() -> None:
    with pytest.raises(
        ValueError,
        match="policy-scheduler supports --router-mode round-robin, random, or least-loaded",
    ):
        parse_frontend_config(
            [
                "--direct",
                "--direct-backend",
                "policy-scheduler",
                "--engine-url",
                "grpc://a:50051",
                "--router-mode",
                "kv",
            ]
        )


def test_policy_scheduler_rejects_a_model_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Each replica is served under the name its scheduler reports, so the flag would be
    # ignored. Refusing it tells the operator.
    policy_scheduler = [
        "--direct",
        "--direct-backend",
        "policy-scheduler",
        "--engine-url",
        "grpc://a:50051",
    ]
    rejected = (
        "policy-scheduler serves each replica under the model name its scheduler "
        r"reports, so it cannot be combined with --model-name \(or DYN_MODEL_NAME\)"
    )
    with pytest.raises(ValueError, match=rejected):
        parse_frontend_config([*policy_scheduler, "--model-name", "robot-policy"])
    # The variable fills the same setting, so the message names it for an operator who
    # passed no flag.
    monkeypatch.setenv("DYN_MODEL_NAME", "robot-policy")
    with pytest.raises(ValueError, match=rejected):
        parse_frontend_config(policy_scheduler)
    monkeypatch.delenv("DYN_MODEL_NAME")
    # Other direct backends keep accepting it.
    parse_frontend_config(
        ["--direct", "--engine-url", "http://a:30001", "--model-name", "qwen"]
    )


def test_direct_pod_selector() -> None:
    config = parse_frontend_config(
        ["--direct", "--engine-selector", "pool=qwen", "--engine-port", "30001"]
    )
    assert (config.engine_selector, config.engine_port) == ("pool=qwen", 30001)
    assert config.discovery_backend == "mem"


@pytest.mark.parametrize(
    "args",
    [
        ["--engine-selector", "pool=qwen", "--engine-port", "30001"],
        ["--direct", "--engine-selector", "pool=qwen"],
        ["--direct", "--engine-port", "30001"],
        ["--direct", "--engine-selector", " ", "--engine-port", "30001"],
        ["--direct", "--engine-selector", "pool=qwen", "--engine-port", "65536"],
        [
            "--direct",
            "--engine-selector",
            "pool=qwen",
            "--engine-port",
            "30001",
            "--engine-url",
            "a:1",
        ],
    ],
)
def test_invalid_pod_discovery(args: list[str]) -> None:
    with pytest.raises(ValueError, match="--engine-"):
        parse_frontend_config(args)
