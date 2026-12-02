# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression coverage for NVBug 6939247 (OPS-9112).

The ``qwen3-32b-fp8/vllm/disagg`` recipe launched its decode worker without
``--disaggregation-mode decode``. ``dynamo.vllm`` treats an omitted mode as
aggregated, so the decode pod came up Ready but never registered as a decode
worker and the frontend exposed no serving model. The fix (#16631) added the
missing flag to the recipe; these tests keep each worker's declared role
explicit and consistent with its KV transfer role.
"""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any, Optional

import pytest
import yaml

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.timeout(30),
]

REPO_ROOT = Path(__file__).resolve().parents[2]
RECIPE = REPO_ROOT / "recipes" / "qwen3-32b-fp8" / "vllm" / "disagg" / "deploy.yaml"

DISAGGREGATION_MODE_FLAG = "--disaggregation-mode"
KV_TRANSFER_CONFIG_FLAG = "--kv-transfer-config"

# Worker service name -> (disaggregation mode, NIXL kv_role) it must declare.
EXPECTED_WORKER_ROLES = {
    "prefill": ("prefill", "kv_producer"),
    "decode": ("decode", "kv_consumer"),
}


def _load_dgd() -> dict[str, Any]:
    documents = [
        document
        for document in yaml.safe_load_all(RECIPE.read_text())
        if isinstance(document, dict)
    ]
    dgds = [d for d in documents if d.get("kind") == "DynamoGraphDeployment"]
    assert len(dgds) == 1, f"{RECIPE} must contain exactly one DynamoGraphDeployment"
    return dgds[0]


def _services() -> dict[str, dict[str, Any]]:
    return _load_dgd()["spec"]["services"]


def _launch_tokens(service: dict[str, Any]) -> list[str]:
    """Tokenize the shell command that starts ``dynamo.vllm`` for a service."""
    args = service["extraPodSpec"]["mainContainer"]["args"]
    assert len(args) == 1, "expected a single shell script argument"
    # Drop shell line continuations so the script tokenizes as one command line.
    script = args[0].replace("\\\n", " ")
    return shlex.split(script)


def _flag_value(tokens: list[str], flag: str) -> Optional[str]:
    """Return the value of ``flag`` (``--flag value`` or ``--flag=value``)."""
    for index, token in enumerate(tokens):
        if token == flag:
            assert index + 1 < len(tokens), f"{flag} has no value"
            return tokens[index + 1]
        if token.startswith(f"{flag}="):
            return token.split("=", 1)[1]
    return None


def _flag_count(tokens: list[str], flag: str) -> int:
    return sum(1 for t in tokens if t == flag or t.startswith(f"{flag}="))


def test_recipe_defines_expected_disagg_services() -> None:
    services = _services()
    assert {"Frontend", *EXPECTED_WORKER_ROLES} <= set(services)
    assert _load_dgd()["spec"]["backendFramework"] == "vllm"
    assert services["prefill"]["subComponentType"] == "prefill"
    assert services["decode"]["subComponentType"] == "decode"


@pytest.mark.parametrize("worker", sorted(EXPECTED_WORKER_ROLES))
def test_worker_declares_disaggregation_mode_explicitly(worker: str) -> None:
    """NVBug 6939247: an omitted mode silently becomes an aggregated worker."""
    tokens = _launch_tokens(_services()[worker])

    assert "dynamo.vllm" in tokens
    assert _flag_count(tokens, DISAGGREGATION_MODE_FLAG) == 1, (
        f"{worker} must pass {DISAGGREGATION_MODE_FLAG} exactly once; without it "
        "dynamo.vllm defaults to aggregated and the worker never serves its "
        "disaggregated role"
    )
    expected_mode, _ = EXPECTED_WORKER_ROLES[worker]
    assert _flag_value(tokens, DISAGGREGATION_MODE_FLAG) == expected_mode


def test_decode_worker_regression_nvbug_6939247() -> None:
    """The exact flag that was missing from the decode worker."""
    tokens = _launch_tokens(_services()["decode"])
    assert _flag_value(tokens, DISAGGREGATION_MODE_FLAG) == "decode"
    assert _flag_value(tokens, DISAGGREGATION_MODE_FLAG) not in (None, "agg", "pd")


@pytest.mark.parametrize("worker", sorted(EXPECTED_WORKER_ROLES))
def test_disaggregation_mode_matches_nixl_kv_role(worker: str) -> None:
    """Prefill must be the KV producer and decode the KV consumer."""
    tokens = _launch_tokens(_services()[worker])
    expected_mode, expected_kv_role = EXPECTED_WORKER_ROLES[worker]

    # argparse keeps the last value of a repeated option, so require exactly one
    # occurrence; otherwise the config checked here could differ from the
    # effective one.
    assert (
        _flag_count(tokens, KV_TRANSFER_CONFIG_FLAG) == 1
    ), f"{worker} must pass {KV_TRANSFER_CONFIG_FLAG} exactly once"
    kv_config = _flag_value(tokens, KV_TRANSFER_CONFIG_FLAG)
    assert kv_config is not None, f"{worker} must pass {KV_TRANSFER_CONFIG_FLAG}"
    parsed = yaml.safe_load(kv_config)
    assert parsed["kv_connector"] == "NixlConnector"
    assert parsed["kv_role"] == expected_kv_role
    assert _flag_value(tokens, DISAGGREGATION_MODE_FLAG) == expected_mode


def test_prefill_and_decode_modes_are_distinct() -> None:
    services = _services()
    modes = {
        worker: _flag_value(_launch_tokens(services[worker]), DISAGGREGATION_MODE_FLAG)
        for worker in EXPECTED_WORKER_ROLES
    }
    assert modes == {"prefill": "prefill", "decode": "decode"}
    assert len(set(modes.values())) == len(modes)


def test_frontend_is_not_a_vllm_worker() -> None:
    """The frontend must not carry worker role flags."""
    frontend = _services()["Frontend"]
    assert frontend["componentType"] == "frontend"
    main = frontend["extraPodSpec"]["mainContainer"]
    assert DISAGGREGATION_MODE_FLAG not in " ".join(main.get("args", []))
