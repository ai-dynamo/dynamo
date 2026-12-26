# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The rollout-pool stand-in worker answers RL admin calls as a vLLM worker does.

tests/rl/rollout_pool_worker.py stands in for a Python vLLM worker in CPU tests.
These tests send the same admin calls to the stand-in and to the vLLM handler,
whose engine is mocked, and compare the answers. They cover what the stand-in
models; its docstring lists what it does not.
"""

import asyncio
import copy
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import dynamo.vllm.handlers as handlers
import dynamo.vllm.worker_factory as worker_factory
from tests.rl.rollout_pool_worker import RolloutWorker

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.gpu_0,
    pytest.mark.core,
]


def _checkpoint(directory, token_offset: int) -> str:
    directory.mkdir()
    (directory / "weights.json").write_text(json.dumps({"token_offset": token_offset}))
    return str(directory)


def _vllm_handler() -> handlers.DecodeWorkerHandler:
    """A vLLM handler with only the state its RL routes read, on a mocked engine."""
    handler = handlers.DecodeWorkerHandler.__new__(handlers.DecodeWorkerHandler)
    handler._pause_lock = asyncio.Lock()
    handler._paused = False
    handler._lora_state = handlers.LoRAState()
    handler._weight_version = handlers._WEIGHT_VERSION_UNDECLARED
    handler.engine_client = MagicMock()
    for method in (
        "check_health",
        "pause_generation",
        "resume_generation",
        "reset_prefix_cache",
        "collective_rpc",
        "abort",
    ):
        setattr(handler.engine_client, method, AsyncMock())
    return handler


def test_stand_in_registers_the_rl_routes_of_a_vllm_worker_without_lora(tmp_path):
    with patch.object(worker_factory, "register_rl_routes") as register_rl_routes:
        with patch.object(worker_factory, "register_model_taint_route"):
            worker_factory.WorkerFactory.register_engine_routes(
                MagicMock(), MagicMock(), MagicMock(), MagicMock()
            )
    vllm_routes = register_rl_routes.call_args.args[2]
    stand_in = RolloutWorker(_checkpoint(tmp_path / "v1", 1000), token_delay=0)

    assert sorted(stand_in.routes()) == sorted(vllm_routes)


async def test_stand_in_answers_every_route_as_the_vllm_handler_does(tmp_path):
    stand_in = RolloutWorker(_checkpoint(tmp_path / "v1", 1000), token_delay=0)
    vllm = _vllm_handler()
    v2 = _checkpoint(tmp_path / "v2", 2000)
    calls = [
        # Every route checks its body first.
        *((route, []) for route in sorted(stand_in.routes())),
        ("liveness_probe", None),
        ("get_weight_version", {}),
        ("set_weight_version", {}),
        ("abort_request", {}),
        ("update_weights_from_tensor", {}),
        ("flush_cache", {}),
        ("update_weights_from_disk", {"model_path": v2, "weight_version": "v2"}),
        ("pause_generation", {"mode": "bogus"}),
        ("pause_generation", {"mode": "wait", "clear_cache": True}),
        ("update_weights_from_disk", {}),
        ("update_weights_from_disk", {"model_path": v2}),
        ("get_weight_version", {}),
        ("update_weights_from_disk", {"model_path": v2, "weight_version": "v2"}),
        ("get_weight_version", None),
        ("set_weight_version", {"weight_version": "v3"}),
        ("get_weight_version", {}),
        ("pause_generation", {"mode": "abort"}),
        ("pause_generation", {}),
        ("resume_generation", {}),
        ("update_weights_from_disk", {"model_path": v2}),
        ("resume_generation", None),
    ]

    for route, body in calls:
        expected = await getattr(vllm, route)(copy.deepcopy(body))
        answer = await stand_in.routes()[route](copy.deepcopy(body))
        assert answer == expected, (route, body)
