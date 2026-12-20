# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decode-first disaggregation end to end: a frontend with mocker decode and
prefill workers in decode-first mode. The decode mocker admits each request
with its first output, and the prefill mocker refuses a request without that
admission, so a completed request shows the frontend routed decode first and
carried the admission to the prefill."""

import asyncio

import aiohttp
import pytest

from tests.router.e2e_harness import (
    allocate_frontend_ports,
    complete_chat,
    wait_for_model_ready,
)
from tests.router.mocker_process import launch_disagg_workers
from tests.router.router_process import KVRouterProcess
from tests.utils.constants import ROUTER_MODEL_NAME

MODEL_NAME = ROUTER_MODEL_NAME
BLOCK_SIZE = 16
REQUESTS = 5

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.integration,
    pytest.mark.router,
    pytest.mark.model(MODEL_NAME),
]


async def _serve(port: int, timeout: float = 90) -> None:
    """Waits until the frontend reports the model ready, without sending a
    completion, then sends REQUESTS completions, each of which must succeed."""
    client_timeout = aiohttp.ClientTimeout(total=30)
    async with aiohttp.ClientSession(timeout=client_timeout) as session:
        await wait_for_model_ready(session, port, MODEL_NAME, timeout)
        for _ in range(REQUESTS):
            assert await complete_chat(session, port, MODEL_NAME)


@pytest.mark.timeout(240)
def test_decode_first_routes_decode_then_its_prefill(
    request, runtime_services_dynamic_ports
):
    """The frontend routes each request to a decode-first decode first and
    gives its admission to a prefill."""
    namespace = "decode-first"
    frontend_port = allocate_frontend_ports(request, 1)[0]
    mocker_args = {
        "speedup_ratio": 10.0,
        "block_size": BLOCK_SIZE,
        "decode_first": True,
    }
    with KVRouterProcess(
        request,
        BLOCK_SIZE,
        frontend_port,
        namespace,
        "etcd",
        request_plane="nats",
    ):
        with launch_disagg_workers(
            request,
            namespace,
            "prefill_first",
            prefill_mocker_args=mocker_args,
            decode_mocker_args=mocker_args,
            num_prefill_mockers=1,
            num_decode_mockers=1,
            enable_disagg_bootstrap=False,
        ):
            asyncio.run(_serve(frontend_port))
