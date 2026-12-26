# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Request cancellation through the handler, orchestrator and tier transports."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from dynamo.runtime import Context
from dynamo.squeeze_evolve.__main__ import SqueezeEvolveHandler
from dynamo.squeeze_evolve.orchestrator import (
    SqueezeEvolveConfig,
    SqueezeEvolveOrchestrator,
    Tier,
)

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.asyncio,
]

REQUEST = {"messages": [{"role": "user", "content": "solve x"}]}


class FakeTokenizer:
    eos_token_id = 2

    def apply_chat_template(self, messages: list[dict[str, str]], **_: Any):
        return [1, 2, 3]

    def decode(self, token_ids: list[int], **_: Any) -> str:
        return "\\boxed{1}"


class FakeRouter:
    """Records each tier request; its stream sends nothing until ``release`` is set.

    Setting ``fail_first`` makes the first request report ``error`` instead.
    """

    def __init__(self, error: dict[str, Any] | None = None) -> None:
        self.error = error
        self.contexts: list[Context] = []
        self.dispatched = asyncio.Semaphore(0)
        self.release = asyncio.Event()
        self.fail_first = asyncio.Event()

    async def generate_from_request(self, request: dict[str, Any], context: Context):
        self.contexts.append(context)
        self.dispatched.release()
        return self._stream(first=len(self.contexts) == 1)

    async def _stream(self, first: bool):
        if first and not self.release.is_set():
            await self.fail_first.wait()
            yield self.error
        await self.release.wait()
        yield {"token_ids": [7], "finish_reason": "stop"}


def _handler(router: FakeRouter) -> SqueezeEvolveHandler:
    """A single-tier service: 4 generations per loop, 3 loops, 2 at a time."""
    orchestrator = SqueezeEvolveOrchestrator(
        cfg=SqueezeEvolveConfig(
            k=2,
            population=4,
            groups=4,
            loops=3,
            confidence_percentiles=[],
            seed=0,
            tier_concurrency=2,
        ),
        tiers=[Tier("dynamo.tier.generate", "model")],
    )
    for transport in orchestrator._transports:
        transport._router = router
        transport._tokenizer = FakeTokenizer()
    return SqueezeEvolveHandler("squeeze/test", orchestrator)


async def _collect(handler: SqueezeEvolveHandler, context: Context) -> list[Any]:
    return [chunk async for chunk in handler.generate(REQUEST, context=context)]


async def test_client_disconnect_stops_in_flight_and_queued_generations():
    router, context = FakeRouter(), Context()
    response = asyncio.create_task(_collect(_handler(router), context))
    for _ in range(2):
        await asyncio.wait_for(router.dispatched.acquire(), timeout=5)

    context.stop_generating()
    # Unlike wait_for, asyncio.wait does not cancel the response when it times out.
    await asyncio.wait({response}, timeout=5)
    assert response.cancelled()

    # The two in flight are stopped before their first token; the two waiting for a
    # tier slot and the two later loops are never dispatched.
    assert [tier_context.is_stopped() for tier_context in router.contexts] == [True] * 2


@pytest.mark.parametrize(
    "error",
    [
        {"status": "error", "err_msg": "tier down"},
        {"token_ids": [], "finish_reason": "error: tier down"},
        # The form the KvRouter passes on, whichever one the worker sent.
        {"token_ids": [], "finish_reason": {"error": "tier down"}},
    ],
)
async def test_failed_generation_stops_the_others(error: dict[str, Any]):
    router = FakeRouter(error)
    response = asyncio.create_task(_collect(_handler(router), Context()))
    for _ in range(2):
        await asyncio.wait_for(router.dispatched.acquire(), timeout=5)

    router.fail_first.set()
    with pytest.raises(RuntimeError, match="tier down"):
        await asyncio.wait_for(response, timeout=5)

    # The failed generation frees its tier slot, so one queued generation may start
    # before the failure reaches the others; it is stopped with them.
    assert all(tier_context.is_stopped() for tier_context in router.contexts[1:])
    assert len(router.contexts) < 4


async def test_completed_request_gives_each_generation_its_own_id():
    router, context = FakeRouter(), Context()
    router.release.set()

    chunks = await asyncio.wait_for(_collect(_handler(router), context), timeout=5)

    assert chunks[0]["choices"][0]["delta"]["content"] == "\\boxed{1}"
    assert chunks[1]["choices"][0]["finish_reason"] == "stop"
    # The KvRouter rejects concurrent requests that share an ID.
    assert len({tier_context.id() for tier_context in router.contexts}) == 4 * 3
    assert not any(tier_context.is_stopped() for tier_context in router.contexts)
