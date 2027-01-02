# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pause modes of the CPU stand-in worker in rollout_pool_worker.py.

test_rollout_pools.py refits under a "wait" pause through real frontends. These
tests run the stand-in in the test's event loop instead, so they can act
between two tokens of a request and cover all three modes. The workers have no
token delay: each token still yields to the event loop once, so the tests
take turns with them without waiting on the clock.
"""

import asyncio
import json
import re

import pytest

from tests.rl.rollout_pool_worker import PAUSED_REJECTION, RolloutWorker

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.core,
]

# Token offset of each checkpoint.
V1, V2 = 1000, 2000
# A request long enough to be running when a test pauses the worker.
LONG = 20


@pytest.fixture
def checkpoints(tmp_path) -> dict[str, str]:
    paths = {}
    for version, offset in (("v1", V1), ("v2", V2)):
        directory = tmp_path / version
        directory.mkdir()
        (directory / "weights.json").write_text(json.dumps({"token_offset": offset}))
        paths[version] = str(directory)
    return paths


async def _collect(worker: RolloutWorker, max_tokens: int, n: int = 1) -> list[dict]:
    request = {
        "sampling_options": {"n": n},
        "stop_conditions": {"max_tokens": max_tokens},
    }
    return [chunk async for chunk in worker.generate(request)]


def _tokens(chunks: list[dict], index: int = 0) -> list[int]:
    return [
        token
        for chunk in chunks
        if chunk["index"] == index
        for token in chunk["token_ids"]
    ]


async def _until(predicate) -> None:
    """Let the other tasks run until predicate holds."""
    async with asyncio.timeout(5):
        while not predicate():
            await asyncio.sleep(0)


def _rejected():
    return pytest.raises(RuntimeError, match=re.escape(PAUSED_REJECTION))


async def _refit(worker: RolloutWorker, checkpoint: str) -> None:
    update = {"model_path": checkpoint, "weight_version": "v2"}
    assert (await worker.update_weights_from_disk(update))["status"] == "ok"
    assert (await worker.resume_generation({}))["status"] == "ok"


async def test_keep_pause_holds_requests_and_a_refit_reaches_their_next_tokens(
    checkpoints,
):
    worker = RolloutWorker(checkpoints["v1"], 0)
    running = asyncio.create_task(_collect(worker, LONG))
    await _until(lambda: worker.generated)

    assert await worker.pause_generation({}) == {
        "status": "ok",
        "message": "Engine paused",
        "mode": "keep",
        "clear_cache": False,
    }
    held = asyncio.create_task(_collect(worker, 3))
    # Both requests stop before their next token: nothing is rejected.
    await _until(lambda: worker.waiting == 2)
    made_on_v1 = worker.generated
    assert 0 < made_on_v1 < LONG
    await _refit(worker, checkpoints["v2"])

    # A refit under "keep" switches weights in the middle of a sample.
    assert _tokens(await running) == [V1 + p for p in range(made_on_v1)] + [
        V2 + p for p in range(made_on_v1, LONG)
    ]
    assert _tokens(await held) == [V2, V2 + 1, V2 + 2]


async def test_wait_pause_rejects_new_requests_and_returns_after_the_drain(
    checkpoints,
):
    worker = RolloutWorker(checkpoints["v1"], 0)
    running = asyncio.create_task(_collect(worker, LONG))
    await _until(lambda: worker.generated)

    pause = asyncio.create_task(worker.pause_generation({"mode": "wait"}))
    await _until(lambda: worker.rejecting)
    # Draining: the pause has not returned, and a new request fails at once.
    assert not pause.done() and not worker.paused
    with _rejected():
        await _collect(worker, 1)
    assert (await pause)["mode"] == "wait"
    # The pause returned after the running request ended, on the old weights.
    assert running.done()
    assert _tokens(running.result()) == [V1 + p for p in range(LONG)]
    with _rejected():
        await _collect(worker, 1)

    await _refit(worker, checkpoints["v2"])
    assert _tokens(await _collect(worker, 2)) == [V2, V2 + 1]


async def test_abort_pause_cancels_running_requests_and_rejects_new_ones(
    checkpoints,
):
    worker = RolloutWorker(checkpoints["v1"], 0)
    running = asyncio.create_task(_collect(worker, LONG, n=2))
    await _until(lambda: worker.generated)

    assert (await worker.pause_generation({"mode": "abort"}))["mode"] == "abort"
    assert running.done()
    chunks = running.result()
    made = worker.generated
    assert 0 < made < LONG
    for index in (0, 1):
        assert _tokens(chunks, index) == [V1 + p for p in range(made)]
    # Each choice ends with vLLM's abort, as the vLLM worker reports it.
    assert chunks[-2:] == [
        {"index": 0, "token_ids": [], "finish_reason": "cancelled"},
        {"index": 1, "token_ids": [], "finish_reason": "cancelled"},
    ]
    with _rejected():
        await _collect(worker, 1)

    await _refit(worker, checkpoints["v2"])
    assert _tokens(await _collect(worker, 2)) == [V2, V2 + 1]


async def test_each_choice_gets_its_own_index(checkpoints):
    worker = RolloutWorker(checkpoints["v1"], 0)

    assert await _collect(worker, 2, n=3) == [
        {"index": 0, "token_ids": [V1]},
        {"index": 1, "token_ids": [V1]},
        {"index": 2, "token_ids": [V1]},
        {"index": 0, "token_ids": [V1 + 1], "finish_reason": "length"},
        {"index": 1, "token_ids": [V1 + 1], "finish_reason": "length"},
        {"index": 2, "token_ids": [V1 + 1], "finish_reason": "length"},
    ]


async def test_a_failed_load_keeps_the_weights_the_version_and_the_pause(
    checkpoints, tmp_path
):
    worker = RolloutWorker(checkpoints["v1"], 0)
    await worker.set_weight_version({"weight_version": "v1"})
    await worker.pause_generation({"mode": "wait"})

    missing = {"model_path": str(tmp_path / "missing"), "weight_version": "v2"}
    assert (await worker.update_weights_from_disk(missing))["status"] == "error"
    assert worker.paused
    assert await worker.get_weight_version({}) == {
        "status": "ok",
        "version": "v1",
        "version_declared": True,
    }
    await worker.resume_generation({})
    assert _tokens(await _collect(worker, 2)) == [V1, V1 + 1]
