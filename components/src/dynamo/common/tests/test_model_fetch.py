# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for model source selection and snapshot prefetch."""

import asyncio
import multiprocessing
from multiprocessing.connection import Connection

import pytest

from dynamo.common import model_fetch

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("ngc://nvstaging/nim/nemotron-3-ultra:hf-rl-052726-nvfp4-e9744cc", True),
        ("Qwen/Qwen3-0.6B", False),
        ("/data/llms/Qwen3-0.6B", False),
    ],
)
def test_needs_local_model_path(model: str, expected: bool) -> None:
    assert model_fetch.needs_local_model_path(model) is expected


def _send_fetch_result(name: str, ignore_weights: bool, conn: Connection) -> None:
    """Stand in for the download while exercising the real spawn and pipe."""
    if name == "large-error":
        conn.send(("error", "x" * (1024 * 1024) + "end of diagnostic"))
        raise SystemExit(1)
    if name == "no-result":
        raise SystemExit(7)
    if name == "empty-success":
        return
    conn.send(("ok", "/cache/config" if ignore_weights else "/cache/model"))


@pytest.fixture
def stub_fetch_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(model_fetch, "_fetch_model_process_main", _send_fetch_result)


@pytest.mark.asyncio
@pytest.mark.usefixtures("stub_fetch_worker")
async def test_fetch_receives_result_before_worker_exits() -> None:
    # A message larger than the pipe buffer cannot be sent until the parent reads.
    with pytest.raises(RuntimeError, match="exit code 1: x+end of diagnostic"):
        await asyncio.wait_for(model_fetch.fetch_model_in_subprocess("large-error"), 10)


@pytest.mark.asyncio
@pytest.mark.usefixtures("stub_fetch_worker")
@pytest.mark.parametrize(
    ("name", "message"),
    [("no-result", "exit code 7"), ("empty-success", "returned no result")],
)
async def test_fetch_worker_exits_without_result(name: str, message: str) -> None:
    with pytest.raises(RuntimeError, match=message):
        await asyncio.wait_for(model_fetch.fetch_model_in_subprocess(name), 10)


@pytest.mark.asyncio
@pytest.mark.usefixtures("stub_fetch_worker")
async def test_fetch_returns_local_path() -> None:
    path = await asyncio.wait_for(
        model_fetch.fetch_model_in_subprocess("model", ignore_weights=True), 10
    )
    assert path == "/cache/config"


@pytest.mark.asyncio
@pytest.mark.usefixtures("stub_fetch_worker")
async def test_cancelling_fetch_reaps_worker() -> None:
    task = asyncio.create_task(model_fetch.fetch_model_in_subprocess("large-error"))
    # Schedule cancellation after the coroutine starts the worker and yields.
    asyncio.get_running_loop().call_soon(task.cancel)
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not any(
        child.name == "dynamo-model-fetch"
        for child in multiprocessing.active_children()
    )
