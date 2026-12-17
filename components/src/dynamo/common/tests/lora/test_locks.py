# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for dynamo.common.lora.locks module."""

import asyncio
import gc

import pytest

from dynamo.common.lora.locks import AdapterLockRegistry

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


def test_same_name_returns_same_lock():
    registry = AdapterLockRegistry()
    lock = registry.get("a")
    assert registry.get("a") is lock
    assert len(registry) == 1


async def test_different_names_are_independent():
    registry = AdapterLockRegistry()
    lock_a = registry.get("a")
    lock_b = registry.get("b")
    assert lock_a is not lock_b

    async with lock_a:
        await asyncio.wait_for(lock_b.acquire(), timeout=1)
        lock_b.release()


def test_transient_names_are_reclaimed():
    registry = AdapterLockRegistry()
    for i in range(200):
        registry.get(f"adapter-{i}")
    gc.collect()
    assert len(registry) == 0


async def test_queued_waiter_keeps_lock_alive():
    registry = AdapterLockRegistry()
    order: list[str] = []
    release_first = asyncio.Event()

    async def op(label: str, gate: asyncio.Event | None = None):
        async with registry.get("a"):
            order.append(f"{label}-enter")
            if gate is not None:
                await gate.wait()
            await asyncio.sleep(0)
            order.append(f"{label}-exit")

    first = asyncio.create_task(op("first", release_first))
    await asyncio.sleep(0)
    second = asyncio.create_task(op("second"))
    await asyncio.sleep(0)

    # Only the holder and the queued task reference the lock now.
    gc.collect()
    assert len(registry) == 1
    held = registry.get("a")
    assert held.locked()
    del held

    release_first.set()
    await first
    # The queued task holds the lock; a new operation must still find it.
    third = asyncio.create_task(op("third"))
    await asyncio.gather(second, third)

    assert order == [
        "first-enter",
        "first-exit",
        "second-enter",
        "second-exit",
        "third-enter",
        "third-exit",
    ]
    gc.collect()
    assert len(registry) == 0
