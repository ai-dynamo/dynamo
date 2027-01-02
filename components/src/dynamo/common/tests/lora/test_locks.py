# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for dynamo.common.lora.locks module."""

import asyncio
import gc
import weakref

import pytest

from dynamo.common.lora.locks import NamedLockRegistry

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


def test_same_name_returns_same_lock():
    registry = NamedLockRegistry()
    lock = registry.get("a")
    assert registry.get("a") is lock
    assert len(registry) == 1


async def test_different_names_are_independent():
    registry = NamedLockRegistry()
    lock_a = registry.get("a")
    lock_b = registry.get("b")
    assert lock_a is not lock_b

    async with lock_a:
        await asyncio.wait_for(lock_b.acquire(), timeout=1)
        lock_b.release()


def test_transient_names_are_reclaimed():
    registry = NamedLockRegistry()
    for i in range(200):
        registry.get(f"adapter-{i}")
    gc.collect()
    assert len(registry) == 0


async def test_queued_waiter_keeps_lock_alive():
    registry = NamedLockRegistry()
    order: list[str] = []
    release_first = asyncio.Event()
    release_second = asyncio.Event()
    # Weak, so the test itself does not keep a lock alive.
    held_locks: dict[str, weakref.ref[asyncio.Lock]] = {}

    async def op(label: str, gate: asyncio.Event | None = None):
        lock = registry.get("a")
        async with lock:
            held_locks[label] = weakref.ref(lock)
            order.append(f"{label}-enter")
            if gate is not None:
                await gate.wait()
            await asyncio.sleep(0)
            order.append(f"{label}-exit")

    first = asyncio.create_task(op("first", release_first))
    await asyncio.sleep(0)
    second = asyncio.create_task(op("second", release_second))
    await asyncio.sleep(0)

    # Only the holder and the queued task reference the lock now.
    gc.collect()
    assert len(registry) == 1
    held = registry.get("a")
    assert held.locked()
    del held

    release_first.set()
    await asyncio.wait_for(first, timeout=1)
    for _ in range(5):
        await asyncio.sleep(0)
    assert "second-enter" in order

    # The task that was queued holds the lock now; a new operation must find it.
    gc.collect()
    assert registry.get("a") is held_locks["second"]()
    third = asyncio.create_task(op("third"))
    for _ in range(5):
        await asyncio.sleep(0)
    assert "third-enter" not in order

    release_second.set()
    await asyncio.wait_for(asyncio.gather(second, third), timeout=1)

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
