# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-name lock registry shared by the LoRA engine handlers and the ThunderAgent router."""

import asyncio
import threading
import weakref


class NamedLockRegistry:
    """Hands out one ``asyncio.Lock`` per name, such as a LoRA adapter or a program ID.

    Entries are held by weak reference, so a lock is reclaimed once no task holds
    it, waits on it, or keeps a reference to it. Callers never evict entries
    themselves: a lock that is still in use stays in the registry, so every
    operation on the same name gets the same lock.
    """

    def __init__(self) -> None:
        self._locks: weakref.WeakValueDictionary[
            str, asyncio.Lock
        ] = weakref.WeakValueDictionary()
        self._guard = threading.Lock()

    def get(self, name: str) -> asyncio.Lock:
        """Get or create the lock for ``name``.

        Lock objects are shared per name while in active use, then
        automatically reclaimed when no task still references them. This bounds
        memory for long-lived processes that churn through many distinct
        names, while preserving per-name serialization for concurrent operations.
        """
        with self._guard:
            lock = self._locks.get(name)
            if lock is None:
                lock = asyncio.Lock()
                self._locks[name] = lock
            return lock

    def __len__(self) -> int:
        return len(self._locks)
