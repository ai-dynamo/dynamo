# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-adapter lock registry shared by the Python engine handlers."""

import asyncio
import threading
import weakref


class AdapterLockRegistry:
    """Hands out one ``asyncio.Lock`` per adapter name to serialize its lifecycle operations.

    Entries are held by weak reference, so a lock is reclaimed once no task holds
    it, waits on it, or keeps a reference to it. Callers never evict entries
    themselves: a lock that is still in use stays in the registry, so every
    operation on the same adapter gets the same lock.
    """

    def __init__(self) -> None:
        self._locks: weakref.WeakValueDictionary[
            str, asyncio.Lock
        ] = weakref.WeakValueDictionary()
        self._guard = threading.Lock()

    def get(self, name: str) -> asyncio.Lock:
        """Get or create the lock for ``name``.

        Lock objects are shared per adapter name while in active use, then
        automatically reclaimed when no task still references them. This bounds
        memory for long-lived workers that churn through many distinct adapter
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
