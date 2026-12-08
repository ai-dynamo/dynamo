# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import threading
from datetime import timedelta
from types import SimpleNamespace

import pytest

from dynamo.vllm.headless import _watch_leader, notify_headless_followers

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.core,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.timeout(30),
]


def test_leader_releases_current_headless_worker():
    from torch.distributed import TCPStore

    store = TCPStore(
        "127.0.0.1", 0, None, True, timedelta(seconds=5), wait_for_workers=False
    )
    args = SimpleNamespace(
        master_addr="127.0.0.1", master_port=store.port, nnodes=2, node_rank=1
    )
    key = "dynamo/headless/follower/1"
    store.set(key, key + "/previous")
    store.set(key + "/previous", "drained")

    stopped = threading.Event()
    registered = threading.Event()
    drained = threading.Event()
    watcher = threading.Thread(
        target=_watch_leader, args=(args, stopped, registered, drained, 5), daemon=True
    )
    watcher.start()
    try:
        assert registered.wait(5)
        assert not drained.is_set()
        notify_headless_followers(args)
        assert drained.is_set()
        watcher.join(timeout=5)
        assert not watcher.is_alive()
    finally:
        stopped.set()
