# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from _deps import HAS_GMS, HAS_TORCH

if not HAS_GMS:
    pytest.skip(
        "gpu_memory_service package is not available in this test image",
        allow_module_level=True,
    )

if not HAS_TORCH:
    pytest.skip("PyTorch is required", allow_module_level=True)

import gpu_memory_service.v1.client.mempool as mempool_module  # noqa: E402
import torch
from gpu_memory_service.v1.client.mempool import TorchMempoolMemoryClient  # noqa: E402

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.none,
]


def test_weight_and_kv_lifecycle(monkeypatch):
    client = object.__new__(TorchMempoolMemoryClient)
    client._device = 0
    client._state, client._weights_state = "RUNNING", "OPEN"
    client._weights_pool, client._kv_cache_pool = object(), object()
    client._active_domain = Mock()
    client._weights = Mock(mappings=("mapping",))
    client._kv_cache = Mock()
    monkeypatch.setattr(client, "_destroy_weights_pool", Mock())
    monkeypatch.setattr(client, "_raise_if_allocator_failed", Mock())
    regions = []

    @contextmanager
    def use_pool(domain, pool):
        client._active_domain.get.return_value = domain
        regions.append((domain, pool))
        yield

    monkeypatch.setattr(client, "_use_pool", use_pool)
    client._weights.create_mapping.return_value = 11
    client._kv_cache.create_mapping.return_value = 22
    copy_tensors = Mock()
    monkeypatch.setattr(
        mempool_module,
        "copy_non_parameter_tensors_to_default_allocator",
        copy_tensors,
    )
    monkeypatch.setattr(mempool_module, "unused_live_blocks", Mock(return_value=[]))
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    monkeypatch.setattr(torch.cuda, "empty_cache", Mock())
    monkeypatch.setattr(mempool_module.gc, "collect", Mock())

    with client.weight_region():
        assert client._malloc(10, 0, 0) == 11
    models = (object(), object(), object())
    client.publish_weights(models)
    client.suspend()
    assert client._state == "SUSPENDED"
    client.resume()
    with client.kv_cache_region():
        assert client._malloc(20, 0, 0) == 22

    assert regions == [
        (mempool_module._WEIGHTS, client._weights_pool),
        (mempool_module._KV_CACHE, client._kv_cache_pool),
    ]
    client._weights.create_mapping.assert_called_once_with(10)
    client._kv_cache.create_mapping.assert_called_once_with(20)
    copy_tensors.assert_called_once_with(models, ("mapping",))
    client._weights.commit.assert_called_once_with(
        weight_layout=mempool_module.WEIGHT_LAYOUT_REVISION
    )
    assert client._state == "RUNNING"
    assert client._weights_state == "PUBLISHED"


def test_rendezvous_in_a_gms_region_allocates_outside_gms_pools(monkeypatch):
    client = object.__new__(TorchMempoolMemoryClient)
    client._device = 0
    client._state = "RUNNING"
    client._active_domain = ContextVar("gms_v1_active_domain", default=None)
    client._unmanaged_pool, client._peer_table_pool = object(), object()
    active_pools = []

    @contextmanager
    def use_mem_pool(pool, device=None):
        # Torch refuses a pool that is already active.
        assert pool not in active_pools
        active_pools.append(pool)
        try:
            yield
        finally:
            active_pools.pop()

    monkeypatch.setattr(torch.cuda, "use_mem_pool", use_mem_pool)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    # Torch takes a rendezvous's peer tables from the innermost active pool.
    allocated_from = []
    stub = staticmethod(lambda tensor, group: allocated_from.append(active_pools[-1:]))
    symmetric_memory = type("_SymmetricMemory", (), {"rendezvous": stub})
    c10d = SimpleNamespace(_SymmetricMemory=symmetric_memory)
    monkeypatch.setattr(torch._C, "_distributed_c10d", c10d, raising=False)
    client._route_rendezvous_outside_gms()
    weights_pool = object()

    symmetric_memory.rendezvous("tensor", "group")
    with client._use_pool(mempool_module._WEIGHTS, weights_pool):
        symmetric_memory.rendezvous("tensor", "group")
        with client.unmanaged_region():
            symmetric_memory.rendezvous("tensor", "group")
        assert active_pools == [weights_pool]
    with client.unmanaged_region():
        with client._use_pool(mempool_module._KV_CACHE, weights_pool):
            symmetric_memory.rendezvous("tensor", "group")

    assert allocated_from == [[]] + [[client._peer_table_pool]] * 3


def test_publish_warns_about_blocks_no_tensor_uses(monkeypatch):
    client = object.__new__(TorchMempoolMemoryClient)
    client._weights_pool = object()
    monkeypatch.setattr(
        mempool_module,
        "unused_live_blocks",
        Mock(return_value=[(0x1000, 512), (0x1200, 512)]),
    )
    # Patch the logger itself: other tests may disable or reconfigure it.
    logger = Mock()
    monkeypatch.setattr(mempool_module, "logger", logger)

    client._warn_on_unused_weight_blocks(("model",))

    message, *args = logger.warning.call_args.args
    text = message % tuple(args)
    assert "2 live blocks (1024 bytes)" in text
    assert "(0x1000, 512)" in text
