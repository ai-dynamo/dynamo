# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager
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
from gpu_memory_service.common.locks import (  # noqa: E402
    GrantedLockType,
    RequestedLockType,
)
from gpu_memory_service.v1 import refill  # noqa: E402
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
    client._refill = client._server = client._donor = None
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
    client._weights.commit.assert_called_once_with()
    assert client._state == "RUNNING"
    assert client._weights_state == "PUBLISHED"


def _refilling_client(monkeypatch, *, granted=GrantedLockType.RW):
    """A suspended-and-resumable client whose rank owns its server."""
    client = object.__new__(TorchMempoolMemoryClient)
    client._device = 0
    client._state, client._weights_state = "RUNNING", "PUBLISHED"
    client._refill = refill.RefillConfig("weights@rev/tp2", 1.0, 25555)
    calls = Mock()
    client._server, client._donor = calls.server, calls.donor
    client._weights, client._kv_cache = calls.weights, calls.kv_cache
    client._weights.mappings = ("mapping",)
    client._weights.lock_type = granted
    client._weight_spans = {0x1000: (64, "model.weight")}
    client._weight_sums = {}
    monkeypatch.setattr(client, "_raise_if_allocator_failed", Mock())
    monkeypatch.setattr(torch.cuda, "empty_cache", calls.empty_cache)
    monkeypatch.setattr(mempool_module.gc, "collect", Mock())
    sums = iter([{0x1000: 7}, {0x1000: 7}])
    calls.region_checksums.side_effect = lambda regions, device: next(sums)
    monkeypatch.setattr(refill, "region_checksums", calls.region_checksums)
    monkeypatch.setattr(refill, "fill_from_peer", calls.fill)
    return client, calls


def _names(calls):
    return [name for name, _, _ in calls.mock_calls]


def test_weight_free_suspend_and_refill(monkeypatch):
    """Suspend stops serving and the server, and releases the checksum's
    temporaries before the checkpoint; resume fills, checks, then commits."""
    client, calls = _refilling_client(monkeypatch)
    client.suspend()
    assert _names(calls) == [
        "empty_cache",
        "donor.stop",
        "region_checksums",
        "empty_cache",
        "weights.unmap_all_vas",
        "weights.disconnect",
        "kv_cache.unmap_all_vas",
        "kv_cache.disconnect",
        "server.stop",
    ]
    assert client._weight_sums == {0x1000: 7}
    calls.region_checksums.assert_called_once_with(client._weight_spans, 0)
    calls.reset_mock()
    client.resume()
    assert _names(calls) == [
        "server.start",
        "kv_cache.connect",
        "kv_cache.reallocate_all_handles",
        "kv_cache.remap_all_vas",
        "weights.connect",
        "weights.reallocate_all_handles",
        "weights.remap_all_vas",
        "fill",
        "region_checksums",
        "weights.commit",
        "donor.start",
    ]
    calls.weights.connect.assert_called_once_with(RequestedLockType.RW_OR_RO)
    calls.fill.assert_called_once_with(("mapping",), 0, client._refill)
    assert client._state == "RUNNING"


@pytest.mark.parametrize("failure", ["interrupted", "mismatch", "no_peer"])
def test_partial_or_wrong_refill_never_commits(monkeypatch, failure):
    """A worker cannot wake on a partly filled, differing or unfilled domain."""
    client, calls = _refilling_client(monkeypatch)
    client.suspend()
    if failure == "interrupted":
        calls.fill.side_effect = RuntimeError("NIXL transfer failed after 3 of 9")
    elif failure == "no_peer":
        calls.fill.side_effect = refill.NoPeerError("no peer")
    else:
        sums = iter([{0x1000: 8}])
        monkeypatch.setattr(
            refill, "region_checksums", lambda regions, device: next(sums)
        )
    monkeypatch.setattr(
        mempool_module.common_utils, "fail", Mock(side_effect=SystemExit(1))
    )
    with pytest.raises(SystemExit):
        client.resume()
    calls.weights.commit.assert_not_called()
    calls.donor.start.assert_not_called()
    assert client._state == "RESUMING"


def test_weights_without_a_peer_wait_for_the_reload(monkeypatch):
    """With no peer, the weights stay uncommitted until reloaded and checked."""
    client, calls = _refilling_client(monkeypatch)
    client.suspend()
    calls.reset_mock()
    calls.fill.side_effect = refill.NoPeerError("no peer")
    client.reload_without_peer = True
    client.resume()
    assert client._state == "RUNNING" and client.weights_pending
    calls.weights.commit.assert_not_called()
    calls.donor.start.assert_not_called()
    client.commit_reloaded_weights()
    assert _names(calls)[-2:] == ["weights.commit", "donor.start"]
    assert not client.weights_pending


def test_reloaded_weights_that_differ_never_commit(monkeypatch):
    client, calls = _refilling_client(monkeypatch)
    client.suspend()
    calls.fill.side_effect = refill.NoPeerError("no peer")
    client.reload_without_peer = True
    client.resume()
    monkeypatch.setattr(refill, "region_checksums", lambda regions, device: {0x1000: 8})
    monkeypatch.setattr(
        mempool_module.common_utils, "fail", Mock(side_effect=SystemExit(1))
    )
    with pytest.raises(SystemExit):
        client.commit_reloaded_weights()
    calls.weights.commit.assert_not_called()
    calls.donor.start.assert_not_called()


def test_committed_weights_are_remapped_without_refill(monkeypatch):
    client, calls = _refilling_client(monkeypatch, granted=GrantedLockType.RO)
    client.suspend()
    calls.reset_mock()
    client.resume()
    calls.fill.assert_not_called()
    calls.weights.commit.assert_not_called()
    calls.weights.remap_all_vas.assert_called_once_with()
