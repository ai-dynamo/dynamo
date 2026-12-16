# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Weight-pool ownership in the vLLM first writer."""

import gc
import weakref
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from _deps import HAS_GMS, HAS_TORCH

if not HAS_GMS or not HAS_TORCH:
    pytest.skip("GMS and Torch are required", allow_module_level=True)

pytest.importorskip("vllm.model_executor")

import torch
from gpu_memory_service.client.torch import allocator
from gpu_memory_service.integrations.vllm import model_loader

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.core,
    pytest.mark.gpu_0,
]


class _Pool:
    def __init__(self, events: list):
        self._events = events

    def __del__(self):
        self._events.append("released")


def test_publication_keeps_initial_value_storage_alive(monkeypatch):
    """Readers materialize non-Parameters from their initial GMS storage."""
    storage = torch.ones(8).untyped_storage()
    alive = weakref.ref(storage)
    monkeypatch.setattr(model_loader, "_last_imported_weights_bytes", storage.nbytes())
    monkeypatch.setattr(
        model_loader,
        "_pending_gms_client",
        SimpleNamespace(total_bytes=storage.nbytes()),
    )
    monkeypatch.setattr(
        model_loader,
        "_pending_retained_gms_tensors",
        [
            model_loader._RegisteredStorage(
                storage, storage.data_ptr(), storage.nbytes()
            )
        ],
    )
    monkeypatch.setattr(model_loader, "_published_gms_tensor_owners", [])
    monkeypatch.setattr(model_loader, "publish_gms_write", lambda manager: None)
    del storage

    assert model_loader.publish_pending_gms_write()
    gc.collect()

    assert alive() is not None


def test_pool_held_by_a_reference_cycle_is_released(monkeypatch):
    events = []
    pool = _Pool(events)
    pool.cycle = pool
    manager = SimpleNamespace(tag="weights")
    state = SimpleNamespace(manager=manager, mem_pool=pool, callback_failure=None)
    del pool
    monkeypatch.setattr(allocator, "_tag_states", {"weights": state})

    allocator.release_gms_mem_pool(manager)

    assert events == ["released"]
    assert state.mem_pool is None


def test_pool_that_is_still_referenced_is_reported(monkeypatch):
    events = []
    pool = _Pool(events)
    manager = SimpleNamespace(tag="weights")
    state = SimpleNamespace(manager=manager, mem_pool=pool, callback_failure=None)
    monkeypatch.setattr(allocator, "_tag_states", {"weights": state})
    warning = Mock()
    monkeypatch.setattr(allocator.logger, "warning", warning)

    allocator.release_gms_mem_pool(manager)

    assert events == []
    warning.assert_called_once()


def test_private_peer_tables_are_scoped_to_the_writer(monkeypatch):
    """Another thread and later calls must see Torch's original behavior."""
    from concurrent.futures import ThreadPoolExecutor

    def rendezvous(group):
        return group

    symm = type("SymmetricMemory", (), {"rendezvous": staticmethod(rendezvous)})
    c10d = SimpleNamespace(_SymmetricMemory=symm)
    monkeypatch.setattr(torch._C, "_distributed_c10d", c10d, raising=False)
    pool = Mock(side_effect=AssertionError("unexpected private pool"))
    monkeypatch.setattr(torch.cuda, "MemPool", pool)
    with pytest.raises(RuntimeError, match="load failed"):
        with model_loader._private_peer_tables(torch.device("cuda", 0)):
            assert symm.rendezvous is not rendezvous
            with ThreadPoolExecutor(max_workers=1) as executor:
                assert executor.submit(symm.rendezvous, group="tp").result() == "tp"
            raise RuntimeError("load failed")
    assert symm.rendezvous is rendezvous
    pool.assert_not_called()
