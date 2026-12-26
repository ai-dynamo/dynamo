# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Torch integration coverage for GMS-backed tensors and modules.

This module exercises tensor remap after unmap/remap cycles and module
materialization from committed GMS-backed weights.
"""

from __future__ import annotations

import asyncio
import gc
import os
import threading
import time
from typing import cast

import pytest
from _deps import HAS_GMS, HAS_GPU, HAS_TORCH, HAS_XPU

if not HAS_GMS:
    pytest.skip(
        "gpu_memory_service package is not available in this test image",
        allow_module_level=True,
    )

if not HAS_TORCH:
    pytest.skip("torch is required", allow_module_level=True)

if not HAS_GPU:
    pytest.skip(
        "CUDA or XPU GPU is required for torch GMS integration tests",
        allow_module_level=True,
    )

import torch

# Device-agnostic helper: prefer XPU when available, fall back to CUDA.
if HAS_XPU:
    _DEVICE = "xpu"

    def _synchronize():
        torch.xpu.synchronize()

else:
    _DEVICE = "cuda"

    def _synchronize():
        torch.cuda.synchronize()


from gpu_memory_service.client.memory_manager import GMSClientMemoryManager
from gpu_memory_service.client.torch import allocator as gms_allocator
from gpu_memory_service.client.torch.extensions import _allocator_ext
from gpu_memory_service.client.torch.module import (
    materialize_module_from_gms,
    register_module_tensors,
)
from gpu_memory_service.client.torch.tensor import _tensor_from_pointer
from gpu_memory_service.common import utils as common_utils
from gpu_memory_service.common.locks import RequestedLockType
from gpu_memory_service.common.vmm import _reset_vmm_singleton
from gpu_memory_service.integrations.common import patches as common_patches
from gpu_memory_service.integrations.common.utils import publish_gms_write, torch_device
from gpu_memory_service.integrations.vllm import model_loader
from gpu_memory_service.server.rpc import GMSRPCServer

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.integration,
    pytest.mark.none,
    pytest.mark.gpu_1,
    pytest.mark.xpu_1,
]

_SERVER_START_TIMEOUT_SECONDS = 5.0
_SERVER_STOP_TIMEOUT_SECONDS = 15.0  # XPU: SYCL synchronize may take longer
_POLL_INTERVAL_SECONDS = 0.01


class _TinyModule(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(8, 4, bias=False, device=_DEVICE)
        self.register_buffer(
            "scale",
            torch.linspace(0.5, 2.0, steps=4, device=_DEVICE, dtype=torch.float32),
        )
        self.extra = torch.arange(1, 5, device=_DEVICE, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.linear(x)
        y = y + self.scale
        y = y * self.extra
        return torch.relu(y)


@pytest.fixture
def running_gms(tmp_path):
    socket_path = str(tmp_path / "gms.sock")
    server = GMSRPCServer(socket_path, device=0)
    loop: asyncio.AbstractEventLoop | None = None
    task: asyncio.Task[None] | None = None
    thread_error: BaseException | None = None

    def run() -> None:
        nonlocal loop, task, thread_error
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        task = loop.create_task(server.serve())
        try:
            loop.run_until_complete(task)
        except asyncio.CancelledError:
            pass
        except BaseException as exc:
            thread_error = exc
        finally:
            pending = [
                pending_task
                for pending_task in asyncio.all_tasks(loop)
                if not pending_task.done()
            ]
            for pending_task in pending:
                pending_task.cancel()
            if pending:
                loop.run_until_complete(
                    asyncio.gather(*pending, return_exceptions=True)
                )
            loop.close()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()

    deadline = time.monotonic() + _SERVER_START_TIMEOUT_SECONDS
    while True:
        if thread_error is not None:
            raise thread_error
        if server._server is not None and os.path.exists(socket_path):
            break
        if time.monotonic() > deadline:
            raise TimeoutError(f"GMS socket did not appear at {socket_path}")
        time.sleep(_POLL_INTERVAL_SECONDS)

    try:
        yield socket_path
    finally:
        if loop is not None:

            def cancel() -> None:
                if server._server is not None:
                    server._server.close()
                if task is not None:
                    task.cancel()

            loop.call_soon_threadsafe(cancel)
        thread.join(timeout=_SERVER_STOP_TIMEOUT_SECONDS)
        if thread.is_alive():
            raise RuntimeError(f"GMS server thread failed to stop for {socket_path}")
        if thread_error is not None:
            raise thread_error
        if os.path.exists(socket_path):
            os.unlink(socket_path)
        _reset_vmm_singleton()
        # Drain delayed callbacks before another test can reuse a released VA.
        gc.collect()
        torch.accelerator.empty_cache()


def _make_gms_tensor(
    manager: GMSClientMemoryManager,
    tensor: torch.Tensor,
    *,
    tag: str,
) -> tuple[str, torch.Tensor]:
    storage_bytes = tensor.untyped_storage().nbytes()
    va = manager.create_mapping(size=storage_bytes, tag=tag)
    allocation_id = manager.mappings[va].allocation_id
    gms_tensor = _tensor_from_pointer(
        va,
        list(tensor.shape),
        list(tensor.stride()),
        tensor.dtype,
        tensor.device.index or 0,
    )
    gms_tensor.copy_(tensor)
    return allocation_id, gms_tensor


def _assert_exact_tensor_equal(expected: torch.Tensor, actual: torch.Tensor) -> None:
    torch.testing.assert_close(expected, actual, rtol=0, atol=0)


def test_gms_tensor_matches_plain_torch_ops(running_gms):
    socket_path = running_gms
    baseline = torch.arange(64, device=_DEVICE, dtype=torch.float32).reshape(8, 8)
    rhs = torch.arange(32, device=_DEVICE, dtype=torch.float32).reshape(8, 4)

    writer = GMSClientMemoryManager(socket_path, device=0)
    writer.connect(RequestedLockType.RW)
    allocation_id, writer_tensor = _make_gms_tensor(writer, baseline, tag="weights")
    assert writer.commit()
    del writer_tensor
    writer.close()

    reader = GMSClientMemoryManager(socket_path, device=0)
    reader.connect(RequestedLockType.RO)
    va = reader.create_mapping(allocation_id=allocation_id)
    gms_tensor = _tensor_from_pointer(
        va,
        list(baseline.shape),
        list(baseline.stride()),
        baseline.dtype,
        0,
    )

    _assert_exact_tensor_equal(
        torch.relu((baseline + 3.0) @ rhs), torch.relu((gms_tensor + 3.0) @ rhs)
    )
    _assert_exact_tensor_equal(
        baseline.transpose(0, 1).contiguous(), gms_tensor.transpose(0, 1).contiguous()
    )
    _assert_exact_tensor_equal(
        baseline[:, 2:6].sum(dim=1), gms_tensor[:, 2:6].sum(dim=1)
    )
    _assert_exact_tensor_equal(
        (baseline * 2.0 - 5.0).square(), (gms_tensor * 2.0 - 5.0).square()
    )

    reader.close()


def test_finalize_gms_write_prunes_unreferenced_allocations(running_gms):
    from gpu_memory_service.integrations.common.utils import finalize_gms_write

    socket_path = running_gms
    torch.manual_seed(11)
    baseline = _TinyModule().to(_DEVICE)
    gms_model = _TinyModule().to(_DEVICE)
    gms_model.load_state_dict(baseline.state_dict())
    inputs = torch.randn(3, 8, device=_DEVICE, dtype=torch.float32)
    expected = baseline(inputs).detach().clone()

    writer = GMSClientMemoryManager(socket_path, device=0)
    writer.connect(RequestedLockType.RW)

    baseline_weight = cast(torch.Tensor, baseline.linear.weight)
    baseline_scale = cast(torch.Tensor, baseline.scale)
    baseline_extra = cast(torch.Tensor, baseline.extra)

    _, gms_weight = _make_gms_tensor(writer, baseline_weight, tag="weights")
    gms_model.linear.weight = torch.nn.Parameter(
        gms_weight, requires_grad=baseline_weight.requires_grad
    )
    _, gms_scale = _make_gms_tensor(writer, baseline_scale, tag="weights")
    gms_model._buffers["scale"] = gms_scale
    _, gms_extra = _make_gms_tensor(writer, baseline_extra, tag="weights")
    gms_model.extra = gms_extra

    unreferenced_va = writer.create_mapping(size=1024 * 1024, tag="weights")
    unreferenced_allocation_id = writer.mappings[unreferenced_va].allocation_id

    committed_bytes = finalize_gms_write(writer, gms_model).committed_bytes
    assert committed_bytes == sum(m.aligned_size for m in writer.mappings.values())
    assert all(
        mapping.allocation_id != unreferenced_allocation_id
        for mapping in writer.mappings.values()
    )

    del gms_weight
    del gms_scale
    del gms_extra
    del gms_model
    writer.close()

    reader = GMSClientMemoryManager(socket_path, device=0)
    reader.connect(RequestedLockType.RO)
    try:
        handles = reader.list_handles()
        assert len(handles) == 3
        assert all(info.allocation_id != unreferenced_allocation_id for info in handles)

        materialized = _TinyModule().to(_DEVICE)
        materialize_module_from_gms(reader, materialized, device_index=0)
        _assert_exact_tensor_equal(expected, materialized(inputs))
    finally:
        reader.close()


def test_finalize_gms_write_rebinds_nonparameter_tensors(running_gms):
    from gpu_memory_service.integrations.common.utils import finalize_gms_write

    socket_path = running_gms
    torch.manual_seed(13)
    baseline = _TinyModule().to(_DEVICE)
    gms_model = _TinyModule().to(_DEVICE)
    inputs = torch.randn(3, 8, device=_DEVICE, dtype=torch.float32)
    expected = baseline(inputs).detach().clone()

    writer = GMSClientMemoryManager(socket_path, device=0)
    writer.connect(RequestedLockType.RW)

    baseline_weight = cast(torch.Tensor, baseline.linear.weight)
    baseline_scale = cast(torch.Tensor, baseline.scale)
    baseline_extra = cast(torch.Tensor, baseline.extra)

    _, gms_weight = _make_gms_tensor(writer, baseline_weight, tag="weights")
    gms_model.linear.weight = torch.nn.Parameter(
        gms_weight, requires_grad=baseline_weight.requires_grad
    )
    _, gms_scale = _make_gms_tensor(writer, baseline_scale, tag="weights")
    gms_model._buffers["scale"] = gms_scale
    _, gms_extra = _make_gms_tensor(writer, baseline_extra, tag="weights")
    gms_model.extra = gms_extra
    del gms_weight, gms_scale, gms_extra

    weight_ptr = gms_model.linear.weight.data_ptr()

    finalize_gms_write(writer, gms_model)

    def _in_gms(tensor: torch.Tensor) -> bool:
        ptr = tensor.data_ptr()
        return any(
            va <= ptr < va + mapping.aligned_size
            for va, mapping in writer.mappings.items()
        )

    try:
        # Parameters keep their shared (now read-only) GMS binding.
        assert gms_model.linear.weight.data_ptr() == weight_ptr
        assert _in_gms(cast(torch.Tensor, gms_model.linear.weight))

        # The buffer and the tensor attr are rebound to private memory.
        assert not _in_gms(cast(torch.Tensor, gms_model.scale))
        assert not _in_gms(cast(torch.Tensor, gms_model.extra))

        # Values are preserved across the rebind.
        _assert_exact_tensor_equal(expected, gms_model(inputs))

        # The rebound copies are writable. Without the rebind these writes
        # would land on the PROT_READ weights mapping (Xid 31).
        cast(torch.Tensor, gms_model.scale).add_(1.0)
        cast(torch.Tensor, gms_model.extra).zero_()
        _synchronize()
    finally:
        del gms_model
        writer.close()


def test_live_gms_tensor_survives_unmap_and_remap(running_gms):
    socket_path = running_gms
    baseline = torch.arange(64, device=_DEVICE, dtype=torch.float32).reshape(8, 8)

    writer = GMSClientMemoryManager(socket_path, device=0)
    writer.connect(RequestedLockType.RW)
    allocation_id, writer_tensor = _make_gms_tensor(writer, baseline, tag="weights")
    del writer_tensor
    assert writer.commit()
    writer.close()

    reader = GMSClientMemoryManager(socket_path, device=0)
    reader.connect(RequestedLockType.RO)
    va = reader.create_mapping(allocation_id=allocation_id)
    gms_tensor = _tensor_from_pointer(
        va,
        list(baseline.shape),
        list(baseline.stride()),
        baseline.dtype,
        0,
    )
    pointer_before = gms_tensor.data_ptr()
    expected = torch.relu((baseline + 7.0).square())

    reader.unmap_all_vas()
    reader.abort()
    reader.connect(RequestedLockType.RO)
    reader.remap_all_vas()

    assert gms_tensor.data_ptr() == pointer_before
    _assert_exact_tensor_equal(expected, torch.relu((gms_tensor + 7.0).square()))

    reader.close()


def test_materialized_module_from_gms_matches_plain_module_forward(running_gms):
    socket_path = running_gms
    torch.manual_seed(7)
    baseline = _TinyModule().to(_DEVICE)
    gms_model = _TinyModule().to(_DEVICE)
    gms_model.load_state_dict(baseline.state_dict())
    inputs = torch.randn(3, 8, device=_DEVICE, dtype=torch.float32)
    expected = baseline(inputs).detach().clone()

    writer = GMSClientMemoryManager(socket_path, device=0)
    writer.connect(RequestedLockType.RW)

    baseline_weight = cast(torch.Tensor, baseline.linear.weight)
    baseline_scale = cast(torch.Tensor, baseline.scale)
    baseline_extra = cast(torch.Tensor, baseline.extra)

    _, gms_weight = _make_gms_tensor(writer, baseline_weight, tag="weights")
    gms_model.linear.weight = torch.nn.Parameter(
        gms_weight, requires_grad=baseline_weight.requires_grad
    )
    _, gms_scale = _make_gms_tensor(writer, baseline_scale, tag="weights")
    gms_model._buffers["scale"] = gms_scale
    _, gms_extra = _make_gms_tensor(writer, baseline_extra, tag="weights")
    gms_model.extra = gms_extra

    register_module_tensors(writer, gms_model)
    _assert_exact_tensor_equal(expected, gms_model(inputs))
    assert writer.commit()
    del gms_weight
    del gms_scale
    del gms_extra
    del gms_model
    writer.close()

    reader = GMSClientMemoryManager(socket_path, device=0)
    reader.connect(RequestedLockType.RO)
    materialized = _TinyModule().to(_DEVICE)
    materialize_module_from_gms(reader, materialized, device_index=0)

    _assert_exact_tensor_equal(expected, materialized(inputs))
    _assert_exact_tensor_equal(baseline_scale, cast(torch.Tensor, materialized.scale))
    _assert_exact_tensor_equal(baseline_extra, cast(torch.Tensor, materialized.extra))
    _assert_exact_tensor_equal(
        baseline_weight,
        cast(torch.Tensor, materialized.linear.weight),
    )

    reader.close()


def _in_gms(manager: GMSClientMemoryManager, tensor: torch.Tensor) -> bool:
    ptr = tensor.data_ptr()
    return any(
        va <= ptr < va + mapping.aligned_size
        for va, mapping in manager.mappings.items()
    )


def test_vllm_writer_publishes_from_a_released_pool(running_gms, monkeypatch):
    """vLLM first writer: drop the weight pool, copy live non-Parameters out of
    GMS, publish, and keep the committed layout intact across a later free."""
    if _allocator_ext is None:
        pytest.skip("GMS allocator extension is not built")
    socket_path = running_gms
    # Reconnecting after abort re-derives the socket from the GPU UUID.
    monkeypatch.setattr(common_utils, "get_socket_path", lambda *_: socket_path)
    torch.manual_seed(17)
    baseline = _TinyModule().to(_DEVICE)
    inputs = torch.randn(3, 8, device=_DEVICE, dtype=torch.float32)
    expected = baseline(inputs).detach().clone()

    writer = gms_allocator.get_or_create_gms_client_memory_manager(
        socket_path, 0, RequestedLockType.RW, tag="weights"
    )
    try:
        with gms_allocator.gms_use_mem_pool("weights", torch.device(_DEVICE, 0)):
            model = _TinyModule()
            model.load_state_dict(baseline.state_dict())
            model.extra.copy_(baseline.extra)
            # A non-Parameter view of a weight, and a zero-size buffer.
            model.weight_rows = model.linear.weight.detach()[1:]
            model.register_buffer("empty", torch.empty(0, device=_DEVICE))
            # Held outside the module tree, like a kernel workspace.
            workspace = torch.zeros(256, device=_DEVICE)
            transient = torch.empty(32 << 20, dtype=torch.uint8, device=_DEVICE)
            del transient
        weight_ptr = model.linear.weight.data_ptr()
        allocated_bytes = writer.total_bytes

        stats, copied_bytes, owners = model_loader._register_and_release_pool(
            writer, model
        )

        assert stats.pruned_count == 1 and stats.pruned_bytes >= 32 << 20
        assert stats.committed_bytes == writer.total_bytes
        assert writer.total_bytes == allocated_bytes - stats.pruned_bytes
        assert model.linear.weight.data_ptr() == weight_ptr
        assert _in_gms(writer, model.linear.weight)
        for tensor in (model.scale, model.extra, model.weight_rows, workspace):
            assert not _in_gms(writer, tensor)
        # weight_rows is copied with its detached (4, 8) view base.
        assert copied_bytes == (4 + 4 + 4 * 8 + 256) * 4
        # scale, extra, and the weight storage behind weight_rows.
        assert len(owners) == 3

        publish_gms_write(writer)
        # Copies stay writable after the weights become read-only.
        cast(torch.Tensor, model.scale).mul_(1.0)
        workspace.add_(1.0)
        _synchronize()
        _assert_exact_tensor_equal(expected, model(inputs))

        # A weight storage freed after publication keeps its committed
        # mapping, so a later unmap/remap still matches the layout.
        mapping_count = len(writer.mappings)
        model.linear.weight = torch.nn.Parameter(torch.zeros(4, 8, device=_DEVICE))
        del owners
        _synchronize()
        # GMS patches the backend-specific empty_cache to skip live mappings.
        torch.accelerator.empty_cache()
        gms_allocator.raise_if_gms_allocator_failed(writer)
        assert len(writer.mappings) == mapping_count
        writer.unmap_all_vas()
        writer.abort()
        writer.connect(RequestedLockType.RO)
        writer.remap_all_vas()
        assert len(writer.mappings) == mapping_count
    finally:
        model = workspace = None
        writer.close()

    reader = GMSClientMemoryManager(socket_path, device=0)
    reader.connect(RequestedLockType.RO)
    try:
        materialized = _TinyModule().to(_DEVICE)
        materialize_module_from_gms(reader, materialized, device_index=0)
        _assert_exact_tensor_equal(expected, materialized(inputs))
        _assert_exact_tensor_equal(
            cast(torch.Tensor, baseline.linear.weight)[1:],
            cast(torch.Tensor, materialized.weight_rows),
        )
    finally:
        materialized = None
        reader.close()


def test_vllm_writer_keeps_weights_replaced_during_profiling(running_gms, monkeypatch):
    """Replacing a weight before commit must not free its registered allocation."""
    if _allocator_ext is None:
        pytest.skip("GMS allocator extension is not built")
    monkeypatch.setattr(common_utils, "get_socket_path", lambda *_: running_gms)
    writer = gms_allocator.get_or_create_gms_client_memory_manager(
        running_gms, 0, RequestedLockType.RW, tag="weights"
    )
    try:
        with gms_allocator.gms_use_mem_pool("weights", torch.device(_DEVICE, 0)):
            model = torch.nn.Module()
            model.small = torch.nn.Parameter(torch.ones(4, device=_DEVICE))
            model.large = torch.nn.Parameter(
                torch.ones(16 << 20, dtype=torch.float32, device=_DEVICE)
            )
        _, _, owners = model_loader._register_and_release_pool(writer, model)
        assert len(writer.mappings) == 2
        model.large = torch.nn.Parameter(torch.zeros_like(model.large))
        _synchronize()
        torch.accelerator.empty_cache()
        publish_gms_write(writer)
        del owners
    finally:
        model = None
        writer.close()

    reader = GMSClientMemoryManager(running_gms, device=0)
    reader.connect(RequestedLockType.RO)
    try:
        assert set(reader.metadata_list()) == {"small", "large"}
        materialized = torch.nn.Module()
        materialize_module_from_gms(reader, materialized, device_index=0)
        assert torch.all(materialized.large == 1)
    finally:
        materialized = None
        reader.close()


def test_vllm_writer_rejects_resized_storage_before_commit(running_gms, monkeypatch):
    """Even an owned StorageImpl can lose its allocation during profiling."""
    if _allocator_ext is None:
        pytest.skip("GMS allocator extension is not built")
    monkeypatch.setattr(model_loader, "_pending_write", None)
    monkeypatch.setattr(model_loader, "_last_imported_weights_bytes", 0)
    monkeypatch.setattr(model_loader, "_last_model_memory_usage_offset_bytes", 0)
    writer = gms_allocator.get_or_create_gms_client_memory_manager(
        running_gms, 0, RequestedLockType.RW, tag="weights"
    )
    try:
        with gms_allocator.gms_use_mem_pool("weights", torch.device(_DEVICE, 0)):
            model = torch.nn.Linear(8, 4, bias=False, device=_DEVICE)
        stats, copied, owners = model_loader._register_and_release_pool(writer, model)
        model_loader._store_pending_gms_write(writer, stats, copied, owners)
        model.weight.untyped_storage().resize_(0)
        _synchronize()
        torch.accelerator.empty_cache()
        with pytest.raises(
            RuntimeError, match="Registered storage of 'weight' changed"
        ):
            model_loader.publish_pending_gms_write()
        assert not model_loader.has_pending_gms_write()
        assert not writer.is_connected
    finally:
        model = None
        writer.close()


@pytest.mark.parametrize("peer_table", [True, False])
def test_vllm_native_blocks_in_weight_pool(running_gms, monkeypatch, peer_table):
    """Only rendezvous may allocate its native pointer tables outside GMS."""
    if _DEVICE != "cuda" or _allocator_ext is None:
        pytest.skip("Requires the CUDA allocator extension")
    c10d = getattr(torch._C, "_distributed_c10d", None)
    if not hasattr(c10d, "_SymmetricMemory"):
        pytest.skip("Torch has no symmetric memory")

    # Match the native allocation made by GLM's ShardQ workspace without
    # needing a process group. No Python tensor owns the device pointer.
    def allocate():
        return torch.cuda.caching_allocator_alloc(32)

    symm = c10d._SymmetricMemory
    monkeypatch.setattr(symm, "rendezvous", staticmethod(allocate))
    writer = gms_allocator.get_or_create_gms_client_memory_manager(
        running_gms, 0, RequestedLockType.RW, tag="weights"
    )
    device = torch.device("cuda", 0)
    ptr = None
    try:
        with gms_allocator.gms_use_mem_pool("weights", device):
            with model_loader._private_peer_tables(device):
                ptr = symm.rendezvous() if peer_table else allocate()
                model = torch.nn.Linear(8, 4, bias=False, device=device)
        assert symm.rendezvous is allocate
        assert _in_gms(writer, model.weight)
        if not peer_table:
            with pytest.raises(RuntimeError, match="unregistered live block"):
                model_loader._register_and_release_pool(writer, model)
            return
        assert all(
            not va <= ptr < va + m.aligned_size for va, m in writer.mappings.items()
        )
        _, _, owners = model_loader._register_and_release_pool(writer, model)
        publish_gms_write(writer)
        del owners
    finally:
        if ptr is not None:
            torch.cuda.caching_allocator_delete(ptr)
        model = None
        writer.close()


@pytest.mark.parametrize("native_block", [False, True])
def test_vllm_writer_interior_dlpack_weight(running_gms, native_block):
    """The registered storage starts four bytes into its allocator block."""
    if _DEVICE != "cuda" or _allocator_ext is None:
        pytest.skip("Requires the CUDA allocator extension")
    writer = gms_allocator.get_or_create_gms_client_memory_manager(
        running_gms, 0, RequestedLockType.RW, tag="weights"
    )
    ptr = None
    try:
        with gms_allocator.gms_use_mem_pool("weights", torch.device("cuda", 0)):
            model = torch.nn.Module()
            model.weight = torch.nn.Parameter(
                torch.from_dlpack(
                    torch.ones(65, device="cuda", dtype=torch.float32)[1:]
                )
            )
            if native_block:
                ptr = torch.cuda.caching_allocator_alloc(32)
        assert len(writer.mappings) == 1
        base, mapping = next(iter(writer.mappings.items()))
        assert model.weight.untyped_storage().data_ptr() == base + 4
        if ptr is not None:
            assert base < ptr < base + mapping.aligned_size
        with pytest.raises(RuntimeError, match="does not start at a live pool block"):
            model_loader._register_and_release_pool(writer, model)
    finally:
        if ptr is not None:
            torch.cuda.caching_allocator_delete(ptr)
        model = None
        writer.close()


@pytest.mark.parametrize(
    "kind,reason",
    [
        ("block", None),
        ("view", None),
        ("dlpack_weight", None),
        ("dlpack", "distinct storages"),
        ("import_buffer", "distinct storages"),
        ("import_weight", "does not start at a live pool block"),
        ("borrowed_weight", "non-resizable storage"),
    ],
)
def test_vllm_writer_with_frozen_external_counter(running_gms, kind, reason):
    """A gc.freeze() during loading hides the counter from the heap scan. The
    writer moves it out, or refuses a layout that borrows memory via DLPack."""
    if _allocator_ext is None:
        pytest.skip("GMS allocator extension is not built")
    writer = gms_allocator.get_or_create_gms_client_memory_manager(
        running_gms, 0, RequestedLockType.RW, tag="weights"
    )
    try:
        with gms_allocator.gms_use_mem_pool("weights", torch.device(_DEVICE, 0)):
            model = torch.nn.Linear(8, 4, bias=False, device=_DEVICE)
            model.register_buffer("counts", torch.zeros(4, device=_DEVICE))
            if kind == "block":
                counter = torch.zeros(3, device=_DEVICE)
            elif kind == "view":
                counter = model.counts[1:]
            elif kind == "dlpack":
                counter = torch.from_dlpack(model.counts)
            elif kind == "dlpack_weight":
                counter = torch.from_dlpack(model.weight.requires_grad_(False))
            elif kind == "import_buffer":
                counter = model.counts
                model.counts = torch.from_dlpack(counter)
            elif kind == "borrowed_weight":
                # A second Parameter borrows the weight's bytes. Neither moves.
                model.tied = torch.nn.Parameter(
                    torch.from_dlpack(model.weight.requires_grad_(False)),
                    requires_grad=False,
                )
                counter = model.tied
            else:
                counter = torch.zeros_like(model.weight)
                model.weight = torch.nn.Parameter(
                    torch.from_dlpack(counter), requires_grad=False
                )
        assert len(writer.mappings) == 1
        assert _in_gms(writer, counter)
        weight = model.weight.detach().clone()
        gc.freeze()
        try:
            if reason is not None:
                with pytest.raises(RuntimeError, match=reason):
                    model_loader._register_and_release_pool(writer, model)
                return
            _, _, owners = model_loader._register_and_release_pool(writer, model)
            assert gc.get_freeze_count() > 0
        finally:
            gc.unfreeze()
        assert not _in_gms(writer, counter)
        publish_gms_write(writer)
        # The counter is writable after the weights become read-only.
        counter.add_(1.0)
        _synchronize()
        _assert_exact_tensor_equal(weight, model.weight.detach())
        del owners
    finally:
        model = counter = None
        writer.close()


def test_vllm_writer_refuses_when_a_freeze_lands_during_the_scan(
    running_gms, monkeypatch
):
    """The writer unfreezes the heap once. A periodic gc.freeze() that fires
    before the scan hides the counter again, and the block check refuses."""
    if _allocator_ext is None:
        pytest.skip("GMS allocator extension is not built")
    collect = gc.collect

    def collect_then_freeze():
        collect()
        gc.freeze()

    writer = gms_allocator.get_or_create_gms_client_memory_manager(
        running_gms, 0, RequestedLockType.RW, tag="weights"
    )
    try:
        with gms_allocator.gms_use_mem_pool("weights", torch.device(_DEVICE, 0)):
            model = torch.nn.Linear(8, 4, bias=False, device=_DEVICE)
            counter = torch.zeros(3, device=_DEVICE)
        monkeypatch.setattr(gc, "collect", collect_then_freeze)
        try:
            with pytest.raises(RuntimeError, match="unregistered live block"):
                model_loader._register_and_release_pool(writer, model)
        finally:
            monkeypatch.setattr(gc, "collect", collect)
            gc.unfreeze()
        assert _in_gms(writer, counter)
    finally:
        model = counter = None
        writer.close()


def test_vllm_writer_refuses_an_allocation_no_registered_tensor_is_in(running_gms):
    """A Parameter held outside the module tree is not copied out, so it keeps
    its allocation through the pool release, and nothing registers it. A
    reader would map fewer allocations than the layout has and fail to wake,
    so the writer fails before it publishes."""
    if _allocator_ext is None:
        pytest.skip("GMS allocator extension is not built")
    writer = gms_allocator.get_or_create_gms_client_memory_manager(
        running_gms, 0, RequestedLockType.RW, tag="weights"
    )
    try:
        with gms_allocator.gms_use_mem_pool("weights", torch.device(_DEVICE, 0)):
            model = _TinyModule()
            external = torch.nn.Parameter(
                torch.zeros(64 << 20, dtype=torch.uint8, device=_DEVICE),
                requires_grad=False,
            )
        with pytest.raises(RuntimeError, match="keeps 1 allocation"):
            model_loader._register_and_release_pool(writer, model)
        assert _in_gms(writer, external) and len(writer.mappings) == 2
        assert len({writer.metadata_get(k)[0] for k in writer.metadata_list()}) == 1
    finally:
        model = external = None
        writer.close()


def test_vllm_writer_commits_no_allocation_a_reader_cannot_reference(
    running_gms, monkeypatch
):
    """A workspace held outside the module tree, in an allocation of its own,
    leaves GMS before publication. With that allocation still committed, a
    reader would map fewer allocations than the layout has and fail to wake."""
    if _allocator_ext is None:
        pytest.skip("GMS allocator extension is not built")
    socket_path = running_gms
    monkeypatch.setattr(common_utils, "get_socket_path", lambda *_: socket_path)
    # As in a GMS worker: empty_cache() does nothing while mappings are live.
    device_module = torch_device()
    monkeypatch.setattr(device_module, "empty_cache", device_module.empty_cache)
    monkeypatch.setattr(common_patches, "_empty_cache_patched", False)
    common_patches.patch_empty_cache()
    torch.manual_seed(17)
    baseline = _TinyModule().to(_DEVICE)

    writer = gms_allocator.get_or_create_gms_client_memory_manager(
        socket_path, 0, RequestedLockType.RW, tag="weights"
    )
    try:
        with gms_allocator.gms_use_mem_pool("weights", torch.device(_DEVICE, 0)):
            model = _TinyModule()
            model.load_state_dict(baseline.state_dict())
            workspace = torch.zeros(64 << 20, dtype=torch.uint8, device=_DEVICE)
        assert len(writer.mappings) == 2
        stats, _, owners = model_loader._register_and_release_pool(writer, model)
        assert not _in_gms(writer, workspace)
        assert stats.pruned_count == 1 and stats.pruned_bytes >= 64 << 20
        publish_gms_write(writer)
        del owners
        committed = len(writer.list_handles())
        assert committed == len(writer.mappings) == 1
    finally:
        model = workspace = None
        writer.close()

    reader = GMSClientMemoryManager(socket_path, device=0)
    reader.connect(RequestedLockType.RO)
    try:
        materialized = _TinyModule().to(_DEVICE)
        materialize_module_from_gms(reader, materialized, device_index=0)
        assert len(reader.mappings) == committed
        reader.unmap_all_vas()
        reader.abort()
        reader.connect(RequestedLockType.RO)
        reader.remap_all_vas()
        _assert_exact_tensor_equal(
            cast(torch.Tensor, baseline.linear.weight),
            cast(torch.Tensor, materialized.linear.weight),
        )
    finally:
        materialized = None
        reader.close()


def test_integration_helper_without_explicit_init_vmm(tmp_path):
    """Ensure GMSClientMemoryManager works without pre-seeding the VMM singleton.

    Integration paths (vLLM, SGLang, TRTLLM, gms-storage-client) construct
    GMSClientMemoryManager without calling init_vmm() first. The lazy
    auto-detection in get_vmm() must initialize transparently based on
    available hardware.
    """
    # Reset singleton to simulate a fresh process that never called init_vmm()
    _reset_vmm_singleton()

    from gpu_memory_service.common.vmm import (
        _detect_device_type,
        get_vmm,
        get_vmm_device_type,
    )

    # get_vmm() should lazily auto-detect and initialize without raising
    vmm = get_vmm()
    assert vmm is not None

    # device type should match what auto-detection would pick
    expected = _detect_device_type()
    assert get_vmm_device_type() == expected

    # Clean up
    _reset_vmm_singleton()


@pytest.mark.timeout(30)
def test_materialize_meta_module_with_post_processed_weights(running_gms):
    """RO meta-model materialization accepts post-load reshaped/repacked weights."""
    socket_path = running_gms
    reshaped = torch.arange(32, device=_DEVICE, dtype=torch.float32).reshape(2, 2, 8)
    repacked_scale = torch.arange(4, device=_DEVICE, dtype=torch.float32)
    extra = torch.arange(1, 5, device=_DEVICE, dtype=torch.float32)

    writer = GMSClientMemoryManager(socket_path, device=0)
    writer.connect(RequestedLockType.RW)
    committed = False
    try:
        gms_model = _TinyModule().to(_DEVICE)
        _, gms_weight = _make_gms_tensor(writer, reshaped, tag="weights")
        gms_model.linear.weight = torch.nn.Parameter(gms_weight, requires_grad=False)
        _, gms_scale = _make_gms_tensor(writer, repacked_scale, tag="weights")
        gms_model._buffers["scale"] = gms_scale
        _, gms_extra = _make_gms_tensor(writer, extra, tag="weights")
        gms_model.extra = gms_extra

        register_module_tensors(writer, gms_model)
        committed = writer.commit()
        del gms_weight, gms_scale, gms_extra, gms_model
    finally:
        writer.close()
    assert committed

    reader = GMSClientMemoryManager(socket_path, device=0)
    reader.connect(RequestedLockType.RO)
    try:
        materialized = _TinyModule().to("meta")
        assert materialized.linear.weight.is_meta
        assert materialized.linear.weight.shape == (4, 8)

        materialize_module_from_gms(reader, materialized, device_index=0)

        assert not materialized.linear.weight.is_meta
        assert isinstance(materialized.linear.weight, torch.nn.Parameter)
        assert materialized.linear.weight.shape == (2, 2, 8)
        _assert_exact_tensor_equal(reshaped, materialized.linear.weight.data)
        _assert_exact_tensor_equal(
            repacked_scale, cast(torch.Tensor, materialized.scale)
        )
        _assert_exact_tensor_equal(extra, cast(torch.Tensor, materialized.extra))
    finally:
        reader.close()
