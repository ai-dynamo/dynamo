# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""vLLM model loader for GPU Memory Service integration.

Provides a model loader that loads weights via GMS for cross-process sharing.
The loader uses RW_OR_RO mode: first process loads from disk (RW), subsequent
processes import from GMS metadata (RO).

The writer can relocate PyTorch tensors and check references held through
their storage or TensorImpl. A cached raw device pointer has neither link.
Native code must allocate writable workspaces outside the weight pool and
must not keep raw pointers to buffers across copy-out or publication.
"""

from __future__ import annotations

import copy
import gc
import logging
import os
import threading
import weakref
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterable, Iterator, NamedTuple, Sequence

import torch
from gpu_memory_service.client.torch.allocator import (
    get_or_create_gms_client_memory_manager,
    gms_use_mem_pool,
    raise_if_gms_allocator_failed,
    release_gms_mem_pool,
)
from gpu_memory_service.client.torch.module import (
    RegisteredTensor,
    find_meta_tensors,
    materialize_empty_meta_tensors,
    materialize_module_from_gms,
    register_module_tensors,
    relink_replaced_tensors,
)
from gpu_memory_service.common.locks import GrantedLockType
from gpu_memory_service.common.utils import get_socket_path
from gpu_memory_service.common.vmm import get_vmm_device_type
from gpu_memory_service.integrations.common.utils import (
    GMSCommittedMemoryStats,
    get_gms_lock_mode,
    publish_gms_write,
    setup_meta_tensor_workaround,
    strip_gms_model_loader_config,
    torch_device,
)
from gpu_memory_service.v1.client.parameter_storage import (
    copy_non_parameter_tensors_to_default_allocator,
)

if os.environ.get("MX_ENABLED", "0") == "1":
    try:
        from modelexpress.engines.vllm.adapter import build_vllm_load_context
        from modelexpress.load_strategy import (
            LoadStrategyChain,
            publish_metadata,
            register_tensors,
        )
    except ImportError as e:
        raise ImportError(
            "MX_ENABLED=1 but modelexpress is not installed. "
            "Install with: pip install modelexpress"
        ) from e

if TYPE_CHECKING:
    from gpu_memory_service.client.memory_manager import GMSClientMemoryManager

logger = logging.getLogger(__name__)

# Track imported weights plus the vLLM-local model_memory_usage adjustment.
_last_imported_weights_bytes: int = 0
_last_model_memory_usage_offset_bytes: int = 0


class _ReadOnlyTensor(NamedTuple):
    tensor: torch.Tensor
    views: list[weakref.ReferenceType[torch.Tensor]]


@dataclass(frozen=True)
class _RegisteredStorage:
    """Retaining the storage prevents a free on replacement, but not on resize_."""

    storage: torch.UntypedStorage
    ptr: int
    nbytes: int
    # Hold the validated read-only TensorImpls only until commit so that
    # replacing a weight cannot mask an additional writable alias.
    pending: list[_ReadOnlyTensor] = field(default_factory=list)

    def check_backing(self) -> None:
        if self.storage.data_ptr() != self.ptr or self.storage.nbytes() != self.nbytes:
            raise RuntimeError("[GMS] Registered storage changed before publication")

    def unaccounted_users(self) -> int:
        self.check_backing()
        users = 1  # retained storage wrapper
        for tensor, refs in self.pending:
            # A view dropped during profiling must not offset a new DLPack
            # export. Recheck even if the exporter has since replaced .data.
            live = [view for ref in refs if (view := ref()) is not None]
            if _has_unexpected_reference(tensor, live):
                raise RuntimeError("[GMS] New tensor export during profiling")
            if tensor.untyped_storage()._cdata == self.storage._cdata:
                users += 1
        return torch._C._storage_Use_Count(self.storage._cdata) - users


def _check_profiled_storage(
    retained: list[_RegisteredStorage], model: torch.nn.Module
) -> None:
    """Check for aliases created after copy-out without another heap scan."""
    extra = {
        owner.storage._cdata: count
        for owner in retained
        if (count := owner.unaccounted_users()) > 0
    }
    if extra:
        # Profiling can re-wrap weights in new, read-only Parameters. Count
        # only distinct replacements with no outstanding native references.
        known = {t._cdata for owner in retained for t, _ in owner.pending}
        devices = {owner.storage.device for owner in retained}
        for param in model.parameters():
            if (
                param._cdata not in known
                and param.device in devices
                and param.layout == torch.strided
                and not torch.nn.parameter.is_lazy(param)
                and param._use_count() == 1
            ):
                key = param.untyped_storage()._cdata
                if key in extra:
                    extra[key] -= 1
                    known.add(param._cdata)
    if any(count > 0 for count in extra.values()):
        raise RuntimeError("[GMS] New storage alias during profiling")
    for owner in retained:
        owner.pending.clear()


@dataclass(frozen=True)
class _PendingWrite:
    """Keep the lease, profiled model and registered backing together until commit."""

    client: GMSClientMemoryManager
    model: torch.nn.Module
    owners: list[_RegisteredStorage]
    committed_bytes: int


_pending_write: _PendingWrite | None = None
# The original storage must outlive commit even if the model replaces a tensor.
_published_gms_tensor_owners: list[_RegisteredStorage] = []


@dataclass(frozen=True)
class _StorageSpan:
    """GMS allocation bounds in the shape the shared copy-out helper reads."""

    base: int
    aligned_size: int


def get_imported_weights_bytes() -> int:
    """Return bytes of weights imported in the last load_model call."""
    return _last_imported_weights_bytes


def get_model_memory_usage_offset_bytes() -> int:
    """Return the offset to add to imported bytes for vLLM model_memory_usage."""
    return _last_model_memory_usage_offset_bytes


def has_pending_gms_write() -> bool:
    """Return whether this process still owns an unpublished GMS write."""
    return _pending_write is not None


def _store_pending_gms_write(
    gms_client: "GMSClientMemoryManager",
    stats: GMSCommittedMemoryStats,
    rebound_bytes: int,
    owners: list[_RegisteredStorage],
    model: torch.nn.Module,
) -> None:
    global _last_imported_weights_bytes, _last_model_memory_usage_offset_bytes
    global _pending_write

    if has_pending_gms_write():
        raise RuntimeError("A GMS write is already awaiting publication")
    _pending_write = _PendingWrite(gms_client, model, owners, stats.committed_bytes)
    _last_imported_weights_bytes = stats.committed_bytes
    _last_model_memory_usage_offset_bytes = stats.pruned_bytes + rebound_bytes


def _take_pending_gms_write() -> _PendingWrite | None:
    global _pending_write

    pending, _pending_write = _pending_write, None
    return pending


def publish_pending_gms_write() -> bool:
    """Publish and clear the pending vLLM first-writer state, if any.

    On publication failure the writer is released best-effort and the
    original error propagates; the engine cannot serve without published
    weights, and process teardown lets GMS clear the aborted layout.
    """
    pending = _take_pending_gms_write()
    if pending is None:
        return False
    gms_client = pending.client

    try:
        # Profiling can release live pool storage after preparation's check.
        raise_if_gms_allocator_failed(gms_client)
        _check_profiled_storage(pending.owners, pending.model)
        # After pool release no new allocations can replace a successful
        # free. Check the layout too, as a delayed free may reuse a VA.
        if gms_client.total_bytes != pending.committed_bytes:
            raise RuntimeError("[GMS] Weight allocation changed during profiling")
        publish_gms_write(gms_client)
        _published_gms_tensor_owners.extend(pending.owners)
    except BaseException:
        try:
            gms_client.close(best_effort=True)
        except BaseException:
            logger.exception("[GMS] Failed to release a failed pending write")
        raise

    logger.info(
        "[GMS] Published %.2f GiB after vLLM memory profiling and switched "
        "to read mode",
        pending.committed_bytes / (1 << 30),
    )
    return True


def abort_pending_gms_write() -> bool:
    """Abort and clear the pending vLLM first-writer state, if any.

    Releases the RPC lease best-effort without CUDA cleanup: an abort may
    run with CUDA in an error state where a normal close synchronizes and
    calls os._exit.
    """
    pending = _take_pending_gms_write()
    if pending is None:
        return False
    gms_client = pending.client
    gms_client.close(best_effort=True)
    return True


# =============================================================================
# MX (ModelExpress) Integration — Optional P2P weight transfer
#
# Write mode: delegates to LoadStrategyChain which handles weight loading
#   (RDMA P2P -> ModelStreamer -> GDS -> disk), post-processing, NIXL
#   registration, and metadata publishing.
# Read mode: uses register_tensors + publish_metadata directly to make
#   GMS-imported tensors available as a P2P source.
# =============================================================================

_mx_ctx = None  # type: LoadContext | None


def get_mx_load_context(
    vllm_config=None,
    model_config=None,
):
    """Get or create the process-global MX LoadContext singleton.

    With no arguments, returns the existing instance (or None).
    When both arguments are provided, creates the singleton on first call.
    Checks MX_ENABLED env var, modelexpress installation, and NIXL
    availability.
    """
    global _mx_ctx
    if _mx_ctx is not None:
        return _mx_ctx

    if vllm_config is None or model_config is None:
        return None

    if os.environ.get("MX_ENABLED", "0") != "1":
        return None

    _mx_ctx = build_vllm_load_context(vllm_config, model_config)
    logger.info(
        "[GMS-MX] Created MX context (rank=%d, device=%d)",
        _mx_ctx.global_rank,
        _mx_ctx.device_id,
    )
    return _mx_ctx


def register_gms_loader(load_format: str = "gms") -> None:
    """Register the GMS model loader with vLLM's loader registry."""
    from vllm.model_executor.model_loader import register_model_loader
    from vllm.model_executor.model_loader.base_loader import BaseModelLoader
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

    @register_model_loader(load_format)
    class GMSModelLoader(BaseModelLoader):
        """vLLM model loader that loads weights via GPU Memory Service."""

        def __init__(self, load_config):
            super().__init__(load_config)
            # Strip GMS-specific keys before creating the fallback loader,
            # otherwise DefaultModelLoader rejects unknown extra config.
            self.default_loader = DefaultModelLoader(
                strip_gms_model_loader_config(
                    load_config,
                    load_format="auto",
                )
            )

        def download_model(self, model_config) -> None:
            self.default_loader.download_model(model_config)

        def load_weights(self, model: torch.nn.Module, model_config) -> None:
            self.default_loader.load_weights(model, model_config)

        def load_model(self, vllm_config, model_config, prefix="") -> torch.nn.Module:
            device = torch_device().current_device()
            extra = getattr(self.load_config, "model_loader_extra_config", {}) or {}
            mode = get_gms_lock_mode(extra)
            gms_client = get_or_create_gms_client_memory_manager(
                get_socket_path(device, "weights"),
                device,
                mode=mode,
                tag="weights",
            )

            if gms_client.granted_lock_type == GrantedLockType.RO:
                return _load_read_mode(gms_client, vllm_config, model_config, device)
            else:
                return _load_write_mode(
                    gms_client,
                    vllm_config,
                    model_config,
                    self.default_loader,
                    torch.device(get_vmm_device_type().value, device),
                )


# =============================================================================
# Helper functions
# =============================================================================


def _load_read_mode(
    gms_client: "GMSClientMemoryManager",
    vllm_config,
    model_config,
    device_index: int,
) -> torch.nn.Module:
    """Load model by importing weights from GMS (RO mode).

    When MX is active, registers materialized tensors with NIXL so this
    node is discoverable as a P2P source (e.g. for shadow engine failover).
    """
    global _last_imported_weights_bytes, _last_model_memory_usage_offset_bytes

    try:
        model = _create_meta_model(vllm_config, model_config)
        replaced = materialize_module_from_gms(
            gms_client, model, device_index=device_index
        )
        relinked = relink_replaced_tensors(model, replaced)
        _rebuild_kv_cache_scales(model)
        _raise_if_state_left_on_meta(
            model, torch.device(get_vmm_device_type().value, device_index)
        )
        if relinked:
            logger.info(
                "[GMS] Read mode: pointed %d other references at attached tensors",
                relinked,
            )

        # MX: register materialized tensors (available for P2P transfer)
        mx_ctx = get_mx_load_context(vllm_config, model_config)
        if mx_ctx is not None:
            register_tensors(model, mx_ctx)
            publish_metadata(mx_ctx)

        _last_imported_weights_bytes = gms_client.total_bytes
        _last_model_memory_usage_offset_bytes = 0
        logger.info(
            "[GMS] Read mode: imported %.2f GiB",
            _last_imported_weights_bytes / (1 << 30),
        )
        return model.eval()
    except Exception:
        gms_client.close()
        raise


def _load_write_mode(
    gms_client: "GMSClientMemoryManager",
    vllm_config,
    model_config,
    default_loader,
    target_device: torch.device,
) -> torch.nn.Module:
    """Load model from disk and prepare weights for GMS publication (RW mode).

    Initializes model using GMS memory pool, loads weights from disk,
    registers tensors with GMS, and prepares a write that is published only
    after vLLM memory profiling (see GMSWorker.determine_available_memory).
    Deferring the commit keeps waiting RO consumers (snapshot saver, peer
    engines) off the device while vLLM profiles memory.

    When MX is active, uses LoadStrategyChain for automatic weight source
    detection (RDMA P2P -> ModelStreamer -> GDS -> disk) with fallback.
    The chain also handles NIXL registration and metadata publishing.
    """
    try:
        return _prepare_write(
            gms_client, vllm_config, model_config, default_loader, target_device
        )
    except BaseException:
        # Release the RW lease of a write that never became pending, without
        # CUDA cleanup (as abort_pending_gms_write); a pending write belongs
        # to publish/abort.
        if _pending_write is None or _pending_write.client is not gms_client:
            try:
                gms_client.close(best_effort=True)
            except BaseException:
                logger.exception("[GMS] Failed to release a failed write")
        raise


@contextmanager
def _private_peer_tables(device: torch.device) -> Iterator[None]:
    """Keep native symmetric-memory peer addresses out of published weights.

    As in GMS V1, Torch's rendezvous allocates device pointer tables from
    the current pool. No Python tensor owns them, so copy-out cannot move
    them. Only redirect calls on the writer thread while loading weights.
    """
    c10d = getattr(torch._C, "_distributed_c10d", None)
    symm = getattr(c10d, "_SymmetricMemory", None)
    if device.type != "cuda" or symm is None:
        yield
        return

    writer = threading.get_ident()
    original = vars(symm)["rendezvous"]
    rendezvous = symm.rendezvous
    pool = None

    def private_rendezvous(*args, **kwargs):
        nonlocal pool
        if threading.get_ident() != writer:
            return rendezvous(*args, **kwargs)
        with torch.cuda.device(device):
            if pool is None:
                pool = torch.cuda.MemPool()
            with torch.cuda.use_mem_pool(pool, device=device):
                return rendezvous(*args, **kwargs)

    symm.rendezvous = staticmethod(private_rendezvous)
    try:
        yield
    finally:
        symm.rendezvous = original


def _prepare_write(
    gms_client: "GMSClientMemoryManager",
    vllm_config,
    model_config,
    default_loader,
    target_device: torch.device,
) -> torch.nn.Module:
    if has_pending_gms_write():
        raise RuntimeError("A GMS write is already awaiting publication")

    from vllm.model_executor.model_loader.utils import (
        initialize_model,
        process_weights_after_loading,
    )
    from vllm.utils.torch_utils import set_default_torch_dtype

    mx_ctx = get_mx_load_context(vllm_config, model_config)

    # Loading is for inference. Recording a graph for derived weights (casts,
    # clones, scales) can retain tensors that look like external exports.
    with torch.no_grad(), set_default_torch_dtype(model_config.dtype):
        with gms_use_mem_pool("weights", target_device), _private_peer_tables(
            target_device
        ):
            with target_device:
                model = initialize_model(
                    vllm_config=vllm_config, model_config=model_config
                )

            if mx_ctx is not None:
                # On a partial load MX may discard this module and retry with
                # a fresh one. Publish the model it actually registered.
                model = LoadStrategyChain.run(model, mx_ctx)
            else:
                default_loader.load_weights(model, model_config)
                process_weights_after_loading(model, model_config, target_device)

            torch_device().empty_cache()

    model = model.eval()
    stats, rebound_bytes, owners = _register_and_release_pool(
        gms_client,
        model,
        mx_exports=(
            mx_ctx.tensors.values() if mx_ctx is not None and mx_ctx.p2p_enabled else ()
        ),
    )
    _store_pending_gms_write(gms_client, stats, rebound_bytes, owners, model)

    logger.info(
        "[GMS] Write mode: prepared %.2f GiB for publication after profiling "
        "(vLLM memory offset %.2f GiB)",
        _last_imported_weights_bytes / (1 << 30),
        _last_model_memory_usage_offset_bytes / (1 << 30),
    )
    return model


def _held_non_parameters(model: torch.nn.Module) -> Iterator[torch.Tensor]:
    """Include view bases even when gc.freeze() hides them from the scan."""
    for module in model.modules():
        for value in (*module._buffers.values(), *vars(module).values()):
            for item in value if isinstance(value, (list, tuple)) else (value,):
                if torch.is_tensor(item) and not isinstance(item, torch.nn.Parameter):
                    yield item
                    # A reshape of a temporary still holds its base after
                    # set_(). Move both just as the ordinary heap scan does.
                    if (base := item._base) is not None:
                        yield base


def _has_unexpected_reference(
    tensor: torch.Tensor, views: Sequence[torch.Tensor]
) -> bool:
    """Account for references owned by PyTorch views and their gradient graph."""
    expected = 1 + len(views)
    if tensor._use_count() <= expected:
        return False
    if not views:
        return True

    with torch.inference_mode(False), torch.no_grad():
        # A view can itself retain more than one reference (e.g. Llama 4
        # vision's view_as_complex). Replay on a distinct TensorImpl sharing
        # the bytes. Never sum replay counts across potentially shared paths.
        if len(views) == 1:
            probe = tensor.detach()
            replay = views[0]._view_func(probe)
            expected = probe._use_count()
            del replay
        # Pin the leaf's gradient accumulator while counting. If there was
        # none, creating it adds a reference, so an export cannot use its slot.
        edge = None
        if tensor.requires_grad and tensor.is_leaf:
            edge = torch.autograd.graph.get_gradient_edge(tensor)
            expected += 1
        count = tensor._use_count()
        del edge
    return count > expected


def _register_and_release_pool(
    gms_client: "GMSClientMemoryManager",
    model: torch.nn.Module,
    *,
    mx_exports: Iterable[torch.Tensor] = (),
) -> tuple[GMSCommittedMemoryStats, int, list[_RegisteredStorage]]:
    """Register once, move writable tensors out and release the weight pool."""
    owners: dict[int, _RegisteredStorage] = {}
    read_only: dict[int, torch.Tensor] = {}
    in_tree: set[int] = set()

    def retain(entry: RegisteredTensor) -> None:
        # A second module walk may see a different tensor from a property.
        tensor = entry.tensor
        if entry.kind == "parameter":
            # Count tied weights once and exclude parameters outside GMS.
            read_only[tensor._cdata] = tensor
        else:
            in_tree.add(int(tensor._cdata))
        storage = tensor.untyped_storage()
        if storage._cdata not in owners:
            owners[storage._cdata] = _RegisteredStorage(
                storage, storage.data_ptr(), storage.nbytes()
            )

    referenced = register_module_tensors(gms_client, model, on_register=retain)
    # MX keeps param.data and raw storage views for NIXL re-registration on
    # wake. Preserve those exact TensorImpls at their registered addresses.
    # Other aliases, including the model's writable buffers, still move.
    for export in mx_exports:
        if export._cdata not in in_tree and export.untyped_storage()._cdata in owners:
            read_only[export._cdata] = export

    before_bytes = gms_client.total_bytes
    before_count = len(gms_client.mappings)
    torch_device().synchronize(gms_client.device)
    # One full collection serves both steps: the heap scan must not find dead
    # cyclic tensors, and their blocks must be free when the pool is dropped.
    gc.collect()
    copied: list[tuple[int, tuple[torch.Tensor, ...]]] = []
    _, rebound_bytes = copy_non_parameter_tensors_to_default_allocator(
        (model,),
        tuple(
            _StorageSpan(base=m.va, aligned_size=m.aligned_size)
            for m in gms_client.mappings.values()
        ),
        collect_garbage=False,
        copied=copied,
        read_only_tensor_ids=read_only.keys(),
        reject_cross_storage_aliases=True,
        # The heap scan cannot see tensors frozen by gc.freeze(). Check for
        # missed blocks outside the module tree before releasing the pool.
        known_tensors=_held_non_parameters(model),
    )
    torch_device().synchronize(gms_client.device)
    # Block accounting alone cannot detect a frozen view sharing a registered
    # storage. Only the retained storage wrapper, distinct Parameters and
    # read-only MX exports should still own it after copy-out.
    retained_counts = Counter(t.untyped_storage()._cdata for t in read_only.values())
    for key, owner in owners.items():
        owner.check_backing()
        if torch._C._storage_Use_Count(key) > 1 + retained_counts[key]:
            raise RuntimeError(
                "[GMS] A live alias still shares registered storage after copy-out. "
                "Check for tensors hidden by gc.freeze()"
            )

    # empty_cache() is patched out while GMS mappings are live. Dropping
    # the pool frees cached segments, including those emptied by copy-out.
    release_gms_mem_pool(
        gms_client,
        collect_garbage=False,
        registered_storage_ptrs={owner.ptr for owner in owners.values()},
    )
    _raise_if_unreferenced_allocations(gms_client, referenced)

    # A DLPack import borrows the exporter's bytes through non-resizable
    # storage. Even a matching block start cannot prove ownership when
    # gc.freeze() hides the exporter from the overlap scan.
    if any(not owner.storage.resizable() for owner in owners.values()):
        raise RuntimeError(
            "[GMS] Cannot publish non-resizable storage in the weight pool. "
            "Check for borrowed buffers or weights imported through DLPack"
        )

    # DLPack can retain the exporting TensorImpl without taking another
    # reference to its storage. A frozen import then escapes both the heap
    # scan and the storage check above. Account for ordinary views, which
    # also hold their base TensorImpl alive, even after set_().
    tensors = [t for _, group in copied for t in group]
    tensors.extend(read_only.values())
    views: dict[int, list[torch.Tensor]] = defaultdict(list)
    for tensor in tensors:
        if (base := tensor._base) is not None:
            views[base._cdata].append(tensor)
    for tensor in tensors:
        if _has_unexpected_reference(tensor, views.get(tensor._cdata, ())):
            raise RuntimeError(
                "[GMS] An unexpected reference to a weight-pool tensor may "
                "keep a live alias after copy-out. "
                "Check for DLPack exports hidden by gc.freeze()"
            )

    for key, tensor in read_only.items():
        owner = owners[tensor.untyped_storage()._cdata]
        refs = [weakref.ref(v) for v in views.get(key, ())]
        owner.pending.append(_ReadOnlyTensor(tensor, refs))
    stats = GMSCommittedMemoryStats(
        committed_bytes=gms_client.total_bytes,
        pruned_bytes=before_bytes - gms_client.total_bytes,
        pruned_count=before_count - len(gms_client.mappings),
    )
    _log_copy_out(copied, in_tree, stats)
    return stats, rebound_bytes, list(owners.values())


def _raise_if_unreferenced_allocations(
    gms_client: "GMSClientMemoryManager", referenced: set[str]
) -> None:
    """Fail the write if an allocation is left that no registered tensor is in.

    A reader maps only the allocations its tensor metadata references, and
    its remap fails if the committed layout has more. Storage that stays in
    GMS unregistered keeps its allocation: a Parameter held outside the
    module tree (only non-Parameters are copied out), or a tensor the
    copy-out could not find.
    """
    missing = referenced.difference(
        m.allocation_id for m in gms_client.mappings.values()
    )
    if missing:
        raise RuntimeError(
            f"[GMS] Lost {len(missing)} registered allocation(s) during pool release"
        )
    unreferenced = [
        mapping
        for mapping in gms_client.mappings.values()
        if mapping.allocation_id not in referenced
    ]
    if unreferenced:
        size = sum(mapping.aligned_size for mapping in unreferenced)
        raise RuntimeError(
            f"[GMS] Unregistered storage keeps {len(unreferenced)} allocation(s) "
            f"({size / (1 << 20):.2f} MiB) alive, for example a Parameter held "
            "outside the module tree. No tensor metadata references them, so a "
            "reader could not remap this layout; it is not published"
        )


def _log_copy_out(
    copied: list[tuple[int, tuple[torch.Tensor, ...]]],
    in_tree: set[int],
    stats: GMSCommittedMemoryStats,
) -> None:
    """Log what the writer copied out of GMS, split by module-tree membership.

    In-tree tensors are the module tree's buffers and tensor attributes;
    out-of-tree tensors are held elsewhere (kernel workspaces, caches). A copy
    that contains any in-tree tensor counts as in-tree bytes.
    """
    counts = [0, 0]
    copied_bytes = [0, 0]
    for nbytes, tensors in copied:
        tree = [int(tensor._cdata) in in_tree for tensor in tensors]
        counts[0] += sum(tree)
        counts[1] += len(tree) - sum(tree)
        copied_bytes[0 if any(tree) else 1] += nbytes
    mib = 1 << 20
    logger.info(
        "[GMS] Write mode: copied %d non-Parameter tensors (%.2f MiB) out of "
        "GMS: in-tree %d (%.2f MiB), out-of-tree %d (%.2f MiB); pruned %d "
        "unused allocations (%.2f GiB)",
        sum(counts),
        sum(copied_bytes) / mib,
        counts[0],
        copied_bytes[0] / mib,
        counts[1],
        copied_bytes[1] / mib,
        stats.pruned_count,
        stats.pruned_bytes / (1 << 30),
    )


def _create_meta_model(vllm_config, model_config) -> torch.nn.Module:
    """Create model on meta device for RO mode materialization."""
    from vllm.model_executor.model_loader.utils import (
        initialize_model,
        process_weights_after_loading,
    )
    from vllm.utils.torch_utils import set_default_torch_dtype

    setup_meta_tensor_workaround()
    meta_device = torch.device("meta")

    with set_default_torch_dtype(model_config.dtype):
        with meta_device:
            model = initialize_model(vllm_config=vllm_config, model_config=model_config)

    # vLLM re-ties a checkpoint's redundant lm_head by comparing it with the
    # input embeddings, which needs tensor values. The writer already decided:
    # a re-tied lm_head is published at the embeddings' bytes.
    meta_config = copy.copy(model_config)
    meta_config.word_embeddings_untied_by_checkpoint = False
    with _without_kv_cache_methods(model):
        try:
            process_weights_after_loading(model, meta_config, meta_device)
        except Exception as e:
            # Layers after the failing one, and the model-level hook, would
            # keep their construction-time state next to the writer's
            # post-processed weights, and could serve wrong output.
            raise RuntimeError(
                "[GMS] Read-only attach cannot rebuild this model's layer state: "
                f"weight post-processing on meta tensors failed ({e!r}). A step "
                "of this model's post-processing needs weight values, so the "
                "model cannot attach read-only through GMS; the chained error "
                "shows the step"
            ) from e

    return model


def _raise_if_state_left_on_meta(model: torch.nn.Module, device: torch.device) -> None:
    """Refuse an attach that left model state on meta.

    The writer's loading built every tensor this model holds. A read-only
    engine gets the registered ones from GMS and must rebuild the rest with
    its own post-processing on meta. A tensor still on meta was built by
    neither, and an engine serving with it crashes when it reaches it, or
    reads it through a raw pointer and computes wrong output.
    """
    materialize_empty_meta_tensors(model, device)
    left = find_meta_tensors(model)
    if left:
        raise RuntimeError(
            "[GMS] Read-only attach cannot rebuild this model: "
            f"{len(left)} tensors that the writer's loading built are neither "
            "published in GMS nor rebuilt by post-processing on meta, for "
            f"example {left[:8]}. This model cannot run as a read-only GMS "
            "engine"
        )


def _kv_cache_layers(model: torch.nn.Module) -> list[torch.nn.Module]:
    # vLLM is imported in functions: this module is also imported without it.
    from vllm.model_executor.layers.quantization.kv_cache import BaseKVCacheMethod

    return [
        module
        for module in model.modules()
        if isinstance(getattr(module, "quant_method", None), BaseKVCacheMethod)
    ]


@contextmanager
def _without_kv_cache_methods(model: torch.nn.Module) -> Iterator[None]:
    """Hide KV-cache quant methods from post-processing on meta.

    They read the checkpoint's scale values, which meta tensors do not have,
    and would stop the post-processing of every later layer.
    _rebuild_kv_cache_scales handles those layers after attach.
    """
    hidden = [(module, module.quant_method) for module in _kv_cache_layers(model)]
    for module, _ in hidden:
        del module.quant_method
    try:
        yield
    finally:
        for module, method in hidden:
            module.quant_method = method


# Checkpoint scale placeholders that the writer's post-processing consumes
# (BaseKVCacheMethod and CompressedTensorsKVCacheMethod create_weights).
_KV_SCALE_PLACEHOLDERS = (
    "k_scale",
    "v_scale",
    "q_scale",
    "prob_scale",
    "k_zero_point",
    "v_zero_point",
    "q_zero_point",
)


def _rebuild_kv_cache_scales(model: torch.nn.Module) -> None:
    """Rebuild host-side KV-cache scales from the attached scale tensors.

    The writer folded the checkpoint scales into _k_scale, _v_scale and
    _q_scale and published those; the attention backends also read host
    copies (_k_scale_float, ...), which are not tensors in GMS. vLLM's
    pre-processed-weights mode rebuilds them from the attached tensors.
    """
    from vllm.model_executor.layers.quantization.kv_cache import BaseKVCacheMethod
    from vllm.model_executor.utils import weights_already_processed

    layers = _kv_cache_layers(model)
    with weights_already_processed():
        for layer in layers:
            for name in _KV_SCALE_PLACEHOLDERS:
                placeholder = layer._parameters.get(name)
                if placeholder is not None and placeholder.is_meta:
                    del layer._parameters[name]
            if layer._k_scale.numel() != 1 or layer._v_scale.numel() != 1:
                raise RuntimeError(
                    "[GMS] Read-only attach cannot rebuild per-head KV-cache "
                    "scales: vLLM's pre-processed weights path supports only "
                    "per-tensor scales"
                )
            # The base implementation, not the layer's method: vLLM 0.33's
            # compressed-tensors override has no pre-processed branch, and on
            # vLLM main that branch is exactly this call.
            BaseKVCacheMethod.process_weights_after_loading(layer.quant_method, layer)
    if layers:
        logger.info("[GMS] Rebuilt KV-cache scales for %d attached layers", len(layers))
