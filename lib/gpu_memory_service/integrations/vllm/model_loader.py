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

import gc
import logging
import os
import threading
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable, Iterator

import torch
from gpu_memory_service.client.torch.allocator import (
    get_or_create_gms_client_memory_manager,
    gms_use_mem_pool,
    raise_if_gms_allocator_failed,
    release_gms_mem_pool,
)
from gpu_memory_service.client.torch.module import (
    RegisteredTensor,
    materialize_module_from_gms,
    register_module_tensors,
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


@dataclass(frozen=True)
class _RegisteredStorage:
    """Retaining the storage prevents a free on replacement, but not on resize_."""

    storage: torch.UntypedStorage
    ptr: int
    nbytes: int
    name: str = ""

    def check_backing(self) -> None:
        if self.storage.data_ptr() != self.ptr or self.storage.nbytes() != self.nbytes:
            raise RuntimeError(
                f"[GMS] Registered storage of {self.name!r} changed before publication"
            )


@dataclass(frozen=True)
class _PendingWrite:
    """Keep the lease and the registered backing together until commit."""

    client: GMSClientMemoryManager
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
) -> None:
    global _last_imported_weights_bytes, _last_model_memory_usage_offset_bytes
    global _pending_write

    if has_pending_gms_write():
        raise RuntimeError("A GMS write is already awaiting publication")
    _pending_write = _PendingWrite(gms_client, owners, stats.committed_bytes)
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
        for owner in pending.owners:
            owner.check_backing()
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
            check_gms_supported(vllm_config)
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


def check_gms_supported(vllm_config) -> None:
    """Refuse, before GMS is connected, what no GMS engine can serve.

    - EPLB rearranges expert weights in place. Published weights are mapped
      read-only in every engine, the writer included, so each engine would
      fault at its first rearrangement.
    - A draft model (EAGLE, MTP, a separate draft) loads through the same
      loader as the target. GMS publishes one model per worker: the writer
      fails with a second pending write, and a reader cannot tell the two
      apart.
    """
    if vllm_config.parallel_config.enable_eplb:
        raise RuntimeError(
            "GMS weights are read-only once published, and EPLB moves experts "
            "in place: disable --enable-eplb (a static "
            "--expert-placement-strategy is supported)"
        )
    speculative = vllm_config.speculative_config
    if speculative is not None and _loads_draft_model(speculative):
        raise RuntimeError(
            f"speculative decoding with method {speculative.method!r} loads a "
            "draft model through the same loader as the target, and GMS "
            "publishes one model per worker: run without speculative decoding, "
            "or with a method that loads no draft model (such as ngram, "
            "ngram_gpu or suffix)"
        )


def _loads_draft_model(speculative) -> bool:
    """Whether vLLM loads a separate draft model for this speculative config.

    vLLM gives every speculator that loads no draft model (ngram, suffix, a
    draft-free custom speculator) either no draft config or the target's own
    config. Speculators with a draft (EAGLE, MTP, a separate draft, hidden
    state extraction) get a draft config of their own, which vLLM loads with
    the target's loader. Checking that, not the method name, also covers
    custom speculators, whose `method` vLLM sets to the built-in method they
    are based on, or None.
    """
    draft = speculative.draft_model_config
    return draft is not None and draft is not speculative.target_model_config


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
        materialize_module_from_gms(gms_client, model, device_index=device_index)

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
    # Everything allocated in the weight pool is younger than this object.
    heap_probe: list[object] = []

    # Loading is for inference. Do not record a graph for derived weights
    # (casts, clones, scales): it would keep their inputs alive.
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
        heap_probe=heap_probe,
    )
    _store_pending_gms_write(gms_client, stats, rebound_bytes, owners)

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


def _register_and_release_pool(
    gms_client: "GMSClientMemoryManager",
    model: torch.nn.Module,
    *,
    mx_exports: Iterable[torch.Tensor] = (),
    heap_probe: object | None = None,
) -> tuple[GMSCommittedMemoryStats, int, list[_RegisteredStorage]]:
    """Register once, move writable tensors out and release the weight pool.

    ``heap_probe`` is a GC-tracked object created before anything was
    allocated in the weight pool. It defaults to the model.
    """
    owners: dict[int, _RegisteredStorage] = {}
    read_only: dict[int, torch.Tensor] = {}
    in_tree: set[int] = set()

    def retain(entry: RegisteredTensor) -> None:
        # A second module walk may see a different tensor from a property.
        tensor = entry.tensor
        if isinstance(tensor, torch.nn.Parameter):
            # Copy-out never moves a Parameter, however the module holds it
            # (one in a plain list registers as "tensor_attr"). Count tied
            # weights once and exclude parameters outside GMS.
            read_only[tensor._cdata] = tensor
        else:
            in_tree.add(int(tensor._cdata))
        storage = tensor.untyped_storage()
        if storage._cdata not in owners:
            owners[storage._cdata] = _RegisteredStorage(
                storage, storage.data_ptr(), storage.nbytes(), entry.name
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
    # gc.freeze() moves objects out of the heap that the scan below walks.
    # vLLM freezes its startup heap before loading, which hides nothing that
    # lives in the weight pool. A later freeze does (Dynamo's benchmark GC
    # policy freezes every minute): the probe is then hidden too. Only then
    # make the heap visible for the scan, and restore the frozen state. A
    # freeze that lands during the scan hides tensors again; the checks below
    # then fail the write.
    probe = model if heap_probe is None else heap_probe
    hidden = not any(obj is probe for obj in gc.get_objects())
    if hidden:
        gc.unfreeze()
    try:
        # One full collection serves both steps: the heap scan must not find
        # dead cyclic tensors, and their blocks must be free when the pool is
        # dropped.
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
            # Tensors that modules hold move even if a freeze hides them.
            known_tensors=_held_non_parameters(model),
        )
    finally:
        if hidden:
            gc.freeze()
    torch_device().synchronize(gms_client.device)
    # Only the retained storage wrapper, distinct Parameters and read-only MX
    # exports should still own a registered storage after copy-out. Anything
    # else is a tensor the scan did not find; publishing would leave it in
    # read-only memory.
    retained_counts = Counter(t.untyped_storage()._cdata for t in read_only.values())
    for key, owner in owners.items():
        owner.check_backing()
        if torch._C._storage_Use_Count(key) > 1 + retained_counts[key]:
            raise RuntimeError(
                f"[GMS] A live alias still shares the registered storage of "
                f"{owner.name!r} after copy-out. The heap scan did not find it: "
                "check for a gc.freeze() during loading or a tensor that only "
                "native code holds"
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
    # storage. A matching block start does not prove that the writer owns it.
    for owner in owners.values():
        if not owner.storage.resizable():
            raise RuntimeError(
                f"[GMS] Cannot publish non-resizable storage in the weight pool "
                f"({owner.name!r}). Check for borrowed buffers or weights "
                "imported through DLPack"
            )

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

    try:
        process_weights_after_loading(model, model_config, meta_device)
    except Exception as e:
        logger.debug("[GMS] Post-processing on meta tensors: %s", e)

    return model
