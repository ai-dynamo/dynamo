# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Move non-Parameter tensors out of GMS storage before weight publication.

Dynamo Snapshot invokes this copy while a whole engine is paused, before GMS
publishes and unmaps its weights. Restore preserves the same Python/Torch process
state, TensorImpls, post-partition StorageImpl graph, layouts, allocation IDs,
and CUDA VA reservations. Model construction, loading, and this copy do not run
again after restore. The rank-local GMS sidecar survives separately and retains
committed weight backing. Copies made with Torch's default allocator are
ordinary process-owned Snapshot state. KV physical backing and contents are not
retained; fresh backing is mapped at preserved VAs.

One GMS source storage may contain Parameters and other tensor views::

    before
    GMS storage: [0-------------63]
                  |Parameter|
                       |view A------|
                            |view B|
                                          |view C|

    after
    GMS RO:      [0-------------63]
                  |Parameter|
    default #1:       [view A------]
                          [view B]       (overlap and relative offsets preserved)
    default #2:                            [view C]

Mixed Parameter/non-Parameter aliasing is deliberately severed. Each overlapping
connected component of non-empty bounding storage byte ranges gets one compact
copy; disjoint ranges get separate storage. A copied component may rebase its
absolute storage offset, but relative aliases and offsets within it are preserved.
"""

from __future__ import annotations

import gc
import math
from bisect import bisect_right
from collections.abc import Collection, Iterable
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from gpu_memory_service.v1.client.mapping import LocalMapping


def tensor_storage_byte_bounds(tensor: torch.Tensor) -> tuple[int, int]:
    """Return the bounding storage-relative byte range touched by a tensor."""
    element_size = int(tensor.element_size())
    start = int(tensor.storage_offset())
    end = start
    for size, stride in zip(tensor.shape, tensor.stride(), strict=True):
        extent = (int(size) - 1) * int(stride)
        start += min(extent, 0)
        end += max(extent, 0)
    return start * element_size, (end + 1) * element_size


def _rebind(
    tensors: list[torch.Tensor],
    storage: torch.UntypedStorage,
    source_start: int,
) -> None:
    with torch.inference_mode():
        for tensor in tensors:
            tensor.set_(
                storage,
                (
                    int(tensor.storage_offset())
                    - source_start // int(tensor.element_size())
                ),
                tuple(tensor.shape),
                tuple(tensor.stride()),
            )


def _clone_storage_spans_and_rebind_tensors(
    tensors: Iterable[torch.Tensor],
    copied: list[tuple[int, tuple[torch.Tensor, ...]]] | None = None,
) -> int:
    """Copy overlapping storage spans while preserving TensorImpls and aliases.

    With ``copied``, appends ``(bytes, tensors)`` for every copy made
    (zero-element tensors are rebound to an empty copy of 0 bytes).
    """
    by_storage: dict[int, tuple[torch.UntypedStorage, dict[int, torch.Tensor]]] = {}
    for tensor in tensors:
        storage = tensor.untyped_storage()
        _, objects = by_storage.setdefault(int(storage._cdata), (storage, {}))
        objects[int(tensor._cdata)] = tensor

    copied_bytes = 0
    for storage, objects_by_id in by_storage.values():
        objects = list(objects_by_id.values())
        zero_elements = [tensor for tensor in objects if not tensor.numel()]
        if zero_elements:
            target = torch.empty(
                0,
                dtype=torch.uint8,
                device=storage.device,
            ).untyped_storage()
            _rebind(zero_elements, target, 0)
            if copied is not None:
                copied.append((0, tuple(zero_elements)))

        groups: list[tuple[int, int, list[torch.Tensor]]] = []
        spans = [
            (*tensor_storage_byte_bounds(tensor), tensor)
            for tensor in objects
            if tensor.numel()
        ]
        for start, end, tensor in sorted(spans, key=lambda item: (item[0], item[1])):
            if groups and start < groups[-1][1]:
                group_start, group_end, group_tensors = groups[-1]
                group_tensors.append(tensor)
                groups[-1] = (group_start, max(group_end, end), group_tensors)
            else:
                groups.append((start, end, [tensor]))

        for start, end, group_tensors in groups:
            alignment = math.lcm(
                *(int(tensor.element_size()) for tensor in group_tensors)
            )
            source_start = start // alignment * alignment
            source = torch.empty(
                0,
                dtype=torch.uint8,
                device=storage.device,
            ).set_(
                storage,
                source_start,
                (end - source_start,),
                (1,),
            )
            target_storage = source.clone().untyped_storage()
            copied_bytes += int(target_storage.nbytes())
            _rebind(group_tensors, target_storage, source_start)
            if copied is not None:
                copied.append((int(target_storage.nbytes()), tuple(group_tensors)))
    return copied_bytes


def _tensor_types() -> dict[int, type]:
    """Keep tensor classes alive so their IDs cannot be reused during the scan."""
    types = {id(torch.Tensor): torch.Tensor}
    pending = [torch.Tensor]
    while pending:
        for subclass in type.__subclasses__(pending.pop()):
            if id(subclass) not in types:
                types[id(subclass)] = subclass
                pending.append(subclass)
    return types


def _iter_live_tensors(
    models: Iterable[object], known_tensors: Iterable[torch.Tensor] = ()
):
    for model in models:
        yield from model.parameters()
    # Compare identities without hashing arbitrary (possibly unhashable) classes.
    tensor_types = _tensor_types()
    for value in gc.get_objects():
        if id(type(value)) in tensor_types and value.layout is torch.strided:
            yield value
    # gc.get_objects() omits objects that gc.freeze() moved out of the heap.
    for value in known_tensors:
        if value.layout is torch.strided:
            yield value


def _discover_live_tensors(
    models: Iterable[object], known_tensors: Iterable[torch.Tensor] = ()
) -> list[tuple[torch.Tensor, bool]]:
    objects: dict[int, tuple[torch.Tensor, bool]] = {}
    # Reading layout or _cdata through a subclass such as ShardedTensor can
    # dispatch to unsupported distributed operations on an unrelated tensor.
    with torch._C.DisableTorchFunctionSubclass():
        for tensor in _iter_live_tensors(models, known_tensors):
            tensor_id = int(tensor._cdata)
            tensor_object = objects.get(tensor_id)
            if tensor_object is None:
                objects[tensor_id] = (
                    tensor,
                    isinstance(tensor, torch.nn.Parameter),
                )
            elif isinstance(tensor, torch.nn.Parameter):
                objects[tensor_id] = (tensor_object[0], True)
    return list(objects.values())


def _storage_bounds(tensor: torch.Tensor) -> tuple[int, int] | None:
    if torch.nn.parameter.is_lazy(tensor):
        return None
    try:
        # An unrelated subclass can decline untyped_storage() just as it
        # can decline layout or _cdata during discovery.
        with torch._C.DisableTorchFunctionSubclass():
            storage = tensor.untyped_storage()
        if storage.device.type == "meta":
            # Meta tensors, and FakeTensors left alive by torch.compile, have
            # no device storage. Torch warns on a FakeTensor's data_ptr().
            return None
        start = int(storage.data_ptr())
        return start, start + int(storage.nbytes())
    except (RuntimeError, NotImplementedError):
        # FakeTensors on Torch versions that raise, and wrapper subclasses
        # without real storage (FunctionalTensor, functorch TensorWrapper).
        return None


def _containing_mapping(
    tensor: torch.Tensor,
    mappings: tuple[LocalMapping, ...],
    mapping_bases: tuple[int, ...],
) -> LocalMapping | None:
    bounds = _storage_bounds(tensor)
    if bounds is None:
        return None
    storage_start, storage_end = bounds
    index = bisect_right(mapping_bases, storage_start) - 1
    if index < 0:
        return None
    mapping = mappings[index]
    # A tensor may span slabs that are mapped back to back.
    end = mapping.base + mapping.aligned_size
    while storage_end > end and index + 1 < len(mappings):
        index += 1
        if mappings[index].base != end:
            return None
        end = mappings[index].base + mappings[index].aligned_size
    if storage_end <= end:
        return mapping
    return None


def _reject_cross_storage_aliases(tensors: list[torch.Tensor]) -> None:
    """A DLPack import can wrap the same bytes in a second StorageImpl."""
    spans = []
    for tensor in tensors:
        if tensor.numel():
            storage = tensor.untyped_storage()
            base = storage.data_ptr()
            start, end = tensor_storage_byte_bounds(tensor)
            spans.append((base + start, base + end, storage._cdata))

    previous_end = 0
    previous_storage = None
    for start, end, storage_id in sorted(spans):
        if start < previous_end and storage_id != previous_storage:
            raise RuntimeError(
                "Overlapping tensors use distinct storages. Copying them "
                "independently would break their alias"
            )
        previous_end = max(previous_end, end)
        previous_storage = storage_id


def copy_non_parameter_tensors_to_default_allocator(
    models: Iterable[object],
    mappings: tuple[LocalMapping, ...],
    *,
    collect_garbage: bool = True,
    copied: list[tuple[int, tuple[torch.Tensor, ...]]] | None = None,
    known_tensors: Iterable[torch.Tensor] = (),
    read_only_tensor_ids: Collection[int] = (),
    reject_cross_storage_aliases: bool = False,
) -> tuple[int, int]:
    """Copy live non-Parameters out of GMS and return span/copy byte counts.

    ``collect_garbage=False`` skips the full garbage collection for a caller
    that has just run one. ``copied`` receives ``(bytes, tensors)`` per copy.
    ``known_tensors`` are considered in addition to the heap scan, which
    cannot see objects frozen by ``gc.freeze()``.
    ``read_only_tensor_ids`` identifies exported TensorImpls by ``_cdata``.
    Other tensors sharing their storage still move.
    ``reject_cross_storage_aliases`` fails before rebinding if non-Parameter
    byte ranges overlap across independently wrapped storages.
    """
    if collect_garbage:
        gc.collect()
    mappings = tuple(sorted(mappings, key=lambda mapping: mapping.base))
    mapping_bases = tuple(mapping.base for mapping in mappings)
    retained_parameter_spans: list[tuple[int, int]] = []
    non_parameters: list[torch.Tensor] = []
    for tensor, is_parameter in _discover_live_tensors(models, known_tensors):
        if _containing_mapping(tensor, mappings, mapping_bases) is None:
            continue
        if not is_parameter:
            if tensor._cdata not in read_only_tensor_ids:
                non_parameters.append(tensor)
            continue
        if tensor.numel():
            storage_start = int(tensor.untyped_storage().data_ptr())
            start, end = tensor_storage_byte_bounds(tensor)
            retained_parameter_spans.append(
                (storage_start + start, storage_start + end)
            )

    parameter_span_bytes = 0
    retained_end = 0
    for start, end in sorted(retained_parameter_spans):
        parameter_span_bytes += max(end - max(start, retained_end), 0)
        retained_end = max(retained_end, end)
    if reject_cross_storage_aliases:
        _reject_cross_storage_aliases(non_parameters)
    copied_out_bytes = _clone_storage_spans_and_rebind_tensors(non_parameters, copied)
    return parameter_span_bytes, copied_out_bytes


def unused_live_blocks(
    pool: torch.cuda.MemPool,
    models: Iterable[object],
) -> list[tuple[int, int]]:
    """Return ``(address, size)`` of live pool blocks no live tensor uses.

    Run after the copy-out: a block left without a tensor was allocated by
    native code, which the copy-out cannot move.
    """
    gc.collect()
    tensor_storages = {
        bounds[0]
        for tensor, _ in _discover_live_tensors(models)
        if (bounds := _storage_bounds(tensor)) is not None
    }
    return [
        (int(block["address"]), int(block["size"]))
        for segment in pool.snapshot()
        for block in segment["blocks"]
        if block["state"] == "active_allocated"
        and int(block["address"]) not in tensor_storages
    ]
