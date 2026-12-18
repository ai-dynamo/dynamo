# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Module tensor operations for GPU Memory Service.

This module provides module-level tensor operations:
- Module tensor iteration
- Tensor registration (write path)
- Tensor materialization (read path)
"""

from __future__ import annotations

import logging
import types
from typing import TYPE_CHECKING, Iterator, NamedTuple, Tuple

import torch
from gpu_memory_service.client.torch.tensor import GMSTensorSpec, TensorMetadata

if TYPE_CHECKING:
    from collections.abc import Callable

    from gpu_memory_service.client.memory_manager import GMSClientMemoryManager

logger = logging.getLogger(__name__)


# =============================================================================
# Module Tensor Iteration
# =============================================================================


def _is_accelerator_tensor(t: "torch.Tensor") -> bool:
    """True for CUDA or XPU device tensors (the backends GMS supports)."""
    return t.is_cuda or getattr(t, "is_xpu", False)


def _iter_module_tensors(
    module: torch.nn.Module,
    prefix: str = "",
) -> Iterator[Tuple[str, torch.Tensor, str]]:
    """Iterate over all accelerator (CUDA/XPU) tensors in a module tree.

    Yields (qualified_name, tensor, tensor_type) for:
    - Parameters (tensor_type="parameter")
    - Buffers (tensor_type="buffer")
    - Other tensor attributes like _k_scale (tensor_type="tensor_attr")

    Args:
        module: The nn.Module to iterate.
        prefix: Prefix for qualified names (used in recursion).

    Yields:
        (name, tensor, tensor_type) tuples for each accelerator tensor.
    """
    # Parameters
    for name, param in module._parameters.items():
        if param is not None and _is_accelerator_tensor(param):
            qualified = f"{prefix}{name}" if prefix else name
            yield (qualified, param, "parameter")

    # Buffers
    for name, buf in module._buffers.items():
        if buf is not None and _is_accelerator_tensor(buf):
            qualified = f"{prefix}{name}" if prefix else name
            yield (qualified, buf, "buffer")

    # Other tensor attributes (not params/buffers/submodules)
    skip = (
        set(module._parameters.keys())
        | set(module._buffers.keys())
        | set(module._modules.keys())
    )
    for attr_name in dir(module):
        if attr_name in skip or attr_name.startswith("__"):
            continue
        try:
            attr_val = getattr(module, attr_name, None)
        except Exception:
            continue

        if torch.is_tensor(attr_val) and _is_accelerator_tensor(attr_val):
            qualified = f"{prefix}{attr_name}" if prefix else attr_name
            yield (qualified, attr_val, "tensor_attr")
        elif isinstance(attr_val, (list, tuple)) and attr_val:
            if all(torch.is_tensor(x) and _is_accelerator_tensor(x) for x in attr_val):
                for i, x in enumerate(attr_val):
                    qualified = (
                        f"{prefix}{attr_name}.{i}" if prefix else f"{attr_name}.{i}"
                    )
                    yield (qualified, x, "tensor_attr")

    # Recurse into submodules
    for name, submodule in module._modules.items():
        if submodule is not None:
            subprefix = f"{prefix}{name}." if prefix else f"{name}."
            yield from _iter_module_tensors(submodule, subprefix)


def _resolve_module_attr(
    root: torch.nn.Module, qualified_name: str
) -> Tuple[torch.nn.Module, str]:
    """Resolve a dotted name to (parent_module, leaf_attr).

    Handles ModuleList/Sequential (numeric indices) and ModuleDict (key access).
    """
    parts = qualified_name.split(".")
    mod = root
    for p in parts[:-1]:
        if hasattr(mod, p):
            mod = getattr(mod, p)
        elif hasattr(mod, "__getitem__"):
            try:
                mod = mod[int(p)] if p.isdigit() else mod[p]
            except Exception:
                raise AttributeError(f"Cannot resolve {p!r} in {qualified_name!r}")
        else:
            raise AttributeError(f"Cannot resolve {p!r} in {qualified_name!r}")
    return mod, parts[-1]


# =============================================================================
# Public API - Registration and Materialization
# =============================================================================


class RegisteredTensor(NamedTuple):
    """The tensor and allocation used for a successful metadata write."""

    name: str
    tensor: torch.Tensor
    kind: str
    allocation_id: str


def register_module_tensors(
    gms_client_memory_manager: "GMSClientMemoryManager",
    model: torch.nn.Module,
    *,
    on_register: Callable[[RegisteredTensor], None] | None = None,
) -> set[str]:
    """Register all model tensors into the GMS metadata store.

    Args:
        gms_client_memory_manager: GMS client memory manager in write mode.
        model: PyTorch model to register.
        on_register: Called after each metadata write so the writer can retain
            the exact tensor and allocation it registered.

    Returns:
        Allocation IDs referenced by registered tensors.
    """
    referenced_allocation_ids: set[str] = set()
    for name, tensor, tensor_type in _iter_module_tensors(model):
        ptr = int(tensor.data_ptr())

        # Find allocation containing this tensor
        for va, mapping in gms_client_memory_manager.mappings.items():
            if va <= ptr < va + mapping.aligned_size:
                offset = ptr - va
                meta = TensorMetadata.from_tensor(tensor, tensor_type)
                gms_client_memory_manager.metadata_put(
                    key=name,
                    allocation_id=mapping.allocation_id,
                    offset_bytes=offset,
                    value=meta.to_bytes(),
                )
                referenced_allocation_ids.add(mapping.allocation_id)
                if on_register is not None:
                    on_register(
                        RegisteredTensor(
                            name, tensor, tensor_type, mapping.allocation_id
                        )
                    )
                break
        else:
            # No mapping matched - tensor pointer not in any GMS allocation
            if tensor_type == "parameter":
                # Parameters are model weights - must be in GMS allocations
                raise RuntimeError(f"Tensor {name!r} not found in any GMS allocation")
            # Buffers and tensor_attrs may be dynamically allocated (e.g., KV cache)
            logger.debug(
                "[GMS] Skipping %s %r - not in GMS allocations", tensor_type, name
            )
    return referenced_allocation_ids


def materialize_module_from_gms(
    gms_client_memory_manager: "GMSClientMemoryManager",
    model: torch.nn.Module,
    *,
    device_index: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Materialize model tensors from GMS.

    Args:
        gms_client_memory_manager: GMS client memory manager in read mode.
        model: Model to populate with tensors.
        device_index: CUDA device index.

    Returns:
        (replaced, attached) pairs for every tensor object the attach
        replaced, for :func:`relink_replaced_tensors`.
    """
    specs = GMSTensorSpec.load_all(gms_client_memory_manager)
    replaced: list[tuple[torch.Tensor, torch.Tensor]] = []

    for name, spec in specs.items():
        tensor = spec.materialize(gms_client_memory_manager, device_index)
        mod, attr = _resolve_module_attr(model, name)
        tensor_type = spec.meta.tensor_type

        # Tensor attrs and buffers: clone since they may be mutated
        if tensor_type in ("tensor_attr", "buffer"):
            if (
                tensor_type == "buffer"
                and hasattr(mod, "_buffers")
                and attr in mod._buffers
            ):
                old = mod._buffers[attr]
                new = mod._buffers[attr] = tensor.detach().clone()
            else:
                old = vars(mod).get(attr) if hasattr(mod, "__dict__") else None
                new = tensor.detach().clone()
                setattr(mod, attr, new)
            if torch.is_tensor(old):
                replaced.append((old, new))
            continue

        # Parameters: in-place update or replace meta tensors
        if hasattr(mod, "_parameters") and attr in mod._parameters:
            param = mod._parameters[attr]
            if param is not None:
                if param.shape != tensor.shape or param.dtype != tensor.dtype:
                    raise RuntimeError(
                        f"Shape/dtype mismatch for {name}: "
                        f"param={tuple(param.shape)}/{param.dtype}, "
                        f"gms={tuple(tensor.shape)}/{tensor.dtype}"
                    )
                if param.is_meta or param.device != tensor.device:
                    new_param = torch.nn.Parameter(
                        tensor, requires_grad=param.requires_grad
                    )
                    mod._parameters[attr] = new_param
                    replaced.append((param, new_param))
                else:
                    param.data = tensor
                continue

        # Fallback: set as attribute
        setattr(mod, attr, tensor)

    # Check for meta tensors and warn
    meta_tensors = [n for n, p in model.named_parameters() if p.is_meta]
    meta_tensors += [n for n, b in model.named_buffers() if b.is_meta]
    if meta_tensors:
        logger.warning(
            "[GMS] %d meta tensors not in metadata: %s",
            len(meta_tensors),
            meta_tensors[:10],
        )
    return replaced


# =============================================================================
# Read-only attach checks
#
# A read-only engine builds its model on meta and gets the tensors the writer
# registered from GMS. Anything else the writer's loading produced must be
# rebuilt by the reader's own post-processing. These helpers walk the state
# that modules hold (their __dict__, and the plain objects, lists, tuples and
# dicts inside it: quant methods, kernels, routers) to find what the attach
# left behind. The walk reads instance dicts only, so properties never run.
# =============================================================================

# Deep enough for module -> quant method -> kernel -> container -> tensor.
_ATTACH_WALK_DEPTH = 6

# Objects from these packages hold no model state the attach can rebuild.
_ATTACH_WALK_SKIP_PREFIXES = ("torch.", "vllm.config", "transformers.")

_ATTACH_WALK_SKIP_TYPES = (
    type,
    types.ModuleType,
    types.FunctionType,
    types.MethodType,
    types.BuiltinFunctionType,
)


class _Slot:
    """Where the walk found a value, so that it can be replaced.

    A key of a dict, list or instance __dict__; or an index into a tuple,
    replaced by rebuilding the tuple in its own slot.
    """

    __slots__ = ("container", "key", "tuple_slot")

    def __init__(self, container, key, tuple_slot: "_Slot | None" = None):
        self.container = container
        self.key = key
        self.tuple_slot = tuple_slot

    def get(self):
        if self.tuple_slot is None:
            return self.container[self.key]
        return self.tuple_slot.get()[self.key]

    def set(self, value) -> None:
        if self.tuple_slot is None:
            self.container[self.key] = value
            return
        current = self.tuple_slot.get()
        items = list(current)
        items[self.key] = value
        is_named = hasattr(type(current), "_fields")
        self.tuple_slot.set(type(current)(*items) if is_named else tuple(items))


def _walk_held_state(
    model: torch.nn.Module,
) -> Iterator[Tuple[str, torch.Tensor, "_Slot | None"]]:
    """Yield (path, tensor, slot) for every tensor that modules hold.

    ``slot`` is None where the tensor cannot be replaced: inside a set, or
    inside a tuple that is itself held where it cannot be replaced.
    """
    visited: set[int] = set()

    def visit(path: str, value, slot: "_Slot | None", depth: int):
        if torch.is_tensor(value):
            yield path, value, slot
            return
        if depth >= _ATTACH_WALK_DEPTH or isinstance(value, torch.nn.Module):
            return  # modules are walked from named_modules()
        if isinstance(value, (list, tuple, dict, set, frozenset)):
            if id(value) in visited:
                return
            visited.add(id(value))
            for key, item in list(
                value.items() if isinstance(value, dict) else enumerate(value)
            ):
                if isinstance(value, (dict, list)):
                    item_slot = _Slot(value, key)
                elif isinstance(value, tuple) and slot is not None:
                    item_slot = _Slot(None, key, tuple_slot=slot)
                else:
                    item_slot = None
                label = f"[{key!r}]" if isinstance(value, dict) else f"[{key}]"
                yield from visit(f"{path}{label}", item, item_slot, depth + 1)
            return
        if isinstance(value, _ATTACH_WALK_SKIP_TYPES):
            return
        if type(value).__module__.startswith(_ATTACH_WALK_SKIP_PREFIXES):
            return
        state = getattr(value, "__dict__", None)
        if not isinstance(state, dict) or id(value) in visited:
            return
        visited.add(id(value))
        for key, item in list(state.items()):
            yield from visit(f"{path}.{key}", item, _Slot(state, key), depth + 1)

    for name, module in model.named_modules():
        base = name or "<model>"
        for table in ("_parameters", "_buffers"):
            for key, item in list(vars(module)[table].items()):
                if item is not None:
                    yield f"{base}.{key}", item, _Slot(vars(module)[table], key)
        for key, item in list(vars(module).items()):
            if key not in ("_parameters", "_buffers", "_modules"):
                yield from visit(f"{base}|{key}", item, _Slot(vars(module), key), 0)


def relink_replaced_tensors(
    model: torch.nn.Module,
    replaced: list[tuple[torch.Tensor, torch.Tensor]],
) -> int:
    """Point every other holder of a replaced tensor at its attached tensor.

    Construction can hand a parameter to a second owner (for example an MoE
    router keeps the gate's score-correction bias). The attach replaces the
    module's meta parameter with the GMS tensor, so the second owner would
    keep the meta one. Returns the number of references updated.
    """
    by_id = {id(old): (old, new) for old, new in replaced}
    relinked = 0
    for _, tensor, slot in list(_walk_held_state(model)):
        pair = by_id.get(id(tensor))
        if pair is None or pair[0] is not tensor or slot is None:
            continue
        slot.set(pair[1])
        relinked += 1
    return relinked


def materialize_empty_meta_tensors(model: torch.nn.Module, device: torch.device) -> int:
    """Create zero-element meta tensors on ``device``.

    They hold no data, so GMS has nothing to publish for them (for example
    buffers sized by a feature that is off, or KV-cache placeholders that
    the engine binds later). Returns the number created.
    """
    created = 0
    for _, tensor, slot in list(_walk_held_state(model)):
        if not (tensor.is_meta and tensor.numel() == 0) or slot is None:
            continue
        empty = torch.empty_like(tensor, device=device)
        if isinstance(tensor, torch.nn.Parameter):
            empty = torch.nn.Parameter(empty, requires_grad=tensor.requires_grad)
        slot.set(empty)
        created += 1
    return created


def find_meta_tensors(model: torch.nn.Module) -> list[str]:
    """Paths of tensors still on meta anywhere in the state modules hold."""
    return [path for path, tensor, _ in _walk_held_state(model) if tensor.is_meta]


def rebind_nonparameter_tensors(
    gms_client_memory_manager: "GMSClientMemoryManager",
    model: torch.nn.Module,
    *,
    retain_gms_tensors: list[torch.Tensor] | None = None,
) -> int:
    """Re-bind GMS-resident non-parameter tensors to private clones.

    The publisher builds the whole model inside the GMS memory pool, so
    buffers and tensor attributes (fp8 KV scales, quantization ranges, ...)
    land in the same committed allocations as the weights, which are
    remapped read-only after publish. Unlike parameters, these tensors can
    be written after load (for example ``init_fp8_kv_scales`` on wake),
    which faults on the read-only mapping. Cloning them into ordinary CUDA
    memory gives the publisher the same binding semantics importers get
    from ``materialize_module_from_gms``: parameters stay on the shared
    read-only mapping, everything else is private and writable. The GMS
    copies stay registered so importers can still materialize from them.

    Must run before CUDA graph capture: the clones live at new addresses.

    Returns the number of bytes rebound, i.e. how much memory is duplicated
    between the read-only GMS copies and the private clones.

    If ``retain_gms_tensors`` is provided, the original GMS-backed tensors
    are appended to it. A deferred writer that rebinds before commit must
    keep those references alive so the underlying GMS pool allocations are
    not freed before the layout is published.
    """
    mappings = gms_client_memory_manager.mappings
    rebound_bytes = 0
    for name, tensor, tensor_type in list(_iter_module_tensors(model)):
        if tensor_type == "parameter":
            continue
        ptr = int(tensor.data_ptr())
        if not any(
            va <= ptr < va + mapping.aligned_size for va, mapping in mappings.items()
        ):
            # Allocated outside the GMS pool; already private.
            continue

        mod, attr = _resolve_module_attr(model, name)
        if (
            tensor_type == "buffer"
            and hasattr(mod, "_buffers")
            and attr in mod._buffers
        ):
            mod._buffers[attr] = tensor.detach().clone()
        elif attr.isdigit() and not isinstance(mod, torch.nn.Module):
            # Element of a tensor list/tuple attribute.
            if isinstance(mod, list):
                mod[int(attr)] = tensor.detach().clone()
            elif isinstance(mod, tuple):
                # Tuples are immutable: rebuild the tuple on its owner.
                container_name, _ = name.rsplit(".", 1)
                owner, container_attr = _resolve_module_attr(model, container_name)
                if isinstance(getattr(type(owner), container_attr, None), property):
                    # Read-only derived attribute; the underlying tensors
                    # are iterated (and rebound) separately.
                    logger.debug("[GMS] Skipping property attribute %r", name)
                    continue
                elements = list(mod)
                elements[int(attr)] = tensor.detach().clone()
                setattr(owner, container_attr, tuple(elements))
            else:
                logger.debug("[GMS] Cannot rebind container element %r", name)
                continue
        else:
            if isinstance(getattr(type(mod), attr, None), property):
                # Read-only derived attribute; the underlying tensor is
                # iterated (and rebound) separately.
                logger.debug("[GMS] Skipping property attribute %r", name)
                continue
            setattr(mod, attr, tensor.detach().clone())
        if retain_gms_tensors is not None:
            retain_gms_tensors.append(tensor)
        rebound_bytes += tensor.numel() * tensor.element_size()

    return rebound_bytes
