# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reader side: attach a model read-only from GMS and apply the load diff.

1. Fetch the descriptor; refuse a different identity or different sources.
2. Construct the model on meta. Check module classes and expert routing, and
   drop the parameters that the writer's loading deleted.
3. Attach the GMS tensors. Parameters alias the read-only weights; buffers and
   tensor attributes are private copies, because the engine writes them.
4. Rebuild Python-side objects with each quant method's
   ``process_weights_after_loading`` under vLLM's
   ``weights_already_processed()``, which skips the tensor rewrites.
5. Apply the diff and verify. Anything loading created that the reader does
   not have, a rebuilt value that differs from the writer's, or a tensor left
   on meta fails the load. There is no fallback: a read-only engine has no
   weights of its own to post-process.

Imports vLLM; the GMS model loader imports this module only in load-diff mode.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch
from gpu_memory_service.client.torch.module import (
    _resolve_module_attr,
    find_meta_tensors,
    materialize_empty_meta_tensors,
    relink_replaced_tensors,
)
from gpu_memory_service.client.torch.tensor import GMSTensorSpec
from gpu_memory_service.common.vmm import get_vmm_device_type
from gpu_memory_service.integrations.vllm.load_diff import descriptor
from gpu_memory_service.integrations.vllm.load_diff.state import Signer, apply, owners
from gpu_memory_service.integrations.vllm.load_diff.writer import module_row
from gpu_memory_service.integrations.vllm.patches import expert_maps_on
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.model_loader.utils import initialize_model
from vllm.model_executor.utils import weights_already_processed
from vllm.utils.torch_utils import set_default_torch_dtype

if TYPE_CHECKING:
    from gpu_memory_service.client.memory_manager import GMSClientMemoryManager

logger = logging.getLogger(__name__)


def restore(
    manager: "GMSClientMemoryManager", vllm_config, model_config, device_index: int
) -> torch.nn.Module:
    """Build the model and attach it read-only from the writer's descriptor."""
    published = descriptor.get(manager)
    descriptor.check_match(
        published["identity"],
        descriptor.identity(vllm_config, model_config),
        "identity",
    )
    # Before construction: a source mismatch is cheap to find here.
    sources = published["sources"]
    descriptor.check_match(sources, descriptor.source_hashes(sources), "source")

    device = torch.device(get_vmm_device_type().value, device_index)
    with expert_maps_on(device), set_default_torch_dtype(model_config.dtype):
        with torch.device("meta"):
            model = initialize_model(vllm_config=vllm_config, model_config=model_config)
    modules = dict(model.named_modules())
    _check_modules(modules, published["modules"])
    registered = _attach(manager, model, published, device_index)
    unrebuilt = _rebuild(modules)
    _check_derived(model, registered)
    _materialize_empty(model, device)
    report = apply(model, published["final"], published["changed"])
    differ = _check_unrebuilt(modules, unrebuilt, published["unrebuilt"])
    loaded_sources = set(sources) | descriptor.source_modules(model)
    descriptor.check_match(sources, descriptor.source_hashes(loaded_sources), "source")

    for name, module in modules.items():
        params = {k for k, v in module._parameters.items() if v is not None}
        if params != set(published["modules"][name]["params"]):
            raise RuntimeError(f"Load-diff parameter schema mismatch: {name}")
        if hasattr(module, "update_param_tp_status"):
            module.update_param_tp_status()
    still_meta = _remaining_meta(model, device)

    logger.info("[GMS] load diff: %s", report.summary())
    if unrebuilt:
        logger.info(
            "[GMS] load diff: %d quant methods have no pre-processed path; kept "
            "as constructed plus the diff and checked against the writer: %s",
            len(unrebuilt),
            sorted({type(_quant_method(modules[n])).__name__ for n in unrebuilt}),
        )
    if registered:
        logger.info(
            "[GMS] load diff: %d parameters that loading registered are private "
            "copies (%.2f MiB)",
            len(registered),
            sum(t.numel() * t.element_size() for _, t in registered) / (1 << 20),
        )
    if report.nondeterministic:
        logger.info(
            "[GMS] load diff: %d values differ from the writer's where loading "
            "did not change them; kept: %s",
            len(report.nondeterministic),
            report.nondeterministic[:10],
        )
    logger.debug(
        "[GMS] load diff: applied %s, restored %s, linked %s, deleted %s",
        report.applied,
        report.restored,
        report.linked,
        report.deleted,
    )
    if report.fatal or still_meta or differ:
        raise RuntimeError(
            "Load-diff attach could not reproduce what the writer's loading "
            f"created: owners {report.missing_owners[:5]}, objects "
            f"{report.missing_objects[:10]}, tensors {report.missing_tensors[:10]}, "
            f"conflicts {report.conflicts[:10]}, unapplied tokens "
            f"{report.unapplied_tokens[:10]}, still on meta {still_meta[:10]}, "
            f"quant methods not rebuilt whose state differs {differ[:10]}"
        )
    return model.eval()


def _check_modules(modules: dict, published: dict) -> None:
    """Same modules, classes and expert routing as the writer; drop the
    parameters that the writer's loading deleted."""
    if set(modules) != set(published):
        extra = sorted(set(modules) ^ set(published))
        raise RuntimeError(f"Load-diff module schema mismatch: {extra[:10]}")
    for name, module in modules.items():
        row, mine = published[name], module_row(module)
        for key in ("cls", "quant", "impl", "routing"):
            if row[key] != mine[key]:
                raise RuntimeError(
                    f"Load-diff module mismatch at {name!r}: {key} "
                    f"{row[key]!r} (writer) != {mine[key]!r} (reader)"
                )
        for key in mine["params"]:
            if key not in row["params"]:
                del module._parameters[key]


def _current(owner, key: str):
    if isinstance(owner, (list, tuple)):
        return owner[int(key)]
    # Absent until attach for buffers that the writer's loading registered.
    return getattr(owner, key, None)


def _attach(
    manager, model: torch.nn.Module, published: dict, device_index: int
) -> list[tuple[str, torch.Tensor]]:
    """Attach the published tensors; return (name, published tensor) for each
    parameter that loading registered, which the reader holds as a private copy."""
    specs = GMSTensorSpec.load_all(manager)
    aliases = published["aliases"]
    if set(specs) != set(aliases):
        extra = sorted(set(specs) ^ set(aliases))
        raise RuntimeError(f"Load-diff tensor schema mismatch: {extra[:10]}")
    # As the default attach does: with bulk import on, import every referenced
    # allocation in one call before any tensor is bound, and materialize below
    # reuses the mappings. A manager without bulk import maps one allocation per
    # tensor in materialize.
    if getattr(manager, "bulk_import", False):
        manager.import_allocations(spec.allocation_id for spec in specs.values())
    # A name the writer registered as a parameter makes its whole alias
    # group one parameter, whichever name comes first.
    parameters = {
        aliases[name]
        for name, spec in specs.items()
        if spec.meta.tensor_type == "parameter"
    }
    attached, derived, registered_by_loading, replaced = {}, [], [], []
    # Not inference_mode: the engine later writes private tensors in place.
    with torch.no_grad():
        for name, spec in specs.items():
            owner, key = _resolve_module_attr(model, name)
            tensor = attached.get(aliases[name])
            if tensor is None:
                current = _current(owner, key)
                as_parameter = aliases[name] in parameters
                if as_parameter and current is None:
                    # Registered by the writer's loading, so derived from the
                    # weights: the rebuild recomputes it, and vLLM refills such
                    # parameters in place, which a read-only mapping refuses.
                    source = spec.materialize(manager, device_index)
                    tensor = torch.nn.Parameter(source.clone(), requires_grad=False)
                    registered_by_loading.append((name, source))
                else:
                    tensor = _materialize(
                        manager, spec, current, name, device_index, as_parameter
                    )
                attached[aliases[name]] = tensor
                if torch.is_tensor(current) and current is not tensor:
                    replaced.append((current, tensor))
            if isinstance(owner, list):
                owner[int(key)] = tensor
            elif isinstance(owner, tuple):
                if owner[int(key)] is not tensor:
                    _replace_in_tuple(model, name, tensor)
            elif spec.meta.tensor_type == "parameter":
                owner._parameters[key] = tensor
            elif spec.meta.tensor_type == "buffer" or key in owner._buffers:
                # Includes buffers that the writer's loading registered.
                owner._buffers[key] = tensor
            elif _read_only_property(owner, key):
                # Derived from a tensor attached under its own name (e.g.
                # MoERunner.expert_map); checked once everything is attached.
                derived.append((name, owner, key, tensor))
            elif isinstance(owner, torch.nn.Module) and key in vars(owner):
                # A plain attribute stays plain, also when it holds another
                # module's parameter (vLLM's routed experts keep the gate's
                # hash_indices_table); setattr would register it, and fail.
                vars(owner)[key] = tensor
            else:
                setattr(owner, key, tensor)
    for name, owner, key, tensor in derived:
        if _current(owner, key) is not tensor:
            raise RuntimeError(f"Load-diff read-only attribute mismatch: {name}")
    _check_storage_aliases(model, published)
    # Holders the descriptor does not describe (an MoE router keeps the gate's
    # bias from construction) still hold the meta tensors attach replaced.
    relinked = relink_replaced_tensors(model, replaced)
    if relinked:
        logger.info(
            "[GMS] load diff: pointed %d other references at attached tensors", relinked
        )
    return registered_by_loading


def _check_storage_aliases(model: torch.nn.Module, published: dict) -> None:
    for name, (canonical, offset) in published["storage_aliases"].items():
        a, b = _resolve_module_attr(model, name), _resolve_module_attr(model, canonical)
        if isinstance(a[0], (list, tuple)) or isinstance(b[0], (list, tuple)):
            continue  # list elements are attached one by one
        if _current(*a).data_ptr() - _current(*b).data_ptr() != offset:
            raise RuntimeError(f"Load-diff private storage alias mismatch: {name}")


def _read_only_property(owner, key: str) -> bool:
    attr = getattr(type(owner), key, None)
    return isinstance(attr, property) and attr.fset is None


def _replace_in_tuple(model: torch.nn.Module, name: str, tensor) -> None:
    container, _, index = name.rpartition(".")
    owner, key = _resolve_module_attr(model, container)
    if _read_only_property(owner, key):
        raise RuntimeError(f"Load diff cannot attach into a read-only tuple: {name}")
    items = list(_current(owner, key))
    items[int(index)] = tensor
    setattr(owner, key, tuple(items))


def _materialize(
    manager,
    spec: GMSTensorSpec,
    current,
    name: str,
    device_index: int,
    as_parameter: bool,
) -> torch.Tensor:
    source = spec.materialize(manager, device_index)
    if as_parameter:
        return torch.nn.Parameter(source, requires_grad=False)
    if current is None or current.is_meta:
        return source.clone()  # private: the engine may write it
    if current.shape != source.shape or current.dtype != source.dtype:
        raise RuntimeError(f"Load-diff private tensor layout mismatch: {name}")
    # In place, so that other holders of the constructed tensor see it.
    current.copy_(source)
    return current


def _quant_method(module: torch.nn.Module) -> QuantizeMethodBase | None:
    """The module's quant method. A quant method that is itself a module
    (vLLM's unquantized MoE method is a CustomOp) is held as a submodule."""
    method = vars(module).get("quant_method")
    if method is None:
        method = module._modules.get("quant_method")
    return method if isinstance(method, QuantizeMethodBase) else None


def _rebuild(modules: dict) -> list[str]:
    """Rebuild every quant method that has a pre-processed path; return the
    names of the modules whose method has none.

    Those keep their construction state plus what the diff carries, and are
    checked against the writer's state afterwards: a method whose loading
    builds an object (e.g. a MoE kernel) is then refused for the missing
    object, one that only sets values the diff carries attaches.
    """
    methods = {
        name: method
        for name, m in modules.items()
        if (method := _quant_method(m)) is not None
    }
    # In module order, as the writer signs them.
    unrebuilt = [
        name
        for name, method in methods.items()
        if not method.supports_pre_processed_weights
    ]
    with torch.no_grad(), weights_already_processed():
        for name, method in methods.items():
            if name not in unrebuilt:
                method.process_weights_after_loading(modules[name])
    return unrebuilt


def _check_unrebuilt(modules: dict, unrebuilt: list[str], published: dict) -> list:
    """Names of the not-rebuilt quant methods whose state differs from the
    writer's, at any depth."""
    signer = Signer()
    return [
        name
        for name in unrebuilt
        if signer.digest(_quant_method(modules[name])) != published.get(name)
    ]


def _same_bytes(a: torch.Tensor, b: torch.Tensor) -> bool:
    if (a.shape, a.dtype) != (b.shape, b.dtype):
        return False
    flat = [t.detach().contiguous().reshape(-1).view(torch.uint8) for t in (a, b)]
    return torch.equal(*flat)


def _check_derived(model: torch.nn.Module, derived: list) -> None:
    """The rebuild reproduced every parameter that loading registered.

    These are private copies of the writer's values, and the rebuild may
    recompute them in place or replace them: what it leaves must be the
    writer's bytes.
    """
    differ = []
    for name, published in derived:
        value = _current(*_resolve_module_attr(model, name))
        if not (torch.is_tensor(value) and _same_bytes(value, published)):
            differ.append(name)
    if differ:
        raise RuntimeError(
            "Load-diff rebuild computed different values from the writer for "
            f"parameters that loading registered: {differ[:10]}"
        )


def _is_empty_meta(value) -> bool:
    return (
        torch.is_tensor(value)
        and value.is_meta
        and value.numel() == 0
        and not isinstance(value, torch.nn.Parameter)
    )


def _materialize_empty(model: torch.nn.Module, device: torch.device) -> None:
    """Materialize zero-element meta tensors on ``device``: they hold no data,
    so GMS publishes nothing for them."""
    for module in model.modules():
        for table in (module._parameters, module._buffers):
            for key, value in list(table.items()):
                if value is not None and value.is_meta and value.numel() == 0:
                    empty = torch.empty_like(value, device=device)
                    table[key] = (
                        torch.nn.Parameter(empty, requires_grad=False)
                        if isinstance(value, torch.nn.Parameter)
                        else empty
                    )
        for _, owner in owners(module):
            for key, value in list(vars(owner).items()):
                if _is_empty_meta(value):
                    setattr(owner, key, torch.empty_like(value, device=device))
                elif type(value) in (list, tuple) and any(map(_is_empty_meta, value)):
                    # E.g. attention kv_cache placeholders, bound later.
                    items = [
                        torch.empty_like(x, device=device) if _is_empty_meta(x) else x
                        for x in value
                    ]
                    if type(value) is list:
                        value[:] = items  # in place: other holders see it too
                    else:
                        setattr(owner, key, tuple(items))


def _remaining_meta(model: torch.nn.Module, device: torch.device) -> list[str]:
    """Paths of tensors still on meta, at any depth of the state modules hold,
    after zero-element ones are materialized."""
    _materialize_empty(model, device)
    materialize_empty_meta_tensors(model, device)
    return find_meta_tensors(model)
