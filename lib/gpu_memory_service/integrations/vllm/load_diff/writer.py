# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Writer side: publish what loading changed, next to the weights.

Selected with ``model_loader_extra_config={"gms_reconstruction_mode":
"load_diff"}``. The GMS writer then snapshots the model right after
construction and again after loading, and publishes the descriptor before the
layout is committed.
"""

from __future__ import annotations

import hashlib
import logging
from typing import TYPE_CHECKING, NamedTuple

import torch
from gpu_memory_service.integrations.vllm.load_diff import descriptor
from gpu_memory_service.integrations.vllm.load_diff.state import (
    Signer,
    _cls,
    diff,
    snapshot,
)

if TYPE_CHECKING:
    from gpu_memory_service.client.memory_manager import GMSClientMemoryManager
    from gpu_memory_service.client.torch.module import RegisteredTensor

logger = logging.getLogger(__name__)

OPTION = "gms_reconstruction_mode"
MODE = "load_diff"


class LoadDiff(NamedTuple):
    construct: dict
    identity: dict


def selected(vllm_config) -> bool:
    """Whether the loader option selects load diff. Unknown values raise."""
    extra_config = vllm_config.load_config.model_loader_extra_config or {}
    mode = extra_config.get(OPTION)
    if mode is not None and mode != MODE:
        raise ValueError(f"{OPTION} must be {MODE!r} or unset, not {mode!r}")
    return mode == MODE


def module_row(module: torch.nn.Module) -> dict:
    """Classes, parameter names and expert routing of one module, compared
    by the reader before it attaches anything."""
    impl = vars(module).get("impl")
    return dict(
        cls=_cls(module),
        quant=_cls(vars(module).get("quant_method")),
        impl=_cls(impl) if impl is not None else None,
        params=[k for k, v in module._parameters.items() if v is not None],
        routing=routing_digest(module),
    )


def routing_digest(module: torch.nn.Module) -> dict | None:
    """Digest of the module's EP expert map, if it has one off meta."""
    expert_map = module._buffers.get("_expert_map")
    if expert_map is None or expert_map.is_meta:
        return None
    raw = (
        expert_map.detach()
        .contiguous()
        .reshape(-1)
        .view(torch.uint8)
        .to("cpu", copy=True)
    )
    return {
        "shape": list(expert_map.shape),
        "dtype": str(expert_map.dtype),
        "sha256": hashlib.sha256(raw.numpy()).hexdigest(),
    }


def forget_load_records(model: torch.nn.Module) -> None:
    """Clear vLLM's record of the checkpoint shards one load delivered.

    vLLM (0.34+) records them per stacked linear layer so that its loader can
    reject a weight that was only partly filled, and clears the record after
    that check. The check runs for unquantized models only, so on a quantized
    model the record stays. It describes one load; a reader loads nothing.
    """
    for module in model.modules():
        if isinstance(vars(module).get("loaded_shard_ids"), dict):
            module.loaded_shard_ids = {}


def unrebuilt_states(model: torch.nn.Module) -> dict:
    """Signatures of the quant methods a reader cannot rebuild.

    A method without a pre-processed path is not rebuilt on the reader, which
    keeps its construction state plus what the diff carries; the reader
    checks it against these. Keyed by the name of the module that holds it.
    """
    signer = Signer()
    states = {}
    for name, module in model.named_modules():
        method = vars(module).get("quant_method")
        if method is None:
            method = module._modules.get("quant_method")
        # Not every holder is a quant method; only those that say no count.
        if getattr(method, "supports_pre_processed_weights", True) is False:
            states[name] = signer.digest(method)
    return states


def descriptor_allocation(registered: list[RegisteredTensor]) -> str:
    """Use a registered parameter's allocation. Workspace-only mappings can disappear."""
    for entry in registered:
        if entry.kind == "parameter":
            return entry.allocation_id
    raise RuntimeError("Load diff needs a model parameter in GMS memory")


def publish(
    manager: "GMSClientMemoryManager",
    model: torch.nn.Module,
    load_diff: LoadDiff,
    registered: list[RegisteredTensor],
) -> None:
    """Publish the load diff of ``model`` against its ``construct`` snapshot.

    Runs after the model's tensors are registered and before the writer
    copies non-parameters out of GMS.
    """
    forget_load_records(model)
    final = snapshot(model)
    changed = diff(load_diff.construct, final)
    aliases, storage_aliases = {}, {}
    objects, storages = {}, {}
    for name, tensor, kind, _ in registered:
        # Names that were one tensor object stay one tensor on the reader.
        aliases[name] = objects.setdefault(int(tensor._cdata), name)
        if kind != "parameter":
            canonical, base = storages.setdefault(
                int(tensor.untyped_storage()._cdata), (name, tensor.data_ptr())
            )
            storage_aliases[name] = [canonical, tensor.data_ptr() - base]
    body = dict(
        identity=load_diff.identity,
        sources=descriptor.source_hashes(descriptor.source_modules(model, final)),
        modules={name: module_row(m) for name, m in model.named_modules()},
        aliases=aliases,
        storage_aliases=storage_aliases,
        final=final,
        changed=changed,
        unrebuilt=unrebuilt_states(model),
    )
    stored = descriptor.put(manager, descriptor_allocation(registered), body)
    logger.info(
        "[GMS] load diff published: %d modules, %d attributes changed by loading "
        "in %d owners, %d source modules, %.1f KiB compressed",
        len(body["modules"]),
        sum(len(row) for row in changed.values()),
        len(changed),
        len(body["sources"]),
        stored / 1024,
    )
