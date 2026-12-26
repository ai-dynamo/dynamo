# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared ModelDeploymentCard (MDC) plumbing for planner connectors.

Connectors that want to populate ``WorkerInfo`` from MDCs feed
:class:`MdcEntry` records into :func:`worker_info_from_mdc`.  The transform
is pure: it has no K8s or discovery dependency.  Each connector supplies
its own :class:`MdcSource` implementation that fetches entries from
whatever backing store it uses (Kubernetes CRDs, the dynamo discovery
watch, etc.).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol

from dynamo.planner.config.defaults import SubComponentType
from dynamo.planner.core.types import PrefillKVAllocation, PrefillKVLayout
from dynamo.planner.monitoring.worker_info import (
    WorkerInfo,
    build_worker_info_from_defaults,
)

logger = logging.getLogger(__name__)


@dataclass
class MdcEntry:
    """Normalized MDC record consumed by :func:`worker_info_from_mdc`.

    ``component`` / ``endpoint`` come from the CRD wrapper in K8s mode and
    are typically ``None`` for discovery-sourced entries (where they fall
    back to backend defaults).
    """

    card_json: dict = field(default_factory=dict)
    component: Optional[str] = None
    endpoint: Optional[str] = None
    instance_id: Optional[str] = None


class MdcSource(Protocol):
    """Source of :class:`MdcEntry` records scoped to a sub-component type."""

    def get_entries(self, sub_component_type: SubComponentType) -> list[MdcEntry]:
        ...


def is_model_card(wrapper: dict) -> bool:
    """Return whether a Kubernetes wrapper registers a base serving model.

    Adapters also use the Model variant. Match the adapter identity rule in
    lib/runtime/src/discovery/mod.rs: a model suffix or non-null LoRA metadata
    identifies an adapter, not the worker's primary model.
    """
    return (
        wrapper.get("type") == "Model"
        and wrapper.get("model_suffix") is None
        and (wrapper.get("card_json") or {}).get("lora") is None
    )


def is_prefill_card(card_json: dict) -> bool:
    """Whether a card_json belongs to a prefill worker.

    The prefill role is carried on the card's ``worker_type`` field
    (serialized as the lowercase string ``"prefill"``).
    """
    worker_type: Any = card_json.get("worker_type")
    if isinstance(worker_type, str):
        return worker_type.lower() == "prefill"
    return False


def select_entry(
    entries: list[MdcEntry],
    sub_component_type: SubComponentType,
    expected_component: Optional[str] = None,
) -> Optional[MdcEntry]:
    """Pick the first entry matching ``sub_component_type`` and (if given)
    ``expected_component``.  Used to scope past LoRA-adapter cards and
    stray entries from sibling deployments.
    """
    want_prefill = sub_component_type == SubComponentType.PREFILL
    for entry in entries:
        if is_prefill_card(entry.card_json) != want_prefill:
            continue
        if (
            entry.component
            and expected_component
            and entry.component != expected_component
        ):
            continue
        return entry
    return None


def _parse_speculative_nextn(runtime_cfg: dict) -> Optional[int]:
    runtime_data = runtime_cfg.get("runtime_data")
    if not isinstance(runtime_data, dict):
        return None

    spec_decode = runtime_data.get("spec_decode")
    if not isinstance(spec_decode, dict):
        return None

    try:
        nextn = int(spec_decode.get("nextn", 0))
    except (TypeError, ValueError):
        return None
    return nextn if nextn > 0 else None


def _parse_prefill_kv_allocation(runtime_cfg: dict) -> Optional[PrefillKVLayout]:
    data = runtime_cfg.get("runtime_data")
    allocation = data.get("prefill_kv_allocation") if isinstance(data, dict) else None
    if allocation == "unsupported":
        return "unsupported"
    if not isinstance(allocation, dict) or "max_admission_blocks" not in allocation:
        return None
    size = allocation.get("block_size")
    cap = allocation["max_admission_blocks"]
    if type(size) is not int or size < 1:
        return None
    if cap is not None and (type(cap) is not int or cap < 1):
        return None
    reserved = allocation.get("reserved_blocks", 0)
    if type(reserved) is not int or reserved < 0:
        return None
    lookahead = allocation.get("lookahead_tokens", 0)
    if type(lookahead) is not int or lookahead < 0:
        return None
    watermark = allocation.get("watermark", 0.0)
    if type(watermark) not in (int, float) or not 0 <= watermark < 1:
        return None
    return PrefillKVAllocation(size, cap, reserved, lookahead, watermark)


def worker_info_from_mdc(
    entry: MdcEntry,
    sub_component_type: SubComponentType,
    backend: str,
    model_name_fallback: Optional[Callable[[], Optional[str]]] = None,
    k8s_name_override: Optional[str] = None,
) -> WorkerInfo:
    """Build a :class:`WorkerInfo` from a single :class:`MdcEntry`.

    Pure function.  Connector-specific enrichment is injected via
    ``model_name_fallback`` (called only when the card lacks a
    ``display_name``) and ``k8s_name_override``.
    """
    defaults = build_worker_info_from_defaults(backend, sub_component_type)

    card = entry.card_json or {}
    runtime_cfg = card.get("runtime_config")
    if not isinstance(runtime_cfg, dict):
        runtime_cfg = {}

    runtime_data = runtime_cfg.get("runtime_data")
    sglang_data = (
        runtime_data if backend == "sglang" and isinstance(runtime_data, dict) else {}
    )
    mixed_chunk = sglang_data.get("enable_mixed_chunk")
    chunk_size = sglang_data.get("prefill_chunk_size")
    if type(chunk_size) is not int or chunk_size < 0:
        chunk_size = None
    page_size = sglang_data.get("prefill_page_size")
    if type(page_size) is not int or page_size <= 0:
        page_size = None

    component_name = entry.component or defaults.component_name
    endpoint = entry.endpoint or defaults.endpoint

    model_name: Optional[str] = card.get("display_name")
    if not model_name and model_name_fallback is not None:
        try:
            model_name = model_name_fallback()
        except (RuntimeError, OSError, ValueError) as e:
            logger.debug(f"Model name fallback raised: {e}")
            model_name = None

    k8s_name = k8s_name_override if k8s_name_override is not None else defaults.k8s_name
    context_length = runtime_cfg.get("context_length")
    if context_length is None:
        context_length = card.get("architectural_max_context_length")

    # TODO(rank-aware-kv-capacity): propagate capacity provenance into WorkerInfo. Only an exact
    # or conservative scalar is safe for Planner's scale-down feasibility check; an aggregate
    # mean must remain explicitly approximate rather than masquerade as a worker minimum.
    return WorkerInfo(
        k8s_name=k8s_name,
        component_name=component_name,
        endpoint=endpoint,
        model_name=model_name,
        total_kv_blocks=runtime_cfg.get("total_kv_blocks"),
        kv_cache_block_size=card.get("kv_cache_block_size"),
        prefill_kv_allocation=_parse_prefill_kv_allocation(runtime_cfg)
        if backend == "vllm"
        else None,
        max_num_seqs=runtime_cfg.get("max_num_seqs"),
        max_num_batched_tokens=runtime_cfg.get("max_num_batched_tokens"),
        context_length=context_length,
        speculative_nextn=_parse_speculative_nextn(runtime_cfg),
        sglang_mixed_chunk=mixed_chunk if isinstance(mixed_chunk, bool) else None,
        sglang_prefill_chunk_size=chunk_size,
        sglang_prefill_page_size=page_size,
    )
