# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Attach TensorRT-LLM's KVCR inventory to the KV state agent and advertise KVCR hints.

TensorRT-LLM's KVCR store driver publishes what its in-process KVCR holds on the
engine's streaming KV event stream, as standard events with ``ownership: "kvcr"``,
when the store's settings say ``publish_inventory: true``. This worker then:

- gives the engine a raw event topic derived from a per-process cache owner;
- registers with ``kv_event_source_mode = "state_agent_v2"`` and, when the engine
  follows router hints, advertises its KVCR control endpoint as a hint source;
- attaches the stream to the KV state agent under ``trtllm_residency_v1`` with
  process-local inventory, since the in-process KVCR's memory dies with the worker.

Everything is read from the engine arguments the worker already builds, so the
engine reports nothing at startup: the KVCR control endpoint is the store's
``advertise_host`` and explicit ``control_base_port``.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional
from urllib.parse import urlsplit

from dynamo.common.constants import (
    KV_HINT_TRANSFER_CAPABILITY_KEY,
    KV_HINT_TRANSFER_SOURCE_CONTROL_ENDPOINTS_RUNTIME_KEY,
    KV_HINT_TRANSFER_WORKER_TYPE_RUNTIME_KEY,
)
from dynamo.common.kv_state_agent import (
    bounded_close,
    validate_advertise_host,
    worker_raw_topic,
)
from dynamo.trtllm.constants import DisaggregationMode

logger = logging.getLogger(__name__)

INGRESS_PROTOCOL = "trtllm_residency_v1"
STATE_AGENT_SOURCE_MODE = "state_agent_v2"
_KVCR_DRIVER = "kvcr"
_DEFAULT_STORE_NAMESPACE = "trtllm-kv"
_ROLES = {
    DisaggregationMode.AGGREGATED: "aggregated",
    DisaggregationMode.PREFILL: "prefill",
    DisaggregationMode.DECODE: "decode",
}


def _as_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(f"expected a mapping or a config model, got {type(value).__name__}")


def kvcr_store(engine_args: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    """The engine's ``kvcr`` store entry of ``kv_sharing_config``, or None."""
    sharing = _as_dict(engine_args.get("kv_sharing_config"))
    for store in sharing.get("stores") or []:
        store = _as_dict(store)
        if store.get("driver") == _KVCR_DRIVER:
            return store
    return None


def follows_router_hints(engine_args: Mapping[str, Any]) -> bool:
    """Whether the engine follows the ``kv_hints`` requests carry."""
    sharing = _as_dict(engine_args.get("kv_sharing_config"))
    return bool(_as_dict(sharing.get("hints")).get("accept_from_router"))


def indexer_domain_id(
    engine_args: Mapping[str, Any],
    store: Mapping[str, Any],
    model: str,
    block_size: int,
) -> str:
    """Workers that may reuse each other's KV share a domain: same store namespace,
    weights (``checkpoint_name``, else the model) and block size."""
    sharing = _as_dict(engine_args.get("kv_sharing_config"))
    weights = sharing.get("checkpoint_name") or model
    namespace = store.get("namespace") or _DEFAULT_STORE_NAMESPACE
    digest = hashlib.sha256(
        f"{namespace}\n{weights}\n{block_size}".encode()
    ).hexdigest()
    return f"{digest[:32]}:{digest[32:]}"


@dataclass(frozen=True)
class KvcrStateAgentPlan:
    """What this worker attaches and advertises, decided once before the engine starts."""

    cache_owner_id: str
    indexer_domain_id: str
    raw_zmq_endpoint: str
    raw_topic: str
    control_endpoint: str
    worker_type: str
    kv_block_size: int
    follows_hints: bool


def plan_kvcr_state_agent(
    engine_args: Mapping[str, Any],
    streaming_kv_events_config: Optional[Mapping[str, Any]],
    disaggregation_mode: DisaggregationMode,
    model: str,
    kv_block_size: int,
) -> Optional[KvcrStateAgentPlan]:
    """The state-agent plan when the KVCR store publishes inventory, else None.

    Raises:
        ValueError: KVCR inventory is on but the deployment cannot attach it.
    """
    store = kvcr_store(engine_args)
    if store is None:
        return None
    settings = _as_dict(store.get("settings"))
    if not settings.get("publish_inventory"):
        return None
    if streaming_kv_events_config is None:
        raise ValueError(
            "KVCR publish_inventory needs streaming KV events: set "
            "kv_cache_config.kv_events_config with the zmq publisher"
        )
    ranks = 1
    for key in (
        "tensor_parallel_size",
        "pipeline_parallel_size",
        "context_parallel_size",
    ):
        ranks *= int(engine_args.get(key) or 1)
    if ranks != 1:
        raise ValueError(
            "KVCR inventory is published by a single TP/PP/CP participant; "
            f"this worker has {ranks}"
        )
    role = _ROLES.get(disaggregation_mode)
    if role is None:
        raise ValueError(
            "KVCR inventory needs an LLM worker (aggregated, prefill or decode)"
        )
    host = settings.get("advertise_host")
    if not isinstance(host, str) or not host:
        raise ValueError("KVCR inventory needs the store's advertise_host")
    validate_advertise_host(host)
    port = settings.get("control_base_port")
    if type(port) is not int or port <= 0:
        raise ValueError("KVCR inventory needs an explicit control_base_port")
    endpoint = streaming_kv_events_config.get("endpoint")
    parsed = urlsplit(endpoint) if isinstance(endpoint, str) else None
    if parsed is None or parsed.scheme != "tcp" or parsed.port is None:
        raise ValueError(
            "KVCR inventory needs a tcp:// streaming KV event endpoint with a port"
        )
    if parsed.hostname not in (None, "", "*", "0.0.0.0", "::"):
        validate_advertise_host(parsed.hostname)
        raw_host = parsed.hostname
    else:
        raw_host = host  # a wildcard bind is reached at the store's advertised host
    domain = indexer_domain_id(engine_args, store, model, kv_block_size)
    owner = f"{domain}/{'0' * 16}/{uuid.uuid4().hex}"  # a new incarnation per process
    return KvcrStateAgentPlan(
        cache_owner_id=owner,
        indexer_domain_id=domain,
        raw_zmq_endpoint=f"tcp://{raw_host}:{parsed.port}",
        raw_topic=worker_raw_topic([owner]),
        control_endpoint=f"tcp://{host}:{port}",
        worker_type=role,
        kv_block_size=kv_block_size,
        follows_hints=follows_router_hints(engine_args),
    )


def set_raw_topic(engine_args: dict[str, Any], plan: KvcrStateAgentPlan) -> None:
    """Publish the engine's KV events on the plan's topic: one per engine incarnation."""
    kv_cache_config = _as_dict(engine_args.get("kv_cache_config"))
    events = _as_dict(kv_cache_config.get("kv_events_config"))
    events["topic"] = plan.raw_topic
    kv_cache_config["kv_events_config"] = events
    engine_args["kv_cache_config"] = kv_cache_config


def apply_runtime_config(runtime_config: Any, plan: KvcrStateAgentPlan) -> None:
    """Route on the state agent; advertise this worker's KVCR as a hint source."""
    runtime_config.kv_event_source_mode = STATE_AGENT_SOURCE_MODE
    if not plan.follows_hints:
        return
    for key, value in (
        (KV_HINT_TRANSFER_WORKER_TYPE_RUNTIME_KEY, plan.worker_type),
        (
            KV_HINT_TRANSFER_SOURCE_CONTROL_ENDPOINTS_RUNTIME_KEY,
            {"0": plan.control_endpoint},
        ),
        (KV_HINT_TRANSFER_CAPABILITY_KEY, True),
    ):
        runtime_config.set_engine_specific(key, json.dumps(value))


def attachment_descriptors(
    plan: KvcrStateAgentPlan, kv_state_endpoint: str
) -> list[dict]:
    """The attachment of the single DP rank that publishes KVCR inventory."""
    return [
        {
            "cache_owner_id": plan.cache_owner_id,
            "global_dp_rank": 0,
            "kv_state_endpoint": kv_state_endpoint,
            "indexer_domain_id": plan.indexer_domain_id,
            "kv_block_size": plan.kv_block_size,
            "ingress_protocol": INGRESS_PROTOCOL,
            "raw_zmq_endpoint": plan.raw_zmq_endpoint,
            "raw_topic": plan.raw_topic,
            "process_local_inventory": True,
            "router_hint_source": {
                "source_control_endpoint": plan.control_endpoint,
                "worker_type": plan.worker_type,
            },
        }
    ]


def _accepts_keyword(func: Any, name: str) -> bool:
    try:
        parameters = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False
    return name in parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )


def kv_hint_kwargs(generate_async: Any, request: Mapping[str, Any]) -> dict[str, Any]:
    """``kv_hints`` for ``generate_async`` from the router's ``kv_hint``, when the request
    carries one and the engine takes it; an older TensorRT-LLM build gets nothing."""
    hint = request.get("kv_hint")
    if not isinstance(hint, Mapping) or not _accepts_keyword(
        generate_async, "kv_hints"
    ):
        return {}
    return {"kv_hints": dict(hint)}


class StateAgentLifecycle:
    """Attach on start and withdraw on close; does nothing without a plan."""

    def __init__(self, plan: Optional[KvcrStateAgentPlan]) -> None:
        self._plan = plan
        self._owner = None
        self._cleanup_task: Optional[asyncio.Task] = None

    async def start(self, endpoint: Any, kv_state_endpoint: str) -> None:
        if self._plan is None:
            return
        from dynamo.llm import KvStateAttachmentOwner

        owner = KvStateAttachmentOwner(
            endpoint,
            endpoint.connection_id(),
            attachment_descriptors(self._plan, kv_state_endpoint),
        )
        startup = asyncio.ensure_future(owner.start())
        try:
            await asyncio.shield(startup)
        except asyncio.CancelledError:
            self._cleanup_task = asyncio.create_task(
                self._close_after_start(owner, startup)
            )
            raise
        self._owner = owner
        logger.info(
            "Attached KVCR inventory owner %s to the KV state agent (%s)",
            self._plan.cache_owner_id,
            INGRESS_PROTOCOL,
        )

    async def _close_after_start(self, owner: Any, startup: asyncio.Future) -> None:
        # Let the native binding finish starting before it withdraws.
        await startup
        await owner.close()

    async def close(self) -> None:
        if self._cleanup_task is not None:
            await bounded_close(asyncio.shield(self._cleanup_task))
            return
        owner, self._owner = self._owner, None
        if owner is not None:
            await bounded_close(owner.close())
