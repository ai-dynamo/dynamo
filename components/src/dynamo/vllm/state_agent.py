# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in vLLM attachment configuration for the external KV state agent."""

import asyncio
import logging
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Mapping

if TYPE_CHECKING:
    from vllm.config import VllmConfig

from dynamo.common.kv_state_agent import (
    CACHE_OWNER_PATTERN,
    bounded_close,
    validate_advertise_host,
    worker_raw_topic,
)
from dynamo.common.utils.env import env_bool
from dynamo.llm import KvStateAttachmentOwner, WorkerType
from dynamo.runtime import Endpoint

from .cache_info import get_configured_kv_event_block_size
from .constants import DisaggregationMode
from .dp_topology import get_dp_range_for_worker
from .kv_hints import kvcr_inventory_is_process_local, resolve_kv_transfer_hint_sources

logger = logging.getLogger(__name__)

STATE_AGENT_CONFIG_KEY = "dynamo_state_agent"


@dataclass(frozen=True)
class StateAgentSettings:
    raw_advertise_host: str
    cache_owner_ids: dict[int, str]


class StateAgentLifecycle:
    """One idempotent async cleanup point shared by signals and worker paths."""

    def __init__(self) -> None:
        self._owner: KvStateAttachmentOwner | None = None
        self._closed = False
        self._lock = asyncio.Lock()

    async def install(self, owner: KvStateAttachmentOwner) -> None:
        try:
            async with self._lock:
                if self._closed:
                    raise RuntimeError("KV state attachment lifecycle is closed")
                if self._owner is not None:
                    raise RuntimeError("KV state attachment owner is already installed")
                self._owner = owner
        except BaseException:
            # A started owner already holds discovery registrations. Its Rust
            # cleanup task survives cancellation of this Python await.
            await asyncio.shield(bounded_close(owner.close()))
            raise

    async def close(self) -> None:
        async with self._lock:
            self._closed = True
            owner, self._owner = self._owner, None
        if owner is not None:
            await bounded_close(owner.close())


def state_agent_settings(config: Any) -> StateAgentSettings | None:
    return state_agent_settings_from_engine_args(config.engine_args)


def drop_state_agent_section(vllm_config: "VllmConfig") -> None:
    """Give vLLM a KV transfer config without the dynamo_state_agent section.

    vLLM's OffloadingConnector rejects top-level extra-config keys that it does
    not declare. Dynamo reads the section from its engine args, which keep it.
    """
    transfer = vllm_config.kv_transfer_config
    if transfer is None:
        return
    extra = transfer.kv_connector_extra_config
    if STATE_AGENT_CONFIG_KEY not in extra:
        return
    vllm_config.kv_transfer_config = replace(
        transfer,
        kv_connector_extra_config={
            key: value for key, value in extra.items() if key != STATE_AGENT_CONFIG_KEY
        },
    )


def state_agent_settings_from_engine_args(
    engine_args: Any,
) -> StateAgentSettings | None:
    kv_transfer = getattr(engine_args, "kv_transfer_config", None)
    extra = getattr(kv_transfer, "kv_connector_extra_config", None) or {}
    if not isinstance(extra, dict):
        raise ValueError("kv_connector_extra_config must be an object")
    section = extra.get(STATE_AGENT_CONFIG_KEY)
    if section is None:
        return None
    if not isinstance(section, dict):
        raise ValueError("dynamo_state_agent must be an object")

    host = section.get("raw_advertise_host")
    if not isinstance(host, str) or not host:
        raise ValueError("dynamo_state_agent.raw_advertise_host is required")
    validate_advertise_host(host)

    raw_owners = section.get("cache_owner_ids")
    if not isinstance(raw_owners, dict) or not raw_owners:
        raise ValueError("dynamo_state_agent.cache_owner_ids must be a nonempty object")
    owners: dict[int, str] = {}
    for raw_rank, owner in raw_owners.items():
        try:
            rank = int(raw_rank)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "CacheOwner mapping keys must be global DP ranks"
            ) from error
        if str(rank) != str(raw_rank):
            raise ValueError(f"non-canonical global DP rank key: {raw_rank!r}")
        if not isinstance(owner, str) or CACHE_OWNER_PATTERN.fullmatch(owner) is None:
            raise ValueError(f"invalid canonical CacheOwnerId for global rank {rank}")
        owners[rank] = owner
    if len(set(owners.values())) != len(owners):
        raise ValueError(
            "CacheOwnerId values must be unique across managed global ranks"
        )
    return StateAgentSettings(host, owners)


def validate_state_agent_worker(config: Any) -> None:
    if state_agent_settings(config) is None:
        return
    if env_bool("DYN_VLLM_RECURRENT_KV_EVENTS"):
        raise ValueError(
            "Recurrent KV events require a direct publisher; state-agent capability negotiation is not supported yet"
        )
    unsupported = None
    if config.headless:
        unsupported = "headless"
    elif config.realtime:
        unsupported = "realtime"
    elif config.embedding_worker:
        unsupported = "embedding"
    elif config.classify_worker:
        unsupported = "classify"
    elif config.disaggregation_mode == DisaggregationMode.ENCODE:
        unsupported = "multimodal encode"
    if unsupported is not None:
        raise ValueError(f"dynamo_state_agent is unsupported for {unsupported} workers")
    if not config.engine_args.enable_prefix_caching:
        raise ValueError("dynamo_state_agent requires prefix caching")
    events = config.engine_args.kv_events_config
    if events is None or not events.enable_kv_cache_events:
        raise ValueError("dynamo_state_agent requires vLLM KV event emission")


async def start_attachment_owner(
    config: Any,
    generate_endpoint: Endpoint,
    vllm_config: "VllmConfig",
    image_token_id: int | None,
    video_token_id: int | None = None,
    topology_domains: Mapping[str, str] | None = None,
) -> KvStateAttachmentOwner | None:
    settings = state_agent_settings(config)
    if settings is None:
        return None
    dp_start, dp_size = get_dp_range_for_worker(vllm_config)
    expected_ranks = set(range(dp_start, dp_start + dp_size))
    configured_ranks = set(settings.cache_owner_ids)
    if configured_ranks != expected_ranks:
        missing = sorted(expected_ranks - configured_ranks)
        extra = sorted(configured_ranks - expected_ranks)
        raise ValueError(
            "dynamo_state_agent CacheOwner mapping must exactly cover this worker's "
            f"global DP ranks (missing={missing}, extra={extra})"
        )

    events = config.engine_args.kv_events_config
    # Every rank of this worker publishes one topic, set at startup from its
    # CacheOwner IDs; advertise exactly what vLLM publishes.
    raw_topic = worker_raw_topic(settings.cache_owner_ids.values())
    if getattr(events, "topic", None) != raw_topic:
        raise ValueError(
            "kv_events_config.topic must be the state-agent worker topic "
            f"{raw_topic!r}, got {getattr(events, 'topic', None)!r}"
        )
    block_size = get_configured_kv_event_block_size(vllm_config)
    kv_transfer_hint_sources = resolve_kv_transfer_hint_sources(
        config.engine_args,
        _state_agent_worker_type(config),
        (dp_start, dp_size),
    )
    kv_state_endpoint = config.kv_state_endpoint or (
        f"{config.namespace}/{config.component}/{config.endpoint}"
    )
    # Without a KVCR memory service the pool dies with this engine, so the
    # state agent must drop its inventory when the engine detaches.
    process_local_inventory = kvcr_inventory_is_process_local(config.engine_args)
    partial_tails = getattr(config, "kv_events_partial_tails", False)
    descriptors = []
    for rank in sorted(expected_ranks):
        cache_owner_id = settings.cache_owner_ids[rank]
        kv_transfer_hint_source = (
            kv_transfer_hint_sources.get(rank)
            if kv_transfer_hint_sources is not None
            else None
        )
        descriptors.append(
            {
                "cache_owner_id": cache_owner_id,
                "global_dp_rank": rank,
                "kv_state_endpoint": kv_state_endpoint,
                "indexer_domain_id": cache_owner_id.split("/", 1)[0],
                "kv_block_size": block_size,
                "raw_zmq_endpoint": _advertised_raw_endpoint(
                    events.endpoint, rank, settings.raw_advertise_host
                ),
                "raw_topic": raw_topic,
                "image_token_id": image_token_id,
                "video_token_id": video_token_id,
                "partial_tails": partial_tails,
                "process_local_inventory": process_local_inventory,
                "router_hint_source": (
                    {
                        "source_control_endpoint": kv_transfer_hint_source.source_control_endpoint,
                        "worker_type": kv_transfer_hint_source.worker_type,
                        # KVCR runs in this worker's pod, so its cache
                        # owners share the worker's island.
                        "topology_domains": dict(topology_domains or {}),
                    }
                    if kv_transfer_hint_source is not None
                    else None
                ),
            }
        )
    attachment_owner = KvStateAttachmentOwner(
        generate_endpoint,
        generate_endpoint.connection_id(),
        descriptors,
    )
    await attachment_owner.start()
    return attachment_owner


def _state_agent_worker_type(config: Any) -> WorkerType:
    mode = getattr(config, "disaggregation_mode", DisaggregationMode.AGGREGATED)
    if mode == DisaggregationMode.PREFILL:
        return WorkerType.Prefill
    if mode == DisaggregationMode.DECODE:
        return WorkerType.Decode
    return WorkerType.Aggregated


def _advertised_raw_endpoint(base: str, rank: int, host: str) -> str:
    from vllm.distributed.kv_events import ZmqEventPublisher

    endpoint = ZmqEventPublisher.offset_endpoint_port(base, data_parallel_rank=rank)
    if not endpoint.startswith("tcp://") or ":" not in endpoint[6:]:
        raise ValueError(f"unsupported vLLM KV event endpoint: {endpoint!r}")
    port = endpoint.rsplit(":", 1)[1]
    if not port.isdigit():
        raise ValueError(f"vLLM KV event endpoint has no numeric port: {endpoint!r}")
    return f"tcp://{host}:{port}"
