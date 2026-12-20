# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""vLLM capability publication for Dynamo KV hints."""

from __future__ import annotations

import ipaddress
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm.engine.arg_utils import AsyncEngineArgs

from dynamo.common.constants import (
    KV_HINT_TRANSFER_CAPABILITY_KEY,
    KV_HINT_TRANSFER_REMOTE_FETCH_CAPABILITIES_RUNTIME_KEY,
    KV_HINT_TRANSFER_SOURCE_CONTROL_ENDPOINTS_RUNTIME_KEY,
    KV_HINT_TRANSFER_WORKER_TYPE_RUNTIME_KEY,
)
from dynamo.llm import ModelRuntimeConfig, WorkerType
from dynamo.vllm.kv_connector_protocols import MULTI_CONNECTOR_WRAPPERS


@dataclass(frozen=True)
class KvTransferHintSource:
    source_control_endpoint: str
    worker_type: str
    remote_fetch_capabilities: dict[str, list[str]] = field(default_factory=dict)
    receiver_remote_fetch_capabilities: dict[str, list[str]] = field(
        default_factory=dict
    )


@dataclass(frozen=True)
class _SecondaryTier:
    connector: str | None
    role: str | None
    spec: str | None
    uses_builtin_connector: bool
    config: Mapping[str, Any]
    connector_config: Mapping[str, Any]


def _secondary_tiers(engine_args: AsyncEngineArgs) -> list[_SecondaryTier]:
    """Return mapping-shaped secondary-tier configs from KVTransferConfig."""
    kv_config = getattr(engine_args, "kv_transfer_config", None)
    extra_config = getattr(kv_config, "kv_connector_extra_config", None)
    if not isinstance(extra_config, Mapping):
        return []

    connector = getattr(kv_config, "kv_connector", None)
    uses_builtin_connector = (
        getattr(kv_config, "kv_connector_module_path", None) is None
    )
    connectors = [
        (
            connector,
            getattr(kv_config, "kv_role", None),
            uses_builtin_connector,
            extra_config,
        )
    ]
    if connector in MULTI_CONNECTOR_WRAPPERS:
        connectors = [
            (
                child.get("kv_connector"),
                child.get("kv_role"),
                uses_builtin_connector
                and child.get("kv_connector_module_path") is None,
                child.get("kv_connector_extra_config") or {},
            )
            for child in extra_config.get("connectors") or []
        ]

    tiers: list[_SecondaryTier] = []
    for connector, role, is_builtin, config in connectors:
        secondary_tiers = config.get("secondary_tiers")
        if not isinstance(secondary_tiers, list):
            continue
        for tier in secondary_tiers:
            if isinstance(tier, Mapping):
                tiers.append(
                    _SecondaryTier(
                        connector,
                        role,
                        config.get("spec_name"),
                        is_builtin,
                        tier,
                        config,
                    )
                )
    return tiers


def kvcr_host_capacity_blocks(
    engine_args: AsyncEngineArgs, engine_block_size: int, router_block_size: int
) -> int | None:
    """Return each rank's KVCR host capacity in router KV blocks, if the tier config gives it.

    One ``secondary_g2_slots`` slot holds one offload chunk: the connector's
    ``block_size`` tokens, or ``blocks_per_chunk`` engine blocks (default 1). vLLM
    ignores the slot count when ``kvcr_service_socket_path`` is set, so that setup
    reports nothing.
    """
    kvcr = [
        (t.connector_config, t.config)
        for t in _secondary_tiers(engine_args)
        if t.config.get("type") == "kvcr"
    ]
    if len(kvcr) != 1 or kvcr[0][1].get("kvcr_service_socket_path") is not None:
        return None
    config, tier = kvcr[0]
    slots = tier.get("secondary_g2_slots")
    if type(slots) is not int or slots <= 0:
        return None
    chunk_tokens = config.get("block_size")
    if chunk_tokens is None:
        chunk_tokens = int(config.get("blocks_per_chunk") or 1) * engine_block_size
    return slots * int(chunk_tokens) // router_block_size


def kvcr_inventory_is_process_local(engine_args: AsyncEngineArgs) -> bool:
    """Return whether this worker's KVCR pool lives in the engine process.

    A ``kvcr`` tier keeps its pool in the vLLM process unless
    ``kvcr_service_socket_path`` hands it to a KVCR memory service, whose pool
    survives an engine restart. A worker without a ``kvcr`` tier owns no KVCR
    inventory.
    """
    kvcr = [
        t.config
        for t in _secondary_tiers(engine_args)
        if t.config.get("type") == "kvcr"
    ]
    return bool(kvcr) and all(t.get("kvcr_service_socket_path") is None for t in kvcr)


def _supports_transfer_hint(tier: Mapping[str, Any]) -> bool:
    """Return whether a secondary tier advertises TRANSFER capability."""
    capabilities = tier.get("router_capabilities")
    if not isinstance(capabilities, list):
        return False
    return KV_HINT_TRANSFER_CAPABILITY_KEY in capabilities


def _kvcr_remote_fetch_capabilities(tier: _SecondaryTier) -> dict[str, list[str]]:
    config = tier.config
    pooling = config.get("ssd_pooling_g3")
    mosaic = config.get("nixlmosaic_g3")
    if (
        not tier.uses_builtin_connector
        or tier.connector != "OffloadingConnector"
        or tier.spec != "TieringOffloadingSpec"
        or tier.role not in ("kv_producer", "kv_consumer", "kv_both")
        or config.get("type") != "kvcr"
        or (pooling is None and mosaic is None)
    ):
        return {}
    selected = [
        name
        for name in ("g3", "ssd_pooling_g3", "nixlmosaic_g3")
        if config.get(name) is not None
    ]
    if len(selected) > 1:
        raise ValueError("g3, ssd_pooling_g3 and nixlmosaic_g3 are mutually exclusive")
    name = "ssd_pooling_g3" if pooling is not None else "nixlmosaic_g3"
    options = config[name]
    if not isinstance(options, Mapping):
        raise ValueError(f"{name} must be an object")

    # KVCR is an optional vLLM tier. Older installed KVCR releases provide
    # generic transfer hints without the remote fetch capability resolver.
    try:
        kvcr = import_module("kvcr")
    except ModuleNotFoundError as error:
        if error.name == "kvcr":
            return {}
        raise
    resolver = getattr(kvcr, "router_hint_remote_fetch_capabilities", None)
    if resolver is None:
        return {}

    backend_configs = import_module("kvcr.config").KVCRBackendConfigs
    for config_field, type_name in (
        ("ssd_pooling_g3", "SsdPoolingG3Options"),
        ("nixlmosaic_g3", "NixlMosaicG3Options"),
    ):
        if (option_type := getattr(kvcr, type_name, None)) is not None:
            return resolver(backend_configs(**{config_field: option_type(**options)}))
    return {}


def _transfer_hint_source_host(host: str | None) -> str | None:
    """Normalize an advertisable host for a tcp:// endpoint."""
    if not host:
        return None
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return host
    if address.is_unspecified:
        return None
    if address.version == 6:
        return f"[{address.compressed}]"
    return address.compressed


def _transfer_hint_source_port(configured_port: object) -> int | None:
    """Normalize one configured source-control port."""
    if isinstance(configured_port, bool) or not isinstance(configured_port, (int, str)):
        return None
    try:
        control_port = int(configured_port)
    except ValueError:
        return None
    if not 0 < control_port <= 65535:
        return None
    return control_port


def _transfer_hint_source_control_endpoints(
    tier: Mapping[str, Any], dp_range: tuple[int, int]
) -> dict[str, str] | None:
    """Build source-control endpoints keyed by global DP rank.

    ``control_ports`` is local to this worker: entry 0 belongs to dp_start,
    entry 1 belongs to dp_start + 1, and so on. vLLM/KVCC selects from the
    same list with data_parallel_rank_local.
    """
    dp_start, dp_size = dp_range
    if dp_start < 0 or dp_size <= 0:
        return None
    control_ports = tier.get("control_ports")
    if not isinstance(control_ports, list):
        raise ValueError(
            "P2P KV transfer hint support requires control_ports to be a list"
        )
    if len(control_ports) != dp_size:
        raise ValueError(
            "P2P KV transfer hint support requires control_ports to contain exactly "
            f"{dp_size} entries for the worker-local DP ranks; "
            f"got {len(control_ports)}"
        )
    configured_host = tier.get("control_advertise_host")
    host = _transfer_hint_source_host(
        configured_host if isinstance(configured_host, str) else None
    )
    if host is None:
        return None
    endpoints: dict[str, str] = {}
    for local_dp_rank, global_dp_rank in enumerate(range(dp_start, dp_start + dp_size)):
        control_port = _transfer_hint_source_port(control_ports[local_dp_rank])
        if control_port is None:
            return None
        endpoints[str(global_dp_rank)] = f"tcp://{host}:{control_port}"
    return endpoints


def _transfer_hint_worker_type(worker_type: WorkerType) -> str | None:
    """Normalize a Dynamo WorkerType value into TRANSFER runtime metadata."""
    role = getattr(worker_type, "value", None)
    if not isinstance(role, str):
        role = str(worker_type)
    if role == "agg":
        role = "aggregated"
    if role not in {"aggregated", "prefill", "decode"}:
        return None
    return role


def resolve_kv_transfer_hint_sources(
    engine_args: AsyncEngineArgs,
    worker_type: WorkerType,
    dp_range: tuple[int, int] = (0, 1),
) -> dict[int, KvTransferHintSource] | None:
    """Resolve per-rank source metadata for registration or state-agent publication."""
    transfer_hint_worker_type = _transfer_hint_worker_type(worker_type)
    if transfer_hint_worker_type is None:
        return None

    transfer_hint_tiers = [
        tier
        for tier in _secondary_tiers(engine_args)
        if _supports_transfer_hint(tier.config)
    ]
    if not transfer_hint_tiers:
        return None
    # kv.fetch@1.0 names one source endpoint; it cannot choose between multiple connectors.
    if len(transfer_hint_tiers) > 1:
        raise ValueError(
            "P2P KV transfer hint support requires exactly one capable "
            "secondary tier; found multiple tiers advertising "
            f"{KV_HINT_TRANSFER_CAPABILITY_KEY}"
        )

    tier = transfer_hint_tiers[0]
    endpoints = _transfer_hint_source_control_endpoints(tier.config, dp_range)
    if endpoints is None:
        raise ValueError(
            "P2P KV transfer hint support requires advertisable source control endpoints "
            "for all managed DP ranks"
        )

    remote_fetch = _kvcr_remote_fetch_capabilities(tier)
    source_capabilities = (
        remote_fetch if tier.role in ("kv_producer", "kv_both") else {}
    )
    receiver_capabilities = (
        remote_fetch if tier.role in ("kv_consumer", "kv_both") else {}
    )
    return {
        int(rank): KvTransferHintSource(
            endpoint,
            transfer_hint_worker_type,
            source_capabilities,
            receiver_capabilities,
        )
        for rank, endpoint in endpoints.items()
    }


def _publish_kv_transfer_hint_capability(
    runtime_config: ModelRuntimeConfig,
    engine_args: AsyncEngineArgs,
    worker_type: WorkerType,
    dp_range: tuple[int, int] = (0, 1),
    *,
    publish_source_endpoints: bool = True,
) -> None:
    """Publish vLLM's TRANSFER capability and runtime metadata."""
    sources = resolve_kv_transfer_hint_sources(engine_args, worker_type, dp_range)
    if sources is None:
        return
    transfer_hint_worker_type = next(iter(sources.values())).worker_type

    # set_engine_specific expects JSON text; the PyO3 binding parses each value
    # with serde_json::from_str, so Python strings must be json.dumps'ed first.
    # Publish capability last so partial metadata is not capability-only if this
    # setup is ever observed before model registration completes.
    if publish_source_endpoints:
        endpoints = {
            str(rank): source.source_control_endpoint
            for rank, source in sources.items()
        }
        runtime_config.set_engine_specific(
            KV_HINT_TRANSFER_SOURCE_CONTROL_ENDPOINTS_RUNTIME_KEY,
            json.dumps(endpoints),
        )
    receiver_capabilities = {
        str(rank): source.receiver_remote_fetch_capabilities
        for rank, source in sources.items()
        if source.receiver_remote_fetch_capabilities
    }
    if receiver_capabilities:
        runtime_config.set_engine_specific(
            KV_HINT_TRANSFER_REMOTE_FETCH_CAPABILITIES_RUNTIME_KEY,
            json.dumps(receiver_capabilities),
        )
    runtime_config.set_engine_specific(
        KV_HINT_TRANSFER_WORKER_TYPE_RUNTIME_KEY,
        json.dumps(transfer_hint_worker_type),
    )
    runtime_config.set_engine_specific(
        KV_HINT_TRANSFER_CAPABILITY_KEY, json.dumps(True)
    )


def publish_kv_hint_capabilities(
    runtime_config: ModelRuntimeConfig,
    engine_args: AsyncEngineArgs,
    worker_type: WorkerType,
    dp_range: tuple[int, int] = (0, 1),
    *,
    publish_source_endpoints: bool = True,
) -> None:
    """Publish each versioned KV hint capability that vLLM supports."""
    _publish_kv_transfer_hint_capability(
        runtime_config,
        engine_args,
        worker_type,
        dp_range,
        publish_source_endpoints=publish_source_endpoints,
    )
