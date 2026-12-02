# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Derive vLLM MooncakeStoreConnector metadata for Dynamo's shared KV cache router."""

from __future__ import annotations

import copy
import json
import logging
import os
from types import SimpleNamespace
from typing import Any

from .kv_connector_protocols import MULTI_CONNECTOR_WRAPPERS

logger = logging.getLogger(__name__)

# Matches `VLLM_MOONCAKE_STORE_RUNTIME_KEY` in `lib/llm/src/kv_router/shared_cache.rs`.
VLLM_MOONCAKE_STORE_RUNTIME_KEY = "vllm_mooncake_store"
MOONCAKE_STORE_CONNECTOR = "MooncakeStoreConnector"
SUPPORTED_HASH_ALGOS = ("sha256", "sha256_cbor")


def _extract_mooncake_connector(
    kv_transfer_config: Any,
) -> tuple[str | None, dict[str, Any], dict[str, Any] | None] | None:
    """Return `(kv_role, extra_config, sub_config)` for MooncakeStoreConnector."""
    if kv_transfer_config is None:
        return None
    connector = getattr(kv_transfer_config, "kv_connector", None)
    extra = getattr(kv_transfer_config, "kv_connector_extra_config", None) or {}
    if not isinstance(extra, dict):
        return None

    if connector == MOONCAKE_STORE_CONNECTOR:
        return getattr(kv_transfer_config, "kv_role", None), extra, None

    if connector in MULTI_CONNECTOR_WRAPPERS:
        sub_configs = extra.get("connectors")
        if not isinstance(sub_configs, list):
            return None
        for sub in sub_configs:
            if not isinstance(sub, dict):
                continue
            if sub.get("kv_connector") != MOONCAKE_STORE_CONNECTOR:
                continue
            sub_extra = sub.get("kv_connector_extra_config") or {}
            if not isinstance(sub_extra, dict):
                return None
            kv_role = sub.get("kv_role", getattr(kv_transfer_config, "kv_role", None))
            return kv_role, sub_extra, sub

    return None


def _mooncake_tenant_id() -> str:
    config_path = os.getenv("MOONCAKE_CONFIG_PATH")
    if not config_path:
        return "default"
    try:
        with open(config_path, encoding="utf-8") as config_file:
            parsed = json.load(config_file)
    except (OSError, ValueError) as exc:
        logger.warning(
            "Failed to read MOONCAKE_CONFIG_PATH %s for tenant_id: %s",
            config_path,
            exc,
        )
        return "default"
    if not isinstance(parsed, dict):
        return "default"
    tenant = parsed.get("tenant_id")
    if tenant is None:
        return "default"
    return str(tenant).strip() or "default"


def _build_child_vllm_config(
    vllm_config: Any,
    sub_config: dict[str, Any] | None,
    kv_role: str | None,
    extra_config: dict[str, Any],
) -> Any:
    """Return a shallow copy of `vllm_config` bound to the nested Mooncake connector."""
    if sub_config is None:
        return vllm_config
    child_vllm_config = copy.copy(vllm_config)
    parent_ktc = getattr(vllm_config, "kv_transfer_config", None)
    try:
        from vllm.config.kv_transfer import KVTransferConfig
    except ImportError:
        KVTransferConfig = None  # type: ignore[assignment,misc]

    if KVTransferConfig is not None and isinstance(parent_ktc, KVTransferConfig):
        child_kwargs = dict(sub_config)
        if "engine_id" not in child_kwargs and parent_ktc.engine_id is not None:
            child_kwargs["engine_id"] = parent_ktc.engine_id
        child_vllm_config.kv_transfer_config = KVTransferConfig(**child_kwargs)
    else:
        child_vllm_config.kv_transfer_config = SimpleNamespace(
            kv_connector=MOONCAKE_STORE_CONNECTOR,
            kv_role=kv_role,
            kv_connector_extra_config=extra_config,
        )
    return child_vllm_config


def _resolve_cache_prefix(
    extra_config: dict[str, Any],
    vllm_config: Any,
    sub_config: dict[str, Any] | None,
    kv_role: str | None,
) -> str | None:
    prefix = str(extra_config.get("cache_prefix", "") or "")
    if prefix != "auto":
        return prefix
    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker import (
            _resolve_cache_prefix as vllm_resolve_cache_prefix,
        )

        target_config = _build_child_vllm_config(
            vllm_config, sub_config, kv_role, extra_config
        )
        return str(vllm_resolve_cache_prefix(target_config))
    except Exception as exc:
        logger.warning(
            "Could not resolve MooncakeStore cache_prefix='auto'; "
            "omitting vllm_mooncake_store metadata: %s",
            exc,
        )
        return None


def _tp_replication_factor(
    model_config: Any,
    tp_size: int,
    dcp_size: int,
    is_mla_model: bool,
) -> int:
    if dcp_size > 1:
        return 1
    if is_mla_model:
        return tp_size
    get_kv_heads = getattr(model_config, "get_total_num_kv_heads", None)
    if callable(get_kv_heads):
        try:
            num_kv_heads = int(get_kv_heads())
            if num_kv_heads > 0:
                return max(1, tp_size // num_kv_heads)
        except (AttributeError, TypeError, ValueError) as exc:
            logger.warning(
                "Could not determine total KV heads for MooncakeStore "
                "tp_replication_factor; falling back to 1: %s",
                exc,
            )
    return 1


def _resolve_group_ids(
    vllm_config: Any,
    model_config: Any,
    key_layout: str,
    enable_lookup: bool,
) -> list[int] | None:
    kv_cache_config = getattr(vllm_config, "kv_cache_config", None)
    prefix_cacheable = getattr(kv_cache_config, "prefix_cacheable_group_ids", None)
    if isinstance(prefix_cacheable, (list, tuple)) and len(prefix_cacheable) > 0:
        return list(range(len(prefix_cacheable)))

    kv_cache_groups = (
        getattr(kv_cache_config, "kv_cache_groups", None)
        or getattr(vllm_config, "kv_cache_groups", None)
        or getattr(model_config, "kv_cache_groups", None)
    )
    has_multiple_groups = (
        isinstance(kv_cache_groups, (list, tuple)) and len(kv_cache_groups) > 1
    )
    is_hybrid = bool(getattr(model_config, "is_hybrid", False))
    has_inner_state = bool(getattr(model_config, "has_inner_state", False))

    if has_multiple_groups or is_hybrid or has_inner_state:
        if enable_lookup and key_layout == "rank_local":
            logger.warning(
                "Skipping automatic vllm_mooncake_store metadata for hybrid/"
                "multi-group model in rank_local layout without explicit "
                "prefix_cacheable_group_ids; configure logical_page or explicit "
                "group_ids if shared-cache routing is desired."
            )
            return None
    return [0]


def get_mooncake_store_runtime_data(
    vllm_config: Any,
    block_size: int | None = None,
) -> dict[str, Any] | None:
    """Derive `vllm_mooncake_store` metadata from `vllm_config`, or `None` if absent."""
    kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
    extracted = _extract_mooncake_connector(kv_transfer_config)
    if extracted is None:
        return None
    kv_role, extra_config, sub_config = extracted
    enable_lookup = bool(extra_config.get("enable_lookup", True))

    model_config = getattr(vllm_config, "model_config", None)
    cache_config = getattr(vllm_config, "cache_config", None)
    parallel_config = getattr(vllm_config, "parallel_config", None)
    if model_config is None or cache_config is None:
        return None

    raw_model = str(getattr(model_config, "model", "") or "")
    model_name = raw_model.rstrip("/").split("/")[-1]
    if not model_name:
        return None

    effective_block_size = block_size or getattr(cache_config, "block_size", None)
    try:
        resolved_block_size = int(effective_block_size or 0)
    except (TypeError, ValueError):
        return None
    if resolved_block_size <= 0:
        return None

    hash_algo = str(
        getattr(cache_config, "prefix_caching_hash_algo", None) or "sha256"
    )
    if hash_algo not in SUPPORTED_HASH_ALGOS:
        logger.warning(
            "Skipping vllm_mooncake_store metadata for unsupported hash_algo=%r",
            hash_algo,
        )
        return None

    cache_prefix = _resolve_cache_prefix(
        extra_config, vllm_config, sub_config, kv_role
    )
    if cache_prefix is None:
        return None

    tp_size = max(1, int(getattr(parallel_config, "tensor_parallel_size", 1) or 1))
    pp_size = max(1, int(getattr(parallel_config, "pipeline_parallel_size", 1) or 1))
    pcp_size = max(
        1, int(getattr(parallel_config, "prefill_context_parallel_size", 1) or 1)
    )
    dcp_size = max(
        1, int(getattr(parallel_config, "decode_context_parallel_size", 1) or 1)
    )
    is_mla_model = bool(getattr(model_config, "use_mla", False))
    tp_replication_factor = _tp_replication_factor(
        model_config, tp_size, dcp_size, is_mla_model
    )

    uses_canonical_store = (
        extra_config.get("store_tp_size") is not None
        or extra_config.get("enable_store_tp_lcm") is True
    )
    key_layout = "logical_page" if uses_canonical_store else "rank_local"
    group_ids = _resolve_group_ids(
        vllm_config, model_config, key_layout, enable_lookup
    )
    if group_ids is None:
        return None

    spec_config = getattr(vllm_config, "speculative_config", None)
    use_eagle_fn = getattr(spec_config, "use_eagle_block_drop", None)
    use_eagle = bool(use_eagle_fn()) if callable(use_eagle_fn) else False
    num_hash_lookahead_tokens = max(
        0, int(getattr(vllm_config, "num_hash_lookahead_tokens", 0) or 0)
    )

    return {
        "model_name": model_name,
        "block_size": resolved_block_size,
        "hash_algo": hash_algo,
        "none_hash_seed": os.getenv("PYTHONHASHSEED"),
        "tenant_id": _mooncake_tenant_id(),
        "tp_size": tp_size,
        "pp_size": pp_size,
        "pcp_size": pcp_size,
        "dcp_size": dcp_size,
        "is_mla_model": is_mla_model,
        "tp_replication_factor": tp_replication_factor,
        "group_ids": group_ids,
        "cache_prefix": cache_prefix,
        "store_namespace": "",
        "key_layout": key_layout,
        "kv_events_endpoint": os.getenv("DYN_MOONCAKE_KV_EVENTS_ENDPOINT") or None,
        "enable_lookup": enable_lookup,
        "use_eagle": use_eagle,
        "num_hash_lookahead_tokens": num_hash_lookahead_tokens,
    }


def publish_vllm_mooncake_store_config(
    runtime_config: Any,
    vllm_config: Any,
    block_size: int | None = None,
) -> dict[str, Any] | None:
    """Publish `vllm_mooncake_store` metadata to `runtime_config` when active."""
    try:
        data = get_mooncake_store_runtime_data(vllm_config, block_size=block_size)
        if data is not None:
            runtime_config.set_engine_specific(
                VLLM_MOONCAKE_STORE_RUNTIME_KEY, json.dumps(data)
            )
            logger.info("Published vLLM MooncakeStore runtime metadata for router use.")
        return data
    except Exception as exc:
        logger.warning(
            "Failed to attach vLLM MooncakeStore runtime metadata to registration: %s",
            exc,
        )
        return None
