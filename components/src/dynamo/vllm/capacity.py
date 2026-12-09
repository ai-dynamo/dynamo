# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import logging
from typing import Any

from dynamo.common.token_budget import TokenBudget, publish_token_budget

logger = logging.getLogger(__name__)

# Must match `MAX_LOGPROBS_RUNTIME_KEY` in
# `lib/model-card/src/local_model/runtime_config.rs`.
MAX_LOGPROBS_RUNTIME_KEY = "max_logprobs"


def publish_vllm_max_logprobs(runtime_config: Any, model_config: Any) -> None:
    """Publish the engine's ``max_logprobs`` so the frontend applies the same limit."""
    max_logprobs = model_config.max_logprobs
    if max_logprobs == -1:
        # vLLM's "no cap": it checks requests against the vocabulary size.
        max_logprobs = model_config.get_vocab_size()
    runtime_config.set_engine_specific(
        MAX_LOGPROBS_RUNTIME_KEY, json.dumps(max_logprobs)
    )


def publish_vllm_token_budget(runtime_config: Any, max_model_len: int | None) -> None:
    """Publish vLLM's request-overflow contract to the Dynamo frontend."""
    if max_model_len is None:
        return
    publish_token_budget(
        runtime_config,
        TokenBudget(
            combined_limit=max_model_len,
            reject_prompt_overflow=True,
            # vLLM caps oversized output budgets instead of rejecting them.
            reject_total_overflow=False,
        ),
    )


def vllm_hash_lookahead_tokens(vllm_config: Any) -> int:
    """How many tokens past each block vLLM's block hashes cover.

    vLLM resolves this as ``VllmConfig.num_hash_lookahead_tokens``: zero for plain
    hashes, one for EAGLE-family drafters, and the speculative token count for
    multi-module MTP. Older vLLM has no such attribute and keeps plain hashes.
    """
    return getattr(vllm_config, "num_hash_lookahead_tokens", 0)


def publish_vllm_lookahead_block_hashing(runtime_config: Any, vllm_config: Any) -> None:
    """Tell the router how many tokens past each block vLLM's block hashes cover.

    The frontend hashes prompts with the same lookahead so its request-side hashes
    match the worker's KV events.
    """
    lookahead_tokens = vllm_hash_lookahead_tokens(vllm_config)
    if lookahead_tokens > 0:
        runtime_config.hash_lookahead_tokens = lookahead_tokens


def per_rank_kv_blocks(
    total_kv_blocks: int | None, data_parallel_size: int
) -> int | None:
    """Estimate rank capacity from vLLM's process-wide DP aggregate.

    The arithmetic mean assumes homogeneous ranks; exact division does not prove equality.
    TODO(rank-aware-kv-capacity): consume a per-rank Control response when vLLM exposes one,
    then publish the rank vector atomically instead of upgrading this quotient to exact data.
    """
    if total_kv_blocks is None:
        return None

    if data_parallel_size <= 1 or total_kv_blocks <= 0:
        return total_kv_blocks

    per_rank = total_kv_blocks // data_parallel_size
    if per_rank == 0:
        logger.warning(
            "vLLM reported fewer total KV blocks (%s) than DP ranks (%s); "
            "publishing 1 block per rank",
            total_kv_blocks,
            data_parallel_size,
        )
        return 1

    remainder = total_kv_blocks % data_parallel_size
    if remainder:
        logger.warning(
            "vLLM reported aggregate KV blocks (%s) not divisible by DP ranks (%s); "
            "publishing floor per-rank capacity %s",
            total_kv_blocks,
            data_parallel_size,
            per_rank,
        )

    return per_rank


def get_metrics_model_name(config: Any) -> str:
    return str(
        getattr(config, "served_model_name", None) or getattr(config, "model", "")
    )


def _as_mapping(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None
    if hasattr(value, "model_dump"):
        dumped = value.model_dump()
        return dumped if isinstance(dumped, dict) else None
    if hasattr(value, "__dict__"):
        return vars(value)
    return None


def get_spec_decode_runtime_data(
    config: Any, vllm_config: Any
) -> dict[str, Any] | None:
    spec_config = getattr(vllm_config, "speculative_config", None)
    if spec_config is None:
        engine_args = getattr(config, "engine_args", None)
        spec_config = getattr(engine_args, "speculative_config", None)
    spec = _as_mapping(spec_config)
    if not spec:
        return None

    try:
        nextn = int(spec.get("num_speculative_tokens") or 0)
    except (TypeError, ValueError):
        return None
    if nextn <= 0:
        return None

    data: dict[str, Any] = {"nextn": nextn, "source": "backend_config"}
    method = spec.get("method")
    if method:
        data["method"] = str(method)
    return data
