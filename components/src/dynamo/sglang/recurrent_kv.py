# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recurrent-state checkpoint events for hybrid models served by SGLang.

A hybrid model (attention plus Mamba, Gated DeltaNet, KDA or short-conv layers)
can resume a cached prefix only where SGLang's radix cache kept a recurrent
state. With ``KVEventsConfig.publish_recurrent_checkpoints``
(sgl-project/sglang#51647) SGLang publishes one tagged ``BlockStored`` per cached
state, keyed by the hash of the node's last page, and a tagged ``BlockRemoved``
when the state is evicted, in every storage tier it caches the state in.

The worker's event normalizer joins the engine's recurrent groups and publishes
one ``recurrent_checkpoint`` event per complete checkpoint. SGLang has a single
recurrent group, so each of its state events becomes one checkpoint event. The
router records those checkpoints per worker and tier and credits a hybrid
worker only up to its deepest checkpoint, at the hashes the worker actually
publishes. SGLang keeps states on ``lcm(Mamba chunk, page_size)`` boundaries,
which the router needs no description of.

This module decides whether a worker may enable that publication and describes
the worker to the router, the way ``dynamo.vllm.cache_info`` does for vLLM: the
layout is the engine's recurrent groups, and a non-empty list marks the worker
as hybrid.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from dynamo.common.utils.env import env_bool
from dynamo.sglang._compat import (
    get_sglang_model_config,
    sglang_mamba_radix_cache_archs,
    sglang_supports_recurrent_checkpoint_events,
)

logger = logging.getLogger(__name__)

RECURRENT_KV_EVENTS_ENV = "DYN_SGLANG_RECURRENT_KV_EVENTS"
# SGLang's MAMBA component is a single KV cache group. Its events carry this
# index, matching vLLM's numbering where the attention group is 0; attention
# events carry none.
MAMBA_GROUP_IDX = 1
# HF ``layer_types`` / ``layers_block_type`` values SGLang serves with the
# MAMBA radix-cache component.
_RECURRENT_LAYER_TYPES = frozenset(
    {
        "mamba",
        "mamba2",
        "linear_attention",
        "gated_delta_net",
        "gdn",
        "kda",
        "short_conv",
        "conv",
    }
)


def recurrent_kv_events_enabled() -> bool:
    """Whether the operator opted in to recurrent checkpoint publication."""
    return env_bool(RECURRENT_KV_EVENTS_ENV)


@dataclass(frozen=True)
class SglangRecurrentKvLayout:
    """What the publisher and the router need to know about a hybrid worker."""

    # The engine's recurrent cache groups, which the publisher joins.
    recurrent_groups: list[int]

    def runtime_metadata(self) -> dict[str, Any]:
        return {"recurrent_groups": self.recurrent_groups}


def _model_config(server_args: Any) -> Any:
    return get_sglang_model_config(server_args)


def sglang_model_has_recurrent_layers(server_args: Any) -> bool:
    """Whether SGLang serves this model with a MAMBA radix-cache component.

    SGLang can select the Mamba cache through a model-specific override
    (e.g. Inkling). Keep the config checks for versions without that flag
    and for hybrid models with the radix cache disabled.
    """
    if getattr(server_args, "uses_mamba_radix_cache", False) is True:
        return True
    model_config = _model_config(server_args)
    hf_config = getattr(model_config, "hf_config", None)
    architectures = list(getattr(hf_config, "architectures", None) or [])
    if any(arch in sglang_mamba_radix_cache_archs() for arch in architectures):
        return True
    registered = getattr(model_config, "linear_attn_registry_result", None)
    if registered is not None and registered[0].uses_mamba_radix_cache:
        return True
    text_config = getattr(model_config, "hf_text_config", None) or hf_config
    for attr in ("layer_types", "layers_block_type"):
        kinds = getattr(text_config, attr, None)
        if isinstance(kinds, (list, tuple)) and any(
            str(kind).lower() in _RECURRENT_LAYER_TYPES for kind in kinds
        ):
            return True
    return bool(getattr(text_config, "linear_attn_config", None))


def _kv_events_config_publishes(server_args: Any) -> bool:
    raw = getattr(server_args, "kv_events_config", None)
    if not raw:
        return False
    try:
        config = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return False
    return isinstance(config, dict) and config.get("publisher", "null") != "null"


def sglang_recurrent_kv_layout(
    server_args: Any, *, enabled: bool = False
) -> SglangRecurrentKvLayout | None:
    """Validate the worker before enabling checkpoint publication.

    Fails closed, like the vLLM publisher: a hybrid worker that the router
    would wait on for checkpoints that never arrive raises instead of silently
    publishing attention only. A model without recurrent layers is left alone,
    whatever the option says.
    """
    if not enabled:
        return None
    if not sglang_model_has_recurrent_layers(server_args):
        logger.info(
            "%s is set but the model has no recurrent layers; publishing "
            "attention KV events only",
            RECURRENT_KV_EVENTS_ENV,
        )
        return None
    if not _kv_events_config_publishes(server_args):
        raise ValueError(
            f"{RECURRENT_KV_EVENTS_ENV} requires KV cache events: pass "
            "--kv-events-config with a non-null publisher"
        )
    if getattr(server_args, "disable_radix_cache", False):
        raise ValueError(
            f"{RECURRENT_KV_EVENTS_ENV} requires the radix cache "
            "(remove --disable-radix-cache)"
        )
    if not sglang_supports_recurrent_checkpoint_events():
        raise ValueError(
            "The installed SGLang cannot publish recurrent checkpoints "
            "(KVEventsConfig has no publish_recurrent_checkpoints; needs "
            "sgl-project/sglang#51647)"
        )
    layout = SglangRecurrentKvLayout(recurrent_groups=[MAMBA_GROUP_IDX])
    logger.info("Recurrent KV events enabled: recurrent group %s", MAMBA_GROUP_IDX)
    return layout
