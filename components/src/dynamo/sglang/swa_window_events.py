# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in publication of SGLang sliding-window resume points.

SGLang can resume a cached prefix of a sliding-window model only where the
whole window ending at a block is still cached. With the opt-in, SGLang
publishes the blocks whose window state it holds as a window cache group, the
KV event publisher derives from them the blocks it can resume from
(checkpoints), and the Router credits the worker's cached prefix only up to
one. Without it, the Router credits every cached attention block, including
blocks whose window was evicted.
"""

from __future__ import annotations

import json
from typing import Any

from dynamo.common.utils.env import env_bool

SWA_KV_EVENTS_ENV = "DYN_SGLANG_SWA_KV_EVENTS"
# The group index SGLang puts on its window events (its
# SLIDING_WINDOW_GROUP_IDX). Attention events carry none, and recurrent-state
# checkpoints use 1.
SWA_WINDOW_GROUP_IDX = 2
# The SGLang KV events option that turns window events on.
SWA_WINDOW_EVENTS_OPTION = "publish_sliding_window_blocks"


def swa_window_events_enabled() -> bool:
    """Whether the worker opted in to window events, from the environment only."""
    return env_bool(SWA_KV_EVENTS_ENV)


def kv_events_config_with_swa_window_events(
    kv_events_config: str | None, *, enabled: bool, supported: bool
) -> str | None:
    """Ask SGLang for window events when the opt-in is set.

    Raises ``ValueError`` when the opt-in is set but the configuration cannot
    publish window events, so a misconfigured worker fails at startup instead
    of being credited as if it held no window.
    """
    if not enabled:
        return kv_events_config

    config: Any = None
    if kv_events_config:
        try:
            config = json.loads(kv_events_config)
        except json.JSONDecodeError:
            config = None
    if not isinstance(config, dict) or config.get("publisher", "null") == "null":
        raise ValueError(
            f"{SWA_KV_EVENTS_ENV} requires KV events: pass --kv-events-config "
            'with a publisher, for example {"publisher": "zmq"}'
        )
    if config.get("format", "dynamo") != "dynamo":
        raise ValueError(
            f'{SWA_KV_EVENTS_ENV} requires the "dynamo" KV event format; '
            f'remove "format" from --kv-events-config or set it to "dynamo"'
        )
    if not supported:
        raise ValueError(
            f"{SWA_KV_EVENTS_ENV} is set, but the installed SGLang cannot publish "
            f"sliding-window events (no {SWA_WINDOW_EVENTS_OPTION!r} KV events option)"
        )

    config["format"] = "dynamo"
    config[SWA_WINDOW_EVENTS_OPTION] = True
    return json.dumps(config)


def check_swa_window_worker(
    *,
    disable_radix_cache: bool,
    enable_local_indexer: bool,
    disaggregation_mode: str | None,
) -> None:
    """Reject worker settings under which window checkpoints cannot be used.

    The publisher announces a hybrid worker through its local indexer, and
    window events exist only while SGLang caches prefixes. Disaggregated
    serving is not supported yet.
    """
    if disable_radix_cache:
        raise ValueError(
            f"{SWA_KV_EVENTS_ENV} requires prefix caching; remove --disable-radix-cache"
        )
    if not enable_local_indexer:
        raise ValueError(f"{SWA_KV_EVENTS_ENV} requires the worker's local indexer")
    if disaggregation_mode not in (None, "null"):
        raise ValueError(
            f"{SWA_KV_EVENTS_ENV} does not support disaggregated serving yet "
            f"(disaggregation mode {disaggregation_mode!r})"
        )


def swa_window_layout() -> dict[str, list[int]]:
    """The cache group layout a worker with window events advertises."""
    return {"recurrent_groups": [SWA_WINDOW_GROUP_IDX]}
