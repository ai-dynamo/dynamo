# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Helpers for the generation-first disaggregated handoff (opt-in).

By default the prefill worker answers only after its context step finishes, and the
frontend's ``PrefillRouter`` dispatches the decode leg after that. With
``--gen-first-disagg`` the prefill worker instead yields one early *bootstrap* output
(host, port, room) right after it submits the context-only request, so the decode leg
is dispatched while the context step runs (the route the SGLang backend already
uses). The decode worker then builds generation-only params from ``bootstrap_info``
and TensorRT-LLM's generation-first transfer pulls the KV cache and the first tokens
from the context worker's info endpoint.

``DisaggScheduleStyle`` requires a TensorRT-LLM build that supports generation-first
scheduling; on older wheels the import is absent and ``GEN_FIRST_AVAILABLE`` is False.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

try:  # Requires a TensorRT-LLM build with generation-first scheduling.
    from tensorrt_llm.disaggregated_params import DisaggScheduleStyle
    from tensorrt_llm.llmapi import DisaggregatedParams

    GEN_FIRST_AVAILABLE = True
except ImportError:
    DisaggScheduleStyle = None  # type: ignore[assignment,misc]
    DisaggregatedParams = None  # type: ignore[assignment,misc]
    GEN_FIRST_AVAILABLE = False

_TCP_PREFIX = "tcp://"
_MAX_PORT = 65535
_MAX_ROOM = 1 << 64


def split_ctx_info_endpoint(endpoint: Any) -> tuple[str, int]:
    """Split TensorRT-LLM's context info endpoint (``tcp://host:port``) into host and port."""
    if isinstance(endpoint, (list, tuple)):
        endpoint = endpoint[0] if endpoint else None
    if not isinstance(endpoint, str) or not endpoint.startswith(_TCP_PREFIX):
        raise ValueError(f"context info endpoint is not tcp://host:port: {endpoint!r}")
    host, _, port_text = endpoint[len(_TCP_PREFIX) :].rpartition(":")
    port = int(port_text)
    if not host or not 0 < port <= _MAX_PORT:
        raise ValueError(f"context info endpoint is not tcp://host:port: {endpoint!r}")
    return host, port


def context_bootstrap(engine_disaggregated_params: Any) -> Optional[tuple[str, int]]:
    """The context worker's (host, port), or None (with a warning) when unusable."""
    try:
        params = engine_disaggregated_params or {}
        return split_ctx_info_endpoint(params.get("ctx_info_endpoint"))
    except Exception as e:
        logging.warning(
            "--gen-first-disagg declined on prefill (requests stay context-first): %s",
            e,
        )
        return None


def mark_generation_first(disaggregated_params: Any) -> None:
    """Schedule a context-only request generation-first."""
    disaggregated_params.schedule_style = DisaggScheduleStyle.GENERATION_FIRST


def build_bootstrap_output(
    disaggregated_params: Any, bootstrap: Optional[tuple[str, int]]
) -> Optional[dict]:
    """The early prefill output that lets the frontend dispatch decode now.

    Shape required by the frontend's ``PrefillRouter``: ``bootstrap_host``,
    ``bootstrap_port`` and ``bootstrap_room`` in ``disaggregated_params``, a non-null
    ``ctx_request_id`` for a context_only handoff, and no ``finish_reason`` (not
    terminal). ``bootstrap_room`` is the request's ``disagg_request_id``, the id the
    context engine runs the request under. Returns None unless the request was
    scheduled generation-first or ``bootstrap`` is None (flag off or declined).
    """
    if (
        bootstrap is None
        or disaggregated_params is None
        or disaggregated_params.request_type != "context_only"
        or disaggregated_params.schedule_style != DisaggScheduleStyle.GENERATION_FIRST
        or disaggregated_params.disagg_request_id is None
    ):
        return None
    host, port = bootstrap
    room = int(disaggregated_params.disagg_request_id)
    return {
        "token_ids": [],
        "disaggregated_params": {
            "bootstrap_host": host,
            "bootstrap_port": port,
            "bootstrap_room": room,
            "ctx_request_id": room,
            "request_type": "context_only",
        },
    }


def is_bootstrap_output(res: Any) -> bool:
    """True for an output built by :func:`build_bootstrap_output`."""
    if not isinstance(res, dict):
        return False
    params = res.get("disaggregated_params")
    return (
        "finish_reason" not in res
        and not res.get("token_ids")
        and isinstance(params, dict)
        and "bootstrap_room" in params
    )


def build_decode_params(bootstrap_info: dict) -> Any:
    """Generation-only params for a decode leg dispatched from ``bootstrap_info``."""
    host = bootstrap_info.get("bootstrap_host")
    port = int(bootstrap_info["bootstrap_port"])
    room = int(bootstrap_info["bootstrap_room"])
    if not isinstance(host, str) or not host or not 0 < port <= _MAX_PORT:
        raise ValueError(f"invalid bootstrap_info for decode: {bootstrap_info!r}")
    if not 0 <= room < _MAX_ROOM:
        raise ValueError(f"invalid bootstrap_room for decode: {room}")
    return DisaggregatedParams(
        request_type="generation_only",
        schedule_style=DisaggScheduleStyle.GENERATION_FIRST,
        ctx_request_id=room,
        disagg_request_id=room,
        ctx_info_endpoint=f"{_TCP_PREFIX}{host}:{port}",
        ctx_dp_rank=None,
    )
