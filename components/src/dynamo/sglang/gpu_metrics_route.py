# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in frontend route for SGLang GPU snapshots. No CUDA imports on the frontend."""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections import defaultdict
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import parse_qs

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from dynamo.llm import FrontendExtensionContext, FrontendRoute
    from dynamo.runtime import Client

_MAX_AGE_S = 5.0
_RPC_TIMEOUT_S = 2.0


def snapshot_endpoint(namespace: str, model: str) -> str:
    # Model paths and aliases can contain characters outside the endpoint grammar.
    key = hashlib.sha256(model.encode()).hexdigest()[:24]
    return f"{namespace}.sglang_gpu_metrics.snapshot_{key}"


class _Device(BaseModel):
    cuda_ordinal: int = Field(ge=0)
    uuid: str | None = Field(
        default=None, pattern=r"^GPU-[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$"
    )
    value: float | None = Field(default=None, ge=0, le=100)
    sampled_at_unix_seconds: float | None = Field(default=None, allow_inf_nan=False)
    error: str | None = None


class _Node(BaseModel):
    role: Literal["aggregated", "prefill", "decode"]
    node_rank: int = Field(ge=0)
    nnodes: int = Field(ge=1)
    group: str | None = Field(default=None, exclude=True)
    devices: list[_Device]
    error: str | None = None


def _summarize(nodes: dict[int, _Node], errors: dict[str, str], now: float) -> dict:
    # A UUID may be reported by multiple instances. A device shared between
    # roles has no attributable split, even when only one has a fresh sample.
    owners: dict[str, set[str]] = defaultdict(set)
    latest: dict[str, tuple[float, float | None]] = {}
    roles = set()
    ranks: dict[tuple[str, str, int], set[int]] = defaultdict(set)
    complete = bool(nodes) and not errors
    for node in nodes.values():
        roles.add(node.role)
        if node.node_rank >= node.nnodes:
            complete = False
        if node.nnodes > 1:
            if node.group:
                ranks[node.role, node.group, node.nnodes].add(node.node_rank)
            else:
                complete = False
        if node.error or not node.devices:
            complete = False
        for card in node.devices:
            if card.uuid:
                owners[card.uuid].add(node.role)
            at = card.sampled_at_unix_seconds
            if (
                node.error
                or card.error
                or not card.uuid
                or card.value is None
                or at is None
            ):
                card.error = card.error or node.error or "invalid_sample"
            elif not 0 <= now - at <= _MAX_AGE_S:
                card.error = "stale_sample"
            if card.error:
                card.value = None
                complete = False
            elif card.uuid and at is not None:
                previous = latest.get(card.uuid)
                if previous is None or at > previous[0]:
                    latest[card.uuid] = (at, card.value)
                elif at == previous[0] and card.value != previous[1]:
                    # Conflicting reports of the same sample have no winner.
                    latest[card.uuid] = (at, None)

    if any(len(seen) != size for (_, _, size), seen in ranks.items()):
        complete = False
    summary = {}
    for role in sorted(roles):
        cards = [u for u, workers in owners.items() if role in workers]
        shared = sum(len(owners[u]) > 1 for u in cards)
        readings = [latest[u] for u in cards if len(owners[u]) == 1 and u in latest]
        values = [value for _, value in readings if value is not None]
        times = [at for at, value in readings if value is not None]
        conflicts = len(readings) - len(values)
        summary[role] = {
            "known_gpus": len(cards),
            "shared_gpus": shared,
            "conflicting_gpus": conflicts,
            "sampled_gpus": len(values),
            "mean_percent": sum(values) / len(values) if values else None,
            "oldest_sampled_at_unix_seconds": min(times, default=None),
            "newest_sampled_at_unix_seconds": max(times, default=None),
        }
        if shared or conflicts:
            complete = False
    return {
        "observed_at_unix_seconds": now,
        "complete": complete,
        "workers": {str(key): node.model_dump() for key, node in nodes.items()},
        "errors": errors,
        "gpu_utilization": {"source": "NVML_GPU_UTILIZATION_SAMPLES", "roles": summary},
    }


class _Snapshots:
    def __init__(self, endpoint: str):
        self.endpoint = endpoint
        self.client: Client | None = None
        self._init = asyncio.Lock()
        self._slots = asyncio.Semaphore(32)

    async def _one(self, client: Client, worker: int) -> _Node:
        # Bound queueing as well as the RPC, so a large stalled deployment
        # cannot consume the route deadline and lose the successful replies.
        async with asyncio.timeout(_RPC_TIMEOUT_S), self._slots:
            stream = await client.direct({}, worker, annotated=False)
            (reply,) = [value async for value in stream]
            return _Node.model_validate(reply)

    async def collect(self, ctx: FrontendExtensionContext) -> dict:
        async with self._init:
            if self.client is None:
                self.client = await ctx.runtime.endpoint(self.endpoint).client()
        client = self.client
        ids = sorted(client.instance_ids())
        if not ids:
            try:
                ids = sorted(await asyncio.wait_for(client.wait_for_instances(), 0.5))
            except asyncio.TimeoutError:
                pass
        replies = await asyncio.gather(
            *(self._one(client, worker) for worker in ids), return_exceptions=True
        )
        errors = {}
        nodes = {}
        for worker, reply in zip(ids, replies, strict=True):
            if isinstance(reply, BaseException):
                errors[str(worker)] = (
                    "invalid_response"
                    if isinstance(reply, ValueError)
                    else "worker_unavailable"
                )
            else:
                nodes[worker] = reply
        return _summarize(nodes, errors, time.time())


def routes() -> list[FrontendRoute]:
    """Register the diagnostic only when explicitly loaded as a route extension."""
    from dynamo.llm import FrontendResponse, FrontendRoute

    snapshots = lru_cache(maxsize=64)(_Snapshots)

    async def handler(ctx: FrontendExtensionContext) -> Any:
        query = parse_qs(ctx.query_string, keep_blank_values=True)
        models = query.get("model", [])
        if len(models) != 1 or not models[0]:
            return FrontendResponse(400, {"error": "Specify one model"})
        model = models[0]
        visible = ctx.model_namespaces(model)
        if not visible:
            return FrontendResponse(404, {"error": "Unknown model"})
        namespaces = query.get("namespace", visible)
        if len(namespaces) != 1:
            return FrontendResponse(400, {"error": "Specify one namespace"})
        namespace = namespaces[0]
        if namespace not in visible:
            return FrontendResponse(404, {"error": "Unknown deployment"})
        client = snapshots(snapshot_endpoint(namespace, model))
        result = {"model": model, "namespace": namespace, **await client.collect(ctx)}
        return result if result["workers"] else FrontendResponse(503, result)

    return [FrontendRoute("GET", "/metrics/workers", handler, timeout_s=5)]
