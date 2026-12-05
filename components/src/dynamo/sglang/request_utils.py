# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Mapping
from typing import Any

from dynamo.health_check import HEALTH_CHECK_KEY
from dynamo.llm.exceptions import InvalidArgument


def request_cache_salt(request: Mapping[str, Any]) -> str | None:
    """Return the first non-empty cache salt, preferring resolved routing hints."""
    if (assignment := request.get("scorer_assignment")) is not None:
        # The KV router scopes its cache key; SGLang composes the same namespace.
        return assignment.get("cache_salt")
    extra_args = request.get("extra_args") or {}
    for source in (
        request.get("routing"),
        extra_args.get("nvext") if isinstance(extra_args, Mapping) else None,
        request.get("nvext"),
        request,
    ):
        if isinstance(source, Mapping):
            salt = source.get("cache_salt")
            if salt:
                return salt
    return None


def scorer_owner_kwargs(server_args: Any, request: Mapping[str, Any]) -> dict[str, str]:
    """Forward the frontend's selected owner only on workers exporting to it."""
    owners = getattr(server_args, "activation_monitor_sidecar_owners", None)
    assignment = request.get("scorer_assignment")
    if assignment is None:
        if owners is None or request.get(HEALTH_CHECK_KEY):
            # Worker-local canaries use SGLang's configured default.
            return {}
        raise InvalidArgument("Named scorer workers require a frontend-selected owner")
    owner = assignment.get("owner") if isinstance(assignment, Mapping) else None
    if not isinstance(owner, str) or not owners or owner not in owners:
        raise InvalidArgument("Selected scorer owner is not configured on this worker")
    return {"scorer_owner": owner}
