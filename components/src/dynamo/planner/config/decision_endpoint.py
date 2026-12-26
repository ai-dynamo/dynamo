# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validation of the decision endpoint of ``agent_scaling``."""

from __future__ import annotations

import ipaddress
import re
from typing import Any
from urllib.parse import urlsplit


def _is_loopback(hostname: str) -> bool:
    host = hostname.rstrip(".").lower()
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def decision_endpoint_origin(base_url: Any, api_key_env: Any = None) -> str:
    """Validate the decision endpoint before a client is created for it."""
    if not isinstance(base_url, str) or not base_url or base_url != base_url.strip():
        raise ValueError("agent scaling requires an explicit base_url")
    try:
        url = urlsplit(base_url)
        port = url.port
    except ValueError as exc:
        raise ValueError("invalid decision endpoint URL") from exc
    if (
        url.scheme not in {"http", "https"}
        or not url.hostname
        or url.username is not None
        or url.password is not None
        or url.path not in {"", "/"}
        or url.query
        or url.fragment
        or port == 0
        or any(char.isspace() for char in base_url)
    ):
        raise ValueError(
            "base_url must be an HTTP(S) origin without credentials or a path"
        )
    if api_key_env is not None and (
        not isinstance(api_key_env, str)
        or re.fullmatch(r"[A-Z_][A-Z0-9_]*", api_key_env) is None
    ):
        raise ValueError("api_key_env must name an environment variable")
    # The bearer token must not cross a network in clear text.
    if (
        api_key_env is not None
        and url.scheme != "https"
        and not _is_loopback(url.hostname)
    ):
        raise ValueError(
            "api_key_env requires an https base_url unless the endpoint is on loopback"
        )
    return base_url.rstrip("/")


__all__ = ["decision_endpoint_origin"]
