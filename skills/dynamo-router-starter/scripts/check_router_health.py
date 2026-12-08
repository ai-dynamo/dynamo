#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Companion read-only HTTP endpoint smoke-check helper for the dynamo-router-starter skill.

Solely performs read-only HTTP GET /v1/models and POST /v1/chat/completions
smoke checks against a running Dynamo OpenAI-compatible frontend. The prompt
supplied via --prompt is sent over HTTP(S) to --base-url (do not include
secrets or sensitive data). Loopback hosts (localhost, 127.0.0.1, ::1) are
allowed by default; targeting a non-loopback host requires --allow-remote.
"""

from __future__ import annotations

import argparse
import http.client
import ipaddress
import json
import sys
import time
import urllib.parse
from typing import Any

# Tunables and contract values (kept here to avoid magic numbers in the body).
DEFAULT_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_PROMPT = "Say hello from Dynamo in one short sentence."
DEFAULT_MAX_TOKENS = 32
DEFAULT_RETRIES = 5
DEFAULT_RETRY_SLEEP_SEC = 2.0
DEFAULT_HTTP_TIMEOUT_SEC = 20.0
HTTP_OK = 200

# Process exit codes: 0 = pass, 1 = smoke check failed, 2 = invalid URL / policy error.
EXIT_OK = 0
EXIT_CHECK_FAILED = 1
EXIT_POLICY_ERROR = 2


def is_loopback_url(url: str) -> tuple[bool, str | None]:
    try:
        parsed = urllib.parse.urlparse(url)
        scheme = parsed.scheme
        hostname = parsed.hostname
        _ = parsed.port
    except ValueError:
        return False, f"unsupported or incomplete URL: {url!r}"
    if scheme not in ("http", "https") or not hostname:
        return False, f"unsupported or incomplete URL: {url!r}"
    host = hostname.lower()
    if host == "localhost":
        return True, None
    try:
        return ipaddress.ip_address(host).is_loopback, None
    except ValueError:
        return False, None


def request_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: float = DEFAULT_HTTP_TIMEOUT_SEC,
) -> tuple[int, Any]:
    # Only talk to real HTTP(S) endpoints using explicit http.client connections.
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return 0, {"error": f"unsupported or incomplete URL: {url!r}"}
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    conn_cls = (
        http.client.HTTPSConnection
        if parsed.scheme == "https"
        else http.client.HTTPConnection
    )
    conn = conn_cls(parsed.hostname, parsed.port, timeout=timeout)
    try:
        conn.request(method, path, body=data, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        if not raw:
            return resp.status, None
        try:
            return resp.status, json.loads(raw)
        except json.JSONDecodeError:
            # A 200 with a non-JSON body should surface as a structured
            # failure, not crash the smoke test.
            return resp.status, raw
    except (OSError, http.client.HTTPException) as exc:
        return 0, {"error": str(exc)}
    finally:
        conn.close()


def choose_model(models_body: Any) -> str | None:
    if not isinstance(models_body, dict):
        return None
    data = models_body.get("data")
    if isinstance(data, list) and data:
        first = data[0]
        if isinstance(first, dict) and first.get("id"):
            return str(first["id"])
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=(
            "Target Dynamo frontend HTTP(S) base URL (default: %(default)s). "
            "Non-loopback hosts require --allow-remote."
        ),
    )
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        default=False,
        help="Explicitly allow sending HTTP smoke requests to a non-loopback --base-url.",
    )
    parser.add_argument(
        "--model", help="Explicit model ID; defaults to first /v1/models entry."
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help="Non-sensitive smoke prompt sent over HTTP(S) to /v1/chat/completions.",
    )
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--skip-chat", action="store_true")
    parser.add_argument("--retries", type=int, default=DEFAULT_RETRIES)
    parser.add_argument("--retry-sleep", type=float, default=DEFAULT_RETRY_SLEEP_SEC)
    parser.add_argument("--timeout", type=float, default=DEFAULT_HTTP_TIMEOUT_SEC)
    args = parser.parse_args(argv)

    base_url = args.base_url.rstrip("/")
    is_loopback, url_error = is_loopback_url(base_url)
    if url_error is not None:
        print(
            json.dumps(
                {"base_url": base_url, "ok": False, "error": url_error}, indent=2
            )
        )
        return EXIT_POLICY_ERROR
    if not is_loopback and not args.allow_remote:
        print(
            json.dumps(
                {
                    "base_url": base_url,
                    "ok": False,
                    "error": (
                        "Refusing to send HTTP smoke requests to a non-loopback host "
                        "without --allow-remote."
                    ),
                },
                indent=2,
            )
        )
        return EXIT_POLICY_ERROR

    result: dict[str, Any] = {"base_url": base_url, "ok": False, "checks": []}

    models_status = None
    models_body = None
    for attempt in range(1, args.retries + 1):
        models_status, models_body = request_json(
            "GET", f"{base_url}/v1/models", timeout=args.timeout
        )
        if models_status == HTTP_OK:
            break
        if attempt < args.retries:
            time.sleep(args.retry_sleep)

    model = args.model or choose_model(models_body)
    result["checks"].append(
        {"name": "models", "status": models_status, "body": models_body, "model": model}
    )

    if models_status != HTTP_OK:
        print(json.dumps(result, indent=2))
        return EXIT_CHECK_FAILED

    if args.skip_chat:
        result["ok"] = True
        print(json.dumps(result, indent=2))
        return EXIT_OK

    if not model:
        result["checks"].append(
            {"name": "chat", "status": "skipped", "reason": "No model discovered"}
        )
        print(json.dumps(result, indent=2))
        return EXIT_CHECK_FAILED

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": args.prompt}],
        "max_tokens": args.max_tokens,
    }
    chat_status, chat_body = request_json(
        "POST", f"{base_url}/v1/chat/completions", payload, timeout=args.timeout
    )
    result["checks"].append({"name": "chat", "status": chat_status, "body": chat_body})
    result["ok"] = chat_status == HTTP_OK
    print(json.dumps(result, indent=2))
    return EXIT_OK if result["ok"] else EXIT_CHECK_FAILED


if __name__ == "__main__":
    sys.exit(main())
