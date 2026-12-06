#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate that a candidate frontend completes a non-empty chat stream."""

from __future__ import annotations

import argparse
import http.client
import json
import os
import sys
import time
from dataclasses import dataclass
from urllib.parse import urlsplit


class AdmissionCheckError(RuntimeError):
    """The candidate did not pass the stream admission check."""


@dataclass(frozen=True)
class StreamResult:
    content: str
    finish_reason: str


def _post_chat_request(
    url: str, model: str, expected: str, api_key: str | None, timeout: float
) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise AdmissionCheckError("--url must be an absolute http(s) URL")

    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"

    body = json.dumps(
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": f"Reply with exactly this text and nothing else: {expected}",
                }
            ],
            "temperature": 0,
            "stream": True,
        }
    ).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Content-Length": str(len(body)),
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    connection_class = (
        http.client.HTTPSConnection
        if parsed.scheme == "https"
        else http.client.HTTPConnection
    )
    connection = connection_class(parsed.hostname, parsed.port, timeout=timeout)
    try:
        connection.request("POST", path, body=body, headers=headers)
        response = connection.getresponse()
    except (OSError, http.client.HTTPException):
        connection.close()
        raise
    return connection, response


def probe_candidate(
    url: str,
    model: str,
    expected: str,
    timeout: float = 10.0,
    api_key: str | None = None,
) -> StreamResult:
    """Send one chat request and require the complete expected SSE stream."""
    if timeout <= 0:
        raise ValueError("timeout must be positive")

    deadline = time.monotonic() + timeout
    connection, response = _post_chat_request(url, model, expected, api_key, timeout)
    content_parts: list[str] = []
    finish_reason: str | None = None
    received_done = False

    try:
        if response.status != 200:
            detail = response.read(4096).decode("utf-8", errors="replace")
            raise AdmissionCheckError(
                f"candidate returned HTTP {response.status}: {detail}"
            )

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AdmissionCheckError("timed out before the stream completed")
            if connection.sock is not None:
                connection.sock.settimeout(remaining)

            try:
                raw_line = response.readline()
            except (OSError, TimeoutError) as exc:
                raise AdmissionCheckError("stream read timed out or failed") from exc
            if not raw_line:
                break

            line = raw_line.decode("utf-8").strip()
            if not line or line.startswith(":") or not line.startswith("data:"):
                continue

            data = line[5:].strip()
            if data == "[DONE]":
                received_done = True
                break

            try:
                event = json.loads(data)
            except json.JSONDecodeError as exc:
                raise AdmissionCheckError("stream contained invalid JSON data") from exc
            if event.get("error"):
                raise AdmissionCheckError(f"stream returned an error: {event['error']}")

            choices = event.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta") or {}
            text = delta.get("content")
            if isinstance(text, str):
                content_parts.append(text)
            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]

        content = "".join(content_parts)
        if not received_done:
            raise AdmissionCheckError("stream ended before [DONE]")
        if finish_reason != "stop":
            raise AdmissionCheckError(
                f"expected finish_reason=stop, got {finish_reason!r}"
            )
        if content.strip() != expected.strip():
            raise AdmissionCheckError(
                f"visible content {content!r} did not match expected answer {expected!r}"
            )
        return StreamResult(content=content, finish_reason=finish_reason)
    finally:
        connection.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url", required=True, help="Full candidate /v1/chat/completions URL"
    )
    parser.add_argument(
        "--model", required=True, help="Model name to send in the probe"
    )
    parser.add_argument(
        "--expected", required=True, help="Exact short visible answer to require"
    )
    parser.add_argument(
        "--timeout", type=float, default=10.0, help="Overall stream deadline in seconds"
    )
    parser.add_argument(
        "--api-key-env",
        default="DYNAMO_API_KEY",
        help="Environment variable containing an optional bearer token",
    )
    args = parser.parse_args(argv)

    try:
        result = probe_candidate(
            args.url,
            args.model,
            args.expected,
            timeout=args.timeout,
            api_key=os.environ.get(args.api_key_env),
        )
    except (AdmissionCheckError, OSError, http.client.HTTPException) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "status": "pass",
                "content": result.content,
                "finish_reason": result.finish_reason,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
