# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HTTP bridge to a separately managed GCPU server."""

import asyncio
import json
import math
from collections.abc import AsyncIterator
from typing import Any

import aiohttp
from yarl import URL

_MAX_EVENT_BYTES = 4 * 1024 * 1024


class GcpuClient:
    def __init__(self, url: str, model: str, api_key: str | None, timeout: float):
        base = URL(url)
        if (
            base.scheme not in {"http", "https"}
            or not base.host
            or base.user is not None
            or base.path not in {"", "/"}
            or base.query_string
            or base.fragment
        ):
            raise ValueError("GCPU URL must be an HTTP(S) origin without credentials")
        if not model:
            raise ValueError("GCPU model must not be empty")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("GCPU timeout must be finite and positive")
        self.url = str(base).rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.session: aiohttp.ClientSession | None = None
        self._pending: dict[str, asyncio.Task] = {}
        self._responses: dict[str, aiohttp.ClientResponse] = {}

    async def start(self) -> None:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        self.session = aiohttp.ClientSession(
            base_url=self.url,
            read_bufsize=_MAX_EVENT_BYTES,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=self.timeout, sock_connect=10),
        )
        try:
            async with self.session.get("/health", allow_redirects=False) as response:
                self._check_status(response)
                if (await response.json()).get("ok") is not True:
                    raise RuntimeError("GCPU is not healthy")
            async with self.session.get(
                "/v1/models", allow_redirects=False
            ) as response:
                self._check_status(response)
                models = (await response.json()).get("data", [])
                if not any(m.get("id") == self.model for m in models):
                    raise ValueError(f"GCPU does not serve model {self.model!r}")
        except BaseException:
            await self.close()
            raise

    @staticmethod
    def _check_status(response: aiohttp.ClientResponse) -> None:
        if response.status != 200:
            raise aiohttp.ClientResponseError(
                response.request_info,
                response.history,
                status=response.status,
                message=f"GCPU returned HTTP {response.status}",
            )

    async def generate(
        self, request: dict[str, Any], request_id: str
    ) -> AsyncIterator[dict[str, Any]]:
        if self.session is None:
            raise RuntimeError("GCPU client has not started")
        # Dynamo aggregates these chunks for non-streaming callers too.
        payload = {**request, "model": self.model, "stream": True}
        payload["stream_options"] = {
            **(payload.get("stream_options") or {}),
            "include_usage": True,
        }
        self._pending[request_id] = asyncio.current_task()
        try:
            response = await self.session.post(
                "/v1/chat/completions", json=payload, allow_redirects=False
            )
        finally:
            self._pending.pop(request_id, None)
        self._responses[request_id] = response
        try:
            self._check_status(response)
            if response.content_type != "text/event-stream":
                raise RuntimeError("GCPU did not return an SSE stream")
            data: list[str] = []
            event_bytes = 0
            async for raw_line in response.content:
                event_bytes += len(raw_line)
                if event_bytes > _MAX_EVENT_BYTES:
                    raise RuntimeError("GCPU SSE event exceeds 4 MiB")
                line = raw_line.decode("utf-8").rstrip("\r\n")
                if line.startswith("data:"):
                    data.append(line[5:].removeprefix(" "))
                elif not line:
                    if not data:
                        event_bytes = 0
                        continue
                    event = "\n".join(data)
                    data.clear()
                    event_bytes = 0
                    if event == "[DONE]":
                        return
                    chunk = json.loads(event)
                    if not isinstance(chunk, dict) or "error" in chunk:
                        raise RuntimeError(
                            "GCPU returned an invalid or failed stream event"
                        )
                    yield chunk
            raise RuntimeError("GCPU stream ended before [DONE]")
        except (ValueError, UnicodeError) as exc:
            raise RuntimeError("GCPU returned an invalid SSE stream") from exc
        finally:
            self._responses.pop(request_id, None)
            response.close()

    async def abort(self, request_id: str) -> None:
        if task := self._pending.get(request_id):
            task.cancel()
        if response := self._responses.get(request_id):
            response.close()

    async def close(self) -> None:
        for task in list(self._pending.values()):
            task.cancel()
        for response in list(self._responses.values()):
            response.close()
        if self.session is not None:
            await self.session.close()
            self.session = None
