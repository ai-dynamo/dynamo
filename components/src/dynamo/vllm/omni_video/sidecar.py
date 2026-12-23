# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dynamo sidecar for video generation on a stock ``vllm serve --omni``.

The vLLM sidecar (``dynamo-vllm-sidecar``) drives vLLM's gRPC server, which has no video
generation RPC. This CPU-only worker serves the model's ``/v1/videos`` instead: it waits
until the engine answers ``GET /health``, registers the model with Dynamo as a video model,
and sends each request to the engine's ``POST /v1/videos/sync`` with the fields the client
sent (see :func:`dynamo.vllm.omni_video.request.engine_fields`). The sync route runs the
same request parsing and generation as vLLM-Omni's ``POST /v1/videos`` job, but answers
with the MP4 as soon as it is ready, with no job store and no status polling.

usage::

    python -m dynamo.vllm.omni_video.sidecar --engine-url http://127.0.0.1:8001 \\
        --model-path /models/MiniMax-H3 --served-model-name MiniMaxAI/MiniMax-H3
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import time
from typing import Any, AsyncGenerator, Mapping, Optional

import aiohttp
import uvloop

from dynamo.common.protocols.video_protocol import VideoData
from dynamo.common.utils.graceful_shutdown import install_signal_handlers
from dynamo.common.utils.runtime import create_runtime
from dynamo.llm import ModelInput, ModelType, WorkerType, register_model
from dynamo.llm.exceptions import InvalidArgument
from dynamo.runtime.logging import configure_dynamo_logging
from dynamo.vllm.omni_video.request import (
    MediaSink,
    engine_fields,
    form_values,
    job_object,
)

logger = logging.getLogger(__name__)

_READY_POLL_SECONDS = 0.2
_READ_CHUNK_BYTES = 1 << 22


def _header_float(headers: Mapping[str, str], name: str) -> Optional[float]:
    try:
        value = float(headers.get(name, ""))
    except ValueError:
        return None
    return value if value > 0 else None


class VideoSidecar:
    """Forwards ``/v1/videos`` requests to ``vllm serve --omni`` and returns the clip."""

    def __init__(
        self,
        engine_url: str,
        model_name: str,
        ready_timeout_s: float,
        sink: Optional[MediaSink] = None,
    ):
        self.base = engine_url.rstrip("/")
        self.model_name = model_name
        self.ready_timeout_s = ready_timeout_s
        self.sink = sink or MediaSink()
        self._session: Optional[aiohttp.ClientSession] = None

    async def _client(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=None, sock_connect=30),
                connector=aiohttp.TCPConnector(limit=64, keepalive_timeout=3600),
                read_bufsize=_READ_CHUNK_BYTES,
            )
        return self._session

    async def wait_ready(self) -> None:
        """Return once the engine answers ``GET /health`` with 200."""
        start = time.monotonic()
        session = await self._client()
        while True:
            try:
                async with session.get(
                    self.base + "/health", timeout=aiohttp.ClientTimeout(total=5)
                ) as reply:
                    if reply.status == 200:
                        logger.info(
                            "vllm serve at %s is ready (waited %.1f s)",
                            self.base,
                            time.monotonic() - start,
                        )
                        return
            except (aiohttp.ClientError, asyncio.TimeoutError):
                pass
            if time.monotonic() - start >= self.ready_timeout_s:
                raise RuntimeError(
                    f"vllm serve at {self.base} did not answer /health within "
                    f"{self.ready_timeout_s:.0f} s"
                )
            await asyncio.sleep(_READY_POLL_SECONDS)

    async def _post_sync(
        self, job_id: str, fields: Mapping[str, Any], response_format: Optional[str]
    ) -> tuple[VideoData, int, Mapping[str, str], float]:
        """POST the fields to ``/v1/videos/sync``. Returns the clip for the frontend, its
        size, the response headers, and when they arrived."""
        form = aiohttp.FormData()
        for name, text in form_values(fields):
            form.add_field(name, text)
        session = await self._client()
        try:
            async with session.post(self.base + "/v1/videos/sync", data=form) as reply:
                headers_at = time.monotonic()
                if reply.status >= 400:
                    text = (await reply.text())[:2000]
                    message = f"vllm serve /v1/videos/sync: HTTP {reply.status}: {text}"
                    if reply.status < 500:
                        raise InvalidArgument(message)
                    raise RuntimeError(message)
                # A case-insensitive copy: uvicorn sends the X-* names in lower case.
                headers = reply.headers.copy()
                if response_format == "url":
                    data, size = await self.sink.to_file(
                        job_id, reply.content.iter_chunked(_READ_CHUNK_BYTES)
                    )
                else:
                    media = await reply.read()
                    data, size = await self.sink.to_base64(media), len(media)
                return data, size, headers, headers_at
        except aiohttp.ClientError as exc:
            raise RuntimeError(f"vllm serve at {self.base}: {exc}") from exc

    async def generate(
        self, request: dict[str, Any], context: Any
    ) -> AsyncGenerator[dict[str, Any], None]:
        start = time.monotonic()
        job_id = context.id()
        model = request.get("model") or self.model_name
        try:
            fields = engine_fields(request)
        except ValueError as exc:
            raise InvalidArgument(f"Invalid video request: {exc}") from exc
        # Only the finished job goes back: the frontend makes the queued job itself, and an
        # engine rejection, raised before any item, can still fail the client's POST.
        call = asyncio.ensure_future(
            self._post_sync(job_id, fields, request.get("response_format"))
        )
        stopped = asyncio.ensure_future(context.async_killed_or_stopped())
        try:
            await asyncio.wait({call, stopped}, return_when=asyncio.FIRST_COMPLETED)
            if not call.done():
                logger.debug("video job %s cancelled by the client", job_id)
                raise asyncio.CancelledError()
            data, size, headers, headers_at = call.result()
            done = time.monotonic()
            engine_s = _header_float(headers, "X-Inference-Time-S")
            logger.debug(
                "video job %s (%s): engine %.3f s (reported %s s), "
                "body and hand-off %.1f ms (%d bytes), stages %s",
                job_id,
                headers.get("X-Request-Id", "?"),
                headers_at - start,
                f"{engine_s:.3f}" if engine_s is not None else "?",
                (done - headers_at) * 1e3,
                size,
                headers.get("X-Stage-Durations", "-"),
            )
            yield job_object(
                job_id,
                model,
                data=[data],
                # vLLM-Omni's own measure, as vllm serve --omni reports it.
                inference_time_s=engine_s if engine_s is not None else done - start,
                peak_memory_mb=_header_float(headers, "X-Peak-Memory-MB"),
            )
        finally:
            stopped.cancel()
            if not call.done():
                call.cancel()
            elif not call.cancelled():
                call.exception()  # retrieved, so asyncio does not log it again

    async def close(self) -> None:
        session, self._session = self._session, None
        if session is not None and not session.closed:
            await session.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    env = os.environ.get
    parser.add_argument(
        "--engine-url",
        default=env("DYN_OMNI_SIDECAR_ENGINE_URL"),
        required=env("DYN_OMNI_SIDECAR_ENGINE_URL") is None,
        help="Base URL of the vllm serve --omni API server (env DYN_OMNI_SIDECAR_ENGINE_URL)",
    )
    parser.add_argument(
        "--model-path", required=True, help="Model path, for the model card"
    )
    parser.add_argument("--served-model-name", required=True)
    parser.add_argument("--namespace", default=env("DYN_NAMESPACE", "dynamo"))
    parser.add_argument("--component", default="omni-video")
    parser.add_argument("--endpoint", default="generate")
    parser.add_argument(
        "--discovery-backend", default=env("DYN_DISCOVERY_BACKEND", "etcd")
    )
    parser.add_argument("--request-plane", default=env("DYN_REQUEST_PLANE", "tcp"))
    parser.add_argument(
        "--ready-timeout-s",
        type=float,
        default=float(env("DYN_OMNI_SIDECAR_READY_TIMEOUT_S", "3600")),
        help="How long to wait for the engine's /health before giving up",
    )
    return parser.parse_args()


async def worker() -> None:
    args = parse_args()
    shutdown_event = asyncio.Event()
    shutdown_endpoints: list = []
    runtime, loop = create_runtime(
        discovery_backend=args.discovery_backend, request_plane=args.request_plane
    )
    install_signal_handlers(loop, runtime, shutdown_endpoints, shutdown_event)
    sidecar = VideoSidecar(
        args.engine_url, args.served_model_name, args.ready_timeout_s
    )
    await sidecar.wait_ready()
    endpoint = runtime.endpoint(f"{args.namespace}.{args.component}.{args.endpoint}")
    shutdown_endpoints[:] = [endpoint]
    await register_model(
        ModelInput.Text,
        ModelType.Videos,
        endpoint,
        args.model_path,
        args.served_model_name,
        worker_type=WorkerType.Aggregated,
        needs=[],
    )
    logger.info(
        "Serving %s video generation through %s/v1/videos/sync",
        args.served_model_name,
        sidecar.base,
    )
    try:
        await endpoint.serve_endpoint(sidecar.generate, graceful_shutdown=True)
    finally:
        await sidecar.close()


def main() -> None:
    configure_dynamo_logging(service_name="dynamo.vllm.omni_video.sidecar")
    uvloop.run(worker())


if __name__ == "__main__":
    main()
