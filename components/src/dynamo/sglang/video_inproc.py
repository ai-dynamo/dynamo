# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""In-process SGLang diffusion video worker that serves with SGLang's own serving settings.

    python -m dynamo.sglang.video_inproc [--served-model-name NAME ...] -- \\
        serve --model-type diffusion <sglang serve flags>

The in-process video worker (``python -m dynamo.sglang --video-generation-worker``) builds a
``DiffGenerator`` from a handful of LLM-style flags, so it cannot express a diffusion recipe's
parallel layout (Ulysses, CFG parallel, encoder parallel), warmup, model variant or output
settings, and it re-encodes the returned frames itself. This worker runs SGLang's diffusion
runtime the way ``sglang serve`` runs it, inside the Dynamo worker and without SGLang's HTTP
server:

- the flags after ``--`` are parsed by SGLang's own ``serve`` parser into one ``ServerArgs``
  (so SGLang logs its ``server_args:`` line once, as ``sglang serve`` does);
- SGLang's scheduler and GPU worker processes start as ``launch_server`` starts them (GPU NUMA
  placement, parallel layout), then the server's synthetic warmup runs, and only then is the
  model registered with Dynamo;
- a request runs through SGLang's own ``POST /v1/videos`` handler, called in-process: request
  validation, sampling parameters, model hooks, the output rank's MP4 encode and the final
  output checks are SGLang's;
- a frontend that keeps video jobs asks for ``video_job`` reports (``nvext.annotations``): the
  job is then named with SGLang's request id (the id SGLang's request log carries) and
  reported to the frontend as soon as SGLang has queued it;
- completion is SGLang's own store update that ``GET /v1/videos/{id}`` would report (the
  handler is told the moment SGLang records the job terminal, with no polling), and the clip is
  handed to the frontend by path (``response_format: url``) or as base64, with SGLang's
  ``inference_time_s`` and ``peak_memory_mb``;
- the scheduler's progress reports, which SGLang's store records for its ``GET``, are reported
  to such a frontend as they arrive (status ``in_progress`` and the job's progress, 0-99), so
  the frontend's ``GET`` reports them too (``DYN_SGLANG_VIDEO_PROGRESS=0`` turns this off).

The reports are annotations, not data: the job's result is the stream's one data item.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import inspect
import json
import logging
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncGenerator, Optional

import uvloop

from dynamo._core import Context
from dynamo.common.utils.runtime import create_runtime
from dynamo.llm import ModelInput, ModelType, WorkerType, register_model
from dynamo.runtime.logging import configure_dynamo_logging

logger = logging.getLogger(__name__)

_TERMINAL = {"completed", "failed", "cancelled", "deleted"}
# The annotation a frontend that keeps video jobs asks for, and the event name of the reports
# (dynamo_frontend_protocols::worker::video_job).
VIDEO_JOB_ANNOTATION = "video_job"
# Numeric job fields of SGLang's finished job that the frontend's job object carries.
_METRIC_FIELDS = ("inference_time_s", "peak_memory_mb")
# Typed fields of Dynamo's video request a client may send to SGLang as they are.
_TYPED_FIELDS = ("seconds", "size", "input_reference", "user", "output_format")


def split_argv(argv: list[str]) -> tuple[list[str], list[str]]:
    """Dynamo's flags before ``--``, SGLang's ``serve`` flags after it."""
    if "--" not in argv:
        raise ValueError(
            "usage: video_inproc [dynamo flags] -- serve <sglang serve flags>"
        )
    index = argv.index("--")
    return argv[:index], argv[index + 1 :]


def sglang_serve_argv(argv: list[str]) -> list[str]:
    """The diffusion parser's argv from a ``serve --model-type diffusion ...`` command line."""
    args = list(argv)
    if args and args[0] == "serve":
        args = args[1:]
    out: list[str] = []
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == "--model-type" or arg.startswith("--model-type="):
            value = args[index + 1] if arg == "--model-type" else arg.split("=", 1)[1]
            if value != "diffusion":
                raise ValueError(f"video_inproc serves diffusion models, not {value!r}")
            index += 2 if arg == "--model-type" else 1
            continue
        out.append(arg)
        index += 1
    return out


def build_server_args(argv: list[str]) -> Any:
    """``sglang serve``'s diffusion path, up to its ``ServerArgs`` (sglang/cli/serve.py)."""
    from sglang.multimodal_gen.runtime.utils.process import (
        defer_full_gc_for_imports,
        hold_nvml,
    )

    hold_nvml()
    with defer_full_gc_for_imports():
        from sglang.multimodal_gen.runtime.platforms.plugins import apply_plugin_hooks

        apply_plugin_hooks()
        from sglang.multimodal_gen.runtime.entrypoints.cli.serve import (
            add_multimodal_gen_serve_args,
        )
        from sglang.multimodal_gen.runtime.server_args import ServerArgs

        parser = argparse.ArgumentParser(description="SGLang Diffusion Model Serving")
        add_multimodal_gen_serve_args(parser, argv=argv)
        parsed, remaining = parser.parse_known_args(argv)
        # serving default, as execute_serve_cmd sets it: server-based warmup
        return ServerArgs.from_cli_args(
            parsed, remaining, default_args={"warmup_mode": "server"}
        )


def launch_engine(server_args: Any) -> list:
    """Start SGLang's scheduler and GPU worker processes as ``dispatch_launch`` does for a
    monolithic server, minus the HTTP server; returns the worker processes once all are ready.
    """
    from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
    from sglang.multimodal_gen.runtime.launch_server import launch_server
    from sglang.multimodal_gen.runtime.platforms.plugins import apply_plugin_hooks
    from sglang.multimodal_gen.runtime.server_args import (
        configure_media_url_policy,
        set_global_server_args,
    )
    from sglang.multimodal_gen.runtime.utils.trace_wrapper import init_diffusion_tracing

    if server_args.disagg_role != RoleType.MONOLITHIC or server_args.stage_deployment:
        raise ValueError(
            "video_inproc runs monolithic (single-role) diffusion servers only"
        )
    if server_args.nnodes != 1 or server_args.webui:
        raise ValueError("video_inproc runs single-node servers without the web UI")
    apply_plugin_hooks()
    if "NCCL_NVLS_ENABLE" not in os.environ or server_args.enable_nccl_nvls:
        os.environ["NCCL_NVLS_ENABLE"] = str(int(server_args.enable_nccl_nvls))
    processes = launch_server(server_args, launch_http_server=False)
    # What launch_http_server_only sets up before the HTTP app.
    init_diffusion_tracing(server_args, "DiffHTTPServer")
    set_global_server_args(server_args)
    configure_media_url_policy(server_args)
    return processes


def _route_defaults(route: Any) -> dict[str, Any]:
    """The values FastAPI passes a route's form and file parameters on a JSON request."""
    defaults: dict[str, Any] = {}
    for name, parameter in inspect.signature(route).parameters.items():
        if name == "request":
            continue
        default = parameter.default
        # Form(...) / File(...) defaults are FieldInfo objects carrying the real default.
        defaults[name] = getattr(default, "default", default)
    return defaults


def asks_for_reports(request: dict[str, Any]) -> bool:
    """Whether the request asks for ``video_job`` reports in ``nvext.annotations``."""
    annotations = (request.get("nvext") or {}).get("annotations") or []
    return VIDEO_JOB_ANNOTATION in annotations


def job_report(job_id: str, status: str, progress: int) -> dict[str, Any]:
    """A ``video_job`` report on an unfinished job: an annotation, with no data."""
    report = {"id": job_id, "status": status, "progress": progress}
    return {
        "_dynamo_annotated": True,
        "event": VIDEO_JOB_ANNOTATION,
        "comment": [json.dumps(report)],
    }


def engine_request(request: dict[str, Any]) -> dict[str, Any]:
    """The body SGLang's handler sees: the client's own fields, as the client sent them."""
    body: dict[str, Any] = {"model": request["model"], "prompt": request["prompt"]}
    for key in _TYPED_FIELDS:
        if request.get(key) is not None:
            body[key] = request[key]
    passthrough = (request.get("extra_args") or {}).get("media_passthrough") or {}
    body.update(passthrough)
    return body


class InprocVideoHandler:
    """Runs a Dynamo video request through SGLang's ``POST /v1/videos`` handler in-process."""

    def __init__(self, server_args: Any, processes: list):
        from fastapi import HTTPException  # type: ignore[import-not-found]
        from sglang.multimodal_gen.runtime.entrypoints.openai import video_api

        self._video_api = video_api
        self._http_exception = HTTPException
        self._create_defaults = _route_defaults(video_api.create_video)
        self._app = SimpleNamespace(state=SimpleNamespace(prompt_enhancer=None))
        self._server = ("127.0.0.1", int(server_args.port or 0))
        self._processes = processes
        self._forward_progress = os.environ.get(
            "DYN_SGLANG_VIDEO_PROGRESS", "1"
        ) not in (
            "0",
            "false",
            "no",
        )
        # job id -> future resolved with the job when SGLang stores it terminal
        self._terminal: dict[str, asyncio.Future] = {}
        # job id -> event set when SGLang records scheduler progress for the job
        self._moved: dict[str, asyncio.Event] = {}
        self._hook_store_updates()

    def _hook_store_updates(self) -> None:
        """Resolve a job's future in the same store update that makes ``GET`` report it
        terminal, instead of polling the store or waiting for the job's cleanup."""
        store = self._video_api.VIDEO_STORE
        update_fields = store.update_fields
        record_progress = store.record_scheduler_progress
        terminal = self._terminal
        moved = self._moved

        async def update_and_notify(key: str, updates: dict[str, Any]) -> Any:
            item = await update_fields(key, updates)
            if item is not None and item.get("status") in _TERMINAL:
                future = terminal.get(key)
                if future is not None and not future.done():
                    future.set_result(dict(item))
            return item

        async def progress_and_notify(job_id: str, progress: int) -> None:
            await record_progress(job_id, progress)
            event = moved.get(job_id)
            if event is not None:
                event.set()

        store.update_fields = update_and_notify
        store.record_scheduler_progress = progress_and_notify

    def _http_request(self, body: dict[str, Any]) -> Any:
        from starlette.requests import Request  # type: ignore[import-not-found]

        payload = json.dumps(body).encode()
        delivered = False

        async def receive() -> dict[str, Any]:
            nonlocal delivered
            if delivered:
                return {"type": "http.disconnect"}
            delivered = True
            return {"type": "http.request", "body": payload, "more_body": False}

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/videos",
            "raw_path": b"/v1/videos",
            "root_path": "",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(payload)).encode()),
            ],
            "client": ("127.0.0.1", 0),
            "server": self._server,
            "app": self._app,
        }
        return Request(scope, receive)

    async def _create(self, body: dict[str, Any]) -> dict[str, Any]:
        from sglang.multimodal_gen.runtime.entrypoints.local_media import (
            request_media_scope,
        )
        from sglang.srt.multimodal.media_budget import media_budget

        try:
            # The scopes SGLang's HTTP middleware opens around every request.
            with media_budget(), request_media_scope():
                response = await self._video_api.create_video(
                    request=self._http_request(body), **self._create_defaults
                )
        except self._http_exception as exc:
            raise RuntimeError(
                f"SGLang rejected the request ({exc.status_code}): {exc.detail}"
            )
        return response.model_dump()

    def _expect(self, job_id: str) -> asyncio.Future:
        """Call before yielding to the event loop after ``_create``, so the job's terminal
        update (and its first progress report) cannot run before its future (event) exists.
        """
        future = asyncio.get_running_loop().create_future()
        self._terminal[job_id] = future
        if self._forward_progress:
            self._moved[job_id] = asyncio.Event()
        return future

    async def _follow(
        self, job_id: str, terminal: asyncio.Future, context: Context
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Yield SGLang's job record each time the scheduler reports progress, and last the
        record SGLang stores terminal (or a failure when the job's task ends without one).
        Ends without a terminal record when the request is cancelled.
        """
        store = self._video_api.VIDEO_STORE
        moved = self._moved.get(job_id)
        killed = asyncio.ensure_future(context.async_killed_or_stopped())
        task = self._video_api._VIDEO_JOB_TASKS.get(job_id)
        wake: Optional[asyncio.Future] = None
        try:
            job = await store.get(job_id) or {}
            if job.get("status") in _TERMINAL:
                yield job
                return
            while True:
                waiters = {terminal, killed}
                if task is not None:
                    waiters.add(task)
                if moved is not None:
                    wake = asyncio.ensure_future(moved.wait())
                    waiters.add(wake)
                done, _ = await asyncio.wait(
                    waiters, return_when=asyncio.FIRST_COMPLETED
                )
                if wake is not None and not wake.done():
                    wake.cancel()
                if terminal in done:
                    yield terminal.result()
                    return
                if killed in done:
                    return
                if task is not None and task in done:
                    # The job's task ended without a terminal update (deleted or shut down).
                    job = await store.get(job_id) or {}
                    if job.get("status") not in _TERMINAL:
                        job = {
                            "status": "failed",
                            "error": "SGLang job ended without a result",
                        }
                    yield job
                    return
                moved.clear()  # type: ignore[union-attr]
                job = await store.get(job_id)
                if job is not None:
                    yield dict(job)
        finally:
            self._terminal.pop(job_id, None)
            self._moved.pop(job_id, None)
            if wake is not None and not wake.done():
                wake.cancel()
            if not killed.done():
                killed.cancel()

    async def _cancel(self, job_id: str) -> None:
        try:
            await self._video_api.delete_video(job_id)
        except Exception as exc:  # best effort: the job may be finishing
            logger.warning("cancel of SGLang job %s failed: %s", job_id, exc)

    async def generate(
        self, request: dict[str, Any], context: Context
    ) -> AsyncGenerator[dict[str, Any], None]:
        start = time.monotonic()
        model = request.get("model", "")
        report = asks_for_reports(request)
        job_id: Optional[str] = None
        try:
            job = await self._create(engine_request(request))
            job_id = str(job["id"])
            terminal_future = self._expect(job_id)
            accepted = time.monotonic()
            reported = (str(job.get("status") or "queued"), 0)
            if report:
                yield job_report(job_id, *reported)
            final: dict[str, Any] = {}
            follow = self._follow(job_id, terminal_future, context)
            async with contextlib.aclosing(follow) as records:
                async for final in records:
                    status = str(final.get("status") or "")
                    if status in _TERMINAL or not status:
                        continue
                    update = (status, max(0, min(99, int(final.get("progress") or 0))))
                    if update != reported:
                        reported = update
                        if report:
                            yield job_report(job_id, *update)
            if context.is_stopped():
                # Cancelled (the client's DELETE, or it went away): stop SGLang's job and end
                # the stream without a result, as Dynamo's backends end a cancelled request.
                logger.info("video in-process job %s cancelled", job_id)
                await self._cancel(job_id)
                return
            terminal = time.monotonic()
            if final.get("status") != "completed":
                raise RuntimeError(
                    f"SGLang job {job_id} ended {final.get('status')}: {final.get('error')}"
                )
            path = final.get("file_path")
            if not path:
                raise RuntimeError(
                    f"SGLang job {job_id} has no local output (cloud storage?)"
                )
            output_format = Path(path).suffix.lstrip(".") or "mp4"
            size = -1
            if (request.get("response_format") or "b64_json") == "url":
                data = {"output_format": output_format, "url": Path(path).as_uri()}
            else:
                media = await asyncio.to_thread(Path(path).read_bytes)
                size = len(media)
                data = {
                    "output_format": output_format,
                    "b64_json": base64.b64encode(media).decode("ascii"),
                }
            done = time.monotonic()
            logger.info(
                "video in-process job %s: submit %.1f ms, engine %.3f s, delivery %.1f ms "
                "(%d bytes)",
                job_id,
                (accepted - start) * 1e3,
                terminal - accepted,
                (done - terminal) * 1e3,
                size,
            )
            completed = {
                "id": job_id,
                "object": "video",
                "model": model,
                "status": "completed",
                "progress": 100,
                "created": int(final.get("created_at") or time.time()),
                "data": [data],
            }
            for key in _METRIC_FIELDS:
                if isinstance(final.get(key), (int, float)):
                    completed[key] = float(final[key])
            yield completed
        except asyncio.CancelledError:
            # The request's task itself was cancelled (the worker is shutting down).
            logger.info("video in-process job %s cancelled", job_id)
            if job_id:
                await self._cancel(job_id)
            raise
        except Exception as exc:
            logger.error("video in-process job %s failed: %s", job_id, exc)
            yield {
                "id": job_id or context.id(),
                "object": "video",
                "model": model,
                "status": "failed",
                "progress": 0,
                "created": int(time.time()),
                "data": [],
                "error": str(exc),
            }
        finally:
            if job_id:
                self._terminal.pop(job_id, None)
                self._moved.pop(job_id, None)


async def _start_serving_state(server_args: Any, processes: list) -> list[asyncio.Task]:
    """What SGLang's HTTP lifespan starts that requests need, then the server's warmup."""
    from sglang.multimodal_gen.runtime.entrypoints.openai.video_cancel import (
        start_cancel_publisher,
    )
    from sglang.multimodal_gen.runtime.entrypoints.openai.video_progress import (
        run_progress_listener,
    )
    from sglang.multimodal_gen.runtime.scheduler_client import async_scheduler_client
    from sglang.multimodal_gen.runtime.server_warmup import (
        run_async_client_warmup,
        should_run_synthetic_server_warmup,
    )

    async_scheduler_client.initialize(server_args)
    tasks: list[asyncio.Task] = []
    if server_args.progress_endpoint is not None:
        tasks.append(
            asyncio.create_task(run_progress_listener(server_args.progress_endpoint))
        )
    if server_args.cancel_endpoint is not None:
        start_cancel_publisher(server_args.cancel_endpoint, server_args.dp_size)

    def check_backend() -> None:
        dead = [p.name for p in processes if not p.is_alive()]
        error = async_scheduler_client.failure_reason or (
            f"SGLang workers exited: {', '.join(dead)}" if dead else None
        )
        if error is not None:
            async_scheduler_client.mark_failed(error)
            raise RuntimeError(error)

    if server_args.warmup_mode == "server" and should_run_synthetic_server_warmup(
        server_args
    ):
        start = time.monotonic()
        await run_async_client_warmup(
            server_args, async_scheduler_client.forward, check_backend=check_backend
        )
        check_backend()
        logger.info("SGLang server warmup done in %.1f s", time.monotonic() - start)
    tasks.append(asyncio.create_task(_watch_workers(processes)))
    return tasks


async def _watch_workers(processes: list) -> None:
    while True:
        await asyncio.sleep(1.0)
        dead = [p for p in processes if not p.is_alive()]
        if dead:
            logger.error(
                "SGLang worker %s exited (code %s); stopping",
                dead[0].name,
                dead[0].exitcode,
            )
            os._exit(1)


def parse_dynamo_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="in-process SGLang video worker")
    parser.add_argument("--served-model-name", default=None)
    parser.add_argument(
        "--namespace", default=os.environ.get("DYN_NAMESPACE", "dynamo")
    )
    parser.add_argument("--component", default="backend")
    parser.add_argument("--endpoint", default="generate")
    return parser.parse_args(argv)


async def worker(
    dyn_args: argparse.Namespace, server_args: Any, processes: list
) -> None:
    tasks = await _start_serving_state(server_args, processes)
    runtime, _loop = create_runtime(
        discovery_backend=os.environ.get("DYN_DISCOVERY_BACKEND", "etcd"),
        request_plane=os.environ.get("DYN_REQUEST_PLANE", "tcp"),
    )
    endpoint = runtime.endpoint(
        f"{dyn_args.namespace}.{dyn_args.component}.{dyn_args.endpoint}"
    )
    handler = InprocVideoHandler(server_args, processes)
    name = (
        dyn_args.served_model_name
        or server_args.served_model_name
        or server_args.model_path
    )

    async def register() -> None:
        await register_model(
            ModelInput.Text,
            ModelType.Videos,
            endpoint,
            server_args.model_path,
            name,
            worker_type=WorkerType.Aggregated,
            needs=[],
        )
        logger.info("registered video model %s", name)

    try:
        await asyncio.gather(
            endpoint.serve_endpoint(
                handler.generate, graceful_shutdown=True, metrics_labels=[]
            ),
            register(),
        )
    finally:
        for task in tasks:
            task.cancel()


def main(argv: Optional[list[str]] = None) -> None:
    dyn_argv, engine_argv = split_argv(sys.argv[1:] if argv is None else argv)
    dyn_args = parse_dynamo_args(dyn_argv)
    # Dynamo's logging first: SGLang's ServerArgs then installs its own root handler, so SGLang's
    # lines keep the format `sglang serve` writes (and the work attestation reads).
    configure_dynamo_logging(service_name="dynamo.sglang.video_inproc")
    server_args = build_server_args(sglang_serve_argv(engine_argv))
    processes = launch_engine(server_args)
    try:
        uvloop.run(worker(dyn_args, server_args, processes))
    finally:
        from sglang.multimodal_gen.runtime.launch_server import (
            shutdown_scheduler_processes,
        )

        shutdown_scheduler_processes(server_args, processes)


if __name__ == "__main__":
    main()
