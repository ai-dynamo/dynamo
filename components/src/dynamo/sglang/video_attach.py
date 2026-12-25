# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Attached SGLang video sidecar: the in-process worker's request path, against a running server.

    python -m dynamo.sglang.video_attach --sglang-url http://127.0.0.1:30284 \\
        [--served-model-name NAME ...] -- serve --model-type diffusion <the server's flags>

The HTTP sidecar (``python -m dynamo.sglang.sidecar --video``) drives ``sglang serve``'s
``/v1/videos`` API, so every job crosses SGLang's HTTP layer twice: the create request goes
through FastAPI's form handling and SGLang answers before it dispatches the job, and the
finished job waits for the server's event loop before a status read can return it. This sidecar
instead runs SGLang's own ``POST /v1/videos`` handler in its own process, as the in-process
worker (``dynamo.sglang.video_inproc``) does, and hands the job to the server's scheduler over
the scheduler's ZMQ socket: the socket ``sglang serve``'s HTTP process uses, and the one
SGLang's own ``DiffGenerator`` attaches to in its remote mode (``local_mode=False``). The
scheduler and GPU worker processes stay the server's; this process holds no GPU memory.

Requirements:

- the same SGLang build on both sides (the socket carries pickled ``Req`` objects), on the same
  host (SGLang binds the scheduler socket to loopback);
- the scheduler port pinned: pass the same ``--scheduler-port`` to ``sglang serve`` and after
  ``--`` here (left at its default, SGLang picks a random port);
- the flags after ``--`` are the server's own, so this process builds the same ``ServerArgs``.
  Two steps of that build would read state the server now owns, so here they reproduce what the
  server saw when it started: the ports stay as given (SGLang's port check would find the
  server's own ports taken and move them), and the memory policy reads each GPU's total memory
  where SGLang reads the free memory of an idle GPU (probing it would create a CUDA context and
  find the server's weights). SGLang's log lines from the build are muted, so the run log keeps
  the server's one ``server_args:`` line; ``DYN_SGLANG_ATTACH_ARGS_FILE`` writes this
  process's copy, to compare with it.

What this sidecar does not have: scheduler progress (the server's HTTP process receives the
progress reports, so a job reads ``queued`` until it is terminal) and cancellation of running
GPU work (the server's HTTP process owns the cancel channel: a cancelled request stops waiting
and SGLang finishes the clip).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import os
import sys
import time
import urllib.request
from typing import Any, Iterator, Optional

import uvloop

from dynamo.common.utils.runtime import create_runtime
from dynamo.llm import ModelInput, ModelType, WorkerType, register_model
from dynamo.runtime.logging import configure_dynamo_logging
from dynamo.sglang.video_inproc import (
    InprocVideoHandler,
    build_server_args,
    sglang_serve_argv,
    split_argv,
)

logger = logging.getLogger(__name__)


def wait_for_server(url: str, timeout_s: float) -> dict[str, Any]:
    """Wait until the server answers ``/health`` (its warmup is done); return ``/server_info``."""
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=5) as response:
                if response.status == 200:
                    break
        except OSError:
            pass  # not up yet, or 503 while it warms up
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"SGLang at {url} was not healthy within {timeout_s:.0f} s"
            )
        time.sleep(1.0)
    with urllib.request.urlopen(f"{url}/server_info", timeout=5) as response:
        return json.load(response)


@contextlib.contextmanager
def _server_view() -> Iterator[None]:
    """``ServerArgs`` resolution as the running server did it, without its ports or GPUs."""
    from sglang.multimodal_gen.runtime.platforms import current_platform
    from sglang.multimodal_gen.runtime.server_args import ServerArgs
    from sglang.multimodal_gen.runtime.server_args.auto_tune import ServerArgsAutoTuner

    adjust_ports = ServerArgs._adjust_network_ports
    free_memory = ServerArgsAutoTuner._get_min_available_device_memory_gb

    def keep_ports(args: Any) -> None:
        args.scheduler_ports = [
            args.scheduler_port + r for r in range(args.dp_size or 1)
        ]

    def idle_memory(tuner: Any) -> Optional[float]:
        if current_platform.is_cpu():
            return None
        return min(
            current_platform.get_device_total_memory(device) / (1 << 30)
            for device in tuner._local_device_ids()
        )

    ServerArgs._adjust_network_ports = keep_ports
    ServerArgsAutoTuner._get_min_available_device_memory_gb = idle_memory
    logging.disable(logging.INFO)
    try:
        yield
    finally:
        logging.disable(logging.NOTSET)
        ServerArgs._adjust_network_ports = adjust_ports
        ServerArgsAutoTuner._get_min_available_device_memory_gb = free_memory


def build_attached_server_args(argv: list[str]) -> Any:
    from sglang.multimodal_gen.runtime.platforms.plugins import apply_plugin_hooks

    apply_plugin_hooks()
    with _server_view():
        return build_server_args(argv)


def _write_args(server_args: Any, path: str) -> None:
    from sglang.multimodal_gen.runtime.utils.logging_utils import _sanitize_for_logging

    with open(path, "w") as out:
        json.dump(
            _sanitize_for_logging(server_args, key_hint="server_args"), out, indent=1
        )


def attach_client(server_args: Any) -> None:
    """What ``launch_http_server_only`` sets up for the HTTP app, minus the app."""
    from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
    from sglang.multimodal_gen.runtime.server_args import (
        configure_media_url_policy,
        set_global_server_args,
    )
    from sglang.multimodal_gen.runtime.utils.trace_wrapper import init_diffusion_tracing

    if server_args.disagg_role != RoleType.MONOLITHIC or server_args.stage_deployment:
        raise ValueError(
            "video_attach serves monolithic (single-role) diffusion servers only"
        )
    if server_args.nnodes != 1:
        raise ValueError("video_attach serves single-node servers only")
    init_diffusion_tracing(server_args, "DiffHTTPServer")
    set_global_server_args(server_args)
    configure_media_url_policy(server_args)


def parse_dynamo_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="attached SGLang video sidecar")
    parser.add_argument(
        "--sglang-url", required=True, help="the server, e.g. http://127.0.0.1:30000"
    )
    parser.add_argument("--served-model-name", default=None)
    parser.add_argument(
        "--namespace", default=os.environ.get("DYN_NAMESPACE", "dynamo")
    )
    parser.add_argument("--component", default="backend")
    parser.add_argument("--endpoint", default="generate")
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=7200.0,
        help="seconds to wait for the server",
    )
    return parser.parse_args(argv)


async def worker(dyn_args: argparse.Namespace, server_args: Any) -> None:
    from sglang.multimodal_gen.runtime.scheduler_client import async_scheduler_client

    async_scheduler_client.initialize(server_args)
    if not await async_scheduler_client.ping():
        raise ConnectionError(
            f"no SGLang scheduler answers at {', '.join(server_args.scheduler_endpoints)}: "
            "pass the server's --scheduler-port after -- too"
        )
    runtime, _loop = create_runtime(
        discovery_backend=os.environ.get("DYN_DISCOVERY_BACKEND", "etcd"),
        request_plane=os.environ.get("DYN_REQUEST_PLANE", "tcp"),
    )
    endpoint = runtime.endpoint(
        f"{dyn_args.namespace}.{dyn_args.component}.{dyn_args.endpoint}"
    )
    handler = InprocVideoHandler(server_args, processes=[])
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

    await asyncio.gather(
        endpoint.serve_endpoint(
            handler.generate, graceful_shutdown=True, metrics_labels=[]
        ),
        register(),
    )


def main(argv: Optional[list[str]] = None) -> None:
    dyn_argv, engine_argv = split_argv(sys.argv[1:] if argv is None else argv)
    dyn_args = parse_dynamo_args(dyn_argv)
    configure_dynamo_logging(service_name="dynamo.sglang.video_attach")
    url = dyn_args.sglang_url.rstrip("/")
    info = wait_for_server(url, dyn_args.startup_timeout)
    server_args = build_attached_server_args(sglang_serve_argv(engine_argv))
    if info.get("model_path") != server_args.model_path:
        raise ValueError(
            f"{url} serves {info.get('model_path')!r}, the flags after -- {server_args.model_path!r}"
        )
    attach_client(server_args)
    args_file = os.environ.get("DYN_SGLANG_ATTACH_ARGS_FILE")
    if args_file:
        _write_args(server_args, args_file)
    # The server's HTTP process receives the scheduler's progress reports, not this one.
    os.environ.setdefault("DYN_SGLANG_VIDEO_PROGRESS", "0")
    logger.info(
        "attached to SGLang %s at %s: scheduler %s",
        info.get("version"),
        url,
        ", ".join(server_args.scheduler_endpoints),
    )
    uvloop.run(worker(dyn_args, server_args))


if __name__ == "__main__":
    main()
