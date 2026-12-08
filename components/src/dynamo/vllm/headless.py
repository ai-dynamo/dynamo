# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Headless multi-node worker mode for the vLLM backend.

Used by the vLLM entry point (``dynamo.vllm.main``). Secondary nodes in a
multi-node TP/PP (or ``mp`` data-parallel) deployment run vLLM workers only — no engine
core, no scheduler, no Dynamo endpoints — bypassing DistributedRuntime
entirely (no NATS/etcd).

``--headless`` is the multi-node mechanism for ``--data-parallel-backend mp``
(vLLM asserts ``nnodes > 1`` only with the ``mp`` backend). It is distinct
from — and mutually exclusive with — elastic-EP scaling, which requires the
Ray DP backend (``--data-parallel-backend ray``) with ``nnodes == 1``; there
the head node's engine schedules DP-worker Ray actors across the Ray cluster,
so secondary nodes run neither this headless mode nor the backend at all.
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing
import os
import signal
import threading
import time
import uuid
from datetime import timedelta
from typing import TYPE_CHECKING

from dynamo.vllm.nixl_telemetry import allow_nixl_telemetry_capture

if TYPE_CHECKING:
    from .args import Config


logger = logging.getLogger(__name__)
_FOLLOWER_KEY = "dynamo/headless/follower/"


def uses_headless_followers(engine_args) -> bool:
    # A single multiprocessing TP/PP replica has one scheduler on rank zero.
    # A headless data-parallel node can instead own an independent EngineCore.
    return (
        engine_args.nnodes > 1
        and engine_args.data_parallel_size == 1
        and engine_args.distributed_executor_backend in (None, "mp")
    )


def _rendezvous(engine_args, timeout_seconds=1):
    from torch.distributed import TCPStore

    # The torch process group on rank zero owns this store for this deployment.
    # An observer must never join the collective's expected worker count.
    return TCPStore(
        engine_args.master_addr,
        engine_args.master_port,
        world_size=None,
        is_master=False,
        timeout=timedelta(seconds=timeout_seconds),
        wait_for_workers=False,
    )


def notify_headless_followers(engine_args) -> None:
    """Release registered followers after rank zero has drained inference and KV."""
    store = _rendezvous(engine_args)
    releases = []
    for rank in range(1, engine_args.nnodes):
        key = f"{_FOLLOWER_KEY}{rank}"
        if store.check([key]):
            releases.append(store.get(key).decode())
    if releases:
        store.multi_set(releases, ["drained"] * len(releases))
        # Keep the rank-zero store alive until the registered followers have
        # received their release. A lost rank cannot hold up engine teardown.
        store.wait([key + "/ack" for key in releases], timedelta(seconds=1))


def _watch_leader(args, stopped, registered, drained, connect_timeout):
    from torch.distributed import DistNetworkError, DistStoreError

    # Per-process keys prevent an old release from stopping a replacement worker.
    key = f"{_FOLLOWER_KEY}{args.node_rank}"
    release = f"{key}/{uuid.uuid4().hex}"
    while not stopped.is_set() and not drained.is_set():
        try:
            store = _rendezvous(args, connect_timeout)
            store.set(key, release)
            registered.set()
            # TCPStore passes this timeout to poll(2). Wait for release or
            # disconnect without periodically querying the rendezvous server.
            store.wait([release], timedelta(milliseconds=-1))
            drained.set()
            store.set(release + "/ack", "received")
            return
        except (DistNetworkError, DistStoreError):
            # Rank zero may still be starting, or its store may already be gone.
            # Only an explicit release or the local deadline permits shutdown.
            stopped.wait(1)


def _run_headless_child(args) -> None:
    os.setsid()
    parent = multiprocessing.parent_process()
    assert parent is not None

    def watch_parent():
        parent.join()
        os.killpg(os.getpid(), signal.SIGKILL)

    threading.Thread(target=watch_parent, daemon=True).start()
    from vllm.entrypoints.cli.serve import run_headless

    run_headless(args)


def _run_follower(args) -> None:
    from vllm import envs

    from dynamo.common.utils.worker_shutdown import worker_shutdown_timeouts

    total, cleanup = worker_shutdown_timeouts()
    deadline = None
    stopped = threading.Event()
    registered = threading.Event()
    drained = threading.Event()

    def request_shutdown(signum, frame):
        nonlocal deadline
        now = time.monotonic()
        deadline = now + total if deadline is None else now

    # Upstream owns its signal handlers. Isolate it so local SIGTERM leaves
    # the compute ranks alive while the leader still needs them.
    child = multiprocessing.get_context("spawn").Process(
        target=_run_headless_child, args=(args,)
    )

    def kill_worker_group():
        # A crashed supervisor can leave GPU workers in its process group.
        # setsid may not have run yet if startup was interrupted.
        pid = child.pid
        if pid is None:
            return
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            if child.is_alive():
                child.kill()

    previous = {}
    try:
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous[sig] = signal.signal(sig, request_shutdown)
        ready_timeout = envs.VLLM_ENGINE_READY_TIMEOUT_S
        threading.Thread(
            target=_watch_leader,
            args=(args, stopped, registered, drained, ready_timeout),
            daemon=True,
        ).start()
        # Register before starting the compute ranks so a serving replica can
        # always receive a leader-only shutdown, even just after startup.
        ready_by = time.monotonic() + ready_timeout
        while not registered.wait(0.25):
            if deadline is not None:
                return
            if time.monotonic() >= ready_by:
                raise RuntimeError(
                    "Timed out registering with the headless vLLM leader"
                )
        if drained.is_set() or deadline is not None:
            return
        child.start()
        while child.is_alive() and not drained.is_set():
            remaining = 0.25
            if deadline is not None:
                remaining = min(remaining, deadline - cleanup - time.monotonic())
                if remaining <= 0:
                    break
            child.join(timeout=remaining)
        sent_term = child.is_alive()
        if sent_term:
            if deadline is None:
                deadline = time.monotonic() + total
            logger.info(
                "Stopping headless vLLM workers (leader_drained=%s)", drained.is_set()
            )
            child.terminate()
            while child.is_alive():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    kill_worker_group()
                    os._exit(70)
                child.join(timeout=min(remaining, 0.25))
        if child.exitcode and not (sent_term and child.exitcode == -signal.SIGTERM):
            raise SystemExit(
                128 - child.exitcode if child.exitcode < 0 else child.exitcode
            )
    finally:
        stopped.set()
        if child.pid is not None:
            kill_worker_group()
            child.join()
            child.close()
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def build_headless_namespace(config: Config) -> argparse.Namespace:
    """Build an argparse Namespace from engine_args for vLLM's run_headless().

    run_headless() expects the raw CLI namespace. We reconstruct it from
    the already-parsed AsyncEngineArgs so parse_args() doesn't need to
    leak transport details.
    """
    ns = argparse.Namespace(**vars(config.engine_args))
    # run_headless() reads api_server_count; default to 0 (no API server)
    if not hasattr(ns, "api_server_count"):
        ns.api_server_count = 0
    return ns


def run_dynamo_headless(config: Config) -> None:
    """Run in headless mode for multi-node TP/PP.

    Secondary nodes spawn vLLM workers only — no engine core, no scheduler,
    no Dynamo endpoints. Bypasses DistributedRuntime entirely (no NATS/etcd).
    """
    # Before run_headless spawns workers: a false NIXL_TELEMETRY_ENABLE
    # vetoes capture on every TP rank, and this path skips setup_vllm_engine.
    allow_nixl_telemetry_capture()

    # Propagate worker_cls for custom load formats so headless workers use
    # the same model loader settings as the leader node.
    if config.engine_args.load_format == "gms":
        config.engine_args.worker_cls = (
            "gpu_memory_service.integrations.vllm.worker.GMSWorker"
        )

        if config.gms_shadow_mode:
            from gpu_memory_service.integrations.vllm.utils import (
                configure_gms_lock_mode,
                configure_mx_ports,
            )

            os.environ["DYN_GMS_SCRATCH_KV_ENABLED"] = "1"
            configure_gms_lock_mode(config.engine_args)
            configure_mx_ports(config.engine_args)

    # ModelExpress uses vLLM's plugin path with --load-format=modelexpress.
    # Dynamo does not set a custom worker class here.

    args = build_headless_namespace(config)
    if uses_headless_followers(args) and args.node_rank > 0:
        _run_follower(args)
    else:
        from vllm.entrypoints.cli.serve import run_headless

        run_headless(args)
