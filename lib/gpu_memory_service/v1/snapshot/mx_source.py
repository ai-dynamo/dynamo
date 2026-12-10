# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serve a GMS V1 server's committed weights to ModelExpress peers.

A restoring server fills its allocations from this one with the ``mx``
transfer backend. The weights stay owned by the server; this process holds a
read-only lease, maps them, registers them with ModelExpress's NIXL agent and
publishes them, one byte tensor per allocation in creation order, until it is
stopped.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading
from time import monotonic

from gpu_memory_service.cli.snapshot import run_per_device
from gpu_memory_service.common.locks import GrantedLockType, RequestedLockType
from gpu_memory_service.common.vmm import VMMDeviceType, get_vmm, init_vmm
from gpu_memory_service.snapshot.backends.mx import byte_tensors, mx_load_context
from gpu_memory_service.v1 import device as device_identity
from gpu_memory_service.v1.client.session import _GMSClientSession
from gpu_memory_service.v1.snapshot.weight_artifact import (
    _Cleanup,
    _list_allocations,
    _map_export,
    _release_mapping,
    _verify_session_device,
)

logger = logging.getLogger(__name__)

_ADMISSION_POLL_SECONDS = 5.0
_SOCKET_POLL_SECONDS = 0.5
_LEASE_POLL_SECONDS = 0.5


def _wait_for_commit(
    socket_path: str, stop: threading.Event
) -> _GMSClientSession | None:
    """Take a read-only lease once the weights are committed.

    Returns None when stopped first. Each wait is short so a stop is seen.
    """
    while not stop.is_set():
        # A session retries a missing socket for its whole connect timeout.
        if not os.path.exists(socket_path):
            stop.wait(_SOCKET_POLL_SECONDS)
            continue
        try:
            session = _GMSClientSession(
                socket_path,
                RequestedLockType.RO,
                admission_timeout=_ADMISSION_POLL_SECONDS,
            )
        except ConnectionError:
            # The weights are not committed yet.
            continue
        if stop.is_set():
            session.close()
            return None
        return session
    return None


def _writer_waits(session: _GMSClientSession, stop: threading.Event) -> bool:
    """Block until stopped or until this lease alone keeps a writer waiting."""
    while not stop.wait(_LEASE_POLL_SECONDS):
        state = session.lease_state()
        # With another reader, such as a live engine, yielding admits no one.
        if state.waiting_writers and state.readers == 1:
            return True
    return False


def _serve_epoch(
    session: _GMSClientSession,
    device: int,
    rank: int,
    backend_config: dict,
    stop: threading.Event,
    yielded_epoch: tuple[tuple[str, str], int] | None,
) -> tuple[tuple[str, str], int] | None:
    """Serve the leased weights until stopped or until a writer waits.

    Returns the epoch given up to a writer, else None. An epoch this source
    already gave up is not served again: its writer has yet to replace it.
    An epoch is the server's identity with its counter, which starts again
    when the server restarts.
    """
    from modelexpress.load_strategy.base import register_tensors, unpublish_metadata
    from modelexpress.metadata.publish import publish_metadata_and_ready

    vmm = get_vmm()
    granularity = int(vmm.get_allocation_granularity(device))
    yielded = False

    def withdraw_after_yield() -> None:
        if not yielded:
            return
        logger.info(
            "Released rank %d on device %d to a waiting writer in %.3fs",
            rank,
            device,
            monotonic() - yield_started,
        )
        unpublish_metadata(ctx)

    with _Cleanup() as resources:
        # Registered first, so it runs last and whatever the other steps do. A
        # waiting writer gets the lease first: its wait is bounded, and
        # withdrawing the record can take a call to another process. A peer
        # that still picks the record fails its read and takes another source.
        resources.callback(withdraw_after_yield)
        resources.callback(session.close)
        _verify_session_device(session, device)
        epoch = (session.identity, session.lease_state().epoch)
        if epoch == yielded_epoch:
            return epoch
        records = _list_allocations(session)
        if not records:
            raise RuntimeError("GMS V1 weights server has no committed allocations")
        extents = []
        for record in records:
            mapping = _map_export(
                session, record, vmm, device, granularity, GrantedLockType.RO
            )
            resources.callback(_release_mapping, vmm, mapping)
            extents.append((mapping[0].base, record.aligned_size))
        ctx = mx_load_context(
            backend_config, rank, device, byte_tensors(extents, device)
        )
        register_tensors(None, ctx, reuse_discovered=True)
        if ctx.nixl_manager is None:
            raise RuntimeError("ModelExpress NIXL registration failed")
        resources.callback(ctx.nixl_manager.shutdown)
        try:
            # publish_metadata() only logs a failure, which would leave this
            # process serving nothing. This raises instead.
            publish_metadata_and_ready(
                ctx.mx_client,
                ctx.nixl_manager,
                ctx.tensors,
                ctx.worker_rank,
                ctx.device_id,
                ctx.identity,
                ctx.worker_id,
                accelerator=ctx.accelerator_backend.name,
            )
            logger.info(
                "Serving rank %d from device %d: %d allocations, %.2f GiB",
                rank,
                device,
                len(records),
                sum(r.aligned_size for r in records) / 2**30,
            )
            yielded = _writer_waits(session, stop)
            yield_started = monotonic()
        finally:
            if not yielded:
                # Stop advertising the source before its agent and mappings
                # go away.
                unpublish_metadata(ctx)
    return epoch if yielded else None


def serve(
    socket_path: str,
    device: int,
    rank: int,
    backend_config: dict,
    stop: threading.Event,
) -> None:
    import torch

    vmm = get_vmm()
    vmm.ensure_initialized()
    vmm.runtime_set_device(device)
    torch.cuda.set_device(device)
    yielded_epoch = None
    while (session := _wait_for_commit(socket_path, stop)) is not None:
        epoch = _serve_epoch(session, device, rank, backend_config, stop, yielded_epoch)
        if epoch is None:
            return
        if epoch == yielded_epoch:
            stop.wait(_LEASE_POLL_SECONDS)
        yielded_epoch = epoch


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    parser = argparse.ArgumentParser(
        description="Serve committed GMS V1 weights to ModelExpress peers."
    )
    parser.add_argument(
        "--device",
        type=int,
        help="GMS device whose weights to serve. Default: every device, one process each.",
    )
    parser.add_argument(
        "--source-key",
        required=True,
        help="names these weights to restoring peers, e.g. their checkpoint",
    )
    parser.add_argument(
        "--mx-server-url",
        help=(
            "ModelExpress server host:port. Default: the ModelExpress client's "
            "own setting, the MX_SERVER_ADDRESS environment variable."
        ),
    )
    # python -m passes no argv, and run_per_device forwards argv verbatim to
    # the per-device processes, so substitute the real command line first.
    argv = argv if argv is not None else sys.argv[1:]
    args = parser.parse_args(argv)
    if args.device is None:
        # Count GMS devices from /proc, without starting CUDA here.
        devices = list(range(len(device_identity.node_gpus())))
        if not devices:
            raise SystemExit("GMS V1 found no GPU that this container can open")
        run_per_device("gpu_memory_service.v1.snapshot.mx_source", argv, devices)
        return
    # ModelExpress registers the source from a background thread, retrying
    # while its server is unreachable. By default it gives up after 30
    # minutes. This process exists only to serve, so keep retrying.
    os.environ.setdefault("MX_PUBLISH_TIMEOUT_SECS", "0")
    init_vmm(VMMDeviceType.CUDA)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    gpu_uuid = device_identity.gpu_uuid(args.device)
    serve(
        device_identity.get_socket_path(gpu_uuid, "weights"),
        device_identity.cuda_ordinal(gpu_uuid),
        args.device,
        {"mx_source_key": args.source_key, "mx_server_url": args.mx_server_url},
        stop,
    )


if __name__ == "__main__":
    main()
