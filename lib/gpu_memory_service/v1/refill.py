# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Weight-free suspend for one rank, refilled from a ModelExpress peer.

With ``DYN_GMS_MX_SOURCE_KEY`` set, a rank runs its GPU's GMS V1 server as a
child process and serves its committed weights to peers under that key.
Suspending stops both, so a process checkpoint holds no weight memory.
Resuming starts a fresh server, fills the rank's saved weight allocations
from a peer serving the same key, and checks the bytes every live
Parameter views against the checksum taken before the suspend. With no peer, the engine may
reload the weights from the model files instead, under the same check.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from gpu_memory_service.snapshot.transfer import (
    FileTransferSource,
    GMSSnapshotConfig,
    GMSTransferTarget,
)
from gpu_memory_service.v1 import device as device_identity
from gpu_memory_service.v1.client.mapping import LocalMapping

logger = logging.getLogger(__name__)

SOURCE_KEY_ENV = "DYN_GMS_MX_SOURCE_KEY"
WAIT_ENV = "DYN_GMS_MX_WAIT_SECS"
LISTEN_PORT_ENV = "DYN_GMS_MX_LISTEN_PORT"
_DOMAINS = ("weights", "kv_cache")
_POLL_S = 1.0
_CHECKSUM_CHUNK_WORDS = 1 << 24
_KNUTH = 2654435761
_STOP_TIMEOUT_S = 30.0


class NoPeerError(RuntimeError):
    """No peer served the weights within the wait.

    A candidate tried earlier may have written part of the allocations.
    """


@dataclass(frozen=True)
class RefillConfig:
    """Where a rank's weights come from after a weight-free suspend.

    Attributes:
        source_key: ModelExpress key every replica of these weights serves
            under. It must change whenever the weights or their layout do.
        wait_s: How long a resume waits for a peer to serve the key.
        listen_port: NIXL listen port of GMS device 0; device N uses this + N.
    """

    source_key: str
    wait_s: float
    listen_port: int

    @classmethod
    def from_environment(cls) -> RefillConfig | None:
        """The configuration from ``DYN_GMS_MX_*``, or None when unset."""
        source_key = os.environ.get(SOURCE_KEY_ENV)
        if not source_key:
            return None
        return cls(
            source_key,
            float(os.environ.get(WAIT_ENV, "60")),
            int(os.environ.get(LISTEN_PORT_ENV, "25555")),
        )


def engine_rank() -> int:
    """This process's rank in the engine, which names the weight shard it holds.

    A donor serves its weights under this rank and a restore asks for its own,
    so replicas pair shard for shard. A GPU's index on the node does not name
    the shard: a Snapshot restore can back a CUDA ordinal with another GPU.
    """
    import torch.distributed as dist

    # An engine of one process starts no process group and holds one shard. A
    # multi-rank engine without one would serve every shard as rank 0, which
    # the restore's checksum refuses.
    return dist.get_rank() if dist.is_initialized() else 0


def gms_device(cuda_device: int) -> int:
    """The GMS device index (PCI bus order) of a CUDA ordinal."""
    uuid = device_identity.get_device_uuid(cuda_device)
    for index, gpu in enumerate(device_identity.node_gpus()):
        if gpu.uuid == uuid:
            return index
    raise RuntimeError(f"GPU {uuid} is not one this container can open")


# Runs a module as __main__ in a child that dies with its parent: GMS servers
# and donors hold GPU memory, and a rank killed without stop() must not leave
# them to PID 1. argv: parent PID, module, module arguments.
_CHILD_BOOT = """
import ctypes, os, runpy, signal, sys
ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
if os.getppid() != int(sys.argv[1]):
    sys.exit(1)
sys.argv = sys.argv[2:]
runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
"""


class _Child:
    """A ``python -m`` child process that SIGTERM stops and that dies with us."""

    def __init__(self, argv: Sequence[str]):
        self._module_argv = list(argv)
        self._process: subprocess.Popen | None = None

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def start(self) -> None:
        """Start the child.

        Raises:
            RuntimeError: Called off the main thread, or already running. The
                kernel sends the parent-death signal when the thread that
                started the child ends, so only the main thread, which lives
                as long as the process, may start one. vLLM runs a worker's
                init and its RPCs on that thread.
        """
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError(
                f"{self._module_argv[0]} must be started from the main thread"
            )
        if self.running:
            raise RuntimeError(f"{self._module_argv[0]} is already running")
        self._process = subprocess.Popen(
            [sys.executable, "-c", _CHILD_BOOT, str(os.getpid()), *self._module_argv]
        )

    def exited(self) -> int | None:
        """The exit status, or None while it runs."""
        return None if self._process is None else self._process.poll()

    def wait(self) -> int | None:
        """Wait for the child to end.

        Returns:
            Its exit status, or None when stop() ended it or it never started.
        """
        process = self._process
        if process is None:
            return None
        status = process.wait()
        return None if self._process is not process else status

    def stop(self) -> None:
        if self._process is None:
            return
        process, self._process = self._process, None
        process.terminate()
        try:
            process.wait(_STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            logger.warning("%s ignored SIGTERM; killing it", self._module_argv[0])
            process.kill()
            process.wait()


class OwnedServer:
    """This rank's GMS V1 server, run as a child of the worker.

    A Snapshot restore can resume the rank on another GPU, so every start
    resolves the GPU, its sockets and the child's command line again.
    """

    def __init__(self, cuda_device: int):
        self._cuda_device = cuda_device
        self._sockets: list[str] = []
        self._child: _Child | None = None

    def _resolve(self) -> tuple[list[str], list[str]]:
        """The child's argv and the sockets for the GPU the rank has now."""
        device_identity.invalidate_device_uuid_cache()
        uuid = device_identity.get_device_uuid(self._cuda_device)
        index = gms_device(self._cuda_device)
        sockets = [device_identity.get_socket_path(uuid, d) for d in _DOMAINS]
        return (
            ["gpu_memory_service.v1.cli", "--device", str(index), "--gpu-uuid", uuid],
            sockets,
        )

    def start(self, timeout_s: float) -> None:
        """Start the server and wait for both of its sockets."""
        if self._child is not None and self._child.running:
            raise RuntimeError("GMS V1 server is already running")
        argv, self._sockets = self._resolve()
        self._child = _Child(argv)
        for path in self._sockets:
            if os.path.exists(path):
                os.unlink(path)
        self._child.start()
        deadline = time.monotonic() + timeout_s
        while not all(os.path.exists(path) for path in self._sockets):
            if (status := self._child.exited()) is not None:
                raise RuntimeError(f"GMS V1 server exited with {status} at start")
            if time.monotonic() > deadline:
                self._child.stop()
                raise TimeoutError(f"GMS V1 server not up within {timeout_s} s")
            time.sleep(_POLL_S / 10)

    def stop(self) -> None:
        """Stop the server; its allocations, the weights among them, go away."""
        if self._child is not None:
            self._child.stop()


class Donor:
    """Serves this rank's committed weights to restoring peers."""

    def __init__(self, cuda_device: int, config: RefillConfig):
        self._cuda_device = cuda_device
        self._source_key = config.source_key
        self._child: _Child | None = None
        self._watcher: threading.Thread | None = None

    def _argv(self) -> list[str]:
        """The child's argv for the GPU the rank has now, as a restore may move it."""
        device_identity.invalidate_device_uuid_cache()
        return [
            "gpu_memory_service.v1.snapshot.mx_source",
            "--device",
            str(gms_device(self._cuda_device)),
            "--source-key",
            self._source_key,
            "--rank",
            str(engine_rank()),
        ]

    def start(self) -> None:
        """Start the donor, and a thread that reports it if it dies unstopped."""
        if self._child is not None and self._child.running:
            raise RuntimeError("GMS V1 donor is already running")
        self._child = _Child(self._argv())
        self._child.start()
        self._watcher = threading.Thread(
            target=self._report_exit, args=(self._child,), daemon=True
        )
        self._watcher.start()

    def _report_exit(self, child: _Child) -> None:
        """Log at error level when ``child`` ends without stop()."""
        if (status := child.wait()) is not None:
            logger.error(
                "GMS V1 donor for %s exited with %d; peers find no weight "
                "source on this rank",
                self._source_key,
                status,
            )

    def stop(self) -> None:
        """Stop the donor and its watcher."""
        if self._child is not None:
            self._child.stop()
        if self._watcher is not None:
            self._watcher.join()


def region_checksums(
    spans: Mapping[int, tuple[int, str]], device: int
) -> dict[int, int]:
    """A position-weighted checksum of each Parameter span, keyed by VA.

    Only the bytes Parameters view are summed. The rest of a weight
    allocation holds bytes of tensors copied out or freed during loading,
    which differ between replicas.

    Args:
        spans: {VA: (length in bytes, label)}, as ``parameter_spans`` gives.
        device: The CUDA device the spans are mapped on.
    """
    from gpu_memory_service.snapshot.backends.mx import byte_tensors

    vas = sorted(spans)
    tensors = byte_tensors([(va, spans[va][0]) for va in vas], device)
    sums = [position_checksum(tensor) for tensor in tensors.values()]
    return dict(zip(vas, (int(s) for s in sums), strict=True))


def position_checksum(data):
    """Sum of each 32-bit word times a weight that depends on its index.

    Moving a chunk to another offset, or swapping two words, changes the sum.
    Works through ``_CHECKSUM_CHUNK_WORDS`` words at a time, so its
    temporaries stay within a few hundred MiB of a nearly full GPU.

    Args:
        data: A 1-D uint8 tensor.

    Returns:
        A 0-d int64 tensor on the data's device.
    """
    import torch

    words = data.numel() // 4
    view = data[: words * 4].view(torch.int32)
    total = torch.zeros((), dtype=torch.int64, device=data.device)
    for start in range(0, words, _CHECKSUM_CHUNK_WORDS):
        chunk = view[start : start + _CHECKSUM_CHUNK_WORDS].to(torch.int64)
        index = torch.arange(
            start, start + chunk.numel(), dtype=torch.int64, device=data.device
        )
        # Unsigned word times Knuth's multiplicative hash of its index, mod 2^64.
        total += ((chunk & 0xFFFFFFFF) * (index * _KNUTH + 1)).sum()
    tail = data[words * 4 :].to(torch.int64)
    index = torch.arange(tail.numel(), dtype=torch.int64, device=data.device)
    return total + (tail * ((index + words) * _KNUTH + 3)).sum()


def verify_regions(
    spans: Mapping[int, tuple[int, str]],
    before: Mapping[int, int],
    after: Mapping[int, int],
) -> None:
    """Raise unless every span's checksum before is unchanged after.

    Args:
        spans: The checksummed spans, whose labels name those that differ.
        before: Checksums taken at suspend.
        after: Checksums of the refilled spans.
    """
    if set(before) != set(after):
        raise RuntimeError(
            f"GMS weight regions changed: {len(before)} before, {len(after)} after"
        )
    bad = sorted(va for va in before if before[va] != after[va])
    if bad:
        raise RuntimeError(
            f"{len(bad)} of {len(before)} refilled GMS weight spans differ "
            f"from the capture: "
            + ", ".join(f"{spans[va][1]} at {va:#x}" for va in bad[:8])
        )


def fill_from_peer(
    mappings: Sequence[LocalMapping],
    cuda_device: int,
    config: RefillConfig,
) -> None:
    """Fill ``mappings``, mapped RW, from a peer serving ``config.source_key``.

    The peer is the one serving this process's engine rank. Allocations pair
    with the peer's in order and must agree on size. A
    ``NoSourceError`` is retried until ``config.wait_s``, including one that
    follows a partial write; the caller commits nothing until every region
    verifies.

    Raises:
        NoPeerError: No peer served the key within ``config.wait_s``. Any
            other failure, ``P2PUnavailableError`` included, raises at once.
    """
    from gpu_memory_service.snapshot.backends.mx import MXTransferBackend, NoSourceError

    index = gms_device(cuda_device)
    rank = engine_rank()
    sources = [
        FileTransferSource(m.allocation_id, "", 0, m.aligned_size) for m in mappings
    ]
    targets = {
        m.allocation_id: GMSTransferTarget(
            m.allocation_id, m.base, cuda_device, m.aligned_size
        )
        for m in mappings
    }
    snapshot_config = GMSSnapshotConfig(
        device=cuda_device,
        max_workers=1,
        backend_config={
            "mx_rank": rank,
            "mx_source_key": config.source_key,
            "mx_listen_port": config.listen_port + index,
        },
    )
    deadline = time.monotonic() + config.wait_s
    started = time.monotonic()
    while True:
        backend = MXTransferBackend(config=snapshot_config)
        try:
            backend.start_restore(sources).restore(targets)
            break
        except NoSourceError as exc:
            if time.monotonic() > deadline:
                raise NoPeerError(
                    f"no peer served {config.source_key} within {config.wait_s} s"
                ) from exc
        finally:
            backend.close()
        time.sleep(_POLL_S)
    logger.info(
        "GMS V1 refilled rank=%d device=%d allocations=%d bytes=%d from %s in %.3fs",
        rank,
        cuda_device,
        len(sources),
        sum(s.byte_count for s in sources),
        config.source_key,
        time.monotonic() - started,
    )
