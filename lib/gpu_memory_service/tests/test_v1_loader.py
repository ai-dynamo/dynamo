# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import os
import signal
import subprocess
import sys
import textwrap
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from _deps import HAS_GMS, HAS_TORCH

if not HAS_GMS:
    pytest.skip(
        "gpu_memory_service package is not available in this test image",
        allow_module_level=True,
    )

from gpu_memory_service.cli import snapshot as per_device
from gpu_memory_service.snapshot.backends import mx
from gpu_memory_service.snapshot.transfer import (
    FileTransferSource,
    GMSSnapshotConfig,
    GMSTransferTarget,
)
from gpu_memory_service.v1.snapshot import loader, mx_source

if HAS_TORCH:
    import torch

try:
    from modelexpress import p2p_pb2
    from modelexpress.adapter import StrategyFailed
    from modelexpress.load_strategy import base as strategy_base
    from modelexpress.load_strategy.rdma_strategy import RdmaStrategy
    from modelexpress.metadata import client_factory, publish
except ImportError:  # The ModelExpress tests skip without the package.
    p2p_pb2 = StrategyFailed = strategy_base = RdmaStrategy = None
    client_factory = publish = None

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.none,
    pytest.mark.gpu_0,
]


_BUS_ORDER = ["GPU-a", "GPU-b", "GPU-c", "GPU-d"]
_CUDA_ORDER = ["GPU-b", "GPU-a", "GPU-c", "GPU-d"]


def _load(argv: list[str]):
    """The loader's load_weights call on that pod."""
    identity = loader.device_identity
    with patch.object(loader, "init_vmm"), patch.object(
        loader, "load_weights"
    ) as load_weights, patch.object(
        identity, "gpu_uuid", _BUS_ORDER.__getitem__
    ), patch.object(
        identity, "cuda_ordinal", _CUDA_ORDER.index
    ):
        loader.main(["--checkpoint-dir", "/ckpt", *argv])
    return load_weights.call_args


def _backend_config(argv: list[str]) -> dict:
    return _load(argv).kwargs["backend_config"]


def test_device_n_loads_its_artifact_into_the_nth_gpu_in_bus_order(monkeypatch):
    monkeypatch.setenv("GMS_SOCKET_DIR", "/run/gms")

    assert _load(["--device", "1"]).args == (
        "/ckpt/device-1",
        "/run/gms/gms_GPU-b_weights.sock",
        0,
    )


def test_confined_server_passes_its_gpu_instead_of_listing_gpus(monkeypatch):
    monkeypatch.setenv("GMS_SOCKET_DIR", "/run/gms")
    args = loader.parse_args(["--checkpoint-dir", "/ckpt", "--device", "1"])
    args.gpu_uuid = "GPU-b"

    def unlisted(_device):
        raise AssertionError("a confined process cannot list the GPUs")

    identity = loader.device_identity
    with patch.object(loader, "init_vmm"), patch.object(
        loader, "load_weights"
    ) as load_weights, patch.object(identity, "gpu_uuid", unlisted), patch.object(
        identity, "cuda_ordinal", _CUDA_ORDER.index
    ):
        loader.load(args)

    assert load_weights.call_args.args[1] == "/run/gms/gms_GPU-b_weights.sock"


def test_backend_config_carries_storage_backend_settings():
    assert _backend_config(
        [
            "--sharded-ssd-roots",
            "/ssd0,/ssd1",
            "--sharded-ssd-queues-per-root",
            "4",
            "--posix-backend-param",
            "ios_pool_size=64",
        ]
    ) == {
        "sharded_ssd_roots": ["/ssd0", "/ssd1"],
        "sharded_ssd_queues_per_root": 4,
        "posix_backend_params": {"ios_pool_size": "64"},
    }


def test_mx_device_selects_peer_rank_and_listen_port():
    config = _backend_config(
        ["--transfer-backend", "mx", "--mx-source-key", "ckpt-1", "--device", "3"]
    )

    assert config["mx_rank"] == 3
    assert config["mx_source_key"] == "ckpt-1"
    assert config["mx_server_url"] is None
    assert config["mx_listen_port"] == 25558


def test_mx_needs_a_source_key():
    with pytest.raises(SystemExit):
        _backend_config(["--transfer-backend", "mx"])


def test_mx_source_serves_every_device_by_default(monkeypatch):
    launched = []

    class _Exited:
        def __init__(self, argv) -> None:
            launched.append(argv[3:])
            self.pid = len(launched)

        def poll(self) -> int:
            return 0

        def wait(self) -> int:
            return 0

    def no_cuda(_device_type):
        raise AssertionError("listing devices must not start CUDA")

    monkeypatch.setattr(per_device, "init_vmm", no_cuda)
    monkeypatch.setattr(mx_source.device_identity, "node_gpus", lambda: [object()] * 3)
    monkeypatch.setattr(per_device.subprocess, "Popen", _Exited)

    mx_source.main(["--source-key", "ckpt-1"])

    assert launched == [
        ["--source-key", "ckpt-1", "--device", str(device)] for device in range(3)
    ]


def _wait_for(paths, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while not all(path.exists() for path in paths):
        assert time.monotonic() < deadline, f"timed out waiting for {paths}"
        time.sleep(0.05)


@pytest.mark.timeout(60)
def test_sigterm_stops_each_device_process_and_waits_for_its_cleanup(tmp_path):
    # Stands in for one device's process, e.g. an MX source that must
    # unpublish before it exits. It quits on its own if orphaned.
    (tmp_path / "device_child.py").write_text(
        textwrap.dedent(
            """
            import os, pathlib, signal, sys, time
            out = pathlib.Path(sys.argv[1])
            device = sys.argv[sys.argv.index("--device") + 1]
            parent = os.getppid()

            def stop(*_):
                time.sleep(0.2)
                (out / f"cleaned-{device}").touch()
                sys.exit(0)

            signal.signal(signal.SIGTERM, stop)
            (out / f"ready-{device}").touch()
            while os.getppid() == parent:
                time.sleep(0.05)
            """
        )
    )
    python_path = [str(tmp_path), os.environ.get("PYTHONPATH", "")]
    launcher = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "from gpu_memory_service.cli.snapshot import run_per_device\n"
            "run_per_device('device_child', sys.argv[1:], [0, 1])",
            str(tmp_path),
        ],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(python_path)},
    )
    try:
        _wait_for([tmp_path / "ready-0", tmp_path / "ready-1"], timeout=30)
        launcher.send_signal(signal.SIGTERM)
        assert launcher.wait(timeout=30) == 128 + signal.SIGTERM
        assert (tmp_path / "cleaned-0").exists()
        assert (tmp_path / "cleaned-1").exists()
    finally:
        launcher.kill()
        launcher.wait()


def test_mx_source_fails_without_gpus(monkeypatch):
    monkeypatch.setattr(mx_source.device_identity, "node_gpus", lambda: [])

    with pytest.raises(SystemExit, match="no GPU"):
        mx_source.main(["--source-key", "ckpt-1"])


def _stub_source_device(monkeypatch):
    vmm = SimpleNamespace(
        ensure_initialized=lambda: None,
        runtime_set_device=lambda _device: None,
        get_allocation_granularity=lambda _device: 2**21,
    )
    monkeypatch.setattr(torch.cuda, "set_device", lambda _device: None)
    monkeypatch.setattr(mx_source, "get_vmm", lambda: vmm)


_needs_mx_and_torch = pytest.mark.skipif(
    importlib.util.find_spec("modelexpress") is None or not HAS_TORCH,
    reason="modelexpress and torch required",
)


def _fake_mx_source(
    monkeypatch, events, sessions, publish_error=None, server_nonces=None
):
    """Stand in for the GMS sessions, CUDA and ModelExpress `serve` uses.

    Each of `sessions` is the lease states its session reports, in order, as
    (epoch, readers, waiting writers); a callable among them runs first.
    `server_nonces` names the server each session reaches, one server if None.
    """
    ctx = SimpleNamespace(
        mx_client=None,
        nixl_manager=None,
        tensors={},
        worker_rank=0,
        device_id=0,
        identity=None,
        worker_id="gms-test",
        accelerator_backend=SimpleNamespace(name="cuda"),
    )

    def register(_model, context, reuse_discovered):
        context.nixl_manager = SimpleNamespace(
            shutdown=lambda: events.append("shutdown agent")
        )

    def publish_and_ready(*_args, **_kwargs):
        events.append("publish")
        if publish_error is not None:
            raise publish_error

    def connect(*_args, **_kwargs):
        states = iter(sessions.pop(0))

        def lease_state():
            state = next(states)
            if callable(state):
                state()
                state = next(states)
            epoch, readers, waiting_writers = state
            return SimpleNamespace(
                epoch=epoch, readers=readers, waiting_writers=waiting_writers
            )

        def close():
            # A session that closes early did not read what the script says it reads.
            assert next(states, None) is None
            events.append("close session")

        nonce = server_nonces.pop(0) if server_nonces else "server"
        return SimpleNamespace(
            close=close,
            identity=(nonce, "GPU-a"),
            lease_state=lease_state,
        )

    _stub_source_device(monkeypatch)
    monkeypatch.setattr(mx_source, "_GMSClientSession", connect)
    monkeypatch.setattr(mx_source, "_verify_session_device", lambda *_args: None)
    monkeypatch.setattr(
        mx_source,
        "_list_allocations",
        lambda _session: [SimpleNamespace(aligned_size=2**21)],
    )
    monkeypatch.setattr(
        mx_source, "_map_export", lambda *_args: [SimpleNamespace(base=0x1000)]
    )
    monkeypatch.setattr(
        mx_source, "_release_mapping", lambda *_args: events.append("unmap")
    )
    monkeypatch.setattr(mx_source, "byte_tensors", lambda *_args: {})
    monkeypatch.setattr(mx_source, "mx_load_context", lambda *_args: ctx)
    monkeypatch.setattr(strategy_base, "register_tensors", register)
    monkeypatch.setattr(
        strategy_base, "unpublish_metadata", lambda _ctx: events.append("unpublish")
    )
    monkeypatch.setattr(publish, "publish_metadata_and_ready", publish_and_ready)


@pytest.mark.vllm
@_needs_mx_and_torch
@pytest.mark.parametrize("publish_error", [None, RuntimeError("port in use")])
def test_mx_source_stops_advertising_before_releasing_its_weights(
    monkeypatch, tmp_path, publish_error
):
    import threading

    events = []
    stop = threading.Event()
    socket_path = tmp_path / "gms.sock"
    socket_path.touch()
    # Stopped while serving: a stop before the lease means nothing is served.
    # A failed publish ends the session before it reads its lease again.
    states = [(1, 1, 0)] if publish_error else [(1, 1, 0), stop.set, (1, 1, 0)]
    _fake_mx_source(monkeypatch, events, [states], publish_error)
    monkeypatch.setattr(mx_source, "_LEASE_POLL_SECONDS", 0)

    if publish_error is None:
        mx_source.serve(str(socket_path), 0, 0, {}, stop)
    else:
        with pytest.raises(RuntimeError, match="port in use"):
            mx_source.serve(str(socket_path), 0, 0, {}, stop)

    assert events == [
        "publish",
        "unpublish",
        "shutdown agent",
        "unmap",
        "close session",
    ]


@pytest.mark.vllm
@_needs_mx_and_torch
@pytest.mark.timeout(10)
def test_mx_source_yields_to_a_waiting_writer_and_serves_the_next_epoch(
    monkeypatch, tmp_path
):
    import threading

    events = []
    stop = threading.Event()
    socket_path = tmp_path / "gms.sock"
    socket_path.touch()
    _fake_mx_source(
        monkeypatch,
        events,
        [
            # Epoch 1 is served until only this lease keeps a writer waiting.
            [(1, 2, 0), (1, 2, 1), (1, 1, 1)],
            # The writer gave up: epoch 1 is still there and is not served.
            [(1, 1, 0)],
            # The writer committed epoch 2: served until stopped.
            [(2, 2, 0), stop.set, (2, 2, 0)],
        ],
    )
    monkeypatch.setattr(mx_source, "_LEASE_POLL_SECONDS", 0, raising=False)

    mx_source.serve(str(socket_path), 0, 0, {}, stop)

    assert events == [
        "publish",
        # The writer's wait is bounded: the lease goes first.
        "shutdown agent",
        "unmap",
        "close session",
        "unpublish",
        "close session",
        "publish",
        "unpublish",
        "shutdown agent",
        "unmap",
        "close session",
    ]


@pytest.mark.vllm
@_needs_mx_and_torch
@pytest.mark.timeout(10)
def test_mx_source_withdraws_its_record_when_a_yield_cleanup_fails(
    monkeypatch, tmp_path
):
    import threading

    events = []
    socket_path = tmp_path / "gms.sock"
    socket_path.touch()
    _fake_mx_source(monkeypatch, events, [[(1, 2, 0), (1, 1, 1)]])
    monkeypatch.setattr(mx_source, "_LEASE_POLL_SECONDS", 0)

    def fail_to_unmap(*_args):
        events.append("unmap")
        raise RuntimeError("unmap failed")

    monkeypatch.setattr(mx_source, "_release_mapping", fail_to_unmap)

    with pytest.raises(RuntimeError, match="unmap failed"):
        mx_source.serve(str(socket_path), 0, 0, {}, threading.Event())

    assert events == [
        "publish",
        "shutdown agent",
        "unmap",
        "close session",
        "unpublish",
    ]


@pytest.mark.vllm
@_needs_mx_and_torch
@pytest.mark.timeout(10)
def test_mx_source_serves_a_restarted_server_that_reuses_an_epoch(
    monkeypatch, tmp_path
):
    import threading

    events = []
    stop = threading.Event()
    socket_path = tmp_path / "gms.sock"
    socket_path.touch()
    _fake_mx_source(
        monkeypatch,
        events,
        [
            [(1, 2, 0), (1, 1, 1)],
            # A restarted server counts from zero, so its first commit is 1 again.
            [(1, 2, 0), stop.set, (1, 2, 0)],
        ],
        server_nonces=["before restart", "after restart"],
    )
    monkeypatch.setattr(mx_source, "_LEASE_POLL_SECONDS", 0)

    mx_source.serve(str(socket_path), 0, 0, {}, stop)

    assert events.count("publish") == 2


@pytest.mark.vllm
@_needs_mx_and_torch
@pytest.mark.timeout(10)
def test_mx_source_stops_after_a_writer_gave_up(monkeypatch, tmp_path):
    import threading

    events = []
    stop = threading.Event()
    socket_path = tmp_path / "gms.sock"
    socket_path.touch()
    # The writer gave up, so epoch 1 stays and is not served; then the stop comes.
    _fake_mx_source(
        monkeypatch, events, [[(1, 2, 0), (1, 1, 1)], [stop.set, (1, 1, 0)]]
    )
    monkeypatch.setattr(mx_source, "_LEASE_POLL_SECONDS", 0)

    mx_source.serve(str(socket_path), 0, 0, {}, stop)

    assert events.count("close session") == 2


@pytest.mark.vllm
@_needs_mx_and_torch
@pytest.mark.timeout(10)
def test_mx_source_waits_for_the_commit_until_stopped(monkeypatch, tmp_path):
    import threading

    stop = threading.Event()
    requested = []
    socket_path = tmp_path / "gms.sock"
    socket_path.touch()

    def not_committed(_path, lock_type, **_kwargs):
        requested.append(lock_type)
        if len(requested) == 3:
            stop.set()
        raise ConnectionError("Timed out waiting for GMS handshake or lock admission")

    _stub_source_device(monkeypatch)
    monkeypatch.setattr(mx_source, "_GMSClientSession", not_committed)

    mx_source.serve(str(socket_path), 0, 0, {}, stop)

    assert requested == [mx_source.RequestedLockType.RO] * 3


@pytest.mark.vllm
@_needs_mx_and_torch
def test_mx_source_sees_a_stop_while_the_socket_is_missing(monkeypatch, tmp_path):
    import threading

    class StopOnFirstWait(threading.Event):
        waits: list[float | None] = []

        def wait(self, timeout=None):
            self.waits.append(timeout)
            self.set()
            return True

    stop = StopOnFirstWait()
    sessions = []
    _stub_source_device(monkeypatch)
    monkeypatch.setattr(
        mx_source, "_GMSClientSession", lambda *args, **kwargs: sessions.append(args)
    )

    mx_source.serve(str(tmp_path / "gms.sock"), 0, 0, {}, stop)

    assert stop.waits == [mx_source._SOCKET_POLL_SECONDS]
    assert sessions == []


@pytest.mark.vllm
@_needs_mx_and_torch
def test_mx_source_closes_a_lease_granted_after_the_stop(monkeypatch, tmp_path):
    import threading

    stop = threading.Event()
    calls = []
    socket_path = tmp_path / "gms.sock"
    socket_path.touch()

    def granted_during_stop(_path, _lock_type, **_kwargs):
        stop.set()
        return SimpleNamespace(close=lambda: calls.append("close"))

    _stub_source_device(monkeypatch)
    monkeypatch.setattr(mx_source, "_GMSClientSession", granted_during_stop)
    monkeypatch.setattr(
        mx_source, "_list_allocations", lambda _session: calls.append("list")
    )

    mx_source.serve(str(socket_path), 0, 0, {}, stop)

    assert calls == ["close"]


@pytest.mark.skipif(
    importlib.util.find_spec("modelexpress") is None, reason="modelexpress required"
)
def test_source_key_is_the_whole_identity():
    identity = mx.source_identity("ckpt-1")

    assert identity.model_name == "ckpt-1"
    assert identity.tensor_parallel_size == 0
    assert dict(identity.extra_parameters) == {"memory": "gms-v1"}
    assert mx.source_identity("ckpt-1") == identity
    assert mx.source_identity("ckpt-2") != identity


class _FakeAgent:
    def __init__(self, port: int) -> None:
        self.port = port
        self.shut_down = False

    def shutdown(self) -> None:
        self.shut_down = True


@pytest.mark.skipif(
    importlib.util.find_spec("modelexpress") is None or not HAS_TORCH,
    reason="modelexpress and torch required",
)
def test_mx_restore_retries_the_next_source_on_its_listen_port(monkeypatch):
    agents: list[_FakeAgent] = []

    def start_agent(_rank, _device, port):
        agents.append(_FakeAgent(port))
        return agents[-1]

    tried = []

    def load_as_target(_self, result, ctx, _worker, _source_id, worker_id):
        tried.append((worker_id, ctx.nixl_manager.port))
        if worker_id == "peer-0":
            raise StrategyFailed("peer-0 broke mid-transfer", mutated=True)
        return result

    monkeypatch.setattr(mx, "_start_nixl_manager", start_agent)
    monkeypatch.setattr(
        mx,
        "byte_tensors",
        lambda _extents, _device: {
            mx.allocation_tensor_name(0): torch.zeros(64, dtype=torch.uint8)
        },
    )
    monkeypatch.setattr(torch.cuda, "set_device", lambda _device: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: None)
    monkeypatch.setattr(client_factory, "create_metadata_client", lambda **_: None)
    monkeypatch.setattr(RdmaStrategy, "is_available", lambda _self, _ctx: True)
    monkeypatch.setattr(
        RdmaStrategy,
        "_find_source_instances",
        lambda _self, _ctx: [
            p2p_pb2.SourceInstanceRef(mx_source_id="src", worker_id=f"peer-{i}")
            for i in range(2)
        ],
    )
    monkeypatch.setattr(
        RdmaStrategy,
        "_fetch_worker_metadata",
        lambda *_args: p2p_pb2.WorkerMetadata(),
    )
    monkeypatch.setattr(RdmaStrategy, "_accelerator_compatible", lambda *_args: True)
    monkeypatch.setattr(RdmaStrategy, "_load_as_target", load_as_target)

    backend = mx.MXTransferBackend(
        config=GMSSnapshotConfig(
            device=0,
            max_workers=1,
            backend_config={
                "mx_rank": 2,
                "mx_source_key": "ckpt-1",
                "mx_listen_port": 25557,
            },
        )
    )
    session = backend.start_restore([FileTransferSource("a0", "", 0, 64)])
    session.restore({"a0": GMSTransferTarget("a0", 0x1000, 0, 64)})
    backend.close()

    assert tried == [("peer-0", 25557), ("peer-1", 25557)]
    assert [agent.port for agent in agents] == [25557, 25557]
    assert all(agent.shut_down for agent in agents)


@pytest.mark.skipif(
    importlib.util.find_spec("modelexpress") is None or not HAS_TORCH,
    reason="modelexpress and torch required",
)
def test_mx_restore_requires_the_peer_to_name_every_allocation(monkeypatch):
    # By default ModelExpress fills only the tensors both sides name. GMS must
    # ask it to reject a peer whose allocations differ.
    exact = []

    class _Agent(_FakeAgent):
        def add_remote_agent(self, _metadata) -> str:
            return "peer-agent"

        def remove_remote_agent(self, _name) -> None:
            pass

        def receive_from_source(self, *, require_exact_match, **_kwargs):
            exact.append(require_exact_match)
            return 0, 0, 0.0

    monkeypatch.setattr(mx, "_start_nixl_manager", lambda *_args: _Agent(25557))
    monkeypatch.setattr(mx, "byte_tensors", lambda *_args: {})
    monkeypatch.setattr(torch.cuda, "set_device", lambda _device: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_args: None)
    monkeypatch.setattr(client_factory, "create_metadata_client", lambda **_: None)
    monkeypatch.setattr(RdmaStrategy, "is_available", lambda _self, _ctx: True)
    monkeypatch.setattr(
        "modelexpress.load_strategy.rdma_strategy.register_tensors",
        lambda *_args: None,
    )
    monkeypatch.setattr(
        RdmaStrategy,
        "_find_source_instances",
        lambda _self, _ctx: [
            p2p_pb2.SourceInstanceRef(mx_source_id="src", worker_id="peer-0")
        ],
    )
    monkeypatch.setattr(
        RdmaStrategy, "_fetch_worker_metadata", lambda *_args: p2p_pb2.WorkerMetadata()
    )
    monkeypatch.setattr(RdmaStrategy, "_accelerator_compatible", lambda *_args: True)

    backend = mx.MXTransferBackend(
        config=GMSSnapshotConfig(
            device=0,
            max_workers=1,
            backend_config={
                "mx_rank": 0,
                "mx_source_key": "ckpt-1",
                "mx_listen_port": 25557,
            },
        )
    )
    session = backend.start_restore([FileTransferSource("a0", "", 0, 64)])
    session.restore({"a0": GMSTransferTarget("a0", 0x1000, 0, 64)})
    backend.close()

    assert exact == [True]
