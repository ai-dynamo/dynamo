# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import functools
import importlib
import logging
import os
import pathlib
import subprocess
import sys
import threading
import time
import types
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from _deps import HAS_GMS, HAS_TORCH

if not HAS_GMS:
    pytest.skip(
        "gpu_memory_service package is not available in this test image",
        allow_module_level=True,
    )

if not HAS_TORCH:
    pytest.skip("PyTorch is required", allow_module_level=True)

import gpu_memory_service.snapshot.backends.mx as mx_module  # noqa: E402
import torch  # noqa: E402
from gpu_memory_service.v1 import refill  # noqa: E402

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.none,
]


def test_config_from_environment(monkeypatch):
    monkeypatch.delenv(refill.SOURCE_KEY_ENV, raising=False)
    assert refill.RefillConfig.from_environment() is None
    monkeypatch.setenv(refill.SOURCE_KEY_ENV, "glm@rev/tp2")
    monkeypatch.setenv(refill.WAIT_ENV, "300")
    assert refill.RefillConfig.from_environment() == refill.RefillConfig(
        "glm@rev/tp2", 300.0, 25555
    )


def test_position_checksum_sees_misplaced_and_swapped_data(monkeypatch):
    monkeypatch.setattr(refill, "_CHECKSUM_CHUNK_WORDS", 3)
    data = torch.arange(37, dtype=torch.uint8)
    chunks_moved = torch.cat([data[16:32], data[:16], data[32:]])
    words_swapped = data.clone()
    words_swapped[0:4], words_swapped[4:8] = data[4:8], data[0:4]
    tail_changed = data.clone()
    tail_changed[-1] += 1
    sums = {
        int(refill.position_checksum(d))
        for d in (data, chunks_moved, words_swapped, tail_changed)
    }
    assert len(sums) == 4
    assert int(refill.position_checksum(data.clone())) == int(
        refill.position_checksum(data)
    )


def test_verify_regions_names_the_spans_that_differ():
    spans = {1: (4, "model.a"), 2: (4, "model.b")}
    refill.verify_regions(spans, {1: 10, 2: 20}, {1: 10, 2: 20})
    with pytest.raises(RuntimeError, match="1 of 2 refilled .*: model.b at 0x2$"):
        refill.verify_regions(spans, {1: 10, 2: 20}, {1: 10, 2: 21})
    with pytest.raises(RuntimeError, match="regions changed"):
        refill.verify_regions(spans, {1: 10, 2: 20}, {1: 10})


class _Backend:
    """Fails with each queued error in turn, then fills."""

    errors: list[Exception] = []
    restores: list[dict] = []
    configs: list = []

    def __init__(self, *, config):
        self.config = config
        self.configs.append(config)

    def start_restore(self, sources):
        session = Mock()

        def restore(targets):
            if self.errors:
                raise self.errors.pop(0)
            self.restores.append(targets)

        session.restore.side_effect = restore
        return session

    def close(self):
        pass


@pytest.fixture
def backend(monkeypatch):
    _Backend.errors, _Backend.restores, _Backend.configs = [], [], []
    monkeypatch.setattr(mx_module, "MXTransferBackend", _Backend)
    monkeypatch.setattr(refill, "gms_device", lambda cuda_device: 3)
    monkeypatch.setattr(refill, "_POLL_S", 0.0)
    return _Backend


_MAPPINGS = (SimpleNamespace(allocation_id="a", base=0x1000, aligned_size=4096),)


def test_fill_waits_for_a_peer(backend):
    backend.errors = [
        mx_module.NoSourceError("No RDMA source available"),
        mx_module.NoSourceError("No RDMA source succeeded"),
    ]
    refill.fill_from_peer(_MAPPINGS, 0, refill.RefillConfig("k", 5.0, 25555))
    [targets] = backend.restores
    assert targets["a"].va == 0x1000 and targets["a"].byte_count == 4096


def test_fill_requests_its_engine_rank_not_its_gpu_index(backend, monkeypatch):
    """A restore that backs rank 2 with the GPU at index 3 still asks for shard 2,
    on that GPU's listen port."""
    monkeypatch.setattr(refill, "engine_rank", lambda: 2)
    refill.fill_from_peer(_MAPPINGS, 0, refill.RefillConfig("k", 5.0, 25555))
    [config] = backend.configs
    assert config.backend_config["mx_rank"] == 2
    assert config.backend_config["mx_listen_port"] == 25555 + 3


def test_engine_rank_is_the_process_group_rank(monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    assert refill.engine_rank() == 0
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 5)
    assert refill.engine_rank() == 5


def test_fill_gives_up_without_a_peer(backend):
    backend.errors = [mx_module.NoSourceError("No RDMA source available")] * 1000
    with pytest.raises(refill.NoPeerError, match="no peer served k within 0.0 s"):
        refill.fill_from_peer(_MAPPINGS, 0, refill.RefillConfig("k", 0.0, 25555))


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("transfer failed"),
        mx_module.P2PUnavailableError("ModelExpress RDMA P2P is unavailable"),
    ],
    ids=["failed-transfer", "p2p-unavailable"],
)
def test_fill_does_not_retry(backend, error):
    backend.errors = [error, mx_module.NoSourceError("not reached")]
    with pytest.raises(type(error), match=str(error)):
        refill.fill_from_peer(_MAPPINGS, 0, refill.RefillConfig("k", 60.0, 25555))
    assert backend.restores == []
    assert len(backend.errors) == 1


def test_restore_without_p2p_raises_p2p_unavailable(monkeypatch):
    """A worker where ModelExpress cannot transfer fails instead of waiting."""

    class _Unavailable:
        def is_available(self, ctx):
            return False

    modules = {
        "modelexpress": SimpleNamespace(),
        "modelexpress.adapter": SimpleNamespace(StrategyFailed=RuntimeError),
        "modelexpress.load_strategy": SimpleNamespace(),
        "modelexpress.load_strategy.context": SimpleNamespace(LoadResult=Mock()),
        "modelexpress.load_strategy.rdma_strategy": SimpleNamespace(
            RdmaStrategy=_Unavailable
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(mx_module, "byte_tensors", lambda extents, device: {})
    manager = Mock()
    monkeypatch.setattr(
        mx_module,
        "mx_load_context",
        lambda *args, **kwargs: SimpleNamespace(nixl_manager=manager),
    )
    config = SimpleNamespace(
        device=0, backend_config={"mx_rank": 0, "mx_listen_port": 25555}
    )
    session = mx_module.MXTransferSession(config, [], manager=Mock())
    with pytest.raises(mx_module.P2PUnavailableError):
        session._fill({}, manager)


def _fake_gpu(monkeypatch, tmp_path, uuid: str, index: int) -> dict:
    """Make the rank's GPU report ``uuid`` at GMS index ``index``, behind the
    real UUID cache; returns the mutable values, so a test can move the rank to
    another GPU."""
    gpu = {"uuid": uuid, "index": index}
    monkeypatch.setenv("GMS_SOCKET_DIR", str(tmp_path))
    monkeypatch.setattr(
        refill.device_identity,
        "get_device_uuid",
        functools.cache(lambda cuda_device: gpu["uuid"]),
    )
    monkeypatch.setattr(
        refill.device_identity,
        "node_gpus",
        lambda: [
            refill.device_identity.Gpu(
                f"{i:02x}", i, gpu["uuid"] if i == gpu["index"] else f"GPU-{i}"
            )
            for i in range(8)
        ],
    )
    return gpu


def test_server_start_fails_when_it_exits(monkeypatch, tmp_path):
    _fake_gpu(monkeypatch, tmp_path, "GPU-x", 0)
    server = refill.OwnedServer(0)
    _, sockets = server._resolve()
    monkeypatch.setattr(
        server, "_resolve", lambda: (["this_module_does_not_exist"], sockets)
    )
    with pytest.raises(RuntimeError, match="exited with 1 at start"):
        server.start(timeout_s=30.0)


@pytest.mark.parametrize(
    ("child", "argv_tail"),
    [
        ("server", ["--gpu-uuid", "GPU-restore"]),
        ("donor", ["--source-key", "k", "--rank", "0"]),
    ],
)
def test_children_start_on_the_gpu_a_restore_moved_the_rank_to(
    monkeypatch, tmp_path, child, argv_tail
):
    """A server or donor started again after a Snapshot restore onto another GPU
    runs on that GPU, not on the capture GPU its first start cached."""
    gpu = _fake_gpu(monkeypatch, tmp_path, "GPU-capture", 0)
    server = refill.OwnedServer(0)
    donor = refill.Donor(0, refill.RefillConfig("k", 0.0, 25555))
    started = []

    def bind_sockets(self):
        started.append(self._module_argv)
        for path in server._sockets:
            pathlib.Path(path).touch()

    monkeypatch.setattr(refill._Child, "start", bind_sockets)
    monkeypatch.setattr(refill._Child, "exited", lambda self: None)
    start = {"server": lambda: server.start(timeout_s=1.0), "donor": donor.start}
    start[child]()
    gpu.update(uuid="GPU-restore", index=5)
    start[child]()
    assert [argv[1:3] for argv in started] == [["--device", "0"], ["--device", "5"]]
    assert started[1][3:] == argv_tail


def test_children_refuse_a_second_start_while_running(monkeypatch, tmp_path):
    """A start while the child still runs fails instead of orphaning it."""
    _fake_gpu(monkeypatch, tmp_path, "GPU-x", 0)
    server = refill.OwnedServer(0)
    donor = refill.Donor(0, refill.RefillConfig("k", 0.0, 25555))

    def bind_sockets(self):
        for path in server._sockets:
            pathlib.Path(path).touch()

    monkeypatch.setattr(refill._Child, "start", bind_sockets)
    monkeypatch.setattr(refill._Child, "running", property(lambda self: True))
    monkeypatch.setattr(refill._Child, "exited", lambda self: None)
    server.start(timeout_s=1.0)
    donor.start()
    with pytest.raises(RuntimeError, match="server is already running"):
        server.start(timeout_s=1.0)
    with pytest.raises(RuntimeError, match="donor is already running"):
        donor.start()


class _Parsed(Exception):
    """Stops a child's main once its command line has parsed."""


@pytest.mark.parametrize(
    "command",
    [
        lambda: refill.OwnedServer(0)._resolve()[0],
        lambda: refill.Donor(0, refill.RefillConfig("k", 0.0, 25555))._argv(),
    ],
    ids=["server", "donor"],
)
def test_child_command_line_parses(monkeypatch, tmp_path, command):
    """Each child's argv is one the module it runs accepts."""
    _fake_gpu(monkeypatch, tmp_path, "GPU-x", 3)
    parse_args = argparse.ArgumentParser.parse_args

    def parse_then_stop(parser, *args, **kwargs):
        raise _Parsed(parse_args(parser, *args, **kwargs))

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", parse_then_stop)
    module, *argv = command()
    with pytest.raises(_Parsed) as parsed:
        importlib.import_module(module).main(argv)
    assert parsed.value.args[0].device == 3


def test_donor_serves_its_engine_rank_not_its_gpu_index(monkeypatch, tmp_path):
    """A donor on the GPU at index 3 that holds rank 6's shard serves rank 6."""
    _fake_gpu(monkeypatch, tmp_path, "GPU-x", 3)
    monkeypatch.setattr(refill, "engine_rank", lambda: 6)
    parse_args = argparse.ArgumentParser.parse_args

    def parse_then_stop(parser, *args, **kwargs):
        raise _Parsed(parse_args(parser, *args, **kwargs))

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", parse_then_stop)
    module, *argv = refill.Donor(0, refill.RefillConfig("k", 0.0, 25555))._argv()
    with pytest.raises(_Parsed) as parsed:
        importlib.import_module(module).main(argv)
    assert (parsed.value.args[0].device, parsed.value.args[0].rank) == (3, 6)


def test_donor_answers_on_its_rank_port_not_its_device_port(monkeypatch):
    """A donor on device 3 holding rank 6 serves rank 6 where peers dial it:
    MX_WORKER_GRPC_PORT + 6, while its tensors stay on device 3."""
    from gpu_memory_service.v1.snapshot import mx_source

    published = {}

    def publish(mx_client, manager, tensors, worker_rank, device_id, *args, **kw):
        # As ModelExpress's publish_metadata_and_ready binds its server.
        published.update(
            rank=worker_rank,
            device=device_id,
            port=int(os.environ["MX_WORKER_GRPC_PORT"]) + device_id,
        )

    # ModelExpress's modules as serve imports them; envs reads the environment
    # at each access, as ModelExpress's own does.
    envs = types.ModuleType("modelexpress.envs")
    envs.__getattr__ = lambda name: int(os.environ[name])
    stubs = {
        "modelexpress": types.ModuleType("modelexpress"),
        "modelexpress.envs": envs,
        "modelexpress.load_strategy": types.ModuleType("modelexpress.load_strategy"),
        "modelexpress.load_strategy.base": SimpleNamespace(
            register_tensors=lambda *args, **kw: None,
            unpublish_metadata=lambda ctx: None,
        ),
        "modelexpress.metadata": types.ModuleType("modelexpress.metadata"),
        "modelexpress.metadata.publish": SimpleNamespace(
            publish_metadata_and_ready=publish
        ),
    }
    stubs["modelexpress"].envs = envs
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)

    vmm = SimpleNamespace(
        ensure_initialized=lambda: None,
        runtime_set_device=lambda device: None,
        get_allocation_granularity=lambda device: 4096,
    )
    record = SimpleNamespace(aligned_size=4096)
    monkeypatch.setenv("MX_WORKER_GRPC_PORT", "6555")
    monkeypatch.setattr(mx_source, "get_vmm", lambda: vmm)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(mx_source, "_GMSClientSession", lambda *args: Mock())
    monkeypatch.setattr(mx_source, "_verify_session_device", lambda *args: None)
    monkeypatch.setattr(mx_source, "_list_allocations", lambda session: [record])
    monkeypatch.setattr(
        mx_source, "_map_export", lambda *args: (SimpleNamespace(base=0x1000),)
    )
    monkeypatch.setattr(mx_source, "_release_mapping", lambda *args: None)
    monkeypatch.setattr(mx_source, "byte_tensors", lambda extents, device: {})
    monkeypatch.setattr(
        mx_source,
        "mx_load_context",
        lambda config, rank, device, tensors: SimpleNamespace(
            nixl_manager=Mock(),
            worker_rank=rank,
            device_id=device,
            tensors=tensors,
            mx_client=Mock(),
            identity=Mock(),
            worker_id="w",
            accelerator_backend=SimpleNamespace(name="cuda"),
        ),
    )
    stop = threading.Event()
    stop.set()

    mx_source.serve("unused.sock", 3, 6, {"mx_source_key": "k"}, stop)

    assert published == {"rank": 6, "device": 3, "port": 6555 + 6}


def test_donor_main_serves_the_given_rank(monkeypatch):
    """`--device 3 --rank 6` serves rank 6 from GMS device 3's GPU."""
    from gpu_memory_service.v1.snapshot import mx_source

    served = []
    monkeypatch.setattr(mx_source, "init_vmm", lambda kind: None)
    monkeypatch.setattr(mx_source.signal, "signal", lambda *args: None)
    monkeypatch.setattr(mx_source.device_identity, "gpu_uuid", lambda d: f"GPU-{d}")
    monkeypatch.setattr(
        mx_source.device_identity, "get_socket_path", lambda uuid, kind: "s.sock"
    )
    monkeypatch.setattr(mx_source.device_identity, "cuda_ordinal", lambda uuid: 1)
    monkeypatch.setattr(
        mx_source, "serve", lambda path, device, rank, *args: served.append(rank)
    )
    mx_source.main(["--device", "3", "--rank", "6", "--source-key", "k"])
    mx_source.main(["--device", "3", "--source-key", "k"])
    assert served == [6, 3]


def test_donor_refuses_a_rank_without_a_device():
    from gpu_memory_service.v1.snapshot import mx_source

    with pytest.raises(SystemExit):
        mx_source.main(["--source-key", "k", "--rank", "1"])


@pytest.fixture
def sleeper(monkeypatch, tmp_path):
    """A module that ignores SIGTERM and sleeps, importable by children."""
    (tmp_path / "gms_test_sleeper.py").write_text(
        "import signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "print('ready', flush=True)\n"
        "time.sleep(60)\n"
    )
    # Keep the parent's path, which may be how gpu_memory_service is found.
    path = [str(tmp_path), *filter(None, [os.environ.get("PYTHONPATH")])]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(path))
    return "gms_test_sleeper"


def test_child_is_killed_when_it_ignores_sigterm(monkeypatch, sleeper):
    monkeypatch.setattr(refill, "_STOP_TIMEOUT_S", 0.2)
    child = refill._Child([sleeper])
    child.start()
    # Let it install the handler, so the stop has to kill it.
    time.sleep(1.0)
    child.stop()
    assert not child.running


def test_donor_that_dies_unstopped_is_reported(monkeypatch, caplog, sleeper):
    """A donor that exits by itself is logged at error level; one that stop()
    ends, even while its watcher waits on it, is not."""
    monkeypatch.setattr(refill, "_STOP_TIMEOUT_S", 0.2)
    donor = refill.Donor(0, refill.RefillConfig("k", 0.0, 25555))
    monkeypatch.setattr(donor, "_argv", lambda: ["this_module_does_not_exist"])
    donor.start()
    donor._watcher.join(30.0)
    monkeypatch.setattr(donor, "_argv", lambda: [sleeper])
    donor.start()
    time.sleep(1.0)
    donor.stop()
    assert [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.ERROR
    ] == ["GMS V1 donor for k exited with 1; peers find no weight source on this rank"]


def test_donor_stops_after_a_failed_start(monkeypatch):
    """stop() after a start that raised, as a later suspend does, raises nothing."""
    donor = refill.Donor(0, refill.RefillConfig("k", 0.0, 25555))
    monkeypatch.setattr(donor, "_argv", lambda: ["m"])
    monkeypatch.setattr(refill._Child, "start", Mock(side_effect=RuntimeError("no")))
    with pytest.raises(RuntimeError, match="no"):
        donor.start()
    donor.stop()


def test_child_dies_with_its_parent(sleeper):
    """A rank killed without stop() must not leave its GMS children behind."""
    with subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import time\n"
            "from gpu_memory_service.v1 import refill\n"
            f"child = refill._Child([{sleeper!r}])\n"
            "child.start()\n"
            "print(child._process.pid, flush=True)\n"
            "time.sleep(60)\n",
        ],
        stdout=subprocess.PIPE,
        text=True,
    ) as parent:
        child_pid = int(parent.stdout.readline())
        time.sleep(1.0)
        parent.kill()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and _alive(child_pid):
        time.sleep(0.1)
    assert not _alive(child_pid)


def _alive(pid):
    try:
        state = (
            pathlib.Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        )
    except FileNotFoundError:
        return False
    return state != "Z"


def test_child_is_refused_off_the_main_thread(sleeper):
    """Its parent-death signal would fire when the starting thread ends."""
    errors = []

    def start():
        try:
            refill._Child([sleeper]).start()
        except RuntimeError as error:
            errors.append(error)

    thread = threading.Thread(target=start)
    thread.start()
    thread.join()
    assert "main thread" in str(errors[0])
