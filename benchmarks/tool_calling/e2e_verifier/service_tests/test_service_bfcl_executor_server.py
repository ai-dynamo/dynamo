# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import socket
import stat
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

import pytest

from benchmarks.tool_calling.e2e_verifier import bfcl_capture
from benchmarks.tool_calling.e2e_verifier import bfcl_executor_server as executor
from benchmarks.tool_calling.e2e_verifier.bfcl_executor_client import executor_session
from benchmarks.tool_calling.e2e_verifier.bfcl_executor_server import phase_command

pytestmark = [
    pytest.mark.integration,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.timeout(30),
]


@pytest.fixture
def running_server(tmp_path, monkeypatch):
    artifacts = tmp_path / "artifacts"
    results = tmp_path / "results"
    artifacts.mkdir()
    results.mkdir()
    selection = tmp_path / "selection.json"
    selection.write_text("{}")

    def command(config, paths, phase, preflight):
        code = (
            "from pathlib import Path; "
            f"Path({str(paths.results_dir / (phase + '.json'))!r}).write_text('{phase}'); "
            f"print({phase!r}, flush=True)"
        )
        return (sys.executable, "-c", code)

    monkeypatch.setattr(executor, "phase_command", command)
    # Short, unique AF_UNIX paths avoid the platform's 108-byte path limit.
    with tempfile.TemporaryDirectory(prefix="bfcl-socket-") as socket_dir:
        paths = executor.ExecutorPaths(
            Path(socket_dir) / "executor.sock", artifacts, results, selection
        )
        with executor.ExecutorServer(paths) as server:
            thread = threading.Thread(
                target=server.serve_forever, kwargs={"poll_interval": 0.02}
            )
            thread.start()
            try:
                yield server
            finally:
                server.stopping.set()
                server.shutdown()
                thread.join(timeout=5)
                assert not thread.is_alive()


@contextmanager
def connect(server):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(5)
        connection.connect(str(server.paths.socket_path))
        with connection.makefile("rb") as stream:
            yield connection, stream


def exchange(connection, stream, request):
    connection.sendall(json.dumps(request).encode() + b"\n")
    return json.loads(stream.readline(65538))


@pytest.fixture
def open_request(running_server):
    with socket.socket() as endpoint:
        endpoint.bind(("127.0.0.1", 0))
        port = endpoint.getsockname()[1]
    return {
        "op": "open",
        "protocol": 1,
        "image": executor.EVALUATOR_IMAGE,
        "preflight_sha256": running_server.preflight_hash,
        "capture_sha256": running_server.capture_hash,
        "output_dir": str(
            running_server.paths.artifact_root / "jobs" / "owned-job" / "bfcl"
        ),
        "cases": {"simple": ["simple_0", "simple_1"]},
        "model": "test-model",
        "base_url": f"http://127.0.0.1:{port}/v1",
        "native_calling": True,
        "parallelism": 2,
        "timeout_seconds": 10,
    }


def test_exclusive_session_keeps_health_responsive_and_copies_each_phase(
    running_server, open_request
):
    server = running_server
    assert stat.S_IMODE(server.paths.socket_path.stat().st_mode) == 0o660
    with connect(server) as (connection, stream):
        assert exchange(connection, stream, open_request) == {"ok": True, "protocol": 1}
        executor.check_ready(server.paths.socket_path)
        with connect(server) as (other, other_stream):
            assert exchange(other, other_stream, open_request) == {
                "ok": False,
                "error": "evaluator busy",
            }
        for index, phase in enumerate(executor.PHASES):
            assert exchange(connection, stream, {"op": "run", "phase": phase}) == {
                "ok": True,
                "phase": phase,
                "returncode": 0,
            }
            output = Path(open_request["output_dir"])
            assert (output / f"{phase}.json").read_text() == phase
            assert (output / f"command-{index:02d}.log").read_text().strip() == phase
        assert exchange(connection, stream, {"op": "close"}) == {"ok": True}
    assert json.loads(server.paths.selection_path.read_text()) == open_request["cases"]


@pytest.mark.parametrize("phases", [executor.PHASES, ("preflight", "generate")])
def test_actual_client_roundtrip_and_early_result_validation_exit(
    running_server, open_request, phases
):
    with executor_session(
        str(running_server.paths.socket_path), open_request
    ) as client:
        for phase in phases:
            assert client.run_phase(phase).returncode == 0
    assert running_server.session_lock.acquire(timeout=2)
    running_server.session_lock.release()


def test_generation_entrypoint_uses_packaged_capture_and_configured_results(
    running_server, open_request, monkeypatch
):
    config = executor.validate_open(
        open_request,
        running_server.paths,
        executor.EVALUATOR_IMAGE,
        (running_server.preflight_hash, running_server.capture_hash),
    )
    command = phase_command(config, running_server.paths, "generate", "unused")
    observed = []

    class BaseHandler:
        def inference(self):
            return None

    class Session:
        def send(self):
            return None

    modules = {
        "bfcl.__main__": {"cli": lambda: observed.append(list(sys.argv))},
        "bfcl.model_handler.base_handler": {"BaseHandler": BaseHandler},
        "requests": {"Session": Session},
    }
    for name, attributes in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(sys.modules, "bfcl_capture", bfcl_capture)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "argv", ["-c", *command[3:]])
    exec(command[2], {})
    assert observed[0][1] == "generate"
    assert observed[0][observed[0].index("--result-dir") + 1] == str(
        running_server.paths.results_dir
    )
    assert (running_server.paths.results_dir / "bfcl-http-trace.jsonl").is_file()
    assert (running_server.paths.results_dir / "bfcl-http-failures.jsonl").is_file()


@pytest.mark.parametrize(
    "field,value",
    [
        ("image", "untrusted-image"),
        ("capture_sha256", "0" * 64),
        ("protocol", True),
        ("base_url", "https://example.invalid/v1"),
        ("base_url", "http://127.0.0.1/v1"),
        ("base_url", "http://user@127.0.0.1/v1"),
        ("model", "--arbitrary-option"),
        ("model", "organization/../../escape"),
        ("parallelism", True),
        ("timeout_seconds", float("inf")),
        ("cases", {"simple": ["simple_0", "simple_0"]}),
        ("cases", {"multi_turn_exec": ["multi_turn_exec_0"]}),
        ("argv", ["touch", "untrusted"]),
    ],
)
def test_invalid_capabilities_or_parameters_do_not_reset_scratch(
    running_server, open_request, field, value
):
    sentinel = running_server.paths.results_dir / "untouched"
    sentinel.write_text("existing")
    with connect(running_server) as (connection, stream):
        assert (
            exchange(connection, stream, {**open_request, field: value})["ok"] is False
        )
    assert sentinel.read_text() == "existing"
    assert running_server.paths.selection_path.read_text() == "{}"


def test_output_escape_and_symlink_are_rejected(running_server, open_request, tmp_path):
    root = running_server.paths.artifact_root
    (root / "jobs").mkdir()
    (root / "jobs" / "linked-job").symlink_to(tmp_path, target_is_directory=True)
    for output in [
        root / "jobs" / ".." / "escape",
        root / "jobs" / "linked-job" / "bfcl",
        tmp_path,
    ]:
        with connect(running_server) as (connection, stream):
            assert (
                exchange(
                    connection, stream, {**open_request, "output_dir": str(output)}
                )["ok"]
                is False
            )


@pytest.mark.parametrize(
    "relative",
    [
        "result/model/BFCL_v3_simple_result.json",
        "score/model/BFCL_v3_simple_score.json",
        "unexpected/BFCL_v3_simple_score.json",
        "command-01.log",
        "bfcl-http-trace.jsonl",
        "suite-result.json",
    ],
)
def test_prior_evaluator_evidence_is_preserved_and_rejected(
    running_server, open_request, relative
):
    old = Path(open_request["output_dir"]) / relative
    old.parent.mkdir(parents=True)
    old.write_text("old result must never qualify a new execution")
    sentinel = running_server.paths.results_dir / "preserved-scratch"
    sentinel.write_text("previous scratch")
    with connect(running_server) as (connection, stream):
        reply = exchange(connection, stream, open_request)
        assert reply["ok"] is False
        assert "fresh output directory" in reply["error"]
    assert old.read_text() == "old result must never qualify a new execution"
    assert sentinel.read_text() == "previous scratch"


def test_phase_order_and_early_close(running_server, open_request):
    with connect(running_server) as (connection, stream):
        assert exchange(connection, stream, open_request)["ok"] is True
        assert (
            exchange(connection, stream, {"op": "run", "phase": "evaluate"})["ok"]
            is False
        )
    with connect(running_server) as (connection, stream):
        assert exchange(connection, stream, open_request)["ok"] is True
        assert exchange(connection, stream, {"op": "close"}) == {"ok": True}


def test_nonzero_phase_retains_diagnostics_and_accepts_close(
    running_server, open_request, monkeypatch
):
    monkeypatch.setattr(
        executor,
        "phase_command",
        lambda *_: (sys.executable, "-c", "print('failed'); raise SystemExit(7)"),
    )
    with connect(running_server) as (connection, stream):
        assert exchange(connection, stream, open_request)["ok"] is True
        assert (
            exchange(connection, stream, {"op": "run", "phase": "preflight"})[
                "returncode"
            ]
            == 7
        )
        assert exchange(connection, stream, {"op": "close"}) == {"ok": True}
    assert (
        Path(open_request["output_dir"]) / "command-00.log"
    ).read_text().strip() == "failed"


def test_publication_does_not_write_through_existing_hard_link(
    running_server, open_request, tmp_path
):
    output = Path(open_request["output_dir"])
    output.mkdir(parents=True)
    original = tmp_path / "preserved"
    original.write_text("original")
    (output / "preflight.json").hardlink_to(original)
    with executor_session(
        str(running_server.paths.socket_path), open_request
    ) as client:
        assert client.run_phase("preflight").returncode == 0
    assert original.read_text() == "original"
    assert (output / "preflight.json").read_text() == "preflight"


def test_unsafe_raw_output_still_preserves_phase_log(
    running_server, open_request, monkeypatch
):
    paths = running_server.paths
    code = (
        "from pathlib import Path; "
        f"Path({str(paths.results_dir / 'unsafe-link')!r}).symlink_to('/etc/passwd'); "
        "print('phase diagnostics', flush=True)"
    )
    monkeypatch.setattr(
        executor, "phase_command", lambda *_: (sys.executable, "-c", code)
    )
    with connect(running_server) as (connection, stream):
        assert exchange(connection, stream, open_request)["ok"] is True
        assert (
            exchange(connection, stream, {"op": "run", "phase": "preflight"})["ok"]
            is False
        )
    output = Path(open_request["output_dir"])
    assert (output / "command-00.log").read_text().strip() == "phase diagnostics"
    assert not (output / "unsafe-link").exists()


def test_oversized_log_is_bounded_but_retained(
    running_server, open_request, monkeypatch
):
    monkeypatch.setattr(executor, "MAX_LOG_BYTES", 64)
    monkeypatch.setattr(
        executor, "phase_command", lambda *_: (sys.executable, "-c", "print('x'*1000)")
    )
    with connect(running_server) as (connection, stream):
        assert exchange(connection, stream, open_request)["ok"] is True
        assert (
            exchange(connection, stream, {"op": "run", "phase": "preflight"})["ok"]
            is False
        )
    assert (Path(open_request["output_dir"]) / "command-00.log").stat().st_size == 64


def wait_for_file(path):
    deadline = time.monotonic() + 5
    while not path.exists():
        if time.monotonic() >= deadline:
            pytest.fail("owned subprocess did not start")
        threading.Event().wait(0.01)


@pytest.mark.parametrize("cancel", ["disconnect", "timeout", "shutdown"])
def test_process_group_stops_before_session_unlock(
    running_server, open_request, monkeypatch, cancel
):
    paths = running_server.paths
    marker = paths.results_dir / "pids.json"
    code = (
        "import json,os,subprocess,sys,time; from pathlib import Path; "
        "child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)']); "
        f"Path({str(marker)!r}).write_text(json.dumps([os.getpid(),child.pid])); "
        "print('owned process started',flush=True); time.sleep(60)"
    )
    monkeypatch.setattr(
        executor, "phase_command", lambda *_: (sys.executable, "-c", code)
    )
    if cancel == "timeout":
        open_request["timeout_seconds"] = 0.25
    with connect(running_server) as (connection, stream):
        assert exchange(connection, stream, open_request)["ok"] is True
        connection.sendall(b'{"op":"run","phase":"preflight"}\n')
        wait_for_file(marker)
        parent_pid, child_pid = json.loads(marker.read_text())
        if cancel == "disconnect":
            connection.shutdown(socket.SHUT_RDWR)
        elif cancel == "shutdown":
            running_server.stopping.set()
        else:
            assert json.loads(stream.readline())["ok"] is False
        assert running_server.session_lock.acquire(timeout=5)
        running_server.session_lock.release()
        assert not Path(f"/proc/{parent_pid}").exists()
        descendant = Path(f"/proc/{child_pid}/stat")
        # Non-PID1 pytest cannot reap grandchildren adopted by the container init.
        assert not descendant.exists() or descendant.read_text().split()[2] == "Z"
    output = Path(open_request["output_dir"])
    assert "owned process started" in (output / "command-00.log").read_text()
    assert json.loads((output / "pids.json").read_text()) == [parent_pid, child_pid]


def test_idle_session_deadline_releases_lock(running_server, open_request):
    with connect(running_server) as (connection, stream):
        assert (
            exchange(connection, stream, {**open_request, "timeout_seconds": 0.1})["ok"]
            is True
        )
        assert json.loads(stream.readline())["ok"] is False
    assert running_server.session_lock.acquire(timeout=2)
    running_server.session_lock.release()


def test_oversized_message_is_rejected(running_server):
    with connect(running_server) as (connection, stream):
        connection.sendall(b"x" * (executor.MAX_MESSAGE_BYTES + 1))
        assert json.loads(stream.readline())["ok"] is False
