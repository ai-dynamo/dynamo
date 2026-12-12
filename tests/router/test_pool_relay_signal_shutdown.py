# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Subprocess signal-shutdown integration tests for python3 -m dynamo.pool_relay."""

import json
import os
import signal
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from tests.utils.managed_process import ManagedProcess

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.integration,
    pytest.mark.router,
    pytest.mark.timeout(20),
]

_HTTP2_CLIENT_PREFACE = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n"
# Empty server SETTINGS frame + SETTINGS ACK so tonic/h2 completes the HTTP/2
# handshake and transmits the gRPC Publish request + Hello payload.
_HTTP2_SERVER_HANDSHAKE = (
    b"\x00\x00\x00\x04\x00\x00\x00\x00\x00" b"\x00\x00\x00\x04\x01\x00\x00\x00\x00"
)


def _pid_catches_signal(pid: int, sig: signal.Signals) -> bool | None:
    status_path = Path(f"/proc/{pid}/status")
    if not status_path.is_file():
        return None
    for line in status_path.read_text().splitlines():
        if line.startswith("SigCgt:"):
            mask = int(line.split()[1], 16)
            return bool(mask & (1 << (sig - 1)))
    return None


def _wait_for_path(path: Path, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_file():
            return True
        time.sleep(0.02)
    return path.is_file()


class _MockGlobalFrontendReceiver:
    """HTTP/2 peer that verifies the Relay sends a Publish Hello frame and closes."""

    def __init__(self, expected_markers: tuple[bytes, ...]) -> None:
        self._expected_markers = expected_markers
        self.stream_established = threading.Event()
        self.closed = threading.Event()
        self._stop = threading.Event()
        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._listener.bind(("127.0.0.1", 0))
        self._listener.listen(4)
        self._listener.settimeout(0.2)
        self._thread = threading.Thread(target=self._serve, daemon=True)

    @property
    def url(self) -> str:
        host, port = self._listener.getsockname()
        return f"http://{host}:{port}/"

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _addr = self._listener.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            with conn:
                conn.settimeout(0.2)
                received = bytearray()
                sent_handshake = False
                while not self._stop.is_set():
                    try:
                        chunk = conn.recv(4096)
                    except socket.timeout:
                        continue
                    except OSError:
                        break
                    if not chunk:
                        break
                    received.extend(chunk)
                    if not sent_handshake and _HTTP2_CLIENT_PREFACE in received:
                        try:
                            conn.sendall(_HTTP2_SERVER_HANDSHAKE)
                        except OSError:
                            break
                        sent_handshake = True
                    if (
                        sent_handshake
                        and not self.stream_established.is_set()
                        and all(marker in received for marker in self._expected_markers)
                    ):
                        self.stream_established.set()
                self.closed.set()
                return

    def __enter__(self) -> "_MockGlobalFrontendReceiver":
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        self._listener.close()
        self._thread.join(timeout=5)


class _MockGlobalDiscoveryServer:
    """Minimal local Global Discovery HTTP server for push-mode Relay startup."""

    def __init__(self, router_url: str) -> None:
        self.routers_polled = threading.Event()
        self._lock = threading.Lock()
        self.router_polls = 0
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802 -- BaseHTTPRequestHandler API
                if self.path == "/routers":
                    with outer._lock:
                        outer.router_polls += 1
                    outer.routers_polled.set()
                    body = json.dumps(
                        {
                            "routers": [{"replica": "gf-test", "url": router_url}],
                            "complete": True,
                        }
                    ).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802 -- BaseHTTPRequestHandler API
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                if self.path == "/pools":
                    body = json.dumps(
                        {"heartbeat_interval_s": 1, "lease_duration_s": 5}
                    ).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def log_message(self, _format: str, *_args: object) -> None:
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def __enter__(self) -> "_MockGlobalDiscoveryServer":
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


@pytest.mark.parametrize(
    "sig", [signal.SIGTERM, signal.SIGINT], ids=["sigterm", "sigint"]
)
def test_pool_relay_subprocess_exits_cleanly_on_signal(
    sig: signal.Signals, tmp_path: Path
) -> None:
    pytest.importorskip("dynamo._core", reason="requires the native Dynamo extension")

    env = os.environ.copy()
    env.update(
        {
            "DYN_DISCOVERY_BACKEND": "mem",
            "DYN_REQUEST_PLANE": "tcp",
            "DYN_EVENT_PLANE": "zmq",
            "DYN_SYSTEM_PORT": "-1",
            "PYTHONUNBUFFERED": "1",
        }
    )

    with (
        _MockGlobalFrontendReceiver(
            expected_markers=(b"test-sigterm", b"test-dgd")
        ) as global_frontend,
        _MockGlobalDiscoveryServer(global_frontend.url) as gds,
    ):
        cmd = [
            sys.executable,
            "-m",
            "dynamo.pool_relay",
            "--cluster-id",
            "test-sigterm",
            "--bind",
            "127.0.0.1:0",
            "--global-discovery-url",
            gds.url,
            "--routing-pool",
            "test-sigterm/dynamo/test-dgd",
            "--routing-pool-region",
            "us-east-1",
        ]
        with ManagedProcess(
            command=cmd,
            env=env,
            log_dir=str(tmp_path),
            display_name=f"pool_relay_{sig.name.lower()}",
            terminate_all_matching_process_names=False,
            timeout=15,
            health_check_funcs=[
                lambda remaining: gds.routers_polled.wait(timeout=min(remaining, 2.0)),
                lambda remaining: global_frontend.stream_established.wait(
                    timeout=min(remaining, 2.0)
                ),
            ],
        ) as managed:
            assert managed.proc is not None
            sigterm_caught = _pid_catches_signal(managed.proc.pid, signal.SIGTERM)
            if sigterm_caught is not None:
                assert sigterm_caught is True, (
                    "Pool Relay process does not catch SIGTERM "
                    "(PID 1 containers drop uncaught SIGTERM)"
                )

            assert (
                not global_frontend.closed.is_set()
            ), "Global Frontend push stream closed before shutdown signal"
            managed.proc.send_signal(sig)
            assert global_frontend.closed.wait(
                timeout=5
            ), "Global Frontend peer did not observe stream closure after shutdown signal"
            returncode = managed.proc.wait(timeout=10)

        output = managed.read_logs()

    assert (
        returncode == 0
    ), f"Expected exit code 0 on {sig.name}, got {returncode}:\n{output}"
    assert "Pool Relay started" in output, output
    assert f"Received {sig.name}" in output, output
    assert "Pool Relay host stopped during runtime shutdown" in output, output
    assert "Pool Relay stopped" in output, output


def test_pool_relay_subprocess_handles_sigterm_during_worker_import(
    tmp_path: Path,
) -> None:
    """Verify one SIGTERM arriving while loading native bindings exits 0 without starting."""
    pytest.importorskip("dynamo._core", reason="requires the native Dynamo extension")

    ready_path = tmp_path / "import_ready"
    release_path = tmp_path / "import_release"
    bootstrap = (
        "import importlib.abc, pathlib, runpy, sys, time\n"
        f"ready = pathlib.Path({str(ready_path)!r})\n"
        f"release = pathlib.Path({str(release_path)!r})\n"
        "class PauseOnNativeImport(importlib.abc.MetaPathFinder):\n"
        "    def __init__(self):\n"
        "        self.paused = False\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname == 'dynamo.llm' and not self.paused:\n"
        "            self.paused = True\n"
        "            ready.write_text('ready')\n"
        "            deadline = time.monotonic() + 10.0\n"
        "            while not release.is_file() and time.monotonic() < deadline:\n"
        "                time.sleep(0.01)\n"
        "        return None\n"
        "sys.meta_path.insert(0, PauseOnNativeImport())\n"
        "sys.argv = [\n"
        "    'dynamo.pool_relay', '--cluster-id', 'test-import-sigterm',\n"
        "    '--bind', '127.0.0.1:0', '--watch-all',\n"
        "]\n"
        "runpy.run_module('dynamo.pool_relay', run_name='__main__', alter_sys=True)\n"
    )

    env = os.environ.copy()
    env.update(
        {
            "DYN_DISCOVERY_BACKEND": "mem",
            "DYN_REQUEST_PLANE": "tcp",
            "DYN_EVENT_PLANE": "zmq",
            "DYN_SYSTEM_PORT": "-1",
            "PYTHONUNBUFFERED": "1",
        }
    )

    with ManagedProcess(
        command=[sys.executable, "-c", bootstrap],
        env=env,
        log_dir=str(tmp_path),
        display_name="pool_relay_import_sigterm",
        terminate_all_matching_process_names=False,
        timeout=15,
        health_check_funcs=[
            lambda remaining: _wait_for_path(ready_path, min(remaining, 2.0))
        ],
    ) as managed:
        assert managed.proc is not None
        sigterm_caught = _pid_catches_signal(managed.proc.pid, signal.SIGTERM)
        if sigterm_caught is not None:
            assert sigterm_caught is True, (
                "Pool Relay process does not catch SIGTERM before importing dynamo.llm "
                "(PID 1 containers drop uncaught SIGTERM during native module loading)"
            )
        managed.proc.send_signal(signal.SIGTERM)
        release_path.write_text("go")
        returncode = managed.proc.wait(timeout=10)

    output = managed.read_logs()
    assert (
        returncode == 0
    ), f"Expected exit code 0 after one SIGTERM during worker import, got {returncode}:\n{output}"
    assert "Received SIGTERM before Pool Relay startup; exiting" in output, output
    assert "Pool Relay started" not in output, output
