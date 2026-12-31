# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run only the pinned BFCL phases over a private, persistent Unix session."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import logging
import math
import os
import re
import select
import shutil
import signal
import socket
import socketserver
import stat
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

LOGGER = logging.getLogger(__name__)
PROTOCOL_VERSION = 1
EVALUATOR_IMAGE = (
    "nvcr.io/nvidia/eval-factory/bfcl:26.03@sha256:"
    "fc6b5f22698b75b759dc29715663d3006b7180847330e06b15ee080346462c03"
)
PHASES = ("preflight", "generate", "evaluate")
SAFE_CATEGORIES = frozenset(
    {
        "simple",
        "multiple",
        "parallel",
        "parallel_multiple",
        "irrelevance",
        "multi_turn_base",
        "multi_turn_miss_func",
        "multi_turn_miss_param",
    }
)
MAX_MESSAGE_BYTES = 65536
MAX_OUTPUT_BYTES = 1024**3
MAX_OUTPUT_FILES = 10000
MAX_LOG_BYTES = 64 * 1024**2
OPEN_TIMEOUT_SECONDS = 5
CAPTURE_ENTRYPOINT = """
import sys
from pathlib import Path

from bfcl.__main__ import cli
from bfcl.model_handler.base_handler import BaseHandler
from requests import Session

source_dir, output_dir = sys.argv[1:3]
del sys.argv[1:3]
sys.path.insert(0, source_dir)
from bfcl_capture import capture_http

with capture_http(BaseHandler, Session, Path(output_dir)):
    cli()
""".strip()


@dataclass(frozen=True)
class ExecutorPaths:
    socket_path: Path = Path("/bfcl-executor/executor.sock")
    artifact_root: Path = Path("/data/artifacts")
    results_dir: Path = Path("/results")
    selection_path: Path = Path(
        "/opt/venv/lib/python3.12/site-packages/test_case_ids_to_generate.json"
    )
    source_dir: Path = Path(__file__).resolve().parent


@dataclass(frozen=True)
class SessionConfig:
    output_dir: Path
    cases: dict[str, list[str]]
    model: str
    base_url: str
    native_calling: bool
    parallelism: int
    timeout_seconds: float


def packaged_scripts(source_dir: Path) -> tuple[str, str, str]:
    """Read the literal preflight without importing the verifier's dependencies."""
    tree = ast.parse((source_dir / "cli.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "BFCL_PREFLIGHT_SCRIPT"
            for target in node.targets
        ):
            value = node.value
            # The verifier deliberately strips its fixed multiline script.
            if (
                isinstance(value, ast.Call)
                and isinstance(value.func, ast.Attribute)
                and value.func.attr == "strip"
                and not value.args
                and not value.keywords
            ):
                preflight = ast.literal_eval(value.func.value).strip()
            else:
                preflight = ast.literal_eval(value)
            if not isinstance(preflight, str):
                raise ValueError("BFCL preflight must be a literal string")
            capture = (source_dir / "bfcl_capture.py").read_bytes()
            return (
                preflight,
                hashlib.sha256(preflight.encode("utf-8")).hexdigest(),
                hashlib.sha256(capture).hexdigest(),
            )
    raise ValueError("packaged verifier has no BFCL preflight")


def _output_directory(raw: Any, artifact_root: Path, *, create: bool) -> Path:
    if not isinstance(raw, str) or len(raw) > 4096:
        raise ValueError("output_dir must be an absolute job artifact directory")
    candidate = Path(raw)
    root = artifact_root.absolute()
    if not candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError("output_dir must be an absolute job artifact directory")
    try:
        parts = candidate.relative_to(root).parts
    except ValueError as exc:
        raise ValueError("output_dir is outside job artifacts") from exc
    if (
        len(parts) < 2
        or parts[0] != "jobs"
        or any(
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", part)
            for part in parts[1:]
        )
    ):
        raise ValueError("output_dir must be under artifacts/jobs/<job-id>")
    cursor = Path(candidate.anchor)
    for part in candidate.parts[1:]:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ValueError("artifact directories cannot contain symlinks")
        if cursor.exists() and not cursor.is_dir():
            raise ValueError("artifact directory component is not a directory")
    if create:
        candidate.mkdir(parents=True, exist_ok=True)
    return candidate


def validate_open(
    request: dict[str, Any], paths: ExecutorPaths, image: str, hashes: tuple[str, str]
) -> SessionConfig:
    expected = {
        "op",
        "protocol",
        "image",
        "preflight_sha256",
        "capture_sha256",
        "output_dir",
        "cases",
        "model",
        "base_url",
        "native_calling",
        "parallelism",
        "timeout_seconds",
    }
    if set(request) != expected or request["op"] != "open":
        raise ValueError("unsupported evaluator open request")
    if type(request["protocol"]) is not int or request["protocol"] != PROTOCOL_VERSION:
        raise ValueError("unsupported evaluator protocol")
    if (
        request["image"] != image
        or (request["preflight_sha256"], request["capture_sha256"]) != hashes
    ):
        raise ValueError("evaluator image or script compatibility mismatch")
    cases = request["cases"]
    if not isinstance(cases, dict) or not cases or len(cases) > 32:
        raise ValueError("cases must contain bounded BFCL categories")
    count = 0
    for category, case_ids in cases.items():
        if category not in SAFE_CATEGORIES:
            raise ValueError("unsupported BFCL category")
        if not isinstance(case_ids, list) or not case_ids:
            raise ValueError("BFCL categories require case IDs")
        if any(
            not isinstance(case_id, str)
            or not re.fullmatch(re.escape(category) + r"_[0-9]{1,8}", case_id)
            for case_id in case_ids
        ) or len(set(case_ids)) != len(case_ids):
            raise ValueError("invalid or duplicate BFCL case IDs")
        count += len(case_ids)
    if count > 1000:
        raise ValueError("too many BFCL cases")
    model = request["model"]
    if (
        not isinstance(model, str)
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./-]{0,255}", model)
        or any(part in {"", ".", ".."} for part in model.split("/"))
    ):
        raise ValueError("unsupported model name")
    base_url = request["base_url"]
    if not isinstance(base_url, str) or len(base_url) > 256:
        raise ValueError("base_url must use a loopback HTTP endpoint")
    url = urlsplit(base_url)
    if (
        url.scheme != "http"
        or url.hostname not in {"127.0.0.1", "::1"}
        or url.username is not None
        or url.password is not None
        or url.query
        or url.fragment
        or url.port is None
        or not 1 <= url.port <= 65535
        or url.path.rstrip("/") not in {"/v1", "/v1/chat/completions"}
        or any(ord(char) < 33 for char in base_url)
    ):
        raise ValueError("base_url must use a loopback HTTP endpoint")
    parallelism = request["parallelism"]
    timeout = request["timeout_seconds"]
    if type(parallelism) is not int or not 1 <= parallelism <= 64:
        raise ValueError("parallelism must be between 1 and 64")
    if (
        type(timeout) not in (float, int)
        or not 0 < timeout <= 3600
        or not math.isfinite(timeout)
    ):
        raise ValueError("timeout_seconds must be positive and at most 3600")
    if type(request["native_calling"]) is not bool:
        raise ValueError("native_calling must be boolean")
    output_dir = _output_directory(
        request["output_dir"], paths.artifact_root, create=False
    )
    return SessionConfig(
        output_dir,
        cases,
        model,
        base_url,
        request["native_calling"],
        parallelism,
        float(timeout),
    )


def phase_command(
    config: SessionConfig, paths: ExecutorPaths, phase: str, preflight: str
) -> tuple[str, ...]:
    """Construct fixed commands; no client-provided code, environment or argv."""
    if phase == "preflight":
        return (sys.executable, "-c", preflight)
    endpoint = config.base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint += "/chat/completions"
    common = (
        "--model",
        config.model,
        "--test-category",
        ",".join(config.cases),
        "--model-mapping",
        "oai",
        "--result-dir",
        str(paths.results_dir),
        "--model-args",
        f"base_url={endpoint},native_calling={str(config.native_calling).lower()}",
    )
    if phase == "generate":
        return (
            sys.executable,
            "-c",
            CAPTURE_ENTRYPOINT,
            str(paths.source_dir),
            str(paths.results_dir),
            "generate",
            *common,
            "--run-ids",
            "--num-threads",
            str(config.parallelism),
        )
    if phase == "evaluate":
        return ("bfcl", "evaluate", *common, "--score-dir", str(paths.results_dir))
    raise ValueError("unsupported BFCL phase")


def _require_fresh_evidence(config: SessionConfig, paths: ExecutorPaths) -> None:
    output = _output_directory(
        str(config.output_dir), paths.artifact_root, create=False
    )
    evidence_names = {
        "result",
        "score",
        "suite-result.json",
        "bfcl-http-trace.jsonl",
        "bfcl-http-failures.jsonl",
        "bfcl-generation-errors.json",
    }
    for index, entry in enumerate(output.rglob("*")):
        if index >= MAX_OUTPUT_FILES:
            raise ValueError("existing artifact directory exceeds the file limit")
        if (
            entry.is_symlink()
            or entry.name in evidence_names
            or re.fullmatch(r"command-[0-9]{2}\.log", entry.name)
            or re.fullmatch(r"BFCL_v3_.+_(?:result|score)\.json", entry.name)
        ):
            raise ValueError(
                "BFCL evidence already exists; use a fresh output directory"
            )


def _copy_output(
    source: Path, target: Path, destination: Path, *, limit: int | None = None
) -> None:
    cursor = destination
    for part in target.relative_to(destination).parts[:-1]:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ValueError("artifact output contains a symlink")
        cursor.mkdir(exist_ok=True)
    if target.is_symlink() or (target.exists() and not target.is_file()):
        raise ValueError("artifact output is not a regular file")
    # Replace the destination inode: an existing hard link must not write through
    # into some other artifact (or the controller's database).
    with tempfile.NamedTemporaryFile(
        dir=target.parent, prefix=".bfcl-", delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
        try:
            with source.open("rb") as original:
                if limit is None:
                    shutil.copyfileobj(original, temporary)
                else:
                    remaining = limit
                    while remaining:
                        chunk = original.read(min(remaining, 1024**2))
                        if not chunk:
                            break
                        temporary.write(chunk)
                        remaining -= len(chunk)
            temporary.flush()
            os.fchmod(temporary.fileno(), 0o660)
            os.replace(temporary_path, target)
        finally:
            temporary_path.unlink(missing_ok=True)


def _publish(paths: ExecutorPaths, output_dir: Path) -> None:
    destination = _output_directory(str(output_dir), paths.artifact_root, create=True)
    # Preserve phase diagnostics even when another evaluator output is unsafe.
    oversized_log = False
    for phase_index in range(len(PHASES)):
        log = paths.results_dir / f"command-{phase_index:02d}.log"
        if log.exists() and not log.is_symlink() and log.is_file():
            if log.stat().st_size > MAX_LOG_BYTES:
                oversized_log = True
            _copy_output(log, destination / log.name, destination, limit=MAX_LOG_BYTES)
    if oversized_log:
        raise ValueError(
            "BFCL phase log exceeds the artifact limit; retained bounded log"
        )
    files: list[tuple[Path, Path]] = []
    total_bytes = 0
    for source in paths.results_dir.rglob("*"):
        mode = source.lstat().st_mode
        if stat.S_ISDIR(mode):
            continue
        if not stat.S_ISREG(mode):
            raise ValueError("BFCL output must contain regular files only")
        total_bytes += source.stat().st_size
        files.append((source, source.relative_to(paths.results_dir)))
        if total_bytes > MAX_OUTPUT_BYTES or len(files) > MAX_OUTPUT_FILES:
            raise ValueError("BFCL output exceeds the artifact limit")
    for source, relative in files:
        _copy_output(source, destination / relative, destination)


def _stop_process_group(child: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        child.wait(timeout=2)
    except subprocess.TimeoutExpired:
        pass
    # A descendant may survive its parent, including after a successful phase.
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    child.wait()
    # As container PID 1, also reap orphaned descendants in this owned group.
    while True:
        try:
            os.waitpid(-child.pid, 0)
        except ChildProcessError:
            break


def run_phase(
    connection: socket.socket,
    config: SessionConfig,
    paths: ExecutorPaths,
    phase: str,
    preflight: str,
    deadline: float,
    stopping: threading.Event,
) -> int:
    log_path = paths.results_dir / f"command-{PHASES.index(phase):02d}.log"
    try:
        with log_path.open("wb") as log:
            with subprocess.Popen(
                phase_command(config, paths, phase, preflight),
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env={**os.environ, "OPENAI_API_KEY": "dummy"},
            ) as child:
                try:
                    while child.poll() is None:
                        if stopping.is_set():
                            raise OSError("evaluator server is stopping")
                        if time.monotonic() >= deadline:
                            raise TimeoutError("BFCL evaluation deadline exceeded")
                        if log_path.stat().st_size > MAX_LOG_BYTES:
                            raise ValueError(
                                "BFCL phase log exceeds the artifact limit"
                            )
                        readable, _, _ = select.select([connection], [], [], 0.05)
                        if readable:
                            if not connection.recv(1, socket.MSG_PEEK):
                                raise ConnectionError("evaluator client disconnected")
                            raise ValueError(
                                "pipelined evaluator requests are unsupported"
                            )
                    return int(child.returncode)
                finally:
                    _stop_process_group(child)
    finally:
        _publish(paths, config.output_dir)


def _receive(
    connection: socket.socket, deadline: float, stopping: threading.Event
) -> dict[str, Any]:
    data = bytearray()
    while True:
        if stopping.is_set():
            raise OSError("evaluator server is stopping")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("evaluator session deadline exceeded")
        connection.settimeout(min(remaining, 0.2))
        try:
            char = connection.recv(1)
        except socket.timeout:
            continue
        if not char:
            raise ConnectionError("evaluator client disconnected")
        if char == b"\n":
            value = json.loads(data)
            if not isinstance(value, dict):
                raise ValueError("evaluator message must be a JSON object")
            return value
        data.extend(char)
        if len(data) > MAX_MESSAGE_BYTES:
            raise ValueError("evaluator message exceeds the size limit")


def _send(connection: socket.socket, value: dict[str, Any]) -> None:
    connection.settimeout(2)
    connection.sendall(json.dumps(value, allow_nan=False).encode("utf-8") + b"\n")


class ExecutorServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    """Keep health checks responsive while one session owns the evaluator."""

    daemon_threads = False
    request_queue_size = 8

    def __init__(self, paths: ExecutorPaths, image: str = EVALUATOR_IMAGE):
        self.paths = paths
        self.image = image
        self.preflight, self.preflight_hash, self.capture_hash = packaged_scripts(
            paths.source_dir
        )
        self.session_lock = threading.Lock()
        self.connection_slots = threading.BoundedSemaphore(16)
        self.stopping = threading.Event()
        super().__init__(str(paths.socket_path), ExecutorHandler)
        paths.socket_path.chmod(0o660)
        self.timeout = 0.2

    def verify_request(self, request: socket.socket, client_address: Any) -> bool:
        return self.connection_slots.acquire(blocking=False)

    def process_request_thread(
        self, request: socket.socket, client_address: Any
    ) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.connection_slots.release()


class ExecutorHandler(socketserver.BaseRequestHandler):
    server: ExecutorServer

    def handle(self) -> None:
        acquired = False
        try:
            request = _receive(
                self.request,
                time.monotonic() + OPEN_TIMEOUT_SECONDS,
                self.server.stopping,
            )
            if request == {"op": "health"}:
                _send(self.request, {"ok": True, "protocol": PROTOCOL_VERSION})
                return
            config = validate_open(
                request,
                self.server.paths,
                self.server.image,
                (self.server.preflight_hash, self.server.capture_hash),
            )
            acquired = self.server.session_lock.acquire(blocking=False)
            if not acquired:
                raise ValueError("evaluator busy")
            paths = self.server.paths
            _require_fresh_evidence(config, paths)
            # The scratch and selection file are dedicated writable mounts.
            for entry in paths.results_dir.iterdir():
                if entry.is_dir() and not entry.is_symlink():
                    shutil.rmtree(entry)
                else:
                    entry.unlink()
            selection = json.dumps(config.cases, indent=2) + "\n"
            paths.selection_path.write_text(selection, encoding="utf-8")
            (paths.results_dir / "bfcl-case-ids.json").write_text(
                selection, encoding="utf-8"
            )
            deadline = time.monotonic() + config.timeout_seconds
            _send(self.request, {"ok": True, "protocol": PROTOCOL_VERSION})
            for phase in PHASES:
                request = _receive(self.request, deadline, self.server.stopping)
                if request == {"op": "close"}:
                    _send(self.request, {"ok": True})
                    return
                if request != {"op": "run", "phase": phase}:
                    raise ValueError("BFCL phases must run once in order")
                returncode = run_phase(
                    self.request,
                    config,
                    paths,
                    phase,
                    self.server.preflight,
                    deadline,
                    self.server.stopping,
                )
                _send(
                    self.request, {"ok": True, "phase": phase, "returncode": returncode}
                )
                if returncode:
                    if _receive(self.request, deadline, self.server.stopping) != {
                        "op": "close"
                    }:
                        raise ValueError("failed BFCL phase requires session close")
                    _send(self.request, {"ok": True})
                    return
            if _receive(self.request, deadline, self.server.stopping) != {
                "op": "close"
            }:
                raise ValueError("expected evaluator session close")
            _send(self.request, {"ok": True})
        except (OSError, ValueError, UnicodeError) as exc:
            LOGGER.warning("BFCL evaluator session ended: %s", exc)
            try:
                _send(self.request, {"ok": False, "error": str(exc)[:500]})
            except OSError:
                LOGGER.debug("Evaluator client closed before the error response")
        finally:
            if acquired:
                self.server.session_lock.release()


def check_ready(socket_path: Path) -> None:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(2)
        connection.connect(str(socket_path))
        _send(connection, {"op": "health"})
        response = _receive(connection, time.monotonic() + 2, threading.Event())
        if response != {"ok": True, "protocol": PROTOCOL_VERSION}:
            raise OSError("BFCL evaluator is not ready")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = ExecutorPaths()
    parser.add_argument("--socket-path", type=Path, default=defaults.socket_path)
    parser.add_argument("--artifact-root", type=Path, default=defaults.artifact_root)
    parser.add_argument("--results-dir", type=Path, default=defaults.results_dir)
    parser.add_argument("--selection-path", type=Path, default=defaults.selection_path)
    parser.add_argument("--image", default=EVALUATOR_IMAGE)
    parser.add_argument("--check-ready", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.check_ready:
        check_ready(args.socket_path)
        return 0
    paths = ExecutorPaths(
        args.socket_path, args.artifact_root, args.results_dir, args.selection_path
    )
    if paths.socket_path.exists():
        if not stat.S_ISSOCK(paths.socket_path.lstat().st_mode):
            raise ValueError("evaluator socket path is not a socket")
        try:
            check_ready(paths.socket_path)
        except (ConnectionRefusedError, FileNotFoundError):
            paths.socket_path.unlink()
        else:
            raise ValueError("an evaluator already owns the socket")
    with ExecutorServer(paths, args.image) as server:
        previous = {
            sig: signal.signal(sig, lambda _signum, _frame: server.stopping.set())
            for sig in (signal.SIGTERM, signal.SIGINT)
        }
        try:
            while not server.stopping.is_set():
                server.handle_request()
        finally:
            server.stopping.set()
            for sig, handler in previous.items():
                signal.signal(sig, handler)
    paths.socket_path.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
