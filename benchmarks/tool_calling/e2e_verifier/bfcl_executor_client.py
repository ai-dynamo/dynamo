# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded, session-scoped client for the optional local BFCL evaluator."""

from __future__ import annotations

import json
import math
import socket
import subprocess
import time
from contextlib import contextmanager
from typing import Any, Iterator, Mapping

PROTOCOL = 1
MAX_MESSAGE_BYTES = 64 * 1024


class BFCLExecutorClient:
    """Keep one evaluator connection open across all three BFCL phases."""

    def __init__(self, connection: socket.socket, timeout: float):
        self.connection = connection
        self.deadline = time.monotonic() + timeout

    def remaining(self) -> float:
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("BFCL evaluator session deadline expired")
        return remaining

    def exchange(self, message: Mapping[str, Any]) -> dict[str, Any]:
        encoded = (
            json.dumps(message, separators=(",", ":"), allow_nan=False).encode() + b"\n"
        )
        if len(encoded) > MAX_MESSAGE_BYTES:
            raise ValueError("BFCL evaluator request exceeds the protocol size limit")
        self.connection.settimeout(self.remaining())
        self.connection.sendall(encoded)
        chunks: list[bytes] = []
        size = 0
        while True:
            self.connection.settimeout(self.remaining())
            chunk = self.connection.recv(min(4096, MAX_MESSAGE_BYTES + 1 - size))
            if not chunk:
                raise OSError("BFCL evaluator disconnected before replying")
            chunks.append(chunk)
            size += len(chunk)
            if size > MAX_MESSAGE_BYTES:
                raise OSError("BFCL evaluator response exceeds the protocol size limit")
            if b"\n" in chunk:
                line, trailing = b"".join(chunks).split(b"\n", 1)
                if trailing:
                    raise OSError("BFCL evaluator sent unexpected trailing data")
                break
        try:
            reply = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise OSError("BFCL evaluator returned invalid JSON") from exc
        if not isinstance(reply, dict) or reply.get("ok") is not True:
            error = (
                reply.get("error", "invalid response")
                if isinstance(reply, dict)
                else "invalid response"
            )
            raise OSError("BFCL evaluator rejected the request: " + str(error)[:2048])
        return reply

    def run_phase(self, phase: str) -> subprocess.CompletedProcess[str]:
        reply = self.exchange({"op": "run", "phase": phase})
        if reply.get("phase") != phase or type(reply.get("returncode")) is not int:
            raise OSError("BFCL evaluator returned an invalid phase result")
        return subprocess.CompletedProcess(
            ("bfcl-executor", phase), reply["returncode"], ""
        )


@contextmanager
def executor_session(
    socket_path: str, request: Mapping[str, Any]
) -> Iterator[BFCLExecutorClient]:
    """Close on every exit so disconnect cancels the evaluator's owned process."""
    timeout = float(request["timeout_seconds"])
    if not math.isfinite(timeout) or not 0 < timeout <= 3600:
        raise ValueError(
            "BFCL evaluator timeout must be finite and between 0 and 3600 seconds"
        )
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        client = BFCLExecutorClient(connection, timeout)
        try:
            connection.settimeout(client.remaining())
            connection.connect(socket_path)
            reply = client.exchange({**request, "op": "open", "protocol": PROTOCOL})
            if type(reply.get("protocol")) is not int or reply["protocol"] != PROTOCOL:
                raise OSError("BFCL evaluator protocol version mismatch")
            yield client
            client.exchange({"op": "close"})
        except TimeoutError as exc:
            raise subprocess.TimeoutExpired(("bfcl-executor",), timeout) from exc
