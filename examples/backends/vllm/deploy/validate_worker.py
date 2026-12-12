# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kubernetes readiness sidecar for an aggregated vLLM worker."""

import logging
from os import environ
from pathlib import Path
from threading import Thread
from time import sleep
from wsgiref.simple_server import make_server

from httpx import Client, HTTPError

STARTUP_ID = Path("/worker-validation/startup-id")
validated = None


def run_checks(model):
    global validated
    with Client(timeout=30, trust_env=False) as client:
        while True:
            try:
                before = STARTUP_ID.read_text(encoding="ascii").strip()
                if not before:
                    raise ValueError("worker startup ID is empty")
                reply = client.post(
                    "http://127.0.0.1:8000/v1/completions",
                    json={"model": model, "prompt": "Hello", "max_tokens": 1},
                )
                reply.raise_for_status()
                reason = reply.json()["choices"][0]["finish_reason"]
                if reason not in ("stop", "length"):
                    raise ValueError(f"unexpected finish reason: {reason!r}")
                if before != STARTUP_ID.read_text(encoding="ascii").strip():
                    raise ValueError("worker restarted during validation")
                validated = before
            except (HTTPError, LookupError, OSError, TypeError, ValueError) as exc:
                validated = None
                logging.warning("Worker inference check failed: %s", exc)
            sleep(5)


def ready_probe(env, respond):
    if env["PATH_INFO"] != "/ready":
        respond("404 Not Found", [])
        return []
    try:
        ready = STARTUP_ID.read_text(encoding="ascii").strip() == validated
    except (OSError, UnicodeError):
        ready = False
    respond("200 OK" if ready else "503 Service Unavailable", [])
    return []


if __name__ == "__main__":
    model = environ["SERVED_MODEL"]
    with make_server("0.0.0.0", 9100, ready_probe) as server:
        Thread(target=run_checks, args=(model,), daemon=True).start()
        server.serve_forever()
