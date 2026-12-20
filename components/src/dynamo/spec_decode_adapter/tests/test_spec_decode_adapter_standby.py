# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A standby rank: ``python -m dynamo.spec_decode_adapter`` on a node rank other than 0."""

import asyncio
import os
import re
import signal
import sys
import urllib.error
import urllib.request
from urllib.parse import urlsplit

import pytest

from dynamo.spec_decode_adapter.fake_service import FakeSessionService

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.timeout(120),
]

STANDBY_LINE = re.compile(
    rb"spec-decode adapter standby node_rank=1 system_status_server=(\S+)"
)


def _get(url: str) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()


async def test_a_standby_registers_nothing_and_answers_the_probes(tmp_path):
    service = FakeSessionService(2)
    host, port = await service.start()
    kv = tmp_path / "kv"
    env = {
        **os.environ,
        "DYN_SYSTEM_PORT": "0",
        # As the operator sets it on worker Pods: the probes would wait for "generate".
        "DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS": '["generate"]',
        "DYN_FILE_KV": str(kv),
        # The rank comes from the operator's variable.
        "DYNAMO_RANK": "1",
    }
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "dynamo.spec_decode_adapter",
        "--model-name",
        "draft-model",
        "--draft-decoder",
        "dd-0",
        "--max-sessions",
        "2",
        "--session-service",
        f"{host}:{port}",
        "--discovery-backend",
        "file",
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    assert process.stdout is not None
    output = bytearray()
    try:
        url = None
        while url is None:
            line = await asyncio.wait_for(process.stdout.readline(), 60)
            assert line, f"the standby exited:\n{output.decode(errors='replace')}"
            output += line
            match = STANDBY_LINE.search(line)
            if match:
                url = match.group(1).decode()
        system_port = urlsplit(url).port
        for path in ("/health", "/live"):
            status, body = await asyncio.to_thread(
                _get, f"http://127.0.0.1:{system_port}{path}"
            )
            assert status == 200, (path, body)
            assert "ready" in body, (path, body)
        # Nothing registered, no session opened.
        assert service.connections == 0
        assert not kv.exists() or not any(kv.rglob("*"))

        process.send_signal(signal.SIGTERM)
        output += await asyncio.wait_for(process.stdout.read(), 30)
        returncode = await asyncio.wait_for(process.wait(), 30)
        assert returncode == 0, output.decode(errors="replace")
        assert b"node_rank=1 stopping" in output
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
        await service.stop()
