# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import os
import signal

import pytest

from dynamo.pool_relay import __main__ as relay_main
from dynamo.pool_relay.cli import parse_args

pytestmark = [pytest.mark.gpu_0, pytest.mark.pre_merge, pytest.mark.unit]


def test_runtime_shutdown_is_graceful() -> None:
    relay_main._handle_relay_shutdown({"host_last_error": None})


def test_terminal_host_failure_exits_nonzero() -> None:
    with pytest.raises(SystemExit) as error:
        relay_main._handle_relay_shutdown({"host_last_error": "injected failure"})

    assert error.value.code == 1


def test_terminal_wan_failure_exits_nonzero() -> None:
    with pytest.raises(SystemExit) as error:
        relay_main._handle_relay_shutdown(
            {"host_last_error": None, "wan_last_error": "WAN transport failed"}
        )

    assert error.value.code == 1


@pytest.mark.asyncio
async def test_late_host_failure_is_classified_after_shutdown() -> None:
    class LateFailureRelay:
        def __init__(self) -> None:
            self.host_last_error = None

        async def shutdown(self) -> None:
            self.host_last_error = "failure during host drain"

        async def health(self) -> dict[str, object]:
            return {"host_last_error": self.host_last_error}

    with pytest.raises(SystemExit) as error:
        await relay_main._shutdown_relay(LateFailureRelay(), classify_host_failure=True)

    assert error.value.code == 1


@pytest.mark.asyncio
async def test_endpoint_failure_is_not_masked_by_late_host_failure() -> None:
    class LateFailureRelay:
        async def shutdown(self) -> None:
            raise RuntimeError("secondary shutdown failure")

        async def health(self) -> dict[str, object]:
            return {"host_last_error": "secondary host failure"}

    await relay_main._shutdown_relay(LateFailureRelay(), classify_host_failure=False)


@pytest.mark.asyncio
@pytest.mark.timeout(5)
async def test_sigterm_shuts_the_relay_down(monkeypatch: pytest.MonkeyPatch) -> None:
    serving = asyncio.Event()
    shutdown = asyncio.Event()

    class FakeRelay:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        async def start(self) -> None:
            pass

        async def wait_for_shutdown(self) -> None:
            await shutdown.wait()

        async def shutdown(self) -> None:
            shutdown.set()

        async def health(self) -> dict[str, object]:
            return {"host_last_error": None, "wan_last_error": None}

    class FakeRuntime:
        def endpoint(self, _name: str) -> "FakeRuntime":
            return self

        async def serve_endpoint(self, *_args: object, **_kwargs: object) -> None:
            serving.set()
            await asyncio.Event().wait()

    args = parse_args(["--cluster-id", "test", "--watch-all"], environment={})
    monkeypatch.setattr(relay_main, "parse_args", lambda: args)
    monkeypatch.setattr(relay_main, "PoolRelay", FakeRelay)

    worker = asyncio.create_task(relay_main.worker.__wrapped__(FakeRuntime()))
    await serving.wait()
    os.kill(os.getpid(), signal.SIGTERM)
    await worker

    assert shutdown.is_set()
