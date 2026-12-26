#  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#  SPDX-License-Identifier: Apache-2.0

import asyncio
import os
import signal
import uuid
from typing import AsyncIterator, Mapping, Optional

import pytest

from dynamo.cpu_scheduler.conformance import ConformanceError, check_driver
from dynamo.cpu_scheduler.driver import (
    Chunk,
    ExecEvent,
    NativeCommand,
    NativeExit,
    NativeSandbox,
    NativeSnapshot,
    NativeTemplate,
    SandboxDriver,
    load_driver,
)
from dynamo.cpu_scheduler.drivers.noop import NoopDriver
from dynamo.cpu_scheduler.types import (
    Capabilities,
    ErrorReason,
    Fidelity,
    Isolation,
    SandboxError,
    SuspendMode,
    TemplateSpec,
)

pytestmark = [pytest.mark.pre_merge, pytest.mark.gpu_0, pytest.mark.unit]

SPEC = TemplateSpec(image="example/image:1")


class MinimalDriver(SandboxDriver):
    """Only the required calls, on in-memory sandboxes."""

    name = "minimal"

    def __init__(self, options: Mapping):
        super().__init__(options)
        self.live: set[str] = set()

    def capabilities(self) -> Capabilities:
        return Capabilities(isolation=Isolation.NONE)

    async def prepare_template(self, spec: TemplateSpec) -> NativeTemplate:
        return NativeTemplate(native_id=spec.image, spec=spec)

    async def create(
        self, template: NativeTemplate, labels: Mapping[str, str]
    ) -> NativeSandbox:
        sandbox = NativeSandbox(native_id=uuid.uuid4().hex, template=template)
        self.live.add(sandbox.native_id)
        return sandbox

    async def destroy(self, sandbox: NativeSandbox) -> bytes:
        self.live.discard(sandbox.native_id)
        return b""

    async def is_alive(self, sandbox: NativeSandbox) -> bool:
        return sandbox.native_id in self.live

    async def exec(
        self, sandbox: NativeSandbox, command: NativeCommand
    ) -> AsyncIterator[ExecEvent]:
        yield NativeExit(exit_code=0)

    async def cancel_exec(self, sandbox: NativeSandbox, exec_id: str) -> None:
        pass


class HostDriver(MinimalDriver):
    """Runs each command as a host process with no isolation, so the
    command checks run without a container runtime."""

    name = "host"

    def __init__(self, options: Mapping):
        super().__init__(options)
        self.running: dict[str, asyncio.subprocess.Process] = {}

    async def exec(
        self, sandbox: NativeSandbox, command: NativeCommand
    ) -> AsyncIterator[ExecEvent]:
        process = await asyncio.create_subprocess_exec(
            *command.argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        self.running[command.exec_id] = process
        queue: asyncio.Queue[Optional[Chunk]] = asyncio.Queue()

        async def pump(stream: asyncio.StreamReader, name: str) -> None:
            while data := await stream.read(65536):
                await queue.put(Chunk(stream=name, data=data))
            await queue.put(None)

        assert process.stdin and process.stdout and process.stderr
        process.stdin.write(command.stdin)
        process.stdin.close()
        pumps = [
            asyncio.create_task(pump(process.stdout, "stdout")),
            asyncio.create_task(pump(process.stderr, "stderr")),
        ]
        try:
            open_streams = 2
            while open_streams:
                chunk = await queue.get()
                if chunk is None:
                    open_streams -= 1
                else:
                    yield chunk
            yield NativeExit(exit_code=await process.wait())
        finally:
            self.running.pop(command.exec_id, None)
            if process.returncode is None:
                os.killpg(process.pid, signal.SIGKILL)
                await process.wait()
            for task in pumps:
                task.cancel()

    async def cancel_exec(self, sandbox: NativeSandbox, exec_id: str) -> None:
        process = self.running.get(exec_id)
        if process is not None and process.returncode is None:
            os.killpg(process.pid, signal.SIGKILL)


async def test_noop_driver_keeps_the_contract():
    driver = load_driver("noop", {})
    await driver.start()
    report = await check_driver(driver, SPEC, runs_commands=False)
    await driver.stop()
    assert report.passed == [
        "capabilities",
        "prepare_template",
        "create",
        "exec",
        "suspend pause",
        "suspend release",
        "suspend release, durable",
        "snapshot",
        "restore",
        "delete_snapshot",
        "destroy",
    ]
    assert driver.live == set()
    assert driver.snapshots == set()


async def test_optional_calls_default_to_unsupported():
    driver = MinimalDriver({})
    report = await check_driver(driver, SPEC, runs_commands=False)
    assert report.skipped == [
        "cancel_exec (running command)",
        "suspend pause",
        "suspend release",
        "resume",
        "snapshot",
        "restore",
        "delete_snapshot",
    ]
    template = await driver.prepare_template(SPEC)
    sandbox = await driver.create(template, {})
    snapshot = NativeSnapshot(native_id="s", fidelity=Fidelity.MEMORY, durable=False)
    for call in [
        driver.suspend(sandbox, SuspendMode.PAUSE),
        driver.resume(sandbox),
        driver.snapshot(sandbox),
        driver.restore(snapshot, template, {}),
        driver.delete_snapshot(snapshot),
    ]:
        with pytest.raises(SandboxError) as error:
            await call
        assert error.value.reason is ErrorReason.UNSUPPORTED


async def test_command_checks_pass_on_a_driver_that_runs_commands():
    report = await check_driver(HostDriver({}), SPEC, timeout_s=10)
    assert "exec" in report.passed
    assert "cancel_exec" in report.passed


async def test_an_event_after_the_exit_breaks_the_contract():
    class LateOutput(MinimalDriver):
        async def exec(self, sandbox, command):
            yield NativeExit(exit_code=0)
            yield Chunk(stream="stdout", data=b"late")

    with pytest.raises(ConformanceError, match="after the NativeExit"):
        await check_driver(LateOutput({}), SPEC, runs_commands=False)


async def test_a_stream_without_an_exit_breaks_the_contract():
    class NoExit(MinimalDriver):
        async def exec(self, sandbox, command):
            yield Chunk(stream="stdout", data=b"out")

    with pytest.raises(ConformanceError, match="no NativeExit"):
        await check_driver(NoExit({}), SPEC, runs_commands=False)


async def test_an_advertised_call_must_work():
    class ClaimsPause(MinimalDriver):
        def capabilities(self):
            return Capabilities(isolation=Isolation.NONE, suspend_pause=True)

    with pytest.raises(ConformanceError, match="suspend pause"):
        await check_driver(ClaimsPause({}), SPEC, runs_commands=False)


async def test_release_must_name_its_fidelity():
    class NoFidelity(NoopDriver):
        def capabilities(self):
            caps = super().capabilities()
            caps.release_fidelity = None
            return caps

    with pytest.raises(ConformanceError, match="without release_fidelity"):
        await check_driver(NoFidelity({}), SPEC, runs_commands=False)


async def test_snapshot_must_name_its_fidelity():
    class NoFidelity(NoopDriver):
        def capabilities(self):
            caps = super().capabilities()
            caps.snapshot_fidelity = None
            return caps

    with pytest.raises(ConformanceError, match="without snapshot_fidelity"):
        await check_driver(NoFidelity({}), SPEC, runs_commands=False)


async def test_a_snapshot_must_have_the_advertised_fidelity():
    class SnapshotOnly(NoopDriver):
        def capabilities(self):
            caps = super().capabilities()
            caps.restore = False
            return caps

        async def snapshot(self, sandbox):
            snapshot = await super().snapshot(sandbox)
            snapshot.fidelity = Fidelity.ROOTFS
            return snapshot

    with pytest.raises(ConformanceError, match="snapshot: fidelity"):
        await check_driver(SnapshotOnly({}), SPEC, runs_commands=False)


async def test_an_unadvertised_call_must_not_succeed():
    class SilentDelete(MinimalDriver):
        async def delete_snapshot(self, snapshot):
            pass

    with pytest.raises(ConformanceError, match="delete_snapshot: not advertised"):
        await check_driver(SilentDelete({}), SPEC, runs_commands=False)


async def test_an_unadvertised_call_must_raise_a_sandbox_error():
    class Crashes(MinimalDriver):
        async def snapshot(self, sandbox):
            raise RuntimeError("no snapshots here")

    with pytest.raises(ConformanceError, match="snapshot: raised RuntimeError"):
        await check_driver(Crashes({}), SPEC, runs_commands=False)


async def test_a_destroyed_sandbox_must_be_gone():
    class Immortal(MinimalDriver):
        async def is_alive(self, sandbox):
            return True

    with pytest.raises(ConformanceError, match="still alive"):
        await check_driver(Immortal({}), SPEC, runs_commands=False)


async def test_destroying_twice_must_not_fail():
    class FailsOnSecondDestroy(MinimalDriver):
        async def destroy(self, sandbox):
            if sandbox.native_id not in self.live:
                raise FileNotFoundError(sandbox.native_id)
            return await super().destroy(sandbox)

    with pytest.raises(ConformanceError, match=r"destroy \(again\).*FileNotFound"):
        await check_driver(FailsOnSecondDestroy({}), SPEC, runs_commands=False)


def test_load_driver_by_name_or_module_and_class():
    assert isinstance(load_driver("noop", {}), NoopDriver)
    driver = load_driver(f"{__name__}:MinimalDriver", {"key": "value"})
    assert isinstance(driver, MinimalDriver)
    assert driver.options == {"key": "value"}


@pytest.mark.parametrize(
    "name", ["nonexistent", f"{__name__}:SPEC", f"{__name__}:Missing"]
)
def test_load_driver_rejects_what_is_not_a_driver(name):
    with pytest.raises(SandboxError) as error:
        load_driver(name, {})
    assert error.value.reason is ErrorReason.INVALID_SPEC


def test_a_driver_must_implement_the_required_calls():
    class Incomplete(SandboxDriver):
        name = "incomplete"

        def capabilities(self):
            return Capabilities(isolation=Isolation.NONE)

    with pytest.raises(TypeError):
        Incomplete({})  # type: ignore[abstract]


def test_only_capacity_conflict_and_runtime_errors_are_retryable():
    retryable = {reason for reason in ErrorReason if SandboxError(reason, "").retryable}
    assert retryable == {
        ErrorReason.CAPACITY_EXHAUSTED,
        ErrorReason.CONFLICT,
        ErrorReason.RUNTIME_UNAVAILABLE,
    }
