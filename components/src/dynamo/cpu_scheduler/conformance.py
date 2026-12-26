#  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#  SPDX-License-Identifier: Apache-2.0

"""Checks that a driver keeps the interface's contract.

Run them against any driver, in tree or out of tree:

    driver = load_driver("my_package.sandbox:MyDriver", options)
    await driver.start()
    try:
        report = await check_driver(driver, TemplateSpec(image="python:3.12-slim"))
    finally:
        await driver.stop()

Every call the driver advertises in its capabilities is exercised, and every
optional call it does not advertise must raise UNSUPPORTED. With
runs_commands (the default) the image needs `sh`, `printf`, `cat` and
`sleep`, and a writable /tmp.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from typing import Awaitable, Optional, TypeVar

from dynamo.cpu_scheduler.driver import (
    Chunk,
    NativeCommand,
    NativeExit,
    NativeSandbox,
    NativeSnapshot,
    NativeTemplate,
    SandboxDriver,
)
from dynamo.cpu_scheduler.types import (
    Capabilities,
    ErrorReason,
    Fidelity,
    SandboxError,
    SuspendMode,
    TemplateSpec,
)

T = TypeVar("T")

MARKER_PATH = "/tmp/dynamo-cpu-scheduler-conformance"


class ConformanceError(AssertionError):
    """The driver broke the contract in the named check."""


@dataclass
class ExecOutcome:
    stdout: bytes = b""
    stderr: bytes = b""
    exit: Optional[NativeExit] = None


@dataclass
class Report:
    passed: list[str] = field(default_factory=list)
    # Checks not run, because the driver does not advertise the call or
    # runs_commands is off.
    skipped: list[str] = field(default_factory=list)


async def check_driver(
    driver: SandboxDriver,
    spec: TemplateSpec,
    *,
    runs_commands: bool = True,
    timeout_s: float = 120.0,
) -> Report:
    """Run every check on `driver`, which must be started. Raises
    ConformanceError at the first broken rule; destroys what it created."""
    checker = _Checker(driver, runs_commands, timeout_s)
    try:
        await checker.run(spec)
    finally:
        await checker.cleanup()
    return checker.report


class _Checker:
    def __init__(self, driver: SandboxDriver, runs_commands: bool, timeout_s: float):
        self.driver = driver
        self.runs_commands = runs_commands
        self.timeout_s = timeout_s
        self.report = Report()
        self.sandboxes: list[NativeSandbox] = []

    async def run(self, spec: TemplateSpec) -> None:
        caps = self.driver.capabilities()
        self._check_capabilities(caps)
        template = await self._prepare(spec)
        sandbox = await self._create(template)
        await self._check_exec(sandbox)
        await self._check_cancel(sandbox)
        sandbox = await self._check_pause(caps, sandbox)
        sandbox = await self._check_release(caps, sandbox)
        if not (caps.suspend_pause or caps.suspend_release):
            await self._expect_unsupported(self.driver.resume(sandbox), "resume")
        await self._check_snapshot(caps, template, sandbox)
        await self._check_destroy(sandbox)

    async def cleanup(self) -> None:
        for sandbox in self.sandboxes:
            try:
                await self.driver.destroy(sandbox)
            except Exception:
                pass

    # Checks

    def _check_capabilities(self, caps: Capabilities) -> None:
        name = "capabilities"
        _expect(isinstance(caps, Capabilities), name, "not a Capabilities")
        if caps.suspend_release:
            _expect(
                caps.release_fidelity is not None,
                name,
                "suspend_release without release_fidelity",
            )
        if caps.snapshot:
            _expect(
                caps.snapshot_fidelity is not None,
                name,
                "snapshot without snapshot_fidelity",
            )
        _expect(
            not caps.durable_suspend or caps.suspend_release,
            name,
            "durable_suspend without suspend_release",
        )
        _expect(
            not caps.restore or caps.snapshot or caps.suspend_release,
            name,
            "restore with no call that makes a snapshot",
        )
        self.report.passed.append(name)

    async def _prepare(self, spec: TemplateSpec) -> NativeTemplate:
        name = "prepare_template"
        template = await self._call(self.driver.prepare_template(spec), name)
        _expect(isinstance(template, NativeTemplate), name, "not a NativeTemplate")
        again = await self._call(self.driver.prepare_template(spec), name)
        _expect(isinstance(again, NativeTemplate), name, "a second call failed")
        self.report.passed.append(name)
        return template

    async def _create(self, template: NativeTemplate) -> NativeSandbox:
        name = "create"
        sandbox = await self._call(
            self.driver.create(template, {"dynamo.conformance": "1"}), name
        )
        _expect(isinstance(sandbox, NativeSandbox), name, "not a NativeSandbox")
        self.sandboxes.append(sandbox)
        await self._expect_alive(sandbox, name)
        self.report.passed.append(name)
        return sandbox

    async def _check_exec(self, sandbox: NativeSandbox) -> None:
        name = "exec"
        if not self.runs_commands:
            await self._exec(sandbox, ["true"], name)
            self.report.passed.append(name)
            return
        outcome = await self._exec(
            sandbox, ["sh", "-c", "printf out; printf err >&2; exit 3"], name
        )
        _expect(outcome.stdout == b"out", name, f"stdout {outcome.stdout!r}")
        _expect(outcome.stderr == b"err", name, f"stderr {outcome.stderr!r}")
        assert outcome.exit is not None
        _expect(outcome.exit.exit_code == 3, name, f"exit {outcome.exit.exit_code}")
        stdin = await self._exec(sandbox, ["cat"], name, stdin=b"in")
        _expect(stdin.stdout == b"in", name, f"stdin echoed as {stdin.stdout!r}")
        self.report.passed.append(name)

    async def _check_cancel(self, sandbox: NativeSandbox) -> None:
        name = "cancel_exec"
        # Cancelling a command that is not running is not an error.
        await self._call(
            self.driver.cancel_exec(sandbox, uuid.uuid4().hex), f"{name} (unknown)"
        )
        if not self.runs_commands:
            self.report.skipped.append(f"{name} (running command)")
            return
        exec_id = uuid.uuid4().hex
        task = asyncio.create_task(
            self._exec(sandbox, ["sleep", "300"], name, exec_id=exec_id)
        )
        try:
            await asyncio.sleep(1.0)
            _expect(not task.done(), name, "sleep 300 ended on its own")
            await self._call(self.driver.cancel_exec(sandbox, exec_id), name)
            done, _ = await asyncio.wait([task], timeout=self.timeout_s)
            _expect(bool(done), name, "the command still runs")
            task.result()
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        self.report.passed.append(name)

    async def _check_pause(
        self, caps: Capabilities, sandbox: NativeSandbox
    ) -> NativeSandbox:
        name = "suspend pause"
        if not caps.suspend_pause:
            await self._expect_unsupported(
                self.driver.suspend(sandbox, SuspendMode.PAUSE), name
            )
            return sandbox
        await self._write_marker(sandbox, name)
        snapshot = await self._call(
            self.driver.suspend(sandbox, SuspendMode.PAUSE), name
        )
        _expect(snapshot is None, name, "returned a snapshot")
        resumed, fidelity = await self._call(
            self.driver.resume(sandbox, None), "resume after pause"
        )
        _expect(fidelity is None, name, f"resume returned fidelity {fidelity}")
        resumed = self._track(sandbox, resumed)
        await self._expect_alive(resumed, name)
        await self._expect_marker(resumed, name)
        self.report.passed.append(name)
        return resumed

    async def _check_release(
        self, caps: Capabilities, sandbox: NativeSandbox
    ) -> NativeSandbox:
        name = "suspend release"
        if not caps.suspend_release:
            await self._expect_unsupported(
                self.driver.suspend(sandbox, SuspendMode.RELEASE), name
            )
            return sandbox
        for durable in [False, True] if caps.durable_suspend else [False]:
            label = f"{name}, durable" if durable else name
            await self._write_marker(sandbox, label)
            snapshot = await self._call(
                self.driver.suspend(sandbox, SuspendMode.RELEASE, durable), label
            )
            _expect(snapshot is not None, label, "returned no snapshot")
            assert snapshot is not None
            _expect(
                snapshot.fidelity == caps.release_fidelity,
                label,
                f"fidelity {snapshot.fidelity}, advertised {caps.release_fidelity}",
            )
            _expect(snapshot.durable == durable, label, "durable flag not kept")
            resumed, fidelity = await self._call(
                self.driver.resume(sandbox, snapshot), f"resume after {label}"
            )
            _expect(fidelity is not None, label, "resume returned no fidelity")
            sandbox = self._track(sandbox, resumed)
            await self._expect_alive(sandbox, label)
            if fidelity in (Fidelity.ROOTFS, Fidelity.MEMORY):
                await self._expect_marker(sandbox, label)
            self.report.passed.append(label)
        return sandbox

    async def _check_snapshot(
        self, caps: Capabilities, template: NativeTemplate, sandbox: NativeSandbox
    ) -> None:
        snapshot: Optional[NativeSnapshot] = None
        if caps.snapshot:
            name = "snapshot"
            await self._write_marker(sandbox, name)
            snapshot = await self._call(self.driver.snapshot(sandbox), name)
            _expect(isinstance(snapshot, NativeSnapshot), name, "not a NativeSnapshot")
            _expect(
                snapshot.fidelity == caps.snapshot_fidelity,
                name,
                f"fidelity {snapshot.fidelity}, advertised {caps.snapshot_fidelity}",
            )
            await self._expect_alive(sandbox, f"{name}: the source")
            self.report.passed.append(name)
        else:
            await self._expect_unsupported(self.driver.snapshot(sandbox), "snapshot")
        # An optional call the driver does not advertise must refuse even a
        # snapshot it never made.
        any_snapshot = snapshot or NativeSnapshot(
            native_id=f"conformance-{uuid.uuid4().hex}",
            fidelity=Fidelity.VOLUMES,
            durable=False,
        )
        restored: Optional[NativeSandbox] = None
        if not caps.restore:
            await self._expect_unsupported(
                self.driver.restore(any_snapshot, template, {}), "restore"
            )
        elif snapshot is None:
            self.report.skipped.append("restore (no snapshot call)")
        else:
            name = "restore"
            restored = await self._call(
                self.driver.restore(snapshot, template, {"dynamo.conformance": "1"}),
                name,
            )
            _expect(isinstance(restored, NativeSandbox), name, "not a NativeSandbox")
            self.sandboxes.append(restored)
            _expect(
                restored.native_id != sandbox.native_id,
                name,
                "restore reused the source",
            )
            await self._expect_alive(restored, name)
            await self._expect_marker(restored, name)
            self.report.passed.append(name)
        if not caps.delete_snapshot:
            await self._expect_unsupported(
                self.driver.delete_snapshot(any_snapshot), "delete_snapshot"
            )
        elif snapshot is None:
            self.report.skipped.append("delete_snapshot (no snapshot call)")
        else:
            name = "delete_snapshot"
            await self._call(self.driver.delete_snapshot(snapshot), name)
            await self._call(self.driver.delete_snapshot(snapshot), f"{name} (again)")
            self.report.passed.append(name)
        if restored is not None:
            await self._check_destroy(restored)

    async def _check_destroy(self, sandbox: NativeSandbox) -> None:
        name = "destroy"
        await self._call(self.driver.destroy(sandbox), name)
        alive = await self._call(self.driver.is_alive(sandbox), "is_alive")
        _expect(not alive, name, "the sandbox is still alive")
        await self._call(self.driver.destroy(sandbox), f"{name} (again)")
        if sandbox in self.sandboxes:
            self.sandboxes.remove(sandbox)
        if name not in self.report.passed:
            self.report.passed.append(name)

    # Helpers

    async def _call(self, call: Awaitable[T], name: str) -> T:
        try:
            return await asyncio.wait_for(call, self.timeout_s)
        except asyncio.TimeoutError:
            raise ConformanceError(
                f"{name}: no answer in {self.timeout_s:.0f} s"
            ) from None
        except ConformanceError:
            raise
        except SandboxError as error:
            raise ConformanceError(f"{name}: {error}") from error
        except Exception as error:
            # A driver reports failures as SandboxError; anything else is a
            # bug in the driver.
            raise ConformanceError(
                f"{name}: raised {type(error).__name__}: {error}"
            ) from error

    async def _exec(
        self,
        sandbox: NativeSandbox,
        argv: list[str],
        name: str,
        *,
        stdin: bytes = b"",
        exec_id: str = "",
    ) -> ExecOutcome:
        command = NativeCommand(
            exec_id=exec_id or uuid.uuid4().hex,
            argv=argv,
            stdin=stdin,
            watchdog_s=self.timeout_s * 4,
        )
        outcome = ExecOutcome()

        async def drain() -> None:
            async for event in self.driver.exec(sandbox, command):
                _expect(
                    outcome.exit is None, name, "an event came after the NativeExit"
                )
                if isinstance(event, NativeExit):
                    outcome.exit = event
                elif isinstance(event, Chunk) and event.stream == "stdout":
                    outcome.stdout += event.data
                elif isinstance(event, Chunk) and event.stream == "stderr":
                    outcome.stderr += event.data
                else:
                    raise ConformanceError(f"{name}: unexpected event {event!r}")

        await self._call(drain(), name)
        _expect(outcome.exit is not None, name, "the stream ended with no NativeExit")
        return outcome

    async def _write_marker(self, sandbox: NativeSandbox, name: str) -> None:
        if self.runs_commands:
            outcome = await self._exec(
                sandbox, ["sh", "-c", f"printf kept > {MARKER_PATH}"], name
            )
            assert outcome.exit is not None
            _expect(outcome.exit.exit_code == 0, name, "could not write to /tmp")

    async def _expect_marker(self, sandbox: NativeSandbox, name: str) -> None:
        if self.runs_commands:
            outcome = await self._exec(sandbox, ["cat", MARKER_PATH], name)
            _expect(outcome.stdout == b"kept", name, "the sandbox lost its files")

    async def _expect_alive(self, sandbox: NativeSandbox, name: str) -> None:
        alive = await self._call(self.driver.is_alive(sandbox), "is_alive")
        _expect(alive, name, "is_alive is false")

    async def _expect_unsupported(self, call: Awaitable[object], name: str) -> None:
        try:
            await self._call(call, name)
        except ConformanceError as error:
            cause = error.__cause__
            if not isinstance(cause, SandboxError):
                raise
            _expect(
                cause.reason is ErrorReason.UNSUPPORTED,
                name,
                f"not advertised, but raised {cause.reason.value}",
            )
            self.report.skipped.append(name)
            return
        raise ConformanceError(f"{name}: not advertised, but it succeeded")

    def _track(self, old: NativeSandbox, new: NativeSandbox) -> NativeSandbox:
        if new is not old and old in self.sandboxes:
            self.sandboxes[self.sandboxes.index(old)] = new
        return new


def _expect(condition: bool, name: str, problem: str) -> None:
    if not condition:
        raise ConformanceError(f"{name}: {problem}")
