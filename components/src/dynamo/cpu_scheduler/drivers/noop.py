#  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#  SPDX-License-Identifier: Apache-2.0

"""A driver that runs nothing: every command exits 0 at once.

It implements every call, so it is the reference for the interface and lets a
caller's lifecycle rules be tested without a real one.
"""

from __future__ import annotations

import uuid
from typing import AsyncIterator, Mapping, Optional

from dynamo.cpu_scheduler.driver import (
    ExecEvent,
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
    Isolation,
    NetworkMode,
    SandboxError,
    SuspendMode,
    TemplateSpec,
)


class NoopDriver(SandboxDriver):
    name = "noop"

    def __init__(self, options: Mapping):
        super().__init__(options)
        self.live: set[str] = set()
        self.snapshots: set[str] = set()

    def capabilities(self) -> Capabilities:
        return Capabilities(
            isolation=Isolation.NONE,
            suspend_pause=True,
            suspend_release=True,
            release_fidelity=Fidelity.MEMORY,
            durable_suspend=True,
            snapshot=True,
            snapshot_fidelity=Fidelity.MEMORY,
            restore=True,
            delete_snapshot=True,
            exec_stdin_native=True,
            network_modes=list(NetworkMode),
        )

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
        self._require(sandbox)
        yield NativeExit(exit_code=0, guest_run_s=0.0)

    async def cancel_exec(self, sandbox: NativeSandbox, exec_id: str) -> None:
        pass

    async def suspend(
        self, sandbox: NativeSandbox, mode: SuspendMode, durable: bool = False
    ) -> Optional[NativeSnapshot]:
        self._require(sandbox)
        if mode is SuspendMode.PAUSE:
            return None
        return NativeSnapshot(
            native_id=sandbox.native_id, fidelity=Fidelity.MEMORY, durable=durable
        )

    async def resume(
        self, sandbox: NativeSandbox, snapshot: Optional[NativeSnapshot] = None
    ) -> tuple[NativeSandbox, Optional[Fidelity]]:
        self._require(sandbox)
        return sandbox, None if snapshot is None else snapshot.fidelity

    async def snapshot(self, sandbox: NativeSandbox) -> NativeSnapshot:
        self._require(sandbox)
        snapshot = NativeSnapshot(
            native_id=uuid.uuid4().hex, fidelity=Fidelity.MEMORY, durable=False
        )
        self.snapshots.add(snapshot.native_id)
        return snapshot

    async def restore(
        self,
        snapshot: NativeSnapshot,
        template: NativeTemplate,
        labels: Mapping[str, str],
    ) -> NativeSandbox:
        if snapshot.native_id not in self.snapshots:
            raise SandboxError(
                ErrorReason.NOT_FOUND, f"no snapshot {snapshot.native_id}"
            )
        return await self.create(template, labels)

    async def delete_snapshot(self, snapshot: NativeSnapshot) -> None:
        self.snapshots.discard(snapshot.native_id)

    def _require(self, sandbox: NativeSandbox) -> None:
        if sandbox.native_id not in self.live:
            raise SandboxError(
                ErrorReason.SANDBOX_LOST, f"no sandbox {sandbox.native_id}"
            )
