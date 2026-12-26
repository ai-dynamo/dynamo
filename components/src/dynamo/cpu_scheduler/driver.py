#  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#  SPDX-License-Identifier: Apache-2.0

"""The CPU Scheduler driver interface: what a driver for a sandbox runtime
implements.

The CPU Scheduler calls one driver per runtime. A driver only translates
calls. IDs, leases, deadlines, output caps, timing, notifications and the
order of lifecycle steps belong to the caller, so every runtime behaves the
same and a driver stays small.

Each call is named after the CPU Scheduler operation it serves and takes the
same arguments, with handles in place of IDs. An optional call that a driver
does not advertise in `capabilities()` raises UNSUPPORTED; the caller checks
the capabilities first.
"""

from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, ClassVar, Mapping, Optional, Union

from dynamo.cpu_scheduler.types import (
    Capabilities,
    ErrorReason,
    Fidelity,
    SandboxError,
    SuspendMode,
    TemplateSpec,
)

# Handles. native_id is the runtime's own name for the object and data is
# private to the runtime; the caller keeps the handles and maps them to its
# public IDs.


@dataclass
class NativeTemplate:
    native_id: str
    spec: TemplateSpec
    effective_capabilities: list[str] = field(default_factory=list)
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class NativeSandbox:
    native_id: str
    template: NativeTemplate
    host: str = ""
    # CPUs the sandbox's processes see, where the runtime reports them.
    visible_cpus: Optional[int] = None
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class NativeSnapshot:
    native_id: str
    fidelity: Fidelity
    durable: bool
    # Where the state lives, such as a host or a storage tier.
    locality: str = ""
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class NativeCommand:
    exec_id: str
    argv: list[str]
    cwd: str = ""
    env: dict[str, str] = field(default_factory=dict)
    stdin: bytes = b""
    # The runtime's own limit, set past the caller's deadline as a backstop:
    # the caller ends a command at its deadline through cancel_exec.
    watchdog_s: float = 0.0
    # How much of each stream the runtime must keep; 0 keeps all of it.
    max_output_bytes: int = 0
    labels: dict[str, str] = field(default_factory=dict)


@dataclass
class Chunk:
    stream: str  # "stdout" or "stderr"
    data: bytes


@dataclass
class NativeExit:
    exit_code: int
    # The command's run time measured inside the sandbox, where the runtime
    # reports it.
    guest_run_s: Optional[float] = None


ExecEvent = Union[Chunk, NativeExit]


def unsupported(driver: str, what: str) -> SandboxError:
    return SandboxError(ErrorReason.UNSUPPORTED, f"{driver} does not support {what}")


class SandboxDriver(ABC):
    """A driver for one runtime. Subclasses set `name` and implement the abstract calls;
    the optional calls raise UNSUPPORTED unless overridden and advertised."""

    name: ClassVar[str]

    def __init__(self, options: Mapping[str, Any]):
        self.options = dict(options)

    # Lifecycle

    async def start(self) -> None:
        """Prepare the driver once, before any other call: connect to the
        runtime, check the host and clear what an earlier run left behind."""

    async def stop(self) -> None:
        """Release what the driver itself holds, such as connections and
        helper processes. The caller destroys its sandboxes first."""

    @abstractmethod
    def capabilities(self) -> Capabilities:
        ...

    # Sandboxes

    @abstractmethod
    async def prepare_template(self, spec: TemplateSpec) -> NativeTemplate:
        """Pull and convert the image and warm whatever the first create would
        otherwise pay for. Idempotent per spec."""

    @abstractmethod
    async def create(
        self, template: NativeTemplate, labels: Mapping[str, str]
    ) -> NativeSandbox:
        """Start a sandbox that accepts commands when this returns."""

    @abstractmethod
    async def destroy(self, sandbox: NativeSandbox) -> bytes:
        """Remove the sandbox; a missing one is not an error. Returns the
        runtime's own trace spans for it, if it keeps any."""

    @abstractmethod
    async def is_alive(self, sandbox: NativeSandbox) -> bool:
        """Whether the sandbox still exists. The caller asks after a call
        fails."""

    # Commands

    @abstractmethod
    def exec(
        self, sandbox: NativeSandbox, command: NativeCommand
    ) -> AsyncIterator[ExecEvent]:
        """Run one command: its output chunks in the order written, then one
        NativeExit, last. The command ends when its direct child exits.
        Closing the iterator before the exit kills the command's process
        group inside the sandbox."""

    @abstractmethod
    async def cancel_exec(self, sandbox: NativeSandbox, exec_id: str) -> None:
        """Kill a running command's process group inside the sandbox. A
        command that already ended is not an error."""

    # Suspend and resume

    async def suspend(
        self, sandbox: NativeSandbox, mode: SuspendMode, durable: bool = False
    ) -> Optional[NativeSnapshot]:
        """PAUSE freezes the sandbox's processes and keeps their memory, and
        returns None. RELEASE captures the sandbox's state, frees its memory
        and CPU and returns the snapshot to resume from; with durable, that
        state survives the loss of the host."""
        raise unsupported(self.name, f"suspend {mode.value}")

    async def resume(
        self, sandbox: NativeSandbox, snapshot: Optional[NativeSnapshot] = None
    ) -> tuple[NativeSandbox, Optional[Fidelity]]:
        """Bring a suspended sandbox back: a paused one with no snapshot, a
        released one from the snapshot its suspend returned. Returns the
        sandbox's handle, which may be new, and the fidelity restored (None
        after a pause)."""
        raise unsupported(self.name, "resume")

    # Snapshots

    async def snapshot(self, sandbox: NativeSandbox) -> NativeSnapshot:
        """Capture the sandbox's state and leave the sandbox as it was."""
        raise unsupported(self.name, "snapshot")

    async def restore(
        self,
        snapshot: NativeSnapshot,
        template: NativeTemplate,
        labels: Mapping[str, str],
    ) -> NativeSandbox:
        """Start a new sandbox from a snapshot. A fork of n sandboxes is one
        snapshot, n restores and a delete_snapshot, made by the caller."""
        raise unsupported(self.name, "restore")

    async def delete_snapshot(self, snapshot: NativeSnapshot) -> None:
        """Free a snapshot's storage; a missing one is not an error."""
        raise unsupported(self.name, "delete_snapshot")


BUILTIN_DRIVERS = {
    "noop": "dynamo.cpu_scheduler.drivers.noop:NoopDriver",
}


def load_driver(name: str, options: Mapping[str, Any]) -> SandboxDriver:
    """`name` is a built-in driver, or `module:Class` for one outside Dynamo."""
    target = BUILTIN_DRIVERS.get(name, name)
    module_name, sep, class_name = target.partition(":")
    if not sep:
        raise SandboxError(
            ErrorReason.INVALID_SPEC,
            f"unknown driver {name!r}: use one of {sorted(BUILTIN_DRIVERS)} "
            "or module:Class",
        )
    driver_class = getattr(importlib.import_module(module_name), class_name, None)
    if not (isinstance(driver_class, type) and issubclass(driver_class, SandboxDriver)):
        raise SandboxError(ErrorReason.INVALID_SPEC, f"{target} is not a SandboxDriver")
    return driver_class(options)
