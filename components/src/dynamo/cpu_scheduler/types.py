#  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#  SPDX-License-Identifier: Apache-2.0

"""Types shared by the CPU Scheduler driver interface and its callers."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

GIB = 1024**3


class Fidelity(str, Enum):
    """What a released sandbox keeps; each level includes those below it."""

    VOLUMES = "volumes"
    ROOTFS = "rootfs"
    MEMORY = "memory"


class NetworkMode(str, Enum):
    NONE = "none"
    ALLOWLIST = "allowlist"
    ALL = "all"


@dataclass
class Destination:
    host: str
    ports: list[int] = field(default_factory=list)


@dataclass
class NetworkPolicy:
    mode: NetworkMode = NetworkMode.NONE
    allow: list[Destination] = field(default_factory=list)


class CapabilityProfile(str, Enum):
    """The Linux capabilities a sandbox's processes start with."""

    DOCKER_DEFAULT = "docker_default"
    RUNTIME_DEFAULT = "runtime_default"


@dataclass
class Resources:
    cpu_millicores: int = 1000
    memory_bytes: int = 2 * GIB
    # 0: the runtime's default.
    disk_bytes: int = 0


@dataclass
class TemplateSpec:
    """What every sandbox made from one template starts as."""

    image: str
    platform: str = "linux/amd64"
    workdir: str = ""
    env: dict[str, str] = field(default_factory=dict)
    shape: Resources = field(default_factory=Resources)
    network: NetworkPolicy = field(default_factory=NetworkPolicy)
    preferred_fidelity: Fidelity = Fidelity.MEMORY
    capability_profile: CapabilityProfile = CapabilityProfile.DOCKER_DEFAULT
    # Settings only one driver understands; other drivers ignore them.
    driver_options: dict[str, str] = field(default_factory=dict)


class Isolation(str, Enum):
    CONTAINER = "container"
    USER_SPACE_KERNEL = "user_space_kernel"
    MICROVM = "microvm"
    NONE = "none"


class SuspendMode(str, Enum):
    # Freeze the processes and keep their memory.
    PAUSE = "pause"
    # Capture the state, then free memory and CPU.
    RELEASE = "release"


@dataclass
class Capabilities:
    """What a driver can do. The caller checks these before an optional call,
    so a driver never sees a call it did not advertise."""

    isolation: Isolation
    suspend_pause: bool = False
    suspend_release: bool = False
    # What a released sandbox keeps; set whenever suspend_release is.
    release_fidelity: Optional[Fidelity] = None
    # A released sandbox may come back on another host.
    resume_on_other_host: bool = False
    # A durable release survives the loss of the host.
    durable_suspend: bool = False
    snapshot: bool = False
    restore: bool = False
    # What a snapshot keeps; set whenever snapshot is.
    snapshot_fidelity: Optional[Fidelity] = None
    delete_snapshot: bool = False
    # The runtime passes stdin to a command itself, without a shell wrapper.
    exec_stdin_native: bool = False
    concurrent_execs: bool = True
    network_modes: list[NetworkMode] = field(default_factory=list)
    cpu_limit_enforced: bool = False
    memory_limit_enforced: bool = False
    # What the host must offer, such as "kvm" or "cgroup-v2".
    host_requirements: list[str] = field(default_factory=list)


class ErrorReason(str, Enum):
    CAPACITY_EXHAUSTED = "capacity_exhausted"
    TOO_LARGE = "too_large"
    INVALID_STATE = "invalid_state"
    SANDBOX_LOST = "sandbox_lost"
    TEMPLATE_NOT_READY = "template_not_ready"
    NOT_FOUND = "not_found"
    UNSUPPORTED = "unsupported"
    INVALID_SPEC = "invalid_spec"
    CONFLICT = "conflict"
    RUNTIME_UNAVAILABLE = "runtime_unavailable"


RETRYABLE = frozenset(
    {
        ErrorReason.CAPACITY_EXHAUSTED,
        ErrorReason.CONFLICT,
        ErrorReason.RUNTIME_UNAVAILABLE,
    }
)


class SandboxError(Exception):
    """A failed call. A command that runs and fails is a result, never this."""

    def __init__(self, reason: ErrorReason, message: str):
        super().__init__(f"{reason.value}: {message}")
        self.reason = reason
        self.message = message

    @property
    def retryable(self) -> bool:
        return self.reason in RETRYABLE
