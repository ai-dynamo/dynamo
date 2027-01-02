# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Optional

from dynamo.planner.monitoring.worker_info import WorkerInfo


@dataclass(frozen=True)
class ComponentGPUShape:
    """Inference-engine GPU width and unique allocation per replica."""

    gpus_per_engine: int
    gpus_per_replica: int


@dataclass(frozen=True)
class ComponentPowerConfig:
    """Resolved per-role power facts for one worker component.

    The connector resolves it from the per-GPU power limit and the component's
    per-replica GPU total. ``watts_per_replica`` is the value the power-budget
    projection and clamp consume.
    """

    component_name: str
    role: str  # prefill | decode | worker
    gpu_power_limit_watts: int
    gpus_per_replica: int

    @property
    def watts_per_replica(self) -> int:
        return self.gpu_power_limit_watts * self.gpus_per_replica


@dataclass
class ReplicaState:
    active: int = 0
    expected: Optional[int] = None
    scaling: bool = False
    pending_startup: int = 0


@dataclass
class ComponentState:
    info: Optional[WorkerInfo] = None
    replicas: ReplicaState = field(default_factory=ReplicaState)
    num_gpus: Optional[int] = None
    gpus_per_replica: Optional[int] = None
    # DGD-owned per-GPU power cap (watts) and per-replica draw projected by the
    # operator in component status. Both are startup-static for the Planner
    # lifetime; DGD admission rejects power-limit changes, which require DGD
    # replacement and a new Planner. They stay None when power awareness is off.
    # ``num_gpus`` is the inference-engine width used by performance models;
    # ``gpus_per_replica`` is the unique allocation used by GPU-budget math.
    power_gpu_limit_watts: Optional[int] = None
    power_watts_per_replica: Optional[int] = None


@dataclass
class DeploymentState:
    prefill: ComponentState = field(default_factory=ComponentState)
    decode: ComponentState = field(default_factory=ComponentState)
    model_name: Optional[str] = None

    def clone(self) -> "DeploymentState":
        return deepcopy(self)
