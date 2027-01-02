# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in deployment contract for live managed allocation."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, model_validator

from dynamo.global_planner.allocation_policy import AllocationPolicy

# Match the operator's scalarAscendResource. Suffixes such as "-4c" denote
# partitions and cannot be charged as whole devices.
AcceleratorResource = Annotated[
    StrictStr,
    Field(
        pattern=(
            r"^(nvidia\.com/gpu|huawei\.com/("
            r"Ascend[0-9]{3,4}([A-Z]([0-9](-[0-9])?)?|DT)?|ascend-[0-9]{3,4}))$"
        )
    ),
]


class ManagedAcceleratorConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    accelerator_resource: AcceleratorResource = Field(
        default="nvidia.com/gpu",
        description="Exact whole-device resource name shared by all managed pools.",
    )
    hami_memory_per_device: StrictInt | None = Field(
        default=None,
        gt=0,
        description="HAMi memoryAllocatable for an exclusive Ascend device.",
    )

    @model_validator(mode="after")
    def _validate_hami_memory(self) -> "ManagedAcceleratorConfig":
        if (
            self.hami_memory_per_device is not None
            and not self.accelerator_resource.startswith("huawei.com/")
        ):
            raise ValueError("hami_memory_per_device requires an Ascend resource")
        return self


class ManagedAllocationConfig(ManagedAcceleratorConfig):
    policy: AllocationPolicy
    caller_namespaces: dict[StrictStr, StrictStr] = Field(
        description="Exact pool ID to authorized Local Planner Dynamo namespace."
    )
    poll_interval_seconds: float = Field(default=2.0, gt=0, allow_inf_nan=False)
    operation_timeout_seconds: float = Field(default=1800.0, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _validate_live_contract(self) -> "ManagedAllocationConfig":
        if self.caller_namespaces.keys() != {p.pool_id for p in self.policy.pools}:
            raise ValueError(
                "caller_namespaces must bind every configured pool exactly once"
            )
        if any(
            not value or value.strip() != value
            for value in self.caller_namespaces.values()
        ):
            raise ValueError("caller namespaces must be nonempty exact names")
        if any(p.min_replicas < 1 for p in self.policy.pools):
            raise ValueError(
                "live managed allocation requires a positive minimum for each pool"
            )
        if self.poll_interval_seconds >= self.operation_timeout_seconds:
            raise ValueError("poll interval must be shorter than the operation timeout")
        return self
