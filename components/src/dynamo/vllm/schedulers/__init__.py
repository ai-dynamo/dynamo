# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Composable vLLM scheduler subclasses (telemetry and runtime control)."""

from __future__ import annotations

from typing import Any

from dynamo.vllm.schedulers.work_step_telemetry import (
    DEFAULT_WORK_STEPS_PORT,
    ENV_ENABLE_WORK_STEPS,
    ENV_WORK_STEPS_PORT,
    WorkStepTelemetryCollector,
    WorkStepTelemetryMixin,
    work_steps_enabled,
)

__all__ = [
    "DEFAULT_WORK_STEPS_PORT",
    "ENV_ENABLE_WORK_STEPS",
    "ENV_WORK_STEPS_PORT",
    "WorkStepTelemetryCollector",
    "WorkStepTelemetryMixin",
    "WorkStepTelemetryScheduler",
    "work_steps_enabled",
]


def __getattr__(name: str) -> Any:
    if name == "WorkStepTelemetryScheduler":
        from dynamo.vllm.schedulers.work_step_scheduler import (
            WorkStepTelemetryScheduler,
        )

        return WorkStepTelemetryScheduler
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
