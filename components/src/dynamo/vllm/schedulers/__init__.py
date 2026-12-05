# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Composable vLLM scheduler extensions (telemetry and runtime control)."""

from dynamo.vllm.schedulers.program_control import (
    ENV_ENABLE_PROGRAM_CONTROL,
    ENV_PROGRAM_CONTROL_ENDPOINT,
    ProgramControlReceiver,
    program_control_enabled,
)
from dynamo.vllm.schedulers.work_step_telemetry import (
    DEFAULT_WORK_STEPS_PORT,
    ENV_ENABLE_WORK_STEPS,
    ENV_WORK_STEPS_PORT,
    WorkStepTelemetryCollector,
    work_steps_enabled,
)

__all__ = [
    "DEFAULT_WORK_STEPS_PORT",
    "ENV_ENABLE_PROGRAM_CONTROL",
    "ENV_ENABLE_WORK_STEPS",
    "ENV_PROGRAM_CONTROL_ENDPOINT",
    "ENV_WORK_STEPS_PORT",
    "ProgramControlReceiver",
    "WorkStepTelemetryCollector",
    "program_control_enabled",
    "work_steps_enabled",
]
