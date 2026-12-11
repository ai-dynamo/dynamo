# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""vLLM InstrumentedScheduler subclass emitting per-request work-step telemetry."""

from __future__ import annotations

from dynamo.vllm.instrumented_scheduler import InstrumentedScheduler
from dynamo.vllm.schedulers.work_step_telemetry import WorkStepTelemetryMixin


class WorkStepTelemetryScheduler(WorkStepTelemetryMixin, InstrumentedScheduler):
    """InstrumentedScheduler subclass with opt-in per-request work-step telemetry.

    Selecting this class via ``--scheduler-cls`` (or setting
    ``DYN_ENABLE_REQUEST_WORK_STEPS=1``) preserves all ``InstrumentedScheduler``
    capabilities (FPM, benchmark mode) while publishing per-request work steps
    without altering scheduling order.
    """
