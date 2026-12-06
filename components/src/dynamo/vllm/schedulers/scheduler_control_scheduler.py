# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""vLLM InstrumentedScheduler subclass with live waiting-queue scheduler control."""

from __future__ import annotations

from dynamo.vllm.schedulers.scheduler_control import SchedulerControlMixin
from dynamo.vllm.schedulers.work_step_scheduler import WorkStepTelemetryScheduler


class SchedulerControlScheduler(SchedulerControlMixin, WorkStepTelemetryScheduler):
    """InstrumentedScheduler subclass with live priority control and work-step telemetry.

    Selecting this class via ``--scheduler-cls`` (or setting
    ``DYN_ENABLE_SCHEDULER_CONTROL=1``) inherits FPM, benchmark mode, and
    per-request work-step telemetry from ``WorkStepTelemetryScheduler`` /
    ``InstrumentedScheduler`` while applying live ``SetPriority`` waiting-queue
    re-ranking via ``SchedulerControlMixin``.
    """
