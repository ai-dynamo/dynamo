# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dynamo's ``RetuneExtension``; the module itself implements the interface."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Optional

from dynamo.planner.retune import validation
from dynamo.planner.retune.domains import parse_retune_section

if TYPE_CHECKING:
    from dynamo.planner.config.planner_config import PlannerConfig
    from dynamo.planner.core.types import RetuneInputs, WorkerCapabilities
    from dynamo.planner.plugins.clock import Clock
    from dynamo.planner.plugins.orchestrator.engine_adapter import RetuneHooks
    from dynamo.planner.retune.controller import RetuneController


def validate_section(section: str, value: dict[str, Any]) -> None:
    parse_retune_section(section, value)  # type: ignore[call-overload]


def validate(config: PlannerConfig) -> None:
    validation.validate(config)


def build_controller(
    config: PlannerConfig,
    inputs: RetuneInputs,
    capabilities: WorkerCapabilities,
    clock: Clock,
    scale_interval_s: float,
    *,
    hooks: Optional[RetuneHooks] = None,
    generation: int = 0,
    executor: Optional[ThreadPoolExecutor] = None,
) -> RetuneController:
    # Imported on use: the controller pulls in the sweep workers and the replay
    # API, whose planner host imports the engine that calls this.
    from dynamo.planner.retune.controller import RetuneController

    if hooks is None:
        return RetuneController(config, inputs, capabilities, clock, scale_interval_s)
    return RetuneController(
        config,
        inputs,
        capabilities,
        clock,
        scale_interval_s,
        sweep_fn=hooks.sweep_fn,
        launch_gate=hooks.launch_gate,
        harvest_allowed=hooks.harvest_allowed,
        generation=generation,
        executor=executor,
    )
