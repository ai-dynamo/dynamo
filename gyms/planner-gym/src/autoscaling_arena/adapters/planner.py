# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Builtin Dynamo Planner factory for the Arena's common engine seam."""

from __future__ import annotations

from dynamo.planner.config.planner_config import PlannerConfig
from dynamo.planner.core.engine_protocol import EngineProtocol
from dynamo.planner.core.perf_model import PlannerEnginePerfModel
from dynamo.planner.core.types import WorkerCapabilities
from dynamo.planner.plugins.clock import VirtualClock
from dynamo.planner.plugins.orchestrator.engine_adapter import OrchestratorEngineAdapter


def planner_engine_factory(
    config: PlannerConfig, capabilities: WorkerCapabilities
) -> EngineProtocol:
    """Build the builtin Planner engine on the replay's virtual clock."""

    return OrchestratorEngineAdapter(
        config,
        capabilities,
        clock=VirtualClock(),
        perf_model_factory=PlannerEnginePerfModel,
    )


__all__ = ["planner_engine_factory"]
