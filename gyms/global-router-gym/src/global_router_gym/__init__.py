# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scenario-driven evaluation framework for NVIDIA Dynamo Global Router."""

from global_router_gym.loaders import (
    dump_eval_report,
    load_execution_target,
    load_scenario,
)
from global_router_gym.schema import (
    SCHEMA_VERSION,
    EvalReport,
    ExecutionTarget,
    ScenarioSpec,
)
from global_router_gym.validation import (
    CapabilityError,
    ValidationResult,
    validate_scenario,
    validate_scenario_for_target,
)

__all__ = [
    "SCHEMA_VERSION",
    "CapabilityError",
    "EvalReport",
    "ExecutionTarget",
    "ScenarioSpec",
    "ValidationResult",
    "dump_eval_report",
    "load_execution_target",
    "load_scenario",
    "validate_scenario",
    "validate_scenario_for_target",
]
