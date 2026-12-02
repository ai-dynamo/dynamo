# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scenario-driven evaluation framework for NVIDIA Dynamo Global Router."""

from global_router_gym.aiperf_driver import CohortPlan, compile_cohort_plans
from global_router_gym.infra import (
    AwsCdkInfraAdapter,
    ExistingInfraAdapter,
    LocalProcessesInfraAdapter,
    ResolvedEnvironment,
    export_cdk_environment_config,
)
from global_router_gym.live_runner import run_live_scenario
from global_router_gym.loaders import (
    dump_eval_report,
    load_execution_target,
    load_scenario,
)
from global_router_gym.metrics import (
    GlobalFrontendDelta,
    GlobalFrontendMetricsSnapshot,
    diff_snapshots,
    parse_prometheus_text,
)
from global_router_gym.schema import (
    SCHEMA_VERSION,
    EvalReport,
    ExecutionTarget,
    ScenarioSpec,
)
from global_router_gym.scorecard import (
    RequestRecord,
    build_eval_report,
    format_report_summary,
)
from global_router_gym.trace_bridge import (
    bridge_jsonl_trace_to_agentic_mooncake,
    synthesize_agentic_mooncake_rows,
)
from global_router_gym.validation import (
    CapabilityError,
    ValidationResult,
    validate_scenario,
    validate_scenario_for_target,
)
from global_router_gym.virtual_runner import (
    compile_sim_config,
    run_virtual_scenario,
)

__all__ = [
    "SCHEMA_VERSION",
    "AwsCdkInfraAdapter",
    "CapabilityError",
    "CohortPlan",
    "EvalReport",
    "ExecutionTarget",
    "ExistingInfraAdapter",
    "GlobalFrontendDelta",
    "GlobalFrontendMetricsSnapshot",
    "LocalProcessesInfraAdapter",
    "RequestRecord",
    "ResolvedEnvironment",
    "ScenarioSpec",
    "ValidationResult",
    "bridge_jsonl_trace_to_agentic_mooncake",
    "build_eval_report",
    "compile_cohort_plans",
    "compile_sim_config",
    "diff_snapshots",
    "dump_eval_report",
    "export_cdk_environment_config",
    "format_report_summary",
    "load_execution_target",
    "load_scenario",
    "parse_prometheus_text",
    "run_live_scenario",
    "run_virtual_scenario",
    "synthesize_agentic_mooncake_rows",
    "validate_scenario",
    "validate_scenario_for_target",
]
