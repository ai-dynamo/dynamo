# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run real Planner metrics and runtime export without a cluster or engine.

Only deployment discovery and engine startup are stubbed. Planner startup,
its Prometheus server, metric collectors, and the OTLP exporter are real.
"""

import os
from unittest.mock import AsyncMock, Mock, patch

import uvloop

from dynamo.planner.config.planner_config import PlannerConfig
from dynamo.planner.core.base import NativePlannerBase
from dynamo.planner.dynamo_host import DynamoPlannerHost
from dynamo.planner.environment.state import DeploymentState
from dynamo.planner.monitoring.traffic_metrics import Metrics
from dynamo.runtime import DistributedRuntime, dynamo_worker


@dynamo_worker()
async def parity_planner(runtime: DistributedRuntime):
    config = PlannerConfig.model_construct(
        namespace=os.environ.get("PLANNER_NAMESPACE", "parity"),
        mode="agg",
        environment="virtual",
        backend="vllm",
        prefill_engine_num_gpu=1,
        decode_engine_num_gpu=1,
        min_endpoint=1,
        max_gpu_budget=-1,
        ttft_ms=500.0,
        itl_ms=50.0,
        no_operation=True,
        metric_reporting_prometheus_port=int(os.environ["PLANNER_PROMETHEUS_PORT"]),
        live_dashboard_port=0,
        control_api_port=0,
        report_interval_hours=None,
        load_predictor="constant",
    )
    state = DeploymentState()
    state.prefill.num_gpus = 1
    state.decode.num_gpus = 1
    environment = Mock()
    environment.initialize = AsyncMock()
    environment.shutdown = AsyncMock()
    environment.deployment_state.return_value = state
    environment.runtime_namespace.return_value = config.namespace
    environment.metrics_state.return_value = Metrics()
    planner = NativePlannerBase(
        runtime, config, environment, DynamoPlannerHost(runtime)
    )
    with patch.object(planner, "_bootstrap_engine_plugins_if_needed", AsyncMock()):
        await planner._async_init()
    planner.prometheus_metrics.engine_queued_prefill_tokens.labels(
        worker_id="parity-worker", dp_rank="0"
    ).set(7)
    try:
        await runtime.endpoint(f"{config.namespace}.Planner.generate").serve_endpoint(
            generate
        )
    finally:
        await planner._shutdown_runtime()


async def generate(request):
    yield {"echo": request}


if __name__ == "__main__":
    uvloop.run(parity_planner())
