# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How the live Planner brings the ``burst_scaling`` series to the engine."""

from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from dynamo.planner.config.planner_config import PlannerConfig
from dynamo.planner.core.base import NativePlannerBase
from dynamo.planner.core.live_signals import LiveSignals
from dynamo.planner.environment.base import PlannerEnvironmentImpl
from dynamo.planner.environment.metrics_provider.prometheus_traffic_provider import (
    PrometheusTrafficProvider,
)
from dynamo.planner.environment.state import DeploymentState
from dynamo.planner.monitoring.traffic_metrics import Metrics

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]

_CLIENT = (
    "dynamo.planner.environment.metrics_provider."
    "prometheus_traffic_provider.PrometheusAPIClient"
)


def _config(burst: Optional[dict[str, Any]] = None) -> PlannerConfig:
    return PlannerConfig.model_validate(
        {
            "namespace": "base-ns",
            "backend": "vllm",
            "mode": "agg",
            "optimization_target": "sla",
            "ttft_ms": 500.0,
            "itl_ms": 50.0,
            "throughput_metrics_source": "frontend",
            "burst_scaling": burst or {},
        }
    )


def _provider(config: PlannerConfig):
    client_patch = patch(_CLIENT)
    client_class = client_patch.start()
    source = MagicMock()
    source.deployment_state.return_value = DeploymentState(model_name="Qwen/Qwen3")
    provider = PrometheusTrafficProvider(
        config=config, state_source=source, metrics_state=Metrics()
    )
    return provider, client_class.return_value.prom, client_patch


@pytest.mark.asyncio
async def test_provider_reads_the_series_with_one_feeder():
    provider, prom, client_patch = _provider(
        _config({"load": {"scale_down_floor": True}})
    )
    prom.custom_query_range.return_value = []
    try:
        first = await provider.refresh_live_signals()
        second = await provider.refresh_live_signals()
    finally:
        client_patch.stop()

    assert isinstance(first, LiveSignals)
    assert second is first  # the counters' last levels live in the feeder
    query = prom.custom_query_range.call_args.kwargs["query"]
    assert 'dynamo_namespace="base-ns"' in query
    assert prom.custom_query_range.call_args.kwargs["step"] == "5s"


@pytest.mark.asyncio
async def test_provider_reads_nothing_while_no_option_needs_the_series():
    provider, prom, client_patch = _provider(_config())
    try:
        assert await provider.refresh_live_signals() is None
    finally:
        client_patch.stop()
    prom.custom_query_range.assert_not_called()


@pytest.mark.asyncio
async def test_environment_delegates_to_its_traffic_provider():
    signals = object()
    with_series = SimpleNamespace(
        traffic_provider=SimpleNamespace(
            refresh_live_signals=AsyncMock(return_value=signals)
        )
    )
    without = SimpleNamespace(traffic_provider=SimpleNamespace())
    assert await PlannerEnvironmentImpl.refresh_live_signals(with_series) is signals
    assert await PlannerEnvironmentImpl.refresh_live_signals(without) is None


def _planner(burst: Optional[dict[str, Any]], refresh: AsyncMock) -> SimpleNamespace:
    environment = SimpleNamespace(refresh_live_signals=refresh)
    return SimpleNamespace(config=_config(burst), environment=environment)


@pytest.mark.asyncio
async def test_tick_hands_the_refreshed_series_to_the_engine():
    signals = object()
    refresh = AsyncMock(return_value=signals)
    engine = MagicMock()
    planner = _planner({"load": {"observed_latency": True}}, refresh)

    await NativePlannerBase._refresh_live_signals(planner, engine)

    engine.attach_live_signals.assert_called_once_with(signals)


@pytest.mark.asyncio
async def test_tick_detaches_the_series_while_every_option_is_off():
    refresh = AsyncMock()
    engine = MagicMock()

    await NativePlannerBase._refresh_live_signals(_planner(None, refresh), engine)

    refresh.assert_not_awaited()
    engine.attach_live_signals.assert_called_once_with(None)


@pytest.mark.asyncio
async def test_failed_refresh_keeps_the_tick_and_the_previous_series():
    refresh = AsyncMock(side_effect=RuntimeError("prometheus is down"))
    engine = MagicMock()
    planner = _planner({"load": {"observed_latency": True}}, refresh)

    await NativePlannerBase._refresh_live_signals(planner, engine)

    engine.attach_live_signals.assert_not_called()


@pytest.mark.asyncio
async def test_engine_without_the_hook_is_left_alone():
    refresh = AsyncMock()
    engine = SimpleNamespace()
    planner = _planner({"load": {"observed_latency": True}}, refresh)

    await NativePlannerBase._refresh_live_signals(planner, engine)

    refresh.assert_not_awaited()
