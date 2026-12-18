# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import logging
import math
import time
from dataclasses import dataclass
from typing import Any, Literal, Optional, TypeGuard

from dynamo.planner.config.planner_config import PlannerConfig
from dynamo.planner.core.live_signals import LiveSignals
from dynamo.planner.core.outcome_feedback import MAX_FEEDBACK_AGE_S
from dynamo.planner.core.types import TrafficObservation
from dynamo.planner.environment.interface import (
    DeploymentStateSource,
    RuntimeNamespaceSource,
)
from dynamo.planner.environment.metrics_provider.interface import TrafficMetricsProvider
from dynamo.planner.environment.state import DeploymentState
from dynamo.planner.monitoring.burst_signals import PrometheusSignalFeeder
from dynamo.planner.monitoring.traffic_metrics import Metrics, PrometheusAPIClient

logger = logging.getLogger(__name__)


def _measured(length: Optional[float]) -> TypeGuard[float]:
    """Whether an average request length was measured: a window in which no
    request ended has none (NaN), and an idle one is read as 0."""
    return length is not None and math.isfinite(length) and length > 0


@dataclass(frozen=True)
class _QueryContext:
    model_name: str
    namespace: str
    backend: str
    component_name: Optional[str]
    endpoint: Optional[str]


class PrometheusTrafficProvider(TrafficMetricsProvider):
    def __init__(
        self,
        *,
        config: PlannerConfig,
        state_source: DeploymentStateSource,
        metrics_state: Metrics,
        namespace_source: Optional[RuntimeNamespaceSource] = None,
    ) -> None:
        self._collection_lock = asyncio.Lock()
        self._collection_task: Optional[asyncio.Task[Any]] = None
        # Feeder of the frontend series the burst_scaling options read;
        # built on first use.
        self._signal_feeder: Optional[PrometheusSignalFeeder] = None
        # The request lengths (input, output) a whole-fleet policy was last
        # given as measured; 0 before any were.
        self._request_lengths = (0.0, 0.0)
        self.config = config
        self.state_source = state_source
        self.metrics_state = metrics_state
        self.namespace_source = namespace_source
        self.prometheus_traffic_client = PrometheusAPIClient(
            config.metric_pulling_prometheus_endpoint,
            config.namespace,
            metrics_source=config.throughput_metrics_source,
            bearer_token=config.metric_pulling_prometheus_token,
            bearer_token_file=config.metric_pulling_prometheus_token_file,
            ssl_verify=config.metric_pulling_prometheus_ssl_verify,
            extra_query_params=config.metric_pulling_prometheus_extra_query_params,
            ca_bundle=config.metric_pulling_prometheus_ca_bundle,
            request_timeout_seconds=(
                config.metric_pulling_prometheus_request_timeout_seconds
            ),
        )
        if config.throughput_metrics_source == "router":
            self.prometheus_traffic_client.warn_if_router_not_scraped()

    async def collect_traffic(self) -> Optional[TrafficObservation]:
        duration_s = self.config.throughput_adjustment_interval_seconds
        m = self.metrics_state
        # The completed count of an earlier pull does not describe this one.
        m.completed_req = None
        result = await self._collect_metrics(f"{duration_s}s", scope="traffic")
        if result is None:
            return None
        m.ttft = result.ttft
        m.itl = result.itl
        m.num_req = result.num_req
        m.request_duration = result.request_duration
        m.completed_req = result.completed_req
        m.traffic_window_s = duration_s
        m.isl = result.isl
        m.osl = result.osl
        m.kv_hit_rate = result.kv_hit_rate
        m.accept_length = result.accept_length

        normalized_idle_metrics = m.normalize_idle_nans()
        if normalized_idle_metrics:
            logger.info(
                "Zero traffic observed; treating undefined averages as 0: %s",
                ", ".join(normalized_idle_metrics),
            )

        policy = self.config.fleet_policy()
        reads_series = (
            policy is not None and getattr(self.config, policy).feedback == "frontend"
        )
        num_req, isl, osl = m.num_req, m.isl, m.osl
        if reads_series:
            # The policy counts its requests on the frontend series and reads
            # its latencies from its feedback: of this pull it needs the
            # request lengths. An undefined ITL, which a window of one-token
            # responses has, does not make them unusable. A window in which
            # no request ended has no lengths: the requests that started in
            # it are still counted, with the lengths that were last measured.
            num_req = None
            last_isl, last_osl = self._request_lengths
            isl = isl if _measured(isl) else last_isl
            osl = osl if _measured(osl) else last_osl
            self._request_lengths = (isl, osl)
        elif isl is None or osl is None or num_req is None or not m.is_valid():
            logger.info("Metrics contain None or NaN values, skipping")
            return None

        hit_rate_str = f"{m.kv_hit_rate:.3f}" if m.kv_hit_rate is not None else "n/a"
        accept_length_str = (
            f"{m.accept_length:.3f}" if m.accept_length is not None else "n/a"
        )
        if m.num_req is None:
            logger.info(
                "Observed num_req: n/a isl: %.2f osl: %.2f kv_hit_rate: %s "
                "accept_length: %s",
                isl,
                osl,
                hit_rate_str,
                accept_length_str,
            )
        else:
            logger.info(
                "Observed num_req: %.2f isl: %.2f osl: %.2f kv_hit_rate: %s "
                "accept_length: %s",
                m.num_req,
                isl,
                osl,
                hit_rate_str,
                accept_length_str,
            )

        window_s: float = duration_s
        if policy is not None and reads_series:
            started = self._started_in_policy_interval(policy)
            if started is None:
                logger.info(
                    "The frontend series hold no scrape of the last %g s; %s "
                    "has no request count for this tick",
                    MAX_FEEDBACK_AGE_S,
                    policy,
                )
                return None
            num_req, window_s = started
            logger.info(
                "Requests started in the last %.0f s of the frontend series, "
                "for %s: %.0f",
                window_s,
                policy,
                num_req,
            )
        if num_req is None:
            return None

        return TrafficObservation(
            duration_s=window_s,
            num_req=num_req,
            isl=isl,
            osl=osl,
            kv_hit_rate=m.kv_hit_rate,
            accept_length=m.accept_length,
        )

    def _started_in_policy_interval(self, policy: str) -> Optional[tuple[float, float]]:
        """(requests started, seconds) over the interval a whole-fleet policy
        decides at, read from the frontend series.

        The pull above is PromQL increases over the throughput loop's window,
        180 s by default: a policy that decides every few seconds would read
        a burst spread over that window, where replay hands it the requests
        of its own interval. A PromQL range of that interval holds too few
        samples to evaluate. The frontend series count the started requests
        scrape by scrape; they were read at the start of this tick.

        None while no scrape is readable, and while the newest one is older
        than the feedback a policy accepts: series that stopped being fed
        still hold their last scrapes, which are not this interval's."""
        feeder = self._signal_feeder
        if feeder is None:
            return None
        signals = feeder.signals
        newest_scrape_s = signals.read_at_s - signals.readable_lag_s
        age_s = signals.time_of_read(time.time()) - newest_scrape_s
        if age_s > MAX_FEEDBACK_AGE_S + 1e-6:
            return None
        interval_s = getattr(self.config, policy).adjustment_interval_seconds
        return signals.started_over(interval_s)

    async def _collect_metrics(
        self, interval_str: str, *, scope: Literal["traffic", "kv", "accept_length"]
    ) -> Optional[Metrics]:
        async with self._collection_lock:
            # Cancellation cannot stop Requests in a thread. Wait for the previous
            # batch before reusing its session, even if its caller was cancelled.
            if self._collection_task is not None:
                await asyncio.wait({self._collection_task})
            context = self._query_context()
            if context is None:
                logger.info("Model name is not available, skipping traffic collection")
                return None
            task = asyncio.create_task(
                asyncio.to_thread(
                    self._query_metrics, interval_str, context, scope=scope
                )
            )
            self._collection_task = task
            # Retrieve failures even when the caller abandons the shielded task.
            task.add_done_callback(self._collection_done)
            return await asyncio.shield(task)

    @staticmethod
    def _collection_done(task: asyncio.Task[Any]) -> None:
        if not task.cancelled():
            task.exception()

    async def refresh_live_signals(self) -> Optional[LiveSignals]:
        """Read the frontend series the ``burst_scaling`` options use up to
        now. None when no option needs them. A failed query leaves the
        series as they were; they turn stale and the options stand down."""
        if not self.config.reads_frontend_series():
            self._signal_feeder = None
            return None
        async with self._collection_lock:
            # As _collect_metrics: never share the session with a query that
            # is still running in a thread.
            if self._collection_task is not None:
                await asyncio.wait({self._collection_task})
            if self._signal_feeder is None:
                self._signal_feeder = PrometheusSignalFeeder(
                    self.config, self.prometheus_traffic_client.prom
                )
            feeder = self._signal_feeder
            model_name = self._model_name(self.state_source.deployment_state())
            task = asyncio.create_task(
                asyncio.to_thread(feeder.refresh, time.time(), model_name)
            )
            self._collection_task = task
            task.add_done_callback(self._collection_done)
            return await asyncio.shield(task)

    def _query_context(self) -> Optional[_QueryContext]:
        state = self.state_source.deployment_state()
        model_name = self._model_name(state)
        if model_name is None:
            return None
        decode_info = state.decode.info
        collect_accept = self.config.mode in ("disagg", "decode", "agg")
        return _QueryContext(
            model_name=model_name,
            namespace=self._runtime_namespace(),
            backend=self.config.backend,
            component_name=(
                decode_info.component_name if collect_accept and decode_info else None
            ),
            endpoint=decode_info.endpoint if collect_accept and decode_info else None,
        )

    def _query_metrics(
        self,
        interval_str: str,
        context: _QueryContext,
        *,
        scope: Literal["traffic", "kv", "accept_length"],
    ) -> Metrics:
        # Only local results and the synchronous client are accessed off-loop.
        m = Metrics()
        if scope == "traffic":
            ttft = self.prometheus_traffic_client.get_avg_time_to_first_token(
                interval_str, context.model_name
            )
            m.ttft = ttft * 1000 if ttft is not None else None
            itl = self.prometheus_traffic_client.get_avg_inter_token_latency(
                interval_str, context.model_name
            )
            m.itl = itl * 1000 if itl is not None else None
            m.num_req = self.prometheus_traffic_client.get_avg_request_count(
                interval_str, context.model_name
            )
            m.request_duration = (
                self.prometheus_traffic_client.get_avg_request_duration(
                    interval_str, context.model_name
                )
            )
            m.isl = self.prometheus_traffic_client.get_avg_input_sequence_tokens(
                interval_str, context.model_name
            )
            m.osl = self.prometheus_traffic_client.get_avg_output_sequence_tokens(
                interval_str, context.model_name
            )
            if self._reads_request_flow():
                # For TickInput.request_flow; an unknown count leaves it unset.
                m.completed_req = (
                    self.prometheus_traffic_client.get_completed_request_count(
                        interval_str, context.model_name
                    )
                )
        if scope != "accept_length":
            m.kv_hit_rate = self.prometheus_traffic_client.get_avg_kv_hit_rate(
                interval_str, context.model_name, namespace=context.namespace
            )
        m.accept_length = self._query_accept_length(interval_str, context)

        return m

    def _reads_request_flow(self) -> bool:
        """A load gate that reads the request flow is on (the in-flight veto
        or the scale-down spacing): only then is the completed count queried."""
        return (
            self.config.load_scale_down_min_completion_ratio is not None
            or self.config.load_scale_down_spacing_request_factor > 0
        )

    async def collect_accept_length(self, interval_str: str) -> Optional[float]:
        """Collect accept length without overlapping other Prometheus queries."""
        result = await self._collect_metrics(interval_str, scope="accept_length")
        return result.accept_length if result is not None else None

    def _query_accept_length(
        self, interval_str: str, context: _QueryContext
    ) -> Optional[float]:
        if not context.component_name or not context.endpoint:
            return None
        return self.prometheus_traffic_client.get_avg_spec_decode_accept_length(
            interval_str,
            context.backend,
            context.component_name,
            context.model_name,
            namespace=context.namespace,
            endpoint_name=context.endpoint,
        )

    async def collect_kv_hit_rate_observation(
        self, duration_s: float
    ) -> Optional[TrafficObservation]:
        if duration_s <= 0:
            return None

        interval_str = f"{int(duration_s)}s"
        result = await self._collect_metrics(interval_str, scope="kv")
        if result is None:
            return None
        hit_rate = result.kv_hit_rate
        accept_length = result.accept_length
        self.metrics_state.kv_hit_rate = hit_rate
        self.metrics_state.accept_length = accept_length
        hit_rate_str = f"{hit_rate:.3f}" if hit_rate is not None else "n/a"
        accept_length_str = (
            f"{accept_length:.3f}" if accept_length is not None else "n/a"
        )
        logger.info(
            "Observed kv_hit_rate over %s: %s; accept_length: %s",
            interval_str,
            hit_rate_str,
            accept_length_str,
        )
        return TrafficObservation(
            duration_s=duration_s,
            num_req=0.0,
            isl=0.0,
            osl=0.0,
            kv_hit_rate=hit_rate,
            accept_length=accept_length,
        )

    @staticmethod
    def _model_name(state: DeploymentState) -> Optional[str]:
        if state.model_name:
            return state.model_name
        if state.decode.info is not None and state.decode.info.model_name:
            return state.decode.info.model_name
        if state.prefill.info is not None and state.prefill.info.model_name:
            return state.prefill.info.model_name
        return None

    def _runtime_namespace(self) -> str:
        if self.namespace_source is None:
            return self.config.namespace
        return self.namespace_source.runtime_namespace() or self.config.namespace
