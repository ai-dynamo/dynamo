# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import math
import re
import typing
from dataclasses import dataclass
from typing import Dict, Optional

from prometheus_api_client import PrometheusApiClientException, PrometheusConnect
from pydantic import BaseModel, ValidationError
from requests import ConnectionError as RequestsConnectionError
from requests import Timeout as RequestsTimeout

from dynamo import prometheus_names
from dynamo.planner.core.types import RequestFlowObservation
from dynamo.runtime.logging import configure_dynamo_logging


class _BearerTokenFileAuth:
    """Auth callable that re-reads a bearer token from disk on every request.

    Assigned to requests.Session.auth. Any callable that takes a PreparedRequest
    and returns it qualifies — no AuthBase subclass required.
    Useful for rotating tokens (Kubernetes projected ServiceAccount tokens).
    """

    def __init__(self, path: str) -> None:
        self._path = path

    def __call__(self, request):  # type: ignore[override]
        with open(self._path) as f:
            token = f.read().strip()
        request.headers["Authorization"] = f"Bearer {token}"
        return request


configure_dynamo_logging()
logger = logging.getLogger(__name__)


@dataclass
class Metrics:
    ttft: Optional[float] = None
    itl: Optional[float] = None
    num_req: Optional[float] = None
    isl: Optional[float] = None
    osl: Optional[float] = None
    request_duration: Optional[float] = None
    p_load: Optional[float] = None
    d_load: Optional[float] = None
    kv_hit_rate: Optional[float] = None
    accept_length: Optional[float] = None
    # Requests that completed over the last full traffic pull and the length
    # of the window that pull covered, in seconds; None when unknown.
    completed_req: Optional[float] = None
    traffic_window_s: Optional[float] = None

    def request_flow(self, end_s: float) -> Optional[RequestFlowObservation]:
        """Requests that arrived and completed over the last traffic window,
        which ended at ``end_s``; None when a count or the window is unknown.
        The latency and length averages are not needed: a window in which
        requests arrived and none completed has a flow."""
        arrivals, completions = self.num_req, self.completed_req
        window_s = self.traffic_window_s
        if arrivals is None or completions is None or window_s is None:
            return None
        if not (math.isfinite(arrivals) and math.isfinite(completions)):
            return None
        duration = self.request_duration
        return RequestFlowObservation(
            duration_s=window_s,
            arrivals=arrivals,
            completions=completions,
            mean_request_duration_s=(
                duration
                if duration is not None and math.isfinite(duration) and duration > 0
                else None
            ),
            end_s=end_s,
        )

    def normalize_idle_nans(self) -> list[str]:
        """Replace undefined averages only for a confirmed idle window."""
        if self.num_req != 0:
            return []

        normalized: list[str] = []
        for field_name in ("ttft", "itl", "isl", "osl", "request_duration"):
            value = getattr(self, field_name)
            if value is not None and math.isnan(value):
                setattr(self, field_name, 0.0)
                normalized.append(field_name)
        return normalized

    def is_valid(self) -> bool:
        """Check if all required metrics are valid (not None and not NaN)."""
        required = [
            self.ttft,
            self.itl,
            self.isl,
            self.osl,
            self.num_req,
            self.request_duration,
        ]
        return all(v is not None and not math.isnan(v) for v in required)


class FrontendMetric(BaseModel):
    container: typing.Optional[str] = None
    dynamo_namespace: typing.Optional[str] = None
    endpoint: typing.Optional[str] = None
    instance: typing.Optional[str] = None
    job: typing.Optional[str] = None
    model: typing.Optional[str] = None
    namespace: typing.Optional[str] = None
    pod: typing.Optional[str] = None


class FrontendMetricContainer(BaseModel):
    metric: FrontendMetric
    value: typing.Tuple[float, float]  # [timestamp, value]


_RE2_REGEX_METACHARS = re.compile(r"([\\.+*?()|\[\]{}^$])")


def _escape_label_regex(value: str) -> str:
    """Escape a label value for use inside a PromQL ``=~`` regex.

    Only RE2 metacharacters are escaped. ``re.escape`` is not usable here: it
    also escapes ``-``, which Prometheus's RE2 parser rejects
    ("unknown escape sequence U+002D '-'").
    """
    return _RE2_REGEX_METACHARS.sub(r"\\\1", value)


class PrometheusAPIClient:
    def __init__(
        self,
        url: str,
        dynamo_namespace: str,
        metrics_source: str = "frontend",
        bearer_token: Optional[str] = None,
        bearer_token_file: Optional[str] = None,
        ssl_verify: bool = False,
        extra_query_params: Optional[Dict[str, str]] = None,
        ca_bundle: Optional[str] = None,
        request_timeout_seconds: float = 10.0,
    ):
        self.prom = PrometheusConnect(
            url=url,
            disable_ssl=not ssl_verify,
            retry=0,
            # prometheus-api-client annotates this as int but forwards it unchanged
            # to Requests, which supports floating-point timeouts.
            timeout=request_timeout_seconds,  # type: ignore[arg-type]
        )
        if bearer_token:
            self.prom._session.headers["Authorization"] = f"Bearer {bearer_token}"
        if bearer_token_file:
            self.prom._session.auth = _BearerTokenFileAuth(bearer_token_file)
        if extra_query_params:
            self.prom._session.params = dict(extra_query_params)
        if ca_bundle:
            self.prom._session.verify = ca_bundle
        self.dynamo_namespace = dynamo_namespace
        self.metrics_source = metrics_source  # "frontend" | "router"

    def _frontend_metric_name(self, metric_name: str) -> str:
        if metric_name.startswith(prometheus_names.name_prefix.FRONTEND):
            return metric_name
        return f"{prometheus_names.name_prefix.FRONTEND}_{metric_name}"

    def _sum_frontend_metric(self, result, model_name: str) -> Optional[float]:
        if not result:
            return None

        metrics_containers = parse_frontend_metric_containers(result)
        total = 0.0
        matched = False
        for container in metrics_containers:
            # Frontend lowercases model names in Prometheus labels.
            if (
                container.metric.model
                and container.metric.model.lower() == model_name.lower()
                and container.metric.dynamo_namespace == self.dynamo_namespace
                and not math.isnan(container.value[1])
            ):
                matched = True
                total += container.value[1]
        return total if matched else None

    def _get_average_metric(
        self,
        full_metric_name: str,
        interval: str,
        operation_name: str,
        model_name: Optional[str] = None,
    ) -> float:
        """Query average histogram metric.

        When model_name is None (router source): queries aggregate metrics via
        sum(increase(metric_sum[interval])) / sum(increase(metric_count[interval])),
        filtered by dynamo_namespace. DYN_NAMESPACE uses dashes but Prometheus labels
        use underscores, so dashes are normalized before building the PromQL filter.

        When model_name is provided (frontend source): queries per-model metrics
        by summing histogram increases per model and dynamo_namespace before
        dividing. The dynamo_frontend_ prefix is prepended automatically if absent.

        Returns:
            Average metric value, or 0 if no data/error.
        """
        try:
            if model_name is None:
                # Router aggregate path: filter by dynamo_namespace so each pool
                # planner only reads its own LocalRouter's metrics.
                # dynamo_component_router_* metrics are registered via MetricsHierarchy
                # which auto-injects dynamo_namespace with underscores (e.g.
                # "darfeen_dynamo_cloud_gp_prefill_1"). DYN_NAMESPACE uses dashes, so
                # normalize before building the PromQL filter.
                ns = self.dynamo_namespace.replace("-", "_")
                ns_filter = f'{prometheus_names.labels.NAMESPACE}="{ns}"'
                query = (
                    f"sum(increase({full_metric_name}_sum{{{ns_filter}}}[{interval}])) / "
                    f"sum(increase({full_metric_name}_count{{{ns_filter}}}[{interval}]))"
                )
                result = self.prom.custom_query(query=query)
                if not result:
                    logger.warning(
                        f"No prometheus metric data available for {full_metric_name}, use 0 instead"
                    )
                    return 0
                value = float(result[0]["value"][1])
                return 0 if math.isnan(value) else value
            else:
                # Frontend per-model path: filter by model and dynamo_namespace labels
                if not full_metric_name.startswith(
                    prometheus_names.name_prefix.FRONTEND
                ):
                    full_metric_name = (
                        f"{prometheus_names.name_prefix.FRONTEND}_{full_metric_name}"
                    )
                # Aggregate observations, not per-instance averages: idle
                # instances contribute zero count increases, and busy instances
                # retain their weight. Keep model/namespace labels for filtering.
                query = (
                    f"sum by (model, dynamo_namespace) (increase({full_metric_name}_sum[{interval}])) / "
                    f"sum by (model, dynamo_namespace) (increase({full_metric_name}_count[{interval}]))"
                )
                result = self.prom.custom_query(query=query)
                if not result:
                    logger.warning(
                        f"No prometheus metric data available for {full_metric_name}, use 0 instead"
                    )
                    return 0
                metrics_containers = parse_frontend_metric_containers(result)
                for container in metrics_containers:
                    # Frontend lowercases model names for Prometheus labels so we need to do case-insensitive comparison
                    if (
                        container.metric.model
                        and container.metric.model.lower() == model_name.lower()
                        and container.metric.dynamo_namespace == self.dynamo_namespace
                    ):
                        return container.value[1]
                logger.warning(
                    "No prometheus metric data available for %s with model %s "
                    "and dynamo namespace %s, use 0 instead",
                    full_metric_name,
                    model_name,
                    self.dynamo_namespace,
                )
                return 0
        except Exception as e:
            logger.error(f"Error getting {operation_name}: {e}")
            return 0

    def get_avg_inter_token_latency(self, interval: str, model_name: str):
        if self.metrics_source == "router":
            return self._get_average_metric(
                f"{prometheus_names.name_prefix.COMPONENT}_{prometheus_names.router.INTER_TOKEN_LATENCY_SECONDS}",
                interval,
                "avg inter token latency",
            )
        return self._get_average_metric(
            prometheus_names.frontend_service.INTER_TOKEN_LATENCY_SECONDS,
            interval,
            "avg inter token latency",
            model_name,
        )

    def get_avg_time_to_first_token(self, interval: str, model_name: str):
        if self.metrics_source == "router":
            return self._get_average_metric(
                f"{prometheus_names.name_prefix.COMPONENT}_{prometheus_names.router.TIME_TO_FIRST_TOKEN_SECONDS}",
                interval,
                "avg time to first token",
            )
        return self._get_average_metric(
            prometheus_names.frontend_service.TIME_TO_FIRST_TOKEN_SECONDS,
            interval,
            "avg time to first token",
            model_name,
        )

    def get_avg_request_duration(self, interval: str, model_name: str):
        if self.metrics_source == "router":
            # TODO: Replace work_handler.REQUEST_DURATION_SECONDS with
            #       prometheus_names.router.REQUEST_DURATION_SECONDS once
            #       RouterRequestMetrics in lib/router/host/src/metrics.rs
            #       registers dynamo_component_router_request_duration_seconds.
            #       Until then this queries a non-existent metric and returns 0,
            #       which causes throughput planning to see
            #       concurrency=0 (under-estimated), inflating replica recommendations.
            return self._get_average_metric(
                f"{prometheus_names.name_prefix.COMPONENT}_{prometheus_names.work_handler.REQUEST_DURATION_SECONDS}",
                interval,
                "avg request duration",
            )
        return self._get_average_metric(
            prometheus_names.frontend_service.REQUEST_DURATION_SECONDS,
            interval,
            "avg request duration",
            model_name,
        )

    def get_avg_request_count(self, interval: str, model_name: str):
        if self.metrics_source == "router":
            ns = self.dynamo_namespace.replace("-", "_")
            ns_filter = f'{prometheus_names.labels.NAMESPACE}="{ns}"'
            router_requests_started = (
                f"{prometheus_names.name_prefix.COMPONENT}_"
                f"{prometheus_names.router.REQUESTS_STARTED_TOTAL}"
            )
            router_requests_total = (
                f"{prometheus_names.name_prefix.COMPONENT}_"
                f"{prometheus_names.router.REQUESTS_TOTAL}"
            )
            admitted_or_completed_query = (
                "sum("
                f"increase({router_requests_started}{{{ns_filter}}}[{interval}]) "
                "or ignoring(__name__) "
                f"increase({router_requests_total}{{{ns_filter}}}[{interval}])"
                ")"
            )
            try:
                request_result = self.prom.custom_query(
                    query=admitted_or_completed_query
                )
                if request_result:
                    router_request_count = float(request_result[0]["value"][1])
                    if math.isfinite(router_request_count):
                        if router_request_count == 0:
                            # A completed-only series can hide requests still in flight.
                            completed_only = self.prom.custom_query(
                                query=(
                                    f"{router_requests_total}{{{ns_filter}}} "
                                    "unless ignoring(__name__) "
                                    f"increase({router_requests_started}{{{ns_filter}}}[{interval}])"
                                )
                            )
                            return None if completed_only else 0.0
                        return router_request_count
            except (
                PrometheusApiClientException,
                RequestsConnectionError,
                RequestsTimeout,
            ) as e:
                logger.warning(
                    "Error querying admitted router requests from %s; falling back to "
                    "completed request count from %s, which may underestimate demand: %s",
                    router_requests_started,
                    router_requests_total,
                    e,
                )
            except Exception:
                logger.exception("Unexpected error querying admitted router requests")
                raise
            else:
                logger.warning(
                    "No usable Prometheus metric data available for %s; falling back to "
                    "completed request count from %s, which may underestimate demand",
                    router_requests_started,
                    router_requests_total,
                )

            try:
                completed_query = (
                    f"sum(increase({router_requests_total}{{{ns_filter}}}[{interval}]))"
                )
                completed_result = self.prom.custom_query(query=completed_query)
                if not completed_result:
                    logger.warning(
                        "No Prometheus metric data available for %s; demand is unavailable",
                        router_requests_total,
                    )
                    return None
                router_completed_count = float(completed_result[0]["value"][1])
                return (
                    router_completed_count
                    if math.isfinite(router_completed_count)
                    and router_completed_count > 0
                    else None
                )
            except (
                PrometheusApiClientException,
                RequestsConnectionError,
                RequestsTimeout,
            ) as e:
                logger.error("Error getting completed router request count: %s", e)
                return None
            except Exception:
                logger.exception("Unexpected error parsing completed router requests")
                raise
        # This function follows a different query pattern than the other metrics:
        # use frontend-started requests so throughput planning sees offered load,
        # not only completed responses.
        try:
            requests_started_metric = self._frontend_metric_name(
                prometheus_names.frontend_service.REQUESTS_STARTED_TOTAL
            )
            started_res = self.prom.custom_query(
                query=f"increase({requests_started_metric}[{interval}])"
            )
            started_count = self._sum_frontend_metric(started_res, model_name)
            if started_count is not None:
                return started_count

            logger.warning(
                f"No prometheus metric data available for {requests_started_metric} "
                f"with model {model_name} and dynamo namespace "
                f"{self.dynamo_namespace}; falling back to completed request count"
            )

            requests_total_metric = self._frontend_metric_name(
                prometheus_names.frontend_service.REQUESTS_TOTAL
            )
            completed_res = self.prom.custom_query(
                query=f"increase({requests_total_metric}[{interval}])"
            )
            completed_count = self._sum_frontend_metric(completed_res, model_name)
            if completed_count is None:
                logger.warning(
                    "No prometheus metric data available for %s or %s with model "
                    "%s and dynamo namespace %s; demand is UNKNOWN, not zero",
                    requests_started_metric,
                    requests_total_metric,
                    model_name,
                    self.dynamo_namespace,
                )
                return None
            return (
                completed_count
                if math.isfinite(completed_count) and completed_count > 0
                else None
            )
        except Exception:
            # Never propagate: the tick loop catches only GPUShapeUnavailableError
            # (core/base.py:1042), so anything else here shuts the planner down.
            # An unreadable metric must degrade to unknown demand, not to no planner.
            logger.exception("Error getting avg request count; demand is UNKNOWN")
            return None

    def get_completed_request_count(
        self, interval: str, model_name: str
    ) -> Optional[float]:
        """Requests that completed over ``interval``, in any terminal status.

        None when the count is unknown: no matching series, the query
        failed, or its answer is malformed. Never raises.
        """
        try:
            if self.metrics_source == "router":
                ns = self.dynamo_namespace.replace("-", "_")
                ns_filter = f'{prometheus_names.labels.NAMESPACE}="{ns}"'
                router_requests_total = (
                    f"{prometheus_names.name_prefix.COMPONENT}_"
                    f"{prometheus_names.router.REQUESTS_TOTAL}"
                )
                result = self.prom.custom_query(
                    query=(
                        f"sum(increase({router_requests_total}{{{ns_filter}}}"
                        f"[{interval}]))"
                    )
                )
                completed = float(result[0]["value"][1]) if result else None
            else:
                requests_total_metric = self._frontend_metric_name(
                    prometheus_names.frontend_service.REQUESTS_TOTAL
                )
                result = self.prom.custom_query(
                    query=f"increase({requests_total_metric}[{interval}])"
                )
                completed = self._sum_frontend_metric(result, model_name)
        except (PrometheusApiClientException, OSError) as e:
            # OSError covers every Requests error and an unreadable bearer
            # token file.
            logger.warning("Error getting completed request count: %s", e)
            return None
        except (KeyError, IndexError, TypeError, ValueError) as e:
            logger.warning("Malformed completed request count response: %s", e)
            return None
        except Exception:
            # Never propagate: an exception of the traffic pull stops the
            # planner's tick loop, and this count is optional.
            logger.exception("Unexpected error getting completed request count")
            return None
        if completed is None or not math.isfinite(completed) or completed < 0:
            return None
        return completed

    def get_avg_input_sequence_tokens(self, interval: str, model_name: str):
        if self.metrics_source == "router":
            return self._get_average_metric(
                f"{prometheus_names.name_prefix.COMPONENT}_{prometheus_names.router.INPUT_SEQUENCE_TOKENS}",
                interval,
                "avg input sequence tokens",
            )
        return self._get_average_metric(
            prometheus_names.frontend_service.INPUT_SEQUENCE_TOKENS,
            interval,
            "avg input sequence tokens",
            model_name,
        )

    def get_avg_output_sequence_tokens(self, interval: str, model_name: str):
        if self.metrics_source == "router":
            return self._get_average_metric(
                f"{prometheus_names.name_prefix.COMPONENT}_{prometheus_names.router.OUTPUT_SEQUENCE_TOKENS}",
                interval,
                "avg output sequence tokens",
            )
        return self._get_average_metric(
            prometheus_names.frontend_service.OUTPUT_SEQUENCE_TOKENS,
            interval,
            "avg output sequence tokens",
            model_name,
        )

    def get_avg_kv_hit_rate(
        self, interval: str, model_name: str, namespace: Optional[str] = None
    ) -> Optional[float]:
        """Average predicted KV cache hit rate (0.0-1.0) from the router.

        The histogram lives on the router component, but it can be exposed on
        the frontend scrape endpoint when the frontend runs in KV router mode.
        Query the router component metric regardless of the traffic metrics
        source so deployments can keep frontend-sourced request/ISL/OSL metrics
        while still using router-sourced KV hit rate.

        Returns ``None`` (not ``0.0``) on missing data — Prometheus scrape
        gaps must not be confused with a real "no reuse" signal: the state
        machine treats a real ``0.0`` as a valid observation and would
        otherwise drag the predictor / sticky value down toward zero on
        every scrape failure. The caller's ``_clamp_kv_hit_rate(None)``
        falls back to no-discount behavior, which is the safe choice.
        """
        full_metric_name = (
            f"{prometheus_names.name_prefix.COMPONENT}_"
            f"{prometheus_names.router.KV_HIT_RATE}"
        )
        # Which namespace labels these series depends on which router publishes
        # them, and the planner is not told which one the deployment has. An
        # embedded KV router builds its metrics from the worker Component, so
        # they carry the worker suffix the operator injects. A standalone
        # LocalRouter registers under the base namespace and never receives that
        # suffix. Try the worker namespace first, then the base one, so both
        # topologies resolve without changing what the runtime emits.
        candidates = []
        if namespace:
            candidates.append(namespace)
        if self.dynamo_namespace not in candidates:
            candidates.append(self.dynamo_namespace)

        try:
            for candidate in candidates:
                ns = candidate.replace("-", "_")
                ns_filter = f'{prometheus_names.labels.NAMESPACE}="{ns}"'
                query = (
                    f"sum(increase({full_metric_name}_sum{{{ns_filter}}}[{interval}])) / "
                    f"sum(increase({full_metric_name}_count{{{ns_filter}}}[{interval}]))"
                )
                result = self.prom.custom_query(query=query)
                if not result:
                    # No series under this namespace. Try the next candidate.
                    continue
                value = float(result[0]["value"][1])
                # NaN means the series exist and the window was idle. That is an
                # answer, so stop here: falling through would read a different
                # router's traffic.
                return None if math.isnan(value) else value
            logger.info("No prometheus data for %s, returning None", full_metric_name)
            return None
        except (
            PrometheusApiClientException,
            RequestsConnectionError,
            RequestsTimeout,
        ) as e:
            logger.warning("Error getting avg kv hit rate: %s", e)
            return None
        except Exception:
            # A malformed response is a broken query contract, not missing data.
            # Reporting it as absent would silently suppress the KV discount.
            logger.exception("Unexpected error getting avg kv hit rate")
            raise

    @staticmethod
    def _quote_label_value(value: str) -> str:
        return value.replace("\\", "\\\\").replace('"', '\\"')

    def _engine_metric_filter(
        self,
        component_name: Optional[str],
        model_name: Optional[str],
        namespace: Optional[str] = None,
        endpoint_name: Optional[str] = None,
    ) -> str:
        """Build the label selector for directly scraped engine metric series.

        Sidecar direct scrape (DEP #16468) leaves engine series without
        ``dynamo_component`` or ``dynamo_endpoint`` labels, so the selector must
        not require them — doing so matches nothing. ``component_name`` and
        ``endpoint_name`` are accepted for call-site compatibility but do not
        appear in the selector.

        Runtime series sanitize the namespace value to underscores while
        relabeling keeps hyphens, and the value form is still undecided (DEP
        #16468 open question), so the namespace condition matches both forms.
        """
        metric_namespace = namespace or self.dynamo_namespace
        namespace_forms = list(
            dict.fromkeys((metric_namespace, metric_namespace.replace("-", "_")))
        )
        if len(namespace_forms) == 1:
            quoted_ns = self._quote_label_value(namespace_forms[0])
            namespace_filter = f'{prometheus_names.labels.NAMESPACE}="{quoted_ns}"'
        else:
            namespace_pattern = "|".join(
                _escape_label_regex(form) for form in namespace_forms
            )
            namespace_filter = (
                f'{prometheus_names.labels.NAMESPACE}=~"'
                f'{self._quote_label_value(namespace_pattern)}"'
            )
        filters = [namespace_filter]
        if model_name:
            filters.append(
                f'{prometheus_names.labels.MODEL}="{self._quote_label_value(model_name)}"'
            )
        return ",".join(filters)

    def _query_single_value(self, query: str, operation_name: str) -> Optional[float]:
        try:
            result = self.prom.custom_query(query=query)
            if not result:
                logger.info(f"No prometheus data for {operation_name}")
                return None
            value = float(result[0]["value"][1])
            return value if math.isfinite(value) else None
        except Exception as e:
            logger.warning(f"Error getting {operation_name}: {e}")
            return None

    def get_avg_spec_decode_accept_length(
        self,
        interval: str,
        backend: str,
        component_name: Optional[str],
        model_name: Optional[str],
        namespace: Optional[str] = None,
        endpoint_name: Optional[str] = None,
    ) -> Optional[float]:
        """Average spec-decode accept length from worker engine metrics.

        Returns tokens produced per decode forward, including the base token.
        Missing data returns ``None`` so callers can fall back to no discount.
        """
        selector = self._engine_metric_filter(
            component_name, model_name, namespace, endpoint_name
        )
        if backend == "vllm":
            accepted = (
                f"sum(rate(vllm:spec_decode_num_accepted_tokens_total"
                f"{{{selector}}}[{interval}]))"
            )
            drafts = (
                f"sum(rate(vllm:spec_decode_num_drafts_total"
                f"{{{selector}}}[{interval}]))"
            )
            return self._query_single_value(
                f"1 + ({accepted}) / ({drafts})",
                "vLLM spec decode accept length",
            )
        if backend == "sglang":
            return self._query_single_value(
                f"avg(avg_over_time(sglang:spec_accept_length"
                f"{{{selector}}}[{interval}]))",
                "SGLang spec decode accept length",
            )
        if backend == "trtllm":
            return self._query_single_value(
                f"avg(avg_over_time(trtllm_spec_decode_acceptance_length"
                f"{{{selector}}}[{interval}]))",
                "TRT-LLM spec decode accept length",
            )
        return None

    def warn_if_router_not_scraped(self) -> None:
        """Warn if Prometheus is not scraping any dynamo_component_router_* series.

        Called once at planner startup when throughput_metrics_source="router".
        Detects a missing or misconfigured PodMonitor early so the operator
        sees a clear warning rather than silent zero metrics.

        Uses absent() to check whether any dynamo_component_router_requests_total
        series exist for this namespace. MetricsHierarchy injects dynamo_namespace
        with underscores, so DYN_NAMESPACE dashes are normalized before the query.
        """
        try:
            metric = f"{prometheus_names.name_prefix.COMPONENT}_{prometheus_names.router.REQUESTS_TOTAL}"
            ns = self.dynamo_namespace.replace("-", "_")
            ns_filter = f'{prometheus_names.labels.NAMESPACE}="{ns}"'
            result = self.prom.custom_query(query=f"absent({metric}{{{ns_filter}}})")
            if result:
                logger.warning(
                    "[throughput_metrics_source=router] No '%s' series found "
                    "for namespace '%s' in Prometheus. "
                    "Router demand is unavailable until scraping is working. "
                    "Check: (1) PodMonitor 'dynamo-router' is installed in the operator namespace, "
                    "(2) LocalRouter pods have DYN_SYSTEM_PORT=9090, "
                    "(3) pods have label nvidia.com/metrics-enabled=true.",
                    metric,
                    ns,
                )
        except Exception as e:
            logger.warning(f"Could not check router scraping status: {e}")


def parse_frontend_metric_containers(
    result: list[dict],
) -> list[FrontendMetricContainer]:
    metrics_containers: list[FrontendMetricContainer] = []
    for res in result:
        try:
            metrics_containers.append(FrontendMetricContainer.model_validate(res))
        except ValidationError as e:
            logger.error(f"Error parsing frontend metric container: {e}")
            continue
    return metrics_containers
