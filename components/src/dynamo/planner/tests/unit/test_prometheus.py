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
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from prometheus_api_client import PrometheusApiClientException
from requests import ConnectionError as RequestsConnectionError

from dynamo import prometheus_names
from dynamo.planner.core.throughput_scaling import (
    PoolThroughput,
    ThroughputScalingMixin,
)
from dynamo.planner.monitoring.traffic_metrics import (
    FrontendMetric,
    FrontendMetricContainer,
    Metrics,
    PrometheusAPIClient,
    _escape_label_regex,
)

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]


class _FixedPrefillCapacity:
    def __init__(self, engine_rps: float):
        self.engine_rps = engine_rps

    def has_valid_engine_limits(self):
        return True

    def find_engine_capacity_rps(self, **kwargs):
        return SimpleNamespace(rps=self.engine_rps, ttft_ms=100.0, eligible=True)


class _ThroughputScalingHarness(ThroughputScalingMixin):
    def __init__(self, engine_rps: float):
        self._config = SimpleNamespace(
            ttft_ms=200.0,
            min_endpoint=1,
            prefill_min_endpoint=None,
            decode_min_endpoint=None,
            throughput_require_eligible_capacity=False,
            throughput_target_utilization=1.0,
        )
        self._throughput_pools = {"prefill": PoolThroughput()}
        self._prefill_regression = _FixedPrefillCapacity(engine_rps)
        self._diag_throughput_metadata_available = {}
        self._diag_throughput_reason = None
        self._diag_engine_rps_prefill = None


@pytest.fixture
def mock_prometheus_result():
    """Fixture providing mock prometheus result data for testing"""
    return [
        {
            "metric": {
                "container": "main",
                "dynamo_namespace": "different_namespace",
                "model": "different_model",
                "namespace": "dynamo-system",
            },
            "value": [1758857776.071, 10.5],
        },
        {
            "metric": {
                "container": "main",
                "dynamo_namespace": "target_namespace",
                "model": "target_model",
                "namespace": "dynamo-system",
            },
            "value": [1758857776.071, 42.7],
        },
        {
            "metric": {
                "container": "worker",
                "dynamo_namespace": "target_namespace",
                "model": "target_model",
                "namespace": "dynamo-system",
            },
            "value": [1758857776.071, 35.5],
        },
        {
            "metric": {
                "container": "sidecar",
                "dynamo_namespace": "target_namespace",
                "model": "target_model",
                "namespace": "dynamo-system",
            },
            "value": [30.0, 15.5],
        },
    ]


def test_frontend_metric_container_with_nan_value():
    test_data = {
        "metric": {
            "container": "main",
            "dynamo_namespace": "vllm-disagg-planner",
            "endpoint": "http",
            "instance": "10.244.2.163:8000",
            "job": "dynamo-system/dynamo-frontend",
            "model": "qwen/qwen3-0.6b",
            "namespace": "dynamo-system",
            "pod": "vllm-disagg-planner-frontend-865f84c49-6q7s5",
        },
        "value": [1758857776.071, "NaN"],
    }

    container = FrontendMetricContainer.model_validate(test_data)
    assert container.metric.container == "main"
    assert container.metric.dynamo_namespace == "vllm-disagg-planner"
    assert container.metric.endpoint == "http"
    assert container.metric.instance == "10.244.2.163:8000"
    assert container.metric.job == "dynamo-system/dynamo-frontend"
    assert container.metric.model == "qwen/qwen3-0.6b"
    assert container.metric.namespace == "dynamo-system"
    assert container.metric.pod == "vllm-disagg-planner-frontend-865f84c49-6q7s5"
    assert container.value[0] == 1758857776.071
    assert math.isnan(
        container.value[1]
    )  # becomes special float value that can't be asserted to itself

    test_data["value"][1] = 42.5  # type: ignore[index]
    container = FrontendMetricContainer.model_validate(test_data)
    assert container.value[1] == 42.5


def test_metrics_normalize_nan_averages_for_idle_window():
    metrics = Metrics(
        ttft=math.nan,
        itl=math.nan,
        num_req=0,
        isl=math.nan,
        osl=math.nan,
        request_duration=math.nan,
    )

    normalized = metrics.normalize_idle_nans()

    assert normalized == ["ttft", "itl", "isl", "osl", "request_duration"]
    assert metrics.is_valid()
    assert metrics.ttft == 0
    assert metrics.itl == 0
    assert metrics.isl == 0
    assert metrics.osl == 0
    assert metrics.request_duration == 0


def test_metrics_keep_nan_averages_invalid_with_traffic():
    metrics = Metrics(
        ttft=math.nan,
        itl=math.nan,
        num_req=1,
        isl=math.nan,
        osl=math.nan,
        request_duration=math.nan,
    )

    assert metrics.normalize_idle_nans() == []
    assert not metrics.is_valid()


def test_metrics_keep_missing_idle_averages_invalid():
    metrics = Metrics(
        ttft=None,
        itl=math.nan,
        num_req=0,
        isl=math.nan,
        osl=math.nan,
        request_duration=math.nan,
    )

    assert metrics.normalize_idle_nans() == [
        "itl",
        "isl",
        "osl",
        "request_duration",
    ]
    assert not metrics.is_valid()


def test_frontend_metric_with_partial_data():
    """Test FrontendMetric with partial data (optional fields)"""
    test_data = {
        "container": "main",
        "model": "qwen/qwen3-0.6b",
        "namespace": "dynamo-system",
    }

    metric = FrontendMetric.model_validate(test_data)

    # Assert provided fields
    assert metric.container == "main"
    assert metric.model == "qwen/qwen3-0.6b"
    assert metric.namespace == "dynamo-system"

    # Assert optional fields are None
    assert metric.dynamo_namespace is None
    assert metric.endpoint is None
    assert metric.instance is None
    assert metric.job is None
    assert metric.pod is None


@patch("dynamo.planner.monitoring.traffic_metrics.PrometheusConnect")
def test_prometheus_client_configures_request_timeout(mock_prometheus_connect):
    PrometheusAPIClient(
        "http://localhost:9090",
        "test_namespace",
        request_timeout_seconds=2.5,
    )

    mock_prometheus_connect.assert_called_once_with(
        url="http://localhost:9090",
        disable_ssl=True,
        retry=0,
        timeout=2.5,
    )


def test_get_average_metric_none_result():
    """Test _get_average_metric when prometheus returns None"""
    # TODO: Replace hardcoded port with allocate_port() from tests.utils.port_utils
    #       for xdist-safe parallel execution.
    client = PrometheusAPIClient("http://localhost:9090", "test_namespace")

    with patch.object(client.prom, "custom_query") as mock_query:
        mock_query.return_value = None

        result = client._get_average_metric(
            full_metric_name="test_metric",
            interval="60s",
            operation_name="test operation",
            model_name="test_model",
        )

        assert result == 0


def test_get_average_metric_empty_result():
    """Test _get_average_metric when prometheus returns empty list"""
    client = PrometheusAPIClient("http://localhost:9090", "test_namespace")

    with patch.object(client.prom, "custom_query") as mock_query:
        mock_query.return_value = []

        result = client._get_average_metric(
            full_metric_name="test_metric",
            interval="60s",
            operation_name="test operation",
            model_name="test_model",
        )

        assert result == 0


def test_get_average_metric_no_matching_containers(mock_prometheus_result):
    """Test _get_average_metric with valid containers but no matches"""
    client = PrometheusAPIClient("http://localhost:9090", "test_namespace")

    with patch.object(client.prom, "custom_query") as mock_query:
        # Use only the first container which doesn't match target criteria
        mock_query.return_value = [mock_prometheus_result[0]]

        result = client._get_average_metric(
            full_metric_name="test_metric",
            interval="60s",
            operation_name="test operation",
            model_name="target_model",
        )

        assert result == 0


def test_get_average_metric_one_matching_container(mock_prometheus_result):
    """Test _get_average_metric with one matching container"""
    client = PrometheusAPIClient("http://localhost:9090", "target_namespace")

    with patch.object(client.prom, "custom_query") as mock_query:
        # Use first two containers - one doesn't match, one does
        mock_query.return_value = mock_prometheus_result[:2]

        result = client._get_average_metric(
            full_metric_name="test_metric",
            interval="60s",
            operation_name="test operation",
            model_name="target_model",
        )

        assert result == 42.7


def test_get_average_metric_with_validation_error():
    """Test _get_average_metric with one valid container and one that fails validation"""
    client = PrometheusAPIClient("http://localhost:9090", "target_namespace")

    mock_result = [
        {
            "metric": {
                "container": "main",
                "dynamo_namespace": "target_namespace",
                "model": "target_model",
                "namespace": "dynamo-system",
            },
            "value": [1758857776.071, 25.5],
        },
        {
            # Invalid structure - missing required fields that will cause validation error
            "invalid_structure": "bad_data",
            "value": "not_a_tuple",
        },
    ]

    with patch.object(client.prom, "custom_query") as mock_query:
        mock_query.return_value = mock_result

        result = client._get_average_metric(
            full_metric_name="test_metric",
            interval="60s",
            operation_name="test operation",
            model_name="target_model",
        )

        assert result == 25.5


def test_frontend_histogram_query_and_model_namespace_selection():
    client = _mocked_frontend_client("target_namespace")
    client.prom.custom_query.return_value = [
        {
            "metric": {"model": "other", "dynamo_namespace": "target_namespace"},
            "value": [0, "9999"],
        },
        {
            "metric": {"model": "target_model", "dynamo_namespace": "other"},
            "value": [0, "9999"],
        },
        {
            "metric": {
                "model": "target_model",
                "dynamo_namespace": "target_namespace",
            },
            "value": [0, "199"],
        },
    ]

    result = client.get_avg_input_sequence_tokens("60s", "TARGET_MODEL")

    client.prom.custom_query.assert_called_once_with(
        query=(
            "sum by (model, dynamo_namespace) "
            "(increase(dynamo_frontend_input_sequence_tokens_sum[60s])) / "
            "sum by (model, dynamo_namespace) "
            "(increase(dynamo_frontend_input_sequence_tokens_count[60s]))"
        )
    )
    assert result == 199.0


def test_frontend_histogram_preserves_nan_result():
    client = _mocked_frontend_client("target_namespace")
    client.prom.custom_query.return_value = [
        {
            "metric": {
                "model": "target_model",
                "dynamo_namespace": "target_namespace",
            },
            "value": [0, "NaN"],
        }
    ]

    assert math.isnan(client.get_avg_input_sequence_tokens("60s", "target_model"))


def test_get_avg_request_count_uses_started_requests():
    """Frontend request count uses started requests, not completed responses."""
    client = PrometheusAPIClient("http://localhost:9090", "target_namespace")

    started = [
        {
            "metric": {
                "dynamo_namespace": "target_namespace",
                "model": "target_model",
            },
            "value": [1758857776.071, 150.0],
        },
        {
            "metric": {
                "dynamo_namespace": "other_namespace",
                "model": "target_model",
            },
            "value": [1758857776.071, 1000.0],
        },
    ]

    with patch.object(client.prom, "custom_query") as mock_query:
        mock_query.return_value = started

        result = client.get_avg_request_count("30s", "TARGET_MODEL")

    assert result == 150.0
    queries = [call.kwargs["query"] for call in mock_query.call_args_list]
    assert "dynamo_frontend_requests_started_total" in queries[0]
    assert "increase(" in queries[0]
    assert len(queries) == 1


def test_get_avg_request_count_falls_back_to_completed_when_started_missing():
    """Older frontend images without started counter still report completed count."""
    client = PrometheusAPIClient("http://localhost:9090", "target_namespace")

    completed = [
        {
            "metric": {
                "dynamo_namespace": "target_namespace",
                "model": "target_model",
            },
            "value": [1758857776.071, 73.0],
        }
    ]

    with patch.object(client.prom, "custom_query") as mock_query:
        mock_query.side_effect = [[], completed]

        result = client.get_avg_request_count("30s", "target_model")

    assert result == 73.0
    queries = [call.kwargs["query"] for call in mock_query.call_args_list]
    assert "dynamo_frontend_requests_started_total" in queries[0]
    assert "dynamo_frontend_requests_total" in queries[1]


def test_get_avg_request_count_returns_none_when_no_data():
    """No data is UNKNOWN demand, not zero demand.

    A frontend whose metrics are not being scraped -- a PodMonitor pointing at the
    wrong path, say -- looks exactly like a frontend nobody is sending requests to.
    Returning 0 makes the planner size the pools for no traffic while traffic is
    flowing; only min_endpoint then stands between a busy pool and its floor.
    """
    client = PrometheusAPIClient("http://localhost:9090", "target_namespace")

    with patch.object(client.prom, "custom_query") as mock_query:
        mock_query.side_effect = [[], []]

        result = client.get_avg_request_count("30s", "target_model")

    assert result is None


def test_frontend_completed_zero_does_not_prove_zero_demand():
    client = _mocked_frontend_client("target_namespace")
    zero = [
        {
            "metric": {
                "dynamo_namespace": "target_namespace",
                "model": "target_model",
            },
            "value": [0, "0"],
        }
    ]
    with patch.object(client.prom, "custom_query", side_effect=[[], zero]):
        assert client.get_avg_request_count("30s", "target_model") is None
    with patch.object(client.prom, "custom_query", return_value=zero) as query:
        assert client.get_avg_request_count("30s", "target_model") == 0
        assert query.call_count == 1


def test_get_avg_request_count_returns_none_when_prometheus_is_unreachable():
    client = PrometheusAPIClient("http://localhost:9090", "target_namespace")

    with patch.object(client.prom, "custom_query") as mock_query:
        mock_query.side_effect = RequestsConnectionError("connection refused")

        result = client.get_avg_request_count("30s", "target_model")

    assert result is None


def test_get_avg_request_count_returns_none_on_unexpected_errors():
    """A malformed response is unknown demand, and must not kill the planner.

    The tick loop catches only GPUShapeUnavailableError (core/base.py:1042), so
    anything raised here would shut the planner down instead of skipping a tick.
    """
    client = PrometheusAPIClient("http://localhost:9090", "target_namespace")

    with patch.object(client.prom, "custom_query") as mock_query:
        mock_query.side_effect = ValueError("malformed payload")

        result = client.get_avg_request_count("30s", "target_model")

    assert result is None


def test_vllm_spec_decode_accept_length_query_derives_from_counters():
    client = PrometheusAPIClient("http://localhost:9090", "test-ns")
    client.prom = MagicMock()
    client.prom.custom_query.return_value = [{"value": [0, "2.5"]}]

    result = client.get_avg_spec_decode_accept_length(
        "60s", "vllm", "backend", "Qwen/Qwen3"
    )

    assert result == 2.5
    query = client.prom.custom_query.call_args.kwargs["query"]
    assert "vllm:spec_decode_num_accepted_tokens_total" in query
    assert "vllm:spec_decode_num_drafts_total" in query
    assert 'dynamo_namespace=~"test-ns|test_ns"' in query
    assert 'model="Qwen/Qwen3"' in query


def test_spec_decode_accept_length_query_can_use_worker_runtime_namespace():
    client = PrometheusAPIClient("http://localhost:9090", "base-ns")
    client.prom = MagicMock()
    client.prom.custom_query.return_value = [{"value": [0, "2.5"]}]

    result = client.get_avg_spec_decode_accept_length(
        "60s",
        "vllm",
        "backend",
        "Qwen/Qwen3",
        namespace="base-ns-workerhash",
        endpoint_name="serve",
    )

    assert result == 2.5
    query = client.prom.custom_query.call_args.kwargs["query"]
    assert 'dynamo_namespace=~"base-ns-workerhash|base_ns_workerhash"' in query
    assert "dynamo_endpoint" not in query
    assert "dynamo_component=" not in query


def test_engine_metric_filter_matches_sidecar_direct_scrape_series():
    client = PrometheusAPIClient("http://localhost:9090", "my-app-a1b2c3")

    selector = client._engine_metric_filter("worker", "Qwen/Qwen3")

    assert selector == (
        'dynamo_namespace=~"my-app-a1b2c3|my_app_a1b2c3",model="Qwen/Qwen3"'
    )


def test_engine_metric_filter_keeps_equality_for_single_namespace_form():
    client = PrometheusAPIClient("http://localhost:9090", "my_app")

    selector = client._engine_metric_filter("backend", None)

    assert selector == 'dynamo_namespace="my_app"'


def test_engine_metric_filter_quotes_regex_for_promql_string_layer():
    client = PrometheusAPIClient("http://localhost:9090", "my.app-ns")

    selector = client._engine_metric_filter(None, None)

    assert selector == r'dynamo_namespace=~"my\\.app-ns|my\\.app_ns"'


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("plain", "plain"),
        ("my-app-a1b2c3", "my-app-a1b2c3"),
        ("my.ns", r"my\.ns"),
        ("a|b", r"a\|b"),
        ("a*b+c?(d)", r"a\*b\+c\?\(d\)"),
        ("a^b$c", r"a\^b\$c"),
        ("a\\b", r"a\\b"),
        ('q"w', 'q"w'),
    ],
)
def test_escape_label_regex_escapes_only_re2_metachars(value, expected):
    assert _escape_label_regex(value) == expected


def test_sglang_spec_decode_accept_length_query_uses_gauge():
    client = PrometheusAPIClient("http://localhost:9090", "test-ns")
    client.prom = MagicMock()
    client.prom.custom_query.return_value = [{"value": [0, "1.8"]}]

    result = client.get_avg_spec_decode_accept_length(
        "30s", "sglang", "decode", "model"
    )

    assert result == 1.8
    query = client.prom.custom_query.call_args.kwargs["query"]
    assert "sglang:spec_accept_length" in query
    assert "avg_over_time" in query


def test_trtllm_spec_decode_accept_length_query_uses_gauge():
    client = PrometheusAPIClient("http://localhost:9090", "test-ns")
    client.prom = MagicMock()
    client.prom.custom_query.return_value = [{"value": [0, "2.0"]}]

    result = client.get_avg_spec_decode_accept_length(
        "30s", "trtllm", "tensorrt_llm", "model"
    )

    assert result == 2.0
    query = client.prom.custom_query.call_args.kwargs["query"]
    assert "trtllm_spec_decode_acceptance_length" in query
    assert "avg_over_time" in query


@pytest.mark.parametrize("value", ["NaN", "+Inf", "-Inf"])
def test_spec_decode_accept_length_returns_none_for_invalid_values(value):
    client = PrometheusAPIClient("http://localhost:9090", "test-ns")
    client.prom = MagicMock()
    client.prom.custom_query.return_value = [{"value": [0, value]}]

    assert (
        client.get_avg_spec_decode_accept_length("30s", "vllm", "backend", "model")
        is None
    )


# ---------------------------------------------------------------------------
# Router metrics source tests
# ---------------------------------------------------------------------------


def _mocked_frontend_client(namespace: str) -> PrometheusAPIClient:
    """Frontend-source client whose Prometheus connection is mocked out.

    No port in the URL: ``prom`` is replaced before any query runs, so nothing
    is ever dialed and allocating a real port would buy nothing.
    """
    client = PrometheusAPIClient(
        "http://prometheus.invalid", namespace, metrics_source="frontend"
    )
    client.prom = MagicMock()
    return client


@pytest.fixture
def router_client():
    """PrometheusAPIClient configured with metrics_source='router'."""
    # TODO: Replace hardcoded port with allocate_port() from tests.utils.port_utils
    #       for xdist-safe parallel execution.
    client = PrometheusAPIClient(
        "http://localhost:9090", "test-fe-namespace", metrics_source="router"
    )
    client.prom = MagicMock()
    client.prom.custom_query.return_value = [{"value": [0, "42.0"]}]
    return client


class TestPrometheusAPIClientRouterSource:
    """Tests for PrometheusAPIClient when metrics_source='router'."""

    def test_get_avg_inter_token_latency_dispatches_to_router_histogram(
        self, router_client
    ):
        """get_avg_inter_token_latency with router source queries dynamo_component_router_* metric."""
        result = router_client.get_avg_inter_token_latency("60s", "mymodel")
        assert result == 42.0

        call_args = str(router_client.prom.custom_query.call_args)
        expected_metric = f"{prometheus_names.name_prefix.COMPONENT}_{prometheus_names.router.INTER_TOKEN_LATENCY_SECONDS}"
        assert expected_metric in call_args

    def test_get_avg_time_to_first_token_dispatches_to_router_histogram(
        self, router_client
    ):
        """get_avg_time_to_first_token with router source queries dynamo_component_router_* metric."""
        result = router_client.get_avg_time_to_first_token("60s", "mymodel")
        assert result == 42.0

        call_args = str(router_client.prom.custom_query.call_args)
        expected_metric = f"{prometheus_names.name_prefix.COMPONENT}_{prometheus_names.router.TIME_TO_FIRST_TOKEN_SECONDS}"
        assert expected_metric in call_args

    def test_get_avg_input_sequence_tokens_dispatches_to_router_histogram(
        self, router_client
    ):
        """get_avg_input_sequence_tokens with router source queries dynamo_component_router_* metric."""
        result = router_client.get_avg_input_sequence_tokens("60s", "mymodel")
        assert result == 42.0

        call_args = str(router_client.prom.custom_query.call_args)
        expected_metric = f"{prometheus_names.name_prefix.COMPONENT}_{prometheus_names.router.INPUT_SEQUENCE_TOKENS}"
        assert expected_metric in call_args

    def test_get_avg_output_sequence_tokens_dispatches_to_router_histogram(
        self, router_client
    ):
        """get_avg_output_sequence_tokens with router source queries dynamo_component_router_* metric."""
        result = router_client.get_avg_output_sequence_tokens("60s", "mymodel")
        assert result == 42.0

        call_args = str(router_client.prom.custom_query.call_args)
        expected_metric = f"{prometheus_names.name_prefix.COMPONENT}_{prometheus_names.router.OUTPUT_SEQUENCE_TOKENS}"
        assert expected_metric in call_args

    def test_get_avg_kv_hit_rate_dispatches_to_router_histogram(self, router_client):
        """get_avg_kv_hit_rate with router source queries dynamo_component_router_kv_hit_rate."""
        # Return a plausible 0.0-1.0 ratio rather than the default 42.0 fixture.
        router_client.prom.custom_query.return_value = [{"value": [0, "0.35"]}]
        result = router_client.get_avg_kv_hit_rate("60s", "mymodel")
        assert result == 0.35

        call_args = str(router_client.prom.custom_query.call_args)
        expected_metric = f"{prometheus_names.name_prefix.COMPONENT}_{prometheus_names.router.KV_HIT_RATE}"
        assert expected_metric in call_args

    def test_get_avg_kv_hit_rate_frontend_source_queries_router_histogram(self):
        """Frontend source can expose router component metrics, so kv_hit_rate
        should still query dynamo_component_router_kv_hit_rate."""
        client = PrometheusAPIClient(
            "http://localhost:9090", "test-fe-namespace", metrics_source="frontend"
        )
        client.prom = MagicMock()
        client.prom.custom_query.return_value = [{"value": [0, "0.42"]}]
        result = client.get_avg_kv_hit_rate("60s", "mymodel")
        assert result == 0.42

        call_args = str(client.prom.custom_query.call_args)
        expected_metric = f"{prometheus_names.name_prefix.COMPONENT}_{prometheus_names.router.KV_HIT_RATE}"
        assert expected_metric in call_args

    def test_kv_hit_rate_queries_the_worker_namespace_first(self):
        """An embedded KV router builds its metrics from the worker Component,
        so its series carry the operator's worker suffix. Querying only the base
        namespace matched nothing and the planner silently lost the discount."""
        client = _mocked_frontend_client("myns")
        client.prom.custom_query.return_value = [{"value": [0, "0.35"]}]

        result = client.get_avg_kv_hit_rate("60s", "mymodel", namespace="myns-c76086f3")

        assert result == 0.35
        assert client.prom.custom_query.call_count == 1
        assert 'dynamo_namespace="myns_c76086f3"' in str(
            client.prom.custom_query.call_args
        )

    def test_kv_hit_rate_falls_back_to_the_base_namespace_when_empty(self):
        """A standalone LocalRouter registers under the base namespace and never
        receives the worker suffix, so an empty first result must fall through
        rather than be reported as no data."""
        client = _mocked_frontend_client("myns")
        client.prom.custom_query.side_effect = [[], [{"value": [0, "0.42"]}]]

        result = client.get_avg_kv_hit_rate("60s", "mymodel", namespace="myns-c76086f3")

        assert result == 0.42
        assert client.prom.custom_query.call_count == 2
        queries = [str(call) for call in client.prom.custom_query.call_args_list]
        assert 'dynamo_namespace="myns_c76086f3"' in queries[0]
        assert 'dynamo_namespace="myns"' in queries[1]

    def test_kv_hit_rate_does_not_fall_back_on_nan(self):
        """NaN means the series exist and the window was idle. Falling through
        there would report a different router's traffic as this one's."""
        client = _mocked_frontend_client("myns")
        client.prom.custom_query.side_effect = [
            [{"value": [0, "NaN"]}],
            [{"value": [0, "0.99"]}],
        ]

        result = client.get_avg_kv_hit_rate("60s", "mymodel", namespace="myns-c76086f3")

        assert result is None
        assert client.prom.custom_query.call_count == 1

    def test_kv_hit_rate_returns_none_on_prometheus_transport_failure(self):
        """A scrape gap must stay a None, so the caller falls back to no
        discount rather than treating the outage as real cache behaviour."""
        client = _mocked_frontend_client("myns")
        client.prom.custom_query.side_effect = PrometheusApiClientException("boom")

        assert (
            client.get_avg_kv_hit_rate("60s", "mymodel", namespace="myns-c76") is None
        )

    def test_kv_hit_rate_propagates_a_malformed_response(self):
        """A response the parser cannot read is a broken query contract, not
        missing data. Swallowing it would silently suppress the KV discount with
        nothing but an info line to show for it."""
        client = _mocked_frontend_client("myns")
        client.prom.custom_query.return_value = [{"value": [0, "not-a-number"]}]

        with pytest.raises(ValueError):
            client.get_avg_kv_hit_rate("60s", "mymodel", namespace="myns-c76")

    def test_get_avg_request_count_uses_router_requests_started_total(
        self, router_client
    ):
        """Router count prefers admitted requests for each upgraded router."""
        result = router_client.get_avg_request_count("60s", "mymodel")
        assert result == 42.0

        call_args = str(router_client.prom.custom_query.call_args)
        started_metric = f"{prometheus_names.name_prefix.COMPONENT}_{prometheus_names.router.REQUESTS_STARTED_TOTAL}"
        completed_metric = f"{prometheus_names.name_prefix.COMPONENT}_{prometheus_names.router.REQUESTS_TOTAL}"
        assert started_metric in call_args
        assert completed_metric in call_args
        assert "or ignoring(__name__)" in call_args
        assert router_client.prom.custom_query.call_count == 1

    def test_router_request_count_falls_back_when_coalesced_query_is_empty(
        self, router_client, caplog
    ):
        """An empty coalesced query retries the completed counter directly."""
        router_client.prom.custom_query.side_effect = [
            [],
            [{"value": [0, "17.0"]}],
        ]

        with caplog.at_level(logging.WARNING):
            result = router_client.get_avg_request_count("60s", "mymodel")

        assert result == 17.0
        queries = [
            call.kwargs["query"]
            for call in router_client.prom.custom_query.call_args_list
        ]
        assert "dynamo_component_router_requests_started_total" in queries[0]
        assert "dynamo_component_router_requests_total" in queries[1]
        assert any(
            "may underestimate demand" in record.message for record in caplog.records
        )

    def test_router_request_count_falls_back_on_expected_query_error(
        self, router_client, caplog
    ):
        router_client.prom.custom_query.side_effect = [
            PrometheusApiClientException("started query failed"),
            [{"value": [0, "19.0"]}],
        ]

        with caplog.at_level(logging.WARNING):
            result = router_client.get_avg_request_count("60s", "mymodel")

        assert result == 19.0
        assert router_client.prom.custom_query.call_count == 2
        assert any(
            "started query failed" in record.message for record in caplog.records
        )

    def test_router_request_count_is_unavailable_when_completed_query_fails(
        self, router_client
    ):
        router_client.prom.custom_query.side_effect = [
            [],
            PrometheusApiClientException("completed query failed"),
        ]

        result = router_client.get_avg_request_count("60s", "mymodel")

        assert result is None

    def test_router_request_count_reraises_malformed_response(
        self, router_client, caplog
    ):
        router_client.prom.custom_query.return_value = [{"unexpected": "shape"}]

        with caplog.at_level(logging.ERROR), pytest.raises(KeyError):
            router_client.get_avg_request_count("60s", "mymodel")

        assert router_client.prom.custom_query.call_count == 1
        assert any(
            "Unexpected error querying admitted router requests" in record.message
            for record in caplog.records
        )

    def test_router_request_count_falls_back_when_started_is_nan(self, router_client):
        router_client.prom.custom_query.side_effect = [
            [{"value": [0, "NaN"]}],
            [{"value": [0, "23.0"]}],
        ]

        result = router_client.get_avg_request_count("60s", "mymodel")

        assert result == 23.0

    def test_router_started_count_preserves_backpressured_scale_up_signal(
        self, router_client
    ):
        """Admitted demand drives the Planner replica calculation under backpressure."""
        interval_seconds = 60.0
        admitted_count = 120.0
        completed_count = 60.0
        engine_rps = 1.0
        router_client.prom.custom_query.return_value = [
            {"value": [0, str(admitted_count)]}
        ]

        observed_count = router_client.get_avg_request_count("60s", "mymodel")
        scaling = _ThroughputScalingHarness(engine_rps)
        admitted_replicas = scaling._compute_prefill_replicas(
            demand_rps=observed_count / interval_seconds,
            isl=1000,
            osl=100,
        )
        completed_replicas = scaling._compute_prefill_replicas(
            demand_rps=completed_count / interval_seconds,
            isl=1000,
            osl=100,
        )

        assert admitted_replicas == 2
        assert completed_replicas == 1
        assert router_client.prom.custom_query.call_count == 1

    def test_router_request_count_preserves_valid_zero(self, router_client):
        router_client.prom.custom_query.side_effect = [
            [{"value": [0, "0.0"]}],
            [],
        ]

        result = router_client.get_avg_request_count("60s", "mymodel")

        assert result == 0.0
        assert router_client.prom.custom_query.call_count == 2

    @pytest.mark.parametrize("coalesced", [[], [{"value": [0, "0.0"]}]])
    def test_router_completed_zero_does_not_prove_zero_demand(
        self, router_client, coalesced
    ):
        router_client.prom.custom_query.side_effect = [
            coalesced,
            [{"metric": {"instance": "legacy"}, "value": [0, "0.0"]}],
        ]
        assert router_client.get_avg_request_count("60s", "mymodel") is None
        if coalesced:
            query = router_client.prom.custom_query.call_args.kwargs["query"]
            assert "unless ignoring(__name__)" in query
            assert query.count('dynamo_namespace="test_fe_namespace"') == 2

    def test_router_zero_is_unknown_when_legacy_series_check_fails(self, router_client):
        router_client.prom.custom_query.side_effect = [
            [{"value": [0, "0.0"]}],
            PrometheusApiClientException("legacy-series check failed"),
            [{"value": [0, "0.0"]}],
        ]
        assert router_client.get_avg_request_count("60s", "mymodel") is None

    def test_dynamo_namespace_filter_in_router_histogram_query(self, router_client):
        """Router histogram query must filter by dynamo_namespace so each pool planner
        only reads its own LocalRouter's metrics, not the cluster-wide aggregate.
        dynamo_component_router_* metrics use MetricsHierarchy which injects dynamo_namespace
        with underscores. DYN_NAMESPACE dashes are normalized to underscores for the PromQL filter.
        """
        router_client.get_avg_inter_token_latency("60s", "mymodel")
        call_args = str(router_client.prom.custom_query.call_args)
        assert "dynamo_namespace" in call_args, (
            "dynamo_namespace filter missing from router histogram query — "
            "without it, all pool planners read the same cluster-wide aggregate"
        )
        # MetricsHierarchy injects underscores; DYN_NAMESPACE dashes are normalized
        assert "test_fe_namespace" in call_args

    def test_dynamo_namespace_filter_in_router_request_count_query(self, router_client):
        """Router request count query must filter by dynamo_namespace.
        dynamo_component_router_* get dynamo_namespace from MetricsHierarchy (underscores).
        """
        router_client.get_avg_request_count("60s", "mymodel")
        call_args = str(router_client.prom.custom_query.call_args)
        assert "dynamo_namespace" in call_args, (
            "dynamo_namespace filter missing from router request count query — "
            "without it, all pool planners read the same cluster-wide aggregate"
        )
        # MetricsHierarchy injects underscores; DYN_NAMESPACE dashes are normalized
        assert "test_fe_namespace" in call_args

    def test_router_histogram_returns_zero_on_empty_result(self, router_client):
        """_get_router_average_histogram returns 0 when Prometheus has no data."""
        router_client.prom.custom_query.return_value = []
        result = router_client.get_avg_inter_token_latency("60s", "mymodel")
        assert result == 0

    def test_router_request_count_is_unavailable_on_empty_result(self, router_client):
        """Missing counters must not masquerade as an idle pool."""
        router_client.prom.custom_query.return_value = []
        result = router_client.get_avg_request_count("60s", "mymodel")
        assert result is None

    @pytest.mark.parametrize("value", ["NaN", "Inf"])
    def test_router_request_count_is_unavailable_when_both_counters_are_nonfinite(
        self, router_client, value
    ):
        router_client.prom.custom_query.return_value = [{"value": [0, value]}]

        result = router_client.get_avg_request_count("60s", "mymodel")

        assert result is None

    def test_router_histogram_returns_zero_on_nan(self, router_client):
        """_get_router_average_histogram returns 0 when value is NaN."""
        router_client.prom.custom_query.return_value = [{"value": [0, "NaN"]}]
        result = router_client.get_avg_inter_token_latency("60s", "mymodel")
        assert result == 0

    def test_warn_if_router_not_scraped_logs_warning_when_absent(
        self, router_client, caplog
    ):
        """warn_if_router_not_scraped logs a warning when absent() returns a result."""
        router_client.prom.custom_query.return_value = [{"value": [0, "1"]}]
        with caplog.at_level(logging.WARNING):
            router_client.warn_if_router_not_scraped()
        assert any(
            "No 'dynamo_component_router_requests_total'" in r.message
            for r in caplog.records
        )

    def test_warn_if_router_not_scraped_silent_when_present(
        self, router_client, caplog
    ):
        """warn_if_router_not_scraped is silent when the metric exists (absent() returns empty)."""
        router_client.prom.custom_query.return_value = []
        with caplog.at_level(logging.WARNING):
            router_client.warn_if_router_not_scraped()
        assert not any(
            "dynamo_component_router_requests_total" in r.message
            for r in caplog.records
        )
