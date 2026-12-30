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

import os
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel


class BasePlannerDefaults:
    # Namespace from DYN_NAMESPACE env var (injected by operator as "{k8s_namespace}-{dgd_name}")
    namespace = os.environ.get("DYN_NAMESPACE", "dynamo")
    environment: Literal["kubernetes", "virtual", "global-planner"] = "kubernetes"
    backend: Literal["vllm", "sglang", "trtllm", "mocker"] = "vllm"
    log_dir = None
    throughput_adjustment_interval_seconds = 180
    max_throughput_scaling_replicas = 8
    max_gpu_budget = 8
    # GPU floor for the local planner (per-DGD scope). -1 disables.
    # When set alongside max_gpu_budget (with min == max), pins the total
    # and the planner only redistributes replicas between pools.
    # See dynamo.planner.core.budget.proportional_clamp_pair for the
    # tolerance band semantics.
    min_gpu_budget = -1
    # Minimum endpoints for agg, both roles in disagg, or the active role in
    # single-component mode when its role-specific value is unset. A
    # role-specific value overrides it for that role.
    min_endpoint = 1
    prefill_min_endpoint = None
    decode_min_endpoint = None
    # Localhost-only endpoint and GPU budget configuration API (0 disables). It is
    # unauthenticated by design and trusts processes in the pod namespace.
    control_api_port = 9086
    decode_engine_num_gpu = 1
    prefill_engine_num_gpu = 1
    # Port for exposing planner's own metrics (0 means disabled)
    metric_reporting_prometheus_port = int(os.environ.get("PLANNER_PROMETHEUS_PORT", 0))


class SLAPlannerDefaults(BasePlannerDefaults):
    # Prometheus endpoint URL for pulling/querying metrics
    metric_pulling_prometheus_endpoint = os.environ.get(
        "PROMETHEUS_ENDPOINT",
        "http://prometheus-kube-prometheus-prometheus.monitoring.svc.cluster.local:9090",
    )
    metric_pulling_prometheus_token = os.environ.get("PROMETHEUS_TOKEN")
    metric_pulling_prometheus_token_file = os.environ.get("PROMETHEUS_TOKEN_FILE")
    metric_pulling_prometheus_ssl_verify = os.environ.get(
        "PROMETHEUS_SSL_VERIFY", "false"
    ).lower() in ("1", "true", "yes")
    metric_pulling_prometheus_extra_query_params = os.environ.get(
        "PROMETHEUS_EXTRA_QUERY_PARAMS"
    )
    metric_pulling_prometheus_ca_bundle = os.environ.get("PROMETHEUS_CA_BUNDLE")
    metric_pulling_prometheus_request_timeout_seconds = 10.0
    profile_results_dir = "profiling_results"

    isl = 3000  # in number of tokens
    osl = 150  # in number of tokens
    ttft_ms = 500.0
    itl_ms = 50.0

    # for load predictor
    load_predictor: Literal["constant", "arima", "kalman", "prophet"] = "arima"
    prophet_window_size = 50
    load_predictor_log1p = False
    kalman_q_level = 1.0
    kalman_q_trend = 0.1
    kalman_r = 10.0
    kalman_min_points = 5

    mode: Literal["disagg", "prefill", "decode", "agg"] = "disagg"

    throughput_metrics_source: Literal["frontend", "router"] = "frontend"

    # Scaling mode flags
    enable_throughput_scaling = True
    enable_load_scaling = False

    # Load-based scaling settings
    load_adjustment_interval_seconds = (
        5  # also controls live FPM tuning frequency for throughput scaling
    )
    max_num_fpm_samples = 64  # max retained FPM observations for tuning/fallback
    fpm_sample_bucket_size = (
        16  # must be a perfect square; total buckets across input axes
    )
    load_scaling_down_sensitivity = 80  # 0-100
    load_min_observations = 5  # cold start threshold
    # Load-scaling gates (0 / None = off) and the aggregated ITL estimate.
    load_agg_itl_estimate: Literal["worst_case", "expected"] = "worst_case"
    load_scale_cooldown_seconds = 0.0
    load_scale_down_min_completion_ratio = None
    load_scale_down_spacing_request_factor = 0.0
    load_scale_down_hold_share_ticks = 0.0
    # Throughput scaling: capacity used for sizing, and how the sized count
    # acts next to load scaling.
    throughput_require_eligible_capacity = False
    throughput_target_utilization = 1.0
    throughput_mode: Literal["floor", "feedforward"] = "floor"
    prefill_scale_up_queue_tokens = None
    prefill_scale_down_queue_tokens = None
    decode_scale_up_kv_rate = None
    decode_scale_down_kv_rate = None

    # Speculative decoding. 0 disables planner-side spec decode discounts unless
    # worker MDC publishes a positive runtime_config.runtime_data.spec_decode.nextn.
    speculative_nextn = 0

    # Advisory mode: compute and log decisions without executing scaling
    advisory = False

    # Power-aware scaling (disabled by default for backward compat).
    #
    # Per-GPU caps are DGD-owned: authored on each worker component's
    # ``podTemplate.metadata.annotations`` (``dynamo.nvidia.com/gpu-power-limit``),
    # stamped onto Pods by the operator, and enforced by the Power Agent. The
    # operator projects them into component status, which is the Planner's only
    # input. It does NOT own or write per-GPU caps, so no
    # per-GPU / safe-default / sweep-interval fields live here — the planner
    # config carries only the deployment-wide budget. Power inputs are
    # process-static: DGD admission protects the per-component tuple, and a
    # total-budget change requires a Planner restart.
    #
    # ``total_gpu_power_limit`` is required when ``enable_power_awareness=True``
    # (validator enforces). Default None — not a placeholder integer — so the
    # type itself signals "operator must set".
    enable_power_awareness: bool = False
    total_gpu_power_limit: Optional[int] = None


class SubComponentType(str, Enum):
    PREFILL = "prefill"
    DECODE = "decode"


class TargetReplica(BaseModel):
    sub_component_type: SubComponentType
    component_name: Optional[str] = None
    desired_replicas: int


# The scaling-policy fields of ``PlannerConfig``, in the order a retune grid lists them
# (``reconfiguration.SCALING_POLICY_FIELDS`` is this set).
SCALING_POLICY_KEYS: tuple[str, ...] = (
    "enable_throughput_scaling",
    "enable_load_scaling",
    "throughput_adjustment_interval_seconds",
    "load_adjustment_interval_seconds",
)
# The load predictor's fields of ``PlannerConfig`` (``reconfiguration.PREDICTOR_FIELDS`` is this
# set).
PREDICTOR_KEYS: tuple[str, ...] = (
    "load_predictor",
    "load_predictor_log1p",
    "prophet_window_size",
    "kalman_q_level",
    "kalman_q_trend",
    "kalman_r",
    "kalman_min_points",
)
