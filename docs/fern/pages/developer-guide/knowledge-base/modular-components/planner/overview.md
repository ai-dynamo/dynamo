---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Planner
subtitle: Autoscaler that adjusts prefill and decode replicas using engine performance models and traffic prediction to meet TTFT and ITL SLAs.
---

The Planner adds and removes prefill and decode workers so a deployment meets its Time To First Token (TTFT) and Inter-Token Latency (ITL) targets as traffic changes. This page explains why it works differently from a general-purpose autoscaler, what it supports, and where to go next to deploy, tune, or extend it.

## Why LLM Inference Needs a Different Autoscaler

Scaling a traditional web service is straightforward: watch CPU or request rate, add replicas when load is high, remove them when it's low. Tools like HPA and KEDA work well for this because the relationship between load and latency is roughly linear — twice the requests means roughly twice the CPU, so a simple threshold policy keeps response times stable.

LLM inference breaks these assumptions:

- **Latency depends on request content, not just request count.** A single request with a 32K-token prompt consumes orders of magnitude more compute than a short one. Two requests per second can mean completely different GPU loads depending on input/output sequence lengths.
- **Prefill and decode have different scaling characteristics.** In disaggregated serving, prefill is compute-bound (scales with input length) while decode is memory-bound (scales with concurrent sequences and KV cache usage). A single replica count doesn't capture both.
- **The metrics that matter aren't standard.** The SLAs users care about — Time to First Token (TTFT) and Inter-Token Latency (ITL) — don't map cleanly to CPU utilization or request throughput. HPA can't target "keep P95 TTFT under 500ms" because that requires understanding the relationship between sequence lengths, GPU memory pressure, and latency.
- **Scaling decisions are expensive.** Spinning up a GPU worker takes minutes, not seconds. Overscaling wastes GPU-hours at cloud prices; underscaling violates SLAs. The autoscaler needs to predict demand, not just react to it.

The Dynamo **Planner** is an autoscaler purpose-built for these constraints. It understands engine profiling data, tracks per-worker GPU utilization, predicts traffic patterns, and makes scaling decisions that directly target TTFT and ITL SLAs — not proxy metrics.

## Use It With Dynamo or On Its Own

The Planner works only with Dynamo: it reads metrics that the Dynamo frontend and workers emit. It consumes frontend metrics from Prometheus, forward pass metrics from the event plane, and your TTFT and ITL targets, and produces replica targets for each worker pool. On Kubernetes the Dynamo Operator applies them; outside Kubernetes, the virtual connector hands them to your own tooling. For how the Planner fits with the other components, see [How Components Connect](../../concepts/system-architecture/how-components-connect.md) and [Control Loops](../../concepts/system-architecture/control-loops.md).

## Feature Matrix

| Feature | Throughput-Based | Load-Based |
|---------|:----------------:|:-------------------------:|
| **Deployment** | | |
| Disaggregated | ✅ | ✅ |
| Aggregated | ✅ | ✅ |
| **LLM Framework** | | |
| SGLang | ✅ | ✅ |
| TensorRT-LLM | ✅ | ✅ |
| vLLM | ✅ | ✅ |
| **Requires Pre-deployment Data** | No; recommended for faster warmup when native AIC is unavailable | No |
| **Load Predictors** | ARIMA, Prophet, Kalman, Constant | — |
| **Router** | | |
| Standard routing (round-robin, random, etc.) | ✅ | ✅ |
| KV-aware routing | ✅ | ✅ |
| **Inference Optimizations** | | |
| KV cache reuse | ✅ | ✅ |
| Speculative decoding | ✅ | ✅ |
| **Connectors** | | |
| KubernetesConnector | ✅ | ✅ |
| VirtualConnector | ✅ | ✅ |

**Legend:** ✅ Supported; — Not applicable.

Router mode does not constrain either scaling method. Load-based scaling consumes FPM directly from the engines through the Dynamo event plane, so it does not require the KV router. When runtime metrics are available, both scaling methods account for KV cache reuse through KV hit rate and speculative decoding through accepted tokens per forward pass. The Planner uses these signals for capacity estimates; it does not enable the engine features.

## Optimization Targets and Scaling Methods

Planner configuration has two separate layers:

| Concept | Configuration | Purpose |
|---------|---------------|---------|
| **Optimization target** | `optimization_target` | Defines the objective and policy the Planner uses to decide when capacity should change. |
| **Scaling method** | `enable_throughput_scaling`, `enable_load_scaling` | Defines the mechanism that turns traffic or engine signals into replica recommendations. These fields are selectable only with the `sla` target. |

An optimization target is not a scaling method. In particular, the `throughput` optimization target uses load-based scaling with built-in thresholds; it does not enable the throughput-based scaling method.

### Optimization Targets

The Planner offers four optimization targets:

| Target | Description | Requires SLA? | Requires Profiling? |
|--------|-------------|:-------------:|:-------------------:|
| **`throughput`** (default) | Maximizes throughput by scaling based on queue depth and KV cache utilization. Scales up when engines are saturated, scales down when utilization drops. | No | No |
| **`latency`** | Minimizes latency by scaling aggressively to keep queues short. Scales up at lower utilization thresholds. | No | No |
| **`load`** | Uses user-defined prefill queue token and decode KV cache utilization thresholds. | No | No |
| **`sla`** | Targets specific TTFT/ITL SLA values through the Planner engine-query layer and the AIConfigurator compatibility API in the `aisim` wheel: native AIC estimates when available, online FPM tuning, and FPM regression fallback. | Yes (`ttft_ms`, `itl_ms`) | Recommended |

### Scaling Methods

The Planner implements two scaling methods:

- **Throughput-based scaling (`sla` target only)**: Uses the Planner engine-query layer and traffic prediction to compute the replica count needed to meet TTFT and ITL targets. Forward-pass estimates come from the AIConfigurator compatibility API in the `aisim` wheel, with self-benchmark or profiler FPM bootstrap data and live FPM tuning. Adjusts on a longer interval (default 180s). The default `throughput` target instead uses load-based queue and KV-utilization thresholds.
- **Load-based scaling**: Uses ForwardPassMetrics (FPM) from the Dynamo event plane and queries the same Planner engine-query layer for short-term TTFT/ITL estimates. No pre-deployment data or KV Router required. Adjusts on a short interval (default 5s) to respond quickly to bursts.

When both methods are enabled for the `sla` target, throughput-based scaling provides a capacity floor for long-term planning while load-based scaling handles real-time adjustments above that floor.

### Target and Scaling Method Compatibility

| Optimization Target | Throughput-Based | Load-Based | Behavior |
|---------------------|:----------------:|:----------:|----------|
| **`throughput`** (default) | — | ✅ Always enabled | Uses built-in queue-depth and KV-utilization thresholds. |
| **`latency`** | — | ✅ Always enabled | Uses more aggressive built-in thresholds. |
| **`load`** | — | ✅ Always enabled | Uses the queue-token and KV-utilization thresholds you configure. |
| **`sla`** | ✅ Optional; enabled by default | ✅ Optional | Honors `enable_throughput_scaling` and `enable_load_scaling`; at least one must be enabled. |

For `throughput`, `latency`, and `load`, the Planner enables load-based scaling, disables throughput-based scaling, and ignores both `enable_*_scaling` fields. The `sla` target is the only target that lets you select either scaling method or combine them.

**We recommend starting with the default `throughput` target** because it requires no configuration. Switch to `latency` for latency-sensitive workloads, `load` for explicit prefill queue token and decode KV cache utilization thresholds, or `sla` for precise SLA targeting with native AIC or FPM-based performance modeling.

> **New to the Planner?** Start with the [Planner Guide](planner-guide.md) for a complete workflow including profiling and deployment.

> **Need multi-DGD coordination?** See the [Global Planner Guide](global-planner-guide.md) for shared-policy coordination across multiple DGDs and single-endpoint multi-pool deployments.

## Choose an Optimization Target

- **Without a specific SLA:** Choose the default `throughput` target for a balance of throughput and GPU use, or choose `latency` to scale up earlier and keep queues shorter. Both targets use load-based scaling automatically, with no SLA values or profiling data required.
- **With a specific SLA:** Choose the `sla` target and enable throughput-based and load-based scaling together. Throughput-based scaling provides a stable capacity floor, while load-based scaling responds to bursts above that floor. Native AIC or bootstrap FPMs make the performance model ready sooner; otherwise it warms from live FPMs.

For topology, target, runtime environment, dependencies, and a recommended SLA configuration, see [Choose a Planner Mode](choose-planner-mode.md).

## Quick Start

### Prerequisites

- Dynamo platform installed on Kubernetes ([Installation Guide](../../../../kubernetes/installation/install-dynamo.md))
- For the `sla` target, kube-prometheus-stack installed ([Metrics Setup](../../../../kubernetes/operations/observability.mdx))

### Default Target (zero config)

The planner works out of the box with no configuration needed. By default, `optimization_target` is set to `throughput`, which uses static thresholds on queue depth and KV cache utilization — no SLAs or profiling required:

```yaml
# Minimal planner config — uses throughput optimization by default
features:
  planner:
    mode: disagg
    backend: vllm
```

For latency-sensitive workloads:

```yaml
features:
  planner:
    mode: disagg
    backend: vllm
    optimization_target: latency
```

### SLA-Based Scaling (advanced)

For precise SLA targeting with native AIC estimates, optional bootstrap profiling data, or live FPM warmup, set `optimization_target: sla`:

```yaml
features:
  planner:
    optimization_target: sla
    enable_throughput_scaling: true
    enable_load_scaling: true
    ttft_ms: 500.0
    itl_ms: 50.0
    pre_deployment_sweeping_mode: rapid
```

The fastest path to SLA-based scaling is through a DynamoGraphDeploymentRequest,
which automatically profiles your model. See
[DGDR Templates](../../../../recipes/kubernetes-templates/dgdr.mdx) for copyable DGDR manifests.

See [Planner Guide](planner-guide.md) for the full workflow.

## Current Limitations

### Load-based scaling

Load-based scaling has the following known limitations. Throughput-based scaling is not affected by any of these.

**Requires ForwardPassMetrics (FPM).** Load-based scaling uses per-engine per-iteration metrics delivered via the Dynamo event plane (ForwardPassMetrics). The KV Router is **not** required for load-based scaling. FPM availability by backend:

- **vLLM**: supported. Automatically enabled when the engine uses `InstrumentedScheduler` and `DYN_FORWARDPASS_METRIC_PORT` is set.
- **TensorRT-LLM**: supported, including attention-DP. Enabled with `--fpm-trace`, `DYN_FORWARDPASS_METRIC_PORT` or `--publish-metrics`, each of which also turns on the engine's `enable_iter_perf_stats`; `--publish-kv-events` does not enable it. Dynamo publishes one FPM channel per attention-DP rank and disables FPM emission if the runtime schema is missing required fields.
- **SGLang**: supported. Enabled when `DYN_FORWARDPASS_METRIC_PORT` is set; requires the upstream FPM module, which ships in the SGLang runtime as of `sglang==0.5.13.post1` (SGLang >= v0.5.13). See the [SGLang FPM section](../backends/observability.mdx#forward-pass-metrics-fpm).

FPM delivery alone does not establish decode scaling support: KV-utilization
decisions also require the worker's KV capacity metadata. TensorRT-LLM
deployments that omit `total_kv_blocks` or `kv_cache_block_size` cannot use that
decode scaling path. When the scaling decision reports `missing_engine_metadata`,
`dynamo_planner_signal_unavailable{component="decode",signal="load_inputs"}`
is set. The decision logs identify the missing capacity metadata.

### General

**Sidecar engines.** The Planner scales workers that run in process (`dynamo.vllm`, `dynamo.sglang`, `dynamo.trtllm`). [Sidecar engines](../../concepts/system-architecture/sidecar-backends.mdx) do not support the Planner yet.

**In-flight requests during scale-down.** When the Planner scales down a worker, the worker is terminated without waiting for in-flight requests to complete. Requests that were mid-prefill on the terminated worker will fail. In disaggregated deployments, this can also affect decode workers that were waiting on KV cache transfers from the terminated prefill worker. **Workaround:** For an aggregated deployment, set `min_endpoint`. For a disaggregated deployment, set `min_endpoint` to apply the same floor to prefill and decode, or set `prefill_min_endpoint` and `decode_min_endpoint` when the components need different floors. For a single-component deployment, set the active role's field; when that field is unset, `min_endpoint` supplies the active role. With `optimization_target: sla`, a lower `load_scaling_down_sensitivity` value reduces model-based scale-down events; the endpoint floors are what keep capacity on an idle pool.

## Documentation

| Document | Description |
|----------|-------------|
| [Choose a Planner Mode](choose-planner-mode.md) | Topology, target, scaling method, environment, and dependency decisions |
| [Planner Design](planner-design.md) | Architecture and algorithm internals |
| [Planner Guide](planner-guide.md) | Deployment, configuration, integration |
| [Verify and Monitor the Planner](verify-and-monitor-the-planner.mdx) | Check that the Planner sees your workers and scales them; metrics and decision reasons |
| [Troubleshoot the Planner](troubleshoot-the-planner.mdx) | Symptoms and fixes when the Planner does not scale, or scales at the wrong load |
| [Planner Examples](planner-examples.md) | Planner-specific configuration examples |
| [Global Planner Guide](global-planner-guide.md) | Multi-DGD coordination, shared GPU budgets, single-endpoint multi-pool deployments |
| [Simulate Planner Decisions with AISimulate](aisimulate-planner-replay.mdx) | Replay a trace through the Planner offline, including the experimental retune |
| [Write a Planner Plugin](write-a-planner-plugin.mdx) | Add your own forecast, proposal or limit as a gRPC plugin |
| [DGDR Templates](../../../../recipes/kubernetes-templates/dgdr.mdx) | DGDR YAML examples, sample configurations, advanced patterns |
| [Tune the Planner](../../../../kubernetes/auto-deployment/dynamo-planner.mdx) (Deployment tab) | Pick the optimization target and scaling knobs for a Kubernetes deployment, and validate the choice |
| [Planner Live Retune](../../../../kubernetes/auto-deployment/planner-live-retune.md) (Deployment tab) | Let the Planner tune the KV router and its own scaling parameters on a running deployment |
| [Example: Planner Goodput-per-GPU Sweep](../ai-simulate-experimental/sweeper-experimental/planner-goodput-per-gpu-sweep.md) (Simulation) | A simulated search over Planner policies |

## Configuration Reference

### Key PlannerConfig Fields

The planner process is launched with `--config /path/to/planner_config.json`.
DGDR planner features and generated ConfigMaps are materialized into these
`PlannerConfig` fields.

| Field | Default | Description |
|-------|---------|-------------|
| **Common** | | |
| `namespace` | `$DYN_NAMESPACE` or `dynamo` | Dynamo logical namespace |
| `backend` | `vllm` | Backend framework (`sglang`, `trtllm`, `vllm`) |
| `mode` | `disagg` | Planner mode (`disagg`, `prefill`, `decode`, `agg`) |
| `optimization_target` | `throughput` | Scaling target: `throughput` (queue/util thresholds), `latency` (aggressive low-latency), `load` (user-defined prefill queue and decode KV utilization thresholds), `sla` (AIC core performance modeling for SLA targeting) |
| `environment` | `kubernetes` | Deployment environment |
| `ttft_ms` | `500.0` | Target Time To First Token (ms) |
| `itl_ms` | `50.0` | Target Inter-Token Latency (ms) |
| `max_gpu_budget` | `8` | Maximum GPUs across all workers |
| `min_endpoint` | `1` | Replica floor for aggregated mode, the same floor for prefill and decode in disaggregated mode, or the active role in single-component mode when its role-specific field is `null` |
| `prefill_min_endpoint` | `null` | Prefill replica floor; replaces the prefill value from `min_endpoint` when set |
| `decode_min_endpoint` | `null` | Decode replica floor; replaces the decode value from `min_endpoint` when set |
| `decode_engine_num_gpu` | `null` | GPUs per decode engine; auto-detected from the deployment when unset |
| `prefill_engine_num_gpu` | `null` | GPUs per prefill engine; auto-detected from the deployment when unset |
| `advisory` | `false` | Suggestion-only mode. The Planner computes and reports recommended replica counts, but does not execute scaling actions or change the deployment. Planner-in-the-loop replay honors it too. |
| **Throughput-based scaling** | | |
| `enable_throughput_scaling` | `true` | Enable throughput-based scaling |
| `throughput_adjustment_interval_seconds` | `180` | Seconds between throughput-based scaling decisions |
| `profile_results_dir` | `profiling_results` | Path to profiling data (NPZ/JSON) |
| `load_predictor` | `arima` | Prediction model (`arima`, `prophet`, `kalman`, `constant`) |
| **Load-based scaling** | | |
| `enable_load_scaling` | `false` | Enable load-based scaling |
| `load_adjustment_interval_seconds` | `5` | Seconds between FPM tuning updates and load-based scaling decisions |
| `max_num_fpm_samples` | `64` | Maximum retained FPM observations for online tuning or regression |
| `fpm_sample_bucket_size` | `16` | Number of buckets for observation retirement (must be perfect square) |
| `load_scaling_down_sensitivity` | `80` | SLA-mode scale-down sensitivity 0-100 (100=aggressive). 0 blocks model-based scale-down, but a fully idle pool still shrinks one replica at a time to its endpoint floor (minimum 1); see [Unavailable Scaling Inputs](planner-guide.md#unavailable-scaling-inputs). Ignored unless `optimization_target` is `sla` |
| `load_min_observations` | `5` | Minimum observations before regression activates |
| `prefill_scale_up_queue_tokens` / `prefill_scale_down_queue_tokens` | `null` | Queue token thresholds for `optimization_target: load` prefill scaling. |
| `decode_scale_up_kv_rate` / `decode_scale_down_kv_rate` | `null` | Decode KV utilization thresholds for `optimization_target: load` decode scaling. |
| **Plugin pipeline** | | |
| `scheduling.scale_interval_seconds` | gcd of enabled builtin intervals | Base pipeline cadence. Plugins fire according to their own execution intervals. |
| `scheduling.tick_max_duration_seconds` | `30.0` | Deadline for one full plugin pipeline tick. |
| `plugin_registration.transport.request_timeout_seconds` | `5.0` | Per-plugin RPC timeout. |

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `DYN_NAMESPACE` | `dynamo` | Dynamo logical namespace |
| `DYN_PARENT_DGD_K8S_NAME` | (required) | Parent DGD K8s resource name |
| `PROMETHEUS_ENDPOINT` | `http://prometheus-kube-prometheus-prometheus.monitoring.svc.cluster.local:9090` | Prometheus URL |
| `PLANNER_PROMETHEUS_PORT` | `0` (disabled) | Port for planner's own Prometheus metrics |

## Monitoring

### Grafana Dashboard

Deploy the planner dashboard:

```bash
kubectl apply -n monitoring -f deploy/observability/grafana-planner-dashboard-configmap.yaml
```

The dashboard shows:
- Worker counts and GPU usage over time
- Observed TTFT, ITL, request rate, sequence lengths
- Predicted load and recommended replica counts
- Engine perf model status

### Prometheus Metrics

When `PLANNER_PROMETHEUS_PORT` is set, the planner serves its own metrics endpoint. Exported series use the `dynamo_planner_*` naming convention (underscores and standard unit suffixes), replacing older `planner:*`-style names.

**Throughput-based scaling** pulls traffic metrics from the cluster-wide Prometheus server:
- Request count and duration
- TTFT and ITL distributions
- Input/output sequence lengths

Planner can read these traffic signals from either the public `Frontend` or a pool-local `LocalRouter`. Use `throughput_metrics_source: "frontend"` for a single-DGD deployment. Use `throughput_metrics_source: "router"` for GlobalPlanner / multi-pool deployments so each pool Planner reads its own router traffic instead of the shared public endpoint.

| Planner input | Frontend source | Router source |
|---|---|---|
| Request count | `dynamo_frontend_requests_started_total` | `dynamo_component_router_requests_started_total` |
| TTFT | `dynamo_frontend_time_to_first_token_seconds` | `dynamo_component_router_time_to_first_token_seconds` |
| ITL | `dynamo_frontend_inter_token_latency_seconds` | `dynamo_component_router_inter_token_latency_seconds` |
| Request duration | `dynamo_frontend_request_duration_seconds` | `dynamo_component_request_duration_seconds` until router-specific duration metrics are available |
| Input sequence length / ISL | `dynamo_frontend_input_sequence_tokens` | `dynamo_component_router_input_sequence_tokens` |
| Output sequence length / OSL | `dynamo_frontend_output_sequence_tokens` | `dynamo_component_router_output_sequence_tokens` |
| KV hit rate | `dynamo_component_router_kv_hit_rate` | `dynamo_component_router_kv_hit_rate` |

The throughput planner uses request count, ISL, OSL, and optional KV hit rate as the core traffic forecast inputs. The router component metric supplies KV hit rate for both traffic metric sources. TTFT, ITL, and request duration are also scraped and exported as observed diagnostics.

The request-count metrics increase when the Frontend accepts a request or the router scheduler admits it, before the response completes. Planner falls back to the corresponding completed-request counter when an older Frontend or router does not expose the started counter. This compatibility fallback can underestimate demand during backpressure.

**Load-based scaling** uses ForwardPassMetrics (FPM) from the Dynamo event plane:
- Per-iteration wall time, scheduled prefill/decode tokens, and queued request status
- Delivered via `FpmEventSubscriber` with automatic engine discovery and lifecycle tracking
- No router `/metrics` scraping required

FPM observes engine-side scheduled and queued work. It does not include requests still queued in the `LocalRouter` before engine assignment.

Core gauges on the planner port include replica counts (`dynamo_planner_num_prefill_replicas`, `dynamo_planner_num_decode_replicas`), observed traffic (`dynamo_planner_observed_*`), replica recommendations (`dynamo_planner_predicted_num_prefill_replicas`, `dynamo_planner_predicted_num_decode_replicas`), and cumulative `dynamo_planner_gpu_hours`.

Throughput prediction gauges `dynamo_planner_predicted_requests_per_second`, `dynamo_planner_predicted_input_sequence_tokens`, and `dynamo_planner_predicted_output_sequence_tokens` are wired from throughput-scaling traffic prediction and exposed alongside observed sequence-length metrics.

### Advisory mode

Set `advisory: true` to run the local Planner in suggestion-only mode. This is recommended when you are evaluating a new Planner configuration, validating SLA targets, or reviewing how the Planner would react to production traffic before allowing it to scale workers.

In advisory mode, the Planner still observes traffic and FPM data, computes recommended prefill and decode replica counts, logs recommendation summaries, exports predicted replica metrics, and includes recommendations in diagnostics reports. The recommendations are not applied as scaling decisions: the Planner does not execute scaling actions, send replica changes to Kubernetes or GlobalPlanner, or mutate the deployment. A planner-in-the-loop replay of an advisory configuration keeps the simulated deployment fixed, reports the recommendations, and records [retune](planner-guide.md#periodic-retune-experimental) decisions, which run only in simulation, without applying them; see [Replay in Advisory Mode](aisimulate-planner-replay.mdx#replay-in-advisory-mode).

#### Diagnostics metrics

Additional series support dashboards and offline analysis:

- **Perf-model latency estimates:** `dynamo_planner_estimated_ttft_ms` and `dynamo_planner_estimated_itl_ms` reflect the maximum estimated TTFT and ITL from the engine perf model across engines.
- **Engine capacity:** `dynamo_planner_engine_prefill_capacity_requests_per_second` and `dynamo_planner_engine_decode_capacity_requests_per_second` report single-engine prefill and decode capacity under the configured SLA.
- **Scaling decision reasons:** `dynamo_planner_load_scaling_decision` and `dynamo_planner_throughput_scaling_decision` are Enum gauges whose state labels encode why each mode chose to scale, hold, or skip (for example `scale_up`, `no_fpm_data`, `set_lower_bound`).
- **Per-engine FPM queue depths:** `dynamo_planner_engine_queued_prefill_tokens`, `dynamo_planner_engine_queued_decode_kv_tokens`, and `dynamo_planner_engine_inflight_decode_kv_tokens` are labeled with `worker_id` and `dp_rank` for each engine.

### HTML diagnostics reports

The planner can emit periodic, self-contained HTML diagnostics files with interactive Plotly charts.

Configure this in `PlannerConfig` (or the equivalent YAML / constructor wiring your deployment uses):

- `report_interval_hours`: interval in **simulated** time between reports (default `24.0` hours); set to `None` to disable.
- `report_output_dir`: directory where HTML files are written (default `./planner_reports`).
- `live_dashboard_port`: port for a real-time HTTP dashboard (default `8080`). Set to `0` to disable. An aiohttp server starts on the given port and serves the current accumulated snapshot data as an interactive Plotly report at `http://<host>:<port>/`. Unlike periodic reports, the live dashboard does **not** clear snapshots — it always shows all data accumulated since the last periodic report (or since startup if periodic reports are disabled).

Reports aggregate per-tick snapshots and use `TickInput.now_s` for timestamps, so they behave the same in live runs (wall clock) and in **replay** with a simulated clock. Typical charts cover worker counts, recommended replica counts, observed versus estimated latencies versus SLA targets, request rate, engine capacity, scaling decision timelines, and input/output sequence lengths. In the Replica Counts plot, actual replicas are shown as lines and the Planner's recommended prefill and decode replica counts are shown as discrete markers at the ticks where recommendations were produced. This is especially useful with `advisory: true` because those recommendations are suggestions only.
