---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Engine Observability
subtitle: The metrics, traces, and dashboards an engine worker exposes through Dynamo, whichever engine you run
---

Every engine worker exposes Prometheus metrics on Dynamo's system port at `/metrics`: Dynamo's own worker metrics, with the same names for every engine, alongside the engine's native metrics. Dashboards and alerts built on the Dynamo metrics keep working when you change between in-process engines; sidecar engines expose fewer metrics. The engine-specific metrics, and how to turn on tracing for each engine, are in the tabs below:

| Engine | What it adds |
| --- | --- |
| vLLM | Request, latency, scheduler, and disaggregation metrics |
| SGLang | Prometheus metrics, forward pass telemetry, distributed tracing, and Grafana dashboards |
| TensorRT-LLM | Request, latency, and KV cache transfer metrics |

## Overview

<Tabs>
<Tab title="vLLM">

When running vLLM through Dynamo, vLLM engine metrics are automatically passed through and exposed on Dynamo's `/metrics` endpoint, on the port set by `DYN_SYSTEM_PORT` (the launch scripts use 8081). This allows you to access both vLLM engine metrics (prefixed with `vllm:`) and Dynamo runtime metrics (prefixed with `dynamo_*`) from a single worker backend endpoint.

**For the complete and authoritative list of all vLLM metrics**, always refer to the [official vLLM Metrics Design documentation](https://docs.vllm.ai/en/stable/design/metrics.html).

For LMCache setup and its separate metrics endpoint, see
[KV Cache Offloading](../../../../cli/kv-cache-offloading/overview.mdx).

For Dynamo runtime metrics, see the [Metrics Catalog](../../../../reference/observability/metrics-catalog.mdx).

For a visualization walkthrough, see [Metrics and Dashboards](../../../../cli/operations/observability.mdx#view-metrics-and-dashboards).

</Tab>
<Tab title="SGLang">

This guide covers metrics, tracing, and visualization for SGLang deployments running through Dynamo.

</Tab>
<Tab title="TensorRT-LLM">

For general TensorRT-LLM features and configuration, see the [Reference Guide](tensorrt-llm/reference-guide.md).

---

When running TensorRT-LLM through Dynamo, TensorRT-LLM's Prometheus metrics are automatically passed through and exposed on Dynamo's `/metrics` endpoint, on the port set by `DYN_SYSTEM_PORT` (the launch scripts use 8081). This allows you to access both TensorRT-LLM engine metrics (prefixed with `trtllm_`) and Dynamo runtime metrics (prefixed with `dynamo_*`) from a single worker backend endpoint.

Additional performance metrics are available via non-Prometheus APIs (see [Non-Prometheus Performance Metrics](#non-prometheus-performance-metrics) below).

TensorRT-LLM exposes a small set of basic Prometheus metrics. The `trtllm_` prefix is added by Dynamo.

For Dynamo runtime metrics, see the [Metrics Catalog](../../../../reference/observability/metrics-catalog.mdx).

For a visualization walkthrough, see [Metrics and Dashboards](../../../../cli/operations/observability.mdx#view-metrics-and-dashboards).

</Tab>
</Tabs>

## Prometheus Metrics

<Tabs>
<Tab title="vLLM">

### Environment Variables and Flags

| Variable | Description | Default | Example |
|----------|-------------|---------|---------|
| `DYN_SYSTEM_PORT` | System metrics/health port. Required to expose `/metrics` endpoint. | `-1` (disabled) | `8081` |
| `DYN_EXTRA_METRIC_PREFIXES` | Comma-separated metric-name prefixes to expose in addition to the built-in allowlist (`vllm:`, `lmcache:`). See [Exposing Custom Component Metrics](#exposing-custom-component-metrics). Only effective when `disable_log_stats` is false (the default). | unset | `myconnector_` |

#### Exposing Custom Component Metrics

The worker exposes only engine metrics whose names start with a built-in allowlist (`vllm:` and `lmcache:` on vLLM; `sglang:` and `trtllm_` on the other backends). Metrics emitted by custom components loaded into the engine process - for example a custom KV connector - are silently dropped. Set `DYN_EXTRA_METRIC_PREFIXES` to append your own prefixes:

```bash
# Start the worker with the extra prefix
DYN_SYSTEM_PORT=8081 DYN_EXTRA_METRIC_PREFIXES=myconnector_ python -m dynamo.vllm --model <model_name>

# Before (variable unset): no output - the series are filtered out
# After: the connector's series appear alongside the vllm: series
curl -s localhost:8081/metrics | grep "^myconnector_"
```

Notes:

- Matching is a literal prefix match: include the trailing separator - `myconnector` would also match `myconnectorfoo_*`. Whitespace around commas is trimmed and empty segments are ignored.
- Extra series get the standard `dynamo_namespace`, `dynamo_component`, `dynamo_endpoint`, and `worker_id` labels injected, so they aggregate in Prometheus like native engine series.
- The variable is read by the worker process at metrics-setup time, not by the frontend. On Kubernetes, set it in the worker container's environment:

```yaml
apiVersion: nvidia.com/v1alpha1
kind: DynamoGraphDeployment
metadata:
  name: vllm-custom-metrics
spec:
  services:
    Worker:
      componentType: worker
      extraPodSpec:
        mainContainer:
          env:
            - name: DYN_EXTRA_METRIC_PREFIXES
              value: "myconnector_"
```

- On vLLM this only takes effect when `disable_log_stats` is false (the default); otherwise the engine-metrics path is not registered at all.
- On vLLM, in the multiprocess conflict-fallback path (when the `.db` collector cannot merge into the global registry and two separate callbacks are used), only database-backed metrics - standard `Counter`/`Gauge`/`Histogram` types - are covered. Metrics from custom in-memory collectors are not exposed on that path. Normal multiprocess and single-process deployments are unaffected.

### Getting Started Quickly

This is a single machine example.

#### Start Observability Stack

To visualize metrics with Prometheus and Grafana, start the stack as described in
[Install Observability](../../../../cli/installation/observability.mdx).

#### Launch Dynamo Components

The launch scripts in `examples/backends/vllm/launch/` already enable metrics on port 8081 by default. For example:

```bash
cd $DYNAMO_HOME/examples/backends/vllm
bash launch/agg.sh
```

Once the deployment is running, send a request and check metrics:

```bash
curl -s localhost:8081/metrics | grep "^vllm:"
```

### Exposed Metrics

vLLM exposes metrics in Prometheus Exposition Format text at the `/metrics` HTTP endpoint. All vLLM engine metrics use the `vllm:` prefix and include labels (e.g., `model_name`, `finished_reason`, `scheduling_event`) to identify the source.

**Example Prometheus Exposition Format text:**

```
# HELP vllm:request_success_total Number of successfully finished requests.
# TYPE vllm:request_success_total counter
vllm:request_success_total{finished_reason="length",model_name="meta-llama/Llama-3.1-8B"} 15.0
vllm:request_success_total{finished_reason="stop",model_name="meta-llama/Llama-3.1-8B"} 150.0

# HELP vllm:time_to_first_token_seconds Histogram of time to first token in seconds.
# TYPE vllm:time_to_first_token_seconds histogram
vllm:time_to_first_token_seconds_bucket{le="0.001",model_name="meta-llama/Llama-3.1-8B"} 0.0
vllm:time_to_first_token_seconds_bucket{le="0.005",model_name="meta-llama/Llama-3.1-8B"} 5.0
vllm:time_to_first_token_seconds_count{model_name="meta-llama/Llama-3.1-8B"} 165.0
vllm:time_to_first_token_seconds_sum{model_name="meta-llama/Llama-3.1-8B"} 89.38
```

**Note:** The specific metrics shown above are examples and may vary depending on your vLLM version. Always inspect your actual `/metrics` endpoint or refer to the [official documentation](https://docs.vllm.ai/en/stable/design/metrics.html) for the current list.

#### Metric Categories

vLLM provides metrics in the following categories (all prefixed with `vllm:`):

- **Request metrics** - Request success, failure, and completion tracking
- **Performance metrics** - Latency, throughput, and timing measurements
- **Resource usage** - System resource consumption
- **Scheduler metrics** - Scheduling and queue management
- **Disaggregation metrics** - Metrics specific to disaggregated deployments (when enabled)

**Note:** Specific metrics are subject to change between vLLM versions. Always refer to the [official documentation](https://docs.vllm.ai/en/stable/design/metrics.html) or inspect the `/metrics` endpoint for your vLLM version.

### Available Metrics

The official vLLM documentation includes complete metric definitions with:
- Detailed explanations and design rationale
- Counter, Gauge, and Histogram metric types
- Metric labels (e.g., `model_name`, `finished_reason`, `scheduling_event`)
- Information about v1 metrics migration
- Future work and deprecated metrics

For the complete and authoritative list of all vLLM metrics, see the [official vLLM Metrics Design documentation](https://docs.vllm.ai/en/stable/design/metrics.html).

### LMCache Metrics

The `lmcache server` runs as an out-of-process sidecar and exposes its metrics (prefixed `lmcache_mp_`) on its own HTTP admin port (default `:8080/metrics`). vLLM and Dynamo metrics remain on Dynamo's `:8081/metrics`.

To try it out, use the LMCache launch script:

```bash
cd $DYNAMO_HOME/examples/backends/vllm
bash launch/agg_lmcache_mp.sh
```

Send a request and view LMCache metrics:

```bash
curl -s localhost:8080/metrics | grep '^lmcache_mp_'
```

#### Troubleshooting

Troubleshooting LMCache-related metrics and logs is documented in:

- [KV Cache Offloading](../../../../cli/kv-cache-offloading/overview.mdx)

**For complete LMCache configuration and metric details**, see:
- [KV Cache Offloading](../../../../cli/kv-cache-offloading/overview.mdx) - Local setup and verification
- [LMCache Observability Documentation](https://docs.lmcache.ai/mp/observability.html) - Complete metrics reference

### Implementation Details

- vLLM v1 uses multiprocess metrics collection via `prometheus_client.multiprocess`
- `PROMETHEUS_MULTIPROC_DIR`: (optional). By default, Dynamo automatically manages this environment variable, setting it to a temporary directory where multiprocess metrics are stored as memory-mapped files. Each worker process writes its metrics to separate files in this directory, which are aggregated when `/metrics` is scraped. Users only need to set this explicitly where complete control over the metrics directory is required.
- Dynamo uses `MultiProcessCollector` to aggregate metrics from all worker processes
- Metrics on Dynamo's `:8081/metrics` are filtered to `vllm:*` and `dynamo_*` series. `lmcache_mp_*` series are served by the `lmcache server` process on its own `:8080/metrics`.
- The integration uses Dynamo's `register_engine_metrics_callback()` function with the global `REGISTRY`
- Metrics appear after vLLM engine initialization completes
- vLLM v1 metrics are different from v0 - see the [official documentation](https://docs.vllm.ai/en/stable/design/metrics.html) for migration details

</Tab>
<Tab title="SGLang">

When running SGLang through Dynamo, SGLang engine metrics are automatically passed through and exposed on Dynamo's `/metrics` endpoint, on the port set by `DYN_SYSTEM_PORT` (the launch scripts use 8081). This allows you to access both SGLang engine metrics (prefixed with `sglang:`) and Dynamo runtime metrics (prefixed with `dynamo_*`) from a single worker backend endpoint.

**For the complete and authoritative list of all SGLang metrics**, always refer to the [official SGLang Production Metrics documentation](https://docs.sglang.io/docs/references/production_metrics).

For Dynamo runtime metrics, see the [Metrics Catalog](../../../../reference/observability/metrics-catalog.mdx).

For a visualization walkthrough, see [Metrics and Dashboards](../../../../cli/operations/observability.mdx#view-metrics-and-dashboards).

### Environment Variables

| Variable | Description | Default | Example |
|----------|-------------|---------|---------|
| `DYN_SYSTEM_PORT` | System metrics/health port | `-1` (disabled) | `8081` |
| `DYN_EXTRA_METRIC_PREFIXES` | Comma-separated metric-name prefixes to expose in addition to the built-in allowlist (`sglang:`). See [Exposing Custom Component Metrics](#exposing-custom-component-metrics). | unset | `myconnector_` |

### Getting Started Quickly

This is a single machine example.

#### Start Observability Stack

To visualize metrics with Prometheus and Grafana, start the stack as described in
[Install Observability](../../../../cli/installation/observability.mdx).

#### Launch Dynamo Components

Launch a frontend and SGLang backend to test metrics:

```bash
# Start frontend (default port 8000, override with --http-port or DYN_HTTP_PORT env var)
$ python -m dynamo.frontend

# Enable system metrics server on port 8081
$ DYN_SYSTEM_PORT=8081 python -m dynamo.sglang --model <model_name> --enable-metrics
```

Wait for the SGLang worker to start, then send requests and check metrics:

```bash
# Send a request
curl -H 'Content-Type: application/json' \
-d '{
  "model": "<model_name>",
  "max_completion_tokens": 100,
  "messages": [{"role": "user", "content": "Explain why Roger Federer is considered one of the greatest tennis players of all time"}]
}' \
http://localhost:8000/v1/chat/completions

# Check metrics from the worker
curl -s localhost:8081/metrics | grep "^sglang:"
```

### Exposed Metrics

SGLang exposes metrics in Prometheus Exposition Format text at the `/metrics` HTTP endpoint. All SGLang engine metrics use the `sglang:` prefix and include labels (e.g., `model_name`, `engine_type`, `tp_rank`, `pp_rank`) to identify the source.

**Example Prometheus Exposition Format text:**

```
# HELP sglang:prompt_tokens_total Number of prefill tokens processed.
# TYPE sglang:prompt_tokens_total counter
sglang:prompt_tokens_total{model_name="meta-llama/Llama-3.1-8B-Instruct"} 8128902.0

# HELP sglang:generation_tokens_total Number of generation tokens processed.
# TYPE sglang:generation_tokens_total counter
sglang:generation_tokens_total{model_name="meta-llama/Llama-3.1-8B-Instruct"} 7557572.0

# HELP sglang:cache_hit_rate The cache hit rate
# TYPE sglang:cache_hit_rate gauge
sglang:cache_hit_rate{model_name="meta-llama/Llama-3.1-8B-Instruct"} 0.0075
```

**Note:** The specific metrics shown above are examples and may vary depending on your SGLang version. Always inspect your actual `/metrics` endpoint or refer to the [official documentation](https://docs.sglang.io/docs/references/production_metrics) for the current list.

### Metric Categories

SGLang provides metrics in the following categories (all prefixed with `sglang:`):

- **Throughput metrics** - Token processing rates
- **Resource usage** - System resource consumption
- **Latency metrics** - Request and token latency measurements
- **Disaggregation metrics** - Metrics specific to disaggregated deployments (when enabled)

**Note:** Specific metrics are subject to change between SGLang versions. Always refer to the [official documentation](https://docs.sglang.io/docs/references/production_metrics) or inspect the `/metrics` endpoint for your SGLang version.

### Available Metrics

The official SGLang documentation includes complete metric definitions with:
- HELP and TYPE descriptions
- Counter, Gauge, and Histogram metric types
- Metric labels (e.g., `model_name`, `engine_type`, `tp_rank`, `pp_rank`)
- Setup guide for Prometheus + Grafana monitoring
- Troubleshooting tips and configuration examples

For the complete and authoritative list of all SGLang metrics, see the [official SGLang Production Metrics documentation](https://docs.sglang.io/docs/references/production_metrics).

### Implementation Details

- SGLang uses multiprocess metrics collection via `prometheus_client.multiprocess.MultiProcessCollector`
- Metrics are filtered by the `sglang:` prefix before being exposed
- The integration uses Dynamo's `register_engine_metrics_callback()` function
- Metrics appear after SGLang engine initialization completes

---

</Tab>
<Tab title="TensorRT-LLM">

### Environment Variables

| Variable | Description | Default | Example |
|----------|-------------|---------|---------|
| `DYN_SYSTEM_PORT` | System metrics/health port | `-1` (disabled) | `8081` |
| `DYN_EXTRA_METRIC_PREFIXES` | Comma-separated metric-name prefixes to expose in addition to the built-in allowlist (`trtllm_`). See [Exposing Custom Component Metrics](#exposing-custom-component-metrics). | unset | `myconnector_` |

### Getting Started Quickly

This is a single machine example.

#### Start Observability Stack

To visualize metrics with Prometheus and Grafana, start the stack as described in
[Install Observability](../../../../cli/installation/observability.mdx).

#### Launch Dynamo Components

Launch a frontend and TensorRT-LLM backend to test metrics:

```bash
# Start frontend (default port 8000, override with --http-port or DYN_HTTP_PORT env var)
$ python -m dynamo.frontend

# Enable system metrics server on port 8081 and TRT-LLM metrics collection
$ DYN_SYSTEM_PORT=8081 python -m dynamo.trtllm --model <model_name> \
    --publish-metrics --publish-per-request-metrics
```

**Note:** The `backend` must be set to `"pytorch"` for metrics collection (enforced in `components/src/dynamo/trtllm/main.py`). TensorRT-LLM's `MetricsCollector` integration has only been tested/validated with the PyTorch backend.

`--publish-metrics` exposes metrics on this worker's own endpoint. It also
publishes the per-rank used-block count that the frontend's optional
`--active-decode-blocks-threshold` reads. The KV router's per-worker scoring
(`worker_logit`) never reads that sample - it takes overlap from KV events and
load from its own active-sequence tracking - so enabling `--publish-metrics`
does not change KV-aware ranking. It is not inert, though: with that threshold
set, the published count is OR-ed with the router's own decode-block estimate,
and a worker marked overloaded leaves the candidate set until it recovers.

`--publish-per-request-metrics` adds TensorRT-LLM's per-request metrics: the
request latency and token series under [Available Metrics](#available-metrics)
and the [KV cache transfer metrics](#kv-cache-transfer-metrics-disaggregated-deployments).
It requires `--publish-metrics` and is off by default, because the worker
processes per-request metrics for every finished request, which costs serving
throughput, most with long prompts. The frontend's request latency metrics do
not need it.

Because the Planner's forward-pass metrics read the same iteration statistics,
`--publish-metrics` publishes those too; `--fpm-trace` and
`DYN_FORWARDPASS_METRIC_PORT`, the opt-in the other backends use, enable them
without the Prometheus surface. KV-event publication is configured
independently with `--publish-kv-events`. Use both publishing flags when a
worker must publish both event and metric telemetry. For backward
compatibility, the deprecated `--publish-events-and-metrics` flag continues to
enable both controls for one release.

Wait for the TensorRT-LLM worker to start, then send requests and check metrics:

```bash
# Send a request
curl -H 'Content-Type: application/json' \
-d '{
  "model": "<model_name>",
  "max_completion_tokens": 100,
  "messages": [{"role": "user", "content": "Explain why Roger Federer is considered one of the greatest tennis players of all time"}]
}' \
http://localhost:8000/v1/chat/completions

# Check metrics from the worker
curl -s localhost:8081/metrics | grep "^trtllm_"
```

### Exposed Metrics

TensorRT-LLM exposes metrics in Prometheus Exposition Format text at the `/metrics` HTTP endpoint. All TensorRT-LLM engine metrics use the `trtllm_` prefix and include labels (e.g., `model_name`, `engine_type`, `finished_reason`) to identify the source.

**Note:** TensorRT-LLM uses `model_name` instead of Dynamo's standard `model` label convention.

**Example Prometheus Exposition Format text:**

```
# HELP trtllm_request_success_total Count of successfully processed requests.
# TYPE trtllm_request_success_total counter
trtllm_request_success_total{model_name="Qwen/Qwen3-0.6B",engine_type="trtllm",finished_reason="stop"} 150.0
trtllm_request_success_total{model_name="Qwen/Qwen3-0.6B",engine_type="trtllm",finished_reason="length"} 5.0

# HELP trtllm_time_to_first_token_seconds Histogram of time to first token in seconds.
# TYPE trtllm_time_to_first_token_seconds histogram
trtllm_time_to_first_token_seconds_bucket{le="0.01",model_name="Qwen/Qwen3-0.6B",engine_type="trtllm"} 0.0
trtllm_time_to_first_token_seconds_bucket{le="0.05",model_name="Qwen/Qwen3-0.6B",engine_type="trtllm"} 12.0
trtllm_time_to_first_token_seconds_count{model_name="Qwen/Qwen3-0.6B",engine_type="trtllm"} 150.0
trtllm_time_to_first_token_seconds_sum{model_name="Qwen/Qwen3-0.6B",engine_type="trtllm"} 8.75

# HELP trtllm_e2e_request_latency_seconds Histogram of end to end request latency in seconds.
# TYPE trtllm_e2e_request_latency_seconds histogram
trtllm_e2e_request_latency_seconds_bucket{le="0.5",model_name="Qwen/Qwen3-0.6B",engine_type="trtllm"} 25.0
trtllm_e2e_request_latency_seconds_count{model_name="Qwen/Qwen3-0.6B",engine_type="trtllm"} 150.0
trtllm_e2e_request_latency_seconds_sum{model_name="Qwen/Qwen3-0.6B",engine_type="trtllm"} 45.2

# HELP trtllm_time_per_output_token_seconds Histogram of time per output token in seconds.
# TYPE trtllm_time_per_output_token_seconds histogram
trtllm_time_per_output_token_seconds_bucket{le="0.1",model_name="Qwen/Qwen3-0.6B",engine_type="trtllm"} 120.0
trtllm_time_per_output_token_seconds_count{model_name="Qwen/Qwen3-0.6B",engine_type="trtllm"} 150.0
trtllm_time_per_output_token_seconds_sum{model_name="Qwen/Qwen3-0.6B",engine_type="trtllm"} 12.5

# HELP trtllm_request_queue_time_seconds Histogram of time spent in WAITING phase for request.
# TYPE trtllm_request_queue_time_seconds histogram
trtllm_request_queue_time_seconds_bucket{le="1.0",model_name="Qwen/Qwen3-0.6B",engine_type="trtllm"} 140.0
trtllm_request_queue_time_seconds_count{model_name="Qwen/Qwen3-0.6B",engine_type="trtllm"} 150.0
trtllm_request_queue_time_seconds_sum{model_name="Qwen/Qwen3-0.6B",engine_type="trtllm"} 32.1
```

**Note:** The specific metrics shown above are examples and may vary depending on your TensorRT-LLM version. Always inspect your actual `/metrics` endpoint for the current list.

#### Metric Categories

TensorRT-LLM provides metrics in the following categories (all prefixed with `trtllm_`):

- **Request metrics** - Request success tracking and latency measurements
- **Performance metrics** - Time to first token (TTFT), time per output token (TPOT), and queue time

**Note:** Metrics may change between TensorRT-LLM versions. Always inspect the `/metrics` endpoint for your version.

### Available Metrics

The following metrics are exposed via Dynamo's `/metrics` endpoint (with the `trtllm_` prefix added by Dynamo) for TensorRT-LLM version 1.1.0rc5. They are per-request metrics, recorded only with `--publish-per-request-metrics`:

- `trtllm_request_success_total` (Counter) - Count of successfully processed requests by finish reason
  - Labels: `model_name`, `engine_type`, `finished_reason`
- `trtllm_e2e_request_latency_seconds` (Histogram) - End-to-end request latency (seconds)
  - Labels: `model_name`, `engine_type`
- `trtllm_time_to_first_token_seconds` (Histogram) - Time to first token, TTFT (seconds)
  - Labels: `model_name`, `engine_type`
- `trtllm_time_per_output_token_seconds` (Histogram) - Time per output token, TPOT (seconds)
  - Labels: `model_name`, `engine_type`
- `trtllm_request_queue_time_seconds` (Histogram) - Time a request spends waiting in the queue (seconds)
  - Labels: `model_name`, `engine_type`

These metric names and availability are subject to change with TensorRT-LLM version updates.

TensorRT-LLM provides Prometheus metrics through the `MetricsCollector` class (see [tensorrt_llm/metrics/collector.py](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/metrics/collector.py)).

#### Additional Operational Metrics

Dynamo adds the following operational metrics for TensorRT-LLM workers. These complement the engine's native metrics above with request-level observability that the engine does not provide. All metrics use the `trtllm_` prefix. Enable their required iteration statistics with `--publish-metrics`.

Metric name constants are defined in `lib/metrics/src/prometheus_names.rs` (`trtllm_additional` module).

##### Request Type Tracking

- `trtllm_request_type_image_total` (Counter) - Total number of requests containing image/multimodal content
  - Labels: `model_name`, `disaggregation_mode`, `engine_type`
- `trtllm_request_type_structured_output_total` (Counter) - Total number of requests using guided/structured decoding (JSON, regex, grammar, etc.)
  - Labels: `model_name`, `disaggregation_mode`, `engine_type`

##### Abort Tracking

- `trtllm_num_aborted_requests_total` (Counter) - Total number of aborted/cancelled requests
  - Labels: `model_name`, `disaggregation_mode`, `engine_type`

##### KV Cache Transfer Metrics (Disaggregated Deployments)

These metrics are only recorded in disaggregated (prefill + decode) deployments when a KV cache transfer actually occurs. They are sourced from TensorRT-LLM's `RequestPerfMetrics.timing_metrics`, so they need `--publish-per-request-metrics`.

- `trtllm_kv_transfer_success_total` (Counter) - Total number of successful KV cache transfers (recorded on the decode worker, when it observes non-zero KV-transfer timing in `RequestPerfMetrics.timing_metrics`). Grows in lock-step with the `_count` of the sibling `trtllm_kv_transfer_latency_seconds` / `trtllm_kv_transfer_bytes` / `trtllm_kv_transfer_speed_gb_s` histograms for the same transfer events.
  - Labels: `model_name`, `disaggregation_mode`, `engine_type`
- `trtllm_kv_transfer_latency_seconds` (Histogram) - KV cache transfer latency per request in seconds
  - Labels: `model_name`, `disaggregation_mode`, `engine_type`
- `trtllm_kv_transfer_bytes` (Histogram) - KV cache transfer size per request in bytes
  - Labels: `model_name`, `disaggregation_mode`, `engine_type`
  - Buckets: 100KB, 500KB, 1MB, 5MB, 10MB, 50MB, 100MB, 500MB, 1GB, 5GB
- `trtllm_kv_transfer_speed_gb_s` (Histogram) - KV cache transfer speed per request in GB/s
  - Labels: `model_name`, `disaggregation_mode`, `engine_type`

### Implementation Details

- **Prometheus Integration**: Uses the `MetricsCollector` class from `tensorrt_llm.metrics` (see [collector.py](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/metrics/collector.py))
- **Dynamo Integration**: Uses `register_engine_metrics_callback()` function with `metric_prefix_filter=["trtllm_"]`
- **Engine Configuration**: `LlmArgs.return_perf_metrics` remains `False`. It enables TensorRT-LLM's detailed per-step timing collector, whose `time_breakdown_metrics` payload Dynamo never reads and which costs measurable throughput. `--publish-metrics` and the forward-pass metrics opt-in each enable `enable_iter_perf_stats`: one stats stream feeds the Prometheus gauges, the worker-load publisher and the Planner's forward-pass metrics alike. `--publish-kv-events` alone leaves it off, because KV events do not need iteration statistics and collecting them costs per-iteration throughput.
- **Per-request Metrics**: `SamplingParams.return_perf_metrics` follows `--publish-per-request-metrics`, separately from `--publish-metrics`. TensorRT-LLM also turns it on for every request when the engine's `return_perf_metrics` is set through `--extra-engine-args` or `--override-engine-args`. Token usage mostly comes from the engine's own cached-token count. The exception is a decode worker that did not receive a cache report from its prefill worker: with per-request metrics on, it derives `usage.prompt_tokens_details.cached_tokens` from the request's KV cache block counts instead of counting the whole transferred prompt as cached.
- **Request Arrival Timestamp**: When engine-level metrics are off, TensorRT-LLM stamps request arrival during C++ request construction rather than at Python submission, so E2E latency, TTFT, and queue time exclude some submission and IPC time. Other request timing fields keep their existing anchors.
- **Initialization**: Metrics appear after TensorRT-LLM engine initialization completes
- **Metadata**: `MetricsCollector` initialized with model metadata (model name, engine type)

</Tab>
</Tabs>

## Other Performance Metrics

<Tabs>
<Tab title="SGLang">

### Forward Pass Metrics (FPM)

> **Availability.** Forward Pass Metrics require SGLang's upstream `sglang.srt.observability.forward_pass_metrics` module and the `ServerArgs` fields (`enable_forward_pass_metrics`, `forward_pass_metrics_worker_id`, `forward_pass_metrics_ipc_name`). These landed in **SGLang v0.5.13** and ship in Dynamo's CUDA runtime; see the [compatibility matrix](../../../../reference/general/compatibility.mdx) for backend versions. Setting `DYN_FORWARDPASS_METRIC_PORT` enables SGLang-side FPM emission to the event plane (ZMQ by default, or NATS) via `FpmEventRelay`. The wire-format contract is guarded by `dynamo/sglang/tests/test_fpm_contract.py`. On runtimes older than v0.5.13 the module is absent: the Dynamo-side relay still starts and the worker serves normally, but no SGLang-side FPM payloads are emitted.

SGLang emits **per-iteration scheduler telemetry** over local ZMQ, including batch composition, queue depth, and GPU forward pass duration. The Dynamo relay uses `on_change` by default when publishing frames to the Planner. For per-pass event-plane capture, set `DYN_FPM_PUBLISH_MODE=full` on the worker. See [FPM publication settings](../../../../reference/observability/environment-variables.mdx#forward-pass-metrics-publication).

#### Pipeline

![Inside the backend worker, the SGLang scheduler child process publishes one Forward Pass Metrics message per iteration on a ZMQ PUB IPC socket per DP rank. The FPM event relay, written in Rust, subscribes and republishes the messages on the event plane (ZMQ or NATS). The Planner's FPM event subscriber receives them and feeds its regression models.](../../../../../assets/img/sglang-fpm-pipeline.svg)

The transport is backend-agnostic: the same `FpmEventRelay` and `FpmEventSubscriber` are used by both SGLang and vLLM backends.

#### Enabling FPM

FPM requires the Dynamo adapter (`dynamo.sglang`) to inject the worker identity and IPC path before engine initialization. This happens automatically when the Dynamo runtime creates the SGLang worker.

FPM is not available with attention context parallelism (effective `attn_cp_size` greater than 1 after SGLang resolves the model and flags), because the supported SGLang versions start a publisher on every context-parallel rank and those ranks bind the same socket. `--enable-prefill-cp` alone does not disable FPM when the effective CP size is 1. When `DYN_FORWARDPASS_METRIC_PORT` or `--fpm-trace` turns FPM on, the worker logs a warning and starts without FPM, so the Planner receives no FPM from it. An explicit `--enable-forward-pass-metrics` fails at startup instead. This restriction remains until Dynamo can verify that SGLang publishes only from context-parallel rank 0.

The Planner subscribes to FPM via the event plane (ZMQ by default, or NATS). See the [Planner Guide](../planner/planner-guide.md) for configuration (`load_adjustment_interval`, `max_num_fpm_samples`, `fpm_sample_bucket_size`).

#### Schema

**ForwardPassMetrics** (top-level, one per iteration):

| Field | Type | Description |
|-------|------|-------------|
| `version` | `int` | Schema version (currently 1) |
| `worker_id` | `str` | Dynamo endpoint `connection_id` |
| `dp_rank` | `int` | Data-parallel rank |
| `counter_id` | `int` | Monotonic sequence number per (worker, dp_rank) |
| `wall_time` | `float` | GPU forward pass duration in seconds (via DeviceTimer) |
| `scheduled_requests` | `ScheduledRequestMetrics` | Batch composition this iteration |
| `queued_requests` | `QueuedRequestMetrics` | Waiting requests snapshot |

**ScheduledRequestMetrics** (requests in this batch):

| Field | Type | Description |
|-------|------|-------------|
| `num_prefill_requests` | `int` | Prefill requests (new + chunked continuations) |
| `sum_prefill_tokens` | `int` | Tokens freshly computed (chunk size, not full prompt) |
| `var_prefill_length` | `float` | Variance of full prompt lengths |
| `sum_prefill_kv_tokens` | `int` | KV tokens read but not computed (prefix cache + prior chunks) |
| `num_decode_requests` | `int` | Decode requests generating output tokens |
| `sum_decode_kv_tokens` | `int` | Total KV context length across decode requests |
| `var_decode_kv_tokens` | `float` | Variance of decode KV context lengths |

**QueuedRequestMetrics** (requests waiting to be scheduled):

| Field | Type | Description |
|-------|------|-------------|
| `num_prefill_requests` | `int` | Queued prefill requests |
| `sum_prefill_tokens` | `int` | Total tokens across queued prefill |
| `var_prefill_length` | `float` | Variance of queued prefill lengths |
| `num_decode_requests` | `int` | Queued decode requests |
| `sum_decode_kv_tokens` | `int` | Total KV tokens across queued decode |
| `var_decode_kv_tokens` | `float` | Variance of queued decode KV lengths |

#### GPU-Accurate Timing

FPM uses SGLang's `DeviceTimer` infrastructure (CUDA event pairs around `model_runner.forward()` and `cuda_graph.replay()`) for GPU-accurate `wall_time`. This avoids the CPU scheduling overhead that would be included by timing at the scheduler level.

When DeviceTimer events are not yet ready (overlap scheduler mode where GPU work from iteration N is still in flight), FPM skips emission for that iteration rather than reporting an inaccurate monotonic clock fallback.

#### Disaggregated Mode

In disaggregated serving, queued request metrics read from the correct engine-specific queues:

| Engine | Queue Source |
|--------|-------------|
| Aggregated (non-disagg) | `waiting_queue` |
| Prefill | `disagg_prefill_bootstrap_queue` |
| Decode | `disagg_decode_prealloc_queue` + `disagg_decode_transfer_queue` |

#### Cross-Repo Contract Test

SGLang defines its own `ForwardPassMetrics` struct that must field-for-field match Dynamo's shared schema. A cross-repo contract test (`dynamo/sglang/tests/test_fpm_contract.py`) guards against schema drift by encoding with SGLang's struct and decoding with Dynamo's.

#### Design Reference

For the full motivation and design rationale, see the [Forward Pass Metrics RFC](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/developer-guide/knowledge-base/concepts/observability/forward-pass-metrics-rfc.md).

---

</Tab>
<Tab title="TensorRT-LLM">

### Non-Prometheus Performance Metrics

TensorRT-LLM provides extensive performance data beyond the basic Prometheus metrics. These are not currently exposed to Prometheus.

#### Available via Code References

- **RequestPerfMetrics Structure**: [tensorrt_llm/executor/result.py](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/executor/result.py) - KV cache, timing, speculative decoding metrics
- **Engine Statistics**: `engine.llm.get_stats_async()` - System-wide aggregate statistics
- **KV Cache Events**: `engine.llm.get_kv_cache_events_async()` - Real-time cache operations

#### Example RequestPerfMetrics JSON Structure

```json
{
  "timing_metrics": {
    "arrival_time": 1234567890.123,
    "first_scheduled_time": 1234567890.135,
    "first_token_time": 1234567890.150,
    "last_token_time": 1234567890.300,
    "kv_cache_size": 2048576,
    "kv_cache_transfer_start": 1234567890.140,
    "kv_cache_transfer_end": 1234567890.145
  },
  "kv_cache_metrics": {
    "num_total_allocated_blocks": 100,
    "num_new_allocated_blocks": 10,
    "num_reused_blocks": 90,
    "num_missed_blocks": 5
  },
  "speculative_decoding": {
    "acceptance_rate": 0.85,
    "total_accepted_draft_tokens": 42,
    "total_draft_tokens": 50
  }
}
```

**Note:** These structures are valid as of the date of this documentation but are subject to change with TensorRT-LLM version updates.

</Tab>
</Tabs>

## Distributed Tracing

<Tabs>
<Tab title="SGLang">

Dynamo propagates [W3C Trace Context](https://www.w3.org/TR/trace-context/) headers through the SGLang request pipeline, allowing you to correlate traces across the frontend, router, and individual SGLang workers in a disaggregated deployment.

### Prerequisites

SGLang's engine-internal tracing requires the `opentelemetry` packages. These are declared as SGLang's `[tracing]` extra. Install them into your Dynamo environment:

```bash
uv pip install opentelemetry-api opentelemetry-sdk opentelemetry-exporter-otlp opentelemetry-exporter-otlp-proto-grpc
```

Without these packages, Dynamo-side spans (frontend, handler) will still work, but SGLang's internal engine spans will not be emitted and you will see a warning: `"Tracing is disabled because the packages cannot be imported."`

### How Trace Propagation Works

```
Frontend (Rust)
  creates span, embeds trace_id + span_id in Context
    |
    v
Dynamo request plane (TCP or NATS)
  Context serialized with trace_id, span_id
    |
    v
SGLang Handler (Python)
  dynamo.common.utils.otel_tracing.build_trace_headers(context)
  builds W3C traceparent: "00-{trace_id}-{span_id}-01"
    |
    v
sgl.Engine.async_generate(
    ...,
    rid=trace_id,                        # request ID = trace ID
    external_trace_header=traceparent    # W3C header for SGLang internal spans
)
    |
    v
SGLang Engine (internal spans attached to same trace)
```

Key implementation files:
- `components/src/dynamo/common/utils/otel_tracing.py` - W3C `traceparent` header builder
- `components/src/dynamo/sglang/request_handlers/handler_base.py:71-84` - Extracts trace context from Dynamo `Context` object
- `components/src/dynamo/sglang/request_handlers/llm/decode_handler.py` - Passes `external_trace_header` and `rid=trace_id` to `engine.async_generate()`

### Environment Variables

| Variable | Description | Default | Example |
|----------|-------------|---------|---------|
| `DYN_LOGGING_CONSOLE_FORMAT` | Console output format (`readable` or `jsonl`) | `readable` | `readable` |
| `DYN_LOGGING_JSONL` | Legacy JSONL and local trace-context fallback | `false` | `true` |
| `OTEL_EXPORT_ENABLED` | Enable OTLP trace export | `false` | `true` |
| `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` | OTLP gRPC endpoint for Tempo | `http://localhost:4317` | `http://tempo:4317` |
| `OTEL_SERVICE_NAME` | Service name shown in Grafana Tempo | `dynamo` | `dynamo-worker-decode` |

### SGLang-Specific Flags

| Flag | Description |
|------|-------------|
| `--enable-trace` | Enable W3C trace header propagation into SGLang engine |
| `--otlp-traces-endpoint` | OTLP gRPC endpoint for SGLang's internal trace export (bare `host:port` format, e.g. `localhost:4317`) |

Both flags are required for end-to-end tracing through the SGLang engine. Without `--enable-trace`, the Dynamo handler still creates spans, but SGLang's internal engine spans will not be linked.

### Controlling SGLang Trace Verbosity

When `--enable-trace` is set, SGLang emits spans at four verbosity levels. Dynamo defaults to level 2, which keeps all useful per-request spans while suppressing high-volume scheduler noise:

| Level | Spans included | Volume |
|-------|---------------|--------|
| 1 | `tokenize`, `prefill_forward`, `decode_forward` | Low |
| 2 | Level 1 + `request_process`, `api_server_dispatch` | Low |
| 3 (SGLang default) | Level 2 + `decode_loop`, `chunked_prefill`, `fake_output` | Very high (~1.6M spans/hr per model) |
| 4 | Level 3 + `run_batch_cpu` | Extremely high |

Use the `SGLANG_TRACE_LEVEL` environment variable to override the default:

| Variable | Description | Default | Example |
|----------|-------------|---------|---------|
| `SGLANG_TRACE_LEVEL` | SGLang internal span verbosity level (1–4); only active when `--enable-trace` is set | `2` | `1` |

```bash
# Keep only the most essential per-request spans
SGLANG_TRACE_LEVEL=1 python -m dynamo.sglang --model Qwen/Qwen3-0.6B --enable-trace --otlp-traces-endpoint localhost:4317

# Restore SGLang's default level (includes decode_loop - high volume)
SGLANG_TRACE_LEVEL=3 python -m dynamo.sglang --model Qwen/Qwen3-0.6B --enable-trace --otlp-traces-endpoint localhost:4317
```

### Launch with Tracing

The disaggregated launch script supports `--enable-otel` to enable tracing across all components:

```bash
# Start observability stack first
docker compose -f dev/docker-compose.yml up -d
docker compose -f dev/docker-observability.yml up -d

# Launch SGLang disaggregated with tracing
cd examples/backends/sglang/launch
./disagg.sh --enable-otel
```

Or manually for an aggregated deployment:

```bash
export DYN_LOGGING_CONSOLE_FORMAT=readable
export OTEL_EXPORT_ENABLED=true
export OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://localhost:4317

# Frontend
OTEL_SERVICE_NAME=dynamo-frontend python -m dynamo.frontend &

# SGLang worker with tracing
OTEL_SERVICE_NAME=dynamo-worker-sglang \
DYN_SYSTEM_PORT=8081 \
python -m dynamo.sglang \
  --model Qwen/Qwen3-0.6B \
  --enable-metrics \
  --enable-trace \
  --otlp-traces-endpoint localhost:4317
```

### What You'll See in Traces

With tracing enabled, each inference request produces a single end-to-end trace spanning the full request lifecycle:

- **Frontend `http-request` span** - Root span from the HTTP service, includes method/uri/trace_id
- **KV Router spans** - `kv_router.route_request`, `kv_router.select_worker`, `kv_router.compute_block_hashes`, `kv_router.find_matches`, `kv_router.compute_seq_hashes`, `kv_router.schedule`
- **Worker `handle_payload` span** - The Dynamo RPC handler on the worker side, with component/endpoint/namespace labels
- **SGLang engine spans** - `Req <id>`, `Scheduler`, `Tokenizer`, `request_process`, `prefill_forward`, `decode_loop`, `Bootstrap Room` (for disagg)
- **Semantic conventions** - `gen_ai.usage.prompt_tokens`, `gen_ai.usage.completion_tokens`, `gen_ai.latency.time_to_first_token`, etc.

Example trace tree for a KV-routed request:

```
dynamo-frontend: http-request (root)
  dynamo-frontend: kv_router.route_request
    dynamo-frontend: kv_router.select_worker
      kv_router.compute_block_hashes
      kv_router.find_matches
      kv_router.compute_seq_hashes
      kv_router.schedule
    dynamo-worker-1: handle_payload
      sglang: Bootstrap Room 0x0
        sglang: Req <trace-id-prefix>
          sglang: Scheduler [TP 0]
            request_process
            prefill_forward
            decode_loop (repeated per token)
          sglang: Tokenizer
            tokenize
            dispatch
```

![End-to-end trace in Grafana Tempo showing frontend, KV router, worker, and SGLang engine spans](../../../../../assets/img/sglang-trace.png)

### Viewing Traces

1. Open Grafana at `http://localhost:3000` (username: `dynamo`, password: `dynamo`)
2. Navigate to **Explore** (compass icon)
3. Select **Tempo** as the data source
4. Use the **Search** tab:
   - Filter by **Service Name** (e.g., `dynamo-frontend`, `dynamo-worker-1`, `sglang`)
   - Filter by **Span Name** (e.g., `http-request`, `handle_payload`, `Req *`, `decode_loop`)
   - Filter by **Tags** (e.g., `rid=<trace-id>`, `gen_ai.response.model=Qwen/Qwen3-0.6B`)
5. Click a trace to view the flame graph spanning frontend -> router -> worker -> engine

Send a request with `x-request-id` for easy lookup:

```bash
curl -H 'Content-Type: application/json' \
  -H 'x-request-id: my-trace-001' \
  -d '{"model": "Qwen/Qwen3-0.6B", "max_completion_tokens": 50,
       "messages": [{"role": "user", "content": "Explain why Roger Federer is considered one of the greatest tennis players of all time"}]}' \
  http://localhost:8000/v1/chat/completions
```

For more details on the Tempo/Grafana tracing infrastructure, see the [Local Observability Guide](../../../../cli/operations/observability.mdx#inspect-traces-and-exported-logs).

---

</Tab>
</Tabs>

## Grafana Dashboard

<Tabs>
<Tab title="SGLang">

Dynamo ships a pre-provisioned Grafana dashboard for SGLang at `dev/observability/grafana_dashboards/sglang.json`. It is automatically loaded when the observability stack starts.

### Dashboard Panels

The dashboard is organized into five sections:

| Section | Panels | What to Watch |
|---------|--------|---------------|
| **Request Latency** | E2E Request Latency, Time-To-First-Token, Inter-Token Latency | Tail latency regressions, TTFT spikes during prefill pressure |
| **Throughput & Queue** | Token Generation Throughput (tok/s), Running & Queued Requests, Request Rate | Throughput saturation, queue depth growth |
| **Cache & PIN** | Cache Hit Rate, Active PIN Count, Retractions | KV cache reuse efficiency, PIN pressure from disagg routing |
| **Memory Pressure** | GPU KV Cache Usage %, Host (CPU) KV Cache Usage %, Eviction & Load-back Rate | OOM risk, HiCache offload activity |
| **HiCache Latency** | Eviction P99 Latency, Load-back P99 Latency | PCIe/NVLink bottlenecks in KV offload path |

### Accessing the Dashboard

1. Open Grafana at `http://localhost:3000`
2. Login with `dynamo` / `dynamo`
3. Click **Dashboards** in the left sidebar
4. Select **SGLang Engine**

Other available dashboards:
- **Dynamo Dashboard** (`dynamo.json`) - Frontend and component metrics
- **DCGM Metrics** (`dcgm-metrics.json`) - GPU utilization, memory, power
- **Disagg Dashboard** (`disagg-dashboard.json`) - Disaggregated serving metrics

---

</Tab>
</Tabs>

## Exposing on a Remote VM

<Tabs>
<Tab title="SGLang">

When developing on a remote VM (cloud instance, bare metal, etc.), the observability ports are only bound to `localhost` inside the VM. You have two options to access them.

### Option 1: SSH Port Forwarding (Recommended)

Forward the relevant ports through your SSH connection. No firewall changes needed, traffic is encrypted.

```bash
# Forward Grafana (3000), Prometheus (9090), and Tempo (3200)
ssh -L 3000:localhost:3000 \
    -L 9090:localhost:9090 \
    -L 3200:localhost:3200 \
    user@your-vm-ip
```

Then open `http://localhost:3000` in your local browser.

For a long-running tunnel in the background:

```bash
ssh -fN \
    -L 3000:localhost:3000 \
    -L 9090:localhost:9090 \
    -L 3200:localhost:3200 \
    user@your-vm-ip
```

### Option 2: Firewall Rules

Open the ports directly. Only use this on trusted networks.

```bash
# Ubuntu/Debian
sudo ufw allow 3000/tcp   # Grafana
sudo ufw allow 9090/tcp   # Prometheus

# Or for cloud VMs, add inbound rules in your security group for ports 3000, 9090
```

Then access `http://<vm-ip>:3000` directly.

### Headless / Agent Access

For CI pipelines, AI coding agents, or headless workflows where no browser is available, you can query Grafana and Prometheus directly via their APIs:

```bash
# Query Prometheus for SGLang token throughput
curl -s 'http://localhost:9090/api/v1/query?query=rate(sglang:generation_tokens_total[1m])' | python3 -m json.tool

# Query Prometheus for GPU KV cache usage
curl -s 'http://localhost:9090/api/v1/query?query=dynamo_component_gpu_cache_usage_percent' | python3 -m json.tool

# List available Grafana dashboards
curl -s -u dynamo:dynamo http://localhost:3000/api/search | python3 -m json.tool

# Get the SGLang dashboard by title
curl -s -u dynamo:dynamo 'http://localhost:3000/api/search?query=SGLang' | python3 -m json.tool

# Fetch a specific dashboard by UID
curl -s -u dynamo:dynamo http://localhost:3000/api/dashboards/uid/<dashboard-uid> | python3 -m json.tool

# Snapshot current metrics via Prometheus range query (last hour)
START=$(date -u -d '1 hour ago' +%Y-%m-%dT%H:%M:%SZ)
END=$(date -u +%Y-%m-%dT%H:%M:%SZ)
curl -s "http://localhost:9090/api/v1/query_range?query=sglang:cache_hit_rate&start=${START}&end=${END}&step=15s"
```

This is useful for automated benchmarking pipelines where you want to capture metrics programmatically alongside performance results.

---

</Tab>
</Tabs>

## Related

- [Observability Architecture](../../concepts/observability-architecture.md): how metrics, logs, and traces flow through a Dynamo deployment.
- Set it up: [Observability on Kubernetes](../../../../kubernetes/operations/observability.mdx) or [on a local deployment](../../../../cli/operations/observability.mdx).
- [Metrics Catalog](../../../../reference/observability/metrics-catalog.mdx): every Dynamo metric, with its labels and stability.
- KV transfer metrics: [Monitor NIXL Transfers](../nixl/monitor-nixl-transfers.mdx).

Engine documentation:

<Tabs>
<Tab title="vLLM">

### vLLM Metrics
- [Official vLLM Metrics Design Documentation](https://docs.vllm.ai/en/stable/design/metrics.html)
- [vLLM Production Metrics User Guide](https://docs.vllm.ai/en/stable/usage/metrics.html)
- [vLLM GitHub - Metrics Implementation](https://github.com/vllm-project/vllm/tree/main/vllm/v1/metrics)

### Dynamo Metrics
- [Metrics Catalog](../../../../reference/observability/metrics-catalog.mdx) - Dynamo runtime metric definitions
- [Metrics and Dashboards](../../../../cli/operations/observability.mdx#view-metrics-and-dashboards) - Visualization walkthrough
- Dynamo runtime metrics (prefixed with `dynamo_*`) are available at the same `/metrics` endpoint alongside vLLM metrics
  - Implementation: `lib/metrics/src/lib.rs` (Rust runtime metrics)
  - Metric names: `lib/metrics/src/prometheus_names.rs` (metric name constants)
  - Integration code: `components/src/dynamo/common/utils/prometheus.py` - Prometheus utilities and callback registration

</Tab>
<Tab title="SGLang">

### SGLang Metrics
- [Official SGLang Production Metrics](https://docs.sglang.io/docs/references/production_metrics)
- [SGLang GitHub - Metrics Collector](https://github.com/sgl-project/sglang/blob/v0.5.9/python/sglang/srt/metrics/collector.py)

### Dynamo Observability
- [Metrics Catalog](../../../../reference/observability/metrics-catalog.mdx) - Dynamo runtime metric definitions
- [Local Observability Guide](../../../../cli/operations/observability.mdx#inspect-traces-and-exported-logs) - Distributed tracing with OpenTelemetry and Tempo
- [Metrics and Dashboards](../../../../cli/operations/observability.mdx#view-metrics-and-dashboards) - Visualization walkthrough
- Dynamo runtime metrics (prefixed with `dynamo_*`) are available at the same `/metrics` endpoint alongside SGLang metrics
  - Implementation: `lib/metrics/src/lib.rs` (Rust runtime metrics)
  - Metric names: `lib/metrics/src/prometheus_names.rs` (metric name constants)
  - Integration code: `components/src/dynamo/common/utils/prometheus.py` - Prometheus utilities and callback registration

</Tab>
<Tab title="TensorRT-LLM">

### TensorRT-LLM Metrics
- See the [Non-Prometheus Performance Metrics](#non-prometheus-performance-metrics) section above for detailed performance data and source code references
- [TensorRT-LLM Metrics Collector](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/metrics/collector.py) - Source code reference

### Dynamo Metrics
- [Metrics Catalog](../../../../reference/observability/metrics-catalog.mdx) - Dynamo runtime metric definitions
- [Metrics and Dashboards](../../../../cli/operations/observability.mdx#view-metrics-and-dashboards) - Visualization walkthrough
- Dynamo runtime metrics (prefixed with `dynamo_*`) are available at the same `/metrics` endpoint alongside TensorRT-LLM metrics
  - Implementation: `lib/metrics/src/lib.rs` (Rust runtime metrics)
  - Metric names: `lib/metrics/src/prometheus_names.rs` (metric name constants)
  - Integration code: `components/src/dynamo/common/utils/prometheus.py` - Prometheus utilities and callback registration

</Tab>
</Tabs>
