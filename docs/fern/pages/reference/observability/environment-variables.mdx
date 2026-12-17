---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Environment Variables
subtitle: Every environment variable that controls Dynamo metrics, tracing, logging, health checks, and request capture.
---

This page catalogs the environment variables that govern Dynamo observability. Set them on every
frontend, router, or worker that should emit a signal. For local procedures, see
[Observe a Local Deployment](../../cli/operations/observability.mdx) and
[Observe a Local Deployment](../../cli/operations/observability.mdx#check-deployment-health).

The canonical list of observability variable names lives in [`lib/env-names/src/lib.rs`](https://github.com/ai-dynamo/dynamo/blob/main/lib/env-names/src/lib.rs), which groups them by area (logging, OTLP, system server, canary, request trace). The logging and OTLP variables are read in [`lib/runtime/src/logging.rs`](https://github.com/ai-dynamo/dynamo/blob/main/lib/runtime/src/logging.rs) `setup_logging()`; the `DYN_SYSTEM_*` and health variables are read by the system-status server. The backend log-level variables (`VLLM_LOGGING_LEVEL`, `TLLM_LOG_LEVEL`) are read by the respective engines, not the Dynamo runtime.

Every variable on this page is set the same way whether you run locally or on Kubernetes — the same name, only the value or convention differs. A few fields note an **Operator preset**: the value the Dynamo operator injects on Kubernetes, which your own configuration overrides. Kubernetes-only *metrics enablement* is controlled by CRD annotations and Helm values rather than environment variables — see [Operator Metrics](operator-metrics.mdx#kubernetes-enablement-knobs).

<Info>
  Prometheus metric families in Dynamo are registered lazily: each label set is created the first time it fires, so a freshly-started process shows empty metric families until the first relevant request. An idle cluster does not mean scraping is broken.
</Info>

## Setting these variables

Every Dynamo process reads its own environment at startup, so set these on each process you want to emit signals — the frontend, the router, and each worker. The tabs below cover the two ways to do that; everything inside applies to whichever environment you pick.

<Card>
<Tabs>
  <Tab title="Local">
    Export the variables in the shell before launching each process, then start the frontend and one or more workers:

    ```bash
    export DYN_SYSTEM_PORT=8081
    export DYN_LOGGING_CONSOLE_FORMAT=jsonl
    export DYN_LOG=info

    # Frontend (serves dynamo_frontend_* on DYN_HTTP_PORT, default 8000)
    python -m dynamo.frontend &

    # vLLM worker (serves dynamo_component_* on DYN_SYSTEM_PORT)
    python -m dynamo.vllm --model Qwen/Qwen3-0.6B &
    ```

    Use `python -m dynamo.sglang` or `python -m dynamo.trtllm` for the other backends, and `python -m dynamo.router` for a standalone router.
  </Tab>
  <Tab title="Kubernetes">
    Set the variables on the [`DynamoGraphDeployment`](../kubernetes-api/dynamo-graph-deployment.mdx) (DGD) — at graph level in `spec.envs` (prepended to every component) or per-component under `services.<name>.extraPodSpec.mainContainer.env`. A component-level entry overrides a graph-level one of the same name.

    ```yaml
    apiVersion: nvidia.com/v1alpha1
    kind: DynamoGraphDeployment
    metadata:
      name: vllm-agg-tracing
    spec:
      envs:                              # applied to every component
        - name: DYN_LOGGING_CONSOLE_FORMAT
          value: "jsonl"
        - name: OTEL_EXPORT_ENABLED
          value: "true"
        - name: OTEL_EXPORTER_OTLP_TRACES_ENDPOINT
          value: "http://tempo.observability.svc.cluster.local:4317"
      services:
        Frontend:
          componentType: frontend
          extraPodSpec:
            mainContainer:
              env:                       # applied to this component only
                - name: OTEL_SERVICE_NAME
                  value: "dynamo-frontend"
    ```

    <Note>
      A [`DynamoGraphDeploymentRequest`](../kubernetes-api/dynamo-graph-deployment-request.mdx) (DGDR) has no environment-variable fields of its own. To set these under a DGDR, put them in the embedded DGD it produces via `spec.overrides.dgd`. You never set these on the operator deployment itself — the operator only writes them into the workload pods it creates; it never reads them from its own environment.
    </Note>
  </Tab>
</Tabs>
</Card>

## System and metrics

<ParamField path="DYN_SYSTEM_PORT" type="integer" default="-1 (disabled)">
  Port for the backend component's system-status server, which serves `/metrics` and the health endpoints. Disabled by default; local examples use `8081`. Must be set explicitly for backend workers and the standalone router to expose metrics.

  **Operator preset:** `9090` on worker, prefill, decode, and planner pods.
</ParamField>

<ParamField path="DYN_HTTP_PORT" type="integer" default="8000">
  Frontend HTTP port, where `dynamo_frontend_*` metrics are served at `/metrics`. Also configurable via the `--http-port` flag.

  **Operator preset:** `8000` on frontend pods.
</ParamField>

<ParamField path="DYN_EXTRA_METRIC_PREFIXES" type="string">
  Comma-separated metric-name prefixes appended to each backend worker's built-in engine-metrics allowlist (`vllm:`/`lmcache:`, `sglang:`, `trtllm_`), so metrics from custom components loaded into the engine process (e.g. a custom KV connector) are exposed on the worker's `/metrics` endpoint. Additive only: built-in prefixes are always kept. Matching is a literal prefix match — include the trailing separator. Whitespace around commas is trimmed and empty segments are ignored. Extra series carry the standard `dynamo_namespace`, `dynamo_component`, `dynamo_endpoint`, and `worker_id` labels.

  Read by the worker process at metrics-setup time, so set it on the worker, not the frontend. On vLLM it is only effective when `disable_log_stats` is false (the default).

  For a walkthrough with a DGD snippet, see [Exposing Custom Component Metrics](../../developer-guide/knowledge-base/modular-components/backends/observability.mdx#exposing-custom-component-metrics).
</ParamField>

<ParamField path="NIXL_TELEMETRY_ENABLE" type="string" default="n">
  Enables [NIXL](https://github.com/ai-dynamo/nixl) telemetry. NIXL metrics track KV cache and embedding data transfers and are populated only during disaggregated serving or multimodal embedding transfers.

  In vLLM model workers with the `ai-dynamo` wheel installed, the `dynamo_nixl_telemetry` plugin unsets a false `NIXL_TELEMETRY_ENABLE`, sets `NIXL_TELEMETRY_EXPORTER` to `NOP`, and unsets `NIXL_TELEMETRY_DIR`. NIXL collects transfer statistics in-process without exporting them. An unset or true enable value is left unchanged, but the plugin can change the exporter; see `NIXL_TELEMETRY_EXPORTER`.

  If you set `VLLM_PLUGINS`, include `dynamo_nixl_telemetry`. Without it, Ray model actors keep the inherited false value. With NIXL 1.4, this can cause disaggregated inference to fail after a KV transfer.

  This variable alone does not produce a scrapeable endpoint: set `NIXL_TELEMETRY_EXPORTER` as well. `NIXL_TELEMETRY_PROMETHEUS_PORT` then chooses the port, and while it is optional, leaving it unset lands the exporter on a port the operator already uses. Both are described below.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>y</Badge> <Badge intent="note" minimal>1</Badge> <Badge intent="note" minimal>yes</Badge> <Badge intent="note" minimal>on</Badge> <Badge intent="note" minimal>true</Badge> <Badge intent="note" minimal>enable</Badge> <Badge intent="note" minimal>n</Badge> <Badge intent="note" minimal>0</Badge> <Badge intent="note" minimal>no</Badge> <Badge intent="note" minimal>off</Badge> <Badge intent="note" minimal>false</Badge> <Badge intent="note" minimal>disable</Badge></span>

  NIXL compares the value case-insensitively but does not trim whitespace, so `Y` and `TRUE` are accepted while ` y` and `y ` are errors. Any other value is also an error.

  For SGLang operator port declarations, use `y` (case-insensitive). Other literal truthy values retain their existing port declarations to avoid rolling unchanged workloads on operator upgrade. Changing the custom resource value to `y` opts in to the additional rank ports and rolls the workload. Runtime telemetry still accepts all the truthy values listed above.

  **Operator preset:** `n` on worker, prefill, and decode pods.
</ParamField>

<ParamField path="NIXL_TELEMETRY_EXPORTER" type="string">
  NIXL telemetry exporter to use, e.g. `prometheus`.

  Required for a Prometheus endpoint, with the exact lowercase value `prometheus`. NIXL has no default exporter: when this variable is unset, telemetry is collected in-process without opening a Prometheus port. Other valid exporters, such as `doca`, use their own configuration; an exporter that NIXL cannot load makes agent construction fail.

  In vLLM workers, the `dynamo_nixl_telemetry` plugin replaces this value with `NOP` when `NIXL_TELEMETRY_ENABLE` is false. See the `NIXL_TELEMETRY_ENABLE` entry above.

  When `NIXL_TELEMETRY_ENABLE` is true or unset, the plugin replaces `prometheus` with `prometheus_mp`, NIXL's multi-process exporter (NIXL 1.5.0 or later). Each vLLM rank builds its own NIXL agent. With `prometheus`, every rank tries to bind `NIXL_TELEMETRY_PROMETHEUS_PORT`, and NIXL runs each rank that loses the bind without telemetry, so vLLM fails every KV transfer on that rank. With `prometheus_mp`, one rank on each node binds the port and serves the metrics of every rank on that node, and each series carries a `pid` label for the process that wrote it. The ranks on a node share a directory; see `NIXL_TELEMETRY_MULTIPROC_DIR`. With an older NIXL, or when `NIXL_TELEMETRY_HISTOGRAM_BUCKETS_US` lists more than 32 bounds (the most a `prometheus_mp` store holds), the plugin leaves `prometheus` unchanged.

  **Operator preset:** `prometheus` on worker, prefill, and decode pods.
</ParamField>

<ParamField path="NIXL_TELEMETRY_PROMETHEUS_PORT" type="integer" default="9090 (NIXL fallback)">
  Port for NIXL's Prometheus exporter — a separate port from the Dynamo metrics port. With the `prometheus` exporter, each NIXL agent binds its own exporter, so every agent needs a port of its own; two agents pointed at the same port leave the second exporter unable to bind. With `prometheus_mp`, the agents that share a `NIXL_TELEMETRY_MULTIPROC_DIR` share this port.

  Give each worker a non-overlapping value when workers share a network namespace. Because each value is the base of an eight-port range (see below), `19090` for the prefill worker leaves `19098` as the next free base for the decode worker.

  Within a single worker, treat this as the **base** of a range rather than one port. SGLang runs one scheduler process per node-local GPU and each builds its own NIXL agent, so Dynamo gives node-local rank *i* the port `base + i` and the operator declares the whole range on the pod as `nixl`, `nixl-1`, … so Prometheus scrapes every rank. Leave room for as many consecutive ports as the pod has GPUs (up to 8). With NIXL 1.5.0 or later, a vLLM worker uses this one port for all of its ranks on a node, through `prometheus_mp` (see `NIXL_TELEMETRY_EXPORTER`).

  Optional: with the exporter selected, NIXL binds a listener whether or not this is set. `19090` is Dynamo's convention rather than a NIXL default, and with this variable unset the exporter falls back to its own built-in `9090` — which is the `DYN_SYSTEM_PORT` operator preset, so set it explicitly to keep the two apart. A malformed or out-of-range value is not a fallback. NIXL 1.3.2 logs the exporter creation failure and continues without an exporter; NIXL 1.4.0 raises an error during agent construction. Dynamo's own port validation rejects these values before worker startup, independently of that version-specific NIXL behavior. NIXL accepts `0` as an ephemeral port, but Dynamo rejects it because that port cannot be declared or configured as a scrape target.

  Set a literal port between 1 and 65535, in decimal or hexadecimal (for example, `0x4a92` for `19090`). When reserving SGLang Prometheus rank ports, the operator rejects a value taken from `valueFrom`: it cannot resolve that value to declare the range as container ports.

  **Operator preset:** `19090` on worker, prefill, and decode pods.
</ParamField>

<ParamField path="NIXL_TELEMETRY_MULTIPROC_DIR" type="string">
  Directory where every process behind one `prometheus_mp` endpoint writes its NIXL metrics. All ranks of a worker on one node must use the same directory, on a local filesystem rather than NFS. Ranks on another node write to that node's directory and are served by that node's endpoint, so scrape the endpoint on every node.

  In vLLM workers, when the `dynamo_nixl_telemetry` plugin selects `prometheus_mp` and this variable is unset, each process uses `nixl-telemetry-<uid>-<port>` in the system temporary directory. Ranks on one node that do not inherit each other's environment, such as Ray actors, still arrive at the same directory. If that path exists but is not a private directory owned by the worker's user, the process uses a new private directory instead and logs a warning: its KV transfers still succeed, but its metrics may not be served.
</ParamField>

## OpenTelemetry (traces and logs)

<ParamField path="OTEL_EXPORT_ENABLED" type="boolean" default="false">
  Default switch for OTLP export of traces and runtime logs. `OTEL_TRACES_EXPORTER` and `OTEL_LOGS_EXPORTER` override it for their own signal, so either signal can be exported or suppressed regardless of this value; when they are unset or blank, this value decides. Request trace records are not controlled by any of these variables and require the separate `otel` request-trace sink.
</ParamField>

<ParamField path="OTEL_TRACES_EXPORTER" type="string">
  Per-signal switch for trace export. `otlp` exports traces even when `OTEL_EXPORT_ENABLED` is unset; `none` turns them off even when it is `true`. Unset or blank defers to `OTEL_EXPORT_ENABLED`.

  This differs from the OpenTelemetry specification: unset does not mean `otlp`, and only a single value is supported. Lists such as `otlp,console` and any other value disable trace export and log a startup warning.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>otlp</Badge> <Badge intent="note" minimal>none</Badge></span>
</ParamField>

<ParamField path="OTEL_LOGS_EXPORTER" type="string">
  Per-signal switch for log export, with the same values, fallback, and differences from the OpenTelemetry specification as `OTEL_TRACES_EXPORTER`. For example, `OTEL_EXPORT_ENABLED=true` with `OTEL_LOGS_EXPORTER=none` exports traces only.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>otlp</Badge> <Badge intent="note" minimal>none</Badge></span>
</ParamField>

<Note>
  `OTEL_TRACES_EXPORTER`, `OTEL_LOGS_EXPORTER`, and the `OTEL_EXPORTER_OTLP_*` variables are standard OpenTelemetry names. Another OpenTelemetry SDK in the same process, such as a Python engine run under `opentelemetry-instrument`, reads them too and applies the specification's defaults.
</Note>

<ParamField path="OTEL_EXPORTER_OTLP_ENDPOINT" type="string">
  Generic endpoint for traces and logs. For `grpc`, Dynamo uses it as-is. For `http/protobuf`, Dynamo appends `/v1/traces` or `/v1/logs`. When unset, each signal uses its protocol default.
</ParamField>

<ParamField path="OTEL_EXPORTER_OTLP_TRACES_ENDPOINT" type="string">
  Trace-only endpoint, used as-is. Falls back to `OTEL_EXPORTER_OTLP_ENDPOINT`, then `http://localhost:4317` for `grpc` or `http://localhost:4318/v1/traces` for `http/protobuf`.
</ParamField>

<ParamField path="OTEL_EXPORTER_OTLP_LOGS_ENDPOINT" type="string">
  Log-only endpoint, used as-is. Falls back to `OTEL_EXPORTER_OTLP_ENDPOINT`, then `http://localhost:4317` for `grpc` or `http://localhost:4318/v1/logs` for `http/protobuf`. It does not fall back to the traces endpoint.
</ParamField>

<ParamField path="OTEL_EXPORTER_OTLP_PROTOCOL" type="string" default="grpc">
  Default OTLP transport for traces and logs.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>grpc</Badge> <Badge intent="note" minimal>http/protobuf</Badge></span>
</ParamField>

<ParamField path="OTEL_EXPORTER_OTLP_TRACES_PROTOCOL" type="string">
  Trace-only protocol override. Falls back to `OTEL_EXPORTER_OTLP_PROTOCOL`.
</ParamField>

<ParamField path="OTEL_EXPORTER_OTLP_LOGS_PROTOCOL" type="string">
  Log-only protocol override. Falls back to `OTEL_EXPORTER_OTLP_PROTOCOL`.
</ParamField>

<ParamField path="OTEL_TRACES_SAMPLE_RATIO" type="number">
  Head-sampling ratio in `[0.0, 1.0]`. Unset exports every trace. For example, `0.01` retains approximately one percent of traces.
</ParamField>

<ParamField path="OTEL_SERVICE_NAME" type="string" default="dynamo">
  Service name attached to exported telemetry. Use a per-component value such as `dynamo-frontend` to distinguish services.
</ParamField>

## Logging

<ParamField path="DYN_LOGGING_CONSOLE_FORMAT" type="string" default="readable">
  Console output format. Supported values are `readable` and `jsonl`; surrounding whitespace is ignored. When unset or blank, Dynamo falls back to `DYN_LOGGING_JSONL` for backward compatibility. This setting does not control OTLP export.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>readable</Badge> <Badge intent="note" minimal>jsonl</Badge></span>
</ParamField>

<ParamField path="DYN_LOGGING_JSONL" type="boolean" default="false">
  Legacy JSONL switch used when `DYN_LOGGING_CONSOLE_FORMAT` is unset or blank. It also remains a local trace-context enablement signal for backward compatibility when the new setting explicitly selects readable output.
</ParamField>

<ParamField path="DYN_LOGGING_SPAN_EVENTS" type="boolean" default="false">
  Emit span entry/close events (`SPAN_FIRST_ENTRY`, `SPAN_CLOSED` messages).
</ParamField>

<ParamField path="DYN_LOG" type="string" default="info">
  Log level, optionally per target: `<default_level>,<module_path>=<level>,...`. Example: `info,dynamo_runtime::system_status_server:trace`.
</ParamField>

<ParamField path="DYN_LOG_USE_LOCAL_TZ" type="boolean" default="false">
  Use the local timezone for log timestamps. Default is UTC.
</ParamField>

<ParamField path="DYN_LOGGING_CONFIG_PATH" type="string">
  Path to a custom TOML logging configuration. Unset by default.
</ParamField>

<ParamField path="VLLM_LOGGING_LEVEL" type="string" default="INFO">
  vLLM backend log level. Completely independent of `DYN_LOG`.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>DEBUG</Badge> <Badge intent="note" minimal>INFO</Badge> <Badge intent="note" minimal>WARNING</Badge> <Badge intent="note" minimal>ERROR</Badge> <Badge intent="note" minimal>CRITICAL</Badge></span>
</ParamField>

<ParamField path="TLLM_LOG_LEVEL" type="string" default="INFO">
  TensorRT-LLM backend log level. Independent of `DYN_LOG` and read **once at import time** — it must be set before the process starts.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>TRACE</Badge> <Badge intent="note" minimal>DEBUG</Badge> <Badge intent="note" minimal>INFO</Badge> <Badge intent="note" minimal>WARNING</Badge> <Badge intent="note" minimal>ERROR</Badge> <Badge intent="note" minimal>INTERNAL_ERROR</Badge></span>
</ParamField>

<ParamField path="DYN_SKIP_SGLANG_LOG_FORMATTING" type="boolean" default="false">
  Disable Dynamo's SGLang log configuration so you can manage the SGLang engine's logging independently (e.g. via the worker's `--log-level` flag).
</ParamField>

## Health checks

<ParamField path="DYN_HTTP_SVC_HEALTH_PATH" type="string" default="/health">
  Path of the frontend health endpoint.
</ParamField>

<ParamField path="DYN_HTTP_SVC_LIVE_PATH" type="string" default="/live">
  Path of the frontend liveness endpoint.
</ParamField>

<ParamField path="DYN_SYSTEM_STARTING_HEALTH_STATUS" type="string" default="notready">
  Initial health status a component reports before its required endpoints are served.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>ready</Badge> <Badge intent="note" minimal>notready</Badge></span>
</ParamField>

<ParamField path="DYN_SYSTEM_HEALTH_PATH" type="string" default="/health">
  Path of the health endpoint on the system-status server.
</ParamField>

<ParamField path="DYN_SYSTEM_LIVE_PATH" type="string" default="/live">
  Path of the liveness endpoint on the system-status server.
</ParamField>

<ParamField path="DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS" type="string">
  JSON array of endpoint names, for example `["generate"]`. When the list is nonempty, the worker
  system-status `/health` and `/live` paths report ready only when every listed endpoint is ready.
  Each listed endpoint starts at `DYN_SYSTEM_STARTING_HEALTH_STATUS` when canaries are disabled, or
  not ready when canaries are enabled. With canaries enabled, endpoints that register health check
  payloads stay not ready after transport registration until canary verification succeeds. Endpoints
  without health check payloads, and endpoints with canaries disabled, become ready on transport
  registration. A nonempty list takes precedence over endpoints that register health check payloads.
  The list can also come from `use_endpoint_health_status` in
  `/opt/dynamo/defaults/runtime.toml` or `/opt/dynamo/etc/runtime.toml`. An unset or empty variable
  keeps any list set in those files; set the variable to `[]` to clear it. With no list, readiness
  comes from registered health check targets, then from the default fallbacks. An outstanding
  readiness hold reports not ready whatever the list says. The runtime logs a warning whenever this
  variable is set.

  **Operator preset:** `["generate"]` on standard worker containers, including prefill and decode
  workers. GMS failover removes this variable from engine containers. Runtime sidecars check
  dependencies for `/health` and always return `200` for `/live`.
</ParamField>

<ParamField path="DYN_HEALTH_CHECK_ENABLED" type="boolean" default="false">
  Enables canary health checks, which actively probe worker endpoints during idle periods. Defaults to `false`. The shadow-engine failover path may re-enable it per engine. (The health-check *guide* describes canary checks as "automatically enabled" in Kubernetes — that reflects the intended failover behavior, not the base value the operator injects.)

  **Operator preset:** `false` on worker, prefill, and decode pods.
</ParamField>

<ParamField path="DYN_CANARY_WAIT_TIME" type="integer" default="10">
  Seconds of endpoint idle time before a canary health check is sent. Lower values check more frequently.
</ParamField>

<ParamField path="DYN_HEALTH_CHECK_REQUEST_TIMEOUT" type="integer" default="3">
  Seconds to wait for a canary health-check response before marking the endpoint unhealthy. On
  workers that publish forward-pass metrics, each completed engine forward pass restarts the wait,
  up to 10 minutes in total. See
  [Active Canary Configuration](health-checks.mdx#active-canary-configuration).
</ParamField>

<ParamField path="DYN_HEALTH_CHECK_PAYLOAD" type="string">
  Optional canary payload override for unified backends. Accepts a JSON object or
  `@/path/to/payload.json` and takes precedence over the backend's default payload.
</ParamField>

## Forward Pass Metrics publication

<ParamField path="DYN_FPM_PUBLISH_MODE" type="string" default="on_change">
  Workers with Forward Pass Metrics (FPM) enabled use `on_change` by default. Significant load
  changes can publish once 10 ms have elapsed per rank, and the next eligible sample refreshes
  stable load after 500 ms. Set `full` to publish every frame to the event plane. Local trace capture
  and health checks observe the full input stream in either mode.
  Dynamo ignores surrounding whitespace and accepts either mode case-insensitively.
  An unrecognized value logs a warning and selects `full`.

  When an engine supplies a shared `iteration_id`, a worker-local publisher prefers the newest
  unsent iteration held by every rank. A change on any member selects the group once all members
  meet the minimum interval. The publisher retains up to 16 unsent frames per rank to match
  skewed arrivals. If a rank reaches its maximum interval without an eligible common iteration,
  it publishes its own newest unsent frame. Each event keeps its original rank, counters and
  iteration ID. Multi-node workers sample separately on each node, so their IDs can differ.

  Independent ranks and frames without an iteration ID, including heartbeats and queue snapshots,
  use per-rank sampling. Heartbeats and the next pass are eligible once the minimum interval
  has elapsed. A single-rank publisher also considers numbered iterations 0, 1, 16, 17, and so on.
  Opaque legacy frames pass through. Use `full` for per-pass capture or transport-loss diagnostics.

  A load change qualifies when the scheduled or queued prefill or decode request count crosses
  zero, or changes by at least 8 requests and 25%. A change of at least 256 tokens and 25% in
  prefill tokens or decode KV tokens also qualifies. Each rank compares these totals with its
  last successful publication.
</ParamField>

<ParamField path="DYN_FPM_MIN_PUBLISH_INTERVAL_MS" type="integer" default="10">
  In `on_change` mode, sets the minimum time in milliseconds between successful publications for
  each data-parallel rank. A synchronized group measures this interval from its most recent
  member publication. For example, `50` caps each rank at 20 frames per second, including during
  load changes. A first complete group is eligible immediately if no member has published yet.
  A preceding heartbeat or queue snapshot starts that rank's minimum interval.
</ParamField>

<ParamField path="DYN_FPM_MAX_PUBLISH_INTERVAL_MS" type="integer" default="500">
  In `on_change` mode, each rank measures its refresh interval from its last successful publication,
  or from its first buffered input while waiting for its first complete group. An incoming
  frame from any rank triggers the check. Only ranks with unsent data need a refresh; a quiet
  publisher waits for input. A later common iteration resumes aligned publication.
  Both intervals accept nonnegative integer milliseconds. Empty values use the corresponding
  default. Invalid values or a minimum above the maximum log a warning and use both defaults.
</ParamField>

## Forward Pass Metrics tracing

<ParamField path="DYN_FPM_TRACE" type="boolean">
  Enables Forward Pass Metrics persistence. Equivalent to the worker `--fpm-trace` switch.
</ParamField>

<ParamField path="DYN_FPM_OUTPUT_PATH" type="string" default="/tmp/dynamo-fpm">
  Output prefix for `<prefix>.<producer-id>.<index>.jsonl.gz` files.
</ParamField>

<ParamField path="DYN_FPM_MODE" type="string" default="sampled">
  Capture mode: `sampled` writes the latest changed value per worker and data-parallel rank; `full` writes every valid payload.
</ParamField>

<ParamField path="DYN_FPM_SAMPLE_INTERVAL_MS" type="integer" default="5000">
  Sampling interval used by `sampled` mode.
</ParamField>

<ParamField path="DYN_FPM_JSONL_GZ_ROLL_BYTES" type="integer" default="268435456">
  Segment roll threshold in uncompressed JSONL bytes.
</ParamField>

<ParamField path="DYN_FPM_MAX_SEGMENTS" type="integer" default="4">
  Number of segments retained independently for each producer.
</ParamField>

See [Forward Pass Metrics Trace Reference](forward-pass-metrics-traces.mdx) for topology support and file semantics.

## FPM self-benchmark collection

These variables tune the vLLM worker's self-benchmark collector (`--benchmark-mode`), which measures whole-model forward-pass latencies for the FPM performance database. They have no effect on serving.

<ParamField path="DYN_BENCH_KV_WARMUP" type="string" default="on">
  KV warm-up master switch. When on, eligible decode benchmark points read attention KV produced by real prefill. Set `off` to force the legacy synthetic-KV path.

  Models whose decode timing depends on KV content (MoE models, or models with recurrent-state layers) use native prefill when every cache group is `FullAttentionSpec`, a finite `SlidingWindowSpec`, or a Mamba/KDA state group, and at least one group is a finite window or a state group: each point prefills its own requests to the exact admission context, and the same requests continue into decode, so window history and recurrent state are computed by the model instead of borrowed from a chain at another depth. This covers Inkling's convolution cache and hybrid models such as GLM-5.3-Flash. It does not require expert parallelism or prefix caching, and `--benchmark-hybrid-live-state` has no effect when it applies. The cache-group check accepts subclasses, so MLA attention (`MLAAttentionSpec`), sliding-window MLA (`SlidingWindowMLASpec`), and k-pool tail (`KpoolTailSpec`) groups pass the per-group check; circular-buffer (`CircularBufferSpec`) groups do not. Dense attention-only models keep synthetic KV, which is correct by construction for them. The artifact records `kvwarm.initialization_strategy = "native_exact_context"`. Each decode execution, including eager warm-up replicas and repeated coordinates, prefills its own requests and shares no prefix with other executions, so the untimed prefill per sweep is about the sum of `total_kv_read_tokens` over the decode executions.

  Other eligible configurations use shared prefill chains and require prefix caching. By default, chain eligibility requires a MoE model with no recurrent-state layers, with or without expert parallelism. Pure tensor parallelism balances each expert across ranks, but expert activation still depends on content, so it also requires real KV preparation. With `DYN_BENCHMARK_RANDOMIZE_KDA_STATE=true`, hybrid MoE models keep the shared-chain random-state strategy: their attention KV is real and their recurrent states remain synthetic. This option disables the native exact-context strategy, even for layouts that qualify for it.

  Both strategies require a loadable tokenizer and enough seeding dataset content for the model length. Configurations that do not meet these requirements skip warm-up and record the reason. A point whose warm-up footprint exceeds the cache pool is recorded in `kvwarm.capacity_fallbacks` and measured on synthetic KV (`fake_fallback`), or dropped from the grid under attention data parallelism. Under attention data parallelism the decision is group-wide: if any rank is ineligible, every rank uses synthetic KV; in an eligible group, a generated point that the plan cannot cover is dropped from the grid and one whose warm-up stage fails on any rank is skipped (`stage_failed_under_attention_dp`), while an explicit benchmark point (`DYN_BENCHMARK_POINTS_FILE`) in either case raises an error instead. Outside attention data parallelism, points the plan cannot cover and points whose warm-up stage fails fall back to synthetic KV (`fake_fallback`). Failed initialization never marks synthetic state as `real_kv`.
</ParamField>

<ParamField path="DYN_BENCHMARK_RANDOMIZE_KDA_STATE" type="boolean" default="false">
  **Experimental.** Equivalent to `--benchmark-randomize-kda-state`. Requires `--benchmark-mode decode` or `agg`, recurrent cache groups, and the standard vLLM GPU worker with either model runner V1 or V2; custom workers and GMS are unsupported. Applies to every node, including headless workers.

  Initializes each decode measurement request's private KDA/Mamba state with deterministic uniform values in `[-0.01, 0.01]`, in the cache tensors' existing dtypes. The generator is seeded by request ID, layer, rank, and tensor index without changing the model's RNG stream. Initialization completes in the discarded admission step; steady decode steps update these states normally. Initialization is disabled before serving starts.

  With `DYN_BENCH_KV_WARMUP=on`, hybrid MoE models can use real attention KV from prefill chains even without expert parallelism. Their recurrent states remain synthetic; the source chain's states are never borrowed or modified. Existing dataset, prefix-cache, and capacity requirements still apply. Without a usable chain, attention KV follows the existing synthetic fallback.

  Artifacts distinguish `real_attention_kv_random_kda` from `fake_attention_kv_random_kda` and record the distribution in `recurrent_state`; a run the warm-up gate rejects labels its decode rows `skip:<reason>`, not `fake_attention_kv_random_kda`. These values are performance-test inputs, not valid context history or a guarantee of real-workload performance parity.
</ParamField>

<ParamField path="DYN_BENCH_KV_WARMUP_DATASET" type="string">
  Seeding-text dataset: a local path or an `http(s)` URL. Defaults to the ShareGPT V3 conversation dump; the default download is verified against a digest pinned in code.
</ParamField>

<ParamField path="DYN_BENCH_KV_WARMUP_CACHE_DIR" type="string">
  Cache directory for a downloaded dataset. Defaults to `fpm_datasets/` next to `HF_HOME`, falling back to `/tmp/fpm_datasets`.
</ParamField>

<ParamField path="DYN_BENCH_KV_WARMUP_SHA256" type="string">
  Expected sha256 of the dataset file. Required to pin a custom `DYN_BENCH_KV_WARMUP_DATASET` download; overrides the built-in digest for the default dataset.
</ParamField>

<ParamField path="DYN_BENCH_GIANT_KV_THRESHOLD" type="integer" default="1000000">
  Total-KV-read threshold (tokens) at or above which fake-injected decode points use `DYN_BENCH_GIANT_KV_REPEATS`. Real-KV warm-up points use that count regardless of this threshold, subject to model-length headroom. Set `0` to apply it to every point.
</ParamField>

<ParamField path="DYN_BENCH_GIANT_KV_REPEATS" type="integer" default="3">
  Requested steady-step count for real-KV points and for fake-injected points at or above the threshold; the recorded latency is the median. These adjacent steps share one preparation and are not independent benchmark repetitions. The artifact retains their individual timings in `benchmark_measurement.raw_fpms`. The count is capped by model-length headroom, using the negotiated limit under attention data parallelism, so points may have a single sample. Native warm-up reserves the capped count; shared prefill chains reserve the configured count. Fake-injected points also fall back to one sample when cache capacity cannot fit the repeats.
</ParamField>

<ParamField path="DYN_BENCH_CONTENT_SEED" type="string" default="0">
  Seed for benchmark prompt construction. The seed is combined with the point's coordinates, data-parallel rank, and request slot, independently of grid membership, benchmark point id, or earlier requests. Keep it fixed when comparing full-grid and subset runs; set the same value on every rank. Changing it creates a different content sample and is recorded in `measurement_protocol.content_seed`.

  Matching this seed does not establish identical inputs by itself. Compare the recorded per-rank prompt hashes and preparation metadata, and keep the model, tokenizer, dataset, content mode, and pool tag fixed. Prompt hashes do not cover sampled continuation tokens, KV-cache or recurrent-state tensors, or prior execution history.
</ParamField>

<ParamField path="DYN_BENCH_PREFILL_CONTENT" type="string">
  Content source for synthetic benchmark prompts: unset keeps salt-seeded random token ids; `sharegpt` draws deterministic windows from a real-text token pool; `sharegpt_chain` reuses the KV warm-up chain texts so seeded and measured requests share one construction.
</ParamField>

<ParamField path="DYN_BENCH_PREFILL_REAL_SEED" type="string" default="auto">
  Real-KV seeding for prefill points that read past KV. Accepts `on`, `1`, or `true` to enable it, `auto` (the default) to enable it only when the KV-cache layout has a recurrent-state (Mamba, GDN, or KDA) group and there is a single attention-DP rank, and any other value to keep the synthetic prefix blocks that are registered in the prefix cache but never computed. Synthetic blocks carry no recurrent state, so on a hybrid layout every past-KV prefill point misses the prefix cache and is skipped (`fake_prefix_cache_validation_failed`), and the worker rejects the run. When on, the seeded prefix is first computed by a real, unbooked prefill pass (staging; slots already deep enough are not re-run), an unbooked same-shape warm shot follows, and only then does the timed request hit the real KV in the prefix cache. The expected hit length is validated before admission; on a miss the chain is re-staged once and the point is skipped on a second miss (`real_seed_injection_failed`, `real_seed_warm_injection_failed`, `real_seed_cache_validation_failed`). All ranks of an attention-DP group must agree on the setting (it is part of the grid-invariants digest). Dense-attention models measure the same either way. Hybrid-KV models need it for any past-KV point, and `auto` turns it on for them except under attention-DP, where real-seed retries are not yet coordinated across ranks. Sparse-attention models need it for deep past-KV points; set `on` for them explicitly.
</ParamField>

<ParamField path="DYN_BENCH_POOL_TAG" type="string">
  Optional tag mixed into the real-text pool draw so repeated collections sample different content windows under otherwise identical settings.
</ParamField>

Every result and skipped-point entry in the artifact carries a `kv_seed_regime` field plus `kvwarm` and `synthetic_prompts` metadata blocks, so downstream consumers can filter by seeding provenance. Decode rows carry `real_kv`, `fake_fallback`, `legacy` (warm-up switched off), `skip:<reason>`, or `unstamped` (decode point that never reached injection). `fake_fallback` occurs only outside attention data parallelism: the configuration was eligible, but this point fell back to synthetic KV because of cache capacity, a failed warm-up stage, or a warm-up plan that does not cover it. `skip:<reason>` means the warm-up gate rejected the whole configuration, so every decode point used synthetic KV; `<reason>` says why, for example `skip:dense_model_content_insensitive` (synthetic KV is correct by construction) or `skip:dataset_empty`. Under attention data parallelism, ranks whose own check passed record `skip:peer_ineligible`. Prefill rows that read past KV carry `real_prefix` (real-KV seeding on) or `fake_prefix` (synthetic prefix blocks); other prefill rows are `not_applicable`.

See [Measurement Protocol in the Self-Benchmark Artifact](forward-pass-metrics-traces.mdx#measurement-protocol-in-the-self-benchmark-artifact) for input hashes, warmup completion records, per-sample timing intervals, and observed CUDA graph dispatch. See [Engine Provenance in the Self-Benchmark Artifact](forward-pass-metrics-traces.mdx#engine-provenance-in-the-self-benchmark-artifact) for the optional `engine` block and the worker probe sidecar that records resolved worker configurations and probe coverage.

## Request tracing

<ParamField path="DYN_REQUEST_TRACE" type="boolean">
  Master switch. When enabled without an explicit record selection, emits `request_end,tool`.
</ParamField>

<ParamField path="DYN_REQUEST_TRACE_RECORDS" type="string" default="request_end,tool">
  Comma-separated record types: `request_end`, `request_payload`, `tool`, and `router_selection`.
</ParamField>

<ParamField path="DYN_REQUEST_TRACE_ROUTER_SELECTION_TOP_K" type="integer" default="16">
  Lowest-cost candidates kept per `router_selection` row. `0` keeps every scored candidate; the selected worker is always kept.
</ParamField>

<ParamField path="DYN_REQUEST_TRACE_SINKS" type="string" default="file">
  Comma-separated sinks: `file`, `stderr`, `nats`, `otel`, and `s3`.
</ParamField>

<ParamField path="DYN_REQUEST_TRACE_FILE_PATH" type="string" default="/tmp/dynamo-request-trace">
  Literal JSONL path or gzip segment prefix, depending on `DYN_REQUEST_TRACE_FILE_FORMAT`.
</ParamField>

<ParamField path="DYN_REQUEST_TRACE_FILE_FORMAT" type="string" default="jsonl_gz">
  File encoding: `jsonl` or rotating `jsonl_gz`.
</ParamField>

<ParamField path="DYN_REQUEST_TRACE_CAPACITY" type="integer" default="1024">
  Best-effort in-process broadcast capacity.
</ParamField>

<ParamField path="DYN_REQUEST_TRACE_NATS_SUBJECT" type="string" default="dynamo.request_trace.v1">
  Subject used by the `nats` sink.
</ParamField>

<ParamField path="DYN_REQUEST_TRACE_OTEL_MAX_PAYLOAD_BYTES" type="integer" default="4194304">
  Maximum serialized OTLP payload attribute size. Oversized payload rows emit an incomplete marker.
</ParamField>

<ParamField path="DYN_REQUEST_TRACE_FILE_BUFFER_BYTES" type="integer" default="1048576">
  File batching threshold in bytes.
</ParamField>

<ParamField path="DYN_REQUEST_TRACE_FILE_FLUSH_INTERVAL_MS" type="integer" default="1000">
  Periodic file flush interval in milliseconds.
</ParamField>

<ParamField path="DYN_REQUEST_TRACE_FILE_ROLL_BYTES" type="integer" default="268435456">
  Gzip roll threshold in uncompressed bytes.
</ParamField>

<ParamField path="DYN_REQUEST_TRACE_FILE_ROLL_LINES" type="integer">
  Optional gzip roll threshold in records.
</ParamField>

<ParamField path="DYN_REQUEST_TRACE_FILE_ROLL_INTERVAL_SECS" type="integer">
  Optional gzip roll threshold in seconds. A `jsonl_gz` segment that holds at least one record closes this long after its first record, checked once per `DYN_REQUEST_TRACE_FILE_FLUSH_INTERVAL_MS`. Unset or `0` disables it. See [Segment rolls](request-traces.mdx#segment-rolls).
</ParamField>

<ParamField path="DYN_REQUEST_TRACE_S3_BUCKET" type="string">
  Destination bucket for the `s3` sink. Required when `DYN_REQUEST_TRACE_SINKS` includes `s3`. When it is unset, the `s3` sink fails to initialize: Dynamo logs a warning carrying the underlying error, starts no sink from that `DYN_REQUEST_TRACE_SINKS` list, and keeps serving. Startup does not fail. See [Sink Behavior](request-traces.mdx#sink-behavior).
</ParamField>

<ParamField path="DYN_REQUEST_TRACE_S3_REGION" type="string">
  Region override for the `s3` sink. When unset, the client uses `AWS_REGION`, then `AWS_DEFAULT_REGION`, then `us-east-1`.
</ParamField>

<ParamField path="DYN_REQUEST_TRACE_S3_PREFIX" type="string">
  Object key prefix for the `s3` sink. When unset, records land at the bucket root. Keys are `{prefix}/{yyyy}/{mm}/{dd}/{host}-{HHMMSS}-{run_id}-{seq}.jsonl.gz`.
</ParamField>

<ParamField path="DYN_REQUEST_TRACE_S3_ROLL_UNCOMPRESSED_BYTES" type="integer" default="67108864">
  Batch roll threshold for the `s3` sink in uncompressed bytes. When the pending batch reaches this size it is gzipped and uploaded as one object.
</ParamField>

<ParamField path="DYN_REQUEST_TRACE_S3_FLUSH_INTERVAL_MS" type="integer" default="10000">
  Periodic flush interval for the `s3` sink in milliseconds. A partial batch is uploaded when this elapses so low-volume traces still reach S3.
</ParamField>

<ParamField path="DYN_REQUEST_TRACE_TOOL_EVENTS_ZMQ_ENDPOINT" type="string">
  Optional ZMQ PULL bind address for harness tool events. Configure it on only one process.
</ParamField>

<ParamField path="DYN_REQUEST_TRACE_TOOL_EVENTS_ZMQ_TOPIC" type="string" default="agent-tool-events">
  First-frame ZMQ topic filter.
</ParamField>

<ParamField path="DYN_REQUEST_TRACE_HTTP_HEADER_CAPTURE_LIST" type="string">
  Comma- or whitespace-separated allowlist of HTTP header names captured on `request_payload` rows. Values are not redacted.
</ParamField>

See [Request Trace Reference](request-traces.mdx) for compatibility aliases, sink behavior, and record semantics.

## NVTX profiling

One switch controls the NVTX annotations that Dynamo adds to an Nsight Systems timeline, in both the Rust runtime and the Python components. It is off by default.

<ParamField path="DYN_NVTX" type="boolean" default="unset (off)">
  Enables NVTX ranges and markers in the Rust runtime (frontend HTTP handling, preprocessing, routing, transport, worker ingress and egress, and the vLLM, SGLang, and TensorRT-LLM handler ranges) and in the Python components. Every request-scoped range carries a key derived from the request id in its NVTX payload. Accepts `1`, `true`, `on`, or `yes` to enable and `0`, `false`, `off`, `no`, or empty to disable, trimmed and case-insensitive; any other value is an error at startup. The published wheels and container images include the Rust markers. The Python multimodal markers need the `nvtx` package from the `ai-dynamo[profiling]` extra; without it, the process logs a warning and starts without them. Replaces `DYN_ENABLE_RUST_NVTX`, which is no longer read.
</ParamField>

See [NVTX Profiling](nvtx-profiling.md) for the ranges, the request key, how to read the timeline, and the profiling overhead.

## Related

- [Metrics Catalog](metrics-catalog.mdx) — the `dynamo_*` metrics these variables expose.
- [Metric Labels](metric-labels.mdx) — the dimensions attached to those metrics.
- [Operator Metrics](operator-metrics.mdx) — Kubernetes-only metrics enablement knobs.
- [Local Resource Monitor (Local)](local-resource-monitor-local.mdx) — host-side per-process exporter.
- [NVTX Profiling](nvtx-profiling.md) — Nsight Systems annotations for the Dynamo frontend and workers.
