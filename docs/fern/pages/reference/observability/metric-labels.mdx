---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Metric Labels
subtitle: Every label dimension attached to Dynamo metric series — where each one comes from and the values it can take.
---

Labels are the **dimensions** attached to Dynamo metric series, not metrics in their own right. A single metric such as `dynamo_component_requests_total` becomes many Prometheus time series once it is split by `dynamo_namespace`, `dynamo_component`, `dynamo_endpoint`, and the labels the scraper adds. This page catalogs those dimensions; for the metrics themselves see the [Metrics Catalog](metrics-catalog.mdx).

A label reaches a series through one of four origins:

- **Auto-injected by the Dynamo runtime** — added to every metric registered through the namespace/component/endpoint hierarchy.
- **Added at registration time by backend code** — passed by the worker when it registers an endpoint, so presence depends on the backend.
- **Added by the metric itself** — specific to one metric family.
- **Injected by Prometheus/Kubernetes** — attached by the scraper, not present in the exposition text the process emits.

## Scope legend

Each label is tagged with the scope in which it appears:

- `[Shared]` — emitted by the Dynamo process itself; present whether you run locally or on Kubernetes.
- `[Kubernetes]` — attached by the Prometheus scraper in a Kubernetes deployment; absent when you scrape a process directly.

## Runtime-injected labels

Added by `create_metric()` in `lib/metrics/src/lib.rs` for every metric registered through the namespace/component/endpoint hierarchy.

<ParamField path="dynamo_namespace" type="string">
  `[Shared]` The Dynamo runtime namespace — the logical scope shared by every component (router / prefill / decode / encode) in one deployment. **Not** the Kubernetes namespace. Example: `dynamo_cloud_vllm_v1_disagg_router_071de157`.
</ParamField>

<ParamField path="dynamo_component" type="string">
  `[Shared]` Service role of the emitting component. See [Component names](#component-names) for the enumeration of values. Example: `backend`, `prefill`, `router`.
</ParamField>

<ParamField path="dynamo_endpoint" type="string">
  `[Shared]` The RPC within that component. See [Endpoint names](#endpoint-names) for the enumeration of values. Example: `generate`, `clear_kv_blocks`, `worker_kv_query_source_1f3a9c2e7b4d`.
</ParamField>

<ParamField path="worker_id" type="string">
  `[Shared]` Lowercase hexadecimal discovery instance ID (without a `0x` prefix) of the endpoint, providing a stable per-worker identity that does not depend on Kubernetes. Injected only when the endpoint hierarchy has a connection ID. Example: `1a2b3c4d`.

  On the per-worker frontend gauges (`dynamo_frontend_worker_*`), this label identifies the routed worker. A worker with `worker_id="1a2b3c4d"` on its own component metrics has the same label value on the frontend gauges.

  When upgrading from decimal ID labels, update exact-value selectors for frontend worker gauges, Planner per-engine forward-pass gauges, `router_worker_id`, and `router_id`. For example, change `worker_id="123"` to `worker_id="7b"` for the same frontend worker. A digit-only selector can also match a different instance across versions: the label value `"10"` identifies instance 10 on a decimal exporter and instance 16 on a hexadecimal exporter. Scope per-instance queries to exporters of the same version during a rolling upgrade.
</ParamField>

## Registration-time labels

Passed via `metrics_labels=` when the worker calls `serve_endpoint()`. Not auto-injected, so presence depends on the backend.

<ParamField path="model" type="string">
  `[Shared]` The model being served (OpenAI-style label). Added on inference endpoints by vLLM workers, and by SGLang and TensorRT-LLM workers other than image and video diffusion workers; TensorRT-LLM workers add it only with `--publish-kv-events`, `--publish-metrics`, or forward-pass metrics. Internal endpoints, such as `worker_kv_query_source_*`, do not carry it. [Component Metrics](metrics-catalog.mdx#component-metrics) lists the labels each backend adds. Example: `Qwen/Qwen3-0.6B`.
</ParamField>

<ParamField path="model_name" type="string">
  `[Shared]` Same model identifier under a second label name, retained for engine-native and dashboard back-compat. Added together with `model` by TensorRT-LLM workers, by SGLang multimodal encode workers, and by vLLM workers other than embedding, classify, and multimodal encode workers. Other SGLang workers add only `model`. Example: `Qwen/Qwen3-0.6B`.
</ParamField>

## Metric-specific labels

Added by an individual metric family. Each label appears only on the metrics noted.

<ParamField path="error_type" type="string">
  `[Shared]` On `dynamo_component_errors_total` — the stage of request handling that failed. See [Component error types](#component-error-types) for the enumeration.
</ParamField>

<ParamField path="stage" type="string">
  `[Shared]` On `dynamo_frontend_stage_requests` — the frontend pipeline stage a request currently occupies. See [Stage values](#stage-values).

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>preprocess</Badge> <Badge intent="note" minimal>route</Badge> <Badge intent="note" minimal>dispatch</Badge></span>

  On `dynamo_epp_stage_duration_seconds` — one step of routing a request through the endpoint picker (EPP). See [EPP stage values](#epp-stage-values).
</ParamField>

<ParamField path="phase" type="string">
  `[Shared]` On `dynamo_frontend_stage_requests` — the serving phase. See [Phase values](#phase-values). The empty value is used when the stage does not distinguish phases (e.g. `preprocess`).

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>prefill</Badge> <Badge intent="note" minimal>decode</Badge> <Badge intent="note" minimal>aggregated</Badge> <Badge intent="note" minimal>"" (empty)</Badge></span>
</ParamField>

<ParamField path="task" type="string">
  `[Shared]` On `dynamo_epp_task_poll_seconds` and `dynamo_epp_task_schedule_delay_seconds` — the kind of EPP task that held, or waited for, an async worker thread. See [EPP task values](#epp-task-values).

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>ext_proc_stream</Badge> <Badge intent="note" minimal>h2_connection</Badge> <Badge intent="note" minimal>hyper</Badge> <Badge intent="note" minimal>prefill_watcher</Badge> <Badge intent="note" minimal>other</Badge></span>
</ParamField>

<ParamField path="state" type="string">
  `[Shared]` On `dynamo_frontend_inflight_input_tokens` — where an in-flight request is in its lifecycle. Summing over `state` gives all in-flight prompt tokens.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>awaiting_first_token</Badge> <Badge intent="note" minimal>generating</Badge></span>
</ParamField>

<ParamField path="worker_type" type="string">
  `[Shared]` On `dynamo_frontend_worker_*`, `dynamo_frontend_router_queue_*`, the router worker inventory gauges (`dynamo_frontend_router_workers` and `dynamo_frontend_router_worker_state`), and the KV router metrics whose [Metrics Catalog](metrics-catalog.mdx) rows list it — the worker role. Prefill workers report as `prefill`; decode and aggregated workers report as `decode`. Encode workers report as `encode` on the worker inventory gauges, but an Encode worker that serves Chat or Completions reports its `dynamo_frontend_worker_*` samples as `decode`.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>prefill</Badge> <Badge intent="note" minimal>decode</Badge> <Badge intent="note" minimal>encode</Badge></span>
</ParamField>

<ParamField path="dp_rank" type="integer">
  `[Shared]` On `dynamo_frontend_worker_*` — the data-parallel rank of the worker. Example: `0`.
</ParamField>

<ParamField path="request_phase" type="string">
  `[Shared]` On `dynamo_frontend_worker_active_requests` — where a booked request is in its lifecycle: `prefill` until the worker returns the first output token, `decode` after. Unlike [`phase`](#phase-values), it does not name the serving leg; the worker role is in `worker_type`.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>prefill</Badge> <Badge intent="note" minimal>decode</Badge></span>
</ParamField>

<ParamField path="policy_class" type="string">
  `[Shared]` On `dynamo_frontend_router_queue_*` — the resolved policy class. A request that names no class is counted under the default class. A request whose class, after any request-classifier override, is unknown fails before it is queued, so these queue metrics do not count it.
</ParamField>

<ParamField path="reason" type="string">
  `[Shared]` On `dynamo_frontend_router_queue_backpressure_total` — the configured queue limit that rejected the request. On `dynamo_frontend_router_admission_rejected_total` — why admission rejected the attempt: `due_time_passed`, `queue_size_exceeded`, or the reserved `predicted_miss`.
</ParamField>

<ParamField path="migration_type" type="string">
  `[Shared]` On request migration counters and the duration histogram — the category of request migration triggered by worker unavailability.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>new_request</Badge> <Badge intent="note" minimal>ongoing_request</Badge></span>
</ParamField>

<ParamField path="outcome" type="string">
  `[Shared]` On `dynamo_frontend_model_migration_duration_seconds` — whether the migration recovered on another worker, ended without recovery, or was cancelled.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>success</Badge> <Badge intent="note" minimal>failure</Badge> <Badge intent="note" minimal>cancelled</Badge></span>
</ParamField>

<ParamField path="request_type" type="string">
  `[Shared]` On `dynamo_frontend_model_cancellation_total` — whether the cancelled request was unary or streaming.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>unary</Badge> <Badge intent="note" minimal>stream</Badge></span>
</ParamField>

<ParamField path="status" type="string">
  `[Shared]` On `dynamo_component_kv_cache_events_applied` — the outcome of applying a KV cache event to the router's radix-tree index.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>ok</Badge> <Badge intent="note" minimal>parent_block_not_found</Badge> <Badge intent="note" minimal>block_not_found</Badge> <Badge intent="note" minimal>invalid_block</Badge> <Badge intent="note" minimal>capacity_exhausted</Badge> <Badge intent="note" minimal>allocation_failed</Badge> <Badge intent="note" minimal>ownership_degree_overflow</Badge> <Badge intent="note" minimal>indexer_invariant_violation</Badge></span>
</ParamField>

<ParamField path="event_type" type="string">
  `[Shared]` On `dynamo_component_kv_cache_events_applied` — the kind of KV cache event.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>stored</Badge> <Badge intent="note" minimal>removed</Badge> <Badge intent="note" minimal>cleared</Badge></span>
</ParamField>

## Scraper-injected labels (Kubernetes)

Attached by the Prometheus scraper, not present in the exposition text the process emits. These appear only when Prometheus scrapes the pod in a Kubernetes deployment.

<ParamField path="instance" type="string">
  `[Kubernetes]` Scrape target as `<podIP>:<metricsPort>`. Example: `192.168.133.236:9090`.
</ParamField>

<ParamField path="pod" type="string">
  `[Kubernetes]` Kubernetes pod name; the per-replica disambiguator. Example: `vllm-v1-disagg-router-decode-...`.
</ParamField>

<ParamField path="container" type="string">
  `[Kubernetes]` Container name inside the pod (`main` for integrated workers and for engine series scraped in sidecar mode; `runtime` for the Dynamo sidecar's own series). Example: `main`.
</ParamField>

<ParamField path="namespace" type="string">
  `[Kubernetes]` Kubernetes namespace the pod runs in. **Not** the same as `dynamo_namespace`. Example: `dynamo-cloud`.
</ParamField>

<ParamField path="job" type="string">
  `[Kubernetes]` Prometheus scrape-job name, `<k8s-namespace>/<service-name>`. Example: `dynamo-cloud/dynamo-worker`.
</ParamField>

<ParamField path="endpoint" type="string">
  `[Kubernetes]` Named port on the Kubernetes Service that Prometheus scraped. **Not** the same as `dynamo_endpoint`. Example: `system`.
</ParamField>

## Sidecar mode

In [sidecar mode](../../developer-guide/knowledge-base/concepts/system-architecture/sidecar-backends.mdx), the `dynamo-worker` `PodMonitor` scrapes two containers per worker pod:

- `runtime` (port `system`) emits Dynamo's own `dynamo_component_*` metrics with the full set of runtime-injected labels (`dynamo_namespace`, `dynamo_component`, `dynamo_endpoint`, `worker_id`).
- `main` (port `engine-http`, scraped directly by the `dynamo-worker` `PodMonitor` when declared) emits the upstream engine's native `vllm:*` or `sglang:*` metrics.

Because the engine does not run inside the Dynamo runtime, Prometheus relabeling supplies the Dynamo deployment dimensions on `main` scrapes, and Dynamo RPC labels are absent:

| Label | On `main` (`engine-http`) | Origin |
|-------|---------------------------|--------|
| `dynamo_namespace` | Present (`<base>-<worker-hash>`) | Relabeled from `nvidia.com/dynamo-namespace` and `nvidia.com/dynamo-worker-hash` pod labels |
| `dynamo_component_type` | Present (`worker`, `prefill`, `decode`) | Relabeled from `nvidia.com/dynamo-component-type` pod label |
| `model` | Present when engine emits `model` or `model_name` | Metric-relabeled from `model_name` when `model` is absent |
| `model_name` | Present when engine emits it | Emitted by engine |
| `container` | `main` | Scraper-injected |
| `pod`, `namespace`, `instance`, `endpoint` | Present (`endpoint="engine-http"`) | Scraper-injected |
| `dynamo_component`, `dynamo_endpoint`, `worker_id` | Absent | Engine is outside the Dynamo runtime; group by `pod` or `dynamo_component_type` instead |

See [Scrape Engine Metrics in Sidecar Mode](../../kubernetes/operations/observability.mdx#scrape-engine-metrics-in-sidecar-mode) to configure this scrape.

## Label collisions

<Warning>
  Two pairs of labels share a name but mean different things depending on origin:

  - `dynamo_namespace` (Dynamo deployment scope, runtime-injected) vs. `namespace` (Kubernetes namespace, scraper-injected).
  - `dynamo_endpoint` (Dynamo RPC, runtime-injected) vs. `endpoint` (Kubernetes Service port name, scraper-injected).

  Always qualify with the `dynamo_` prefix when you mean the runtime dimension.
</Warning>

## Enumerations

### Component names

Values you will see in the `dynamo_component` label on `dynamo_component_*` series. The HTTP frontend (`python -m dynamo.frontend`) is **not** in this list — it exposes its own `dynamo_frontend_*` metric family, not `dynamo_component_*`.

| Value | Meaning |
|-------|---------|
| `router` | The standalone KV router (`python -m dynamo.router`). |
| `Planner` | The planner component (`python -m dynamo.planner`). Note the capital `P`. |
| `prefill` | The prefill worker in disaggregated serving (all backends). |
| `backend` | The decode worker in disaggregated serving for all backends, **and** the combined worker for vLLM in aggregated mode. |
| `encode` | The encode worker for vLLM, SGLang, and TRT-LLM. |
| `diffusion` | The diffusion worker for TRT-LLM. |

Internal subsystems (e.g. `sequences` from the KV router) also create components and may appear in `dynamo_component_*` series. The default for vLLM/SGLang can be overridden by passing `--endpoint dyn://<ns>.<component>.<endpoint>` on the worker command line.

<Note>
  The name `backend` for the decode worker is historical. The runtime has a TODO to introduce a `decode` constant and migrate to it (see `lib/metrics/src/prometheus_names.rs::component_names`).
</Note>

### Endpoint names

Values you will see in the `dynamo_endpoint` label on backend workers.

| Value | Meaning |
|-------|---------|
| `generate` | Main inference RPC; one increment per request received. On a prefill worker this counts prefill-stage `generate` calls; on a decode worker this counts decode-stage `generate` calls. |
| `clear_kv_blocks` | Admin RPC that flushes the worker's KV cache. Served by vLLM and SGLang prefill, decode, and aggregated workers. |
| `worker_kv_query_source_{id}` | The router's queries to the worker's local KV indexer, used to recover the worker's KV index. One endpoint per KV event publisher; `{id}` is the publisher's event-plane ID in hex. Appears on workers that publish KV events. |

### Component error types

The `dynamo_component_errors_total` counter is labeled with `error_type`, identifying which stage of request handling failed.

| `error_type` | Stage | Meaning |
|--------------|-------|---------|
| `deserialization` | Ingress | Could not parse the incoming request payload. |
| `invalid_message` | Ingress | Wire-format violation in the incoming message. |
| `response_stream` | Stream setup | Before calling `generate`, the worker could not open the response stream back to the frontend. Also counted when the input stream of a bidirectional streaming request cannot be opened and, on the `quic` and `velo` response planes, when the stream's first message cannot be sent after `generate` returns. |
| `generate` | Engine | The engine's `generate()` itself returned an error. This is the counter that reflects engine/inference failures. |
| `serialization` | Streaming | The worker could not encode a response chunk for the frontend. The stream ends without the final stream-complete marker. |
| `publish_response` | Streaming | The engine produced response chunks but the worker could not push one back to the frontend. **Also fires on client cancellation** — the frontend disconnecting before the stream finishes — so this counter can be inflated by user-aborted requests. |
| `publish_final` | Teardown | All response chunks were sent, but the worker could not deliver the final stream-complete marker. The connection died right at the end. |

### Stage values

`dynamo_frontend_stage_requests` decomposes the lifetime of an active frontend request into three sequential pipeline stages. A request is counted in exactly one stage at a time.

| Stage | What it covers | Enters when | Exits when |
|-------|----------------|-------------|------------|
| `preprocess` | Tokenization and chat-template application | The frontend enters `preprocess_request` | Preprocessing returns |
| `route` | Worker selection (including parking in the KV-router queue while waiting for a worker) | The router's `generate()` is called | A worker is selected or the request is queued for one |
| `dispatch` | Serialization, transport to the chosen worker, and waiting for the backend's first response (includes backend prefill time) | `generate()` is called in `AddressedPushRouter` | The first response is received from the backend |

### Phase values

The `phase` label on `dynamo_frontend_stage_requests`.

| Phase | Meaning |
|-------|---------|
| `prefill` | The request is being handled by a prefill worker in disaggregated serving. |
| `decode` | The request is being handled by a decode worker in disaggregated serving. |
| `aggregated` | Aggregated (non-disaggregated) serving — a single worker handles both prefill and decode. |
| `""` (empty) | The stage does not distinguish phases (used by `preprocess`). |

### Planner load decision reasons

The label of `dynamo_planner_load_scaling_decision`, set on every load tick. The gauge is `1` for the current reason and `0` for the others.

| Reason | Meaning |
|--------|---------|
| `unset` | The tick set no reason. Also the value before the first load tick. |
| `disabled` | A load tick ran while load-based scaling is off. |
| `no_fpm_data` | No ForwardPassMetrics arrived for the pool, or for either pool of a disaggregated deployment. |
| `scaling_in_progress` | An earlier scaling change is still being applied; the Planner only observes. |
| `worker_count_mismatch` | The workers that report ForwardPassMetrics do not match the ready replicas. |
| `insufficient_data` | The performance model has too few observations, or no estimate, for the latency check. |
| `no_change` | Load-based scaling asks for the current replica count. |
| `scale_up` | Load-based scaling raises a pool. |
| `scale_down` | Load-based scaling lowers a pool. |
| `scale_down_capped_by_throughput` | A scale-down was limited by the throughput lower bound. |
| `scale_down_refused_consolidation` | A scale-down was refused because the remaining replicas could not take the load. |
| `override_by_user_plugin` | Reserved; the built-in scaling loops do not report it. |
| `reconcile_clamped_to_floor` | Reserved; the built-in scaling loops do not report it. |
| `reconcile_clamped_to_ceiling` | Reserved; the built-in scaling loops do not report it. |
| `held_over` | Reserved; the built-in scaling loops do not report it. |
| `rejected_by_plugin` | Reserved; the built-in scaling loops do not report it. |
| `gpu_budget_guard_hold` | The GPU budget does not allow the change; the Planner holds the current count. |
| `gpu_budget_reconcile` | The current allocation is outside the GPU budget; the Planner moves it back into the budget. |
| `missing_engine_metadata` | The workers have not published the engine limits that the latency check needs. |
| `scale_cooldown` | A change was held by `load_scale_cooldown_seconds`. |
| `scale_down_pending_consecutive` | A scale-down is waiting for the consecutive ticks that `load_scale_down_hold_share_ticks` requires. |
| `scale_down_refused_inflight_growing` | A scale-down was blocked by the in-flight veto (`load_scale_down_min_completion_ratio`). |
| `scale_down_spacing` | A scale-down was blocked by `load_scale_down_spacing_request_factor`. |
| `throughput_scale_down` | With `throughput_mode: feedforward`, an idle deployment stepped down to the count that throughput sizing asks for. |

The last five reasons appear only when the matching [Planner configuration](../components/planner-configuration.mdx) field is set.

### Planner throughput decision reasons

The label of `dynamo_planner_throughput_scaling_decision`, set on every throughput tick.

| Reason | Meaning |
|--------|---------|
| `unset` | The tick set no reason. Also the value before the first throughput tick. |
| `disabled` | A throughput tick ran while throughput-based scaling is off. |
| `no_traffic_data` | The traffic metrics of the interval are missing or cover no time. |
| `predict_failed` | The load predictor returned no forecast. |
| `model_not_ready` | The performance model has no capacity estimate yet. |
| `set_lower_bound` | With load-based scaling on, the sized count was stored as the throughput lower bound. |
| `scale` | With load-based scaling off, the sized count was emitted as the scaling decision. |
| `override_by_user_plugin` | Reserved; the built-in scaling loops do not report it. |
| `held_over` | Reserved; the built-in scaling loops do not report it. |
| `circuit_open` | Reserved; the built-in scaling loops do not report it. |
| `rejected_by_plugin` | Reserved; the built-in scaling loops do not report it. |
| `gpu_budget_guard_hold` | The GPU budget does not allow the sized change; the Planner holds the current count. |
| `no_change` | With load-based scaling off, the sized count equals the current count. |
| `gpu_budget_reconcile` | The current allocation is outside the GPU budget; the Planner moves it back into the budget. |
| `missing_engine_metadata` | The workers have not published the engine limits that the capacity estimate needs. |
| `capacity_misses_sla` | With `throughput_require_eligible_capacity: true`, the capacity estimate misses the SLA and the pool is not sized. |

### EPP stage values

The `stage` label on `dynamo_epp_stage_duration_seconds`.

| Stage | Measures |
|---|---|
| `receive_body` | From the request headers to the end of the request body: the gateway streaming the client's body to the EPP |
| `model_probe` | Reading the `model` field out of the request body |
| `parse` | Parsing the request body into the typed request |
| `blocking_wait` | Waiting for a tokenization slot (one per core) and a blocking-pool thread before rendering the chat template, for chat requests |
| `template` | Rendering the chat template, for chat requests |
| `tokenize` | Tokenizing the rendered prompt, or a text `/v1/completions` prompt; for the latter it includes the waits for a tokenization slot and a blocking-pool thread |
| `select` | Choosing the prefill and decode workers, including router queueing |
| `book` | Registering the request with the router's load bookkeeping |
| `pick` | The whole worker pick: `parse` through `book` and the waits between them |
| `rewrite` | Rewriting the forwarded body: injecting `nvext.token_data`, stripping `nvext`, setting the cache salt |
| `response_headers` | From the routing decision to the response headers: the gateway sending the body to the sidecar, and the sidecar reading it and answering. Streamed 2xx responses only |
| `first_response` | From the routing decision to the first non-empty response chunk: the gateway, sidecar and worker producing the first token. Streamed 2xx responses only |
| `epp_ttft` | From the request headers to the first non-empty response chunk: the time to first token as the EPP sees it. The client's time to first token minus this is the time spent outside the EPP's view, without comparing clocks across nodes. Streamed 2xx responses only |

`parse` through `book` are recorded when the EPP discovers Dynamo workers. In standalone mode, which tokenizes through a render service, only `receive_body`, `model_probe`, `pick`, `rewrite`, `response_headers`, `first_response` and `epp_ttft` are recorded.

### EPP task values

The `task` label on `dynamo_epp_task_poll_seconds` and `dynamo_epp_task_schedule_delay_seconds`.

| Task | Does |
|---|---|
| `ext_proc_stream` | One ext_proc stream: reads the gateway's messages, picks a worker and relays the response |
| `h2_connection` | One gateway connection: TLS and every HTTP/2 frame of every stream on it |
| `hyper` | A task hyper-util spawns: one per HTTP/2 request the EPP serves, which hands an ext_proc stream's responses to its connection, and the connection tasks of the EPP's own HTTP and gRPC clients |
| `prefill_watcher` | The once-a-second scan for prefill workers |
| `other` | Any other task |

## Related

- [Metrics Catalog](metrics-catalog.mdx) — the `dynamo_*` metrics these labels attach to.
- [Operator Metrics](operator-metrics.mdx) — Kubernetes operator metrics and their distinct label sets.
- [Environment Variables](environment-variables.mdx) — variables that enable and configure metric emission.
