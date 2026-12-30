---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Configuration and Tuning
subtitle: Choose a worker-selection policy, set up queues and session affinity, and tune the KV router
---

This page covers the router settings you change most often, one task per section. Every flag, environment variable, default and policy-file key is in the [Frontend Configuration Reference](../../../../reference/components/frontend-configuration.mdx#router). How the router scores workers is in [Routing Concepts](routing-concepts.md), and how it works inside is in [Router Design](router-design.md).

## Before You Begin

- A frontend and at least one worker, from the [CLI quickstart](../../../../cli/getting-started/quickstart.mdx) or the [Kubernetes quickstart](../../../../kubernetes/getting-started/quickstart.mdx).
- For cache-aware routing, `--router-mode kv` on the frontend, and workers that publish KV events.

Most settings go in one YAML file, the router policy file, passed with `--router-policy-config` (`DYN_ROUTER_POLICY_CONFIG`) and read once at startup. Its keys are listed in [Router Policy File](../../../../reference/components/frontend-configuration.mdx#router-policy-file).

## Configuration Scope and Precedence

The frontend's router settings are the default for every worker set: the replicas with the same namespace, component, endpoint, model and worker type.

- If a worker set's workers advertise router flags, those replace the frontend's settings for that set. They do not merge: a worker that advertises only `--router-mode kv` gets the defaults, not the frontend's values, so restate every non-default setting on the workers.
- One exception applies to the prefill hop of disaggregated serving. When the prefill workers advertise router flags without a policy file, the hop still uses the decode worker set's policy file for its policy classes, worker selection and request classifier, because requests are classified and queued there. The file's `router` section is not applied over the advertised settings.
- The frontend logs what each set resolved to: `Activating router` for an aggregated or decode set, `Activating prefill router` for the prefill hop.

### Worker-Set Admission and Succession

Every replica in a worker set must have the same model deployment card checksum. The first card a frontend sees wins; a replica with a different checksum gets no traffic, and the frontend logs it at `ERROR`. Versioned namespaces in a rolling update are separate sets. See [Worker-Set Admission](router-design.md#worker-set-admission).

<a id="routing-behavior"></a>

## Choose a Routing Mode

| Mode | Use it when |
|---|---|
| `round-robin` (default; `kv` when `--router-policy-config` is set), `random` | Workers are interchangeable and prompts share little prefix. |
| `least-loaded` | Request cost varies and cache reuse does not matter. |
| `kv` | Prompts share prefixes, such as chat history, agents or RAG. Needs KV events, or `--no-router-kv-events` for approximate routing. |
| `device-aware-weighted` | CPU and non-CPU workers share an endpoint. Optionally set `DYN_ENCODER_CUDA_TO_CPU_RATIO` (default `8`). |
| `direct` | An upstream component has already picked the worker. |

### Worker-Selection Policies

In KV mode, a worker-selection policy picks the worker for each role. See [Built-in policies](../../../../reference/components/frontend-configuration.mdx#built-in-policies) for the full list. [SITA](../../../../reference/components/frontend-configuration.mdx#sita-parameters) assigns requests to worker bands by estimated work. [Prefill Buckets](#prefill-buckets) routes Prefill requests to configured worker groups.

```yaml
worker_selection:
  aggregated: dynamo-two-tier-cost-fn
  prefill: dynamo-two-tier-cost-fn
  decode: dynamo-two-tier-cost-fn
```

```bash
python3 -m dynamo.frontend --router-policy-config worker-selection.yaml
```

An omitted role uses the built-in selector. To compare a policy with `default` without editing the file, set `DYN_ROUTER_WORKER_SELECTION_POLICY`; the full override order is in [Worker Selection](../../../../reference/components/frontend-configuration.mdx#worker-selection). To write your own policy, see [Write Custom Routing Strategies](custom-worker-selection.mdx).

#### Prefill Buckets

**Experimental.** Select `prefill-buckets` under `worker_selection.prefill`.
Set `DYN_PREFILL_GROUP` on every Prefill worker to its deployment group. For
workers in the default group, set it to the value of `default.group`. Use the same
Prefill endpoint for all groups. The worker publishes the group as a
`prefill-group=<name>` taint. The picker only selects ranks that carry exactly one
non-empty Prefill group taint. See the [Prefill buckets configuration](https://github.com/ai-dynamo/dynamo/blob/main/examples/router/custom-policy-example/prefill-buckets.yaml).

The picker evaluates buckets in configuration order. A bucket can match input
length, the best GPU prefix hit ratio in the default group, or both. Unmatched
requests use the default group. For length-only matching, omit
`cache_hit_ratio_below` or set it to `null`.

To let the default group borrow from a dedicated bucket, set
`borrow_by_default.enabled: true` and specify its `default_busy_threshold`.
Every compatible default rank must have a known active Prefill token estimate
strictly above the bucket's threshold times that rank's `max_num_batched_tokens`.
A borrowed rank must fit the request's estimated uncached tokens within its
advertised Prefill token budget. If borrowing yields no candidate, the picker
tries the default group. The picker selects the lowest default cost among the
permitted rows and uses the router's existing queue ordering.

## Tune KV-Aware Scoring

### Configure the Default Policy

Give the default cost model explicit parameters. Values you omit keep their current settings:

```yaml
worker_selection:
  aggregated:
    type: dynamo-default-cost-fn
    parameters:
      overlap_score_credit: 1.0
      overlap_score_credit_decay: 0.0
      prefill_load_scale: 1.0
      router_temperature: 0.0
```

The older scoring flags, such as `--router-kv-overlap-score-credit`, still work with a warning; move their values into `parameters`. The mapping is in [Default Policy Parameters](../../../../reference/components/frontend-configuration.mdx#default-policy-parameters).

### Tuning Guidelines

Start with the defaults, then change one setting at a time against representative traffic.

| Goal | Change |
|---|---|
| More cache reuse, lower TTFT | Raise `overlap_score_credit`. Lower it to spread load and reduce ITL. |
| Stop busy, cache-rich workers from winning every request | Raise `overlap_score_credit_decay`. |
| Weigh prompt load against decode load | Change `prefill_load_scale`. |
| Balance batch size when decode is compute-bound | Raise `decode_active_request_weight` a little. **Experimental.** |
| Credit CPU or disk cache hits | `--router-host-cache-hit-weight`, `--router-disk-cache-hit-weight` |
| Backend KV events are unreliable | `--no-router-kv-events` |
| Bursts of requests that share a new prefix | `--router-predicted-ttl-secs 5` |
| Disaggregated decode does not reuse transferred blocks | `--no-router-assume-kv-reuse` |
| A router that serves only decode | `--no-router-track-prefill-tokens` |
| Output-heavy traffic | `--router-track-output-blocks`, with `nvext.agent_hints.osl` |
| Smoother prefill load | `--router-prefill-load-model ais` |

For per-request hints (`priority`, `osl`, `speculative_prefill`), see [NVIDIA Request Extensions (`nvext`)](../../../additional-resources/nvidia-request-extensions-nvext.md#agent-hints).

### Shared Router Settings

The optional `router` section of the policy file sets cache and tracking for every policy in the process and overrides the matching flags. The keys are in [Shared Router Settings](../../../../reference/components/frontend-configuration.mdx#shared-router-settings).

### Replace the Load-Aware Preset

`--load-aware` (`DYN_ROUTER_LOAD_AWARE`) is deprecated. To route by load without cache inputs, set `overlap_score_credit: 0` and `shared_cache_multiplier: 0` in the default policy's `parameters`, start the frontend with `--router-mode kv --router-policy-config worker-selection.yaml`, and add:

```yaml
router:
  use_kv_events: false
  router_track_active_blocks: true
  router_track_prefill_tokens: true
  router_assume_kv_reuse: false
  use_remote_indexer: false
  serve_indexer: false
  shared_cache_type: none
  router_predicted_ttl_secs: null
```

<a id="aic-prefill-load-model"></a>

### AIS Prefill Load Model

For offline deployments with a Hugging Face model ID, [prefetch the model configuration into the AISim cache](../../../../reference/components/mocker-cli-reference.mdx#offline-model-preparation) before starting the Frontend. The Router needs a ready estimator at startup and cannot train one from traffic.

With `--router-prefill-load-model ais`, the router predicts each request's prefill time with an AIS perf model and decays the oldest active prefill on each worker, instead of holding prompt load until the first token. It needs `--router-mode kv` and prefill-token tracking:

```bash
python -m dynamo.frontend \
    --router-mode kv \
    --router-prefill-load-model ais \
    --ais-perf-model perf-model.yaml
```

The perf-model format and the deprecated `--ais-*` inputs are in [AIS Prefill Load Model](../../../../reference/components/frontend-configuration.mdx#ais-prefill-load-model). Background is in [Prefill Load Modeling](routing-concepts.md#prefill-load-modeling).

## Set Busy Thresholds and Queues

A busy threshold marks a worker as full. Where the threshold lives decides what happens next:

| Setting | Effect |
|---|---|
| `--active-decode-blocks-threshold`, `--active-prefill-tokens-threshold`, `--active-prefill-tokens-threshold-frac` | Remove a full worker from the candidates. See [Router Filtering](worker-filtering.md). |
| A policy class's `prefill_busy_threshold_frac` or `decode_busy_threshold_frac` | Hold the request in the router while every eligible worker is full, then route on fresh load. |

In disaggregated serving the decode worker set's queue is a pass-through, so neither hop enforces `decode_busy_threshold_frac`; the frontend logs a warning when a policy sets it.

### Policy-Class Queues

A policy class is a named queue with its own DRR share, TTFT budget, queue limits and busy thresholds:

```yaml
default_policy_class: standard
policy_classes:
  - name: priority
    quantum: 800
    slo_ttft_ms: 1000
    controlled_delay: true
    prefill_busy_threshold_frac: 1.0
  - name: standard
    quantum: 200
    slo_ttft_ms: 3000
    prefill_busy_threshold_frac: 1.0
```

```bash
python -m dynamo.frontend \
    --router-mode kv \
    --router-policy-config examples/router/policy-class-queues.yaml
```

Clients pick a class by sending its name in `x-dynamo-meta-policy-class`; an unknown name fails with HTTP 400. Choose `queue_policy: wspt` for average TTFT across short and long requests, or `fcfs` for tail TTFT. Every key and queue policy is in [Policy Classes](../../../../reference/components/frontend-configuration.mdx#policy-classes), and how the queues behave is in [Policy-Class Queue Internals](router-design.md#policy-class-queue-internals). A two-class walkthrough is in [Prioritize Premium Requests with Policy Classes](deficit-round-robin.md#prioritize-premium-requests-with-policy-classes), and a tested sample is [`policy-class-queues.yaml`](https://github.com/ai-dynamo/dynamo/blob/main/examples/router/policy-class-queues.yaml).

`--router-queue-threshold` and `--router-queue-policy` are deprecated and still work with a warning. Use `prefill_busy_threshold_frac` and `queue_policy` on a class instead.

#### Migrate from Policy Families and Cache Buckets

`default_policy_family`, `uncached_isl_buckets`, `policy_family` and `cache_bucket` are removed, and a profile that sets any of them fails to load. When each family had one bucket, delete the bucket fields and name the default family's class in `default_policy_class`; clients keep sending the same names. When a family had several buckets, choose the classes you want and update the names clients send and classifiers set. To keep cached and uncached traffic apart, give each its own class and select it upstream or with a [custom request classifier](custom-admission-control.md).

<a id="session-affinity"></a>

## Turn On Session Affinity

Session affinity keeps a session's requests on one worker so later turns reuse its cache. It is off until you set a TTL:

```bash
python -m dynamo.frontend \
  --router-mode kv \
  --router-session-affinity-ttl-secs 300 \
  --router-session-affinity-mode soft
```

| Flag | Default | Purpose |
|---|---|---|
| `--router-session-affinity-ttl-secs` | off | Turns affinity on with this idle TTL. |
| `--router-session-affinity-mode` | `hard` | `hard` pins the session; `soft` passes the binding to the policy as a preference. |
| `--router-session-affinity-max-entries` | `131072` | Sessions per worker set per frontend. |

Requests name the session with `X-Dynamo-Session-ID` or an agent-native header (see [Session IDs](../../../../use-cases/agents/session-ids.mdx)). Subagents with a parent session ID (`X-Dynamo-Parent-Session-ID`, `x-claude-code-parent-agent-id`, `x-codex-parent-thread-id` or `x-parent-session-id`) share their parent's binding (**Experimental**); with TensorRT-LLM's `attention_dp_config.kv_cache_routing_conversation_affinity`, set `--conversation-affinity-dp-rank-source dynamo` on the worker. How bindings work is in [Session Affinity](session-affinity.mdx), and replica sync is in [Session Affinity Synchronization](router-design.md#session-affinity-synchronization).

## Set Up Event Transport

### KV Event Transport

By default the router consumes the KV events workers publish. `--no-router-kv-events` turns that off, and the router predicts cache state from its own routing decisions. Which engine flags publish events is in [Router Operations](router-operations.md#turn-worker-kv-events-on-or-off). To publish events from a custom engine, see [KV Event Publishing for Custom Engines](../../../advanced-customizations/writing-custom-backends/publish-kv-events.md).

### Topology-Aware KV Transfer

This is set on workers. On Kubernetes, set `spec.experimental.kvTransferPolicy` on the DynamoGraphDeployment. Elsewhere, set `DYN_TOPOLOGY_ENABLED`, `DYN_TOPOLOGY_MOUNT_PATH`, `DYN_KV_TRANSFER_DOMAIN` and `DYN_KV_TRANSFER_ENFORCEMENT`, plus `DYN_KV_TRANSFER_PREFERRED_WEIGHT` when enforcement is `preferred`. See [Topology-Aware KV Transfer](topology-aware-kv-transfer.md).

## Change Policy at Runtime

<a id="runtime-policy-updates"></a>

**Experimental.** With `DYN_ENABLE_FRONTEND_ADMIN_API=1`, you can change the default policy's scoring and a model's busy thresholds without a restart, through the admin listener (`127.0.0.1:8002` by default):

```bash
# Find the router instance and its revision
curl --get http://localhost:8002/router_policy --data-urlencode model=qwen

# Change its scoring
curl -X PATCH http://localhost:8002/router_policy -H 'Content-Type: application/json' \
  -d '{"router_id":"<router_id>","expected_revision":0,"parameters":{"overlap_score_credit":1.5}}'

# Change the model's busy thresholds
curl -X POST http://localhost:8002/router_policy/busy_threshold -H 'Content-Type: application/json' \
  -d '{"model":"qwen","active_prefill_tokens_threshold_frac":0.8}'
```

Updates apply to one frontend process and are not saved. The listener has no authentication. Request fields, status codes and access rules are in [Router Policy Updates](../../../../reference/components/frontend-configuration.mdx#router-policy-updates).

## Watch the Router's Metrics

The router's metrics are on the frontend's HTTP port (default 8000) at `/metrics`:

- **`dynamo_component_router_*`**: per-request router metrics, bridged through `drt_metrics`. Populated in KV mode; zero in other modes. The standalone router registers them on `DYN_SYSTEM_PORT` when set.
- **`dynamo_router_overhead_*`** and **`dynamo_frontend_worker_*`**: routing overhead and per-worker gauges. Frontend only.
- **`dynamo_frontend_router_admission_rejected_total`**: requests a policy class rejected, by `reason`.

The full list is in the [Metrics Catalog](../../../../reference/observability/metrics-catalog.mdx#router-metrics). To check that routing works, see [Verify and Monitor the Router](verify-and-monitor-the-router.mdx).
