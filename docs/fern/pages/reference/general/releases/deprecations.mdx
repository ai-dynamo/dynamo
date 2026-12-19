---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Deprecations
subtitle: Breaking changes, deprecations, and removals across Dynamo releases
---

import { ReferenceStyles } from "@/components/ReferenceStyles";
import { UpgradeSelector } from "@/components/UpgradeSelector";
import { RELEASE_STATS } from "@/components/releases.data";

<ReferenceStyles />

This page is the ledger of breaking changes, behavioral changes, and deprecations and removals for each Dynamo release, mirrored verbatim from the GitHub release notes. Each entry carries a badge: <span className="dynref-badge dynref-badge--red">Removed</span> means the surface is gone, <span className="dynref-badge dynref-badge--amber">Deprecated</span> means it still works but emits warnings, and <span className="dynref-badge dynref-badge--blue">Behavioral</span> means defaults or behavior changed.

Upgrading? Pick the version you run today to see the dependency migration and the exact reading list.

<UpgradeSelector />

<a id="v190"></a>

## v1.9.0 - Upcoming

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **The frontend sends `input_trigger` in every `agent_context` it passes to workers**. A session-tagged native `/generate` request now sends `"input_trigger": "other"` where the field was absent before, so workers and the router session context see `other` instead of no trigger. Chat Completions, Responses, and Anthropic Messages keep their classified values, Completions keeps sending `other`, and request traces are unchanged. Workers and the standalone router still accept an `agent_context` without `input_trigger`, which frontends through v1.8 send on native `/generate`. They will start requiring it in v1.11.

  > **Migrate:** Custom senders of `PreprocessedRequest`, including request dicts passed to `KvRouter.generate_from_request`, set `agent_context.input_trigger` before v1.11.

<span className="dynref-badge dynref-badge--red">Removed</span> **Removed the v1.3 compatibility in the Router config of worker model cards** ([#20574](https://github.com/ai-dynamo/dynamo/pull/20574)). The Router config (`KvRouterConfig`) in a worker's model card now always writes seven fields that v1.4 left out when they held their default values: `decode_active_request_weight`, `router_tracking_hash`, `enable_session_prefix_index`, `conditional_disagg_enabled`, `conditional_disagg_policy`, `conditional_disagg_eff_isl_threshold`, and `conditional_disagg_eff_isl_ratio_threshold`. v1.4 left them out so that v1.3 frontends could read v1.4 cards during a rolling upgrade. Optional fields that are unset, such as `router_tracking_key_file`, and settings that apply only to the local process are still left out. Frontends older than v1.6 cannot read the new cards, and they are outside the supported N-2 window. The `durable_kv_events` key has had no effect since JetStream durable KV events were removed, and no Router config input accepts it anymore, including `KvRouterConfig.from_json`. A config that contains it now fails with an unknown-field error. Before, `durable_kv_events: false` was ignored and only `true` was rejected.

  > **Migrate:** Delete `durable_kv_events` from saved Router configs. Keep frontends and workers within the supported N-2 version window.

<span className="dynref-badge dynref-badge--red">Removed</span> **Removed `start_worker_kv_query_endpoint` from `dynamo_backend_common::kv_publisher`.** ([#20569](https://github.com/ai-dynamo/dynamo/pull/20569)). This status-less helper was kept for rolling upgrades from v1.2 Worker-only publishers. Worker KV query replies do not change: a Worker recovery dump is still an all-rank (`ResetScope::All`) replacement.

  > **Migrate (Rust):** Call `start_worker_kv_query_endpoint_with_status` with the same arguments plus a status argument: `None` for a worker without a KV state agent (the old behavior), or `Some(status)` with the agent's `Arc<KvStateAgentStatusCell>`.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Worker model cards write the AIS prefill load model as `"ais"`** ([#20621](https://github.com/ai-dynamo/dynamo/pull/20621)). A worker that enables the AIS prefill load model now writes `router_prefill_load_model` as `"ais"` in its model card's router config; v1.8.0 and earlier wrote `"aic"`. Frontends from v1.6 on read both spellings, and v1.9 still reads `"aic"` from older workers. A v1.5 or older frontend does not recognize a v1.9 worker's card that sets this value. The `--router-prefill-load-model` flag and `DYN_ROUTER_PREFILL_LOAD_MODEL` keep their spellings and still accept `aic`, so a worker started with `aic` also writes `"ais"`.

  > **Migrate:** Upgrade frontends to v1.6 or later before running v1.9 workers that enable the AIS prefill load model, whether through `--router-prefill-load-model` or `DYN_ROUTER_PREFILL_LOAD_MODEL`, and with either `ais` or `aic`.

<span className="dynref-badge dynref-badge--red">Removed</span> **Removed the v1.2 model deployment card compatibility paths** ([#20601](https://github.com/ai-dynamo/dynamo/pull/20601)). Frontends and the Pool Relay no longer read the top-level `context_length` key of a model deployment card, and workers no longer write it; the context length comes from `runtime_config.context_length`, then `architectural_max_context_length`. A card that sets `ModelType::Prefill` but has no `worker_type` is no longer treated as a prefill worker. A card without a `worker_type` also no longer bypasses readiness gating: its namespace reports not ready on `GET /v1/models/{model}/ready`, and the Pool Relay reports it `UNAVAILABLE` and never sets `legacy_fallback_active`. Every worker in the supported upgrade window already writes `worker_type` and `runtime_config.context_length`, so only older workers are affected.

  > **Migrate:** Upgrade such workers. Otherwise, register them with an explicit `worker_type` and move the engine limit from the top-level `context_length` into `runtime_config.context_length`; without it, the card's context length is `0`.

<span className="dynref-badge dynref-badge--red">Removed</span> **Removed the flat Planner Sweeper preset fields** ([#20558](https://github.com/ai-dynamo/dynamo/pull/20558)), deprecated since v1.5.0. The Dynamo Planner search space of the AISimulate Sweeper no longer accepts a bare list for `scaling_policy`, `fpm_sampling`, or `load_sensitivity`, or the `load_predictor_candidates` field. A sweep config that uses them now fails validation instead of being upgraded with a `FutureWarning`. A Sweeper plan whose state was written before v1.5.0 stores the flat fields, so it no longer materializes; generate the search space again.

  > **Migrate:** Nest the choices under each group's `preset` field: `scaling_policy: {preset: [...]}`, `fpm_sampling: {preset: [...]}`, `load_sensitivity: {preset: [...]}`, and `load_predictor: {preset: [...]}` in place of `load_predictor_candidates: [...]`. See [Dynamo Providers](../../../developer-guide/knowledge-base/modular-components/ai-simulate-experimental/sweeper-experimental/dynamo-integration.md#dynamo-providers).

<span className="dynref-badge dynref-badge--red">Removed</span> **The mocker's SGLang aliases `--sglang-page-size` and `--sglang-schedule-policy fcfs`** ([#20549](https://github.com/ai-dynamo/dynamo/pull/20549)), deprecated since v1.6.0. A mocker started with `--sglang-page-size` now stops at startup with an `unrecognized arguments` error, and one started with `--sglang-schedule-policy fcfs` stops with an `invalid choice` error. `--sglang-schedule-policy` accepts `fifo` and `lpm`. The router's `--router-queue-policy fcfs` is a different setting and is not affected.

  > **Migrate:** Replace `--sglang-page-size N` with `--block-size N`, and `--sglang-schedule-policy fcfs` with `--sglang-schedule-policy fifo`.

<span className="dynref-badge dynref-badge--red">Removed</span> **Removed the internal `nvext.frontend_accepts_audio_chunks` signal for `/v1/audio/speech`** ([#20557](https://github.com/ai-dynamo/dynamo/pull/20557)). The frontend no longer sends it, and vLLM-Omni speech workers ignore it. A worker now streams audio chunks for every base64 request at speed 1.0 whose `response_format` is `pcm`, `wav`, or unset (which defaults to `wav`), whichever frontend sent it. The format match is case-sensitive, so `WAV` still returns one complete response. URL delivery, other formats, a speed other than 1.0, and Audex still return one complete response. A frontend older than v1.4 behind a current worker may decode only the first chunk. A client that still sends the key gets it ignored, where a non-boolean value used to return a 400.

  > **Migrate:** Upgrade frontends before workers, or keep frontends within two releases of the workers. Frontends from v1.4 through v1.8 concatenate the chunks and keep working with a current worker.

<span className="dynref-badge dynref-badge--red">Removed</span> **Positional KV events whose metadata tail does not follow the fixed layout are no longer decoded** ([#20573](https://github.com/ai-dynamo/dynamo/pull/20573)). A positional (tuple) `BlockStored` or `BlockRemoved` KV event may end with the metadata slots `group_idx`, `kv_cache_spec_kind`, `kv_cache_spec_sliding_window`, `locality`, and `ownership`, in that order. The fallback that guessed these fields by type is removed. It accepted the compact and opportunistic tails that v1.2 vLLM workers published, including `block_mm_infos` sent as a tail slot. An event with such a tail now fails to decode: the router or KV publisher logs a decode warning and skips the whole batch. Skipped stores add no routing credit. Skipped removals can leave previously indexed blocks with stale routing credit. Named-map events and positional events with no metadata tail are unchanged.

  > **Migrate:** Upgrade workers that publish these tuples to a supported release. Supported vLLM, SGLang, and TensorRT-LLM workers publish named-map events.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **`CaseWorker` in the Router plugin test harness is no longer `Copy`** ([#20812](https://github.com/ai-dynamo/dynamo/pull/20812)). `dynamo_kv_router::plugins::testing::CaseWorker` now holds the routing taints a worker advertises, set with `CaseWorker::taint`, so it implements `Clone` but not `Copy`. A plugin test that passes one `CaseWorker` value to more than one `SelectionCase::worker` or `SelectionCase::set_worker` call no longer compiles.

  > **Migrate (Rust):** Call `.clone()` on a `CaseWorker` value that a test uses more than once.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Prometheus labels for discovery instance IDs now use lowercase hexadecimal.** This affects `worker_id` on frontend per-worker gauges and runtime-backed Planner per-engine gauges, and the `router_worker_id` and `router_id` labels ([#19460](https://github.com/ai-dynamo/dynamo/pull/19460)).

  > **Migrate:** Update exact-match selectors in dashboards and alerts. For worker 123, change `worker_id="123"` to `worker_id="7b"`. During a rolling upgrade, scope per-worker queries to one exporter version because the same digit-only label can identify different workers. See [Metric Labels](../../observability/metric-labels.mdx#runtime-injected-labels).

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **The frontend host owns the model catalog, the request metrics, and the system routes for every input.** The HTTP, KServe gRPC, and interactive text frontends now start through one host in `dynamo-llm` that discovers models, builds the routers, registers the frontend metrics, serves `/health`, `/live`, and `/metrics`, and drains requests in flight on shutdown. For a client, the HTTP frontend changes only in when a model route is on (see the table). The KServe gRPC frontend no longer starts an HTTP service with every model route disabled: the host serves its system routes on `--grpc-metrics-port`.

| Area | Before | Now |
| :---- | :---- | :---- |
| KServe gRPC frontend, `/metrics` | The model configuration and migration metrics were not populated, and the `dynamo_router_*` metrics were not registered | Served, as on the HTTP frontend |
| KServe gRPC frontend, `--grpc-metrics-port` | Also answered `/v1/models` (the discovered models), `/openapi.json`, and `/docs` | Serves `/health`, `/live`, and `/metrics` |
| KServe gRPC frontend, shutdown | Stopped accepting connections and waited for open streams | Reports not ready and rejects new inference RPCs while it drains. An open stream ends when the drain starts if it is idle, and after its current response if not. RPCs still running after `DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS` (default 5 s) are cancelled, then it stops |
| HTTP frontend, which model routes are on | A route turned on when a registered model card named its model type | A route is on while a registered model has an engine for it |
| HTTP frontend given a TLS certificate or key file that is missing or invalid | A missing file failed after the trace sinks had started; an unreadable or invalid file failed after discovery had started | Fails before the trace sinks, discovery, or any listener starts |

  > **Migrate:** A probe that read `/v1/models` on the KServe gRPC metrics port uses `/health` on that port. The model list is no longer served there; check a model by name with the gRPC `ModelReady` or `ModelMetadata` call. The TLS flags still apply to the HTTP frontend's own port only; the KServe gRPC metrics port stays plain HTTP.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **`IndexerQueryRequest` has a new public field, `max_reusable_blocks`** ([#16875](https://github.com/ai-dynamo/dynamo/pull/16875)). The Router sets it on every query whose prompt token length it knows, and the indexer applies it only to the workers of a hybrid model (attention plus recurrent state). Rust code that builds the request with a struct literal that lists every field no longer compiles, including through the `dynamo_kv_router` alias. The wire format is unchanged for existing clients: the field is optional, and a sender omits it when it is unset.

  > **Migrate:** End the struct literal with `..Default::default()`, or set `max_reusable_blocks: None`.

<span className="dynref-badge dynref-badge--red">Removed</span> **Frontend engine type aliases moved from `dynamo-frontend-protocols` to `dynamo-discovery`** ([#20042](https://github.com/ai-dynamo/dynamo/pull/20042)). Request and response types remain in `dynamo-frontend-protocols`.

  > **Migrate (Rust):** For engine aliases such as `OpenAIChatCompletionsStreamingEngine` and `OpenAICompletionsUnaryEngine`, depend on `dynamo-discovery` and import from `dynamo_discovery::types`, for example `dynamo_discovery::types::openai::chat_completions::OpenAIChatCompletionsStreamingEngine`.

<a id="v180"></a>

## v1.8.0 - Dec 17, 2026

**ACTION REQUIRED:** the following changes may require updates before upgrading.

### Cluster and Helm Upgrades

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Grove and KAI Scheduler:** The bundled Grove chart and external Grove preflight minimum moved `v0.2.0-beta1` -> `v0.2.1-beta1`, and bundled KAI Scheduler moved `0.17.0` -> `0.19.1` ([#20194](https://github.com/ai-dynamo/dynamo/pull/20194), [#20362](https://github.com/ai-dynamo/dynamo/pull/20362)).

> **Migrate:** Upgrade externally managed Grove and its CRDs to v0.2.1-beta1 or later before upgrading Dynamo, or the Grove preflight fails. Migrate stale stored KAI CRD versions before retrying the Helm upgrade, and keep the KAI staleness setting when using Grove's KAI backend. See [Grove and KAI Scheduler](https://github.com/ai-dynamo/dynamo/blob/release/1.8.0/deploy/helm/charts/platform/README.md#grove-and-kai-scheduler).

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **DGDR v1beta2 APIs:** The operator installs and serves the Request, Run, and Candidate APIs by default. The legacy Helm switch no longer gates Planner live-retune RBAC ([#18313](https://github.com/ai-dynamo/dynamo/pull/18313), [#19424](https://github.com/ai-dynamo/dynamo/pull/19424)).

> **Migrate:** Remove `--dgdr-v1beta2-enabled` from custom operator and CRD-installer commands and drop `dynamo-operator.dgdrV1Beta2.enabled` and `dynamo-operator.dgdrV1Beta2.plannerLiveRetune` from Helm overrides. With `dynamo-operator.upgradeCRD=false` (including namespace-restricted installs), install the matching CRDs before upgrading. See [DGDR v1beta2 Available by Default](https://github.com/ai-dynamo/dynamo/blob/release/1.8.0/deploy/helm/charts/platform/README.md#dgdr-v1beta2-available-by-default).

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Environment variable order:** For DGDs whose operator origin is 1.8.0 or later, the operator now preserves source-list order with topological ordering across layers instead of sorting alphabetically, a specific definition replaces the whole general definition (including `valueFrom`), admission rejects duplicate names in `spec.env` even on unchanged updates, and generated DCDs keep graph defaults in `spec.env` instead of flattening them into the PodTemplate ([#15376](https://github.com/ai-dynamo/dynamo/pull/15376)).

> **Migrate:** Review `spec.env` and each `podTemplate.spec.containers[*].env`, declare source variables before dependents in the same list, de-duplicate `spec.env` names, and update tooling that read defaults from generated DCD containers. Existing DGDs keep legacy output, and recreating one opts it in and causes downtime. See [Environment variable order in newly created DGDs](https://github.com/ai-dynamo/dynamo/blob/release/1.8.0/deploy/helm/charts/platform/README.md#environment-variable-order-in-newly-created-dgds).

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Backend framework admission:** The webhook now resolves `spec.backendFramework` the way rendering does and rejects a DGD or DCD it cannot resolve (accepted, then failed in status -> rejected on `spec.backendFramework`), including on updates ([#20040](https://github.com/ai-dynamo/dynamo/pull/20040)).

> **Migrate:** Make `spec.backendFramework` and the worker `python -m dynamo.<backend>` launcher commands name one framework, and deploy workers of different frameworks as separate DGDs. Stored resources in a mismatched state reject updates until corrected.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **compilationCache:** Admission now requires `compilationCache.mountPath` unless the resolved backend is vLLM ([#19465](https://github.com/ai-dynamo/dynamo/pull/19465)).

> **Migrate:** Add an explicit `compilationCache.mountPath` (and `volumeMounts[].mountPoint` for v1alpha1 `useAsCompilationCache`) for SGLang and TensorRT-LLM components before applying manifests.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **DGD status:** A DynamoGraphDeployment now reports `failed` with reason `component_crash_looping` when a component crash-loops (stayed `pending` -> `failed`), and the DCD sets Available=False with reason `ContainerCrashLooping` ([#16426](https://github.com/ai-dynamo/dynamo/pull/16426)).

> **Migrate:** Update automation and health checks (for example Argo CD or CI waits) that assumed crash-looping graphs stay `pending`.

### Engine and Container Upgrades

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **vLLM:** The `ai-dynamo[vllm]` extra now pins vLLM 0.35.0. The CUDA vLLM image uses Python 3.14 and CUDA 13.2 ([#18899](https://github.com/ai-dynamo/dynamo/pull/18899), [#20612](https://github.com/ai-dynamo/dynamo/pull/20612), [#20954](https://github.com/ai-dynamo/dynamo/pull/20954)).

> **Migrate:** Python 3.14 and CUDA 13.2 are required for the v1.8.0 CUDA vLLM image (CPU and XPU images use vLLM 0.34.0).

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **SGLang runtime image:** The CUDA image moved `lmsysorg/sglang:v0.5.23-cu130-runtime` -> `lmsysorg/sglang:v1.0.0-cu130-runtime`, and SGLang 1.0.0 removed `--enable-dp-attention` in favor of `--attention-data-parallel-size` / `--attn-dp-size` ([#19471](https://github.com/ai-dynamo/dynamo/pull/19471)).

> **Migrate:** Rebuild or repull the SGLang CUDA container, replace `--enable-dp-attention` plus `--data-parallel-size` in worker args, or pin the old base image in `container/context.yaml` to stay on SGLang 0.5.23.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **SGLang sidecars:** Launch scripts and deploy YAMLs now set `SGLANG_RUST_SERVER=1` (Python HTTP server -> SGLang Rust server) and no longer pass `--disaggregation-bootstrap-port` ([#17431](https://github.com/ai-dynamo/dynamo/pull/17431)).

> **Migrate:** Use SGLang v0.5.23 or later and accept the Rust-server limitations (no LoRA adapters, no `--allowed-media-domains`), stop passing `--disaggregation-bootstrap-port`, or keep pinning the previous scripts.

### Frontend and API Clients

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Anthropic Messages API:** `/v1/messages` and `/v1/messages/count_tokens` are now served by default for chat models, usage now reports backend cache-write tokens in `cache_creation_input_tokens` and excludes them from `input_tokens`, and streaming `message_delta` always includes `"stop_sequence": null` when unmatched ([#20025](https://github.com/ai-dynamo/dynamo/pull/20025), [#17991](https://github.com/ai-dynamo/dynamo/pull/17991), [#18345](https://github.com/ai-dynamo/dynamo/pull/18345)).

> **Migrate:** Update clients that sum usage fields to treat `input_tokens`, `cache_read_input_tokens`, and `cache_creation_input_tokens` as non-overlapping, and tolerate an explicit null `stop_sequence`.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Frontend chat template kwargs:** `--default-chat-template-kwargs` now merges into every chat, Responses, and Anthropic request for all backends (only with `--dyn-chat-processor vllm` -> everywhere), and the SGLang and vLLM workers no longer accept it ([#16570](https://github.com/ai-dynamo/dynamo/pull/16570)).

> **Migrate:** Move the flag from SGLang and vLLM workers to `python -m dynamo.frontend`, and review values such as `{"enable_thinking": false}` since they now affect all backends.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **OpenAI errors:** Handler-rendered OpenAI errors, including backend client errors, now return HTTP 422 even with `--reject-media` off (previous status such as 400 -> 422) ([#17874](https://github.com/ai-dynamo/dynamo/pull/17874)).

> **Migrate:** Update clients and gateways that key off HTTP status to treat 422 as a client validation error.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Frontend Request Input Validation:** Control-token spellings in request text (for example `<|im_end|>`) now encode as ordinary text by default (`DYN_REQUEST_CONTROL_TOKENS_AS_TEXT=1` implicit), rendered chat prompts with NUL bytes are rejected with HTTP 400, and request bodies with duplicate JSON keys are rejected before dispatch ([#18159](https://github.com/ai-dynamo/dynamo/pull/18159), [#18307](https://github.com/ai-dynamo/dynamo/pull/18307)).

> **Migrate:** Strip NUL bytes and duplicate JSON keys from client request bodies. Set `DYN_REQUEST_CONTROL_TOKENS_AS_TEXT=0` on the Frontend to restore previous control-token tokenization.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Responses reasoning replay:** `encrypted_content` is now emitted in a new replay encoding by default (legacy base64 -> new encoding) ([#18307](https://github.com/ai-dynamo/dynamo/pull/18307)).

> **Migrate:** Set `DYN_RESPONSES_LEGACY_REASONING_REPLAY=1` on the frontend if clients depend on the legacy payloads.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **`mistral` parser:** `--dyn-tool-call-parser mistral` and `--dyn-reasoning-parser mistral` now map to the Mistral v11+ (Tekken) `mistral_4` family, and pre-v11 tokenizers are rejected at registration under `DYN_PARSER_VERSION=auto` or `2` ([#18417](https://github.com/ai-dynamo/dynamo/pull/18417)).

> **Migrate:** For pre-v11 checkpoints such as Mistral-7B-Instruct, set `DYN_PARSER_VERSION=1`, or move to a v11+ checkpoint.

### Router and Discovery

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Two-tier routing:** The `dynamo-two-tier-cost-fn` policy now counts host-pinned (CPU) cache blocks in tier ranking (device blocks only -> `device_blocks + host_cache_hit_weight * host_blocks`, default `DYN_ROUTER_HOST_CACHE_HIT_WEIGHT` 0.75) ([#15689](https://github.com/ai-dynamo/dynamo/pull/15689)).

> **Migrate:** Set the host cache weight to 0.0 (`--router-host-cache-hit-weight`, `DYN_ROUTER_HOST_CACHE_HIT_WEIGHT`, or `router.host_cache_hit_weight`) to restore device-only ranking.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Standalone indexer:** Repeated block store events are now refcounted by default (`idempotent_stores=false`), so a block stays indexed until its last remove ([#18476](https://github.com/ai-dynamo/dynamo/pull/18476)).

> **Migrate:** Register SGLang event sources with `idempotent_stores: true` (or start the indexer with `--idempotent-stores`) so single removes still evict blocks. Leave it false for vLLM.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Worker selection:** The default policy no longer credits blocks a worker could fetch from a peer, which moved to the new `kvcr` policy ([#17647](https://github.com/ai-dynamo/dynamo/pull/17647)).

> **Migrate:** Set `worker_selection.<role>.type: kvcr` with the same parameters to keep the peer-copy credit.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Router mode:** `--router-policy-config <file>` with any `--router-mode` other than `kv` now fails at startup (file silently ignored -> error), and the `--router-mode` default resolves to `kv` when a policy file is given ([#18544](https://github.com/ai-dynamo/dynamo/pull/18544)).

> **Migrate:** Remove the conflicting `--router-mode`, or drop the policy file if you want non-KV routing.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **PoolRelay and `--routing-pool`:** Routing now stops when the last ready Relay view is lost even if discovery candidates remain cached, and Relay started with `--routing-pool` now requires `--routing-pool-region` and registers with Global Discovery on each lease heartbeat ([#17716](https://github.com/ai-dynamo/dynamo/pull/17716), [#18077](https://github.com/ai-dynamo/dynamo/pull/18077)).

> **Migrate:** Keep PoolRelay replicas reachable and ready, pass `--routing-pool-region`, and ensure Global Discovery is reachable from Relays started with `--routing-pool`.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Multimodal KV routing:** Exact image-aware KV routing now covers only model families planned by `dynamo-multimodal` (Qwen-VL, Qwen3-Omni, Kimi-K2.5/K3, GLM5-Next) plus the in-tree Nemotron adapter, and other families such as LLaVA fall back to text-prefix routing ([#19774](https://github.com/ai-dynamo/dynamo/pull/19774)).

> **Migrate:** If you rely on exact image-aware routing for another family, expect text-prefix routing until it is added.

### Planner and AISim

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **AISimulate packaging:** The Python distribution and package renamed `aisimulate` / `aisimulate_core` -> `aisim` / `aisim_core`, and entry-point groups renamed `aisimulate.*` -> `aisim.*` ([#18745](https://github.com/ai-dynamo/dynamo/pull/18745)).

> **Migrate:** Install `aisim`, update imports, and re-register third-party plugins under the `aisim.*` entry-point groups.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Planner `ais_perf_model`:** The `roles` mapping was replaced by a single config or a list keyed by `worker_type` ([#18680](https://github.com/ai-dynamo/dynamo/pull/18680)).

> **Migrate:** Flatten `ais_perf_model.roles` entries into one config or a list of configs that each name their `worker_type`.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Live Retune and Search Space:** Setup moved from DGD root or `spec.experimental` plus hand-written trace env vars, PVC mounts, router args, and admin-port declarations -> `retune.enabled`, `retune.traceStorage.claimName`, and `retune.router.*` on a `planner` component. Admission requires one `frontend` and one `planner` component, Retune Lease state is now format v2 (unreadable by older Planners), and `retune.planner` rejects `min_workers`, `prefill_min_workers`, `decode_min_workers`, `max_num_gpus`, and `min_num_gpus` in favor of searchable `scaling_policy` ([#19493](https://github.com/ai-dynamo/dynamo/pull/19493), [#18111](https://github.com/ai-dynamo/dynamo/pull/18111)).

> **Migrate:** Finish router rollback and cleanup with the old Planner and remove its Retune Leases, move fixed worker/GPU bounds out of the `retune.planner` search space, then enable component `retune` with a ReadWriteMany trace PVC. Restrict access to unauthenticated frontend admin port 8002. See [Live Retune uses explicit component wiring](https://github.com/ai-dynamo/dynamo/blob/release/1.8.0/deploy/helm/charts/platform/README.md#live-retune-uses-explicit-component-wiring).

### Specialized and Single-Backend Changes

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **LPX deployments:** The operator now reads only `deployment.v1.capnp.bin` with explicit `lpuUnits`, no longer reads `manifest.v2.capnp.bin` or legacy placement fields, no longer creates placement ConfigMaps under `/configs`, and rejects a conductor role on LPU-only builds (`lpx-conductor` allowed on any LPX component -> only valid on a hybrid build). The `LpuPipelineRequest` CRD also dropped `allocationMetadata` and `compilerPartitionId` ([#18596](https://github.com/ai-dynamo/dynamo/pull/18596), [#19243](https://github.com/ai-dynamo/dynamo/pull/19243)).

> **Migrate:** Recompile models with a compiler that writes `lpuUnits`, delete every DGD with an LPX component (wait for its `LpuPipelineRequest` objects and Pods to disappear) before upgrading the operator and LPU scheduler together, then remove each `/configs` mount and volume from the manifests and re-apply. Rolling overlap is not supported. Also shorten LPX component and deployment names so derived Pod hostnames stay within 63 characters (now rejected at reconcile). See [LPX units-only deployment contract](https://github.com/ai-dynamo/dynamo/blob/release/1.8.0/deploy/helm/charts/platform/README.md#lpx-units-only-deployment-contract).

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Realtime workers:** The realtime Omni worker now requires a stage config profile that supports `session_mode: duplex`, `--endpoint-types chat,realtime` is rejected at startup, and the realtime text worker aborts startup when `--dyn-tool-call-parser` or `--dyn-reasoning-parser` names a parser vLLM has not registered ([#20116](https://github.com/ai-dynamo/dynamo/pull/20116), [#17520](https://github.com/ai-dynamo/dynamo/pull/17520)).

> **Migrate:** Pass a duplex profile via `--stage-configs-path` or `DYN_OMNI_STAGE_CONFIGS_PATH`, launch separate chat and realtime workers, and use vLLM-registered parser names.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Beam route:** `/v1/chat/completions` on the Beam route now returns HTTP 400 when it cannot enforce forced `tool_choice`, strict tools, or `parallel_tool_calls:false` (served best-effort -> rejected) ([#17626](https://github.com/ai-dynamo/dynamo/pull/17626)).

> **Migrate:** Supply tool schemas inside OpenAI's strict subset or drop those constraints.

### Deprecated and Removed

<span className="dynref-badge dynref-badge--red">Removed</span> **TRT-LLM KVBM:** The `--connector kvbm` option and the `kvbm.trtllm_integration` Python package were removed ([#17229](https://github.com/ai-dynamo/dynamo/pull/17229)).

> **Migrate:** Remove `--connector kvbm` and KVBM settings from TRT-LLM deployments and use `--publish-kv-events` for KV-event publishing. For vLLM, also remove `DynamoConnector` (`kvbm.vllm_integration.connector`) from `--kv-transfer-config`, as vLLM KVBM integration has been removed.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **Per-component AIS perf model flags:** Component-specific flags are deprecated in favor of `--ais-perf-model` / `DYN_AIS_PERF_MODEL` / the `ais_perf_model` config key ([#18680](https://github.com/ai-dynamo/dynamo/pull/18680)).

> **Migrate:** Switch to the unified input before the v1.9 removal. Mixing old and new inputs is an error.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **Anthropic API opt-in:** `--enable-anthropic-api`, `--no-enable-anthropic-api`, `DYN_ENABLE_ANTHROPIC_API`, and the Python `enable_anthropic_api` keyword are deprecated no-ops, with removal planned for v1.9 ([#20025](https://github.com/ai-dynamo/dynamo/pull/20025)).

> **Migrate:** Remove them from launch commands, environments, and entrypoint calls. The Messages API is always on for chat models.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **Omni realtime selectors:** `--realtime` and `DYN_OMNI_REALTIME=true` are deprecated in favor of `--endpoint-types realtime` and `DYN_ENDPOINT_TYPES=realtime` ([#20116](https://github.com/ai-dynamo/dynamo/pull/20116)).

> **Migrate:** Replace them when launching `dynamo.vllm.omni`.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **`muse` parser alias:** `--dyn-tool-call-parser muse` and `--dyn-reasoning-parser muse` are deprecated in favor of `muse_glimmer` ([#18252](https://github.com/ai-dynamo/dynamo/pull/18252)).

> **Migrate:** Replace `muse` with `muse_glimmer` (or `muse_spark_open` for Muse Spark Open) before the alias is removed.

<Accordion title="Detailed migration notes and Rust API changes">

<span className="dynref-badge dynref-badge--red">Removed</span> **Removed legacy in-process LMCache (`LMCacheConnectorV1`) support on vLLM CUDA** ([#20224](https://github.com/ai-dynamo/dynamo/issues/20224)). Upstream LMCache `0.5.8` removed the in-process adapter in favor of the standalone multiprocess `lmcache server` (`LMCacheMPConnector`), and vLLM `0.35` ships Python 3.14 where `lmcache==0.5.6` is unavailable. The legacy CUDA launch scripts (`agg_lmcache.sh`, `agg_lmcache_multiproc.sh`, `disagg_lmcache.sh`) have been removed.

  > **Migrate:** Use `LMCacheMPConnector` with `lmcache server` (local: `examples/backends/vllm/launch/agg_lmcache_mp.sh`; Kubernetes: [Deploy LMCache MP](../../../kubernetes/kv-cache-offloading/lmcache.mdx)) for shared or multi-tier offloading, or vLLM's built-in `OffloadingConnector` for single-worker local CPU offloading.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **The `tcp` default response plane** ([#20271](https://github.com/ai-dynamo/dynamo/pull/20271)). Dynamo v2.0.0 makes `velo` the default response plane. In v1.8 and v1.9, a frontend or worker started with neither `--response-plane` nor `DYN_RESPONSE_PLANE` set still uses `tcp` and logs a warning at startup. A process with any `DYN_TCP_TLS_*` path set or `DYN_TCP_TLS_INSECURE` true stays on `tcp` after the change, because Velo has no TLS, and does not warn.

  > **Migrate:** To keep `tcp`, set `DYN_RESPONSE_PLANE=tcp` (or pass `--response-plane tcp`) on frontends and workers. To switch before v2.0.0, set `DYN_RESPONSE_PLANE=velo` (or pass `--response-plane velo`) on both.

<span className="dynref-badge dynref-badge--red">Removed</span> **Removed the host-only methods, public fields, and host-only names of the Router plugin API** in the `dynamo-kv-router`, `dynamo-worker-selection`, and `dynamo-admission` Rust crates. Only the Router and its hosts call these methods, but they were callable on the types the Router hands a plugin. They are now extension traits in each crate's `host` module, which plugin crates do not import. The plugin API is the two v1.7 modules, `dynamo_kv_router::plugins::worker_selection` for a policy and `dynamo_kv_router::plugins::request_classifier` for a classifier: plugin names keep their paths there, each module now also exports the names both kinds share, and the names only a routing host uses left them. A worker-selection policy factory now receives one context value, as a request classifier's factory does, the per-request value is named `WorkerSelectionRequest`, as a classifier's is named `ClassifyRequest`, and both kinds read the request facts they share through one `RequestInfo`. The table lists what changes for code written against v1.7.

| Removed | Replacement |
| :---- | :---- |
| `RouterPluginRegistry::{resolve, resolve_plugins, resolve_for_worker_type, resolve_type, resolve_request_classifier, with_default_factory, is_empty}` | The same methods on `dynamo_kv_router::plugins::host::RouterPluginRegistryHostExt` |
| `WorkerSelectionPolicy::into_hosted_picker` | The same method on `dynamo_kv_router::plugins::host::WorkerSelectionPolicyHostExt` |
| `RequestProgress::new` | None for a plugin: the Router creates the progress it hands a classifier. In a plugin's tests, `dynamo_kv_router::plugins::testing::request_progress`. A routing host calls `dynamo_admission::host::request_progress` |
| Public fields `ranges` and `total_hits` of `SharedCacheHits` | The accessors `ranges()` and `total_hits()` |
| Public fields `prefill_busy_threshold`, `prefill_busy_threshold_frac`, and `decode_busy_threshold_frac` of `BusyThresholds`, which a plugin could read on the value `ClassifyRequest::reject_thresholds()` returns or set in a struct literal | None for a plugin: on the value the Router hands it, ask `is_configured()` whether any limit is set and `has_room()` whether a rank is within the limits. A routing host builds the value and reads its limits with `dynamo_slot_tracker::host::BusyThresholdsHostExt`. The plugin API exports `BusyThresholds` from `plugins::request_classifier` only: a worker-selection policy is handed no thresholds |
| An exhaustive `match` on `RouterPluginRegistryError`, `WorkerSelectionPolicyRegistryError`, `RequestClassifierRegistryError`, `WorkerSelectionPolicyError`, `RuntimePolicyError`, or `WorkerSelectionInputTrigger` | A wildcard arm: each enum is `#[non_exhaustive]`, so that a variant can be added in a later release. `WorkerType` and `SharedCacheType` are not: a `match` on them stays exhaustive |
| The configuration error types that `WorkerSelectionPolicyRegistryError::Selection` and `RequestClassifierRegistryError::Config` carried | None. Each carries the configuration error as a boxed error: read its message with `to_string()` and the error with `source()` |
| The leading configuration argument of `WorkerSelectionPolicy::new` and `WorkerSelectionPolicy::new_with_filters` (a `KvRouterConfig` in v1.7) | None. The argument was unused; delete it from each call |
| The three arguments of a `WorkerSelectionPolicyFactory` closure (`&KvRouterConfig`, `WorkerType`, and `RoutingPartitionRef` in v1.7) | One `WorkerSelectionPolicyContext`. Read the role with `worker_type()` and the partition with `partition()`. `selection_config()` returns the `SelectionConfig` of the model the partition serves, its scoring and sampling settings, in place of the `KvRouterConfig`. Read a setting with the accessor of its name, such as `router_temperature()`, where v1.7 read the `KvRouterConfig` field |
| `WorkerSelectionContext`, the per-request value `WorkerFilter::keep`, `WorkerScorer::score`, and `WorkerPicker::pick` receive | `WorkerSelectionRequest`, with the same accessors. There is no alias for the old name |
| `request_id()`, `isl_tokens()`, `session_context()`, and `pinned_worker()` on `ClassifyRequest`, and `isl_tokens()`, `session_context()`, `pinned_worker()`, `expected_output_tokens()`, `priority_jump()`, and `strict_priority()` on the selection request | The same accessors on the `RequestInfo` that `info()` returns, as in `request.info().isl_tokens()`. `RequestInfo` is one type for both kinds of plugin, exported by `plugins::worker_selection` and `plugins::request_classifier`, so a request classifier now reads the caller's expected output length and priorities too |
| `ClassifierError`, the error type in the result of `RequestClassifier::classify` | `RequestClassifierError`, the same type renamed. There is no alias for the old name |
| `plugins::{WorkerSelectionPolicyParameters, WorkerSelectionPolicyProvider, WorkerSelectionPolicyProviderError, WorkerSelectionPolicyRegistryError}` at the root of `plugins` | The same names in `plugins::worker_selection`, where v1.7 also exported them |
| `WorkerInputs::KV_TRANSFER`, `WorkerCandidate::kv_transfer()`, and `WorkerTransferInput`, the names in v1.7, and `WorkerInputs::OCCUPANCY`, deprecated in v1.7 | `WorkerInputs::KV_COPY`, `WorkerCandidate::kv_copy()`, `WorkerCopyInput`, and `WorkerInputs::ACTIVE_REQUESTS`: the same input groups, accessor, and type renamed. There is no alias for an old name |
| `plugins::RouterPlugins` and `plugins::{DYN_ROUTER_WORKER_SELECTION_POLICY, DYN_ROUTER_PREFILL_POLICY, DYN_ROUTER_DECODE_POLICY}` | The same names in `plugins::host` |
| `plugins::worker_selection::{WorkerSelectionConfig, WorkerSelectionInstance}` and `plugins::request_classifier::RequestClassifierConfig`, the policy-file entry types | The same names in `plugins::host` |
| `plugins::request_classifier::RequestProgressUpdater` | `dynamo_admission::RequestProgressUpdater`. Only the Router updates a request's progress |

Every worker-selection plugin is affected by the `WorkerSelectionPolicy::new`, policy factory, and `WorkerSelectionContext` rows, and by the `SharedCacheHits` row if it reads those fields. A plugin of either kind that reads a limit of a `BusyThresholds` or builds one with limits is affected by the `BusyThresholds` row. A plugin of either kind that reads the request ID, input length, session, or pinned worker, and a worker-selection plugin that reads the caller's expected output length or priorities, is affected by the `RequestInfo` row. Every request classifier is affected by the `ClassifierError` row: `classify` still receives `WorkerCandidates<'_>`, and the error type in its result is renamed. It also returns its result directly instead of a future; see the synchronous `classify` entry below. A plugin of either kind that matches one of the enums in the `match` row exhaustively adds the wildcard arm. A worker-selection plugin that declares or reads the KV copy input, or declares `OCCUPANCY`, is affected by the renamed-names row. The last three rows affect code that hosts the Router, not a plugin.

The root `plugins` module now exports only the names both kinds share, such as `RouterPluginRegistry`, `WorkerInputs`, and the worker rows. Each experimental API (the dispatch gate, resident block counts, decode progress) is imported by name from `dynamo_kv_router::plugins::experimental` and has no compatibility promise.

Names that existed only on `main` after the Router crate split ([#18055](https://github.com/ai-dynamo/dynamo/pull/18055)) and were in no release are also gone. Code that tracked `main` replaces them as follows:

| Removed | Replacement |
| :---- | :---- |
| `dynamo_kv_router::plugins::prelude` | `plugins::worker_selection` for a policy and `plugins::request_classifier` for a classifier. The kernel and host names it re-exported come from each owning crate's `host` module |
| Stage and kernel names that `plugins::worker_selection` and `plugins::request_classifier` re-exported for hosts, such as `CandidateData`, `CandidatePreparer`, `RowPick`, `SelectionTrace`, `WorkerInputRows`, `WorkerInfoExt`, `RequestClassifierRuntime`, `RequestLifecycle`, `ClassificationOverrides`, and the `selection_config` helpers | The owning crate (`dynamo_worker_selection`, `dynamo_admission`, or `dynamo_scheduler`), through its `host` module where that lists the name. `HostedWorkerPicker`, `HostedSelectionRequest`, `SelectionFailure`, `SelectionTraceSpec`, and `WorkerSelectionPolicySelection` are in `plugins::host` |
| The dispatch-gate names in `plugins::request_classifier` | `plugins::experimental::dispatch_gate` |
| `plugins::worker_selection::experimental` | `plugins::experimental` (`resident_blocks`, `decode_progress`) |
| `plugins::check_role` and `plugins::PluginConfigError` | The same names in `plugins::host` |
| `request_id()` on the selection request, and `request_id()`, `isl_tokens()`, `session_context()`, and `pinned_worker()` on the experimental `DispatchHead` | The same accessors on the `RequestInfo` that `info()` returns. `DispatchHead::new` takes the same arguments as before |
| `shared_cache_hits()` on the selection request | `shared_hits()` on a worker's cache row, as in `candidate.cache()`, which a policy and a request classifier both read |
| `WorkerView`, `WorkerLoadView`, `WorkerCacheView`, and the `&dyn WorkerView` argument of `RequestClassifier::classify` | `classify` receives `WorkerCandidates<'_>`, as in v1.7. Read a row with `workers.get(row)` or `workers.iter()`, then `load()` and `cache()`; `effective_overlap_blocks` and `estimated_cached_tokens` are the two values of `accounting_cache_estimate()` |
| `WorkerSelectionContext::new` and its `with_*` methods, `WorkerSelectionPolicy::{select_rows, candidate_preparer, accepts_prepared}` | `dynamo_worker_selection::host::{WorkerSelectionRequestHostExt, WorkerSelectionPolicyHostExt}`; `WorkerSelectionContext` is now `WorkerSelectionRequest` |
| `ClassifyRequest::{with_timing, with_request_id, with_initial_policy_class, with_session_context, with_pinned_worker, with_sequence_hashes, with_busy_thresholds, lane_key, into_queue_inputs}`, `ClassifyRequest::for_test` | `dynamo_admission::host::ClassifyRequestHostExt`. In a plugin's tests, `dynamo_kv_router::plugins::testing::classify_request` |
| Public fields of `WorkerLoadInput` and `WorkerCopyInput` | The accessor with the field's name (`is_available()` for `available`). A host builds rows with `dynamo_worker_selection::host::{worker_load_input, worker_copy_input}` |
| Public fields of `SelectionConfig` | The accessor with the field's name, as in `context.selection_config().router_temperature()`. A host sets a value with a `with_*` builder of `dynamo_worker_selection::host::SelectionConfigHostExt`, as in `SelectionConfig::default().with_router_temperature(0.7)` |

  > **Migrate:** Delete the first argument of `WorkerSelectionPolicy::new` and `new_with_filters`, change each policy factory closure from three arguments to one `context` and read `context.worker_type()`, `context.partition()`, and `context.selection_config()`, read each setting of the `SelectionConfig` through the accessor of its name, rename `WorkerSelectionContext` to `WorkerSelectionRequest`, read the request ID, input length, session, pinned worker, expected output length, and priorities through `request.info()`, rename `ClassifierError` to `RequestClassifierError`, read `SharedCacheHits` through `ranges()` and `total_hits()`, replace a comparison against a `BusyThresholds` limit with `has_room()`, add a wildcard arm to a `match` on an enum in the `match` row, and replace `KV_TRANSFER`, `kv_transfer()`, `WorkerTransferInput`, and `OCCUPANCY` with `KV_COPY`, `kv_copy()`, `WorkerCopyInput`, and `ACTIVE_REQUESTS`. A plugin's imports from `plugins::worker_selection` and `plugins::request_classifier` do not change. Code that hosts the Router imports the `host` trait named in the table, and `RouterPlugins` and the policy-file entry types from `plugins::host`. In tests, describe the request and workers with `plugins::testing::SelectionCase`. See [Custom Worker Selection](../../../developer-guide/knowledge-base/modular-components/router/custom-routing-api-reference.md#public-plugin-api-and-compatibility).

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **DGDR v1beta2 is available without a feature gate.** The operator installs and serves the Request, Run, and Candidate APIs and starts their controllers by default. The API is not feature complete. Existing v1beta1 Requests keep their behavior and storage version. See the [DGDR API reference](../../kubernetes-api/dynamo-graph-deployment-request.mdx).

  > **Migrate:** Remove `--dgdr-v1beta2-enabled` from custom operator or CRD-installer commands. Ordinary Helm upgrades update the commands automatically. Installations with `dynamo-operator.upgradeCRD=false`, including namespace-restricted operators, need matching CRDs installed by an administrator before upgrading the operator. Remove `dynamo-operator.dgdrV1Beta2.enabled` and `dynamo-operator.dgdrV1Beta2.plannerLiveRetune` from Helm overrides. On upgrade, every Planner ServiceAccount receives the namespace-scoped [DGDR and Lease permissions](../../../kubernetes/auto-deployment/planner-live-retune.md#rbac), even when both values were `false`. Live retune still requires `retune.executor: dgdr` in the Planner configuration.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **Deprecated the separate AIS perf model inputs** in favor of one input per component: `--ais-perf-model VALUE` or `DYN_AIS_PERF_MODEL` on a command line, and `ais_perf_model` in a configuration. The value is one perf model config or a list of configs with one `worker_type` each; on a command line it is a path to a YAML or JSON file, or inline JSON. The old inputs still work, print one warning, and are scheduled for removal in v1.9.0. An old input together with the new one is an error.

| Old | New |
| :---- | :---- |
| Frontend and routers: `--ais-perf-config` and `DYN_AIS_PERF_CONFIG`; `--ais-backend`, `--ais-system`, `--ais-model-path`, `--ais-backend-version`, `--ais-tp-size`, `--ais-moe-tp-size`, `--ais-moe-ep-size`, `--ais-attention-dp-size`, and `--ais-nextn`, with their `DYN_AIS_*` variables and `--aic-*` spellings | `--ais-perf-model VALUE` or `DYN_AIS_PERF_MODEL` |
| The same inputs on `dynamo.squeeze_evolve` | `ais_perf_model` in each `--tiers` entry. A typed `--ais-perf-model` is an error there, and `DYN_AIS_PERF_MODEL` is ignored |
| Mocker: `--ais-perf-model` without a value (also spelled `--aic-perf-model`) and `--ais-perf-config`; `--ais-backend`, `--ais-system`, `--ais-backend-version`, `--ais-tp-size`, `--ais-moe-tp-size`, `--ais-moe-ep-size`, and `--ais-attention-dp-size`, with their `--aic-*` spellings | `--ais-perf-model VALUE` or `DYN_AIS_PERF_MODEL` |
| Planner, and `planner_config=` of the Python replay API: the `roles` and `dataset_profiles` keys of `ais_perf_model` | `ais_perf_model` with one perf model config or a list of configs |
| Python replay API: `ais_perf_config=` | `router_ais_perf_model=` |
| Simulation config: `router.prefill_load_model.type: ais` written without `router.ais_perf_model` | `router.ais_perf_model: {use: engine}` or a perf model config |

Several config keys are not named like the flag they replace. The `--aic-*` spelling of a flag has the same key. The mocker has no variables for these flags.

| Old flag | Variable (frontend and routers) | Config key |
| :---- | :---- | :---- |
| `--ais-backend` | `DYN_AIS_BACKEND` | `backend` |
| `--ais-system` | `DYN_AIS_SYSTEM` | `system` |
| `--ais-model-path` (frontend and routers) | `DYN_AIS_MODEL_PATH` | `model` |
| `--ais-backend-version` | `DYN_AIS_BACKEND_VERSION` | `backend_version` |
| `--ais-tp-size` | `DYN_AIS_TP_SIZE` | `tp` |
| `--ais-moe-tp-size` | `DYN_AIS_MOE_TP_SIZE` | `moe_tp_size` |
| `--ais-moe-ep-size` | `DYN_AIS_MOE_EP_SIZE` | `moe_ep_size` |
| `--ais-attention-dp-size` | `DYN_AIS_ATTENTION_DP_SIZE` | `attention_dp` |
| `--ais-nextn` (deprecated on the frontend and routers) | `DYN_AIS_NEXTN` | `nextn` |
| `--ais-perf-config` | `DYN_AIS_PERF_CONFIG` | The whole config; its keys stay as they are. Relative paths inside a config file now start at the folder of that file; the old input started them at the working directory |

The old inputs filled in values that the new input does not:

| Component | Filled in by the old inputs | Write with the new input |
| :---- | :---- | :---- |
| Frontend and routers | The flat flags set `worker_type: aggregated` | `worker_type` in the config, or `--router-prefill-load-worker-type` (`DYN_ROUTER_PREFILL_LOAD_WORKER_TYPE`) |
| Mocker | `--ais-perf-model` without a value took `model` from `--model-path`, `backend` from `--engine-type`, and `system` as `h200_sxm` | `model`, `backend`, and `system` in the config |

With one config that has no `worker_type` and without `--router-prefill-load-worker-type`, the frontend or a router stops when it reads its arguments, for example with `ais_perf_model: the config has no worker_type; write worker_type or set --router-prefill-load-worker-type`. The mocker still takes `worker_type` from its own mode when the config does not write one, and `--ais-nextn` still sets `nextn` there.

  > **Migrate:** Write the values of the old inputs into one perf model config per worker type, under the config keys of the table above. Add the values that the old inputs filled in, and pass the config through the new input of the component. A key copied from a flag name, such as `tp_size` or `model_path`, is an error. For the other keys of a config, see [Unified perf-model input](https://github.com/ai-dynamo/aisimulate/blob/main/docs/perf-model/configuration.md#unified-perf-model-input) in the AISimulate documentation.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **The mocker reads a profiler results directory through the AIS perf model.** With `--planner-profile-data DIRECTORY` the mocker now tunes an AISimulate `fpm_regression` model with the measured points when it starts, as the Planner reads the same directory, instead of building lookup tables from a linear fit. Prefill time is no longer a straight line in the total of new tokens, decode time for contexts below the profiled range is lower, and a mocker without `--num-gpu-blocks-override` takes its KV capacity from `max_kv_tokens` of the decode data instead of 16,384 blocks. A phase with fewer than five measured points is an error. A mocker-format `.npz` file is read as before. See [Profiler results directory](../../components/mocker-cli-reference.mdx#profiler-results-directory).

<span className="dynref-badge dynref-badge--red">Removed</span> **The lookup-table output of `python -m dynamo.mocker.utils.planner_profiler_perf_data_converter`.** The command took `--profile_results_dir`, `--resolution` and `--output_dir` and wrote `perf_data.npz`. It now takes `PROFILE_RESULTS_DIR OUTPUT_DIR --model MODEL` and writes an AIS perf model for `--ais-perf-model`.

<span className="dynref-badge dynref-badge--red">Removed</span> **Removed KVBM (KV Block Manager)**, deprecated since v1.5.0. The `kvbm` Python package, the `kvbm-common`, `kvbm-config`, `kvbm-consolidator`, `kvbm-engine`, `kvbm-kernels`, `kvbm-logical`, and `kvbm-physical` Rust crates, and the `dynamo_llm::block_manager` module are gone, together with the `dynamo-llm` Cargo features `block-manager`, `block-manager-bench`, `cuda`, `nccl`, `testing-cuda`, `testing-etcd`, and `testing-full`, and the `dynamo_llm::tokens` and `dynamo_llm::common::dtype` modules that only the block manager used. The `dynamo-runtime` constants under `config::environment_names::kvbm` and `metrics::prometheus_names::kvbm`, the Python `dynamo.prometheus_names.kvbm` class, and the Python `DistributedRuntime.to_capsule()` method are removed with them. A vLLM worker whose `--kv-transfer-config` names `DynamoConnector`, directly or inside `PdConnector`, now fails at startup with an error naming the removal, as does `--connector kvbm`. The `DYN_KVBM_*` environment variables (including `DYN_KVBM_DISK_CACHE_DIR`, `DYN_KVBM_DISABLE_WRITE_COMBINED`, and `DYN_KVBM_NIXL_BACKEND_*`, which `dynamo-memory` read), the KVBM metrics endpoint and Grafana dashboard, the Qwen3-32B `agg-kvbm` recipe, and the KVBM Configuration reference page are removed. The vLLM KVBM launch scripts and deployment examples were removed in v1.7.0 ([#18379](https://github.com/ai-dynamo/dynamo/pull/18379)). For v1.7.0 and earlier, see the documentation for that release.

  > **Migrate:** Remove `DynamoConnector` from `--kv-transfer-config` and drop the `DYN_KVBM_*` variables. Use the engine's native KV offloading, LMCache, or FlexKV for host and disk tiering; `PdConnector` still pairs LMCache or FlexKV with `NixlConnector` on prefill workers. Rust code that needs token blocks and sequence hashes uses the `dynamo-tokens` crate.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **A response plane mismatch no longer fails requests** ([#17885](https://github.com/ai-dynamo/dynamo/pull/17885)). During a rolling update that changes the response plane, frontends and workers briefly disagree. A worker now serves such a request on its frontend's plane and logs a warning. Previously it failed the request with `response plane mismatch`, and the frontend quarantined the worker. Frontends and workers should still use the same `--response-plane`.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Metrics log targets follow the move into `dynamo-metrics`.** The metrics registry and the typed-family builder moved out of the `dynamo-runtime` crate, and the frontend request metrics out of the `dynamo-llm` crate, into `dynamo-metrics`, so their log lines, including the per-request `request received` and `request completed` lines, report a `dynamo_metrics` target.

| Log target before | Log target now |
| :---- | :---- |
| `dynamo_runtime::metrics`, for a metric that fails to register, a failing update or exposition callback, and a skipped conflicting metric family | `dynamo_metrics` |
| `dynamo_runtime::metrics::prom_typed`, for a typed engine sample that is dropped | `dynamo_metrics::prom_typed` |
| `dynamo_llm::http::service::metrics`, for request received and completed lines, histogram bucket configuration, and the metrics prefix | `dynamo_metrics::request` |

  > **Migrate:** A `DYN_LOG` filter scoped to `dynamo_runtime`, `dynamo_runtime::metrics`, `dynamo_llm`, or `dynamo_llm::http::service::metrics` must also name `dynamo_metrics`, for example `dynamo_metrics=<level>`. There is no runtime alias, so the old directive no longer selects these lines. The OTLP exporter and the transport instruments stay under `dynamo_runtime::metrics`.

  > **Migrate (Rust):** The request error classifiers (`request_was_rejected`, `request_was_unavailable`, `request_was_cancelled`, `request_was_timed_out`, `request_deadline_exceeded`, `queue_deadline_error`) and `REQUEST_DEADLINE_EXCEEDED_MESSAGE` moved to the root of `dynamo-error`. A crate that imported them from `dynamo_llm::http::service::metrics`, `dynamo_http_server::metrics`, or `dynamo_metrics::request` adds `dynamo-error` to its `Cargo.toml` and imports them from `dynamo_error`, for example `dynamo_error::request_was_rejected`. None of those crates re-exports them.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Model card modules moved into `dynamo-model-card`; Rust imports and log targets follow.** The model deployment card, the local model, the hub loader, and the configuration they carry moved out of the `dynamo-llm` crate into `dynamo-model-card`, so their log lines report a `dynamo_model_card` target and Rust code imports them from the new crate.

| Log target before | Log target now |
| :---- | :---- |
| `dynamo_llm::model_card`, `dynamo_llm::local_model`, `dynamo_llm::local_model::runtime_config`, `dynamo_llm::hub`, `dynamo_llm::frontend_config` | the same module under `dynamo_model_card`, for example `dynamo_model_card::hub` |
| `dynamo_llm::common::checked_file` | `dynamo_model_card::checked_file` |
| `dynamo_llm::preprocessor::media::loader`, for the invalid `DYN_MM_ALLOW_REMOTE_URLS` error | `dynamo_model_card::media_config` |

  > **Migrate:** A `DYN_LOG` filter scoped to `dynamo_llm` or to one of the modules in the table must also name `dynamo_model_card` or the new target, for example `dynamo_model_card=<level>`. There is no runtime alias, so the old directive no longer selects these lines.

  > **Migrate (Rust):** A crate that imported `dynamo_llm::model_card`, `dynamo_llm::local_model` or another module in the table adds `dynamo-model-card` to its `Cargo.toml` and imports the same path under `dynamo_model_card`, for example `dynamo_model_card::model_card::ModelDeploymentCard` and `dynamo_model_card::local_model::LocalModel`. `dynamo-llm` does not re-export them.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Frontend protocols moved into `dynamo-frontend-protocols`; Rust imports and log targets follow.** The OpenAI, Anthropic, tensor, and internal request and response types, with their stream aggregators and parsers, moved out of the `dynamo-llm` crate into `dynamo-frontend-protocols`, so their log lines report a `dynamo_frontend_protocols` target and Rust code imports them from the new crate.

| Log target before | Log target now |
| :---- | :---- |
| `dynamo_llm::protocols` and the modules below it, for example `dynamo_llm::protocols::openai::chat_completions::aggregator` | the same path under `dynamo_frontend_protocols` without the `protocols` segment, for example `dynamo_frontend_protocols::openai::chat_completions::aggregator` |
| `dynamo_llm::protocols::common::timing` | `dynamo_frontend_protocols::request_state::tracker` |
| `dynamo_llm::protocols::common::preprocessor` | `dynamo_frontend_protocols::request_state::migration` |
| `dynamo_llm::types` | `dynamo_frontend_protocols::types` |

  > **Migrate:** A `DYN_LOG` filter scoped to `dynamo_llm` or to `dynamo_llm::protocols` must also name `dynamo_frontend_protocols` or the new target, for example `dynamo_frontend_protocols=<level>`. There is no runtime alias, so the old directive no longer selects these lines.

  > **Migrate (Rust):** A crate that imported `dynamo_llm::protocols::...` or `dynamo_llm::types::...` adds `dynamo-frontend-protocols` to its `Cargo.toml` and imports `dynamo_frontend_protocols::...` or `dynamo_frontend_protocols::types::...`. The `PreprocessedRequest`, `BackendOutput` and `PreprocessedEmbeddingRequest` that `dynamo_llm::preprocessor` re-exported are under `dynamo_frontend_protocols::worker`, for example `dynamo_frontend_protocols::worker::llm_backend::{PreprocessedRequest, BackendOutput}`. `dynamo-llm` does not re-export any of them.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Telemetry and tracing modules moved into `dynamo-telemetry`; Rust imports and log targets follow.** Request tracing, forward-pass metrics tracing, stream recorders, response logprob analysis, and the shared JSONL and bus helpers moved out of the `dynamo-llm` crate into `dynamo-telemetry`, so their module-path log lines report a `dynamo_telemetry` target and Rust code imports them from the new crate.

| Log target before | Log target now |
| :---- | :---- |
| `dynamo_llm::telemetry::bus`, `dynamo_llm::telemetry::jsonl_gz` | `dynamo_telemetry::bus`, `dynamo_telemetry::jsonl_gz` |
| `dynamo_llm::request_trace` and its submodules (`agent_context`, `config`, `integration`, `otel_sink`, `payload_stream`, `record`, `sink`, `tool_relay`), except events with an explicit `dynamo_llm::request_trace` or `dynamo.request_trace.otel.serde` target | `dynamo_telemetry::request_trace` and the same submodule |
| `dynamo_llm::fpm_trace` and its submodules (`config`, `sink`) | `dynamo_telemetry::fpm_trace` and the same submodule |
| `dynamo_llm::recorder` | `dynamo_telemetry::recorder` |

  > **Migrate:** A `DYN_LOG` filter scoped to `dynamo_llm` or to one of the modules in the table must also name `dynamo_telemetry` or the new target, for example `dynamo_telemetry=<level>`. There is no runtime alias, so the old directive no longer selects these lines.

  > **Migrate (Rust):** A crate that imported `dynamo_llm::request_trace`, `dynamo_llm::fpm_trace`, `dynamo_llm::recorder`, `dynamo_llm::perf`, or `dynamo_llm::telemetry` adds `dynamo-telemetry` to its `Cargo.toml` and imports the same path under `dynamo_telemetry` (the old `telemetry` module is the crate root, for example `dynamo_telemetry::bus::TelemetryBus` and `dynamo_telemetry::request_trace::RequestTraceRecord`). `dynamo-llm` does not re-export them.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Preprocessor and detokenizer moved into `dynamo-preprocessor`; Rust imports and log targets follow.** The OpenAI preprocessor (`OpenAIPreprocessor`, prompt formatting, tool choice, structural tags, media decoding, multimodal routing, speculative prefill) and the detokenizer (`backend`) moved out of the `dynamo-llm` crate into `dynamo-preprocessor`, so their module-path log lines report a `dynamo_preprocessor` target and Rust code imports them from the new crate.

| Log target before | Log target now |
| :---- | :---- |
| `dynamo_llm::preprocessor` and its submodules (`media::*`, `mm_routing::*`, `prompt`, `speculative_prefill`, `structural_tag`, `tool_choice`), except events with an explicit `mm_routing` or `dynamo_unified` target | `dynamo_preprocessor` and the same submodule without the `preprocessor` segment, for example `dynamo_preprocessor::media::loader` |
| `dynamo_llm::backend` | `dynamo_preprocessor::backend` |

  > **Migrate:** A `DYN_LOG` filter scoped to `dynamo_llm`, `dynamo_llm::preprocessor`, or `dynamo_llm::backend` must also name `dynamo_preprocessor` or the new target, for example `dynamo_preprocessor=<level>`. There is no runtime alias, so the old directive no longer selects these lines.

  > **Migrate (Rust):** A crate that imported `dynamo_llm::preprocessor::...` or `dynamo_llm::backend::...` adds `dynamo-preprocessor` to its `Cargo.toml` and imports `dynamo_preprocessor::...` or `dynamo_preprocessor::backend::...`, for example `dynamo_preprocessor::OpenAIPreprocessor` and `dynamo_preprocessor::backend::Backend`. `dynamo-llm` does not re-export them.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Router state-sync modules moved into `dynamo-state-sync`; Rust imports and log targets follow.** KV index ingest and recovery, the remote indexer, active-sequence replica sync, worker load monitoring, KV event-source membership, and the runtime-config watch moved out of `dynamo-llm` into `dynamo-state-sync` (and the scheduler-load publisher moved to `dynamo_router_host::scheduler_load`), so their module-path log lines report a `dynamo_state_sync` (or `dynamo_router_host::scheduler_load`) target and Rust code imports them from the new crate.

| Log target before | Log target now |
| :---- | :---- |
| `dynamo_llm::kv_router::indexer` and its submodules (`embedding_cache`, `ingress`, `remote`, `runtime_metrics`, `recovery::*`) | `dynamo_state_sync::indexer` and the same submodule |
| `dynamo_llm::kv_router::sequence` and `dynamo_llm::kv_router::sequence::direct_zmq` | `dynamo_state_sync::sequence` and `dynamo_state_sync::sequence::direct_zmq`, and `dynamo_router_host::scheduler_load` for the scheduler-load publisher |
| `dynamo_llm::kv_router::{metrics_subscriber, routing_load}`, `dynamo_llm::discovery::worker_monitor` | `dynamo_state_sync::load::{metrics_subscriber, routing_load, worker_monitor}` |
| `dynamo_llm::discovery::kv_source_watch` | `dynamo_state_sync::membership::kv_source_watch` |
| `dynamo_llm::discovery::runtime_configs` | `dynamo_state_sync::runtime_configs` |
| `dynamo_llm::{direct_zmq_fan_in, direct_zmq_sub_pool}` | `dynamo_state_sync::{direct_zmq_fan_in, direct_zmq_sub_pool}` |

  > **Migrate:** A `DYN_LOG` filter scoped to `dynamo_llm`, `dynamo_llm::kv_router`, `dynamo_llm::discovery`, or one of the modules in the table must also name `dynamo_state_sync` or the new target, for example `dynamo_state_sync=<level>`. There is no runtime alias, so the old directive no longer selects these lines.

  > **Migrate (Rust):** A crate that imported these items from `dynamo_llm::kv_router` or `dynamo_llm::discovery` adds `dynamo-state-sync` to its `Cargo.toml` and imports them from `dynamo_state_sync`: `indexer` (`Indexer`, `MULTIMODAL_EMBEDDING_CACHE_SUBJECT`, `MultimodalEmbeddingCacheEvent`, `MultimodalEmbeddingCacheUpdate`), `sequence` (`ACTIVE_SEQUENCES_SUBJECT`), `load` (`active_load`, `ActiveLoad`, `KV_METRICS_SUBJECT`, `RouterLoadSource`, `RoutingLoadContext`, `SchedulerLoadSender`, `KvWorkerMonitor`, `LoadThresholdHandle`, `WorkerLoadState`), `membership` (`kv_source_membership`, `kv_state_agent`, `KvSourceMembershipWatch`, and the `kv_source_membership` re-exports), `runtime_configs` (`RuntimeConfigWatch`, `runtime_config_watch`), and `metrics` (`WORKER_LOAD_METRICS`, `WorkerLoadMetrics`, `RemoteIndexerMetrics`). `SCHEDULER_LOAD_SUBJECT` moved to `dynamo_state_sync::load::SCHEDULER_LOAD_SUBJECT`. `dynamo_llm::kv_router::publisher::KvStateIngressProtocol` is `dynamo_state_sync::membership::kv_state_agent::KvStateIngressProtocol`. `MultimodalEmbeddingCacheEvent` and `MultimodalEmbeddingCacheUpdate` were exported from `dynamo_llm::kv_router::publisher`, and `WORKER_LOAD_METRICS`, `WorkerLoadMetrics`, and `RemoteIndexerMetrics` from `dynamo_llm::kv_router::metrics`. `dynamo-llm` does not re-export `dynamo-state-sync`.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Router request-path modules moved into `dynamo-router-host`; Rust imports and log targets follow.** `KvRouter`, `RoutingHost`, the prefill and encode hops, per-role routing resolution, session affinity, request migration, and LoRA routing policies moved out of `dynamo-llm` into `dynamo-router-host` (the worker-side KV event publisher moved to `dynamo-backend-common` and the HiCache shared-cache client to `dynamo-discovery`; see their entries below), so their module-path log lines report a `dynamo_router_host` target and Rust code imports them from the new crate.

| Log target before | Log target now |
| :---- | :---- |
| `dynamo_llm::kv_router` and its request-path submodules (`embedded`, `encoder_router`, `plugins`, `prefill_router::*`, `request_lease`, `role_routing`, `routing_host`, `routing_host::*`) | `dynamo_router_host` and the same submodule without the `kv_router` segment, for example `dynamo_router_host::routing_host::kv` |
| `dynamo_llm::scheduler_load` | `dynamo_router_host::scheduler_load` |
| `dynamo_llm::migration` and its submodules (`realtime`, `realtime::journal`), except events with an explicit `request_span` target | `dynamo_router_host::migration` and the same submodule |
| `dynamo_llm::session_affinity::replica_sync` | `dynamo_router_host::session_affinity::replica_sync` |

  > **Migrate:** A `DYN_LOG` filter scoped to `dynamo_llm`, `dynamo_llm::kv_router`, `dynamo_llm::migration`, `dynamo_llm::scheduler_load`, or `dynamo_llm::session_affinity` must also name `dynamo_router_host` or the new target, for example `dynamo_router_host=debug,dynamo_discovery::shared_cache=debug,dynamo_backend_common::kv_publisher=debug` (the first selects the request path and `[ROUTING]` lines; the others cover the shared-cache client and the KV event publisher). There is no runtime alias, so the old directive no longer selects the moved lines.

  > **Migrate (Rust):** A crate that imported `dynamo_llm::kv_router` (other than `publisher` and `shared_cache`), `dynamo_llm::session_affinity`, `dynamo_llm::migration`, or `dynamo_llm::lora_routing` adds `dynamo-router-host` to its `Cargo.toml` and imports from `dynamo_router_host`: the old `kv_router` module is the crate root (`KvRouter`, `ManagedKvRouter`, `RoutingHost`, `RoutingHostBuilder`, `PrefillRouter`, `EncoderRouter`, `plugins::*`, `prefill_router::*`, `metrics::*`, `role_routing::*`, `worker_set_target::*`), and `session_affinity`, `migration`, and `lora_routing` are submodules under the same names. `dynamo_llm::kv_router::WORKER_KV_INDEXER_BUFFER_SIZE` moved to `dynamo_backend_common::kv_publisher::WORKER_KV_INDEXER_BUFFER_SIZE`. `dynamo-llm` does not re-export `dynamo-router-host`.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Model catalog and routed-pipeline modules moved into `dynamo-discovery`; Rust imports and log targets follow.** `ModelWatcher`, `ModelManager`, `Model`, `WorkerSet`, the routed-pipeline builder (`PreprocessedRouting`, `build_preprocessed_routing`, `ChatEngineFactoryCallback`, `PrefillRoutedEngine`), the HiCache shared-cache client (`shared_cache`), the frontend LoRA allocation gauges and load-estimator subscription (`lora`), the Mistral input policy (`chat_input`), and the in-process echo/streaming engines (`engines`) moved out of `dynamo-llm` into `dynamo-discovery`, so their module-path log lines report a `dynamo_discovery` target and Rust code imports them from the new crate.

| Log target before | Log target now |
| :---- | :---- |
| `dynamo_llm::discovery::{allocator, controller, endpoint_card, model, model_manager, watcher}`, except `watcher` events with an explicit `mm_routing` target | `dynamo_discovery::{allocator, controller, endpoint_card, model, model_manager, watcher}` |
| `dynamo_llm::lora::subscription` | `dynamo_discovery::lora::subscription` |
| `dynamo_llm::kv_router::shared_cache` | `dynamo_discovery::shared_cache` |
| `dynamo_llm::chat_input` | `dynamo_discovery::chat_input` |

  > **Migrate:** A `DYN_LOG` filter scoped to `dynamo_llm`, `dynamo_llm::discovery`, `dynamo_llm::kv_router`, or `dynamo_llm::lora` must also name `dynamo_discovery` or the new target, for example `dynamo_discovery=debug` or `dynamo_discovery::shared_cache=debug` (the KV event publisher logs under `dynamo_backend_common::kv_publisher`; see below). There is no runtime alias, so the old directive no longer selects the moved lines.

  > **Migrate (Rust):** A crate that imported `dynamo_llm::discovery`, `dynamo_llm::engines`, `dynamo_llm::kv_router::shared_cache`, `dynamo_llm::entrypoint::{PreprocessedRouting, build_preprocessed_routing, ChatEngineFactoryCallback, PrefillRoutedEngine}`, or `dynamo_llm::lora::{LoadEstimatorSubscription, controller_metrics}` adds `dynamo-discovery` to its `Cargo.toml` and imports from `dynamo_discovery` (the old `discovery` module is the crate root; `engines`, `shared_cache`, `lora`, and `chat_input` are submodules). The frontend LoRA allocation gauges (`LORA_*_GAUGE`) and `register_lora_allocation_metrics` moved from `dynamo_llm::http::service::metrics` to `dynamo_discovery::lora`. `ModelManager::prefill_worker_info` replaces `get_disaggregated_endpoint`, `get_data_parallel_size`, `worker_supports_runtime_capability`, and `get_kv_transfer_routing_constraints`: it returns the selected prefill worker's bootstrap endpoint, `data_parallel_size`, cancel-anytime capability, and KV transfer constraints from one read of the runtime configs. `dynamo_llm::scheduler_load::SCHEDULER_LOAD_SUBJECT` moved to `dynamo_state_sync::load::SCHEDULER_LOAD_SUBJECT`, and the retry helpers moved to `dynamo_runtime::utils::retry`. `dynamo-llm` does not re-export `dynamo-discovery`.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Pool Relay moved into `dynamo-pool-relay`; Rust imports, `ckf-diagnostics` feature, and log targets follow.** The Pool Relay (`PoolRelay`, endpoint-local CKF pool actors, discovery projection, pool identity and topology, worker/scheduler/frontend serving-load aggregation, Global Discovery pool registration, and the `dynamo.kvrelay.v1` gRPC protocol) moved out of `dynamo-llm` into `dynamo-pool-relay`, so its module-path log lines report a `dynamo_pool_relay` target and Rust code imports it from the new crate.

| Log target before | Log target now |
| :---- | :---- |
| `dynamo_llm::pool_relay` and its submodules (`actor`, `discovery`, `host`, `load`, `membership_watch`, `pool_registry`, `publication::hub`, `routing_pool`, `serving_load`, `serving_load::{frontend, roster}`, `topology`, `wan::grpc::{global_view, server, service}`) | `dynamo_pool_relay` and the same submodule without the `pool_relay` segment, for example `dynamo_pool_relay::host` |

  > **Migrate:** A `DYN_LOG` filter scoped to `dynamo_llm` or `dynamo_llm::pool_relay` must also name `dynamo_pool_relay` or the new target, for example `dynamo_pool_relay=debug`. There is no runtime alias, so the old directive no longer selects the moved lines.

  > **Migrate (Rust):** A crate that imported `dynamo_llm::pool_relay` adds `dynamo-pool-relay` to its `Cargo.toml` and imports from `dynamo_pool_relay` (for example `dynamo_pool_relay::PoolRelay` and `dynamo_pool_relay::wan::grpc::protocol`). The optional `ckf-diagnostics` Cargo feature moved from `dynamo-llm` to `dynamo-pool-relay` (the Python bindings continue to expose `ckf-diagnostics` and forward it to `dynamo-pool-relay`). The shared serving-readiness evaluator moved to `dynamo_model_card::readiness`, and `FRONTEND_LOAD_TOPIC` / `FRONTEND_LOAD_PUBLISH_INTERVAL` moved to `dynamo_state_sync::load`. `dynamo-llm` neither depends on nor re-exports `dynamo-pool-relay`.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Worker-side admission, first-token, and KV publisher modules moved into `dynamo-backend-common`; Rust imports and log targets follow.** The per-worker admission gate (`admission_gate`), first-token notification (`first_token`), and KV event publisher (`kv_router::publisher`) moved out of `dynamo-llm` into `dynamo-backend-common` (under `kv_publisher` for the KV event publisher), so their module-path log lines report `dynamo_backend_common` targets and Rust code imports them from `dynamo-backend-common`.

| Log target before | Log target now |
| :---- | :---- |
| `dynamo_llm::{admission_gate, first_token}` | `dynamo_backend_common::{admission_gate, first_token}` |
| `dynamo_llm::kv_router::publisher` and its submodules (apart from `state_agent`, `state_agent_host`, and `attachment_owner`) | `dynamo_backend_common::kv_publisher` and the same submodule |
| `dynamo_llm::kv_router::indexer::recovery::worker_query_endpoint` (and `dynamo_state_sync::indexer::recovery::worker_query_endpoint`) | `dynamo_backend_common::kv_publisher::worker_query_endpoint` |

  > **Migrate:** A `DYN_LOG` filter scoped to `dynamo_llm`, `dynamo_llm::kv_router`, or one of the modules in the table must also name `dynamo_backend_common` or the new target, for example `dynamo_backend_common::kv_publisher=<level>`. There is no runtime alias, so the old directive no longer selects these lines.

  > **Migrate (Rust):** A crate that imported `dynamo_llm::{admission_gate, first_token}`, `dynamo_llm::kv_router::publisher` (apart from the KV state agent), `dynamo_llm::kv_router::WORKER_KV_INDEXER_BUFFER_SIZE`, or the worker query endpoint items (`KvStateAgentStatusCell`, `start_worker_kv_query_endpoint`, `start_worker_kv_query_endpoint_with_status` from `dynamo_llm::kv_router::indexer` / `dynamo_state_sync::indexer`) adds `dynamo-backend-common` to its `Cargo.toml` and imports them from `dynamo_backend_common::{admission_gate, first_token, kv_publisher}` (`fpm_publisher` moved to `dynamo-fpm`; see below). `dynamo-llm` and `dynamo-state-sync` do not re-export them.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **The KV state agent moved into `dynamo-kv-state-agent`; Rust imports and log targets follow.** The out-of-process KV state agent (`state_agent`), standalone host (`state_agent_host`), and worker-side attachment intent owner (`attachment_owner`) moved out of `dynamo-llm`'s `kv_router::publisher` into `dynamo-kv-state-agent`, so their module-path log lines report `dynamo_kv_state_agent` targets and Rust code imports them from the new crate.

| Log target before | Log target now |
| :---- | :---- |
| `dynamo_llm::kv_router::publisher::{state_agent, state_agent_host, attachment_owner}` | `dynamo_kv_state_agent::{state_agent, state_agent_host, attachment_owner}` |

  > **Migrate:** A `DYN_LOG` filter scoped to `dynamo_llm`, `dynamo_llm::kv_router`, or `dynamo_llm::kv_router::publisher` must also name `dynamo_kv_state_agent`, for example `dynamo_kv_state_agent=<level>`. There is no runtime alias, so the old directive no longer selects these lines.

  > **Migrate (Rust):** A crate that imported `KvStateAgent`, `KvStateAgentHost`, `KvStateAttachmentOwner`, `KvStateAttachmentDescriptor`, the `KvStateAgent*` configuration types, `resolve_stable_dp_slot_id`, or the `DEFAULT_KV_STATE_AGENT_*` constants from `dynamo_llm::kv_router::publisher` adds `dynamo-kv-state-agent` to its `Cargo.toml` and imports them from the `dynamo_kv_state_agent` crate root. Import `KvStateIngressProtocol` from `dynamo_state_sync::membership::kv_state_agent::KvStateIngressProtocol`.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **The mocker runtime adapter, `/generate` format contract, and compatibility re-exports moved out of `dynamo-llm`.** The runtime mocker adapter (`mocker`) moved to `dynamo-mocker-engine` (`lib/mocker/engine`), the `/generate` format contract (`generate_format`) moved to `dynamo-generate-format` (`lib/frontend/generate-format`), and the remaining compatibility re-exports (`namespace`, `lora`, `tokenizers`, `file_json_field`/`log_json_err`, `worker_type`) and unused `common::versioned::Versioned` trait were removed from `dynamo-llm`.

| Before (`dynamo_llm`) | Now |
| :---- | :---- |
| `dynamo_llm::fpm_publisher` (Rust path and `DYN_LOG` target) | `dynamo_fpm` |
| `dynamo_llm::mocker` (Rust path and `DYN_LOG` target) | `dynamo_mocker_engine` |
| `dynamo_llm::generate_format` | `dynamo_generate_format` |
| `dynamo_llm::namespace` | `dynamo_runtime::namespace` |
| `dynamo_llm::lora` | `dynamo_lora` |
| `dynamo_llm::tokenizers`, `dynamo_llm::{file_json_field, log_json_err}` | `dynamo_tokenizers` |
| `dynamo_llm::worker_type` | `dynamo_router_protocol::worker_type` |
| `dynamo_llm::common::versioned::Versioned` | Removed (unused; `ModelDeploymentCard` implements `dynamo_runtime::storage::kv::Versioned`) |

  > **Migrate:** Update `DYN_LOG` filters from `dynamo_llm::mocker=<level>` to `dynamo_mocker_engine=<level>`, and import moved Rust items directly from their owner crates above. `dynamo-llm` does not re-export them.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Selecting `velo` while TLS is configured uses the tcp response plane** ([#17885](https://github.com/ai-dynamo/dynamo/pull/17885)). Velo has no TLS. A process that selects `velo` while any `DYN_TCP_TLS_*` path is set or `DYN_TCP_TLS_INSECURE` is true now runs on tcp and logs one warning, instead of refusing to start.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Frontend HTTP server log targets follow the move into `dynamo-http-server`.** The frontend's listener, service stages, scrape route, and connection monitor moved out of the `dynamo-llm` crate into `dynamo-http-server`, so their log lines report a `dynamo_http_server` target. The request metrics moved into `dynamo-metrics`; see the entry on metrics log targets.

| Log target before | Log target now |
| :---- | :---- |
| `dynamo_llm::http::service::service_v2`, for listener startup, bind failure, shutdown, and the drain timeout | `dynamo_http_server::server` |
| `dynamo_llm::http::service::service_v2`, for the draining and stopping stage changes | `dynamo_http_server::lifecycle` |
| `dynamo_llm::http::service::server`, for accept and TLS handshake failures | `dynamo_http_server::server` |
| `dynamo_llm::http::service::metrics`, for scrape failures | `dynamo_http_server::scrape` |
| `dynamo_llm::http::service::disconnect`, for the connection monitor | `dynamo_http_server::disconnect` |

  > **Migrate:** A `DYN_LOG` filter scoped to `dynamo_llm`, `dynamo_llm::http`, `dynamo_llm::http::service`, or one of the modules in the table must also name `dynamo_http_server` or the new target, for example `dynamo_http_server=<level>`. There is no runtime alias, so the old directive no longer selects these lines.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **Deprecated `worker_selection.instances` in the router policy YAML** in favor of writing each role's policy inline. A role (`aggregated`, `prefill`, `decode`, `encode`) is now a policy type name, or a mapping with `type` and `parameters`. The `instances` list and name references still load with a warning and are scheduled for removal in v1.8.0. `DYN_ROUTER_WORKER_SELECTION_POLICY`, `DYN_ROUTER_PREFILL_POLICY`, and `DYN_ROUTER_DECODE_POLICY` now accept a policy type as well as an instance name.

  > **Migrate:** Replace `aggregated: my-instance` plus its `instances` entry with `aggregated: {type: <type>, parameters: {...}}`, or just `aggregated: <type>` when the type needs no parameters.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **TensorRT-LLM `--publish-metrics` no longer turns on per-request metrics** ([#18170](https://github.com/ai-dynamo/dynamo/pull/18170)). Per-request metrics cost serving throughput on long prompts and now have their own opt-in, `--publish-per-request-metrics`, which requires `--publish-metrics`. Without it, TensorRT-LLM's per-request series, such as `trtllm_request_success_total` and `trtllm_e2e_request_latency_seconds`, and the `trtllm_kv_transfer_*` metrics are not recorded.

  > **Migrate:** Add `--publish-per-request-metrics` to TensorRT-LLM workers whose dashboards or alerts read those series.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **`RequestClassifier::classify` is synchronous** ([#18443](https://github.com/ai-dynamo/dynamo/pull/18443)). It returns `Result<ClassifyRequest, Box<RequestClassifierError>>` instead of a `ClassifyFuture`, and `ClassifyFuture` is removed. `classify` runs under the router-wide classifier lock and must not wait. A classifier that holds requests returns a `DispatchGate` from the new `dispatch_gate` method; the router queues each request at once and asks the gate before it dispatches.

  > **Migrate:** Return `Ok(request)` or an error directly from `classify`. If your classifier waited inside the returned future, implement `DispatchGate`, return it from `dispatch_gate`, and hold the queued request there. See [Custom Admission Control](../../../developer-guide/knowledge-base/modular-components/router/custom-admission-control.md).

<span className="dynref-badge dynref-badge--red">Removed</span> **Removed the ThunderAgent `scheduler_interval_seconds` parameter** ([#18443](https://github.com/ai-dynamo/dynamo/pull/18443)). The native ThunderAgent plugin no longer runs a periodic scheduler: its dispatch gate is asked again when a turn ends, a worker's capacity changes, a program's retention expires, or a held turn reaches its forced-dispatch time. A router policy file that still sets the parameter fails at startup with an unknown-field error. The Python `dynamo.thunderagent_router` keeps its own `scheduler_interval_seconds`.

  > **Migrate:** Remove `scheduler_interval_seconds` from `request_classifier.parameters` in router policy files that select the ThunderAgent plugin.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Router log targets follow the crate split** ([#18055](https://github.com/ai-dynamo/dynamo/pull/18055)). The KV indexer, slot tracker, session affinity, admission, worker selection, scheduler kernel, KV hints, and KV event code moved out of the `dynamo-kv-router` crate into crates of their own, so `DYN_LOG` directives that name `dynamo_kv_router` or `dynamo_kv_router::scheduling` no longer enable those logs.

  > **Migrate:** Replace `dynamo_kv_router::scheduling::selector=<level>` with `dynamo_scheduler::selector=<level>`, and `dynamo_kv_router::scheduling=<level>` with `dynamo_scheduler=<level>,dynamo_admission=<level>,dynamo_worker_selection=<level>`. Where you set `dynamo_kv_router=<level>`, also set `dynamo_scheduler`, `dynamo_kv_indexer`, `dynamo_slot_tracker`, `dynamo_session_affinity`, `dynamo_admission`, `dynamo_worker_selection`, `dynamo_kv_hints`, and `dynamo_kv_events` to that level. The shipped recipes, launch scripts, and docs already carry the new targets.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **Pre-split `dynamo_kv_router` import paths** ([#18055](https://github.com/ai-dynamo/dynamo/pull/18055)). The router crate is split into vocabulary crates (`dynamo-router-protocol`, `dynamo-kv-events`, `dynamo-kv-hashing`, `dynamo-kv-hints`), stage crates (`dynamo-kv-indexer`, `dynamo-slot-tracker`, `dynamo-session-affinity`, `dynamo-worker-selection`, `dynamo-admission`), the kernel (`dynamo-scheduler`), and `dynamo-kv-router` as the composition crate. Every path in the supported public 1.7 Rust API of `dynamo_kv_router` still compiles in v1.8.0 and v1.9.0 through named re-exports in `lib/router/kv-router/src/compat.rs`, except the paths in the **Removed** entry that follows this one; plain structs are `#[deprecated]` type aliases that warn with the new path, and the rest (traits, functions, constants, enums, generic types, modules) resolve silently. Being importable in 1.7 does not by itself put an internal item under this commitment. For example, `protocols::RouterRequest` and `protocols::RouterResponse` were the internal wire of the `AsyncEngine` impl on `dynamo_llm::kv_router::KvRouter`, and v1.8.0 removes them with that impl, with no replacement ([#18805](https://github.com/ai-dynamo/dynamo/pull/18805)). The pre-split paths are removed in v1.10.0.

| Pre-split module | Owner crate |
| :---- | :---- |
| root re-exports (`ActiveSequencesMultiWorker`, `KvSchedulerError`, `RouterEvent`, `WorkerId`, `WorkerSelector`, ...) | the owner of each item, below |
| `protocols` | `dynamo_router_protocol`, `dynamo_kv_events`, `dynamo_kv_hashing`, `dynamo_kv_hints`, `dynamo_slot_tracker`, `dynamo_kv_indexer`, `dynamo_worker_selection`, `dynamo_scheduler`, `dynamo_session_affinity` |
| `identity`, `worker_type` | `dynamo_router_protocol` (`dynamo_kv_indexer` for the indexer identity specs) |
| `indexer` and its submodules, `concurrent_radix_tree_compressed`, `nested_map`, `approx`, `radix_tree`, `session_prefix_index` | `dynamo_kv_indexer` |
| `kv_hints` | `dynamo_kv_hints`, `dynamo_kv_indexer` |
| `recovery`, `zmq_wire` | `dynamo_kv_events::{cursor, zmq_wire}` (`dynamo_kv_hashing::multimodal` for the extra-key hash helpers) |
| `sequences`, `multi_worker_sequence`, `sequence` | `dynamo_slot_tracker` |
| `scheduling` items, `scheduling::{overlap, overlap_refresh, prefill_load, queue, selector}`, `queue`, `selector` | `dynamo_scheduler` (`dynamo_worker_selection` for the hosted picker and the LoRA filter, `dynamo_router_protocol` for `AttemptId` and the session context) |
| `scheduling::{policy_queue, request_classifier}` | `dynamo_admission` |
| `conditional_disagg` | `dynamo_worker_selection` |
| `services::selection` core, host, and request types; `services::overlap` | `dynamo_scheduler` (`dynamo_scheduler::host` for hosts) |
| `services::selection::affinity` | `dynamo_session_affinity` |
| `test_utils` (`bench` feature) | `dynamo_kv_indexer::testing` |

  > **Migrate:** Replace each `dynamo_kv_router::<pre-split path>` import with the owner path from the table (the `#[deprecated]` note on a struct alias spells it out), add the owner crate to your `Cargo.toml`, and drop the `standalone-indexer`, `standalone-slot-tracker`, `standalone-selection`, and `runtime-protocols` features in favor of `http`, `ingest-zmq`, `replica-sync-zmq`, and `peer-recovery`. Finish before v1.10.0.

<span className="dynref-badge dynref-badge--red">Removed</span> **Removed pre-split `dynamo_kv_router` paths that the compatibility layer does not carry.** The paths in this table are gone in this release, not in v1.10.0: an import that resolved on v1.7 fails to compile now, and the migration table above does not list them. Everything else in the supported public 1.7 Rust API of `dynamo_kv_router` still resolves until v1.10.0.

| Removed path | Reason |
| :---- | :---- |
| `scheduling::policy` with `FcfsPolicy`, `LcfsPolicy`, `WsptPolicy`, `RouterSchedulingPolicy`, `SchedulingPolicy`, and the crate-root re-exports of `FcfsPolicy`, `WsptPolicy`, `RouterSchedulingPolicy`, `SchedulingPolicy` | No caller in the repository. The admission queue (`dynamo_admission`) computes its own ordering keys, so a scheduling policy has nothing to order. |
| `scheduling::config::RouterConfigOverrideBuilder`, `RouterConfigOverrideBuilderError` | No caller; every site builds `RouterConfigOverride` as a struct literal. |
| `services::selection::CatalogObserver`, `CatalogReconciler::with_observer` | Nothing implemented the observer. |
| `services::shared_cache::{SharedCacheConfig, run_server}`, `services::shared_cache::server::{AppState, RemoveRequest, SharedCacheQueryRequest, SharedCacheQueryResponse, SharedCacheStore, StoreRequest, create_router}` | The dummy shared-cache server; no replacement. |
| `indexer::cuckoo::{LocalCkfAdapter, LocalCkfAdapterBuildError, LocalCkfAdapterError, LocalCkfDeltaSinkError, LocalCkfDrainReport, LocalCkfEventResult, LocalCkfRecoveryReport}` and the `DEFAULT_GLOBAL_INGESTION_CONTROL_TIMEOUT`, `DEFAULT_GLOBAL_INGESTION_QUEUE_CAPACITY`, `DEFAULT_GLOBAL_INGESTION_WORKERS` constants | The unused in-process adapter; no replacement. The rest of `indexer::cuckoo` still resolves. |
| `ActiveSequences` and `DEFAULT_ACTIVE_REQUEST_EXPIRY_DURATION` at the root, under `sequences` and `sequences::single`, and `dynamo_llm::kv_router::sequence::ActiveSequences` | The single-worker slot tracker is crate-private in `dynamo-slot-tracker`. Use `ActiveSequencesMultiWorker`, which stays the public tracker. |
| `protocols::{ActiveBlockEvent, ActiveBlockEventData, PrefillEvent, PrefillEventData}` | Unused wire types; nothing published them. |
| The `dynamo-slot-tracker` `bench` feature and `ActiveSequencesMultiWorker::bench_project_worker_loads_into` | Benchmark-only surface; no replacement. |
| `protocols::ActiveLoad` | Not re-exported, because `dynamo-state-sync`, which defines it, depends on `dynamo-kv-router`. Import `dynamo_state_sync::load::ActiveLoad`. |
| `services::indexer::lookup::HashInput`, `services::indexer::recording::ApproximateRequestLease`, `services::indexer::session_updates::SessionUpdateSender` | The `services::indexer` modules `lookup`, `recording`, and `session_updates` are removed ([#18800](https://github.com/ai-dynamo/dynamo/pull/18800)). Add `dynamo-kv-indexer` to your `Cargo.toml` and import `dynamo_kv_indexer::host::ApproximateRequestLease`, `dynamo_kv_indexer::host::SessionUpdateSender`, and `dynamo_kv_indexer::HashInput`. `dynamo_kv_indexer::HashInput` is the only path for `HashInput`; it is a crate-root export, and whether it stays after v1.10.0 is not yet decided. |
| `kv_router_config_from_dynamo_env`, `OVERLAP_SCORE_CREDIT_RANGE_ERROR`, and `overlap_score_credit_error_message`, under both `config` and `scheduling::config` | `kv_router_config_from_dynamo_env` was the variant that panics on an invalid environment ([#18800](https://github.com/ai-dynamo/dynamo/pull/18800)). Call `config::try_kv_router_config_from_dynamo_env`, which returns the error instead. The two `overlap_score_credit` message helpers are removed with no replacement ([#18803](https://github.com/ai-dynamo/dynamo/pull/18803)); `KvRouterConfig::validate` still rejects an invalid value with the same message. |
| `indexer::KvIndexerDelegate`, `indexer::KvIndexerBuilder`, and `KvIndexer::builder` | The construction-time ownership delegate is removed, because no host ever supplied one ([#18801](https://github.com/ai-dynamo/dynamo/pull/18801)). Its callbacks have no replacement. Build the indexer with `KvIndexer::new`, or with `KvIndexer::new_with_approximate_retention` where the builder set `retention`. |
| `MaybeError` at the root and under `indexer`, and `indexer::{CkfMutationKind, METRIC_CKF_MUTATION_CAPACITY_EXHAUSTED, METRIC_CKF_MUTATION_UNKNOWN_REMOVE}` | Dead code ([#18798](https://github.com/ai-dynamo/dynamo/pull/18798)). `MaybeError` duplicated the runtime trait; implement `dynamo_runtime::protocols::maybe_error::MaybeError`, which the request-plane replies use. The CKF mutation counter had no caller, so its label kinds have no replacement. |
| `scheduling::WorkerPlacement` | Replaced by queue lanes ([#18443](https://github.com/ai-dynamo/dynamo/pull/18443)). `PolicyQueue::enqueue_with_due_at` takes a `dynamo_admission::QueueLane`: use `QueueLane::Shared` for `WorkerPlacement::Any` and `QueueLane::Exact(worker)` for `WorkerPlacement::Exact(worker)`. |
| `services::indexer::listener::spawn_zmq_listener` | Now private to the indexer service, with a new signature ([#19610](https://github.com/ai-dynamo/dynamo/pull/19610)). Register the worker with `services::indexer::registry::WorkerRegistry::register`, which starts its listener. |

  > **Migrate:** Delete the import. If the code depended on one of these for behavior, the `Reason` column names what owns it now; otherwise there is nothing to port.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Control-token spellings in chat request text tokenize as text by default** ([#18159](https://github.com/ai-dynamo/dynamo/pull/18159)). With `--dyn-chat-processor dynamo`, Jinja chat templates treat recognized control-token spellings in messages, tool definitions, and `response_format` values as ordinary text. Templates can still interpret markers they read from assistant history. Dynamo rejects rendered chat prompts containing NUL bytes before tokenization.

  > **Migrate:** For non-Harmony Jinja templates that rely on clients sending control tokens in message text, set `DYN_REQUEST_CONTROL_TOKENS_AS_TEXT=0`.

<span className="dynref-badge dynref-badge--red">Removed</span> **Removed the C bindings crate `libdynamo_llm` (`lib/bindings/c`)**, which built `libdynamo_llm_capi` and the `llm_engine.h` header. Its only consumer was the Go endpoint picker, which the Rust endpoint picker replaced. The crate was never published to a registry, and no current image ships the library.

  > **Migrate:** None in this repository. To publish KV cache events from a worker, use the Python bindings or the Rust crates directly.

</Accordion>

<a id="v171"></a>

## v1.7.1 - Dec 3, 2026

No breaking changes or deprecations.

<a id="v170"></a>

## v1.7.0 - Nov 23, 2026

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **DGDR v1beta1: hardware overrides that differ from discovery require `hardware.totalGpus`** ([#17308](https://github.com/ai-dynamo/dynamo/pull/17308)). When `hardware.totalGpus` is omitted, `hardware.numGpusPerNode` must match the auto-selected node shape and `hardware.vramMb` must be within 10% of its measured VRAM. Otherwise, the DGDR is stored but profiling fails with `phase: Failed` before a profiling Job is created. Previously, these overrides could use an automatically derived budget. Automatic budgets now count only nodes matching the selected GPU type, GPUs per node, and measured VRAM; a cluster with one 8-GPU and one 4-GPU node of the same type and VRAM now yields a budget of 8. Previously, it was incorrectly computed as 2 nodes × 8 GPUs = 16.

  > **Migrate:** Set `hardware.totalGpus` explicitly to retain an intentional node-size or VRAM override. A DGDR that already failed this check (`cannot auto-detect hardware.totalGpus: ...`) is not retried when its spec changes; delete and re-create it with `totalGpus` set. Explicit budgets remain authoritative; nominal VRAM values within the 10% tolerance continue to work with automatic budgets.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **KV DC Relay is renamed Pool Relay** ([#17215](https://github.com/ai-dynamo/dynamo/pull/17215)). The old names are removed without aliases. The gRPC service name and pool ID hash domain stay unchanged until separate protocol work.

| Old | New |
| :---- | :---- |
| `dynamo.kv_dc_relay` | `dynamo.pool_relay` |
| Python `KvDcRelay`; Rust `KvDcRelay*` | `PoolRelay`; `PoolRelay*` |
| `--dc-id`, `DYN_DC_ID`, `DcId` | `--cluster-id`, `DYN_CLUSTER_ID`, `ClusterId` |
| `DcPoolCatalog`, `DcPoolDescriptor`, `DcRelayIdentity` | `PoolCatalogSnapshot`, `PoolDescriptor`, `PoolRelayIdentity` |
| `ProducerIdentity::dc_id()`, `GlobalCkfBuildError::DuplicateDcLane` | `cluster_id()`, `DuplicateClusterLane` |
| `{ns}.kv_dc_relay.control` | `{ns}.pool_relay.control` |
| `kv_dc_relay_<hash>` diagnostic component; `service="kv_dc_relay"` metrics label | `pool_relay_<hash>`; `service="pool_relay"` |
| `dc_id` in `PoolId`, in `health()`/`stats()`/`snapshot()` JSON, and in the `state_source` of KV state-agent events | `cluster_id` |
| `kv-dc-relay.md`, `kv-dc-relay-configuration.md` | `pool-relay.md`, `pool-relay-configuration.md` (old URLs redirect) |

  > **Migrate:** Update launch commands, imports, dashboards, alerts, and saved JSON together. Upgrade KV state agents and the routers that read their events together, because a router cannot decode state-agent events from the other version. Regenerate version-3 `dc_ckf_consumer_bench` corpora as version 4 before loading them.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Frontend admin API is off by default and moves to a separate loopback port** ([#17165](https://github.com/ai-dynamo/dynamo/pull/17165)). `/router_policy`, `/router_policy/busy_threshold`, and `/busy_threshold` are no longer served on the inference port, and `DYN_DISABLE_FRONTEND_ADMIN_API` is removed.

  > **Migrate:** Set `DYN_ENABLE_FRONTEND_ADMIN_API=1` on frontends that need these routes and call port `8002` (`DYN_FRONTEND_ADMIN_PORT`). The listener binds to `127.0.0.1` (`DYN_FRONTEND_ADMIN_HOST`), so on Kubernetes use `kubectl port-forward pod/<frontend-pod> 8002:8002`. Remove `DYN_DISABLE_FRONTEND_ADMIN_API`; it is ignored.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Worker-selection plugin callbacks take `&self` and require `Send + Sync`** ([#17712](https://github.com/ai-dynamo/dynamo/pull/17712)). `WorkerFilter::keep`, `WorkerScorer::score` and `WorkerPicker::pick` no longer take `&mut self`, and one plugin instance may be called from several threads at once.

  > **Migrate:** Change each callback's receiver to `&self`. Move state that changes between calls behind atomics, a lock or a thread-local, and make sure the plugin type is `Sync`.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **Deprecated the `WorkerInputs::OCCUPANCY` worker-selection input group** in favor of `WorkerInputs::ACTIVE_REQUESTS`, which custom pickers read through `WorkerInputView::active_requests(row)`. The alias compiles with a deprecation warning in v1.7 and is removed in Dynamo v1.8.0.

  > **Migrate:** Replace `WorkerInputs::OCCUPANCY` with `WorkerInputs::ACTIVE_REQUESTS` in custom worker-selection policies.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Your own Rust code that constructs a round-robin, random or least-loaded `PushRouter` must pass the router-mode plugins** ([#17713](https://github.com/ai-dynamo/dynamo/pull/17713)). Without them, the router fails to build.

  > **Migrate:** CLI, Python and Kubernetes deployments need no change. If your Rust code creates a `PushRouter` in one of these modes, replace `PushRouter::from_client(client, RouterMode::RoundRobin)` with `PushRouter::from_client_with_options(client, RouterMode::RoundRobin, dynamo_llm::kv_router::plugins::push_router_options())`. If your code depends only on `dynamo-runtime`, add `dynamo-llm`, or implement `InstanceSelector`.

<span className="dynref-badge dynref-badge--red">Removed</span> **Removed the `power-of-two` Router mode.** `--router-mode power-of-two`, `DYN_ROUTER_MODE=power-of-two`, and a policy file that names the `power-of-two` worker-selection type now fail at startup, and the Rust `PushRouter::power_of_two_choices()` method is removed. A frontend that discovers a v1.5 or v1.6 worker advertising `power-of-two` reports an error naming the removal instead of routing to that worker set.

  > **Migrate:** Choose another `--router-mode`, and restart workers that pass `--router-mode power-of-two` with another mode before upgrading the frontend. If a policy file names the `power-of-two` type, name another worker-selection type there.

<span className="dynref-badge dynref-badge--red">Removed</span> **Removed the compatibility import paths and names for Router plugins** in the `dynamo-kv-router` and `dynamo-llm` Rust crates.

| Removed | Replacement |
| :---- | :---- |
| Crate-root `dynamo_kv_router::{WorkerFilter, WorkerScorer, WorkerPicker, WorkerCandidate, WorkerCandidates, WorkerInputs, WorkerInputView, WorkerLoadInput, WorkerCacheInput, WorkerCacheInputs, ScoredWorkerCandidate, WorkerSelectionContext, WorkerSelectionPolicy, WorkerSelectionPolicyFactory}`, the same contract names under `selector`, and `services::selection::WorkerSelectionPolicyFactory` | `dynamo_kv_router::plugins::worker_selection::*` |
| `scheduling::{RequestClassifier, ClassifyRequest, ClassifyEvent, ClassifierError, AbortCause, RequestClassifierContext, RequestProgress, ...}` and the same names under `scheduling::request_classifier` | `dynamo_kv_router::plugins::request_classifier::*` |
| `scheduling::{WorkerSelectionConfig, WorkerSelectionInstance}`, `scheduling::policy_config::{RequestClassifierConfig, WorkerSelectionConfig, WorkerSelectionInstance}` | `plugins::worker_selection::{WorkerSelectionConfig, WorkerSelectionInstance}`, `plugins::request_classifier::RequestClassifierConfig` |
| `WorkerSelectionPolicyRegistry`; `RouterPluginRegistry::register` | `RouterPluginRegistry`; `RouterPluginRegistry::register_worker_selection` |
| `dynamo_llm::kv_router::{install_worker_selection_policy_registry, worker_selection_policy_registry}` | `dynamo_llm::kv_router::plugins::{install_router_plugin_registry, router_plugin_registry}` |
| `HttpFrontend::worker_selection_policy_factory` | `HttpFrontend::plugins(RouterPlugins::default().with_worker_selection(...))`, called before `request_classifier_factory`, because `plugins` replaces every plugin set earlier |

  > **Migrate:** Update `use` paths and registry calls in custom policy crates and catalogs. The types and traits are unchanged.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **AISimulate is installed as the `aisim` distribution** ([#18014](https://github.com/ai-dynamo/dynamo/pull/18014), [#18745](https://github.com/ai-dynamo/dynamo/pull/18745)). `ai-dynamo` requires `aisim` 0.14 in place of `aisimulate` 0.13, and the Python packages are `aisim` and `aisim_core`; the old import names `aisimulate` and `aisimulate_core` still work. An upgrade in place, such as `pip install -U ai-dynamo`, installs `aisim` and leaves `aisimulate` installed. The two own overlapping files, and `import aisim` then fails with an `ImportError` that names both.

  > **Migrate:** Install into a fresh environment, or repair the upgraded one: run `pip uninstall -y aisimulate`, then `pip install --force-reinstall --no-deps "aisim==<version>"` with the version that `pip show aisim` prints. The reinstall is needed because uninstalling `aisimulate` removes files that `aisim` shares with it.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Mocker and replay vLLM engines model async scheduling by default** ([#18014](https://github.com/ai-dynamo/dynamo/pull/18014), [#18745](https://github.com/ai-dynamo/dynamo/pull/18745)). With `aisim` 0.14, a busy vLLM engine keeps its next batch committed, so a request that arrives while the engine is busy is admitted later than before. SGLang and TensorRT-LLM engines are not affected. The figures that follow were measured with `aisim` 0.15. Against synchronous scheduling, the request is admitted one pass later in offline replay and up to two passes later in online replay and on the live Mocker, and a request that arrives at an idle engine is not delayed. Against `aisimulate` 0.13 on one default live Mocker worker with 512-token prompts and 64 output tokens, mean time to first token rose from 46 ms to 66 ms at 20 requests per second, and with 16 closed-loop streams throughput fell from 20.2 to 19.9 requests per second.

  > **Migrate:** To keep synchronous scheduling, set `engine.async_scheduling` to `false` in the Mocker's `--extra-engine-args` file, or in `extra_engine_args`, `prefill_engine_args`, or `decode_engine_args` of the replay API. The Mocker file replaces the engine flags and the command line's default `dynamo.enable_local_indexer: true`, so a file that changes only the scheduling is `{"engine": {"async_scheduling": false}, "dynamo": {"enable_local_indexer": true}}`.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **The platform chart rejects skipped-minor and major operator version changes** ([#16651](https://github.com/ai-dynamo/dynamo/pull/16651)). A preflight Job checks the installed operator version before the chart replaces the Deployment, so an upgrade from v1.5.x straight to v1.7.x fails instead of running. Flux needs helm-controller v1.7.0 or later, first shipped in Flux v2.10.0.

  > **Migrate:** Upgrade through each intermediate minor release, or set `dynamo-operator.upgradePreflight.checks.upgradePath.unsupportedUpgradeOverride` to the target `N.M` after validating that path separately. Every Kubernetes migration note for this release is in the [platform chart upgrade guide](https://github.com/ai-dynamo/dynamo/blob/release/1.7.0/deploy/helm/charts/platform/README.md#upgrading).

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Grove v0.2.0-beta1 is required** ([#17851](https://github.com/ai-dynamo/dynamo/pull/17851)). Grove stores resources as `grove.io/v1beta1` while still serving the `grove.io/v1alpha1` API Dynamo uses, an unset clique or scaling-group `scaleConfig.minReplicas` now defaults to `minAvailable` instead of `replicas`, and Dynamo's Grove informers depend on Grove's conversion webhook.

  > **Migrate:** Upgrade externally managed Grove and its CRDs first with `crdInstaller.upgradeCRDs=true`, which replaces `grove.crdInstaller.enabled`, confirm the API server can reach the conversion webhook, and set `scaleConfig.minReplicas` where the old default mattered.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **LWS orchestration no longer requires Volcano, and the legacy LWS migration cleanup is gone** ([#17070](https://github.com/ai-dynamo/dynamo/pull/17070)). A cluster with LWS installed and no Volcano enables LWS orchestration after the operator upgrade, and the operator stops cleaning up the per-replica LWS objects and Volcano PodGroups created by Dynamo v1.1.x and earlier.

  > **Migrate:** Complete the native-scaling migration on an intermediate operator version such as v1.2.x first. Configure gang scheduling separately through LWS, by installing Volcano and setting `gangSchedulingManagement.schedulerProvider=volcano`, or through Kueue; without it, multinode LWS workloads can sit partially scheduled.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Authored probes must declare exactly one handler, and frontends get a generated startup probe** ([#15581](https://github.com/ai-dynamo/dynamo/pull/15581), [#18987](https://github.com/ai-dynamo/dynamo/pull/18987)). Admission rejects any supplied `startupProbe`, `livenessProbe`, or `readinessProbe` that does not define exactly one of `exec`, `httpGet`, `tcpSocket`, or `grpc`, on both deployment kinds and both API versions. Both the generated frontend probe and frontend Sidecar probe replacement apply only where the workload records an operator origin of v1.7.0 or later (and a frontend runtime of v1.6.0 or later), so operator-only upgrades of v1.6.x deployments do not roll worker Pods.

  > **Migrate:** Give every supplied probe one handler, or drop it and take the operator default, before upgrading the CRDs. To get startup protection on an older workload, author a complete `startupProbe` on its frontend container and plan for frontend replacement.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Multinode Sidecar components need explicit leader and worker role templates** ([#16685](https://github.com/ai-dynamo/dynamo/pull/16685), [#17216](https://github.com/ai-dynamo/dynamo/pull/17216), [#17559](https://github.com/ai-dynamo/dynamo/pull/17559)). An SGLang, vLLM, or TensorRT-LLM component declaring a `runtime` init container alongside `multinode` must supply complete `roles[]` templates carrying their own engine commands and topology arguments. Automatic Sidecar placement is gone.

  > **Migrate:** Rewrite multinode Sidecar deployments with explicit `leader` and `worker` role templates and set `backendFramework` explicitly. Combined-runtime deployments do not change.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **The operator sets the LPX model-path variables in every container of an LPX Pod** ([#16998](https://github.com/ai-dynamo/dynamo/pull/16998), [#18192](https://github.com/ai-dynamo/dynamo/pull/18192)). `LPX_MODEL_PATH`, or `LPX_DRAFT_MODEL_PATH` and `LPX_TARGET_MODEL_PATH` for a speculative pair, now reach every regular and init container of every LPX role, and the operator's value replaces anything authored under those names.

  > **Migrate:** Plan for a one-time rollout of LPX workloads, and rename any colliding container variable first.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **A hybrid LPX conductor must declare the runtime Sidecar** ([#18069](https://github.com/ai-dynamo/dynamo/pull/18069)). Reconciliation rejects a hybrid LPX build whose conductor template has no `runtime` init container and reports the deployment as failed. Operator v1.6.x rejects that init container, so affected deployments can only migrate after the upgrade.

  > **Migrate:** After upgrading, add the `runtime` init container to the conductor template, run the Sidecar with the `lpx` subcommand, `--grpc-endpoint` pointed at the engine and `--model-path` at the tokenizer directory, and probe the engine on its own port.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Grove's OnDelete update strategy is rejected for LPX graphs** ([#16663](https://github.com/ai-dynamo/dynamo/pull/16663)). Under OnDelete, Grove leaves LPX Pods on stale templates and the graph cannot be placed again until those Pods are replaced by hand.

  > **Migrate:** Remove the `nvidia.com/grove-update-strategy: OnDelete` annotation from existing LPX deployments before any other update is admitted, then replace the stale Pods with a new `spec.restart.id`.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Deployment-request shape detection and defaulting changed** ([#17308](https://github.com/ai-dynamo/dynamo/pull/17308), [#13744](https://github.com/ai-dynamo/dynamo/pull/13744)). An omitted `gpuSku` resolves to the GPU type of the node with the most GPUs, ties broken by VRAM per GPU. The `totalGpus` requirement for shape overrides is covered in the `hardware.totalGpus` entry above. The `v1beta1` defaults for `spec.autoApply`, `spec.enableGpuDiscovery`, and `spec.useMocker` now come from the creating admission webhook rather than the CRD schema.

  > **Migrate:** Set `gpuSku` explicitly on mixed-GPU clusters that relied on the old selection, and set those three fields on any request that depended on update-time defaulting.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **`/health` returns status only** ([#16454](https://github.com/ai-dynamo/dynamo/pull/16454)). It no longer serializes every discovered instance on every call, which on a large deployment meant a multi-megabyte body per probe. The not-ready 503 response and `/live` are unchanged.

  > **Migrate:** Pass `?instances=true` where you need the endpoint and instance lists. `?instances=false` or no parameter returns the status-only response. A value other than `true` or `false` returns HTTP 400.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Streaming `/v1/responses` no longer sends a trailing `[DONE]` frame** ([#15229](https://github.com/ai-dynamo/dynamo/pull/15229)). The stream ends after the typed terminal event. Chat Completions and Completions keep their `[DONE]` sentinel.

  > **Migrate:** Detect completion on `response.completed`, `response.incomplete`, or `response.failed` instead of waiting for `[DONE]`.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **V2 parsers are the default for several model families** ([#16822](https://github.com/ai-dynamo/dynamo/pull/16822)). With `DYN_PARSER_VERSION` unset or `auto`, Qwen3 Coder, DeepSeek V4 and V4.1, Gemma4, GLM4.7, Kimi K2, K2.5 and K3, and Muse Glimmer prefer the unified V2 parser. The deprecated `DYN_ENABLE_EXPERIMENTAL_PARSERS_V2=false` maps to `auto`, so it prefers V2 too.

  > **Migrate:** Set `DYN_PARSER_VERSION=1` to keep V1 parsing for these families.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Parser names are validated strictly at model setup** ([#17475](https://github.com/ai-dynamo/dynamo/pull/17475)). Automatic fallback and explicit V1 now reject noncanonical reasoning-selector casing such as `QWEN3` or `DEEPSEEK_R1`, and reject unsupported V1 and V2 selector pairs, so a tolerated configuration can fail at startup.

  > **Migrate:** Use the canonical lowercase registry names in `--dyn-reasoning-parser` and `DYN_REASONING_PARSER`, and check that your parser pair is supported.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Workers refuse `--default-chat-template-kwargs`** ([#16570](https://github.com/ai-dynamo/dynamo/pull/16570)). Dynamo renders the chat template in the frontend, so the flag never reached Dynamo traffic from a worker. `python -m dynamo.sglang` and `python -m dynamo.vllm` now fail at startup when it is passed; the Sidecars log a warning.

  > **Migrate:** Move the flag to `python -m dynamo.frontend`, where it applies to every backend and chat processor.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **`shared_cache_multiplier` also credits blocks a worker could fetch from a peer** ([#16701](https://github.com/ai-dynamo/dynamo/pull/16701)). The multiplier that scores shared-cache hits now also scores blocks a KV fetch hint would pull from another worker, so selection can pick an idle worker that can fetch the prefix over a busy worker that holds it.

  > **Migrate:** Review router selection if you already set a nonzero `shared_cache_multiplier`, and set it explicitly where shared cache is off, since it still defaults to `0` there.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Removed workers no longer leave stale metric series behind** ([#14606](https://github.com/ai-dynamo/dynamo/pull/14606)). The per-worker load and last-observation gauges are filtered at collection time against committed availability, so a removed worker has no series rather than a zero-valued one, and a withdrawn group disappears from `dynamo_frontend_router_workers`.

  > **Migrate:** Change worker-loss and overload alert rules to treat an absent series, not just a zero value, as worker loss.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **`NATS_SERVER` alone no longer opens a NATS connection** ([#17501](https://github.com/ai-dynamo/dynamo/pull/17501)). The runtime connects only when the request plane or the event plane is NATS, so workers and Planner on the default TCP and ZMQ planes no longer block at startup on a NATS server they never use.

  > **Migrate:** Set `DYN_EVENT_PLANE=nats`, or select the NATS request plane, if you relied on an ambient `NATS_SERVER` for KV events.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Every gRPC Sidecar opens 32 connections to its engine by default**, up from 8 ([#17864](https://github.com/ai-dynamo/dynamo/pull/17864)). Every stream on a connection serializes behind one lock, so the old default capped token rate under high concurrency.

  > **Migrate:** Set `--grpc-connections 8` or `DYN_SIDECAR_GRPC_CONNECTIONS=8` if you sized resources around the old default.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Velo response-plane defaults changed** ([#17577](https://github.com/ai-dynamo/dynamo/pull/17577), [#17854](https://github.com/ai-dynamo/dynamo/pull/17854)). A frontend now waits up to 180 seconds, up from 60, for a worker that accepted a request to open its Velo response stream, and `DYN_VELO_RESPONSE_BATCH_MS` defaults to 2 ms, down from 5 ms. Only deployments that set `DYN_RESPONSE_PLANE=velo` are affected.

  > **Migrate:** Set `DYN_RESPONSE_STREAM_ESTABLISH_TIMEOUT_SECS` for a tighter stream window, or `DYN_VELO_RESPONSE_BATCH_MS=5` to keep the old batching.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **SGLang sizes its preprocessing workers automatically** ([#15253](https://github.com/ai-dynamo/dynamo/pull/15253)). With `--dyn-chat-processor sglang` and no explicit worker count, Dynamo resolves up to two workers from the detected CPU budget instead of preprocessing on the frontend's main event loop. Other chat processors still default to zero.

  > **Migrate:** Pass `--dyn-preprocess-workers 0` or set `DYN_PREPROCESS_WORKERS=0` to keep preprocessing on the main event loop.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **SGLang publishes KV events in the Dynamo format by default** ([#15746](https://github.com/ai-dynamo/dynamo/pull/15746)). When KV events are on and `--kv-events-config` sets no format, `dynamo.sglang` requests the `dynamo` format, which carries the LoRA adapter name and namespaces block hashes by adapter.

  > **Migrate:** Set `format` in `--kv-events-config` for the previous wire format, and update any consumer that parses SGLang KV events directly.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **TensorRT-LLM KV cache manager selection now follows the cache transceiver** ([#17099](https://github.com/ai-dynamo/dynamo/pull/17099), [#17587](https://github.com/ai-dynamo/dynamo/pull/17587)). TensorRT-LLM v1.4.0rc2 removed KV cache manager v1 from the default transceiver, so text workers take TensorRT-LLM's own default of v2 with polled KV events, while multimodal workers stay on v1.

  > **Migrate:** A multimodal disaggregated worker with `--publish-kv-events`, or a snapshot disaggregated worker, must set `transceiver_runtime: CPP` and `use_kv_cache_manager_v2: false` on both prefill and decode, or it fails at startup. An explicit `use_kv_cache_manager_v2: true` is rejected there.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **The TensorRT-LLM Sidecar registers the engine's served model name** ([#17556](https://github.com/ai-dynamo/dynamo/pull/17556)). It requires a non-empty name from the engine, where it previously registered the `--model-path` value.

  > **Migrate:** Set the engine's `--served_model_name` to keep a client-facing name you previously set through `--model-path`. An engine that does not report model information no longer starts this Sidecar.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Two vLLM defaults changed on vLLM 0.33 and later** ([#17862](https://github.com/ai-dynamo/dynamo/pull/17862)). The vLLM Sidecar publishes structural tags by default, matching the in-process worker and the SGLang Sidecar, and older servers that reject these tags keep the default off. Workers that publish KV events now disable vLLM 0.33's EAGLE and MTP lookahead block hashes, which Dynamo's KV indexers do not accept.

  > **Migrate:** Pass `--dyn-structural-tag false` to turn the Sidecar default off. The hashes need no action, though those workers keep vLLM 0.32's trailing-block behavior rather than 0.33's lookahead prefix-cache reuse.

<span className="dynref-badge dynref-badge--red">Removed</span> **KVBM is no longer built or shipped** ([#16324](https://github.com/ai-dynamo/dynamo/pull/16324), [#18963](https://github.com/ai-dynamo/dynamo/pull/18963)). The deprecated KVBM wheel and crates are gone from the container images, the cargo workspace, and release staging, and the legacy vLLM KVBM launch and deploy examples are removed. The source and `--connector kvbm` remain for the KVBM owners.

  > **Migrate:** Point disaggregated LMCache and FlexKV deployments at `dynamo.vllm.pd_connector`, which now holds the prefill-decode connector that shipped in the KVBM wheel.

<span className="dynref-badge dynref-badge--red">Removed</span> **Python 3.10 is no longer supported; Dynamo requires Python 3.11 or newer** ([#16413](https://github.com/ai-dynamo/dynamo/pull/16413)), matching the supported range of SGLang.

  > **Migrate:** Move to Python 3.11 or newer before installing or upgrading the `ai-dynamo` package.

<span className="dynref-badge dynref-badge--red">Removed</span> **Removed the GlobalPlanner per-setting flags** in favor of a single `--config` taking inline JSON or a path to a JSON or YAML file ([#14035](https://github.com/ai-dynamo/dynamo/pull/14035)). `--max-total-gpus`, `--min-total-gpus`, `--managed-namespaces`, `--no-operation`, `--environment`, and `--intent-cache-ttl-seconds` now fail at startup instead of silently dropping a GPU budget or a namespace allowlist.

  > **Migrate:** Move every GlobalPlanner setting into one `--config` payload. An empty `--config ""` is rejected too.

<span className="dynref-badge dynref-badge--red">Removed</span> **`DYN_ENABLE_RUST_NVTX` is replaced by `DYN_NVTX`** ([#17334](https://github.com/ai-dynamo/dynamo/pull/17334)). A single `DYN_NVTX` switch now covers both the Rust and Python layers, and the old variable is ignored.

  > **Migrate:** Set `DYN_NVTX` to capture Dynamo NVTX ranges.

<span className="dynref-badge dynref-badge--red">Removed</span> **Removed the Grove preflight from the standalone operator chart** ([#16670](https://github.com/ai-dynamo/dynamo/pull/16670)). The platform chart owns the Grove dependency, so `grovePreflight.enabled` no longer exists in the operator chart on its own.

  > **Migrate:** Deploy through the platform chart to keep the Grove compatibility gate, or run your own.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **Deprecated the absolute prefill busy thresholds** in favor of their fractional equivalents ([#16620](https://github.com/ai-dynamo/dynamo/pull/16620)). The policy YAML `prefill_busy_threshold`, the `--active-prefill-tokens-threshold` flag, and `DYN_ACTIVE_PREFILL_TOKENS_THRESHOLD` each log a warning now.

  > **Migrate:** Move to `prefill_busy_threshold_frac` and `--active-prefill-tokens-threshold-frac`.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **Deprecated the router policy-family and cache-bucket configuration format** in favor of flat policy classes ([#18298](https://github.com/ai-dynamo/dynamo/pull/18298)). Dynamo v1.7.0 still loads a profile setting `default_policy_family`, `uncached_isl_buckets`, or any class `policy_family` or `cache_bucket`, with one warning per load, and removal is planned for v1.8.0.

  > **Migrate:** Convert each profile to the flat policy-class format before upgrading past v1.7.0.

<a id="v162"></a>

## v1.6.2 - Nov 5, 2026

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **`cuda-gdb` in the SGLang image no longer supports Python scripting** ([#18081](https://github.com/ai-dynamo/dynamo/pull/18081)). The SGLang image moved to a uv-installed CPython 3.12.16, and the `cuda-gdb` Python front end links the Ubuntu `libpython3.12` that this change removes.

<a id="v161"></a>

## v1.6.1 - Oct 27, 2026

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **The updated trust stores drop the emSign ECC Root CA - G3 root** ([#17108](https://github.com/ai-dynamo/dynamo/pull/17108)). The system CA bundles in every container image and the Rust TLS roots in the `ai-dynamo-runtime` and `kvbm` wheels no longer include it, so a TLS connection to an endpoint whose certificate chains to that root now fails verification.

<a id="v160"></a>

## v1.6.0 - Oct 22, 2026

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **vLLM worker services use short names** (`VllmWorker` / `VllmPrefillWorker` / `VllmDecodeWorker` -> `worker` / `prefill` / `decode`), matching the SGLang, TensorRT-LLM, and Mocker backends and keeping generated names under Grove's 45-character limit ([#9848](https://github.com/ai-dynamo/dynamo/pull/9848)).

  > **Migrate:** Update DynamoGraphDeployment manifests, overrides, scripts, dashboards, and alerts that reference the old vLLM service names. Pod names, Kubernetes Service names, and the `dynamo_component` metric label change with them.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Dynamo Operator no longer adopts resources it does not own** ([#13990](https://github.com/ai-dynamo/dynamo/pull/13990)). An existing object that shares a name with an Operator-managed child but has no controller owner, or a different one, is no longer adopted, updated, or deleted; the deployment reports an ownership conflict instead.

  > **Migrate:** Before upgrading, delete or rename any pre-existing Deployments, Services, or other objects that collide by name with Operator-managed children.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Multinode settings are validated more strictly** ([#14468](https://github.com/ai-dynamo/dynamo/pull/14468), [#14533](https://github.com/ai-dynamo/dynamo/pull/14533)). `multinode` is accepted only on `worker`, `prefill`, and `decode` components, `roles[]` takes at most two entries, and a declared role must carry a complete PodTemplate that owns its launch command.

  > **Migrate:** Remove `multinode` from frontend, Planner, EPP, and other non-engine components, trim each `roles` list to a leader and a worker, and give every declared role a full PodTemplate.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Init container named `runtime` is reserved** ([#14927](https://github.com/ai-dynamo/dynamo/pull/14927)). Declaring it with `restartPolicy: Always` switches the component into Dynamo native sidecar mode, and the runtime version then resolves from that container's image.

  > **Migrate:** Rename any unrelated init container called `runtime` before upgrading. In sidecar mode, make sure the runtime image carries a semantic-version tag or set `runtimeVersionOverride`.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Grove v0.1.0-alpha.14 is required for new multinode deployments created by Dynamo Operator v1.6.0**, and the Operator now owns the `DYNAMO_RANK` and `DYNAMO_LEADER_ADDRESS` environment variables on those components ([#15374](https://github.com/ai-dynamo/dynamo/pull/15374), [#15704](https://github.com/ai-dynamo/dynamo/pull/15704)). Existing deployments keep their current environment and command lines.

  > **Migrate:** Upgrade an externally managed Grove and its CRDs to `v0.1.0-alpha.14` before creating new multinode deployments, and rename any user-defined `DYNAMO_RANK` or `DYNAMO_LEADER_ADDRESS` variables in component pod templates.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Grove Coherent updates are opt-in** ([#15903](https://github.com/ai-dynamo/dynamo/pull/15903)). Without the `nvidia.com/grove-update-strategy: Coherent` annotation, every DynamoGraphDeployment uses Grove's RollingRecreate default.

  > **Migrate:** Set the `nvidia.com/grove-update-strategy: Coherent` annotation on deployments that should keep coherent rollouts.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Operator-managed namespace discovery is strict for Dynamo v1.6.0 runtimes** ([#15561](https://github.com/ai-dynamo/dynamo/pull/15561)). A frontend in deployment `foo` no longer discovers workers from deployment `foo-bar`; it still admits `foo`, its `foo-<8 hex>` worker generations, and `foo-legacy`.

  > **Migrate:** If you relied on discovery across deployments that share a name prefix, rename the deployments or set `DYN_NAMESPACE_PREFIX_STRICT=false` on the affected frontend and EPP containers.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **GB200 nodes report GPU SKU `gb200`** instead of `gb200_sxm` ([#15711](https://github.com/ai-dynamo/dynamo/pull/15711)).

  > **Migrate:** Update automation and profiling configuration that reads the Operator-populated `gpuSku` for GB200 nodes.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Snapshot enables CUDA shared-memory capture by default** ([#15791](https://github.com/ai-dynamo/dynamo/pull/15791)). Automatic checkpoint jobs set `nvidia.com/cuda-shared-memory-support: enabled`, the checkpoint target container must set `command`, existing checkpoints are recaptured once because the compatibility hash now includes the annotation, and snapshot mode no longer forces the NCCL and TensorRT-LLM zero-copy variables off.

  > **Migrate:** Add an explicit `command` to the checkpoint target container, or set `nvidia.com/cuda-shared-memory-support: disabled` on the DynamoGraphDeployment to keep the previous behavior. Set `NCCL_CUMEM_ENABLE`, `NCCL_NVLS_ENABLE`, or `TLLM_NCCL_SYMMETRIC_ZERO_COPY` to `0` yourself if you depended on snapshot mode disabling them.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **The platform chart blocks the Dynamo Operator update when an externally managed Grove is incompatible or still rolling out** ([#16891](https://github.com/ai-dynamo/dynamo/pull/16891)). A preflight Job checks the Grove controller before the Operator installs or upgrades, and it pulls `docker.io/library/python:3.12-slim` by default.

  > **Migrate:** Upgrade the external Grove controller and its CRDs to `v0.1.0-alpha.14` before upgrading the platform chart, and override `dynamo-operator.grovePreflight.image` for internal registries. Set `dynamo-operator.grovePreflight.enabled=false` only when a separate compatibility gate exists.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Remaining OpenAI routes return JSON errors** ([#14002](https://github.com/ai-dynamo/dynamo/pull/14002)). Malformed requests to embeddings, image generation and edits, and audio now receive the standard JSON error envelope instead of a plain-text body.

  > **Migrate:** Update clients that parse plain-text error bodies from these endpoints.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Non-streaming `/v1/responses` no longer infers tool calls from assistant text** ([#14846](https://github.com/ai-dynamo/dynamo/pull/14846)). Only structured tool calls from the backend become function-call output items; `<tool_call>` markup in plain text stays text.

  > **Migrate:** Enable a tool-call parser on the backend (for example `--dyn-tool-call-parser hermes`) so tool calls arrive structured.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Forced tool choice wins over `response_format` on SGLang** ([#14179](https://github.com/ai-dynamo/dynamo/pull/14179)). `tool_choice="required"` or a named tool now constrains output to a tool call, and requests that cannot satisfy a forced tool choice, such as `required` with no tools, are rejected.

  > **Migrate:** Send a non-empty `tools` array with `tool_choice="required"`, and use `tool_choice="auto"` when `response_format` should shape the output.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Boundary-only reasoning parsers fail at startup** with the vLLM chat processor ([#14991](https://github.com/ai-dynamo/dynamo/pull/14991)). Parsers such as `openai_gptoss` previously started and then failed each request with HTTP 500.

  > **Migrate:** Remove or replace boundary-only reasoning parsers when using `--dyn-chat-processor vllm`.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Anthropic billing preambles are stripped by default** ([#15826](https://github.com/ai-dynamo/dynamo/pull/15826)). The `x-anthropic-billing-header` preamble that Claude Code adds is removed from requests unless disabled, reducing tokens and prompt-cache variation.

  > **Migrate:** Set `DYN_STRIP_ANTHROPIC_PREAMBLE=0` or pass `--no-strip-anthropic-preamble` to keep preambles intact.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Structural tags are on by default for supported parsers** ([#15916](https://github.com/ai-dynamo/dynamo/pull/15916)). `DYN_ENABLE_STRUCTURAL_TAG` now defaults to `true` and `DYN_STRUCTURAL_TAG_SCOPE` to `always`, so valid tool schemas that use constructs the grammar backend rejects, such as regex lookahead, can fail requests.

  > **Migrate:** Set `DYN_ENABLE_STRUCTURAL_TAG=false` if your tool schemas use constructs the grammar backend rejects.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **`/v1/models/<model>/ready` returns 503 for a known but unready model** ([#16943](https://github.com/ai-dynamo/dynamo/pull/16943)). It previously returned HTTP 200 with `ready: false`. The diagnostic JSON body is unchanged.

  > **Migrate:** Parse the JSON body on both `200` and `503` responses in diagnostic clients, and treat `503` as unready and retry.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Dynamo Router policy YAML takes precedence over scoring flags** ([#15202](https://github.com/ai-dynamo/dynamo/pull/15202)). Parameters under `worker_selection.instances[].parameters` in `--router-policy-config` override the deprecated command-line flags and environment variables, and shared-cache hits now earn a default multiplier of `0.5` when shared cache is enabled through YAML. The overlap-query response no longer returns `router_credit_blocks`; use the raw cache-hit fields.

  > **Migrate:** Audit policy YAML for parameters that now override existing flags, and set `shared_cache_multiplier: 0.0` explicitly if shared-cache hits should earn no credit.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Router requests always pass through the policy queue** ([#14176](https://github.com/ai-dynamo/dynamo/pull/14176)). Uncontended requests no longer bypass the queue, and a policy class with no registered workers returns a no-endpoints (service unavailable) error instead of a queue-rejected error.

  > **Migrate:** Update error handling that matched the queue-rejected error for an empty worker set.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Dynamo Planner caps throughput scaling at 8 replicas per decision** per component ([#14296](https://github.com/ai-dynamo/dynamo/pull/14296)).

  > **Migrate:** Raise `max_throughput_scaling_replicas` in the Planner configuration if you rely on larger single-step scaling.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Performance-model options renamed from AIConfigurator to AISimulate** (`--aic-*` -> `--ais-*`, `aic_perf_model` -> `ais_perf_model.roles`) across the Planner, Mocker, and replay tools ([#15063](https://github.com/ai-dynamo/dynamo/pull/15063)). Retired `DYN_AIC_*` environment variables now fail at startup.

  > **Migrate:** Rename `--aic-*` flags to their `--ais-*` equivalents, replace `DYN_AIC_*` environment variables with their AIS equivalents, and move Planner performance-model settings under `ais_perf_model.roles`. The old CLI spellings are accepted only temporarily.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **KV routing rejects text-input workers at discovery** ([#16938](https://github.com/ai-dynamo/dynamo/pull/16938)). vLLM workers started with `--use-vllm-tokenizer`, and other text-input workers, are no longer admitted when the effective Router mode requires KV routing.

  > **Migrate:** Remove `--use-vllm-tokenizer` so the frontend tokenizes, or select a non-KV Router mode for those workers.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Invalid `DYN_REQUEST_PLANE` values fail at startup** ([#12612](https://github.com/ai-dynamo/dynamo/pull/12612)). Empty or unrecognized values previously fell back to TCP silently.

  > **Migrate:** Unset `DYN_REQUEST_PLANE` or set it to `tcp` or `nats`.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Invalid `DYN_EVENT_PLANE` values fail at startup** ([#16712](https://github.com/ai-dynamo/dynamo/pull/16712)). A misspelled value previously logged a warning and fell back to ZMQ.

  > **Migrate:** Unset `DYN_EVENT_PLANE` or set it to `nats` or `zmq`.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Unbracketed IPv6 ZMQ endpoints are rejected** ([#15383](https://github.com/ai-dynamo/dynamo/pull/15383)). An address such as `tcp://2001:db8::10:5555` now fails fast instead of retrying forever, IPv4 and hostname endpoints bind as IPv4 again, and a `::` system-status bind advertises a non-loopback IPv4 address when no non-loopback IPv6 address exists.

  > **Migrate:** Bracket IPv6 hosts in event-plane endpoints (`tcp://[2001:db8::10]:5555`), and set an explicit advertise host if you relied on `::1`.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Histogram bucket variables take effect under their documented names** (`DYN_HISTOGRAM_DYN_METRICS_*` -> `DYN_METRICS_*`) ([#14514](https://github.com/ai-dynamo/dynamo/pull/14514)). The documented `DYN_METRICS_<HISTOGRAM>_MIN`, `_MAX`, and `_COUNT` variables were previously ignored and now change bucket boundaries.

  > **Migrate:** Audit existing `DYN_METRICS_*` histogram settings.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **NIXL telemetry settings are validated at startup** ([#14625](https://github.com/ai-dynamo/dynamo/pull/14625)). Unrecognized `NIXL_TELEMETRY_ENABLE` values and invalid ports are rejected, and the default NIXL Prometheus port changes from 19090 to 9090.

  > **Migrate:** Set `NIXL_TELEMETRY_ENABLE` to a boolean value such as `y` or `n`, and set `NIXL_TELEMETRY_PROMETHEUS_PORT` explicitly if your scrape configuration expects 19090.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **`--publish-kv-events` no longer turns on TensorRT-LLM performance metrics** ([#12162](https://github.com/ai-dynamo/dynamo/pull/12162), [#14181](https://github.com/ai-dynamo/dynamo/pull/14181)). The flag now publishes KV events only; iteration statistics and forward-pass metrics have their own opt-in.

  > **Migrate:** Add `--publish-metrics` to TensorRT-LLM workers that relied on `--publish-kv-events` for performance or forward-pass metrics.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **TensorRT-LLM sidecar speaks the OpenEngine gRPC API** ([#14349](https://github.com/ai-dynamo/dynamo/pull/14349)). Engines that serve only the older TensorRT-LLM gRPC service no longer work with the sidecar.

  > **Migrate:** Run a TensorRT-LLM build that serves the OpenEngine (`openengine.v1`) gRPC API.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **vLLM-Omni diffusion options no longer carry hardcoded defaults** ([#14702](https://github.com/ai-dynamo/dynamo/pull/14702)). `--boundary-ratio` no longer defaults to `0.875`, and the offload, VAE slicing, and VAE tiling switches stay unset unless provided, so each model's own defaults apply.

  > **Migrate:** Pass `--boundary-ratio 0.875` or the matching `--no-*` flags explicitly if you depended on the previous values.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **SGLang accepts top-logprob requests without an opt-in and validates `top_logprobs` strictly** ([#16927](https://github.com/ai-dynamo/dynamo/pull/16927)). `logprobs: true` without `top_logprobs` returns only the sampled token, and a positive `top_logprobs` without `logprobs: true`, or a negative, boolean, or non-integer value, returns HTTP 400.

  > **Migrate:** Send `logprobs: true` with any positive `top_logprobs`, set `top_logprobs` explicitly to receive alternatives, and remove `DYN_SGL_ALLOW_TOP_LOGPROBS` from deployments.

<span className="dynref-badge dynref-badge--red">Removed</span> **Removed the TensorRT-LLM AutoDeploy backend**, which TensorRT-LLM `v1.3.0rc29` deleted upstream with no replacement ([#15418](https://github.com/ai-dynamo/dynamo/pull/15418)). PyTorch is now the only TensorRT-LLM backend, and `backend: _autodeploy` raises a clear error.

  > **Migrate:** Remove `backend: _autodeploy` from TensorRT-LLM extra engine arguments.

<span className="dynref-badge dynref-badge--red">Removed</span> **Removed the `dynamo.mocker._worker` compatibility module** that v1.5.x retained for existing configurations ([#14209](https://github.com/ai-dynamo/dynamo/pull/14209)).

  > **Migrate:** Launch live Mocker workers with `python3 -m dynamo.mocker`.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **Deprecated `DYN_ENABLE_EXPERIMENTAL_PARSERS_V2`** in favor of `DYN_PARSER_VERSION` ([#14950](https://github.com/ai-dynamo/dynamo/pull/14950)). The old variable still works with a warning, and a value that conflicts with `DYN_PARSER_VERSION` stops startup. The frontend checks both variables at startup (`run_input`); `dynamo-runtime` no longer does, so a worker or sidecar that does not run the frontend ignores a bad value. `RuntimeConfig::validate_parser_environment`, `dynamo_runtime::config::ParserVersion` and `dynamo_runtime::config::selected_parser_version` moved to `dynamo_frontend_protocols::parser_version`.

  > **Migrate:** Replace `DYN_ENABLE_EXPERIMENTAL_PARSERS_V2=1` with `DYN_PARSER_VERSION=2`, or leave both unset to use each model family's default.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **Deprecated component `minAvailable`** in favor of native provider overrides, `value.spec.minAvailable` for standalone cliques and `value.minAvailable` for scaling groups ([#15903](https://github.com/ai-dynamo/dynamo/pull/15903)).

  > **Migrate:** Move component `minAvailable` settings into the matching provider override.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **Deprecated the Router scoring and selection flags** in favor of `--router-policy-config`, including the six scoring flags, `--load-aware`, the prefill and decode selection and queue-threshold flags, and their environment variables such as `DYN_SHARED_CACHE_MULTIPLIER` ([#15202](https://github.com/ai-dynamo/dynamo/pull/15202)). They are slated for removal in Dynamo v1.7.0.

  > **Migrate:** Move these settings into the policy YAML passed to `--router-policy-config`.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **Deprecated `--publish-events-and-metrics`** for TensorRT-LLM workers in favor of `--publish-kv-events` and `--publish-metrics` ([#12162](https://github.com/ai-dynamo/dynamo/pull/12162)). The combined flag works for one more release.

  > **Migrate:** Replace it with one or both of the split flags.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **Deprecated the legacy worker names in DynamoGraphDeploymentRequest overrides** (`VllmWorker`, `VllmPrefillWorker`, `VllmDecodeWorker`, and the matching SGLang and TensorRT-LLM names) ([#9848](https://github.com/ai-dynamo/dynamo/pull/9848)).

  > **Migrate:** Target `worker`, `prefill`, and `decode` in DGDR overrides.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **Deprecated the `gb200_sxm` GPU SKU** in DGDR v1beta1 in favor of `gb200` ([#15711](https://github.com/ai-dynamo/dynamo/pull/15711)).

  > **Migrate:** Set `spec.hardware.gpuSku: gb200`.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **Deprecated the `planner.powerAwareness.enabled` Helm value** ([#14671](https://github.com/ai-dynamo/dynamo/pull/14671)). The Planner service account now always receives namespace-level `pods/list` permission, and power awareness is controlled by `enable_power_awareness` in the Planner configuration.

  > **Migrate:** Remove the value from your Helm values file.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **Deprecated the doubled `DYN_HISTOGRAM_DYN_METRICS_*` variable names**, which still work but log a warning ([#14514](https://github.com/ai-dynamo/dynamo/pull/14514)).

  > **Migrate:** Use the documented `DYN_METRICS_*` names.

<a id="v151"></a>

## v1.5.1 — Oct 6, 2026

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Media fetches through an ambient HTTP proxy now require `DYN_MM_TRUST_EGRESS_PROXY=1`** ([#14474](https://github.com/ai-dynamo/dynamo/pull/14474)).

  > **Migrate:** Set `DYN_MM_TRUST_EGRESS_PROXY=1` on workers that fetch request media through a proxy. Without it, a policy-checked media fetch that would route through a proxy is refused. Direct fetches, including hosts listed in `NO_PROXY`, are unaffected, and the check does not run under `DYN_MM_ALLOW_INTERNAL=1`.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **SGLang image-diffusion and video-generation workers accept local `input_reference` files only from the directory named by `DYN_MM_LOCAL_PATH`** ([#14435](https://github.com/ai-dynamo/dynamo/pull/14435)).

  > **Migrate:** Set `DYN_MM_LOCAL_PATH` to the directory that holds local reference files. Previously any local path was accepted.

<a id="v150"></a>

## v1.5.0 — Sep 18, 2026

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **KVBM (KV Block Manager) is deprecated in v1.5.0 and removal is targeted for v1.7.0; the `kvbm` wheel and the vLLM KVBM launch and deploy examples ship unchanged for this release**.

  > **Migrate:** Use the engine's native KV offloading for host and disk tiering. Cross-node KV cache sharing is the scope of the separate, early-stage KV Cache Runner (KVCR) project, which does not replace KVBM.

<span className="dynref-badge dynref-badge--red">Removed</span> **CRD storage version promoted from v1alpha1 to v1beta1, with examples and Profiler output moving with it** ([#11904](https://github.com/ai-dynamo/dynamo/pull/11904), [#12375](https://github.com/ai-dynamo/dynamo/pull/12375), [#12506](https://github.com/ai-dynamo/dynamo/pull/12506)).

  > **Migrate:** Upgrade the operator so the built-in CRD migrator converts stored objects.

<span className="dynref-badge dynref-badge--red">Removed</span> **v1alpha1 admission webhook endpoints removed, and DGD and DCD validation served only at v1beta1 paths** ([#11177](https://github.com/ai-dynamo/dynamo/pull/11177)).

  > **Migrate:** Update any custom Validating/MutatingWebhookConfiguration (not managed by the bundled Helm chart) to point at the v1beta1 DGD admission paths with apiVersions: [v1beta1].

<span className="dynref-badge dynref-badge--red">Removed</span> **Go EPP removed, and the Rust EPP shipped inside the Frontend image is the default Endpoint Picker** ([#11355](https://github.com/ai-dynamo/dynamo/pull/11355)).

  > **Migrate:** Update EPP deployment manifests and flags to the Rust EPP (LW-EPP) contract.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **`eppConfig` deprecated; it remains honored so a `DynamoGraphDeployment` pinned to a 1.4 Go EPP image keeps working after the Operator upgrade** ([#11355](https://github.com/ai-dynamo/dynamo/pull/11355)).

  > **Migrate:** Omit `eppConfig` to use the Rust EPP; the field goes away with the Go EPP contract in a later release.

<span className="dynref-badge dynref-badge--red">Removed</span> **Dynamo Snapshot moved to a standalone operator, removing the bundled chart, PodSnapshot CRDs, and reconciliation from Dynamo Operator** ([#13177](https://github.com/ai-dynamo/dynamo/pull/13177)).

  > **Migrate:** Snapshot v0.1.0 now installs as its own operator from `oci://ghcr.io/ai-dynamo/snapshot/snapshot:0.1.0`. For evaluation, the Dynamo platform chart can install it as a subchart with `global.snapshot.install=true`, which is off by default. For production, install the Snapshot chart separately before upgrading Dynamo Operator, then set `checkpoint.enabled=true` on the operator to turn checkpoint and restore back on.

<span className="dynref-badge dynref-badge--red">Removed</span> **DynamoCheckpoint CRD, its Helm values, and `DYN_SNAPSHOT_RESTORE_STANDBY` removed, and `checkpointRef` now names a PodSnapshot** ([#14076](https://github.com/ai-dynamo/dynamo/pull/14076)).

  > **Migrate:** Delete legacy DynamoCheckpoint resources, create PodSnapshot resources through the Snapshot operator, and point `checkpointRef` at the PodSnapshot.

<span className="dynref-badge dynref-badge--red">Removed</span> **Unified-backend entry point and logits-processing adapters removed from the SGLang and vLLM workers** ([#12792](https://github.com/ai-dynamo/dynamo/pull/12792)).

  > **Migrate:** Drop the unified-backend flag from SGLang/vLLM launch commands and use the standard worker invocation shown in the updated CLI templates.

<span className="dynref-badge dynref-badge--red">Removed</span> **AIConfigurator renamed to AISimulate: aiconfigurator wheels replaced by the `aisimulate` package, and the `python -m dynamo.replay` CLI removed** ([#13665](https://github.com/ai-dynamo/dynamo/pull/13665)).

  > **Migrate:** Install the consolidated `aisimulate` wheel/`aisimulate-core` crate instead of the separate `aiconfigurator` packages (compatibility import namespaces ship inside the AISimulate wheel).

<span className="dynref-badge dynref-badge--red">Removed</span> **Planner performance-model and Mocker engine bindings removed from `dynamo._core`** ([#12454](https://github.com/ai-dynamo/dynamo/pull/12454), [#12446](https://github.com/ai-dynamo/dynamo/pull/12446), [#12525](https://github.com/ai-dynamo/dynamo/pull/12525)).

<span className="dynref-badge dynref-badge--red">Removed</span> **Offline replay API returns a single `ReplayReport`, `--report-jsonl` renamed to `--per-request-jsonl`, and per-request capture is opt-in** ([#12363](https://github.com/ai-dynamo/dynamo/pull/12363)).

  > **Migrate:** Update replay invocations/scripts to pass `--per-request-jsonl` instead of `--report-jsonl`.

<span className="dynref-badge dynref-badge--red">Removed</span> **SGLang `call_tokenizer_manager` passthrough route and `RLMixin` export removed** ([#12246](https://github.com/ai-dynamo/dynamo/pull/12246)).

  > **Migrate:** Declare each needed tokenizer-manager or engine method explicitly with `--engine-route` (or `DYN_SGLANG_ENGINE_ROUTES`) and call the configured `/engine/<path>` instead of the generic `call_tokenizer_manager` endpoint.

<span className="dynref-badge dynref-badge--red">Removed</span> **PodSnapshot capture target now comes from the required `PodReference.Containers` field instead of a pod annotation** ([#12068](https://github.com/ai-dynamo/dynamo/pull/12068)).

  > **Migrate:** Update the PodSnapshot/PodSnapshotContent CRDs and add exactly one entry to spec.source.podRef.containers in any hand-authored manifests, otherwise admission rejects them.

<span className="dynref-badge dynref-badge--red">Removed</span> **GMS Snapshot feature gate removed, and IntraPod Snapshot enabled by default under the Checkpoint gate and unsupported combinations rejected** ([#12685](https://github.com/ai-dynamo/dynamo/pull/12685)).

  > **Migrate:** Remove the GMS Snapshot feature-gate setting from your operator Helm values/args.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **Automatic tokenizer fallback to Hugging Face is deprecated and will stop being the default** ([#12923](https://github.com/ai-dynamo/dynamo/pull/12923)).

  > **Migrate:** Set --no-tokenizer-fallback or DYN_TOKENIZER_FALLBACK=false to adopt the future behavior now, and ensure your model's tokenizer.json is supported by the selected backend.

<span className="dynref-badge dynref-badge--red">Removed</span> **Removed `nsRestorePath` snapshot config/Helm value** ([#12626](https://github.com/ai-dynamo/dynamo/pull/12626)).

  > **Migrate:** Delete any `nsRestorePath` setting from snapshot chart values/config.

<span className="dynref-badge dynref-badge--red">Removed</span> **Shared AWS EFA Kustomize components removed in favor of instance-type template selections** ([#13125](https://github.com/ai-dynamo/dynamo/pull/13125)).

  > **Migrate:** Update overlays that referenced the aws-efa-p8d8/p8d16/p16d16 shared Components to select the new instance-type template (e.g. templates/aws-efa/p5.48xlarge) or the local components/efa Component.

<span className="dynref-badge dynref-badge--red">Removed</span> **Legacy Nemotron-3-Ultra Day-0 recipe manifests replaced by Refresh profile paths without the `nvcr-secret` imagePullSecret** ([#13226](https://github.com/ai-dynamo/dynamo/pull/13226)).

  > **Migrate:** Update any references/automation pointing at the old Day-0 recipe directories to the corresponding new Refresh profile paths (SKU + context + serving shape).

<span className="dynref-badge dynref-badge--red">Removed</span> **Qwen3.8-2.4T-A95B recipe renamed with an `-fp8` suffix, changing the served model name and weight cache key** ([#13265](https://github.com/ai-dynamo/dynamo/pull/13265)).

  > **Migrate:** Re-run the model-download Job to fetch Qwen/Qwen3.8-2.4T-A95B-FP8 and update any client requests to use the new served model name.

<span className="dynref-badge dynref-badge--red">Removed</span> **DeepSeek-V4 model-download manifest split and renamed, and the default downloaded checkpoint is now FP8** ([#13034](https://github.com/ai-dynamo/dynamo/pull/13034)).

  > **Migrate:** Apply the SKU-specific manifest (model-download-fp8.yaml for H200/most variants, model-download-nvfp4.yaml for B200 agentic variants) instead of the removed model-download.yaml, and update any references to the old Job name.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Guided tool calls stream incrementally by default instead of a single terminal chunk** ([#12576](https://github.com/ai-dynamo/dynamo/pull/12576)).

  > **Migrate:** Clients that assumed a single complete tool-call chunk must accumulate incremental tool-call argument deltas, or set DYN_ENABLE_GUIDED_TOOL_STREAMING=0 to restore buffering.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Over-context requests rejected before streaming, and an omitted `max_tokens` now derives from the engine-published TokenBudget** ([#12092](https://github.com/ai-dynamo/dynamo/pull/12092)).

  > **Migrate:** Update clients and retry/monitoring logic to handle a non-200 HTTP client error for over-context requests instead of an inline streamed error.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Thinking/reasoning controls resolved once with new precedence and written to all three template keys** ([#11739](https://github.com/ai-dynamo/dynamo/pull/11739)).

  > **Migrate:** If you relied on the previous per-backend resolution or on only `enable_thinking` being set, drop manual chat_template_args thinking overrides and rely on the documented precedence order.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Gemma 4 reasoning parsing now requires explicit enable_thinking=true** ([#13061](https://github.com/ai-dynamo/dynamo/pull/13061)).

  > **Migrate:** Set `chat_template_args: {"enable_thinking": true}` in requests to Gemma 4 models to keep receiving parsed reasoning_content.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Embedding tokenization adds special tokens by default and moves to the worker, with Frontend tokenization opt-in** ([#12157](https://github.com/ai-dynamo/dynamo/pull/12157)).

  > **Migrate:** Set `add_special_tokens: false` on embedding requests or export DYN_EMBEDDING_TOKENIZATION_ADD_SPECIAL_TOKENS=false to keep the previous tokenization behavior.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **vLLM encode worker embedding cache now disabled by default (gated on --multimodal-embedding-cache-capacity-gb)** ([#14452](https://github.com/ai-dynamo/dynamo/pull/14452)).

  > **Migrate:** Set --multimodal-embedding-cache-capacity-gb to a positive value to keep embedding caching in the vLLM encode worker.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **DGD, DCD, and DGDR admission requires a main container image, and a non-semver image tag (digest, custom build tag, or `:latest`) requires `runtimeVersionOverride`** ([#10494](https://github.com/ai-dynamo/dynamo/pull/10494)).

  > **Migrate:** Set the main container image on every component (`spec.components[*].podTemplate.spec.containers[name=main].image` in v1beta1, `spec.services.<name>.extraPodSpec.mainContainer.image` in v1alpha1) and add `runtimeVersionOverride: "<X.Y.Z>"` wherever the image tag is not a semantic version, including a DGDR whose `spec.image` is not. The checks are ratcheted: an unchanged existing component stays admissible, but adding or changing an image applies them, so set the override in the same update that changes the tag. Full details are in the [platform chart upgrading notes](https://github.com/ai-dynamo/dynamo/blob/release/1.5.0/deploy/helm/charts/platform/README.md#-upgrading-notes).

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **runtimeVersionOverride now participates in worker hash and can trigger rollouts** ([#12633](https://github.com/ai-dynamo/dynamo/pull/12633)).

  > **Migrate:** Before upgrading, ensure runtimeVersionOverride matches the image's actual runtime version and expect a one-time worker rollout when the resolved version (>=1.5.0) changes.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Worker canary health checks enabled by default in operator-rendered pods** ([#11083](https://github.com/ai-dynamo/dynamo/pull/11083)).

  > **Migrate:** Set DYN_HEALTH_CHECK_ENABLED=false explicitly in the worker container env if you need the previous behavior.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Worker liveness probe failureThreshold default raised from 1 to 3 for runtime >= 1.5.0** ([#13512](https://github.com/ai-dynamo/dynamo/pull/13512)).

  > **Migrate:** No action needed unless you rely on immediate restart on first liveness failure.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **`nvidia.com/workload-provider` is persisted and immutable, with no fallback to the Component provider when Grove is unavailable** ([#12942](https://github.com/ai-dynamo/dynamo/pull/12942)).

  > **Migrate:** To change the workload provider of an existing DynamoGraphDeployment, delete and recreate the DGD instead of toggling nvidia.com/enable-grove or the Grove feature gate.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Elastic-EP components require an explicit container command, and single-pod components start a Ray head and inject `POD_IP` and `VLLM_DP_M*`** ([#12943](https://github.com/ai-dynamo/dynamo/pull/12943)).

  > **Migrate:** If you set --enable-elastic-ep on a single-pod component and relied on it being a no-op, remove the flag.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **componentType/type fields are now immutable after being set** ([#13763](https://github.com/ai-dynamo/dynamo/pull/13763)).

  > **Migrate:** Delete and recreate the DynamoComponentDeployment/DynamoGraphDeployment (or component) instead of editing its componentType/type field in place.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **vLLM STORAGE KV events now indexed on the Disk tier, and REMOTE or unknown-locality events dropped** ([#11571](https://github.com/ai-dynamo/dynamo/pull/11571)).

  > **Migrate:** Expect STORAGE offload prefixes to be scored via the Disk tier and non-local (REMOTE/unknown locality) KV events to be ignored.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **`DYN_USE_KV_EVENTS` renamed to `DYN_ROUTER_USE_KV_EVENTS` (alias kept), and previously ignored `DYN_*` Router env vars now honored** ([#13840](https://github.com/ai-dynamo/dynamo/pull/13840)).

  > **Migrate:** Switch to DYN_ROUTER_USE_KV_EVENTS.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **DYN_RUNTIME_NUM_WORKER_THREADS / DYN_RUNTIME_MAX_BLOCKING_THREADS now actually apply to the runtime serving traffic** ([#13849](https://github.com/ai-dynamo/dynamo/pull/13849)).

  > **Migrate:** Re-check any explicit DYN_RUNTIME_NUM_WORKER_THREADS / DYN_RUNTIME_MAX_BLOCKING_THREADS values (and unset ones relying on the old per-CPU/512 sizing) since they now change frontend thread counts and concurrency.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **EPP replica sync validates `POD_IP` at config-parse time and no longer resolves the port from the `replica-agg` Service port** ([#13811](https://github.com/ai-dynamo/dynamo/pull/13811)).

  > **Migrate:** Ensure every EPP replica binds the same replica-sync port (9092 by default) and set DYN_EPP_REPLICA_SYNC_PORT if your existing `replica-agg` targetPort differed.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Standalone router --endpoint namespace now overridden by DYN_NAMESPACE / worker suffix** ([#12160](https://github.com/ai-dynamo/dynamo/pull/12160)).

  > **Migrate:** If you relied on the namespace embedded in --endpoint, unset/align DYN_NAMESPACE and DYN_NAMESPACE_WORKER_SUFFIX so the router resolves workers in the intended namespace.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Unsupported tool_call_parser names now rejected at model registration** ([#13828](https://github.com/ai-dynamo/dynamo/pull/13828)).

  > **Migrate:** Set --tool-call-parser (or tool_call_parser in runtime config) to one of the parser names listed in the new validation error message before upgrading.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **tool_call arguments auto-normalized to JSON object for glm47 tool_call_parser** ([#12332](https://github.com/ai-dynamo/dynamo/pull/12332)).

  > **Migrate:** If you rely on the raw JSON-string form of historical tool_call arguments with the glm47 tool_call_parser, explicitly set tool_call_arguments_format: json_string in the model runtime config.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Snapshot saver/loader CLI without --device now fans out to all visible GPUs** ([#13301](https://github.com/ai-dynamo/dynamo/pull/13301)).

  > **Migrate:** Pass an explicit --device N to retain single-process behavior.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Planner Prometheus requests now time out after 10s and no longer retry** ([#13245](https://github.com/ai-dynamo/dynamo/pull/13245)).

  > **Migrate:** If your Prometheus endpoint is slow, raise the limit via DYN_PLANNER_PROMETHEUS_REQUEST_TIMEOUT_SECONDS or metric_pulling_prometheus_request_timeout_seconds, and expect failed queries to no longer be retried within a collection cycle.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Profiler-generated vLLM worker args no longer pin --max-model-len, and naive fallback now sizes from declared workload isl/osl** ([#14205](https://github.com/ai-dynamo/dynamo/pull/14205)).

  > **Migrate:** Re-run the profiler and, if a specific context length is required, set --max-model-len explicitly via DGD overrides since the generated config no longer pins it.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **JPEG decoding switches to libjpeg-turbo by default when libturbojpeg is present** ([#11157](https://github.com/ai-dynamo/dynamo/pull/11157)).

  > **Migrate:** Set DYN_MM_ENABLE_LIBJPEG=0 to keep the previous pure-Rust image::ImageReader JPEG decode path (pixel output may differ slightly from TurboJPEG).

<a id="v140"></a>

## v1.4.0 — Aug 14, 2026

51 entries — 43 behavioral changes, 8 deprecated and removed.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Router queueing disabled by default (--router-queue-threshold default removed)** ([#11599](https://github.com/ai-dynamo/dynamo/pull/11599)).

  > **Migrate:** Explicitly set --router-queue-threshold=16.0 (or DYN_ROUTER_QUEUE_THRESHOLD=16.0) to keep the previous queueing behavior.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **DYN_SELF_HOST_METADATA now defaults to ON** ([#11417](https://github.com/ai-dynamo/dynamo/pull/11417)).

  > **Migrate:** Set DYN_SYSTEM_PORT (e.g. 9090) on workers to enable self-hosted MDC serving, or set DYN_SELF_HOST_METADATA=0 to restore the previous shared-storage behavior.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Frontend no longer honors truncation config baked into tokenizer.json** ([#11792](https://github.com/ai-dynamo/dynamo/pull/11792)).

  > **Migrate:** If you relied on tokenizer.json's baked-in truncation to shorten long prompts, truncate client-side or set an explicit context/length limit, since the Frontend now errors on over-length prompts instead of clipping them.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Session affinity now falls back to agent session headers when x-dynamo-session-id is absent** ([#11677](https://github.com/ai-dynamo/dynamo/pull/11677)).

  > **Migrate:** Clients sending agent session headers (e.g. Claude Code/Codex/OpenCode) will now be pinned to a worker; omit those headers or set an explicit x-dynamo-session-id if the previous non-affinity routing is desired.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Multimodal load sites no longer force trust_remote_code=True** ([#10738](https://github.com/ai-dynamo/dynamo/pull/10738)).

  > **Migrate:** Enable trust-remote-code on the engine (vLLM/SGLang --trust-remote-code, TensorRT-LLM extra_engine_args trust_remote_code: true, or --trust-remote-code for the trtllm mm_router_worker example) when serving multimodal models that require custom remote code.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Policy classes without a busy threshold no longer fall back to 16.0** ([#11599](https://github.com/ai-dynamo/dynamo/pull/11599)).

  > **Migrate:** Add an explicit numeric queue threshold to each policy class in the policy-config YAML to retain queueing.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Direct dispatch now bypasses local worker inhibition** ([#11993](https://github.com/ai-dynamo/dynamo/pull/11993)).

  > **Migrate:** Remove the worker through service discovery if you depended on inhibited workers being skipped for direct-routed requests; direct dispatch does not consult the local inhibition set.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Decode workers now advertise local indexer support** ([#12084](https://github.com/ai-dynamo/dynamo/pull/12084)).

  > **Migrate:** If decode workers should not advertise a local indexer, explicitly disable enable_local_indexer for those workers.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **init_weights_update_group now bounded by 30s watchdog that terminates the worker** ([#11418](https://github.com/ai-dynamo/dynamo/pull/11418)).

  > **Migrate:** If your RL weight-update rendezvous can take longer than 30 seconds, set DYN_RL_INIT_WEIGHTS_TIMEOUT_S to a larger value on the vLLM worker.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **TensorRT-LLM video_url now enforced through shared SSRF/URL validation policy** ([#12002](https://github.com/ai-dynamo/dynamo/pull/12002)).

  > **Migrate:** Set DYN_MM_ALLOW_INTERNAL=1 if you rely on internal/private/plaintext-HTTP video URLs with the TensorRT-LLM backend, otherwise switch to HTTPS public URLs.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Omitted/string thinking values now normalized; omitted thinking treated as enabled for kimi_k25 reasoning parsing** ([#11653](https://github.com/ai-dynamo/dynamo/pull/11653)).

  > **Migrate:** If you relied on Kimi post-tool output arriving in `content` (including the `</think>` marker) or on string values like "false" being treated as truthy, set `chat_template_kwargs.thinking` explicitly and read reasoning from `reasoning_content`.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Tokenizer cache byte budget default increased** ([#11078](https://github.com/ai-dynamo/dynamo/pull/11078)).

  > **Migrate:** Explicitly set DYN_TOKENIZER_CACHE_BYTES=52428800 to keep the previous 50 MiB budget.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **EPP default RUST_LOG changed from debug/kv_router=trace to info** ([#11550](https://github.com/ai-dynamo/dynamo/pull/11550)).

  > **Migrate:** Explicitly set RUST_LOG=debug,dynamo_llm::kv_router=trace on the EPP component if verbose KV-router trace logging is still required.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Monitoring scripts now target dynamo-system namespace by default instead of dynamo** ([#10771](https://github.com/ai-dynamo/dynamo/pull/10771)).

  > **Migrate:** If your dynamo-platform release is installed in the 'dynamo' namespace, export DYNAMO_NAMESPACE=dynamo before running setup-monitoring.sh or cleanup-monitoring.sh.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **arrivalIntervalMs default changed from 0.0 to None** ([#12062](https://github.com/ai-dynamo/dynamo/pull/12062)).

  > **Migrate:** Explicitly set arrivalIntervalMs (or another arrival controller) instead of relying on the previous 0.0 default and its implicit 1 ms fallback.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Event-plane subjects/keys are now endpoint-scoped with no backward-compatible fallback** ([#11841](https://github.com/ai-dynamo/dynamo/pull/11841)).

  > **Migrate:** Upgrade all workers, routers, and planner/consumer components together; mixed old/new versions will not see each other's events.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Embedding worker now returns pooled, L2-normalized vectors instead of per-token hidden states** ([#10248](https://github.com/ai-dynamo/dynamo/pull/10248)).

  > **Migrate:** Update any client code that depended on the previous variable-length, un-normalized embedding payload to expect a single fixed-dimension normalized vector per input.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Audit subsystem migrated into request trace** (`"log_type":"audit"` records and the `"Audit sinks ready"` readiness marker -> records carrying `"schema":"dynamo.request.trace.v1"` and the `"Request trace sinks ready"` marker). Payload logging is unified under the request-trace pipeline and the standalone audit module is gone ([#9390](https://github.com/ai-dynamo/dynamo/pull/9390), [#11180](https://github.com/ai-dynamo/dynamo/pull/11180)).

  > **Migrate:** Update log pipelines that match on the `"Audit sinks ready"` marker or the `"log_type":"audit"` field to the new marker and the `"schema":"dynamo.request.trace.v1"` field. The `DYN_AUDIT_*` environment variables are still honored as legacy aliases of their request-trace replacements (for example `DYN_AUDIT_SINKS` -> `DYN_REQUEST_TRACE_SINKS`, `DYN_AUDIT_FORCE_LOGGING` -> `DYN_REQUEST_TRACE_RECORDS=request_payload`); move configuration to the new names.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **`dimensions` on /v1/embeddings now validated by vLLM pooler; requires Matryoshka-declared models** ([#10248](https://github.com/ai-dynamo/dynamo/pull/10248)).

  > **Migrate:** Launch embedding workers for non-Matryoshka models (e.g. Qwen3-Embedding) with `--hf-overrides '{"is_matryoshka": true}'` if clients send the `dimensions` parameter.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **max_tokens: 0 now rejected with HTTP 400 on /v1/chat/completions** ([#11394](https://github.com/ai-dynamo/dynamo/pull/11394)).

  > **Migrate:** Send max_tokens >= 1 (or use max_completion_tokens) on /v1/chat/completions requests instead of 0.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Nested chat_template inside chat_template_args/kwargs now rejected with 400** ([#11755](https://github.com/ai-dynamo/dynamo/pull/11755)).

  > **Migrate:** Stop sending `chat_template` inside `chat_template_args`/`chat_template_kwargs`; configure the chat template server-side instead.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Bundled NATS subchart disabled by default** ([#11951](https://github.com/ai-dynamo/dynamo/pull/11951)).

  > **Migrate:** Set --set global.nats.install=true (or configure dynamo-operator.natsAddr for external NATS) if your deployment relies on NATS transports, otherwise NATS resources and the NATS_SERVER env var are removed on upgrade.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Grove subchart/API dependency now requires v0.1.0-alpha.11 or later; v1.4.0 ships v0.1.0-alpha.12-rc1 (ClusterTopologyBinding API required)** ([#8225](https://github.com/ai-dynamo/dynamo/pull/8225)).

  > **Migrate:** Upgrade externally-installed Grove to >= v0.1.0-alpha.11 in lockstep with Dynamo, since older Grove releases using the ClusterTopology API are no longer compatible.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Namespace-restricted installs must set dynamo-operator.upgradeCRD=false** ([#11689](https://github.com/ai-dynamo/dynamo/pull/11689)).

  > **Migrate:** Set `--set dynamo-operator.upgradeCRD=false` for namespace-restricted installations and rely on the cluster-wide Operator for CRDs.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Snapshot chart init container now sets imagePullPolicy explicitly (default Always)** ([#10864](https://github.com/ai-dynamo/dynamo/pull/10864)).

  > **Migrate:** If you override daemonset.initContainer.image with a pinned tag and rely on cached images, set daemonset.initContainer.imagePullPolicy: IfNotPresent in your values file.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Dev-pod script ConfigMap must now include managed_state.py key** ([#9790](https://github.com/ai-dynamo/dynamo/pull/9790)).

  > **Migrate:** Add a managed_state.py key to the power-agent dev-pod script ConfigMap before upgrading to chart 1.3.0, per templates/dev-pod.yaml header.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Tokenizer L1 prefix cache now enabled by default** ([#11078](https://github.com/ai-dynamo/dynamo/pull/11078)).

  > **Migrate:** Set `DYN_TOKENIZER_CACHE=0` to restore the previous disabled-by-default tokenizer cache behavior.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **New required env var DYN_EPP_TOKENIZER_PROTOCOL for standalone EPP** ([#11827](https://github.com/ai-dynamo/dynamo/pull/11827)).

  > **Migrate:** Set `DYN_EPP_TOKENIZER_PROTOCOL=vllm-render` in existing standalone EPP deployments, otherwise config parsing fails at startup.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **New required env var DYN_EPP_TOKENIZER_SERVICE_URL for standalone EPP** ([#11827](https://github.com/ai-dynamo/dynamo/pull/11827)).

  > **Migrate:** Set `DYN_EPP_TOKENIZER_SERVICE_URL` to the vLLM render endpoint base URL; validation rejects empty or non-absolute URLs.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **HTTP header capture in trace records is an explicit fail-closed allowlist**: request headers appear in `request_payload` records only when named in `DYN_REQUEST_TRACE_HTTP_HEADER_CAPTURE_LIST`; when the variable is unset or empty, no headers are captured ([#11386](https://github.com/ai-dynamo/dynamo/pull/11386)).

  > **Migrate:** Set `DYN_REQUEST_TRACE_HTTP_HEADER_CAPTURE_LIST` to the comma-separated header names you need recorded. Captured values are unredacted, so avoid allowlisting credential-bearing headers.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **DYN_HTTP_OVERLOAD_STATUS_CODE no longer accepts informational (1xx) status codes** ([#12738](https://github.com/ai-dynamo/dynamo/pull/12738)).

  > **Migrate:** If `DYN_HTTP_OVERLOAD_STATUS_CODE` is set to a 1xx value, change it to a final status code in 200-999 (e.g. 503) or rely on the 529 default.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Decode workers no longer suppress KV event publishing** ([#12084](https://github.com/ai-dynamo/dynamo/pull/12084)).

  > **Migrate:** To keep KV event publishing off on decode workers, omit --kv-events-config (or disable prefix caching / set enable_kv_cache_events=false) instead of relying on decode mode.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **`--tag` default changed from single `weights` tag to all production GMS tags** ([#11285](https://github.com/ai-dynamo/dynamo/pull/11285)).

  > **Migrate:** Pass `--tag weights` explicitly to `python -m gpu_memory_service` if you rely on serving only the weights tag/socket.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **`--socket-path` now requires exactly one `--tag`** ([#11285](https://github.com/ai-dynamo/dynamo/pull/11285)).

  > **Migrate:** When using `--socket-path`, also pass a single `--tag <name>`.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Implicit 1 ms arrival-interval fallback removed from synthetic replay API/CLI** ([#12062](https://github.com/ai-dynamo/dynamo/pull/12062)).

  > **Migrate:** Pass one of --request-rate, --arrival-interval-ms, or --replay-concurrency (or the equivalent Python kwarg) when running synthetic replay.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **New --trust-remote-code flag (default off) in trtllm mm_router_worker example** ([#10738](https://github.com/ai-dynamo/dynamo/pull/10738)).

  > **Migrate:** Pass --trust-remote-code to the trtllm mm_router_worker example when the model requires custom remote code.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Python binding router_queue_threshold default changed to None** ([#11599](https://github.com/ai-dynamo/dynamo/pull/11599)).

  > **Migrate:** Pass router_queue_threshold=16.0 explicitly when constructing the router config to keep queueing enabled.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Missing media decoder now raises RuntimeError (MissingMediaDecoderError) instead of ValueError/ImportError** ([#12725](https://github.com/ai-dynamo/dynamo/pull/12725)).

  > **Migrate:** Update callers/handlers that catch ValueError (or expect a 4xx client error) for undecodable media to also catch MissingMediaDecoderError/RuntimeError, which now signals a deployment/decoder-configuration failure.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **load_vision_model / load_qwen_grid_params signatures gain trust_remote_code param with False default** ([#10738](https://github.com/ai-dynamo/dynamo/pull/10738)).

  > **Migrate:** Callers of these multimodal utility functions that rely on remote code must now pass trust_remote_code=True explicitly.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Synthetic WorkloadSpec now requires exactly one arrival controller** ([#12062](https://github.com/ai-dynamo/dynamo/pull/12062)).

  > **Migrate:** Update synthetic workload specs to set exactly one of concurrency, requestRate, or arrivalIntervalMs (remove redundant/duplicate arrival controllers).

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Chart 1.3.0 requires agent image v1.2.0 or newer** ([#9790](https://github.com/ai-dynamo/dynamo/pull/9790)).

  > **Migrate:** Re-pin image.tag (or image.digest) to the v1.2.0 agent image; older images lack managed_state.py and CrashLoop with ModuleNotFoundError.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Unresolved GMS extraClientContainers names now rejected by admission and reconcile** ([#12580](https://github.com/ai-dynamo/dynamo/pull/12580)).

  > **Migrate:** Update DynamoGraphDeployment/DynamoComponentDeployment manifests so every experimental.gpuMemoryService.extraClientContainers entry matches a unique container name declared in podTemplate.spec.containers before upgrading the Operator.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **C API now requires an explicit endpoint name** ([#11841](https://github.com/ai-dynamo/dynamo/pull/11841)).

  > **Migrate:** Update C API callers to pass the endpoint name explicitly instead of relying on the implicit serving endpoint.

<span className="dynref-badge dynref-badge--red">Removed</span> **Removed the deprecated vLLM worker role flags** (`--is-prefill-worker` / `--is-decode-worker` -> `--disaggregation-mode`) ([#12089](https://github.com/ai-dynamo/dynamo/pull/12089)).

  > **Migrate:** Pass `--disaggregation-mode prefill` or `--disaggregation-mode decode` instead of the removed boolean flags.

<span className="dynref-badge dynref-badge--red">Removed</span> **Removed the deprecated multimodal worker flags** (`--multimodal-worker` / `--multimodal-encode-worker` -> `--enable-multimodal` with `--disaggregation-mode` / `--dedicated-mm-encoder`) across the vLLM, SGLang, and TensorRT-LLM backends; deprecated in v1.3.0 ([#11887](https://github.com/ai-dynamo/dynamo/pull/11887)).

  > **Migrate:** On vLLM and SGLang, replace the removed flags with `--enable-multimodal` plus the appropriate `--disaggregation-mode` / `--dedicated-mm-encoder` combination. On TensorRT-LLM, use `--modality multimodal`, which remains the supported path.

<span className="dynref-badge dynref-badge--red">Removed</span> **Removed bundled software video decoders from the runtime images**: H.264/H.265 video inputs decode in hardware via NVDEC ([#11836](https://github.com/ai-dynamo/dynamo/pull/11836)). Other codecs (or H.264/H.265 where NVDEC is unavailable) fail with an actionable error naming the missing package and installer command instead of decoding in software ([#12725](https://github.com/ai-dynamo/dynamo/pull/12725)).

  > **Migrate:** Grant containers the `video` NVIDIA driver capability for H.264/H.265 input, or install software decoders with `python -m dynamo.common.utils.install_media_decoders <vllm|sglang|trtllm>`.

<span className="dynref-badge dynref-badge--red">Removed</span> **Legacy DGDR Compatibility Retirement:** Stopped emitting legacy per-field `nvidia.com/dgdr-*` annotations during v1alpha1 to v1beta1 conversion, restoring v1alpha1-only profiling fields through typed API conversion instead ([#11531](https://github.com/ai-dynamo/dynamo/pull/11531)). The remaining read-only annotation compatibility layer and its fixtures moved into dedicated files ([#11598](https://github.com/ai-dynamo/dynamo/pull/11598)), and the legacy annotation readers were then removed, so conversion relies exclusively on the structural `nvidia.com/dgdr-spec` and `nvidia.com/dgdr-status` payloads ([#11663](https://github.com/ai-dynamo/dynamo/pull/11663)). Reworked worker hashing to converge lazily to v2, computing the v1alpha1 hash only for incomplete migrations and avoiding an Operator-upgrade-induced rollout for unchanged Dynamo 1.2 worker generations ([#11529](https://github.com/ai-dynamo/dynamo/pull/11529)).

  > **Migrate:** Read DGDR state from the structural `nvidia.com/dgdr-spec` and `nvidia.com/dgdr-status` annotations. The per-field `nvidia.com/dgdr-*` annotations are no longer emitted.

<span className="dynref-badge dynref-badge--red">Removed</span> **Unified Backend Engine Removal:** Removed the experimental per-backend unified backend engine implementations for vLLM, SGLang, and TensorRT-LLM in favor of the sidecar implementation ([#11831](https://github.com/ai-dynamo/dynamo/pull/11831)). The `--unified` launch flag, the unified serve configs, and the engine-specific tests are gone, while the Python `common/backend` and Rust `backend-common` interfaces remain for the sidecar path. The removal was backported to `release/1.4.0`, preserving the release-specific vLLM and Fern documentation structure and deleting the stale unified-backend docs ([#12862](https://github.com/ai-dynamo/dynamo/pull/12862)).

  > **Migrate:** Launch each backend through its standard entry point (`python -m dynamo.vllm`, `dynamo.sglang`, or `dynamo.trtllm`). The `--unified` flag no longer exists.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **Common backend interfaces are no longer a published integration surface**: the Rust `dynamo-backend-common` crate is not published for v1.4.0 (last published as 1.2.1). The crate and the Python `dynamo.common.backend` module remain in-tree solely for the in-development sidecar path following the unified backend engine removal ([#11831](https://github.com/ai-dynamo/dynamo/pull/11831)). Treat these interfaces as internal until the sidecar ships.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **Go-based EPP and `eppConfig` deprecated in favor of the Rust-based EPP**: the Rust ext-proc EPP introduced in v1.3.0 ([#8783](https://github.com/ai-dynamo/dynamo/pull/8783)) replaces the Go Endpoint Picker under `deploy/inference-gateway/epp` (built on gateway-api-inference-extension); the default does not change in v1.4.0. **Compatibility:** upgrading the Operator does not force migration. A `DynamoGraphDeployment` — existing or newly created — that keeps `eppConfig` set and its EPP image pinned to the 1.4 release line keeps the exact Go EPP Pod contract (CLI flags, config volume, Service selector) unchanged after an Operator upgrade.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **Namespace-restricted Operator mode deprecated**: the mode will be removed in a future release, so run the cluster-wide Operator instead. Namespace-restricted installs already depend on the cluster-wide Operator for CRDs (`dynamo-operator.upgradeCRD=false`).

<a id="v130"></a>

## v1.3.0 — Jul 20, 2026

{/* Count mirrors RELEASE_STATS["v1.3.0"].breaking (24); the v1.3.0 notes page renders it from the data via ReleaseHeader. Kept literal here — a bare MDX expression at paragraph start breaks the page compile. */}
24 entries — 14 behavioral changes, 10 deprecated and removed.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **CUDA 12 container images removed — CUDA 13 only** (`vLLM and SGLang runtime images shipped CUDA 12.9 and CUDA 13 variants` -> `CUDA 13 images only`).

  > **Migrate:** Move all deployments to the CUDA 13 runtime images before upgrading — the CUDA 12.9 variants are no longer published. The bare `vllm-runtime` / `sglang-runtime` / `tensorrtllm-runtime` tags now resolve to CUDA 13, with explicit `-cuda13` aliases on the same digest.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Multimodal now requires an explicit `--enable-multimodal` flag** (`--multimodal-worker / --multimodal-encode-worker` -> `--enable-multimodal (with --dedicated-mm-encoder / --disaggregation-mode)`); workers without the flag now raise a RuntimeError on multimodal requests instead of silently processing them as text-only ([#10680](https://github.com/ai-dynamo/dynamo/pull/10680)).

  > **Migrate:** Add `--enable-multimodal` (and `--dedicated-mm-encoder` for internal encode-worker topologies) to both prefill and decode workers so multimodal requests are accepted rather than rejected.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **`disaggregation-mode` default changed to `agg`; `prefill_and_decode` deprecated** (`--disaggregation-mode default 'prefill_and_decode' (DisaggregationMode.AGGREGATED)` -> `--disaggregation-mode default 'agg'; 'prefill_and_decode' deprecated, use 'pd'`) ([#10690](https://github.com/ai-dynamo/dynamo/pull/10690)).

  > **Migrate:** Use `--disaggregation-mode agg` for aggregated serving and `pd` for combined prefill+decode; legacy `prefill_and_decode` still works temporarily.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **GPU Memory Service (GMS) DRA now requires Kubernetes 1.34+** — GMS attaches GPUs to workers through the Kubernetes Dynamic Resource Allocation (DRA) API, which must now be the stable `resource.k8s.io/v1` (Kubernetes 1.34+) instead of the older 1.32+ API group; GMS errors if it is unavailable ([#9454](https://github.com/ai-dynamo/dynamo/pull/9454)).

  > **Migrate:** Upgrade the cluster to Kubernetes 1.34+ so `resource.k8s.io/v1` is available before using GMS `ResourceClaimTemplates`.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **GMS now wires GPUs into your declared client containers instead of a sidecar** — setting `enabled` used to start a GMS sidecar and swap the main container's GPUs for a DRA ResourceClaim; it now wires GPUs into the client containers you declare, and the operator no longer auto-creates `gms-loader`/`gms-saver` containers ([#9641](https://github.com/ai-dynamo/dynamo/pull/9641)).

  > **Migrate:** Because the operator no longer injects `gms-loader`/`gms-saver` containers automatically, list the containers that should use GMS-managed GPU memory yourself via `extraClientContainers` (and `checkpoint.job.gmsClientContainers` for checkpoint jobs).

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **GMS "shadow mode" is now enabled only with inter-pod failover** — shadow mode runs the GPU Memory Service alongside the live KV path for validation without serving from it; `DYN_VLLM_GMS_SHADOW_MODE=true` is now injected only when inter-pod failover is on, not for every standalone inter-pod GMS deployment ([#10378](https://github.com/ai-dynamo/dynamo/pull/10378)).

  > **Migrate:** If you rely on shadow mode with standalone inter-pod GMS, enable failover (`mode=interPod`) to restore `DYN_VLLM_GMS_SHADOW_MODE` injection.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Router backpressure defaults raised** — queue threshold `4.0 -> 16.0` and active-prefill-tokens threshold fraction `10.0 -> 64.0` ([#9547](https://github.com/ai-dynamo/dynamo/pull/9547)).

  > **Migrate:** Explicitly set `--router-queue-threshold=4.0` and `--active-prefill-tokens-threshold-frac=10.0` to retain the previous backpressure and prefill busy-detection behavior.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Removed the forced default of `--runner generate` in vLLM** (`runner defaults to "generate" when not explicitly set` -> `runner defaults to vLLM's own value (auto-detection)`) ([#9710](https://github.com/ai-dynamo/dynamo/pull/9710)).

  > **Migrate:** If you relied on the implicit `runner=generate` default, pass `--runner generate` explicitly.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Frontend nvext / admin-API master switches renamed to opt-out** (`DYN_ENABLE_FRONTEND_{NVEXT,ADMIN_API}` -> `DYN_DISABLE_*`) ([#11123](https://github.com/ai-dynamo/dynamo/pull/11123)).

  > **Migrate:** The `nvext` and frontend admin-API surfaces are now on by default; disable them with `DYN_DISABLE_FRONTEND_NVEXT` / `DYN_DISABLE_FRONTEND_ADMIN_API` instead of enabling with `DYN_ENABLE_*`.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Requests carrying `nvext.agent_context` are now rejected** — the `nvext` OpenAI-API extension no longer accepts the `agent_context` object (previously used to pass agent/trajectory identity); it is refused as an unknown field ([#10808](https://github.com/ai-dynamo/dynamo/pull/10808)).

  > **Migrate:** Stop sending `agent_context` in `nvext`; use trajectory identity headers instead.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **`spec.restart.id` on DGD create no longer triggers a restart (`Creating a DynamoGraphDeployment with spec.restart.id triggered an immediate restart` -> `spec.restart.id on initial creation is treated as already observed and does not trigger a restart`)** ([#10955](https://github.com/ai-dynamo/dynamo/pull/10955)).

  > **Migrate:** Create the DGD without `spec.restart`, then set `spec.restart.id` after creation to request a restart.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Snapshot Helm chart defaults changed for live worker checkpointing** — Dynamo checkpoints running workers with CRIU (Checkpoint/Restore In Userspace); the chart now defaults TCP socket handling to `tcpClose=false / tcpEstablished=true` and points the CRIU `libDir` at `/usr/local/lib/snapshot/criu-plugins` instead of leaving it empty ([#10727](https://github.com/ai-dynamo/dynamo/pull/10727)).

  > **Migrate:** To preserve prior behavior, set `config.tcpClose=true`, `config.tcpEstablished=false`, and `config.libDir=""` explicitly in your snapshot values.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **DGD Auto checkpoint identity and status changes** — the DynamoCheckpoint printer column is renamed `Hash -> CheckpointID` (`.status.identityHash` -> `.status.checkpointID`), Auto checkpoints are no longer reused across DGDs via identity hash (now scoped to the owning DGD/component generation), and Manual mode without `checkpointRef` or `identity` now fails fast instead of silently waiting ([#10177](https://github.com/ai-dynamo/dynamo/pull/10177)).

  > **Migrate:** Read `.status.checkpointID` (identityHash remains as a deprecated mirror), set `checkpointRef` to explicitly reuse a named DynamoCheckpoint, and provide `checkpointRef` or `identity` when using Manual mode.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Router `enforce-disagg` deprecated** ([#11295](https://github.com/ai-dynamo/dynamo/pull/11295)).

  > **Migrate:** Remove `enforce-disagg` from router configuration; disaggregated routing is selected through the standard router modes.

<span className="dynref-badge dynref-badge--red">Removed</span> **Removed the standalone `dynamo-gaie` Helm chart and gateway CRD install script for the inference gateway (EPP)** — the Endpoint Picker (EPP) inference-gateway extension now installs through the operator, so the standalone chart (`deploy/inference-gateway/standalone/helm/dynamo-gaie`) and the `install_gaie_crd_kgateway.sh` script are removed ([#10001](https://github.com/ai-dynamo/dynamo/pull/10001)).

  > **Migrate:** Move off the standalone EPP Helm chart to the operator-managed inference gateway path, and use `agentgateway` CRD installation instead of the removed `kgateway` install script.

<span className="dynref-badge dynref-badge--red">Removed</span> **Removed `clear_kv_blocks` endpoint and its router function** (`POST /clear_kv_blocks` and `pub fn clear_kv_blocks_router` removed) ([#10556](https://github.com/ai-dynamo/dynamo/pull/10556)).

  > **Migrate:** Stop calling the `/clear_kv_blocks` HTTP endpoint and remove any callers of `clear_kv_blocks_router`; both the endpoint and the function/module were deleted.

<span className="dynref-badge dynref-badge--red">Removed</span> **Removed `nvext.agent_context` and its session fields** (`nvext.agent_context` request-body field removed; `session_type_id` and `session_id` removed from AgentContext, leaving trajectory fields only) ([#10808](https://github.com/ai-dynamo/dynamo/pull/10808)).

  > **Migrate:** Remove `agent_context` from request bodies and supply trajectory identity via `x-dynamo-trajectory-id` / `x-dynamo-parent-trajectory-id` / `x-dynamo-trajectory-final` headers; only trajectory fields remain on AgentContext.

<span className="dynref-badge dynref-badge--red">Removed</span> **Removed sticky-session routing and its `nvext.session_control` surface** — session affinity (pinning a conversation's requests to one worker) is replaced by trajectory-based KV/radix cache tags; this drops `nvext.session_control`, the worker session-lifecycle endpoint, and the `StickySessionRouter / InMemoryAffinityStore / AffinityBinding / AffinityKind` Rust types ([#10214](https://github.com/ai-dynamo/dynamo/pull/10214)).

  > **Migrate:** Stop sending `nvext.session_control` and migrate to trajectory-based radix cache tags; sticky routing, the worker lifecycle RPC, and the sticky routing types are no longer available.

<span className="dynref-badge dynref-badge--red">Removed</span> **Removed `DYN_AGENT_TRACE` in favor of `DYN_REQUEST_TRACE`** (`DYN_AGENT_TRACE` -> `DYN_REQUEST_TRACE`) ([#10701](https://github.com/ai-dynamo/dynamo/pull/10701)).

  > **Migrate:** Set `DYN_REQUEST_TRACE=1` instead of `DYN_AGENT_TRACE`; agent-context enrichment now emits under the unified request-trace path.

<span className="dynref-badge dynref-badge--red">Removed</span> **vLLM ModelExpress weight loading moved behind a single `--load-format modelexpress`** — ModelExpress streams model weights to workers for faster startup; the split `mx-source`/`mx-target` load formats and the `--model-express-url` / `MODEL_EXPRESS_URL` setting are removed in favor of the plugin-owned `--load-format modelexpress` ([#10049](https://github.com/ai-dynamo/dynamo/pull/10049)).

  > **Migrate:** Switch vLLM deployments to `--load-format modelexpress` and rely on the ModelExpress vLLM plugin; stop relying on `--model-express-url` / `MODEL_EXPRESS_URL`.

<span className="dynref-badge dynref-badge--red">Removed</span> **Removed the diffusion-transformer data-parallel flag `--dit-dp-size`** — this TensorRT-LLM knob set the data-parallel degree for the DiT (Diffusion Transformer) image/video path; the flag and its `DYN_TRTLLM_DIT_DP_SIZE` env var are gone ([#10036](https://github.com/ai-dynamo/dynamo/pull/10036)).

  > **Migrate:** Remove `--dit-dp-size` and `DYN_TRTLLM_DIT_DP_SIZE` from your diffusion launch configuration.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **Deprecated per-backend multimodal flags (`--multimodal-worker` / `--multimodal-encode-worker` / `--modality multimodal`)** — superseded by a single `--enable-multimodal` plus `--disaggregation-mode` (with `--dedicated-mm-encoder` for internal encode workers); the old flags still work but emit deprecation warnings ([#10680](https://github.com/ai-dynamo/dynamo/pull/10680), [#10690](https://github.com/ai-dynamo/dynamo/pull/10690)).

  > **Migrate:** Switch to `--enable-multimodal` plus the appropriate `--disaggregation-mode` / `--dedicated-mm-encoder` combination.

<span className="dynref-badge dynref-badge--red">Removed</span> **Removed the GMS checkpoint `loader`/`saver` override structs** — instead of the built-in `gpuMemoryService.checkpoint.{loader,saver}` containers, declare your own GMS client containers via `extraClientContainers` / `checkpoint.job.gmsClientContainers` ([#9641](https://github.com/ai-dynamo/dynamo/pull/9641)).

  > **Migrate:** Replace the `gpuMemoryService.checkpoint.{loader,saver}` config with user-declared containers referenced via `extraClientContainers` / `checkpoint.job.gmsClientContainers`.

<span className="dynref-badge dynref-badge--red">Removed</span> **Fixed the misspelled Planner autoscaling key `decode_sacle_up_kv_rate`** — this SLA-Planner threshold governs when decode workers scale up under KV-cache pressure; the misspelled alias is removed in favor of the correct `decode_scale_up_kv_rate` ([#10601](https://github.com/ai-dynamo/dynamo/pull/10601)).

  > **Migrate:** Update any configuration using the misspelled `decode_sacle_up_kv_rate` key to the correct `decode_scale_up_kv_rate`.

<a id="v120"></a>

<Accordion title={`v1.2.0 — ${RELEASE_STATS["v1.2.0"].breaking} entries + carryover reminders`}>

**ACTION REQUIRED:** The following changes require updates to your code, configuration, or deployment manifests before upgrading.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **DGD/DGDR Promoted to `v1beta1` as the Served API** ([#9235](https://github.com/ai-dynamo/dynamo/pull/9235), [#9262](https://github.com/ai-dynamo/dynamo/pull/9262)): The `DynamoGraphDeployment`, `DynamoComponentDeployment`, and `DynamoGraphDeploymentRequest` APIs now serve `v1beta1`. The `v1alpha1` ↔ `v1beta1` round-trip conversion is maintained for backward compatibility, but all docs and examples have moved to `v1beta1`.

  > **Migrate:** Update Helm values, Argo manifests, and any inline YAML to reference `v1beta1`. Existing `v1alpha1` resources continue to work via the conversion path during the transition; remove `v1alpha1` references at your next deploy.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Duration Config Fields Suffixed with Units** ([#9246](https://github.com/ai-dynamo/dynamo/pull/9246)): Configuration fields representing durations were renamed to make their units explicit (e.g., `*_ttl` → `*_ttl_secs`).

  > **Migrate:** Audit your deployment YAMLs and CLI invocations for any duration field; the new suffix-bearing names are required. The previous unsuffixed names are no longer recognized.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Concurrent Radix Tree is the Default Approximate Router** ([#9219](https://github.com/ai-dynamo/dynamo/pull/9219), [#9007](https://github.com/ai-dynamo/dynamo/pull/9007)): The default approximate KV routing backend switched to the concurrent radix tree with anchor-aware branch sharding.

  > **Migrate:** Update any custom router instrumentation that targeted the previous radix-tree internals. No action required for default deployments; routing semantics are equivalent.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Inter-Pod GPU Memory Service Sidecar Model** ([#7777](https://github.com/ai-dynamo/dynamo/pull/7777), [#8829](https://github.com/ai-dynamo/dynamo/pull/8829)): GMS moves to an inter-pod sidecar that multiple workers can share. The Operator gates GMS+Snapshot combinations via Helm config.

  > **Migrate:** If you ran the v1.1.0 per-pod GMS deployment pattern, switch to the new shared-sidecar Helm values. The previous topology continues to work but is no longer the recommended path.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **CUDA 12 Containers Discontinued in v1.3.0:** v1.2.0 is the last release to publish CUDA 12 container images. Starting with v1.3.0, Dynamo will ship CUDA 13 images only. In v1.2.0 the vLLM and SGLang containers ship both CUDA 12.9 and CUDA 13.0 variants, while TensorRT-LLM is already CUDA 13 only.

  > **Migrate:** Move CUDA 12 deployments to the CUDA 13 container variants before upgrading to v1.3.0.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> The following warnings from v1.1.0 still apply. Migrate before they are removed:

- `v1alpha1` DGDR API: now in active conversion to `v1beta1` (see above)
- `enableGpuDiscovery` CRD field has no effect
- `ComponentName` field on `ServiceReplicaStatus`: migrate to `ComponentNames`
- Router CLI flags without the `--router-` prefix
- vLLM `--is-prefill-worker` / `--is-decode-worker`: migrate to `--disaggregation-mode`
- `--router-durable-kv-events`: migrate to the event-plane subscriber

</Accordion>

<a id="v110"></a>

<Accordion title={`v1.1.0 — ${RELEASE_STATS["v1.1.0"].breaking} entries + carryover reminders`}>

**ACTION REQUIRED:** The following changes require updates to your code, configuration, or deployment manifests before upgrading.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **`enable_nats` and `use_kv_events` Removed from `DistributedRuntime`** ([#7265](https://github.com/ai-dynamo/dynamo/pull/7265)): Both parameters are removed from `DistributedRuntime`, `create_runtime()`, and the `dynamo_worker()` decorator. NATS is now auto-detected from the event plane: enabled when the request plane is NATS or `NATS_SERVER` is configured.

  > **Migrate:** Drop both arguments from your Python entry points and configure NATS via the `DYN_EVENT_PLANE` and `NATS_SERVER` environment variables instead.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Experimental `nvext.cache_control` Cache Pinning Removed** ([#7790](https://github.com/ai-dynamo/dynamo/pull/7790)): The experimental cache-pinning feature is removed: the `nvext.cache_control` request field, the `--enable-cache-control` flag, and the `DYN_ENABLE_CACHE_CONTROL` env var are all gone. SGLang upstream chose a different direction, so the v1.0.0 plumbing is being unwound. The Anthropic Messages parser still accepts `cache_control` blocks for protocol compatibility but no longer derives router-pin TTLs from them.

  > **Migrate:** If you depended on cache pinning, track the v1.2.0 sticky-session / session-controller work. There is no drop-in replacement in v1.1.0.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Cargo-Built `dynamo-kv-indexer` Binary Removed** ([#7338](https://github.com/ai-dynamo/dynamo/pull/7338)): The Cargo-built `dynamo-kv-indexer` binary in `lib/kv-router/target/release/` is removed; the maturin-built binary shipped via the Python wheel is now the single source.

  > **Migrate:** Update launchers and Dockerfiles to point at the wheel-installed `dynamo-kv-indexer` (on `PATH` after `pip install ai-dynamo`).

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **LLaVA-Specific EPD Path Removed; EPD Now Single-GPU** ([#6674](https://github.com/ai-dynamo/dynamo/pull/6674)): The LLaVA-specific multimodal EPD code path is removed, EPD is now constrained to single-GPU configurations, and the default multimodal example moved from `Llava-Mistral` to `Qwen/Qwen3-VL-2B-Instruct`.

  > **Migrate:** Switch LLaVA workloads to the aggregated path or to a Qwen3-VL recipe.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Compressed Concurrent Tree Default** ([#7874](https://github.com/ai-dynamo/dynamo/pull/7874)): The KV router defaults to the compressed concurrent radix tree. Improves resource utilization for multi-threaded indexing; node-allocation semantics differ from the previous tree.

  > **Migrate:** Update any custom instrumentation that targeted the old radix-tree internals. No action required for default deployments.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **MDC Checksum Scoped Per-WorkerSet** ([#7368](https://github.com/ai-dynamo/dynamo/pull/7368)): Model Discovery Card checksum validation moved from per-Model to per-WorkerSet. Different WorkerSets under the same Model can now carry different configuration without forcing workers to drain first.

  > **Migrate:** If you relied on the v1.0.0 strict per-Model behavior, audit your WorkerSet configs before upgrading.

<span className="dynref-badge dynref-badge--red">Removed</span> **vLLM Auto-Enable KV Events Removed** ([#7591](https://github.com/ai-dynamo/dynamo/pull/7591)): The deprecated automatic KV-events config in vLLM is removed; the `DYN_VLLM_KV_EVENT_PORT` env var is also no longer supported.

  > **Migrate:** Set `--kv-events-config` explicitly per the v1.0.0 migration note.

<span className="dynref-badge dynref-badge--red">Removed</span> **Unused `genai-perf` Pin Dropped** ([#8763](https://github.com/ai-dynamo/dynamo/pull/8763)): The unused `genai-perf==0.0.15` pin was removed from `container/deps/requirements.benchmark.txt`. It was not invoked anywhere in the repo.

  > **Migrate:** No action required. `aiperf` is the supported in-container benchmarking tool.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> The following warnings from v1.0.0 still apply. Migrate before they are removed:

- `v1alpha1` DGDR API: migrate to `v1beta1`
- `enableGpuDiscovery` CRD field has no effect
- `ComponentName` field on `ServiceReplicaStatus`: migrate to `ComponentNames`
- Router CLI flags without the `--router-` prefix
- vLLM `--is-prefill-worker`/`--is-decode-worker`: migrate to `--disaggregation-mode`
- `--router-durable-kv-events`: migrate to the event-plane subscriber

</Accordion>

<a id="v100"></a>

<Accordion title={`v1.0.0 — ${RELEASE_STATS["v1.0.0"].breaking} entries`}>

**ACTION REQUIRED:** The following changes require updates to your code, configuration, or deployment manifests before upgrading.

<span className="dynref-badge dynref-badge--red">Removed</span> **KV Router Flags Renamed** ([#6361](https://github.com/ai-dynamo/dynamo/pull/6361)): All KV router CLI flags and env vars now use the `--router-`* / `DYN_ROUTER_`* prefix.

| Old Flag / Env Var | New Flag / Env Var |
| :---- | :---- |
| `--kv-events` / `DYN_KV_EVENTS` | `--router-kv-events` / `DYN_ROUTER_USE_KV_EVENTS` |
| `--kv-overlap-score-weight` / `DYN_KV_OVERLAP_SCORE_WEIGHT` | `--router-kv-overlap-score-weight` / `DYN_ROUTER_KV_OVERLAP_SCORE_WEIGHT` |
| `--assume-kv-reuse` / `DYN_ASSUME_KV_REUSE` | `--router-assume-kv-reuse` / `DYN_ROUTER_ASSUME_KV_REUSE` |
| `--durable-kv-events` / `DYN_DURABLE_KV_EVENTS` | `--router-durable-kv-events` / `DYN_ROUTER_DURABLE_KV_EVENTS` |
| `--track-active-blocks` / `DYN_TRACK_ACTIVE_BLOCKS` | `--router-track-active-blocks` / `DYN_ROUTER_TRACK_ACTIVE_BLOCKS` |
| `--track-output-blocks` | `--router-track-output-blocks` |
| `--router-ttl` / `DYN_ROUTER_TTL` | `--router-ttl-secs` / `DYN_ROUTER_TTL_SECS` |

  > **Migrate:** Update all CLI invocations, env vars, and deployment YAMLs to use the new names.

<span className="dynref-badge dynref-badge--red">Removed</span> **Disagg Flag Inverted** ([#6515](https://github.com/ai-dynamo/dynamo/pull/6515)): `--enforce-disagg` replaced by `--decode-fallback` with inverted semantics — disaggregated mode is now enforced by default.

  > **Migrate:** Replace `--enforce-disagg` with `--decode-fallback`. If you need fallback to aggregated mode, explicitly pass `--decode-fallback` or `DYN_DECODE_FALLBACK=true`. In the EPP plugin, update from `DYN_ENFORCE_DISAGG` to `DYN_DECODE_FALLBACK` with inverted boolean.

<span className="dynref-badge dynref-badge--red">Removed</span> **Migration Limit Moved to Frontend** ([#5918](https://github.com/ai-dynamo/dynamo/pull/5918)): The `--migration-limit` CLI flag has been removed from all backend workers (vLLM, SGLang, TRT-LLM) and is now set on the Frontend only.

  > **Migrate:** Remove `--migration-limit` from backend launch commands; pass it to the Frontend instead.

<span className="dynref-badge dynref-badge--red">Removed</span> **Connector Flag Replaced** ([#6450](https://github.com/ai-dynamo/dynamo/pull/6450)): The `--connector` flag is removed. Disaggregated prefill workers now require explicit `--kv-transfer-config` with a JSON value.

  > **Migrate:** Replace `--connector nixl` with `--kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_both"}'`. Update all deployment YAMLs and launch scripts accordingly.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **KV Events Now Opt-In** ([#6404](https://github.com/ai-dynamo/dynamo/pull/6404)): KV cache events are no longer auto-created when prefix caching is enabled. Users must explicitly opt in via `--kv-events-config`.

  > **Migrate:** Add `--kv-events-config '{"publisher":"zmq","endpoint":"tcp://*:20080","enable_kv_cache_events":true}'` to worker launch commands. Replace `DYN_VLLM_KV_EVENT_PORT` env var with the CLI flag.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Local Indexer Now Default** ([#5941](https://github.com/ai-dynamo/dynamo/pull/5941), [#6073](https://github.com/ai-dynamo/dynamo/pull/6073)): Default event transport changed from JetStream to NATS Core/Event Plane with Local Indexer. The `--enable-local-indexer` flag is removed.

  > **Migrate:** If you relied on JetStream persistence, add `--durable-kv-events` on both frontend and all workers. Remove any `--enable-local-indexer` flags.

<span className="dynref-badge dynref-badge--red">Removed</span> **Omni Flags Prefixed** ([#6476](https://github.com/ai-dynamo/dynamo/pull/6476)): 14 diffusion/omni CLI flags renamed with `--omni-` prefix (e.g., `--enforce-eager` → `--omni-enforce-eager`).

  > **Migrate:** Update CLI invocations to use the `--omni-` prefixed names.

<span className="dynref-badge dynref-badge--red">Removed</span> **Multimodal Worker Flag Removed** ([#6060](https://github.com/ai-dynamo/dynamo/pull/6060)): `--multimodal-encode-prefill-worker` removed from vLLM backend.

  > **Migrate:** Use `--multimodal-encode-worker`, `--multimodal-worker`, or `--multimodal-decode-worker` instead.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Output Modalities Required** ([#6270](https://github.com/ai-dynamo/dynamo/pull/6270)): vLLM omni mode no longer auto-registers image endpoints; you must pass `--output-modalities image` explicitly.

<span className="dynref-badge dynref-badge--red">Removed</span> **Media URL Flags Unified** ([#6391](https://github.com/ai-dynamo/dynamo/pull/6391)): SGLang/TRT-LLM flags `--image-diffusion-fs-url`, `--video-generation-fs-url`, and `--output-dir` replaced by `--media-fs-url` and `--media-base-url`.

<span className="dynref-badge dynref-badge--red">Removed</span> **Discovery Backend Simplified** ([#6167](https://github.com/ai-dynamo/dynamo/pull/6167)): `DYN_DISCOVERY_BACKEND` now accepts `kubernetes`, `etcd`, `file`, `mem` directly. Remove `DYN_KV_STORE`; replace `--store-kv` with `--discovery-backend`.

<span className="dynref-badge dynref-badge--red">Removed</span> **Planner CLI Replaced by Config File** ([#6356](https://github.com/ai-dynamo/dynamo/pull/6356)): All individual Planner CLI flags removed in favor of `--config <path>` pointing to a JSON/YAML configuration file.

<span className="dynref-badge dynref-badge--red">Removed</span> **dynamo-run Removed** ([#6203](https://github.com/ai-dynamo/dynamo/pull/6203)): The `dynamo-run` CLI tool and all its flags have been removed. Migrate to the Python-based deployment approach.

<span className="dynref-badge dynref-badge--red">Removed</span> **Env Var Renames** ([#6358](https://github.com/ai-dynamo/dynamo/pull/6358), [#5882](https://github.com/ai-dynamo/dynamo/pull/5882)):

| Old | New |
| :---- | :---- |
| `DYNAMO_FATBIN_PATH` | `DYN_FATBIN_PATH` |
| `ENABLE_KVBM_RECORD` | `DYN_KVBM_ENABLE_RECORD` |
| `SPLIT_ENCODE` | `DYN_SPLIT_ENCODE` |
| `DYNAMO_BUSY_THRESHOLD` | `DYN_BUSY_THRESHOLD` |
| `DYNAMO_`* (EPP vars) | `DYN_`* |

<span className="dynref-badge dynref-badge--red">Removed</span> **KVStats Metrics Removed** ([#5704](https://github.com/ai-dynamo/dynamo/pull/5704)): `dynamo_component_kvstats_`* metrics removed. Use `dynamo_frontend_inter_token_latency_seconds` for Decode autoscaling instead of `kvstats_gpu_cache_usage_percent`.

<span className="dynref-badge dynref-badge--red">Removed</span> **Router Metrics Namespace** ([#6227](https://github.com/ai-dynamo/dynamo/pull/6227)): `dynamo_frontend_worker_active_`* → `dynamo_router_worker_active_`*, `dynamo_component_router_*` → `dynamo_router_*`. New `router_id` label added to all Router metrics.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Frontend Request Counter Label** ([#5568](https://github.com/ai-dynamo/dynamo/pull/5568)): `dynamo_frontend_requests_total` now includes an `error_type` label. Update PromQL queries to account for the new label.

<span className="dynref-badge dynref-badge--red">Removed</span> **SGLang Metric Prefix** ([#5701](https://github.com/ai-dynamo/dynamo/pull/5701)): SGLang metrics now use the native `sglang:` prefix (colon) instead of `sglang_` (underscore).

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **etcd Subchart Disabled** ([#6329](https://github.com/ai-dynamo/dynamo/pull/6329)): Bundled etcd is now disabled by default. Set `global.etcd.install: true` if your deployment depends on it.

<span className="dynref-badge dynref-badge--red">Removed</span> **Webhook Key Removed** ([#6441](https://github.com/ai-dynamo/dynamo/pull/6441)): `webhook.enabled` removed from Helm values. Remove it from custom values files.

<span className="dynref-badge dynref-badge--red">Removed</span> **Helm Values Restructured for Snapshot** ([#5946](https://github.com/ai-dynamo/dynamo/pull/5946)): `storage.signalHostPath`, `daemonset.criu.`*, and `daemonset.containerRuntimeSocket` replaced by `config.checkpoint.`* and `config.agent.*` hierarchy.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **DGDR Planner Schema** ([#6463](https://github.com/ai-dynamo/dynamo/pull/6463)): `FeaturesSpec.planner` in DGDR CRD changed from a typed `PlannerSpec` to the PlannerConfig JSON schema. Review DGDR manifests that set `features.planner`.

<span className="dynref-badge dynref-badge--red">Removed</span> **EPP Discovery Timeout** ([#5770](https://github.com/ai-dynamo/dynamo/pull/5770)): `DYN_DISCOVERY_TIMEOUT_SEC` no longer works. Use StartupProbe `failureThreshold` × `periodSeconds` instead.

<span className="dynref-badge dynref-badge--red">Removed</span> **Component/Namespace/CancellationToken Removed** ([#6403](https://github.com/ai-dynamo/dynamo/pull/6403), [#6386](https://github.com/ai-dynamo/dynamo/pull/6386), [#6405](https://github.com/ai-dynamo/dynamo/pull/6405)): `Component`, `Namespace`, and `CancellationToken` classes removed from the Python API.

  > **Migrate:** Replace `runtime.namespace('ns').component('comp').endpoint('ep')` with `runtime.endpoint('ns.comp.ep')`. Replace `token.cancel()` with `HttpService.shutdown()`. Pass `DistributedRuntime` directly to service `.run()` methods.

<span className="dynref-badge dynref-badge--red">Removed</span>

| Old | New | PR |
| :---- | :---- | :---- |
| `client2(router_mode)` | `client(router_mode=router_mode)` | [#6158](https://github.com/ai-dynamo/dynamo/pull/6158) |
| `register_llm` / `unregister_llm` / `fetch_llm` | `register_model` / `unregister_model` / `fetch_model` | [#6268](https://github.com/ai-dynamo/dynamo/pull/6268) |
| `ModelDeploymentCard` in `dynamo.runtime` | Moved to `dynamo._internal` | [#6378](https://github.com/ai-dynamo/dynamo/pull/6378) |
| `EncoderCacheManager` | `MultimodalEmbeddingCacheManager` in `dynamo.common.memory` | [#5962](https://github.com/ai-dynamo/dynamo/pull/5962) |
| `KvPushRouter` / `ZmqKvEventPublisherConfig` | `KvRouter`; pass `zmq_endpoint`/`zmq_topic` directly to `KvEventPublisher()` | [#6238](https://github.com/ai-dynamo/dynamo/pull/6238) |
| `ZmqKvEventPublisher` | `KvEventPublisher(component, zmq_config=config)` | [#6016](https://github.com/ai-dynamo/dynamo/pull/6016) |
| `DYNAMO_ARGS` from `dynamo.sglang.args` | `DynamoSGLangArgGroup` from `dynamo.sglang.backend_args` | [#6280](https://github.com/ai-dynamo/dynamo/pull/6280) |
| `Config` from `dynamo.trtllm.utils.trtllm_utils` / `create_worker(...)` | `Config` in `dynamo.trtllm.args` / `create_llm_worker(...)` | [#6297](https://github.com/ai-dynamo/dynamo/pull/6297) |

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Frontend Config Refactored** ([#6201](https://github.com/ai-dynamo/dynamo/pull/6201)): Frontend CLI now rejects unknown args unless `--chat-processor vllm` is set.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **ModelManager Checksum Enforcement** ([#6054](https://github.com/ai-dynamo/dynamo/pull/6054)): Mismatched MDC checksums across WorkerSets now raise `ChecksumMismatch` instead of being silently accepted.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Tool Call Parser Separation** ([#5849](https://github.com/ai-dynamo/dynamo/pull/5849)): `--tool-call-parser` alone no longer uses Dynamo's parser. Use `--dyn-tool-call-parser` for Dynamo's pipeline.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Custom Backend Metrics Removed** ([#5893](https://github.com/ai-dynamo/dynamo/pull/5893)): `custom_backend_metrics_endpoint` and `custom_backend_metrics_polling_interval` removed from `LocalModel` and frontend config.

<span className="dynref-badge dynref-badge--red">Removed</span> **Deprecated Component Removals:** Removed dynamo-run and mistral-rs engine (#6203), standalone FastAPI Router (#5845), media-nixl feature (#5940),  and llava-hf recipes (#6961).

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Local Indexers On By Default** ([#5941](https://github.com/ai-dynamo/dynamo/pull/5941)): KV event transport now defaults to NATS Core/Event Plane with Local Indexer instead of JetStream. Pass `--durable-kv-events` on both frontend and workers to restore JetStream behavior.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **GPU Memory Utilization** ([#5755](https://github.com/ai-dynamo/dynamo/pull/5755)): `gpu-memory-utilization` adjusted for vLLM runtime to improve out-of-the-box performance.

<span className="dynref-badge dynref-badge--blue">Behavioral</span> **Operator Env Vars Documented** ([#6548](https://github.com/ai-dynamo/dynamo/pull/6548)): All environment variables injected by the Operator are now documented.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **`dynamo-crds` Helm Chart:** The standalone `dynamo-crds` Helm chart is deprecated. CRDs are now embedded in the Dynamo Operator image and applied automatically via an init container on the operator Deployment ([#6466](https://github.com/ai-dynamo/dynamo/pull/6466), [#6780](https://github.com/ai-dynamo/dynamo/pull/6780)). Users should uninstall the `dynamo-crds` Helm release; the operator manages CRD lifecycle directly.

The following features still work but will be removed in a future release with most targeted to Dynamo v1.1.0.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **`v1alpha1` DGDR API** ([#6352](https://github.com/ai-dynamo/dynamo/pull/6352)): The `v1alpha1` DynamoGraphDeploymentRequest API will be removed in a future release. Migrate to `v1beta1`; automatic conversion maintains backward compatibility during the transition.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **enableGpuDiscovery CRD Field** ([#6224](https://github.com/ai-dynamo/dynamo/pull/6224)): The `enableGpuDiscovery` CRD field no longer has any effect and will be removed in a future release. GPU discovery now runs automatically.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **ComponentName Field** ([#6110](https://github.com/ai-dynamo/dynamo/pull/6110)): The `ComponentName` field on `ServiceReplicaStatus` will be removed in a future release. Migrate to the new `ComponentNames` list field.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **Router Legacy Flag Names** ([#6346](https://github.com/ai-dynamo/dynamo/pull/6346)): Router CLI flags without the `--router-` prefix (e.g., `--block-size`, `--kv-events`) will be removed in a future release. Migrate to the prefixed versions (`--router-block-size`, `--router-kv-events`).

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **vLLM KV Auto-Enable** ([#6404](https://github.com/ai-dynamo/dynamo/pull/6404)): vLLM's auto-enabling of KV events when prefix caching is active will be removed in a future release. Use `--kv-events-config` explicitly instead.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **Prefill/Decode Worker Flags** ([#6483](https://github.com/ai-dynamo/dynamo/pull/6483)): The `--is-prefill-worker` and `--is-decode-worker` boolean flags for the vLLM backend will be removed in a future release. Migrate to `--disaggregation-mode`.

<span className="dynref-badge dynref-badge--amber">Deprecated</span> **Durable KV Events** ([#6477](https://github.com/ai-dynamo/dynamo/pull/6477)): The `--router-durable-kv-events` CLI flag will be removed in a future release. Migrate to the event-plane subscriber (local_indexer mode).

</Accordion>
