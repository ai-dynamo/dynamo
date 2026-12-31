---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Custom Routing API Reference
subtitle: Types, accessors and rules for worker-selection policies and request classifiers
---

> [!WARNING]
> **Experimental.** These APIs can change in a minor release. Each change is listed in the release's [deprecation notes](../../../../reference/general/releases/deprecations.mdx).

This page lists the Rust API that worker-selection policies and request classifiers use. For step-by-step guides, see [Write Custom Routing Strategies](custom-worker-selection.mdx) and [Write an Admission Control Plugin](custom-admission-control.md).

## Public Plugin API and Compatibility

A plugin crate depends only on `dynamo-kv-router` and imports the module for its kind of plugin.

| Module | Contents | Compatibility |
|---|---|---|
| `plugins::worker_selection` | `WorkerFilter`, `WorkerScorer`, `WorkerPicker`, `SoftmaxPicker`, `WorkerSelectionPolicy`, `WorkerSelectionRequest`, the picker's table, `WorkerSelectionPolicyContext`, `SelectionConfig`, factories, and the root `plugins` items. | Can change in a minor release, with deprecation notes. |
| `plugins::request_classifier` | `RequestClassifier`, `ClassifyRequest`, `ClassifyEvent`, `RequestProgress`, registration types, and the root `plugins` items. | Same. |
| `plugins` | What both kinds share: `RouterPluginRegistry`, `WorkerInputs`, `WorkerCandidates`, `WorkerCandidate`, `WorkerLoadInput`, `WorkerCacheInput`, `WorkerInfo`, `RequestInfo`, `SessionContext` and the identity types. | Same. |
| `plugins::experimental` | One submodule per API: `resident_blocks`, `decode_progress` and `dispatch_gate`. Names move into a kind's module when ready. | None: an item can change or go in any release. |
| `plugins::testing` | `SelectionCase`, `CaseWorker` and the registration helpers, for tests and benches only. | Same as the plugin API, except `SelectionCase::dispatch_head`, which follows the dispatch gate. |

- A policy and a classifier read workers through the same rows, so a value added to an input group reaches both.
- `plugins::host` holds what a routing host uses to resolve and run plugins, such as the `RouterPlugins` bundle. Plugin crates do not import it, and the kind modules hold no host-only names.
- Dynamo owns scheduler queues, eligibility, reservations, lifecycle sync and the default selector. Low-level interfaces such as `WorkerSelector` connect Dynamo components; external plugins use `WorkerSelectionPolicy`.
- Version 1.7 removed the old import paths, such as `dynamo_kv_router::WorkerFilter` and `dynamo_kv_router::scheduling::RequestClassifier`, the `WorkerSelectionPolicyRegistry` alias, the worker-only `RouterPluginRegistry::register` method and the frontend `worker_selection_policy_factory` setter. Register worker policies with `register_worker_selection` and classifiers with `register_request_classifier`.

## Policy Stages

| Stage | Input | Output | Rules |
|---|---|---|---|
| `WorkerFilter::keep` | The request and one host-eligible worker | `true` to keep, `false` to reject | Filters run in declaration order before scoring; rejecting every worker returns an error. |
| `WorkerScorer::score` | The request, all surviving workers, and an aligned output slice | One finite cost per worker | Called once per scorer; Dynamo adds the costs and rejects an unwritten or non-finite cost or total. |
| `WorkerPicker::pick` | All remaining workers and their total costs | One row index | An out-of-range row is rejected before accounting or reservation. |
| Policy factory | One `WorkerSelectionPolicyContext` | One `WorkerSelectionPolicy` | Called once per routing partition at router construction, not per request. |

Build a policy with `WorkerSelectionPolicy::new`, or `WorkerSelectionPolicy::new_with_filters` when it has filters. Candidate order is unspecified. An external policy owns its filters, scorers and picker; Dynamo's default scorer is internal and can change. The default picker is public as [`SoftmaxPicker`](custom-worker-selection.mdx#pick-a-worker), with a narrower promise than the rest of the plugin API: its type and methods follow the [compatibility rule](#public-plugin-api-and-compatibility), but which row a random draw selects and how many draws a pick takes follow the built-in routing algorithm and can change with it.

| `WorkerSelectionPolicyContext` accessor | Value |
|---|---|
| `worker_type()` | The pool's role: `WorkerType::Aggregated`, `WorkerType::Prefill`, `WorkerType::Decode` or `WorkerType::Encode`. |
| `partition()` | The model and routing group the policy is built for. |
| `selection_seed()` | Seed for tie-breaks and samples, set by a deterministic offline replay. With one, the same input has to select the same workers, although candidates come in no fixed order. `None` in a live router. |
| `selection_config()` | That model's scoring and sampling settings, such as `context.selection_config().router_temperature()`; a worker's model card can replace the frontend's. |

The context describes the partition; each stage reads the request through `WorkerSelectionRequest`.

## Request

`WorkerSelectionRequest::info()`, `ClassifyRequest::info()` and `DispatchHead::info()` all return the same `RequestInfo`.

| `RequestInfo` accessor | Meaning |
|---|---|
| `request_id()` | Optional request ID, also used in lifecycle events; `None` for a selection that tracks no request. |
| `isl_tokens()` | Input length in tokens, the size the scheduler uses; zero without token IDs, such as embeddings-only input. |
| `session_context()` | Optional session metadata. |
| `pinned_worker()` | The exact worker and rank the request must run on, if any. |
| `expected_output_tokens()` | Expected output length in tokens, if the frontend supplies one. |
| `priority_jump()` | Priority within the strict tier; zero if none was sent, and negative values count as zero. |
| `strict_priority()` | Strict priority tier; zero if none was sent. |

- A pin is an explicit request target, a hard session binding to one rank, or the worker Dynamo chose when it previewed the route. Dynamo offers a policy only the pinned worker, and a classifier's soft target cannot override it. A binding passed only as `affinity_target()` is not a pin.
- `expected_output_tokens()` is the caller's `nvext.agent_hints.osl` on the OpenAI-compatible endpoints. vLLM's `/inference/v1/generate` passes `max_tokens`, a cap rather than an estimate, and the Decision APIs pass the zero or one token their scoring request generates.
- A larger `priority_jump()` or `strict_priority()` is served sooner under `fcfs` and `wspt`; under `fcfs`, `priority_jump()` is a head start in seconds. `edf` uses neither.

| `WorkerSelectionRequest` accessor | Meaning |
|---|---|
| `request_blocks()` | Prompt size in KV blocks, rounded up. |
| `block_size()` | Tokens per KV block. |
| `tracks_prefill_tokens()` | Whether the request counts toward prefill load. |
| `affinity_target()` | Optional advisory worker and rank from soft session affinity. |
| `router_temperature_override()` | Optional per-request router temperature. |
| `is_preview()` | Whether the selection only previews a worker without routing the request to it, as the prefill-load probe of conditional disaggregation does. A picker that keeps state between selections reads that state without changing it. |

### Session Context

`session_context()` returns `None` without session metadata. It is a policy-facing view, not Dynamo's internal request envelope.

| Accessor | Meaning |
|---|---|
| `session_id()` | Stable reasoning or tool-session identifier. |
| `parent_session_id()` | Optional parent session, for subagents. |
| `session_final()` | Optional terminal marker. |
| `input_trigger()` | Optional `UserMessage`, `ToolResult` or `Other` trigger. |
| `agent_headers()` | Coding-agent header names mapped to ordered lists of values. |

`agent_headers()` holds what the frontend captured at ingress. Names are lowercase; values keep their original text, including unknown values and malformed JSON, and a missing key means nothing was captured. The map is shared across clones without copying, needs no input group, and is ignored by the default policy. It is untrusted: plugins own all parsing and decisions. Header families, size limits and upgrades are in [Connect an Agent Harness](../../../../use-cases/agents/session-ids.mdx#agent-headers) and [Trace an Agent Run](../../../../use-cases/agents/agent-tracing.md#dynamo-request_end-record).

### Soft Session Affinity

With `--router-session-affinity-mode soft`, a session's binding arrives as `affinity_target()`. The policy still gets every host-eligible candidate and may pick another worker; Dynamo rebinds the session once dispatch returns a response stream.

![The router looks up the session's binding and passes it to the policy as affinity_target(). Your filter, scorer, and picker may keep that worker or choose another. Dynamo dispatches the selected worker, and once a response stream starts it commits that worker as the session's new binding.](../../../../../assets/img/router-soft-affinity.svg)

- Match both fields: `dp_rank: None` matches every rank on that worker; a set rank matches only that pair.
- The target can be missing from the candidates when the worker is unavailable or a filter rejected it.
- Hard bindings and explicit request targets take the exact-target path and skip custom selection.
- A failure before a response stream keeps the old binding; an error or cancellation after it does not undo a rebind.

## Workers

| Accessor | Meaning |
|---|---|
| `WorkerCandidate::worker()` | Worker ID and data-parallel rank. |
| `WorkerCandidate::info()` | The candidate's `WorkerInfo`. |
| `ScoredWorkerCandidate::worker()` | The picker row's worker ID and rank. |
| `ScoredWorkerCandidate::cost()` | Sum of all scorer costs for the row. |
| `WorkerInputView::info(row)` | The row's `WorkerInfo`, or `None` out of range. |
| `WorkerInputView::device(row)` | The row's `WorkerDevice` (`Cpu` or `Accelerator`), or `None` when the host has no device for the worker. |

`WorkerInfo` holds static facts about a rank and needs no input group. `worker()` returns a `WorkerWithDpRank`. `max_num_batched_tokens()`, `total_kv_blocks()`, and `max_num_seqs()` return what the runtime config advertises, or `None` when unreported or zero (vLLM's Ray data-parallel backend registers a zero placeholder); `total_kv_blocks()` and `max_num_seqs()` are capacities, not free blocks or free slots. Values change only when a worker registers again and are looked up on each `info()` call. Classifier rows carry each rank's capacity, 32 bytes per rank, whenever the classifier declares an input group.

`WorkerInputView::device(row)` returns the device type the worker registers in discovery. It is static, so a picker declares no input group to read it. Router-mode pickers (`--router-mode` other than `kv`) receive it; on the KV path it returns `None`. `WorkerDevice` is `#[non_exhaustive]`, so a `match` on it needs a wildcard arm. The [`device-aware-weighted` policy](https://github.com/ai-dynamo/dynamo/blob/main/lib/router/plugins/builtin/src/router_modes/device_aware_weighted.rs) reads it to split requests between CPU and accelerator workers.

### Optional Worker Inputs

Declare groups in `required_worker_inputs()`, combined with `|` such as `WorkerInputs::CACHE | WorkerInputs::LOAD`, or return `WorkerInputs::NONE`. Each component must declare every group it reads; another component's declaration does not grant access.

| Group | Accessor | Meaning |
|---|---|---|
| `CACHE` | `device_overlap_blocks()`, `host_overlap_blocks()`, `disk_overlap_blocks()` | Raw prefix overlap per tier, in blocks; a missing tier or worker is zero. |
| `CACHE` | `accounting_cache_estimate()` | Weighted KV blocks and rounded tokens; zero if missing, not clamped to prompt length. |
| `CACHE` | `has_tier_matches()` | Whether the lookup had any GPU, CPU or disk match before filtering. |
| `CACHE` | `shared_hits()` | `None` without a shared result; else unweighted ranges with `total_hits()`, `hits_beyond(prefix)` and `loadable_beyond(prefix)`. |
| `LOAD` | `is_available()` | Whether the host supplied a load observation, as opposed to an idle worker. |
| `LOAD` | `active_prefill_tokens()` | Tokens active in the worker's prefill stage. |
| `LOAD` | `active_decode_blocks()` | Blocks the worker's active requests hold, excluding this one; output blocks only with `--router-track-output-blocks`, zero with `--no-router-track-active-blocks`. |
| `LOAD` | `decode_cost_blocks()` | Projected decode footprint, including this request. |
| `LOAD` | `active_requests()` | Requests active on the worker. |
| `PREFERRED_TAINT` | `preferred_taint_multiplier()` | Optional cost multiplier from matching preferred routing taints. |
| `ACTIVE_REQUESTS` | `WorkerInputView::active_requests(row)` | Picker only; requests in flight, cheaper than `LOAD`, which needs the KV scheduler. |
| `KV_COPY` | `kv_copy()` | Scorer only; the worker's copy offer, or `None` when no worker advertises `router_hint` or the indexer cannot keep the matched chain. |
| `KV_COPY` | `source_prefix_blocks()` | Prefix blocks the copy source holds, or `None` when no source beats the worker's own device plus host prefix. |

- `hits_beyond(prefix)` counts every hit at or past `prefix`; `loadable_beyond(prefix)` counts the unbroken run from `prefix`, or zero when it is shorter than the engine loads.
- Filters and scorers read groups through `WorkerCandidate::cache()` or `load()`; pickers read row-aligned views through `WorkerInputView`, whose cache view has `get(row)` and `iter()`.
- Routing cache resources start only when a component asks for `CACHE`, or a scorer for `KV_COPY`. `serve_indexer`, `enable_session_prefix_index` and `RESIDENT_BLOCKS` need `CACHE`.
- `KV_COPY` offers follow the [KV fetch hint](topology-aware-kv-transfer.md#kv-fetch-hints) rules, including topology islands. Declaring it on a filter or picker has no effect.
- `WorkerCandidate::preferred_taint_multiplier()` and `ScoredWorkerCandidate::preferred_taint_multiplier()` return `None` without the declaration and for exact hard-pinned requests. Required routing constraints stay host-enforced.

## Experimental Inputs

### Experimental Resident Block Counts

Declare `resident_blocks::RESIDENT_BLOCKS` with `WorkerInputs::CACHE`, then read `candidate.resident_blocks()` through the `ResidentBlocks` trait, or `input.resident_blocks(row)` through `ResidentBlocksByRow` in a picker. The count is the blocks the indexer holds for a rank, including cached blocks no request uses, so a policy can charge for the cache a placement would evict.

- **Occupancy, not reusable cache.** Unweighted and not clamped to `total_kv_blocks`. Unreachable descendants of an evicted block count until their own remove events arrive, and a lost remove event inflates the count until the rank is removed.
- **Freshness.** As of the last event the indexer thread applied, so it can trail and change within one selection.
- **`None` and `0`.** `None` until the indexer thread holds a block for the rank, `0` after a clear, and `None` again once the rank is removed. Also `None` without the declaration, with a remote indexer, after an indexer thread stops, and in a classifier.
- **`CACHE` is required.** Without it the frontend fails to start, and the standalone selection service marks the partition's workers unschedulable.
- **KV events:** device-tier blocks from engine events; every replica sees the same counts.
- **Approximate routing:** blocks routed to the rank within the TTL, or the distinct full blocks the LRU policy keeps. Each replica counts only its own routing, except one that serves its indexer (`serve_indexer`).

### KVCR Occupancy

A KVCR instance is the host-memory KV cache of one worker rank. Its occupancy is `cache_owner_blocks()` divided by `cache_owner_capacity_blocks()`:

```rust
use dynamo_kv_router::plugins::experimental::resident_blocks::{
    CacheOwnerCapacity, ResidentBlocks,
};

let capacity = candidate.info().cache_owner_capacity_blocks();
let occupancy = candidate.cache_owner_blocks().zip(capacity)
    .map(|(blocks, capacity)| (blocks as f64 / capacity as f64).min(1.0));
```

- `cache_owner_blocks()`, or `input.cache_owner_blocks(row)` in a picker, needs `RESIDENT_BLOCKS` and `CACHE`. It counts host-pinned blocks from KVCR's events, read live, excluding blocks still filling and non-main KV groups; a lost Removed event counts until the next recovery. It is `None` with no instance, before the first host-pinned event, with a remote indexer, and in a classifier.
- `cache_owner_capacity_blocks()`, added to `WorkerInfo` by `CacheOwnerCapacity`, needs no group. vLLM advertises the tier's `secondary_g2_slots` times the offload chunk size (`blocks_per_chunk` or `block_size`), in router blocks; a pool served by `kvcr-service` advertises none.
- Counts are looked up only when called. KVCR evicts least-recently-used blocks, so a warm instance usually reads close to full.

### Experimental Decode Progress

A picker declares `DECODE_PROGRESS` and reads `input.decode_progress(row)` through `DecodeProgressByRow`, from `plugins::experimental::decode_progress`.

| Method | Value |
|---|---|
| `observed_requests()` | Active requests in the summary. |
| `remaining_token_budget()` | Effective output limits minus observed output, in raw tokens; an upper bound. |
| `observed_age()` | `Duration` since the oldest nonempty observation; apply your own freshness limit. |

The complete view covers single-choice aggregated requests with a positive effective output limit, including one the frontend derives from remaining context. It returns `None` when any active request is still prefilling, lacks a limit or lacks a valid observation.

With the same declaration, call `input.partial_decode_progress(row)` to read the observed subset. For example, a rank with eight observed decoders and one new prefilling request reports eight observed requests and one unknown request.

| Method | Value |
|---|---|
| `observed_requests()` | Active requests with valid observations from this frontend. |
| `unknown_requests()` | Active requests without a valid observation from this frontend. |
| `observed_remaining_token_budget()` | Sum of the remaining output limits for observed requests, in raw tokens. |
| `observed_age()` | `Duration` since the oldest valid observation. |

Apply a freshness limit and account for unknown requests separately. The budget bounds only the observed requests. Both views return `None` when there are no valid observations, the row is invalid, the picker did not declare the input, or the host lacks support, as in the standalone EPP. Each call reads live, frontend-local state. Concurrent updates can change the results between calls to either accessor or `LOAD`.

## Request Classifier

`RequestClassifier::classify(&mut self, request, workers)` returns the request, or an error to reject it. Dynamo reads `required_worker_inputs` once, at install; with the default `WorkerInputs::NONE`, `workers` is empty.

| `ClassifyRequest` accessor | Meaning |
|---|---|
| `scheduling_cost_tokens()` | Estimated uncached input tokens, or the override. |
| `policy_class()` | Requested policy class, or the override. |
| `reject_thresholds()` | Router-wide busy thresholds when classification began; `is_configured()` and `has_room()`. |
| `ingress_at()` | Original router ingress time. |
| `due_at()` | The classifier's queue deadline, if any. |
| `expiry_at()` | The classifier's queue expiry, if any. |
| `sequence_hashes()` | Read-only snapshot of the active-tracking sequence hashes before admission. |
| `progress().context_tokens()` | Live high-water mark of input plus generated tokens; logical context, not KV occupancy. |
| `progress().metadata()` | The request's `x-dynamo-meta-*` headers without the prefix, such as a tenant or a service tier, for a classifier whose `required_request_inputs` include `RequestInputs::METADATA`. Dynamo passes on what the caller sent: trust a value only when your gateway sets it and drops the client's own. |
| `progress().reply_tool_call()` | Whether the reply ended in a tool call (`finish_reason: tool_calls` on any choice). |
| `progress().reply_single_choice_stop()` | Whether the native chat frontend saw a single-choice `stop` after tool parsing; another finish reason or a later stream error can disqualify it. `None` until a choice finishes. |

| Setter | Effect |
|---|---|
| `set_policy_class(name)` | Selects a configured class; an unknown name fails the request. |
| `set_due_at(instant)` | Sets the queue deadline; it replaces `slo_ttft_ms`, earlier or later. The request is refused then, unless `set_expiry_at` says when. |
| `set_expiry_at(instant)` | Refuses the request if it is still queued then, without changing its place in the queue. For a wait limit: as a due time, a limit far past the TTFT target would put the request behind every other one. With `set_due_at` as well, that time only orders the request and this one refuses it. A class with controlled delay still refuses it at the time that orders it. |
| `set_scheduling_cost_tokens(tokens)` | Overrides the queue scheduling cost. |
| `set_worker_selection_target(worker)` | Sets a soft worker and rank preference, subject to pins and eligibility. |
| `clear_worker_selection_target()` | Clears that preference. |
| `set_backend_priority(priority)` | Replaces the soft `priority` sent to the engine; queue order does not change. |
| `set_lane_key(key)` | Puts the request in a lane shared with the same key. |

- `reject_thresholds()` does not expose its limits. Selection skips a worker past them and rejects the request when none remains; to ask about one rank, declare `LOAD` and call `has_room(...)` with the row's `load()` and `info().capacity()`. A worker is skipped only when all its ranks are full.
- Dynamo refreshes cache estimates when the request enters the queue, then applies the overrides.
- `reply_tool_call()` is `None` until a choice finishes, which can be just after the terminal event, so keep the `progress()` handle. It stays `None` when the reply did not finish, for `/v1/completions`, with a Python chat processor, and outside the frontend process.
- To reject, return a typed `DynamoError`. `ErrorClass::CapacityExhausted` gives HTTP 529, or 429 with `DYN_HTTP_OVERLOAD_STATUS_CODE=429`; `ErrorClass::RateLimited` gives 429.
- Rows cover every eligible rank, including overloaded ones, in unspecified order. A group only selection supplies, such as `KV_COPY`, reads as `None`. The rows are a snapshot lent for the call; selection takes its own later and can pick another worker.
- The factory receives a `RequestClassifierContext` with `block_size()` and `workers()`, the registered ranks as `WorkerInfo`, updated as registrations change. `block_size()` can change when a disaggregated prefill worker set is replaced, so read it where you use it, not once in the factory. Each factory-created classifier owns its state, so frontend replicas do not share it.
- `RequestClassifierParameters::policy_classes()` lists the classes of the policy file with their `slo_ttft_ms` and `slo_itl_ms`, for the root profile and each model's. A classifier that schedules against a target reads it there, so the operator writes it once.
- `RequestClassifierContext::pool(role)` lists the registered ranks of the model's `Prefill` and `Decode` pools in disaggregated serving, or of its `Aggregated` pool, as `PoolWorker`: the advertised capacity, the context length, the KV blocks in use as the engine last reported, and the block size those counts are in, which can differ between pools. `workers()` covers only the ranks the classifier's own router selects from, which are the prefill workers in disaggregated serving. Each call builds the rows from the router's cached state, so read a pool once per decision.
- `RequestClassifierContext::forward_passes()` subscribes to what the engines report about each forward pass: requests and tokens scheduled and queued, and how long the pass took. Call it once, in the factory; Dynamo reads the reports only after that call. A worker publishes a pass when its load changed; set [`DYN_FPM_PUBLISH_MODE=full`](../../../../reference/observability/environment-variables.mdx#forward-pass-metrics-publication) on the workers for a classifier that needs every pass. `missed_reports` on a pass counts the reports of that rank that did not arrive before it, and the frontend logs a warning when some are missing. With `DYN_FPM_REQUEST_DETAIL=1` on vLLM workers, `request_detail` also has the prompt tokens computed for each request, by request ID, and the KV loads that requests wait for; it is `None` for other engines.
- `RequestClassifierContext::metrics()` is a `prometheus::Registry` for the classifier's own metrics. Register them once, in the factory, with the re-exported `prometheus` crate. The frontend serves them at `/metrics` as `dynamo_component_router_plugin_<name>` with `dynamo_namespace`, `dynamo_component` and `model` labels, until the model's router goes away. Give other labels a small, known set of values, never a request, session or tenant ID. In a test, read the registry with `gather()`.
- `RequestClassifierContext::now()` is the host's time. Read it instead of `Instant::now()`, so that a test can drive it with `plugins::testing::with_clock`.

### Ticks

A classifier that has work no request brings, such as letting a hold expire or sweeping idle state, returns `Some` from `tick_interval`. Dynamo then calls `tick` at least that often, and earlier when `next_wakeup` names an earlier time. It asks `next_wakeup` after each `classify`, `on_event` and `tick`. All of them run under the classifier lock, so keep them short. By default there are no ticks.

### Sequence Hashes

`sequence_hashes()` holds one entry per complete tracking block; partial trailing blocks are left out. `None` means no tracking data and `Some(&[])` an empty sequence. The snapshot lives for the `classify` call and does not grow with output. The hashes follow the host's tracking configuration: with KV reuse off they are random identities. Keep public and keyed hashes apart; equal values do not prove KV residency.

Each eligible scheduling attempt, including retries, copies `8 * hashes.len()` bytes; missing and empty sequences and requests without a classifier copy nothing. For `P` inputs of `H` hashes that is `8 * P * H` bytes plus overhead: 1,024 inputs of 32,768 tokens with 64-token blocks add 4 MiB. Copies are made before the classifier lock and freed when `classify` returns. Queue limits do not bound them, so bound prompt length upstream.

### Dispatch Gate

`DispatchGate`, `DispatchDecision`, `DispatchHead` and `DispatchRecheck` are in `plugins::experimental::dispatch_gate`, with ThunderAgent their only in-tree user. A classifier returns its gate from `dispatch_gate`.

| Method | Contract |
|---|---|
| `check(head)` | Runs in the dispatch loop, possibly more than once per head. Return `Go { target }` or `Hold { until }` without waiting. |
| `dispatched(head, target)` | Runs once when the request leaves the queue, before selection. |
| `attach(recheck)` | Gives the gate a handle; call `notify` on it when what the gate waits for changes. |

- `Hold` keeps the request queued until `notify`, a worker-set change, or `until`. Freed capacity alone does not re-ask, and a past `until` sets no timer. A held request still spends its class budget.
- `Go` passes the request to Dynamo's own capacity checks; `target` becomes its soft preference unless it has a hard pin. Admission can still fail, ending the lifecycle with `Aborted`.
- Key every request the gate may hold with `set_lane_key`. An unkeyed held request sits at the front of the shared queue and blocks everything behind it.
- A class with a zero queue limit never queues, so its requests skip the gate; the classifier sees them only from `Sent`.

`on_event` receives lifecycle events in order. Keep callbacks short, and release waiting-request state when a client cancels.

| `ClassifyEvent` | Use |
|---|---|
| `Sent` | Record the worker and rank used, and whether they run only the prefill (`disaggregated`). |
| `PrefillDone` | Disaggregated serving only: the prefill ended; read how many prompt tokens the engine reused, when it says. |
| `DecodeSent` | Disaggregated serving only: record the decode worker, and its rank when the router chose one. |
| `Responding` | The first output arrived. |
| `Completed` | Release state; read the final context tokens and the `finish_reason` when available. |
| `Aborted` | Release state after rejection, cancellation or failure; `reason` says which. |

`at()` is when the router saw the transition, on the clock of `ingress_at()`. Events can be delivered late under load, so measure from `at()`: time to first token is `Responding`'s `at()` minus `ingress_at()`. `DecodeSent` and `PrefillDone` come in either order, because some engines start decode before prefill ends; `PrefillDone` then arrives with the first output and carries the earlier time.

In disaggregated serving, an event's `worker` is a prefill worker, including while a decode worker streams the response. Only `DecodeSent` names the decode worker, and the `workers` view and a gate's targets are prefill workers. `Sent`, `Responding`, and `Completed` name the prefill worker that received the request. `Aborted` names the prefill worker that was selected, also when dispatch to it failed, and names none when the request failed before selection. No retry is classified again. A retry on a KV-routed prefill hop reports the prefill worker it is sent to. A retry that runs while the decode worker set has no prefill worker set to pair with, or while the prefill hop is not KV-routed, reports no worker of its own, and its final event names the prefill worker of the classified attempt.

## Testing Helpers

`plugins::testing` runs plugins through the router's own selection path, so tests need no router type outside the plugin API.

| Helper | Use |
|---|---|
| `SelectionCase::new(prompt_tokens, block_size)` | Describes a request; add workers with `.worker(id, CaseWorker)` and run `.select(&policy)`. |
| `CaseWorker` | Sets a worker's overlap, load, capacity (including `max_num_seqs`) and routing taints; anything unset reads as zero or unreported, and `without_load_observation()` marks the worker's load unavailable. |
| `SelectionCase::classify` | Builds the request and rows from the case and runs a classifier. |
| `SelectionCase::expected_output_tokens`, `SelectionCase::priority` | Set those request values. |
| `SelectionCase::allowed_worker_ids`, `SelectionCase::required_taint`, `SelectionCase::preferred_taint`, `SelectionCase::router_temperature_override` | Set the request's routing constraints and its temperature override. |
| `SelectionCase::dispatch_head` | Builds the experimental `DispatchHead` a gate sees. |
| `classify_request`, `classify` | Build a request from length, ID, session and pin, and classify it with no worker rows. |
| `registered_policy`, `registered_classifier` | Build a registered plugin from YAML parameters, to test that good values load and bad ones fail. |
| `classifier_from_policy_file` | Build the classifier a whole policy file configures, with the file's classes. |

## Runtime Configuration

A policy opts in to runtime updates with `WorkerSelectionPolicy::with_runtime_config(initial_parameters, builder)`. The initial JSON object names the patchable parameters and their reset values. The builder gets a complete parameter object, must validate it, and returns a replacement policy, or `RuntimePolicyError::InvalidParameters`. It runs synchronously on the scheduler actor, so it must not do I/O or change shared state.

- Read or update a policy through the scheduler's `policy_control()` handle; the HTTP contract is in [Router Policy Updates](../../../../reference/components/frontend-configuration.mdx#router-policy-updates).
- Updates run between selections. A replacement cannot add input groups, change the worker label or change exclusive-affinity behavior.
- Queues, discovery, cache indexes and host accounting are kept, but the replacement's components are new, so state such as a cursor does not carry over.
- A cancelled control request still in the actor queue is skipped. Policies that do not opt in stay startup-only. The built-in default policy opts in for its scoring weights and temperature, and the [simple-filter-score-pick example](https://github.com/ai-dynamo/dynamo/blob/main/examples/router/custom-policy-example/simple-filter-score-pick/src/lib.rs) for its `min_device_overlap_blocks` parameter.

## Policy Contract

- Return finite costs and a valid row; treat candidate order as unspecified.
- Request only the input groups a component reads.
- Keep blocking I/O and panics out of `keep`, `score` and `pick`.
- One policy serves every request to a model and role, so keep shared state correct under concurrent use, and local to the factory-created policy unless sharing is deliberate.
- Build against the same Dynamo revision as the frontend or EPP.
- If a signal adds work, storage, allocation or a scan, run the worker-selection benchmark.
