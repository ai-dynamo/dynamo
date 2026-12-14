---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Write an Admission Control Plugin
subtitle: Queue, hold, or reject requests with a Rust request classifier
---

> [!WARNING]
> **Experimental.** The request-classifier API and its inputs can change.

Implement `RequestClassifier` to control how NVIDIA Dynamo queues a request in the KV router: assign its policy class, deadline, cost, or preferred worker, reject it, or, through a dispatch gate, hold it in the queue until capacity or a session is ready.

The built-in [ThunderAgent plugin](../../../../use-cases/agents/thunderagent-program-scheduler.md#native-frontend-plugin) uses this API to hold turns of paused or busy sessions, and the built-in [output-length prediction plugin](../../../../use-cases/agents/priority-scheduling.mdx#prioritize-short-replies-automatically) uses it to set each request's backend priority. Select one through router-policy YAML if it fits your workload. Write a custom classifier when you need a different admission rule.

## How It Works

Dynamo calls `classify` before queueing a request. It runs synchronously: return `Ok(request)` to queue it, with its policy class, queue deadline, scheduling cost, preferred worker set, or backend priority, or return an error to reject it. A classifier that must wait for something returns a dispatch gate, which Dynamo asks about each queue head before it dispatches.

```mermaid
flowchart TD
    Request["Incoming request"] --> Classify
    subgraph Plugin["RequestClassifier"]
        Classify["classify(request)"]
        Classify -->|Queue| Settings["Set policy class, deadline,<br/>cost, worker preference"]
        Classify -->|Reject| Error["Return an error"]
    end
    Settings -->|"Ok(request)"| Queue["Dynamo scheduling queue"]
    Queue -->|"Each head, each dispatch"| Gate["DispatchGate (optional)"]
    Gate -->|Go| Select["Worker selection and dispatch"]
    Gate -->|Hold| Queue
    Error --> Client["Error response to client"]
```

A classifier can work with either built-in or [custom worker selection](custom-worker-selection.mdx). Dynamo enforces worker eligibility, hard pins, and reservations.

This guide uses the embedded KV router in `dynamo.frontend`. Classification runs on aggregated routing and, in disaggregated serving, on the prefill hop: Dynamo classifies, queues, and gates a request before remote prefill starts, and the decode hop does not queue it again. The prefill hop must use KV routing. When the decode worker set has no prefill worker set to pair with, or when the prefill hop uses another router mode, Dynamo serves disaggregated requests without classifying or queueing them and logs a warning. While a paired prefill worker set is still activating, requests fail with a retryable error instead. Standalone selection, including standalone EPP, does not support a configured classifier.

## Build the Classifier

This example limits router queue waiting to a configured budget measured from request ingress. It rejects requests whose budget has already expired and admits the rest with that deadline.

### Create the Classifier and Catalog Crates

Set the checkout and plugin project paths, then create a classifier crate and a catalog crate for registration:

```bash
export DYNAMO_DIR=/work/dynamo
export PLUGIN_DIR=/work/acme-admission
mkdir -p "$PLUGIN_DIR"
cargo init --lib --name acme-admission "$PLUGIN_DIR/classifier"
cargo init --lib --name acme-admission-catalog "$PLUGIN_DIR/catalog"
```

Add the classifier's API, error, configuration, and time dependencies:

```bash
cargo add --manifest-path "$PLUGIN_DIR/classifier/Cargo.toml" --path "$DYNAMO_DIR/lib/router/kv-router" dynamo-kv-router
cargo add --manifest-path "$PLUGIN_DIR/classifier/Cargo.toml" --path "$DYNAMO_DIR/lib/runtime" dynamo-runtime
cargo add --manifest-path "$PLUGIN_DIR/classifier/Cargo.toml" serde --features derive
cargo add --manifest-path "$PLUGIN_DIR/classifier/Cargo.toml" tokio --features time
```

Add the classifier and registry API to the catalog:

```bash
cargo add --manifest-path "$PLUGIN_DIR/catalog/Cargo.toml" --path "$PLUGIN_DIR/classifier" acme-admission
cargo add --manifest-path "$PLUGIN_DIR/catalog/Cargo.toml" --path "$DYNAMO_DIR/lib/router/kv-router" dynamo-kv-router
```

### Classify Requests

Put the classifier in `classifier/src/lib.rs`. `set_due_at` tells Dynamo when to stop queueing the request. It takes precedence over the class's `slo_ttft_ms`, whether earlier or later, and an `edf` class orders the request by it:

```rust
use std::time::Duration;

use dynamo_kv_router::plugins::request_classifier::{
    ClassifyRequest, RequestClassifier, RequestClassifierError, WorkerCandidates,
};
use dynamo_runtime::error::{DynamoError, ErrorClass};
use tokio::time::Instant;

struct QueueBudget {
    budget: Duration,
}

impl RequestClassifier for QueueBudget {
    fn classify(
        &mut self,
        mut request: ClassifyRequest,
        _workers: WorkerCandidates<'_>,
    ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
        let deadline = request.ingress_at() + self.budget;
        if Instant::now() >= deadline {
            return Err(Box::new(
                DynamoError::builder()
                    .class(ErrorClass::CapacityExhausted)
                    .diagnostic("admission wait budget exhausted")
                    .public_message("Admission wait budget exhausted; retry later")
                    .build(),
            ) as Box<RequestClassifierError>);
        }
        request.set_due_at(deadline);
        Ok(request)
    }
}
```

For intentional rejection, return a typed `DynamoError`. `ErrorClass::CapacityExhausted` produces HTTP 529 by default; set `DYN_HTTP_OVERLOAD_STATUS_CODE=429` to return 429. Use `ErrorClass::RateLimited` for caller-specific limits, which return 429.

### Parse Parameters and Create the Factory

Add the provider below the classifier in `classifier/src/lib.rs`. Dynamo calls it at startup to validate the YAML parameters, then uses the returned factory to create a classifier for each model's router:

```rust
use std::sync::Arc;

use dynamo_kv_router::plugins::request_classifier::{
    RequestClassifierFactory, RequestClassifierParameters, RequestClassifierProviderError,
};

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameters {
    max_wait_ms: u64,
}

fn provider(
    parameters: &RequestClassifierParameters,
) -> Result<RequestClassifierFactory, RequestClassifierProviderError> {
    let parameters: Parameters = parameters.deserialize()?;
    if !(1..=60_000).contains(&parameters.max_wait_ms) {
        return Err(RequestClassifierProviderError::new(
            "max_wait_ms must be between 1 and 60000",
        ));
    }
    let budget = Duration::from_millis(parameters.max_wait_ms);
    Ok(Arc::new(move |_context| Box::new(QueueBudget { budget })))
}
```

Each factory-created classifier owns its state. Separate frontend replicas have separate admission budgets unless the plugin explicitly shares them.

### Register the Classifier

Expose a registration function from `classifier/src/lib.rs`:

```rust
use dynamo_kv_router::plugins::RouterPluginRegistry;
use dynamo_kv_router::plugins::request_classifier::RequestClassifierRegistryError;

pub fn register(
    registry: &mut RouterPluginRegistry,
) -> Result<(), RequestClassifierRegistryError> {
    registry.register_request_classifier("acme-queue-budget", Arc::new(provider))
}
```

Call it from `catalog/src/lib.rs`:

```rust
use dynamo_kv_router::plugins::RouterPluginRegistry;
use dynamo_kv_router::plugins::request_classifier::RequestClassifierRegistryError;

pub fn register(
    registry: &mut RouterPluginRegistry,
) -> Result<(), RequestClassifierRegistryError> {
    acme_admission::register(registry)
}
```

If you already have a worker-selection catalog, add the classifier to that catalog instead. One catalog can register both kinds of plugin.

### Configure the Classifier

Save this as `$PLUGIN_DIR/admission.yaml`:

```yaml
request_classifier:
  type: acme-queue-budget
  parameters:
    max_wait_ms: 2000

policy_classes:
  - name: standard
    queue_policy: fcfs
    quantum: 1
    prefill_busy_threshold_frac: 1.0
```

The `type` selects the registered provider; `parameters` supplies its configuration. Unknown types, duplicate registrations, and invalid parameters stop startup. Omit `request_classifier` to use Dynamo's pass-through behavior.

The policy class enables queueing when every eligible worker's active prefill tokens exceed its `max_num_batched_tokens`. Requests wait in the router until a worker is available or the two-second budget expires. Without a busy threshold, requests proceed to workers, where the classifier's deadline cannot limit their wait. See [Policy-Class Queues](configuration-and-tuning.md#policy-class-queues) to tune queueing for your workload.

## Available Inputs and Decisions

### Request Inputs

`classify` receives a `ClassifyRequest`. Its `info()` returns a `RequestInfo`, the request facts every stage reads. A [worker-selection](custom-worker-selection.mdx#request) policy reads the same `RequestInfo` from its request, and a dispatch gate from its `DispatchHead`:

| `RequestInfo` accessor | Meaning |
|---|---|
| `request_id()` | Optional request ID, also used in lifecycle events |
| `session_context()` | Optional session identity, final marker, input trigger, and captured [agent headers](../../../../use-cases/agents/session-ids.mdx#agent-headers) |
| `isl_tokens()` | Input sequence length in tokens, the size the scheduler uses |
| `pinned_worker()` | Exact worker and rank the caller requires, if any. A classifier's soft selection target cannot override it |
| `expected_output_tokens()` | Output length expected for the request, in tokens, if the frontend that received it supplies one. The OpenAI-compatible endpoints pass the caller's estimate (`nvext.agent_hints.osl`); vLLM's `/inference/v1/generate` passes the request's `max_tokens`, which is a cap and not an estimate; the Decision APIs pass the zero or one token their scoring request generates |
| `priority_jump()` | The caller's priority within its strict tier of the router queue; zero when the caller sent none. A larger value is served sooner under the `fcfs`, `lcfs`, and `wspt` queue policies (under `fcfs` it is a head start in seconds); `edf` does not use it. The queue treats a negative value as zero |
| `strict_priority()` | The caller's strict priority tier; zero when the caller sent none. A queue with the `fcfs`, `lcfs`, or `wspt` policy serves a larger value first; `edf`, the default for a policy class in the policy file, does not use it |

What exists only while a request is classified is on the `ClassifyRequest` itself:

| Accessor | Meaning |
|---|---|
| `scheduling_cost_tokens()` | Estimated uncached input tokens, or the classifier's override |
| `policy_class()` | Requested policy class, or the classifier's override |
| `reject_thresholds()` | Router-wide busy thresholds, read when classification started. Selection skips a worker past them and rejects the request when none remains. The value does not expose its limits: `is_configured()` says whether any limit is set, and `has_room()` checks one rank |
| `ingress_at()` | Original router ingress time |
| `due_at()` | Queue deadline set by the classifier, if any |
| `progress().context_tokens()` | Live context high-water mark from input and generated tokens; this measures logical context, not physical KV occupancy |
| `progress().reply_tool_call()` | Whether the reply ended in a tool call (`finish_reason: tool_calls` on any choice of the chat response stream). `None` until a choice finishes, which can be shortly after the request's terminal event, so keep the `progress()` handle to read it later. It describes the reply, not its delivery to the client. It stays `None` when the reply did not finish, for `/v1/completions`, with a Python chat processor, and when the router runs outside the frontend process |
| `progress().reply_single_choice_stop()` | Whether the native chat frontend observed a single-choice `stop` after tool parsing. Another finish reason or a subsequent stream error can disqualify the stop. Returns `None` until a choice finishes. The signal can arrive after the request's terminal event and describes the reply stream. |

### Router Context

The factory receives a `RequestClassifierContext` with router-wide information:

| Accessor | Meaning |
|---|---|
| `block_size()` | Tokens per KV block. It can change when a disaggregated prefill worker set is replaced, so read it where you use it, not once in the factory |
| `workers()` | Registered worker ranks from cached discovery information, updated as worker registrations change |

Each entry returned by `workers()` is the same `WorkerInfo` that [worker-selection plugins](custom-worker-selection.mdx) read:

| Accessor | Meaning |
|---|---|
| `worker()` | Worker ID and data-parallel rank, returned as `WorkerWithDpRank` |
| `max_num_batched_tokens()` | Advertised prefill tokens per engine step for this rank, or `None` when unavailable |
| `total_kv_blocks()` | Advertised total KV-block capacity for this rank, or `None` when unavailable; this is not the number of free blocks |

### Worker Inputs

A classifier reads workers through `WorkerCandidates`, the view a [worker-selection](custom-worker-selection.mdx) filter or scorer reads: one `WorkerCandidate` per eligible worker rank, with the same accessors. Declare the groups in `required_worker_inputs`; `classify` receives them as `workers`:

```rust
use dynamo_kv_router::plugins::request_classifier::{
    ClassifyRequest, RequestClassifier, RequestClassifierError, WorkerCandidates,
};
use dynamo_kv_router::plugins::WorkerInputs;

struct LoadAwareClass {
    max_active_requests: usize,
}

impl RequestClassifier for LoadAwareClass {
    fn required_worker_inputs(&self) -> WorkerInputs {
        WorkerInputs::LOAD
    }

    fn classify(
        &mut self,
        mut request: ClassifyRequest,
        workers: WorkerCandidates<'_>,
    ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
        // Count only observed loads, and require at least one.
        let mut loads = workers
            .iter()
            .filter_map(|worker| worker.load())
            .filter(|load| load.is_available())
            .peekable();
        let saturated = loads.peek().is_some()
            && loads.all(|load| load.active_requests() >= self.max_active_requests);
        if saturated {
            request.set_policy_class("batch");
        }
        Ok(request)
    }
}
```

The rows and their accessors are the ones worker selection uses, so `CACHE`, `LOAD`, and `PREFERRED_TAINT` mean the same thing in both plugins, and a value added to a group is readable in both. See [Optional Worker Inputs](custom-worker-selection.mdx#optional-worker-inputs) for each accessor. A group that only a selection supplies, such as `KV_COPY`, reads as `None` in a classifier. Dynamo reads `required_worker_inputs` once, when it installs the classifier. With the default `WorkerInputs::NONE`, Dynamo builds no rows and `workers` is empty.

- Rows cover each worker rank that is eligible for the request, including overloaded workers. Row order is unspecified.
- `workers` is a snapshot taken for this `classify` call and is lent only for its duration. Dynamo frees the rows when `classify` returns. Do not treat a copy as current load when the request dispatches later.
- Worker selection takes its own snapshot when it picks a worker, so it can pick a different worker than the classifier expected. Use `set_worker_selection_target` to state a preference.

Every row also returns its `WorkerInfo` from `info()` without a declaration. To ask whether a rank has room, declare `WorkerInputs::LOAD` and call `has_room` on the request's `reject_thresholds()` with the row's `load()` and `info().capacity()`. This is a rank-level check on one row, the same one the router runs: `reject_thresholds().has_room(...)` says whether this rank is within the reject thresholds (selection skips a worker only when all of its ranks are past them).

To test a classifier, use `dynamo_kv_router::plugins::testing` from the classifier crate's test module. `SelectionCase::classify` runs the classifier on a case a test describes: it builds the request and the worker rows from the case, as the Router builds both from one request, so the request's ID, session, pinned worker, and cached tokens agree with the workers the classifier reads. To set the expected output length and the priorities that `request.info()` returns, call `SelectionCase::expected_output_tokens` and `SelectionCase::priority` on the case. For a classifier that reads no workers, `plugins::testing::classify_request` builds a request from its input length, request ID, session, and pinned worker, with the expected output length and the priorities unset, and `plugins::testing::classify` runs the classifier on it with no worker rows. To test a [dispatch gate](#hold-queued-requests-with-a-dispatch-gate), call `SelectionCase::dispatch_head`, which builds the queue head the gate is shown from the same case; it returns the experimental `DispatchHead`. For a registration test, `plugins::testing::registered_classifier` builds the classifier a registry holds under a type name from parameters written as a policy file writes them, in YAML, so a test can check that the provider accepts good parameters and rejects bad ones.

### Admission Decisions

| Setter | Effect |
|---|---|
| `set_policy_class(name)` | Select a configured policy class by name |
| `set_due_at(instant)` | Set a deadline for router queue waiting; it replaces the class `slo_ttft_ms` as the request's due time |
| `set_scheduling_cost_tokens(tokens)` | Override the cost used by queue scheduling |
| `set_worker_selection_target(worker)` | Set a soft worker/rank preference, subject to hard pins and eligibility |
| `clear_worker_selection_target()` | Clear the soft preference |
| `set_backend_priority(priority)` | Replace the soft `priority` forwarded to the backend engine, where a higher value is served first. Router queue order does not change |

Use a class name from the [router policy configuration](configuration-and-tuning.md) with `set_policy_class`. A name that matches no configured class fails the request; it does not fall back to the default class. Dynamo refreshes cache estimates when the admitted request enters the queue and applies the classifier's explicit overrides.

## Hold Requests and Track Their Lifecycle

`classify` cannot wait: it runs under the router-wide classifier lock and returns at once. A request that may become admissible later, such as when another request finishes or a paused session resumes, is held in the router queue by a dispatch gate. The queue keeps the request's order, class budget, expiry, and wakeups. The gate can rank lane heads and decide which may dispatch.

### Hold Queued Requests With a Dispatch Gate

> [!NOTE]
> The dispatch gate is experimental. `DispatchGate`, `DispatchDecision`, `DispatchHead`, `DispatchRecheck`, and `LaneKey` are in `plugins::experimental::dispatch_gate` and may change or be removed in any release. Classifying requests without a gate uses only `plugins::request_classifier`.

Implement `DispatchGate` and return it from `dispatch_gate`. In `classify`, give every request the gate may hold a lane key, so a hold blocks only that lane. Dynamo queues every request at once and asks the gate about each queue head before it dispatches:

```rust
use dynamo_kv_router::plugins::experimental::dispatch_gate::{
    DispatchDecision, DispatchGate, DispatchHead, DispatchRecheck,
};
use tokio::time::Instant;

impl RequestClassifier for SessionClassifier {
    fn classify(
        &mut self,
        mut request: ClassifyRequest,
        _workers: WorkerCandidates<'_>,
    ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
        // One lane per session: a held turn waits behind its own session only.
        if let Some(session) = request.info().session_context().map(|s| s.session_id().to_owned()) {
            request.set_lane_key(&session);
        }
        Ok(request)
    }

    fn dispatch_gate(&self) -> Option<Arc<dyn DispatchGate>> {
        Some(Arc::clone(&self.gate) as Arc<dyn DispatchGate>)
    }
}

impl DispatchGate for SessionGate {
    fn check(&self, head: &DispatchHead<'_>) -> DispatchDecision {
        let info = head.info();
        match self.room_for(info.session_context(), info.isl_tokens()) {
            Some(worker) => DispatchDecision::go(Some(worker)),
            // Held long enough: let it go and leave placement to the selector.
            None if Instant::now() >= head.queued_at() + self.max_hold => {
                DispatchDecision::go(None)
            }
            None => DispatchDecision::Hold { until: Some(head.queued_at() + self.max_hold) },
        }
    }

    fn dispatched(&self, head: &DispatchHead<'_>, target: Option<WorkerWithDpRank>) {
        self.reserve(head.info().request_id(), target);
    }

    fn attach(&self, recheck: DispatchRecheck) {
        self.recheck.set(recheck).ok();
    }
}
```

- If the gate ranks requests across lanes, implement the optional `prepare` method. Call `can_dispatch(lane_key, request_id, target)` in preference order, using a `LaneKey` derived from the same value passed to `set_lane_key`. The callback returns true when the request heads that lane and passes the router's capacity check for the proposed target. Stop at the first match. The router can call `prepare` to check readiness. It wakes the selected lane only when draining the queue. Record reservations in `dispatched`.
- `check` runs inside the router's dispatch loop and may be asked more than once about the same head: keep it a read, with no waiting.
- `Hold` keeps the request queued. Dynamo asks again when the gate calls `notify` on the handle it received in `attach`, when the worker set changes, and no later than `until`. A worker freeing capacity does not re-ask a held request, so call `notify` when what the gate waits for changes. An `until` that has already passed sets no timer, so return `Go` once a hold should end rather than a past `until`. A held request still spends its policy class's waiting budget.
- `Go` lets the request through Dynamo's own capacity checks; `target` becomes its soft worker preference unless it carries a hard pin. Use `DispatchDecision::Go { target, backend_priority: Some(priority) }` to override the backend priority set during classification. `DispatchDecision::go(target)` preserves that priority. `dispatched` runs once when Dynamo takes the request out of the queue, before selection. Admission can still fail, and the request's lifecycle then ends with `Aborted`.
- Lanes are the classifier's to assign: call `set_lane_key` in `classify`, with the session id, say, and requests that share a key wait in one lane of their own. Key every request the gate may hold: a held request without a lane key sits at the front of its class's shared queue and blocks the requests behind it. Without a key, a request waits in its pinned worker's lane or the shared queue, exactly as it does with no classifier installed.
- A class with a zero queue limit never queues, so Dynamo admits its requests without asking the gate. The classifier learns of them from `Sent`. Do not give gated traffic such a class if every request must pass the gate.

Implement `on_event` when the classifier tracks active requests or session capacity. For example, use completion or abort events to release capacity and wake waiting requests:

| Event | Use |
|---|---|
| `Sent` | Record the worker/rank used for dispatch |
| `Responding` | Observe that the worker has started responding |
| `Completed` | Release request state and read final context-token usage when available |
| `Aborted` | Release request state after rejection, cancellation, or failure |

In disaggregated serving, an event's `worker` is a prefill worker, including while a decode worker streams the response. The decode worker is not reported, and the `workers` view and a gate's targets are prefill workers. `Sent`, `Responding`, and `Completed` name the prefill worker that received the request. `Aborted` names the prefill worker that was selected, also when dispatch to it failed, and names none when the request failed before selection. No retry is classified again. A retry on a KV-routed prefill hop reports the prefill worker it is sent to. A retry that runs while the decode worker set has no prefill worker set to pair with, or while the prefill hop is not KV-routed, reports no worker of its own, and its final event names the prefill worker of the classified attempt.

Dynamo delivers events in lifecycle order. Keep callbacks short so they do not delay new admission decisions, and release waiting-request state when a client cancels. For a working stateful implementation, see the [ThunderAgent classifier](https://github.com/ai-dynamo/dynamo/blob/main/lib/router/plugins/builtin/src/thunderagent/request_classifier/mod.rs).

## Link the Classifier Into Dynamo

Add the catalog to the Python binding manifest. Keep the dependency alias `dynamo-worker-selection-policy-catalog`, which supports both worker-selection policies and request classifiers:

```bash
cargo add \
  --manifest-path "$DYNAMO_DIR/lib/bindings/python/Cargo.toml" \
  --optional \
  --rename dynamo-worker-selection-policy-catalog \
  --path "$PLUGIN_DIR/catalog" \
  acme-admission-catalog
```

The catalog adds custom plugins alongside Dynamo's built-ins. Custom plugins are linked at build time; YAML selects the registered type at startup.

In a [source-build environment](../../../advanced-customizations/building-from-source.md), activate the checkout's virtual environment and build the extension with the catalog:

```bash
cd "$DYNAMO_DIR"
source .venv/bin/activate
cd lib/bindings/python
CARGO_TARGET_DIR="$DYNAMO_DIR/target" maturin develop --uv --features custom-policy
cd "$DYNAMO_DIR"
uv pip install -e .
```

Start the frontend against existing workers with matching discovery configuration:

```bash
DYN_HTTP_OVERLOAD_STATUS_CODE=429 python3 -m dynamo.frontend \
  --router-mode kv \
  --router-policy-config "$PLUGIN_DIR/admission.yaml"
```
