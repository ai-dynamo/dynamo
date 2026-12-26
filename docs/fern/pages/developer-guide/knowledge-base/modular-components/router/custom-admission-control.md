---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Write an Admission Control Plugin
subtitle: Queue, hold, or reject requests with a Rust request classifier
---

> [!WARNING]
> **Experimental.** The request-classifier API and its inputs can change.

Implement `RequestClassifier` to control how NVIDIA Dynamo queues a request in the KV router: set its policy class, deadline, cost, preferred worker or backend priority, reject it, or hold it in the queue with a dispatch gate until capacity or a session is ready.

Two built-in classifiers use this API: [ThunderAgent](../../../../use-cases/agents/thunderagent-program-scheduler.md#native-frontend-plugin) holds turns of paused or busy sessions, and [output-length prediction](../../../../use-cases/agents/priority-scheduling.mdx#prioritize-short-replies-automatically) sets each request's backend priority. Select one in the router policy file if it fits. Write your own when you need a different admission rule.

## How It Works

Dynamo calls `classify` before it queues a request. It runs synchronously and returns the request, with any decisions it set, or an error that rejects it. A classifier that must wait for something returns a dispatch gate, which Dynamo asks about each queue head before dispatch.

![An incoming request goes to your RequestClassifier plugin. Its classify function either rejects the request, which returns an error to the client, or queues it with any policy class, queue deadline, scheduling cost, preferred workers, or backend priority it sets. Dynamo puts the request in its scheduling queue. Before dispatching each queue head, Dynamo asks the optional dispatch gate. Go sends the request to worker selection and dispatch. Hold keeps it queued until the gate calls notify, the worker set changes, or the hold deadline passes.](../../../../../assets/img/router-admission-control-flow.svg)

- A classifier works with built-in or [custom worker selection](custom-worker-selection.mdx). Dynamo still enforces eligibility, hard pins and reservations.
- It runs in the embedded KV router of `dynamo.frontend`, on aggregated routing and, in disaggregated serving, on the prefill hop. There Dynamo classifies, queues and gates a request before remote prefill starts, and the decode hop does not queue it again.
- In disaggregated serving the prefill hop must use KV routing. When the decode worker set has no prefill worker set to pair with, or the prefill hop uses another router mode, Dynamo serves disaggregated requests without classifying or queueing them and logs a warning. While a paired prefill worker set is still activating, requests fail with a retryable error.
- Standalone selection, including the standalone EPP, does not support a configured classifier.

## Build the Classifier

This example limits how long a request may wait in the router queue, measured from ingress. It rejects requests whose budget has already run out and admits the rest with that deadline.

### Create the Classifier and Catalog Crates

```bash
export DYNAMO_DIR=/work/dynamo
export PLUGIN_DIR=/work/acme-admission
mkdir -p "$PLUGIN_DIR"
cargo init --lib --name acme-admission "$PLUGIN_DIR/classifier"
cargo init --lib --name acme-admission-catalog "$PLUGIN_DIR/catalog"
```

```bash
cargo add --manifest-path "$PLUGIN_DIR/classifier/Cargo.toml" --path "$DYNAMO_DIR/lib/router/kv-router" dynamo-kv-router
cargo add --manifest-path "$PLUGIN_DIR/classifier/Cargo.toml" --path "$DYNAMO_DIR/lib/runtime" dynamo-runtime
cargo add --manifest-path "$PLUGIN_DIR/classifier/Cargo.toml" serde --features derive
cargo add --manifest-path "$PLUGIN_DIR/classifier/Cargo.toml" tokio --features time
```

```bash
cargo add --manifest-path "$PLUGIN_DIR/catalog/Cargo.toml" --path "$PLUGIN_DIR/classifier" acme-admission
cargo add --manifest-path "$PLUGIN_DIR/catalog/Cargo.toml" --path "$DYNAMO_DIR/lib/router/kv-router" dynamo-kv-router
```

### Classify Requests

Put the classifier in `classifier/src/lib.rs`. `set_due_at` tells Dynamo when to stop queueing the request; it replaces the class's `slo_ttft_ms`, and an `edf` class orders by it:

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

`ErrorClass::CapacityExhausted` returns HTTP 529 by default, or 429 with `DYN_HTTP_OVERLOAD_STATUS_CODE=429`. Use `ErrorClass::RateLimited` for caller-specific limits.

### Parse Parameters and Create the Factory

Dynamo calls the provider at startup to validate the YAML parameters, then uses the factory to create one classifier per model router. Each classifier owns its state, so separate frontend replicas have separate budgets unless the plugin shares them.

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

### Register the Classifier

Expose a registration function from `classifier/src/lib.rs` and call it from `catalog/src/lib.rs`. One catalog can register worker-selection policies and classifiers together.

```rust
use dynamo_kv_router::plugins::RouterPluginRegistry;
use dynamo_kv_router::plugins::request_classifier::RequestClassifierRegistryError;

pub fn register(
    registry: &mut RouterPluginRegistry,
) -> Result<(), RequestClassifierRegistryError> {
    registry.register_request_classifier("acme-queue-budget", Arc::new(provider))
}
```

```rust
use dynamo_kv_router::plugins::RouterPluginRegistry;
use dynamo_kv_router::plugins::request_classifier::RequestClassifierRegistryError;

pub fn register(
    registry: &mut RouterPluginRegistry,
) -> Result<(), RequestClassifierRegistryError> {
    acme_admission::register(registry)
}
```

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

`type` selects the registered provider and `parameters` configures it; omit `request_classifier` for pass-through behavior. The class queues requests while every eligible worker's active prefill tokens exceed its `max_num_batched_tokens`, so requests wait until a worker frees up or the two-second budget runs out. Without a busy threshold, requests go straight to workers and the deadline cannot limit their wait. See [Policy-Class Queues](configuration-and-tuning.md#policy-class-queues).

### Read Worker Load

A classifier reads the same worker rows as a worker-selection policy. Declare the input groups it needs in `required_worker_inputs`:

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

The rows are a snapshot for this call only; worker selection takes its own later. To state a preferred worker, use `set_worker_selection_target`.

<a id="request-inputs"></a>

Every request input, worker input and decision setter is in [Request Classifier](custom-routing-api-reference.md#request-classifier) and [Request](custom-routing-api-reference.md#request) in the API reference.

### Test the Classifier

Use `dynamo_kv_router::plugins::testing` from the classifier crate's test module:

1. **With worker rows:** describe a `SelectionCase` and call `SelectionCase::classify`, which builds the request and rows from one case so the request ID, session, pin and cached tokens agree.
2. **Without workers:** build a request with `classify_request` and run `classify`.
3. **A [dispatch gate](#hold-queued-requests-with-a-dispatch-gate):** call `SelectionCase::dispatch_head` to build the queue head the gate sees.
4. **Registration:** `registered_classifier` builds the registered classifier from YAML parameters, so you can check that good values load and bad ones fail.

## Hold Queued Requests With a Dispatch Gate

`classify` cannot wait: it runs under the router-wide classifier lock. To hold a request until another finishes or a paused session resumes, return a dispatch gate. The queue keeps the request's order, class budget, expiry and wakeups; the gate can rank lane heads and decide which may dispatch. The gate API (`DispatchGate`, `DispatchDecision`, `DispatchHead`, `DispatchRecheck`, and `LaneKey`) is experimental, in `plugins::experimental::dispatch_gate`.

Give every request the gate may hold a lane key, so a hold blocks only that lane:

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

- `DispatchHead` shows the head's `info()`, its `policy_class()`, its `class_rank()`, and its `queued_at()`. `class_rank()` is the class's position in the policy file's `policy_classes` list, `0` for the first. The queue itself prefers no class by it; a gate that ranks classes treats a smaller rank as more important, as ThunderAgent's `class_aware` mode does. A test head from `DispatchHead::new` or `SelectionCase::dispatch_head` has rank `0`; chain `with_class_rank` to set another.
- If the gate ranks requests across lanes, implement the optional `prepare` method. Call `can_dispatch(lane_key, request_id, target)` in preference order, using a `LaneKey` derived from the same value passed to `set_lane_key`. The callback returns true when the request heads that lane and passes the router's capacity check for the proposed target. Stop at the first match. The router can call `prepare` to check readiness and wakes the selected lane only when draining the queue. Record reservations in `dispatched`.
- The router orders each lane, so only its head can dispatch, even when a later request in the lane would fit. Call `is_lane_head(lane_key, request_id)` before a queued request affects a decision, such as holding room for it. Ask again on each call to `prepare`, because a new arrival can take the head.
- Keep `check` a read with no waiting; Dynamo may ask it more than once about one head.
- Use `DispatchDecision::Go { target, backend_priority: Some(priority) }` to override the backend priority set during classification; `DispatchDecision::go(target)` preserves that priority.
- Call `notify` on the handle from `attach` when what the gate waits for changes. Freed worker capacity alone does not re-ask a held request.
- Release state from `on_event` on `Completed` and `Aborted`, including when a client cancels.

The full gate and event contract is in [Dispatch Gate](custom-routing-api-reference.md#dispatch-gate). For a stateful example, see the [ThunderAgent classifier](https://github.com/ai-dynamo/dynamo/blob/main/lib/router/plugins/builtin/src/thunderagent/request_classifier/mod.rs).

## Link the Classifier Into Dynamo

Add the catalog to the Python binding manifest. Keep the dependency alias `dynamo-worker-selection-policy-catalog`, which serves both kinds of plugin. Custom plugins are linked at build time and added alongside the built-ins; YAML selects one at startup.

```bash
cargo add \
  --manifest-path "$DYNAMO_DIR/lib/bindings/python/Cargo.toml" \
  --optional \
  --rename dynamo-worker-selection-policy-catalog \
  --path "$PLUGIN_DIR/catalog" \
  acme-admission-catalog
```

In a [source-build environment](../../../advanced-customizations/building-from-source.md), build the extension with the catalog:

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
