<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# The router plugin surface

> [!WARNING]
> **Experimental.** These APIs can change in a minor release. The dispatch gate has no compatibility promise at all.

A Dynamo router plugin is a Rust crate linked into the frontend. It can be a request classifier, a worker-selection policy, or both. Together they form a framework for scheduling problems: who is served first, who waits, who is refused, and which worker runs what.

This page is a map. For each part it says how the [session scheduler](../README.md) uses it and what else you could use it for. The exact types and rules are in the [Custom Routing API Reference][api], and the step-by-step guides are [Write an Admission Control Plugin][admission] and [Write Custom Routing Strategies][selection].

In the tables, **Origin** says whether Dynamo had the part before the session scheduler ("existing") or gained it for the scheduler ("added"). Files are under [`lib/router/plugins/session-scheduler/src`](../../../lib/router/plugins/session-scheduler/src).

## What a plugin can see

| What | Interface | Origin | The session scheduler uses it for | You could also use it for |
| --- | --- | --- | --- | --- |
| The request's size and expected output | `ClassifyRequest::info()`: `isl_tokens`, `expected_output_tokens` | Existing | KV booking and forecasts (`plugin.rs`) | Sending long prompts to a class of their own |
| Session, parent and end of session | `session_context()` | Existing | Families and seats (`session.rs`) | Per-session budgets, or keeping an agent run on one worker |
| Turn ID and hints from the client | `agent_headers()`: `x-dynamo-turn-id`, `x-dynamo-hint-*` | Added; other agent headers existing | Retries, stopping points, idle seats (`inputs.rs`) | Any hint you agree on with your client. New hint names need no change in Dynamo |
| Who sent it | `progress().metadata()` with `RequestInputs::METADATA`, from the `x-dynamo-meta-*` headers | Added | Tenant and tier (`inputs.rs`, `classify.rs`) | Quotas per customer, region or product |
| The classes and their targets | `RequestClassifierParameters::policy_classes()` | Added, with `slo_itl_ms` | What "on time" means (`config.rs`) | Any scheduler that works towards a latency target |
| What each worker has cached, and its load | `WorkerInputs::CACHE`, `WorkerInputs::LOAD` | Existing | The price of a prompt and the prefill backlog (`plugin.rs`) | Admitting only what is warm, or holding cold prompts at peak |
| Blocks in a shared Mooncake pool | `shared_hits()` with `--shared-cache-type vllm_mooncake` | Interface existing, this pool added | Pricing a prompt that any worker can load (`plugin.rs`) | Choosing a worker by load when every worker can reach the cache |
| Both worker pools | `RequestClassifierContext::pool(role)` | Added | KV budgets and decode workers (`inputs.rs`) | Holding prefill while decode is full, or an autoscaling signal |
| What the engines did | `RequestClassifierContext::forward_passes()` | Added | Fitting the step times (`forecast.rs`) | Finding a slow worker, or measuring a speed table |
| What a pass did for each request | `ForwardPass::request_detail` | Added, vLLM only | A model of each prefill queue (`queue_model.rs`) | Showing where a slow first token spent its time |
| Passes that did not arrive | `ForwardPass::missed_reports` | Added | Not used yet; the frontend logs a warning | Trusting the engine figures less when some are missing |
| What happened to a request | `on_event`: `Sent`, `Responding`, `Completed`, `Aborted` | Existing; time, finish reason and abort reason added | Judging each turn, freeing seats (`scheduler/progress.rs`) | Tokens per tenant, billing, learned output lengths |
| Prefill and decode apart | `on_event`: `PrefillDone`, `DecodeSent` | Added | Counting the turns on each decode worker (`decode_ledger.rs`) | Transfer times, or decode placement of your own |
| The time | `RequestClassifierContext::now()` | Added | Every clock in the plugin (`clock.rs`) | Tests on simulated time |

Metadata and headers are what the caller sent. Trust them only where your gateway sets them and strips the client's own.

## What a plugin can do

| What | Interface | Origin | The session scheduler uses it for | You could also use it for |
| --- | --- | --- | --- | --- |
| Refuse | Return an error from `classify` | Existing | 429 for a new family that would wait too long (`scheduler/rotation_gate.rs`) | Rate limits, maximum prompt size |
| Order | `set_policy_class`, `set_due_at`, `set_scheduling_cost_tokens` | Existing | The due time of a waiting turn (`plugin.rs`) | Shortest job first with your own idea of short |
| Limit a wait without changing the order | `set_expiry_at`. With `set_due_at` as well, the due time only orders and the expiry only refuses | Added | Turns of subagents: ordered by the first-token target, refused at the wait limit (`plugin.rs`) | Any "give up after" rule |
| Keep a hold from blocking others | `set_lane_key` | Existing | One lane per session (`plugin.rs`) | One lane per tenant or per tool |
| Hold and admit | `dispatch_gate()`, `DispatchGate::check` | Existing, experimental | Seats: every hold reason (`scheduler/gate.rs`) | Concurrency limits, waiting for a tool or a cache load |
| Ask again | `DispatchRecheck::notify` | Existing, experimental | After each event that frees room (`plugin.rs`) | Waking held work from any signal you have |
| Work on time, not only on requests | `tick_interval`, `tick`, `next_wakeup` | Added | Idle seats, rotation, reports (`scheduler/seats.rs`) | Expiring reservations, moving a limit slowly |
| Pick the worker | `WorkerSelectionPolicy` with filters, scorers and a picker | Existing | The decode picker (`decode.rs`) | Pools per tenant, or draining a worker |
| Prefer a worker, or set the engine's priority | `set_worker_selection_target`, `set_backend_priority` | Existing | Not used | Sticky sessions; engines that order by priority |
| Export metrics | `RequestClassifierContext::metrics()` | Added | Everything on its dashboard (`telemetry.rs`, `metrics.rs`) | Your own dashboard, on the router's `/metrics` |

Three changes for the scheduler are not calls but guarantees of the router:

- **A waiting request moves** to the new queue when the set of prefill workers is replaced, and is classified only once.
- **A held request ends when its client leaves.** It gets `Aborted` with the reason `Cancelled` at once, so the gate can look at the requests behind it.
- **No request passes unseen.** With a classifier configured and no active prefill pool, a request gets a retryable 503 instead of going to decode unclassified. A classifier that only observes might prefer to keep serving; that choice cannot be made per plugin yet.

[`DESIGN.md`](../../../lib/router/plugins/session-scheduler/DESIGN.md#11-core-changes-made-for-the-plugin) lists the change behind each "added" row.

## Gaps and workarounds

Building a full scheduler on this surface showed what is missing. Expect to meet the same gaps.

| Missing | What the session scheduler does instead |
| --- | --- |
| A worker-selection policy gets no classifier context: no pools, passes, metrics or clock | The classifier fills a slot that its picker reads (`decode.rs`). A frontend can have several schedulers, one per model or per set of decode workers during a rollout, so the picker looks up which one sent the request. |
| The router keeps no count of decode turns by tier or class | It counts them from its own picks and the events (`decode_ledger.rs`). A pick counts at once, because events arrive a little later. |
| There is no hold between prefill and decode, and no way to take a request back from an engine's queue | It decides everything before prefill, and holds a turn there while no decode worker has a free slot. |
| The wait limit is set once, when the turn arrives. A gate cannot lift it after it has answered go | A turn that is let go just before its limit, and then finds no prefill room, is refused. It keeps its place, but the retry can wait for the whole limit again. |
| The size and load speed of a shared pool are not reported, nor are the engine's long-prompt settings | The operator types them into the policy (`engine_and_cache`). |
| A pool served by `kvcr-service` registers no size | The same: type it in as a shared pool. |
| Engines report only the KV of active requests, not what is cached | It books KV itself. Its drift alarm compares unlike figures on such engines, and is off with a shared pool. |
| Only the prefill pool's rows carry cache and load; the decode pool shows capacity and KV use | It keeps its own limit per decode worker (`worker_limits.rs`). |
| State lives in one frontend process | It runs with one replica per model. |
| One classifier runs per frontend | Rules cannot be stacked. Combine them in one plugin. |
| Standalone selection, including the Endpoint Picker Provider (EPP), runs no classifier | None. Use the embedded router. |
| Online replay runs no classifier | Use offline replay, which runs the classifier and its gate on simulated time. |

## Write your own

Start with the smallest thing that solves your problem. Many need no gate:

| You want to | You need | Start from |
| --- | --- | --- |
| Change the class, order or cost of requests | `classify` | [Write an Admission Control Plugin][admission-build] |
| Pick workers differently | A worker-selection policy | [Write Custom Routing Strategies][selection] and the [example crates](../../router/custom-policy-example) |
| Hold requests until something happens | `classify`, a gate and `on_event` | The plugin below |
| Work with agent sessions on aggregated workers | A gate with a session table | [ThunderAgent](../../../lib/router/plugins/builtin/src/thunderagent/request_classifier/mod.rs) |
| Keep promises per tier under overload | All of the above | The session scheduler |

### The smallest scheduler

This plugin lets at most a set number of each tier's requests run at once. The rest wait in the router and are refused after a limit. It uses six parts of the surface: metadata, a lane, an expiry, the gate, events and metrics.

```rust
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use async_trait::async_trait;
use dynamo_kv_router::plugins::RouterPluginRegistry;
use dynamo_kv_router::plugins::experimental::dispatch_gate::{
    DispatchDecision, DispatchGate, DispatchHead, DispatchRecheck,
};
use dynamo_kv_router::plugins::request_classifier::prometheus::{GaugeVec, Opts};
use dynamo_kv_router::plugins::request_classifier::*;

#[derive(Clone, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameters {
    /// The most requests of each tier that may run at once. A tier not listed has no limit.
    running: BTreeMap<String, usize>,
    max_wait_ms: u64,
}

/// A request that waits or runs.
struct Tracked {
    tier: String,
    running: bool,
}

struct TierGate {
    limits: BTreeMap<String, usize>,
    requests: Mutex<HashMap<String, Tracked>>,
    recheck: OnceLock<DispatchRecheck>,
    gauge: GaugeVec,
}

impl TierGate {
    fn running(&self, requests: &HashMap<String, Tracked>, tier: &str) -> usize {
        requests
            .values()
            .filter(|r| r.running && r.tier == tier)
            .count()
    }

    fn export(&self, requests: &HashMap<String, Tracked>) {
        // Only configured tiers become label values: a client could send any name.
        for tier in self.limits.keys() {
            let running = self.running(requests, tier) as f64;
            self.gauge.with_label_values(&[tier.as_str()]).set(running);
        }
    }

    fn ended(&self, request_id: &str) {
        let mut requests = self.requests.lock().unwrap();
        requests.remove(request_id);
        self.export(&requests);
        drop(requests);
        // There may be room now: ask about the held requests again.
        if let Some(recheck) = self.recheck.get() {
            recheck.notify();
        }
    }
}

impl DispatchGate for TierGate {
    fn check(&self, head: &DispatchHead<'_>) -> DispatchDecision {
        let requests = self.requests.lock().unwrap();
        let tracked = head.info().request_id().and_then(|id| requests.get(id));
        let limit = tracked.and_then(|r| self.limits.get(&r.tier));
        match (tracked, limit) {
            (Some(r), Some(limit)) if self.running(&requests, &r.tier) >= *limit => {
                DispatchDecision::Hold { until: None }
            }
            _ => DispatchDecision::go(None),
        }
    }

    fn dispatched(&self, head: &DispatchHead<'_>, _target: Option<WorkerWithDpRank>) {
        let mut requests = self.requests.lock().unwrap();
        if let Some(r) = head.info().request_id().and_then(|id| requests.get_mut(id)) {
            r.running = true;
        }
        self.export(&requests);
    }

    fn attach(&self, recheck: DispatchRecheck) {
        self.recheck.set(recheck).ok();
    }
}

struct TierLimit {
    gate: Arc<TierGate>,
    max_wait: Duration,
}

#[async_trait]
impl RequestClassifier for TierLimit {
    fn required_request_inputs(&self) -> RequestInputs {
        RequestInputs::METADATA
    }

    fn classify(
        &mut self,
        mut request: ClassifyRequest,
        _workers: WorkerCandidates<'_>,
    ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
        let Some(id) = request.info().request_id().map(str::to_owned) else {
            return Ok(request);
        };
        // From the `x-dynamo-meta-tier` header, which your gateway must set.
        let tier = request.progress().metadata().get("tier").cloned();
        let tier = tier.unwrap_or_else(|| "none".to_owned());
        // One lane per tier: a held tier does not block another.
        request.set_lane_key(&tier);
        // Refuse a request that still waits then, and leave the queue's order alone.
        request.set_expiry_at(request.ingress_at() + self.max_wait);
        let tracked = Tracked {
            tier,
            running: false,
        };
        self.gate.requests.lock().unwrap().insert(id, tracked);
        Ok(request)
    }

    async fn on_event(&mut self, event: ClassifyEvent) {
        if let ClassifyEvent::Completed { request_id, .. }
        | ClassifyEvent::Aborted { request_id, .. } = event
        {
            self.gate.ended(&request_id);
        }
    }

    fn dispatch_gate(&self) -> Option<Arc<dyn DispatchGate>> {
        Some(Arc::clone(&self.gate) as Arc<dyn DispatchGate>)
    }
}

fn provider(
    parameters: &RequestClassifierParameters,
) -> Result<RequestClassifierFactory, RequestClassifierProviderError> {
    let parameters: Parameters = parameters.deserialize()?;
    Ok(Arc::new(move |context| {
        let name = Opts::new("tier_limit_running", "Requests running now, by tier");
        let gauge = GaugeVec::new(name, &["tier"]).expect("a valid metric");
        context.metrics().register(Box::new(gauge.clone())).ok();
        Box::new(TierLimit {
            gate: Arc::new(TierGate {
                limits: parameters.running.clone(),
                requests: Mutex::default(),
                recheck: OnceLock::new(),
                gauge,
            }),
            max_wait: Duration::from_millis(parameters.max_wait_ms),
        })
    }))
}

pub fn register(registry: &mut RouterPluginRegistry) -> Result<(), RequestClassifierRegistryError> {
    registry.register_request_classifier("tier-limit", Arc::new(provider))
}
```

Create the crate and its catalog, link them and start the frontend as in [Write an Admission Control Plugin][admission-crates]. This crate also needs `async-trait`, and no `dynamo-runtime`. Select it in the policy file:

```yaml
request_classifier:
  type: tier-limit
  parameters:
    running: {gold: 64, silver: 16}
    max_wait_ms: 60000
```

Test it without a router. `plugins::testing` builds the requests, the policy and the queue heads:

```rust
#[cfg(test)]
mod tests {
    use dynamo_kv_router::plugins::testing::*;

    use super::*;

    #[tokio::test]
    async fn a_tier_at_its_limit_is_held_until_a_request_ends() {
        let mut registry = RouterPluginRegistry::default();
        register(&mut registry).unwrap();
        let file = "
request_classifier:
  type: tier-limit
  parameters: {running: {silver: 1}, max_wait_ms: 60000}
";
        let context = RequestClassifierContext::new(16, Vec::new);
        let mut limit = classifier_from_policy_file(&registry, file, context)
            .unwrap()
            .unwrap();
        let gate = limit.dispatch_gate().unwrap();

        let case = |id: &str| SelectionCase::new(64, 16).request_id(id);
        for id in ["a", "b"] {
            let request = classify_request(64, Some(id), None, None);
            let request = with_metadata(request, &[("tier".into(), "silver".into())].into());
            classify(&mut *limit, request).unwrap();
        }
        let (a, b) = (case("a"), case("b"));
        assert_eq!(
            gate.check(&a.dispatch_head("standard")),
            DispatchDecision::go(None)
        );
        gate.dispatched(&a.dispatch_head("standard"), None);
        let held = DispatchDecision::Hold { until: None };
        assert_eq!(gate.check(&b.dispatch_head("standard")), held);

        limit
            .on_event(ClassifyEvent::Aborted {
                request_id: "a".into(),
                worker: None,
                error: None,
                reason: AbortReason::Cancelled,
                at: tokio::time::Instant::now(),
            })
            .await;
        assert_eq!(
            gate.check(&b.dispatch_head("standard")),
            DispatchDecision::go(None)
        );
    }
}
```

What it leaves out is what makes scheduling hard: a session is many requests, a limit in requests says nothing about KV or latency, and nobody in line has a turn that is due. Add those one at a time.

### What you can reuse from the session scheduler

The crate has no public library promise yet, so copy what you need. These parts are mechanics and carry over to other policies:

| Module | What it gives you |
| --- | --- |
| `clock` | One source of time for live runs and tests |
| `inputs` | Every input behind a small trait, with fixed versions for tests |
| `decode_ledger` | Turns on each decode worker, by tag |
| `forecast`, `queue_model` | Step times fitted to forward passes, and a model of vLLM's prefill queue |
| `decision_log`, `stats` | One JSON line per decision, and a count of how often each rule fired |
| `turnover`, `wait_error` | How fast seats change hands, and how wrong recent forecasts were |

These parts are policy. They hold our answers to who goes first, and yours may differ:

| Module | The choice in it |
| --- | --- |
| `fairness` | Service order, and whose seat moves |
| `admission` | Which checks a new seat must pass, and which tiers skip them |
| `rotation` | When a new family is refused at once |
| `steering`, `worker_limits` | How far best-effort work gives way, and which workers it gets |
| `config`, `policy` | The keys and their defaults |

## What has been tested

- The interface and the session scheduler pass their unit and router tests, and have run in a live router with mock workers.
- `tier-limit`: the code above compiles and its test passes against this build. It has not run in a frontend.
- The session scheduler ran on GPUs, with vLLM and a real Mooncake pool: see [Live runs on GPUs](how-it-works.md#live-runs-on-gpus). In case A the branch as a whole ran there, as wheels built from it. The other runs used development builds with the same scheduler code.

## Next steps

- [Request Classifier and Queue][queue]: how the stages fit together.
- [Custom Routing API Reference][api-classifier]: every accessor and rule.
- [How it works](how-it-works.md): the session scheduler's own design.

[admission]: ../../../docs/fern/pages/developer-guide/knowledge-base/modular-components/router/custom-admission-control.md
[admission-build]: ../../../docs/fern/pages/developer-guide/knowledge-base/modular-components/router/custom-admission-control.md#build-the-classifier
[admission-crates]: ../../../docs/fern/pages/developer-guide/knowledge-base/modular-components/router/custom-admission-control.md#create-the-classifier-and-catalog-crates
[api]: ../../../docs/fern/pages/developer-guide/knowledge-base/modular-components/router/custom-routing-api-reference.md
[api-classifier]: ../../../docs/fern/pages/developer-guide/knowledge-base/modular-components/router/custom-routing-api-reference.md#request-classifier
[queue]: ../../../docs/fern/pages/developer-guide/knowledge-base/modular-components/router/request-classifier-and-queue.mdx
[selection]: ../../../docs/fern/pages/developer-guide/knowledge-base/modular-components/router/custom-worker-selection.mdx
