---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Router Admission Control
sidebar-title: Router
subtitle: Order requests by policy class and share worker capacity before dispatch
---

Router admission control decides which requests wait in the NVIDIA Dynamo KV router, which waiting
requests proceed, and when to reject work that the router cannot admit. It provides priority and
fair sharing toward the [admission control goal](overview.md#goal).

This page explains the policy and request flow. For configuration fields, defaults, and examples,
see [Policy-Class Queues](../../modular-components/router/configuration-and-tuning.md#policy-class-queues)
and the [Frontend Configuration Reference](../../../../reference/components/frontend-configuration.mdx#active-load-and-queueing).

## Router Components

Within the router, `dynamo-admission` owns policy profiles, the classifier interface, and queue
mechanics. `dynamo-scheduler` coordinates those mechanisms with worker eligibility, slot-tracker load,
worker selection, and capacity booking. `dynamo-kv-router` assembles the components and loads policy
configuration. The host sends admitted work to the selected worker. See
[Router Design](../../modular-components/router/router-design.md) for the surrounding architecture.

## Request Flow

For a class that can retain waiting work, the router:

1. **Classify.** Assigns the request to a policy class. A classifier can override the client's
   requested class; when neither supplies one, the router uses the default policy class.
2. **Order.** The class's busy thresholds determine whether eligible workers have capacity for
   more work. When all are busy, requests wait in their class queue. New arrivals are rejected if
   a queue limit has been reached; requests are also rejected if an explicit request deadline has passed.
   Each class's queue policy orders waiting requests, and deficit round robin (DRR) chooses among
   classes with requests ready to proceed.
3. **Place.** Selects a worker and books capacity for tracked admission before returning
   success to the host.
   The host then dispatches the request, and backend admission applies if enabled.

A request can be admitted immediately when an eligible worker has capacity and no queued request
must go first. Setting any queue limit to `0` disables waiting, so requests that cannot be admitted
immediately are rejected. Requests cancelled while waiting are removed from the queue.

The diagram shows queueing while waiting for worker capacity:

```mermaid
flowchart LR
    A["Request reaches the KV router"] --> C["Classify and resolve class"]
    C -->|Invalid class or classifier error| R["Reject"]
    C --> L{"Explicit deadline and<br/>queue limits permit entry?"}
    L -->|No| R
    L -->|Yes| Q["Class queue"]
    Q -->|Eligible workers busy| Q
    Q -->|Explicit deadline passes| R
    Q -->|Ready request selected| S["Select worker and book capacity"]
    S -->|Admission fails| R
    S --> W["Host dispatch and backend admission"]
```

### Class Shares

Policy classes share the same downstream workers. The router divides service between their queues
by using each class's `quantum` to decide which class can send work next. Quanta of `800` and `200`
give the first class four times the scheduling credit while both have queued work ready to proceed.
This targets an 80/20 share of admitted scheduling cost, rather than reserved workers or a
guaranteed request rate. When one class has no work ready, the other can use the available capacity.

A quantum is an amount of scheduling credit, measured in the same units as request cost. By default,
a request costs its estimated uncached input tokens at enqueue, with a minimum of one; a classifier
can override that cost. Each admitted request spends that amount of its class's credit.

Both `4:1` and `800:200` express the same relative share of scheduling cost. The scale determines
how much work a class can send from one credit grant. For requests costing 200 tokens each, an 800-credit grant
can pay for four requests and a 200-credit grant for one. With grants of 4 and 1, credit must
accumulate across more virtual rounds before a request is affordable. Small quanta remain valid
because the scheduler can fast-forward credit accumulation.

Choose the scale with typical request costs in mind: larger quanta can allow longer runs of
consecutive dispatches from one class. The values `800` and `200` are an example, not a requirement.
For the credit accounting and scheduling algorithm, see
[Deficit Round Robin Queue Scheduling](../../modular-components/router/deficit-round-robin.md).

### Order Within a Class

Policy-class YAML supports these queue policies:

| `queue_policy` | Ordering |
| --- | --- |
| `edf`, the policy-file default | Earliest due time first, then enqueue order. Requests without a due time follow those with one. Ignores router strict-priority and soft-priority hints. |
| `fcfs` | Arrival order adjusted by request priority hints. |
| `wspt` | Weighted shortest processing time: favors lower estimated uncached input cost relative to request priority. Long prompts can wait behind a steady stream of short ones. |

For FCFS and WSPT, strict-priority tiers come first. Within a tier, explicit deadlines precede
requests without deadlines and sort earliest first; the policy score orders the remaining ties.
The class's `slo_ttft_ms` does not order these policies.

Placement and dispatchability can affect which request proceeds next.
See [Priority Scheduling](../../../../use-cases/agents/priority-scheduling.mdx#router-queue-ordering)
for the distinction between router order and backend engine priority.

#### Due Times

For EDF, a request's **due time** comes from an explicit deadline supplied by a classifier. If no
explicit deadline is supplied and the class sets `slo_ttft_ms`, the router calculates:

```text
due time = router ingress time + class slo_ttft_ms
```

An explicit deadline takes precedence even when it is later than the SLO-derived time. With neither
setting, the request has no due time. The original router ingress time remains fixed while the
request waits.

A class's `slo_ttft_ms` denotes the request's **time-to-first-token (TTFT) service-level objective
(SLO)**: the maximum time from when the client sends its request to the Frontend until it receives
the first response from the Frontend.

The SLO-derived calculation starts at router ingress and does not reserve time for backend
execution or response delivery. Ordering by this value does not guarantee that the client's TTFT
SLO will be met.

### Rejections

| Cause | OpenAI-compatible HTTP outcome | Admission metric reason |
| --- | --- | --- |
| A class queue reaches a configured limit | Configured overload status, HTTP 529 by default; names the class and limit | `queue_size_exceeded` |
| An explicit request deadline passes before admission | HTTP 429 with `request deadline exceeded` | `due_time_passed` |

Queue-limit rejections follow `DYN_HTTP_OVERLOAD_STATUS_CODE`; explicit-deadline responses remain
HTTP 429 on the OpenAI-compatible endpoints. See the
[Frontend Configuration Reference](../../../../reference/components/frontend-configuration.mdx#http-and-networking)
for the response contract and [Request Rejection](../../../../kubernetes/fault-tolerance/request-rejection.md)
for retry behavior. Unknown classes fail before entering a queue and are not counted as these
admission rejections.

### Metrics

[Router Queue Metrics](../../../../reference/observability/metrics-catalog.mdx#router-queue-metrics)
provides metric names, labels, and counting rules.

<a id="recommended-setup"></a>

## Example Use Case

### Policy Classes

A deployment serves Premium and Regular users of the same model. Premium users need faster
responses during busy periods, while Regular users must continue making progress. When either
group is idle, the other should be able to use the available worker capacity.

Separate worker pools isolate the users, but also tie capacity to each group. Premium requests
can wait while the Regular pool's workers sit idle; using those workers requires reallocating
them between pools. Sizing each pool for its group's peak demand can leave more capacity idle
between bursts.

Assign each group a policy class within one shared worker pool. The classes keep waiting requests
in separate queues and assign each group a relative scheduling weight. Premium receives more
service under contention, while Regular can use the available capacity when Premium's queue drains.

#### Define Classes

Add the following classes to `policy_classes` in the router policy file. Set
`default_policy_class: normal` for requests without a class assignment. Load the file through
`--router-policy-config` or `DYN_ROUTER_POLICY_CONFIG`.

| Traffic | Class `name` | `quantum` | `queue_policy` |
| --- | --- | ---: | --- |
| Premium | `premium` | 512 | `edf` |
| Regular | `normal` | 128 | `edf` |

#### Assign Traffic

Have a trusted gateway or classifier map authenticated users to their classes. When forwarding
requests, the gateway should set or replace `x-dynamo-meta-policy-class` with the mapped class name.
Accepting the client's class name alone does not enforce this assignment.

#### Allocate Service

The `512:128` quanta give Premium four times Regular's scheduling weight while both compete for
service. The example uses EDF for ordering within each class. See [Class Shares](#class-shares)
and [Order Within a Class](#order-within-a-class) for how these settings affect scheduling.

Defining classes alone does not enable waiting for worker capacity. For a complete profile that
enables queueing and demonstrates class shares under load, follow
[Prioritize Premium Requests with Policy Classes](../../modular-components/router/deficit-round-robin.md#prioritize-premium-requests-with-policy-classes).

#### Observed Outcome

The graph shows one recorded run with three CPU Mocker workers. While both classes are busy,
Premium completes about 55 requests/s and Regular about 14, an approximately 80/20 split.
After Premium finishes, Regular rises to about 69 requests/s using the same workers, with combined
throughput staying roughly constant.

![Premium and Regular throughput and mean client end-to-end latency, showing weighted sharing followed by Regular using the available capacity](../../../../../assets/img/router-priority-timeline.png)

Solid lines show each class's throughput on the left axis, and the dotted line shows their total.
Dashed lines show mean client end-to-end latency on the right axis. During sustained contention,
Premium latency is around 5 seconds and Regular latency around 18–19 seconds. After Premium
finishes, Regular latency falls toward 4 seconds.

Each request has approximately 512 input tokens and one output token. Points summarize full,
nonoverlapping 10-second completion windows; latency is the mean for requests completed in that
window. Elapsed time starts at the recorded contention window, and the marker identifies Premium's
last completion. Similar request costs make the scheduling weights visible in completion rates;
different request costs need not produce the same request-rate ratio.

Related coverage includes the
[policy-class completion test](https://github.com/ai-dynamo/dynamo/blob/529655f149262e2ee97a86ef5610790f2d1dd0d3/tests/router/test_policy_class.py#L235)
and the
[DRR cost-sharing unit test](https://github.com/ai-dynamo/dynamo/blob/529655f149262e2ee97a86ef5610790f2d1dd0d3/lib/router/kv-router/src/scheduling/policy_queue_tests.rs#L2243).
