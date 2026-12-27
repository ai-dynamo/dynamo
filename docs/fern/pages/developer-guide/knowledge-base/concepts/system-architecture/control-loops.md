---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Control Loops
subtitle: How Dynamo adapts routing, capacity, and membership while it serves traffic
---

Three feedback loops run alongside every request. The **serving loop** steers each request to the best worker. The **planning loop** adds or removes workers to meet your latency targets. The **resilience loop** keeps traffic away from workers that leave or fail. The loops run at different speeds: routing decides per request, planning every few seconds to minutes, and membership changes as soon as discovery reports them. For the request path itself, see [Life of a Request](life-of-a-request.md).

![Serving loop: the frontend's router sends requests to backend workers, and workers send KV events back over the event plane, which the router uses for the next routing decision. Resilience loop: workers register with discovery (etcd or Kubernetes) and hold a lease; the frontend watches discovery for membership changes and stops routing to workers that leave or fail. Planning loop: the planner reads request metrics (TTFT, ITL, request rate) from the frontend and forward pass metrics from workers, compares them with your SLO targets, and sends replica targets to orchestration (the Dynamo Operator and Grove), which allocates or removes workers from the resource pool.](../../../../../assets/img/concepts-control-loops.svg)

| Loop | Signals | Produced by | Acted on by | Action |
| --- | --- | --- | --- | --- |
| Serving | KV events, active load | Workers (event plane), the router's own tracking | Router | Picks the worker for the next request |
| Planning | Request metrics (TTFT, ITL, request rate) | Frontend (Prometheus) | Planner | Sets replica targets per worker pool |
| Planning | Forward pass metrics | Workers (event plane) | Planner | Sets replica targets per worker pool |
| Planning | Replica targets | Planner | Dynamo Operator, Grove | Starts or stops worker pods |
| Resilience | Registration, lease, health | Workers (discovery plane, health endpoints) | Frontend, router | Stops routing to workers that leave or fail |

## Serving Loop

The router decides per request, in milliseconds. With `--router-mode kv`, it keeps two pieces of state:

- **Which worker holds which prefix.** Workers publish KV events on the event plane when their engine stores, removes, or clears KV blocks, and the router updates its block index from them.
- **How busy each worker is.** The router counts the prefill tokens and decode blocks it has sent to each worker and not yet seen finish.

Each routing decision uses both, then updates the load count. The loop closes when the worker's next KV events arrive. See [KV-Aware Routing](kv-aware-routing.md) and the [Router](../../modular-components/router/overview.md) section.

## Planning Loop

The Planner decides how many workers each pool needs, on an interval of seconds to minutes. It has two loops, which you can run separately or together:

- **Load-based scaling** (every 5 seconds). The Planner reads forward pass metrics that workers publish on the event plane and scales on queue depth and KV cache use, or on TTFT and ITL with online regression. This is the only loop with the default `optimization_target: throughput`, and with `latency` and `load`.
- **Throughput-based scaling** (every 180 seconds, with `optimization_target: sla` only). The Planner predicts the coming request rate and sequence lengths from the frontend's Prometheus metrics, and uses a performance model of the engine to compute how many prefill and decode workers meet your TTFT and ITL targets. The performance model can come from profiling, AISim (formerly AIConfigurator) estimates, or live measurements. With `sla`, it is on by default and load-based scaling is off unless you enable it.

With both enabled, throughput-based scaling sets the minimum number of workers and load-based scaling adjusts above it. See [Planner Design](../../modular-components/planner/planner-design.md).

The Planner does not start workers itself. It writes replica targets through a connector:

- **Kubernetes.** The Planner updates the replica count of each worker service, through the service's `DynamoGraphDeploymentScalingAdapter` when one exists and by patching the `DynamoGraphDeployment` otherwise. The Dynamo Operator reconciles the change into pods. For multinode workers, Grove starts the pods of one worker together and places them in one topology domain. See [Orchestration](../../modular-components/orchestration/overview.mdx).
- **Other environments.** The virtual connector publishes the decision through the Dynamo runtime, and your deployment tooling applies it and reports back.
- **Several deployments.** A Global Planner can make scaling decisions for several deployments at once. See the [Global Planner guide](../../modular-components/planner/global-planner-guide.md).

## Resilience Loop

The resilience loop removes failed capacity from routing and protects requests in flight:

- **Membership.** Workers register with the discovery plane. With etcd, a worker that stops renewing its lease is removed; on Kubernetes, membership follows the worker's `EndpointSlice` readiness. The frontend watches for these changes. See [Runtime and Communication Planes](architecture.md#discovery-plane).
- **Fast local reaction.** When a request to a worker fails, the frontend stops sending to that worker for a few seconds, before discovery catches up. See [Local Worker Inhibition](architecture.md#local-worker-inhibition).
- **Health checks.** Workers expose liveness and readiness endpoints, which Kubernetes uses to restart or remove unhealthy pods. See the [Health Check Reference](../../../../reference/observability/health-checks.mdx).
- **Requests in flight.** Graceful shutdown (on by default) lets a worker finish its requests before it exits. Request migration (off by default) resends an interrupted request to another worker. Request rejection (off by default) returns HTTP 529 when every worker is too busy. See [Fault Tolerance](../../../../kubernetes/fault-tolerance/introduction.md).

The same mechanisms, grouped by the layer they protect:

| Layer | Mechanism | Effect |
| --- | --- | --- |
| Request | [Migration](../fault-tolerance/request-migration-architecture.md), [cancellation](../fault-tolerance/request-cancellation-architecture.md) | In-flight work continues on another worker or stops on purpose |
| Worker | Health checks, [graceful shutdown](../fault-tolerance/graceful-shutdown-architecture.md), endpoint draining | Failed or terminating workers stop taking new traffic |
| System | [Request rejection](../fault-tolerance/request-rejection-architecture.md), [admission control](../fault-tolerance/admission-control-architecture.md) | Overload is refused at the edge instead of spreading across workers |
| Infrastructure | Discovery lease expiry, event-path recovery (KV event recovery) | Stale members leave routing and traffic reroutes, and the router's KV index catches up after event gaps |

## Related Topics

- [Life of a Request](life-of-a-request.md)
- [How Components Connect](how-components-connect.md)
- [Observability Architecture](../observability-architecture.md)
