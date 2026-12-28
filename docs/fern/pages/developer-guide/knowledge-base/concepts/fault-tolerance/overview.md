---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Fault Tolerance
subtitle: How Dynamo keeps serving through worker failures, shutdowns, disconnects and overload
---

This section explains how Dynamo keeps serving when workers fail, shut down, or are overloaded, and when clients disconnect. Each mechanism spans the frontend, the router, the workers and the runtime. A deployment treats worker crashes, restarts and overload as routine: failed capacity leaves routing quickly, requests in flight finish or move, and overload is refused at the edge instead of spreading across workers.

![A client sends a request to the Dynamo frontend, which routes it to one of several workers. 1, request cancellation, on the client-to-frontend link. 2, request rejection, at the frontend. 3, request migration, on the frontend-to-worker link. 4, admission control, at the workers. 5, graceful shutdown, at the workers. A dashed health and discovery arrow from the workers back to the frontend shows that failed workers leave routing.](../../../../../assets/img/fault-tolerance-mechanisms.svg)

The numbers in the diagram match the mechanisms in the table. Each row links the design page, which explains how the mechanism works, and the how-to page, which configures or tests it.

| Layer | Mechanism | Default | Effect | Design | How-to |
| --- | --- | --- | --- | --- | --- |
| Request | 1. Request cancellation | Always on | A client disconnect stops the work on the frontend and the workers | [Request Cancellation Architecture](request-cancellation-architecture.md) | [Disconnect a client](test-fault-handling.mdx#disconnect-a-client) |
| System | 2. Request rejection | Off | HTTP 529 when every worker is too busy | [Request Rejection Architecture](request-rejection-architecture.md) | [Request Rejection](../../../../kubernetes/fault-tolerance/request-rejection.md) |
| Request | 3. Request migration | Off | An interrupted request continues on another worker | [Request Migration Architecture](request-migration-architecture.md) | [Request Migration](../../../../kubernetes/fault-tolerance/request-migration.md), [Kill a worker under load](test-fault-handling.mdx#kill-a-worker-under-load) |
| System | 4. Admission control | Off until you set an engine limit | Protects serving capacity and decides how competing requests share it | [Admission Control Architecture](admission-control-architecture.md) | [Admission Control](../../../../kubernetes/fault-tolerance/admission-control.md) |
| Worker | 5. Graceful shutdown | On | A terminating worker leaves routing first, then finishes or hands off its requests before it exits | [Graceful Shutdown Architecture](graceful-shutdown-architecture.md) | [Graceful Shutdown](../../../../kubernetes/fault-tolerance/graceful-shutdown.md), [Stop a worker gracefully](test-fault-handling.mdx#stop-a-worker-gracefully) |
| Worker | Failure detection | On | Membership, health checks, local worker inhibition and KV event recovery remove failed workers from routing | [Resilience Loop](../system-architecture/control-loops.md#resilience-loop) | [Health Checks](../../../../reference/observability/health-checks.mdx) |
| Worker | Shadow engine failover | Off | A standby engine on the same GPUs takes over after the active engine fails, without loading the weights again. In-flight requests and KV cache contents are not preserved | [GPU Memory Service](../../modular-components/model-express/gpu-memory-service.md#where-dynamo-uses-it) | [`failover` field](../../../../reference/kubernetes-api/dynamo-component-deployment.mdx) |

**Experimental.** Shadow engine failover uses the GPU Memory Service Kubernetes API. It needs an in-process worker: a component in sidecar mode cannot enable GPU Memory Service or failover. Admission control supports both in-process and sidecar workers.

To choose which behaviors a production deployment needs, start with the [Fault Tolerance Overview](../../../../kubernetes/fault-tolerance/introduction.md) in Operations.

## Test It

To see each mechanism work before you rely on it, kill a worker under load, stop one gracefully and disconnect a client on one machine: [Test Fault Handling](test-fault-handling.mdx). To delete worker pods under load in a Kubernetes deployment, see [Test Fault Handling on Kubernetes](test-fault-handling-on-kubernetes.mdx). To deploy shadow engine failover and check that the standby takes over, see [Set Up Shadow Engine Failover](set-up-shadow-engine-failover.mdx).

## Extend It

- To decide which requests a worker admits and in what order, write an admission control plugin: [Write an Admission Control Plugin](../../modular-components/router/custom-admission-control.md).
- To test failure handling in the Dynamo repo, see [Fault Tolerance Testing](fault-tolerance-testing.md).
