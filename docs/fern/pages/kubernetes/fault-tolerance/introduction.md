---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Fault Tolerance
subtitle: Choose request-level and worker-level recovery behaviors for production Dynamo deployments.
---

This page helps you choose which fault tolerance behaviors a production Kubernetes deployment needs. Dynamo's mechanisms act at three layers: the request, the system as a whole, and the worker. Most production deployments need some from each. For how each mechanism works inside Dynamo, see [Fault Tolerance](../../developer-guide/knowledge-base/concepts/fault-tolerance/overview.md) in the Architecture tab, which uses the same numbering.

| Layer | Mechanism | Default | Use it when | Guide |
| --- | --- | --- | --- | --- |
| Request | 1. Request cancellation | Always on | Built in: a client disconnect stops the work on the frontend and the workers | [Request Cancellation Architecture](../../developer-guide/knowledge-base/concepts/fault-tolerance/request-cancellation-architecture.md) |
| System | 2. Request rejection | Off | You want explicit overload behavior: HTTP 529 when every worker is too busy, so clients retry instead of adding queueing delay for everyone | [Request Rejection](request-rejection.md) |
| Request | 3. Request migration | Off | You want best-effort continuity for long-running generations when a worker fails mid-request | [Request Migration](request-migration.md) |
| System | 4. Admission control | Off until you set an engine limit | You need to protect serving capacity and decide how competing requests share it | [Admission Control](admission-control.md) |
| Worker | 5. Graceful shutdown | On | Always; tune the grace period to match your rollout and scale-down behavior | [Graceful Shutdown](graceful-shutdown.md) |
| Worker | Local worker readiness | Optional | Hold a worker out of Kubernetes pod discovery until local inference validation passes | [Local Worker Readiness](local-worker-readiness.md) |
| Worker | Failure detection | On | Always: liveness, readiness, and engine-monitoring endpoints, plus service discovery and leases, take failed workers out of routing | [Health Check Reference](../../reference/observability/health-checks.mdx), [Distributed Runtime](../../developer-guide/knowledge-base/concepts/system-architecture/architecture.md#distributed-runtime) |
| Worker | Shadow engine failover | Off | You want a standby engine on the same node to take over after an engine failure, without reloading weights. It does not preserve in-flight requests or KV cache state | [Set Up Shadow Engine Failover](../../developer-guide/knowledge-base/concepts/fault-tolerance/set-up-shadow-engine-failover.mdx) |

**Experimental.** Shadow engine failover uses the GPU Memory Service Kubernetes API and needs an in-process worker.

## Test and Learn More

- [Test Fault Handling on Kubernetes](../../developer-guide/knowledge-base/concepts/fault-tolerance/test-fault-handling-on-kubernetes.mdx): delete worker pods under load and read the migration metrics.
- [Test Fault Handling](../../developer-guide/knowledge-base/concepts/fault-tolerance/test-fault-handling.mdx): kill a worker under load, stop one gracefully, and disconnect a client on one machine, then read the metrics.
- [Fault Tolerance Testing](../../developer-guide/knowledge-base/concepts/fault-tolerance/fault-tolerance-testing.md): the framework Dynamo's CI uses to validate these behaviors (cancellation, migration, etcd HA failover, hardware fault injection).
- [Request Migration Architecture](../../developer-guide/knowledge-base/concepts/fault-tolerance/request-migration-architecture.md): pipeline position, token-state tracking, and worker-failure scenarios.

## Configuration Reference

Every flag and environment variable for configurable fault tolerance behavior is cataloged in the Reference tab:

- [Frontend Configuration](../../reference/components/frontend-configuration.mdx) — migration limits, independent busy thresholds, overload status, and the threshold API.
- [Runtime Configuration](../../reference/components/runtime-configuration.mdx) — local worker inhibition and worker-side engine and queue limits.
- [Observability Environment Variables](../../reference/observability/environment-variables.mdx) — health-check and system-port variables.
