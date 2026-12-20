---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Graceful Shutdown
subtitle: Let workers finish in-flight requests and release resources cleanly when a pod is terminated.
---

When Kubernetes terminates a pod (rollout, scale-down, node drain), Dynamo workers stop accepting new requests, keep serving in-flight ones through a grace period, then release engine and connection resources before exiting. This is **on by default** — every component handles `SIGTERM`/`SIGINT` and drains automatically. The steps below tune *how long* it waits and make sure interrupted requests are recovered.

Once shutdown proceeds past the grace period and any backend-specific draining, workers initiate cancellation of unfinished requests. The Frontend can migrate these requests to a healthy worker when migration is enabled and policy permits it; otherwise the client receives an error. Exhausted retries or an exceeded sequence-length cap can prevent recovery.

The knobs are four timeouts plus enabling migration. The Frontend first fails readiness while it
continues serving during endpoint propagation, then drains admitted requests before runtime cleanup.
Workers unregister endpoints from discovery, serve for a short grace period, and then drain before
resources are cleaned up.

> **How it works:** the signal handlers, the `graceful_shutdown()` sequence, per-backend `cleanup()` code, and error-initiated shutdown are documented in [Graceful Shutdown Architecture](../../developer-guide/knowledge-base/concepts/fault-tolerance/graceful-shutdown-architecture.md).

<Steps toc={true} tocDepth={2}>

<Step title="Set the pod termination grace period">

Kubernetes gives a terminating pod `terminationGracePeriodSeconds` to exit before it sends `SIGKILL`.
Dynamo operator-created pods default to **60 seconds**. Set a longer value when expected generation
time or high utilization can keep admitted requests active beyond that window:

```yaml
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
spec:
  components:
  - name: worker
    podTemplate:
      spec:
        terminationGracePeriodSeconds: 180  # allow time for request draining
```

Rough guidance:

| Workload | Suggested `terminationGracePeriodSeconds` |
|----------|-------------------------------------------|
| Short requests (< 10s) | 60s |
| Long generation (> 30s) or high utilization | 120s+ |

</Step>

<Step title="Tune the drain windows">

Four environment variables control Dynamo's internal draining. Set the HTTP values on the Frontend and the runtime values on worker components:

| Variable | Default | Purpose |
|----------|---------|---------|
| `DYN_FRONTEND_PROPAGATION_DELAY_SECS` | `5` | How long the HTTP Frontend still admits inference after readiness fails, allowing Kubernetes EndpointSlice, kube-proxy, and external load balancers to stop sending traffic. |
| `DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS` | `5` | How long the Frontend waits for admitted HTTP, WebSocket, and KServe gRPC inference requests to finish before it cancels runtime state. |
| `DYN_GRACEFUL_SHUTDOWN_GRACE_PERIOD_SECS` | `5` | How long workers keep serving after endpoints unregister from discovery, before endpoints are invalidated. |
| `DYN_RUNTIME_GRACEFUL_SHUTDOWN_TIMEOUT_SECS` | `900` | Upper bound on waiting for in-flight requests to finish. If draining exceeds this, Dynamo logs the remaining endpoint count and tears down anyway. |

The defaults are sound for most deployments. Raise the relevant timeout only for long generations or sustained high utilization. Keep every internal timeout below `terminationGracePeriodSeconds` so Dynamo can finish its own cleanup before Kubernetes force-kills the pod.

</Step>

<Step title="Enable migration so drained requests retry">

Draining lets *current* requests finish during the grace period set by `DYN_GRACEFUL_SHUTDOWN_GRACE_PERIOD_SECS`, but a request interrupted after the shutdown grace period expires or by an unexpected worker loss still needs somewhere to go. Enable [request migration](request-migration.md) on the Frontend for rolling upgrades and scale-downs as well, so eligible interrupted requests are retried on healthy workers. Set `DYN_MIGRATION_LIMIT` in the Frontend `env:` (or `--migration-limit` in its `args:`):

```yaml
  - name: Frontend
    type: frontend
    replicas: 1
    podTemplate:
      spec:
        containers:
        - name: main
          image: ${RUNTIME_IMAGE}
          env:
          - name: DYN_MIGRATION_LIMIT
            value: "3"                 # allow up to 3 migration attempts
```

Backend workers always drain with `graceful_shutdown=True`; they don't need any migration configuration themselves. See [Request Migration](request-migration.md) for the full walkthrough.

</Step>

<Step title="Verify graceful shutdown">

Trigger a shutdown (for example `kubectl delete pod <worker-pod>` or a rollout) and watch the worker logs for the shutdown sequence:

```
INFO  Received shutdown signal, shutting down DistributedRuntime
INFO  DistributedRuntime shutdown complete
DEBUG Cleaning up worker
```

During Frontend shutdown, `/health` first returns 503 while `/live` remains 200. The Frontend keeps
accepting inference requests for `DYN_FRONTEND_PROPAGATION_DELAY_SECS` so traffic already in the
Kubernetes endpoint propagation path does not fail. It then rejects new OpenAI-compatible requests
with 503 and drains admitted response bodies and `/v1/realtime` WebSocket sessions. A second
`SIGTERM` or `SIGINT` interrupts either wait.

During worker shutdown, endpoints unregister and stop receiving new work while admitted requests
have time to complete. If a pod receives `SIGKILL` before draining finishes, increase
`terminationGracePeriodSeconds` (step 1) or lower the relevant internal timeout (step 2).

</Step>

</Steps>

## Custom workers

If you author your own worker with the Dynamo SDK, the `graceful_shutdown` parameter on `serve_endpoint()` controls whether that endpoint waits for in-flight requests (`True`) or returns immediately (`False`). Backend workers default to `True`. For the parameter, the shutdown sequence, and per-backend cleanup patterns, see [Graceful Shutdown Architecture](../../developer-guide/knowledge-base/concepts/fault-tolerance/graceful-shutdown-architecture.md) and the [Writing Python Workers](../../developer-guide/advanced-customizations/writing-custom-backends/writing-python-workers.md) guide.

## Related Documentation

- [Graceful Shutdown Architecture](../../developer-guide/knowledge-base/concepts/fault-tolerance/graceful-shutdown-architecture.md) - Signal handling, drain sequence, and resource cleanup internals
- [Request Migration](request-migration.md) - How interrupted requests migrate to healthy workers
- [Request Cancellation Architecture](../../developer-guide/knowledge-base/concepts/fault-tolerance/request-cancellation-architecture.md) - Canceling in-flight requests
- [Health Check Reference](../../reference/observability/health-checks.mdx) - Liveness and readiness endpoints
- [Test Fault Handling](../../developer-guide/knowledge-base/concepts/fault-tolerance/test-fault-handling.mdx#stop-a-worker-gracefully) - Stop a worker with SIGTERM and confirm it drains
