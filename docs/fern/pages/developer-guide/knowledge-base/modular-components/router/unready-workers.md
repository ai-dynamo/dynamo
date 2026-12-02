---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Unready Workers
subtitle: Workers that frontends discover but route no ordinary traffic to
---

**Experimental.** An unready worker is discovered by every frontend but takes no ordinary traffic. Each frontend builds its routing pipeline for the worker while it is unready, so a controller can check the worker through a frontend before the worker serves clients.

## Routing Behavior

While a worker is unready:

- **Automatic selection skips it.** This applies to every router mode: round-robin, random, least-loaded, device-aware and KV. It also applies to session affinity. A session that is bound to an unready worker is rebound to a routable worker. Direct mode selects no worker on its own, so there the request is refused.
- **A request that names the worker reaches it.** Name the worker with `nvext.backend_instance_id`, `nvext.decode_worker_id` or `nvext.prefill_worker_id`, or with the `x-dynamo-worker-instance-id` and `x-dynamo-prefill-instance-id` headers. The request is sent to that worker or fails: no router mode sends it to another worker. The other routing checks still apply to that request. A worker type that the request does not name is selected automatically, so to reach an unready prefill and decode pair, name both workers.
- **It adds no capacity.** An unready worker gives its worker set no routing weight and does not make its model ready. A model whose workers are all unready is not listed by `/v1/models`, and the frontend serves only the requests that name one of those workers.

Every frontend and router that discovers the worker must support unready workers. A frontend that predates this feature ignores the worker's `ready` field and sends ordinary traffic to an unready worker. Upgrade every frontend that can route to a worker before you rely on the worker being unready.

To see which workers a frontend has discovered as unready, query its health route. An unready instance carries `"ready": false`:

```bash
curl "http://<frontend-address>/health?instances=true"
```

To check that a frontend has finished its setup for a worker, query the worker admission route on that frontend. The route returns `204` once the frontend has admitted the worker, whether or not the worker is ready. See [Worker Admission](../../../../reference/observability/health-checks.mdx#worker-admission):

```bash
curl -i "http://<frontend-address>/v1/workers/<instance_id>/admitted"
```

## Start a Worker Unready

To start a worker unready, set `DYN_START_UNREADY=true` in its environment. Set it on workers only. The setting is off by default. A value that is not a boolean, such as a misspelled `tru`, stops the worker at startup. The setting has two requirements:

- **A key-value discovery backend**, such as etcd. With Kubernetes discovery the worker fails at startup, because there the readiness of the worker's Pod decides whether the worker is ready.
- **The system status server**, which `DYN_SYSTEM_PORT` enables. The worker fails at startup without it, or when the server cannot start, because nothing could mark the worker ready.

While the worker is unready, its `/health` route returns `503` and gives `start_unready` as the reason. Its `/live` route is unaffected. A Kubernetes-hosted worker that uses etcd therefore stays NotReady until it is marked ready, and is not restarted.

If you override the worker probes, use `/live` for startup and liveness and `/health` for readiness when enabling `DYN_START_UNREADY`.

```json
{
  "endpoints": { "generate": "ready" },
  "reason": "start_unready",
  "status": "notready",
  "uptime": { "nanos": 356504530, "secs": 18 }
}
```

## Mark a Worker Ready

To mark a worker ready, send its worker ID to `POST /engine/ready` on its system status server. The worker ID is the instance ID that a frontend lists for the worker. It can be a decimal string or a number:

```bash
curl -X POST http://<worker-system-address>/engine/ready \
  -H 'Content-Type: application/json' \
  -d '{"worker_id": "7587889441921245527"}'
```

```json
{"worker_id": "7587889441921245527", "ready": true}
```

Every response carries the `worker_id` of the worker that answered. A controller can therefore tell the worker from an older one at the same address.

`ready` in the response is the routing readiness that the worker publishes in discovery: whether automatic routing may select the worker. It is not the worker's health, which `/health` reports. A worker can be `ready` and still fail `/health`, for example while an endpoint health check fails.

| Status | Meaning |
|---|---|
| `200` | The worker is ready. Repeating the request is safe. |
| `400` | The request body names no worker. |
| `409` | The request cannot apply, and repeating it does not help. Either the request names another worker (for example the worker that this process replaced at the same address), or the worker is shutting down, or the worker uses Kubernetes discovery. The worker's readiness does not change. |
| `500` | The worker could not update its discovery records. No record changed, and the worker is still unready. Send the request again. |
| `503` | The worker has not registered an endpoint yet, so no frontend lists it. The worker stays unready. Send the request again once a frontend lists the worker. |

The worker sets `ready` on all of its own discovery records in one transaction. A frontend therefore never sees the worker ready on one endpoint and unready on another, and a request that fails leaves every endpoint unready. Frontends see the change through their discovery watch and keep the pipeline they built for the worker.

With Kubernetes discovery the route answers `409`, and its response has no `ready` field: the readiness of the worker's Pod decides, and the worker does not publish it.

The route name is reserved. A worker that registers its own engine route named `ready` gets an error.

No request makes a worker unready again. A worker that was marked ready stays ready for the life of its process, and a new worker process starts unready again.

## Kubernetes Discovery

With Kubernetes discovery, a worker is unready while its Pod is not ready, whatever the cause: a readiness probe that fails, or a readiness gate that has not passed. A frontend discovers the worker once the worker has registered and a discovery Service lists its Pod. The frontend keeps the worker's pipeline when the Pod turns not ready again. No setting is needed.

In container mode (`DYN_KUBE_DISCOVERY_MODE=container`), a worker is ready when its own container is ready. A readiness gate on the Pod therefore does not keep the worker out of automatic routing.

A frontend lists a new instance on its health route a moment before it can route to it, because it builds the model's pipeline after it discovers the worker. A controller that checks an unready worker through a frontend must retry the check until it succeeds. The worker admission route returns `503` until the frontend has built the pipeline.
