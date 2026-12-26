---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Runtime and Communication Planes
subtitle: How Dynamo processes find each other and exchange requests and events
---

Every Dynamo process, whether a frontend, router, planner, or worker, runs the same distributed runtime. The runtime gives each process three separate channels: a **discovery plane** to find other processes, a **request plane** to call them, and an **event plane** to publish and subscribe to asynchronous updates. This page explains each one and the environment variable that selects its transport. For the path a single request takes through these planes, see [Life of a Request](life-of-a-request.md).

| Plane | Carries | Default transport | Other transports | Selected with |
| --- | --- | --- | --- | --- |
| Discovery | Endpoint registration and membership changes | Kubernetes resources with the Dynamo Operator, etcd otherwise | file, memory (development) | `DYN_DISCOVERY_BACKEND` |
| Request | Request and response streams between components | TCP | NATS | `DYN_REQUEST_PLANE` |
| Event | KV cache events, forward pass metrics, other asynchronous signals | ZMQ | NATS | `DYN_EVENT_PLANE` |

The planes are independent. A deployment can use etcd for discovery, TCP for requests, and ZMQ for events, and run no NATS server. The runtime connects to NATS only when the request plane or the event plane is set to `nats`.

## Distributed Runtime

The Rust `DistributedRuntime` in `lib/runtime` provides discovery, endpoint registration, request transport, and lifecycle management. Python components use the same runtime through the bindings in `lib/bindings/python`.

The runtime organizes services into four levels:

- `DistributedRuntime` owns connections, background tasks, and cancellation.
- `Namespace` isolates one logical deployment or model group.
- `Component` groups workers that perform the same role.
- `Endpoint` exposes a network service such as `generate` or `clear_kv_blocks`.

Each process creates its own runtime. Components in one deployment use the same namespace so that frontends, routers, planners, and workers can discover each other. A client resolves an endpoint path such as `namespace.component.endpoint`, watches for membership changes, and selects an instance with random, round-robin, or direct dispatch. The KV router replaces that selection with its own cost-based choice; see [KV-Aware Routing](kv-aware-routing.md).

### Local Worker Inhibition

After a routed request fails, the local runtime inhibits the failed worker while service discovery catches up. `DYN_RUNTIME_INHIBITED_DURATION_SECS` sets how long, and defaults to 5 seconds. Each worker's timer starts at its own failure, and discovery can remove the worker earlier but does not restore it early. When the timer expires, the worker receives one probe request. The probe succeeds when its first response item has no error, and the worker then takes its full share of traffic again. If the probe fails with an error that inhibits workers, the worker is inhibited for another full interval. If the probe ends any other way, such as a cancellation, a different error, or a response with no items, the next request probes the worker. While the probe is in flight, other requests go to the other workers, or to the probing worker when it is the only one left.

## Discovery Plane

Workers register their endpoints and model card when they start. Clients, including the frontend, watch the discovery backend for membership changes and stop sending traffic to instances that leave.

| Deployment | Discovery backend | Configuration |
| --- | --- | --- |
| Kubernetes with the Dynamo Operator | `DynamoWorkerMetadata` resources and `EndpointSlice` objects | The operator sets `DYN_DISCOVERY_BACKEND=kubernetes` |
| Local or bare metal | etcd (the default) | `DYN_DISCOVERY_BACKEND=etcd` and `ETCD_ENDPOINTS` |

The runtime also supports `file` and `mem` discovery for development. In etcd mode, each registration is attached to a lease, and etcd removes the endpoint when the process stops renewing it.

## Request Plane

The request plane carries RPC traffic between Dynamo components, for example from the frontend's router to a worker's `generate` endpoint, with the response streamed back. `DYN_REQUEST_PLANE` selects the transport:

- `tcp` is the default and uses direct pooled connections.
- `nats` uses brokered request transport.

When the runtime reads this setting from its environment, an absent value selects `tcp`. Every present value, including an empty value, must be `tcp` or `nats` (case-insensitive); any other value stops startup instead of silently selecting `tcp`.

`DYN_REQUEST_PLANE_CODEC` selects `msgpack` (the default) or `json`. The destination endpoint advertises its codec, so one client can communicate with endpoints that use different codecs.

## Event Plane

The event plane carries KV cache events, forward pass metrics, and other asynchronous signals. `DYN_EVENT_PLANE` selects `zmq` or `nats`; when it is unset, ZMQ is used with every discovery backend. ZMQ publishers register through the discovery plane so that subscribers can find them. NATS uses subjects scoped by namespace and component.

Two consumers matter most:

- The **KV router** subscribes to KV events (blocks stored, removed, or cleared) to keep its index of which worker holds which prefix. To route without KV events, start the frontend with `--no-router-kv-events`; the router then predicts cache state from its own routing decisions.
- The **Planner** subscribes to forward pass metrics for load-based scaling. See [Control Loops](control-loops.md).

## Related Topics

- [Life of a Request](life-of-a-request.md)
- [Control Loops](control-loops.md)
- [How Components Connect](how-components-connect.md)
- [Publish KV Events from a Custom Backend](../../../advanced-customizations/writing-custom-backends/publish-kv-events.md)
