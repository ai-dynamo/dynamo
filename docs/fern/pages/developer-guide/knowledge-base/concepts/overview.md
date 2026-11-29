---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Concepts
subtitle: The ideas every part of Dynamo shares
---

These pages explain how the parts of Dynamo work together. Read them before a component section when you want the whole picture: what happens to one request, how the system adapts while it serves, and how processes find and call each other. Each component section then goes into one part in depth.

| Page | Read it to learn |
|---|---|
| [Life of a Request](system-architecture/life-of-a-request.md) | Which process handles each step of a request, from the HTTP API through the frontend, router, and workers, and back. |
| [Control Loops](system-architecture/control-loops.md) | How Dynamo adapts routing, capacity, and membership while it serves traffic. |
| [Runtime and Communication Planes](system-architecture/architecture.md) | How Dynamo processes find each other and exchange requests and events. |
| [Disaggregated Serving](system-architecture/disaggregated-serving.md) | Why splitting prefill and decode into separate workers improves throughput and latency, and when to use it. |
| [KV-Aware Routing](system-architecture/kv-aware-routing.md) | How the router picks a worker from reusable KV cache and projected load. |

## Related

- [How Dynamo Works](../overview.md): the system diagram and every section.
- [How Components Connect](system-architecture/how-components-connect.md): the interfaces between components, and which ones you can use on their own.
