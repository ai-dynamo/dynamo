---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Session Affinity
subtitle: Bind a session to the worker that holds its KV cache
---

Agent sessions send many requests that share a long, growing prefix. Session affinity binds a session to one worker for a while, so later requests reuse the KV cache that earlier turns built. KV routing already prefers workers with cache overlap; affinity makes reuse independent of the router's scoring on each turn. This page explains how bindings work in the router. For a step-by-step setup for agents, see [Maintain Session Affinity](../../../../use-cases/agents/session-affinity.md). For every setting, see [Configuration and Tuning](configuration-and-tuning.md#session-affinity).

## How a Binding Works

Affinity is off until you set an idle TTL on the frontend:

```bash
python -m dynamo.frontend \
  --router-mode kv \
  --router-session-affinity-ttl-secs 300
```

The same setting is `DYN_ROUTER_SESSION_AFFINITY_TTL_SECS`, from `1` through `31536000` seconds. Requests identify their session with `X-Dynamo-Session-ID`, or with the native headers that Claude Code, Codex and OpenCode send (see [Session IDs](../../../../use-cases/agents/session-ids.mdx)). A session ID without the TTL does not change placement.

- **Bind.** The first successfully dispatched request of a session binds it to the worker it went to and, when known, its data-parallel rank.
- **Keep.** Active requests keep the binding alive. When the last one ends, the idle timer starts; after the TTL with no requests, the binding expires.
- **Invalidate.** If the bound worker disappears, or a hard-mode dispatch to it fails, the binding is dropped and the next request selects a worker normally.
- **Limit.** Each frontend keeps one affinity table per worker set, including the prefill set in disaggregated serving, with at most 131,072 sessions by default (`--router-session-affinity-max-entries`). A request that would start a new session past the limit is rejected as resource exhausted, HTTP 529 by default.

In disaggregated serving, prefill and decode keep separate bindings.

## Hard and Soft Affinity

Set `--router-session-affinity-mode` or `DYN_ROUTER_SESSION_AFFINITY_MODE`:

| Mode | Behavior | Use when |
|---|---|---|
| `hard` (default) | Sends the request to the bound worker. If that worker or rank is no longer valid, Dynamo drops the binding and runs normal selection once. | Cache reuse matters more than load balance, and sessions have similar load. |
| `soft` | Passes the bound worker to worker selection as a preference. The built-in selector keeps it while the worker is eligible; a custom policy can choose another worker. | Sessions vary in length, or a policy needs to move sessions under pressure. |

An explicit worker target on a request always wins over a binding, in both modes. A [request classifier](request-classifier-and-queue.mdx) can set or clear a soft target but cannot override a hard binding. Pinning can unbalance load, and `soft` mode does not rebalance with the built-in selector, because it keeps the bound worker while that worker is eligible.

## Subagents

**Experimental.** A request that carries a parent session ID, in `X-Dynamo-Parent-Session-ID` or a native parent header, binds under a key derived from the parent. The subagents of one parent share a binding, and the parent keeps its own. In hard mode the group stays on its first worker. When several subagents start at once, the others wait for the first sibling's dispatch to finish before they are placed.

## Multiple Router Replicas

Bindings are local to each frontend and synchronize between replicas on a best-effort basis through the event plane. A restart clears them. For strict affinity across replicas, route each session to one frontend at the ingress, hashing the raw session header. See [Router Operations](router-operations.md).

## Check That It Works

With at least two workers, send several requests with the same session ID. Every request after the first logs `Selected worker` with the same `worker_id`. In KV mode with `soft` affinity the line also carries `selection="session_affinity"`; in `hard` mode the bound worker is used directly and the line has no `selection` field:

```bash
for i in 1 2 3 4; do
  curl -s localhost:8000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -H 'X-Dynamo-Session-ID: demo-session' \
    -d '{"model": "Qwen/Qwen3-0.6B", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 8}' > /dev/null
done
```

To compare placement with and without affinity across a whole agent run, use request tracing as described in [Maintain Session Affinity](../../../../use-cases/agents/session-affinity.md#check-that-it-works).

## Related Topics

- [Maintain Session Affinity](../../../../use-cases/agents/session-affinity.md)
- [Request Classifier and Queue](request-classifier-and-queue.mdx)
- [Session Prefix Index](session-prefix-index.mdx)
- [Router Operations](router-operations.md)
