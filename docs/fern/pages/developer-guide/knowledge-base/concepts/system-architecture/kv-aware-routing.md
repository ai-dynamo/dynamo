---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: KV-Aware Routing
subtitle: Select workers using reusable KV cache state and projected active load.
---

KV-aware routing chooses a worker from reusable key-value (KV) cache state and active load, reducing repeated prompt computation without concentrating work on cache-rich workers.

## Why KV State Affects Routing

Two requests with the same prompt can have very different costs on different workers. A worker that already holds the request prefix can reuse its cached attention state and avoid recomputing that portion of prefill. A worker with no matching prefix must compute the whole prompt.

Round-robin and load-only policies do not account for that difference. KV-aware routing does, while still accounting for the work each worker has in flight so that cache locality does not create a hot spot.

## Selection and Feedback Loop

![A client request reaches the request host, the Dynamo frontend or the Endpoint Picker Plugin (EPP), which tokenizes and normalizes it and passes the tokens to the KV router. The router reads prefix overlap per worker from its KV cache index and in-flight prefill and decode work from its active-load tracker, filters ineligible workers, scores the rest and sends the request to the selected backend worker. Workers publish KV events (blocks stored, removed or cleared) on the event plane, which keep the KV cache index current.](../../../../../assets/img/concepts-kv-routing-loop.svg)

The request host tokenizes and normalizes the request before the router evaluates candidate workers. The KV cache index reports prefix overlap for each worker, and the active-load tracker accounts for work already assigned there. The router filters ineligible workers, scores the remaining candidates, and chooses one target.

Workers publish KV creation and release events that keep the index current. When a deployment cannot publish KV events, set `--no-router-kv-events` to predict cache state from routing decisions; otherwise `kv` mode uses load-only scoring. See [Configuration and Tuning](../../modular-components/router/configuration-and-tuning.md#kv-event-transport) for the operational tradeoff.

## Cache Locality and Load Work Together

By default, the router sends a request to the worker that holds the largest share of its prefix, as long as that share passes a threshold and active requests are not badly imbalanced across workers. Otherwise it picks the least-loaded worker. The [two-tier policy](../../modular-components/router/two-tier-policy.mdx) defines the thresholds. The alternative `dynamo-linear-cost-fn` policy folds both signals into one cost: a large cache overlap lowers the prefill part of the score, and active prefill, active decode blocks, and optional active-request accounting raise it.

Either way, routing is a placement decision, not an unconditional affinity rule. A cache-hot worker can lose to a colder worker when it carries too much load. For the cost model, worker filters, and configuration surface, see [Routing Concepts](../../modular-components/router/routing-concepts.md) and [Router Filtering](../../modular-components/router/worker-filtering.md).

## Request-Path Hosts

Dynamo uses the same selection behavior in several request-path topologies:

- **Dynamo Frontend** hosts the OpenAI-compatible request path and selects a worker directly.
- **Endpoint Picker Plugin (EPP)** hosts selection behind Gateway API Inference Extension when a Kubernetes Gateway owns request entry.
- **Standalone router services** expose router functions to custom request paths and multi-tier deployments.

The host determines where selection runs; it does not change the cache-and-load model. For the Kubernetes topology choices, see [KV-Aware Routing on Kubernetes](../../../../kubernetes/kv-aware-routing/overview.md). For deployment modes and standalone services, see the [Router Guide](../../modular-components/router/router-guide.md).

## Relationship to Disaggregated Serving

In an aggregated deployment, KV-aware routing selects the worker that runs both prefill and decode. In a disaggregated deployment, it selects from separate prefill and decode pools and incorporates cache state appropriate to each hop.

Selection and transfer are separate responsibilities. The router chooses the prefill and decode workers; backend transfer mechanisms such as NIXL move KV state between them. See [Disaggregated Serving](disaggregated-serving.md) for the serving architecture and [Router Design](../../modular-components/router/router-design.md) for router internals.

## Measured Effect

![Two bar charts comparing random routing with Dynamo KV-aware routing: Time To First Token is 3x faster and average request latency 2x faster with KV-aware routing.](../../../../../assets/img/kv-routing.png)

*100,000 requests to DeepSeek-R1-Distill-Llama-70B FP8 on 2 H100 nodes, average input length 4,000 tokens and output length 800 tokens.*

For a public production write-up of KV-aware routing, see [How Baseten achieved 2x faster inference with NVIDIA Dynamo](https://www.baseten.co/blog/how-baseten-achieved-2x-faster-inference-with-nvidia-dynamo/#how-baseten-uses-nvidia-dynamo).

## Related Documentation

- [Router Overview](../../modular-components/router/overview.md)
- [Routing Concepts](../../modular-components/router/routing-concepts.md)
- [Router Design](../../modular-components/router/router-design.md)
- [KV-Aware Routing on Kubernetes](../../../../kubernetes/kv-aware-routing/overview.md)
