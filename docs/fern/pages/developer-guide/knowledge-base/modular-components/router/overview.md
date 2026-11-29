---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Router
subtitle: Choose a request path, understand worker selection, and operate KV-aware routing.
---

The Dynamo KV router selects an eligible worker using reusable KV cache state and projected active load. Use it when prefix reuse should influence placement; use a non-KV routing mode when your deployment needs only load balancing or an externally selected worker.

## Start With Your Request Path

Choose the page that matches where requests enter Dynamo:

| Request path | Start here |
| --- | --- |
| Local Dynamo Frontend | [KV-Aware Routing for the CLI](../../../../cli/kv-aware-routing/overview.mdx) |
| Dynamo Frontend on Kubernetes | [Dynamo Frontend Routing](../../../../kubernetes/kv-aware-routing/dynamo-frontend.md) |
| Kubernetes Gateway API | [KV-Aware Routing on Kubernetes](../../../../kubernetes/kv-aware-routing/overview.md) |
| Custom or multi-tier request path | [Standalone Router](../../../../cli/kv-aware-routing/standalone-router.md) |

For a topology comparison and the configuration boundary between the Frontend and workers, see the [Router Guide](router-guide.md).

## Follow a Request Through the Router

1. The request host tokenizes and normalizes the request.
2. The router filters workers that cannot serve it.
3. The router scores eligible workers using cache overlap and projected load.
4. Aggregated deployments run on the selected worker, while disaggregated deployments select separate prefill and decode workers. Workers publish KV lifecycle events when available; set `--no-router-kv-events` to predict cache state when the router cannot consume them.

Read [KV-Aware Routing](../../concepts/system-architecture/kv-aware-routing.md) for the architecture-level flow. Read [Routing Concepts](routing-concepts.md) for the cost model, [Router Filtering](worker-filtering.md) for eligibility, and [Deficit Round Robin Queue Scheduling](deficit-round-robin.md) for policy-class arbitration.

## Continue by Task

| Need | Use |
| --- | --- |
| Tune cache and load tradeoffs | [Configuration and Tuning](configuration-and-tuning.md) |
| Run separate prefill and decode pools | [Disaggregated Serving](disaggregated-serving.md) |
| Recover router state or run replicas | [Router Operations](router-operations.md) |
| Run router primitives outside the Frontend | [Standalone Services](standalone-indexer.md) |
| Change or test router behavior | [Develop the Router](router-design.md) |
| Run the router on Kubernetes | [Using the Dynamo Frontend](../../../../kubernetes/kv-aware-routing/dynamo-frontend.md) in the Deployment tab |
| Send short prompts to an aggregated path | [Conditional Disaggregation](../../../advanced-customizations/conditional-disaggregation.md) in Engines |
| Compare router settings in simulation | [Example: Router End-to-End Latency Sweep](../ai-simulate-experimental/sweeper-experimental/router-end-to-end-latency-sweep.md) in Simulation |
| Test a router change | [Router Testing](router-testing.md) |
| Configure the Global Router service | [Global Router Configuration](../../../../reference/components/global-router-configuration.mdx) in Reference |

Every page in this section, by group:

| Group | Pages |
| --- | --- |
| Understand Routing | [Router Guide](router-guide.md), [Routing Concepts](routing-concepts.md), [Router Filtering](worker-filtering.md), [Deficit Round Robin](deficit-round-robin.md), [Two-Tier Policy](two-tier-policy.mdx), [Session Affinity](session-affinity.mdx), [Session Prefix Index](session-prefix-index.mdx) |
| Configure and Operate | [Configuration and Tuning](configuration-and-tuning.md), [Router Operations](router-operations.md), [KV Event Replay Comparison](kv-event-replay-comparison.md), [Verify and Monitor the Router](verify-and-monitor-the-router.mdx), [Troubleshoot Routing](troubleshoot-routing.mdx) |
| Distributed Deployments | [Disaggregated Serving](disaggregated-serving.md), [Topology-Aware KV Transfer](topology-aware-kv-transfer.md), [Offloading Support Matrix](offloading-support-matrix.md), [Pool Relay Concepts](multi-dc-kv-routing.md) |
| Standalone Services | [Standalone Indexer](standalone-indexer.md), [Standalone Slot Tracker](standalone-slot-tracker.md), [Standalone Selection](standalone-selection.md) |
| Develop the Router | [Write Custom Routing Strategies](custom-worker-selection.mdx), [Write an Admission Control Plugin](custom-admission-control.md), [Request Classifier and Queue](request-classifier-and-queue.mdx), [Write a KV Hint Plugin](hint-policies.md), [Router Examples](router-examples.md), [Router Design](router-design.md) |

The [Frontend Configuration Reference](../../../../reference/components/frontend-configuration.mdx#router) is the canonical source for embedded-router flags, environment variables, defaults, and boolean forms.

## Advanced: Use It Without the Rest of Dynamo

Most deployments run the router inside the Dynamo Frontend, as above. If you have your own request path, you can take parts of the router on their own:

| Part | What you get | Page |
| --- | --- | --- |
| Router service (`python -m dynamo.router`) | KV-aware routing as its own Dynamo service, behind your own entry point | [Standalone Router](../../../../cli/kv-aware-routing/standalone-router.md) |
| KV indexer (`python -m dynamo.indexer`) | An HTTP service you query for which workers hold which KV blocks | [Standalone KV Indexer](standalone-indexer.md) |
| Slot tracker (`python -m dynamo.slot_tracker`) | Active-request load accounting over HTTP | [Standalone Slot Tracker](standalone-slot-tracker.md) |
| Selection service (`python -m dynamo.select_service`) | Worker selection and reservation accounting, without forwarding inference requests | [Standalone Selection Service](standalone-selection.md) |
| Dynamo Frontend with sidecars beside stock engine servers | KV-aware routing in front of vLLM, SGLang, or TensorRT-LLM servers you keep running; a CPU-only Dynamo sidecar registers each server | [In-Process and Sidecar Engines](../../concepts/system-architecture/sidecar-backends.mdx) |
| Dynamo EPP in front of vanilla vLLM pods (Kubernetes Gateway API) | Dynamo's KV-aware routing for existing upstream vLLM pods, without Dynamo workers. **Experimental.** | [Using GAIE with vanilla vLLM](../../../../kubernetes/kv-aware-routing/vanilla-vllm-onramp.mdx) |

The router service runs on the Dynamo runtime. The indexer, slot tracker, and selection service do not: you register workers over HTTP, and the indexer and selection service read KV events straight from the workers' ZMQ streams.
