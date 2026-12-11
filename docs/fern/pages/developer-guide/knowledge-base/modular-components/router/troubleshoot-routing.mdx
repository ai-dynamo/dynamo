---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Troubleshoot Routing
subtitle: Symptoms, causes and fixes for the Dynamo router
---

Start with the checks in [Verify and Monitor the Router](verify-and-monitor-the-router.mdx). They confirm that the router sees the workers, receives KV events and credits cached prefixes. Then find your symptom below.

## Requests Ignore the Cache

**Symptom.** Repeated prompts spread across workers, `dynamo_component_router_kv_hit_rate` stays near zero, or the `Selected worker` log lines show `router_mode` other than `kv`. Every routing mode logs `Selected worker`, so check its `router_mode` field rather than whether the line appears.

| Cause | Check | Fix |
|---|---|---|
| The frontend is not in KV mode | The frontend's startup flags | Without `--router-mode` the frontend uses round-robin, or KV mode when `--router-policy-config` is given. Start it with `--router-mode kv`. |
| Workers do not publish KV events | `dynamo_component_kv_cache_events_applied{event_type="stored",status="ok"}` does not grow | Start vLLM and SGLang workers with `--kv-events-config`, TensorRT-LLM workers with `--publish-kv-events`. |
| The router cannot match a worker's event source | `dynamo_component_router_kv_event_source_mismatch_workers` is above `0` | Check the worker's KV event configuration and that the worker and frontend share discovery. |
| Prompts are shorter than one KV block, or differ in their first block | Compare prompt length with the block size | Only complete blocks are matched. Repeated prefixes must be at least one block long and start identically. |
| A custom or built-in policy that ignores cache is selected | The `worker_selection` block of `--router-policy-config` | Policies such as `round-robin`, `random` and `least-loaded` read no cache. See [Worker-Selection Policies](configuration-and-tuning.md#worker-selection-policies). |

## Requests Fail with HTTP 529 or 429

The frontend returns 529 for capacity rejections by default, or 429 with `DYN_HTTP_OVERLOAD_STATUS_CODE=429`.

| Cause | Check | Fix |
|---|---|---|
| A router queue limit rejected the request | `dynamo_frontend_router_admission_rejected_total{reason="queue_size_exceeded"}` | Raise the class's queue limits, or add workers. See [Policy-Class Queues](configuration-and-tuning.md#policy-class-queues). |
| The request's due time passed while it waited | `dynamo_frontend_router_admission_rejected_total{reason="due_time_passed"}` | Raise the deadline or the class budget, or add workers. |
| A request classifier rejected it | The classifier's own logs | See [Request Classifier and Queue](request-classifier-and-queue.mdx). |
| The session-affinity table is full | Many concurrent sessions, with affinity on | Raise `--router-session-affinity-max-entries`, or lower the TTL. See [Session Affinity](session-affinity.mdx). |
| A worker or pool reported overload | `dynamo_frontend_model_rejection_total` | Add workers or reduce load. |

## A Request Fails Right After Classification

A request classifier set a scheduling cost of `0`, or a policy class that the router policy file does not define. Both fail the request before it is queued. Fix the classifier or add the class.

## Requests Never Wait in the Router Queue

No busy threshold is set, so the queue never holds a request and requests go straight to workers. Set a threshold such as `prefill_busy_threshold_frac` on the policy class, or `--router-queue-threshold`. See [Policy-Class Queues](configuration-and-tuning.md#policy-class-queues).

## A Session Keeps Moving Between Workers

| Cause | Fix |
|---|---|
| Affinity is off | A session ID alone does not bind. Set `--router-session-affinity-ttl-secs`. |
| The binding expired | The session was idle longer than the TTL. Raise it above your agent's longest pause. |
| The bound worker became invalid | In `hard` mode the binding is dropped and a new worker is chosen. Check `dynamo_frontend_router_workers` for workers leaving. |
| `soft` mode and a policy that moves sessions | Expected with a custom policy. Use `hard` mode to keep sessions in place. |
| Several frontends without ingress stickiness | Bindings sync between replicas on a best-effort basis. Route each session to one frontend at the ingress. |

See [Session Affinity](session-affinity.mdx).

## Workers Are Missing from Routing

`dynamo_frontend_router_workers{state="available"}` is lower than the number of workers you started. `dynamo_frontend_router_worker_state` has one sample per discovered worker with a `reason`:

- `initializing`: the worker is still starting. Wait.
- `checksum_mismatch`: the worker's model card differs from the card of the workers already serving the model. Start it with the same model configuration as the others.
- `invalid_config`: its data-parallel rank range is invalid.
- `unavailable`: it is absent from the router's current availability view.

See [Router Worker Inventory](../../../../reference/observability/metrics-catalog.mdx#router-worker-inventory) for every reason.

## The Frontend Refuses to Start

| Message | Cause |
|---|---|
| `enable_session_prefix_index requires use_kv_events=true` | `--enable-session-prefix-index` with `--no-router-kv-events` |
| `enable_session_prefix_index is not supported with use_remote_indexer=true` | `--enable-session-prefix-index` with `--use-remote-indexer` |
| `--router-session-affinity-ttl-secs must be between 1 and 31536000` | An affinity TTL of `0` or above one year |
| `--router-mode <mode> and --router-policy-config are mutually exclusive` | A policy file with a router mode other than `kv`. Remove `--router-mode`, or use `kv`. |
| An error naming an unknown policy or classifier type, or an unknown parameter | A typo in `--router-policy-config`. Policy parameters are validated at startup. |

## Related Topics

- [Verify and Monitor the Router](verify-and-monitor-the-router.mdx)
- [Session Affinity](session-affinity.mdx)
- [Request Classifier and Queue](request-classifier-and-queue.mdx)
- [Router Operations](router-operations.md)
