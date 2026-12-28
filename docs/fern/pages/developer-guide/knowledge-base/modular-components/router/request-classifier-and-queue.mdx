---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Request Classifier and Queue
subtitle: How the router labels a request, decides whether it waits, and hands it to worker selection
---

Before the router picks a worker, two stages decide what happens to a request: an optional request classifier labels it, and the policy-class queue decides whether it waits. This page explains the two stages and how they connect. To write a classifier, see [Write an Admission Control Plugin](custom-admission-control.md). For queue settings, see [Policy-Class Queues](configuration-and-tuning.md#policy-class-queues).

The order is: overlap lookup, classify, queue, then worker selection and booking.

## What a Classifier Can Do

A classifier is a Rust plugin linked into the frontend. Its `classify` call reads the request and, if it declared any, the per-worker inputs (cache overlap, load and others), then returns the request with overrides set, or an error to reject it. It can:

- Set the request's policy class, an explicit due time, and its scheduling cost in tokens. The queue uses all three.
- Set a soft target worker, or clear it. This is the same preference that soft [session affinity](session-affinity.mdx) sets. Hard pins and caller eligibility constraints stay authoritative.
- Set the priority forwarded to the backend engine. The router's own queue order does not change.
- Put the request in its own lane within its class, keyed for example by session ID, so a held request blocks only that lane.
- Observe each request's lifecycle through events: sent, responding, completed and aborted.

`classify` runs under a router-wide lock and must not wait. **Experimental.** A classifier that needs to hold a request until something else happens, such as a turn finishing, returns a dispatch gate. The router queues the request at once and asks the gate before each dispatch.

To reject a request for capacity, return a `CapacityExhausted` error. The frontend answers HTTP 529 by default, or 429 with `DYN_HTTP_OVERLOAD_STATUS_CODE=429`.

A request fails before it is queued if the classifier sets a scheduling cost of `0` or a policy class the configuration does not define.

## What the Queue Does

The queue holds a request only while every eligible worker is past its class's busy threshold, for example `prefill_busy_threshold_frac: 1.0`. When a worker has room, the queue releases requests in the class's order. With no busy threshold set, nothing waits in the router: requests go straight to workers, and a classifier's due time cannot limit how long they wait there.

## Select a Classifier

Name one classifier in the router policy YAML, the file passed to `--router-policy-config`:

```yaml
request_classifier:
  type: output_length_prediction
```

One classifier runs per frontend process. `type` selects a registered classifier, and an optional `parameters` mapping is validated by that classifier at startup. Unknown types and invalid parameters stop startup. Without a `request_classifier` block, requests pass through unchanged.

The frontend ships two classifiers:

| Type | What it does |
|---|---|
| `thunderagent` | Program-aware admission for agent sessions, used with the paired `thunderagent` worker-selection policy. **Experimental.** See [Schedule Agents with ThunderAgent](../../../../use-cases/agents/thunderagent-program-scheduler.md#native-frontend-plugin). |
| `output_length_prediction` | Predicts each request's output length and forwards it as the backend priority, so engines that order by priority serve the shortest predicted reply first. See [Priority Scheduling](../../../../use-cases/agents/priority-scheduling.mdx#prioritize-short-replies-automatically). |

A custom classifier is a Rust crate compiled into the frontend. See [Write an Admission Control Plugin](custom-admission-control.md).

## Related Topics

- [Write an Admission Control Plugin](custom-admission-control.md)
- [Deficit Round Robin](deficit-round-robin.md)
- [Session Affinity](session-affinity.mdx)
