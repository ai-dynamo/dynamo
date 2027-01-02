---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Admission Control Architecture
subtitle: Protect serving capacity and govern how competing requests share it.
---

NVIDIA Dynamo admission control aims to preserve useful service under load and govern how competing
requests share capacity.

For deployment instructions, see [Admission Control on Kubernetes](../../../../kubernetes/fault-tolerance/admission-control.md).

## Goal

Admission control protects **goodput** and **quality of service (QoS)** by deciding which requests
to admit, delay, or reject before they consume engine capacity.

**Goodput:**

- **Useful throughput:** sustain the rate of successful requests that meet their service-level
  objectives (SLOs).
- **Overload protection:** bound concurrent work and backlog so excess demand does not overwhelm
  serving resources.

**Quality of service (QoS):**

- **Priority:** favor requests according to the provider's priorities and service objectives when
  capacity is contested.
- **Fairness:** share capacity among competing request classes according to provider-defined shares,
  preventing one class from monopolizing service.

The graph illustrates the goodput goal: useful work should remain near sustainable capacity as
demand grows.

![Conceptual plot of goodput against offered request rate, not benchmark data. The dotted line is offered demand. Below SLO-feasible capacity, goodput tracks demand. With admission control (green), goodput holds a plateau at maximum goodput as demand keeps growing. Without it (dark), overload erodes goodput toward zero.](../../../../../assets/img/concepts-admission-goodput-goal.svg)

This graph illustrates the goal; it is not benchmark data or a guarantee for every workload. The
backend gate provides local capacity protection; priority and fairness policies across request classes
are planned at the router.

## Backend

Backend admission control covers Dynamo Python workers that register a model, including unified
backend `LLMEngine` workers, and the vLLM, SGLang, TensorRT-LLM, and LPX sidecars. The TensorRT-LLM
and SGLang image and video diffusion workers register a model with `register_model`, so they are
covered too. Each of these workers has its own gate, including separate prefill and decode workers
in a disaggregated deployment. The model-serving endpoints of a worker share its gate. Other
endpoints, such as control and indexer RPCs and generic Python endpoints, do not go through it.

> [!NOTE]
> **Workers built on a unified backend
> [`RawEngine`](../../../advanced-customizations/writing-custom-backends/writing-unified-backends.md)
> have no admission gate.** This includes Python workers whose engine subclasses the unified backend
> `DiffusionEngine`, such as `SampleDiffusionEngine`, and the Triton sidecar. These workers do not
> read the [settings below](#configuration), send requests straight to the engine, and do not expose
> the `dynamo_backend_admission_*` metrics.

### Request Flow

The gate keeps excess work outside the engine using two limits and a bounded first-in, first-out
(FIFO) queue:

| Limit | What it controls |
|---|---|
| Engine request limit | How many requests can be at the engine from admission until they finish. |
| Engine request waiting limit | How many admitted requests can still be waiting for their first generated token or completion. |

A new request enters the engine immediately only when both limits have room and its queue is empty.
Otherwise, it waits in the queue without using engine capacity. As capacity becomes available, the gate admits the
oldest queued request that fits. When the queue is full, the gate rejects new requests before they
reach the engine.

![A request arrives at a backend worker's admission gate. If both engine limits have room and its queue is empty, it goes to the backend engine. If not and the queue has space, it waits in the bounded FIFO queue, one per DP rank, and the oldest queued request that fits enters the engine once both limits have room. If the queue is full, the gate rejects the request before it reaches the engine, and the client gets HTTP 529. The engine releases waiting capacity at the first generated token or completion, and request capacity when the response stream ends; released capacity lets queued requests in.](../../../../../assets/img/concepts-admission-gate.svg)

Waiting ends at the first generated token or completion, whichever comes first, for every worker
role. A request can complete without generating a token. Once waiting ends, the request still counts
toward the engine request limit until its response stream ends. Interim metadata does not end the
wait.

Cancelled queued requests are removed and free their queue space. Requests that finish, fail, or are
cancelled at the engine free their remaining capacity. The gate does not preempt engine work, and by
default it enforces no queue waiting-time limit.

**Queue timeout.** With a request queue timeout set, a request still queued that long after it joined
the queue is removed and rejected as an overload, the same way a request is when the queue is full, so
the Frontend can migrate or retry it instead of leaving it to wait. The timeout covers time in the gate
queue only. It does not account for work done before the request reached the worker or for engine
queueing after admission. If capacity is handed to a request at the same moment its timeout runs out,
the request is admitted.

**Data-parallel ranks.** Each data-parallel (DP) rank has its own limits and FIFO queue. A request with
a specified, recognized rank uses that rank's queue and limits. A busy rank does not prevent another
rank with available capacity from admitting work.

Requests without a specified or recognized rank use a shared queue and draw from the combined capacity
of all ranks. They do not get extra capacity or count against every rank. Ranked requests must fit
both their own rank's limits and the remaining combined capacity; unranked requests need only fit the
combined capacity. These rules apply to both engine limits and queue space, so ranked and unranked
requests can hold each other back when the worker's combined capacity is full.

**Rejection scope.** Every rejection reaches the client as an overload, HTTP 529 by default. When the
worker could still admit or queue other requests, such as requests for another rank, the rejection
names the rejected request's rank, and the Frontend keeps routing new requests to the worker. When the
worker could neither admit nor queue any request, the rejection applies to the whole worker, and the
Frontend stops routing new requests to it for up to one second. Rejections of unranked requests always
apply to the whole worker.

### Configuration

> [!NOTE]
> **Backend admission control is disabled by default.** To enable it, apply the
> [recommended starting limits](#best-practices), then tune them to your traffic shape and SLOs.

Set these on a gated backend worker (see [Backend](#backend)). All values apply **per DP rank**;
the worker's total capacity is the combined capacity of its ranks. Restart the worker to change a
setting.

| Setting | Environment variable | Also configured by | Default |
|---|---|---|---|
| Engine request limit | `DYN_BACKEND_ADMISSION_ENGINE_REQUEST_LIMIT` | `--engine-request-limit`; alias `DYN_ENGINE_REQUEST_LIMIT` | Unset: unlimited |
| Engine request waiting limit | `DYN_BACKEND_ADMISSION_ENGINE_REQUEST_WAITING_LIMIT` | Alias `DYN_BACKEND_ADMISSION_ENGINE_WAIT_LIMIT` | Unset: unlimited |
| Request queue limit | `DYN_BACKEND_ADMISSION_REQUEST_QUEUE_LIMIT` | Alias `DYN_DYNAMO_REQUEST_QUEUE_LIMIT` | `0`: no queue. A positive queue limit requires at least one engine limit; otherwise, worker startup fails. |
| Request queue timeout | `DYN_BACKEND_ADMISSION_REQUEST_QUEUE_TIMEOUT_MS` | None | Unset: no waiting-time limit |

Both engine limits accept positive integers. The queue limit accepts non-negative integers; `0`
disables queueing, so requests that cannot enter immediately are rejected. The queue timeout accepts a
positive integer number of milliseconds and applies to each queued request, whatever its rank. Without
a queue it has no effect, and the worker logs a warning.

Setting either engine limit enables admission control. An engine limit left unset stays unlimited, but
the gate still reports its occupancy. With both engine limits unset, the gate is disabled: requests pass
straight to the engine, and existing engine and transport behavior governs them. On a `RawEngine`
worker, these settings have no effect, and the worker does not check the queue limit at startup.

An explicit `--engine-request-limit` takes precedence over environment variables. Each canonical
variable takes precedence over its alias. Invalid environment values log a warning and fall back to
the next source; an invalid CLI value fails startup.

Until the engine reports its ranks, the gate assumes one rank and handles all requests as unranked.

### Best Practices

**Enable admission control with engine-based starting limits.** Set the three limits below using the
engine's `max_num_seqs` (may be found in the worker log):

| Setting | Starting value per DP rank |
|---|---|
| `DYN_BACKEND_ADMISSION_ENGINE_REQUEST_LIMIT` | `max_num_seqs` |
| `DYN_BACKEND_ADMISSION_ENGINE_REQUEST_WAITING_LIMIT` | `max_num_seqs` |
| `DYN_BACKEND_ADMISSION_REQUEST_QUEUE_LIMIT` | `2 × max_num_seqs` |

These settings keep excess work outside the engine once it holds `max_num_seqs` requests, with a
queue to absorb bursts. Increasing either engine limit does not increase the engine's batch
capacity.

> [!NOTE]
> **Set the queue limit together with the engine limits.** The queue limit defaults to `0`. If you set
> an engine limit and leave the queue at `0`, the worker rejects every request that does not fit under
> that limit at once, with no waiting at the gate.

**Tune from there for your workload and SLOs.** Use the request limit to bound ongoing work, including
requests already streaming, and the waiting limit to bound work still awaiting a first token or
completion; size the waiting limit with Little's law, as described below. A deeper queue absorbs
longer bursts at the cost of longer waits; unless you set a request queue timeout, the gate does not
reject requests based on how long they have waited. Validate each change under representative load,
watching goodput and latency.

**Bound the queue wait when queued work depends on state that expires.** A request waiting in the gate
queue is not yet visible to the engine. In a disaggregated deployment, a decode worker's queue can hold
requests whose prefill already finished on another worker, and the prefill side may keep their KV
blocks only for a limited time. Set `DYN_BACKEND_ADMISSION_REQUEST_QUEUE_TIMEOUT_MS` on the decode
worker well below the prefill-side KV hold time, leaving margin for time already spent before
queueing and for the engine's own delay after admission. For vLLM, the prefill-side
`kv_lease_duration` defaults to 30 seconds; TensorRT-LLM's `kv_transfer_timeout_ms` defaults to
60,000 milliseconds (60 seconds). Use the configured values for your deployment. The timeout
limits queue delay; it does not guarantee that the KV blocks are still valid when the engine reads
them. Monitor the rate of `dynamo_backend_admission_request_queue_timeout_total` and compare
measured queue wait durations and traffic bursts with the configured timeout before deciding
whether to increase capacity or adjust the timeout within the KV hold-time budget.

#### Size the waiting limit with Little's law

[Little's law](https://web.mit.edu/urban_or_book/www/book/chapter4/4.4.html) relates average occupancy,
arrival rate, and time spent in a stage:

```text
L = C × W
```

For the engine waiting stage, `L` is the average number of waiting requests, `C` is the admission
rate in requests per second, and `W` is the mean time in seconds from admission to the first generated
token or completion.

Measure a warmed-up worker at the highest steady load that meets your latency SLO. The gate reports
occupancy only while it is enabled, so during this calibration set an engine limit high enough that
the gate does not constrain admission, and confirm there is no gate queueing or rejection. Measure
prefill and decode workers separately.

For one worker and one known `dp_rank`, use the same steady interval to measure:

- `L`: the time average of `dynamo_backend_admission_engine_request_waiting_count`.
- `C`: the rate of `dynamo_backend_admission_request_admit_total`, summed across
  `source="direct"` and `source="queue"`.

Then `L / C` estimates `W`. This window includes engine queueing and downstream prefill waits after
admission, but excludes the gate queue and earlier upstream processing. Frontend TTFT therefore
measures a different window. Use a run with negligible failures and cancellations, since those also
release waiting capacity. The result is a mean, not a median or percentile.

Round `C × W` up to get an initial candidate for
`DYN_BACKEND_ADMISSION_ENGINE_REQUEST_WAITING_LIMIT`—equivalently, round the measured `L` up.
For example, 50 requests/second with a mean wait of 0.24 seconds gives 12 waiting requests on average.
Validate that candidate under representative load and bursts: a hard limit at the average occupancy
can reduce throughput, and the mean does not bound tail latency. Adjust while checking goodput and
latency percentiles.

For multi-rank workers, `dp_rank="unspecified"` does not reveal how the engine distributes those
requests across ranks, so it cannot provide a per-rank sizing estimate.

### Metrics

Each gated worker exposes the following metrics; `RawEngine` workers do not. In the **Labels**
column, `dp_rank` is the rank ID, such as `"4"`, or `"unspecified"` for unranked requests.

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `dynamo_backend_admission_engine_request_count` | Gauge | `dp_rank` | Requests admitted to the engine that have not finished. |
| `dynamo_backend_admission_engine_request_waiting_count` | Gauge | `dp_rank` | Admitted requests still awaiting their first generated token or completion. |
| `dynamo_backend_admission_request_queue_count` | Gauge | `dp_rank` | Requests waiting outside the engine in gate queues. |
| `dynamo_backend_admission_request_receive_total` | Counter | `dp_rank` | All requests received by the gate, counted once regardless of outcome. |
| `dynamo_backend_admission_request_admit_total` | Counter | `dp_rank`, `source="direct"` or `source="queue"` | Requests passed into the engine, directly or after queueing. |
| `dynamo_backend_admission_rejection_total` | Counter | `dp_rank` | Requests the gate could neither admit nor queue. |
| `dynamo_backend_admission_request_queue_timeout_total` | Counter | `dp_rank` | Requests rejected after waiting in a gate queue for the whole request queue timeout. Not included in `rejection_total`. |
| `dynamo_backend_admission_cancellation_total` | Counter | `dp_rank` | Requests cancelled before engine admission. |

Each request is counted under one `dp_rank` value. Sum across all values, including `unspecified`, for
worker totals. The gate counts requests only while admission control is enabled; while it is
disabled, these metrics stay at zero.

Compare engine and queue counts with their configured limits to identify where work accumulates.
Watch admission and rejection rates alongside client-visible goodput when tuning under load.

## Router

The KV router has its own admission queue in front of worker selection. It groups requests into
policy classes, shares dispatch capacity across classes with
[Deficit Round Robin](../../modular-components/router/deficit-round-robin.md), and orders requests
within a class by deadline by default. A request classifier can assign each request's class,
deadline, cost, or backend priority, hold it, or reject it; see
[Write an Admission Control Plugin](../../modular-components/router/custom-admission-control.md).
