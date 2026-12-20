---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Request Trace Reference
subtitle: Record selection, sinks, rotation, OTLP export, and the dynamo.request.trace.v1 schema
---

Request tracing emits replay metadata, optional chat payloads, and optional harness tool events to
one or more sinks. For the capture and replay workflow, see
[Observe a Local Deployment](../../cli/operations/observability.mdx#capture-and-replay-requests).

## Configuration

| Variable | Default when enabled | Values | Description |
| --- | --- | --- | --- |
| `DYN_REQUEST_TRACE` | unset | Truthy value | Master switch. When enabled and `DYN_REQUEST_TRACE_RECORDS` is unset, emits `request_end,tool`. |
| `DYN_REQUEST_TRACE_RECORDS` | `request_end,tool` | `request_end`, `request_payload`, `tool`, `router_selection` | Comma-separated record types. Setting the variable enables only the listed types. |
| `DYN_REQUEST_TRACE_SINKS` | `file` | `file`, `stderr`, `nats`, `otel`, `s3` | Comma-separated sinks. |
| `DYN_REQUEST_TRACE_FILE_PATH` | `/tmp/dynamo-request-trace` | Path or prefix | Literal path for `jsonl`; segment prefix for `jsonl_gz`. |
| `DYN_REQUEST_TRACE_FILE_FORMAT` | `jsonl_gz` | `jsonl`, `jsonl_gz` | File encoding and rotation mode. |
| `DYN_REQUEST_TRACE_CAPACITY` | `1024` | Positive integer | Best-effort in-process broadcast capacity. |
| `DYN_REQUEST_TRACE_NATS_SUBJECT` | `dynamo.request_trace.v1` | NATS subject | Subject used by the `nats` sink. |
| `DYN_REQUEST_TRACE_OTEL_MAX_PAYLOAD_BYTES` | `4194304` | Positive integer bytes | Maximum serialized OTLP payload attribute. Oversized payloads emit an incomplete marker. |
| `DYN_REQUEST_TRACE_FILE_BUFFER_BYTES` | `1048576` | Integer bytes | File batching threshold. |
| `DYN_REQUEST_TRACE_FILE_FLUSH_INTERVAL_MS` | `1000` | Integer milliseconds | Periodic file flush interval. |
| `DYN_REQUEST_TRACE_FILE_ROLL_BYTES` | `268435456` | Positive integer bytes | Gzip roll threshold in uncompressed bytes. |
| `DYN_REQUEST_TRACE_FILE_ROLL_LINES` | unset | Positive integer records | Optional gzip roll threshold in records. |
| `DYN_REQUEST_TRACE_FILE_ROLL_INTERVAL_SECS` | unset | Positive integer seconds | Optional gzip roll threshold in seconds since the segment's first record. See [Segment rolls](#segment-rolls). |
| `DYN_REQUEST_TRACE_S3_BUCKET` | unset | Bucket name | Destination bucket for the `s3` sink. Required when `DYN_REQUEST_TRACE_SINKS` includes `s3`. |
| `DYN_REQUEST_TRACE_S3_REGION` | unset | Region name | Region override for the `s3` sink. When unset, the client uses `AWS_REGION`, then `AWS_DEFAULT_REGION`, then `us-east-1`. |
| `DYN_REQUEST_TRACE_S3_PREFIX` | unset | Object key prefix | Key prefix for the `s3` sink. When unset, records land at the bucket root. |
| `DYN_REQUEST_TRACE_S3_ROLL_UNCOMPRESSED_BYTES` | `67108864` | Positive integer bytes | Batch roll threshold for the `s3` sink in uncompressed bytes. |
| `DYN_REQUEST_TRACE_S3_FLUSH_INTERVAL_MS` | `10000` | Integer milliseconds | Periodic flush interval for the `s3` sink in milliseconds. |
| `DYN_REQUEST_TRACE_TOOL_EVENTS_ZMQ_ENDPOINT` | unset | ZMQ bind address | Optional PULL endpoint for harness tool events. Configure it on only one process. |
| `DYN_REQUEST_TRACE_TOOL_EVENTS_ZMQ_TOPIC` | `agent-tool-events` | ZMQ topic | First-frame topic filter. |
| `DYN_REQUEST_TRACE_HTTP_HEADER_CAPTURE_LIST` | unset | Header names | Comma- or whitespace-separated allowlist captured only on `request_payload` rows. Values are unredacted. Does not filter `agent_context.agent_headers` on `request_end` rows. |
| `DYN_REQUEST_TRACE_ROUTER_SELECTION_TOP_K` | `16` | Non-negative integer | Lowest-cost candidates kept per `router_selection` row. `0` keeps every scored candidate. The selected worker is always kept. |

Legacy `jsonl` and `jsonl_gz` sink values, `DYN_REQUEST_TRACE_OUTPUT_PATH`, and
`DYN_REQUEST_TRACE_JSONL_*` remain migration aliases. `DYN_AUDIT_*` variables are migration shims,
not wire-compatibility aliases. Prefer `DYN_REQUEST_TRACE_*` for new deployments.

### Segment rolls

The `jsonl_gz` format writes numbered segments such as `/tmp/dynamo-request-trace.000000.jsonl.gz`.
A segment closes when it reaches `DYN_REQUEST_TRACE_FILE_ROLL_BYTES`,
`DYN_REQUEST_TRACE_FILE_ROLL_LINES`, or `DYN_REQUEST_TRACE_FILE_ROLL_INTERVAL_SECS`, whichever comes
first. The size and line limits are checked only when a record arrives, so a segment that reached
one of them stays open until the next record. The age limit is also checked on every flush tick.
The plain `jsonl` format never rolls.

Set `DYN_REQUEST_TRACE_FILE_ROLL_INTERVAL_SECS` on low-traffic models so closed segments appear
without waiting for the size or line limit. The age is measured from the segment's first record
and checked once per `DYN_REQUEST_TRACE_FILE_FLUSH_INTERVAL_MS`, so a segment closes within one
flush interval of its deadline even when no more records arrive. A segment with no records never
rolls. Unset or `0` disables the age roll.

After an idle age roll, the writer immediately opens the next numbered segment and writes an
empty gzip member to it. Readers can identify the closed segment by checking that a
higher-numbered segment exists, including from another container sharing the spool volume.
The new segment decodes to zero JSONL lines until another record arrives. It never rolls while
empty, so each idle period creates only one extra file. Size and line rolls create the next
segment when the next record is flushed.

## Sink Behavior

Request trace initialization is best effort. Sinks are built in one group, so if any sink in
`DYN_REQUEST_TRACE_SINKS` cannot be constructed — a missing `DYN_REQUEST_TRACE_S3_BUCKET`, an
unreachable NATS server, or an `s3` sink on a build without the `request-trace-s3` feature — Dynamo
logs `Request trace initialization failed; continuing without trace sink` with the underlying error,
starts no sink from that list, and continues serving. Startup does not fail, so detect this from the
logs rather than from process exit: a successful group logs `Request trace sinks ready` with the
sink count.

The `otel` sink maps each row to one OTLP `LogRecord` in scope `dynamo.request_trace`. It resolves
transport settings in this order:

- Protocol: `OTEL_EXPORTER_OTLP_LOGS_PROTOCOL`, then `OTEL_EXPORTER_OTLP_PROTOCOL`, then `grpc`.
- Endpoint: `OTEL_EXPORTER_OTLP_LOGS_ENDPOINT`, then `OTEL_EXPORTER_OTLP_ENDPOINT`, then the protocol
  default. Dynamo appends `/v1/logs` only to a generic HTTP/protobuf endpoint.
- Service name: `OTEL_SERVICE_NAME`, default `dynamo`.

Setting `DYN_REQUEST_TRACE_SINKS=stderr` does not enable OTLP export. Include `otel`, for example
`file,otel` or `stderr,otel`.

The `s3` sink writes records directly to an S3 bucket as gzipped JSONL objects, one object per rolled
batch. Records are batched in-process and uploaded when the batch reaches
`DYN_REQUEST_TRACE_S3_ROLL_UNCOMPRESSED_BYTES` or when `DYN_REQUEST_TRACE_S3_FLUSH_INTERVAL_MS`
elapses. Object keys are `{prefix}/{yyyy}/{mm}/{dd}/{host}-{HHMMSS}-{run_id}-{seq}.jsonl.gz`, where
`run_id` is a per-process UUID that keeps container restarts and hostname collisions from overwriting
earlier batches. Credentials come from the shared object-store client's provider chain (environment
variables, IMDS, IRSA, and Pod Identity). Shared AWS config and credential profiles are not loaded;
how the frontend pod is credentialed is a deployment concern. On terminal upload failure the batch
is dropped and a warning is logged; no on-disk retry queue is kept.

```bash
export DYN_REQUEST_TRACE=1
export DYN_REQUEST_TRACE_SINKS=s3
export DYN_REQUEST_TRACE_S3_BUCKET=my-org-request-traces
export DYN_REQUEST_TRACE_S3_REGION=us-west-2
export DYN_REQUEST_TRACE_S3_PREFIX=frontend-a/prod
```

<Note>
The `s3` sink is compiled in only when `dynamo-telemetry` is built with the `request-trace-s3` cargo
feature. Shipped Dynamo Python wheels enable it; local source builds pass
`--features request-trace-s3` to `maturin develop`.
</Note>

## Record Types

### `request_end`

Contains compact replay metadata and, when available, per-request timing and KV-cache metrics. Session headers add session identity, finish metadata, and tool-call metadata. Session identity does not enable sticky routing.

Every row carries the request's `model`. When the client sends an `x-request-id` header, the row carries it as `x_request_id`. Dynamo assigns its own `request_id`, so `x_request_id` is the key a client uses to join rows to its own records.

Requests with recognized session identity also include captured raw headers in `agent_context.agent_headers`. This map is emitted independently of `DYN_REQUEST_TRACE_HTTP_HEADER_CAPTURE_LIST` and does not require `request_payload` capture. Values are unredacted and may contain arbitrary client data; metadata-only tracing is not a content-sanitization guarantee. Do not send credentials, secrets, or prompt content in agent metadata headers. See [Connect an Agent Harness](../../use-cases/agents/session-ids.mdx#agent-headers) for the captured header families, exclusions, and size limits.

`agent_context.input_trigger` records what started the request: `user_message`, `tool_result`, or `other`. Dynamo classifies it from the content of Chat Completions, Responses, and Anthropic Messages requests. Completions requests carry no message roles, so their `request_end` rows always show `other`. Tool event rows omit the field.

### `request_payload`

Contains the OpenAI `/v1/chat/completions` client request and, when available, its response. Dynamo
emits one row per eligible request. Canceled or failed requests omit `payload.response`. Oversized
OTLP bodies use `payload_complete=false` and `payload_drop_reason`.

Allowlisted headers appear at `payload.http_request_headers`. Matching is case-insensitive. Empty,
non-UTF-8, and unlisted values are omitted. Because values are not redacted, do not capture
credential-bearing headers.

### Tool Events

Harness events enter through the optional ZMQ endpoint and are normalized into request trace rows
before fan-out to the configured sinks.

### `router_selection`

Opt-in with `DYN_REQUEST_TRACE_RECORDS=request_end,router_selection`. The KV router emits one row
per scheduler selection with the final per-candidate cost of every eligible worker the policy
scored, so a routing decision can be audited without debug logging. Disaggregated serving emits one
row per phase, distinguished by `worker_type`. The row is captured by the process that runs the
router scheduler, published from the routing task after the scheduler answers, and never retained
for the request lifetime. Only a process that initialized request tracing captures it; today that is
the frontend, not a standalone Python router.

Each candidate is a `[worker_id, dp_rank, cost]` triple, and candidates are sorted by ascending
cost. By default each row keeps the 16 lowest-cost candidates plus the dispatched worker;
`DYN_REQUEST_TRACE_ROUTER_SELECTION_TOP_K` changes that count and `0` keeps every candidate.
`candidate_count` is the number of workers scored before truncation. The dispatched worker is always
among the candidates; locate it by joining the `request_end` row's worker id on `request_id`. Costs
are in the policy's units (scheduler-tracked KV blocks for the builtin policy) at full precision.
The record does not include the cost formula's inputs; custom policies own their formula, so the
host only knows the final cost. For ad-hoc inspection without tracing,
`DYN_LOG='info,dynamo_scheduler::selector=trace'` logs the same per-candidate costs as
`Scored worker candidate` lines, each stamped with `request_id`, `worker_type`, and `selected`.

## Record Schema

All rows use `schema: dynamo.request.trace.v1` and an `event_type`. A context-free replay row always contains the replay hashes, KV block size, input length, and output length. It also includes request timing, token counts, KV-cache hit metrics, and worker information when the tracker has recorded them:

```json
{
  "schema": "dynamo.request.trace.v1",
  "event_type": "request_end",
  "event_time_unix_ms": 1777312801000,
  "request": {
    "request_id": "dynamo-request-id",
    "request_received_ms": 1777312800000,
    "output_tokens": 16,
    "replay": {
      "trace_block_size": 64,
      "input_length": 128,
      "input_sequence_hashes": [14879255164371896291]
    }
  }
}
```

A payload row stores the client request under `payload.request`, the completed response under
`payload.response`, and a `payload_complete` marker. Optional captured headers appear under
`payload.http_request_headers`.

```json
{
  "schema": "dynamo.request.trace.v1",
  "event_type": "request_payload",
  "event_source": "dynamo",
  "payload": {
    "request_id": "dynamo-request-id",
    "endpoint": "openai.chat_completion",
    "model": "my-model",
    "request": {"model": "my-model", "messages": []},
    "response": {"id": "chatcmpl-example", "choices": []},
    "payload_complete": true
  }
}
```

A router selection row lists each retained candidate as a `[worker_id, dp_rank, cost]` triple. This
example, captured with `DYN_REQUEST_TRACE_ROUTER_SELECTION_TOP_K=3`, kept the three lowest-cost
candidates out of forty:

```json
{
  "schema": "dynamo.request.trace.v1",
  "event_type": "router_selection",
  "event_time_unix_ms": 1777312800123,
  "event_source": "dynamo",
  "selection": {
    "request_id": "dynamo-request-id",
    "worker_type": "decode",
    "pinned": false,
    "candidate_count": 40,
    "candidates": [[7, 0, 1.5], [9, 1, 1.5], [3, 0, 2.25]]
  }
}
```

`input_sequence_hashes` are Dynamo's sequence-aware rolling hashes. DynoSim maps them to compact
internal IDs while loading the original trace; it does not create an intermediate Mooncake file.

## Supported Replay Requests

Context-free replay rows must represent one model request. Dynamo skips requests with `n > 1`,
`best_of > 1`, prompt embeddings, multimodal inputs, or no usable tracker and KV cache block size.
Session context does not bypass these checks.

DynoSim accepts `dynamo.request.trace.v1` JSONL and JSONL.GZ directly, derives the trace block size,
and rejects mixed session-aware and context-free trace sets.

## Related

- [Observe a Local Deployment](../../cli/operations/observability.mdx#capture-and-replay-requests)
- [Logging Reference](logging.mdx#request-payload-export)
- [Environment Variables](environment-variables.mdx#request-tracing)
