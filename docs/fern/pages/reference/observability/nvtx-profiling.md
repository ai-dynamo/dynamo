---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: NVTX Profiling
subtitle: Annotate the Dynamo frontend and workers on an Nsight Systems timeline, and find one request's ranges in every process
---

Dynamo emits NVIDIA Tools Extension (NVTX) ranges and markers, so an Nsight Systems (`nsys`)
capture shows where time goes inside Dynamo and not only inside the inference engine. The Rust
runtime and the Python components are annotated separately and share one runtime switch,
`DYN_NVTX`. Both are off by default.

Every Dynamo range that belongs to a request carries a 64-bit key derived from the request id in
its NVTX payload, and each process emits an identity mark that maps the key back to the request id,
trace id, and `x-request-id`. Starting from a request that misbehaved, such as a Time To First
Token (TTFT) spike, you can find its frontend, routing, worker, and response-streaming ranges in each
process's report. For the step-by-step workflow, see
[Follow One Request into Nsight Systems](../../cli/operations/observability.mdx#follow-one-request-into-nsight-systems).

The annotations cover code that Dynamo controls: HTTP handling, preprocessing, routing, transport,
worker admission, handler code, and response publishing. Scheduler decisions, kernels, and KV
transfer inside vLLM, SGLang, TensorRT-LLM, or NIXL are not tagged with the request. The
`worker.engine.first_output` range tells you how long the engine took to produce its first output,
but not why.

## Enable the Markers

Set `DYN_NVTX=1` on every process you want annotated, and trace NVTX in `nsys`:

```bash
DYN_NVTX=1 nsys profile --trace=nvtx,osrt -o frontend.nsys-rep \
  python3 -m dynamo.frontend --http-port 8000
```

```bash
DYN_NVTX=1 nsys profile --trace=cuda,nvtx -o worker.nsys-rep \
  python3 -m dynamo.vllm --model Qwen/Qwen3-0.6B
```

When the switch takes effect, the Rust runtime logs `NVTX annotations enabled (DYN_NVTX)` at INFO
level. The line appears only if the build includes the `nvtx` feature and `DYN_LOG` lets INFO
messages through. If it is missing, check the log level first. If other INFO messages appear and
this one does not, the build does not include the feature; see
[Build Requirements](#build-requirements).

To profile on Kubernetes, see [Profiling with Nsight Operator](../../kubernetes/operations/nsight-operator-profiling.mdx).

## Environment Variable

| Variable | Default | Description |
|---|---|---|
| `DYN_NVTX` | unset (off) | Enables NVTX annotations in the Rust runtime and the Python components. Accepts `1`, `true`, `on`, or `yes` to enable and `0`, `false`, `off`, `no`, or empty to disable, trimmed and case-insensitive. Any other value is an error at startup, in both layers, rather than a silent "off". |

Since v1.7.0, `DYN_NVTX` also switches the Rust runtime's markers. It replaces
`DYN_ENABLE_RUST_NVTX`, which Dynamo no longer reads. Earlier releases read `DYN_NVTX` only in the
Python components, and accepted only `0` or `1`; any other value fails at import.

## Build Requirements

| Layer | Annotates | Requires |
|---|---|---|
| Rust runtime | Frontend HTTP handling, preprocessing, routing, transport, worker ingress and egress, the Python bridge, and the request-scoped ranges that Python handlers open through `dynamo._core` | The `nvtx` Cargo feature, which the published `ai-dynamo-runtime` wheels and container images include |
| Python components | Multimodal loading, encoding, and embedding transfer in the frontend and in the vLLM and SGLang workers | The `nvtx` Python package: `pip install "ai-dynamo[profiling]"`, already in the container images |

The published wheels and images have compiled the Rust markers in since v1.6.0, so they need no
rebuild. With `DYN_NVTX` unset, the markers add almost no cost; see
[Profiling Overhead](#profiling-overhead).

If `DYN_NVTX` is on but the `nvtx` Python package is missing, the Python layer logs
`DYN_NVTX is set but the nvtx package is not installed; NVTX markers are disabled` and the
process starts without the Python multimodal markers. The Rust markers are unaffected, and so are
the request-scoped handler ranges, which the Rust runtime emits.

### Build From Source

To build the Python bindings with the markers, include `nvtx` in the feature list:

```bash
cd lib/bindings/python
maturin develop --uv --features nvtx
```

To build a Rust binary for profiling, use the `profiling` profile, which is a release build with
debug symbols:

```bash
cargo build --profile profiling --features dynamo-runtime/nvtx
```

The feature compiles NVIDIA's header-only NVTX v3 API in through the `nvtx-sys` crate, so the build
needs libclang. The result has no `libnvToolsExt` dependency: the profiler's injection library is
loaded at runtime, and nothing is loaded when no profiler is attached.

## Request Key and Identity Mark

Request-scoped events are in the default NVTX domain. The NVTX message is only the stage name, for
example `kv_router.route_request:prefill` or `frontend.first_token`, so `nsys` aggregates per stage
rather than per request. A stage is a span or marker name, optionally followed by a lowercase
`:<qualifier>`. The request is carried in the event's unsigned 64-bit payload. In the `nsys` SQLite
export, these are `NVTX_EVENTS.text` and `NVTX_EVENTS.uint64Value`.

**Request key.** The payload is the FNV-1a 64-bit hash of the UTF-8 request id with the top bit
cleared (offset basis `0xcbf29ce484222325`, prime `0x100000001b3`, result masked with
`0x7FFFFFFFFFFFFFFF`). Clearing the top bit keeps the value a positive SQLite integer. The Rust and
Python code pin the same test vectors, so both sides agree.

```python
def rid_key(rid: str) -> int:
    h = 0xCBF29CE484222325
    for b in rid.encode("utf-8"):
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h & 0x7FFFFFFFFFFFFFFF
```

The request id is the one Dynamo assigns. The client sees it in the response `id` as
`chatcmpl-<rid>` from `/v1/chat/completions` and `cmpl-<rid>` from `/v1/completions`, and
OpenTelemetry spans carry it as `request_id` or `dynamo.request.id`.

**Identity mark.** Each process also emits instant markers (`eventType` 34) with the same payload
that map the key back to the identifiers:

```text
dynamo.request rid=<rid>[ trace=<trace-id>][ xrid=<x-request-id>][ engine_rid=<engine-id>]
```

- `trace` is the 32-character lowercase hex W3C trace id. `xrid` is the client's `x-request-id`.
  `engine_rid` is the engine's own request id when it differs from `rid`, for example SGLang's.
  Other attributes may follow; a parser must ignore unknown keys.
- Tokens are separated by one space. In values, whitespace becomes `_`, control characters are
  dropped, values are cut to 128 bytes, and empty values are omitted.
- A request can have several identity marks in one process; merge their attributes. The tracing
  mirror emits one for `http-request` on the frontend and one for `handle_payload` on each worker.
  A handler range that carries attributes, such as `engine_rid`, emits another.

Which attributes appear depends on whether the process has trace context. A process has trace
context when OpenTelemetry export is on or when it logs JSONL (`DYN_LOGGING_CONSOLE_FORMAT=jsonl`, or
the legacy `DYN_LOGGING_JSONL=1`). Without export, Dynamo still generates trace ids locally; it does
not send them to a collector. Each row is the setting of the process that emits the mark. A worker
reads `trace` and `xrid` from the request headers whatever its own setting, but the frontend sends
them only when the frontend has trace context.

| | Frontend identity mark | Worker identity mark |
|---|---|---|
| Trace context on | `trace` from the client's `traceparent`, else the trace id the frontend generated; `xrid` when the client sent one | `trace` and `xrid` from the frontend, when the frontend sent them; otherwise `trace` is a trace id the worker generated, which matches no frontend span |
| Trace context off | `trace` only when the client sent a `traceparent`; `xrid` when the client sent one | `trace` and `xrid` from the frontend, when the frontend sent them; otherwise neither |

When the span already has a trace id (an inbound `traceparent`), its identity mark comes just
before its range. Otherwise the mark waits until the span is first exited, so that it can carry the
generated trace id, and comes just after the range starts.

Example identity mark and a range that carries its key:

```text
dynamo.request rid=6f1c2b0e-4a57-4c0c-9b3f-0d5e8a1b7c42 trace=4bf92f3577b34da6a3ce929d0e0e4736 xrid=slow-ttft-001
worker.engine.first_output:decode        (payload = rid_key of the same rid)
```

> [!NOTE]
> In the Nsight Systems GUI, range names do not show the request id. To find a request, search the
> NVTX rows for the identity mark `dynamo.request rid=<id>`, and read the key from a range's payload
> in its tooltip. `trace=` and `xrid=` appear only on the identity mark.

## What Gets Annotated

| Kind | Source | Request key |
|---|---|---|
| Rust ranges and markers | Hand-placed sites in the frontend, router, transport, worker ingress and egress, and the Python bridge | Yes |
| Mirrored spans | A `tracing` layer that copies request spans into NVTX ranges | Yes |
| Handler ranges | vLLM, SGLang, and TensorRT-LLM handler code, through `dynamo._core` | Yes |
| Python multimodal ranges | `dynamo.common.utils.nvtx_utils` decorators and context managers, in the `dynamo` domain | No |
| Identity marks | The mirror and handler ranges, as described above | Yes |

**Tracing mirror.** When `DYN_NVTX` is on, Dynamo mirrors every INFO-or-above span that belongs to
a request into an NVTX start/end range that ends when the span closes. A span belongs to a request
when it has its own `request_id` or `dynamo.request.id` field or inherits one from an ancestor span.
The stage is the span name, plus `:<phase>` when the span has a `phase` field. The mirror uses the
same filter as console logging, so it mirrors the spans that `DYN_LOG` enables:

- The default `DYN_LOG=info` mirrors every span in the stage tables below.
- `http-request`, `handle_payload`, `kv_router.route_request`, and `router.route_request` are always
  mirrored.
- A stricter setting such as `DYN_LOG=warn` drops the lifecycle spans and the
  `kv_router.select_worker` family from the mirror. The hand-placed Rust ranges, such as
  `route.select_worker`, do not depend on `DYN_LOG`.

The mirror does not change OpenTelemetry export. Any other INFO-level span under a request span is
also mirrored, so a report can contain stages not listed here, such as `completions` on the
`/v1/completions` path.

## Frontend Stages

Ranges are start/end ranges with explicit ids, so a range opened on one Tokio worker thread and
closed on another after an `.await` still renders as one bar. Stages marked with an asterisk appear
only when `DYN_LIFECYCLE_TRACE_ENABLED=1` is set on that process.

| Stage | Kind | Covers |
|---|---|---|
| `http-request` | Mirrored span | The whole HTTP request; carries the frontend identity mark |
| `request.lifecycle`\*, `request.preprocessing`\*, `response.streaming`\* | Mirrored span | Lifecycle, preprocessing, and response-streaming phases |
| `frontend.http.chat.handler` | Range | The `/v1/chat/completions` handler, until it returns the response or the stream |
| `frontend.http.chat.validate` | Range | Request normalization and field validation, including `engine_lookup` |
| `frontend.http.chat.engine_lookup` | Range | Resolving the model to an engine and its parsing options |
| `frontend.http.chat.generate` | Range | Preprocessing, routing, and the handoff to the worker, until the response stream opens. In disaggregated serving, it includes dispatching the prefill leg and handing off to decode. When the prefill worker returns its result after prefill, the range includes prefill. When it returns bootstrap information first, as SGLang does, Dynamo dispatches decode right away and prefill can still be running when the range ends. |
| `frontend.http.chat.sse_chunk` | Range | Converting one streamed chunk to a server-sent event (SSE) |
| `frontend.http.chat.aggregate` | Range | Folding the stream into one response on the non-streaming path, including waits on the worker |
| `frontend.http.completions.*` | Range | The same stages for `/v1/completions`, without `validate` |
| `preprocess.template` | Range | Applying the chat template |
| `preprocess.tokenize` | Range | Tokenizing the prompt |
| `kv_router.select_worker` | Mirrored span | KV-aware worker selection, including the child stages below |
| `kv_router.compute_block_hashes`, `kv_router.compute_seq_hashes` | Mirrored span | Prefix hashing inside selection |
| `kv_router.schedule` | Mirrored span | The scheduling decision, including time waiting in the scheduler queue |
| `route.select_worker`, `route.kv_match` | Range | Selecting a worker and scoring KV cache overlap, with KV-aware routing. They cover the same work as `kv_router.select_worker`. |
| `kv_router.route_request:<phase>` | Mirrored span | Dispatch to a worker through the end of that leg's response stream, with KV-aware routing. One per leg: `prefill` and `decode` in disaggregated serving, `aggregated` otherwise. |
| `router.route_request` | Mirrored span | The equivalent for the other router modes. It has no phase qualifier. |
| `transport.tcp.request`, `transport.nats.request`, `transport.direct.request` | Range | Sending one leg to the chosen worker over that transport, until its response stream is established |
| `transport.tcp.send` | Range | Writing the request to the worker |
| `transport.response.wait_backend` | Range | Waiting for the worker to acknowledge the response stream |
| `detokenize` | Range | Detokenizing one output token |

Two instantaneous markers mark the first output:

- `frontend.first_token` is emitted once per request, streaming or not, when the frontend sees the
  first output token. It is the TTFT point, and the join tool measures TTFT to it.
- `frontend.http.chat.first_chunk` is emitted on streaming chat requests only, on the first chunk
  that carries generated tokens. It skips annotation events and a role-only opening delta, which
  carry no generated token.

The `frontend.http.*` ranges and the `first_chunk` marker are newer than v1.7.0.

## Worker Stages

Stages marked with an asterisk appear only when `DYN_LIFECYCLE_TRACE_ENABLED=1` is set on both
the frontend and the worker, and only for workers registered through the Python bindings.

| Stage | Kind | Covers |
|---|---|---|
| `handle_payload` | Mirrored span | The worker-side request span; carries the worker identity mark |
| `worker.ingress.request` | Range | One request's whole lifetime in the worker |
| `worker.ingress.parse_request` | Range | Decoding the request off the wire |
| `worker.ingress.open_response_stream` | Range | Opening the response stream back to the frontend |
| `worker.ingress.generate` | Range | Dispatching the request into the engine. For a Python worker, this is the call that builds the response generator, not token generation. |
| `worker.admission_gate.wait` | Range | Time the request queued in the backend admission gate. Only when admission control is on, which an engine request limit (`DYN_BACKEND_ADMISSION_ENGINE_REQUEST_LIMIT` or `--engine-request-limit`) turns on. |
| `worker.admission`\*, `request.dispatch`\* | Mirrored span | Worker lifecycle phases |
| `worker.operation.<role>`\*, `response.streaming.<role>`\* | Mirrored span | Worker lifecycle phases. `<role>` is `prefill`, `decode`, or `encode`. An aggregated worker emits `worker.operation` and `response.streaming.worker`. |
| `pybridge.invoke_generator` | Range | Acquiring the GIL, building the Python request, and calling the handler's `generate`; ends before the generator is first advanced |
| `worker.handler.prepare:<role>` | Range | From handler entry to the engine generate call |
| `worker.engine.first_output:<role>` | Range | From the engine generate call to the engine's first output, or to handler exit if there is none |
| `pybridge.anext_call` | Range | The GIL-bound `__anext__` call, excluding its await |
| `pybridge.encode_response` | Range | Parsing and serializing one Python response for the wire, on the direct request-plane path. On the TensorRT-LLM push path, it runs inside the handler's `response_sender.send` call and ends before the response is queued. |
| `pybridge.decode_response` | Range | Converting one Python response into a typed Rust value, on the typed path |
| `worker.egress.chunk` | Range | Sending one response chunk, including `encode` and `publish` |
| `worker.egress.encode` | Range | Serializing the chunk |
| `worker.egress.publish` | Range | Writing the chunk to the frontend |

The handler ranges are emitted by the vLLM, SGLang, and TensorRT-LLM handlers; their `<role>` is
`prefill`, `decode`, or `aggregated`, and TensorRT-LLM encode workers use `encode`. The
`dynamo.mocker` worker emits `handle_payload` and the `worker.ingress.*` and `worker.egress.*`
stages, plus `worker.admission_gate.wait` when admission control is on.

The worker also emits two instantaneous markers:

- `worker.ingress.prologue_sent` marks the point the worker acknowledges the response stream to the
  frontend. It is emitted only when that send succeeds, so a request that progressed without it
  means the acknowledgement failed.
- `worker.egress.first_chunk` marks the first response chunk published back to the frontend. On a
  prefill worker, that chunk is the handoff to decode; SGLang sends it before its prefill finishes.

`pybridge.encode_response` is newer than v1.7.0, and on the TensorRT-LLM push path it is newer than
v1.8.0. On earlier builds, the time it covers falls in the gap before `worker.egress.chunk` and reads
as engine time.

## Python Ranges

The Python components use `mm:*` and `mm_*` names on the multimodal paths. They are emitted into
the NVTX domain `dynamo`, have no request key, and need the `nvtx` package. The request-scoped
handler ranges above are emitted by the Rust runtime into the default domain, like the other Rust
ranges. In the Nsight Systems GUI the two domains appear as separate NVTX rows. To capture only one
set, pass `--nvtx-domain-include=dynamo` (Python multimodal ranges) or
`--nvtx-domain-include=default` (every request-scoped range) to `nsys profile`. These options filter
events during collection, so `nsys stats` cannot apply them to an existing report.

For the SGLang worker ranges, see [SGLang Multimodal](../../developer-guide/knowledge-base/modular-components/backends/multimodal.mdx#profiling).
The vLLM ranges are not listed yet. They include `mm_frontend:*` in the frontend's vLLM processor
(for example `mm_frontend:preprocess_chat`, `mm_frontend:process_inputs`, and
`mm_frontend:routed_engine_generate`), `mm_backend:build_prompt` in the vLLM worker, and the shared
multimodal loaders under `mm:img:*`, `mm:audio:*`, `mm:nixl:*`, and `mm:local:*`.

Python and Rust ranges from one process land on the same timeline, together with the engine's and
libraries' own NVTX ranges in their own domains, such as TensorRT-LLM's, NIXL's `nixl::*` transfer
ranges, and CCCL's. Those carry no request key.

## Reading the Timeline

The bars are annotated Dynamo work. Everything else in a request's span falls in the gaps between
bars, and no gap is a clean reading of one component.

> [!WARNING]
> A gap is a mix of several costs. Attributing a whole gap to the engine, or to the worker,
> overstates it.
>
> - Between consecutive `worker.egress.chunk` ranges: the engine producing the next token, plus
>   polling the response stream, which includes the `pybridge.anext_call` bar and the
>   `pybridge.encode_response` or `pybridge.decode_response` bar.
> - Between consecutive `frontend.http.*.sse_chunk` ranges: worker time, the frontend receiving the
>   next response (including the `detokenize` bar), and, because an SSE range ends before the chunk
>   is yielded, time spent by the HTTP client and the network.
> - Inside `worker.engine.first_output`: everything the engine does before its first output,
>   including queueing in its scheduler and, on a decode worker, waiting for the KV transfer.

Range names are static, so concurrent requests produce overlapping ranges with the same name. To
follow one request, select its ranges by key: in the GUI, find its identity mark and compare
payloads; from the command line, use the join tool or the queries below.

## Query the nsys SQLite Export

The join tool,
[`nsys_request_timeline.py`](https://github.com/ai-dynamo/dynamo/blob/main/benchmarks/request_trace/nsys_request_timeline.py),
prints one request's timeline across reports, or a per-stage summary across all requests with
`--summary`; see
[Follow One Request into Nsight Systems](../../cli/operations/observability.mdx#follow-one-request-into-nsight-systems).
To query a report yourself, export it:

```bash
nsys export --type sqlite --output decode.sqlite decode.nsys-rep
```

What the queries rely on:

- **Table and columns.** Request events are in `NVTX_EVENTS`. The stage is in `text` and the request
  key is in `uint64Value`. Event types: `34` mark, `59` push/pop range, `60` start/end range.
- **Absolute time.** `unix_ns = TARGET_INFO_SESSION_START_TIME.utcEpochNs + NVTX_EVENTS.start`. Use
  this to compare reports from different processes or hosts. Cross-host comparison is only as good
  as the hosts' clock sync.
- **Process and thread.** `pid = (globalTid >> 24) & 0xFFFFFF` and `tid = globalTid & 0xFFFFFF`.
- **Open ranges.** A range that never ended in the capture has an `end` beyond
  `ANALYSIS_DETAILS.duration`. Treat its end as unknown.
- **Matching identity marks.** Use `instr(text, ...)` or exact equality, not `LIKE`: `LIKE` treats
  `_` as a wildcard and is case-insensitive.
- **Registered strings.** Ranges registered through `StringIds` have a NULL `text`; join
  `StringIds` on `textId` to read the name.

**Per-stage aggregation** across all requests in the report:

```bash
sqlite3 decode.sqlite "
  SELECT text AS stage, count(*) AS n, avg(\"end\" - start) / 1e6 AS avg_ms
  FROM NVTX_EVENTS
  WHERE eventType = 60 AND uint64Value IS NOT NULL
    AND \"end\" <= (SELECT duration FROM ANALYSIS_DETAILS)
  GROUP BY text;"
```

The `end` filter drops ranges that never closed.

`nsys stats --report nvtx_sum decode.nsys-rep` gives a similar per-stage table without SQL for a
capture that covers whole requests. In a time-window capture (`--delay`/`--duration`), requests in
flight at the window edges leave ranges open, and `nvtx_sum` counts each with an end far past the
capture, so the totals and averages for request-level stages such as `http-request` are
meaningless; on large captures it has failed with `integer overflow`. Use the query above or the
join tool's `--summary`, which skip open ranges. Either way, a window only measures requests that
started and finished inside it, so long requests are under-represented.

**Request id to key.** The identity mark maps a request id to its key. To start from a trace id or
`x-request-id` instead, match `trace=<id>` or `xrid=<id>` in the identity mark's text.

```bash
sqlite3 decode.sqlite "
  SELECT DISTINCT uint64Value FROM NVTX_EVENTS
  WHERE eventType = 34
    AND (text = 'dynamo.request rid=6f1c2b0e-4a57-4c0c-9b3f-0d5e8a1b7c42'
         OR instr(text, 'dynamo.request rid=6f1c2b0e-4a57-4c0c-9b3f-0d5e8a1b7c42 ') = 1);"
```

To skip the identity mark, compute the key from the request id with `rid_key` above.

**Every event for a key**, ordered by absolute start time:

```bash
sqlite3 decode.sqlite "
  SELECT (SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME) + start AS start_unix_ns,
         \"end\", eventType, (globalTid >> 24) & 16777215 AS pid, text
  FROM NVTX_EVENTS
  WHERE uint64Value = <key>
  ORDER BY start;"
```

## Profiling Overhead

Annotation is cheap when `DYN_NVTX` is unset and costs measurable CPU time when it is on:

| State | Cost per range |
|---|---|
| `DYN_NVTX` unset | One relaxed atomic load and a branch |
| `DYN_NVTX=1`, no profiler attached | Under 0.1 µs |
| `DYN_NVTX=1`, under `nsys --trace=nvtx` | About 0.5 µs in a single-threaded loop; about 1.3 µs measured in the frontend and worker at 4096 concurrent streams on mock workers |

Treat the figures as estimates on other hardware. The frontend emits about two ranges per streamed
token (`detokenize` and `sse_chunk`). The worker emits three per chunk (`worker.egress.chunk` and its
`encode` and `publish` parts), plus two `pybridge.*` ranges on a Python worker. At high token rates,
the profiler shows up in CPU time. Keep profiled runs out of measured benchmarks.

At high token rates, `nsys` also writes raw trace data to `/tmp` at several times the size of the
final report. In one run at 4096 concurrent streams, a full-length capture buffered about 25 GB in
2.5 minutes, while a 10-second window produced reports of 35 MB (frontend) and 85 MB (worker). If
that disk is slow or nearly full, write-back can stall the profiled processes for seconds. To bound
a capture, pass `--duration` or `--capture-range` to `nsys profile`, and keep `/tmp` on fast storage
with free space, for example a container started with `--tmpfs /tmp`.

> [!TIP]
> To capture a window, pass for example `--delay=45 --duration=10 --kill=none`. `--kill=none` leaves
> the process running when the window closes, but `nsys` itself exits then. If `nsys` is a
> container's main process, the container stops at the end of the window; start `nsys` from a shell
> that stays running instead.

## Operational Warnings

> [!WARNING]
> `nsys` reports and exports embed the profiled process's environment, which can include API keys,
> tokens, and other secrets. Treat `.nsys-rep` and `.sqlite` files like logs, and review them before
> sharing.

> [!WARNING]
> A child process forked without `exec` loses its NVTX events unless you pass
> `--trace-fork-before-exec=true` to `nsys profile`. If a worker spawns engine subprocesses by
> forking, launch it with that flag.

## Related

- [Follow One Request into Nsight Systems](../../cli/operations/observability.mdx#follow-one-request-into-nsight-systems) walks through capturing and joining one request.
- [Environment Variables](environment-variables.mdx) lists every other observability variable.
- [Request Trace Reference](request-traces.mdx) records per-request data for analysis that outlives a capture.
- [Forward Pass Metrics Traces](forward-pass-metrics-traces.mdx) times the engine's forward passes.
- [Profiling with Nsight Operator](../../kubernetes/operations/nsight-operator-profiling.mdx) covers capturing on Kubernetes.
