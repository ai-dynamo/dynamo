<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Bench Entrypoints

`multiturn_bench` simulates concurrent multi-turn conversations against an
OpenAI-compatible chat endpoint and reports per-turn TTFT and total latency
statistics. It can optionally enable **speculative prefill** — a technique that
pre-warms the KV cache with the predicted next-turn prefix after each assistant
response, cutting TTFT on subsequent turns.

`offline_replay_bench` runs the Rust-native replay loop directly for profiling
and throughput measurements without going through the Python wrapper. It uses
the mocker's internal polynomial perf model so the results stay focused on
replay overhead instead of external timing backends.

Build each entrypoint with `--no-default-features` and its matching feature:

| Entrypoint | Feature |
|---|---|
| `claude_trace_export` | `claude-trace-export` |
| `codex_trace_export` | `codex-trace-export` |
| `request_trace_to_mooncake` | `request-trace-to-mooncake` |
| `request_trace_to_satf` | `satf` |
| `shadow_consumer` | `shadow-consumer` |
| `multiturn_bench` | `multiturn` |
| `offline_replay_bench` | `offline-replay` |
| `mooncake_bench` | `mooncake` |
| `active_sequences_bench` | `active-sequences` |
| `approximate_lru_bench` | `approximate-lru` |
| `dc_ckf_consumer_bench` | `dc-ckf-consumer` |
| `dc_ckf_relay_bench` | `dc-ckf-relay` |
| `selection_replay_bench` | `selection-replay` |

The CKF consumer feature contains only the endpoint-scoped consumer and its
dependency-light protocol metadata. The Relay feature additionally owns its
Mooncake replay generation dependencies, without enabling mocker's optional
TMQ/ZeroMQ services.

## Quick start

```bash
# Smoke test (1 user, 1 turn, ~50 tokens)
cargo bench --package dynamo-bench --bench multiturn_bench \
  --no-default-features --features multiturn -- --ping
```

## Speculative prefill demo

Speculative prefill works best with multi-turn workloads where the conversation
grows incrementally (e.g. reasoning models in agentic loops). After each
assistant turn the frontend constructs the next-turn prompt prefix and sends a
`max_tokens=1` request to warm the KV cache, so the real follow-up hits a warm
cache and gets a much lower TTFT.

### 1. Launch the backend and frontend

```bash
# Terminal 1 — backend (vLLM example, any supported backend works)
python -m dynamo.vllm \
  --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B

# Terminal 2 — frontend with KV router
python -m dynamo.frontend \
  --router-mode kv \
  --http-port 8000
```

### 2. Run baseline (no speculative prefill)

```bash
cargo bench --package dynamo-bench --bench multiturn_bench \
  --no-default-features --features multiturn -- \
  --url http://localhost:8000 \
  --num-users 10 \
  --num-turns 5 \
  --num-user-tokens 128 \
  --max-completion-tokens 256 \
  --mean-delay-ms 5000 \
  --output baseline.json \
  --verbose
```

### 3. Run with speculative prefill

```bash
cargo bench --package dynamo-bench --bench multiturn_bench \
  --no-default-features --features multiturn -- \
  --url http://localhost:8000 \
  --num-users 10 \
  --num-turns 5 \
  --num-user-tokens 128 \
  --max-completion-tokens 256 \
  --mean-delay-ms 5000 \
  --speculative-prefill \
  --output specprefill.json \
  --verbose
```

Compare the per-turn TTFT columns: turns 2+ should show a significant TTFT
reduction (up to ~3x) because the KV cache is already warm when the real
request arrives.

## CLI reference

| Flag | Default | Description |
|------|---------|-------------|
| `--url` | `http://localhost:8000` | Frontend HTTP endpoint |
| `--model` | auto-detected | Model name (queries `/v1/models` if omitted) |
| `--num-users` | `10` | Concurrent simulated users |
| `--num-turns` | `5` | Conversation turns per user |
| `--num-user-tokens` | `128` | Approximate user-prompt token count per turn |
| `--max-completion-tokens` | `1000` | Output sequence length cap |
| `--ignore-eos` | `true` | Force generation to max tokens |
| `--mean-delay-ms` | `5000` | Mean inter-turn delay (exponential distribution) |
| `--speculative-prefill` | `false` | Enable speculative prefill via `nvext.agent_hints` |
| `--output <path>` | none | Write results to JSON file |
| `--verbose` / `-v` | `false` | Print per-turn logging |
| `--seed` | `42` | Random seed |
| `--ping` | `false` | Smoke-test mode (1 user, 1 turn, ~50 tokens, no delay) |

## How speculative prefill works

1. The client sends `{"nvext": {"agent_hints": {"speculative_prefill": true}}}` in each request.
2. As the assistant response streams back, the frontend accumulates the full response text.
3. Once `finish_reason` is set, a background task constructs the next-turn prompt (conversation history + assistant response, thinking content stripped) and sends a `max_tokens=1` prefill-only request through the pipeline.
4. The KV router routes the speculative request to the same worker, warming its cache.
5. When the real next-turn request arrives, the KV router sees high cache overlap on that worker and routes there, yielding a much lower TTFT.

See also: [Agent Hints documentation](../../docs/fern/pages/developer-guide/additional-resources/nvidia-request-extensions-nvext.md#agent-hints)

## Offline replay

```bash
cargo bench --package dynamo-bench --bench offline_replay_bench \
  --no-default-features --features offline-replay -- \
  /path/to/mooncake_trace.jsonl \
  --engine-type sglang \
  --num-workers 4 \
  --router-mode kv-router \
  --arrival-speedup-ratio 4 \
  --trace-block-size 512 \
  --block-size 64
```

`--engine-type` accepts `vllm`, `sglang`, or `trtllm` and defaults to `vllm`.
Use `--speedup-ratio` and `--decode-speedup-ratio` if you want a simple scaling
knob while keeping the same internal polynomial model.

Use `--serving-mode disagg` to replay separate prefill and decode pools:

```bash
cargo bench --package dynamo-bench --bench offline_replay_bench \
  --no-default-features --features offline-replay -- \
  /path/to/mooncake_trace.jsonl \
  --serving-mode disagg \
  --num-prefill-workers 2 \
  --num-decode-workers 4 \
  --kv-transfer-bandwidth 64 \
  --kv-bytes-per-token 131072
```

## Shadow tap consumer

A shadow tap mirrors the live request stream of a frontend, and optionally the
responses, to event-plane topics. A shadow deployment reads those topics to
serve production traffic on separate workers, where a wrong or slow result
costs users nothing. The tap is configured by the file that
`DYN_SHADOW_TAP_CONFIG` names; see [`shadow/taps.yaml`](shadow/taps.yaml) for
the format and the `dynamo-shadow` crate in `lib/frontend/shadow/` for the tap itself.

`shadow_consumer` stands in for a shadow deployment. It reads one topic and
keeps running totals: records, prompt tokens, and for a `request_response` tap
output tokens and outcomes. It also counts the records the tap dropped
(`tap_gaps`) and the records the event plane lost (`transport_gaps`).

```bash
cargo run -p dynamo-bench --no-default-features --features shadow-consumer \
  --bin shadow_consumer -- --topic kv-history-tracker
```

It reads the same `DYN_DISCOVERY_BACKEND`, `DYN_FILE_KV`, and
`DYN_EVENT_PLANE` settings as the frontend, and must run with the same values.

[`shadow/demo.sh`](shadow/demo.sh) runs the whole loop on one machine with no
etcd and no NATS: a frontend with both example taps, two mocker workers, AIPerf
load, and one consumer per tap. It then prints the frontend token metrics next
to the consumer totals so the two can be compared.

## KV router / sharded indexer benchmarks

See [kv_router/INDEXER_BENCH.md](kv_router/INDEXER_BENCH.md) for trace
acquisition, benchmark commands, and results for the `mooncake_bench` suite:
`concurrent-radix-tree-compressed` and `nested-map`.
