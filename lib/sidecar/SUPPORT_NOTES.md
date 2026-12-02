<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Sidecar support notes

> [!NOTE]
> Sidecar integration is under active development. These notes can become out of date when Dynamo or a native engine changes.

Check the versions in your deployment.

## vLLM

The standard generation path requires one completion per request (`n=1`). It accepts image, video, and audio input. It does not accept prompt embeddings or per-request `mm_processor_kwargs`. The sidecar provides basic structured output. It supports fewer constraint controls than the in-process backend.

Runtime weight updates require the engine to report support for weight updates. Sleep and wake controls require engine support for sleep mode. Configure speculative decoding in the native engine. Test each model, algorithm, routing, disaggregation, and telemetry combination separately.

If an output stream closes early without an error, the sidecar treats the closure as a protocol error. Request migration does not retry this error. See the [shared operational limits](#operational-limits) for migration rules, observability, planning, cache offloading, and shutdown behavior.

### Native generation and realtime ASR

Start vLLM with the model you want to serve. Both `dynamo-vllm-sidecar` and
`python -m dynamo.vllm.sidecar` use the same flags for endpoint selection,
namespace, component, and Dynamo discovery. Select the mode with
`--endpoint-types` or `DYN_ENDPOINT_TYPES`. When the engine advertises one ID,
either sidecar mode can start without repeating it.

| Operator or client choice | Native generation | Realtime transcription |
| --- | --- | --- |
| Sidecar mode and upstream address | Defaults to `--endpoint-types chat,completions`. Set `--grpc-endpoint` or `DYN_SIDECAR_GRPC_ENDPOINT`. Native RL operations can also use an HTTP URL. | Set `--endpoint-types realtime` and the vLLM HTTP base URL via `--vllm-http-endpoint` or `VLLM_HTTP_ENDPOINT`. |
| Model published to Dynamo | gRPC model metadata identifies the model, preferred served name, and aliases. | The worker registers one ID from `GET /v1/models`. It selects the sole distinct ID automatically. With several IDs, even aliases of one checkpoint, pass `--model <id>`. An empty catalog or unknown selection fails startup. |
| Client requests | A chat or completions request names the served model in its `model` field. | In a transcription session, set `session.audio.input.transcription.model` to the registered ID. The sidecar forwards it to vLLM over the upstream WebSocket. |
| Routing and controls | Supports aggregated and disaggregated generation, KV routing, and engine-dependent controls. | Serves one manually committed utterance per connection on an aggregated worker. The sidecar rejects mixed native/realtime endpoint types, disaggregation, encoder routing, and RL. |
| Upstream health | Waits for gRPC services to report ready within a configurable startup deadline and watches their health after registration. | Checks the HTTP catalog and WebSocket greeting at startup. A later upstream outage can leave the worker registered. |

**Follow-ups for a consistent CLI and readiness contract**

- Group CLI help by mode and diagnose explicit options that have no effect, such as gRPC connection tuning on a realtime worker. Keep the explicit endpoint type selector because an HTTP URL can also be present on a native worker.
- Give both modes the same startup retry and deadline controls. Define when loss of the realtime upstream should withdraw its worker from discovery and when recovery makes it ready again.
- To publish aliases or select a protocol for future realtime models automatically, use explicit model metadata for preferred names, aliases, and supported capabilities. A list of model IDs alone cannot establish those relationships.

### Streaming transcription

The experimental `--endpoint-types realtime` worker serves transcription
sessions with one manually committed utterance per WebSocket connection. Start
a vLLM transcription server, register the sidecar
with the same discovery settings as your Dynamo frontend, and stream a clip
through the frontend using the existing transcription client.

```bash
# Engine (vLLM audio dependencies required)
vllm serve Qwen/Qwen3-ASR-0.6B --port 8001 \
  --hf-overrides '{"architectures":["Qwen3ASRRealtimeGeneration"]}'

# Sidecar
dynamo-vllm-sidecar --endpoint-types realtime \
  --vllm-http-endpoint http://127.0.0.1:8001

# Client (Dynamo frontend on port 8000)
python examples/backends/vllm/launch/realtime_audio_client.py \
  --session-type transcription --model Qwen/Qwen3-ASR-0.6B --input-audio speech.wav
```

The worker requires the vLLM HTTP base URL (`--vllm-http-endpoint` or
`VLLM_HTTP_ENDPOINT`) and opens `/v1/realtime` on that server. Clients select
a `transcription` session and send up to 60 seconds of mono 24 kHz PCM16 audio. The
worker resamples to 16 kHz and starts vLLM generation on the first audio append.
Commit once to receive the final transcript, then open a new connection for the
next utterance. vLLM detects the language. This mode accepts the example client's
default English hint but cannot enforce a language or transcription prompt.

The first audio append starts the capture timeout. After the worker acknowledges
a commit, it sends either a completed transcript or a transcription failure with the same `item_id`.
A duplicate commit receives its own error and the accepted utterance continues.
Open a new session to retry a failed utterance.

## SGLang

The standard gRPC generation path requires one completion per request (`n=1`). It accepts image, video, and audio input as `http://`, `https://`, or `data:` URLs. The sidecar does not accept per-request `mm_processor_kwargs` or separate encoder handoffs. The sidecar provides basic structured output. It supports fewer constraint controls than the in-process backend.

Multimodal disaggregated serving is untested. Media-aware KV routing on wide-token SGLang builds is not supported. See the [multimodal compatibility limits](../../docs/fern/pages/developer-guide/knowledge-base/modular-components/backends/sglang/multimodal.md#wide-token-sglang-builds).

SGLang's Rust server downloads HTTP and HTTPS media URLs from any host. This includes `127.0.0.1` and SGLang's own HTTP API. The Rust server does not support `--allowed-media-domains` (v0.5.23 ignores it; later builds refuse to start with it), so limit the engine's network access instead, for example with a Kubernetes NetworkPolicy.

SGLang's Rust server does not support LoRA adapters.

Configure HiCache and speculative decoding in the native engine. The sidecar reports HiCache capacity for configurations that it recognizes. It also handles EAGLE-family routing metadata and draft-token reserves; the reserves need [sgl-project/sglang#45859](https://github.com/sgl-project/sglang/pull/45859), and without it an EAGLE engine gets no token budget. Test each model, algorithm, routing, disaggregation, and telemetry combination separately.

Request migration can retry a stream that closes early without an error. See the [shared operational limits](#operational-limits) for migration rules, observability, planning, cache offloading, and shutdown behavior.

## TensorRT-LLM

The standard generation path requires one completion per request (`n=1`). It accepts images and video when the engine reports support for them. It does not accept separate encoder handoffs or audio. The sidecar provides basic structured output. It supports fewer constraint controls than the in-process backend. The sidecar returns output logprobs (token log probabilities). It does not return prompt logprobs.

The sidecar publishes routing-load snapshots. These are not the per-iteration Forward Pass Metrics (FPM) that load-based planning needs. Request migration does not retry an output stream that closes early without an error. It also does not retry KV-session or KV-transfer failures.

Configure speculative decoding in the native engine. The sidecar passes generation output and native handoff data. Test each model, algorithm, routing, disaggregation, and telemetry combination separately.

The aggregated launcher does not accept custom configuration files. Add `guided_decoding_backend: xgrammar` to your engine configuration. Then start the native engine directly.

See the [shared operational limits](#operational-limits) for migration rules, observability, planning, cache offloading, and shutdown behavior.

## Operational limits

Dynamo provides runtime metrics, logs, and request spans. Collect native engine metrics separately. The sidecars do not provide full tracing inside the engine. They do not provide full support for existing dashboards.

The sidecars do not have a supported workflow for service-level agreement (SLA) autoscaling. The planner can discover workers in Kubernetes. The sidecars do not publish or forward per-iteration Forward Pass Metrics (FPM). The default load-based planner needs these metrics to make scaling decisions. Predictive scaling uses a separate code path. That path does not provide a supported autoscaling workflow for sidecars. See [Planner Limitations](../../docs/fern/pages/developer-guide/knowledge-base/modular-components/planner/overview.md#current-limitations).

GPU Memory Service (GMS), checkpoint/restore, and shadow-engine failover require separate integration. A Dynamo engine container or upstream engine settings can provide components for these integrations. Each backend and deployment mode needs its own setup and tests. These requirements do not mean that every combination works.

The Kubernetes operator rejects sidecar mode with GMS, enabled checkpointing, or shadow-engine failover. This restriction applies to all engine images. Changing the engine image alone does not enable these operator-managed features. See the [sidecar deployment contract](../../docs/fern/pages/reference/kubernetes-api/dynamo-component-deployment.mdx#dynamo-sidecar-mode).

To enable request migration, set `--migration-limit` to a value greater than `0`. Request migration is off by default. Eligible requests can retry connection failures, timeouts, and some interrupted streams. Retries continue from the tokens already sent to the client. Request migration excludes structured-output requests and requests pinned to a worker. Some engine errors cannot trigger request migration. See each engine's notes for the error restrictions. Request migration and shadow-engine failover are separate features.

During shutdown, the shared worker removes its registration. It then waits and releases its resources. Sidecars do not report when all engine work has stopped. The prefill worker therefore waits for a limited time. This wait does not prove that engine KV transfers are complete.

Configure cache offloading in the native engine. Install any required plugin in the engine container. Running the sidecar in a separate process does not prevent caching inside the engine. Test offload-aware routing, storage tiers, and prefill/decode transfer combinations separately. A prefix-cache hit or KV event alone does not prove that these combinations work. Support for a feature does not mean that all model and feature combinations are verified.
