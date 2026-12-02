<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Sidecar support notes

> [!NOTE]
> Sidecar integration is under active development. These notes can become out of date when Dynamo or a native engine changes.

Check the versions in your deployment.

## vLLM

### Experimental Text Decisions

Set `DYN_VLLM_ENABLE_DECISIONS=true` (or pass `--enable-decisions` to `dynamo-vllm-sidecar`) to opt in to causal scoring for OpenAI `POST /v1/decisions` and Jev `POST /v1/systemone`. Separately enable both frontend routes with `--enable-decisions` or `DYN_ENABLE_DECISIONS=true`. The sidecar uses native `Inference.GenerateStream` with explicit candidate token IDs; it does not proxy the engine's HTTP decision endpoints or require a new Decisions RPC. The public [decision API contracts](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/use-cases/decision-model/apis.md) remain unchanged.

The initial profile requires vLLM `0.34.0`, native protocol `0.6` or later, `--max-num-seqs 1`, DP=1, aggregated serving, no LoRA, no engine reasoning parser, and `--logprobs-mode raw_logprobs`. Reported version, parallelism, concurrency and parser settings are checked before registration. A startup scoring probe must return complete finite candidate scores and measured cache-read usage before the decision capability is published. The probe does not replace model-specific numerical or SDK qualification. Ordinary workers do not advertise decisions by default.

Use the standard causal generation runner and scheduler, without speculative decoding or KV/encoder transfer configuration. Native discovery does not expose all resolved settings checked by the in-process Python decision profile, including model implementation, logprob mode and scheduler class. These remain operator configuration requirements, not automatically verified facts. Extending discovery and completing live qualification are required before treating the sidecar profile as equivalent to the in-process qualified profile.

With matching native-engine and Dynamo builds, the existing launcher accepts:

```bash
DYN_ENABLE_DECISIONS=true DYN_VLLM_ENABLE_DECISIONS=true MAX_CONCURRENT_SEQS=1 \
  bash lib/sidecar/vllm/launch/agg.sh --logprobs-mode raw_logprobs
```

This profile supports text-only causal models and the frontend's existing vLLM limit of 26 candidates. Each question performs one internal generation step, counted in output usage. Cache salts stay request-local. Native decision heads, multimodal decisions, disaggregation, and relaxed scheduling are outside this profile. CPU protocol and lifecycle tests do not establish live GPU parity or physical cancellation settlement; qualify the exact engine, checkpoint, tokenizer and template before production use.

### Standard Generation

The standard generation path requires one completion per request (`n=1`). It accepts image, video, and audio input. It does not accept prompt embeddings or per-request `mm_processor_kwargs`. The sidecar provides basic structured output. It supports fewer constraint controls than the in-process backend.

Runtime weight updates require the engine to report support for weight updates. Sleep and wake controls require engine support for sleep mode. Configure speculative decoding in the native engine. Test each model, algorithm, routing, disaggregation, and telemetry combination separately.

If an output stream closes early without an error, the sidecar treats the closure as a protocol error. Request migration does not retry this error. See the [shared operational limits](#operational-limits) for migration rules, observability, planning, cache offloading, and shutdown behavior.

## SGLang

### Experimental Text Decisions

Set `DYN_SGLANG_ENABLE_DECISIONS=true` (or pass `--enable-decisions` to `dynamo-sglang-sidecar`) to opt in to causal scoring for OpenAI `POST /v1/decisions` and Jev `POST /v1/systemone`. Separately enable both frontend routes with `--enable-decisions` or `DYN_ENABLE_DECISIONS=true`. Decision scoring uses the Rust server's native `sglang.api.v1.SglangService.Generate` RPC with `token_ids_logprob` and `max_new_tokens=0`. It does not proxy native Decisions HTTP routes or add SGLang-native public request and response schemas. The public [decision API contracts](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/use-cases/decision-model/apis.md) remain unchanged.

The initial profile requires SGLang `0.5.23`, `SGLANG_RUST_SERVER=1`, incremental streaming, `--max-running-requests 1`, `--disable-overlap-schedule`, DP=1, aggregated serving, no speculative decoding or engine reasoning parser, and no automatic truncation. The sidecar checks the reported runtime profile and requires a successful native scoring probe before advertising the capability. Native gRPC metadata does not report the overlap-scheduling setting; the operator must supply the required launch flag. A startup probe is not numerical or model-quality qualification.

Keep pipeline parallelism at one and disable text diffusion and priority preemption. These settings are also absent from native discovery and remain operator requirements. Extending discovery and completing live qualification are required before treating the sidecar profile as equivalent to the in-process qualified profile.

With matching native-engine and Dynamo builds, the existing launcher accepts:

```bash
DYN_ENABLE_DECISIONS=true DYN_SGLANG_ENABLE_DECISIONS=true MAX_CONCURRENT_SEQS=1 \
  bash lib/sidecar/sglang/launch/agg.sh --disable-overlap-schedule
```

Text-only causal scoring preserves candidate IDs, request-local cache salts, zero generated tokens, terminal requested-token logprobs and measured cache-read usage. The frontend's existing tokenizer and candidate limits still apply. Unknown native scoring controls are rejected rather than silently dropped. Ordinary native generation keeps its existing HTTP-forwarding behavior and endpoint availability requirements. Native decision heads, multimodal decisions, disaggregation, and relaxed scheduling are outside this profile. CPU protocol and lifecycle tests do not establish live GPU parity or physical cancellation settlement; qualify the exact engine, checkpoint, tokenizer and template before production use.

### Standard Generation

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
