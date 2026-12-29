<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Sidecar support notes

> [!NOTE]
> Sidecar integration is under active development. These notes can become out of date when Dynamo or a native engine changes.

Check the versions in your deployment.

## Message size

The default limit is 64 MiB per serialized engine request or response, including each streamed message and Triton HTTP bodies. Set `DYN_MAX_REQUEST_SIZE_MB` on the frontend and workers to change the shared HTTP, TCP and sidecar limit. To override only the sidecar, set `DYN_SIDECAR_GRPC_MAX_MESSAGE_SIZE_BYTES` or pass `--grpc-max-message-size-bytes`. The flag takes precedence. Engine server limits and `DYN_MM_MAX_DATA_URL_MB` apply independently.

See the [vLLM](vllm/deploy/agg_multimodal.yaml) and [SGLang](sglang/deploy/agg_multimodal.yaml) examples for matching 128 MiB limits on the frontend, sidecar and engine.

With the frontend on localhost port 8000, run [the image example](../../examples/common/large_multimodal_request.py) from the repository root. Six inline images total about 74 MiB. Each URL stays below 16 MiB.

```bash
uv run examples/common/large_multimodal_request.py
```

## vLLM

The standard generation path requires one completion per request (`n=1`). It accepts image, video, and audio input. It does not accept prompt embeddings or per-request `mm_processor_kwargs`. The sidecar provides basic structured output. It supports fewer constraint controls than the in-process backend.

The sidecar forwards the router's KV hint to aggregated and prefill requests. The vLLM gRPC API carries each hint action's payload as a `google.protobuf.Struct`, whose numbers are doubles. A 64-bit block hash in `kv.fetch` is an example of an integer above 2^53. If a payload holds such an integer, the sidecar drops that action with a warning. The request runs without the action.

Runtime weight updates require the engine to report support for weight updates. Sleep and wake controls require engine support for sleep mode. Configure speculative decoding in the native engine. Test each model, algorithm, routing, disaggregation, and telemetry combination separately.

If an output stream closes early without an error, the sidecar treats the closure as a protocol error. Request migration does not retry this error. See the [shared operational limits](#operational-limits) for migration rules, observability, planning, cache offloading, and shutdown behavior.

The sidecar follows vLLM's `readiness` gRPC health service, which reports whether vLLM takes new requests. vLLM 0.34.0 withdraws `readiness` while it is paused, asleep, or prepared for a checkpoint, and until a weight update finishes successfully, so a failed weight update keeps the worker out of routing until vLLM reports ready again. With fault tolerance on, vLLM's Rust front end also withdraws it while the engine is not `healthy` (vllm-project/vllm#69913, not in a vLLM release yet), so a faulted rank leaves routing until its recovery ends. While `readiness` reports NOT_SERVING, or the sidecar cannot read it after start (the service is gone, or its watch alone ended or failed; the sidecar reopens the watch every `--grpc-retry-interval-secs`), the sidecar removes its endpoint from discovery, keeps running, and finishes the requests it already accepted. When `readiness` reports SERVING again, the sidecar registers the endpoint again. Discovery follows `readiness` after a short delay, not at once: each change waits for any pause, sleep, resume, wake or discovery change in progress and makes one discovery call, and a call that fails or whose outcome is unknown is made again every second, so a request can still reach the worker just after `readiness` turns NOT_SERVING. What the sidecar guarantees is narrower: apart from the registration at start, it starts registering the endpoint only right after it reads that the latest `readiness` it has received is SERVING. At start, the sidecar registers the endpoint before it follows `readiness`, and removes it right after if `readiness` reports NOT_SERVING then. A pause or sleep through `/engine/control` keeps the endpoint out until its resume or wake, whatever `readiness` reports; if removing the endpoint before a pause or sleep fails, that control answers with an error and does not run, and can be retried. On a file-based discovery store, after a failed registration, such a retry can keep failing until `readiness` reports SERVING again or a resume or wake registers the endpoint. A resume or wake first waits for any pause, sleep, resume, wake or discovery change already in progress. It answers after vLLM's call and at most one discovery change of its own. If the latest `readiness` the sidecar has received at that point is SERVING, the endpoint is in discovery before the answer; otherwise it returns when `readiness` reports SERVING. A resume or wake whose vLLM call fails, or leaves vLLM asleep, keeps the endpoint out until a later resume or wake succeeds. Either way the frontend sees the change a moment later, so a request sent right after the answer can still get 503. If that registration fails, the resume or wake answers with an error; the sidecar retries at once and then every second while it follows `readiness`, and retrying the control also works. The model card stays registered, so while every worker of a model is withdrawn, the frontend still lists the model and answers its requests with 503 under round-robin and KV routing. At start, the sidecar retries a failed `readiness` check every `--grpc-retry-interval-secs` (1 s by default). Start fails only if the check still fails at the startup deadline (`--grpc-startup-deadline-secs`, 1800 s by default). A vLLM older than 0.34.0 has no `readiness` service; the sidecar then follows nothing and stays registered until engine loss or shutdown, as before. The standalone vLLM mocker server (`dynamo-vllm-mocker-server`) does not report `readiness` either. If vLLM's overall health (`""`) reports NOT_SERVING, which a fault-tolerance fault does not cause, or its watch ends or fails (for example when the connection to vLLM drops), the sidecar treats the engine as lost: it withdraws, drains, and exits with code 1.

## SGLang

The standard gRPC generation path requires one completion per request (`n=1`). It accepts image, video, and audio input as `http://`, `https://`, or `data:` URLs. The sidecar rejects per-request `mm_processor_kwargs` on media inputs. Per-request `media_io_kwargs` accept only video sampling: `fps`, `num_frames`, `min_frames`, `max_frames`, and `max_tokens_per_frame`. The sidecar sends them with each video to SGLang, which checks the values. SGLang 1.0.0 applies video sampling, and v0.5.23 ignores it. SGLang applies the frame sampling when its Rust server processes the model's video itself, as for Qwen3-VL, and refuses `max_tokens_per_frame` there with a 400. Models that use SGLang's Python multimodal processor ignore these fields. The sidecar provides basic structured output. It supports fewer constraint controls than the in-process backend.

Dynamo can select a standalone SGLang encoder (E) for an aggregated language worker (PD). Split prefill and decode workers with an external encoder are not supported: the sidecar refuses `--route-to-encoder` on a prefill or decode worker, and the launcher refuses `--split-pd`.

The encoder is SGLang's unmodified HTTP encoder (`--encoder-only`). Run one Dynamo sidecar per encoder with `--disaggregation-mode encode`. In that mode the sidecar speaks no gRPC, and `--grpc-endpoint host:port` names the encoder's HTTP listener. The encoder reports no metadata, so `--encoder-model-path` names the model to register. Use the language worker's model path. Set `--encoder-served-model-name` when the language worker has a served model name, and `--encoder-tokenizer-path` when the tokenizer is stored elsewhere. Set `--encoder-advertise-endpoint host:port` when the language worker reaches the encoder at a different address than the sidecar does.

Start the language worker as SGLang's Rust server with `SGLANG_ENABLE_EXTERNAL_ENCODER_HANDOFF=1`, `--language-only` and `--encoder-transfer-backend zmq_to_scheduler`. Start its sidecar with `--route-to-encoder`. This needs an SGLang build that includes sgl-project/sglang#51754, which SGLang 1.0.0 does not. SGLang requires PP=1 and one DP rank in this mode. The [E/PD launcher](sglang/launch/disagg_multimodal_e_pd.sh) starts all of these. Set `--tp-size N` for tensor parallelism. Each role takes a separate GPU group by default. Use `--single-gpu` to put E and PD on one GPU.

At startup, when every engine listener's native HTTP port is ready, the sidecar reads each listener's `/server_info`. With `--route-to-encoder`, it refuses to start unless the engine reports `language_only: true`. The check does not detect an SGLang build without sgl-project/sglang#51754. Without `--route-to-encoder`, it refuses to start when any listener reports `language_only: true`, which `--language-only` sets whether or not `--encoder-urls` is given: SGLang's own encoder disaggregation (E/PD with `--encoder-urls`) is not supported. SGLang's Rust server, through v1.0.0, encodes images itself in that mode and never calls the encoder ([sgl-project/sglang#48705](https://github.com/sgl-project/sglang/issues/48705)). If `/server_info` cannot be read within five seconds or the remaining startup deadline, whichever is shorter, the sidecar logs a warning and starts. If a listener has no HTTP port or its HTTP port does not become ready, the sidecar uses gRPC generation without this check. For SGLang's own encoder disaggregation, use the in-process `dynamo.sglang` E/PD workers.

For a request with media, EncoderRouter picks one encoder round-robin and sends it all of the request's media. The encoder sidecar sends the encoder one native `/encode` request per modality, in the order image, video, audio, under a `rid` of that encode's own: the Dynamo request ID plus a random suffix. It returns a descriptor that names the encoder, that `rid` and the item count of each modality. The language sidecar forwards the descriptor to SGLang as `encoder_handoff`, with that `rid` and the original token IDs. SGLang registers its receive address with that encoder, and the embeddings and their layout travel from E to PD over ZMQ (`zmq_to_scheduler`). No other transfer backend is supported.

`/encode` answers only after the embeddings reach the language worker, so the encoder sidecar leaves it open and waits 200 ms for an early failure. Every media request spends those 200 ms before language generation starts. Within them, an unreachable encoder fails the request as unavailable, and a request that the encoder refuses fails it as an invalid request. A failure that arrives later, such as media that the encoder cannot download, is only logged by the encoder sidecar: the client gets the language worker's error for the missing embeddings, not the encoder's. A `--route-to-encoder` language worker cannot encode media itself, so an encode failure or a missing encoder ends the request before language generation. When the language worker fails or cancels a request before it generates a token, the frontend releases the encode at the encoder sidecar that ran it, which drops that request's open `/encode` calls. SGLang's encoder has no cancel request, so closing `/encode` does not necessarily stop the encode, and the encoder drops an embedding that no language worker takes after its own timeout (`SGLANG_ENCODER_SEND_TIMEOUT`).

Text requests bypass E. Chat accepts `image_url`, `video_url`, `audio_url` and inline `input_audio`. Native `/generate` accepts a URL string or flat list for each of `image_data`, `video_data` and `audio_data`. The original `input_ids` determine their order. With an encoder, the frontend checks each of these URLs against its media URL policy (`DYN_MM_ALLOW_REMOTE_URLS`, `DYN_MM_ALLOW_INTERNAL`) and each `data:` URL against `DYN_MM_MAX_DATA_URL_MB`, and refuses `images_config`, `video_config`, `mm_processor_kwargs` and `modalities`, which the encoder is not given, and `mm_hashes`, which SGLang ignores beside an encoder handoff. The encoder sidecar refuses a media request with `media_io_kwargs`: the encoder takes no video sampling. The native encoder and the loaded model decide which modalities work. Dynamo does not check them before the encoder does. The encoder process downloads the media URLs itself, so limit its network access like the Rust server's.

The encoder keys its work by the encode's `rid`, and SGLang runs the generation under the same `rid`. The encoder delivers an encode's embeddings once, so a retry of a media request encodes the media again, under a new `rid`: the retry shares neither encoder state nor its SGLang `rid` with the attempt it replaces. Request migration of media requests is untested.

The encoder sidecar polls the encoder's `/health` every 5 seconds and waits 35 seconds for each answer: on an idle encoder `/health` runs a test encode, which SGLang gives 30 seconds. The sidecar stops serving when the encoder cannot be reached or three polls in a row fail. `/health` waits behind the encodes that are running the model, so a poll that gets no answer is not counted when an encode has finished since the previous poll. An encoder that is stuck finishes none, and is lost after three such polls. EncoderRouter selects replicas round-robin within one encoder worker set.

Chat also requires a compatible frontend tokenizer and chat template. For `moonshotai/Kimi-VL-A3B-Instruct`, the pinned Dynamo Rust tokenizer does not recognize the checkpoint's `kimi_vl` tiktoken configuration. Set `DYN_CHAT_PROCESSOR=sglang`, `DYN_ENDPOINT_TYPES=chat` and `DYN_TRUST_REMOTE_CODE=true` to use the checkpoint tokenizer with the SGLang chat processor in a frontend environment with SGLang installed. Native `/generate` accepts pretokenized input when enabled with `DYN_SGLANG_ENABLE_GENERATE=1`.

Media-aware KV routing on wide-token SGLang builds is not supported. See the [multimodal compatibility limits](https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/sg-lang/sglang-multimodal#wide-token-sglang-builds).

SGLang's Rust server downloads HTTP and HTTPS media URLs from any host. This includes `127.0.0.1` and SGLang's own HTTP API. The Rust server does not support `--allowed-media-domains` (v0.5.23 ignores it; later builds refuse to start with it), so limit the engine's network access instead, for example with a Kubernetes NetworkPolicy.

In SGLang 1.0.0, the Rust server falls back to SGLang's Python multimodal processor when the Rust pipeline cannot apply an image setting. Any `--mm-process-config` image key other than `min_pixels` and `max_pixels` causes this, for example `{"image":{"do_resize":false}}`. With `--mm-feature-transport cuda_ipc`, the fallback fails every image request with `AttributeError: 'NoneType' object has no attribute 'wrap_tensor'`, and Dynamo returns HTTP 500. SGLang uses `cuda_ipc` by default for Qwen3-VL on a single node of Hopper GPUs with at least 60 GiB of memory. Pass `--mm-feature-transport cpu` together with such settings. This also applies to `python -m dynamo.frontend --direct`, which uses the same engine. The fix is pending in SGLang.

SGLang's Rust server does not support LoRA adapters.

Configure HiCache and speculative decoding in the native engine. The sidecar reports HiCache capacity for configurations that it recognizes. It also handles EAGLE-family routing metadata and draft-token reserves; the reserves need [sgl-project/sglang#45859](https://github.com/sgl-project/sglang/pull/45859), and without it an EAGLE engine gets no token budget. Test each model, algorithm, routing, disaggregation, and telemetry combination separately.

SGLang's native gRPC server ends a stream with `DEADLINE_EXCEEDED` when it sends no output for `--grpc-response-timeout-secs` seconds, 300 by default. The wait for the first output counts, including time in SGLang's scheduler queues. In-process `dynamo.sglang` workers have no such deadline, so a load they serve can fail with a sidecar. Set the flag on every SGLang engine, prefill and decode, above the longest expected queue time, for example `--grpc-response-timeout-secs 3600`. SGLang's Rust server honors the flag from v1.0.0; v0.5.23 ignores it and keeps 300 seconds. See [Timeouts](../../docs/fern/pages/kubernetes/model-deployment/migrate-to-sidecar-backends.md#timeouts).

Request migration can retry a stream that closes early without an error. See the [shared operational limits](#operational-limits) for migration rules, observability, planning, cache offloading, and shutdown behavior.

## OpenEngine

`dynamo-openengine-sidecar --grpc-endpoint HOST:PORT --model-path MODEL`
connects a Dynamo Worker to an OpenEngine v1 token server. `MODEL` is the
local model directory or model ID the Dynamo frontend uses for tokenization.
The generic sidecar serves one aggregated model on one data-parallel rank.
If the server advertises multiple models and `MODEL` is not an advertised
name, use `--served-model-name` to select one.
It does not implement direct mode, disaggregation, multi-output generation,
multimodal input, guided decoding, or logprobs.

Fresh per-rank `GetLoad` counters enable load publication independently of
prefix-cache routing. Prefix-cache routing consumes advertised gRPC/protobuf
KV events for ordinary GPU token blocks. ZMQ-only sources, host tiers and
secondary cache groups are not used by this sidecar.

## TensorRT-LLM

The standard generation path requires one completion per request (`n=1`). It accepts images, video, and audio when the engine reports support for them. The sidecar provides basic structured output. It supports fewer constraint controls than the in-process backend. The sidecar returns output logprobs (token log probabilities). It does not return prompt logprobs.

Compatible encoder-handoff builds support experimental image E+PD and E+P+D at TP/PP/CP=1.
Dynamo carries encoder references and KV sessions; the engines transfer tensors through NIXL.
In E+P+D, the router keeps image encoder handoffs on P; text requests can use conditional prefill bypass.
These encoder-disaggregated topologies do not support Dynamo image-aware KV routing.
Native prefix-cache reuse does not establish image-block overlap for Dynamo worker selection.
See the [encoder-disaggregation launch guide](trtllm/launch/epd.md) for both topologies.

The sidecar publishes routing-load snapshots. These are not the per-iteration Forward Pass Metrics (FPM) that load-based planning needs. Request migration does not retry an output stream that closes early without an error. It also does not retry KV-session or KV-transfer failures.

Configure speculative decoding in the native engine. The sidecar passes generation output and native handoff data. Test each model, algorithm, routing, disaggregation, and telemetry combination separately.

The aggregated launcher does not accept custom configuration files. Add `guided_decoding_backend: xgrammar` to your engine configuration. Then start the native engine directly.

See the [shared operational limits](#operational-limits) for migration rules, observability, planning, cache offloading, and shutdown behavior.

## LPX

The sidecar accepts a cache namespace only when the engine reports `supports_cache_salt` as true. Otherwise, it rejects the request. It also rejects the request if `extra_args.nvext.cache_salt` is neither null nor empty and does not match the request's cache namespace. If the sidecar rejects a decode request for either reason, it sends no cleanup request, so the prefill blocks stay held until their lease expires. Worker registration omits this capability, and Dynamo does not migrate requests rejected for either reason. The sidecar reads `supports_cache_salt` only at startup. Before sending requests with a cache namespace, upgrade every LPX sidecar. Upgrade the engines first or restart any sidecar that started before its engine reported support. Verify each sidecar by checking its startup log for `supports_cache_salt=true` or sending it a test request with a cache namespace.

## Direct mode

In direct mode (`python -m dynamo.frontend --direct --engine-url HOST:PORT`) the frontend runs the engine code the sidecar uses (`dynamo-sglang`) itself and dials each engine, so that engine's sidecar limits apply. Of the engines with a sidecar, direct mode supports SGLang's Rust server only, and adds the limits below. It also serves the experimental `policy-scheduler` backend, which has no sidecar; the [frontend configuration reference](../../docs/fern/pages/reference/components/frontend-configuration.mdx#direct-engine-mode) describes it.

- The frontend subscribes to each engine's ZMQ KV-event publisher itself. When an engine reports a publisher on a loopback address and its `--engine-url` names a host that is neither a loopback nor an unspecified address (`0.0.0.0`, `[::]`), the frontend subscribes at the `--engine-url` host, on the publisher's port. So for an engine on another host, bind the publisher on an address that port is reachable at from the frontend, such as `tcp://*:PORT`. A publisher bound on `tcp://127.0.0.1:PORT` is reached only when its engine is listed by a loopback or unspecified address (`0.0.0.0`, `[::]`) or a Unix socket: an engine on the frontend's own host that is listed by its routable address has the publisher looked for at that address, where it does not listen. A publisher on `ipc://` is reached only when the frontend is on the engine's host.
- The frontend subscribes to every topic on a publisher's socket, not only the engine's topic.
- A prefill engine's bootstrap host is a routable host the engine reports (its `host`, then its `dist_init_addr`), and otherwise the host in its `--engine-url`. If the engine reports a routable host, that host is used whatever its `--engine-url` says, so start the engine with a `--host` its decode engines can reach. If it reports only a loopback or wildcard host, list it by an address its decode engines can reach. `SGLANG_DISAGGREGATION_BOOTSTRAP_HOST` in the frontend's environment is not read, because it would name one host for every prefill engine.
- The sidecar's flags and their environment variables are not read, so the sidecar's `--dyn-tool-call-parser`, `--dyn-reasoning-parser`, `--custom-jinja-template`, `--dyn-structural-tag`, `--grpc-connections` and gRPC timeout (`--grpc-*-secs`) settings cannot be set. Each engine is served with the sidecar's default settings and registered with the parsers the engine reports. The worker topology variables (`DYN_TOPOLOGY_ENABLED`, `DYN_KV_TRANSFER_DOMAIN`, `DYN_KV_TRANSFER_ENFORCEMENT`, `DYN_KV_TRANSFER_PREFERRED_WEIGHT`, `DYN_TOPOLOGY_MOUNT_PATH`) are still read, from the frontend's environment, and applied to every engine, so leave them unset on a direct frontend.
- The engines are registered in the frontend's own in-process discovery, so other components, such as the planner, do not see them.
- List one `--engine-url` per SGLang node. Each gRPC listener of a data-parallel node reports the node's whole listener table, so two listeners of one node are registered as two workers with the same capacity and separate load accounting.
- Shutdown drains only the frontend. When the frontend shuts down, the engines keep serving the requests it admitted until the HTTP drain window ends. An engine restart or Pod deletion is not drained: it ends the streams the engine owns, and those requests continue on another engine only if request migration is on (`--migration-limit` greater than `0`) and the request is eligible.
- Only the frontend's metrics exist. The frontend does not run the sidecar's worker, so the worker-side `dynamo_component_*` metrics, the lifecycle gauges, and the health-check canary are absent.

## Operational limits

The SGLang, TensorRT-LLM, LPX, and TileRT sidecars reject explicit `watermarking` values. Omit the field or send `null` to keep the engine default.

Dynamo provides runtime metrics, logs, and request spans. Collect native engine metrics separately. The sidecars do not provide full tracing inside the engine. They do not provide full support for existing dashboards.

The sidecars do not have a supported workflow for service-level agreement (SLA) autoscaling. The planner can discover workers in Kubernetes. The sidecars do not publish or forward per-iteration Forward Pass Metrics (FPM). The default load-based planner needs these metrics to make scaling decisions. Predictive scaling uses a separate code path. That path does not provide a supported autoscaling workflow for sidecars. See [Planner Limitations](../../docs/fern/pages/developer-guide/knowledge-base/modular-components/planner/overview.md#current-limitations).

GPU Memory Service (GMS), checkpoint/restore, and shadow-engine failover require separate integration. A Dynamo engine container or upstream engine settings can provide components for these integrations. Each backend and deployment mode needs its own setup and tests. These requirements do not mean that every combination works.

The Kubernetes operator rejects sidecar mode with GMS, enabled checkpointing, or shadow-engine failover. This restriction applies to all engine images. Changing the engine image alone does not enable these operator-managed features. See the [sidecar deployment contract](../../docs/fern/pages/reference/kubernetes-api/dynamo-component-deployment.mdx#dynamo-sidecar-mode).

To enable request migration, set `--migration-limit` to a value greater than `0`. Request migration is off by default. Eligible requests can retry connection failures, timeouts, and some interrupted streams. Retries continue from the tokens already sent to the client. Request migration excludes structured-output requests and requests pinned to a worker. Some engine errors cannot trigger request migration. See each engine's notes for the error restrictions. Request migration and shadow-engine failover are separate features.

During shutdown, the shared worker removes its registration. It then waits and releases its resources. Sidecars do not report when all engine work has stopped. The prefill worker therefore waits for a limited time. This wait does not prove that engine KV transfers are complete.

Configure cache offloading in the native engine. Install any required plugin in the engine container. Running the sidecar in a separate process does not prevent caching inside the engine. Test offload-aware routing, storage tiers, and prefill/decode transfer combinations separately. A prefix-cache hit or KV event alone does not prove that these combinations work. Support for a feature does not mean that all model and feature combinations are verified.
