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

The sidecar forwards the router's KV hint to aggregated and prefill requests. The vLLM gRPC API carries each hint action's payload as a `google.protobuf.Struct`, whose numbers are doubles. A 64-bit block hash in `kv.fetch` is an example of an integer above 2^53. If a payload holds such an integer, the sidecar drops that action with a warning. The request runs without the action.

Runtime weight updates require the engine to report support for weight updates. Sleep and wake controls require engine support for sleep mode. Configure speculative decoding in the native engine. Test each model, algorithm, routing, disaggregation, and telemetry combination separately.

If an output stream closes early without an error, the sidecar treats the closure as a protocol error. Request migration does not retry this error. See the [shared operational limits](#operational-limits) for migration rules, observability, planning, cache offloading, and shutdown behavior.

## SGLang

The standard gRPC generation path requires one completion per request (`n=1`). It accepts image, video, and audio input as `http://`, `https://`, or `data:` URLs. The sidecar does not accept per-request `mm_processor_kwargs` or separate encoder handoffs. Per-request `media_io_kwargs` accept only video sampling: `fps`, `num_frames`, `min_frames`, `max_frames`, and `max_tokens_per_frame`. The sidecar sends them with each video to SGLang, which checks the values. SGLang 1.0.0 applies video sampling, and v0.5.23 ignores it. SGLang applies the frame sampling when its Rust server processes the model's video itself, as for Qwen3-VL, and refuses `max_tokens_per_frame` there with a 400. Models that use SGLang's Python multimodal processor ignore these fields. The sidecar provides basic structured output. It supports fewer constraint controls than the in-process backend.

Multimodal disaggregated serving is untested. Native encoder disaggregation (E/PD) is not supported: the sidecar refuses to start when every engine listener's native HTTP port is ready and any listener's `/server_info` reports `language_only: true`, which `--language-only` sets whether or not `--encoder-urls` is given. SGLang's Rust server, through v1.0.0, encodes images itself in that mode and never calls the encoder ([sgl-project/sglang#48705](https://github.com/sgl-project/sglang/issues/48705)). If `/server_info` cannot be read within five seconds or the remaining startup deadline, whichever is shorter, the sidecar logs a warning and starts. If a listener has no HTTP port or its HTTP port does not become ready, the sidecar uses gRPC generation without this check, so a `--language-only` engine still starts. For encoder disaggregation, use the in-process `dynamo.sglang` E/PD workers. Media-aware KV routing on wide-token SGLang builds is not supported. See the [multimodal compatibility limits](../../docs/fern/pages/developer-guide/knowledge-base/modular-components/backends/sglang/multimodal.md#wide-token-sglang-builds).

SGLang's Rust server downloads HTTP and HTTPS media URLs from any host. This includes `127.0.0.1` and SGLang's own HTTP API. The Rust server does not support `--allowed-media-domains` (v0.5.23 ignores it; later builds refuse to start with it), so limit the engine's network access instead, for example with a Kubernetes NetworkPolicy.

In SGLang 1.0.0, the Rust server falls back to SGLang's Python multimodal processor when the Rust pipeline cannot apply an image setting. Any `--mm-process-config` image key other than `min_pixels` and `max_pixels` causes this, for example `{"image":{"do_resize":false}}`. With `--mm-feature-transport cuda_ipc`, the fallback fails every image request with `AttributeError: 'NoneType' object has no attribute 'wrap_tensor'`, and Dynamo returns HTTP 500. SGLang uses `cuda_ipc` by default for Qwen3-VL on a single node of Hopper GPUs with at least 60 GiB of memory. Pass `--mm-feature-transport cpu` together with such settings. This also applies to `python -m dynamo.frontend --direct`, which uses the same engine. The fix is pending in SGLang.

SGLang's Rust server does not support LoRA adapters.

The sidecar registers SGLang's memory controls, `release_memory_occupation` and `resume_memory_occupation`. They need SGLang v1.0.0 or later. One call is meant for every DP rank of the deployment, but SGLang delivers it to the other ranks only when it runs with an admin API key, which it refuses together with `--grpc-port`. So the controls work only on an engine with one DP rank. The controls free memory only when the engine runs with SGLang's memory saver (`--enable-memory-saver`). An engine that takes its weights from SGLang's weight cache refuses to release the `weights` region and exits, so name the regions to release, for example `{"tags": ["kv_cache"]}`.

Configure HiCache and speculative decoding in the native engine. The sidecar reports HiCache capacity for configurations that it recognizes. It also handles EAGLE-family routing metadata and draft-token reserves; the reserves need [sgl-project/sglang#45859](https://github.com/sgl-project/sglang/pull/45859), and without it an EAGLE engine gets no token budget. Test each model, algorithm, routing, disaggregation, and telemetry combination separately.

Request migration can retry a stream that closes early without an error. See the [shared operational limits](#operational-limits) for migration rules, observability, planning, cache offloading, and shutdown behavior.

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

Dynamo provides runtime metrics, logs, and request spans. Collect native engine metrics separately. The sidecars do not provide full tracing inside the engine. They do not provide full support for existing dashboards.

The sidecars do not have a supported workflow for service-level agreement (SLA) autoscaling. The planner can discover workers in Kubernetes. The sidecars do not publish or forward per-iteration Forward Pass Metrics (FPM). The default load-based planner needs these metrics to make scaling decisions. Predictive scaling uses a separate code path. That path does not provide a supported autoscaling workflow for sidecars. See [Planner Limitations](../../docs/fern/pages/developer-guide/knowledge-base/modular-components/planner/overview.md#current-limitations).

GPU Memory Service (GMS), checkpoint/restore, and shadow-engine failover require separate integration. A Dynamo engine container or upstream engine settings can provide components for these integrations. Each backend and deployment mode needs its own setup and tests. These requirements do not mean that every combination works.

A sidecar can stand by in a shadow-engine failover group. With `FAILOVER_LOCK_PATH` set, the sidecar waits for the group's lock after its engine starts, and registers only once it holds the lock. If the engine reports a sleep and wake control pair (vLLM sleep mode, SGLang's memory controls), the sidecar puts the engine to sleep while it waits and wakes it when it takes the lock. With SGLang's memory controls the standby releases its KV cache only and keeps its weights. Otherwise the engine stays awake and keeps its GPU memory. The sidecar holds the lock, not the engine. If a sidecar stops while its engine keeps running, another engine of the group can wake before that engine has freed its GPU memory. A sidecar that runs inside the engine's process (SGLang's `--sidecar`) does not have this gap. The sidecar does not share model weights between the engines of a group. The engines need their own way to do that. If the active engine is lost, its sidecar exits without the shutdown grace period, which frees the lock for the standby. This path was tested with SGLang engines that share weights through SGLang's weight cache daemon, on one GPU and with tensor parallelism over two nodes. It was not tested under the Kubernetes operator. A standby does not work with SGLang attention DP or replica DP: SGLang delivers a memory control to its other DP ranks only when it runs with an admin API key, and it refuses an admin API key together with `--grpc-port`. The release then reaches one rank only and the engine fails. A standby also waits for as long as the active engine's process stays up. If the active engine hangs, for example a tensor-parallel leader that lost a rank on another node, something else must stop it.

The Kubernetes operator rejects sidecar mode with GMS, enabled checkpointing, or shadow-engine failover. This restriction applies to all engine images. Changing the engine image alone does not enable these operator-managed features. See the [sidecar deployment contract](../../docs/fern/pages/reference/kubernetes-api/dynamo-component-deployment.mdx#dynamo-sidecar-mode).

To enable request migration, set `--migration-limit` to a value greater than `0`. Request migration is off by default. Eligible requests can retry connection failures, timeouts, and some interrupted streams. Retries continue from the tokens already sent to the client. Request migration excludes structured-output requests and requests pinned to a worker. Some engine errors cannot trigger request migration. See each engine's notes for the error restrictions. Request migration and shadow-engine failover are separate features.

During shutdown, the shared worker removes its registration. It then waits and releases its resources. Sidecars do not report when all engine work has stopped. The prefill worker therefore waits for a limited time. This wait does not prove that engine KV transfers are complete.

Configure cache offloading in the native engine. Install any required plugin in the engine container. Running the sidecar in a separate process does not prevent caching inside the engine. Test offload-aware routing, storage tiers, and prefill/decode transfer combinations separately. A prefix-cache hit or KV event alone does not prove that these combinations work. Support for a feature does not mean that all model and feature combinations are verified.
