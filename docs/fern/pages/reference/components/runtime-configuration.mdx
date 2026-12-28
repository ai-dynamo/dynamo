---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Runtime Configuration (DynamoRuntimeConfig)
subtitle: Field reference for the cross-cutting Dynamo runtime CLI flags and environment variables shared by every backend and the frontend.
---

`DynamoRuntimeConfig` holds the configuration that is **common to every Dynamo process** — the frontend, the standalone router, and all three backend workers (vLLM, SGLang, TRT-LLM) parse this same argument group. Most fields, types, defaults, and choices on this page come from the [`DynamoRuntimeArgGroup` and `DynamoRuntimeConfig`](https://github.com/ai-dynamo/dynamo/blob/main/components/src/dynamo/common/configuration/groups/runtime_args.py) definitions. The page also catalogs runtime environment-only controls implemented below the Python argument layer.

<Note>
  These are the **shared** Dynamo runtime flags and environment-only controls. For backend-specific configuration, see [vLLM Configuration](../backends/vllm-configuration.mdx), [SGLang Configuration](../backends/sglang-configuration.mdx), and [TensorRT-LLM Configuration](../backends/tensorrt-llm-configuration.mdx).
</Note>

## How the config is loaded

Unless a field is marked environment-only, it has both a CLI flag and an environment variable. The CLI flag takes precedence; the environment variable is the fallback. Boolean fields are negatable — for example, `--enable-local-indexer` sets it on and `--no-enable-local-indexer` sets it off.

<Card>
<Tabs>
  <Tab title="Kubernetes">
    Set flags in **any** component container's `args` and environment variables in its `env`, under a service of a [DynamoGraphDeployment](../kubernetes-api/dynamo-graph-deployment.mdx) (DGD). To set a `DYN_*` variable across **all** components at once, use the graph-level `spec.envs` field.

    ```yaml
    spec:
      # Graph-level: applies to every component in the deployment
      envs:
        - name: DYN_ENDPOINT_TYPES
          value: chat

      services:
        worker:
          extraPodSpec:
            mainContainer:
              args:
                - --dyn-tool-call-parser
                - llama3_json
              env:
                - name: DYN_MULTIMODAL_EMBEDDING_CACHE_CAPACITY_GB
                  value: "4.0"
    ```

    On Kubernetes, several of these variables are **auto-injected** by the Dynamo operator into every container — see the individual field notes below.
  </Tab>
  <Tab title="Local">
    Pass the flags directly on the command line of any Dynamo component:

    ```bash
    # Frontend
    python -m dynamo.frontend \
        --namespace my-cluster \
        --discovery-backend etcd

    # vLLM worker
    python -m dynamo.vllm \
        --namespace my-cluster \
        --model meta-llama/Llama-3.1-8B-Instruct \
        --dyn-tool-call-parser llama3_json \
        --exclude-tools-when-tool-choice-none

    # SGLang worker
    python -m dynamo.sglang \
        --namespace my-cluster \
        --model-path Qwen/Qwen3-32B
    ```
  </Tab>
</Tabs>
</Card>

## Model discovery and namespace

<ParamField path="--namespace" type="string" default="dynamo">
  Dynamo namespace that scopes service discovery. All components in a deployment must share the same namespace to find each other. If `DYN_NAMESPACE_WORKER_SUFFIX` is also set, `-{suffix}` is automatically appended to the resolved value to support multiple worker pools serving the same model.

  On Kubernetes the operator sets this automatically to `{k8s_namespace}-{dgd_name}`; override only deliberately.

  Environment variable: `DYN_NAMESPACE`
</ParamField>

<ParamField path="--endpoint" type="string" default="null">
  Dynamo endpoint string in `dyn://namespace.component.endpoint` format, for example `dyn://dynamo.backend.generate`. When unset, the endpoint address is inferred from the component's registration in the discovery backend.

  Environment variable: `DYN_ENDPOINT`
</ParamField>

<ParamField path="--endpoint-types" type="string" default="chat,completions">
  Comma-separated list of OpenAI-compatible endpoint types to enable. Use `completions` alone for models that do not have a chat template. vLLM workers also accept `realtime` for the `/v1/realtime` endpoint: `realtime` serves it alone, and `chat,realtime` also serves chat completions from the same engine. The obsolete alias `--dyn-endpoint-types` is accepted for backward compatibility.

  Environment variable: `DYN_ENDPOINT_TYPES`
</ParamField>

## Communication planes

<ParamField path="--discovery-backend" type="string" default="etcd">
  Service discovery backend. `kubernetes` uses the K8s API; `etcd` uses a distributed key-value store (configured via `ETCD_*` env vars such as `ETCD_ENDPOINTS`); `file` uses the local filesystem (path from `DYN_FILE_KV`, defaulting to `$TMPDIR/dynamo_store_kv`); `mem` uses an in-memory store suitable for single-process development. See [Discovery Plane](../../developer-guide/knowledge-base/concepts/system-architecture/architecture.md#discovery-plane) for design details.

  On Kubernetes the operator sets this automatically to `kubernetes`; override only deliberately.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>kubernetes</Badge> <Badge intent="note" minimal>etcd</Badge> <Badge intent="note" minimal>file</Badge> <Badge intent="note" minimal>mem</Badge></span>

  Environment variable: `DYN_DISCOVERY_BACKEND`
</ParamField>

<ParamField path="NATS_STARTUP_CONNECT_TIMEOUT_SECONDS" type="integer" default="120">
  Maximum number of seconds that a process spends establishing its initial NATS connection. Applies
  only to processes that connect to NATS. Dynamo retries DNS, I/O, and timeout failures with
  exponential backoff from 1 second up to 5 seconds until this deadline; each attempt times out
  after at most 5 seconds. Authentication, authorization, TLS, and invalid server address errors
  fail immediately. Set a larger value when NATS can take longer to become available during
  deployment startup or recovery; set a smaller value when the process should fail fast. On
  Kubernetes, ensure the pod's startup probe allows at least this long. Values must be greater than
  `0`. Zero or invalid values log a warning and fall back to `120`.

  This setting does not affect reconnects after startup, which use a fixed 5-second
  per-attempt timeout.
</ParamField>

<ParamField path="ETCD_STARTUP_CONNECT_TIMEOUT_SECONDS" type="integer" default="120">
  Maximum number of seconds that an etcd discovery client spends establishing its initial
  connection and primary lease. Dynamo retries with exponential backoff until this deadline. Set a
  larger value when etcd can take longer to become available during deployment startup or recovery;
  set a smaller value when the process should fail fast. Values must be greater than `0`. Zero or
  invalid values log a warning and fall back to `120`.
</ParamField>

<ParamField path="--request-plane" type="string" default="tcp">
  Transport used to distribute requests from routers to workers. `tcp` provides the lowest latency and is recommended for production. `nats` uses NATS messaging. See [Request Plane](../../developer-guide/knowledge-base/concepts/system-architecture/architecture.md#request-plane) for design details.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>tcp</Badge> <Badge intent="note" minimal>nats</Badge></span>

  Environment variable: `DYN_REQUEST_PLANE`
</ParamField>

<ParamField path="DYN_REQUEST_PLANE_CODEC" type="string" default="msgpack">
  Preferred payload codec advertised by every request-plane endpoint served by this process. Clients
  select the codec independently for each destination endpoint. They use the destination's advertised
  codec, or `json` when a legacy destination does not advertise one. Setting this variable does not
  force the codec for outbound requests from the process.

  Dynamo caches this process-wide value on its first codec lookup. Restart the process after changing
  it.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>json</Badge> <Badge intent="note" minimal>msgpack</Badge></span>
</ParamField>

<ParamField path="DYN_MAX_REQUEST_SIZE_MB" type="integer">
  Set a common limit in MiB for HTTP bodies, TCP frames, KServe gRPC messages
  and sidecar engine messages. An explicit value also limits KServe responses.
  Without an override, KServe uses tonic's default response limit. Velo
  carries responses only and does not use this setting. External inference
  servers enforce their own receive limits.
  Each hop measures its own serialized size.
  Set the same positive integer on all frontends and workers, including sidecars.
  For example, set `DYN_MAX_REQUEST_SIZE_MB=128` across the deployment and
  `DYN_HTTP_BODY_LIMIT_MB=32` on the frontend to cap HTTP uploads at 32 MiB.
  Explicit HTTP, TCP and sidecar gRPC settings take precedence, even when smaller.
  If a request passes KServe but exceeds the TCP frame limit, the gRPC client
  receives `OUT_OF_RANGE` when Dynamo rejects the frame.

  If unset or invalid, HTTP, KServe, sidecars and TCP receivers default to
  64 MiB. TCP senders keep a 32 MiB default for compatibility with older workers.
  Both `DYN_MAX_REQUEST_SIZE_MB` and `DYN_TCP_MAX_MESSAGE_SIZE` change the TCP
  send and receive limits. Update all workers before raising the frontend limit.
  The inline media limit (`DYN_MM_MAX_DATA_URL_MB`) applies separately.
</ParamField>

<ParamField path="DYN_SIDECAR_GRPC_MAX_MESSAGE_SIZE_BYTES" type="integer" default="67108864">
  Maximum bytes per engine gRPC message in either direction, including each
  streamed response. Also applies to Triton HTTP bodies. Overrides
  `DYN_MAX_REQUEST_SIZE_MB` on the sidecar. The sidecar flag
  `--grpc-max-message-size-bytes` takes precedence over both settings.
</ParamField>

<ParamField path="DYN_TCP_MAX_MESSAGE_SIZE" type="integer">
  Maximum serialized TCP request-plane frame size in bytes, including the endpoint path and headers. Overrides `DYN_MAX_REQUEST_SIZE_MB` for both directions. Defaults to 32 MiB for sending and 64 MiB for receiving. This limit is independent of the HTTP ingress body limit. A chat-completions body can pass the HTTP check and still exceed the TCP limit after serialization. Inline data URLs are sent once in the multi-modal payload. Raise the TCP limit when workers must accept larger inline media frames.

  Set the same value on every frontend and worker. The frontend returns HTTP 413 before sending a frame that exceeds its own limit. If a worker has a lower limit, it discards the oversized frame, sends a size rejection, and keeps the connection open. Requests behind that frame wait while the worker drains it.

  The frontend returns HTTP 413 when it receives the worker's size rejection, without retrying the request on another worker or removing the worker from routing. Frontends from v1.8 and earlier report the rejection as a worker overload instead. The frontend's TCP request timeout (5 seconds by default) starts before it sends the frame. A slow transfer can therefore time out before the rejection arrives, even if the worker finishes draining the frame and keeps the connection open.

  If the worker closes the connection without fully draining the frame, the frontend may receive a connection reset instead, resulting in a 5xx response and potentially disrupting other requests sharing the connection. This can happen if the frame exceeds the 1 GiB drain limit, the drain fails or exceeds 5 seconds, or the worker runs an older version of Dynamo that does not support draining oversized frames.

  See [Frontend Configuration](frontend-configuration.mdx) for `DYN_HTTP_BODY_LIMIT_MB`.
</ParamField>

<ParamField path="DYN_TCP_RPC_HOST" type="string" default="auto-detected local address">
  Host for the TCP request-plane server. Accepts IPv4 and IPv6 literals, bracketed IPv6 literals,
  wildcards, and interface names, including aliases such as `eth0:1`. If unset or empty, Dynamo
  selects a usable non-loopback IPv4 address, then IPv6, then IPv4 loopback, then IPv6 loopback.
  Within each family, it prefers the address the operating system uses for outbound traffic (on
  Linux, the preferred source address of the route to an external address) when an up interface
  carries it, and otherwise the first usable address in operating-system enumeration order. On Unix,
  automatic selection excludes interfaces that are down. Dynamo trims surrounding whitespace from
  configured hosts; a value containing only whitespace still fails server startup.

  For a named interface, Dynamo uses the same address selection order, restricted to that interface.
  It selects the first usable address in each category in operating-system enumeration order. An
  interface with only loopback addresses uses IPv4 loopback, then IPv6 loopback. Explicit interface
  lookup does not filter by interface state.

  A wildcard uses the same automatic interface inventory to select a usable non-loopback address in
  its requested family for advertisement. If only the other family has one, Dynamo switches the bind
  wildcard to that family. If neither family has one, Dynamo prefers loopback in the requested family
  before trying the other family. If no
  loopback address is found, it uses the requested family's standard loopback address. The bind
  wildcard uses the selected address family. Wildcards are never advertised. IPv4 link-local
  addresses are accepted. Multicast, broadcast, and IPv6 link-local addresses are rejected.

  IPv4-mapped IPv6 addresses use IPv4 rules. For example, `::ffff:0.0.0.0` uses the `0.0.0.0`
  wildcard rules and advertises a concrete address.

  The server resolves the address once at startup. A loopback fallback persists until restart, and
  an interface-enumeration error fails server startup.
</ParamField>

<ParamField path="DYN_TCP_RPC_PORT" type="integer" default="0">
  Port used by the TCP request-plane server. Accepted values are integers from `0` to `65535`.
  When the value is unset, empty, or `0`, the operating system assigns a free port. Dynamo does not
  trim whitespace. An invalid value, including a value with surrounding whitespace, silently falls
  back to an operating-system-assigned port.
</ParamField>

<ParamField path="DYN_TCP_RESPONSE_STREAM_HOST" type="string" default="auto-detected local address">
  Host for the TCP response-stream server. It accepts the same address syntax and uses the same
  address selection and wildcard-family rules as `DYN_TCP_RPC_HOST`. Dynamo trims whitespace and
  treats an empty value as unset. With a wildcard host, the TCP listener binds the selected wildcard,
  while the QUIC response listener binds only the selected concrete address.

  The server resolves the address once at startup. A loopback fallback persists until restart, and
  an interface-enumeration error fails server startup.
</ParamField>

<ParamField path="DYN_TCP_RESPONSE_STREAM_PORT" type="integer" default="0">
  Port used by the TCP response stream server. Dynamo trims surrounding whitespace. When the value
  is unset, empty, or `0`, the operating system assigns a free port. Values must be between `0` and
  `65535`.
</ParamField>

<ParamField path="DYN_TCP_RESPONSE_STREAM_KEEPALIVE_SECS" type="integer" default="30">
  Idle seconds before the TCP response-stream server sends the first TCP keepalive probe on an
  accepted connection. Keepalive closes a stream whose worker host left the network without
  closing the connection, so the request fails or migrates instead of waiting forever. The peer
  kernel answers the probes, so a healthy worker that sends no data for a long time keeps its
  stream. On Linux, Dynamo also sets `TCP_USER_TIMEOUT` to idle + interval × retries (60 seconds
  with the defaults) on response streams, so a `Stop` or `Kill` frame sent to a dead worker fails
  in that time. Request streams (streaming input) do not get this timeout, because a busy worker
  can stop reading its input for longer. Set `0` to disable keepalive and `TCP_USER_TIMEOUT`. An
  invalid value falls back to the default with a warning.
</ParamField>

<ParamField path="DYN_TCP_RESPONSE_STREAM_KEEPALIVE_INTERVAL_SECS" type="integer" default="10">
  Seconds between unanswered TCP keepalive probes on a response stream. Values below `1` are
  raised to `1`. An invalid value falls back to the default with a warning.
</ParamField>

<ParamField path="DYN_TCP_RESPONSE_STREAM_KEEPALIVE_RETRIES" type="integer" default="3">
  Unanswered TCP keepalive probes before the response-stream server closes the connection. Values
  below `1` are raised to `1`. Linux and macOS apply this value; other platforms use the operating
  system default. An invalid value falls back to the default with a warning.
</ParamField>

<ParamField path="--event-plane" type="string" default="zmq">
  Event publishing transport. ZMQ is the default for every discovery backend; select `nats`
  explicitly to use NATS Core. See [Event Plane](../../developer-guide/knowledge-base/concepts/system-architecture/architecture.md#event-plane) for design details.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>nats</Badge> <Badge intent="note" minimal>zmq</Badge></span>

  Environment variable: `DYN_EVENT_PLANE`
</ParamField>

<ParamField path="DYN_EVENT_PLANE_HOST" type="string" default="auto-detected local address">
  IPv4 or IPv6 address, or exact network interface name, advertised by direct ZMQ event publishers.
  For an interface name, Dynamo selects the first usable IPv4 address, then IPv6. Dynamo trims
  whitespace and treats an empty value as unset. Unspecified addresses such as `0.0.0.0` and `::` are
  invalid, including IPv4-mapped wildcards such as `::ffff:0.0.0.0`. When unset, Dynamo selects a
  usable non-loopback IPv4 address first, then IPv6, preferring the operating system's routed
  source address as described for `DYN_TCP_RPC_HOST`. On Unix, automatic selection excludes down
  interfaces. If neither family has a usable non-loopback address, Dynamo selects IPv4 loopback,
  then IPv6 loopback, and falls back to `127.0.0.1` if neither is found. Remote subscribers cannot
  reach a loopback address. Automatic selection can choose an IPv4 link-local address or a bridge
  address. On hosts with several interfaces, set this variable to a reachable IP address or interface
  if automatic selection chooses the wrong address.

  Direct ZMQ publishers bind `0.0.0.0` for an advertised IPv4 address or `[::]` for an advertised
  IPv6 address. Discovery publishes the concrete address with the port assigned to that listener.
  An explicit override must identify an address reachable by subscribers. The IPv6 wildcard can
  also accept IPv4 connections; keep ZMQ listeners on trusted networks.

  Event-plane PUB/SUB sockets support IPv4 addresses and bracketed IPv6 addresses, including
  connections to configured ZMQ brokers. Hostnames retain IPv4 resolution. For an IPv6 broker,
  use a bracketed address such as `tcp://[2001:db8::10]:5555`; Dynamo rejects an unbracketed IPv6
  address. This variable does not affect NATS
  or ZMQ broker mode.
</ParamField>

<Note>
On IPv6-only hosts, set `DYN_HTTP_HOST=::` on the Frontend and `DYN_SYSTEM_HOST=::` on workers. Both
listeners default to `0.0.0.0`, which accepts IPv4 connections only. The request plane and the direct
ZMQ event plane select an IPv6 address automatically when the host has no usable non-loopback IPv4
address.
</Note>

<ParamField path="DYN_ZMQ_IO_THREADS" type="integer" default="4">
  Number of libzmq background I/O threads in the process-wide event-plane context. All event-plane
  PUB/SUB sockets in a frontend or worker process share this context. This setting does not change
  the Tokio runtime size or the number of KV indexer threads.

  Set a positive integer before starting the process. Dynamo reads the value when it first creates
  the shared context; invalid values fail context initialization. Restart the process to change it.
  Set `1` to restore the previous single-thread setting. This variable does not affect NATS or ZMQ
  contexts created outside the shared event-plane transport.
</ParamField>

<ParamField path="--connector" type="string" default="null">
  KV-cache transfer connector. Accepts zero or more values. Deprecated for vLLM — use `--kv-transfer-config` instead. TensorRT-LLM supports only `none`.

  Environment variable: `DYN_CONNECTOR`
</ParamField>

## Parsing

<ParamField path="--dyn-tool-call-parser" type="string" default="null">
  Tool call parser name for the model. When unset, the backend's default tool call parsing is used. Valid parser names are determined at runtime by the installed `dynamo._core` extension — run `python -m dynamo.vllm --help` to see the available choices on your installation.

  Environment variable: `DYN_TOOL_CALL_PARSER`
</ParamField>

<ParamField path="--dyn-reasoning-parser" type="string" default="null">
  Reasoning/chain-of-thought parser name for the model. When unset, no reasoning parsing is performed. Valid parser names are determined at runtime by the installed `dynamo._core` extension — run `python -m dynamo.vllm --help` to see the available choices on your installation.

  Environment variable: `DYN_REASONING_PARSER`
</ParamField>

<ParamField path="--dyn-default-thinking-mode" type="string" default="null">
  Thinking mode to apply when a request omits an explicit thinking control. Request-level `thinking`, `reasoning_effort`, and controls in `chat_template_args` or `chat_template_kwargs` take precedence. When unset, Dynamo preserves the model or chat template's native default. See [Deployment-Level Thinking Default](../../use-cases/tool-calling-and-reasoning/reasoning-parsing.mdx#deployment-level-thinking-default) for examples and precedence details.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>enabled</Badge> <Badge intent="note" minimal>disabled</Badge></span>

  Environment variable: `DYN_DEFAULT_THINKING_MODE`
</ParamField>

<ParamField path="--exclude-tools-when-tool-choice-none" type="boolean" default="true">
  Exclude tool definitions from the chat template when `tool_choice='none'`. Prevents models from generating unsolicited raw XML tool calls in the content field. This flag controls the Rust-native chat template path; a matching flag in `FrontendArgGroup` controls the Python processor side independently.

  Environment variable: `DYN_EXCLUDE_TOOLS_WHEN_TOOL_CHOICE_NONE`
</ParamField>

<ParamField path="--dyn-structural-tag" type="boolean or JSON object" default="enabled">
  Structural tags default to enabled with scope `always` and schema mode `auto` for regular workers. Pass `false` to disable optional guidance, or provide a JSON object for advanced options. Rust retains native tags for Kimi K2 required/named, Kimi K3 named, and Muse Spark required/named choices; Python vLLM and SGLang respect the opt-out. Of the native Rust sidecars, SGLang shares this default, and vLLM shares it on vLLM 0.33 or later, including release candidates and development builds. The vLLM sidecar on older vLLM defaults to `false` because its gRPC server rejects these tags. The TensorRT-LLM sidecar also defaults to `false`. See [Structural Tag](../../use-cases/tool-calling-and-reasoning/structural-tag.md) for configuration and backend compatibility limitations.

  The flag and `DYN_STRUCTURAL_TAG` accept `true`, `false`, or a JSON object, for example `'{"scope":"always","schema":"strict"}'`. The flag without a value means `true`. Unknown fields and invalid values are rejected during worker startup. Every JSON field is optional:

  - **`scope`** (`auto` or `always`, default `always`): selects eligible tool-calling requests.
  - **`schema`** (`auto` or `strict`, default `auto`): selects which tool argument schemas are enforced.
  - **`allow_tool_calls_with_structured_output`** (boolean, default `false`): lets `tool_choice="auto"` choose between tool calls and a schema-constrained final response. Requires parsers v2.
  - **`exclude_special_tokens`** (boolean or `null`, default `null`): controls reasoning and tool-call marker exclusions. `null` preserves the model-family default. Requires parsers v2.
  - **`reasoning_boundary`** (`auto`, `structural_tag`, or `backend`, default `auto`): selects whether the structural tag closes prompt-opened reasoning or the inference engine activates the post-reasoning grammar. `auto` follows the backend's advertised policy. `backend` requires parsers v2 and a reasoning parser. If the backend advertises that it owns reasoning-aware grammar activation, explicitly selecting `structural_tag` is rejected to avoid applying both reasoning gates. Explicit `backend` selection assumes the inference engine is configured accordingly.
  - **`tool_arguments_any_order`** (boolean, default `false`): allows tool argument properties in any order. This weakens required-property and duplicate-key validation and requires parsers v2 with XGrammar >= 0.2.3. Structured-output schemas are unaffected.

  Environment variable: `DYN_STRUCTURAL_TAG`
</ParamField>

<ParamField path="--custom-jinja-template" type="string" default="null">
  Path to a custom Jinja template file to override the model's default chat template. This template takes precedence over any template found in the model repository.

  Environment variable: `DYN_CUSTOM_JINJA_TEMPLATE`
</ParamField>

## Multimodal and media output

<ParamField path="--multimodal-embedding-cache-capacity-gb" type="number" default="0">
  Capacity of the multimodal embedding cache in GB. Set to `0` to disable the cache entirely. Increase this for workloads with repeated image or audio inputs to avoid redundant re-encoding.

  Environment variable: `DYN_MULTIMODAL_EMBEDDING_CACHE_CAPACITY_GB`
</ParamField>

<ParamField path="DYN_MM_ALLOW_REMOTE_URLS" type="boolean" default="true">
  Environment-only. Set to `0` to refuse every `http://` and `https://` media URL. The request fails with HTTP 400, and the client must send the media inline as a `data:` URL instead. Local paths still work when `DYN_MM_LOCAL_PATH` is set. This setting takes precedence over `DYN_MM_ALLOW_INTERNAL`.

  Accepts `1`, `true`, `on`, `yes` and `0`, `false`, `off`, `no`, case-insensitive. Unset or empty keeps remote URLs enabled. Any other value stops the frontend and the workers at startup.

  Set it on both the frontend and the workers. The frontend rejects remote URLs before fetching them, and the workers cover media URLs that the frontend passes through without fetching.
</ParamField>

<ParamField path="--output-modalities" type="string" default="text">
  Space-separated list of output modalities for omni or diffusion mode, for example `--output-modalities text image`. Defaults to `text` only. Use `image`, `video`, or `audio` when deploying image/video/audio generation models.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>text</Badge> <Badge intent="note" minimal>image</Badge> <Badge intent="note" minimal>video</Badge> <Badge intent="note" minimal>audio</Badge></span>

  Environment variable: `DYN_OUTPUT_MODALITIES`
</ParamField>

<ParamField path="--media-output-fs-url" type="string" default="file:///tmp/dynamo_media">
  Filesystem URL for storing generated images and videos. Accepts a local `file://` path or a remote object-storage URL such as `s3://bucket/path`.

  Environment variable: `DYN_MEDIA_OUTPUT_FS_URL`
</ParamField>

<ParamField path="--media-output-http-url" type="string" default="null">
  Base HTTP URL for rewriting media file paths in API responses, for example `http://localhost:8000/media`. When unset, raw filesystem paths are returned in the response body.

  Environment variable: `DYN_MEDIA_OUTPUT_HTTP_URL`
</ParamField>

### Media Input Limits

Environment-only limits used by Dynamo's media loaders. Values are in MiB
(1 MiB = 1048576 bytes). Invalid or nonpositive values fall back to the defaults
with a warning.

| Variable | Default (MiB) | Set on | Scope |
|---|---:|---|---|
| `DYN_MM_MAX_DATA_URL_MB` | 16 | Frontend and workers that load data URLs | Each complete encoded data URL, including its prefix and base64 payload. Image-edit references are checked on the worker. |
| `DYN_MM_MAX_FILE_SIZE_MB` | 64 | Workers using Dynamo's media loaders | Each remote image, audio, or video download. The image limit also applies to shared-cache hits. |

For image edits, these limits apply alongside the
[upload and pixel budgets](../api/image-edits.mdx#image-edit-limits).

## Fault tolerance

<ParamField path="DYN_RUNTIME_INHIBITED_DURATION_SECS" type="integer" default="5">
  Maximum number of seconds that a runtime client locally removes a worker from normal routing after
  a request-path failure while service discovery propagates the worker state. Set to `0` to disable
  local inhibition. The process reads this value once when the first client initializes; restart the
  process after changing it. Discovery updates remain authoritative, and direct dispatch bypasses the
  local inhibited set while the selected worker remains in discovery.
</ParamField>

<ParamField path="DYN_RESPONSE_STREAM_ESTABLISH_TIMEOUT_SECS" type="integer" default="0">
  Seconds a frontend waits for a worker to establish its response stream after the worker
  acknowledges a unary request. The timer starts at the acknowledgement, so waiting for local
  admission, connecting, and sending does not count. It covers worker queueing and setup before the
  response stream opens, and a worker that accepts requests but cannot connect back. Set it above the
  worst-case time a healthy worker takes to start a response. On expiry the request fails with a
  response timeout, or migrates when migration is enabled, and the worker is locally inhibited for
  `DYN_RUNTIME_INHIBITED_DURATION_SECS`. Set to `0` or leave unset to disable. Routers without fault
  detection and bidirectional requests do not apply this timeout.
</ParamField>

## Operations

<ParamField path="--dump-config-to" type="string" default="null">
  Dump the fully resolved configuration to the specified file path at startup. Useful for auditing the effective values after all env-var and CLI overrides have been applied.

  Environment variable: `DYN_DUMP_CONFIG_TO`
</ParamField>

<ParamField path="--health-check-payload" type="string" default="null">
  Override the runtime health-check canary payload used by the unified backend's `Worker`. Accepts a JSON object string, for example `'{"token_ids": [1], "stop_conditions": {"max_tokens": 1}}'`, or a file reference prefixed with `@`, for example `@/path/to/payload.json`. Takes precedence over the engine's default `health_check_payload()`. Applies to the unified backend only.

  Environment variable: `DYN_HEALTH_CHECK_PAYLOAD`
</ParamField>

<ParamField path="--max-output-tokens" type="integer" default="null">
  Worker-side ceiling for text generation in vLLM, SGLang, and TensorRT-LLM. Set
  `--max-output-tokens 131072` on every aggregated/decode worker to bound each
  generated completion. The value must be positive. Smaller client budgets are
  honored; larger budgets are clamped after request translation. An omitted budget
  retains the backend default, bounded by this ceiling. A minimum-token budget
  above the effective maximum is rejected with HTTP 400. This control covers
  OpenAI/token input, native Generate, and multimodal text-generation paths.
  Image/video diffusion and multi-stage vLLM-Omni pipelines use separate controls.
  It does not set an elapsed-time timeout or a combined budget across `n` choices.

  Environment variable: `DYN_OUTPUT_TOKEN_LIMIT`. Disabled when unset. Frontend-only
  `DYN_MAX_OUTPUT_TOKENS` model metadata does not enforce this worker limit. For
  vLLM, an explicit generation-config ceiling also applies; the smaller ceiling wins.
  SGLang workers also export the ceiling as `SGLANG_MAX_NEW_TOKENS_LIMIT`, so SGLang's
  scheduler bounds omitted budgets after tokenization; an existing smaller value wins.
</ParamField>

<ParamField path="DYN_SYSTEM_HOST" type="string" default="0.0.0.0">
  Listen address for the system status server on `DYN_SYSTEM_PORT`, which serves health, metrics,
  and self-hosted model metadata. `0.0.0.0` accepts IPv4 connections only; on IPv6-only hosts, set
  `::`. For a wildcard address, Dynamo advertises a non-loopback address from the same family; `::`
  also accepts IPv4 connections, so it falls back to a non-loopback IPv4 address. If none exists,
  Dynamo advertises loopback and logs a warning; remote callers such as the Frontend cannot reach
  that address.
</ParamField>

## Related pages

<CardGroup cols={2}>
  <Card title="vLLM Configuration" href="../backends/vllm-configuration.mdx" icon="book">
    Dynamo wrapper flag reference for the vLLM backend (`DYN_VLLM_*`).
  </Card>
  <Card title="SGLang Configuration" href="../backends/sglang-configuration.mdx" icon="book">
    Dynamo wrapper flag reference for the SGLang backend (`DYN_SGL_*`).
  </Card>
  <Card title="TensorRT-LLM Configuration" href="../backends/tensorrt-llm-configuration.mdx" icon="book">
    Dynamo wrapper flag reference for the TensorRT-LLM backend.
  </Card>
  <Card title="Frontend Configuration" href="frontend-configuration.mdx" icon="gear">
    Configuration reference for the Dynamo HTTP frontend component.
  </Card>
</CardGroup>
