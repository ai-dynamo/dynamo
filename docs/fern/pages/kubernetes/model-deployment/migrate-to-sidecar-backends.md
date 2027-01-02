---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Migrate to Sidecar Backends
subtitle: Move a DynamoGraphDeployment from in-process workers to a stock engine with a Dynamo sidecar.
---

import { DeploymentPathSwitch } from "@/components/DeploymentPathSwitch";

<DeploymentPathSwitch />

An in-process worker runs the engine inside Dynamo's Python process (`python3 -m dynamo.vllm`, `dynamo.sglang`, or `dynamo.trtllm`) in a Dynamo runtime image. A [sidecar worker](../../developer-guide/knowledge-base/concepts/system-architecture/sidecar-backends.mdx) runs the stock engine image unchanged, with the CPU-only Dynamo sidecar beside it. The frontend, router, and discovery work the same way.

Before you switch, check the [sidecar support matrix](../../developer-guide/knowledge-base/concepts/system-architecture/sidecar-backends.mdx#engine-support-matrix) for the features your deployment uses.

## Requirements

| Component | Requirement |
|---|---|
| Dynamo operator and platform chart | 1.6.0 or later; 1.7.0 or later for multinode TP and DP |
| Dynamo frontend and sidecar images | `dynamo-frontend` and `dynamo-sidecar`, 1.6.0 or later; 1.8.0 or later for SGLang v0.5.23 and later |
| Kubernetes | 1.29 or later, for native sidecar containers; 1.36 or later to [restart the engine and sidecar together](#restart-the-engine-and-sidecar-together) |
| vLLM | Any release whose `vllm-rs` serves `vllm-proto` 0.1.0 or later. Multinode DP needs 0.3.0 (vLLM v0.31.0 or later), and some request controls need 0.6.0; see [Sidecar Protocol Versions](../../reference/general/compatibility.mdx#sidecar-protocol-versions) |
| SGLang | v0.5.23 or later, started with `SGLANG_RUST_SERVER=1`, with a 1.8.0 or later `dynamo-sidecar`. Earlier SGLang releases (v0.5.16 to v0.5.22) serve the `sglang.runtime.v1` gRPC API, which the 1.6.x and 1.7.x sidecars used; it is deprecated, and `sglang.api.v1` is a breaking change from it |
| TensorRT-LLM | A 1.4.0 release candidate or nightly with OpenEngine gRPC; KV-aware routing needs `1.4.0a0.dev202610180820` or later |

The sidecar and engine each speak a versioned gRPC contract. For the proto version built into each Dynamo release and links to each engine's release notes, see [Sidecar Protocol Versions](../../reference/general/compatibility.mdx#sidecar-protocol-versions).

The example manifests pull the Dynamo images from `nvcr.io/nvidia/ai-dynamo` and leave every image tag as `<tag>`. Set the Dynamo images to a Dynamo release and the engine image to a release that meets the requirements above.

## DGD Changes

| Field | In-process | Sidecar |
|---|---|---|
| `spec.backendFramework` | Optional | `vllm`, `sglang`, or `trtllm` |
| Frontend image | `<engine>-runtime` | `dynamo-frontend` |
| Worker `main` image | `nvcr.io/nvidia/ai-dynamo/<engine>-runtime` | Upstream engine image: `vllm/vllm-openai`, `lmsysorg/sglang`, or `nvcr.io/nvidia/tensorrt-llm/release` |
| Worker `main` command | `python3 -m dynamo.<engine> ...` | The engine's native server with gRPC enabled (below) |
| Worker init container | None | `runtime`: `dynamo-sidecar` image, `command: [dynamo-<engine>-sidecar]`, `restartPolicy: Always`. If `runtime` uses a Dynamo runtime image instead, set `command: [python3, -m, dynamo.<engine>.sidecar]`: those images have no native sidecar executable |
| Worker health probes | Dynamo system endpoint | Probes on `main` against the engine's gRPC health: `grpc` probes for vLLM and multinode TensorRT-LLM (`liveness`/`inference`); `exec` probes that call the engine's health RPC for SGLang and single-node TensorRT-LLM (see the example manifests) |

The container names `main` and `runtime` turn on the operator's sidecar handling.

Engine commands, with gRPC on port 30001:

| Engine | `main` command |
|---|---|
| vLLM | `vllm serve <model> --grpc-port 30001`, with `VLLM_USE_RUST_FRONTEND=1` set; for `--reasoning-parser`, see [Where Flags Go](#where-flags-go) |
| SGLang | `python3 -m sglang.launch_server --model-path <model> --grpc-port 30001 --incremental-streaming-output`, with `SGLANG_RUST_SERVER=1` set |
| TensorRT-LLM | `python3 -m tensorrt_llm.commands.serve <model> --grpc --grpc-protocol openengine --port 30001` |

`vllm serve` starts the `vllm-rs` gRPC server from vLLM v0.32.0; on an older release, run `vllm-rs serve` with the same flags. The SGLang sidecar refuses to register an engine started without `--incremental-streaming-output`. If requests set `max_thinking_tokens`, also start SGLang with `--enable-strict-thinking`; without it, the engine rejects those requests.

## Where Flags Go

In-process workers take engine and Dynamo flags on one command line. With a sidecar, they split across three containers:

| Setting | Goes on | Examples |
|---|---|---|
| Model, parallelism, memory, quantization, speculative decoding, cache offloading | Engine (`main`), in its native CLI | `--tensor-parallel-size`, `--tp-size`, `--max_seq_len`, `--extra_llm_api_options` |
| Model metadata for TensorRT-LLM | Discovered from engines that advertise metadata sources; override on sidecar (`runtime`) | `--model-path` (required for older engines), `--context-length` (when engine omits `--max_seq_len`) |
| KV transfer for disaggregated serving | Engine | vLLM `--kv-transfer-config`; SGLang `--disaggregation-mode` and `--disaggregation-transfer-backend`; TensorRT-LLM `cache_transceiver_config` in `--extra_llm_api_options` |
| KV event publishing for KV-aware routing | Engine | vLLM and SGLang `--kv-events-config`; TensorRT-LLM `kv_events_config` in `--extra_llm_api_options` |
| Engine endpoint and gRPC transport | Sidecar (`runtime`) | `--grpc-endpoint`, `--grpc-connections` |
| Disaggregation role | Sidecar, for vLLM and TensorRT-LLM; SGLang reads it from the engine | `--disaggregation-mode prefill` or `decode` |
| Tool-call and reasoning parsers, namespace, endpoint types | Sidecar, as flags or `DYN_*` variables | `--dyn-tool-call-parser`, `--dyn-reasoning-parser`, `--endpoint-types` |
| Routing and request migration | Frontend | `DYN_ROUTER_MODE=kv`, `--migration-limit` |

Dynamo parses tool calls and reasoning in the frontend, so set the Dynamo parsers on the sidecar. With vLLM, choose the engine's `--reasoning-parser` by model and engine version:

- **Reasoning model, engine on `vllm-proto` 0.6.0 or later:** keep vLLM's reasoning parser on by passing `--reasoning-parser <name>` with vLLM's parser name for the model. Under `vllm serve`, leaving the flag unset runs no parser, the same as `none`, and `vllm serve` does not accept `auto`. Also set `--dyn-reasoning-parser` on the sidecar. vLLM's parser decides when tool-call and structured-output grammars start, and Dynamo's parser fills `reasoning_content` and sends each request's thinking settings to vLLM. With `--reasoning-parser none`, grammars apply from the first generated token, and the sidecar rejects requests that set `max_thinking_tokens`. Parser names can differ between vLLM and Dynamo; see [Reasoning Parsing](../../use-cases/tool-calling-and-reasoning/reasoning-parsing.mdx).
- **Engine older than `vllm-proto` 0.6.0:** start vLLM with `--reasoning-parser none`. If a Dynamo parser is set, the sidecar refuses to register an older engine that runs a reasoning parser. On these engines, grammars apply from the first generated token and thinking budgets are not available.
- **Model that does not reason:** start vLLM with `--reasoning-parser none`.

To find the `vllm-proto` version a vLLM release serves, see the [vLLM release notes](https://github.com/vllm-project/vllm/releases). [Sidecar Protocol Versions](../../reference/general/compatibility.mdx#sidecar-protocol-versions) lists the version built into each Dynamo sidecar.

## Engine Metrics

An in-process worker re-exports the engine's metrics on the Dynamo system port, `9090`, so the platform chart's `dynamo-worker` PodMonitor collects them with no extra setup. A sidecar does not re-export engine metrics: `runtime` serves only Dynamo's own metrics on port `9090`, so the Dynamo Grafana dashboards keep working, while engine-native metrics (`vllm:*`, `sglang:*`) are scraped directly from `main`.

The platform chart's `dynamo-worker` PodMonitor includes an `engine-http` endpoint by default (`dynamo-operator.dynamo.metrics.podMonitors.engineMetrics=true`), so you do not need a separate `PodMonitor`. Expose a container port named `engine-http` on `main` and make sure the engine's HTTP server binds `0.0.0.0` with `/metrics` enabled:

| Engine | Metrics endpoint in gRPC mode | Required setup on `main` |
|---|---|---|
| vLLM | `/metrics` on the engine's HTTP port (`--port`, default `8000`) | Already binds `0.0.0.0`; declare container port `engine-http` on `8000` |
| SGLang | `/metrics` on the engine's HTTP port (`--port`, e.g. `30000`) | Pass `--host 0.0.0.0` and `--enable-metrics`, and declare container port `engine-http` on `30000` |
| TensorRT-LLM | None: `--grpc` mode does not yet serve an HTTP `/metrics` endpoint ([TensorRT-LLM#21032](https://github.com/NVIDIA/TensorRT-LLM/issues/21032)) | Omit `engine-http` until an HTTP metrics endpoint is available |

For SGLang, add to `main` (already configured in the single-node manifests under [`lib/sidecar/sglang/deploy/`](https://github.com/ai-dynamo/dynamo/tree/main/lib/sidecar/sglang/deploy)):

```yaml
args:
- --host
- 0.0.0.0
- --port
- "30000"
- --enable-metrics
ports:
- name: engine-http
  containerPort: 30000
```

For vLLM, the single-node manifests under [`lib/sidecar/vllm/deploy/`](https://github.com/ai-dynamo/dynamo/tree/main/lib/sidecar/vllm/deploy) already bind `0.0.0.0` and declare `engine-http` on port `8000`. Binding `0.0.0.0` exposes the engine's full HTTP server on the pod IP, not only `/metrics`; restrict access with a `NetworkPolicy` per [Secure Deployment Guidelines](../../developer-guide/security/secure-deployment-guidelines.md).

In multinode deployments, declare `engine-http` only on pods that serve `/metrics` so Prometheus does not create failing targets:

- **vLLM:** declare `engine-http` on every pod in single-node and hybrid multi-node DP (each rank labels its series with `engine`), and on the leader only in multi-node TP (followers run `--headless` with no HTTP server).
- **SGLang:** declare `engine-http` on the leader, and on a follower only after checking that it answers `/metrics`.

See [Scrape Engine Metrics in Sidecar Mode](../operations/observability.mdx#scrape-engine-metrics-in-sidecar-mode) for relabeled dimensions, verification queries, and chart options, and [PodMonitors created by the Dynamo chart](../installation/observability.md#podmonitors-created-by-the-dynamo-chart) for the full list of chart endpoints.

## Model Files

The sidecar loads the tokenizer and chat template itself. With a Hugging Face model ID, `runtime` downloads them with the `hf-token-secret` it already mounts. With a local path, such as a PVC or a custom tokenizer path, mount the volume into `runtime` too.

For vLLM, SGLang, and TensorRT-LLM engines that advertise metadata sources, the sidecar opens the model and tokenizer paths the engine reports. Mount the reported directories at the same paths in both containers. Pinned revisions can resolve to Hugging Face snapshot directories.

> [!NOTE]
> TensorRT-LLM engines that do not advertise metadata sources still require the sidecar's `--model-path`. Use this override when the containers use different paths, too. Point it to matching model and tokenizer artifacts, and mount any local path it uses into `runtime`. The deployment examples keep this argument for compatibility with older engine images.

See [Shared Files Between Engine and Sidecar](../../developer-guide/knowledge-base/concepts/system-architecture/sidecar-backends.mdx#shared-files-between-engine-and-sidecar).

## Timeouts

SGLang's native gRPC server has a deadline that in-process `dynamo.sglang` workers do not. It ends a stream with `DEADLINE_EXCEEDED` when the engine sends no output for `--grpc-response-timeout-secs` seconds, 300 by default. The wait for the first output counts, so time a request spends in SGLang's scheduler queues counts too. For a disaggregated prefill request, that is the wait for decode to reserve KV (prefill `#bootstrap-req`, decode `#prealloc-req` in SGLang's logs), prefill compute (`#queue-req`), and the KV transfer (`#inflight-req`, `#transfer-req`). In-process workers call SGLang's `Engine` API, which has no such deadline.

If requests can queue for longer, for example at high concurrency or while long prompts warm the prefix cache, set the flag on every SGLang engine (`main`), prefill and decode: `--grpc-response-timeout-secs 3600`. SGLang's Rust server honors it from v1.0.0; v0.5.23 accepts the flag but keeps 300 seconds, so upgrade to raise it. vLLM's gRPC server has no such deadline. The frontend logs an expiry as `Generate: Stream chunk timed out (DeadlineExceeded)`. With request migration on, it retries the request, which runs prefill again.

`DYN_TCP_REQUEST_TIMEOUT` on the frontend, 5 seconds by default, bounds the wait for a worker to accept a request on the TCP request plane. A worker accepts before its engine sees the request, in both modes, so engine queue time does not count toward it.

Long queues can also hit timeouts that apply in both modes, so a load that already ran in-process has them set. SGLang's `--watchdog-timeout` and its disaggregation timeouts, `SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT` and `SGLANG_DISAGGREGATION_WAITING_TIMEOUT`, default to 300 s (see the [NIXL configuration reference](../../developer-guide/knowledge-base/modular-components/nixl/nixl-configuration-reference.md)). On the frontend, set `DYN_ROUTER_ACTIVE_REQUEST_EXPIRY_SECS` above the longest expected request (see [Frontend Configuration](../../reference/components/frontend-configuration.mdx)).

## Restart the Engine and Sidecar Together

Kubernetes restarts `main` and `runtime` separately. When the engine exits, only `main` restarts, and the running sidecar reconnects to the new engine. On Kubernetes 1.36 or later, you can instead restart the whole pod in place when the engine exits, so the sidecar starts again with it. Add a `RestartAllContainers` rule to `main`:

```yaml
containers:
  - name: main
    restartPolicy: Always
    restartPolicyRules:
      - action: RestartAllContainers
        exitCodes:
          operator: NotIn
          values: [0]
```

The pod keeps its node and IP address, and its init containers, `runtime` included, run again. Kubernetes 1.35 accepts the rule only with the `RestartAllContainersOnContainerExits` feature gate enabled on the API server and kubelets; without it, the API server rejects the pod.

## Examples

Each engine's deployment manifests cover aggregated, disaggregated, and multinode serving; see [Deploy with a Sidecar Engine](deploy-with-a-sidecar-engine.mdx).
