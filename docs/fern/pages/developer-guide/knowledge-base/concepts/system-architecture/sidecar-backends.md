---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Sidecar Backends
subtitle: Run Dynamo beside a stock inference engine through its native gRPC API.
---

A Dynamo sidecar runs beside the inference engine process. It registers the
engine with Dynamo discovery, forwards engine events into the Dynamo event
plane, and serves requests from the Dynamo frontend by calling the engine's
native gRPC API.

## Backend Support Matrix

**Legend:** Supported = available through the sidecar; Limited = available with restrictions; Engine-configured = enabled in the native engine; No = unavailable. See the linked backend support notes for details.

| Capability | [vLLM](https://github.com/ai-dynamo/dynamo/blob/main/lib/sidecar/SUPPORT_NOTES.md#vllm) | [SGLang](https://github.com/ai-dynamo/dynamo/blob/main/lib/sidecar/SUPPORT_NOTES.md#sglang) | [TensorRT-LLM](https://github.com/ai-dynamo/dynamo/blob/main/lib/sidecar/SUPPORT_NOTES.md#tensorrt-llm) |
|---|---|---|---|
| Text generation, streaming, and cancellation | Supported | Supported | Supported |
| Tool calling through the Dynamo frontend | Supported | Supported | Supported |
| Disaggregated prefill/decode serving | Supported | Supported | Supported |
| KV-aware routing | Supported | Supported | Supported |
| Multimodal input | Supported: image, video, audio | Supported: image, video, audio | Images, video, and engine-advertised audio |
| Separate multimodal encoder workers | Supported | No | Experimental: images, requires a compatible native encoder build |
| LoRA adapters | Supported | No | No |
| Structured output and logprobs | Supported | Supported | Supported: no prompt logprobs |
| Embedding endpoints | No | No | No |
| Runtime weight updates and sleep/wake controls | Limited | No | No |

### Deployment

| Capability | vLLM | SGLang | TensorRT-LLM |
|---|---|---|---|
| Kubernetes single-node deployment | Supported | Supported | Supported |
| Kubernetes multinode deployment | Supported | Supported | Supported |

### Operations and Recovery

| Capability | vLLM | SGLang | TensorRT-LLM |
|---|---|---|---|
| Observability: metrics, logs, and tracing | Limited | Limited | Limited |
| SLA-based planner and autoscaling | No | No | No |
| Native engine cache offloading | Engine-configured | Engine-configured | Engine-configured |
| GPU Memory Service (GMS) | Requires separate integration | Requires separate integration | Requires separate integration |
| Checkpoint/restore | Requires separate integration | Requires separate integration | Requires separate integration |
| Shadow-engine failover | Requires separate integration | Requires separate integration | Requires separate integration |
| In-flight request migration | Supported: opt-in token replay | Supported: opt-in token replay | Supported: opt-in token replay |
| Graceful shutdown and draining | Limited: bounded drain | Limited: bounded drain | Limited: bounded drain |
| Speculative decoding | Engine-configured | Engine-configured | Engine-configured |

For engine-version requirements and launch examples, see [vLLM](../../modular-components/backends/vllm/sidecar.md), [SGLang](../../modular-components/backends/sglang/sidecar.md), and [TensorRT-LLM](../../modular-components/backends/tensorrt-llm/sidecar.md).

### Protocol Versions

Each sidecar talks to its engine through a public, versioned gRPC contract:
[`vllm-proto`](https://crates.io/crates/vllm-proto) for vLLM,
[`sglang-api-types`](https://crates.io/crates/sglang-api-types) for SGLang, and
[`openengine`](https://crates.io/crates/openengine) for TensorRT-LLM. For the
version each Dynamo and engine release speaks, see
[Sidecar Protocol Versions](../../../../reference/general/compatibility.mdx#sidecar-protocol-versions).

## Architecture

![Dynamo Sidecar architecture. A client sends OpenAI-compatible HTTP to the Dynamo Frontend, which tokenizes, routes, and sends token IDs over the request plane to the Dynamo Sidecar.](../../../../../assets/img/sidecar-architecture.svg)

The frontend and router discover sidecars and send requests to them over the
Dynamo request plane. Each sidecar converts requests to the engine's native gRPC
API and streams responses back.

## Responsibilities

| Layer | Responsibility |
|---|---|
| Dynamo frontend and router | OpenAI-compatible API, preprocessing, and routing to sidecars |
| Dynamo sidecar | Engine registration and discovery, request forwarding over native gRPC, and event forwarding |
| Inference engine | Native gRPC request serving, scheduling, sampling, token generation, KV cache, and GPU execution |

## Container Packaging

The sidecar Dockerfile builds all four engine-specific sidecar executables into
one CPU-only image. Deployments select an engine by setting the container
`command`:

| Engine | Container command |
|---|---|
| vLLM | `dynamo-vllm-sidecar` |
| SGLang | `dynamo-sglang-sidecar` |
| TensorRT-LLM | `dynamo-trtllm-sidecar` |
| LPX | `dynamo-lpx-sidecar` |

The image's default entrypoint, `dynamo-sidecar`, maps the short names `vllm`,
`sglang`, `trtllm`, and `lpx` onto those executables. It is a convenience for ad-hoc
`docker run`; the deployment manifests override it with `command`. The inference
engine remains in a separate GPU container, so the sidecar image does not
include vLLM, SGLang, TensorRT-LLM, LPX engines, CUDA, or engine-specific Python
dependencies. The image runs as the non-root `dynamo` user with numeric user ID
`1000` and declares port `9090` for Dynamo system endpoints, so Kubernetes can
enforce `runAsNonRoot`.

The sidecar image is published to NGC for each release, starting with 1.6.0:

```bash
docker pull nvcr.io/nvidia/ai-dynamo/dynamo-sidecar:<tag>  # 1.6.0 or later
```

To build it from source instead, run from the repository root with the
[sidecar Dockerfile](https://github.com/ai-dynamo/dynamo/blob/main/lib/sidecar/Dockerfile):

```bash
docker build -f lib/sidecar/Dockerfile -t dynamo-sidecar:1.6.0-dev .
```

The native `dynamo-<engine>-sidecar` executables are only in the `dynamo-sidecar` image. The Dynamo runtime images (`vllm-runtime`, `sglang-runtime`, `tensorrtllm-runtime`) have the sidecars as Python modules only, so a `runtime` container that uses one of them runs the module with the same arguments. Prefer `dynamo-sidecar`: it holds only the sidecars, while a runtime image also carries an engine and CUDA. Use a runtime image when the node already pulls it for another component:

```yaml
initContainers:
- name: runtime
  image: nvcr.io/nvidia/ai-dynamo/sglang-runtime:<tag>
  command: [python3, -m, dynamo.sglang.sidecar]
  args: [--grpc-endpoint, 127.0.0.1:30001]
  restartPolicy: Always
```

If `runtime` runs a native executable from a runtime image, `kubectl describe pod` shows `exec: "dynamo-<engine>-sidecar": executable file not found in $PATH`.

## Pod Layout

The engine and sidecar share one worker pod. The engine is the `main`
container; the sidecar is a
[native sidecar](https://kubernetes.io/docs/concepts/workloads/pods/sidecar-containers/):
an init container named `runtime` with `restartPolicy: Always`, which requires
Kubernetes 1.29 or later. The two connect over loopback or a Unix socket.

```yaml
podTemplate:
  spec:
    initContainers:
    - name: runtime
      image: nvcr.io/nvidia/ai-dynamo/dynamo-sidecar:<tag>
      command: [dynamo-vllm-sidecar]
      args: [--grpc-endpoint, 127.0.0.1:30001]
      restartPolicy: Always
    containers:
    - name: main
      image: vllm/vllm-openai:<tag>
```

For deployment examples, see the
[SGLang guide](../../modular-components/backends/sglang/sidecar.md#deploy-on-kubernetes),
the [vLLM guide](../../modular-components/backends/vllm/sidecar.md#deploy-on-kubernetes),
and the [TensorRT-LLM guide](../../modular-components/backends/tensorrt-llm/sidecar.md#deploy-on-kubernetes).

Engine metrics stay in `main`. The platform chart's `dynamo-worker` `PodMonitor` scrapes them from any worker pod that declares a container port named `engine-http`; see [Scrape Engine Metrics in Sidecar Mode](../../../../kubernetes/operations/observability.mdx#scrape-engine-metrics-in-sidecar-mode) and [Engine Metrics](../../../../kubernetes/model-deployment/migrate-to-sidecar-backends.md#engine-metrics).

### Shared Files Between Engine and Sidecar

The sidecar loads the tokenizer and chat template itself. Where it finds them
depends on the engine:

- **vLLM and SGLang:** the sidecar uses the model and tokenizer paths the
  engine reports, such as its `--model-path` or a custom tokenizer path.
- **TensorRT-LLM:** the sidecar uses its own `--model-path`. Point it at the
  same model the engine serves.

With a Hugging Face model ID, each container downloads its own copy, so nothing
needs to be shared. With a local path, the `main` and `runtime` containers do
not share a filesystem: mount the volume that holds the files into both. Use the
same `mountPath` for vLLM and SGLang, since the sidecar opens the path the
engine reports. This example uses a PVC that already holds the model:

```yaml
podTemplate:
  spec:
    volumes:
    - name: model-files
      persistentVolumeClaim:
        claimName: <pvc-with-model>
    initContainers:
    - name: runtime
      volumeMounts:
      - name: model-files
        mountPath: /models
    containers:
    - name: main
      volumeMounts:
      - name: model-files
        mountPath: /models
```

## Migrating from In-Process Backends

To move an existing DynamoGraphDeployment from in-process workers to sidecars,
see [Migrate to Sidecar Backends](../../../../kubernetes/model-deployment/migrate-to-sidecar-backends.md).

## Topologies

Each engine page shows its single-node TP, multi-node TP, and multi-node DP
topologies:
[vLLM](../../modular-components/backends/vllm/sidecar.md#topologies),
[SGLang](../../modular-components/backends/sglang/sidecar.md#topologies),
[TensorRT-LLM](../../modular-components/backends/tensorrt-llm/sidecar.md#topologies).
