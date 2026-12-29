---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: In-Process and Sidecar Engines
subtitle: Run an engine inside the Dynamo worker, or as a stock server beside a Dynamo sidecar
---

An engine connects to Dynamo in one of two ways: in-process, where the Dynamo worker and the engine share one process, or as a sidecar, where the engine runs as its own stock server and a CPU-only Dynamo sidecar runs beside it. Both get the same frontend, routing, and disaggregated serving. This page compares the two, then explains how a sidecar works and how to run one.

## Two Ways to Run an Engine

### In-Process Backend

**Integrated** (default). The Dynamo worker and the engine run in one process. All Dynamo features are available. Start with the engine's page under Engines: [vLLM](../../modular-components/backends/vllm/overview.md), [SGLang](../../modular-components/backends/sglang/overview.md), or [TensorRT-LLM](../../modular-components/backends/tensorrt-llm/overview.md).

### Sidecar

A stock engine server runs beside a CPU-only Dynamo sidecar, and the request plane calls the engine's native gRPC API. It keeps the engine's own serve interface but does not yet cover every Dynamo feature. Sidecars ship for vLLM, SGLang, and TensorRT-LLM.

### Which to Choose

| | In-process engine | Sidecar engine |
| --- | --- | --- |
| How the engine runs | Inside the Dynamo worker process | Its own stock server, with a CPU-only Dynamo sidecar beside it in the same pod |
| Engine interface | Engine arguments passed through the Dynamo worker | The engine's own serve command and arguments |
| Dependencies | Dynamo and the engine share one Python environment | Dynamo and engine dependencies stay in separate processes and images |
| Text generation, tool calling, disaggregated serving, KV-aware routing | Supported | Supported on all three engines |
| SLA-based planner and autoscaling | Supported | Not yet |
| GPU Memory Service, checkpoint and restore | Supported where the engine supports them | Require separate integration |
| Observability: metrics, logs, and tracing | Supported | Limited |
| Feature coverage | Every Dynamo feature | See the [support matrix](#engine-support-matrix) for each engine |

Choose an in-process engine when you need the planner, fast startup with GPU Memory Service or Snapshot, or the widest feature set. Choose a sidecar when you want to run the engine exactly as it ships, with its own serve command, and keep its dependencies out of Dynamo's.

## Sidecar Engines

A sidecar lets you run vLLM, SGLang, or TensorRT-LLM exactly as the engine ships, with its own serve command and image, and still get Dynamo's frontend, routing, and disaggregated serving. A Dynamo sidecar runs beside the inference engine process. It registers the
engine with Dynamo discovery, forwards engine events into the Dynamo event
plane, and serves requests from the Dynamo frontend by calling the engine's
native gRPC API.

To run one, see [Deploy with a Sidecar Engine on Kubernetes](../../../../kubernetes/model-deployment/deploy-with-a-sidecar-engine.mdx) or [locally](../../../../cli/model-deployment/deploy-with-a-sidecar-engine.mdx). To move an existing in-process deployment, see [Move an Engine to a Sidecar](../../modular-components/backends/move-to-a-sidecar.mdx).

## Engine Support Matrix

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

## Engine Requirements

Each engine needs a build whose native gRPC server matches the sidecar. For the best and latest support, use the upstream nightly image of the engine, which carries the latest gRPC server updates.

<Tabs>
<Tab title="vLLM">

`dynamo-vllm-sidecar` connects a Dynamo worker to vLLM's native gRPC server
(`vllm-rs`).

Nightly image: [`vllm/vllm-openai:nightly`](https://hub.docker.com/r/vllm/vllm-openai/tags?name=nightly).

</Tab>
<Tab title="SGLang">

`dynamo-sglang-sidecar` connects a Dynamo worker to SGLang's Rust server
(`SGLANG_RUST_SERVER=1`, SGLang v0.5.23 or later) through its native gRPC
service, `sglang.api.v1`.

Nightly image: [`lmsysorg/sglang:dev`](https://hub.docker.com/r/lmsysorg/sglang/tags?name=dev).

</Tab>
<Tab title="TensorRT-LLM">

`dynamo-trtllm-sidecar` connects a Dynamo worker to TensorRT-LLM's OpenEngine
gRPC server.

Nightly builds are the `nvcr.io/nvidia/tensorrt-llm/release:<version>.dev<date>` tags on
[NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/tensorrt-llm/containers/release/-).
The standalone sidecar examples and the deployment manifests are validated with
`nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc6.dev202612040007`. Use it as the
TensorRT-LLM `<tag>` in the manifests.
For image encoder disaggregation (E+PD and E+P+D), see the
[EPD launch guide](https://github.com/ai-dynamo/dynamo/blob/main/lib/sidecar/trtllm/launch/epd.md).

</Tab>
</Tabs>

## Protocol Versions

Each sidecar talks to its engine through a public, versioned gRPC contract:
[`vllm-proto`](https://crates.io/crates/vllm-proto) for vLLM,
[`sglang-api-types`](https://crates.io/crates/sglang-api-types) for SGLang, and
[`openengine`](https://crates.io/crates/openengine) for TensorRT-LLM. For the
version each Dynamo and engine release speaks, see
[Sidecar Protocol Versions](../../../../reference/general/compatibility.mdx#sidecar-protocol-versions).

## Architecture

![A client sends OpenAI-compatible HTTP to the frontend, which tokenizes, routes, and sends token IDs over the request plane to the Dynamo Sidecar. The sidecar and the inference engine (vLLM, SGLang or TensorRT-LLM on GPU) run in one worker, on the same host or in one Kubernetes pod. The sidecar calls the engine over its native gRPC API and streams results back. The engine publishes KV events over ZMQ to the sidecar, which forwards them through the event plane to the frontend's router. The sidecar registers its model card in discovery, and the frontend watches discovery.](../../../../../assets/img/sidecar-architecture.svg)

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

The sidecar Dockerfile builds all five engine-specific sidecar executables into
one CPU-only image. Deployments select an engine by setting the container
`command`:

| Engine | Container command |
|---|---|
| vLLM | `dynamo-vllm-sidecar` |
| SGLang | `dynamo-sglang-sidecar` |
| TensorRT-LLM | `dynamo-trtllm-sidecar` |
| Triton | `dynamo-triton-sidecar` |
| LPX | `dynamo-lpx-sidecar` |

The image's default entrypoint, `dynamo-sidecar`, maps the short names `vllm`,
`sglang`, `trtllm`, `triton`, and `lpx` onto those executables. It is a convenience for ad-hoc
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

The sidecars also ship in the `ai-dynamo` wheel as Python modules (`python -m dynamo.vllm.sidecar`, `dynamo.sglang.sidecar`, and `dynamo.trtllm.sidecar`). The local launch scripts use them when the native executable is not on `PATH`.

The native `dynamo-<engine>-sidecar` executables are only in the `dynamo-sidecar` image. The Dynamo runtime images (`vllm-runtime`, `sglang-runtime`, `tensorrtllm-runtime`) have the Python modules only, so a `runtime` container that uses one of them runs the module with the same arguments. Prefer `dynamo-sidecar`: it holds only the sidecars, while a runtime image also carries an engine and CUDA. Use a runtime image when the node already pulls it for another component:

```yaml
initContainers:
- name: runtime
  image: nvcr.io/nvidia/ai-dynamo/sglang-runtime:<tag>
  command: [python3, -m, dynamo.sglang.sidecar]
  args: [--grpc-endpoint, 127.0.0.1:30001]
  restartPolicy: Always
```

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

The operator's rules for this layout are in [Dynamo Sidecar Mode](../../../../reference/kubernetes-api/dynamo-component-deployment.mdx#dynamo-sidecar-mode).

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

## Launch Locally

Each engine has launch scripts for aggregated and disaggregated serving, with and without KV routing; SGLang also has multinode scripts. For example, aggregated serving on one GPU:

<Tabs>
<Tab title="vLLM">

See [`lib/sidecar/vllm/launch/`](https://github.com/ai-dynamo/dynamo/tree/main/lib/sidecar/vllm/launch)
for every script.

```bash
export DYN_DISCOVERY_BACKEND=file   # single host: no etcd or NATS needed
./lib/sidecar/vllm/launch/agg.sh
```

</Tab>
<Tab title="SGLang">

See [`lib/sidecar/sglang/launch/`](https://github.com/ai-dynamo/dynamo/tree/main/lib/sidecar/sglang/launch)
for every script.

```bash
export DYN_DISCOVERY_BACKEND=file   # single host: no etcd or NATS needed
./lib/sidecar/sglang/launch/agg.sh
```

The scripts start SGLang with `SGLANG_RUST_SERVER=1`.

</Tab>
<Tab title="TensorRT-LLM">

See [`lib/sidecar/trtllm/launch/`](https://github.com/ai-dynamo/dynamo/tree/main/lib/sidecar/trtllm/launch)
for every script.

```bash
export DYN_DISCOVERY_BACKEND=file   # single host: no etcd or NATS needed
./lib/sidecar/trtllm/launch/agg.sh
```

</Tab>
</Tabs>

In a second terminal:

```bash
curl -s localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-0.6B","messages":[{"role":"user","content":"Hello"}],"max_tokens":32}'
```

The full procedure, with KV routing and disaggregated serving, is in [Deploy with a Sidecar Engine locally](../../../../cli/model-deployment/deploy-with-a-sidecar-engine.mdx).

## Deploy on Kubernetes

Each engine has manifests for aggregated, disaggregated, and multinode serving; SGLang and TensorRT-LLM also have KV router manifests. For example, aggregated serving:

<Tabs>
<Tab title="vLLM">

See [`lib/sidecar/vllm/deploy/`](https://github.com/ai-dynamo/dynamo/tree/main/lib/sidecar/vllm/deploy)
for all manifests.

Before applying, replace each `<tag>` in the manifest: on the Dynamo images (`dynamo-frontend`, [`dynamo-sidecar`](#container-packaging)) with a Dynamo release, and on the vLLM image with a release that meets the [protocol version requirements](../../../../reference/general/compatibility.mdx#sidecar-protocol-versions).

```bash
kubectl apply -f lib/sidecar/vllm/deploy/agg.yaml -n <namespace>
kubectl port-forward -n <namespace> svc/vllm-sidecar-agg-frontend 8000:8000
```

For multinode, see the [TP example](https://github.com/ai-dynamo/dynamo/blob/main/lib/sidecar/vllm/deploy/multinode_tp.yaml) and the [DP example](https://github.com/ai-dynamo/dynamo/blob/main/lib/sidecar/vllm/deploy/multinode_dp.yaml).

</Tab>
<Tab title="SGLang">

See [`lib/sidecar/sglang/deploy/`](https://github.com/ai-dynamo/dynamo/tree/main/lib/sidecar/sglang/deploy)
for all manifests.

Before applying, replace each `<tag>` in the manifest: on the Dynamo images (`dynamo-frontend`, [`dynamo-sidecar`](#container-packaging)) with a Dynamo release, and on the SGLang image with a release that meets the [protocol version requirements](../../../../reference/general/compatibility.mdx#sidecar-protocol-versions). Create the `hf-token-secret` Secret that the manifest reads.

```bash
kubectl create secret generic hf-token-secret -n <namespace> \
  --from-literal=HF_TOKEN=<your-hf-token>
kubectl apply -f lib/sidecar/sglang/deploy/agg.yaml -n <namespace>
kubectl port-forward -n <namespace> svc/sglang-sidecar-agg-frontend 8000:8000
```

For multinode, see the [TP example](https://github.com/ai-dynamo/dynamo/blob/main/lib/sidecar/sglang/deploy/multinode_tp.yaml) and the [attention-DP example](https://github.com/ai-dynamo/dynamo/blob/main/lib/sidecar/sglang/deploy/multinode_dp.yaml).

</Tab>
<Tab title="TensorRT-LLM">

See [`lib/sidecar/trtllm/deploy/`](https://github.com/ai-dynamo/dynamo/tree/main/lib/sidecar/trtllm/deploy)
for all manifests.

Before applying, replace each `<tag>` in the manifest: on the Dynamo images (`dynamo-frontend`, [`dynamo-sidecar`](#container-packaging)) with a Dynamo release, and on the TensorRT-LLM image with a release that meets the [protocol version requirements](../../../../reference/general/compatibility.mdx#sidecar-protocol-versions). Create the `hf-token-secret` Secret that the manifests read.

```bash
kubectl create secret generic hf-token-secret -n <namespace> \
  --from-literal=HF_TOKEN=<your-hf-token>
kubectl apply -f lib/sidecar/trtllm/deploy/agg.yaml -n <namespace>
kubectl port-forward -n <namespace> svc/trtllm-sidecar-agg-frontend 8000:8000
```

For multinode, see the [TP example](https://github.com/ai-dynamo/dynamo/blob/main/lib/sidecar/trtllm/deploy/multinode_tp.yaml) and the [attention-DP example](https://github.com/ai-dynamo/dynamo/blob/main/lib/sidecar/trtllm/deploy/multinode_dp.yaml).

</Tab>
</Tabs>

The full procedure, with KV routing and disaggregated serving, is in [Deploy with a Sidecar Engine on Kubernetes](../../../../kubernetes/model-deployment/deploy-with-a-sidecar-engine.mdx).

## Migrate from an In-Process Engine

To move an existing DynamoGraphDeployment from in-process workers to sidecars, see [Migrate to Sidecar Backends](../../../../kubernetes/model-deployment/migrate-to-sidecar-backends.md).

## Topologies

Each engine runs in three topologies: single-node TP, multi-node TP, and multi-node DP.

<Tabs>
<Tab title="vLLM">

The frontend reaches each sidecar over Dynamo's request, discovery, and event
planes; the sidecar reaches the engine over its native gRPC API. Dashed arrows
carry KV events.

### Single-Node TP

One engine on one node, with one sidecar.

![On one node, a request reaches the vLLM tensor-parallel ranks through the Dynamo Sidecar. The Dynamo Frontend sends requests over the request plane to the sidecar.](../../../../../assets/img/sidecar-vllm-single-node-tp.svg)

### Multi-Node TP

One engine spans two nodes. Only the leader node has a sidecar; the follower
node holds the remaining TP ranks.

![When one vLLM engine spans two nodes with tensor parallelism, only the leader node runs a Dynamo Sidecar. The Dynamo Frontend sends requests over the request plane to the sidecar on Node 0.](../../../../../assets/img/sidecar-vllm-multinode-tp.svg)

### Multi-Node DP

Hybrid DP load balancing: each node runs vLLM for its local DP ranks plus a
sidecar that serves requests. The frontend routes to either node.

![vLLM hybrid data parallelism across two nodes. The Dynamo Frontend router picks a DP rank and sends requests over the request plane to the Dynamo Sidecar on the node that owns that rank: node 0 serves DP ranks 0-1 and node 1 serves DP ranks 2-3.](../../../../../assets/img/sidecar-vllm-multinode-dp.svg)

</Tab>
<Tab title="SGLang">

The frontend reaches each sidecar over Dynamo's request, discovery, and event
planes; the sidecar reaches the engine over its native gRPC API. Dashed arrows
carry KV events.

### Single-Node TP

One engine on one node, with one sidecar.

![On one node, the frontend sends requests over the request plane to the Dynamo Sidecar. The sidecar calls SGLang, which holds the tensor-parallel ranks, over native gRPC and streams results back. SGLang and the sidecar run in one worker, on the same host or in one Kubernetes pod. SGLang publishes KV events over ZMQ to the sidecar, which forwards them to the frontend.](../../../../../assets/img/sidecar-sglang-single-node-tp.svg)

### Multi-Node TP

One engine spans two nodes. Only the leader node has a sidecar; the follower
node holds the remaining TP ranks.

![One SGLang engine spans two nodes with tensor parallelism, and only the leader node runs a Dynamo Sidecar. The frontend sends requests over the request plane to the sidecar on node 0, which calls SGLang on node 0 over native gRPC and streams results back. SGLang on node 1 holds the remaining tensor-parallel ranks, exchanges TP collectives with node 0, and has no sidecar. KV events flow from SGLang to the sidecar over ZMQ and on to the frontend.](../../../../../assets/img/sidecar-sglang-multinode-tp.svg)

### Multi-Node DP

Attention DP across two nodes, with one sidecar per node (shown with DP=4, two ranks per node).

![SGLang attention data parallelism across two nodes, with one Dynamo Sidecar per node, shown with DP 4. The frontend's router picks a worker, and with KV routing a DP rank, and sends requests over the request plane to either node's sidecar. The node 0 sidecar registers DP ranks 0-1 and the node 1 sidecar DP ranks 2-3; each calls the SGLang listener of the request's rank on its own node over native gRPC and relays its node's KV events (ZMQ) to the frontend. SGLang on both nodes runs collectives across nodes; neither node dispatches requests to the other.](../../../../../assets/img/sidecar-sglang-multinode-dp.svg)

</Tab>
<Tab title="TensorRT-LLM">

The frontend sends inference requests to each engine's leader sidecar, which forwards them to OpenEngine over gRPC and polls routing load for all attention-DP ranks. Each sidecar discovers its node's KV event sources through OpenEngine and relays local KV events through Dynamo's event plane. Follower sidecars do not serve inference requests.

### Single-Node TP

One engine on one node, with one sidecar.

![On one node, a request reaches the TensorRT-LLM tensor-parallel ranks through the Dynamo Sidecar. The Dynamo Frontend sends requests over the request plane to the sidecar.](../../../../../assets/img/sidecar-trtllm-single-node-tp.svg)

### Multi-Node TP

One engine spans two nodes. Only the leader node has a sidecar; the follower
node holds the remaining TP ranks.

![When one TensorRT-LLM engine spans two nodes with tensor parallelism, only the leader node runs a Dynamo Sidecar. The Dynamo Frontend sends requests over the request plane to the sidecar on Node 0.](../../../../../assets/img/sidecar-trtllm-multinode-tp.svg)

### Multi-Node DP

Every rank publishes KV events on its own node. The leader sidecar registers all ranks and serves requests; a worker sidecar relays its node-local events without serving. The sidecar forwards the selected attention-DP rank to OpenEngine for KV-aware routing when the engine has more than one attention-DP rank. For single-rank engines, it omits the redundant rank hint and does not synthesize a conversation ID for anonymous requests. Explicit session IDs are preserved.

<Warning>
For multi-rank engines with conversation affinity enabled, OpenEngine currently requires a conversation ID with a rank hint. The sidecar supplies a request-scoped ID when the client provides no session. With KVCM2 `block_reuse_config.policy: per_conversation`, those one-shot IDs can retain conversation state until cache reset or engine restart, causing host memory to grow with anonymous request count. Avoid this combination for sustained anonymous traffic until TensorRT-LLM accepts rank hints without conversation IDs or bounds retained conversation state.
</Warning>

![TensorRT-LLM data parallelism across two nodes. Only the leader sidecar serves requests: the Dynamo Frontend router picks a DP rank and sends requests over the request plane to the node 0 Dynamo Sidecar, which registers DP ranks 0-3 and calls its local TensorRT-LLM over native gRPC. The node 1 follower sidecar relays only its local KV events.](../../../../../assets/img/sidecar-trtllm-multinode-dp.svg)

</Tab>
</Tabs>
