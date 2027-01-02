<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Note to AI agents: keep this README minimal (intro, support matrix, launch example,
Kubernetes example, topologies). Do not edit it unless the user explicitly asks
you to.
-->

# SGLang sidecar

`dynamo-sglang-sidecar` connects a Dynamo worker to SGLang's Rust native gRPC
server. See the [sidecar overview](../README.md) for installation.

> [!TIP]
> For the best and latest support, use the upstream SGLang nightly image,
> which carries the latest gRPC server updates: [`lmsysorg/sglang:dev`](https://hub.docker.com/r/lmsysorg/sglang/tags?name=dev).

## Support matrix

| Feature | Supported |
|---------|-----------|
| Aggregated | Yes |
| Disaggregated | Yes |
| KV routing | Yes |
| Kubernetes multinode tensor parallelism (TP) | Yes |
| Attention DP (`--attn-dp-size N`) | Yes, one sidecar per node |
| Replica DP (`--dp-size N`) | Aggregated and decode; SGLang's Rust server rejects it for prefill |
| Image, video, and audio input | Yes, as URLs |
| Standalone encoder selected by Dynamo (`--route-to-encoder`) | Aggregated language worker only, on an SGLang build with sgl-project/sglang#51754 (see [support notes](../SUPPORT_NOTES.md#sglang)) |
| Native encoder disaggregation (E/PD, `--language-only` with `--encoder-urls`) | No; without `--route-to-encoder` the sidecar refuses to start when every listener's native HTTP port is ready and `/server_info` reports `language_only: true`. It starts anyway if `/server_info` is unreadable or an HTTP port is absent (see [support notes](../SUPPORT_NOTES.md#sglang)) |

SGLang's Rust server runs one listener per DP rank: listener `k` on a node
binds `--port + k` and `--grpc-port + k`, so keep the two ports at least the
node's listener count apart. One sidecar per node serves all of the node's
listeners as one worker, with `--grpc-connections` connections
to each.

See [support notes](../SUPPORT_NOTES.md#sglang) for feature restrictions and operational limits.

> [!WARNING]
> SGLang's Rust server downloads `http://` and `https://` media URLs itself, from
> any host, including `127.0.0.1` and its own HTTP API. It does not support
> `--allowed-media-domains`, so limit the engine's network access instead, for
> example with a Kubernetes NetworkPolicy.

## Run locally

See [`launch/`](launch/) for all topologies. For example, aggregated serving on
one GPU:

```bash
export DYN_DISCOVERY_BACKEND=file   # single host: no etcd or NATS needed
lib/sidecar/sglang/launch/agg.sh
```

The scripts start SGLang with `SGLANG_RUST_SERVER=1`.

Configure engine HTTP and gRPC ports with the indexed
`DYN_ENGINE_HTTP_PORT{N}` and `DYN_ENGINE_GRPC_PORT{N}` variables where
supported, or with the launcher-specific variables listed in its `--help`,
such as `SGLANG_HTTP_PORT` and `SGLANG_GRPC_PORT` for `agg.sh`. The engine
and sidecar share these settings.
Before starting workers, the launchers compare their local HTTP, gRPC, ZMQ
publisher and fixed sidecar system port ranges. For SGLang YAML settings, pass
`--config PATH`. Explicit SGLang arguments take precedence over YAML settings.

In a second terminal:

```bash
curl -s localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-0.6B","messages":[{"role":"user","content":"Hello"}],"max_tokens":32}'
```

## Deploy on Kubernetes

Before applying, replace each `<tag>` in the manifest: on the Dynamo images (`dynamo-frontend`, [`dynamo-sidecar`](../README.md#docker)) with a Dynamo release, and on the SGLang image with a release that meets the [protocol version requirements](../../../docs/fern/pages/reference/general/compatibility.mdx#sidecar-protocol-versions). The `hf-token-secret` references are optional; create the Secret only for gated or private models.

See [`deploy/`](deploy/) for all manifests. For example, aggregated serving:

```bash
# Optional for gated or private models:
kubectl create secret generic hf-token-secret -n <namespace> \
  --from-literal=HF_TOKEN=<your-hf-token>
kubectl apply -f lib/sidecar/sglang/deploy/agg.yaml -n <namespace>
kubectl port-forward -n <namespace> svc/sglang-sidecar-agg-frontend 8000:8000
```

Multinode deployments use complete `leader` and `worker` role PodTemplates. See
[`multinode_tp.yaml`](deploy/multinode_tp.yaml), [`multinode_dp.yaml`](deploy/multinode_dp.yaml),
and the [SGLang sidecar guide](https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/sg-lang/sidecar#deploy-on-kubernetes).

### Kubernetes manifest notes

The examples use an engine-primary layout: SGLang runs as the `main` container
and `dynamo-sglang-sidecar` runs as a restartable `runtime` init container.
Those reserved names activate operator sidecar behavior. SGLang native gRPC
requires SGLang's Rust server (`SGLANG_RUST_SERVER=1`) from SGLang v0.5.23 or
later. [sgl-project/sglang#45859](https://github.com/sgl-project/sglang/pull/45859)
is optional; without it, an EAGLE engine gets no token budget and the sidecar
treats `--allow-auto-truncate` and `--skip-tokenizer-init` as off.
SGLang can alternatively load the sidecar in-process with
`--sidecar dynamo.sglang.sidecar`, which also works with `SGLANG_RUST_SERVER=1`.

Aggregated serving uses loopback between the engine and sidecar. Disaggregated
serving binds SGLang to the pod network so decode workers can reach prefill's
bootstrap server, which the Rust server serves on its HTTP port; the prefill
sidecar auto-detects and advertises its pod IP. For KV routing, the sidecar
subscribes to the ZMQ endpoints SGLang reports in its discovery metadata.
Restrict pod-network gRPC, HTTP, and ZMQ ports with NetworkPolicy.

Disaggregated serving requires an SGLang image with NIXL/UCX support, RDMA
devices, `IPC_LOCK`, and shared memory. Tune UCX for the deployment fabric.
Keep the model, served model name, and tensor parallelism consistent across
prefill and decode; KV routing also requires a consistent page size.

## Topologies

The frontend reaches each sidecar over Dynamo's request, discovery, and event
planes; the sidecar reaches the engine over its native gRPC API. Dashed arrows
carry KV events.

### Single-Node TP

One engine on one node, with one sidecar.

![On one node, a request reaches the SGLang tensor-parallel ranks through the Dynamo Sidecar. The Dynamo Frontend sends requests over the request plane to the sidecar.](../../../docs/fern/assets/img/sidecar-sglang-single-node-tp.svg)

### Multi-Node TP

One engine spans two nodes. Only the leader node has a sidecar; the follower
node holds the remaining TP ranks.

![When one SGLang engine spans two nodes with tensor parallelism, only the leader node runs a Dynamo Sidecar. The Dynamo Frontend sends requests over the request plane to the sidecar on Node 0.](../../../docs/fern/assets/img/sidecar-sglang-multinode-tp.svg)

### Multi-Node DP

Attention DP across two nodes, with one sidecar per node (shown with DP=4, two ranks per node).

![With attention DP across two nodes, each node runs one Dynamo Sidecar that registers that node's DP ranks and calls its own SGLang listeners.](../../../docs/fern/assets/img/sidecar-sglang-multinode-dp.svg)
