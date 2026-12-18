---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Note to AI agents: keep this page minimal (intro, launch example, Kubernetes
# example, topologies). Do not edit it unless the user explicitly asks.
title: SGLang Sidecar
subtitle: Run Dynamo beside SGLang's Rust server through native gRPC.
---

`dynamo-sglang-sidecar` connects a Dynamo worker to SGLang's Rust server
(`SGLANG_RUST_SERVER=1`, SGLang v0.5.23 or later) through its native gRPC
service, `sglang.api.v1`. See
[Sidecar Backends](../../../concepts/system-architecture/sidecar-backends.md)
for the architecture.

<Tip>
For the best and latest support, use the upstream SGLang nightly image,
which carries the latest gRPC server updates: [`lmsysorg/sglang:dev`](https://hub.docker.com/r/lmsysorg/sglang/tags?name=dev).
</Tip>

## Launch Locally

See [`lib/sidecar/sglang/launch/`](https://github.com/ai-dynamo/dynamo/tree/v1.8.0/lib/sidecar/sglang/launch)
for all topologies. For example, aggregated serving on one GPU:

```bash
export DYN_DISCOVERY_BACKEND=file   # single host: no etcd or NATS needed
./lib/sidecar/sglang/launch/agg.sh
```

The scripts start SGLang with `SGLANG_RUST_SERVER=1`.

In a second terminal:

```bash
curl -s localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-0.6B","messages":[{"role":"user","content":"Hello"}],"max_tokens":32}'
```

## Deploy on Kubernetes

See [`lib/sidecar/sglang/deploy/`](https://github.com/ai-dynamo/dynamo/tree/v1.8.0/lib/sidecar/sglang/deploy)
for all manifests. For example, aggregated serving:

Before applying, replace each `<tag>` in the manifest: on the Dynamo images (`dynamo-frontend`, [`dynamo-sidecar`](../../../concepts/system-architecture/sidecar-backends.md#container-packaging)) with a Dynamo release, and on the SGLang image with a release that meets the [protocol version requirements](../../../../../../pages-dev/reference/general/compatibility.mdx#sidecar-protocol-versions). Create the `hf-token-secret` Secret that the manifest reads.

```bash
kubectl create secret generic hf-token-secret -n <namespace> \
  --from-literal=HF_TOKEN=<your-hf-token>
kubectl apply -f lib/sidecar/sglang/deploy/agg.yaml -n <namespace>
kubectl port-forward -n <namespace> svc/sglang-sidecar-agg-frontend 8000:8000
```

For multinode, see the [TP example](https://github.com/ai-dynamo/dynamo/blob/v1.8.0/lib/sidecar/sglang/deploy/multinode_tp.yaml) and the [attention-DP example](https://github.com/ai-dynamo/dynamo/blob/v1.8.0/lib/sidecar/sglang/deploy/multinode_dp.yaml).

## Topologies

The frontend reaches each sidecar over Dynamo's request, discovery, and event
planes; the sidecar reaches the engine over its native gRPC API. Dashed arrows
carry KV events.

### Single-Node TP

One engine on one node, with one sidecar.

![On one node, a request reaches the SGLang tensor-parallel ranks through the Dynamo Sidecar. The Dynamo Frontend sends requests over the request plane to the sidecar.](../../../../../../assets/img/sidecar-sglang-single-node-tp.svg)

### Multi-Node TP

One engine spans two nodes. Only the leader node has a sidecar; the follower
node holds the remaining TP ranks.

![When one SGLang engine spans two nodes with tensor parallelism, only the leader node runs a Dynamo Sidecar. The Dynamo Frontend sends requests over the request plane to the sidecar on Node 0.](../../../../../../assets/img/sidecar-sglang-multinode-tp.svg)

### Multi-Node DP

Attention DP across two nodes, with one sidecar per node (shown with DP=4, two ranks per node).

![With attention DP across two nodes, each node runs one Dynamo Sidecar that registers that node's DP ranks and calls its own SGLang listeners.](../../../../../../assets/img/sidecar-sglang-multinode-dp.svg)
