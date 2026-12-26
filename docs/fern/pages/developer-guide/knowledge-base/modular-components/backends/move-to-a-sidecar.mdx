---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Move an Engine to a Sidecar
subtitle: Replace an in-process worker with the engine's own server and a Dynamo sidecar, keeping the frontend and routing
---

A [sidecar engine](../../concepts/system-architecture/sidecar-backends.mdx) runs the stock vLLM, SGLang, or TensorRT-LLM server in its own container, with a CPU-only Dynamo sidecar beside it. Moving to one changes only the worker: the frontend, the router, and the API that clients call stay the same. This page maps an in-process worker onto a sidecar worker and moves a Kubernetes deployment over.

## Check What You Keep

A sidecar does not yet cover every in-process feature. Before you move, check the [Engine Support Matrix](../../concepts/system-architecture/sidecar-backends.mdx#engine-support-matrix) for each feature the deployment uses. In particular, sidecars do not support the SLA-based planner, and GPU Memory Service, checkpoint and restore, and shadow-engine failover need separate integration; the operator rejects sidecar mode combined with them.

## Map the Worker

| In-process worker | Sidecar worker |
| --- | --- |
| One container, `main`, runs `python3 -m dynamo.<engine>` from a Dynamo runtime image | `main` runs the engine's own serve command from the engine's image; a `runtime` init container with `restartPolicy: Always` runs the sidecar from the `dynamo-sidecar` image |
| Engine arguments go to the Dynamo worker | Engine arguments go to the engine's serve command |
| `--disaggregation-mode prefill` or `decode` on the worker | vLLM and TensorRT-LLM: `--disaggregation-mode` on the sidecar, and the engine keeps its KV transfer settings. SGLang: `--disaggregation-mode` and `--disaggregation-transfer-backend` stay on the engine |
| The operator infers the engine from the worker command | Set `spec.backendFramework` to `vllm`, `sglang`, or `trtllm` |
| Dynamo health probes on `main` | Dynamo probes go on `runtime`; `main` carries the engine's own gRPC health probes |

The engine and the sidecar meet on the engine's gRPC port, `30001` in every example. The commands below use the sidecar module from the `ai-dynamo` wheel; in the `dynamo-sidecar` image the same sidecar is the `dynamo-<engine>-sidecar` executable. Each engine's serve command:

<Tabs>
<Tab title="vLLM">

```bash
# In-process
python3 -m dynamo.vllm --model Qwen/Qwen3-0.6B

# Sidecar: vLLM's native gRPC server, and the sidecar
VLLM_USE_RUST_FRONTEND=1 vllm serve Qwen/Qwen3-0.6B --host 0.0.0.0 --grpc-port 30001 --reasoning-parser none
python3 -m dynamo.vllm.sidecar --grpc-endpoint 127.0.0.1:30001
```

`vllm serve` starts the `vllm-rs` gRPC server from vLLM v0.32.0; on an older release, run `vllm-rs serve` with the same arguments. Engine arguments such as `--block-size` and `--kv-events-config` go on the same command.

</Tab>
<Tab title="SGLang">

```bash
# In-process
python3 -m dynamo.sglang --model-path Qwen/Qwen3-0.6B

# Sidecar: SGLang's Rust server, and the sidecar
SGLANG_RUST_SERVER=1 python3 -m sglang.launch_server --model-path Qwen/Qwen3-0.6B \
  --host 127.0.0.1 --port 30000 --grpc-port 30001 --incremental-streaming-output
python3 -m dynamo.sglang.sidecar --grpc-endpoint 127.0.0.1:30001
```

For KV routing, add `--page-size 16 --kv-events-config '{"publisher":"zmq","endpoint":"tcp://*:5557","topic":""}'` to the engine; the sidecar subscribes to the endpoints SGLang reports.

</Tab>
<Tab title="TensorRT-LLM">

```bash
# In-process
python3 -m dynamo.trtllm --model-path Qwen/Qwen3-0.6B

# Sidecar: TensorRT-LLM's OpenEngine gRPC server, and the sidecar
python3 -m tensorrt_llm.commands.serve Qwen/Qwen3-0.6B --grpc --grpc-protocol openengine \
  --host 127.0.0.1 --port 30001 --max_seq_len 4096 --extra_llm_api_options config.yaml
python3 -m dynamo.trtllm.sidecar --grpc-endpoint 127.0.0.1:30001 \
  --model-path Qwen/Qwen3-0.6B --context-length 4096
```

Move the settings from the in-process worker's `--extra-engine-args` YAML into `config.yaml`. Add `guided_decoding_backend: xgrammar` to it so a required or named `tool_choice` is enforced. For KV routing, the engine also needs `--openengine-enable-load-metrics` and `kv_events_config` in the YAML; see [`agg_kv_router.yaml`](https://github.com/ai-dynamo/dynamo/blob/main/lib/sidecar/trtllm/deploy/agg_kv_router.yaml).

</Tab>
</Tabs>

## Move a Kubernetes Deployment

Setting `spec.backendFramework` on an existing DynamoGraphDeployment (DGD) counts as changing it, and the field is immutable by default. The steps below put the sidecar worker in a new DGD, run it beside the old one, check it, then remove the old one. This works with every operator version and keeps the old deployment serving until the new one is ready.

From operator v1.8.0, you can instead change the field in place by adding the `nvidia.com/enable-backend-framework-change: "true"` annotation (**Experimental.**). The workers roll out as a new generation. Admission still rejects the change for a DGD with a Planner, a multinode component, checkpoint, failover, or GPU Memory Service; see [Change the backend framework](../../../../reference/kubernetes-api/dynamo-graph-deployment.mdx#change-the-backend-framework).

<Steps>
<Step title="Write the new DGD">

Copy the old DGD under a new name. Keep the frontend component as it is, set `spec.backendFramework`, and replace the worker component with a sidecar worker. Start from the aggregated manifest for your engine in [Deploy with a Sidecar Engine](../../../../kubernetes/model-deployment/deploy-with-a-sidecar-engine.mdx), which has the engine image, probes, and sidecar for each engine. For vLLM the worker becomes:

```yaml
spec:
  backendFramework: vllm
  components:
  - name: worker
    type: worker
    replicas: 1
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
          # startupProbe, readinessProbe, and livenessProbe: grpc on port 30001,
          # copied from lib/sidecar/vllm/deploy/agg.yaml
          env:
          - name: VLLM_USE_RUST_FRONTEND
            value: '1'
          resources:
            limits:
              nvidia.com/gpu: '1'
          command: [vllm, serve, Qwen/Qwen3-0.6B]
          args: [--host, 0.0.0.0, --grpc-port, '30001', --reasoning-parser, none]
```

</Step>
<Step title="Apply it beside the old DGD">

```bash
kubectl apply -n <namespace> -f <new-dgd>.yaml
kubectl wait --for=condition=Ready dgd/<new-dgd-name> -n <namespace> --timeout=900s
```

The old DGD keeps serving while the new one starts.

</Step>
<Step title="Verify the new deployment">

Send requests through the new frontend Service, `<new-dgd-name>-frontend`, and run the checks in [Verify a Worker Registered](verify-a-worker.mdx):

```bash
kubectl port-forward -n <namespace> svc/<new-dgd-name>-frontend 8000:8000 &
curl -s localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-0.6B","messages":[{"role":"user","content":"Hello"}],"max_tokens":32}'
```

</Step>
<Step title="Move traffic and remove the old DGD">

Point clients, or your ingress, at the new frontend Service. Then delete the old DGD:

```bash
kubectl delete dgd <old-dgd-name> -n <namespace>
```

</Step>
</Steps>

## Move a Local Deployment

On one machine, stop the in-process worker and start the engine and the sidecar in its place. The launch scripts in [Deploy with a Sidecar Engine locally](../../../../cli/model-deployment/deploy-with-a-sidecar-engine.mdx) start both, with the frontend, for each topology.

## Related

- [Sidecar Engines](../../concepts/system-architecture/sidecar-backends.mdx): architecture, support, and topologies.
- [Switch Engines](switch-engines.mdx): change from one engine to another.
- [Troubleshoot Worker Startup](troubleshoot-worker-startup.mdx)
