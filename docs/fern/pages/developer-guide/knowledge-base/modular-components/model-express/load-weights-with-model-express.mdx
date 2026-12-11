---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Load Weights with Model Express
subtitle: Start new vLLM and SGLang workers from a running replica's GPU memory, or stream weights from object storage
---

These steps hand a worker's weight loading to the Model Express loader. With peer-to-peer (P2P) transfer, the first replica loads from storage and every later replica copies the post-processed weights from a running replica's GPU memory over NIXL RDMA, so scale-out does not wait on storage. The same loader can stream a checkpoint from object storage with ModelStreamer. For how the loader chooses a path, see [How Model Express Works](how-model-express-works.md#weight-loading).

## Before You Begin

- A Model Express server with a Kubernetes or Redis metadata backend. See [Deploy Model Express](deploy-model-express-kubernetes.mdx).
- `MODEL_EXPRESS_URL` set on the workers, through the platform chart or the DGD's `spec.env`. The RDMA strategy is skipped without a server address.
- A Dynamo vLLM or SGLang runtime image. Both include the `modelexpress` package (0.7.0 on `main`). The TensorRT-LLM image does not, and Dynamo has no TensorRT-LLM integration for the Model Express loader.
- For P2P: GPU nodes on an RDMA fabric such as InfiniBand, RoCE, or AWS EFA, with the RDMA device plugin that exposes it to pods. The resource name, such as `rdma/ib`, depends on your cluster.
- The model's configuration and tokenizer files available to every worker, through a shared volume, the Model Express server, or the hub. P2P moves weight tensors only.

## Turn On Peer-to-Peer Transfer

<Steps>
  <Step title="Set the load format">

Add the Model Express load format to the worker's arguments. Every replica runs the same command; the loader decides whether to load from storage or from a peer.

<Tabs>
<Tab title="vLLM">

```yaml
          args:
          - --model
          - Qwen/Qwen3-32B
          - --load-format
          - modelexpress
```

`mx` is an alias for `modelexpress`. With either, Dynamo skips its own weight download for the worker and fetches only the configuration and tokenizer files.

</Tab>
<Tab title="SGLang">

```yaml
          args:
          - --model-path
          - Qwen/Qwen3-32B
          - --load-format
          - remote_instance
          - --remote-instance-weight-loader-backend
          - modelexpress
          - --modelexpress-config
          - '{"transport": "nixl"}'
```

`transport` is `nixl` or `transfer_engine` (Mooncake TransferEngine, weights only). With the `modelexpress` backend, Dynamo skips its own weight download for Hugging Face models; `ngc://` models are still downloaded first, because SGLang needs a local directory for them.

</Tab>
</Tabs>

  </Step>
  <Step title="Gate sources on worker health">

Add these to the worker container's `env`:

```yaml
          env:
          - name: MX_ARTIFACT_READY_URL
            value: http://127.0.0.1:9090/health
```

`9090` is the worker's system port (`DYN_SYSTEM_PORT`) in a DGD. With this set, a worker publishes itself as a P2P source only after its health endpoint reports ready, so no replica copies weights from a worker that is still warming up. Without it, a source is published as soon as its weights load.

The operator already sets `POD_NAME`, `POD_NAMESPACE`, and `POD_UID` on every pod. With the Kubernetes metadata backend and the server in the same namespace, the server uses them to delete a pod's source records when the pod is deleted.

  </Step>
  <Step title="Give the workers RDMA access">

Request the RDMA device and allow the process to pin GPU memory for registration:

```yaml
          resources:
            limits:
              nvidia.com/gpu: "4"
              rdma/ib: "4"
          securityContext:
            capabilities:
              add:
              - IPC_LOCK
```

Replace `rdma/ib` with your cluster's RDMA resource name. If a node has several NICs, set `MX_RDMA_NIC_PIN=auto` so each rank uses the NIC closest to its GPU.

  </Step>
  <Step title="Start one replica">

Apply the DGD with `replicas: 1` on the worker and wait for it to become ready. This replica finds no source, loads from storage, and publishes itself:

```bash
kubectl get dgd -n ${NAMESPACE} -w
```

  </Step>
  <Step title="Scale out">

Set the worker's `replicas` to `2` and apply the DGD again. The new replica finds the first one through the server and copies its weights.

  </Step>
  <Step title="Confirm the transfer">

Check the new worker's log:

```bash
kubectl logs -n ${NAMESPACE} <new-worker-pod> -c main | grep -E "Eligible loaders|Trying strategy|Transfer complete"
```

The log lists `rdma` among the eligible loaders, tries it first, and reports the transfer. For Qwen3-0.6B (vLLM, Model Express client 0.8.0):

```text
Eligible loaders: ['rdma', 'instant_tensor', 'default']
[Worker 0] Trying strategy: rdma
Transfer complete: 339 tensors, 1.20 GB in 1.32s (7.3 Gbps)
```

If it moves on to another strategy, see [Troubleshoot Model Express](troubleshoot-model-express.mdx).

  </Step>
</Steps>

## Also Transfer Compilation Caches

A new replica that copies weights still compiles its kernels from scratch. To copy compatible JIT caches (TorchInductor, Triton, DeepGEMM, FlashInfer and others) from the source as well, add `MX_ARTIFACT_TRANSFER=1` to the worker's `env`. This needs the defaults `MX_P2P_METADATA=1` and a Redis or Kubernetes metadata backend, writable cache directories in the worker, and `MX_ARTIFACT_READY_URL` as above, so a source publishes its caches only after warm-up. The caches can contain executable code: only enable this between workers you trust.

For disaggregated deployments, set `MX_ARTIFACT_COMPILE_CONFIG_DIGEST` to a different value on prefill and decode workers when their compile settings differ, so neither installs the other's caches.

## Stream Weights from Object Storage

ModelStreamer reads a safetensors checkpoint from object storage straight into GPU memory, with no copy on a volume first. Add these to the worker's `env`, with the same load format as above:

```yaml
          env:
          - name: MX_MODEL_URI
            value: s3://my-bucket/models/Qwen3-32B
```

- `MX_MODEL_URI` accepts `s3://`, `gs://`, and `az://` URIs, or an absolute local path. The prefix must contain the safetensors files and their index.
- Keep the Hugging Face name in `--model` or `--model-path`; it identifies the model and supplies the configuration and tokenizer. For SGLang, passing the object-storage URI as `--model-path` bypasses Model Express.
- Credentials come from the storage SDK's usual sources: for example `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` from a Secret, or workload identity.
- With tensor parallelism, the ranks split the reads between them (`MX_MS_DISTRIBUTED=1`, the default).

ModelStreamer alone does not need a Model Express server. Keep `MODEL_EXPRESS_URL` and the RDMA settings to make the first replica a P2P source for the rest.

## Related Topics

- [Verify and Monitor Model Express](verify-and-monitor-model-express.mdx)
- [Model Express Configuration Reference](model-express-reference.md)
- [Model Express Dynamo example](https://github.com/ai-dynamo/modelexpress/blob/v0.7.0/examples/dynamo_p2p_transfer_k8s/README.md): complete aggregated and disaggregated vLLM manifests
- [Using Model Express with SGLang](https://github.com/ai-dynamo/modelexpress/blob/v0.7.0/docs/SGLANG.md): transports and cache roots
