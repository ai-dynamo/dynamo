---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Set Up Shadow Engine Failover
subtitle: Keep a standby engine on the same GPUs so a failed worker comes back without loading its weights again
---

**Experimental.** Shadow engine failover runs a second, standby engine next to each active engine. Both map the same model weights from the [GPU Memory Service](../../modular-components/model-express/gpu-memory-service.md) (GMS), so the weights sit in GPU memory once. The standby stays paused until the active engine dies; then it takes the GPUs, wakes, and registers with discovery, without reading the weights from storage. This page deploys failover for a vLLM worker on Kubernetes and checks that the standby takes over.

Failover does not keep in-flight requests or the KV cache. Requests that were running on the failed engine are retried only if the frontend has [request migration](../../../../kubernetes/fault-tolerance/request-migration.md) on, and the new engine starts with an empty cache.

## Requirements

- Kubernetes 1.34 or newer with Dynamic Resource Allocation (DRA) enabled, and the NVIDIA GPU DRA driver. GMS replaces the worker's GPU request with a DRA `ResourceClaim` so the engines and the GMS server share the GPUs. Check that the driver's device class exists:

  ```bash
  kubectl get deviceclasses
  ```

- The Dynamo platform installed. See [Install Dynamo](../../../../kubernetes/installation/install-dynamo.md). The `InterPod` layout used below also needs Grove: install the platform with `global.grove.install=true`, or with `global.grove.enabled=true` if Grove is already installed. Without it, the operator rejects the DGD.
- An in-process vLLM worker. A component in [sidecar](../system-architecture/sidecar-backends.mdx) mode cannot enable GMS or failover.

## Choose a Layout

`experimental.failover.mode` must match `experimental.gpuMemoryService.mode`:

| Mode | What the operator creates |
|---|---|
| `IntraPod` (default) | One worker pod with the GMS server and two engine containers, `engine-0` and `engine-1`. The DGD needs the annotation `nvidia.com/dynamo-kube-discovery-mode: container`, so each engine container registers on its own. |
| `InterPod` | Per rank, a GMS weight-server pod and two engine pods that share the GPUs through DRA. The engine pods race for a lock; the winner serves and the other is the standby. Use it for multinode workers. |

Without a [Dynamo Snapshot](../../modular-components/model-express/dynamo-snapshot.md) checkpoint, both engines start from cold, and failover supports only vLLM. With a checkpoint, `IntraPod` failover restores both engines from it and supports vLLM and SGLang on one node.

## Deploy

<Steps>
<Step title="Turn on migration in the frontend">

Set `DYN_MIGRATION_LIMIT` on the frontend component, so requests interrupted by the failover are retried on a live worker. See [Request Migration](../../../../kubernetes/fault-tolerance/request-migration.md).

</Step>
<Step title="Add failover to the worker">

Start from [`gms-failover.yaml`](https://github.com/ai-dynamo/dynamo/blob/main/examples/backends/vllm/deploy/gms-failover.yaml) and set the image to your release. The worker component carries both settings, and the DGD carries the discovery annotation:

```yaml
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  annotations:
    nvidia.com/dynamo-kube-discovery-mode: container
  name: llm-serving-mn
spec:
  backendFramework: vllm
  components:
  - name: agg
    type: worker
    replicas: 1
    experimental:
      failover:
        mode: InterPod
        numShadows: 1
      gpuMemoryService:
        mode: InterPod
    podTemplate:
      spec:
        containers:
        - name: main
          image: nvcr.io/nvidia/ai-dynamo/vllm-runtime:<version>
          command: [python3, -m, dynamo.vllm]
          args: [--model, Qwen/Qwen3-0.6B, --enforce-eager, --gpu-memory-utilization, "0.85"]
          envFrom:
          - secretRef:
              name: hf-token-secret
          resources:
            limits:
              nvidia.com/gpu: "1"
```

The operator creates exactly one standby per engine; `numShadows` is reserved for later use. The GPU limit tells the operator how many GPUs to claim through DRA. The example file also has a multinode variant, commented out.

</Step>
<Step title="Apply it and wait">

```bash
kubectl apply -n ${NAMESPACE} -f gms-failover.yaml
kubectl wait --for=condition=Ready dgd/llm-serving-mn -n ${NAMESPACE} --timeout=20m
kubectl get pods -n ${NAMESPACE} -l nvidia.com/dynamo-graph-deployment-name=llm-serving-mn
```

With `InterPod`, the list shows a GMS weight-server pod and two engine pods for the `agg` component, plus the frontend.

</Step>
</Steps>

## Check Which Engine Is Active

Each engine reports its failover state on its system `/metrics` port (9090 by default):

```bash
kubectl exec -n ${NAMESPACE} <engine-pod> -- curl -s localhost:9090/metrics \
  | grep '^dynamo_component_engine_failover_state'
```

The gauge is 1 for one `state` label: `active` on the serving engine and `standby` on the other. The standby's log shows that it is waiting:

```text
[Shadow] Engine paused, startup probe now passing, waiting for lock
```

## Test a Failover

<Steps>
<Step title="Stop the active engine">

Send a few streaming requests, then delete the active engine's pod without a grace period:

```bash
kubectl delete pod -n ${NAMESPACE} <active-engine-pod> --grace-period=0 --force
```

This applies to the `InterPod` layout deployed above. With `IntraPod`, both engines and the GMS server share one pod, so deleting it removes the standby too; stop only the active engine container's process instead.

</Step>
<Step title="Watch the standby take over">

```bash
kubectl logs -n ${NAMESPACE} <standby-engine-pod> -f | grep '\[Shadow\]'
```

```text
[Shadow] Lock acquired, waking engine
[Shadow] Engine awake, registering with discovery
```

The engine's `dynamo_component_engine_failover_switch_attempts_total` and `dynamo_component_engine_failover_switch_success_total` counters each rise by one, and `dynamo_component_engine_failover_last_state_duration_seconds{state="waking"}` is how long the switch took. Startup acquires the lock without contention and is not counted.

</Step>
<Step title="Confirm the requests finished">

With migration on, the streams that were running on the failed engine finish on a live engine, and the frontend's `dynamo_frontend_model_migration_total` rises by that number. [Test Fault Handling on Kubernetes](test-fault-handling-on-kubernetes.mdx) shows how to read it.

</Step>
</Steps>

## Related Topics

- [GPU Memory Service](../../modular-components/model-express/gpu-memory-service.md): how GMS shares weights between processes.
- [Fault Tolerance Overview](../../../../kubernetes/fault-tolerance/introduction.md): the other recovery mechanisms and when to use each.
- [Request Migration](../../../../kubernetes/fault-tolerance/request-migration.md): retry interrupted requests on another worker.
