---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Deploy a Multinode Worker
subtitle: Run a worker across several pods with Grove and KAI Scheduler, and confirm its gang, ranks and readiness
---

A model that does not fit on one node's GPUs runs as one engine across several pods. This page deploys the repository's [`disagg-multinode.yaml`](https://github.com/ai-dynamo/dynamo/blob/main/examples/backends/vllm/deploy/disagg-multinode.yaml) example, a disaggregated vLLM graph whose prefill and decode workers each span two pods, and shows how to confirm that Grove started each worker as one unit. For the engine-side choices (tensor and pipeline parallelism, which backend flags to set), see [Deploy with DGD](../../../../kubernetes/model-deployment/deploy-with-dgd.md).

## Before You Begin

- The Dynamo platform with Grove and KAI Scheduler, installed as in [Multinode Orchestration](../../../../kubernetes/installation/multinode-orchestration.md). With LWS instead, the first and fourth steps differ; see [Choose Grove or LWS](choose-grove-or-lws.mdx).
- Four free GPUs. The operator does not add anti-affinity, so the two pods of one worker can share a node if it has room; add `affinity` to the pod template if they must not.
- An `hf-token-secret` Secret in the target namespace.
- A Dynamo vLLM runtime image. If its tag is not a Dynamo release version, set `runtimeVersionOverride` on every component.

## Deploy

<Steps>
<Step title="Check that Grove and KAI Scheduler are installed">

```bash
kubectl get crd podcliquesets.grove.io podgangs.scheduler.grove.io
kubectl get queues.scheduling.run.ai dynamo
```

Both CRDs and the `dynamo` queue must exist. The platform chart creates the queue when KAI integration is on; the operator refuses to render a Grove workload whose queue is missing.

</Step>
<Step title="Size each worker">

In the example, each worker has `multinode.nodeCount: 2`, one GPU per pod (`resources.limits["nvidia.com/gpu"]: "1"`), and `--tensor-parallel-size 2`. The rule is that `nodeCount` × GPUs per pod equals the engine's total GPUs, tensor parallel size × pipeline parallel size. The operator adds the multinode launch flags (`--nnodes`, `--node-rank`, `--master-addr`, `--master-port`, and `--headless` on the worker pod); do not set them yourself.

</Step>
<Step title="Apply the DGD">

From the root of the Dynamo repository:

```bash
export NAMESPACE=<namespace>
export DYNAMO_IMAGE=nvcr.io/nvidia/ai-dynamo/vllm-runtime:<version>

sed "s|my-registry/vllm-runtime:my-tag|${DYNAMO_IMAGE}|" \
  examples/backends/vllm/deploy/disagg-multinode.yaml | kubectl apply -n "$NAMESPACE" -f -
```

</Step>
<Step title="Check the Grove resources">

```bash
kubectl get pcs,pcsg,pclq,pg -n "$NAMESPACE"
```

Expect one PodCliqueSet `vllm-disagg`, two PodCliqueScalingGroups `vllm-disagg-0-decode` and `vllm-disagg-0-prefill`, a PodClique for the frontend and for each worker's leader (`-ldr`) and worker (`-wkr`) role, and the PodGangs that group them. [How a DGD Becomes Pods](how-a-dgd-becomes-pods.mdx#the-grove-mapping) explains each name.

</Step>
<Step title="Check the pods and where they landed">

```bash
kubectl get pods -n "$NAMESPACE" -l app.kubernetes.io/part-of=vllm-disagg -o wide
```

Expect five pods: the frontend, and a `-ldr` and `-wkr` pod for each of decode and prefill. While a gang waits for capacity, its pods show `SchedulingGated` or `Pending` together; none of a worker's pods should run while its partner is unscheduled. Worker pods show `Init` while their `wait-for-leader-mp` init container waits for the leader.

</Step>
<Step title="Check each pod's rank">

```bash
kubectl exec -n "$NAMESPACE" <decode-ldr-pod> -c main -- printenv DYNAMO_RANK DYNAMO_LEADER_ADDRESS
kubectl exec -n "$NAMESPACE" <decode-wkr-pod> -c main -- printenv DYNAMO_RANK DYNAMO_LEADER_ADDRESS
```

The leader reports rank `0` and the worker rank `1`; both report the same leader address.

</Step>
<Step title="Wait for the DGD to be ready">

```bash
kubectl wait dgd/vllm-disagg -n "$NAMESPACE" --for=condition=Ready --timeout=30m
kubectl get dgd vllm-disagg -n "$NAMESPACE" -o jsonpath='{range .status.components.*}{.componentKind}{" "}{.componentNames}{" ready="}{.readyReplicas}{"/"}{.replicas}{"\n"}{end}'
```

Each worker reports `PodCliqueScalingGroup` with `ready=1/1`: one complete two-pod worker. Then send a request through the frontend as in [Deploy with DGD](../../../../kubernetes/model-deployment/deploy-with-dgd.md).

</Step>
</Steps>

## Next Steps

- To add workers, raise `replicas`. Each replica is another complete two-pod worker and its own gang; see [Scale Worker Replicas](scale-worker-replicas.mdx).
- To keep each worker's pods inside one rack or NVLink domain, see [Pack Workers into a Topology Domain](pack-workers-into-a-topology-domain.mdx). Topology constraints are fixed at creation, so decide before you create the DGD.
- To give the leader and worker different images, resources or commands, use [role-specific pod templates](../../../../kubernetes/installation/multinode-orchestration.md#role-specific-pod-templates).

## Troubleshooting

- **Pods stay `SchedulingGated` or `Pending`.** The gang does not fit, or the queue or scheduler is wrong. See [Troubleshoot Orchestration](troubleshoot-orchestration.mdx#pods-stay-pending-or-schedulinggated).
- **The DGD fails with `no_multinode_orchestrator_available`.** The DGD is not on the Grove path and LWS is not installed. See [Choose Grove or LWS](choose-grove-or-lws.mdx).
- **A worker pod stays in `Init`.** It is waiting for the leader. Check the leader pod's logs first.
