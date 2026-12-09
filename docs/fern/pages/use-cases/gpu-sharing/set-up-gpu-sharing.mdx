---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Set Up GPU Sharing on Kubernetes
subtitle: Install GPU fractions or HAMi, then deploy two Dynamo models onto one GPU, each with its own share
---

This guide installs a GPU sharing stack on a Kubernetes cluster, then deploys two Qwen3-4B models, each in its own DynamoGraphDeployment (DGD), onto one GPU, with each worker getting half of the GPU. Along the way it explains every field that gives a worker its share, so you can apply the same fields to your own models.

Two stacks are covered, one per tab:

- **GPU fractions:** KAI-Scheduler places each worker on a share of a GPU, and CUDA Multi-Process Service (MPS) v3 enforces that share. The models run at the same time, each capped at its share of the SMs and memory.
- **HAMi:** HAMi caps each worker's memory and a percentage of compute, and HAMi-core enforces the compute share by time-slicing kernel launches.

<Warning>
GPU fractions is experimental. It depends on KAI-Scheduler and node agents built from pull requests that are not yet merged upstream, and on NVIDIA driver r615 or newer. Pin the commits below, validate in a staging cluster, and keep a dedicated-GPU or MIG fallback.
</Warning>

<details>
<summary>Why GPU fractions needs MPS v3 and driver r615</summary>

GPU fractions gives every model its own share of a GPU. When KAI-Scheduler places a pod, the node agent creates an MPS namespace for that pod on the GPU's MPS server, sets the pod's limits there, and gives the pod only that namespace's pipe directory. Namespaces, and one named server per GPU, are new in the MPS v3 interface, which ships with driver r615 and CUDA 13.4.

Three properties of v3 make this work. Each namespace has its own limits, so a model at 20% and a model at 50% share one GPU at the sizes they need. The limits live on the server, not in the pod's environment, so a model can lower them for itself but can't raise them, apart from one known issue with per-GPU memory entries, listed under [Check for Silent Limit Failures](#check-for-silent-limit-failures). And each GPU has its own server, so a problem with one GPU's server affects only the pods on that GPU. The older v2 interface takes each client's limits from its own environment, and its Kubernetes integration, the NVIDIA device plugin's MPS mode, only offers equal-sized shares.

</details>

## Check the Prerequisites

Check that your nodes meet the requirements of the stack you plan to use before you install anything. Fixing a node that fails them can mean changing its driver or the GPU Operator, which restarts GPU pods.

<Tabs>
  <Tab title="GPU Fractions">

    **On every GPU node:**

    1. **NVIDIA driver r615 or newer (CUDA 13.4),** for MPS v3 namespaces. This is not the GPU Operator's default driver, so pin it. Check that every GPU reports `615` or newer:

       ```bash title="Command"
       nvidia-smi --query-gpu=driver_version --format=csv,noheader
       ```

       ```text title="Example output"
       615.71.09
       ```

    2. **NVIDIA GPU Operator v26.7.1 or newer.** Its container toolkit turns the memory cap into a driver-enforced limit. Check that the `CHART` column shows `v26.7.1` or newer:

       ```bash title="Command"
       helm list -n gpu-operator --time-format 2006-01-02
       ```

       ```text title="Example output"
       NAME          NAMESPACE     REVISION  UPDATED     STATUS    CHART                 APP VERSION
       gpu-operator  gpu-operator  1         2026-11-20  deployed  gpu-operator-v26.7.1  v26.7.1
       ```

    3. **containerd 2.0 or newer with NRI enabled, or CRI-O with NRI.** `fractiond` is an NRI plugin. Without NRI, nothing is injected into containers. Check that the socket exists (`No such file or directory` means NRI is off):

       ```bash title="Command"
       sudo ls -l /var/run/nri/nri.sock
       ```

       ```text title="Example output"
       srw-rw---- 1 root root 0 Nov 20 10:05 /var/run/nri/nri.sock
       ```

    4. **The `nvidia.com/gpu.present=true` and `nvidia.com/gpu.memory` node labels.** The node agents select GPU nodes by the first label, and the scheduler reads each GPU's memory from the second. GPU Feature Discovery, part of the GPU Operator, sets both. Check that every GPU node shows `true` and a memory size in MiB:

       ```bash title="Command"
       kubectl get nodes -L nvidia.com/gpu.present,nvidia.com/gpu.memory
       ```

       ```text title="Example output"
       NAME         STATUS   ROLES    AGE   VERSION   GPU.PRESENT   GPU.MEMORY
       gpu-node-1   Ready    <none>   14d   v1.33.4   true          97887
       ```

    5. **The `nvidia` RuntimeClass.** GPU pods and KAI's reservation pod need the driver libraries. Check that it exists:

       ```bash title="Command"
       kubectl get runtimeclass nvidia
       ```

       ```text title="Example output"
       NAME     HANDLER   AGE
       nvidia   nvidia    14d
       ```

    6. **`nvidia-fabricmanager`, on NVLink and NVSwitch systems such as HGX.** Required for multi-GPU nodes; match the driver branch. Check that it is active:

       ```bash title="Command"
       systemctl is-active nvidia-fabricmanager
       ```

       ```text title="Example output"
       active
       ```

    With a GPU Operator-managed driver, pin the version when you install or upgrade the operator:

    ```bash
    helm repo add nvidia https://helm.ngc.nvidia.com/nvidia
    helm upgrade --install gpu-operator nvidia/gpu-operator \
      -n gpu-operator --create-namespace \
      --version v26.7.1 \
      --set driver.version=615.71.09
    ```

    **On your build machine:** Docker with `buildx`, GNU `make`, `helm` 3.x or 4.x, `git`, Go on your `PATH`, and a container registry you can push to and your cluster can pull from.

    **On your workstation:** `kubectl` and `helm`, with cluster-admin. The charts create CRDs, ClusterRoles, and PriorityClasses.

  </Tab>
  <Tab title="HAMi">

    - **HAMi chart:** 2.11.0 or newer
    - **Kubernetes:** 1.23 or newer
    - **NVIDIA driver:** 440 or newer
    - **NVIDIA Container Toolkit:** from the [GPU Operator](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/getting-started.html) v26.3.3, or installed on the host
    - **Helm:** 3.0 or newer

    The driver must also support the GPU and the workload's CUDA version. Follow [HAMi's NVIDIA node guide](https://project-hami.io/docs/installation/prerequisites) when the driver or Toolkit is installed on the host instead of by the GPU Operator.

  </Tab>
</Tabs>

## Prepare the Cluster

These steps are the same for both stacks. The commands use the manifests and scripts in [`examples/gpu-sharing`](https://github.com/ai-dynamo/dynamo/tree/main/examples/gpu-sharing), and were written for an A100 40GB; the memory step in each tab shows what to change for other GPUs.

Start in the root of a checkout of the Dynamo repository. Change into `examples/gpu-sharing`, record it so later steps can return to it, and choose the namespace for the models. The scripts read `NAMESPACE`, and every command on this page uses it:

```bash
cd examples/gpu-sharing
export EXAMPLES="$PWD"
export NAMESPACE=default
```

Pick a GPU node with at least one free GPU. Every later step uses it:

```bash
kubectl get nodes -L nvidia.com/gpu.product,nvidia.com/gpu.count
export GPU_NODE=<node-name>
```

Install the Dynamo platform:

```bash
common/install-dynamo-platform.sh
```

The script installs the `dynamo-platform` Helm chart, version 1.4.2, into the `dynamo-system` namespace, with etcd and NATS. The DGDs in this guide pin `vllm-runtime:1.3.0`, the image the [benchmark](benchmark-gpu-fractions.mdx) was measured with, so your results compare with its numbers. They use etcd for discovery: with the platform's default Kubernetes-based discovery, the 1.3.0 frontend never lists the model. For other ways to install the platform, see [Install Dynamo](../../kubernetes/installation/install-dynamo.md).

Download the model to the GPU node:

```bash
NODE_NAME="$GPU_NODE" common/download-model.sh
```

A Kubernetes Job on `$GPU_NODE` downloads `Qwen/Qwen3-4B` at a pinned revision into the `hostPath` cache `/opt/hf-cache`. Set `HF_TOKEN` if your Hugging Face account needs one.

## Install and Deploy

Pick the tab for the stack you plan to use.

<Tabs>
  <Tab title="GPU Fractions">
    GPU fractions needs two components on your cluster. KAI-Scheduler places each pod on a share of a GPU, and kai-gpu-fractioning runs the node agents that give each pod its own MPS namespace:

    | Component | What it does | Source |
    |---|---|---|
    | KAI-Scheduler | Tracks each GPU's free compute as well as its memory, picks a GPU for each fractional pod, and records the GPU and the share on the pod | [KAI-Scheduler#2368](https://github.com/kai-scheduler/KAI-Scheduler/pull/2368) at `44d1d0a966465c69b1fd0d24b40b9a1ebb73699e` |
    | gpu-fractioning | Node agents. `mpsd` runs the MPS control daemon and creates one namespace per container, `fractiond` (an NRI plugin) gives each container its namespace and memory cap, and `metricsd` exports metrics | [gpu-fractioning#147](https://github.com/kai-scheduler/gpu-fractioning/pull/147) at `af0544e4dbd1d8e03ca14fc1e06d6265fabed99b` |

    ![KAI-Scheduler is the orchestrator: it picks a GPU and a share for each pod. kai-gpu-fractioning runs the per-node infrastructure on every GPU node: mpsd runs the MPS server, fractiond gives each container its MPS namespace and memory cap, and metricsd exports metrics. Pods A and B each run on half of one GPU.](../../../assets/img/gpu-sharing-install-architecture.svg)

    The two are a matched pair: the scheduler writes annotations that only this node agent reads. Build and install both from the commits above, and don't mix either with an upstream release.

    <Steps>
    <Step title="Build and push the images" id="fractions-build-and-push-the-images">

    Set your registry and one tag for both builds. The tag names both commits, so the pairing is recorded. Every later step uses these variables:

    ```bash
    export REGISTRY=registry.example.com/team/kai-fork   # a registry you can push to
    export TAG=smshare-44d1d0a-af0544e
    ```

    <details>
    <summary>Build the KAI-Scheduler and gpu-fractioning images</summary>

    Clone both repositories at their pinned commits:

    ```bash
    mkdir -p ~/kai-forks && cd ~/kai-forks

    git clone https://github.com/kai-scheduler/KAI-Scheduler.git
    git -C KAI-Scheduler fetch origin pull/2368/head
    git -C KAI-Scheduler checkout 44d1d0a966465c69b1fd0d24b40b9a1ebb73699e

    git clone https://github.com/kai-scheduler/gpu-fractioning.git kai-gpu-fractioning
    git -C kai-gpu-fractioning fetch origin pull/147/head
    git -C kai-gpu-fractioning checkout af0544e4dbd1d8e03ca14fc1e06d6265fabed99b
    ```

    Build and push the four node-agent images:

    ```bash
    cd kai-gpu-fractioning
    make docker-build docker-push \
      DOCKER_REPO_BASE="$REGISTRY/kai-gpu-fractioning" \
      VERSION="$TAG"
    cd ..
    ```

    Build and push the fifteen scheduler images. `make push` is only an alias in this Makefile, so pushing comes from the `--push` argument:

    ```bash
    cd KAI-Scheduler
    make build \
      DOCKER_REPO_BASE="$REGISTRY/kai-scheduler" \
      DOCKER_TAG="$TAG" \
      DOCKER_BUILDX_ADDITIONAL_ARGS=--push
    cd ..
    ```

    Confirm that every image reached the registry:

    ```bash
    for svc in operator mpsd fractiond metricsd; do
      docker buildx imagetools inspect "$REGISTRY/kai-gpu-fractioning/$svc:$TAG" >/dev/null \
        && echo "ok   kai-gpu-fractioning/$svc" || echo "MISSING kai-gpu-fractioning/$svc"
    done

    for svc in podgrouper scheduler binder resourcereservation snapshot-tool scalingpod \
        nodescaleadjuster podgroupcontroller queuecontroller fairshare-simulator admission \
        operator time-based-fairshare-simulator numa-placement-exporter helm-hooks; do
      docker buildx imagetools inspect "$REGISTRY/kai-scheduler/$svc:$TAG" >/dev/null \
        && echo "ok   kai-scheduler/$svc" || echo "MISSING kai-scheduler/$svc"
    done
    ```

    Every line must print `ok`. The [full build guide](https://github.com/ai-dynamo/dynamo/blob/main/examples/gpu-sharing/docs/build-gpu-fractioning-forks.md#step-2-build-and-push-the-images) covers multi-architecture builds and `buildx` builder problems.

    </details>

    <Warning>
    Always pass an explicit tag. Both charts fall back to their own app version when a tag is empty, so a forgotten tag deploys the wrong code without failing.
    </Warning>

    </Step>
    <Step title="Install KAI-Scheduler" id="fractions-install-kai-scheduler">

    ```bash
    cd ~/kai-forks/KAI-Scheduler
    helm dependency build ./deployments/kai-scheduler

    helm upgrade --install kai-scheduler ./deployments/kai-scheduler \
      -n kai-scheduler --create-namespace \
      --set global.gpuSharingMode=NvFractions \
      --set global.registry="$REGISTRY/kai-scheduler" \
      --set global.tag="$TAG" \
      --set binder.runtimeClassName=nvidia
    cd "$EXAMPLES"
    ```

    - `global.gpuSharingMode=NvFractions` turns on GPU fractions. The value is case-sensitive.
    - `binder.runtimeClassName=nvidia` lets KAI's GPU reservation pod load NVML. Without it, every fractional pod stays `Pending`.
    - Leave `global.nvFractions.set` at its default, `false`. Setting it installs the upstream node agents instead of your build.
    - If your registry needs credentials, create a pull secret in the scheduler's namespace and in the agents' namespace before you install either chart, then add `--set 'global.imagePullSecrets[0].name=regcred'` to the command above. The agents chart takes its own setting, in the next step:

      ```bash
      for ns in kai-scheduler gpu-fractioning; do
        kubectl create namespace "$ns" --dry-run=client -o yaml | kubectl apply -f -
        kubectl -n "$ns" create secret docker-registry regcred \
          --docker-server=<registry> --docker-username=<user> --docker-password=<token>
      done
      ```

    Wait for the scheduler, then check that every deployment runs your image:

    ```bash
    kubectl -n kai-scheduler wait --for=condition=Available deploy --all --timeout=300s
    kubectl -n kai-scheduler get deploy \
      -o jsonpath='{range .items[*]}{.metadata.name}{"\t"}{.spec.template.spec.containers[0].image}{"\n"}{end}'
    ```

    Every image must show your `$REGISTRY` and `$TAG`. Until the next step is done, `kai-config` reports `GpuFractioningConfig not found`, which is expected.

    </Step>
    <Step title="Install the GPU fractioning agents" id="fractions-install-the-gpu-fractioning-agents">

    ```bash
    cd ~/kai-forks/kai-gpu-fractioning
    helm upgrade --install gpu-fractioning ./operator/charts \
      -n gpu-fractioning --create-namespace \
      --set images.operator.repository="$REGISTRY/kai-gpu-fractioning/operator" \
      --set images.fractiond.repository="$REGISTRY/kai-gpu-fractioning/fractiond" \
      --set images.metricsd.repository="$REGISTRY/kai-gpu-fractioning/metricsd" \
      --set images.mpsd.repository="$REGISTRY/kai-gpu-fractioning/mpsd" \
      --set images.operator.tag="$TAG" \
      --set images.fractiond.tag="$TAG" \
      --set images.metricsd.tag="$TAG" \
      --set images.mpsd.tag="$TAG"
    cd "$EXAMPLES"
    ```

    Add a value if your cluster needs it:

    | Situation | Add |
    |---|---|
    | k3s or RKE2 | `--set fractioningAgent.criSocketPath=/run/k3s/containerd/containerd.sock` |
    | More than 16 GPUs on a node | `--set mpsDaemon.resources.limits.memory=<larger>`, about 50 MiB per GPU |
    | Private registry | `--set 'imagePullSecrets[0].name=regcred'`, with the secret from the previous step |
    | MicroK8s | The socket paths in the [full build guide](https://github.com/ai-dynamo/dynamo/blob/main/examples/gpu-sharing/docs/build-gpu-fractioning-forks.md#step-4-install-kai-gpu-fractioning) |

    Wait for the operator and the DaemonSets it creates, then check that every GPU node is ready:

    ```bash
    kubectl -n gpu-fractioning wait --for=condition=Available deploy --all --timeout=300s
    sleep 15
    kubectl -n gpu-fractioning rollout status ds --timeout=300s
    kubectl get nodes -o jsonpath='{range .items[*]}{.metadata.name}{"\t"}{.status.conditions[?(@.type=="gpu-fractioning.nvidia.com/Ready")].status}{"\n"}{end}'
    ```

    Every GPU node reports `True`. Then confirm that MPS started in multi-user mode, so pods can run as any non-root user:

    ```bash
    kubectl -n gpu-fractioning logs ds/gpu-fractioning-mpsd | grep -E "multiuser|active thread percentage"
    ```

    Expect `Adding server 'shared' [multiuser enabled]`, and a line that caps the `default` namespace at 10%. That cap is a safety net for a pod that reaches the server instead of its own namespace.

    </Step>
    <Step title="Run the smoke test" id="run-the-smoke-test">

    Start two idle pods that each ask for half a GPU:

    ```bash
    for n in a b; do
    cat <<EOF | kubectl apply -f -
    apiVersion: v1
    kind: Pod
    metadata:
      name: fraction-smoke-$n
      labels:
        kai.scheduler/queue: default-queue
      annotations:
        gpu-fraction: "0.5"
        nvidia.com/container.main.gpu-compute.mode: sm-sharing
    spec:
      schedulerName: kai-scheduler
      runtimeClassName: nvidia
      restartPolicy: Never
      securityContext:
        runAsNonRoot: true
        runAsUser: 1000
      containers:
      - name: main
        image: nvidia/cuda:13.3.1-base-ubuntu24.04
        command: ["sleep", "3600"]
        securityContext:
          allowPrivilegeEscalation: false
          capabilities:
            drop: ["ALL"]
    EOF
    done

    kubectl wait --for=condition=Ready pod/fraction-smoke-a pod/fraction-smoke-b --timeout=180s
    ```

    The container must be named `main`, because the `gpu-compute.mode` annotation names the container it applies to. The chart creates `default-queue` for you.

    Run three checks:

    ```bash title="Command"
    # 1. Which GPU each pod got, and the share and memory the scheduler recorded
    for n in a b; do
      kubectl get pod fraction-smoke-$n -o jsonpath='{.metadata.annotations}' \
        | grep -o '"nvidia\.com/[^"]*":"[^"]*"' | sort -u
    done

    # 2. What the node agent gave the container
    kubectl exec fraction-smoke-a -- env | grep -E 'CUDA_MPS|NVIDIA_VISIBLE_DEVICES'

    # 3. What the MPS server on the smoke pods' node enforces
    SMOKE_NODE=$(kubectl get pod fraction-smoke-a -o jsonpath='{.spec.nodeName}')
    MPSD_POD=$(kubectl -n gpu-fractioning get pods -l app.kubernetes.io/component=mpsd \
      --field-selector spec.nodeName="$SMOKE_NODE" -o name)
    kubectl -n gpu-fractioning exec "$MPSD_POD" -- \
      nvidia-cuda-mps-control -p 3 namespace list --server=shared
    ```

    All three must pass:

    1. **Both pods share one GPU.** Each pod shows a `gpu-compute.portion` and a `gpu-memory.request`, and both show the same `gpus.devices` GPU UUID. An empty UUID means the scheduler and node agent don't match.

       ```text title="Example output" {4,8}
       "nvidia.com/container.main.gpu-compute.mode":"sm-sharing"
       "nvidia.com/container.main.gpu-compute.portion":"0.5"
       "nvidia.com/container.main.gpu-memory.request":"48431Mi"
       "nvidia.com/container.main.gpus.devices":"GPU-cc97390c-c189-71f5-1bb7-5b0af481fa0d"
       "nvidia.com/container.main.gpu-compute.mode":"sm-sharing"
       "nvidia.com/container.main.gpu-compute.portion":"0.5"
       "nvidia.com/container.main.gpu-memory.request":"48431Mi"
       "nvidia.com/container.main.gpus.devices":"GPU-cc97390c-c189-71f5-1bb7-5b0af481fa0d"
       ```

    2. **The container got its share and memory cap.** `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` is `50`, and `CUDA_MPS_PINNED_DEVICE_MEM_LIMIT` is `0=<N>M`, where N is half of the GPU's memory in MiB after a 1 GiB reserve for the MPS server. On a 97,887 MiB GPU, N is 48431.

       ```text title="Example output (excerpt)"
       CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50
       CUDA_MPS_PINNED_DEVICE_MEM_LIMIT=0=48431M
       NVIDIA_VISIBLE_DEVICES=GPU-cc97390c-c189-71f5-1bb7-5b0af481fa0d
       ```

    3. **The MPS server enforces the shares.** Two `kai_*` namespaces show `50.00` active thread percentage, plus `default` at `10.00`.

       ```text title="Example output"
       NAME             SERVER   SERVER STATUS  PINNED MEMORY LIMIT  ACTIVE THREAD PERCENTAGE
       kai_1cd8e3e4...  shared   Ready          unlimited            50.00
       kai_e0f55779...  shared   Ready          unlimited            50.00
       default          shared   Ready          unlimited            10.00
       ```

    Delete the pods:

    ```bash
    kubectl delete pod fraction-smoke-a fraction-smoke-b
    ```

    <Warning>
    Keep `runAsNonRoot: true` on every fractional pod. In multi-user mode the MPS server is owned by root, and a pod running as root can raise its own share or delete a neighbor's namespace. Enforce it with Pod Security Admission or a policy engine.
    </Warning>

    </Step>
    <Step title="Request a share for each worker" id="fractions-request-a-share">

    A worker asks for its share with a label, two annotations, and three fields on its pod template. This is the worker of each DGD this guide deploys:

    ```yaml {6,8-9,11-12,14}
    - name: worker
      type: worker
      podTemplate:
        metadata:
          labels:
            kai.scheduler/queue: default-queue
          annotations:
            gpu-fraction: "0.5"
            nvidia.com/container.main.gpu-compute.mode: sm-sharing
        spec:
          schedulerName: kai-scheduler
          runtimeClassName: nvidia
          securityContext:
            runAsNonRoot: true
            runAsUser: 1000
          containers:
            - name: main
              # ... the vLLM worker command, with no nvidia.com/gpu resource
    ```

    | Field | What it does |
    |---|---|
    | `kai.scheduler/queue` | Puts the pod in a KAI queue. Every fractional pod needs one, and the chart creates `default-queue` |
    | `gpu-fraction: "0.5"` | Asks for half of one GPU's memory, after a 1 GiB reserve for the MPS server. The compute share follows the memory share |
    | `nvidia.com/container.main.gpu-compute.mode: sm-sharing` | Runs the container in its own MPS namespace, so it runs at the same time as its neighbors, capped at its compute share. `main` is the container's name |
    | `schedulerName: kai-scheduler` | Hands the pod to KAI-Scheduler instead of the default scheduler |
    | `runtimeClassName: nvidia` | Gives the container the driver libraries |
    | `runAsNonRoot: true` | Stops the pod from raising its own share. A root container can change any MPS namespace on the GPU |

    Leave out `nvidia.com/gpu`: KAI rejects a pod that asks for both a fraction and a whole GPU.

    To give a model more compute than memory, or the reverse, ask for each one on its own instead of `gpu-fraction`. This form comes from the [pinned KAI-Scheduler pull request](https://github.com/kai-scheduler/KAI-Scheduler/pull/2368):

    ```yaml
    annotations:
      nvidia.com/container.main.gpu-compute.mode: sm-sharing
      nvidia.com/container.main.gpu-compute.request: "0.3"
      nvidia.com/container.main.gpu-memory.request: "24576Mi"
    ```

    Use the values you worked out in [Size Model's Share of a GPU](size-model-share.mdx).

    </Step>
    <Step title="Set the engine's memory setting" id="fractions-set-the-engines-memory-setting">

    The engine sees the GPU's full memory as its total, not its cap. Set vLLM's `--gpu-memory-utilization` to a fraction that fits under the cap:

    ```text
    --gpu-memory-utilization  ≤  memory cap ÷ GPU memory
    ```

    On an A100 40GB, half the GPU is a 19,968 MiB cap, so the DGDs in this tab set `--gpu-memory-utilization 0.40`, about 15.8 GiB. On another GPU, recompute it. The next step shows where to change it.

    </Step>
    <Step title="Deploy two models onto one GPU" id="fractions-deploy-two-models">

    [`kai-gpu-fractions/gen-dgds.sh`](https://github.com/ai-dynamo/dynamo/blob/main/examples/gpu-sharing/kai-gpu-fractions/gen-dgds.sh) renders one DGD per model, each with a frontend and the worker from the request step. Render two and apply them:

    ```bash
    NUM_MODELS=2 NODE_NAME="$GPU_NODE" kai-gpu-fractions/gen-dgds.sh | kubectl apply -f -
    kubectl get dgd -n "$NAMESPACE" -w      # wait until qwen3-4b-01 and qwen3-4b-02 are Ready
    ```

    For a GPU other than an A100 40GB, render to a file first, change `"0.40"` after `--gpu-memory-utilization` to your value, and apply the file.

    While the DGDs start, this is what happens to each worker:

    1. KAI-Scheduler finds a GPU with half its compute and half its memory free, and records the GPU and the share on the pod. Both workers fit on one GPU, so the scheduler packs them together.
    2. On that node, `mpsd` creates an MPS namespace for the pod on the GPU's MPS server, capped at 50% of the SMs.
    3. When the container starts, `fractiond` mounts only that namespace's pipe directory into it, and sets its memory cap.
    4. vLLM starts as an MPS client of that namespace, and runs under its limits.

    To change a worker later, don't edit the running DGD; see [Resize or Update a Model](#resize-or-update-a-model).

    </Step>
    <Step title="Verify placement and limits" id="fractions-verify-placement-and-limits">

    Check that both workers landed on the same GPU, each with its share:

    ```bash
    for p in $(kubectl get pods -n "$NAMESPACE" -l experiment.nvidia.com/role=worker -o name); do
      echo "$p"
      kubectl exec -n "$NAMESPACE" "${p#pod/}" -- env | grep -E 'NVIDIA_VISIBLE_DEVICES|CUDA_MPS_ACTIVE_THREAD_PERCENTAGE|CUDA_MPS_PINNED_DEVICE_MEM_LIMIT'
    done
    ```

    Both workers report the same `NVIDIA_VISIBLE_DEVICES` GPU UUID, `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50`, and, on an A100 40GB, `CUDA_MPS_PINNED_DEVICE_MEM_LIMIT=0=19968M`.

    Then check what the MPS server on `$GPU_NODE` enforces, which is the ground truth:

    ```bash
    MPSD_POD=$(kubectl -n gpu-fractioning get pods -l app.kubernetes.io/component=mpsd \
      --field-selector spec.nodeName="$GPU_NODE" -o name)
    kubectl -n gpu-fractioning exec "$MPSD_POD" -- \
      nvidia-cuda-mps-control -p 3 namespace list --server=shared
    ```

    Expect two `kai_*` namespaces at `50.00`, plus `default` at `10.00`.

    </Step>
    </Steps>

    **Put it all together.** The same fields scale to a cluster. This example serves fifteen distinct models on GPU fractions, and one large model on whole GPUs, across two nodes. Each colored block is one worker in its own MPS namespace, and its height is the worker's share of the GPU's SMs:

    ![Cluster services: KAI-Scheduler, Dynamo operator, Dynamo frontends, GPU Operator. Two GPU nodes, each with four H100 80GB GPUs, mpsd, and fractiond. gpu-node-1: GPU 0 holds chat-8b 0.5, code-7b 0.3, guard-1b 0.2; GPU 1 holds tenant-a-8b 0.4, tenant-b-8b 0.4, embed 0.2; GPU 2 holds sql-7b 0.3, summarize-3b 0.3, rerank 0.2, with 0.2 free; GPU 3 is free. gpu-node-2: GPUs 0 and 1 run chat-70b on whole GPUs without MPS; GPU 2 holds four tenant models at 0.25 each; GPU 3 holds vision-7b 0.6 and ocr-2b 0.2, with 0.2 free.](../../../assets/img/gpu-sharing-two-node-architecture.svg)

    | Component | Where it runs | What it does |
    |---|---|---|
    | KAI-Scheduler | Cluster services | Places each fractional worker on a GPU with room for both its compute share and its memory |
    | Dynamo operator | Cluster services | Turns each DGD into a frontend and a worker |
    | Dynamo frontends | CPU nodes | Serve each model's OpenAI-compatible API and route to that model's worker |
    | GPU Operator | Every GPU node | Installs the driver, the device plugin, and the GPU labels KAI-Scheduler reads |
    | `mpsd` | Every GPU node | Runs the MPS v3 control daemon, one MPS server per GPU, and a namespace for each fractional worker |
    | `fractiond` | Every GPU node | Gives each fractional container its namespace's pipe directory and its memory cap |

    Workers that need whole GPUs, such as the two ranks of `chat-70b`, ask for `nvidia.com/gpu` as usual and run without MPS, on the same nodes as the fractional workers.
  </Tab>
  <Tab title="HAMi">
    [HAMi](https://project-hami.io/) is a [CNCF Incubating](https://www.cncf.io/projects/hami/) project. It can be deployed with its own scheduler or with Dynamic Resource Allocation (DRA). This tab uses the scheduler deployment, which installs the HAMi scheduler and device plugin. The device plugin registers each physical GPU as several vGPUs. A pod takes one by requesting `nvidia.com/gpu` together with a memory cap and a compute percentage, and [HAMi-core](https://project-hami.io/docs/key-features/device-resource-isolation) enforces both inside the container.

    <Steps>
    <Step title="Turn off the GPU Operator's device plugin" id="hami-turn-off-the-device-plugin">

    <Warning>
    HAMi replaces the NVIDIA device plugin. If the GPU Operator is already installed, turn its device plugin off before installing HAMi. GPU Operator 25.10 and newer also enable CDI by default, and HAMi's `envvar` allocation uses the NVIDIA runtime, so turn CDI off in the same upgrade. This restarts GPU pods. Do it while no GPU workload is running, and keep the Operator's other values.
    </Warning>

    ```bash
    helm upgrade gpu-operator nvidia/gpu-operator \
      -n gpu-operator --reuse-values \
      --set devicePlugin.enabled=false \
      --set cdi.enabled=false
    ```

    Wait until `nvidia-device-plugin` is gone from the `gpu-operator` namespace. The nodes report no `nvidia.com/gpu` capacity until HAMi's device plugin is running.

    </Step>
    <Step title="Install HAMi" id="hami-install">

    Label the GPU node, then install the chart. The chart selects a scheduler image for the cluster's Kubernetes version:

    ```bash
    kubectl label node "$GPU_NODE" gpu=on --overwrite

    helm repo add hami-charts https://project-hami.github.io/HAMi/
    helm repo update hami-charts
    helm upgrade --install hami hami-charts/hami \
      -n kube-system --version 2.11.0
    ```

    Wait until the scheduler and the device plugin are ready:

    ```bash
    kubectl -n kube-system rollout status deployment/hami-scheduler --timeout=180s
    kubectl -n kube-system rollout status daemonset/hami-device-plugin --timeout=180s
    ```

    HAMi advertises each physical GPU as `deviceSplitCount` vGPUs, 10 by default. A node with one GPU then reports `nvidia.com/gpu: 10`.

    </Step>
    <Step title="Request a share for each worker" id="hami-request-a-share">

    A worker asks for its share with one annotation, three resource limits, and `GPU_CORE_UTILIZATION_POLICY=force` on its container. This is the worker of each DGD this guide deploys:

    ```yaml {6,14-19}
    - name: worker
      type: worker
      podTemplate:
        metadata:
          annotations:
            hami.io/gpu-scheduler-policy: binpack
        spec:
          runtimeClassName: nvidia
          containers:
            - name: main
              # ... the vLLM worker command
              resources:
                limits:
                  nvidia.com/gpu: "1"
                  nvidia.com/gpumem: "20000"
                  nvidia.com/gpucores: "50"
              env:
                - name: GPU_CORE_UTILIZATION_POLICY
                  value: force
    ```

    | Field | What it does |
    |---|---|
    | `hami.io/gpu-scheduler-policy: binpack` | Packs workers onto a GPU that already has work. HAMi's default GPU policy is `spread`, which puts each worker on its own GPU while free GPUs remain |
    | `nvidia.com/gpu: "1"` | Asks for one vGPU, a slot on one physical GPU |
    | `nvidia.com/gpumem: "20000"` | Caps the container at 20,000 MiB of GPU memory |
    | `nvidia.com/gpucores: "50"` | Caps the container at 50% of the GPU's compute |
    | `GPU_CORE_UTILIZATION_POLICY` set to `force` | Enforces the `gpucores` cap when this worker is the only one on the GPU. HAMi 2.11.0 turns the default compute limit off in that case |
    | `runtimeClassName: nvidia` | Gives the container the driver libraries |

    Write `gpumem` in MiB and `gpucores` as a plain integer percentage: `50%` and a CPU quantity such as `500m` are rejected. A container that requests `nvidia.com/gpu` and sets neither memory nor cores receives `gpucores: 100` and takes the whole card, so set `gpumem` below the card size and `gpucores` below 100 to share it.

    The pod keeps the default `schedulerName`. HAMi's admission webhook changes it to `hami-scheduler` when the pod requests HAMi resources. The same fields are documented in [HAMi's device sharing guide](https://project-hami.io/docs/key-features/device-sharing).

    </Step>
    <Step title="Set the engine's memory setting" id="hami-set-the-engines-memory-setting">

    HAMi shows the container a virtual GPU whose total memory is `gpumem`, so vLLM's `--gpu-memory-utilization` is a fraction of the cap, not of the physical GPU:

    ```text
    memory vLLM uses  =  --gpu-memory-utilization × gpumem
    ```

    The DGDs in this tab keep `--gpu-memory-utilization 0.85`, so each worker uses about 17 GB of its 20,000 MiB cap. On another GPU, set `gpumem` to the share you want and keep `0.85`.

    </Step>
    <Step title="Deploy two models onto one GPU" id="hami-deploy-two-models">

    [`baseline/gen-dgds.sh`](https://github.com/ai-dynamo/dynamo/blob/main/examples/gpu-sharing/baseline/gen-dgds.sh) renders one DGD per model, each with a frontend and a worker that asks for `nvidia.com/gpu: "1"`. Render two, add the annotation, the HAMi limits, and `GPU_CORE_UTILIZATION_POLICY=force` from the request step, and apply them:

    ```bash
    NUM_MODELS=2 NODE_NAME="$GPU_NODE" baseline/gen-dgds.sh | awk '{ print }
      /experiment\.nvidia\.com\/role: worker/ {
        in_worker = 1
        indent = substr($0, 1, index($0, "experiment") - 3)
        print indent "annotations:"
        print indent "  hami.io/gpu-scheduler-policy: binpack"
      }
      in_worker && /^ *env:$/ {
        indent = substr($0, 1, index($0, "env") - 1)
        print indent "  - name: GPU_CORE_UTILIZATION_POLICY"
        print indent "    value: force"
        in_worker = 0
      }
      /^ *limits:$/ { in_limits = 1 }
      in_limits && /nvidia\.com\/gpu:/ {
        indent = substr($0, 1, index($0, "nvidia") - 1)
        print indent "nvidia.com/gpumem: \"20000\""
        print indent "nvidia.com/gpucores: \"50\""
        in_limits = 0
      }' > hami-dgds.yaml
    kubectl apply -f hami-dgds.yaml
    kubectl get dgd -n "$NAMESPACE" -w      # wait until qwen3-4b-01 and qwen3-4b-02 are Ready
    ```

    While the DGDs start, this is what happens to each worker:

    1. HAMi's admission webhook sets the pod's scheduler to `hami-scheduler`.
    2. `hami-scheduler` finds a GPU with a free vGPU slot, 20,000 MiB of memory, and 50% of its compute free. With `binpack`, the second worker lands on the same GPU as the first.
    3. When the container starts, HAMi's device plugin mounts HAMi-core into it and passes the memory and compute caps as environment variables.
    4. vLLM starts and sees a GPU with 20,000 MiB of memory. HAMi-core enforces both caps on its CUDA calls.

    To change a worker later, don't edit the running DGD; see [Resize or Update a Model](#resize-or-update-a-model).

    </Step>
    <Step title="Verify placement and limits" id="hami-verify-placement-and-limits">

    Check that both workers landed on the same GPU, each with its share:

    ```bash
    for p in $(kubectl get pods -n "$NAMESPACE" -l experiment.nvidia.com/role=worker -o name); do
      echo "$p"
      kubectl get -n "$NAMESPACE" "$p" -o jsonpath='{.metadata.annotations.hami\.io/vgpu-devices-allocated}{"\n"}'
      kubectl exec -n "$NAMESPACE" "${p#pod/}" -- nvidia-smi --query-gpu=memory.total --format=csv,noheader
    done
    ```

    Both workers report the same GPU UUID in an allocation of the form `GPU-<uuid>,NVIDIA,20000,50:;`, which is the UUID, the memory cap in MiB, and the compute share. `nvidia-smi` inside each worker reports `20000 MiB`, not the physical GPU's memory.

    </Step>
    </Steps>
  </Tab>
</Tabs>

## Send a Request

Forward the first model's frontend to your workstation:

```bash
kubectl port-forward -n "$NAMESPACE" svc/qwen3-4b-01-frontend 8000:8000
```

In another terminal, list the model and send a chat request:

```bash
curl -s localhost:8000/v1/models
curl -s localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen3-4B",
    "messages": [{"role": "user", "content": "In one sentence, what is a GPU?"}],
    "max_tokens": 64
  }'
```

Repeat with `svc/qwen3-4b-02-frontend` to reach the second model. Each model has its own frontend and endpoint.

## Resize or Update a Model

A model's share is set when its worker pod starts. To change it, change the worker's share and restart that model. Its neighbors keep running.

When you shrink a share, recompute the engine's memory setting first, so the engine still fits under the new cap: under GPU fractions, a smaller cap needs a smaller `--gpu-memory-utilization`, as in [the memory step](#fractions-set-the-engines-memory-setting); under HAMi, `--gpu-memory-utilization` is a fraction of `gpumem`, so check that the model still fits in the smaller `gpumem`.

Don't edit a running DGD's worker in place. The operator starts the new worker before it removes the old one, and when the GPU has no room for another share, the new worker stays `Pending` indefinitely. Deleting the old pod by hand doesn't help, because the operator recreates it. Delete the DGD and apply it again:

```bash
kubectl delete dgd <name> -n <namespace>
kubectl apply -f <dgd-file>.yaml
```

## Check for Silent Limit Failures

Under GPU fractions, MPS v3 enforces limits only for clients that actually connect to their namespace, and some failures are silent. The GPU fractioning agents guard against most of them, but verify the limits on every new deployment, as [the smoke test](#run-the-smoke-test) does.

- **A client that misses its namespace runs unlimited.** In the default compute mode, a client whose pipe directory is missing or misspelled runs as an ordinary CUDA process with the whole GPU, and nothing reports an error.
- **A configuration error can stop MPS without an error.** A namespace name the daemon can't parse, such as one with a hyphen, or a server whose allowed devices name a GPU that isn't on the node, leaves no server running, while the start command still succeeds. Check `server list` and the MPS logs after every start.
- **Known issue: one bad per-GPU memory entry removes every memory cap.** If any entry in a client's `CUDA_MPS_PINNED_DEVICE_MEM_LIMIT` names a GPU the client can't see, such as `1=4G` in a process that sees one GPU, the client runs with no pinned memory limit at all, including its namespace's. Its compute limit still applies. Don't override the value the node agent sets on a fractional worker, and anywhere you set the variable yourself, list only the GPUs the process sees, by UUID. Where a memory cap must hold even against the workload itself, add a cgroup memory limit, as [Per-GPU Compute and Memory Limits with MPS](https://github.com/ai-dynamo/dynamo/blob/main/examples/gpu-sharing/docs/mps-per-gpu-limits.md) shows.
- **A root container can raise its own limits.** Run every fractional worker as non-root, and enforce it with Pod Security Admission or a policy engine.
- **The reported total memory is the whole GPU.** Under a pinned memory limit, `cudaMemGetInfo` reports the whole GPU as total memory. Set the engine's memory fraction from the cap explicitly, such as vLLM's `--gpu-memory-utilization`, as [the memory step](#fractions-set-the-engines-memory-setting) shows.

## Troubleshooting

Most of these symptoms come from the GPU fractions stack. The last two rows apply to both stacks.

| Symptom | Cause | Fix |
|---|---|---|
| A fractional pod stays `Pending`, and its events say nothing useful | KAI's reservation pod has no `nvidia` RuntimeClass and can't load NVML. Check `kubectl -n kai-resource-reservation logs <gpu-reservation-pod>` | Reinstall KAI-Scheduler with `--set binder.runtimeClassName=nvidia` |
| A fractional pod stays `Pending` with a `BindingError` about the `nvidia.com/gpu.memory` label | The node has no GPU memory label | Run GPU Feature Discovery, part of the GPU Operator, and confirm with `kubectl get nodes -L nvidia.com/gpu.memory` |
| A fractional pod stays `Pending` with a queue-quota reason | The KAI queues have no quota for the workload | Open the queue quotas, as the [GPU fractions deploy guide](https://github.com/ai-dynamo/dynamo/blob/main/examples/gpu-sharing/docs/deploy-kai-gpu-fractions.md#queues) shows |
| A pod is rejected at admission | It asks for both a GPU fraction and `nvidia.com/gpu` | Remove `nvidia.com/gpu` from fractional workers |
| The container gets `NVIDIA_VISIBLE_DEVICES=void`, and no `gpus.devices` annotation | The scheduler and the node agent come from different builds | Rebuild and reinstall both from the pinned commits |
| The container has no `CUDA_MPS_*` variables | `fractiond` didn't register as an NRI plugin | Check `kubectl -n gpu-fractioning logs ds/gpu-fractioning-fractiond`, and that NRI is enabled in the container runtime |
| An `sm-sharing` pod won't start, and `mpsd` logs a namespace error | Namespace setup failed, and the node agent refuses to start the container uncapped | Check `kubectl -n gpu-fractioning logs ds/gpu-fractioning-mpsd` |
| `mpsd` exits with `CUDA_ERROR_OUT_OF_MEMORY` while the GPUs are idle | The `mpsd` pod's host-memory limit is too small for the number of GPUs | Raise `mpsDaemon.resources.limits.memory`, about 50 MiB per GPU |
| Pods won't start after repeated teardown | MPS state outlives the deleted pods | Delete the `gpu-fractioning-mpsd` pods to restart the daemons |
| The frontend lists no models, and chat requests return 404 | The platform runs without etcd and NATS, and the DGDs use etcd discovery | Install the platform with etcd and NATS, as `common/install-dynamo-platform.sh` does |
| A worker stays `Pending` after an edit to its DGD | The operator started the new worker before removing the old one, and the GPU has no room for another share | Delete the DGD and apply it again, as [Resize or Update a Model](#resize-or-update-a-model) shows |

The [full build guide](https://github.com/ai-dynamo/dynamo/blob/main/examples/gpu-sharing/docs/build-gpu-fractioning-forks.md#troubleshooting) covers build and install problems in more detail.

## Clean Up

Delete the DGDs with the generator you deployed them with, and the download Job:

```bash
cd "$EXAMPLES"

# GPU fractions
NUM_MODELS=2 NODE_NAME="$GPU_NODE" kai-gpu-fractions/gen-dgds.sh | kubectl delete -f -

# HAMi
kubectl delete -f hami-dgds.yaml

kubectl delete job download-qwen3-4b -n "$NAMESPACE" --ignore-not-found
```

The model cache stays in `/opt/hf-cache` on `$GPU_NODE`.

To uninstall GPU fractions, delete the `GpuFractioningConfig` first, while the operator is still running, so it stops the node agents and releases the GPUs:

```bash
kubectl delete gpufractioningconfig default --wait
kubectl -n gpu-fractioning wait --for=delete pod -l app.kubernetes.io/component=mpsd --timeout=180s
helm uninstall gpu-fractioning -n gpu-fractioning
helm uninstall kai-scheduler -n kai-scheduler
```

To uninstall HAMi, remove the chart and the node label, then turn the GPU Operator's device plugin back on. If CDI was on before you installed HAMi, add `--set cdi.enabled=true` to the upgrade:

```bash
helm uninstall hami -n kube-system
kubectl label node "$GPU_NODE" gpu-
helm upgrade gpu-operator nvidia/gpu-operator \
  -n gpu-operator --reuse-values \
  --set devicePlugin.enabled=true
```

## Next Steps

- [Benchmark GPU Fractions](benchmark-gpu-fractions.mdx): measure throughput and latency with every model loaded.
- [Fault Isolation](fault-isolation.mdx): which faults in one model reach its neighbors, and how to place critical models.
- [Size Model's Share of a GPU](size-model-share.mdx): work out the compute share and memory each of your models needs.
