<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Slime GRPO Training on Kubernetes

**Experimental.** These manifests run Slime GRPO training of Qwen3-0.6B on
GSM8K with every component on Kubernetes:

- A DynamoGraphDeployment (DGD) runs the rollout fleet: a Dynamo frontend and
  two SGLang engines with one GPU each.
- A KubeRay RayJob runs the Slime trainer on a one-GPU Ray head, from the Slime
  trainer image built in [`../container`](../container/).
- A shared volume holds the model and the data. Slime saves each policy
  version to it, the engines reload the version from there, and Slime then
  deletes it.

The run uses three GPUs at once. The prepare Job uses one GPU before the run.
For how Slime and Dynamo split the work, read
[Slime Integration](../../../../docs/fern/pages/use-cases/reinforcement-learning/slime.md).

## Prerequisites

- The [Dynamo Kubernetes Platform](../../../../docs/fern/pages/kubernetes/installation/install-dynamo.md)
  and the NVIDIA device plugin for the `nvidia.com/gpu` resource.
- GPU nodes on `linux/amd64` with a GPU driver that supports CUDA 13 (driver
  580 or newer).
- The KubeRay operator, serving the `ray.io/v1` RayJob API. The software stack
  in this example was tested with KubeRay 1.7.1. To install it, see
  [KubeRay installation](https://docs.ray.io/en/latest/cluster/kubernetes/getting-started/kuberay-operator-installation.html).
- A storage class that supports `ReadWriteMany`. Read the notes in
  [`pvc.yaml`](pvc.yaml) before you use a shared file system.
- The Slime trainer image in a registry that the cluster can pull from. See
  [Trainer Image](../README.md#trainer-image).
- `kubectl` and `envsubst`.
- For a gated model, an `hf-token-secret` Secret with an `HF_TOKEN` key.
  Qwen3-0.6B does not need it.
- A namespace and network that you trust. The Ray head's dashboard and Jobs
  API (port 8265), Global Control Service (port 6379), and client port (10001)
  accept requests without authentication, so anyone who can reach them can run
  code as root in the trainer. The engines' administrative and weight-update
  APIs are open to any client too. Restrict ingress to the Ray head with a NetworkPolicy that allows only the trainer, rollout engines, and authorized submission clients.

## Files

Apply the files in this order, in one namespace.

| File | Creates |
|---|---|
| [`pvc.yaml`](pvc.yaml) | The `slime-dynamo-data` claim, mounted at `/data` in the prepare Job, the engines, and the Ray head |
| [`prepare-job.yaml`](prepare-job.yaml) | The `slime-dynamo-prepare` Job. It downloads the model and GSM8K at pinned revisions, converts the checkpoint to Megatron `torch_dist`, and creates `/data/weight-updates`. To rerun it, delete the Job and apply it again; it skips finished steps |
| [`dgd.yaml`](dgd.yaml) | The `slime-sglang` DGD, the `slime-sglang-rollout:8000` Service for generation, and one `slime-sglang-engine-N:30000` Service per engine for control and weight updates |
| [`rayjob.yaml`](rayjob.yaml) | The `slime-grpo` RayJob, which runs 10 GRPO steps |

## Variables

The manifests contain `${VARIABLE}` placeholders. Render them with `envsubst`
and the explicit variable list below, so that the shell expansion in the
prepare Job stays as written.

| Variable | Value |
|---|---|
| `RWX_STORAGE_CLASS` | A storage class that supports `ReadWriteMany` |
| `SLIME_TRAINER_IMAGE` | The Slime trainer image, such as `registry.example.com/rl/dynamo-rl-slime:<tag>` |
| `DYNAMO_RUNTIME_VERSION` | The Dynamo version of the two images below. Validated: `1.6.1` |
| `DYNAMO_FRONTEND_IMAGE` | Validated: `nvcr.io/nvidia/ai-dynamo/dynamo-frontend:1.6.1` |
| `SGLANG_RUNTIME_IMAGE` | Validated: `nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.6.1` |

## Run the Example

Run these commands from the repository root:

```bash
export NAMESPACE=<namespace>
export RWX_STORAGE_CLASS=<storage-class>
export SLIME_TRAINER_IMAGE=<registry>/dynamo-rl-slime:<tag>
export DYNAMO_RUNTIME_VERSION=1.6.1
export DYNAMO_FRONTEND_IMAGE=nvcr.io/nvidia/ai-dynamo/dynamo-frontend:1.6.1
export SGLANG_RUNTIME_IMAGE=nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.6.1
VARS='${RWX_STORAGE_CLASS} ${SLIME_TRAINER_IMAGE} ${DYNAMO_RUNTIME_VERSION} ${DYNAMO_FRONTEND_IMAGE} ${SGLANG_RUNTIME_IMAGE}'
DEPLOY=examples/rl/slime/deploy

envsubst "$VARS" <"$DEPLOY/pvc.yaml" | kubectl apply -n "$NAMESPACE" -f -
envsubst "$VARS" <"$DEPLOY/prepare-job.yaml" | kubectl apply -n "$NAMESPACE" -f -
kubectl wait -n "$NAMESPACE" --for=condition=complete job/slime-dynamo-prepare --timeout=30m

envsubst "$VARS" <"$DEPLOY/dgd.yaml" | kubectl apply -n "$NAMESPACE" -f -
kubectl wait -n "$NAMESPACE" --for=condition=Ready dgd/slime-sglang --timeout=15m

envsubst "$VARS" <"$DEPLOY/rayjob.yaml" | kubectl apply -n "$NAMESPACE" -f -
kubectl wait -n "$NAMESPACE" --for=jsonpath='{.status.jobDeploymentStatus}'=Running \
  rayjob/slime-grpo --timeout=30m
until kubectl logs -n "$NAMESPACE" job/slime-grpo >/dev/null 2>&1; do sleep 5; done
kubectl logs -n "$NAMESPACE" -f job/slime-grpo
```

KubeRay starts the Ray head, and a submitter Job named after the RayJob runs
`ray job submit` and follows the driver log. KubeRay reports `Running` when it
creates the submitter Job, so the `until` loop waits for the submitter Pod to
pull `rayproject/ray` and start. If the loop does not end, check that Pod with
`kubectl get pod -n "$NAMESPACE" -l job-name=slime-grpo`. KubeRay deletes the
Ray cluster 60 seconds after the job ends.

## Run on A100

Use the [A100 trainer Dockerfile](../container/Dockerfile.a100) with the same
prepare Job, DGD, and RayJob. Reserve three A100s for training: one for the
trainer and one for each SGLang engine. The preparation Job uses one A100
before training starts.

First build and push the base trainer using `container/build.sh`. Set
`SLIME_TRAINER_BASE_IMAGE` to that image's immutable digest; the A100 layer
requires it explicitly so it packages the adapter from this checkout.

Build a CPython 3.12 FlashAttention **2.8.3** wheel against the pinned Slime
image's PyTorch and CUDA 13 on an amd64 CUDA development builder. Set
`FLASH_ATTENTION_FORCE_BUILD=TRUE`, `FLASH_ATTN_CUDA_ARCHS=80`, and
`TORCH_CUDA_ARCH_LIST=8.0` when running `python3 -m pip wheel --no-build-isolation
--no-deps --wheel-dir wheels flash-attn==2.8.3`. The image build verifies the
wheel checksum, checks for A100 binaries, and ensures PyTorch loads the
bundled cuDNN 9.20. The trainer Pods inherit those loader settings from the
image.

```bash
wheel=flash_attn-2.8.3-cp312-cp312-linux_x86_64.whl
wheel_sha256=$(sha256sum "wheels/$wheel" | cut -d ' ' -f 1)
docker buildx build --platform linux/amd64 --push \
  --build-arg "SLIME_TRAINER_IMAGE=${SLIME_TRAINER_BASE_IMAGE:?Set the base trainer digest}" \
  --build-arg "FLASH_ATTN_WHEEL_SHA256=$wheel_sha256" \
  -f examples/rl/slime/container/Dockerfile.a100 \
  -t registry.example.com/rl/dynamo-rl-slime:a100 wheels
```

Set `SLIME_TRAINER_IMAGE` to the pushed digest before rendering the example
manifests. Configure image pull access for both the preparation and Ray head
Pods if you use a private registry.

## Check the Run

```bash
kubectl get rayjob -n "$NAMESPACE" slime-grpo
```

`JOB STATUS` is `SUCCEEDED` when training ends. Each engine reloads the
weights once at startup and once per step, 11 times for `--num-rollout 10`:

```bash
for role in worker-0 worker-1; do
  pod=$(kubectl get pod -n "$NAMESPACE" -l dynamo.nvidia.com/slime-role="$role" -o name)
  echo "$role: $(kubectl logs -n "$NAMESPACE" "$pod" | grep -c '"POST /update_weights_from_disk HTTP/1.1" 200')"
done
```

## How the Trainer Is Wired

- The RayJob entrypoint runs
  [`rayjob-entrypoint.sh`](../rayjob-entrypoint.sh) from the image with
  Slime's training arguments. The script changes to `SLIME_HOME`, sources
  `SLIME_MODEL_ARGS_SCRIPT` for the Megatron model arguments, and waits for
  each engine's `/health_generate` and then the frontend's `/health`, for up
  to `DYNAMO_READY_TIMEOUT` seconds in total (600 by default). Then it runs
  [`launch-slime.sh`](../launch-slime.sh), which adds the engine list, the
  Dynamo generator, and incremental streaming.
- `runtimeEnvYAML` sets `DYNAMO_ROLLOUT_URL`, `DYNAMO_ENGINE_ADDRS`,
  `SLIME_MODEL_ARGS_SCRIPT`, `CUDA_DEVICE_MAX_CONNECTIONS=1`,
  `NCCL_NVLS_ENABLE=0`, and `PYTHONUNBUFFERED=1`. Ray workers do not inherit
  the driver's shell, and the generator runs in a Ray worker. The image sets
  `SLIME_HOME` and `PYTHONPATH` and adds the adapter to `sys.path` with a
  `.pth` file, so the RayJob sets neither.
- Policy updates use `--update-weight-transport disk`. The trainer runs as
  root and safetensors writes each shard with mode `0600`, but the engines run
  as uid 1000. The
  [`dynamo_weight_sync.make_weights_readable`](../dynamo_weight_sync.py) hook
  makes each version readable before the engines reload it.
- The Ray head requests a GPU because the job driver imports Transformer
  Engine, which needs `libcuda`. With a one-GPU trainer, the head also runs
  the Megatron actor.

## Change the Run

- To change the model, change these together: the downloads and the model
  script in `prepare-job.yaml`, `--model-path` and `--served-model-name` in
  `dgd.yaml`, and `SLIME_MODEL_ARGS_SCRIPT`, `--hf-checkpoint` and `--ref-load`
  in `rayjob.yaml`.
- To add an engine, add a `worker-N` component with one replica and a
  `slime-sglang-engine-N` Service to `dgd.yaml`. Then add its address to
  `DYNAMO_ENGINE_ADDRS` in `rayjob.yaml`.
- To change the training arguments, edit the `entrypoint` in `rayjob.yaml`.
  Keep `$`, `;`, `&`, `|`, `#`, single quotes, and backticks out of it: in
  `K8sJobMode`, the submitter Pod's shell parses the entrypoint before Ray
  receives it. Put a value that contains spaces in double quotes, as
  `--apply-chat-template-kwargs` does. Do not add `--use-score-centering`;
  Slime rejects it with streaming rollouts.
- To use another Slime image, rebuild the trainer image with `build.sh` and
  new `SLIME_IMAGE`, `SLIME_RAY_VERSION`, and `SLIME_NCCL_VERSION` values.
  Then set `rayVersion` and the submitter image tag in `rayjob.yaml` to the
  new Ray version.

The [current boundary](../README.md#current-boundary) of the example also
applies here. Slime does not recover an engine that Kubernetes replaces, so
restart the RayJob after an engine Pod is replaced.

## Clean Up

```bash
kubectl delete rayjob -n "$NAMESPACE" slime-grpo
envsubst "$VARS" <"$DEPLOY/dgd.yaml" | kubectl delete -n "$NAMESPACE" -f -
kubectl delete job -n "$NAMESPACE" slime-dynamo-prepare
```

To remove the model and the data, also delete the `slime-dynamo-data` claim
with `kubectl delete pvc -n "$NAMESPACE" slime-dynamo-data`. That deletes the
files only when its PersistentVolume has the `Delete` reclaim policy. A static
volume with the `Retain` policy, such as one bound to an Azure Managed Lustre
sub-directory, keeps them.
