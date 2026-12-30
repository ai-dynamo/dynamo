<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# verl GRPO Training on Kubernetes

**Experimental.** This example trains Qwen2.5-7B-Instruct with Group Relative
Policy Optimization (GRPO) on GSM8K as a KubeRay RayJob on one 8-GPU node. verl
drives the training, and the
[verl-recipe Dynamo rollout backend](https://github.com/verl-project/verl-recipe/tree/242c73fcadf331e7214c4b48f67423f45239cea8/dynamo)
serves every rollout through Dynamo. The [verl integration page](../../../docs/fern/pages/use-cases/reinforcement-learning/verl.md)
describes the integration and its support boundary.

> [!IMPORTANT]
> This recipe pins **Dynamo 1.5.1 / vLLM 0.28.0** and its own verl-recipe
> snapshot. Current vLLM versions have changed the weight-update interfaces
> (including removal of `wait_for_inflight_requests` in vLLM 0.32); these
> results do not establish compatibility with current-main runtime images.

## What Runs

- KubeRay creates a one-Pod Ray cluster whose head holds all 8 GPUs, then
  submits `python3 -m verl.trainer.main_ppo` with the recipe's
  `dynamo_trainer_v1_colocate` preset as the Ray job.
- Inside that Pod, the recipe starts etcd, NATS, a Dynamo frontend with the KV
  router, and four `dynamo.vllm` engines with tensor parallelism 2. They run
  from the Dynamo packages in the trainer image.
- The engines share the GPUs with the Fully Sharded Data Parallel (FSDP)
  trainer. They sleep while it trains and receive the new weights over CUDA IPC.
- There is no DynamoGraphDeployment, and the Dynamo operator plays no part.
  KubeRay deletes the Ray cluster, and every Dynamo process with it, after the
  job ends.

## Files

| File | Contents |
|---|---|
| [`container/Dockerfile`](container/Dockerfile) | Trainer image: verl, verl-recipe, Ray, TransferQueue and flash-attn on `vllm-runtime:1.5.1` |
| [`container/build.sh`](container/build.sh) | Builds the image with `docker buildx` for `linux/amd64` |
| [`container/verl-dynamo-smoke.sh`](container/verl-dynamo-smoke.sh) | GPU-free checks, installed in the image as `verl-dynamo-smoke` |
| [`deploy/pvc.yaml`](deploy/pvc.yaml) | Volume `verl-dynamo-data` for the model, data, logs and checkpoints |
| [`deploy/prepare-job.yaml`](deploy/prepare-job.yaml) | CPU-only Job that downloads the model and writes GSM8K in verl's format |
| [`deploy/rayjob.yaml`](deploy/rayjob.yaml) | RayJob `verl-grpo` |
| [`deploy-a100/`](deploy-a100/) | Kustomize overlay for the two-A100 smoke recipe |

## Build the Image

The image layers what the run needs onto the published Dynamo vLLM runtime
image, so no Pod installs packages when it starts.

| Component | Version | Reason |
|---|---|---|
| Base image | `nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.5.1`, pinned by digest | Dynamo 1.5.1 ships vLLM 0.28.0 and PyTorch 2.13.0, the vLLM version verl-recipe tests |
| verl-recipe | `242c73fc` | Reviewed snapshot of the Dynamo rollout backend |
| verl | `6cbca9ce` | The commit in that snapshot's `dynamo/REQUIRED_VERL.txt` |
| Ray | 2.60.0 | verl leaves Ray unpinned; the RayJob's `rayVersion` and submitter image must match it |
| TransferQueue | 0.1.9 | The version the recipe tests with verl's V1 trainer |
| flash-attn | 2.8.3.post1, compiled for `sm_90` | verl's default attention implementation; no upstream wheel matches PyTorch 2.13 with CUDA 13 |
| accelerate | 1.13.0 | The base's 1.12.0, pinned by vLLM-Omni, fails to load 7B models under transformers 5 |
| transformers | 5.10.4 | verl requires a version below 5.11 |
| nvidia-nccl-cu13 | 2.29.7 | PyTorch 2.13's own pin, which pip installs over the base's 2.30.7 |
| omegaconf, packaging | 2.3.1, 25.0 | What pip resolved in the validated environment; Hydra requires OmegaConf below 2.4 |

The image stays on Dynamo 1.5.1. Dynamo 1.6.x ships vLLM 0.31.0, and from vLLM
0.29.0 on, policy updates fail for models with tied embeddings, such as
Qwen2.5-0.5B, with the verl commit that the recipe pins. The verl integration
page explains the failure. A constraints file freezes the base image's vLLM,
PyTorch and Dynamo packages during the build, and build-time checks fail the
build if a version moves.

Build and push the image on an amd64 builder, here one with 16 vCPUs and
128 GB of memory:

```bash
REGISTRY=registry.example.com/rl PUSH=1 MAX_JOBS=14 examples/rl/verl/container/build.sh
```

The default image name is `${REGISTRY}/dynamo-rl-verl:1.5.1-verl-6cbca9ce`; set
`IMAGE` to choose another. The default tag stays the same when you rebuild, and
nodes reuse a cached image whose tag did not change, so give each rebuild a new
tag with `VERL_IMAGE_TAG` or `IMAGE`. `build.sh` documents its other inputs,
including `BUILDER` for a remote BuildKit builder such as the buildx Kubernetes
driver. That driver runs BuildKit as a privileged Pod unless you pass
`--driver-opt rootless=true`, so create the builder in a dedicated namespace on
nodes that you trust, and remove it with `docker buildx rm` after the build.
The build needs BuildKit and network access to `nvcr.io`, GitHub, PyPI,
NVIDIA's CUDA apt repository, the Ubuntu package archive, and Docker Hub,
which serves the Dockerfile frontend `docker/dockerfile:1.10.0`. A builder
without Docker Hub access can take the frontend from a mirror with
`--build-arg BUILDKIT_SYNTAX=<mirror>/docker/dockerfile:1.10.0`.

### Size the Builder

Compiling flash-attn takes most of the build. flash-attn's build budgets up to
about 9 GB of RAM per parallel compile job, so set `MAX_JOBS` to about the
smaller of the builder's vCPU count and its RAM in GB divided by 9. The
Dockerfile default of 8 can use up to about 72 GB. Each architecture added to
`FLASH_ATTN_CUDA_ARCHS` repeats the compile. Use a native amd64 builder: under
emulation the compile is impractical, and a small Docker Desktop VM runs out of
memory.

Plan for at least 100 GB of builder disk. The base image alone is about 10 GB
compressed and much larger unpacked, the compile stage adds about 4 GB of CUDA
development packages, and loading the result into the local image store
copies it again.

### Choose the flash-attn Source

`FLASH_ATTN_SOURCE` selects where the wheel comes from:

- `build` (default) compiles flash-attn against the base image's PyTorch for
  `FLASH_ATTN_CUDA_ARCHS` (default `90`, H100 and H200). The build accepts only
  the flash-attn source archive whose sha256 the Dockerfile pins. The wheel has
  no PTX fallback, so add `80` for A100 or `100` for B200, separated by `;`.
- `context` installs a wheel from a local directory. Export the compiled wheel
  once with `EXPORT_WHEEL_DIR=<dir> examples/rl/verl/container/build.sh`, then
  build with `FLASH_ATTN_SOURCE=context FLASH_ATTN_WHEEL_DIR=<dir>`. The build
  checks the Torch version when build metadata is present.
- `url` downloads a prebuilt wheel that you have vetted, verified by
  `FLASH_ATTN_WHEEL_SHA256`. It must match PyTorch 2.13, CUDA 13.0 and Python
  3.12, and carry code for your GPUs. The build rejects a wheel whose file name
  names another PyTorch version or that links another CUDA runtime.

For every source, set `FLASH_ATTN_CUDA_ARCHS` to the architectures the image
must support. The build checks that the installed extension contains them.

A registry cache with `mode=max` also keeps the compiled stage, for example
`--cache-to type=registry,ref=<ref>,mode=max --cache-from type=registry,ref=<ref>`
as extra arguments to `build.sh`.

## Image and Pod Contract

What the image provides:

| Item | Value |
|---|---|
| verl checkout | `/opt/verl`, an editable install, so the recipe imports without `PYTHONPATH` |
| Recipe presets | `/opt/verl/recipe/dynamo/config` (the trainer's `--config-path`) |
| User | `1000:0`, the base image's `dynamo` user; `HOME=/home/dynamo` |
| Working directory | `/opt/verl`; it and `HOME` are writable by group 0 |
| Environment | `VERL_USE_EXTERNAL_MODULES=recipe.dynamo.register`, `PYTHONUNBUFFERED=1` |
| Build record | `/opt/verl-dynamo/BUILD_INFO.json` (versions, commits, flash-attn architectures), the pip constraints in `/opt/verl-dynamo/constraints.txt`, and every installed Python package in `/opt/verl-dynamo/pip-freeze.txt` |
| Labels | `ai.dynamo.rl.framework`, `ai.dynamo.rl.config-path`, `ai.dynamo.rl.ray-version`, `ai.dynamo.rl.nccl-version` (the version of the `nvidia-nccl-cu13` wheel), `ai.dynamo.rl.verl-commit`, `ai.dynamo.rl.verl-recipe-commit` |

Set these on every Ray Pod. KubeRay replaces the container command with its own
`ray start`, so they belong in the Pod spec rather than in an entrypoint:

| Setting | Value | Reason |
|---|---|---|
| `DYN_TCP_RPC_HOST` | `$(POD_IP)`, from the downward API | Binds Dynamo's request plane to the Pod IP |
| `VERL_USE_EXTERNAL_MODULES` | `recipe.dynamo.register` | Registers the `dynamo` rollout backend before Ray starts its workers |
| `PYTHONUNBUFFERED` | `1` | Ray workers otherwise buffer verl's per-step output |
| `VERL_DYNAMO_REFIT_STRICT` | `1` | A failed weight-update self-test stops the run instead of only logging a warning |
| `HF_HOME` | `/data/hf-home` | Hugging Face cache on the volume |
| `HF_TOKEN` | Optional, from Secret `hf-token-secret` | Gated models only |
| `enableServiceLinks` | `false` | Keeps service-link variables out of the etcd, NATS and Dynamo processes |
| `/dev/shm` | Memory-backed `emptyDir` | Shared memory for NCCL, vLLM and the Ray object store |

The volume holds everything that must outlive the Pod: the model, the data,
and the run directory `/data/runs/verl-grpo` with the Hydra run directory,
checkpoints, Dynamo frontend and engine logs, and the rollout and validation
dumps. One node can use a `ReadWriteOnce` volume. Ray worker Pods on more nodes
need a `ReadWriteMany` volume that every Pod mounts.

## Run the Example

Prerequisites:

- A KubeRay operator, version 1.7 or later, that serves the `ray.io/v1` RayJob
  API (to install one, see
  [KubeRay installation](https://docs.ray.io/en/latest/cluster/kubernetes/getting-started/kuberay-operator-installation.html))
- A `linux/amd64` node with 8 GPUs of the architectures the flash-attn wheel
  targets (H100 or H200 for the default build), a GPU driver that supports
  CUDA 13 (driver 580 or newer), and the NVIDIA device plugin
- A storage class for the volume
- `envsubst` on the machine that applies the manifests
- A namespace and network that you trust. The Ray head's dashboard and Jobs
  API (port 8265) accept requests without authentication, and the recipe runs
  etcd and NATS without authentication in the same Pod, so anyone who can
  reach the Pod can run code in it and read its `HF_TOKEN`, if it has one.
  Restrict ingress to the Ray head with a NetworkPolicy that allows only the trainer, rollout engines, and authorized submission clients.

Set the variables and create the volume and the prepare Job. For a gated
model, first create Secret `hf-token-secret` with key `HF_TOKEN`.

```bash
export NAMESPACE=<namespace>
export STORAGE_CLASS=<storage-class>
export VERL_TRAINER_IMAGE=registry.example.com/rl/dynamo-rl-verl:1.5.1-verl-6cbca9ce
VARS='${STORAGE_CLASS} ${VERL_TRAINER_IMAGE}'

envsubst "$VARS" < examples/rl/verl/deploy/pvc.yaml | kubectl -n "$NAMESPACE" apply -f -
envsubst "$VARS" < examples/rl/verl/deploy/prepare-job.yaml | kubectl -n "$NAMESPACE" apply -f -
kubectl -n "$NAMESPACE" wait --for=condition=complete job/verl-dynamo-prepare --timeout=60m
```

With a zonal storage class, the prepare Job's Pod fixes the volume's zone. Run
it in the GPU nodes' zone (see the comment in `prepare-job.yaml`).

Start the training run and follow the driver's output:

```bash
envsubst "$VARS" < examples/rl/verl/deploy/rayjob.yaml | kubectl -n "$NAMESPACE" apply -f -
kubectl -n "$NAMESPACE" wait --for=jsonpath='{.status.jobDeploymentStatus}'=Running rayjob/verl-grpo --timeout=30m
kubectl -n "$NAMESPACE" logs -f job/verl-grpo --pod-running-timeout=10m
kubectl -n "$NAMESPACE" get rayjob verl-grpo
```

If `kubectl logs` returns before the job ends, run it again. The RayJob
reaches `JOB STATUS` `SUCCEEDED` when training completes. Delete it before you
apply it again; the next run reuses `/data/runs/verl-grpo`.

```bash
kubectl -n "$NAMESPACE" delete rayjob verl-grpo
```

## Run the Two-A100 Smoke Recipe

Use the A100 overlay to run three GRPO steps with Qwen2.5-0.5B-Instruct on two
A100 GPUs on one node. The overlay retains the non-root trainer and the same
weight-update checks as the eight-GPU example.

```bash
FLASH_ATTN_CUDA_ARCHS=80 VERL_IMAGE_TAG=1.5.1-verl-6cbca9ce-sm80 \
  REGISTRY=registry.example.com/rl PUSH=1 examples/rl/verl/container/build.sh
```

Set `VERL_TRAINER_IMAGE` to the pushed image digest. Use a dedicated namespace,
set `STORAGE_CLASS` to a storage class that your cluster can provision, and
configure pull access for the preparation and Ray head Pods when using a
private registry. The jobs store Arrow's temporary datasets cache locally and
keep model weights, input Parquet files, and output on the volume.

Run the GPU-free check with the architecture matching this image (the smoke
script otherwise defaults to Hopper):

```bash
docker run --rm --shm-size=1g -e EXPECT_SM=80 "$VERL_TRAINER_IMAGE" verl-dynamo-smoke
```

```bash
kubectl kustomize examples/rl/verl/deploy-a100 \
  | envsubst '${STORAGE_CLASS} ${VERL_TRAINER_IMAGE}' > verl-a100.yaml
kubectl -n "$NAMESPACE" apply -f verl-a100.yaml -l app.kubernetes.io/component=data-preparation
kubectl -n "$NAMESPACE" wait --for=condition=complete job/verl-dynamo-prepare --timeout=30m
kubectl -n "$NAMESPACE" apply -f verl-a100.yaml -l app.kubernetes.io/component=trainer
```

Follow the RayJob driver log and verify that all three steps and weight
updates finish and the RayJob reports `SUCCEEDED`.

## Validate the Image on GPUs

1. Run the GPU-free checks, as the image user and as another UID in group 0:

   ```bash
   docker run --rm --shm-size=1g "$VERL_TRAINER_IMAGE" verl-dynamo-smoke
   docker run --rm --shm-size=1g --user 4321:0 "$VERL_TRAINER_IMAGE" verl-dynamo-smoke
   ```

   They check the pinned versions, the accelerate fix, the recipe's
   registration without `PYTHONPATH`, a subset of the RayJob's Hydra
   overrides, the flash-attn architectures, etcd, NATS, and a Ray worker.
   Checks that can need a GPU driver, such as the imports of flash-attn, vLLM
   and the recipe's rollout modules, only warn when they fail. Set `EXPECT_SM`
   when you build for other GPUs.

2. On one GPU, run the recipe's V1 colocate smoke from `/opt/verl` in the image.
   Use a small model such as Qwen2.5-0.5B-Instruct, downloaded to the volume the
   same way the prepare Job downloads the 7B model, and the GSM8K files:

   ```bash
   MODEL_PATH=/data/models/Qwen2.5-0.5B-Instruct \
   TRAIN_FILE=/data/gsm8k/train.parquet \
   TEST_FILE=/data/gsm8k/test.parquet \
   bash recipe/dynamo/tests/smoke/smoke_dynamo_v1_colocate.sh
   ```

   It ends with `PASS: Dynamo V1 colocate_async smoke completed`.

3. Run the RayJob and check:

   - The RayJob reaches `SUCCEEDED`. Because of `VERL_DYNAMO_REFIT_STRICT=1`, the
     run fails if the recipe's weight-update self-test fails.
   - The driver log shows a validation score for `openai/gsm8k` before training
     and every 5 steps.
   - `rollout_corr/k3_kl`, the divergence between the engines' and the trainer's
     token probabilities, stays near zero. The V1 trainer generates one early
     batch with weights one update old by design, and that step reads higher.
   - The frontend and engine logs in `/data/runs/verl-grpo/dynamo-logs` show no
     errors.

## Change the Run

- Keep `actor_rollout_ref.rollout.name=dynamo`, `actor_rollout_ref.rollout.mode=async`
  and the `++actor_rollout_ref.rollout.engine_kwargs.dynamo.*` overrides. Keys
  under `engine_kwargs.dynamo` need the `++` prefix.
- Keep `trainer.n_gpus_per_node` equal to the GPUs of the Ray Pod, and tensor
  parallelism within one node.
- Keep `#` out of the entrypoint. KubeRay pastes it unquoted into a bash script,
  where `#` starts a comment.
- To keep earlier runs, change the paths under `/data/runs/verl-grpo` in the
  entrypoint. With `trainer.save_freq` above 0, checkpoints go to
  `trainer.default_local_dir`, and verl resumes from the latest one there.
- The Ray head and the prepare Job run as uid 1000 with `fsGroup` 1000.
  The [prototype validation](https://github.com/ai-dynamo/dynamo/issues/20975)
  completed the two-A100, three-step recipe as uid 1000 with the pinned image;
  that does not validate every storage driver or the eight-GPU recipe. Check
  that uid 1000 or group 1000 can write the volume paths. Files from an earlier
  root run may need ownership changes or a fresh run directory.
- To debug a crash or the startup hang under Known Issues, add
  `PYTHONFAULTHANDLER=1`, which prints Python tracebacks on fatal signals, and
  `RAY_DEDUP_LOGS=0`, which keeps repeated log lines from every worker, to the
  head container's `env`. The validated runs set both.
- The image targets one node. More nodes need a worker group with the same Pod
  template, a `ReadWriteMany` volume and a matching `trainer.nnodes`; the recipe
  is tested on one node.

## Known Issues

- Occasionally one engine never registers with the frontend. The recipe waits
  `VERL_DYNAMO_FE_READY_TIMEOUT` seconds (default 600) and then fails the run.
  Delete and apply the RayJob again.
- verl's default `trainer.logger` includes Weights & Biases, which asks for a
  login. The example logs to the console only.
- The image sets `VERL_USE_EXTERNAL_MODULES=recipe.dynamo.register`, which also
  replaces verl's `LLMServerManager`. Set it to an empty value for runs with
  verl's own rollout servers.
- `pip check` reports that vLLM-Omni requires accelerate 1.12.0. The image
  installs 1.13.0 on purpose.
- The recipe logs weight-update acknowledgements at `DEBUG` level.
- The image has neither CuPy, which the recipe's `dynamo_trainer_v1_separate`
  preset needs, nor SGLang.
- The image skips Dynamo's license and SBOM stages. The base image's notices do
  not cover the packages this Dockerfile adds, such as verl, Ray and flash-attn.
