<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Rollout Pools per GPU Type

**Experimental.** This example uses NVIDIA Dynamo to serve one reinforcement
learning (RL) policy from two GPU types. Each GPU type gets its own Dynamo
pool: one DynamoGraphDeployment with its own frontend and its own vLLM
workers. A small harness sends each Group Relative Policy Optimization (GRPO)
group to one pool, records which pool, worker and weight version produced
every sample, and moves every worker of every pool to a new checkpoint in one
update cycle.

```text
                        rollout_harness.py
              groups │                       │ groups
                     ▼                       ▼
        pool h100 frontend :8000      pool gb200 frontend :8000
        /v1/rl/workers     :8001      /v1/rl/workers      :8001
             │        │                    │        │
          worker   worker               worker   worker      /engine/... on :9090
           H100     H100                 GB200    GB200
```

The harness, not Dynamo, decides which pool runs each group, and it keeps every
group in one pool. Each frontend routes only to the workers of its own
DynamoGraphDeployment, so no frontend serves two GPU types.

| File | Purpose |
|---|---|
| `pool.yaml` | One pool: a DynamoGraphDeployment pinned to one GPU type, plus a Service for the frontend's RL listener. |
| `rollout_harness.py` | The harness. It uses only the Python standard library. |
| `harness-job.yaml` | Runs the harness once inside the cluster. |

## Prerequisites

- Install the
  [Dynamo Kubernetes Platform](../../../docs/fern/pages/kubernetes/installation/install-dynamo.md),
  version 1.6.0 or later, on a cluster with at least two GPU types. From
  1.6.0 on, the operator limits each frontend to the workers of its own
  DynamoGraphDeployment.
- Use Dynamo images of version 1.8.0 or later, with a release version as the
  tag, such as `1.8.0`. The operator reads the runtime version from the tag;
  for another tag, set `runtimeVersionOverride` on each component in
  `pool.yaml`. This example was tested with the 1.8.0 images
  `nvcr.io/nvidia/ai-dynamo/dynamo-frontend` and
  `nvcr.io/nvidia/ai-dynamo/vllm-runtime` on H100 and GB200 GPUs.
- Label the GPU nodes with `nvidia.com/gpu.product`. GPU Feature Discovery,
  part of the NVIDIA GPU Operator, sets this label.
- Let worker Pods download from Hugging Face. The two checkpoints in this
  example are public. To use a gated model instead, change the two repository
  IDs in `pool.yaml`, and create a Secret named `hf-token-secret` with the key
  `HF_TOKEN` in the namespace that Step 2 creates.
- Install `envsubst` on the machine that deploys the manifests.

Every pool must serve the same model with the same data type and the same
vLLM version. Each worker in this example uses one GPU, bfloat16 (BF16)
weights and the Python vLLM worker (`python3 -m dynamo.vllm`) with
`--enable-rl`.

> [!WARNING]
> The workers' control routes on port 9090 and the RL listener on port 8001
> have no authentication. Anyone who can reach them can pause a worker or load
> weights from any path the worker can read. Let only the harness or trainer
> Pods reach them, for example with a NetworkPolicy.

## Step 1: Find the GPU labels

```bash
kubectl get nodes -L nvidia.com/gpu.product
```

Pick one label value per pool, for example `NVIDIA-H100-80GB-HBM3` and
`NVIDIA-GB200`.

## Step 2: Deploy one pool per GPU type

Run these commands from `examples/rl/gpu-type-pools`. Replace the two
`GPU_PRODUCT` values with the labels you picked in Step 1:

```bash
export NAMESPACE=rl-rollouts
kubectl create namespace "$NAMESPACE" --dry-run=client -o yaml |
    kubectl apply -f -
export FRONTEND_IMAGE=nvcr.io/nvidia/ai-dynamo/dynamo-frontend:1.8.0
export DYNAMO_IMAGE=nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.8.0
export WORKERS_PER_POOL=2
VARS='${POOL_NAME} ${GPU_PRODUCT} ${FRONTEND_IMAGE} ${DYNAMO_IMAGE} ${WORKERS_PER_POOL}'

POOL_NAME=h100 GPU_PRODUCT=NVIDIA-H100-80GB-HBM3 envsubst "$VARS" <pool.yaml |
    kubectl -n "$NAMESPACE" apply -f -
POOL_NAME=gb200 GPU_PRODUCT=NVIDIA-GB200 envsubst "$VARS" <pool.yaml |
    kubectl -n "$NAMESPACE" apply -f -
```

Each worker starts from `/checkpoints/v1`. An init container downloads two
public checkpoints that stand in for two policy versions:
`Qwen/Qwen3-0.6B-Base` as `/checkpoints/v1` and `Qwen/Qwen3-0.6B` as
`/checkpoints/v2`. In a real run, mount the volume that your trainer writes
checkpoints to, at the same path in every pool.

Pool names must be unique in the namespace. Each pool is its own
DynamoGraphDeployment, and the operator limits each frontend to the workers of
its own DynamoGraphDeployment. The names `h100` and `gb200` appear again in
Steps 3 and 4 and in Clean up; if you choose other names, change them there
too.

`pool.yaml` sets `DYN_HEALTH_CHECK_ENABLED=false` on the workers. The operator
turns on canary health checks, which send a test request to an idle worker. A
paused worker rejects that request, so its liveness probe fails and Kubernetes
restarts it about 30 seconds into a pause. The restarted worker is no longer
paused and serves its startup checkpoint. With canary checks off, Kubernetes
does not restart a worker whose engine hangs, so watch the workers another
way.

## Step 3: Check each pool

```bash
kubectl -n "$NAMESPACE" wait --for=condition=Ready \
    dynamographdeployment/rl-pool-h100 dynamographdeployment/rl-pool-gb200 \
    --timeout=30m
kubectl -n "$NAMESPACE" port-forward svc/rl-pool-h100-rl 8001:8001 &
curl -sS --retry 5 --retry-connrefused localhost:8001/v1/rl/workers
kill %1
```

The response lists only the workers of that pool. Each entry carries the
worker's `instance_id` and its `system_url`, the address of its control
routes.

## Step 4: Run one weight-update cycle

```bash
kubectl -n "$NAMESPACE" create configmap rl-rollout-harness \
    --from-file=rollout_harness.py --dry-run=client -o yaml |
    kubectl -n "$NAMESPACE" apply -f -
export HARNESS_ARGS="\
--pool h100=http://rl-pool-h100-frontend:8000,http://rl-pool-h100-rl:8001 \
--pool gb200=http://rl-pool-gb200-frontend:8000,http://rl-pool-gb200-rl:8001"
kubectl -n "$NAMESPACE" delete job rl-rollout-harness --ignore-not-found \
    --cascade=foreground
envsubst '${FRONTEND_IMAGE} ${HARNESS_ARGS}' <harness-job.yaml |
    kubectl -n "$NAMESPACE" apply -f -
until kubectl -n "$NAMESPACE" get pods -l job-name=rl-rollout-harness \
    -o jsonpath='{.items[*].status.containerStatuses[*].state}' |
    grep -qE 'running|terminated'; do
    sleep 5
done
kubectl -n "$NAMESPACE" logs -f job/rl-rollout-harness
```

The loop waits until the harness container has started, and `kubectl logs`
then follows its log. The log holds progress lines, one JSON line per sample,
and a summary, and it ends with `every check passed`. To keep only the
samples, filter the log:

```bash
kubectl -n "$NAMESPACE" logs job/rl-rollout-harness |
    grep '^{"round"' >rollouts.jsonl
```

When a check fails, the harness stops and the Job fails. The last log line
names the failed check; when the check fails during the update, it also says
which workers stay paused and on which weights.

The harness runs these steps:

1. It reads `/v1/models` and `/v1/rl/workers` from every pool. It checks that
   every worker has the RL control routes, that no worker appears in two
   pools, and that every worker reports the same weight version. A worker
   that never declared a version serves its startup checkpoint, so the
   harness declares `--startup-version` (default `v1`) on it.
2. It sends a fixed prompt with greedy decoding to every worker, pinned to
   that worker with `nvext.backend_instance_id`, and records the answers.
3. Round 1: it sends 8 groups of 8 samples, alternating pools. Each group is
   one `/v1/completions` request with `n` equal to the group size, so the
   whole group runs on one worker. It asks for the serving worker through
   `nvext.extra_fields` and records the pool, the worker and the weight
   version of every sample.
4. It updates every worker of every pool: `pause_generation` with
   `{"mode": "wait", "clear_cache": true}`, `update_weights_from_disk` with
   `{"model_path": "/checkpoints/v2", "weight_version": "v2"}`,
   `get_weight_version` on every worker, then `resume_generation`.
5. It sends the fixed prompt to every worker again. Every worker must give
   the same answer as the other workers of its pool, and a different answer
   than before the update.
6. Round 2 repeats round 1 on the new weights.

Before and after each round, and while the workers are paused, the harness
checks that every pool still has the same workers and that every worker
reports the expected version.

Why the update cycle looks like this:

- **The harness stops sending groups before it pauses.** A paused worker
  stays in discovery, and the frontend keeps routing requests to it. In mode
  `wait`, the worker rejects them at once, and Dynamo 1.8.0 returns HTTP 500
  to the client.
- **The pause mode is `wait`.** It lets in-flight requests finish first. The
  default mode, `keep`, freezes in-flight and new requests and finishes them
  after resume, on the new weights.
- **The cache is cleared.** In vLLM 0.35.0, which Dynamo 1.8.0 ships, clearing
  the cache on pause lets the reload borrow the key-value (KV) cache memory.
  The update also resets the prefix cache, so no prefix computed with old
  weights survives.
- **The harness checks every response's `status` field.** Control routes
  report errors as `{"status": "error"}` with HTTP status 200.
- **The harness records the version itself.** Responses do not carry the
  weight version.
- **The harness checks every worker's version at every step.** A worker
  whose container restarts comes back unpaused on its startup checkpoint, with
  no declared version. It keeps its `instance_id` and address, because the
  `instance_id` comes from the Pod name, so only the version check catches it.
  A replaced Pod gets a new `instance_id`, which the worker-list check
  catches.

The summary at the end of the log looks like this one, from a run with one
pool on H100 GPUs and one on GB200 GPUs, two workers each:

```text
{
  "summary": {
    "workers": {
      "h100": 2,
      "gb200": 2
    },
    "groups": 16,
    "samples": 128,
    "samples_from_workers_outside_their_pool": 0,
    "versions": [
      "v1",
      "v2"
    ],
    "update_seconds": 3.8,
    "greedy_answers": {
      "h100": {
        "before": " Paris. The capital of Germany is Berlin. The capital of Italy is Rome.",
        "after": " Paris. The capital of France is also the capital of the French Republic. The"
      },
      "gb200": {
        "before": " Paris. The capital of Germany is Berlin. The capital of Italy is Rome.",
        "after": " Paris. The capital of France is also the capital of the Republic of France."
      }
    }
  }
}
every check passed
```

That run reached the two pools, in two clusters, through port-forwards. Inside
one cluster, the same update cycle took 0.3 to 0.4 seconds. With the new
weights, the H100 and GB200 pools give different greedy answers, most likely
because vLLM picks different kernels for each GPU type. Expect this numeric
drift between pools; the trainer must tolerate or correct it.

| Field | Meaning |
|---|---|
| `workers` | Workers found in each pool. |
| `groups`, `samples` | Groups and samples across both rounds. |
| `samples_from_workers_outside_their_pool` | Samples whose serving worker is not listed by the pool that the group was sent to. Must be 0; otherwise the harness exits with status 1. |
| `versions` | The weight version before and after the update. |
| `update_seconds` | Time for pause, update, version check and resume on every worker. |
| `greedy_answers` | One worker's answer per pool to the fixed prompt, before and after the update. |

With real training checkpoints, which differ only a little, the greedy answer
can stay the same after an update. Add `--allow-unchanged-answers` to
`HARNESS_ARGS` to skip that check.

To run the cycle again in the other direction, from `v2` back to `v1`, add
these arguments and repeat Step 4 from the `delete job` command. That run
starts on `v2` and moves every worker to `v1`:

```bash
export HARNESS_ARGS="$HARNESS_ARGS --new-checkpoint /checkpoints/v1 --new-version v1"
```

## If the update fails

The harness stops at the first failed call and says which workers failed.

| Failed step | State of the workers | What to do |
|---|---|---|
| `pause_generation` | The harness resumed the workers that paused; if a resume failed, the error names those workers. No weights changed. A worker whose pause call timed out may still be paused. | Resume the named workers, then run the harness again. |
| The worker-list check while paused | No weights changed. Every worker stays paused, except a new worker, which serves its startup checkpoint. | Resume every worker, then run the harness again. It refuses to start if the workers serve different versions. |
| `update_weights_from_disk` or the version check | Every worker that answered stays paused. A worker that restarted serves its startup checkpoint, unpaused; its call failed with a dropped connection, or it reports version `None`. Some workers may already hold the new weights. | Pause every worker that restarted. Update every worker to one checkpoint, the new one or the previous one, then resume every worker. |
| `resume_generation` | The other workers serve the new version. | Resume the named workers. |

Never resume pools that report different versions. To call one worker's
control routes, port-forward its Pod. The harness names each worker by its
`system_url`, which holds the Pod's IP address; find the Pod with
`kubectl -n "$NAMESPACE" get pods -o wide`. For example, to move a paused
worker back to `v1`:

```bash
kubectl -n "$NAMESPACE" port-forward pod/<worker-pod> 19090:9090 &
PF=$!
curl -sS --retry 5 --retry-connrefused -X POST \
    localhost:19090/engine/update_weights_from_disk \
    -H 'Content-Type: application/json' \
    -d '{"model_path": "/checkpoints/v1", "weight_version": "v1"}'
```

A worker that restarted is not paused, and the update refuses it; pause it
first with `pause_generation` and the body
`{"mode": "wait", "clear_cache": true}`. When the update answers
`"status": "ok"`, resume the worker:

```bash
curl -sS -X POST localhost:19090/engine/resume_generation \
    -H 'Content-Type: application/json' -d '{}'
kill "$PF"
```

To start over instead, delete the worker Pods. Each one comes back unpaused on
its startup checkpoint.

## Pools in Different Clusters

The harness must reach every frontend and every worker's `system_url`, which
is the worker Pod's IP address with port 9090. Inside one cluster the Job
reaches them directly. To reach a pool in another cluster, port-forward its
frontend, its RL listener Service and each worker Pod's port 9090. Then map
each worker's `system_url` to its local port, per pool:

```bash
python3 rollout_harness.py \
    --pool h100=http://localhost:18000,http://localhost:18001 \
    --pool gb200=http://localhost:28000,http://localhost:28001 \
    --system-url-map h100=http://10.0.0.11:9090,http://localhost:19090 \
    --system-url-map h100=http://10.0.0.12:9090,http://localhost:19091 \
    --system-url-map gb200=http://10.1.0.21:9090,http://localhost:29090 \
    --system-url-map gb200=http://10.1.0.22:9090,http://localhost:29091 \
    --output rollouts.jsonl
```

When a pool has map entries, the harness stops if that pool lists a worker
without one, so it never calls a Pod IP address of the wrong cluster.

## Clean up

```bash
kubectl -n "$NAMESPACE" delete job rl-rollout-harness --ignore-not-found
kubectl -n "$NAMESPACE" delete configmap rl-rollout-harness --ignore-not-found
for pool in h100 gb200; do
    kubectl -n "$NAMESPACE" delete dynamographdeployment "rl-pool-$pool"
    kubectl -n "$NAMESPACE" delete service "rl-pool-$pool-rl"
done
```

## Current Limits

- The example uses the Python vLLM worker. The
  [vLLM sidecar backend](../../../docs/fern/pages/developer-guide/knowledge-base/concepts/system-architecture/sidecar-backends.mdx),
  which runs a stock vLLM server beside a Dynamo sidecar process, does not
  support `update_weights_from_disk` or `n` greater than 1 today.
- Every pool uses the same precision. Mixed precision across pools is not
  covered.
- Responses do not carry the weight version, and the frontend does not route
  by version. The harness keeps track.
- A paused worker stays in discovery and rejects new requests, so the caller
  must stop sending before it pauses.
- Requests with `n` greater than 1 need a temperature above 0, at most 128
  choices and a worker `--max-num-seqs` of at least the group size. Dynamo
  does not migrate them to another worker if their worker fails.
