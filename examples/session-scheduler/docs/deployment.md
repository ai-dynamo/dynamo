<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Deployment

> [!WARNING]
> **Experimental.** Most testing so far is in simulation. Check each setting below against your own engines.

The first part deploys the manifests of this example. The rest lists what a deployment of the Dynamo session scheduler needs to see the pool as it is: where the plugin runs, which engine flags it assumes, how the DRAM tier is published, and how to size the budgets.

## Deploy on Kubernetes

The manifests in [`kubernetes/`](../kubernetes) run DeepSeek-V4.1-Flash with vLLM on GB200, with separate prefill and decode workers and a KV pool that the prefill workers share through Mooncake. Each worker uses four GPUs.

| Overlay | Workers | Shared KV pool |
| --- | --- | --- |
| `2p2d` | 2 prefill, 2 decode | About 860 GB |
| `2p2d-small-pool` | 2 prefill, 2 decode | About 170 GB. Tests the scheduler when KV is short; do not copy this size |
| `4p4d` | 4 prefill, 4 decode | About 1.7 TB |

You need a cluster with the Dynamo operator, GB200 nodes with RDMA, and a `model-cache` volume that holds [the model](#download-the-model). The `gke-rdma` component adds the RDMA networks as GKE names them. Replace it if your cluster differs. Run the commands from `examples/session-scheduler`.

The operator must also run its workloads on Grove, which is off by default. The prefill workers read their number from a pod label that only Grove sets (`grove.io/podclique-pod-index`), and without it they do not start. Check that Grove is installed:

```bash
kubectl get crd podcliquesets.grove.io
```

If it is not, turn it on in the Dynamo platform chart with `global.grove.install=true`, or with `global.grove.enabled=true` if you install Grove yourself. An operator of this version needs Grove `v0.2.1-beta1` or later. [Multinode Orchestration](../../../docs/fern/pages/kubernetes/installation/multinode-orchestration.md) has the commands. Do this before you deploy: a deployment that was made without Grove does not move to it, so delete it and create it again.

1. Build the image and push it to your registry: see [Build the image](#build-the-image). **Nobody has built this image from this branch yet,** so expect to fix something. [Installing wheels at start](#for-development-install-wheels-at-start) is the other way. It has run once on GB200: see [What has been tested](run-a-case-on-a-cluster.md#what-has-been-tested).
2. Set `newName` and `newTag` in the `kustomization.yaml` of the overlay you want to use. Every container uses this one image: the frontend, the workers, the state agent and the Mooncake master.

   ```yaml
   images:
   - name: dynamo-session-scheduler   # the name in the manifests; leave it
     newName: <registry>/<repository>
     newTag: <tag>
   ```

   For a private registry, also follow [Pull from a private registry](#pull-from-a-private-registry).
3. Copy the speed table to the base folder. It holds the measured step times of your engine:

   ```bash
   cp ../../lib/router/plugins/session-scheduler/policies/speed-table-gb200-dsv41-tp4.yaml \
     kubernetes/base/speed-table.yaml
   ```

   For another model, GPU or tensor-parallel size, measure your own.
4. Edit the `tiers` in `policy.yaml`. The promises are yours. The engine and cache facts below them must match the deployment.
5. Deploy, and wait until the frontend is ready:

   ```bash
   kubectl kustomize --load-restrictor LoadRestrictionsNone kubernetes/overlays/2p2d | kubectl apply -f -
   kubectl get pods -w
   ```

6. Send one turn:

   ```bash
   kubectl port-forward svc/session-scheduler-frontend 8000:8000 &
   curl -s http://localhost:8000/v1/chat/completions \
     -H 'content-type: application/json' \
     -H 'x-dynamo-session-id: demo-1' \
     -H 'x-dynamo-session-final: true' \
     -H 'x-dynamo-meta-tenant: customer-a' \
     -H 'x-dynamo-meta-tier: gold' \
     -H 'x-dynamo-meta-policy-class: standard' \
     -d '{"model": "deepseek-ai/DeepSeek-V4.1-Flash-1214", "max_tokens": 16,
          "messages": [{"role": "user", "content": "Say hello."}]}'
   ```

   `x-dynamo-session-final` says that this is the session's last turn, so it gives its seat back. Without it the scheduler waits for the next turn.

A user who is told the system is full gets a 429. The client should try again with the same session id. To see the tiers against their promises, import the [dashboard](../observability/README.md).

### Download the model

The workers run offline and load one fixed revision, the one in `kubernetes/base/deploy.yaml`:

| Model | Revision | Size |
| --- | --- | --- |
| [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | `1589ebaad349c28fa53ee02584ff0b48c1728522` | 510 GB |

The claim must be named `model-cache` and allow `ReadWriteMany`, because every worker mounts it. In any pod with Python that mounts it at `/model-cache`, run:

```bash
export HF_HOME=/model-cache
MODEL=deepseek-ai/DeepSeek-V4.1-Flash-1214
REVISION=1589ebaad349c28fa53ee02584ff0b48c1728522

python3 -m pip install huggingface_hub==1.16.4
hf download $MODEL --revision $REVISION
# A download by revision does not say what "main" is, and offline a bare model name needs it.
REPO=$HF_HOME/hub/models--${MODEL//\//--}
mkdir -p $REPO/refs && printf '%s' $REVISION > $REPO/refs/main
```

To run it as a Job instead, copy [the recipe's](../../../recipes/deepseek-v4.1-flash/model-cache/model-download.yaml), and change `MODEL_NAME`, `MODEL_REVISION` and the claim's name.

### Build the image

The manifests need nothing that the repository's own vLLM runtime image does not have:

| Part | Where it comes from |
| --- | --- |
| The session scheduler | The Python bindings link it by default (`custom-policy` feature) |
| Mooncake 0.3.14 or later, with `mooncake_master` | [`requirements.vllm.txt`](../../../container/deps/requirements.vllm.txt) |
| vLLM | The base image, `vllm/vllm-openai`, at the version in [`context.yaml`](../../../container/context.yaml) |

GB200 has Arm CPUs, so build for `linux/arm64`. Use an Arm Linux machine with Docker and BuildKit if you can. On an x86 machine Docker has to emulate Arm, and the Rust build is then very slow. You also need Python with `pyyaml` and `jinja2`.

From the root of a clean checkout:

```bash
IMAGE=<registry>/<repository>:<tag>

python3 container/render.py --framework vllm --target runtime \
  --platform linux/arm64 --output-short-filename
docker build --platform linux/arm64 \
  --build-arg DYNAMO_COMMIT_SHA=$(git rev-parse HEAD) \
  -t "$IMAGE" -f container/rendered.Dockerfile .
```

**Build only this image, the vLLM runtime, from this branch.** The branch pins a commit of [a fork of AISimulate](https://github.com/callanjfox/aisim), and the other images do not fit that:

| Image | What happens |
| --- | --- |
| vLLM runtime | Installs Dynamo without its Python dependencies, so it needs no `aisim` package. The Rust build fetches the fork from GitHub |
| Planner, SGLang, TensorRT-LLM | The build stops. They install a published AISimulate wheel beside Dynamo's, which requires the fork, and `uv` and `pip` refuse the two together |
| Frontend | It would have to compile the fork's Python package, and it has no compiler on purpose. Not tried |

The vLLM image has not been built from this branch either: see [What has been tested](#what-has-been-tested).

The build pulls base images from Docker Hub, `nvcr.io` and `quay.io`. Check the result before you push it:

```bash
docker run --rm --platform linux/arm64 "$IMAGE" bash -c '
  command -v mooncake_master
  python3 -m pip list 2>/dev/null | grep -iE "^(ai-dynamo|vllm|mooncake)"'

docker login <registry>
docker push "$IMAGE"
```

Use a new tag for each build. With a tag that is already on a node, Kubernetes may run the old image. [The container guide](../../../container/README.md) has the other targets and options.

To confirm that the scheduler is in the image, look for `session scheduler enabled with these settings` in the frontend's log after you deploy. An image without it stops with `unknown request-classifier type "session-scheduler"`.

### Pull from a private registry

Create the secret in the namespace you deploy to:

```bash
kubectl create secret docker-registry registry-credentials \
  --docker-server=<registry> --docker-username=<user> --docker-password=<token>
```

The Dynamo operator matches the secret to the image's registry and adds it to the frontend and the workers. It does not manage the Mooncake master, so add the last line below to the `components` list that the overlay's `kustomization.yaml` already has:

```yaml
components:
- ../../../../../recipes/kustomize/components/dynamo-openapi
- ../../components/gke-rdma
- ../../components/pull-secret
```

**Do not add a second `components` list.** It replaces the first one without an error, and the workers then start without RDMA networks. Check that this still prints 8, the RDMA networks of the workers:

```bash
kubectl kustomize --load-restrictor LoadRestrictionsNone kubernetes/overlays/2p2d |
  grep -c 'networking.gke.io.networks/rdma-'
```

### For development: install wheels at start

Without a registry, or to try a change without building an image, run the stock vLLM image and install your wheels each time a container starts. This is slower to start, needs PyPI from every pod, and can pick up different packages on each start. Do not use it in production.

1. On an Arm Linux machine, set up the tools as in [Building from source](../../../docs/fern/pages/developer-guide/advanced-customizations/building-from-source.md), steps 1 to 4. Its glibc must not be newer than the one in the vLLM image, or the install refuses the wheel. Then build both wheels from the root of the checkout:

   ```bash
   mkdir -p dist && cp container/deps/requirements.vllm.txt dist/
   uv build --wheel --out-dir dist
   (cd lib/bindings/python && maturin build --release --out ../../../dist \
     --features kv-indexer,slot-tracker,select-service,mm-routing,ais-forward-pass,request-trace-s3)
   ```

2. Copy the files to `dynamo-wheels` on the `model-cache` volume, through any pod that mounts it. Keep one version of each wheel there:

   ```bash
   kubectl exec <pod> -- mkdir -p /model-cache/dynamo-wheels
   for f in dist/ai_dynamo-*.whl dist/ai_dynamo_runtime-*.whl dist/requirements.vllm.txt; do
     kubectl cp "$f" <pod>:/model-cache/dynamo-wheels/
   done
   ```

3. In the overlay's `kustomization.yaml`, add `dev-wheels` to the `components` list that is there, and change its `images` entry to the vLLM image that `context.yaml` names. Do not add a second list of either: it replaces the first one without an error. The two are then:

   ```yaml
   components:
   - ../../../../../recipes/kustomize/components/dynamo-openapi
   - ../../components/gke-rdma
   - ../../components/dev-wheels
   images:
   - name: dynamo-session-scheduler
     newName: vllm/vllm-openai
     newTag: v0.35.0
   ```

[`start.sh`](../kubernetes/components/dev-wheels/start.sh) installs the files and then runs the container's own command.

### What has been tested

- The Dockerfile renders for `linux/arm64`, and its steps were read. **No image has been built from it for this example.**
- All three overlays render as they are, with each of the other components added, and with all of them. Only the one with two prefill and two decode workers has been deployed with this build, by the development route.
- The published Arm wheel of Mooncake 0.3.14 has `mooncake_master` and the options the manifests give it. vLLM 0.35.0 has the model and the Mooncake connector options they use. Both were checked by reading, not by running.
- The development route has run on GB200 nodes with this version: wheels built from this branch, `start.sh`, the stock `vllm/vllm-openai:v0.35.0` image, two prefill and two decode workers. **The start took 33 minutes** until every worker was ready. Most of it is capturing CUDA graphs, and then compiling and tuning GPU kernels. Until then the workers' health checks answer 503. The kernels go to `/root/.cache/flashinfer`, which the manifests do not keep on a volume, so a new pod compiles them again.
- Our earlier live runs also installed wheels at start, but with another script and a later vLLM build than 0.35.0.

**Known gap:** Mooncake 0.3.14 does not tell the router when the pool drops the last copy of a block, so the scheduler can take a prompt for cached when it is not. It matters when the pool is small enough to evict, as in `2p2d-small-pool`. [The fix](https://github.com/kvcache-ai/Mooncake/pull/5391) is in 0.3.15-rc1. An image picks up 0.3.15 by itself once it is released.

Restarts can leave the same wrong credit. In the example the prefill workers lend the pool its memory, so a worker that stops takes its blocks with it: half of the pool with two workers, all of it when both stop. The frontend keeps its view of the pool for 30 minutes without workers. We have not tested whether 0.3.14 announces blocks that are lost this way. **If all prefill workers restart, restart the frontend too.** It then starts with an empty view of the pool, and forgets all seats and the line.

The same release candidate has a [separate fix](https://github.com/kvcache-ai/Mooncake/pull/5467) for bursts: when a full pool drops many blocks at once, 0.3.14 sends thousands of small event messages, and some can be lost. The fix sends far fewer. It makes a loss less likely, not impossible: see [A shared pool gets no credit](troubleshooting.md#a-shared-pool-gets-no-credit).

## Topology

The plugin runs inside the frontend's KV router, on the prefill hop of a disaggregated deployment:

- **Frontend.** One process per model, started with `--router-mode kv` and `--router-policy-config <file>`. Session state lives in this process. Run one frontend replica per model; a second replica would keep its own seats and lobby.
- **Prefill workers.** Their HBM and DRAM hold each session's context between turns. This is the TOTAL budget.
- **Decode workers.** Their HBM holds the turns in flight. This is the HOT budget.

The prefill hop must be KV-routed. If it runs another router mode, Dynamo serves requests without the scheduler and logs the warning `A request classifier or request queueing is configured, but both run only on a KV-routed prefill hop`. While there is no active prefill pool, requests get a retryable 503 instead of going to decode unclassified.

The prefill workers must share one KV pool. See [Without a shared pool](configuration.md#without-a-shared-pool) for why.

In an aggregated deployment, HOT and TOTAL read the same workers. The example policies assume disaggregated serving.

## Engine flags

The policy file names three step limits of the prefill engine. They must match how each prefill worker runs:

| vLLM flag | Policy key |
| --- | --- |
| `--max-num-batched-tokens` | `engine_and_cache.budget_tokens` |
| `--long-prefill-token-threshold` | `engine_and_cache.long_prefill_tokens` |
| `--long-prefill-token-threshold-adaptive` | `engine_and_cache.adaptive` |

```bash
python3 -m dynamo.vllm \
  --model <model> \
  --disaggregation-mode prefill \
  --long-prefill-token-threshold 1024 \
  --long-prefill-token-threshold-adaptive \
  ...
```

- `--long-prefill-token-threshold 1024` caps how many tokens of one long prefill run in a step, so short warm turns can share the step. The value here is an example.
- `--long-prefill-token-threshold-adaptive` raises that cap to `max_num_batched_tokens / (running + waiting)` when few requests are queued, so a long prefill alone on a worker is not slowed.

Confirm that your vLLM build accepts both flags.

The example policies and manifests agree: 65536 tokens in a step, a long-prompt threshold of 8192, and no adaptive threshold. If you change a flag in the manifest, change the policy with it.

The policies used to say 8192, 1024 and adaptive, which did not match the engines, and the earlier results used those values. In simulation the matching values lowered the error of the first-token forecast in cases A, B and C (from 0.53 to 0.40 seconds in A). The goals were met, and there was no clear difference in on-time share or output: see [Where the numbers come from](how-it-works.md#where-the-numbers-come-from).

Two more settings matter on the workers:

- **`--max-num-seqs` on decode.** Set the number of turns a decode worker can really run at your ITL target. The scheduler reads it from the worker and never places more turns there. Too low a value starves decode, and too high a value leaves the limit to the forecast.
- **`--freeze-gc-after-init`** (or `DYN_VLLM_FREEZE_GC_AFTER_INIT=1`). Python's garbage collector can pause a worker long enough to miss an ITL target. The option is off by default.

## DRAM tier and the TOTAL budget

Seats book every seated family's context against TOTAL: `advanced.total_headroom` times the room for KV between turns. That room is the larger of the prefill workers' HBM and their DRAM, not the sum, because a block in HBM is taken to be in DRAM too. The plugin learns each prefill worker's HBM from its KV cache size. It learns the DRAM in one of two ways.

### A shared KV pool

When the prefill workers share one KV pool, such as Mooncake, start the frontend with `--shared-cache-type vllm_mooncake` and `DYN_MOONCAKE_KV_EVENTS_ENDPOINT`, so that the router credits blocks any worker can load. [KV Cache Offloading](../../../docs/fern/pages/developer-guide/knowledge-base/modular-components/backends/kv-cache-offloading.mdx) has the requirements. Then give the pool's size and speed in `engine_and_cache`:

- `capacity_tokens`: at most the pool's usable bytes divided by the KV bytes of one token, summed over the TP ranks. It replaces whatever DRAM the workers publish. [Size of the pool in tokens](#size-of-the-pool-in-tokens) shows how to get it.
- `load_tokens_per_s`: how fast a prefill worker loads KV from the pool.

Both are typed by hand. If the pool changes size, change the file.

#### Size of the pool in tokens

Three facts give the number for the example's overlays:

- **One token takes 1,050 bytes.** Measured on a live pool with this model and connector: 134,400 bytes per key, and a key holds 128 tokens.
- **GB means GiB here.** The connector reads `100GB` in `mooncake.json` as 100 x 1024<sup>3</sup> bytes. Each prefill GPU process lends that much, so `2p2d` has eight times it.
- **Mooncake starts to evict before the pool is full,** at 90% (`--eviction_high_watermark_ratio` in `mooncake-master.yaml`).

| Overlay | Pool | Holds, tokens | Evicts from | `capacity_tokens` |
| --- | --- | --- | --- | --- |
| `2p2d` | 8 x 100 GiB = 859 GB | 818M | 736M | 610M |
| `2p2d-small-pool` | 8 x 20 GiB = 172 GB | 164M | 147M | 150M |
| `4p4d` | 16 x 100 GiB = 1,718 GB | 1,636M | 1,472M | 1,220M |

**610M and 1,220M are lower than what the pool holds, on purpose.** Our tests used them, and they leave room before the pool evicts. With 150M the small pool runs close to that line. Seats book at most 95% of `capacity_tokens`, by `advanced.total_headroom`.

For another model, measure the bytes per token. Send some long prompts to a deployment with your model, then read the Mooncake master:

```bash
kubectl port-forward svc/mooncake-master 9003:9003 &
curl -s http://localhost:9003/metrics | grep -E '^master_(allocated_bytes|key_count|total_capacity_bytes)'
```

Bytes per token = `master_allocated_bytes` / `master_key_count` / tokens in a key. The tokens in a key are `--kv_events_block_size` in `mooncake-master.yaml` (128 here), which must match your engine's blocks. Then `capacity_tokens` is at most 0.9 x `master_total_capacity_bytes` / bytes per token.

### Host tiers on the workers

A vLLM worker with KVCR in its own process registers the size of its host tier, from `secondary_g2_slots` in `--kv-transfer-config`. The plugin adds these up as the DRAM of the prefill pool.

A pool served by `kvcr-service` registers no size. Set `capacity_tokens` and `load_tokens_per_s` for it, as for any shared pool.

Without a shared pool in the policy, and with no prefill worker registering DRAM, the plugin books seats on HBM alone. After 60 seconds it logs an error that the seated-context pool reports no DRAM, repeats it every 10 minutes, and sets the gauge `dynamo_component_router_plugin_session_scheduler_kv_no_dram` to 1. Scheduling continues; it only seats fewer sessions than the hardware could hold.

## Step table and forward-pass metrics

The plugin forecasts each turn's TTFT and the decode step a new session adds. The forecast starts from the policy file's `speed_table`, and is then fitted, for each worker, to the forward passes the engines report.

1. **Measure a speed table for your model and hardware.** It is required. Measure prefill step time by uncached tokens, and decode step time by batch and context, at the tensor-parallel size you deploy. The [Configuration](configuration.md#speed-table) has the format. The table drives decisions until the fit has enough passes.
2. **Turn on forward-pass metrics on every worker.** Set `DYN_FORWARDPASS_METRIC_PORT` to a free port on each vLLM worker process. The Dynamo Kubernetes operator sets it for you. Without it no passes arrive, and the forecast stays on the speed table.
3. **Publish every pass.** Set `DYN_FPM_PUBLISH_MODE=full` on every worker. By default a worker publishes a pass only when its load changed. The frontend logs a warning when it sees that passes are missing.
4. **Turn on request detail on the prefill workers.** Set `DYN_FPM_REQUEST_DETAIL=1`, so the passes carry the state of each request in the engine's queue. It is off by default, and without it the TTFT forecast is less exact.
5. **Check the forecast.** Run with the forecast audit log on (`DYN_SESSION_SCHEDULER_FORECAST_LOG=1` plus `DYN_SESSION_SCHEDULER_LOG_DIR`) and compare it with the measured passes. See [Forecast Audit Log](monitoring.md#forecast-audit-log).

To forecast the wait before a turn's own prefill, the plugin runs each prefill worker's queue through a model of vLLM's scheduler. That model uses the three step limits in [Engine Flags](#engine-flags).

## Sizing

Two budgets bound the seats:

```text
HOT   = hot_share x decode HBM (per tier: x gate_share, less KV kept for other tiers)
TOTAL = total_headroom x max(prefill HBM, DRAM or shared pool)
seats ~= TOTAL / typical session context
```

For example, 4 prefill workers that each hold 10M tokens in HBM and 50M in DRAM give TOTAL = 0.95 x 4 x 50M = 190M tokens. At a typical context of 200k tokens that is about 950 seats, before the forecasts of TTFT and decode step time limit them.

- **KV-bound pools** (long contexts, small DRAM): seats are set by TOTAL. More DRAM adds seats directly.
- **Compute-bound pools** (many short sessions): seats are set by the forecasts of TTFT and decode step time. Adding decode workers raises the decode batch the ITL target allows; adding prefill workers shortens the prefill queue.
- **The top tier**: a `protect` tier limits its own seats to what KV and compute can serve on time. Size the pool so that the tier's expected peak fits with headroom. Past it, new sessions of the tier wait and then get 429s, and the tier below is crowded out.

## Checklist

- Frontend runs `--router-mode kv --router-policy-config <file>`, one replica per model.
- Gateway sets `x-dynamo-meta-tenant`, `x-dynamo-meta-tier` and `x-dynamo-meta-policy-class` on every request, and strips any the client sent. The tenant is required when more than one customer uses the gateway: without it, one customer's client can reach another's session by its id.
- `engine_and_cache` matches the prefill workers' `--max-num-batched-tokens` and long-prefill flags.
- The KV tier is known: `capacity_tokens` and `load_tokens_per_s` for a shared pool or a KVCR memory service, or host tiers registered by the workers.
- A shared Mooncake pool has `--shared-cache-type vllm_mooncake` on the frontend.
- Every worker sets `DYN_FORWARDPASS_METRIC_PORT` and `DYN_FPM_PUBLISH_MODE=full`; prefill workers also set `DYN_FPM_REQUEST_DETAIL=1`.
- The speed table was measured on your model, GPU and tensor-parallel size, and its path is readable from the router's working directory.
- The alert on KV drift is off where the engines do not report cached KV (see [Troubleshooting](troubleshooting.md#kv-drift-alarms-on-a-healthy-pool)).
