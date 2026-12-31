<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Qwen3.8-Flash-Next Benchmark Recipe

Use [the GB300 replay](#gb300-agentic-replay) for the two-node ARM64 deployment.
The B200 and GB300 Jobs use the same 15% agentic trace but different runtimes and cache paths.

## GB300 agentic replay

[Deploy the two TP4 workers and run the smoke test](../README.md#gb300-agentic-deployment)
before each measurement. Use a fresh frontend and empty worker prefix caches. Keep `NAMESPACE`
set to that deployment's namespace. Run from `recipes/qwen3.8-flash-next` in a Git LFS checkout.

```bash
git lfs pull --include="recipes/qwen3.8-flash-next/perf/traces/64k_400_90kv_agent_new_noschedule_short_15perc.jsonl"
bash gb300.sh benchmark
```

The [helper](../gb300.sh) checks the trace checksum and stages the compressed trace in
`qwen38fn-gb300-trace`. It creates a uniquely named [Job](gb300.yaml), waits for its pod to start,
follows its logs and checks for completion or failure. A pod that has already exited still has its logs
printed. If the log stream disconnects, use the Job name printed after `Created` to check its status.

The Job verifies the 3,541-request trace and the 1,024 connection limit per HTTP pool. AIPerf 0.12.0
warms up with 32 requests at concurrency 24. It then replays the full trace at total concurrency 98
with seed 42, 512-token input blocks, server token counts, streaming, `ignore_eos=true` and a
1,200-second request timeout. The measured warm-up had 31 successes and one context
rejection. The smoke and warm-up requests are excluded from the results.

### Collect results

Use the generated name without the `job.batch/` prefix. The Job writes to
`qwen38fn-gb300/perf/<job-name>/` on the `shared-model-cache` PVC. Before deleting the deployment,
copy the output through the frontend's read-only mount. The benchmark pod can already have exited.

```bash
JOB_NAME=replace-with-generated-job-name
kubectl get job -n "$NAMESPACE" "$JOB_NAME"
kubectl logs -n "$NAMESPACE" "job/$JOB_NAME"
FRONTEND=$(kubectl get pods -n "$NAMESPACE" \
  -l nvidia.com/dynamo-graph-deployment-name=qwen38fn-gb300-agg,nvidia.com/dynamo-component-type=frontend \
  -o jsonpath='{.items[0].metadata.name}')
kubectl cp -n "$NAMESPACE" -c main "$FRONTEND:/shared-model-cache/perf/$JOB_NAME" "./$NAMESPACE-$JOB_NAME"
```

Read `full/profile_export_aiperf.json` for the measured run. Compare `warmup-events.json` with
`full-events.json`. The Job requires increases in accepted stores on **each** worker
(`dynamo_component_kv_publisher_zmq_events_total`) and successful store applications on the frontend
(`dynamo_component_kv_cache_events_applied`). It checks that the router reports zero mismatched
event sources. Prefix cache hits alone cannot establish event delivery.

### Measured GB300 performance

The targets are TTFT p50 below 5,000 ms and AIPerf Gen TPS/user p50 of at least 50 tok/s/user.
Both percentiles cover successful requests. Use `output_token_throughput_per_user.p50` for the
user rate and `output_token_throughput.avg` divided by eight for system output per GPU.

| Concurrency | TTFT p50 (ms) | Gen tok/s/user p50 | Output tok/s/GPU | Succeeded | Context rejections | Other errors | Both targets met |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 96 | 692.07 | 51.180 | 485.74 | 3,411 | 130 | 0 | Yes |
| **98** | **714.12** | **50.973** | **473.03** | **3,411** | **130** | **0** | **Yes** |
| 99 | 744.32 | 49.896 | 470.49 | 3,411 | 130 | 0 | No |
| 100 | 693.46 | 49.849 | 482.32 | 3,411 | 130 | 0 | No |
| 128 | 763.40 | 41.187 | 517.35 | 3,410 | 130 | 1 | No |

**98 was the highest passing concurrency tested.** Each point has one full replay. The 130 HTTP 400
responses exceeded the 262,144-token context. One successful request had room for 2,998 of its 8,578
requested output tokens. At 128, one additional request timed out.

At 98, the two relays accepted 8,447 and 9,275 stores during measurement. The router applied
17,716 stores and 6,063 removals with zero source mismatches. It logged 2,775 duplicate-store
warnings. Relay and router counts measure different stages and do not establish one-to-one delivery.
The workers recorded a combined 75.01% prefix hit rate and accepted 28.57% of proposed draft tokens.

The measurements used pinned node-local checkpoint copies and persistent compiler caches. The
portable deployment uses a shared ReadWriteMany checkpoint and a separate ephemeral compiler cache
per worker. Cold starts can differ. The measurements used `eth0` for NCCL and Gloo. The portable
deployment lets those libraries select the interface.

### Repeat with fresh caches

After collecting results, edit `CONCURRENCY` in `perf/gb300.yaml`. Delete the old deployment before
recreating it to clear worker and router state while keeping the checkpoint and previous results.

```bash
MANIFEST=vllm/agg-gb300-agentic-8gpu/deploy.yaml
kubectl delete -n "$NAMESPACE" -f "$MANIFEST" --wait=true --timeout=10m
kubectl apply -n "$NAMESPACE" -f "$MANIFEST"
kubectl wait -n "$NAMESPACE" --for=condition=Ready dgd/qwen38fn-gb300-agg --timeout=90m
bash gb300.sh smoke
bash gb300.sh benchmark
```

## B200 replay

The remaining sections apply only to B200. Run these commands from `recipes/qwen3.8-flash-next/perf`. The [AIPerf](https://github.com/ai-dynamo/aiperf)
Job in [perf.yaml](perf.yaml) covers the B200 variants.

The Job waits for `GET /v1/models` on the DGD frontend to return the configured `TARGET_MODEL` (up to ~1h by default), runs a short warmup, then replays the configured trace at a single `CONCURRENCY` value and writes raw artifacts to the shared `model-cache` PVC.

The bench pod is **co-located with the DGD frontend** (`podAffinity` on the frontend's host) so client → server traffic stays on a single node.

### Targeting a variant

Edit the `env` block in [perf.yaml](perf.yaml):

| Variant target | `ENDPOINT` | `TARGET_MODEL` | `TRACE_FILE` |
| ------------------------ | -------------------------------------------------- | ----------------------------------- | ----------------------------------------------------------------------- |
| B200 agg (4-GPU) | `qwen38fn-agg-b200-agentic-frontend:8000` | `Inferact/Qwen3.8-Flash-Next-NVFP4` | `/model-cache/traces/64k_400_90kv_agent_new_noschedule_short_15perc.jsonl` |
| B200 agg (8-GPU) | `qwen38fn-agg-b200-agentic-8gpu-frontend:8000` | `Inferact/Qwen3.8-Flash-Next-NVFP4` | `/model-cache/traces/64k_400_90kv_agent_new_noschedule_short_15perc.jsonl` |
| B200 agg (12-GPU) | `qwen38fn-agg-b200-agentic-12gpu-frontend:8000` | `Inferact/Qwen3.8-Flash-Next-NVFP4` | `/model-cache/traces/64k_400_90kv_agent_new_noschedule_short_15perc.jsonl` |
| B200 disagg (1P1D) | `qwen38fn-disagg-b200-agentic-frontend:8000` | `Inferact/Qwen3.8-Flash-Next-NVFP4` | `/model-cache/traces/64k_400_90kv_agent_new_noschedule_short_15perc.jsonl` |
| B200 disagg (2P1D) | `qwen38fn-disagg-b200-agentic-2p1d-frontend:8000` | `Inferact/Qwen3.8-Flash-Next-NVFP4` | `/model-cache/traces/64k_400_90kv_agent_new_noschedule_short_15perc.jsonl` |

Also update the `podAffinity` `values` list to include your deployed DGD name, and `metadata.name` / `labels.app` if you run multiple jobs in the same namespace.

### Dataset

The benchmark replays a [Mooncake-format](https://github.com/kvcache-ai/Mooncake) trace via `aiperf --custom-dataset-type mooncake_trace`. Each JSONL line describes one request (`input_length`, `output_length`, `hash_ids`).

**Agentic trace** — `64k_400_90kv_agent_new_noschedule_short_15perc.jsonl`:

| Metric | Value |
| ------ | ----- |
| Requests | 3,541 (15% subset) |
| ISL median | 67,585 |
| ISL p90 | 101,392 |
| OSL median | 399 |
| OSL p90 | 6,943 |
| Prefix reuse (trace design) | ~90% (shared ~57.6K-token system prompt) |
| Shared system prompt | ~57,600 tokens |

For shorter runs (smoke tests, faster iteration), use a smaller subset. Typical staging:

```text
/model-cache/traces/<flavour>.jsonl                 # full
/model-cache/traces/<flavour>_short_30perc.jsonl    # ~30% subset
/model-cache/traces/<flavour>_short_15perc.jsonl    # ~15% subset
```

These are workload-shape traces (not model-specific). Stage your own Mooncake-format JSONLs at the path you set in `TRACE_FILE`.

### Workflow

```bash
export NAMESPACE=your-namespace
```

#### 1. Deploy the DGD

See instructions in the [recipe README](../README.md).

#### 2. Stage the trace on the PVC

The benchmark pod **auto-downloads** the trace from GitHub if it's not
already on the PVC. No manual staging is required.

If you prefer to pre-stage traces manually (e.g. for air-gapped clusters),
spin up a short-lived helper pod that mounts `model-cache`, then `kubectl cp`
the traces in:

```bash
kubectl run pvc-helper -n ${NAMESPACE} \
  --image=busybox:1.36 --restart=Never \
  --overrides='{"spec":{"containers":[{"name":"helper","image":"busybox:1.36","command":["sleep","3600"],"volumeMounts":[{"name":"model-cache","mountPath":"/model-cache"}]}],"volumes":[{"name":"model-cache","persistentVolumeClaim":{"claimName":"model-cache"}}]}}' \
  --command -- sleep 3600

kubectl cp ./traces ${NAMESPACE}/pvc-helper:/model-cache/
```

Keep `pvc-helper` around for fetching artifacts later, or `kubectl delete pod pvc-helper -n ${NAMESPACE}` once you're done staging.

#### 3. Run the benchmark

```bash
kubectl apply -f perf.yaml -n ${NAMESPACE}

# Stream logs
kubectl logs -n ${NAMESPACE} -l job-name=qwen38fn-bench -f

# Wait for completion (2h hard cap on the Job)
kubectl wait --for=condition=Complete \
  job/qwen38fn-bench \
  -n ${NAMESPACE} --timeout=7200s
```

#### 4. Fetch artifacts

First, create a helper pod with the PVC mounted:

```bash
kubectl run pvc-helper --image=alpine --restart=Never --rm -i -n ${NAMESPACE} -- sh -c 'cat /model-cache/perf' --overrides='{"spec":{"containers":[{"name":"pvc-helper","volumeMounts":[{"name":"model-cache","mountPath":"/model-cache"}]}],"volumes":[{"name":"model-cache","persistentVolumeClaim":{"claimName":"model-cache"}}]}}'
```

Or, to copy results locally:

```bash
kubectl run pvc-helper --image=alpine --restart=Never -- sleep 300 -n ${NAMESPACE}
kubectl wait --for=condition=Ready pod/pvc-helper -n ${NAMESPACE} --timeout=60s
kubectl cp ${NAMESPACE}/pvc-helper:/model-cache/perf/<epoch>_qwen38fn-bench ./results
kubectl delete pod pvc-helper -n ${NAMESPACE}
```

#### 5. Cleanup

```bash
kubectl delete job qwen38fn-bench -n ${NAMESPACE}
kubectl delete pod pvc-helper -n ${NAMESPACE}   # if you kept it around
```

### Running a concurrency sweep

`perf.yaml` runs a **single** `CONCURRENCY` value. To measure multiple concurrencies you must clear server state between runs — otherwise residual KV cache / prefix-cache hits from the previous run skew results.

For each concurrency value you want to measure:

```bash
# 1. Delete the previous bench job
kubectl delete job qwen38fn-bench -n ${NAMESPACE} --ignore-not-found

# 2. Drop KV / prefix-cache by deleting the worker pods; Grove respawns them
DGD=qwen38fn-agg-b200-agentic   # or qwen38fn-agg-b200-agentic-8gpu or qwen38fn-disagg-b200-agentic
kubectl delete pods -n ${NAMESPACE} \
  -l nvidia.com/dynamo-graph-deployment-name=${DGD},nvidia.com/dynamo-component-type=worker

# 3. Bump CONCURRENCY in perf.yaml, then re-apply
kubectl apply -f perf.yaml -n ${NAMESPACE}
kubectl wait --for=condition=Complete job/qwen38fn-bench -n ${NAMESPACE} --timeout=7200s
```

Recommended concurrency sweep for B200: C=4, 8, 16, 24, 32.

### Tunable environment variables

Edit the `env` block on the `Job` to adjust:

| Variable       | Default                                                                      | Notes                                                                           |
| -------------- | ---------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| `ENDPOINT`     | `qwen38fn-agg-b200-agentic-frontend:8000`                               | DGD frontend service:port — change per variant                                  |
| `TRACE_FILE`   | `/model-cache/traces/64k_400_90kv_agent_new_noschedule_short_15perc.jsonl` | Swap to a smaller subset for shorter runs                                       |
| `CONCURRENCY`  | `24`                                                                         | Single value — see [Running a concurrency sweep](#running-a-concurrency-sweep)  |
| `TARGET_MODEL` | `Inferact/Qwen3.8-Flash-Next-NVFP4`                                          | Must match `--served-model-name` on the DGD frontend                             |

### Artifacts

Results are written to:

```text
/model-cache/perf/<epoch>_<job-name>/
  warmup/
  Qwen3.8-Flash-Next-NVFP4_trace_c<concurrency>_<timestamp>/
    profile_export_aiperf.json
    profile_export_aiperf.csv
    inputs.json
    ...
```
