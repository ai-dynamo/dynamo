<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Nemotron-3-Super Benchmark Recipe

## GB300 Replays

Complete the [GB300 deployment and smoke test](../README.md#gb300-deployment) first. Use the same shell and repository root. Both the [agentic Job](gb300-agentic.yaml) and [chat Job](gb300-chat.yaml) use the pinned tokenizer, a headless Service for the frontend and AIPerf 0.12.0. The helper verifies the Git LFS file and compresses it for a ConfigMap. It creates a uniquely named Job, waits up to 600 seconds for the pod to become ready, then follows the logs until the benchmark finishes. After the logs end, the helper waits up to 600 seconds for the Job to report `Complete` or `Failed`. It exits with an error on failure or timeout.

Open a second terminal before starting the Job so you can sample KV metrics while the helper follows the logs.

```bash
case "$PROFILE" in
    chat) trace=8k_1k_70kv_chat_new_noschedule_short_15perc.jsonl ;;
    agentic) trace=64k_400_90kv_agent_new_noschedule_short_15perc.jsonl ;;
esac
git lfs pull --include="$BASE/perf/traces/$trace"
bash "$BASE/gb300.sh" benchmark "$PROFILE"
```

### Verify KV Events

The GB300 workers publish attention KV events. The frontend consumes them to track cached prefixes.

Both warm-up bursts and the measured replay run in the same Job. In the second terminal, sample `/metrics` on both workers and the frontend as soon as the logs show the JSON export for `warmup-2/profile_export_aiperf.json`. This marks the end of the second burst. Sample the same endpoints again when the measured replay ends.

- On each worker (port 9090), check that `dynamo_component_kv_publisher_zmq_events_total{stage="accepted",event_type="stored"}` increases.
- On the frontend (port 8000), check that `dynamo_component_kv_cache_events_applied{event_type="stored",status="ok"}` increases and `dynamo_component_router_kv_event_source_mismatch_workers` remains zero.

The worker counts stores accepted from vLLM. The frontend counts stores applied to the routing index. To measure token reuse, divide the change in `vllm:prefix_cache_hits_total` by the change in `vllm:prefix_cache_queries_total`, summing both workers before dividing.

### Replay Summary

Two five-request warm-up bursts at concurrency one precede each 15% replay. Chat sends all 1,805 trace requests at total concurrency 128. Agentic sends all 3,541 at 192. AIPerf uses streaming, 512-token input blocks, seed 42, server token counts and `ignore_eos=true`. The client checks its HTTP connection limit of 1,024 per pool.

The Job saves results to `gb300-mtpv2/perf/<job-name>/full/` on the `model-cache` claim. Use `profile_export_aiperf.json` for aggregate metrics and `profile_export.jsonl` for request errors.

| Workload | Concurrency | TTFT p50 (ms) | Gen tok/s/user p50 | Output tok/s | Output tok/s/GPU | Succeeded | Context rejections | Other errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Agentic | 192 | 256.67 | 70.72 | 13,946.83 | 1,743.35 | 3,411 | 130 | 0 |
| Chat | 128 | 308.78 | 60.39 | 7,208.95 | 901.12 | 1,767 | 38 | 0 |

The targets are median time to first token (TTFT) below 5,000 ms and median AIPerf generation throughput (`output_token_throughput_per_user.p50`) of at least 50 tok/s/user on successful requests. Output per GPU divides `output_token_throughput.avg` by eight and includes reasoning tokens. Dividing aggregate throughput by concurrency gives a separate diagnostic.

Before warm-up, the agentic run checked two 8,016-token prompts with four output tokens each. The chat run checked model discovery and went directly to its two warm-up bursts. The smoke helper uses a shorter prompt to check connectivity. All preflight and warm-up requests are excluded from the results.

The benchmark used per-node copies of the pinned snapshots and persistent compiler caches. The portable deployment uses shared storage for checkpoints and pod-local compiler caches, which can change startup time.

### Agentic Results

The agentic replay met both targets. The 130 HTTP 400 responses exceeded the 262,144-token context. In 1,836 responses the token budget ended during reasoning. Aggregate output divided by concurrency was 72.64 tok/s.

Across 152 samples during the middle 60% of dispatches, the frontend handled a median of 192 requests in flight (range 191–192). The workers had a combined median of 191 running and 0 waiting. Client traces showed no connection-pool waits.

After warm-up, the two worker relays accepted 2,707 and 2,520 store events. The frontend applied 5,227 stores during the replay. It recorded 37 duplicate-store warnings.

### Chat Results

The chat replay met both targets. The 38 HTTP 400 responses exceeded the 262,144-token context. In 484 responses the token budget ended during reasoning. Aggregate output divided by concurrency was 56.32 tok/s.

Across 70 samples during the middle 60% of dispatches, the frontend handled a median of 128 requests in flight (range 127–128). The workers had a combined median of 127 running and 0 waiting. Client traces showed no connection-pool waits.

After warm-up, the two worker relays accepted 959 and 1,043 store events. The frontend applied 2,002 stores during the replay. It recorded 58 duplicate-store warnings.

### Release the GPUs

To release the GPUs after the Job finishes, remove only the DGD. Keep the claim for future runs. For an independent repeat, redeploy and wait for fresh workers and frontend before running the smoke test and replay again.

```bash
kubectl delete -n "$NAMESPACE" "dgd/nemotron-3-super-gb300-$PROFILE" --cascade=foreground --wait=true --timeout=15m
```

## B200 and H200 Replays

The [AIPerf](https://github.com/ai-dynamo/aiperf) Job in [perf.yaml](perf.yaml) covers B200 and H200 chat and agentic deployments. Set the endpoint, trace, model and concurrency for the selected target.

The Job waits for `GET /v1/models` on the DGD frontend to return the configured `TARGET_MODEL` (up to ~1h by default), runs a short warmup, then replays the configured trace at a single `CONCURRENCY` value and writes raw artifacts to the shared `model-cache` PVC.

The bench pod is **co-located with the DGD frontend** (`podAffinity` on the frontend's host) so client → server traffic stays on a single node.

### Targeting a Variant

Edit the `env` block in [perf.yaml](perf.yaml):

| Variant target           | `ENDPOINT`                                            | `TARGET_MODEL`                                            | `TRACE_FILE` (chat / agent)                                             |
| ------------------------ | ----------------------------------------------------- | --------------------------------------------------------- | ----------------------------------------------------------------------- |
| B200 agg, chat workload  | `nemotron-3-super-b200-chat-frontend:8000`      | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4` | `/model-cache/traces/8k_1k_70kv_chat_new_noschedule.jsonl`    |
| B200 agg, agent workload | `nemotron-3-super-b200-agentic-frontend:8000`   | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4` | `/model-cache/traces/64k_400_90kv_agent_new_noschedule.jsonl` |
| H200 agg, chat workload  | `nemotron-3-super-h200-chat-frontend:8000`      | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8`   | `/model-cache/traces/8k_1k_70kv_chat_new_noschedule.jsonl`    |
| H200 agg, agent workload | `nemotron-3-super-h200-agentic-frontend:8000`   | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8`   | `/model-cache/traces/64k_400_90kv_agent_new_noschedule.jsonl` |

Both DGDs of a given SKU serve the same `--served-model-name`, so either trace can be replayed against either DGD by swapping `TRACE_FILE`. `TARGET_MODEL` only changes between B200 (NVFP4) and H200 (FP8).

If you run more than one benchmark in the same namespace, also update `metadata.name` / `labels.app` so jobs and artifact directories stay distinct.

### Dataset

The benchmark replays a [Mooncake-format](https://github.com/kvcache-ai/Mooncake) trace via `aiperf --custom-dataset-type mooncake_trace`. Each JSONL line describes one request (`input_length`, `output_length`, `hash_ids`).

Trace flavours expected on the PVC:

- **Chat** — `/model-cache/traces/8k_1k_70kv_chat_new_noschedule.jsonl`
- **Agent** — `/model-cache/traces/64k_400_90kv_agent_new_noschedule.jsonl`

For shorter runs (smoke tests, faster iteration), point `TRACE_FILE` at a smaller variant of the same trace rather than capping run time. Typical staging:

```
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

Before deploying, do these adjustments to the DGD:
- (H200 only) Change the `SPECULATIVE_CONFIG` env to point to `key: speculative-config-synthetic` if you want a fixed-AL synthetic MTP run.
- Modify the worker `replicas` to match your desired target.

#### 2. Stage the trace on the PVC

Spin up a short-lived helper pod that mounts `model-cache`, then `kubectl cp` the traces in:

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
kubectl logs -n ${NAMESPACE} -l job-name=nemotron-3-super-bench -f

# Wait for completion (2h hard cap on the Job)
kubectl wait --for=condition=Complete \
  job/nemotron-3-super-bench \
  -n ${NAMESPACE} --timeout=7200s
```

#### 4. Fetch artifacts

```bash
kubectl cp ${NAMESPACE}/pvc-helper:/model-cache/perf/<epoch>_nemotron-3-super-bench ./results
```

#### 5. Cleanup

```bash
kubectl delete job nemotron-3-super-bench -n ${NAMESPACE}
kubectl delete pod pvc-helper -n ${NAMESPACE}   # if you kept it around
```

### Running a concurrency sweep

`perf.yaml` runs a **single** `CONCURRENCY` value. To measure multiple concurrencies you must clear server state between runs — otherwise residual KV cache / prefix-cache hits from the previous run skew results.

For each concurrency value you want to measure:

```bash
# 1. Delete the previous bench job
kubectl delete job nemotron-3-super-bench -n ${NAMESPACE} --ignore-not-found

# 2. Drop KV / prefix-cache by deleting the worker pods; Grove respawns them
#    (Dynamo workers are PodClique pods, not k8s Deployments — `kubectl rollout
#    restart deployment ...` is a silent no-op against the Grove resource chain.)
DGD=nemotron-3-super-b200-chat   # or any of the four variants
kubectl delete pods -n ${NAMESPACE} \
  -l nvidia.com/dynamo-graph-deployment-name=${DGD},nvidia.com/dynamo-component-type=worker

# 3. Bump CONCURRENCY in perf.yaml, then re-apply
kubectl apply -f perf.yaml -n ${NAMESPACE}
kubectl wait --for=condition=Complete job/nemotron-3-super-bench -n ${NAMESPACE} --timeout=7200s
```

(The bench Job's `wait_for_model_ready` loop handles the worker restart window — it re-polls `/v1/models` until the frontend reports ready again.)

### Tunable environment variables

Edit the `env` block on the `Job` to adjust:

| Variable       | Default                                                          | Notes                                                                           |
| -------------- | ---------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| `ENDPOINT`     | `nemotron-3-super-b200-chat-frontend:8000`                 | DGD frontend service:port — change per variant                                  |
| `TRACE_FILE`   | `/model-cache/traces/8k_1k_70kv_chat_new_noschedule.jsonl` | Swap to agent or to a smaller subset (`...short_15perc.jsonl`) for shorter runs |
| `CONCURRENCY`  | `24`                                                             | Single value — see [Running a concurrency sweep](#running-a-concurrency-sweep)  |
| `TARGET_MODEL` | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4`                 | Must match `--served-model-name` on the DGD frontend (NVFP4 for B200, FP8 for H200) |

### Artifacts

Results are written to:

```
/model-cache/perf/<epoch>_<job-name>/
  warmup/
  NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4_trace_c<concurrency>_<timestamp>/
    profile_export.json
    inputs.json
    ...
```
