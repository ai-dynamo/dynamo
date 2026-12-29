<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Gemma-4-31B Benchmark Recipe

A single [AIPerf](https://github.com/ai-dynamo/aiperf) trace-replay Job,
[`perf.yaml`](perf.yaml), supports the Gemma-4-31B deployments.

The Job waits for the target model on the Dynamo frontend, runs a short warmup,
replays the configured trace at one `CONCURRENCY` value, and writes raw
artifacts to the `shared-model-cache` persistent volume claim (PVC). The
benchmark Pod prefers the frontend node through `podAffinity`.
Run the commands from the repository root in one shell. Use a separate
namespace for each deployment.

## Targeting a Variant

For GB300, use the [vLLM patch](../vllm/agg-gb300-agentic/perf-patch.yaml)
in step 3 with the default settings in `perf.yaml`. The patch sets the endpoint, affinity,
offline tokenizer cache, connection limit (560) and client resources.

For other targets, edit `perf.yaml` using the table. Set the DGD name in
`podAffinity` as well as the environment variables for the target.

| Variant | DGD affinity | `ENDPOINT` | `TARGET_MODEL` | `TRACE_FILE` | `CONCURRENCY` |
| --- | --- | --- | --- | --- | --- |
| B200 aggregate agentic | `gemma4-31b-agg-b200-agentic` | `gemma4-31b-agg-b200-agentic-frontend:8000` | `nvidia/Gemma-4-31B-IT-NVFP4` | `/model-cache/traces/64k_400_90kv_agent_new_noschedule_short_15perc.jsonl` | `192` |
| GB200 aggregate agentic | `gemma4-31b-agg-gb200-agentic` | `gemma4-31b-agg-gb200-agentic-frontend:8000` | `nvidia/Gemma-4-31B-IT-NVFP4` | `/model-cache/traces/64k_400_90kv_agent_new_noschedule_short_15perc.jsonl` | `192` |
| H200 aggregate agentic | `gemma4-31b-agg-h200-agentic` | `gemma4-31b-agg-h200-agentic-frontend:8000` | `google/gemma-4-31B-it` | `/model-cache/traces/64k_400_90kv_agent_new_noschedule_short_15perc.jsonl` | `32` |
| GB300 vLLM | `gemma4-31b-vllm-gb300-agg` | `gemma4-31b-vllm-gb300-agg-bench:8000` | `nvidia/Gemma-4-31B-IT-NVFP4` | `/model-cache/traces/64k_400_90kv_agent_new_noschedule_short_15perc.jsonl` | `280` |

## Dataset

The benchmark uses an
[AIPerf](https://github.com/ai-dynamo/aiperf) Mooncake-format trace with
`--custom-dataset-type mooncake_trace`. Each JSONL line contains
`input_length`, `output_length`, and `hash_ids` fields.

The trace represents an agentic workload with a median 64K input sequence
length (ISL), median 400-token output sequence length (OSL), and approximately
90% KV-cache reuse. The checked-in path is a symbolic link to the shared trace
under the Kimi K2.6 recipe:

```text
traces/64k_400_90kv_agent_new_noschedule_short_15perc.jsonl
  -> ../../../kimi-k2.6/perf/traces/64k_400_90kv_agent_new_noschedule_short_15perc.jsonl
```

The 15% subset contains 3,541 requests. Its SHA-256 is
`f20d3f2bc83dd1306cda659fbe34e7c4d85ca5497626c98bc0b1c4d2211379d0`.

## Workflow

```bash
export NAMESPACE=your-namespace
```

### 1. Deploy Gemma-4-31B

Follow the deployment instructions in the [Gemma-4-31B guide](../README.md)
and wait for the selected DGD to become ready. For GB300, create the `shared-model-cache` PVC
and use only the [pinned download Job](../model-cache/model-download-gb300.yaml).
Allow the helper and benchmark Pods to schedule on eligible nodes. On
tainted clusters, provide matching tolerations or untainted capacity.

### 2. Stage the trace

If you use a custom PVC name, update `claimName` in both the helper below
and `perf.yaml` to match the deployment. Materialize the Git LFS object and
copy it to the PVC through the helper Pod.

```bash
git lfs pull --include='recipes/kimi-k2.6/perf/traces/64k_400_90kv_agent_new_noschedule_short_15perc.jsonl'

kubectl run pvc-helper -n ${NAMESPACE} \
  --image=busybox:1.36 --restart=Never \
  --overrides='{"spec":{"containers":[{"name":"helper","image":"busybox:1.36","command":["sh","-c","while sleep 3600; do :; done"],"volumeMounts":[{"name":"model-cache","mountPath":"/model-cache"}]}],"volumes":[{"name":"model-cache","persistentVolumeClaim":{"claimName":"shared-model-cache"}}]}}'

kubectl wait --for=condition=Ready pod/pvc-helper \
  -n "${NAMESPACE}" --timeout=120s
TRACE_SOURCE="$(git rev-parse --show-toplevel)/recipes/kimi-k2.6/perf/traces/64k_400_90kv_agent_new_noschedule_short_15perc.jsonl"
kubectl exec -n "${NAMESPACE}" pvc-helper -- mkdir -p /model-cache/traces
kubectl cp "${TRACE_SOURCE}" \
  "${NAMESPACE}/pvc-helper:/model-cache/traces/64k_400_90kv_agent_new_noschedule_short_15perc.jsonl"
```

Keep `pvc-helper` running to fetch the benchmark artifacts.

### 3. Run the benchmark

Run **one** of the following commands. For GB300 vLLM, create a
uniquely named Job. A [headless Service](../vllm/agg-gb300-agentic/bench-service.yaml)
resolves the frontend Pod directly for AIPerf.

```bash
kubectl apply -n "${NAMESPACE}" -f recipes/gemma4-31b/vllm/agg-gb300-agentic/bench-service.yaml
JOB=$(kubectl patch --local --type=strategic \
  -f recipes/gemma4-31b/perf/perf.yaml \
  --patch-file recipes/gemma4-31b/vllm/agg-gb300-agentic/perf-patch.yaml -o yaml | \
  kubectl create -n "${NAMESPACE}" -f - -o name)
```

For B200, GB200 or H200, skip the GB300 command. Remove any completed `gemma4-31b-bench` Job
before you create the next one.

```bash
JOB=$(kubectl create -n "${NAMESPACE}" -f recipes/gemma4-31b/perf/perf.yaml -o name)
```

Wait for the selected Job to complete before reading its logs.

```bash
kubectl wait -n "${NAMESPACE}" --for=condition=Complete "${JOB}" --timeout=10800s
kubectl logs -n "${NAMESPACE}" "${JOB}"
```

### 4. Fetch the artifacts

Read the artifact root from the completed Job and copy it to a new directory.

```bash
ROOT=$(kubectl logs -n "${NAMESPACE}" "${JOB}" | sed -n 's/^Done[.] Root: //p' | tail -n 1)
OUT=$(mktemp -d)
kubectl cp "${NAMESPACE}/pvc-helper:${ROOT:?Missing artifact root}" "${OUT}"
```

### 5. Clean up

For a [concurrency sweep](#concurrency-sweep), defer this step until the final run.

```bash
kubectl delete -n "${NAMESPACE}" "${JOB}" pod/pvc-helper
```

After the last GB300 run, remove the benchmark Service.

```bash
kubectl delete -n "${NAMESPACE}" -f recipes/gemma4-31b/vllm/agg-gb300-agentic/bench-service.yaml
```

## Concurrency Sweep

For a sweep, keep the helper running until the last run. Derive the
deployment from the completed Job's frontend endpoint. Restart its Pods
to clear worker KV caches and routing state. Run this block in Bash.

```bash
(
  set -euo pipefail
  endpoint=$(kubectl get -n "${NAMESPACE}" "${JOB}" \
    -o jsonpath='{.spec.template.spec.containers[0].env[?(@.name=="ENDPOINT")].value}')
  case "$endpoint" in
    gemma4-31b-*-bench:8000) dgd=${endpoint%-bench:8000} ;;
    gemma4-31b-*-frontend:8000) dgd=${endpoint%-frontend:8000} ;;
    *) echo "Unexpected Gemma frontend: $endpoint" >&2; exit 1 ;;
  esac
  selector="nvidia.com/dynamo-graph-deployment-name=$dgd"
  kubectl wait -n "${NAMESPACE}" --for=condition=Complete "${JOB}" --timeout=30s
  count=$(kubectl get pods -n "${NAMESPACE}" -l "$selector" -o name | wc -l)
  test "$count" -gt 0
  kubectl delete -n "${NAMESPACE}" "${JOB}"
  kubectl delete pods -n "${NAMESPACE}" -l "$selector" --timeout=10m
  for attempt in {1..120}; do
    current=$(kubectl get pods -n "${NAMESPACE}" -l "$selector" -o name | wc -l)
    if [ "$current" -eq "$count" ]; then break; fi
    sleep 5
  done
  test "$current" -eq "$count"
  kubectl wait -n "${NAMESPACE}" --for=condition=Ready pod -l "$selector" --timeout=7200s
)
```

After the wait succeeds, update `CONCURRENCY` in the GB300
patch or in `perf.yaml` for other targets. Keep `AIPERF_HTTP_CONNECTION_LIMIT`
above the requested concurrency. Repeat steps 3 and 4 for each point and run
step 5 after the last run. Account for all 3,541 requests before comparing runs.

## GB300 vLLM Results

Dynamo 1.8.0 with vLLM 0.35.0 ran eight TP1 workers across three ARM64
nodes (3 + 3 + 2). Each worker used a batch limit of 32 and 12,288 tokens
per batch, with three MTP draft tokens and unforced acceptance.
The frontend uses `--router-mode kv`. Workers reuse prefixes locally and
leave KV event publication off for the reference runs. The frontend can
log `kv_event_publisher_disabled` because it receives no worker cache updates.

The runs used node-local copies of the pinned snapshots
and a headless Service for the frontend. The portable deployment uses a
shared PVC and the same headless routing for AIPerf. Other jobs used
separate GPUs on the same hosts.

AIPerf 0.11.0 sent five warmup requests at concurrency one, then replayed
all 3,541 records without length caps. Each run started fresh workers and
a fresh frontend. The targets are median time to first token (TTFT) below
5,000 ms and median AIPerf Gen TPS/user of at least 50 on valid responses.
Output tok/s/GPU is aggregate output throughput divided by eight.

| Concurrency | TTFT p50 (ms) | Gen tok/s/user p50 | Output tok/s/GPU | Valid | Errors | Both targets |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 280 | 4,557.45 | 55.57 | 1,283.39 | 3,410 | 131 | Yes |
| 280 repeat | 4,570.33 | 58.81 | 1,410.75 | 3,411 | 130 | Yes |
| 284 | 5,109.52 | 55.92 | 1,319.25 | 3,411 | 130 | No |

The same 130 requests per run exceeded the 262,144-token context limit
and returned HTTP 400. No valid response was empty. Three responses ended
at the context limit with fewer tokens than requested.

The first completed replay at 280 also had one timeout. An earlier attempt ended before AIPerf wrote its summary. Its request records showed 5,059.37 ms median TTFT. The table excludes that attempt and a client startup failure before measurement.

### vLLM Worker KV Events

To reproduce this variant, add the following entries to the vLLM
worker's `args` list before deployment.

```yaml
- --kv-events-config
- '{"publisher":"zmq","topic":"kv-events","endpoint":"tcp://*:5557","enable_kv_cache_events":true}'
```

The frontend registered all eight worker event sources. Its
`dynamo_component_kv_cache_events_applied` counter increased for
`event_type="stored"` and `status="ok"` during the replay.

| Concurrency | TTFT p50 (ms) | Gen tok/s/user p50 | Output tok/s/GPU | Valid | Errors | Both targets |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 280 | 6,066.47 | 61.30 | 1,349.60 | 3,411 | 130 | No |

This run met the generation target and missed the TTFT target. It had the
same 130 context rejections. The reference profile keeps worker events off.

## Tunable Environment Variables

| Variable | Initial value | Notes |
| --- | --- | --- |
| `ENDPOINT` | `gemma4-31b-agg-b200-agentic-frontend:8000` | Change per DGD variant |
| `TRACE_FILE` | `/model-cache/traces/64k_400_90kv_agent_new_noschedule_short_15perc.jsonl` | 3,541-request agentic trace |
| `CONCURRENCY` | `192` | See the target table for published values |
| `TARGET_MODEL` | `nvidia/Gemma-4-31B-IT-NVFP4` | Change per DGD variant; must match `--served-model-name` |

## Artifacts

Results are written under:

```text
/model-cache/perf/<epoch>_<job-name>/
  warmup/
  <model-name>_trace_c<concurrency>_<timestamp>/
    profile_export_aiperf.json
    inputs.json
    ...
```
