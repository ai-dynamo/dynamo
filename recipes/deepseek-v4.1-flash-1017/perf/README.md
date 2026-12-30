<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Performance benchmark

`perf.yaml` is a Kubernetes Job that replays the public AgentX multi-turn coding-agent trace
(`semianalysis_cc_traces_weka_062126`, aiperf scenario `inferencex-agentx-mvp`) against one deployed recipe at one
concurrency, for a 3600 s measured window after a warmup phase. The dataset is downloaded from Hugging Face at start,
so the Job needs outbound access and no token.

## Variants

The endpoint is `http://<dgd-name>-frontend:8000` in the namespace you deploy to. Set `CONCURRENCY` to the value below
for the variant to reproduce its published result, and size the client with `CLIENT_MEMORY_REQUEST` /
`CLIENT_MEMORY_LIMIT` (aiperf keeps every request record in memory).

| Recipe | DGD name | GPUs | `CONCURRENCY` | Client memory (request / limit) |
|---|---|---|---|---|
| `agg-h200-agentx` | `dsv41-flash-h200-agg` | 4 | 111 | 64Gi / 160Gi |
| `disagg-h200-agentx` | `dsv41-flash-h200-disagg` | 16 | 600 | 64Gi / 160Gi |
| `agg-b200-agentx` | `dsv41-flash-b200-agg` | 4 | 890 | 64Gi / 160Gi |
| `disagg-b200-agentx` | `dsv41-flash-b200-disagg` | 28 | 6800 | 384Gi / 768Gi |
| `agg-gb300-agentx` | `dsv41-flash-gb300-agg` | 4 | 1350 | 64Gi / 160Gi |
| `disagg-gb300-agentx` | `dsv41-flash-gb300-disagg` | 4 | 1450 | 64Gi / 160Gi |

tok/s/GPU is the total output tokens per second printed in the aiperf summary, divided by the GPU count. A point passes
when decode p50 is at least 50 tok/s/user, TTFT p50 is under 2 s and errors are under 5%.

## Synthetic acceptance

The trace carries hashed filler blocks instead of real text, so a real DSpark acceptance length measured on it is not
representative. The published points force the acceptance length measured on SPEED-Bench at 5 draft tokens (3.19 on
H200, 3.4 on B200 and GB300; the length includes the bonus token). To reproduce them, replace the `--speculative-config`
value on every worker (both roles for disaggregated targets) with the line below. It replaces the whole value, so it
applies to every target as shipped, including `disagg-b200-agentx` and `disagg-gb300-agentx`, which run adaptive
verification off:

```text
{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"synthetic","synthetic_acceptance_length":<3.19 or 3.4>,"enable_adaptive_verification":false,"revision":"1bae0e1088993b9b82de08f59de5be5a34e42170"}
```

Synthetic acceptance fabricates accepted tokens, so the output text is meaningless and the throughput is an upper bound.
Use it for benchmarking only, never for serving or accuracy. With the shipped real-acceptance config the Job measures
a different workload and the result is not comparable to the published numbers.

## Run

Set `NAMESPACE` to your deployment namespace. Deploy the target and verify a completion request before running the Job.
This example uses the aggregated GB300 profile.

```bash
kubectl apply -f recipes/deepseek-v4.1-flash-1017/vllm/agg-gb300-agentx/deploy.yaml -n "$NAMESPACE"
```

Run the following block in Bash with a fresh cache salt. It waits up to 30 minutes for the pod to start, then
follows the log until the benchmark finishes. If the pod already succeeded or failed, it saves the log immediately.

```bash
(
  set -eo pipefail
  export CONCURRENCY=1350
  CACHE_SALT=$(openssl rand -hex 12)
  export CACHE_SALT
  ENDPOINT=http://dsv41-flash-gb300-agg-frontend:8000 \
    CLIENT_MEMORY_REQUEST=64Gi CLIENT_MEMORY_LIMIT=160Gi \
    envsubst '$CONCURRENCY $ENDPOINT $CACHE_SALT $CLIENT_MEMORY_REQUEST $CLIENT_MEMORY_LIMIT' \
    < recipes/deepseek-v4.1-flash-1017/perf/perf.yaml | kubectl apply -f - -n "$NAMESPACE"

  job=dsv41-flash-agentx-perf
  log="perf-c${CONCURRENCY}.log"
  deadline=$((SECONDS + 1800))
  pod_status='{range .items[*]}{.status.phase}{" "}{.status.conditions[?(@.type=="Ready")].status}{end}'
  while true; do
    remaining=$((deadline - SECONDS))
    if (( remaining <= 0 )); then
      echo "Timed out waiting for $job to start" >&2
      exit 1
    fi
    state=$(kubectl get pods -n "$NAMESPACE" -l "job-name=$job" \
      -o "jsonpath=$pod_status" --request-timeout="${remaining}s")
    case "$state" in
      Succeeded*|Failed*) kubectl logs -n "$NAMESPACE" "job/$job" | tee "$log"; break ;;
      "Running True") kubectl logs -n "$NAMESPACE" -f "job/$job" | tee "$log"; break ;;
    esac
    sleep 1
  done

  if [[ "$state" == Failed* ]] || ! grep -qx 'RC=0' "$log" || ! grep -qx AGENTX_DONE "$log"; then
    echo "$job failed or the log is incomplete. Check $log and the Job status." >&2
    exit 1
  fi
)
```

After AIPerf exits, the Job prints `RC=<exit code>` and `AGENTX_DONE` even if AIPerf fails.

If the stream disconnects, reconnect to the same Job. Use the same concurrency in the filename. Keep the log
because deleting the pod removes the artifacts in its `emptyDir` volume.

```bash
kubectl logs -n "$NAMESPACE" -f job/dsv41-flash-agentx-perf | tee perf-c1350.log
```

The run is over when the log ends with `AGENTX_DONE`, or when the Job shows `Complete` or `Failed`:

```bash
kubectl get job dsv41-flash-agentx-perf -n "$NAMESPACE" -o jsonpath='{.status.conditions[?(@.status=="True")].type}{"\n"}'
```

Only then delete the Job (its name is fixed, so delete it before the next run):

```bash
kubectl delete job dsv41-flash-agentx-perf -n "$NAMESPACE"
```

## Notes

- **Warmup is part of the run and grows with concurrency.** The agentic scenario completes about 1.07 requests per
  concurrent session before the measured window starts. Warmup sends requests nearly one at a time and speeds up as it
  goes, so the GPUs look idle at first. At 600 (`disagg-h200-agentx`) the Job took about 2.5 hours end to end, and at
  6,800 (`disagg-b200-agentx`) about 7 hours 20 minutes; `activeDeadlineSeconds` is 16 hours.
- **Size the client for the request count.** aiperf keeps every record in memory, about 1 GiB per 1,000 requests; with
  a 160 GiB limit it was OOM-killed near 157,000 requests. `disagg-b200-agentx` completes about 362,000 requests in
  the hour, so it needs 384Gi / 768Gi (table above). The other targets stay under 70,000.
- **Keepalive.** At high concurrency hundreds of requests wait for their first token at the end of warmup. The Job
  allows 5 keepalive probes and a 5-minute TCP user timeout (`AIPERF_HTTP_TCP_KEEPCNT`, `AIPERF_HTTP_TCP_USER_TIMEOUT`)
  so aiperf does not drop those connections.
- **Session affinity needs the header.** The Job sets `AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=1`, which
  makes the Dynamo router pin each trajectory to one worker. Without it, multi-worker results are much worse.
- On arm64 nodes the Job compiles one dependency (`crick`), so the first minutes show a package build.
