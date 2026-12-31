<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Quickstart

> [!WARNING]
> **Experimental.** Keys and log lines can change between builds.

This page starts Dynamo with disaggregated prefill and decode workers, a frontend with the session scheduler, and sends requests with tenant, tier and class headers. Run it on mock workers (`dynamo.mocker`, no GPU) to see how the plugin behaves, or on two GPUs with vLLM. Both use the same policy file. Its speed table holds placeholder step times, enough to see the plugin work. Measure your own before you judge performance (see [Deployment](deployment.md#step-table-and-forward-pass-metrics)).

## Prerequisites

Real use needs a KV pool that all prefill workers share. This page runs without one, which is enough to see seats, holds and refusals, but not to judge performance.

- A Dynamo build whose router plugin catalog includes `session-scheduler`. To build it from this repository, do steps 1 to 4 of [Building from source](../../../docs/fern/pages/developer-guide/advanced-customizations/building-from-source.md), then run this from the root:

  ```bash
  (cd lib/bindings/python && maturin develop --uv --release --features ais-forward-pass)
  uv pip install -e .
  ```

  Step 1 there installs `libclang-dev`, which every build needs. The default features include `custom-policy`, which links the scheduler. `ais-forward-pass` is for the [simulation suites](../simulation/README.md), so that one build does for both. An older build fails at startup with an unknown classifier type.

  **Keep `--release`.** With a debug build the frontend crashed on the first request, with or without this scheduler, because it ran out of stack. `RUST_MIN_STACK=16777216` in the frontend's environment avoided that for the one request we tried.
- For mock workers: nothing else. The mocker needs no GPU; it downloads the model's tokenizer and config from Hugging Face.
- `jq`, only for the commands that summarize the decision logs in [Load Several Tiers](#load-several-tiers).
- For GPUs: two GPUs, vLLM, and the NIXL setup from the [disaggregated router launch script](../../../examples/backends/vllm/launch/disagg_router.sh). The vLLM build must accept `--long-prefill-token-threshold` and `--long-prefill-token-threshold-adaptive`.

## Write the policy file

Save the following as `session.yaml`. The router reads `policy_classes`, `default_policy_class`, `request_classifier.type` and `worker_selection`. The plugin's own keys sit under `request_classifier.parameters`.

```yaml
policy_classes:
  - name: standard
    slo_ttft_ms: 8000
    slo_itl_ms: 40
    queue_policy: edf
    quantum: 4
  - name: best_effort
    slo_itl_ms: 100
    queue_policy: edf
    quantum: 1
default_policy_class: standard

request_classifier:
  type: session-scheduler
  parameters:
    tier_order: [gold, silver, bronze]   # best first
    tiers:
      gold:   {on_time: 0.9, when_full: protect, max_wait_s: 180}
      silver: {on_time: 0.7, when_full: cycle, max_wait_s: 180}
      bronze: {class: best_effort, when_full: share, max_wait_s: 3600}
    engine_and_cache:
      budget_tokens: 8192          # prefill --max-num-batched-tokens
      long_prefill_tokens: 1024    # prefill --long-prefill-token-threshold
      adaptive: true               # prefill --long-prefill-token-threshold-adaptive
    speed_table:                   # placeholder step times, not a measurement
      prefill_tokens: [0, 1024, 8192]
      prefill_s: [0.01, 0.03, 0.1]
      decode_batch: [1, 64, 256]
      decode_context: [1024, 32768]
      decode_s: [0.01, 0.01, 0.015, 0.015, 0.02, 0.02]

worker_selection:
  decode:
    type: session-scheduler
    parameters: {}
```

Each line under `tiers` is a promise: gold keeps its seats when the pool is full, silver families take turns with a goal of at most 3 minutes between them, and bronze fills what is left. Gold does not take turns, so its 180 seconds are how long a new gold session is held before a 429. The tier names are yours to choose.

## Start mock workers

To try the plugin without GPUs, start two prefill and two decode mock workers. File discovery, TCP requests and ZMQ events need no etcd or NATS.

```bash
export DYN_DISCOVERY_BACKEND=file DYN_FILE_KV=$PWD/scheduler-discovery \
       DYN_REQUEST_PLANE=tcp DYN_EVENT_PLANE=zmq DYN_FPM_PUBLISH_MODE=full

MOCK="--model-path Qwen/Qwen3-0.6B --block-size 64 --enable-prefix-caching \
      --num-gpu-blocks-override 8192 \
      --max-num-seqs 256 --max-num-batched-tokens 8192"

python3 -m dynamo.mocker $MOCK --disaggregation-mode prefill --num-workers 2 &
python3 -m dynamo.mocker $MOCK --disaggregation-mode decode --num-workers 2 &
```

The mocker reports its forward passes, and `DYN_FPM_PUBLISH_MODE=full` makes it report every one, so the forecast is fitted to them as it is with a real engine. Its timing is a simple model, not your engine. Use it to check headers, seats, holds, logs and metrics, not to size a pool. Skip to [Start the Frontend](#start-the-frontend); run the frontend in the same shell so it sees the same discovery directory.

## Start vLLM workers

To run on GPUs, start the decode worker:

```bash
DYN_FORWARDPASS_METRIC_PORT=20370 DYN_FPM_PUBLISH_MODE=full \
CUDA_VISIBLE_DEVICES=0 python3 -m dynamo.vllm \
  --model Qwen/Qwen3-0.6B \
  --block-size 64 \
  --disaggregation-mode decode \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}' &
```

Start the prefill worker with the step limits the policy file names, and with forward-pass metrics on:

```bash
DYN_FORWARDPASS_METRIC_PORT=20380 \
DYN_FPM_PUBLISH_MODE=full DYN_FPM_REQUEST_DETAIL=1 \
VLLM_NIXL_SIDE_CHANNEL_PORT=20098 \
CUDA_VISIBLE_DEVICES=1 python3 -m dynamo.vllm \
  --model Qwen/Qwen3-0.6B \
  --block-size 64 \
  --disaggregation-mode prefill \
  --max-num-batched-tokens 8192 \
  --long-prefill-token-threshold 1024 \
  --long-prefill-token-threshold-adaptive \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}' \
  --kv-events-config '{"publisher":"zmq","topic":"kv-events","endpoint":"tcp://*:20082","enable_kv_cache_events":true}' &
```

## Start the frontend

To write decision logs, set `DYN_SESSION_SCHEDULER_LOG_DIR` before starting the frontend:

```bash
mkdir -p ./scheduler-logs
DYN_SESSION_SCHEDULER_LOG_DIR=./scheduler-logs \
python3 -m dynamo.frontend \
  --http-port 8000 \
  --router-mode kv \
  --router-policy-config session.yaml &
```

Wait for the line that confirms the plugin loaded:

```text
session scheduler enabled with these settings
```

The line lists every setting the plugin runs with, defaults included.

A bad key or value stops the frontend with `invalid session-scheduler configuration: <reason>`.

## Send a scheduled request

In production a gateway sets the tenant and tier headers and strips any the client sent. For this test, send them directly:

```bash
curl localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "x-dynamo-meta-tenant: acme" \
  -H "x-dynamo-meta-tier: gold" \
  -H "x-dynamo-meta-policy-class: standard" \
  -H "x-dynamo-session-id: acme-run-1" \
  -H "x-dynamo-hint-next-request-ms: 5000" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [{"role": "user", "content": "List three uses of a KV cache."}],
    "max_tokens": 64,
    "nvext": {"agent_hints": {"osl": 64}}
  }'
```

To end the session and free its seat, send its last turn with the same session id plus `-H "x-dynamo-session-final: true"`.

## See it scheduled

The seat log has one line for each seat taken or given up:

```bash
cat scheduler-logs/scheduler.seat.jsonl
```

Look for the line with `"session":"acme-run-1"`, `"event":"seat"` and `"why":"admit"`. `waited_s` is how long the session waited, and `seats` the seats its tier holds after it.

The plugin's metrics are on the frontend's metrics endpoint from startup. Counters move as turns finish; the state gauges refresh every 10 seconds:

```bash
curl -s localhost:8000/metrics | grep -E 'session_scheduler_(turns_on_time_total|seated_sessions|lobby_sessions)'
```

The policy above names no shared pool, and these prefill workers register no DRAM tier. About 60 seconds in, the plugin logs an error that the seated-context pool reports no DRAM, sets `kv_no_dram` to 1, and books seats on HBM alone. That is expected here. [Deployment](deployment.md#dram-tier-and-the-total-budget) shows how to give the scheduler a DRAM tier.

## Load several tiers

One session never waits. To see sessions held in the lobby, start many at once. This loop starts 40 sessions per tier, each with 5 turns, and a subagent on the gold sessions:

```bash
turn() {  # tenant tier class session parent next_ms
  curl -s -o /dev/null -w "%{http_code} $4\n" localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -H "x-dynamo-meta-tenant: $1" -H "x-dynamo-meta-tier: $2" \
    -H "x-dynamo-meta-policy-class: $3" -H "x-dynamo-session-id: $4" \
    ${5:+-H "x-dynamo-parent-session-id: $5"} \
    -H "x-dynamo-hint-next-request-ms: $6" \
    -d "{\"model\": \"Qwen/Qwen3-0.6B\", \"max_tokens\": 256,
         \"messages\": [{\"role\": \"user\", \"content\": \"$(head -c 6000 /dev/urandom | base64 | tr -d '\n')\"}],
         \"nvext\": {\"agent_hints\": {\"osl\": 256}}}"
}
session() {  # tenant tier class id
  for t in 1 2 3 4 5; do
    turn "$1" "$2" "$3" "$4" "" 2000
    [ "$2" = gold ] && turn "$1" "$2" "$3" "$4-sub" "$4" 1000
    sleep 2
  done
}
(  # a subshell, so `wait` does not wait for the workers and frontend started above
  for i in $(seq 1 40); do
    session acme gold standard "g$i" &
    session beta silver standard "s$i" &
    session gamma bronze best_effort "b$i" &
  done
  wait
)
```

While it runs, watch why sessions wait and who holds seats:

```bash
jq -r '[.tier, .verdict] | @tsv' scheduler-logs/scheduler.hold.jsonl | sort | uniq -c | sort -rn
jq -c '{t, gold: .tiers.gold.seated, silver: .tiers.silver.seated, bronze: .tiers.bronze.seated}' \
  scheduler-logs/scheduler.seats.jsonl | tail -3
```

A verdict of `admit` is a session that got its seat. The other verdicts are hold reasons, for example `behind_earlier` for a session that waits for the one ahead of it. [Decision logs](monitoring.md#decision-logs) explains each one.

Seats rotate only when a tier is short of seats and a seated session reaches a stopping point. A 429 at the wait limit comes only after a turn has waited its tier's `max_wait_s`. A new silver session can get a 429 `no_capacity` sooner, when its wait would be too long. To see these, fill the pool for longer: lower `--num-gpu-blocks-override`, give sessions more turns, and send an `x-dynamo-hint-next-request-ms` of 30000 or more so turns end at stopping points.

## Next steps

- Set the headers from [Headers and hints](client-contract.md). Hints are optional.
- Watch attainment and holds with [Monitoring](monitoring.md).
- Measure a speed table for your model and GPU ([Deployment](deployment.md#step-table-and-forward-pass-metrics)).
- Read what each key does in the [Configuration](configuration.md). More example policies are in [`policies/`](../../../lib/router/plugins/session-scheduler/policies).
