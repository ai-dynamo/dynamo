---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Verify and Monitor KVCR
subtitle: Confirm a cross-worker KV transfer and watch KVCR in production, with vLLM or SGLang
---

## Verify a Transfer

Send a new prompt to one worker, then the same prompt to another. If KVCR moved the cache, the second worker reports cached tokens and records a transfer.

- Use a prompt no worker has seen. The command below adds a random ID to each run.
- Send nothing to the second worker first.
- A cache hit alone does not prove a transfer. Confirm it with the counters or the log in step 4.

The routing headers pin each request to a worker for this test only. In normal use, omit them and let the router choose.

1. Find the worker IDs. Each response names the worker that served it:

   ```bash
   for i in 1 2 3 4 5 6 7 8; do
     curl -s localhost:8000/v1/completions -H 'content-type: application/json' \
       -d "{\"model\":\"Qwen/Qwen3-0.6B\",\"prompt\":\"probe $i $RANDOM\",\"max_tokens\":1,\"nvext\":{\"extra_fields\":[\"worker_id\"]}}" \
       | python3 -c 'import json, sys; print(json.load(sys.stdin)["nvext"]["worker_id"]["decode_worker_id"])'
   done | sort -u
   ```

   For a data-parallel worker, print `decode_dp_rank` the same way to see its ranks.

2. On vLLM, record the KVCR counters on each worker's metrics port (`DYN_SYSTEM_PORT`: `8081` and `8082` in the examples, or only `8081` for one worker with two ranks):

   ```bash
   counters() { curl -s localhost:$1/metrics | grep -E 'vllm:kvcr_(transfer_blocks_total|duration_seconds_count)'; }
   counters 8081; counters 8082
   ```

3. Send a new prompt to the source worker, then to the target. Each call prints the cached token count:

   ```bash
   PROMPT="$RANDOM$RANDOM $(printf 'section %s cache routing data ' $(seq 200))"
   ask() {
     curl -s localhost:8000/v1/completions -H 'content-type: application/json' "$@" \
       -d "{\"model\":\"Qwen/Qwen3-0.6B\",\"prompt\":\"$PROMPT\",\"max_tokens\":16,\"temperature\":0}" \
       | python3 -c 'import json, sys; print((json.load(sys.stdin)["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0))'
   }
   ask -H 'x-dynamo-worker-instance-id: <source-id>'   # expect 0
   sleep 15
   ask -H 'x-dynamo-worker-instance-id: <target-id>'   # expect a multiple of the block size
   ```

   To test two ranks of one data-parallel worker, use the same worker ID for both and add `-H 'x-dynamo-dp-rank: 0'` to the first call and `-H 'x-dynamo-dp-rank: 1'` to the second.

4. Confirm the transfer:

<Tabs>
<Tab title="vLLM">

Run `counters 8081; counters 8082` again and compare with step 2:

- `vllm:kvcr_transfer_blocks_total{operation="remote_deliver"}` grew on the target, and `operation="source_write"` grew by the same count on the source. With a KVCR pool, the source also shows `local_fill`.
- No `vllm:kvcr_duration_seconds_count` with `result="partial"` or `result="failed"` grew.

</Tab>
<Tab title="SGLang (Preview)">

SGLang does not export KVCR metrics. Check the target worker's log:

| Mode | Log line on the target | Meaning |
|---|---|---|
| HiCache | `HiCache prefetch success ... matched=0 loaded=<n>` | All `<n>` tokens came from the source through KVCR. |
| Linker | `Prefill batch, #new-token: <a few>, #cached-token: <n>` | The target computed only the last partial page and loaded the rest from the source. |

</Tab>
</Tabs>

On Kubernetes, port-forward the frontend and each worker's metrics port (`9090` in the Pod) to the same local ports first: `kubectl port-forward -n "$NAMESPACE" pod/<frontend-pod> 8000 &`, then `pod/<worker-0-pod> 8081:9090 &` and `pod/<worker-1-pod> 8082:9090 &`. The vLLM Kubernetes examples use a block size of 16.

If the target reports 0 cached tokens, see [Troubleshoot KVCR](troubleshoot-kvcr.mdx#no-transfer-happens). For a scripted end-to-end check that also compares outputs, see the KVCR Quick Start for [vLLM](https://github.com/ai-dynamo/kvcr/blob/v0.2.0/docs/quick-start-vllm.md) and [SGLang](https://github.com/ai-dynamo/kvcr/blob/v0.2.0/docs/quick-start-sglang.md).

## Monitor

<Tabs>
<Tab title="vLLM">

Scrape each worker's `/metrics` (requires `DYN_SYSTEM_PORT` and `"enable_telemetry": true`):

| Metric | Use |
|---|---|
| `vllm:kvcr_transfer_blocks_total{operation}` | Blocks moved: `source_write`, `remote_deliver`, `local_fill`, `local_deliver`. |
| `vllm:kvcr_transfer_bytes_total{operation}` | Bytes moved. |
| `vllm:kvcr_duration_seconds{scope,result}` | Latency and outcome per stage. |
| `vllm:kvcr_state{resource}` | Current state, such as `block_records` and `in_flight_ops`. |

Alert on failed or partial deliveries:

```text
increase(vllm:kvcr_duration_seconds_count{scope=~"remote_deliver|remote_fetch",result=~"partial|failed"}[5m]) > 0
```

</Tab>
<Tab title="SGLang (Preview)">

SGLang workers do not export KVCR metrics to `/metrics`. KVCR reports to the worker log instead, when you turn it on in `--hicache-storage-backend-extra-config`:

| Setting | Mode | What the worker logs |
|---|---|---|
| `"enable_telemetry": true` | Linker | `KVCR telemetry` every 5 seconds, with `kvcr_transfer_blocks[source_write]` on the source and the same `kvcr_transfer_blocks[remote_deliver]` count on the target. Linker mode counts one block per page per layer. |
| `"diagnostic_telemetry": true` | HiCache | `KVCR L3 operation` for each transfer, with `"direction":"deliver"` and `"failed_keys":[]` on the target. |

With Guard, the Guard service logs `guard_promoted ... recovered_blocks=<n>` when it takes over a crashed worker's blocks.

</Tab>
</Tabs>

## Troubleshooting

See [Troubleshoot KVCR](troubleshoot-kvcr.mdx).

## Related Topics

- [Configure KVCR for vLLM](configure-kvcr-vllm.md)
- [Configure KVCR for SGLang](configure-kvcr-sglang.md)
- [Troubleshoot KVCR](troubleshoot-kvcr.mdx)
- [Tune Routing for KVCR](kvcr-routing-tuning.md)
