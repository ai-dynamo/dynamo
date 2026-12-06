---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Verify and Monitor KVCR
subtitle: Confirm a cross-worker KV transfer and watch KVCR in production, with vLLM or SGLang
---

## Verify a Transfer

Send a long prompt to one worker, then the same prompt to another worker, and check that the second request reuses the first one's KV cache. The routing headers pin the worker for this test only; in normal use, omit them and let the router choose.

<Tabs>
<Tab title="vLLM">

The steps below use one worker with two data-parallel ranks, as in [Configure KVCR for vLLM](configure-kvcr-vllm.md). With two separate workers, repeat step 1 until both worker IDs appear, send each request with its worker's ID and without the `x-dynamo-dp-rank` header, and in step 6 read both workers' metrics: ports `8081` and `8082` in the Guard example, or port `9090` of each worker Pod through `kubectl port-forward` on Kubernetes. The source worker shows `source_write` and the target worker shows `remote_deliver`.

1. Get the worker ID:

   ```bash
   curl -s localhost:8000/v1/completions -H 'content-type: application/json' \
     -d '{"model":"Qwen/Qwen3-0.6B","prompt":"hello","max_tokens":1,"nvext":{"extra_fields":["worker_id"]}}'
   ```

   The response contains `"decode_worker_id": <id>`. Use that number as `<worker-id>` below.

2. Create `request.json` with a prompt of at least 1,000 tokens that you have not sent before, for example a few pages of any document:

   ```json
   {"model": "Qwen/Qwen3-0.6B", "prompt": "<at least 1,000 tokens of new text>", "max_tokens": 8}
   ```

3. Send it to rank 0:

   ```bash
   curl -s localhost:8000/v1/completions -H 'content-type: application/json' \
     -H 'x-dynamo-worker-instance-id: <worker-id>' -H 'x-dynamo-dp-rank: 0' -d @request.json
   ```

   The response shows `"cached_tokens": 0`.

4. Wait 15 seconds. Offload, KV events, and router indexing are asynchronous.

5. Send the same request to rank 1:

   ```bash
   curl -s localhost:8000/v1/completions -H 'content-type: application/json' \
     -H 'x-dynamo-worker-instance-id: <worker-id>' -H 'x-dynamo-dp-rank: 1' -d @request.json
   ```

   `cached_tokens` in `usage.prompt_tokens_details` must be positive and a multiple of the block size. If it is `0`, see [Troubleshoot KVCR](troubleshoot-kvcr.mdx#no-transfer-happens).

6. Confirm the transfer on the worker's metrics port (`DYN_SYSTEM_PORT`, `8081` in the configure examples):

   ```bash
   curl -s localhost:8081/metrics | grep '^vllm:kvcr_transfer_blocks_total'
   ```

   Rank 0 (`engine="0"`) shows `operation="source_write"` and rank 1 (`engine="1"`) shows `operation="remote_deliver"` with the same count. With a KVCR pool, the source also shows `local_fill`.

</Tab>
<Tab title="SGLang (Preview)">

The steps below use two workers, as in [Configure KVCR for SGLang](configure-kvcr-sglang.md), [Configure KVCR Linker Mode for SGLang](configure-kvcr-sglang-linker.md), or [Run KVCR on Kubernetes with SGLang](kvcr-kubernetes-sglang.md).

1. Get the two worker IDs. Each response names the worker that served it; repeat until you have seen both:

   ```bash
   curl -s localhost:8000/v1/completions -H 'content-type: application/json' \
     -d '{"model":"Qwen/Qwen3-0.6B","prompt":"hello","max_tokens":1,"nvext":{"extra_fields":["worker_id"]}}'
   ```

   Use the `decode_worker_id` values as `<worker-0-id>` and `<worker-1-id>`.

2. Create `request.json` with a prompt of at least 1,000 tokens that you have not sent before:

   ```json
   {"model": "Qwen/Qwen3-0.6B", "prompt": "<at least 1,000 tokens of new text>", "max_tokens": 8}
   ```

3. Send it to worker 0, wait 15 seconds, then send it to worker 1:

   ```bash
   curl -s localhost:8000/v1/completions -H 'content-type: application/json' \
     -H 'x-dynamo-worker-instance-id: <worker-0-id>' -d @request.json

   curl -s localhost:8000/v1/completions -H 'content-type: application/json' \
     -H 'x-dynamo-worker-instance-id: <worker-1-id>' -d @request.json
   ```

4. In the second response, `cached_tokens` is greater than 0 and a multiple of 64. Worker 1's log shows where the tokens came from:

   | Mode | Log line on worker 1 | Meaning |
   |---|---|---|
   | HiCache | `HiCache prefetch success ... matched=0 loaded=<n>` | All `<n>` tokens came from worker 0 through KVCR. |
   | Linker | `Prefill batch, #new-token: <a few>, #cached-token: <n>` | Worker 1 computed only the last partial page and loaded the rest from worker 0. |

   On Kubernetes, read the log with `kubectl logs -n "$NAMESPACE" <worker-1-pod> | grep 'HiCache prefetch success'`.

SGLang skips the KVCR lookup for prefixes shorter than its HiCache prefetch threshold (256 tokens by default), so use a long prompt. The first request after a fresh start can take a minute while SGLang builds a kernel extension.

</Tab>
</Tabs>

To run the check again, change the prompt in `request.json`; a prompt that is already cached on both workers does not transfer.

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
