---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Verify and Monitor KVCR
subtitle: Confirm a cross-worker KV transfer and watch KVCR in production, with vLLM or SGLang
---

## Verify a Transfer

The check below sends a new prompt to a source worker, then the same prompt to a target worker, and passes only if the target reused the source's KV cache and produced the same output. Three rules make it reliable:

- Use a prompt no worker has seen. The script makes a new one on every run.
- Do not send anything to the target before the test. If a run fails, rerun the script; it uses a new prompt.
- A cache hit alone does not prove a transfer. On vLLM, the script also checks the KVCR transfer counters; on SGLang, check the target worker's log.

The routing headers pin each request to a worker for this test only. In normal use, omit them and let the router choose.

1. Find the worker IDs. Each response names the worker and DP rank that served it; the probes use different prompts so the router spreads them:

   ```bash
   for i in 1 2 3 4 5 6 7 8; do
     curl -s localhost:8000/v1/completions -H 'content-type: application/json' \
       -d "{\"model\":\"Qwen/Qwen3-0.6B\",\"prompt\":\"probe $i $RANDOM\",\"max_tokens\":1,\"nvext\":{\"extra_fields\":[\"worker_id\"]}}" \
       | python3 -c 'import json, sys; print(json.load(sys.stdin)["nvext"]["worker_id"])'
   done | sort -u
   ```

   Use the `decode_worker_id` values below. To pin a single request by hand, send it with `-H 'x-dynamo-worker-instance-id: <id>'`, and add `-H 'x-dynamo-dp-rank: <rank>'` for one rank of a data-parallel worker.

2. Save the check as `kvcr_check.py`:

   ```python
   import json, os, re, sys, time, urllib.request, uuid

   URL = os.environ.get("URL", "http://localhost:8000")
   MODEL = os.environ.get("MODEL", "Qwen/Qwen3-0.6B")
   BLOCK = int(os.environ.get("BLOCK", "64"))  # worker block size (vLLM) or page size (SGLang)
   METRICS = [u for u in os.environ.get("METRICS", "").split(",") if u]  # vLLM worker /metrics URLs


   def fail(msg):
       sys.exit(f"FAIL: {msg}")


   def pin(spec):  # "<worker-id>" or "<worker-id>:<dp-rank>"
       worker, _, rank = spec.partition(":")
       headers = {"x-dynamo-worker-instance-id": worker}
       if rank:
           headers["x-dynamo-dp-rank"] = rank
       return headers


   def complete(prompt, headers):
       body = {"model": MODEL, "prompt": prompt, "max_tokens": 16, "temperature": 0,
               "nvext": {"extra_fields": ["worker_id"]}}
       request = urllib.request.Request(f"{URL}/v1/completions", json.dumps(body).encode(),
                                        {"content-type": "application/json", **headers})
       response = json.load(urllib.request.urlopen(request, timeout=900))
       served = response["nvext"]["worker_id"]
       if str(served.get("decode_worker_id")) != headers["x-dynamo-worker-instance-id"] or (
               "x-dynamo-dp-rank" in headers
               and str(served.get("decode_dp_rank")) != headers["x-dynamo-dp-rank"]):
           fail(f"request was served by {served}, not {headers}")
       details = response["usage"].get("prompt_tokens_details") or {}
       return response["choices"][0]["text"], details.get("cached_tokens") or 0


   def counters():  # vllm:kvcr_* counters summed over all METRICS endpoints
       totals = {}
       for url in METRICS:
           for line in urllib.request.urlopen(url, timeout=10).read().decode().splitlines():
               m = re.match(r"vllm:kvcr_(transfer_blocks_total|duration_seconds_count)\{(.*)\} (\S+)", line)
               if m:
                   labels = dict(re.findall(r'(\w+)="([^"]*)"', m[2]))
                   key = labels.get("operation") or f"{labels.get('scope')}/{labels.get('result')}"
                   totals[key] = totals.get(key, 0) + float(m[3])
       return totals


   source, target = pin(os.environ["SOURCE"]), pin(os.environ["TARGET"])
   tag = uuid.uuid4().hex
   prompt = " ".join(f"{tag} section{i} cache routing data" for i in range(80))
   before = counters()

   _, cached = complete(prompt, source)
   if cached:
       fail(f"the source reported {cached} cached tokens, so the prompt was not new")
   time.sleep(15)  # offload, KV events, and router indexing are asynchronous
   restored, cached = complete(prompt, target)
   if cached == 0 or cached % BLOCK:
       fail(f"target cached_tokens={cached}, expected a positive multiple of {BLOCK}")
   replay, _ = complete(prompt, source)
   if restored != replay:
       fail(f"target output {restored!r} differs from the source's {replay!r}")
   print(f"target reused {cached} tokens and its output matches the source")

   if not METRICS:
       print("Responses PASS. Now confirm the transfer in the target worker's log.")
       sys.exit(0)
   for _ in range(30):  # counters can lag the response by a few seconds
       delta = {k: v - before.get(k, 0) for k, v in counters().items()}
       if delta.get("remote_deliver", 0) > 0:
           break
       time.sleep(1)
   bad = {k: v for k, v in delta.items() if k.endswith(("/partial", "/failed")) and v > 0}
   if delta.get("remote_deliver", 0) <= 0:
       fail(f"no remote_deliver blocks on {METRICS}")
   if bad:
       fail(f"failed or partial KVCR operations: {bad}")
   print(f"remote_deliver={delta['remote_deliver']:g} blocks, source_write={delta.get('source_write', 0):g} blocks")
   print("PASS")
   ```

   The script checks that the source had no cache hit, that the target reused a whole number of blocks, and that the target's output matches a second answer from the source, which also uses the cached prefix. At temperature 0 the two must be identical.

3. Run it for your engine:

<Tabs>
<Tab title="vLLM">

With one worker and two data-parallel ranks, as in [Configure KVCR for vLLM](configure-kvcr-vllm.md), pin the two ranks of the same worker and read its metrics port (`DYN_SYSTEM_PORT`, `8081` in the configure examples):

```bash
SOURCE=<worker-id>:0 TARGET=<worker-id>:1 METRICS=http://localhost:8081/metrics python3 kvcr_check.py
```

With two workers, use both worker IDs without ranks and list both metrics ports, `8081` and `8082` in the Guard example:

```bash
SOURCE=<worker-0-id> TARGET=<worker-1-id> \
  METRICS=http://localhost:8081/metrics,http://localhost:8082/metrics python3 kvcr_check.py
```

The script passes only if `vllm:kvcr_transfer_blocks_total{operation="remote_deliver"}` grew and no `vllm:kvcr_duration_seconds` count with `result="partial"` or `result="failed"` grew. The source's `source_write` count normally equals the target's `remote_deliver` count. With a KVCR pool, the source also shows `local_fill`.

</Tab>
<Tab title="SGLang (Preview)">

Use two workers, as in [Configure KVCR for SGLang](configure-kvcr-sglang.md), [Configure KVCR Linker Mode for SGLang](configure-kvcr-sglang-linker.md), or [Run KVCR on Kubernetes with SGLang](kvcr-kubernetes-sglang.md). SGLang does not export KVCR metrics, so leave `METRICS` unset:

```bash
SOURCE=<worker-0-id> TARGET=<worker-1-id> python3 kvcr_check.py
```

When the responses pass, confirm the transfer in the target worker's log:

| Mode | Log line on the target | Meaning |
|---|---|---|
| HiCache | `HiCache prefetch success ... matched=0 loaded=<n>` | All `<n>` tokens came from the source through KVCR. |
| Linker | `Prefill batch, #new-token: <a few>, #cached-token: <n>` | The target computed only the last partial page and loaded the rest from the source. |

For transfer counters, turn on KVCR telemetry as described in [Monitor](#monitor).

The first request after a fresh start can take a few minutes while SGLang builds kernels; the script waits up to 15 minutes per request.

</Tab>
</Tabs>

On Kubernetes, port-forward the frontend and each worker's metrics port (`9090` in the Pod), then run the script as above with `BLOCK` set to the workers' block size. The vLLM Kubernetes examples set no `--block-size`, so use `BLOCK=16`:

```bash
kubectl port-forward -n "$NAMESPACE" pod/<frontend-pod> 8000 &
kubectl port-forward -n "$NAMESPACE" pod/<worker-0-pod> 8081:9090 &
kubectl port-forward -n "$NAMESPACE" pod/<worker-1-pod> 8082:9090 &
```

For SGLang, read the target's log with `kubectl logs -n "$NAMESPACE" <worker-1-pod> | grep 'HiCache prefetch success'`.

If the target reports 0 cached tokens, see [Troubleshoot KVCR](troubleshoot-kvcr.mdx#no-transfer-happens). For the full standalone setup and more checks, see the KVCR Quick Start for [vLLM](https://github.com/ai-dynamo/kvcr/blob/v0.2.0/docs/quick-start-vllm.md) and [SGLang](https://github.com/ai-dynamo/kvcr/blob/v0.2.0/docs/quick-start-sglang.md).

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
