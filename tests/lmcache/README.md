# LMCache Dynamo MMLU Testing Suite

## Overview
Test the correctness of Dynamo integration with LMCache by comparing MMLU benchmark results with and without LMCache enabled.

## Testing Principle
Compare MMLU test results under two configurations:
- **Baseline Test**: Dynamo without LMCache
- **LMCache Test**: Dynamo with LMCache enabled

If both configurations produce the same inference results, it verifies that LMCache functionality is correct.

## Quick Start

### Prerequisites
1. Ensure dynamo and its dependencies are properly installed (i.e. nats and etcd are running)
2. Download MMLU dataset to `data` directory
3. Ensure HuggingFace models are accessible

### Download MMLU Dataset

```bash
cd ./tests/lmcache

# Auto-download and organize data
python3 download_mmlu.py
```

### Run Single Model Test
Change model name in the script to test other models.
```bash
cd ./tests/lmcache

# 1. Baseline test (without LMCache)
./deploy-baseline-dynamo.sh Qwen/Qwen3-0.6B
# Wait for model to load, then run test in another terminal:
python3 mmlu-baseline-dynamo.py --model Qwen/Qwen3-0.6B --number-of-subjects 15
# Stop services with Ctrl+C in the deploy script terminal

# 2. LMCache test (with LMCache enabled)
# Starts a standalone lmcache server, waits for its health check, then starts
# the frontend and a worker that uses LMCacheMPConnector.
./deploy-lmcache_enabled-dynamo.sh Qwen/Qwen3-0.6B
# Wait for model to load, then run test in another terminal:
python3 mmlu-lmcache_enabled-dynamo.py --model Qwen/Qwen3-0.6B --number-of-subjects 15
# Stop the lmcache server, frontend, and worker with Ctrl+C in the deploy script terminal

# 3. Compare results
python3 summarize_scores_dynamo.py
```

### LMCache Launcher Settings
`deploy-lmcache_enabled-dynamo.sh` follows
[`examples/backends/vllm/launch/agg_lmcache_mp.sh`](../../examples/backends/vllm/launch/agg_lmcache_mp.sh)
for the server and connector settings. It does not add the example's
`--enforce-eager`, `--max-model-len`, or `--max-num-seqs`, so the model runs as in
`deploy-baseline-dynamo.sh`. It adds only the memory cap and
`--disable-hybrid-kv-cache-manager`, which the connector needs.

The launcher refuses to start if a server already answers the health check on
`LMCACHE_HTTP_PORT`. It starts `lmcache server` in the background and polls
`http://localhost:$LMCACHE_HTTP_PORT/healthcheck` for up to 60 seconds. If the
server exits or does not become healthy, the launcher exits before starting the worker.
Ctrl+C, or any exit of the launcher, stops the server, frontend, and worker together.

| Variable | Default | Purpose |
|----------|---------|---------|
| `GPU_MEMORY_UTILIZATION` | `0.2` | vLLM `--gpu-memory-utilization` for the worker |
| `LMCACHE_PORT` | `5555` | lmcache server port, passed to the connector as `lmcache.mp.port` |
| `LMCACHE_HTTP_PORT` | `8080` | lmcache server HTTP port, used for the health check |
| `LMCACHE_L1_SIZE_GB` | `16` | lmcache server L1 (CPU memory) cache size in GB |

Memory is capped with `GPU_MEMORY_UTILIZATION`. `LMCacheMPConnector` on vLLM 0.35
and later does not support `--kv-cache-memory-bytes`, so this launcher ignores
`_PROFILE_OVERRIDE_VLLM_KV_CACHE_BYTES`. It is a manual launcher; no pytest test
or profiler run starts it.

## File Description

### Deployment Scripts
- **`deploy-baseline-dynamo.sh`**: Deploy Dynamo without LMCache (baseline)
- **`deploy-lmcache_enabled-dynamo.sh`**: Deploy Dynamo with LMCache enabled (test)

### Test Scripts
- **`mmlu-baseline-dynamo.py`**: Run MMLU test on baseline Dynamo
- **`mmlu-lmcache_enabled-dynamo.py`**: Run MMLU test on Dynamo with LMCache
- **`summarize_scores_dynamo.py`**: Compare and analyze test results

## Architecture Differences

### Baseline Architecture (deploy-baseline-dynamo.sh)
```
HTTP Request → Dynamo Ingress(8000) → Dynamo Worker → Direct Inference
```

### LMCache Architecture (deploy-lmcache_enabled-dynamo.sh)
```
HTTP Request → Dynamo Ingress(8000) → Dynamo Worker (LMCacheMPConnector) ↔ lmcache server (5555; health on 8080)
```

## API Format

Test scripts use Dynamo's Chat Completions API:

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": Qwen/Qwen3-0.6B,
    "messages": [{"role": "user", "content": "question content"}],
    "temperature": 0,
    "max_tokens": 3,
    "stream": false,
    "seed": 42
  }'
```


## Result Interpretation

After testing completes, the following files will be generated:
- `dynamo-baseline-{model_name}.jsonl`: Baseline test results
- `dynamo-lmcache-{model_name}.jsonl`: LMCache test results

If the accuracy in both result files is very close (difference < 1%), it indicates LMCache functionality is correct.

## Notes

1. **Determinism guarantee**: All tests use the same seed (42) and zero temperature to ensure reproducible results
2. **Pre-requisites**: Ensure nats and etcd are running.
3. **Sequential execution**: Stop each launcher before starting the next. Ports 8000, 5555, and 8080 must be free.
