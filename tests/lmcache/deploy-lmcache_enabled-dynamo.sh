#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ASSUMPTION: dynamo and its dependencies are properly installed
# i.e. nats and etcd are running

# Overview:
# This script deploys dynamo with LMCache enabled on port 8000, backed by a
# standalone lmcache server that the worker reaches through LMCacheMPConnector
# Used for LMCache correctness testing
set -e
trap 'echo Cleaning up...; kill 0' EXIT
# Arguments:
MODEL_URL=$1

if [ -z "$MODEL_URL" ]; then
    echo "Usage: $0 <MODEL_URL>"
    echo "Example: $0 Qwen/Qwen3-0.6B"
    exit 1
fi

# LMCacheMPConnector (>=0.5.8) uses EXPORTS_FD / enable_extensible_kv_cache on
# vLLM 0.35+, which rejects --kv-cache-memory-bytes; cap via gpu-memory-utilization.
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.2}"
LMCACHE_PORT="${LMCACHE_PORT:-5555}"
LMCACHE_HTTP_PORT="${LMCACHE_HTTP_PORT:-8080}"
LMCACHE_L1_SIZE_GB="${LMCACHE_L1_SIZE_GB:-16}"

echo "🚀 Starting dynamo setup with LMCache:"
echo "   Model: $MODEL_URL"
echo "   Port: 8000"
echo "   LMCache server port: $LMCACHE_PORT (health on $LMCACHE_HTTP_PORT)"
echo "   !! Remember to kill the old dynamo processes otherwise the ports will be busy !! "

# A server left from an earlier run would pass the health check below.
if curl -sf --max-time 2 "http://localhost:$LMCACHE_HTTP_PORT/healthcheck" >/dev/null 2>&1; then
    echo "An lmcache server already answers on :$LMCACHE_HTTP_PORT; stop it first" >&2
    exit 1
fi

echo "🔧 Starting lmcache server..."
lmcache server \
    --l1-size-gb "$LMCACHE_L1_SIZE_GB" --eviction-policy LRU \
    --port "$LMCACHE_PORT" --http-port "$LMCACHE_HTTP_PORT" &
LMCACHE_PID=$!

deadline=$((SECONDS + 60))
healthy=false
while (( SECONDS < deadline )); do
    if ! kill -0 "$LMCACHE_PID" 2>/dev/null; then
        echo "lmcache server exited before becoming healthy" >&2
        exit 1
    fi
    remaining=$((deadline - SECONDS))
    (( remaining > 0 )) || break
    request_timeout=$((remaining < 2 ? remaining : 2))
    if curl -sf --max-time "$request_timeout" "http://localhost:$LMCACHE_HTTP_PORT/healthcheck" >/dev/null 2>&1; then
        healthy=true
        break
    fi
    (( SECONDS < deadline )) || break
    sleep 1
done
if [[ "$healthy" != true ]] || (( SECONDS >= deadline )); then
    echo "lmcache server failed to become healthy on :$LMCACHE_HTTP_PORT" >&2
    exit 1
fi

echo "🔧 Starting dynamo worker with LMCache enabled..."

python -m dynamo.frontend &

python3 -m dynamo.vllm --model "$MODEL_URL" \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --disable-hybrid-kv-cache-manager \
    --kv-transfer-config "{\"kv_connector\":\"LMCacheMPConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"lmcache.mp.port\":$LMCACHE_PORT}}"
