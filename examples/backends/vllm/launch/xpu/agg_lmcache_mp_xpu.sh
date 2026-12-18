#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -e
trap 'echo Cleaning up...; kill 0' EXIT

# Explicitly unset PROMETHEUS_MULTIPROC_DIR to let Dynamo manage it internally
unset PROMETHEUS_MULTIPROC_DIR

SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"
source "$SCRIPT_DIR/../../../../common/gpu_utils.sh"
source "$SCRIPT_DIR/../../../../common/launch_utils.sh"

# XPU port of ../agg_lmcache_mp.sh.
export VLLM_TARGET_DEVICE=xpu

# Device affinity: Use auto-selected device via ZE_AFFINITY_MASK if set by test framework,
# otherwise default to device 0
ZE_AFFINITY_MASK=${ZE_AFFINITY_MASK:-0}
export ZE_AFFINITY_MASK

MODEL="Qwen/Qwen3-0.6B"

# ---- Tunable (override via env vars) ----
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
MAX_CONCURRENT_SEQS="${MAX_CONCURRENT_SEQS:-2}"

# LMCacheMPConnector (>=0.5.8) uses EXPORTS_FD / enable_extensible_kv_cache on
# vLLM 0.35+, which rejects --kv-cache-memory-bytes; cap via gpu-memory-utilization.
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.2}"

HTTP_PORT="${DYN_HTTP_PORT:-8000}"
LMCACHE_PORT="${LMCACHE_PORT:-5555}"
LMCACHE_HTTP_PORT="${LMCACHE_HTTP_PORT:-8080}"

print_launch_banner "Launching Aggregated Serving (1 GPU) + LMCache" "$MODEL" "$HTTP_PORT"

# Start the LMCache MP server (out-of-process cache engine).
# --supported-transfer-mode auto: the default mode needs CUDA IPC.
lmcache server \
  --l1-size-gb "${LMCACHE_L1_SIZE_GB:-16}" --eviction-policy LRU \
  --supported-transfer-mode auto \
  --port "$LMCACHE_PORT" --http-port "$LMCACHE_HTTP_PORT" &

# Wait until the server's HTTP admin endpoint is healthy before launching workers.
for _ in $(seq 1 60); do
  curl -sf "http://localhost:$LMCACHE_HTTP_PORT/healthcheck" >/dev/null 2>&1 && break
  sleep 1
done
curl -sf "http://localhost:$LMCACHE_HTTP_PORT/healthcheck" >/dev/null 2>&1 || {
  echo "lmcache server failed to become healthy on :$LMCACHE_HTTP_PORT" >&2
  exit 1
}

python -m dynamo.frontend &

DYN_SYSTEM_PORT=${DYN_SYSTEM_PORT:-8081} \
  python -m dynamo.vllm --model "$MODEL" --enforce-eager \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_CONCURRENT_SEQS" \
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
  --disable-hybrid-kv-cache-manager \
  --kv-transfer-config "{\"kv_connector\":\"LMCacheMPConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"lmcache.mp.port\":$LMCACHE_PORT,\"lmcache.mp.use_vmm_api\":false}}" &
# lmcache.mp.use_vmm_api false: the VMM path is supported only on CUDA and ROCm.

# Exit on first worker failure; kill 0 in the EXIT trap tears down the rest
wait_any_exit
