#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Disaggregated serving through vLLM's native gRPC servers (2 workers).

set -e

SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"
# shellcheck disable=SC1091 # Resolved relative to this script at runtime.
source "$SCRIPT_DIR/../../../../examples/common/gpu_utils.sh"   # build_vllm_gpu_mem_args
# shellcheck disable=SC1091 # Resolved relative to this script at runtime.
source "$SCRIPT_DIR/../../../../examples/common/launch_utils.sh" # print_launch_banner, wait_any_exit

MODEL="${MODEL:-Qwen/Qwen3-0.6B}"

EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
    case $1 in
        --model)
            if [[ $# -lt 2 || "$2" == -* ]]; then
                echo "Missing value for --model"
                echo "Use --help for usage information"
                exit 1
            fi
            MODEL="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 [--model <name>] [vLLM engine options...]"
            echo
            echo "Additional options are passed to both managed vLLM engines."
            echo
            echo "Environment overrides:"
            echo "  DYNAMO_SIDECAR_BIN      Require this absolute native binary path (no fallback)"
            echo "  MODEL                           Model to serve (default: Qwen/Qwen3-0.6B)"
            echo "  DYN_HTTP_PORT                   Dynamo frontend port (default: 8000)"
            echo "  DYN_SYSTEM_PORT1                Decode sidecar system port (default: 8081)"
            echo "  DYN_SYSTEM_PORT2                Prefill sidecar system port (default: 8082)"
            echo "  VLLM_DECODE_HTTP_PORT           Decode vLLM HTTP port (default: 8100)"
            echo "  VLLM_DECODE_GRPC_PORT           Decode vLLM gRPC port (default: 30001)"
            echo "  VLLM_PREFILL_HTTP_PORT          Prefill vLLM HTTP port (default: 8110)"
            echo "  VLLM_PREFILL_GRPC_PORT          Prefill vLLM gRPC port (default: 30011)"
            echo "  VLLM_DECODE_NIXL_SIDE_CHANNEL_PORT  Decode NIXL port (default: 5600)"
            echo "  VLLM_PREFILL_NIXL_SIDE_CHANNEL_PORT Prefill NIXL port (default: 20097)"
            echo "  VLLM_PREFILL_KV_EVENT_PORT      Prefill KV event port (default: 20081)"
            echo "  VLLM_PREFILL_KV_REPLAY_PORT     Prefill KV event replay port (default: 20181)"
            echo "  VLLM_DECODE_GPU                 Decode GPU index (default: 0)"
            echo "  VLLM_PREFILL_GPU                Prefill GPU index (default: 1)"
            echo "  MAX_MODEL_LEN                   Maximum model length (default: 4096)"
            echo "  MAX_CONCURRENT_SEQS             Maximum concurrent sequences (default: 2)"
            echo "  DEFAULT_KV_CACHE_BYTES          KV cache cap when not profiling (default: 1119388000)"
            echo "  DYN_FORWARDPASS_METRIC_PORT     Publish forward-pass metrics for Planner: decode"
            echo "                                  on this port, prefill on the next (default: off)"
            exit 0
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

resolve_sidecar vllm SIDECAR_CMD

trap dynamo_exit_trap EXIT

MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
MAX_CONCURRENT_SEQS="${MAX_CONCURRENT_SEQS:-2}"
# Managed ports are indexed like DYN_SYSTEM_PORT{N}: worker 1 is decode, 2 is prefill.
VLLM_DECODE_HTTP_PORT=$(dyn_port DYN_ENGINE_HTTP_PORT 1 "${VLLM_DECODE_HTTP_PORT:-8100}")
VLLM_DECODE_GRPC_PORT=$(dyn_port DYN_ENGINE_GRPC_PORT 1 "${VLLM_DECODE_GRPC_PORT:-30001}")
VLLM_PREFILL_HTTP_PORT=$(dyn_port DYN_ENGINE_HTTP_PORT 2 "${VLLM_PREFILL_HTTP_PORT:-8110}")
VLLM_PREFILL_GRPC_PORT=$(dyn_port DYN_ENGINE_GRPC_PORT 2 "${VLLM_PREFILL_GRPC_PORT:-30011}")
VLLM_DECODE_GPU="${VLLM_DECODE_GPU:-0}"
VLLM_PREFILL_GPU="${VLLM_PREFILL_GPU:-1}"
VLLM_DECODE_NIXL_SIDE_CHANNEL_PORT=$(dyn_port DYN_VLLM_NIXL_SIDE_CHANNEL_PORT 1 "${VLLM_DECODE_NIXL_SIDE_CHANNEL_PORT:-5600}")
VLLM_PREFILL_NIXL_SIDE_CHANNEL_PORT=$(dyn_port DYN_VLLM_NIXL_SIDE_CHANNEL_PORT 2 "${VLLM_PREFILL_NIXL_SIDE_CHANNEL_PORT:-20097}")
VLLM_PREFILL_KV_EVENT_PORT=$(dyn_port DYN_VLLM_KV_EVENT_PORT 2 "${VLLM_PREFILL_KV_EVENT_PORT:-20081}")
VLLM_PREFILL_KV_REPLAY_PORT=$(dyn_port DYN_VLLM_KV_REPLAY_PORT 2 "${VLLM_PREFILL_KV_REPLAY_PORT:-20181}")

# Default KV cache cap from profiling (2x safety over min=560 MiB); ~3.8 GiB
# peak VRAM per engine. The profiler/test framework takes precedence through
# _PROFILE_OVERRIDE_VLLM_KV_CACHE_BYTES.
DEFAULT_KV_CACHE_BYTES="${DEFAULT_KV_CACHE_BYTES:-1119388000}"
GPU_MEM_ARGS=$(build_vllm_gpu_mem_args)
if [[ -z "$GPU_MEM_ARGS" ]]; then
    GPU_MEM_ARGS="--kv-cache-memory-bytes $DEFAULT_KV_CACHE_BYTES --gpu-memory-utilization 0.01"
fi

# Forward-pass metrics (FPM): each engine runs Dynamo's InstrumentedScheduler,
# which publishes on its port, and each sidecar relays them to Planner.
DECODE_FPM_ARGS=()
PREFILL_FPM_ARGS=()
DECODE_FPM_ENV=()
PREFILL_FPM_ENV=()
if [[ -n "${DYN_FORWARDPASS_METRIC_PORT:-}" ]]; then
    DYN_FORWARDPASS_METRIC_PORT=$(fpm_base_port "$DYN_FORWARDPASS_METRIC_PORT" 1)
    DECODE_FPM_PORT="$DYN_FORWARDPASS_METRIC_PORT"
    PREFILL_FPM_PORT=$((DYN_FORWARDPASS_METRIC_PORT + 1))
    DECODE_FPM_ARGS=(--scheduler-cls dynamo.vllm.instrumented_scheduler.InstrumentedScheduler)
    PREFILL_FPM_ARGS=("${DECODE_FPM_ARGS[@]}")
    DECODE_FPM_ENV=("DYN_FORWARDPASS_METRIC_PORT=$DECODE_FPM_PORT")
    PREFILL_FPM_ENV=("DYN_FORWARDPASS_METRIC_PORT=$PREFILL_FPM_PORT")
fi

HTTP_PORT="${DYN_HTTP_PORT:-8000}"
print_launch_banner "Launching vLLM Native-gRPC Sidecar Disaggregated Serving (2 workers)" "$MODEL" "$HTTP_PORT" \
    "Decode:      GPU ${VLLM_DECODE_GPU}, gRPC 127.0.0.1:${VLLM_DECODE_GRPC_PORT}" \
    "Prefill:     GPU ${VLLM_PREFILL_GPU}, gRPC 127.0.0.1:${VLLM_PREFILL_GRPC_PORT}"

python -m dynamo.frontend &

# vllm-rs manages the headless Python engines and exposes native gRPC on
# loopback. Arguments after -- are forwarded to each managed engine.
# shellcheck disable=SC2086 # GPU_MEM_ARGS intentionally expands into multiple flags.
env "${DECODE_FPM_ENV[@]}" \
CUDA_VISIBLE_DEVICES="$VLLM_DECODE_GPU" \
VLLM_NIXL_SIDE_CHANNEL_PORT="$VLLM_DECODE_NIXL_SIDE_CHANNEL_PORT" \
vllm-rs serve "$MODEL" \
    --host 127.0.0.1 \
    --port "$VLLM_DECODE_HTTP_PORT" \
    --grpc-port "$VLLM_DECODE_GRPC_PORT" \
    --max-model-len "$MAX_MODEL_LEN" \
    --reasoning-parser none \
    -- \
    --enforce-eager \
    --max-num-seqs "$MAX_CONCURRENT_SEQS" \
    --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}' \
    "${DECODE_FPM_ARGS[@]}" \
    $GPU_MEM_ARGS \
    "${EXTRA_ARGS[@]}" &

# shellcheck disable=SC2086 # GPU_MEM_ARGS intentionally expands into multiple flags.
env "${PREFILL_FPM_ENV[@]}" \
CUDA_VISIBLE_DEVICES="$VLLM_PREFILL_GPU" \
VLLM_NIXL_SIDE_CHANNEL_PORT="$VLLM_PREFILL_NIXL_SIDE_CHANNEL_PORT" \
vllm-rs serve "$MODEL" \
    --host 127.0.0.1 \
    --port "$VLLM_PREFILL_HTTP_PORT" \
    --grpc-port "$VLLM_PREFILL_GRPC_PORT" \
    --max-model-len "$MAX_MODEL_LEN" \
    --reasoning-parser none \
    -- \
    --enforce-eager \
    --max-num-seqs "$MAX_CONCURRENT_SEQS" \
    --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}' \
    --kv-events-config "{\"publisher\":\"zmq\",\"topic\":\"kv-events\",\"endpoint\":\"tcp://*:${VLLM_PREFILL_KV_EVENT_PORT}\",\"replay_endpoint\":\"tcp://*:${VLLM_PREFILL_KV_REPLAY_PORT}\",\"enable_kv_cache_events\":true}" \
    "${PREFILL_FPM_ARGS[@]}" \
    $GPU_MEM_ARGS \
    "${EXTRA_ARGS[@]}" &

env "${DECODE_FPM_ENV[@]}" \
DYN_SYSTEM_PORT="${DYN_SYSTEM_PORT1:-8081}" \
    "${SIDECAR_CMD[@]}" \
    --grpc-endpoint "127.0.0.1:${VLLM_DECODE_GRPC_PORT}" \
    --disaggregation-mode decode &

# Register prefill separately so the frontend routes each disaggregated stage.
env "${PREFILL_FPM_ENV[@]}" \
DYN_SYSTEM_PORT="${DYN_SYSTEM_PORT2:-8082}" \
    "${SIDECAR_CMD[@]}" \
    --grpc-endpoint "127.0.0.1:${VLLM_PREFILL_GRPC_PORT}" \
    --component prefill \
    --disaggregation-mode prefill &

wait_any_exit
