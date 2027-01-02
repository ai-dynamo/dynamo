#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Aggregated LoRA serving (1 GPU).

set -e

SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"
# Resolved relative to this script, not via $DYNAMO_HOME: vllm_runtime.Dockerfile
# bakes DYNAMO_HOME=/opt/dynamo, which has no examples/ directory.
# shellcheck disable=SC1091 # Resolved relative to this script at runtime.
source "$SCRIPT_DIR/../../../../examples/common/gpu_utils.sh"   # build_vllm_gpu_mem_args
# shellcheck disable=SC1091 # Resolved relative to this script at runtime.
source "$SCRIPT_DIR/../../../../examples/common/launch_utils.sh" # print_launch_banner, wait_any_exit

MODEL="${MODEL:-Qwen/Qwen3-0.6B}"
LORA_NAME="${LORA_NAME:-codelion/Qwen3-0.6B-accuracy-recovery-lora}"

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
            echo "Additional options are passed to the managed vLLM engine."
            echo
            echo "Environment overrides:"
            echo "  DYNAMO_SIDECAR_BIN      Require this absolute native binary path (no fallback)"
            echo "  MODEL                   Model to serve (default: Qwen/Qwen3-0.6B)"
            echo "  LORA_NAME               Example adapter (default: codelion/Qwen3-0.6B-accuracy-recovery-lora)"
            echo "  MAX_LORAS               GPU-resident adapter capacity (default: 4)"
            echo "  MAX_LORA_RANK           Maximum adapter rank (default: 64)"
            echo "  DYN_LORA_PATH           S3 download root (default: /tmp/dynamo_loras_minio)"
            echo "  CUDA_VISIBLE_DEVICES    GPU assignment (default: 0)"
            echo "  DYN_HTTP_PORT           Dynamo frontend port (default: 8000)"
            echo "  DYN_SYSTEM_PORT         Dynamo sidecar system port (default: 8081)"
            echo "  VLLM_RS_HTTP_PORT       vLLM HTTP port (default: 8100)"
            echo "  VLLM_GRPC_PORT          vLLM gRPC port (default: 30001)"
            echo "  MAX_MODEL_LEN           Maximum model length (default: 4096)"
            echo "  MAX_CONCURRENT_SEQS     Maximum concurrent sequences (default: 2)"
            echo "  DEFAULT_KV_CACHE_BYTES  KV cache cap when not profiling (default: 1119388000)"
            echo "  DYN_FORWARDPASS_METRIC_PORT  Publish forward-pass metrics for Planner (default: off)"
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
MAX_LORAS="${MAX_LORAS:-4}"
MAX_LORA_RANK="${MAX_LORA_RANK:-64}"
VLLM_RS_HTTP_PORT=$(dyn_port DYN_ENGINE_HTTP_PORT 1 "${VLLM_RS_HTTP_PORT:-8100}")
VLLM_GRPC_PORT=$(dyn_port DYN_ENGINE_GRPC_PORT 1 "${VLLM_GRPC_PORT:-30001}")
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

export DYN_LORA_ENABLED=true
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=true
export DYN_LORA_PATH="${DYN_LORA_PATH:-/tmp/dynamo_loras_minio}"
mkdir -p "$DYN_LORA_PATH"

# Both processes must see adapter paths at the same absolute location.
if [[ -z "${VLLM_RUNTIME_LORA_ALLOWED_PATH_PREFIXES:-}" ]]; then
    HF_CACHE="${HF_HUB_CACHE:-${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/hub}"
    mkdir -p "$HF_CACHE"
    export VLLM_RUNTIME_LORA_ALLOWED_PATH_PREFIXES="${DYN_LORA_PATH}:${HF_CACHE}"
fi

DEFAULT_KV_CACHE_BYTES="${DEFAULT_KV_CACHE_BYTES:-1119388000}"
GPU_MEM_ARGS=$(build_vllm_gpu_mem_args)
if [[ -z "$GPU_MEM_ARGS" ]]; then
    GPU_MEM_ARGS="--kv-cache-memory-bytes $DEFAULT_KV_CACHE_BYTES --gpu-memory-utilization 0.01"
fi

FPM_ARGS=()
if [[ -n "${DYN_FORWARDPASS_METRIC_PORT:-}" ]]; then
    DYN_FORWARDPASS_METRIC_PORT=$(fpm_base_port "$DYN_FORWARDPASS_METRIC_PORT" 0)
    export DYN_FORWARDPASS_METRIC_PORT
    FPM_ARGS=(--scheduler-cls dynamo.vllm.instrumented_scheduler.InstrumentedScheduler)
fi

HTTP_PORT="${DYN_HTTP_PORT:-8000}"
SYSTEM_PORT="${DYN_SYSTEM_PORT:-8081}"
print_launch_banner --no-curl "Launching vLLM Native-gRPC Sidecar + LoRA (1 GPU)" "$MODEL" "$HTTP_PORT" \
    "vLLM HTTP:  http://127.0.0.1:${VLLM_RS_HTTP_PORT}" \
    "vLLM gRPC:  127.0.0.1:${VLLM_GRPC_PORT}"
echo ""
echo "Once running, test with:"
echo ""
echo "  # Load an adapter (file://, hf://, or s3://). The returned lora_id is assigned by vLLM."
echo "  curl -s -X POST http://localhost:${SYSTEM_PORT}/v1/loras \\"
echo "    -H 'Content-Type: application/json' \\"
echo "    -d '{\"lora_name\": \"${LORA_NAME}\", \"source\": {\"uri\": \"hf://${LORA_NAME}\"}}' | jq ."
echo ""
echo "  # List loaded adapters"
echo "  curl -s http://localhost:${SYSTEM_PORT}/v1/loras | jq ."
echo ""
echo "  # Adapter inference"
echo "  curl http://localhost:${HTTP_PORT}/v1/chat/completions \\"
echo "    -H 'Content-Type: application/json' \\"
echo "    -d '{\"model\": \"${LORA_NAME}\", \"messages\": [{\"role\": \"user\", \"content\": \"What is deep learning?\"}], \"max_tokens\": 300, \"temperature\": 0.0}' | jq ."
echo ""
echo "  # Base-model inference, for comparison"
echo "  curl http://localhost:${HTTP_PORT}/v1/chat/completions \\"
echo "    -H 'Content-Type: application/json' \\"
echo "    -d '{\"model\": \"${MODEL}\", \"messages\": [{\"role\": \"user\", \"content\": \"What is deep learning?\"}], \"max_tokens\": 300, \"temperature\": 0.0}' | jq ."
echo ""
echo "  # Unload"
echo "  curl -X DELETE http://localhost:${SYSTEM_PORT}/v1/loras/${LORA_NAME}"
echo ""
echo "=========================================="

python -m dynamo.frontend &

# shellcheck disable=SC2086 # GPU_MEM_ARGS intentionally expands into multiple flags.
CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" \
vllm-rs serve "$MODEL" \
    --host 127.0.0.1 \
    --port "$VLLM_RS_HTTP_PORT" \
    --grpc-port "$VLLM_GRPC_PORT" \
    --max-model-len "$MAX_MODEL_LEN" \
    --reasoning-parser none \
    -- \
    --enforce-eager \
    --max-num-seqs "$MAX_CONCURRENT_SEQS" \
    --enable-lora \
    --max-loras "$MAX_LORAS" \
    --max-lora-rank "$MAX_LORA_RANK" \
    "${FPM_ARGS[@]}" \
    $GPU_MEM_ARGS \
    "${EXTRA_ARGS[@]}" &

DYN_SYSTEM_PORT="$SYSTEM_PORT" \
    "${SIDECAR_CMD[@]}" \
    --grpc-endpoint "127.0.0.1:${VLLM_GRPC_PORT}" &

wait_any_exit
