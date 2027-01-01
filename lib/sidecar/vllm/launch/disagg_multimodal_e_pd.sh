#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Encoder + aggregated prefill/decode serving through native vLLM gRPC (2 GPUs).

set -e

SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"
# Resolved relative to this script, not via $DYNAMO_HOME: vllm_runtime.Dockerfile
# bakes DYNAMO_HOME=/opt/dynamo, which has no examples/ directory.
# shellcheck disable=SC1091 # Resolved relative to this script at runtime.
source "$SCRIPT_DIR/../../../../examples/common/gpu_utils.sh" # build_vllm_gpu_mem_args
# shellcheck disable=SC1091 # Resolved relative to this script at runtime.
source "$SCRIPT_DIR/../../../../examples/common/launch_utils.sh" # print_launch_banner, wait_any_exit

MODEL="${MODEL:-Qwen/Qwen2.5-VL-3B-Instruct}"

EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
    case $1 in
        --model)
            if [[ $# -lt 2 || "$2" == -* ]]; then
                echo "Missing value for --model"
                exit 1
            fi
            MODEL="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 [--model <name>] [vLLM engine options...]"
            echo
            echo "Environment overrides:"
            echo "  DYNAMO_SIDECAR_BIN      Require this absolute native binary path (no fallback)"
            echo "  EC_SHARED_STORAGE_PATH  Existing shared EC directory; otherwise a temporary directory is created"
            echo "  DYN_HTTP_PORT           Dynamo frontend port (default: 8000)"
            echo "  DYN_SYSTEM_PORT1        Encoder sidecar system port (default: 8081)"
            echo "  DYN_SYSTEM_PORT2        PD sidecar system port (default: 8082)"
            echo "  VLLM_ENCODER_HTTP_PORT  Encoder vLLM HTTP port (default: 8100)"
            echo "  VLLM_ENCODER_GRPC_PORT  Encoder vLLM gRPC port (default: 30001)"
            echo "  VLLM_PD_HTTP_PORT       PD vLLM HTTP port (default: 8110)"
            echo "  VLLM_PD_GRPC_PORT       PD vLLM gRPC port (default: 30011)"
            echo "  VLLM_ENCODER_GPU        Encoder GPU index (default: 0)"
            echo "  VLLM_PD_GPU             PD GPU index (default: 1)"
            echo "  DYN_ENGINE_HTTP_PORT1/2  Allocated engine HTTP ports (encode/PD)"
            echo "  DYN_ENGINE_GRPC_PORT1/2  Allocated engine gRPC ports (encode/PD)"
            echo "  DYN_FORWARDPASS_METRIC_PORT  Publish FPM for PD on this port (default: off)"
            exit 0
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

resolve_sidecar vllm SIDECAR_CMD

EC_STORAGE_OWNED=false
if [[ -z "${EC_SHARED_STORAGE_PATH:-}" ]]; then
    EC_SHARED_STORAGE_PATH="$(mktemp -d "${TMPDIR:-/tmp}/dynamo-vllm-ec.XXXXXX")"
    EC_STORAGE_OWNED=true
else
    mkdir -p "$EC_SHARED_STORAGE_PATH"
fi

epd_exit_trap() {
    local _rc=$?
    if [[ "$EC_STORAGE_OWNED" == true ]]; then
        rm -rf -- "$EC_SHARED_STORAGE_PATH"
    fi
    dynamo_reap_and_exit "$_rc"
}
trap epd_exit_trap EXIT

MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
MAX_CONCURRENT_SEQS="${MAX_CONCURRENT_SEQS:-2}"
VLLM_ENCODER_HTTP_PORT=$(dyn_port DYN_ENGINE_HTTP_PORT 1 "${VLLM_ENCODER_HTTP_PORT:-8100}")
VLLM_ENCODER_GRPC_PORT=$(dyn_port DYN_ENGINE_GRPC_PORT 1 "${VLLM_ENCODER_GRPC_PORT:-30001}")
VLLM_PD_HTTP_PORT=$(dyn_port DYN_ENGINE_HTTP_PORT 2 "${VLLM_PD_HTTP_PORT:-8110}")
VLLM_PD_GRPC_PORT=$(dyn_port DYN_ENGINE_GRPC_PORT 2 "${VLLM_PD_GRPC_PORT:-30011}")
VLLM_ENCODER_GPU="${VLLM_ENCODER_GPU:-0}"
VLLM_PD_GPU="${VLLM_PD_GPU:-1}"
ENCODER_GPU_MEMORY_UTILIZATION="${ENCODER_GPU_MEMORY_UTILIZATION:-0.1}"

DEFAULT_KV_CACHE_BYTES="${DEFAULT_KV_CACHE_BYTES:-1119388000}"
GPU_MEM_ARGS=$(build_vllm_gpu_mem_args)
if [[ -z "$GPU_MEM_ARGS" ]]; then
    GPU_MEM_ARGS="--kv-cache-memory-bytes $DEFAULT_KV_CACHE_BYTES --gpu-memory-utilization 0.01"
fi

FPM_ARGS=()
PD_FPM_ENV=()
if [[ -n "${DYN_FORWARDPASS_METRIC_PORT:-}" ]]; then
    DYN_FORWARDPASS_METRIC_PORT=$(fpm_base_port "$DYN_FORWARDPASS_METRIC_PORT" 0)
    FPM_ARGS=(--scheduler-cls dynamo.vllm.instrumented_scheduler.InstrumentedScheduler)
    PD_FPM_ENV=("DYN_FORWARDPASS_METRIC_PORT=$DYN_FORWARDPASS_METRIC_PORT")
fi

ENCODER_EC_CONFIG="{\"ec_connector\":\"ECExampleConnector\",\"ec_role\":\"ec_producer\",\"ec_connector_extra_config\":{\"shared_storage_path\":\"${EC_SHARED_STORAGE_PATH}\"}}"
CONSUMER_EC_CONFIG="{\"ec_connector\":\"ECExampleConnector\",\"ec_role\":\"ec_consumer\",\"ec_connector_extra_config\":{\"shared_storage_path\":\"${EC_SHARED_STORAGE_PATH}\"}}"

HTTP_PORT="${DYN_HTTP_PORT:-8000}"
print_launch_banner --multimodal "Launching vLLM Sidecar E+PD Serving (2 GPUs)" "$MODEL" "$HTTP_PORT" \
    "Encoder: GPU ${VLLM_ENCODER_GPU}, HTTP ${VLLM_ENCODER_HTTP_PORT}, gRPC ${VLLM_ENCODER_GRPC_PORT}" \
    "PD:      GPU ${VLLM_PD_GPU}, HTTP ${VLLM_PD_HTTP_PORT}, gRPC ${VLLM_PD_GRPC_PORT}" \
    "EC path: ${EC_SHARED_STORAGE_PATH}"

python -m dynamo.frontend &

# Encoder-only vLLM has no KV cache, so GPU_MEM_ARGS is inapplicable.
# ENCODER_GPU_MEMORY_UTILIZATION sets --gpu-memory-utilization independently.
env -u DYN_FORWARDPASS_METRIC_PORT \
CUDA_VISIBLE_DEVICES="$VLLM_ENCODER_GPU" \
vllm-rs serve "$MODEL" \
    --host 127.0.0.1 \
    --port "$VLLM_ENCODER_HTTP_PORT" \
    --grpc-port "$VLLM_ENCODER_GRPC_PORT" \
    --max-model-len "$MAX_MODEL_LEN" \
    --reasoning-parser none \
    -- \
    --mm-encoder-only \
    --enforce-eager \
    --no-enable-prefix-caching \
    --max-num-batched-tokens 114688 \
    --max-num-seqs "$MAX_CONCURRENT_SEQS" \
    --gpu-memory-utilization "$ENCODER_GPU_MEMORY_UTILIZATION" \
    --ec-transfer-config "$ENCODER_EC_CONFIG" \
    "${EXTRA_ARGS[@]}" &

# shellcheck disable=SC2086 # GPU_MEM_ARGS intentionally expands into multiple flags.
env "${PD_FPM_ENV[@]}" \
CUDA_VISIBLE_DEVICES="$VLLM_PD_GPU" \
vllm-rs serve "$MODEL" \
    --host 127.0.0.1 \
    --port "$VLLM_PD_HTTP_PORT" \
    --grpc-port "$VLLM_PD_GRPC_PORT" \
    --max-model-len "$MAX_MODEL_LEN" \
    --reasoning-parser none \
    -- \
    --enforce-eager \
    --max-num-seqs "$MAX_CONCURRENT_SEQS" \
    --ec-transfer-config "$CONSUMER_EC_CONFIG" \
    "${FPM_ARGS[@]}" \
    $GPU_MEM_ARGS \
    "${EXTRA_ARGS[@]}" &

env -u DYN_FORWARDPASS_METRIC_PORT \
DYN_SYSTEM_PORT="${DYN_SYSTEM_PORT1:-8081}" \
    "${SIDECAR_CMD[@]}" \
    --grpc-endpoint "127.0.0.1:${VLLM_ENCODER_GRPC_PORT}" \
    --disaggregation-mode encode &

env "${PD_FPM_ENV[@]}" \
DYN_SYSTEM_PORT="${DYN_SYSTEM_PORT2:-8082}" \
    "${SIDECAR_CMD[@]}" \
    --grpc-endpoint "127.0.0.1:${VLLM_PD_GRPC_PORT}" \
    --route-to-encoder &

wait_any_exit
