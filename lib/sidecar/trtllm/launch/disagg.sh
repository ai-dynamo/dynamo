#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Disaggregated serving through two TensorRT-LLM OpenEngine gRPC servers (2 workers).
#
# Run with `TRTLLM_PYTHON` from `nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc6.dev202612040007`.
# The bindings it needs are installed by the helper below.
#
# KV cache moves prefill -> decode engine-to-engine over the cache transceiver,
# not through the sidecars. Dynamo carries only the handoff: the prefill worker
# returns a `KvSessionRef` and the decode worker replays it.

set -e

SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"
# Resolved relative to this script, not via $DYNAMO_HOME, for the reason agg.sh
# states: some runtime images bake DYNAMO_HOME to a minimal install path with no
# examples/ directory, and `${DYNAMO_HOME:-...}` lets that baked value win and
# silently break sourcing.
# shellcheck disable=SC1091 # Resolved relative to this script at runtime.
source "$SCRIPT_DIR/../../../../examples/common/gpu_utils.sh"   # build_trtllm_override_args_with_mem
# shellcheck disable=SC1091 # Resolved relative to this script at runtime.
source "$SCRIPT_DIR/../../../../examples/common/launch_utils.sh" # print_launch_banner, wait_any_exit
# shellcheck disable=SC1091 # Resolved relative to this script at runtime.
source "$SCRIPT_DIR/common.sh"    # trtllm_ensure_openengine_bindings, trtllm_resolve_context_length

MODEL="${MODEL:-Qwen/Qwen3-0.6B}"

EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
    case $1 in
        --model|--model-path)
            if [[ $# -lt 2 || "$2" == -* ]]; then
                echo "Missing value for $1"
                echo "Use --help for usage information"
                exit 1
            fi
            MODEL="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 [--model|--model-path <name>] [TensorRT-LLM engine options...]"
            echo
            echo "Additional options are passed to both TensorRT-LLM engines."
            echo
            echo "Environment overrides:"
            echo "  DYNAMO_SIDECAR_BIN      Require this absolute native binary path (no fallback)"
            echo "  MODEL                     Model to serve (default: Qwen/Qwen3-0.6B)"
            echo "  TRTLLM_PYTHON             Python with TensorRT-LLM installed (default: python3)"
            echo "  TRTLLM_PREFILL_GPU        Prefill GPU assignment (default: assigned entry 1; standalone: 0)"
            echo "  TRTLLM_DECODE_GPU         Decode GPU assignment (default: assigned entry 2; standalone: 1)"
            echo "  DYN_HTTP_PORT             Dynamo frontend port (default: 8000)"
            echo "  DYN_SYSTEM_PORT1          Prefill sidecar system port (default: 8081)"
            echo "  DYN_SYSTEM_PORT2          Decode sidecar system port (default: 8082)"
            echo "  TRTLLM_PREFILL_GRPC_PORT  Prefill TensorRT-LLM gRPC port (default: 30001)"
            echo "  TRTLLM_DECODE_GRPC_PORT   Decode TensorRT-LLM gRPC port (default: 30011)"
            echo "  TRTLLM_CACHE_TRANSCEIVER_BACKEND  KV transfer backend (default: NIXL)"
            echo "  TRTLLM_CONTEXT_LENGTH     Model context length, applied to both engines and both"
            echo "                            sidecars (default: 4096; unset when --max_seq_len is given)"
            exit 0
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

resolve_sidecar trtllm SIDECAR_CMD

TRTLLM_EXTRA_CONFIG=""
trtllm_exit_trap() {
    local rc=$?
    if [[ -n "$TRTLLM_EXTRA_CONFIG" ]]; then
        rm -f -- "$TRTLLM_EXTRA_CONFIG"
    fi
    echo "Cleaning up..."
    dynamo_reap_and_exit "$rc"
}
trap trtllm_exit_trap EXIT

TRTLLM_PYTHON="${TRTLLM_PYTHON:-python3}"
TRTLLM_HOST="127.0.0.1"
# Managed ports are indexed like DYN_SYSTEM_PORT{N}: worker 1 is prefill, 2 is decode.
TRTLLM_PREFILL_GRPC_PORT=$(dyn_port DYN_ENGINE_GRPC_PORT 1 "${TRTLLM_PREFILL_GRPC_PORT:-30001}")
TRTLLM_DECODE_GRPC_PORT=$(dyn_port DYN_ENGINE_GRPC_PORT 2 "${TRTLLM_DECODE_GRPC_PORT:-30011}")
if [[ -z "${TRTLLM_PREFILL_GPU:-}" ]]; then
    TRTLLM_PREFILL_GPU=$(assigned_gpu_id 0)
fi
if [[ -z "${TRTLLM_DECODE_GPU:-}" ]]; then
    TRTLLM_DECODE_GPU=$(assigned_gpu_id 1)
fi
TRTLLM_CACHE_TRANSCEIVER_BACKEND="${TRTLLM_CACHE_TRANSCEIVER_BACKEND:-NIXL}"

# `--extra_llm_api_options` (alias `--config`) is last-wins, not additive, so a
# forwarded copy would drop the transceiver and leave the prefill worker
# producing a handoff no decode worker can consume -- as an opaque engine-side
# transfer error, not a launcher one. Refuse it rather than silently losing the
# setting.
for arg in "${EXTRA_ARGS[@]}"; do
    case "$arg" in
        --extra_llm_api_options|--extra_llm_api_options=*|--config|--config=*)
            echo "Cannot forward ${arg%%=*}: this launcher needs it for" >&2
            echo "cache_transceiver_config and guided_decoding_backend. Merge your" >&2
            echo "settings into that file, or set TRTLLM_CACHE_TRANSCEIVER_BACKEND and" >&2
            echo "run the engines yourself." >&2
            exit 1
            ;;
    esac
done

trtllm_resolve_context_length "${EXTRA_ARGS[@]}"

trtllm_ensure_openengine_bindings "$TRTLLM_PYTHON"

# Both engines need a cache transceiver or the handoff has nothing to move the
# KV cache over. NIXL picks its own underlying transport (UCX where there is no
# RDMA fabric) and is the path Dynamo uses elsewhere for disaggregation. Both
# also need a guided-decoding backend to enforce a required or named tool_choice.
TRTLLM_EXTRA_CONFIG=$(mktemp "${TMPDIR:-/tmp}/dynamo-trtllm-sidecar.XXXXXX.yaml")
build_trtllm_override_args_with_mem \
    --merge-with-json "{\"cache_transceiver_config\": {\"backend\": \"${TRTLLM_CACHE_TRANSCEIVER_BACKEND}\"}, \"guided_decoding_backend\": \"xgrammar\"}" \
    > "$TRTLLM_EXTRA_CONFIG"

HTTP_PORT="${DYN_HTTP_PORT:-8000}"

print_launch_banner "Launching TensorRT-LLM OpenEngine-gRPC Sidecar (Disaggregated, 2 workers)" "$MODEL" "$HTTP_PORT" \
    "Prefill:     GPU ${TRTLLM_PREFILL_GPU}, gRPC ${TRTLLM_HOST}:${TRTLLM_PREFILL_GRPC_PORT}" \
    "Decode:      GPU ${TRTLLM_DECODE_GPU}, gRPC ${TRTLLM_HOST}:${TRTLLM_DECODE_GRPC_PORT}" \
    "KV transfer: ${TRTLLM_CACHE_TRANSCEIVER_BACKEND} cache transceiver" \
    "Context length:    ${TRTLLM_CONTEXT_LENGTH:-from engine report}"

python3 -m dynamo.frontend &

# TensorRT-LLM's OpenEngine gRPC listener is unauthenticated; keep it on
# loopback. The cache transceiver binds its own port on a routable address, so
# the engines still reach each other.
CUDA_VISIBLE_DEVICES="$TRTLLM_PREFILL_GPU" \
"$TRTLLM_PYTHON" -m tensorrt_llm.commands.serve "$MODEL" \
    --grpc \
    --grpc-protocol openengine \
    --host "$TRTLLM_HOST" \
    --port "$TRTLLM_PREFILL_GRPC_PORT" \
    "${TRTLLM_MAX_SEQ_LEN_ARGS[@]}" \
    --extra_llm_api_options "$TRTLLM_EXTRA_CONFIG" \
    "${EXTRA_ARGS[@]}" &

CUDA_VISIBLE_DEVICES="$TRTLLM_DECODE_GPU" \
"$TRTLLM_PYTHON" -m tensorrt_llm.commands.serve "$MODEL" \
    --grpc \
    --grpc-protocol openengine \
    --host "$TRTLLM_HOST" \
    --port "$TRTLLM_DECODE_GRPC_PORT" \
    "${TRTLLM_MAX_SEQ_LEN_ARGS[@]}" \
    --extra_llm_api_options "$TRTLLM_EXTRA_CONFIG" \
    "${EXTRA_ARGS[@]}" &

# `--disaggregation-mode prefill` also registers this worker under the `prefill`
# component, which is what the frontend's prefill router targets.
DYN_SYSTEM_PORT="${DYN_SYSTEM_PORT1:-8081}" \
    "${SIDECAR_CMD[@]}" \
    --disaggregation-mode prefill \
    --grpc-endpoint "${TRTLLM_HOST}:${TRTLLM_PREFILL_GRPC_PORT}" \
    --model-path "$MODEL" \
    "${TRTLLM_CONTEXT_LENGTH_ARGS[@]}" &

DYN_SYSTEM_PORT="${DYN_SYSTEM_PORT2:-8082}" \
    "${SIDECAR_CMD[@]}" \
    --disaggregation-mode decode \
    --grpc-endpoint "${TRTLLM_HOST}:${TRTLLM_DECODE_GRPC_PORT}" \
    --model-path "$MODEL" \
    "${TRTLLM_CONTEXT_LENGTH_ARGS[@]}" &

wait_any_exit
