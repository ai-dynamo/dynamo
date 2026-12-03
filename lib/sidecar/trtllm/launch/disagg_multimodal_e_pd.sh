#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Requires matching encoder-handoff TRT-LLM and native sidecar builds.
set -euo pipefail
SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/../../../../examples/common/gpu_utils.sh"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/../../../../examples/common/launch_utils.sh"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/common.sh"

if [[ "${1:-}" == "--help" ]]; then
    echo "Usage: MODEL=Qwen/Qwen3-VL-2B-Instruct $0"
    echo "Requires the TRT-LLM encoder-handoff build and matching native sidecar."
    echo "MODEL_REVISION: required full checkpoint commit SHA; NIXL/UCX must be available."
    echo "EPD_MODE: e_pd (default) or e_p_d; current mode: ${EPD_MODE:-e_pd}."
    echo "disagg_multimodal_e_p_d.sh is the fixed E/P/D entrypoint."
    echo "In E+P+D, image encoder handoffs stay on P; text can use conditional prefill bypass."
    echo "TRTLLM_PYTHON: engine Python."
    echo "EPD_ENCODER_ARGS/EPD_ENGINE_ARGS: optional native YAML/JSON options for E/consumers."
    echo "ENCODER_GPU/PD_GPU/PREFILL_GPU/DECODE_GPU: explicit CUDA device IDs."
    echo "Defaults use the first inherited CUDA_VISIBLE_DEVICES entry; otherwise E/PD=0, P=1, D=2."
    echo "ENCODER_BIND_HOST: engine interface; ENCODER_CONNECT_HOST: local sidecar destination."
    echo "ENCODER_ADVERTISE_HOST: reachable encoder control address for consumers."
    echo "DYN_HTTP_PORT: frontend port; ENCODER_GRPC_PORT/PD_GRPC_PORT/DECODE_GRPC_PORT: engine ports."
    echo "Managed ports: DYN_ENGINE_GRPC_PORT1/2/3 and DYN_SYSTEM_PORT1/2/3."
    exit 0
fi
if [[ $# != 0 ]]; then
    echo "Configure this image encoder-disaggregation example through environment variables; see --help." >&2
    exit 1
fi
MODEL="${MODEL:-Qwen/Qwen3-VL-2B-Instruct}"
EPD_MODE="${EPD_MODE:-e_pd}"
case "$EPD_MODE" in
    e_pd|e_p_d) ;;
    *) echo "EPD_MODE must be e_pd or e_p_d." >&2; exit 1 ;;
esac
: "${MODEL_REVISION:?Set MODEL_REVISION to the immutable checkpoint revision}"
if [[ ! "$MODEL_REVISION" =~ ^[[:xdigit:]]{40}$ ]]; then
    echo "MODEL_REVISION must be a full immutable checkpoint commit SHA (40 hex digits)." >&2
    exit 1
fi
# Reuse the allocator's physical ID (including GPU/MIG UUIDs), rather than
# replacing a managed allocation with physical defaults 0/1/2. Explicit role
# overrides still allow operators to spread workers across several devices.
role_gpu() {
    if [[ -n "$1" ]]; then
        printf '%s\n' "$1"
    elif [[ -v CUDA_VISIBLE_DEVICES ]]; then
        inherited_gpu_id
    else
        printf '%s\n' "$2"
    fi
}
ENCODER_GPU=$(role_gpu "${ENCODER_GPU:-}" 0)
if [[ "$EPD_MODE" == e_pd ]]; then
    PD_GPU=$(role_gpu "${PD_GPU:-}" 0)
else
    PREFILL_GPU=$(role_gpu "${PREFILL_GPU:-}" 1)
    DECODE_GPU=$(role_gpu "${DECODE_GPU:-}" 2)
fi
ENCODER_BIND_HOST="${ENCODER_BIND_HOST:-127.0.0.1}"
ENCODER_CONNECT_HOST="${ENCODER_CONNECT_HOST:-$ENCODER_BIND_HOST}"
case "$ENCODER_CONNECT_HOST" in
    0.0.0.0) ENCODER_CONNECT_HOST=127.0.0.1 ;;
    ::|'[::]') ENCODER_CONNECT_HOST=::1 ;;
esac
ENCODER_ADVERTISE_HOST="${ENCODER_ADVERTISE_HOST:-$ENCODER_CONNECT_HOST}"
# Bracket IPv6 literals in gRPC authorities.
grpc_address() {
    local host="$1" port="$2"
    if [[ "$host" == *:* && "$host" != \[*\] ]]; then
        host="[$host]"
    fi
    printf '%s:%s\n' "$host" "$port"
}
ENCODER_GRPC_PORT=$(dyn_port DYN_ENGINE_GRPC_PORT 1 "${ENCODER_GRPC_PORT:-30001}")
PD_GRPC_PORT=$(dyn_port DYN_ENGINE_GRPC_PORT 2 "${PD_GRPC_PORT:-30011}")
ENCODER_SYSTEM_PORT=$(dyn_port DYN_SYSTEM_PORT 1 8081)
CONSUMER_SYSTEM_PORT=$(dyn_port DYN_SYSTEM_PORT 2 8082)
if [[ "$EPD_MODE" == e_p_d ]]; then
    DECODE_GRPC_PORT=$(dyn_port DYN_ENGINE_GRPC_PORT 3 "${DECODE_GRPC_PORT:-30021}")
    DECODE_SYSTEM_PORT=$(dyn_port DYN_SYSTEM_PORT 3 8083)
fi
TRTLLM_PYTHON="${TRTLLM_PYTHON:-python3}"
# The preflight repeats TESTED_SCHEMA_RELEASES from lib/backends/trtllm/src/lib.rs,
# because the launchers ship without lib/backends. A sidecar testkit test fails
# when a release listed there is missing here.
"$TRTLLM_PYTHON" -c '
from tensorrt_llm.grpc.openengine.bindings import (
    SCHEMA_RELEASE, encoding_pb2, openengine_pb2
)
tested = (
    # OpenEngine v0.2.0, as a legacy Buf module commit.
    "b7001e32713d4b8abc70d49dd1be6113",
    # The openengine 0.2.2 crate, as an OpenEngine Git commit.
    "0166d57b0601eba4e6a8b20c5012e2ce9f916ddd",
)
service = openengine_pb2.DESCRIPTOR.services_by_name.get("Encoder")
if (
    SCHEMA_RELEASE not in tested
    or service is None
    or "Encode" not in service.methods_by_name
    or service.methods_by_name["Encode"].server_streaming
    or "ReleaseEncodedMedia" not in service.methods_by_name
    or "encoded_media" not in encoding_pb2.EncodeResponse.DESCRIPTOR.fields_by_name
):
    raise RuntimeError("Install the matching native encoded-media TRT-LLM build")
'
# Resolve once, before launching children: all engines, sidecar tokenizers and
# frontend-discovered templates must read the same immutable snapshot.
MODEL_PATH=$("$TRTLLM_PYTHON" - "$MODEL" "$MODEL_REVISION" <<'PY'
import sys
from pathlib import Path

from huggingface_hub import constants, snapshot_download

model = Path(sys.argv[1])
if model.is_dir():
    print(model.resolve())
else:
    print(snapshot_download(
        repo_id=sys.argv[1], revision=sys.argv[2], local_files_only=constants.HF_HUB_OFFLINE
    ))
PY
)
resolve_sidecar trtllm SIDECAR_CMD
RUN_DIR="$(mktemp -d "${TMPDIR:-/tmp}/trtllm-epd.XXXXXXXX")"
cleanup() {
    local result=$?
    rm -rf -- "$RUN_DIR" || true
    dynamo_reap_and_exit "$result"
}
trap cleanup EXIT
export TRTLLM_OPENENGINE_ENCODER_TRANSFER=nixl
export TRTLLM_OPENENGINE_ENCODER_MODEL_REVISION="$MODEL_REVISION"

CONTEXT="${TRTLLM_CONTEXT_LENGTH:-4096}"
trtllm_write_merged_config "${EPD_ENCODER_ARGS:-}" \
    '{"mm_encoder_only":true}' \
    "$RUN_DIR/encode.yaml" "$TRTLLM_PYTHON" \
    '{"max_batch_size":1,"dtype":"bfloat16"}'
CONSUMER_OPTIONS='{"disable_mm_encoder":true}'
CONSUMER_ARGS=()
CONSUMER_GPU="${PD_GPU:-}"
TOPOLOGY="E+PD"
if [[ "$EPD_MODE" == e_p_d ]]; then
    CONSUMER_OPTIONS='{"disable_mm_encoder":true,"cache_transceiver_config":{"backend":"NIXL"}}'
    CONSUMER_ARGS+=(--disaggregation-mode prefill)
    CONSUMER_GPU="$PREFILL_GPU"
    TOPOLOGY="E+P+D"
fi
CONSUMER_OVERRIDES=$(build_trtllm_override_args_with_mem --merge-with-json "$CONSUMER_OPTIONS")
trtllm_write_merged_config "${EPD_ENGINE_ARGS:-}" "$CONSUMER_OVERRIDES" \
    "$RUN_DIR/pd.yaml" "$TRTLLM_PYTHON" \
    '{"guided_decoding_backend":"xgrammar","max_batch_size":1,"dtype":"bfloat16"}'
print_launch_banner --multimodal "TensorRT-LLM sidecar image $TOPOLOGY" "$MODEL" "${DYN_HTTP_PORT:-8000}"
python3 -m dynamo.frontend &
TRTLLM_OPENENGINE_ENCODER_ENDPOINT="$(grpc_address "$ENCODER_ADVERTISE_HOST" "$ENCODER_GRPC_PORT")" \
CUDA_VISIBLE_DEVICES="$ENCODER_GPU" "$TRTLLM_PYTHON" -m tensorrt_llm.commands.serve "$MODEL_PATH" \
    --grpc --grpc-protocol openengine --host "$ENCODER_BIND_HOST" --port "$ENCODER_GRPC_PORT" \
    --served_model_name "$MODEL" --max_seq_len "$CONTEXT" --extra_llm_api_options "$RUN_DIR/encode.yaml" &
CUDA_VISIBLE_DEVICES="$CONSUMER_GPU" "$TRTLLM_PYTHON" -m tensorrt_llm.commands.serve "$MODEL_PATH" \
    --grpc --grpc-protocol openengine --host 127.0.0.1 --port "$PD_GRPC_PORT" \
    --served_model_name "$MODEL" --max_seq_len "$CONTEXT" --extra_llm_api_options "$RUN_DIR/pd.yaml" &
DYN_SYSTEM_PORT="$ENCODER_SYSTEM_PORT" "${SIDECAR_CMD[@]}" \
    --grpc-endpoint "$(grpc_address "$ENCODER_CONNECT_HOST" "$ENCODER_GRPC_PORT")" --model-path "$MODEL_PATH" \
    --disaggregation-mode encode --context-length "$CONTEXT" &
DYN_SYSTEM_PORT="$CONSUMER_SYSTEM_PORT" "${SIDECAR_CMD[@]}" \
    --grpc-endpoint "127.0.0.1:$PD_GRPC_PORT" --model-path "$MODEL_PATH" \
    --route-to-encoder --context-length "$CONTEXT" "${CONSUMER_ARGS[@]}" &
if [[ "$EPD_MODE" == e_p_d ]]; then
    CUDA_VISIBLE_DEVICES="$DECODE_GPU" "$TRTLLM_PYTHON" -m tensorrt_llm.commands.serve "$MODEL_PATH" \
        --grpc --grpc-protocol openengine --host 127.0.0.1 --port "$DECODE_GRPC_PORT" \
        --served_model_name "$MODEL" --max_seq_len "$CONTEXT" --extra_llm_api_options "$RUN_DIR/pd.yaml" &
    DYN_SYSTEM_PORT="$DECODE_SYSTEM_PORT" "${SIDECAR_CMD[@]}" \
        --grpc-endpoint "127.0.0.1:$DECODE_GRPC_PORT" --model-path "$MODEL_PATH" \
        --disaggregation-mode decode --context-length "$CONTEXT" &
fi
wait_any_exit
