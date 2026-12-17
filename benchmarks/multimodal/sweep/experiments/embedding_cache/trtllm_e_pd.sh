#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# 1 Encode + 1 PD worker (disaggregated E + PD)
# Encode and PD use the first and second assigned GPUs by default.
#
# Usage:
#   bash trtllm_e_pd.sh
#   bash trtllm_e_pd.sh --multimodal-embedding-cache-capacity-gb 10

# Environment variables with defaults
export DYNAMO_HOME=${DYNAMO_HOME:-"/workspace"}
source "$DYNAMO_HOME/examples/common/gpu_utils.sh" || exit 1
if [[ -z "${ENCODE_CUDA_VISIBLE_DEVICES:-}" ]]; then
    ENCODE_CUDA_VISIBLE_DEVICES=$(assigned_gpu_id 0) || exit 1
fi
if [[ -z "${PD_CUDA_VISIBLE_DEVICES:-}" ]]; then
    PD_CUDA_VISIBLE_DEVICES=$(assigned_gpu_id 1) || exit 1
fi
export MODEL_PATH="/huggingface/local/llava-v1.6-mistral-7b-hf-pinned"
export SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-"llava-v1.6-mistral-7b-hf"}
export PREFILL_ENGINE_ARGS=${PREFILL_ENGINE_ARGS:-"$DYNAMO_HOME/examples/backends/trtllm/engine_configs/llava-v1.6-mistral-7b-hf/prefill.yaml"}
export DECODE_ENGINE_ARGS=${DECODE_ENGINE_ARGS:-"$DYNAMO_HOME/examples/backends/trtllm/engine_configs/llava-v1.6-mistral-7b-hf/decode.yaml"}
export ENCODE_ENGINE_ARGS=${ENCODE_ENGINE_ARGS:-"$DYNAMO_HOME/examples/backends/trtllm/engine_configs/llava-v1.6-mistral-7b-hf/encode.yaml"}
export ENCODE_ENDPOINT=${ENCODE_ENDPOINT:-"dyn://dynamo.encode.generate"}
export MODALITY=${MODALITY:-"multimodal"}
export ALLOWED_LOCAL_MEDIA_PATH=${ALLOWED_LOCAL_MEDIA_PATH:-"/tmp"}
export MAX_FILE_SIZE_MB=${MAX_FILE_SIZE_MB:-50}
export CUSTOM_TEMPLATE=${CUSTOM_TEMPLATE:-"$DYNAMO_HOME/examples/backends/trtllm/templates/llava_multimodal.jinja"}

# Extra arguments forwarded to the PD worker (e.g. --multimodal-embedding-cache-capacity-gb 10)
EXTRA_PD_ARGS=("$@")

# Setup cleanup trap
cleanup() {
    echo "Cleaning up background processes..."
    kill $DYNAMO_PID $ENCODE_PID $PD_PID_1 2>/dev/null || true
    wait $DYNAMO_PID $ENCODE_PID $PD_PID_1 2>/dev/null || true
    echo "Cleanup complete."
}
trap cleanup EXIT INT TERM

# run frontend
# dynamo.frontend accepts either --http-port flag or DYN_HTTP_PORT env var (defaults to 8000)
python3 -m dynamo.frontend &
DYNAMO_PID=$!

# run encode worker
CUDA_VISIBLE_DEVICES="$ENCODE_CUDA_VISIBLE_DEVICES" python3 -m dynamo.trtllm \
  --model-path "$MODEL_PATH" \
  --extra-engine-args "$ENCODE_ENGINE_ARGS" \
  --modality "$MODALITY" \
  --allowed-local-media-path "$ALLOWED_LOCAL_MEDIA_PATH" \
  --max-file-size-mb "$MAX_FILE_SIZE_MB" \
  --custom-jinja-template "$CUSTOM_TEMPLATE" \
  --disaggregation-mode encode &
ENCODE_PID=$!

# run PD worker 1
CUDA_VISIBLE_DEVICES="$PD_CUDA_VISIBLE_DEVICES" python3 -m dynamo.trtllm \
  --model-path "$MODEL_PATH" \
  --extra-engine-args "$PD_ENGINE_ARGS" \
  --modality "$MODALITY" \
  --encode-endpoint "$ENCODE_ENDPOINT" \
  --disaggregation-mode pd \
  --custom-jinja-template "$CUSTOM_TEMPLATE" \
  "${EXTRA_PD_ARGS[@]}" &
PD_PID_1=$!

wait $DYNAMO_PID
