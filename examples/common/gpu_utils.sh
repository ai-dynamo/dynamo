#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Shared GPU utility functions for launch scripts (source, don't execute).
#
# Usage:
#   source "$(dirname "$(readlink -f "$0")")/../common/gpu_utils.sh"
#   # or with SCRIPT_DIR already set:
#   source "$SCRIPT_DIR/../common/gpu_utils.sh"
#
# Functions:
#
#   build_vllm_gpu_mem_args
#       vLLM:   _PROFILE_OVERRIDE_VLLM_KV_CACHE_BYTES → --kv-cache-memory-bytes N --gpu-memory-utilization 0.01
#
#   build_sglang_gpu_mem_args
#       SGLang: _PROFILE_OVERRIDE_SGLANG_MAX_TOTAL_TOKENS → token and Mamba cache caps
#
#       Note: TensorRT-LLM uses build_trtllm_override_args_with_mem() instead (requires JSON merging)
#
#   inherited_gpu_id  → first inherited CUDA_VISIBLE_DEVICES entry; fails if missing
#   assigned_gpu_id INDEX → inherited entry at INDEX, or INDEX for standalone runs
#   set_disagg_gpu_masks TP_SIZE → export prefill/decode masks, preserving overrides
#
# Usage:
#   GPU_MEM_ARGS=$(build_sglang_gpu_mem_args)
#   python -m dynamo.sglang --model-path "$MODEL" $GPU_MEM_ARGS &
#
#   GPU_MEM_ARGS=$(build_vllm_gpu_mem_args)
#   python -m dynamo.vllm --model "$MODEL" $GPU_MEM_ARGS &


# ---------------------------------------------------------------------------
# build_vllm_gpu_mem_args
#   Returns vLLM CLI args for GPU memory control.
#   Empty if _PROFILE_OVERRIDE_VLLM_KV_CACHE_BYTES is not set.
#
#   --kv-cache-memory-bytes is per-process: each vLLM worker gets the same
#   value, even in multi-worker-per-GPU setups (e.g. disagg_same_gpu.sh).
#   The profiler finds the per-worker budget directly.
#
#   --gpu-memory-utilization 0.01 prevents vLLM's startup check from rejecting
#   the launch when co-resident tests use >10% of VRAM (vLLM checks free memory
#   against the fraction *before* applying the byte cap).
# ---------------------------------------------------------------------------
build_vllm_gpu_mem_args() {
    if [[ -n "${_PROFILE_OVERRIDE_VLLM_KV_CACHE_BYTES:-}" ]]; then
        echo "--kv-cache-memory-bytes ${_PROFILE_OVERRIDE_VLLM_KV_CACHE_BYTES} --gpu-memory-utilization 0.01"
        return 0
    fi

    echo ""
}


# The parallel test runner pins each test's card in CUDA_VISIBLE_DEVICES; a literal 0 overcommits GPU 0.
inherited_gpu_id() {
    local devices="${CUDA_VISIBLE_DEVICES:-}"
    local device="${devices%%,*}"
    if [[ -z "$device" ]]; then
        echo "CUDA_VISIBLE_DEVICES must name a GPU for single-GPU mode" >&2
        return 1
    fi
    printf '%s\n' "$device"
}


# Map a logical GPU index through the assignment without selecting an unassigned card.
assigned_gpu_id() {
    local index="$1"
    if [[ ! "$index" =~ ^[0-9]+$ ]]; then
        echo "GPU index must be non-negative: $index" >&2
        return 1
    fi
    if [[ ! -v CUDA_VISIBLE_DEVICES ]]; then
        printf '%s\n' "$index"
        return 0
    fi
    local -a devices
    IFS=',' read -r -a devices <<< "$CUDA_VISIBLE_DEVICES"
    local device position
    for ((position = 0; position <= index; position++)); do
        device="${devices[position]:-}"
        device="${device#"${device%%[![:space:]]*}"}"
        device="${device%"${device##*[![:space:]]}"}"
        if [[ ! "$device" =~ ^[0-9]+$ && ! "$device" == GPU-?* && ! "$device" == MIG-?* ]]; then
            echo "CUDA_VISIBLE_DEVICES must name a visible GPU at index $index" >&2
            return 1
        fi
    done
    printf '%s\n' "$device"
}


set_disagg_gpu_masks() {
    local tp_size="$1"
    local role gpu_var gpu_offset gpu_mask slot gpu
    for role in PREFILL DECODE; do
        gpu_var="${role}_CUDA_VISIBLE_DEVICES"
        if [[ -z "${!gpu_var:-}" ]]; then
            gpu_offset=0
            if [[ "$role" == DECODE ]]; then
                gpu_offset="$tp_size"
            fi
            gpu_mask=""
            for ((slot = 0; slot < tp_size; slot++)); do
                gpu=$(assigned_gpu_id "$((gpu_offset + slot))") || return
                gpu_mask="${gpu_mask:+$gpu_mask,}$gpu"
            done
            printf -v "$gpu_var" '%s' "$gpu_mask"
        fi
        export "$gpu_var"
    done
}


# ---------------------------------------------------------------------------
# build_sglang_gpu_mem_args
#   Returns SGLang CLI args for GPU memory control.
#   Empty if _PROFILE_OVERRIDE_SGLANG_MAX_TOTAL_TOKENS is not set.
# ---------------------------------------------------------------------------
build_sglang_gpu_mem_args() {
    if [[ -n "${_PROFILE_OVERRIDE_SGLANG_MAX_TOTAL_TOKENS:-}" ]]; then
        # --mem-fraction-static 0.9: SGLang sizes the KV cache pool using this
        # fraction of pre-model-load memory BEFORE applying --max-total-tokens.
        # The default (~0.65) can request more pool memory than is available on
        # smaller GPUs (e.g. L4 24 GiB) even when the token cap would fit.
        # Setting 0.9 maximises the pool headroom; the token cap controls the
        # actual allocation.
        # Hybrid models size the Mamba state cache from free VRAM independently
        # of the token cap; bound it so parallel tests cannot starve each other.
        echo "--max-total-tokens ${_PROFILE_OVERRIDE_SGLANG_MAX_TOTAL_TOKENS} --mem-fraction-static 0.9 --max-mamba-cache-size 64"
        return 0
    fi

    echo ""
}


# ---------------------------------------------------------------------------
# build_trtllm_override_args_with_mem [--merge-with-json JSON]
#   TensorRT-LLM-specific: builds JSON for --override-engine-args with GPU memory config.
#   Returns ONLY the bare JSON value (no --override-engine-args flag, no quotes).
#
#   Separate function because TRT-LLM requires JSON merging for --override-engine-args
#   (unlike vLLM/SGLang which use direct CLI flags).
#
#   Environment variables:
#     _PROFILE_OVERRIDE_TRTLLM_MAX_TOTAL_TOKENS        → {"kv_cache_config": {"max_tokens": N}}
#     _PROFILE_OVERRIDE_TRTLLM_MAX_GPU_TOTAL_BYTES → {"kv_cache_config": {"max_gpu_total_bytes": N}}
#
#   If --merge-with-json is provided, merges GPU config with the existing JSON.
#
# Usage:
#   # TensorRT-LLM: simple case (no existing overrides)
#   JSON=$(build_trtllm_override_args_with_mem)
#   python -m dynamo.trtllm --model-path "$MODEL" ${JSON:+--override-engine-args "$JSON"} &
#
#   # TensorRT-LLM: merge with existing JSON
#   EXISTING='{"return_perf_metrics": true}'
#   JSON=$(build_trtllm_override_args_with_mem --merge-with-json "$EXISTING")
#   python -m dynamo.trtllm --model-path "$MODEL" --override-engine-args "$JSON" &
# ---------------------------------------------------------------------------
build_trtllm_override_args_with_mem() {
    local merge_json=""
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --merge-with-json)
                merge_json="$2"
                shift 2
                ;;
            *) echo "build_trtllm_override_args_with_mem: unknown option '$1'" >&2; return 1 ;;
        esac
    done

    local memory_key="" memory_limit=""
    if [[ -n "${_PROFILE_OVERRIDE_TRTLLM_MAX_TOTAL_TOKENS:-}" ]]; then
        memory_key=max_tokens
        memory_limit="$_PROFILE_OVERRIDE_TRTLLM_MAX_TOTAL_TOKENS"
    elif [[ -n "${_PROFILE_OVERRIDE_TRTLLM_MAX_GPU_TOTAL_BYTES:-}" ]]; then
        memory_key=max_gpu_total_bytes
        memory_limit="$_PROFILE_OVERRIDE_TRTLLM_MAX_GPU_TOTAL_BYTES"
    fi

    if [[ -n "$memory_key" ]]; then
        python3 - "$merge_json" "$memory_key" "$memory_limit" <<'PYTHON'
import json
import sys

existing_json, memory_key, memory_limit = sys.argv[1:]
config = {"kv_cache_config": {}}
config.update(json.loads(existing_json or "{}"))
config["kv_cache_config"][memory_key] = int(memory_limit)
print(json.dumps(config))
PYTHON
    elif [[ -n "$merge_json" ]]; then
        # No GPU override, return existing JSON as-is
        echo "$merge_json"
    fi

    # No output if both are empty (engine uses default)
}


# ---------------------------------------------------------------------------
# Self-test: bash gpu_utils.sh --self-test
# ---------------------------------------------------------------------------
_gpu_utils_self_test() {
    local pass=0 fail=0
    _assert() {
        local label="$1" expected="$2" actual="$3"
        if [[ "$expected" == "$actual" ]]; then
            ((pass++))
            echo "  PASS  $label"
        else
            ((fail++))
            echo "  FAIL  $label  (expected='$expected'  actual='$actual')"
        fi
    }

    local result

    # --- build_vllm_gpu_mem_args (direct) ---

    echo "=== vLLM: kv bytes override ==="
    result=$(_PROFILE_OVERRIDE_VLLM_KV_CACHE_BYTES=942054000 \
        build_vllm_gpu_mem_args)
    _assert "kv bytes" "--kv-cache-memory-bytes 942054000 --gpu-memory-utilization 0.01" "$result"

    echo ""
    echo "=== vLLM: no override = empty ==="
    result=$(build_vllm_gpu_mem_args)
    _assert "empty (engine default)" "" "$result"

    echo ""
    echo "=== vLLM: sglang token env ignored ==="
    result=$(_PROFILE_OVERRIDE_SGLANG_MAX_TOTAL_TOKENS=23824 \
        build_vllm_gpu_mem_args)
    _assert "vllm ignores token cap" "" "$result"

    # --- build_sglang_gpu_mem_args (direct) ---

    echo ""
    echo "=== sglang: token cap env ==="
    result=$(_PROFILE_OVERRIDE_SGLANG_MAX_TOTAL_TOKENS=1024 \
        build_sglang_gpu_mem_args)
    _assert "token and Mamba caps" "--max-total-tokens 1024 --mem-fraction-static 0.9 --max-mamba-cache-size 64" "$result"

    echo ""
    echo "=== sglang: no override = empty ==="
    result=$(build_sglang_gpu_mem_args)
    _assert "empty (engine default)" "" "$result"

    echo ""
    echo "=== sglang: vllm kv bytes env ignored ==="
    result=$(_PROFILE_OVERRIDE_VLLM_KV_CACHE_BYTES=942054000 \
        build_sglang_gpu_mem_args)
    _assert "sglang ignores kv bytes" "" "$result"


    # --- build_trtllm_override_args_with_mem ---

    echo ""
    echo "=== trtllm: token cap env ==="
    result=$(_PROFILE_OVERRIDE_TRTLLM_MAX_TOTAL_TOKENS=4096 \
        build_trtllm_override_args_with_mem)
    _assert "trtllm token cap" '{"kv_cache_config": {"max_tokens": 4096}}' "$result"

    echo ""
    echo "=== trtllm: byte cap env ==="
    result=$(_PROFILE_OVERRIDE_TRTLLM_MAX_GPU_TOTAL_BYTES=1073741824 \
        build_trtllm_override_args_with_mem)
    _assert "trtllm byte cap" '{"kv_cache_config": {"max_gpu_total_bytes": 1073741824}}' "$result"

    echo ""
    echo "=== trtllm: no override = empty ==="
    result=$(build_trtllm_override_args_with_mem)
    _assert "empty (engine default)" "" "$result"

    echo ""
    echo "=== trtllm: token cap takes precedence over byte cap ==="
    result=$(_PROFILE_OVERRIDE_TRTLLM_MAX_TOTAL_TOKENS=2048 _PROFILE_OVERRIDE_TRTLLM_MAX_GPU_TOTAL_BYTES=999999 \
        build_trtllm_override_args_with_mem)
    _assert "trtllm token precedence" '{"kv_cache_config": {"max_tokens": 2048}}' "$result"

    echo ""
    echo "=== trtllm: merge with existing JSON ==="
    result=$(_PROFILE_OVERRIDE_TRTLLM_MAX_TOTAL_TOKENS=2048 \
        build_trtllm_override_args_with_mem --merge-with-json '{"return_perf_metrics": true, "otlp_traces_endpoint": "http://localhost:4317"}')
    _assert "trtllm merged" '{"kv_cache_config": {"max_tokens": 2048}, "return_perf_metrics": true, "otlp_traces_endpoint": "http://localhost:4317"}' "$result"

    echo ""
    echo "=== trtllm: merge with empty JSON object ==="
    result=$(_PROFILE_OVERRIDE_TRTLLM_MAX_TOTAL_TOKENS=2048 \
        build_trtllm_override_args_with_mem --merge-with-json '{}')
    _assert "trtllm merge empty obj" '{"kv_cache_config": {"max_tokens": 2048}}' "$result"

    echo ""
    echo "=== trtllm: no GPU override, but pass through existing JSON ==="
    result=$(build_trtllm_override_args_with_mem --merge-with-json '{"return_perf_metrics": true}')
    _assert "trtllm passthrough" '{"return_perf_metrics": true}' "$result"

    # Regression: nested event settings must not discard profiling memory limits.
    echo ""
    echo "=== trtllm: merge token cap with KV events ==="
    result=$(_PROFILE_OVERRIDE_TRTLLM_MAX_TOTAL_TOKENS=2048 \
        build_trtllm_override_args_with_mem --merge-with-json '{"kv_cache_config": {"max_tokens": 4096, "enable_block_reuse": true, "kv_events_config": {"enable_kv_cache_events": true, "endpoint": "tcp://127.0.0.1:5557"}}, "guided_decoding_backend": "xgrammar"}')
    _assert "trtllm nested token merge" '{"kv_cache_config": {"max_tokens": 2048, "enable_block_reuse": true, "kv_events_config": {"enable_kv_cache_events": true, "endpoint": "tcp://127.0.0.1:5557"}}, "guided_decoding_backend": "xgrammar"}' "$result"

    echo ""
    echo "=== trtllm: merge byte cap with KV events ==="
    result=$(_PROFILE_OVERRIDE_TRTLLM_MAX_GPU_TOTAL_BYTES=2048 \
        build_trtllm_override_args_with_mem --merge-with-json '{"kv_cache_config": {"max_gpu_total_bytes": 4096, "enable_block_reuse": true, "kv_events_config": {"enable_kv_cache_events": true, "endpoint": "tcp://127.0.0.1:5557"}}, "guided_decoding_backend": "xgrammar"}')
    _assert "trtllm nested byte merge" '{"kv_cache_config": {"max_gpu_total_bytes": 2048, "enable_block_reuse": true, "kv_events_config": {"enable_kv_cache_events": true, "endpoint": "tcp://127.0.0.1:5557"}}, "guided_decoding_backend": "xgrammar"}' "$result"

    echo ""
    echo "=========================================="
    echo "Results: $pass passed, $fail failed"
    echo "=========================================="
    [[ "$fail" -eq 0 ]]
}

# Self-test: source this file then call _gpu_utils_self_test
if [[ "${BASH_SOURCE[0]}" == "$0" && "${1:-}" == "--self-test" ]]; then
    _gpu_utils_self_test
    exit $?
fi
