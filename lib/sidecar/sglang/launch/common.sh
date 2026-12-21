#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Shared helpers for the SGLang sidecar launch scripts.

# Both ranges are inclusive.
sglang_listener_ranges_overlap() {
    (( $1 <= $4 && $3 <= $2 ))
}

# Usage: sglang_check_listener_ports <http-port> <grpc-port> <listeners> [http-name grpc-name]
sglang_check_listener_ports() {
    if [[ ! $1 =~ ^[0-9]+$ || ! $2 =~ ^[0-9]+$ || ! $3 =~ ^[0-9]+$ ]]; then
        echo "sglang_check_listener_ports: expected decimal numbers, got '$1' '$2' '$3'" >&2
        return 1
    fi
    local http=$((10#$1)) grpc=$((10#$2)) listeners=$((10#$3))
    local http_name=${4:-SGLANG_HTTP_PORT} grpc_name=${5:-SGLANG_GRPC_PORT}
    local http_end=$((http + listeners - 1)) grpc_end=$((grpc + listeners - 1))
    if (( listeners < 1 || listeners > 65535 )); then
        echo "SGLang listener count $3 must be between 1 and 65535" >&2
        return 1
    fi
    if (( http < 1 || http > 65535 || http_end > 65535 )); then
        echo "SGLang listener range $http_name [$http-$http_end] is outside ports 1-65535" >&2
        return 1
    fi
    if (( grpc < 1 || grpc > 65535 || grpc_end > 65535 )); then
        echo "SGLang listener range $grpc_name [$grpc-$grpc_end] is outside ports 1-65535" >&2
        return 1
    fi
    if sglang_listener_ranges_overlap "$http" "$http_end" "$grpc" "$grpc_end"; then
        echo "SGLang listener conflict: $http_name [$http-$http_end] and $grpc_name [$grpc-$grpc_end] overlap. Their base ports must be at least $listeners apart" >&2
        return 1
    fi
}

# Workers launched on the same host share a loopback address. Check their
# resolved port variables after applying any indexed managed-port overrides.
# Usage: sglang_check_worker_ports <listeners> SGLANG_PREFILL SGLANG_DECODE
sglang_check_worker_ports() {
    local listeners=$1
    shift
    local worker http grpc port other start end other_start other_end
    local -a checked=()
    for worker in "$@"; do
        http="${worker}_HTTP_PORT"
        grpc="${worker}_GRPC_PORT"
        sglang_check_listener_ports "${!http}" "${!grpc}" "$listeners" "$http" "$grpc" || return 1
        for port in "$http" "$grpc"; do
            start=$((10#${!port}))
            end=$((start + 10#$listeners - 1))
            for other in "${checked[@]}"; do
                other_start=$((10#${!other}))
                other_end=$((other_start + 10#$listeners - 1))
                if sglang_listener_ranges_overlap "$start" "$end" "$other_start" "$other_end"; then
                    echo "SGLang listener conflict: $other [$other_start-$other_end] overlaps $port [$start-$end]" >&2
                    return 1
                fi
            done
        done
        checked+=("$http" "$grpc")
    done
}

# Usage: sglang_listener_count [SGLang options...]
# Prints how many Rust listeners one single-node SGLang server runs: its
# --attn-dp-size with attention DP, else its --dp-size replicas.
sglang_listener_count() {
    local dp=1 attn_dp=1 previous='' arg
    for arg in "$@"; do
        case $previous in
            --dp-size|--data-parallel-size) dp=$arg ;;
            --attn-dp-size|--attention-data-parallel-size) attn_dp=$arg ;;
        esac
        case $arg in
            --dp-size=*|--data-parallel-size=*) dp=${arg#*=} ;;
            --attn-dp-size=*|--attention-data-parallel-size=*) attn_dp=${arg#*=} ;;
        esac
        previous=$arg
    done
    if [[ $attn_dp != 1 ]]; then echo "$attn_dp"; else echo "$dp"; fi
}
