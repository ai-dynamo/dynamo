#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Shared helpers for the SGLang sidecar launch scripts.

SGLANG_LAUNCH_DIR="$(dirname "${BASH_SOURCE[0]}")"

# Compare fixed TCP listeners owned by a single local launch. Each triple is
# a diagnostic label, base port, and number of consecutive local listeners.
sglang_check_port_ranges() {
    local name port count start end max_port i ranges=0
    local -a names=() starts=() ends=()
    while (($#)); do
        name=$1 port=$2 count=$3
        shift 3
        max_port=65535
        if [[ $name == DYN_SYSTEM_PORT* ]]; then
            max_port=32767
            # A negative system port disables the server; zero is ephemeral.
            if [[ $port =~ ^(-[0-9]+|[+]?0+)$ ]]; then
                continue
            fi
            port=${port#+}
        fi
        if [[ ! $port =~ ^0*([0-9]{1,5})$ ]]; then
            echo "Invalid SGLang listener range for $name: port '$port', count '$count'" >&2
            return 1
        fi
        start=$((10#${BASH_REMATCH[1]}))
        if [[ ! $count =~ ^[1-9][0-9]{0,4}$ ]]; then
            echo "Invalid SGLang listener count for $name: '$count'" >&2
            return 1
        fi
        end=$((start + count - 1))
        if (( start < 1 || end > max_port )); then
            echo "SGLang listener range $name [$start-$end] is outside ports 1-$max_port" >&2
            return 1
        fi
        for ((i=0; i<ranges; i++)); do
            if (( start <= ends[i] && starts[i] <= end )); then
                echo "SGLang listener conflict: ${names[i]} [${starts[i]}-${ends[i]}] overlaps $name [$start-$end]" >&2
                return 1
            fi
        done
        names+=("$name")
        starts+=("$start")
        ends+=("$end")
        ranges=$((ranges + 1))
    done
}

# Parse engine arguments with the engine's Python environment, before starting
# any child. Callers pass any default DP arguments ahead of user overrides.
sglang_read_launch_options() {
    local python=$1 default_kv=$2 options
    shift 2
    options=$("$python" "$SGLANG_LAUNCH_DIR/launch_options.py" "$default_kv" "$@") || return
    read -r SGLANG_LISTENERS SGLANG_KV_PORT SGLANG_REPLAY_PORT <<< "$options"
}

# Builds a worker's per-rank publisher range. An explicit native SGLang
# publisher replaces the launcher's default; a connecting socket is omitted.
# A multinode publisher uses global DP ranks, so its first local rank can be >0.
sglang_append_kv_ranges() {
    local label=$1 port=$2 count=$3 offset=${4:-0}
    if [[ $SGLANG_KV_PORT != default ]]; then port=$SGLANG_KV_PORT; fi
    if [[ $port != none ]]; then
        if [[ ! $port =~ ^0*([0-9]{1,5})$ ]]; then
            echo "Invalid SGLang KV event port for $label: '$port'" >&2
            return 1
        fi
        launch_ranges+=("$label" "$((10#${BASH_REMATCH[1]} + offset))" "$count")
    fi
    if [[ $SGLANG_REPLAY_PORT != none ]]; then
        launch_ranges+=("${label%_PORT}_REPLAY_PORT" "$((10#$SGLANG_REPLAY_PORT + offset))" "$count")
    fi
}
