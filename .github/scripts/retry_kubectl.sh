#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Retry idempotent kubectl operations while the vCluster watchdog restores its
# tunnel. Use -f <file>, not stdin, so every attempt receives the same manifest.
retry_kubectl() (
    local error_log attempt status delay
    local transport_error='unexpected EOF|connection refused|connection reset|i/o timeout|TLS handshake timeout|context deadline exceeded|Client\.Timeout'
    error_log=$(mktemp)
    trap 'rm -f "$error_log"' EXIT
    for attempt in 1 2 3 4; do
        if kubectl --request-timeout=30s "$@" 2>"$error_log"; then
            cat "$error_log" >&2
            return 0
        else
            status=$?
        fi
        cat "$error_log" >&2
        if (( attempt == 4 )) || ! grep -Eiq \
            "Unable to connect to the server:.*(EOF|$transport_error)|The connection to the server .* was refused|read: connection reset by peer|[[:alpha:]]+ \"https?://[^\"]+\": .*($transport_error)|^(error: )?context deadline exceeded$" \
            "$error_log"; then
            return "$status"
        fi
        # Allow the watchdog's probe and replacement startup grace to finish.
        delay=$((attempt * 5))
        echo "vCluster connection lost; retrying in ${delay}s ($attempt/3)" >&2
        sleep "$delay"
    done
)
