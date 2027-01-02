#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Retry an image build only when the buildx client loses its BuildKit connection.
# Usage: build-with-retry.sh <log_file> <build command...>
# <log_file> keeps only the last attempt, for the metrics parser. The job log keeps all attempts.
set -uo pipefail

log=$1
shift
max_attempts=3

for ((attempt = 1; attempt <= max_attempts; attempt++)); do
    status=0
    "$@" 2>&1 | tee "$log" || status=$?
    if [ "$status" -eq 0 ]; then
        exit 0
    fi

    # Inspect the terminal build error, not earlier warnings or build step output.
    error=$(grep '^ERROR:' "$log" | tail -n 1 || true)
    if printf '%s\n' "$error" | grep -Eiq \
        '(process .*did not complete successfully|401 Unauthorized|403 Forbidden|denied:|manifest unknown)'; then
        exit "$status"
    fi
    if [ "$attempt" -eq "$max_attempts" ] || ! printf '%s\n' "$error" | grep -Eiq \
        '(Unavailable.*error reading from server: (unexpected )?EOF|connection reset by peer|transport is closing|unexpected status.*(502 Bad Gateway|503 Service Unavailable|504 Gateway Timeout))'; then
        exit "$status"
    fi
    delay=10
    [ "$attempt" -eq 2 ] && delay=30
    echo "::warning::Image build attempt ${attempt}/${max_attempts} failed with a transient BuildKit transport error; retrying in ${delay}s"
    sleep "$delay"
    # The next build boots the builder again; inspect it first so the log shows its state.
    docker buildx inspect --bootstrap || echo "::warning::docker buildx inspect --bootstrap failed; retrying the build anyway"
done
