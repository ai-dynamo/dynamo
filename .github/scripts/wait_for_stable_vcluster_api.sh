#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Wait until the vCluster API answers /readyz several times in a row through
# its port-forward. A failed read starts the count again; the watchdog restarts
# the port-forward meanwhile.
#
# Usage: wait_for_stable_vcluster_api.sh <kubeconfig> [reads] [interval_s] [deadline_s]
set -euo pipefail

kubeconfig="$1"
required="${2:-6}"
interval="${3:-5}"
deadline_seconds="${4:-180}"
# Also bound the number of reads, so the loop ends even if the clock stalls.
max_reads=$(( deadline_seconds / interval + required ))
started=${SECONDS}
deadline=$(( started + deadline_seconds ))
streak=0
reads=0
failures=0
err_file=$(mktemp "${TMPDIR:-/tmp}/vcluster-readyz.XXXXXX")
trap 'rm -f "${err_file}"' EXIT

echo "Waiting for ${required} consecutive /readyz reads, ${interval}s apart, within ${deadline_seconds}s"
while (( reads < max_reads )); do
    reads=$(( reads + 1 ))
    if kubectl --kubeconfig="${kubeconfig}" --request-timeout=10s get --raw /readyz \
        >/dev/null 2>"${err_file}"; then
        streak=$(( streak + 1 ))
        echo "/readyz read ${reads} succeeded (${streak}/${required} in a row)"
        if (( streak >= required )); then
            echo "vCluster API stable after $(( SECONDS - started ))s: ${reads} reads, ${failures} failed"
            exit 0
        fi
    else
        failures=$(( failures + 1 ))
        echo "/readyz read ${reads} failed after ${streak} in a row:"
        cat "${err_file}"
        streak=0
    fi
    if (( reads >= max_reads || SECONDS + interval > deadline )); then
        break
    fi
    if (( streak == 0 )); then
        # One line per retry, so CI logs can count them.
        echo "::warning title=ci-retry::vCluster API /readyz read failed; counting again from 0 in ${interval}s"
    fi
    sleep "${interval}"
done
echo "::error::vCluster API was not stable within ${deadline_seconds}s: ${reads} reads, ${failures} failed, $(( SECONDS - started ))s"
exit 1
