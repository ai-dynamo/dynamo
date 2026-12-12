#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -u

pf_pid_file="$1"
pf_log="$2"
namespace="$3"
vcluster_name="$4"
failure_limit=3
startup_grace=10

pid_is_alive() {
    local state
    [[ "$1" =~ ^[1-9][0-9]*$ ]] && kill -0 "$1" 2>/dev/null &&
        state=$(ps -p "$1" -o stat=) && [[ -n "$state" && "$state" != Z* ]]
}

sample_host_api() {
    local started_at start_ms status=0
    started_at=$(date -u +%FT%TZ)
    start_ms=$(date +%s%3N)
    timeout --kill-after=1s 4s kubectl --request-timeout=3s get --raw=/version >/dev/null 2>&1 || status=$?
    printf '[%s] Host API sample: exit=%s total_ms=%s\n' "$started_at" "$status" "$(( $(date +%s%3N) - start_ms ))"
}

restart_forward() {
    local pid="$1" reason="$2" attempt
    failures=0
    printf '[%s] Watchdog restarting vCluster API port-forward: pid=%s reason=%s\n' \
        "$(date -u +%FT%TZ)" "${pid:-unknown}" "$reason"
    if pid_is_alive "$pid"; then
        kill "$pid" 2>/dev/null || true
        for attempt in {1..10}; do
            pid_is_alive "$pid" || break
            sleep 0.1
        done
        if pid_is_alive "$pid"; then
            kill -KILL "$pid" 2>/dev/null || true
        fi
    fi
    kubectl port-forward -n "$namespace" "svc/$vcluster_name" 8443:443 >> "$pf_log" 2>&1 &
    echo "$!" > "$pf_pid_file"
    startup_deadline=$((SECONDS + startup_grace))
}

failures=0
startup_deadline=0
previous_pid=""
while true; do
    pf_pid=""
    if [[ -f "$pf_pid_file" ]]; then
        read -r pf_pid < "$pf_pid_file" || true
    fi
    if [[ "$pf_pid" != "$previous_pid" ]]; then
        failures=0
        previous_pid="$pf_pid"
    fi

    if [[ -n "$pf_pid" ]] && ! pid_is_alive "$pf_pid"; then
        sample_host_api &
        restart_forward "$pf_pid" "process exited"
    else
        probe_started_at=$(date -u +%FT%TZ)
        probe_status=0
        probe_timeout=2
        if (( startup_deadline > 0 && startup_deadline - SECONDS < probe_timeout )); then
            probe_timeout=1
        fi
        probe=$(curl -sk --noproxy 127.0.0.1 --connect-timeout 1 --max-time "$probe_timeout" -o /dev/null \
            -w 'http=%{http_code} connect_s=%{time_connect} tls_s=%{time_appconnect} first_byte_s=%{time_starttransfer} total_s=%{time_total}' \
            https://127.0.0.1:8443/healthz) || probe_status=$?
        if (( probe_status == 0 )); then
            failures=0
            startup_deadline=0
        elif (( startup_deadline > 0 )); then
            if (( SECONDS >= startup_deadline )); then
                restart_forward "$pf_pid" "replacement did not become reachable within startup grace"
            fi
        else
            failures=$((failures + 1))
            liveness=unknown
            if [[ -n "$pf_pid" ]]; then
                if pid_is_alive "$pf_pid"; then liveness=alive; else liveness=dead; fi
            fi
            printf '[%s] vCluster probe failed: exit=%s %s pid=%s liveness=%s failures=%s/%s\n' \
                "$probe_started_at" "$probe_status" "$probe" "${pf_pid:-unknown}" "$liveness" "$failures" "$failure_limit"
            if (( failures == 1 )); then
                sample_host_api &
            fi
            if [[ "$liveness" == dead ]]; then
                restart_forward "$pf_pid" "process exited during probe"
            elif (( probe_status == 7 )); then
                restart_forward "$pf_pid" "loopback listener unreachable"
            elif (( failures >= failure_limit )); then
                restart_forward "$pf_pid" "consecutive probe failures"
            fi
        fi
    fi
    if (( startup_deadline > 0 || failures > 0 )); then
        sleep 1 || break
    else
        sleep 3 || break
    fi
done
