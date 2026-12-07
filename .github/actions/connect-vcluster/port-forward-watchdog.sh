#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

interval=${VCLUSTER_WATCHDOG_INTERVAL:-3}
probe_timeout=${VCLUSTER_WATCHDOG_PROBE_TIMEOUT:-10}
failure_threshold=${VCLUSTER_WATCHDOG_FAILURE_THRESHOLD:-3}
stop_timeout=${VCLUSTER_WATCHDOG_STOP_TIMEOUT:-10}

log() {
    printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"
}

# kill -0 also succeeds for a zombie. The port-forward started by connect-vcluster
# is not a child of this script, so after it exits it can stay a zombie until
# its new parent reaps it. Linux reports the state in /proc even without ps.
running() {
    local state
    [[ $1 =~ ^[1-9][0-9]*$ ]] && kill -0 "$1" 2>/dev/null || return 1
    if [[ -d /proc/self ]]; then
        { read -r state <"/proc/$1/stat"; } 2>/dev/null || return 1
        state=${state##*) }
    else
        state=$(ps -o stat= -p "$1" 2>/dev/null)
    fi
    [[ ${state} != Z* ]]
}

probe() {
    # Any HTTP response establishes that the tunnel still carries traffic.
    probe_status=0
    probe_result=$(curl -sSk --max-time "${probe_timeout}" -o /dev/null \
        -w 'http_code=%{http_code}' https://127.0.0.1:8443/healthz 2>&1) || probe_status=$?
    return "${probe_status}"
}

log_diagnostics() {
    log "Preparing to restart vCluster API port-forward: $1"
    log "Last probe: curl_exit=${probe_status:-not-run} ${probe_result}"
    if [[ -f ${pf_log} ]]; then
        log "Port-forward log tail:"
        tail -n 30 "${pf_log}"
    fi
    log "Host vCluster pods:"
    kubectl get pods -n "${namespace}" -l "app=vcluster,release=${vcluster_name}" \
        --request-timeout=3s \
        -o 'jsonpath={range .items[*]}pod={.metadata.name} uid={.metadata.uid}{range .status.containerStatuses[*]} {.name}_restarts={.restartCount}{end}{"\n"}{end}' || true
}

wait_for_exit() {
    local remaining=$2
    while running "$1"; do
        if ((remaining-- <= 0)); then
            return 1
        fi
        sleep 1
    done
}

# The kernel closes the listener on 127.0.0.1:8443 when the process exits, so
# a replacement can bind the port once this returns.
stop_port_forward() {
    kill "$1" 2>/dev/null
    wait_for_exit "$1" "${stop_timeout}" && return
    log "Port-forward pid $1 still running ${stop_timeout}s after SIGTERM; sending SIGKILL"
    kill -KILL "$1" 2>/dev/null
    wait_for_exit "$1" "${stop_timeout}" ||
        log "Port-forward pid $1 still running ${stop_timeout}s after SIGKILL; starting a replacement anyway"
}

start_port_forward() {
    log "Watchdog restarting vCluster API port-forward: $1"
    kubectl port-forward -n "${namespace}" "svc/${vcluster_name}" 8443:443 >>"${pf_log}" 2>&1 &
    echo "$!" >"${pid_file}"
    log "Started vCluster API port-forward pid $!"
}

main() {
    if (($# != 4)); then
        echo "usage: $0 <pid-file> <port-forward-log> <namespace> <vcluster-name>" >&2
        exit 2
    fi
    pid_file=$1
    pf_log=$2
    namespace=$3
    vcluster_name=$4
    log "Watchdog started: probing every ${interval}s with a ${probe_timeout}s timeout; restarting the" \
        "port-forward when it exits or after ${failure_threshold} consecutive failed probes"

    local pid reason watched_pid="" failures=0 probe_status="" probe_result=""
    while true; do
        pid=$(cat "${pid_file}" 2>/dev/null)
        [[ ${pid} =~ ^[1-9][0-9]*$ ]] || pid=""
        # Count failures per process, so that a new port-forward starts afresh.
        if [[ ${pid} != "${watched_pid}" ]]; then
            watched_pid=${pid}
            failures=0
            probe_status=""
            probe_result=""
        fi
        if [[ -n ${pid} ]] && ! running "${pid}"; then
            reason="pid ${pid} exited"
            log_diagnostics "${reason}"
            start_port_forward "${reason}"
        elif probe; then
            if ((failures > 0)); then
                log "Probe succeeded after ${failures} consecutive failed probe(s)"
                failures=0
            fi
        elif [[ -n ${pid} ]] && ! running "${pid}"; then
            reason="pid ${pid} exited"
            log_diagnostics "${reason}"
            start_port_forward "${reason}"
        else
            failures=$((failures + 1))
            local pid_state="no recorded port-forward PID"
            if [[ -n ${pid} ]]; then
                pid_state="pid ${pid} running"
            fi
            log "Probe failed (${failures}/${failure_threshold}) with ${pid_state}: ${probe_result}"
            if ((failures >= failure_threshold)); then
                reason="${failures} consecutive failed probes with ${pid_state}"
                log_diagnostics "${reason}"
                if running "${pid}"; then
                    stop_port_forward "${pid}"
                fi
                start_port_forward "${reason}"
            fi
        fi
        sleep "${interval}"
    done
}

# Bash reads a script while running it. Calling main last makes it parse the
# whole file first, so the endless loop does not depend on the file afterwards.
main "$@"
