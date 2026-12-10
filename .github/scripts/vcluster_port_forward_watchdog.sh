#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Keep a kubectl port-forward from 127.0.0.1:8443 to the vCluster API running
# for the rest of the job. connect-vcluster starts it in the background.
#
# Usage: vcluster_port_forward_watchdog.sh <pid file> <port-forward log> <namespace> <vCluster name>
#
# It writes the pid of the current port-forward to <pid file>, appends the
# port-forward output to <port-forward log>, and prints its own actions.
#
# Timing, counted in waits of 1 s:
# - A port-forward that exits is replaced within 1 s. One that exits within
#   10 s of its start without printing "Forwarding from" is replaced after
#   5 s, so that a failing start does not repeat every second.
# - A port-forward that printed "Forwarding from" and exits within 10 s of its
#   start is a quick exit. The first in a row is replaced within 1 s; before
#   each further one in a row is replaced, the watchdog waits 1, 2, 4 and then
#   8 s, and logs the wait. A port-forward that runs 10 s or longer, or that
#   the watchdog replaces, ends the row.
# - A new port-forward has 30 s to print "Forwarding from". Until it does,
#   probes do not run; if it does not, it is replaced.
# - A port-forward that listens is replaced after 3 probes in a row fail. A
#   probe waits up to 5 s. Probes run every 5 s while they pass and 1 s after
#   a failed one, so a hang is found within 5 + 5 + 1 + 5 + 1 + 5 = 22 s.
# - A port-forward that is replaced gets SIGTERM, and SIGKILL after 5 s. The
#   next one starts once nothing listens on the local port, or after 5 more
#   checks 1 s apart.
set -uo pipefail

pid_file="$1"
log_file="$2"
namespace="$3"
vcluster_name="$4"

readonly local_port=8443
readonly start_grace=30 probe_every=5 probe_timeout=5 failed_probes_limit=3
readonly stop_grace=5 port_wait=5 quick_exit=10 quick_exit_wait=5 backoff_limit=8
pf_args=(port-forward -n "${namespace}" "svc/${vcluster_name}" "${local_port}:443")

now=0           # waits of 1 s so far
pf_pid=""
pf_child=false  # start_pf started pf_pid
pf_started=0    # value of now when the current port-forward started
listening=false # it printed "Forwarding from"
log_offset=0    # size of the log before its output
failures=0      # failed probes in a row
next_probe=0
quick_exits=0   # quick exits in a row after "Forwarding from"

say() {
    printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"
}

tick() {
    sleep 1
    now=$(( now + 1 ))
}

# Succeed while the port-forward runs. kill -0 also succeeds on a process
# that exited and was not reaped yet, so check its state where ps can.
pf_running() {
    local state
    [ -n "${pf_pid}" ] && kill -0 "${pf_pid}" 2>/dev/null || return 1
    state=$(ps -o stat= -p "${pf_pid}" 2>/dev/null) || return 0
    [[ "${state}" != Z* ]]
}

# Print the arguments of process $1, joined by spaces.
command_line() {
    local line
    if [ -r /proc/self/cmdline ]; then
        line=$(tr '\0' ' ' 2>/dev/null < "/proc/$1/cmdline") || return 1
    else
        line=$(ps -ww -o args= -p "$1" 2>/dev/null) || return 1
    fi
    printf '%s\n' "${line% }"
}

# Succeed when pf_pid runs with the arguments that start_pf gives kubectl: a
# stale pid file can name a pid that another process has now. The program
# name is not checked, because a kubectl wrapper can exec another binary.
# Until its exec, a port-forward that start_pf started shows this script's
# command line, which then also counts. pf_running does not check this,
# because a new port-forward shows no command line during its exec.
pf_is_ours() {
    local line
    line=$(command_line "${pf_pid}") || return 1
    [[ "${line}" == *" ${pf_args[*]}" ]] && return 0
    [[ "${pf_child}" == true && -n "${line}" && "${line}" == "$(command_line "$$")" ]] \
        && return 0
    say "pid ${pf_pid} is not a kubectl port-forward to the vCluster; leaving it alone"
    return 1
}

# Succeed when nothing listens on the local port: curl exits with 7 when the
# connection is refused.
port_free() {
    local status=0
    curl -s -o /dev/null --connect-timeout 1 --max-time 2 "https://127.0.0.1:${local_port}/" || status=$?
    (( status == 7 ))
}

# Any HTTP answer counts: it came through the tunnel.
probe() {
    curl -sk -o /dev/null --connect-timeout "${probe_timeout}" --max-time "${probe_timeout}" \
        "https://127.0.0.1:${local_port}/healthz"
}

printed_forwarding() {
    grep -q 'Forwarding from' < <(tail -c "+$(( log_offset + 1 ))" "${log_file}" 2>/dev/null)
}

stop_pf() {
    local waited
    pf_running && pf_is_ours || return 0
    kill -TERM "${pf_pid}" 2>/dev/null
    for (( waited = 0; waited < stop_grace; waited++ )); do
        tick
        pf_running || return 0
    done
    pf_is_ours || return 0
    say "port-forward pid ${pf_pid} still runs ${stop_grace}s after SIGTERM; sending SIGKILL"
    kill -KILL "${pf_pid}" 2>/dev/null
    for (( waited = 0; waited < stop_grace; waited++ )); do
        tick
        pf_running || return 0
    done
    say "port-forward pid ${pf_pid} still runs after SIGKILL"
}

start_pf() {
    local waited=0
    until port_free; do
        if (( waited >= port_wait )); then
            say "local port ${local_port} is still in use after ${port_wait}s; starting the port-forward anyway"
            break
        fi
        tick
        waited=$(( waited + 1 ))
    done
    printf '\n[%s] Watchdog starting vCluster API port-forward\n' "$(date -u +%FT%TZ)" >> "${log_file}"
    log_offset=$(wc -c < "${log_file}")
    kubectl "${pf_args[@]}" >> "${log_file}" 2>&1 &
    pf_pid=$!
    pf_child=true
    echo "${pf_pid}" > "${pid_file}"
    pf_started=${now}
    listening=false
    failures=0
    next_probe=0
    say "started port-forward pid ${pf_pid}"
}

replace_pf() {
    say "$1; replacing port-forward pid ${pf_pid}"
    quick_exits=0
    stop_pf
    start_pf
}

pf_pid=$(head -c 32 "${pid_file}" 2>/dev/null) || pf_pid=""
[[ "${pf_pid}" =~ ^[1-9][0-9]*$ ]] || pf_pid=""
if pf_running && pf_is_ours; then
    say "watching running port-forward pid ${pf_pid}"
    listening=true
    pf_started=$(( now - quick_exit ))
else
    start_pf
fi

wait_ticks() {
    local waited
    for (( waited = 0; waited < $1; waited++ )); do
        tick
    done
}

while true; do
    if ! pf_running; then
        ran=$(( now - pf_started ))
        if (( ran >= quick_exit )); then
            quick_exits=0
            say "port-forward pid ${pf_pid} exited; starting a new one"
        elif ! printed_forwarding; then
            say "port-forward pid ${pf_pid} exited ${ran}s after it started; starting a new one in ${quick_exit_wait}s"
            wait_ticks "${quick_exit_wait}"
        else
            quick_exits=$(( quick_exits + 1 ))
            if (( quick_exits == 1 )); then
                say "port-forward pid ${pf_pid} exited ${ran}s after it started; starting a new one"
            else
                backoff=1
                for (( i = 2; i < quick_exits && backoff < backoff_limit; i++ )); do
                    backoff=$(( backoff * 2 ))
                done
                say "port-forward pid ${pf_pid} exited ${ran}s after it started, ${quick_exits} quick exits in a row; backing off ${backoff}s before starting a new one"
                wait_ticks "${backoff}"
            fi
        fi
        start_pf
    fi
    tick
    if [ "${listening}" != true ]; then
        if printed_forwarding; then
            listening=true
            next_probe=${now}
        elif (( now - pf_started >= start_grace )); then
            replace_pf "port-forward pid ${pf_pid} did not print 'Forwarding from' within ${start_grace}s"
            continue
        else
            continue
        fi
    fi
    if (( now < next_probe )); then
        continue
    fi
    if probe; then
        failures=0
        next_probe=$(( now + probe_every ))
        continue
    fi
    failures=$(( failures + 1 ))
    say "port-forward pid ${pf_pid} failed probe ${failures}/${failed_probes_limit}"
    if (( failures < failed_probes_limit )); then
        next_probe=$(( now + 1 ))
        continue
    fi
    replace_pf "${failures} probes in a row failed"
done
