#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Print the state of the vCluster API port-forward and of its watchdog: the
# pid from each pid file, the process state, and the end of each log.
#
# Usage: show_vcluster_port_forward_state.sh <workspace>
set -uo pipefail

workspace="$1"
lines=100

for name in port-forward port-forward-watchdog; do
    pid_file="${workspace}/.vcluster-${name}.pid"
    log_file="${workspace}/.vcluster-${name}.log"
    # kubectl prints "Handling connection" for every request; leave those out.
    echo "::group::vCluster ${name}: pid, process state and last ${lines} log lines without 'Handling connection'"
    pid=$(head -c 32 "${pid_file}" 2>/dev/null) || pid=""
    if ! [[ "${pid}" =~ ^[1-9][0-9]*$ ]]; then
        echo "No pid in ${pid_file}"
    elif ! ps -o pid=,ppid=,stat=,etime=,args= -p "${pid}"; then
        echo "Process ${pid} is not running"
    fi
    if [ -f "${log_file}" ]; then
        grep -v '^Handling connection for ' "${log_file}" | tail -n "${lines}"
    else
        echo "No log at ${log_file}"
    fi
    echo "::endgroup::"
done
