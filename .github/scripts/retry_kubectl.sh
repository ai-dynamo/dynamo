#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Retry kubectl and helm calls that fail in transport while the port-forward
# watchdog (vcluster_port_forward_watchdog.sh) restores the vCluster tunnel.

# Waits between six attempts, in seconds: 80 s in all.
# The watchdog replaces a port-forward that hangs within 22 s: up to 5 s until
# its next probe, then 3 failed probes of up to 5 s, 1 s apart. Stopping the
# old one takes up to 5 s after SIGTERM (5 s more when it needs SIGKILL), and
# a new one answers within about 9 s in CI, so a restart takes about 36 s. The
# waits outlast two such restarts.
CI_RETRY_DELAYS=(5 10 15 20 30)

# No retry starts later than this many seconds after the call started.
# A call therefore ends within this window plus one attempt's limit and its
# 5 s to SIGKILL: retry_kubectl within kubectl's --timeout (0 when absent)
# plus 295 s, and retry_helm within helm's --timeout (5m when absent) plus
# 325 s.
CI_RETRY_WINDOW_SECONDS=200
# timeout sends SIGKILL this many seconds after SIGTERM.
CI_RETRY_KILL_SECONDS=5
# A kubectl attempt may run this many seconds longer than kubectl's own
# --timeout: three times its 30 s request timeout.
CI_RETRY_KUBECTL_SECONDS=90
# A helm attempt may run this many seconds longer than helm's own --timeout.
CI_RETRY_HELM_EXTRA_SECONDS=120

# Log lines of client libraries (klog, helm --debug, logrus); the retry
# decision skips them.
CI_RETRY_LOG_LINE='^[IWEF][0-9]{4} [0-9:.]+ |^[[:alnum:]_.-]+\.go:[0-9]+: |^time="'

# Lines in which the API server or an admission webhook answered the request.
# helm prints server answers without kubectl's "Error from server" prefix.
CI_RETRY_SERVER_ANSWER='Error from server|Internal error occurred|failed calling webhook|conversion webhook|admission webhook|denied the request'

# The server answers that mean "busy, try again". The reason must follow
# "Error from server" directly, so that an answer that only quotes these
# words does not count.
CI_RETRY_SERVER_BUSY='^Error from server \((ServiceUnavailable|Timeout|TooManyRequests)\): |^Error from server: etcdserver: (request timed out|leader changed)'

# An answer that names a webhook is never retried.
CI_RETRY_WEBHOOK='Internal error occurred|failed calling webhook|conversion webhook|admission webhook|denied the request'

# Transport failures and busy answers, as kubectl, helm and client-go print
# them. Some forms name the tunnel address or a client-side prefix
# ("Unable to connect to the server", "The connection to the server", "error
# from a previous attempt", "failed to download openapi"); the others do not.
# Webhook errors stay out because ci_retry_is_transient retries nothing when
# the output holds a server answer that is not a busy answer, or that names a
# webhook.
CI_RETRY_TRANSIENT_FORMS=(
    'Unable to connect to the server: ((unexpected )?EOF|.*connection refused|.*connection reset|.*i/o timeout|net/http: TLS handshake timeout|.*request canceled|.*context deadline exceeded|http2: )'
    'The connection to the server .* was refused'
    'error from a previous attempt: (unexpected )?EOF'
    'unexpected error when reading response body'
    'Client\.Timeout'
    'http2: (client connection lost|server sent GOAWAY)'
    'dial tcp 127\.0\.0\.1:8443: connect: connection refused'
    '127\.0\.0\.1:8443[^ ]*: (read|write): connection reset by peer'
    'read: connection reset by peer'
    'broken pipe'
    # Only a transport cause: a certificate, credential or DNS error repeats.
    'failed to download openapi: .*(: (unexpected )?EOF|connection refused|connection reset|i/o timeout|TLS handshake timeout|context deadline exceeded|Client\.Timeout)'
    'the server was unable to return a response in the time allotted'
    'the server is currently unable to handle the request'
    'etcdserver: (request timed out|leader changed)'
    'Error from server \((Timeout|TooManyRequests|ServiceUnavailable)\)'
    'Teleport proxy failed to connect to "kube" agent'
    # A client request that lost its connection or got no answer, to the
    # tunnel or to the host API. helm prints it in this form, also for a
    # request that a hung tunnel never answered. A webhook call that the
    # server quotes this way stays out, as described above.
    '"https://[^"]+": (unexpected )?EOF'
    '"https://[^"]+": (net/http: TLS handshake timeout|context deadline exceeded)'
)
CI_RETRY_TRANSIENT=$(IFS='|'; echo "${CI_RETRY_TRANSIENT_FORMS[*]}")

# Remove terminal color codes, so that a colored log line is still seen as one.
_ci_retry_strip_color() {
    LC_ALL=C sed "s/$(printf '\033')\[[0-9;]*[A-Za-z]//g"
}

# Succeed when the error output in file $1 is a transport failure or a busy
# answer from the API server.
ci_retry_is_transient() {
    local messages answers
    messages=$(_ci_retry_strip_color < "$1" | grep -Ev "${CI_RETRY_LOG_LINE}") || return 1
    answers=$(grep -Ei "${CI_RETRY_SERVER_ANSWER}" <<<"${messages}") || answers=""
    if [ -n "${answers}" ]; then
        # Every answer must be a busy answer, and none may name a webhook.
        if grep -Eiv "${CI_RETRY_SERVER_BUSY}" <<<"${answers}" >/dev/null \
            || grep -Ei "${CI_RETRY_WEBHOOK}" <<<"${answers}" >/dev/null; then
            return 1
        fi
    fi
    grep -Eiq "${CI_RETRY_TRANSIENT}" <<<"${messages}"
}

_ci_retry_now() {
    date +%s
}

# Create the temporary directory of one call. Run it in the subshell of the
# call: its EXIT trap removes the directory, which can hold a secret manifest.
_ci_retry_init() {
    CI_RETRY_DIR=$(mktemp -d "${TMPDIR:-/tmp}/ci-retry.XXXXXX") || return
    # Expand the path now: the trap runs after this function returns.
    trap "rm -rf $(printf '%q' "${CI_RETRY_DIR}")" EXIT
}

# Run "$@" with limit $1 in seconds. timeout (without --foreground) puts the
# command in a process group of its own and signals the whole group: SIGTERM
# at the limit, SIGKILL 5 s later. When the command ends, a process that it
# left in the group gets SIGKILL, so that a child that keeps stdout or stderr
# open cannot hold the call past the limit. A TERM, INT or HUP for this shell,
# such as a step's time cap, also goes to the group. A child that starts a
# session of its own leaves the group, and none of this reaches it.
# The command keeps this shell's stdin. Call this only in the subshells of
# retry_kubectl and retry_helm: it resets their TERM, INT and HUP traps.
_ci_retry_bounded() {
    local seconds="$1" pid status=0 signal="" code=""
    shift
    # A signal that comes before the traps below know the pid is noted here,
    # and stops the attempt once they do.
    trap 'signal=TERM code=143' TERM
    trap 'signal=INT code=130' INT
    trap 'signal=HUP code=129' HUP
    timeout --kill-after="${CI_RETRY_KILL_SECONDS}s" "${seconds}s" "$@" 0<&0 &
    pid=$!
    trap "_ci_retry_stop ${pid} TERM 143" TERM
    trap "_ci_retry_stop ${pid} INT 130" INT
    trap "_ci_retry_stop ${pid} HUP 129" HUP
    [[ -z "${signal}" ]] || _ci_retry_stop "${pid}" "${signal}" "${code}"
    # Without the redirect, bash reports a killed timeout with a "Killed" line.
    wait "${pid}" 2>/dev/null || status=$?
    trap - TERM INT HUP
    kill -KILL -- "-${pid}" 2>/dev/null || true
    return "${status}"
}

# Trap of _ci_retry_bounded: send signal $2 to the group of timeout pid $1,
# wait for timeout, kill what is left in the group, and exit with status $3.
# Until timeout makes its group, which it does before it starts the command,
# pid $1 runs no command and can lose the signal, so it gets SIGKILL.
_ci_retry_stop() {
    kill -s "$2" -- "-$1" 2>/dev/null || kill -KILL "$1" 2>/dev/null || true
    wait "$1" 2>/dev/null || true
    kill -KILL -- "-$1" 2>/dev/null || true
    exit "$3"
}

# Run attempt "$@" once with limit $3. Stderr goes to the log as it arrives
# and to file $2; stdout goes to file $1, so that the output of a failed
# attempt does not reach the caller.
_ci_retry_attempt() {
    local out_file="$1" err_file="$2" seconds="$3"
    shift 3
    { _ci_retry_bounded "${seconds}" "$@" 2>&1 1>"${out_file}" | tee "${err_file}" >&2; }
}

# Usage: _ci_retry <label> <attempt limit in seconds> <write check or empty> <command...>
# A write check is for a command that writes state, such as helm. It gets
# the stderr file of an attempt that failed in transport and succeeds when
# that attempt stopped before its write. With a write check, only such an
# attempt is retried: one stopped at its limit or killed by a signal is not.
# Call it in a subshell with pipefail set, after _ci_retry_init.
_ci_retry() {
    local label="$1" limit="$2" write_check="$3"
    shift 3
    local max_attempts=$(( ${#CI_RETRY_DELAYS[@]} + 1 ))
    local out_file="${CI_RETRY_DIR}/out" err_file="${CI_RETRY_DIR}/err"
    local started attempt=1 status=1 delay failure outcome attempt_started
    # The last failure that was retried.
    CI_RETRY_FAILURE=""
    started=$(_ci_retry_now)
    : > "${out_file}"
    while :; do
        # The wait can end after the window.
        if (( attempt > 1 && $(_ci_retry_now) - started > CI_RETRY_WINDOW_SECONDS )); then
            echo "${label}: not retrying: the wait before attempt ${attempt} ended after the ${CI_RETRY_WINDOW_SECONDS}s retry window" >&2
            break
        fi
        if [ -n "${CI_RETRY_FAILURE}" ]; then
            # One line for each retry that runs, so CI logs can count them.
            # It carries no caller input.
            echo "::warning title=ci-retry::${label} attempt ${attempt}/${max_attempts} starts after ${CI_RETRY_FAILURE}" >&2
        fi
        attempt_started=$(_ci_retry_now)
        if _ci_retry_attempt "${out_file}" "${err_file}" "${limit}" "$@"; then
            # The command succeeded, so a failed copy to stdout fails the
            # call without a retry.
            cat "${out_file}"
            return
        else
            status=$?
        fi
        # An attempt that runs three times past kubectl's request timeout
        # is waiting on a tunnel that does not answer.
        if (( status == 124 || (status == 137 && $(_ci_retry_now) - attempt_started >= limit) )); then
            failure="an attempt stopped at its time limit"
            outcome="was stopped at its ${limit}s limit"
        elif (( status == 137 )); then
            # The status is also 137 when a SIGKILL from elsewhere, such
            # as the OOM killer, ends the attempt before its limit.
            failure="an attempt killed by a signal before its time limit"
            outcome="was killed by a signal before its ${limit}s limit"
        elif ci_retry_is_transient "${err_file}"; then
            failure="a transport error"
            outcome="failed with a transport error"
        else
            break
        fi
        outcome="attempt ${attempt}/${max_attempts} ${outcome}"
        if [ -n "${write_check}" ] \
            && { [ "${failure}" != "a transport error" ] || ! "${write_check}" "${err_file}"; }; then
            echo "${label} ${outcome}; not retrying: the attempt may have written its change" >&2
            break
        fi
        CI_RETRY_FAILURE=${failure}
        if (( attempt == max_attempts )); then
            echo "${label} ${outcome}; no attempts are left" >&2
            break
        fi
        delay=${CI_RETRY_DELAYS[attempt - 1]}
        if (( $(_ci_retry_now) - started + delay > CI_RETRY_WINDOW_SECONDS )); then
            echo "${label} ${outcome}; not retrying: attempt $(( attempt + 1 )) would start after the ${CI_RETRY_WINDOW_SECONDS}s retry window" >&2
            break
        fi
        # The output of an attempt that will be retried goes to the log only.
        cat "${out_file}" >&2
        : > "${out_file}"
        echo "${label} ${outcome}; waiting ${delay}s" >&2
        sleep "${delay}"
        attempt=$(( attempt + 1 ))
    done
    cat "${out_file}"
    return "${status}"
}

_ci_retry_read_stdin() {
    if [ ! -e "${CI_RETRY_DIR}/stdin" ]; then
        cat > "${CI_RETRY_DIR}/stdin"
    fi
}

# Usage: retry_kubectl <kubectl arguments>
# Each attempt may run for kubectl's --timeout (0 when absent) plus 90 s. A
# manifest given as "-f -", "-f-", "-f=-", "--filename -" or "--filename=-"
# is read from stdin once and sent on every attempt.
retry_kubectl() (
    { set +x; } 2>/dev/null
    set -o pipefail
    local args=("$@") i timeout_seconds
    if ! timeout_seconds=$(_ci_retry_timeout_seconds 0s "$@"); then
        echo "retry_kubectl: give kubectl's --timeout as hours, minutes and seconds, such as 5m" >&2
        return 2
    fi
    _ci_retry_init || return
    for (( i = 0; i < ${#args[@]}; i++ )); do
        case "${args[i]}" in
            -f|--filename)
                if [ "${args[i + 1]:-}" = - ]; then
                    _ci_retry_read_stdin || return
                    args[i + 1]="${CI_RETRY_DIR}/stdin"
                fi
                ;;
            -f-|-f=-|--filename=-)
                _ci_retry_read_stdin || return
                args[i]="${args[i]%-}${CI_RETRY_DIR}/stdin"
                ;;
        esac
    done
    _ci_retry kubectl "$(( timeout_seconds + CI_RETRY_KUBECTL_SECONDS ))" "" \
        kubectl --request-timeout=30s "${args[@]}"
)

# Print the --timeout argument of "$@" in seconds; when there is none, print
# duration $1. Fail on a duration that is not made of h, m and s parts.
_ci_retry_timeout_seconds() {
    local value="$1" expect_value=false arg hours minutes seconds
    shift
    for arg in "$@"; do
        if [ "${expect_value}" = true ]; then
            value="${arg}"
            expect_value=false
            continue
        fi
        case "${arg}" in
            --timeout) expect_value=true ;;
            --timeout=*) value="${arg#--timeout=}" ;;
        esac
    done
    if [ "${value}" = 0 ]; then
        value=0s
    fi
    if [ -z "${value}" ] || ! [[ "${value}" =~ ^([0-9]+h)?([0-9]+m)?([0-9]+s)?$ ]]; then
        return 1
    fi
    hours=${BASH_REMATCH[1]%h}
    minutes=${BASH_REMATCH[2]%m}
    seconds=${BASH_REMATCH[3]%s}
    echo $(( 10#${hours:-0} * 3600 + 10#${minutes:-0} * 60 + 10#${seconds:-0} ))
}

# The errors of the steps that helm 3 runs before it writes the release
# record (pkg/action/install.go and upgrade.go run them before
# Releases.Create):
# - the reachability check, which is helm's first request, and the release
#   history read ("query: failed to query with labels");
# - the install of the chart's crds/ files;
# - the server version and API group reads;
# - template rendering, which runs the chart's lookup calls;
# - the manifest builds and checks, which can download OpenAPI ("unable to
#   build kubernetes objects", and "error validating" from the manifest
#   check of an upgrade and the namespace build of --create-namespace);
# - the check for resources that already exist.
# Errors from hooks come after the write. A failed namespace create of
# --create-namespace prints the same error list as a failed create after
# the write, so it counts as past the write.
CI_HELM_BEFORE_WRITE='Kubernetes cluster unreachable|query: failed to query with labels|failed to install CRD |could not get (server version|apiVersions) from Kubernetes|template: |unable to build kubernetes objects from (new |current )?release manifest|error validating |Unable to continue with (install|update)'

# Succeed when every helm error in file $1 comes from a step before the
# release write.
_ci_helm_failed_before_write() {
    local errors
    errors=$(_ci_retry_strip_color < "$1" | grep -E '^Error: ') || return 1
    ! grep -Ev "^Error: ((INSTALLATION|UPGRADE) FAILED: )?(${CI_HELM_BEFORE_WRITE})" <<<"${errors}" >/dev/null
}

# Usage: retry_helm <helm arguments>
# It retries a transport error only when every helm error of the attempt
# comes from a step before the release write (see CI_HELM_BEFORE_WRITE). It
# does not retry an attempt that failed after that point, was stopped at its
# limit or was killed by a signal, because that attempt may have written a
# revision. Each attempt may run for helm's --timeout plus 120 s.
retry_helm() (
    { set +x; } 2>/dev/null
    set -o pipefail
    local timeout_seconds
    # helm's default --timeout is 5m.
    if ! timeout_seconds=$(_ci_retry_timeout_seconds 5m "$@"); then
        echo "retry_helm: give helm's --timeout as hours, minutes and seconds, such as 10m" >&2
        return 2
    fi
    _ci_retry_init || return
    _ci_retry helm "$(( timeout_seconds + CI_RETRY_HELM_EXTRA_SECONDS ))" \
        _ci_helm_failed_before_write helm "$@"
)
