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
# 5 s to SIGKILL: kubectl's --timeout (0 when absent) plus 295 s for
# retry_kubectl, and helm's --timeout (5m when absent) plus 325 s for
# retry_helm.
CI_RETRY_WINDOW_SECONDS=200
# timeout sends SIGKILL this many seconds after SIGTERM.
CI_RETRY_KILL_SECONDS=5
# A kubectl attempt may run this many seconds longer than kubectl's own
# --timeout: three times its 30 s request timeout.
CI_RETRY_KUBECTL_SECONDS=90
# Limit of one helm history, rollback or uninstall. Three of them run before
# the first attempt at most, so they fit in the retry window.
CI_RETRY_HELM_READ_SECONDS=60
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
# them. Each EOF, refusal or timeout is tied to the tunnel address or to a
# client-side prefix, so that the same words in a webhook error do not match.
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
    'failed to download openapi'
    'the server was unable to return a response in the time allotted'
    'the server is currently unable to handle the request'
    'etcdserver: (request timed out|leader changed)'
    'Error from server \((Timeout|TooManyRequests|ServiceUnavailable)\)'
    'Teleport proxy failed to connect to "kube" agent'
    'https://127\.0\.0\.1:8443/[^"]*": (unexpected )?EOF'
    # helm's form of a request that the hung tunnel never answered.
    'https://127\.0\.0\.1:8443/[^"]*": (net/http: TLS handshake timeout|context deadline exceeded)'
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

# Run "$@" with limit $1 in seconds: SIGTERM at the limit, SIGKILL 5 s later.
# --foreground keeps the command in the step's process group, so that a step
# timeout or a cancelled job still reaches it.
_ci_retry_bounded() {
    local seconds="$1"
    shift
    timeout --foreground --kill-after="${CI_RETRY_KILL_SECONDS}s" "${seconds}s" "$@"
}

# Run attempt "$@" once with limit $3. Stderr goes to the log as it arrives
# and to file $2; stdout goes to file $1, so that the output of a failed
# attempt does not reach the caller.
_ci_retry_attempt() {
    local out_file="$1" err_file="$2" seconds="$3"
    shift 3
    { _ci_retry_bounded "${seconds}" "$@" 2>&1 1>"${out_file}" | tee "${err_file}" >&2; }
}

# Usage: _ci_retry <label> <attempt limit in seconds> <hook or empty> <command...>
# The hook runs before each attempt and gets the attempt number. When it
# fails, that attempt does not run, and the next one comes after the wait.
# Call it in a subshell with pipefail set, after _ci_retry_init.
_ci_retry() {
    local label="$1" limit="$2" hook="$3"
    shift 3
    local max_attempts=$(( ${#CI_RETRY_DELAYS[@]} + 1 ))
    local out_file="${CI_RETRY_DIR}/out" err_file="${CI_RETRY_DIR}/err"
    local started attempt=1 status=1 hook_status delay outcome
    # The last failure that was retried; retry_helm reads it after the call.
    CI_RETRY_FAILURE=""
    started=$(_ci_retry_now)
    : > "${out_file}"
    while :; do
        hook_status=0
        if [ -n "${hook}" ]; then
            "${hook}" "${attempt}" || hook_status=$?
        fi
        if (( hook_status == 0 )); then
            if [ -n "${hook}" ] && (( attempt > 1 && $(_ci_retry_now) - started > CI_RETRY_WINDOW_SECONDS )); then
                echo "${label}: not retrying: the release check before attempt ${attempt} ended after the ${CI_RETRY_WINDOW_SECONDS}s retry window" >&2
                break
            fi
            if [ -n "${CI_RETRY_FAILURE}" ]; then
                # One line for each retry that runs, so CI logs can count them.
                # It carries no caller input.
                echo "::warning title=ci-retry::${label} attempt ${attempt}/${max_attempts} starts after ${CI_RETRY_FAILURE}" >&2
            fi
            if _ci_retry_attempt "${out_file}" "${err_file}" "${limit}" "$@"; then
                cat "${out_file}"
                return 0
            else
                status=$?
            fi
            # An attempt that runs three times past kubectl's request timeout
            # is waiting on a tunnel that does not answer.
            if (( status == 124 || status == 137 )); then
                CI_RETRY_FAILURE="an attempt stopped at its ${limit}s limit"
                outcome="was stopped at its ${limit}s limit"
            elif ci_retry_is_transient "${err_file}"; then
                CI_RETRY_FAILURE="a transport error"
                outcome="failed with a transport error"
            else
                break
            fi
            outcome="attempt ${attempt}/${max_attempts} ${outcome}"
        else
            outcome="attempt ${attempt}/${max_attempts} did not run: reading or cleaning the release before it failed"
        fi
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

# Copy stdin once into the call's temporary directory.
_ci_retry_read_stdin() {
    if [ ! -e "${CI_RETRY_DIR}/stdin" ]; then
        cat > "${CI_RETRY_DIR}/stdin"
    fi
}

# Usage: retry_kubectl <kubectl arguments>
# Each attempt may run for kubectl's --timeout (0 when absent) plus 90 s. A
# manifest given as "-f -" is read from stdin once and sent on every attempt.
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
            -f=-|--filename=-)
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

# Run helm "$@" with the limit of a release read or cleanup.
_ci_helm_bounded() {
    _ci_retry_bounded "${CI_RETRY_HELM_READ_SECONDS}" helm "$@"
}

# Read release CI_HELM_RELEASE in CI_HELM_NAMESPACE into CI_HELM_LATEST_REVISION
# and CI_HELM_LATEST_STATUS (0 and "none" when the release does not exist),
# and CI_HELM_DEPLOYED_REVISION (0 when no revision is deployed).
_ci_helm_read_release() {
    local err_file="${CI_RETRY_DIR}/helm-history.err" history summary
    if ! history=$(_ci_helm_bounded history "${CI_HELM_RELEASE}" \
            --namespace "${CI_HELM_NAMESPACE}" --output json 2>"${err_file}"); then
        if ! grep -q 'release: not found' "${err_file}"; then
            cat "${err_file}" >&2
            return 1
        fi
        history='[]'
    fi
    summary=$(jq -r '"\(last.revision // 0) \(last.status // "none") \([.[] | select(.status == "deployed")] | last | .revision // 0)"' \
        <<<"${history}") || return 1
    read -r CI_HELM_LATEST_REVISION CI_HELM_LATEST_STATUS CI_HELM_DEPLOYED_REVISION <<<"${summary}"
    [[ "${CI_HELM_LATEST_REVISION}" =~ ^[0-9]+$ && "${CI_HELM_DEPLOYED_REVISION}" =~ ^[0-9]+$ ]]
}

# Uninstall the release. Revision numbers start again at 1 afterwards.
_ci_helm_uninstall() {
    local err_file="${CI_RETRY_DIR}/helm-uninstall.err"
    if ! _ci_helm_bounded uninstall "${CI_HELM_RELEASE}" --namespace "${CI_HELM_NAMESPACE}" \
            >&2 2>"${err_file}"; then
        if ! grep -q 'release: not found' "${err_file}"; then
            cat "${err_file}" >&2
            return 1
        fi
    fi
    CI_HELM_BASELINE_REVISION=0
    CI_HELM_START_DEPLOYED_REVISION=0
}

# Hook of retry_helm --reset-pending=true. Before the first attempt it acts
# only on a release that was 'uninstalling' when the call started. Before a
# retry it also cleans a pending revision newer than the newest one from
# before the call: this call's failed attempt left it.
_ci_helm_clean_before_attempt() {
    local attempt="$1" target
    if (( attempt == 1 )) && [ "${CI_HELM_START_STATUS}" != uninstalling ]; then
        return 0
    fi
    _ci_helm_read_release || return 1
    case "${CI_HELM_LATEST_STATUS}" in
        uninstalling)
            # An interrupted uninstall: helm refuses to upgrade the release.
            echo "Release ${CI_HELM_RELEASE} is uninstalling; uninstalling it again" >&2
            _ci_helm_uninstall
            return
            ;;
        pending-install|pending-upgrade|pending-rollback) ;;
        *) return 0 ;;
    esac
    if (( CI_HELM_LATEST_REVISION <= CI_HELM_BASELINE_REVISION )); then
        echo "Release ${CI_HELM_RELEASE} revision ${CI_HELM_LATEST_REVISION} is ${CI_HELM_LATEST_STATUS} from before this call; leaving it" >&2
        return 0
    fi
    # The deployed revision, else the one deployed when the call started (an
    # upgrade marks it superseded before it records its own revision), else
    # the newest revision from before the call.
    target=${CI_HELM_DEPLOYED_REVISION}
    if (( target == 0 )); then
        target=${CI_HELM_START_DEPLOYED_REVISION}
    fi
    if (( target == 0 )); then
        target=${CI_HELM_BASELINE_REVISION}
    fi
    if (( target > 0 )); then
        echo "Release ${CI_HELM_RELEASE} revision ${CI_HELM_LATEST_REVISION} is ${CI_HELM_LATEST_STATUS}; rolling back to revision ${target}" >&2
        _ci_helm_bounded rollback "${CI_HELM_RELEASE}" "${target}" --namespace "${CI_HELM_NAMESPACE}" >&2
        return
    fi
    echo "Release ${CI_HELM_RELEASE} revision ${CI_HELM_LATEST_REVISION} is ${CI_HELM_LATEST_STATUS}, and the release did not exist before this call; uninstalling it" >&2
    _ci_helm_uninstall
}

# retry_helm prints this when an attempt meets a pending revision after an
# earlier attempt of the same call failed in transport. That attempt may have
# left the revision, and nobody will finish it, so a caller that waits for a
# concurrent install to finish should not wait for this one.
CI_HELM_OWN_PENDING_MESSAGE='retry_helm: the pending revision may come from this call'

# Usage: retry_helm [--reset-pending=true] <release> <namespace> -- <helm arguments>
# Each attempt may run for helm's --timeout plus 120 s.
# --reset-pending=true is for the only writer of the release. Before a retry
# it rolls back a pending revision that its own failed attempt left, and it
# uninstalls only a release that did not exist before the call. It also
# finishes an interrupted uninstall, before the first attempt too.
# Without it, pending revisions are left alone, because another job may be
# installing them; see CI_HELM_OWN_PENDING_MESSAGE.
# helm reads the cluster from KUBECONFIG, so the cleanup reaches the same
# cluster as the command.
retry_helm() (
    { set +x; } 2>/dev/null
    set -o pipefail
    local reset_pending=false arg timeout_seconds hook="" status=0
    case "${1:-}" in
        --reset-pending=*)
            if [ "${1#*=}" = true ]; then
                reset_pending=true
            fi
            shift
            ;;
    esac
    if [ "$#" -lt 4 ] || [ "$3" != "--" ]; then
        echo "usage: retry_helm [--reset-pending=true] <release> <namespace> -- <helm arguments>" >&2
        return 2
    fi
    CI_HELM_RELEASE="$1"
    CI_HELM_NAMESPACE="$2"
    shift 3
    for arg in "$@"; do
        case "${arg}" in
            --kubeconfig|--kubeconfig=*|--kube-context|--kube-context=*)
                echo "retry_helm: set KUBECONFIG instead of passing ${arg%%=*}" >&2
                return 2
                ;;
        esac
    done
    # helm's default --timeout is 5m.
    if ! timeout_seconds=$(_ci_retry_timeout_seconds 5m "$@"); then
        echo "retry_helm: give helm's --timeout as hours, minutes and seconds, such as 10m" >&2
        return 2
    fi
    _ci_retry_init || return
    if [ "${reset_pending}" = true ]; then
        if _ci_helm_read_release; then
            CI_HELM_BASELINE_REVISION=${CI_HELM_LATEST_REVISION}
            CI_HELM_START_DEPLOYED_REVISION=${CI_HELM_DEPLOYED_REVISION}
            CI_HELM_START_STATUS=${CI_HELM_LATEST_STATUS}
            case "${CI_HELM_START_STATUS}" in
                pending-*)
                    echo "Release ${CI_HELM_RELEASE} is already ${CI_HELM_START_STATUS}; a retry will not clean it" >&2
                    ;;
                *) hook=_ci_helm_clean_before_attempt ;;
            esac
        else
            echo "Cannot read the history of release ${CI_HELM_RELEASE}; a retry will not clean it" >&2
        fi
    fi
    _ci_retry helm "$(( timeout_seconds + CI_RETRY_HELM_EXTRA_SECONDS ))" "${hook}" helm "$@" \
        || status=$?
    # A release that was pending when the call started is not this call's.
    if (( status != 0 )) && [ -n "${CI_RETRY_FAILURE}" ] \
        && [[ "${CI_HELM_START_STATUS:-}" != pending-* ]] \
        && grep -q 'another operation (install/upgrade/rollback) is in progress' "${CI_RETRY_DIR}/err"; then
        echo "${CI_HELM_OWN_PENDING_MESSAGE}: a retry met it after ${CI_RETRY_FAILURE}" >&2
    fi
    return "${status}"
)
