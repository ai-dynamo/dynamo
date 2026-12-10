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
# retry_kubectl therefore ends within this window plus one attempt's limit
# and its 5 s to SIGKILL: kubectl's --timeout (0 when absent) plus 295 s.
# retry_helm reads the release history before its first attempt, again after
# a read that failed, inside the same window. A read takes up to 65 s, so the
# first attempt starts within 265 s, and retry_helm ends within helm's
# --timeout (5m when absent) plus 390 s.
CI_RETRY_WINDOW_SECONDS=200
# timeout sends SIGKILL this many seconds after SIGTERM.
CI_RETRY_KILL_SECONDS=5
# A kubectl attempt may run this many seconds longer than kubectl's own
# --timeout: three times its 30 s request timeout.
CI_RETRY_KUBECTL_SECONDS=90
# Limit of one helm history, rollback or uninstall: 65 s with its SIGKILL.
# retry_helm reads the history before the first attempt. With
# --reset-pending=true, a read and a rollback or uninstall (130 s) can also
# run before a later attempt; when they end after the retry window, that
# attempt does not run.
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
    # The retry window counts from here, the start of the call.
    CI_RETRY_STARTED=$(_ci_retry_now)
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

# Usage: _ci_retry <label> <attempt limit in seconds> <hook or empty> <command...>
# The hook runs before each attempt and gets the attempt number. When it
# fails, that attempt does not run, and the next one comes after the wait.
# Call it in a subshell with pipefail set, after _ci_retry_init.
_ci_retry() {
    local label="$1" limit="$2" hook="$3"
    shift 3
    local max_attempts=$(( ${#CI_RETRY_DELAYS[@]} + 1 ))
    local out_file="${CI_RETRY_DIR}/out" err_file="${CI_RETRY_DIR}/err"
    local started attempt=1 status=1 hook_status delay outcome attempt_started late
    # The last failure that was retried, and a copy of the stderr of each
    # attempt that failed in transport, at its limit or by a SIGKILL;
    # retry_helm reads them after the call.
    CI_RETRY_FAILURE=""
    CI_RETRY_FAILED_ERRS=()
    started=${CI_RETRY_STARTED}
    : > "${out_file}"
    while :; do
        hook_status=0
        if [ -n "${hook}" ]; then
            "${hook}" "${attempt}" || hook_status=$?
        fi
        if (( hook_status == 0 )); then
            # The wait, and the release check after it, can end after the
            # window.
            if (( attempt > 1 && $(_ci_retry_now) - started > CI_RETRY_WINDOW_SECONDS )); then
                late="the wait"
                if [ -n "${hook}" ]; then
                    late="the release check"
                fi
                echo "${label}: not retrying: ${late} before attempt ${attempt} ended after the ${CI_RETRY_WINDOW_SECONDS}s retry window" >&2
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
                CI_RETRY_FAILURE="an attempt stopped at its time limit"
                outcome="was stopped at its ${limit}s limit"
            elif (( status == 137 )); then
                # The status is also 137 when a SIGKILL from elsewhere, such
                # as the OOM killer, ends the attempt before its limit.
                CI_RETRY_FAILURE="an attempt killed by a signal before its time limit"
                outcome="was killed by a signal before its ${limit}s limit"
            elif ci_retry_is_transient "${err_file}"; then
                CI_RETRY_FAILURE="a transport error"
                outcome="failed with a transport error"
            else
                break
            fi
            cp "${err_file}" "${err_file}.${attempt}"
            CI_RETRY_FAILED_ERRS+=("${err_file}.${attempt}")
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

# Run helm "$@" with the limit of a release read or cleanup.
_ci_helm_bounded() {
    _ci_retry_bounded "${CI_RETRY_HELM_READ_SECONDS}" helm "$@"
}

# Read release CI_HELM_RELEASE in CI_HELM_NAMESPACE into CI_HELM_LATEST_REVISION
# and CI_HELM_LATEST_STATUS (0 and "none" when the release does not exist),
# and CI_HELM_DEPLOYED_REVISION (0 when no revision is deployed). A failed
# read returns the status of helm history, 124 or 137 at its time limit, and
# leaves its error output in CI_RETRY_DIR/helm-history.err.
_ci_helm_read_release() {
    local err_file="${CI_RETRY_DIR}/helm-history.err" history summary status=0
    history=$(_ci_helm_bounded history "${CI_HELM_RELEASE}" \
        --namespace "${CI_HELM_NAMESPACE}" --output json 2>"${err_file}") || status=$?
    if (( status != 0 )); then
        if ! grep -q 'release: not found' "${err_file}"; then
            cat "${err_file}" >&2
            return "${status}"
        fi
        history='[]'
    fi
    summary=$(jq -r '"\(last.revision // 0) \(last.status // "none") \([.[] | select(.status == "deployed")] | last | .revision // 0)"' \
        <<<"${history}") || return 1
    read -r CI_HELM_LATEST_REVISION CI_HELM_LATEST_STATUS CI_HELM_DEPLOYED_REVISION <<<"${summary}"
    [[ "${CI_HELM_LATEST_REVISION}" =~ ^[0-9]+$ && "${CI_HELM_DEPLOYED_REVISION}" =~ ^[0-9]+$ ]]
}

# Read the release before the first attempt. A read that fails in transport
# or at its time limit is read again after the waits of CI_RETRY_DELAYS, while
# the retry window of the call allows it.
_ci_helm_read_start() {
    local reads=1 status delay
    while :; do
        status=0
        _ci_helm_read_release || status=$?
        (( status != 0 )) || return 0
        if (( status != 124 && status != 137 )) \
            && ! ci_retry_is_transient "${CI_RETRY_DIR}/helm-history.err"; then
            return "${status}"
        fi
        if (( reads > ${#CI_RETRY_DELAYS[@]} )); then
            return "${status}"
        fi
        delay=${CI_RETRY_DELAYS[reads - 1]}
        if (( $(_ci_retry_now) - CI_RETRY_STARTED + delay > CI_RETRY_WINDOW_SECONDS )); then
            return "${status}"
        fi
        echo "helm history read ${reads} of release ${CI_HELM_RELEASE} failed; waiting ${delay}s" >&2
        sleep "${delay}"
        reads=$(( reads + 1 ))
        # One line for each read again, so CI logs can count them.
        echo "::warning title=ci-retry::helm history read ${reads} starts after a failed read" >&2
    done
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
# before the call: this call's failed attempt left it. Once a read finds the
# release gone, every later revision counts as newer.
_ci_helm_clean_before_attempt() {
    local attempt="$1" target
    if (( attempt == 1 )) && [ "${CI_HELM_START_STATUS}" != uninstalling ]; then
        return 0
    fi
    _ci_helm_read_release || return 1
    case "${CI_HELM_LATEST_STATUS}" in
        none)
            # helm uninstall can purge the release and still fail, as when a
            # post-delete hook fails. A new release starts at revision 1.
            CI_HELM_BASELINE_REVISION=0
            CI_HELM_START_DEPLOYED_REVISION=0
            return 0
            ;;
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
    echo "Release ${CI_HELM_RELEASE} revision ${CI_HELM_LATEST_REVISION} is ${CI_HELM_LATEST_STATUS}, and no revision from before this call remains; uninstalling it" >&2
    _ci_helm_uninstall
}

# retry_helm prints this when its last attempt meets a pending revision that
# may come from an earlier attempt of the same call: the release was not
# pending before the call, so the revision is newer than the history read
# then, and a retried attempt failed after the point where helm writes the
# release. Nobody finishes such a revision when it is this call's own, but a
# concurrent job may have written it instead, and the error does not tell
# which. Without the message, the revision can be another job's, one that a
# stopped run left, or this call's own when the history read before the call
# failed.
CI_HELM_OWN_PENDING_MESSAGE='retry_helm: the pending revision may come from this call'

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
# release write. An attempt stopped at its limit prints no error, so it
# fails this check.
_ci_helm_failed_before_write() {
    local errors
    errors=$(_ci_retry_strip_color < "$1" | grep -E '^Error: ') || return 1
    ! grep -Ev "^Error: ((INSTALLATION|UPGRADE) FAILED: )?(${CI_HELM_BEFORE_WRITE})" <<<"${errors}" >/dev/null
}

# Succeed when the pending revision that the last attempt met may come from
# this call; see CI_HELM_OWN_PENDING_MESSAGE. The revision that stops helm is
# the newest one, so it is newer than the history read before the call when
# that history was readable and its newest revision was not pending.
_ci_helm_pending_may_be_own() {
    local err
    case "${CI_HELM_START_STATUS}" in
        ''|pending-*) return 1 ;;
    esac
    for err in "${CI_RETRY_FAILED_ERRS[@]}"; do
        if ! _ci_helm_failed_before_write "${err}"; then
            return 0
        fi
    done
    return 1
}

# Usage: retry_helm [--reset-pending=true] <release> <namespace> -- <helm arguments>
# It reads the release history (up to 65 s a read, again after a failed
# read), then makes attempts that may each run for helm's --timeout plus 120 s.
# --reset-pending=true is for the only writer of the release. Before a retry
# it rolls back a pending revision that its own failed attempt left, and it
# uninstalls only a release with no revision left from before the call. It
# also finishes an interrupted uninstall, before the first attempt too. It
# does not write the release when it cannot read the history first.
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
    # The release before the first attempt, for every caller: it tells a
    # pending revision from before the call from a newer one.
    CI_HELM_START_STATUS=""
    if _ci_helm_read_start; then
        CI_HELM_BASELINE_REVISION=${CI_HELM_LATEST_REVISION}
        CI_HELM_START_DEPLOYED_REVISION=${CI_HELM_DEPLOYED_REVISION}
        CI_HELM_START_STATUS=${CI_HELM_LATEST_STATUS}
    elif [ "${reset_pending}" = true ]; then
        # Without that history, a pending revision of its own failed attempt
        # would look like an older one, and nobody would clean it.
        echo "Cannot read the history of release ${CI_HELM_RELEASE}; not writing the release without it" >&2
        return 1
    else
        echo "Cannot read the history of release ${CI_HELM_RELEASE}; a retry will leave a pending revision alone and treat it as another job's" >&2
    fi
    if [ "${reset_pending}" = true ]; then
        case "${CI_HELM_START_STATUS}" in
            pending-*)
                echo "Release ${CI_HELM_RELEASE} is already ${CI_HELM_START_STATUS}; a retry will not clean it" >&2
                ;;
            *) hook=_ci_helm_clean_before_attempt ;;
        esac
    fi
    _ci_retry helm "$(( timeout_seconds + CI_RETRY_HELM_EXTRA_SECONDS ))" "${hook}" helm "$@" \
        || status=$?
    if (( status != 0 )) \
        && grep -q 'another operation (install/upgrade/rollback) is in progress' "${CI_RETRY_DIR}/err" \
        && _ci_helm_pending_may_be_own; then
        echo "${CI_HELM_OWN_PENDING_MESSAGE}: a retry met it after ${CI_RETRY_FAILURE}" >&2
    fi
    return "${status}"
)
