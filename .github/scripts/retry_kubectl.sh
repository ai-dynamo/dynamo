#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Retry kubectl and helm calls that fail in transport while the vCluster
# watchdog restores its tunnel. Use -f <file>, not stdin, so every attempt
# receives the same manifest.

# Waits between six attempts, in seconds: 80 s in all.
# One watchdog restart can take 16 s: up to 7 s to notice the drop (a 5 s sleep
# and a 2 s probe) and up to 9 s for a new port-forward to answer in CI.
CI_RETRY_DELAYS=(5 10 15 20 30)

# Log lines of client libraries (klog, helm --debug, logrus); the retry
# decision skips them.
CI_RETRY_LOG_LINE='^[IWEF][0-9]{4} [0-9:.]+ |^[[:alnum:]_.-]+\.go:[0-9]+: |^time="'

# Answers that the API server or a webhook gave to the request itself.
CI_RETRY_SERVER_ANSWER='Error from server|Internal error occurred|failed calling webhook|conversion webhook'

# The two server answers that mean the server is unavailable.
CI_RETRY_SERVER_UNAVAILABLE='the server is currently unable to handle the request|etcdserver: request timed out'

# Transport failures. EOF and "context deadline exceeded" count only after a
# request URL or "Unable to connect", because a parse error or a helm --wait
# timeout prints them too.
CI_RETRY_TRANSIENT='Unable to connect to the server: .*(EOF|context deadline exceeded)|The connection to the server .* was refused|"https?://[^"]*": (unexpected )?EOF|"https?://[^"]*": context deadline exceeded|error from a previous attempt|connection refused|connection reset by peer|http2: client connection lost|i/o timeout|TLS handshake timeout|net/http: request canceled|Client\.Timeout|the server is currently unable to handle the request|etcdserver: request timed out'

# Succeed when the error output in file $1 is a transport failure.
ci_retry_is_transient() {
    local messages answers
    messages=$(grep -Ev "${CI_RETRY_LOG_LINE}" "$1") || return 1
    answers=$(grep -Ei "${CI_RETRY_SERVER_ANSWER}" <<<"${messages}") || answers=""
    if [ -n "${answers}" ] \
        && grep -Eiv "${CI_RETRY_SERVER_UNAVAILABLE}" <<<"${answers}" >/dev/null; then
        return 1
    fi
    grep -Eiq "${CI_RETRY_TRANSIENT}" <<<"${messages}"
}

# Run "$@" once. Stderr goes to the log as it arrives and to file $2; stdout
# goes to file $1, so a failed attempt's output never reaches the caller.
_ci_retry_attempt() {
    local out_file="$1" err_file="$2"
    shift 2
    { "$@" 2>&1 1>"${out_file}" | tee "${err_file}" >&2; }
}

# Usage: _ci_retry <label> <hook or empty> <command...>
# The hook runs before each retry; when it fails, that attempt is skipped.
# Call it in a subshell with pipefail set: it sets an EXIT trap.
_ci_retry() {
    local label="$1" before_retry="$2" out_file err_file attempt delay status=1
    local max_attempts=$(( ${#CI_RETRY_DELAYS[@]} + 1 ))
    shift 2
    out_file=$(mktemp "${TMPDIR:-/tmp}/ci-retry-out.XXXXXX") || return
    err_file=$(mktemp "${TMPDIR:-/tmp}/ci-retry-err.XXXXXX") || return
    # Expand the paths now: these locals are gone when the subshell exits.
    trap "rm -f $(printf '%q ' "${out_file}" "${err_file}")" EXIT
    for (( attempt = 1; attempt <= max_attempts; attempt++ )); do
        if (( attempt > 1 )); then
            delay=${CI_RETRY_DELAYS[attempt - 2]}
            # One line per retry, so CI logs can count them. It carries no
            # caller input.
            echo "::warning title=ci-retry::${label} attempt $(( attempt - 1 ))/${max_attempts} failed with a transport error; retrying in ${delay}s" >&2
            sleep "${delay}"
            if [ -n "${before_retry}" ] && ! "${before_retry}"; then
                continue
            fi
        fi
        if _ci_retry_attempt "${out_file}" "${err_file}" "$@"; then
            cat "${out_file}"
            return 0
        else
            status=$?
        fi
        if (( attempt == max_attempts )) || ! ci_retry_is_transient "${err_file}"; then
            cat "${out_file}"
            return "${status}"
        fi
        # The output of an attempt that will be retried goes to the log only.
        cat "${out_file}" >&2
    done
    return "${status}"
}

# Usage: retry_kubectl <kubectl arguments>
retry_kubectl() (
    { set +x; } 2>/dev/null
    set -o pipefail
    _ci_retry kubectl "" kubectl --request-timeout=30s "$@"
)

# Print "<revision> <status>" of the newest revision of release $1 in
# namespace $2, or "0 none" when the release does not exist. Fail when the
# history cannot be read.
ci_helm_latest_revision() {
    local history err_file
    err_file=$(mktemp "${TMPDIR:-/tmp}/ci-retry-helm.XXXXXX") || return
    if history=$(helm history "$1" --namespace "$2" --max 1 --output json 2>"${err_file}"); then
        rm -f "${err_file}"
        jq -er 'last | select(. != null) | "\(.revision) \(.status)"' <<<"${history}"
        return
    fi
    if grep -q 'release: not found' "${err_file}"; then
        rm -f "${err_file}"
        echo "0 none"
        return 0
    fi
    cat "${err_file}" >&2
    rm -f "${err_file}"
    return 1
}

# Retry hook of retry_helm. A pending revision newer than the one read before
# the first attempt was left by this call: roll it back to the last deployed
# revision, or uninstall the release when no revision was deployed.
_ci_helm_reset_own_pending() {
    local latest revision status history deployed
    if ! latest=$(ci_helm_latest_revision "${CI_HELM_RELEASE}" "${CI_HELM_NAMESPACE}"); then
        echo "Cannot read the history of release ${CI_HELM_RELEASE}; skipping this attempt" >&2
        return 1
    fi
    read -r revision status <<<"${latest}"
    case "${status}" in
        pending-install|pending-upgrade|pending-rollback) ;;
        *) return 0 ;;
    esac
    if ! [[ "${revision}" =~ ^[0-9]+$ ]] || (( revision <= CI_HELM_BASELINE_REVISION )); then
        echo "Release ${CI_HELM_RELEASE} revision ${revision} is ${status} from before this call; leaving it" >&2
        return 0
    fi
    if ! history=$(helm history "${CI_HELM_RELEASE}" --namespace "${CI_HELM_NAMESPACE}" --output json); then
        return 1
    fi
    deployed=$(jq -r '[.[] | select(.status == "deployed")] | last | .revision // empty' <<<"${history}") || return 1
    if [ -n "${deployed}" ]; then
        echo "Release ${CI_HELM_RELEASE} revision ${revision} is ${status}; rolling back to deployed revision ${deployed}" >&2
        helm rollback "${CI_HELM_RELEASE}" "${deployed}" --namespace "${CI_HELM_NAMESPACE}" >&2 || return 1
    else
        echo "Release ${CI_HELM_RELEASE} revision ${revision} is ${status} and no revision was deployed; uninstalling it" >&2
        helm uninstall "${CI_HELM_RELEASE}" --namespace "${CI_HELM_NAMESPACE}" >&2 || return 1
        # Revision numbers start again at 1 after an uninstall.
        CI_HELM_BASELINE_REVISION=0
    fi
}

# Usage: retry_helm [--reset-pending=true] <release> <namespace> -- <helm arguments>
# --reset-pending=true lets a caller that is the only writer of the release
# clean a pending revision that its own failed attempt left. Any other value
# leaves pending revisions alone, because another job may be installing them.
# helm reads the cluster from KUBECONFIG, so the cleanup reaches the same
# cluster as the command.
retry_helm() (
    { set +x; } 2>/dev/null
    set -o pipefail
    local reset_pending=false arg latest status hook=""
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
    if [ "${reset_pending}" = true ]; then
        if latest=$(ci_helm_latest_revision "${CI_HELM_RELEASE}" "${CI_HELM_NAMESPACE}"); then
            read -r CI_HELM_BASELINE_REVISION status <<<"${latest}"
            if [[ "${status}" == pending-* ]]; then
                echo "Release ${CI_HELM_RELEASE} is already ${status}; a retry will not clean it" >&2
            elif [[ "${CI_HELM_BASELINE_REVISION}" =~ ^[0-9]+$ ]]; then
                hook=_ci_helm_reset_own_pending
            fi
        else
            echo "Cannot read the history of release ${CI_HELM_RELEASE}; a retry will not clean it" >&2
        fi
    fi
    _ci_retry helm "${hook}" helm "$@"
)
