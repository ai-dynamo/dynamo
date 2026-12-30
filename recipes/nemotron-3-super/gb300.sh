#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set -euo pipefail

: "${NAMESPACE:?Export the Nemotron 3 Super namespace first}"
cd "$(dirname "$0")"
profile=${2:-agentic}
case "$profile" in
    agentic)
        trace=perf/traces/64k_400_90kv_agent_new_noschedule_short_15perc.jsonl
        checksum=f20d3f2bc83dd1306cda659fbe34e7c4d85ca5497626c98bc0b1c4d2211379d0
        ;;
    chat)
        trace=perf/traces/8k_1k_70kv_chat_new_noschedule_short_15perc.jsonl
        checksum=b1221bca72b69f842897f339624306a84857f1b55ea0d866525f94d9ceb9b871
        ;;
    *)
        echo "Expected chat or agentic" >&2
        exit 2
        ;;
esac
dgd=nemotron-3-super-gb300-$profile
model=nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4
tmp=$(mktemp -d)
cleanup() {
    local pid
    for pid in "${forward_pid:-}" "${ready_pid:-}"; do
        [[ -n "$pid" ]] || continue
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    done
    rm -rf "$tmp"
}
trap cleanup EXIT
kube() { kubectl -n "$NAMESPACE" "$@"; }
job_phase() { kube get pods -l "job-name=${1##*/}" -o jsonpath='{.items[*].status.phase}'; }

run_job() {
    local JOB phase attempt deadline remaining conditions
    JOB=$(kube create -f "$1" -o name)
    echo "Created $JOB"
    # kubectl 1.30 can return "no matching resources" before the controller creates a pod.
    for ((attempt=0; attempt<60; attempt++)); do
        phase=$(job_phase "$JOB")
        [[ -n "$phase" ]] && break
        sleep 1
    done
    [[ -n "$phase" ]] || { echo "No pod for $JOB" >&2; return 1; }
    if [[ "$phase" != Succeeded && "$phase" != Failed ]]; then
        # A short Job can finish before the watch sees Ready. Terminal pods never become ready again.
        kubectl wait -n "${NAMESPACE}" --for=condition=Ready pod -l "job-name=${JOB##*/}" --timeout=600s &
        ready_pid=$!
        while kill -0 "$ready_pid" 2>/dev/null; do
            phase=$(job_phase "$JOB")
            if [[ "$phase" == Succeeded || "$phase" == Failed ]]; then
                kill "$ready_pid" 2>/dev/null || true
                break
            fi
            sleep 2
        done
        if ! wait "$ready_pid"; then
            phase=$(job_phase "$JOB")
            if [[ "$phase" != Succeeded && "$phase" != Failed ]]; then
                echo "Readiness check failed for $JOB" >&2
                return 1
            fi
        fi
        unset ready_pid
    fi
    kubectl logs -n "${NAMESPACE}" -f "${JOB}"
    # The log stream can close before the controller publishes either terminal condition.
    deadline=$((SECONDS + 600))
    while (( (remaining = deadline - SECONDS) > 0 )); do
        conditions=$(kube get "$JOB" --request-timeout="${remaining}s" \
            -o 'jsonpath={.status.conditions[?(@.status=="True")].type}')
        case " $conditions " in
            *" Failed "*) echo "$JOB failed" >&2; return 1 ;;
            *" Complete "*) echo "$JOB completed"; return 0 ;;
        esac
        sleep 2
    done
    echo "Timed out waiting for $JOB to complete or fail" >&2
    return 1
}

wait_for_model() {
    local deadline=$((SECONDS + 600)) remaining
    # The frontend can pass its health check before it registers the model.
    while (( (remaining = deadline - SECONDS) > 0 )); do
        if curl -fsS --max-time "$((remaining < 10 ? remaining : 10))" "$url/models" |
            python3 -c '
import json, sys
try:
    models = json.load(sys.stdin)["data"]
    found = any(row["id"] == sys.argv[1] for row in models)
except (ValueError, KeyError, TypeError):
    sys.exit(1)
sys.exit(0 if found else 1)
' "$model"; then
            return 0
        fi
        kill -0 "$forward_pid" 2>/dev/null || { cat "$tmp/forward.log" >&2; return 1; }
        sleep 2
    done
    echo "Timed out waiting for $model in $url/models" >&2
    return 1
}

case "${1:-}" in
    download)
        run_job model-cache/model-download-gb300.yaml
        ;;
    smoke)
        : >"$tmp/forward.log"
        kubectl -n "$NAMESPACE" port-forward --address 127.0.0.1 "svc/$dgd-frontend" :8000 >"$tmp/forward.log" 2>&1 &
        forward_pid=$!
        for ((attempt=0; attempt<60; attempt++)); do
            port=$(sed -n 's/^Forwarding from 127\.0\.0\.1:\([0-9]*\) .*/\1/p' "$tmp/forward.log")
            [[ -n "$port" ]] && break
            kill -0 "$forward_pid" 2>/dev/null || break
            sleep 1
        done
        [[ -n "$port" ]] || { cat "$tmp/forward.log" >&2; exit 1; }
        url="http://127.0.0.1:$port/v1"
        wait_for_model
        curl -fsS --max-time 240 "$url/chat/completions" \
            -H 'Content-Type: application/json' \
            -d "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"What is two plus two?\"}],
                 \"max_tokens\":64,\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false}}"
        ;;
    benchmark)
        workers="nvidia.com/dynamo-graph-deployment-name=$dgd,nvidia.com/dynamo-component-type=worker"
        if [[ $(kube get pods -l "$workers" -o name | wc -l) -ne 2 ]]; then
            echo "Expected two TP4 worker pods for $dgd" >&2
            exit 1
        fi
        kube wait --for=condition=Ready pod -l "$workers" --timeout=10m
        python3 - "$trace" "$checksum" <<'PY'
import hashlib
import sys
from pathlib import Path

if hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest() != sys.argv[2]:
    sys.exit("Unexpected trace for this workload. Fetch the 15% JSONL with git lfs pull.")
PY
        gzip -nc "$trace" >"$tmp/trace.jsonl.gz"
        kube create configmap "nemotron-super-$profile-15pct" --from-file="$tmp/trace.jsonl.gz" \
            --dry-run=client -o yaml | kube apply --server-side -f -
        run_job "perf/gb300-$profile.yaml"
        ;;
    *)
        echo "Usage: bash gb300.sh {download|smoke|benchmark} [agentic|chat]" >&2
        exit 2
        ;;
esac
