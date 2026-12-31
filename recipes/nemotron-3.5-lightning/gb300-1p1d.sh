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

cd "$(dirname "$0")"
: "${NAMESPACE:?Set NAMESPACE to the recipe namespace}"
dgd=vllm-disagg-gb300-dspark-bf16

kube() {
    kubectl -n "$NAMESPACE" "$@"
}

run_job() {
    local job state deadline
    job=$(kube create -f "$1" -o name)
    echo "Waiting for $job. To follow live, run kubectl -n $NAMESPACE logs -f $job"
    deadline=$((SECONDS + 11100))
    while (( SECONDS < deadline )); do
        if ! state=$(kube --request-timeout=30s get "$job" \
            -o 'jsonpath={range .status.conditions[?(@.status=="True")]}{.type}{" "}{end}'); then
            echo "Retrying status check for $job" >&2
            sleep 5
            continue
        fi
        case "$state" in
            *Failed*) kube logs "$job" || true; return 1 ;;
            *Complete*) kube logs "$job"; return ;;
        esac
        sleep 5
    done
    echo "$job did not finish in time" >&2
    kube describe "$job" >&2
    return 1
}

pod_field() {
    local selector="nvidia.com/dynamo-graph-deployment-name=$dgd,nvidia.com/dynamo-component-type=$1"
    local value
    value=$(kube get pods -l "$selector" -o "jsonpath={.items[*].$2}")
    if [[ -z "$value" || "$value" == *" "* ]]; then
        echo "Expected exactly one $1 Pod with $2. Check $dgd readiness." >&2
        return 1
    fi
    echo "$value"
}

case "${1:-}" in
    download) run_job model-cache/model-download-gb300-1p1d.yaml; exit ;;
    smoke|benchmark) ;;
    *) echo "Usage: $0 download|smoke|benchmark" >&2; exit 2 ;;
esac

kube wait --for=condition=Ready "dgd/$dgd" --timeout=7200s
prefill=$(pod_field prefill status.podIP)
decode=$(pod_field decode status.podIP)
prefill_node=$(pod_field prefill spec.nodeName)
decode_node=$(pod_field decode spec.nodeName)
if [[ "$prefill_node" == "$decode_node" ]]; then
    echo "Place the prefill and decode workers on distinct GB300 nodes." >&2
    exit 1
fi

if [[ "$1" == smoke ]]; then
    frontend=$(pod_field frontend metadata.name)
    kube exec -i "$frontend" -c main -- python3 -u - "$prefill" "$decode" < perf/gb300_1p1d.py
    exit
fi

concurrency=${CONCURRENCY:-200}
if [[ ! "$concurrency" =~ ^[1-9][0-9]{0,2}$ ]] || (( concurrency > 512 )); then
    echo "CONCURRENCY must be between 1 and 512" >&2
    exit 2
fi
trace=perf/traces/64k_400_90kv_agent_new_noschedule_short_15perc.jsonl
if [[ $(wc -c < "$trace") -ne 2722326 ]]; then
    echo "Fetch the agentic trace with Git LFS before benchmarking." >&2
    exit 1
fi
tmp=$(mktemp -d)
trap 'rm -f "$tmp/trace.gz"; rmdir "$tmp"' EXIT
gzip -nc "$trace" > "$tmp/trace.gz"
# Content-addressed inputs keep a second invocation from changing a running Job.
inputs=$(kube create configmap lightning-1p1d-input --append-hash \
    --from-file=benchmark.py=perf/gb300_1p1d.py --from-file="$tmp/trace.gz" \
    --from-literal=workers="$prefill $decode" --from-literal=concurrency="$concurrency" \
    --dry-run=client -o yaml | kube apply --server-side -f - -o jsonpath='{.metadata.name}')
echo "Benchmark inputs: $inputs"
sed "s/name: lightning-1p1d-input$/name: $inputs/" perf/benchmark-gb300-1p1d.yaml | run_job -
