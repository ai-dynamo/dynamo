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
: "${NAMESPACE:?Set NAMESPACE to the GLM-5.3-Flash namespace}"
dgd=glm53-flash-sglang-disagg-gb300

kube() {
    kubectl -n "$NAMESPACE" "$@"
}

job_logs() {
    kube logs -l "job-name=${1##*/}" --prefix --tail=-1
}

# A short Job can finish before the first Pod readiness check.
wait_job() {
    local job=$1 deadline=$((SECONDS + 21900)) state failures=0
    echo "Waiting for $job to finish before reading its logs"
    while ((SECONDS < deadline)); do
        if state=$(kube --request-timeout=30s get "$job" \
            -o 'jsonpath={range .status.conditions[?(@.status=="True")]}{.type}{" "}{end}' 2>&1); then
            failures=0
            case "$state" in
                *Failed*) job_logs "$job" >&2 || true; return 1 ;;
                *Complete*) job_logs "$job"; return ;;
            esac
        else
            printf '%s\n' "$state" >&2
            case "$state" in
                *Forbidden*|*Unauthorized*|*NotFound*|*"must be logged in"*) return 1 ;;
            esac
            failures=$((failures + 1))
            if ((failures >= 5)); then
                echo "Could not read $job after $failures consecutive attempts" >&2
                return 1
            fi
        fi
        sleep 5
    done
    echo "Timed out waiting for $job" >&2
    kube describe "$job" >&2 || true
    return 1
}

case "${1:-}" in
    download)
        job=$(kube create -f model-download.yaml -o name)
        wait_job "$job"
        exit
        ;;
    smoke|benchmark) ;;
    *) echo "Usage: $0 download|smoke|benchmark" >&2; exit 2 ;;
esac

kube wait --for=condition=Ready "dgd/$dgd" --timeout=7200s
selector="nvidia.com/dynamo-graph-deployment-name=$dgd"
ready_pods() {
    local role=$1 expected=$2 rows
    rows=$(kube get pods -l "$selector,nvidia.com/dynamo-component-type=$role" \
        --field-selector=status.phase=Running \
        -o 'jsonpath={range .items[*]}{.metadata.name}{" "}{.spec.nodeName}{" "}{.status.conditions[?(@.type=="Ready")].status}{" "}{.metadata.deletionTimestamp}{"\n"}{end}')
    awk -v n="$expected" -v role="$role" '
        NF == 3 && $3 == "True" { print $1, $2; count++ }
        END {
            if (count != n) {
                print "Expected " n " ready " role " Pod(s)" > "/dev/stderr"
                exit 1
            }
        }
    ' <<< "$rows"
}
prefill=$(ready_pods prefill 2)
decode=$(ready_pods decode 1)
frontend=$(ready_pods frontend 1)
if [[ $(printf '%s\n' "$prefill" "$decode" | awk '{print $2}' | sort -u | wc -l) -ne 3 ]]; then
    echo "Place each TP4 worker on its own GB300 node in one NVLink domain" >&2
    exit 1
fi

if [[ "$1" == smoke ]]; then
    frontend=${frontend%% *}
    kube exec -i "$frontend" -c main -- python3 - <<'PY'
import json
import time
import urllib.error
import urllib.request
import uuid

# Worker readiness can precede model discovery at the frontend.
model = "RadixArk/GLM-5.3-Flash-NVFP4"
deadline = time.monotonic() + 300
while time.monotonic() < deadline:
    try:
        with urllib.request.urlopen("http://localhost:8000/v1/models", timeout=5) as response:
            if any(row["id"] == model for row in json.load(response)["data"]):
                break
    except (urllib.error.URLError, TimeoutError):
        pass
    time.sleep(2)
else:
    raise SystemExit(f"Timed out waiting for {model} at the frontend")

prefix = str(uuid.uuid4()) + " The river flows through a quiet valley." * 1024
body = {
    "model": model,
    "messages": [{"role": "user", "content": prefix + "\nWhich word names the waterway?"}],
    "temperature": 0,
    "max_tokens": 128,
}
request = urllib.request.Request(
    "http://localhost:8000/v1/chat/completions",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json"},
)


def complete(*, wait_for_router):
    # The model can appear before the prefill router has bound its workers.
    deadline = time.monotonic() + 300
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            with urllib.request.urlopen(request, timeout=remaining) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code != 503 or not wait_for_router:
                raise
            exc.close()
            time.sleep(min(2, remaining))
    raise SystemExit("Timed out waiting for the prefill router")


for i in range(2):
    result = complete(wait_for_router=(i == 0))
    message = result["choices"][0]["message"]
    if not any(message.get(k) for k in ("content", "reasoning", "reasoning_content")):
        raise SystemExit("Empty completion")
    print(result["model"], result["usage"])
PY
    exit
fi

trace=64k_400_90kv_agent_new_noschedule_short_15perc.jsonl
file="../../../kimi-k2.6/perf/traces/$trace"
digest=f20d3f2bc83dd1306cda659fbe34e7c4d85ca5497626c98bc0b1c4d2211379d0
if [[ $(wc -c < "$file") -ne 2722326 ]]; then
    echo "Fetch the agentic trace with Git LFS" >&2
    exit 1
fi
helper=glm53-perf-helper
kube create -f perf/helper.yaml
kube wait --for=condition=Ready "pod/$helper" --timeout=600s
kube exec "$helper" -- mkdir -p /model-cache/traces
kube cp "$file" "$helper:/model-cache/traces/$trace"
echo "$digest  /model-cache/traces/$trace" | kube exec -i "$helper" -- sha256sum -c -
kube create -k perf
wait_job job/glm53-flash-bench
pod_uid=$(kube get pods -l job-name=glm53-flash-bench -o 'jsonpath={.items[0].metadata.uid}')
echo "Results on shared-model-cache in aiperf-artifacts/gb300-sglang-pd-c128-$pod_uid"
