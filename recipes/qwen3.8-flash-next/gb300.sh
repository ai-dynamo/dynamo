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

: "${NAMESPACE:?Export the Qwen3.8-Flash-Next namespace first}"
cd "$(dirname "$0")"
dgd=qwen38fn-gb300-agg
kube() { kubectl -n "$NAMESPACE" "$@"; }

run_job() {
    local job state phase ready conditions deadline
    job=$(kube create -f "$1" -o name)
    echo "Created $job"
    # A short Job may finish before the first Ready observation.
    deadline=$((SECONDS + 600))
    while (( SECONDS < deadline )); do
        state=$(kube get pods -l "job-name=${job##*/}" --request-timeout=15s \
            -o 'jsonpath={range .items[*]}{.status.phase}{" "}{.status.conditions[?(@.type=="Ready")].status}{end}')
        read -r phase ready <<<"$state"
        if [[ $phase == Succeeded || $phase == Failed ]]; then
            kube logs "$job"
            break
        elif [[ $ready == True ]]; then
            kube logs -f "$job"
            break
        fi
        sleep 2
    done
    if [[ ${ready:-} != True && ${phase:-} != Succeeded && ${phase:-} != Failed ]]; then
        echo "No ready or finished pod for $job within 600 seconds" >&2
        return 1
    fi
    # The log stream can close before the Job controller records the outcome.
    deadline=$((SECONDS + 600))
    while (( SECONDS < deadline )); do
        conditions=$(kube get "$job" --request-timeout=15s \
            -o 'jsonpath={.status.conditions[?(@.status=="True")].type}')
        case " $conditions " in
            *" Failed "*) echo "$job failed" >&2; return 1 ;;
            *" Complete "*) echo "$job completed"; return 0 ;;
        esac
        sleep 2
    done
    echo "Timed out waiting for $job after log collection" >&2
    return 1
}

case "${1:-}" in
    download)
        run_job model-cache/model-download-gb300.yaml
        ;;
    smoke)
        frontend=$(kube get pods -l "nvidia.com/dynamo-graph-deployment-name=$dgd,nvidia.com/dynamo-component-type=frontend" -o name)
        kube exec -i "$frontend" -c main -- python3 - <<'PY'
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

base = "http://127.0.0.1:8000/v1/"
model = "Inferact/Qwen3.8-Flash-Next-NVFP4"
deadline = time.monotonic() + 600
while time.monotonic() < deadline:
    try:
        with urllib.request.urlopen(base + "models", timeout=10) as response:
            if model in [entry["id"] for entry in json.load(response)["data"]]:
                break
    except (OSError, ValueError):
        pass
    time.sleep(2)
else:
    raise TimeoutError(f"{model} was not registered")


def smoke(word):
    prompt = "Use this input as context. " + word * 51200 + " Say OK."
    body = dict(model=model, messages=[dict(role="user", content=prompt)], temperature=0,
                max_tokens=4, ignore_eos=True, stream=True, stream_options=dict(include_usage=True))
    request = urllib.request.Request(base + "chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    usage, output, done = {}, False, False
    with urllib.request.urlopen(request, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line[6:].strip() == b"[DONE]":
                done = True
                break
            chunk = json.loads(line[6:])
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                output |= any(delta.get(k) for k in ("content", "reasoning", "reasoning_content"))
    if not done or not output or usage.get("completion_tokens") != 4:
        raise RuntimeError(f"Incomplete streaming response: {usage}")
    return usage["prompt_tokens_details"]["cached_tokens"]


words = (" green", " orange")
with ThreadPoolExecutor(2) as pool:
    print("First pass cached tokens:", list(pool.map(smoke, words)))

# The frontend can receive a worker's KV events after the first stream finishes.
cached = [0] * len(words)
for attempt in range(6):
    if attempt:
        time.sleep(2)
    for i, word in enumerate(words):
        if cached[i] <= 0:
            cached[i] = smoke(word)
    print("Repeat cached tokens:", cached)
    if all(count > 0 for count in cached):
        break
else:
    raise RuntimeError(f"Expected prefix reuse on both repeats, got {cached}")
PY
        ;;
    benchmark)
        trace=perf/traces/64k_400_90kv_agent_new_noschedule_short_15perc.jsonl
        python3 - "$trace" <<'PY'
import hashlib
import sys
from pathlib import Path

if hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest() != "f20d3f2bc83dd1306cda659fbe34e7c4d85ca5497626c98bc0b1c4d2211379d0":
    sys.exit("Unexpected 15% agentic trace. Fetch the JSONL with git lfs pull.")
PY
        gzip -nc "$trace" | kube create configmap qwen38fn-gb300-trace \
            --from-file=trace.jsonl.gz=/dev/stdin --dry-run=client -o yaml | kube apply --server-side -f -
        run_job perf/gb300.yaml
        ;;
    *)
        echo "Usage: bash gb300.sh {download|smoke|benchmark}" >&2
        exit 2
        ;;
esac
