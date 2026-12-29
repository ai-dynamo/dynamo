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

FRONTEND="vllm-agg-gb300-${1:-}-bf16-frontend"
case "${1:-}" in
  dspark) CONCURRENCY=${CONCURRENCY:-152} ;;
  mtp) CONCURRENCY=${CONCURRENCY:-208} ;;
  trt-mtp)
    CONCURRENCY=${CONCURRENCY:-64}
    FRONTEND=trtllm-agg-gb300-mtp-bf16-frontend
    ;;
  trt-base)
    CONCURRENCY=${CONCURRENCY:-64}
    FRONTEND=trtllm-agg-gb300-bf16-frontend
    ;;
  *) echo "Usage: $0 dspark|mtp|trt-mtp|trt-base" >&2; exit 2 ;;
esac

if ! [[ "$CONCURRENCY" =~ ^[1-9][0-9]*$ ]]; then
  echo "CONCURRENCY must be a positive integer" >&2
  exit 2
fi

# Match the client process counts used for the measured replays.
case "$1/$CONCURRENCY" in
  dspark/152|dspark/160|mtp/200|mtp/208|mtp/216) WORKERS_MAX=96 ;;
  *) WORKERS_MAX="$CONCURRENCY" ;;
esac

MODEL=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
URL="${URL:-http://${FRONTEND}:8000}"
TRACE_FILE="$(dirname "$0")/traces/64k_400_90kv_agent_new_noschedule_short_15perc.jsonl"

python3 - "${TRACE_FILE}" <<'PYTHON'
import hashlib
import sys
from importlib.metadata import version
from pathlib import Path

if version("aiperf") != "0.12.0":
    sys.exit("Install aiperf==0.12.0 to reproduce the GB300 results.")
trace = Path(sys.argv[1]).read_bytes()
if hashlib.sha256(trace).hexdigest() != "f20d3f2bc83dd1306cda659fbe34e7c4d85ca5497626c98bc0b1c4d2211379d0":
    sys.exit("Unexpected trace. Fetch the Kimi K2.6 trace with Git LFS.")
PYTHON

RESULT_DIR="${RESULT_DIR:-$(mktemp -d "gb300-$1-$CONCURRENCY-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")}"
mkdir -p "${RESULT_DIR}"
run_profile() {
  local request_count="$1"
  local output_dir="$2"
  aiperf profile \
    --model "${MODEL}" \
    --url "${URL}" \
    --endpoint-type chat \
    --streaming \
    --input-file "${TRACE_FILE}" \
    --custom-dataset-type mooncake_trace \
    --concurrency "${CONCURRENCY}" \
    --request-count "${request_count}" \
    --no-allow-dataset-wrap \
    --use-server-token-count \
    --extra-inputs ignore_eos:true \
    --tokenizer-trust-remote-code \
    --random-seed 42 \
    --request-timeout-seconds 1200 \
    --workers-max "${WORKERS_MAX}" \
    --output-artifact-dir "${output_dir}" \
    --ui simple
}

for warmup in 1 2; do
  run_profile "${CONCURRENCY}" "${RESULT_DIR}/warmup-${warmup}"
done
run_profile 3541 "${RESULT_DIR}/main"

python3 - "${RESULT_DIR}/main/profile_export_aiperf.json" <<'PYTHON'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text())
valid = int(report["request_count"]["avg"])
errors = int(report.get("error_request_count", {"avg": 0})["avg"])
if valid + errors != 3541:
    sys.exit(f"Incomplete replay ({valid} valid, {errors} errors)")
ttft = report["time_to_first_token"]["p50"]
user = report["output_token_throughput_per_user"]["p50"]
system = report["output_token_throughput"]["avg"]  # One GPU per worker.
ratio = system / report["input_config"]["phases"][0]["concurrency"]
print(f"{valid} valid, {errors} errors, TTFT p50 {ttft:.2f} ms, "
      f"{user:.2f} tok/s/user p50, {ratio:.2f} tok/s per concurrent request, {system:.2f} output tok/s/GPU")
print("Both targets met" if ttft < 5000 and user >= 50 else "Missed a target")
PYTHON
