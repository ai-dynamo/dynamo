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

# Ray job entrypoint for Slime with the Dynamo-managed SGLang worker set.
#
# It runs on the Ray head as the job driver:
#   bash /opt/dynamo/rl/slime/rayjob-entrypoint.sh <Slime training arguments>
# It changes to SLIME_HOME, sources the Slime model script, waits until every
# engine and the Dynamo frontend pass their health checks, and then runs
# launch-slime.sh with the model arguments followed by its own arguments.
#
#   SLIME_HOME               Slime source tree. Required; the trainer image sets
#                            /root/slime.
#   SLIME_MODEL_ARGS_SCRIPT  Optional script that defines the MODEL_ARGS array,
#                            such as scripts/models/qwen3-0.6B.sh. A relative
#                            path is resolved against SLIME_HOME.
#   DYNAMO_ENGINE_ADDRS      Space-separated host:port of each engine's native
#                            SGLang API.
#   DYNAMO_ROLLOUT_URL       Base URL of the Dynamo frontend.
#   DYNAMO_READY_TIMEOUT     Seconds to wait in total for the health checks
#                            (default 600). 0 skips the checks.
#
# DYNAMO_ENGINE_ADDRS and DYNAMO_ROLLOUT_URL default to the example worker set,
# as in launch-slime.sh. Ray workers do not inherit this shell's environment,
# so also set DYNAMO_ROLLOUT_URL in the Ray job's runtime environment.

set -euo pipefail

: "${SLIME_HOME:?Set SLIME_HOME to the Slime source tree}"
: "${DYNAMO_ENGINE_ADDRS:=slime-sglang-engine-0:30000 slime-sglang-engine-1:30000}"
: "${DYNAMO_ROLLOUT_URL:=http://slime-sglang-rollout:8000}"
: "${DYNAMO_READY_TIMEOUT:=600}"
export SLIME_HOME DYNAMO_ENGINE_ADDRS DYNAMO_ROLLOUT_URL

if [[ ! "${DYNAMO_READY_TIMEOUT}" =~ ^(0|[1-9][0-9]*)$ ]]; then
    echo "DYNAMO_READY_TIMEOUT must be a whole number of seconds, not '${DYNAMO_READY_TIMEOUT}'" >&2
    exit 1
fi

# Resolve this directory before changing to SLIME_HOME, so that a relative
# invocation path still finds launch-slime.sh. The lowercase name keeps the
# sourced model script from overwriting it.
adapter_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SLIME_HOME}"

MODEL_ARGS=()
if [[ -n "${SLIME_MODEL_ARGS_SCRIPT:-}" ]]; then
    model_args_script="${SLIME_MODEL_ARGS_SCRIPT}"
    if [[ "${model_args_script}" != /* ]]; then
        model_args_script="${SLIME_HOME}/${model_args_script}"
    fi
    if [[ ! -f "${model_args_script}" ]]; then
        echo "SLIME_MODEL_ARGS_SCRIPT does not exist: ${model_args_script}" >&2
        exit 1
    fi
    # shellcheck source=/dev/null
    source "${model_args_script}"
fi

POLL_SECONDS=5
deadline=$((SECONDS + DYNAMO_READY_TIMEOUT))

# Poll a URL until it returns a 2xx status. Give up rather than sleep past the
# deadline, and report the last curl error.
wait_ready() {
    local url="$1"
    local error
    echo "Waiting for ${url}"
    until error="$(curl --silent --show-error --fail --output /dev/null --max-time 10 "${url}" 2>&1)"; do
        if ((SECONDS + POLL_SECONDS > deadline)); then
            echo "Not ready after ${DYNAMO_READY_TIMEOUT}s: ${url}: ${error}" >&2
            return 1
        fi
        sleep "${POLL_SECONDS}"
    done
    echo "Ready: ${url}"
}

if ((DYNAMO_READY_TIMEOUT > 0)); then
    if ! command -v curl >/dev/null; then
        echo "The health checks need curl. Set DYNAMO_READY_TIMEOUT=0 to skip them." >&2
        exit 1
    fi
    read -r -a engine_addrs <<<"${DYNAMO_ENGINE_ADDRS}"
    for addr in "${engine_addrs[@]}"; do
        wait_ready "http://${addr}/health_generate"
    done
    wait_ready "${DYNAMO_ROLLOUT_URL%/}/health"
fi

exec bash "${adapter_dir}/launch-slime.sh" "${MODEL_ARGS[@]}" "$@"
