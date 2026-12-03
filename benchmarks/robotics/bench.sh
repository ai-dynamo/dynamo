#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    cat <<'HELP'
bench.sh [--envs 1 2 4] [--steps 96] [--seed 0] [--control-hz 15]
         [--no-warmup] [--timeout 600] [--output NEW_DIRECTORY]

Starts Cosmos3 Edge-DROID and a Dynamo frontend, runs one Panda Lift episode per
environment at each concurrency level, and writes summary.json and per-env traces.
Set POLICY_GPU and RENDER_GPU to select devices, or BENCH_ENDPOINT to use a running stack.
HELP
    exit 0
fi

root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
cache=${BENCH_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/dynamo-edge-bench}
mkdir -p "$cache"
robolab=${ROBOLAB_DIR:-$cache/RoboLab}
client=${CLIENT_VENV:-$cache/client}
robolab_rev=dc3383888b7279b4256312268a35a5f9046c44d3
cosmos_rev=ef8a399c48c2e04d070e23d62c1287bfaa4b677b

if [[ -z ${ROBOLAB_DIR:-} || ! -e $robolab ]]; then
    [[ -d $robolab/.git ]] || git init -q "$robolab"
    if ! git -C "$robolab" rev-parse --verify HEAD >/dev/null 2>&1; then
        git -C "$robolab" fetch --depth 1 https://github.com/NVlabs/RoboLab.git "$robolab_rev"
        GIT_LFS_SKIP_SMUDGE=1 git -C "$robolab" checkout -q --detach FETCH_HEAD
    fi
fi
export ROBOLAB_REVISION
ROBOLAB_REVISION=$(git -C "$robolab" rev-parse HEAD)
[[ $ROBOLAB_REVISION == "$robolab_rev" ]] || { echo "Expected RoboLab $robolab_rev in $robolab" >&2; exit 1; }
[[ -x $client/bin/python ]] || uv venv --python 3.12 "$client"
uv pip install --python "$client/bin/python" robosuite==1.5.2 mujoco==3.3.7 numpy==1.26.4 \
    websockets==17.4 msgpack==1.2.4 pillow==13.0.0
uv pip install --python "$client/bin/python" 'torch==2.7.0+cpu' --index-url https://download.pytorch.org/whl/cpu
export PYTHONPATH="$robolab${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=${RENDER_GPU:-0}

if [[ -z ${BENCH_ENDPOINT:-} ]]; then
    export COSMOS_IMAGE=${COSMOS_IMAGE:-cosmos-framework:edge-${cosmos_rev:0:8}}
    export FRONTEND_IMAGE=${FRONTEND_IMAGE:-nvcr.io/nvidia/ai-dynamo/dynamo-frontend-nightly:latest}
    export FRONTEND_PORT=${FRONTEND_PORT:-8000}
    docker pull "$FRONTEND_IMAGE"
    help=$(docker run --rm --entrypoint python3 "$FRONTEND_IMAGE" -m dynamo.frontend --help)
    if [[ -z ${DYNAMO_RUNTIME_WHEEL:-} ]] && grep -Eq -- '--direct-backend [^}]*openpi[,}]' <<<"$help"; then
        export PR_RUNTIME=/dev/null FRONTEND_RUNTIME=stock-nightly
    else
        if [[ -z ${DYNAMO_RUNTIME_WHEEL:-} ]]; then
            # Build once per source tree on a host with Dynamo's Rust build dependencies.
            wheel_dir="$cache/wheels/$(git rev-parse HEAD:lib)"
            mkdir -p "$wheel_dir"
            wheels=("$wheel_dir"/ai_dynamo_runtime-*.whl)
            if [[ ! -f ${wheels[0]} ]]; then
                uvx --from 'maturin[patchelf]>=1,<2' maturin build --release \
                    --manifest-path lib/bindings/python/Cargo.toml --interpreter "$client/bin/python" --out "$wheel_dir"
                wheels=("$wheel_dir"/ai_dynamo_runtime-*.whl)
            fi
            DYNAMO_RUNTIME_WHEEL=${wheels[0]}
        fi
        export PR_RUNTIME FRONTEND_RUNTIME
        PR_RUNTIME=$(realpath -e "$DYNAMO_RUNTIME_WHEEL")
        FRONTEND_RUNTIME="PR-19998 wheel $(sha256sum "$PR_RUNTIME" | cut -d' ' -f1)"
    fi
    if ! docker image inspect "$COSMOS_IMAGE" >/dev/null 2>&1; then
        docker build --build-arg INSTALL_APEX=0 \
            -t "$COSMOS_IMAGE" "https://github.com/NVIDIA/cosmos-framework.git#$cosmos_rev"
    fi
    compose=(docker compose -f benchmarks/robotics/compose.yaml -p "edge-bench-$$")
    cleanup() {
        status=$?
        if ((status)); then "${compose[@]}" logs --tail 60 >&2 || true; fi
        "${compose[@]}" down >&2 || true
    }
    trap cleanup EXIT
    "${compose[@]}" up -d --wait --wait-timeout 3600
    export FRONTEND_IMAGE_ID COSMOS_IMAGE_ID
    FRONTEND_IMAGE_ID=$(docker image inspect "$FRONTEND_IMAGE" --format '{{.Id}}')
    COSMOS_IMAGE_ID=$(docker image inspect "$COSMOS_IMAGE" --format '{{.Id}}')
    BENCH_ENDPOINT="ws://127.0.0.1:$FRONTEND_PORT/v1/realtime/robot/openpi?model=nvidia%2FCosmos3-Edge-Policy-DROID"
fi
"$client/bin/python" -m benchmarks.robotics.benchmark --endpoint "$BENCH_ENDPOINT" "$@"
