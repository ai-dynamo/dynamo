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

# GPU-free checks for the verl trainer image, installed in it as
# /usr/local/bin/verl-dynamo-smoke. They need no GPU, model, network or cluster:
#
#   docker run --rm --shm-size=1g IMAGE verl-dynamo-smoke
#   docker run --rm --shm-size=1g --user 4321:0 IMAGE verl-dynamo-smoke   # any UID in group 0
#
# A failed hard check sets exit status 1; a failed soft check prints WARN.
# EXPECT_SM lists the GPU architectures the flash-attn wheel must contain
# (default: 90, the H100 build).

set -uo pipefail

VERL_DIR=/opt/verl
BUILD_INFO="${BUILD_INFO:-/opt/verl-dynamo/BUILD_INFO.json}"
PRESET="${PRESET:-dynamo_trainer_v1_colocate}"
export EXPECT_SM="${EXPECT_SM:-90}"
export RAY_USAGE_STATS_ENABLED=0
failures=0
warnings=0

# check NAME hard|soft COMMAND...: a PASS line shows the command's last output line.
check() {
    local name="$1" severity="$2" out rc
    shift 2
    out="$("$@" 2>&1)"
    rc=$?
    if [ "${rc}" -eq 0 ]; then
        printf 'PASS  %s%s\n' "${name}" "${out:+  [${out##*$'\n'}]}"
    elif [ "${severity}" = hard ]; then
        printf 'FAIL  %s\n' "${name}"
        printf '%s\n' "${out:-exit status ${rc}}" | tail -n 15 | sed 's/^/        /'
        failures=$((failures + 1))
    else
        printf 'WARN  %s\n' "${name}"
        printf '%s\n' "${out:-exit status ${rc}}" | tail -n 5 | sed 's/^/        /'
        warnings=$((warnings + 1))
    fi
}

# Runs Python from stdin. -I and an unset PYTHONPATH leave only what the image
# installs on sys.path, also for the Ray workers a check starts.
py() { env -u PYTHONPATH python3 -I - "$@"; }

writable() {
    local probe="$1/.verl-dynamo-smoke.$$"
    : >"${probe}" && rm -f "${probe}"
}

# sed reads all input, so the command never dies of SIGPIPE under pipefail.
first_line() { "$@" | sed -n 1p; }

echo "== image: uid=$(id -u) gid=$(id -g) HOME=${HOME} PWD=${PWD}"
check "TMPDIR is writable (Ray, etcd data, CUDA IPC sockets)" hard writable "${TMPDIR:-/tmp}"
check "HOME is writable (vLLM, Triton and FlashInfer caches)" hard writable "${HOME}"
check "working directory is writable (relative Hydra and checkpoint paths)" hard writable "${PWD}"
check "recipe preset ${PRESET}" hard test -r "${VERL_DIR}/recipe/dynamo/config/${PRESET}.yaml"
check "build record ${BUILD_INFO}" hard test -r "${BUILD_INFO}"

echo "== binaries"
check "etcd" hard first_line etcd --version
check "nats-server" hard nats-server --version
check "ray CLI" hard ray --version
check "git" soft git --version

echo "== Python packages"
check "installed versions match the build record" hard py "${BUILD_INFO}" <<'PY'
import importlib.metadata as md
import json
import sys

with open(sys.argv[1]) as f:
    want = json.load(f)["versions"]
got = {name: md.version(name) for name in want}
drift = {name: (got[name], want[name]) for name in want if got[name] != want[name]}
assert not drift, f"(installed, built) differ: {drift}"
print(", ".join(f"{name} {version}" for name, version in got.items()))
PY

check "accelerate initializes empty weights under transformers 5" hard py <<'PY'
import importlib.metadata as md

import torch
from accelerate import init_empty_weights

param = torch.nn.Parameter(torch.zeros(1))
param._is_hf_initialized = True
with init_empty_weights():
    torch.nn.Linear(1, 1).weight = param
print(f"accelerate {md.version('accelerate')}, transformers {md.version('transformers')}")
PY

check "dynamo.vllm.main has the functions verl-recipe patches" hard py <<'PY'
import ast
import importlib.util

origin = importlib.util.find_spec("dynamo.vllm.main").origin
with open(origin) as f:
    tree = ast.parse(f.read())
defs = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
missing = {"setup_vllm_engine", "worker"} - defs
assert not missing, f"{origin} lacks {sorted(missing)}"
print(origin)
PY

check "verl registers the dynamo rollout backend without PYTHONPATH" hard py "${VERL_DIR}" <<'PY'
import os
import sys

modules = os.environ.get("VERL_USE_EXTERNAL_MODULES", "")
assert "recipe.dynamo.register" in modules.split(","), f"VERL_USE_EXTERNAL_MODULES={modules!r}"
import verl
from verl.workers.rollout.base import _ROLLOUT_REGISTRY

assert verl.__file__.startswith(sys.argv[1] + "/"), verl.__file__
assert _ROLLOUT_REGISTRY.get(("dynamo", "async")) == "recipe.dynamo.dynamo_rollout.ServerAdapter"
print(f"verl at {os.path.dirname(verl.__file__)}")
PY

check "Hydra composes ${PRESET} with the example's overrides" hard py "${VERL_DIR}/recipe/dynamo/config" "${PRESET}" <<'PY'
import sys

from hydra import compose, initialize_config_dir

config_dir, preset = sys.argv[1:3]
overrides = [
    "algorithm.adv_estimator=grpo",
    "algorithm.use_kl_in_reward=False",
    "data.train_files=/data/gsm8k/train.parquet",
    "data.val_files=/data/gsm8k/test.parquet",
    "data.train_batch_size=64",
    "actor_rollout_ref.model.path=/data/models/Qwen2.5-7B-Instruct",
    "actor_rollout_ref.actor.ppo_mini_batch_size=16",
    "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4",
    "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8",
    "actor_rollout_ref.rollout.name=dynamo",
    "actor_rollout_ref.rollout.mode=async",
    "actor_rollout_ref.rollout.tensor_model_parallel_size=2",
    "actor_rollout_ref.rollout.calculate_log_probs=True",
    "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8",
    "++actor_rollout_ref.rollout.engine_kwargs.dynamo.router_mode=kv",
    "++actor_rollout_ref.rollout.engine_kwargs.dynamo.thunderagent.enabled=false",
    "++actor_rollout_ref.rollout.engine_kwargs.dynamo.request_engine_data=true",
    "++actor_rollout_ref.rollout.engine_kwargs.dynamo.request_completion_token_ids=true",
    "++actor_rollout_ref.rollout.engine_kwargs.dynamo.request_timeout_s=1800",
    "++actor_rollout_ref.rollout.engine_kwargs.dynamo.free_engine_on_train=true",
    "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_DYNAMO_LOG_DIR=/data/runs/verl-grpo/dynamo-logs",
    "trainer.logger=[console]",
    "trainer.n_gpus_per_node=8",
    "trainer.nnodes=1",
    "trainer.default_local_dir=/data/runs/verl-grpo/checkpoints",
    "trainer.rollout_data_dir=/data/runs/verl-grpo/rollouts",
    "trainer.validation_data_dir=/data/runs/verl-grpo/validation",
]
with initialize_config_dir(config_dir=config_dir, version_base=None):
    cfg = compose(config_name=preset, overrides=overrides)
rollout = cfg.actor_rollout_ref.rollout
assert rollout.name == "dynamo", rollout.name
assert rollout.engine_kwargs.dynamo.router_mode == "kv", rollout.engine_kwargs.dynamo.router_mode
assert list(cfg.trainer.logger) == ["console"], cfg.trainer.logger
env_vars = cfg.ray_kwargs.ray_init.runtime_env.env_vars
assert env_vars.VERL_USE_EXTERNAL_MODULES == "recipe.dynamo.register", env_vars
print(f"use_v1={cfg.trainer.get('use_v1')}, {len(overrides)} overrides")
PY

check "flash-attn has SASS for sm_${EXPECT_SM}" hard py <<'PY'
import importlib.util
import os
import re
import subprocess

spec = importlib.util.find_spec("flash_attn_2_cuda")
assert spec, "flash-attn is not installed (no flash_attn_2_cuda module)"
so = spec.origin
listing = subprocess.run(
    ["/usr/local/cuda/bin/cuobjdump", "--list-elf", so], capture_output=True, text=True, check=True
).stdout
have = set(re.findall(r"sm_(\d+)", listing))
want = set(os.environ["EXPECT_SM"].replace(";", " ").replace(",", " ").split())
assert want <= have, f"no sm_{sorted(want - have)} in {so} (has {sorted(have)}); the wheel has no PTX fallback"
print(f"{os.path.basename(so)}: sm_{','.join(sorted(have, key=int))}")
PY

check "flash-attn imports (can need a GPU driver)" soft py <<'PY'
import torch  # noqa: F401  (loads the libraries the extension links against)
import flash_attn

print(f"flash-attn {flash_attn.__version__}")
PY

# The engine side, which the registration above does not import: vLLM, the
# Dynamo worker the recipe patches, and the recipe's rollout modules.
check "vLLM and the recipe's rollout modules import (can need a GPU driver)" soft py <<'PY'
import importlib

from vllm import SamplingParams  # noqa: F401

modules = ("dynamo.vllm.main", "recipe.dynamo.dynamo_rollout", "recipe.dynamo.dynamo_vllm_rollout")
for name in modules:
    importlib.import_module(name)
print(", ".join(modules))
PY

check "PyTorch loads the NCCL of the nvidia-nccl-cu13 wheel" soft py <<'PY'
import ctypes
import importlib.metadata as md

import torch  # noqa: F401  (loads libnccl)

with open("/proc/self/maps") as maps:
    paths = sorted({line.split()[-1] for line in maps if "libnccl.so" in line})
assert len(paths) == 1, f"expected one loaded libnccl, found {paths}"
code = ctypes.c_int()
assert ctypes.CDLL(paths[0]).ncclGetVersion(ctypes.byref(code)) == 0, "ncclGetVersion failed"
loaded = f"{code.value // 10000}.{code.value % 10000 // 100}.{code.value % 100}"
wheel = md.version("nvidia-nccl-cu13")
assert loaded == wheel, f"loaded NCCL {loaded} from {paths[0]}, nvidia-nccl-cu13 is {wheel}"
print(f"NCCL {loaded} from {paths[0]}")
PY

echo "== Ray"
check "a local Ray worker imports the recipe without PYTHONPATH" hard py "${BUILD_INFO}" <<'PY'
import json
import sys

import ray

with open(sys.argv[1]) as f:
    built = json.load(f)["versions"]["ray"]
assert ray.__version__ == built, f"ray {ray.__version__}, build record says {built}"
ray.init(num_cpus=2, num_gpus=0, include_dashboard=False, object_store_memory=100 * 1024**2, log_to_driver=False)


@ray.remote
def probe():
    import importlib
    import os

    importlib.import_module("recipe.dynamo.register")
    return os.environ.get("VERL_USE_EXTERNAL_MODULES"), os.environ.get("PYTHONUNBUFFERED")


try:
    modules, unbuffered = ray.get(probe.remote(), timeout=180)
finally:
    ray.shutdown()
assert modules and "recipe.dynamo.register" in modules.split(","), f"worker VERL_USE_EXTERNAL_MODULES={modules!r}"
print(f"ray {ray.__version__}; worker VERL_USE_EXTERNAL_MODULES={modules} PYTHONUNBUFFERED={unbuffered}")
PY

echo "== ${failures} failed, ${warnings} warnings"
[ "${failures}" -eq 0 ]
