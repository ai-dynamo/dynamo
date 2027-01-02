# syntax=docker/dockerfile:1.10.0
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

# verl trainer image for the Dynamo RL examples. It layers verl, the
# verl-recipe Dynamo rollout backend, Ray, TransferQueue, flash-attn and an
# accelerate fix onto the published Dynamo vLLM runtime image, so Ray pods
# install nothing when they start.
#
# Build context: examples/rl/verl. Build with container/build.sh, or with
# docker buildx directly; BuildKit is required. Stages:
#   fa-build    compiles flash-attn against the base image's PyTorch (default)
#   fa-url      downloads a prebuilt wheel, verified by sha256
#   fa-context  takes the wheel from --build-context fa-prebuilt=<dir>
#   fa-export   only the selected wheel, for --target fa-export --output type=local
#   runtime     the trainer image (the default target)

# Dynamo 1.5.1 ships vLLM 0.28.0 and PyTorch 2.13.0+cu130, the vLLM version
# verl-recipe tests. Dynamo 1.6.x ships vLLM 0.31.0, and from vLLM 0.29.0 on,
# policy updates fail for tied-embedding models with the verl commit the
# recipe pins. Tag for readers, digest of the multi-arch index for builds.
ARG DYNAMO_IMAGE=nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.5.1@sha256:2b224a823d52a198ec0eeb0e3e4f5cf26cd8a7fc2e9812ee16204b6b1e974870
# Where the flash-attn wheel comes from: build | url | context.
ARG FLASH_ATTN_SOURCE=build
# Commit of the Dynamo repository that holds these files, for the OCI revision
# label. The base image sets an environment variable with the same name for its
# own Dynamo 1.5.1 commit, so the stages read the value as IMAGE_REVISION.
ARG DYNAMO_COMMIT_SHA=unknown
ARG IMAGE_REVISION=${DYNAMO_COMMIT_SHA}

#############################################################################
# flash-attn option "build": compile against the base image's own PyTorch
#############################################################################
FROM ${DYNAMO_IMAGE} AS fa-build
ARG FLASH_ATTN_VERSION=2.8.3.post1
# sha256 of flash_attn-${FLASH_ATTN_VERSION}.tar.gz, the only file PyPI has for
# that version. Change it together with FLASH_ATTN_VERSION.
ARG FLASH_ATTN_SDIST_SHA256=55d5103ed846da8b56e0797acf4bde07dee4b1c7e8907fcfc6699c203030c348
# GPU architectures, separated by ";": 90 is H100 and H200. Add 80 (A100),
# 100 (B200) or 120 for other GPUs. The wheel carries no PTX, so it cannot run
# on an architecture missing here, and each one adds a full compile pass.
ARG FLASH_ATTN_CUDA_ARCHS=90
# Parallel compile jobs. flash-attn's build budgets up to about 9 GB of RAM per
# job, so use about the smaller of the vCPU count and the builder's RAM in GB / 9.
ARG MAX_JOBS=8
ARG NVCC_THREADS=2
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
# Root, numeric. This stage only produces /wheels and never runs as an image.
# hadolint ignore=DL3002
USER 0
# The base has nvcc and the cuBLAS and cuRAND headers, but not the cuSPARSE
# and cuSOLVER headers that PyTorch's CUDA headers include.
# hadolint ignore=DL3008
RUN cuda_dash="$(echo "${CUDA_VERSION}" | cut -d. -f1,2 | tr . -)" \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
        "cuda-libraries-dev-${cuda_dash}" "cuda-cudart-dev-${cuda_dash}" \
 && rm -rf /var/lib/apt/lists/*
# TORCH_CUDA_ARCH_LIST is derived here rather than declared as an ARG, because
# the base image sets it as an environment variable. pip's wheel cache is keyed
# by the sdist and not by the architectures, hence --no-cache-dir. The hash
# puts pip wheel in hash-checking mode, so it builds only the published
# flash-attn sdist.
# hadolint ignore=DL3013
RUN --mount=type=tmpfs,target=/tmp/build-home \
    export HOME=/tmp/build-home PIP_ROOT_USER_ACTION=ignore PIP_DISABLE_PIP_VERSION_CHECK=1 \
 && python3 -m pip install --no-cache-dir ninja packaging psutil einops wheel \
 && ninja --version \
 && torch_archs="$(echo "${FLASH_ATTN_CUDA_ARCHS}" | sed -E 's/([0-9]+)([0-9])/\1.\2/g')" \
 && echo "flash-attn==${FLASH_ATTN_VERSION} --hash=sha256:${FLASH_ATTN_SDIST_SHA256}" > "${HOME}/flash-attn.txt" \
 && mkdir -p /wheels \
 && CUDA_HOME=/usr/local/cuda FLASH_ATTENTION_FORCE_BUILD=TRUE \
    FLASH_ATTN_CUDA_ARCHS="${FLASH_ATTN_CUDA_ARCHS}" TORCH_CUDA_ARCH_LIST="${torch_archs}" \
    MAX_JOBS="${MAX_JOBS}" NVCC_THREADS="${NVCC_THREADS}" \
    python3 -m pip wheel --no-cache-dir --no-build-isolation --no-deps --require-hashes \
        --wheel-dir /wheels -r "${HOME}/flash-attn.txt" \
 && python3 -I -c 'import importlib.metadata as m; print(m.version("torch"))' > /wheels/BUILT_AGAINST_TORCH \
 && ls -l /wheels

#############################################################################
# flash-attn option "url": a prebuilt wheel you have vetted, pinned by sha256
#############################################################################
FROM ${DYNAMO_IMAGE} AS fa-url
ARG FLASH_ATTN_WHEEL_URL
ARG FLASH_ATTN_WHEEL_SHA256
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
# Root, numeric. This stage only produces /wheels and never runs as an image.
# hadolint ignore=DL3002
USER 0
RUN if [ -z "${FLASH_ATTN_WHEEL_URL}" ] || [ -z "${FLASH_ATTN_WHEEL_SHA256}" ]; then \
        echo "FLASH_ATTN_SOURCE=url needs FLASH_ATTN_WHEEL_URL and FLASH_ATTN_WHEEL_SHA256" >&2; \
        exit 1; \
    fi \
 && name="$(basename "${FLASH_ATTN_WHEEL_URL}" | sed -e 's/?.*//' -e 's/%2[Bb]/+/g')" \
 && mkdir -p /wheels \
 && curl -fsSL --retry 3 -o "/wheels/${name}" "${FLASH_ATTN_WHEEL_URL}" \
 && echo "${FLASH_ATTN_WHEEL_SHA256}  /wheels/${name}" | sha256sum -c -

#############################################################################
# flash-attn option "context": --build-context fa-prebuilt=<dir with one wheel>
#############################################################################
# Placeholder. A named build context called fa-prebuilt replaces this stage.
FROM scratch AS fa-prebuilt

FROM scratch AS fa-context
COPY --from=fa-prebuilt . /wheels/

# The selected source. BuildKit builds only the stages the target needs.
# hadolint ignore=DL3006
FROM fa-${FLASH_ATTN_SOURCE} AS fa-wheel

# Writes the wheel (and BUILT_AGAINST_TORCH for compiled wheels) to the host:
#   docker buildx build --target fa-export --output type=local,dest=<dir> ...
FROM scratch AS fa-export
COPY --from=fa-wheel /wheels/ /

#############################################################################
# runtime: vllm-runtime + verl + verl-recipe + Ray + TransferQueue + flash-attn
#############################################################################
FROM ${DYNAMO_IMAGE} AS runtime
ARG DYNAMO_IMAGE
ARG FLASH_ATTN_CUDA_ARCHS=90
ARG VERL_RECIPE_REPO=https://github.com/verl-project/verl-recipe.git
# The reviewed verl-recipe snapshot, the merge of verl-recipe#156.
ARG VERL_RECIPE_COMMIT=242c73fcadf331e7214c4b48f67423f45239cea8
# The COMMIT line of that snapshot's dynamo/REQUIRED_VERL.txt (checked below).
ARG VERL_COMMIT=6cbca9ce7208100d11b4d1b06eccf098cc9e76aa
# verl leaves ray[default] unpinned. Keep this equal to the RayJob's rayVersion
# and the tag of its submitter image.
ARG RAY_VERSION=2.60.0
# The version the recipe tests with verl's V1 trainer.
ARG TRANSFER_QUEUE_VERSION=0.1.9
# The base's accelerate 1.12.0, pinned by vLLM-Omni, fails to load 7B models
# under transformers 5. 1.13.0 fixes it.
ARG ACCELERATE_VERSION=1.13.0
# What pip resolved in the validated environment: verl caps transformers below
# 5.11, pip replaces the base's nvidia-nccl-cu13 2.30.7 with PyTorch 2.13's
# own pin, Hydra caps OmegaConf below 2.4 (the base has 2.4.0rc1), and
# packaging went from 26.3 to 25.0. Pinned so that rebuilds do not drift.
ARG TRANSFORMERS_VERSION=5.10.4
ARG NCCL_WHEEL_VERSION=2.29.7
ARG OMEGACONF_VERSION=2.3.1
ARG PACKAGING_VERSION=25.0
# The base must still carry what the recipe was tested on.
ARG EXPECT_VLLM_VERSION=0.28.0
ARG EXPECT_TORCH_VERSION=2.13.0+cu130
ARG EXPECT_DYNAMO_VERSION=1.5.1

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
# Root for the installs; the last instruction switches to the image user.
USER 0

# git: the recipe's installer clones verl. procps: ps, for debugging Ray pods.
# hadolint ignore=DL3008
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates git procps \
 && rm -rf /var/lib/apt/lists/*

# Fail early if the base moved, then write the constraints that every pip step
# below uses: the base's vLLM, PyTorch and Dynamo solve at its installed
# versions (the list in container/deps/vllm/protected_packages.txt plus the
# Dynamo and vLLM-Omni packages, without transformers), and the pins above.
RUN mkdir -p /opt/verl-dynamo \
 && python3 -I - > /opt/verl-dynamo/constraints.txt <<'PY'
import importlib.metadata as md
import os
import sys

env = os.environ
expect = {
    "vllm": env["EXPECT_VLLM_VERSION"],
    "torch": env["EXPECT_TORCH_VERSION"],
    "ai-dynamo": env["EXPECT_DYNAMO_VERSION"],
}
got = {name: md.version(name) for name in expect}
if got != expect:
    sys.exit(f"base image drifted: got {got}, want {expect}")

protected = (
    "numpy", "torch", "torchvision", "torchaudio", "triton", "vllm", "vllm-omni",
    "tokenizers", "msgspec", "flashinfer-python", "xformers", "lmcache", "nixl",
    "nixl-cu12", "nixl-cu13", "ai-dynamo", "ai-dynamo-runtime",
)
for name in protected:
    try:
        print(f"{name}=={md.version(name)}")
    except md.PackageNotFoundError:
        pass
print(f"ray=={env['RAY_VERSION']}")
print(f"transformers=={env['TRANSFORMERS_VERSION']}")
print(f"nvidia-nccl-cu13=={env['NCCL_WHEEL_VERSION']}")
print(f"omegaconf=={env['OMEGACONF_VERSION']}")
print(f"packaging=={env['PACKAGING_VERSION']}")
PY

# verl at the recipe's pinned commit through the recipe's own installer
# (git clone, checkout, pip install -e), then the nested recipe checkout moved
# to the reviewed snapshot, as in the validated environment. One RUN, so that
# no layer keeps the git metadata. The tree belongs to the image user and group
# 0 can write it, like the base image's /home/dynamo: Python can then cache
# bytecode there, and relative Hydra and checkpoint paths work.
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    --mount=type=tmpfs,target=/tmp/build-home \
    export HOME=/tmp/build-home PIP_CACHE_DIR=/root/.cache/pip \
        PIP_CONSTRAINT=/opt/verl-dynamo/constraints.txt PIP_ROOT_USER_ACTION=ignore \
        PIP_DISABLE_PIP_VERSION_CHECK=1 PIP="python3 -m pip" \
 && git clone --quiet "${VERL_RECIPE_REPO}" /tmp/verl-recipe \
 && git -C /tmp/verl-recipe checkout --quiet "${VERL_RECIPE_COMMIT}" \
 && grep -qx "COMMIT=${VERL_COMMIT}" /tmp/verl-recipe/dynamo/REQUIRED_VERL.txt \
 && /tmp/verl-recipe/install_verl.sh --recipe dynamo --method git --dest /opt/verl --yes \
 && test "$(git -C /opt/verl rev-parse HEAD)" = "${VERL_COMMIT}" \
 && test -e /opt/verl/recipe/.git \
 && git -C /opt/verl/recipe fetch --quiet origin "${VERL_RECIPE_COMMIT}" \
 && git -C /opt/verl/recipe checkout --quiet --force "${VERL_RECIPE_COMMIT}" \
 && test "$(git -C /opt/verl/recipe rev-parse HEAD)" = "${VERL_RECIPE_COMMIT}" \
 && test -f /opt/verl/recipe/dynamo/register.py \
 && rm -rf /opt/verl/.git /opt/verl/recipe/.git /tmp/verl-recipe \
 && python3 -m pip install "TransferQueue==${TRANSFER_QUEUE_VERSION}" \
 && { python3 -m compileall -q -j 0 /opt/verl/verl /opt/verl/recipe/dynamo || true; } \
 && chown -R 1000:0 /opt/verl \
 && chmod -R g=u /opt/verl

# flash-attn from the selected source, then accelerate. Both --no-deps:
# vLLM-Omni pins accelerate==1.12.0, so a resolving install would undo the fix.
# hadolint ignore=DL3013
RUN --mount=type=bind,from=fa-wheel,source=/wheels,target=/tmp/fa \
    --mount=type=tmpfs,target=/tmp/build-home \
    export HOME=/tmp/build-home PIP_ROOT_USER_ACTION=ignore PIP_DISABLE_PIP_VERSION_CHECK=1 \
 && shopt -s nullglob \
 && wheels=(/tmp/fa/flash_attn-*.whl) \
 && if [ "${#wheels[@]}" -ne 1 ]; then \
        echo "expected one flash_attn-*.whl, found ${#wheels[@]}. With FLASH_ATTN_SOURCE=context, pass --build-context fa-prebuilt=<dir>." >&2; \
        exit 1; \
    fi \
 && torch_version="$(python3 -I -c 'import importlib.metadata as m; print(m.version("torch"))')" \
 && if [ -f /tmp/fa/BUILT_AGAINST_TORCH ] && [ "$(cat /tmp/fa/BUILT_AGAINST_TORCH)" != "${torch_version}" ]; then \
        echo "the flash-attn wheel was built against torch $(cat /tmp/fa/BUILT_AGAINST_TORCH), the image has ${torch_version}" >&2; \
        exit 1; \
    fi \
 && wheel_name="$(basename "${wheels[0]}")" \
 && if [[ "${wheel_name}" == *torch* ]]; then \
        wheel_torch="$(sed -E 's/.*torch([0-9]+\.[0-9]+).*/\1/' <<< "${wheel_name}")"; \
        if [ "${wheel_torch}" != "$(cut -d. -f1,2 <<< "${torch_version}")" ]; then \
            echo "${wheel_name} targets torch ${wheel_torch}, the image has ${torch_version}" >&2; \
            exit 1; \
        fi; \
    fi \
 && python3 -m pip install --no-cache-dir --no-deps "${wheels[0]}" "accelerate==${ACCELERATE_VERSION}"

# CPU-only checks that fail the build instead of the first training step, then
# /opt/verl-dynamo/BUILD_INFO.json for verl-dynamo-smoke. python3 -I keeps
# PYTHONPATH and the working directory off sys.path, so only the editable
# install can make the recipe importable. HOME is a tmpfs, so no root-owned
# cache lands in /home/dynamo. `pip check` is informational: the base already
# carries deliberate --no-deps conflicts, and accelerate adds one.
# pip-freeze.txt records every installed Python package, including the ones
# that verl's requirements resolved from PyPI during this build.
RUN --mount=type=tmpfs,target=/tmp/build-home \
    export HOME=/tmp/build-home PIP_DISABLE_PIP_VERSION_CHECK=1 \
 && { python3 -m pip check || true; } \
 && python3 -m pip freeze --all > /opt/verl-dynamo/pip-freeze.txt \
 && VERL_USE_EXTERNAL_MODULES=recipe.dynamo.register python3 -I -B - <<'PY'
import ast
import ctypes
import importlib.metadata as md
import importlib.util
import json
import os
import re
import subprocess

env = os.environ

# The base's solve is intact and the pins landed.
want = {
    "vllm": env["EXPECT_VLLM_VERSION"],
    "torch": env["EXPECT_TORCH_VERSION"],
    "ai-dynamo": env["EXPECT_DYNAMO_VERSION"],
    "ray": env["RAY_VERSION"],
    "transformers": env["TRANSFORMERS_VERSION"],
    "accelerate": env["ACCELERATE_VERSION"],
    "TransferQueue": env["TRANSFER_QUEUE_VERSION"],
    "nvidia-nccl-cu13": env["NCCL_WHEEL_VERSION"],
    "omegaconf": env["OMEGACONF_VERSION"],
    "packaging": env["PACKAGING_VERSION"],
}
got = {name: md.version(name) for name in want}
bad = {name: (got[name], want[name]) for name in want if got[name] != want[name]}
assert not bad, f"(installed, expected) differ: {bad}"

# accelerate < 1.13 raises TypeError here under transformers 5.
import torch
from accelerate import init_empty_weights

param = torch.nn.Parameter(torch.zeros(1))
param._is_hf_initialized = True
with init_empty_weights():
    torch.nn.Linear(1, 1).weight = param

# The Dynamo functions that verl-recipe patches still exist.
origin = importlib.util.find_spec("dynamo.vllm.main").origin
with open(origin) as f:
    tree = ast.parse(f.read())
defs = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
missing = {"setup_vllm_engine", "worker"} - defs
assert not missing, f"verl-recipe patches {sorted(missing)}, absent from {origin}"

# verl registers the dynamo rollout backend through VERL_USE_EXTERNAL_MODULES.
import verl
from verl.workers.rollout.base import _ROLLOUT_REGISTRY

assert verl.__file__.startswith("/opt/verl/"), verl.__file__
assert _ROLLOUT_REGISTRY.get(("dynamo", "async")) == "recipe.dynamo.dynamo_rollout.ServerAdapter"

# GPU architectures in the flash-attn extension, read without importing it.
so = importlib.util.find_spec("flash_attn_2_cuda").origin
elf = subprocess.run(
    ["/usr/local/cuda/bin/cuobjdump", "--list-elf", so], capture_output=True, text=True, check=True
).stdout
installed_sm = set(re.findall(r"sm_(\d+)", elf))
required_sm = set(env["FLASH_ATTN_CUDA_ARCHS"].split(";"))
missing_sm = required_sm - installed_sm
assert not missing_sm, f"flash-attn is missing GPU binaries: {sorted(missing_sm)}"

# The extension links PyTorch's CUDA runtime: a wheel for another CUDA major
# (cu12) installs fine and then fails to load. readelf is in the base image's
# binutils, which its nvcc pulls in through build-essential.
dynamic = subprocess.run(["readelf", "-d", so], capture_output=True, text=True, check=True).stdout
cudart = sorted(set(re.findall(r"\(NEEDED\)[^\[]*\[(libcudart\.so\.\d+)", dynamic)))
want_cudart = f"libcudart.so.{torch.version.cuda.split('.')[0]}"
assert set(cudart) <= {want_cudart}, f"{so} needs {cudart}; PyTorch {torch.__version__} has {want_cudart}"

# The NCCL library PyTorch loaded, which can differ from torch.cuda.nccl.version().
nccl = None
with open("/proc/self/maps") as maps:
    paths = sorted({line.split()[-1] for line in maps if "libnccl.so" in line})
if len(paths) == 1:
    code = ctypes.c_int()
    if ctypes.CDLL(paths[0]).ncclGetVersion(ctypes.byref(code)) == 0:
        nccl = f"{code.value // 10000}.{code.value % 10000 // 100}.{code.value % 100}"

packages = (
    "ai-dynamo", "ai-dynamo-runtime", "vllm", "torch", "transformers", "accelerate", "ray",
    "flash-attn", "TransferQueue", "verl", "tensordict", "nvidia-nccl-cu13", "numpy",
    "hydra-core", "omegaconf", "packaging",
)
info = {
    "base_image": env["DYNAMO_IMAGE"],
    "verl_commit": env["VERL_COMMIT"],
    "verl_recipe_commit": env["VERL_RECIPE_COMMIT"],
    "flash_attn_sm": sorted(installed_sm, key=int),
    "nccl_loaded": nccl,
    "versions": {name: md.version(name) for name in packages},
}
with open("/opt/verl-dynamo/BUILD_INFO.json", "w") as f:
    json.dump(info, f, indent=2)
    f.write("\n")
print(json.dumps(info, indent=2))
PY

COPY --chmod=755 container/verl-dynamo-smoke.sh /usr/local/bin/verl-dynamo-smoke

# Image defaults only. Pod-specific values (DYN_TCP_RPC_HOST from the pod IP,
# HF_HOME and the run directories on the shared volume) belong in the pod spec:
# KubeRay replaces the container command with its own `ray start`, so an
# ENTRYPOINT here would never run. The registration also replaces verl's
# LLMServerManager, so set VERL_USE_EXTERNAL_MODULES to an empty value for
# runs that use verl's own rollout servers.
ENV VERL_USE_EXTERNAL_MODULES=recipe.dynamo.register \
    PYTHONUNBUFFERED=1

# Declared after the RUN steps, which see every ARG declared before them, so
# that a new commit or tag rebuilds only the labels. Keep the digest in
# DYNAMO_IMAGE: the base-image labels split it into a name and a digest, as in
# the Slime trainer image.
ARG IMAGE_REVISION
ARG IMAGE_VERSION=1.5.1-verl-6cbca9ce

LABEL org.opencontainers.image.title="Dynamo verl trainer" \
      org.opencontainers.image.description="verl and the verl-recipe Dynamo rollout backend on the Dynamo vLLM runtime" \
      org.opencontainers.image.source="https://github.com/ai-dynamo/dynamo" \
      org.opencontainers.image.url="https://github.com/ai-dynamo/dynamo/tree/main/examples/rl/verl" \
      org.opencontainers.image.revision="${IMAGE_REVISION}" \
      org.opencontainers.image.version="${IMAGE_VERSION}" \
      org.opencontainers.image.base.name="${DYNAMO_IMAGE%%@*}" \
      org.opencontainers.image.base.digest="${DYNAMO_IMAGE#*@}" \
      ai.dynamo.rl.framework="verl" \
      ai.dynamo.rl.config-path="/opt/verl/recipe/dynamo/config" \
      ai.dynamo.rl.ray-version="${RAY_VERSION}" \
      ai.dynamo.rl.nccl-version="${NCCL_WHEEL_VERSION}" \
      ai.dynamo.rl.verl-commit="${VERL_COMMIT}" \
      ai.dynamo.rl.verl-recipe-commit="${VERL_RECIPE_COMMIT}"

# verl-recipe's scripts and docs run from the verl checkout.
WORKDIR /opt/verl
# The base image's dynamo user, numeric so that Kubernetes runAsNonRoot can
# verify it.
USER 1000:0
