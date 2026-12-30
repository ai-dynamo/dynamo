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

# Slime trainer image for the Dynamo Slime example. It adds Dynamo's Slime
# adapter to a published Slime image and installs nothing else, so Slime's
# CUDA, PyTorch, NCCL, Megatron and Ray stack stays as published.
#
#   /opt/dynamo/rl/slime/dynamo_generate.py      rollout generator for the Dynamo frontend
#   /opt/dynamo/rl/slime/dynamo_weight_sync.py   disk weight-sync permission hook
#   /opt/dynamo/rl/slime/launch-slime.sh         Slime launcher for the fixed engine set
#   /opt/dynamo/rl/slime/rayjob-entrypoint.sh    Ray job entrypoint
#   /opt/dynamo/rl/slime/check_trainer_image.py  GPU-free smoke test
#
# Build it with container/build.sh, or directly with examples/rl/slime as the
# build context:
#   docker buildx build --platform linux/amd64 \
#     -f examples/rl/slime/container/Dockerfile -t <image> examples/rl/slime
#
# Slime leaves Ray unpinned, so a newer Slime image can bring a newer Ray, and
# the RayJob's rayVersion and submitter image must follow it. Change
# SLIME_IMAGE, RAY_VERSION and NCCL_VERSION together (with build.sh:
# SLIME_IMAGE, SLIME_RAY_VERSION and SLIME_NCCL_VERSION): the build fails when
# the base image does not match them.

# Registry mirror prefix for the Docker Hub base image, for example
# <account>.dkr.ecr.<region>.amazonaws.com/dockerhub/. Leave it empty to pull
# from Docker Hub, and when SLIME_IMAGE is in another registry. BuildKit pulls
# the docker/dockerfile frontend on the first line from Docker Hub as well; a
# builder without Docker Hub access also needs
# --build-arg BUILDKIT_SYNTAX=<DOCKER_PROXY>docker/dockerfile:1.10.0.
ARG DOCKER_PROXY=
# The Slime image of the validated example run (Dynamo 1.6.1, KubeRay 1.7.1).
# Slime publishes linux/amd64 images only. Keep the digest: the base-image
# labels below split this reference into a name and a digest.
ARG SLIME_IMAGE=slimerl/slime:nightly-dev-20261027a-cu130@sha256:2a7437aa771ddcd5928054d4a143a5ac1a10776ead3cf7d641b93dbec51371f4

FROM ${DOCKER_PROXY}${SLIME_IMAGE}

ARG SLIME_IMAGE
# The Ray and NCCL versions that the build expects in the Slime image. The
# Slime image also sets ENV NCCL_VERSION=2.28.3-1, the NCCL of its CUDA base,
# which pip replaced. BuildKit gives this ARG precedence over that ENV in the
# RUN and LABEL instructions below; the built image keeps the ENV.
ARG RAY_VERSION=2.59.0
ARG NCCL_VERSION=2.30.7

COPY --chmod=0644 dynamo_generate.py dynamo_weight_sync.py container/check_trainer_image.py /opt/dynamo/rl/slime/
COPY --chmod=0755 launch-slime.sh rayjob-entrypoint.sh /opt/dynamo/rl/slime/

# BuildKit 0.21 and newer give the directories that COPY --chmod creates the
# mode of the files, so the first COPY leaves /opt/dynamo, /opt/dynamo/rl and
# /opt/dynamo/rl/slime at 0644, which only root can enter. Set them to 0755.
#
# Ray workers start from the raylet, not from the job driver's shell, and a
# job runtime environment can replace PYTHONPATH. A .pth file in the
# interpreter's site-packages (/opt/sglang/lib/python3.12/site-packages in the
# Slime image) puts the adapter on sys.path for every python3 process.
RUN chmod 0755 /opt/dynamo /opt/dynamo/rl /opt/dynamo/rl/slime \
    && purelib="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" \
    && echo /opt/dynamo/rl/slime > "${purelib}/dynamo_rl_slime.pth"

# launch-slime.sh needs SLIME_HOME. Slime's own launch scripts give Ray jobs
# PYTHONPATH=/root/Megatron-LM; Slime itself is an editable install.
ENV SLIME_HOME=/root/slime \
    PYTHONPATH=/root/Megatron-LM

# Fail the build rather than publish an image that does not match its labels.
# PYTHONDONTWRITEBYTECODE keeps the check from adding __pycache__ directories.
RUN PYTHONDONTWRITEBYTECODE=1 python3 /opt/dynamo/rl/slime/check_trainer_image.py \
        --expect-ray "${RAY_VERSION}" --expect-nccl "${NCCL_VERSION}"

# Declared after the check so that a new commit or tag only rebuilds the labels.
ARG DYNAMO_COMMIT_SHA=unknown
ARG IMAGE_VERSION=dev

LABEL org.opencontainers.image.title="Dynamo Slime trainer" \
      org.opencontainers.image.description="Slime with the Dynamo rollout adapter in /opt/dynamo/rl/slime" \
      org.opencontainers.image.source="https://github.com/ai-dynamo/dynamo" \
      org.opencontainers.image.url="https://github.com/ai-dynamo/dynamo/tree/main/examples/rl/slime" \
      org.opencontainers.image.revision="${DYNAMO_COMMIT_SHA}" \
      org.opencontainers.image.version="${IMAGE_VERSION}" \
      org.opencontainers.image.base.name="${SLIME_IMAGE%%@*}" \
      org.opencontainers.image.base.digest="${SLIME_IMAGE#*@}" \
      ai.dynamo.rl.framework="slime" \
      ai.dynamo.rl.adapter-dir="/opt/dynamo/rl/slime" \
      ai.dynamo.rl.ray-version="${RAY_VERSION}" \
      ai.dynamo.rl.nccl-version="${NCCL_VERSION}"

# USER (root), WORKDIR (/root/) and ENTRYPOINT (/opt/slime/entrypoint.sh) stay
# as in the Slime image. KubeRay replaces the command of Ray containers, so that
# ENTRYPOINT and its CUDA forward-compatibility setup do not run in Ray Pods:
# Ray nodes need a host driver with CUDA 13 support (580 or newer).
