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

# Build the Slime trainer image for the Dynamo Slime example with docker buildx.
#
#   IMAGE         Output image reference, such as
#                 registry.example.com/rl/dynamo-rl-slime:<tag>. A reference
#                 without a tag gets the default tag.
#   REGISTRY      Used when IMAGE is unset: the output is
#                 ${REGISTRY}/dynamo-rl-slime:<default tag>.
#   PUSH          1 pushes the image. Otherwise buildx loads it into the local
#                 Docker image store.
#   BUILDER       buildx builder to use.
#   SLIME_IMAGE   Base Slime image. Defaults to the pin in the Dockerfile.
#   SLIME_RAY_VERSION, SLIME_NCCL_VERSION
#                 Ray and NCCL versions that the build expects in SLIME_IMAGE,
#                 passed as the Dockerfile's RAY_VERSION and NCCL_VERSION build
#                 args. Change them together with SLIME_IMAGE. The script does
#                 not read NCCL_VERSION, because CUDA images export it for their
#                 own NCCL.
#   DOCKER_PROXY  Registry mirror prefix for the Docker Hub base image. BuildKit
#                 still pulls the Dockerfile frontend from Docker Hub; when the
#                 builder cannot reach Docker Hub, also pass
#                 --build-arg BUILDKIT_SYNTAX=<DOCKER_PROXY>docker/dockerfile:1.10.0.
#
# The default tag is <Slime image tag>-dynamo-<short commit>, such as
# nightly-dev-20261027a-cu130-dynamo-1a2b3c4d, with a -dirty suffix when
# examples/rl/slime has uncommitted changes. Extra arguments go to
# docker buildx build.
#
# Slime publishes linux/amd64 images only. On another host architecture, build
# on an amd64 builder, for example BuildKit in your cluster through the buildx
# Kubernetes driver, and push from there; loading the image back copies about
# 19 GB. That driver runs BuildKit as a privileged Pod unless you pass
# --driver-opt rootless=true, so create the builder in a dedicated namespace
# (here buildkit, which must exist) on nodes that you trust, and remove it
# after the build:
#   docker buildx create --name slime-amd64 --driver kubernetes --platform linux/amd64 \
#     --driver-opt namespace=buildkit,nodeselector=kubernetes.io/arch=amd64
#   BUILDER=slime-amd64 PUSH=1 REGISTRY=registry.example.com/rl \
#     examples/rl/slime/container/build.sh
#   docker buildx rm slime-amd64

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXAMPLE_DIR="$(dirname "${SCRIPT_DIR}")"
IMAGE_NAME=dynamo-rl-slime

if [[ -z "${SLIME_IMAGE:-}" ]]; then
    SLIME_IMAGE="$(sed -n 's/^ARG SLIME_IMAGE=//p' "${SCRIPT_DIR}/Dockerfile")"
fi
if [[ -z "${SLIME_IMAGE}" ]]; then
    echo "Cannot read the default SLIME_IMAGE from ${SCRIPT_DIR}/Dockerfile" >&2
    exit 1
fi

commit="$(git -C "${EXAMPLE_DIR}" rev-parse HEAD 2>/dev/null || true)"

# <Slime image tag>-dynamo-<short commit>[-dirty]
default_tag() {
    local slime_ref="${SLIME_IMAGE%%@*}"
    local slime_name="${slime_ref##*/}"
    local slime_tag
    if [[ "${slime_name}" == *:* ]]; then
        slime_tag="${slime_name##*:}"
    elif [[ "${SLIME_IMAGE}" == *@sha256:* ]]; then
        slime_tag="sha256-$(printf '%.12s' "${SLIME_IMAGE##*@sha256:}")"
    else
        echo "SLIME_IMAGE needs a tag or a digest: ${SLIME_IMAGE}" >&2
        return 1
    fi
    if [[ -z "${commit}" ]]; then
        echo "Cannot read the git commit for the default tag; set IMAGE with a tag" >&2
        return 1
    fi
    local dirty=""
    if [[ -n "$(git -C "${EXAMPLE_DIR}" status --porcelain -- . 2>/dev/null || true)" ]]; then
        dirty="-dirty"
    fi
    echo "${slime_tag}-dynamo-${commit:0:8}${dirty}"
}

if [[ -n "${IMAGE:-}" ]]; then
    image="${IMAGE}"
    if [[ "${image##*/}" != *:* ]]; then
        image="${image}:$(default_tag)"
    fi
elif [[ -n "${REGISTRY:-}" ]]; then
    image="${REGISTRY%/}/${IMAGE_NAME}:$(default_tag)"
else
    echo "Set IMAGE (such as registry.example.com/rl/${IMAGE_NAME}:<tag>) or REGISTRY" >&2
    exit 1
fi
if [[ "${image##*:}" == latest ]]; then
    echo "Use a specific tag instead of latest: ${image}" >&2
    exit 1
fi

buildx_args=(
    --platform linux/amd64
    --file "${SCRIPT_DIR}/Dockerfile"
    --tag "${image}"
    --build-arg "SLIME_IMAGE=${SLIME_IMAGE}"
    --build-arg "DYNAMO_COMMIT_SHA=${commit:-unknown}"
    --build-arg "IMAGE_VERSION=${image##*:}"
)
if [[ -n "${SLIME_RAY_VERSION:-}" ]]; then
    buildx_args+=(--build-arg "RAY_VERSION=${SLIME_RAY_VERSION}")
fi
if [[ -n "${SLIME_NCCL_VERSION:-}" ]]; then
    buildx_args+=(--build-arg "NCCL_VERSION=${SLIME_NCCL_VERSION}")
fi
if [[ -n "${DOCKER_PROXY:-}" ]]; then
    buildx_args+=(--build-arg "DOCKER_PROXY=${DOCKER_PROXY}")
fi
if [[ -n "${BUILDER:-}" ]]; then
    buildx_args+=(--builder "${BUILDER}")
fi
if [[ "${PUSH:-0}" == 1 ]]; then
    buildx_args+=(--push)
else
    buildx_args+=(--load)
fi

echo "Building ${image} from ${SLIME_IMAGE}"
docker buildx build "${buildx_args[@]}" "$@" "${EXAMPLE_DIR}"
echo "Built ${image}"
