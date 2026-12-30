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

# Build the verl trainer image (container/Dockerfile) with docker buildx for
# linux/amd64. flash-attn compiles from source by default, which needs an amd64
# builder with plenty of memory and is impractical under emulation.
#
#   IMAGE                   Output image reference, for example
#                           registry.example.com/rl/dynamo-rl-verl:1.5.1-verl-6cbca9ce.
#                           A reference without a tag gets VERL_IMAGE_TAG.
#   REGISTRY                Used when IMAGE is unset: IMAGE=${REGISTRY}/dynamo-rl-verl:${VERL_IMAGE_TAG}
#   VERL_IMAGE_TAG          Tag for that default and for an IMAGE without one
#                           (default: 1.5.1-verl-6cbca9ce). The default does not change
#                           when you rebuild, and nodes keep a cached image whose tag did
#                           not change, so give each rebuild a new tag.
#   PUSH                    1 pushes the image; otherwise it is loaded into the local image store
#   BUILDER                 docker buildx builder to use (default: the current builder)
#   MAX_JOBS, NVCC_THREADS  flash-attn compile parallelism (Dockerfile defaults: 8 and 2)
#   FLASH_ATTN_SOURCE       build (default), url or context
#   FLASH_ATTN_CUDA_ARCHS   GPU architectures to compile, ";"-separated (default: 90)
#   FLASH_ATTN_WHEEL_URL    With FLASH_ATTN_SOURCE=url: the wheel to download
#   FLASH_ATTN_WHEEL_SHA256 With FLASH_ATTN_SOURCE=url: its sha256
#   FLASH_ATTN_WHEEL_DIR    With FLASH_ATTN_SOURCE=context: a directory holding one flash_attn-*.whl
#   EXPORT_WHEEL_DIR        Write only the selected flash-attn wheel to this directory, then stop
#
# Extra arguments go to docker buildx build, for example
# --cache-to type=registry,ref=<ref>,mode=max --cache-from type=registry,ref=<ref>.
#
# From an arm64 laptop, build on an amd64 Kubernetes node with the buildx
# Kubernetes driver and push from there. That driver runs BuildKit as a
# privileged Pod unless you pass --driver-opt rootless=true, so use a dedicated
# namespace (here buildkit, which must exist) on nodes that you trust, and
# remove the builder after the build:
#
#   docker buildx create --name verl-builder --driver kubernetes \
#     --driver-opt namespace=buildkit,nodeselector=kubernetes.io/arch=amd64,requests.cpu=16,requests.memory=128Gi
#   BUILDER=verl-builder PUSH=1 MAX_JOBS=14 REGISTRY=registry.example.com/rl \
#     examples/rl/verl/container/build.sh
#   docker buildx rm verl-builder

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EXAMPLE_DIR="$(dirname -- "${SCRIPT_DIR}")"
tag="${VERL_IMAGE_TAG:-1.5.1-verl-6cbca9ce}"
FLASH_ATTN_SOURCE="${FLASH_ATTN_SOURCE:-build}"

args=(--platform linux/amd64 --file "${SCRIPT_DIR}/Dockerfile")
if [[ -n "${BUILDER:-}" ]]; then
    args+=(--builder "${BUILDER}")
fi
args+=(--build-arg "FLASH_ATTN_SOURCE=${FLASH_ATTN_SOURCE}")
for name in MAX_JOBS NVCC_THREADS FLASH_ATTN_CUDA_ARCHS FLASH_ATTN_WHEEL_URL FLASH_ATTN_WHEEL_SHA256; do
    if [[ -n "${!name:-}" ]]; then
        args+=(--build-arg "${name}=${!name}")
    fi
done

case "${FLASH_ATTN_SOURCE}" in
    build) ;;
    url)
        : "${FLASH_ATTN_WHEEL_URL:?Set FLASH_ATTN_WHEEL_URL to the flash-attn wheel to download}"
        : "${FLASH_ATTN_WHEEL_SHA256:?Set FLASH_ATTN_WHEEL_SHA256 to the sha256 of that wheel}"
        ;;
    context)
        : "${FLASH_ATTN_WHEEL_DIR:?Set FLASH_ATTN_WHEEL_DIR to a directory holding one flash_attn-*.whl}"
        args+=(--build-context "fa-prebuilt=${FLASH_ATTN_WHEEL_DIR}")
        ;;
    *)
        echo "FLASH_ATTN_SOURCE must be build, url or context, not '${FLASH_ATTN_SOURCE}'" >&2
        exit 2
        ;;
esac

if [[ -n "${EXPORT_WHEEL_DIR:-}" ]]; then
    echo "Exporting the flash-attn wheel (${FLASH_ATTN_SOURCE}) to ${EXPORT_WHEEL_DIR}"
    exec docker buildx build "${args[@]}" --target fa-export \
        --output "type=local,dest=${EXPORT_WHEEL_DIR}" "$@" "${EXAMPLE_DIR}"
fi

if [[ -z "${IMAGE:-}" ]]; then
    : "${REGISTRY:?Set IMAGE to the output image reference, or REGISTRY to use REGISTRY/dynamo-rl-verl:${tag}}"
    IMAGE="${REGISTRY%/}/dynamo-rl-verl:${tag}"
fi
# The tag follows the last ":" of the last path component, so a registry port
# (localhost:5000/...) is not mistaken for one. As in the Slime build.sh, a
# reference without a tag gets the default tag, and latest is rejected.
image_name="${IMAGE##*/}"
if [[ "${image_name}" != *:* ]]; then
    IMAGE="${IMAGE}:${tag}"
    image_name="${image_name}:${tag}"
fi
if [[ "${image_name##*:}" == latest ]]; then
    echo "IMAGE needs a tag other than latest: ${IMAGE}" >&2
    exit 2
fi

output=--load
if [[ "${PUSH:-0}" == 1 ]]; then
    output=--push
fi

echo "Building ${IMAGE} (flash-attn: ${FLASH_ATTN_SOURCE})"
docker buildx build "${args[@]}" \
    --build-arg "DYNAMO_COMMIT_SHA=$(git -C "${SCRIPT_DIR}" rev-parse HEAD 2>/dev/null || echo unknown)" \
    --build-arg "IMAGE_VERSION=${image_name##*:}" \
    --tag "${IMAGE}" \
    "${output}" \
    "$@" \
    "${EXAMPLE_DIR}"
echo "Built ${IMAGE}"
