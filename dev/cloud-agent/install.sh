#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${DYNAMO_REPO:-/agent/repos/dynamo}"
if [ -d "${SCRIPT_DIR}/../lib/bindings/python" ]; then
  REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
fi
cd "$REPO_ROOT"
test -d lib/bindings/python || {
  echo "Missing lib/bindings/python under ${REPO_ROOT}" >&2
  ls -la "$REPO_ROOT" >&2 || true
  exit 1
}

sudo DEBIAN_FRONTEND=noninteractive apt-get update
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
  build-essential g++ libstdc++-14-dev libhwloc-dev libudev-dev pkg-config \
  libclang-dev protobuf-compiler python3-dev cmake curl git unzip ca-certificates

export CC=gcc
export CXX=g++

if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
sudo ln -sf "${HOME}/.local/bin/uv" /usr/local/bin/uv
sudo ln -sf "${HOME}/.local/bin/uvx" /usr/local/bin/uvx

if command -v rustup >/dev/null; then
  rustup toolchain install 1.96.1
  rustup default 1.96.1
fi
if command -v cargo >/dev/null; then
  sudo ln -sf "$(command -v cargo)" /usr/local/bin/cargo
  sudo ln -sf "$(command -v rustc)" /usr/local/bin/rustc
fi

TOOL_BIN="${REPO_ROOT}/dev/cloud-agent/bin"
mkdir -p "$TOOL_BIN"

if [ ! -x "${TOOL_BIN}/nats-server" ]; then
  NATS_VERSION="2.11.4"
  ARCH="$(uname -m)"
  NATS_ARCH="${ARCH}"
  [ "$ARCH" = "x86_64" ] && NATS_ARCH="amd64"
  [ "$ARCH" = "aarch64" ] && NATS_ARCH="arm64"
  TMP="$(mktemp -d)"
  curl -fsSL -o "${TMP}/nats-server.tgz" \
    "https://github.com/nats-io/nats-server/releases/download/v${NATS_VERSION}/nats-server-v${NATS_VERSION}-linux-${NATS_ARCH}.tar.gz"
  tar -xzf "${TMP}/nats-server.tgz" -C "${TMP}"
  install -m 0755 "${TMP}/nats-server-v${NATS_VERSION}-linux-${NATS_ARCH}/nats-server" "${TOOL_BIN}/nats-server"
  rm -rf "${TMP}"
  sudo ln -sf "${TOOL_BIN}/nats-server" /usr/local/bin/nats-server
fi

if [ ! -x "${TOOL_BIN}/etcd" ]; then
  ETCD_VERSION="3.6.1"
  ARCH="$(uname -m)"
  ETCD_ARCH="${ARCH}"
  [ "$ARCH" = "x86_64" ] && ETCD_ARCH="amd64"
  [ "$ARCH" = "aarch64" ] && ETCD_ARCH="arm64"
  TMP="$(mktemp -d)"
  curl -fsSL -o "${TMP}/etcd.tgz" \
    "https://github.com/etcd-io/etcd/releases/download/v${ETCD_VERSION}/etcd-v${ETCD_VERSION}-linux-${ETCD_ARCH}.tar.gz"
  tar -xzf "${TMP}/etcd.tgz" -C "${TMP}"
  install -m 0755 "${TMP}/etcd-v${ETCD_VERSION}-linux-${ETCD_ARCH}/etcd" "${TOOL_BIN}/etcd"
  install -m 0755 "${TMP}/etcd-v${ETCD_VERSION}-linux-${ETCD_ARCH}/etcdctl" "${TOOL_BIN}/etcdctl"
  rm -rf "${TMP}"
  sudo ln -sf "${TOOL_BIN}/etcd" /usr/local/bin/etcd
  sudo ln -sf "${TOOL_BIN}/etcdctl" /usr/local/bin/etcdctl
fi

if [ ! -d .venv ]; then
  uv venv --python 3.12 .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

uv pip install pip 'maturin[patchelf]'
(
  cd lib/bindings/python
  maturin develop --uv --features \
    kv-indexer,slot-tracker,select-service,mm-routing,ais-forward-pass,request-trace-s3
)
uv pip install -e lib/gpu_memory_service
uv pip install -e .
uv pip install -r container/deps/requirements.test.txt

python3 -m dynamo.frontend --help >/dev/null
python3 -m dynamo.mocker --help >/dev/null