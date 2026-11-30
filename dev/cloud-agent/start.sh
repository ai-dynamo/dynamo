#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${DYNAMO_REPO:-/agent/repos/dynamo}"
if [ -f "${SCRIPT_DIR}/../dev/nats-server.conf" ]; then
  REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
fi
cd "$REPO_ROOT"
test -f dev/nats-server.conf || {
  echo "Missing dev/nats-server.conf under ${REPO_ROOT}" >&2
  exit 1
}

DATA_DIR="${REPO_ROOT}/dev/cloud-agent/run"
mkdir -p "${DATA_DIR}/etcd" "${DATA_DIR}/nats"
touch "${DATA_DIR}/etcd.log" "${DATA_DIR}/nats.log"

wait_for_port() {
  local host="$1" port="$2" attempts="${3:-60}"
  for _ in $(seq 1 "$attempts"); do
    if (echo >/dev/tcp/"$host"/"$port") 2>/dev/null; then
      return 0
    fi
    sleep 0.5
  done
  return 1
}

if ! wait_for_port 127.0.0.1 2379 2; then
  nohup etcd \
    --listen-client-urls http://127.0.0.1:2379 \
    --advertise-client-urls http://127.0.0.1:2379 \
    --data-dir "${DATA_DIR}/etcd" \
    >>"${DATA_DIR}/etcd.log" 2>&1 &
fi
wait_for_port 127.0.0.1 2379

if ! wait_for_port 127.0.0.1 4222 2; then
  nohup nats-server -js -sd "${DATA_DIR}/nats" -c "${REPO_ROOT}/dev/nats-server.conf" \
    >>"${DATA_DIR}/nats.log" 2>&1 &
fi
wait_for_port 127.0.0.1 4222

export ETCD_ENDPOINTS="http://127.0.0.1:2379"
export NATS_SERVER="nats://127.0.0.1:4222"

# Hold the start phase open with a lightweight health waiter so agents can tail logs.
exec tail -F "${DATA_DIR}/etcd.log" "${DATA_DIR}/nats.log"