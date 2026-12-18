#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Run one matched pair. Pass extra run.py arguments after the one-way delay.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
python="$root/.venv/bin/python"
out=${1:?Usage: pair.sh OUTPUT_ROOT HOP_MS [run.py options]}
delay=${2:?Missing one-way delay in milliseconds}
shift 2
mkdir -p "$out"
out=$(realpath "$out")
# Set ARM to run one deployment at a time on a CPU-limited host.
case ${ARM:-both} in
    base|redis) modes=("$ARM");;
    both) modes=(base redis);;
    *) echo "ARM must be base, redis, or both" >&2; exit 2;;
esac
services="$out/services-$delay-${ARM:-both}"
mkdir "$services"
port=${DEMO_PORT:-18400}
etcd_url="http://127.0.0.1:$((port + 10))"
peer_url="http://127.0.0.1:$((port + 11))"
redis_port=$((port + 12))
pids=()
cleanup() {
    for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
    wait || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM
etcd --data-dir "$services/etcd" --name demo --listen-client-urls "$etcd_url" \
    --advertise-client-urls "$etcd_url" --listen-peer-urls "$peer_url" \
    --initial-advertise-peer-urls "$peer_url" --initial-cluster "demo=$peer_url" \
    --max-request-bytes 33554432 >"$services/etcd.log" 2>&1 &
pids+=("$!")
redis-server --bind 127.0.0.1 --port "$redis_port" --protected-mode yes \
    --dir "$services" --save '' --appendonly no >"$services/redis.log" 2>&1 &
pids+=("$!")
curl -fs --retry 8 --retry-connrefused --retry-delay 1 "$etcd_url/health" >"$services/health.json"
redis-cli -p "$redis_port" ping | grep -q PONG
for pid in "${pids[@]}"; do kill -0 "$pid"; done
for mode in "${modes[@]}"; do
    "$python" -u "$here/run.py" "$mode" "$out/$mode-$delay" --hop "$delay" \
        --port "$port" --etcd "$etcd_url" --redis-url "redis://127.0.0.1:$redis_port" \
        "$@" >"$out/$mode-$delay.log" 2>&1 &
    pids+=("$!")
    port=$((port+4))
done
for pid in "${pids[@]:2}"; do
    if ! wait "$pid"; then
        for mode in "${modes[@]}"; do tail -n 16 "$out/$mode-$delay.log"; done
        exit 1
    fi
done
pids=("${pids[@]:0:2}")
if [[ ${ARM:-both} != both ]]; then exit 0; fi
"$python" "$here/validate.py" "$out/base-$delay" "$out/redis-$delay" --slots --json "$out/check-$delay.json" | tee "$out/check-$delay.txt"
