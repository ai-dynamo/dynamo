#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

mkdir -p "$HOME/bin"
export PATH="$HOME/bin:$PATH"
curl -fsSL --max-time 120 https://get.helm.sh/helm-v3.17.3-linux-amd64.tar.gz -o "$HOME/helm.tar.gz"
echo "ee88b3c851ae6466a3de507f7be73fe94d54cbf2987cbaa3d1a3832ea331f2cd  $HOME/helm.tar.gz" | sha256sum -c
tar -xzf "$HOME/helm.tar.gz" -C "$HOME/bin" --strip-components=1 linux-amd64/helm
curl -fsSL --max-time 120 https://dl.k8s.io/release/v1.34.9/bin/linux/amd64/kubectl -o "$HOME/bin/kubectl"
echo "73bb6f5063caadae1e73a39de018d8ad21755984bea35358484db817859e7634  $HOME/bin/kubectl" | sha256sum -c
chmod +x "$HOME/bin/kubectl"

kubectl --request-timeout=15s get --raw /readyz
cat /platform/[0-9][0-9] > "$HOME/platform.tgz"
helm upgrade --install dynamo-platform "$HOME/platform.tgz" --namespace default \
  --wait --timeout 10m \
  --set-string dynamo-operator.controllerManager.manager.image.repository="$OPERATOR_IMAGE_REPOSITORY" \
  --set-string dynamo-operator.controllerManager.manager.image.tag="$OPERATOR_TAG" \
  --set dynamo-operator.controllerManager.manager.image.pullPolicy=Always \
  --set-string dynamo-operator.controllerManager.manager.dgdrDefaultImage="$PLANNER_IMAGE" \
  --set dynamo-operator.gpuDiscovery.enabled=false \
  --set dynamo-operator.checkpoint.enabled=false \
  --set global.grove.install=true \
  --set global.kai-scheduler.install=false \
  --set 'nats.container.merge.resources.requests.cpu=100m' \
  --set 'nats.container.merge.resources.requests.memory=128Mi' \
  --set 'nats.container.merge.resources.limits.cpu=500m' \
  --set 'nats.container.merge.resources.limits.memory=512Mi' \
  --set 'nats.reloader.merge.resources.requests.cpu=10m' \
  --set 'nats.reloader.merge.resources.requests.memory=32Mi' \
  --set 'nats.reloader.merge.resources.limits.cpu=100m' \
  --set 'nats.reloader.merge.resources.limits.memory=64Mi'

python3 -m venv "$HOME/venv"
"$HOME/venv/bin/pip" --disable-pip-version-check install \
  pytest==9.0.3 pytest-asyncio==1.3.0 pytest-timeout==2.4.0 pytest-benchmark==5.2.3 \
  kubernetes_asyncio==32.0.0 kr8s==0.20.13 openai==2.32.0 filelock==4.2.11 \
  psutil==7.0.0 requests==2.33.1 aiohttp==3.13.5 httpx==0.28.1 PyYAML==6.0.3

junit="$HOME/junit.xml"
emit_junit() {
  if [[ -s "$junit" ]]; then
    printf 'DGDR_JUNIT_BASE64:'
    base64 -w0 "$junit"
    printf '\n'
  fi
}
trap emit_junit EXIT
PYTHONPATH="$PWD/lib/bindings/python/src" "$HOME/venv/bin/python" -m pytest \
  --no-showlocals --namespace default --junitxml "$junit" tests/deploy/test_dgdr_v1beta2.py
