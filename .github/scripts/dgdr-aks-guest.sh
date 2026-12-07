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
CHECKPOINT_ENABLED=false bash .github/scripts/install-ci-platform.sh
kubectl wait -n default --for=condition=Available --timeout=600s \
  deployment/dynamo-platform-dynamo-operator-controller-manager deployment/grove-operator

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
