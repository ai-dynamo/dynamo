#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

echo "::group::Install Dynamo platform via Helm (inside vCluster)"
set -euo pipefail
helm repo add bitnami https://charts.bitnami.com/bitnami
cd deploy/helm/charts/platform/
helm dep build .

IMAGE_ARGS=()
if [ -n "${REGISTRY}" ]; then
  if [ -z "${REPOSITORY}" ] || [ -z "${OPERATOR_TAG}" ]; then
    echo "::error::repository and operator_tag are required when registry is set"
    exit 1
  fi
  OPERATOR_REPO="${REGISTRY}/${REPOSITORY}"
  echo "Using operator image: ${OPERATOR_REPO}:${OPERATOR_TAG}"
  # Automated CI passes a commit-scoped tag so the chart, CRDs,
  # and manager binary stay in sync. Manual workflows may still pass a
  # mutable tag, so force a registry lookup on every pod start. The chart
  # applies this policy to both the manager and crd-apply init container.
  IMAGE_ARGS+=(
    --set dynamo-operator.controllerManager.manager.image.repository="${OPERATOR_REPO}"
    --set dynamo-operator.controllerManager.manager.image.tag="${OPERATOR_TAG}"
    --set dynamo-operator.controllerManager.manager.image.pullPolicy=Always
  )
else
  echo "Using default operator image from Helm chart (nvcr.io/nvidia/ai-dynamo/kubernetes-operator)"
fi
if [ -n "${PLANNER_IMAGE}" ]; then
  IMAGE_ARGS+=(--set-string dynamo-operator.controllerManager.manager.dgdrDefaultImage="${PLANNER_IMAGE}")
fi

CHECKPOINT_HELM_ARGS=(
  --set dynamo-operator.checkpoint.enabled="${CHECKPOINT_ENABLED}"
)

# helm reads release history before writing it, so concurrent bootstrap
# callers both choose install and the loser collides on the same release.
HELM_LOG="$(mktemp)"
if ! helm upgrade --install dynamo-platform . --namespace default \
       "${IMAGE_ARGS[@]}" \
       --set dynamo-operator.gpuDiscovery.enabled=false \
       "${CHECKPOINT_HELM_ARGS[@]}" \
       --set global.grove.install=true \
       --set global.kai-scheduler.install=false \
       --set 'nats.container.merge.resources.requests.cpu=100m' \
       --set 'nats.container.merge.resources.requests.memory=128Mi' \
       --set 'nats.container.merge.resources.limits.cpu=500m' \
       --set 'nats.container.merge.resources.limits.memory=512Mi' \
       --set 'nats.reloader.merge.resources.requests.cpu=10m' \
       --set 'nats.reloader.merge.resources.requests.memory=32Mi' \
       --set 'nats.reloader.merge.resources.limits.cpu=100m' \
       --set 'nats.reloader.merge.resources.limits.memory=64Mi' \
       --debug 2>&1 | tee "${HELM_LOG}"; then
  if grep -qE 'release: already exists|another operation \(install/upgrade/rollback\) is in progress' \
       "${HELM_LOG}"; then
    echo "dynamo-platform was installed concurrently; adopting it"
  else
    exit 1
  fi
fi

# An adopted release can still be mid-install; the CRD and container
# waits below assume its manifests are committed.
DEADLINE=$(( SECONDS + 600 ))
until [ "$(helm status dynamo-platform -n default -o json 2>/dev/null \
           | python3 -c 'import json,sys; print(json.load(sys.stdin)["info"]["status"])' 2>/dev/null)" = "deployed" ]; do
  if [ "${SECONDS}" -ge "${DEADLINE}" ]; then
    echo "::error::dynamo-platform did not reach status=deployed within 600s"
    exit 1
  fi
  sleep 5
done
echo "::endgroup::"
