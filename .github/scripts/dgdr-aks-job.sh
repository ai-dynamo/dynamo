#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

: "${NAMESPACE:?}" "${VCLUSTER_NAME:?}" "${SOURCE_SHA:?}"
: "${REGISTRY:?}" "${REPOSITORY:?}" "${OPERATOR_TAG:?}" "${PLANNER_IMAGE:?}"

job=dgdr-smoke
chart=.github/ci/dgdr-aks-pilot

: "${PLATFORM_CHART:?}"
test -s "$PLATFORM_CHART"

mkdir -p "${RESULTS_DIR:?}"
host() {
  kubectl --request-timeout=15s -n "$NAMESPACE" "$@"
}

endpoint="https://${VCLUSTER_NAME}.${NAMESPACE}:443"
umask 077
work=$(mktemp -d)
guest_config="$work/guest.yaml"
install_attempted=false
cleanup() {
  local status=$?
  rm -rf "$work"
  if [[ "$install_attempted" == true ]]; then
    timeout 2m helm uninstall "$job" -n "$NAMESPACE" --timeout 90s --ignore-not-found ||
      { echo "::warning::Unable to uninstall pilot Helm release"; status=1; }
  fi
  exit "$status"
}
trap cleanup EXIT
timeout 60s vcluster connect "$VCLUSTER_NAME" -n "$NAMESPACE" \
  --server "$endpoint" --print > "$guest_config"
guest_server=$(kubectl --kubeconfig="$guest_config" config view --minify -o jsonpath='{.clusters[0].cluster.server}')
if [[ "$guest_server" != "$endpoint" ]]; then
  echo "Exported guest kubeconfig does not point at the vCluster Service" >&2
  exit 1
fi
# Bound each ConfigMap well below the API request and object size limits.
split -b 512K -d "$PLATFORM_CHART" "$work/part-"
parts=("$work"/part-*)
for part in "${parts[@]}"; do
  host create configmap "$job-platform-${part##*-}" --from-file=archive="$part"
done

install_attempted=true
timeout 3m helm install "$job" "$chart" -n "$NAMESPACE" --timeout 2m \
  --set-file guestKubeconfig="$guest_config" \
  --set platformChartParts="${#parts[@]}" \
  --set-string sourceSHA="$SOURCE_SHA" \
  --set-string operatorImageRepository="$REGISTRY/$REPOSITORY" \
  --set-string operatorTag="$OPERATOR_TAG" \
  --set-string plannerImage="$PLANNER_IMAGE"

test_status=0
# Helm 3.17's --logs addresses the hook by Pod name; a Job hook creates a differently named Pod.
timeout 32m helm test "$job" -n "$NAMESPACE" --timeout 31m > "$RESULTS_DIR/helm-test.log" 2>&1 || test_status=$?

host get job "$job" -o yaml > "$RESULTS_DIR/job.yaml" || true
host get pods -l "batch.kubernetes.io/job-name=$job" -o wide > "$RESULTS_DIR/pods.txt" || true
host get events --sort-by='.lastTimestamp' > "$RESULTS_DIR/events.txt" || true
pod=$(host get pods -l "batch.kubernetes.io/job-name=$job" -o 'jsonpath={.items[0].metadata.name}') || pod=
for _ in 1 2 3; do
  if [[ -z "$pod" ]] || host logs "$pod" -c smoke > "$RESULTS_DIR/job.log"; then
    break
  fi
  sleep 2
done
if [[ ! -s "$RESULTS_DIR/job.log" ]] ||
    ! sed -n 's/^DGDR_JUNIT_BASE64://p' "$RESULTS_DIR/job.log" | base64 --decode > "$RESULTS_DIR/junit.xml" ||
    [[ ! -s "$RESULTS_DIR/junit.xml" ]]; then
  rm -f "$RESULTS_DIR/junit.xml"
  echo "::warning::No JUnit report recovered; see pilot artifacts"
  exit 1
fi
if (( test_status != 0 )); then
  echo "::warning::Pilot Helm test failed; see pilot artifacts"
  exit "$test_status"
fi
