#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

baseline_chart=${1:?Usage: kai_grove_kind.sh BASELINE_PLATFORM_CHART}
chart_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
operator_dir="$chart_dir/../../../operator"
test_dir=$(mktemp -d)
cluster=
export KUBECONFIG="$test_dir/kubeconfig"

cleanup() {
  local status=$?
  if [[ -f "$test_dir/owns-cluster" ]]; then
    if (( status != 0 )); then
      kubectl get deployments,jobs,pods -A -o wide || true
      kubectl get events -A --sort-by=.lastTimestamp || true
    fi
    kind delete cluster --name "$cluster" --kubeconfig "$KUBECONFIG" || true
  fi
  rm -rf "$test_dir"
}
trap cleanup EXIT

cat > "$test_dir/values.yaml" <<'YAML'
# These cases exercise the bundled dependencies without a Dynamo operator image.
dynamo-operator:
  enabled: false
global:
  grove:
    install: true
  kai-scheduler:
    install: true
kai-scheduler:
  scheduler:
    args:
      default-staleness-grace-period: "-1s"
YAML

cat > "$test_dir/workload.yaml" <<'YAML'
apiVersion: grove.io/v1beta1
kind: PodCliqueSet
metadata:
  name: kai-smoke
  labels:
    kai.scheduler/queue: dynamo
spec:
  replicas: 1
  template:
    cliques:
      - name: workers
        spec:
          roleName: workers
          replicas: 2
          minAvailable: 2
          podSpec:
            schedulerName: kai-scheduler
            containers:
              - name: worker
                image: registry.k8s.io/pause:3.10
                resources:
                  requests:
                    cpu: 10m
YAML

# Record successful hook Job UIDs so a baseline install cannot satisfy an upgrade assertion.
completed_hooks() {
  kubectl get events --field-selector involvedObject.kind=Job,reason=Completed \
    -o jsonpath='{range .items[*]}{.involvedObject.name}{" "}{.involvedObject.uid}{"\n"}{end}' |
    sort -u
}

check_release() {
  local attempt hook missing
  kubectl wait --for=condition=Available deployment/queue-controller --timeout=60s
  kubectl get validatingwebhookconfiguration kai-queue-validation-v2
  kubectl get queues.scheduling.run.ai dynamo-default dynamo

  for attempt in {1..15}; do
    completed_hooks > "$test_dir/after"
    comm -13 "$test_dir/before" "$test_dir/after" > "$test_dir/new-hooks"
    missing=
    for hook in crd-upgrader topology-migration kai-config-deployer dynamo-kai-queue-wait; do
      if ! grep -q "^$hook " "$test_dir/new-hooks"; then
        missing=$hook
        break
      fi
    done
    if [[ -z "$missing" ]]; then
      cat "$test_dir/new-hooks"
      return
    fi
    sleep 2
  done
  echo "Missing a successful $missing Job for the current Helm operation" >&2
  return 1
}

check_gang() {
  local attempt selector=app.kubernetes.io/part-of=kai-smoke
  kubectl rollout status deployment/grove-operator --timeout=2m

  # Probe admission while the API server's route to the new Grove webhook pod settles.
  for attempt in {1..8}; do
    if kubectl apply --request-timeout=15s --dry-run=server -f "$test_dir/workload.yaml"; then
      break
    fi
    sleep 3
  done

  kubectl apply -f "$test_dir/workload.yaml"
  kubectl wait --for=create podgangs.scheduler.grove.io -l "$selector" --timeout=60s
  kubectl wait --for=condition=Ready podgangs.scheduler.grove.io -l "$selector" --timeout=2m
  kubectl get podgangs.scheduler.grove.io,podgroups.scheduling.run.ai,pods -l "$selector" -o json |
    python3 -c '
import json
import sys

items = json.load(sys.stdin)["items"]
gang, = [item for item in items if item["kind"] == "PodGang"]
group, = [item for item in items if item["kind"] == "PodGroup"]
pods = [item for item in items if item["kind"] == "Pod"]
metadata = group["metadata"]
assert any(owner["kind"] == "PodGang" and owner["uid"] == gang["metadata"]["uid"]
           for owner in metadata["ownerReferences"]), metadata
assert group["spec"]["queue"] == "dynamo", group["spec"]
subgroup, = group["spec"]["subGroups"]
assert group["spec"]["minMember"] == subgroup["minMember"] == len(pods) == 2, group["spec"]
for pod in pods:
    name = pod["metadata"]["name"]
    assert pod["metadata"]["annotations"]["pod-group-name"] == metadata["name"], name
    assert pod["metadata"]["labels"]["kai.scheduler/subgroup-name"] == subgroup["name"], name
    assert pod["spec"]["schedulerName"] == "kai-scheduler", name
    assert any(cond["type"] == "Ready" and cond["status"] == "True"
               for cond in pod["status"]["conditions"]), name
name = gang["metadata"]["name"]
print(f"Grove PodGang {name} has one KAI subgroup and two ready pods")
'
}

helm dependency update "$baseline_chart"
helm dependency update "$chart_dir"
helm_args=(--values "$test_dir/values.yaml" --timeout 5m)

for scenario in install upgrade; do
  echo "Testing bundled KAI and Grove $scenario"

  # Reuse the operator CI's pinned Kind node image and keep each case isolated.
  cluster="dynamo-kai-$scenario-$$"
  make -C "$operator_dir" setup-clustertest-kind \
    KIND="$(command -v kind)" KUBECTL="$(command -v kubectl)" \
    CLUSTERTEST_KIND_NAME="$cluster" CLUSTERTEST_KUBECONFIG="$KUBECONFIG" \
    CLUSTERTEST_OWNERSHIP_FILE="$test_dir/owns-cluster" CLUSTERTEST_REUSE=false
  kubectl wait --for=condition=Ready nodes --all --timeout=2m

  if [[ "$scenario" == upgrade ]]; then
    helm install dynamo "$baseline_chart" "${helm_args[@]}"
    completed_hooks > "$test_dir/before"
    helm upgrade dynamo "$chart_dir" "${helm_args[@]}"
  else
    : > "$test_dir/before"
    helm install dynamo "$chart_dir" "${helm_args[@]}"
  fi

  check_release
  check_gang
  kind delete cluster --name "$cluster" --kubeconfig "$KUBECONFIG"
  rm -f "$test_dir/owns-cluster"
  cluster=
done
