#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

: "${NAMESPACE:?}" "${VCLUSTER_NAME:?}" "${SOURCE_SHA:?}"
: "${REGISTRY:?}" "${REPOSITORY:?}" "${OPERATOR_TAG:?}" "${PLANNER_IMAGE:?}"

job=dgdr-smoke
guest_secret=dgdr-smoke-kubeconfig
deadline_seconds=1800

render_job() {
  python3 - "$job" "$guest_secret" "$deadline_seconds" <<'PY'
import json
import os
import sys

job, secret, deadline = sys.argv[1:]
env = {key: os.environ[key] for key in (
    "SOURCE_SHA", "REGISTRY", "REPOSITORY", "OPERATOR_TAG", "PLANNER_IMAGE"
)}
env.update(HOME="/work", TMPDIR="/work", KUBECONFIG="/guest/config")
json.dump({
    "apiVersion": "batch/v1",
    "kind": "Job",
    "metadata": {"name": job, "namespace": os.environ["NAMESPACE"]},
    "spec": {
        "activeDeadlineSeconds": int(deadline),
        "backoffLimit": 0,
        "ttlSecondsAfterFinished": 900,
        "template": {"spec": {
            "restartPolicy": "Never",
            "automountServiceAccountToken": False,
            "enableServiceLinks": False,
            "nodeSelector": {"kubernetes.io/os": "linux", "kubernetes.io/arch": "amd64"},
            "securityContext": {
                "runAsNonRoot": True, "runAsUser": 10000, "runAsGroup": 10000,
                "fsGroup": 10000, "seccompProfile": {"type": "RuntimeDefault"},
            },
            "containers": [{
                "name": "smoke",
                "image": "docker.io/library/python:3.12-bookworm@sha256:d1f53c761efb83cc3c238a8ee02e85384c7482f2b282fcbc817e5a38e3d55cd7",
                "command": ["bash", "-euc", """
                    git init -q /work/source
                    cd /work/source
                    git fetch --depth=1 https://github.com/ai-dynamo/dynamo.git "$SOURCE_SHA"
                    git checkout --detach FETCH_HEAD
                    test "$(git rev-parse HEAD)" = "$SOURCE_SHA"
                    bash .github/scripts/dgdr-aks-guest.sh
                """],
                "env": [{"name": k, "value": v} for k, v in env.items()],
                "securityContext": {
                    "allowPrivilegeEscalation": False,
                    "readOnlyRootFilesystem": True,
                    "capabilities": {"drop": ["ALL"]},
                },
                "resources": {"requests": {"cpu": "250m", "memory": "512Mi"},
                              "limits": {"memory": "2Gi"}},
                "volumeMounts": [
                    {"name": "guest", "mountPath": "/guest", "readOnly": True},
                    {"name": "work", "mountPath": "/work"},
                ],
            }],
            "volumes": [
                {"name": "guest", "secret": {"secretName": secret, "defaultMode": 0o440}},
                {"name": "work", "emptyDir": {}},
            ],
        }},
    },
}, sys.stdout)
PY
}

if [[ "${1:-}" == --render ]]; then
  render_job
  exit
fi

mkdir -p "${RESULTS_DIR:?}"
host() {
  kubectl --request-timeout=15s -n "$NAMESPACE" "$@"
}

endpoint="https://${VCLUSTER_NAME}.${NAMESPACE}:443"
umask 077
guest_config=$(mktemp)
trap 'rm -f "$guest_config"' EXIT
timeout 60s vcluster connect "$VCLUSTER_NAME" -n "$NAMESPACE" \
  --server "$endpoint" --print > "$guest_config"
guest_server=$(kubectl --kubeconfig="$guest_config" config view --minify -o jsonpath='{.clusters[0].cluster.server}')
if [[ "$guest_server" != "$endpoint" ]]; then
  echo "Exported guest kubeconfig does not point at the vCluster Service" >&2
  exit 1
fi
host create secret generic "$guest_secret" --from-file=config="$guest_config"
render_job | host create -f -

state=
end=$((SECONDS + deadline_seconds + 60))
until (( SECONDS >= end )); do
  state=$(host get job "$job" -o 'jsonpath={.status.conditions[?(@.status=="True")].type}') || state=
  case " $state " in
    *' Complete '*|*' Failed '*) break ;;
  esac
  sleep 5
done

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
[[ " $state " == *' Complete '* ]] || { echo "::warning::Pilot Job did not complete successfully"; exit 1; }
