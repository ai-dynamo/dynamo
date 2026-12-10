#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Set up and tear down one EFA deploy test run in a shared namespace, for the EFA
# jobs in .github/workflows/nightly-ci.yml.
#
#   efa_deploy_test.sh prepare  Remove what an earlier run left, check the model
#                               cache, pre-pull IMAGE on every node matching
#                               PREPULL_NODE_SELECTOR and write the hostnames of
#                               the nodes that hold it to $GITHUB_OUTPUT as nodes=.
#   efa_deploy_test.sh cleanup  Delete the deployment, its pods and the pre-pull.
#
# Both read KUBE_CONTEXT, NAMESPACE, DGD_NAME and PREPULL_NAME. prepare also reads
# IMAGE, PREPULL_NODE_SELECTOR (key=value), PREPULL_TIMEOUT (seconds),
# PRIORITY_CLASS and MODEL_CACHE_PVC.

set -euo pipefail

k() {
    kubectl --context "${KUBE_CONTEXT}" -n "${NAMESPACE}" --request-timeout=60s "$@"
}

dgd_selector="nvidia.com/dynamo-graph-deployment-name=${DGD_NAME}"
prepull_selector="app.kubernetes.io/name=${PREPULL_NAME}"

# A failed lookup prints a line too, so that it never reads as nothing left.
deployment_left() {
    k get dynamographdeployment "${DGD_NAME}" --ignore-not-found -o name ||
        echo "lookup of ${DGD_NAME} failed"
    k get pods -l "${dgd_selector}" -o name || echo "lookup of its pods failed"
}

cleanup() {
    k delete dynamographdeployment "${DGD_NAME}" --ignore-not-found --wait=false
    local deadline=$((SECONDS + 300))
    while [ -n "$(deployment_left)" ]; do
        if ((SECONDS >= deadline)); then
            # A pod stuck in an image pull stays Terminating until the pull ends,
            # and keeps the next run from creating a deployment of the same name.
            echo "::warning::${DGD_NAME} is not gone after 300s; force-deleting its pods"
            k delete pods -l "${dgd_selector}" --grace-period=0 --force --ignore-not-found
            sleep 30
            break
        fi
        sleep 10
    done
    # Pre-pull pods hold no GPU, and one still pulling stays Terminating until
    # the pull ends, so do not wait for them; the next prepare removes them.
    k delete daemonset "${PREPULL_NAME}" --ignore-not-found --wait=true --timeout=60s
    local left
    left=$(deployment_left)
    if [ -n "${left}" ]; then
        echo "::error::Cannot confirm that ${DGD_NAME} is gone: $(echo "${left}" | tr '\n' ' ')"
        return 1
    fi
}

prepare() {
    cleanup
    # Pods of an earlier pre-pull can still be terminating, mid-pull, and would
    # count as ready below. They only hold an image, so do not wait for them.
    k delete pods -l "${prepull_selector}" --grace-period=0 --force --ignore-not-found

    local phase
    phase=$(k get pvc "${MODEL_CACHE_PVC}" -o jsonpath='{.status.phase}')
    if [ "${phase}" != Bound ]; then
        echo "::error::Model cache PVC ${MODEL_CACHE_PVC} is ${phase}, not Bound"
        return 1
    fi

    jq -n \
        --arg name "${PREPULL_NAME}" \
        --arg image "${IMAGE}" \
        --arg priority_class "${PRIORITY_CLASS}" \
        --arg node_key "${PREPULL_NODE_SELECTOR%%=*}" \
        --arg node_value "${PREPULL_NODE_SELECTOR#*=}" \
        '{
          apiVersion: "apps/v1",
          kind: "DaemonSet",
          metadata: {name: $name, labels: {"app.kubernetes.io/name": $name}},
          spec: {
            selector: {matchLabels: {"app.kubernetes.io/name": $name}},
            template: {
              metadata: {labels: {"app.kubernetes.io/name": $name}},
              spec: {
                priorityClassName: $priority_class,
                nodeSelector: {($node_key): $node_value},
                terminationGracePeriodSeconds: 0,
                containers: [{
                  name: "hold",
                  image: $image,
                  imagePullPolicy: "IfNotPresent",
                  command: ["sleep", "infinity"],
                  resources: {
                    requests: {cpu: "10m", memory: "32Mi"},
                    limits: {memory: "128Mi"}
                  }
                }]
              }
            }
          }
        }' | k create -f -

    # A running pod also keeps the image from being garbage-collected until
    # cleanup deletes the DaemonSet.
    local start=${SECONDS} status desired ready
    while :; do
        status=$(k get daemonset "${PREPULL_NAME}" \
            -o jsonpath='{.status.desiredNumberScheduled} {.status.numberReady}' || true)
        desired=${status% *}
        ready=${status#* }
        desired=${desired:-0}
        ready=${ready:-0}
        echo "Image on ${ready} of ${desired} nodes after $((SECONDS - start))s"
        if [ "${desired}" -gt 0 ] && [ "${ready}" -eq "${desired}" ]; then
            break
        fi
        if [ "${desired}" -eq 0 ] && ((SECONDS - start >= 120)); then
            echo "::error::No node matches ${PREPULL_NODE_SELECTOR}"
            return 1
        fi
        if ((SECONDS - start >= PREPULL_TIMEOUT)); then
            echo "::warning::Image on ${ready} of ${desired} nodes after ${PREPULL_TIMEOUT}s; using those"
            break
        fi
        sleep 15
    done

    local ready_nodes hostnames="" count
    ready_nodes=$(k get pods -l "${prepull_selector}" -o json | jq -r '
        .items[]
        | select(.metadata.deletionTimestamp == null)
        | select(any(.status.conditions[]?; .type == "Ready" and .status == "True"))
        | .spec.nodeName')
    if [ -n "${ready_nodes}" ]; then
        # shellcheck disable=SC2086 # one argument per node name
        hostnames=$(kubectl --context "${KUBE_CONTEXT}" --request-timeout=60s \
            get nodes ${ready_nodes} -o json | jq -r '
            [.items[] | select(.spec.unschedulable != true)
             | .metadata.labels["kubernetes.io/hostname"]] | sort | join(",")')
    fi
    count=$(echo "${hostnames}" | tr ',' '\n' | grep -c . || true)
    # Prefill and decode must land on different nodes.
    if [ "${count}" -lt 2 ]; then
        echo "::error::Image on ${count} schedulable nodes; the test needs 2"
        return 1
    fi
    echo "Nodes holding the image: ${hostnames}"
    echo "nodes=${hostnames}" >>"${GITHUB_OUTPUT}"
}

case "${1:-}" in
prepare) prepare ;;
cleanup) cleanup ;;
*)
    echo "usage: $0 prepare|cleanup" >&2
    exit 2
    ;;
esac
