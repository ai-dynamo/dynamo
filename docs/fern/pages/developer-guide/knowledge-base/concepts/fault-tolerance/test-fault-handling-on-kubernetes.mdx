---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Test Fault Handling on Kubernetes
subtitle: Delete a worker pod under load, then delete one gracefully, and confirm the frontend moved every interrupted stream
---

This page shows request migration working in a Kubernetes deployment. You deploy a frontend and two vLLM workers, start long streaming requests, and delete a worker pod while they run: first at once, as a node failure would, then the way a rolling update or a scale-down does. Every stream finishes, and the frontend's metrics and log show which requests moved.

To run the same failures on one machine with Mocker workers, and to disconnect a client, see [Test Fault Handling](test-fault-handling.mdx). To configure these mechanisms for production, see [Request Migration](../../../../kubernetes/fault-tolerance/request-migration.md) and [Graceful Shutdown](../../../../kubernetes/fault-tolerance/graceful-shutdown.md).

## Prerequisites

- A cluster with the Dynamo platform installed. See [Install Dynamo](../../../../kubernetes/installation/install-dynamo.md).
- Two free GPUs.
- A `hf-token-secret` Secret in your namespace, as in [Deploy with a DGD](../../../../kubernetes/model-deployment/deploy-with-dgd.md).
- `kubectl` and `curl` on your machine.

Set your namespace and the Dynamo version once:

```bash
export NAMESPACE=<your-namespace>
export DYNAMO_VERSION=<version>   # for example 1.7.1
```

## Deploy a Frontend and Two Workers

<Steps>
<Step title="Apply the deployment">

The frontend turns migration on with `DYN_MIGRATION_LIMIT`. Migration is off by default (`0`).

```bash
cat <<EOF | kubectl apply -n ${NAMESPACE} -f -
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: ft-test
spec:
  components:
  - name: Frontend
    type: frontend
    replicas: 1
    podTemplate:
      spec:
        containers:
        - name: main
          image: nvcr.io/nvidia/ai-dynamo/vllm-runtime:${DYNAMO_VERSION}
          env:
          - name: DYN_MIGRATION_LIMIT
            value: "3"
  - name: worker
    type: worker
    replicas: 2
    podTemplate:
      spec:
        containers:
        - name: main
          image: nvcr.io/nvidia/ai-dynamo/vllm-runtime:${DYNAMO_VERSION}
          workingDir: /workspace/examples/backends/vllm
          command: [python3, -m, dynamo.vllm]
          args: [--model, Qwen/Qwen3-0.6B]
          envFrom:
          - secretRef:
              name: hf-token-secret
          resources:
            limits:
              nvidia.com/gpu: "1"
EOF
```

</Step>
<Step title="Wait for the pods">

```bash
kubectl wait dgd/ft-test -n ${NAMESPACE} --for=condition=Ready --timeout=15m
kubectl get pods -n ${NAMESPACE} -l nvidia.com/dynamo-graph-deployment-name=ft-test
```

```text
NAME                       READY   STATUS    RESTARTS   AGE
ft-test-0-frontend-nx4d4   1/1     Running   0          2m44s
ft-test-0-worker-bm6hp     1/1     Running   0          2m44s
ft-test-0-worker-vwd9f     1/1     Running   0          2m44s
```

</Step>
<Step title="Forward the frontend port">

In a second terminal:

```bash
kubectl port-forward -n ${NAMESPACE} svc/ft-test-frontend 8000:8000
```

Then check that the model is served:

```bash
curl -s localhost:8000/v1/models
```

</Step>
</Steps>

## Delete a Worker Pod Under Load

<Steps>
<Step title="Start 16 streaming requests">

Define a helper that starts `N` long streaming requests in the background. `ignore_eos` makes each response run to `max_tokens`, so every stream lasts several seconds:

```bash
send_streams() {
  rm -rf streams && mkdir streams
  for i in $(seq 1 "$1"); do
    curl -sN localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
      "model": "Qwen/Qwen3-0.6B",
      "messages": [{"role": "user", "content": "Write a long story '"$i"'."}],
      "max_tokens": 8000,
      "ignore_eos": true,
      "stream": true
    }' > streams/$i.out &
    echo $! >> streams/pids
  done
}
send_streams 16
```

</Step>
<Step title="Delete one worker pod at once">

Check that both workers hold streams, then delete one worker pod without a grace period:

```bash
sleep 5
WORKERS=$(kubectl get pods -n ${NAMESPACE} -o name \
  -l nvidia.com/dynamo-graph-deployment-name=ft-test,nvidia.com/dynamo-component-type=worker)
for w in $WORKERS; do
  kubectl exec -n ${NAMESPACE} ${w#pod/} -- curl -s localhost:9090/metrics \
    | grep -E '^dynamo_component_inflight_requests.*"generate"'
done
kubectl delete -n ${NAMESPACE} $(echo "$WORKERS" | head -1) --grace-period=0 --force
```

```text
dynamo_component_inflight_requests{dynamo_component="backend",dynamo_endpoint="generate",...} 8
dynamo_component_inflight_requests{dynamo_component="backend",dynamo_endpoint="generate",...} 8
```

The operator starts a replacement pod; it takes as long as a normal worker start.

</Step>
<Step title="Confirm every stream finished">

```bash
wait $(cat streams/pids)
grep -l 'data: \[DONE\]' streams/*.out | wc -l
grep -L '"finish_reason":"length"' streams/*.out
```

The first command prints `16`. The second prints nothing: every stream reached its full `max_tokens`, including the eight that started on the deleted worker.

</Step>
<Step title="Read the migration counter and log">

```bash
curl -s localhost:8000/metrics | grep -E '^dynamo_frontend_model_migration_total'
```

```text
dynamo_frontend_model_migration_total{migration_type="ongoing_request",model="Qwen/Qwen3-0.6B"} 8
```

The count matches the streams the deleted worker held. The frontend log records each one, with the number of tokens the new worker continued from:

```bash
FRONTEND=$(kubectl get pods -n ${NAMESPACE} -o name \
  -l nvidia.com/dynamo-graph-deployment-name=ft-test,nvidia.com/dynamo-component-type=frontend)
kubectl logs -n ${NAMESPACE} ${FRONTEND#pod/} | grep 'migration retry scheduled' | grep -m1 '"disconnected"'
```

```text
INFO http-request: request_span: migration retry scheduled request.attempt=1 migration.is_retry=true migration.reason="disconnected" migration.from_worker_id=1345513080372819 migration.tokens_completed=6837 ...
```

</Step>
</Steps>

Wait until the replacement worker is `1/1 Running` before you continue.

## Delete a Worker Pod Gracefully

A plain `kubectl delete pod`, a rolling update, and a scale-down all send `SIGTERM` and give the pod `terminationGracePeriodSeconds` (60 seconds by default for operator-created pods). The worker removes itself from discovery, so it gets no new requests, and keeps serving for `DYN_GRACEFUL_SHUTDOWN_GRACE_PERIOD_SECS` (default 5 seconds). Streams that are still running after that end with an `engine_shutdown` error, and the frontend migrates them.

<Steps>
<Step title="Start eight streams and delete a worker">

```bash
send_streams 8
sleep 4
WORKERS=$(kubectl get pods -n ${NAMESPACE} -o name \
  -l nvidia.com/dynamo-graph-deployment-name=ft-test,nvidia.com/dynamo-component-type=worker)
kubectl delete -n ${NAMESPACE} $(echo "$WORKERS" | head -1) --wait=false
wait $(cat streams/pids)
grep -L '"finish_reason":"length"' streams/*.out
```

The last command prints nothing: every stream finished.

</Step>
<Step title="Check why the streams moved">

```bash
curl -s localhost:8000/metrics | grep -E '^dynamo_frontend_model_migration_total'
kubectl logs -n ${NAMESPACE} ${FRONTEND#pod/} --since=2m | grep 'migration retry scheduled' | grep -m1 engine_shutdown
```

```text
dynamo_frontend_model_migration_total{migration_type="ongoing_request",model="Qwen/Qwen3-0.6B"} 12
INFO http-request: request_span: migration retry scheduled request.attempt=1 migration.is_retry=true migration.reason="engine_shutdown" migration.from_worker_id=8484849506933903 migration.tokens_completed=6141 ...
```

The counter rose by the four streams the worker still held when its grace period ended. Streams shorter than the grace period finish on the old worker and are not counted. To let longer requests finish on the old worker instead, raise the shutdown timeouts as [Graceful Shutdown](../../../../kubernetes/fault-tolerance/graceful-shutdown.md) describes, keeping them below `terminationGracePeriodSeconds`.

</Step>
</Steps>

## Clean Up

Stop the port-forward, then:

```bash
kubectl delete dgd ft-test -n ${NAMESPACE}
rm -rf streams
```

## Troubleshooting

<AccordionGroup>
<Accordion title="Streams end with a 503 error event">

Migration is off. Check the frontend log for `Request migration enabled (limit: 3)` at startup, and that `DYN_MIGRATION_LIMIT` is set on the frontend component, not on the workers.

</Accordion>
<Accordion title="Every request went to one worker">

The frontend routes round robin by default. With a KV-aware router, requests with the same prompt can all go to one worker; the helper adds a number to each prompt for this reason. Check both workers' `dynamo_component_inflight_requests` before you delete one.

</Accordion>
<Accordion title="The streams finished before the delete">

Raise `max_tokens` or start more streams, so each response runs for longer than the `sleep` before the delete.

</Accordion>
</AccordionGroup>
