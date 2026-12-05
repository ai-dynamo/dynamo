---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Local Worker Readiness
---

Hold a worker out of Kubernetes Pod discovery until local inference and all Pod readiness probes succeed.
Start with an existing DynamoGraphDeployment (DGD). This example uses vLLM v0.28.0 and sends unauthenticated requests to its `/v1/completions` endpoint at `127.0.0.1:8000`. Adapt the validator if your worker uses a different endpoint or authentication.

From the repository root, create a ConfigMap from the [validator script](https://github.com/ai-dynamo/dynamo/blob/main/examples/backends/vllm/deploy/validate_worker.py) in your DGD namespace:

```bash
kubectl -n <namespace> create configmap worker-validator \
  --from-file=examples/backends/vllm/deploy/validate_worker.py
```

Add these annotations under the DGD's `metadata` to select Kubernetes Pod discovery:

```yaml
metadata:
  annotations:
    nvidia.com/dynamo-discovery-backend: kubernetes
    nvidia.com/dynamo-kube-discovery-mode: pod
```

Merge this fragment into the worker's `podTemplate.spec`, keeping its existing containers, resources, probes, and volumes. For another worker, keep its image and replace the `exec` line with its launch command, including the image entrypoint if needed. Set `SERVED_MODEL` to the name accepted by the worker.

```yaml
containers:
- name: main
  image: vllm/vllm-openai:v0.28.0
  command: [/bin/sh, -ec]
  args:
  - |
    cat /proc/sys/kernel/random/uuid > /worker-validation/startup-id.tmp
    mv /worker-validation/startup-id.tmp /worker-validation/startup-id
    exec /usr/local/lib/python3.12/dist-packages/vllm/vllm-rs serve Qwen/Qwen3-0.6B --host 0.0.0.0 \
      --port 8000 --grpc-port 30001 --reasoning-parser none
  volumeMounts: [{name: worker-validation, mountPath: /worker-validation}]
- name: validator
  image: vllm/vllm-openai:v0.28.0
  command: [python3, /validator/validate_worker.py]
  env: [{name: SERVED_MODEL, value: Qwen/Qwen3-0.6B}]
  readinessProbe:
    httpGet: {path: /ready, port: 9100}
    failureThreshold: 1
  volumeMounts:
  - {name: worker-validator, mountPath: /validator}
  - {name: worker-validation, mountPath: /worker-validation, readOnly: true}
volumes:
- {name: worker-validator, configMap: {name: worker-validator}}
- {name: worker-validation, emptyDir: {}}
```

The validator requests one token with a 30-second timeout and checks again after five seconds. `/ready` returns `503` while validation is pending or failing, and `200` after success. Both the validator's and the worker's readiness probes must pass for the Pod to become Ready.

The main container writes a new startup ID each time it starts, so a surviving validator repeats the check after a restart. An engine that restarts independently of the container needs its own instance identifier.

Failed validation keeps the Pod NotReady without restarting the worker. During a rollout, the availability budget determines whether old workers remain available while a replacement fails validation. For example, a Kubernetes Deployment with `maxUnavailable: 0` and `maxSurge: 1` retains its existing Ready replica while the replacement is NotReady, provided the surge Pod can be scheduled.

This needs no `DYN_PUBLISH_GATE`. Pod readiness does not gate etcd discovery; a separate validator does not gate container discovery, which checks individual containers.
