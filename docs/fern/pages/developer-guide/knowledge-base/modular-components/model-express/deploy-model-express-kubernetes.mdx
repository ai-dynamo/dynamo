---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Deploy Model Express
subtitle: Install the Model Express server with Helm and have every Dynamo pod fetch models through it
---

import { DeploymentPathSwitch } from "@/components/DeploymentPathSwitch";

<DeploymentPathSwitch />

These steps install a Model Express server in the namespace where your DynamoGraphDeployments (DGDs) run, give it a `ReadWriteMany` volume as its model cache, and mount that volume in the Dynamo frontend and workers. The server then downloads each model once, and every pod reads it from the volume. If your cluster has no `ReadWriteMany` storage, follow the steps and then apply [Without Shared Storage](#without-shared-storage).

For which path fits your cluster, see [Choose a Model Loading Path](choose-a-model-loading-path.md).

## Before You Begin

- The Dynamo platform installed in the cluster. See [Install Dynamo](../../../../kubernetes/installation/install-dynamo.md).
- `kubectl`, `helm` 3, and `git`.
- A storage class that supports `ReadWriteMany`, such as Amazon EFS, Azure Files, Azure Managed Lustre, or Filestore. See [Model Storage Overview](../../../../kubernetes/installation/model-storage/overview.md).
- Cluster-admin access, to install the Model Express custom resource definitions (CRDs) and a ClusterRole.
- A Hugging Face token Secret named `hf-token-secret` in the namespace, for gated models and a higher rate limit:

  ```bash
  export NAMESPACE=your-namespace
  kubectl create secret generic hf-token-secret \
    --from-literal=HF_TOKEN=${HF_TOKEN} \
    -n ${NAMESPACE}
  ```

## Deploy the Server

<Steps>
<Step title="Get the Model Express chart">

The chart is not published to a Helm repository; install it from a checkout of the release that matches the client in your Dynamo images. Dynamo `main` uses 0.7.0:

```bash
git clone --depth 1 --branch v0.7.0 https://github.com/ai-dynamo/modelexpress.git
```

</Step>
<Step title="Install the CRDs">

The Kubernetes metadata backend stores the server's model registry and peer-to-peer source records as `ModelCacheEntry` and `ModelMetadata` resources. Helm installs missing CRDs but never updates existing ones, so apply them yourself:

```bash
kubectl apply -f modelexpress/helm/crds/modelexpress-crds.yaml
```

</Step>
<Step title="Write the chart values">

Create `mx-values.yaml`. Replace `<rwx-storage-class>` with your storage class, and size the volume for every model you serve:

```yaml
env:
  MX_METADATA_BACKEND: kubernetes
serviceAccount:
  rbac:
    enabled: true
persistence:
  enabled: true
  accessMode: ReadWriteMany
  storageClass: <rwx-storage-class>
  size: 500Gi
resources:
  requests:
    cpu: 1000m
    memory: 1Gi
  limits:
    cpu: 2000m
    memory: 2Gi
extraEnv:
  - name: HF_TOKEN
    valueFrom:
      secretKeyRef:
        name: hf-token-secret
        key: HF_TOKEN
```

- `MX_METADATA_BACKEND` is required; the server does not start without it. `kubernetes` needs no extra service. To use Redis instead, set it to `redis` and add `REDIS_URL`; the chart does not deploy Redis.
- `serviceAccount.rbac.enabled` creates the ClusterRole that lets the server manage its custom resources.
- The chart mounts the volume at `/root` and uses it as the server's cache directory. The resource values match the chart's `values-production.yaml`; the defaults (256 MiB memory limit) are sized for testing.

</Step>
<Step title="Install the server">

Install it in the same namespace as your DGDs, so the pods there can mount its volume:

```bash
helm install modelexpress ./modelexpress/helm \
  --namespace ${NAMESPACE} \
  -f mx-values.yaml
```

The release name `modelexpress` gives a Service named `modelexpress` on port `8001` and a volume claim named `modelexpress-pvc`.

</Step>
<Step title="Check the server">

```bash
kubectl rollout status deployment/modelexpress -n ${NAMESPACE}
kubectl exec -n ${NAMESPACE} deploy/modelexpress -- ./modelexpress-cli health
```

The health command prints `Status: ok` and the server version. The server's gRPC port does not answer plain HTTP, so do not probe it with `curl`.

</Step>
</Steps>

## Point Dynamo at the Server

Every component that fetches the model needs two things: `MODEL_EXPRESS_URL`, and the shared volume mounted as its Hugging Face cache.

<Steps>
<Step title="Set the server address and cache path">

Set them once for the whole graph with the DGD's `spec.env`, which applies to every component:

```yaml
spec:
  env:
    - name: MODEL_EXPRESS_URL
      value: http://modelexpress.${NAMESPACE}.svc.cluster.local:8001
    - name: HF_HUB_CACHE
      value: /home/dynamo/.model-express/cache
```

Replace `${NAMESPACE}` with the server's namespace, or fill it in with `envsubst` as in [Deploy with DGD](../../../../kubernetes/model-deployment/deploy-with-dgd.md). `HF_HUB_CACHE` points at the directory where the Model Express client in Dynamo looks for server downloads, so Dynamo, the client, and the engine all read the same files. See [Where the Files Land](how-model-express-works.md#where-the-files-land).

To set `MODEL_EXPRESS_URL` for every DGD in the cluster instead, set it in the Dynamo platform chart. The operator then adds it to the pods it creates:

```bash
helm upgrade dynamo-platform dynamo-platform-${RELEASE_VERSION}.tgz \
  --namespace ${PLATFORM_NAMESPACE} \
  --reuse-values \
  --set dynamo-operator.modelExpressURL=http://modelexpress.${NAMESPACE}.svc.cluster.local:8001
```

A `MODEL_EXPRESS_URL` in a DGD's `spec.env` or container `env` overrides the platform value.

</Step>
<Step title="Mount the cache volume">

Mount `modelexpress-pvc` at the same path in the frontend and in every worker. For each component in `spec.components`:

```yaml
    podTemplate:
      spec:
        containers:
        - name: main
          volumeMounts:
          - name: model-cache
            mountPath: /home/dynamo/.model-express/cache
        volumes:
        - name: model-cache
          persistentVolumeClaim:
            claimName: modelexpress-pvc
```

Keep `envFrom: hf-token-secret` on the workers: if the server cannot be reached, they fall back to downloading directly.

</Step>
<Step title="Deploy and verify">

Apply the DGD, then check the frontend's log for the server download:

```bash
kubectl logs -n ${NAMESPACE} -l nvidia.com/dynamo-component=Frontend --tail=-1 \
  | grep -E "ModelExpress|Server download|Found cached model"
```

On the first start of a new model, the log shows `Successfully connected to ModelExpress server` and `Server download succeeded for model: <model>`. Later pods ask the server again and log the same lines; the server answers from its cache on the volume without downloading from the hub. If you see `Using direct download` or `Falling back to direct download`, see [Troubleshoot Model Express](troubleshoot-model-express.mdx).

</Step>
</Steps>

## Without Shared Storage

When pods cannot share a volume, the server streams the files to each pod instead. Change the steps above as follows:

1. In `mx-values.yaml`, set `persistence.accessMode` to `ReadWriteOnce` and drop `storageClass` if your default class works. The server can now run in any namespace; use its Service's full DNS name in `MODEL_EXPRESS_URL`.
2. Add these to the DGD's `spec.env`:

   ```yaml
       - name: MODEL_EXPRESS_NO_SHARED_STORAGE
         value: "1"
       - name: MODEL_EXPRESS_CACHE_DIRECTORY
         value: /home/dynamo/.model-express/cache
   ```

   `MODEL_EXPRESS_CACHE_DIRECTORY` tells the Model Express weight loader, if you use it, to install streamed files into the same cache.
3. Replace the `modelexpress-pvc` volume in each component with an `emptyDir` sized for the model, mounted at the same path:

   ```yaml
           volumes:
           - name: model-cache
             emptyDir:
               sizeLimit: 200Gi
   ```

4. Optionally add `HF_HUB_OFFLINE=1` to `spec.env`. Without it, the engines still call the Hugging Face API on every replica; with it, pods fail to start when the server is down instead of downloading directly.

Each pod now streams its own copy from the server, so N replicas starting together cost N times the model size in server egress.

## Next Steps

- [Load Weights with Model Express](load-weights-with-model-express.mdx): add peer-to-peer weight transfer for scale-out
- [Verify and Monitor Model Express](verify-and-monitor-model-express.mdx): scrape the server's metrics
- [Model Express Helm chart](https://github.com/ai-dynamo/modelexpress/blob/v0.7.0/helm/README.md): every chart value, ingress, and Prometheus Operator resources
