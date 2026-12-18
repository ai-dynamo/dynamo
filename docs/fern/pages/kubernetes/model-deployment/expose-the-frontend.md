---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Expose the Frontend
subtitle: Route external traffic to a DynamoGraphDeployment's Frontend with a Kubernetes Ingress, a LoadBalancer Service, or the Inference Gateway.
---

import { DeploymentPathSwitch } from "@/components/DeploymentPathSwitch";

<DeploymentPathSwitch />

The [DGD Guide](deploy-with-dgd.md) reaches the Frontend with `kubectl port-forward`, which is fine for a smoke test but not for production traffic. This page shows how to give the Frontend a stable external address. Whatever the API version, the operator creates a `ClusterIP` Service named `<name>-frontend` (where `<name>` is `metadata.name`) on port 8000 for the Frontend component — the options below route external traffic to that Service. Choose one of three paths depending on what your cluster runs.

| Path | Use when |
|---|---|
| Kubernetes Ingress | You have an ingress controller (NGINX, etc.) and want a host-routed HTTP(S) entry point |
| LoadBalancer Service | You want a cloud load balancer and manage routing yourself |
| Inference Gateway (GAIE) | You want Gateway API model-aware routing across multiple deployments |

## Option 1: A Kubernetes Ingress

Point a standard Kubernetes [Ingress](https://kubernetes.io/docs/concepts/services-networking/ingress/) at the operator-created `<name>-frontend` Service. This requires an ingress controller (NGINX, etc.) already installed in the cluster:

```yaml
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: dynamo-frontend
  annotations:
    nginx.ingress.kubernetes.io/backend-protocol: HTTP
spec:
  ingressClassName: nginx
  rules:
  - host: dynamo.example.com
    http:
      paths:
      - path: /
        pathType: Prefix
        backend:
          service:
            name: vllm-agg-frontend       # <name>-frontend from your DGD
            port:
              number: 8000
  tls:
  - hosts:
    - dynamo.example.com
    secretName: dynamo-tls
```

The operator creates the Ingress object; the controller provisions the actual address.

> [!NOTE]
> The `nvidia.com/v1alpha1` API had a convenience `ingress` field on the Frontend component that generated this Ingress (or a service-mesh VirtualService) for you. That field is **not** part of `nvidia.com/v1beta1` — author the Ingress directly as shown above, or use a LoadBalancer Service (Option 2). See the [API Reference](../../reference/kubernetes-api/full-api-reference.mdx#ingressspec) for the v1alpha1 field.

## Option 2: A LoadBalancer Service

To skip an Ingress and use a cloud load balancer directly, create a second Service of `type: LoadBalancer` next to the operator-created `<name>-frontend` Service. `kubectl expose service` copies the selector and port 8000 from that Service. Write the new Service to a file first, so you can add cloud load-balancer annotations before it is created:

```bash
kubectl expose service <name>-frontend \
  --name=<name>-frontend-lb --type=LoadBalancer --target-port=http \
  --labels=app.kubernetes.io/name=<name>-frontend-lb \
  -n <namespace> --dry-run=client -o yaml > <name>-frontend-lb.yaml
```

`--target-port=http` routes to the Frontend container's named HTTP port, including when `DYN_HTTP_PORT` sets a custom port. The Service still exposes port 8000. `--labels` replaces the labels that would otherwise be copied from `<name>-frontend`, so the new Service does not carry the operator's Dynamo discovery labels.

If your cloud needs load-balancer annotations, add them under `metadata.annotations` in `<name>-frontend-lb.yaml` now. Some annotations are read only when the Service is created. For example, the [AWS Load Balancer Controller](https://kubernetes-sigs.github.io/aws-load-balancer-controller/latest/guide/service/annotations/) says to set `service.beta.kubernetes.io/aws-load-balancer-type` at creation, and changing it on an existing Service can leave the load balancer misconfigured. To change such an annotation later, delete the Service and create it again. Then create the Service and wait for its address:

```bash
kubectl apply -f <name>-frontend-lb.yaml
kubectl get svc <name>-frontend-lb -n <namespace> -w   # wait for EXTERNAL-IP
```

Send requests to the external IP on port 8000.

> [!NOTE]
> Do not change the type of `<name>-frontend` itself (for example with `kubectl patch svc`). The operator manages that Service and resets it to `ClusterIP`, and the `nvidia.com/v1beta1` API has no field that sets its type. The DGD does not own `<name>-frontend-lb`: delete it with `kubectl delete svc <name>-frontend-lb -n <namespace>` when you delete the deployment.

## Option 3: The Inference Gateway (GAIE)

The [Gateway API Inference Extension (GAIE)](../kv-aware-routing/gateway-api.mdx) is a different mechanism: instead of exposing one Frontend, it puts a Gateway in front of one or more deployments and makes model-aware routing decisions in an Endpoint Picker Plugin (EPP). The Frontend runs with `--router-mode direct` and respects the EPP's routing. Use GAIE when you serve multiple models or deployments behind one address. See [Inference Gateway (GAIE)](../kv-aware-routing/gateway-api.mdx).

> [!NOTE]
> A Kubernetes Ingress and GAIE are independent. An Ingress (Option 1) exposes a single Frontend Service; GAIE routes across deployments through the Gateway API and does not use an Ingress.

## Related pages

- [Inference Gateway (GAIE)](../kv-aware-routing/gateway-api.mdx) — Gateway API model-aware routing.
- [API Reference — IngressSpec](../../reference/kubernetes-api/full-api-reference.mdx#ingressspec) — full field reference.
