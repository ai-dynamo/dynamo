---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Pack Workers into a Topology Domain
subtitle: Keep each worker's pods inside one rack, zone or other domain with topologyConstraint.packDomain
---

Tensor-parallel and expert-parallel traffic between the pods of one worker is heavy. When those pods sit in different racks, it crosses slower links and the worker runs slower. A topology constraint tells Grove and KAI Scheduler to place a group of pods inside one domain of your cluster, such as a rack. This page sets one up for Dynamo 1.8 on Grove v0.2.0-beta1.

The constraint is a hard requirement: if no domain has room for the whole group, its pods stay Pending. It is also fixed when the DGD is created; to change it, delete and recreate the DGD.

## Before You Begin

- The Dynamo platform with Grove and KAI Scheduler, and a DGD that will run on the Grove path. Topology constraints do nothing on LWS.
- Node labels that describe your topology, the same key on every node, for example `topology.kubernetes.io/zone` and a rack label such as `example.com/rack`.

## Set Up Topology Placement

<Steps>
<Step title="Turn on topology-aware scheduling in Grove">

Grove's topology-aware scheduling is off by default, and Grove rejects new PodCliqueSets that carry a constraint while it is off. For Grove bundled with the platform chart:

```bash
helm upgrade dynamo-platform dynamo-platform-$RELEASE_VERSION.tgz \
  --namespace "$NAMESPACE" \
  --reuse-values \
  --set grove.config.topologyAwareScheduling.enabled=true
```

For Grove installed separately, set `config.topologyAwareScheduling.enabled=true` on its own chart:

```bash
helm upgrade grove oci://ghcr.io/ai-dynamo/grove/grove-charts --version v0.2.0-beta1 \
  --namespace <grove-namespace> \
  --reuse-values \
  --set config.topologyAwareScheduling.enabled=true
```

</Step>
<Step title="Check the node labels">

```bash
kubectl get nodes -L topology.kubernetes.io/zone,example.com/rack,kubernetes.io/hostname
```

Every GPU node needs a value for each key you will use.

</Step>
<Step title="Describe the topology to Grove">

Create one cluster-scoped `ClusterTopologyBinding` that maps domain names to node label keys, broadest first:

```yaml
apiVersion: grove.io/v1beta1
kind: ClusterTopologyBinding
metadata:
  name: gpu-fabric
spec:
  levels:
    - domain: zone
      key: topology.kubernetes.io/zone
    - domain: rack
      key: example.com/rack
    - domain: host
      key: kubernetes.io/hostname
```

```bash
kubectl apply -f gpu-fabric.yaml
kubectl get clustertopologybindings
```

Grove creates the matching KAI `Topology` from it. To use a KAI `Topology` you manage yourself, see Grove's [topology-aware scheduling guide](https://github.com/ai-dynamo/grove/blob/v0.2.0-beta1/docs/user-guide/topology-aware-scheduling.md#configure-scheduler-backend-topology-bindings).

</Step>
<Step title="Add the constraint to a new DGD">

Name the binding at the deployment level, then set the domain where you want packing. A component's domain must be the same as or narrower than the deployment's.

```yaml
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: vllm-disagg
spec:
  topologyConstraint:
    clusterTopologyName: gpu-fabric
    packDomain: zone          # optional: keep the graph in one zone
  components:
    - name: decode
      type: decode
      multinode:
        nodeCount: 2
      topologyConstraint:
        packDomain: rack      # each decode worker's pods share a rack
      # podTemplate and the rest of the component as before
```

| Where you set `packDomain` | What it packs |
| --- | --- |
| `spec.topologyConstraint` | Each PodGang of the graph. Grove copies the constraint to every gang, and KAI enforces it per gang, so a tail gang can land in a different domain from the anchor gang |
| A multinode component | Each replica of the worker: the leader and worker pods of one replica share a domain; different replicas can use different domains |
| A single-node component | That component's pods |

If you set only component-level constraints, `spec.topologyConstraint.clusterTopologyName` is still required and `packDomain` can be omitted. Admission rejects a domain the binding does not define, a binding that does not exist, and any later change to a constraint.

</Step>
<Step title="Check that the constraint is honored">

```bash
kubectl get dgd vllm-disagg -n "$NAMESPACE" \
  -o jsonpath='{.status.conditions[?(@.type=="TopologyLevelsAvailable")]}{"\n"}'
kubectl get pods -n "$NAMESPACE" -l app.kubernetes.io/part-of=vllm-disagg \
  -o custom-columns=POD:.metadata.name,NODE:.spec.nodeName
kubectl get nodes -L example.com/rack
```

`TopologyLevelsAvailable` is `True` with reason `AllTopologyLevelsAvailable` when every domain the DGD uses exists in the binding. Match each worker's `-ldr` and `-wkr` pods to their nodes' rack label: both should show the same rack.

</Step>
</Steps>

## Related Topics

- [Topology-Aware KV Transfer](../router/topology-aware-kv-transfer.md): route each request's decode to a worker near its prefill worker
- [Troubleshoot Orchestration](troubleshoot-orchestration.mdx#topology-constraint-errors)
- [Grove topology-aware scheduling](https://github.com/ai-dynamo/grove/blob/v0.2.0-beta1/docs/user-guide/topology-aware-scheduling.md)
- [`providerOverride`](../../../../reference/kubernetes-api/dynamo-graph-deployment.mdx#provideroverride): set Grove's own `topologyConstraint` instead of `packDomain`; you cannot combine the two in one DGD
