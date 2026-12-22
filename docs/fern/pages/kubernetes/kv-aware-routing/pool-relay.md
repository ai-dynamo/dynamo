---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Deploy the Pool Relay
subtitle: Discover existing workers and publish endpoint-local KV pool facts from Kubernetes
---

import { DeploymentPathSwitch } from "@/components/DeploymentPathSwitch";

<DeploymentPathSwitch />

**Experimental.** Deploy NVIDIA Dynamo's Pool Relay (formerly KV DC Relay) alongside existing inference workers.
The Relay uses the shared Dynamo runtime and universal publisher; it does not serve inference
requests or choose a destination data center. For the producer model, see
[Pool Relay Concepts](../../developer-guide/knowledge-base/modular-components/router/multi-dc-kv-routing.md).

## Prerequisites

- A Dynamo operator installation with the `DynamoWorkerMetadata` CRD.
- Ready inference workers using Kubernetes discovery in one Kubernetes namespace. They must
  advertise model cards, KV event sources, and a recoverable KV-state endpoint. Enabling a
  listener on Relay does not enable worker KV events.
- A container image built from a revision that includes `dynamo.pool_relay`, its Rust bindings,
  and the WAN protocol. Older released images may not contain this module; use the repository's
  [container build instructions](https://github.com/ai-dynamo/dynamo/blob/main/container/README.md)
  from the same revision.
- The workers' event-plane settings: direct ZeroMQ (ZMQ) over TCP, or NATS. Only the NATS variant
  requires a NATS server and its connection credentials.
- Network access to the Kubernetes API and advertised worker event/recovery endpoints. TCP
  recovery also needs a return path from workers to Relay's advertised response-stream address.
  The NATS variant additionally requires access to the workers' NATS server.
- `kubectl`, and `grpcurl` on the machine used for verification.
- Kubernetes support for native gRPC startup and readiness probes.

See [Using the Dynamo Frontend](dynamo-frontend.md) for worker KV-event configuration and
[Runtime Configuration](../../reference/components/runtime-configuration.mdx) for shared runtime settings.

## Deploy with the Operator

Use `DynamoPoolRelay` for active Relay replicas managed by the operator. Install an operator that
includes this CRD and use a Relay image built from the same revision. The image must run
`dynamo.pool_relay` with the `--sources-file` option; an older image with only
`dynamo.kv_dc_relay` will not start this workload.

Create the resource in the same Kubernetes namespace and with the same name as an existing DGD.
The DGD must use Kubernetes pod-mode discovery, have at least one worker, and avoid
`globalDynamoNamespace` on its workers and frontends. Its name must start with a lowercase letter,
contain only lowercase letters, digits, and hyphens, and be at most 52 characters so the operator
can create a `<dgd>-pool-relay` Service.

Save the following as `pool-relay-operator.yaml`. Replace the image and the cluster ID, then match
the transport settings to the DGD's workers. The cluster ID is a DNS-1123 subdomain of at most 128
characters, the format of a cluster's ID in its ClusterSet: lowercase letters, digits, `-` and `.`,
starting and ending with a letter or digit. The [operator sample](https://github.com/ai-dynamo/dynamo/blob/main/deploy/operator/samples/dynamo-pool-relay.yaml)
has the same fields.

```yaml
apiVersion: nvidia.com/v1alpha1
kind: DynamoPoolRelay
metadata:
  name: green
  namespace: inference
spec:
  clusterId: example-cluster
  replicas: 2
  podTemplate:
    spec:
      containers:
        - name: main
          image: REPLACE_WITH_RELAY_IMAGE
          env:
            - name: DYN_REQUEST_PLANE
              value: tcp
            - name: DYN_EVENT_PLANE
              value: zmq
```

```bash
kubectl -n inference get dgd green
kubectl apply -f pool-relay-operator.yaml
kubectl -n inference wait dynamopoolrelay/green --for=condition=Ready --timeout=300s
kubectl -n inference get dynamopoolrelay green -o jsonpath='{.status.endpoint}{"\n"}'
```

`Ready` means all requested Relay listeners are available. It does not mean that the DGD's models
or KV pools are ready. The endpoint is cluster-local and is empty after withdrawal or a failed
reconciliation. If `Ready` is False, inspect the condition reason with
`kubectl -n inference describe dynamopoolrelay green` and check the Relay Pod logs. To publish
serving load, set `DYN_SERVING_LOAD_PUBLISH=1` on the DGD's frontend Pods.

Ensure the target workers use Kubernetes pod-mode discovery. The controller does not infer discovery
compatibility from DGD annotations, environment variables, commands, or PodTemplates. If the Relay
does not discover workers, check the workers' discovery settings and the published source namespaces.

The controller reads worker namespaces from `status.components.<name>.runtimeNamespace` and follows
status-only namespace changes through the source file without rolling Relay Pods. The Relay's own
`DYN_NAMESPACE` keeps the existing base namespace derived from its Kubernetes namespace and name,
without a worker hash. This also provides the namespace for frontend load collection, whether or
not the DGD declares a frontend. Frontend status is not required or inspected.

If a required worker runtime namespace has not been published, `Ready` is Unknown with
reason `RuntimeNamespacePending`. Existing resources, the source file, and the endpoint remain
unchanged until the bindings are available. The controller does not derive missing worker namespaces
from resource names or worker hashes. The shared global Dynamo namespace remains unsupported.

The `podTemplate` follows DGD's Pod configuration shape. Put the image and transport environment
on its `main` container. You can also set image pull secrets, resources, and sidecars there. The
operator supplies the main command, listener ports and probes, source volume, service account,
and Relay identity environment variables; leave those out of the template. Reserved environment
names are `DYN_NAMESPACE`, `DYN_DISCOVERY_BACKEND`, `DYN_KUBE_DISCOVERY_MODE`, `DYN_SYSTEM_PORT`,
`DYN_TCP_RESPONSE_STREAM_HOST`, `DYN_TCP_RESPONSE_STREAM_PORT`, `DYN_CLUSTER_ID`, `DYN_RELAY_BIND`,
`DYN_RELAY_CONNECTION_REVISION`, `DYN_RELAY_NAMESPACES`, `DYN_RELAY_WATCH_ALL`,
`DYN_RELAY_ENDPOINT_PREFIXES`, `POD_NAME`, `POD_NAMESPACE`, and `POD_UID`, plus four registration
names when `globalDiscovery` is set (see
[Connect the Pool to Global Discovery](#connect-the-pool-to-global-discovery)). The main
container cannot use `envFrom` because it could override those values.

The manual manifest below runs one Relay replica and is not an HA deployment. Use it when the
operator does not manage your Relay.

### Connect the Pool to Global Discovery

To let Global Routers send requests to the pool, set `globalDiscovery` on the `DynamoPoolRelay`.
The Relay then finds the Global Routers through the Global Discovery Service and publishes the pool
to them as `<clusterId>/<namespace>/<name>`. When the Global Discovery Service runs with
`--pool-discovery registrations`, and `region` and `frontends` are set, the Relay also registers the
pool with it.

```yaml
spec:
  clusterId: example-cluster
  globalDiscovery:
    url: http://global-discovery.global-router.svc:8080/
    region: us-east-1
    frontends:
      - http://green.example.com:8000
```

- `url` is the root of the Global Discovery Service, and is required. The API server accepts only
  an absolute `http` or `https` URL with a host, of at most 512 characters, made only of the
  characters that RFC 3986 allows in a URL. It rejects a URL with user information, such as
  `https://user:password@discovery:8080`, so that no credentials sit in plain text in the
  `DynamoPoolRelay` or the Relay's Pod. The Relay parses the URL again when it starts, and does not
  start with one that it cannot parse, such as a URL with a port above 65535.
- `region` is the region that the pool registers in. Set it together with `frontends`, or
  neither: the API server rejects one without the other. Only a Global Discovery Service run with
  `--pool-discovery registrations` needs them: without them, the Relay does not register the pool.
  With MCS, the service places each pool by its cluster instead, as
  [Global Discovery Service Configuration](../../reference/components/global-discovery-service-configuration.md)
  describes. The region has the format of a Kubernetes label value, like the
  `topology.kubernetes.io/region` label: 1 to 63 letters, digits, `-`, `_` and `.`, starting and
  ending with a letter or digit.
- `frontends` are the HTTP(S) URLs that Global Routers send the pool's requests to. With MCS, the
  service finds the frontends through the imported frontend Services. The API server accepts only
  absolute `http` and `https` URLs with a host and without user information, and rejects an empty
  list, a frontend that is listed twice, contains a comma, or has a character that RFC 3986 does
  not allow in a URL, such as white space or a non-ASCII letter: the operator joins the frontends
  with commas, and the Relay splits them there. Like `url`, the Relay parses each frontend again
  when it starts, and does not start with one that it cannot parse, such as a URL with a port above
  65535.
- `clusterId` becomes the first part of the pool name. With MCS, it must be the name under which
  the Global Discovery Service lists this cluster's pools (see
  [Export to Other Clusters with MCS](#export-to-other-clusters-with-mcs)); with a Global Discovery
  Service run with `--pool-discovery registrations` and no MCS, any stable name that is unique per
  cluster works. A relay that an earlier operator stored with a `clusterId` outside the DNS-1123
  format can keep it, but the API server rejects `globalDiscovery` on it until its `clusterId` has
  the format.
- With `globalDiscovery` set, `DYN_RELAY_GLOBAL_DISCOVERY_URL`, `DYN_RELAY_ROUTING_POOL`,
  `DYN_RELAY_ROUTING_POOL_REGION`, and `DYN_RELAY_ROUTING_POOL_FRONTENDS` are reserved. Without it,
  the operator sets none of them, so a relay that sets them in its `podTemplate` keeps working. To
  move such a relay to `globalDiscovery`, remove those entries from its `podTemplate` in the same
  change. While one remains, `Ready` is `False` with reason `InvalidConfiguration`. If the spec has
  no other error, the operator applies none of the change: the running Relay and its Service stay
  as they were. Otherwise it deletes the Relay's Deployment and Service, as it does for any other
  invalid spec.
- Adding, changing, or removing `globalDiscovery` restarts the Relay's Pods.
- `Ready` reports the Relay's listeners, not its registration. The Relay's health field
  `routing_pool_unregistered_reason` says why the pool is not registered; see
  [Pool Relay Configuration](../../reference/components/pool-relay-configuration.md).

## Discovery Scope

The example assumes an existing Kubernetes namespace named `dynamo` and watches every Dynamo
namespace visible within it. Change the namespace consistently in the commands and RoleBinding
if your workers run elsewhere.

> [!IMPORTANT]
> `--namespaces` selects logical Dynamo namespaces, not Kubernetes namespaces. The current
> Kubernetes backend watches only the Relay pod's Kubernetes namespace. Workers in other
> Kubernetes namespaces are invisible even with `--watch-all` and cluster-wide RBAC.

`DYN_NAMESPACE` names Relay's own runtime endpoints and does not select the watched workers.
To narrow the visible logical scope, replace `--watch-all` with `--namespaces <dynamo-namespace>`.
Use the namespace in the workers' advertised endpoint identities, not an assumed Kubernetes name.

Before deployment, confirm discovery resources exist:

```bash
kubectl get crd dynamoworkermetadatas.nvidia.com
kubectl -n dynamo get dynamoworkermetadatas
kubectl -n dynamo get endpointslices \
  -l nvidia.com/dynamo-discovery-backend=kubernetes,nvidia.com/dynamo-discovery-enabled=true
```

This example uses pod-mode discovery, which joins ready EndpointSlices with worker metadata.
Worker Services must carry the discovery labels so their EndpointSlices are watched. Container-mode
discovery instead watches labeled Pods and needs Pod `get/list/watch` permissions; do not mix
discovery modes without checking the workers' registration mode.

## Deploy the Relay

Save the following manifest as `pool-relay.yaml`. Replace `REPLACE_WITH_RELAY_IMAGE` with your
image and set `--cluster-id` to your stable logical data-center name. Add `imagePullSecrets` if needed.
The manifest uses TCP requests and NATS events. For a deployment without NATS, apply the
[TCP-only settings](#tcp-only-local-planes-no-nats) below before deploying. Otherwise, replace
the sample NATS address with the workers' address and supply any credentials through Secrets.

The manifest runs one replica with `Recreate` updates. Restarting Relay changes its incarnation
and requires consumers to reconnect; this is not an HA deployment. CPU and memory values are
starting allocations, not sizing guarantees: pool count and expected unique blocks affect memory.

```yaml
apiVersion: v1
kind: ServiceAccount
metadata:
  name: pool-relay
---
apiVersion: rbac.authorization.k8s.io/v1
kind: Role
metadata:
  name: pool-relay
rules:
  - apiGroups: ["nvidia.com"]
    resources: ["dynamoworkermetadatas"]
    verbs: ["get", "list", "watch", "create", "update", "patch", "delete"]
  - apiGroups: ["discovery.k8s.io"]
    resources: ["endpointslices"]
    verbs: ["get", "list", "watch"]
---
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata:
  name: pool-relay
subjects:
  - kind: ServiceAccount
    name: pool-relay
    namespace: dynamo
roleRef:
  apiGroup: rbac.authorization.k8s.io
  kind: Role
  name: pool-relay
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: pool-relay
spec:
  replicas: 1
  strategy:
    type: Recreate
  selector:
    matchLabels:
      app.kubernetes.io/name: pool-relay
  template:
    metadata:
      labels:
        app.kubernetes.io/name: pool-relay
        nvidia.com/dynamo-discovery-backend: kubernetes
        nvidia.com/dynamo-discovery-enabled: "true"
    spec:
      serviceAccountName: pool-relay
      terminationGracePeriodSeconds: 60
      containers:
        - name: relay
          image: REPLACE_WITH_RELAY_IMAGE
          command: ["python3", "-m", "dynamo.pool_relay"]
          args: ["--cluster-id", "cluster-a", "--watch-all", "--bind", "0.0.0.0:5561"]
          env:
            - name: DYN_NAMESPACE
              value: relay
            - name: DYN_DISCOVERY_BACKEND
              value: kubernetes
            - name: DYN_KUBE_DISCOVERY_MODE
              value: pod
            - name: DYN_REQUEST_PLANE
              value: tcp
            - name: DYN_EVENT_PLANE
              value: nats
            - name: NATS_SERVER
              value: nats://nats.dynamo-system.svc.cluster.local:4222
            - name: DYN_SYSTEM_PORT
              value: "8081"
            - name: POD_NAME
              valueFrom:
                fieldRef:
                  fieldPath: metadata.name
            - name: POD_NAMESPACE
              valueFrom:
                fieldRef:
                  fieldPath: metadata.namespace
            - name: POD_UID
              valueFrom:
                fieldRef:
                  fieldPath: metadata.uid
          ports:
            - name: grpc
              containerPort: 5561
            - name: system
              containerPort: 8081
          startupProbe:
            grpc:
              port: 5561
              service: dynamo.kvrelay.v1.KvEventRelay
            periodSeconds: 5
            failureThreshold: 60
          readinessProbe:
            grpc:
              port: 5561
              service: dynamo.kvrelay.v1.KvEventRelay
            periodSeconds: 10
          resources:
            requests:
              cpu: "1"
              memory: 1Gi
            limits:
              memory: 4Gi
---
apiVersion: v1
kind: Service
metadata:
  name: pool-relay
  labels:
    nvidia.com/dynamo-discovery-backend: kubernetes
    nvidia.com/dynamo-discovery-enabled: "true"
spec:
  type: ClusterIP
  selector:
    app.kubernetes.io/name: pool-relay
  ports:
    - name: grpc
      port: 5561
      targetPort: grpc
```

Relay needs write access to worker metadata because its runtime registers its own endpoints.
The Role is namespaced; it does not grant cross-namespace discovery.
This example assumes a trusted cluster network. The Service exposes plaintext gRPC without
authentication; `ClusterIP` does not itself restrict which pods can connect. Use local
port-forwarding to inspect runtime diagnostic ports, which are not included in the Service.

### TCP-Only Local Planes (No NATS)

Use Kubernetes discovery, TCP requests, and direct ZMQ events for a deployment without a
messaging server. `DYN_EVENT_PLANE=zmq` selects ZeroMQ over TCP; `tcp` is not an event-plane value.
This is independent of the WAN Protobuf/gRPC listener on `5561`.

In the Relay container's `env` list, replace the request/event-plane entries with the following
and remove `NATS_SERVER`. Keep the other environment entries from the manifest:

```yaml
- name: DYN_REQUEST_PLANE
  value: tcp
- name: DYN_EVENT_PLANE
  value: zmq
- name: DYN_TCP_RESPONSE_STREAM_HOST
  valueFrom:
    fieldRef:
      fieldPath: status.podIP
- name: DYN_TCP_RESPONSE_STREAM_PORT
  value: "5562"
```

The fixed response-stream port is optional; without it, the runtime allocates a free port.
Port `5562` is used for worker responses to Relay's runtime requests, not for WAN subscriptions.
It does not need to be added to the WAN Service: workers connect to the advertised pod address.

Workers and other local event consumers must also use `DYN_EVENT_PLANE=zmq`. For an entirely
TCP-based request path, configure workers with `DYN_REQUEST_PLANE=tcp`. Changing Relay alone
does not migrate worker publishers. Keep worker KV-event publication enabled, and do not
register a ZMQ broker for these scopes when using direct mode.

Relay discovers direct ZMQ publishers through Kubernetes metadata and connects to their
advertised TCP addresses. Allow those pod-to-pod connections, worker recovery requests, and
the return path to Relay's response port. Publisher ports may be dynamically allocated;
opening only `5561` is insufficient. On multi-interface workers, set `DYN_EVENT_PLANE_HOST`
to a reachable IPv4 or IPv6 pod address if automatic selection advertises the wrong address.
Direct ZMQ publishers bind `0.0.0.0` for an advertised IPv4 address or `[::]` for an advertised
IPv6 address. Relay connects to the advertised address and the port assigned to that listener.

Discovery RBAC, the WAN Service, optional mTLS sidecar, and the gRPC checks below are unchanged.

### Apply the Manifest

```bash
kubectl -n dynamo apply -f pool-relay.yaml
kubectl -n dynamo rollout status deployment/pool-relay --timeout=300s
kubectl -n dynamo logs deployment/pool-relay --tail=100
```

## Verify Discovery and Published Metadata

Forward the listener to your machine:

```bash
kubectl -n dynamo port-forward service/pool-relay 5561:5561
```

In another terminal, query the protocol identity. The decimal marker below is `KVR1`
(`0x4B565231`); it is required by every Relay request.

```bash
grpcurl -plaintext -d '{"contractMarker":1263948337}' \
  localhost:5561 dynamo.kvrelay.v1.KvEventRelay/GetRelayInfo
```

Expect this shape; identity values vary per deployment and restart:

```json
{
  "protocolVersion": 1,
  "relay": {"drtInstanceId": "123", "relayIncarnation": "456"},
  "contractMarker": 1263948337
}
```

Then inspect catalog and readiness. Each command opens a stream; stop it with Ctrl-C after
the first update.

```bash
grpcurl -plaintext -max-msg-sz 8388608 \
  -d '{"contractMarker":1263948337,"subscriberId":"deployment-check-catalog"}' \
  localhost:5561 dynamo.kvrelay.v1.KvEventRelay/WatchKvPoolCatalog
```

```bash
grpcurl -plaintext -max-msg-sz 8388608 \
  -d '{"contractMarker":1263948337,"subscriberId":"deployment-check-readiness"}' \
  localhost:5561 dynamo.kvrelay.v1.KvEventRelay/SubscribeServingReadiness
```

Check these fields in the responses:

| Response | Expected fields |
| --- | --- |
| Catalog | `snapshot.pools[]`: a `producer`, the expected `servingEndpoint`, model `registrations`, and `querySemantics`. |
| Readiness | `entries[]`: expected `namespace` and `canonicalModelId`, `state`, and `members` with optional `poolId` links. |

For a ready disaggregated model, expect separate Prefill and Decode pools but one readiness
entry with both roles. LoRA readiness appears under the base entry's `adapters`, not as another
top-level entry. Catalog and readiness revisions are independent.

An empty catalog does not verify discovery; a passing pod probe does not prove model readiness.
These checks expose metadata, not CKF contents. CKF validation requires subscribing to an
advertised producer and validating its complete CBI1 snapshot and subsequent deltas.

## Expose the WAN Listener

The example Service is cluster-internal. A trusted in-cluster consumer can use
`pool-relay.dynamo.svc.cluster.local:5561`. Do not turn this plaintext Service into an
unrestricted LoadBalancer or expose the pod port to another data center directly.

For access across a trust boundary, terminate TLS in an external proxy and route only its
protected listener through your network ingress. Keep its upstream connection HTTP/2
and allow long-lived server streams. See the
[gRPC contract](https://github.com/ai-dynamo/dynamo/blob/main/lib/global/pool-relay/src/docs/grpc-contract.md)
for message sizes, reconnect behavior, and error reasons.

### Export to Other Clusters with MCS

To make a DGD a Global Router pool that other clusters reach through a Multi-Cluster Services (MCS)
implementation, set `export: ServiceExport` on its `DynamoPoolRelay`:

```yaml
spec:
  clusterId: example-cluster
  export: ServiceExport
```

The operator then creates a standard `multicluster.x-k8s.io` `ServiceExport` in the DGD's namespace
for the PoolRelay Service, `<dgd>-pool-relay`, and for the Service of each frontend component,
`<dgd>-<component name>` in lowercase with dots replaced by dashes. The same exports work with
every MCS implementation that reads standard `ServiceExport`s, so no setting names the
implementation. The Global Discovery Service reads the imported EndpointSlices of those Services to
list the pool, so the implementation must import them as
[What MCS Must Provide](../../reference/components/global-discovery-service-configuration.md#what-mcs-must-provide)
describes. It finds the frontends by a Service name suffix, `-frontend` by default, which matches
a frontend component named `Frontend`. The operator does not know that suffix, so a frontend
component with another name is exported but not found until the suffix matches it.

`export` takes one of these values:

- `ServiceExport` exports the pool.
- `None` exports nothing, and withdraws the exports that the relay controls.
- Unset, the pool is exported only while the operator has the
  [deprecated `mcsImplementation` setting](#move-off-the-deprecated-mcsimplementation-setting).

The operator writes `ServiceExport`s at the version that the cluster serves: `v1beta1` where the
cluster serves it, otherwise `v1alpha1`. It detects the API when it starts, so restart the operator
after you install an MCS implementation. Until then, a relay that asks for export reports
`ServiceExportUnavailable`.

The exports must reach the cluster where the Global Discovery Service reads them. Some
implementations import a Service only into the clusters that its `ServiceImport` is propagated to.
Karmada, for example, imports a Service only into those clusters, the pool's own cluster included,
and it watches a member's `ServiceExport`s only while it has propagated at least one
`ServiceExport` there. See the
[Global Discovery Service configuration](../../reference/components/global-discovery-service-configuration.md).

The operator exports a Service only while it exists, and a Service that does not exist yet is
exported once it does. It finds a frontend's Service by its name alone, whichever workload path
created it, so it also exports a Service of that name that someone else created in the DGD's
namespace. It exports the PoolRelay Service only while the relay controls it.

The operator applies no implementation's own limit on Service names. Karmada imports a Service under
the name `derived-<name>`, which must fit in a 63-character label value, so it imports no Service
whose name is longer than 55 characters. With Karmada, keep the DGD's name to 44 characters or
fewer, so that `<dgd>-pool-relay` fits, and each frontend Service's name to 55 characters or fewer.
The operator still exports a longer name, but Karmada does not import it, and the relay's `Exported`
condition cannot show that: see [A Pool Is Missing with Karmada](#a-pool-is-missing-with-karmada).

The `DynamoPoolRelay` owns these exports, so deleting it deletes them. They follow the relay's own
Service: the operator withdraws them whenever it withdraws that Service, for example when the DGD is
deleted or has no workers, or when the relay's `clusterId` names another cluster, as the relay's
`Ready` condition reports, and exports a DGD created again under the relay's name. Renaming or
removing a frontend component withdraws that component's export.
While the relay is an export's controller, the operator restores the export's DGD label and
controller reference if someone changes them. The operator leaves alone any `ServiceExport` that the
relay does not control: one that a user created, or one whose controller reference someone removed
or replaced. Such an export stays when the pool is withdrawn or stops being exported, and is not
deleted with the relay; once it is deleted, the operator creates its own while the relay asks for
export.

With MCS, set `clusterId` to the name under which the Global Discovery Service lists this cluster's
pools. Global Routers match the relay's state streams, which name the pool by its ID, to that
listing.

- With an MCS implementation that follows the About API, use the cluster's ID in its ClusterSet,
  which the `ClusterProperty` `cluster.clusterset.k8s.io` holds. Where the cluster serves that API,
  at `v1beta1` or `v1alpha1`, the operator withholds a relay whose `clusterId` differs from that ID;
  see `ClusterIDMismatch` below.
- With an implementation that names member clusters itself, such as Karmada, use the member cluster
  name. Where the cluster's `ClusterProperty` holds another ID, the operator withholds the relay all
  the same, whichever implementation imports the pool. To end the mismatch, give the member that ID
  as its name and as `clusterId`. Renaming a Karmada member means removing it from Karmada and
  joining it again.

The MCS implementation reports on each export in the export's status, with the conditions `Valid`,
`Ready` and `Conflict`; some implementations, such as Karmada, write none. While the relay asks for
export, the operator reports on the pool's exports in the relay's `Exported` condition: `True` once
the Services that the pool can export are exported, `False` with reason `ClusterIDMismatch` while
the operator withholds the relay for its `clusterId`, `False` with reason `Withdrawn` while the
relay is withdrawn for any other reason, and otherwise `False` with the reason of the pool's first
problem below; its message lists every problem. When the condition changes, the operator also
records a Warning event for each problem. `kubectl describe dynamopoolrelay <name>` shows both. Once
the operator has withdrawn the exports of a relay that does not ask for export, it removes the
relay's `Exported` condition.

| Reason | Meaning |
| --- | --- |
| `ServiceExportUnavailable` | The relay asks for export, but the cluster did not serve the `multicluster.x-k8s.io` `ServiceExport` API when the operator started. Install an MCS implementation, then restart the operator. |
| `ServiceNotOwned` | A Service named `<dgd>-pool-relay` exists, but the relay does not control it, so it is not exported. |
| `InvalidServiceName` | No Service can have a name that the pool needs, so that Service is not exported. For example, a frontend component's Service name, `<dgd>-<component name>`, is longer than 63 characters. |
| `NoFrontend` | The DGD has no frontend component, so the Global Router has nowhere to send the pool's requests. |
| `ClusterIDMismatch` | The relay's `clusterId` differs from the cluster's ID in its ClusterSet. Global Routers match a relay's state to a pool by `clusterId`, namespace and name, so where the MCS implementation lists the pool under the cluster's ID, they would not match this relay's state to this cluster's pool. If the cluster that `clusterId` names has a pool of the same namespace and name, they would take this relay's models and load as that pool's, and could send that pool requests for models that only this cluster serves. So the operator withholds the relay until its `clusterId` matches, whichever implementation imports the pool: it removes the relay's Deployment and Service and the pool's exports, and the relay's `Ready` condition is `False` with this reason too. The operator watches the property, so creating, changing or deleting it checks every pool again. It skips the check when the cluster has no such property, or did not serve the About API when the operator started. |
| `ExportFailed` | Listing, creating, repairing or deleting an export, or reading one of the pool's Services, failed. The operator retries with backoff. |

#### Move Off the Deprecated mcsImplementation Setting

> [!WARNING]
> **Deprecated.** The operator setting `dynamo-operator.dynamo.multiCluster.mcsImplementation` is
> deprecated and will be removed. Its two values, `mcs` and `karmada`, now do the same: the operator
> exports each relay that leaves `export` unset, and refuses to start in a cluster that does not
> serve the `ServiceExport` API. It logs a deprecation message when it starts with the setting.

To move off the setting:

1. Upgrade the Helm release with the setting still in place, so that the `DynamoPoolRelay` CRD has
   `spec.export`. Earlier CRDs have no such field.

2. Set `export: ServiceExport` on each relay that is to stay exported:

   ```bash
   kubectl -n inference patch dynamopoolrelay green --type merge -p '{"spec":{"export":"ServiceExport"}}'
   ```

3. Clear `dynamo-operator.dynamo.multiCluster.mcsImplementation` and upgrade the Helm release again.
   The operator restarts without the setting and withdraws the exports of the relays that leave
   `export` unset.

## Optional mTLS Sidecar

Mutual TLS (mTLS) is optional and implemented outside Relay. Relay has no built-in TLS configuration,
certificate loading, or authentication. For a protected deployment:

1. Change Relay's bind address to `127.0.0.1:5561`.
2. Add a gRPC-capable sidecar that accepts authenticated TLS connections on a separate pod port
   and forwards HTTP/2 to `127.0.0.1:5561`, without retries or buffering.
3. Mount the sidecar's certificate, key, and trust bundle from Secrets; configure client
   authorization, certificate rotation, and expiry monitoring in the sidecar.
4. Point the Service at the proxy port only; keep Relay's port `5561` bound to loopback.
5. Replace the pod-IP gRPC probes from the example: they cannot reach a loopback-only listener.
   Use probes suitable for your proxy and a local Relay check; native Kubernetes gRPC probes do
   not authenticate through mTLS.

The sidecar's image and configuration depend on your organization's proxy and PKI.

For local inspection after this change, forward directly to Relay's loopback listener:

```bash
kubectl -n dynamo port-forward deployment/pool-relay 5561:5561
```

The plaintext `grpcurl` commands above still apply. This checks Relay through the Kubernetes
tunnel, not the externally exposed mTLS path.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Module or binding import fails | The image must include this Relay revision and matching Python/Rust bindings. |
| Kubernetes discovery reports forbidden | Check the ServiceAccount, RoleBinding namespace, and metadata/EndpointSlice permissions. |
| Missing pod identity | Supply `POD_NAME`, `POD_UID`, and `POD_NAMESPACE` through the Downward API. |
| Running pod, empty catalog | Check the Kubernetes namespace, logical filters, ready discovery-labeled EndpointSlices, metadata, KV event advertisements, and recovery endpoints. |
| NATS connection failure | Match workers' NATS address and credentials; allow DNS and event-plane egress. |
| Missing events or load with ZMQ | Check worker/Relay event-plane settings, publisher discovery metadata, and reachability of advertised pod addresses and ports. |
| TCP recovery timeout | Check Relay-to-worker recovery connectivity and the worker-to-Relay response-stream address/port. |
| Catalog present, model not ready | Inspect the readiness stream's missing roles and member availability. Pool presence alone is not readiness. |
| Listener unavailable | Check bind errors, pod logs, Service selectors, network connectivity, and whether a sidecar requires TLS. |
| No Relay Deployment, `Ready` is `False` with reason `ClusterIDMismatch` | Set `clusterId` to the cluster's ID in its ClusterSet, which `kubectl get clusterproperty cluster.clusterset.k8s.io -o jsonpath='{.spec.value}'` prints. If the relay's `podTemplate` sets `DYN_RELAY_ROUTING_POOL` (`<cluster>/<namespace>/<DGD>`), set its cluster to the same ID in the same edit, or the Relay exits at startup. The operator then publishes the relay again. With Karmada, the member cluster's name must be that ID too: remove the member from Karmada and join it again under that name. |
| With `--pool-discovery mcs`, `GET /pools` and `GET /routers` list nothing, and the Global Discovery Service warns that the EndpointSlices list nothing | In the cluster that the service reads, run `kubectl get endpointslices -A -l multicluster.kubernetes.io/service-name`. Karmada's imports lack that label: with Karmada, see [A Pool Is Missing with Karmada](#a-pool-is-missing-with-karmada). With another implementation, if the command finds none, the implementation imports no EndpointSlices. KEP-1645 allows that, for clients that connect through a ClusterSetIP. This mode needs the slices, because each Pool Relay connects to every router replica. Global Routers do not yet connect to the Pool Relays that the service lists. Until they do, run the service with `--pool-discovery registrations` instead, set `region` and `frontends` on each relay, and list the routers with `--router` or `--router-discovery registrations`. See [What MCS Must Provide](../../reference/components/global-discovery-service-configuration.md#what-mcs-must-provide). |
| Client reports an oversized message | Raise client/proxy receive limits to match the Relay message limit. |
| Resource exhaustion | Inspect the machine-readable error reason; distinguish admission limits from lag or snapshot progress timeout. |

### A Pool Is Missing with Karmada

With Karmada, a relay's `Exported` condition can be `True` while the Global Discovery Service does
not list the pool in `GET /pools`. Karmada writes no status on `ServiceExport`s, so the operator
cannot see whether Karmada imported them. Karmada reports its import errors on its control plane:
its own API server and controllers, which run in the `karmada-system` namespace of the cluster that
hosts Karmada. You reach that API server with Karmada's own kubeconfig, which `karmadactl init`
writes to `/etc/karmada/karmada-apiserver.config`. Someone with access only to member clusters needs
the Karmada administrator to run the checks below.

**A Service name longer than 55 characters.** Karmada names the imported Service `derived-<name>`,
which does not fit in 63 characters. Each time Karmada tries to create it, it records a
`SyncDerivedServiceFailed` Warning event on the Service's `ServiceImport`, with a message that the
name must be no more than 63 characters:

```bash
kubectl --kubeconfig /etc/karmada/karmada-apiserver.config -n <namespace> \
  describe serviceimport <service>
```

A Service without a `ServiceImport`, as when the Global Discovery Service reads the control plane,
gets no event, but Karmada's controller manager logs the error. Run this in the cluster that hosts
Karmada:

```bash
kubectl -n karmada-system logs deploy/karmada-controller-manager | grep 'derived-<service>'
```

Give the Service a name of 55 characters or fewer. A DGD cannot be renamed, so create a DGD under a
shorter name, with its relay, move traffic to it, then delete the old DGD. The router Service that
`--router-service` names has the same limit; when Karmada cannot import it, the Global Discovery
Service logs that the EndpointSlices list nothing for the router Service.

**No `ServiceImport` in the cluster that the Global Discovery Service reads.** Karmada imports a
Service only into the clusters that its `ServiceImport` is propagated to. See
[How This Mode Lists Pools](../../reference/components/global-discovery-service-configuration.md#how-this-mode-lists-pools).

## Clean Up

Remove only the resources created by this guide; retain the existing workers and namespace:

```bash
kubectl -n dynamo delete -f pool-relay.yaml
```

For all CLI and tuning options, see [Pool Relay Configuration](../../reference/components/pool-relay-configuration.md).
