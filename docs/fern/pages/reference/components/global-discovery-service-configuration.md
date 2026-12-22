---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Global Discovery Service Configuration
subtitle: Flags, HTTP endpoints, and the DynamoDB item layout
---

**Experimental.** The Global Discovery Service serves the pool and router lists that Global Routers and
[Pool Relays](../../kubernetes/kv-aware-routing/pool-relay.md) read over HTTP. This reference describes
the `global-discovery-service` binary. For choosing and setting up a registration store, see
[Global Discovery Service Registration Storage](../../kubernetes/kv-aware-routing/global-discovery-service-storage.md).

## Flags

`--help` groups the flags under four headings. A flag under the heading of another
`--pool-discovery` value fails at startup when you set it, and so does a DynamoDB flag without
`--registration-storage dynamodb`, which itself needs `--pool-discovery registrations`. A flag left at
its default is never refused.

### All modes

| Flag | Default | Meaning |
| --- | --- | --- |
| `--listen <addr>` | `0.0.0.0:8080` | Address to serve on. Use `[::]:8080` on clusters with IPv6 Pods. |
| `--tls-cert-path <path>` | Unset | Serve HTTPS with this certificate. Requires `--tls-key-path`. |
| `--tls-key-path <path>` | Unset | Private key for `--tls-cert-path`. |
| `--pool-discovery <mode>` | `registrations` | Where the pool and router lists come from: `registrations` or `mcs`. The deprecated value `karmada` works as `mcs` and logs a warning at startup. |

### With `--pool-discovery registrations`

| Flag | Default | Meaning |
| --- | --- | --- |
| `--registration-storage <store>` | `memory` | Where registrations are kept: `memory` or `dynamodb`. |
| `--heartbeat-interval-secs <n>` | `5` | How often a Pool Relay registers again. Must be above zero and below the lease. |
| `--lease-duration-secs <n>` | `15` | How long a registration lasts. Longer than the heartbeat interval and at most `86400` (one day). |
| `--router <id>=<url>` | None | A static Global Router replica. Repeat for each replica. IDs must be unique. Conflicts with `--router-discovery registrations`. |
| `--router-discovery <mode>` | `static` | `static` reads `--router` entries; `registrations` accepts trusted-network router registration using the selected registration store. |

### With `--pool-discovery mcs`

| Flag | Default | Meaning |
| --- | --- | --- |
| `--pool-service-suffix <suffix>` | `-pool-relay` | Each Pool Relay Service is named `<DGD name><suffix>`. Must not be empty. |
| `--frontend-service-suffix <suffix>` | `-frontend` | Each frontend Service is named `<DGD name><suffix>`. Must not be empty or overlap the Pool Relay suffix. |
| `--frontend-port-name <name>` | `http` | The frontend Service's named port for HTTP. Must not be empty. |
| `--router-namespace <ns>` | Required | Namespace of the Global Router Service. |
| `--router-service <name>` | Required | The Global Router Service, exported through MCS. A Service name: 1 to 63 lowercase letters, digits or `-`, starting and ending with a letter or digit. With Karmada, at most 55 characters: see [How This Mode Lists Pools](#how-this-mode-lists-pools). |
| `--router-port-name <name>` | Required | The router Service's named port for state streams. |
| `--cluster-region <cluster>=<region>` | None | A pool cluster's region, by the cluster's name in MCS, for a cluster whose imported slices give no region. The region has the format of a Kubernetes label value: 1 to 63 letters, digits, `-`, `_` or `.`, starting and ending with a letter or digit. Repeat for each cluster; each cluster once. |

#### What MCS Must Provide

This mode depends on the Multi-Cluster Services API (KEP-1645), not on one implementation of it, and
no flag names one. It works with an implementation that does the following:

1. Serves the `multicluster.x-k8s.io` `ServiceExport` API, at `v1beta1` or `v1alpha1`, in each pool
   cluster and in the router Service's cluster.
2. Imports each exported Service into the cluster that this service reads, as EndpointSlices with the
   standard `multicluster.kubernetes.io/service-name` and `multicluster.kubernetes.io/source-cluster`
   labels. The service also reads the slices that Karmada imports, which have neither label, by
   Karmada's names. It skips any other slice that has the `service-name` label but no
   `source-cluster` label, and logs a warning once for each such slice of a Pool Relay, frontend or
   router Service.
3. Lists the pods' addresses in those slices, with their `ready` conditions: one address for each Pool
   Relay, frontend and router replica, not one for each Service. It must do so for ClusterIP Services
   too, such as the Pool Relay Services that the operator creates. The slices keep the Services' port
   names, over TCP: the service skips a frontend or router slice without a TCP port of the name that
   `--frontend-port-name` or `--router-port-name` gives.
4. Names each source cluster with one name, which each Pool Relay's `--cluster-id` must repeat: the
   cluster's ID in its ClusterSet with an implementation that follows the About API, or the member
   cluster name with Karmada.

The network must also let pods reach each other's addresses between clusters, both ways: routers
reach frontends, and Pool Relays reach routers. The `topology.kubernetes.io/region` label on imported
slices is optional: `--cluster-region` gives the region of a cluster whose slices have none.

The service reads EndpointSlices, never `ServiceImport`s: the imported ones, and the router Service's
own. Each Pool Relay connects to every router replica to stream its pool's state, so it needs each
replica's own address, which only EndpointSlices list. KEP-1645 leaves the data path to each
implementation and makes imported EndpointSlices optional. Its model is a client that connects to a
Service through the ClusterSetIP of its `ServiceImport`. That model fits the opposite direction, in
which Global Routers connect to the Pool Relays. Global Routers do that today only for static pools,
which name their Pool Relay with `--pool-relay`, and not for the pools that this service lists.
[DEP #21087](https://github.com/ai-dynamo/dynamo/issues/21087) proposes it for listed pools,
including support in this mode for implementations that import no EndpointSlices. Today, with such
an implementation, this mode lists no pools and no router replicas, and only warns that the
EndpointSlices list nothing. Until Global Routers can connect to the Pool Relays that this service
lists, run the service with `--pool-discovery registrations` in that case. Do the same with an
implementation that has its own API group in place of `multicluster.x-k8s.io`. The two modes are
alternatives. In registrations mode, Pool Relays register their pools over HTTP, and routers are
listed with `--router` or register themselves with `--router-discovery registrations`.

#### How This Mode Lists Pools

This mode lists the pools whose Pool Relay Services MCS imports, and takes no registrations:
`POST /pools` answers 501, and `GET /routers` tells Pool Relays not to call it. A pool is listed
while MCS imports a Ready Pool Relay endpoint for it, so any number of replicas can run without shared
storage. MCS supplies the pool's key, relay identities and frontend addresses; export each pool's
frontend Service to supply its addresses. Global Routers learn what each pool serves from its Pool
Relays' state streams, so a Pool Relay's `--cluster-id` must be the MCS cluster ID or Karmada member
cluster name: a stream names its pool by that key. Two minutes after a stream opens, and every two
minutes after that, a Global Router checks that the service lists the stream's pool, and logs a warning
once for a pool that it does not. It also checks that the pool's relay identities include the address
the stream comes from. For a stream from another address, as when a Pool Relay's `--cluster-id` names
another cluster, it logs a warning once and counts each such check in
`dynamo_global_frontend_relay_address_mismatches_total`. This mode assumes a trusted network on which
pod addresses are reachable between clusters. Network address translation or a proxy between Pool
Relays and routers hides the Pool Relays' addresses, so every stream then gets that warning, and the
counter keeps rising. On EKS, the VPC
CNI translates pods' IPv4 addresses for traffic that leaves the VPC, unless
`AWS_VPC_K8S_CNI_EXTERNALSNAT` is `true` or `AWS_VPC_K8S_CNI_EXCLUDE_SNAT_CIDRS` lists the routers'
address ranges. Every stream also gets the warning with an MCS implementation that imports a Service's
IP rather than its pods' addresses, as Submariner's Lighthouse does for a ClusterIP Service such as the
Pool Relay Service that the operator creates. The warning also comes while a router's list of pools is
out of date, as when it cannot reach the service or MCS stops updating a cluster, and from a Pool Relay
that connects over IPv6 when its Service is IPv4-only, or the other way round: the operator's Pool
Relay Services are single-stack.

A pool's region is the `topology.kubernetes.io/region` label of its imported EndpointSlices, when the
MCS implementation sets it. A cluster whose slices give none takes its `--cluster-region`. A cluster
with neither is listed with its name as the region, and the service logs a warning once per cluster.
The rule is the same with every MCS implementation. Karmada sets no region label, so give each member
cluster's region in `--cluster-region`.

The service watches the EndpointSlices that the Kubernetes EndpointSlice controllers do not manage,
with the label selector `endpointslice.kubernetes.io/managed-by notin
(endpointslice-controller.k8s.io,endpointslicemirroring-controller.k8s.io)`, and reads each slice the
way it is named. A slice with the standard `multicluster.kubernetes.io/source-cluster` and
`multicluster.kubernetes.io/service-name` labels is read by them. A slice without the `source-cluster`
label that Karmada manages, named `imported-<cluster>-<source slice>` for a Service named
`derived-<service>`, is read by those names. The service also watches the router Service's own
EndpointSlices in `--router-namespace`, with the label selector
`kubernetes.io/service-name=<router Service>,endpointslice.kubernetes.io/managed-by=endpointslice-controller.k8s.io`,
which leaves out slices mirrored from hand-made Endpoints. It ignores every other slice, and needs
read access to `endpointslices` only.
Let one MCS implementation import Dynamo's Services into the cluster that the service reads. Where
two do, as while moving from one implementation to another, the service reads both, so a cluster that
they name differently has its pools and router replicas listed twice, once under each name. The
router replicas in the service's own cluster are the exception: it lists them once, under the name
that sorts first of those their imports have.
Karmada imports a Service as `derived-<name>`, which must fit a 63-character label value, so it
imports no Service whose name is longer than 55 characters: with the default `-pool-relay` suffix,
DGD names up to 44, and a `--router-service` of up to 55. The operator and this service apply no
implementation's own limit, so a longer name is exported and accepted, and Karmada does not import
it. The service then lists no such pool, and for the router Service it logs that the EndpointSlices
list nothing.
[A Pool Is Missing with Karmada](../../kubernetes/kv-aware-routing/pool-relay.md#a-pool-is-missing-with-karmada)
shows where Karmada reports the error.

The service sees only what MCS imports into the cluster it reads. With Karmada, reading a member
cluster, each pool's Pool Relay and frontend Services and the router Service need a `ServiceImport`
that Karmada propagates to that cluster, for pools in that same cluster too; the Karmada control plane
holds every exported Service's slices, so reading it needs none. To read the control plane, mount its
kubeconfig from a Secret, point `KUBECONFIG` at that file, and grant the read access above there.
Karmada also watches a member's `ServiceExport`s only while it has propagated at least one
`ServiceExport` there. Create each exported Service and its `ServiceExport` in its own cluster, not
through Karmada: Kubernetes copies a Service's labels onto its EndpointSlices, so for a Service that
Karmada propagated, deleting its `ServiceExport` can delete the Service's EndpointSlice too, and the
Service is not imported again until it changes. With other implementations, check where they import:
some import only into namespaces that exist in the cluster, or that they are set to watch.

An MCS implementation can drop a healthy cluster's imports for a while, as when its registry restarts or
the cluster's lease lapses, and then import them again one by one; an empty list looks like one whose
imports all went. So a pool or router replica that leaves stays listed for a minute, and a list is
partial for a minute after it empties or fills again, as after the service starts. After that minute,
an empty list is complete, so readers drop the last pool or replica once it is gone. Readers keep what
a partial list leaves out. An implementation that drops a cluster's imports deletes their
EndpointSlices one at a time. A pool or replica that leaves within a minute of the first of these
deletions that changed it stays listed as it was before that deletion, unless an EndpointSlice update
changed it or the service relisted EndpointSlices in between. An implementation that takes longer
than that minute to import every cluster again can make a list complete while pools are still missing
from it. A list cannot show
that MCS stopped updating it: while Karmada cannot reach a member, or its
control plane is down, the imports keep their last pools, frontend addresses and router replicas, and the
list stays complete. Routers send requests only to pools whose state streams are live, but an address
that changed meanwhile, as in a rollout, is not updated until MCS is back, and requests can reach
whichever pod has the old address by then.

Router replicas in the service's own cluster are listed from the router Service's own EndpointSlices,
which Kubernetes keeps current without MCS. So a router replica replaced while MCS cannot update its
imports is listed, and Pool Relays connect to it. For this, the service learns its cluster's name in
MCS from the imports: an imported router replica at the address of one of its own comes from its own
cluster. From then on, it lists its own replicas in place of every import from its own cluster, under
the name their imports have, as `<cluster>/<pod>`, and under the name it last used while no import is
at the address of one of them. Until it restarts, it leaves out every import under a name it learned,
even from a cluster that takes that name later. Until it learns a name, it lists the imports alone. So
a service that restarts while MCS cannot update its imports, after every router
replica in its cluster was replaced, lists the old ones until MCS imports a new one. A service that
reads the Karmada control plane has no router replicas of its own, so it lists imports only.

This mode trusts what MCS imports: whoever can export a Service named like a Pool Relay, frontend or
router Service, or write to an MCS implementation that does not authenticate its clients, can add
frontends or router replicas. An export of the router Service that lists the address of a router
replica in the service's own cluster also makes the service take the exporting cluster for its own:
it leaves out that cluster's router replicas, and may list its own under that cluster's name.

### With `--registration-storage dynamodb`

These flags work only with `--pool-discovery registrations`.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--lease-skew-secs <n>` | `2` | Clock skew allowed when evaluating leases. At most `86400`. |
| `--dynamodb-replication-grace-secs <n>` | `60` | With a Global Table, how long past its lease a pool stays listed when its last registration was written through another region's replica, since that region's renewals may arrive late. `complete` is `false` meanwhile. `0` drops such a pool when its lease lapses. At most `86400`. |
| `--dynamodb-table <name>` | None | Table name: 3 to 255 letters, digits, `_`, `-`, or `.`. Required with `--registration-storage dynamodb`. |
| `--dynamodb-region <region>` | SDK default chain (`AWS_REGION`) | Region of the table replica this process uses. |
| `--dynamodb-endpoint <url>` | Unset | Endpoint override, for DynamoDB Local. Must be an `http` or `https` URL. |
| `--dynamodb-poll-interval-secs <n>` | `2` | How often each replica reads the table again. `GET /pools` answers from these reads. This plus `--heartbeat-interval-secs` must be less than `--lease-duration-secs` plus `--lease-skew-secs`, so that a renewal shows before its lease runs out. |
| `--dynamodb-ensure-table` | Off | Create the table if it does not exist, and turn on its TTL if it is off. For development. Needs `dynamodb:CreateTable`, and for TTL `dynamodb:DescribeTimeToLive` and `dynamodb:UpdateTimeToLive`; without those two it logs a warning and starts. |

The `--dynamodb-*` flags and `--lease-skew-secs` apply only with `--registration-storage dynamodb`; giving one with the memory store is a startup error.

## Upgrade from `--pool-discovery karmada`

> [!WARNING]
> **Deprecated.** `--pool-discovery karmada` is deprecated, and stays accepted for at least one more
> release. It works as `mcs`, which reads the EndpointSlices that Karmada imports as well as those
> with the standard labels, and the service logs a warning at startup. Set `--pool-discovery mcs`
> instead.

Upgrade as [the next section](#upgrade-from-a-version-whose-registrations-named-a-model) describes.
Its step 2 gives `--cluster-region` for each member cluster, since Karmada labels no slice with a
region. Add the flag in the same change as the new image: Dynamo 1.8.0 does not take it.

To roll back to Dynamo 1.8.0, follow the reverse order at the end of the next section. For the Global
Discovery Service, set `--pool-discovery karmada` again before you change the image: 1.8.0's `mcs`
reads only slices with the standard labels, so it would list no pools or router replicas that Karmada
imports. Also remove `--cluster-region`, which 1.8.0 does not take.

## Upgrade from a version whose registrations named a model

Routers must learn pools' models from their state streams before the service stops listing them, and
the service must take registrations without a model before Pool Relays stop sending one. Dynamo 1.8.0
is such a version, with every `--pool-discovery` mode. Dynamo 1.7.0 is not: its Pool Relays register no
pools, and its Global Routers take pools only from `--pool`. From 1.7.0, set up discovery as for a new
deployment.

1. Upgrade the Global Routers.
2. Upgrade the Global Discovery Service. The steps for `mcs` apply to the deprecated `karmada` too.
   - With `mcs`, first remove every flag listed above under the `registrations` and
     `dynamodb` headings: these now stop the service at startup.
   - With `mcs`, the service now reads both naming schemes: the slices that Karmada imports, and
     those with the standard labels. 1.8.0 read only the standard ones with `mcs`, and only Karmada's
     with `karmada`. Where Karmada and another implementation import the same Services into the
     cluster it reads, see [How This Mode Lists Pools](#how-this-mode-lists-pools).
   - With `mcs`, also give `--cluster-region` for each cluster, unless the MCS implementation labels
     its slices with the region, as Karmada does not: otherwise its pools are listed under the
     cluster's name, not the region their Pool Relays registered. In
     [`global-discovery-service.yaml`](https://github.com/ai-dynamo/dynamo/blob/main/container/global-discovery-service.yaml),
     uncomment the example `--cluster-region` and repeat it for each cluster.
   - With `mcs`, replace every replica at once. Older replicas list only registered
     pools, under the registered regions, so a mix would list different pools from one request to the
     next. With the manifest,
     scale the Deployment to zero, then apply the new manifest, which sets one replica again:
     `kubectl -n global-discovery scale deployment/global-discovery-service --replicas=0`.
     Elsewhere, use `strategy: Recreate`. Routers and Pool Relays keep their last lists meanwhile.
   - With `registrations`, a rolling update works with `memory`. With `dynamodb`, replace every
     replica at once too: older replicas skip the pools that newer ones store, which have no model.
3. Upgrade the Pool Relays: set the new image in each `DynamoPoolRelay`'s Pod template. Until then,
   with `mcs`, each older Pool Relay warns once that it cannot register, and once that
   its registration lapsed, and keeps working.

To roll back, go in the reverse order: Pool Relays, then the Global Discovery Service, then the Global
Routers. An older router does not route a pool listed without a model, and an older service refuses a
registration without one. An older Pool Relay also needs `--routing-pool-region` with
`--routing-pool`. For a Pool Relay that the operator manages, set `region`, and `frontends` with it,
under `spec.globalDiscovery` of its `DynamoPoolRelay`. Do not set `DYN_RELAY_ROUTING_POOL_REGION` in its
Pod template: while `globalDiscovery` is set, the operator reserves that name, and a relay that sets it
is invalid and loses its Deployment and Service. An older service that reads MCS needs back any store
flags it had.

## Environment

| Variable | Meaning |
| --- | --- |
| `DYN_LOG` | Log level, for example `info`. |
| `AWS_REGION` | Region for `--registration-storage dynamodb` when `--dynamodb-region` is unset. |
| AWS credential variables and profile settings | Read by the AWS SDK default chain: environment, shared config, IRSA, EKS Pod Identity, or an instance role. |

## HTTP endpoints

Successful responses carry JSON bodies, and a reader ignores fields it does not know. Errors carry a
short plain-text reason, and `GET /healthz` answers with a status and an empty body.

| Method and path | Purpose | Success | Errors |
| --- | --- | --- | --- |
| `POST /pools` | Register a pool and renew its lease. | 200 with a lease | 501 with `mcs`, which takes no registrations; 400 for malformed JSON, 413 for a body over 64 KiB, 415 without `Content-Type: application/json`, 422 for an invalid registration or one the store cannot keep, 503 when the store is unreachable |
| `GET /pools` | List live pools. | 200 with a pool list | 503 when the backend is unreachable. With `dynamodb`, only before the first read of the table. |
| `POST /routers` | Register a router incarnation and renew its lease. | 200 with a lease | 501 unless router registration is enabled; 400/413/415 for request errors, 422 for invalid or conflicting identity/endpoint, 503 on storage errors |
| `GET /routers` | List Global Router replicas, and say whether the service takes pool registrations. | 200 with a router list | 503 when the backend is unreachable |
| `GET /healthz` | Readiness: the backend has answered once. With DynamoDB, that follows the startup check that the table can be read and written. Later backend failures show in the answers to requests, not here. | 200 | 503 until the backend has answered |

### `POST /pools`

Request:

```json
{
  "key": {"cluster_id": "aws-west", "namespace": "dynamo", "dgd_name": "mocker-west-1"},
  "location": {"region": "us-west-2", "availability_zone": null, "datacenter": null},
  "frontends": ["http://10.43.1.2:8000/"]
}
```

`frontends` defaults to an empty list. A registration says where the pool is, not what it serves:
Global Routers learn each pool's models from its Pool Relays' state streams. The service ignores
fields it does not know, such as the `model`, `capabilities` and `capacity` that older Pool Relays
send. Reply:

```json
{"heartbeat_interval_s": 5, "lease_duration_s": 15}
```

Register again within `heartbeat_interval_s`. If `lease_duration_s` passes with no successful
registration, the pool drops out of `GET /pools`. The heartbeat interval is above zero and below the lease.
Any caller may overwrite any pool: the last registration for a key wins. So the Pool Relays of one
pool must send the same registration, though lists may come in any order. If they differ, the pool's
listing switches between their versions at every heartbeat, and the service logs a warning that names
the pool.
With `mcs`, the service answers 501 with a plain-text reason: this mode takes no registrations.

### `GET /pools`

```json
{
  "pools": [
    {
      "key": {"cluster_id": "aws-west", "namespace": "dynamo", "dgd_name": "mocker-west-1"},
      "location": {"region": "us-west-2", "availability_zone": null, "datacenter": null},
      "frontends": ["http://10.43.1.2:8000/"],
      "relay_identities": []
    }
  ],
  "complete": true
}
```

| Field | Meaning |
| --- | --- |
| `pools[].relay_identities` | The addresses of the pool's Ready Pool Relay pods, such as `ip:10.43.66.175`, as its imported EndpointSlices list them; Submariner's Lighthouse lists the Pool Relay Service's IP instead. A Global Router logs a warning for a state stream for the pool from another address. Empty in `registrations` mode, where routers do not check. |
| `complete` | `true` when the service believes it lists every live pool; `false` when the list may be missing some. It is not an authoritative inventory: with `dynamodb`, an item that cannot be decoded is logged and left out, and another region's writes arrive by replication. With either store it is `false` until one lease has passed after the service starts: a `memory` store has only the registrations it received, and while a rollout moves the service to a DynamoDB table, Pool Relays may still register with the old replicas. With `dynamodb` it is also `false` while the table cannot be reached, and for one lease after, since Pool Relays could not renew meanwhile; and with a Global Table, while a pool from another region is listed past its lease (see `--dynamodb-replication-grace-secs`). With `mcs`, a run of MCS watch errors ends when the watch delivers an EndpointSlice change or finishes a relist, or after three minutes without an error. The list is `false` from the first error of a run that comes a minute or more after the run's first error, until the run ends. It is also `false` for a minute after the list empties or fills again, as after the service starts. A pool that leaves stays listed for a minute. |

### `GET /routers`

```json
{
  "routers": [{"replica": "aws-ohio/pod-uid", "url": "http://10.42.0.5:50051/"}],
  "complete": true,
  "accepts_pool_registrations": true
}
```

With `complete: false`, merge the response with known replicas and retain missing ones. Only a
complete response removes missing replicas. With `mcs`, a replica that leaves stays
listed for a minute, and a router list is also partial for a minute after it empties or fills again.
Clients accept older services without this field as complete. Upgrade Pool Relays before enabling router self-registration, because older clients
ignore `complete`.

`accepts_pool_registrations` is `false` with `mcs`, which takes no registrations. A Pool
Relay registers its pool only while it is `true`, and reads an older service without the field as
taking them.

### `POST /routers`

Available with `--pool-discovery registrations --router-discovery registrations`. The default
static directory and `mcs` return 501. Request:

```json
{"replica": "aws-ohio/pod-uid", "url": "http://10.42.0.5:50051/"}
```

`replica` is a nonempty incarnation ID of at most 256 bytes without whitespace or control characters.
`url` is an HTTP(S) authority with no credentials, query, fragment, or path other than `/`;
wildcard/unspecified and multicast addresses and port zero are rejected. It must address one replica's
state listener and be reachable from every Pool Relay. Validation does not verify network reachability.
The reply uses the same lease shape as `POST /pools`; repeat the registration to renew.

The endpoint and DynamoDB writer region are immutable for the row's lifetime. A conflicting registration
returns 422 without changing the directory. Use globally unique incarnation IDs and renew through one
region: DynamoDB Global Table conditions are regional, not global ownership locks. Registration assumes
a trusted network and provides no caller authentication. A stopped router expires by lease; TTL is
only garbage collection. Configure the frontend with paired `--router-replica-id` and
`--router-advertise-url`, together with `--global-discovery-url` and `--relay-view-port`.

Router lists are incomplete for one lease after startup and after the first successful read following
a storage error, and while remote registrations are retained under replication grace. Each router-list
request performs a fresh paginated regional query. A failed page or malformed router row returns 503.

## DynamoDB item layout

With `--registration-storage dynamodb`, the table has one item per pool. The partition key is `pk` (string),
the sort key is `sk` (string), and TTL is enabled on `expires_at`.

| Attribute | Type | Content |
| --- | --- | --- |
| `pk` | S | The constant `pool`. |
| `sk` | S | `<cluster_id>#<namespace>#<dgd_name>`, with `#` escaped as `\#` and `\` as `\\` in each part. At most 1,024 bytes, DynamoDB's limit for a sort key. |
| `registration` | S | The registration as JSON, with `frontends` sorted and deduplicated. |
| `hash` | S | blake3 hex digest of `registration`, used to detect changes. |
| `renewed_at` | N | Unix milliseconds, on the accepting replica's clock, of the last stored registration. |
| `lease_s` | N | The lease duration the accepting replica granted, in seconds. |
| `created_at` | N | Unix milliseconds of the first store of this key since it was last absent. |
| `expires_at` | N | TTL attribute in unix seconds: `renewed_at` plus seven days. Garbage collection only. |
| `written_in` | S | The region of the table replica the last registration was written through. Absent in items written before the service recorded it. |

A pool is live when `renewed_at + lease_s * 1000 + skew >= now` on the reading replica's clock, where
`skew` is `--lease-skew-secs`. A pool whose `written_in` is another region than the reader's stays
listed for `--dynamodb-replication-grace-secs` more, and `complete` is `false` while any pool is listed
that way. The store never expires a pool itself. A registration is one `UpdateItem`
without a condition. Each replica reads the table with one strongly consistent, paginated `Query` on
`pk = "pool"` every
`--dynamodb-poll-interval-secs`, and `GET /pools` answers from the last read, leaving out at once a pool
whose lease has lapsed since.

Router registrations use the same table, with `pk = "ROUTERS"`, `sk = replica`, and attributes
`url`, `writer_region` (strings), `renewed_at_ms`, `lease_ms`, and `expires_at` (numbers).
TTL remains renewal plus seven days. Router writes use conditional `UpdateItem`; router lists
use strongly consistent regional `Query`. Allow the `ROUTERS` partition in IAM policies that
restrict keys. The existing `pool` items and session-affinity table are unchanged.

## IAM actions

| Action | Needed for |
| --- | --- |
| `dynamodb:Query` | Pool polls, `GET /routers`, and the startup check. |
| `dynamodb:UpdateItem` | `POST /pools`, `POST /routers`, and the startup check, whose conditional write never writes. |
| `dynamodb:DescribeTable` | The startup check. |
| `dynamodb:CreateTable` | Only with `--dynamodb-ensure-table`. |
| `dynamodb:DescribeTimeToLive` | Only with `--dynamodb-ensure-table`. |
| `dynamodb:UpdateTimeToLive` | Only with `--dynamodb-ensure-table`. |

Grant them on the table ARN, in each region where the service runs a replica of a Global Table.

## Errors

| Condition | Result |
| --- | --- |
| DynamoDB error, throttling, transport failure, or missing table while serving | `POST /pools` returns 503. `GET /pools` answers from the last read of the table, with `complete: false` until a lease after the table answers again, and drops pools as their leases lapse. `GET /healthz` stays 200. |
| A pool key whose sort key is over 1,024 bytes | 422 from `POST /pools`, with the reason. Nothing is written. |
| An item that fails to decode | Logged and skipped. The rest of the list is served. |
| `--dynamodb-table` missing with `dynamodb` | Startup error. |
| `--dynamodb-poll-interval-secs` plus `--heartbeat-interval-secs` not below `--lease-duration-secs` plus `--lease-skew-secs` | Startup error. |
| A `--dynamodb-table` that DynamoDB would refuse, an empty `--dynamodb-region`, or a `--dynamodb-endpoint` that is not an `http` or `https` URL | Startup error. |
| Table absent at startup without `--dynamodb-ensure-table` | Logged with the table name and the create-table command, then retried. The service does not serve until the table exists. |
| DynamoDB or STS unreachable at startup, or the role cannot describe, read, or write the table | Logged and retried with a backoff of up to 30 seconds. The service does not serve until the check passes. |
| A `--dynamodb-*` flag or `--lease-skew-secs` without `--registration-storage dynamodb` | Startup error. |
| No region from `--dynamodb-region` or the AWS SDK default chain | Startup error. |
| Table whose key schema is not `pk` (HASH, S) and `sk` (RANGE, S) | Logged and retried, as for an absent table. |
