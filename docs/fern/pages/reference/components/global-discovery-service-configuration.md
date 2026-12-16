---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Global Discovery Service Configuration
subtitle: Flags, HTTP endpoints, and the DynamoDB and Cosmos DB item layouts
---

**Experimental.** The Global Discovery Service serves the pool and router lists that Global Routers and
[Pool Relays](../../kubernetes/kv-aware-routing/pool-relay.md) read over HTTP. This reference describes
the `global-discovery-service` binary. For choosing and setting up a registration store, see
[Global Discovery Service Registration Storage](../../kubernetes/kv-aware-routing/global-discovery-service-storage.md).

## Flags

`--help` groups the flags under six headings. A flag under the heading of another
`--pool-discovery` value fails at startup when you set it, and so does a DynamoDB or Cosmos DB flag
without its `--registration-storage` value, and `--lease-skew-secs` with the memory store. A flag left
at its default is never refused.

### All modes

| Flag | Default | Meaning |
| --- | --- | --- |
| `--listen <addr>` | `0.0.0.0:8080` | Address to serve on. Use `[::]:8080` on clusters with IPv6 Pods. |
| `--tls-cert-path <path>` | Unset | Serve HTTPS with this certificate. Requires `--tls-key-path`. |
| `--tls-key-path <path>` | Unset | Private key for `--tls-cert-path`. |
| `--pool-discovery <mode>` | `registrations` | Where the pool and router lists come from: `registrations`, `karmada`, or `mcs`. |
| `--registration-storage <store>` | `memory` | Where registrations are kept: `memory`, `dynamodb`, or `cosmosdb`. Each works with every `--pool-discovery` value. |
| `--heartbeat-interval-secs <n>` | `5` | How often a Pool Relay registers again. Must be above zero and below the lease. |
| `--lease-duration-secs <n>` | `15` | How long a registration lasts. Longer than the heartbeat interval and at most `86400` (one day). |

### With `--pool-discovery registrations`

| Flag | Default | Meaning |
| --- | --- | --- |
| `--router <id>=<url>` | None | A static Global Router replica. Repeat for each replica. IDs must be unique. Conflicts with `--router-discovery registrations`. |
| `--router-discovery <mode>` | `static` | `static` reads `--router` entries; `registrations` accepts trusted-network router registration using the selected registration store. |

### With `--pool-discovery karmada` or `mcs`

| Flag | Default | Meaning |
| --- | --- | --- |
| `--pool-service-suffix <suffix>` | `-pool-relay` | Each Pool Relay Service is named `<DGD name><suffix>`. Must not be empty. |
| `--frontend-service-suffix <suffix>` | `-frontend` | Each frontend Service is named `<DGD name><suffix>`. Must not be empty or overlap the Pool Relay suffix. |
| `--frontend-port-name <name>` | `http` | The frontend Service's named port for HTTP. Must not be empty. |
| `--router-namespace <ns>` | Required | Namespace of the Global Router Service. |
| `--router-service <name>` | Required | The Global Router Service, exported through MCS. |
| `--router-port-name <name>` | Required | The router Service's named port for state streams. |

These modes join EndpointSlices that MCS imports with registrations from `POST /pools`. A pool is
listed while MCS imports a Ready Pool Relay endpoint for it and its registration lease lasts. While a
replica cannot read the DynamoDB table or Cosmos DB container, it sees no renewals, so pools drop out
of its lists as their leases lapse on its clock. A pool that a Pool Relay registers through that
replica stays listed there, since the registration writes without reading.
The registration's `cluster_id` must match the MCS cluster ID or Karmada member cluster name.
MCS supplies relay identities and frontend addresses; the registration supplies the model,
capabilities, capacity, and location. Export each pool's frontend Service to supply its addresses.
The service needs read access to `endpointslices`. `karmada` reads slices named the Karmada way, and `mcs`
reads slices with the standard `multicluster.kubernetes.io` labels.

### With `--registration-storage dynamodb`

These flags work with every `--pool-discovery` value: in each mode the service keeps registrations.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--dynamodb-replication-grace-secs <n>` | `60` | With a Global Table, how long past its lease a pool stays listed when its last registration was written through another region's replica, since that region's renewals may arrive late. `complete` is `false` meanwhile. `0` drops such a pool when its lease lapses. At most `86400`. |
| `--dynamodb-table <name>` | None | Table name: 3 to 255 letters, digits, `_`, `-`, or `.`. Required with `--registration-storage dynamodb`. |
| `--dynamodb-region <region>` | SDK default chain (`AWS_REGION`) | Region of the table replica this process uses. |
| `--dynamodb-endpoint <url>` | Unset | Endpoint override, for DynamoDB Local. Must be an `http` or `https` URL. |
| `--dynamodb-poll-interval-secs <n>` | `2` | How often each replica reads the table again. `GET /pools` answers from these reads. This plus `--heartbeat-interval-secs` must be less than `--lease-duration-secs` plus `--lease-skew-secs`, so that a renewal shows before its lease runs out. |
| `--dynamodb-ensure-table` | Off | Create the table if it does not exist, and turn on its TTL if it is off. For development. Needs `dynamodb:CreateTable`, and for TTL `dynamodb:DescribeTimeToLive` and `dynamodb:UpdateTimeToLive`; without those two it logs a warning and starts. |

The `--dynamodb-*` flags apply only with `--registration-storage dynamodb`; giving one with another store is a startup error.

### With `--registration-storage cosmosdb`

These flags work with every `--pool-discovery` value. The container must already exist: the service
never creates it.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--cosmos-endpoint <url>` | Required | The Azure Cosmos DB for NoSQL account endpoint, such as `https://<account>.documents.azure.com:443/`. Must be `https`. |
| `--cosmos-database <name>` | Required | The database that holds the container. |
| `--cosmos-container <name>` | Required | The container, with partition key path `/pk` and TTL on (default `-1`). |
| `--cosmos-region <region>` | Required | The Azure region this replica runs in, such as `eastus`. Requests go to the account's nearest region first. |
| `--cosmos-credential <kind>` | `workload-identity` | How the service signs in through Microsoft Entra ID: `workload-identity` (AKS workload identity), `managed-identity` (the host's managed identity; `AZURE_CLIENT_ID` picks a user-assigned one), or `developer-tools` (the Azure CLI or Azure Developer CLI login, for development). |
| `--cosmos-poll-interval-secs <n>` | `2` | How often each replica reads the container again. `GET /pools` answers from these reads. This plus `--heartbeat-interval-secs` must be less than `--lease-duration-secs` plus `--lease-skew-secs`. |
| `--cosmos-replication-grace-secs <n>` | `60` | How long past its lease a pool stays listed when it was written to another region of the account than the one this replica reads, since its renewals may still be replicating. `complete` is `false` meanwhile. `0` drops such a pool when its lease lapses. At most `86400`. |

The `--cosmos-*` flags apply only with `--registration-storage cosmosdb`; giving one with another store is a startup error.

### With `--registration-storage dynamodb` or `cosmosdb`

| Flag | Default | Meaning |
| --- | --- | --- |
| `--lease-skew-secs <n>` | `2` | Clock skew allowed between replicas when evaluating leases. At most `86400`. Giving it with the memory store is a startup error. |

## Environment

| Variable | Meaning |
| --- | --- |
| `DYN_LOG` | Log level, for example `info`. |
| `AWS_REGION` | Region for `--registration-storage dynamodb` when `--dynamodb-region` is unset. |
| AWS credential variables and profile settings | Read by the AWS SDK default chain: environment, shared config, IRSA, EKS Pod Identity, or an instance role. |
| `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_FEDERATED_TOKEN_FILE` | With `--cosmos-credential workload-identity`, set by the AKS workload identity webhook. With `managed-identity`, `AZURE_CLIENT_ID` picks a user-assigned identity. |

## HTTP endpoints

Successful responses carry JSON bodies, and a reader ignores fields it does not know. Errors carry a
short plain-text reason, and `GET /healthz` answers with a status and an empty body.

| Method and path | Purpose | Success | Errors |
| --- | --- | --- | --- |
| `POST /pools` | Register a pool and renew its lease. | 200 with a lease | 400 for malformed JSON, 413 for a body over 64 KiB, 415 without `Content-Type: application/json`, 422 for an invalid registration or one the store cannot keep, 503 when the store is unreachable |
| `GET /pools` | List live pools. | 200 with a pool list | 503 when the backend is unreachable. With `dynamodb` or `cosmosdb`, only before the first read of the table. |
| `POST /routers` | Register a router incarnation and renew its lease. | 200 with a lease | 501 unless router registration is enabled; 400/413/415 for request errors, 422 for invalid or conflicting identity/endpoint, 503 on storage errors |
| `GET /routers` | List Global Router replicas. | 200 with a router list | 503 when the backend is unreachable |
| `GET /healthz` | Readiness: the backend has answered once. With DynamoDB or Cosmos DB, that follows the startup check that the table or container can be read and written. Later backend failures show in the answers to requests, not here. | 200 | 503 until the backend has answered |

### `POST /pools`

Request:

```json
{
  "key": {"cluster_id": "aws-west", "namespace": "dynamo", "dgd_name": "mocker-west-1"},
  "location": {"region": "us-west-2", "availability_zone": null, "datacenter": null},
  "model": "Qwen/Qwen3-0.6B",
  "capabilities": ["aggregated"],
  "frontends": ["http://10.43.1.2:8000/"],
  "capacity": [{"sku": "H100", "workers": 8}]
}
```

`capabilities`, `frontends`, and `capacity` default to empty lists. `model` must not be blank. Reply:

```json
{"heartbeat_interval_s": 5, "lease_duration_s": 15}
```

Register again within `heartbeat_interval_s`. If `lease_duration_s` passes with no successful
registration, the pool drops out of `GET /pools`. The heartbeat interval is above zero and below the lease.
Any caller may overwrite any pool: the last registration for a key wins. So the Pool Relays of one
pool must send the same registration, though lists may come in any order. If they differ, the pool's
listing switches between their versions at every heartbeat, and the service logs a warning that names
the pool.
In `karmada` and `mcs` modes, the listed frontend addresses come from MCS; the registration's
`frontends` are not used.

### `GET /pools`

```json
{
  "pools": [
    {
      "key": {"cluster_id": "aws-west", "namespace": "dynamo", "dgd_name": "mocker-west-1"},
      "location": {"region": "us-west-2", "availability_zone": null, "datacenter": null},
      "model": "Qwen/Qwen3-0.6B",
      "capabilities": ["aggregated"],
      "frontends": ["http://10.43.1.2:8000/"],
      "capacity": [{"sku": "H100", "workers": 8}],
      "relay_identities": []
    }
  ],
  "complete": true
}
```

| Field | Meaning |
| --- | --- |
| `pools[].model` | `null` when the service does not know the pool's model. |
| `pools[].relay_identities` | The identities of the Pool Relay allowed to stream the pool's state, such as `ip:10.43.66.175`. Empty in `registrations` mode. |
| `complete` | `true` when the service believes it lists every live pool; `false` when the list may be missing some. It is not an authoritative inventory: with `dynamodb`, an item that cannot be decoded is logged and left out, and another region's writes arrive by replication. With either store it is `false` until one lease has passed after the service starts: a `memory` store has only the registrations it received, and while a rollout moves the service to a DynamoDB table, Pool Relays may still register with the old replicas. With `dynamodb` it is also `false` while the table cannot be reached, and for one lease after, since Pool Relays could not renew meanwhile; and with a Global Table, while a pool from another region is listed past its lease (see `--dynamodb-replication-grace-secs`). `cosmosdb` behaves as `dynamodb`, with `--cosmos-replication-grace-secs`. In `karmada` and `mcs` modes, both the imported and registered pool lists must be complete. |

### `GET /routers`

```json
{"routers": [{"replica": "aws-ohio/pod-uid", "url": "http://10.42.0.5:50051/"}], "complete": true}
```

With `complete: false`, merge the response with known replicas and retain missing ones. Only a
complete response removes missing replicas. Clients accept older services without this field as
complete. Upgrade Pool Relays before enabling router self-registration, because older clients
ignore `complete`.

### `POST /routers`

Available with `--pool-discovery registrations --router-discovery registrations`. The default
static directory and MCS/Karmada return 501. Request:

```json
{"replica": "aws-ohio/pod-uid", "url": "http://10.42.0.5:50051/"}
```

`replica` is a nonempty incarnation ID of at most 256 bytes without whitespace or control characters.
`url` is an HTTP(S) authority with no credentials, query, fragment, or path other than `/`;
wildcard/unspecified and multicast addresses and port zero are rejected. It must address one replica's
state listener and be reachable from every Pool Relay. Validation does not verify network reachability.
The reply uses the same lease shape as `POST /pools`; repeat the registration to renew.

The endpoint, and with DynamoDB the writer region, are immutable for the row's lifetime. With Cosmos DB
the writer region may change, since an account's write region moves on a failover. A conflicting
registration returns 422 without changing the directory. Use globally unique incarnation IDs and renew through one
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
| `registration` | S | The registration as JSON, with `capabilities`, `frontends`, and `capacity` sorted and deduplicated. |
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

## Cosmos DB item layout

With `--registration-storage cosmosdb`, the container has partition key path `/pk`, and TTL on with a
default of `-1`, so each item's own `ttl` applies. Pools share the partition `pool`, so each poll is one
single-partition query:

| Field | Content |
| --- | --- |
| `id` | `pool-` and the BLAKE3 digest of the pool key. A key's parts may hold characters Cosmos DB refuses in an ID, at any length. |
| `pk` | `pool`. |
| `registration` | The registration, serialized to a JSON string rather than stored as a nested object, with `capabilities`, `frontends`, and `capacity` sorted and deduplicated. Parse the string to read its fields; a query cannot reach them. |
| `hash` | blake3 hex digest of `registration`, used to detect changes. |
| `renewed_at` | Unix milliseconds, on the accepting replica's clock, of the last stored registration. |
| `lease_s` | The lease duration the accepting replica granted, in seconds. |
| `written_in` | The region that took the last registration, as Cosmos DB names it, such as `eastus2`. |
| `ttl` | `604800`: Cosmos DB deletes the item seven days after its last write. Garbage collection only. |

Liveness and the replication grace are as for DynamoDB. A replica compares `written_in` with the region
that served each read, both taken from the reply that ended the request: with one write region, a
replica that reads from another region keeps every pool for the grace; with several write regions,
only pools written elsewhere. When the region that served a read is not known, every pool with a
`written_in` gets the grace. A registration is one upsert without a condition; when another region
takes it than the store last recorded, as after the account's write region moved, the item is written
again with that region. Each replica reads the partition with one
paginated query, at the account's Session consistency, every `--cosmos-poll-interval-secs`, so it
sees its own writes at once and other replicas' writes once replicated. The account's default
consistency must be Session, Bounded Staleness or Strong.

Router registrations use the partition `router`, with `id` set to `router-` and the BLAKE3 digest of the
replica ID, and fields `replica`, `url`, `writer_region` (strings), `renewed_at_ms`, `lease_ms`, and `ttl`
(numbers). A registration reads the row and replaces it if its ETag is unchanged, and writes it again
if another region took it than the row records.

## Cosmos DB roles

The service's identity needs a Cosmos DB data-plane role on the account. The built-in Data Contributor
role (`00000000-0000-0000-0000-000000000002`) is the one tested. Data-plane roles cannot create
containers, and the service never needs to. A custom role needs these data actions, which the startup
check tries one by one:

| Data action | Needed for |
| --- | --- |
| `Microsoft.DocumentDB/databaseAccounts/readMetadata` | Opening the container and the startup check. |
| `Microsoft.DocumentDB/databaseAccounts/sqlDatabases/containers/executeQuery` | Pool polls, `GET /routers`, and the startup check. |
| `Microsoft.DocumentDB/databaseAccounts/sqlDatabases/containers/items/upsert` | `POST /pools` and the startup check. |
| `Microsoft.DocumentDB/databaseAccounts/sqlDatabases/containers/items/read` | `POST /routers` and the startup check. |
| `Microsoft.DocumentDB/databaseAccounts/sqlDatabases/containers/items/create` | `POST /routers` and the startup check. |
| `Microsoft.DocumentDB/databaseAccounts/sqlDatabases/containers/items/replace` | `POST /routers` and the startup check. |

The startup check writes one item, `access-check`, in a partition of its own that no list reads, with a
`ttl` of 60 seconds. It never touches a pool or router item.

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
| A `--dynamodb-*` flag without `--registration-storage dynamodb`, a `--cosmos-*` flag without `--registration-storage cosmosdb`, or `--lease-skew-secs` with `memory` | Startup error. |
| No region from `--dynamodb-region` or the AWS SDK default chain | Startup error. |
| Table whose key schema is not `pk` (HASH, S) and `sk` (RANGE, S) | Logged and retried, as for an absent table. |
| Cosmos DB error, throttling, or transport failure while serving | As for DynamoDB: `POST /pools` returns 503, and `GET /pools` answers from the last read with `complete: false`. |
| Cosmos DB container missing, or its partition key not `/pk`, at startup | Logged and retried with a backoff of up to 30 seconds. The service does not serve until the check passes. |
| Cosmos DB unreachable at startup, or the identity cannot query, read, upsert, create, or replace items | Logged and retried, as above. The log names the action. |
| The workload identity's environment missing with `--cosmos-credential workload-identity` | Startup error. |
| Cosmos DB container with TTL off | A warning at startup. Items that nobody renews are never deleted. |
