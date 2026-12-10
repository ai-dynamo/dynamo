<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Global Discovery Service

The Global Discovery Service serves the pool and router lists that Global Routers and Pool Relays read
over HTTP. A Pool Relay registers its pool with `POST /pools` and renews it on a heartbeat. A Global
Router reads `GET /pools` for the pools it can route to. A Pool Relay reads `GET /routers`
to find each router replica that needs its state. With self-registration enabled, each router
renews its own membership through `POST /routers`.
`GET /healthz` reports whether the service is ready: whether its backend has answered once.

## Pool discovery

`--pool-discovery` chooses where the pool and router lists come from:

- `registrations` (default): the pools that Pool Relays register while their leases last. Router
  replicas come from repeated `--router <id>=<url>` flags by default. Set
  `--router-discovery registrations` for leased router self-registration.
- `karmada` or `mcs`: the EndpointSlices that Multi-Cluster Services imports, named the Karmada way or
  the standard way, joined with live registrations. A pool is listed while MCS imports a Ready
  Pool Relay endpoint for it and its registration lease lasts. MCS supplies the addresses; the
  registration supplies the model, capabilities, capacity, and location.

## Router self-registration

Enable `--pool-discovery registrations --router-discovery registrations` to accept
`POST /routers`. The body is `{"replica":"cluster/pod-uid","url":"http://10.42.0.5:50051"}`;
the reply is the same heartbeat interval and lease as `POST /pools`. Static `--router` flags
conflict with this mode. MCS/Karmada continue discovering router endpoints through EndpointSlices
and return 501 for router registration.

```bash
global-discovery-service --pool-discovery registrations --router-discovery registrations \
  --registration-storage dynamodb --dynamodb-table global-discovery \
  --dynamodb-region us-east-2
```

Use the [Global Frontend registration flags](../frontend/README.md#router-self-registration)
on each router. Advertise its individually reachable state listener, not a shared load balancer or
wildcard bind address. A cluster name plus Pod UID gives an incarnation ID that can survive a
container restart at the same endpoint. A replacement Pod or changed endpoint needs a new ID.

Registration assumes a trusted private network, as pool registration does. It is disabled by
default and is not an authentication mechanism: restrict access to GDS and the state listeners.
An ID's endpoint and DynamoDB writer region cannot change while its row exists, even after the
lease expires. Keep heartbeats for an incarnation in one region. DynamoDB Global Tables resolve
cross-region writes eventually; regional conditions do not provide a global ownership lock, so
incarnation IDs must be unique across regions. A stopped router expires by lease; no delete call is
needed, and DynamoDB TTL garbage-collects old rows after seven days.

`GET /routers` includes `complete`. Clients merge incomplete lists and remove missing replicas only
on complete lists. Startup and recovery from a DynamoDB error each require a full lease before lists
are complete; a remote-region registration past its lease stays visible for the configured replication
grace, with `complete: false`. Reads fail with 503 on storage errors or corrupt router rows.
Upgrade Pool Relays to a client that respects `complete` before enabling self-registration; older
clients ignore the field. New clients accept older services that omit it as complete.

## Registration stores

`--registration-storage` chooses where registrations are kept, with every `--pool-discovery` value:

- `memory` (default): in the process. Run one replica. A restart loses the registrations, and
  `GET /pools` reports `complete: false` until one lease has passed.
- `dynamodb`: in a DynamoDB table, so any number of replicas serve the same pools, and a restart loses
  nothing. As with `memory`, `complete` is `false` for one lease after a replica starts. A Global
  Table extends it across regions.
- `redis`: in a shared Redis 7.4+ primary. Redis expires each registration when its lease ends.
  All service replicas for one deployment use the same Redis database and namespace.

The DynamoDB design (item layout, leases, multi-region behavior, errors) is in
[`docs/dynamodb-store.md`](docs/dynamodb-store.md).

### Redis

Set `DYN_GLOBAL_DISCOVERY_REDIS_URL` to a `redis://` or `rediss://` primary URL.
The URL can include Redis ACL credentials and a database number. Run the service with:

```bash
global-discovery-service --registration-storage redis --redis-namespace production \
  --router-discovery registrations
```

`--redis-url` also accepts the URL. `--redis-namespace` defaults to `default`. Give each
deployment a distinct namespace if it uses the same Redis database. Omit
`--router-discovery registrations` when using static routers or Kubernetes discovery.
In MCS and Karmada modes, Redis stores pool registrations and Kubernetes supplies endpoints.

Discovery watches poll Redis every `--redis-poll-interval-secs` (default 1). New replicas and
replicas recovering from a Redis error report incomplete lists for one lease. Redis retains
a router incarnation's endpoint for seven days after its last heartbeat to prevent the same
ID from registering a different endpoint. Use an endpoint that routes to the Redis primary.

## Build and test

```bash
cargo build -p dynamo-global-discovery-service
cargo test -p dynamo-global-discovery-service
```

The DynamoDB tests run against an existing DynamoDB Local instance and skip when no endpoint is set.
No CI job starts DynamoDB Local yet, so in CI they skip; run them locally after changing the store. The tests of
`--dynamodb-ensure-table` build their client from the environment's credentials, which DynamoDB Local
accepts with any value:

```bash
export GDS_TEST_DYNAMODB_ENDPOINT=http://localhost:8000
export AWS_ACCESS_KEY_ID=test AWS_SECRET_ACCESS_KEY=test
cargo test -p dynamo-global-discovery-service
```

To exercise Redis leases, cross-replica visibility, and endpoint fencing, run against a local
Redis 7.4+ instance:

```bash
GLOBAL_ROUTER_TEST_REDIS_URL=redis://127.0.0.1:6379 \
  cargo test -p dynamo-global-discovery-service --lib backends::redis:: -- --ignored
```

Run the service against the memory store with one router replica:

```bash
cargo run -p dynamo-global-discovery-service -- \
    --pool-discovery registrations --router aws-ohio/global-router-0=http://10.42.0.5:50051
```

## Documentation

- [Registration storage](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/kubernetes/kv-aware-routing/global-discovery-service-storage.md):
  choose a store, create the table, grant access, run and verify.
- [Configuration reference](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/reference/components/global-discovery-service-configuration.md):
  every flag, the HTTP endpoints, and the DynamoDB item layout.
- Example manifest: [`container/global-discovery-service.yaml`](../../../container/global-discovery-service.yaml)
  (pools from Karmada).
