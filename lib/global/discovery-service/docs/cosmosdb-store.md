<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Azure Cosmos DB registration storage for the Global Discovery Service

Design for `--registration-storage cosmosdb`, the Azure counterpart of
[`--registration-storage dynamodb`](dynamodb-store.md). It keeps pool
registrations, and router replicas with `--router-discovery registrations`,
in one Azure Cosmos DB for NoSQL container that every replica of the service
shares, in one region or across an account's regions.

The service's contract and the store's behaviour do not change: leases,
completeness, the polled view, watches, flapping, and the replication grace
are the DynamoDB store's, and that note describes them. This one covers what
differs: the item layout, how a replica knows which region a write went to,
the startup check, access, and cost.

## One polled store, two tables

The DynamoDB store's logic, apart from reading and writing items, is now
`backends/polled.rs`. It works over a small trait:

```rust
trait PoolTable {
    fn name(&self) -> &str;                       // for errors and logs
    fn check(&self, key: &PoolKey) -> Result<(), DiscoveryError>; // refuse before writing
    async fn write(&self, record: &Record) -> Result<(), DiscoveryError>;
    // every pool item, and the region that served the read
    async fn read(&self) -> Result<(Vec<Stored>, Option<String>), DiscoveryError>;
}
```

`DynamoDbPoolStore` and `CosmosDbPoolStore` each wrap a `PolledPoolStore`
over their own table and keep their public API. The DynamoDB store's
behaviour and tests are unchanged. Its poller's log messages now say "the
table", and their `table` field reads `DynamoDB table <name>`.

## What is stored

One container, partition key path `/pk`, holding two logical partitions:

| `pk` | `id` | Holds |
|---|---|---|
| `pool` | `pool-` and the BLAKE3 digest of the pool key's three parts, each length-prefixed | a pool registration |
| `router` | `router-` and the BLAKE3 digest of the replica ID | a router replica |

Cosmos DB refuses `/`, `\`, `?` and `#` in an ID, and a pool key's parts may
hold any character at any length, so the ID is a digest: there is no escaping
and no key too long to store, so `check` refuses nothing. A reader checks that
an item's ID is the digest of the key in its registration, as the DynamoDB
reader checks the sort key.

A pool item:

| Field | Content |
|---|---|
| `id`, `pk` | as above |
| `registration` | the `PoolRegistration` as JSON, lists sorted and deduplicated |
| `hash` | blake3 hex of `registration`; a reader checks it |
| `renewed_at` | Unix milliseconds on the writer's clock |
| `lease_s` | the lease the writer granted |
| `written_in` | the region the write went to, as Cosmos DB names it (`eastus2`); absent if the writer did not know it yet |
| `ttl` | 604800: Cosmos DB deletes the item a week after its last write. Garbage collection only |

There is no `created_at`: the DynamoDB store writes it and nothing reads it.

A router item holds `replica`, `url`, `renewed_at_ms`, `lease_ms`,
`writer_region` and the same `ttl`.

All pools share one logical partition so that a poll is one single-partition
query, as one `Query` is with DynamoDB. A logical partition holds 20 GB and
serves up to 10,000 RU/s, far above the expected scale (see "Cost").

## Writes and reads

`register` is one upsert with no condition: the whole item is last writer
wins, as with DynamoDB. A poll is `SELECT * FROM c` in the `pool` partition,
paged, at the account's Session consistency: the client sends the session
token of everything it has written and read, so a poll shows this replica's
own writes and never an item older than one it has already read. Other
replicas' writes show once they reach the replica set that serves the read,
measured at 8 to 40 ms within one region. The account's default consistency
must be Session (or Bounded Staleness or Strong). An item that does not
decode is logged and skipped.

Reads do not ask for `ReadConsistencyStrategy::LatestCommitted`. The client
then drops its session token, and on a Session account with four write
regions such reads cost no more than an eventual read and missed a write made
15 ms earlier, in the same region, about one time in four: they lost
read-your-writes and gained nothing.

Router registration reads the replica's item, refuses it if the URL differs
or the stored renewal is later than this one, and then creates it, or
replaces it with `If-Match` on the ETag it read. A concurrent write (409, 412,
or 404 after a delete) is read again once. Unlike DynamoDB, the item does not
have to keep its writer's region: a Cosmos DB account's write region can move
on a failover, and the replica would then be refused for good.

## Which region a write went to

With DynamoDB, a client reads and writes one table replica, so the client's
region is both where writes go and where reads come from. A Cosmos DB client
names only the region it runs in (`--cosmos-region`), and the account decides:

- With one write region, every write goes there, and reads come from the
  nearest region that has a replica.
- With several write regions, writes and reads both go to the nearest one.

So the store learns both from Cosmos DB. Each response's diagnostics record
every attempt the request made, with its region; the attempt whose reply came
last served it. (`regions_contacted()` does not say: it lists each region once,
in the order first contacted, so after a retry from A to B and back to A, its
last entry is B.) The store keeps the region that took its last write and
records it in each item as `written_in`, and each read returns the region that
served it. A pool whose `written_in` is not the region that served a read gets
the replication grace, as with a Global Table, and so does every pool with a
`written_in` when the read's region is not known:

| Account | Replica reads | Pools that get the grace |
|---|---|---|
| One write region W | from W | none: W has every write |
| One write region W | from another region R | all: R's replica lags W's |
| Several write regions | from its own region | those written in other regions |

The startup check learns the write region before the service listens. After
a failover, the first write records the old region; when its response shows
that another region took it, the store writes the item again with that region,
so readers never judge the grace by a region that did not take the write.

## Startup check

`connect` builds the client, opens the container, and then checks:

1. The container's partition key is exactly `/pk`. Otherwise every write
   would fail.
2. TTL is on. If it is off, it logs a warning and goes on: leases do not
   depend on it, but nothing is ever deleted.
3. The store may do everything it does, since a custom role can grant each
   action separately: query the pool partition, then upsert, read, create and
   replace an item `access-check` in a partition of its own, which no list
   reads and the container's TTL deletes after 60 seconds. The create finds
   the item and answers 409, and the replace, with an ETag the item does not
   have, answers 412; Cosmos DB checks the caller's role first, so either
   means the action is allowed, and neither changes anything. No pool or
   router item is touched.

A failure is `ConnectError::Table`, which `main.rs` retries with backoff as
for DynamoDB; a credential that cannot be built, as without the workload
identity's environment, is `ConnectError::Config` and fails at once.

## Access

Microsoft Entra ID only; the service never uses account keys.
`--cosmos-credential` picks `workload-identity` (the default),
`managed-identity`, or `developer-tools`. The identity needs a Cosmos DB
data-plane role on the account; the built-in Data Contributor
(`00000000-0000-0000-0000-000000000002`) is what was tested. A custom role
needs `Microsoft.DocumentDB/databaseAccounts/readMetadata`,
`.../sqlDatabases/containers/executeQuery`, and `.../containers/items/read`,
`create`, `replace` and `upsert`; the startup check tries each. Data-plane roles
cannot create containers, so the service never does: there is no
`--cosmos-ensure-container`.

## Cost

Measured on a provisioned container with the default indexing policy, for a
pool item of about 750 bytes, through the REST API with the read strategy the
store uses:

| Operation | RU |
|---|---|
| First registration of a pool | 8.4 |
| Renewal | 11 |
| A poll, 50 pools | 4.5 |
| A poll, 200 pools | 9.5 |

Renewals dominate: `pools × relay replicas ÷ heartbeat` a second, for example
200 pools with two relay replicas at a 5 s heartbeat is 80 renewals, about
880 RU/s. Polls add `replicas ÷ poll interval` queries a second, under 10 RU
each. 400 RU/s, the smallest provisioned throughput, covers about 36
renewals a second. Excluding every path from the indexing policy made a
renewal no cheaper (10.7 RU), so the default policy stays.

## Configuration

| Flag | Default | Meaning |
|---|---|---|
| `--registration-storage cosmosdb` | `memory` | select the store |
| `--cosmos-endpoint <url>` | required | the account endpoint, `https` |
| `--cosmos-database <name>` | required | the database |
| `--cosmos-container <name>` | required | the container |
| `--cosmos-region <region>` | required | the region this replica runs in |
| `--cosmos-credential <kind>` | `workload-identity` | how to sign in |
| `--cosmos-poll-interval-secs <n>` | 2 | as `--dynamodb-poll-interval-secs` |
| `--cosmos-replication-grace-secs <n>` | 60 | as `--dynamodb-replication-grace-secs` |
| `--lease-skew-secs <n>` | 2 | now under its own heading, for either shared store |

The `--cosmos-*` flags fail at startup without `--registration-storage
cosmosdb`, the `--dynamodb-*` flags without `dynamodb`, and
`--lease-skew-secs` with `memory`.

## Tests

- Unit: item encoding, IDs, damaged items, router items; flags.
- `tests/cosmosdb_store.rs`, against a real account, skipped unless
  `GDS_TEST_COSMOS_ENDPOINT` is set: the memory store's conformance cases,
  the item shape, two stores over one container, a watch that follows another
  store's registrations, a damaged item skipped, the startup check, and router
  registration. Each test writes under its own partition prefix
  (`CosmosDbConfig::partition_prefix`, empty in the service), so tests share
  a container. There is no emulator to run them in CI.
- The polled store's own tests run over a fake table, and the DynamoDB tests
  run unchanged.
- End to end: one GDS deployment, over an account with four write regions,
  served the Global Frontends of four Azure regions through the Global
  Router's multi-region load test, with 100 pools registering through their
  Relays and the Global Routers registering alongside.

Not tested: a failover.
