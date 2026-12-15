// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The container's items. Pools and router replicas are items in two
//! logical partitions, so that one single-partition query lists each:
//!
//! | `pk` | `id` | holds |
//! |---|---|---|
//! | `pool` | `pool-` and a BLAKE3 digest of the pool key | a pool registration |
//! | `router` | `router-` and a BLAKE3 digest of the replica ID | a router replica |
//!
//! Cosmos DB refuses `/`, `\`, `?` and `#` in an ID and limits its length,
//! while a pool key's parts may hold any character at any length, so the
//! ID is a digest. The item also holds the key itself, in its registration,
//! and a reader checks that the two agree.
//!
//! Every item sets its own `ttl`, in seconds after its last write, so the
//! container's TTL deletes an item that nobody has renewed for
//! [`GC_AFTER`]. Leases never depend on it.

use anyhow::{Context, anyhow, bail};
use dynamo_global_common::{PoolKey, PoolRegistration, RouterRegistration};
use serde_json::{Value, json};

use crate::backends::polled::{GC_AFTER, Record, Stored, hash};

/// The partition key path the container must have.
pub const PARTITION_KEY_PATH: &str = "/pk";
/// The partition of pool items, after the configured prefix.
pub const POOLS: &str = "pool";
/// The partition of router items, after the configured prefix.
pub const ROUTERS: &str = "router";

const POOL_ID_CONTEXT: &str = "dynamo.global_discovery.pool.v1";
const ROUTER_ID_CONTEXT: &str = "dynamo.global_discovery.router.v1";

/// The ID of `key`'s item.
pub fn pool_id(key: &PoolKey) -> String {
    let mut hasher = blake3::Hasher::new_derive_key(POOL_ID_CONTEXT);
    for part in [key.cluster_id(), key.namespace(), key.dgd_name()] {
        // Length-prefixed, so no two keys share an input.
        hasher.update(&(part.len() as u64).to_le_bytes());
        hasher.update(part.as_bytes());
    }
    format!("pool-{}", hasher.finalize().to_hex())
}

/// The ID of router replica `replica`'s item.
pub fn router_id(replica: &str) -> String {
    let digest = blake3::derive_key(ROUTER_ID_CONTEXT, replica.as_bytes());
    format!("router-{}", blake3::Hash::from(digest).to_hex())
}

/// A pool's item. `written_in` is the region the write goes through, if
/// known.
pub fn encode_pool(record: &Record, partition: &str, written_in: Option<&str>) -> Value {
    let mut item = json!({
        "id": pool_id(&record.registration.key),
        "pk": partition,
        "registration": record.json,
        "hash": record.hash,
        "renewed_at": record.renewed_at_ms,
        "lease_s": record.lease_s,
        "ttl": GC_AFTER.as_secs(),
    });
    if let Some(region) = written_in {
        item["written_in"] = json!(region);
    }
    item
}

/// Reads a pool's item. Fields it does not know, such as the ones Cosmos DB
/// adds, are ignored.
pub fn decode_pool(item: &Value) -> anyhow::Result<Stored> {
    let id = string(item, "id")?;
    let json = string(item, "registration")?;
    let registration: PoolRegistration = serde_json::from_str(json)
        .with_context(|| format!("{id}: field registration is not a pool registration"))?;
    if pool_id(&registration.key) != id {
        bail!(
            "{id}: the registration is for another pool, {:?}",
            registration.key
        );
    }
    let stored_hash = string(item, "hash")?;
    if hash(json) != stored_hash {
        bail!("{id}: field hash does not match the registration");
    }
    let written_in = match item.get("written_in") {
        None => None,
        Some(_) => Some(string(item, "written_in")?.to_owned()),
    };
    Ok(Stored {
        registration,
        hash: stored_hash.to_owned(),
        renewed_at_ms: unsigned(item, "renewed_at")?,
        lease_s: unsigned(item, "lease_s")?,
        written_in,
    })
}

/// A router replica's item, as stored.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouterItem {
    pub registration: RouterRegistration,
    pub renewed_at_ms: u64,
    pub lease_ms: u64,
    /// The region the last registration was written through, or empty if
    /// the writer did not know it.
    pub writer_region: String,
}

pub fn encode_router(router: &RouterItem, partition: &str) -> Value {
    json!({
        "id": router_id(&router.registration.replica),
        "pk": partition,
        "replica": router.registration.replica,
        "url": router.registration.url.as_str(),
        "renewed_at_ms": router.renewed_at_ms,
        "lease_ms": router.lease_ms,
        "writer_region": router.writer_region,
        "ttl": GC_AFTER.as_secs(),
    })
}

pub fn decode_router(item: &Value) -> anyhow::Result<RouterItem> {
    let id = string(item, "id")?;
    let registration = RouterRegistration {
        replica: string(item, "replica")?.to_owned(),
        url: string(item, "url")?
            .parse()
            .with_context(|| format!("{id}: field url is not a URL"))?,
    };
    registration
        .validate()
        .with_context(|| format!("{id}: not a valid router registration"))?;
    if router_id(&registration.replica) != id {
        bail!(
            "{id}: the item is for another replica, {}",
            registration.replica
        );
    }
    Ok(RouterItem {
        registration,
        renewed_at_ms: unsigned(item, "renewed_at_ms")?,
        lease_ms: unsigned(item, "lease_ms")?,
        writer_region: string(item, "writer_region")?.to_owned(),
    })
}

fn field<'a>(item: &'a Value, name: &str) -> anyhow::Result<&'a Value> {
    item.get(name)
        .ok_or_else(|| anyhow!("field {name} is missing"))
}

fn string<'a>(item: &'a Value, name: &str) -> anyhow::Result<&'a str> {
    field(item, name)?
        .as_str()
        .ok_or_else(|| anyhow!("field {name} is not a string"))
}

fn unsigned(item: &Value, name: &str) -> anyhow::Result<u64> {
    let value = field(item, name)?;
    value
        .as_u64()
        .ok_or_else(|| anyhow!("field {name} is {value}, not a whole number"))
}

#[cfg(test)]
mod tests {
    use dynamo_global_common::{Capacity, PoolLocation};
    use url::Url;

    use super::*;

    fn registration() -> PoolRegistration {
        PoolRegistration {
            key: PoolKey::new("aks#east/1", "dyn\\amo?", "mocker-east-1").unwrap(),
            location: PoolLocation {
                region: "eastus".to_owned(),
                availability_zone: Some("1".to_owned()),
                datacenter: None,
            },
            model: "Qwen/Qwen3-0.6B".to_owned(),
            capabilities: vec!["decode".to_owned(), "prefill".to_owned()],
            frontends: vec![Url::parse("http://10.0.0.1:8000/").unwrap()],
            capacity: vec![Capacity {
                sku: "H100".to_owned(),
                workers: 8,
            }],
        }
    }

    fn record() -> Record {
        let registration = registration();
        let json = serde_json::to_string(&registration).unwrap();
        Record {
            hash: hash(&json),
            json,
            registration,
            renewed_at_ms: 1_765_000_000_123,
            lease_s: 15,
        }
    }

    #[test]
    fn a_pool_item_round_trips() {
        let item = encode_pool(&record(), "pool", Some("eastus2"));
        assert_eq!(item["pk"], "pool");
        assert_eq!(item["ttl"], 7 * 86_400);
        let stored = decode_pool(&item).unwrap();
        assert_eq!(stored.registration, registration());
        assert_eq!(stored.hash, record().hash);
        assert_eq!(stored.renewed_at_ms, 1_765_000_000_123);
        assert_eq!(stored.lease_s, 15);
        assert_eq!(stored.written_in.as_deref(), Some("eastus2"));

        let without_region = encode_pool(&record(), "pool", None);
        assert!(without_region.get("written_in").is_none());
        assert_eq!(decode_pool(&without_region).unwrap().written_in, None);
    }

    /// A key's parts may hold the characters Cosmos DB refuses in an ID, at
    /// any length; the ID is a digest, and no two keys share one.
    #[test]
    fn ids_are_digests_that_cosmos_db_accepts() {
        let id = pool_id(&registration().key);
        assert!(id.starts_with("pool-"));
        assert_eq!(id.len(), "pool-".len() + 64);
        assert!(!id.contains(['/', '\\', '?', '#']), "{id}");
        assert_eq!(id, pool_id(&registration().key));
        let shifted = |cluster: &str, namespace: &str| {
            pool_id(&PoolKey::new(cluster, namespace, "d").unwrap())
        };
        assert_ne!(shifted("ab", "c"), shifted("a", "bc"));
        assert_ne!(router_id("r1"), router_id("r2"));
        assert!(router_id("r1").starts_with("router-"));
    }

    #[test]
    fn a_damaged_pool_item_does_not_decode() {
        let good = encode_pool(&record(), "pool", None);
        let damaged = |change: &dyn Fn(&mut Value)| {
            let mut item = good.clone();
            change(&mut item);
            decode_pool(&item).unwrap_err().to_string()
        };
        assert!(damaged(&|item| item["registration"] = json!("{")).contains("not a pool"));
        assert!(damaged(&|item| item["renewed_at"] = json!(-1)).contains("renewed_at"));
        assert!(damaged(&|item| item["lease_s"] = json!("15")).contains("lease_s"));
        assert!(damaged(&|item| item["hash"] = json!("0")).contains("hash"));
        assert!(
            damaged(&|item| {
                item["id"] = json!(pool_id(&PoolKey::new("a", "b", "c").unwrap()));
            })
            .contains("another pool")
        );
        assert!(
            damaged(&|item| {
                item.as_object_mut().unwrap().remove("lease_s");
            })
            .contains("missing")
        );
    }

    #[test]
    fn fields_cosmos_db_adds_are_ignored() {
        let mut item = encode_pool(&record(), "pool", None);
        item["_etag"] = json!("\"0000\"");
        item["_ts"] = json!(1_765_000_000);
        item["created_at"] = json!(1);
        assert!(decode_pool(&item).is_ok());
    }

    #[test]
    fn a_router_item_round_trips() {
        let router = RouterItem {
            registration: RouterRegistration {
                replica: "gr-0".to_owned(),
                url: Url::parse("http://10.0.0.9:50051/").unwrap(),
            },
            renewed_at_ms: 1_000,
            lease_ms: 15_000,
            writer_region: "eastus2".to_owned(),
        };
        let item = encode_router(&router, "router");
        assert_eq!(item["id"], router_id("gr-0"));
        assert_eq!(decode_router(&item).unwrap(), router);

        let mut moved = item.clone();
        moved["replica"] = json!("gr-1");
        assert!(
            decode_router(&moved)
                .unwrap_err()
                .to_string()
                .contains("another replica")
        );
    }
}
