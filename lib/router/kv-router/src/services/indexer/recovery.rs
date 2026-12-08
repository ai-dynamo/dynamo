// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, HashSet};

use anyhow::{Context, Result};
use serde::Deserialize;

use dynamo_kv_events::event::RouterEvent;
use dynamo_kv_events::residency::ResidencyOwner;
use dynamo_router_protocol::identity::RoutingPartitionId;

use super::registry::{IndexRegistry, WorkerRegistry};
use super::snapshot::ListenerSnapshot;
use dynamo_router_protocol::worker::WorkerWithDpRank;

#[derive(Deserialize)]
struct DumpEntry {
    block_size: u32,
    events: Vec<RouterEvent>,
    #[serde(default)]
    normalization_state: Vec<ListenerSnapshot>,
}

pub async fn recover_from_peers(peers: &[String], registry: &IndexRegistry) -> Result<bool> {
    recover_with_listeners(peers, registry, None).await
}

pub(crate) async fn recover_raw_from_peers(
    peers: &[String],
    registry: &WorkerRegistry,
) -> Result<bool> {
    recover_with_listeners(peers, registry.index(), Some(registry)).await
}

async fn recover_with_listeners(
    peers: &[String],
    registry: &IndexRegistry,
    listeners: Option<&WorkerRegistry>,
) -> Result<bool> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(10))
        .build()
        .context("failed to build HTTP client")?;

    tokio::time::sleep(std::time::Duration::from_secs(1)).await;

    for peer_url in peers {
        match try_recover_from_peer(&client, peer_url, registry, listeners).await {
            Ok(()) => {
                tracing::info!(peer = %peer_url, "recovery from peer succeeded");
                return Ok(true);
            }
            Err(e) => {
                tracing::warn!(peer = %peer_url, error = %e, "recovery from peer failed, trying next");
            }
        }
    }

    Ok(false)
}

pub(super) async fn try_recover_from_peer(
    client: &reqwest::Client,
    peer_url: &str,
    registry: &IndexRegistry,
    listeners: Option<&WorkerRegistry>,
) -> Result<()> {
    let dump_url = format!("{peer_url}/dump");
    tracing::info!(url = %dump_url, "fetching dump from peer");

    let resp = client
        .get(&dump_url)
        .send()
        .await
        .context("HTTP request failed")?;

    if !resp.status().is_success() {
        anyhow::bail!("peer returned status {}", resp.status());
    }

    let dump: HashMap<String, DumpEntry> =
        resp.json().await.context("failed to parse dump response")?;
    apply_dump(dump, registry, listeners).await
}

async fn apply_dump(
    dump: HashMap<String, DumpEntry>,
    registry: &IndexRegistry,
    listeners: Option<&WorkerRegistry>,
) -> Result<()> {
    apply_dump_inner(
        dump,
        registry,
        listeners,
        #[cfg(test)]
        || {},
    )
    .await
}

async fn apply_dump_inner(
    dump: HashMap<String, DumpEntry>,
    registry: &IndexRegistry,
    listeners: Option<&WorkerRegistry>,
    #[cfg(test)] before_claim: impl FnOnce(),
) -> Result<()> {
    if listeners.is_some() {
        for entry in dump.values() {
            let mut seen = std::collections::HashSet::new();
            for snapshot in &entry.normalization_state {
                snapshot.validate(entry.block_size)?;
                if !seen.insert((snapshot.worker_id, snapshot.dp_rank)) {
                    anyhow::bail!("peer returned duplicate listener snapshots");
                }
            }
        }
    }
    let registration = registry.lock_lifecycle().await;
    // Parse every partition before creating indexers or importing any peer state.
    let dump = dump
        .into_iter()
        .map(|(map_key, entry)| {
            let (model_name, routing_group) = map_key
                .split_once(':')
                .ok_or_else(|| anyhow::anyhow!("invalid dump key format: {map_key}"))?;
            let key = RoutingPartitionId::new(model_name, routing_group);
            Ok((key, entry))
        })
        .collect::<Result<Vec<_>>>()?;
    if let Some(listeners) = listeners {
        let translated: HashSet<_> = dump
            .iter()
            .filter(|(_, entry)| {
                !entry.normalization_state.is_empty()
                    || entry
                        .events
                        .iter()
                        .any(|event| event.block_id_mapping.is_some())
            })
            .map(|(key, _)| key)
            .collect();
        listeners.ensure_recovery_can_start(|key| translated.contains(key))?;
    }
    #[cfg(test)]
    before_claim();
    let partitions: Vec<_> = dump
        .iter()
        .map(|(key, entry)| (key.clone(), entry.block_size))
        .collect();
    let indexers = registry
        .claim_all(&registration, &partitions)
        .map_err(|error| anyhow::anyhow!("peer block size mismatch: {error}"))?;
    let mut total_events = 0usize;
    for ((key, mut entry), indexer) in dump.into_iter().zip(indexers) {
        if let Some(listeners) = listeners {
            let recovered: HashSet<_> = entry
                .normalization_state
                .iter()
                .map(|snapshot| {
                    ResidencyOwner::Worker(WorkerWithDpRank::new(
                        snapshot.worker_id,
                        snapshot.dp_rank,
                    ))
                })
                .collect();
            let mut legacy = HashMap::new();
            for event in &entry.events {
                if let Ok(owner) = event.residency_owner()
                    && !recovered.contains(&owner)
                {
                    *legacy.entry(owner).or_insert(false) |= event.block_id_mapping.is_some();
                }
            }
            if !recovered.is_empty() || legacy.values().any(|&translated| translated) {
                indexer.mark_routing_block_ids();
            }
            if indexer.has_routing_block_ids() {
                // A native-only peer cannot supply the aliases for these rows.
                // The listener rebuilds them from native stores once it registers.
                entry.events.retain(|event| {
                    !event
                        .residency_owner()
                        .is_ok_and(|owner| legacy.get(&owner) == Some(&false))
                });
            }
            listeners.legacy_recovered.lock().extend(
                legacy
                    .into_iter()
                    .map(|(owner, translated)| ((key.clone(), owner), translated)),
            );
            listeners.retain_recovery_snapshots(&key, entry.normalization_state);
        }

        if entry.events.is_empty() {
            continue;
        }
        for event in entry.events {
            // Use the tier-aware dispatcher so HostPinned/Disk events from the
            // peer's dump land in the matching lower-tier slot rather than the
            // device primary. The peer side retags lower-tier events in
            // `Indexer::dump_events`, so the `storage_tier` here is correct.
            indexer
                .apply_event_routed(event)
                .await
                .context("peer recovery event was rejected by the local indexer")?;
            total_events += 1;
        }
        indexer
            .flush_residency_events()
            .await
            .context("failed to finish applying peer recovery events")?;
    }

    if let Some(listeners) = listeners {
        listeners.restore_registered_listeners().await?;
    }

    tracing::info!(total_events, "applied dump events from peer");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_kv_events::residency::StorageTier;
    use dynamo_kv_indexer::testing::store_event;

    #[rstest::rstest]
    #[case::native_peer_for_scoped_partition(true)]
    #[case::scoped_peer_for_active_native_partition(false)]
    #[tokio::test]
    async fn raw_recovery_keeps_incompatible_block_ids_out_of_the_index(
        #[case] local_scoped: bool,
    ) {
        let cancel = tokio_util::sync::CancellationToken::new();
        let local = WorkerRegistry::new_with_cancel_token(1, cancel.clone());
        local
            .register(
                1,
                "tcp://127.0.0.1:15570".into(),
                0,
                "model".into(),
                "default".into(),
                4,
                None,
                local_scoped,
                local_scoped,
                true,
            )
            .await
            .unwrap();
        let mut event = store_event(2, 0, 0, &[], &[11], StorageTier::Device);
        if !local_scoped {
            local.signal_ready();
            event.block_id_mapping = Some(Default::default());
        }
        let entry = |events| DumpEntry {
            block_size: 4,
            events,
            normalization_state: Vec::new(),
        };
        let dump = HashMap::from([
            ("model:default".to_string(), entry(vec![event])),
            ("other:default".to_string(), entry(vec![])),
        ]);
        let recovered = apply_dump(dump, local.index(), Some(&local)).await;
        if local_scoped {
            recovered.unwrap();
        } else {
            assert!(
                recovered
                    .unwrap_err()
                    .to_string()
                    .contains("before registered listeners start")
            );
            assert!(
                !local
                    .index()
                    .contains(&RoutingPartitionId::new("other", "default"))
            );
        }
        assert!(
            local
                .index()
                .indexer(&RoutingPartitionId::new("model", "default"))
                .unwrap()
                .dump_events()
                .await
                .unwrap()
                .is_empty()
        );
        cancel.cancel();
    }

    #[tokio::test]
    async fn recovered_cache_owner_is_independent_of_worker_zero() {
        use dynamo_router_protocol::identity::{
            CacheOwnerId, CacheSemanticsId, ClusterId, IdentitySource, IndexerDomainId, PoolId,
            RoutingScopeId, StableDpSlotId,
        };
        let owner = CacheOwnerId::new(
            PoolId::new(
                IndexerDomainId::new(
                    CacheSemanticsId::new([1; 16], IdentitySource::Explicit),
                    RoutingScopeId::new([2; 16], IdentitySource::Explicit),
                ),
                ClusterId::new(3),
            ),
            StableDpSlotId::new([4; 16], IdentitySource::Explicit),
        );
        let native = store_event(0, 0, 0, &[], &[11], StorageTier::Device);
        let shared =
            RouterEvent::with_cache_owner(0, native.event.clone(), StorageTier::HostPinned, owner);
        let dump = HashMap::from([(
            "model:default".into(),
            DumpEntry {
                block_size: 4,
                events: vec![native, shared],
                normalization_state: vec![],
            },
        )]);
        let cancel = tokio_util::sync::CancellationToken::new();
        let local = WorkerRegistry::new_with_cancel_token(1, cancel.clone());
        apply_dump(dump, local.index(), Some(&local)).await.unwrap();
        let context = zmq::Context::new();
        let publisher = context.socket(zmq::PUB).unwrap();
        publisher.bind("tcp://127.0.0.1:*").unwrap();
        let endpoint = publisher.get_last_endpoint().unwrap().unwrap();
        let register = |worker, scoped| {
            local.register(
                worker,
                endpoint.clone(),
                0,
                "model".into(),
                "default".into(),
                4,
                None,
                scoped,
                scoped,
                true,
            )
        };
        register(0, false).await.unwrap();
        local.deregister(0, "model", "default").await.unwrap();
        assert!(register(1, true).await.is_err());
        let index = local
            .index()
            .indexer(&RoutingPartitionId::new("model", "default"))
            .unwrap();
        let remaining = index.dump_events().await.unwrap();
        assert!(!index.has_routing_block_ids());
        assert_eq!(remaining.len(), 1);
        assert_eq!(
            remaining[0].residency_owner().unwrap(),
            ResidencyOwner::CacheOwner(owner)
        );
        cancel.cancel();
    }

    #[rstest::rstest]
    #[case::raw(true, false)]
    #[case::index_only(false, false)]
    #[case::adopt(true, true)]
    #[tokio::test]
    async fn racing_creator_does_not_poison_peer_fallback(#[case] raw: bool, #[case] adopt: bool) {
        let dump = |size| {
            ["one:default", "two:default"]
                .into_iter()
                .map(|key| {
                    (
                        key.to_owned(),
                        DumpEntry {
                            block_size: size,
                            events: vec![],
                            normalization_state: vec![],
                        },
                    )
                })
                .collect::<HashMap<_, _>>()
        };
        let first = dump(4);
        let keys: Vec<_> = first
            .keys()
            .map(|key| {
                let (model, group) = key.split_once(':').unwrap();
                RoutingPartitionId::new(model, group)
            })
            .collect();
        let local = WorkerRegistry::new(1);
        let handle = tokio::runtime::Handle::current();
        let result = apply_dump_inner(first, local.index(), raw.then_some(&local), || {
            // Simulate selection ingress publishing B after recovery's preflight.
            // It does not acquire the worker lifecycle lock held by recovery.
            std::thread::scope(|scope| {
                scope
                    .spawn(|| {
                        let _runtime = handle.enter();
                        if adopt {
                            local.index().adopt_indexer(
                                keys[1].clone(),
                                8,
                                dynamo_kv_indexer::create_indexer(8, 1),
                            );
                        } else {
                            local.get_or_create_indexer(keys[1].clone(), 8);
                        }
                    })
                    .join()
                    .unwrap();
            });
        })
        .await;
        assert!(result.is_err());
        assert!(!local.index().contains(&keys[0]), "rejected peer claimed A");
        assert_eq!(local.index().block_size(&keys[1]), Some(8));
        assert!(local.recovered.lock().is_empty());
        assert!(local.legacy_recovered.lock().is_empty());
        apply_dump(dump(8), local.index(), raw.then_some(&local))
            .await
            .unwrap();
        assert_eq!(local.index().block_size(&keys[0]), Some(8));
    }

    #[rstest::rstest]
    #[case::raw(true)]
    #[case::index_only(false)]
    #[tokio::test]
    async fn peer_block_size_preflight_checks_all_partitions(#[case] raw: bool) {
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            let dump: HashMap<_, _> = ["one:default", "two:default", "three:default"]
                .into_iter()
                .map(|name| {
                    (
                        name.to_owned(),
                        DumpEntry {
                            block_size: 4,
                            events: vec![store_event(1, 0, 0, &[], &[11], StorageTier::Device)],
                            normalization_state: vec![],
                        },
                    )
                })
                .collect();
            // Put the mismatch last in this map's iteration order to catch partial imports.
            let keys: Vec<_> = dump
                .keys()
                .map(|name| {
                    let (model, group) = name.split_once(':').unwrap();
                    RoutingPartitionId::new(model, group)
                })
                .collect();
            let local = WorkerRegistry::new(1);
            let existing = local.get_or_create_indexer(keys[0].clone(), 4);
            existing
                .apply_event_routed(store_event(2, 0, 0, &[], &[22], StorageTier::Device))
                .await
                .unwrap();
            let before = serde_json::to_value(existing.dump_events().await.unwrap()).unwrap();
            local.get_or_create_indexer(keys[2].clone(), 8);
            let error = apply_dump(dump, local.index(), raw.then_some(&local))
                .await
                .unwrap_err();
            assert!(error.to_string().contains("block size mismatch"), "{error}");
            assert_eq!(local.index().len(), 2);
            assert!(!local.index().contains(&keys[1]));
            assert_eq!(
                serde_json::to_value(existing.dump_events().await.unwrap()).unwrap(),
                before
            );
            assert!(local.recovered.lock().is_empty());
            assert!(local.legacy_recovered.lock().is_empty());
        })
        .await
        .expect("partition validation completes without partial recovery");
    }
}
