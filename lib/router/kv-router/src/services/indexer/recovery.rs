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

/// Applies a `/dump` body to `listeners` without the HTTP round-trip.
#[cfg(all(test, feature = "http"))]
pub(super) async fn apply_dump_json(
    dump: serde_json::Value,
    listeners: &WorkerRegistry,
) -> Result<()> {
    let dump = serde_json::from_value(dump).context("failed to parse dump response")?;
    apply_dump(dump, listeners.index(), Some(listeners)).await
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
    let registration = registry.lock_lifecycle().await;
    // A removal may still be draining queued events after it releases lifecycle.
    if listeners.is_some_and(WorkerRegistry::has_worker_operations) {
        anyhow::bail!("KV peer recovery cannot overlap worker registration or removal");
    }
    // Parse every partition before creating indexers or importing any peer state.
    let mut dump = dump
        .into_iter()
        .map(|(map_key, entry)| {
            let (model_name, routing_group) = map_key
                .split_once(':')
                .ok_or_else(|| anyhow::anyhow!("invalid dump key format: {map_key}"))?;
            let key = RoutingPartitionId::new(model_name, routing_group);
            Ok((key, entry))
        })
        .collect::<Result<Vec<_>>>()?;

    for (key, entry) in &mut dump {
        // Use the current indexer's retirement state before inspecting the surviving rows.
        if let Some(indexer) = registry.indexer(key) {
            let retired = indexer.retired_recurrent_ranks().await?;
            if !retired.is_empty() {
                entry.events.retain(|event| {
                    !event
                        .residency_owner()
                        .ok()
                        .and_then(ResidencyOwner::as_worker)
                        .is_some_and(|worker| retired.contains(&worker))
                });
                entry.normalization_state.retain(|snapshot| {
                    !retired.contains(&WorkerWithDpRank::new(snapshot.worker_id, snapshot.dp_rank))
                });
            }
        }
        if listeners.is_some() {
            let mut seen = HashSet::new();
            for snapshot in &entry.normalization_state {
                snapshot.validate(entry.block_size)?;
                if !seen.insert((snapshot.worker_id, snapshot.dp_rank)) {
                    anyhow::bail!("peer returned duplicate listener snapshots");
                }
            }
        }
    }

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
        listeners.validate_recovery_block_ids(|key| translated.contains(key))?;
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
        // List hybrid ranks before attention blocks, with one barrier per lane.
        // The replay also dispatches each event to its original storage tier.
        total_events += entry.events.len();
        indexer
            .replay_dump(entry.events)
            .await
            .context("peer recovery dump was rejected by the local indexer")?;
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
    use std::sync::Arc;

    use super::super::backend::Indexer;
    use super::super::registry::TestSource;
    use super::*;
    use dynamo_kv_events::event::KvCacheEventData;
    use dynamo_kv_events::residency::{KvCacheGroupKind, KvCacheGroupTag, StorageTier};
    use dynamo_kv_indexer::KvIndexerMetrics;
    use dynamo_kv_indexer::testing::store_event;

    /// A dump of `names` partitions, each holding `events` at `block_size`.
    fn dump_of(
        names: &[&str],
        block_size: u32,
        events: Vec<RouterEvent>,
    ) -> HashMap<String, DumpEntry> {
        let entry = |events| DumpEntry {
            block_size,
            events,
            normalization_state: vec![],
        };
        names
            .iter()
            .map(|name| (name.to_string(), entry(events.clone())))
            .collect()
    }

    /// The partitions `dump` names, in its iteration order.
    fn partitions(dump: &HashMap<String, DumpEntry>) -> Vec<RoutingPartitionId> {
        dump.keys()
            .map(|name| {
                let (model, group) = name.split_once(':').unwrap();
                RoutingPartitionId::new(model, group)
            })
            .collect()
    }

    /// The recurrent checkpoints a dump lists, as (worker, block hash).
    fn checkpoints(events: &[RouterEvent]) -> Vec<(u64, u64)> {
        let mut listed = Vec::new();
        for event in events {
            if event.kv_cache_group.is_none() {
                continue;
            }
            if let KvCacheEventData::Stored(store) = &event.event.data {
                let hashes = store.blocks.iter().map(|block| block.block_hash.0);
                listed.extend(hashes.map(|hash| (event.worker_id, hash)));
            }
        }
        listed.sort_unstable();
        listed
    }

    /// A peer's dump brings back a fleet's hybrid ranks with their recurrent
    /// checkpoints, and its dense ranks as dense. This indexer declares no
    /// layout, so the dump's checkpoint stores are all that lists a rank.
    #[rstest::rstest]
    #[tokio::test]
    async fn a_peer_s_dump_restores_hybrid_ranks(#[values(1, 2)] threads: usize) {
        const BLOCK_SIZE: u32 = 4;
        const HYBRID: [u64; 3] = [1, 2, 3];
        const DENSE: u64 = 9;
        let registry =
            || IndexRegistry::new(threads, Arc::new(KvIndexerMetrics::new_unregistered()));
        let key = RoutingPartitionId::new("test-model", "default");

        // Each worker holds two blocks, and a hybrid one a recurrent
        // checkpoint at each of them.
        let peer = registry();
        let source = peer.get_or_create_indexer(key.clone(), BLOCK_SIZE);
        for worker_id in HYBRID.into_iter().chain([DENSE]) {
            let blocks = store_event(worker_id, 0, 1, &[], &[11, 12], StorageTier::Device);
            source.apply_event_routed(blocks.clone()).await.unwrap();
            if worker_id != DENSE {
                let checkpoints = blocks.with_kv_cache_group(KvCacheGroupTag {
                    kind: KvCacheGroupKind::RecurrentCheckpoint,
                });
                source.apply_event_routed(checkpoints).await.unwrap();
            }
        }
        let events = source.dump_events().await.unwrap();
        let event_count = events.len();
        let peer_checkpoints = checkpoints(&events);
        assert_eq!(peer_checkpoints.len(), 2 * HYBRID.len());
        // What the peer's `/dump` serves.
        let served = serde_json::json!({
            "test-model:default": { "block_size": BLOCK_SIZE, "events": events },
        });
        let dump: HashMap<String, DumpEntry> = serde_json::from_value(served).unwrap();

        let local = registry();
        apply_dump(dump, &local, None).await.unwrap();
        let recovered = local.get_or_create_indexer(key, BLOCK_SIZE);
        let lower_tier = match &recovered {
            Indexer::Single { lower_tier, .. } | Indexer::Concurrent { lower_tier, .. } => {
                lower_tier
            }
            _ => panic!("expected a local indexer"),
        };
        let checkpoint_table = lower_tier.group_residency();
        for worker_id in HYBRID {
            let worker = WorkerWithDpRank::new(worker_id, 0);
            assert!(checkpoint_table.is_hybrid(worker), "{worker_id}");
        }
        assert!(!checkpoint_table.is_hybrid(WorkerWithDpRank::new(DENSE, 0)));
        // This indexer dumps the events it was given, with every checkpoint.
        let recovered_events = recovered.dump_events().await.unwrap();
        assert_eq!(recovered_events.len(), event_count);
        assert_eq!(checkpoints(&recovered_events), peer_checkpoints);
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn a_peer_dump_cannot_replay_a_retired_rank(
        #[values(1, 2)] threads: usize,
        #[values(false, true)] retired_translated: bool,
    ) {
        use dynamo_kv_hashing::LocalBlockHash;

        let listeners = WorkerRegistry::new(threads);
        let register = |worker_id| {
            listeners.register_test_source(
                "inproc://retired-peer-dump",
                TestSource::new(worker_id, false),
            )
        };
        register(1).await.unwrap();
        register(2).await.unwrap();
        listeners.signal_ready();
        let key = RoutingPartitionId::new("model", "default");
        let indexer = listeners.index().indexer(&key).unwrap();
        let checkpoint = store_event(1, 0, 2, &[], &[11], StorageTier::Device).with_kv_cache_group(
            KvCacheGroupTag {
                kind: KvCacheGroupKind::RecurrentCheckpoint,
            },
        );
        indexer.try_apply_event(checkpoint.clone()).await.unwrap();
        listeners.deregister(1, "model", "default").await.unwrap();

        let events = vec![
            store_event(1, 0, 1, &[], &[11, 12, 13], StorageTier::Device),
            store_event(2, 0, 1, &[], &[11, 12, 13], StorageTier::Device),
            checkpoint,
        ];
        let mut dump = dump_of(&["model:default"], 4, events);
        if retired_translated {
            let entry = dump.get_mut("model:default").unwrap();
            entry.events[0].block_id_mapping = Some(Default::default());
            #[cfg(feature = "http")]
            {
                let peer = WorkerRegistry::new(1);
                peer.register_test_source("inproc://retired-peer-dump", TestSource::new(1, true))
                    .await
                    .unwrap();
                let mut captured: HashMap<String, DumpEntry> =
                    serde_json::from_value(peer.dump_with_normalization().await.unwrap()).unwrap();
                entry.normalization_state = captured
                    .remove("model:default")
                    .unwrap()
                    .normalization_state;
                assert_eq!(entry.normalization_state.len(), 1);
                peer.deregister(1, "model", "default").await.unwrap();
            }
        }
        apply_dump(dump, listeners.index(), Some(&listeners))
            .await
            .unwrap();
        assert!(!indexer.has_routing_block_ids());
        register(1).await.unwrap();

        let hashes = vec![LocalBlockHash(11), LocalBlockHash(12), LocalBlockHash(13)];
        let scores = indexer.find_matches(hashes).await.unwrap().scores;
        assert_eq!(scores.get(&WorkerWithDpRank::new(2, 0)), Some(&3));
        assert!(!scores.contains_key(&WorkerWithDpRank::new(1, 0)));
        listeners.deregister(1, "model", "default").await.unwrap();
        listeners.deregister(2, "model", "default").await.unwrap();
    }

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
            .register_test_source("tcp://127.0.0.1:15570", TestSource::new(1, local_scoped))
            .await
            .unwrap();
        let mut event = store_event(2, 0, 0, &[], &[11], StorageTier::Device);
        if !local_scoped {
            local.signal_ready();
            event.block_id_mapping = Some(Default::default());
        }
        let mut dump = dump_of(&["model:default"], 4, vec![event]);
        dump.extend(dump_of(&["other:default"], 4, vec![]));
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
        let owner = dynamo_kv_indexer::testing::cache_owner();
        let native = store_event(0, 0, 0, &[], &[11], StorageTier::Device);
        let shared =
            RouterEvent::with_cache_owner(0, native.event.clone(), StorageTier::HostPinned, owner);
        let dump = dump_of(&["model:default"], 4, vec![native, shared]);
        let cancel = tokio_util::sync::CancellationToken::new();
        let local = WorkerRegistry::new_with_cancel_token(1, cancel.clone());
        apply_dump(dump, local.index(), Some(&local)).await.unwrap();
        let context = zmq::Context::new();
        let publisher = context.socket(zmq::PUB).unwrap();
        publisher.bind("tcp://127.0.0.1:*").unwrap();
        let endpoint = publisher.get_last_endpoint().unwrap().unwrap();
        let register =
            |worker, scoped| local.register_test_source(&endpoint, TestSource::new(worker, scoped));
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
        let dump = |size| dump_of(&["one:default", "two:default"], size, vec![]);
        let first = dump(4);
        let keys = partitions(&first);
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
            let dump = dump_of(
                &["one:default", "two:default", "three:default"],
                4,
                vec![store_event(1, 0, 0, &[], &[11], StorageTier::Device)],
            );
            // Put the mismatch last in this map's iteration order to catch partial imports.
            let keys = partitions(&dump);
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
