// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;

use anyhow::{Context, Result};
use serde::Deserialize;

use dynamo_kv_events::event::RouterEvent;
use dynamo_router_protocol::identity::RoutingPartitionId;

use super::registry::IndexRegistry;

#[derive(Deserialize)]
struct DumpEntry {
    block_size: u32,
    events: Vec<RouterEvent>,
}

pub async fn recover_from_peers(peers: &[String], registry: &IndexRegistry) -> Result<bool> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(10))
        .build()
        .context("failed to build HTTP client")?;

    tokio::time::sleep(std::time::Duration::from_secs(1)).await;

    for peer_url in peers {
        match try_recover_from_peer(&client, peer_url, registry).await {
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

async fn try_recover_from_peer(
    client: &reqwest::Client,
    peer_url: &str,
    registry: &IndexRegistry,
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
    let total_events = replay_peer_dump(dump, registry).await?;
    tracing::info!(total_events, "applied dump events from peer");
    Ok(())
}

/// Replay a peer's dump into this process's indexers. Returns how many
/// events the dump held.
async fn replay_peer_dump(
    dump: HashMap<String, DumpEntry>,
    registry: &IndexRegistry,
) -> Result<usize> {
    let mut total_events = 0usize;
    for (map_key, entry) in dump {
        let (model_name, routing_group) = map_key
            .split_once(':')
            .ok_or_else(|| anyhow::anyhow!("invalid dump key format: {map_key}"))?;

        let key = RoutingPartitionId::new(model_name, routing_group);

        let indexer = registry.get_or_create_indexer(key, entry.block_size);

        // The replay dispatches by tier, so HostPinned/Disk events from the
        // peer's dump land in the matching lower-tier slot rather than the
        // device primary. The peer side retags lower-tier events in
        // `Indexer::dump_events`, so the `storage_tier` here is correct.
        //
        // It also lists the dump's hybrid ranks before it indexes their
        // attention blocks, and waits for them once. This indexer has no
        // layout declarations, so every hybrid rank of the peer arrives
        // unlisted: one event at a time, each would be waited for.
        total_events += entry.events.len();
        indexer
            .replay_dump(entry.events)
            .await
            .context("peer recovery dump was rejected by the local indexer")?;
    }
    Ok(total_events)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dynamo_kv_events::event::KvCacheEventData;
    use dynamo_kv_events::residency::{KvCacheGroupKind, KvCacheGroupTag, StorageTier};
    use dynamo_kv_indexer::KvIndexerMetrics;
    use dynamo_kv_indexer::testing::store_event;
    use dynamo_router_protocol::worker::WorkerWithDpRank;

    use super::super::backend::Indexer;
    use super::*;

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
    #[tokio::test]
    async fn a_peer_s_dump_restores_hybrid_ranks() {
        const BLOCK_SIZE: u32 = 4;
        const HYBRID: [u64; 3] = [1, 2, 3];
        const DENSE: u64 = 9;
        let registry = || IndexRegistry::new(1, Arc::new(KvIndexerMetrics::new_unregistered()));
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
        let replayed = replay_peer_dump(dump, &local).await.unwrap();
        assert_eq!(replayed, event_count);
        let recovered = local.get_or_create_indexer(key, BLOCK_SIZE);
        let Indexer::Single { lower_tier, .. } = &recovered else {
            panic!("one event thread builds a single indexer");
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
}
