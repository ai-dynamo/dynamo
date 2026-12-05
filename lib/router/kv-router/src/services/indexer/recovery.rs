// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;

use anyhow::{Context, Result};
use serde::Deserialize;

use dynamo_kv_events::event::RouterEvent;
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
    if let Some(listeners) = listeners {
        listeners.ensure_recovery_can_start()?;
    }
    // Validate every partition before creating indexers or importing any peer state.
    let dump = dump
        .into_iter()
        .map(|(map_key, entry)| {
            let (model_name, routing_group) = map_key
                .split_once(':')
                .ok_or_else(|| anyhow::anyhow!("invalid dump key format: {map_key}"))?;
            let key = RoutingPartitionId::new(model_name, routing_group);
            if let Some(local_size) = registry.block_size(&key) {
                anyhow::ensure!(
                    local_size == entry.block_size,
                    "peer block size mismatch for {map_key}: local={local_size}, peer={}",
                    entry.block_size
                );
            }
            Ok((key, entry))
        })
        .collect::<Result<Vec<_>>>()?;
    let dump = dump
        .into_iter()
        .map(|(key, entry)| {
            let indexer = registry.claim(&registration, &key, entry.block_size)?;
            Ok((key, entry, indexer))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut total_events = 0usize;
    for (key, entry, indexer) in dump {
        if let Some(listeners) = listeners {
            let recovered: std::collections::HashSet<_> = entry
                .normalization_state
                .iter()
                .map(|snapshot| WorkerWithDpRank::new(snapshot.worker_id, snapshot.dp_rank))
                .collect();
            for event in &entry.events {
                let worker = WorkerWithDpRank::new(event.worker_id, event.event.dp_rank);
                if !recovered.contains(&worker) {
                    listeners
                        .legacy_recovered
                        .lock()
                        .insert((key.clone(), worker));
                }
            }
            listeners.retain_recovery_snapshots(&key, entry.normalization_state);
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
