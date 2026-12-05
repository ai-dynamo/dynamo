// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;

use anyhow::{Context, Result};
use serde::Deserialize;

use dynamo_kv_events::event::RouterEvent;
use dynamo_kv_events::zmq_wire::SnapshotByteEncoding;
use dynamo_router_protocol::identity::RoutingPartitionId;

use super::registry::{IndexRegistry, WorkerRegistry};
use super::snapshot::{ListenerSnapshot, SNAPSHOT_ENCODING_QUERY_PARAM};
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

fn is_snapshot_encoding_segment(segment: &str) -> bool {
    let raw_key = segment.split_once('=').map_or(segment, |(key, _)| key);
    if raw_key == SNAPSHOT_ENCODING_QUERY_PARAM {
        return true;
    }
    if !raw_key.contains('%') && !raw_key.contains('+') {
        return false;
    }
    let bytes = raw_key.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                decoded.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                if let Ok(byte) = u8::from_str_radix(&raw_key[i + 1..i + 3], 16) {
                    decoded.push(byte);
                    i += 3;
                    continue;
                }
                decoded.push(b'%');
                i += 1;
            }
            byte => {
                decoded.push(byte);
                i += 1;
            }
        }
    }
    decoded == SNAPSHOT_ENCODING_QUERY_PARAM.as_bytes()
}

fn peer_dump_url(peer_url: &str) -> Result<reqwest::Url> {
    let mut url =
        reqwest::Url::parse(peer_url).with_context(|| format!("invalid peer URL `{peer_url}`"))?;
    anyhow::ensure!(
        matches!(url.scheme(), "http" | "https") && !url.cannot_be_a_base(),
        "peer URL `{peer_url}` must use http or https"
    );
    let base_path = url.path().trim_end_matches('/');
    url.set_path(&format!("{base_path}/dump"));
    let opt_in = format!(
        "{SNAPSHOT_ENCODING_QUERY_PARAM}={}",
        SnapshotByteEncoding::Base64.as_str()
    );
    let query = url
        .query()
        .into_iter()
        .flat_map(|query| query.split('&'))
        .filter(|segment| !segment.is_empty() && !is_snapshot_encoding_segment(segment))
        .chain(std::iter::once(opt_in.as_str()))
        .collect::<Vec<_>>()
        .join("&");
    url.set_query(Some(&query));
    Ok(url)
}

pub(super) async fn try_recover_from_peer(
    client: &reqwest::Client,
    peer_url: &str,
    registry: &IndexRegistry,
    listeners: Option<&WorkerRegistry>,
) -> Result<()> {
    let dump_url = peer_dump_url(peer_url)?;
    tracing::info!(url = %dump_url, "fetching dump from peer");

    let resp = client
        .get(dump_url)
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
    let mut partitions = Vec::with_capacity(dump.len());
    for (map_key, entry) in dump {
        let (model_name, routing_group) = map_key
            .split_once(':')
            .ok_or_else(|| anyhow::anyhow!("invalid dump key format: {map_key}"))?;
        if listeners.is_some() {
            let mut seen = std::collections::HashSet::new();
            for snapshot in &entry.normalization_state {
                snapshot.validate(entry.block_size)?;
                if !seen.insert((snapshot.worker_id, snapshot.dp_rank)) {
                    anyhow::bail!("peer returned duplicate listener snapshots");
                }
            }
        }
        let key = RoutingPartitionId::new(model_name, routing_group);
        partitions.push((map_key, key, entry));
    }
    let registration = registry.lock_lifecycle().await;
    if let Some(listeners) = listeners {
        listeners.ensure_recovery_can_start()?;
    }
    // Validate every partition before creating indexers or importing any peer state.
    for (map_key, key, entry) in &partitions {
        if let Some(local_size) = registry.block_size(key) {
            anyhow::ensure!(
                local_size == entry.block_size,
                "peer block size mismatch for {map_key}: local={local_size}, peer={}",
                entry.block_size
            );
        }
    }
    let dump = partitions
        .into_iter()
        .map(|(_, key, entry)| {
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

    #[test]
    fn peer_dump_url_appends_dump_and_base64_query_cleanly() {
        assert_eq!(
            peer_dump_url("http://127.0.0.1:8090").unwrap().as_str(),
            "http://127.0.0.1:8090/dump?snapshot_encoding=base64"
        );
        assert_eq!(
            peer_dump_url("https://127.0.0.1:8090/").unwrap().as_str(),
            "https://127.0.0.1:8090/dump?snapshot_encoding=base64"
        );
        assert_eq!(
            peer_dump_url("http://127.0.0.1:8090/prefix/")
                .unwrap()
                .as_str(),
            "http://127.0.0.1:8090/prefix/dump?snapshot_encoding=base64"
        );
        // Preserves unrelated raw query segments verbatim (including non-UTF-8 percent escapes
        // and bare flags) while replacing repeated or percent-encoded snapshot_encoding keys.
        assert_eq!(
            peer_dump_url(
                "http://127.0.0.1:8090/?route=%FF&flag&snapshot_encoding=bytes&snapshot%5Fencoding=old"
            )
            .unwrap()
            .as_str(),
            "http://127.0.0.1:8090/dump?route=%FF&flag&snapshot_encoding=base64"
        );
        // Rejects invalid URLs, schemeless host:port, and non-HTTP schemes.
        for bad in ["not-a-valid-url", "localhost:8090", "ftp://127.0.0.1:8090"] {
            assert!(
                peer_dump_url(bad).is_err(),
                "expected peer_dump_url to reject `{bad}`"
            );
        }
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
