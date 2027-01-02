// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::HashSet,
    sync::{
        Mutex as StdMutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use async_trait::async_trait;
use dynamo_kv_events::event::{
    KvCacheRemoveData, KvCacheStoreData, KvCacheStoredBlockData, RouterEvent,
};
use dynamo_kv_events::placement::{Placement, PlacementOwner};
use dynamo_kv_events::zmq_wire::{BlockHashValue, RawKvEvent};
use dynamo_kv_hashing::{ExternalSequenceBlockHash, LocalBlockHash};
use dynamo_kv_indexer::host::WorkerKvQueryResponse;
use dynamo_router_protocol::identity::{
    CacheSemanticsId, ClusterId, IdentitySource, IndexerDomainId, PoolId, RoutingScopeId,
    StableDpSlotId,
};
use dynamo_runtime::discovery::{
    DiscoveryQuery, DiscoveryStream, EventSourceQuery, MockDiscovery, SharedMockRegistry,
};

use super::*;

#[derive(Clone, Default)]
struct RecordingSink {
    events: Arc<StdMutex<Vec<RouterEvent>>>,
    publications: Arc<AtomicUsize>,
    fail: Arc<AtomicBool>,
    published: Arc<tokio::sync::Notify>,
}

impl RecordingSink {
    async fn wait_for_publications(&self, count: usize) {
        loop {
            let published = self.published.notified();
            if self.publications.load(Ordering::Relaxed) >= count {
                return;
            }
            published.await;
        }
    }
}

impl RouterEventBatchSink for RecordingSink {
    async fn publish_events(&self, events: &[RouterEvent]) -> Result<()> {
        self.publications.fetch_add(1, Ordering::Relaxed);
        if self.fail.load(Ordering::Relaxed) {
            anyhow::bail!("injected state-agent publication failure");
        }
        self.events.lock().unwrap().extend_from_slice(events);
        self.published.notify_one();
        Ok(())
    }
}

fn cache_owner_id() -> CacheOwnerId {
    CacheOwnerId::new(
        PoolId::new(
            IndexerDomainId::new(
                CacheSemanticsId::new([1; 16], IdentitySource::Explicit),
                RoutingScopeId::new([2; 16], IdentitySource::Explicit),
            ),
            ClusterId::new(3),
        ),
        StableDpSlotId::new([4; 16], IdentitySource::Explicit),
    )
}

fn test_attachment(worker: WorkerWithDpRank, endpoint: &str) -> Attachment {
    Attachment {
        generation: 0,
        producer_instance: dynamo_runtime::component::Instance {
            component: "producer".to_string(),
            endpoint: "raw-kv".to_string(),
            namespace: "test".to_string(),
            instance_id: worker.worker_id,
            transport: dynamo_runtime::component::TransportType::Tcp(
                "tcp://127.0.0.1:1234".to_string(),
            ),
            device_type: None,
            request_plane_codec: None,
        },
        intent_incarnation: worker.worker_id,
        worker,
        vllm_zmq_endpoint: endpoint.to_string(),
        raw_topic: "kv-events-v2".to_string(),
        ingress_protocol: KvStateIngressProtocol::VllmResidencyV1,
        ready: false,
        ready_at_outbound_cursor: 0,
    }
}

fn store(
    worker: WorkerWithDpRank,
    domain: ResidencyDomain,
    parent: Option<u64>,
    block: u64,
    local: u64,
) -> PlacementEvent {
    PlacementEvent::new(
        Placement {
            owner: PlacementOwner::LocalWorker(worker),
            tier: StorageTier::HostPinned,
            residency_domain: domain,
            kv_cache_group: None,
        },
        KvCacheEvent {
            event_id: 0,
            data: KvCacheEventData::Stored(KvCacheStoreData {
                parent_hash: parent.map(ExternalSequenceBlockHash),
                start_position: None,
                blocks: vec![KvCacheStoredBlockData {
                    block_hash: ExternalSequenceBlockHash(block),
                    tokens_hash: LocalBlockHash(local),
                    mm_extra_info: None,
                }],
            }),
            dp_rank: worker.dp_rank,
        },
    )
}

fn oversized_store(worker: WorkerWithDpRank) -> PlacementEvent {
    let mut event = store(worker, ResidencyDomain::Worker, None, 1, 1);
    let KvCacheEventData::Stored(data) = &mut event.event.data else {
        unreachable!("store builds a Stored event");
    };
    let first_block = 1_000_000;
    data.blocks = (first_block..=first_block + MAX_INGRESS_BLOCKS as u64)
        .map(|block| KvCacheStoredBlockData {
            block_hash: ExternalSequenceBlockHash(block),
            tokens_hash: LocalBlockHash(block),
            mm_extra_info: None,
        })
        .collect();
    event
}

#[test]
fn oversized_event_travels_in_its_own_chunk() {
    let worker = WorkerWithDpRank::new(17, 3);
    let small = || store(worker, ResidencyDomain::Worker, None, 1, 1);
    let chunks = bounded_ingress_chunks(vec![small(), oversized_store(worker), small()]);
    let blocks: Vec<_> = chunks
        .iter()
        .map(|chunk| event_block_count(chunk))
        .collect();
    assert_eq!(blocks, [1, MAX_INGRESS_BLOCKS + 1, 1]);
}

fn raw_store(medium: Option<&str>, ownership: Option<&str>, block: u64) -> RawKvEvent {
    RawKvEvent::BlockStored {
        block_hashes: vec![BlockHashValue::Unsigned(block)],
        parent_block_hash: None,
        token_ids: vec![10, 11, 12, 13],
        block_size: 4,
        medium: medium.map(str::to_owned),
        lora_name: None,
        cache_namespace: None,
        request_cache_salt: None,
        block_mm_infos: None,
        lookahead_tokens: Some(0),
        group_idx: None,
        kv_cache_spec_kind: None,
        kv_cache_spec_sliding_window: None,
        locality: None,
        ownership: ownership.map(str::to_owned),
        session_id: None,
        extra_key_folds: None,
    }
}

#[test]
fn sglang_source_applies_mm_exclusion_to_framework_and_cache_owner() {
    let worker = WorkerWithDpRank::new(17, 0);
    for (engine_owned_mm_identity, mm_request_cache_scope) in
        [(false, false), (true, false), (true, true)]
    {
        let source = KvStateAgentVllmSource {
            endpoint: String::new(),
            topic: String::new(),
            image_token_id: None,
            video_token_id: None,
            engine_owned_mm_identity,
            mm_request_cache_scope,
            ingress_protocol: KvStateIngressProtocol::SglangHiCacheV1,
        };
        let mut events = vec![
            raw_store(None, None, 101),
            raw_store(Some("CPU"), Some("kvcr"), 102),
        ];
        for event in &mut events {
            let RawKvEvent::BlockStored { token_ids, .. } = event else {
                panic!("expected store");
            };
            token_ids.fill(dynamo_kv_hashing::multimodal::MM_PAD_SHIFT_VALUE as u32);
        }
        let normalized = normalize_raw_batch(
            events,
            worker,
            4,
            source.ingress_protocol,
            &mut source.normalizer(4),
            &mut source.normalizer(4),
        );
        assert_eq!(normalized.source_fault, None);
        assert_eq!(normalized.cache_owner_fault, None);
        assert_eq!(normalized.events.len(), 2);
        for event in normalized.events {
            if engine_owned_mm_identity {
                assert!(matches!(
                    event.event.data,
                    KvCacheEventData::Removed(data) if data.block_hashes.is_empty()
                ));
            } else {
                assert!(matches!(
                    event.event.data,
                    KvCacheEventData::Stored(data) if data.blocks.len() == 1
                ));
            }
        }
    }
}

#[test]
fn unscoped_sglang_store_keeps_the_cache_owner_available() {
    let worker = WorkerWithDpRank::new(17, 0);
    for medium in ["CPU", "STORAGE"] {
        let unscoped = serde_json::from_value(serde_json::json!({
            "type": "BlockStored", "block_hashes": [101], "token_ids": [10, 11, 12, 13],
            "block_size": 4, "medium": medium, "ownership": "kvcr",
            "cache_salt": "sglang-mm-v1:image", "request_cache_salt": null
        }))
        .unwrap();
        let mut owner = ZmqEventNormalizer::new(4)
            .with_engine_owned_mm_identity(true)
            .with_mm_request_cache_scope(true);
        let normalized = normalize_raw_batch(
            vec![unscoped, raw_store(Some(medium), Some("kvcr"), 102)],
            worker,
            4,
            KvStateIngressProtocol::SglangHiCacheV1,
            &mut ZmqEventNormalizer::new(4),
            &mut owner,
        );
        assert_eq!(normalized.source_fault, None);
        assert_eq!(normalized.cache_owner_fault, None);
        let [event] = normalized.events.as_slice() else {
            panic!("expected only the subsequent valid store on {medium}");
        };
        assert_eq!(
            event.placement.residency_domain,
            ResidencyDomain::CacheOwner
        );
        assert_eq!(
            event.block_id_mapping.as_ref().unwrap().stored[0].native,
            ExternalSequenceBlockHash(102)
        );
    }
}

#[test]
fn hybrid_cache_owner_projection_keeps_full_attention() {
    let worker = WorkerWithDpRank::new(17, 0);
    for (medium, kind) in ["CPU", "STORAGE"]
        .into_iter()
        .flat_map(|medium| ["mamba", "sliding_window"].map(|kind| (medium, kind)))
    {
        let recurrent = serde_json::from_value(serde_json::json!({
            "type": "BlockStored", "block_hashes": [100], "medium": medium,
            "token_ids": [], "block_size": 0, "group_idx": 0,
            "kv_cache_spec_kind": kind, "ownership": "kvcr"
        }))
        .unwrap();
        let full = serde_json::from_value(serde_json::json!({
            "type": "BlockStored", "block_hashes": [101], "medium": medium,
            "token_ids": [10, 11, 12, 13], "block_size": 4, "group_idx": 3,
            "kv_cache_spec_kind": "full_attention", "ownership": "kvcr"
        }))
        .unwrap();
        let learned_removal = serde_json::from_value(serde_json::json!({
            "type": "BlockRemoved", "block_hashes": [100], "medium": medium,
            "group_idx": 0, "ownership": "kvcr"
        }))
        .unwrap();
        let normalized = normalize_raw_batch(
            vec![recurrent, full, learned_removal],
            worker,
            4,
            KvStateIngressProtocol::VllmResidencyV1,
            &mut ZmqEventNormalizer::new(4),
            &mut ZmqEventNormalizer::new(4),
        );
        assert_eq!(normalized.cache_owner_fault, None, "{medium} {kind}");
        assert_eq!(
            normalized.events[0].placement.residency_domain,
            ResidencyDomain::CacheOwner
        );
        assert_eq!(normalized.events[0].placement.kv_cache_group, None);
        assert_eq!(
            normalized.events.len(),
            1,
            "{medium} {kind}: recurrent publishing is default-off"
        );
    }
}

#[test]
fn hybrid_removal_before_the_groups_first_store_is_forwarded() {
    // A normalizer attached after the store knows no group kinds, and the
    // removal carries none. KVCR residency outlives the attachment, so the
    // removal must still reach the index ahead of the next store.
    let worker = WorkerWithDpRank::new(17, 0);
    for medium in ["CPU", "STORAGE"] {
        let removal = serde_json::from_value(serde_json::json!({
            "type": "BlockRemoved", "block_hashes": [100], "medium": medium,
            "group_idx": 3, "ownership": "kvcr"
        }))
        .unwrap();
        let store = serde_json::from_value(serde_json::json!({
            "type": "BlockStored", "block_hashes": [101], "medium": medium,
            "token_ids": [10, 11, 12, 13], "block_size": 4, "group_idx": 3,
            "kv_cache_spec_kind": "full_attention", "ownership": "kvcr"
        }))
        .unwrap();
        let normalized = normalize_raw_batch(
            vec![removal, store],
            worker,
            4,
            KvStateIngressProtocol::VllmResidencyV1,
            &mut ZmqEventNormalizer::new(4),
            &mut ZmqEventNormalizer::new(4),
        );
        assert_eq!(normalized.cache_owner_fault, None);
        assert_eq!(normalized.events.len(), 2);
        assert!(
            normalized
                .events
                .iter()
                .all(|event| { event.placement.residency_domain == ResidencyDomain::CacheOwner })
        );
        let KvCacheEventData::Removed(removed) = &normalized.events[0].event.data else {
            panic!("expected the removal first");
        };
        assert_eq!(removed.block_hashes, vec![ExternalSequenceBlockHash(100)]);
        assert!(matches!(
            normalized.events[1].event.data,
            KvCacheEventData::Stored(_)
        ));
    }
}

#[test]
fn hybrid_projection_still_rejects_bad_owner_events() {
    for (kind, size, medium, reason) in [
        // Bad full-attention geometry, on both lower tiers.
        (
            Some("full_attention"),
            0,
            "CPU",
            "KVCR block size is incompatible",
        ),
        (
            Some("full_attention"),
            0,
            "STORAGE",
            "KVCR block size is incompatible",
        ),
        // An unknown kind, and a store whose group was never learned.
        (Some("unknown"), 4, "CPU", "KVCR event enrichment failed"),
        (
            Some("unknown"),
            4,
            "STORAGE",
            "KVCR event enrichment failed",
        ),
        (None, 4, "CPU", "KVCR event enrichment failed"),
        (None, 4, "STORAGE", "KVCR event enrichment failed"),
        // The medium gate runs before classification.
        (
            Some("mamba"),
            0,
            "GPU",
            "KVCR ownership has an unsupported storage medium",
        ),
    ] {
        let raw = serde_json::from_value(serde_json::json!({
            "type": "BlockStored", "block_hashes": [100], "medium": medium,
            "token_ids": [10, 11, 12, 13], "block_size": size, "group_idx": 3,
            "kv_cache_spec_kind": kind, "ownership": "kvcr"
        }))
        .unwrap();
        let normalized = normalize_raw_batch(
            vec![raw],
            WorkerWithDpRank::new(17, 0),
            4,
            KvStateIngressProtocol::VllmResidencyV1,
            &mut ZmqEventNormalizer::new(4),
            &mut ZmqEventNormalizer::new(4),
        );
        assert_eq!(
            normalized.cache_owner_fault,
            Some(reason),
            "{kind:?} {medium}"
        );
        assert!(normalized.events.is_empty());
    }
}

#[test]
fn raw_ownership_maps_domains_and_quarantines_unsupported_kvcr() {
    let worker = WorkerWithDpRank::new(17, 3);
    let mut framework = ZmqEventNormalizer::new(4);
    let mut cache_owner = ZmqEventNormalizer::new(4);
    let normalized = normalize_raw_batch(
        vec![
            raw_store(None, None, 101),
            raw_store(Some("CPU"), None, 102),
            raw_store(Some("CPU_PINNED"), Some("kvcr"), 103),
            raw_store(Some("STORAGE"), Some("kvcr"), 104),
            RawKvEvent::AllBlocksCleared {
                ownership: Some("kvcr".to_string()),
            },
        ],
        worker,
        4,
        KvStateIngressProtocol::VllmResidencyV1,
        &mut framework,
        &mut cache_owner,
    );
    assert_eq!(normalized.source_fault, None);
    assert_eq!(normalized.cache_owner_fault, None);
    assert_eq!(
        normalized
            .events
            .iter()
            .map(|event| (event.placement.residency_domain, event.placement.tier))
            .collect::<Vec<_>>(),
        vec![
            (ResidencyDomain::Worker, StorageTier::Device),
            (ResidencyDomain::Worker, StorageTier::HostPinned),
            (ResidencyDomain::CacheOwner, StorageTier::HostPinned),
            (ResidencyDomain::CacheOwner, StorageTier::Disk),
            (ResidencyDomain::CacheOwner, StorageTier::Device),
        ]
    );

    let normalized = normalize_raw_batch(
        vec![
            raw_store(Some("GPU"), Some("kvcr"), 105),
            raw_store(None, None, 106),
        ],
        worker,
        4,
        KvStateIngressProtocol::VllmResidencyV1,
        &mut framework,
        &mut cache_owner,
    );
    assert_eq!(
        normalized.cache_owner_fault,
        Some("KVCR ownership has an unsupported storage medium")
    );
    assert_eq!(normalized.source_fault, None);
    assert_eq!(normalized.events.len(), 1);
    assert_eq!(
        normalized.events[0].placement.residency_domain,
        ResidencyDomain::Worker
    );

    assert_eq!(
        ZmqEventNormalizer::new(4)
            .preprocess_with_reason(raw_store(Some("CPU"), Some("kvcr"), 107), worker)
            .unwrap_err(),
        dynamo_kv_events::zmq_wire::ZmqEventFilterReason::UnsupportedOwnership
    );

    let normalized = normalize_raw_batch(
        vec![raw_store(Some("CPU"), Some("future_owner"), 108)],
        worker,
        4,
        KvStateIngressProtocol::VllmResidencyV1,
        &mut framework,
        &mut cache_owner,
    );
    assert_eq!(normalized.source_fault, Some("unknown raw event ownership"));
}

#[tokio::test]
async fn production_named_map_ownership_reaches_exact_local_recovery_owners() {
    let wire = (
        1.0f64,
        vec![
            serde_json::json!({
                "type": "BlockStored",
                "block_hashes": [101],
                "parent_block_hash": null,
                "token_ids": [10, 11, 12, 13],
                "block_size": 4,
                "medium": "CPU_PINNED",
                "locality": "LOCAL",
                "ownership": "kvcr"
            }),
            serde_json::json!({
                "type": "BlockStored",
                "block_hashes": [102, 202],
                "parent_block_hash": 101,
                "token_ids": [14, 15, 16, 17, 18, 19, 20, 21],
                "block_size": 4,
                "medium": "STORAGE",
                "locality": "LOCAL",
                "ownership": "kvcr"
            }),
            serde_json::json!({
                "type": "BlockRemoved",
                "block_hashes": [102],
                "medium": "STORAGE",
                "locality": "LOCAL",
                "ownership": "kvcr"
            }),
            serde_json::json!({
                "type": "BlockStored",
                "block_hashes": [105],
                "parent_block_hash": null,
                "token_ids": [22, 23, 24, 25],
                "block_size": 4,
                "medium": "CPU_PINNED",
                "locality": "LOCAL",
                "ownership": "kvcr"
            }),
            serde_json::json!({
                "type": "BlockRemoved",
                "block_hashes": [101],
                "medium": "CPU_PINNED",
                "locality": "LOCAL",
                "ownership": "kvcr"
            }),
            serde_json::json!({
                "type": "BlockStored",
                "block_hashes": [106],
                "parent_block_hash": null,
                "token_ids": [26, 27, 28, 29],
                "block_size": 4,
                "medium": "CPU",
                "locality": "LOCAL"
            }),
            serde_json::json!({
                "type": "BlockStored",
                "block_hashes": [104],
                "parent_block_hash": null,
                "token_ids": [30, 31, 32, 33],
                "block_size": 4,
                "medium": "GPU"
            }),
        ],
        Some(3i32),
    );
    let payload = rmp_serde::to_vec_named(&wire).unwrap();
    let batch = dynamo_kv_events::zmq_wire::decode_event_batch(&payload).unwrap();
    let worker = WorkerWithDpRank::new(17, 3);
    let mut framework = ZmqEventNormalizer::new(4);
    let mut cache_owner = ZmqEventNormalizer::new(4);
    let normalized = normalize_raw_batch(
        batch.events,
        worker,
        4,
        KvStateIngressProtocol::VllmResidencyV1,
        &mut framework,
        &mut cache_owner,
    );

    assert_eq!(normalized.cache_owner_fault, None);
    assert_eq!(
        normalized
            .events
            .iter()
            .map(|event| (event.placement.residency_domain, event.placement.tier))
            .collect::<Vec<_>>(),
        vec![
            (ResidencyDomain::CacheOwner, StorageTier::HostPinned),
            (ResidencyDomain::CacheOwner, StorageTier::Disk),
            (ResidencyDomain::CacheOwner, StorageTier::Disk),
            (ResidencyDomain::CacheOwner, StorageTier::HostPinned),
            (ResidencyDomain::CacheOwner, StorageTier::HostPinned),
            (ResidencyDomain::Worker, StorageTier::HostPinned),
            (ResidencyDomain::Worker, StorageTier::Device),
        ]
    );

    let identity = KvStateAgentIdentity {
        cache_owner_id: cache_owner_id(),
        publisher_id: 41,
        protocol_version: KvStateProtocolVersion::V2,
    };
    let status = Arc::new(KvStateAgentStatusCell::new(KvStateAgentStatus {
        identity: identity.clone(),
        attachment: None,
        cache_owner_ready: true,
        outbound_cursor: 0,
    }));
    let local_indexer = Arc::new(LocalKvIndexer::new(
        CancellationToken::new(),
        4,
        Arc::new(KvIndexerMetrics::new_unregistered()),
        32,
    ));
    let (_control_tx, control_rx) = mpsc::channel(CONTROL_QUEUE_CAPACITY);
    let (_ingress_tx, ingress_rx) = mpsc::unbounded_channel();
    let mut coordinator = Coordinator {
        publisher: RecordingSink::default(),
        local_indexer: local_indexer.clone(),
        identity,
        slot_dp_rank: 3,
        process_local_inventory: false,
        status,
        withdrawal_tx: mpsc::unbounded_channel().0,
        control_rx,
        ingress_rx,
        attachment: None,
        ingress_generation: None,
        next_outbound_id: 1,
        next_attachment_generation: 1,
        source_cursor: SourceCursorState::default(),
        dedup: EventDedupFilter::new(),
        worker_domain_failed: false,
        cache_owner_domain_failed: false,
        source_failed: false,
    };
    let mut attachment = test_attachment(worker, "tcp://framework");
    coordinator.attach(&mut attachment).await.unwrap();
    coordinator
        .handle_ingress(IngressBatch {
            generation: attachment.generation,
            source_cursor: 1,
            chunk_index: 0,
            final_chunk: true,
            events: normalized.events,
            source_fault: normalized.source_fault,
            cache_owner_fault: normalized.cache_owner_fault,
        })
        .await
        .unwrap();
    let WorkerKvQueryResponse::TreeDump { events, .. } =
        local_indexer.get_events_in_id_range(None, None).await
    else {
        panic!("expected a complete local snapshot")
    };
    let cache_owner_tiers = events
        .iter()
        .filter_map(|event| {
            (event.state_source == Some(cache_owner_id())).then_some(event.storage_tier)
        })
        .collect::<HashSet<_>>();
    assert_eq!(
        cache_owner_tiers,
        HashSet::from([StorageTier::HostPinned, StorageTier::Disk])
    );

    let boundary_wire = (
        2.0f64,
        vec![
            serde_json::json!({
                "type": "BlockStored",
                "block_hashes": [108],
                "parent_block_hash": null,
                "token_ids": [34, 35, 36, 37],
                "block_size": 4,
                "medium": "GPU"
            }),
            serde_json::json!({
                "type": "AllBlocksCleared"
            }),
            serde_json::json!({
                "type": "AllBlocksCleared",
                "ownership": "kvcr"
            }),
        ],
        Some(3i32),
    );
    let payload = rmp_serde::to_vec_named(&boundary_wire).unwrap();
    let batch = dynamo_kv_events::zmq_wire::decode_event_batch(&payload).unwrap();
    let normalized = normalize_raw_batch(
        batch.events,
        worker,
        4,
        KvStateIngressProtocol::VllmResidencyV1,
        &mut framework,
        &mut cache_owner,
    );
    assert_eq!(normalized.source_fault, None);
    assert_eq!(normalized.cache_owner_fault, None);
    assert_eq!(
        normalized
            .events
            .iter()
            .map(|event| event.placement.residency_domain)
            .collect::<Vec<_>>(),
        vec![
            ResidencyDomain::Worker,
            ResidencyDomain::Worker,
            ResidencyDomain::CacheOwner,
        ]
    );
}

fn send_ingress(
    tx: &mpsc::UnboundedSender<IngressBatch>,
    generation: u64,
    source_cursor: u64,
    events: Vec<PlacementEvent>,
) -> Result<()> {
    tx.send(IngressBatch {
        generation,
        source_cursor,
        chunk_index: 0,
        final_chunk: true,
        events,
        source_fault: None,
        cache_owner_fault: None,
    })
    .context("state-agent test ingress queue closed")
}

#[test]
fn listener_admission_does_not_wait_for_coordinator_progress() {
    let (tx, mut rx) = mpsc::unbounded_channel();
    for source_cursor in 1..=1_024 {
        admit_ingress(
            &tx,
            IngressBatch {
                generation: 7,
                source_cursor,
                chunk_index: 0,
                final_chunk: true,
                events: Vec::new(),
                source_fault: None,
                cache_owner_fault: None,
            },
        )
        .unwrap();
    }

    assert_eq!(rx.try_recv().unwrap().source_cursor, 1);
    assert_eq!(rx.len(), 1_023);
}

async fn detach(control: &mpsc::Sender<ControlCommand>, generation: u64) -> Result<u64> {
    let (response, received) = oneshot::channel();
    control
        .send(ControlCommand::BeginDetach {
            generation,
            response,
        })
        .await
        .unwrap();
    received.await.unwrap()?;
    let (response, received) = oneshot::channel();
    control
        .send(ControlCommand::CompleteDetach {
            generation,
            response,
        })
        .await
        .unwrap();
    received.await.unwrap()
}

async fn quarantine(control: &mpsc::Sender<ControlCommand>, generation: u64, reason: &'static str) {
    let (response, received) = oneshot::channel();
    control
        .send(ControlCommand::Quarantine {
            generation,
            reason,
            response,
        })
        .await
        .unwrap();
    received.await.unwrap();
}

#[tokio::test]
async fn one_stream_lifecycle_preserves_cache_owner_across_worker_reattach() {
    let owner = cache_owner_id();
    let first_worker = WorkerWithDpRank::new(17, 3);
    let replacement_worker = WorkerWithDpRank::new(29, 3);
    let identity = KvStateAgentIdentity {
        cache_owner_id: owner,
        publisher_id: 41,
        protocol_version: KvStateProtocolVersion::V2,
    };
    let status = Arc::new(KvStateAgentStatusCell::new(KvStateAgentStatus {
        identity: identity.clone(),
        attachment: None,
        cache_owner_ready: true,
        outbound_cursor: 0,
    }));
    let cancel = CancellationToken::new();
    let local_indexer = Arc::new(LocalKvIndexer::new(
        cancel.child_token(),
        4,
        Arc::new(KvIndexerMetrics::new_unregistered()),
        32,
    ));
    let sink = RecordingSink::default();
    let output = sink.events.clone();
    let publications = sink.publications.clone();
    let sink_observer = sink.clone();
    let (control_tx, control_rx) = mpsc::channel(CONTROL_QUEUE_CAPACITY);
    let (ingress_tx, ingress_rx) = mpsc::unbounded_channel();
    let task = tokio::spawn(
        Coordinator {
            publisher: sink,
            local_indexer: local_indexer.clone(),
            identity: identity.clone(),
            slot_dp_rank: 3,
            process_local_inventory: false,
            status: status.clone(),
            withdrawal_tx: mpsc::unbounded_channel().0,
            control_rx,
            ingress_rx,
            attachment: None,
            ingress_generation: None,
            next_outbound_id: 1,
            next_attachment_generation: 1,
            source_cursor: SourceCursorState::default(),
            dedup: EventDedupFilter::new(),
            worker_domain_failed: false,
            cache_owner_domain_failed: false,
            source_failed: false,
        }
        .run(cancel.child_token()),
    );

    let first = send_attach(
        &control_tx,
        test_attachment(first_worker, "tcp://framework-7"),
    )
    .await
    .unwrap();
    assert_eq!(first.ready_at_outbound_cursor, 1);
    assert_eq!(first.generation, 1);

    send_ingress(
        &ingress_tx,
        first.generation,
        1,
        vec![
            store(first_worker, ResidencyDomain::Worker, None, 101, 11),
            store(first_worker, ResidencyDomain::CacheOwner, None, 101, 11),
        ],
    )
    .unwrap();

    send_ingress(
        &ingress_tx,
        first.generation,
        2,
        vec![store(
            first_worker,
            ResidencyDomain::CacheOwner,
            Some(101),
            102,
            12,
        )],
    )
    .unwrap();
    sink_observer.wait_for_publications(3).await;
    quarantine(&control_tx, first.generation, "test interruption").await;
    assert!(!status.load().attachment.as_ref().unwrap().ready);
    assert_eq!(detach(&control_tx, first.generation).await.unwrap(), 5);

    let replacement = send_attach(
        &control_tx,
        test_attachment(replacement_worker, "tcp://framework-8"),
    )
    .await
    .unwrap();
    assert_eq!(replacement.ready_at_outbound_cursor, 6);
    assert_eq!(replacement.generation, 2);
    assert_eq!(
        status.load().attachment.as_ref().unwrap().worker,
        replacement_worker
    );

    let events = output.lock().unwrap().clone();
    assert_eq!(
        events
            .iter()
            .map(|event| event.event.event_id)
            .collect::<Vec<_>>(),
        vec![1, 2, 3, 4, 5, 6]
    );
    assert_eq!(
        events[1].residency_owner().unwrap(),
        ResidencyOwner::Worker(first_worker)
    );
    assert_eq!(events[1].state_source, Some(owner));
    assert_eq!(
        events[2].residency_owner().unwrap(),
        ResidencyOwner::CacheOwner(owner)
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| {
                event.resolved_residency_domain() == Ok(ResidencyDomain::CacheOwner)
            })
            .count(),
        2
    );
    assert_eq!(
        publications.load(Ordering::Relaxed),
        5,
        "each ingress chunk is published once rather than once per event"
    );

    let WorkerKvQueryResponse::TreeDump { events, .. } =
        local_indexer.get_events_in_id_range(None, None).await
    else {
        panic!("expected a complete local snapshot");
    };
    assert_eq!(
        events
            .iter()
            .filter(|event| event.state_source == Some(owner))
            .count(),
        2,
        "Worker detach and replacement must preserve exact CacheOwner state"
    );

    let (response, received) = oneshot::channel();
    control_tx
        .send(ControlCommand::Shutdown { response })
        .await
        .unwrap();
    received.await.unwrap();
    task.await.unwrap();
}

/// Whether a slot on `protocol` publishes the only remove of a Worker-domain block it saw
/// stored twice.
async fn repeated_store_publishes_its_remove(protocol: KvStateIngressProtocol) -> bool {
    let worker = WorkerWithDpRank::new(17, 3);
    let identity = KvStateAgentIdentity {
        cache_owner_id: cache_owner_id(),
        publisher_id: 41,
        protocol_version: KvStateProtocolVersion::V2,
    };
    let status = Arc::new(KvStateAgentStatusCell::new(KvStateAgentStatus {
        identity: identity.clone(),
        attachment: None,
        cache_owner_ready: true,
        outbound_cursor: 0,
    }));
    let local_indexer = Arc::new(LocalKvIndexer::new(
        CancellationToken::new(),
        4,
        Arc::new(KvIndexerMetrics::new_unregistered()),
        32,
    ));
    let sink = RecordingSink::default();
    let output = sink.events.clone();
    let (_control_tx, control_rx) = mpsc::channel(CONTROL_QUEUE_CAPACITY);
    let (_ingress_tx, ingress_rx) = mpsc::unbounded_channel();
    let mut coordinator = Coordinator {
        publisher: sink,
        local_indexer,
        identity,
        slot_dp_rank: 3,
        process_local_inventory: protocol.has_process_local_inventory(),
        status,
        withdrawal_tx: mpsc::unbounded_channel().0,
        control_rx,
        ingress_rx,
        attachment: None,
        ingress_generation: None,
        next_outbound_id: 1,
        next_attachment_generation: 1,
        source_cursor: SourceCursorState::default(),
        dedup: EventDedupFilter::new(),
        worker_domain_failed: false,
        cache_owner_domain_failed: false,
        source_failed: false,
    };
    let mut attachment = test_attachment(worker, "tcp://framework");
    attachment.ingress_protocol = protocol;
    coordinator.attach(&mut attachment).await.unwrap();

    let mut removal = store(worker, ResidencyDomain::Worker, None, 101, 11);
    removal.event.data = KvCacheEventData::Removed(KvCacheRemoveData {
        block_hashes: vec![ExternalSequenceBlockHash(101)],
    });
    let events = [
        store(worker, ResidencyDomain::Worker, None, 101, 11),
        store(worker, ResidencyDomain::Worker, None, 101, 11),
        removal,
    ];
    for (source_cursor, event) in (1..).zip(events) {
        coordinator
            .handle_ingress(IngressBatch {
                generation: attachment.generation,
                source_cursor,
                chunk_index: 0,
                final_chunk: true,
                events: vec![event],
                source_fault: None,
                cache_owner_fault: None,
            })
            .await
            .unwrap();
    }

    let published = output.lock().unwrap();
    published
        .iter()
        .any(|event| matches!(event.event.data, KvCacheEventData::Removed(_)))
}

#[tokio::test]
async fn sglang_slot_publishes_the_only_remove_of_a_repeated_store() {
    let protocol = KvStateIngressProtocol::SglangHiCacheV1;
    assert!(repeated_store_publishes_its_remove(protocol).await);
}

#[tokio::test]
async fn vllm_slot_keeps_counting_repeated_stores() {
    // vLLM emits a remove per store, so the first of two removes must not pass.
    let protocol = KvStateIngressProtocol::VllmResidencyV1;
    assert!(!repeated_store_publishes_its_remove(protocol).await);
}

#[tokio::test]
async fn detach_accepts_cache_owner_ingress_after_readiness_withdrawal() {
    check_detach_lifetime(KvStateIngressProtocol::VllmResidencyV1, false, false).await;
}

#[tokio::test]
async fn sglang_inventory_is_cleared_on_detach_and_retires_on_gaps() {
    check_detach_lifetime(KvStateIngressProtocol::SglangHiCacheV1, true, true).await;
}

#[tokio::test]
async fn in_process_vllm_inventory_is_cleared_on_detach_and_tolerates_gaps() {
    check_detach_lifetime(KvStateIngressProtocol::VllmResidencyV1, true, false).await;
}

async fn check_detach_lifetime(
    protocol: KvStateIngressProtocol,
    process_local: bool,
    retires_on_gap: bool,
) {
    let owner = cache_owner_id();
    let worker = WorkerWithDpRank::new(17, 3);
    let identity = KvStateAgentIdentity {
        cache_owner_id: owner,
        publisher_id: 41,
        protocol_version: KvStateProtocolVersion::V2,
    };
    let status = Arc::new(KvStateAgentStatusCell::new(KvStateAgentStatus {
        identity: identity.clone(),
        attachment: None,
        cache_owner_ready: true,
        outbound_cursor: 0,
    }));
    let cancel = CancellationToken::new();
    let local_indexer = Arc::new(LocalKvIndexer::new(
        cancel,
        4,
        Arc::new(KvIndexerMetrics::new_unregistered()),
        32,
    ));
    let sink = RecordingSink::default();
    let output = sink.events.clone();
    let (_control_tx, control_rx) = mpsc::channel(CONTROL_QUEUE_CAPACITY);
    let (_ingress_tx, ingress_rx) = mpsc::unbounded_channel();
    let mut coordinator = Coordinator {
        publisher: sink,
        local_indexer: local_indexer.clone(),
        identity,
        slot_dp_rank: 3,
        process_local_inventory: process_local,
        status,
        withdrawal_tx: mpsc::unbounded_channel().0,
        control_rx,
        ingress_rx,
        attachment: None,
        ingress_generation: None,
        next_outbound_id: 1,
        next_attachment_generation: 1,
        source_cursor: SourceCursorState::default(),
        dedup: EventDedupFilter::new(),
        worker_domain_failed: false,
        cache_owner_domain_failed: false,
        source_failed: false,
    };
    let mut attachment = test_attachment(worker, "tcp://framework");
    attachment.ingress_protocol = protocol;
    coordinator.attach(&mut attachment).await.unwrap();

    coordinator.begin_detach(attachment.generation).unwrap();
    assert_eq!(coordinator.status.load().cache_owner_ready, !process_local);
    coordinator
        .handle_ingress(IngressBatch {
            generation: attachment.generation,
            source_cursor: 1,
            chunk_index: 0,
            final_chunk: true,
            events: vec![
                store(worker, ResidencyDomain::Worker, None, 101, 11),
                store(worker, ResidencyDomain::CacheOwner, None, 201, 21),
            ],
            source_fault: None,
            cache_owner_fault: None,
        })
        .await
        .unwrap();
    assert_eq!(
        coordinator
            .complete_detach(attachment.generation)
            .await
            .unwrap(),
        if process_local { 5 } else { 4 }
    );

    let events = output.lock().unwrap().clone();
    assert_eq!(
        events
            .iter()
            .map(|event| (
                event.event.event_id,
                event.resolved_residency_domain().unwrap(),
                matches!(event.event.data, KvCacheEventData::Cleared),
            ))
            .collect::<Vec<_>>(),
        if process_local {
            vec![
                (1, ResidencyDomain::Worker, true),
                (2, ResidencyDomain::CacheOwner, true),
                (3, ResidencyDomain::Worker, false),
                (4, ResidencyDomain::Worker, true),
                (5, ResidencyDomain::CacheOwner, true),
            ]
        } else {
            vec![
                (1, ResidencyDomain::Worker, true),
                (2, ResidencyDomain::Worker, false),
                (3, ResidencyDomain::CacheOwner, false),
                (4, ResidencyDomain::Worker, true),
            ]
        }
    );
    let WorkerKvQueryResponse::TreeDump { events, .. } =
        local_indexer.get_events_in_id_range(None, None).await
    else {
        panic!("expected full snapshot")
    };
    assert_eq!(
        events
            .iter()
            .filter(|event| event.state_source == Some(owner))
            .count(),
        usize::from(!process_local)
    );

    let mut replacement = test_attachment(worker, "tcp://framework-2");
    replacement.ingress_protocol = protocol;
    coordinator.attach(&mut replacement).await.unwrap();
    coordinator
        .handle_ingress(IngressBatch {
            generation: replacement.generation,
            source_cursor: 1,
            chunk_index: 0,
            final_chunk: false,
            events: vec![store(worker, ResidencyDomain::CacheOwner, None, 301, 31)],
            source_fault: None,
            cache_owner_fault: None,
        })
        .await
        .unwrap();
    let cursor_before_gap = coordinator.outbound_cursor();
    let result = coordinator
        .handle_ingress(IngressBatch {
            generation: replacement.generation,
            source_cursor: 3,
            chunk_index: 0,
            final_chunk: true,
            events: vec![
                store(worker, ResidencyDomain::Worker, None, 401, 41),
                store(worker, ResidencyDomain::CacheOwner, None, 402, 42),
            ],
            source_fault: None,
            cache_owner_fault: None,
        })
        .await;
    if retires_on_gap {
        assert!(result.is_err());
        assert_eq!(coordinator.outbound_cursor(), cursor_before_gap);
        assert!(!coordinator.status.load().cache_owner_ready);
        assert!(!coordinator.status.load().attachment.as_ref().unwrap().ready);
    } else {
        result.unwrap();
        assert_eq!(coordinator.outbound_cursor(), cursor_before_gap + 2);
        assert!(coordinator.status.load().cache_owner_ready);
        assert!(coordinator.status.load().attachment.as_ref().unwrap().ready);
    }
    coordinator.begin_detach(replacement.generation).unwrap();
    coordinator
        .complete_detach(replacement.generation)
        .await
        .unwrap();
    assert_eq!(
        coordinator.status.load().cache_owner_ready,
        !process_local,
        "only Guard-backed inventory may outlive a detached engine"
    );
}

#[tokio::test]
async fn aborted_attach_leaves_process_local_inventory_unready() {
    for process_local in [true, false] {
        let identity = KvStateAgentIdentity {
            cache_owner_id: cache_owner_id(),
            publisher_id: 41,
            protocol_version: KvStateProtocolVersion::V2,
        };
        let status = Arc::new(KvStateAgentStatusCell::new(KvStateAgentStatus {
            identity: identity.clone(),
            attachment: None,
            cache_owner_ready: !process_local,
            outbound_cursor: 0,
        }));
        let (_control_tx, control_rx) = mpsc::channel(CONTROL_QUEUE_CAPACITY);
        let (_ingress_tx, ingress_rx) = mpsc::unbounded_channel();
        let mut coordinator = Coordinator {
            publisher: RecordingSink::default(),
            local_indexer: Arc::new(LocalKvIndexer::new(
                CancellationToken::new(),
                4,
                Arc::new(KvIndexerMetrics::new_unregistered()),
                32,
            )),
            identity,
            slot_dp_rank: 3,
            process_local_inventory: process_local,
            status,
            withdrawal_tx: mpsc::unbounded_channel().0,
            control_rx,
            ingress_rx,
            attachment: None,
            ingress_generation: None,
            next_outbound_id: 1,
            next_attachment_generation: 1,
            source_cursor: SourceCursorState::default(),
            dedup: EventDedupFilter::new(),
            worker_domain_failed: false,
            cache_owner_domain_failed: false,
            source_failed: false,
        };
        let mut attachment = test_attachment(WorkerWithDpRank::new(17, 3), "tcp://framework");
        coordinator.attach(&mut attachment).await.unwrap();
        assert!(coordinator.status.load().cache_owner_ready);

        // What `KvStateAgent::attach` sends when the raw listener fails to start.
        let (response, aborted) = oneshot::channel();
        coordinator
            .handle_control(ControlCommand::AbortAttach {
                generation: attachment.generation,
                response,
            })
            .await;
        aborted.await.unwrap();

        let status = coordinator.status.load();
        assert!(status.attachment.is_none());
        assert_eq!(
            status.cache_owner_ready, !process_local,
            "process-local inventory needs an attached engine"
        );
    }
}

/// Fails the first `failures` withdrawals.
struct FlakyUnregisterDiscovery {
    inner: MockDiscovery,
    failures: AtomicUsize,
}

#[async_trait]
impl Discovery for FlakyUnregisterDiscovery {
    fn instance_id(&self) -> u64 {
        self.inner.instance_id()
    }

    async fn register_internal(&self, spec: DiscoverySpec) -> Result<DiscoveryInstance> {
        self.inner.register_internal(spec).await
    }

    async fn unregister(&self, instance: DiscoveryInstance) -> Result<()> {
        let failed = self
            .failures
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |left| {
                left.checked_sub(1)
            });
        if failed.is_ok() {
            anyhow::bail!("injected withdrawal failure");
        }
        self.inner.unregister(instance).await
    }

    async fn list(&self, query: DiscoveryQuery) -> Result<Vec<DiscoveryInstance>> {
        self.inner.list(query).await
    }

    async fn list_and_watch(
        &self,
        query: DiscoveryQuery,
        cancel_token: Option<CancellationToken>,
    ) -> Result<DiscoveryStream> {
        self.inner.list_and_watch(query, cancel_token).await
    }
}

#[tokio::test(start_paused = true)]
async fn shutdown_withdrawal_is_retried_in_the_background() {
    // The inline attempt and the first retry fail; the retry after the
    // first backoff succeeds.
    let discovery = Arc::new(FlakyUnregisterDiscovery {
        inner: MockDiscovery::new(Some(1), SharedMockRegistry::new()),
        failures: AtomicUsize::new(2),
    });
    let endpoint = EndpointId::from("ns.backend.generate");
    let source = discovery
        .register(DiscoverySpec::EventSource {
            scope: EventScope::Endpoint {
                endpoint: endpoint.clone(),
            },
            topic: KV_STATE_SOURCE_TOPIC_V2.to_string(),
            publisher_id: 41,
            metadata: serde_json::Value::Null,
        })
        .await
        .unwrap();
    let sources = DiscoveryQuery::EventSources(EventSourceQuery::endpoint_topic(
        endpoint,
        KV_STATE_SOURCE_TOPIC_V2,
    ));
    let record = Arc::new(Mutex::new(Some(source)));

    withdraw_on_shutdown(
        discovery.clone(),
        &tokio::runtime::Handle::current(),
        &record,
        "persistent source advertisement",
        CancellationToken::new(),
    )
    .await;
    // Shutdown is not held up, and the record is kept for the retry.
    assert!(record.lock().await.is_some());
    assert_eq!(discovery.list(sources.clone()).await.unwrap().len(), 1);

    tokio::time::sleep(Duration::from_secs(1)).await;
    assert!(record.lock().await.is_none());
    assert!(discovery.list(sources).await.unwrap().is_empty());
}

#[tokio::test]
async fn lossy_sequence_and_publication_failures_do_not_reuse_outbound_ids() {
    let worker = WorkerWithDpRank::new(17, 3);
    let identity = KvStateAgentIdentity {
        cache_owner_id: cache_owner_id(),
        publisher_id: 41,
        protocol_version: KvStateProtocolVersion::V2,
    };
    let status = Arc::new(KvStateAgentStatusCell::new(KvStateAgentStatus {
        identity: identity.clone(),
        attachment: None,
        cache_owner_ready: true,
        outbound_cursor: 0,
    }));
    let local_indexer = Arc::new(LocalKvIndexer::new(
        CancellationToken::new(),
        4,
        Arc::new(KvIndexerMetrics::new_unregistered()),
        32,
    ));
    let sink = RecordingSink::default();
    let fail_publication = sink.fail.clone();
    let (_control_tx, control_rx) = mpsc::channel(CONTROL_QUEUE_CAPACITY);
    let (_ingress_tx, ingress_rx) = mpsc::unbounded_channel();
    let mut coordinator = Coordinator {
        publisher: sink,
        local_indexer: local_indexer.clone(),
        identity,
        slot_dp_rank: 3,
        process_local_inventory: false,
        status: status.clone(),
        withdrawal_tx: mpsc::unbounded_channel().0,
        control_rx,
        ingress_rx,
        attachment: None,
        ingress_generation: None,
        next_outbound_id: 1,
        next_attachment_generation: 1,
        source_cursor: SourceCursorState::default(),
        dedup: EventDedupFilter::new(),
        worker_domain_failed: false,
        cache_owner_domain_failed: false,
        source_failed: false,
    };
    let mut attachment = test_attachment(worker, "tcp://framework");
    coordinator.attach(&mut attachment).await.unwrap();
    let attached_snapshot = status.snapshot();
    let stale_event = store(worker, ResidencyDomain::Worker, None, 99, 9);
    assert!(
        coordinator
            .handle_ingress(IngressBatch {
                generation: attachment.generation + 1,
                source_cursor: 1,
                chunk_index: 0,
                final_chunk: true,
                events: vec![stale_event; MAX_INGRESS_EVENTS + 1],
                source_fault: None,
                cache_owner_fault: None,
            })
            .await
            .is_err()
    );
    assert!(status.load().attachment.as_ref().unwrap().ready);

    fail_publication.store(true, Ordering::Relaxed);
    coordinator
        .handle_ingress(IngressBatch {
            generation: attachment.generation,
            source_cursor: 1,
            chunk_index: 0,
            final_chunk: true,
            events: vec![store(worker, ResidencyDomain::Worker, None, 101, 11)],
            source_fault: None,
            cache_owner_fault: None,
        })
        .await
        .unwrap();
    assert_eq!(local_indexer.current_event_id(), 2);
    assert_eq!(status.load().outbound_cursor, 2);
    assert!(status.load().cache_owner_ready);
    assert!(status.load().attachment.as_ref().unwrap().ready);

    fail_publication.store(false, Ordering::Relaxed);
    coordinator
        .handle_ingress(IngressBatch {
            generation: attachment.generation,
            source_cursor: 3,
            chunk_index: 0,
            final_chunk: true,
            events: vec![store(worker, ResidencyDomain::Worker, Some(101), 102, 12)],
            source_fault: None,
            cache_owner_fault: None,
        })
        .await
        .unwrap();
    assert_eq!(status.load().outbound_cursor, 3);
    assert!(status.load().attachment.as_ref().unwrap().ready);
    assert!(
        Arc::ptr_eq(&attached_snapshot, &status.snapshot()),
        "ingress chunks advance the cursor without swapping the status snapshot"
    );

    // A single event above the chunk block bound is interpretable and must not fail closed.
    coordinator
        .handle_ingress(IngressBatch {
            generation: attachment.generation,
            source_cursor: 4,
            chunk_index: 0,
            final_chunk: true,
            events: vec![oversized_store(worker)],
            source_fault: None,
            cache_owner_fault: None,
        })
        .await
        .unwrap();
    assert!(status.load().attachment.as_ref().unwrap().ready);
}
