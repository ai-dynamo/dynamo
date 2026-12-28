// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use std::collections::HashMap;

use dynamo_kv_events::{event::RouterEvent, residency::StorageTier};
use dynamo_kv_hashing::routing::{
    BlockHashOptions, compute_block_hash_for_seq, compute_seq_hash_for_block,
};
use dynamo_kv_indexer::{
    DiskHintSourceIdentity, RemoteFetchCapabilities, ResidencyProjection, ResidencyRoutingSnapshot,
    ResolvedDiskHintSource, RouterHintSourceMetadata,
};
use dynamo_kv_router::config::KvRouterConfig;
use dynamo_kv_router::services::indexer::backend::test_util::{flush, store_event};
use dynamo_kv_router::services::selection::SelectionServiceBuilder;
use dynamo_router_policies::{default_registry, register};
use dynamo_router_protocol::identity::{
    CacheOwnerId, CacheSemanticsId, ClusterId, IdentitySource, IndexerDomainId, PoolId,
    RoutingPartitionId, RoutingScopeId, StableDpSlotId,
};
use dynamo_router_protocol::worker::WorkerWithDpRank;
use dynamo_router_protocol::worker_type::WorkerType;
use dynamo_scheduler::host::WorkerRequest;

/// The shipped KVCR policy emits an SSD fetch for both SSD-only and mixed offers.
#[tokio::test]
async fn kvcr_books_disk_copy_and_emits_ssd_hint() {
    for mixed in [false, true] {
        let policy_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            policy_file.path(),
            "worker_selection:\n  aggregated:\n    type: kvcr\n",
        )
        .unwrap();
        let config = KvRouterConfig {
            use_kv_events: true,
            disk_kv_transfer_hints: true,
            router_queue_threshold: None,
            router_policy_config: Some(policy_file.path().display().to_string()),
            ..Default::default()
        };
        let mut registry = default_registry();
        register(&mut registry).unwrap();
        let service = SelectionServiceBuilder::new(config, WorkerType::Aggregated, registry)
            .indexer_threads(1)
            .build()
            .await
            .unwrap();
        let source = WorkerWithDpRank::new(1, 0);
        let target = WorkerWithDpRank::new(2, 0);
        let capabilities = RemoteFetchCapabilities {
            disk: ["adapter.v1".to_string()].into_iter().collect(),
        };
        for worker_id in [1, 2] {
            service
                .upsert_worker(WorkerRequest {
                    kv_events_endpoint: Some("tcp://127.0.0.1:5557".to_string()),
                    router_hint_worker_type: Some("decode".to_string()),
                    router_hint_remote_fetch_capabilities: HashMap::from([(
                        0,
                        capabilities.clone(),
                    )]),
                    worker_id,
                    model_name: "model".into(),
                    routing_group: "default".into(),
                    endpoint: Some(format!("http://worker-{worker_id}:8000")),
                    block_size: Some(4),
                    ..Default::default()
                })
                .await
                .unwrap();
        }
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
        let disk_source = ResolvedDiskHintSource::new(
            DiskHintSourceIdentity {
                cache_owner_id: owner,
                publisher_id: 10,
                attachment_generation: 1,
                readiness_epoch: 1,
            },
            source,
            RouterHintSourceMetadata {
                source_control_endpoint: "tcp://127.0.0.1:23280".into(),
                worker_type: "decode".into(),
                topology_domains: HashMap::new(),
                remote_fetch_capabilities: capabilities,
            },
        )
        .unwrap();
        let partition = service
            .core()
            .partition(&RoutingPartitionId::new("model", "default"))
            .unwrap();
        partition.indexer().set_residency_routing_snapshot(
            ResidencyRoutingSnapshot::from_projection(
                ResidencyProjection::new([(owner, source)]).unwrap(),
            )
            .with_disk_hint_sources([disk_source]),
        );
        let tokens: Vec<_> = (1..=12).collect();
        let local_hashes: Vec<_> =
            compute_block_hash_for_seq(&tokens, 4, BlockHashOptions::default())
                .iter()
                .map(|h| h.0)
                .collect();
        partition
            .indexer()
            .apply_event_routed(store_event(
                target.worker_id,
                target.dp_rank,
                1,
                &[],
                &local_hashes[..1],
                StorageTier::Device,
            ))
            .await
            .unwrap();
        for (tier, start, end) in [
            (StorageTier::HostPinned, 0, if mixed { 2 } else { 0 }),
            (StorageTier::Disk, if mixed { 2 } else { 0 }, 3),
        ] {
            if start == end {
                continue;
            }
            let event = store_event(
                source.worker_id,
                source.dp_rank,
                1,
                &local_hashes[..start],
                &local_hashes[start..end],
                tier,
            );
            partition
                .indexer()
                .apply_event_routed(RouterEvent::with_cache_owner(
                    source.worker_id,
                    event.event,
                    tier,
                    owner,
                ))
                .await
                .unwrap();
        }
        flush(partition.indexer()).await;
        let request = serde_json::from_value(serde_json::json!({
            "model_name": "model",
            "routing_group": "default",
            "selection_id": if mixed { "mixed" } else { "ssd-only" },
            "allowed_worker_ids": [target.worker_id],
            "token_ids": tokens,
        }))
        .unwrap();
        let response = service.select_and_reserve(request).await.unwrap();
        assert_eq!(response.worker_id, target.worker_id);
        let hint = response.kv_hint.expect("booked disk offer");
        assert_eq!(hint.actions.len(), 1);
        assert_eq!(hint.actions[0].payload["source_tier"], "ssd");
        assert_eq!(
            hint.actions[0].payload["source_control_endpoint"],
            "tcp://127.0.0.1:23280"
        );
        assert_eq!(
            hint.actions[0].payload["block_hashes"],
            serde_json::json!(compute_seq_hash_for_block(&compute_block_hash_for_seq(
                &tokens,
                4,
                BlockHashOptions::default()
            )))
        );
    }
}
