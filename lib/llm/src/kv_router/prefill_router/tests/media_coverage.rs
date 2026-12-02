// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use dynamo_kv_events::event::{KvCacheEvent, KvCacheEventData, RouterEvent};
use dynamo_kv_events::residency::StorageTier;
use dynamo_kv_hashing::{
    multimodal::{
        BlockExtraInfo, BlockMmObjectInfo, mark_mm_hash_for_extra_key, pad_value_for_mm_hash,
    },
    routing::{BlockHashOptions, compute_block_hash_for_seq},
};
use dynamo_kv_indexer::host::RoutingDecisionHashes;
use dynamo_kv_indexer::testing::flush;
use dynamo_kv_router::plugins::request_classifier::RequestClassifier;
use dynamo_router_protocol::worker::WorkerWithDpRank;
use dynamo_state_sync::indexer::{Indexer, test_util::store_event};
use dynamo_worker_selection::host::{ConditionalDisaggDecisionInput, ConditionalDisaggPolicy};

#[derive(Clone, Copy)]
enum Media<'a> {
    Text,
    UuidOnly,
    NativeWithoutRouting,
    Blocks(&'a [usize]),
    Pads(&'a [(usize, usize)]),
}

fn request_with_media(media: Media<'_>, seed: u32) -> PreprocessedRequest {
    let mut request = inference_request();
    let mut tokens: Vec<u32> = (seed..seed + 64).collect();
    request.token_ids = Arc::new(tokens.clone());
    let mut blocks = vec![None; 4];
    let count = match media {
        Media::Text => {
            Arc::make_mut(&mut request.token_ids)[0] = pad_value_for_mm_hash(200);
            return request;
        }
        Media::UuidOnly => {
            request.multi_modal_uuids = Some(HashMap::from([(
                "image".into(),
                vec![Some("worker-cached-image".into())],
            )]));
            return request;
        }
        Media::NativeWithoutRouting => {
            request.extra_args = Some(serde_json::json!({
                "vllm_tito": {"features": {"mm_hashes": {"image": ["hash"]}}}
            }));
            return request;
        }
        Media::Blocks(positions) => {
            for (identity, &position) in positions.iter().enumerate() {
                blocks[position] = Some(BlockExtraInfo {
                    mm_objects: vec![BlockMmObjectInfo {
                        mm_hash: identity as u64,
                        offsets: vec![],
                    }],
                });
            }
            positions.len()
        }
        Media::Pads(spans) => {
            blocks.clear();
            let mut hashes = Vec::new();
            for (index, &(start, end)) in spans.iter().enumerate() {
                let hash = 200 + index as u64;
                hashes.push(format!("{hash:016x}"));
                tokens[start..end].fill(pad_value_for_mm_hash(hash));
            }
            request.extra_args = Some(serde_json::json!({"mm_hashes": hashes}));
            spans.len()
        }
    };
    request.mm_routing_info = Some(MmRoutingInfo {
        routing_token_ids: tokens,
        block_mm_infos: blocks,
        expanded_prompt_len: 64,
    });
    request.multi_modal_data = Some(HashMap::from([(
        "image_url".to_string(),
        (0..count)
            .map(|index| MultimodalData::RawUrl(format!("https://example.org/image-{index}.png")))
            .collect(),
    )]));
    request
}

#[tokio::test]
async fn plans_media_bypass_for_the_actual_rank_and_indexed_prefix() {
    let (runtime, host, _) = conditional_test_host(true, None).await;
    let worker = *host.available_worker_ids().iter().next().unwrap();
    let router = active_conditional_router_with(KvRouterConfig {
        conditional_disagg_enabled: true,
        conditional_disagg_media_requires_prefill: true,
        conditional_disagg_eff_isl_ratio_threshold: 2.0,
        ..Default::default()
    });
    assert!(router.decode_routing_host.set(host.clone()).is_ok());

    let cases = [
        ("text / zero overlap", Media::Text, 0, 0, 0, true),
        ("UUID only / unknown", Media::UuidOnly, 0, 0, 0, false),
        (
            "native media / unknown",
            Media::NativeWithoutRouting,
            0,
            0,
            0,
            false,
        ),
        (
            "block metadata / fully covered",
            Media::Blocks(&[0]),
            1,
            0,
            0,
            true,
        ),
        ("text prefix only", Media::Blocks(&[1]), 1, 0, 0, false),
        ("media / zero overlap", Media::Blocks(&[0]), 0, 0, 0, false),
        (
            "two objects / all covered",
            Media::Blocks(&[0, 1]),
            2,
            0,
            0,
            true,
        ),
        (
            "two objects / partially covered",
            Media::Blocks(&[0, 1]),
            1,
            0,
            0,
            false,
        ),
        (
            "pad-only / ends on the boundary",
            Media::Pads(&[(17, 32)]),
            2,
            0,
            0,
            true,
        ),
        (
            "pad-only / spans the boundary",
            Media::Pads(&[(17, 33)]),
            2,
            0,
            0,
            false,
        ),
        (
            "pad-only / starts on the boundary",
            Media::Pads(&[(32, 33)]),
            2,
            0,
            0,
            false,
        ),
        (
            "pad-only / two objects",
            Media::Pads(&[(1, 3), (17, 32)]),
            2,
            0,
            0,
            true,
        ),
        (
            "grouped frontend hashes",
            Media::Pads(&[(1, 3)]),
            1,
            0,
            0,
            true,
        ),
        (
            "vLLM routing hash marker",
            Media::Pads(&[(1, 3)]),
            1,
            0,
            0,
            true,
        ),
        (
            "invalid vLLM routing hash marker",
            Media::Pads(&[(1, 3)]),
            1,
            0,
            0,
            false,
        ),
        ("other DP rank is warm", Media::Blocks(&[1]), 1, 0, 0, false),
        ("host credit rounds up", Media::Blocks(&[1]), 1, 1, 0, false),
        ("disk credit rounds up", Media::Blocks(&[1]), 1, 0, 2, false),
        (
            "media in final aligned block",
            Media::Pads(&[(60, 64)]),
            4,
            0,
            0,
            false,
        ),
        (
            "media in final padded block",
            Media::Pads(&[(45, 49)]),
            4,
            0,
            0,
            false,
        ),
        (
            "media / prompt logprobs",
            Media::Pads(&[(1, 3)]),
            2,
            0,
            0,
            false,
        ),
    ];
    let mut mismatches = Vec::new();
    for (index, (name, media, device, host_blocks, disk, expect_bypass)) in
        cases.into_iter().enumerate()
    {
        let mut request = request_with_media(media, 1000 + index as u32 * 64);
        if name == "media in final padded block" {
            let info = request.mm_routing_info.as_mut().unwrap();
            info.expanded_prompt_len = 49;
            info.routing_token_ids[49..].fill(0);
        }
        if name == "media / prompt logprobs" {
            request.output_options.prompt_logprobs = Some(1);
        }
        match name {
            "grouped frontend hashes" => {
                request.extra_args = Some(serde_json::json!({
                    "mm_hashes_by_modality": { "image": [format!("{:016x}{}", 200, "1".repeat(48))] }
                }));
            }
            "vLLM routing hash marker" => {
                request.extra_args = Some(serde_json::json!({
                    "dynamo_mm_routing_hashes": [mark_mm_hash_for_extra_key(200)]
                }));
            }
            "invalid vLLM routing hash marker" => {
                request.extra_args = Some(serde_json::json!({
                    "dynamo_mm_routing_hashes": [format!("{:016x}{}", 200, "1".repeat(48))]
                }));
            }
            _ => {}
        }
        let hints = request.routing_mut();
        hints.decode_worker_id = Some(worker);
        hints.dp_rank = Some(1);
        let (tokens, block_mm_infos) = request.block_mm_routing_info();
        let hashes: Vec<u64> = compute_block_hash_for_seq(
            tokens,
            16,
            BlockHashOptions {
                block_mm_infos,
                ..Default::default()
            },
        )
        .into_iter()
        .map(|hash| hash.0)
        .collect();
        let indexer = host.kv_router().indexer();
        for (event, (rank, start, end, tier)) in [
            (
                0,
                0,
                if name == "other DP rank is warm" {
                    2
                } else {
                    0
                },
                StorageTier::Device,
            ),
            (1, 0, device, StorageTier::Device),
            (1, device, device + host_blocks, StorageTier::HostPinned),
            (
                1,
                device + host_blocks,
                device + host_blocks + disk,
                StorageTier::Disk,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            if start != end {
                indexer
                    .try_apply_event(store_event(
                        worker,
                        rank,
                        (index * 4 + event + 1) as u64,
                        &hashes[..start],
                        &hashes[start..end],
                        tier,
                    ))
                    .await
                    .unwrap();
                if tier != StorageTier::Device {
                    let (Indexer::Single { lower_tier, .. }
                    | Indexer::Concurrent { lower_tier, .. }) = indexer
                    else {
                        panic!("fixture requires a local indexer");
                    };
                    lower_tier
                        .get(tier)
                        .unwrap()
                        .flush_and_wait()
                        .await
                        .unwrap();
                }
            }
        }
        flush(indexer).await;

        let mut request = SingleIn::new(request);
        if host_blocks + disk != 0 {
            let signals = host
                .preview_kv_route(&request, RequestPhase::Decode)
                .await
                .unwrap()
                .signals;
            assert_eq!(signals.overlap_blocks, 2, "{name}");
        }
        let plan = router
            .plan_conditional_disagg_decode(&mut request, name)
            .await
            .unwrap();
        let bypass = plan.is_some();
        if let Some(decision) = plan {
            assert_eq!(decision.plan.worker().worker_id, worker, "{name}");
            assert_eq!(decision.plan.worker().dp_rank, 1, "{name}");
            decision.plan.abort(None).await;
        }
        if bypass != expect_bypass {
            mismatches.push((name, expect_bypass, bypass));
        }
    }
    assert!(
        mismatches.is_empty(),
        "coverage decisions (case, expected, actual) {mismatches:?}"
    );
    runtime.shutdown();
}

#[tokio::test]
async fn missing_cache_evidence_keeps_media_on_prefill_only_when_enabled() {
    let (runtime, host, _) = conditional_test_host(false, None).await;
    let mut mismatches = Vec::new();
    for (enabled, expect_bypass) in [(false, true), (true, false)] {
        let router = active_conditional_router_with(KvRouterConfig {
            conditional_disagg_enabled: true,
            conditional_disagg_media_requires_prefill: enabled,
            conditional_disagg_eff_isl_ratio_threshold: 2.0,
            ..Default::default()
        });
        assert!(router.decode_routing_host.set(host.clone()).is_ok());
        let mut request = SingleIn::new(request_with_media(Media::Pads(&[(0, 3)]), 25));
        let plan = router
            .plan_conditional_disagg_decode(&mut request, "unknown-cache")
            .await
            .unwrap();
        let bypass = plan.is_some();
        if let Some(decision) = plan {
            decision.plan.abort(None).await;
        }
        if bypass != expect_bypass {
            mismatches.push((enabled, expect_bypass, bypass));
        }
    }
    assert!(
        mismatches.is_empty(),
        "coverage decisions (enabled, expected, actual) {mismatches:?}"
    );
    runtime.shutdown();
}

#[tokio::test]
async fn predicted_overlap_does_not_prove_media_coverage() {
    let (runtime, host, _) = conditional_test_host(true, Some(60.0)).await;
    let worker = *host.available_worker_ids().iter().next().unwrap();
    let mut request = request_with_media(Media::Pads(&[(0, 3)]), 25);
    request.routing_mut().decode_worker_id = Some(worker);
    request.routing_mut().dp_rank = Some(1);
    let mut request = SingleIn::new(request);
    let (tokens, _) = request.block_mm_routing_info();
    let hashes = compute_block_hash_for_seq(tokens, 16, BlockHashOptions::default());
    let indexer = host.kv_router().indexer();
    indexer
        .record_routing_decision_hashes(
            WorkerWithDpRank::new(worker, 1),
            RoutingDecisionHashes::from_local_hashes(hashes),
        )
        .await
        .unwrap();
    flush(indexer).await;
    let preview = host
        .preview_kv_route(&request, RequestPhase::Decode)
        .await
        .unwrap();
    assert!(preview.signals.overlap_blocks > 0);
    let router = active_conditional_router_with(KvRouterConfig {
        conditional_disagg_enabled: true,
        conditional_disagg_media_requires_prefill: true,
        conditional_disagg_eff_isl_ratio_threshold: 2.0,
        ..Default::default()
    });
    assert!(router.decode_routing_host.set(host).is_ok());
    assert!(
        router
            .plan_conditional_disagg_decode(&mut request, "prediction")
            .await
            .unwrap()
            .is_none()
    );
    runtime.shutdown();
}

struct EvictDuringPolicy {
    host: Arc<RoutingHost>,
    worker: u64,
}

struct PassThroughClassifier;

impl RequestClassifier for PassThroughClassifier {}

#[async_trait]
impl ConditionalDisaggPolicy for EvictDuringPolicy {
    fn is_enabled(&self) -> bool {
        true
    }

    async fn should_bypass_remote_prefill(&self, _: ConditionalDisaggDecisionInput) -> bool {
        self.host
            .kv_router()
            .indexer()
            .try_apply_event(RouterEvent::new(
                self.worker,
                KvCacheEvent {
                    event_id: 2,
                    data: KvCacheEventData::Cleared,
                    dp_rank: 1,
                },
            ))
            .await
            .unwrap();
        true
    }
}

#[tokio::test]
async fn admission_rechecks_media_after_the_previewed_prefix_is_evicted() {
    let (runtime, host, _) = conditional_test_host(true, None).await;
    let worker = *host.available_worker_ids().iter().next().unwrap();
    let mut request = request_with_media(Media::Pads(&[(0, 3)]), 25);
    request.routing_mut().decode_worker_id = Some(worker);
    request.routing_mut().dp_rank = Some(1);
    let mut request = SingleIn::new(request);
    host.kv_router()
        .install_request_classifier(Box::new(PassThroughClassifier))
        .unwrap();
    let (tokens, _) = request.block_mm_routing_info();
    let hashes = compute_block_hash_for_seq(tokens, 16, BlockHashOptions::default());
    let indexer = host.kv_router().indexer();
    indexer
        .try_apply_event(store_event(
            worker,
            1,
            1,
            &[],
            &[hashes[0].0],
            StorageTier::Device,
        ))
        .await
        .unwrap();
    flush(indexer).await;
    let preview = host
        .preview_kv_route(&request, RequestPhase::Decode)
        .await
        .unwrap();
    assert_eq!(preview.signals.overlap_blocks, 1);

    let mut router = PrefillRouter::disabled_with_session_affinity_mode(
        Arc::new(ModelManager::new()),
        RouterMode::KV,
        None,
        SessionAffinityMode::Hard,
    );
    let setup = Arc::get_mut(&mut router).unwrap();
    setup.conditional_disagg_media_requires_prefill = true;
    setup.conditional_disagg_policy = Box::new(EvictDuringPolicy {
        host: host.clone(),
        worker,
    });
    assert!(setup.decode_routing_host.set(host).is_ok());
    assert!(
        router
            .plan_conditional_disagg_decode(&mut request, "eviction")
            .await
            .unwrap()
            .is_none()
    );
    assert!(
        request
            .migration_state
            .as_ref()
            .unwrap()
            .take_request_lifecycle()
            .is_some(),
        "the normal prefill path must retain the logical decode classifier lifecycle"
    );
    runtime.shutdown();
}
