// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod automatic;

use super::*;
use crate::CachePrefix;
use crate::prefill_router::media_coverage::{MediaCoverage, MediaRequirement};
use dynamo_kv_events::residency::StorageTier;
use dynamo_kv_hashing::{
    multimodal::{
        BlockExtraInfo, BlockMmObjectInfo, mark_mm_hash_for_extra_key, pad_value_for_mm_hash,
    },
    routing::{BlockHashOptions, compute_block_hash_for_seq},
};
use dynamo_kv_indexer::host::RoutingDecisionHashes;
use dynamo_kv_indexer::testing::flush;
use dynamo_state_sync::indexer::{Indexer, test_util::store_event};

#[derive(Clone, Copy, Debug)]
pub(super) enum Media<'a> {
    Text,
    UuidOnly,
    NativeWithoutRouting,
    Blocks(&'a [usize]),
    Pads(&'a [(usize, usize)]),
    RepeatedImage { transferred: usize },
    Mixed,
    Grouped,
    Marked { valid: bool },
    PaddedTail,
    PromptLogprobs,
}

pub(super) fn request_with_media(media: Media<'_>, seed: u32) -> PreprocessedRequest {
    let media_layout = match media {
        Media::RepeatedImage { .. } | Media::Mixed => Media::Pads(&[(1, 3), (17, 20)]),
        Media::Grouped | Media::Marked { .. } | Media::PromptLogprobs => Media::Pads(&[(1, 3)]),
        Media::PaddedTail => Media::Pads(&[(45, 49)]),
        layout => layout,
    };
    let mut request = inference_request();
    let mut tokens: Vec<u32> = (seed..seed + 64).collect();
    request.token_ids = Arc::new(tokens.clone());
    let mut blocks = vec![None; 4];
    let count = match media_layout {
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
        _ => unreachable!("special cases have a concrete media layout"),
    };
    request.mm_routing_info = Some(MmRoutingInfo {
        routing_token_ids: tokens,
        block_mm_infos: blocks,
        expanded_prompt_len: 64,
    });
    request.multi_modal_data = Some(Arc::new(HashMap::from([(
        "image_url".to_string(),
        (0..count)
            .map(|index| MultimodalData::RawUrl(format!("https://example.org/image-{index}.png")))
            .collect(),
    )])));
    let routing = request.mm_routing_info.as_mut().unwrap();
    let hash = || format!("{:016x}{}", 200, "1".repeat(48));
    match media {
        Media::RepeatedImage { transferred } => {
            routing.routing_token_ids[17..20].fill(pad_value_for_mm_hash(200));
            let hash = hash();
            let specs =
                vec![serde_json::json!({"field_name": "__pickled_kwargs_item__"}); transferred];
            request.extra_args = Some(serde_json::json!({
                "mm_hashes_by_modality": {"image": [&hash, &hash]},
                "mm_kwargs_nixl": {"tensor_specs": specs, "mm_hashes": [&hash, &hash]}
            }));
            if transferred == count {
                request.multi_modal_data = None;
            }
        }
        Media::Mixed => {
            routing.routing_token_ids[1..3].copy_from_slice(&request.token_ids[1..3]);
            routing.block_mm_infos = vec![
                Some(BlockExtraInfo {
                    mm_objects: vec![BlockMmObjectInfo {
                        mm_hash: 200,
                        offsets: vec![(1, 3)],
                    }],
                }),
                None,
            ];
            request.extra_args = Some(serde_json::json!({
                "mm_hashes_by_modality": {"image": ["00000000000000c8"], "video": ["00000000000000c9"]}
            }));
        }
        Media::Grouped => {
            request.extra_args =
                Some(serde_json::json!({"mm_hashes_by_modality": {"image": [hash()]}}));
        }
        Media::Marked { valid } => {
            let marker = if valid {
                mark_mm_hash_for_extra_key(200)
            } else {
                hash()
            };
            request.extra_args = Some(serde_json::json!({"dynamo_mm_routing_hashes": [marker]}));
        }
        Media::PaddedTail => {
            routing.expanded_prompt_len = 49;
            routing.routing_token_ids[49..].fill(0);
        }
        Media::PromptLogprobs => request.output_options.prompt_logprobs = Some(1),
        _ => {}
    }
    request
}

#[test]
fn media_requirements_locate_the_last_real_media_block() {
    use Media::*;
    use MediaCoverage::{Covered, NoMedia, Uncovered, Unknown};
    use MediaRequirement::{Blocks as Required, NeedsPrefill};

    let cases = [
        (Text, MediaRequirement::None, 0, NoMedia),
        (UuidOnly, MediaRequirement::Unknown, 0, Unknown),
        (NativeWithoutRouting, MediaRequirement::Unknown, 0, Unknown),
        (Pads(&[(17, 33)]), Required(3), 2, Uncovered),
        (Pads(&[(32, 33)]), Required(3), 2, Uncovered),
        (Pads(&[(1, 3), (17, 32)]), Required(2), 2, Covered),
        (RepeatedImage { transferred: 1 }, Required(2), 1, Uncovered),
        (RepeatedImage { transferred: 2 }, Required(2), 2, Covered),
        (Mixed, Required(2), 1, Uncovered),
        (Grouped, Required(1), 1, Covered),
        (Marked { valid: true }, Required(1), 1, Covered),
        (
            Marked { valid: false },
            MediaRequirement::Unknown,
            1,
            Unknown,
        ),
        (Pads(&[(60, 64)]), NeedsPrefill, 4, Uncovered),
        (PaddedTail, NeedsPrefill, 4, Uncovered),
        (PromptLogprobs, MediaRequirement::Unknown, 2, Unknown),
    ];
    for (media, expected, depth, coverage) in cases {
        let request = request_with_media(media, 25);
        let required = MediaRequirement::from_request(&request, 16);
        assert_eq!(required, expected, "{media:?}");
        let prefix = CachePrefix {
            primary_blocks: depth,
            possible_local_blocks: depth,
        };
        assert_eq!(required.coverage(Some(prefix)), coverage, "{media:?}");
    }
}

#[tokio::test]
async fn plans_media_bypass_for_the_actual_rank_and_indexed_prefix() {
    let (runtime, host, _) = conditional_test_host(true, None).await;
    let worker = *host.available_worker_ids().iter().next().unwrap();
    let router = media_router(true);
    router.set_test_binding(Some(epd::local_prefill_binding("coverage").await));
    assert!(router.decode_routing_host.set(host.clone()).is_ok());

    use Media::Blocks;
    use StorageTier::{Device, Disk, HostPinned};
    let cases = [
        (
            "block metadata / fully covered",
            Blocks(&[0]),
            &[(1, Device, 1)][..],
            true,
        ),
        ("text prefix only", Blocks(&[1]), &[(1, Device, 1)], false),
        ("media / zero overlap", Blocks(&[0]), &[], false),
        (
            "two objects / all covered",
            Blocks(&[0, 1]),
            &[(1, Device, 2)],
            true,
        ),
        (
            "two objects / partially covered",
            Blocks(&[0, 1]),
            &[(1, Device, 1)],
            false,
        ),
        (
            "other rank is warm",
            Blocks(&[1]),
            &[(1, Device, 1), (0, Device, 2)],
            false,
        ),
        (
            "host credit rounds up",
            Blocks(&[1]),
            &[(1, Device, 1), (1, HostPinned, 1)],
            false,
        ),
        (
            "disk credit rounds up",
            Blocks(&[1]),
            &[(1, Device, 1), (1, Disk, 2)],
            false,
        ),
    ];
    for (index, (name, media, cache, expect_bypass)) in cases.into_iter().enumerate() {
        let mut request = request_with_media(media, 1000 + index as u32 * 64);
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
        let mut prefix = [0; 2];
        for (event, &(rank, tier, blocks)) in cache.iter().enumerate() {
            let start = prefix[rank as usize];
            let end = start + blocks;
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
            prefix[rank as usize] = end;
            if tier != Device {
                let (Indexer::Single { lower_tier, .. } | Indexer::Concurrent { lower_tier, .. }) =
                    indexer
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
        flush(indexer).await;

        let mut request = SingleIn::new(request);
        // The second event extends another rank or a lower tier, never rank 1's primary prefix.
        if cache.len() > 1 {
            let signals = host
                .preview_kv_route(&request, RequestPhase::Decode)
                .await
                .unwrap()
                .signals;
            assert_eq!(signals.worker, WorkerWithDpRank::new(worker, 1), "{name}");
            let prefix = signals.cache_prefix.unwrap();
            assert_eq!(prefix.primary_blocks, 1, "{name}");
            assert!(prefix.possible_local_blocks >= 2, "{name}");
            if cache.iter().any(|&(_, tier, _)| tier != Device) {
                assert_eq!(signals.overlap_blocks, 2, "{name}");
            }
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
        assert_eq!(bypass, expect_bypass, "{name}");
    }
    runtime.shutdown();
}

#[tokio::test]
async fn repeated_image_requires_both_occurrences_on_the_same_rank() {
    let (runtime, host, _) = conditional_test_host(true, None).await;
    let worker = *host.available_worker_ids().iter().next().unwrap();
    let router = media_router(true);
    router.set_test_binding(Some(epd::local_prefill_binding("repeated").await));
    assert!(router.decode_routing_host.set(host.clone()).is_ok());
    let mut request = SingleIn::new(request_with_media(
        Media::RepeatedImage { transferred: 1 },
        25,
    ));
    request.routing_mut().decode_worker_id = Some(worker);
    request.routing_mut().dp_rank = Some(1);
    let tokens = request.block_mm_routing_info().0;
    let hashes = compute_block_hash_for_seq(tokens, 16, BlockHashOptions::default());
    let blocks = [hashes[0].0, hashes[1].0];
    let indexer = host.kv_router().indexer();
    for depth in [1, 2] {
        indexer
            .try_apply_event(store_event(
                worker,
                1,
                depth as u64,
                &blocks[..depth - 1],
                &blocks[depth - 1..depth],
                StorageTier::Device,
            ))
            .await
            .unwrap();
        flush(indexer).await;
        let preview = host
            .preview_kv_route(&request, RequestPhase::Decode)
            .await
            .unwrap();
        assert_eq!(preview.signals.worker, WorkerWithDpRank::new(worker, 1));
        assert_eq!(
            preview.signals.cache_prefix.unwrap().primary_blocks,
            depth as u32
        );
        let decision = router
            .plan_conditional_disagg_decode(&mut request, "repeated")
            .await
            .unwrap();
        assert_eq!(decision.is_some(), depth == 2);
        if let Some(decision) = decision {
            assert_eq!(decision.plan.worker(), preview.signals.worker);
            assert_eq!(decision.plan.cache_prefix().unwrap().primary_blocks, 2);
            decision.plan.abort(None).await;
        }
    }
    runtime.shutdown();
}

#[tokio::test]
async fn missing_cache_evidence_keeps_media_on_prefill_only_when_enabled() {
    let (runtime, host, _) = conditional_test_host(false, None).await;
    let binding = epd::local_prefill_binding("missing-evidence").await;
    for enabled in [false, true] {
        let router = media_router(enabled);
        router.set_test_binding(Some(binding.clone()));
        assert!(router.decode_routing_host.set(host.clone()).is_ok());
        let mut request = SingleIn::new(request_with_media(Media::Pads(&[(0, 3)]), 25));
        let plan = router
            .plan_conditional_disagg_decode(&mut request, "unknown-cache")
            .await
            .unwrap();
        assert_eq!(plan.is_some(), !enabled);
        if let Some(decision) = plan {
            decision.plan.abort(None).await;
        }
    }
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
    assert!(preview.signals.cache_prefix.is_none());
    let router = media_router(true);
    router.set_test_binding(Some(epd::local_prefill_binding("prediction").await));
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
