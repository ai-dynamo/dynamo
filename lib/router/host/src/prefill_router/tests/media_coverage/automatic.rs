// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[tokio::test]
async fn bypass_admits_and_dispatches_the_rank_selected_for_media_coverage() {
    let (runtime, host, dispatch) = conditional_test_host(true, None).await;
    let worker = *host.available_worker_ids().iter().next().unwrap();
    let warm_rank = WorkerWithDpRank::new(worker, 1);
    let mut request = SingleIn::new(request_with_media(Media::Pads(&[(17, 32)]), 25));
    assert!(request.routing.is_none());

    let block_size = host.kv_router().block_size();
    let (tokens, block_mm_infos) = request.block_mm_routing_info();
    let hashes = compute_block_hash_for_seq(
        tokens,
        block_size,
        BlockHashOptions {
            block_mm_infos,
            ..Default::default()
        },
    );
    let indexer = host.kv_router().indexer();
    indexer
        .try_apply_event(store_event(
            worker,
            warm_rank.dp_rank,
            1,
            &[],
            &[hashes[0].0, hashes[1].0],
            StorageTier::Device,
        ))
        .await
        .unwrap();
    flush(indexer).await;

    let preview = host
        .preview_kv_route(&request, RequestPhase::Decode)
        .await
        .unwrap();
    assert_eq!(preview.signals.worker, warm_rank);
    assert_eq!(preview.signals.cached_tokens, 32);
    assert_eq!(preview.signals.cache_prefix.unwrap().primary_blocks, 2);
    assert_eq!(
        MediaRequirement::from_request(&request, block_size as usize),
        MediaRequirement::Blocks(2)
    );

    let router = active_conditional_router_with(KvRouterConfig {
        conditional_disagg_enabled: true,
        conditional_disagg_media_requires_prefill: true,
        conditional_disagg_eff_isl_ratio_threshold: 0.75,
        ..Default::default()
    });
    router.set_test_binding(Some(epd::local_prefill_binding("coverage").await));
    assert!(router.decode_routing_host.set(host.clone()).is_ok());
    let decision = router
        .plan_conditional_disagg_decode(&mut request, "automatic-media-rank")
        .await
        .unwrap()
        .expect("the media is covered and the net-new token ratio is 0.5");
    assert_eq!(decision.plan.worker(), preview.signals.worker);
    assert_eq!(decision.plan.cache_prefix().unwrap().primary_blocks, 2);
    assert_eq!(decision.net_new_tokens, 32);

    let mut response = host.dispatch_kv_plan(request, decision.plan).await.unwrap();
    assert_eq!(response.next().await.unwrap().data.unwrap().token_ids, [7]);
    assert!(response.next().await.is_none());
    assert_eq!(*dispatch.targets.lock(), [warm_rank]);
    runtime.shutdown();
}
