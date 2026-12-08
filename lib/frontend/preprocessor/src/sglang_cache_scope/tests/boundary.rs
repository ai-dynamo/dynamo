// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_kv_events::zmq_wire::{ZmqEventNormalizer, decode_event_batch};
use dynamo_kv_indexer::host::RadixTree;
use dynamo_router_protocol::worker::WorkerWithDpRank;
use serde_json::json;

use super::{BLOCK, PREFIX_BLOCKS, hashes, preprocessor, request};
use crate::mm_routing::{
    SglangQwenVideoProcessorContract, VideoProcessorContracts, VideoRoutingInput,
    VideoRoutingProcessor,
};
use crate::{MmRoutingEntry, NvCreateChatCompletionRequest, PreprocessedRequest};

// The engine-side fixture supplies the text and delimiter tokens independently.
// Its last full KV block crosses from those tokens into SGLang's wide media IDs.
fn check_overlap(requests: &[PreprocessedRequest], engine_prefix: Vec<u32>, routing_label: &str) {
    let [original, replay, changed] = requests else {
        unreachable!()
    };
    let media_start = engine_prefix.len() % BLOCK;
    assert!(
        media_start > 0,
        "fixture must mix text and media in one block"
    );
    let media_len = BLOCK - media_start;
    let mut engine_tokens: Vec<u64> = engine_prefix.into_iter().map(u64::from).collect();
    engine_tokens.extend((0..media_len).map(|i| (1_u64 << 50) + (i % 4) as u64));
    let blocks = engine_tokens.len() / BLOCK;
    let mut spans = vec![Vec::new(); blocks];
    spans[blocks - 1].push((media_start, media_len, routing_label));
    let namespace = original
        .routing
        .as_ref()
        .unwrap()
        .cache_namespace
        .as_deref()
        .unwrap();
    let store = json!({
        "type": "BlockStored",
        "block_hashes": (1..=blocks).collect::<Vec<_>>(),
        "parent_block_hash": null,
        "token_ids": engine_tokens,
        "block_size": BLOCK,
        "cache_salt": "sglang-mm-v1:fixture",
        "request_cache_salt": namespace,
        "mm_routing_spans": spans,
    });
    let bytes = rmp_serde::to_vec_named(&(0.0, [store], None::<i32>)).unwrap();
    let raw = decode_event_batch(&bytes).unwrap().events.pop().unwrap();
    let worker = WorkerWithDpRank::new(7, 0);
    let event = ZmqEventNormalizer::new(BLOCK as u32)
        .with_engine_owned_mm_identity(true)
        .with_mm_request_cache_scope(true)
        .normalize(raw, 1, worker)
        .unwrap()
        .into_router_event()
        .unwrap();
    let mut index = RadixTree::new();
    index.apply_event(event).unwrap();
    for (request, expected) in [
        (original, blocks as u32),
        (replay, blocks as u32),
        (changed, 0),
    ] {
        assert!(request.mm_routing_info.is_some());
        assert_eq!(request.token_ids, original.token_ids);
        let scores = index.find_matches(hashes(request), false).scores;
        assert_eq!(scores.get(&worker).copied().unwrap_or(0), expected);
    }
}

#[tokio::test]
async fn image_boundary_matches_the_decoded_store() {
    let (frontend, _model) = preprocessor(true);
    let mut requests = Vec::new();
    for pixel in [1, 1, 2] {
        requests.push(
            frontend
                .preprocess_request(&request(Some(pixel), Some("tenant-a")), None)
                .await
                .unwrap()
                .0,
        );
    }
    let label = requests[0].extra_args.as_ref().unwrap()["mm_hashes"][0]
        .as_str()
        .unwrap();
    let mut engine_prefix = vec![42; BLOCK * PREFIX_BLOCKS];
    engine_prefix.push(154830); // GLM's image-start delimiter.
    check_overlap(&requests, engine_prefix, label);
}

#[tokio::test]
async fn video_boundary_matches_the_decoded_store() {
    const VIDEO: u32 = 151656;
    const START: u32 = 151652;
    let (frontend, model) = preprocessor(true);
    // Start at the decoded-frame boundary so CPU CI needs neither FFmpeg nor
    // NIXL. The Qwen planner still samples frames, resizes, and emits timestamps.
    std::fs::write(
        model.path().join("config.json"),
        json!({
            "model_type": "qwen3_vl", "architectures": ["Qwen3VLForConditionalGeneration"],
            "video_token_id": VIDEO, "vision_start_token_id": START, "vision_end_token_id": 151653,
            "vision_config": {"patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2},
        })
        .to_string(),
    )
    .unwrap();
    std::fs::write(
        model.path().join("video_preprocessor_config.json"),
        json!({
            "video_processor_type": "Qwen3VLVideoProcessor", "patch_size": 16,
            "merge_size": 2, "temporal_patch_size": 2,
            "size": {"shortest_edge": 4096, "longest_edge": 25165824},
        })
        .to_string(),
    )
    .unwrap();
    let contract: SglangQwenVideoProcessorContract = serde_json::from_value(json!({
        "placeholder_target": "bare_video_token", "resize_mode": "legacy_ceil",
        "runless_boundary_hash": "tokens_only",
        "sglang_preprocess": {"image_factor": 28, "video_min_pixels": 100352,
            "video_max_pixels": 602112, "video_total_pixels": 90316800, "frame_factor": 2,
            "fps": 2.0, "min_frames": 4, "max_frames": 768},
    }))
    .unwrap();
    let processor = VideoRoutingProcessor::try_new(
        "Qwen/Qwen3-VL-2B-Instruct",
        "qwen3_vl",
        model.path(),
        frontend.tokenizer.clone(),
        VideoProcessorContracts {
            qwen: Some(contract.try_into().unwrap()),
            nemotron: None,
        },
    )
    .unwrap()
    .unwrap();
    let mut original_tokens = vec![42; BLOCK];
    original_tokens.extend([VIDEO, 43]);
    let mut requests = Vec::new();
    for label in [123_u64, 123, 456] {
        let video = processor
            .build_replacement(&VideoRoutingInput {
                frame_count: 2,
                width: 320,
                height: 240,
                source_fps: 1.0,
                sampled_timestamps: &[0.0, 1.0],
            })
            .unwrap();
        let input: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model", "messages": [{"role": "user", "content": [
                {"type": "video_url", "video_url": {"url": format!("https://example.invalid/{label}.mp4")}}
            ]}], "nvext": {"token_data": original_tokens, "cache_salt": "tenant-a"}, "max_tokens": 1
        })).unwrap();
        let mut prepared = frontend.preprocess_request(&input, None).await.unwrap().0;
        let entries = [MmRoutingEntry::Video {
            mm_hash: label,
            placeholder_token_id: video.placeholder_token_id,
            event_video_token_id: video.event_video_token_id,
            target_tokens: video.target_tokens,
            replacement_tokens: video.replacement_tokens,
        }];
        prepared.mm_routing_info =
            frontend.build_mm_exact_routing_info(&entries, &prepared.token_ids, None);
        crate::sglang_cache_scope::apply(&mut prepared, &entries);
        requests.push(prepared);
    }
    // First two sampled frames (0s and 1s) make one 0.5s temporal patch.
    let mut engine_prefix = vec![42; BLOCK];
    engine_prefix.extend(
        frontend
            .tokenizer
            .encode("<0.5 seconds>")
            .unwrap()
            .token_ids(),
    );
    engine_prefix.push(START);
    check_overlap(&requests, engine_prefix, "000000000000007b");
}
