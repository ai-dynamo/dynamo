// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SGLang caches multimodal requests under the caller's salt and shares prefixes
//! across media sets. These tests pin the request-side hashes to that behavior
//! and to the KV-event normalizer's canonical blocks.

use std::sync::Arc;

use base64::Engine;
use dynamo_kv_events::zmq_wire::{ZmqEventNormalizer, decode_event_batch};
use dynamo_kv_hashing::LocalBlockHash;
use dynamo_kv_hashing::routing::{BlockHashOptions, compute_block_hash_for_seq};
use dynamo_kv_indexer::host::RadixTree;
use dynamo_model_card::checked_file::CheckedFile;
use dynamo_model_card::model_card::{ModelDeploymentCard, ModelInfoType};
use dynamo_router_protocol::worker::WorkerWithDpRank;
use serde_json::json;

use crate::mm_routing::{
    SglangQwenVideoProcessorContract, VideoProcessorContracts, VideoRoutingInput,
    VideoRoutingProcessor,
};
use crate::{
    MmRoutingEntry, NvCreateChatCompletionRequest, OpenAIPreprocessor, PreprocessedRequest,
};

const BLOCK: usize = 16;
const PREFIX_BLOCKS: usize = 64;
const SALT: &str = "tenant-a";

fn preprocessor() -> (Arc<OpenAIPreprocessor>, tempfile::TempDir) {
    let model = tempfile::tempdir().unwrap();
    let config_path = model.path().join("config.json");
    let mut config: serde_json::Value = serde_json::from_str(include_str!(
        "../../llm/tests/data/glm5-next-routing/config.json"
    ))
    .unwrap();
    std::fs::write(
        model.path().join("processor_config.json"),
        include_str!("../../llm/tests/data/glm5-next-routing/processor_config.json"),
    )
    .unwrap();
    // The mock tokenizer lacks GLM's special tokens; model vocabulary
    // metadata admits the real placeholders supplied through token_data.
    config["vocab_size"] = 155_000.into();
    std::fs::write(&config_path, config.to_string()).unwrap();
    let mut card = ModelDeploymentCard::load_from_disk(
        "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
        None,
    )
    .unwrap();
    card.model_info = Some(ModelInfoType::HfConfigJson(
        CheckedFile::from_disk(config_path).unwrap(),
    ));
    card.kv_cache_block_size = BLOCK as u32;
    (OpenAIPreprocessor::new(card).unwrap(), model)
}

/// Long text, then one GLM image per pixel value, each `size` pixels square.
fn request(pixels: &[u8], size: u32, salt: Option<&str>) -> NvCreateChatCompletionRequest {
    let mut content = vec![json!({"type": "text", "text": "shared prefix ".repeat(PREFIX_BLOCKS)})];
    let mut tokens = vec![42; BLOCK * PREFIX_BLOCKS];
    for &pixel in pixels {
        let mut png = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(
            size,
            size,
            image::Rgb([pixel, 0, 0]),
        ))
        .write_to(&mut png, image::ImageFormat::Png)
        .unwrap();
        let url = format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(png.into_inner())
        );
        content.push(json!({"type": "image_url", "image_url": {"url": url}}));
        tokens.extend([154830, 154854, 154831]);
    }
    tokens.push(43);
    serde_json::from_value(json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": content}],
        "nvext": {"token_data": tokens, "cache_salt": salt},
        "max_tokens": 1
    }))
    .unwrap()
}

async fn prepare(
    frontend: &OpenAIPreprocessor,
    pixels: &[u8],
    size: u32,
    salt: Option<&str>,
) -> PreprocessedRequest {
    let prepared = frontend
        .preprocess_request(&request(pixels, size, salt), None)
        .await
        .unwrap()
        .0;
    assert_eq!(prepared.mm_routing_info.is_some(), !pixels.is_empty());
    assert_eq!(
        prepared
            .routing
            .as_ref()
            .and_then(|routing| routing.cache_namespace.as_deref()),
        salt,
        "media must not replace the caller's namespace"
    );
    prepared
}

fn hashes(request: &PreprocessedRequest) -> Vec<LocalBlockHash> {
    let (tokens, block_mm_infos) = request.block_mm_routing_info();
    compute_block_hash_for_seq(
        tokens,
        BLOCK as u32,
        BlockHashOptions {
            block_mm_infos,
            cache_namespace: request
                .routing
                .as_ref()
                .and_then(|routing| routing.cache_namespace.as_deref()),
            ..Default::default()
        },
    )
}

/// Full blocks before the first routing token where two requests differ.
fn common_blocks(a: &PreprocessedRequest, b: &PreprocessedRequest) -> usize {
    let (a, _) = a.block_mm_routing_info();
    let (b, _) = b.block_mm_routing_info();
    a.iter().zip(b).take_while(|(a, b)| a == b).count() / BLOCK
}

fn assert_shares_exactly(a: &PreprocessedRequest, b: &PreprocessedRequest, blocks: usize) {
    let (a, b) = (hashes(a), hashes(b));
    assert_eq!(a[..blocks], b[..blocks]);
    assert_ne!(a[blocks], b[blocks]);
}

#[tokio::test]
async fn caller_namespace_shares_text_and_earlier_media_across_media_sets() {
    let (frontend, _model) = preprocessor();
    // An unsalted request must stay unsalted, as SGLang caches it.
    for salt in [None, Some(SALT)] {
        // 448 px images fill 256 routing tokens, so each spans whole blocks.
        let text = prepare(&frontend, &[], 448, salt).await;
        let ta = prepare(&frontend, &[1], 448, salt).await;
        let tb = prepare(&frontend, &[2], 448, salt).await;
        let tad = prepare(&frontend, &[1, 3], 448, salt).await;

        // [T][A] and [T][B] share exactly the text blocks.
        assert_eq!(common_blocks(&ta, &tb), PREFIX_BLOCKS);
        assert_shares_exactly(&ta, &tb, PREFIX_BLOCKS);
        assert_eq!(hashes(&text), hashes(&ta)[..PREFIX_BLOCKS]);

        // [T][A][D] extends [T][A] through A's blocks.
        let shared = common_blocks(&ta, &tad);
        assert!(shared >= PREFIX_BLOCKS + 256 / BLOCK, "{shared}");
        assert_shares_exactly(&ta, &tad, shared);

        // Another caller namespace shares nothing.
        let other = prepare(&frontend, &[1], 448, Some("tenant-b")).await;
        assert!(hashes(&ta).iter().zip(hashes(&other)).all(|(a, b)| *a != b));
    }
}

// The engine fixture supplies the text and delimiter tokens independently. Its
// last full KV block crosses from those tokens into SGLang's wide media IDs.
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
    // SGLang caches under the caller's salt and omits an equal request_cache_salt.
    let store = json!({
        "type": "BlockStored",
        "block_hashes": (1..=blocks).collect::<Vec<_>>(),
        "parent_block_hash": null,
        "token_ids": engine_tokens,
        "block_size": BLOCK,
        "cache_salt": SALT,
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
    // Other media still match the text blocks before the mixed block.
    for (request, expected) in [
        (original, blocks as u32),
        (replay, blocks as u32),
        (changed, blocks as u32 - 1),
    ] {
        assert!(request.mm_routing_info.is_some());
        assert_eq!(request.token_ids, original.token_ids);
        let scores = index.find_matches(hashes(request), false).scores;
        assert_eq!(scores.get(&worker).copied().unwrap_or(0), expected);
    }
}

#[tokio::test]
async fn image_boundary_matches_the_decoded_store() {
    let (frontend, _model) = preprocessor();
    let mut requests = Vec::new();
    for pixel in [1, 1, 2] {
        requests.push(prepare(&frontend, &[pixel], 1, Some(SALT)).await);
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
    let (mut frontend, model) = preprocessor();
    // Start at the decoded-frame boundary so CPU CI needs neither the video
    // decoder nor NIXL. The Qwen planner still samples frames, resizes, and emits timestamps.
    std::fs::write(
        model.path().join("config.json"),
        json!({
            "model_type": "qwen3_vl", "architectures": ["Qwen3VLForConditionalGeneration"],
            "image_token_id": 151655, "video_token_id": VIDEO, "vision_start_token_id": START, "vision_end_token_id": 151653,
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
            "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
        })
        .to_string(),
    )
    .unwrap();
    // dmm reads processor_config.json first, and the GLM one would select the GLM planner.
    std::fs::remove_file(model.path().join("processor_config.json")).unwrap();
    std::fs::write(
        model.path().join("preprocessor_config.json"),
        json!({
            "size": {"longest_edge": 16777216, "shortest_edge": 65536},
            "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
            "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
            "processor_class": "Qwen3VLProcessor",
            "image_processor_type": "Qwen2VLImageProcessorFast",
        })
        .to_string(),
    )
    .unwrap();
    let contract: SglangQwenVideoProcessorContract = serde_json::from_value(json!({
        "placeholder_target": "bare_video_token", "resize_mode": "round_ties_even",
        "runless_boundary_hash": "tokens_only",
        "sglang_preprocess": {"image_factor": 28, "video_min_pixels": 100352,
            "video_max_pixels": 602112, "video_total_pixels": 90316800, "frame_factor": 2,
            "fps": 2.0, "min_frames": 4, "max_frames": 768},
    }))
    .unwrap();
    let processor = VideoRoutingProcessor::try_new(
        model.path(),
        frontend.tokenizer.clone(),
        VideoProcessorContracts {
            qwen: Some(contract.try_into().unwrap()),
            nemotron: None,
        },
    )
    .unwrap()
    .unwrap();
    // The builder takes the KV-event identity of the preprocessor's video
    // processor, which the request path sets with frontend video decoding.
    Arc::get_mut(&mut frontend).unwrap().video_routing_processor = Some(processor);
    let processor = frontend.video_routing_processor.as_ref().unwrap();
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
                frame_indices: &[0, 1],
            })
            .unwrap();
        let input: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model", "messages": [{"role": "user", "content": [
                {"type": "video_url", "video_url": {"url": format!("https://example.invalid/{label}.mp4")}}
            ]}], "nvext": {"token_data": original_tokens, "cache_salt": SALT}, "max_tokens": 1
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
            frontend.build_mm_exact_routing_info(&entries, &prepared.token_ids);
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
