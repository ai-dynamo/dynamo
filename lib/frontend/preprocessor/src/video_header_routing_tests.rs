// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Header-only video routing at the request level: a video URL that the
//! frontend does not decode gets the routing tokens of its MP4 index when the
//! switch is on, and text-prefix routing in every other case.

use std::sync::Arc;

use dynamo_model_card::checked_file::CheckedFile;
use dynamo_model_card::local_model::runtime_config::VLLM_QWEN_VIDEO_PROCESSOR_CONTRACT_RUNTIME_KEY;
use dynamo_model_card::media_config::{MediaFetcher, VideoDecoder};
use dynamo_model_card::model_card::{ModelDeploymentCard, ModelInfoType};
use dynamo_tokenizers::{
    Encoding,
    traits::{DecodeResult, Tokenizer},
};
use serde_json::json;

use crate::media::{Decoder, EncodedMediaData, MediaFetchClient};
use crate::mm_routing::video_header::{VideoHeader, VideoHeaderProbe};
use crate::mm_routing::{
    SglangQwenVideoProcessorContract, VideoPassthroughInput, VideoProcessorContracts,
    VideoRoutingInput, VideoRoutingProcessor, VllmQwenVideoProcessorContract,
};
use crate::{
    MmRoutingEntry, MultimodalData, NvCreateChatCompletionRequest, OpenAIPreprocessor,
    PreprocessedRequest, VideoHeaderRouting, has_video_media_io_kwargs,
    video_header_routing_frames,
};

const BLOCK: usize = 16;
const VIDEO: u32 = 151656;
const MEDIA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../llm/tests/data/media/");

/// `ftyp`, `moov`, `free`, `mdat`: 8 VP9 frames of 16x16 at 2 fps.
const VP9_FAST_START: &str = "vp9_gop4_faststart_8.mp4";
/// `ftyp`, `moov`, `free`, `mdat`: 40 H.264 frames of 64x48 at 10 fps.
const H264_FAST_START: &str = "h264_faststart_40.mp4";
/// `ftyp`, `free`, `mdat`, `moov`: 10 VP9 frames of 320x240 at 10 fps.
const VP9_INDEX_LAST: &str = "triangle_240p_10.mp4";

fn read_media(name: &str) -> Vec<u8> {
    std::fs::read(format!("{MEDIA}{name}")).unwrap_or_else(|_| panic!("fixture {name}"))
}

fn vllm_contract() -> serde_json::Value {
    json!({"placeholder_target": "bare_video_token", "resize_mode": "round_ties_even"})
}

fn sglang_contract() -> serde_json::Value {
    json!({
        "placeholder_target": "bare_video_token", "resize_mode": "round_ties_even",
        "runless_boundary_hash": "tokens_only",
        "sglang_preprocess": {"image_factor": 28, "video_min_pixels": 100352,
            "video_max_pixels": 602112, "video_total_pixels": 90316800, "frame_factor": 2,
            "fps": 2.0, "min_frames": 4, "max_frames": 768},
    })
}

/// One id for each byte of a text, so that each timestamp label of a video
/// has its own tokens. The mock tokenizer of the model card gives them none.
struct ByteTokenizer;

impl dynamo_tokenizers::traits::Encoder for ByteTokenizer {
    fn encode(&self, input: &str) -> anyhow::Result<Encoding> {
        Ok(Encoding::Sp(
            input.bytes().map(|byte| 1000 + u32::from(byte)).collect(),
        ))
    }

    fn encode_batch(&self, inputs: &[&str]) -> anyhow::Result<Vec<Encoding>> {
        inputs.iter().map(|input| self.encode(input)).collect()
    }
}

impl dynamo_tokenizers::traits::Decoder for ByteTokenizer {
    fn decode(
        &self,
        _token_ids: &[u32],
        _skip_special_tokens: bool,
    ) -> anyhow::Result<DecodeResult> {
        Ok(DecodeResult::Complete(String::new()))
    }
}

impl Tokenizer for ByteTokenizer {}

/// A model card for a Qwen3-VL checkpoint that takes video, on the mock
/// tokenizer. Its vocabulary size admits the real placeholder ids, which the
/// requests pass as `token_data`.
fn qwen_card() -> (ModelDeploymentCard, tempfile::TempDir) {
    let model = tempfile::tempdir().unwrap();
    let write = |name: &str, value: serde_json::Value| {
        std::fs::write(model.path().join(name), value.to_string()).unwrap();
    };
    write(
        "config.json",
        json!({
            "model_type": "qwen3_vl", "architectures": ["Qwen3VLForConditionalGeneration"],
            "image_token_id": 151655, "video_token_id": VIDEO,
            "vision_start_token_id": 151652, "vision_end_token_id": 151653,
            "vision_config": {"patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2},
            "eos_token_id": 151645, "vocab_size": 155_000,
        }),
    );
    write(
        "video_preprocessor_config.json",
        json!({
            "video_processor_type": "Qwen3VLVideoProcessor", "patch_size": 16,
            "merge_size": 2, "temporal_patch_size": 2,
            "size": {"shortest_edge": 4096, "longest_edge": 25165824},
            "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
        }),
    );
    write(
        "preprocessor_config.json",
        json!({
            "size": {"longest_edge": 16777216, "shortest_edge": 65536},
            "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
            "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
            "processor_class": "Qwen3VLProcessor",
            "image_processor_type": "Qwen2VLImageProcessorFast",
        }),
    );
    let mut card = ModelDeploymentCard::load_from_disk(
        "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
        None,
    )
    .unwrap();
    card.model_info = Some(ModelInfoType::HfConfigJson(
        CheckedFile::from_disk(model.path().join("config.json")).unwrap(),
    ));
    card.kv_cache_block_size = BLOCK as u32;
    (card, model)
}

/// A probe that may reach the loopback mock servers.
fn loopback_probe(first_prefix: usize, max_prefix: usize) -> VideoHeaderProbe {
    let client = MediaFetchClient::new(&MediaFetcher {
        allow_direct_ip: true,
        allow_direct_port: true,
        allow_private_ips: true,
        ..Default::default()
    })
    .unwrap();
    VideoHeaderProbe::with_sizes(client, first_prefix, max_prefix)
}

/// A frontend for a worker that decodes video itself and published the Qwen
/// video `contract`. `header_routing` is the state of the switch.
fn new_frontend(
    contract: VideoProcessorContracts,
    header_routing: Option<VideoHeaderRouting>,
) -> (OpenAIPreprocessor, tempfile::TempDir) {
    let (card, model) = qwen_card();
    let mut frontend = Arc::try_unwrap(OpenAIPreprocessor::new(card).unwrap())
        .unwrap_or_else(|_| panic!("test preprocessor unexpectedly shared"));
    assert!(frontend.media_loader.is_none());
    assert!(frontend.video_header_routing.is_none());
    frontend.video_routing_processor = Some(
        VideoRoutingProcessor::try_new(model.path(), Arc::new(ByteTokenizer), contract)
            .unwrap()
            .unwrap(),
    );
    frontend.video_header_routing = header_routing;
    (frontend, model)
}

fn vllm() -> VideoProcessorContracts {
    let contract: VllmQwenVideoProcessorContract = serde_json::from_value(vllm_contract()).unwrap();
    VideoProcessorContracts {
        qwen: Some(contract.try_into().unwrap()),
        nemotron: None,
    }
}

fn sglang() -> VideoProcessorContracts {
    let contract: SglangQwenVideoProcessorContract =
        serde_json::from_value(sglang_contract()).unwrap();
    VideoProcessorContracts {
        qwen: Some(contract.try_into().unwrap()),
        nemotron: None,
    }
}

fn switch_on(loader_num_frames: u64) -> Option<VideoHeaderRouting> {
    Some(VideoHeaderRouting {
        probe: loopback_probe(64 * 1024, 4 * 1024 * 1024),
        loader_num_frames,
    })
}

/// One block of text, the video placeholder, one more token.
fn prompt_tokens() -> Vec<u32> {
    let mut tokens = vec![42; BLOCK];
    tokens.extend([VIDEO, 43]);
    tokens
}

/// A chat request with one video at `url`, and `extra` top-level fields.
fn video_request(url: &str, extra: serde_json::Value) -> NvCreateChatCompletionRequest {
    let mut request = json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": [
            {"type": "video_url", "video_url": {"url": url}}
        ]}],
        "nvext": {"token_data": prompt_tokens()},
        "max_tokens": 1
    });
    request
        .as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    serde_json::from_value(request).unwrap()
}

async fn prepare(
    frontend: &OpenAIPreprocessor,
    request: &NvCreateChatCompletionRequest,
) -> PreprocessedRequest {
    frontend.preprocess_request(request, None).await.unwrap().0
}

/// A server that answers a ranged request for `path` with the first bytes
/// of `body`, as the range asks, exactly `hits` times.
async fn serve(
    server: &mut mockito::ServerGuard,
    path: &'static str,
    body: Vec<u8>,
    hits: usize,
) -> mockito::Mock {
    server
        .mock("GET", path)
        .with_status(206)
        .with_body_from_request(move |request| {
            let range = request.header("range")[0].to_str().unwrap().to_string();
            let end: usize = range.rsplit('-').next().unwrap().parse().unwrap();
            body[..body.len().min(end + 1)].to_vec()
        })
        .expect(hits)
        .create_async()
        .await
}

/// The video hashes the worker gets, as the frontend forwards them.
fn forwarded_video_hashes(prepared: &PreprocessedRequest) -> Vec<String> {
    prepared
        .extra_args
        .as_ref()
        .and_then(|args| args.get("mm_hashes_by_modality"))
        .and_then(|hashes| hashes.get("video"))
        .map(|hashes| serde_json::from_value(hashes.clone()).unwrap())
        .unwrap_or_default()
}

/// The video URLs the worker gets.
fn forwarded_video_urls(prepared: &PreprocessedRequest) -> Vec<String> {
    let videos = &prepared.multi_modal_data.as_ref().unwrap()["video_url"];
    videos
        .iter()
        .map(|video| match video {
            MultimodalData::Url(url) => url.to_string(),
            other => panic!("the worker must get the URL, got {other:?}"),
        })
        .collect()
}

/// The request stays on text-prefix routing, and the worker gets the URL
/// and no hash.
fn assert_text_prefix_routing(prepared: &PreprocessedRequest, url: &str) {
    assert!(prepared.mm_routing_info.is_none());
    assert!(forwarded_video_hashes(prepared).is_empty());
    assert_eq!(forwarded_video_urls(prepared), [url]);
}

/// The routing tokens of an undecoded video are those the decoded path
/// builds for the same file, where both paths give the processor the same
/// frames. They give it other frames in general, and that is not a defect:
/// the frontend's decoder picks frames by time, a vLLM worker's loader by
/// index, and a vLLM processor samples again a video it gets whole. So each
/// case names a frame budget at which the two picks are the same frames.
///
/// The frontend decodes VP8 and VP9 only, so the cases are VP9 files. The
/// identity differs by design (decoded frames against the URL and the
/// index), so the decoded entry takes the identity of the undecoded one.
#[tokio::test]
async fn undecoded_video_routing_tokens_equal_the_decoded_path_tokens() {
    // (file, the worker's contract, the frame budget of the worker's loader,
    // the decoder options of the decoded path, the frames both paths keep)
    let cases = [
        // vLLM, a budget below the frame count: the loader's frames reach
        // the processor as they are. First and last frame.
        (VP9_FAST_START, vllm(), 2, json!({"num_frames": 2}), 2),
        (VP9_INDEX_LAST, vllm(), 2, json!({"num_frames": 2}), 2),
        // Frames 0, 3, 6 and 9 of 10, by index and by time.
        (VP9_INDEX_LAST, vllm(), 4, json!({"num_frames": 4}), 4),
        // SGLang picks from what it gets: every frame, on both paths.
        (VP9_FAST_START, sglang(), 32, json!({}), 8),
        (VP9_INDEX_LAST, sglang(), 32, json!({}), 10),
    ];
    for (name, contract, loader_num_frames, decoder_options, decoded_frames) in cases {
        let bytes = read_media(name);
        let mut server = mockito::Server::new_async().await;
        let video = serve(&mut server, "/video.mp4", bytes.clone(), 1).await;
        let (frontend, _model) = new_frontend(contract, switch_on(loader_num_frames));
        let url = format!("{}/video.mp4", server.url());

        let undecoded = prepare(&frontend, &video_request(&url, json!({}))).await;
        let routing = undecoded
            .mm_routing_info
            .as_ref()
            .unwrap_or_else(|| panic!("{name}: the undecoded video must be routed"));
        video.assert_async().await;
        let hashes = forwarded_video_hashes(&undecoded);
        assert_eq!(hashes.len(), 1, "{name}");

        // The decoded path: the frontend's decoder, then the facts the
        // request path reads from the decoded video's descriptor.
        let decoder: VideoDecoder = serde_json::from_value(decoder_options).unwrap();
        let decoded = decoder.decode(EncodedMediaData::from_bytes(bytes)).unwrap();
        let (frame_count, width, height, source_fps, sampled_timestamps) =
            decoded.video_routing_facts().unwrap();
        assert_eq!(frame_count, decoded_frames, "{name}");
        let replacement = frontend
            .video_routing_processor
            .as_ref()
            .unwrap()
            .build_replacement(&VideoRoutingInput {
                frame_count,
                width,
                height,
                source_fps,
                sampled_timestamps: &sampled_timestamps,
            })
            .unwrap();
        let decoded_routing = frontend
            .build_mm_exact_routing_info(
                &[MmRoutingEntry::Video {
                    mm_hash: u64::from_str_radix(&hashes[0], 16).unwrap(),
                    placeholder_token_id: replacement.placeholder_token_id,
                    event_video_token_id: replacement.event_video_token_id,
                    target_tokens: replacement.target_tokens,
                    replacement_tokens: replacement.replacement_tokens,
                }],
                &undecoded.token_ids,
            )
            .unwrap();

        assert_eq!(
            routing.routing_token_ids, decoded_routing.routing_token_ids,
            "{name}, {loader_num_frames} frames"
        );
        assert_eq!(
            serde_json::to_value(routing).unwrap(),
            serde_json::to_value(&decoded_routing).unwrap(),
            "{name}, {loader_num_frames} frames"
        );
        // The video's tokens are in the routing prompt: it is longer than
        // the request's own.
        assert!(routing.expanded_prompt_len > undecoded.token_ids.len());
    }
}

/// A vLLM worker's loader keeps at most its frame budget, and its processor
/// samples again a video it gets whole, which the decoded path never does.
/// The routing tokens are those of the frames that reach the processor.
#[tokio::test]
async fn an_undecoded_video_is_routed_by_the_frames_a_vllm_worker_keeps() {
    let header = VideoHeader {
        frame_count: 40,
        width: 64,
        height: 48,
        source_fps: 10.0,
    };
    let cases: [(u64, &[u32]); 2] = [
        // The default budget is below the 40 frames: the loader's frames,
        // `np.linspace(0, 39, 32, dtype=int)`.
        (
            32,
            &[
                0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17, 18, 20, 21, 22, 23, 25, 26, 27,
                28, 30, 31, 32, 33, 35, 36, 37, 39,
            ],
        ),
        // A budget that holds the video: the processor's frames, 2 a second
        // of the 4 seconds, `np.linspace(0, 39, 8).round()`.
        (64, &[0, 6, 11, 17, 22, 28, 33, 39]),
    ];
    for (loader_num_frames, frames) in cases {
        let mut server = mockito::Server::new_async().await;
        // H.264: the frontend's decoder refuses it, and the probe reads it.
        let video = serve(&mut server, "/video.mp4", read_media(H264_FAST_START), 1).await;
        let (frontend, _model) = new_frontend(vllm(), switch_on(loader_num_frames));
        let url = format!("{}/video.mp4", server.url());

        let prepared = prepare(&frontend, &video_request(&url, json!({}))).await;

        let sampled_timestamps: Vec<f64> = frames
            .iter()
            .map(|&frame| f64::from(frame) / 10.0)
            .collect();
        let expected = frontend
            .video_routing_processor
            .as_ref()
            .unwrap()
            .build_replacement(&VideoRoutingInput {
                frame_count: frames.len(),
                width: 64,
                height: 48,
                source_fps: 10.0,
                sampled_timestamps: &sampled_timestamps,
            })
            .unwrap();
        let mm_hash = header.identity(&url, loader_num_frames);
        let expected_routing = frontend
            .build_mm_exact_routing_info(
                &[MmRoutingEntry::Video {
                    mm_hash,
                    placeholder_token_id: expected.placeholder_token_id,
                    event_video_token_id: expected.event_video_token_id,
                    target_tokens: expected.target_tokens,
                    replacement_tokens: expected.replacement_tokens,
                }],
                &prepared.token_ids,
            )
            .unwrap();
        assert_eq!(
            serde_json::to_value(prepared.mm_routing_info.as_ref().unwrap()).unwrap(),
            serde_json::to_value(&expected_routing).unwrap(),
            "a budget of {loader_num_frames} frames"
        );
        // The worker takes the frontend's identity for the video, and still
        // fetches and decodes the URL itself.
        assert_eq!(
            forwarded_video_hashes(&prepared),
            [format!("{mm_hash:016x}")]
        );
        assert_eq!(forwarded_video_urls(&prepared), std::slice::from_ref(&url));
        assert_eq!(*prepared.token_ids, prompt_tokens());

        // The second request for the URL takes the header from the cache.
        let again = prepare(&frontend, &video_request(&url, json!({}))).await;
        assert_eq!(
            serde_json::to_value(&again.mm_routing_info).unwrap(),
            serde_json::to_value(&prepared.mm_routing_info).unwrap()
        );
        video.assert_async().await;
    }
}

/// With the switch off, a video request is routed by its text, and the
/// frontend does not fetch the video. With it on, the same request differs
/// in the routing information and in the hash the worker gets, and in
/// nothing else.
#[tokio::test]
async fn the_switch_changes_only_the_routing_information() {
    let mut server = mockito::Server::new_async().await;
    let video = serve(&mut server, "/video.mp4", read_media(H264_FAST_START), 1).await;
    let url = format!("{}/video.mp4", server.url());
    let request = video_request(&url, json!({}));

    let (off, _model) = new_frontend(vllm(), None);
    let without = prepare(&off, &request).await;
    assert_text_prefix_routing(&without, &url);
    // Nothing was fetched yet.
    assert!(!video.matched_async().await);

    let (on, _model) = new_frontend(vllm(), switch_on(32));
    let mut with = prepare(&on, &request).await;
    assert!(with.mm_routing_info.is_some());
    video.assert_async().await;

    with.mm_routing_info = None;
    with.extra_args
        .as_mut()
        .and_then(|args| args.as_object_mut())
        .unwrap()
        .remove("mm_hashes_by_modality");
    assert_eq!(
        serde_json::to_value(&with).unwrap(),
        serde_json::to_value(&without).unwrap()
    );
}

/// What the probe cannot route keeps the request on text-prefix routing:
/// the request still succeeds, and the worker gets the URL and no hash.
#[tokio::test]
async fn requests_the_probe_cannot_route_keep_text_prefix_routing() {
    let mut server = mockito::Server::new_async().await;
    let fast_start = read_media(VP9_FAST_START);
    // Request options that change the frames, a processor override and a
    // client identity: the video is not fetched.
    let unfetched = serve(&mut server, "/unfetched.mp4", fast_start.clone(), 0).await;
    let url = format!("{}/unfetched.mp4", server.url());
    let (frontend, _model) = new_frontend(vllm(), switch_on(32));
    for extra in [
        json!({"media_io_kwargs": {"video": {"num_frames": 4}}}),
        json!({"mm_processor_kwargs": {"fps": 1}}),
    ] {
        let prepared = prepare(&frontend, &video_request(&url, extra)).await;
        assert_text_prefix_routing(&prepared, &url);
    }
    let with_uuid: NvCreateChatCompletionRequest = serde_json::from_value(json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": [
            {"type": "video_url", "video_url": {"url": url}, "uuid": "client-video-1"}
        ]}],
        "nvext": {"token_data": prompt_tokens()},
        "max_tokens": 1
    }))
    .unwrap();
    let prepared = prepare(&frontend, &with_uuid).await;
    assert!(prepared.mm_routing_info.is_none());
    assert!(forwarded_video_hashes(&prepared).is_empty());
    unfetched.assert_async().await;

    // Two videos in a row cannot be told apart in the worker's KV events:
    // neither is fetched.
    let two_videos: NvCreateChatCompletionRequest = serde_json::from_value(json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": [
            {"type": "video_url", "video_url": {"url": url}},
            {"type": "video_url", "video_url": {"url": url}}
        ]}],
        "nvext": {"token_data": [42, VIDEO, VIDEO, 43]},
        "max_tokens": 1
    }))
    .unwrap();
    let prepared = prepare(&frontend, &two_videos).await;
    assert!(prepared.mm_routing_info.is_none());
    assert!(forwarded_video_hashes(&prepared).is_empty());
    unfetched.assert_async().await;

    // Files with no usable index, a failed fetch, and a scheme the frontend
    // does not fetch.
    serve(
        &mut server,
        "/index-last.mp4",
        read_media(VP9_INDEX_LAST),
        1,
    )
    .await;
    serve(
        &mut server,
        "/video.webm",
        read_media("webm_nonzero_start_6.webm"),
        1,
    )
    .await;
    server
        .mock("GET", "/missing.mp4")
        .with_status(404)
        .create_async()
        .await;
    // The media data of the 17557-byte file ends past the 8 KiB limit.
    let small = Some(VideoHeaderRouting {
        probe: loopback_probe(4096, 8192),
        loader_num_frames: 32,
    });
    let (frontend, _model) = new_frontend(vllm(), small);
    for url in [
        format!("{}/index-last.mp4", server.url()),
        format!("{}/video.webm", server.url()),
        format!("{}/missing.mp4", server.url()),
        "s3://bucket/video.mp4".to_string(),
    ] {
        let prepared = prepare(&frontend, &video_request(&url, json!({}))).await;
        assert_text_prefix_routing(&prepared, &url);
    }
}

/// A video URL that the frontend's URL policy refuses fails the request
/// when the switch is on, as an image URL does today. With the switch off
/// the frontend does not look at it.
#[tokio::test]
async fn a_refused_video_url_fails_the_request_when_the_switch_is_on() {
    // The link-local metadata address is refused before any lookup.
    let url = "https://169.254.169.254/latest/meta-data/video.mp4";
    let request = video_request(url, json!({}));
    let default_policy = Some(VideoHeaderRouting {
        probe: VideoHeaderProbe::new(MediaFetchClient::new(&MediaFetcher::default()).unwrap()),
        loader_num_frames: 32,
    });

    let (on, _model) = new_frontend(vllm(), default_policy);
    let Err(error) = on.preprocess_request(&request, None).await else {
        panic!("the policy refuses the URL");
    };
    assert!(crate::media::is_policy_rejection(&error), "{error:#}");

    let (off, _model) = new_frontend(vllm(), None);
    assert_text_prefix_routing(&prepare(&off, &request).await, url);
}

/// Video entries go between the image entries, in the order of the request.
#[tokio::test]
async fn video_entries_keep_the_order_of_the_request() {
    let mut server = mockito::Server::new_async().await;
    serve(&mut server, "/a.mp4", read_media(VP9_FAST_START), 1).await;
    serve(&mut server, "/b.mp4", read_media(H264_FAST_START), 1).await;
    let (frontend, _model) = new_frontend(vllm(), switch_on(32));
    let image = |mm_hash| MmRoutingEntry::Image {
        mm_hash,
        width: 1,
        height: 1,
    };
    // image 1, video a, image 2, image 3, video b
    let mut entries = vec![image(1), image(2), image(3)];
    let videos = [
        (1, format!("{}/a.mp4", server.url())),
        (3, format!("{}/b.mp4", server.url())),
    ];

    let added = frontend
        .undecoded_video_routing_entries(
            frontend.video_header_routing.as_ref().unwrap(),
            frontend.video_routing_processor.as_ref().unwrap(),
            &videos,
            &mut entries,
        )
        .await
        .unwrap();

    assert_eq!(added, 2);
    let kinds: Vec<_> = entries
        .iter()
        .map(|entry| match entry {
            MmRoutingEntry::Image { mm_hash, .. } => format!("image {mm_hash}"),
            MmRoutingEntry::Video { mm_hash, .. } => format!("video {mm_hash:016x}"),
        })
        .collect();
    let identity = |frame_count, width, height, source_fps, url: &str| {
        let header = VideoHeader {
            frame_count,
            width,
            height,
            source_fps,
        };
        format!("video {:016x}", header.identity(url, 32))
    };
    assert_eq!(
        kinds,
        [
            "image 1".to_string(),
            identity(8, 16, 16, 2.0, &videos[0].1),
            "image 2".to_string(),
            "image 3".to_string(),
            identity(40, 64, 48, 10.0, &videos[1].1),
        ]
    );
}

/// The frontend plans the frames of an undecoded Qwen video for both engines.
#[test]
fn a_qwen_processor_routes_undecoded_video_for_both_engines() {
    let (_card, model) = qwen_card();
    for contract in [vllm(), sglang()] {
        let processor =
            VideoRoutingProcessor::try_new(model.path(), Arc::new(ByteTokenizer), contract)
                .unwrap()
                .unwrap();
        assert!(processor.routes_undecoded_video());
        assert!(
            processor
                .build_passthrough_replacement(&VideoPassthroughInput {
                    frame_count: 40,
                    width: 64,
                    height: 48,
                    source_fps: 10.0,
                    loader_num_frames: 32,
                })
                .is_ok()
        );
    }
}

#[test]
fn the_switch_is_off_unless_it_is_set_to_a_true_value() {
    assert_eq!(video_header_routing_frames(None, None), Ok(None));
    assert_eq!(video_header_routing_frames(None, Some("8")), Ok(None));
    for off in ["", "0", "false", "off", "no", "maybe"] {
        assert_eq!(
            video_header_routing_frames(Some(off), Some("8")),
            Ok(None),
            "{off:?}"
        );
    }
    for on in ["1", "true", "TRUE", "on", "yes"] {
        assert_eq!(
            video_header_routing_frames(Some(on), None),
            Ok(Some(32)),
            "{on:?}"
        );
    }
    // The workers' frame budget, which the frontend must share.
    assert_eq!(
        video_header_routing_frames(Some("1"), Some("")),
        Ok(Some(32))
    );
    assert_eq!(
        video_header_routing_frames(Some("1"), Some("8")),
        Ok(Some(8))
    );
    assert_eq!(
        video_header_routing_frames(Some("1"), Some(" 16 ")),
        Ok(Some(16))
    );
    // A budget the frontend cannot plan with keeps routing off.
    for invalid in ["0", "-1", "all", "1.5"] {
        let reason = video_header_routing_frames(Some("1"), Some(invalid)).unwrap_err();
        assert!(reason.contains("DYN_MM_VIDEO_NUM_FRAMES"), "{reason}");
    }
}

#[test]
fn video_loading_options_of_a_request_are_detected() {
    for unset in [
        None,
        Some(json!(null)),
        Some(json!({})),
        Some(json!({"image": {"mode": "RGB"}})),
        Some(json!({"video": null})),
        Some(json!({"video": {}})),
    ] {
        assert!(!has_video_media_io_kwargs(unset.as_ref()), "{unset:?}");
    }
    for set in [
        json!({"video": {"num_frames": 8}}),
        json!({"video": {"fps": 1}}),
        json!({"video": {"video_backend": "opencv"}}),
        json!({"video": 8}),
        json!([]),
        json!("video"),
    ] {
        assert!(has_video_media_io_kwargs(Some(&set)), "{set}");
    }
}

/// A card whose worker published the vLLM Qwen video contract.
fn vllm_qwen_card() -> (ModelDeploymentCard, tempfile::TempDir) {
    let (mut card, model) = qwen_card();
    card.runtime_config
        .set_engine_specific(
            VLLM_QWEN_VIDEO_PROCESSOR_CONTRACT_RUNTIME_KEY,
            vllm_contract(),
        )
        .unwrap();
    (card, model)
}

/// A frontend that is built from a worker's card, as in production, does
/// not route undecoded video unless the switch is set in its environment.
#[test]
fn a_frontend_does_not_route_undecoded_video_by_default() {
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::a_frontend_does_not_route_undecoded_video_by_default"
        ),
        &[],
    ) {
        return;
    }
    let (card, _model) = vllm_qwen_card();
    let frontend = OpenAIPreprocessor::new(card).unwrap();
    assert!(frontend.video_routing_processor.is_some());
    assert!(frontend.video_header_routing.is_none());
}

/// The switch in the environment turns the routing on for a request, with
/// the environment's frame budget and the environment's URL policy.
#[tokio::test]
async fn the_environment_switch_routes_an_undecoded_video() {
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::the_environment_switch_routes_an_undecoded_video"
        ),
        &[
            ("DYN_MM_ROUTING_PROBE_VIDEO_HEADERS", "1"),
            ("DYN_MM_VIDEO_NUM_FRAMES", "2"),
            // The mock server is on loopback.
            ("DYN_MM_ALLOW_INTERNAL", "1"),
        ],
    ) {
        return;
    }
    let mut server = mockito::Server::new_async().await;
    let video = serve(&mut server, "/video.mp4", read_media(VP9_FAST_START), 1).await;
    let url = format!("{}/video.mp4", server.url());
    let (card, _model) = vllm_qwen_card();
    let frontend = OpenAIPreprocessor::new(card).unwrap();
    assert_eq!(
        frontend
            .video_header_routing
            .as_ref()
            .map(|routing| routing.loader_num_frames),
        Some(2)
    );

    let prepared = prepare(&frontend, &video_request(&url, json!({}))).await;

    assert!(prepared.mm_routing_info.is_some());
    let header = VideoHeader {
        frame_count: 8,
        width: 16,
        height: 16,
        source_fps: 2.0,
    };
    assert_eq!(
        forwarded_video_hashes(&prepared),
        [format!("{:016x}", header.identity(&url, 2))]
    );
    video.assert_async().await;
}
