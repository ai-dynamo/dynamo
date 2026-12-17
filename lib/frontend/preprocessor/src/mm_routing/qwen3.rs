// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{path::Path, sync::Arc};

use anyhow::{Context, Result};
use dynamo_multimodal::models::qwen_vl::{QWEN3_VL_FRAMES, QwenVlMedia, VideoPreResize};
use dynamo_multimodal::video::sample::{
    CountRule, FrameRule, Rounding, UniformFrames, plan_frames,
};

use super::{
    ExpandedMedia, KvEventMmIdentity, QwenVideoFrameSampling, QwenVideoPlaceholderTarget,
    QwenVideoProcessorContract, QwenVideoResizeMode, QwenVideoRunlessBoundaryHash,
    SglangQwenVideoPreprocessContract, VideoRoutingInput, VideoRoutingItem, dmm::DmmQwenVideo,
};
use crate::MmRoutingEntry;
use dynamo_frontend_protocols::TokenIdType;
use dynamo_tokenizers::traits::Tokenizer;

pub(super) struct Qwen3VideoRoutingSpec {
    video: DmmQwenVideo,
    placeholder_target: QwenVideoPlaceholderTarget,
    runless_boundary_hash: QwenVideoRunlessBoundaryHash,
    sglang_preprocess: Option<SglangVideoPreprocess>,
    frame_sampling: QwenVideoFrameSampling,
    tokenizer: Arc<dyn Tokenizer>,
}

/// One decoded video as the worker's processor takes it: after SGLang's frame
/// pick and resize, when the worker runs them.
#[derive(Debug, Clone)]
pub(crate) struct QwenVideoItem {
    width: u32,
    height: u32,
    source_fps: f64,
    frame_indices: Vec<u64>,
}

/// SGLang's frame pick and resize, from the worker's contract.
struct SglangVideoPreprocess {
    frames: FrameRule,
    resize: VideoPreResize,
}

fn sglang_preprocess(contract: SglangQwenVideoPreprocessContract) -> Result<SglangVideoPreprocess> {
    let frame_factor = contract.frame_factor as u64;
    let preprocess = SglangVideoPreprocess {
        frames: FrameRule::Uniform(UniformFrames {
            fps: contract.fps,
            min_frames: contract.min_frames as u64,
            max_frames: contract.max_frames as u64,
            num_frames: None,
            count: CountRule::FloorToFactor(frame_factor),
            rounding: Rounding::TruncF64Unique,
        }),
        resize: VideoPreResize {
            factor: contract.image_factor,
            min_pixels: contract.video_min_pixels,
            max_pixels: contract.video_max_pixels,
            total_pixels: contract.video_total_pixels,
            frame_factor,
        },
    };
    preprocess
        .frames
        .validate()
        .and_then(|()| preprocess.resize.validate())
        .context("mm-routing: invalid SGLang Qwen video preprocessing contract")?;
    Ok(preprocess)
}

impl Qwen3VideoRoutingSpec {
    pub(super) fn kv_event_mm_identity(&self) -> KvEventMmIdentity {
        match self.runless_boundary_hash {
            QwenVideoRunlessBoundaryHash::MmMetadata => KvEventMmIdentity::MmMetadata,
            QwenVideoRunlessBoundaryHash::TokensOnly => KvEventMmIdentity::PadValueTokens,
        }
    }

    pub(super) fn from_model_dir(
        model_dir: &Path,
        tokenizer: Arc<dyn Tokenizer>,
        processor_contract: QwenVideoProcessorContract,
    ) -> Result<Self> {
        let sglang_preprocess = processor_contract
            .sglang_preprocess
            .map(sglang_preprocess)
            .transpose()?;
        anyhow::ensure!(
            processor_contract.resize_mode == QwenVideoResizeMode::RoundTiesEven,
            "mm-routing: Qwen video resize mode legacy_ceil (transformers 5.0 to 5.14) is not supported"
        );
        let video = DmmQwenVideo::try_new(model_dir)?;
        Ok(Self {
            video,
            placeholder_target: processor_contract.placeholder_target,
            runless_boundary_hash: processor_contract.runless_boundary_hash,
            sglang_preprocess,
            frame_sampling: processor_contract.frame_sampling,
            tokenizer,
        })
    }

    /// The chat-template tokens that the worker's processor replaces with a
    /// video.
    fn target_tokens(&self) -> Vec<TokenIdType> {
        let video_token_id = self.video.video_token_id;
        match self.placeholder_target {
            QwenVideoPlaceholderTarget::BareVideoToken => vec![video_token_id],
            QwenVideoPlaceholderTarget::VisionWrappedVideoToken => vec![
                self.video.vision_start_token_id,
                video_token_id,
                self.video.vision_end_token_id,
            ],
        }
    }

    /// `token_ids` with the expansion of each of `entries` in place of its
    /// placeholder: `image_token_id` for an image, the worker's target tokens
    /// for a video. Every other id is text, also one that only looks like a
    /// placeholder. Fails if the placeholders do not follow `entries` in
    /// count and order, and if the Qwen processor refuses an entry.
    pub(super) fn expand_prompt(
        &self,
        token_ids: &[TokenIdType],
        entries: &[MmRoutingEntry],
        image_token_id: Option<TokenIdType>,
    ) -> Result<ExpandedMedia> {
        let signed =
            |ids: &[TokenIdType]| -> Vec<i32> { ids.iter().map(|id| id.cast_signed()).collect() };
        let image_target = signed(image_token_id.as_slice());
        let video_target = signed(&self.target_tokens());
        let video_token_id = self.video.video_token_id;
        let (mut targets, mut ids, mut media) = (Vec::new(), Vec::new(), Vec::new());
        for entry in entries {
            match entry {
                MmRoutingEntry::Image { width, height, .. } => {
                    ids.push(image_token_id.context("mm-routing: no image placeholder id")?);
                    targets.push(image_target.as_slice());
                    media.push(QwenVlMedia::Image {
                        width: *width,
                        height: *height,
                    });
                }
                MmRoutingEntry::Video {
                    video: VideoRoutingItem::Qwen(video),
                    ..
                } => {
                    ids.push(video_token_id);
                    targets.push(video_target.as_slice());
                    media.push(QwenVlMedia::Video {
                        width: video.width,
                        height: video.height,
                        frame_indices: &video.frame_indices,
                        fps: video.source_fps,
                    });
                }
                MmRoutingEntry::Video { .. } => {
                    anyhow::bail!("mm-routing: a video replacement is not a Qwen video")
                }
            }
        }
        let tokenizer = self.tokenizer.as_ref();
        let (tokens, spans) = (self.video).expand_prompt(token_ids, &targets, &media, tokenizer)?;
        Ok(ExpandedMedia {
            tokens,
            spans: spans.into_iter().zip(ids).collect(),
            event_video_token_id: Some(video_token_id),
        })
    }

    /// The source frames that the Transformers processor of a vLLM worker
    /// keeps of the `decoded` frames.
    ///
    /// vLLM's video loader lets the processor sample a clip of which it kept
    /// every frame (`do_sample_frames` of `VideoLoader.create_hf_metadata`),
    /// and a worker whose contract says `complete_clips` passes that flag for
    /// a frontend-decoded clip by the same rule. The processor then keeps the
    /// frames of `Qwen3VLVideoProcessor.sample_frames`, which vLLM computes
    /// again from the clip's frame count and rate for the timestamps
    /// (`_get_video_second_idx` in `vllm/model_executor/models/qwen3_vl.py`).
    /// Of any other clip, and for any other worker, the processor takes the
    /// decoded frames as they are.
    fn vllm_processor_frames(
        &self,
        input: &VideoRoutingInput<'_>,
        decoded: &[u64],
    ) -> Result<Vec<u64>> {
        let complete = decoded.len() as u64 == input.total_frames;
        if self.frame_sampling != QwenVideoFrameSampling::CompleteClips || !complete {
            return Ok(decoded.to_vec());
        }
        plan_frames(
            &FrameRule::Uniform(QWEN3_VL_FRAMES),
            input.total_frames,
            input.source_fps,
            None,
        )
        .context("mm-routing: Qwen video processor frame sampling failed")
    }

    pub(super) fn prepare_input(&self, input: &VideoRoutingInput<'_>) -> Result<QwenVideoItem> {
        let frame_indices = input.frame_indices()?;
        let Some(preprocess) = &self.sglang_preprocess else {
            return Ok(QwenVideoItem {
                width: input.width,
                height: input.height,
                source_fps: input.source_fps,
                frame_indices: self.vllm_processor_frames(input, frame_indices)?,
            });
        };

        // SGLang reads the sampled frames as the whole clip, at the rate their
        // source-frame span gives.
        let span_frames = frame_indices[input.frame_count - 1] - frame_indices[0];
        anyhow::ensure!(
            input.frame_count == 1 || span_frames > 0,
            "mm-routing: SGLang Qwen sampled video has no positive frame span"
        );
        let effective_fps = if input.frame_count > 1 {
            (input.frame_count - 1) as f64 * input.source_fps / span_frames as f64
        } else {
            input.source_fps
        };
        let frame_indices = plan_frames(
            &preprocess.frames,
            input.frame_count as u64,
            effective_fps,
            None,
        )?;
        let (height, width) = preprocess.resize.resize(
            frame_indices.len(),
            input.height as usize,
            input.width as usize,
        )?;
        Ok(QwenVideoItem {
            width: u32::try_from(width).context("mm-routing: resized video width exceeds u32")?,
            height: u32::try_from(height)
                .context("mm-routing: resized video height exceeds u32")?,
            source_fps: effective_fps,
            frame_indices,
        })
    }
}

#[cfg(test)]
mod tests {
    use dynamo_frontend_protocols::TokenIdType;
    use dynamo_frontend_protocols::worker::preprocessor::MmRoutingInfo;
    use dynamo_model_card::model_card::ModelDeploymentCard;
    use dynamo_tokenizers::{Encoding, traits::DecodeResult};

    use super::*;
    use crate::OpenAIPreprocessor;
    use crate::mm_routing::dmm::tests::RoutingTestTokenizer;
    use crate::mm_routing::image::ImageRoutingProcessor;
    use crate::mm_routing::{
        VideoProcessorContracts, VideoRoutingProcessor, VideoRoutingReplacement,
    };

    /// Maps each listed text to its ids, and any other text to `[0]`.
    struct LabelTokenizer(Vec<(&'static str, Vec<TokenIdType>)>);

    impl dynamo_tokenizers::traits::Encoder for LabelTokenizer {
        fn encode(&self, input: &str) -> anyhow::Result<Encoding> {
            let ids = self.0.iter().find(|(label, _)| *label == input);
            Ok(Encoding::Sp(
                ids.map_or_else(|| vec![0], |(_, ids)| ids.clone()),
            ))
        }

        fn encode_batch(&self, inputs: &[&str]) -> anyhow::Result<Vec<Encoding>> {
            inputs.iter().map(|input| self.encode(input)).collect()
        }
    }

    impl dynamo_tokenizers::traits::Decoder for LabelTokenizer {
        fn decode(
            &self,
            _token_ids: &[TokenIdType],
            _skip_special_tokens: bool,
        ) -> anyhow::Result<DecodeResult> {
            Ok(DecodeResult::Complete(String::new()))
        }
    }

    impl Tokenizer for LabelTokenizer {}

    impl Qwen3VideoRoutingSpec {
        /// The tokens that replace the placeholder target of one video: the
        /// expansion of a prompt that holds the target alone.
        fn build_replacement(
            &self,
            input: &VideoRoutingInput<'_>,
        ) -> Result<VideoRoutingReplacement> {
            let video = VideoRoutingItem::Qwen(self.prepare_input(input)?);
            let target_tokens = self.target_tokens();
            let entry = MmRoutingEntry::Video { mm_hash: 0, video };
            let expanded = self.expand_prompt(&target_tokens, &[entry], None)?;
            Ok(VideoRoutingReplacement {
                placeholder_token_id: self.video.video_token_id,
                event_video_token_id: expanded.event_video_token_id,
                target_tokens,
                replacement_tokens: expanded.tokens,
            })
        }
    }

    fn timestamp_tokenizer() -> Arc<dyn Tokenizer> {
        Arc::new(LabelTokenizer(vec![
            ("<0.5 seconds>", vec![10, 11, 12, 13]),
            ("<1.0 seconds>", vec![30, 31, 32, 33]),
            ("<2.5 seconds>", vec![20, 21, 22, 23]),
        ]))
    }

    /// Patch size, merge size, and the clip pixel bounds.
    type Geometry = (usize, usize, usize, usize);
    const TINY: Geometry = (8, 1, 1, 4096 * 4);
    /// Qwen/Qwen3-VL-8B-Instruct's `video_preprocessor_config.json`.
    const PRODUCTION: Geometry = (16, 2, 4096, 25_165_824);

    fn write_model_dir(
        dir: &Path,
        model_type: &str,
        [image, video, start, end]: [u32; 4],
        (patch, merge, min_pixels, max_pixels): Geometry,
        video_knobs: serde_json::Value,
    ) {
        let write = |name: &str, value: serde_json::Value| {
            std::fs::write(dir.join(name), value.to_string()).unwrap();
        };
        write(
            "config.json",
            serde_json::json!({
                "model_type": model_type,
                "image_token_id": image,
                "video_token_id": video,
                "vision_start_token_id": start,
                "vision_end_token_id": end,
                "vision_config": {
                    "patch_size": patch,
                    "spatial_merge_size": merge,
                    "temporal_patch_size": 2
                }
            }),
        );
        write(
            "preprocessor_config.json",
            serde_json::json!({
                "size": {"longest_edge": 16777216, "shortest_edge": 65536},
                "patch_size": patch,
                "temporal_patch_size": 2,
                "merge_size": merge,
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
                "processor_class": "Qwen3VLProcessor",
                "image_processor_type": "Qwen2VLImageProcessorFast"
            }),
        );
        let mut video_config = serde_json::json!({
            "video_processor_type": "Qwen3VLVideoProcessor",
            "patch_size": patch,
            "merge_size": merge,
            "temporal_patch_size": 2,
            "size": {"shortest_edge": min_pixels, "longest_edge": max_pixels},
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5]
        });
        video_config
            .as_object_mut()
            .unwrap()
            .extend(video_knobs.as_object().unwrap().clone());
        write("video_preprocessor_config.json", video_config);
    }

    const QWEN3_VL_IDS: [u32; 4] = [151655, 151656, 151652, 151653];

    fn contract(placeholder_target: QwenVideoPlaceholderTarget) -> QwenVideoProcessorContract {
        QwenVideoProcessorContract {
            placeholder_target,
            resize_mode: QwenVideoResizeMode::RoundTiesEven,
            runless_boundary_hash: QwenVideoRunlessBoundaryHash::MmMetadata,
            sglang_preprocess: None,
            frame_sampling: QwenVideoFrameSampling::Never,
        }
    }

    fn spec_for(
        geometry: Geometry,
        processor_contract: QwenVideoProcessorContract,
        tokenizer: Arc<dyn Tokenizer>,
    ) -> Qwen3VideoRoutingSpec {
        let dir = tempfile::tempdir().unwrap();
        write_model_dir(
            dir.path(),
            "qwen3_vl",
            QWEN3_VL_IDS,
            geometry,
            serde_json::json!({}),
        );
        Qwen3VideoRoutingSpec::from_model_dir(dir.path(), tokenizer, processor_contract).unwrap()
    }

    fn spec() -> Qwen3VideoRoutingSpec {
        spec_for(
            TINY,
            contract(QwenVideoPlaceholderTarget::VisionWrappedVideoToken),
            timestamp_tokenizer(),
        )
    }

    fn production_geometry_spec() -> Qwen3VideoRoutingSpec {
        spec_for(
            PRODUCTION,
            contract(QwenVideoPlaceholderTarget::VisionWrappedVideoToken),
            timestamp_tokenizer(),
        )
    }

    /// The temporal groups and the pads in each group of a replacement.
    fn group_shape(
        spec: &Qwen3VideoRoutingSpec,
        input: &VideoRoutingInput<'_>,
    ) -> Result<(usize, usize)> {
        let tokens = spec.build_replacement(input)?.replacement_tokens;
        let groups = tokens.iter().filter(|&&token| token == 151652).count();
        let pads = tokens.iter().filter(|&&token| token == 151656).count();
        Ok((groups, pads / groups))
    }

    fn sglang_preprocess_contract() -> SglangQwenVideoPreprocessContract {
        SglangQwenVideoPreprocessContract {
            image_factor: 28,
            video_min_pixels: 100_352,
            video_max_pixels: 602_112,
            video_total_pixels: 90_316_800,
            frame_factor: 2,
            fps: 2.0,
            min_frames: 4,
            max_frames: 768,
        }
    }

    #[test]
    fn sglang_short_clips_clamp_to_available_frame_factor() {
        let mut spec = production_geometry_spec();
        spec.sglang_preprocess = Some(sglang_preprocess(sglang_preprocess_contract()).unwrap());

        for frame_count in [2, 3] {
            let frame_indices: Vec<u64> = (0..frame_count as u64).collect();
            let input = VideoRoutingInput {
                frame_count,
                width: 320,
                height: 240,
                source_fps: 30.0,
                frame_indices: &frame_indices,
                total_frames: frame_count as u64,
            };

            assert_eq!(spec.prepare_input(&input).unwrap().frame_indices.len(), 2);
        }
    }

    #[test]
    fn sglang_rejects_frames_below_frame_factor() {
        let frame_indices = [0];
        let input = VideoRoutingInput {
            frame_count: 1,
            width: 320,
            height: 240,
            source_fps: 30.0,
            frame_indices: &frame_indices,
            total_frames: 1,
        };
        let mut spec = production_geometry_spec();
        spec.sglang_preprocess = Some(sglang_preprocess(sglang_preprocess_contract()).unwrap());

        assert!(spec.prepare_input(&input).is_err());
    }

    #[test]
    fn rejects_invalid_sglang_contract_during_spec_creation() {
        let mut invalid = sglang_preprocess_contract();
        invalid.frame_factor = 0;
        let contract = QwenVideoProcessorContract {
            placeholder_target: QwenVideoPlaceholderTarget::BareVideoToken,
            resize_mode: QwenVideoResizeMode::RoundTiesEven,
            runless_boundary_hash: QwenVideoRunlessBoundaryHash::TokensOnly,
            sglang_preprocess: Some(invalid),
            frame_sampling: QwenVideoFrameSampling::Never,
        };

        let error = Qwen3VideoRoutingSpec::from_model_dir(
            tempfile::tempdir().unwrap().path(),
            timestamp_tokenizer(),
            contract,
        )
        .err()
        .expect("invalid SGLang contract must disable exact routing at startup");

        assert!(error.to_string().contains("invalid SGLang Qwen"));
    }

    #[test]
    fn reproduces_sglang_frame_sampling_and_pre_resize() {
        // 32 frames spread over the 301 frames of a 10 s clip at 30 fps.
        let frame_indices: Vec<u64> = (0..32)
            .map(|index| (index as f64 * 300.0 / 31.0).round_ties_even() as u64)
            .collect();
        let input = VideoRoutingInput {
            frame_count: 32,
            width: 320,
            height: 240,
            source_fps: 30.0,
            frame_indices: &frame_indices,
            total_frames: 301,
        };
        let mut spec = production_geometry_spec();
        spec.sglang_preprocess = Some(
            sglang_preprocess(SglangQwenVideoPreprocessContract {
                image_factor: 28,
                video_min_pixels: 128 * 28 * 28,
                video_max_pixels: 768 * 28 * 28,
                video_total_pixels: (128000.0 * 28.0 * 28.0 * 0.9) as usize,
                frame_factor: 2,
                fps: 2.0,
                min_frames: 4,
                max_frames: 768,
            })
            .unwrap(),
        );

        let prepared = spec.prepare_input(&input).unwrap();

        assert_eq!(prepared.frame_indices.len(), 20);
        assert_eq!((prepared.width, prepared.height), (392, 280));
        assert!((prepared.source_fps - 3.1).abs() < 1e-9);
        assert_eq!(
            (
                prepared.frame_indices.first(),
                prepared.frame_indices.last()
            ),
            (Some(&0), Some(&31))
        );
        assert_eq!(group_shape(&spec, &input).unwrap(), (10, 18 * 24 / 4));
    }

    #[test]
    fn sglang_frame_sampling_matches_numpy_float_linspace() {
        let frame_indices: Vec<u64> = (0..46)
            .map(|index| (index as f64 * 510.0 / 45.0).round_ties_even() as u64)
            .collect();
        let input = VideoRoutingInput {
            frame_count: 46,
            width: 320,
            height: 240,
            source_fps: 30.0,
            frame_indices: &frame_indices,
            total_frames: 511,
        };
        let mut spec = production_geometry_spec();
        spec.sglang_preprocess = Some(
            sglang_preprocess(SglangQwenVideoPreprocessContract {
                image_factor: 28,
                video_min_pixels: 128 * 28 * 28,
                video_max_pixels: 768 * 28 * 28,
                video_total_pixels: (128000.0 * 28.0 * 28.0 * 0.9) as usize,
                frame_factor: 2,
                fps: 2.0,
                min_frames: 4,
                max_frames: 768,
            })
            .unwrap(),
        );

        let prepared = spec.prepare_input(&input).unwrap();
        assert_eq!(
            prepared.frame_indices,
            [
                0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 19, 20, 21, 23, 24, 25, 27, 28, 29,
                31, 32, 34, 35, 36, 38, 39, 40, 42, 43, 45,
            ]
        );
    }

    #[test]
    fn sglang_long_video_applies_total_pixel_budget() {
        let frame_indices: Vec<u64> = (0..400).collect();
        let input = VideoRoutingInput {
            frame_count: 400,
            width: 1920,
            height: 1080,
            source_fps: 2.0,
            frame_indices: &frame_indices,
            total_frames: 400,
        };
        let mut spec = production_geometry_spec();
        spec.sglang_preprocess = Some(
            sglang_preprocess(SglangQwenVideoPreprocessContract {
                image_factor: 28,
                video_min_pixels: 100_352,
                video_max_pixels: 602_112,
                video_total_pixels: 90_316_800,
                frame_factor: 2,
                fps: 2.0,
                min_frames: 4,
                max_frames: 768,
            })
            .unwrap(),
        );

        let prepared = spec.prepare_input(&input).unwrap();

        assert_eq!(prepared.frame_indices.len(), 400);
        assert_eq!((prepared.height, prepared.width), (504, 896));
    }

    #[test]
    fn builds_timestamped_qwen_replacement_without_preprocessing_pixels() {
        let frame_indices = [0, 1, 2, 3];
        let input = VideoRoutingInput {
            frame_count: 4,
            width: 32,
            height: 32,
            source_fps: 1.0,
            frame_indices: &frame_indices,
            total_frames: 4,
        };

        let replacement = spec().build_replacement(&input).unwrap();

        assert_eq!(replacement.placeholder_token_id, 151656);
        assert_eq!(replacement.target_tokens, [151652, 151656, 151653]);
        assert_eq!(replacement.replacement_tokens.len(), 44);
        assert_eq!(
            &replacement.replacement_tokens[..6],
            &[10, 11, 12, 13, 151652, 151656]
        );
        assert_eq!(replacement.replacement_tokens[20], 151656);
        assert_eq!(replacement.replacement_tokens[21], 151653);
        assert_eq!(
            &replacement.replacement_tokens[22..28],
            &[20, 21, 22, 23, 151652, 151656]
        );
        assert_eq!(replacement.replacement_tokens[42], 151656);
        assert_eq!(replacement.replacement_tokens[43], 151653);
    }

    #[test]
    fn expands_images_and_videos_at_their_placeholders() {
        let [image, video, start, end] = QWEN3_VL_IDS;
        let item = spec()
            .prepare_input(&VideoRoutingInput {
                frame_count: 2,
                width: 32,
                height: 32,
                source_fps: 1.0,
                frame_indices: &[0, 1],
                total_frames: 2,
            })
            .unwrap();
        let entries = [
            MmRoutingEntry::Image {
                mm_hash: 1,
                width: 16,
                height: 16,
            },
            MmRoutingEntry::Video {
                mm_hash: 2,
                video: VideoRoutingItem::Qwen(item),
            },
        ];
        // The last video id has no wrappers, so the worker replaces nothing there.
        let prompt = [7, start, image, end, 8, start, video, end, 9, video];
        let expanded = spec()
            .expand_prompt(&prompt, &entries, Some(image))
            .unwrap();

        // The image is 1024 features inside its wrappers, which stay. The
        // video's wrappers go: one timestamp, then one wrapped run of 16.
        let mut expected = vec![7, start];
        expected.extend([image; 1024]);
        expected.extend([end, 8, 10, 11, 12, 13, start]);
        expected.extend([video; 16]);
        expected.extend([end, 9, video]);
        assert_eq!(expanded.tokens, expected);
        assert_eq!(expanded.spans, [(2..1026, image), (1028..1050, video)]);
        assert_eq!(expanded.event_video_token_id, Some(video));

        // The placeholders must follow the media in count and order.
        for (prompt, entries, image_token_id) in [
            (
                &[7, start, video, end, image][..],
                &entries[..],
                Some(image),
            ),
            (&[7, image], &entries, Some(image)),
            (&[7, image, start, video, end, image], &entries, Some(image)),
            (
                &[7, start, video, end, start, video, end],
                &entries[1..],
                None,
            ),
            // A video id alone is not the wrapped target.
            (&[7, video], &entries[1..], None),
            // An image needs the image placeholder.
            (&[7, image, start, video, end], &entries, None),
        ] {
            assert!(
                spec()
                    .expand_prompt(prompt, entries, image_token_id)
                    .is_err(),
                "{prompt:?}"
            );
        }
        // Without images in the request, an image id is text.
        let expanded = spec()
            .expand_prompt(&[image, start, video, end], &entries[1..], Some(image))
            .unwrap();
        assert_eq!(expanded.tokens[0], image);
        assert_eq!(expanded.spans, [(1..23, video)]);

        // A worker that replaces the video id alone keeps the wrappers of
        // the chat template around the expansion.
        let mut bare = spec();
        bare.placeholder_target = QwenVideoPlaceholderTarget::BareVideoToken;
        let expanded = bare
            .expand_prompt(&[7, start, video, end, 9], &entries[1..], None)
            .unwrap();
        let mut expected = vec![7, start, 10, 11, 12, 13, start];
        expected.extend([video; 16]);
        expected.extend([end, end, 9]);
        assert_eq!(expanded.tokens, expected);
        assert_eq!(expanded.spans, [(2..24, video)]);
    }

    #[test]
    fn selects_worker_advertised_video_placeholder_target() {
        let frame_indices = [0, 1];
        let input = VideoRoutingInput {
            frame_count: 2,
            width: 32,
            height: 32,
            source_fps: 1.0,
            frame_indices: &frame_indices,
            total_frames: 2,
        };

        let mut video_token_spec = spec();
        video_token_spec.placeholder_target = QwenVideoPlaceholderTarget::BareVideoToken;
        assert_eq!(
            video_token_spec
                .build_replacement(&input)
                .unwrap()
                .target_tokens,
            [151656]
        );

        let wrapped_spec = spec();
        assert_eq!(
            wrapped_spec
                .build_replacement(&input)
                .unwrap()
                .target_tokens,
            [151652, 151656, 151653]
        );
    }

    #[test]
    fn frame_time_is_the_frame_index_over_the_source_rate() {
        // Frame 2 at 2 fps is at 1.0 s.
        let frame_indices = [2, 2];
        let input = VideoRoutingInput {
            frame_count: 2,
            width: 32,
            height: 32,
            source_fps: 2.0,
            frame_indices: &frame_indices,
            total_frames: 3,
        };

        let replacement = spec().build_replacement(&input).unwrap();
        assert_eq!(&replacement.replacement_tokens[..4], &[30, 31, 32, 33]);
    }

    #[test]
    fn rejects_decreasing_frame_indices() {
        let frame_indices = [0, 2, 1, 3];
        let input = VideoRoutingInput {
            frame_count: 4,
            width: 32,
            height: 32,
            source_fps: 1.0,
            frame_indices: &frame_indices,
            total_frames: 4,
        };
        assert!(spec().build_replacement(&input).is_err());
    }

    #[test]
    fn video_grid_matches_transformers_golden_cases() {
        let cases = [
            // frames, width, height, expected [T, H, W]
            (4, 426, 240, (2, 16, 26)),
            (30, 1280, 720, (15, 42, 76)),
            (5, 641, 359, (3, 22, 40)),
            (2, 32, 32, (1, 4, 4)),
            (31, 1920, 1080, (16, 42, 74)),
            (32, 1920, 1080, (16, 40, 72)),
            (3, 224, 224, (2, 14, 14)),
            (5, 3760, 1120, (3, 70, 236)),
        ];
        let spec = production_geometry_spec();
        for (frame_count, width, height, (t, h, w)) in cases {
            let frame_indices = vec![0; frame_count];
            let input = VideoRoutingInput {
                frame_count,
                width,
                height,
                source_fps: 24.0,
                frame_indices: &frame_indices,
                total_frames: frame_count as u64,
            };
            assert_eq!(
                group_shape(&spec, &input).unwrap(),
                (t, h * w / 4),
                "geometry mismatch for {frame_count} frames at {width}x{height}"
            );
        }
    }

    /// Encodes a timestamp label as the tokenizer of Qwen/Qwen3-VL-2B-Instruct
    /// does: `<`, a token for each digit, `.`, ` seconds` and `>`.
    struct Qwen3LabelTokenizer;

    impl dynamo_tokenizers::traits::Encoder for Qwen3LabelTokenizer {
        fn encode(&self, input: &str) -> anyhow::Result<Encoding> {
            let seconds = input
                .strip_prefix('<')
                .and_then(|label| label.strip_suffix(" seconds>"))
                .with_context(|| format!("{input:?} is not a timestamp label"))?;
            let mut ids = vec![27];
            for symbol in seconds.chars() {
                ids.push(match symbol.to_digit(10) {
                    Some(digit) => 15 + digit,
                    None if symbol == '.' => 13,
                    None => anyhow::bail!("{input:?} is not a timestamp label"),
                });
            }
            ids.extend([6486, 29]);
            Ok(Encoding::Sp(ids))
        }

        fn encode_batch(&self, inputs: &[&str]) -> anyhow::Result<Vec<Encoding>> {
            inputs.iter().map(|input| self.encode(input)).collect()
        }
    }

    impl dynamo_tokenizers::traits::Decoder for Qwen3LabelTokenizer {
        fn decode(
            &self,
            _token_ids: &[TokenIdType],
            _skip_special_tokens: bool,
        ) -> anyhow::Result<DecodeResult> {
            Ok(DecodeResult::Complete(String::new()))
        }
    }

    impl Tokenizer for Qwen3LabelTokenizer {}

    /// A clip that the frontend decoded for a vLLM worker, and the prompt that
    /// vLLM's processor built for it.
    struct RecordedClip {
        /// The source frame of each frame that the frontend sent.
        sent: Vec<u64>,
        /// The frame count, rate, width and height of the clip.
        total: u64,
        fps: f64,
        width: u32,
        height: u32,
        /// The source frames that the processor kept of a worker that lets it
        /// sample a clip of which the frontend kept every frame.
        keeps: Vec<u64>,
        /// The seconds in the label of each temporal group of that prompt, the
        /// pads of each group, and the tokens of the video in all.
        seconds: &'static [&'static str],
        pads: usize,
        tokens: usize,
        /// The tokens of the video for a worker that passes the frames as
        /// they are.
        tokens_as_sent: usize,
    }

    /// Recorded on CPU with vLLM 0.35.0 and transformers 5.25.1: the prompt of
    /// `Qwen3VLMultiModalProcessor.apply` for Qwen/Qwen3-VL-2B-Instruct
    /// (revision `89644892e4d8`), given the frames that the frontend decodes
    /// for a vLLM worker and the metadata that the worker builds from the
    /// frontend's (`VideoLoader._normalize_frontend_metadata`). With
    /// `do_sample_frames` as vLLM's own loader sets it, the prompt and the
    /// pixels equal those of vLLM's default video loader on the same file,
    /// for every clip here. `tokens_as_sent` is the prompt for
    /// `do_sample_frames: False`.
    fn recorded_vllm_clips() -> Vec<RecordedClip> {
        fn clip(
            sent: Vec<u64>,
            (total, fps): (u64, f64),
            (width, height): (u32, u32),
            keeps: Option<Vec<u64>>,
            seconds: &'static [&'static str],
            (pads, tokens, tokens_as_sent): (usize, usize, usize),
        ) -> RecordedClip {
            RecordedClip {
                keeps: keeps.unwrap_or_else(|| sent.clone()),
                sent,
                total,
                fps,
                width,
                height,
                seconds,
                pads,
                tokens,
                tokens_as_sent,
            }
        }
        let all = |frames: u64| (0..frames).collect::<Vec<u64>>();
        let small = (320, 240);
        vec![
            // 8 frames at 2 fps, 16x16: 2 frames per second are all 8.
            clip(
                all(8),
                (8, 2.0),
                (16, 16),
                None,
                &["0.2", "1.2", "2.2", "3.2"],
                (1, 36, 36),
            ),
            // The 6 frames of an MP4 whose container counts 7, because its edit
            // list cuts one. vLLM's loader counts 7 too, so the processor takes
            // the 6 as they are.
            clip(
                all(6),
                (7, 10.0),
                (32, 32),
                None,
                &["0.1", "0.2", "0.5"],
                (1, 27, 27),
            ),
            // 10 frames at 30 fps.
            clip(
                all(10),
                (10, 30.0),
                small,
                Some(vec![0, 3, 6, 9]),
                &["0.1", "0.2"],
                (80, 176, 440),
            ),
            // 10 frames at 1 fps: 2 frames per second are all 10.
            clip(
                all(10),
                (10, 1.0),
                small,
                None,
                &["0.5", "2.5", "4.5", "6.5", "8.5"],
                (80, 440, 440),
            ),
            // 10 frames at 10 fps.
            clip(
                all(10),
                (10, 10.0),
                small,
                Some(vec![0, 3, 6, 9]),
                &["0.1", "0.8"],
                (80, 176, 440),
            ),
            clip(
                all(12),
                (12, 30.0),
                small,
                Some(vec![0, 4, 7, 11]),
                &["0.1", "0.3"],
                (80, 176, 528),
            ),
            clip(
                all(20),
                (20, 30.0),
                small,
                Some(vec![0, 6, 13, 19]),
                &["0.1", "0.5"],
                (80, 176, 880),
            ),
            clip(
                all(30),
                (30, 30.0),
                (1280, 720),
                Some(vec![0, 10, 19, 29]),
                &["0.2", "0.8"],
                (880, 1776, 12090),
            ),
            // 32 frames, the most that the frontend keeps by default.
            clip(
                all(32),
                (32, 30.0),
                small,
                Some(vec![0, 10, 21, 31]),
                &["0.2", "0.9"],
                (80, 176, 1408),
            ),
            // 33 frames: the frontend keeps 32, so the processor takes them.
            clip(
                (0..=30).chain([32]).collect(),
                (33, 30.0),
                small,
                None,
                &[
                    "0.0", "0.1", "0.1", "0.2", "0.3", "0.3", "0.4", "0.5", "0.6", "0.6", "0.7",
                    "0.8", "0.8", "0.9", "0.9", "1.0",
                ],
                (80, 1408, 1408),
            ),
            // 100 frames: the frontend keeps 32.
            clip(
                vec![
                    0, 3, 6, 9, 12, 15, 19, 22, 25, 28, 31, 35, 38, 41, 44, 47, 51, 54, 57, 60, 63,
                    67, 70, 73, 76, 79, 83, 86, 89, 92, 95, 99,
                ],
                (100, 30.0),
                small,
                None,
                &[
                    "0.1", "0.2", "0.5", "0.7", "0.9", "1.1", "1.3", "1.5", "1.8", "1.9", "2.2",
                    "2.4", "2.6", "2.8", "3.0", "3.2",
                ],
                (80, 1408, 1408),
            ),
            // 100 frames, and the request asks for 8 (`num_frames`).
            clip(
                vec![0, 14, 28, 42, 56, 70, 84, 99],
                (100, 30.0),
                small,
                None,
                &["0.2", "1.2", "2.1", "3.0"],
                (80, 352, 352),
            ),
            // 100 frames, and the request asks for all of them (`num_frames` 0).
            clip(
                all(100),
                (100, 30.0),
                small,
                Some(vec![0, 20, 40, 59, 79, 99]),
                &["0.3", "1.6", "3.0"],
                (80, 264, 4400),
            ),
            // The same for 90 frames at 29.97 fps, 45 frames, and 300 frames.
            clip(
                all(90),
                (90, 29.97002997002997),
                small,
                Some(vec![0, 18, 36, 53, 71, 89]),
                &["0.3", "1.5", "2.7"],
                (80, 264, 3960),
            ),
            clip(
                all(45),
                (45, 30.0),
                small,
                Some(vec![0, 15, 29, 44]),
                &["0.2", "1.2"],
                (80, 176, 2024),
            ),
            clip(
                all(300),
                (300, 30.0),
                small,
                Some(vec![
                    0, 16, 31, 47, 63, 79, 94, 110, 126, 142, 157, 173, 189, 205, 220, 236, 252,
                    268, 283, 299,
                ]),
                &[
                    "0.3", "1.3", "2.4", "3.4", "4.5", "5.5", "6.6", "7.6", "8.7", "9.7",
                ],
                (80, 880, 13200),
            ),
            // 10 frames at 1 fps, 3840x2160.
            clip(
                all(10),
                (10, 1.0),
                (3840, 2160),
                None,
                &["0.5", "2.5", "4.5", "6.5", "8.5"],
                (2442, 12250, 12250),
            ),
        ]
    }

    /// For a vLLM worker that says it lets the processor sample a complete
    /// clip, the replacement is the prompt that vLLM's processor builds. For a
    /// worker that does not say so, it is the prompt of the frames as they
    /// were sent, as before.
    #[test]
    fn replacement_is_the_prompt_of_the_vllm_processor_for_recorded_clips() {
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(Qwen3LabelTokenizer);
        let ids = |text: &str| tokenizer.encode(text).unwrap().token_ids().to_vec();
        // The ids that the checkpoint's tokenizer gives these labels.
        assert_eq!(ids("<0.2 seconds>"), [27, 15, 13, 17, 6486, 29]);
        assert_eq!(ids("<10.5 seconds>"), [27, 16, 15, 13, 20, 6486, 29]);

        let spec = |frame_sampling| {
            spec_for(
                PRODUCTION,
                QwenVideoProcessorContract {
                    frame_sampling,
                    ..contract(QwenVideoPlaceholderTarget::VisionWrappedVideoToken)
                },
                tokenizer.clone(),
            )
        };
        let samples = spec(QwenVideoFrameSampling::CompleteClips);
        let as_sent = spec(QwenVideoFrameSampling::Never);
        for clip in recorded_vllm_clips() {
            let input = VideoRoutingInput {
                frame_count: clip.sent.len(),
                width: clip.width,
                height: clip.height,
                source_fps: clip.fps,
                frame_indices: &clip.sent,
                total_frames: clip.total,
            };
            let name = format!(
                "{} of {} frames at {} fps, {}x{}",
                clip.sent.len(),
                clip.total,
                clip.fps,
                clip.width,
                clip.height
            );

            let kept = samples.prepare_input(&input).unwrap().frame_indices;
            assert_eq!(kept, clip.keeps, "{name}");
            let mut prompt = Vec::new();
            for seconds in clip.seconds {
                prompt.extend(ids(&format!("<{seconds} seconds>")));
                prompt.push(151652);
                prompt.extend(std::iter::repeat_n(151656, clip.pads));
                prompt.push(151653);
            }
            assert_eq!(prompt.len(), clip.tokens, "{name}");
            let replacement = samples.build_replacement(&input).unwrap();
            assert_eq!(replacement.replacement_tokens, prompt, "{name}");

            let kept = as_sent.prepare_input(&input).unwrap().frame_indices;
            assert_eq!(kept, clip.sent, "{name}");
            let replacement = as_sent.build_replacement(&input).unwrap();
            assert_eq!(
                replacement.replacement_tokens.len(),
                clip.tokens_as_sent,
                "{name}"
            );
        }
    }

    /// The processor samples only a clip of which the frontend kept every
    /// frame. The first frames of a longer clip are not such a clip, though
    /// their indices start at 0 and have no gap.
    #[test]
    fn a_clip_that_the_frontend_sampled_is_not_sampled_again() {
        let mut spec = production_geometry_spec();
        spec.frame_sampling = QwenVideoFrameSampling::CompleteClips;
        let input = |frame_indices, total_frames| VideoRoutingInput {
            frame_count: 8,
            width: 320,
            height: 240,
            source_fps: 30.0,
            frame_indices,
            total_frames,
        };
        let frames: Vec<u64> = (0..8).collect();
        let kept_by = |spec: &Qwen3VideoRoutingSpec, input: &VideoRoutingInput<'_>| {
            spec.prepare_input(input).unwrap().frame_indices
        };
        // All 8 frames of the clip: 2 frames per second are fewer than the 4
        // that the processor keeps at least.
        assert_eq!(kept_by(&spec, &input(&frames, 8)), [0, 2, 5, 7]);
        // The first 8 frames of 9, as a lenient decode gives them for a clip
        // whose last frame is damaged, or whose container counts a frame that
        // the video does not have.
        assert_eq!(kept_by(&spec, &input(&frames, 9)), frames);

        // An SGLang worker samples by its own contract, whatever this field
        // holds.
        spec.sglang_preprocess = Some(sglang_preprocess(sglang_preprocess_contract()).unwrap());
        let sglang = kept_by(&spec, &input(&frames, 8));
        spec.frame_sampling = QwenVideoFrameSampling::Never;
        assert_eq!(kept_by(&spec, &input(&frames, 8)), sglang);
    }

    #[test]
    fn worker_contract_selects_every_qwen_video_type_dmm_resolves() {
        for model_type in ["qwen3_vl", "qwen4_exp", "qwen4_moe"] {
            let dir = tempfile::tempdir().unwrap();
            write_model_dir(
                dir.path(),
                model_type,
                QWEN3_VL_IDS,
                TINY,
                serde_json::json!({}),
            );
            let processor = crate::mm_routing::VideoRoutingProcessor::try_new(
                dir.path(),
                timestamp_tokenizer(),
                crate::mm_routing::VideoProcessorContracts {
                    qwen: Some(contract(
                        QwenVideoPlaceholderTarget::VisionWrappedVideoToken,
                    )),
                    nemotron: None,
                },
            )
            .unwrap();
            assert!(processor.is_some(), "{model_type}");
        }
    }

    #[test]
    fn video_knobs_dmm_cannot_honor_disable_exact_video_routing() {
        let dir = tempfile::tempdir().unwrap();
        write_model_dir(
            dir.path(),
            "qwen3_vl",
            QWEN3_VL_IDS,
            PRODUCTION,
            serde_json::json!({"cap_pixels_per_frame": true, "max_video_tokens": 768}),
        );
        let error = Qwen3VideoRoutingSpec::from_model_dir(
            dir.path(),
            timestamp_tokenizer(),
            contract(QwenVideoPlaceholderTarget::BareVideoToken),
        )
        .err()
        .expect("a video knob dynamo-multimodal cannot honor must disable exact video routing");
        assert!(error.to_string().contains("no Qwen video processor"));
    }

    #[test]
    fn refuses_legacy_ceil_resize_mode() {
        let error = Qwen3VideoRoutingSpec::from_model_dir(
            tempfile::tempdir().unwrap().path(),
            timestamp_tokenizer(),
            QwenVideoProcessorContract {
                resize_mode: QwenVideoResizeMode::LegacyCeil,
                ..contract(QwenVideoPlaceholderTarget::BareVideoToken)
            },
        )
        .err()
        .expect("a legacy_ceil worker must disable exact video routing");
        assert_eq!(
            error.to_string(),
            "mm-routing: Qwen video resize mode legacy_ceil (transformers 5.0 to 5.14) is not supported"
        );
    }

    /// Qwen3.5's image, video, vision start and vision end ids.
    const QWEN3_5_IDS: [u32; 4] = [248056, 248057, 248053, 248054];

    /// One media item of a pinned request.
    #[derive(Clone, Copy, Debug)]
    enum Media {
        /// Width and height.
        Image(u32, u32),
        /// Sampled frames, width, height, source fps, and the source frames
        /// from one sampled frame to the next.
        Video(usize, u32, u32, f64, u64),
    }

    /// One piece of a pinned prompt.
    #[derive(Clone, Copy, Debug)]
    enum Piece {
        /// This many text tokens.
        Text(usize),
        /// One token with this id.
        Token(TokenIdType),
        /// The image id alone.
        Image,
        /// The image id inside the vision wrappers, as the chat template writes it.
        WrappedImage,
        /// The video id alone.
        Video,
        /// The video id inside the vision wrappers, as the chat template writes it.
        WrappedVideo,
    }

    fn pinned_prompt([image, video, start, end]: [u32; 4], pieces: &[Piece]) -> Vec<TokenIdType> {
        let mut prompt = Vec::new();
        for piece in pieces {
            match *piece {
                Piece::Text(count) => {
                    for _ in 0..count {
                        prompt.push(2000 + prompt.len() as TokenIdType);
                    }
                }
                Piece::Token(id) => prompt.push(id),
                Piece::Image => prompt.push(image),
                Piece::WrappedImage => prompt.extend([start, image, end]),
                Piece::Video => prompt.push(video),
                Piece::WrappedVideo => prompt.extend([start, video, end]),
            }
        }
        prompt
    }

    /// The routing entries of `media`, as the request path builds them with
    /// `processor`. A video that the processor refuses when it is decoded
    /// leaves the request without exact routing.
    fn pinned_entries(
        processor: &VideoRoutingProcessor,
        media: &[Media],
    ) -> Option<Vec<MmRoutingEntry>> {
        let entry = |(item, media): (usize, &Media)| {
            let mm_hash = 0x1234_5678_9abc_def0 + 0x1111 * item as u64;
            Some(match *media {
                Media::Image(width, height) => MmRoutingEntry::Image {
                    mm_hash,
                    width,
                    height,
                },
                Media::Video(frame_count, width, height, source_fps, stride) => {
                    let frame_indices: Vec<_> = (0..frame_count as u64)
                        .map(|frame| frame * stride)
                        .collect();
                    let input = VideoRoutingInput {
                        frame_count,
                        width,
                        height,
                        source_fps,
                        frame_indices: &frame_indices,
                        total_frames: frame_indices.last().map_or(1, |last| last + 1),
                    };
                    let video = processor.video_item(&input).ok()?;
                    MmRoutingEntry::Video { mm_hash, video }
                }
            })
        };
        media.iter().enumerate().map(entry).collect()
    }

    /// One request in full: an image and a video, each inside the vision
    /// wrappers, for a vLLM worker that replaces the wrapped video id.
    #[test]
    fn qwen_image_and_video_routing_tokens_in_full() {
        use dynamo_kv_hashing::multimodal::pad_value_for_mm_hash;

        let [image, video, start, end] = QWEN3_VL_IDS;
        let dir = tempfile::tempdir().unwrap();
        write_model_dir(
            dir.path(),
            "qwen3_vl",
            QWEN3_VL_IDS,
            TINY,
            serde_json::json!({}),
        );
        let processor = VideoRoutingProcessor::try_new(
            dir.path(),
            timestamp_tokenizer(),
            VideoProcessorContracts {
                qwen: Some(contract(
                    QwenVideoPlaceholderTarget::VisionWrappedVideoToken,
                )),
                nemotron: None,
            },
        )
        .unwrap()
        .unwrap();
        let mdc = ModelDeploymentCard::load_from_disk(
            "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
            None,
        )
        .unwrap();
        let mut preprocessor = OpenAIPreprocessor::new(mdc).unwrap();
        let preprocessor = Arc::get_mut(&mut preprocessor).unwrap();
        preprocessor.image_token_counter =
            Some(ImageRoutingProcessor::try_new("qwen3_vl", dir.path()).unwrap());
        preprocessor.routing_image_token_id = Some(image);
        preprocessor.kv_cache_block_size = 16;

        let (image_hash, video_hash) = (41, 42);
        let video_input = VideoRoutingInput {
            frame_count: 2,
            width: 32,
            height: 32,
            source_fps: 1.0,
            frame_indices: &[0, 1],
            total_frames: 2,
        };
        let entries = [
            MmRoutingEntry::Image {
                mm_hash: image_hash,
                width: 16,
                height: 16,
            },
            MmRoutingEntry::Video {
                mm_hash: video_hash,
                video: processor.video_item(&video_input).unwrap(),
            },
        ];
        preprocessor.video_routing_processor = Some(processor);
        let prompt = [7, start, image, end, 8, start, video, end, 9];
        let info = preprocessor
            .build_mm_exact_routing_info(&entries, &prompt)
            .unwrap();

        // The image is 1024 features inside its wrappers, which stay. The
        // video's wrappers go: one timestamp, then one wrapped run of 16.
        // Each feature position holds the pad value of the item's hash.
        let mut tokens = vec![7, start];
        tokens.extend([pad_value_for_mm_hash(image_hash); 1024]);
        tokens.extend([end, 8, 10, 11, 12, 13, start]);
        tokens.extend([pad_value_for_mm_hash(video_hash); 16]);
        tokens.extend([end, 9]);
        assert_eq!(info.expanded_prompt_len, tokens.len());
        tokens.resize(tokens.len().div_ceil(16) * 16, 0);
        assert_eq!(info.routing_token_ids, tokens);
        // Each block holds a run of its item's features, so none needs MM
        // metadata.
        assert!(info.block_mm_infos.iter().all(Option::is_none));
    }

    /// One number for all that a router reads of `info`: the prompt length,
    /// the routing tokens, and the blocks that carry MM metadata.
    fn info_digest(info: &MmRoutingInfo) -> u64 {
        let mut bytes = (info.expanded_prompt_len as u64).to_le_bytes().to_vec();
        bytes.extend(
            info.routing_token_ids
                .iter()
                .flat_map(|id| id.to_le_bytes()),
        );
        for (block, extra) in info.block_mm_infos.iter().enumerate() {
            let Some(extra) = extra else { continue };
            bytes.extend((block as u64).to_le_bytes());
            for object in &extra.mm_objects {
                bytes.extend(object.mm_hash.to_le_bytes());
                bytes.extend((object.offsets.len() as u64).to_le_bytes());
            }
        }
        xxhash_rust::xxh3::xxh3_64(&bytes)
    }

    /// The exact routing of one request, with the preprocessor's video
    /// processor: its prompt length and digest.
    fn pinned_routing(
        preprocessor: &OpenAIPreprocessor,
        media: &[Media],
        prompt: &[TokenIdType],
    ) -> Option<(usize, u64)> {
        let processor = preprocessor.video_routing_processor.as_ref()?;
        let entries = pinned_entries(processor, media)?;
        let info = preprocessor.build_mm_exact_routing_info(&entries, prompt)?;
        Some((info.expanded_prompt_len, info_digest(&info)))
    }

    /// One number for the routing of many requests, and how many were routed.
    fn results_digest(results: &[Option<(usize, u64)>]) -> (usize, u64) {
        let mut bytes = Vec::new();
        for result in results {
            let (routed, len, digest) = result.map_or((0, 0, 0), |(len, digest)| (1, len, digest));
            bytes.extend(
                [routed as u64, len as u64, digest]
                    .map(u64::to_le_bytes)
                    .concat(),
            );
        }
        (
            results.iter().flatten().count(),
            xxhash_rust::xxh3::xxh3_64(&bytes),
        )
    }

    /// SplitMix64.
    fn next_random(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = *state;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    fn pick<T: Copy>(state: &mut u64, choices: &[T]) -> T {
        choices[(next_random(state) % choices.len() as u64) as usize]
    }

    /// A request of one to three media items. One choice in each list is a
    /// size or a frame count that the processor refuses. Now and then the
    /// prompt holds a token that only looks like a placeholder or like a part
    /// of one, or loses a piece.
    fn sweep_request(state: &mut u64, ids: [u32; 4]) -> (Vec<Media>, Vec<TokenIdType>) {
        const IMAGES: [(u32, u32); 8] = [
            (1920, 1080),
            (448, 448),
            (13, 15),
            (640, 480),
            (333, 447),
            (1024, 768),
            (16, 2048),
            (1, 255),
        ];
        const FRAMES: [usize; 8] = [2, 3, 4, 5, 8, 16, 31, 1];
        const FRAME_SIZES: [(u32, u32); 8] = [
            (320, 240),
            (426, 240),
            (641, 359),
            (224, 224),
            (1280, 720),
            (32, 32),
            (3760, 1120),
            (16, 4000),
        ];
        let mut media = Vec::new();
        let mut pieces = vec![Piece::Text(pick(state, &[0, 1, 7, 20]))];
        for _ in 0..pick(state, &[1, 2, 2, 3, 3]) {
            let wrapped = !next_random(state).is_multiple_of(8);
            if next_random(state) % 5 < 3 {
                let (width, height) = pick(state, &IMAGES);
                media.push(Media::Image(width, height));
                pieces.push(if wrapped {
                    Piece::WrappedImage
                } else {
                    Piece::Image
                });
            } else {
                let (width, height) = pick(state, &FRAME_SIZES);
                media.push(Media::Video(
                    pick(state, &FRAMES),
                    width,
                    height,
                    pick(state, &[1.0, 24.0, 29.97, 30.0]),
                    pick(state, &[1, 2, 15]),
                ));
                pieces.push(if wrapped {
                    Piece::WrappedVideo
                } else {
                    Piece::Video
                });
            }
            // No text leaves two placeholders adjacent.
            pieces.push(Piece::Text(pick(state, &[0, 0, 1, 5, 40])));
        }
        let position = next_random(state) as usize % pieces.len();
        match next_random(state) % 16 {
            0 => pieces.insert(position, Piece::Image),
            1 => pieces.insert(position, Piece::Video),
            2 => pieces.insert(position, Piece::Token(ids[2])),
            3 => pieces.insert(position, Piece::Token(ids[3])),
            4 => pieces.insert(position, Piece::Token(u32::MAX)),
            5 => {
                pieces.remove(position);
            }
            _ => {}
        }
        (media, pinned_prompt(ids, &pieces))
    }

    /// A request, its prompt, and one digit for each worker contract: how many
    /// of its four runs get exact routing. The contracts are vLLM with the
    /// video id alone as the target, vLLM with the wrapped target, and SGLang
    /// with each. The runs are two block sizes, each with and without a BOS id.
    type PinnedCase = (
        &'static str,
        &'static [Media],
        &'static [Piece],
        &'static str,
    );

    const PINNED_CASES: &[PinnedCase] = {
        use Media::{Image as I, Video as V};
        use Piece::{Image, Text, Token, Video, WrappedImage, WrappedVideo};
        &[
            (
                "one video, 2 frames",
                &[V(2, 320, 240, 30.0, 15)],
                &[Text(3), WrappedVideo, Text(2)],
                "4444",
            ),
            (
                "one video, 4 frames",
                &[V(4, 426, 240, 24.0, 12)],
                &[Text(3), WrappedVideo, Text(2)],
                "4444",
            ),
            (
                "one video, 5 frames",
                &[V(5, 641, 359, 29.97, 15)],
                &[Text(20), WrappedVideo, Text(2)],
                "4444",
            ),
            (
                "one video, 8 frames, alone in the prompt",
                &[V(8, 1280, 720, 30.0, 30)],
                &[WrappedVideo],
                "4444",
            ),
            (
                "one video, 31 frames",
                &[V(31, 1920, 1080, 30.0, 1)],
                &[Text(3), WrappedVideo, Text(40)],
                "4444",
            ),
            (
                "one video, its id without the wrappers",
                &[V(3, 224, 224, 1.0, 1)],
                &[Text(3), Video, Text(2)],
                "4040",
            ),
            (
                "image, video",
                &[I(1920, 1080), V(4, 426, 240, 24.0, 12)],
                &[Text(2), WrappedImage, Text(5), WrappedVideo, Text(1)],
                "4444",
            ),
            (
                "video, image",
                &[V(5, 641, 359, 29.97, 15), I(448, 448)],
                &[Text(2), WrappedVideo, Text(5), WrappedImage, Text(1)],
                "4444",
            ),
            (
                "image, video, image",
                &[I(448, 448), V(8, 1280, 720, 30.0, 30), I(13, 15)],
                &[
                    Text(2),
                    WrappedImage,
                    Text(5),
                    WrappedVideo,
                    Text(9),
                    WrappedImage,
                    Text(1),
                ],
                "4444",
            ),
            (
                "video, image, video",
                &[
                    V(2, 320, 240, 30.0, 15),
                    I(1920, 1080),
                    V(3, 224, 224, 1.0, 1),
                ],
                &[
                    Text(2),
                    WrappedVideo,
                    Text(5),
                    WrappedImage,
                    Text(9),
                    WrappedVideo,
                    Text(1),
                ],
                "4444",
            ),
            (
                "image, image, video",
                &[I(448, 448), I(1920, 1080), V(4, 426, 240, 24.0, 12)],
                &[
                    Text(2),
                    WrappedImage,
                    Text(5),
                    WrappedImage,
                    Text(9),
                    WrappedVideo,
                    Text(1),
                ],
                "4444",
            ),
            (
                "adjacent: image id, wrapped video",
                &[I(448, 448), V(4, 426, 240, 24.0, 12)],
                &[Text(1), Image, WrappedVideo, Text(1)],
                "4444",
            ),
            (
                "adjacent: image id, video id",
                &[I(448, 448), V(4, 426, 240, 24.0, 12)],
                &[Text(1), Image, Video, Text(1)],
                "4040",
            ),
            (
                "adjacent: wrapped video, image id",
                &[V(4, 426, 240, 24.0, 12), I(448, 448)],
                &[Text(1), WrappedVideo, Image, Text(1)],
                "4444",
            ),
            (
                "adjacent: video id, image id",
                &[V(4, 426, 240, 24.0, 12), I(448, 448)],
                &[Text(1), Video, Image, Text(1)],
                "4040",
            ),
            (
                "adjacent: two image ids, then a video",
                &[I(448, 448), I(13, 15), V(2, 320, 240, 30.0, 15)],
                &[Text(1), Image, Image, Text(2), WrappedVideo],
                "4444",
            ),
            (
                "adjacent: image id, wrapped video, image id",
                &[I(13, 15), V(2, 320, 240, 30.0, 15), I(448, 448)],
                &[Image, WrappedVideo, Image],
                "4444",
            ),
            (
                "adjacent: image id, video id, image id",
                &[I(13, 15), V(2, 320, 240, 30.0, 15), I(448, 448)],
                &[Image, Video, Image],
                "4040",
            ),
            (
                "two videos with text between them",
                &[V(2, 320, 240, 30.0, 15), V(4, 426, 240, 24.0, 12)],
                &[WrappedVideo, Text(3), WrappedVideo],
                "0000",
            ),
            (
                "placeholders in another order than the media",
                &[I(448, 448), V(2, 320, 240, 30.0, 15)],
                &[WrappedVideo, Text(2), WrappedImage],
                "0000",
            ),
            (
                "no video placeholder",
                &[I(448, 448), V(2, 320, 240, 30.0, 15)],
                &[WrappedImage, Text(2)],
                "0000",
            ),
            (
                "no image placeholder",
                &[I(448, 448), V(2, 320, 240, 30.0, 15)],
                &[Text(2), WrappedVideo],
                "0000",
            ),
            (
                "one video placeholder too many",
                &[V(2, 320, 240, 30.0, 15)],
                &[WrappedVideo, Text(2), WrappedVideo],
                "0000",
            ),
            (
                "one image placeholder too many",
                &[I(448, 448), V(2, 320, 240, 30.0, 15)],
                &[WrappedImage, WrappedImage, WrappedVideo],
                "0000",
            ),
            (
                "an image id in a request without images",
                &[V(2, 320, 240, 30.0, 15)],
                &[Text(1), Image, Text(1), WrappedVideo],
                "2222",
            ),
            (
                "a video id without the wrappers beside the video",
                &[V(2, 320, 240, 30.0, 15)],
                &[Text(1), Video, Text(1), WrappedVideo],
                "0000",
            ),
            (
                "an image id a few blocks before the video, in a request without images",
                &[V(2, 320, 240, 30.0, 15)],
                &[Image, Text(70), WrappedVideo],
                "4444",
            ),
            (
                "a video id without the wrappers a few blocks before the video",
                &[V(2, 320, 240, 30.0, 15)],
                &[Video, Text(70), WrappedVideo],
                "0404",
            ),
            (
                "the largest token id in the text",
                &[I(448, 448), V(2, 320, 240, 30.0, 15)],
                &[Token(u32::MAX), WrappedImage, WrappedVideo],
                "4444",
            ),
            (
                "a video too thin to resize",
                &[V(2, 16, 4000, 30.0, 15)],
                &[WrappedVideo],
                "0000",
            ),
            (
                "an image too thin to resize, and a video",
                &[I(1, 255), V(2, 320, 240, 30.0, 15)],
                &[WrappedImage, WrappedVideo],
                "0000",
            ),
            (
                "a video of one frame",
                &[V(1, 320, 240, 30.0, 15)],
                &[WrappedVideo],
                "0000",
            ),
        ]
    };

    /// For the named cases and for the sweep: how many requests were routed,
    /// and the digest of all the results.
    type Pinned = ((usize, u64), (usize, u64));

    /// Indexed by the family's ids (Qwen3-VL's, then Qwen3.5's) and by the
    /// worker contract, in the order of a `PinnedCase`.
    const PINNED: [[Pinned; 4]; 2] = [
        [
            ((82, 0xcb0e144748c0f3c8), (849, 0xb7e95a43d3cb9a34)),
            ((70, 0xa9626dca378b82d5), (801, 0x958f3c1c73794d5b)),
            ((82, 0x1f364ecef3188eed), (849, 0x6503d0f68bb87aad)),
            ((70, 0xf3a1357c34dc0887), (801, 0x9fb20c7ab79b8f89)),
        ],
        [
            ((82, 0xfa01157a3beda632), (849, 0xa8559af2c8d80ea3)),
            ((70, 0x5271110d37038c25), (801, 0xa199f6cf3577ea7c)),
            ((82, 0xde11f3fbb767a292), (849, 0xfe94ccb10c7f60cb)),
            ((70, 0x6eea49523ed8fca9), (801, 0x9d33c99048efe670)),
        ],
    ];

    const SWEEP_REQUESTS: usize = 2000;

    /// Pins the exact routing of Qwen requests that hold a video: video-only
    /// and mixed with images, for each Qwen model type that
    /// `dynamo-multimodal` gives a video processor, and for each worker
    /// contract. Every request runs with and without a BOS id and with two
    /// block sizes. The values were recorded from the writer that this crate
    /// had before `dynamo-multimodal` laid out the request's prompt: it wrote
    /// the layout of each item over the placeholders that it found itself. A
    /// change here changes routing.
    #[test]
    fn qwen_video_routing_is_pinned_for_each_family_and_worker_contract() {
        let sglang = |placeholder_target| QwenVideoProcessorContract {
            placeholder_target,
            resize_mode: QwenVideoResizeMode::RoundTiesEven,
            runless_boundary_hash: QwenVideoRunlessBoundaryHash::TokensOnly,
            sglang_preprocess: Some(sglang_preprocess_contract()),
            frame_sampling: QwenVideoFrameSampling::Never,
        };
        let contracts = [
            contract(QwenVideoPlaceholderTarget::BareVideoToken),
            contract(QwenVideoPlaceholderTarget::VisionWrappedVideoToken),
            sglang(QwenVideoPlaceholderTarget::BareVideoToken),
            sglang(QwenVideoPlaceholderTarget::VisionWrappedVideoToken),
        ];
        let mdc = ModelDeploymentCard::load_from_disk(
            "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
            None,
        )
        .unwrap();
        let mut preprocessor = OpenAIPreprocessor::new(mdc).unwrap();
        let preprocessor = Arc::get_mut(&mut preprocessor).unwrap();
        let mut failures = Vec::new();
        for (model_type, ids, ids_group) in [
            ("qwen3_vl", QWEN3_VL_IDS, 0),
            ("qwen3_vl_moe", QWEN3_VL_IDS, 0),
            ("qwen3_5", QWEN3_5_IDS, 1),
            ("qwen3_5_moe", QWEN3_5_IDS, 1),
            ("qwen4_exp", QWEN3_VL_IDS, 0),
            ("qwen4_moe", QWEN3_VL_IDS, 0),
        ] {
            let dir = tempfile::tempdir().unwrap();
            write_model_dir(
                dir.path(),
                model_type,
                ids,
                PRODUCTION,
                serde_json::json!({}),
            );
            preprocessor.image_token_counter =
                Some(ImageRoutingProcessor::try_new(model_type, dir.path()).unwrap());
            preprocessor.routing_image_token_id = Some(ids[0]);
            // For each named case, one digit for each contract.
            let mut routed = vec![String::new(); PINNED_CASES.len()];
            for (index, contract) in contracts.iter().enumerate() {
                preprocessor.video_routing_processor = VideoRoutingProcessor::try_new(
                    dir.path(),
                    Arc::new(RoutingTestTokenizer),
                    VideoProcessorContracts {
                        qwen: Some(*contract),
                        nemotron: None,
                    },
                )
                .unwrap();

                let mut named = Vec::new();
                for ((_, media, pieces, _), routed) in PINNED_CASES.iter().zip(&mut routed) {
                    let prompt = pinned_prompt(ids, pieces);
                    let start = named.len();
                    for block_size in [16, 64] {
                        for prepend_bos in [None, Some(1)] {
                            preprocessor.kv_cache_block_size = block_size;
                            preprocessor.routing_prepend_bos = prepend_bos;
                            named.push(pinned_routing(preprocessor, media, &prompt));
                        }
                    }
                    routed.push_str(&named[start..].iter().flatten().count().to_string());
                }

                let mut state = 3712;
                let mut sweep = Vec::new();
                for _ in 0..SWEEP_REQUESTS {
                    let (media, prompt) = sweep_request(&mut state, ids);
                    preprocessor.kv_cache_block_size = pick(&mut state, &[1, 8, 16, 32, 64]);
                    preprocessor.routing_prepend_bos = pick(&mut state, &[None, Some(1)]);
                    // One request in eight runs without an image placeholder,
                    // as when the model's image routing is off.
                    preprocessor.routing_image_token_id =
                        Some(ids[0]).filter(|_| !next_random(&mut state).is_multiple_of(8));
                    sweep.push(pinned_routing(preprocessor, &media, &prompt));
                }
                preprocessor.routing_image_token_id = Some(ids[0]);

                let pinned = (results_digest(&named), results_digest(&sweep));
                if pinned != PINNED[ids_group][index] {
                    failures.push(format!("{model_type}, contract {index}: {pinned:#x?}"));
                }
            }
            for ((name, _, _, expected), routed) in PINNED_CASES.iter().zip(&routed) {
                if routed != expected {
                    failures.push(format!("{model_type}, {name}: routed {routed}"));
                }
            }
        }
        assert!(
            failures.is_empty(),
            "routing differs from the pinned values:\n{}",
            failures.join("\n")
        );
    }
}
