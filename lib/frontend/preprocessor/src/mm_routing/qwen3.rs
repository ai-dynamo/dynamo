// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{path::Path, sync::Arc};

use anyhow::{Context, Result};
use dynamo_multimodal::{models::qwen_vl::SglangQwenVideoPreprocess, registry::processor_sources};
use serde::Deserialize;

use super::{
    KvEventMmIdentity, QwenVideoPlaceholderTarget, QwenVideoProcessorContract, QwenVideoResizeMode,
    QwenVideoRunlessBoundaryHash, SglangQwenVideoPreprocessContract, VideoRoutingInput,
    VideoRoutingReplacement, config::read_json, dmm::DmmQwenVideo,
};
use dynamo_tokenizers::traits::Tokenizer;

pub(super) struct Qwen3VideoRoutingSpec {
    video: DmmQwenVideo,
    /// Present for workers on the legacy resize, which `dynamo-multimodal`
    /// does not implement.
    legacy_sizing: Option<LegacyVideoSizing>,
    placeholder_target: QwenVideoPlaceholderTarget,
    runless_boundary_hash: QwenVideoRunlessBoundaryHash,
    sglang_preprocess: Option<SglangQwenVideoPreprocess>,
    tokenizer: Arc<dyn Tokenizer>,
}

/// The `video_preprocessor_config.json` values that the legacy resize reads.
#[derive(Deserialize)]
struct LegacyVideoSizing {
    patch_size: usize,
    merge_size: usize,
    temporal_patch_size: usize,
    size: LegacyPixelBounds,
}

#[derive(Deserialize)]
struct LegacyPixelBounds {
    shortest_edge: usize,
    longest_edge: usize,
}

struct PreparedVideoInput {
    width: u32,
    height: u32,
    source_fps: f64,
    frame_indices: Vec<u64>,
}

/// SGLang's frame pick and resize, from the worker's contract.
fn sglang_preprocess(
    contract: SglangQwenVideoPreprocessContract,
) -> Result<SglangQwenVideoPreprocess> {
    let preprocess = SglangQwenVideoPreprocess {
        fps: contract.fps,
        min_frames: contract.min_frames as u64,
        max_frames: contract.max_frames as u64,
        frame_factor: contract.frame_factor as u64,
        image_factor: contract.image_factor,
        min_pixels: contract.video_min_pixels,
        max_pixels: contract.video_max_pixels,
        total_pixels: contract.video_total_pixels,
    };
    preprocess
        .validate()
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
        let legacy = processor_contract.resize_mode == QwenVideoResizeMode::LegacyCeil;
        let video = DmmQwenVideo::try_new(model_dir, legacy)?;
        let legacy_sizing = legacy
            .then(|| -> Result<LegacyVideoSizing> {
                let parse = |config: serde_json::Value| {
                    serde_json::from_value::<LegacyVideoSizing>(config)
                        .context("mm-routing: invalid Qwen video processor config")
                };
                // transformers 4 reads this file. dynamo-multimodal builds the grid from the
                // entry transformers 5 reads first, so both must agree on the grid.
                let sizing = parse(read_json(model_dir, "video_preprocessor_config.json")?)?;
                let grid = parse(
                    processor_sources(model_dir)?
                        .video
                        .context("mm-routing: Qwen video processor config is missing")?,
                )?;
                anyhow::ensure!(
                    (sizing.patch_size, sizing.merge_size, sizing.temporal_patch_size)
                        == (grid.patch_size, grid.merge_size, grid.temporal_patch_size),
                    "mm-routing: Qwen video_preprocessor_config.json disagrees with the video processor that dynamo-multimodal resolves"
                );
                Ok(sizing)
            })
            .transpose()?;
        Ok(Self {
            video,
            legacy_sizing,
            placeholder_target: processor_contract.placeholder_target,
            runless_boundary_hash: processor_contract.runless_boundary_hash,
            sglang_preprocess,
            tokenizer,
        })
    }

    pub(super) fn build_replacement(
        &self,
        input: &VideoRoutingInput<'_>,
    ) -> Result<VideoRoutingReplacement> {
        let prepared = self.prepare_input(input)?;
        let (width, height) = match &self.legacy_sizing {
            Some(sizing) => {
                let (height, width) = sizing.resize(
                    prepared.frame_indices.len(),
                    usize::try_from(prepared.height)
                        .context("mm-routing: video height exceeds usize")?,
                    usize::try_from(prepared.width)
                        .context("mm-routing: video width exceeds usize")?,
                )?;
                (
                    u32::try_from(width).context("mm-routing: resized video width exceeds u32")?,
                    u32::try_from(height)
                        .context("mm-routing: resized video height exceeds u32")?,
                )
            }
            None => (prepared.width, prepared.height),
        };
        let replacement_tokens = self.video.expand(
            width,
            height,
            &prepared.frame_indices,
            prepared.source_fps,
            self.tokenizer.as_ref(),
        )?;

        let video_token_id = self.video.video_token_id;
        let target_tokens = match self.placeholder_target {
            QwenVideoPlaceholderTarget::BareVideoToken => vec![video_token_id],
            QwenVideoPlaceholderTarget::VisionWrappedVideoToken => vec![
                self.video.vision_start_token_id,
                video_token_id,
                self.video.vision_end_token_id,
            ],
        };

        Ok(VideoRoutingReplacement {
            placeholder_token_id: video_token_id,
            event_video_token_id: Some(video_token_id),
            target_tokens,
            replacement_tokens,
        })
    }

    fn prepare_input(&self, input: &VideoRoutingInput<'_>) -> Result<PreparedVideoInput> {
        let frame_indices = input.frame_indices()?;
        let Some(preprocess) = &self.sglang_preprocess else {
            return Ok(PreparedVideoInput {
                width: input.width,
                height: input.height,
                source_fps: input.source_fps,
                frame_indices,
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
        let frame_indices = preprocess.frame_indices(input.frame_count as u64, effective_fps)?;
        let (height, width) = preprocess.resize(
            frame_indices.len(),
            input.height as usize,
            input.width as usize,
        )?;
        Ok(PreparedVideoInput {
            width: u32::try_from(width).context("mm-routing: resized video width exceeds u32")?,
            height: u32::try_from(height)
                .context("mm-routing: resized video height exceeds u32")?,
            source_fps: effective_fps,
            frame_indices,
        })
    }
}

impl LegacyVideoSizing {
    /// `Qwen3VLVideoProcessor.smart_resize` before transformers 5: frames
    /// below the factor fail, and the frame count rounds up to the temporal
    /// patch size.
    fn resize(&self, num_frames: usize, height: usize, width: usize) -> Result<(usize, usize)> {
        let factor = self
            .patch_size
            .checked_mul(self.merge_size)
            .context("mm-routing: Qwen resize factor overflow")?;
        anyhow::ensure!(
            height >= factor && width >= factor,
            "mm-routing: Qwen video dimensions {width}x{height} are smaller than resize factor {factor}"
        );
        let aspect_ratio = height.max(width) as f64 / height.min(width) as f64;
        anyhow::ensure!(
            aspect_ratio <= 200.0,
            "mm-routing: Qwen video aspect ratio exceeds 200:1"
        );

        let mut resized_height =
            (height as f64 / factor as f64).round_ties_even() as usize * factor;
        let mut resized_width = (width as f64 / factor as f64).round_ties_even() as usize * factor;
        let resize_frames = num_frames
            .div_ceil(self.temporal_patch_size)
            .checked_mul(self.temporal_patch_size)
            .context("mm-routing: Qwen temporal padding overflow")?;

        let (min_pixels, max_pixels) = (self.size.shortest_edge, self.size.longest_edge);
        let resized_volume = resize_frames as f64 * resized_height as f64 * resized_width as f64;
        let source_volume = num_frames as f64 * height as f64 * width as f64;
        if resized_volume > max_pixels as f64 {
            let beta = (source_volume / max_pixels as f64).sqrt();
            resized_height =
                ((height as f64 / beta / factor as f64).floor() as usize * factor).max(factor);
            resized_width =
                ((width as f64 / beta / factor as f64).floor() as usize * factor).max(factor);
        } else if resized_volume < min_pixels as f64 {
            let beta = (min_pixels as f64 / source_volume).sqrt();
            resized_height = (height as f64 * beta / factor as f64).ceil() as usize * factor;
            resized_width = (width as f64 * beta / factor as f64).ceil() as usize * factor;
        }

        Ok((resized_height, resized_width))
    }
}

#[cfg(test)]
mod tests {
    use dynamo_frontend_protocols::TokenIdType;
    use dynamo_tokenizers::{Encoding, traits::DecodeResult};

    use super::*;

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

    fn contract(
        placeholder_target: QwenVideoPlaceholderTarget,
        resize_mode: QwenVideoResizeMode,
    ) -> QwenVideoProcessorContract {
        QwenVideoProcessorContract {
            placeholder_target,
            resize_mode,
            runless_boundary_hash: QwenVideoRunlessBoundaryHash::MmMetadata,
            sglang_preprocess: None,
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
            contract(
                QwenVideoPlaceholderTarget::VisionWrappedVideoToken,
                QwenVideoResizeMode::LegacyCeil,
            ),
            timestamp_tokenizer(),
        )
    }

    fn production_geometry_spec(resize_mode: QwenVideoResizeMode) -> Qwen3VideoRoutingSpec {
        spec_for(
            PRODUCTION,
            contract(
                QwenVideoPlaceholderTarget::VisionWrappedVideoToken,
                resize_mode,
            ),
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
        let mut spec = production_geometry_spec(QwenVideoResizeMode::LegacyCeil);
        spec.sglang_preprocess = Some(sglang_preprocess(sglang_preprocess_contract()).unwrap());

        for frame_count in [2, 3] {
            let timestamps: Vec<_> = (0..frame_count).map(|index| index as f64 / 30.0).collect();
            let input = VideoRoutingInput {
                frame_count,
                width: 320,
                height: 240,
                source_fps: 30.0,
                sampled_timestamps: &timestamps,
            };

            assert_eq!(spec.prepare_input(&input).unwrap().frame_indices.len(), 2);
        }
    }

    #[test]
    fn sglang_rejects_frames_below_frame_factor() {
        let timestamps = [0.0];
        let input = VideoRoutingInput {
            frame_count: 1,
            width: 320,
            height: 240,
            source_fps: 30.0,
            sampled_timestamps: &timestamps,
        };
        let mut spec = production_geometry_spec(QwenVideoResizeMode::LegacyCeil);
        spec.sglang_preprocess = Some(sglang_preprocess(sglang_preprocess_contract()).unwrap());

        assert!(spec.prepare_input(&input).is_err());
    }

    #[test]
    fn rejects_invalid_sglang_contract_during_spec_creation() {
        let mut invalid = sglang_preprocess_contract();
        invalid.frame_factor = 0;
        let contract = QwenVideoProcessorContract {
            placeholder_target: QwenVideoPlaceholderTarget::BareVideoToken,
            resize_mode: QwenVideoResizeMode::LegacyCeil,
            runless_boundary_hash: QwenVideoRunlessBoundaryHash::TokensOnly,
            sglang_preprocess: Some(invalid),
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
        let timestamps: Vec<_> = (0..32).map(|index| index as f64 * 10.0 / 31.0).collect();
        let input = VideoRoutingInput {
            frame_count: 32,
            width: 320,
            height: 240,
            source_fps: 30.0,
            sampled_timestamps: &timestamps,
        };
        let mut spec = production_geometry_spec(QwenVideoResizeMode::LegacyCeil);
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
        let timestamps: Vec<_> = (0..46)
            .map(|index| index as f64 * 510.0 / 45.0 / 30.0)
            .collect();
        let input = VideoRoutingInput {
            frame_count: 46,
            width: 320,
            height: 240,
            source_fps: 30.0,
            sampled_timestamps: &timestamps,
        };
        let mut spec = production_geometry_spec(QwenVideoResizeMode::LegacyCeil);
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
        let timestamps: Vec<_> = (0..400).map(|index| index as f64 / 2.0).collect();
        let input = VideoRoutingInput {
            frame_count: 400,
            width: 1920,
            height: 1080,
            source_fps: 2.0,
            sampled_timestamps: &timestamps,
        };
        let mut spec = production_geometry_spec(QwenVideoResizeMode::LegacyCeil);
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
        let timestamps = [0.0, 1.0, 2.0, 3.0];
        let input = VideoRoutingInput {
            frame_count: 4,
            width: 32,
            height: 32,
            source_fps: 1.0,
            sampled_timestamps: &timestamps,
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
    fn selects_worker_advertised_video_placeholder_target() {
        let timestamps = [0.0, 1.0];
        let input = VideoRoutingInput {
            frame_count: 2,
            width: 32,
            height: 32,
            source_fps: 1.0,
            sampled_timestamps: &timestamps,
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
    fn timestamp_frame_indices_use_ties_to_even_like_worker() {
        // 1.25 s at 2 fps is frame 2.5, which rounds to frame 2: 1.0 s.
        let timestamps = [1.25, 1.25];
        let input = VideoRoutingInput {
            frame_count: 2,
            width: 32,
            height: 32,
            source_fps: 2.0,
            sampled_timestamps: &timestamps,
        };

        let replacement = spec().build_replacement(&input).unwrap();
        assert_eq!(&replacement.replacement_tokens[..4], &[30, 31, 32, 33]);
    }

    #[test]
    fn rejects_non_monotonic_timestamps() {
        let timestamps = [0.0, 2.0, 1.0, 3.0];
        let input = VideoRoutingInput {
            frame_count: 4,
            width: 32,
            height: 32,
            source_fps: 1.0,
            sampled_timestamps: &timestamps,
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
        ];
        let spec = production_geometry_spec(QwenVideoResizeMode::LegacyCeil);
        for (frame_count, width, height, (t, h, w)) in cases {
            let timestamps = vec![0.0; frame_count];
            let input = VideoRoutingInput {
                frame_count,
                width,
                height,
                source_fps: 24.0,
                sampled_timestamps: &timestamps,
            };
            assert_eq!(
                group_shape(&spec, &input).unwrap(),
                (t, h * w / 4),
                "geometry mismatch for {frame_count} frames at {width}x{height}"
            );
        }

        let timestamps = vec![0.0; 5];
        let odd_frame_input = VideoRoutingInput {
            frame_count: 5,
            width: 3760,
            height: 1120,
            source_fps: 24.0,
            sampled_timestamps: &timestamps,
        };
        assert_eq!(
            group_shape(
                &production_geometry_spec(QwenVideoResizeMode::LegacyCeil),
                &odd_frame_input
            )
            .unwrap(),
            (3, 76 * 256 / 4)
        );
        assert_eq!(
            group_shape(
                &production_geometry_spec(QwenVideoResizeMode::RoundTiesEven),
                &odd_frame_input
            )
            .unwrap(),
            (3, 70 * 236 / 4)
        );
    }

    #[test]
    fn handles_single_frame_by_advertised_resize_contract() {
        let timestamps = [0.0];
        let input = VideoRoutingInput {
            frame_count: 1,
            width: 224,
            height: 224,
            source_fps: 24.0,
            sampled_timestamps: &timestamps,
        };

        assert_eq!(
            group_shape(
                &production_geometry_spec(QwenVideoResizeMode::LegacyCeil),
                &input
            )
            .unwrap(),
            (1, 14 * 14 / 4)
        );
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
                        QwenVideoResizeMode::RoundTiesEven,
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
            contract(
                QwenVideoPlaceholderTarget::BareVideoToken,
                QwenVideoResizeMode::LegacyCeil,
            ),
        )
        .err()
        .expect("a video knob dynamo-multimodal cannot honor must disable exact video routing");
        assert!(error.to_string().contains("no Qwen video processor"));
    }

    #[test]
    fn rejects_legacy_video_config_that_disagrees_with_the_resolved_grid() {
        let dir = tempfile::tempdir().unwrap();
        write_model_dir(
            dir.path(),
            "qwen3_vl",
            QWEN3_VL_IDS,
            PRODUCTION,
            serde_json::json!({}),
        );
        let mut video = read_json(dir.path(), "video_preprocessor_config.json").unwrap();
        let nested = serde_json::json!({ "video_processor": video.clone() });
        std::fs::write(dir.path().join("processor_config.json"), nested.to_string()).unwrap();
        video["temporal_patch_size"] = serde_json::json!(0);
        std::fs::write(
            dir.path().join("video_preprocessor_config.json"),
            video.to_string(),
        )
        .unwrap();

        let error = Qwen3VideoRoutingSpec::from_model_dir(
            dir.path(),
            timestamp_tokenizer(),
            contract(
                QwenVideoPlaceholderTarget::BareVideoToken,
                QwenVideoResizeMode::LegacyCeil,
            ),
        )
        .err()
        .expect("a flat config that disagrees with the resolved grid must fail at startup");
        assert!(error.to_string().contains("disagrees"));
    }
}
