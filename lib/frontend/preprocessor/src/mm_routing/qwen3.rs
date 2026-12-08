// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{borrow::Cow, path::Path, sync::Arc};

use anyhow::{Context, Result};
use dynamo_multimodal::registry::processor_sources;
use serde::Deserialize;

use super::{
    KvEventMmIdentity, QwenVideoPlaceholderTarget, QwenVideoProcessorContract, QwenVideoResizeMode,
    QwenVideoRunlessBoundaryHash, SglangQwenVideoPreprocessContract, VideoRoutingInput,
    VideoRoutingReplacement, config::read_json, dmm::DmmQwenVideo,
};
use dynamo_tokenizers::traits::Tokenizer;

const SUPPORTED_MODEL_TYPES: &[&str] = &["qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe"];

pub(super) fn supports_model_type(model_type: &str) -> bool {
    SUPPORTED_MODEL_TYPES.contains(&model_type)
}

pub(super) struct Qwen3VideoRoutingSpec {
    video: DmmQwenVideo,
    /// Present for workers on the legacy resize, which `dynamo-multimodal`
    /// does not implement.
    legacy_sizing: Option<LegacyVideoSizing>,
    placeholder_target: QwenVideoPlaceholderTarget,
    runless_boundary_hash: QwenVideoRunlessBoundaryHash,
    sglang_preprocess: Option<SglangQwenVideoPreprocessContract>,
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

struct PreparedVideoInput<'a> {
    frame_count: usize,
    width: u32,
    height: u32,
    source_fps: f64,
    sampled_timestamps: Cow<'a, [f64]>,
}

impl SglangQwenVideoPreprocessContract {
    fn validate(&self) -> Result<()> {
        anyhow::ensure!(
            self.image_factor > 0
                && self.video_min_pixels > 0
                && self.video_max_pixels >= self.video_min_pixels
                && self.video_total_pixels > 0
                && self.frame_factor > 0
                && self.min_frames > 0
                && self.max_frames >= self.min_frames
                && self.fps.is_finite()
                && self.fps > 0.0,
            "mm-routing: invalid SGLang Qwen video preprocessing contract"
        );
        Ok(())
    }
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
        if let Some(contract) = processor_contract.sglang_preprocess {
            contract.validate()?;
        }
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
            sglang_preprocess: processor_contract.sglang_preprocess,
            tokenizer,
        })
    }

    pub(super) fn build_replacement(
        &self,
        input: &VideoRoutingInput<'_>,
    ) -> Result<VideoRoutingReplacement> {
        self.validate_input(input)?;
        let prepared = self.prepare_input(input)?;
        let (width, height) = match &self.legacy_sizing {
            Some(sizing) => {
                let (height, width) = sizing.resize(
                    prepared.frame_count,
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
        let frame_indices = prepared
            .sampled_timestamps
            .iter()
            .map(|timestamp| {
                let frame_index = (timestamp * prepared.source_fps).round_ties_even();
                anyhow::ensure!(
                    frame_index.is_finite() && frame_index <= u64::MAX as f64,
                    "mm-routing: Qwen sampled frame index is out of range"
                );
                Ok(frame_index as u64)
            })
            .collect::<Result<Vec<_>>>()?;
        let replacement_tokens = self.video.expand(
            width,
            height,
            &frame_indices,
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

    fn prepare_input<'a>(&self, input: &VideoRoutingInput<'a>) -> Result<PreparedVideoInput<'a>> {
        let Some(contract) = self.sglang_preprocess else {
            return Ok(PreparedVideoInput {
                frame_count: input.frame_count,
                width: input.width,
                height: input.height,
                source_fps: input.source_fps,
                sampled_timestamps: Cow::Borrowed(input.sampled_timestamps),
            });
        };

        anyhow::ensure!(
            input.frame_count >= contract.frame_factor,
            "mm-routing: SGLang Qwen video frame count is below frame_factor"
        );

        let first_frame = (input.sampled_timestamps[0] * input.source_fps).round_ties_even();
        let last_frame =
            (input.sampled_timestamps[input.frame_count - 1] * input.source_fps).round_ties_even();
        let span_frames = last_frame - first_frame;
        anyhow::ensure!(
            input.frame_count == 1 || span_frames > 0.0,
            "mm-routing: SGLang Qwen sampled video has no positive frame span"
        );
        let effective_fps = if input.frame_count > 1 {
            (input.frame_count - 1) as f64 * input.source_fps / span_frames
        } else {
            input.source_fps
        };
        anyhow::ensure!(
            effective_fps.is_finite() && effective_fps > 0.0,
            "mm-routing: SGLang Qwen effective fps is invalid"
        );

        let min_frames = ceil_to_factor(contract.min_frames, contract.frame_factor)?;
        let max_frames = floor_to_factor(
            contract.max_frames.min(input.frame_count),
            contract.frame_factor,
        )?;
        let requested_frames = input.frame_count as f64 / effective_fps * contract.fps;
        // Match SGLang's min(max(requested, min_frames), max_frames) order.
        // For a 2-3 frame clip, max_frames can be below the configured
        // minimum and SGLang intentionally collapses the result to 2.
        let requested_frames = requested_frames
            .max(min_frames as f64)
            .min(max_frames as f64)
            .min(input.frame_count as f64);
        let frame_count = floor_to_factor(requested_frames as usize, contract.frame_factor)?;
        anyhow::ensure!(
            frame_count >= contract.frame_factor && frame_count <= input.frame_count,
            "mm-routing: SGLang Qwen selected frame count is invalid"
        );

        // Match np.linspace(0, total_frames - 1, num=frame_count, dtype=int64).
        let sampled_timestamps = (0..frame_count)
            .map(|index| {
                let source_index = if frame_count == 1 {
                    0
                } else if index == frame_count - 1 {
                    input.frame_count - 1
                } else {
                    let step = (input.frame_count - 1) as f64 / (frame_count - 1) as f64;
                    (index as f64 * step).floor() as usize
                };
                source_index as f64 / effective_fps
            })
            .collect();

        let min_pixels = contract.video_min_pixels as f64;
        let max_pixels = (contract.video_max_pixels as f64)
            .min(
                contract.video_total_pixels as f64 / frame_count as f64
                    * contract.frame_factor as f64,
            )
            .max((min_pixels * 1.05) as usize as f64);
        let (height, width) = sglang_smart_resize(
            usize::try_from(input.height).context("mm-routing: video height exceeds usize")?,
            usize::try_from(input.width).context("mm-routing: video width exceeds usize")?,
            contract.image_factor,
            contract.video_min_pixels as f64,
            max_pixels,
        )?;

        Ok(PreparedVideoInput {
            frame_count,
            width: u32::try_from(width).context("mm-routing: resized video width exceeds u32")?,
            height: u32::try_from(height)
                .context("mm-routing: resized video height exceeds u32")?,
            source_fps: effective_fps,
            sampled_timestamps: Cow::Owned(sampled_timestamps),
        })
    }

    fn validate_input(&self, input: &VideoRoutingInput<'_>) -> Result<()> {
        anyhow::ensure!(
            input.frame_count > 0,
            "mm-routing: Qwen video requires at least one sampled frame"
        );
        anyhow::ensure!(
            input.sampled_timestamps.len() == input.frame_count,
            "mm-routing: sampled timestamp count {} does not match frame count {}",
            input.sampled_timestamps.len(),
            input.frame_count
        );
        anyhow::ensure!(
            input.source_fps.is_finite() && input.source_fps > 0.0,
            "mm-routing: Qwen video source fps must be finite and positive"
        );
        anyhow::ensure!(
            input
                .sampled_timestamps
                .iter()
                .all(|timestamp| timestamp.is_finite() && *timestamp >= 0.0),
            "mm-routing: Qwen sampled timestamps must be finite and non-negative"
        );
        anyhow::ensure!(
            input
                .sampled_timestamps
                .windows(2)
                .all(|pair| pair[0] <= pair[1]),
            "mm-routing: Qwen sampled timestamps must be non-decreasing"
        );
        Ok(())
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

fn ceil_to_factor(value: usize, factor: usize) -> Result<usize> {
    anyhow::ensure!(factor > 0, "mm-routing: SGLang Qwen frame_factor is zero");
    value
        .checked_add(factor - 1)
        .map(|value| value / factor * factor)
        .context("mm-routing: SGLang Qwen frame rounding overflow")
}

fn floor_to_factor(value: usize, factor: usize) -> Result<usize> {
    anyhow::ensure!(factor > 0, "mm-routing: SGLang Qwen frame_factor is zero");
    Ok(value / factor * factor)
}

fn sglang_smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: f64,
    max_pixels: f64,
) -> Result<(usize, usize)> {
    anyhow::ensure!(
        height > 0 && width > 0,
        "mm-routing: video dimensions are zero"
    );
    let aspect_ratio = height.max(width) as f64 / height.min(width) as f64;
    anyhow::ensure!(
        aspect_ratio <= 200.0,
        "mm-routing: SGLang Qwen video aspect ratio exceeds 200:1"
    );

    let mut resized_height =
        ((height as f64 / factor as f64).round_ties_even() as usize * factor).max(factor);
    let mut resized_width =
        ((width as f64 / factor as f64).round_ties_even() as usize * factor).max(factor);
    let resized_pixels = resized_height
        .checked_mul(resized_width)
        .context("mm-routing: SGLang Qwen resized area overflow")? as f64;
    let source_pixels = height
        .checked_mul(width)
        .context("mm-routing: SGLang Qwen source area overflow")? as f64;

    if resized_pixels > max_pixels {
        let beta = (source_pixels / max_pixels).sqrt();
        resized_height = (height as f64 / beta / factor as f64).floor() as usize * factor;
        resized_width = (width as f64 / beta / factor as f64).floor() as usize * factor;
    } else if resized_pixels < min_pixels {
        let beta = (min_pixels / source_pixels).sqrt();
        resized_height = (height as f64 * beta / factor as f64).ceil() as usize * factor;
        resized_width = (width as f64 * beta / factor as f64).ceil() as usize * factor;
    }

    anyhow::ensure!(
        resized_height > 0 && resized_width > 0,
        "mm-routing: SGLang Qwen smart resize produced a zero dimension"
    );

    Ok((resized_height, resized_width))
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
    fn vllm_input_path_borrows_timestamps() {
        let timestamps = [0.0, 1.0];
        let input = VideoRoutingInput {
            frame_count: 2,
            width: 224,
            height: 224,
            source_fps: 1.0,
            sampled_timestamps: &timestamps,
        };

        let prepared = production_geometry_spec(QwenVideoResizeMode::LegacyCeil)
            .prepare_input(&input)
            .unwrap();

        assert!(matches!(prepared.sampled_timestamps, Cow::Borrowed(_)));
    }

    #[test]
    fn sglang_short_clips_clamp_to_available_frame_factor() {
        let mut spec = production_geometry_spec(QwenVideoResizeMode::LegacyCeil);
        spec.sglang_preprocess = Some(sglang_preprocess_contract());

        for frame_count in [2, 3] {
            let timestamps: Vec<_> = (0..frame_count).map(|index| index as f64 / 30.0).collect();
            let input = VideoRoutingInput {
                frame_count,
                width: 320,
                height: 240,
                source_fps: 30.0,
                sampled_timestamps: &timestamps,
            };

            assert_eq!(spec.prepare_input(&input).unwrap().frame_count, 2);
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
        spec.sglang_preprocess = Some(sglang_preprocess_contract());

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
    fn ceil_to_factor_rejects_zero_factor() {
        assert!(ceil_to_factor(4, 0).is_err());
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
        spec.sglang_preprocess = Some(SglangQwenVideoPreprocessContract {
            image_factor: 28,
            video_min_pixels: 128 * 28 * 28,
            video_max_pixels: 768 * 28 * 28,
            video_total_pixels: (128000.0 * 28.0 * 28.0 * 0.9) as usize,
            frame_factor: 2,
            fps: 2.0,
            min_frames: 4,
            max_frames: 768,
        });

        let prepared = spec.prepare_input(&input).unwrap();

        assert_eq!(prepared.frame_count, 20);
        assert_eq!((prepared.width, prepared.height), (392, 280));
        assert!((prepared.source_fps - 3.1).abs() < 1e-9);
        assert_eq!(prepared.sampled_timestamps.first(), Some(&0.0));
        assert!((prepared.sampled_timestamps.last().unwrap() - 10.0).abs() < 1e-9);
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
        spec.sglang_preprocess = Some(SglangQwenVideoPreprocessContract {
            image_factor: 28,
            video_min_pixels: 128 * 28 * 28,
            video_max_pixels: 768 * 28 * 28,
            video_total_pixels: (128000.0 * 28.0 * 28.0 * 0.9) as usize,
            frame_factor: 2,
            fps: 2.0,
            min_frames: 4,
            max_frames: 768,
        });

        let prepared = spec.prepare_input(&input).unwrap();
        let selected_indices: Vec<_> = prepared
            .sampled_timestamps
            .iter()
            .map(|timestamp| (timestamp * prepared.source_fps).round() as usize)
            .collect();

        assert_eq!(prepared.frame_count, 34);
        assert_eq!(
            selected_indices,
            [
                0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 19, 20, 21, 23, 24, 25, 27, 28, 29,
                31, 32, 34, 35, 36, 38, 39, 40, 42, 43, 45,
            ]
        );
    }

    #[test]
    fn sglang_pre_resize_uses_ties_to_even() {
        assert_eq!(
            sglang_smart_resize(406, 700, 28, 100_352.0, 602_112.0).unwrap(),
            (392, 700)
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
        spec.sglang_preprocess = Some(SglangQwenVideoPreprocessContract {
            image_factor: 28,
            video_min_pixels: 100_352,
            video_max_pixels: 602_112,
            video_total_pixels: 90_316_800,
            frame_factor: 2,
            fps: 2.0,
            min_frames: 4,
            max_frames: 768,
        });

        let prepared = spec.prepare_input(&input).unwrap();

        assert_eq!(prepared.frame_count, 400);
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
    fn replacement_tokens_match_qwen3_checkpoint_tokenizer_golden() {
        let timestamps = [0.0, 1.0];
        let input = VideoRoutingInput {
            frame_count: 2,
            width: 32,
            height: 32,
            source_fps: 1.0,
            sampled_timestamps: &timestamps,
        };
        let mut spec = production_geometry_spec(QwenVideoResizeMode::LegacyCeil);
        spec.tokenizer = Arc::new(LabelTokenizer(vec![(
            "<0.5 seconds>",
            vec![27, 15, 13, 20, 6486, 29],
        )]));

        assert_eq!(
            spec.build_replacement(&input).unwrap().replacement_tokens,
            vec![
                27, 15, 13, 20, 6486, 29, 151652, 151656, 151656, 151656, 151656, 151653,
            ]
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
    fn temporal_padding_repeats_the_last_sampled_frame() {
        let mut spec = spec();
        spec.tokenizer = Arc::new(LabelTokenizer(vec![
            ("<0.5 seconds>", vec![1]),
            ("<2.5 seconds>", vec![2]),
            ("<4.0 seconds>", vec![3]),
        ]));
        let timestamps = [0.0, 1.0, 2.0, 3.0, 4.0];
        let input = VideoRoutingInput {
            frame_count: 5,
            width: 32,
            height: 32,
            source_fps: 1.0,
            sampled_timestamps: &timestamps,
        };

        let replacement = spec.build_replacement(&input).unwrap();
        let timestamp_positions: Vec<_> = replacement
            .replacement_tokens
            .iter()
            .copied()
            .filter(|token| (1..=3).contains(token))
            .collect();
        assert_eq!(timestamp_positions, vec![1, 2, 3]);
        assert!(!replacement.replacement_tokens.contains(&0));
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
        for resize_mode in [
            QwenVideoResizeMode::LegacyCeil,
            QwenVideoResizeMode::RoundTiesEven,
        ] {
            let spec = production_geometry_spec(resize_mode);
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

        assert!(
            production_geometry_spec(QwenVideoResizeMode::RoundTiesEven)
                .build_replacement(&input)
                .is_err()
        );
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
    fn parses_qwen35_video_routing_config() {
        let dir = tempfile::tempdir().unwrap();
        write_model_dir(
            dir.path(),
            "qwen3_5",
            [248056, 248057, 248053, 248054],
            PRODUCTION,
            serde_json::json!({}),
        );

        let parsed = Qwen3VideoRoutingSpec::from_model_dir(
            dir.path(),
            timestamp_tokenizer(),
            contract(
                QwenVideoPlaceholderTarget::BareVideoToken,
                QwenVideoResizeMode::LegacyCeil,
            ),
        )
        .unwrap();

        assert_eq!(parsed.video.video_token_id, 248057);
        assert_eq!(parsed.video.vision_start_token_id, 248053);
        assert_eq!(parsed.video.vision_end_token_id, 248054);
    }

    #[test]
    fn video_knobs_dmm_cannot_honor_disable_exact_video_routing() {
        for knobs in [
            serde_json::json!({"patch_size": 14}),
            serde_json::json!({"cap_pixels_per_frame": true, "max_video_tokens": 768}),
        ] {
            let dir = tempfile::tempdir().unwrap();
            write_model_dir(
                dir.path(),
                "qwen3_vl",
                QWEN3_VL_IDS,
                PRODUCTION,
                knobs.clone(),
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
            .unwrap_or_else(|| panic!("{knobs} must disable exact video routing"));
            assert!(
                error.to_string().contains("no Qwen video processor"),
                "{knobs}"
            );
        }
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

    #[test]
    fn supports_only_explicit_qwen3_video_model_types() {
        for model_type in ["qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe"] {
            assert!(supports_model_type(model_type));
        }
        assert!(!supports_model_type("qwen2_5_vl"));
        assert!(!supports_model_type("my_qwen3_vl_finetune"));
    }
}
