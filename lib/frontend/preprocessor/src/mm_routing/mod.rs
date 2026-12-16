// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Lightweight model-visible media token expansion for MM-aware routing.

// The video facade is instantiated only when FFmpeg-backed frontend decoding
// is enabled. Image-only model helpers and unit tests remain available without
// FFmpeg.
#![cfg_attr(not(feature = "media-ffmpeg"), allow(dead_code))]

pub(super) mod dmm;
pub mod image;
mod qwen3;
#[cfg(feature = "media-ffmpeg")]
pub(crate) mod video_header;

use std::{path::Path, sync::Arc};

use anyhow::Result;
use serde::Deserialize;

use dynamo_frontend_protocols::TokenIdType;
use dynamo_tokenizers::traits::Tokenizer;

/// Which token sequence the running vLLM Qwen3 processor replaces for video.
#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum QwenVideoPlaceholderTarget {
    BareVideoToken,
    VisionWrappedVideoToken,
}

/// Temporal rounding used by the running Transformers video processor.
#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum QwenVideoResizeMode {
    LegacyCeil,
    RoundTiesEven,
}

/// How the worker hashes a block that intersects a video expansion but has no
/// video placeholder run. vLLM carries MM metadata in its KV event for these
/// boundary blocks; SGLang emits only the block's token IDs.
#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum QwenVideoRunlessBoundaryHash {
    MmMetadata,
    TokensOnly,
}

/// Engine-independent Qwen video prompt-expansion behavior used internally.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct QwenVideoProcessorContract {
    pub placeholder_target: QwenVideoPlaceholderTarget,
    pub resize_mode: QwenVideoResizeMode,
    pub runless_boundary_hash: QwenVideoRunlessBoundaryHash,
    pub sglang_preprocess: Option<SglangQwenVideoPreprocessContract>,
}

/// Qwen video contract accepted only under the vLLM runtime key.
#[derive(Debug, Clone, Copy, Deserialize, PartialEq)]
pub(crate) struct VllmQwenVideoProcessorContract {
    pub placeholder_target: QwenVideoPlaceholderTarget,
    pub resize_mode: QwenVideoResizeMode,
    #[serde(default)]
    runless_boundary_hash: Option<QwenVideoRunlessBoundaryHash>,
    #[serde(default)]
    sglang_preprocess: Option<SglangQwenVideoPreprocessContract>,
}

impl TryFrom<VllmQwenVideoProcessorContract> for QwenVideoProcessorContract {
    type Error = anyhow::Error;

    fn try_from(contract: VllmQwenVideoProcessorContract) -> Result<Self> {
        anyhow::ensure!(
            contract.sglang_preprocess.is_none(),
            "mm-routing: vLLM Qwen contract must not publish SGLang preprocessing"
        );
        anyhow::ensure!(
            contract
                .runless_boundary_hash
                .unwrap_or(QwenVideoRunlessBoundaryHash::MmMetadata)
                == QwenVideoRunlessBoundaryHash::MmMetadata,
            "mm-routing: vLLM Qwen contract must use MM metadata KV-event identity"
        );
        Ok(Self {
            placeholder_target: contract.placeholder_target,
            resize_mode: contract.resize_mode,
            runless_boundary_hash: QwenVideoRunlessBoundaryHash::MmMetadata,
            sglang_preprocess: None,
        })
    }
}

/// Qwen video contract accepted only under the SGLang runtime key.
#[derive(Debug, Clone, Copy, Deserialize, PartialEq)]
pub(crate) struct SglangQwenVideoProcessorContract {
    pub placeholder_target: QwenVideoPlaceholderTarget,
    pub resize_mode: QwenVideoResizeMode,
    pub runless_boundary_hash: QwenVideoRunlessBoundaryHash,
    pub sglang_preprocess: SglangQwenVideoPreprocessContract,
}

impl TryFrom<SglangQwenVideoProcessorContract> for QwenVideoProcessorContract {
    type Error = anyhow::Error;

    fn try_from(contract: SglangQwenVideoProcessorContract) -> Result<Self> {
        anyhow::ensure!(
            contract.runless_boundary_hash == QwenVideoRunlessBoundaryHash::TokensOnly,
            "mm-routing: SGLang Qwen contract must use pad-value token KV-event identity"
        );
        Ok(Self {
            placeholder_target: contract.placeholder_target,
            resize_mode: contract.resize_mode,
            runless_boundary_hash: contract.runless_boundary_hash,
            sglang_preprocess: Some(contract.sglang_preprocess),
        })
    }
}

/// SGLang's Qwen video preprocessing stage before Transformers runs.
#[derive(Debug, Clone, Copy, Deserialize, PartialEq)]
pub(crate) struct SglangQwenVideoPreprocessContract {
    pub image_factor: usize,
    pub video_min_pixels: usize,
    pub video_max_pixels: usize,
    pub video_total_pixels: usize,
    pub frame_factor: usize,
    pub fps: f64,
    pub min_frames: usize,
    pub max_frames: usize,
}

/// Worker-reported Nemotron video prompt-expansion behavior.
#[derive(Debug, Clone, Copy, Deserialize, PartialEq)]
pub(crate) struct NemotronVideoProcessorContract {
    pub video_pruning_rate: f64,
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct VideoProcessorContracts {
    pub qwen: Option<QwenVideoProcessorContract>,
    pub nemotron: Option<NemotronVideoProcessorContract>,
}

/// How a worker represents multimodal identity in published KV-event blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KvEventMmIdentity {
    /// Ambiguous blocks retain worker token IDs and carry media hashes as
    /// separate block metadata.
    MmMetadata,
    /// Media placeholder runs are replaced with hash-derived pad values before
    /// the worker publishes the block; no separate MM metadata is attached.
    PadValueTokens,
}

/// Geometry and temporal metadata visible to a model's video processor.
pub(crate) struct VideoRoutingInput<'a> {
    pub frame_count: usize,
    pub width: u32,
    pub height: u32,
    pub source_fps: f64,
    pub sampled_timestamps: &'a [f64],
}

impl VideoRoutingInput<'_> {
    /// The source frame of each sampled frame.
    fn frame_indices(&self) -> Result<Vec<u64>> {
        anyhow::ensure!(
            self.frame_count > 0,
            "mm-routing: video requires at least one sampled frame"
        );
        anyhow::ensure!(
            self.sampled_timestamps.len() == self.frame_count,
            "mm-routing: sampled timestamp count {} does not match frame count {}",
            self.sampled_timestamps.len(),
            self.frame_count
        );
        // `round(timestamp * source_fps)`, ties to even, with the checks on
        // the rate and the timestamps: the rule the workers use.
        dynamo_multimodal::video::source_frame_indices(self.sampled_timestamps, self.source_fps)
            .map_err(|error| anyhow::anyhow!("mm-routing: {error}"))
    }
}

/// A video that the worker fetches and samples itself, as its loader reports
/// it: what a [`video_header::VideoHeader`] holds, and the worker's frame
/// budget.
pub(crate) struct VideoPassthroughInput {
    /// Frames in the video.
    pub frame_count: u64,
    pub width: u32,
    pub height: u32,
    pub source_fps: f64,
    /// The most frames a vLLM worker's video loader keeps: its
    /// `DYN_MM_VIDEO_NUM_FRAMES`. An SGLang worker does not read it.
    pub loader_num_frames: u64,
}

pub(crate) struct VideoRoutingReplacement {
    pub placeholder_token_id: TokenIdType,
    /// Token ID passed to the worker KV-event normalizer for video runs.
    /// Nemotron uses the image placeholder for both modalities, so it keeps
    /// the worker's existing image-run normalization instead.
    pub event_video_token_id: Option<TokenIdType>,
    /// Exact chat-template token sequence replaced by the model processor.
    pub target_tokens: Vec<TokenIdType>,
    pub replacement_tokens: Vec<TokenIdType>,
}

enum SupportedVideoModel {
    Qwen3(qwen3::Qwen3VideoRoutingSpec),
    Nemotron(dmm::DmmNemotronVideo),
    #[cfg(all(test, feature = "testing-nixl"))]
    TestStub,
}

pub(crate) struct VideoRoutingProcessor {
    model: SupportedVideoModel,
}

impl VideoRoutingProcessor {
    #[cfg(all(test, feature = "testing-nixl"))]
    pub(crate) fn test_stub() -> Self {
        Self {
            model: SupportedVideoModel::TestStub,
        }
    }

    pub(crate) fn try_new(
        model_dir: &Path,
        tokenizer: Arc<dyn Tokenizer>,
        contracts: VideoProcessorContracts,
    ) -> Result<Option<Self>> {
        // A worker publishes a video contract only for its model's video
        // processor; `dynamo-multimodal` then decides whether it can plan the
        // checkpoint.
        let model = if let Some(contract) = contracts.nemotron {
            SupportedVideoModel::Nemotron(dmm::DmmNemotronVideo::try_new(
                model_dir,
                tokenizer,
                contract.video_pruning_rate,
            )?)
        } else if let Some(contract) = contracts.qwen {
            SupportedVideoModel::Qwen3(qwen3::Qwen3VideoRoutingSpec::from_model_dir(
                model_dir, tokenizer, contract,
            )?)
        } else {
            return Ok(None);
        };

        Ok(Some(Self { model }))
    }

    pub(crate) fn build_replacement(
        &self,
        input: &VideoRoutingInput<'_>,
    ) -> Result<VideoRoutingReplacement> {
        match &self.model {
            SupportedVideoModel::Qwen3(spec) => spec.build_replacement(input),
            SupportedVideoModel::Nemotron(spec) => spec.build_replacement(input),
            #[cfg(all(test, feature = "testing-nixl"))]
            SupportedVideoModel::TestStub => anyhow::bail!("test video routing processor stub"),
        }
    }

    /// [`Self::build_replacement`] for a video that the frontend does not
    /// decode: the worker's own loader samples the frames, by the rule of its
    /// engine.
    ///
    /// # Errors
    ///
    /// The model has no such rule here (Nemotron), the checkpoint's processor
    /// does not sample frames, or the video is one the processor refuses.
    pub(crate) fn build_passthrough_replacement(
        &self,
        input: &VideoPassthroughInput,
    ) -> Result<VideoRoutingReplacement> {
        match &self.model {
            SupportedVideoModel::Qwen3(spec) => spec.build_passthrough_replacement(input),
            // vLLM's Nemotron loader and its frame pick are not reproduced.
            SupportedVideoModel::Nemotron(_) => anyhow::bail!(
                "mm-routing: Nemotron has no frame rule for a video the frontend does not decode"
            ),
            #[cfg(all(test, feature = "testing-nixl"))]
            SupportedVideoModel::TestStub => anyhow::bail!("test video routing processor stub"),
        }
    }

    /// Whether [`Self::build_passthrough_replacement`] can succeed for this
    /// model.
    pub(crate) fn routes_undecoded_video(&self) -> bool {
        matches!(&self.model, SupportedVideoModel::Qwen3(_))
    }

    pub(crate) fn kv_event_mm_identity(&self) -> KvEventMmIdentity {
        match &self.model {
            SupportedVideoModel::Qwen3(spec) => spec.kv_event_mm_identity(),
            SupportedVideoModel::Nemotron(_) => KvEventMmIdentity::MmMetadata,
            #[cfg(all(test, feature = "testing-nixl"))]
            SupportedVideoModel::TestStub => KvEventMmIdentity::MmMetadata,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PUBLISHED_SGLANG_QWEN_CONTRACT: &str = r#"{
        "placeholder_target": "bare_video_token",
        "resize_mode": "legacy_ceil",
        "runless_boundary_hash": "tokens_only",
        "sglang_preprocess": {
            "image_factor": 28,
            "video_min_pixels": 100352,
            "video_max_pixels": 602112,
            "video_total_pixels": 90316800,
            "frame_factor": 2,
            "fps": 2.0,
            "min_frames": 4,
            "max_frames": 768
        }
    }"#;

    fn frame_indices(sampled_timestamps: &[f64], source_fps: f64) -> Result<Vec<u64>> {
        VideoRoutingInput {
            frame_count: sampled_timestamps.len(),
            width: 32,
            height: 32,
            source_fps,
            sampled_timestamps,
        }
        .frame_indices()
    }

    #[test]
    fn frame_indices_round_ties_to_even() {
        // At 2 fps: 0.25 s is frame 0.5, 0.75 s is 1.5, 1.25 s is 2.5.
        assert_eq!(
            frame_indices(&[0.0, 0.25, 0.75, 1.25, 1.5, 1.74], 2.0).unwrap(),
            [0, 0, 2, 2, 3, 3]
        );
        // Timestamps as the decoder reports them: rounded to f32.
        let sampled: Vec<f64> = (0..10)
            .map(|frame| f64::from((f64::from(frame) / 10.0) as f32))
            .collect();
        assert_eq!(
            frame_indices(&sampled, 10.0).unwrap(),
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        );
        assert_eq!(
            frame_indices(&[1.0], 1.8e19).unwrap(),
            [18_000_000_000_000_000_000]
        );
    }

    #[test]
    fn frame_indices_keep_their_checks_and_messages() {
        let error = |sampled_timestamps: &[f64], source_fps: f64, frame_count: usize| {
            VideoRoutingInput {
                frame_count,
                width: 32,
                height: 32,
                source_fps,
                sampled_timestamps,
            }
            .frame_indices()
            .unwrap_err()
            .to_string()
        };
        assert_eq!(
            error(&[], 2.0, 0),
            "mm-routing: video requires at least one sampled frame"
        );
        assert_eq!(
            error(&[0.0], 2.0, 2),
            "mm-routing: sampled timestamp count 1 does not match frame count 2"
        );
        for source_fps in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                error(&[0.0], source_fps, 1),
                "mm-routing: video source fps must be finite and positive"
            );
        }
        for timestamp in [-0.5, f64::NAN, f64::INFINITY] {
            assert_eq!(
                error(&[timestamp], 2.0, 1),
                "mm-routing: sampled timestamps must be finite and non-negative"
            );
        }
        assert_eq!(
            error(&[1.0, 0.5], 2.0, 2),
            "mm-routing: sampled timestamps must be non-decreasing"
        );
        assert_eq!(
            error(&[1.0], 1.9e19, 1),
            "mm-routing: sampled frame index is out of range"
        );
    }

    #[test]
    fn parses_published_sglang_qwen_contract() {
        let published: SglangQwenVideoProcessorContract =
            serde_json::from_str(PUBLISHED_SGLANG_QWEN_CONTRACT).unwrap();
        let contract = QwenVideoProcessorContract::try_from(published).unwrap();

        assert_eq!(
            contract,
            QwenVideoProcessorContract {
                placeholder_target: QwenVideoPlaceholderTarget::BareVideoToken,
                resize_mode: QwenVideoResizeMode::LegacyCeil,
                runless_boundary_hash: QwenVideoRunlessBoundaryHash::TokensOnly,
                sglang_preprocess: Some(SglangQwenVideoPreprocessContract {
                    image_factor: 28,
                    video_min_pixels: 100_352,
                    video_max_pixels: 602_112,
                    video_total_pixels: 90_316_800,
                    frame_factor: 2,
                    fps: 2.0,
                    min_frames: 4,
                    max_frames: 768,
                }),
            }
        );
    }

    #[test]
    fn rejects_incomplete_sglang_qwen_contract() {
        let missing_preprocess = r#"{
            "placeholder_target": "bare_video_token",
            "resize_mode": "legacy_ceil",
            "runless_boundary_hash": "tokens_only"
        }"#;
        let missing_identity = r#"{
            "placeholder_target": "bare_video_token",
            "resize_mode": "legacy_ceil",
            "sglang_preprocess": {
                "image_factor": 28,
                "video_min_pixels": 100352,
                "video_max_pixels": 602112,
                "video_total_pixels": 90316800,
                "frame_factor": 2,
                "fps": 2.0,
                "min_frames": 4,
                "max_frames": 768
            }
        }"#;

        assert!(
            serde_json::from_str::<SglangQwenVideoProcessorContract>(missing_preprocess).is_err()
        );
        assert!(
            serde_json::from_str::<SglangQwenVideoProcessorContract>(missing_identity).is_err()
        );
    }

    #[test]
    fn rejects_cross_engine_qwen_contract_semantics() {
        let vllm_with_sglang_preprocess: VllmQwenVideoProcessorContract =
            serde_json::from_str(PUBLISHED_SGLANG_QWEN_CONTRACT).unwrap();
        assert!(QwenVideoProcessorContract::try_from(vllm_with_sglang_preprocess).is_err());

        let sglang_with_vllm_identity =
            PUBLISHED_SGLANG_QWEN_CONTRACT.replace("\"tokens_only\"", "\"mm_metadata\"");
        let sglang_with_vllm_identity: SglangQwenVideoProcessorContract =
            serde_json::from_str(&sglang_with_vllm_identity).unwrap();
        assert!(QwenVideoProcessorContract::try_from(sglang_with_vllm_identity).is_err());
    }
}
