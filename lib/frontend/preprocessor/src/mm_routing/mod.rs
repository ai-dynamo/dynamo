// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Lightweight model-visible media token expansion for MM-aware routing.

// The video facade is instantiated only when frontend video decoding is
// enabled (media-video). Image-only model helpers and unit tests remain
// available without it.
#![cfg_attr(not(feature = "media-video"), allow(dead_code))]

pub(super) mod dmm;
pub mod image;
mod qwen3;

use std::{ops::Range, path::Path, sync::Arc};

use anyhow::Result;
use dynamo_multimodal::token_layout::placeholder_positions;
use serde::Deserialize;

use crate::MmRoutingEntry;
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

/// Which frontend-decoded clips a vLLM worker lets the Transformers video
/// processor sample (`do_sample_frames` in the metadata that the worker hands
/// vLLM with the frames).
#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum QwenVideoFrameSampling {
    /// None: the processor takes the frames that the frontend kept. A worker
    /// that does not name a rule does this.
    #[default]
    Never,
    /// A clip of which the frontend kept every frame, as vLLM's own video
    /// loader sets the flag (`len(frames_indices) == total_num_frames` in
    /// `VideoLoader.create_hf_metadata`). The processor keeps the frames of
    /// its own rule; of any other clip it takes the frames as they are.
    CompleteClips,
}

/// Engine-independent Qwen video prompt-expansion behavior used internally.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct QwenVideoProcessorContract {
    pub placeholder_target: QwenVideoPlaceholderTarget,
    pub resize_mode: QwenVideoResizeMode,
    pub runless_boundary_hash: QwenVideoRunlessBoundaryHash,
    pub sglang_preprocess: Option<SglangQwenVideoPreprocessContract>,
    pub frame_sampling: QwenVideoFrameSampling,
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
    /// A worker that predates the field does not hold it, and never lets the
    /// processor sample.
    #[serde(default)]
    frame_sampling: QwenVideoFrameSampling,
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
            frame_sampling: contract.frame_sampling,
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
            // SGLang's sampling of the frames is `sglang_preprocess`.
            frame_sampling: QwenVideoFrameSampling::Never,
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
    /// The source frame of each sampled frame, in display order from 0, as
    /// the decoder picked them and as the worker is told.
    pub frame_indices: &'a [u64],
    /// How many frames the clip has, as the worker is told. It equals
    /// `frame_count` when the decoder kept every frame.
    pub total_frames: u64,
}

impl<'a> VideoRoutingInput<'a> {
    /// The source frame of each sampled frame: one for each frame, in order.
    fn frame_indices(&self) -> Result<&'a [u64]> {
        anyhow::ensure!(
            self.frame_count > 0,
            "mm-routing: video requires at least one sampled frame"
        );
        anyhow::ensure!(
            self.frame_indices.len() == self.frame_count,
            "mm-routing: frame index count {} does not match frame count {}",
            self.frame_indices.len(),
            self.frame_count
        );
        anyhow::ensure!(
            self.frame_indices.is_sorted(),
            "mm-routing: frame indices must be non-decreasing"
        );
        Ok(self.frame_indices)
    }
}

/// What routing keeps of one decoded video until it builds the request's
/// routing tokens.
#[derive(Debug, Clone)]
pub(crate) enum VideoRoutingItem {
    /// A Qwen video, as the worker's processor takes it. The processor lays
    /// it out in the prompt with the request's other media.
    Qwen(qwen3::QwenVideoItem),
    /// The tokens that replace the video's target tokens in the prompt.
    Replacement(VideoRoutingReplacement),
}

/// A prompt with the expansion of each media item in place of its placeholder.
pub(crate) struct ExpandedMedia {
    pub tokens: Vec<TokenIdType>,
    /// The span of each item's expansion, in prompt order, and the id at its
    /// feature positions.
    pub spans: Vec<(Range<usize>, TokenIdType)>,
    /// Token ID passed to the worker KV-event normalizer for video runs.
    pub event_video_token_id: Option<TokenIdType>,
}

#[derive(Debug, Clone)]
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

impl VideoRoutingReplacement {
    /// `token_ids` with the replacement in place of the target tokens. Fails
    /// unless the prompt holds the target exactly once.
    pub(crate) fn expand_prompt(&self, token_ids: &[TokenIdType]) -> Result<ExpandedMedia> {
        let signed =
            |ids: &[TokenIdType]| -> Vec<i32> { ids.iter().map(|id| id.cast_signed()).collect() };
        let target = signed(&self.target_tokens);
        let positions = placeholder_positions(&signed(token_ids), &[target.as_slice()])?;
        let (start, end) = (positions[0].start, positions[0].end);
        let (before, after) = (&token_ids[..start], &token_ids[end..]);
        let span = start..start + self.replacement_tokens.len();
        Ok(ExpandedMedia {
            tokens: [before, &self.replacement_tokens, after].concat(),
            spans: vec![(span, self.placeholder_token_id)],
            event_video_token_id: self.event_video_token_id,
        })
    }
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

    /// What routing keeps of one decoded video. Fails for a video that the
    /// model's processor refuses; the request then gets no exact routing.
    pub(crate) fn video_item(&self, input: &VideoRoutingInput<'_>) -> Result<VideoRoutingItem> {
        match &self.model {
            SupportedVideoModel::Qwen3(spec) => {
                spec.prepare_input(input).map(VideoRoutingItem::Qwen)
            }
            SupportedVideoModel::Nemotron(spec) => spec
                .build_replacement(input)
                .map(VideoRoutingItem::Replacement),
            #[cfg(all(test, feature = "testing-nixl"))]
            SupportedVideoModel::TestStub => anyhow::bail!("test video routing processor stub"),
        }
    }

    /// `token_ids` with the expansion of each of `entries`, the request's
    /// images and videos in prompt order, in place of its placeholder.
    /// `image_token_id` is the routing image placeholder. Only a Qwen
    /// processor lays out a prompt; a Nemotron video is a replacement.
    pub(crate) fn expand_prompt(
        &self,
        token_ids: &[TokenIdType],
        entries: &[MmRoutingEntry],
        image_token_id: Option<TokenIdType>,
    ) -> Result<ExpandedMedia> {
        match &self.model {
            SupportedVideoModel::Qwen3(spec) => {
                spec.expand_prompt(token_ids, entries, image_token_id)
            }
            _ => anyhow::bail!("mm-routing: this video processor lays out no prompt"),
        }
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

    /// The planners take the decoder's frame indices as they are: one for
    /// each frame, in order. Nothing is rebuilt from timestamps.
    #[test]
    fn frame_indices_are_the_decoders() {
        let input = |frame_indices, frame_count| VideoRoutingInput {
            frame_count,
            width: 32,
            height: 32,
            source_fps: 2.0,
            frame_indices,
            total_frames: 10,
        };
        assert_eq!(
            input(&[0, 3, 3, 9], 4).frame_indices().unwrap(),
            [0, 3, 3, 9]
        );

        let error = |frame_indices, frame_count| {
            input(frame_indices, frame_count)
                .frame_indices()
                .unwrap_err()
                .to_string()
        };
        assert_eq!(
            error(&[], 0),
            "mm-routing: video requires at least one sampled frame"
        );
        assert_eq!(
            error(&[0], 2),
            "mm-routing: frame index count 1 does not match frame count 2"
        );
        assert_eq!(
            error(&[2, 1], 2),
            "mm-routing: frame indices must be non-decreasing"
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
                frame_sampling: QwenVideoFrameSampling::Never,
            }
        );
    }

    /// A vLLM worker names its frame sampling in the contract. One that
    /// predates the field never lets the processor sample.
    #[test]
    fn parses_frame_sampling_of_vllm_qwen_contract() {
        let contract = |json: &str| {
            serde_json::from_str::<VllmQwenVideoProcessorContract>(json)
                .map_err(anyhow::Error::from)
                .and_then(QwenVideoProcessorContract::try_from)
        };
        let older =
            r#"{"placeholder_target": "bare_video_token", "resize_mode": "round_ties_even"}"#;
        assert_eq!(
            contract(older).unwrap().frame_sampling,
            QwenVideoFrameSampling::Never
        );
        let named = older.replace('}', r#", "frame_sampling": "complete_clips"}"#);
        assert_eq!(
            contract(&named).unwrap().frame_sampling,
            QwenVideoFrameSampling::CompleteClips
        );
        // A rule that this frontend does not know is no contract: exact video
        // routing stays off for that worker.
        let unknown = older.replace('}', r#", "frame_sampling": "every_clip"}"#);
        assert!(contract(&unknown).is_err());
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
