// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Image routing counts from the `dynamo-multimodal` family planners.

use std::path::Path;

use anyhow::{Context, Result, bail};
use dynamo_multimodal::MmError;
use dynamo_multimodal::models::glm5_next::{Glm5NextImageSpec, Glm5NextProcessor};
use dynamo_multimodal::models::kimi_k3::KimiK3Processor;
use dynamo_multimodal::models::kimi_k25::KimiK25Processor;
use dynamo_multimodal::models::nemotron_vl::{NemotronVlProcessor, NemotronVlSpec};
use dynamo_multimodal::models::qwen_vl::{QwenVlMedia, QwenVlProcessor};
use dynamo_multimodal::processor::{
    ExpansionPart, MediaMetadata, MmFamilyProcessor, Segment, TextEncoder,
};
use dynamo_multimodal::registry::{ProcessorSpec, spec_from_model_dir};

use dynamo_frontend_protocols::TokenIdType;
use dynamo_tokenizers::traits::Tokenizer;

use super::image::{ImagePromptKind, ImageRoutingBackend, ImageRoutingRuntime};
use super::nemotron;

const QWEN_VL_MODEL_TYPES: &[&str] = &[
    "qwen2_vl",
    "qwen2_5_vl",
    "qwen3_vl",
    "qwen3_vl_moe",
    "qwen3_5",
    "qwen3_5_moe",
    "qwen3_omni_moe",
];
const KIMI_K3_MODEL_TYPES: &[&str] = &["kimi_k3", "kimi_k31"];
const KIMI_K25_MODEL_TYPE: &str = "kimi_k25";
const GLM5_NEXT_MODEL_TYPE: &str = "glm5_next";

pub(super) fn supports_model_type(model_type: &str) -> bool {
    QWEN_VL_MODEL_TYPES.contains(&model_type)
        || KIMI_K3_MODEL_TYPES.contains(&model_type)
        || model_type == KIMI_K25_MODEL_TYPE
        || model_type == GLM5_NEXT_MODEL_TYPE
        || model_type == nemotron::MODEL_TYPE
}

enum Planner {
    QwenVl(Box<QwenVlProcessor>),
    KimiK3(Box<KimiK3Processor>),
    KimiK25(Box<KimiK25Processor>),
    Glm5Next(Box<Glm5NextProcessor>),
    /// Each request plans with its own context budget, so this keeps the spec.
    NemotronVl(Box<NemotronVlSpec>),
}

pub(super) struct DmmImageRoutingBackend {
    planner: Planner,
    image_token_id: TokenIdType,
    video_token_id: Option<TokenIdType>,
}

impl DmmImageRoutingBackend {
    pub(super) fn try_new(model_type: &str, model_dir: &Path) -> Result<Self> {
        let spec = spec_from_model_dir(model_dir).with_context(|| {
            format!("mm-routing: failed to resolve the {model_type:?} image planner configuration")
        })?;
        let (planner, image_token_id, video_token_id) = match spec {
            ProcessorSpec::QwenVl(spec) => {
                let id = spec.image_token_id;
                (
                    Planner::QwenVl(Box::new(QwenVlProcessor::new(spec)?)),
                    id,
                    None,
                )
            }
            ProcessorSpec::KimiK3(spec) => {
                let id = spec.image_token_id;
                (
                    Planner::KimiK3(Box::new(KimiK3Processor::new(spec)?)),
                    id,
                    None,
                )
            }
            ProcessorSpec::KimiK25(spec) => {
                let id = spec.image_token_id;
                (
                    Planner::KimiK25(Box::new(KimiK25Processor::new(spec)?)),
                    id,
                    None,
                )
            }
            // The pixel knobs of a full checkpoint select Glm5NextImage; routing needs only its planner.
            ProcessorSpec::Glm5Next(spec)
            | ProcessorSpec::Glm5NextImage(Glm5NextImageSpec { planner: spec, .. }) => {
                let (id, video_id) = (spec.image_token_id, spec.video_token_id);
                (
                    Planner::Glm5Next(Box::new(Glm5NextProcessor::new(spec)?)),
                    id,
                    video_id,
                )
            }
            ProcessorSpec::NemotronVlVllm(spec) => {
                let id = spec.image_token_id;
                // Refuse an unplannable spec at startup, not on the first request.
                NemotronVlProcessor::vllm(spec.clone())?;
                (Planner::NemotronVl(Box::new(spec)), id, None)
            }
            _ => bail!(
                "mm-routing: config.json of model_type {model_type:?} resolves to a dynamo-multimodal family that routing does not plan"
            ),
        };
        Ok(Self {
            planner,
            image_token_id: TokenIdType::try_from(image_token_id)
                .context("mm-routing: image token id is negative")?,
            video_token_id: video_token_id
                .map(TokenIdType::try_from)
                .transpose()
                .context("mm-routing: video token id is negative")?,
        })
    }
}

impl ImageRoutingBackend for DmmImageRoutingBackend {
    fn count_tokens(&self, width: u32, height: u32) -> Result<usize> {
        let image = MediaMetadata::Image { width, height };
        Ok(match &self.planner {
            Planner::QwenVl(processor) => processor.num_media_tokens(&image)?,
            // The routing layout encodes the size header itself, so the count is
            // the plan's pad run.
            Planner::KimiK3(processor) => processor.plan(width, height)?.num_tokens,
            Planner::KimiK25(processor) => processor.num_media_tokens(&image)?,
            Planner::Glm5Next(processor) => processor.num_media_tokens(&image)?,
            // One image outside a request has no context budget.
            Planner::NemotronVl(_) => {
                self.count_tokens_for_images(&[(width, height)], u32::MAX as usize, 0)?[0]
            }
        })
    }

    fn count_tokens_for_images(
        &self,
        dimensions: &[(u32, u32)],
        max_model_len: usize,
        text_prompt_len: usize,
    ) -> Result<Vec<usize>> {
        let Planner::NemotronVl(spec) = &self.planner else {
            return dimensions
                .iter()
                .map(|&(width, height)| self.count_tokens(width, height))
                .collect();
        };
        if dimensions.is_empty() {
            return Ok(Vec::new());
        }
        let budget = max_model_len
            .checked_sub(text_prompt_len)
            .filter(|budget| *budget >= 4)
            .context("text prompt leaves no room for Nemotron image tokens")?;
        let processor = NemotronVlProcessor::vllm(NemotronVlSpec {
            max_model_len: u32::try_from(budget).context("Nemotron context budget exceeds u32")?,
            ..(**spec).clone()
        })?;
        Ok(processor
            .plan_images(&[], dimensions)?
            .into_iter()
            .map(|plan| plan.num_image_tokens as usize)
            .collect())
    }

    fn uses_request_context_budget(&self) -> bool {
        matches!(self.planner, Planner::NemotronVl(_))
    }

    fn validate_runtime(&self, runtime: ImageRoutingRuntime) -> Result<()> {
        anyhow::ensure!(
            !matches!(self.planner, Planner::NemotronVl(_))
                || runtime == ImageRoutingRuntime::VllmNativeGenerate,
            "Nemotron image routing requires the vLLM native Generate runtime"
        );
        Ok(())
    }

    fn validate_image_prompt(&self, token_ids: &[TokenIdType]) -> Result<()> {
        let Planner::Glm5Next(_) = &self.planner else {
            return Ok(());
        };
        // GLM expands video frames with the image token, which this adapter
        // cannot model.
        anyhow::ensure!(
            self.video_token_id
                .is_none_or(|video_id| !token_ids.contains(&video_id)),
            "mm-routing: the prompt carries the GLM video placeholder"
        );
        Ok(())
    }

    fn routing_prompt_kind(&self) -> Option<ImagePromptKind> {
        Some(match self.planner {
            Planner::KimiK3(_) => ImagePromptKind::KimiK3,
            Planner::NemotronVl(_) => ImagePromptKind::Nemotron,
            // The template already supplies any begin/end delimiters; the
            // planner expands only the image placeholder.
            Planner::QwenVl(_) | Planner::KimiK25(_) | Planner::Glm5Next(_) => {
                ImagePromptKind::RepeatedPad
            }
        })
    }

    fn placeholder_token_id(&self) -> Option<TokenIdType> {
        Some(self.image_token_id)
    }

    fn context_budget_prompt(&self, formatted_prompt: &str, image_count: usize) -> Result<String> {
        anyhow::ensure!(
            matches!(self.planner, Planner::NemotronVl(_)),
            "image processor does not use request-context budgeting"
        );
        let placeholder_count = formatted_prompt.matches(nemotron::IMAGE_CONTEXT).count();
        anyhow::ensure!(
            placeholder_count == image_count,
            "Nemotron rendered prompt contains {placeholder_count} image placeholders for {image_count} images"
        );
        // The vLLM native Generate path receives token IDs, so multimodal
        // preprocessing runs separately with dummy "<image>" text. Nemotron
        // removes those placeholders before computing its image budget, making
        // the effective text length zero regardless of the rendered prompt.
        Ok(String::new())
    }
}

/// The Qwen3-VL video expansion of `dynamo-multimodal`: one timestamp label
/// and one wrapped pad run per temporal patch group.
pub(super) struct DmmQwenVideo {
    processor: Box<QwenVlProcessor>,
    pub(super) video_token_id: TokenIdType,
    pub(super) vision_start_token_id: TokenIdType,
    pub(super) vision_end_token_id: TokenIdType,
}

impl DmmQwenVideo {
    /// `pre_resized` takes each frame size as the final resize, for a host
    /// that sizes frames with a rule `dynamo-multimodal` does not implement.
    pub(super) fn try_new(model_dir: &Path, pre_resized: bool) -> Result<Self> {
        let ProcessorSpec::QwenVl(mut spec) = spec_from_model_dir(model_dir)
            .context("mm-routing: failed to resolve the Qwen video processor configuration")?
        else {
            bail!("mm-routing: config.json does not resolve to a Qwen-VL processor");
        };
        let video = spec.video.as_mut().context(
            "mm-routing: dynamo-multimodal resolves no Qwen video processor for this checkpoint",
        )?;
        video.pre_resized = pre_resized;
        let token_id = |id: i32| {
            TokenIdType::try_from(id).context("mm-routing: Qwen video token id is negative")
        };
        Ok(Self {
            video_token_id: token_id(video.video_token_id)?,
            vision_start_token_id: token_id(video.vision_start_token_id)?,
            vision_end_token_id: token_id(video.vision_end_token_id)?,
            processor: Box::new(QwenVlProcessor::new(spec)?),
        })
    }

    /// The tokens that replace one video placeholder. `frame_indices` are the
    /// source frame of each sampled frame, at `fps`.
    pub(super) fn expand(
        &self,
        width: u32,
        height: u32,
        frame_indices: &[u64],
        fps: f64,
        tokenizer: &dyn Tokenizer,
    ) -> Result<Vec<TokenIdType>> {
        let layout = self.processor.video_layout(
            &[self.video_token_id as i32],
            &[QwenVlMedia::Video {
                width,
                height,
                frame_indices,
                fps,
            }],
            &TokenizerText(tokenizer),
        )?;
        let mut tokens = Vec::new();
        for segment in layout.segments {
            let Segment::Media { expansion, .. } = segment else {
                bail!("mm-routing: Qwen video layout holds text outside the placeholder");
            };
            for part in expansion {
                match part {
                    ExpansionPart::Feature { id, n } => {
                        tokens.extend(std::iter::repeat_n(id as TokenIdType, n));
                    }
                    ExpansionPart::Literal(ids) => {
                        tokens.extend(ids.into_iter().map(|id| id as TokenIdType));
                    }
                    _ => bail!("mm-routing: unknown Qwen video expansion part"),
                }
            }
        }
        Ok(tokens)
    }
}

struct TokenizerText<'a>(&'a dyn Tokenizer);

impl TextEncoder for TokenizerText<'_> {
    fn encode(&self, text: &str) -> dynamo_multimodal::Result<Vec<i32>> {
        let encoding = self.0.encode(text).map_err(|error| {
            MmError::invalid_input(format!(
                "mm-routing: failed to tokenize Qwen video timestamp {text:?}: {error}"
            ))
        })?;
        encoding
            .token_ids()
            .iter()
            .map(|&id| {
                i32::try_from(id)
                    .map_err(|_| MmError::invalid_input("mm-routing: token id exceeds i32"))
            })
            .collect()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::mm_routing::image::{ImageRoutingProcessor, resolve_exact_routing_image_token_id};

    fn write_json(dir: &Path, name: &str, value: &serde_json::Value) {
        std::fs::write(dir.join(name), value.to_string()).unwrap();
    }

    /// Trimmed checkpoint metadata, shared with the Python binding tests. No
    /// tokenizer or weights are needed to resolve the GLM planner.
    pub(crate) fn glm5_next_model_dir() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for (name, contents) in [
            (
                "config.json",
                include_str!("../../../llm/tests/data/glm5-next-routing/config.json"),
            ),
            (
                "processor_config.json",
                include_str!("../../../llm/tests/data/glm5-next-routing/processor_config.json"),
            ),
        ] {
            std::fs::write(dir.path().join(name), contents).unwrap();
        }
        dir
    }

    fn qwen_vl_model_dir(
        model_type: &str,
        image_token_id: u32,
        preprocessor: &serde_json::Value,
    ) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        write_json(
            dir.path(),
            "config.json",
            &serde_json::json!({"model_type": model_type, "image_token_id": image_token_id}),
        );
        write_json(dir.path(), "preprocessor_config.json", preprocessor);
        dir
    }

    /// The `preprocessor_config.json` of Qwen/Qwen3-VL-2B-Instruct, which
    /// Qwen3-VL-MoE, Qwen3.5 and Qwen3.6 share.
    fn qwen3_vl_preprocessor() -> serde_json::Value {
        serde_json::json!({
            "size": {"longest_edge": 16777216, "shortest_edge": 65536},
            "patch_size": 16,
            "temporal_patch_size": 2,
            "merge_size": 2,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "processor_class": "Qwen3VLProcessor",
            "image_processor_type": "Qwen2VLImageProcessorFast"
        })
    }

    /// The `preprocessor_config.json` of Qwen/Qwen2-VL-7B-Instruct; Qwen2.5-VL
    /// differs only in `processor_class`.
    fn qwen2_vl_preprocessor(processor_class: &str) -> serde_json::Value {
        serde_json::json!({
            "min_pixels": 3136,
            "max_pixels": 12845056,
            "patch_size": 14,
            "temporal_patch_size": 2,
            "merge_size": 2,
            "image_mean": [0.48145466, 0.4578275, 0.40821073],
            "image_std": [0.26862954, 0.26130258, 0.27577711],
            "processor_class": processor_class,
            "image_processor_type": "Qwen2VLImageProcessor"
        })
    }

    pub(crate) fn qwen3_vl_model_dir() -> tempfile::TempDir {
        qwen_vl_model_dir("qwen3_vl", 151655, &qwen3_vl_preprocessor())
    }

    /// The image knobs of moonshotai/Kimi-K3's `preprocessor_config.json`.
    pub(crate) fn kimi_k3_model_dir(model_type: &str) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        write_json(
            dir.path(),
            "config.json",
            &serde_json::json!({"model_type": model_type, "media_placeholder_token_id": 163605}),
        );
        write_json(
            dir.path(),
            "preprocessor_config.json",
            &serde_json::json!({
                "media_proc_cfg": {
                    "in_patch_limit": 65536,
                    "patch_size": 14,
                    "image_mean": [0.5, 0.5, 0.5],
                    "image_std": [0.5, 0.5, 0.5],
                    "merge_kernel_size": 2,
                    "fixed_output_tokens": null,
                    "patch_limit_on_one_side": 512,
                    "transparent_bg_config": {
                        "pattern": "chessboard",
                        "chessboard_square_size": 8,
                        "chessboard_square_on_top_left": true,
                        "chessboard_white_value": 255,
                        "chessboard_gray_value": 180
                    },
                    "transparent_bg_fill_stage": "after_resize"
                }
            }),
        );
        dir
    }

    /// Trimmed from nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16: the
    /// geometry vLLM reads from `config.json`, the processor file, and the
    /// image ids of `tokenizer.json`.
    pub(crate) fn write_nemotron_omni_configs(dir: &Path) {
        write_json(
            dir,
            "config.json",
            &serde_json::json!({
                "architectures": [nemotron::MODEL_TYPE],
                "model_type": nemotron::MODEL_TYPE,
                "force_image_size": 512,
                "patch_size": 16,
                "downsample_ratio": 0.5,
                "norm_mean": [0.48145466, 0.4578275, 0.40821073],
                "norm_std": [0.26862954, 0.26130258, 0.27577711],
                "img_context_token": nemotron::IMAGE_CONTEXT,
                "img_context_token_id": 18,
                "img_start_token": nemotron::IMAGE_START,
                "img_end_token": nemotron::IMAGE_END,
                "llm_config": {"max_position_embeddings": 262144},
                "vision_config": {
                    "args": {
                        "min_num_patches": 1024,
                        "max_num_patches": 13312
                    }
                }
            }),
        );
        write_json(
            dir,
            "preprocessor_config.json",
            &serde_json::json!({
                "image_processor_type": "NemotronH_Nano_Omni_Reasoning_V3ImageProcessor",
                "patch_size": 16,
                "downsample_ratio": 0.5,
                "min_num_patches": 1024,
                "max_num_patches": 13312,
                "max_model_len": 16384
            }),
        );
        write_json(
            dir,
            "tokenizer.json",
            &serde_json::json!({"added_tokens": [
                {"id": 18, "content": nemotron::IMAGE_CONTEXT},
                {"id": 19, "content": nemotron::IMAGE_START},
                {"id": 20, "content": nemotron::IMAGE_END}
            ]}),
        );
    }

    fn counter(model_type: &str, dir: &Path) -> ImageRoutingProcessor {
        ImageRoutingProcessor::try_new("/models/internal-checkpoint", Some(model_type), dir)
            .unwrap()
    }

    #[test]
    fn every_qwen_vl_model_type_counts_like_transformers() {
        // transformers 5.22.2 on Qwen2-VL-7B, Qwen2.5-VL-7B, Qwen3-VL-2B,
        // Qwen3-VL-30B-A3B, Qwen3.5-0.8B and Qwen3.6-35B-A3B, including thin
        // images past 100:1 and sizes past the pixel bounds.
        let qwen2 = [
            ((1, 1), 4),
            ((448, 448), 256),
            ((1920, 1080), 2691),
            ((15, 2048), 73),
            ((16, 2048), 73),
            ((4097, 8193), 16290),
        ];
        let qwen3 = [
            ((1, 1), 64),
            ((448, 448), 196),
            ((1920, 1080), 2040),
            ((15, 2048), 94),
            ((16, 2048), 91),
            ((4097, 8193), 16290),
        ];
        for (model_type, image_token_id, preprocessor, counts) in [
            (
                "qwen2_vl",
                151655,
                qwen2_vl_preprocessor("Qwen2VLProcessor"),
                qwen2,
            ),
            (
                "qwen2_5_vl",
                151655,
                qwen2_vl_preprocessor("Qwen2_5_VLProcessor"),
                qwen2,
            ),
            ("qwen3_vl", 151655, qwen3_vl_preprocessor(), qwen3),
            ("qwen3_vl_moe", 151655, qwen3_vl_preprocessor(), qwen3),
            ("qwen3_5", 248056, qwen3_vl_preprocessor(), qwen3),
            ("qwen3_5_moe", 248056, qwen3_vl_preprocessor(), qwen3),
        ] {
            let dir = qwen_vl_model_dir(model_type, image_token_id, &preprocessor);
            let processor = counter(model_type, dir.path());
            for ((w, h), expected) in counts {
                assert_eq!(
                    processor.count_tokens(w, h).unwrap(),
                    expected,
                    "{model_type} {w}x{h}"
                );
            }
            // transformers refuses an aspect ratio over 200.
            assert!(processor.count_tokens(1, 255).is_err(), "{model_type}");
            assert_eq!(
                processor.routing_prompt_kind(),
                Some(ImagePromptKind::RepeatedPad),
                "{model_type}"
            );
            assert_eq!(
                resolve_exact_routing_image_token_id("/models/internal-checkpoint", dir.path()),
                Some(image_token_id),
                "{model_type}"
            );
        }
    }

    /// The checkpoint's own navit_resize_image (moonshotai/Kimi-K3 f831ab66).
    const KIMI_K3_HF_COUNTS: &[((u32, u32), usize)] = &[
        ((1, 1), 1),
        ((13, 15), 1),
        ((320, 240), 108),
        ((448, 448), 256),
        ((1920, 1080), 2691),
        ((1, 255), 10),
        ((16384, 1), 256),
        ((4097, 8193), 16562),
        ((32768, 32768), 16384),
    ];

    #[test]
    fn kimi_k3_counts_the_pad_run_only() {
        for model_type in KIMI_K3_MODEL_TYPES {
            let dir = kimi_k3_model_dir(model_type);
            let processor = counter(model_type, dir.path());
            for ((w, h), expected) in KIMI_K3_HF_COUNTS {
                assert_eq!(
                    processor.count_tokens(*w, *h).unwrap(),
                    *expected,
                    "{w}x{h}"
                );
            }
        }
    }

    /// The shipped `preprocessor_config.json` of moonshotai/Kimi-K2.5, which
    /// Kimi-K2.6 ships unchanged.
    fn kimi_k25_model_dir() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        write_json(
            dir.path(),
            "config.json",
            &serde_json::json!({"model_type": "kimi_k25", "media_placeholder_token_id": 163605}),
        );
        write_json(
            dir.path(),
            "preprocessor_config.json",
            &serde_json::json!({
                "auto_map": {
                    "AutoProcessor": "kimi_k25_processor.KimiK25Processor",
                    "AutoImageProcessor": "kimi_k25_vision_processing.KimiK25VisionProcessor"
                },
                "media_proc_cfg": {
                    "in_patch_limit": 16384,
                    "patch_size": 14,
                    "image_mean": [0.5, 0.5, 0.5],
                    "image_std": [0.5, 0.5, 0.5],
                    "merge_kernel_size": 2,
                    "fixed_output_tokens": null,
                    "patch_limit_on_one_side": 512,
                    "in_patch_limit_each_frame": 4096,
                    "in_patch_limit_video": null,
                    "sample_fps": 2.0,
                    "max_num_frames_each_video": null,
                    "temporal_merge_kernel_size": 4,
                    "timestamp_mode": "hh:mm:ss.fff",
                    "config_type": "media_proc.processors.moonvit.MoonViTMediaProcessorConfig"
                }
            }),
        );
        dir
    }

    #[test]
    fn kimi_k25_counts_the_pad_run_like_the_checkpoint() {
        // The checkpoint's own navit_resize_image (moonshotai/Kimi-K2.5 94b44e57
        // and Kimi-K2.6 7eb5002f give the same counts).
        let dir = kimi_k25_model_dir();
        let processor = counter("kimi_k25", dir.path());
        for ((w, h), expected) in [
            ((1, 1), 1),
            ((13, 15), 1),
            ((333, 447), 192),
            ((448, 448), 256),
            ((1920, 1080), 2691),
            ((1, 255), 10),
            ((16384, 1), 256),
            ((4097, 8193), 4186),
            ((32768, 32768), 4096),
        ] {
            assert_eq!(processor.count_tokens(w, h).unwrap(), expected, "{w}x{h}");
        }
        // The template writes the media markers around one pad.
        assert_eq!(
            processor.routing_prompt_kind(),
            Some(ImagePromptKind::RepeatedPad)
        );
        assert_eq!(
            resolve_exact_routing_image_token_id("/models/internal-checkpoint", dir.path()),
            Some(163605)
        );
    }

    /// Trimmed from Qwen/Qwen3-Omni-30B-A3B-Instruct: the token ids sit in
    /// `thinker_config`, and the preprocessor file, as shipped, also holds the
    /// audio feature extractor's knobs.
    fn qwen3_omni_model_dir() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        write_json(
            dir.path(),
            "config.json",
            &serde_json::json!({
                "model_type": "qwen3_omni_moe",
                "thinker_config": {
                    "model_type": "qwen3_omni_moe_thinker",
                    "image_token_id": 151655,
                    "video_token_id": 151656,
                    "audio_token_id": 151675
                }
            }),
        );
        write_json(
            dir.path(),
            "preprocessor_config.json",
            &serde_json::json!({
                "dither": 0.0,
                "feature_extractor_type": "WhisperFeatureExtractor",
                "feature_size": 128,
                "hop_length": 160,
                "image_mean": [0.5, 0.5, 0.5],
                "image_processor_type": "Qwen2VLImageProcessor",
                "image_std": [0.5, 0.5, 0.5],
                "max_pixels": 12845056,
                "merge_size": 2,
                "min_pixels": 3136,
                "n_fft": 400,
                "n_samples": 4800000,
                "nb_max_frames": 30000,
                "padding_side": "right",
                "padding_value": 0.0,
                "patch_size": 16,
                "processor_class": "Qwen3OmniMoeProcessor",
                "return_attention_mask": true,
                "sampling_rate": 16000,
                "temporal_patch_size": 2
            }),
        );
        dir
    }

    #[test]
    fn qwen3_omni_counts_like_transformers_with_the_thinker_token() {
        // transformers 5.22.2 on Qwen/Qwen3-Omni-30B-A3B-Instruct 26291f79.
        let dir = qwen3_omni_model_dir();
        let processor = counter("qwen3_omni_moe", dir.path());
        for ((w, h), expected) in [
            ((1, 1), 4),
            ((448, 448), 196),
            ((1920, 1080), 2040),
            ((15, 2048), 21),
            ((16, 2048), 20),
            ((4097, 8193), 12482),
        ] {
            assert_eq!(processor.count_tokens(w, h).unwrap(), expected, "{w}x{h}");
        }
        // transformers refuses an aspect ratio over 200.
        assert!(processor.count_tokens(1, 255).is_err());
        assert_eq!(
            processor.routing_prompt_kind(),
            Some(ImagePromptKind::RepeatedPad)
        );
        assert_eq!(
            resolve_exact_routing_image_token_id("/models/internal-checkpoint", dir.path()),
            Some(151655)
        );
    }

    #[test]
    fn unsupported_qwen_geometry_disables_the_worker_placeholder() {
        let dir = qwen3_vl_model_dir();
        let path = dir.path().join("preprocessor_config.json");
        let mut config: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        config["do_resize"] = false.into();
        std::fs::write(path, config.to_string()).unwrap();
        assert!(
            ImageRoutingProcessor::try_new(
                "/models/internal-checkpoint",
                Some("qwen3_vl"),
                dir.path()
            )
            .is_err()
        );
        assert_eq!(
            resolve_exact_routing_image_token_id("/models/internal-checkpoint", dir.path()),
            None
        );
    }

    #[test]
    fn nemotron_counts_match_vllm_0_28_dynamic_resolution_goldens() {
        let dir = tempfile::tempdir().unwrap();
        write_nemotron_omni_configs(dir.path());
        let processor = counter(nemotron::MODEL_TYPE, dir.path());
        for ((w, h), expected) in [
            ((224, 224), 256),
            ((64, 32), 276),
            ((512, 512), 256),
            ((1000, 500), 512),
            ((500, 1000), 512),
            ((1024, 1024), 1024),
            ((1536, 1536), 2304),
            ((1920, 1080), 2040),
        ] {
            assert_eq!(processor.count_tokens(w, h).unwrap(), expected, "{w}x{h}");
        }
        assert_eq!(
            processor
                .count_tokens_for_images(&[(1920, 1080); 3], 4096, 10)
                .unwrap(),
            vec![1344, 1344, 1344]
        );
        assert_eq!(
            processor
                .count_tokens_for_images(&[(1920, 1080); 3], 4096, 0)
                .unwrap(),
            vec![1323, 1323, 1323]
        );
        assert!(
            processor
                .count_tokens_for_images(&[(1920, 1080)], 4096, 4093)
                .is_err()
        );
        assert!(processor.uses_request_context_budget());
        assert_eq!(
            processor.routing_prompt_kind(),
            Some(ImagePromptKind::Nemotron)
        );
    }

    #[test]
    fn nemotron_budget_prompt_matches_vllm_token_input_dummy_text() {
        let dir = tempfile::tempdir().unwrap();
        write_nemotron_omni_configs(dir.path());
        let backend = DmmImageRoutingBackend::try_new(nemotron::MODEL_TYPE, dir.path()).unwrap();

        assert_eq!(
            backend
                .context_budget_prompt("before<image>middle<image>after", 2)
                .unwrap(),
            ""
        );
        assert!(
            backend
                .context_budget_prompt("before<image>after", 2)
                .is_err()
        );
    }

    #[test]
    fn nemotron_rejects_processor_contract_drift() {
        let dir = tempfile::tempdir().unwrap();
        write_nemotron_omni_configs(dir.path());
        let path = dir.path().join("config.json");
        let mut config: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        config["downsample_ratio"] = 0.25.into();
        std::fs::write(path, config.to_string()).unwrap();
        assert!(
            ImageRoutingProcessor::try_new(
                "/models/internal-checkpoint",
                Some(nemotron::MODEL_TYPE),
                dir.path()
            )
            .is_err()
        );
    }

    #[test]
    fn glm_checkpoint_drives_counts_and_placeholder_resolution() {
        let dir = glm5_next_model_dir();
        let processor = counter("glm5_next", dir.path());
        // Pinned HF geometry from frontend-crates' GLM fixture: portrait,
        // landscape, minimum-size upscaling, and an alignment boundary.
        for ((w, h), expected) in [
            ((448, 448), 256),
            ((1024, 768), 1036),
            ((768, 1024), 1036),
            ((1, 1), 16),
            ((13, 15), 20),
        ] {
            assert_eq!(processor.count_tokens(w, h).unwrap(), expected);
        }
        assert_eq!(
            processor.routing_prompt_kind(),
            Some(ImagePromptKind::RepeatedPad)
        );
        assert_eq!(
            resolve_exact_routing_image_token_id("custom-checkpoint", dir.path()),
            Some(154854)
        );

        // Counts must use checkpoint settings, not hardcoded GLM defaults.
        let path = dir.path().join("processor_config.json");
        let mut config: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        config["image_processor"]["max_image_tokens"] = 64.into();
        std::fs::write(path, config.to_string()).unwrap();
        assert_eq!(
            counter("glm5_next", dir.path())
                .count_tokens(448, 448)
                .unwrap(),
            64
        );
    }

    #[test]
    fn glm_count_failures_propagate_through_batch_accounting() {
        let dir = glm5_next_model_dir();
        let processor = counter("glm5_next", dir.path());
        for dimensions in [(0, 448), (448, 0), (u32::MAX, u32::MAX)] {
            assert!(processor.count_tokens(dimensions.0, dimensions.1).is_err());
            assert!(
                processor
                    .count_tokens_for_images(&[(448, 448), dimensions], 4096, 7)
                    .is_err()
            );
        }
    }

    #[test]
    fn glm_layout_rejects_the_video_placeholder() {
        let dir = glm5_next_model_dir();
        let processor = counter("glm5_next", dir.path());
        processor
            .validate_image_prompt(&[7, 154830, 154854, 154831, 8, 154830, 154854, 154831, 9])
            .unwrap();
        assert!(
            processor
                .validate_image_prompt(&[154854, 154855, 154854])
                .is_err()
        );
    }

    #[test]
    fn glm_unsupported_config_disables_the_worker_placeholder() {
        let dir = glm5_next_model_dir();
        let path = dir.path().join("processor_config.json");
        let mut config: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        config["image_processor"]["do_resize"] = false.into();
        std::fs::write(path, config.to_string()).unwrap();
        assert!(
            ImageRoutingProcessor::try_new("custom-checkpoint", Some("glm5_next"), dir.path())
                .is_err()
        );
        assert_eq!(
            resolve_exact_routing_image_token_id("custom-checkpoint", dir.path()),
            None
        );
    }
}
