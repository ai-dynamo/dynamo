// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Image routing counts from the `dynamo-multimodal` family planners.

use std::path::Path;

use anyhow::{Context, Result, bail};
use dynamo_multimodal::models::glm5_next::Glm5NextProcessor;
use dynamo_multimodal::models::kimi_k3::KimiK3Processor;
use dynamo_multimodal::models::qwen_vl::QwenVlProcessor;
use dynamo_multimodal::processor::{MediaMetadata, MmFamilyProcessor};
use dynamo_multimodal::registry::{ProcessorSpec, spec_from_model_dir};

use dynamo_frontend_protocols::TokenIdType;

use super::image::{ImagePromptKind, ImageRoutingBackend};

const QWEN_VL_MODEL_TYPES: &[&str] = &[
    "qwen2_vl",
    "qwen2_5_vl",
    "qwen3_vl",
    "qwen3_vl_moe",
    "qwen3_5",
    "qwen3_5_moe",
];
const KIMI_K3_MODEL_TYPES: &[&str] = &["kimi_k3", "kimi_k31"];
const GLM5_NEXT_MODEL_TYPE: &str = "glm5_next";

pub(super) fn supports_model_type(model_type: &str) -> bool {
    QWEN_VL_MODEL_TYPES.contains(&model_type)
        || KIMI_K3_MODEL_TYPES.contains(&model_type)
        || model_type == GLM5_NEXT_MODEL_TYPE
}

enum Planner {
    QwenVl(Box<QwenVlProcessor>),
    KimiK3(Box<KimiK3Processor>),
    Glm5Next(Box<Glm5NextProcessor>),
}

pub(super) struct DmmImageRoutingBackend {
    planner: Planner,
    image_token_id: TokenIdType,
}

impl DmmImageRoutingBackend {
    pub(super) fn try_new(model_type: &str, model_dir: &Path) -> Result<Self> {
        let spec = spec_from_model_dir(model_dir).with_context(|| {
            format!("mm-routing: failed to resolve the {model_type:?} image planner configuration")
        })?;
        let (planner, image_token_id) = match spec {
            ProcessorSpec::QwenVl(spec) => {
                let id = spec.image_token_id;
                (Planner::QwenVl(Box::new(QwenVlProcessor::new(spec)?)), id)
            }
            ProcessorSpec::KimiK3(spec) => {
                let id = spec.image_token_id;
                (Planner::KimiK3(Box::new(KimiK3Processor::new(spec)?)), id)
            }
            ProcessorSpec::Glm5Next(spec) => {
                let id = spec.image_token_id;
                (
                    Planner::Glm5Next(Box::new(Glm5NextProcessor::new(spec)?)),
                    id,
                )
            }
            _ => bail!(
                "mm-routing: config.json of model_type {model_type:?} resolves to a dynamo-multimodal family that routing does not plan"
            ),
        };
        Ok(Self {
            planner,
            image_token_id: TokenIdType::try_from(image_token_id)
                .context("mm-routing: image token id is negative")?,
        })
    }
}

impl ImageRoutingBackend for DmmImageRoutingBackend {
    fn count_tokens(&self, width: u32, height: u32) -> Result<usize> {
        let image = MediaMetadata::Image { width, height };
        Ok(match &self.planner {
            Planner::QwenVl(processor) => processor.num_media_tokens(&image)?,
            // num_media_tokens also counts the size header that the routing
            // layout encodes itself; the pad run is the plan's token count.
            Planner::KimiK3(processor) => processor.plan(width, height)?.num_tokens,
            Planner::Glm5Next(processor) => processor.num_media_tokens(&image)?,
        })
    }

    fn validate_image_prompt(
        &self,
        token_ids: &[TokenIdType],
        dimensions: &[(u32, u32)],
    ) -> Result<()> {
        let Planner::Glm5Next(processor) = &self.planner else {
            return Ok(());
        };
        let input_ids = token_ids
            .iter()
            .map(|&id| i32::try_from(id))
            .collect::<Result<Vec<_>, _>>()
            .context("mm-routing: GLM prompt token ID exceeds the planner's i32 range")?;
        let media: Vec<_> = dimensions
            .iter()
            .map(|&(width, height)| MediaMetadata::Image { width, height })
            .collect();
        // In particular, refuse the video placeholder: GLM expands video
        // frames with the same image token, which this adapter cannot model.
        processor.layout_from_metadata(&input_ids, &media)?;
        Ok(())
    }

    fn routing_prompt_kind(&self) -> Option<ImagePromptKind> {
        Some(match self.planner {
            Planner::KimiK3(_) => ImagePromptKind::KimiK3,
            // The template already supplies any begin/end delimiters; the
            // planner expands only the image placeholder.
            Planner::QwenVl(_) | Planner::Glm5Next(_) => ImagePromptKind::RepeatedPad,
        })
    }

    fn placeholder_token_id(&self) -> Option<TokenIdType> {
        Some(self.image_token_id)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::mm_routing::image::{ImageRoutingProcessor, resolve_exact_routing_image_token_id};

    fn write_json(dir: &Path, name: &str, value: &serde_json::Value) {
        std::fs::write(dir.join(name), value.to_string()).unwrap();
    }

    // Trimmed checkpoint metadata, shared with the Python binding tests. No
    // tokenizer or weights are needed to resolve the GLM planner.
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

    fn counter(model_type: &str, dir: &Path) -> ImageRoutingProcessor {
        ImageRoutingProcessor::try_new("/models/internal-checkpoint", Some(model_type), dir)
            .unwrap()
    }

    #[test]
    fn qwen_vl_counts_follow_transformers() {
        let dir = qwen3_vl_model_dir();
        let processor = counter("qwen3_vl", dir.path());
        // transformers 5.22.2 on this checkpoint, including thin images past
        // 100:1 and sizes past the pixel bounds.
        for ((w, h), expected) in [
            ((1, 1), 64),
            ((448, 448), 196),
            ((1920, 1080), 2040),
            ((15, 2048), 94),
            ((16, 2048), 91),
            ((4097, 8193), 16290),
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
    fn every_qwen_vl_model_type_counts_like_transformers() {
        // transformers 5.22.2 on Qwen2-VL-7B, Qwen2.5-VL-7B, Qwen3-VL-30B-A3B,
        // Qwen3.5-0.8B and Qwen3.6-35B-A3B.
        let qwen2 = [
            ((1, 1), 4),
            ((448, 448), 256),
            ((1920, 1080), 2691),
            ((15, 2048), 73),
            ((4097, 8193), 16290),
        ];
        let qwen3 = [
            ((1, 1), 64),
            ((448, 448), 196),
            ((1920, 1080), 2040),
            ((15, 2048), 94),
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
            assert!(processor.count_tokens(1, 255).is_err(), "{model_type}");
            assert_eq!(
                resolve_exact_routing_image_token_id("/models/internal-checkpoint", dir.path()),
                Some(image_token_id),
                "{model_type}"
            );
        }
    }

    // The checkpoint's own navit_resize_image (moonshotai/Kimi-K3 f831ab66).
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
    fn glm_layout_rejects_video_mismatches_and_out_of_range_ids() {
        let dir = glm5_next_model_dir();
        let processor = counter("glm5_next", dir.path());
        let dimensions = [(448, 448), (13, 15)];
        processor
            .validate_image_prompt(
                &[7, 154830, 154854, 154831, 8, 154830, 154854, 154831, 9],
                &dimensions,
            )
            .unwrap();
        for ids in [
            vec![154854],
            vec![154854, 154854, 154854],
            vec![154854, 154855, 154854],
            vec![u32::MAX, 154854, 154854],
        ] {
            assert!(processor.validate_image_prompt(&ids, &dimensions).is_err());
        }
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
