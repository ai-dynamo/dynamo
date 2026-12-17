// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Image routing counts from the `dynamo-multimodal` family planners.

use std::{ops::Range, path::Path, sync::Arc};

use anyhow::{Context, Result, bail};
use dynamo_multimodal::MmError;
use dynamo_multimodal::models::glm5_next::{Glm5NextImageSpec, Glm5NextProcessor};
use dynamo_multimodal::models::inkling2::Inkling2Processor;
use dynamo_multimodal::models::kimi_k3::KimiK3Processor;
use dynamo_multimodal::models::kimi_k25::KimiK25Processor;
use dynamo_multimodal::models::nemotron_vl::{
    NemotronVlBudget, NemotronVlProcessor, NemotronVlSpec, NemotronVlTileRule, NemotronVlVideo,
};
use dynamo_multimodal::models::qwen_vl::{QwenVlMedia, QwenVlProcessor};
use dynamo_multimodal::processor::{
    ExpansionPart, MediaMetadata, MmFamilyProcessor, Segment, TextEncoder, TokenLayout,
};
use dynamo_multimodal::registry::{MediaTokenIds, ProcessorSpec, spec_from_model_dir};
use dynamo_multimodal::token_layout::{ExpandedPrompt, apply_layout};

use dynamo_frontend_protocols::TokenIdType;
use dynamo_tokenizers::{EncodeSegment, Encoding, traits::Tokenizer};

use super::image::ImageRoutingRuntime;
use super::{VideoRoutingInput, VideoRoutingReplacement};

enum Planner {
    /// A family that lays out images from their sizes alone.
    Family(Box<dyn MmFamilyProcessor>),
    /// Its layout encodes each image's size with the host tokenizer.
    KimiK3(Box<KimiK3Processor>),
    /// Each request plans with its own context length.
    NemotronVl(Box<NemotronVlProcessor>),
}

/// Maps image dimensions to model-visible token counts with the checkpoint's
/// `dynamo-multimodal` planner. Most planners count each image independently;
/// Nemotron's also consumes request-wide context.
pub struct ImageRoutingProcessor {
    planner: Planner,
    image_token_id: TokenIdType,
    /// Marker ids read from tokenizer.json, which the loaded tokenizer must reproduce.
    markers: Vec<(&'static str, i32)>,
    model_id: String,
}

/// A prompt with each image placeholder replaced by the image's expansion, as
/// `dynamo-multimodal` writes the family's token layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ExpandedImages {
    /// The expanded prompt. Each feature position holds the family's feature id.
    pub(crate) tokens: Vec<TokenIdType>,
    /// The span of each image's expansion in `tokens`, in prompt order. Next
    /// to the feature positions it can hold fixed ids, such as Nemotron's
    /// `<img>` and `</img>`.
    pub(crate) spans: Vec<Range<usize>>,
    /// The runs of feature positions inside each image's span.
    pub(crate) feature_ranges: Vec<Vec<Range<usize>>>,
    /// Whether two placeholders in a row give one unbroken feature run: the
    /// first image ends with features and the next one starts with them.
    pub(crate) merges_feature_runs: bool,
}

impl ExpandedImages {
    /// The expansion of image `index`, with `feature` at each feature position.
    pub(crate) fn image_tokens(&self, index: usize, feature: TokenIdType) -> Vec<TokenIdType> {
        let span = self.spans[index].clone();
        let mut tokens = self.tokens[span.clone()].to_vec();
        for range in &self.feature_ranges[index] {
            tokens[range.start - span.start..range.end - span.start].fill(feature);
        }
        tokens
    }
}

impl ImageRoutingProcessor {
    /// Returns `Err` when `dynamo-multimodal` does not plan the checkpoint's
    /// `model_type` or refuses its configuration files. Callers
    /// should treat the error as "MM-aware routing disabled for this model"
    /// rather than failing the request: the preprocessor logs a warning and
    /// routes by text prefix only.
    ///
    /// Uses sync filesystem I/O. This is intentional: `try_new` is called
    /// once per model during preprocessor construction (a startup-time path
    /// already guarded by sync setup like `PromptFormatter::from_mdc` and
    /// `ModelDeploymentCard::tokenizer`), not from a per-request hot path.
    /// Switching to async would cascade through `OpenAIPreprocessor::new`
    /// and every caller of it.
    pub fn try_new(model_id: &str, model_dir: &Path) -> Result<Self> {
        let spec = spec_from_model_dir(model_dir).with_context(|| {
            format!("mm-routing: no dynamo-multimodal image planner for model_id={model_id:?}")
        })?;
        let token_ids = spec.model_facts()?.token_ids;
        let image_token_id = TokenIdType::try_from(token_ids.image)
            .context("mm-routing: image token id is negative")?;
        let markers = match &spec {
            ProcessorSpec::NemotronVl(spec) if is_nano_omni_vllm(spec) => {
                nemotron_markers(&token_ids)?.to_vec()
            }
            _ => Vec::new(),
        };
        let planner = match spec {
            ProcessorSpec::QwenVl(spec) => Planner::Family(Box::new(QwenVlProcessor::new(spec)?)),
            ProcessorSpec::KimiK3(spec) => Planner::KimiK3(Box::new(KimiK3Processor::new(spec)?)),
            ProcessorSpec::KimiK25(spec) => Planner::Family(Box::new(KimiK25Processor::new(spec)?)),
            // The pixel knobs of a full checkpoint select Glm5NextImage; routing needs only its planner.
            ProcessorSpec::Glm5Next(spec)
            | ProcessorSpec::Glm5NextImage(Glm5NextImageSpec { planner: spec, .. }) => {
                Planner::Family(Box::new(Glm5NextProcessor::new(spec)?))
            }
            ProcessorSpec::NemotronVl(spec) if is_nano_omni_vllm(&spec) => {
                Planner::NemotronVl(Box::new(NemotronVlProcessor::new(spec)?))
            }
            ProcessorSpec::Inkling2(spec) => {
                Planner::Family(Box::new(Inkling2Processor::new(spec)?))
            }
            _ => bail!(
                "mm-routing: model_id={model_id:?} resolves to a dynamo-multimodal family that routing does not plan"
            ),
        };
        Ok(Self {
            planner,
            image_token_id,
            markers,
            model_id: model_id.to_string(),
        })
    }

    /// Construct a processor and validate that its exact-routing contract is
    /// supported by the active backend runtime.
    pub(crate) fn try_new_for_runtime(
        model_id: &str,
        model_dir: &Path,
        runtime: ImageRoutingRuntime,
    ) -> Result<Self> {
        let processor = Self::try_new(model_id, model_dir)?;
        anyhow::ensure!(
            !matches!(processor.planner, Planner::NemotronVl(_))
                || runtime == ImageRoutingRuntime::VllmNativeGenerate,
            "Nemotron image routing requires the vLLM native Generate runtime"
        );
        Ok(processor)
    }

    /// Count one image. Unsupported geometry must disable exact routing;
    /// callers must not substitute a zero or approximate count on failure.
    pub fn count_tokens(&self, width: u32, height: u32) -> Result<usize> {
        let image = MediaMetadata::Image { width, height };
        Ok(match &self.planner {
            Planner::Family(processor) => processor.num_media_tokens(&image)?,
            // The pad run alone: the size header is text.
            Planner::KimiK3(processor) => processor.plan(width, height)?.num_tokens,
            // One image outside a request has no context budget.
            Planner::NemotronVl(_) => {
                self.count_tokens_for_images(&[(width, height)], u32::MAX as usize)?[0]
            }
        })
    }

    /// Return backend-exact image counts for one request. Nemotron shares the
    /// context budget across the image batch; other families count each image
    /// independently.
    pub fn count_tokens_for_images(
        &self,
        dimensions: &[(u32, u32)],
        max_model_len: usize,
    ) -> Result<Vec<usize>> {
        let Planner::NemotronVl(processor) = &self.planner else {
            return dimensions
                .iter()
                .map(|&(width, height)| self.count_tokens(width, height))
                .collect();
        };
        if dimensions.is_empty() {
            return Ok(Vec::new());
        }
        Ok(processor
            .plan_images_with_context(&[], dimensions, nemotron_context(max_model_len)?)?
            .into_iter()
            .map(|plan| plan.num_image_tokens as usize)
            .collect())
    }

    /// Whether exact counting needs a request-wide context budget, as opposed
    /// to only the independent image dimensions.
    pub fn uses_request_context_budget(&self) -> bool {
        matches!(self.planner, Planner::NemotronVl(_))
    }

    /// `input_ids` with each image placeholder expanded, in prompt order, by
    /// the family's token layout. `tokenizer` encodes the text of an expansion.
    pub(crate) fn expand_images(
        &self,
        input_ids: &[TokenIdType],
        dimensions: &[(u32, u32)],
        max_model_len: usize,
        tokenizer: &dyn Tokenizer,
    ) -> Result<ExpandedImages> {
        let ids = input_ids
            .iter()
            .map(|&id| i32::try_from(id))
            .collect::<Result<Vec<_>, _>>()
            .context("mm-routing: prompt token id exceeds i32")?;
        let media: Vec<_> = dimensions
            .iter()
            .map(|&(width, height)| MediaMetadata::Image { width, height })
            .collect();
        let layout = match &self.planner {
            Planner::Family(processor) => processor.layout_from_metadata(&ids, &media)?,
            Planner::KimiK3(processor) => {
                processor.layout_from_metadata_with_text(&ids, &media, &ControlText(tokenizer))?
            }
            Planner::NemotronVl(processor) => {
                processor.layout_with_context(&ids, &media, nemotron_context(max_model_len)?)?
            }
        };
        let images: Vec<_> = layout
            .segments
            .iter()
            .filter_map(|segment| match segment {
                Segment::Media { src, expansion, .. } => Some((src, expansion)),
                Segment::Text(_) => None,
            })
            .collect();
        anyhow::ensure!(
            images.len() == dimensions.len(),
            "mm-routing: image layout holds {} images, expected {}",
            images.len(),
            dimensions.len()
        );
        let is_features =
            |part: Option<&ExpansionPart>| matches!(part, Some(ExpansionPart::Feature { .. }));
        let merges_feature_runs = images.windows(2).any(|pair| {
            let ((first_src, first), (next_src, next)) = (pair[0], pair[1]);
            first_src.end == next_src.start
                && is_features(first.last())
                && is_features(next.first())
        });
        let expanded = apply_token_layout(&ids, &layout)?;
        let tokens = (expanded.input_ids.iter())
            .map(|&id| TokenIdType::try_from(id))
            .collect::<Result<Vec<_>, _>>()
            .context("mm-routing: image layout token id is negative")?;
        Ok(ExpandedImages {
            tokens,
            spans: (expanded.offsets.iter())
                .map(|&(start, end)| start as usize..end as usize + 1)
                .collect(),
            feature_ranges: (expanded.feature_ranges.iter())
                .map(|ranges| {
                    (ranges.iter())
                        .map(|range| range.start as usize..range.end as usize)
                        .collect()
                })
                .collect(),
            merges_feature_runs,
        })
    }

    /// Checks the marker ids, and lays out one image when the family's prompt
    /// prints the image size, so a tokenizer that disagrees fails at startup.
    pub(crate) fn check_tokenizer(&self, tokenizer: &dyn Tokenizer) -> Result<()> {
        check_markers(&self.markers, tokenizer)?;
        if matches!(self.planner, Planner::KimiK3(_)) {
            self.expand_images(&[self.image_token_id], &[(224, 224)], usize::MAX, tokenizer)?;
        }
        Ok(())
    }

    /// Whether the worker's KV events give the image hash to a block that holds
    /// only fixed tokens of the image's expansion, such as Nemotron's </img>.
    pub(crate) fn tags_fixed_token_blocks(&self) -> bool {
        match &self.planner {
            Planner::NemotronVl(_) => true,
            // Not checked against engine KV events yet. Gemma 4, Pixtral and
            // Llama 4 family expansions also hold fixed tokens.
            Planner::Family(_) | Planner::KimiK3(_) => false,
        }
    }

    pub(crate) fn supports_generate_image_routing(&self) -> bool {
        match &self.planner {
            Planner::Family(_) => true,
            // Generate sends no MM metadata for blocks that hold only structural tokens, and
            // vLLM can reuse a cached Nemotron image planned under another context budget.
            Planner::KimiK3(_) | Planner::NemotronVl(_) => false,
        }
    }

    /// The chat-template image placeholder.
    pub(crate) fn placeholder_token_id(&self) -> TokenIdType {
        self.image_token_id
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }
}

/// vLLM's native Generate path plans images with dummy "<image>" text, which
/// Nemotron strips, so the image batch gets the whole context.
fn nemotron_context(max_model_len: usize) -> Result<u32> {
    u32::try_from(max_model_len).context("Nemotron context length exceeds u32")
}

/// Whether `spec` is Nemotron 3 Nano Omni as vLLM serves it, the only Nemotron
/// profile that routing plans. `dynamo-multimodal` resolves that checkpoint to
/// the strict request budget. Nemotron 3.5 Super VL resolves to the same spec
/// type with a per-image budget, and routing refuses it.
///
/// The spec does not name its checkpoint, so this reads two rule fields. That
/// is exact at `dynamo-multimodal` 0.2.55, where `spec_from_model_dir` gives
/// `closest_patch` with `strict` to Nano Omni only. It is not a contract of
/// the crate: a release that resolves another checkpoint to this pair, or
/// Nano Omni to another pair, changes what routing plans without a compile
/// error. Read both Nemotron resolvers again at each crate bump. The tests
/// fail if Nano Omni stops passing or Super VL starts to
/// (`nemotron_super_vl_stays_refused`); no test can cover a checkpoint that a
/// later release adds.
fn is_nano_omni_vllm(spec: &NemotronVlSpec) -> bool {
    spec.tile_rule == NemotronVlTileRule::ClosestPatch
        && spec.request_budget == NemotronVlBudget::Strict
}

/// dynamo-multimodal reads these ids from tokenizer.json's added_tokens, but the
/// tokenizers library keeps the vocab id when the two disagree.
fn nemotron_markers(token_ids: &MediaTokenIds) -> Result<[(&'static str, i32); 3]> {
    let (Some(image_start), Some(image_end)) = (token_ids.image_start, token_ids.image_end) else {
        bail!("mm-routing: dynamo-multimodal names no <img> and </img> ids for this checkpoint");
    };
    Ok([
        ("<image>", token_ids.image),
        ("<img>", image_start),
        ("</img>", image_end),
    ])
}

fn check_markers(markers: &[(&str, i32)], tokenizer: &dyn Tokenizer) -> Result<()> {
    for &(text, id) in markers {
        let encoding = tokenizer.encode(text)?;
        let ids = encoding.token_ids();
        anyhow::ensure!(
            TokenIdType::try_from(id).is_ok_and(|id| ids == [id]),
            "mm-routing: the tokenizer encodes {text:?} as {ids:?}, but tokenizer.json declares {id}"
        );
    }
    Ok(())
}

/// Writes `layout` over `ids` with `dynamo-multimodal`'s `apply_layout`. The
/// layout itself gives each item's feature count, and no token limit is set.
///
/// Three inputs that the writer before `apply_layout` wrote out now give an
/// error, and the request then gets text-prefix routing only:
/// - A media item that expands to zero tokens. `apply_layout` refuses it; the
///   old writer wrote nothing in its place.
/// - A negative id in a video expansion. `layout_tokens` refuses it; the old
///   writer wrapped it to a large `u32`.
/// - An expanded prompt of more than `u32::MAX` tokens. `apply_layout` keeps
///   positions in `u32`; the old writer counted in `usize`.
///
/// No routed family gives any of the three today. Each planner gives a valid
/// image at least one token or wraps it in markers, the ids come from
/// validated spec fields and from the tokenizer, and a prompt of that length
/// is more than 16 GiB of token ids. Check the first two again when a family
/// is added or a `dynamo-multimodal` bump changes a layout.
fn apply_token_layout(ids: &[i32], layout: &TokenLayout) -> Result<ExpandedPrompt> {
    let feature_counts: Vec<usize> = layout
        .segments
        .iter()
        .filter_map(|segment| match segment {
            Segment::Media { expansion, .. } => {
                Some(expansion.iter().fold(0usize, |total, part| match part {
                    ExpansionPart::Feature { n, .. } => total.saturating_add(*n),
                    _ => total,
                }))
            }
            Segment::Text(_) => None,
        })
        .collect();
    Ok(apply_layout(ids, layout, &feature_counts, usize::MAX)?)
}

/// Kimi-K3's size header: each control token in it encodes to its id.
struct ControlText<'a>(&'a dyn Tokenizer);

impl TextEncoder for ControlText<'_> {
    fn encode(&self, text: &str) -> dynamo_multimodal::Result<Vec<i32>> {
        text_ids(
            self.0.encode_segments(&[EncodeSegment::new(text, true)]),
            text,
        )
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
    pub(super) fn try_new(model_dir: &Path) -> Result<Self> {
        let ProcessorSpec::QwenVl(spec) = spec_from_model_dir(model_dir)
            .context("mm-routing: failed to resolve the Qwen video processor configuration")?
        else {
            bail!("mm-routing: config.json does not resolve to a Qwen-VL processor");
        };
        // The three ids come from the video spec, which is what the crate's
        // own video expansion reads. The id table of `model_facts` documents
        // `image_start` and `image_end` for images only, so it is not a
        // contract for the wrappers of a video.
        let video = spec.video.as_ref().context(
            "mm-routing: dynamo-multimodal resolves no Qwen video processor for this checkpoint",
        )?;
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
        layout_tokens(self.video_token_id as i32, &layout)
    }
}

/// vLLM's video expansion for Nemotron 3 Nano Omni, fit to the chat template.
pub(super) struct DmmNemotronVideo {
    processor: Box<NemotronVlProcessor>,
    image_token_id: TokenIdType,
    /// The chat template's `<video>` and the newline after it.
    target_tokens: Vec<TokenIdType>,
    tokenizer: Arc<dyn Tokenizer>,
}

impl DmmNemotronVideo {
    /// `pruning_rate` is the worker's `--video-pruning-rate`.
    pub(super) fn try_new(
        model_dir: &Path,
        tokenizer: Arc<dyn Tokenizer>,
        pruning_rate: f64,
    ) -> Result<Self> {
        let spec = spec_from_model_dir(model_dir)
            .context("mm-routing: failed to resolve the Nemotron video processor configuration")?;
        let token_ids = spec.model_facts().map(|facts| facts.token_ids);
        let ProcessorSpec::NemotronVl(mut spec) = spec else {
            bail!("mm-routing: config.json does not resolve to a Nemotron Nano Omni processor");
        };
        anyhow::ensure!(
            is_nano_omni_vllm(&spec),
            "mm-routing: config.json does not resolve to a Nemotron Nano Omni processor"
        );
        let token_ids = token_ids?;
        check_markers(&nemotron_markers(&token_ids)?, tokenizer.as_ref())?;
        let video = spec.video.as_mut().context(
            "mm-routing: dynamo-multimodal resolves no Nemotron video processor for this checkpoint",
        )?;
        video.pruning_rate = pruning_rate;
        let encode = |text: &str| -> Result<Vec<TokenIdType>> {
            let ids = tokenizer.encode(text)?.token_ids().to_vec();
            anyhow::ensure!(
                !ids.is_empty(),
                "mm-routing: Nemotron {text:?} tokenized to an empty sequence"
            );
            Ok(ids)
        };
        // Transformers' multimodal chat normalization emits each media marker
        // followed by a newline. `<video>` is not an atomic Nemotron token, so
        // that boundary changes its final token ID and is part of the target.
        let target_tokens = encode(&format!("{}\n", video.placeholder))?;
        Ok(Self {
            image_token_id: TokenIdType::try_from(token_ids.image)
                .context("mm-routing: Nemotron image token id is negative")?,
            processor: Box::new(NemotronVlProcessor::new(spec)?),
            target_tokens,
            tokenizer,
        })
    }

    pub(super) fn build_replacement(
        &self,
        input: &VideoRoutingInput<'_>,
    ) -> Result<VideoRoutingReplacement> {
        let video = [NemotronVlVideo {
            width: input.width,
            height: input.height,
            frame_indices: input.frame_indices()?,
            fps: input.source_fps,
        }];
        let text = TokenizerText(self.tokenizer.as_ref());
        // vLLM writes the video's replacement text into the prompt and encodes
        // the prompt again, so the newline after `<video>` takes the ids it has
        // next to that text. `rewrite_video_prompt` gives those ids, with a
        // marker where the video goes.
        let target = (self.target_tokens.iter())
            .map(|&id| i32::try_from(id))
            .collect::<Result<Vec<_>, _>>()
            .context("mm-routing: Nemotron video target token id exceeds i32")?;
        let prompt = self
            .processor
            .rewrite_video_prompt(&target, &video, &text)?;
        let layout = self.processor.video_layout(&prompt, &video, &text)?;
        let replacement_tokens = (apply_token_layout(&prompt, &layout)?.input_ids.into_iter())
            .map(TokenIdType::try_from)
            .collect::<Result<_, _>>()
            .context("mm-routing: video layout token id is negative")?;
        Ok(VideoRoutingReplacement {
            placeholder_token_id: self.image_token_id,
            // vLLM expands both Nemotron images and videos with <image>. Keep
            // the existing image-run event normalizer for mixed-version safety.
            event_video_token_id: None,
            target_tokens: self.target_tokens.clone(),
            replacement_tokens,
        })
    }
}

/// The tokens of `layout`, whose prompt is the one video `placeholder`.
fn layout_tokens(placeholder: i32, layout: &TokenLayout) -> Result<Vec<TokenIdType>> {
    anyhow::ensure!(
        (layout.segments.iter()).all(|segment| matches!(segment, Segment::Media { .. })),
        "mm-routing: video layout holds text outside the placeholder"
    );
    let expanded = apply_token_layout(&[placeholder], layout)?;
    (expanded.input_ids.into_iter())
        .map(TokenIdType::try_from)
        .collect::<Result<_, _>>()
        .context("mm-routing: video layout token id is negative")
}

struct TokenizerText<'a>(&'a dyn Tokenizer);

impl TextEncoder for TokenizerText<'_> {
    fn encode(&self, text: &str) -> dynamo_multimodal::Result<Vec<i32>> {
        text_ids(self.0.encode(text), text)
    }

    /// The text of `ids`, special tokens kept, which a prompt rewrite splits
    /// at the video placeholder.
    fn decode(&self, ids: &[i32]) -> dynamo_multimodal::Result<String> {
        use dynamo_tokenizers::traits::DecodeResult;

        let ids = (ids.iter())
            .map(|&id| TokenIdType::try_from(id))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| MmError::invalid_input("mm-routing: cannot decode a negative token id"))?;
        match self.0.decode(&ids, false) {
            Ok(DecodeResult::Complete(text)) => Ok(text),
            Ok(DecodeResult::Partial(_)) => Err(MmError::invalid_input(
                "mm-routing: the prompt tokens end inside a character",
            )),
            Err(error) => Err(MmError::invalid_input(format!(
                "mm-routing: failed to decode prompt tokens: {error}"
            ))),
        }
    }
}

fn text_ids(encoding: anyhow::Result<Encoding>, text: &str) -> dynamo_multimodal::Result<Vec<i32>> {
    let encoding = encoding.map_err(|error| {
        MmError::invalid_input(format!("mm-routing: failed to tokenize {text:?}: {error}"))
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

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::mm_routing::image::resolve_exact_routing_image_token_id;
    use crate::{
        ImageRoutingInputs, MmImageEntry, MmRoutingEntry, OpenAIPreprocessor,
        RoutingImageDimensionPolicy,
    };
    use dynamo_model_card::checked_file::CheckedFile;
    use dynamo_model_card::model_card::{ModelDeploymentCard, ModelInfoType};
    use dynamo_tokenizers::traits::DecodeResult;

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
                "architectures": ["NemotronH_Nano_Omni_Reasoning_V3"],
                "model_type": "NemotronH_Nano_Omni_Reasoning_V3",
                "patch_size": 16,
                "downsample_ratio": 0.5,
                "norm_mean": [0.48145466, 0.4578275, 0.40821073],
                "norm_std": [0.26862954, 0.26130258, 0.27577711],
                "img_context_token": "<image>",
                "img_context_token_id": 18,
                "img_start_token": "<img>",
                "img_end_token": "</img>",
                "llm_config": {"max_position_embeddings": 262144},
                "vision_config": {
                    "args": {
                        "min_num_patches": 1024,
                        "max_num_patches": 13312
                    },
                    "video_target_num_patches": 1024,
                    "video_maintain_aspect_ratio": true,
                    "video_temporal_patch_size": 2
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
                {"id": 18, "content": "<image>"},
                {"id": 19, "content": "<img>"},
                {"id": 20, "content": "</img>"}
            ]}),
        );
    }

    /// Trimmed from nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16: the
    /// checkpoint's `preprocessor_config.json`, and the parts of `config.json`
    /// and `tokenizer.json` that `dynamo-multimodal` reads.
    fn write_nemotron_super_vl_configs(dir: &Path) {
        write_json(
            dir,
            "config.json",
            &serde_json::json!({
                "architectures": ["NemotronH_Omni_Reasoning_V3"],
                "model_type": "nemotron_h_omni",
                "downsample_ratio": 0.5,
                "force_image_size": 512,
                "img_context_token": "<image>",
                "img_context_token_id": 18,
                "norm_mean": [0.48145466, 0.4578275, 0.40821073],
                "norm_std": [0.26862954, 0.26130258, 0.27577711],
                "patch_size": 16,
                "video_context_token": "<video>",
                "vision_config": {
                    "image_size": 224,
                    "max_num_patches": 13312,
                    "min_num_patches": 1024,
                    "patch_size": 16,
                    "video_temporal_patch_size": 2
                }
            }),
        );
        write_json(
            dir,
            "preprocessor_config.json",
            &serde_json::json!({
                "downsample_ratio": 0.5,
                "image_processor_type": "NemotronH_Omni_Reasoning_V3ImageProcessor",
                "max_model_len": 16384,
                "max_num_patches": 13312,
                "min_num_patches": 1024,
                "norm_mean": [0.48145466, 0.4578275, 0.40821073],
                "norm_std": [0.26862954, 0.26130258, 0.27577711],
                "patch_size": 16,
                "rescale_factor": 0.00392156862745098_f64,
                "video_maintain_aspect_ratio": true,
                "video_target_num_patches": 1024
            }),
        );
        write_json(
            dir,
            "tokenizer.json",
            &serde_json::json!({
                "added_tokens": [
                    {"id": 18, "content": "<image>"},
                    {"id": 19, "content": "<img>"},
                    {"id": 20, "content": "</img>"}
                ],
                "model": {"type": "BPE"}
            }),
        );
    }

    /// Encodes plain text byte by byte at 1000 + byte. A segment that allows
    /// special tokens also reads the Kimi-K3 and Nemotron control tokens.
    pub(crate) struct RoutingTestTokenizer;

    impl dynamo_tokenizers::traits::Encoder for RoutingTestTokenizer {
        fn encode(&self, input: &str) -> anyhow::Result<Encoding> {
            self.encode_segments(&[EncodeSegment::new(input, false)])
        }

        fn encode_batch(&self, inputs: &[&str]) -> anyhow::Result<Vec<Encoding>> {
            inputs.iter().map(|input| self.encode(input)).collect()
        }

        fn encode_segments(&self, segments: &[EncodeSegment<'_>]) -> anyhow::Result<Encoding> {
            const CONTROLS: [(&str, u32); 6] = [
                ("<|media_begin|>", 163602),
                ("<|media_content|>", 163603),
                ("<|media_end|>", 163604),
                ("<image>", 18),
                ("<img>", 19),
                ("</img>", 20),
            ];
            let mut ids = Vec::new();
            for segment in segments {
                let mut rest = segment.text;
                while !rest.is_empty() {
                    let control = CONTROLS
                        .iter()
                        .find(|(token, _)| segment.allow_special && rest.starts_with(token));
                    let (id, len) = match control {
                        Some(&(token, id)) => (id, token.len()),
                        None => (1000 + u32::from(rest.as_bytes()[0]), 1),
                    };
                    ids.push(id);
                    rest = &rest[len..];
                }
            }
            Ok(Encoding::Sp(ids))
        }
    }

    impl dynamo_tokenizers::traits::Decoder for RoutingTestTokenizer {
        fn decode(
            &self,
            _token_ids: &[u32],
            _skip_special_tokens: bool,
        ) -> anyhow::Result<dynamo_tokenizers::traits::DecodeResult> {
            Ok(dynamo_tokenizers::traits::DecodeResult::Complete(
                String::new(),
            ))
        }
    }

    impl Tokenizer for RoutingTestTokenizer {}

    fn counter(dir: &Path) -> ImageRoutingProcessor {
        ImageRoutingProcessor::try_new("/models/internal-checkpoint", dir).unwrap()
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
            let processor = counter(dir.path());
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
                resolve_exact_routing_image_token_id("/models/internal-checkpoint", dir.path()),
                Some(image_token_id),
                "{model_type}"
            );
        }
    }

    #[test]
    fn qwen4_model_types_take_the_planner_dmm_resolves() {
        // No Dynamo allowlist: dynamo-multimodal plans these with the
        // checkpoint's Qwen3-VL image processor.
        for model_type in ["qwen4_exp", "qwen4_moe"] {
            let dir = qwen_vl_model_dir(model_type, 151655, &qwen3_vl_preprocessor());
            let processor = counter(dir.path());
            assert_eq!(
                processor.count_tokens(1920, 1080).unwrap(),
                2040,
                "{model_type}"
            );
            assert_eq!(
                resolve_exact_routing_image_token_id("/models/internal-checkpoint", dir.path()),
                Some(151655),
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
        for model_type in ["kimi_k3", "kimi_k31"] {
            let dir = kimi_k3_model_dir(model_type);
            let processor = counter(dir.path());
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
        let processor = counter(dir.path());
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
        let processor = counter(dir.path());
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
        assert!(ImageRoutingProcessor::try_new("/models/internal-checkpoint", dir.path()).is_err());
        assert_eq!(
            resolve_exact_routing_image_token_id("/models/internal-checkpoint", dir.path()),
            None
        );
    }

    #[test]
    fn glm_checkpoint_drives_counts_and_placeholder_resolution() {
        let dir = glm5_next_model_dir();
        let processor = counter(dir.path());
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
            resolve_exact_routing_image_token_id("custom-checkpoint", dir.path()),
            Some(154854)
        );

        // Counts must use checkpoint settings, not hardcoded GLM defaults.
        let path = dir.path().join("processor_config.json");
        let mut config: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        config["image_processor"]["max_image_tokens"] = 64.into();
        std::fs::write(path, config.to_string()).unwrap();
        assert_eq!(counter(dir.path()).count_tokens(448, 448).unwrap(), 64);
    }

    #[test]
    fn glm_count_failures_propagate_through_batch_accounting() {
        let dir = glm5_next_model_dir();
        let processor = counter(dir.path());
        for dimensions in [(0, 448), (448, 0), (u32::MAX, u32::MAX)] {
            assert!(processor.count_tokens(dimensions.0, dimensions.1).is_err());
            assert!(
                processor
                    .count_tokens_for_images(&[(448, 448), dimensions], 4096)
                    .is_err()
            );
        }
    }

    #[test]
    fn image_expansions_follow_each_planner_layout() {
        let nemotron = tempfile::tempdir().unwrap();
        write_nemotron_omni_configs(nemotron.path());
        let (qwen, kimi, glm) = (
            qwen3_vl_model_dir(),
            kimi_k25_model_dir(),
            glm5_next_model_dir(),
        );
        let sizes = [(1, 1), (13, 15), (448, 448), (1024, 768), (1920, 1080)];
        for (dir, placeholder, wrappers) in [
            (qwen.path(), 151655, None),
            (kimi.path(), 163605, None),
            (glm.path(), 154854, None),
            (nemotron.path(), 18, Some((19, 20))),
        ] {
            let processor = counter(dir);
            for pair in sizes.windows(2) {
                let expansion = processor
                    .expand_images(
                        &[7, placeholder, 8, placeholder, 9],
                        pair,
                        16384,
                        &RoutingTestTokenizer,
                    )
                    .unwrap();
                // Each image is its feature run, inside the wrappers if the
                // family has them.
                let mut expected = ExpandedImages {
                    tokens: vec![7],
                    spans: Vec::new(),
                    feature_ranges: Vec::new(),
                    merges_feature_runs: false,
                };
                let counts = processor.count_tokens_for_images(pair, 16384).unwrap();
                for (n, text) in counts.into_iter().zip([8, 9]) {
                    let start = expected.tokens.len();
                    expected.tokens.extend(wrappers.map(|(start, _)| start));
                    let features = expected.tokens.len()..expected.tokens.len() + n;
                    expected.tokens.extend(std::iter::repeat_n(placeholder, n));
                    expected.tokens.extend(wrappers.map(|(_, end)| end));
                    expected.spans.push(start..expected.tokens.len());
                    expected.feature_ranges.push(vec![features]);
                    expected.tokens.push(text);
                }
                assert_eq!(expansion, expected, "{} {pair:?}", dir.display());
            }
            assert!(
                processor
                    .expand_images(&[7, 8], &sizes[..1], 16384, &RoutingTestTokenizer)
                    .is_err()
            );
        }
    }

    /// One number for a routing token sequence, so a test can pin it.
    fn routing_digest(tokens: &[TokenIdType]) -> u64 {
        let bytes: Vec<u8> = tokens.iter().flat_map(|id| id.to_le_bytes()).collect();
        xxhash_rust::xxh3::xxh3_64(&bytes)
    }

    const PARITY_SIZES: [(u32, u32); 3] = [(1920, 1080), (448, 448), (13, 15)];

    fn parity_images(count: usize) -> Vec<MmImageEntry> {
        (0..count)
            .map(|image| MmImageEntry {
                mm_hash: 0x1234_5678_9abc_def0 + 0x1111 * image as u64,
                width: PARITY_SIZES[image].0,
                height: PARITY_SIZES[image].1,
            })
            .collect()
    }

    /// The routing tokens of an image-only request: their length and digest.
    fn parity_expand(
        counter: &ImageRoutingProcessor,
        placeholder: TokenIdType,
        prepend_bos: Option<TokenIdType>,
        images: &[MmImageEntry],
        prompt: &[TokenIdType],
    ) -> Option<(usize, u64)> {
        let (tokens, expanded_prompt_len, block_infos) = ImageRoutingInputs {
            tokenizer: &RoutingTestTokenizer,
            counter,
            image_token_id: placeholder,
            prepend_bos,
            context_length: 16384,
            block_size: 16,
            dimension_policy: RoutingImageDimensionPolicy::Encoded,
            // The pins are the plain expansion. The tagging of blocks that
            // hold only an image's fixed tokens has its own tests.
            track_fixed_tokens: false,
        }
        .expand(images, prompt)?;
        assert!(block_infos.is_empty());
        assert_eq!(expanded_prompt_len, tokens.len());
        Some((tokens.len(), routing_digest(&tokens)))
    }

    /// Pins the routing tokens that the image writer gives each routed family
    /// for one, two and three images, with and without a BOS id. The values
    /// were recorded from the writer that this crate had before it took
    /// `dynamo-multimodal`'s `apply_layout`, so a change here changes routing.
    #[test]
    fn image_routing_tokens_are_pinned_for_each_family() {
        let nemotron = tempfile::tempdir().unwrap();
        write_nemotron_omni_configs(nemotron.path());
        let (qwen, kimi_k25, kimi_k3, glm, inkling2) = (
            qwen3_vl_model_dir(),
            kimi_k25_model_dir(),
            kimi_k3_model_dir("kimi_k3"),
            glm5_next_model_dir(),
            inkling2_model_dir("inkling2_loop", false),
        );
        type Pinned = [Option<(usize, u64)>; 8];
        let cases: [(&str, &Path, TokenIdType, Pinned); 6] = [
            (
                "qwen3_vl",
                qwen.path(),
                151655,
                [
                    Some((2042, 0x1a89984c031cbd8e)),
                    Some((2043, 0x557a136351df0d2c)),
                    Some((2239, 0x6c8cafd75b8652dc)),
                    Some((2240, 0x4d5d50aa2d7c73a0)),
                    Some((2312, 0x1ec6cd18913a8559)),
                    Some((2313, 0xb46bba68171dfadc)),
                    None,
                    None,
                ],
            ),
            (
                "kimi_k25",
                kimi_k25.path(),
                163605,
                [
                    Some((2693, 0xa45c3a7430e96f5)),
                    Some((2694, 0x88bd4ae626d747cc)),
                    Some((2950, 0xefbbd215abc54ea0)),
                    Some((2951, 0xfc016488cc7b5b4)),
                    Some((2952, 0x3c7eea2e56758c7b)),
                    Some((2953, 0xc11f2fca1d47420)),
                    None,
                    None,
                ],
            ),
            (
                "kimi_k3",
                kimi_k3.path(),
                163605,
                [
                    Some((2711, 0x6515a7a47a44ebb3)),
                    Some((2712, 0x290685484115c2ab)),
                    Some((2984, 0xae46409e71b1c143)),
                    Some((2985, 0xec1ce641734aeaeb)),
                    Some((3000, 0x40390929aad64188)),
                    Some((3001, 0xce3e3f840b8104a)),
                    Some((2983, 0x48cf13a21d0be1b8)),
                    Some((2984, 0x6cc59d6f6711a4ff)),
                ],
            ),
            (
                "glm5_next",
                glm.path(),
                154854,
                [
                    Some((2693, 0xa45c3a7430e96f5)),
                    Some((2694, 0x88bd4ae626d747cc)),
                    Some((2950, 0xefbbd215abc54ea0)),
                    Some((2951, 0xfc016488cc7b5b4)),
                    Some((2971, 0xa04c648464d4ae67)),
                    Some((2972, 0x79770c178d94f07b)),
                    None,
                    None,
                ],
            ),
            (
                "nemotron_nano_omni",
                nemotron.path(),
                18,
                [
                    Some((2044, 0x19a5613ad211f68f)),
                    Some((2045, 0x69167aed10b86b9)),
                    Some((2303, 0x1fb267668308593e)),
                    Some((2304, 0xb62cce7c8380c837)),
                    Some((2562, 0x775f38b648ea56f5)),
                    Some((2563, 0xb45c2df3472fd404)),
                    Some((2302, 0x7007950c7717e0df)),
                    Some((2303, 0x86d4ea288703fee)),
                ],
            ),
            (
                "inkling2",
                inkling2.path(),
                200054,
                [
                    Some((1298, 0x27571e0c73e1ce4)),
                    Some((1299, 0xd63987e985ce89e7)),
                    Some((1443, 0x821f2d47a8a72f2c)),
                    Some((1444, 0x53f21f3e76dc5a65)),
                    Some((1445, 0xec9bb756ca035ac3)),
                    Some((1446, 0xc301749f42b6cd56)),
                    None,
                    None,
                ],
            ),
        ];
        for (name, dir, placeholder, pinned) in cases {
            let counter = counter(dir);
            let mut routed = Vec::new();
            for count in 1..=3 {
                // 7 <image> 8 <image> 9 <image> 10
                let mut prompt = vec![7];
                for image in 0..count {
                    prompt.extend([placeholder, 8 + image as TokenIdType]);
                }
                for prepend_bos in [None, Some(1)] {
                    routed.push(parity_expand(
                        &counter,
                        placeholder,
                        prepend_bos,
                        &parity_images(count),
                        &prompt,
                    ));
                }
            }
            // Two placeholders in a row. A family whose images are bare feature
            // runs is refused; one that wraps each image is routed.
            for prepend_bos in [None, Some(1)] {
                routed.push(parity_expand(
                    &counter,
                    placeholder,
                    prepend_bos,
                    &parity_images(2),
                    &[7, placeholder, placeholder, 8],
                ));
            }
            assert_eq!(routed, pinned, "{name}");
        }
    }

    /// As `image_routing_tokens_are_pinned_for_each_family`, for a request that
    /// also holds a video: each image is then a tracked replacement. Kimi-K3 is
    /// the family here whose image holds fixed ids around its feature run (the
    /// size header before it, `<|media_end|>` after it), so its replacement is
    /// more than the features. Nemotron is absent: a request that mixes its
    /// images with a video gets no exact routing.
    #[test]
    fn mixed_media_routing_tokens_are_pinned_for_each_family() {
        let (qwen, kimi_k25, kimi_k3, glm, inkling2) = (
            qwen3_vl_model_dir(),
            kimi_k25_model_dir(),
            kimi_k3_model_dir("kimi_k3"),
            glm5_next_model_dir(),
            inkling2_model_dir("inkling2_loop", false),
        );
        type Pinned = [Option<(usize, u64, usize)>; 2];
        let cases: [(&str, &Path, TokenIdType, Pinned); 5] = [
            (
                "qwen3_vl",
                qwen.path(),
                151655,
                [
                    Some((2246, 0xcc2f64da3463664d, 0)),
                    Some((2247, 0x4f4d5c92710832a2, 1)),
                ],
            ),
            (
                "kimi_k25",
                kimi_k25.path(),
                163605,
                [
                    Some((2957, 0x1168b92345684da6, 0)),
                    Some((2958, 0xef2fbb35aa194be, 0)),
                ],
            ),
            (
                "kimi_k3",
                kimi_k3.path(),
                163605,
                [
                    Some((2991, 0xeedadb6b51e19723, 2)),
                    Some((2992, 0x5cbe17e1ac51e3a5, 2)),
                ],
            ),
            (
                "glm5_next",
                glm.path(),
                154854,
                [
                    Some((2957, 0x1168b92345684da6, 0)),
                    Some((2958, 0xef2fbb35aa194be, 0)),
                ],
            ),
            (
                "inkling2",
                inkling2.path(),
                200054,
                [
                    Some((1450, 0xeb5f91ea4fc6685c, 0)),
                    Some((1451, 0xb32da20fe96b668e, 0)),
                ],
            ),
        ];
        // A video placeholder that no family above reads as its own.
        const VIDEO: TokenIdType = 900_001;
        for (name, dir, placeholder, pinned) in cases {
            let mdc = ModelDeploymentCard::load_from_disk(
                "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
                None,
            )
            .unwrap();
            let mut preprocessor = OpenAIPreprocessor::new(mdc).unwrap();
            let preprocessor = Arc::get_mut(&mut preprocessor).unwrap();
            preprocessor.image_token_counter = Some(counter(dir));
            preprocessor.routing_image_token_id = Some(placeholder);
            preprocessor.kv_cache_block_size = 16;
            // Kimi-K3 encodes its size header with the host tokenizer. The
            // other families do not read it.
            preprocessor.tokenizer = Arc::new(RoutingTestTokenizer);
            let images = parity_images(2);
            let image = |image: &MmImageEntry| MmRoutingEntry::Image {
                mm_hash: image.mm_hash,
                width: image.width,
                height: image.height,
            };
            let entries = [
                image(&images[0]),
                MmRoutingEntry::Video {
                    mm_hash: 0x0fed_cba9_8765_4321,
                    video: VideoRoutingReplacement {
                        placeholder_token_id: VIDEO,
                        event_video_token_id: Some(VIDEO),
                        target_tokens: vec![VIDEO],
                        replacement_tokens: vec![11, 12, VIDEO, VIDEO, VIDEO, 13],
                    },
                },
                image(&images[1]),
            ];
            let prompt = [7, placeholder, 8, VIDEO, 9, placeholder, 10];
            let mut routed = Vec::new();
            for prepend_bos in [None, Some(1)] {
                preprocessor.routing_prepend_bos = prepend_bos;
                let info = preprocessor.build_mm_exact_routing_info(&entries, &prompt);
                routed.push(info.map(|info| {
                    (
                        info.expanded_prompt_len,
                        routing_digest(&info.routing_token_ids),
                        info.block_mm_infos.iter().flatten().count(),
                    )
                }));
            }
            assert_eq!(routed, pinned, "{name}");
        }
    }

    #[test]
    fn glm_layout_rejects_the_video_placeholder() {
        let dir = glm5_next_model_dir();
        let processor = counter(dir.path());
        let image = [(448, 448)];
        processor
            .expand_images(
                &[7, 154830, 154854, 154831, 8],
                &image,
                4096,
                &RoutingTestTokenizer,
            )
            .unwrap();
        assert!(
            processor
                .expand_images(&[154854, 154855], &image, 4096, &RoutingTestTokenizer)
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
        assert!(ImageRoutingProcessor::try_new("custom-checkpoint", dir.path()).is_err());
        assert_eq!(
            resolve_exact_routing_image_token_id("custom-checkpoint", dir.path()),
            None
        );
    }

    /// The text pieces that a test tokenizer knows, each with its ids.
    type Pieces = [(&'static str, &'static [TokenIdType])];

    /// Takes the longest piece at each position, so `<video>` ends in another
    /// id when a newline follows it, as with the checkpoint's tokenizer.
    fn encode_pieces(pieces: &Pieces, input: &str) -> anyhow::Result<Encoding> {
        let mut ids = Vec::new();
        let mut rest = input;
        while !rest.is_empty() {
            let piece = pieces
                .iter()
                .filter(|(piece, _)| rest.starts_with(piece))
                .max_by_key(|(piece, _)| piece.len());
            let Some(&(piece, piece_ids)) = piece else {
                anyhow::bail!("unexpected tokenization input {input:?}");
            };
            ids.extend_from_slice(piece_ids);
            rest = &rest[piece.len()..];
        }
        Ok(Encoding::Sp(ids))
    }

    /// Joins the pieces of `token_ids`: at each position the piece with the
    /// most ids.
    fn decode_pieces(pieces: &Pieces, token_ids: &[TokenIdType]) -> anyhow::Result<DecodeResult> {
        let mut text = String::new();
        let mut rest = token_ids;
        while !rest.is_empty() {
            let piece = pieces
                .iter()
                .filter(|(_, ids)| rest.starts_with(ids))
                .max_by_key(|(_, ids)| ids.len());
            let Some(&(piece, ids)) = piece else {
                anyhow::bail!("unexpected token id {}", rest[0]);
            };
            text.push_str(piece);
            rest = &rest[ids.len()..];
        }
        Ok(DecodeResult::Complete(text))
    }

    /// A tokenizer with one id for each frame label of the vLLM goldens.
    struct NemotronVideoTokenizer;

    const NEMOTRON_VIDEO_PIECES: &Pieces = &[
        ("<image>", &[18]),
        ("<img>", &[19]),
        ("</img>", &[20]),
        ("<", &[1060]),
        ("video", &[24073]),
        (">\n", &[1561]),
        (">", &[1062]),
        (
            "Frame 1 sampled at 0.00 seconds and frame 2 sampled at 0.03 seconds: ",
            &[100],
        ),
        ("\nFrame 3 sampled at 0.07 seconds: ", &[101]),
        ("\n", &[102]),
    ];

    impl dynamo_tokenizers::traits::Encoder for NemotronVideoTokenizer {
        fn encode(&self, input: &str) -> anyhow::Result<Encoding> {
            encode_pieces(NEMOTRON_VIDEO_PIECES, input)
        }

        fn encode_batch(&self, inputs: &[&str]) -> anyhow::Result<Vec<Encoding>> {
            inputs.iter().map(|input| self.encode(input)).collect()
        }
    }

    impl dynamo_tokenizers::traits::Decoder for NemotronVideoTokenizer {
        fn decode(
            &self,
            token_ids: &[TokenIdType],
            _skip_special_tokens: bool,
        ) -> anyhow::Result<DecodeResult> {
            decode_pieces(NEMOTRON_VIDEO_PIECES, token_ids)
        }
    }

    impl Tokenizer for NemotronVideoTokenizer {}

    #[test]
    fn nemotron_marker_ids_must_match_the_tokenizer() {
        let dir = tempfile::tempdir().unwrap();
        write_nemotron_omni_configs(dir.path());
        let counter = ImageRoutingProcessor::try_new("nemotron", dir.path()).unwrap();
        counter.check_tokenizer(&NemotronVideoTokenizer).unwrap();

        write_json(
            dir.path(),
            "tokenizer.json",
            &serde_json::json!({"added_tokens": [
                {"id": 18, "content": "<image>"},
                {"id": 291, "content": "<img>"},
                {"id": 20, "content": "</img>"}
            ]}),
        );
        let expected =
            r#"mm-routing: the tokenizer encodes "<img>" as [19], but tokenizer.json declares 291"#;
        let counter = ImageRoutingProcessor::try_new("nemotron", dir.path()).unwrap();
        assert_eq!(
            counter
                .check_tokenizer(&NemotronVideoTokenizer)
                .unwrap_err()
                .to_string(),
            expected
        );
        assert_eq!(
            DmmNemotronVideo::try_new(dir.path(), Arc::new(NemotronVideoTokenizer), 0.0)
                .err()
                .unwrap()
                .to_string(),
            expected
        );
    }

    #[test]
    fn nemotron_super_vl_stays_refused() {
        let dir = tempfile::tempdir().unwrap();
        write_nemotron_super_vl_configs(dir.path());
        // dynamo-multimodal resolves the checkpoint, with a video processor,
        // so the refusals below are routing's own.
        let ProcessorSpec::NemotronVl(spec) = spec_from_model_dir(dir.path()).unwrap() else {
            panic!("Super VL must resolve to a Nemotron VL spec");
        };
        assert!(spec.video.is_some());

        let model_id = "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16";
        assert_eq!(
            ImageRoutingProcessor::try_new(model_id, dir.path())
                .err()
                .unwrap()
                .to_string(),
            format!(
                "mm-routing: model_id={model_id:?} resolves to a dynamo-multimodal family that routing does not plan"
            )
        );
        for runtime in [
            ImageRoutingRuntime::BackendNeutral,
            ImageRoutingRuntime::VllmNativeGenerate,
        ] {
            assert!(
                ImageRoutingProcessor::try_new_for_runtime(model_id, dir.path(), runtime).is_err()
            );
        }
        assert_eq!(
            resolve_exact_routing_image_token_id(model_id, dir.path()),
            None
        );
        assert_eq!(
            DmmNemotronVideo::try_new(dir.path(), Arc::new(NemotronVideoTokenizer), 0.0)
                .err()
                .unwrap()
                .to_string(),
            "mm-routing: config.json does not resolve to a Nemotron Nano Omni processor"
        );
    }

    fn video_spec(pruning_rate: f64) -> Result<DmmNemotronVideo> {
        let dir = tempfile::tempdir().unwrap();
        write_nemotron_omni_configs(dir.path());
        DmmNemotronVideo::try_new(dir.path(), Arc::new(NemotronVideoTokenizer), pruning_rate)
    }

    fn frames(frame_count: usize, width: u32, height: u32) -> Vec<TokenIdType> {
        let frame_indices: Vec<u64> = (0..frame_count as u64).collect();
        let input = VideoRoutingInput {
            frame_count,
            width,
            height,
            source_fps: 30.0,
            frame_indices: &frame_indices,
        };
        video_spec(0.0)
            .unwrap()
            .build_replacement(&input)
            .unwrap()
            .replacement_tokens
    }

    #[test]
    fn video_geometry_matches_vllm_0_28_goldens() {
        for ((width, height), tokens) in [((512, 512), 256), ((640, 360), 252), ((3760, 1120), 232)]
        {
            let replacement = frames(2, width, height);
            assert_eq!(replacement.len(), tokens + 4, "{width}x{height}");
            assert!(replacement[2..2 + tokens].iter().all(|id| *id == 18));
        }
    }

    #[test]
    fn video_replacement_matches_vllm_0_28_evs_layout() {
        let input = VideoRoutingInput {
            frame_count: 3,
            width: 512,
            height: 512,
            source_fps: 30.0,
            frame_indices: &[0, 1, 2],
        };
        let replacement = video_spec(0.5).unwrap().build_replacement(&input).unwrap();

        assert_eq!(replacement.placeholder_token_id, 18);
        assert_eq!(replacement.event_video_token_id, None);
        assert_eq!(replacement.target_tokens, [1060, 24073, 1561]);
        assert_eq!(replacement.replacement_tokens.len(), 263);
        assert_eq!(replacement.replacement_tokens[0], 100);
        assert_eq!(replacement.replacement_tokens[1], 19);
        assert!(
            replacement.replacement_tokens[2..258]
                .iter()
                .all(|id| *id == 18)
        );
        assert_eq!(
            &replacement.replacement_tokens[258..],
            &[20, 101, 19, 20, 102]
        );
    }

    /// The whole replacement, id by id: for each group of two frames its
    /// label, `<img>`, the `<image>` run and `</img>`, and after the last
    /// group the newline that follows `<video>` in the chat template.
    #[test]
    fn video_replacement_tokens_are_pinned() {
        let group = |label: TokenIdType, features: usize| {
            let mut ids = vec![label, 19];
            ids.extend(std::iter::repeat_n(18, features));
            ids.push(20);
            ids
        };
        // Two frames: one group.
        assert_eq!(frames(2, 512, 512), [group(100, 256), vec![102]].concat());
        // Three frames: the third is a group of its own.
        assert_eq!(
            frames(3, 512, 512),
            [group(100, 256), group(101, 256), vec![102]].concat()
        );
        // With EVS pruning of one half, the second group keeps no token.
        let input = VideoRoutingInput {
            frame_count: 3,
            width: 512,
            height: 512,
            source_fps: 30.0,
            frame_indices: &[0, 1, 2],
        };
        let pruned = video_spec(0.5).unwrap().build_replacement(&input).unwrap();
        assert_eq!(
            pruned.replacement_tokens,
            [group(100, 256), group(101, 0), vec![102]].concat()
        );
        assert_eq!(pruned.target_tokens, [1060, 24073, 1561]);
    }

    /// The checkpoint whose tokenizer the two tests below stand on. The FP8
    /// repository of the model holds the same `tokenizer.json`.
    const CHECKPOINT: &str = "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16";
    const CHECKPOINT_REVISION: &str = "e5e9932441de940c9a62185c870ea5bcd4cd24e2";

    /// The ids that the tokenizer of `CHECKPOINT` gives for the text of a
    /// video of three frames at 30 frames per second, each piece encoded
    /// alone. `</img>` and a newline after it encode to `[20, 1010]`.
    const CHECKPOINT_PIECES: &Pieces = &[
        ("<image>", &[18]),
        ("<img>", &[19]),
        ("</img>", &[20]),
        ("<", &[1060]),
        ("video", &[24073]),
        (">\n", &[1561]),
        (">", &[1062]),
        (
            "Frame 1 sampled at 0.00 seconds and frame 2 sampled at 0.03 seconds: ",
            &[
                9670, 1032, 1049, 43630, 1513, 1032, 1048, 1046, 1048, 1048, 12900, 1321, 6448,
                1032, 1050, 43630, 1513, 1032, 1048, 1046, 1048, 1051, 12900, 1058, 1032,
            ],
        ),
        (
            "\nFrame 3 sampled at 0.07 seconds: ",
            &[
                1010, 9670, 1032, 1051, 43630, 1513, 1032, 1048, 1046, 1048, 1055, 12900, 1058,
                1032,
            ],
        ),
        ("\n", &[1010]),
    ];

    struct CheckpointPieces;

    impl dynamo_tokenizers::traits::Encoder for CheckpointPieces {
        fn encode(&self, input: &str) -> anyhow::Result<Encoding> {
            encode_pieces(CHECKPOINT_PIECES, input)
        }

        fn encode_batch(&self, inputs: &[&str]) -> anyhow::Result<Vec<Encoding>> {
            inputs.iter().map(|input| self.encode(input)).collect()
        }
    }

    impl dynamo_tokenizers::traits::Decoder for CheckpointPieces {
        fn decode(
            &self,
            token_ids: &[TokenIdType],
            _skip_special_tokens: bool,
        ) -> anyhow::Result<DecodeResult> {
            decode_pieces(CHECKPOINT_PIECES, token_ids)
        }
    }

    impl Tokenizer for CheckpointPieces {}

    /// The replacement of a video of three frames with the recorded ids of
    /// the checkpoint's tokenizer: each frame label, `<img>`, the `<image>`
    /// run and `</img>`, then the newline that follows `<video>`.
    #[test]
    fn video_replacement_has_the_ids_of_the_checkpoint_tokenizer() {
        let dir = tempfile::tempdir().unwrap();
        write_nemotron_omni_configs(dir.path());
        let input = VideoRoutingInput {
            frame_count: 3,
            width: 512,
            height: 512,
            source_fps: 30.0,
            frame_indices: &[0, 1, 2],
        };
        let label = |index: usize| CHECKPOINT_PIECES[7 + index].1;
        for (pruning_rate, second_group) in [(0.0, 256), (0.5, 0)] {
            let replacement =
                DmmNemotronVideo::try_new(dir.path(), Arc::new(CheckpointPieces), pruning_rate)
                    .unwrap()
                    .build_replacement(&input)
                    .unwrap();
            let mut expected = label(0).to_vec();
            expected.push(19);
            expected.extend([18; 256]);
            expected.push(20);
            expected.extend(label(1));
            expected.push(19);
            expected.extend(std::iter::repeat_n(18, second_group));
            expected.extend([20, 1010]);
            assert_eq!(replacement.replacement_tokens, expected, "{pruning_rate}");
            assert_eq!(replacement.target_tokens, [1060, 24073, 1561]);
        }
    }

    /// The replacement built from its parts: each frame label encoded alone
    /// and the markers, then the ids of a newline encoded alone.
    fn video_replacement_by_parts(
        video: &DmmNemotronVideo,
        input: &VideoRoutingInput<'_>,
    ) -> Vec<TokenIdType> {
        use dynamo_multimodal::models::nemotron_vl::VIDEO_SLOT_MARKER;

        let layout = video
            .processor
            .video_layout(
                &[VIDEO_SLOT_MARKER],
                &[NemotronVlVideo {
                    width: input.width,
                    height: input.height,
                    frame_indices: input.frame_indices,
                    fps: input.source_fps,
                }],
                &TokenizerText(video.tokenizer.as_ref()),
            )
            .unwrap();
        let mut tokens = layout_tokens(VIDEO_SLOT_MARKER, &layout).unwrap();
        tokens.extend(video.tokenizer.encode("\n").unwrap().token_ids());
        tokens
    }

    /// Each run of `<image>` as one id: the form in which vLLM writes a
    /// video's replacement into the prompt before it encodes the prompt.
    fn one_image_per_run(ids: &[TokenIdType]) -> Vec<TokenIdType> {
        let mut out = ids.to_vec();
        out.dedup_by(|id, previous| *id == 18 && *previous == 18);
        out
    }

    /// With the tokenizer file of `CHECKPOINT`, for seven videos and nine
    /// prompts of the checkpoint's chat template:
    ///
    /// - the replacement is the one that `video_replacement_by_parts` gives;
    /// - the routing prompt, which is the template's prompt with the ids of
    ///   `<video>\n` replaced, has the ids of the prompt that vLLM encodes:
    ///   the text with the replacement text in place of `<video>`.
    ///
    /// Three more prompts show where the ids of `<video>\n` are not in the
    /// prompt, so the video has no exact routing: text right before
    /// `<video>`, or a second newline after it.
    #[test]
    #[ignore = "downloads the 17 MB tokenizer.json of the checkpoint from Hugging Face"]
    fn video_replacement_matches_the_checkpoint_tokenizer_file() {
        let api = hf_hub::api::sync::ApiBuilder::new()
            .with_progress(false)
            .build()
            .unwrap();
        let repo = api.repo(hf_hub::Repo::with_revision(
            CHECKPOINT.to_string(),
            hf_hub::RepoType::Model,
            CHECKPOINT_REVISION.to_string(),
        ));
        let file = repo.get("tokenizer.json").unwrap();
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(
            dynamo_tokenizers::HuggingFaceTokenizer::from_file(file.to_str().unwrap()).unwrap(),
        );
        let ids = |text: &str| tokenizer.encode(text).unwrap().token_ids().to_vec();
        for (text, expected) in CHECKPOINT_PIECES {
            // `<`, `video` and `>` are the ids of `<video>` and of `<video>\n`.
            if !["<", "video", ">", ">\n"].contains(text) {
                assert_eq!(ids(text), *expected, "{text:?}");
            }
        }
        assert_eq!(ids("<video>"), [1060, 24073, 1062]);
        assert_eq!(ids("<video>\n"), [1060, 24073, 1561]);
        assert_eq!(ids("</img>\n"), [20, 1010]);

        // (frames, width, height, frames per second, EVS pruning rate)
        let videos: [(usize, u32, u32, f64, f64); 7] = [
            (3, 512, 512, 30.0, 0.0),
            (3, 512, 512, 30.0, 0.5),
            (1, 512, 512, 30.0, 0.0),
            (8, 640, 360, 24.0, 0.0),
            (5, 1280, 720, 29.97, 0.75),
            (16, 3760, 1120, 60.0, 0.9),
            (32, 320, 240, 1.0, 0.0),
        ];
        // The user turn of the checkpoint's chat template is `<video>` and a
        // newline for each video, then the text.
        let routed = [
            "<video>\n",
            "<video>\nDescribe this video.",
            "<video>\n Describe this video.",
            "<video>\n1. List the objects.\n2. Count them.",
            "<|im_start|>user\n<video>\nWhat happens in the video?<|im_end|>\n<|im_start|>assistant\n<think>\n",
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<video>\nWhat happens in the video?<|im_end|>\n<|im_start|>assistant\n<think></think>",
            "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think></think>Hi!<|im_end|>\n<|im_start|>user\n<video>\nAnd this one?<|im_end|>\n<|im_start|>assistant\n<think>\n",
            "<|im_start|>user\n<video>\n<video>\nCompare the two clips.<|im_end|>\n<|im_start|>assistant\n<think>\n",
            "<|im_start|>user\n<video>\n\u{8fd9}\u{4e2a}\u{89c6}\u{9891}\u{91cc}\u{6709}\u{4ec0}\u{4e48}\u{ff1f}<|im_end|>\n<|im_start|>assistant\n<think>\n",
        ];
        let not_routed = [
            "<|im_start|>user\nLook: <video>\nand tell me<|im_end|>\n",
            "<|im_start|>user\n<video>\n\nWhat?<|im_end|>\n",
            "<|im_start|>user\n<video><|im_end|>\n",
        ];
        let dir = tempfile::tempdir().unwrap();
        write_nemotron_omni_configs(dir.path());
        for (frame_count, width, height, source_fps, pruning_rate) in videos {
            let video =
                DmmNemotronVideo::try_new(dir.path(), tokenizer.clone(), pruning_rate).unwrap();
            let frame_indices: Vec<u64> = (0..frame_count as u64).collect();
            let input = VideoRoutingInput {
                frame_count,
                width,
                height,
                source_fps,
                frame_indices: &frame_indices,
            };
            let name = format!("{frame_count} frames of {width}x{height} at {source_fps}");
            let replacement = video.build_replacement(&input).unwrap();
            let by_parts = video_replacement_by_parts(&video, &input);
            assert_eq!(replacement.replacement_tokens, by_parts, "{name}");

            // The text that vLLM puts in place of `<video>`: the replacement
            // without the newline, which the prompt holds already.
            let newline = ids("\n");
            let inline = one_image_per_run(&by_parts[..by_parts.len() - newline.len()]);
            let text: String = tokenizer.decode(&inline, false).unwrap().into();
            let target = replacement.target_tokens.as_slice();
            let find =
                |prompt: &[TokenIdType]| prompt.windows(target.len()).position(|w| w == target);
            for prompt in routed {
                let template = ids(prompt);
                let at = find(&template).expect(prompt);
                let routing = [
                    &template[..at],
                    replacement.replacement_tokens.as_slice(),
                    &template[at + target.len()..],
                ]
                .concat();
                let engine = ids(&prompt.replacen("<video>", &text, 1));
                assert_eq!(one_image_per_run(&routing), engine, "{name}: {prompt:?}");
            }
            for prompt in not_routed {
                assert_eq!(find(&ids(prompt)), None, "{prompt:?}");
            }
        }
    }

    /// `NemotronVideoTokenizer` with a marker that takes the white space next
    /// to it, as an added token with `rstrip` or `lstrip` does.
    enum StrippingTokenizer {
        /// Encoding drops a newline after `</img>`.
        NewlineAfterImage,
        /// Decoding drops the space before `<img>`.
        SpaceBeforeImage,
    }

    impl dynamo_tokenizers::traits::Encoder for StrippingTokenizer {
        fn encode(&self, input: &str) -> anyhow::Result<Encoding> {
            match self {
                Self::NewlineAfterImage => {
                    NemotronVideoTokenizer.encode(&input.replace("</img>\n", "</img>"))
                }
                Self::SpaceBeforeImage => NemotronVideoTokenizer.encode(input),
            }
        }

        fn encode_batch(&self, inputs: &[&str]) -> anyhow::Result<Vec<Encoding>> {
            inputs.iter().map(|input| self.encode(input)).collect()
        }
    }

    impl dynamo_tokenizers::traits::Decoder for StrippingTokenizer {
        fn decode(
            &self,
            token_ids: &[TokenIdType],
            skip_special_tokens: bool,
        ) -> anyhow::Result<DecodeResult> {
            let decoded = NemotronVideoTokenizer.decode(token_ids, skip_special_tokens)?;
            Ok(match self {
                Self::NewlineAfterImage => decoded,
                Self::SpaceBeforeImage => {
                    DecodeResult::Complete(decoded.as_str().replace(" <img>", "<img>"))
                }
            })
        }
    }

    impl Tokenizer for StrippingTokenizer {}

    /// The two inputs whose replacement differs from the one that routing
    /// built before it called `rewrite_video_prompt`. That one was the
    /// video's expansion and then the ids of a newline encoded alone, with
    /// any tokenizer. Now the tokenizer encodes that newline after the
    /// video's replacement text, as vLLM does, and must give the
    /// replacement's ids back.
    #[test]
    fn video_replacement_follows_the_tokenizer_next_to_the_video() {
        let dir = tempfile::tempdir().unwrap();
        write_nemotron_omni_configs(dir.path());
        let input = VideoRoutingInput {
            frame_count: 2,
            width: 512,
            height: 512,
            source_fps: 30.0,
            frame_indices: &[0, 1],
        };
        let replacement = |tokenizer: Arc<dyn Tokenizer>| {
            DmmNemotronVideo::try_new(dir.path(), tokenizer, 0.0)
                .unwrap()
                .build_replacement(&input)
                .map(|replacement| replacement.replacement_tokens)
        };

        let mut expansion = vec![100, 19];
        expansion.extend([18; 256]);
        expansion.push(20);
        // The tokenizer of the other tests: the newline is 102 in both places.
        assert_eq!(
            replacement(Arc::new(NemotronVideoTokenizer)).unwrap(),
            [expansion.as_slice(), &[102]].concat()
        );
        // `</img>` takes the newline: no id for it. It was 102 before.
        assert_eq!(
            replacement(Arc::new(StrippingTokenizer::NewlineAfterImage)).unwrap(),
            expansion
        );
        // The decoded replacement does not encode to its ids again: no
        // replacement, so the request gets text-prefix routing. Before, the
        // replacement was the expansion and 102.
        assert!(replacement(Arc::new(StrippingTokenizer::SpaceBeforeImage)).is_err());
    }

    #[test]
    fn video_replacement_without_pruning_keeps_each_tubelet() {
        let replacement = frames(3, 512, 512);

        assert_eq!(replacement.len(), 519);
        assert_eq!(replacement.iter().filter(|id| **id == 18).count(), 512);
    }

    #[test]
    fn rejects_unsupported_video_contract() {
        let edits: [fn(&mut serde_json::Value); 2] = [
            |config| config["img_end_token"] = serde_json::json!("<different>"),
            |config| config["vision_config"]["video_target_img_size"] = serde_json::json!(512),
        ];
        for edit in edits {
            let dir = tempfile::tempdir().unwrap();
            write_nemotron_omni_configs(dir.path());
            let path = dir.path().join("config.json");
            let mut config: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
            edit(&mut config);
            std::fs::write(&path, config.to_string()).unwrap();

            assert!(
                DmmNemotronVideo::try_new(dir.path(), Arc::new(NemotronVideoTokenizer), 0.5)
                    .is_err()
            );
        }
        assert!(video_spec(1.0).is_err());
    }

    fn inkling2_model_dir(model_type: &str, flat: bool) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        write_json(
            dir.path(),
            "config.json",
            &serde_json::json!({
                "architectures": ["Inkling2LoopForConditionalGeneration"],
                "model_type": model_type,
                "eos_token_id": 200006
            }),
        );
        let image = serde_json::json!({
            "image_processor_type": "Inkling2ImageProcessor",
            "size": {"height": 40, "width": 40}
        });
        if flat {
            write_json(dir.path(), "preprocessor_config.json", &image);
        } else {
            write_json(
                dir.path(),
                "processor_config.json",
                &serde_json::json!({
                    "image_processor": image,
                    "image_token": "<|unused_200054|>",
                    "processor_class": "Inkling2Processor"
                }),
            );
        }
        write_json(
            dir.path(),
            "tokenizer.json",
            &serde_json::json!({
                "added_tokens": [
                    {"id": 200005, "content": "<|content_image|>", "single_word": false,
                     "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                    {"id": 200054, "content": "<|unused_200054|>", "single_word": false,
                     "lstrip": false, "rstrip": false, "normalized": false, "special": true}
                ],
                "model": {
                    "type": "BPE",
                    "vocab": {"<|content_image|>": 200005, "<|unused_200054|>": 200054},
                    "merges": []
                }
            }),
        );
        dir
    }

    #[test]
    fn inkling2_counts_grid_patches_and_resolves_placeholder() {
        for (model_type, flat) in [
            ("inkling2_loop", false),
            ("inkling2", false),
            ("inkling2_loop", true),
        ] {
            let dir = inkling2_model_dir(model_type, flat);
            let counter = counter(dir.path());
            for ((w, h), expected) in [
                ((1, 1), 1),
                ((40, 40), 1),
                ((80, 80), 4),
                ((81, 40), 3),
                ((1920, 1080), 48 * 27),
            ] {
                assert_eq!(counter.count_tokens(w, h).unwrap(), expected);
            }
            assert_eq!(
                resolve_exact_routing_image_token_id("custom-checkpoint", dir.path()),
                Some(200054)
            );
        }
    }

    #[test]
    fn inkling2_unsupported_resize_disables_the_worker_placeholder() {
        let dir = inkling2_model_dir("inkling2_loop", false);
        let path = dir.path().join("processor_config.json");
        let mut config: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        config["image_processor"]["do_resize"] = true.into();
        std::fs::write(path, config.to_string()).unwrap();
        assert!(ImageRoutingProcessor::try_new("custom-checkpoint", dir.path()).is_err());
        assert_eq!(
            resolve_exact_routing_image_token_id("custom-checkpoint", dir.path()),
            None
        );
    }

    #[test]
    fn inkling2_preprocessor_routing_matches_worker_event_normalization() {
        let dir = inkling2_model_dir("inkling2_loop", false);

        let mut mdc = ModelDeploymentCard::load_from_disk(
            "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
            None,
        )
        .unwrap();
        mdc.model_info = Some(ModelInfoType::HfConfigJson(
            CheckedFile::from_disk(dir.path().join("config.json")).unwrap(),
        ));
        mdc.kv_cache_block_size = 16;

        let preprocessor = OpenAIPreprocessor::new(mdc).unwrap();
        assert_eq!(preprocessor.routing_image_token_id, Some(200054));

        // Frontend renders `<|content_image|><|unused_200054|>` -> [200005, 200054].
        let frontend_ids = [200000, 200005, 200054, 200010];
        let mm_hash = 0xdead_beef_cafe_1234;
        let entries = [MmRoutingEntry::Image {
            mm_hash,
            width: 80,
            height: 80,
        }];
        let routing = preprocessor
            .build_mm_exact_routing_info(&entries, &frontend_ids)
            .unwrap();
        assert_eq!(routing.expanded_prompt_len, 7);

        // Worker strips the template seed pad and expands `<|content_image|>` to
        // `[200005] + [200054] * 4` for an 80x80 image (2x2 patches of 40x40).
        let worker_ids = [200000, 200005, 200054, 200054, 200054, 200054, 200010];
        let (normalized_worker, runs) =
            dynamo_kv_events::zmq_wire::normalize_mm_token_runs(&worker_ids, 200054, &[mm_hash])
                .unwrap();
        assert_eq!(runs, 1);
        assert_eq!(
            &routing.routing_token_ids[..routing.expanded_prompt_len],
            normalized_worker.as_slice()
        );
    }
}
