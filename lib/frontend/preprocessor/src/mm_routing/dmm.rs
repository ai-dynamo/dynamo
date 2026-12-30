// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Image routing counts and layouts from `dynamo-multimodal`, which picks the
//! model family: `build_processor` for each checkpoint that its registry
//! resolves.

use std::{ops::Range, path::Path, sync::Arc};

use anyhow::{Context, Result, bail};
use dynamo_multimodal::MmError;
use dynamo_multimodal::models::kimi_k3::KimiK3Processor;
use dynamo_multimodal::models::nemotron_vl::{
    NemotronVlBudget, NemotronVlProcessor, NemotronVlSpec, NemotronVlTileRule, NemotronVlVideo,
};
use dynamo_multimodal::models::qwen_vl::{QwenVlMedia, QwenVlProcessor};
use dynamo_multimodal::processor::{
    ExpansionPart, MediaMetadata, MmFamilyProcessor, Segment, TextEncoder, TokenLayout,
};
use dynamo_multimodal::registry::{
    Marker, MediaTokenIds, ProcessorSpec, build_processor, spec_from_model_dir,
};
use dynamo_multimodal::token_layout::{ExpandedPrompt, apply_layout, placeholder_positions};

use dynamo_frontend_protocols::TokenIdType;
use dynamo_tokenizers::{EncodeSegment, Encoding, traits::Tokenizer};

use super::image::ImageRoutingRuntime;
use super::{VideoRoutingInput, VideoRoutingReplacement};

enum Planner {
    /// The processor that `dynamo-multimodal` builds for the family.
    Family(Box<dyn MmFamilyProcessor>),
    /// Kimi-K3: the trait counts no image whose span holds its size as text,
    /// so the pad run is counted from the family's own plan.
    KimiK3(Box<KimiK3Processor>),
    /// Nemotron 3 Nano Omni: each request plans with the deployment's context
    /// length, which the trait does not take.
    NemotronVl(Box<NemotronVlProcessor>),
}

/// Maps image dimensions to model-visible token counts with the checkpoint's
/// `dynamo-multimodal` planner. Most planners count each image independently;
/// Nemotron's also consumes request-wide context.
pub struct ImageRoutingProcessor {
    planner: Planner,
    /// The id that marks an image in the unexpanded prompt.
    image_token_id: TokenIdType,
    /// The id at each feature position, whose runs a worker rewrites in its
    /// KV events. Llama 4 marks an image with another id.
    pub(super) feature_token_id: TokenIdType,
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
    /// Whether an image's expansion is more than one run of features.
    pub(crate) fn has_structural_tokens(&self) -> bool {
        (self.spans.iter().zip(&self.feature_ranges))
            .any(|(span, ranges)| ranges.as_slice() != std::slice::from_ref(span))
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
        let facts = spec.model_facts()?;
        // Phi-3 Vision: the frontend's prompt holds no such ids.
        let Marker::Id(image_token_id) = facts.image_marker else {
            bail!("mm-routing: model_id={model_id:?} marks each image with its own ordinal id");
        };
        let token_ids = facts.token_ids;
        let token_id =
            |id: i32| TokenIdType::try_from(id).context("mm-routing: image token id is negative");
        let (image_token_id, feature_token_id) =
            (token_id(image_token_id)?, token_id(token_ids.image)?);
        let markers = match &spec {
            ProcessorSpec::NemotronVl(spec) if is_nano_omni_vllm(spec) => {
                nemotron_markers(&token_ids)?.to_vec()
            }
            _ => Vec::new(),
        };
        let planner = match spec {
            ProcessorSpec::KimiK3(spec) => Planner::KimiK3(Box::new(KimiK3Processor::new(spec)?)),
            ProcessorSpec::NemotronVl(spec) if is_nano_omni_vllm(&spec) => {
                Planner::NemotronVl(Box::new(NemotronVlProcessor::new(spec)?))
            }
            // Nemotron 3.5 Super VL: no worker is known to plan as this spec.
            ProcessorSpec::NemotronVl(_) => bail!(
                "mm-routing: model_id={model_id:?} resolves to a dynamo-multimodal family that routing does not plan"
            ),
            // LLaVA-1.5 and LLaVA-NeXT: routing puts a BOS id in front of the
            // prompt, which the engine's prompt is reported not to hold (#19873).
            ProcessorSpec::Llava(_) | ProcessorSpec::LlavaNext(_) => bail!(
                "mm-routing: model_id={model_id:?} is a LLaVA family, whose BOS id for routing is not decided"
            ),
            spec => Planner::Family(build_processor(spec)?),
        };
        Ok(Self {
            planner,
            image_token_id,
            feature_token_id,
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
        // The trait's call for hosts: `text` encodes the text of an expansion.
        let text = ControlText(tokenizer);
        let layout = match &self.planner {
            Planner::Family(family) => {
                family.layout_from_metadata_with_text(&ids, &media, &text)?
            }
            Planner::KimiK3(family) => {
                family.layout_from_metadata_with_text(&ids, &media, &text)?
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
/// - A negative id in an expansion. The callers but the Qwen video layout
///   refuse it; the old writer wrapped it to a large `u32`.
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

    /// `token_ids` with the expansion of each item of `media` in place of its
    /// placeholder, and the span of each expansion. `placeholders[i]` is the
    /// id sequence that marks item `i`. `dynamo-multimodal` finds them and
    /// lays out the prompt; it copies every other id.
    pub(super) fn expand_prompt(
        &self,
        token_ids: &[TokenIdType],
        placeholders: &[&[i32]],
        media: &[QwenVlMedia<'_>],
        tokenizer: &dyn Tokenizer,
    ) -> Result<(Vec<TokenIdType>, Vec<Range<usize>>)> {
        // The cast keeps a prompt id past `i32::MAX`, as a negative one, and
        // the expanded prompt gives it back. No id of an expansion is
        // negative: they come from the checked spec and from the tokenizer.
        let ids: Vec<i32> = token_ids.iter().map(|id| id.cast_signed()).collect();
        let positions = placeholder_positions(&ids, placeholders)?;
        let text = TokenizerText(tokenizer);
        let layout = (self.processor).video_layout_at(&ids, &positions, media, &text)?;
        let expanded = apply_token_layout(&ids, &layout)?;
        let tokens = expanded.input_ids.iter().map(|id| id.cast_unsigned());
        let spans = (expanded.offsets.iter()).map(|&(start, end)| start as usize..end as usize + 1);
        Ok((tokens.collect(), spans.collect()))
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
            total_frames: frame_count as u64,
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
            total_frames: 3,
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
            total_frames: 3,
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
            total_frames: 3,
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
        let expanded = apply_token_layout(&[VIDEO_SLOT_MARKER], &layout).unwrap();
        let mut tokens: Vec<_> = (expanded.input_ids.iter())
            .map(|&id| TokenIdType::try_from(id).unwrap())
            .collect();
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
                total_frames: frame_count as u64,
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
            total_frames: 2,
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

    // Checkpoints of the families that routing takes from `dynamo-multimodal`
    // without a list of its own. Each holds the files that the crate's resolver
    // reads, trimmed as the crate's `tests/model_dir_resolution.rs` and
    // `tests/fixtures` have them.

    fn model_dir(files: &[(&str, serde_json::Value)]) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for (name, value) in files {
            write_json(dir.path(), name, value);
        }
        dir
    }

    /// A `tokenizer.json` that holds only added tokens.
    fn added_tokens(tokens: &[(u32, &str)]) -> serde_json::Value {
        let tokens: Vec<_> = (tokens.iter())
            .map(|(id, content)| serde_json::json!({"id": id, "content": content}))
            .collect();
        serde_json::json!({"added_tokens": tokens})
    }

    /// A `tokenizer.json` whose vocabulary holds each added token at its id.
    /// The tokenizers library ignores the id that `added_tokens` declares: it
    /// loads a token at its vocabulary id, and dynamo-multimodal 0.2.55 refuses
    /// an HY4-VL checkpoint where the two differ.
    fn added_tokens_in_vocab(tokens: &[(u32, &str)]) -> serde_json::Value {
        let mut tokenizer = added_tokens(tokens);
        let vocab: serde_json::Map<String, serde_json::Value> = (tokens.iter())
            .map(|(id, content)| (content.to_string(), (*id).into()))
            .collect();
        tokenizer["model"] = serde_json::json!({ "vocab": vocab });
        tokenizer
    }

    const CLIP_MEAN: [f64; 3] = [0.48145466, 0.4578275, 0.40821073];
    const CLIP_STD: [f64; 3] = [0.26862954, 0.26130258, 0.27577711];

    /// Trimmed from llava-hf/llava-1.5-7b-hf.
    fn llava_model_dir() -> tempfile::TempDir {
        model_dir(&[
            (
                "config.json",
                serde_json::json!({
                    "image_token_index": 32000, "model_type": "llava",
                    "vision_config": {
                        "image_size": 336, "model_type": "clip_vision_model", "patch_size": 14
                    },
                    "vision_feature_layer": -2, "vision_feature_select_strategy": "default"
                }),
            ),
            (
                "preprocessor_config.json",
                serde_json::json!({
                    "crop_size": {"height": 336, "width": 336},
                    "do_center_crop": true, "do_convert_rgb": true, "do_normalize": true,
                    "do_rescale": true, "do_resize": true, "image_mean": CLIP_MEAN,
                    "image_processor_type": "CLIPImageProcessor", "image_std": CLIP_STD,
                    "processor_class": "LlavaProcessor", "resample": 3,
                    "rescale_factor": 0.00392156862745098_f64, "size": {"shortest_edge": 336}
                }),
            ),
        ])
    }

    /// Trimmed from llava-hf/llava-v1.6-mistral-7b-hf.
    fn llava_next_model_dir() -> tempfile::TempDir {
        let pinpoints =
            serde_json::json!([[336, 672], [672, 336], [672, 672], [1008, 336], [336, 1008]]);
        model_dir(&[
            (
                "config.json",
                serde_json::json!({
                    "image_grid_pinpoints": pinpoints, "image_token_index": 32000,
                    "model_type": "llava_next",
                    "vision_config": {
                        "image_size": 336, "model_type": "clip_vision_model", "patch_size": 14
                    },
                    "vision_feature_layer": -2, "vision_feature_select_strategy": "default"
                }),
            ),
            (
                "preprocessor_config.json",
                serde_json::json!({
                    "aspect_ratio_setting": "anyres", "crop_size": {"height": 336, "width": 336},
                    "do_center_crop": true, "do_convert_rgb": true, "do_normalize": true,
                    "do_pad": true, "do_rescale": true, "do_resize": true,
                    "image_grid_pinpoints": pinpoints, "image_mean": CLIP_MEAN,
                    "image_processor_type": "LlavaNextImageProcessor", "image_std": CLIP_STD,
                    "processor_class": "LlavaNextProcessor", "resample": 3,
                    "rescale_factor": 0.00392156862745098_f64, "size": {"shortest_edge": 336}
                }),
            ),
        ])
    }

    /// Trimmed from meta-llama/Llama-4-Scout-17B-16E-Instruct.
    fn llama4_model_dir() -> tempfile::TempDir {
        model_dir(&[
            (
                "config.json",
                serde_json::json!({
                    "model_type": "llama4", "image_token_index": 200092,
                    "vision_config": {"patch_size": 14, "pixel_shuffle_ratio": 0.5}
                }),
            ),
            (
                "preprocessor_config.json",
                serde_json::json!({
                    "do_convert_rgb": true, "do_normalize": true, "do_rescale": true,
                    "do_resize": true, "image_mean": [0.5, 0.5, 0.5],
                    "image_processor_type": "Llama4ImageProcessorFast",
                    "image_std": [0.5, 0.5, 0.5], "max_patches": 16,
                    "processor_class": "Llama4Processor", "resample": 2,
                    "rescale_factor": 0.00392156862745098_f64, "resize_to_max_canvas": false,
                    "size": {"height": 336, "width": 336}
                }),
            ),
            (
                "tokenizer.json",
                added_tokens(&[
                    (200080, "<|image_start|>"),
                    (200081, "<|image_end|>"),
                    (200084, "<|tile_x_separator|>"),
                    (200085, "<|tile_y_separator|>"),
                    (200090, "<|image|>"),
                    (200092, "<|patch|>"),
                ]),
            ),
        ])
    }

    /// Trimmed from microsoft/Phi-3.5-vision-instruct.
    fn phi3_v_model_dir() -> tempfile::TempDir {
        model_dir(&[
            ("config.json", serde_json::json!({"model_type": "phi3_v"})),
            (
                "preprocessor_config.json",
                serde_json::json!({
                    "auto_map": {
                        "AutoImageProcessor": "processing_phi3_v.Phi3VImageProcessor",
                        "AutoProcessor": "processing_phi3_v.Phi3VProcessor"
                    },
                    "do_convert_rgb": true, "image_mean": CLIP_MEAN,
                    "image_processor_type": "Phi3VImageProcessor", "image_std": CLIP_STD,
                    "num_crops": 4, "num_img_tokens": 144, "processor_class": "Phi3VProcessor"
                }),
            ),
            (
                "tokenizer.json",
                added_tokens(&[(32010, "<|user|>"), (32044, "<|image|>")]),
            ),
        ])
    }

    /// Trimmed from google/gemma-4-31B-it. google/gemma-4-12B (`unified`)
    /// differs in the model type and the two class names.
    fn gemma4_model_dir(unified: bool) -> tempfile::TempDir {
        let (model_type, processor, image_processor) = if unified {
            (
                "gemma4_unified",
                "Gemma4UnifiedProcessor",
                "Gemma4UnifiedImageProcessor",
            )
        } else {
            ("gemma4", "Gemma4Processor", "Gemma4ImageProcessor")
        };
        model_dir(&[
            (
                "config.json",
                serde_json::json!({
                    "model_type": model_type, "image_token_id": 258880,
                    "boi_token_id": 255999, "eoi_token_id": 258882, "video_token_id": 258884
                }),
            ),
            (
                "processor_config.json",
                serde_json::json!({
                    "image_processor": {
                        "do_convert_rgb": true, "do_normalize": false, "do_rescale": true,
                        "do_resize": true, "image_mean": [0, 0, 0],
                        "image_processor_type": image_processor, "image_std": [1, 1, 1],
                        "max_soft_tokens": 280, "patch_size": 16, "pooling_kernel_size": 3,
                        "resample": 3, "rescale_factor": 0.00392156862745098_f64
                    },
                    "image_seq_length": 280, "processor_class": processor
                }),
            ),
            (
                "tokenizer_config.json",
                serde_json::json!({
                    "boi_token": "<|image>", "eoi_token": "<image|>", "image_token": "<|image|>",
                    "processor_class": processor
                }),
            ),
            (
                "tokenizer.json",
                added_tokens(&[
                    (255999, "<|image>"),
                    (258880, "<|image|>"),
                    (258882, "<image|>"),
                ]),
            ),
        ])
    }

    /// The `processor_config.json` of tencent/Hy4, and its `config.json` cut to
    /// the token ids and the `vision_config` keys that the resolver reads.
    fn hy_v4_vl_model_dir() -> tempfile::TempDir {
        model_dir(&[
            (
                "config.json",
                serde_json::json!({
                    "model_type": "hy_v4_vl", "image_token_id": 120120,
                    "image_start_token_id": 120118, "image_end_token_id": 120119,
                    "video_token_id": 120124,
                    "vision_config": {
                        "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 1,
                        "spatial_patch_size": 1, "cat_extra_token": 0
                    }
                }),
            ),
            (
                "processor_config.json",
                serde_json::json!({
                    "image_processor": {
                        "device": "cpu", "do_convert_rgb": true, "do_normalize": true,
                        "do_rescale": true, "do_resize": true,
                        "image_mean": [0.5_f64, 0.5_f64, 0.5_f64],
                        "image_processor_type": "HYV4VLImageProcessor",
                        "image_std": [0.5_f64, 0.5_f64, 0.5_f64], "max_frames": 1024,
                        "max_pixels": 4194304, "merge_size": 2, "min_frames": 2,
                        "min_pixels": 4096, "patch_size": 16, "resample": 1,
                        "rescale_factor": 0.00392156862745098_f64,
                        "size": {"longest_edge": 4194304, "shortest_edge": 4096},
                        "spatial_patch_size": 1, "temporal_patch_size": 1,
                        "timestamp_token_per_frame": 6, "timestamp_token_reserve": 1000,
                        "video_max_image_size": 1024
                    },
                    "processor_class": "HYV4VLProcessor",
                    "video_processor": {
                        "do_convert_rgb": true, "do_normalize": true, "do_rescale": true,
                        "do_resize": true, "do_sample_frames": false, "fps": 2,
                        "image_mean": [0.5_f64, 0.5_f64, 0.5_f64],
                        "image_std": [0.5_f64, 0.5_f64, 0.5_f64], "max_frames": 1024,
                        "max_pixels": 4194304, "merge_size": 2, "min_frames": 2,
                        "min_pixels": 4096, "patch_size": 16, "resample": 1,
                        "rescale_factor": 0.00392156862745098_f64, "return_metadata": false,
                        "size": {"longest_edge": 4194304, "shortest_edge": 4096},
                        "spatial_patch_size": 1, "temporal_patch_size": 1,
                        "timestamp_token_per_frame": 6, "timestamp_token_reserve": 1000,
                        "video_max_image_size": 1024,
                        "video_processor_type": "HYV4VLVideoProcessor"
                    }
                }),
            ),
            (
                "tokenizer_config.json",
                serde_json::json!({
                    "image_start_token": "<｜hy_image▁start:opensource｜>",
                    "image_end_token": "<｜hy_image▁end:opensource｜>",
                    "image_token": "<｜hy_image▁pad:opensource｜>",
                    "processor_class": "HYV4VLProcessor"
                }),
            ),
            (
                "tokenizer.json",
                added_tokens_in_vocab(&[
                    (120118, "<｜hy_image▁start:opensource｜>"),
                    (120119, "<｜hy_image▁end:opensource｜>"),
                    (120120, "<｜hy_image▁pad:opensource｜>"),
                    (120121, "<｜hy_image▁newline:opensource｜>"),
                    (120122, "<｜hy_video▁start:opensource｜>"),
                    (120123, "<｜hy_video▁end:opensource｜>"),
                    (120124, "<｜hy_video▁pad:opensource｜>"),
                ]),
            ),
        ])
    }

    /// The `<im_patch>`, `<im_start>`, `<im_end>`, `<patch_start>`, `<patch_end>`
    /// and `<patch_newline>` ids of stepfun-ai/step3, Step-3.7-Flash and
    /// Step-5-Preview.
    const STEP3_IDS: [u32; 6] = [128001, 128000, 128002, 128003, 128005, 128004];

    /// A Step3-VL family checkpoint: its `config.json`, with the vision
    /// geometry of the real checkpoints, the processor file when it ships one,
    /// and the six image tokens of its tokenizer.
    fn step3_model_dir(
        mut config: serde_json::Value,
        processor: bool,
        ids: [u32; 6],
    ) -> tempfile::TempDir {
        config["understand_projector_stride"] = 2.into();
        config["vision_config"] = serde_json::json!({"patch_size": 14});
        let names = [
            "<im_patch>",
            "<im_start>",
            "<im_end>",
            "<patch_start>",
            "<patch_end>",
            "<patch_newline>",
        ];
        let tokens: Vec<_> = ids.into_iter().zip(names).collect();
        let mut files = vec![
            ("config.json", config),
            ("tokenizer.json", added_tokens(&tokens)),
        ];
        if processor {
            files.push((
                "processor_config.json",
                serde_json::json!({
                    "auto_map": {"AutoProcessor": "processing_step3.Step3VLProcessor"}
                }),
            ));
        }
        model_dir(&files)
    }

    /// stepfun-ai/step3, Step-3.7-Flash, Step-5-Preview and Step3-VL-10B, one
    /// for each model type of the family.
    fn step3_model_dirs() -> [(&'static str, tempfile::TempDir, [u32; 6]); 4] {
        [
            (
                "step3_vl",
                step3_model_dir(
                    serde_json::json!({
                        "model_type": "step3_vl",
                        "image_token_id": 128001,
                        "auto_map": {"AutoConfig": "configuration_step3.Step3VLConfig"}
                    }),
                    true,
                    STEP3_IDS,
                ),
                STEP3_IDS,
            ),
            (
                "step3p7",
                step3_model_dir(
                    serde_json::json!({
                        "model_type": "step3p7",
                        "image_token_id": 128001,
                        "auto_map": {
                            "AutoConfig": "configuration_step3p7.Step3p7Config",
                            "AutoProcessor": "processing_step3.Step3VLProcessor"
                        }
                    }),
                    false,
                    STEP3_IDS,
                ),
                STEP3_IDS,
            ),
            (
                "step5_vl",
                step3_model_dir(
                    serde_json::json!({"model_type": "step5_vl", "image_token_id": 128001}),
                    false,
                    STEP3_IDS,
                ),
                STEP3_IDS,
            ),
            (
                "step_robotics",
                step3_model_dir(
                    serde_json::json!({
                        "model_type": "step_robotics",
                        "image_token_id": 151679,
                        "auto_map": {"AutoConfig": "configuration_step_vl.StepRoboticsConfig"}
                    }),
                    true,
                    [151679, 151680, 151681, 151689, 151690, 151691],
                ),
                [151679, 151680, 151681, 151689, 151690, 151691],
            ),
        ]
    }

    /// The `params.json`, `processor_config.json` and `config.json` of
    /// mistralai/Mistral-Large-4-1T-A52B, trimmed.
    fn pixtral_model_dir() -> tempfile::TempDir {
        model_dir(&[
            (
                "params.json",
                serde_json::json!({
                    "vision_encoder": {
                        "image_token_id": 10, "image_break_token_id": 12,
                        "image_end_token_id": 13, "intermediate_size": 6144,
                        "num_hidden_layers": 30, "num_attention_heads": 16,
                        "mm_projector_id": "patch_merge", "spatial_merge_size": 2,
                        "hidden_size": 2048, "num_channels": 3, "image_size": 1540,
                        "max_image_size": 1540, "patch_size": 14, "rope_theta": 10000.0_f64,
                        "add_pre_mm_projector_layer_norm": true, "adapter_bias": false
                    }
                }),
            ),
            (
                "processor_config.json",
                serde_json::json!({
                    "image_break_token": "[IMG_BREAK]", "image_end_token": "[IMG_END]",
                    "image_processor": {
                        "do_convert_rgb": true, "do_normalize": true, "do_pad": true,
                        "do_rescale": true, "do_resize": true,
                        "image_mean": [0.48145466_f64, 0.4578275_f64, 0.40821073_f64],
                        "image_processor_type": "PixtralImageProcessor",
                        "image_std": [0.26862954_f64, 0.26130258_f64, 0.27577711_f64],
                        "patch_size": 14, "resample": 3,
                        "rescale_factor": 0.00392156862745098_f64,
                        "size": {"longest_edge": 1540}
                    },
                    "image_token": "[IMG]", "patch_size": 14,
                    "processor_class": "PixtralProcessor", "spatial_merge_size": 2
                }),
            ),
            (
                "config.json",
                serde_json::json!({"model_type": "mistral_large4", "image_token_index": 10}),
            ),
        ])
    }

    /// Trimmed from amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4.
    fn muse_spark_model_dir() -> tempfile::TempDir {
        model_dir(&[
            (
                "config.json",
                serde_json::json!({
                    "model_type": "muse_spark", "image_token_id": 200092,
                    "video_token_id": 200091, "audio_token_id": 200038,
                    "vision_config": {"patch_size": 14, "merge_size": 2, "patch_temporal": 2}
                }),
            ),
            (
                "processor_config.json",
                serde_json::json!({
                    "image_processor": {
                        "do_convert_rgb": true, "do_normalize": true, "do_rescale": true,
                        "do_resize": true, "image_mean": [0.5_f64, 0.5_f64, 0.5_f64],
                        "image_processor_type": "MuseGlimmerImageProcessor",
                        "image_std": [0.5_f64, 0.5_f64, 0.5_f64], "max_image_tokens": 4096,
                        "merge_size": 2, "patch_size": 14, "resample": 1,
                        "rescale_factor": 0.00392156862745098_f64, "temporal_patch_size": 2
                    },
                    "processor_class": "MuseSparkProcessor"
                }),
            ),
            (
                "tokenizer.json",
                added_tokens(&[
                    (200080, "<|image_start|>"),
                    (200081, "<|image_end|>"),
                    (200092, "<|patch|>"),
                ]),
            ),
        ])
    }

    /// The image keys of `inference/config.json` in
    /// deepseek-ai/DeepSeek-V4.1-Flash, as `config.json`. The checkpoint ships no
    /// processor file. `deepseek_v4` is the other model type that the crate
    /// resolves to this family; no DeepSeek-V4 checkpoint was read for it.
    fn deepseek_v41_model_dir(model_type: &str) -> tempfile::TempDir {
        model_dir(&[(
            "config.json",
            serde_json::json!({
                "model_type": model_type, "image_token_id": 129264,
                "vision_patch_size": 14, "vision_downsample_ratio": 3,
                "vision_min_pixels": 295936, "vision_max_n_token": 1024,
                "vision_max_wh_ratio": null
            }),
        )])
    }

    /// thinkingmachines/Inkling-Small. Its `config.json` names no image token;
    /// `image_token_id` adds one.
    fn inkling_model_dir(image_token_id: Option<TokenIdType>) -> tempfile::TempDir {
        let mut config = serde_json::json!({
            "model_type": "inkling_mm_model",
            "vision_config": {
                "vision_encoder_type": "hmlp", "decoder_dmodel": 4096, "patch_size": 40,
                "temporal_patch_size": 2, "n_channels": 3, "n_layers": 4,
                "use_vision_norm": true
            }
        });
        if let Some(id) = image_token_id {
            config["image_token_id"] = id.into();
        }
        model_dir(&[
            ("config.json", config),
            ("processor_config.json", serde_json::json!({})),
        ])
    }

    /// One newly routed checkpoint: its name, files, the id that marks an
    /// image in the prompt, the id at feature positions, the token count of
    /// its reference processor for some image sizes, and the expansion of one
    /// image.
    struct NewFamily {
        name: &'static str,
        dir: tempfile::TempDir,
        placeholder: TokenIdType,
        feature: TokenIdType,
        counts: Vec<((u32, u32), usize)>,
        image: (u32, u32),
        expansion: Vec<Run>,
    }

    /// One run of an image's expansion.
    #[derive(Clone, Copy)]
    enum Run {
        /// Feature positions.
        Features(usize),
        /// One fixed id, such as a marker or a separator.
        Id(TokenIdType),
    }

    /// The checkpoints that route images exactly only because
    /// `dynamo-multimodal` resolves them. The counts are those of each
    /// family's reference processor, from the crate's recorded parity tables
    /// (`tests/fixtures/mm_parity/<table>.json`, and
    /// `tests/fixtures/muse_spark/cases.json`): the growth of the prompt for
    /// one image. Each comment names the table and the processors that it
    /// records with these counts. None is a count that an engine reported
    /// behind Dynamo.
    fn new_families() -> Vec<NewFamily> {
        use Run::{Features, Id};
        // 800x600 gives one row of two patches before the global view.
        let step3_counts = vec![((96, 80), 171), ((800, 600), 337), ((2048, 1536), 1169)];
        let mut families = vec![
            // `deepseek-v4.1-flash.json`: the checkpoint's own code and SGLang
            // a8f2d96a8f, deepseek-ai/DeepSeek-V4.1-Flash 314113f8.
            NewFamily {
                name: "deepseek_v41",
                dir: deepseek_v41_model_dir("deepseek_v41"),
                placeholder: 129264,
                feature: 129264,
                counts: vec![((96, 80), 194), ((800, 600), 317), ((2048, 1536), 1001)],
                image: (96, 80),
                expansion: vec![Features(194)],
            },
            NewFamily {
                name: "deepseek_v4",
                dir: deepseek_v41_model_dir("deepseek_v4"),
                placeholder: 129264,
                feature: 129264,
                counts: vec![((96, 80), 194), ((800, 600), 317), ((2048, 1536), 1001)],
                image: (96, 80),
                expansion: vec![Features(194)],
            },
            // `hy4.json`: transformers 5.27.0 and vLLM 0.35.0, tencent/Hy4
            // d5189e50.
            NewFamily {
                name: "hy_v4_vl",
                dir: hy_v4_vl_model_dir(),
                placeholder: 120120,
                feature: 120120,
                counts: vec![((96, 80), 8), ((800, 600), 494), ((2048, 1536), 3120)],
                image: (96, 80),
                expansion: vec![Features(8)],
            },
            // `gemma-4-31B-it.json`: transformers 5.19.0 and vLLM 4e3463c87,
            // google/gemma-4-31B-it 842da379.
            NewFamily {
                name: "gemma4",
                dir: gemma4_model_dir(false),
                placeholder: 258880,
                feature: 258880,
                counts: vec![((96, 80), 272), ((800, 600), 268), ((10, 1100), 177)],
                image: (96, 80),
                expansion: vec![Id(255999), Features(270), Id(258882)],
            },
            // `gemma-4-12B.json`: transformers 5.19.0 and vLLM 4e3463c87,
            // google/gemma-4-12B 1a2c7729.
            NewFamily {
                name: "gemma4_unified",
                dir: gemma4_model_dir(true),
                placeholder: 258880,
                feature: 258880,
                counts: vec![((96, 80), 272), ((800, 600), 268), ((10, 1100), 177)],
                image: (96, 80),
                expansion: vec![Id(255999), Features(270), Id(258882)],
            },
            // `muse_spark/cases.json`: SGLang `muse_spark_omni.py` bef644bb,
            // amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4 17159bf7.
            NewFamily {
                name: "muse_spark",
                dir: muse_spark_model_dir(),
                placeholder: 200092,
                feature: 200092,
                counts: vec![((100, 76), 14), ((64, 64), 11), ((800, 600), 590)],
                image: (100, 76),
                expansion: vec![Id(200080), Features(12), Id(200081)],
            },
            // `mistral-large-4.json`: transformers 5.19.0, and vLLM 4e3463c87
            // on its `PixtralProcessor` path, mistralai/Mistral-Large-4-1T-A52B
            // af26e786. Three rows of four, each closed by `[IMG_BREAK]` or
            // `[IMG_END]`.
            NewFamily {
                name: "mistral_large4",
                dir: pixtral_model_dir(),
                placeholder: 10,
                feature: 10,
                counts: vec![((96, 80), 15), ((800, 600), 660), ((2048, 1536), 2352)],
                image: (96, 80),
                expansion: vec![
                    Features(4),
                    Id(12),
                    Features(4),
                    Id(12),
                    Features(4),
                    Id(13),
                ],
            },
            // `inkling-small.json`, its `sglang` column: SGLang a8f2d96a8f,
            // thinkingmachines/Inkling-Small 8cc5877b; transformers 5.19.0
            // gives 6, 24 and 63. No published Inkling config names an image
            // token, so no checkpoint is known to take this path: see
            // `inkling_without_an_image_token_id_gets_no_processor`.
            NewFamily {
                name: "inkling_mm_model",
                dir: inkling_model_dir(Some(64000)),
                placeholder: 64000,
                feature: 64000,
                counts: vec![((96, 80), 20), ((200, 150), 88), ((333, 251), 221)],
                image: (96, 80),
                expansion: vec![Features(20)],
            },
            // `llama-4-scout.json`: transformers 5.19.0,
            // meta-llama/Llama-4-Scout-17B-16E-Instruct 92f3b159. The prompt
            // marks an image with `<|image|>` (200090); the features sit at
            // `<|patch|>` (200092). One tile: `<|image_start|>`, `<|image|>`,
            // 144 patches, `<|image_end|>`.
            NewFamily {
                name: "llama4",
                dir: llama4_model_dir(),
                placeholder: 200090,
                feature: 200092,
                counts: vec![((96, 80), 147), ((800, 600), 1017), ((2048, 1536), 1887)],
                image: (96, 80),
                expansion: vec![Id(200080), Id(200090), Features(144), Id(200081)],
            },
        ];
        // `step3.json` and `step-3.7-flash.json`: transformers 5.19.0 and vLLM
        // 4e3463c87, stepfun-ai/step3 e2d67fc9 and stepfun-ai/Step-3.7-Flash
        // 5f624407.
        for (name, dir, ids) in step3_model_dirs() {
            let [patch, start, end, patch_start, patch_end, _newline] = ids;
            families.push(NewFamily {
                name,
                dir,
                placeholder: patch,
                feature: patch,
                counts: step3_counts.clone(),
                image: (800, 600),
                expansion: vec![
                    Id(patch_start),
                    Features(81),
                    Id(patch_end),
                    Id(patch_start),
                    Features(81),
                    Id(patch_end),
                    Id(start),
                    Features(169),
                    Id(end),
                ],
            });
        }
        families
    }

    #[test]
    fn newly_routed_families_count_like_their_reference_processor() {
        for family in new_families() {
            let name = family.name;
            let processor = counter(family.dir.path());
            // A worker gets the id of the feature positions.
            assert_eq!(
                resolve_exact_routing_image_token_id(
                    "/models/internal-checkpoint",
                    family.dir.path()
                ),
                Some(family.feature),
                "{name}"
            );
            assert_eq!(
                processor.placeholder_token_id(),
                family.placeholder,
                "{name}"
            );
            assert!(!processor.uses_request_context_budget(), "{name}");
            for ((w, h), expected) in family.counts {
                assert_eq!(
                    processor.count_tokens(w, h).unwrap(),
                    expected,
                    "{name} {w}x{h}"
                );
            }
            for runtime in [
                ImageRoutingRuntime::BackendNeutral,
                ImageRoutingRuntime::VllmNativeGenerate,
            ] {
                assert!(
                    ImageRoutingProcessor::try_new_for_runtime(
                        "/models/internal-checkpoint",
                        family.dir.path(),
                        runtime
                    )
                    .is_ok(),
                    "{name}"
                );
            }
        }
    }

    #[test]
    fn newly_routed_families_follow_the_crate_layout() {
        for family in new_families() {
            let name = family.name;
            let placeholder = family.placeholder;
            let processor = counter(family.dir.path());
            let expansion = processor
                .expand_images(
                    &[7, placeholder, 8],
                    &[family.image],
                    16384,
                    &RoutingTestTokenizer,
                )
                .unwrap();
            let mut expected = ExpandedImages {
                tokens: vec![7],
                spans: Vec::new(),
                feature_ranges: vec![Vec::new()],
                merges_feature_runs: false,
            };
            for run in &family.expansion {
                match *run {
                    Run::Features(n) => {
                        let start = expected.tokens.len();
                        (expected.tokens).extend(std::iter::repeat_n(family.feature, n));
                        expected.feature_ranges[0].push(start..start + n);
                    }
                    Run::Id(id) => expected.tokens.push(id),
                }
            }
            expected.spans.push(1..expected.tokens.len());
            expected.tokens.push(8);
            assert_eq!(expansion, expected, "{name}");
            // The count is the image's whole span.
            let (w, h) = family.image;
            assert_eq!(
                processor.count_tokens(w, h).unwrap(),
                expansion.spans[0].len(),
                "{name}"
            );
            assert_eq!(
                expansion.has_structural_tokens(),
                family.expansion.len() > 1,
                "{name}"
            );
            // A prompt without the placeholder disables exact routing.
            assert!(
                processor
                    .expand_images(&[7, 8], &[family.image], 16384, &RoutingTestTokenizer)
                    .is_err(),
                "{name}"
            );
        }
    }

    /// Pins the routing tokens of each newly routed family, as
    /// `image_routing_tokens_are_pinned_for_each_family` does for the families
    /// that were routed before. The values were recorded from this code, so
    /// they show a later change; they are not a reference from an engine.
    #[test]
    fn image_routing_tokens_are_pinned_for_each_newly_routed_family() {
        type Pinned = [Option<(usize, u64)>; 8];
        // Checkpoints that resolve to one spec share their tokens.
        let pinned: [(&[&str], Pinned); 9] = [
            (
                &["deepseek_v41", "deepseek_v4"][..],
                [
                    Some((970, 0x4adbaf6016794326)),
                    Some((971, 0x8012b652ee2ab5b4)),
                    Some((1155, 0x7eec7990c8d0561e)),
                    Some((1156, 0xf46ad434eba43638)),
                    Some((1354, 0x43c1c68b3705115d)),
                    Some((1355, 0xc7656ddc7dac2356)),
                    None,
                    None,
                ],
            ),
            (
                &["hy_v4_vl"][..],
                [
                    Some((2076, 0x109872f5bcab728b)),
                    Some((2077, 0xa55c200c3ca8bee1)),
                    Some((2287, 0x1fc9eca031ea4a18)),
                    Some((2288, 0x8795750e5b53a866)),
                    Some((2297, 0x735b664aa2e88ea5)),
                    Some((2298, 0x2377ea8236a8209e)),
                    None,
                    None,
                ],
            ),
            (
                &["gemma4", "gemma4_unified"][..],
                [
                    Some((268, 0x7b9b3eb3b01c6a09)),
                    Some((269, 0xbccbe6162ba83d2)),
                    Some((527, 0xd8922cc4514e0c9f)),
                    Some((528, 0x1462e67c8b495ef6)),
                    Some((785, 0x3004c891930e9878)),
                    Some((786, 0x90349da2f050d1b0)),
                    Some((526, 0xf7a2a1c60e6eb31b)),
                    Some((527, 0xaf25e79cbbc4c167)),
                ],
            ),
            (
                &["muse_spark"][..],
                [
                    Some((2695, 0xd18609b8872e5d00)),
                    Some((2696, 0xd7d2f13a21c7fe0b)),
                    Some((2954, 0x6553a90084d56d97)),
                    Some((2955, 0xb62063504fe75a1c)),
                    Some((2958, 0x5d3d7bb077433536)),
                    Some((2959, 0xd8f6b310811eacc)),
                    Some((2953, 0x5c409b4bd8980be9)),
                    Some((2954, 0x27f1ed0dc5a4f013)),
                ],
            ),
            (
                &["mistral_large4"][..],
                [
                    Some((1738, 0xf094a9f63ab0c420)),
                    Some((1739, 0x158dad769bc6169c)),
                    Some((2011, 0x5c2e9b92b678eea9)),
                    Some((2012, 0x3919a0aae8382816)),
                    Some((2014, 0xa84145f0d6e66095)),
                    Some((2015, 0x9ab89a2dd6c59b56)),
                    Some((2010, 0x785530cb06cfc51b)),
                    Some((2011, 0xc7d570fb29fa6576)),
                ],
            ),
            (
                &["inkling_mm_model"][..],
                [
                    Some((1510, 0xcebb6f72ece85faa)),
                    Some((1511, 0x24717e71ae5672e8)),
                    Some((2040, 0x740bf8bb95e1bea2)),
                    Some((2041, 0x3cb112a6ff560156)),
                    Some((2042, 0x9fbc854fd310cce)),
                    Some((2043, 0xe76c0a5b69aa32ae)),
                    None,
                    None,
                ],
            ),
            (
                &["llama4"][..],
                [
                    Some((2324, 0x840598c956ddd8bb)),
                    Some((2325, 0x60c7934024c1eeb7)),
                    Some((3052, 0x9af80d262fb4ac2e)),
                    Some((3053, 0x313ef071d2a550ef)),
                    Some((3200, 0xfe05ca43e6fe0a84)),
                    Some((3201, 0xe18f56e8342de424)),
                    Some((3051, 0xc897d416d5714f40)),
                    Some((3052, 0x7b2fbfa22caabcee)),
                ],
            ),
            (
                &["step3_vl", "step3p7", "step5_vl"][..],
                [
                    Some((838, 0xe461bce3cf5ff654)),
                    Some((839, 0x2b0b6f22c2a78b6d)),
                    Some((1010, 0x6e97766546329936)),
                    Some((1011, 0xa1acdf61c581723)),
                    Some((1182, 0x23ea5efee42fd1d4)),
                    Some((1183, 0xe909378bd5dd8ee9)),
                    Some((1009, 0x278881891de33061)),
                    Some((1010, 0xa5a697e87bb3fd4d)),
                ],
            ),
            (
                &["step_robotics"][..],
                [
                    Some((838, 0x8a77d73f45570bdf)),
                    Some((839, 0xb9338d79429a24f1)),
                    Some((1010, 0xb897bac113cdcdb4)),
                    Some((1011, 0x41f42fc9355686f2)),
                    Some((1182, 0x4835b6e5bd049623)),
                    Some((1183, 0x767c2d139a1203c3)),
                    Some((1009, 0x469672497ba60cb9)),
                    Some((1010, 0x6c96724a5b9902f6)),
                ],
            ),
        ];
        let pinned: Vec<(&str, Pinned)> = (pinned.iter())
            .flat_map(|(names, pinned)| names.iter().map(move |name| (*name, *pinned)))
            .collect();
        let families = new_families();
        assert_eq!(
            families
                .iter()
                .map(|family| family.name)
                .collect::<Vec<_>>(),
            pinned.iter().map(|(name, _)| *name).collect::<Vec<_>>()
        );
        for (family, (name, pinned)) in families.iter().zip(pinned) {
            let placeholder = family.placeholder;
            let counter = counter(family.dir.path());
            let mut routed = Vec::new();
            for count in 1..=3 {
                // 1007 <image> 1008 <image> 1009 <image> 1010: text ids that
                // no family here reads as a token of its own.
                let mut prompt = vec![1007];
                for image in 0..count {
                    prompt.extend([placeholder, 1008 + image as TokenIdType]);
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
            // runs is refused; one that closes each image with a fixed id is
            // routed.
            for prepend_bos in [None, Some(1)] {
                routed.push(parity_expand(
                    &counter,
                    placeholder,
                    prepend_bos,
                    &parity_images(2),
                    &[1007, placeholder, placeholder, 1008],
                ));
            }
            assert_eq!(routed, pinned, "{name}");
        }
    }

    fn png_data_url(width: u32, height: u32) -> String {
        use base64::Engine;

        let mut png = std::io::Cursor::new(Vec::new());
        ::image::DynamicImage::new_rgb8(width, height)
            .write_to(&mut png, ::image::ImageFormat::Png)
            .unwrap();
        format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(png.into_inner())
        )
    }

    #[test]
    fn generate_routes_only_images_that_are_one_bare_feature_run() {
        let url = png_data_url(96, 80);
        let (deepseek, gemma4) = (
            deepseek_v41_model_dir("deepseek_v41"),
            gemma4_model_dir(false),
        );
        // DeepSeek-V4.1 writes 194 feature ids for the image. Gemma 4 also
        // writes `<|image>` and `<image|>` around them.
        for (dir, placeholder, routed) in [
            (deepseek.path(), 129264, Some((2 + 194, 1))),
            (gemma4.path(), 258880, None),
        ] {
            let counter = counter(dir);
            assert!(counter.supports_generate_image_routing());
            let routing = ImageRoutingInputs {
                tokenizer: &RoutingTestTokenizer,
                counter: &counter,
                image_token_id: placeholder,
                prepend_bos: None,
                context_length: 16384,
                block_size: 16,
                dimension_policy: RoutingImageDimensionPolicy::Encoded,
                // As the Generate path sets it.
                track_fixed_tokens: false,
            }
            .data_url_image_routing(&[7, placeholder, 8], &[url.as_str()]);
            assert_eq!(
                routing.map(|(info, hashes)| (info.expanded_prompt_len, hashes.len())),
                routed,
                "{}",
                dir.display()
            );
        }
    }

    /// Llama 4 marks an image with `<|image|>` and has its features at
    /// `<|patch|>`. The request gate counts the first, a worker rewrites the
    /// runs of the second, and the layout is the one of transformers 5.19.0
    /// (`llama-4-scout.json`): for 800x600, two rows of three tiles, then
    /// `<|image|>` and the whole-image tile, 1017 tokens in all.
    #[test]
    fn llama4_is_routed_at_its_image_marker() {
        let dir = llama4_model_dir();
        let facts = spec_from_model_dir(dir.path())
            .unwrap()
            .model_facts()
            .unwrap();
        assert_eq!(facts.image_marker, Marker::Id(200090));
        assert_eq!(facts.token_ids.image, 200092);
        let processor = counter(dir.path());
        assert_eq!(processor.placeholder_token_id(), 200090);
        assert_eq!(processor.feature_token_id, 200092);

        let expansion = processor
            .expand_images(&[7, 200090, 8], &[(800, 600)], 16384, &RoutingTestTokenizer)
            .unwrap();
        let mut expected = vec![7, 200080];
        let mut feature_ranges = Vec::new();
        let mut tile = |expected: &mut Vec<TokenIdType>, closing: TokenIdType| {
            feature_ranges.push(expected.len()..expected.len() + 144);
            expected.extend([200092; 144]);
            expected.push(closing);
        };
        for _row in 0..2 {
            for separator in [200084, 200084, 200085] {
                tile(&mut expected, separator);
            }
        }
        expected.push(200090);
        tile(&mut expected, 200081);
        expected.push(8);
        assert_eq!(expansion.tokens, expected);
        assert_eq!(expansion.spans.len(), 1);
        assert_eq!(expansion.spans[0], 1..1 + 1017);
        assert_eq!(expansion.feature_ranges, [feature_ranges]);

        // The feature id in the prompt is no placeholder.
        assert!(
            processor
                .expand_images(&[7, 200092, 8], &[(800, 600)], 16384, &RoutingTestTokenizer)
                .is_err()
        );
    }

    /// LLaVA-1.5 and LLaVA-NeXT resolve in `dynamo-multimodal`, which counts
    /// their images as transformers 5.19.0 does (`llava-1.5.json` and
    /// `llava-v1.6-mistral-7b.json`). They get no processor all the same:
    /// routing would put the BOS id of `add_bos_token` in front of the prompt,
    /// and the engine's prompt is reported not to hold it (#19873). A wrong
    /// prediction must not be silent, so the families stay on text-prefix
    /// routing until that rule is decided.
    #[test]
    fn llava_families_get_no_processor_until_the_bos_rule_is_decided() {
        let model_id = "/models/internal-checkpoint";
        for (dir, image, count) in [
            (llava_model_dir(), (96, 80), 576),
            (llava_next_model_dir(), (96, 80), 1272),
        ] {
            let spec = spec_from_model_dir(dir.path()).unwrap();
            assert!(matches!(
                spec,
                ProcessorSpec::Llava(_) | ProcessorSpec::LlavaNext(_)
            ));
            let image = MediaMetadata::Image {
                width: image.0,
                height: image.1,
            };
            let family = build_processor(spec).unwrap();
            assert_eq!(family.num_media_tokens(&image).unwrap(), count);
            assert_eq!(
                ImageRoutingProcessor::try_new(model_id, dir.path())
                    .err()
                    .unwrap()
                    .to_string(),
                "mm-routing: model_id=\"/models/internal-checkpoint\" is a LLaVA family, whose BOS \
                 id for routing is not decided"
            );
            assert_eq!(
                resolve_exact_routing_image_token_id(model_id, dir.path()),
                None
            );
            for runtime in [
                ImageRoutingRuntime::BackendNeutral,
                ImageRoutingRuntime::VllmNativeGenerate,
            ] {
                assert!(
                    ImageRoutingProcessor::try_new_for_runtime(model_id, dir.path(), runtime)
                        .is_err()
                );
            }
        }
    }

    /// Phi-3 Vision resolves in `dynamo-multimodal`, which lays out its
    /// images at one tag `-k` for image k, as the checkpoint's processor
    /// writes it. The frontend's prompt holds the text tokens of
    /// `<|image_1|>` and no tag, so the family gets no processor.
    #[test]
    fn phi3_vision_marks_images_with_ordinal_ids_and_gets_no_processor() {
        let model_id = "/models/internal-checkpoint";
        let dir = phi3_v_model_dir();
        let spec = spec_from_model_dir(dir.path()).unwrap();
        assert!(matches!(spec, ProcessorSpec::Phi3V(_)));
        assert_eq!(
            spec.model_facts().unwrap().image_marker,
            Marker::Ordinal(32044)
        );
        assert_eq!(
            ImageRoutingProcessor::try_new(model_id, dir.path())
                .err()
                .unwrap()
                .to_string(),
            "mm-routing: model_id=\"/models/internal-checkpoint\" marks each image with its own \
             ordinal id"
        );
        assert_eq!(
            resolve_exact_routing_image_token_id(model_id, dir.path()),
            None
        );

        let image = [MediaMetadata::Image {
            width: 800,
            height: 600,
        }];
        let family = build_processor(spec).unwrap();
        assert!(family.layout_from_metadata(&[7, 32044, 8], &image).is_err());
        let layout = family.layout_from_metadata(&[7, -1, 8], &image).unwrap();
        let expanded = apply_token_layout(&[7, -1, 8], &layout).unwrap();
        // 757 tokens for the image: transformers 5.19.0 on the checkpoint
        // (`phi-3.5-vision.json`).
        let mut expected = vec![7];
        expected.extend([-1; 757]);
        expected.push(8);
        assert_eq!(expanded.input_ids, expected);
    }

    /// Inkling resolves in `dynamo-multimodal` with SGLang's placeholder, which
    /// is no token of the tokenizer.
    #[test]
    fn inkling_without_an_image_token_id_gets_no_processor() {
        let dir = inkling_model_dir(None);
        let spec = spec_from_model_dir(dir.path()).unwrap();
        assert!(matches!(spec, ProcessorSpec::Inkling(_)));
        assert_eq!(spec.model_facts().unwrap().token_ids.image, -101);
        let model_id = "thinkingmachines/Inkling-Small";
        assert_eq!(
            ImageRoutingProcessor::try_new(model_id, dir.path())
                .err()
                .unwrap()
                .to_string(),
            "mm-routing: image token id is negative"
        );
        assert_eq!(
            resolve_exact_routing_image_token_id(model_id, dir.path()),
            None
        );
    }
}
