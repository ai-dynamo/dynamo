// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Common image-token accounting and placeholder resolution for MM-aware routing.
//!
//! The families that `dynamo-multimodal` plans use its planners. Nemotron,
//! whose routing contract cannot be expressed by a per-image interface, uses a
//! focused adapter in this module tree. Other model types get no processor, so
//! MM-aware routing is off for them.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow};

use dynamo_frontend_protocols::TokenIdType;
use dynamo_tokenizers::traits::Tokenizer as RuntimeTokenizer;

use super::{dmm, nemotron};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImagePromptKind {
    /// The rendered prompt already contains any model-specific wrapper; only
    /// the single image pad is replaced by the per-image feature-token run.
    RepeatedPad,
    /// Kimi-K3's renderer emits one structural `<|media_pad|>` per image, but
    /// the backend replaces it with a dimension-bearing media block.
    KimiK3,
    /// vLLM wraps each expanded image-token run in `<img>` and `</img>`.
    Nemotron,
}

/// Maps image dimensions to model-visible token counts using the model's HF
/// configuration. Most processors count each image independently; Nemotron's
/// dynamic path also consumes request-wide context.
pub struct ImageRoutingProcessor {
    processor: Box<dyn ImageRoutingBackend>,
    model_id: String,
}

/// Runtime contract available to an exact-routing image processor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ImageRoutingRuntime {
    BackendNeutral,
    VllmNativeGenerate,
}

/// Model-family behavior needed to construct a backend-exact routing prompt.
///
/// Per-image processors use the default behavior. Adapters such as Nemotron
/// override the request-wide or runtime-specific pieces
/// without leaking model checks into the generic preprocessor.
pub(super) trait ImageRoutingBackend: Send + Sync {
    fn count_tokens(&self, width: u32, height: u32) -> Result<usize>;

    fn count_tokens_for_images(
        &self,
        dimensions: &[(u32, u32)],
        _max_model_len: usize,
        _text_prompt_len: usize,
    ) -> Result<Vec<usize>> {
        dimensions
            .iter()
            .map(|&(width, height)| self.count_tokens(width, height))
            .collect()
    }

    /// Check model-specific layout constraints before expanding placeholders.
    /// The default applies no constraints.
    fn validate_image_prompt(
        &self,
        _token_ids: &[TokenIdType],
        _dimensions: &[(u32, u32)],
    ) -> Result<()> {
        Ok(())
    }

    fn uses_request_context_budget(&self) -> bool {
        false
    }

    fn validate_runtime(&self, _runtime: ImageRoutingRuntime) -> Result<()> {
        Ok(())
    }

    fn routing_prompt_kind(&self) -> Option<ImagePromptKind>;

    /// The chat-template image placeholder, when the planner's configuration
    /// owns it.
    fn placeholder_token_id(&self) -> Option<TokenIdType> {
        None
    }

    fn context_budget_prompt(
        &self,
        _formatted_prompt: &str,
        _image_count: usize,
    ) -> Result<String> {
        Err(anyhow!(
            "image processor does not use request-context budgeting"
        ))
    }
}

impl ImageRoutingProcessor {
    /// Returns `Err` when the processor configuration is missing or invalid,
    /// or neither `dynamo-multimodal` nor the Nemotron adapter handles
    /// `model_type`. Every processor needs `config.json` plus
    /// `preprocessor_config.json`; `glm5_next` and Kimi-K3 also accept the
    /// nested `processor_config.json` when that file is absent. Callers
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
    pub fn try_new(model_id: &str, model_type: Option<&str>, model_dir: &Path) -> Result<Self> {
        if let Some(model_type) = model_type.filter(|t| dmm::supports_model_type(t)) {
            return Ok(Self {
                processor: Box::new(dmm::DmmImageRoutingBackend::try_new(model_type, model_dir)?),
                model_id: model_id.to_string(),
            });
        }
        anyhow::ensure!(
            nemotron::supports_model_type(model_type),
            "mm-routing: no image processor for model_id={model_id:?} model_type={model_type:?}"
        );
        let cfg_path = model_dir.join("preprocessor_config.json");
        let json = std::fs::read_to_string(&cfg_path).with_context(|| {
            format!(
                "mm-routing: failed to read preprocessor_config.json at {}",
                cfg_path.display()
            )
        })?;
        let config = serde_json::from_str(&json).with_context(|| {
            format!(
                "mm-routing: failed to parse preprocessor_config.json at {}",
                cfg_path.display()
            )
        })?;
        let model_config = read_json(model_dir, "config.json").ok_or_else(|| {
            anyhow!(
                "mm-routing: failed to read Nemotron Nano Omni config.json at {}",
                model_dir.display()
            )
        })?;
        Ok(Self {
            processor: Box::new(nemotron::NemotronImageTokenCounter::try_from_configs(
                &config,
                &model_config,
            )?),
            model_id: model_id.to_string(),
        })
    }

    /// Construct a processor and validate that its exact-routing contract is
    /// supported by the active backend runtime.
    pub(crate) fn try_new_for_runtime(
        model_id: &str,
        model_type: Option<&str>,
        model_dir: &Path,
        runtime: ImageRoutingRuntime,
    ) -> Result<Self> {
        let processor = Self::try_new(model_id, model_type, model_dir)?;
        processor.processor.validate_runtime(runtime)?;
        Ok(processor)
    }

    /// Count one image. Unsupported geometry must disable exact routing;
    /// callers must not substitute a zero or approximate count on failure.
    pub fn count_tokens(&self, width: u32, height: u32) -> Result<usize> {
        self.processor.count_tokens(width, height)
    }

    pub(crate) fn validate_image_prompt(
        &self,
        token_ids: &[TokenIdType],
        dimensions: &[(u32, u32)],
    ) -> Result<()> {
        self.processor.validate_image_prompt(token_ids, dimensions)
    }

    /// Return backend-exact image counts for one request. Nemotron shares the
    /// remaining context budget across the entire image batch; registry-backed
    /// processors count each image independently.
    pub fn count_tokens_for_images(
        &self,
        dimensions: &[(u32, u32)],
        max_model_len: usize,
        text_prompt_len: usize,
    ) -> Result<Vec<usize>> {
        self.processor
            .count_tokens_for_images(dimensions, max_model_len, text_prompt_len)
    }

    /// Whether exact counting needs a request-wide context budget, as opposed
    /// to only the independent image dimensions.
    pub fn uses_request_context_budget(&self) -> bool {
        self.processor.uses_request_context_budget()
    }

    /// Return the backend-exact prompt shape selected by the processor.
    pub fn routing_prompt_kind(&self) -> Option<ImagePromptKind> {
        self.processor.routing_prompt_kind()
    }

    pub(crate) fn placeholder_token_id(&self) -> Option<TokenIdType> {
        self.processor.placeholder_token_id()
    }

    /// Tokenize the model-specific processor text used to derive a request-wide
    /// image budget without blocking the async frontend runtime.
    pub(crate) async fn context_budget_text_len(
        &self,
        tokenizer: Arc<dyn RuntimeTokenizer>,
        formatted_prompt: Option<&str>,
        image_count: usize,
    ) -> Option<usize> {
        let prompt = match formatted_prompt {
            Some(prompt) => prompt,
            None => {
                tracing::debug!(
                    target: "mm_routing",
                    model = self.model_id(),
                    "rendered prompt unavailable for request-wide image budgeting; skipping MM routing info"
                );
                return None;
            }
        };
        let budget_prompt = match self.processor.context_budget_prompt(prompt, image_count) {
            Ok(prompt) => prompt,
            Err(error) => {
                tracing::warn!(
                    target: "mm_routing",
                    model = self.model_id(),
                    %error,
                    "rendered prompt does not match its image batch; skipping MM routing info"
                );
                return None;
            }
        };
        match tokio::task::spawn_blocking(move || tokenizer.encode(&budget_prompt)).await {
            Ok(Ok(encoding)) => Some(encoding.token_ids().len()),
            Ok(Err(error)) => {
                tracing::warn!(
                    target: "mm_routing",
                    model = self.model_id(),
                    %error,
                    "failed to tokenize request-budgeted image prompt; skipping MM routing info"
                );
                None
            }
            Err(error) => {
                tracing::warn!(
                    target: "mm_routing",
                    model = self.model_id(),
                    %error,
                    "image-budget tokenizer task failed; skipping MM routing info"
                );
                None
            }
        }
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }
}

fn resolve_model_token_with_config(
    model_id: &str,
    config: &serde_json::Value,
) -> Option<TokenIdType> {
    if !nemotron::is_nemotron_config(config) {
        return None;
    }
    let token_id = match nemotron::image_context_token_id(config) {
        Ok(token_id) => token_id,
        Err(error) => {
            tracing::warn!(
                target: "mm_routing",
                model_id = %model_id,
                %error,
                "mm-routing: invalid Nemotron image prompt contract"
            );
            return None;
        }
    };
    tracing::debug!(
        target: "mm_routing",
        model_id = %model_id,
        image_token_id = token_id,
        spec = "nemotron-nano-omni",
        "resolved image-placeholder token id"
    );
    Some(token_id)
}

/// Bundle of routing-side token info resolved from a model's HF JSON
/// configs. All fields default to `None` when the corresponding lookup
/// fails — callers disable the respective routing path without erroring.
///
/// Built by [`resolve_routing_tokens`]; reads `config.json` and
/// `tokenizer_config.json` at most once each.
pub struct RoutingTokens {
    /// Image-placeholder token id from the counter's planner, else Nemotron's
    /// `img_context_token_id` from `config.json`. `None` disables MM-aware
    /// routing.
    pub image_token_id: Option<TokenIdType>,
    /// Token id the chat template emits per image. Read from `config.json`'s
    /// literal `image_token_id` field, falling back to `image_token_id`
    /// above. Equals `image_token_id` for most VLMs; Qwen2-VL / Qwen2.5-VL
    /// emit `<|image_pad|>` here while the per-patch id is `<|vision_pad|>`.
    pub chat_placeholder_token_id: Option<TokenIdType>,
    /// Model-specific shape of the routing-side image prompt, derived from
    /// the same selected vision processor used for image-token counting.
    pub image_prompt_kind: Option<ImagePromptKind>,
    /// `bos_token` string from `tokenizer_config.json` when
    /// `add_bos_token: true`. Caller encodes via its model tokenizer to
    /// produce the routing-side prepend id. `None` for models that don't
    /// prepend BOS.
    pub bos_token_string: Option<String>,
}

impl RoutingTokens {
    /// Return the placeholder id when the static model prerequisites for exact
    /// MM routing are available. The frontend applies runtime tokenizer and
    /// prompt-validation gates separately.
    pub fn exact_routing_image_token_id(
        &self,
        image_token_counter_available: bool,
    ) -> Option<TokenIdType> {
        self.chat_placeholder_token_id
            .filter(|_| image_token_counter_available && self.image_prompt_kind.is_some())
    }
}

/// Resolve all routing-side token info from a model directory in a single
/// pass. Reads `config.json` once for the per-spec image id + chat-template
/// placeholder, and `tokenizer_config.json` once for BOS. Replaces the
/// in-`preprocessor.rs` `read_image_token_id_from_config` /
/// `read_bos_token_from_config` helpers so config parsing lives next to
/// the rest of the MM-routing token resolution. `counter` is the processor
/// already selected for image-token counting, so counting and layout
/// classification share one model-family selection.
pub fn resolve_routing_tokens(
    model_id: &str,
    model_dir: &Path,
    counter: Option<&ImageRoutingProcessor>,
) -> RoutingTokens {
    let config = read_json(model_dir, "config.json");
    let tokenizer_config = read_json(model_dir, "tokenizer_config.json");

    let image_token_id = counter
        .and_then(ImageRoutingProcessor::placeholder_token_id)
        .or_else(|| {
            config
                .as_ref()
                .and_then(|c| resolve_model_token_with_config(model_id, c))
        });
    let chat_placeholder_token_id = config
        .as_ref()
        .and_then(extract_chat_placeholder_from_config)
        .or(image_token_id);
    let image_prompt_kind =
        chat_placeholder_token_id.and(counter.and_then(ImageRoutingProcessor::routing_prompt_kind));
    let bos_token_string = tokenizer_config
        .as_ref()
        .and_then(extract_bos_token_from_tokenizer_config);

    RoutingTokens {
        image_token_id,
        chat_placeholder_token_id,
        image_prompt_kind,
        bos_token_string,
    }
}

/// Resolve the worker-side placeholder id from static model prerequisites.
/// An explicit config token is not enough when the image-token counter or
/// prompt layout is unavailable. Request-time frontend readiness is carried
/// separately by frontend-issued canonical MM UUIDs in worker KV events.
pub fn resolve_exact_routing_image_token_id(
    model_id: &str,
    model_dir: &Path,
) -> Option<TokenIdType> {
    let config = read_json(model_dir, "config.json")?;
    let model_type = config.get("model_type").and_then(serde_json::Value::as_str);
    let counter = ImageRoutingProcessor::try_new(model_id, model_type, model_dir).ok()?;
    resolve_routing_tokens(model_id, model_dir, Some(&counter)).exact_routing_image_token_id(true)
}

/// Read + parse a JSON file under `model_dir`. Warns on read or parse
/// failure (missing files are silent — many models legitimately lack
/// `tokenizer_config.json`). Returns `None` on any error.
fn read_json(model_dir: &Path, filename: &str) -> Option<serde_json::Value> {
    let path = model_dir.join(filename);
    let raw = match std::fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(e) => {
            tracing::warn!(
                target: "mm_routing",
                path = %path.display(),
                err = %e,
                "mm-routing: failed to read {filename}"
            );
            return None;
        }
    };
    match serde_json::from_str(&raw) {
        Ok(v) => Some(v),
        Err(e) => {
            tracing::warn!(
                target: "mm_routing",
                path = %path.display(),
                err = %e,
                "mm-routing: failed to parse {filename}"
            );
            None
        }
    }
}

/// Read the literal `image_token_id` field from a pre-parsed `config.json`.
/// Used by Qwen2-VL / Qwen2.5-VL where the chat-template-emitted placeholder
/// differs from the per-patch expansion token returned by the spec.
fn extract_chat_placeholder_from_config(config: &serde_json::Value) -> Option<TokenIdType> {
    config
        .get("image_token_id")
        .and_then(|x| x.as_u64())
        .and_then(|id| u32::try_from(id).ok())
}

/// Return the `bos_token` string from a pre-parsed `tokenizer_config.json`
/// when `add_bos_token: true`. The routing-side sequence must prepend it to
/// match the backend's HF-processor output (LLaVA-1.5 and other
/// `LlamaTokenizer`-family models). Returns `None` otherwise.
fn extract_bos_token_from_tokenizer_config(cfg: &serde_json::Value) -> Option<String> {
    if !cfg
        .get("add_bos_token")
        .and_then(|x| x.as_bool())
        .unwrap_or(false)
    {
        return None;
    }
    // `bos_token` is usually a plain string ("<s>") but the HF schema also
    // allows it to be an `AddedToken` dict — handle both.
    cfg.get("bos_token").and_then(|x| match x {
        serde_json::Value::String(s) => Some(s.clone()),
        serde_json::Value::Object(o) => o
            .get("content")
            .and_then(|c| c.as_str())
            .map(|s| s.to_owned()),
        _ => None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ModelDeploymentCard, NvCreateChatCompletionRequest, OpenAIPreprocessor,
        RoutingImagePromptLayout,
    };
    use dynamo_frontend_protocols::worker::preprocessor::PreprocessedRequest;

    struct TestImageRoutingBackend {
        failing_width: Option<u32>,
    }

    impl ImageRoutingBackend for TestImageRoutingBackend {
        fn count_tokens(&self, width: u32, _height: u32) -> Result<usize> {
            anyhow::ensure!(Some(width) != self.failing_width, "test counting failure");
            Ok(8)
        }

        fn routing_prompt_kind(&self) -> Option<ImagePromptKind> {
            Some(ImagePromptKind::RepeatedPad)
        }
    }

    fn test_counter(failing_width: Option<u32>) -> ImageRoutingProcessor {
        ImageRoutingProcessor {
            processor: Box::new(TestImageRoutingBackend { failing_width }),
            model_id: "test-image-counter".to_string(),
        }
    }

    #[test]
    fn batch_count_propagates_any_image_failure() {
        let dimensions = [(1, 1), (2, 1)];
        assert_eq!(
            test_counter(None)
                .count_tokens_for_images(&dimensions, 4096, 5)
                .unwrap(),
            [8, 8]
        );
        for width in [1, 2] {
            let counter = test_counter(Some(width));
            assert!(counter.count_tokens(width, 1).is_err());
            assert!(
                counter
                    .count_tokens_for_images(&dimensions, 4096, 5)
                    .is_err()
            );
        }
    }

    #[tokio::test]
    async fn image_count_failure_discards_partial_routing_and_metrics() {
        use base64::Engine;

        let image_urls: Vec<_> = [1, 2]
            .into_iter()
            .map(|width| {
                let mut png = std::io::Cursor::new(Vec::new());
                ::image::DynamicImage::new_rgb8(width, 1)
                    .write_to(&mut png, ::image::ImageFormat::Png)
                    .unwrap();
                format!(
                    "data:image/png;base64,{}",
                    base64::engine::general_purpose::STANDARD.encode(png.into_inner())
                )
            })
            .collect();
        let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test-image-counter",
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": image_urls[0]}},
                {"type": "image_url", "image_url": {"url": image_urls[1]}}
            ]}]
        }))
        .unwrap();
        let ids = vec![7, 10, 8, 10, 9];
        // Include a successful control and failures before and after a valid
        // count, so neither partial totals nor cache keys can survive an error.
        for failing_width in [None, Some(1), Some(2)] {
            let mut mdc = ModelDeploymentCard::load_from_disk(
                "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
                None,
            )
            .unwrap();
            mdc.kv_cache_block_size = 16;
            let mut preprocessor = OpenAIPreprocessor::new(mdc).unwrap();
            let preprocessor = Arc::get_mut(&mut preprocessor).unwrap();
            preprocessor.image_token_counter = Some(test_counter(failing_width));
            preprocessor.routing_image_token_id = Some(10);
            preprocessor.routing_image_prompt_layout = Some(RoutingImagePromptLayout::RepeatedPad);
            let mut builder = PreprocessedRequest::builder();
            builder
                .model("test-image-counter".to_string())
                .token_ids(ids.clone())
                .stop_conditions(Default::default())
                .sampling_options(Default::default())
                .output_options(Default::default());
            let (_, image_tokens) = preprocessor
                .gather_multi_modal_data_with_image_tokens(&request, &mut builder, None, &ids)
                .await
                .unwrap();
            let result = builder.build().unwrap();
            let success = failing_width.is_none();
            assert_eq!(image_tokens, success.then_some(16));
            assert_eq!(result.mm_routing_info.is_some(), success);
            let extra = result.extra_args.as_ref().unwrap();
            assert_eq!(extra.get("mm_hashes").is_some(), success);
            assert!(extra.get("mm_hashes_by_modality").is_none());
            assert_eq!(result.token_ids.as_ref(), &ids);
            assert_eq!(
                result.multi_modal_data.as_ref().unwrap()["image_url"].len(),
                2
            );
        }
    }

    fn write_nemotron_omni_configs(model_dir: &Path) {
        std::fs::write(
            model_dir.join("config.json"),
            serde_json::json!({
                "architectures": [nemotron::MODEL_TYPE],
                "model_type": nemotron::MODEL_TYPE,
                "force_image_size": 512,
                "patch_size": 16,
                "downsample_ratio": 0.5,
                "img_context_token": nemotron::IMAGE_CONTEXT,
                "img_context_token_id": 18,
                "img_start_token": nemotron::IMAGE_START,
                "img_end_token": nemotron::IMAGE_END,
                "vision_config": {
                    "args": {
                        "min_num_patches": 1024,
                        "max_num_patches": 13312
                    }
                }
            })
            .to_string(),
        )
        .unwrap();
        std::fs::write(
            model_dir.join("preprocessor_config.json"),
            serde_json::json!({
                "image_processor_type": "NemotronH_Nano_Omni_Reasoning_V3ImageProcessor",
                "image_size": 512,
                "patch_size": 16,
                "downsample_ratio": 0.5
            })
            .to_string(),
        )
        .unwrap();
    }

    #[test]
    fn routing_tokens_resolve_nemotron_prompt_contract() {
        let model_dir = tempfile::tempdir().unwrap();
        write_nemotron_omni_configs(model_dir.path());
        let model_id = "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8";
        let counter =
            ImageRoutingProcessor::try_new(model_id, Some(nemotron::MODEL_TYPE), model_dir.path())
                .unwrap();
        let resolved = resolve_routing_tokens(model_id, model_dir.path(), Some(&counter));

        assert!(counter.uses_request_context_budget());
        assert_eq!(
            counter.routing_prompt_kind(),
            Some(ImagePromptKind::Nemotron)
        );
        assert_eq!(resolved.image_token_id, Some(18));
        assert_eq!(resolved.chat_placeholder_token_id, Some(18));
        assert_eq!(resolved.image_prompt_kind, Some(ImagePromptKind::Nemotron));
        assert_eq!(
            resolve_exact_routing_image_token_id(model_id, model_dir.path()),
            Some(18)
        );
        assert_eq!(
            counter
                .count_tokens_for_images(&[(1920, 1080); 3], 4096, 10)
                .unwrap(),
            vec![1344, 1344, 1344]
        );
    }

    #[test]
    fn nemotron_runtime_requirement_is_owned_by_adapter() {
        let model_dir = tempfile::tempdir().unwrap();
        write_nemotron_omni_configs(model_dir.path());
        let model_id = "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8";

        let error = ImageRoutingProcessor::try_new_for_runtime(
            model_id,
            Some(nemotron::MODEL_TYPE),
            model_dir.path(),
            ImageRoutingRuntime::BackendNeutral,
        )
        .err()
        .expect("Nemotron must reject a non-vLLM routing runtime");
        assert!(
            error
                .to_string()
                .contains("requires the vLLM native Generate runtime")
        );

        assert!(
            ImageRoutingProcessor::try_new_for_runtime(
                model_id,
                Some(nemotron::MODEL_TYPE),
                model_dir.path(),
                ImageRoutingRuntime::VllmNativeGenerate,
            )
            .is_ok()
        );
    }

    #[test]
    fn routing_tokens_reject_nemotron_prompt_contract_drift() {
        let model_dir = tempfile::tempdir().unwrap();
        write_nemotron_omni_configs(model_dir.path());
        let config_path = model_dir.path().join("config.json");
        let mut config: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&config_path).unwrap()).unwrap();
        config["img_start_token"] = serde_json::json!("<different>");
        std::fs::write(&config_path, config.to_string()).unwrap();

        let counter = ImageRoutingProcessor::try_new(
            "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8",
            Some(nemotron::MODEL_TYPE),
            model_dir.path(),
        )
        .unwrap();
        let resolved = resolve_routing_tokens(
            "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8",
            model_dir.path(),
            Some(&counter),
        );

        assert_eq!(resolved.image_token_id, None);
        assert_eq!(resolved.image_prompt_kind, None);
    }

    #[test]
    fn routing_tokens_classify_kimi_k3_via_selected_vision_processor() {
        for model_type in ["kimi_k3", "kimi_k31"] {
            let model_dir = dmm::tests::kimi_k3_model_dir(model_type);
            let counter = ImageRoutingProcessor::try_new(
                "/models/internal-checkpoint",
                Some(model_type),
                model_dir.path(),
            )
            .unwrap();

            assert_eq!(counter.routing_prompt_kind(), Some(ImagePromptKind::KimiK3));
            let resolved = resolve_routing_tokens(
                "/models/internal-checkpoint",
                model_dir.path(),
                Some(&counter),
            );

            assert_eq!(resolved.image_token_id, Some(163605));
            assert_eq!(resolved.chat_placeholder_token_id, Some(163605));
            assert_eq!(resolved.image_prompt_kind, Some(ImagePromptKind::KimiK3));
            assert_eq!(
                resolve_exact_routing_image_token_id(
                    "/models/internal-checkpoint",
                    model_dir.path()
                ),
                Some(163605)
            );
        }
    }

    #[test]
    fn model_types_outside_dmm_and_nemotron_get_no_image_processor() {
        let model_dir = dmm::tests::qwen3_vl_model_dir();
        for (model_id, model_type) in [
            ("/models/vision-model", Some("qwen3_6")),
            ("Qwen/Qwen3-VL-2B-Instruct", None),
            ("llava-hf/llava-1.5-7b-hf", Some("llava")),
        ] {
            assert!(
                ImageRoutingProcessor::try_new(model_id, model_type, model_dir.path()).is_err(),
                "{model_id} {model_type:?}"
            );
        }
    }

    #[test]
    fn exact_worker_token_requires_counter_and_prompt_layout() {
        let model_dir = dmm::tests::kimi_k3_model_dir("kimi_k3");
        let preprocessor_config = model_dir.path().join("preprocessor_config.json");
        let knobs = std::fs::read_to_string(&preprocessor_config).unwrap();
        std::fs::remove_file(&preprocessor_config).unwrap();

        assert_eq!(
            resolve_exact_routing_image_token_id("/models/internal-checkpoint", model_dir.path()),
            None,
            "a placeholder alone must not enable worker-side MM key rewriting"
        );

        std::fs::write(&preprocessor_config, knobs).unwrap();
        assert_eq!(
            resolve_exact_routing_image_token_id("/models/internal-checkpoint", model_dir.path()),
            Some(163605)
        );
    }
}
