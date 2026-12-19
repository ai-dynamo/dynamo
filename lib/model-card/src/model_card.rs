// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! # Model Deployment Card
//!
//! The ModelDeploymentCard (MDC) is the primary model configuration structure that will be available to any
//! component that needs to interact with the model or its dependent artifacts.
//!
//! The ModelDeploymentCard contains LLM model deployment configuration information:
//! - Display name and service name for the model
//! - Model information (ModelInfoType)
//! - Tokenizer configuration (TokenizerKind)
//! - Prompt formatter settings (PromptFormatterArtifact)

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use crate::checked_file::CheckedFile;
use crate::json::canonicalize_json_object_keys;
use crate::local_model::runtime_config::{
    ModelRuntimeConfig, SGLANG_GENERATE_CAPABILITY, SGLANG_SYSTEMONE_SERIAL_V1,
    SPEC_DECODE_RUNTIME_KEY, TokenizerBackend, VLLM_NEMOTRON_VIDEO_PROCESSOR_CONTRACT_RUNTIME_KEY,
};
use crate::model_type::{ModelInput, ModelType};
use crate::router_config::RouterConfig;
use crate::tensor_model::TensorModelConfig;
use anyhow::{Context, Result};
use derive_builder::Builder;
use dynamo_kv_indexer::host::{ExplicitIdentityMap, IndexerIdentitySpec};
use dynamo_runtime::{slug::Slug, storage::kv};
use serde::{Deserialize, Serialize};

use crate::media_config::{MediaDecoder, MediaFetcher};
use dynamo_tokenizers::TokenIdType;

const FALLBACK_TOKENIZER_CACHE_BYTES: usize = 64 * 1024 * 1024;
const MAX_DEFAULT_TOKENIZER_CACHE_BYTES: u64 = 8 * 1024 * 1024 * 1024;
// Cache RSS measures 1.3-3.3x the token-ID budget once per-entry metadata is included.
const TOKENIZER_CACHE_MEMORY_FRACTION: u64 = 16;
static TOKENIZER_CACHE: OnceLock<dynamo_tokenizers::SharedTokenizerCache> = OnceLock::new();

fn append_runtime_contract_checksum(
    bytes: &mut Vec<u8>,
    runtime_config: &ModelRuntimeConfig,
    key: &str,
) {
    let Some(value) = runtime_config.runtime_data.get(key) else {
        return;
    };
    append_contract_checksum(bytes, key, value);
}

fn append_contract_checksum(bytes: &mut Vec<u8>, key: &str, value: &serde_json::Value) {
    let mut value = value.clone();
    canonicalize_json_object_keys(&mut value);
    let value = serde_json::to_vec(&value).expect("serializing serde_json::Value cannot fail");

    // Execution and preprocessing contracts are bound to one representative card.
    bytes.extend_from_slice(b"\0dynamo/model-card/runtime-contract/v1\0");
    bytes.extend_from_slice(&(key.len() as u64).to_be_bytes());
    bytes.extend_from_slice(key.as_bytes());
    bytes.extend_from_slice(&(value.len() as u64).to_be_bytes());
    bytes.extend_from_slice(&value);
}

fn append_indexer_identity_checksum(bytes: &mut Vec<u8>, spec: &IndexerIdentitySpec) {
    bytes.extend_from_slice(b"dynamo/model-card/indexer-identity/v1");
    append_identity_dimension(bytes, spec.semantics());
    append_identity_dimension(bytes, spec.routing_scope());
}

fn append_identity_dimension(bytes: &mut Vec<u8>, dimension: Option<&ExplicitIdentityMap>) {
    let Some(dimension) = dimension else {
        bytes.push(0);
        return;
    };
    bytes.push(1);
    bytes.extend_from_slice(&(dimension.entries().len() as u32).to_le_bytes());
    for (key, value) in dimension.entries() {
        append_framed_identity_value(bytes, key.as_bytes());
        append_framed_identity_value(bytes, value.as_bytes());
    }
}

fn append_framed_identity_value(bytes: &mut Vec<u8>, value: &[u8]) {
    let len = u32::try_from(value.len()).expect("validated identity values fit u32");
    bytes.extend_from_slice(&len.to_le_bytes());
    bytes.extend_from_slice(value);
}

fn tokenizer_cache_enabled(value: Option<&str>) -> bool {
    !matches!(value, Some("0"))
}

#[cfg(target_os = "linux")]
fn tokenizer_cache_memory_limit() -> Option<u64> {
    // sysinfo's first process refresh raises the soft RLIMIT_NOFILE to the hard limit.
    // Restore it so the frontend's DYN_FRONTEND_FD_LIMIT_TARGET still applies.
    let mut nofile = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: getrlimit only writes the current limits into the provided struct.
    let saved = unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut nofile) } == 0;
    let limit = read_cgroup_memory_limit();
    // SAFETY: restores the limits read above; lowering the soft limit needs no privileges.
    if saved && unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &nofile) } != 0 {
        tracing::warn!(
            error = %std::io::Error::last_os_error(),
            "Failed to restore RLIMIT_NOFILE after memory limit detection"
        );
    }
    limit
}

#[cfg(not(target_os = "linux"))]
fn tokenizer_cache_memory_limit() -> Option<u64> {
    None
}

#[cfg(target_os = "linux")]
fn read_cgroup_memory_limit() -> Option<u64> {
    let pid = sysinfo::get_current_pid().ok()?;
    let mut system = sysinfo::System::new();
    system.refresh_memory_specifics(sysinfo::MemoryRefreshKind::nothing().with_ram());
    system.refresh_processes_specifics(
        sysinfo::ProcessesToUpdate::Some(&[pid]),
        true,
        sysinfo::ProcessRefreshKind::nothing().without_tasks(),
    );
    // TODO: sysinfo 0.40 adds mountinfo path resolution, hybrid cgroup fixes, and read-failure
    // propagation (https://github.com/GuillaumeGomez/sysinfo/pull/1723,
    // https://github.com/GuillaumeGomez/sysinfo/pull/1753). It returns `None` when no finite
    // limit exists, and `System::new` returns a `Result`.
    let cgroup_total = system.process(pid)?.cgroup_limits()?.total_memory;
    finite_memory_limit(cgroup_total, system.total_memory())
}

/// sysinfo reports host `MemTotal` when no cgroup on the path sets a lower limit. Limits
/// within 10% of host memory, such as Kubernetes node allocatable on `kubepods.slice`, are
/// treated as no limit too.
#[cfg(target_os = "linux")]
fn finite_memory_limit(cgroup_total: u64, mem_total: u64) -> Option<u64> {
    (cgroup_total < mem_total - mem_total / 10).then_some(cgroup_total)
}

fn tokenizer_cache_budget(
    value: Option<&str>,
    memory_limit: impl FnOnce() -> Option<u64>,
) -> (usize, &'static str) {
    let Some(value) = value else {
        return match memory_limit() {
            Some(limit) => (
                usize::try_from(
                    (limit / TOKENIZER_CACHE_MEMORY_FRACTION)
                        .min(MAX_DEFAULT_TOKENIZER_CACHE_BYTES),
                )
                .unwrap_or(usize::MAX),
                "cgroup_limit",
            ),
            None => (FALLBACK_TOKENIZER_CACHE_BYTES, "fallback"),
        };
    };

    match value.trim().parse::<usize>() {
        Ok(bytes) => (bytes, "DYN_TOKENIZER_CACHE_BYTES"),
        Err(error) => {
            tracing::warn!(
                env_var = "DYN_TOKENIZER_CACHE_BYTES",
                value,
                default = FALLBACK_TOKENIZER_CACHE_BYTES,
                %error,
                "Failed to parse tokenizer cache byte budget; using default"
            );
            (FALLBACK_TOKENIZER_CACHE_BYTES, "fallback")
        }
    }
}

fn shared_tokenizer_cache() -> &'static dynamo_tokenizers::SharedTokenizerCache {
    TOKENIZER_CACHE.get_or_init(|| {
        // Lossy conversion lets non-UTF-8 values reach the parse warning.
        let value = std::env::var_os("DYN_TOKENIZER_CACHE_BYTES")
            .map(|value| value.to_string_lossy().into_owned());
        let mut memory_limit = None;
        let (cache_bytes, source) = tokenizer_cache_budget(value.as_deref(), || {
            memory_limit = tokenizer_cache_memory_limit();
            memory_limit
        });
        tracing::info!(
            cache_bytes,
            source,
            memory_limit = ?memory_limit,
            "initializing process-wide tokenizer cache"
        );
        dynamo_tokenizers::SharedTokenizerCache::new(cache_bytes)
    })
}

fn tokenizer_cache_namespace(checksum: &str, backend: &str) -> Vec<u8> {
    let mut namespace = Vec::with_capacity(8 + checksum.len() + backend.len());
    namespace.extend_from_slice(&(checksum.len() as u64).to_le_bytes());
    namespace.extend_from_slice(checksum.as_bytes());
    namespace.extend_from_slice(backend.as_bytes());
    namespace
}

fn tokenizer_cache_token_observer(model: &str) -> dynamo_tokenizers::CacheTokenUsageFn {
    let cached_tokens = dynamo_runtime::metrics::frontend_perf::TOKENIZER_CACHE_CACHED_TOKENS_TOTAL
        .with_label_values(&[model]);
    let uncached_tokens =
        dynamo_runtime::metrics::frontend_perf::TOKENIZER_CACHE_UNCACHED_TOKENS_TOTAL
            .with_label_values(&[model]);

    Arc::new(move |usage| {
        cached_tokens.inc_by(usage.cached_tokens as u64);
        uncached_tokens.inc_by(usage.uncached_tokens as u64);
    })
}

fn instrumented_tokenizer_cache(
    raw: Arc<dyn dynamo_tokenizers::traits::Tokenizer>,
    special_tokens: Vec<String>,
    shared_cache: &dynamo_tokenizers::SharedTokenizerCache,
    cache_extend: bool,
    model: &str,
    namespace: &[u8],
) -> Result<Arc<dyn dynamo_tokenizers::traits::Tokenizer>> {
    let cached = dynamo_tokenizers::CachedTokenizer::new_with_cache(
        raw,
        special_tokens,
        shared_cache.clone(),
        namespace,
    )
    .context("failed to initialize tokenizer prefix cache")?;

    Ok(Arc::new(
        cached
            .with_extend(cache_extend)
            .with_observer(
                Arc::new(|| {
                    dynamo_runtime::metrics::frontend_perf::TOKENIZER_CACHE_HITS_TOTAL.inc();
                }),
                Arc::new(|| {
                    dynamo_runtime::metrics::frontend_perf::TOKENIZER_CACHE_MISSES_TOTAL.inc();
                }),
            )
            .with_token_observer(tokenizer_cache_token_observer(model)),
    ))
}

/// Identify model deployment cards in the key-value store
pub const ROOT_PATH: &str = "v1/mdc";

/// serde `deserialize_with` that maps an explicitly-present value -- *including
/// an explicit JSON `null`* -- to `Some`. Paired with `#[serde(default)]` (which
/// supplies `None` only when the key is absent), this distinguishes "field
/// missing" from "field present but null/invalid". A plain `Option<Value>` would
/// collapse an explicit `null` into `None`, letting a malformed present
/// `max_position_embeddings` silently fall through to the next source instead of
/// surfacing the documented deserialization error.
fn deserialize_present_json_value<'de, D>(
    deserializer: D,
) -> Result<Option<serde_json::Value>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    serde_json::Value::deserialize(deserializer).map(Some)
}

/// Minimal projection of `config.json`, holding only the fields consulted when
/// deriving the architectural context length. Every other entry is skipped by
/// serde. This matters because some HF configs (e.g. Nemotron-H) serialize
/// fields such as `time_step_limit` with non-finite literals (`Infinity`,
/// `NaN`) that are valid JSON5 but not strict JSON; deserializing the whole
/// document into `serde_json::Value` would reject them, whereas projecting into
/// this struct via the JSON5 parser never materializes those unread fields.
///
/// The two consulted fields are captured as raw `serde_json::Value` (rather than
/// `u32`) so the original per-field error messages are preserved when a value is
/// present but not a valid integer. `deserialize_present_json_value` keeps an
/// explicit `null` distinguishable from an absent key (see its docs).
#[derive(Deserialize)]
struct ArchMaxContextConfig {
    #[serde(default, deserialize_with = "deserialize_present_json_value")]
    max_position_embeddings: Option<serde_json::Value>,
    text_config: Option<ArchMaxContextTextConfig>,
}

#[derive(Deserialize)]
struct ArchMaxContextTextConfig {
    #[serde(default, deserialize_with = "deserialize_present_json_value")]
    max_position_embeddings: Option<serde_json::Value>,
}

/// Resolve the static architectural context limit from local HF metadata.
///
/// `config.json` is authoritative when it declares `max_position_embeddings`;
/// multimodal configs may instead nest it under `text_config`; tokenizer
/// `model_max_length` is only a last resort. Mistral-native checkpoints have no
/// `config.json`, so their `params.json` `max_position_embeddings` is used,
/// best effort. Missing fields fall through to the
/// next source, but malformed present fields return an error so bad model
/// metadata cannot silently resize request validation and planner limits.
///
/// This was added for the MiniMax-M3-VL : its multimodal
/// Hugging Face config keeps the language model context under
/// `config.json.text_config.max_position_embeddings`
fn architectural_max_context_length_from_repo(local_path: &Path) -> anyhow::Result<Option<u32>> {
    let tokenizer_context_length = || {
        dynamo_tokenizers::file_json_field(
            &local_path.join("tokenizer_config.json"),
            "model_max_length",
        )
        .ok()
    };

    let config_path = local_path.join("config.json");
    let config_json = match std::fs::read_to_string(&config_path) {
        Ok(config_json) => Some(config_json),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(err) => {
            return Err(err).with_context(|| format!("Failed to read {}", config_path.display()));
        }
    };
    let Some(config_json) = config_json else {
        // Mistral-native checkpoints keep the context length in params.json.
        let params_context_length = || {
            dynamo_tokenizers::file_json_field(
                &local_path.join("params.json"),
                "max_position_embeddings",
            )
            .ok()
        };
        return Ok(params_context_length()
            .or_else(tokenizer_context_length)
            .filter(|context_length| *context_length > 0));
    };
    Ok(config_context_length(&config_json, &config_path, false)?
        .or_else(tokenizer_context_length)
        .filter(|length| *length > 0))
}

pub(crate) fn config_context_length(
    config_json: &str,
    config_path: &Path,
    validate_model_info: bool,
) -> anyhow::Result<Option<u32>> {
    // Parse with the JSON5 parser (a lenient superset of JSON) into a minimal
    // projection, mirroring `HFConfig::from_json_file`. This tolerates non-finite
    // literals (`Infinity`, `NaN`) that HF configs may emit in fields we don't
    // read, which strict `serde_json` would reject.
    let config: ArchMaxContextConfig = json_five::from_str(config_json)
        .with_context(|| format!("Failed to parse JSON from file: {}", config_path.display()))?;

    if validate_model_info {
        // Publication accepts partial configs, but declared fields must match the reader.
        #[derive(Deserialize)]
        struct Fields {
            #[serde(default, rename = "architectures")]
            _architectures: Vec<String>,
            #[serde(default, rename = "model_type")]
            _model_type: String,
            text_config: Option<HFTextConfig>,
        }
        if json_five::from_str::<Fields>(config_json)?
            .text_config
            .is_none()
        {
            json_five::from_str::<HFTextConfig>(config_json)?;
        }
    }
    if let Some(value) = config.max_position_embeddings {
        return serde_json::from_value(value)
            .map(Some)
            .context("Failed to deserialize max_position_embeddings");
    }
    config
        .text_config
        .and_then(|text| text.max_position_embeddings)
        .map(serde_json::from_value)
        .transpose()
        .context("Failed to deserialize text_config.max_position_embeddings")
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(rename_all = "snake_case")]
pub enum ModelInfoType {
    HfConfigJson(CheckedFile),
}

impl ModelInfoType {
    pub fn checksum(&self) -> String {
        match self {
            ModelInfoType::HfConfigJson(c) => c.checksum().to_string(),
        }
    }

    pub fn is_local(&self) -> bool {
        match self {
            ModelInfoType::HfConfigJson(c) => c.is_local(),
        }
    }

    pub fn update_dir(&mut self, dir: &Path) {
        match self {
            ModelInfoType::HfConfigJson(c) => c.update_dir(dir),
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(rename_all = "snake_case")]
pub enum TokenizerKind {
    HfTokenizerJson(CheckedFile),
    TikTokenModel(CheckedFile),
    /// Mistral `tekken.json` (v13/v15), paired with the native Mistral renderer.
    TekkenJson(CheckedFile),
    /// Native tokenizer with the HF artifact retained for Python chat processors: stock
    /// vLLM's `auto` tokenizer mode loads `tokenizer.json` when the directory has no
    /// `consolidated*.safetensors`.
    TekkenJsonWithHfFallback {
        tekken: CheckedFile,
        hf: CheckedFile,
    },
}

impl TokenizerKind {
    pub(crate) fn checked_file(&self) -> &CheckedFile {
        match self {
            TokenizerKind::HfTokenizerJson(c)
            | TokenizerKind::TikTokenModel(c)
            | TokenizerKind::TekkenJson(c)
            | TokenizerKind::TekkenJsonWithHfFallback { tekken: c, .. } => c,
        }
    }

    pub(crate) fn checked_file_mut(&mut self) -> &mut CheckedFile {
        match self {
            TokenizerKind::HfTokenizerJson(c)
            | TokenizerKind::TikTokenModel(c)
            | TokenizerKind::TekkenJson(c)
            | TokenizerKind::TekkenJsonWithHfFallback { tekken: c, .. } => c,
        }
    }

    pub fn tekken_file(&self) -> Option<&CheckedFile> {
        match self {
            Self::TekkenJson(file) | Self::TekkenJsonWithHfFallback { tekken: file, .. } => {
                Some(file)
            }
            _ => None,
        }
    }

    pub fn checksum(&self) -> String {
        self.checked_file().checksum().to_string()
    }

    pub fn is_local(&self) -> bool {
        self.checked_file().is_local()
            && match self {
                Self::TekkenJsonWithHfFallback { hf, .. } => hf.is_local(),
                _ => true,
            }
    }

    pub fn update_dir(&mut self, dir: &Path) {
        self.checked_file_mut().update_dir(dir);
        if let Self::TekkenJsonWithHfFallback { hf, .. } = self {
            hf.update_dir(dir);
        }
    }
}

/// The parts of a Mistral `tekken.json` the card needs without building the BPE.
#[derive(Deserialize)]
pub struct TekkenMetadata {
    config: TekkenMetadataConfig,
    special_tokens: Vec<TekkenMetadataSpecialToken>,
    model_settings_builder: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct TekkenMetadataConfig {
    default_vocab_size: usize,
    version: String,
}

#[derive(Deserialize)]
struct TekkenMetadataSpecialToken {
    rank: TokenIdType,
    token_str: String,
}

impl TekkenMetadata {
    /// Parse the tekken file behind a card's tokenizer slot.
    pub fn from_checked_file(checked_file: &CheckedFile) -> Result<Self> {
        let Some(path) = checked_file.path() else {
            anyhow::bail!("tekken tokenizer is not a local path: {checked_file:?}");
        };
        Self::from_file(path)
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        let read_error = || format!("Failed to read tekken file {}", path.display());
        let (mut file, _) = crate::hub::readable_file(path)
            .and_then(|file| file.ok_or_else(|| std::io::ErrorKind::NotFound.into()))
            .with_context(read_error)?;
        let mut contents = Vec::new();
        std::io::Read::read_to_end(&mut file, &mut contents).with_context(read_error)?;
        serde_json::from_slice(&contents)
            .with_context(|| format!("Failed to parse tekken file {}", path.display()))
    }

    /// The tokenizer version number, such as `15` for `v15`.
    pub fn version(&self) -> Option<u32> {
        self.config.version.strip_prefix('v')?.parse().ok()
    }

    pub(crate) fn supports_rust_renderer(&self) -> bool {
        self.version()
            .and_then(dynamo_renderer::mistral::MistralTokenizerVersion::from_number)
            .is_some()
    }

    /// The `[MODEL_SETTINGS]` builder of v15 tokenizers.
    pub fn model_settings_builder(&self) -> Option<&serde_json::Value> {
        self.model_settings_builder.as_ref()
    }

    fn special_token_id(&self, token: &str) -> Option<TokenIdType> {
        self.special_tokens
            .iter()
            .find(|special| special.token_str == token)
            .map(|special| special.rank)
    }
}

/// Model info for Mistral-native checkpoints, which have no `config.json`:
/// BOS/EOS and the vocabulary size come from `tekken.json`.
struct TekkenModelInfo {
    bos_token_id: Option<TokenIdType>,
    eos_token_ids: Vec<TokenIdType>,
    vocab_size: usize,
}

impl ModelInfo for TekkenModelInfo {
    fn model_type(&self) -> String {
        "mistral".to_string()
    }

    fn bos_token_id(&self) -> Option<TokenIdType> {
        self.bos_token_id
    }

    fn eos_token_ids(&self) -> Vec<TokenIdType> {
        self.eos_token_ids.clone()
    }

    fn max_position_embeddings(&self) -> Option<usize> {
        None
    }

    fn vocab_size(&self) -> Option<usize> {
        Some(self.vocab_size)
    }
}

/// Supported types of prompt formatters.
///
/// We need a way to associate the prompt formatter template definition with an associated
/// data model which is expected for rendering.
///
/// All current prompt formatters are Jinja2 templates which use the OpenAI ChatCompletionRequest
/// format. However, we currently do not have a discovery path to know if the model supports tool use
/// unless we inspect the template.
///
/// TODO(): Add an enum for the PromptFormatDataModel with at minimum arms for:
/// - OaiChat
/// - OaiChatToolUse
#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(rename_all = "snake_case")]
pub enum PromptFormatterArtifact {
    HfTokenizerConfigJson(CheckedFile),
    #[serde(rename = "hf_chat_template", alias = "hf_chat_template_jinja")]
    HfChatTemplateJinja {
        is_custom: bool,
        file: CheckedFile,
    },
    HfChatTemplateJson {
        is_custom: bool,
        file: CheckedFile,
    },
}

impl PromptFormatterArtifact {
    pub fn checksum(&self) -> String {
        match self {
            PromptFormatterArtifact::HfTokenizerConfigJson(c) => c.checksum().to_string(),
            PromptFormatterArtifact::HfChatTemplateJinja { file: c, .. }
            | PromptFormatterArtifact::HfChatTemplateJson { file: c, .. } => {
                c.checksum().to_string()
            }
        }
    }

    /// Is this file available locally
    pub fn is_local(&self) -> bool {
        match self {
            PromptFormatterArtifact::HfTokenizerConfigJson(c) => c.is_local(),
            PromptFormatterArtifact::HfChatTemplateJinja { file: c, .. }
            | PromptFormatterArtifact::HfChatTemplateJson { file: c, .. } => c.is_local(),
        }
    }

    pub fn update_dir(&mut self, dir: &Path) {
        match self {
            PromptFormatterArtifact::HfTokenizerConfigJson(c) => c.update_dir(dir),
            PromptFormatterArtifact::HfChatTemplateJinja { file: c, .. }
            | PromptFormatterArtifact::HfChatTemplateJson { file: c, .. } => c.update_dir(dir),
        }
    }

    pub fn is_custom(&self) -> bool {
        match self {
            PromptFormatterArtifact::HfTokenizerConfigJson(_) => false,
            PromptFormatterArtifact::HfChatTemplateJinja { is_custom, .. }
            | PromptFormatterArtifact::HfChatTemplateJson { is_custom, .. } => *is_custom,
        }
    }
}

// `PromptContextMixin` is owned by the `dynamo-renderer` crate (it drives
// chat-template rendering); the MDC's `prompt_context` field is typed with it.
use dynamo_renderer::PromptContextMixin;

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(rename_all = "snake_case")]
pub enum GenerationConfig {
    HfGenerationConfigJson(CheckedFile),
}

impl GenerationConfig {
    pub fn checksum(&self) -> String {
        match self {
            GenerationConfig::HfGenerationConfigJson(c) => c.checksum().to_string(),
        }
    }

    pub fn is_local(&self) -> bool {
        match self {
            GenerationConfig::HfGenerationConfigJson(c) => c.is_local(),
        }
    }

    pub fn update_dir(&mut self, dir: &Path) {
        match self {
            GenerationConfig::HfGenerationConfigJson(c) => c.update_dir(dir),
        }
    }
}

/// Check if our model only has config fields for a Mistral-format model.
fn is_exclusively_mistral_model(directory: &Path) -> bool {
    !directory.join("config.json").exists() && directory.join("params.json").exists()
}

/// MDC cache: `blobs/<blake3>` + `by-slug/<slug>/<mdcsum>/<filename>`.
/// The `<mdcsum>` segment mirrors HF Hub's `snapshots/<rev>/` and
/// isolates worker sets that share a model name but publish different
/// file content.
fn mdc_cache_root() -> PathBuf {
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home).join(".cache/dynamo/mdc")
}

fn mdc_blobs_dir() -> anyhow::Result<PathBuf> {
    let dir = mdc_cache_root().join("blobs");
    std::fs::create_dir_all(&dir)
        .with_context(|| format!("creating MDC blobs dir {}", dir.display()))?;
    Ok(dir)
}

/// Per-MDC cache directory: `<root>/by-slug/<slug>/<mdcsum>/`.
fn mdc_local_path(slug: &Slug, mdcsum: &str) -> PathBuf {
    mdc_cache_root()
        .join("by-slug")
        .join(slug.to_string())
        .join(mdcsum)
}

/// Per-call tmp path next to `dest`. pid + uuid suffix keeps tmps
/// disjoint across concurrent callers so `rename(2)` is the only
/// synchronization point — never `create(tmp)`.
fn unique_tmp_path(dest: &Path) -> PathBuf {
    let suffix = format!(
        "tmp.{}.{}",
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    );
    let name = dest
        .file_name()
        .map(|f| f.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut p = dest.to_path_buf();
    p.set_file_name(format!("{name}.{suffix}"));
    p
}

/// RAII guard that unlinks a tmp path on drop. `dismiss()` cancels the
/// cleanup once the tmp has been consumed by a successful rename. Drop
/// ignores ENOENT — safe under double-cleanup races.
struct TmpGuard {
    path: Option<PathBuf>,
}

impl TmpGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }
    fn dismiss(&mut self) {
        self.path = None;
    }
}

impl Drop for TmpGuard {
    fn drop(&mut self) {
        if let Some(p) = self.path.take() {
            let _ = std::fs::remove_file(&p);
        }
    }
}

/// Atomic publish: stage via `f(&tmp)`, then `rename(tmp -> dest)`.
/// Concurrent-safe because tmps are per-call (see [`unique_tmp_path`])
/// and `rename(2)` is atomic + overwrites. Tmp is unlinked on any
/// failure path including async cancellation — see [`TmpGuard`].
async fn stage_and_rename<F, Fut>(dest: &Path, f: F) -> anyhow::Result<()>
where
    F: FnOnce(PathBuf) -> Fut,
    Fut: std::future::Future<Output = anyhow::Result<()>>,
{
    let tmp = unique_tmp_path(dest);
    let mut guard = TmpGuard::new(tmp.clone());
    f(tmp.clone()).await?;
    tokio::fs::rename(&tmp, dest)
        .await
        .with_context(|| format!("renaming {} -> {}", tmp.display(), dest.display()))?;
    guard.dismiss();
    Ok(())
}

/// Sync sibling of [`stage_and_rename`] for cheap operations
/// (e.g., creating a symlink).
fn stage_and_rename_sync<F>(dest: &Path, f: F) -> anyhow::Result<()>
where
    F: FnOnce(&Path) -> anyhow::Result<()>,
{
    let tmp = unique_tmp_path(dest);
    let mut guard = TmpGuard::new(tmp.clone());
    f(&tmp)?;
    std::fs::rename(&tmp, dest)
        .with_context(|| format!("renaming {} -> {}", tmp.display(), dest.display()))?;
    guard.dismiss();
    Ok(())
}

/// Concurrent-safe via [`stage_and_rename_sync`].
fn symlink_force(target: &Path, link: &Path) -> anyhow::Result<()> {
    stage_and_rename_sync(link, |tmp| {
        #[cfg(unix)]
        std::os::unix::fs::symlink(target, tmp)
            .with_context(|| format!("symlinking {} -> {}", tmp.display(), target.display()))?;
        #[cfg(not(unix))]
        std::fs::copy(target, tmp)
            .map(|_| ())
            .with_context(|| format!("copying {} -> {}", target.display(), tmp.display()))?;
        Ok(())
    })
}

/// 1 GiB cap on metadata fetch — realistic files are <20 MiB. Bounds
/// disk usage if a worker advertises a bogus `CheckedFile.size`, and is
/// the fallback when `size` is absent on a `CheckedFile`.
const ABSOLUTE_MAX_METADATA_BYTES: u64 = 1024 * 1024 * 1024;

/// File extensions that identify model weights. Callers: the frontend
/// hf:// sibling harvest below and `local_model::harvest_extra_files`.
pub(crate) fn is_weight_file(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|e| e.to_str()),
        Some("safetensors" | "bin" | "gguf" | "onnx" | "tflite" | "h5" | "pt" | "pth" | "msgpack")
    )
}

/// Parent directory of a `file://` URI when it resolves to a real local
/// directory. Returns `None` for any other scheme or unreachable path.
fn file_uri_parent(uri: &str) -> Option<PathBuf> {
    let url = url::Url::parse(uri).ok()?;
    if url.scheme() != "file" {
        return None;
    }
    let path = url.to_file_path().ok()?;
    let parent = path.parent()?;
    parent.is_dir().then(|| parent.to_path_buf())
}

/// Symlink non-weight files from `snapshot_dir` into `local_dir`. Picks up
/// `preprocessor_config.json` and other sibling files that
/// `from_pretrained(local_dir)` consumers need.
///
/// Names in `typed_filenames` are owned by the resolve loop's typed-slot
/// pass — never overwritten. Every other harvested sibling is re-linked
/// unconditionally so a re-registration with the same `mdcsum` but a
/// different upstream snapshot picks up fresh contents (mdcsum doesn't
/// cover harvested files).
fn harvest_siblings(
    snapshot_dir: &Path,
    local_dir: &Path,
    typed_filenames: &std::collections::HashSet<String>,
    allow_generation_config: bool,
) -> anyhow::Result<()> {
    let entries = match std::fs::read_dir(snapshot_dir) {
        Ok(e) => e,
        Err(e) => {
            tracing::debug!(
                snapshot = %snapshot_dir.display(),
                error = %e,
                "sibling harvest: snapshot dir unreadable, skipping",
            );
            return Ok(());
        }
    };
    for entry in entries {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() || is_weight_file(&path) {
            continue;
        }
        let name = match path.file_name().and_then(|n| n.to_str()) {
            Some(n) if !n.is_empty() => n.to_owned(),
            _ => continue,
        };
        if typed_filenames.contains(&name)
            || (!allow_generation_config && name == "generation_config.json")
        {
            continue;
        }
        let dst = local_dir.join(&name);
        // Resolve through the canonical target so a downstream
        // `canonicalize` lands on a stable blob path rather than
        // chasing snapshot-dir symlinks. `symlink_force` is idempotent
        // and atomic via `stage_and_rename_sync`.
        let target = std::fs::canonicalize(&path).unwrap_or(path);
        symlink_force(&target, &dst)
            .with_context(|| format!("harvesting {} -> {}", target.display(), dst.display()))?;
        tracing::debug!(
            file = %name,
            target = %target.display(),
            "harvested sibling into local_dir",
        );
    }
    Ok(())
}

/// Stage `uri` into `dest`, verifying staged bytes against `expected`
/// before publishing. Schemes: `http(s)`, `file`, `hf`. For `hf://`,
/// `hf_snapshots` must already contain the resolved repo path —
/// caller is expected to pre-resolve once per repo.
async fn resolve_uri(
    client: &reqwest::Client,
    uri: &str,
    expected: &CheckedFile,
    dest: &Path,
    hf_snapshots: &std::collections::HashMap<String, PathBuf>,
) -> anyhow::Result<()> {
    let cap = expected
        .size()
        .unwrap_or(ABSOLUTE_MAX_METADATA_BYTES)
        .min(ABSOLUTE_MAX_METADATA_BYTES);

    let parsed = url::Url::parse(uri).with_context(|| format!("parsing artifact uri: {uri}"))?;

    if dest.exists() {
        if let Ok(actual) = CheckedFile::from_disk(dest)
            && actual.checksum() == expected.checksum()
        {
            if parsed.scheme() == "hf"
                && let Some(declared) = expected.size()
            {
                let size = actual
                    .size()
                    .context("Cached HF blob has no recorded size")?;
                anyhow::ensure!(
                    size == declared,
                    "size mismatch for {uri}: expected {declared} bytes, cached blob has {size} bytes"
                );
            }
            return Ok(());
        }
        tracing::warn!(dest = %dest.display(), "MDC cache blob failed re-verification; refetching");
        let _ = std::fs::remove_file(dest);
    }

    stage_and_rename(dest, |tmp| async move {
        match parsed.scheme() {
            "http" | "https" => stream_to_tmp(client, uri, &tmp, cap).await?,
            "file" => {
                let path = parsed
                    .to_file_path()
                    .map_err(|()| anyhow::anyhow!("invalid file:// uri: {uri}"))?;
                copy_to_tmp(&path, &tmp, cap).await?;
            }
            "hf" => {
                let (repo, filename) = parse_hf_uri(uri)?;
                let snapshot = hf_snapshots.get(&repo).with_context(|| {
                    format!("no matching HF snapshot or verified MDC blob for {uri}")
                })?;
                copy_to_tmp(&snapshot.join(&filename), &tmp, cap).await?;
            }
            scheme => anyhow::bail!("unsupported artifact uri scheme: {scheme} (uri: {uri})"),
        }

        // Re-blake3 the staged bytes via the same `from_disk` path the
        // worker used at registration so the comparison is bit-identical.
        let actual = CheckedFile::from_disk(&tmp)?;
        if actual.checksum() != expected.checksum() {
            anyhow::bail!(
                "checksum mismatch for {uri}: expected {}, got {}",
                expected.checksum(),
                actual.checksum()
            );
        }
        if parsed.scheme() == "hf"
            && let Some(declared) = expected.size()
        {
            let size = actual
                .size()
                .context("Staged HF blob has no recorded size")?;
            anyhow::ensure!(
                size == declared,
                "size mismatch for {uri}: expected {declared} bytes, staged blob has {size} bytes"
            );
        }
        Ok(())
    })
    .await
}

/// Stream HTTP body to `tmp`, capped at `cap` bytes. Pre-checks
/// `Content-Length` if present; otherwise the post-write check
/// catches overage.
async fn stream_to_tmp(
    client: &reqwest::Client,
    uri: &str,
    tmp: &Path,
    cap: u64,
) -> anyhow::Result<()> {
    use futures::TryStreamExt;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio_util::io::StreamReader;

    let response = client
        .get(uri)
        .send()
        .await
        .with_context(|| format!("fetching {uri}"))?;
    if !response.status().is_success() {
        anyhow::bail!("fetching {uri} returned status {}", response.status());
    }
    if let Some(content_length) = response.content_length()
        && content_length > cap
    {
        anyhow::bail!("{uri} reports {content_length} bytes, exceeds cap {cap}");
    }

    let stream = response.bytes_stream().map_err(std::io::Error::other);
    // `cap + 1` so a body of exactly `cap` passes but anything larger
    // trips the `written > cap` check below.
    let mut reader = StreamReader::new(stream).take(cap + 1);
    let mut file = tokio::fs::File::create(tmp)
        .await
        .with_context(|| format!("creating {}", tmp.display()))?;
    let written = tokio::io::copy(&mut reader, &mut file)
        .await
        .with_context(|| format!("streaming body from {uri} to {}", tmp.display()))?;
    file.flush()
        .await
        .with_context(|| format!("flushing {}", tmp.display()))?;
    if written > cap {
        anyhow::bail!("{uri} body exceeds cap {cap}");
    }
    Ok(())
}

async fn copy_to_tmp(src: &Path, tmp: &Path, cap: u64) -> anyhow::Result<()> {
    let metadata = tokio::fs::metadata(src)
        .await
        .with_context(|| format!("reading metadata for {}", src.display()))?;
    if metadata.len() > cap {
        anyhow::bail!(
            "{} is {} bytes, exceeds cap {}",
            src.display(),
            metadata.len(),
            cap
        );
    }
    tokio::fs::copy(src, tmp)
        .await
        .with_context(|| format!("copying {} -> {}", src.display(), tmp.display()))?;
    Ok(())
}

/// Parse `hf://repo[@rev]/filename` into `(repo[@rev], filename)`.
fn parse_hf_uri(uri: &str) -> anyhow::Result<(String, String)> {
    let body = uri
        .strip_prefix("hf://")
        .with_context(|| format!("expected hf:// scheme, got: {uri}"))?;
    let (repo, filename) = body
        .rsplit_once('/')
        .with_context(|| format!("hf:// uri must end in /filename, got: {uri}"))?;
    if repo.is_empty() || filename.is_empty() {
        anyhow::bail!("malformed hf:// uri: {uri}");
    }
    Ok((repo.to_string(), filename.to_string()))
}

// Some(uri) selects a file location; None asks the caller to resolve the NGC
// artifact. The file is still required, and its MDC checksum is unchanged.
fn checked_file_uri(
    cf: &CheckedFile,
    source: &str,
    local_model_path: Option<&Path>,
    is_custom: bool,
) -> anyhow::Result<Option<String>> {
    use std::borrow::Cow;

    // Coerce path-only into a synthetic file:// URL up front so the
    // scheme dispatch below covers both shapes uniformly. `absolute`
    // (not `canonicalize`) — worker paths often don't exist here.
    let url: Cow<url::Url> = if let Some(u) = cf.url() {
        Cow::Borrowed(u)
    } else {
        let Some(p) = cf.path() else {
            anyhow::bail!("CheckedFile has neither path nor url");
        };
        let abs = std::path::absolute(p)?;
        Cow::Owned(
            url::Url::from_file_path(&abs)
                .map_err(|()| anyhow::anyhow!("invalid file path: {}", abs.display()))?,
        )
    };

    match url.scheme() {
        "http" | "https" | "hf" => Ok(Some(url.to_string())),
        "file" => {
            // Prefer the worker location, then the frontend's --model-path.
            // Only model-provided files can fall back to the original HF/NGC source.
            let path = url
                .to_file_path()
                .map_err(|()| anyhow::anyhow!("invalid file uri: {url}"))?;
            let filename = path
                .file_name()
                .and_then(|f| f.to_str())
                .with_context(|| format!("no filename in file uri: {url}"))?;
            if path.exists() {
                return Ok(Some(url.to_string()));
            }
            if let Some(prefix) = local_model_path {
                let local = prefix.join(filename);
                if local.exists() {
                    return file_uri_for(&local).map(Some);
                }
            }
            if is_custom {
                anyhow::bail!(
                    "custom file {filename} not reachable on this host \
                     (worker path {} missing, no --model-path overlay); \
                     custom files aren't published on HF, so ensure the \
                     file exists at the same path on every host (shared \
                     mount) or pass --model-path with the same basename",
                    path.display()
                );
            }
            if source.starts_with("ngc://") {
                return Ok(None);
            }
            Ok(Some(format!("hf://{source}/{filename}")))
        }
        _ => Ok(Some(url.to_string())),
    }
}

fn file_uri_for(p: &Path) -> anyhow::Result<String> {
    Ok(url::Url::from_file_path(std::path::absolute(p)?)
        .map_err(|()| anyhow::anyhow!("invalid file path: {}", p.display()))?
        .to_string())
}

fn uri_basename(uri: &str) -> anyhow::Result<String> {
    url::Url::parse(uri)
        .with_context(|| format!("parsing uri: {uri}"))?
        .path_segments()
        .and_then(|mut s| s.rfind(|s| !s.is_empty()))
        .map(String::from)
        .with_context(|| format!("no basename in uri: {uri}"))
}

fn pf_checked_file(p: &PromptFormatterArtifact) -> &CheckedFile {
    match p {
        PromptFormatterArtifact::HfTokenizerConfigJson(cf)
        | PromptFormatterArtifact::HfChatTemplateJinja { file: cf, .. }
        | PromptFormatterArtifact::HfChatTemplateJson { file: cf, .. } => cf,
    }
}

fn pf_checked_file_mut(p: &mut PromptFormatterArtifact) -> &mut CheckedFile {
    match p {
        PromptFormatterArtifact::HfTokenizerConfigJson(cf)
        | PromptFormatterArtifact::HfChatTemplateJinja { file: cf, .. }
        | PromptFormatterArtifact::HfChatTemplateJson { file: cf, .. } => cf,
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, Builder, Default)]
pub struct ModelDeploymentCard {
    /// Human readable model name, e.g. "Meta Llama 3.1 8B Instruct"
    pub display_name: String,

    // Cache the Slugified display_name so we can share references to it
    slug: Slug,

    /// Original Hugging Face repository, NGC URI, or local model path.
    /// When `display_name` is customized (e.g., via `--served-model-name`),
    /// this field preserves the original repository path needed for downloads.
    /// Falls back to `display_name` if not set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_path: Option<String>,

    /// Model information
    pub model_info: Option<ModelInfoType>,

    /// Tokenizer configuration
    pub tokenizer: Option<TokenizerKind>,

    /// Prompt Formatter configuration
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_formatter: Option<PromptFormatterArtifact>,

    /// chat template may be stored as a separate file instead of in `prompt_formatter`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_template_file: Option<PromptFormatterArtifact>,

    /// Generation config - default sampling params
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gen_config: Option<GenerationConfig>,

    /// Prompt Formatter Config
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_context: Option<Vec<PromptContextMixin>>,

    /// Architectural context maximum derived from model or tokenizer metadata.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default)]
    pub architectural_max_context_length: Option<u32>,

    /// Size of a KV cache block.
    /// Passed to the engine, KV router, and trace replay hash path.
    pub kv_cache_block_size: u32,

    /// How many times a request can be migrated to another worker if the HTTP server lost
    /// connection to the current worker.
    pub migration_limit: u32,

    /// Specifies whether the model is a chat, completions, etc model.
    pub model_type: ModelType,

    /// Specifies the model input type.
    /// `Tokens` for engines that expect pre-processed input.
    /// `Text` for engines that take care of pre-processing themselves.
    pub model_input: ModelInput,

    /// Processing stage this worker handles (Prefill, Decode, Encode, Aggregated).
    /// Orthogonal to `model_type` (which describes endpoints exposed).
    ///
    /// Every worker must set this explicitly. `None` means the worker has
    /// not declared a worker type and is treated as misconfiguration:
    /// `Model::ws_type_and_needs` returns `None`, the serving-readiness
    /// gate refuses to vouch for the namespace, and `register_model`
    /// rejects such cards outright. The `Option<>` type and
    /// `#[serde(default)]` are kept so older cards still deserialize, but
    /// downstream readers treat them as not-ready.
    #[serde(default)]
    pub worker_type: Option<dynamo_router_protocol::worker_type::WorkerType>,

    /// Peer worker types this worker requires to serve traffic, in DNF form.
    /// The outer `Vec` is OR; each inner `Vec` is an AND-set of required
    /// worker types. Empty outer `Vec` means "no peers required."
    ///
    /// Examples:
    /// - Prefill worker: `[[Decode]]` — needs a Decode peer.
    /// - Encode worker: `[[Prefill, Decode], [Aggregated]]` — needs either a
    ///   P+D pair or a single Aggregated peer.
    #[serde(default)]
    pub needs: Vec<Vec<dynamo_router_protocol::worker_type::WorkerType>>,

    /// LoRA metadata for routing
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lora: Option<LoraInfo>,

    /// Additional names this model responds to (aliases).
    /// Requests using any of these names will be routed to this worker.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<String>,

    /// User-defined metadata for custom worker behavior
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_data: Option<serde_json::Value>,

    #[serde(default)]
    pub runtime_config: ModelRuntimeConfig,

    /// Tensor model configuration for tensor-serving protocols.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default)]
    pub tensor_model_config: Option<TensorModelConfig>,

    /// Media decoding configuration
    #[serde(default)]
    pub media_decoder: Option<MediaDecoder>,

    /// Media fetching configuration
    #[serde(default)]
    pub media_fetcher: Option<MediaFetcher>,

    /// Per-worker-set router configuration override.
    /// When set, the frontend watcher uses this instead of the global frontend router config.
    /// Falls back to the frontend-level config when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub router_config: Option<RouterConfig>,

    /// Optional authoritative KV-indexer compatibility and isolation material.
    ///
    /// A present dimension replaces its component-derived default. Entry labels are deliberately
    /// uninterpreted so engine-specific compatibility facts do not expand this schema.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default)]
    pub indexer_identity: Option<IndexerIdentitySpec>,

    /// Sibling files (e.g. `preprocessor_config.json`) the worker
    /// advertises alongside the typed slots.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_files: Vec<CheckedFile>,

    #[serde(skip, default)]
    checksum: OnceLock<String>,

    /// Set when this card loads its tokenizer: one more than its largest token id.
    #[serde(skip, default)]
    tokenizer_id_bound: OnceLock<Option<usize>>,
}

pub use dynamo_lora::LoraInfo;

/// The engine whose native scoring profile serves SystemOne decisions for a model, derived
/// from the capabilities its workers advertise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoringBackend {
    Sglang,
    Vllm,
}

impl ScoringBackend {
    pub fn decision_capabilities(self) -> dynamo_decisions::Capabilities {
        dynamo_decisions::Capabilities {
            max_questions: dynamo_decisions::ParseOptions::default().max_questions,
            max_candidates: self.max_candidates(),
            supports_predicate: true,
            supports_choice: true,
            supports_score: true,
            measured_cache_reads: true,
            prompt_format_version: 1,
        }
    }

    pub fn format(self) -> &'static str {
        match self {
            Self::Sglang => "sglang",
            Self::Vllm => "vllm",
        }
    }

    pub fn output_tokens(self) -> usize {
        match self {
            Self::Sglang => 0,
            Self::Vllm => 1,
        }
    }

    pub fn max_candidates(self) -> usize {
        match self {
            Self::Sglang => 255,
            // The qualified causal profile uses A-Z labels, not the engine's 128-ID limit.
            Self::Vllm => 26,
        }
    }
}

impl ModelDeploymentCard {
    /// Number of typed metadata slots (`model_info`, `tokenizer`,
    /// `prompt_formatter`, `chat_template_file`, `gen_config`). Used as
    /// a capacity hint for [`Self::iter_metadata_files`].
    const TYPED_SLOT_COUNT: usize = 5;

    pub fn builder() -> ModelDeploymentCardBuilder {
        ModelDeploymentCardBuilder::default()
    }

    /// Return this card's worker role.
    ///
    /// A card without `worker_type` is bucketed as aggregated only so it has a key; the
    /// serving-readiness gate still refuses to vouch for its namespace.
    pub fn effective_worker_type(&self) -> dynamo_router_protocol::worker_type::WorkerType {
        self.worker_type
            .unwrap_or(dynamo_router_protocol::worker_type::WorkerType::Aggregated)
    }

    /// Create a ModelDeploymentCard where only the name is filled in.
    ///
    /// Single-process setups don't need an MDC to communicate model details, but it
    /// simplifies the code to assume we always have one. This is how you get one in those
    /// cases. A quasi-null object: <https://en.wikipedia.org/wiki/Null_object_pattern>
    pub fn with_name_only(name: &str) -> ModelDeploymentCard {
        ModelDeploymentCard {
            display_name: name.to_string(),
            slug: Slug::from_string(name),
            ..Default::default()
        }
    }

    /// Load a model deployment card from a JSON file
    pub fn load_from_json_file<P: AsRef<Path>>(file: P) -> std::io::Result<Self> {
        let contents = std::fs::read_to_string(&file)?;
        Ok(serde_json::from_str(&contents).inspect_err(|err| {
            dynamo_tokenizers::log_json_err(&file.as_ref().display().to_string(), &contents, err)
        })?)
    }

    /// Load a model deployment card from a JSON string
    pub fn load_from_json_str(contents: &str) -> Result<Self, anyhow::Error> {
        Ok(serde_json::from_str(contents)
            .inspect_err(|err| dynamo_tokenizers::log_json_err("unknown", contents, err))?)
    }

    //
    // Methods
    //

    /// Save the model deployment card to a JSON file
    pub fn save_to_json_file(&self, file: &str) -> Result<(), anyhow::Error> {
        std::fs::write(file, self.to_json()?)?;
        Ok(())
    }

    #[inline]
    pub fn name(&self) -> &str {
        &self.display_name
    }

    #[inline]
    pub fn slug(&self) -> &Slug {
        &self.slug
    }

    /// Effective serving context: runtime engine limit, then architectural maximum.
    pub fn effective_context_length(&self) -> u32 {
        self.runtime_config
            .context_length
            .or(self.architectural_max_context_length)
            .unwrap_or(0)
    }

    pub(crate) fn for_mdc_wire(&self) -> Self {
        let mut card = self.clone();
        card.runtime_config.normalize_structural_tag_compatibility();
        card
    }

    /// Serialize the model deployment card to a JSON string
    pub fn to_json(&self) -> Result<String, anyhow::Error> {
        Ok(serde_json::to_string(&self.for_mdc_wire())?)
    }

    /// Per-MDC resolve directory. After `download_config` runs, every
    /// typed slot + harvested sibling is symlinked here for
    /// `from_pretrained(local_dir)` consumers. Pure path — does not
    /// create the directory; the resolve pipeline owns that.
    pub fn local_dir(&self) -> PathBuf {
        let dir = mdc_local_path(&self.slug, self.mdcsum());
        let verified = dir.with_extension("verified");
        if let Some((file, _)) = self.iter_metadata_files().first()
            && let Some(parent) = file.path().and_then(Path::parent)
            && (parent == verified
                || (parent.parent() == Some(&verified)
                    && parent.file_name().is_some_and(|name| {
                        blake3::Hash::from_hex(name.as_encoded_bytes()).is_ok()
                    })))
        {
            return parent.to_owned();
        }
        dir
    }

    pub fn supports_decisions(&self) -> bool {
        self.decision_profile().is_some()
    }

    pub fn decision_profile(
        &self,
    ) -> Option<(
        crate::decision::DecisionExecution,
        dynamo_decisions::Capabilities,
    )> {
        use crate::decision::{DECISION_WORKER_V1, DecisionExecution, WorkerDecisionCapabilities};
        if let Some(value) = self.runtime_config.runtime_data.get(DECISION_WORKER_V1) {
            // Presence is authoritative: malformed or ambiguous metadata cannot fall back to causal scoring.
            if self
                .runtime_config
                .supports_runtime_capability(SGLANG_SYSTEMONE_SERIAL_V1)
                || self.runtime_config.supports_runtime_capability(
                    crate::local_model::runtime_config::VLLM_CAUSAL_DECISION_V1,
                )
                || self.worker_type
                    != Some(dynamo_router_protocol::worker_type::WorkerType::Aggregated)
                || !self.needs.is_empty()
            {
                return None;
            }
            let capabilities = WorkerDecisionCapabilities::parse(value).ok()?;
            return Some((
                DecisionExecution::WorkerCanonicalV1,
                capabilities.decision_capabilities(),
            ));
        }
        self.systemone_backend().map(|backend| {
            (
                DecisionExecution::DynamoFrontend(backend),
                backend.decision_capabilities(),
            )
        })
    }

    pub fn is_systemone_serial_eligible(&self) -> bool {
        self.systemone_backend().is_some()
    }

    pub fn systemone_backend(&self) -> Option<ScoringBackend> {
        use crate::local_model::runtime_config::{
            VLLM_CAUSAL_DECISION_V1, VLLM_INFERENCE_V1_GENERATE_CAPABILITY,
        };
        let sglang = self
            .runtime_config
            .supports_runtime_capability(SGLANG_GENERATE_CAPABILITY)
            && self
                .runtime_config
                .supports_runtime_capability(SGLANG_SYSTEMONE_SERIAL_V1);
        let vllm = self
            .runtime_config
            .supports_runtime_capability(VLLM_INFERENCE_V1_GENERATE_CAPABILITY)
            && self
                .runtime_config
                .supports_runtime_capability(VLLM_CAUSAL_DECISION_V1);
        let backend = match (sglang, vllm) {
            (true, false) => ScoringBackend::Sglang,
            (false, true) => ScoringBackend::Vllm,
            _ => return None,
        };
        (self.runtime_config.max_num_seqs == Some(1)
            && self.runtime_config.data_parallel_size == 1
            && self.worker_type
                == Some(dynamo_router_protocol::worker_type::WorkerType::Aggregated)
            && self.needs.is_empty()
            && self.lora.is_none()
            && !self
                .runtime_config
                .runtime_data
                .contains_key(SPEC_DECODE_RUNTIME_KEY))
        .then_some(backend)
    }

    pub fn mdcsum(&self) -> &str {
        self.checksum
            .get_or_init(|| {
                // Only include the important fields
                let mut bytes_to_hash: Vec<u8> = Vec::with_capacity(512);
                bytes_to_hash.extend(self.display_name.as_bytes());

                // The files can be either a URL or a local path, so we ignore that and hash their
                // checksum instead, which won't change wherever they are.

                if let Some(model_info) = self.model_info.as_ref() {
                    bytes_to_hash.extend(model_info.checksum().as_bytes());
                }
                if let Some(tokenizer) = self.tokenizer.as_ref() {
                    bytes_to_hash.extend(tokenizer.checksum().as_bytes());
                }
                if let Some(prompt_formatter) = self.prompt_formatter.as_ref() {
                    bytes_to_hash.extend(prompt_formatter.checksum().as_bytes());
                }
                if let Some(chat_template) = self.chat_template_file.as_ref() {
                    bytes_to_hash.extend(chat_template.checksum().as_bytes());
                }
                if let Some(gen_config) = self.gen_config.as_ref() {
                    bytes_to_hash.extend(gen_config.checksum().as_bytes());
                }

                // extra_files: hash sorted (basename, checksum) pairs so
                // (a) workers with identical siblings produce the same
                // mdcsum regardless of `read_dir` order, and (b) the same
                // bytes under different filenames don't collide — otherwise
                // the frontend cache could serve a local_dir missing siblings.
                let mut extras: Vec<(&str, &str)> = self
                    .extra_files
                    .iter()
                    .map(|cf| (cf.basename().unwrap_or(""), cf.checksum().hash()))
                    .collect();
                extras.sort_unstable();
                for (name, h) in &extras {
                    bytes_to_hash.extend(name.as_bytes());
                    bytes_to_hash.push(0);
                    bytes_to_hash.extend(h.as_bytes());
                }

                if let Some(prompt_context_vec) = self.prompt_context.as_ref() {
                    // Paste it as the bytes of the debug format. It's a Vec of enum, so this should be
                    // fine. If the debug representation changes that only happens in a new release.
                    bytes_to_hash.extend(format!("{prompt_context_vec:?}").as_bytes());
                }
                bytes_to_hash.extend(self.effective_context_length().to_be_bytes());
                bytes_to_hash.extend(self.kv_cache_block_size.to_be_bytes());

                // worker_type/needs participate in the checksum so that a rolling
                // update that changes only those is correctly
                // rejected as incompatible with the existing WorkerSet (forcing
                // drain-and-redeploy) instead of silently joining and serving
                // stale readiness data.
                //
                // worker_type discriminator: 0 = None, then the variant ordinal.
                match self.worker_type {
                    None => bytes_to_hash.push(0),
                    Some(dynamo_router_protocol::worker_type::WorkerType::Prefill) => bytes_to_hash.push(1),
                    Some(dynamo_router_protocol::worker_type::WorkerType::Decode) => bytes_to_hash.push(2),
                    Some(dynamo_router_protocol::worker_type::WorkerType::Encode) => bytes_to_hash.push(3),
                    Some(dynamo_router_protocol::worker_type::WorkerType::Aggregated) => bytes_to_hash.push(4),
                }
                // needs is DNF: hash length(outer) || for each alt { length(inner) || each variant }
                bytes_to_hash.extend((self.needs.len() as u32).to_be_bytes());
                for alt in &self.needs {
                    bytes_to_hash.extend((alt.len() as u32).to_be_bytes());
                    for w in alt {
                        let v: u8 = match w {
                            dynamo_router_protocol::worker_type::WorkerType::Prefill => 1,
                            dynamo_router_protocol::worker_type::WorkerType::Decode => 2,
                            dynamo_router_protocol::worker_type::WorkerType::Encode => 3,
                            dynamo_router_protocol::worker_type::WorkerType::Aggregated => 4,
                        };
                        bytes_to_hash.push(v);
                    }
                }

                if let Some(router_config) = self.router_config.as_ref()
                    && let Ok(bytes) = serde_json::to_vec(router_config)
                {
                    // Hash router_config separately so we extend bytes_to_hash with a
                    // fixed-size digest (32 bytes) rather than the full JSON payload.
                    // [gluo TODO] take checksum() approach that is the same as above,
                    // along with this effort, we should reorganize where RouterConfig
                    // should be defined.
                    bytes_to_hash.extend(blake3::hash(&bytes).as_bytes());
                }

                if let Some(identity) = self.indexer_identity.as_ref() {
                    append_indexer_identity_checksum(&mut bytes_to_hash, identity);
                }

                // Aliases participate in the checksum. Every worker in a
                // deployment carries the same static --served-model-name list,
                // so their checksums still match and they share one WorkerSet;
                // changing the alias list rolls a new WorkerSet (consistent per
                // set) rather than mutating a live one in place. `aliases` holds
                // only the alternate names (the primary is `display_name`, hashed
                // above), so order within the list still matters — hash in order.
                // Skipped entirely when empty so a card without aliases keeps the
                // same checksum as before this field existed (no spurious
                // WorkerSet split on upgrade); this is the last hashed field, so
                // omission is unambiguous.
                if !self.aliases.is_empty() {
                    bytes_to_hash.extend((self.aliases.len() as u32).to_be_bytes());
                    for alias in &self.aliases {
                        bytes_to_hash.extend((alias.len() as u32).to_be_bytes());
                        bytes_to_hash.extend(alias.as_bytes());
                    }
                }

                // A `/generate` format reads engine facts from the selected card,
                // so workers that report different ones must not share a
                // WorkerSet. Absent on existing deployments, whose checksums stay.
                append_runtime_contract_checksum(
                    &mut bytes_to_hash,
                    &self.runtime_config,
                    crate::local_model::runtime_config::GENERATE_ENGINE_INFO_RUNTIME_KEY,
                );

                // Tower/connector LoRA changes vLLM's multimodal cache identity.
                // Isolate such workers from the default/missing=false WorkerSet
                // without changing checksums for existing deployments.
                if self.runtime_config.runtime_flag_enabled(
                    crate::local_model::runtime_config::VLLM_ENABLE_TOWER_CONNECTOR_LORA_RUNTIME_KEY,
                ) {
                    bytes_to_hash.extend_from_slice(b"\0vllm_enable_tower_connector_lora\0true");
                }

                if self.runtime_config.runtime_flag_enabled(
                    crate::local_model::runtime_config::VLLM_INFERENCE_V1_GENERATE_CAPABILITY,
                ) {
                    bytes_to_hash
                        .extend_from_slice(b"\0vllm_inference_v1_generate\0true");
                }

                // Preserve legacy checksums when serial scoring is unavailable.
                if let Some(backend) = self.systemone_backend() {
                    match backend {
                        ScoringBackend::Sglang => bytes_to_hash.extend_from_slice(b"\0sglang_systemone_serial_v1\0true"),
                        ScoringBackend::Vllm => bytes_to_hash.extend_from_slice(b"\0vllm_causal_decision_v1\0true"),
                    }
                }

                if let Some(value) = self.runtime_config.runtime_data.get(crate::decision::DECISION_WORKER_V1) {
                    let normalized = crate::decision::WorkerDecisionCapabilities::parse(value)
                        .ok().and_then(|caps| serde_json::to_value(caps).ok())
                        .unwrap_or_else(|| value.clone());
                    append_contract_checksum(&mut bytes_to_hash, crate::decision::DECISION_WORKER_V1, &normalized);
                }

                // Opaque JSON cannot be dispatched to older workers that ignore it.
                if self.runtime_config.runtime_flag_enabled(
                    crate::local_model::runtime_config::JSON_MULTIMODAL_CAPABILITY,
                ) {
                    bytes_to_hash.extend_from_slice(b"\0custom_json_v1\0true");
                }

                // Nor can Generate content_parts, which older workers drop.
                if self.runtime_config.runtime_flag_enabled(
                    crate::local_model::runtime_config::VLLM_GENERATE_CONTENT_PARTS_CAPABILITY,
                ) {
                    bytes_to_hash.extend_from_slice(b"\0vllm_generate_content_parts\0true");
                }

                // The Qwen video contract is resolved per cohort, not per card.
                // Nemotron contracts still partition WorkerSets by checksum.
                append_runtime_contract_checksum(
                    &mut bytes_to_hash,
                    &self.runtime_config,
                    VLLM_NEMOTRON_VIDEO_PROCESSOR_CONTRACT_RUNTIME_KEY,
                );

                if let Some(enabled) = self.runtime_config.responses_raw_reasoning_override() {
                    // Separate explicit disclosure policies from the legacy
                    // parser-derived default while preserving old card checksums.
                    bytes_to_hash.extend_from_slice(b"\0responses_emit_raw_reasoning\0");
                    bytes_to_hash.push(u8::from(enabled));
                }

                // Keep workers with different cancellation semantics out of the same
                // admitted cohort during rolling upgrades. Missing and false stay compatible.
                if self.runtime_config.runtime_flag_enabled(
                    crate::local_model::runtime_config::DISAGG_PREFILL_CANCEL_ANYTIME_V1,
                ) {
                    bytes_to_hash
                        .extend_from_slice(b"\0disagg_prefill_cancel_anytime_v1\0true");
                }

                if self.runtime_config.runtime_flag_enabled(
                    crate::local_model::runtime_config::SGLANG_EBNF_FULL_ASSISTANT_CAPABILITY,
                ) {
                    bytes_to_hash.extend_from_slice(b"\0sglang_ebnf_full_assistant\0true");
                }

                // TODO: Do we want any other user_data or runtime_config?

                blake3::hash(&bytes_to_hash).to_string()
            })
            .as_ref()
    }

    /// Is this a full model card with tokenizer?
    /// There are cases where we have a placeholder card (see `with_name_only`).
    pub fn has_tokenizer(&self) -> bool {
        self.tokenizer.is_some()
    }

    /// Identify the Mistral parser format even when Rust cannot load the tokenizer.
    /// Downloaded artifacts take precedence over local-source fallbacks.
    pub fn mistral_tokenizer_version(&self) -> Option<u32> {
        #[derive(Deserialize)]
        struct Header {
            config: Version,
        }
        #[derive(Deserialize)]
        struct Version {
            version: String,
        }
        let directories = [self.local_dir(), PathBuf::from(self.source_path())];
        let tekken = self
            .tokenizer
            .as_ref()
            .and_then(TokenizerKind::tekken_file)
            .and_then(CheckedFile::path)
            .or_else(|| {
                self.extra_files
                    .iter()
                    .filter_map(CheckedFile::path)
                    .find(|path| path.file_name().is_some_and(|name| name == "tekken.json"))
            })
            .map(Path::to_path_buf)
            .or_else(|| {
                directories
                    .iter()
                    .map(|dir| dir.join("tekken.json"))
                    .find(|path| path.is_file())
            });
        if let Some(path) = tekken {
            let version = (|| -> Result<u32> {
                let file = std::fs::File::open(&path)?;
                let header: Header = serde_json::from_reader(std::io::BufReader::new(file))?;
                header
                    .config
                    .version
                    .strip_prefix('v')
                    .context("Mistral tokenizer version must start with v")?
                    .parse()
                    .context("invalid Mistral tokenizer version")
            })();
            return match version {
                Ok(version) => Some(version),
                Err(error) => {
                    tracing::warn!(path = %path.display(), %error, "Mistral tokenizer version is unknown");
                    None
                }
            };
        }

        if let Some(version) = self
            .extra_files
            .iter()
            .filter_map(CheckedFile::path)
            .find_map(crate::hub::mistral_sentencepiece_version)
        {
            return Some(version);
        }
        for dir in directories {
            let Ok(entries) = std::fs::read_dir(dir) else {
                continue;
            };
            if let Some(version) = entries
                .flatten()
                .find_map(|entry| crate::hub::mistral_sentencepiece_version(&entry.path()))
            {
                return Some(version);
            }
        }
        None
    }

    /// Model info from `config.json`, or from `tekken.json` for Mistral-native
    /// checkpoints, which have no `config.json`.
    pub fn resolved_model_info(&self) -> Result<Option<Arc<dyn ModelInfo>>> {
        if let Some(model_info) = &self.model_info {
            return model_info.get_model_info().map(Some);
        }
        let Some(checked_file) = self.tokenizer.as_ref().and_then(TokenizerKind::tekken_file)
        else {
            return Ok(None);
        };
        let metadata = TekkenMetadata::from_checked_file(checked_file)?;
        let Some(eos_token_id) = metadata.special_token_id("</s>") else {
            anyhow::bail!("tekken tokenizer has no </s> token");
        };
        Ok(Some(Arc::new(TekkenModelInfo {
            bos_token_id: metadata.special_token_id("<s>"),
            eos_token_ids: vec![eos_token_id],
            vocab_size: metadata.config.default_vocab_size,
        })))
    }

    /// Load the tokenizer as a generic, backend-agnostic `Tokenizer` trait object.
    /// This supports both HuggingFace `tokenizer.json` and tiktoken `.model`/`.tiktoken` files.
    ///
    /// Tokenizer backend controls:
    /// - `runtime_config.tokenizer_backend` — select `default`, `fastokens`, or `basetenkenizer`
    /// - `DYN_TOKENIZER` — fallback backend for callers without explicit runtime config
    /// - `runtime_config.tokenizer_fallback_enabled` — control whether an alternate backend load
    ///   failure falls back to HuggingFace
    /// - `DYN_TOKENIZER_FALLBACK=0` — fallback control for callers without explicit runtime config
    /// - `DYN_TOKENIZER_CACHE=0` — disable the L1 prefix cache that records tokenizations
    ///   at special-token boundaries (enabled by default; any other value keeps it enabled)
    /// - `DYN_TOKENIZER_CACHE_BYTES=<n>` — combined token-ID byte budget for all models
    ///   in this process. On Linux, the default is 1/16 of this process's cgroup memory
    ///   limit, capped at 8 GiB. Without a cgroup limit below 90% of host memory, or on
    ///   other platforms, the default is 64 MiB. Valid overrides, including zero, bypass
    ///   detection; surrounding whitespace is ignored and unparseable values use 64 MiB.
    ///   The budget is read once when the first eligible tokenizer creates the shared
    ///   cache and is not resized if the limit changes later. Models compete for
    ///   capacity without reserved shares.
    ///   Cache metadata and tokenizer objects are excluded, so resident memory is
    ///   typically 1.3-3.3x the budget; eviction is deferred.
    /// - `DYN_TOKENIZER_CACHE_EXTEND=0` — disable partial-hit extension. By default
    ///   (when the cache is enabled) a partial hit also caches the new suffix so each
    ///   turn of a growing multi-turn conversation hits deeper than the last, keeping
    ///   per-turn tokenization cost flat instead of growing with history. Set to `0` to
    ///   fall back to the original hit-without-insert behavior.
    pub fn tokenizer(&self) -> anyhow::Result<dynamo_tokenizers::Tokenizer> {
        self.tokenizer_with_options(Default::default(), false)
    }

    /// `None` until this card loads its tokenizer, then `Some` of the
    /// tokenizer's token id bound. That bound is `None` if unknown (tiktoken).
    pub fn tokenizer_id_bound(&self) -> Option<Option<usize>> {
        self.tokenizer_id_bound.get().copied()
    }

    pub fn embedding_tokenizer_with_options(
        &self,
        options: dynamo_tokenizers::TokenizerOptions,
    ) -> anyhow::Result<dynamo_tokenizers::Tokenizer> {
        self.tokenizer_with_options(options, options.add_special_tokens)
    }

    fn tokenizer_with_options(
        &self,
        options: dynamo_tokenizers::TokenizerOptions,
        force_hugging_face: bool,
    ) -> anyhow::Result<dynamo_tokenizers::Tokenizer> {
        let tokenizer_backend = if force_hugging_face {
            TokenizerBackend::Default
        } else {
            self.runtime_config.effective_tokenizer_backend()
        };
        let is_fallback_enabled = self.runtime_config.is_tokenizer_fallback_enabled()?;

        let cache_enabled =
            tokenizer_cache_enabled(std::env::var("DYN_TOKENIZER_CACHE").ok().as_deref());
        // Partial-hit extension is on by default; disable with DYN_TOKENIZER_CACHE_EXTEND=0.
        let cache_extend = !matches!(
            std::env::var("DYN_TOKENIZER_CACHE_EXTEND").ok().as_deref(),
            Some("0")
        );

        let inner: Arc<dyn dynamo_tokenizers::traits::Tokenizer> = match &self.tokenizer {
            Some(TokenizerKind::HfTokenizerJson(checked_file)) => {
                let p = checked_file.path().ok_or_else(|| {
                    anyhow::anyhow!("Tokenizer is URL-backed ({:?})", checked_file.url())
                })?;

                // Use the selected backend's vocabulary for the cache and token ID checks.
                type Loaded = (
                    Arc<dyn dynamo_tokenizers::traits::Tokenizer>,
                    TokenizerBackend,
                    Vec<String>,
                    Option<usize>,
                );
                // Embedding tokenizers use the HF post-processor to apply BOS/EOS when
                // requested; normal tokenizers keep their existing defaults.
                let load_hf = || -> anyhow::Result<Loaded> {
                    let hf = dynamo_tokenizers::HuggingFaceTokenizer::from_file(p)
                        .with_context(|| format!("model '{}' ({})", self.name(), p.display()))?;
                    let specials = hf.special_tokens().to_vec();
                    let id_bound = hf.token_id_bound();
                    let hf = dynamo_tokenizers::traits::Tokenizer::with_options(hf, options);
                    Ok((Arc::new(hf), TokenizerBackend::Default, specials, id_bound))
                };

                // Pick the inner backend.
                let (raw, cache_backend, specials, id_bound): Loaded = match tokenizer_backend {
                    TokenizerBackend::Default => load_hf()?,
                    TokenizerBackend::Fastokens => {
                        if let Some(path_str) = p.to_str() {
                            match dynamo_tokenizers::FastTokenizer::from_file(path_str) {
                                Ok(fast) => {
                                    tracing::info!("Using fastokens tokenizer backend");
                                    let specials = fast.special_tokens().to_vec();
                                    let id_bound = fast.token_id_bound();
                                    (
                                        Arc::new(fast),
                                        TokenizerBackend::Fastokens,
                                        specials,
                                        id_bound,
                                    )
                                }
                                Err(e) => {
                                    if !is_fallback_enabled {
                                        return Err(e).context(
                                            "failed to load fastokens tokenizer backend and fallback is disabled",
                                        );
                                    }
                                    tracing::warn!(
                                        %e,
                                        "Failed to load fastokens, falling back to HuggingFace"
                                    );
                                    load_hf()?
                                }
                            }
                        } else {
                            if !is_fallback_enabled {
                                anyhow::bail!(
                                    "failed to load fastokens tokenizer backend because tokenizer path contains non-UTF-8 characters and fallback is disabled: {}",
                                    p.display()
                                );
                            }
                            tracing::warn!(
                                path = %p.display(),
                                "Tokenizer path contains non-UTF-8 characters, skipping fastokens; falling back to HuggingFace"
                            );
                            load_hf()?
                        }
                    }
                    TokenizerBackend::Basetenkenizer => {
                        if let Some(path_str) = p.to_str() {
                            match dynamo_tokenizers::BasetenTokenizer::from_file(path_str) {
                                Ok(baseten) => {
                                    tracing::info!("Using basetenkenizer tokenizer backend");
                                    let specials = baseten.special_tokens().to_vec();
                                    let id_bound = baseten.token_id_bound();
                                    (
                                        Arc::new(baseten),
                                        TokenizerBackend::Basetenkenizer,
                                        specials,
                                        id_bound,
                                    )
                                }
                                Err(e) => {
                                    if !is_fallback_enabled {
                                        return Err(e).context(
                                            "failed to load basetenkenizer tokenizer backend and fallback is disabled",
                                        );
                                    }
                                    tracing::warn!(
                                        %e,
                                        "Failed to load basetenkenizer, falling back to HuggingFace"
                                    );
                                    load_hf()?
                                }
                            }
                        } else {
                            if !is_fallback_enabled {
                                anyhow::bail!(
                                    "failed to load basetenkenizer tokenizer backend because tokenizer path contains non-UTF-8 characters and fallback is disabled: {}",
                                    p.display()
                                );
                            }
                            tracing::warn!(
                                path = %p.display(),
                                "Tokenizer path contains non-UTF-8 characters, skipping basetenkenizer; falling back to HuggingFace"
                            );
                            load_hf()?
                        }
                    }
                };
                self.tokenizer_id_bound.get_or_init(|| id_bound);

                if cache_enabled && !options.add_special_tokens {
                    let shared_cache = shared_tokenizer_cache();
                    let namespace =
                        tokenizer_cache_namespace(self.mdcsum(), cache_backend.as_str());
                    tracing::info!(
                        cache_bytes = shared_cache.max_memory_bytes(),
                        cache_extend,
                        specials = specials.len(),
                        "wrapping tokenizer in L1 prefix cache",
                    );
                    instrumented_tokenizer_cache(
                        raw,
                        specials,
                        shared_cache,
                        cache_extend,
                        self.name(),
                        &namespace,
                    )?
                } else {
                    // The prefix cache encodes text in boundary-delimited
                    // segments. Applying the HF post-processor to every segment
                    // could add BOS/EOS more than once, so embedding special-token
                    // mode bypasses that cache.
                    raw
                }
            }
            Some(TokenizerKind::TikTokenModel(checked_file)) => {
                let p = checked_file.path().ok_or_else(|| {
                    anyhow::anyhow!("Tokenizer is URL-backed ({:?})", checked_file.url())
                })?;
                let path_str = p.to_str().ok_or_else(|| {
                    anyhow::anyhow!("Tokenizer path contains invalid UTF-8: {}", p.display())
                })?;
                let tokenizer = dynamo_tokenizers::TikTokenTokenizer::from_file_auto(path_str)
                    .with_context(|| {
                        format!("Failed to load tiktoken tokenizer from {}", p.display())
                    })?;
                // tiktoken does not expose its ids.
                self.tokenizer_id_bound.get_or_init(|| None);

                let specials = tokenizer.special_tokens().to_vec();
                let raw: Arc<dyn dynamo_tokenizers::traits::Tokenizer> = Arc::new(tokenizer);
                if cache_enabled {
                    let shared_cache = shared_tokenizer_cache();
                    let namespace = tokenizer_cache_namespace(self.mdcsum(), "tiktoken");
                    tracing::info!(
                        cache_bytes = shared_cache.max_memory_bytes(),
                        cache_extend,
                        boundaries = specials.len(),
                        "wrapping tiktoken tokenizer in L1 prefix cache",
                    );
                    instrumented_tokenizer_cache(
                        raw,
                        specials,
                        shared_cache,
                        cache_extend,
                        self.name(),
                        &namespace,
                    )?
                } else {
                    raw
                }
            }
            Some(
                TokenizerKind::TekkenJson(checked_file)
                | TokenizerKind::TekkenJsonWithHfFallback {
                    tekken: checked_file,
                    ..
                },
            ) => {
                let p = checked_file.path().ok_or_else(|| {
                    anyhow::anyhow!("Tokenizer is URL-backed ({:?})", checked_file.url())
                })?;
                let path_str = p.to_str().ok_or_else(|| {
                    anyhow::anyhow!("Tokenizer path contains invalid UTF-8: {}", p.display())
                })?;
                let tokenizer = dynamo_tokenizers::TekkenTokenizer::from_file(path_str)
                    .with_context(|| {
                        format!("Failed to load tekken tokenizer from {}", p.display())
                    })?;
                self.tokenizer_id_bound
                    .get_or_init(|| dynamo_tokenizers::traits::Tokenizer::vocab_size(&tokenizer));
                // Not wrapped in the L1 prefix cache: it splits text at special-token
                // strings, which tekken encodes as ordinary text.
                Arc::new(tokenizer)
            }
            None => {
                anyhow::bail!(
                    "ModelDeploymentCard for '{}' does not have a tokenizer. \
                     Provide a supported tokenizer file (tokenizer.json, tiktoken.model, \
                     or *.tiktoken), use --use-<framework>-tokenizer to delegate \
                     tokenization to the backend, or use a non-Rust chat processor \
                     (e.g. --dyn-chat-processor vllm).",
                    self.display_name
                );
            }
        };

        Ok(dynamo_tokenizers::Tokenizer::from(inner))
    }

    pub(crate) fn set_source_path(&mut self, source_path: PathBuf) {
        self.source_path = Some(source_path.display().to_string());
    }

    /// Allow user to override the name we register this model under.
    /// Corresponds to vllm's `--served-model-name`.
    pub fn set_name(&mut self, name: &str) {
        self.display_name = name.to_string();
        self.slug = Slug::from_string(name);
    }

    pub fn source_path(&self) -> &str {
        self.source_path.as_ref().unwrap_or(&self.display_name)
    }

    /// Set additional names (aliases) this model responds to.
    pub fn set_aliases(&mut self, aliases: Vec<String>) {
        self.aliases = aliases;
    }

    /// Build an in-memory ModelDeploymentCard from a folder containing config.json,
    /// tokenizer.json and tokenizer_config.json (i.e. a huggingface repo checkout).
    /// Optional custom template.
    pub fn load_from_disk(
        config_path: impl AsRef<Path>,
        custom_template_path: Option<&Path>,
    ) -> anyhow::Result<ModelDeploymentCard> {
        Self::from_local_path(config_path.as_ref(), custom_template_path)
    }

    pub fn requires_preprocessing(&self) -> bool {
        matches!(self.model_input, ModelInput::Tokens)
    }

    /// Iterate populated metadata slots in deterministic order:
    /// model_info, tokenizer, prompt_formatter, chat_template_file,
    /// gen_config, then any `extra_files` siblings the worker harvested
    /// (preprocessor_config.json, special_tokens_map.json, etc.). Each entry
    /// is `(file, is_custom)` — `is_custom` is only ever true for
    /// operator-supplied chat templates, which can't fall back to HF.
    pub fn iter_metadata_files(&self) -> Vec<(&CheckedFile, bool)> {
        let mut out: Vec<(&CheckedFile, bool)> =
            Vec::with_capacity(Self::TYPED_SLOT_COUNT + self.extra_files.len());
        if let Some(ModelInfoType::HfConfigJson(cf)) = self.model_info.as_ref() {
            out.push((cf, false));
        }
        if let Some(tokenizer) = self.tokenizer.as_ref() {
            out.push((tokenizer.checked_file(), false));
            if let TokenizerKind::TekkenJsonWithHfFallback { hf, .. } = tokenizer {
                out.push((hf, false));
            }
        }
        if let Some(p) = self.prompt_formatter.as_ref() {
            out.push((pf_checked_file(p), p.is_custom()));
        }
        if let Some(c) = self.chat_template_file.as_ref() {
            out.push((pf_checked_file(c), c.is_custom()));
        }
        if let Some(GenerationConfig::HfGenerationConfigJson(cf)) = self.gen_config.as_ref() {
            out.push((cf, false));
        }
        for cf in &self.extra_files {
            out.push((cf, false));
        }
        out
    }

    /// Mutable mirror of [`Self::iter_metadata_files`].
    pub fn iter_metadata_files_mut(&mut self) -> Vec<(&mut CheckedFile, bool)> {
        let mut out: Vec<(&mut CheckedFile, bool)> =
            Vec::with_capacity(Self::TYPED_SLOT_COUNT + self.extra_files.len());
        if let Some(ModelInfoType::HfConfigJson(cf)) = self.model_info.as_mut() {
            out.push((cf, false));
        }
        if let Some(tokenizer) = self.tokenizer.as_mut() {
            match tokenizer {
                TokenizerKind::TekkenJsonWithHfFallback { tekken, hf } => {
                    out.push((tekken, false));
                    out.push((hf, false));
                }
                tokenizer => out.push((tokenizer.checked_file_mut(), false)),
            }
        }
        if let Some(p) = self.prompt_formatter.as_mut() {
            let is_custom = p.is_custom();
            out.push((pf_checked_file_mut(p), is_custom));
        }
        if let Some(c) = self.chat_template_file.as_mut() {
            let is_custom = c.is_custom();
            out.push((pf_checked_file_mut(c), is_custom));
        }
        if let Some(GenerationConfig::HfGenerationConfigJson(cf)) = self.gen_config.as_mut() {
            out.push((cf, false));
        }
        for cf in &mut self.extra_files {
            out.push((cf, false));
        }
        out
    }

    async fn resolve_metadata_files(
        &mut self,
        local_model_path: Option<&Path>,
    ) -> anyhow::Result<()> {
        let source = self.source_path().to_string();
        let blobs = mdc_blobs_dir()?;

        let mut entries = Vec::new();
        let mut ngc_snapshot = None;
        for (cf, is_custom) in self.iter_metadata_files() {
            let uri = match checked_file_uri(cf, &source, local_model_path, is_custom)? {
                Some(uri) => uri,
                None => {
                    let snapshot = match &ngc_snapshot {
                        Some(snapshot) => snapshot,
                        None => ngc_snapshot.insert(
                            crate::hub::from_hf(&source, /* ignore_weights = */ true).await?,
                        ),
                    };
                    // The MDC supplies the filename and expected checksum. Retry
                    // in the resolved directory; a still-missing file is an error.
                    checked_file_uri(cf, &source, Some(snapshot), is_custom)?.with_context(
                        || format!("NGC metadata file missing after fetching {source}: {cf}"),
                    )?
                }
            };
            entries.push((uri, cf.clone()));
        }

        let mut checksums = std::collections::HashMap::new();
        for (uri, expected) in &entries {
            let filename = uri_basename(uri)?;
            anyhow::ensure!(
                checksums
                    .insert(filename.clone(), expected.checksum())
                    .is_none_or(|checksum| checksum == expected.checksum()),
                "Conflicting HF metadata checksums for {filename}"
            );
        }

        let client = reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(10))
            .timeout(std::time::Duration::from_secs(300))
            .build()
            .context("building http client for metadata fetch")?;

        // Older workers may leave a duplicate of the hosted tokenizer on disk.
        let hosted_tokenizer = match &self.tokenizer {
            Some(TokenizerKind::TekkenJsonWithHfFallback { hf, .. }) => hf
                .url()
                .filter(|url| matches!(url.scheme(), "file" | "http" | "https"))
                .filter(|url| entries.iter().any(|(uri, _)| uri == url.as_str()))
                .map(|url| (url, hf)),
            _ => None,
        };
        let duplicate_uri = hosted_tokenizer
            .and_then(|(_, hf)| hf.basename())
            .map(|name| format!("hf://{source}/{name}"));
        let is_hosted_duplicate = |uri: &str, file: &CheckedFile| {
            duplicate_uri.as_deref() == Some(uri)
                && file.path().is_some()
                && hosted_tokenizer.is_some_and(|(_, hf)| file.checksum() == hf.checksum())
        };
        if let Some((url, hf)) = hosted_tokenizer
            && entries
                .iter()
                .any(|(uri, file)| is_hosted_duplicate(uri, file))
        {
            let blob = blobs.join(hf.checksum().hash());
            resolve_uri(&client, url.as_str(), hf, &blob, &Default::default()).await?;
        }

        // Each card's HF files and their untyped siblings must come from one revision.
        let mut hf_repos = std::collections::HashMap::<_, Vec<_>>::new();
        for (uri, expected) in &entries {
            if uri.starts_with("hf://") {
                let (repo, filename) = parse_hf_uri(uri)?;
                hf_repos.entry(repo).or_default().push((
                    filename,
                    expected.clone(),
                    is_hosted_duplicate(uri, expected),
                ));
            }
        }
        let mut hf_snapshots = std::collections::HashMap::new();
        let mut snapshot_dirs = std::collections::BTreeMap::new();
        let mut unavailable = Vec::new();
        let mut partial = false;
        for (repo, mut files) in hf_repos {
            let mut seen = std::collections::HashSet::new();
            // A matching snapshot can still supply siblings when the only HF items are duplicates.
            let check_hosted_duplicates = files.iter().all(|(_, _, duplicate)| *duplicate);
            let make_filter = |files: Vec<(String, CheckedFile, bool)>,
                               cached: Option<PathBuf>|
             -> Arc<crate::hub::SnapshotFilter> {
                Arc::new(move |snapshot: &Path, live| {
                    files.iter().all(|(name, expected, _)| {
                        let valid = |path: &Path| {
                            path.metadata().is_ok_and(|m| {
                                m.is_file()
                                    && m.len() <= ABSOLUTE_MAX_METADATA_BYTES
                                    && expected.size().is_none_or(|size| size == m.len())
                            }) && expected.checksum_matches(path)
                        };
                        crate::hub::staged_file(snapshot, Path::new(name), live)
                            .is_ok_and(|path| valid(&path))
                            || cached
                                .as_ref()
                                .is_some_and(|dir| valid(&dir.join(expected.checksum().hash())))
                    })
                })
            };
            let preferred = (!check_hosted_duplicates
                && files.iter().any(|(_, _, duplicate)| *duplicate))
            .then(|| make_filter(files.clone(), None));
            files.retain(|(name, file, duplicate)| {
                (check_hosted_duplicates || !duplicate)
                    && seen.insert((name.clone(), file.checksum().to_string(), file.size()))
            });
            let digests: Vec<_> = files
                .iter()
                .map(|(_, f, _)| f.checksum().hash().to_owned())
                .collect();
            // A hosted tokenizer alone cannot identify a revision's generation settings.
            if check_hosted_duplicates
                && let Some(ModelInfoType::HfConfigJson(config)) = &self.model_info
                && config
                    .url()
                    .is_some_and(|url| matches!(url.scheme(), "file" | "http" | "https"))
            {
                files.push(("config.json".into(), config.clone(), false));
            }
            let fallback = (files.len() > 1
                && digests.iter().any(|hash| blobs.join(hash).is_file()))
            .then(|| make_filter(files.clone(), Some(blobs.clone())));
            let supplies_config = files.iter().any(|(name, _, _)| name == "config.json");
            let exact = make_filter(files, None);
            let check_siblings = fallback.is_some();
            match crate::hub::from_hf_filtered(
                &repo,
                true,
                Some(exact.clone()),
                preferred,
                fallback,
            )
            .await
            {
                Ok(snapshot) => {
                    if !check_siblings || exact(&snapshot, None) {
                        snapshot_dirs.insert(snapshot.clone(), supplies_config);
                    } else {
                        partial = true;
                    }
                    hf_snapshots.insert(repo, snapshot);
                }
                Err(error) => unavailable.push((repo, digests, error)),
            }
        }

        // Recover shared bytes before linking, even if the first entry has no snapshot.
        // Only matching HF revisions contribute siblings.
        for (repo, digests, error) in unavailable {
            for digest in digests {
                let blob = blobs.join(&digest);
                let copies = entries
                    .iter()
                    .filter(|(_, file)| file.checksum().hash() == digest);
                let donors = copies
                    .clone()
                    .filter(|(uri, _)| {
                        parse_hf_uri(uri).is_ok_and(|(repo, _)| hf_snapshots.contains_key(&repo))
                    })
                    .chain(copies.clone().filter(|(uri, _)| uri.starts_with("file://")))
                    .chain(copies.clone().filter(|(uri, _)| {
                        uri.starts_with("http://") || uri.starts_with("https://")
                    }));
                let mut recovery = None;
                for (uri, file) in donors {
                    let result = resolve_uri(&client, uri, file, &blob, &hf_snapshots).await;
                    if result.is_ok() {
                        recovery = Some(result);
                        break;
                    }
                    recovery.get_or_insert(result);
                }
                if let Some(result) = recovery {
                    result?;
                    let size = blob.metadata()?.len();
                    for (uri, file) in copies {
                        if let Some(declared) = file.size() {
                            anyhow::ensure!(
                                size == declared || (size < declared && !uri.starts_with("hf://")),
                                "size mismatch for {uri}: expected {declared} bytes, cached blob has {size} bytes"
                            );
                        }
                    }
                } else if !blob.is_file() {
                    return Err(error).with_context(|| format!("resolving HF metadata for {repo}"));
                }
            }
        }

        // The first slot is the model config. A cached blob can mask a stale local copy.
        if partial
            && self.model_info.is_some()
            && let Some((uri, config)) = entries.first()
            && config.basename() == Some("config.json")
            && let Some(dir) = file_uri_parent(uri)
            && let Some(supplies_config @ false) = snapshot_dirs.get_mut(&dir)
        {
            let path = dir.join("config.json");
            *supplies_config = path.metadata().is_ok_and(|m| {
                m.is_file()
                    && m.len() <= ABSOLUTE_MAX_METADATA_BYTES
                    && config.size().is_none_or(|cap| m.len() <= cap)
            }) && config.checksum_matches(path);
        }
        for dir in entries.iter().filter_map(|(uri, _)| file_uri_parent(uri)) {
            snapshot_dirs.entry(dir).or_insert(true);
        }
        // Reuse the resolved directory on retry. Partial matches must not share
        // unadvertised siblings with an exact resolve or a different set of sources.
        let local_dir = if partial {
            let mut dir = mdc_local_path(&self.slug, self.mdcsum());
            snapshot_dirs.remove(&dir);
            dir.set_extension("verified");
            if !snapshot_dirs.is_empty() {
                let mut sources = blake3::Hasher::new();
                for (source, &supplies_config) in &snapshot_dirs {
                    sources
                        .update(source.as_os_str().as_encoded_bytes())
                        .update(&[0, u8::from(supplies_config)]);
                }
                dir.push(sources.finalize().to_string());
            }
            dir
        } else {
            self.local_dir()
        };
        std::fs::create_dir_all(&local_dir)
            .with_context(|| format!("creating MDC local dir {}", local_dir.display()))?;
        for (uri, expected) in &entries {
            let filename = uri_basename(uri)?;
            // Hash is validated at MDC deserialize; safe as a path component.
            let blake3_hex = expected.checksum().hash();
            let blob = blobs.join(blake3_hex);
            tracing::debug!(filename = %filename, uri = %uri, blake3 = %blake3_hex, "resolving");
            resolve_uri(&client, uri, expected, &blob, &hf_snapshots).await?;
            symlink_force(&blob, &local_dir.join(&filename))?;
        }
        tracing::debug!(
            display_name = %self.display_name,
            artifact_count = entries.len(),
            cache_root = %mdc_cache_root().display(),
            "resolved model metadata files",
        );

        // Harvest non-weight siblings (preprocessor_config.json, …) from
        // every snapshot dir we touched. Typed-slot basenames are passed
        // through so the harvest never overwrites them. No-op for `http://`.
        let typed_filenames: std::collections::HashSet<String> = entries
            .iter()
            .filter_map(|(uri, _)| uri_basename(uri).ok())
            .collect();
        // On a partial hit, an auxiliary HF repo must not override the model's EOS.
        for (snap, supplies_config) in snapshot_dirs {
            if snap != local_dir {
                harvest_siblings(
                    &snap,
                    &local_dir,
                    &typed_filenames,
                    !partial || supplies_config,
                )?;
            }
        }

        // Pass 3: rewrite cf.path to the cache symlink so downstream
        // tokenizer/config loaders read from a verified location.
        for (cf, _) in self.iter_metadata_files_mut() {
            cf.update_dir(&local_dir);
        }
        Ok(())
    }

    /// Resolve every metadata `CheckedFile` through the cache: fetch,
    /// blake3-verify, content-address. `local_model_path` (frontend's
    /// `--model-path`) supplies a fallback directory for `file://`
    /// slots whose worker-published location is unreachable.
    pub async fn download_config(&mut self, local_model_path: Option<&Path>) -> anyhow::Result<()> {
        // TensorBased models don't use metadata files — backend handles
        // everything.
        if self.model_type.supports_tensor() {
            tracing::debug!(
                display_name = %self.display_name,
                "Skipping config download for TensorBased model"
            );
            return Ok(());
        }
        // Single resolve pipeline: every CheckedFile (URL or local
        // path, existing or missing) flows through resolve_uri,
        // blake3-verifies, lands in the MDC cache. No new/legacy split.
        self.resolve_metadata_files(local_model_path).await
    }

    /// Re-write all the local disk paths as a URL. Do this before publishing the MDC.
    /// The opposite of `move_to_url` is `update_dir`.
    pub fn move_to_url(&mut self, base_url: &str) -> anyhow::Result<()> {
        macro_rules! change {
            ($field:expr, $enum_variant:path) => {
                if let Some($enum_variant(src_file)) = $field.as_mut()
                    && let Some(filename) = src_file
                        .path()
                        .and_then(|p| p.file_name())
                        .and_then(|f| f.to_str())
                        .map(|f| f.to_string())
                {
                    let hf_url = url::Url::parse(base_url)
                        .and_then(|u| u.join(filename.as_ref()))
                        .context(filename)?;
                    src_file.move_to_url(hf_url);
                }
            };
        }

        // config.json
        change!(self.model_info, ModelInfoType::HfConfigJson);

        // generation_config.json
        change!(self.gen_config, GenerationConfig::HfGenerationConfigJson);

        // tokenizer_config.json
        change!(
            self.prompt_formatter,
            PromptFormatterArtifact::HfTokenizerConfigJson
        );

        if let Some(TokenizerKind::TekkenJson(tekken)) = &self.tokenizer
            && let Some(parent) = tekken.path().and_then(Path::parent)
        {
            let retained = parent.join("tokenizer.json");
            for file in &mut self.extra_files {
                if file.size() == Some(0) && file.path() == Some(retained.as_path()) {
                    file.move_to_url(url::Url::parse(base_url)?.join("tokenizer.json")?);
                }
            }
        }

        // tokenizer.json, tiktoken.model or tekken.json
        change!(self.tokenizer, TokenizerKind::HfTokenizerJson);
        change!(self.tokenizer, TokenizerKind::TikTokenModel);
        change!(self.tokenizer, TokenizerKind::TekkenJson);
        if let Some(TokenizerKind::TekkenJsonWithHfFallback { tekken, hf }) =
            self.tokenizer.as_mut()
        {
            for file in [tekken, hf] {
                if let Some(filename) = file
                    .path()
                    .and_then(Path::file_name)
                    .and_then(|name| name.to_str())
                {
                    let url = url::Url::parse(base_url)?.join(filename)?;
                    for extra in &mut self.extra_files {
                        if extra.path() == file.path()
                            && extra.checksum() == file.checksum()
                            && extra.size().is_none_or(|size| Some(size) == file.size())
                        {
                            extra.move_to_url(url.clone());
                        }
                    }
                    file.move_to_url(url);
                }
            }
        }

        // We only "move" the chat template if it came form the repo. If we have a custom template
        // file we cannot download that from HF.
        if let Some(
            PromptFormatterArtifact::HfChatTemplateJinja {
                file: src_file,
                is_custom,
            }
            | PromptFormatterArtifact::HfChatTemplateJson {
                file: src_file,
                is_custom,
            },
        ) = self.chat_template_file.as_mut()
        {
            if *is_custom {
                tracing::info!(
                    "Detected custom chat template. Ensure file exists in the same location on all hosts."
                );
            } else if let Some(filename) = src_file
                .path()
                .and_then(|p| p.file_name())
                .and_then(|f| f.to_str())
                .map(|f| f.to_string())
            {
                let hf_url = url::Url::parse(base_url)
                    .and_then(|u| u.join(filename.as_ref()))
                    .context(filename)?;
                src_file.move_to_url(hf_url);
            }
        }
        Ok(())
    }

    /// Creates a ModelDeploymentCard from a local directory path.
    ///
    /// Currently HuggingFace format is supported and following files are expected:
    /// - config.json: Model configuration in HuggingFace format
    /// - tokenizer.json: Tokenizer configuration in HuggingFace format
    /// - tokenizer_config.json: Optional prompt formatter configuration
    ///
    /// # Arguments
    /// * `local_root_dir` - Path to the local model directory
    ///
    /// # Errors
    /// Returns an error if:
    /// - The path doesn't exist or isn't a directory
    /// - The path contains invalid Unicode characters
    /// - Required model files are missing or invalid
    fn from_local_path(
        local_path: impl AsRef<Path>,
        custom_template_path: Option<&Path>,
    ) -> anyhow::Result<Self> {
        check_valid_local_repo_path(&local_path)?;
        Self::from_repo_checkout(&local_path, custom_template_path)
    }

    fn from_repo_checkout(
        local_path: impl AsRef<Path>,
        custom_template_path: Option<&Path>,
    ) -> anyhow::Result<Self> {
        let local_path = local_path.as_ref();

        // Prefer the model config's architectural context length. Some
        // multimodal HF configs, including MiniMax-M3-VL, store the language
        // model config under `text_config`; tokenizer `model_max_length` can
        // be a much larger sentinel/default and must be a last resort.
        let architectural_max_context_length =
            architectural_max_context_length_from_repo(local_path)?;

        let native_only = is_exclusively_mistral_model(local_path);
        anyhow::ensure!(
            !native_only || custom_template_path.is_none(),
            "Custom chat templates require a Hugging Face config.json and tokenizer; \
             this Mistral checkpoint uses the native Tekken formatter"
        );
        let native_tokenizer =
            if local_path.join("params.json").exists() && custom_template_path.is_none() {
                TokenizerKind::tekken_from_disk(local_path)?
            } else {
                None
            };
        let mut extra_files = Vec::new();
        let hf_path = local_path.join("tokenizer.json");
        let empty_tiktoken = || {
            matches!(hf_path.try_exists(), Ok(false))
                && crate::hub::readable_file_len(&local_path.join("tiktoken.model"))
                    .is_ok_and(|size| size == Some(0))
        };
        let capture_hf = || CheckedFile::from_disk(&hf_path).map(TokenizerKind::HfTokenizerJson);
        let hf_tokenizer = if native_only {
            None
        } else if native_tokenizer.is_some() && hf_path.is_file() {
            Some(capture_hf()?)
        } else if native_tokenizer.is_some() && empty_tiktoken() {
            // The fixed-name placeholder takes precedence over optional named files.
            None
        } else {
            match TokenizerKind::from_disk(local_path) {
                Err(error) if native_tokenizer.is_some() => {
                    match crate::hub::empty_hf_tokenizer_name(&error) {
                        Some(name) if name == "tokenizer.json" => Some(capture_hf()?),
                        Some(_) => None,
                        #[cfg(unix)]
                        None if error.is::<crate::hub::FixedTokenizerLoop>() => None,
                        None => return Err(error),
                    }
                }
                #[cfg(unix)]
                Err(error)
                    if error.is::<crate::hub::FixedTokenizerLoop>()
                        && (crate::hub::native_vocabulary_present(local_path)
                            || crate::hub::native_sentencepiece_present(local_path, None)?) =>
                {
                    None
                }
                // Keep a delegated placeholder when only a lower-priority file is unreadable.
                Err(error)
                    if crate::hub::permission_denied(&error)
                        && std::fs::read_dir(local_path).is_ok()
                        && (crate::hub::native_vocabulary_present(local_path)
                            || crate::hub::native_sentencepiece_present(local_path, None)
                                .unwrap_or(false)
                            || (custom_template_path.is_none()
                                && crate::hub::native_tekken_present(local_path, None)
                                    .unwrap_or(false))) =>
                {
                    if crate::hub::readable_file_len(&hf_path).is_ok_and(|len| len == Some(0)) {
                        Some(capture_hf()?)
                    } else if empty_tiktoken() {
                        Some(TokenizerKind::TikTokenModel(CheckedFile::from_disk(
                            local_path.join("tiktoken.model"),
                        )?))
                    } else {
                        return Err(error);
                    }
                }
                Err(error)
                    if crate::hub::empty_hf_tokenizer_name(&error).is_some()
                        && (crate::hub::native_vocabulary_present(local_path)
                            || crate::hub::native_sentencepiece_present(local_path, None)?
                            || (custom_template_path.is_none()
                                && crate::hub::native_tekken_present(local_path, None)?)) =>
                {
                    // A placeholder retained on the wire still needs a UTF-8 basename.
                    let Some(name) = crate::hub::empty_hf_tokenizer_name(&error)
                        .and_then(std::ffi::OsStr::to_str)
                    else {
                        return Err(error);
                    };
                    let file = CheckedFile::from_disk(local_path.join(name))?;
                    Some(match name {
                        "tokenizer.json" => TokenizerKind::HfTokenizerJson(file),
                        _ => TokenizerKind::TikTokenModel(file),
                    })
                }
                result => result?,
            }
        };
        let tokenizer = match (native_tokenizer, hf_tokenizer) {
            // Decide from the captured bytes, keeping the legacy checksum for a placeholder.
            (Some(native), Some(TokenizerKind::HfTokenizerJson(hf))) if hf.size() == Some(0) => {
                extra_files.push(hf);
                Some(native)
            }
            (Some(TokenizerKind::TekkenJson(tekken)), Some(TokenizerKind::HfTokenizerJson(hf))) => {
                Some(TokenizerKind::TekkenJsonWithHfFallback { tekken, hf })
            }
            (Some(native), _) => Some(native),
            (None, hf) => hf,
        };
        // Keep HF metadata on dual-format cards for the Python chat processors.
        let model_info = if native_only {
            None
        } else {
            Some(ModelInfoType::from_disk(local_path)?)
        };
        let gen_config = GenerationConfig::from_disk(local_path).ok();
        let prompt_formatter = if native_only {
            None
        } else {
            PromptFormatterArtifact::from_disk(local_path)?
        };
        let chat_template_file = if let Some(template_path) = custom_template_path {
            std::fs::read_to_string(template_path).with_context(|| {
                format!(
                    "Failed to read custom template file: {}",
                    template_path.display()
                )
            })?;
            Some(PromptFormatterArtifact::HfChatTemplateJinja {
                is_custom: true,
                file: CheckedFile::from_disk(template_path)?,
            })
        } else if native_only {
            None
        } else {
            PromptFormatterArtifact::chat_template_from_disk(local_path)?
        };

        // This gets replaced when we `set_name`
        let display_name = local_path.display().to_string();
        // The tokenizer slot's checksum covers only `tekken.json`; listing the HF
        // fallback here puts it into the card checksum too.
        if let Some(TokenizerKind::TekkenJsonWithHfFallback { hf, .. }) = &tokenizer {
            extra_files.push(hf.clone());
        }

        Ok(Self {
            slug: Slug::from_string(&display_name),
            display_name,
            source_path: None,
            model_info,
            tokenizer,
            gen_config,
            prompt_formatter,
            chat_template_file,
            prompt_context: None, // TODO - auto-detect prompt context
            architectural_max_context_length,
            kv_cache_block_size: 0, // set later
            migration_limit: 0,
            model_type: Default::default(),  // set later
            model_input: Default::default(), // set later
            worker_type: Default::default(), // set later
            needs: Default::default(),       // set later
            lora: None,
            aliases: Vec::new(),
            user_data: None,
            runtime_config: ModelRuntimeConfig::default(),
            tensor_model_config: None,
            media_decoder: None,
            media_fetcher: None,
            router_config: None,
            indexer_identity: None,
            extra_files,
            checksum: OnceLock::new(),
            tokenizer_id_bound: OnceLock::new(),
        })
    }
}

impl PartialEq for ModelDeploymentCard {
    fn eq(&self, other: &ModelDeploymentCard) -> bool {
        self.mdcsum() == other.mdcsum()
    }
}

/// Model-card registration is create-only. The discovery taint API owns the
/// narrow exception for updating runtime_config.taints on an existing record.
impl kv::Versioned for ModelDeploymentCard {
    fn revision(&self) -> u64 {
        0
    }

    fn set_revision(&mut self, _revision: u64) {}
}

impl fmt::Display for ModelDeploymentCard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.slug())
    }
}
pub trait ModelInfo: Send + Sync {
    /// Model type
    fn model_type(&self) -> String;

    /// Token ID for the beginning of sequence (optional - not all models have it)
    fn bos_token_id(&self) -> Option<TokenIdType>;

    /// Token ID for the end of sequence
    fn eos_token_ids(&self) -> Vec<TokenIdType>;

    /// Maximum position embeddings / max sequence length
    /// TODO: This is only used in a single test, no other code. Remove?
    fn max_position_embeddings(&self) -> Option<usize>;

    /// Vocabulary size
    /// TODO: This is only used in a single test, no other code. Remove?
    fn vocab_size(&self) -> Option<usize>;
}

impl ModelInfoType {
    pub fn get_model_info(&self) -> Result<Arc<dyn ModelInfo>> {
        match self {
            Self::HfConfigJson(checked_file) => {
                let Some(path) = checked_file.path() else {
                    anyhow::bail!("model info is not a local path: {checked_file:?}");
                };
                Ok(HFConfig::from_json_file(path)?)
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct HFConfig {
    /// denotes the mixin to the flattened data model which can be present
    /// in the config.json file
    architectures: Vec<String>,

    /// general model type
    model_type: String,

    text_config: Option<HFTextConfig>,

    // Sometimes it's inside HFTextConfig, sometimes it's here
    eos_token_id: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct HFTextConfig {
    // Optional - not all models have a bos_token_id
    bos_token_id: Option<TokenIdType>,

    eos_token_id: Option<serde_json::Value>,

    #[serde(default)]
    final_eos_token_ids: Vec<TokenIdType>,

    /// max sequence length
    max_position_embeddings: Option<usize>,

    /// number of layers in the model
    /// Optional because some multimodal models (e.g., LLaVA) don't include this in text_config
    num_hidden_layers: Option<usize>,

    /// number of attention heads in the model
    num_attention_heads: Option<usize>,

    /// Vocabulary size
    vocab_size: Option<usize>,
}

impl HFConfig {
    fn from_json_file<P: AsRef<Path>>(file: P) -> Result<Arc<dyn ModelInfo>> {
        let file_path = file.as_ref();
        let contents = std::fs::read_to_string(file_path)?;
        let mut config: Self = json_five::from_str(&contents)
            .inspect_err(|err| {
                tracing::error!(path=%file_path.display(), %err, "Failed to parse config.json as JSON5");
            })?;
        if config.text_config.is_none() {
            let text_config: HFTextConfig = json_five::from_str(&contents)
                .inspect_err(|err| {
                    tracing::error!(path=%file_path.display(), %err, "Failed to parse text config from config.json as JSON5");
                })?;
            config.text_config = Some(text_config);
        }

        let Some(text_config) = config.text_config.as_mut() else {
            anyhow::bail!(
                "Missing text config fields (model_type, eos_token_ids, etc) in config.json"
            );
        };

        let model_dir = file_path.parent().unwrap_or_else(|| Path::new(""));
        let gencfg_path = model_dir.join("generation_config.json");

        // bos and eos resolve through the same chain, highest priority first:
        //   generation_config.json -> config.json -> tokenizer_config.json
        //   -> special_tokens_map.json
        // generation_config wins over config.json (HF convention); the tokenizer
        // rungs rescue models that ship the token only there, not in config.
        text_config.bos_token_id =
            dynamo_tokenizers::file_json_field::<TokenIdType>(&gencfg_path, "bos_token_id")
                .ok()
                .or(text_config.bos_token_id)
                .or_else(|| resolve_token_id_from_tokenizer_files(model_dir, "bos_token"));

        // Same chain as bos above, but eos may be a single id or a list.
        // TODO: refactor when we switch to per-architecture tokenization.
        let mut final_eos_token_ids: Vec<TokenIdType> = {
                dynamo_tokenizers::file_json_field::<serde_json::Value>(&gencfg_path, "eos_token_id")
                .inspect_err(
                    |err| tracing::debug!(%err, "eos_token_id not found in generation_config.json, will fall back"),
                )
                .ok().and_then(|v| {
                    if v.is_number() {
                        v.as_number()
                            .and_then(|n| n.as_u64())
                            .map(|n| vec![n as TokenIdType])
                    } else if v.is_array() {
                        let arr = v.as_array().unwrap();
                        Some(
                            arr.iter()
                                .filter_map(|inner_v| {
                                    inner_v
                                        .as_number()
                                        .and_then(|n| n.as_u64())
                                        .map(|n| n as TokenIdType)
                                })
                                .collect(),
                        )
                    } else {
                        None
                    }
                })
            }.or_else(|| {
                config
                .eos_token_id
                .as_ref()
                .or(text_config.eos_token_id.as_ref())
                .and_then(|v| {
                    if v.is_number() {
                        v.as_number()
                            .and_then(|n| n.as_u64())
                            .map(|n| vec![n as TokenIdType])
                    } else {
                        serde_json::from_value(v.clone())
                            .map(Some)
                            .unwrap_or_else(|err| {
                                tracing::error!(
                                    ?v,
                                    path = %file_path.display(),
                                    "eos_token_id is not a number or an array, cannot deserialize: {err}",
                                );
                                None
                            })
                    }
                })
            })
            .or_else(|| {
                resolve_token_id_from_tokenizer_files(model_dir, "eos_token").map(|id| vec![id])
            })
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "missing eos_token_id in generation_config.json, config.json, \
                     tokenizer_config.json, and special_tokens_map.json — cannot load"
                )
            })?;

        // Some models (e.g. Qwen3.5) set eos in config.json but emit a different
        // token (<|im_end|>) at generation end; both must count as stop tokens.
        // Add the tokenizer's eos when it differs. Idempotent if already present.
        if let Ok(tokenizer_eos_id) = resolve_token_id_from_tokenizer_config(
            &model_dir.join("tokenizer_config.json"),
            "eos_token",
        ) && !final_eos_token_ids.contains(&tokenizer_eos_id)
        {
            final_eos_token_ids.push(tokenizer_eos_id);
        }

        text_config.final_eos_token_ids = final_eos_token_ids;

        Ok(Arc::new(config))
    }
}

/// Rungs 3-4 of the chain in `HFConfig::from_json_file`: resolve a token id
/// from the tokenizer artifacts, trying `tokenizer_config.json` then
/// `special_tokens_map.json`. `token_key` is the HF field, e.g. `"eos_token"`.
fn resolve_token_id_from_tokenizer_files(model_dir: &Path, token_key: &str) -> Option<TokenIdType> {
    if let Ok(id) =
        resolve_token_id_from_tokenizer_config(&model_dir.join("tokenizer_config.json"), token_key)
    {
        return Some(id);
    }
    resolve_token_id_from_special_tokens_map(model_dir, token_key).ok()
}

/// Read `<token_key>` from `tokenizer_config.json` (a string or
/// `{"content": ...}` object) and resolve its id via `added_tokens_decoder`,
/// falling back to `tokenizer.json:added_tokens`. Some models (e.g.
/// jina-embeddings-v5-omni) ship the token only as a bare string with no
/// `added_tokens_decoder`, keeping the id mapping solely in `tokenizer.json`.
fn resolve_token_id_from_tokenizer_config(
    path: &Path,
    token_key: &str,
) -> anyhow::Result<TokenIdType> {
    let config = read_json(path)
        .with_context(|| format!("Failed to read or parse tokenizer_config.json: {:?}", path))?;
    let token_str = extract_token_string(config.get(token_key), token_key)?;
    if let Some(added_tokens) = config
        .get("added_tokens_decoder")
        .and_then(|v| v.as_object())
        && let Ok(id) = lookup_id_in_added_tokens_decoder(added_tokens, &token_str)
    {
        return Ok(id);
    }
    let model_dir = path.parent().unwrap_or_else(|| Path::new(""));
    lookup_id_in_tokenizer_json(model_dir, &token_str).ok_or_else(|| {
        anyhow::anyhow!(
            "{token_key} '{token_str}' from tokenizer_config.json not found in \
             added_tokens_decoder or tokenizer.json added_tokens"
        )
    })
}

/// Read and JSON-parse a file, returning `None` if it is missing or invalid.
fn read_json(path: &Path) -> Option<serde_json::Value> {
    serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()
}

/// Look up `token_str`'s id in `tokenizer_config.json`'s `added_tokens_decoder`.
fn lookup_id_in_tokenizer_config(model_dir: &Path, token_str: &str) -> Option<TokenIdType> {
    let cfg = read_json(&model_dir.join("tokenizer_config.json"))?;
    let added = cfg.get("added_tokens_decoder")?.as_object()?;
    lookup_id_in_added_tokens_decoder(added, token_str).ok()
}

/// Look up `token_str`'s id in `tokenizer.json`'s `added_tokens` array.
fn lookup_id_in_tokenizer_json(model_dir: &Path, token_str: &str) -> Option<TokenIdType> {
    let tok = read_json(&model_dir.join("tokenizer.json"))?;
    tok.get("added_tokens")?
        .as_array()?
        .iter()
        .filter(|e| e.get("content").and_then(|v| v.as_str()) == Some(token_str))
        .find_map(|e| e.get("id").and_then(|v| v.as_u64()))
        .map(|id| id as TokenIdType)
}

/// `special_tokens_map.json` carries only the token string, so resolve its id
/// via `tokenizer_config.json` then `tokenizer.json`.
fn resolve_token_id_from_special_tokens_map(
    model_dir: &Path,
    token_key: &str,
) -> anyhow::Result<TokenIdType> {
    let stm = read_json(&model_dir.join("special_tokens_map.json"))
        .context("Failed to read or parse special_tokens_map.json")?;
    let token_str = extract_token_string(stm.get(token_key), token_key)?;

    lookup_id_in_tokenizer_config(model_dir, &token_str)
        .or_else(|| lookup_id_in_tokenizer_json(model_dir, &token_str))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "{token_key} '{token_str}' from special_tokens_map.json not found in \
                 tokenizer_config.json added_tokens_decoder or tokenizer.json added_tokens"
            )
        })
}

/// Pull a token string out of a JSON field that may be `"<str>"` or
/// `{"content": "<str>", ...}` (the older HF format used in both
/// `tokenizer_config.json` and `special_tokens_map.json`).
fn extract_token_string(
    field: Option<&serde_json::Value>,
    token_key: &str,
) -> anyhow::Result<String> {
    match field {
        Some(serde_json::Value::String(s)) => Ok(s.clone()),
        Some(serde_json::Value::Object(obj)) => obj
            .get("content")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .ok_or_else(|| anyhow::anyhow!("{} is an object without 'content' field", token_key)),
        _ => anyhow::bail!("{} not found or not a string", token_key),
    }
}

fn lookup_id_in_added_tokens_decoder(
    added_tokens: &serde_json::Map<String, serde_json::Value>,
    token_str: &str,
) -> anyhow::Result<TokenIdType> {
    for (id_str, token_info) in added_tokens {
        let content = token_info
            .get("content")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if content == token_str {
            let token_id: TokenIdType = id_str.parse().with_context(|| {
                format!(
                    "Failed to parse token ID '{}' from added_tokens_decoder",
                    id_str
                )
            })?;
            return Ok(token_id);
        }
    }
    anyhow::bail!("token '{}' not found in added_tokens_decoder", token_str)
}

impl ModelInfo for HFConfig {
    fn model_type(&self) -> String {
        self.model_type.clone()
    }

    fn bos_token_id(&self) -> Option<TokenIdType> {
        self.text_config.as_ref().and_then(|tc| tc.bos_token_id)
    }

    fn eos_token_ids(&self) -> Vec<TokenIdType> {
        self.text_config
            .as_ref()
            .unwrap()
            .final_eos_token_ids
            .clone()
    }

    fn max_position_embeddings(&self) -> Option<usize> {
        self.text_config.as_ref().unwrap().max_position_embeddings
    }

    fn vocab_size(&self) -> Option<usize> {
        self.text_config.as_ref().unwrap().vocab_size
    }
}

impl ModelInfoType {
    pub fn from_disk(directory: &Path) -> Result<Self> {
        let f = CheckedFile::from_disk(directory.join("config.json")).with_context(|| {
            format!(
                "unable to extract config.json from directory {}",
                directory.display()
            )
        })?;
        Ok(Self::HfConfigJson(f))
    }
}

impl GenerationConfig {
    pub fn from_disk(directory: &Path) -> Result<Self> {
        let f = CheckedFile::from_disk(directory.join("generation_config.json")).with_context(
            || {
                format!(
                    "unable to extract generation_config from directory {}",
                    directory.display()
                )
            },
        )?;
        Ok(Self::HfGenerationConfigJson(f))
    }
}

impl PromptFormatterArtifact {
    pub fn from_disk(directory: &Path) -> Result<Option<Self>> {
        // we should only error if we expect a prompt formatter and it's not found
        // right now, we don't know when to expect it, so we just return Ok(Some/None)
        match CheckedFile::from_disk(directory.join("tokenizer_config.json")) {
            Ok(f) => Ok(Some(Self::HfTokenizerConfigJson(f))),
            Err(_) => Ok(None),
        }
    }

    pub fn chat_template_from_disk(directory: &Path) -> Result<Option<Self>> {
        use dynamo_renderer::model::ChatTemplateFile;

        let Some(source) = ChatTemplateFile::discover(directory) else {
            return Ok(None);
        };
        let (path, is_jinja) = match source {
            ChatTemplateFile::Jinja(path) => (path, true),
            ChatTemplateFile::Json(path) => (path, false),
        };
        let file = CheckedFile::from_disk(&path)
            .with_context(|| format!("Failed to load {}", path.display()))?;
        Ok(Some(if is_jinja {
            Self::HfChatTemplateJinja {
                file,
                is_custom: false,
            }
        } else {
            Self::HfChatTemplateJson {
                file,
                is_custom: false,
            }
        }))
    }
}

impl TokenizerKind {
    /// Discover a Mistral `tekken.json` the Rust frontend can serve (v13/v15).
    /// Other versions keep the Python chat processors as their only path.
    pub fn tekken_from_disk(directory: &Path) -> Result<Option<Self>> {
        let path = directory.join("tekken.json");
        if !path.exists() {
            return Ok(None);
        }
        // Anything the Rust frontend cannot serve keeps the card loadable for
        // the Python chat processors, as before tekken support existed.
        let metadata = match TekkenMetadata::from_file(&path) {
            Ok(metadata) => metadata,
            Err(error) => {
                tracing::info!(path = %path.display(), %error, "tekken.json not usable by the Rust frontend");
                return Ok(None);
            }
        };
        if !metadata.supports_rust_renderer() {
            let version = metadata.version();
            tracing::info!(
                path = %path.display(),
                ?version,
                "Rust frontend renders tekken v13 and v15 only; this model needs a Python chat processor"
            );
            return Ok(None);
        }
        Ok(Some(Self::TekkenJson(CheckedFile::from_disk(path)?)))
    }

    /// Try to discover a tokenizer in the given directory.
    ///
    /// Returns `Ok(Some(..))` when a supported tokenizer is found,
    /// `Ok(None)` when no tokenizer files are present (e.g. models that
    /// ship only `vocab.json` + `merges.txt`), and `Err` for ambiguous
    /// layouts or filesystem failures that should be treated as hard errors.
    pub fn from_disk(directory: &Path) -> Result<Option<Self>> {
        if let Some(path) = crate::hub::hf_tokenizer_file(directory, true)? {
            let is_hf = path
                .file_name()
                .is_some_and(|name| name == "tokenizer.json");
            let file = CheckedFile::from_disk(path)?;
            return Ok(Some(if is_hf {
                Self::HfTokenizerJson(file)
            } else {
                Self::TikTokenModel(file)
            }));
        }

        tracing::warn!(
            "No supported tokenizer found in {} \
             (expected tokenizer.json or a tiktoken file). \
             Features that depend on the Rust tokenizer will not be available.",
            directory.display()
        );
        Ok(None)
    }
}

/// Checks if the provided path is a valid local repository path.
///
/// # Arguments
/// * `path` - Path to validate
///
/// # Errors
/// Returns an error if the path doesn't exist or isn't a directory
fn check_valid_local_repo_path(path: impl AsRef<Path>) -> Result<()> {
    let path = path.as_ref();
    if !path.exists() {
        return Err(anyhow::anyhow!(
            "Model path does not exist: {}",
            path.display()
        ));
    }

    if !path.is_dir() {
        return Err(anyhow::anyhow!(
            "Model path is not a directory: {}",
            path.display()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{CheckedFile, HFConfig, ModelDeploymentCard};
    use std::collections::HashSet;
    use std::path::{Path, PathBuf};

    #[test]
    #[serial_test::serial]
    fn mistral_tokenizer_version_reads_sparse_legacy_metadata_from_source() {
        for version in [3, 7, 11] {
            let dir = tempfile::tempdir().unwrap();
            std::fs::write(dir.path().join("params.json"), "{}").unwrap();
            std::fs::write(
                dir.path().join("tekken.json"),
                serde_json::json!({"config": {"version": format!("v{version}")}}).to_string(),
            )
            .unwrap();
            let card = ModelDeploymentCard::load_from_disk(dir.path(), None).unwrap();
            assert!(card.tokenizer.is_none());
            assert!(card.extra_files.is_empty());
            assert_eq!(card.mistral_tokenizer_version(), Some(version));
        }
    }

    #[test]
    #[serial_test::serial]
    fn mistral_tokenizer_version_prefers_advertised_metadata_without_bad_file_fallback() {
        let source = tempfile::tempdir().unwrap();
        std::fs::write(
            source.path().join("tekken.json"),
            r#"{"config":{"version":"v3"}}"#,
        )
        .unwrap();
        let advertised = tempfile::tempdir().unwrap();
        let path = advertised.path().join("tekken.json");
        let mut card = ModelDeploymentCard::with_name_only("mistral-advertised-version");
        card.set_source_path(source.path().to_path_buf());
        for (contents, expected) in [
            (r#"{"config":{"version":"v11"}}"#, Some(11)),
            ("not-json", None),
            (r#"{"config":{"version":"unknown"}}"#, None),
        ] {
            std::fs::write(&path, contents).unwrap();
            card.extra_files = vec![CheckedFile::from_disk(&path).unwrap()];
            assert_eq!(card.mistral_tokenizer_version(), expected, "{contents}");
        }
    }

    #[test]
    #[serial_test::serial]
    fn mistral_tokenizer_version_recognizes_legacy_sentencepiece_filenames() {
        for (filename, expected) in [
            ("tokenizer.model.v3", Some(3)),
            ("tokenizer.mm.model.v7", Some(7)),
            ("tokenizer.model.v11", None),
            ("other-tokenizer.model.v3", None),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join(filename);
            std::fs::write(&path, b"legacy sentencepiece").unwrap();
            let mut source_card = ModelDeploymentCard::with_name_only(filename);
            source_card.set_source_path(dir.path().to_path_buf());
            assert_eq!(
                source_card.mistral_tokenizer_version(),
                expected,
                "{filename}"
            );

            let mut advertised_card = ModelDeploymentCard::with_name_only(filename);
            advertised_card
                .extra_files
                .push(CheckedFile::from_disk(&path).unwrap());
            assert_eq!(
                advertised_card.mistral_tokenizer_version(),
                expected,
                "{filename}"
            );
        }
    }

    /// The `tokenizer` field as v1.7 frontends declare it.
    #[derive(serde::Deserialize)]
    struct ReleasedTokenizerSlot {
        #[allow(dead_code)]
        tokenizer: Option<ReleasedTokenizerKind>,
    }

    #[derive(serde::Deserialize)]
    #[serde(rename_all = "snake_case")]
    #[allow(dead_code)]
    enum ReleasedTokenizerKind {
        HfTokenizerJson(CheckedFile),
        TikTokenModel(CheckedFile),
    }

    #[test]
    fn native_tokenizers_keep_empty_artifact_identity() -> anyhow::Result<()> {
        for (name, native) in [
            ("spm.model", b"native tokenizer".as_slice()),
            ("tokenizer.model.v3", b"native tokenizer".as_slice()),
            ("vocab.json", br#"{"x":0}"#.as_slice()),
            ("vocab.txt", b"[UNK]\nx\n".as_slice()),
        ] {
            for empty_name in ["tokenizer.json", "tiktoken.model", "custom.tiktoken"] {
                let dir = tempfile::tempdir()?;
                std::fs::write(dir.path().join("config.json"), b"{}")?;
                let hf = dir.path().join(empty_name);
                std::fs::write(&hf, [])?;
                #[cfg(unix)]
                std::os::unix::fs::symlink("tokenizer.model", dir.path().join("tokenizer.model"))?;
                let empty = CheckedFile::from_disk(&hf)?;
                assert!(ModelDeploymentCard::load_from_disk(dir.path(), None).is_err());
                std::fs::write(dir.path().join(name), native)?;
                if name == "vocab.json" {
                    std::fs::write(dir.path().join("merges.txt"), b"#version: 0.2\n")?;
                }
                let card = ModelDeploymentCard::load_from_disk(dir.path(), None)?;
                let wire = serde_json::to_value(&card)?;
                let mut legacy =
                    ModelDeploymentCard::with_name_only(&dir.path().display().to_string());
                legacy.model_info = Some(super::ModelInfoType::from_disk(dir.path())?);
                legacy.tokenizer = Some(if empty_name == "tokenizer.json" {
                    super::TokenizerKind::HfTokenizerJson(empty)
                } else {
                    super::TokenizerKind::TikTokenModel(empty)
                });
                assert_eq!(wire["tokenizer"], serde_json::to_value(&legacy.tokenizer)?);
                let released: ReleasedTokenizerSlot = serde_json::from_value(wire.clone())?;
                assert!(matches!(
                    released.tokenizer,
                    Some(
                        ReleasedTokenizerKind::HfTokenizerJson(_)
                            | ReleasedTokenizerKind::TikTokenModel(_)
                    )
                ));
                let read: ModelDeploymentCard = serde_json::from_value(wire)?;
                assert_eq!(read.mdcsum(), legacy.mdcsum());
                #[cfg(unix)]
                if empty_name != "custom.tiktoken" {
                    std::fs::remove_file(&hf)?;
                    std::os::unix::fs::symlink(empty_name, &hf)?;
                    assert!(
                        ModelDeploymentCard::load_from_disk(dir.path(), None)?
                            .tokenizer
                            .is_none()
                    );
                }
                std::fs::remove_file(dir.path().join(name))?;
                assert!(ModelDeploymentCard::load_from_disk(dir.path(), None).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn other_tokenizers_keep_their_wire_form() {
        let card = ModelDeploymentCard::load_from_disk(
            "../frontend/llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
            None,
        )
        .unwrap();
        let wire = serde_json::to_value(&card).unwrap();
        assert!(wire["tokenizer"]["hf_tokenizer_json"].is_object());
        let released: ReleasedTokenizerSlot = serde_json::from_value(wire.clone()).unwrap();
        assert!(matches!(
            released.tokenizer,
            Some(ReleasedTokenizerKind::HfTokenizerJson(_))
        ));
        let read: ModelDeploymentCard = serde_json::from_value(wire).unwrap();
        assert_eq!(read.mdcsum(), card.mdcsum());
    }

    #[test]
    fn tokenizer_cache_token_observer_records_per_model_totals() {
        let model_a = "token-observer-test-model-a";
        let model_b = "token-observer-test-model-b";
        let cached_a = dynamo_runtime::metrics::frontend_perf::TOKENIZER_CACHE_CACHED_TOKENS_TOTAL
            .with_label_values(&[model_a]);
        let uncached_a =
            dynamo_runtime::metrics::frontend_perf::TOKENIZER_CACHE_UNCACHED_TOKENS_TOTAL
                .with_label_values(&[model_a]);
        let cached_b = dynamo_runtime::metrics::frontend_perf::TOKENIZER_CACHE_CACHED_TOKENS_TOTAL
            .with_label_values(&[model_b]);
        let uncached_b =
            dynamo_runtime::metrics::frontend_perf::TOKENIZER_CACHE_UNCACHED_TOKENS_TOTAL
                .with_label_values(&[model_b]);

        let before_a = (cached_a.get(), uncached_a.get());
        let before_b = (cached_b.get(), uncached_b.get());

        super::tokenizer_cache_token_observer(model_a)(dynamo_tokenizers::CacheTokenUsage {
            cached_tokens: 7,
            uncached_tokens: 5,
        });

        assert_eq!(
            (cached_a.get(), uncached_a.get()),
            (before_a.0 + 7, before_a.1 + 5)
        );
        assert_eq!((cached_b.get(), uncached_b.get()), before_b);

        super::tokenizer_cache_token_observer(model_b)(dynamo_tokenizers::CacheTokenUsage {
            cached_tokens: 3,
            uncached_tokens: 11,
        });

        assert_eq!(
            (cached_a.get(), uncached_a.get()),
            (before_a.0 + 7, before_a.1 + 5)
        );
        assert_eq!(
            (cached_b.get(), uncached_b.get()),
            (before_b.0 + 3, before_b.1 + 11)
        );
    }

    #[test]
    fn tokenizer_cache_is_enabled_by_default_and_disabled_only_by_zero() {
        assert!(super::tokenizer_cache_enabled(None));
        assert!(super::tokenizer_cache_enabled(Some("1")));
        assert!(!super::tokenizer_cache_enabled(Some("0")));
        assert!(super::tokenizer_cache_enabled(Some("true")));
    }

    #[test]
    fn tokenizer_cache_budget_scales_with_memory_limit() {
        const MIB: usize = 1024 * 1024;
        const GIB: u64 = 1024 * 1024 * 1024;
        for (limit, expected) in [
            (Some(4 * GIB), (256 * MIB, "cgroup_limit")),
            (Some(u64::MAX), (8192 * MIB, "cgroup_limit")),
            (None, (64 * MIB, "fallback")),
        ] {
            assert_eq!(
                super::tokenizer_cache_budget(None, || limit),
                expected,
                "limit={limit:?}"
            );
        }
    }

    #[test]
    fn tokenizer_cache_budget_overrides_bypass_memory_detection() {
        const FALLBACK: usize = super::FALLBACK_TOKENIZER_CACHE_BYTES;
        for (value, expected) in [
            ("0", (0, "DYN_TOKENIZER_CACHE_BYTES")),
            (" 1024\n", (1024, "DYN_TOKENIZER_CACHE_BYTES")),
            ("512MiB", (FALLBACK, "fallback")),
            ("", (FALLBACK, "fallback")),
        ] {
            assert_eq!(
                super::tokenizer_cache_budget(Some(value), || panic!("unexpected detection")),
                expected,
                "value={value:?}"
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn tokenizer_cache_finite_memory_limit_ignores_host_memory_total() {
        const GIB: u64 = 1024 * 1024 * 1024;
        for (limit, mem_total, expected) in [
            (89 * GIB, 100 * GIB, Some(89 * GIB)),
            (90 * GIB, 100 * GIB, None),
            (100 * GIB, 100 * GIB, None),
        ] {
            assert_eq!(
                super::finite_memory_limit(limit, mem_total),
                expected,
                "limit={limit}, mem_total={mem_total}"
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn tokenizer_cache_memory_limit_preserves_nofile_soft_limit() {
        const CHILD: &str = "DYNAMO_TOKENIZER_CACHE_NOFILE_TEST_CHILD";
        if std::env::var_os(CHILD).is_none() {
            // sysinfo changes RLIMIT_NOFILE only on its first process refresh, so detect
            // in a fresh process.
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "model_card::tests::tokenizer_cache_memory_limit_preserves_nofile_soft_limit",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "{stdout}\n{}",
                String::from_utf8_lossy(&output.stderr),
            );
            return;
        }

        // Stays below the hard limit even when a container sets it to 1024.
        const SOFT: libc::rlim_t = 64;
        let mut nofile = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: getrlimit only writes the current limits into the provided struct.
        assert_eq!(
            unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut nofile) },
            0
        );
        assert!(nofile.rlim_max > SOFT);
        nofile.rlim_cur = SOFT;
        // SAFETY: lowering the soft limit below the hard limit needs no privileges.
        assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &nofile) }, 0);

        super::tokenizer_cache_memory_limit();

        // SAFETY: getrlimit only writes the current limits into the provided struct.
        assert_eq!(
            unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut nofile) },
            0
        );
        assert_eq!(nofile.rlim_cur, SOFT);
    }

    #[test]
    pub fn test_config_json_llama3() -> anyhow::Result<()> {
        let config_file = Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../frontend/llm/tests/data/sample-models/mock-llama-3.1-8b-instruct/config.json",
        );
        let config = HFConfig::from_json_file(&config_file)?;
        assert_eq!(config.bos_token_id(), Some(128000));
        // eos_token_ids can be in any order as long as the set is correct
        let eos_token_id_set: HashSet<_> = config.eos_token_ids().iter().cloned().collect();
        assert_eq!(eos_token_id_set, vec![128001, 128009].into_iter().collect());
        Ok(())
    }

    #[test]
    pub fn test_config_json_llama4() -> anyhow::Result<()> {
        let config_file = Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../frontend/llm/tests/data/sample-models/Llama-4-Scout-17B-16E-Instruct/config.json",
        );
        let config = HFConfig::from_json_file(&config_file)?;
        assert_eq!(config.bos_token_id(), Some(200000));
        Ok(())
    }

    /// The Python JSON parser accepts `Infinity` as a numeric value. This is explicitly against the
    /// JSON spec, but inevitably people rely on it, so we have to allow it.
    /// We treat that file as JSON5 (a lenient superset of JSON) to be able to parse it.
    #[test]
    fn test_invalid_json_but_py_accepts_it() {
        dynamo_runtime::logging::init();
        let path =
            "../frontend/llm/tests/data/sample-models/NVIDIA-Nemotron-Nano-12B-v2-Base/config.json";
        let _ = HFConfig::from_json_file(path).unwrap();
    }

    /// Qwen3.5 models have text_config.eos_token_id = 248044 (<|endoftext|>) but the
    /// tokenizer's eos_token is <|im_end|> (248046). The model actually emits <|im_end|>
    /// to end generation. Verify that both are included in the resolved EOS set.
    #[test]
    fn test_config_json_qwen35_eos_from_tokenizer() -> anyhow::Result<()> {
        let config_file = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../frontend/llm/tests/data/sample-models/mock-qwen3.5-0.8B/config.json");
        let config = HFConfig::from_json_file(&config_file)?;
        let eos_token_id_set: HashSet<_> = config.eos_token_ids().iter().cloned().collect();
        // Must include both: 248044 (<|endoftext|>) from text_config and
        // 248046 (<|im_end|>) from tokenizer_config.json
        assert!(
            eos_token_id_set.contains(&248044),
            "Should contain text_config eos_token_id (248044 <|endoftext|>)"
        );
        assert!(
            eos_token_id_set.contains(&248046),
            "Should contain tokenizer eos_token (248046 <|im_end|>)"
        );
        Ok(())
    }

    /// Rung 3: model ships only `config.json` + `tokenizer_config.json`. No
    /// `generation_config.json`, no eos/bos in `config.json`. Both token ids
    /// must come from `tokenizer_config.json`'s `eos_token`/`bos_token` strings
    /// resolved through `added_tokens_decoder`.
    #[test]
    fn test_config_json_eos_bos_from_tokenizer_config_only() -> anyhow::Result<()> {
        let config_file = Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../frontend/llm/tests/data/sample-models/mock-tokenizer-config-only/config.json",
        );
        let config = HFConfig::from_json_file(&config_file)?;
        assert_eq!(config.bos_token_id(), Some(101));
        let eos: HashSet<_> = config.eos_token_ids().iter().cloned().collect();
        assert!(
            eos.contains(&100),
            "eos should resolve to 100 from tokenizer_config.json"
        );
        Ok(())
    }

    /// Rung 4: model ships only `config.json` + `special_tokens_map.json` +
    /// `tokenizer.json`. The token strings live in `special_tokens_map.json`
    /// and the id mapping in `tokenizer.json:added_tokens`. This is the rung
    /// that rescues models that don't duplicate eos/bos into
    /// `generation_config.json` or `config.json`.
    #[test]
    fn test_config_json_eos_bos_from_special_tokens_map() -> anyhow::Result<()> {
        let config_file = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../frontend/llm/tests/data/sample-models/mock-special-tokens-only/config.json");
        let config = HFConfig::from_json_file(&config_file)?;
        assert_eq!(config.bos_token_id(), Some(201));
        let eos: HashSet<_> = config.eos_token_ids().iter().cloned().collect();
        assert!(
            eos.contains(&200),
            "eos should resolve to 200 from special_tokens_map"
        );
        Ok(())
    }

    /// Rung 3, `tokenizer.json` fallback: `tokenizer_config.json` names the
    /// eos token as a bare string but ships NO `added_tokens_decoder`, so the
    /// string->id mapping lives only in `tokenizer.json:added_tokens`. With
    /// `generation_config.json` and `special_tokens_map.json` both absent, this
    /// is the only path that can recover the id. (bos is null in this model, so
    /// only eos is exercised here.)
    ///
    /// Models in the wild that need this: `jinaai/jina-embeddings-v5-omni-small`
    /// (https://huggingface.co/jinaai/jina-embeddings-v5-omni-small), reported
    /// in https://github.com/ai-dynamo/dynamo/issues/10805: its eos `<|im_end|>`
    /// resolves to 151645 from `tokenizer.json` alone. The fixture mirrors that
    /// layout (ids/strings kept identical to the real model).
    #[test]
    fn test_config_json_eos_bos_from_tokenizer_json_fallback() -> anyhow::Result<()> {
        let config_file = Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../frontend/llm/tests/data/sample-models/mock-tokenizer-json-fallback/config.json",
        );
        let config = HFConfig::from_json_file(&config_file)?;
        let eos: HashSet<_> = config.eos_token_ids().iter().cloned().collect();
        assert!(
            eos.contains(&151645),
            "eos should resolve to 151645 (<|im_end|>) from tokenizer.json"
        );
        Ok(())
    }

    /// All four rungs miss → the error message must name every source so the
    /// operator knows what to add. Guards against the failure mode where
    /// only `generation_config.json` is mentioned.
    #[test]
    fn test_config_json_missing_eos_everywhere_lists_all_sources() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            br#"{"architectures":["FakeForCausalLM"],"model_type":"fake"}"#,
        )
        .unwrap();
        let err = match HFConfig::from_json_file(dir.path().join("config.json")) {
            Ok(_) => panic!("expected error when no eos source is available"),
            Err(e) => e,
        };
        let msg = err.to_string();
        for needle in [
            "generation_config.json",
            "config.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
        ] {
            assert!(
                msg.contains(needle),
                "error must name {needle} as a source it checked; got: {msg}"
            );
        }
    }

    fn test_cf(uri: &str, size: u64) -> super::CheckedFile {
        serde_json::from_value(serde_json::json!({
            "path": uri,
            "checksum": format!("blake3:{}", "0".repeat(64)),
            "size": size,
        }))
        .unwrap()
    }

    async fn assert_resolve_uri_rejects(body: &[u8], declared_size: u64, expected_err: &str) {
        let mut server = mockito::Server::new_async().await;
        let _m = server
            .mock("GET", "/f")
            .with_status(200)
            .with_body(body)
            .create_async()
            .await;
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("f");
        let url = format!("{}/f", server.url());
        let result = super::resolve_uri(
            &reqwest::Client::new(),
            &url,
            &test_cf(&url, declared_size),
            &dest,
            &std::collections::HashMap::new(),
        )
        .await;
        let msg = result.expect_err("expected error").to_string();
        assert!(
            msg.contains(expected_err),
            "want `{expected_err}` in: {msg}"
        );
        assert!(!dest.exists(), "no file should be written");
    }

    #[tokio::test]
    async fn resolve_uri_http_rejects_checksum_mismatch() {
        assert_resolve_uri_rejects(b"hello world", 11, "checksum mismatch").await;
    }

    #[tokio::test]
    async fn resolve_uri_http_rejects_oversize_body() {
        assert_resolve_uri_rejects(b"x".repeat(35).as_slice(), 8, "exceeds cap").await;
    }

    /// Cache hit re-verifies the on-disk blob; mismatch → unlink + refetch.
    #[tokio::test]
    async fn resolve_uri_refetches_on_cache_hit_mismatch() {
        let body: &[u8] = b"valid-bytes-for-blob";
        let dir = tempfile::tempdir().unwrap();
        let valid = dir.path().join("valid");
        std::fs::write(&valid, body).unwrap();
        let cf = super::CheckedFile::from_disk(&valid).unwrap();

        let mut server = mockito::Server::new_async().await;
        let _m = server
            .mock("GET", "/f")
            .with_status(200)
            .with_body(body)
            .create_async()
            .await;
        let url = format!("{}/f", server.url());

        let dest = dir.path().join("blob");
        std::fs::write(&dest, b"corrupt-bytes").unwrap();

        super::resolve_uri(
            &reqwest::Client::new(),
            &url,
            &cf,
            &dest,
            &std::collections::HashMap::new(),
        )
        .await
        .expect("resolve_uri should refetch and succeed");

        let after = std::fs::read(&dest).unwrap();
        assert_eq!(after, body, "blob should have been replaced");
    }

    #[tokio::test]
    async fn resolve_uri_checks_declared_hf_blob_size_without_removing_blob() -> anyhow::Result<()>
    {
        let dir = tempfile::tempdir()?;
        let dest = dir.path().join("blob");
        std::fs::write(&dest, b"cached bytes")?;
        let actual = super::CheckedFile::from_disk(&dest)?;
        let uri = "hf://org/model/generation_config.json";
        let client = reqwest::Client::new();
        for declared in [None, actual.size(), Some(5)] {
            let mut wire = serde_json::to_value(&actual)?;
            if let Some(size) = declared {
                wire["size"] = size.into();
            } else {
                wire.as_object_mut().unwrap().remove("size");
            }
            let expected = serde_json::from_value(wire)?;
            let result =
                super::resolve_uri(&client, uri, &expected, &dest, &Default::default()).await;
            if declared == Some(5) {
                assert!(result.unwrap_err().to_string().contains("size mismatch"));
            } else {
                result?;
            }
            assert_eq!(std::fs::read(&dest)?, b"cached bytes");
        }
        Ok(())
    }

    #[tokio::test]
    async fn resolve_uri_checks_staged_hf_blob_size_before_publishing() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("generation_config.json");
        std::fs::write(&source, b"{}")?;
        let actual = super::CheckedFile::from_disk(&source)?;
        let mut wire = serde_json::to_value(&actual)?;
        wire["size"] = 3.into();
        let expected = serde_json::from_value(wire)?;
        let snapshots =
            std::collections::HashMap::from([("org/model".to_owned(), dir.path().to_owned())]);
        let dest = dir.path().join("blob");
        let error = super::resolve_uri(
            &reqwest::Client::new(),
            "hf://org/model/generation_config.json",
            &expected,
            &dest,
            &snapshots,
        )
        .await
        .unwrap_err();
        assert!(error.to_string().contains("size mismatch"));
        assert!(!dest.exists());
        Ok(())
    }

    /// `parse_hf_uri` round-trip — `hf://repo/filename` parses into
    /// `(repo, filename)` and rejects malformed inputs.
    #[test]
    fn parse_hf_uri_roundtrip() {
        let (repo, filename) = super::parse_hf_uri("hf://Qwen/Qwen3-0.6B/tokenizer.json").unwrap();
        assert_eq!(repo, "Qwen/Qwen3-0.6B");
        assert_eq!(filename, "tokenizer.json");

        assert!(super::parse_hf_uri("hf://just-a-name").is_err());
        assert!(super::parse_hf_uri("https://example.com/x").is_err());
    }

    /// HF-cache-style snapshot of TinyLlama: per-file symlinks into a
    /// sibling `blobs/<hash>` dir. The symlink layout is what triggers
    /// the canonicalize trap `resolve_metadata_files` has to handle.
    fn hf_cache_fixture(workspace: &Path) -> anyhow::Result<PathBuf> {
        use std::hash::{Hash, Hasher};
        let snapshot = workspace.join("snapshots/abc");
        let blobs = workspace.join("blobs");
        std::fs::create_dir_all(&snapshot)?;
        std::fs::create_dir_all(&blobs)?;
        let src = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../frontend/llm/tests/data/sample-models/TinyLlama_v1.1");
        for entry in std::fs::read_dir(&src)? {
            let entry = entry?;
            let name = entry.file_name();
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            name.to_string_lossy().hash(&mut hasher);
            let blob = format!("blob-{:x}", hasher.finish());
            std::fs::copy(entry.path(), blobs.join(&blob))?;
            #[cfg(unix)]
            std::os::unix::fs::symlink(
                Path::new("../..").join("blobs").join(&blob),
                snapshot.join(name),
            )?;
        }
        Ok(snapshot)
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn download_config_pipelines_local_files_through_cache() -> anyhow::Result<()> {
        let workspace = tempfile::tempdir()?;
        let snapshot = hf_cache_fixture(workspace.path())?;
        let home = tempfile::tempdir()?;
        let home_path = home.path().to_path_buf();

        temp_env::async_with_vars([("HOME", Some(home.path()))], async {
            let mut mdc = super::ModelDeploymentCard::load_from_disk(&snapshot, None)?;
            let slug = mdc.slug.clone();
            let mdcsum = mdc.mdcsum().to_string();
            mdc.download_config(None).await?;

            let blobs = std::fs::canonicalize(home_path.join(".cache/dynamo/mdc/blobs"))?;
            let snap = home_path
                .join(".cache/dynamo/mdc/by-slug")
                .join(slug.to_string())
                .join(&mdcsum);

            assert!(snap.join("config.json").exists());
            assert!(snap.join("tokenizer.json").exists());
            assert!(snap.join("generation_config.json").exists());

            // Sibling harvest: TinyLlama_v1.1 fixture ships
            // `special_tokens_map.json` and `tokenizer.model` outside the
            // typed slots — both must land in local_dir for
            // `from_pretrained()` to see a complete model dir.
            assert!(snap.join("special_tokens_map.json").exists());
            assert!(snap.join("tokenizer.model").exists());

            for (cf, _) in mdc.iter_metadata_files() {
                let path = cf.path().expect("post-download local path");
                assert!(path.starts_with(&snap));
                assert!(std::fs::canonicalize(path)?.starts_with(&blobs));
            }
            Ok::<_, anyhow::Error>(())
        })
        .await
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn metadata_resolution_rejects_conflicting_destinations_and_checks_each_size()
    -> anyhow::Result<()> {
        let workspace = tempfile::tempdir()?;
        let snapshot = hf_cache_fixture(workspace.path())?;
        let home = tempfile::tempdir()?;
        let cache = tempfile::tempdir()?;
        let home_path = home.path().to_str().expect("Unicode temporary home");
        let cache_path = cache.path().to_str().expect("Unicode temporary cache");
        temp_env::async_with_vars(
            [
                ("HOME", Some(home_path)),
                ("HF_HUB_CACHE", Some(cache_path)),
                ("HF_HUB_OFFLINE", Some("1")),
                ("MODEL_EXPRESS_URL", Some("http://[")),
            ],
            async {
                let original = ModelDeploymentCard::load_from_disk(&snapshot, None)?;
                original.clone().download_config(None).await?;
                let other = workspace.path().join("different-config.json");
                std::fs::write(&other, b"conflicting metadata")?;
                let conflict = CheckedFile::from_disk(&other)?;
                std::fs::copy(
                    &other,
                    super::mdc_blobs_dir()?.join(conflict.checksum().hash()),
                )?;

                for case in ["conflict", "exact", "legacy", "wrong-size"] {
                    let mut card = original.clone();
                    let Some(super::ModelInfoType::HfConfigJson(config)) = card.model_info.as_mut()
                    else {
                        panic!("fixture requires an HF config");
                    };
                    config.move_to_url(url::Url::parse("hf://org/model/config.json")?);
                    let mut extra = if case == "conflict" {
                        conflict.clone()
                    } else {
                        config.clone()
                    };
                    extra.move_to_url(url::Url::parse("hf://org/model/config.json")?);
                    if case == "legacy" || case == "wrong-size" {
                        let mut value = serde_json::to_value(&extra)?;
                        if case == "legacy" {
                            value.as_object_mut().unwrap().remove("size");
                        } else {
                            value["size"] = serde_json::json!(extra.size().unwrap() + 1);
                        }
                        extra = serde_json::from_value(value)?;
                    }
                    card.extra_files.push(extra);
                    let destination = super::mdc_local_path(&card.slug, card.mdcsum());
                    let result = card.download_config(None).await;
                    match case {
                        "conflict" => {
                            assert!(!destination.join("config.json").exists());
                            assert!(
                                format!("{:#}", result.unwrap_err())
                                    .contains("Conflicting HF metadata checksums")
                            );
                        }
                        "wrong-size" => {
                            assert!(format!("{:#}", result.unwrap_err()).contains("size mismatch"));
                        }
                        _ => {
                            result?;
                            assert!(card.iter_metadata_files().iter().all(|(cf, _)| {
                                cf.path().is_some_and(|path| cf.checksum_matches(path))
                            }));
                        }
                    }
                }

                let mut retry = original.clone();
                let Some(super::ModelInfoType::HfConfigJson(config)) = retry.model_info.as_mut()
                else {
                    panic!("fixture requires an HF config");
                };
                let mut stale = config.clone();
                stale.move_to_disk(&other);
                retry.extra_files.extend([stale, config.clone()]);
                config.move_to_url(url::Url::parse("hf://org/model/config.json")?);
                std::fs::remove_file(super::mdc_blobs_dir()?.join(config.checksum().hash()))?;
                retry.download_config(None).await?;

                let mut hosted = original.clone();
                let Some(super::ModelInfoType::HfConfigJson(file)) = hosted.model_info.as_mut()
                else {
                    panic!("fixture requires an HF config");
                };
                let mut server = mockito::Server::new_async().await;
                let served = server
                    .mock("GET", "/config.json")
                    .with_body(std::fs::read(snapshot.join("config.json"))?)
                    .create_async()
                    .await;
                file.move_to_url(url::Url::parse(&format!("{}/config.json", server.url()))?);
                let mut duplicate = file.clone();
                duplicate.move_to_url(url::Url::parse("hf://org/model/config.json")?);
                hosted.extra_files.push(duplicate);
                // The HTTP copy has a cap, while its HF duplicate declares the exact size.
                let mut wire = serde_json::to_value(&*file)?;
                wire["size"] = (file.size().unwrap() + 1).into();
                *file = serde_json::from_value(wire)?;
                std::fs::remove_file(super::mdc_blobs_dir()?.join(file.checksum().hash()))?;
                hosted.download_config(None).await?;
                served.assert_async().await;

                for (repo, config) in [
                    ("models--org--model", snapshot.join("config.json")),
                    ("models--other--model", other.clone()),
                ] {
                    let root = cache.path().join(repo);
                    let revision = root.join("snapshots/aaa");
                    std::fs::create_dir_all(&revision)?;
                    std::fs::copy(config, revision.join("config.json"))?;
                    std::fs::create_dir(root.join("refs"))?;
                    std::fs::write(root.join("refs/main"), b"aaa")?;
                }
                let mut card = original.clone();
                let Some(super::ModelInfoType::HfConfigJson(config)) = card.model_info.as_mut()
                else {
                    panic!("fixture requires an HF config");
                };
                config.move_to_url(url::Url::parse("hf://org/model/config.json")?);
                let mut extra = conflict.clone();
                extra.move_to_url(url::Url::parse("hf://other/model/config.json")?);
                card.extra_files.push(extra);
                let destination = super::mdc_local_path(&card.slug, card.mdcsum());
                let error = card.download_config(None).await.unwrap_err();
                assert!(format!("{error:#}").contains("Conflicting HF metadata checksums"));
                assert!(!destination.join("config.json").exists());
                Ok::<_, anyhow::Error>(())
            },
        )
        .await
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn ngc_identity_survives_cache_relocation() -> anyhow::Result<()> {
        let workspace = tempfile::tempdir()?;
        let source = "ngc://example/team/model:1";
        let worker_a = hf_cache_fixture(&workspace.path().join("worker-a"))?;
        let worker_b = hf_cache_fixture(&workspace.path().join("worker-b"))?;
        let cache_root = workspace.path().join("ngc-cache");
        let snapshot = cache_root.join("ngc/example/team/models/model/1");
        std::fs::create_dir_all(&snapshot)?;
        for entry in std::fs::read_dir(&worker_a)? {
            let entry = entry?;
            std::fs::copy(entry.path(), snapshot.join(entry.file_name()))?;
        }

        let overlay = workspace.path().join("overlay");
        std::fs::create_dir(&overlay)?;
        std::fs::copy(worker_a.join("config.json"), overlay.join("config.json"))?;
        // The explicit overlay must win even when another file needs the NGC cache.
        std::fs::write(snapshot.join("config.json"), b"{}")?;

        temp_env::async_with_vars(
            [
                ("HOME", Some(workspace.path())),
                ("MODEL_EXPRESS_CACHE_DIRECTORY", Some(cache_root.as_path())),
            ],
            async {
                let mut cards = Vec::new();
                for path in [&worker_a, &worker_b] {
                    let model = crate::local_model::LocalModelBuilder::default()
                        .model_path(path.clone())
                        .source_path(source.into())
                        .model_name(Some("public-model".to_string()))
                        .build()
                        .await?;
                    cards.push(model.into_card());
                }
                assert_eq!(cards[0].source_path(), source);
                assert_eq!(cards[0].mdcsum(), cards[1].mdcsum());
                let expected_sum = cards[1].mdcsum().to_string();
                std::fs::remove_dir_all(workspace.path().join("worker-a"))?;

                cards[0].download_config(Some(&overlay)).await?;
                // Deserialization clears the cached mdcsum so the next check recomputes it.
                let resolved: ModelDeploymentCard = serde_json::from_str(&cards[0].to_json()?)?;
                assert_eq!(resolved.source_path(), source);
                assert_eq!(resolved.mdcsum(), expected_sum);
                assert_eq!(
                    std::fs::read(resolved.local_dir().join("config.json"))?,
                    std::fs::read(overlay.join("config.json"))?
                );
                assert!(resolved.local_dir().join("tokenizer.json").exists());
                assert!(
                    resolved
                        .local_dir()
                        .join("special_tokens_map.json")
                        .exists()
                );
                Ok::<_, anyhow::Error>(())
            },
        )
        .await
    }

    /// Build a `CheckedFile` whose wire `path` field is `repr` — parses
    /// as a URL when `repr` has a scheme, otherwise as a `PathBuf`.
    fn cf_for(repr: &str) -> super::CheckedFile {
        serde_json::from_value(serde_json::json!({
            "path": repr,
            "checksum": format!("blake3:{}", "0".repeat(64)),
            "size": 1u64,
        }))
        .unwrap()
    }

    /// Two MDCs with `extra_files` that share bytes but differ in basename
    /// must produce distinct mdcsums — otherwise the frontend cache would
    /// alias them and a local_dir built from one worker's harvest would be
    /// reused for another worker that needs a differently-named sibling.
    #[test]
    fn mdcsum_extras_distinguish_basename_at_equal_checksum() {
        let src = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../frontend/llm/tests/data/sample-models/TinyLlama_v1.1");
        let mut a = super::ModelDeploymentCard::load_from_disk(&src, None).unwrap();
        let mut b = super::ModelDeploymentCard::load_from_disk(&src, None).unwrap();
        a.extra_files.push(cf_for("/m/preprocessor_config.json"));
        b.extra_files.push(cf_for("/m/image_processor_config.json"));
        assert_ne!(a.mdcsum(), b.mdcsum());
    }

    /// Read-order independence: extras pushed in different order must
    /// hash the same (sort_unstable on (basename, checksum) pairs).
    #[test]
    fn mdcsum_extras_stable_across_read_order() {
        let src = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../frontend/llm/tests/data/sample-models/TinyLlama_v1.1");
        let mut a = super::ModelDeploymentCard::load_from_disk(&src, None).unwrap();
        let mut b = super::ModelDeploymentCard::load_from_disk(&src, None).unwrap();
        let cf1 = cf_for("/m/a.json");
        let cf2 = cf_for("/m/b.json");
        a.extra_files.extend([cf1.clone(), cf2.clone()]);
        b.extra_files.extend([cf2, cf1]);
        assert_eq!(a.mdcsum(), b.mdcsum());
    }

    #[test]
    fn mdcsum_ignores_source_path() {
        let baseline = super::ModelDeploymentCard::with_name_only("model");
        let mut a = super::ModelDeploymentCard::with_name_only("model");
        let mut b = super::ModelDeploymentCard::with_name_only("model");
        a.source_path = Some("/models/model".to_string());
        b.source_path = Some("/mnt/model-cache/model".to_string());

        assert_eq!(baseline.mdcsum(), a.mdcsum());
        assert_eq!(a.mdcsum(), b.mdcsum());
    }

    #[test]
    fn checked_file_uri_passes_through_remote_urls() {
        let tmp = tempfile::tempdir().unwrap();
        for url in [
            "http://worker:8080/v1/metadata/slug/base/config.json",
            "hf://Qwen/Qwen3-0.6B/config.json",
        ] {
            let got =
                super::checked_file_uri(&cf_for(url), "Qwen/Qwen3-0.6B", Some(tmp.path()), false)
                    .unwrap();
            assert_eq!(got.as_deref(), Some(url));
        }
    }

    #[test]
    fn checked_file_uri_uses_local_model_path_when_worker_path_unreachable() {
        let cf = cf_for("/nonexistent/worker/path/config.json");
        let local = tempfile::tempdir().unwrap();
        let local_cfg = local.path().join("config.json");
        std::fs::write(&local_cfg, b"").unwrap();
        let got =
            super::checked_file_uri(&cf, "Qwen/Qwen3-0.6B", Some(local.path()), false).unwrap();
        assert_eq!(
            got,
            Some(url::Url::from_file_path(&local_cfg).unwrap().to_string())
        );
    }

    #[test]
    #[serial_test::serial]
    fn local_dir_computes_expected_path() {
        // Sentinel for cache-layout drift: the public `local_dir()` must
        // stay in lockstep with `mdc_local_path`. Resolve-pipeline
        // integration is covered by the vllm/sglang serve tests.
        let card = ModelDeploymentCard::with_name_only("Qwen/Qwen3-0.6B");
        assert_eq!(
            card.local_dir(),
            super::mdc_local_path(card.slug(), card.mdcsum())
        );
    }

    /// Rung 4: when worker path is missing and `--model-path` doesn't
    /// supply the basename, synthesize hf://; if `is_custom`, error
    /// with a clear operator-action message instead (HF doesn't host
    /// custom slots).
    #[test]
    fn checked_file_uri_rung_4_hf_fallback_or_custom_error() {
        let cf = cf_for("/nonexistent/worker/path/template.jinja");

        let got = super::checked_file_uri(&cf, "Qwen/Qwen3-0.6B", None, false).unwrap();
        assert_eq!(got.as_deref(), Some("hf://Qwen/Qwen3-0.6B/template.jinja"));

        let err = super::checked_file_uri(&cf, "Qwen/Qwen3-0.6B", None, true)
            .expect_err("custom slot must error instead of falling back to HF");
        let msg = err.to_string();
        assert!(msg.contains("template.jinja"), "wrong error: {msg}");
        assert!(msg.contains("custom"), "wrong error: {msg}");
        assert!(
            msg.contains("--model-path") || msg.contains("shared mount"),
            "wrong error: {msg}"
        );

        let source = "ngc://example/team/model:1";
        assert!(
            super::checked_file_uri(&cf, source, None, false)
                .unwrap()
                .is_none()
        );
        assert!(super::checked_file_uri(&cf, source, None, true).is_err());
    }

    /// Dropping `stage_and_rename`'s future mid-await (caller cancellation)
    /// must still unlink the tmp file via the [`TmpGuard`] drop path.
    #[tokio::test]
    async fn stage_and_rename_unlinks_tmp_on_cancel() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("dest");
        let leaked_before: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(Result::ok)
            .collect();
        assert!(leaked_before.is_empty(), "tempdir starts empty");

        let fut = super::stage_and_rename(&dest, |tmp| async move {
            std::fs::write(&tmp, b"partial").unwrap();
            // Mimic a worker abort mid-fetch: yield, then never resume.
            std::future::pending::<()>().await;
            Ok(())
        });
        // Drop the future before it can complete (cancellation).
        {
            let _ = tokio::time::timeout(std::time::Duration::from_millis(50), fut).await;
        }

        // Give Drop a moment to run.
        tokio::task::yield_now().await;

        let leaked_after: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.path())
            .collect();
        assert!(
            leaked_after.is_empty(),
            "TmpGuard should have unlinked the tmp on cancel; leaked: {leaked_after:?}"
        );
        assert!(!dest.exists(), "dest must not exist after cancel");
    }

    /// Brings in the sibling that `mm-routing` needs.
    #[test]
    fn harvest_brings_in_non_weight_siblings() -> anyhow::Result<()> {
        let snap = tempfile::tempdir()?;
        let slug = tempfile::tempdir()?;
        std::fs::write(snap.path().join("preprocessor_config.json"), b"pre")?;
        std::fs::write(snap.path().join("tokenizer.model"), b"sp")?;
        // `.safetensors.index.json` is `.json`, not a weight — must be kept.
        std::fs::write(snap.path().join("model.safetensors.index.json"), b"idx")?;
        super::harvest_siblings(snap.path(), slug.path(), &Default::default(), true)?;
        assert!(slug.path().join("preprocessor_config.json").exists());
        assert!(slug.path().join("tokenizer.model").exists());
        assert!(slug.path().join("model.safetensors.index.json").exists());
        Ok(())
    }

    /// Weight blobs stay out so the metadata cache doesn't bloat.
    #[test]
    fn harvest_skips_weight_blobs() -> anyhow::Result<()> {
        let snap = tempfile::tempdir()?;
        let slug = tempfile::tempdir()?;
        for weight in ["model.safetensors", "pytorch_model.bin", "model.gguf"] {
            std::fs::write(snap.path().join(weight), b"WEIGHTS")?;
        }
        super::harvest_siblings(snap.path(), slug.path(), &Default::default(), true)?;
        for weight in ["model.safetensors", "pytorch_model.bin", "model.gguf"] {
            assert!(!slug.path().join(weight).exists());
        }
        Ok(())
    }

    /// Missing snapshot dir is best-effort: no error, no work.
    #[test]
    fn harvest_tolerates_missing_snapshot() -> anyhow::Result<()> {
        let slug = tempfile::tempdir()?;
        super::harvest_siblings(
            &slug.path().join("does-not-exist"),
            slug.path(),
            &Default::default(),
            true,
        )?;
        Ok(())
    }

    /// Names in `typed_filenames` survive a harvest pass even when the
    /// snapshot dir contains a different file at the same basename — the
    /// resolve loop's typed slots own those.
    #[test]
    fn harvest_preserves_typed_filenames() -> anyhow::Result<()> {
        let blob_dir = tempfile::tempdir()?;
        let snap = tempfile::tempdir()?;
        let slug = tempfile::tempdir()?;

        // Typed slot: blob in the dynamo cache; local_dir links to it.
        let typed_blob = blob_dir.path().join("config-blob");
        std::fs::write(&typed_blob, b"typed-slot-content")?;
        super::symlink_force(&typed_blob, &slug.path().join("config.json"))?;

        // Snapshot dir has a different `config.json` — the stale-payload
        // case the harvest must NOT import over the typed slot.
        std::fs::write(snap.path().join("config.json"), b"STALE-DO-NOT-IMPORT")?;
        std::fs::write(snap.path().join("special_tokens_map.json"), b"st")?;

        let typed_filenames: std::collections::HashSet<String> =
            ["config.json".to_string()].into_iter().collect();
        super::harvest_siblings(snap.path(), slug.path(), &typed_filenames, true)?;

        // Content equality is portable: `symlink_force` degrades to a copy
        // on non-Unix, so we can't depend on `is_symlink()`.
        assert_eq!(
            std::fs::read(slug.path().join("config.json"))?,
            b"typed-slot-content"
        );
        assert!(slug.path().join("special_tokens_map.json").exists());
        Ok(())
    }
}

#[cfg(test)]
mod ownership_tests {
    use super::*;
    use crate::local_model::runtime_config::{
        StructuralTagConfig, StructuralTagSchemaMode, StructuralTagScope,
    };

    #[test]
    fn architectural_context_prefers_config_then_text_config_then_tokenizer() -> anyhow::Result<()>
    {
        let dir = tempfile::tempdir()?;

        std::fs::write(
            dir.path().join("config.json"),
            r#"{"max_position_embeddings": 4096}"#,
        )?;
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{"model_max_length": 131072}"#,
        )?;
        assert_eq!(
            architectural_max_context_length_from_repo(dir.path())?,
            Some(4096)
        );

        std::fs::write(
            dir.path().join("config.json"),
            r#"{"text_config": {"max_position_embeddings": 8192}}"#,
        )?;
        assert_eq!(
            architectural_max_context_length_from_repo(dir.path())?,
            Some(8192)
        );

        std::fs::write(dir.path().join("config.json"), r#"{"model_type": "mock"}"#)?;
        assert_eq!(
            architectural_max_context_length_from_repo(dir.path())?,
            Some(131072)
        );

        std::fs::write(dir.path().join("config.json"), r#"{"text_config": {}}"#)?;
        assert_eq!(
            architectural_max_context_length_from_repo(dir.path())?,
            Some(131072)
        );

        std::fs::remove_file(dir.path().join("config.json"))?;
        assert_eq!(
            architectural_max_context_length_from_repo(dir.path())?,
            Some(131072)
        );

        Ok(())
    }

    #[test]
    fn architectural_context_errors_on_malformed_present_fields() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{"model_max_length": 131072}"#,
        )?;

        std::fs::write(
            dir.path().join("config.json"),
            r#"{"max_position_embeddings": "not-a-number"}"#,
        )?;
        let err = architectural_max_context_length_from_repo(dir.path()).unwrap_err();
        assert!(
            err.to_string()
                .contains("Failed to deserialize max_position_embeddings"),
            "{err:?}"
        );

        std::fs::write(
            dir.path().join("config.json"),
            r#"{"text_config": {"max_position_embeddings": "not-a-number"}}"#,
        )?;
        let err = architectural_max_context_length_from_repo(dir.path()).unwrap_err();
        assert!(
            err.to_string()
                .contains("Failed to deserialize text_config.max_position_embeddings"),
            "{err:?}"
        );

        // An explicit null is a present-but-malformed value: it must error, not
        // silently fall through to text_config/tokenizer (regression guard for
        // the Option<Value> projection collapsing null into None).
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"max_position_embeddings": null}"#,
        )?;
        let err = architectural_max_context_length_from_repo(dir.path()).unwrap_err();
        assert!(
            err.to_string()
                .contains("Failed to deserialize max_position_embeddings"),
            "{err:?}"
        );

        std::fs::write(
            dir.path().join("config.json"),
            r#"{"text_config": {"max_position_embeddings": null}}"#,
        )?;
        let err = architectural_max_context_length_from_repo(dir.path()).unwrap_err();
        assert!(
            err.to_string()
                .contains("Failed to deserialize text_config.max_position_embeddings"),
            "{err:?}"
        );

        Ok(())
    }

    #[test]
    fn architectural_context_tolerates_non_finite_literals() -> anyhow::Result<()> {
        // Some HF configs (e.g. Nemotron-H) serialize fields such as
        // `time_step_limit` with the bare literal `Infinity`, which is valid
        // JSON5 but not strict JSON. Deriving max_position_embeddings must not
        // choke on such literals in fields we never read.
        let dir = tempfile::tempdir()?;
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"max_position_embeddings": 262144, "time_step_limit": [0.0, Infinity]}"#,
        )?;
        assert_eq!(
            architectural_max_context_length_from_repo(dir.path())?,
            Some(262144)
        );

        Ok(())
    }

    #[test]
    fn effective_context_prefers_runtime_then_architecture_then_unknown() {
        let mut card = ModelDeploymentCard::with_name_only("model");
        assert_eq!(card.effective_context_length(), 0);

        card.architectural_max_context_length = Some(32_768);
        assert_eq!(card.effective_context_length(), 32_768);

        card.runtime_config.context_length = Some(8_192);
        assert_eq!(card.effective_context_length(), 8_192);

        card.runtime_config.context_length = Some(0);
        assert_eq!(card.effective_context_length(), 0);
    }

    #[test]
    fn prefill_load_model_wire_aliases_preserve_card_and_mdcsum() {
        use crate::router_config::RouterConfig;
        use dynamo_runtime::pipeline::RouterMode;
        use dynamo_scheduler::host::RouterPrefillLoadModel;

        for mode in [RouterMode::KV, RouterMode::RoundRobin] {
            let mut card = ModelDeploymentCard::with_name_only("wire-compat-model");
            let mut router = RouterConfig {
                router_mode: mode,
                ..Default::default()
            };
            router.kv_router_config.router_prefill_load_model = RouterPrefillLoadModel::Ais;
            card.router_config = Some(router);
            let emitted: serde_json::Value =
                serde_json::from_str(&card.to_json().unwrap()).unwrap();
            assert_eq!(
                emitted["router_config"]["kv_router_config"]["router_prefill_load_model"],
                "ais"
            );

            for spelling in ["aic", "ais"] {
                let mut input = emitted.clone();
                input["router_config"]["kv_router_config"]["router_prefill_load_model"] =
                    serde_json::json!(spelling);
                let parsed = ModelDeploymentCard::load_from_json_str(&input.to_string()).unwrap();
                assert_eq!(
                    parsed
                        .router_config
                        .as_ref()
                        .unwrap()
                        .kv_router_config
                        .router_prefill_load_model,
                    RouterPrefillLoadModel::Ais
                );
                assert_eq!(parsed.mdcsum(), card.mdcsum());
                assert_eq!(
                    serde_json::from_str::<serde_json::Value>(&parsed.to_json().unwrap()).unwrap(),
                    emitted
                );
            }
        }

        let card = ModelDeploymentCard::with_name_only("wire-compat-default");
        let parsed = ModelDeploymentCard::load_from_json_str(&card.to_json().unwrap()).unwrap();
        assert!(parsed.router_config.is_none());
        assert_eq!(parsed.mdcsum(), card.mdcsum());
    }

    #[test]
    fn top_level_context_length_is_ignored_and_not_written() {
        let card = ModelDeploymentCard::with_name_only("model");
        let mut old_value = serde_json::to_value(&card).unwrap();
        old_value["context_length"] = serde_json::json!(32_768);

        // Older workers still send the top-level key; it must parse but carry no meaning.
        let mut parsed: ModelDeploymentCard = serde_json::from_value(old_value).unwrap();
        assert_eq!(parsed.effective_context_length(), 0);

        parsed.runtime_config.context_length = Some(8_192);
        assert_eq!(parsed.effective_context_length(), 8_192);
        let wire_value: serde_json::Value =
            serde_json::from_str(&parsed.to_json().unwrap()).unwrap();
        assert!(wire_value.get("context_length").is_none());
        assert_eq!(wire_value["runtime_config"]["context_length"], 8_192);
    }

    #[test]
    fn structural_tag_wire_includes_fields_for_older_frontends() {
        let mut card = ModelDeploymentCard::with_name_only("model");
        card.runtime_config.structural_tag = Some(StructuralTagConfig {
            scope: StructuralTagScope::Always,
            schema: StructuralTagSchemaMode::Strict,
            ..Default::default()
        });

        let wire: serde_json::Value = serde_json::from_str(&card.to_json().unwrap()).unwrap();
        let runtime = &wire["runtime_config"];
        assert_eq!(runtime["structural_tag_mode"], "on");
        assert_eq!(runtime["structural_tag_scope"], "always");
        assert_eq!(runtime["structural_tag_schema"], "strict");
        assert_eq!(runtime["structural_tag"]["scope"], "always");
        assert_eq!(runtime["structural_tag"]["schema"], "strict");
    }

    #[test]
    fn tensor_config_serializes_at_card_top_level() {
        let mut card = ModelDeploymentCard::with_name_only("tensor");
        card.tensor_model_config = Some(TensorModelConfig {
            name: "tensor".to_string(),
            ..Default::default()
        });

        let value = serde_json::to_value(&card).unwrap();
        assert_eq!(value["tensor_model_config"]["name"], "tensor");
        assert!(value["runtime_config"].get("tensor_model_config").is_none());

        let parsed: ModelDeploymentCard = serde_json::from_value(value).unwrap();
        assert_eq!(
            parsed
                .tensor_model_config
                .as_ref()
                .map(|config| config.name.as_str()),
            Some("tensor")
        );
    }

    #[test]
    fn runtime_taints_do_not_change_mdcsum() {
        let mut fast = ModelDeploymentCard::with_name_only("model");
        fast.runtime_config.taints = std::collections::HashSet::from(["fast".to_string()]);

        let mut slow = ModelDeploymentCard::with_name_only("model");
        slow.runtime_config.taints = std::collections::HashSet::from(["slow".to_string()]);

        assert_eq!(fast.mdcsum(), slow.mdcsum());
    }

    #[test]
    fn runtime_kv_event_capability_does_not_change_mdcsum() {
        let mut disabled = ModelDeploymentCard::with_name_only("model");
        disabled.runtime_config.kv_event_publishing_enabled = Some(false);

        let mut enabled = ModelDeploymentCard::with_name_only("model");
        enabled.runtime_config.kv_event_publishing_enabled = Some(true);

        assert_eq!(disabled.mdcsum(), enabled.mdcsum());
    }

    #[test]
    fn tower_connector_lora_runtime_flag_isolates_worker_sets() {
        use crate::local_model::runtime_config::VLLM_ENABLE_TOWER_CONNECTOR_LORA_RUNTIME_KEY;

        let missing = ModelDeploymentCard::with_name_only("model");
        let mut disabled = ModelDeploymentCard::with_name_only("model");
        disabled.runtime_config.runtime_data.insert(
            VLLM_ENABLE_TOWER_CONNECTOR_LORA_RUNTIME_KEY.to_string(),
            false.into(),
        );
        let mut enabled = ModelDeploymentCard::with_name_only("model");
        enabled.runtime_config.runtime_data.insert(
            VLLM_ENABLE_TOWER_CONNECTOR_LORA_RUNTIME_KEY.to_string(),
            true.into(),
        );

        assert_eq!(missing.mdcsum(), disabled.mdcsum());
        assert_ne!(missing.mdcsum(), enabled.mdcsum());
    }

    #[test]
    fn json_capability_isolates_opted_in_workers_only() {
        use crate::local_model::runtime_config::JSON_MULTIMODAL_CAPABILITY;
        let capability = JSON_MULTIMODAL_CAPABILITY;
        let missing = ModelDeploymentCard::with_name_only("model");
        let mut disabled = ModelDeploymentCard::with_name_only("model");
        disabled
            .runtime_config
            .runtime_data
            .insert(capability.into(), false.into());
        let mut enabled = ModelDeploymentCard::with_name_only("model");
        enabled
            .runtime_config
            .runtime_data
            .insert(capability.into(), true.into());
        assert_eq!(missing.mdcsum(), disabled.mdcsum());
        assert_ne!(missing.mdcsum(), enabled.mdcsum());

        // Older workers drop Generate content_parts, so they never share a set either.
        let mut content_parts = ModelDeploymentCard::with_name_only("model");
        content_parts.runtime_config.runtime_data.insert(
            crate::local_model::runtime_config::VLLM_GENERATE_CONTENT_PARTS_CAPABILITY.into(),
            true.into(),
        );
        assert_ne!(missing.mdcsum(), content_parts.mdcsum());
    }

    #[test]
    fn sglang_full_assistant_ebnf_isolates_worker_sets() {
        use crate::local_model::runtime_config::SGLANG_EBNF_FULL_ASSISTANT_CAPABILITY;

        let missing = ModelDeploymentCard::with_name_only("model");
        let mut disabled = ModelDeploymentCard::with_name_only("model");
        disabled.runtime_config.runtime_data.insert(
            SGLANG_EBNF_FULL_ASSISTANT_CAPABILITY.to_string(),
            false.into(),
        );
        let mut enabled = ModelDeploymentCard::with_name_only("model");
        enabled.runtime_config.runtime_data.insert(
            SGLANG_EBNF_FULL_ASSISTANT_CAPABILITY.to_string(),
            true.into(),
        );

        assert_eq!(missing.mdcsum(), disabled.mdcsum());
        assert_ne!(missing.mdcsum(), enabled.mdcsum());
    }

    #[test]
    fn responses_reasoning_policy_isolates_worker_sets() {
        use crate::local_model::runtime_config::RESPONSES_EMIT_RAW_REASONING_RUNTIME_KEY;

        let card = |value| {
            let mut card = ModelDeploymentCard::with_name_only("model");
            card.runtime_config
                .runtime_data
                .insert(RESPONSES_EMIT_RAW_REASONING_RUNTIME_KEY.into(), value);
            card
        };
        let legacy = ModelDeploymentCard::with_name_only("model");
        let disabled = card(false.into());
        let enabled = card(true.into());
        assert_ne!(legacy.mdcsum(), disabled.mdcsum());
        assert_ne!(legacy.mdcsum(), enabled.mdcsum());
        assert_ne!(disabled.mdcsum(), enabled.mdcsum());
        assert_eq!(enabled.mdcsum(), card("true".into()).mdcsum());
    }

    #[test]
    fn vllm_generate_capability_isolates_worker_sets() {
        use crate::local_model::runtime_config::VLLM_INFERENCE_V1_GENERATE_CAPABILITY;

        let missing = ModelDeploymentCard::with_name_only("model");
        let mut disabled = ModelDeploymentCard::with_name_only("model");
        disabled.runtime_config.runtime_data.insert(
            VLLM_INFERENCE_V1_GENERATE_CAPABILITY.to_string(),
            false.into(),
        );
        let mut enabled = ModelDeploymentCard::with_name_only("model");
        enabled.runtime_config.runtime_data.insert(
            VLLM_INFERENCE_V1_GENERATE_CAPABILITY.to_string(),
            true.into(),
        );

        assert_eq!(missing.mdcsum(), disabled.mdcsum());
        assert_ne!(missing.mdcsum(), enabled.mdcsum());
    }

    #[test]
    fn systemone_serial_contract_isolates_worker_sets() {
        use crate::local_model::runtime_config::{
            SGLANG_GENERATE_CAPABILITY, SGLANG_SYSTEMONE_SERIAL_V1,
        };

        fn card(configure: impl FnOnce(&mut ModelDeploymentCard)) -> ModelDeploymentCard {
            let mut card = ModelDeploymentCard::with_name_only("model");
            card.worker_type = Some(dynamo_router_protocol::worker_type::WorkerType::Aggregated);
            card.runtime_config.max_num_seqs = Some(1);
            card.runtime_config
                .runtime_data
                .insert(SGLANG_GENERATE_CAPABILITY.to_string(), true.into());
            card.runtime_config
                .runtime_data
                .insert(SGLANG_SYSTEMONE_SERIAL_V1.to_string(), true.into());
            configure(&mut card);
            card
        }

        let enabled = card(|_| {});
        assert!(enabled.supports_decisions());
        assert!(card(|card| card.migration_limit = 1).supports_decisions());
        let unsupported: [fn(&mut ModelDeploymentCard); 10] = [
            |card| {
                card.runtime_config
                    .runtime_data
                    .remove(SGLANG_SYSTEMONE_SERIAL_V1);
            },
            |card| card.runtime_config.max_num_seqs = None,
            |card| card.runtime_config.max_num_seqs = Some(2),
            |card| card.runtime_config.data_parallel_size = 0,
            |card| card.runtime_config.data_parallel_size = 2,
            |card| {
                card.runtime_config
                    .runtime_data
                    .remove(SGLANG_GENERATE_CAPABILITY);
            },
            |card| {
                card.worker_type = Some(dynamo_router_protocol::worker_type::WorkerType::Prefill)
            },
            |card| {
                card.needs = vec![vec![
                    dynamo_router_protocol::worker_type::WorkerType::Prefill,
                ]]
            },
            |card| {
                card.lora = Some(LoraInfo {
                    name: "adapter".to_string(),
                    max_gpu_lora_count: None,
                });
            },
            |card| {
                card.runtime_config
                    .runtime_data
                    .insert("spec_decode".to_string(), serde_json::json!({}));
            },
        ];
        for configure in unsupported {
            let unsupported = card(configure);
            assert!(!unsupported.supports_decisions());
            assert_ne!(enabled.mdcsum(), unsupported.mdcsum());
            let feature_off = card(|card| {
                configure(card);
                card.runtime_config
                    .runtime_data
                    .remove(SGLANG_SYSTEMONE_SERIAL_V1);
            });
            assert_eq!(feature_off.mdcsum(), unsupported.mdcsum());
        }
    }

    #[test]
    fn vllm_causal_scoring_requires_native_serial_capability() {
        let mut card = ModelDeploymentCard::with_name_only("model");
        card.worker_type = Some(dynamo_router_protocol::worker_type::WorkerType::Aggregated);
        card.runtime_config.max_num_seqs = Some(1);
        card.runtime_config
            .runtime_data
            .insert("vllm_inference_v1_generate".into(), true.into());
        card.runtime_config
            .runtime_data
            .insert("vllm_causal_decision_v1".into(), true.into());
        assert!(card.supports_decisions());
        let checksum = card.mdcsum().to_string();
        for key in ["vllm_inference_v1_generate", "vllm_causal_decision_v1"] {
            let mut unsupported = ModelDeploymentCard::with_name_only("model");
            unsupported.worker_type = card.worker_type;
            unsupported.runtime_config = card.runtime_config.clone();
            unsupported.runtime_config.runtime_data.remove(key);
            assert!(!unsupported.supports_decisions());
            assert_ne!(checksum, unsupported.mdcsum());
        }
    }

    #[test]
    fn qwen_video_processor_contract_stays_out_of_the_checksum() {
        use crate::local_model::runtime_config::VLLM_QWEN_VIDEO_PROCESSOR_CONTRACT_RUNTIME_KEY;

        // `mdcsum()` caches via `OnceLock`, so each case uses a fresh card.

        fn card_with_contract(contract: serde_json::Value) -> ModelDeploymentCard {
            let mut card = ModelDeploymentCard::with_name_only("model");
            card.runtime_config.runtime_data.insert(
                VLLM_QWEN_VIDEO_PROCESSOR_CONTRACT_RUNTIME_KEY.to_string(),
                contract,
            );
            card
        }

        fn legacy_ceil() -> serde_json::Value {
            serde_json::json!({
                "placeholder_target": "bare_video_token",
                "resize_mode": "legacy_ceil",
            })
        }

        let withheld = ModelDeploymentCard::with_name_only("model");
        assert_eq!(
            withheld.mdcsum(),
            card_with_contract(legacy_ceil()).mdcsum(),
            "a worker that predates the contract must still join the WorkerSet of one that publishes it"
        );

        assert_eq!(
            card_with_contract(legacy_ceil()).mdcsum(),
            card_with_contract(serde_json::json!({
                "placeholder_target": "bare_video_token",
                "resize_mode": "round_ties_even",
            }))
            .mdcsum(),
            "two workers publishing different contracts must still serve as one group"
        );

        // Negative control: a deployment that never carries this key is
        // unaffected, so its cache directory and reported checksum do not move.
        let bare = ModelDeploymentCard::with_name_only("model");
        let mut unrelated = ModelDeploymentCard::with_name_only("model");
        unrelated
            .runtime_config
            .runtime_data
            .insert("some_unrelated_runtime_key".to_string(), true.into());
        assert_eq!(bare.mdcsum(), unrelated.mdcsum());
    }

    #[test]
    fn video_processor_runtime_contract_checksum_boundaries() {
        use crate::local_model::runtime_config::{
            SGLANG_QWEN_VIDEO_PROCESSOR_CONTRACT_RUNTIME_KEY,
            VLLM_NEMOTRON_VIDEO_PROCESSOR_CONTRACT_RUNTIME_KEY,
            VLLM_QWEN_VIDEO_PROCESSOR_CONTRACT_RUNTIME_KEY,
        };

        fn card_with_contract(key: &str, value: serde_json::Value) -> ModelDeploymentCard {
            let mut card = ModelDeploymentCard::with_name_only("model");
            card.runtime_config
                .runtime_data
                .insert(key.to_string(), value);
            card
        }

        let missing = ModelDeploymentCard::with_name_only("model");
        let text = card_with_contract(
            crate::local_model::runtime_config::SUPPORTED_INPUT_MODALITIES,
            serde_json::json!(["text"]),
        );
        let vision = card_with_contract(
            crate::local_model::runtime_config::SUPPORTED_INPUT_MODALITIES,
            serde_json::json!(["text", "image"]),
        );
        assert_eq!(missing.mdcsum(), text.mdcsum());
        assert_eq!(text.mdcsum(), vision.mdcsum());
        let qwen = card_with_contract(
            VLLM_QWEN_VIDEO_PROCESSOR_CONTRACT_RUNTIME_KEY,
            serde_json::json!({
                "placeholder_target": "bare_video_token",
                "resize_mode": "round_ties_even"
            }),
        );
        let same_qwen = card_with_contract(
            VLLM_QWEN_VIDEO_PROCESSOR_CONTRACT_RUNTIME_KEY,
            serde_json::json!({
                "resize_mode": "round_ties_even",
                "placeholder_target": "bare_video_token"
            }),
        );
        let different_qwen = card_with_contract(
            VLLM_QWEN_VIDEO_PROCESSOR_CONTRACT_RUNTIME_KEY,
            serde_json::json!({
                "placeholder_target": "vision_wrapped_video_token",
                "resize_mode": "round_ties_even"
            }),
        );
        let sglang_qwen = card_with_contract(
            SGLANG_QWEN_VIDEO_PROCESSOR_CONTRACT_RUNTIME_KEY,
            serde_json::json!({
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
            }),
        );
        let nemotron = card_with_contract(
            VLLM_NEMOTRON_VIDEO_PROCESSOR_CONTRACT_RUNTIME_KEY,
            serde_json::json!({
                "video_pruning_rate": 0.5,
                "sampling": {"max_frames": 64, "fps": 2.0, "frames": [{"z": 1, "a": 2}, {"y": [3, 1, 2]}]},
                "enabled": true,
                "note": null,
            }),
        );
        let same_nemotron = card_with_contract(
            VLLM_NEMOTRON_VIDEO_PROCESSOR_CONTRACT_RUNTIME_KEY,
            serde_json::json!({
                "note": null,
                "enabled": true,
                "sampling": {"frames": [{"a": 2, "z": 1}, {"y": [3, 1, 2]}], "fps": 2.0, "max_frames": 64},
                "video_pruning_rate": 0.5,
            }),
        );
        let different_nemotron = card_with_contract(
            VLLM_NEMOTRON_VIDEO_PROCESSOR_CONTRACT_RUNTIME_KEY,
            serde_json::json!({
                "video_pruning_rate": 0.5,
                "sampling": {"max_frames": 64, "fps": 2.0, "frames": [{"z": 1, "a": 3}, {"y": [3, 1, 2]}]},
                "enabled": true,
                "note": null,
            }),
        );

        let unrelated = card_with_contract("unrelated_runtime_metadata", serde_json::json!(true));

        assert_eq!(missing.mdcsum(), unrelated.mdcsum());
        assert_eq!(missing.mdcsum(), qwen.mdcsum());
        assert_eq!(missing.mdcsum(), sglang_qwen.mdcsum());
        assert_eq!(qwen.mdcsum(), sglang_qwen.mdcsum());
        assert_eq!(qwen.mdcsum(), same_qwen.mdcsum());
        assert_eq!(qwen.mdcsum(), different_qwen.mdcsum());
        assert_ne!(missing.mdcsum(), nemotron.mdcsum());
        assert_ne!(nemotron.mdcsum(), different_nemotron.mdcsum());
        assert_ne!(qwen.mdcsum(), nemotron.mdcsum());
        assert_eq!(nemotron.mdcsum(), same_nemotron.mdcsum());
        // Pins the separator, length framing, and canonical bytes of the contract.
        assert_eq!(
            nemotron.mdcsum(),
            "88381ff5b5f10389bacc63e1e2bac947a76ffc5b32c4864b7499f0d10928a96e"
        );
    }

    #[test]
    fn disagg_prefill_cancel_capability_isolates_worker_sets() {
        use crate::local_model::runtime_config::DISAGG_PREFILL_CANCEL_ANYTIME_V1;

        let missing = ModelDeploymentCard::with_name_only("model");
        let mut disabled = ModelDeploymentCard::with_name_only("model");
        disabled
            .runtime_config
            .runtime_data
            .insert(DISAGG_PREFILL_CANCEL_ANYTIME_V1.to_string(), false.into());
        let mut enabled = ModelDeploymentCard::with_name_only("model");
        enabled
            .runtime_config
            .runtime_data
            .insert(DISAGG_PREFILL_CANCEL_ANYTIME_V1.to_string(), true.into());

        assert_eq!(missing.mdcsum(), disabled.mdcsum());
        assert_ne!(missing.mdcsum(), enabled.mdcsum());
    }
}

#[cfg(test)]
mod worker_type_tests {
    //! Tests for the `worker_type` / `needs` fields on `ModelDeploymentCard`.
    //! See `docs/proposals/health-disagg-readiness.md`.

    use super::*;
    use dynamo_router_protocol::worker_type::WorkerType;
    use std::collections::BTreeMap;

    #[test]
    fn default_card_has_no_worker_type_and_no_needs() {
        let card = ModelDeploymentCard::with_name_only("test-model");
        assert_eq!(card.worker_type, None);
        assert!(card.needs.is_empty());
    }

    #[test]
    fn serde_round_trip_default() {
        let card = ModelDeploymentCard::with_name_only("test-model");
        let json = serde_json::to_string(&card).unwrap();
        let back: ModelDeploymentCard = serde_json::from_str(&json).unwrap();
        assert_eq!(back.worker_type, None);
        assert!(back.needs.is_empty());
    }

    #[test]
    fn serde_round_trip_decode_needs_prefill() {
        let mut card = ModelDeploymentCard::with_name_only("test-model");
        card.worker_type = Some(WorkerType::Decode);
        card.needs = vec![vec![WorkerType::Prefill]];
        let json = serde_json::to_string(&card).unwrap();
        let back: ModelDeploymentCard = serde_json::from_str(&json).unwrap();
        assert_eq!(back.worker_type, Some(WorkerType::Decode));
        assert_eq!(back.needs, vec![vec![WorkerType::Prefill]]);
    }

    #[test]
    fn serde_round_trip_aggregated_needs_encode() {
        // E-PD pattern: an aggregated worker with --route-to-encoder.
        let mut card = ModelDeploymentCard::with_name_only("test-model");
        card.worker_type = Some(WorkerType::Aggregated);
        card.needs = vec![vec![WorkerType::Encode]];
        let json = serde_json::to_string(&card).unwrap();
        let back: ModelDeploymentCard = serde_json::from_str(&json).unwrap();
        assert_eq!(back.worker_type, Some(WorkerType::Aggregated));
        assert_eq!(back.needs, vec![vec![WorkerType::Encode]]);
    }

    #[test]
    fn serde_round_trip_encode_needs_dnf() {
        // Encode worker: needs (Prefill AND Decode) OR Aggregated.
        let mut card = ModelDeploymentCard::with_name_only("test-model");
        card.worker_type = Some(WorkerType::Encode);
        card.needs = vec![
            vec![WorkerType::Prefill, WorkerType::Decode],
            vec![WorkerType::Aggregated],
        ];
        let json = serde_json::to_string(&card).unwrap();
        let back: ModelDeploymentCard = serde_json::from_str(&json).unwrap();
        assert_eq!(back.worker_type, Some(WorkerType::Encode));
        assert_eq!(back.needs.len(), 2);
        assert_eq!(back.needs[0], vec![WorkerType::Prefill, WorkerType::Decode]);
        assert_eq!(back.needs[1], vec![WorkerType::Aggregated]);
    }

    /// mdcsum must cover `worker_type` and `needs` so that a rolling update
    /// which changes only those produces a different checksum,
    /// triggering the drain-and-redeploy path in `watcher.rs` instead of
    /// silently joining an existing WorkerSet with a stale card.
    ///
    /// Note: `mdcsum()` caches its result on first call via `OnceLock`, so
    /// each case builds a fresh card rather than mutating one and re-hashing.
    #[test]
    fn mdcsum_covers_worker_type_and_needs() {
        fn hash(worker_type: Option<WorkerType>, needs: Vec<Vec<WorkerType>>) -> String {
            let mut card = ModelDeploymentCard::with_name_only("model");
            card.worker_type = worker_type;
            card.needs = needs;
            card.mdcsum().to_string()
        }

        let baseline = hash(None, vec![]);
        let prefill_only = hash(Some(WorkerType::Prefill), vec![]);
        let decode_only = hash(Some(WorkerType::Decode), vec![]);
        assert_ne!(baseline, prefill_only, "worker_type must change mdcsum");
        assert_ne!(
            prefill_only, decode_only,
            "swapping worker_type must change mdcsum"
        );

        let prefill_with_decode = hash(Some(WorkerType::Prefill), vec![vec![WorkerType::Decode]]);
        let prefill_with_decode_encode = hash(
            Some(WorkerType::Prefill),
            vec![vec![WorkerType::Decode, WorkerType::Encode]],
        );
        assert_ne!(
            prefill_only, prefill_with_decode,
            "adding needs must change mdcsum"
        );
        assert_ne!(
            prefill_with_decode, prefill_with_decode_encode,
            "extending an AND-set must change mdcsum"
        );

        let encode_dnf = hash(
            Some(WorkerType::Encode),
            vec![
                vec![WorkerType::Prefill, WorkerType::Decode],
                vec![WorkerType::Aggregated],
            ],
        );
        let encode_single_alt = hash(
            Some(WorkerType::Encode),
            vec![vec![WorkerType::Prefill, WorkerType::Decode]],
        );
        assert_ne!(
            encode_dnf, encode_single_alt,
            "adding an OR alternative must change mdcsum"
        );
    }

    /// Serde back-compat: an old-format card (no `worker_type` / `needs`
    /// keys in the JSON payload) must deserialize with both fields defaulted
    /// (`None` and empty `Vec`) — this is an attribute of the
    /// `#[serde(default)]` contract and is independent of how readers
    /// subsequently interpret the missing values. Construction of the test
    /// payload strips the new keys from a fresh serialization so the test
    /// tracks schema drift rather than a hand-rolled JSON literal.
    #[test]
    fn backward_compat_missing_fields_default_to_none_and_empty() {
        let mut card = ModelDeploymentCard::with_name_only("test-model");
        card.worker_type = Some(WorkerType::Prefill);
        card.needs = vec![vec![WorkerType::Decode]];
        let mut value: serde_json::Value = serde_json::to_value(&card).unwrap();
        let obj = value.as_object_mut().unwrap();
        assert!(
            obj.remove("worker_type").is_some(),
            "precondition: serialized card must carry worker_type"
        );
        assert!(
            obj.remove("needs").is_some(),
            "precondition: serialized card must carry needs"
        );
        let stripped = serde_json::to_string(&value).unwrap();
        let back: ModelDeploymentCard = serde_json::from_str(&stripped).unwrap();
        assert_eq!(back.worker_type, None);
        assert!(back.needs.is_empty());
    }

    #[test]
    fn indexer_identity_changes_mdcsum_and_missing_field_is_backward_compatible() {
        fn spec(value: &str) -> IndexerIdentitySpec {
            IndexerIdentitySpec::new(
                Some(
                    ExplicitIdentityMap::new(BTreeMap::from([(
                        "weights".to_string(),
                        value.to_string(),
                    )]))
                    .unwrap(),
                ),
                None,
            )
        }

        let baseline = ModelDeploymentCard::with_name_only("model");
        let mut explicit = ModelDeploymentCard::with_name_only("model");
        explicit.indexer_identity = Some(spec("revision-a"));
        assert_ne!(baseline.mdcsum(), explicit.mdcsum());

        let mut serialized = serde_json::to_value(&explicit).unwrap();
        assert!(
            serialized
                .as_object_mut()
                .unwrap()
                .remove("indexer_identity")
                .is_some()
        );
        let restored: ModelDeploymentCard = serde_json::from_value(serialized).unwrap();
        assert!(restored.indexer_identity.is_none());
    }
    #[test]
    fn canonical_worker_profiles_normalize_descriptors_and_isolate_capabilities() {
        use crate::decision::{DECISION_WORKER_V1, DecisionExecution};
        fn card(value: serde_json::Value) -> ModelDeploymentCard {
            let mut card = ModelDeploymentCard::with_name_only("generic-model");
            card.model_input = ModelInput::Tokens;
            card.worker_type = Some(dynamo_router_protocol::worker_type::WorkerType::Aggregated);
            card.runtime_config.max_num_seqs = Some(16);
            card.runtime_config.data_parallel_size = 4;
            card.runtime_config
                .runtime_data
                .insert(DECISION_WORKER_V1.into(), value);
            card
        }
        let descriptor = serde_json::json!({"max_questions":8,"max_candidates":64,
            "question_types":["Predicate","Choice"],"measured_cache_reads":false,
            "prompt_format_version":1});
        for input in [ModelInput::Tokens, ModelInput::Text, ModelInput::Tensor] {
            let mut independent = card(descriptor.clone());
            independent.model_input = input;
            assert!(matches!(
                independent.decision_profile(),
                Some((DecisionExecution::WorkerCanonicalV1, _))
            ));
        }
        let object = card(descriptor.clone());
        let string = card(serde_json::json!(
            serde_json::to_string(&descriptor).unwrap()
        ));
        let (execution, caps) = object.decision_profile().unwrap();
        assert_eq!(execution, DecisionExecution::WorkerCanonicalV1);
        assert_eq!(caps.max_candidates, 64);
        assert!(caps.supports_choice && caps.supports_predicate && !caps.supports_score);
        assert!(!caps.measured_cache_reads);
        assert_eq!(object.mdcsum(), string.mdcsum());
        let mut reordered = descriptor.clone();
        reordered["question_types"] = serde_json::json!(["Choice", "Predicate"]);
        assert_eq!(object.mdcsum(), card(reordered).mdcsum());
        let mut smaller = descriptor.clone();
        smaller["max_candidates"] = serde_json::json!(2);
        assert_ne!(object.mdcsum(), card(smaller).mdcsum());
        for invalid in [
            serde_json::Value::Bool(true),
            serde_json::json!({}),
            {
                let mut value = descriptor.clone();
                value["max_questions"] = serde_json::json!(0);
                value
            },
            {
                let mut value = descriptor.clone();
                value["unknown_field"] = serde_json::json!(true);
                value
            },
        ] {
            assert!(card(invalid).decision_profile().is_none());
        }
        let mut ambiguous = card(descriptor);
        ambiguous
            .runtime_config
            .runtime_data
            .insert("sglang_systemone_serial_v1".into(), true.into());
        assert!(ambiguous.decision_profile().is_none());
    }
}
