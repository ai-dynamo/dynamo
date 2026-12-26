// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use dynamo_backend_common::{DynamoError, EngineConfig, LlmRegistration};
use dynamo_model_card::local_model::runtime_config::{TOKEN_BUDGET_RUNTIME_KEY, TokenBudget};
use serde::Deserialize;

/// Model identity and registration metadata for the TensorRT-LLM sidecar.
#[derive(Clone, Debug, Default)]
pub(crate) struct ConfiguredModel {
    /// HF repo name or local path used for tokenization and templates.
    pub source: String,
    /// Keep the combined model/tokenizer metadata alive while the worker serves it.
    pub metadata_directory: Option<Arc<tempfile::TempDir>>,
    /// Maximum sequence length (input + output), from the `--context-length`
    /// argument if it was supplied, else from a server `GetModelInfo` report,
    /// if known.
    pub context_length: Option<u32>,
    pub kv_cache_block_size: Option<u32>,
    pub total_kv_blocks: Option<u64>,
    pub max_num_seqs: Option<u64>,
    pub max_num_batched_tokens: Option<u64>,
    pub data_parallel_size: Option<u32>,
    pub data_parallel_start_rank: Option<u32>,
}

impl ConfiguredModel {
    pub(crate) fn resolve_source(
        &mut self,
        reported: Option<&prost_types_v14::Value>,
    ) -> Result<(), DynamoError> {
        use crate::client::{invalid_argument, protocol_error};
        if !self.source.is_empty() {
            tracing::info!(model_path = %self.source, "Using explicit TensorRT-LLM metadata source");
            if Path::new(&self.source).is_absolute() && !Path::new(&self.source).is_dir() {
                return Err(invalid_argument(format!(
                    "TensorRT-LLM metadata path {:?} is not a directory visible to the sidecar; mount it into runtime",
                    self.source
                )));
            }
            return Ok(());
        }
        let Some(prost_types_v14::Value {
            kind: Some(prost_types_v14::value::Kind::StructValue(fields)),
        }) = reported
        else {
            return Err(invalid_argument(
                "TensorRT-LLM does not report model metadata sources; supply --model-path or upgrade the engine",
            ));
        };
        let json = dynamo_backend_common::transport::struct_to_json_v14(
            fields.clone(),
            "TensorRT-LLM",
            "model metadata source",
        )?;
        let metadata: ModelSource = serde_json::from_value(json).map_err(|e| {
            protocol_error(format!("Invalid TensorRT-LLM model metadata source: {e}"))
        })?;
        if metadata.version != 1 {
            return Err(protocol_error(format!(
                "Unsupported TensorRT-LLM model metadata source version {}; supply --model-path or upgrade the sidecar",
                metadata.version
            )));
        }
        if let Some(reason) = metadata.unavailable_reason {
            return Err(invalid_argument(format!(
                "TensorRT-LLM cannot discover model metadata: {reason}; supply --model-path with matching artifacts"
            )));
        }
        let model_path = metadata_directory(metadata.model_path, "model_path")?;
        let tokenizer_path = metadata_directory(metadata.tokenizer_path, "tokenizer_path")?;
        let directory = tempfile::Builder::new()
            .prefix("dynamo-trtllm-metadata-")
            .tempdir()
            .map_err(|e| {
                invalid_argument(format!("Create TensorRT-LLM metadata directory: {e}"))
            })?;
        // Link only metadata, never engine weights. Tokenizer files override
        // model defaults without replacing model config or generation config.
        link_metadata(&model_path, directory.path(), false)?;
        link_metadata(&tokenizer_path, directory.path(), true)?;
        if let Some(template) = metadata.chat_template {
            let path = directory.path().join("chat_template.jinja");
            let stored_template = if path.is_file() {
                std::fs::read_to_string(&path).ok()
            } else {
                std::fs::read(directory.path().join("tokenizer_config.json"))
                    .ok()
                    .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
                    .and_then(|config| {
                        config
                            .get("chat_template")
                            .and_then(|t| t.as_str())
                            .map(str::to_owned)
                    })
            };
            // Preserve the original metadata layout/checksum when the loaded
            // template already matches. Materialize only an effective override.
            if stored_template.as_deref() != Some(&template) {
                if path.is_symlink() || path.exists() {
                    std::fs::remove_file(&path).map_err(|e| invalid_argument(e.to_string()))?;
                }
                std::fs::write(&path, template).map_err(|e| invalid_argument(e.to_string()))?;
            }
        }
        self.source = directory.path().to_string_lossy().into_owned();
        self.metadata_directory = Some(Arc::new(directory));
        tracing::info!(model_path = %model_path.display(), tokenizer_path = %tokenizer_path.display(),
            "Discovered TensorRT-LLM model metadata sources");
        Ok(())
    }

    pub(crate) fn engine_config(&self) -> EngineConfig {
        let mut runtime_data = HashMap::new();
        runtime_data.insert(
            "grpc_service".to_string(),
            serde_json::Value::String("openengine.v1.Inference".to_string()),
        );
        if let Some(combined_limit) = self.context_length {
            // TensorRT-LLM rejects prompt overflow but clamps oversized output budgets.
            let token_budget = TokenBudget {
                combined_limit,
                reject_prompt_overflow: true,
                reject_total_overflow: false,
            };
            runtime_data.insert(
                TOKEN_BUDGET_RUNTIME_KEY.to_string(),
                serde_json::to_value(token_budget).expect("token budget is serializable"),
            );
        }

        EngineConfig {
            model: self.source.clone(),
            served_model_name: None,
            model_aliases: Vec::new(),
            runtime_data,
            llm: Some(LlmRegistration {
                context_length: self.context_length,
                kv_cache_block_size: self.kv_cache_block_size,
                total_kv_blocks: self.total_kv_blocks_per_rank(),
                max_num_seqs: self.max_num_seqs,
                max_num_batched_tokens: self.max_num_batched_tokens,
                data_parallel_size: self.data_parallel_size,
                data_parallel_start_rank: self.data_parallel_start_rank,
                ..Default::default()
            }),
        }
    }

    pub(crate) fn data_parallel_size(&self) -> u32 {
        self.data_parallel_size.unwrap_or(1).max(1)
    }

    fn total_kv_blocks_per_rank(&self) -> Option<u64> {
        let total = self.total_kv_blocks.filter(|value| *value > 0)?;
        let ranks = u64::from(self.data_parallel_size());
        let per_rank = total / ranks;
        (per_rank > 0).then_some(per_rank)
    }
}

#[derive(Deserialize)]
struct ModelSource {
    version: u32,
    model_path: Option<PathBuf>,
    tokenizer_path: Option<PathBuf>,
    chat_template: Option<String>,
    unavailable_reason: Option<String>,
}

fn metadata_directory(path: Option<PathBuf>, field: &str) -> Result<PathBuf, DynamoError> {
    let path = path.ok_or_else(|| {
        crate::client::protocol_error(format!("TensorRT-LLM model metadata omitted {field}"))
    })?;
    if !path.is_absolute() || !path.is_dir() {
        return Err(crate::client::invalid_argument(format!(
            "TensorRT-LLM {field} {} is not an absolute directory visible to the sidecar; mount the engine metadata into runtime or supply --model-path with matching artifacts",
            path.display()
        )));
    }
    Ok(path)
}

fn link_metadata(source: &Path, destination: &Path, tokenizer: bool) -> Result<(), DynamoError> {
    let link = || -> std::io::Result<()> {
        for entry in std::fs::read_dir(source)? {
            let entry = entry?;
            let name = entry.file_name();
            let path = entry.path();
            let name_str = name.to_string_lossy();
            if !dynamo_model_card::local_model::is_metadata_file(&path)
                || (tokenizer
                    && matches!(name_str.as_ref(), "config.json" | "generation_config.json"))
            {
                continue;
            }
            let target = destination.join(&name);
            if target.is_symlink() || target.exists() {
                std::fs::remove_file(&target)?;
            }
            std::os::unix::fs::symlink(&path, target)?;
        }
        Ok(())
    };
    link().map_err(|e| {
        crate::client::invalid_argument(format!(
            "Read TensorRT-LLM metadata at {}: {e}",
            source.display()
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_backend_common::transport::json_to_struct_v14;
    use dynamo_model_card::model_card::ModelDeploymentCard;

    /// Identical default artifacts must register in the same model cohort
    /// whether selected explicitly or through engine discovery.
    #[test]
    fn discovered_metadata_preserves_model_card_and_siblings() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("config.json"),
            r#"{"model_type":"qwen3","vocab_size":3,"eos_token_id":2,"max_position_embeddings":128}"#).unwrap();
        std::fs::write(directory.path().join("tokenizer.json"), "{}").unwrap();
        std::fs::write(directory.path().join("LICENSE"), "model-license").unwrap();
        std::fs::write(directory.path().join("model.safetensors"), "weights").unwrap();
        std::fs::write(
            directory.path().join("tokenizer_config.json"),
            r#"{"chat_template":"{{ messages }}","model_max_length":128}"#,
        )
        .unwrap();
        let reported = prost_types_v14::Value {
            kind: Some(prost_types_v14::value::Kind::StructValue(
                json_to_struct_v14(
                    serde_json::json!({
                        "version": 1, "model_path": directory.path(),
                        "tokenizer_path": directory.path(), "chat_template": "{{ messages }}",
                    }),
                    "model source",
                )
                .unwrap(),
            )),
        };
        let mut model = ConfiguredModel::default();
        model.resolve_source(Some(&reported)).unwrap();
        assert_eq!(
            std::fs::read_to_string(Path::new(&model.source).join("LICENSE")).unwrap(),
            "model-license"
        );
        assert!(!Path::new(&model.source).join("model.safetensors").exists());
        let mut automatic = ModelDeploymentCard::load_from_disk(&model.source, None).unwrap();
        let mut explicit = ModelDeploymentCard::load_from_disk(directory.path(), None).unwrap();
        automatic.set_name("same-public-model");
        explicit.set_name("same-public-model");
        assert_eq!(automatic.mdcsum(), explicit.mdcsum());
    }
}
