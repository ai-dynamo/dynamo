// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The model's sampling defaults. SGLang's OpenAI layer fills the sampling
//! fields a request omits from the model's `generation_config.json`
//! (`--sampling-defaults model`, SGLang's default), but native gRPC `Generate`
//! does not, so the engine fills them before it builds the request.

use std::path::{Path, PathBuf};

use dynamo_backend_common::SamplingOptions;
use serde::Deserialize;

/// The fields of SGLang's `ModelConfig.get_default_sampling_params`.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
pub(crate) struct ModelSamplingDefaults {
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i32>,
    min_p: Option<f32>,
    repetition_penalty: Option<f32>,
}

impl ModelSamplingDefaults {
    /// The defaults of the model SGLang reports at `model_path`: a local
    /// directory, or a model ID already in the local model cache. None when
    /// the model has no readable `generation_config.json`.
    pub(crate) fn load(model_path: &str) -> Self {
        let Some(dir) = model_dir(model_path) else {
            tracing::warn!(
                model_path,
                "model directory not found locally; requests that omit sampling parameters keep SGLang's neutral defaults"
            );
            return Self::default();
        };
        let path = dir.join("generation_config.json");
        let contents = match std::fs::read_to_string(&path) {
            Ok(contents) => contents,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Self::default(),
            Err(error) => {
                tracing::warn!(path = %path.display(), %error, "could not read the model's generation config");
                return Self::default();
            }
        };
        match Self::parse(&contents) {
            Ok(defaults) => {
                if defaults != Self::default() {
                    tracing::info!(?defaults, "using the model's default sampling parameters");
                }
                defaults
            }
            Err(error) => {
                tracing::warn!(path = %path.display(), %error, "could not parse the model's generation config");
                Self::default()
            }
        }
    }

    fn parse(generation_config: &str) -> serde_json::Result<Self> {
        serde_json::from_str(generation_config)
    }

    /// Fill each sampling field the request omits; a field it sets wins.
    pub(crate) fn apply(&self, options: &mut SamplingOptions) {
        options.temperature = options.temperature.or(self.temperature);
        options.top_p = options.top_p.or(self.top_p);
        options.top_k = options.top_k.or(self.top_k);
        options.min_p = options.min_p.or(self.min_p);
        options.repetition_penalty = options.repetition_penalty.or(self.repetition_penalty);
    }
}

fn model_dir(model_path: &str) -> Option<PathBuf> {
    let path = Path::new(model_path);
    if path.is_dir() {
        return Some(path.to_path_buf());
    }
    dynamo_model_card::hub::cached_model_dir_for(model_path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_only_the_sampling_fields_the_generation_config_sets() {
        let defaults = ModelSamplingDefaults::parse(
            r#"{"bos_token_id": 1, "eos_token_id": [2, 3], "do_sample": true,
                "temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_new_tokens": 64}"#,
        )
        .unwrap();
        assert_eq!(
            defaults,
            ModelSamplingDefaults {
                temperature: Some(0.6),
                top_p: Some(0.95),
                top_k: Some(20),
                ..Default::default()
            }
        );
    }

    #[test]
    fn null_fields_set_no_default() {
        let defaults =
            ModelSamplingDefaults::parse(r#"{"temperature": null, "min_p": 0.05}"#).unwrap();
        assert_eq!(
            defaults,
            ModelSamplingDefaults {
                min_p: Some(0.05),
                ..Default::default()
            }
        );
    }

    #[test]
    fn fills_omitted_fields_and_keeps_explicit_ones() {
        let defaults = ModelSamplingDefaults {
            temperature: Some(0.6),
            top_p: Some(0.95),
            top_k: Some(20),
            min_p: Some(0.05),
            repetition_penalty: Some(1.1),
        };
        let mut options = SamplingOptions {
            temperature: Some(0.0),
            top_k: Some(-1),
            ..Default::default()
        };
        defaults.apply(&mut options);
        assert_eq!(options.temperature, Some(0.0));
        assert_eq!(options.top_p, Some(0.95));
        assert_eq!(options.top_k, Some(-1));
        assert_eq!(options.min_p, Some(0.05));
        assert_eq!(options.repetition_penalty, Some(1.1));
    }

    #[test]
    fn loads_from_a_local_model_directory() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("generation_config.json"),
            r#"{"temperature": 0.7, "top_p": 0.8}"#,
        )
        .unwrap();
        let defaults = ModelSamplingDefaults::load(dir.path().to_str().unwrap());
        assert_eq!(
            defaults,
            ModelSamplingDefaults {
                temperature: Some(0.7),
                top_p: Some(0.8),
                ..Default::default()
            }
        );
    }

    #[test]
    fn a_model_without_generation_config_has_no_defaults() {
        let dir = tempfile::tempdir().unwrap();
        let defaults = ModelSamplingDefaults::load(dir.path().to_str().unwrap());
        assert_eq!(defaults, ModelSamplingDefaults::default());
    }
}
