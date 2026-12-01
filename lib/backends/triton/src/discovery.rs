// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeSet;
use std::sync::Arc;

use anyhow::{Context, ensure};
use dynamo_backend_common::{DisaggregationMode, ModelInput, RawEngine, WorkerConfig};
use dynamo_llm::grpc::service::kserve::inference;
use dynamo_model_card::tensor_model::TensorModelConfig;
use prost::Message;
use sha2::{Digest, Sha256};

use crate::client::TritonClient;
use crate::engine::{Task, TritonEngineOptions, TritonModelEngine};
use crate::pooling::{Classify, Embeddings, TextEngine, TextModel, TextTask};

/// Connect to Triton, find the models to serve, and build one engine per model with the worker settings that serve it.
///
/// Waits for every enabled transport to become ready, up to `transport.startup_deadline`.
/// Fails when Triton has no model to serve, or when a named model is decoupled or does not fit its classify or embeddings task.
pub async fn connect(
    options: TritonEngineOptions,
) -> anyhow::Result<Vec<(Arc<dyn RawEngine>, WorkerConfig)>> {
    options.validate()?;
    tracing::info!(
        grpc_endpoint = options
            .grpc_endpoint
            .as_ref()
            .map_or("disabled", |endpoint| endpoint.as_str()),
        http_endpoint = options
            .http_endpoint
            .as_ref()
            .map_or("disabled", |endpoint| endpoint.as_str()),
        "Registered Triton Server endpoints: "
    );
    let client = TritonClient::connect(
        options.grpc_endpoint.as_ref(),
        options.http_endpoint.as_ref(),
        options.transport,
    )
    .await?;
    tracing::info!(protocols = ?client.protocols(), "Connected to Triton");
    let models = discover_models(&options, &client).await?;
    ensure!(!models.is_empty(), "Triton has no ready models to register");

    let mut configs = Vec::with_capacity(models.len());
    for model in models {
        let config = client.model_config(&model).await?;
        let named =
            options.model_names.contains(&model) || options.text_models().any(|m| *m == model);
        if !serves_model(&model, is_decoupled(&config), named)? {
            continue;
        }
        configs.push((model, config));
    }
    ensure!(
        !configs.is_empty(),
        "Triton has no models to register: every ready model is decoupled"
    );

    let mut engines = Vec::with_capacity(configs.len());
    let (mut tensor_models, mut classify_models, mut embeddings_models) = (0usize, 0usize, 0usize);
    for (model, config) in configs {
        let task = options.task(&model);
        *match task {
            Task::Tensor => &mut tensor_models,
            Task::Classify => &mut classify_models,
            Task::Embeddings => &mut embeddings_models,
        } += 1;
        tracing::info!(
            model,
            task = task.as_str(),
            frontend_endpoint = match task {
                Task::Tensor => "KServe tensor inference",
                Task::Classify => Classify::ENDPOINT,
                Task::Embeddings => Embeddings::ENDPOINT,
            },
            "Registering Triton model"
        );
        let (engine, model_input, endpoint_types): (Arc<dyn RawEngine>, _, _) = match task {
            Task::Tensor => {
                let tensor_model_config = TensorModelConfig {
                    name: model.clone(),
                    inputs: Vec::new(),
                    outputs: Vec::new(),
                    triton_model_config: Some(config.encode_to_vec()),
                };
                let engine =
                    TritonModelEngine::new(model.clone(), client.clone(), tensor_model_config);
                (Arc::new(engine), ModelInput::Tensor, "tensor")
            }
            Task::Classify => (
                text_engine(Classify::default(), &model, &config, &client)?,
                ModelInput::Text,
                "classify",
            ),
            Task::Embeddings => (
                text_engine(Embeddings, &model, &config, &client)?,
                ModelInput::Text,
                "embedding",
            ),
        };
        let worker_config = WorkerConfig {
            endpoint: endpoint_slug(&model),
            model_name: String::new(),
            served_model_name: Some(model.clone()),
            model_input,
            endpoint_types: endpoint_types.to_string(),
            enable_local_indexer: false,
            enable_kv_routing: false,
            disaggregation_mode: DisaggregationMode::Aggregated,
            metrics_labels: vec![("model".to_string(), model.clone())],
            ..options.worker.clone()
        };
        engines.push((engine, worker_config));
    }

    tracing::info!(
        model_count = engines.len(),
        tensor_models,
        classify_models,
        embeddings_models,
        "Triton sidecar models registered"
    );
    Ok(engines)
}

/// Whether Triton streams a model's responses (decoupled transaction policy).
fn is_decoupled(config: &inference::ModelConfig) -> bool {
    config
        .model_transaction_policy
        .as_ref()
        .is_some_and(|policy| policy.decoupled)
}

/// Decide whether to register a model.
///
/// The sidecar sends unary inference requests, which Triton rejects for decoupled models.
/// A decoupled model named on the command line is an error; one found by auto-discovery is skipped with a warning.
fn serves_model(model: &str, decoupled: bool, named: bool) -> anyhow::Result<bool> {
    if !decoupled {
        return Ok(true);
    }
    ensure!(
        !named,
        "Triton model '{model}' is decoupled, and the sidecar only supports unary inference; \
         remove it from --export, --classify, and --embeddings"
    );
    tracing::warn!(
        model,
        "Skipping decoupled Triton model; unary inference is not supported"
    );
    Ok(false)
}

fn text_engine<T: TextTask>(
    task: T,
    model: &str,
    config: &inference::ModelConfig,
    client: &TritonClient,
) -> anyhow::Result<Arc<dyn RawEngine>> {
    let model = TextModel::new::<T>(model, config, client.clone())?;
    Ok(Arc::new(TextEngine::new(task, model)))
}

/// Models to register: the `--export`, `--classify`, and `--embeddings` models when any is given, or else every ready model in Triton.
///
/// Naming a classify or embeddings model without `--export` registers only the named models, so unnamed ensemble steps do not become public tensor endpoints.
async fn discover_models(
    options: &TritonEngineOptions,
    client: &TritonClient,
) -> anyhow::Result<Vec<String>> {
    if !options.model_names.is_empty() {
        return Ok(named_models(options));
    }

    let models = client
        .ready_models()
        .await
        .context("query Triton repository index")?;
    tracing::info!(?models, "Discovered ready Triton models");
    for model in options.text_models() {
        ensure!(
            models.contains(model),
            "Triton model '{model}' passed to {} is not ready; ready models: {models:?}",
            match options.task(model) {
                Task::Classify => "--classify",
                _ => "--embeddings",
            }
        );
    }
    if options.text_models().next().is_some() {
        return Ok(named_models(options));
    }
    Ok(models)
}

/// The sorted, de-duplicated union of the `--export`, `--classify`, and `--embeddings` models.
fn named_models(options: &TritonEngineOptions) -> Vec<String> {
    let models: Vec<String> = options
        .model_names
        .iter()
        .chain(options.text_models())
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    tracing::info!(
        ?models,
        "Using Triton models from --export, --classify, and --embeddings"
    );
    models
}

fn endpoint_slug(model: &str) -> String {
    let safe: String = model
        .chars()
        .map(|character| {
            let character = character.to_ascii_lowercase();
            if character.is_ascii_lowercase()
                || character.is_ascii_digit()
                || matches!(character, '-' | '_')
            {
                character
            } else {
                '_'
            }
        })
        .collect();
    let digest = Sha256::digest(model.as_bytes());
    format!(
        "{safe}_{:08x}",
        u32::from_be_bytes(digest[..4].try_into().unwrap())
    )
}

#[cfg(test)]
mod tests {
    use super::{discover_models, endpoint_slug, is_decoupled, serves_model};
    use crate::client::TritonClient;
    use crate::engine::TritonEngineOptions;
    use crate::http::tests::{Reply, triton};
    use dynamo_llm::grpc::service::kserve::inference;
    use serde_json::json;

    /// Options naming models as the sidecar's `--export`, `--classify`, and `--embeddings` flags do.
    fn options(models: &[&str]) -> TritonEngineOptions {
        let mut options = TritonEngineOptions::default();
        for pair in models.chunks(2) {
            let names = match pair[0] {
                "--export" => &mut options.model_names,
                "--classify" => &mut options.classify_models,
                "--embeddings" => &mut options.embeddings_models,
                flag => panic!("unknown flag {flag}"),
            };
            names.push(pair[1].to_string());
        }
        options
    }

    #[tokio::test]
    async fn named_models_skip_the_repository_index() {
        // A client without transports panics if discovery reaches Triton.
        let client = TritonClient::for_tests();
        let models = discover_models(
            &options(&[
                "--export",
                "b",
                "--export",
                "a",
                "--classify",
                "c",
                "--embeddings",
                "a",
            ]),
            &client,
        )
        .await
        .unwrap();
        assert_eq!(models, ["a", "b", "c"]);
    }

    #[tokio::test]
    async fn discovers_ready_models_and_checks_text_models() {
        let index = || {
            Reply::json(
                "200 OK",
                json!([
                    {"name": "tokenizer", "state": "READY"},
                    {"name": "classifier", "state": "READY"},
                    {"name": "encoder", "state": "READY"},
                    {"name": "missing", "state": "UNAVAILABLE"},
                ]),
            )
        };
        let (client, server) = triton(vec![index(), index(), index(), index()]).await;

        // Without named models, every ready model is registered.
        let models = discover_models(&options(&[]), &client).await.unwrap();
        assert_eq!(models, ["classifier", "encoder", "tokenizer"]);

        // Naming a text model registers only it, so ensemble steps are not exposed as tensor models.
        let models = discover_models(&options(&["--classify", "classifier"]), &client)
            .await
            .unwrap();
        assert_eq!(models, ["classifier"]);

        for flag in ["--classify", "--embeddings"] {
            let error = discover_models(&options(&[flag, "missing"]), &client)
                .await
                .unwrap_err();
            let error = format!("{error:#}");
            assert!(
                error.contains(&format!("'missing' passed to {flag} is not ready")),
                "{error}"
            );
            assert!(
                error.contains(r#"["classifier", "encoder", "tokenizer"]"#),
                "{error}"
            );
        }
        server.await.unwrap();
    }

    #[test]
    fn decoupled_models_are_skipped_or_rejected() {
        assert!(serves_model("m", false, true).unwrap());
        assert!(serves_model("m", false, false).unwrap());
        assert!(!serves_model("m", true, false).unwrap());
        let error = serves_model("m", true, true).unwrap_err().to_string();
        assert!(error.contains("'m' is decoupled"), "{error}");
    }

    #[test]
    fn detects_decoupled_transaction_policy() {
        let mut config = inference::ModelConfig::default();
        assert!(!is_decoupled(&config));
        config.model_transaction_policy =
            Some(inference::ModelTransactionPolicy { decoupled: true });
        assert!(is_decoupled(&config));
    }

    #[test]
    fn endpoint_slug_is_safe_and_unique() {
        let short = endpoint_slug("NOP_TYPE_BOOL_-1,-1");
        let long = endpoint_slug("NOP_TYPE_BOOL_-1,-1,-1");
        assert!(
            short
                .chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_')
        );
        assert_ne!(short, long);
        assert!(!long.starts_with(&short));
    }
}
