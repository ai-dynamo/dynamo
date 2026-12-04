// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The draft role of an LPX mesh in speculative decoding.
//!
//! A verifier engine opens a draft session on the mesh and exchanges tokens
//! with it directly. In this role the mesh has no OpenEngine server, and
//! Dynamo sends it no request. [`DraftEngine`] registers the mesh as a draft
//! worker and publishes the endpoints that a verifier connects to. The
//! frontend's draft router then selects a draft for each request and names it
//! to the verifier.

use std::collections::HashMap;

use async_trait::async_trait;
use dynamo_backend_common::{
    DRAFT_ENDPOINT_RUNTIME_KEY, DraftEndpoint, DynamoError, EngineConfig, GenerateContext,
    LLMEngine, LLMEngineOutput, ModelInput, PreprocessedRequest, WorkerConfig,
};
use futures::stream::BoxStream;

use crate::client::invalid_argument;

/// What [`DraftEngine::new`] needs to register a mesh as a draft worker.
#[derive(Clone, Debug)]
pub struct DraftEngineOptions {
    /// The model that the verifiers of this draft serve. The frontend pairs a
    /// draft with the verifiers that registered this name in its namespace.
    pub served_model_name: String,
    /// Where a verifier reaches the mesh.
    pub endpoint: DraftEndpoint,
    /// The caller's worker settings. `disaggregation_mode` must be draft.
    /// [`DraftEngine::new`] replaces `component` with the draft role's, sets
    /// `served_model_name`, clears `model_name` (a draft has no tokenizer of
    /// its own to publish) and turns KV routing off.
    pub worker: WorkerConfig,
}

impl DraftEngineOptions {
    /// Rejects settings that cannot describe a draft worker.
    pub fn validate(&self) -> Result<(), DynamoError> {
        if !self.worker.disaggregation_mode.is_draft() {
            return Err(invalid_argument(format!(
                "a draft worker needs --disaggregation-mode draft; got '{}'",
                self.worker.disaggregation_mode
            )));
        }
        if self.served_model_name.trim().is_empty() {
            return Err(invalid_argument(
                "a draft worker needs the served model name of its verifiers",
            ));
        }
        for (name, endpoint) in [
            ("session", &self.endpoint.session_endpoint),
            ("transport", &self.endpoint.transport_endpoint),
        ] {
            let port = endpoint
                .rsplit_once(':')
                .filter(|(host, _)| !host.is_empty())
                .and_then(|(_, port)| port.parse::<u16>().ok());
            if port.is_none_or(|port| port == 0) {
                return Err(invalid_argument(format!(
                    "draft {name} endpoint '{endpoint}' is not host:port"
                )));
            }
        }
        Ok(())
    }
}

/// An [`LLMEngine`] that serves the draft role: it publishes a
/// [`DraftEndpoint`] and refuses every request.
pub struct DraftEngine {
    engine_config: EngineConfig,
}

impl DraftEngine {
    /// The engine and the worker configuration that registers it.
    pub fn new(options: DraftEngineOptions) -> Result<(Self, WorkerConfig), DynamoError> {
        options.validate()?;
        let DraftEngineOptions {
            served_model_name,
            endpoint,
            worker,
        } = options;
        let runtime_data = HashMap::from([(
            DRAFT_ENDPOINT_RUNTIME_KEY.to_string(),
            serde_json::to_value(&endpoint).expect("a draft endpoint is serializable"),
        )]);
        let engine_config = EngineConfig {
            model: served_model_name.clone(),
            served_model_name: Some(served_model_name.clone()),
            runtime_data,
            ..EngineConfig::default()
        };
        let config = WorkerConfig {
            component: worker
                .disaggregation_mode
                .registration_component(&worker.component)
                .to_string(),
            model_name: String::new(),
            served_model_name: Some(served_model_name),
            model_input: ModelInput::Tokens,
            enable_kv_routing: false,
            enable_local_indexer: false,
            ..worker
        };
        tracing::info!(
            session_endpoint = %endpoint.session_endpoint,
            transport_endpoint = %endpoint.transport_endpoint,
            "Registering a draft worker"
        );
        Ok((Self { engine_config }, config))
    }
}

#[async_trait]
impl LLMEngine for DraftEngine {
    fn serves_draft_role(&self) -> bool {
        true
    }

    async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
        Ok(self.engine_config.clone())
    }

    async fn generate(
        &self,
        _request: PreprocessedRequest,
        _ctx: GenerateContext,
    ) -> Result<BoxStream<'static, Result<LLMEngineOutput, DynamoError>>, DynamoError> {
        Err(invalid_argument(
            "a draft worker takes no requests; its verifier opens the draft session",
        ))
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use dynamo_backend_common::DisaggregationMode;

    use super::*;

    fn options() -> DraftEngineOptions {
        DraftEngineOptions {
            served_model_name: "verifier-model".to_string(),
            endpoint: DraftEndpoint {
                session_endpoint: "10.0.0.9:49121".to_string(),
                transport_endpoint: "10.0.0.9:49120".to_string(),
            },
            worker: WorkerConfig {
                namespace: "test-namespace".to_string(),
                component: "configured-component".to_string(),
                model_name: "ignored".to_string(),
                disaggregation_mode: DisaggregationMode::Draft,
                ..WorkerConfig::default()
            },
        }
    }

    #[tokio::test]
    async fn registers_under_the_draft_component_and_publishes_its_endpoints() {
        let (engine, config) = DraftEngine::new(options()).unwrap();
        assert!(engine.serves_draft_role());
        assert_eq!(config.component, "draft");
        assert_eq!(config.model_name, "");
        assert_eq!(config.served_model_name.as_deref(), Some("verifier-model"));
        assert!(!config.enable_kv_routing);

        let engine_config = engine.start(1).await.unwrap();
        assert_eq!(engine_config.model, "verifier-model");
        assert!(engine_config.llm.is_none());
        assert_eq!(
            engine_config.runtime_data[DRAFT_ENDPOINT_RUNTIME_KEY],
            serde_json::json!({
                "session_endpoint": "10.0.0.9:49121",
                "transport_endpoint": "10.0.0.9:49120",
            })
        );
    }

    #[test]
    fn rejects_settings_that_do_not_describe_a_draft() {
        let mut not_draft = options();
        not_draft.worker.disaggregation_mode = DisaggregationMode::Decode;
        let mut unnamed = options();
        unnamed.served_model_name = " ".to_string();
        let mut no_port = options();
        no_port.endpoint.session_endpoint = "10.0.0.9".to_string();
        let mut no_host = options();
        no_host.endpoint.transport_endpoint = ":49120".to_string();
        for (options, expected) in [
            (not_draft, "--disaggregation-mode draft"),
            (unnamed, "served model name"),
            (no_port, "draft session endpoint '10.0.0.9'"),
            (no_host, "draft transport endpoint ':49120'"),
        ] {
            let error = options.validate().unwrap_err().to_string();
            assert!(error.contains(expected), "{error}");
        }
    }
}
