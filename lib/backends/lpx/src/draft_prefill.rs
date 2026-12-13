// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The registration of a draft prefill server in disaggregated speculative
//! decoding.
//!
//! A draft prefill server computes the draft state of a prompt for a draft
//! decoder. The draft decoder sends the prompt to it; Dynamo sends it no
//! request. Dynamo only selects the server for each session, with KV-aware
//! routing in the KV index of the draft model.
//!
//! [`DraftPrefillEngine`] makes that selection possible. It registers one
//! server as a prefill worker of the draft model, and publishes the base URL
//! of the server in the model card. The frontend gives the URL of the
//! selected server to the session adapter, and the session adapter gives it
//! to the draft decoder. The `Worker` reads the KV events of the server from
//! its ZMQ endpoint and publishes them for this worker, as it does for each
//! engine that has a ZMQ source.
//!
//! The engine runs in the Pod of its server. The URL thus has the address of
//! the Pod, and the ZMQ endpoint is on the loopback address.

use std::collections::HashMap;

use async_trait::async_trait;
use dynamo_backend_common::error::invalid_argument;
use dynamo_backend_common::{
    DisaggregationMode, DynamoError, EngineConfig, GenerateContext, KvEventSource, LLMEngine,
    LLMEngineOutput, LlmRegistration, PreprocessedRequest, WorkerConfig,
};
use dynamo_runtime::metrics::prometheus_names::labels;
use futures::stream::BoxStream;
use serde_json::json;

use crate::draft_session::{BLOCK_KEY, BLOCK_VERSION, DRAFT_ROLE, MODEL_ROLE_KEY};

/// What [`DraftPrefillEngine::new`] needs to register one draft prefill
/// server.
#[derive(Clone, Debug)]
pub struct DraftPrefillOptions {
    /// The name of the draft model. The server registers as a prefill worker
    /// of this model.
    pub served_model_name: String,
    /// Hugging Face model ID or local path for the tokenizer and the chat
    /// template of the model card. Without it, the card has the name only.
    pub model_path: Option<String>,
    /// The base URL of the server: scheme, address and port, no path. The
    /// draft decoder and the session adapter must reach the address.
    pub server_url: String,
    /// The ZMQ endpoint on which the server publishes its KV events.
    pub kv_events_endpoint: String,
    /// The ZMQ topic of the KV events. An empty topic gets all events.
    pub kv_events_topic: String,
    /// The number of tokens in one KV block of the server.
    pub kv_cache_block_size: u32,
    /// The caller's worker settings. [`DraftPrefillEngine::new`] sets the
    /// prefill role and its component, the model names, and the metrics
    /// labels, and turns KV routing on.
    pub worker: WorkerConfig,
}

/// An [`LLMEngine`] that registers a draft prefill server and serves no
/// request.
pub struct DraftPrefillEngine {
    engine_config: EngineConfig,
    kv_events_endpoint: String,
    kv_events_topic: String,
}

impl DraftPrefillEngine {
    /// The engine and the worker configuration that registers it.
    pub fn new(options: DraftPrefillOptions) -> Result<(Self, WorkerConfig), DynamoError> {
        let name = options.served_model_name.trim().to_owned();
        if name.is_empty() {
            return Err(invalid_argument(
                "a draft prefill worker needs the name of the draft model",
            ));
        }
        if options.kv_cache_block_size == 0 {
            return Err(invalid_argument(
                "a draft prefill worker needs a KV block size that is not 0",
            ));
        }
        let block = json!({
            "version": BLOCK_VERSION,
            "url": options.server_url,
        });
        let engine_config = EngineConfig {
            model: name.clone(),
            served_model_name: Some(name.clone()),
            runtime_data: HashMap::from([
                (MODEL_ROLE_KEY.to_string(), json!(DRAFT_ROLE)),
                (BLOCK_KEY.to_string(), block),
            ]),
            llm: Some(LlmRegistration {
                kv_cache_block_size: Some(options.kv_cache_block_size),
                ..Default::default()
            }),
            ..Default::default()
        };
        let mode = DisaggregationMode::Prefill;
        let worker = options.worker;
        let worker_config = WorkerConfig {
            component: mode.registration_component(&worker.component).to_string(),
            model_name: options.model_path.unwrap_or_default(),
            served_model_name: Some(name.clone()),
            disaggregation_mode: mode,
            enable_kv_routing: true,
            route_to_encoder: false,
            metrics_labels: [labels::MODEL, labels::MODEL_NAME]
                .map(|label| (label.to_string(), name.clone()))
                .into(),
            ..worker
        };
        let engine = Self {
            engine_config,
            kv_events_endpoint: options.kv_events_endpoint,
            kv_events_topic: options.kv_events_topic,
        };
        Ok((engine, worker_config))
    }
}

#[async_trait]
impl LLMEngine for DraftPrefillEngine {
    async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
        Ok(self.engine_config.clone())
    }

    async fn generate(
        &self,
        _request: PreprocessedRequest,
        _ctx: GenerateContext,
    ) -> Result<BoxStream<'static, Result<LLMEngineOutput, DynamoError>>, DynamoError> {
        Err(invalid_argument(
            "a draft prefill worker serves no request; the draft decoder sends the prompt to \
             the draft prefill server",
        ))
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        Ok(())
    }

    /// The worker has no KV transfer, thus a shutdown does not wait for one.
    async fn is_quiescent(&self) -> Result<Option<bool>, DynamoError> {
        Ok(Some(true))
    }

    /// The KV events of the draft prefill server, which has one rank.
    async fn kv_event_sources(&self) -> Result<Vec<KvEventSource>, DynamoError> {
        Ok(vec![KvEventSource::Zmq {
            endpoint: self.kv_events_endpoint.clone(),
            topic: self.kv_events_topic.clone(),
            dp_rank: 0,
            image_token_id: None,
            heartbeat_timeout: None,
            idempotent_stores: false,
        }])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn registers_a_prefill_worker_with_the_kv_events_of_its_server() {
        let options = DraftPrefillOptions {
            served_model_name: "target-draft".to_string(),
            model_path: None,
            server_url: "http://192.0.2.7:18481".to_string(),
            kv_events_endpoint: "tcp://127.0.0.1:5557".to_string(),
            kv_events_topic: String::new(),
            kv_cache_block_size: 32,
            worker: WorkerConfig {
                component: "configured".to_string(),
                ..Default::default()
            },
        };
        let (engine, worker) = DraftPrefillEngine::new(options).unwrap();
        assert!(worker.disaggregation_mode.is_prefill());
        assert_eq!(worker.component, "prefill");
        assert_eq!(worker.model_name, "");
        assert_eq!(worker.served_model_name.as_deref(), Some("target-draft"));
        assert!(worker.enable_kv_routing);

        let config = engine.start(0).await.unwrap();
        assert_eq!(config.model, "target-draft");
        assert_eq!(config.llm.unwrap().kv_cache_block_size, Some(32));
        assert_eq!(
            json!(config.runtime_data),
            json!({
                "model_role": "draft",
                "disagg_spec_decode": {"version": 1, "url": "http://192.0.2.7:18481"},
            })
        );

        let sources = engine.kv_event_sources().await.unwrap();
        assert!(matches!(
            sources.as_slice(),
            [KvEventSource::Zmq { endpoint, topic, dp_rank: 0, .. }]
                if endpoint == "tcp://127.0.0.1:5557" && topic.is_empty()
        ));

        let ctx = dynamo_backend_common::testing::mock_context();
        let request = PreprocessedRequest::builder()
            .model("target-draft".to_string())
            .token_ids(vec![1])
            .stop_conditions(Default::default())
            .sampling_options(Default::default())
            .output_options(Default::default())
            .build()
            .expect("request");
        let refusal = engine
            .generate(request, GenerateContext::new(ctx, None))
            .await
            .err()
            .expect("a draft prefill worker serves no request");
        assert!(
            refusal.to_string().contains("serves no request"),
            "{refusal}"
        );
        assert_eq!(engine.is_quiescent().await.unwrap(), Some(true));
    }
}
