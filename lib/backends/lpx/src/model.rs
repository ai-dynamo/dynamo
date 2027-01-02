// SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Checks that the OpenEngine server serves the expected role and a model the
//! sidecar can register, and maps what it reports onto Dynamo's registration.

use std::collections::HashMap;
use std::sync::Arc;

use dynamo_backend_common::{
    DisaggregationMode, DynamoError, EngineConfig, LlmRegistration, WorkerConfig,
};
use dynamo_model_card::local_model::runtime_config::TOOL_CALL_STRUCTURAL_TAG_REASONING_GATE_RUNTIME_KEY;
use dynamo_runtime::metrics::prometheus_names::labels;

use crate::client::{UNIDENTIFIED_PEER, invalid_argument, protocol_error};
use crate::engine::LpxEngineOptions;
use crate::{load, pb};

/// The OpenEngine contract revision this sidecar implements.
const CLIENT_REVISION: u32 = 1;

/// The engine's name in messages and as the gRPC peer: the name it reports,
/// or a neutral one when it reports none.
pub(crate) fn engine_label(engine_name: &str) -> &str {
    if engine_name.is_empty() {
        UNIDENTIFIED_PEER
    } else {
        engine_name
    }
}

/// What the sidecar learned from the engine at startup.
#[derive(Clone, Debug)]
pub(crate) struct DiscoveredEngine {
    /// The `ServerInfo.engine_name` the engine reports, trimmed. Any name is
    /// served; it only names the engine in logs and messages.
    pub(crate) engine_name: Arc<str>,
    /// Logged only. Never registered: WorkerSet admission compares model card
    /// checksums, and per-process values would split one deployment.
    pub(crate) engine_version: String,
    /// Logged only, for the same reason.
    pub(crate) instance_id: String,
    pub(crate) role: pb::EngineRole,
    pub(crate) served_model_name: String,
    pub(crate) served_model_aliases: Vec<String>,
    pub(crate) context_length: u32,
    pub(crate) supports_json_object: bool,
    pub(crate) supports_json_schema: bool,
    pub(crate) supports_structural_tag: bool,
    pub(crate) kv_block_size: Option<u32>,
    pub(crate) total_kv_blocks: Option<u64>,
    pub(crate) max_running_requests: Option<u64>,
    pub(crate) max_batched_tokens: Option<u64>,
    pub(crate) tool_call_parser: Option<String>,
    pub(crate) reasoning_parser: Option<String>,
    /// Whether only requests with the same `cache_salt` share prefix-cache
    /// entries. An engine that doesn't say so may ignore the salt.
    pub(crate) supports_cache_salt: bool,
    /// The engine's validated `GetLoad` answer at startup, when it reports
    /// load; the sidecar polls load only for such an engine.
    pub(crate) load: Option<pb::LoadInfo>,
}

impl DiscoveredEngine {
    /// Fails closed on any server this sidecar cannot serve correctly: an
    /// incompatible contract revision, the wrong role, or a model it cannot
    /// register.
    pub(crate) fn check(
        server: pb::ServerInfo,
        model: pb::ModelInfo,
        mode: DisaggregationMode,
    ) -> Result<Self, DynamoError> {
        let engine_name = server.engine_name.trim();
        let engine = engine_label(engine_name);
        if server.minimum_client_revision > CLIENT_REVISION {
            return Err(invalid_argument(format!(
                "{engine} requires OpenEngine client revision {} or newer; this sidecar \
                 implements revision {CLIENT_REVISION}",
                server.minimum_client_revision
            )));
        }

        let role =
            pb::EngineRole::try_from(server.engine_role).unwrap_or(pb::EngineRole::Unspecified);
        let expected = expected_role(mode)?;
        if role != expected {
            return Err(invalid_argument(format!(
                "{engine} reports engine_role {}, but --disaggregation-mode {mode} needs {}",
                role_name(role),
                role_name(expected)
            )));
        }

        let context_length = model
            .max_context_length
            .filter(|length| *length > 0)
            .ok_or_else(|| {
                invalid_argument(format!(
                    "{engine} reports no positive max_context_length; the worker has no context \
                     window to register"
                ))
            })?;
        let served_model_name = model.served_model_name.trim().to_owned();
        if served_model_name.is_empty() {
            return Err(invalid_argument(format!(
                "{engine} reports an empty served_model_name"
            )));
        }

        let generation = model.generation.unwrap_or_default();
        let supports = |mode| {
            generation.guided_decoding.as_ref().is_some_and(|guided| {
                guided.supported == Some(true)
                    && guided.modes().any(|advertised| advertised == mode)
            })
        };
        let capacity = server.capacity.unwrap_or_default();
        let kv_block_size = capacity.kv_block_size.filter(|size| *size > 0);
        Ok(Self {
            engine_name: engine_name.into(),
            engine_version: server.engine_version,
            instance_id: server.instance_id,
            role,
            served_model_name,
            served_model_aliases: model
                .served_model_aliases
                .into_iter()
                .map(|alias| alias.trim().to_owned())
                .filter(|alias| !alias.is_empty())
                .collect(),
            context_length,
            supports_json_object: supports(pb::GuidedDecodingMode::JsonObject),
            supports_json_schema: supports(pb::GuidedDecodingMode::JsonSchema),
            supports_structural_tag: supports(pb::GuidedDecodingMode::StructuralTag),
            kv_block_size,
            // Counted in `kv_block_size` blocks, so meaningless without one.
            total_kv_blocks: kv_block_size.and(capacity.total_kv_blocks.filter(|count| *count > 0)),
            max_running_requests: capacity.max_running_requests.filter(|count| *count > 0),
            max_batched_tokens: capacity.max_batched_tokens.filter(|count| *count > 0),
            tool_call_parser: non_empty(model.tool_call_parser),
            reasoning_parser: non_empty(model.reasoning_parser),
            supports_cache_salt: generation.supports_cache_salt.unwrap_or(false),
            load: None,
        })
    }

    /// Keeps the load the engine reports at startup. `None` means it does not
    /// implement `GetLoad`, and an answer without counters or ranks reports
    /// no load, as with the TensorRT-LLM sidecar. Load is counted in the
    /// capacity's KV blocks, so it needs a reported capacity.
    pub(crate) fn with_load(mut self, load: Option<pb::LoadInfo>) -> Result<Self, DynamoError> {
        let Some(load) = load.filter(|load| {
            load.used_kv_blocks.is_some()
                || load.total_kv_blocks.is_some()
                || !load.ranks.is_empty()
        }) else {
            return Ok(self);
        };
        let engine = engine_label(&self.engine_name);
        if self.total_kv_blocks.is_none() {
            return Err(protocol_error(
                engine,
                "load requires positive kv_block_size and total_kv_blocks",
            ));
        }
        load::snapshot(engine, load.clone())?;
        self.load = Some(load);
        Ok(self)
    }

    /// Checks the served model name the deployment expects, when it gives one,
    /// against the one the engine reports. The sidecar registers the engine's
    /// name, so a mismatch would serve the model under a name the deployment
    /// did not ask for.
    pub(crate) fn check_served_name(&self, expected: Option<&str>) -> Result<(), DynamoError> {
        let Some(expected) = expected.map(str::trim) else {
            return Ok(());
        };
        if expected == self.served_model_name {
            return Ok(());
        }
        Err(invalid_argument(format!(
            "{} reports served_model_name {:?}, but --served-model-name is {expected:?}",
            engine_label(&self.engine_name),
            self.served_model_name
        )))
    }

    /// The model is the served name too, so the worker's metrics carry it; the
    /// tokenizer source is `WorkerConfig.model_name`.
    pub(crate) fn engine_config(&self) -> EngineConfig {
        let mut runtime_data = HashMap::from([(
            "grpc_service".to_string(),
            serde_json::Value::String("openengine.v1.Inference".to_string()),
        )]);
        if self.supports_json_object || self.supports_json_schema || self.supports_structural_tag {
            // The mask applies to the first token, even when the chat prompt opens a thought.
            runtime_data.insert(
                TOOL_CALL_STRUCTURAL_TAG_REASONING_GATE_RUNTIME_KEY.to_owned(),
                serde_json::Value::Bool(false),
            );
        }
        EngineConfig {
            model: self.served_model_name.clone(),
            served_model_name: Some(self.served_model_name.clone()),
            model_aliases: self.served_model_aliases.clone(),
            runtime_data,
            llm: Some(LlmRegistration {
                context_length: Some(self.context_length),
                kv_cache_block_size: self.kv_block_size,
                total_kv_blocks: self.total_kv_blocks,
                max_num_seqs: self.max_running_requests,
                max_num_batched_tokens: self.max_batched_tokens,
                data_parallel_size: Some(1),
                ..Default::default()
            }),
        }
    }

    /// The model path stays the tokenizer source; the served name is left to
    /// `EngineConfig`, which carries the engine's, and labels the metrics.
    pub(crate) fn worker_config(&self, options: LpxEngineOptions) -> WorkerConfig {
        let base = options.worker;
        let mode = base.disaggregation_mode;
        WorkerConfig {
            // LPX serves aggregated and decode only (prefill and encode are
            // rejected at startup).
            component: mode.registration_component(&base.component).to_string(),
            model_name: options.model_path,
            served_model_name: None,
            // An explicit Dynamo parser wins over the one the engine advertises.
            tool_call_parser: base
                .tool_call_parser
                .or_else(|| self.tool_call_parser.clone()),
            reasoning_parser: base
                .reasoning_parser
                .or_else(|| self.reasoning_parser.clone()),
            // An LPX engine publishes no KV events and hosts no KV indexer, so
            // this starts only the router's load and first-token publishers.
            enable_kv_routing: self.load.is_some(),
            enable_local_indexer: false,
            route_to_encoder: false,
            metrics_labels: [labels::MODEL, labels::MODEL_NAME]
                .map(|label| (label.to_string(), self.served_model_name.clone()))
                .into(),
            ..base
        }
    }
}

/// The engine role a sidecar in `mode` serves; the LPX sidecar serves agg and
/// decode only.
pub(crate) fn expected_role(mode: DisaggregationMode) -> Result<pb::EngineRole, DynamoError> {
    match mode {
        DisaggregationMode::Aggregated => Ok(pb::EngineRole::Aggregated),
        DisaggregationMode::Decode => Ok(pb::EngineRole::Decode),
        DisaggregationMode::Prefill | DisaggregationMode::Encode => Err(invalid_argument(format!(
            "the LPX sidecar does not serve --disaggregation-mode {mode}"
        ))),
    }
}

pub(crate) fn role_name(role: pb::EngineRole) -> &'static str {
    match role {
        pb::EngineRole::Unspecified => "UNSPECIFIED",
        pb::EngineRole::Aggregated => "AGGREGATED",
        pb::EngineRole::Prefill => "PREFILL",
        pb::EngineRole::Decode => "DECODE",
        pb::EngineRole::Encoder => "ENCODER",
    }
}

fn non_empty(value: String) -> Option<String> {
    let value = value.trim();
    (!value.is_empty()).then(|| value.to_owned())
}
