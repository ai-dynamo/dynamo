// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An entry: one model on one payload, with its description and its optional parts.

use std::collections::HashMap;
use std::sync::Arc;

use tokio::sync::watch;

use dynamo_model_card::local_model::runtime_config::StructuralTagConfig;

use super::payload::Tokens;
use super::serving::Serving;
use crate::disagg::DisaggregationMode;
use crate::engine::{KvEventSource, PreprocessedRequest};

/// One model on one payload. A connection lists its entries, and the host makes one model card
/// for each.
///
/// The optional parts are data: an engine gives only what it has. A part that is absent turns
/// its Dynamo function off, and the host says so in its capability report.
#[non_exhaustive]
pub struct Entry {
    /// The data of the model card.
    pub description: Description,
    /// The serving object. Its payload sets what one item of a call is.
    pub serving: EntryServing,
    /// Whether the entry takes new work. False is a hold: the host places no new call on the
    /// entry, and open calls continue. The host follows a change after a short time, so a
    /// call that a router placed before the change can still arrive. No signal means that the
    /// entry is always ready.
    pub readiness: Option<watch::Receiver<bool>>,
    /// The sources of the KV events of the engine, one for each data-parallel rank. With none,
    /// KV-aware routing is off for the entry.
    pub kv_events: Vec<KvEventSource>,
    /// The call that the host sends when the entry has no traffic. The sidecar host sends a
    /// probe only when the health checks of the runtime are on, and a payload that the operator
    /// sets comes first. The direct host sends no probe.
    pub canary: Option<Canary>,
}

impl Entry {
    /// An entry with no optional part: always ready, no KV events, no canary.
    pub fn new(description: Description, serving: EntryServing) -> Self {
        Self {
            description,
            serving,
            readiness: None,
            kv_events: Vec::new(),
            canary: None,
        }
    }

    pub fn with_readiness(mut self, readiness: watch::Receiver<bool>) -> Self {
        self.readiness = Some(readiness);
        self
    }

    pub fn with_kv_events(mut self, kv_events: Vec<KvEventSource>) -> Self {
        self.kv_events = kv_events;
        self
    }

    pub fn with_canary(mut self, canary: Canary) -> Self {
        self.canary = Some(canary);
        self
    }

    /// The name of the payload of the entry, for logs and reports.
    pub fn payload_name(&self) -> &'static str {
        self.serving.payload_name()
    }
}

/// The serving object of an entry: one of the payloads.
#[derive(Clone)]
#[non_exhaustive]
pub enum EntryServing {
    /// Dynamo reads the token IDs.
    Tokens(Arc<dyn Serving<Tokens>>),
}

impl EntryServing {
    /// The name of the payload, for logs and reports.
    pub fn payload_name(&self) -> &'static str {
        match self {
            EntryServing::Tokens(_) => "tokens",
        }
    }
}

/// Which requests of a token entry with the encode role release a resource and run no
/// inference: the release of an earlier encode. The host asks the rule only for a request with
/// the release mark of an encoder result. The admission gate of the sidecar host passes them
/// when it is full.
pub type ReleaseRule = Arc<dyn Fn(&PreprocessedRequest) -> bool + Send + Sync + 'static>;

/// The data of the model card of an entry: the facts of the engine only.
///
/// The operator's worker settings are in [`EngineTarget::worker`](super::EngineTarget::worker).
/// The host builds the settings that it registers the entry with from them and from these
/// facts, by one table. Each field says what no value means.
#[derive(Clone)]
#[non_exhaustive]
pub struct Description {
    /// The canonical model id, for example the name of a Hugging Face repository.
    pub model: String,
    /// The name that the engine gives for clients. A name that the operator set comes first,
    /// and with neither, clients use the model id.
    pub served_model_name: Option<String>,
    /// Other names that clients can use.
    pub model_aliases: Vec<String>,
    /// Data of the engine that the host copies into the runtime data of the card.
    pub runtime_data: HashMap<String, serde_json::Value>,
    /// The facts of a tokens entry.
    pub tokens: TokenDescription,
    /// Which requests are release requests. With none, no request is.
    pub release: Option<ReleaseRule>,
    /// The role that the engine serves. It replaces the role in the operator's settings. With
    /// none, the entry has the operator's role.
    pub role: Option<DisaggregationMode>,
    /// The name of the endpoint of the entry. Two entries of one connection need different
    /// names. With none, the entry has the operator's endpoint name.
    pub endpoint: Option<String>,
}

impl Description {
    /// A description with the model id and no other fact.
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            served_model_name: None,
            model_aliases: Vec::new(),
            runtime_data: HashMap::new(),
            tokens: TokenDescription::default(),
            release: None,
            role: None,
            endpoint: None,
        }
    }

    pub fn with_served_model_name(mut self, served_model_name: impl Into<String>) -> Self {
        self.served_model_name = Some(served_model_name.into());
        self
    }

    pub fn with_model_aliases(mut self, model_aliases: Vec<String>) -> Self {
        self.model_aliases = model_aliases;
        self
    }

    pub fn with_runtime_data(mut self, runtime_data: HashMap<String, serde_json::Value>) -> Self {
        self.runtime_data = runtime_data;
        self
    }

    pub fn with_tokens(mut self, tokens: TokenDescription) -> Self {
        self.tokens = tokens;
        self
    }

    pub fn with_release(mut self, release: ReleaseRule) -> Self {
        self.release = Some(release);
        self
    }

    pub fn with_role(mut self, role: DisaggregationMode) -> Self {
        self.role = Some(role);
        self
    }

    pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.endpoint = Some(endpoint.into());
        self
    }

    /// True if `request` is a release request of this entry.
    pub fn is_release(&self, request: &PreprocessedRequest) -> bool {
        self.release.as_ref().is_some_and(|rule| rule(request))
    }
}

impl std::fmt::Debug for Description {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Description")
            .field("model", &self.model)
            .field("served_model_name", &self.served_model_name)
            .field("model_aliases", &self.model_aliases)
            .field("runtime_data", &self.runtime_data)
            .field("tokens", &self.tokens)
            .field("has_release", &self.release.is_some())
            .field("role", &self.role)
            .field("endpoint", &self.endpoint)
            .finish()
    }
}

/// The facts of a tokens entry. A field with no value gets the default of the model card, for
/// example a KV block size of 16 tokens, and one data-parallel rank that starts at 0.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct TokenDescription {
    /// The longest context of the engine, in tokens.
    pub context_length: Option<u32>,
    /// The size of a KV block, in tokens. KV-aware routing needs it.
    pub kv_cache_block_size: Option<u32>,
    /// The number of KV blocks of the engine.
    pub total_kv_blocks: Option<u64>,
    /// The most sequences that the engine runs at the same time.
    pub max_num_seqs: Option<u64>,
    /// The most tokens that the engine processes in one batched step.
    pub max_num_batched_tokens: Option<u64>,
    /// The most LoRA adapters that the engine keeps on the GPU.
    pub max_gpu_lora_count: Option<u32>,
    /// The number of data-parallel ranks of the entry. One with no value.
    pub data_parallel_size: Option<u32>,
    /// The first data-parallel rank of the entry. Zero with no value.
    pub data_parallel_start_rank: Option<u32>,
    /// The engine sends KV events with bigram keys (EAGLE speculative decoding).
    pub enable_eagle: bool,
    /// The bootstrap host that a decode peer uses, for a prefill entry.
    pub bootstrap_host: Option<String>,
    /// The bootstrap port that a decode peer uses, for a prefill entry.
    pub bootstrap_port: Option<u16>,
    /// Where the host loads the tokenizer and the chat template from: a Hugging Face repository
    /// or a path. With none, the host loads them from the model id.
    pub tokenizer: Option<String>,
    /// The Dynamo tool-call parser for the model. A parser that the operator set comes first.
    /// With neither, the host parses no tool calls.
    pub tool_call_parser: Option<String>,
    /// The Dynamo reasoning parser for the model. A parser that the operator set comes first.
    /// With neither, the host parses no reasoning.
    pub reasoning_parser: Option<String>,
    /// How the host constrains structural tags in the output. With none, it does not.
    pub structural_tag: Option<StructuralTagConfig>,
}

/// The call that the host sends to an entry with no traffic, with the probe mark in the context
/// of the call.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Canary {
    /// The request of the call, as JSON. For a tokens entry it is a
    /// [`PreprocessedRequest`].
    pub request: serde_json::Value,
}

impl Canary {
    pub fn new(request: serde_json::Value) -> Self {
        Self { request }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_description_with_no_release_rule_has_no_release_request() {
        let request = PreprocessedRequest::builder()
            .model("model".to_string())
            .token_ids(vec![1])
            .stop_conditions(Default::default())
            .sampling_options(Default::default())
            .output_options(Default::default())
            .build()
            .unwrap();
        let description = Description::new("model");
        assert!(!description.is_release(&request));

        let description = description.with_release(Arc::new(|request: &PreprocessedRequest| {
            request.token_ids.as_slice() == [1]
        }));
        assert!(description.is_release(&request));
    }
}
