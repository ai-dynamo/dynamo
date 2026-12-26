// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An entry: one model on one payload, with its description and its optional parts.

use std::collections::HashMap;
use std::sync::Arc;

use tokio::sync::watch;

use dynamo_model_card::local_model::runtime_config::StructuralTagConfig;
use dynamo_model_card::tensor_model::TensorModelConfig;

use super::parts::{Controls, LoadSource, LoraAdapter};
use super::payload::{Frame, FrameHead, Frames, Json, JsonHead, TokenHead, TokenInput, Tokens};
use super::serving::Serving;
use crate::disagg::DisaggregationMode;
use crate::engine::{KvEventSource, PreprocessedRequest};
use crate::error::{DynamoError, invalid_argument};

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
    /// entry, and open calls continue. A call of a session that is bound to the replica still
    /// reaches an entry on hold. The host follows a change after a short time, so a call that a
    /// router placed before the change can still arrive. No signal means that the entry is
    /// always ready.
    pub readiness: Option<watch::Receiver<bool>>,
    /// The LoRA adapters that the engine has now. The host publishes one model card for each,
    /// under the entry, and a change of the list stops no call. With none, no adapter has a
    /// card. A host that does not serve the list drops it, so send with `send_replace`, which
    /// works with no receiver.
    pub loras: Option<watch::Receiver<Vec<LoraAdapter>>>,
    /// The sources of the KV events of the engine, one for each data-parallel rank. With none,
    /// KV-aware routing is off for the entry.
    pub kv_events: Vec<KvEventSource>,
    /// The load that the engine reports. With none, the host counts the calls in flight.
    pub load: Option<LoadSource>,
    /// The controls and the updates of the engine. The host serves a route for each and owns
    /// the order of a hold. With none, the entry has no control route.
    pub controls: Option<Controls>,
    /// The call that the host sends through `call`, with the probe mark in the context, when
    /// the entry has no traffic. Its payload is the payload of the entry. A canary that the
    /// operator sets comes first. With neither, the host sends no canary.
    pub canary: Option<Canary>,
}

impl Entry {
    /// An entry with no optional part: always ready, no LoRA list, no KV events, no load
    /// source, no controls and no canary.
    pub fn new(description: Description, serving: EntryServing) -> Self {
        Self {
            description,
            serving,
            readiness: None,
            loras: None,
            kv_events: Vec::new(),
            load: None,
            controls: None,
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

    pub fn with_loras(mut self, loras: watch::Receiver<Vec<LoraAdapter>>) -> Self {
        self.loras = Some(loras);
        self
    }

    pub fn with_load(mut self, load: LoadSource) -> Self {
        self.load = Some(load);
        self
    }

    pub fn with_controls(mut self, controls: Controls) -> Self {
        self.controls = Some(controls);
        self
    }

    /// The name of the payload of the entry, for logs and reports.
    pub fn payload_name(&self) -> &'static str {
        self.serving.payload_name()
    }
}

/// The serving object of an entry: one of the payloads. A host that does not serve an entry, for
/// its payload or its shapes, serves the other entries and says why in its report. It drops
/// that entry with all its parts, so a sender of the plugin for one of the parts sees a closed
/// channel.
#[derive(Clone)]
#[non_exhaustive]
pub enum EntryServing {
    /// Dynamo reads the token IDs.
    Tokens(Arc<dyn Serving<Tokens>>),
    /// Dynamo forwards HTTP or WebSocket frames.
    Frames(Arc<dyn Serving<Frames>>),
    /// JSON values that a typed endpoint of the frontend reads.
    Json(Arc<dyn Serving<Json>>),
}

impl EntryServing {
    /// The name of the payload, for logs and reports.
    pub fn payload_name(&self) -> &'static str {
        match self {
            EntryServing::Tokens(_) => "tokens",
            EntryServing::Frames(_) => "frames",
            EntryServing::Json(_) => "json",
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
    /// none, the entry has the operator's role. The host rejects a frames or JSON entry that
    /// reports a role other than aggregated.
    pub role: Option<DisaggregationMode>,
    /// The name of the endpoint of the entry. Two entries of one connection need different
    /// names. With none, the entry has the operator's endpoint name.
    pub endpoint: Option<String>,
    /// The endpoint types of the entry, as the operator writes them, for example
    /// `chat,completions`. They replace the operator's. With none, the entry has the operator's
    /// endpoint types.
    pub endpoint_types: Option<String>,
    /// The shapes of the calls that the entry serves. An entry with no shape is not valid, and
    /// the host rejects its connection.
    pub shapes: Shapes,
    /// The facts of a frames entry: its operations and the headers that the frontend forwards.
    pub frames: FramesDescription,
    /// The tensor model configuration of a JSON entry, for its model card. With none, the card
    /// has none.
    pub tensor_model_config: Option<TensorModelConfig>,
}

impl Description {
    /// A description with the model id and no other fact. It has no shape yet.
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
            endpoint_types: None,
            shapes: Shapes::NONE,
            frames: FramesDescription::default(),
            tensor_model_config: None,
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

    pub fn with_endpoint_types(mut self, endpoint_types: impl Into<String>) -> Self {
        self.endpoint_types = Some(endpoint_types.into());
        self
    }

    pub fn with_shapes(mut self, shapes: Shapes) -> Self {
        self.shapes = shapes;
        self
    }

    pub fn with_frames(mut self, frames: FramesDescription) -> Self {
        self.frames = frames;
        self
    }

    pub fn with_tensor_model_config(mut self, config: TensorModelConfig) -> Self {
        self.tensor_model_config = Some(config);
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
            .field("endpoint_types", &self.endpoint_types)
            .field("shapes", &format_args!("{}", self.shapes))
            .field("frames", &self.frames)
            .field(
                "tensor_model",
                &self.tensor_model_config.as_ref().map(|config| &config.name),
            )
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

/// How many items one direction of a call has.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StreamShape {
    One,
    Many,
}

impl StreamShape {
    const fn is_many(self) -> bool {
        matches!(self, StreamShape::Many)
    }

    fn name(self) -> &'static str {
        match self {
            StreamShape::One => "one",
            StreamShape::Many => "many",
        }
    }
}

/// The shapes of the calls that an entry serves: a set of (in, out) pairs, each direction one
/// item or many. The router selects only among the entries that have the shape of the call.
/// Only a token call with one item in migrates, after the first chunk out.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Shapes(u8);

impl Shapes {
    /// No shape. An entry with no shape is not valid.
    pub const NONE: Shapes = Shapes(0);
    /// One item in, one out: a request whose reply is one chunk, such as an encode call, a JSON
    /// request with a JSON reply, a tensor request with one reply.
    pub const ONE_IN_ONE_OUT: Shapes = Shapes::of(StreamShape::One, StreamShape::One);
    /// One item in, many out: a chat or completions call, an SSE reply, speech audio.
    pub const ONE_IN_MANY_OUT: Shapes = Shapes::of(StreamShape::One, StreamShape::Many);
    /// Many items in, one out: an upload in parts, then one reply.
    pub const MANY_IN_ONE_OUT: Shapes = Shapes::of(StreamShape::Many, StreamShape::One);
    /// Many items in, many out at the same time: a WebSocket session, a token session.
    pub const MANY_IN_MANY_OUT: Shapes = Shapes::of(StreamShape::Many, StreamShape::Many);

    /// The one shape with `input` in and `output` out.
    pub const fn of(input: StreamShape, output: StreamShape) -> Shapes {
        Shapes(1 << ((input.is_many() as u8) * 2 + output.is_many() as u8))
    }

    pub const fn union(self, other: Shapes) -> Shapes {
        Shapes(self.0 | other.0)
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// True if the entry serves a call with `input` in and `output` out.
    pub const fn serves(self, input: StreamShape, output: StreamShape) -> bool {
        self.0 & Shapes::of(input, output).0 != 0
    }

    /// True if the entry serves a call with `input` in, with one item out or many.
    pub const fn takes(self, input: StreamShape) -> bool {
        self.serves(input, StreamShape::One) || self.serves(input, StreamShape::Many)
    }
}

/// Prints each shape of the set, for example `one-in/many-out, many-in/many-out`, or `none`.
impl std::fmt::Display for Shapes {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut first = true;
        for input in [StreamShape::One, StreamShape::Many] {
            for output in [StreamShape::One, StreamShape::Many] {
                if self.serves(input, output) {
                    if !first {
                        formatter.write_str(", ")?;
                    }
                    first = false;
                    write!(formatter, "{}-in/{}-out", input.name(), output.name())?;
                }
            }
        }
        if first {
            formatter.write_str("none")?;
        }
        Ok(())
    }
}

impl std::fmt::Debug for Shapes {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "Shapes({self})")
    }
}

/// The routes that Dynamo serves for a frames entry, and the client headers that it forwards.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct FramesDescription {
    /// The routes of the engine that Dynamo serves for the entry.
    pub operations: Vec<Operation>,
    /// The names of the client headers that the frontend forwards to the engine.
    pub forwarded_headers: Vec<String>,
}

impl FramesDescription {
    pub fn with_operations(mut self, operations: Vec<Operation>) -> Self {
        self.operations = operations;
        self
    }

    pub fn with_forwarded_headers(mut self, forwarded_headers: Vec<String>) -> Self {
        self.forwarded_headers = forwarded_headers;
        self
    }
}

/// One route of the engine that Dynamo serves for a frames entry.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Operation {
    /// The verb: an HTTP method such as `POST`, or `WS` for a WebSocket session.
    pub verb: String,
    /// The path. It can have a parameter, for example `/v1/videos/{video_id}`.
    pub path: String,
    /// Where the frontend finds the model name of a call. Dynamo applies the rule before it
    /// selects the replica, so each entry that declares the operation declares the same rule.
    pub model_rule: ModelRule,
    /// A later call needs the state that an earlier call made on the same replica, so the calls
    /// of one session go to one replica.
    pub stateful: bool,
}

impl Operation {
    /// An operation with the default model rule that keeps no state.
    pub fn new(verb: impl Into<String>, path: impl Into<String>) -> Self {
        Self {
            verb: verb.into(),
            path: path.into(),
            model_rule: ModelRule::Default,
            stateful: false,
        }
    }

    pub fn with_model_rule(mut self, model_rule: ModelRule) -> Self {
        self.model_rule = model_rule;
        self
    }

    pub fn with_stateful(mut self, stateful: bool) -> Self {
        self.stateful = stateful;
        self
    }

    /// The route: the verb and the path, for example `WS /v1/realtime`.
    pub fn route(&self) -> String {
        format!("{} {}", self.verb, self.path)
    }
}

/// Prints the route and the rule, for example `WS /v1/realtime (model query:model, stateful)`.
impl std::fmt::Display for Operation {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "{} {} (model {}",
            self.verb, self.path, self.model_rule
        )?;
        if self.stateful {
            formatter.write_str(", stateful")?;
        }
        formatter.write_str(")")
    }
}

/// Where the frontend finds the model name of a frame call, before the router selects. A rule
/// that reads a field of the body makes the frontend buffer the body. A WebSocket operation has
/// a rule that does not read the body: a query parameter, a header or none.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ModelRule {
    /// The query parameter `model`, then the JSON field `model`, then the form field `model`.
    #[default]
    Default,
    /// A query parameter, `query:<name>`.
    Query(String),
    /// A header, `header:<name>`.
    Header(String),
    /// A field of the JSON body, `json:<field>`.
    JsonField(String),
    /// A field of a form body, `form:<field>`.
    FormField(String),
    /// No model, `none`: each ready entry that declares the operation is a candidate.
    None,
}

/// Prints the rule as the design writes it, for example `query:model`; the default is `default`.
impl std::fmt::Display for ModelRule {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelRule::Default => formatter.write_str("default"),
            ModelRule::Query(name) => write!(formatter, "query:{name}"),
            ModelRule::Header(name) => write!(formatter, "header:{name}"),
            ModelRule::JsonField(field) => write!(formatter, "json:{field}"),
            ModelRule::FormField(field) => write!(formatter, "form:{field}"),
            ModelRule::None => formatter.write_str("none"),
        }
    }
}

/// Parses a rule as the design writes it. An empty rule and `default` are the default. Any
/// other text is an invalid argument.
impl std::str::FromStr for ModelRule {
    type Err = DynamoError;

    fn from_str(rule: &str) -> Result<Self, Self::Err> {
        let parsed = match rule.split_once(':') {
            Some(("query", name)) if !name.is_empty() => ModelRule::Query(name.to_string()),
            Some(("header", name)) if !name.is_empty() => ModelRule::Header(name.to_string()),
            Some(("json", field)) if !field.is_empty() => ModelRule::JsonField(field.to_string()),
            Some(("form", field)) if !field.is_empty() => ModelRule::FormField(field.to_string()),
            _ => match rule {
                "" | "default" => ModelRule::Default,
                "none" => ModelRule::None,
                _ => {
                    return Err(invalid_argument(format!(
                        "the model rule {rule:?} is not query:<name>, header:<name>, \
                         json:<field>, form:<field> or none"
                    )));
                }
            },
        };
        Ok(parsed)
    }
}

/// One call that the host sends to an entry with no traffic: the head and the items in, of the
/// payload of the entry. The host sends it through [`Serving::call`] with the probe mark in the
/// context.
#[derive(Clone)]
#[non_exhaustive]
#[allow(clippy::large_enum_variant)] // Made one time for an entry; it is on no request path.
pub enum Canary {
    /// For a tokens entry: the head and the one item in. [`Canary::tokens`] makes it from a
    /// whole request.
    Tokens { head: TokenHead, input: TokenInput },
    /// For a frames entry: the head and the frames in, in order.
    Frames { head: FrameHead, input: Vec<Frame> },
    /// For a JSON entry: the head and the values in, in order.
    Json {
        head: JsonHead,
        input: Vec<serde_json::Value>,
    },
}

impl Canary {
    /// A tokens canary with the one item in of `request`.
    pub fn tokens(request: PreprocessedRequest) -> Self {
        let (head, input) = TokenHead::split(request);
        Canary::Tokens { head, input }
    }

    /// The name of the payload of the canary, as [`EntryServing::payload_name`] gives it.
    pub fn payload_name(&self) -> &'static str {
        match self {
            Canary::Tokens { .. } => "tokens",
            Canary::Frames { .. } => "frames",
            Canary::Json { .. } => "json",
        }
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

    const PAIRS: [(StreamShape, StreamShape); 4] = [
        (StreamShape::One, StreamShape::One),
        (StreamShape::One, StreamShape::Many),
        (StreamShape::Many, StreamShape::One),
        (StreamShape::Many, StreamShape::Many),
    ];

    #[test]
    fn each_shape_serves_only_its_own_call() {
        let shapes = [
            Shapes::ONE_IN_ONE_OUT,
            Shapes::ONE_IN_MANY_OUT,
            Shapes::MANY_IN_ONE_OUT,
            Shapes::MANY_IN_MANY_OUT,
        ];
        for (shape, own) in shapes.into_iter().zip(PAIRS) {
            for pair in PAIRS {
                assert_eq!(
                    shape.serves(pair.0, pair.1),
                    pair == own,
                    "{shape} {pair:?}"
                );
            }
        }
        assert!(Shapes::NONE.is_empty());
        assert!(
            PAIRS
                .iter()
                .all(|(input, output)| !Shapes::NONE.serves(*input, *output))
        );
    }

    #[test]
    fn a_set_of_shapes_serves_only_the_pairs_in_it() {
        let shapes = Shapes::ONE_IN_ONE_OUT.union(Shapes::MANY_IN_MANY_OUT);
        assert!(shapes.serves(StreamShape::One, StreamShape::One));
        assert!(shapes.serves(StreamShape::Many, StreamShape::Many));
        assert!(!shapes.serves(StreamShape::One, StreamShape::Many));
        assert!(!shapes.serves(StreamShape::Many, StreamShape::One));
        assert!(shapes.takes(StreamShape::One) && shapes.takes(StreamShape::Many));
        assert!(!Shapes::MANY_IN_MANY_OUT.takes(StreamShape::One));
        assert_eq!(shapes.to_string(), "one-in/one-out, many-in/many-out");
        assert_eq!(Shapes::NONE.to_string(), "none");
    }

    #[test]
    fn a_model_rule_prints_and_parses_as_the_design_writes_it() {
        for rule in [
            "query:model",
            "header:x-model",
            "json:model",
            "form:model",
            "none",
        ] {
            let parsed: ModelRule = rule.parse().unwrap();
            assert_eq!(parsed.to_string(), rule);
        }
        assert_eq!("".parse::<ModelRule>().unwrap(), ModelRule::Default);
        assert_eq!(
            "default".parse::<ModelRule>().unwrap().to_string(),
            "default"
        );
        for rule in ["json:", "body:model", "model"] {
            let error = rule.parse::<ModelRule>().unwrap_err();
            assert_eq!(
                error.error_type(),
                crate::error::ErrorType::Backend(crate::error::BackendError::InvalidArgument),
                "{rule}"
            );
        }
    }

    #[test]
    fn an_operation_prints_its_route_and_its_rule() {
        let realtime = Operation::new("WS", "/v1/realtime")
            .with_model_rule(ModelRule::Query("model".to_string()))
            .with_stateful(true);
        assert_eq!(realtime.route(), "WS /v1/realtime");
        assert_eq!(
            realtime.to_string(),
            "WS /v1/realtime (model query:model, stateful)"
        );
        assert_eq!(
            Operation::new("POST", "/v1/audio/speech").to_string(),
            "POST /v1/audio/speech (model default)"
        );
    }

    #[test]
    fn a_tokens_canary_is_the_head_and_the_one_item_of_a_request() {
        let mut request = PreprocessedRequest::builder()
            .model("model".to_string())
            .token_ids(vec![1, 2])
            .stop_conditions(Default::default())
            .sampling_options(Default::default())
            .output_options(Default::default())
            .build()
            .unwrap();
        request.prompt_embeds = Some("embeds".to_string());
        let canary = Canary::tokens(request.clone());
        assert_eq!(canary.payload_name(), "tokens");
        let Canary::Tokens { head, input } = canary else {
            panic!("a tokens canary");
        };
        assert_eq!(
            serde_json::to_value(head.join(input)).unwrap(),
            serde_json::to_value(request).unwrap()
        );
    }
}
