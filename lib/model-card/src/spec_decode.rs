// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Disaggregated speculative decoding: the card keys that link a target model to its draft
//! model, the versioned `disagg_spec_decode` block, and the worker taint that pairs a target
//! decoder with one draft decoder.
//!
//! Every name lives in this module, so a rename is one edit. Requests and first frames reuse
//! [`BLOCK_KEY`] and [`BLOCK_VERSION`].
//!
//! The draft model registers under its own name, as ordinary prefill or decode workers. Three
//! optional card keys link it to the target model:
//! - `model_role`: `"target"` on the target model's decoders, `"draft"` on draft workers;
//! - `draft_model`: the draft model's name, on the target model's decoders;
//! - `disagg_spec_decode`: the versioned block. Its `order` picks the setting:
//!   `"decode_first"` (Topology A) or `"session"` (Topology B).
//!
//! A block at a version this build does not know is treated as no block. A card's block may
//! also hold the optional capability keys [`RELEASE_ONLY_KEY`] (Topology B target decoders),
//! [`CACHE_SALT_KEY`] and [`RELEASE_TIMEOUT_KEY`] (adapters); a value of the wrong kind counts
//! as no key.
//!
//! Requests and first frames carry a block too, under [`BLOCK_KEY`] at [`BLOCK_VERSION`], with
//! one role: one of [`ROLE_KEYS`]. Unlike a card's block, such a block at another version, or
//! with more than one role, is an error:
//! - Topology A: `offer` in a decode request, `accept` in the decoder's first frame, `model` in
//!   a prefill request;
//! - Topology B: `session` in the session request to an adapter; `descriptor`, with the
//!   optional `draft_decoder` beside it, in the adapter's "ready" frame and in the decode
//!   request; `release_only` in the release request.

use std::collections::HashSet;
use std::time::Duration;

use dynamo_router_protocol::worker_type::WorkerType;
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::json::canonicalize_json_object_keys;
use crate::local_model::runtime_config::ModelRuntimeConfig;
use crate::model_card::ModelDeploymentCard;
use crate::model_type::ModelType;

/// Reserved prefix of the speculative-decoding taints. Discovery keeps a worker's taints
/// under it through every runtime taint update and refuses any new one, so the pairing is
/// fixed at registration.
pub use dynamo_runtime::discovery::SPEC_DECODE_TAINT_PREFIX;

/// Name of the versioned block: a card field, a key in a request's `extra_args`, and a key in
/// a first frame's `disaggregated_params`.
pub const BLOCK_KEY: &str = "disagg_spec_decode";
/// The block's version key.
pub const VERSION_KEY: &str = "version";
/// The block version this build reads and writes.
pub const BLOCK_VERSION: u64 = 1;
/// The block key that picks the setting, on a target model's decoders.
pub const ORDER_KEY: &str = "order";
/// The block key of the draft prompt rules, on a draft model's prefill workers.
pub const PROMPT_KEY: &str = "prompt";
/// The key, inside [`PROMPT_KEY`], of the token ids the draft's prompt leaves out.
pub const DROP_TOKEN_IDS_KEY: &str = "drop_token_ids";

/// Card key of a worker's role.
pub const MODEL_ROLE_KEY: &str = "model_role";
/// Card key of the draft model's name, on a target model's decoders.
pub const DRAFT_MODEL_KEY: &str = "draft_model";
/// `model_role` of a target model's decoders.
pub const MODEL_ROLE_TARGET: &str = "target";
/// `model_role` of every draft-model worker.
pub const MODEL_ROLE_DRAFT: &str = "draft";

/// `order` of Topology A: the decoder first, then one prefill per model it accepts.
pub const ORDER_DECODE_FIRST: &str = "decode_first";
/// `order` of Topology B: a draft session and target prefill at once, then decode.
pub const ORDER_SESSION: &str = "session";

/// Taint key that pairs a worker with one draft decoder: `<key>=<draft decoder id>`. Each
/// Topology B target decoder and each adapter publishes it.
pub const DRAFT_DECODER_TAINT_KEY: &str = "dynamo.spec_decode/draft_decoder";

/// Block key, in a Topology A decode request, of the models the frontend offers: those with a
/// prefill worker that can push to the chosen decoder.
pub const OFFER_KEY: &str = "offer";
/// Block key, in a Topology A decoder's first frame, of the models it wants pushed.
pub const ACCEPT_KEY: &str = "accept";
/// The list of model names inside [`OFFER_KEY`] and [`ACCEPT_KEY`].
pub const MODELS_KEY: &str = "models";
/// Block key, in a Topology A prefill request, of the model it prefills.
pub const MODEL_KEY: &str = "model";

/// Block key of a Topology B session request to an adapter.
pub const SESSION_KEY: &str = "session";
/// The key, inside [`SESSION_KEY`] of a session request, of the draft prefill server the
/// frontend chose; `null` when the frontend chooses none.
pub const DRAFT_PREFILL_KEY: &str = "draft_prefill";
/// Block key, in an adapter's "ready" frame and in the decode request to a target decoder, of
/// the session's opaque descriptor, which the target decoder attaches with. Never `null`.
pub const DESCRIPTOR_KEY: &str = "descriptor";
/// Block key, allowed only beside [`DESCRIPTOR_KEY`], of the draft decoder the session runs
/// on. An adapter's "ready" frame names it. A decode request may leave it out: the pairing
/// taint already routes the request.
pub const DRAFT_DECODER_KEY: &str = "draft_decoder";
/// Block key of a Topology B release request, exactly `true`: a decode request, sent stopped
/// with `max_tokens` 1, that carries the staged KV of a target prefill whose session failed, so
/// that the target decoder takes that KV and frees it. Also a key of a Topology B target
/// decoder's card block: `true` when the decoder takes a release request.
pub const RELEASE_ONLY_KEY: &str = "release_only";
/// Key of an adapter's card block: `true` when the draft decoder and its draft prefill servers
/// keep the caches of different salts apart. The frontend sends a request with a cache salt
/// only to such an adapter.
pub const CACHE_SALT_KEY: &str = "cache_salt";
/// Key of an adapter's card block: its release limit, in seconds. The frontend keeps a stopped
/// session's stream open that long, plus a margin.
pub const RELEASE_TIMEOUT_KEY: &str = "release_timeout_secs";
/// The keys that give a request's or first frame's block its role. Such a block has at most
/// one of them.
pub const ROLE_KEYS: [&str; 6] = [
    OFFER_KEY,
    ACCEPT_KEY,
    MODEL_KEY,
    SESSION_KEY,
    DESCRIPTOR_KEY,
    RELEASE_ONLY_KEY,
];
/// The default `kv_transfer_params` key under which a Topology B target decoder on vLLM passes
/// each session's descriptor to the engine, as JSON text.
pub const DEFAULT_DESCRIPTOR_KEY: &str = "disagg_spec_decode";
/// `runtime_data` key under which a Topology B draft prefill server's registration wrapper
/// publishes the server's address. The frontend passes it, unread, as the session request's
/// [`DRAFT_PREFILL_KEY`].
pub const DRAFT_PREFILL_SERVER_KEY: &str = "spec_decode_draft_prefill_server";

/// Default of the frontend's wait from a Topology A offer to its acceptance.
pub const DEFAULT_ACCEPTANCE_TIMEOUT: Duration = Duration::from_secs(10);
/// Default of the frontend's wait from a Topology B session request to "ready".
pub const DEFAULT_SESSION_TIMEOUT: Duration = Duration::from_secs(30);

/// The pairing taint naming `draft_decoder`.
pub fn draft_decoder_taint(draft_decoder: &str) -> String {
    format!("{DRAFT_DECODER_TAINT_KEY}={draft_decoder}")
}

/// The draft decoder a pairing taint names, or `None` for any other taint.
pub fn draft_decoder_from_taint(taint: &str) -> Option<&str> {
    taint
        .strip_prefix(DRAFT_DECODER_TAINT_KEY)?
        .strip_prefix('=')
        .filter(|draft_decoder| !draft_decoder.is_empty())
}

/// The draft decoders a worker's taints name. A worker is paired with one; more than one is
/// a misconfiguration the caller decides about.
pub fn draft_decoders(taints: &HashSet<String>) -> Vec<&str> {
    let mut draft_decoders = taints
        .iter()
        .filter_map(|taint| draft_decoder_from_taint(taint))
        .collect::<Vec<_>>();
    draft_decoders.sort_unstable();
    draft_decoders
}

/// The one draft decoder a worker's taints name, or `None` when they name none or several.
pub fn paired_draft_decoder(taints: &HashSet<String>) -> Option<&str> {
    match draft_decoders(taints).as_slice() {
        [draft_decoder] => Some(draft_decoder),
        _ => None,
    }
}

/// Why a card's speculative-decoding keys were refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecDecodeError(String);

impl SpecDecodeError {
    fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl std::fmt::Display for SpecDecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{BLOCK_KEY}: {}", self.0)
    }
}

impl std::error::Error for SpecDecodeError {}

/// A worker's role in speculative decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelRole {
    Target,
    Draft,
}

impl ModelRole {
    /// The role a card's `model_role` names; `None` for a value this build does not know.
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            MODEL_ROLE_TARGET => Some(Self::Target),
            MODEL_ROLE_DRAFT => Some(Self::Draft),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Target => MODEL_ROLE_TARGET,
            Self::Draft => MODEL_ROLE_DRAFT,
        }
    }
}

/// The setting a target model's decoders pick.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpecDecodeOrder {
    /// Topology A.
    DecodeFirst,
    /// Topology B.
    Session,
}

impl SpecDecodeOrder {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            ORDER_DECODE_FIRST => Some(Self::DecodeFirst),
            ORDER_SESSION => Some(Self::Session),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DecodeFirst => ORDER_DECODE_FIRST,
            Self::Session => ORDER_SESSION,
        }
    }
}

/// A version-1 block, as read from a card.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BlockV1 {
    /// The setting, on a target model's decoders; `None` elsewhere.
    pub order: Option<SpecDecodeOrder>,
    /// The token ids the draft's prompt leaves out, on a draft model's prefill workers.
    pub drop_token_ids: Vec<u32>,
    /// [`RELEASE_ONLY_KEY`] is `true`: a Topology B target decoder that takes a release
    /// request.
    pub release_only: bool,
    /// [`CACHE_SALT_KEY`] is `true`: an adapter that keeps the caches of different salts apart.
    pub cache_salt: bool,
    /// [`RELEASE_TIMEOUT_KEY`], an adapter's release limit; `None` without the key, or with a
    /// value that is not a non-negative number.
    pub release_timeout: Option<Duration>,
}

/// A block, as this build reads it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Block {
    V1(BlockV1),
    /// A version this build does not know. Treated as no block.
    UnknownVersion(u64),
}

#[derive(Deserialize)]
struct WireVersion {
    version: u64,
}

/// Unknown keys are ignored, so a later version-1 writer can add optional keys. The capability
/// keys are read leniently: a value of the wrong kind counts as no key.
#[derive(Deserialize)]
struct WireV1 {
    #[serde(default)]
    order: Option<String>,
    #[serde(default)]
    prompt: Option<WirePrompt>,
    #[serde(default)]
    release_only: Option<Value>,
    #[serde(default)]
    cache_salt: Option<Value>,
    #[serde(default)]
    release_timeout_secs: Option<Value>,
}

#[derive(Deserialize)]
struct WirePrompt {
    #[serde(default)]
    drop_token_ids: Option<Vec<u32>>,
}

/// Read a block. Fails when the block has no unsigned integer `version`, or when a version-1
/// block is malformed; a block at another version is [`Block::UnknownVersion`].
pub fn parse_block(value: &Value) -> Result<Block, SpecDecodeError> {
    if !value.is_object() {
        return Err(SpecDecodeError::new("the block must be a JSON object"));
    }
    let WireVersion { version } = WireVersion::deserialize(value).map_err(|_| {
        SpecDecodeError::new(format!(
            "the block needs an unsigned integer `{VERSION_KEY}`"
        ))
    })?;
    if version != BLOCK_VERSION {
        return Ok(Block::UnknownVersion(version));
    }
    // serde reads a struct from an array too, so check the shape first. `null` is no prompt.
    if value
        .get(PROMPT_KEY)
        .is_some_and(|prompt| !prompt.is_object() && !prompt.is_null())
    {
        return Err(SpecDecodeError::new(format!(
            "malformed version-1 block: `{PROMPT_KEY}` must be a JSON object"
        )));
    }
    let wire = WireV1::deserialize(value)
        .map_err(|error| SpecDecodeError::new(format!("malformed version-1 block: {error}")))?;
    let order = wire
        .order
        .map(|order| {
            SpecDecodeOrder::parse(&order).ok_or_else(|| {
                SpecDecodeError::new(format!(
                    "unknown `{ORDER_KEY}` {order:?}; expected {ORDER_DECODE_FIRST:?} or \
                     {ORDER_SESSION:?}"
                ))
            })
        })
        .transpose()?;
    let drop_token_ids = wire
        .prompt
        .and_then(|prompt| prompt.drop_token_ids)
        .unwrap_or_default();
    let is_true = |value: Option<Value>| value == Some(Value::Bool(true));
    let release_timeout = wire
        .release_timeout_secs
        .as_ref()
        .and_then(Value::as_f64)
        .and_then(|secs| Duration::try_from_secs_f64(secs).ok());
    Ok(Block::V1(BlockV1 {
        order,
        drop_token_ids,
        release_only: is_true(wire.release_only),
        cache_salt: is_true(wire.cache_salt),
        release_timeout,
    }))
}

/// A card's speculative-decoding keys, read and checked by [`ModelDeploymentCard::spec_decode`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SpecDecodeCard {
    /// `None` when the card has no `model_role` or one this build does not know.
    pub role: Option<ModelRole>,
    pub draft_model: Option<String>,
    /// `None` when the card has no block, or one at a version this build does not know.
    pub block: Option<BlockV1>,
    /// The version of a block this build does not know, so the caller can log it.
    pub unknown_version: Option<u64>,
}

impl SpecDecodeCard {
    /// The setting and the draft model of a target model's decoder: set when the card says
    /// `model_role: "target"`, names a draft model, and has a known block with an `order`.
    pub fn target_link(&self) -> Option<(SpecDecodeOrder, &str)> {
        if self.role != Some(ModelRole::Target) {
            return None;
        }
        let order = self.block.as_ref()?.order?;
        let draft_model = self
            .draft_model
            .as_deref()
            .filter(|name| !name.is_empty())?;
        Some((order, draft_model))
    }

    /// Whether this is a draft-model worker that can take the new requests: `model_role:
    /// "draft"` and a block at a known version.
    pub fn is_bindable_draft(&self) -> bool {
        self.role == Some(ModelRole::Draft) && self.block.is_some()
    }

    /// The token ids the draft's prompt leaves out.
    pub fn drop_token_ids(&self) -> &[u32] {
        self.block
            .as_ref()
            .map_or(&[], |block| block.drop_token_ids.as_slice())
    }

    /// Whether this Topology B target decoder takes a release request: its block says
    /// `release_only: true`.
    pub fn takes_release(&self) -> bool {
        self.block.as_ref().is_some_and(|block| block.release_only)
    }

    /// Whether this adapter keeps the caches of different salts apart: its block says
    /// `cache_salt: true`.
    pub fn keeps_cache_salts_apart(&self) -> bool {
        self.block.as_ref().is_some_and(|block| block.cache_salt)
    }

    /// This adapter's release limit, when its block gives one.
    pub fn release_timeout(&self) -> Option<Duration> {
        self.block.as_ref().and_then(|block| block.release_timeout)
    }
}

impl ModelDeploymentCard {
    /// Read and check this card's speculative-decoding keys.
    ///
    /// Fails on a malformed version-1 block, and on a version-1 block whose `order`
    /// disagrees with `runtime_config.decode_first`: `"decode_first"` needs the flag, and
    /// `"session"` refuses it. A block at an unknown version is no block, so these checks
    /// do not apply to it.
    pub fn spec_decode(&self) -> Result<SpecDecodeCard, SpecDecodeError> {
        let (block, unknown_version) = match self.disagg_spec_decode.as_ref().map(parse_block) {
            None => (None, None),
            Some(Ok(Block::V1(block))) => (Some(block), None),
            Some(Ok(Block::UnknownVersion(version))) => (None, Some(version)),
            Some(Err(error)) => return Err(error),
        };
        match (
            block.as_ref().and_then(|block| block.order),
            self.runtime_config.decode_first,
        ) {
            (Some(SpecDecodeOrder::DecodeFirst), false) => {
                return Err(SpecDecodeError::new(format!(
                    "`{ORDER_KEY}: {ORDER_DECODE_FIRST}` needs `decode_first: true`"
                )));
            }
            (Some(SpecDecodeOrder::Session), true) => {
                return Err(SpecDecodeError::new(format!(
                    "`{ORDER_KEY}: {ORDER_SESSION}` conflicts with `decode_first: true`"
                )));
            }
            _ => {}
        }
        Ok(SpecDecodeCard {
            role: self.model_role.as_deref().and_then(ModelRole::parse),
            draft_model: self.draft_model.clone(),
            block,
            unknown_version,
        })
    }

    /// Whether this card says `model_role: "draft"`. Clients never reach such a worker set.
    pub fn is_spec_decode_draft(&self) -> bool {
        self.model_role.as_deref().and_then(ModelRole::parse) == Some(ModelRole::Draft)
    }
}

/// Append the speculative-decoding keys to a card's checksum input. Absent keys add nothing,
/// so a card without them keeps its checksum.
pub(crate) fn append_checksum(bytes: &mut Vec<u8>, card: &ModelDeploymentCard) {
    let mut append = |key: &str, value: &[u8]| {
        bytes.extend_from_slice(b"\0dynamo/model-card/spec-decode/v1\0");
        bytes.extend_from_slice(key.as_bytes());
        bytes.extend_from_slice(&(value.len() as u64).to_be_bytes());
        bytes.extend_from_slice(value);
    };
    if let Some(role) = &card.model_role {
        append(MODEL_ROLE_KEY, role.as_bytes());
    }
    if let Some(draft_model) = &card.draft_model {
        append(DRAFT_MODEL_KEY, draft_model.as_bytes());
    }
    if let Some(block) = &card.disagg_spec_decode {
        let mut block = block.clone();
        canonicalize_json_object_keys(&mut block);
        let block = serde_json::to_vec(&block).expect("serializing serde_json::Value cannot fail");
        append(BLOCK_KEY, &block);
    }
}

/// The speculative-decoding keys a worker registers, and the draft decoder it is paired with.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SpecDecodeRegistration {
    pub model_role: Option<String>,
    pub draft_model: Option<String>,
    pub block: Option<Value>,
    /// Topology B: the draft decoder this worker is paired with, published as the pairing
    /// taint.
    pub draft_decoder: Option<String>,
}

impl SpecDecodeRegistration {
    pub fn is_empty(&self) -> bool {
        self.model_role.is_none()
            && self.draft_model.is_none()
            && self.block.is_none()
            && self.draft_decoder.is_none()
    }

    /// Add the pairing taint to the runtime config this worker publishes.
    pub fn apply_to_runtime_config(
        &self,
        runtime_config: &mut ModelRuntimeConfig,
    ) -> Result<(), SpecDecodeError> {
        let Some(draft_decoder) = &self.draft_decoder else {
            return Ok(());
        };
        if draft_decoder.is_empty()
            || draft_decoder.trim() != draft_decoder
            || draft_decoder.contains('=')
        {
            return Err(SpecDecodeError::new(format!(
                "draft decoder id {draft_decoder:?} must be non-empty, without surrounding \
                 whitespace or '='"
            )));
        }
        runtime_config
            .taints
            .insert(draft_decoder_taint(draft_decoder));
        Ok(())
    }

    /// Set the card keys, then check them as the frontend will, so a worker whose card the
    /// frontend would refuse fails at startup instead.
    pub fn apply_to_card(&self, card: &mut ModelDeploymentCard) -> Result<(), SpecDecodeError> {
        card.model_role = self.model_role.clone();
        card.draft_model = self.draft_model.clone();
        card.disagg_spec_decode = self.block.clone();
        card.spec_decode().map(|_| ())
    }
}

/// The `needs` a worker registers. A Topology A target decoder needs no prefill peer: it
/// computes the KV of a model with no usable prefill worker itself. Every other worker keeps
/// `needs`.
pub fn registered_needs(
    card: &ModelDeploymentCard,
    worker_type: WorkerType,
    needs: Vec<Vec<WorkerType>>,
) -> Vec<Vec<WorkerType>> {
    let decode_first_target = worker_type == WorkerType::Decode
        && card.spec_decode().ok().is_some_and(|keys| {
            keys.target_link()
                .is_some_and(|(order, _)| order == SpecDecodeOrder::DecodeFirst)
        });
    if decode_first_target {
        Vec::new()
    } else {
        needs
    }
}

/// The model type a worker registers. A Topology B adapter, a draft model's decode worker,
/// has no client-facing surface, so that no frontend, old or new, builds a client pipeline for
/// it; discovery registers it for readiness only. Every other worker keeps `model_type`.
pub fn registered_model_type(
    card: &ModelDeploymentCard,
    worker_type: WorkerType,
    model_type: ModelType,
) -> ModelType {
    if worker_type == WorkerType::Decode && card.is_spec_decode_draft() {
        ModelType::empty()
    } else {
        model_type
    }
}

/// A block for a request or a first frame: `{"version": 1, <key>: <value>}`.
fn exchange_block(key: &str, value: Value) -> Value {
    let mut block = Map::new();
    block.insert(VERSION_KEY.to_string(), Value::from(BLOCK_VERSION));
    block.insert(key.to_string(), value);
    Value::Object(block)
}

fn model_list<S: AsRef<str>>(models: &[S]) -> Value {
    let models = models
        .iter()
        .map(|model| Value::from(model.as_ref()))
        .collect();
    let mut list = Map::new();
    list.insert(MODELS_KEY.to_string(), Value::Array(models));
    Value::Object(list)
}

/// The block of a Topology A decode request: the models offered for prefill elsewhere. May be
/// empty.
pub fn offer_block<S: AsRef<str>>(models: &[S]) -> Value {
    exchange_block(OFFER_KEY, model_list(models))
}

/// The block of a Topology A decoder's first frame: the models it wants pushed.
pub fn accept_block<S: AsRef<str>>(models: &[S]) -> Value {
    exchange_block(ACCEPT_KEY, model_list(models))
}

/// The block of a Topology A prefill request for `model`.
pub fn prefill_block(model: &str) -> Value {
    exchange_block(MODEL_KEY, Value::from(model))
}

/// The block of a Topology B session request: the draft prefill server the frontend chose,
/// opaque, or none.
pub fn session_request_block(draft_prefill: Option<Value>) -> Value {
    let mut session = Map::new();
    session.insert(
        DRAFT_PREFILL_KEY.to_string(),
        draft_prefill.unwrap_or(Value::Null),
    );
    exchange_block(SESSION_KEY, Value::Object(session))
}

/// A Topology B session as an adapter reports it at "ready", and as a decode request carries
/// it to a target decoder.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionDescriptor {
    /// Opaque to Dynamo: what the target decoder attaches to the session with. Never `null`.
    pub descriptor: Value,
    /// The draft decoder the session runs on. An adapter's "ready" frame names it; a decode
    /// request may leave it out.
    pub draft_decoder: Option<String>,
}

impl SessionDescriptor {
    /// The block of an adapter's ready frame, and of the decode request to a target decoder
    /// paired with the session's draft decoder: `{"version": 1, "descriptor": <descriptor>,
    /// "draft_decoder": <id>}`, without `draft_decoder` when it names none.
    pub fn block(&self) -> Value {
        let mut block = Map::new();
        block.insert(VERSION_KEY.to_string(), Value::from(BLOCK_VERSION));
        block.insert(DESCRIPTOR_KEY.to_string(), self.descriptor.clone());
        if let Some(draft_decoder) = &self.draft_decoder {
            block.insert(
                DRAFT_DECODER_KEY.to_string(),
                Value::from(draft_decoder.as_str()),
            );
        }
        Value::Object(block)
    }
}

/// The session in `container`: a decode request's `extra_args`, or an adapter's ready frame's
/// `disaggregated_params`. `Ok(None)` when it carries no block, or a block without a
/// descriptor. Fails on a block that [`check_exchange_version`] refuses, a `null` descriptor,
/// or a `draft_decoder` that does not name a draft decoder.
pub fn parse_session(
    container: Option<&Value>,
) -> Result<Option<SessionDescriptor>, SpecDecodeError> {
    match exchange_of(container)? {
        Some(block) => session_in(block),
        None => Ok(None),
    }
}

fn session_in(block: &Map<String, Value>) -> Result<Option<SessionDescriptor>, SpecDecodeError> {
    let Some(descriptor) = block.get(DESCRIPTOR_KEY) else {
        return Ok(None);
    };
    if descriptor.is_null() {
        return Err(SpecDecodeError::new(format!(
            "`{DESCRIPTOR_KEY}` must not be null"
        )));
    }
    let draft_decoder = match block.get(DRAFT_DECODER_KEY) {
        None => None,
        Some(Value::String(draft_decoder)) if !draft_decoder.is_empty() => {
            Some(draft_decoder.clone())
        }
        Some(_) => {
            return Err(SpecDecodeError::new(format!(
                "`{DRAFT_DECODER_KEY}` must name a draft decoder"
            )));
        }
    };
    Ok(Some(SessionDescriptor {
        descriptor: descriptor.clone(),
        draft_decoder,
    }))
}

/// What a decode request asks of a Topology B target decoder.
#[derive(Debug, Clone, PartialEq)]
pub enum TargetDecode {
    /// Decode in the session the descriptor names.
    Session(SessionDescriptor),
    /// Take the staged KV of a target prefill whose session failed, and free it.
    Release,
}

/// What the block in a decode request's `extra_args` asks of a Topology B target decoder;
/// `Ok(None)` without a block, or with a block that has neither a descriptor nor
/// `release_only`. Fails as [`parse_session`] does.
pub fn parse_target_decode(
    extra_args: Option<&Value>,
) -> Result<Option<TargetDecode>, SpecDecodeError> {
    let Some(block) = exchange_of(extra_args)? else {
        return Ok(None);
    };
    if block.contains_key(RELEASE_ONLY_KEY) {
        return Ok(Some(TargetDecode::Release));
    }
    Ok(session_in(block)?.map(TargetDecode::Session))
}

/// Mark a Topology B target decoder's card `block` as taking a release request:
/// `release_only: true`. A block that is not a JSON object is left as it is.
pub fn mark_takes_release(block: &mut Value) {
    if let Some(block) = block.as_object_mut() {
        block.insert(RELEASE_ONLY_KEY.to_string(), Value::Bool(true));
    }
}

/// The block of a Topology B release request: `{"version": 1, "release_only": true}`.
pub fn release_block() -> Value {
    exchange_block(RELEASE_ONLY_KEY, Value::Bool(true))
}

/// What a Topology B target decoder on vLLM passes to the engine for a release request, in place
/// of a session's descriptor: `{"release_only": true}`.
pub fn release_descriptor() -> Value {
    let mut release = Map::new();
    release.insert(RELEASE_ONLY_KEY.to_string(), Value::Bool(true));
    Value::Object(release)
}

/// Put `block` in a request's `extra_args`, replacing any block there. `extra_args` is a JSON
/// object; anything else is replaced by one.
pub fn set_request_block(extra_args: &mut Option<Value>, block: Value) {
    if let Some(Value::Object(args)) = extra_args {
        args.insert(BLOCK_KEY.to_string(), block);
        return;
    }
    let mut args = Map::new();
    args.insert(BLOCK_KEY.to_string(), block);
    *extra_args = Some(Value::Object(args));
}

/// Check the block in `container`, a request's `extra_args` or a first frame's
/// `disaggregated_params`: none, or a JSON object at version 1 with at most one of
/// [`ROLE_KEYS`], `draft_decoder` only beside `descriptor`, and `release_only` only as `true`.
/// Workers refuse any other block.
pub fn check_exchange_version(container: Option<&Value>) -> Result<(), SpecDecodeError> {
    exchange_of(container).map(|_| ())
}

/// The block in `container`, a request's `extra_args` or a first frame's
/// `disaggregated_params`, once [`check_exchange_version`]'s rules hold; `Ok(None)` when there
/// is none. Unlike a card's block, a request's or first frame's block at another version is an
/// error.
fn exchange_of(container: Option<&Value>) -> Result<Option<&Map<String, Value>>, SpecDecodeError> {
    let Some(block) = container.and_then(|container| container.get(BLOCK_KEY)) else {
        return Ok(None);
    };
    let block = block
        .as_object()
        .ok_or_else(|| SpecDecodeError::new("the block must be a JSON object"))?;
    match block.get(VERSION_KEY).and_then(Value::as_u64) {
        Some(BLOCK_VERSION) => {}
        Some(version) => {
            return Err(SpecDecodeError::new(format!(
                "unsupported block version {version}"
            )));
        }
        None => {
            return Err(SpecDecodeError::new(format!(
                "the block needs an unsigned integer `{VERSION_KEY}`"
            )));
        }
    }
    let roles = ROLE_KEYS
        .iter()
        .filter(|key| block.contains_key(**key))
        .map(|key| format!("`{key}`"))
        .collect::<Vec<_>>();
    if roles.len() > 1 {
        return Err(SpecDecodeError::new(format!(
            "a block has one role, not {}",
            roles.join(" and ")
        )));
    }
    if block.contains_key(DRAFT_DECODER_KEY) && !block.contains_key(DESCRIPTOR_KEY) {
        return Err(SpecDecodeError::new(format!(
            "`{DRAFT_DECODER_KEY}` is allowed only beside `{DESCRIPTOR_KEY}`"
        )));
    }
    if block
        .get(RELEASE_ONLY_KEY)
        .is_some_and(|release_only| release_only != &Value::Bool(true))
    {
        return Err(SpecDecodeError::new(format!(
            "`{RELEASE_ONLY_KEY}` must be `true`"
        )));
    }
    Ok(Some(block))
}

/// The model names under `key` in a version-1 block; `Ok(None)` when the block has no `key`.
fn models_in(
    block: &Map<String, Value>,
    key: &str,
) -> Result<Option<Vec<String>>, SpecDecodeError> {
    let Some(list) = block.get(key) else {
        return Ok(None);
    };
    let malformed = || SpecDecodeError::new(format!("`{key}.{MODELS_KEY}` must list model names"));
    list.get(MODELS_KEY)
        .and_then(Value::as_array)
        .ok_or_else(malformed)?
        .iter()
        .map(|model| model.as_str().map(str::to_string).ok_or_else(malformed))
        .collect::<Result<Vec<_>, _>>()
        .map(Some)
}

/// The models a Topology A decode request offers; `Ok(None)` when its `extra_args` carry no
/// block, or a block without an offer.
pub fn parse_offer(extra_args: Option<&Value>) -> Result<Option<Vec<String>>, SpecDecodeError> {
    match exchange_of(extra_args)? {
        Some(block) => models_in(block, OFFER_KEY),
        None => Ok(None),
    }
}

/// The models a Topology A decoder accepts, from its first frame's `disaggregated_params`;
/// `Ok(None)` when they carry no block. Fails on a block at another version, or one without a
/// well-formed `accept`.
pub fn parse_acceptance(params: &Value) -> Result<Option<Vec<String>>, SpecDecodeError> {
    let Some(block) = exchange_of(Some(params))? else {
        return Ok(None);
    };
    models_in(block, ACCEPT_KEY)?.map(Some).ok_or_else(|| {
        SpecDecodeError::new(format!("the first frame's block has no `{ACCEPT_KEY}`"))
    })
}

/// The model a Topology A prefill request is for; `Ok(None)` when its `extra_args` carry no
/// block, or a block without a model.
pub fn parse_prefill_model(extra_args: Option<&Value>) -> Result<Option<String>, SpecDecodeError> {
    let Some(block) = exchange_of(extra_args)? else {
        return Ok(None);
    };
    match block.get(MODEL_KEY) {
        None => Ok(None),
        Some(Value::String(model)) => Ok(Some(model.clone())),
        Some(_) => Err(SpecDecodeError::new(format!(
            "`{MODEL_KEY}` must be a model name"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn card(configure: impl FnOnce(&mut ModelDeploymentCard)) -> ModelDeploymentCard {
        let mut card = ModelDeploymentCard::with_name_only("model");
        configure(&mut card);
        card
    }

    #[test]
    fn pairing_taint_round_trips_and_ignores_other_taints() {
        let taint = draft_decoder_taint("dd-0");
        assert_eq!(taint, "dynamo.spec_decode/draft_decoder=dd-0");
        assert_eq!(draft_decoder_from_taint(&taint), Some("dd-0"));
        assert_eq!(draft_decoder_from_taint("dynamo.topology/rack=r1"), None);
        assert_eq!(
            draft_decoder_from_taint("dynamo.spec_decode/draft_decoder="),
            None
        );
        assert_eq!(
            draft_decoder_from_taint("dynamo.spec_decode/draft_decoderx=dd-0"),
            None
        );

        let one = HashSet::from([taint.clone(), "dynamo.topology/rack=r1".to_string()]);
        assert_eq!(paired_draft_decoder(&one), Some("dd-0"));
        let two = HashSet::from([taint, draft_decoder_taint("dd-1")]);
        assert_eq!(draft_decoders(&two), vec!["dd-0", "dd-1"]);
        assert_eq!(paired_draft_decoder(&two), None);
        assert_eq!(paired_draft_decoder(&HashSet::new()), None);
    }

    #[test]
    fn version_one_blocks_parse_and_ignore_unknown_keys() {
        for block in [json!({"version": 1}), json!({"version": 1, "prompt": null})] {
            assert_eq!(parse_block(&block).unwrap(), Block::V1(BlockV1::default()));
        }
        assert_eq!(
            parse_block(&json!({"version": 1, "order": "decode_first", "later": true})).unwrap(),
            Block::V1(BlockV1 {
                order: Some(SpecDecodeOrder::DecodeFirst),
                drop_token_ids: Vec::new(),
                ..Default::default()
            })
        );
        assert_eq!(
            parse_block(&json!({"version": 1, "prompt": {"drop_token_ids": [151655]}})).unwrap(),
            Block::V1(BlockV1 {
                order: None,
                drop_token_ids: vec![151655],
                ..Default::default()
            })
        );
    }

    #[test]
    fn unknown_versions_are_not_errors() {
        assert_eq!(
            parse_block(&json!({"version": 2, "order": "something-new"})).unwrap(),
            Block::UnknownVersion(2)
        );
        assert_eq!(
            parse_block(&json!({"version": 0})).unwrap(),
            Block::UnknownVersion(0)
        );
    }

    #[test]
    fn malformed_blocks_are_errors() {
        for block in [
            json!([1]),
            json!({}),
            json!({"version": "1"}),
            json!({"version": -1}),
            json!({"version": 1, "order": "later"}),
            json!({"version": 1, "order": 3}),
            json!({"version": 1, "prompt": {"drop_token_ids": ["a"]}}),
            json!({"version": 1, "prompt": {"drop_token_ids": [-1]}}),
            json!({"version": 1, "prompt": []}),
        ] {
            assert!(parse_block(&block).is_err(), "{block} parsed");
        }
    }

    #[test]
    fn order_and_decode_first_must_agree() {
        let decode_first = |flag| {
            card(|card| {
                card.disagg_spec_decode = Some(json!({"version": 1, "order": "decode_first"}));
                card.runtime_config.decode_first = flag;
            })
        };
        assert!(decode_first(true).spec_decode().is_ok());
        assert!(decode_first(false).spec_decode().is_err());

        let session = |flag| {
            card(|card| {
                card.disagg_spec_decode = Some(json!({"version": 1, "order": "session"}));
                card.runtime_config.decode_first = flag;
            })
        };
        assert!(session(false).spec_decode().is_ok());
        assert!(session(true).spec_decode().is_err());

        // Plain decode-first, and a block with no order, need no agreement.
        let plain = card(|card| card.runtime_config.decode_first = true);
        assert_eq!(plain.spec_decode().unwrap(), SpecDecodeCard::default());
        let no_order = card(|card| {
            card.disagg_spec_decode = Some(json!({"version": 1}));
            card.runtime_config.decode_first = true;
        });
        assert!(no_order.spec_decode().is_ok());

        // An unknown version is no block, so it cannot disagree.
        let unknown = card(|card| {
            card.disagg_spec_decode = Some(json!({"version": 99, "order": "session"}));
            card.runtime_config.decode_first = true;
        });
        let keys = unknown.spec_decode().unwrap();
        assert_eq!(keys.block, None);
        assert_eq!(keys.unknown_version, Some(99));
    }

    #[test]
    fn target_link_needs_role_draft_model_and_a_known_order() {
        let target = |configure: fn(&mut ModelDeploymentCard)| {
            card(|card| {
                card.model_role = Some(MODEL_ROLE_TARGET.into());
                card.draft_model = Some("draft".into());
                card.disagg_spec_decode = Some(json!({"version": 1, "order": "decode_first"}));
                card.runtime_config.decode_first = true;
                configure(card);
            })
            .spec_decode()
            .unwrap()
        };
        assert_eq!(
            target(|_| {}).target_link(),
            Some((SpecDecodeOrder::DecodeFirst, "draft"))
        );
        assert_eq!(
            target(|card| card.model_role = Some("verifier".into())).target_link(),
            None
        );
        assert_eq!(target(|card| card.draft_model = None).target_link(), None);
        assert_eq!(
            target(|card| card.draft_model = Some(String::new())).target_link(),
            None
        );
        assert_eq!(
            target(|card| card.disagg_spec_decode = Some(json!({"version": 7}))).target_link(),
            None
        );
        assert_eq!(
            target(|card| card.disagg_spec_decode = Some(json!({"version": 1}))).target_link(),
            None
        );
    }

    #[test]
    fn bindable_drafts_need_the_role_and_a_known_block() {
        let draft = |block: Option<Value>| {
            card(|card| {
                card.model_role = Some(MODEL_ROLE_DRAFT.into());
                card.disagg_spec_decode = block;
            })
        };
        assert!(
            draft(Some(json!({"version": 1})))
                .spec_decode()
                .unwrap()
                .is_bindable_draft()
        );
        assert!(
            !draft(Some(json!({"version": 5})))
                .spec_decode()
                .unwrap()
                .is_bindable_draft()
        );
        assert!(!draft(None).spec_decode().unwrap().is_bindable_draft());
        assert!(draft(None).is_spec_decode_draft());
        assert!(!card(|_| {}).is_spec_decode_draft());
        assert_eq!(
            draft(Some(
                json!({"version": 1, "prompt": {"drop_token_ids": [7, 9]}})
            ))
            .spec_decode()
            .unwrap()
            .drop_token_ids(),
            &[7, 9]
        );
    }

    #[test]
    fn keys_split_worker_sets_only_when_set() {
        let plain = card(|_| {});
        let round_tripped: ModelDeploymentCard =
            serde_json::from_value(serde_json::to_value(&plain).unwrap()).unwrap();
        assert_eq!(plain.mdcsum(), round_tripped.mdcsum());
        let wire = serde_json::to_value(&plain).unwrap();
        for key in [MODEL_ROLE_KEY, DRAFT_MODEL_KEY, BLOCK_KEY] {
            assert!(wire.get(key).is_none(), "{key} serialized while unset");
        }

        let role = card(|card| card.model_role = Some(MODEL_ROLE_DRAFT.into()));
        let draft_model = card(|card| card.draft_model = Some("draft".into()));
        let block = card(|card| card.disagg_spec_decode = Some(json!({"version": 1})));
        let checksums = [&plain, &role, &draft_model, &block]
            .map(|card| card.mdcsum().to_string())
            .into_iter()
            .collect::<HashSet<_>>();
        assert_eq!(checksums.len(), 4);

        // Key order inside the block does not change the checksum.
        let ordered = card(|card| {
            card.disagg_spec_decode = Some(json!({"version": 1, "order": "session"}));
        });
        let reordered = card(|card| {
            card.disagg_spec_decode =
                serde_json::from_str(r#"{"order": "session", "version": 1}"#).ok();
        });
        assert_eq!(ordered.mdcsum(), reordered.mdcsum());

        let round_tripped: ModelDeploymentCard =
            serde_json::from_value(serde_json::to_value(&ordered).unwrap()).unwrap();
        assert_eq!(ordered.mdcsum(), round_tripped.mdcsum());
        assert_eq!(
            round_tripped.disagg_spec_decode,
            Some(json!({"version": 1, "order": "session"}))
        );
    }

    #[test]
    fn registration_sets_card_keys_and_the_pairing_taint() {
        let registration = SpecDecodeRegistration {
            model_role: Some(MODEL_ROLE_TARGET.into()),
            draft_model: Some("draft".into()),
            block: Some(json!({"version": 1, "order": "session"})),
            draft_decoder: Some("dd-3".into()),
        };
        let mut runtime_config = ModelRuntimeConfig::default();
        registration
            .apply_to_runtime_config(&mut runtime_config)
            .unwrap();
        assert_eq!(paired_draft_decoder(&runtime_config.taints), Some("dd-3"));
        let mut card = ModelDeploymentCard::with_name_only("target");
        registration.apply_to_card(&mut card).unwrap();
        assert_eq!(
            card.spec_decode().unwrap().target_link(),
            Some((SpecDecodeOrder::Session, "draft"))
        );

        for draft_decoder in ["", " dd", "a=b"] {
            let registration = SpecDecodeRegistration {
                draft_decoder: Some(draft_decoder.into()),
                ..Default::default()
            };
            assert!(
                registration
                    .apply_to_runtime_config(&mut ModelRuntimeConfig::default())
                    .is_err()
            );
        }

        // A card the frontend would refuse fails registration.
        let disagreeing = SpecDecodeRegistration {
            block: Some(json!({"version": 1, "order": "decode_first"})),
            ..Default::default()
        };
        assert!(
            disagreeing
                .apply_to_card(&mut ModelDeploymentCard::with_name_only("target"))
                .is_err()
        );
    }

    #[test]
    fn only_a_decode_first_target_decoder_drops_its_prefill_need() {
        let prefill_need = || vec![vec![WorkerType::Prefill]];
        let target = card(|card| {
            card.model_role = Some(MODEL_ROLE_TARGET.into());
            card.draft_model = Some("draft".into());
            card.disagg_spec_decode = Some(json!({"version": 1, "order": "decode_first"}));
            card.runtime_config.decode_first = true;
        });
        assert!(registered_needs(&target, WorkerType::Decode, prefill_need()).is_empty());

        let session = card(|card| {
            card.model_role = Some(MODEL_ROLE_TARGET.into());
            card.draft_model = Some("draft".into());
            card.disagg_spec_decode = Some(json!({"version": 1, "order": "session"}));
        });
        let plain_decode_first = card(|card| card.runtime_config.decode_first = true);
        for card in [&session, &plain_decode_first] {
            assert_eq!(
                registered_needs(card, WorkerType::Decode, prefill_need()),
                prefill_need()
            );
        }
        let decode_need = vec![vec![WorkerType::Decode]];
        assert_eq!(
            registered_needs(&target, WorkerType::Prefill, decode_need.clone()),
            decode_need
        );
    }

    #[test]
    fn exchange_blocks_have_the_version_one_shapes() {
        assert_eq!(
            offer_block(&["target", "draft"]),
            json!({"version": 1, "offer": {"models": ["target", "draft"]}})
        );
        assert_eq!(
            offer_block::<&str>(&[]),
            json!({"version": 1, "offer": {"models": []}})
        );
        assert_eq!(
            accept_block(&["draft"]),
            json!({"version": 1, "accept": {"models": ["draft"]}})
        );
        assert_eq!(
            prefill_block("draft"),
            json!({"version": 1, "model": "draft"})
        );
    }

    #[test]
    fn a_request_block_replaces_only_the_block() {
        let mut extra_args = Some(json!({"nvext": {"x": 1}, BLOCK_KEY: {"stale": true}}));
        set_request_block(&mut extra_args, offer_block(&["target"]));
        assert_eq!(
            extra_args,
            Some(json!({"nvext": {"x": 1}, BLOCK_KEY: offer_block(&["target"])}))
        );

        let mut none = None;
        set_request_block(&mut none, prefill_block("draft"));
        assert_eq!(none, Some(json!({BLOCK_KEY: prefill_block("draft")})));

        let block = |extra_args: &Option<Value>| extra_args.clone();
        assert_eq!(
            parse_offer(block(&extra_args).as_ref()).unwrap(),
            Some(vec!["target".to_string()])
        );
        assert_eq!(
            parse_prefill_model(block(&none).as_ref()).unwrap(),
            Some("draft".to_string())
        );
        assert_eq!(parse_offer(None).unwrap(), None);
        assert_eq!(parse_offer(Some(&json!({"nvext": {}}))).unwrap(), None);
        assert_eq!(
            parse_prefill_model(block(&extra_args).as_ref()).unwrap(),
            None
        );
    }

    #[test]
    fn an_acceptance_needs_a_version_one_block_with_model_names() {
        let params = |block: Value| json!({"transfer": {"opaque": true}, BLOCK_KEY: block});
        assert_eq!(
            parse_acceptance(&params(accept_block(&["target", "draft"]))).unwrap(),
            Some(vec!["target".to_string(), "draft".to_string()])
        );
        assert_eq!(
            parse_acceptance(&params(accept_block::<&str>(&[]))).unwrap(),
            Some(Vec::new())
        );
        assert_eq!(parse_acceptance(&json!({"transfer": {}})).unwrap(), None);
        assert_eq!(parse_acceptance(&json!("opaque")).unwrap(), None);

        for (block, expected) in [
            (
                json!({"version": 2, "accept": {"models": []}}),
                "unsupported block version 2",
            ),
            (
                json!({"accept": {"models": []}}),
                "unsigned integer `version`",
            ),
            (json!([1]), "must be a JSON object"),
            (json!({"version": 1}), "has no `accept`"),
            (json!({"version": 1, "accept": {}}), "must list model names"),
            (
                json!({"version": 1, "accept": {"models": ["target", 7]}}),
                "must list model names",
            ),
        ] {
            let error = parse_acceptance(&params(block.clone())).unwrap_err();
            assert!(
                error.to_string().contains(expected),
                "{block}: {error} does not say {expected:?}"
            );
        }
        assert!(
            parse_prefill_model(Some(&json!({BLOCK_KEY: {"version": 1, "model": 7}}))).is_err()
        );
    }

    #[test]
    fn a_request_block_must_be_at_version_one() {
        for container in [
            None,
            Some(json!({"other": 1})),
            Some(json!({BLOCK_KEY: prefill_block("draft")})),
            Some(json!({BLOCK_KEY: {"version": 1, "future_key": true}})),
        ] {
            check_exchange_version(container.as_ref()).unwrap();
        }
        for (block, expected) in [
            (json!({"version": 2}), "unsupported block version 2"),
            (json!({"version": "1"}), "unsigned integer `version`"),
            (json!("v1"), "must be a JSON object"),
        ] {
            let error = check_exchange_version(Some(&json!({BLOCK_KEY: block}))).unwrap_err();
            assert!(error.to_string().contains(expected), "{error}");
        }
    }

    #[test]
    fn the_pairing_taint_is_under_the_reserved_prefix() {
        assert!(DRAFT_DECODER_TAINT_KEY.starts_with(SPEC_DECODE_TAINT_PREFIX));
        assert!(draft_decoder_taint("dd-0").starts_with(SPEC_DECODE_TAINT_PREFIX));
    }

    #[test]
    fn session_blocks_round_trip() {
        assert_eq!(
            session_request_block(None),
            json!({"version": 1, "session": {"draft_prefill": null}})
        );
        assert_eq!(
            session_request_block(Some(json!("10.0.0.1:9000"))),
            json!({"version": 1, "session": {"draft_prefill": "10.0.0.1:9000"}})
        );
        // A session request carries no descriptor.
        let mut request_args = None;
        set_request_block(&mut request_args, session_request_block(None));
        assert_eq!(parse_session(request_args.as_ref()).unwrap(), None);

        let session = SessionDescriptor {
            descriptor: json!({"id": "s-1", "opaque": [1, 2]}),
            draft_decoder: Some("dd-0".to_string()),
        };
        assert_eq!(
            session.block(),
            json!({
                "version": 1,
                "descriptor": {"id": "s-1", "opaque": [1, 2]},
                "draft_decoder": "dd-0"
            })
        );
        let mut extra_args = Some(json!({"other": true}));
        set_request_block(&mut extra_args, session.block());
        assert_eq!(
            parse_session(extra_args.as_ref()).unwrap(),
            Some(session.clone())
        );
        assert_eq!(
            parse_target_decode(extra_args.as_ref()).unwrap(),
            Some(TargetDecode::Session(session.clone()))
        );
        let params = json!({"transfer": {}, BLOCK_KEY: session.block()});
        assert_eq!(parse_session(Some(&params)).unwrap(), Some(session));

        // A decode block may leave the draft decoder out.
        let unnamed = SessionDescriptor {
            descriptor: json!("opaque"),
            draft_decoder: None,
        };
        assert_eq!(
            unnamed.block(),
            json!({"version": 1, "descriptor": "opaque"})
        );
        let block = Some(json!({BLOCK_KEY: unnamed.block()}));
        assert_eq!(parse_session(block.as_ref()).unwrap(), Some(unnamed));

        assert_eq!(parse_session(None).unwrap(), None);
        assert_eq!(parse_session(Some(&json!({"other": 1}))).unwrap(), None);
        assert_eq!(
            parse_session(Some(&json!({BLOCK_KEY: offer_block(&["target"])}))).unwrap(),
            None
        );
        for (block, expected) in [
            (
                json!({"version": 2, "descriptor": 1}),
                "unsupported block version 2",
            ),
            (
                json!({"version": 1, "descriptor": null}),
                "must not be null",
            ),
            (
                json!({"version": 1, "descriptor": null, "draft_decoder": "dd-0"}),
                "must not be null",
            ),
            (
                json!({"version": 1, "descriptor": 1, "draft_decoder": ""}),
                "must name a draft decoder",
            ),
            (
                json!({"version": 1, "descriptor": 1, "draft_decoder": 7}),
                "must name a draft decoder",
            ),
            (
                json!({"version": 1, "draft_decoder": "dd-0"}),
                "allowed only beside `descriptor`",
            ),
        ] {
            let error = parse_session(Some(&json!({BLOCK_KEY: block.clone()}))).unwrap_err();
            assert!(
                error.to_string().contains(expected),
                "{block}: {error} does not say {expected:?}"
            );
        }
    }

    #[test]
    fn a_release_block_asks_only_for_the_release() {
        assert_eq!(release_block(), json!({"version": 1, "release_only": true}));
        let mut card_block = json!({"version": 1, "order": "session"});
        mark_takes_release(&mut card_block);
        assert_eq!(
            card_block,
            json!({"version": 1, "order": "session", "release_only": true})
        );
        let mut not_an_object = json!([1]);
        mark_takes_release(&mut not_an_object);
        assert_eq!(not_an_object, json!([1]));
        assert_eq!(release_descriptor().to_string(), r#"{"release_only":true}"#);
        let extra_args = Some(json!({"other": true, BLOCK_KEY: release_block()}));
        assert_eq!(
            parse_target_decode(extra_args.as_ref()).unwrap(),
            Some(TargetDecode::Release)
        );
        // A release names no session.
        assert_eq!(parse_session(extra_args.as_ref()).unwrap(), None);

        for container in [None, Some(json!({"other": true}))] {
            assert_eq!(parse_target_decode(container.as_ref()).unwrap(), None);
        }
        for block in [
            json!({"version": 1}),
            session_request_block(None),
            offer_block(&["target"]),
        ] {
            assert_eq!(
                parse_target_decode(Some(&json!({BLOCK_KEY: block.clone()}))).unwrap(),
                None,
                "{block}"
            );
        }

        for release_only in [
            json!(false),
            json!(null),
            json!("true"),
            json!(1),
            json!({}),
        ] {
            let block = json!({BLOCK_KEY: {"version": 1, "release_only": release_only}});
            let error = parse_target_decode(Some(&block)).unwrap_err();
            assert!(
                error.to_string().contains("`release_only` must be `true`"),
                "{block}: {error}"
            );
            assert!(check_exchange_version(Some(&block)).is_err());
        }
    }

    #[test]
    fn a_request_or_first_frame_block_has_one_role() {
        let value = |key: &str| match key {
            OFFER_KEY | ACCEPT_KEY => json!({"models": ["draft"]}),
            MODEL_KEY => json!("draft"),
            SESSION_KEY => json!({"draft_prefill": null}),
            DESCRIPTOR_KEY => json!({"id": "s-1"}),
            _ => json!(true),
        };
        for (i, first) in ROLE_KEYS.iter().enumerate() {
            for second in &ROLE_KEYS[i + 1..] {
                let mut block = Map::new();
                block.insert(VERSION_KEY.to_string(), json!(1));
                block.insert(first.to_string(), value(first));
                block.insert(second.to_string(), value(second));
                let container = json!({BLOCK_KEY: block});
                let expected = format!("a block has one role, not `{first}` and `{second}`");
                for error in [
                    check_exchange_version(Some(&container)).unwrap_err(),
                    parse_offer(Some(&container)).unwrap_err(),
                    parse_acceptance(&container).unwrap_err(),
                    parse_prefill_model(Some(&container)).unwrap_err(),
                    parse_session(Some(&container)).unwrap_err(),
                    parse_target_decode(Some(&container)).unwrap_err(),
                ] {
                    assert!(
                        error.to_string().contains(&expected),
                        "{container}: {error}"
                    );
                }
            }
        }
        // `draft_decoder` is no role, and may stand beside `descriptor` only.
        let beside = json!({BLOCK_KEY: {"version": 1, "descriptor": 1, "draft_decoder": "dd-0"}});
        check_exchange_version(Some(&beside)).unwrap();
        for block in [
            json!({"version": 1, "draft_decoder": "dd-0"}),
            json!({"version": 1, "release_only": true, "draft_decoder": "dd-0"}),
            json!({"version": 1, "session": {}, "draft_decoder": "dd-0"}),
        ] {
            let error =
                check_exchange_version(Some(&json!({BLOCK_KEY: block.clone()}))).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("`draft_decoder` is allowed only beside `descriptor`"),
                "{block}: {error}"
            );
        }
        // Every block this module builds has one role.
        for block in [
            offer_block(&["target"]),
            accept_block(&["draft"]),
            prefill_block("draft"),
            session_request_block(None),
            release_block(),
        ] {
            check_exchange_version(Some(&json!({BLOCK_KEY: block}))).unwrap();
        }
    }

    #[test]
    fn card_capability_keys_are_read_leniently() {
        let block = |extra: Value| {
            let mut block = json!({"version": 1, "order": "session"});
            block
                .as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            match parse_block(&block).unwrap() {
                Block::V1(block) => block,
                other => panic!("{other:?}"),
            }
        };
        let none = block(json!({}));
        assert!(!none.release_only && !none.cache_salt);
        assert_eq!(none.release_timeout, None);

        let all = block(json!({
            "release_only": true,
            "cache_salt": true,
            "release_timeout_secs": 660
        }));
        assert!(all.release_only && all.cache_salt);
        assert_eq!(all.release_timeout, Some(Duration::from_secs(660)));
        assert_eq!(
            block(json!({"release_timeout_secs": 2.5})).release_timeout,
            Some(Duration::from_millis(2500))
        );
        // A value of the wrong kind counts as no key; the card is not refused.
        let wrong = block(json!({
            "release_only": "true",
            "cache_salt": 1,
            "release_timeout_secs": -1
        }));
        assert!(!wrong.release_only && !wrong.cache_salt);
        assert_eq!(wrong.release_timeout, None);
        assert_eq!(
            block(json!({"release_timeout_secs": "660"})).release_timeout,
            None
        );
        // A card's block may hold several role keys: the one-role rule is for requests and
        // first frames.
        assert!(parse_block(&json!({"version": 1, "release_only": true, "model": "m"})).is_ok());

        let keys = card(|card| {
            card.model_role = Some("draft".to_string());
            card.disagg_spec_decode = Some(json!({
                "version": 1,
                "cache_salt": true,
                "release_timeout_secs": 660
            }));
        })
        .spec_decode()
        .unwrap();
        assert!(keys.keeps_cache_salts_apart());
        assert_eq!(keys.release_timeout(), Some(Duration::from_secs(660)));
        assert!(!keys.takes_release());
        let target = card(|card| {
            card.model_role = Some("target".to_string());
            card.disagg_spec_decode =
                Some(json!({"version": 1, "order": "session", "release_only": true}));
        })
        .spec_decode()
        .unwrap();
        assert!(target.takes_release());
        assert!(!target.keeps_cache_salts_apart());
        assert_eq!(SpecDecodeCard::default().release_timeout(), None);
    }

    #[test]
    fn adapters_register_no_client_facing_model_type() {
        let surface = ModelType::Chat | ModelType::Completions;
        let draft = card(|card| card.model_role = Some(MODEL_ROLE_DRAFT.to_string()));
        assert_eq!(
            registered_model_type(&draft, WorkerType::Decode, surface),
            ModelType::empty()
        );
        // A draft prefill worker keeps its prefill marker; a target decoder its surface.
        assert_eq!(
            registered_model_type(&draft, WorkerType::Prefill, ModelType::Prefill),
            ModelType::Prefill
        );
        let target = card(|card| card.model_role = Some(MODEL_ROLE_TARGET.to_string()));
        assert_eq!(
            registered_model_type(&target, WorkerType::Decode, surface),
            surface
        );
        assert_eq!(
            registered_model_type(&card(|_| {}), WorkerType::Decode, surface),
            surface
        );
    }
}
