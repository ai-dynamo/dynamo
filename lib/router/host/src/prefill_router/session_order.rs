// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The session order of disaggregated speculative decoding.
//!
//! A target model whose decode workers publish `disagg_spec_decode` with `"order": "session"`
//! needs a draft session before its decode request. The draft model is a second model. Its
//! decode workers are the adapters: one request to an adapter is one draft session. Its prefill
//! workers stand for the draft prefill servers.
//!
//! For each request, [`PrefillRouter`] does these steps:
//!
//! 1. Make `seed` and `max_tokens` explicit. The draft decoder and the target decoder must
//!    sample with the same values, thus the two get the values of this request.
//! 2. Wait for a free session of an adapter. A request with a cache salt uses only an
//!    adapter that keeps the caches of two salts apart. The count of this step can be ahead
//!    of the draft decoder, which releases a session some time after the stop of a request.
//!    The adapter has the exact count: the adapter request of step 4 waits in the adapter
//!    until the draft decoder has a free session, and the adapter tries again when the draft
//!    decoder refuses a session. The session order thus sends the adapter request one time.
//! 3. Select the draft prefill server and read its `url`. No request goes to it. The cache
//!    salt is the namespace of the selection, as on the standard prefill path.
//! 4. Run the stock prefill leg and the adapter request at the same time. If the adapter
//!    request fails, the client request fails. The prefill leg can still complete its
//!    transfer, and only a decoder frees the blocks of a completed transfer. The session
//!    order thus waits for the end of the prefill leg and sends a release request to a target
//!    decoder for a completed transfer: the blocks then return to the pool.
//! 5. Send the decode request with the descriptor of the adapter, only to a target decoder
//!    that has the pairing tag of the adapter. A restriction of the request to some decoders
//!    stays: the request goes only to a decoder that is in the two sets. If there is no such
//!    decoder at this time, the request fails, and a release request goes out as in step 4.
//! 6. Stop the adapter request when the decode stream ends.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use dynamo_kv_hashing::routing::TokensWithHashes;
use dynamo_model_card::{
    local_model::runtime_config::ModelRuntimeConfig, model_card::ModelDeploymentCard,
};
use dynamo_router_protocol::worker::WorkerId;
use dynamo_runtime::{
    component::Endpoint,
    engine::AsyncEngineContext,
    error::{DynamoError, ErrorClass},
    pipeline::{
        AsyncEngineContextProvider, Context, ManyOut, PushRouter, PushRouterOptions,
        ResponseStream, RouterMode, async_trait,
    },
    protocols::{EndpointId, annotated::Annotated, maybe_error::MaybeError},
};
use dynamo_scheduler::host::RoutingConstraints;
use dynamo_state_sync::runtime_configs::RuntimeConfigWatch;
use futures::StreamExt;
use parking_lot::Mutex;
use serde_json::{Value, json};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use super::{PrefillReservation, PrefillRouter};
use crate::{LlmDispatch, routing_host::cancelled_error};
use dynamo_frontend_protocols::worker::llm_backend::{LLMEngineOutput, PreprocessedRequest};

/// Key of the block in cards, in `extra_args` and in the first frame of the adapter.
pub const DISAGG_SPEC_DECODE: &str = "disagg_spec_decode";
const VERSION: u64 = 1;
/// Card key of a target decoder: the name of the draft model.
const DRAFT_MODEL: &str = "draft_model";
/// Key of a decoder card and of the block of a decode request. A decode request with this key
/// is a release request. It has no draft session: the decoder only receives the blocks of a
/// completed prefill transfer, which releases them. A decoder that can do this has the key in
/// its card.
const RELEASE_ONLY: &str = "release_only";
/// Key of an adapter card. With it, the draft decoder and its draft prefill servers keep the
/// prefix caches of two cache salts apart.
const CACHE_SALT: &str = "cache_salt";
/// Time limit for the first frame of the adapter. The wait for a free session in the adapter
/// and the open step of the session are in this time.
const FIRST_FRAME_LIMIT: Duration = Duration::from_secs(30);

type LlmStream = ManyOut<Annotated<LLMEngineOutput>>;

/// The worker sets of a draft model.
#[derive(Clone)]
pub struct DraftModelPools {
    /// The decode endpoint of the draft model. Its workers are the adapters.
    pub adapters: Endpoint,
    /// The selection of a prefill worker of the draft model. `None` when the decode worker
    /// set of the draft model has no such selection.
    pub prefill: Option<Arc<dyn DraftPrefillSelector>>,
}

/// What the session order needs from the owner of the models: the worker sets of a draft
/// model. The model manager implements this trait.
pub trait DraftModelProvider: Send + Sync {
    /// The worker sets of the draft model `model`. `None` when the model has no decode worker
    /// set.
    fn draft_model_pools(&self, model: &str) -> Option<DraftModelPools>;
}

/// The prefill worker of the draft model that a selection gave.
pub struct DraftPrefillSelection {
    /// The booking of the worker. The drop of this value releases it.
    pub reservation: PrefillReservation,
    /// `url` of the card of the worker: the base URL of its draft prefill server.
    pub url: String,
}

/// The one operation that the session order needs from the prefill router of the draft
/// model.
#[async_trait]
pub trait DraftPrefillSelector: Send + Sync {
    /// Select a prefill worker of the draft model for the tokens: the KV-aware choice. No
    /// request goes to the worker. The cache salt of the request is the namespace of the
    /// choice and of its record: two salts do not share a predicted prefix. Return `None`
    /// when the selection gives no worker, or when the card of the worker has no URL.
    async fn select_draft_prefill(
        &self,
        request_id: &str,
        token_ids: &[u32],
        cache_salt: Option<&str>,
    ) -> Option<DraftPrefillSelection>;
}

/// Refuse the session order for a router mode that is not the KV mode. Only KV routing
/// applies `allowed_worker_ids`. In a different mode, a decode request can go to a decoder
/// that is not paired with the adapter of its session.
pub fn check_session_order_router_mode(router_mode: RouterMode) -> Result<()> {
    if !router_mode.is_kv_routing() {
        anyhow::bail!(
            "the session order of speculative decoding needs the KV router mode, and the \
             router mode is {router_mode:?}"
        );
    }
    Ok(())
}

/// Permit only `decoders` for the request. A restriction that the request has stays: the
/// result is the intersection of the two sets. Return false, and change nothing, when the
/// intersection is empty.
fn permit_only(request: &mut PreprocessedRequest, decoders: HashSet<WorkerId>) -> bool {
    let routing = request.routing_mut();
    let permitted: HashSet<WorkerId> = match &routing.allowed_worker_ids {
        Some(allowed) => decoders.intersection(allowed).copied().collect(),
        None => decoders,
    };
    if permitted.is_empty() {
        return false;
    }
    routing.allowed_worker_ids = Some(permitted);
    true
}

/// Return the draft model when the card of a decode worker asks for the session order.
pub fn session_draft_model(card: &ModelDeploymentCard) -> Option<String> {
    let data = &card.runtime_config.runtime_data;
    let block = data.get(DISAGG_SPEC_DECODE)?;
    if block.get("version")?.as_u64()? != VERSION || block.get("order")?.as_str()? != "session" {
        return None;
    }
    Some(data.get(DRAFT_MODEL)?.as_str()?.to_string())
}

fn block(config: &ModelRuntimeConfig) -> Option<&Value> {
    config.runtime_data.get(DISAGG_SPEC_DECODE)
}

fn pairing(config: &ModelRuntimeConfig) -> Option<&str> {
    block(config)?.get("pairing")?.as_str()
}

/// An error of the draft side. The migration stage does not try this class again.
fn draft_error(message: String) -> DynamoError {
    DynamoError::builder()
        .class(ErrorClass::Unavailable)
        .message(message)
        .build()
}

/// The error of an adapter that refused the session. The refusal of a full draft decoder
/// stays a capacity error: the client then gets the overload status, and the request is not
/// sent again to a different worker. Each other refusal is `Unavailable`.
fn refusal(adapter_id: WorkerId, error: &DynamoError) -> DynamoError {
    let class = if error.class() == ErrorClass::CapacityExhausted {
        ErrorClass::ResourceExhausted
    } else {
        ErrorClass::Unavailable
    };
    DynamoError::builder()
        .class(class)
        .message(format!("adapter {adapter_id} refused the session: {error}"))
        .build()
}

/// Put the block into `extra_args` of the request.
fn set_block(request: &mut PreprocessedRequest, value: Value) {
    let mut extra_args = request
        .extra_args
        .take()
        .filter(Value::is_object)
        .unwrap_or_else(|| json!({}));
    extra_args[DISAGG_SPEC_DECODE] = value;
    request.extra_args = Some(extra_args);
}

/// The path to the adapters: the decode endpoint of the draft model.
struct Adapters {
    endpoint_id: EndpointId,
    router: PushRouter<PreprocessedRequest, Annotated<LLMEngineOutput>>,
    configs: RuntimeConfigWatch,
}

/// The session order of one target model. Install it with
/// [`PrefillRouter::set_session_order`].
pub struct SessionOrder {
    draft_model: String,
    /// Finds the worker sets of the draft model.
    draft_models: Arc<dyn DraftModelProvider>,
    /// Cards of the target decoders. Each card has the pairing tag of its decoder.
    decoders: RuntimeConfigWatch,
    /// Context length of the target model, for the default of `max_tokens`.
    context_length: u32,
    /// Open adapter requests: one semaphore with `sessions` permits for each adapter.
    sessions: Mutex<HashMap<WorkerId, Arc<Semaphore>>>,
    adapters: tokio::sync::Mutex<Option<Arc<Adapters>>>,
    /// Final hop to the adapters. `None` uses the request plane.
    pub(super) dispatch: Option<LlmDispatch>,
}

impl SessionOrder {
    pub fn new(
        draft_model: String,
        draft_models: Arc<dyn DraftModelProvider>,
        decoders: RuntimeConfigWatch,
        context_length: u32,
    ) -> Self {
        Self {
            draft_model,
            draft_models,
            decoders,
            context_length,
            sessions: Mutex::new(HashMap::new()),
            adapters: tokio::sync::Mutex::new(None),
            dispatch: None,
        }
    }

    /// Make `seed` and `max_tokens` explicit before the legs start. The draft decoder and the
    /// target decoder must sample with the same values. Without this step, the target decoder
    /// would use defaults of its own, and the draft decoder has no default: the adapter
    /// refuses a request that has no seed or no `max_tokens`.
    pub(super) fn make_explicit(&self, request: &mut PreprocessedRequest) {
        let prompt_len = request.token_ids.len() as u32;
        request
            .sampling_options
            .seed
            .get_or_insert_with(|| i64::from(rand::random::<u32>() >> 1));
        request
            .stop_conditions
            .max_tokens
            .get_or_insert(self.context_length.saturating_sub(prompt_len));
    }

    async fn adapters(
        &self,
        router: &PrefillRouter,
        pools: &DraftModelPools,
    ) -> Result<Arc<Adapters>> {
        let endpoint_id = pools.adapters.id();
        let mut adapters = self.adapters.lock().await;
        if let Some(adapters) = adapters.as_ref().filter(|a| a.endpoint_id == endpoint_id) {
            return Ok(adapters.clone());
        }
        let configs = router
            .provider
            .get_or_create_runtime_config_watcher(&pools.adapters)
            .await?;
        let router = PushRouter::from_client_with_options(
            pools.adapters.client().await?,
            RouterMode::Direct,
            PushRouterOptions {
                dispatch: self.dispatch.clone(),
                // The adapter request has no frames after the first one. The inactivity
                // limit of the fault detection must not end it or mark the adapter down.
                fault_detection: false,
                ..crate::plugins::push_router_options()
            },
        )
        .await?;
        let built = Arc::new(Adapters {
            endpoint_id,
            router,
            configs,
        });
        *adapters = Some(built.clone());
        Ok(built)
    }

    /// Get a session of an adapter and prepare the adapter request. The request starts in
    /// [`Session::first_frame`].
    pub(super) async fn open(
        &self,
        router: &PrefillRouter,
        request: &PreprocessedRequest,
        source: &Context<()>,
    ) -> Result<Session> {
        let client = source.context();
        let Some(pools) = self.draft_models.draft_model_pools(&self.draft_model) else {
            return Err(
                draft_error(format!("draft model {} has no adapter", self.draft_model)).into(),
            );
        };
        let adapters = self.adapters(router, &pools).await?;
        let cache_salt = request
            .routing
            .as_ref()
            .and_then(|routing| routing.cache_namespace.as_deref());

        let allowed = request
            .routing
            .as_ref()
            .and_then(|routing| routing.allowed_worker_ids.as_ref());

        let mut candidates = Vec::new();
        let mut mixes_salts = false;
        let mut not_permitted = false;
        {
            let decoders = self.decoders.borrow();
            for (adapter_id, config) in adapters.configs.borrow().iter() {
                let sessions = block(config).and_then(|block| block.get("sessions")?.as_u64());
                let (Some(tag), Some(sessions)) = (pairing(config), sessions) else {
                    continue;
                };
                // An adapter is of use only when a target decoder has its pairing tag.
                let mut paired = decoders
                    .iter()
                    .filter(|(_, decoder)| pairing(decoder) == Some(tag))
                    .map(|(decoder_id, _)| decoder_id)
                    .peekable();
                if paired.peek().is_none() {
                    continue;
                }
                // The request can permit only some decoders. The session is of use only
                // when the request permits a decoder of the pair.
                if let Some(allowed) = allowed
                    && !paired.any(|decoder_id| allowed.contains(decoder_id))
                {
                    not_permitted = true;
                    continue;
                }
                // A draft side without the capability has one prefix cache for all salts.
                if cache_salt.is_some()
                    && block(config).and_then(|block| block.get(CACHE_SALT)?.as_bool())
                        != Some(true)
                {
                    mixes_salts = true;
                    continue;
                }
                let semaphore = self
                    .sessions
                    .lock()
                    .entry(*adapter_id)
                    .or_insert_with(|| Arc::new(Semaphore::new(sessions as usize)))
                    .clone();
                candidates.push((*adapter_id, tag.to_string(), semaphore));
            }
        }
        if candidates.is_empty() && mixes_salts {
            let message = format!(
                "nvext.cache_salt is not available for this model: draft model {} does not \
                 keep the caches of two salts apart",
                self.draft_model
            );
            return Err(DynamoError::builder()
                .class(ErrorClass::InvalidRequest)
                .message(message.clone())
                .public_message(message)
                .build()
                .into());
        }
        if candidates.is_empty() && not_permitted {
            return Err(draft_error(format!(
                "the request permits no target decoder that is paired with an adapter of \
                 draft model {}",
                self.draft_model
            ))
            .into());
        }
        if candidates.is_empty() {
            return Err(draft_error(format!(
                "draft model {} has no adapter with a paired target decoder",
                self.draft_model
            ))
            .into());
        }
        // The adapter with the most free sessions is first.
        candidates
            .sort_by_key(|(_, _, semaphore)| std::cmp::Reverse(semaphore.available_permits()));
        let waits = candidates.into_iter().map(|(adapter_id, tag, semaphore)| {
            Box::pin(async move {
                let permit = semaphore.acquire_owned().await?;
                anyhow::Ok((adapter_id, tag, permit))
            })
        });
        let (adapter_id, pairing, permit) = tokio::select! {
            (admitted, _, _) = futures::future::select_all(waits) => admitted?,
            _ = client.stopped() => return Err(cancelled_error(client.id())),
        };

        let (reservation, draft_prefill_url) = match &pools.prefill {
            Some(prefill) => {
                let selection = prefill
                    .select_draft_prefill(source.id(), &request.token_ids, cache_salt)
                    .await;
                // The draft decoder cannot prepare a session of this configuration without
                // the URL. Fail here, before the two legs start: no target prefill then
                // runs for a session that cannot open.
                let Some(DraftPrefillSelection { reservation, url }) = selection else {
                    return Err(draft_error(format!(
                        "draft model {} has no draft prefill server with a URL for this request",
                        self.draft_model
                    ))
                    .into());
                };
                (Some(reservation), Some(url))
            }
            None => (None, None),
        };
        let mut block = json!({"version": VERSION});
        if let Some(url) = &draft_prefill_url {
            block["draft_prefill_url"] = json!(url);
        }
        let mut adapter_request = request.clone();
        set_block(&mut adapter_request, block);
        tracing::debug!(
            request_id = source.id(),
            adapter_id,
            pairing,
            ?draft_prefill_url,
            "Session order selected an adapter"
        );
        Ok(Session {
            adapter_id,
            pairing,
            adapters,
            decoders: self.decoders.clone(),
            context: None,
            request: Some(adapter_request),
            request_id: source.id().to_string(),
            metadata: source.metadata().clone(),
            stream: None,
            held: Some((permit, reservation)),
        })
    }
}

#[async_trait]
impl DraftPrefillSelector for PrefillRouter {
    /// The booking is the stock one of this router. The URL is `url` in the block of the
    /// card of the selected worker.
    async fn select_draft_prefill(
        &self,
        request_id: &str,
        token_ids: &[u32],
        cache_salt: Option<&str>,
    ) -> Option<DraftPrefillSelection> {
        let reservation = match self
            .reserve_prefill_worker(
                request_id,
                token_ids,
                None,
                None,
                cache_salt.map(str::to_owned),
                0.0,
                0,
                None,
                None,
                RoutingConstraints::default(),
            )
            .await
        {
            Ok(reservation) => reservation,
            Err(error) => {
                tracing::warn!(request_id, %error, "Session order found no draft prefill server");
                return None;
            }
        };
        // The booking sends no request through the routing step that writes a choice to the
        // predicted cache state. Write the choice here: the subsequent turn of a conversation
        // then goes to the server that has its prefix.
        if let Some(chooser) = self
            .binding()
            .and_then(|binding| binding.router.kv_router_if_enabled().cloned())
            && chooser.indexer().records_routing_decisions()
        {
            let mut tokens = TokensWithHashes::new(token_ids.to_vec(), chooser.block_size())
                .with_lookahead_tokens(chooser.lookahead_tokens());
            if let Some(salt) = cache_salt {
                tokens = tokens.with_cache_namespace(salt.to_owned());
            }
            if let Err(error) = chooser
                .record_query_only_routing_decision(tokens, reservation.worker())
                .await
            {
                tracing::warn!(request_id, %error, "Session order did not record the draft prefill choice");
            }
        }
        let url = self
            .binding()
            .and_then(|binding| {
                self.provider.worker_runtime_data(
                    &binding.endpoint_id,
                    reservation.worker_id(),
                    DISAGG_SPEC_DECODE,
                )
            })
            .and_then(|block| Some(block.get("url")?.as_str()?.to_string()));
        let Some(url) = url else {
            tracing::warn!(
                request_id,
                worker_id = reservation.worker_id(),
                "The card of the selected draft prefill worker has no URL"
            );
            return None;
        };
        Some(DraftPrefillSelection { reservation, url })
    }
}

/// One draft session: one open request to one adapter. The drop of the session stops the
/// adapter request.
pub(super) struct Session {
    adapter_id: WorkerId,
    pairing: String,
    adapters: Arc<Adapters>,
    decoders: RuntimeConfigWatch,
    /// Context of the adapter request. A stop of this context ends the draft session.
    context: Option<Arc<dyn AsyncEngineContext>>,
    /// The adapter request, until [`Session::first_frame`] sends it with the ID and the
    /// metadata of the client request.
    request: Option<PreprocessedRequest>,
    request_id: String,
    metadata: BTreeMap<String, String>,
    stream: Option<LlmStream>,
    /// The session count of the adapter and the booking of the draft prefill server.
    held: Option<(OwnedSemaphorePermit, Option<PrefillReservation>)>,
}

impl Session {
    /// Send the adapter request and read its first frame. Return the descriptor. The first
    /// frame does not go to the client.
    ///
    /// The request goes out one time. The adapter keeps it until its draft decoder has a
    /// free session, and the adapter tries the open step again when the draft decoder
    /// refuses a session. An error of the adapter is thus final for the client request.
    pub(super) async fn first_frame(&mut self) -> Result<Value> {
        let adapter_id = self.adapter_id;
        let Some(request) = self.request.take() else {
            return Err(draft_error(format!(
                "the request to adapter {adapter_id} is sent already"
            ))
            .into());
        };
        let request =
            Context::with_id_and_metadata(request, self.request_id.clone(), self.metadata.clone());
        self.context = Some(request.context());
        let first = async {
            match self.adapters.router.direct(request, adapter_id).await {
                Ok(stream) => Ok(self.stream.insert(stream).next().await),
                Err(error) => Err(draft_error(format!(
                    "the request to adapter {adapter_id} failed: {error:#}"
                ))),
            }
        };
        let frame = tokio::time::timeout(FIRST_FRAME_LIMIT, first)
            .await
            .map_err(|_| {
                draft_error(format!(
                    "adapter {adapter_id} sent no first frame in {} s",
                    FIRST_FRAME_LIMIT.as_secs()
                ))
            })??;
        let Some(frame) = frame else {
            return Err(draft_error(format!(
                "adapter {adapter_id} closed the request before the first frame"
            ))
            .into());
        };
        if let Some(error) = frame.err() {
            return Err(refusal(adapter_id, &error).into());
        }
        frame
            .data
            .and_then(|output| output.disaggregated_params)
            .and_then(|params| params.get(DISAGG_SPEC_DECODE)?.get("descriptor").cloned())
            .ok_or_else(|| {
                draft_error(format!(
                    "the first frame of adapter {adapter_id} has no descriptor"
                ))
                .into()
            })
    }

    /// The target decoders that have the pairing tag of the adapter.
    fn paired_decoders(&self) -> HashSet<WorkerId> {
        self.decoders
            .borrow()
            .iter()
            .filter(|(_, config)| pairing(config) == Some(self.pairing.as_str()))
            .map(|(decoder_id, _)| *decoder_id)
            .collect()
    }

    /// The target decoders that can do a release. A release has no draft session, thus the
    /// pairing tag does not apply: each decoder of the model can receive the blocks.
    fn release_decoders(&self) -> HashSet<WorkerId> {
        self.decoders
            .borrow()
            .iter()
            .filter(|(_, config)| {
                block(config).and_then(|block| block.get(RELEASE_ONLY)?.as_bool()) == Some(true)
            })
            .map(|(decoder_id, _)| *decoder_id)
            .collect()
    }

    /// Put the descriptor into the decode request. Permit only the target decoders that have
    /// the pairing tag of the adapter and that the request permits. Fail when there is no
    /// such decoder: the cards changed after the session opened.
    pub(super) fn prepare_decode(
        &self,
        request: &mut PreprocessedRequest,
        descriptor: Value,
    ) -> Result<(), DynamoError> {
        set_block(
            request,
            json!({"version": VERSION, "descriptor": descriptor}),
        );
        if permit_only(request, self.paired_decoders()) {
            return Ok(());
        }
        Err(draft_error(format!(
            "the request permits no target decoder that is paired with adapter {}",
            self.adapter_id
        )))
    }

    /// Make the decode request a release request. Permit only the target decoders that can
    /// do a release. Return false when the request permits no such decoder.
    pub(super) fn prepare_release(&self, request: &mut PreprocessedRequest) -> bool {
        set_block(request, json!({"version": VERSION, RELEASE_ONLY: true}));
        permit_only(request, self.release_decoders())
    }

    /// Wait until the adapter request fails. The adapter keeps the request open, thus an end
    /// of its stream is a failure.
    async fn failed(&mut self) -> DynamoError {
        let adapter_id = self.adapter_id;
        let Some(stream) = self.stream.as_mut() else {
            return std::future::pending().await;
        };
        loop {
            match stream.next().await {
                Some(frame) => {
                    if let Some(error) = frame.err() {
                        return draft_error(format!("adapter {adapter_id} failed: {error}"));
                    }
                }
                None => return draft_error(format!("adapter {adapter_id} closed the request")),
            }
        }
    }

    /// Pass the decode stream to the client and hold the session until that stream ends or
    /// the client drops it. A failure of the adapter request fails the client request and
    /// stops the decode leg.
    pub(super) fn guard(mut self, mut decode: LlmStream) -> LlmStream {
        let context = decode.context();
        let decode_context = context.clone();
        let stream = async_stream::stream! {
            let mut failed = false;
            while !failed {
                let item = tokio::select! {
                    biased;
                    item = decode.next() => item,
                    error = self.failed() => {
                        failed = true;
                        decode_context.stop_generating();
                        Some(Annotated::from_err(error))
                    }
                };
                match item {
                    Some(item) => yield item,
                    None => break,
                }
            }
        };
        ResponseStream::new(Box::pin(stream), context)
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        if let Some(context) = &self.context {
            context.stop_generating();
        }
        let held = self.held.take();
        // Hold the session count and the booking until the stream of the adapter request
        // ends. The stream can end at the stop, before the draft decoder released the
        // session. The adapter then makes the subsequent request wait.
        if let (Some(mut stream), Ok(runtime)) =
            (self.stream.take(), tokio::runtime::Handle::try_current())
        {
            runtime.spawn(async move {
                while stream.next().await.is_some() {}
                drop(held);
            });
        }
    }
}
