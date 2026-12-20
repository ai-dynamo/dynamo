// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Topology B of disaggregated speculative decoding: a session on a draft decoder, opened
//! through that draft decoder's adapter, beside the target's own prefill and decode.
//!
//! A request to a Topology B target takes the stock path, `PrefillRouter::prefill_and_decode`,
//! which runs the session's steps from here:
//!
//! 1. Fix the sampling values, the seed and `max_tokens` the client left open, so that the draft
//!    and target decoders sample with the same values. Choose an adapter with free session room
//!    whose draft decoder a live target decoder is paired with, where a target prefill worker can
//!    push that decoder its KV; a request with a cache salt only one that keeps salts apart.
//!    Plan decode on one such decoder, and send the adapter the session request while the
//!    target's prefill runs in that decoder's KV-transfer domain.
//! 2. Wait for both: the target prefill's handoff, and the adapter's "ready" frame within the
//!    session time limit.
//! 3. Dispatch decode with the session's block, in the shape of the adapter's "ready" block,
//!    to a target decoder paired with the session's draft decoder: the pairing taint in KV
//!    routing, a decoder chosen here in routing modes that ignore taints.
//! 4. Forward decode's tokens. When decode ends, for any reason, stop the session; the adapter
//!    drains in the background, within its release limit, so the client's response does not
//!    wait for it.
//! 5. A failure before decode, or the client leaving, stops the session. It stops the target
//!    prefill only as the stock path stops a prefill for a client that leaves: when the prefill
//!    worker and the decoders can both stop one at any time. Either way the attempt waits for
//!    the prefill to end, and a prefill that completed gets a release request: a decode
//!    request with the release block and `max_tokens` 1, sent stopped, so that a decoder in
//!    its domain takes the KV staged for it and frees it. A session or decoder lost during
//!    decode stops the other and fails with a reason Migration retries.
//!
//! Each attempt opens its own session, and dropping the attempt stops it. The client never sees
//! the adapter's "ready" frame.

use std::{collections::HashSet, sync::Arc, time::Duration};

use anyhow::Result;
use dynamo_frontend_protocols::{
    request_state::{
        migration::MigrationState,
        tracker::{RequestPhase, RequestTracker},
    },
    worker::{
        llm_backend::{LLMEngineOutput, PreprocessedRequest},
        preprocessor::RoutingHints,
    },
};
use dynamo_model_card::spec_decode::{self as format, SessionDescriptor, paired_draft_decoder};
use dynamo_runtime::{
    engine::EngineContextGuard,
    error::{BackendError, DynamoError, ErrorClass},
    pipeline::{
        AsyncEngineContext, AsyncEngineContextProvider, Context, ManyOut, ResponseStream,
        ServerStreamingEngine, context::Controller,
    },
    protocols::{annotated::Annotated, maybe_error::MaybeError},
};
use dynamo_scheduler::host::RoutingConstraints;
use futures::StreamExt;
use serde_json::Value;

use super::super::{
    PrefillBinding, PrefillOutcome, PrefillRouter, RemotePrefill, build_decode_router_override,
    decode_first::{ends_decode, prefill_attempt_context},
    handoff::{DECODE_DRAIN_TIMEOUT, end_decode},
    into_decode_request, merge_decode_topology_constraints,
};
use super::{
    DraftBinding, DraftBindings, DraftStage, OpenSessions, SamplingDefaults, domain::Decoder,
    inputs,
};
use crate::routing_host::{PrefillDispatch, cancelled_error};

/// The margin the background wait for a stopped session's stream adds to the adapter's
/// release limit.
const RELEASE_MARGIN: Duration = Duration::from_secs(30);
/// Bounds that wait for an adapter whose card gives no release limit.
const DEFAULT_SESSION_DRAIN_TIMEOUT: Duration = Duration::from_secs(900);

/// The stable reason of a worker's overload refusal, whatever its legacy type.
const WORKER_OVERLOADED_REASON: &str = "capacity.worker_overloaded";

/// A request to a Topology B target, checked by [`PrefillRouter::spec_decode_route`]. As visible
/// as `prefill_and_decode`, which takes it.
pub(crate) struct SessionRoute {
    pub(super) bindings: Arc<DraftBindings>,
    /// The target's context length, from its decoders' card.
    pub(super) context_length: Option<u32>,
    /// The sampling values the target model's generation config gives.
    pub(super) sampling_defaults: SamplingDefaults,
}

impl SessionRoute {
    /// Fix the sampling values, the seed and `max_tokens` the client left open, before either
    /// leg is built from `request`, so that the draft decoder and the target decoder sample with
    /// the same values: the temperature, `top_p` and `top_k` the target model's generation
    /// config gives, which its vLLM workers would take; a random 31-bit seed; and the target's
    /// context length less the prompt, at least 1. A client's own values stay. A sampling value
    /// the config does not give stays open, and the adapter, like vLLM, takes its neutral
    /// default.
    pub(crate) fn make_explicit(&self, request: &mut PreprocessedRequest) -> Result<()> {
        let options = &mut request.sampling_options;
        let defaults = self.sampling_defaults;
        options.temperature = options.temperature.or(defaults.temperature);
        options.top_p = options.top_p.or(defaults.top_p);
        options.top_k = options.top_k.or(defaults.top_k);
        if options.seed.is_none() {
            options.seed = Some(i64::from(rand::random::<u32>() >> 1));
        }
        if request.stop_conditions.max_tokens.is_none() {
            let context_length = self.context_length.ok_or_else(|| {
                anyhow::Error::from(
                    DynamoError::builder()
                        .class(ErrorClass::Unavailable)
                        .message(
                            "the target's card gives no context length, so the request needs \
                             max_tokens"
                                .to_string(),
                        )
                        .build(),
                )
            })?;
            let prompt = u32::try_from(request.token_ids.len()).unwrap_or(u32::MAX);
            request.stop_conditions.max_tokens = Some(context_length.saturating_sub(prompt).max(1));
        }
        Ok(())
    }
}

/// The adapter a session opens on.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Adapter {
    worker_id: u64,
    /// The draft decoder its pairing taint names.
    draft_decoder: String,
}

/// A live adapter, as the choice sees it.
struct Candidate<'a> {
    worker_id: u64,
    draft_decoder: &'a str,
    /// Its `max_num_seqs`; `None` when it publishes none.
    limit: Option<u64>,
}

/// Why no adapter can take a session.
#[derive(Debug, PartialEq, Eq)]
enum NoAdapter {
    /// No live adapter is paired with a wanted draft decoder.
    Unpaired,
    /// The live adapters' draft decoders are paired only with decoders whose KV-transfer domain
    /// holds no target prefill worker the request can reach.
    OutOfDomain,
    /// Every paired adapter is at its session limit, or held back as overloaded.
    Full,
    /// Every paired adapter failed an earlier attempt of the request.
    Tried,
}

/// The adapters with the most free session room among those paired with a `wanted` draft
/// decoder that the request has not `tried`. An adapter's room is its limit less the sessions
/// this frontend has open on it. `out_of_domain` holds the draft decoders whose live decoders
/// were left out only for their KV-transfer domain; `tried` holds the workers an earlier
/// attempt of the request failed on, which Migration's retry skips.
fn roomiest<'a>(
    candidates: impl IntoIterator<Item = Candidate<'a>>,
    wanted: &HashSet<String>,
    out_of_domain: &HashSet<String>,
    tried: &[u64],
    open: impl Fn(u64) -> usize,
) -> Result<Vec<(u64, &'a str)>, NoAdapter> {
    let mut paired = false;
    let mut skipped = false;
    let mut elsewhere = false;
    let mut best = Vec::new();
    let mut best_room = 0;
    for candidate in candidates {
        if !wanted.contains(candidate.draft_decoder) {
            elsewhere |= out_of_domain.contains(candidate.draft_decoder);
            continue;
        }
        if tried.contains(&candidate.worker_id) {
            skipped = true;
            continue;
        }
        paired = true;
        let room = candidate.limit.map_or(u64::MAX, |limit| {
            limit.saturating_sub(open(candidate.worker_id) as u64)
        });
        if room == 0 || room < best_room {
            continue;
        }
        if room > best_room {
            best.clear();
            best_room = room;
        }
        best.push((candidate.worker_id, candidate.draft_decoder));
    }
    match (best.is_empty(), paired, skipped, elsewhere) {
        (false, ..) => Ok(best),
        (true, true, ..) => Err(NoAdapter::Full),
        (true, false, true, _) => Err(NoAdapter::Tried),
        (true, false, false, true) => Err(NoAdapter::OutOfDomain),
        (true, false, false, false) => Err(NoAdapter::Unpaired),
    }
}

/// A target decoder a session's decode can go to, and the draft decoder it is paired with.
struct PairedDecoder {
    decoder: Decoder,
    draft_decoder: String,
}

/// The target decoders a session can be planned on.
#[derive(Default)]
struct SessionDecoders {
    /// Those decode can go to.
    usable: Vec<PairedDecoder>,
    /// The draft decoders of live decoders left out only for their KV-transfer domain.
    out_of_domain: HashSet<String>,
}

/// One session counted against its adapter's room, until dropped.
struct SessionSlot {
    sessions: OpenSessions,
    adapter: u64,
}

impl SessionSlot {
    /// Count a session on `adapter`; `sessions` must be locked by the caller's choice.
    fn take(
        sessions: &OpenSessions,
        open: &mut std::collections::HashMap<u64, usize>,
        adapter: u64,
    ) -> Self {
        *open.entry(adapter).or_default() += 1;
        Self {
            sessions: sessions.clone(),
            adapter,
        }
    }
}

impl Drop for SessionSlot {
    fn drop(&mut self) {
        let mut open = self.sessions.lock();
        if let Some(count) = open.get_mut(&self.adapter) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                open.remove(&self.adapter);
            }
        }
    }
}

/// A session request's stream. Dropping it stops the session, and drains the adapter's stream
/// in the background, so that its slot is held until the adapter has closed the session.
struct Session {
    stream: Option<ManyOut<Annotated<LLMEngineOutput>>>,
    slot: Option<SessionSlot>,
    adapter: Adapter,
    task_guard: Option<EngineContextGuard>,
    /// Bounds the background drain: the adapter's release limit and a margin.
    drain_timeout: Duration,
}

impl Session {
    fn stream(&mut self) -> &mut ManyOut<Annotated<LLMEngineOutput>> {
        self.stream
            .as_mut()
            .expect("a session's stream is taken only when it is dropped")
    }

    /// The adapter's "ready" frame.
    async fn ready(&mut self) -> Result<SessionDescriptor> {
        let first = self.stream().next().await;
        read_ready(first, &self.adapter)
    }

    /// Wait until the session is lost: the adapter's stream fails, or ends although the session
    /// was not stopped. Any other frame is ignored.
    async fn lost(&mut self) -> DynamoError {
        loop {
            match self.stream().next().await {
                Some(item) => {
                    if let Some(error) = item.err() {
                        return error;
                    }
                }
                None => {
                    return backend_error(
                        BackendError::StreamIncomplete,
                        "the adapter's stream ended while its session was in use".to_string(),
                    );
                }
            }
        }
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let Some(mut stream) = self.stream.take() else {
            return;
        };
        stream.context().stop_generating();
        let slot = self.slot.take();
        let task_guard = self.task_guard.take();
        let drain_timeout = self.drain_timeout;
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return;
        };
        runtime.spawn(async move {
            let _task_guard = task_guard;
            let _slot = slot;
            let drained = tokio::time::timeout(drain_timeout, async {
                while stream.next().await.is_some() {}
            })
            .await;
            if drained.is_err() {
                tracing::warn!(
                    request_id = %stream.context().id(),
                    timeout_secs = drain_timeout.as_secs(),
                    "A stopped speculative-decoding session's adapter did not end its stream"
                );
            }
        });
    }
}

/// Stops a request context when dropped, unless disarmed.
struct StopOnDrop(Option<Arc<dyn AsyncEngineContext>>);

impl StopOnDrop {
    fn disarm(mut self) {
        self.0 = None;
    }
}

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        if let Some(context) = self.0.take() {
            context.stop_generating();
        }
    }
}

/// A Topology B request's session, planned before either leg starts: the adapter it opens on,
/// counted against the adapter's room, and its request.
pub(in crate::prefill_router) struct SessionPlan {
    adapters: Arc<DraftBinding>,
    adapter: Adapter,
    slot: SessionSlot,
    request: Context<PreprocessedRequest>,
    timeout: Duration,
    /// The target request's, where Migration learns of a failed adapter.
    migration_state: Option<MigrationState>,
    /// The client's request context.
    client: Arc<dyn AsyncEngineContext>,
    /// The context `dispatch_prefill` arms the stock stop rule on, in place of the client's:
    /// the client's stops reach it, and so does the attempt's failure before decode.
    attempt: Arc<dyn AsyncEngineContext>,
}

impl SessionPlan {
    /// The context whose stop stops the target prefill under the stock rule.
    pub(in crate::prefill_router) fn prefill_stop(&self) -> Arc<dyn AsyncEngineContext> {
        self.attempt.clone()
    }
}

/// How a session and the target prefill beside it ended before decode.
pub(in crate::prefill_router) enum SessionStart {
    /// Both are ready: decode joins the session.
    Ready(RemotePrefill, Box<OpenSession>),
    /// The target prefill failed, before any session failure, which fails the request as on
    /// the stock path. The session is stopped.
    PrefillFailed(anyhow::Error),
    /// The attempt failed before decode with this error, and the target prefill has ended:
    /// with its outcome, unless it failed.
    Failed(anyhow::Error, Option<RemotePrefill>),
}

/// Why a session's attempt fails before decode.
enum EndedEarly {
    /// The client left.
    ClientLeft,
    /// The session failed, its "ready" came late, or no paired decoder is left for decode.
    SessionFailed(anyhow::Error),
}

/// A session reported ready, for the decode that joins it.
pub(in crate::prefill_router) struct OpenSession {
    session: Session,
    descriptor: SessionDescriptor,
    /// The paired decoder decode is pinned to, in a routing mode that ignores taints.
    pin: Option<u64>,
    client: Arc<dyn AsyncEngineContext>,
    migration_state: Option<MigrationState>,
}

impl OpenSession {
    /// Point `decode` at the session: its block, the pairing taint as a required taint, and
    /// the pin.
    pub(in crate::prefill_router) fn prepare_decode(&self, decode: &mut PreprocessedRequest) {
        format::set_request_block(&mut decode.extra_args, self.descriptor.block());
        let draft_decoder = &self.session.adapter.draft_decoder;
        let routing = decode.routing_mut();
        routing
            .routing_constraints
            .get_or_insert_with(RoutingConstraints::default)
            .required_taints
            .insert(format::draft_decoder_taint(draft_decoder));
        if let Some(worker_id) = self.pin {
            routing.decode_worker_id = Some(worker_id);
        }
        tracing::debug!(
            request_id = %self.client.id(),
            adapter = self.session.adapter.worker_id,
            draft_decoder = %draft_decoder,
            decoder = ?self.pin,
            "Speculative-decoding session ready; dispatching decode"
        );
    }

    /// Forward `decode` while watching the session, as [`watch_session`] does.
    pub(in crate::prefill_router) fn watch(
        self,
        decode: ManyOut<Annotated<LLMEngineOutput>>,
    ) -> ManyOut<Annotated<LLMEngineOutput>> {
        watch_session(decode, self.session, self.client, self.migration_state)
    }
}

impl PrefillRouter {
    /// Plan the session of a request to a Topology B target, before either leg starts: the
    /// adapter and the decoder decode is planned on, as [`Self::choose_adapter`] chooses them,
    /// and the draft prefill server when this frontend chooses one. The session counts against
    /// the adapter from now on. Keeps the target's `prefill` in that decoder's KV-transfer
    /// domain.
    pub(in crate::prefill_router) fn plan_session(
        &self,
        route: SessionRoute,
        request: &PreprocessedRequest,
        context: &Context<()>,
        binding: &PrefillBinding,
        prefill: &mut PreprocessedRequest,
    ) -> Result<SessionPlan> {
        let SessionRoute { bindings, .. } = route;
        let settings = self.spec_decode_settings();
        let draft_model = bindings
            .draft_model()
            .ok_or_else(|| no_adapter_error("", &NoAdapter::Unpaired))?
            .to_string();
        let adapters = bindings
            .stage(DraftStage::Adapter)
            .ok_or_else(|| no_adapter_error(&draft_model, &NoAdapter::Unpaired))?
            .clone();
        // Every adapter of the set shares one card, and so whether it keeps salts apart.
        if cache_salt(request).is_some() && !adapters.cache_salt {
            return Err(unsalted_adapters_error(&draft_model));
        }
        let draft_prefill = if settings.choose_draft_prefill {
            Some(choose_draft_prefill_server(&bindings, &draft_model)?)
        } else {
            None
        };
        let decoders = self.session_decoders(request, binding);
        let migration_state = request.migration_state.clone();
        let (adapter, slot, decoder) =
            self.choose_adapter(&adapters, decoders, &draft_model, migration_state.as_ref())?;
        let session_request = prefill_attempt_context(
            session_request(request, &draft_model, draft_prefill, adapter.worker_id),
            context,
        )?;

        // Migration's exclusions are for the worker that failed. A failed session can stop the
        // target prefill, and recording that prefill's worker as failed can leave the retry no
        // prefill worker: as in decode-first, the prefill takes no part in them.
        prefill.migration_state = None;
        // KV flows prefill -> decode: keep the prefill in the KV-transfer domain of the decoder
        // decode was planned on, so that a decoder paired with the session's draft decoder can
        // take its KV.
        if let Some(constraints) = decoder.constraints.clone() {
            merge_decode_topology_constraints(prefill, constraints);
        }
        self.pin_prefill_in_domain(binding, &decoder, prefill);

        let client = context.context();
        let attempt: Arc<dyn AsyncEngineContext> =
            Arc::new(Controller::new(client.id().to_string()));
        client.link_child(attempt.clone());
        // A link passes on only the stops that come after it.
        if client.is_killed() {
            attempt.kill();
        } else if client.is_stopped() {
            attempt.stop_generating();
        }
        Ok(SessionPlan {
            adapters,
            adapter,
            slot,
            request: session_request,
            timeout: settings.session_timeout,
            migration_state,
            client,
            attempt,
        })
    }

    /// Send `plan`'s session request while the target's `prefill` runs, and wait for both: the
    /// prefill's outcome, and the adapter's "ready" frame within the session time limit. Then
    /// choose the paired decoder decode is pinned to, in a routing mode that ignores taints.
    ///
    /// Before decode, the session can fail, its "ready" can come late, the client can leave,
    /// or no paired decoder can be left in the prefill worker's domain. Each stops the session,
    /// and stops the target prefill only as the stock path stops it for a client that leaves:
    /// `dispatch_prefill` armed that rule on the plan's attempt context, which is stopped here.
    /// The attempt then fails once the prefill has ended, however long that takes, as the stock
    /// path waits for a prefill; its outcome tells whether it left KV staged. The attempt fails
    /// with the first error. When the client left, it fails as on the stock path: with the
    /// prefill's own error when the prefill failed, and as cancelled otherwise.
    pub(in crate::prefill_router) async fn start_session(
        &self,
        plan: SessionPlan,
        prefill: impl Future<Output = Result<RemotePrefill>>,
        request: &PreprocessedRequest,
    ) -> SessionStart {
        let SessionPlan {
            adapters,
            adapter,
            slot,
            request: session_request,
            timeout,
            migration_state,
            client,
            attempt,
        } = plan;
        let adapter_id = adapter.worker_id;
        // Boxed: inline, these futures overflow a worker thread's stack in debug builds.
        let mut prefill = Box::pin(prefill);
        let mut opening = Box::pin(tokio::time::timeout(
            timeout,
            open_session(
                adapters,
                session_request,
                adapter,
                slot,
                self.task_guard.clone(),
            ),
        ));
        let watched = client.clone();
        let stopped = watched.stopped();
        tokio::pin!(stopped);
        let mut prefilled = None;
        let mut opened = None;
        let failure = loop {
            if prefilled.is_some() && opened.is_some() {
                break None;
            }
            tokio::select! {
                biased;
                // First, so that a failure at the same time does not lose the prefill's outcome.
                result = &mut prefill, if prefilled.is_none() => match result {
                    Ok(remote) => prefilled = Some(remote),
                    Err(error) => return SessionStart::PrefillFailed(error),
                },
                _ = &mut stopped => break Some(EndedEarly::ClientLeft),
                result = &mut opening, if opened.is_none() => {
                    let error = match result {
                        Ok(Ok(open)) => {
                            opened = Some(open);
                            continue;
                        }
                        Ok(Err(error)) => error,
                        Err(_) => session_timeout_error(timeout).into(),
                    };
                    record_adapter_failure(migration_state.as_ref(), adapter_id, error.as_ref());
                    break Some(EndedEarly::SessionFailed(error));
                },
            }
        };
        let (failure, prefilled) = match failure {
            Some(failure) => (failure, prefilled),
            None => {
                let (Some(remote), Some((session, descriptor))) = (prefilled, opened.take()) else {
                    unreachable!("the wait ends with both or a failure");
                };
                // A prefill that ended the request needs no decoder.
                let pin = match remote.outcome {
                    PrefillOutcome::Terminal { .. } => Ok(None),
                    _ => self.paired_decoder_pin(
                        request,
                        &session.adapter.draft_decoder,
                        remote.topology_constraints.as_ref(),
                    ),
                };
                match pin {
                    Ok(pin) => {
                        let session = OpenSession {
                            session,
                            descriptor,
                            pin,
                            client,
                            migration_state,
                        };
                        return SessionStart::Ready(remote, Box::new(session));
                    }
                    Err(error) => (EndedEarly::SessionFailed(error), Some(remote)),
                }
            }
        };
        // Stop the session, opened or not, and the target prefill under the stock rule; then
        // learn from the prefill's outcome whether it left KV staged.
        drop(opened);
        drop(opening);
        attempt.stop_generating();
        let prefilled = match prefilled {
            Some(remote) => Ok(remote),
            None => prefill.await,
        };
        match (failure, prefilled) {
            (EndedEarly::SessionFailed(error), prefilled) => {
                SessionStart::Failed(error, prefilled.ok())
            }
            (EndedEarly::ClientLeft, Err(error)) => SessionStart::PrefillFailed(error),
            (EndedEarly::ClientLeft, Ok(remote)) => {
                SessionStart::Failed(cancelled_error(client.id()), Some(remote))
            }
        }
    }

    /// The target decoders a session's decode can go to, with the draft decoder each is paired
    /// with: the decoder the request names, when it names one; otherwise each live one that
    /// Migration has not excluded and whose KV-transfer domain holds a target prefill worker
    /// the request can reach. With no such worker live, the domain is left to the prefill's
    /// own dispatch.
    fn session_decoders(
        &self,
        request: &PreprocessedRequest,
        binding: &PrefillBinding,
    ) -> SessionDecoders {
        let Some(decoders) = self.spec_decode.decoders.get() else {
            return SessionDecoders::default();
        };
        let named = named_decoder(request);
        // Read the pairings first: the provider reads the same configs.
        let paired = {
            let configs = decoders.configs.borrow();
            let paired_with = |worker_id: u64| {
                let draft_decoder = paired_draft_decoder(&configs.get(&worker_id)?.taints)?;
                Some((worker_id, draft_decoder.to_string()))
            };
            match named {
                Some(worker_id) => paired_with(worker_id).into_iter().collect::<Vec<_>>(),
                None => {
                    // A retry's decode cannot go to a decoder an earlier attempt failed on, so
                    // neither does its session go to that decoder's draft decoder.
                    let excluded = request
                        .migration_state
                        .as_ref()
                        .map(MigrationState::excluded_worker_ids)
                        .unwrap_or_default();
                    decoders
                        .live
                        .borrow()
                        .iter()
                        .copied()
                        .filter(|worker_id| !excluded.contains(worker_id))
                        .filter_map(paired_with)
                        .collect()
                }
            }
        };
        let domains = match named {
            // The request's own router chose the decoder.
            Some(_) => Vec::new(),
            None => self.prefill_domains(binding, request),
        };
        let mut found = SessionDecoders::default();
        for (worker_id, draft_decoder) in paired {
            let constraints = self
                .provider
                .kv_transfer_constraints(&decoders.endpoint_id, worker_id);
            let decoder = match constraints {
                Ok(constraints) => Decoder {
                    worker_id,
                    constraints,
                },
                // A named decoder is the request's to choose; any other has no domain a
                // prefill worker can be checked against.
                Err(_) if named.is_some() => Decoder {
                    worker_id,
                    constraints: None,
                },
                Err(_) => {
                    found.out_of_domain.insert(draft_decoder);
                    continue;
                }
            };
            if domains.is_empty() || decoder.in_any(&domains) {
                found.usable.push(PairedDecoder {
                    decoder,
                    draft_decoder,
                });
            } else {
                found.out_of_domain.insert(draft_decoder);
            }
        }
        found
    }

    /// Choose the adapter for a session: a live one paired with the draft decoder of one of
    /// `decoders` that no earlier attempt of the request failed on, with the most free session
    /// room, at random among equals; and the decoder, among those paired with it, that decode
    /// is planned on, at random. The session counts against the adapter from now on. With
    /// every paired adapter tried, the request fails as routing fails a retry with no untried
    /// worker left.
    fn choose_adapter(
        &self,
        adapters: &DraftBinding,
        decoders: SessionDecoders,
        draft_model: &str,
        migration_state: Option<&MigrationState>,
    ) -> Result<(Adapter, SessionSlot, Decoder)> {
        let wanted = decoders
            .usable
            .iter()
            .map(|paired| paired.draft_decoder.clone())
            .collect::<HashSet<_>>();
        let tried = migration_state
            .map(MigrationState::excluded_worker_ids)
            .unwrap_or_default();
        let mut live = adapters.live_worker_ids().into_iter().collect::<Vec<_>>();
        live.sort_unstable();
        // Routing refuses a dispatch to an adapter it holds back as overloaded, as it does for
        // a second after the adapter's gate refused a session: until then it has no room.
        let overloaded = adapters.binding.router.overloaded_worker_ids();
        let (adapter, slot) = {
            let configs = adapters.configs.borrow();
            let candidates = live.into_iter().filter_map(|worker_id| {
                let config = configs.get(&worker_id)?;
                Some(Candidate {
                    worker_id,
                    draft_decoder: paired_draft_decoder(&config.taints)?,
                    limit: if overloaded.contains(&worker_id) {
                        Some(0)
                    } else {
                        config.max_num_seqs
                    },
                })
            });
            let sessions = &self.spec_decode.sessions;
            let mut open = sessions.lock();
            let best = roomiest(
                candidates,
                &wanted,
                &decoders.out_of_domain,
                &tried,
                |worker_id| open.get(&worker_id).copied().unwrap_or(0),
            )
            .map_err(|reason| match reason {
                NoAdapter::Tried => migration_state
                    .and_then(MigrationState::exhausted_error)
                    .map(anyhow::Error::from)
                    .unwrap_or_else(|| no_adapter_error(draft_model, &reason)),
                reason => no_adapter_error(draft_model, &reason),
            })?;
            let (worker_id, draft_decoder) = best[rand::random_range(0..best.len())];
            let adapter = Adapter {
                worker_id,
                draft_decoder: draft_decoder.to_string(),
            };
            let slot = SessionSlot::take(sessions, &mut open, worker_id);
            (adapter, slot)
        };
        let mut planned = decoders
            .usable
            .into_iter()
            .filter(|paired| paired.draft_decoder == adapter.draft_decoder)
            .map(|paired| paired.decoder)
            .collect::<Vec<_>>();
        if planned.is_empty() {
            // Unreachable: the adapter was chosen for its draft decoder's usable decoders.
            return Err(no_adapter_error(draft_model, &NoAdapter::Unpaired));
        }
        let decoder = planned.swap_remove(rand::random_range(0..planned.len()));
        Ok((adapter, slot, decoder))
    }

    /// Whether decode's routing chooses the decoder itself: KV routing honors the pairing taint
    /// and the domain, Direct routing and a request that names its decoder choose it.
    fn decode_routing_chooses(&self, request: &PreprocessedRequest) -> bool {
        self.decode_router_mode.is_kv_routing()
            || self.decode_router_mode.is_direct_routing()
            || named_decoder(request).is_some()
    }

    /// The target decoder decode is pinned to in a routing mode that ignores taints: a live one
    /// paired with `draft_decoder`, in the target prefill worker's KV-transfer `domain`, that
    /// Migration has not excluded, at random. `None` where decode's routing chooses.
    fn paired_decoder_pin(
        &self,
        request: &PreprocessedRequest,
        draft_decoder: &str,
        domain: Option<&RoutingConstraints>,
    ) -> Result<Option<u64>> {
        if self.decode_routing_chooses(request) {
            return Ok(None);
        }
        match self.decoder_in_domain(request, Some(draft_decoder), domain) {
            Some(worker_id) => Ok(Some(worker_id)),
            None => Err(DynamoError::builder()
                .class(ErrorClass::WorkerUnavailable)
                .message(format!(
                    "no live target decoder in the target prefill worker's KV-transfer domain \
                     is paired with draft decoder {draft_decoder:?}"
                ))
                .build()
                .into()),
        }
    }

    /// A live target decoder in the KV-transfer `domain` that Migration has not excluded, at
    /// random, paired with `draft_decoder` when one is given.
    fn decoder_in_domain(
        &self,
        request: &PreprocessedRequest,
        draft_decoder: Option<&str>,
        domain: Option<&RoutingConstraints>,
    ) -> Option<u64> {
        let decoders = self.spec_decode.decoders.get()?;
        let excluded = request
            .migration_state
            .as_ref()
            .map(MigrationState::excluded_worker_ids)
            .unwrap_or_default();
        let configs = decoders.configs.borrow();
        let mut found = decoders
            .live
            .borrow()
            .iter()
            .copied()
            .filter(|worker_id| {
                !excluded.contains(worker_id)
                    && configs.get(worker_id).is_some_and(|config| {
                        draft_decoder.is_none_or(|draft_decoder| {
                            paired_draft_decoder(&config.taints) == Some(draft_decoder)
                        }) && domain.is_none_or(|domain| {
                            domain.is_compatible_with_worker_taints(&config.taints)
                        })
                    })
            })
            .collect::<Vec<_>>();
        if found.is_empty() {
            return None;
        }
        found.sort_unstable();
        Some(found[rand::random_range(0..found.len())])
    }

    /// Send the release request of a target prefill that completed and left KV staged for it:
    /// its decode request with the release block and `max_tokens` 1, stopped, so that a
    /// decoder in the prefill worker's KV-transfer domain takes that KV and frees it, and wait
    /// for it to end. It carries no session and no pairing. It goes only to a target decoder
    /// that can take the KV and whose card says it takes a release request; without one, the
    /// KV stays staged until the prefill worker's own timeout, and a warning says so. When
    /// Migration can retry the attempt's failure (`migratable`), the stop is marked as one for
    /// a retry, as [`end_decode`] marks it. Any other outcome, a bootstrap handoff or a
    /// terminal output, gets no release.
    pub(in crate::prefill_router) async fn free_staged_kv(
        &self,
        req: PreprocessedRequest,
        remote: RemotePrefill,
        tracker: &RequestTracker,
        context: Context<()>,
        next: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>>,
        migratable: bool,
    ) {
        let RemotePrefill {
            outcome,
            topology_constraints,
            ..
        } = remote;
        if !matches!(outcome, PrefillOutcome::Completed { .. }) {
            return;
        }
        let request_id = context.context().id().to_string();
        if !self
            .spec_decode
            .decoders
            .get()
            .is_some_and(|decoders| decoders.takes_release)
        {
            tracing::warn!(
                request_id,
                "The target decoders' card does not say `release_only: true`, so no release \
                 request frees a failed session's staged KV; it stays until the prefill \
                 worker's own timeout"
            );
            return;
        }
        // Any decoder in the domain can take the KV: a release needs no session.
        let Some(decoder) = self.decoder_in_domain(&req, None, topology_constraints.as_ref())
        else {
            tracing::warn!(
                request_id,
                "No live target decoder can take a failed session's staged KV, so no release \
                 request frees it; it stays until the prefill worker's own timeout"
            );
            return;
        };
        {
            let _decode_permit = tracker.set_phase(RequestPhase::Decode).await;
        }
        let migration_state = req.migration_state.clone();
        // A routing mode that ignores taints would ignore the domain: pin the release to the
        // decoder found in it.
        let pin = (topology_constraints.is_some() && !self.decode_routing_chooses(&req))
            .then_some(decoder);
        let mut decode_req = into_decode_request(req, outcome);
        if let Some(topology_constraints) = topology_constraints {
            merge_decode_topology_constraints(&mut decode_req, topology_constraints);
        }
        if let Some(worker_id) = pin {
            decode_req.routing_mut().decode_worker_id = Some(worker_id);
        }
        format::set_request_block(&mut decode_req.extra_args, format::release_block());
        decode_req.stop_conditions.max_tokens = Some(1);
        let existing_override = decode_req.router_config_override.take();
        decode_req.router_config_override = Some(build_decode_router_override(
            existing_override,
            self.conditional_disagg_policy.is_enabled(),
        ));
        let request_context = context.context();
        let retry = migration_state.as_ref().filter(|_| migratable);
        if let Some(state) = retry {
            state.mark_stop_for_retry();
        }
        request_context.stop_generating();
        match next.generate(context.map(|_| decode_req)).await {
            Ok(mut decode) => {
                decode.context().stop_generating();
                let drained = tokio::time::timeout(DECODE_DRAIN_TIMEOUT, async {
                    while decode.next().await.is_some() {}
                })
                .await;
                if drained.is_err() {
                    tracing::warn!(
                        request_id = %request_context.id(),
                        timeout_secs = DECODE_DRAIN_TIMEOUT.as_secs(),
                        "A release request freeing staged KV did not end; a retry may find its \
                         booking"
                    );
                }
            }
            Err(error) => tracing::warn!(
                request_id = %request_context.id(),
                %error,
                "The release request that frees a target prefill's staged KV was not sent"
            ),
        }
        if let Some(state) = retry {
            state.take_stop_for_retry();
        }
    }
}

/// Send the session request to its adapter, and read the adapter's "ready" frame. Dropping
/// this future stops the session.
async fn open_session(
    adapters: Arc<DraftBinding>,
    request: Context<PreprocessedRequest>,
    adapter: Adapter,
    slot: SessionSlot,
    task_guard: Option<EngineContextGuard>,
) -> Result<(Session, SessionDescriptor)> {
    let stop = StopOnDrop(Some(request.context()));
    if let Some(tracker) = request.tracker.as_ref() {
        drop(tracker.set_phase(RequestPhase::Decode).await);
    }
    // The adapter may have left since it was chosen. The pin to it would then fail without a
    // reason, which neither the client nor Migration could act on.
    let gone = || !adapters.live_worker_ids().contains(&adapter.worker_id);
    if gone() {
        return Err(adapter_gone_error(&adapter));
    }
    let dispatched = Box::pin(adapters.binding.router.select_and_dispatch(
        request,
        RequestPhase::Decode,
        |_, _| Ok(()),
    ))
    .await;
    let PrefillDispatch { stream, .. } = match dispatched {
        Ok(dispatched) => dispatched,
        Err(_) if gone() => return Err(adapter_gone_error(&adapter)),
        Err(error) => return Err(error),
    };
    stop.disarm();
    let mut session = Session {
        stream: Some(stream),
        slot: Some(slot),
        adapter,
        task_guard,
        drain_timeout: drain_timeout(&adapters),
    };
    let descriptor = session.ready().await?;
    Ok((session, descriptor))
}

/// Forward decode while watching its session. The session lost before decode ends stops
/// decode and fails the request with a reason Migration retries, on another adapter. Decode
/// ending, for any reason, stops the session at once.
fn watch_session(
    mut decode: ManyOut<Annotated<LLMEngineOutput>>,
    session: Session,
    request_context: Arc<dyn AsyncEngineContext>,
    migration_state: Option<MigrationState>,
) -> ManyOut<Annotated<LLMEngineOutput>> {
    let context = decode.context();
    let adapter_id = session.adapter.worker_id;
    let stream = async_stream::stream! {
        let mut session = Some(session);
        loop {
            // Decode's next output, or the session's loss.
            let event: Result<Option<Annotated<LLMEngineOutput>>, DynamoError> =
                match session.as_mut() {
                    Some(watched) => tokio::select! {
                        biased;
                        output = decode.next() => Ok(output),
                        error = watched.lost() => Err(error),
                    },
                    None => Ok(decode.next().await),
                };
            match event {
                Ok(None) => return,
                Ok(Some(output)) => {
                    let ended = ends_decode(&output)
                        || output
                            .data
                            .as_ref()
                            .is_some_and(|data| data.finish_reason.is_some());
                    if ended {
                        drop(session.take());
                    }
                    yield output;
                }
                Err(error) => {
                    drop(session.take());
                    record_adapter_failure(migration_state.as_ref(), adapter_id, &error);
                    let migratable = crate::migration::is_migratable(&error);
                    end_decode(
                        decode,
                        false,
                        migratable,
                        request_context.as_ref(),
                        migration_state.as_ref(),
                    )
                    .await;
                    yield Annotated::from_err(error);
                    return;
                }
            }
        }
    };
    ResponseStream::new(Box::pin(stream), context)
}

/// The decoder a request names, by `decode_worker_id` or `backend_instance_id`.
fn named_decoder(request: &PreprocessedRequest) -> Option<u64> {
    request
        .routing
        .as_ref()
        .and_then(|routing| routing.decode_worker_id.or(routing.backend_instance_id))
}

/// A live draft prefill server, at random: the address its card registered, passed to the
/// adapter as is.
fn choose_draft_prefill_server(bindings: &DraftBindings, draft_model: &str) -> Result<Value> {
    let servers = bindings
        .stage(DraftStage::Prefill)
        .map(|servers| servers.draft_prefill_servers())
        .unwrap_or_default();
    if servers.is_empty() {
        return Err(DynamoError::builder()
            .class(ErrorClass::Unavailable)
            .message(format!(
                "draft model {draft_model} has no live draft prefill server"
            ))
            .build()
            .into());
    }
    Ok(servers[rand::random_range(0..servers.len())].1.clone())
}

/// The session request for `adapter`: the target request's prompt, sampling and stop
/// conditions, for the draft model, pinned to the adapter, with the request's cache salt,
/// without the rest of what the target's routing and prefill add.
fn session_request(
    request: &PreprocessedRequest,
    draft_model: &str,
    draft_prefill: Option<Value>,
    adapter: u64,
) -> PreprocessedRequest {
    let mut session = inputs::draft_prefill_request(request.clone(), draft_model, &[]);
    session.routing = Some(RoutingHints {
        decode_worker_id: Some(adapter),
        cache_namespace: cache_salt(request).map(str::to_string),
        ..Default::default()
    });
    session.router_config_override = None;
    session.prefill_result = None;
    session.bootstrap_info = None;
    session.decode_admission = None;
    session.migration_state = None;
    session.continuation = None;
    session.staged_kv_cleanup = false;
    // Its own tracker: routing must not record the adapter as the request's worker.
    session.tracker = Some(Arc::new(RequestTracker::new()));
    format::set_request_block(
        &mut session.extra_args,
        format::session_request_block(draft_prefill),
    );
    session
}

/// The session an adapter's first frame reports ready: no tokens, and a version-1 block that
/// names the adapter's own draft decoder. An error item is the adapter's refusal.
fn read_ready(
    first: Option<Annotated<LLMEngineOutput>>,
    adapter: &Adapter,
) -> Result<SessionDescriptor> {
    let Some(first) = first else {
        return Err(backend_error(
            BackendError::StreamIncomplete,
            "the adapter's stream ended before its session was ready".to_string(),
        )
        .into());
    };
    if let Some(error) = first.err() {
        return Err(error.into());
    }
    let data = first.data.as_ref();
    if data.is_some_and(|data| !data.token_ids.is_empty()) {
        return Err(protocol_error(
            "the adapter's ready frame carries tokens".to_string(),
        ));
    }
    let params = data.and_then(|data| data.disaggregated_params.as_deref());
    let session = format::parse_session(params)
        .map_err(|error| protocol_error(format!("malformed session block: {error}")))?
        .ok_or_else(|| {
            protocol_error(format!(
                "the adapter's first frame has no {} session block",
                format::BLOCK_KEY
            ))
        })?;
    if session.draft_decoder.as_deref() != Some(adapter.draft_decoder.as_str()) {
        return Err(protocol_error(format!(
            "the adapter reported draft decoder {:?}; its pairing taint names {:?}",
            session.draft_decoder, adapter.draft_decoder
        )));
    }
    Ok(session)
}

/// The request's cache salt, if it has one.
fn cache_salt(request: &PreprocessedRequest) -> Option<&str> {
    request
        .routing
        .as_ref()
        .and_then(|routing| routing.cache_namespace.as_deref())
}

/// How long the background drain of a stopped session waits for `adapters`' stream: their
/// release limit and a margin, or [`DEFAULT_SESSION_DRAIN_TIMEOUT`] when their card gives none.
fn drain_timeout(adapters: &DraftBinding) -> Duration {
    adapters
        .release_timeout
        .map_or(DEFAULT_SESSION_DRAIN_TIMEOUT, |limit| {
            limit.saturating_add(RELEASE_MARGIN)
        })
}

/// A request with a cache salt, to a draft model whose adapters do not keep salts apart.
fn unsalted_adapters_error(draft_model: &str) -> anyhow::Error {
    let message = format!(
        "the request has a cache salt, and no adapter of draft model {draft_model} keeps the \
         caches of different salts apart (its card has no `cache_salt: true`)"
    );
    DynamoError::builder()
        .class(ErrorClass::InvalidArgument)
        .message(message.clone())
        .public_message(message)
        .build()
        .into()
}

fn no_adapter_error(draft_model: &str, reason: &NoAdapter) -> anyhow::Error {
    let (class, message) = match reason {
        NoAdapter::Unpaired => (
            ErrorClass::Unavailable,
            format!(
                "no live adapter of draft model {draft_model} is paired with a live target \
                 decoder"
            ),
        ),
        NoAdapter::OutOfDomain => (
            ErrorClass::WorkerUnavailable,
            format!(
                "no live target decoder paired with a live adapter of draft model \
                 {draft_model} is in the KV-transfer domain of a target prefill worker"
            ),
        ),
        NoAdapter::Full => (
            ErrorClass::WorkerOverloaded,
            format!(
                "every adapter of draft model {draft_model} paired with a live target decoder \
                 is at its session limit or held back as overloaded"
            ),
        ),
        // Only without a recorded failure, which Migration's exhaustion reports otherwise.
        NoAdapter::Tried => (
            ErrorClass::Unavailable,
            format!(
                "every adapter of draft model {draft_model} paired with a live target decoder \
                 failed an earlier attempt of this request"
            ),
        ),
    };
    DynamoError::builder()
        .class(class)
        .message(message)
        .build()
        .into()
}

/// Record in Migration's state that `adapter` failed this attempt's session, so that a retry
/// skips it, as routing skips a worker an earlier attempt failed on. Only a failure Migration
/// retries is recorded. A worker's overload refusal reaches the frontend with the legacy type
/// `ResourceExhausted`, which [`MigrationState::exhausted_error`] does not count as an
/// overload, so it is recorded as the overload it is: a request that every adapter refused
/// then fails with 529, not 503.
fn record_adapter_failure(
    migration_state: Option<&MigrationState>,
    adapter: u64,
    error: &(dyn std::error::Error + 'static),
) {
    let Some(state) = migration_state else {
        return;
    };
    if !crate::migration::is_migratable(error) {
        return;
    }
    let refused = std::iter::successors(Some(error), |error| error.source()).any(|error| {
        error
            .downcast_ref::<DynamoError>()
            .is_some_and(|error| error.reason().as_str() == WORKER_OVERLOADED_REASON)
    });
    let recorded = if refused {
        DynamoError::builder()
            .class(ErrorClass::WorkerOverloaded)
            .message(format!("adapter {adapter} refused the session"))
            .build()
    } else {
        DynamoError::from(error)
    };
    state.record_failure(adapter, Some(recorded));
}

fn adapter_gone_error(adapter: &Adapter) -> anyhow::Error {
    DynamoError::builder()
        .class(ErrorClass::WorkerUnavailable)
        .message(format!(
            "adapter {} of draft decoder {:?} left before its session request was sent",
            adapter.worker_id, adapter.draft_decoder
        ))
        .build()
        .into()
}

fn session_timeout_error(timeout: Duration) -> DynamoError {
    DynamoError::builder()
        .class(ErrorClass::WorkerOverloaded)
        .message(format!(
            "the adapter did not report its session ready within {timeout:?}"
        ))
        .build()
}

fn backend_error(error: BackendError, message: String) -> DynamoError {
    DynamoError::builder()
        .class(ErrorClass::Backend(error))
        .message(message)
        .build()
}

fn protocol_error(message: String) -> anyhow::Error {
    DynamoError::builder()
        .class(ErrorClass::BackendProtocol)
        .message(message)
        .build()
        .into()
}

#[cfg(test)]
mod tests;
