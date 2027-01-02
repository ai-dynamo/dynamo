// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Duru request classifier and dispatch gate.
//!
//! Composes in-process `LiveU` fairness accounting with ThunderAgent's capacity/placement
//! ledger so Duru runs natively on Dynamo's Rust router plugin surface without external IPC.

use std::cell::Cell;
use std::collections::HashSet;
use std::hash::{BuildHasher, RandomState};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use async_trait::async_trait;
use dynamo_kv_router::plugins::experimental::dispatch_gate::{
    DispatchDecision, DispatchGate, DispatchHead, DispatchRecheck, LaneKey,
};
use dynamo_kv_router::plugins::request_classifier::*;
use parking_lot::Mutex;
use thiserror::Error;
use tokio::time::Instant;

use crate::thunderagent::request_classifier::scheduler::{
    AdmissionOptions, HeadRanks, RequestRegistration, ResumePolicy, State as ThunderAgentState,
};
use crate::thunderagent::request_classifier::{
    WorkerCapacityCache, WorkerCapacityProvider, WorkerCapacitySnapshot, capacity_provider,
};

use super::accounting::{DuruPolicy, LiveU, MIN_RECHECK_DELAY};
use super::calibration::{CalibrationTables, CostModel};
use super::config::DuruConfig;
use super::history::SessionBlockHistory;

const RANKING_TTL: Duration = Duration::from_millis(100);

#[derive(Debug, Error)]
enum DuruClassifierError {
    #[error("Duru session request is missing a request_id")]
    MissingRequestId,
}

#[derive(Debug)]
struct RequestMeta {
    root_id: String,
    /// The KV block size the turn's hashes were chunked at, read once when it was classified.
    block_size: usize,
    prompt_tokens: usize,
    routing_tokens: usize,
    prompt_hashes: Vec<u64>,
    // Prefix credit from the session's own history, and the history version it was read
    // from. Both change under the classifier state lock.
    standalone_cached_tokens: Cell<usize>,
    credit_version: Cell<u64>,
    // Prompt and output counts already charged to W, under the classifier state lock.
    accounted_tokens: Cell<(usize, usize)>,
}

impl RequestMeta {
    /// Tokens of this prompt the session's own history covers. Walking the prompt's blocks
    /// costs one lookup per block, so the answer is kept until the session's history changes.
    fn prefix_credit(&self, session: &str, history: &SessionBlockHistory) -> usize {
        if self.block_size != history.block_size() {
            // Classified before the worker pool changed block size: its hashes match nothing,
            // and the first output is priced from the credit kept here.
            self.standalone_cached_tokens.set(0);
            return 0;
        }
        let version = history.blocks_version(session);
        if version != self.credit_version.get() {
            self.standalone_cached_tokens.set(history.cached_tokens(
                session,
                &self.prompt_hashes,
                self.prompt_tokens,
                self.block_size,
            ));
            self.credit_version.set(version);
        }
        self.standalone_cached_tokens.get()
    }

    /// Logical prompt and output counts, read the same way while the reply streams, at
    /// completion, and on abort. A retry replaces the streamed output with the suffix it
    /// replays, so tokens from a discarded attempt are not counted. The context total is not
    /// used: it never decreases across attempts and includes routing padding.
    fn token_counts(&self, progress: &RequestProgress) -> (usize, usize) {
        // The worker can expand image placeholders, so it reports the multimodal prompt
        // length separately from its output.
        if let Some((prompt, output)) = progress.mm_token_counts() {
            return (prompt.unwrap_or(self.prompt_tokens), output);
        }
        (self.prompt_tokens, progress.output_token_count())
    }

    fn take_work(&self, (prompt, output): (usize, usize), shared: &SharedState) -> f64 {
        let (previous_prompt, previous_output) = self.accounted_tokens.get();
        if (prompt, output) == (previous_prompt, previous_output) {
            return 0.0;
        }
        self.accounted_tokens.set((prompt, output));
        if previous_output == 0 || prompt != previous_prompt || output < previous_output {
            // A late worker report replaces the provisional prompt estimate.
            let estimate = |p: usize, n| {
                shared.cost_model.estimate_request_work_secs(
                    p,
                    self.standalone_cached_tokens.get(),
                    p.saturating_add(n),
                    shared.config.prefill_budget,
                )
            };
            return estimate(prompt, output) - estimate(previous_prompt, previous_output);
        }
        // The first output paid for prefill. Each later token adds one decode step.
        (previous_output..output)
            .map(|k| shared.cost_model.decode_step_secs(prompt.saturating_add(k)))
            .sum()
    }
}

struct RankedAdmissions {
    // Best last so draining the highest-ranked candidate is a pop.
    candidates: Vec<(String, Instant, Option<f64>)>,
    valid_until: Instant,
    alpha_wake: Option<Instant>,
    // Queued turns of paused sessions that could resume on some live rank. Room is held for
    // them only while one heads its lane, which the host answers afresh on each pass.
    resumable: Vec<(LaneKey, String)>,
    snapshot_id: u64,
}

struct DuruInnerState {
    ta: ThunderAgentState<RequestMeta>,
    live_u: LiveU,
    history: SessionBlockHistory,
    ranking: Option<RankedAdmissions>,
    winner: Option<(String, Option<WorkerWithDpRank>, Option<i32>, usize)>,
    hold_until: Option<Instant>,
}

impl DuruInnerState {
    fn invalidate_gate_cache(&mut self) {
        self.ranking = None;
        self.winner = None;
    }

    fn refresh_cache_credit(&self, request_id: &str) {
        if let Some(request) = self.ta.requests.get(request_id) {
            request
                .meta
                .prefix_credit(&request.session_id, &self.history);
        }
    }

    /// A waiting request's live score and, below alpha, when it will reach alpha. Scores one
    /// root without scanning other roots.
    fn request_score(
        &mut self,
        id: &str,
        shared: &SharedState,
        now: Instant,
        settled: Option<&mut HashSet<String>>,
    ) -> (Option<f64>, Option<Instant>) {
        let Some(request) = self.ta.requests.get(id) else {
            return (None, None);
        };
        let cached = request
            .meta
            .prefix_credit(&request.session_id, &self.history);
        let meta = &request.meta;
        if self.ta.in_flight_requests().len() > 0
            && !settled
                .as_ref()
                .is_some_and(|roots| roots.contains(&meta.root_id))
        {
            if let Some(roots) = settled {
                roots.insert(meta.root_id.clone());
            }
            let work = self
                .live_u
                .active_sessions(&meta.root_id)
                .filter_map(|session| self.ta.in_flight_for_session(session))
                .filter(|request| request.meta.root_id == meta.root_id)
                .map(|request| {
                    request
                        .meta
                        .take_work(request.meta.token_counts(&request.progress), shared)
                })
                .sum::<f64>();
            if work != 0.0 {
                self.live_u.record_work(&meta.root_id, work, now);
            }
        }
        self.live_u.score_and_alpha_wake(
            &meta.root_id,
            meta.prompt_tokens,
            cached,
            &shared.cost_model,
            shared.config.prefill_budget,
            shared.config.alpha,
            now,
        )
    }

    fn refresh_in_flight_work(&mut self, shared: &SharedState, now: Instant) {
        for request in self.ta.in_flight_requests() {
            let work = request
                .meta
                .take_work(request.meta.token_counts(&request.progress), shared);
            if work != 0.0 {
                self.live_u.record_work(&request.meta.root_id, work, now);
            }
        }
    }

    fn sync_expired_programs(&mut self, now: Instant) {
        if self.ta.expire_retained_programs(now) {
            self.invalidate_gate_cache();
        }
    }
}

struct SharedState {
    config: DuruConfig,
    cost_model: CostModel,
    /// The host's current KV block size. A host that keeps the classifier while it rebuilds
    /// the worker pool changes it, so each turn reads it when it is classified.
    block_size: Box<dyn Fn() -> usize + Send + Sync>,
    hash_builder: RandomState,
    state: Mutex<DuruInnerState>,
    capacity_cache: WorkerCapacityCache,
    recheck: OnceLock<DispatchRecheck>,
}

impl SharedState {
    fn new(
        mut config: DuruConfig,
        cost_model: CostModel,
        block_size: Box<dyn Fn() -> usize + Send + Sync>,
        capacity_provider: Arc<dyn WorkerCapacityProvider>,
    ) -> Self {
        if let Some(header) = &mut config.root_header {
            header.make_ascii_lowercase();
        }
        let initial_capacity = config.capacity_override.unwrap_or(1.0);
        let history = SessionBlockHistory::new(config.max_history_tokens_per_session, block_size());
        let ta = ThunderAgentState::new(config.thunderagent.clone(), ResumePolicy::Ranked);
        Self {
            config,
            cost_model,
            block_size,
            hash_builder: RandomState::new(),
            state: Mutex::new(DuruInnerState {
                ta,
                live_u: LiveU::new(initial_capacity),
                history,
                ranking: None,
                winner: None,
                hold_until: None,
            }),
            capacity_cache: WorkerCapacityCache::new(capacity_provider),
            recheck: OnceLock::new(),
        }
    }

    fn reusable_prompt(progress: &RequestProgress, routing_tokens: usize) -> Option<&[u32]> {
        match progress.mm_routing_tokens() {
            Some(ids) => (!ids.is_empty() && ids.len() <= routing_tokens).then_some(ids),
            None => progress
                .prompt_tokens()
                .filter(|ids| ids.len() == routing_tokens),
        }
    }

    fn block_hashes(
        &self,
        tokens: &[u32],
        prefix: &[u64],
        progress: &RequestProgress,
        block_size: usize,
    ) -> Vec<u64> {
        let Some(limit) = self
            .config
            .max_history_tokens_per_session
            .checked_div(block_size)
        else {
            return Vec::new();
        };
        let mut parent = prefix.last().copied();
        tokens
            .chunks_exact(block_size)
            .take(limit.saturating_sub(prefix.len()))
            .enumerate()
            .map(|(index, block)| {
                let media = progress.mm_block_hashes(prefix.len() + index);
                let hash = if media.is_empty() {
                    self.hash_builder.hash_one((parent, block))
                } else {
                    self.hash_builder.hash_one((parent, block, media))
                };
                parent = Some(hash);
                hash
            })
            .collect()
    }

    fn output_hashes(&self, meta: &RequestMeta, progress: &RequestProgress) -> Vec<u64> {
        let Some(prompt) = Self::reusable_prompt(progress, meta.routing_tokens) else {
            return Vec::new();
        };
        let block_size = meta.block_size;
        let covered = meta.prompt_hashes.len() * block_size;
        if block_size == 0 || self.config.max_history_tokens_per_session - covered < block_size {
            return Vec::new();
        }
        // Take one snapshot after retry reconciliation. Output may finish the prompt's last block.
        let mut output = progress.output_tokens();
        output.splice(..0, prompt[covered..].iter().copied());
        self.block_hashes(&output, &meta.prompt_hashes, progress, block_size)
    }

    /// Workers that serve the work `W` charges. On a prefill hop `W` includes the decode steps,
    /// so the decode pool counts as well.
    fn capacity(&self, snapshot: &WorkerCapacitySnapshot) -> f64 {
        self.config.capacity_override.unwrap_or_else(|| {
            let decode_workers = snapshot.decode_pool().map_or(0, |pool| pool.live_workers());
            (snapshot.live_worker_count() + decode_workers).max(1) as f64
        })
    }

    fn notify_recheck(&self) {
        if let Some(recheck) = self.recheck.get() {
            recheck.notify();
        }
    }

    fn explicit_root<'a>(&self, session: &'a SessionContext) -> Option<&'a str> {
        let header = self.config.root_header.as_deref()?;
        session
            .agent_headers()
            .get(header)?
            .iter()
            .map(|value| value.trim())
            .find(|value| !value.is_empty())
    }
}

pub struct DuruClassifier {
    inner: Arc<SharedState>,
    // Classifier callbacks are serialized. Ignore unrelated events without taking the gate's lock.
    tracked_requests: HashSet<String>,
}

impl DuruClassifier {
    #[cfg(test)]
    fn with_capacity_provider(
        config: DuruConfig,
        cost_model: CostModel,
        block_size: usize,
        capacity_provider: Arc<dyn WorkerCapacityProvider>,
    ) -> Self {
        Self::with_block_size(
            config,
            cost_model,
            Box::new(move || block_size),
            capacity_provider,
        )
    }

    /// A classifier over the host's context, reading its block size as each turn is classified.
    fn from_context(
        config: DuruConfig,
        cost_model: CostModel,
        context: RequestClassifierContext,
    ) -> Self {
        let capacity_provider = capacity_provider(context.clone());
        Self::with_block_size(
            config,
            cost_model,
            Box::new(move || context.block_size() as usize),
            capacity_provider,
        )
    }

    fn with_block_size(
        config: DuruConfig,
        cost_model: CostModel,
        block_size: Box<dyn Fn() -> usize + Send + Sync>,
        capacity_provider: Arc<dyn WorkerCapacityProvider>,
    ) -> Self {
        Self {
            tracked_requests: HashSet::new(),
            inner: Arc::new(SharedState::new(
                config,
                cost_model,
                block_size,
                capacity_provider,
            )),
        }
    }
}

#[async_trait]
impl RequestClassifier for DuruClassifier {
    fn required_worker_inputs(&self) -> WorkerInputs {
        WorkerInputs::NONE
    }

    fn required_request_inputs(&self) -> RequestInputs {
        RequestInputs::PROMPT_TOKENS | RequestInputs::OUTPUT_TOKENS | RequestInputs::MM_ROUTING_INFO
    }

    fn classify(
        &mut self,
        mut request: ClassifyRequest,
        _workers: WorkerCandidates<'_>,
    ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
        let info = request.info();
        let Some(session) = info.session_context() else {
            return Ok(request);
        };
        let Some(request_id) = info.request_id() else {
            return Err(
                Box::new(DuruClassifierError::MissingRequestId) as Box<RequestClassifierError>
            );
        };
        let session_id = session.session_id().to_owned();
        let session_final = session.session_final() == Some(true);
        let progress = request.progress();
        let block_size = (self.inner.block_size)();
        let prompt = SharedState::reusable_prompt(progress, info.isl_tokens());
        let prompt_tokens = prompt
            .or_else(|| progress.prompt_tokens())
            .map_or_else(|| progress.context_tokens(), <[u32]>::len);
        let prompt_hashes = prompt.map_or_else(Vec::new, |ids| {
            self.inner.block_hashes(ids, &[], progress, block_size)
        });
        let registration = RequestRegistration::new(
            request_id.to_owned(),
            session_id.clone(),
            info.isl_tokens(),
            progress.clone(),
            session_final,
        )
        .with_pinned_worker(info.pinned_worker());

        let capacities = self.inner.capacity_cache.snapshot();
        let now = Instant::now();
        let ingress_score = {
            let mut inner = self.inner.state.lock();
            inner.sync_expired_programs(now);
            if inner.history.block_size() != block_size {
                inner.history.reset_block_size(block_size);
                // Waiting turns' credit came from the forgotten blocks.
                inner.invalidate_gate_cache();
            }
            let DuruInnerState {
                ta,
                history,
                live_u,
                ..
            } = &mut *inner;
            let meta = ta
                .register_with_meta(registration, now, || {
                    let standalone_cached_tokens = history.begin_turn(
                        &session_id,
                        &prompt_hashes,
                        prompt_tokens,
                        block_size,
                        now,
                    );
                    let root_id =
                        history.resolve_root_id(session, self.inner.explicit_root(session));
                    RequestMeta {
                        root_id,
                        block_size,
                        prompt_hashes,
                        prompt_tokens,
                        routing_tokens: info.isl_tokens(),
                        standalone_cached_tokens: Cell::new(standalone_cached_tokens),
                        credit_version: Cell::new(history.blocks_version(&session_id)),
                        accounted_tokens: Cell::new((prompt_tokens, 0)),
                    }
                })
                .map_err(|error| Box::new(error) as Box<RequestClassifierError>)?;
            live_u.set_capacity(self.inner.capacity(&capacities), now);
            live_u.start_request(&meta.root_id, &session_id, now);
            self.tracked_requests.insert(request_id.to_owned());
            inner.invalidate_gate_cache();
            self.inner
                .config
                .backend_priority_scale
                .and_then(|_| inner.request_score(request_id, &self.inner, now, None).0)
        };

        if let Some(priority) = self.inner.config.quantize_priority(ingress_score) {
            request.set_backend_priority(priority);
        }

        request.set_lane_key(&session_id);
        Ok(request)
    }

    async fn on_event(&mut self, event: ClassifyEvent) {
        let tracked = match &event {
            ClassifyEvent::Sent { request_id, .. } => {
                self.tracked_requests.contains(request_id.as_str())
            }
            ClassifyEvent::Completed { request_id, .. }
            | ClassifyEvent::Aborted { request_id, .. } => {
                self.tracked_requests.remove(request_id.as_str())
            }
            _ => false,
        };
        if !tracked {
            return;
        }
        let now = Instant::now();
        let capacities = self.inner.capacity_cache.snapshot();
        let should_notify = {
            let mut inner = self.inner.state.lock();
            inner.sync_expired_programs(now);
            inner
                .live_u
                .set_capacity(self.inner.capacity(&capacities), now);
            if let ClassifyEvent::Sent { request_id, .. } = &event {
                inner.refresh_cache_credit(request_id);
            }
            let inner = &mut *inner;
            let terminal = match &event {
                ClassifyEvent::Completed { request_id, .. } => Some((request_id, true)),
                ClassifyEvent::Aborted { request_id, .. } => Some((request_id, false)),
                _ => None,
            };
            if let Some((id, completed)) = terminal
                && let Some(request) = inner.ta.requests.get(id)
            {
                let meta = &request.meta;
                let counts = meta.token_counts(&request.progress);
                let remaining = meta.take_work(counts, &self.inner);
                if remaining != 0.0 {
                    inner.live_u.record_work(&meta.root_id, remaining, now);
                }
                // A turn chunked at a block size the history no longer uses records nothing.
                let record_hashes =
                    (completed || counts.1 > 0) && meta.block_size == inner.history.block_size();
                let output_hashes = if record_hashes && !request.session_final {
                    self.inner.output_hashes(meta, &request.progress)
                } else {
                    Vec::new()
                };
                inner.history.finish_turn(
                    &request.session_id,
                    &meta.prompt_hashes,
                    &output_hashes,
                    record_hashes,
                    request.session_final,
                    now,
                );
                inner
                    .live_u
                    .finish_request(&meta.root_id, &request.session_id, now);
            }
            let terminal = terminal.is_some();
            let freed = inner.ta.on_event(event, &capacities, now);
            inner.sync_expired_programs(now);
            if freed || terminal {
                inner.invalidate_gate_cache();
            }
            freed || (terminal && inner.ta.has_queued_requests())
        };
        if should_notify {
            self.inner.notify_recheck();
        }
    }

    fn dispatch_gate(&self) -> Option<Arc<dyn DispatchGate>> {
        Some(Arc::new(DuruGate {
            inner: Arc::clone(&self.inner),
        }))
    }
}

struct DuruGate {
    inner: Arc<SharedState>,
}

/// The ranks of one lane head in `prepare`, as the router reports them.
struct LaneHead<'a> {
    lane: LaneKey,
    id: &'a str,
    is_eligible: &'a dyn Fn(LaneKey, &str, WorkerWithDpRank) -> bool,
    is_overloaded: &'a dyn Fn(LaneKey, &str, WorkerWithDpRank) -> bool,
}

impl HeadRanks for LaneHead<'_> {
    fn is_eligible(&self, worker: WorkerWithDpRank) -> bool {
        (self.is_eligible)(self.lane, self.id, worker)
    }

    fn is_overloaded(&self, worker: WorkerWithDpRank) -> bool {
        (self.is_overloaded)(self.lane, self.id, worker)
    }
}

impl DispatchGate for DuruGate {
    fn attach(&self, recheck: DispatchRecheck) {
        if self.inner.recheck.set(recheck.clone()).is_ok() {
            self.inner.capacity_cache.watch_changes(recheck);
        }
    }

    fn prepare(
        &self,
        is_lane_head: &dyn Fn(LaneKey, &str) -> bool,
        is_eligible: &dyn Fn(LaneKey, &str, WorkerWithDpRank) -> bool,
        is_overloaded: &dyn Fn(LaneKey, &str, WorkerWithDpRank) -> bool,
        can_dispatch: &mut dyn FnMut(LaneKey, &str, Option<WorkerWithDpRank>) -> bool,
    ) {
        let capacities = self.inner.capacity_cache.snapshot();
        let now = Instant::now();
        let mut inner = self.inner.state.lock();
        inner.sync_expired_programs(now);
        let capacity_changed = inner
            .live_u
            .update_capacity(self.inner.capacity(&capacities), now);
        if capacity_changed {
            inner.invalidate_gate_cache();
        }
        let config = &self.inner.config;
        let mut reused = true;
        let ranking = inner
            .ranking
            .take()
            .filter(|r| now < r.valid_until && r.snapshot_id == capacities.id())
            .unwrap_or_else(|| {
                reused = false;
                inner.live_u.advance(now);
                // Settle each running request once, even if many siblings are queued.
                inner.refresh_in_flight_work(&self.inner, now);
                let mut alpha_wake = None;
                let mut resumable = Vec::new();
                let mut candidates: Vec<_> = inner
                    .ta
                    .queued_admissions(&capacities)
                    .map(|(id, request, arrival, can_resume)| {
                        let session = request.session_id.as_str();
                        let meta = &request.meta;
                        let cached = meta.prefix_credit(session, &inner.history);
                        let (score, wake) = inner.live_u.score_and_alpha_wake(
                            &meta.root_id,
                            meta.prompt_tokens,
                            cached,
                            &self.inner.cost_model,
                            config.prefill_budget,
                            config.alpha,
                            now,
                        );
                        if let Some(at) = wake {
                            alpha_wake = Some(alpha_wake.map_or(at, |prev: Instant| prev.min(at)));
                        }
                        if can_resume {
                            resumable.push((LaneKey::new(session), id.to_owned()));
                        }
                        (id.to_owned(), arrival, score)
                    })
                    .collect();
                candidates.sort_unstable_by(|a, b| {
                    DuruPolicy::cmp_candidates(b.2, b.1, &b.0, a.2, a.1, &a.0)
                });
                let deadline = now + RANKING_TTL;
                RankedAdmissions {
                    candidates,
                    resumable,
                    snapshot_id: capacities.id(),
                    alpha_wake,
                    valid_until: alpha_wake.map_or(deadline, |at| at.min(deadline)),
                }
            });
        let mut hold_until = inner
            .ta
            .next_retention_expiry()
            .into_iter()
            .chain(ranking.alpha_wake)
            .filter(|at| *at > now)
            .min();
        inner.winner = None;
        // Only a lane head can dispatch. A paused session's turn behind a head that cannot
        // resume must not make new sessions leave room for it.
        let hold_resume_room = ranking
            .resumable
            .iter()
            .any(|(lane, id)| is_lane_head(*lane, id));
        let mut settled = HashSet::new();
        if reused && config.alpha.is_some() {
            inner.live_u.advance(now);
        }
        for (index, (id, _, cached_score)) in ranking.candidates.iter().enumerate().rev() {
            let Some(lane) = inner
                .ta
                .requests
                .get(id)
                .map(|request| LaneKey::new(&request.session_id))
            else {
                continue;
            };
            if !is_lane_head(lane, id) {
                continue;
            }
            let mut score = *cached_score;
            // Running children can move the root's score above or below alpha, or retry away
            // all of its work. Keep the cached order, but take the score and its wake from one
            // live calculation. Read running progress once per root so waiting siblings share
            // the same work estimate.
            if reused && config.alpha.is_some() {
                let (live, wake) = inner.request_score(id, &self.inner, now, Some(&mut settled));
                score = live;
                if let Some(at) = wake {
                    hold_until = Some(hold_until.map_or(at, |prev| prev.min(at)));
                }
            }
            let decision = inner.ta.check_with_policy(
                id,
                &capacities,
                now,
                AdmissionOptions {
                    use_resume_ceiling_for_new: hold_resume_room,
                    allow_alpha_exception: DuruPolicy::may_force_admit(config.alpha, score),
                    allow_timeout_force: false,
                },
                &LaneHead {
                    lane,
                    id,
                    is_eligible,
                    is_overloaded,
                },
            );
            match decision {
                DispatchDecision::Go { target, .. } => {
                    if can_dispatch(lane, id, target) {
                        inner.winner =
                            Some((id.clone(), target, config.quantize_priority(score), index));
                        break;
                    }
                    // Capacity changes normally wake the host. A gate-held lane also needs
                    // a deadline if the winning pin is busy.
                    hold_until = Some(
                        hold_until.map_or(ranking.valid_until, |at| at.min(ranking.valid_until)),
                    );
                }
                DispatchDecision::Hold { until } => {
                    hold_until = hold_until
                        .into_iter()
                        .chain(until.filter(|at| *at > now))
                        .min();
                }
            }
        }
        inner.ranking = Some(ranking);
        inner.hold_until = hold_until;
    }

    fn check(&self, head: &DispatchHead<'_>) -> DispatchDecision {
        let info = head.info();
        let (Some(id), Some(_)) = (info.request_id(), info.session_context()) else {
            return DispatchDecision::go(None);
        };
        let capacities = self.inner.capacity_cache.snapshot();
        let now = Instant::now();
        let mut inner = self.inner.state.lock();
        if inner.ta.is_immediate_admission(id) {
            inner
                .live_u
                .set_capacity(self.inner.capacity(&capacities), now);
            let config = &self.inner.config;
            let (score, alpha_wake) = inner.request_score(id, &self.inner, now, None);
            let force = DuruPolicy::may_force_admit(config.alpha, score);
            return match inner.ta.check_with_policy(
                id,
                &capacities,
                now,
                AdmissionOptions {
                    use_resume_ceiling_for_new: false,
                    allow_alpha_exception: force,
                    allow_timeout_force: false,
                },
                head,
            ) {
                DispatchDecision::Go { target, .. } => DispatchDecision::Go {
                    target,
                    backend_priority: config.quantize_priority(score),
                },
                // A pinned continuation can be held for room outside the ranked queue.
                DispatchDecision::Hold { until } => DispatchDecision::Hold {
                    until: until
                        .into_iter()
                        .chain(alpha_wake)
                        .min()
                        .map(|at| at.max(Instant::now() + MIN_RECHECK_DELAY)),
                },
            };
        }
        if let Some((winner, target, priority, _)) = &inner.winner
            && winner == id
        {
            return DispatchDecision::Go {
                target: *target,
                backend_priority: *priority,
            };
        }
        DispatchDecision::Hold {
            // Ranking may have taken us past the deadline. Give the host a future retry.
            until: inner
                .hold_until
                .map(|at| at.max(Instant::now() + MIN_RECHECK_DELAY)),
        }
    }

    fn dispatched(&self, head: &DispatchHead<'_>, target: Option<WorkerWithDpRank>) {
        let Some(request_id) = head.info().request_id() else {
            return;
        };
        let capacities = self.inner.capacity_cache.snapshot();
        let needs_recheck = {
            let mut inner = self.inner.state.lock();
            inner.refresh_cache_credit(request_id);
            let changed = inner
                .ta
                .dispatched(request_id, target, &capacities, Instant::now());
            if changed {
                inner.invalidate_gate_cache();
            } else if let Some((id, _, _, index)) = inner.winner.take()
                && id == request_id
                && let Some(ranking) = &mut inner.ranking
            {
                ranking.candidates.remove(index);
                if let Some(session) = head.info().session_context() {
                    let lane = LaneKey::new(session.session_id());
                    ranking.resumable.retain(|(key, _)| *key != lane);
                }
            }
            changed && inner.ta.has_queued_requests()
        };
        if needs_recheck {
            self.inner.notify_recheck();
        }
    }
}

pub(crate) fn request_classifier_provider(
    parameters: &RequestClassifierParameters,
) -> Result<RequestClassifierFactory, RequestClassifierProviderError> {
    if parameters.max_policy_classes() > 1 {
        return Err(RequestClassifierProviderError::new(
            "Duru supports only one policy class per profile",
        ));
    }
    if parameters.has_non_queueing_class() {
        return Err(RequestClassifierProviderError::new(
            "Duru requires positive per-worker queue limits when set, including in model overrides",
        ));
    }
    let config: DuruConfig = parameters.deserialize()?;
    config
        .validate()
        .map_err(|error| RequestClassifierProviderError::new(error.to_string()))?;
    let cost_model = match &config.calibration_path {
        Some(path) => CostModel::Calibrated(
            CalibrationTables::from_file(path)
                .map_err(|error| RequestClassifierProviderError::new(error.to_string()))?,
        ),
        None => CostModel::LinearFallback {
            prefill_ms_per_token: config.fallback_prefill_ms_per_token,
            decode_ms_per_step: config.fallback_decode_ms_per_step,
        },
    };
    Ok(Arc::new(move |context| {
        Box::new(DuruClassifier::from_context(
            config.clone(),
            cost_model.clone(),
            context,
        ))
    }))
}

#[cfg(test)]
mod tests {
    use dynamo_kv_router::plugins::testing::{classify, classify_request};
    use dynamo_scheduler::host::RequestLifecycle;
    use std::collections::HashMap;

    use super::*;

    fn test_classifier(config: DuruConfig) -> DuruClassifier {
        let workers = vec![WorkerWithDpRank::new(1, 0)];
        let snapshot = Arc::new(
            WorkerCapacitySnapshot::new([(WorkerWithDpRank::new(1, 0), 10_000)])
                .with_live_workers(workers),
        );
        let cost_model = CostModel::LinearFallback {
            prefill_ms_per_token: config.fallback_prefill_ms_per_token,
            decode_ms_per_step: config.fallback_decode_ms_per_step,
        };
        DuruClassifier::with_capacity_provider(
            config,
            cost_model,
            16,
            Arc::new(move || Arc::clone(&snapshot)),
        )
    }

    #[tokio::test(start_paused = true)]
    async fn rejected_request_leaves_the_original_accounting_intact() {
        let mut classifier = test_classifier(DuruConfig::default());
        let request = |session: &str| {
            let session = SessionContext::new(session.into(), None, None, None);
            classify_request(32, Some("id"), Some(session), None)
        };
        classify(&mut classifier, request("original")).unwrap();
        assert!(classify(&mut classifier, request("other")).is_err());
        {
            let inner = classifier.inner.state.lock();
            assert_eq!(inner.ta.requests["id"].meta.root_id, "original");
            assert_eq!(
                inner.live_u.effective_score(
                    "other",
                    32,
                    0,
                    &classifier.inner.cost_model,
                    classifier.inner.config.prefill_budget
                ),
                None
            );
        }
        classifier
            .on_event(ClassifyEvent::Aborted {
                request_id: "id".into(),
                worker: None,
                error: None,
            })
            .await;
        assert!(classifier.tracked_requests.is_empty());
        assert!(classifier.inner.state.lock().ta.requests.is_empty());
        classify(&mut classifier, request("other")).unwrap();
    }

    #[test]
    fn prefill_hop_entitlement_counts_the_decode_pool() {
        let worker = WorkerWithDpRank::new(1, 0);
        let prefill = || {
            WorkerCapacitySnapshot::new([(worker, 10_000)])
                .with_live_workers([worker, WorkerWithDpRank::new(2, 0)])
        };
        let classifier = test_classifier(DuruConfig::default());
        assert_eq!(classifier.inner.capacity(&prefill()), 2.0);
        // W charges decode steps too, so the decode ranks that run them count.
        let disaggregated = prefill().with_decode_pool(Some(DecodePoolCapacity::new(3, 0)));
        assert_eq!(classifier.inner.capacity(&disaggregated), 5.0);
        let pinned = test_classifier(DuruConfig {
            capacity_override: Some(4.0),
            ..DuruConfig::default()
        });
        assert_eq!(pinned.inner.capacity(&disaggregated), 4.0);
    }

    #[tokio::test(start_paused = true)]
    async fn ignored_events_skip_the_capacity_snapshot() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let calls = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&calls);
        let mut classifier = DuruClassifier::with_capacity_provider(
            DuruConfig::default(),
            CostModel::LinearFallback {
                prefill_ms_per_token: 0.05,
                decode_ms_per_step: 15.0,
            },
            16,
            Arc::new(move || {
                count.fetch_add(1, Ordering::Relaxed);
                Arc::new(WorkerCapacitySnapshot::default())
            }),
        );
        let session = SessionContext::new("s".into(), None, None, None);
        classify(
            &mut classifier,
            classify_request(32, Some("tracked"), Some(session), None),
        )
        .unwrap();
        classify(
            &mut classifier,
            classify_request(32, Some("sessionless"), None, None),
        )
        .unwrap();
        let worker = WorkerWithDpRank::new(1, 0);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        tokio::time::advance(Duration::from_secs(1)).await;
        for event in [
            ClassifyEvent::Responding {
                request_id: "tracked".into(),
                worker,
            },
            ClassifyEvent::Sent {
                request_id: "sessionless".into(),
                worker,
            },
            ClassifyEvent::Completed {
                request_id: "sessionless".into(),
                worker,
                context_tokens: None,
            },
            ClassifyEvent::Aborted {
                request_id: "unknown".into(),
                worker: None,
                error: None,
            },
        ] {
            classifier.on_event(event).await;
            assert_eq!(calls.load(Ordering::Relaxed), 1);
        }
        classifier
            .on_event(ClassifyEvent::Completed {
                request_id: "tracked".into(),
                worker,
                context_tokens: None,
            })
            .await;
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        tokio::time::advance(Duration::from_secs(1)).await;
        classifier
            .on_event(ClassifyEvent::Aborted {
                request_id: "tracked".into(),
                worker: None,
                error: None,
            })
            .await;
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn standalone_block_history_credits_only_uncached_work() {
        check_streamed_turn(false, 33, None).await;
    }

    #[tokio::test(start_paused = true)]
    async fn aborted_turn_credits_generated_output() {
        check_streamed_turn(true, 33, None).await;
    }

    #[tokio::test(start_paused = true)]
    async fn routing_padding_does_not_hide_short_replies_or_earn_prefix_credit() {
        check_streamed_turn(false, 64, None).await;
        check_streamed_turn(true, 64, None).await;
    }

    #[tokio::test(start_paused = true)]
    async fn worker_expanded_prompt_is_not_decode_work() {
        use dynamo_kv_router::scheduling::config::RouterQueuePolicy;
        use dynamo_kv_router::scheduling::{PolicyProfile, ScheduleMode};
        use dynamo_kv_router::test_utils::{local_test_scheduler, test_schedule_request};
        use tokio_util::sync::CancellationToken;

        let classifier = test_classifier(DuruConfig::default());
        let shared = Arc::clone(&classifier.inner);
        let cancel = CancellationToken::new();
        let (scheduler, _configs) = local_test_scheduler(
            HashMap::from([(1, Default::default())]),
            PolicyProfile::synthetic(None, RouterQueuePolicy::Fcfs),
            16,
            cancel.clone(),
        );
        assert!(scheduler.install_request_classifier(Box::new(classifier), cancel.clone()));
        let mut turn = scheduler.begin_request_lifecycle("mm").unwrap().unwrap();
        turn.observe_prompt_tokens(&Arc::new(vec![1; 100]));
        turn.observe_mm_routing_info(&[], std::iter::empty());
        turn.observe_context_tokens(100);
        let mut request = test_schedule_request(
            ScheduleMode::TrackedWithLifecycle {
                request_id: "mm".into(),
            },
            100,
        );
        request.session_context = Some(SessionContext::new("s".into(), None, None, None));
        scheduler.schedule_request_admitted(request).await.unwrap();
        turn.sent(WorkerWithDpRank::new(1, 0));
        turn.observe_output_tokens(1);
        turn.observe_output_token_ids(&[2]);
        turn.observe_context_tokens(1001);
        tokio::time::advance(Duration::from_secs(1)).await;
        let check_work = |prompt, output| {
            let mut state = shared.state.lock();
            state.refresh_in_flight_work(&shared, Instant::now());
            let work = shared.cost_model.estimate_request_work_secs(
                prompt,
                0,
                prompt + output,
                shared.config.prefill_budget,
            );
            assert!((state.live_u.measured("s").unwrap() * work - 1.0).abs() < 1e-9);
        };
        // With no split yet, count only the one generated ID as output.
        check_work(100, 1);
        turn.observe_mm_usage(1000, 1);
        check_work(1000, 1);
        // A second output is discarded on retry. Its charge must be removed.
        turn.observe_output_token_ids(&[3]);
        check_work(1000, 2);
        turn.prepare_retry();
        turn.observe_prompt_tokens(&Arc::new(vec![1; 101]));
        turn.sent(WorkerWithDpRank::new(1, 0));
        turn.observe_mm_usage(1001, 0);
        turn.complete();
        tokio::time::timeout(Duration::from_secs(2), async {
            while shared.state.lock().ta.requests.contains_key("mm") {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        check_work(1000, 1);
        cancel.cancel();
    }

    #[tokio::test(start_paused = true)]
    async fn discarded_retry_output_is_not_charged() {
        check_discarded_retry_output(false).await;
        check_discarded_retry_output(true).await;
    }

    async fn check_discarded_retry_output(abort: bool) {
        use dynamo_kv_router::scheduling::config::RouterQueuePolicy;
        use dynamo_kv_router::scheduling::{PolicyProfile, ScheduleMode};
        use dynamo_kv_router::test_utils::{local_test_scheduler, test_schedule_request};
        use tokio_util::sync::CancellationToken;

        let classifier = test_classifier(DuruConfig::default());
        let shared = Arc::clone(&classifier.inner);
        let cancel = CancellationToken::new();
        let (scheduler, _configs) = local_test_scheduler(
            HashMap::from([(1, Default::default())]),
            PolicyProfile::synthetic(None, RouterQueuePolicy::Fcfs),
            16,
            cancel.clone(),
        );
        assert!(scheduler.install_request_classifier(Box::new(classifier), cancel.clone()));
        let worker = WorkerWithDpRank::new(1, 0);
        let prompt = Arc::new(vec![1; 64]);
        let mut turn = scheduler.begin_request_lifecycle("r").unwrap().unwrap();
        turn.observe_prompt_tokens(&prompt);
        turn.observe_context_tokens(prompt.len());
        let mut request = test_schedule_request(
            ScheduleMode::TrackedWithLifecycle {
                request_id: "r".into(),
            },
            prompt.len(),
        );
        request.session_context = Some(SessionContext::new("s".into(), None, None, None));
        scheduler.schedule_request_admitted(request).await.unwrap();
        tokio::time::advance(Duration::from_secs(1)).await;
        let check_work = |output| {
            let mut state = shared.state.lock();
            state.refresh_in_flight_work(&shared, Instant::now());
            let work = shared.cost_model.estimate_request_work_secs(
                prompt.len(),
                0,
                prompt.len() + output,
                shared.config.prefill_budget,
            );
            assert!((state.live_u.measured("s").unwrap() * work - 1.0).abs() < 1e-9);
        };

        // The first attempt streams four tokens, and they are charged while it runs.
        turn.sent(worker);
        turn.observe_output_tokens(4);
        turn.observe_output_token_ids(&[2, 3, 4, 5]);
        check_work(4);

        // The handoff discards them. The retry replays only the prompt and returns one token.
        turn.prepare_retry();
        turn.observe_prompt_tokens(&prompt);
        turn.observe_context_tokens(prompt.len());
        turn.sent(worker);
        turn.observe_output_tokens(1);
        turn.observe_output_token_ids(&[6]);
        check_work(1);
        if abort {
            turn.abort(None);
        } else {
            turn.complete();
        }
        tokio::time::timeout(Duration::from_secs(2), async {
            while shared.state.lock().ta.requests.contains_key("r") {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        check_work(1);
        cancel.cancel();
    }

    #[tokio::test(start_paused = true)]
    async fn history_follows_the_hosts_block_size_across_a_pool_replacement() {
        // At 64-token blocks a 32-token budget keeps nothing; at 32 it keeps one block.
        assert_eq!(block_size_replacement(32).await, (32, 0));
        // A turn chunked at 64 that ends after the switch records nothing into the history.
        assert_eq!(block_size_replacement(128).await, (63, 0));
    }

    #[test]
    fn a_turn_chunked_at_a_replaced_block_size_keeps_no_prefix_credit() {
        let meta = RequestMeta {
            root_id: "s".into(),
            block_size: 64,
            prompt_tokens: 64,
            routing_tokens: 64,
            prompt_hashes: vec![1],
            standalone_cached_tokens: Cell::new(63),
            credit_version: Cell::new(0),
            accounted_tokens: Cell::new((0, 0)),
        };
        let history = SessionBlockHistory::new(1024, 32);
        assert_eq!(meta.prefix_credit("s", &history), 0);
        // First-output pricing reads the kept credit.
        assert_eq!(meta.standalone_cached_tokens.get(), 0);
    }

    /// Runs turns of one session across a prefill pool replacement from 64-token blocks to
    /// 32 under a `budget`-token history, while a turn of another session classified at 64
    /// is still running. Returns the session's prefix credit on its second turn after the
    /// replacement, and the history version of the other session once its turn ends.
    async fn block_size_replacement(budget: usize) -> (usize, u64) {
        use dynamo_kv_router::scheduling::config::RouterQueuePolicy;
        use dynamo_kv_router::scheduling::{PolicyProfile, ScheduleMode};
        use dynamo_kv_router::test_utils::{local_test_scheduler, test_schedule_request};
        use dynamo_scheduler::ScheduleRequest;
        use std::sync::atomic::{AtomicU32, Ordering};
        use tokio_util::sync::CancellationToken;

        let block_size = Arc::new(AtomicU32::new(64));
        let context = dynamo_kv_router::plugins::testing::request_classifier_context(
            Arc::clone(&block_size),
            || {
                vec![WorkerInfo::new(
                    WorkerWithDpRank::new(1, 0),
                    WorkerCapacity::new(None, Some(10_000)),
                )]
            },
        );
        let config = DuruConfig {
            max_history_tokens_per_session: budget,
            ..Default::default()
        };
        let cost_model = CostModel::LinearFallback {
            prefill_ms_per_token: config.fallback_prefill_ms_per_token,
            decode_ms_per_step: config.fallback_decode_ms_per_step,
        };
        let classifier = DuruClassifier::from_context(config, cost_model, context);
        let shared = Arc::clone(&classifier.inner);
        let cancel = CancellationToken::new();
        let (scheduler, _configs) = local_test_scheduler(
            HashMap::from([(1, Default::default())]),
            PolicyProfile::synthetic(None, RouterQueuePolicy::Fcfs),
            16,
            cancel.clone(),
        );
        assert!(scheduler.install_request_classifier(Box::new(classifier), cancel.clone()));
        let prompt = Arc::new((0..64).collect::<Vec<u32>>());
        // Admits one 64-token turn of `session` and returns its lifecycle and prefix credit.
        let start = |id: &'static str, session: &'static str| {
            let scheduler = Arc::clone(&scheduler);
            let shared = Arc::clone(&shared);
            let prompt = Arc::clone(&prompt);
            async move {
                let mut turn = scheduler.begin_request_lifecycle(id).unwrap().unwrap();
                turn.observe_prompt_tokens(&prompt);
                scheduler
                    .schedule_request_admitted(ScheduleRequest {
                        session_context: Some(SessionContext::new(
                            session.into(),
                            None,
                            None,
                            None,
                        )),
                        token_seq: None,
                        ..test_schedule_request(
                            ScheduleMode::TrackedWithLifecycle {
                                request_id: id.into(),
                            },
                            64,
                        )
                    })
                    .await
                    .unwrap();
                turn.sent(WorkerWithDpRank::new(1, 0));
                let credit = shared.state.lock().ta.requests[id]
                    .meta
                    .standalone_cached_tokens
                    .get();
                (turn, credit)
            }
        };
        let finish = |mut turn: RequestLifecycle, id: &'static str| {
            let shared = Arc::clone(&shared);
            async move {
                turn.complete();
                tokio::time::timeout(Duration::from_secs(2), async {
                    while shared.state.lock().ta.requests.contains_key(id) {
                        tokio::task::yield_now().await;
                    }
                })
                .await
                .unwrap();
            }
        };

        let (stale, _) = start("stale", "other").await;
        block_size.store(32, Ordering::Release);
        let (turn, _) = start("r1", "s").await;
        finish(turn, "r1").await;
        let (turn, credit) = start("r2", "s").await;
        finish(turn, "r2").await;
        finish(stale, "stale").await;
        let stale_version = shared.state.lock().history.blocks_version("other");
        cancel.cancel();
        (credit, stale_version)
    }

    #[tokio::test(start_paused = true)]
    async fn multimodal_history_preserves_text_and_stops_at_changed_media() {
        // The last block spans the original prompt and its generated output.
        check_streamed_turn(false, 48, Some((2, 42))).await;
        check_streamed_turn(true, 48, Some((2, 42))).await;
        check_streamed_turn(false, 48, Some((2, 99))).await;
        check_streamed_turn(false, 48, Some((1, 99))).await;
    }

    async fn check_streamed_turn(abort: bool, routing_tokens: usize, media: Option<(usize, u64)>) {
        use dynamo_kv_router::scheduling::config::RouterQueuePolicy;
        use dynamo_kv_router::scheduling::{PolicyProfile, ScheduleMode};
        use dynamo_kv_router::test_utils::{local_test_scheduler, test_schedule_request};
        use dynamo_scheduler::ScheduleRequest;
        use tokio_util::sync::CancellationToken;

        let classifier = test_classifier(DuruConfig {
            backend_priority_scale: Some(100.0),
            ..Default::default()
        });
        assert_eq!(
            classifier.required_request_inputs(),
            RequestInputs::PROMPT_TOKENS
                | RequestInputs::OUTPUT_TOKENS
                | RequestInputs::MM_ROUTING_INFO
        );
        let shared = Arc::clone(&classifier.inner);
        let cancel = CancellationToken::new();
        let (scheduler, _configs) = local_test_scheduler(
            HashMap::from([(1, Default::default())]),
            PolicyProfile::synthetic(None, RouterQueuePolicy::Fcfs),
            16,
            cancel.clone(),
        );
        assert!(scheduler.install_request_classifier(Box::new(classifier), cancel.clone()));
        let turn = |id: &str, tokens| ScheduleRequest {
            session_context: Some(SessionContext::new("s1".into(), None, None, None)),
            // The logical history is available even when load tracking supplies no hashes.
            token_seq: None,
            ..test_schedule_request(
                ScheduleMode::TrackedWithLifecycle {
                    request_id: id.into(),
                },
                tokens,
            )
        };

        // Fifteen output tokens complete the block started by the 33rd prompt token.
        let mut first = scheduler.begin_request_lifecycle("r1").unwrap().unwrap();
        first.observe_context_tokens(33);
        let raw_len = if media.is_some() { 20 } else { 33 };
        first.observe_prompt_tokens(&Arc::new((0..raw_len).collect()));
        if let Some((block, _)) = media {
            first.observe_mm_routing_info(
                &(0..33).collect::<Vec<_>>(),
                (0..3).map(|i| if i == block { vec![42] } else { vec![] }),
            );
        }
        scheduler
            .schedule_request_admitted(turn("r1", routing_tokens))
            .await
            .unwrap();
        first.sent(WorkerWithDpRank::new(1, 0));
        first.observe_output_tokens(15);
        first.observe_output_token_ids(&(33..48).collect::<Vec<_>>());
        // Classify the continuation before its predecessor has completed.
        let mut second = scheduler.begin_request_lifecycle("r2").unwrap().unwrap();
        second.observe_prompt_tokens(&Arc::new((0..64).collect()));
        if let Some((block, image)) = media {
            second.observe_mm_routing_info(
                &(0..64).collect::<Vec<_>>(),
                (0..4).map(|i| if i == block { vec![image] } else { vec![] }),
            );
        }
        let request = turn("r2", 64);
        let queued = tokio::spawn({
            let scheduler = Arc::clone(&scheduler);
            async move { scheduler.schedule_request_admitted(request).await }
        });
        tokio::time::timeout(Duration::from_secs(5), async {
            while !shared.state.lock().ta.requests.contains_key("r2") {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert_eq!(
            shared.state.lock().ta.requests["r2"]
                .meta
                .standalone_cached_tokens
                .get(),
            0
        );
        tokio::time::advance(Duration::from_secs(1)).await;
        if abort {
            first.abort(None);
        } else {
            first.complete();
        }
        let admitted = queued.await.unwrap().unwrap();
        let score = shared.state.lock().live_u.measured("s1");
        let work =
            shared
                .cost_model
                .estimate_request_work_secs(33, 0, 48, shared.config.prefill_budget);
        assert!((score.unwrap() * work - 1.0).abs() < 1e-9);
        assert_eq!(
            admitted.backend_priority,
            shared.config.quantize_priority(score)
        );
        assert_eq!(
            shared.state.lock().ta.requests["r2"]
                .meta
                .standalone_cached_tokens
                .get(),
            match media {
                Some((_, 42)) => 48,
                Some((block, _)) => block * 16,
                None if routing_tokens == 33 => 48,
                None => 0,
            }
        );
        cancel.cancel();
    }

    fn child(id: &str) -> SessionContext {
        SessionContext::new(id.into(), Some("root".into()), None, None)
    }

    /// Captures the progress handle the router creates for a classifier that opts into
    /// output token IDs, as Duru does.
    struct ProgressProbe(Arc<Mutex<Option<RequestProgress>>>);

    #[async_trait]
    impl RequestClassifier for ProgressProbe {
        fn required_request_inputs(&self) -> RequestInputs {
            RequestInputs::OUTPUT_TOKENS
        }

        fn classify(
            &mut self,
            request: ClassifyRequest,
            _workers: WorkerCandidates<'_>,
        ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
            *self.0.lock() = Some(request.progress().clone());
            Ok(request)
        }
    }

    /// A progress handle with output token history and the lifecycle that writes it. Duru
    /// reads output counts from that history, which a plain progress pair does not keep.
    async fn streamed_progress(tokens: usize) -> (RequestProgress, RequestLifecycle) {
        use dynamo_kv_router::scheduling::config::RouterQueuePolicy;
        use dynamo_kv_router::scheduling::{PolicyProfile, ScheduleMode};
        use dynamo_kv_router::test_utils::{local_test_scheduler, test_schedule_request};
        use tokio_util::sync::CancellationToken;

        let (scheduler, _configs) = local_test_scheduler(
            HashMap::from([(1, Default::default())]),
            PolicyProfile::synthetic(None, RouterQueuePolicy::Fcfs),
            16,
            CancellationToken::new(),
        );
        let captured = Arc::default();
        assert!(scheduler.install_request_classifier(
            Box::new(ProgressProbe(Arc::clone(&captured))),
            CancellationToken::new(),
        ));
        let mut lifecycle = scheduler.begin_request_lifecycle("a").unwrap().unwrap();
        // The router records the prompt first, so a retry can replay it.
        lifecycle.observe_prompt_tokens(&Arc::new(vec![0; tokens]));
        scheduler
            .schedule_request_admitted(test_schedule_request(
                ScheduleMode::TrackedWithLifecycle {
                    request_id: "a".into(),
                },
                tokens,
            ))
            .await
            .unwrap();
        let progress = captured.lock().take().unwrap();
        (progress, lifecycle)
    }

    async fn start_child(classifier: &mut DuruClassifier, tokens: usize) -> RequestLifecycle {
        classify(
            classifier,
            classify_request(tokens, Some("a"), Some(child("a")), None),
        )
        .unwrap();
        let (progress, reply) = streamed_progress(tokens).await;
        classifier
            .inner
            .state
            .lock()
            .ta
            .requests
            .get_mut("a")
            .unwrap()
            .progress = progress;
        classifier
            .on_event(ClassifyEvent::Sent {
                request_id: "a".into(),
                worker: WorkerWithDpRank::new(1, 0),
            })
            .await;
        reply
    }

    #[tokio::test(start_paused = true)]
    async fn cached_alpha_exception_rechecks_sibling_progress() {
        let mut config = DuruConfig::default();
        // A fits, but B needs an alpha exception while A is running.
        config.thunderagent.buffer_per_program = 4000;
        let mut classifier = test_classifier(config);
        let gate = classifier.dispatch_gate().unwrap();
        let mut reply = start_child(&mut classifier, 2048).await;
        tokio::time::advance(Duration::from_millis(70)).await;
        let b = child("b");
        classify(
            &mut classifier,
            classify_request(64, Some("b"), Some(b.clone()), None),
        )
        .unwrap();
        let head = DispatchHead::new(Some("b"), Some(&b), 64, None, "default", Instant::now());
        // The score exceeds alpha, but the host cannot dispatch yet.
        let mut tried = false;
        gate.prepare(
            &|_, _| true,
            &|_, _, _| true,
            &|_, _, _| false,
            &mut |_, _, _| {
                tried = true;
                false
            },
        );
        assert!(tried);
        assert!(matches!(gate.check(&head), DispatchDecision::Hold { .. }));

        tokio::time::advance(Duration::from_millis(10)).await;
        reply.observe_output_token_ids(&[0]);
        gate.prepare(
            &|_, _| true,
            &|_, _, _| true,
            &|_, _, _| false,
            &mut |_, _, _| true,
        );
        // The cached order is still valid, but U is now 80 / 102.4.
        let DispatchDecision::Hold { until: Some(wake) } = gate.check(&head) else {
            panic!("sibling work must prevent forced admission and schedule a recheck");
        };
        assert!(wake > Instant::now() && wake < Instant::now() + Duration::from_millis(90));
        tokio::time::advance(wake - Instant::now()).await;
        gate.prepare(
            &|_, _| true,
            &|_, _, _| true,
            &|_, _, _| false,
            &mut |_, _, _| true,
        );
        assert!(matches!(gate.check(&head), DispatchDecision::Go { .. }));
    }

    #[tokio::test(start_paused = true)]
    async fn cached_ranking_rearms_alpha_when_a_retry_removes_all_work() {
        // A and B share a root. B needs an alpha exception to dispatch.
        let mut config = DuruConfig::default();
        config.thunderagent.buffer_per_program = 5000;
        let mut classifier = test_classifier(config);
        let gate = classifier.dispatch_gate().unwrap();
        let mut reply = start_child(&mut classifier, 64).await;
        tokio::time::advance(Duration::from_millis(20)).await;
        // A's 100 streamed tokens are the root's only work: W = 3.2 + 99 x 15 ms.
        reply.observe_output_token_ids(&[0; 100]);
        let b = child("b");
        classify(
            &mut classifier,
            classify_request(64, Some("b"), Some(b.clone()), None),
        )
        .unwrap();
        let head = DispatchHead::new(Some("b"), Some(&b), 64, None, "default", Instant::now());
        gate.prepare(
            &|_, _| true,
            &|_, _, _| true,
            &|_, _, _| false,
            &mut |_, _, _| true,
        );
        let DispatchDecision::Hold { until: Some(wake) } = gate.check(&head) else {
            panic!("B is far below alpha and must wait with a wake");
        };
        assert!(wake > Instant::now() + Duration::from_secs(1));

        // Within the cached ranking's lifetime, a retry discards all of A's output.
        tokio::time::advance(Duration::from_millis(10)).await;
        reply.prepare_retry();
        reply.observe_prompt_tokens(&Arc::new(vec![0; 64]));
        gate.prepare(
            &|_, _| true,
            &|_, _, _| true,
            &|_, _, _| false,
            &mut |_, _, _| true,
        );
        // B's score falls back to its 63.2 ms lookahead: U = 30 / 63.2. The wake must follow,
        // at 63.2 ms of entitlement, rather than the crossing computed from A's old work.
        let DispatchDecision::Hold { until: Some(wake) } = gate.check(&head) else {
            panic!("B must wait for its alpha crossing");
        };
        let after = wake - Instant::now();
        assert!(
            after > Duration::from_millis(30) && after < Duration::from_millis(40),
            "{after:?}"
        );
        tokio::time::advance(after).await;
        gate.prepare(
            &|_, _| true,
            &|_, _, _| true,
            &|_, _, _| false,
            &mut |_, _, _| true,
        );
        assert!(matches!(gate.check(&head), DispatchDecision::Go { .. }));
    }

    #[tokio::test(start_paused = true)]
    async fn cached_siblings_gain_an_alpha_exception_on_first_output() {
        // A, B and C have the same parent. A is running while B and C wait.
        // A's first output changes the parent's score for both waiting children.
        let mut config = DuruConfig::default();
        config.thunderagent.buffer_per_program = 5000;
        let mut classifier = test_classifier(config);
        let gate = classifier.dispatch_gate().unwrap();
        let mut reply = start_child(&mut classifier, 64).await;
        tokio::time::advance(Duration::from_millis(10)).await;
        for id in ["b", "c"] {
            classify(
                &mut classifier,
                classify_request(64, Some(id), Some(child(id)), None),
            )
            .unwrap();
        }
        let b = child("b");
        let head = DispatchHead::new(Some("b"), Some(&b), 64, None, "default", Instant::now());
        // The initial lookahead gives U = 10 / 63.2, too low to force admission.
        gate.prepare(
            &|_, _| true,
            &|_, _, _| true,
            &|_, _, _| false,
            &mut |_, _, _| true,
        );
        assert!(matches!(gate.check(&head), DispatchDecision::Hold { .. }));

        tokio::time::advance(Duration::from_millis(10)).await;
        reply.observe_output_token_ids(&[0]);
        // A's first token gives U = 20 / 3.2. Even if A generates more tokens
        // between the checks for B and C, both should qualify in this pass.
        let mut tried = 0;
        gate.prepare(
            &|_, _| true,
            &|_, _, _| true,
            &|_, _, _| false,
            &mut |_, _, _| {
                tried += 1;
                if tried == 1 {
                    reply.observe_output_token_ids(&[0; 35]);
                }
                false
            },
        );
        assert_eq!(tried, 2);
        // The next pass must see the additional work, even with the same cached order.
        gate.prepare(
            &|_, _| true,
            &|_, _, _| true,
            &|_, _, _| false,
            &mut |_, _, _| panic!("the root no longer qualifies"),
        );
        assert!(matches!(gate.check(&head), DispatchDecision::Hold { .. }));
    }

    #[tokio::test(start_paused = true)]
    async fn sibling_score_counts_streamed_work_once_through_completion() {
        let mut classifier = test_classifier(DuruConfig {
            backend_priority_scale: Some(1000.0),
            ..Default::default()
        });
        let gate = classifier.dispatch_gate().unwrap();
        let worker = WorkerWithDpRank::new(1, 0);
        let mut reply = start_child(&mut classifier, 64).await;
        tokio::time::advance(Duration::from_millis(200)).await;
        reply.observe_output_token_ids(&[0; 100]);

        // A's 100 output tokens make U < 1. Using B's five-step lookahead would force admission.
        let b = child("b");
        let queued = classify(
            &mut classifier,
            classify_request(9800, Some("b"), Some(b.clone()), None),
        )
        .unwrap();
        let expected =
            |outputs: usize, elapsed: f64| elapsed / (0.0032 + (outputs - 1) as f64 * 0.015);
        assert_eq!(
            queued.backend_priority(),
            Some((1000.0 * expected(100, 0.2)).round() as i32)
        );
        let check = |outputs, elapsed| {
            gate.prepare(
                &|_, _| true,
                &|_, _, _| true,
                &|_, _, _| false,
                &mut |_, _, _| true,
            );
            let head =
                DispatchHead::new(Some("b"), Some(&b), 9800, None, "default", Instant::now());
            assert!(matches!(gate.check(&head), DispatchDecision::Hold { .. }));
            let inner = classifier.inner.state.lock();
            let score = inner.ranking.as_ref().unwrap().candidates[0].2.unwrap();
            assert!((score - expected(outputs, elapsed)).abs() < 1e-9);
        };
        check(100, 0.2);
        reply.observe_output_token_ids(&[0; 5]);
        tokio::time::advance(RANKING_TTL).await;
        check(105, 0.3);
        tokio::time::advance(RANKING_TTL).await;
        check(105, 0.4);
        // The final two tokens arrive with the reply's end. The context total in the
        // completion event is not read; the streamed output is the only count.
        reply.observe_output_token_ids(&[0; 2]);
        classifier
            .on_event(ClassifyEvent::Completed {
                request_id: "a".into(),
                worker,
                context_tokens: Some(171),
            })
            .await;
        gate.prepare(
            &|_, _| true,
            &|_, _, _| true,
            &|_, _, _| false,
            &mut |_, _, _| true,
        );
        let score = classifier
            .inner
            .state
            .lock()
            .live_u
            .measured("root")
            .unwrap();
        assert!((score - expected(107, 0.4)).abs() < 1e-9);
    }

    #[tokio::test(start_paused = true)]
    async fn entitlement_counts_a_session_until_its_last_request_ends() {
        let mut classifier = test_classifier(DuruConfig {
            capacity_override: Some(4.0),
            ..DuruConfig::default()
        });
        let session = SessionContext::new("agent".into(), None, None, None);
        let request = |id| classify_request(32, Some(id), Some(session.clone()), None);
        classify(&mut classifier, request("first")).unwrap();
        classify(&mut classifier, request("queued")).unwrap();
        let (progress, mut reply) = streamed_progress(32).await;
        classifier
            .inner
            .state
            .lock()
            .ta
            .requests
            .get_mut("first")
            .unwrap()
            .progress = progress;

        tokio::time::advance(Duration::from_secs(2)).await;
        reply.observe_output_token_ids(&[0; 16]);
        classifier
            .on_event(ClassifyEvent::Completed {
                request_id: "first".into(),
                worker: WorkerWithDpRank::new(1, 0),
                context_tokens: Some(48),
            })
            .await;
        let after_first = classifier
            .inner
            .state
            .lock()
            .live_u
            .measured("agent")
            .unwrap();

        tokio::time::advance(Duration::from_secs(2)).await;
        classifier
            .on_event(ClassifyEvent::Aborted {
                request_id: "queued".into(),
                worker: None,
                error: None,
            })
            .await;
        // Both intervals count once, including the interval spent only in the queue.
        let after_abort = classifier
            .inner
            .state
            .lock()
            .live_u
            .measured("agent")
            .unwrap();
        assert_eq!(after_abort, 2.0 * after_first);

        // The non-final session makes a tool call before it needs the model again.
        tokio::time::advance(Duration::from_secs(10)).await;
        classify(&mut classifier, request("next")).unwrap();
        assert_eq!(
            classifier.inner.state.lock().live_u.measured("agent"),
            Some(after_abort)
        );
    }

    #[tokio::test(start_paused = true)]
    async fn nested_sessions_inherit_the_stored_root_unless_an_explicit_root_is_supplied() {
        let mut classifier = test_classifier(DuruConfig {
            root_header: Some("X-Root".into()),
            ..DuruConfig::default()
        });
        let submit = |classifier: &mut DuruClassifier,
                      id: &str,
                      agent: &str,
                      parent: Option<&str>,
                      root: Option<&str>| {
            let mut session = SessionContext::new(
                agent.into(),
                parent.map(str::to_owned),
                Some(id == "b1"),
                None,
            );
            if let Some(root) = root {
                session = session.with_agent_headers(Arc::new(
                    [("x-root".to_owned(), vec![root.to_owned()])].into(),
                ));
            }
            classify(
                classifier,
                classify_request(32, Some(id), Some(session), None),
            )
            .unwrap();
            classifier.inner.state.lock().ta.requests[id]
                .meta
                .root_id
                .clone()
        };
        assert_eq!(submit(&mut classifier, "a1", "A", None, None), "A");
        assert_eq!(submit(&mut classifier, "b1", "B", Some("A"), None), "A");
        classifier
            .on_event(ClassifyEvent::Completed {
                request_id: "b1".into(),
                worker: WorkerWithDpRank::new(1, 0),
                context_tokens: Some(48),
            })
            .await;
        tokio::time::advance(Duration::from_secs(60)).await;
        assert_eq!(submit(&mut classifier, "c1", "C", Some("B"), None), "A");
        assert_eq!(submit(&mut classifier, "c2", "C", None, None), "A");
        assert_eq!(
            submit(&mut classifier, "d1", "D", Some("C"), Some("other")),
            "other"
        );
        assert_eq!(submit(&mut classifier, "e1", "E", Some("D"), None), "other");
    }

    #[tokio::test(start_paused = true)]
    async fn elapsed_hold_deadline_still_arms_a_retry() {
        let mut classifier = test_classifier(DuruConfig::default());
        let gate = classifier.dispatch_gate().unwrap();
        let session = SessionContext::new("s".into(), None, None, None);
        classify(
            &mut classifier,
            classify_request(32, Some("a"), Some(session.clone()), None),
        )
        .unwrap();
        let head = DispatchHead::new(
            Some("a"),
            Some(&session),
            32,
            None,
            "default",
            Instant::now(),
        );
        gate.prepare(
            &|_, _| true,
            &|_, _, _| true,
            &|_, _, _| false,
            &mut |_, _, _| false,
        );
        let DispatchDecision::Hold { until: Some(at) } = gate.check(&head) else {
            panic!("busy worker must yield a timed hold");
        };
        tokio::time::advance(at - Instant::now()).await;
        assert!(
            matches!(gate.check(&head), DispatchDecision::Hold { until: Some(retry) } if retry > Instant::now())
        );
    }

    #[tokio::test(start_paused = true)]
    async fn busy_winner_backfills_an_available_lane_and_is_reconsidered() {
        let mut classifier = test_classifier(DuruConfig::default());
        let gate = classifier.dispatch_gate().unwrap();
        let a = SessionContext::new("a".into(), None, None, None);
        let b = SessionContext::new("b".into(), None, None, None);
        classify(
            &mut classifier,
            classify_request(32, Some("a"), Some(a.clone()), None),
        )
        .unwrap();
        classify(
            &mut classifier,
            classify_request(32, Some("b"), Some(b.clone()), None),
        )
        .unwrap();
        let t = Instant::now();
        let a_head = DispatchHead::new(Some("a"), Some(&a), 32, None, "default", t);
        let b_head = DispatchHead::new(Some("b"), Some(&b), 32, None, "default", t);
        let mut probes = Vec::new();
        gate.prepare(
            &|_, _| true,
            &|_, _, _| true,
            &|_, _, _| false,
            &mut |_, id, _| {
                probes.push(id.to_owned());
                id == "b"
            },
        );
        assert_eq!(probes, ["a", "b"]);
        assert!(matches!(gate.check(&a_head), DispatchDecision::Hold { .. }));
        assert!(matches!(gate.check(&b_head), DispatchDecision::Go { .. }));
        gate.attach(DispatchRecheck::new(Arc::new(|| {
            panic!("an ordinary dispatch should not request a full recheck")
        })));
        gate.dispatched(&b_head, Some(WorkerWithDpRank::new(1, 0)));
        gate.prepare(
            &|_, _| true,
            &|_, _, _| true,
            &|_, _, _| false,
            &mut |_, _, _| true,
        );
        assert!(matches!(gate.check(&a_head), DispatchDecision::Go { .. }));
    }

    #[test]
    fn dispatch_time_priority_is_quantized_and_clamped() {
        let config = DuruConfig {
            backend_priority_scale: Some(100.0),
            backend_priority_min: 10,
            backend_priority_max: 500,
            ..DuruConfig::default()
        };
        assert_eq!(config.quantize_priority(Some(0.01)), Some(10));
        assert_eq!(config.quantize_priority(Some(2.5)), Some(250));
        assert_eq!(config.quantize_priority(Some(99.0)), Some(500));
        assert_eq!(config.quantize_priority(None), None);
    }
}
