// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::{
    FindBestMatchAdmission,
    routing_host::{kv_selection::SelectionOutcome, request_guard::RouteObservation},
};
use dynamo_model_card::local_model::runtime_config::TOPOLOGY_TAINT_PREFIX;

impl RoutingHost {
    #[allow(clippy::too_many_arguments)]
    async fn select_request_outcome(
        &self,
        request: &SingleIn<PreprocessedRequest>,
        phase: RequestPhase,
        is_query_only: bool,
        affinity_target: Option<AffinityTarget>,
        planned_worker: Option<WorkerWithDpRank>,
        admission: FindBestMatchAdmission,
        budget: &CleanupBudget,
    ) -> Result<SelectionOutcome, Error> {
        let context_id = request.context().id().to_string();
        let staged_kv = StagedKv::for_request(request.content());
        let policy_class = request.metadata().get("policy-class").cloned();
        let session_context = request
            .agent_context
            .as_ref()
            .map(to_worker_selection_session_context);
        let routing_parts = RoutingRequestParts::new(request);
        let request_context = request.context().clone();
        let selection_future = self
            .select_worker_outcome(
                &context_id,
                request,
                routing_parts,
                phase,
                is_query_only,
                SelectionOptions {
                    pinned_target: match self.session_affinity_mode {
                        SessionAffinityMode::Hard => affinity_target,
                        SessionAffinityMode::Soft => None,
                    },
                    affinity_target: match self.session_affinity_mode {
                        SessionAffinityMode::Hard => None,
                        SessionAffinityMode::Soft => affinity_target,
                    },
                    planned_worker,
                    policy_class,
                    session_context,
                    admission,
                },
            )
            .instrument(tracing::info_span!("kv_router.select_worker"));

        let outcome = await_with_cleanup_policy(
            request_context.as_ref(),
            phase,
            staged_kv,
            "kv.select_worker",
            budget,
            selection_future,
        )
        .await??;
        if let SelectionOutcome::Routed(selection) = &outcome {
            self.check_current_kv_candidate(request, selection.worker.worker_id)?;
        }
        Ok(outcome)
    }

    async fn select_request(
        &self,
        request: &SingleIn<PreprocessedRequest>,
        phase: RequestPhase,
        is_query_only: bool,
        affinity_target: Option<AffinityTarget>,
        budget: &CleanupBudget,
    ) -> Result<WorkerSelection, Error> {
        self.select_request_outcome(
            request,
            phase,
            is_query_only,
            affinity_target,
            None,
            FindBestMatchAdmission::WithAdmission,
            budget,
        )
        .await?
        .into_result()
    }

    pub(super) async fn select_with_affinity(
        &self,
        request: &SingleIn<PreprocessedRequest>,
        phase: RequestPhase,
        is_query_only: bool,
        budget: &CleanupBudget,
    ) -> Result<(WorkerSelection, Option<Hold>), Error> {
        self.validate_explicit_worker(request.content(), phase)?;
        let select = || {
            self.select_with_session_affinity(request, phase, is_query_only, budget, |target| {
                self.select_request(request, phase, is_query_only, target, budget)
            })
        };
        if is_query_only {
            return select().await;
        }
        self.select_with_request_lifecycle(request, phase, select)
            .await
    }

    /// Claim or begin the classifier lifecycle for `request`, run the selection
    /// future built by `select` under it, and attach it to the selection.
    /// Selection failures either park the lifecycle for a migration retry or
    /// abort it with the cause.
    ///
    /// `select` is a constructor rather than a future so the selection future
    /// lives in exactly one slot: taking it by value gave the caller's future a
    /// second copy, and in debug builds that doubled footprint overflowed the
    /// test-thread stack under `block_on`.
    async fn select_with_request_lifecycle<Fut>(
        &self,
        request: &SingleIn<PreprocessedRequest>,
        phase: RequestPhase,
        select: impl FnOnce() -> Fut,
    ) -> Result<(WorkerSelection, Option<Hold>), Error>
    where
        Fut: Future<Output = Result<(WorkerSelection, Option<Hold>), Error>>,
    {
        // Decode/aggregated routing owns the logical request's classifier.
        // A retry can run prefill again with the same MigrationState; that hop
        // must leave the parked decode lifecycle for the decode host to resume.
        match phase {
            RequestPhase::Prefill => return select().await,
            RequestPhase::Decode | RequestPhase::Aggregated => {}
        }
        let mut lifecycle = request
            .migration_state
            .as_ref()
            .and_then(|state| state.take_request_lifecycle());
        if lifecycle.is_none() {
            lifecycle = self
                .kv_router()
                .begin_request_lifecycle(request.context().id())
                .map_err(|error| classifier_failure_response(request.context().id(), &error))?
                .map(Box::new);
        }

        let (mut selection, affinity) = match select().await {
            Ok(selection) => selection,
            Err(error) => {
                let error = self.decode_domain_unreachable(request, error);
                if let Some(mut lifecycle) = lifecycle.take() {
                    if let Some(classifier_error) = classification_failure(&error) {
                        lifecycle.abort(Some(classifier_abort_error(classifier_error)));
                        return Err(classifier_failure_response(
                            request.context().id(),
                            classifier_error,
                        ));
                    }
                    if crate::migration::is_migratable(error.as_ref())
                        && crate::lora_routing::allows_replay(request)
                        && let Some(state) = request.migration_state.as_ref()
                    {
                        lifecycle.prepare_retry();
                        state.store_request_lifecycle(lifecycle);
                    } else {
                        lifecycle.abort(Some(
                            dynamo_frontend_protocols::request_state::migration::owned_abort_error(
                                error.as_ref(),
                            ),
                        ));
                    }
                }
                return Err(error);
            }
        };
        if let Some(lifecycle) = lifecycle.as_mut() {
            lifecycle.selected(selection.worker);
        }
        selection.request_lifecycle = lifecycle;
        Ok((selection, affinity))
    }

    fn route_signals(&self, selection: &WorkerSelection) -> RoutePlanSignals {
        let total_kv_blocks = match selection.selected_worker_load {
            Some(load) => load
                .total_kv_blocks
                .and_then(|blocks| blocks.try_into().ok()),
            None => self
                .kv_router()
                .workers_with_configs
                .borrow()
                .get(&selection.worker.worker_id)
                .and_then(WorkerConfigLike::total_kv_blocks),
        };
        RoutePlanSignals {
            worker: selection.worker,
            overlap_blocks: selection.overlap_amount,
            cached_tokens: selection.cached_tokens,
            potential_decode_blocks: selection.potential_decode_blocks,
            total_kv_blocks,
        }
    }

    pub(crate) async fn preview_kv_route(
        &self,
        request: &SingleIn<PreprocessedRequest>,
        phase: RequestPhase,
    ) -> Result<RoutePreview, Error> {
        // The conditional route's first stage. The budget travels with the
        // preview into the plan and on into dispatch, so the whole route shares
        // one deadline.
        let budget = CleanupBudget::default();
        if self.kv_router_if_enabled().is_none() {
            return Err(anyhow::anyhow!("KV route previews require KV routing"));
        }
        self.validate_explicit_worker(request.content(), phase)?;

        let phase_label = phase.to_string();
        let route_guard = StageGuard::new(STAGE_ROUTE, &phase_label);
        let (outcome, _) = self
            .select_with_session_affinity(request, phase, true, &budget, |target| {
                self.select_request_outcome(
                    request,
                    phase,
                    true,
                    target,
                    None,
                    FindBestMatchAdmission::WithoutAdmission,
                    &budget,
                )
            })
            .await?;
        let selection = outcome.into_result()?;
        let signals = self.route_signals(&selection);
        drop(route_guard);
        Ok(RoutePreview {
            request_id: request.context().id().to_string(),
            phase,
            signals,
            budget,
        })
    }

    /// Select, admit and book a worker for `request` in `phase`: the one booking
    /// step every KV route takes, direct or previewed.
    ///
    /// `planned_worker` pins the worker a [`RoutePreview`] chose; the explicit
    /// worker check already ran for that preview, so it runs here only for a
    /// route without one. The returned plan owns the booking until
    /// [`Self::dispatch_kv_plan`] moves it into the request guard, or
    /// [`RoutePlan::abort`] releases it.
    pub(super) async fn plan_kv_route(
        &self,
        request: &SingleIn<PreprocessedRequest>,
        phase: RequestPhase,
        planned_worker: Option<WorkerWithDpRank>,
        budget: CleanupBudget,
    ) -> Result<RoutePlan, Error> {
        if self.kv_router_if_enabled().is_none() {
            return Err(anyhow::anyhow!("KV route plans require KV routing"));
        }
        if planned_worker.is_none() {
            self.validate_explicit_worker(request.content(), phase)?;
        }

        let phase_label = phase.to_string();
        let route_guard = StageGuard::new(STAGE_ROUTE, &phase_label);
        let select = || {
            self.select_with_session_affinity(request, phase, false, &budget, |target| {
                let budget = &budget;
                async move {
                    self.select_request_outcome(
                        request,
                        phase,
                        false,
                        target,
                        planned_worker,
                        FindBestMatchAdmission::WithAdmission,
                        budget,
                    )
                    .await?
                    .into_result()
                }
            })
        };
        let (mut selection, affinity) = self
            .select_with_request_lifecycle(request, phase, select)
            .await?;
        drop(route_guard);
        Ok(RoutePlan {
            phase,
            cleanup: KvRequestCleanup::new(
                Arc::clone(self.kv_router()),
                request.context().id().to_string(),
                selection.worker,
                selection.booking.take(),
            ),
            selection,
            affinity,
            budget,
        })
    }

    pub(crate) async fn plan_kv_route_from_preview(
        &self,
        request: &SingleIn<PreprocessedRequest>,
        preview: RoutePreview,
    ) -> Result<RoutePlan, Error> {
        if request.context().id() != preview.request_id {
            return Err(anyhow::anyhow!(
                "KV route preview belongs to request {}, not {}",
                preview.request_id,
                request.context().id(),
            ));
        }
        // Inherited, not restarted: this stage continues the route the preview
        // opened, on the preview's budget.
        self.plan_kv_route(
            request,
            preview.phase,
            Some(preview.signals.worker),
            preview.budget,
        )
        .await
    }

    pub(crate) async fn dispatch_kv_plan(
        &self,
        request: SingleIn<PreprocessedRequest>,
        plan: RoutePlan,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
        self.dispatch_kv_plan_with_validation(request, plan, || async { Ok(()) })
            .await
    }

    pub(crate) async fn dispatch_kv_plan_with_validation<Fut>(
        &self,
        request: SingleIn<PreprocessedRequest>,
        plan: RoutePlan,
        validate: impl FnOnce() -> Fut + Send,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error>
    where
        Fut: Future<Output = Result<(), Error>> + Send,
    {
        let RoutePlan {
            phase,
            mut selection,
            cleanup,
            affinity,
            budget,
            ..
        } = plan;
        let mut guard = self
            .track_planned_selection(&request, &mut selection, phase, cleanup, &budget)
            .await?;
        if let Err(error) = validate().await {
            guard.abort(Some(error.as_ref())).await;
            return Err(error);
        }
        self.dispatch_selection(request, selection, phase, guard, &budget, affinity)
            .await
    }

    pub(crate) async fn prefill_worker_busy(
        &self,
        request: &SingleIn<PreprocessedRequest>,
        threshold: f64,
    ) -> Result<bool, Error> {
        // A local budget is sound here and only here: the probe is pinned to
        // `RequestPhase::Prefill`, which never selects `DispatchWhenStopped`, so
        // nothing it runs can arm or spend a budget.
        let budget = CleanupBudget::default();
        if self.kv_router_if_enabled().is_none() {
            return Err(anyhow::anyhow!("prefill load probe requires KV routing"));
        }

        let (outcome, _) = self
            .select_with_session_affinity(request, RequestPhase::Prefill, true, &budget, |target| {
                self.select_request_outcome(
                    request,
                    RequestPhase::Prefill,
                    true,
                    target,
                    None,
                    FindBestMatchAdmission::WithoutAdmission,
                    &budget,
                )
            })
            .await?;
        match outcome {
            SelectionOutcome::Routed(selection) => selection
                .selected_worker_load
                .map(|load| load.prefill_load_exceeds(threshold))
                .ok_or_else(|| anyhow::anyhow!("advisory prefill selection returned no load")),
            SelectionOutcome::QueueRejected(_) => Ok(true),
        }
    }

    /// Move a plan's booking into a [`RequestGuard`] and record the routing
    /// decision for `phase`.
    pub(super) async fn track_planned_selection(
        &self,
        request: &SingleIn<PreprocessedRequest>,
        selection: &mut WorkerSelection,
        phase: RequestPhase,
        cleanup: KvRequestCleanup,
        budget: &CleanupBudget,
    ) -> Result<RequestGuard, Error> {
        let context_id = request.context().id().to_string();
        let staged_kv = StagedKv::for_request(request.content());
        let request_context = request.context().clone();
        let routing_parts = RoutingRequestParts::new(request);
        let chooser = self.kv_router();
        let block_size = chooser.block_size() as usize;
        let selected_worker = selection.worker;
        let kv_route = selection
            .max_raw_cached_tokens
            .zip(selection.selected_raw_cached_tokens)
            .map(
                |(max_raw_cached_tokens, selected_raw_cached_tokens)| RouteObservation {
                    prompt_tokens: routing_parts.token_ids.len() as u64,
                    best_router_tokens: max_raw_cached_tokens as u64,
                    selected_router_tokens: selected_raw_cached_tokens as u64,
                },
            );
        let mut guard = RequestGuard::new_kv_with_cleanup(
            self.request_metrics.clone(),
            cleanup,
            request,
            phase,
            kv_route,
            selection.request_lifecycle.take(),
        );

        let record_result: Result<(), Error> = async {
            if chooser.indexer().records_routing_decisions() {
                let worker = selected_worker;
                let hashes = if let Some(hashes) = selection.routing_hashes.take() {
                    hashes
                } else {
                    let routing = request.routing.as_ref();
                    let mut tokens_with_hashes = TokensWithHashes::new(
                        routing_parts.token_ids.to_vec(),
                        chooser.block_size(),
                    )
                    .with_lookahead_tokens(chooser.lookahead_tokens());
                    if let Some(infos) = routing_parts.block_mm_infos {
                        tokens_with_hashes = tokens_with_hashes.with_mm_infos(infos.to_vec());
                    }
                    if let Some(lora_name) = routing.and_then(|r| r.lora_name.clone()) {
                        tokens_with_hashes = tokens_with_hashes.with_lora_name(lora_name);
                    }
                    if let Some(cache_namespace) = routing.and_then(|r| r.cache_namespace.clone()) {
                        tokens_with_hashes =
                            tokens_with_hashes.with_cache_namespace(cache_namespace);
                    }
                    let local_hashes = tokens_with_hashes.get_or_compute_block_hashes().to_vec();
                    let sequence_hashes = tokens_with_hashes.get_or_compute_seq_hashes().to_vec();
                    dynamo_kv_indexer::host::RoutingDecisionHashes {
                        local_hashes,
                        sequence_hashes,
                    }
                };
                let record_result = if guard.has_approximate_lru() {
                    await_with_cleanup_policy(
                        request_context.as_ref(),
                        phase,
                        staged_kv,
                        "kv.record_routing_decision",
                        budget,
                        guard.acquire_approximate_lru(hashes),
                    )
                    .await?
                } else {
                    await_with_cleanup_policy(
                        request_context.as_ref(),
                        phase,
                        staged_kv,
                        "kv.record_routing_decision",
                        budget,
                        chooser.record_routing_decision_hashes(hashes, worker),
                    )
                    .await?
                };
                if let Err(error) = record_result {
                    tracing::warn!(
                        request_id = %context_id,
                        worker_id = selection.worker.worker_id,
                        dp_rank = selection.worker.dp_rank,
                        error = %error,
                        "Failed to record routing decision"
                    );
                }
            }

            if let Some(ref tracker) = request.tracker {
                let isl_blocks = routing_parts.token_ids.len().div_ceil(block_size);
                tracker.record_kv_hit(selection.effective_overlap_blocks, isl_blocks);
                tracker.record_isl(routing_parts.token_ids.len(), Some(selection.cached_tokens));
                tracker.record_worker(
                    selection.worker.worker_id,
                    Some(selection.worker.dp_rank),
                    chooser.worker_type(),
                );
                tracker.record_router_queue_depth(chooser.pending_count());
                if let Some(hit_rate) = tracker.kv_hit_rate() {
                    guard.request_metrics().kv_hit_rate.observe(hit_rate);
                }
            }
            guard
                .request_metrics()
                .input_sequence_tokens
                .with_label_values(&[phase.as_str(), &request.model])
                .observe(request.token_ids.len() as f64);
            Ok(())
        }
        .await;

        if let Err(error) = record_result {
            guard.abort(Some(error.as_ref())).await;
            return Err(error);
        }
        Ok(guard)
    }

    /// Send a tracked selection in `phase` and hand the response stream to its
    /// guard. On success the session-affinity hold, if any, is committed to the
    /// worker and its lease moves into the guard; a failed send under hard
    /// affinity invalidates a hold whose target is no longer valid.
    pub(super) async fn dispatch_selection(
        &self,
        request: SingleIn<PreprocessedRequest>,
        selection: WorkerSelection,
        phase: RequestPhase,
        mut guard: RequestGuard,
        budget: &CleanupBudget,
        affinity: Option<Hold>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
        let context_id = request.context().id().to_string();
        let request_context = request.context().clone();
        let route_trace_context = get_route_trace_context(&request);
        let staged_kv = StagedKv::for_request(request.content());
        let phase_label = phase.to_string();
        let worker = selection.worker;
        if let Err(error) = self.check_current_kv_candidate(&request, worker.worker_id) {
            guard.abort(Some(error.as_ref())).await;
            return Err(error);
        }
        self.warn_if_output_replay_annotation_ignored(&request, &selection);

        let (mut backend_input, context) = request.into_parts();
        backend_input.routing_mut().dp_rank = Some(selection.worker.dp_rank);
        // The router owns the KV hint: the selection's hint policies composed it for this attempt
        // and worker, so it replaces any hint the request carried, and a retry replaces it again.
        backend_input.kv_hint = selection.kv_hint;
        // Stamped after admission, so the request's time in the router queue counts too.
        backend_input.stamp_elapsed_since_arrival();
        if let Some(priority) = selection.backend_priority {
            backend_input.routing_mut().priority = Some(priority);
        }
        let updated_request = context.map(|_| backend_input);
        guard.begin_dispatch(&phase_label, updated_request.content());

        let dispatch = self
            .inner
            .dispatch_kv_admitted(updated_request, selection.worker.worker_id);
        let route_span = tracing::info_span!(
            target: "request_span",
            "kv_router.route_request",
            otel.kind = "client",
            request_id = %context_id,
            worker_id = tracing::field::Empty,
            dp_rank = selection.worker.dp_rank,
            overlap_blocks = selection.overlap_amount,
            phase = ?phase,
            "request.attempt" = tracing::field::Empty,
            "request.outcome" = tracing::field::Empty,
            "migration.is_retry" = tracing::field::Empty,
            "migration.reason" = tracing::field::Empty,
            "migration.from_worker_id" = tracing::field::Empty,
            "migration.tokens_completed" = tracing::field::Empty,
            "cancellation.signal" = tracing::field::Empty,
            "error.type" = tracing::field::Empty,
            otel.status_code = tracing::field::Empty,
            otel.status_description = tracing::field::Empty,
        );
        record_route_span_start(
            &route_span,
            route_trace_context.as_deref(),
            selection.worker.worker_id,
        );
        let dispatch_result = await_with_cleanup_policy(
            request_context.as_ref(),
            phase,
            staged_kv,
            "kv.dispatch",
            budget,
            dispatch.instrument(route_span.clone()),
        )
        .await
        .and_then(|result| result);
        let response_stream = match dispatch_result {
            Ok(stream) => stream,
            Err(error) => {
                record_route_error(&route_span, error.as_ref());
                if self.session_affinity_mode == SessionAffinityMode::Hard
                    && !self.affinity_target_is_valid(route_target(worker))
                    && let Some(hold) = affinity
                {
                    hold.invalidate();
                }
                let typed_error = error
                    .chain()
                    .find_map(|cause| cause.downcast_ref::<DynamoError>().cloned());
                guard.record_migration_failure(typed_error);
                if !crate::migration::is_migratable(error.as_ref())
                    || !guard.release_for_retry().await
                {
                    guard.abort(Some(error.as_ref())).await;
                }
                return Err(error);
            }
        };

        if let Err(error) = self
            .accept_dispatch(
                &mut guard,
                affinity,
                route_target(worker),
                &response_stream.context(),
            )
            .await
        {
            record_route_error(&route_span, error.as_ref());
            return Err(error);
        }
        Ok(wrap_route_span(
            into_monitored_response(response_stream, guard),
            route_span,
        ))
    }

    fn warn_if_output_replay_annotation_ignored(
        &self,
        request: &SingleIn<PreprocessedRequest>,
        selection: &WorkerSelection,
    ) {
        let Some(replay_key) = request.get_annotation_value(OUTPUT_REPLAY_ID_ANNOTATION_KEY) else {
            return;
        };
        let consumes_replay = self
            .kv_router()
            .workers_with_configs
            .borrow()
            .get(&selection.worker.worker_id)
            .and_then(|config| {
                config
                    .get_engine_specific::<bool>(OUTPUT_REPLAY_CONSUMER_RUNTIME_KEY)
                    .ok()
                    .flatten()
            })
            .unwrap_or(false);
        if consumes_replay {
            return;
        }

        tracing::warn!(
            replay_key,
            worker_id = selection.worker.worker_id,
            dp_rank = selection.worker.dp_rank,
            "request has output token replay annotation but selected worker has not declared replay-token consumption"
        );
    }

    /// The prefill leg: book a prefill worker, let `prepare` rewrite the request
    /// for it, then send. A failed `prepare` gives the booking back.
    pub(super) async fn select_and_dispatch_kv_prefill<M, F>(
        &self,
        mut request: SingleIn<PreprocessedRequest>,
        prepare: F,
    ) -> Result<PrefillDispatch<M>, Error>
    where
        F: FnOnce(&mut PreprocessedRequest, AffinityTarget) -> Result<M, Error>,
    {
        let plan = self
            .plan_kv_route(
                &request,
                RequestPhase::Prefill,
                None,
                CleanupBudget::default(),
            )
            .await?;
        let metadata = match prepare(&mut request, route_target(plan.worker())) {
            Ok(metadata) => metadata,
            Err(error) => {
                plan.abort(Some(&error)).await;
                return Err(error);
            }
        };
        let booking = plan.attempt_release();
        let stream = self.dispatch_kv_plan(request, plan).await?;
        Ok(PrefillDispatch {
            metadata,
            stream,
            booking,
        })
    }

    /// A decode leg that carries staged KV, when its prefill worker's required KV-transfer domain
    /// has no available decode worker, fails as `WorkerUnavailable` rather than an internal,
    /// overload or retries-exhausted error. Only the domain's `dynamo.topology/` taints are
    /// judged: a leg whose domain has decode workers but none with the request's other required
    /// taints keeps its error. The prefill worker is excluded from a migration retry, which would
    /// otherwise pick it again, and the prefill hop cancels a still-running bootstrap prefill,
    /// whose KV no decode worker will pull.
    pub(super) fn decode_domain_unreachable(
        &self,
        request: &PreprocessedRequest,
        error: Error,
    ) -> Error {
        // Checked first: it is one field, and it returns for every aggregated and unstaged leg.
        if !request.staged_kv_cleanup {
            return error;
        }
        // Only "no worker to choose" outcomes: none matched, or a retry's exclusions left none,
        // which migration reports as unavailable, or as exhausted after an overloaded attempt.
        // Without an exclusion, an unavailable or exhausted error is a policy-filter rejection or
        // a pool overload, whose domain has a decode worker, so it skips the scan below.
        // Cancellation, deadlines and invalid requests keep their own class.
        let no_candidate = error.chain().any(|cause| {
            matches!(
                cause.downcast_ref::<KvSchedulerError>(),
                Some(KvSchedulerError::NoEndpoints)
            )
        }) || (request
            .migration_state
            .as_ref()
            .is_some_and(|state| !state.excluded_worker_ids().is_empty())
            && match_error_chain(
                error.as_ref(),
                &[ErrorType::Unavailable, ErrorType::ResourceExhausted],
                &[
                    ErrorType::Cancelled,
                    ErrorType::DeadlineExceeded,
                    ErrorType::InvalidArgument,
                ],
            ));
        // Classifier failures are other scheduler errors, so they keep their own response.
        if !no_candidate {
            return error;
        }
        let routing = request.routing.as_ref();
        let domain_taints: Vec<&String> = routing
            .and_then(|routing| routing.routing_constraints.as_ref())
            .map(|constraints| {
                constraints
                    .required_taints
                    .iter()
                    .filter(|taint| taint.starts_with(TOPOLOGY_TAINT_PREFIX))
                    .collect()
            })
            .unwrap_or_default();
        if domain_taints.is_empty() {
            return error;
        }
        // Judge the domain itself, ignoring migration exclusions: a retry whose own exclusions
        // empty the candidate set must still be reported here.
        let available = self.inner.client.available_instance_ids();
        let domain_has_decode =
            self.kv_router()
                .workers_with_configs
                .borrow()
                .iter()
                .any(|(worker_id, config)| {
                    available.as_ref().is_none_or(|ids| ids.contains(worker_id))
                        && domain_taints
                            .iter()
                            .all(|taint| config.taints.contains(*taint))
                });
        if domain_has_decode {
            return error;
        }
        let prefill_worker_id = routing.and_then(|routing| routing.prefill_worker_id);
        // Debug, not warn: migration already logs each retry with this error's message.
        tracing::debug!(
            ?prefill_worker_id,
            ?domain_taints,
            %error,
            "No available decode worker in the prefill worker's KV-transfer domain"
        );
        let domain = domain_taints
            .iter()
            .map(|taint| taint.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let prefill = prefill_worker_id.map_or_else(|| "unknown".to_string(), |id| id.to_string());
        let unavailable = DynamoError::builder()
            .error_type(ErrorType::WorkerUnavailable)
            .message(format!(
                "no available decode worker in KV-transfer domain {domain} of prefill worker \
                 {prefill}: {error}"
            ))
            .build();
        if let (Some(state), Some(prefill_worker_id)) =
            (request.migration_state.as_ref(), prefill_worker_id)
        {
            state.record_failure(prefill_worker_id, Some(unavailable.clone()));
        }
        unavailable.into()
    }
}
