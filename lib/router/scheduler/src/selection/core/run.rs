// SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One selection, end to end: the wire adapters, `run_selection`, the
//! lookups that feed the scheduler, and the session binding around it.
//!
//! # Booking lifecycle invariants
//!
//! A booking is `(request_id, worker, attempt_id)` in the partition scheduler.
//! Both booking paths, `run_selection_inner` here and `finalize_reservation`
//! in `core/reservations.rs`, hold it through these invariants; the named
//! tests in `core/tests.rs` pin each one.
//!
//! - A booking is released exactly once, by whichever owner holds it when the
//!   request ends (`dropped_selection_future_frees_its_booking`,
//!   `reservation_index_tracks_bookings_until_freed`).
//! - Release ownership moves in one direction: the scheduler actor books, hands
//!   the armed handle to this run, and the run hands it to the index row for
//!   `Book` (`claim.install`) or to the host for `Lease` (`Selected::booking`)
//!   (`dropped_selection_future_frees_its_booking`,
//!   `lease_admission_installs_no_index_row_and_records_nothing`).
//! - The session hold is taken before the booking is made
//!   (`session_worker_departing_after_the_hold_reinitializes_the_session`) and
//!   the binding is committed while the booking is held. The commit never
//!   waits: `commit_session` is a synchronous fn that re-binds only through
//!   `try_acquire`. A commit that finds another request initializing the
//!   session completes that initialization with its selected target and takes
//!   a bound lease immediately, even if the initializer is later cancelled
//!   (`failover_commit_behind_an_initializing_hold_keeps_a_lease`); a joiner
//!   that finishes first releases its lease normally
//!   (`joined_lease_released_before_the_commit_is_not_counted`). When the
//!   table is full, or the join misses twice, it returns `Ok(None)` and
//!   the request routes unpinned rather than waiting on a request queued
//!   behind this booking. A rejected
//!   commit frees the booking
//!   (`two_phase_replay_rejects_a_worker_the_session_left`).
//! - A `Lease` admission installs no index row and records no routing hashes
//!   in the core; the host owns both
//!   (`lease_admission_installs_no_index_row_and_records_nothing`).
//! - Dropping the run at any await after the booking lands and before the
//!   index row is installed frees the booking and releases the id claim
//!   (`dropped_selection_future_frees_its_booking`,
//!   `dropped_book_selection_during_routing_record_frees_booking_and_claim`).

use super::hint::{BookingHint, booking_hint};
use dynamo_kv_hashing::routing::BlockHashOptions;
use dynamo_kv_indexer::max_reusable_blocks;
use dynamo_session_affinity::{SessionAffinityMode, validate_dispatch_target};

/// `try_acquire` then `join_initializing` attempts before a commit that finds
/// the session initializing routes unpinned (see the module doc).
const JOIN_ATTEMPTS: usize = 2;
const AFFINITY_INVALIDATIONS_BEFORE_YIELD: usize = 32;
use super::*;

pub(super) struct PreparedSelectionInputs {
    pub(super) block_hashes: Vec<LocalBlockHash>,
    pub(super) sequence_hashes: Vec<SequenceHash>,
    pub(super) isl_tokens: usize,
    pub(super) overlap: OverlapSignals,
    pub(super) shared_cache_hits: Option<SharedCacheHits>,
    pub(super) kv_transfer_candidates: Option<KvTransferCandidates>,
}

impl SelectionCore {
    pub async fn select(&self, req: SelectRequest) -> Result<SelectResponse, SelectionError> {
        self.select_with_policy_class(req, None).await
    }

    pub async fn select_with_policy_class(
        &self,
        mut req: SelectRequest,
        policy_class: Option<String>,
    ) -> Result<SelectResponse, SelectionError> {
        let session_context = req.take_session_context();
        let is_steerable = req.affinity_target.is_none() && req.pinned_worker.is_none();
        let session = session_binding(session_context.as_ref(), is_steerable, false);
        let admission = if req.advisory {
            SelectionAdmission::Advisory {
                request_id: req.selection_id.clone(),
            }
        } else {
            SelectionAdmission::Query {
                request_id: req.selection_id.clone(),
            }
        };
        let (selected, endpoint) = self
            .select_or_reject(SelectionOperation {
                key: RoutingPartitionId::new(req.model_name, req.routing_group),
                prompt: req.prompt.view(),
                router_config_override: req.router_config_override,
                expected_output_tokens: req.expected_output_tokens,
                priority_jump: req.priority_jump.unwrap_or_default(),
                strict_priority: req.strict_priority.unwrap_or(0),
                policy_class,
                session_context,
                session,
                // A wire pin is caller-supplied, not derived from session affinity.
                affinity_target: req.affinity_target.filter(|_| req.pinned_worker.is_none()),
                pinned_worker: req.pinned_worker,
                allowed_worker_ids: req.allowed_worker_ids,
                routing_constraints: req.routing_constraints,
                admission,
                track_active_blocks: true,
                return_routing_hashes: false,
                replay_id: req.selection_id.clone(),
            })
            .await?;
        Ok(self.select_response(selected, endpoint, req.selection_id))
    }

    pub async fn select_and_reserve(
        &self,
        req: SelectAndReserveRequest,
    ) -> Result<SelectResponse, SelectionError> {
        self.select_and_reserve_with_policy_class(req, None).await
    }

    pub async fn select_and_reserve_with_policy_class(
        &self,
        mut req: SelectAndReserveRequest,
        policy_class: Option<String>,
    ) -> Result<SelectResponse, SelectionError> {
        let session_context = req.take_session_context();
        let selection_id = req
            .selection_id
            .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
        let is_steerable = req.affinity_target.is_none() && req.pinned_worker.is_none();
        let session = session_binding(session_context.as_ref(), is_steerable, true);
        let (selected, endpoint) = self
            .select_or_reject(SelectionOperation {
                key: RoutingPartitionId::new(req.model_name, req.routing_group),
                prompt: req.prompt.view(),
                router_config_override: req.router_config_override,
                expected_output_tokens: req.expected_output_tokens,
                priority_jump: req.priority_jump.unwrap_or_default(),
                strict_priority: req.strict_priority.unwrap_or(0),
                policy_class,
                session_context,
                session,
                // A wire pin is caller-supplied, not derived from session affinity.
                affinity_target: req.affinity_target.filter(|_| req.pinned_worker.is_none()),
                pinned_worker: req.pinned_worker,
                allowed_worker_ids: req.allowed_worker_ids,
                routing_constraints: req.routing_constraints,
                admission: SelectionAdmission::Book {
                    selection_id: selection_id.clone(),
                },
                track_active_blocks: true,
                return_routing_hashes: false,
                replay_id: None,
            })
            .await?;
        Ok(self.select_response(selected, endpoint, Some(selection_id)))
    }

    /// The wire shape of a selection; a queue rejection keeps its structured body.
    async fn select_or_reject(
        &self,
        operation: SelectionOperation<'_>,
    ) -> Result<(Selected, String), SelectionError> {
        let mut selected = match self.run_selection(operation).await.result? {
            SelectionOutcome::Selected(selected) => selected,
            SelectionOutcome::QueueRejected { rejection } => {
                return Err(SelectionError::Scheduler(KvSchedulerError::QueueRejected(
                    rejection,
                )));
            }
        };
        // Only `Lease` omits the endpoint; wire paths run Query, Advisory, or Book.
        // See `Selected::endpoint`.
        let endpoint = selected.endpoint.take().ok_or_else(|| {
            SelectionError::Internal(format!(
                "selected worker {} carries no endpoint; only Lease selections omit it",
                selected.response.best_worker.worker_id
            ))
        })?;
        Ok((selected, endpoint))
    }

    fn select_response(
        &self,
        selected: Selected,
        endpoint: String,
        selection_id: Option<String>,
    ) -> SelectResponse {
        let Selected {
            key,
            response,
            advisory_load,
            total_kv_blocks,
            endpoint: _,
            block_size,
            isl_tokens,
            sequence_hashes,
            track_prefill_tokens,
            effective_prefill_tokens,
            kv_hint,
            routing_hashes: _,
            shared_cache_hits: _,
            booking: _,
            backend_priority: _,
            policy_class: _,
        } = selected;
        let booked = sequence_hashes.is_some();
        let potential_decode_blocks = response.potential_decode_blocks as u64;
        let decode_busy = self
            .config
            .conditional_disagg
            .decode_busy_threshold
            .zip(total_kv_blocks)
            .map(|(threshold, total_kv_blocks)| {
                potential_decode_blocks as f64 > threshold * total_kv_blocks as f64
            });
        let worker_load = advisory_load.map(|load| SelectionWorkerLoad {
            active_prefill_tokens: load.active_prefill_tokens,
            prefill_token_capacity: load.prefill_token_capacity,
            total_kv_blocks,
            prefill_busy: self
                .config
                .conditional_disagg
                .prefill_busy_threshold
                .map(|threshold| load.prefill_load_exceeds(threshold)),
        });
        SelectResponse {
            selection_id,
            sequence_hashes: sequence_hashes
                .map(|hashes| hashes.into_iter().map(|hash| hash as i64).collect()),
            isl_tokens: booked.then_some(isl_tokens),
            track_prefill_tokens: booked.then_some(track_prefill_tokens),
            model_name: key.model_name,
            routing_group: key.routing_group,
            worker_id: response.best_worker.worker_id,
            dp_rank: response.best_worker.dp_rank,
            endpoint,
            block_size,
            overlap: MooncakeOverlapSummary::from_selected_worker_tiers(
                &response.selected_worker_tiers,
                block_size,
            ),
            effective_prefill_tokens,
            potential_decode_blocks,
            decode_busy,
            worker_load,
            kv_hint,
        }
    }

    /// Run one selection: resolve the session, look the prompt up, schedule,
    /// and (for `Book`) install the reservation. Every host's selection goes
    /// through here.
    pub async fn run_selection(&self, operation: SelectionOperation<'_>) -> SelectionRun {
        self.run_selection_with_cache_credit(operation, true).await
    }

    /// Run selection with the embedding host's request-wide cache-credit policy.
    pub async fn run_selection_with_cache_credit(
        &self,
        operation: SelectionOperation<'_>,
        allow_cache_credit: bool,
    ) -> SelectionRun {
        self.run_selection_with_refresh(operation, allow_cache_credit, None)
            .await
    }

    /// Select with an optional host-owned eligibility refresh for this request.
    pub async fn run_selection_with_refresh(
        &self,
        operation: SelectionOperation<'_>,
        allow_cache_credit: bool,
        eligibility_refresh: Option<crate::types::RequestEligibilityRefresh>,
    ) -> SelectionRun {
        let mut lookup = None;
        let result = match self.ensure_running() {
            Err(error) => Err(error),
            Ok(()) => tokio::select! {
                biased;
                _ = self.cancel_token.cancelled() => {
                    Err(SelectionError::Scheduler(KvSchedulerError::SubscriberShutdown))
                }
                result = self.run_selection_inner(operation, &mut lookup, allow_cache_credit, eligibility_refresh) => result,
            },
        };
        SelectionRun { result, lookup }
    }

    async fn run_selection_inner(
        &self,
        operation: SelectionOperation<'_>,
        lookup: &mut Option<LookupTimings>,
        allow_cache_credit: bool,
        eligibility_refresh: Option<crate::types::RequestEligibilityRefresh>,
    ) -> Result<SelectionOutcome, SelectionError> {
        let SelectionOperation {
            key,
            prompt,
            router_config_override,
            expected_output_tokens,
            priority_jump,
            strict_priority,
            policy_class,
            session_context,
            session,
            affinity_target,
            pinned_worker,
            allowed_worker_ids,
            routing_constraints,
            admission,
            track_active_blocks,
            return_routing_hashes,
            replay_id,
        } = operation;
        let entry = self.ready_entry(&key)?;
        let book = admission.is_booking();
        let claim = match &admission {
            SelectionAdmission::Book { selection_id } => {
                Some(self.claim_reservation(selection_id, &key)?)
            }
            _ => None,
        };

        // Session stickiness: a bound session steers selection (exclusive for
        // the default selector); a new session is bound to the worker booked.
        let table = entry.affinity.get();
        let mut affinity_hold = None;
        let managed_session = match (&session, table) {
            (SessionBinding::Managed { .. }, _) if claim.is_none() => {
                return Err(SelectionError::Internal(
                    "a managed session binding requires Book admission".to_string(),
                ));
            }
            (SessionBinding::Managed { session_id }, Some(table)) => Some((table, session_id)),
            _ => None,
        };
        let affinity_target = match (&session, table) {
            (SessionBinding::Managed { session_id }, Some(table)) => {
                affinity_hold = self.hold_session(table, session_id, &key).await?;
                affinity_hold.as_ref().and_then(Hold::target)
            }
            (SessionBinding::Query { session_id }, Some(table)) => table
                .query_target(session_id, None)
                .map_err(affinity_error)?,
            _ => affinity_target,
        };
        // Copy sources need a worker in this partition that consumes router
        // hints and an indexer that can retain the matched chain (local,
        // event-driven, no approximate writes). Bookings use them for the
        // booked worker's copy source; when the policy scores copy offers,
        // every selection retains them so previews score like bookings.
        let responsibilities = &entry.responsibilities;
        let hint_capable_workers = allow_cache_credit
            && (responsibilities.commit_kv_copy
                || (book && responsibilities.compute_booked_copy_source))
            && entry.hint_capable_workers.load(Ordering::Relaxed);
        let retain_kv_transfer_chain =
            hint_capable_workers && entry.indexer.supports_kv_transfer_chain_retention();
        if hint_capable_workers && !retain_kv_transfer_chain {
            entry.copy_sources_warning.call_once(|| {
                tracing::warn!(
                    partition = %key,
                    "KV copy sources need a local, event-driven KV index with no approximate side index; this partition's workers advertise router_hint, but the router computes no copy sources for them"
                );
            });
        }
        // Hint policies may read the session at booking, now or when a reservation replays this
        // selection.
        let hint_session_context = (!responsibilities.run_hint_policies.is_empty()
            && (book || replay_id.is_some())
            && entry.hint_capable_workers.load(Ordering::Relaxed))
        .then(|| session_context.clone())
        .flatten();
        let PreparedSelectionInputs {
            block_hashes,
            sequence_hashes,
            isl_tokens,
            overlap,
            shared_cache_hits,
            kv_transfer_candidates,
        } = self
            .prepare_selection_inputs(
                &entry,
                &prompt,
                track_active_blocks
                    .then(|| self.config.assume_kv_reuse(router_config_override.as_ref())),
                allow_cache_credit,
                true,
                retain_kv_transfer_chain,
                lookup,
            )
            .await?;
        if tracing::enabled!(tracing::Level::DEBUG) {
            let local_hashes: Vec<u64> = block_hashes.iter().map(|hash| hash.0).collect();
            tracing::debug!(
                request_id = admission.request_id().unwrap_or_default(),
                isl_tokens,
                block_size = entry.block_size,
                num_blocks = local_hashes.len(),
                ?local_hashes,
                "[ROUTING_INPUT] request local hashes"
            );
        }
        let host_shared_cache_hits = shared_cache_hits.clone();
        // The queue lease frees a booking whose response is never consumed
        // (the caller dropped this future after the actor booked).
        let mode = match &admission {
            SelectionAdmission::Book { selection_id }
            | SelectionAdmission::Lease {
                request_id: selection_id,
            } => ScheduleMode::TrackedWithLifecycle {
                request_id: selection_id.clone(),
            },
            SelectionAdmission::Query { request_id }
            | SelectionAdmission::Advisory { request_id } => ScheduleMode::QueryOnly {
                request_id: request_id.clone(),
            },
            SelectionAdmission::Preview { request_id } => ScheduleMode::Preview {
                request_id: request_id.clone(),
            },
        };
        let track_prefill_tokens = router_config_override
            .as_ref()
            .and_then(|cfg| cfg.track_prefill_tokens)
            .unwrap_or(self.config.track_prefill_tokens);
        // An unbooked selection with an id caches the booking inputs so a
        // follow-up `create_reservation` can replay them by that id.
        let cached_inputs = replay_id.filter(|_| !book).map(|id| {
            (
                id,
                sequence_hashes.clone(),
                track_prefill_tokens,
                match &session {
                    SessionBinding::Query { session_id } => Some(session_id.clone()),
                    _ => None,
                },
                hint_session_context.clone(),
            )
        });
        // Bookings (now, or later via the pending-selection cache) are recorded
        // into an approximate indexer; keep the public hashes for that.
        let routing_hashes = (entry.indexer.records_routing_decisions()
            && (claim.is_some() || cached_inputs.is_some()))
        .then(|| block_hashes.clone());
        // Only `Book` callers read the hashes back (the reservation response);
        // the frontend's `Lease` path discards them.
        let booked_sequence_hashes =
            matches!(admission, SelectionAdmission::Book { .. }).then(|| sequence_hashes.clone());
        let returned_routing_hashes = return_routing_hashes.then(|| block_hashes.clone());
        let partial_tail_request = if allow_cache_credit && entry.indexer.indexes_partial_tails() {
            prompt
                .routing_tokens_and_mm_infos()
                .and_then(|(tokens, infos)| {
                    infos
                        .is_none_or(|infos| infos.iter().all(Option::is_none))
                        .then(|| {
                            Arc::new(crate::PartialTailRequest {
                                tokens: tokens.into(),
                                lora_name: prompt.lora_name.map(str::to_owned),
                                cache_namespace: prompt.cache_namespace.map(str::to_owned),
                                lookahead_tokens: prompt
                                    .lookahead_tokens
                                    .unwrap_or(entry.lookahead_tokens),
                            })
                        })
                })
        } else {
            None
        };
        let schedule_request = ScheduleRequest {
            partial_tail_request,
            mode,
            token_seq: track_active_blocks.then_some(sequence_hashes),
            // Queued overlap refresh must not restore credit for an uncached request.
            block_hashes: allow_cache_credit.then_some(block_hashes),
            isl_tokens,
            overlap,
            kv_transfer_candidates,
            retain_kv_transfer_chain,
            router_config_override,
            priority_jump,
            strict_priority,
            policy_class,
            session_context,
            expected_output_tokens,
            affinity_target,
            pinned_worker,
            allowed_worker_ids,
            routing_constraints,
            shared_cache_hits,
        };
        // `booking` guards the booking until it is installed below: any early
        // return or drop before then frees it.
        let scheduled = if matches!(
            admission,
            SelectionAdmission::Advisory { .. } | SelectionAdmission::Preview { .. }
        ) {
            entry
                .scheduler
                .select_without_admission_with_refresh(schedule_request, eligibility_refresh)
                .instrument(tracing::info_span!("kv_router.select_without_admission"))
                .await
                .map(|advisory| {
                    (
                        advisory.response,
                        Some(advisory.selected_worker_load),
                        None,
                        None,
                        None,
                    )
                })
        } else {
            entry
                .scheduler
                .schedule_request_with_booking_and_refresh(
                    schedule_request,
                    tokio::time::Instant::now(),
                    eligibility_refresh,
                )
                .instrument(tracing::info_span!("kv_router.schedule"))
                .await
                .map(|(admitted, booking)| {
                    (
                        admitted.response,
                        None,
                        booking,
                        admitted.backend_priority,
                        admitted.policy_class,
                    )
                })
        };
        let (response, advisory_load, booking, backend_priority, policy_class) = match scheduled {
            Ok(scheduled) => scheduled,
            Err(KvSchedulerError::QueueRejected(rejection)) => {
                return Ok(SelectionOutcome::QueueRejected { rejection });
            }
            Err(error) => return Err(error.into()),
        };
        let (endpoint, total_kv_blocks) = if matches!(admission, SelectionAdmission::Lease { .. }) {
            // The embedding host dispatches by worker id and discards wire metadata.
            (None, None)
        } else {
            let endpoint = self
                .catalog
                .schedulable_endpoint(response.best_worker.worker_id, &key)
                .ok_or_else(|| {
                    SelectionError::Internal(format!(
                        "selected worker {} is no longer schedulable",
                        response.best_worker.worker_id
                    ))
                })?;
            let total_kv_blocks = advisory_load
                .and_then(|load| load.total_kv_blocks.map(|blocks| blocks as u64))
                .or_else(|| {
                    self.catalog
                        .total_kv_blocks(response.best_worker.worker_id, &key)
                });
            (Some(endpoint), total_kv_blocks)
        };
        let effective_prefill = effective_prefill_tokens(isl_tokens, response.cached_tokens);
        // Hints are composed for bookings only, never for previews. A committed copy that goes
        // unsent fails here, while the booking is still armed, so it is freed.
        let kv_hint = if book {
            booking_hint(
                &entry,
                BookingHint {
                    request_id: admission.request_id().unwrap_or_default(),
                    worker: response.best_worker,
                    isl_tokens,
                    session_context: hint_session_context.as_ref(),
                    kv_copy_source: response.kv_copy_source,
                    kv_transfer_candidates: response.kv_transfer_candidates.as_ref(),
                },
            )?
        } else {
            None
        };

        // The routing hashes go to exactly one of: the reservation recorded
        // now, or the replay cache a later reservation records from.
        let mut routing_hashes = routing_hashes;
        let booking = if let Some(claim) = claim {
            let Some(booking) = booking else {
                return Err(SelectionError::Internal(
                    "booked selection has no booking handle".to_string(),
                ));
            };
            // A rejected affinity commit returns while the handle is still armed,
            // so the booking is freed and nothing below is recorded.
            let affinity_lease = match (affinity_hold, managed_session) {
                (Some(hold), Some((table, session_id))) => {
                    self.commit_session(table, hold, session_id, response.best_worker, &key)?
                }
                _ => None,
            };
            if let Some(hashes) = routing_hashes.take() {
                self.record_routing_decision(&entry, response.best_worker, hashes)
                    .await;
            }
            claim.install(booking, affinity_lease)?;
            None
        } else {
            booking
        };

        if let Some((
            cache_id,
            sequence_hashes,
            track_prefill_tokens,
            session_id,
            session_context,
        )) = cached_inputs
        {
            self.selection_cache.insert(
                cache_id,
                PendingSelection {
                    key: key.clone(),
                    worker: response.best_worker,
                    sequence_hashes,
                    isl_tokens,
                    effective_prefill_tokens: effective_prefill,
                    expected_output_tokens,
                    track_prefill_tokens,
                    routing_hashes,
                    session_id,
                    session_context,
                    // The replayed booking must send the copy this selection committed to.
                    kv_copy: entry
                        .responsibilities
                        .commit_kv_copy
                        .then(|| {
                            response
                                .kv_copy_source
                                .zip(response.kv_transfer_candidates.as_ref())
                        })
                        .flatten()
                        .map(|(copy, candidates)| PendingKvCopy::new(copy, candidates)),
                },
                Instant::now(),
            );
        }
        Ok(SelectionOutcome::Selected(Selected {
            key,
            response,
            advisory_load,
            total_kv_blocks,
            endpoint,
            block_size: entry.block_size,
            isl_tokens,
            sequence_hashes: booked_sequence_hashes,
            track_prefill_tokens,
            effective_prefill_tokens: effective_prefill,
            kv_hint,
            routing_hashes: returned_routing_hashes,
            shared_cache_hits: host_shared_cache_hits,
            booking,
            backend_priority,
            policy_class,
        }))
    }

    /// Hold `session_id` for a booking, re-initializing a binding whose target
    /// this partition can no longer schedule. `None` when the table is full: a
    /// router-side limit, not a client fault, so the request routes unpinned.
    pub(super) async fn hold_session(
        &self,
        table: &SessionAffinity,
        session_id: &str,
        key: &RoutingPartitionId,
    ) -> Result<Option<Hold>, SelectionError> {
        let mut invalidations = 0;
        loop {
            match table.acquire(session_id, None).await {
                Ok(Hold::Bound { target, mut lease })
                    if !self.catalog.is_schedulable(target, key) =>
                {
                    tracing::debug!(
                        session_id,
                        worker_id = target.worker_id,
                        "Session affinity target is not schedulable; re-initializing"
                    );
                    lease.invalidate();
                    drop(lease);
                    #[cfg(test)]
                    if let Some(hook) = &self.after_affinity_invalidation {
                        hook();
                    }
                    invalidations += 1;
                    if invalidations == AFFINITY_INVALIDATIONS_BEFORE_YIELD {
                        // Replica updates can keep acquire immediately ready.
                        tokio::task::yield_now().await;
                        invalidations = 0;
                    }
                }
                Ok(hold) => return Ok(Some(hold)),
                Err(AffinityError::ResourceExhausted(_)) => {
                    tracing::debug!(
                        session_id,
                        "Affinity table full; routing without session affinity"
                    );
                    return Ok(None);
                }
                Err(error) => return Err(affinity_error(error)),
            }
        }
    }

    /// Bind the held session to `dispatched`. A `Hard` rejection whose bound
    /// worker or rank departed after [`Self::hold_session`] checked it is not a client
    /// fault: the session is re-initialized on the dispatched worker instead.
    pub(super) fn commit_session(
        &self,
        table: &SessionAffinity,
        hold: Hold,
        session_id: &str,
        dispatched: WorkerWithDpRank,
        key: &RoutingPartitionId,
    ) -> Result<Option<AffinityLease>, SelectionError> {
        let bound = hold.target();
        let dispatched = WorkerAffinityTarget::new(dispatched.worker_id, Some(dispatched.dp_rank));
        match table.commit(hold, dispatched) {
            Ok(lease) => Ok(Some(lease)),
            Err(error) => {
                let departed =
                    bound.is_some_and(|target| !self.catalog.is_schedulable(target, key));
                if !departed {
                    return Err(affinity_error(error));
                }
                // `commit` invalidated the stale binding. Another request may
                // already be initializing the replacement: join it rather
                // than wait, binding it to this successful booking's target.
                // The join misses only if that initialization
                // resolved between the two calls; one retry covers that, and
                // a booking never waits on a request queued behind it.
                for _ in 0..JOIN_ATTEMPTS {
                    match table.try_acquire(session_id, None) {
                        Ok(AcquireStep::Held(hold)) => {
                            if table.mode() == SessionAffinityMode::Hard
                                && let Some(target) = hold.target()
                            {
                                // A competing failover already bound a valid
                                // target; reject a mismatch without erasing it.
                                validate_dispatch_target(session_id, target, dispatched)
                                    .map_err(affinity_error)?;
                            }
                            return table
                                .commit(hold, dispatched)
                                .map(Some)
                                .map_err(affinity_error);
                        }
                        Ok(AcquireStep::Wait(_)) => {
                            if let Some(lease) = table.join_initializing(session_id, dispatched) {
                                return Ok(Some(lease));
                            }
                        }
                        Err(AffinityError::ResourceExhausted(_)) => return Ok(None),
                        Err(error) => return Err(affinity_error(error)),
                    }
                }
                Ok(None)
            }
        }
    }

    /// Record a booked routing decision into the partition's approximate
    /// indexer (side or primary). The booking already landed, so a failure
    /// here only costs predicted cache credit; it is logged, not returned.
    pub(super) async fn record_routing_decision(
        &self,
        entry: &SelectionEntry,
        worker: WorkerWithDpRank,
        block_hashes: Vec<LocalBlockHash>,
    ) {
        if block_hashes.is_empty() {
            return;
        }
        if let Err(error) = entry
            .indexer
            .record_routing_decision_hashes(
                worker,
                RoutingDecisionHashes::from_local_hashes(block_hashes),
            )
            .await
        {
            tracing::warn!(
                %error,
                key = %entry.key,
                worker_id = worker.worker_id,
                dp_rank = worker.dp_rank,
                "Failed to record routing decision into approximate indexer"
            );
        }
    }

    /// Normalize the prompt and gather cache signals. The indexer lookup and
    /// the optional shared-cache lookup run concurrently; the shared cache is
    /// consulted only when `query_shared_cache` is set, a shared cache is
    /// attached, and the prompt carries raw `token_ids`.
    /// `tracking_assume_kv_reuse` is `None` when the caller does not track
    /// active blocks.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn prepare_selection_inputs(
        &self,
        entry: &SelectionEntry,
        prompt: &PromptView<'_>,
        tracking_assume_kv_reuse: Option<bool>,
        allow_cache_credit: bool,
        query_shared_cache: bool,
        retain_kv_transfer_chain: bool,
        lookup: &mut Option<LookupTimings>,
    ) -> Result<PreparedSelectionInputs, SelectionError> {
        let normalized = prompt.normalize_for_selection(
            entry.block_size,
            entry.lookahead_tokens,
            tracking_assume_kv_reuse.map(|assume_kv_reuse| TrackingHashInput {
                context: &self.tracking_hash,
                scope: tracking_scope(entry),
                assume_kv_reuse,
            }),
        )?;
        let indexer_lookup = async {
            let started = Instant::now();
            let tiered = if !allow_cache_credit || normalized.block_hashes.is_empty() {
                Ok(TieredMatchDetails::default())
            } else {
                entry
                    .indexer
                    .find_tiered_matches_ref_with_limit(
                        &normalized.block_hashes,
                        LowerTierQueryOptions {
                            retain_kv_transfer_chain,
                        },
                        Some(max_reusable_blocks(normalized.isl_tokens, entry.block_size)),
                    )
                    .instrument(tracing::info_span!("kv_router.find_matches"))
                    .await
                    .map_err(SelectionError::Indexer)
            };
            (tiered, started.elapsed())
        };
        // Shared-cache lookups hash tokens alone, but an adapter's KV differs from
        // the base model's, and SGLang keys adapter pages apart from base pages.
        let shared_cache = (allow_cache_credit && query_shared_cache)
            .then_some(self.host.cache.shared.as_deref())
            .flatten()
            .filter(|_| prompt.lora_name.is_none_or(str::is_empty))
            .zip(prompt.token_ids);
        // `(hits, duration, failed)`; all `None`/`false` without a shared cache.
        let shared_cache_lookup = async {
            let Some((shared_cache, tokens)) = shared_cache else {
                return (None, None, false);
            };
            let started = Instant::now();
            let result = shared_cache
                .check_blocks(tokens, entry.block_size, prompt.cache_namespace)
                .instrument(tracing::info_span!("kv_router.shared_cache_check"))
                .await;
            let elapsed = started.elapsed();
            match result {
                Ok(hits) => (Some(hits), Some(elapsed), false),
                Err(error) => {
                    tracing::warn!(%error, "Shared cache query failed, ignoring");
                    (None, Some(elapsed), true)
                }
            }
        };
        let lookups_started = Instant::now();
        let ((tiered, indexer), (shared_cache_hits, shared_cache, shared_cache_error)) =
            tokio::join!(indexer_lookup, shared_cache_lookup);
        let timings = LookupTimings {
            block_hashing: normalized.block_hashing,
            seq_hashing: normalized.seq_hashing,
            lookups: lookups_started.elapsed(),
            indexer,
            shared_cache,
            shared_cache_error,
        };
        // Recorded before `?` so a shared-cache failure is still accounted
        // when the index lookup fails.
        *lookup = Some(timings);
        let mut tiered = tiered?;
        // A multimodal prompt gets no tail credit: its block metadata is per
        // full block, so its unit hashes cannot be reproduced.
        if allow_cache_credit
            && entry.indexer.indexes_partial_tails()
            && let Some((tokens, block_mm_infos)) = prompt.routing_tokens_and_mm_infos()
            && block_mm_infos.is_none_or(|infos| infos.iter().all(Option::is_none))
        {
            entry.indexer.credit_partial_tails(
                &mut tiered,
                tokens,
                entry.block_size,
                BlockHashOptions {
                    block_mm_infos: None,
                    lora_name: prompt.lora_name,
                    cache_namespace: prompt.cache_namespace,
                    lookahead_tokens: Some(
                        prompt.lookahead_tokens.unwrap_or(entry.lookahead_tokens),
                    ),
                },
            );
        }
        let overlap = OverlapAnalysis::new(
            &CacheHitWeights::from(&self.config.selection),
            entry.block_size,
            &tiered,
        )
        .signals();
        let kv_transfer_candidates = retain_kv_transfer_chain
            .then(|| tiered.into_kv_transfer_candidates())
            .flatten();
        Ok(PreparedSelectionInputs {
            block_hashes: normalized.block_hashes,
            sequence_hashes: normalized.sequence_hashes,
            isl_tokens: normalized.isl_tokens,
            overlap,
            shared_cache_hits,
            kv_transfer_candidates,
        })
    }
}

/// The core's use of the session table for a request: a session is steered
/// only when the caller did not pin or target a worker explicitly.
fn session_binding(
    context: Option<&SessionContext>,
    is_steerable: bool,
    is_booking: bool,
) -> SessionBinding {
    match context.filter(|_| is_steerable) {
        Some(context) if is_booking => SessionBinding::Managed {
            session_id: context.session_id().to_string(),
        },
        Some(context) => SessionBinding::Query {
            session_id: context.session_id().to_string(),
        },
        None => SessionBinding::None,
    }
}
