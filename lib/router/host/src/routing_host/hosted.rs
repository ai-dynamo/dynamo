// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_worker_selection::host::HostedSelectionRequest;

use crate::plugins::worker_device;

/// The request metadata a hosted picker reads. The routing host tracks no KV block size, so
/// [`request_blocks`](dynamo_kv_router::plugins::worker_selection::WorkerSelectionRequest::request_blocks) reads 0.
pub(crate) fn hosted_request(request: &PreprocessedRequest) -> HostedSelectionRequest {
    HostedSelectionRequest::new(request.token_ids.len())
}

use super::*;

/// [`hosted_request`] for a route request. Without the frontend's request, the
/// prompt length is the routing token count.
fn hosted_route_request(request: &dyn RouteRequest) -> HostedSelectionRequest {
    match request.preprocessed() {
        Some(request) => hosted_request(request),
        None => HostedSelectionRequest::new(request.routing_tokens().0.len()),
    }
}

impl RoutingHost {
    pub(super) fn select_hosted_worker(
        &self,
        request: &dyn RouteRequest,
        target_constraint: Option<AffinityTarget>,
        affinity_target: Option<AffinityTarget>,
    ) -> Result<HostedSelection, Error> {
        let preferred_worker = || match affinity_target {
            Some(target) => self.inner.with_selectable_worker_ids(|ids| {
                ids.binary_search(&target.worker_id)
                    .is_ok()
                    .then_some(target.worker_id)
            }),
            None => Ok(None),
        };
        match &self.policy {
            RoutingPolicy::Kv(_) => unreachable!("hosted selection called for KV routing"),
            RoutingPolicy::Direct => {
                let target = target_constraint.ok_or_else(|| {
                    invalid_argument("Direct routing requires an exact affinity or request target")
                })?;
                Ok(HostedSelection {
                    initial_worker: target.worker_id,
                    target_constraint: Some(target),
                    occupancy_reservation: None,
                    candidate_count: 1,
                    selected_occupancy: None,
                })
            }
            RoutingPolicy::Hosted(picker) => {
                let preferred_worker = preferred_worker()?;
                if picker.inputs().contains(WorkerInputs::ACTIVE_REQUESTS) {
                    let occupancy = self
                        .hosted_occupancy
                        .as_ref()
                        .expect("ACTIVE_REQUESTS policy must have hosted occupancy state");
                    let selection = occupancy.select_and_reserve(
                        &self.inner,
                        picker,
                        request.preprocessed(),
                        &hosted_route_request(request),
                        target_constraint
                            .map(|target| target.worker_id)
                            .or(preferred_worker),
                    )?;
                    Ok(HostedSelection {
                        initial_worker: selection.worker_id,
                        target_constraint,
                        occupancy_reservation: selection.reservation,
                        candidate_count: selection.candidate_count,
                        selected_occupancy: Some(selection.occupancy),
                    })
                } else {
                    let worker_id = match target_constraint {
                        Some(target) => {
                            self.inner.ensure_routable(target.worker_id)?;
                            target.worker_id
                        }
                        None => self.inner.with_selectable_worker_ids(|ids| {
                            if let Some(worker_id) = preferred_worker {
                                Ok(worker_id)
                            } else {
                                let device_type = self.inner.device_type_lookup();
                                let devices = |worker_id| device_type(worker_id).map(worker_device);
                                picker
                                    .select_with_devices(
                                        ids,
                                        None,
                                        &devices,
                                        &hosted_route_request(request),
                                    )
                                    .map_err(KvSchedulerError::from)
                            }
                        })??,
                    };
                    Ok(HostedSelection {
                        initial_worker: worker_id,
                        target_constraint,
                        occupancy_reservation: None,
                        candidate_count: 0,
                        selected_occupancy: None,
                    })
                }
            }
        }
    }

    /// Select a built-in route without sending it: check the request's worker
    /// targets, run the candidate policy, acquire the session-affinity hold,
    /// and pick the worker (advancing a round-robin cursor or reserving
    /// occupancy). The request counts as started only at dispatch, where the
    /// request guard begins.
    pub(super) async fn plan_builtin_route(
        &self,
        request: &dyn RouteRequest,
        phase: RequestPhase,
    ) -> Result<RoutePlan, Error> {
        let route_guard = StageGuard::new(STAGE_ROUTE, phase.as_str());
        let routing = request.routing_hints();
        let explicit = explicit_routing_target(routing, phase)?;
        let has_affinity_session =
            self.affinity.is_some() && request.session_affinity_id()?.is_some();
        let is_direct = matches!(&self.policy, RoutingPolicy::Direct);
        if is_direct && explicit.is_none() && !has_affinity_session {
            return Err(invalid_argument(format!(
                "worker ID required for {phase} request in Direct routing mode"
            )));
        }
        let is_query_only = request.is_query_only();
        // Declared before worker selection because the session-affinity wait is
        // the first stage that can spend it.
        let budget = CleanupBudget::default();
        // The candidate policy (LoRA routing) reads the frontend's request; see
        // `policy_request` for a host that plans without one.
        let (candidate_target, candidate_fallback, attempt_lease) =
            match crate::lora_routing::policy_request(request)? {
                Some(preprocessed) => {
                    check_candidate_policy(preprocessed, self.lora.is_some())?;
                    let candidate = self
                        .lora
                        .as_ref()
                        .map(|policy| {
                            policy.select(
                                preprocessed,
                                explicit.map(|pin| pin.worker_id),
                                &|| self.inner.client.instance_ids_avail(),
                                &|| self.inner.client.instance_ids_free(),
                            )
                        })
                        .transpose()?
                        .flatten();
                    if let (Some(selection), Some(policy)) =
                        (candidate.as_ref(), self.lora.as_ref())
                    {
                        policy.check_selected(
                            preprocessed,
                            selection.worker,
                            explicit.map(|pin| pin.worker_id),
                            &|| self.inner.client.instance_ids_avail(),
                        )?;
                    }
                    match candidate {
                        Some(selection) => (
                            Some(selection.worker),
                            Some(selection.fallback),
                            selection.lease,
                        ),
                        None => (None, None, None),
                    }
                }
                None => (None, None, None),
            };
        let (selection, affinity) = if let Some(target) = candidate_target {
            (
                HostedSelection {
                    initial_worker: target,
                    target_constraint: explicit.filter(|pin| pin.worker_id == target),
                    occupancy_reservation: None,
                    candidate_count: 0,
                    selected_occupancy: None,
                },
                None,
            )
        } else {
            self.validate_explicit_worker(routing, phase)?;
            self.select_with_session_affinity(request, phase, is_query_only, &budget, |target| {
                let pinned_target = explicit.or(match self.session_affinity_mode {
                    SessionAffinityMode::Hard => target,
                    SessionAffinityMode::Soft if is_direct => target,
                    SessionAffinityMode::Soft => None,
                });
                let affinity_target = match (explicit, self.session_affinity_mode) {
                    (None, SessionAffinityMode::Soft) => target,
                    _ => None,
                };
                ready(self.select_hosted_worker(request, pinned_target, affinity_target))
            })
            .await?
        };
        let soft_affinity_target = if self.session_affinity_mode == SessionAffinityMode::Soft {
            affinity.as_ref().and_then(Hold::target).map(from_table)
        } else {
            None
        };
        let HostedSelection {
            initial_worker,
            target_constraint,
            occupancy_reservation,
            candidate_count,
            selected_occupancy,
        } = selection;
        drop(route_guard);
        Ok(RoutePlan {
            phase,
            booking: PlanBooking::Hosted(HostedBooking {
                direct: is_direct && !has_affinity_session,
                explicit,
                initial_worker,
                target_constraint,
                occupancy_reservation,
                candidate_count,
                selected_occupancy,
                candidate_fallback,
                attempt_lease,
                soft_affinity_target,
                uses_occupancy: self
                    .required_worker_inputs()
                    .contains(WorkerInputs::ACTIVE_REQUESTS),
            }),
            affinity,
            budget,
        })
    }

    /// Send a built-in route. The send can move to another instance when the
    /// selected one is gone, so `prepare` (and the candidate policy's check)
    /// runs here, with the worker the request is actually sent to.
    pub(super) async fn dispatch_builtin_plan<M, F>(
        &self,
        mut request: SingleIn<PreprocessedRequest>,
        plan: RoutePlan,
        prepare: F,
    ) -> Result<(M, ManyOut<Annotated<LLMEngineOutput>>), Error>
    where
        F: FnOnce(&mut PreprocessedRequest, AffinityTarget) -> Result<M, Error>,
    {
        let RoutePlan {
            phase,
            booking,
            mut affinity,
            budget,
        } = plan;
        let booking = match booking {
            PlanBooking::Hosted(booking) => booking,
            booking @ PlanBooking::Kv { .. } => {
                let error =
                    anyhow::anyhow!("a KV route plan cannot be dispatched as a built-in route");
                let plan = RoutePlan {
                    phase,
                    booking,
                    affinity,
                    budget,
                };
                plan.abort(Some(&error)).await;
                return Err(error);
            }
        };
        let HostedBooking {
            direct,
            explicit,
            initial_worker,
            target_constraint,
            occupancy_reservation,
            candidate_count,
            selected_occupancy,
            candidate_fallback,
            attempt_lease,
            soft_affinity_target,
            uses_occupancy,
        } = booking;
        // The request counts as started here, as a KV route does when its
        // plan is tracked. A plan that is never sent counts nothing.
        let mut guard = RequestGuard::new_builtin(
            self.request_metrics.clone(),
            initial_worker,
            occupancy_reservation,
            attempt_lease,
            &request,
        );
        self.request_metrics
            .input_sequence_tokens
            .with_label_values(&[request.phase().as_str(), &request.model])
            .observe(request.token_ids.len() as f64);
        let staged_kv = StagedKv::for_request(request.content());
        let target_for_worker = |worker_id| hosted_target(worker_id, soft_affinity_target);
        let tracker = request.tracker.clone();
        let request_context = request.context().clone();

        // Stamped after selection, so a session-affinity wait counts too.
        request.stamp_elapsed_since_arrival();
        guard.begin_dispatch(phase.as_str(), request.content());
        let dispatch_result = if direct {
            let target = target_constraint.expect("Direct routing requires an explicit target");
            await_with_cleanup_policy(
                request_context.as_ref(),
                phase,
                staged_kv,
                "builtin.dispatch_direct",
                &budget,
                self.inner.direct_within_prepared(
                    request,
                    target.worker_id,
                    None,
                    |request, worker_id| {
                        let occupancy = guard.retarget_worker(worker_id);
                        let target = AffinityTarget::new(
                            worker_id,
                            target.dp_rank.filter(|_| worker_id == target.worker_id),
                        );
                        request.routing_mut().dp_rank = target.dp_rank;
                        prepare(request, target).map(|metadata| (metadata, target, occupancy))
                    },
                ),
            )
            .await
            .and_then(|result| result)
            .map(|((metadata, target, occupancy), stream)| (metadata, target, occupancy, stream))
        } else if let Some(target) = target_constraint {
            request.routing_mut().dp_rank = target.dp_rank;
            let metadata = match prepare(&mut request, target) {
                Ok(metadata) => metadata,
                Err(error) => {
                    guard.abort(Some(error.as_ref())).await;
                    return Err(error);
                }
            };
            await_with_cleanup_policy(
                request_context.as_ref(),
                phase,
                staged_kv,
                "builtin.dispatch_exact",
                &budget,
                self.inner.dispatch_exact(request, target.worker_id),
            )
            .await
            .and_then(|result| result)
            .map(|stream| (metadata, target, selected_occupancy, stream))
        } else if uses_occupancy {
            await_with_cleanup_policy(
                request_context.as_ref(),
                phase,
                staged_kv,
                "builtin.dispatch_occupancy",
                &budget,
                self.inner.dispatch_preselected_prepared(
                    request,
                    initial_worker,
                    |request, worker_id| {
                        let occupancy = guard.retarget_worker(worker_id);
                        let target = target_for_worker(worker_id);
                        request.routing_mut().dp_rank = target.dp_rank;
                        prepare(request, target).map(|metadata| (metadata, target, occupancy))
                    },
                ),
            )
            .await
            .and_then(|result| result)
            .map(|((metadata, target, occupancy), stream)| (metadata, target, occupancy, stream))
        } else {
            await_with_cleanup_policy(
                request_context.as_ref(),
                phase,
                staged_kv,
                "builtin.dispatch",
                &budget,
                self.inner.direct_within_prepared(
                    request,
                    initial_worker,
                    candidate_fallback.as_ref(),
                    |request, worker_id| {
                        if let Some(policy) = self.lora.as_ref() {
                            policy.check_selected(
                                request,
                                worker_id,
                                explicit.map(|pin| pin.worker_id),
                                &|| self.inner.client.instance_ids_avail(),
                            )?;
                        }
                        let occupancy = guard.retarget_worker(worker_id);
                        let target = target_for_worker(worker_id);
                        request.routing_mut().dp_rank = target.dp_rank;
                        prepare(request, target).map(|metadata| (metadata, target, occupancy))
                    },
                ),
            )
            .await
            .and_then(|result| result)
            .map(|((metadata, target, occupancy), stream)| (metadata, target, occupancy, stream))
        };

        let (metadata, target, final_occupancy, response_stream) = match dispatch_result {
            Ok(result) => result,
            Err(error) => {
                let expected_target =
                    target_constraint.unwrap_or_else(|| target_for_worker(initial_worker));
                if self.session_affinity_mode == SessionAffinityMode::Hard
                    && !self.affinity_target_is_valid(expected_target)
                    && let Some(hold) = affinity.take()
                {
                    hold.invalidate();
                }
                let typed_error = error
                    .chain()
                    .find_map(|cause| cause.downcast_ref::<DynamoError>().cloned());
                guard.record_migration_failure(typed_error);
                guard.abort(Some(error.as_ref())).await;
                return Err(error);
            }
        };
        guard.retarget_worker(target.worker_id);
        if uses_occupancy {
            tracing::info!(
                router_mode = self.inner.router_mode().telemetry_label(),
                worker_id = target.worker_id,
                candidate_count,
                occupancy = ?final_occupancy,
                transport_fallback = target.worker_id != initial_worker,
                "Selected worker"
            );
        } else if target_constraint.is_some() && !direct {
            // `dispatch_exact` (session-affinity hits and explicit targets) logs nothing, while
            // the other non-occupancy paths log from `PushRouter`; keep one line per request.
            tracing::info!(
                router_mode = self.inner.router_mode().telemetry_label(),
                worker_id = target.worker_id,
                dp_rank = ?target.dp_rank,
                "Selected worker"
            );
        }
        if let Some(tracker) = tracker {
            let worker_type = if tracker.phase() == RequestPhase::Prefill {
                WORKER_TYPE_PREFILL
            } else {
                WORKER_TYPE_DECODE
            };
            tracker.record_worker(target.worker_id, target.dp_rank, worker_type);
        }
        self.accept_dispatch(
            &mut guard,
            affinity.take(),
            target,
            &response_stream.context(),
        )
        .await?;
        Ok((metadata, into_monitored_response(response_stream, guard)))
    }
}

/// What holds a built-in route's worker between
/// [`RoutingHost::plan_builtin_route`] and [`RoutingHost::dispatch_builtin_plan`]:
/// the selection with its occupancy reservation, any candidate-policy attempt
/// lease, and what dispatch needs to send it. Dispatch moves the reservation
/// and lease into a request guard; dropping the booking releases them. The
/// [`RoutePlan`] that owns it holds the phase, affinity hold and budget.
// TODO(gluo): revisit after the rebase onto main: whether every field is still
// needed at dispatch (e.g. `explicit` only feeds the candidate policy's check
// of a fallback worker), and the name (`HostedRoute`/`HostedPlan`), to avoid
// confusion with the EPP's `RouteBooking`.
pub(super) struct HostedBooking {
    /// Direct mode with no affinity session: send to the explicit target.
    direct: bool,
    /// The request's explicit worker pin, for the candidate policy's check of
    /// the worker the send lands on.
    explicit: Option<AffinityTarget>,
    /// The selected worker. The send can still move to another instance.
    initial_worker: u64,
    /// The worker and DP rank the request is pinned to: an explicit pin, or a
    /// session-affinity hit that binds (hard mode, or soft mode under Direct).
    /// `dispatch_exact` holds the send to it; the `direct` arm can still fall back.
    target_constraint: Option<AffinityTarget>,
    /// The load-based picker's occupancy reservation, released when the
    /// booking is dropped or handed to the request guard at dispatch.
    occupancy_reservation: Option<dynamo_runtime::pipeline::OccupancyReservation>,
    /// How many workers the occupancy picker chose from, for the selection log.
    candidate_count: usize,
    /// The selected worker's occupancy at selection, for the selection log.
    selected_occupancy: Option<u64>,
    candidate_fallback: Option<HashSet<u64>>,
    attempt_lease: Option<crate::lora_demand::LoraDemandLease>,
    soft_affinity_target: Option<AffinityTarget>,
    uses_occupancy: bool,
}

impl HostedBooking {
    /// The selected worker. The send can still move to another instance.
    pub(super) fn target(&self) -> AffinityTarget {
        self.target_constraint
            .unwrap_or_else(|| hosted_target(self.initial_worker, self.soft_affinity_target))
    }
}

/// The target of a built-in route sent to `worker_id` with no exact target
/// constraint. The soft session-affinity DP rank applies only on the
/// affinity worker; any other worker gets no rank.
fn hosted_target(worker_id: u64, soft_affinity_target: Option<AffinityTarget>) -> AffinityTarget {
    AffinityTarget::new(
        worker_id,
        soft_affinity_target
            .filter(|target| target.worker_id == worker_id)
            .and_then(|target| target.dp_rank),
    )
}

#[cfg(test)]
mod tests {
    use dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig;
    use dynamo_runtime::pipeline::RouterMode;
    use dynamo_scheduler::host::RoutingConstraints;
    use dynamo_worker_selection::host::HostedWorkerPicker;
    use std::collections::{HashMap, HashSet};

    use super::super::builder::hosted_picker;
    use super::*;

    fn runtime_config(capability: &str, scheme: &str) -> ModelRuntimeConfig {
        let mut config = ModelRuntimeConfig::default();
        config.taints.insert(capability.to_string());
        config
            .set_engine_specific("supports_runtime_lora_resolution", true)
            .unwrap();
        config
            .set_engine_specific("runtime_lora_protocol_versions", vec![2_u32])
            .unwrap();
        config
            .set_engine_specific("runtime_lora_schemes", vec![scheme])
            .unwrap();
        config
    }

    #[test]
    fn runtime_lora_routing_excludes_stale_heterogeneous_worker() {
        let capability = "dynamo.runtime-lora/v2";
        let configs = HashMap::from([
            (1, runtime_config(capability, "custom")),
            (2, runtime_config(capability, "wandb-artifact")),
        ]);
        let constraints = RoutingConstraints {
            required_taints: HashSet::from([capability.to_string()]),
            ..Default::default()
        };
        let routable = dynamo_lora::runtime::constrain_runtime_lora_workers(
            true,
            None,
            &HashSet::from([2]),
            &configs,
            &constraints,
        );
        assert_eq!(routable, Some(HashSet::from([2])));
    }

    fn request() -> HostedSelectionRequest {
        HostedSelectionRequest::new(0)
    }

    fn select(picker: &HostedWorkerPicker, worker_ids: &[u64]) -> u64 {
        picker.select(worker_ids, None, &request()).unwrap()
    }

    #[test]
    fn round_robin_rotates_and_previews_do_not_advance() {
        let picker = hosted_picker(RouterMode::RoundRobin).unwrap();
        assert_eq!(picker.inputs(), WorkerInputs::NONE);
        let peek = |picker: &HostedWorkerPicker| {
            picker
                .select(&[10, 20], None, &request().with_preview(true))
                .unwrap()
        };
        assert_eq!(peek(&picker), 10);
        assert_eq!(peek(&picker), 10);
        assert_eq!(select(&picker, &[10, 20]), 10);
        assert_eq!(select(&picker, &[10, 20]), 20);
        assert_eq!(select(&picker, &[10, 20]), 10);
    }

    #[test]
    fn random_picks_an_eligible_worker() {
        let picker = hosted_picker(RouterMode::Random).unwrap();
        assert_eq!(picker.inputs(), WorkerInputs::NONE);
        for _ in 0..32 {
            assert!(matches!(select(&picker, &[10, 20]), 10 | 20));
        }
    }

    #[test]
    fn least_loaded_requires_active_requests() {
        let picker = hosted_picker(RouterMode::LeastLoaded).unwrap();
        assert_eq!(picker.inputs(), WorkerInputs::ACTIVE_REQUESTS);
        assert!(picker.select(&[10, 20], None, &request()).is_err());
    }

    #[test]
    fn least_loaded_reads_active_requests() {
        let picker = hosted_picker(RouterMode::LeastLoaded).unwrap();
        let active = |worker_id| if worker_id == 10 { 4 } else { 1 };
        let selected = picker.select(&[10, 20], Some(&active), &request()).unwrap();
        assert_eq!(selected, 20);
    }

    #[test]
    fn non_plugin_modes_have_no_hosted_policy() {
        for mode in [
            RouterMode::KV,
            RouterMode::Direct,
            RouterMode::PowerOfTwoChoices,
        ] {
            assert!(hosted_picker(mode).is_err());
        }
    }
}
