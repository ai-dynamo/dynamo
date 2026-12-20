// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_worker_selection::host::HostedSelectionRequest;

use crate::plugins::worker_device;

/// The request metadata a hosted picker reads. The routing host tracks no KV block size, so
/// [`request_blocks`](dynamo_kv_router::plugins::worker_selection::WorkerSelectionRequest::request_blocks) reads 0.
pub(crate) fn hosted_request(request: &PreprocessedRequest) -> HostedSelectionRequest {
    HostedSelectionRequest::new(request.token_ids.len())
}

pub(crate) fn migration_excluded_worker_ids(
    request: &PreprocessedRequest,
    phase: RequestPhase,
) -> Vec<u64> {
    request
        .migration_state
        .as_ref()
        .map(|state| state.excluded_worker_ids_for_phase(phase))
        .unwrap_or_default()
}

pub(crate) fn exhausted_migration_error(
    request: &PreprocessedRequest,
    phase: RequestPhase,
) -> Error {
    let error = request
        .migration_state
        .as_ref()
        .and_then(|state| state.exhausted_error_for_phase(phase))
        .unwrap_or_else(|| {
            DynamoError::builder()
                .error_type(ErrorType::Unavailable)
                .message("no untried eligible worker remains after migration")
                .build()
        });
    anyhow::Error::new(error.clone()).context(crate::MigrationExhaustedRefusal(error))
}

use super::*;

impl RoutingHost {
    pub(super) fn select_hosted_worker(
        &self,
        request: &SingleIn<PreprocessedRequest>,
        phase: RequestPhase,
        target_constraint: Option<AffinityTarget>,
        affinity_target: Option<AffinityTarget>,
        migration_excluded: &[u64],
    ) -> Result<HostedSelection, Error> {
        let preferred_worker = || match affinity_target {
            Some(target) if !migration_excluded.contains(&target.worker_id) => {
                self.inner.with_selectable_worker_ids(|ids| {
                    ids.binary_search(&target.worker_id)
                        .is_ok()
                        .then_some(target.worker_id)
                })
            }
            _ => Ok(None),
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
                        request.content(),
                        phase,
                        target_constraint
                            .map(|target| target.worker_id)
                            .or(preferred_worker),
                        migration_excluded,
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
                                let filtered;
                                let candidates = if migration_excluded.is_empty() {
                                    ids
                                } else {
                                    filtered = ids
                                        .iter()
                                        .copied()
                                        .filter(|worker_id| !migration_excluded.contains(worker_id))
                                        .collect::<Vec<_>>();
                                    if filtered.is_empty() {
                                        return Err(exhausted_migration_error(
                                            request.content(),
                                            phase,
                                        ));
                                    }
                                    &filtered
                                };
                                let device_type = self.inner.device_type_lookup();
                                let devices = |worker_id| device_type(worker_id).map(worker_device);
                                picker
                                    .select_with_devices(
                                        candidates,
                                        None,
                                        &devices,
                                        &hosted_request(request.content()),
                                    )
                                    .map_err(|err| Error::from(KvSchedulerError::from(err)))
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

    pub(super) async fn select_and_dispatch_builtin<M, F>(
        &self,
        mut request: SingleIn<PreprocessedRequest>,
        phase: RequestPhase,
        prepare: F,
    ) -> Result<(M, ManyOut<Annotated<LLMEngineOutput>>), Error>
    where
        F: FnOnce(&mut PreprocessedRequest, AffinityTarget) -> Result<M, Error>,
    {
        let phase_label = phase.to_string();
        let route_guard = StageGuard::new(STAGE_ROUTE, &phase_label);
        let explicit = explicit_target(request.content(), phase)?;
        let has_affinity_session = self.affinity.is_some() && affinity_id(&request)?.is_some();
        let is_direct = matches!(&self.policy, RoutingPolicy::Direct);
        if is_direct && explicit.is_none() && !has_affinity_session {
            return Err(invalid_argument(format!(
                "worker ID required for {phase} request in Direct routing mode"
            )));
        }
        let is_query_only = request.get_annotation_value("query_instance_id").is_some();
        // Declared before worker selection because the session-affinity wait is
        // the first stage that can spend it.
        let budget = CleanupBudget::default();
        let staged_kv = StagedKv::for_request(request.content());
        check_candidate_policy(request.content(), self.lora.is_some())?;
        let migration_excluded = if explicit.is_none() {
            migration_excluded_worker_ids(request.content(), phase)
        } else {
            Vec::new()
        };
        let candidate = self
            .lora
            .as_ref()
            .map(|policy| {
                policy.select(
                    request.content(),
                    phase,
                    explicit.map(|pin| pin.worker_id),
                    &migration_excluded,
                    &|| self.inner.client.instance_ids_avail(),
                    &|| self.inner.client.instance_ids_free(),
                )
            })
            .transpose()?
            .flatten();
        let (candidate_target, candidate_fallback, attempt_lease) = match candidate {
            Some(selection) => (
                Some(selection.worker),
                Some(selection.fallback),
                selection.lease,
            ),
            None => (None, None, None),
        };
        if let (Some(target), Some(policy)) = (candidate_target, self.lora.as_ref()) {
            policy.check_selected(
                request.content(),
                target,
                explicit.map(|pin| pin.worker_id),
                &|| self.inner.client.instance_ids_avail(),
            )?;
        }
        let (selection, mut operation) = if let Some(target) = candidate_target {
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
            self.validate_explicit_worker(request.content(), phase)?;
            self.select_with_session_affinity(&request, phase, is_query_only, &budget, |target| {
                let pinned_target = explicit.or(match self.session_affinity_mode {
                    SessionAffinityMode::Hard => target,
                    SessionAffinityMode::Soft if is_direct => target,
                    SessionAffinityMode::Soft => None,
                });
                if explicit.is_none()
                    && pinned_target
                        .is_some_and(|pinned| migration_excluded.contains(&pinned.worker_id))
                {
                    return ready(Err(exhausted_migration_error(request.content(), phase)));
                }
                let affinity_target = match (explicit, self.session_affinity_mode) {
                    (None, SessionAffinityMode::Soft) => target,
                    _ => None,
                };
                ready(self.select_hosted_worker(
                    &request,
                    phase,
                    pinned_target,
                    affinity_target,
                    &migration_excluded,
                ))
            })
            .await?
        };
        let HostedSelection {
            initial_worker,
            target_constraint,
            occupancy_reservation,
            candidate_count,
            selected_occupancy,
        } = selection;
        let soft_affinity_target = if self.session_affinity_mode == SessionAffinityMode::Soft {
            operation.as_ref().and_then(Hold::target).map(from_table)
        } else {
            None
        };
        let target_for_worker = |worker_id| {
            AffinityTarget::new(
                worker_id,
                soft_affinity_target
                    .filter(|target| target.worker_id == worker_id)
                    .and_then(|target| target.dp_rank),
            )
        };
        let uses_occupancy = self
            .required_worker_inputs()
            .contains(WorkerInputs::ACTIVE_REQUESTS);
        let mut guard: RequestGuard = RequestGuard::new_builtin(
            self.request_metrics.clone(),
            initial_worker,
            occupancy_reservation,
            attempt_lease,
            phase,
            &request,
        );
        let tracker = request.tracker.clone();
        let request_context = request.context().clone();
        self.request_metrics
            .input_sequence_tokens
            .with_label_values(&[request.phase().as_str(), &request.model])
            .observe(request.token_ids.len() as f64);
        drop(route_guard);

        // Stamped after selection, so a session-affinity wait counts too.
        request.stamp_elapsed_since_arrival();
        guard.begin_dispatch(&phase_label, request.content());
        let dispatch_result = if is_direct && !has_affinity_session {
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
            let prepare_dispatch = |request: &mut PreprocessedRequest, worker_id| {
                let occupancy = guard.retarget_worker(worker_id);
                let target = target_for_worker(worker_id);
                request.routing_mut().dp_rank = target.dp_rank;
                prepare(request, target).map(|metadata| (metadata, target, occupancy))
            };
            await_with_cleanup_policy(
                request_context.as_ref(),
                phase,
                staged_kv,
                "builtin.dispatch_occupancy",
                &budget,
                async {
                    match candidate_fallback.as_ref() {
                        Some(fallback) => {
                            self.inner
                                .dispatch_preselected_within_prepared(
                                    request,
                                    initial_worker,
                                    Some(fallback),
                                    prepare_dispatch,
                                )
                                .await
                        }
                        None => {
                            self.inner
                                .dispatch_preselected_excluding_prepared(
                                    request,
                                    initial_worker,
                                    &migration_excluded,
                                    prepare_dispatch,
                                )
                                .await
                        }
                    }
                },
            )
            .await
            .and_then(|result| result)
            .map(|((metadata, target, occupancy), stream)| (metadata, target, occupancy, stream))
        } else {
            let prepare_dispatch = |request: &mut PreprocessedRequest, worker_id| {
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
            };
            await_with_cleanup_policy(
                request_context.as_ref(),
                phase,
                staged_kv,
                "builtin.dispatch",
                &budget,
                async {
                    match candidate_fallback.as_ref() {
                        Some(fallback) => {
                            self.inner
                                .direct_within_prepared(
                                    request,
                                    initial_worker,
                                    Some(fallback),
                                    prepare_dispatch,
                                )
                                .await
                        }
                        None => {
                            self.inner
                                .direct_excluding_prepared(
                                    request,
                                    initial_worker,
                                    &migration_excluded,
                                    prepare_dispatch,
                                )
                                .await
                        }
                    }
                },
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
                    && let Some(operation) = operation.take()
                {
                    operation.invalidate();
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
        } else if target_constraint.is_some() && (!is_direct || has_affinity_session) {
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
            operation.take(),
            target,
            &response_stream.context(),
        )
        .await?;
        Ok((metadata, into_monitored_response(response_stream, guard)))
    }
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
