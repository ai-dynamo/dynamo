// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use dynamo_lora::LoraFilter;
use dynamo_lora::policy::{RequestPolicy, Stage};
use dynamo_runtime::pipeline::{Error, RouterMode};
use dynamo_scheduler::host::{KvSchedulerError, RequestEligibilityRefresh, RoutingConstraints};
use dynamo_worker_selection::host::HostedWorkerPicker;

use crate::{
    hosted_request,
    lora_demand::{LoraDemand, LoraDemandLease},
};
use dynamo_frontend_protocols::request_state::tracker::RequestPhase;
use dynamo_frontend_protocols::worker::preprocessor::PreprocessedRequest;
use dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig;
use dynamo_state_sync::runtime_configs::RuntimeConfigWatch;

pub(crate) fn request_policy(request: &PreprocessedRequest) -> RequestPolicy {
    let version = request.routing.as_ref().and_then(|routing| {
        routing.runtime_lora.lora_resolution_version.or_else(|| {
            (routing.runtime_lora.base_model_name.is_some()
                || routing.runtime_lora.lora_source_uri.is_some())
            .then_some(0)
        })
    });
    RequestPolicy::new(version)
}

pub(crate) fn allows_replay(request: &PreprocessedRequest) -> bool {
    request_policy(request).allows_replay()
}

pub(crate) fn requires_policy(request: &PreprocessedRequest) -> bool {
    request_policy(request).requires_candidate_policy()
}

pub(crate) fn counts_demand(request: &PreprocessedRequest) -> bool {
    request
        .routing
        .as_ref()
        .is_some_and(|routing| routing.lora_name.is_some())
        && request_policy(request).tracks_legacy_load()
}

pub(crate) fn check_candidate_policy(
    request: &PreprocessedRequest,
    installed: bool,
) -> Result<(), Error> {
    if let Some(routing) = request.routing.as_ref()
        && request_policy(request).requires_candidate_policy()
    {
        let valid = match (
            routing.runtime_lora.base_model_name.as_deref(),
            routing.runtime_lora.lora_source_uri.as_ref(),
            routing.lora_name.as_deref(),
        ) {
            (Some(base), Some(source), Some(key)) => {
                routing.runtime_lora.lora_resolution_version
                    == Some(dynamo_lora::runtime::RUNTIME_LORA_PROTOCOL_VERSION)
                    && dynamo_lora::runtime::validate_runtime_lora_identity(
                        &request.model,
                        base,
                        source.as_str(),
                        key,
                    )
                    .is_ok()
            }
            _ => false,
        };
        if !valid {
            return Err(dynamo_runtime::error::DynamoError::builder()
                .error_type(dynamo_runtime::error::ErrorType::InvalidArgument)
                .message("invalid_lora_model_id")
                .build()
                .into());
        }
    }
    request_policy(request).check_capability(
        installed,
        request
            .routing
            .as_ref()
            .and_then(|routing| routing.lora_name.as_deref()),
    )?;
    Ok(())
}

pub(crate) fn check_stage(request: &PreprocessedRequest, stage: Stage) -> Result<(), Error> {
    request_policy(request).check_stage(stage)?;
    Ok(())
}

pub struct LoraHostedPolicy {
    filter: Arc<LoraFilter>,
    demand: Arc<LoraDemand>,
    picker: HostedWorkerPicker,
    runtime_configs: Option<RuntimeConfigWatch>,
}

pub struct LoraKvPolicy {
    filter: Arc<LoraFilter>,
    demand: Option<Arc<LoraDemand>>,
    runtime_enabled: bool,
}

pub(crate) struct LoraCandidateSelection {
    pub(crate) worker: u64,
    pub(crate) fallback: HashSet<u64>,
    pub(crate) lease: Option<LoraDemandLease>,
}

impl LoraKvPolicy {
    pub fn kv(filter: Arc<LoraFilter>, demand: Option<Arc<LoraDemand>>) -> Arc<Self> {
        Arc::new(Self {
            filter,
            demand,
            runtime_enabled: dynamo_runtime::config::env_is_truthy(
                dynamo_lora::config::env::DYN_LORA_RUNTIME_LOAD_ENABLED,
            ),
        })
    }

    pub(crate) fn begin_demand(
        &self,
        name: String,
        policy: Option<RequestPolicy>,
    ) -> Option<LoraDemandLease> {
        let demand = self.demand.as_ref()?;
        policy
            .map_or_else(
                || self.filter.is_registered(&name),
                RequestPolicy::tracks_legacy_load,
            )
            .then(|| demand.begin(name))
    }

    #[cfg(any(test, feature = "testing"))]
    pub(crate) fn demand(&self) -> Option<&Arc<LoraDemand>> {
        self.demand.as_ref()
    }
}

impl LoraHostedPolicy {
    pub fn hosted(
        filter: Arc<LoraFilter>,
        demand: Arc<LoraDemand>,
        mode: RouterMode,
        runtime_configs: Option<RuntimeConfigWatch>,
    ) -> Result<Arc<Self>, Error> {
        if !matches!(mode, RouterMode::RoundRobin | RouterMode::Random) {
            anyhow::bail!("LoRA filtering is unsupported with {mode:?} routing");
        }
        let picker = crate::hosted_picker(mode)?;
        Ok(Arc::new(Self {
            filter,
            demand,
            picker,
            runtime_configs,
        }))
    }
    pub(crate) fn select(
        &self,
        request: &PreprocessedRequest,
        phase: RequestPhase,
        pin: Option<u64>,
        migration_excluded: &[u64],
        live: &dyn Fn() -> Vec<u64>,
        free: &dyn Fn() -> Vec<u64>,
    ) -> Result<Option<LoraCandidateSelection>, Error> {
        let policy = request_policy(request);
        let routing = request.routing.as_ref();
        let name = routing.and_then(|routing| routing.lora_name.as_deref());
        policy.check_capability(self.runtime_configs.is_some(), name)?;
        let Some(name) = name else {
            return Ok(None);
        };
        let live = live();
        let configs = self
            .runtime_configs
            .as_ref()
            .filter(|_| policy.requires_candidate_policy())
            .map(|watch| watch.borrow());
        let default_constraints = RoutingConstraints::default();
        let constraints = routing
            .and_then(|routing| routing.routing_constraints.as_ref())
            .unwrap_or(&default_constraints);
        let has_explicit_pin = pin.is_some();
        let pin = pin.filter(|_| policy.requires_candidate_policy());
        let apply_exclusions = !has_explicit_pin && !migration_excluded.is_empty();
        let candidates: Vec<u64> = if policy.requires_candidate_policy() {
            let configs = configs
                .as_deref()
                .ok_or_else(RequestPolicy::capability_error)?;
            let allowed = routing.and_then(|routing| routing.allowed_worker_ids.clone());
            let live_all: HashSet<u64> = live.into_iter().collect();
            let selected = if apply_exclusions {
                let live_untried: HashSet<u64> = live_all
                    .iter()
                    .copied()
                    .filter(|id| !migration_excluded.contains(id))
                    .collect();
                match policy.restrict_workers(
                    &self.filter,
                    Some(name),
                    configs,
                    &live_untried,
                    allowed.clone(),
                    constraints,
                    pin.as_slice(),
                ) {
                    Ok(workers) => workers,
                    Err(err) => {
                        if policy
                            .restrict_workers(
                                &self.filter,
                                Some(name),
                                configs,
                                &live_all,
                                allowed,
                                constraints,
                                pin.as_slice(),
                            )
                            .is_ok()
                        {
                            return Err(crate::routing_host::exhausted_migration_error(
                                request, phase,
                            ));
                        }
                        return Err(err.into());
                    }
                }
            } else {
                policy.restrict_workers(
                    &self.filter,
                    Some(name),
                    configs,
                    &live_all,
                    allowed,
                    constraints,
                    pin.as_slice(),
                )?
            };
            selected.unwrap_or_default().into_iter().collect()
        } else {
            let live_for_exhaustion = apply_exclusions.then(|| live.clone());
            let live_candidates = if apply_exclusions {
                let had_live = !live.is_empty();
                let untried: Vec<u64> = live
                    .into_iter()
                    .filter(|id| !migration_excluded.contains(id))
                    .collect();
                if had_live && untried.is_empty() {
                    return Err(crate::routing_host::exhausted_migration_error(
                        request, phase,
                    ));
                }
                untried
            } else {
                live
            };
            let candidates = match policy.candidates(
                &self.filter,
                name,
                live_candidates,
                None,
                configs.as_deref(),
                constraints,
            ) {
                Ok(candidates) => candidates,
                Err(err) => {
                    if let Some(live_all) = live_for_exhaustion
                        && policy
                            .candidates(
                                &self.filter,
                                name,
                                live_all,
                                None,
                                configs.as_deref(),
                                constraints,
                            )
                            .is_ok_and(|c| !c.is_empty())
                    {
                        return Err(crate::routing_host::exhausted_migration_error(
                            request, phase,
                        ));
                    }
                    return Err(err.into());
                }
            };
            if candidates.is_empty()
                && let Some(live_all) = live_for_exhaustion
                && policy
                    .candidates(
                        &self.filter,
                        name,
                        live_all,
                        None,
                        configs.as_deref(),
                        constraints,
                    )
                    .is_ok_and(|c| !c.is_empty())
            {
                return Err(crate::routing_host::exhausted_migration_error(
                    request, phase,
                ));
            }
            candidates
        };
        drop(configs);
        if pin.is_some_and(|worker| !candidates.contains(&worker)) {
            return Err(RequestPolicy::affinity_error().into());
        }
        let candidates = RequestPolicy::free_candidates(name, candidates, free)?;
        let worker = match pin {
            Some(worker) if candidates.contains(&worker) => worker,
            Some(_) => {
                return Err(dynamo_runtime::error::DynamoError::builder()
                    .error_type(dynamo_runtime::error::ErrorType::ResourceExhausted)
                    .message(format!("Pinned LoRA worker is overloaded (lora={name})"))
                    .build()
                    .into());
            }
            None => self
                .picker
                .select(&candidates, None, &hosted_request(request))
                .map_err(KvSchedulerError::from)?,
        };
        let lease = counts_demand(request).then(|| self.demand.begin(name.into()));
        Ok(Some(LoraCandidateSelection {
            worker,
            fallback: match pin {
                Some(_) => HashSet::from([worker]),
                None => candidates.into_iter().collect(),
            },
            lease,
        }))
    }

    pub(crate) fn check_selected(
        &self,
        request: &PreprocessedRequest,
        worker: u64,
        pin: Option<u64>,
        live: &dyn Fn() -> Vec<u64>,
    ) -> Result<(), Error> {
        let policy = request_policy(request);
        policy.check_affinity(worker, pin)?;
        if policy.requires_candidate_policy() {
            let routing = request
                .routing
                .as_ref()
                .ok_or_else(RequestPolicy::capability_error)?;
            let live = live();
            let configs = self.runtime_configs.as_ref().map(|watch| watch.borrow());
            let default_constraints = RoutingConstraints::default();
            policy.check_worker_eligible(
                worker,
                configs.as_deref(),
                &live.into_iter().collect(),
                routing.allowed_worker_ids.clone(),
                routing
                    .routing_constraints
                    .as_ref()
                    .unwrap_or(&default_constraints),
            )?;
        }
        Ok(())
    }
}

impl LoraKvPolicy {
    pub(crate) fn restrict(
        &self,
        request: &PreprocessedRequest,
        workers: &HashMap<u64, ModelRuntimeConfig>,
        live: &HashSet<u64>,
        allowed: Option<HashSet<u64>>,
        constraints: &RoutingConstraints,
        pins: &[u64],
    ) -> Result<Option<HashSet<u64>>, Error> {
        request_policy(request).check_capability(
            self.runtime_enabled,
            request
                .routing
                .as_ref()
                .and_then(|routing| routing.lora_name.as_deref()),
        )?;
        Ok(request_policy(request).restrict_workers(
            &self.filter,
            request
                .routing
                .as_ref()
                .and_then(|routing| routing.lora_name.as_deref()),
            workers,
            live,
            allowed,
            constraints,
            pins,
        )?)
    }

    pub(crate) fn eligibility_refresh(
        &self,
        policy: RequestPolicy,
        name: Option<String>,
        allowed: Option<Arc<HashSet<u64>>>,
        pin: Option<u64>,
        workers: RuntimeConfigWatch,
    ) -> Option<RequestEligibilityRefresh> {
        if policy.requires_candidate_policy() {
            return None;
        }
        let name = name?;
        let filter = self.filter.clone();
        Some(Arc::new(move |available| {
            let candidates = match (&allowed, available.as_ref()) {
                (Some(allowed), _) => allowed
                    .iter()
                    .filter(|id| available.as_ref().is_none_or(|live| live.contains(*id)))
                    .copied()
                    .collect::<Vec<_>>(),
                (None, Some(available)) => available.iter().copied().collect(),
                (None, None) => workers.borrow().keys().copied().collect(),
            };
            Some(Arc::new(
                filter
                    .filter_worker_ids_for_lora_with_pin(Some(&name), &candidates, pin)
                    .into_iter()
                    .collect(),
            ))
        }))
    }

    pub(crate) fn check_current(
        &self,
        request: &PreprocessedRequest,
        worker: u64,
        workers: &HashMap<u64, ModelRuntimeConfig>,
        live: &HashSet<u64>,
        allowed: Option<HashSet<u64>>,
        constraints: &RoutingConstraints,
    ) -> Result<(), Error> {
        request_policy(request).check_capability(
            self.runtime_enabled,
            request
                .routing
                .as_ref()
                .and_then(|routing| routing.lora_name.as_deref()),
        )?;
        request_policy(request).check_worker_eligible(
            worker,
            Some(workers),
            live,
            allowed,
            constraints,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_frontend_protocols::worker::{lora::RuntimeLoraHints, preprocessor::RoutingHints};
    use dynamo_lora::{LoadEstimator, LoraRoutingTable, LoraStateTracker};

    #[test]
    fn kv_demand_uses_registration_or_typed_policy_without_prefix_guessing() {
        use dynamo_router_protocol::worker::WorkerWithDpRank;

        let alias = "dyn-lora-registered-legacy-alias";
        let tracker = LoraStateTracker::new();
        tracker.handle_mdc_addition(
            WorkerWithDpRank::new(1, 0),
            &dynamo_lora::LoraInfo {
                name: alias.into(),
                max_gpu_lora_count: Some(4),
            },
        );
        let estimator = Arc::new(LoadEstimator::new());
        let policy = LoraKvPolicy::kv(
            Arc::new(LoraFilter::new(LoraRoutingTable::new(), tracker)),
            Some(LoraDemand::new(estimator.clone())),
        );
        assert!(policy.begin_demand("unknown".into(), None).is_none());
        assert!(
            policy
                .begin_demand(alias.into(), Some(RequestPolicy::new(Some(2))))
                .is_none()
        );
        assert!(estimator.get_raw_arrival_counts().is_empty());
        let public = policy.begin_demand(alias.into(), None).unwrap();
        let typed = policy
            .begin_demand(alias.into(), Some(RequestPolicy::new(None)))
            .unwrap();
        assert_eq!(estimator.get_raw_arrival_counts()[alias], 2);
        assert_eq!(estimator.get_inflight_counts()[alias], 2);
        drop((public, typed));
        assert!(estimator.get_inflight_counts().is_empty());
    }

    #[test]
    fn kv_policy_rejects_runtime_requests_when_runtime_loading_is_disabled() {
        temp_env::with_vars(
            [
                ("DYN_LORA_ENABLED", Some("true")),
                ("DYN_LORA_RUNTIME_LOAD_ENABLED", Some("false")),
            ],
            || {
                let policy = LoraKvPolicy::kv(
                    Arc::new(LoraFilter::new(
                        LoraRoutingTable::new(),
                        LoraStateTracker::new(),
                    )),
                    None,
                );
                let mut request = PreprocessedRequest::builder()
                    .model("base".to_string())
                    .token_ids(vec![1])
                    .stop_conditions(Default::default())
                    .sampling_options(Default::default())
                    .output_options(Default::default())
                    .build()
                    .unwrap();
                request.routing = Some(RoutingHints {
                    lora_name: Some(dynamo_lora::runtime::adapter_key(
                        "base",
                        "custom:///opaque",
                    )),
                    runtime_lora: RuntimeLoraHints {
                        base_model_name: Some("base".into()),
                        lora_source_uri: Some(dynamo_lora::runtime::RuntimeLoraSourceUri::new(
                            "custom:///opaque".into(),
                        )),
                        lora_resolution_version: Some(2),
                    },
                    ..Default::default()
                });
                let mut config = ModelRuntimeConfig::default();
                config.taints.insert("dynamo.runtime-lora/v2".into());
                config
                    .set_engine_specific("supports_runtime_lora_resolution", true)
                    .unwrap();
                config
                    .set_engine_specific("runtime_lora_protocol_versions", vec![2_u32])
                    .unwrap();
                config
                    .set_engine_specific("runtime_lora_schemes", vec!["custom"])
                    .unwrap();
                let error = policy
                    .restrict(
                        &request,
                        &HashMap::from([(1, config)]),
                        &HashSet::from([1]),
                        None,
                        &Default::default(),
                        &[],
                    )
                    .unwrap_err();
                assert!(
                    error
                        .to_string()
                        .contains("runtime_lora_capability_unavailable")
                );
                request.routing = Some(RoutingHints {
                    lora_name: Some("legacy".into()),
                    ..Default::default()
                });
                assert!(
                    policy
                        .restrict(
                            &request,
                            &HashMap::new(),
                            &HashSet::new(),
                            None,
                            &Default::default(),
                            &[]
                        )
                        .is_ok()
                );
            },
        );
    }

    #[test]
    fn demand_uses_typed_runtime_metadata_not_adapter_name() {
        let mut request = PreprocessedRequest::builder()
            .model("base".to_string())
            .token_ids(vec![1])
            .stop_conditions(Default::default())
            .sampling_options(Default::default())
            .output_options(Default::default())
            .build()
            .unwrap();
        request.routing = Some(RoutingHints {
            lora_name: Some("dyn-lora-legacy-alias".into()),
            ..Default::default()
        });
        assert!(counts_demand(&request));
        request.routing = Some(RoutingHints {
            lora_name: Some("runtime-key".into()),
            runtime_lora: RuntimeLoraHints {
                base_model_name: Some("base".into()),
                lora_source_uri: Some(dynamo_lora::runtime::RuntimeLoraSourceUri::new(
                    "custom:///opaque|reference".into(),
                )),
                lora_resolution_version: Some(dynamo_lora::runtime::RUNTIME_LORA_PROTOCOL_VERSION),
            },
            ..Default::default()
        });
        assert!(!counts_demand(&request));
        request.routing = None;
        assert!(!counts_demand(&request));
    }

    #[test]
    fn partial_runtime_metadata_is_rejected_and_never_replayed() {
        let mut request = PreprocessedRequest::builder()
            .model("base".to_string())
            .token_ids(vec![1])
            .stop_conditions(Default::default())
            .sampling_options(Default::default())
            .output_options(Default::default())
            .build()
            .unwrap();
        let complete = RoutingHints {
            lora_name: Some(dynamo_lora::runtime::adapter_key(
                "base",
                "custom:///opaque",
            )),
            runtime_lora: RuntimeLoraHints {
                base_model_name: Some("base".into()),
                lora_source_uri: Some(dynamo_lora::runtime::RuntimeLoraSourceUri::new(
                    "custom:///opaque".into(),
                )),
                lora_resolution_version: Some(dynamo_lora::runtime::RUNTIME_LORA_PROTOCOL_VERSION),
            },
            ..Default::default()
        };
        for missing in 0..3 {
            let mut routing = complete.clone();
            match missing {
                0 => routing.runtime_lora.base_model_name = None,
                1 => routing.runtime_lora.lora_source_uri = None,
                _ => routing.runtime_lora.lora_resolution_version = None,
            }
            request.routing = Some(routing);
            assert!(!allows_replay(&request));
            assert!(requires_policy(&request));
            assert!(!counts_demand(&request));
            assert!(check_candidate_policy(&request, true).is_err());
            assert!(check_stage(&request, Stage::Prefill).is_err());
            assert!(check_stage(&request, Stage::Encoder).is_err());
        }
        request.routing = Some(complete.clone());
        assert!(check_candidate_policy(&request, true).is_ok());
        assert!(dynamo_runtime::error::match_error_chain(
            check_candidate_policy(&request, false)
                .unwrap_err()
                .as_ref(),
            &[dynamo_runtime::error::ErrorType::Unavailable],
            &[]
        ));
        request.routing.as_mut().unwrap().lora_name = None;
        for installed in [true, false] {
            assert!(dynamo_runtime::error::match_error_chain(
                check_candidate_policy(&request, installed)
                    .unwrap_err()
                    .as_ref(),
                &[dynamo_runtime::error::ErrorType::InvalidArgument],
                &[]
            ));
        }
        request.routing = Some(complete.clone());
        request.routing.as_mut().unwrap().lora_name = Some("wrong-key".into());
        assert!(check_candidate_policy(&request, true).is_err());
        request.routing = Some(complete.clone());
        request.model = "wrong-base".into();
        assert!(check_candidate_policy(&request, true).is_err());
        request.model = "base".into();
        request
            .routing
            .as_mut()
            .unwrap()
            .runtime_lora
            .lora_resolution_version = Some(u16::MAX);
        assert!(check_candidate_policy(&request, true).is_err());
        request.routing = Some(RoutingHints {
            lora_name: Some("legacy-adapter".into()),
            ..Default::default()
        });
        assert!(allows_replay(&request));
        assert!(check_candidate_policy(&request, true).is_ok());
    }

    #[test]
    fn base_request_does_not_read_candidate_or_capacity_state() {
        let policy = LoraHostedPolicy::hosted(
            Arc::new(LoraFilter::new(
                LoraRoutingTable::new(),
                LoraStateTracker::new(),
            )),
            LoraDemand::new(Arc::new(LoadEstimator::new())),
            RouterMode::RoundRobin,
            None,
        )
        .unwrap();
        let request = PreprocessedRequest::builder()
            .model("base".to_string())
            .token_ids(vec![1])
            .stop_conditions(Default::default())
            .sampling_options(Default::default())
            .output_options(Default::default())
            .build()
            .unwrap();
        let result = policy
            .select(
                &request,
                RequestPhase::Aggregated,
                None,
                &[],
                &|| panic!("base request must not collect live workers"),
                &|| panic!("base request must not read free capacity"),
            )
            .unwrap();
        assert!(result.is_none());
    }

    #[test]
    fn selected_runtime_worker_remains_eligible_after_scale_up() {
        let mut config = ModelRuntimeConfig::default();
        config.taints.insert("dynamo.runtime-lora/v2".into());
        config
            .set_engine_specific("supports_runtime_lora_resolution", true)
            .unwrap();
        config
            .set_engine_specific("runtime_lora_protocol_versions", vec![2_u32])
            .unwrap();
        config
            .set_engine_specific("runtime_lora_schemes", vec!["custom"])
            .unwrap();
        let (tx, rx) = tokio::sync::watch::channel(HashMap::from([(1, config.clone())]));
        let filter = Arc::new(LoraFilter::new(
            LoraRoutingTable::new(),
            LoraStateTracker::new(),
        ));
        let policy = LoraHostedPolicy::hosted(
            filter.clone(),
            LoraDemand::new(Arc::new(LoadEstimator::new())),
            RouterMode::RoundRobin,
            Some(rx),
        )
        .unwrap();
        let mut request = PreprocessedRequest::builder()
            .model("base".to_string())
            .token_ids(vec![1])
            .stop_conditions(Default::default())
            .sampling_options(Default::default())
            .output_options(Default::default())
            .build()
            .unwrap();
        let name = (0..1000)
            .map(|n| format!("adapter-{n}"))
            .find(|name| filter.filter_worker_ids_for_runtime_lora(name, &[1, 2]) == [2])
            .unwrap();
        request.routing = Some(RoutingHints {
            lora_name: Some(name),
            runtime_lora: RuntimeLoraHints {
                base_model_name: Some("base".into()),
                lora_source_uri: Some(dynamo_lora::runtime::RuntimeLoraSourceUri::new(
                    "custom:///opaque".into(),
                )),
                lora_resolution_version: Some(dynamo_lora::runtime::RUNTIME_LORA_PROTOCOL_VERSION),
            },
            ..Default::default()
        });
        let selection = policy
            .select(
                &request,
                RequestPhase::Aggregated,
                None,
                &[],
                &|| vec![1],
                &|| vec![1],
            )
            .unwrap()
            .unwrap();
        assert_eq!(selection.worker, 1);
        let workers = HashMap::from([(1, config.clone()), (2, config.clone())]);
        tx.send(workers.clone()).unwrap();
        assert!(
            policy
                .check_selected(&request, 1, None, &|| vec![1, 2])
                .is_ok()
        );
        let kv_policy = LoraKvPolicy {
            filter,
            demand: None,
            runtime_enabled: true,
        };
        assert!(
            kv_policy
                .check_current(
                    &request,
                    1,
                    &workers,
                    &HashSet::from([1, 2]),
                    None,
                    &Default::default()
                )
                .is_ok()
        );
        assert!(
            kv_policy
                .check_current(
                    &request,
                    1,
                    &workers,
                    &HashSet::from([2]),
                    None,
                    &Default::default()
                )
                .is_err()
        );
        assert!(
            kv_policy
                .check_current(
                    &request,
                    1,
                    &workers,
                    &HashSet::from([1, 2]),
                    Some(HashSet::from([2])),
                    &Default::default()
                )
                .is_err()
        );
        let mut revoked = config;
        revoked.taints.clear();
        tx.send(HashMap::from([(1, revoked), (2, workers[&2].clone())]))
            .unwrap();
        assert!(
            policy
                .check_selected(&request, 1, None, &|| vec![1, 2])
                .is_err()
        );
    }

    #[test]
    fn kv_admission_intersects_live_and_allowed_workers_on_each_refresh() {
        let policy = LoraKvPolicy::kv(
            Arc::new(LoraFilter::new(
                LoraRoutingTable::new(),
                LoraStateTracker::new(),
            )),
            None,
        );
        assert!(policy.demand().is_none());
        let (_tx, workers) = tokio::sync::watch::channel(Default::default());
        assert!(
            policy
                .eligibility_refresh(
                    RequestPolicy::new(Some(2)),
                    Some("adapter".into()),
                    None,
                    None,
                    workers.clone()
                )
                .is_none()
        );
        let refresh = policy
            .eligibility_refresh(
                RequestPolicy::new(None),
                Some("adapter".into()),
                Some(Arc::new(HashSet::from([1, 2]))),
                Some(2),
                workers.clone(),
            )
            .unwrap();
        let available = Some(Arc::new(HashSet::from([2, 3])));
        assert_eq!(*refresh(available).unwrap(), HashSet::from([2]));
        assert!(refresh(Some(Arc::new(HashSet::new()))).unwrap().is_empty());
        assert!(
            policy
                .eligibility_refresh(RequestPolicy::new(None), None, None, None, workers.clone())
                .is_none()
        );
        let narrowed = policy
            .eligibility_refresh(
                RequestPolicy::new(None),
                Some("adapter".into()),
                Some(Arc::new(HashSet::from([1]))),
                Some(2),
                workers,
            )
            .unwrap();
        assert_eq!(
            *narrowed(Some(Arc::new(HashSet::from([1, 2])))).unwrap(),
            HashSet::from([1])
        );
    }

    #[test]
    fn kv_eligibility_refresh_observes_new_routing_allocations() {
        use dynamo_lora::routing::table::LoraReplicaConfig;
        use dynamo_router_protocol::worker::WorkerWithDpRank;

        let routing = LoraRoutingTable::new();
        let policy = LoraKvPolicy::kv(
            Arc::new(LoraFilter::new(routing.clone(), LoraStateTracker::new())),
            None,
        );
        let (_tx, workers) = tokio::sync::watch::channel(Default::default());
        let refresh = policy
            .eligibility_refresh(
                RequestPolicy::new(None),
                Some("adapter".into()),
                None,
                None,
                workers,
            )
            .unwrap();
        for worker in [1, 2] {
            routing.update_allocation(
                "adapter".into(),
                LoraReplicaConfig {
                    lora_name: "adapter".into(),
                    replica_factor: 1,
                    replica_set: vec![WorkerWithDpRank::new(worker, 0)],
                    updated_at: std::time::Instant::now(),
                    is_active: true,
                },
            );
            assert_eq!(
                *refresh(Some(Arc::new(HashSet::from([1, 2])))).unwrap(),
                HashSet::from([worker])
            );
        }
    }

    #[test]
    fn hosted_lora_applies_migration_exclusions_before_placement_preferences() {
        use dynamo_frontend_protocols::request_state::migration::MigrationState;
        use dynamo_lora::routing::table::LoraReplicaConfig;
        use dynamo_router_protocol::worker::WorkerWithDpRank;

        let routing = LoraRoutingTable::new();
        let tracker = LoraStateTracker::new();
        tracker.handle_mdc_addition(
            WorkerWithDpRank::new(101, 0),
            &dynamo_lora::LoraInfo {
                name: "adapter".into(),
                max_gpu_lora_count: Some(4),
            },
        );
        routing.update_allocation(
            "adapter".into(),
            LoraReplicaConfig {
                lora_name: "adapter".into(),
                replica_factor: 2,
                replica_set: vec![WorkerWithDpRank::new(101, 0), WorkerWithDpRank::new(202, 0)],
                updated_at: std::time::Instant::now(),
                is_active: true,
            },
        );
        let policy = LoraHostedPolicy::hosted(
            Arc::new(LoraFilter::new(routing.clone(), tracker)),
            LoraDemand::new(Arc::new(LoadEstimator::new())),
            RouterMode::RoundRobin,
            None,
        )
        .unwrap();

        let mut request = PreprocessedRequest::builder()
            .model("base".to_string())
            .token_ids(vec![1])
            .stop_conditions(Default::default())
            .sampling_options(Default::default())
            .output_options(Default::default())
            .build()
            .unwrap();
        request.routing = Some(RoutingHints {
            lora_name: Some("adapter".into()),
            ..Default::default()
        });
        let migration_state = MigrationState::default();
        migration_state.record_failure(
            101,
            Some(
                dynamo_runtime::error::DynamoError::builder()
                    .error_type(dynamo_runtime::error::ErrorType::Unavailable)
                    .message("cancelled")
                    .build(),
            ),
        );
        request.migration_state = Some(migration_state);

        // Active adapter: worker 101 has it loaded, but excluding 101 must fall back to
        // eligible replica 202 for lazy loading rather than exhausting migration.
        let active = policy
            .select(
                &request,
                RequestPhase::Aggregated,
                None,
                &[101],
                &|| vec![101, 202],
                &|| vec![101, 202],
            )
            .unwrap()
            .unwrap();
        assert_eq!(active.worker, 202);
        assert_eq!(active.fallback, HashSet::from([202]));

        // Inactive adapter (cold-start pin on 101): excluding 101 must fall back to 202.
        routing.update_allocation(
            "adapter".into(),
            LoraReplicaConfig {
                lora_name: "adapter".into(),
                replica_factor: 1,
                replica_set: vec![WorkerWithDpRank::new(101, 0)],
                updated_at: std::time::Instant::now(),
                is_active: false,
            },
        );
        let inactive = policy
            .select(
                &request,
                RequestPhase::Aggregated,
                None,
                &[101],
                &|| vec![101, 202],
                &|| vec![101, 202],
            )
            .unwrap()
            .unwrap();
        assert_eq!(inactive.worker, 202);
        assert_eq!(inactive.fallback, HashSet::from([202]));

        // Excluding every live worker returns the typed migration exhaustion refusal.
        let exhausted = policy
            .select(
                &request,
                RequestPhase::Aggregated,
                None,
                &[101, 202],
                &|| vec![101, 202],
                &|| vec![101, 202],
            )
            .err()
            .expect("must exhaust when no untried worker remains");
        assert!(
            exhausted
                .downcast_ref::<crate::MigrationExhaustedRefusal>()
                .is_some()
        );

        // Registration-only eligibility: worker 101 has "adapter" registered and 202 does not.
        // Excluding 101 leaves no eligible untried worker and must return MigrationExhaustedRefusal.
        let reg_tracker = LoraStateTracker::new();
        reg_tracker.replace_endpoint_projection(HashMap::from([
            (
                WorkerWithDpRank::new(101, 0),
                dynamo_lora::state_tracker::LoraWorkerProjection {
                    capacity: 4,
                    loras: vec![dynamo_lora::LoraInfo {
                        name: "adapter".into(),
                        max_gpu_lora_count: Some(4),
                    }],
                    is_registration_required: true,
                },
            ),
            (
                WorkerWithDpRank::new(202, 0),
                dynamo_lora::state_tracker::LoraWorkerProjection {
                    capacity: 4,
                    loras: vec![],
                    is_registration_required: true,
                },
            ),
        ]));
        let reg_policy = LoraHostedPolicy::hosted(
            Arc::new(LoraFilter::new(LoraRoutingTable::new(), reg_tracker)),
            LoraDemand::new(Arc::new(LoadEstimator::new())),
            RouterMode::RoundRobin,
            None,
        )
        .unwrap();
        let reg_exhausted = reg_policy
            .select(
                &request,
                RequestPhase::Aggregated,
                None,
                &[101],
                &|| vec![101, 202],
                &|| vec![101, 202],
            )
            .err()
            .expect("excluding the sole registered worker must exhaust migration");
        assert!(
            reg_exhausted
                .downcast_ref::<crate::MigrationExhaustedRefusal>()
                .is_some(),
            "registration-only exhaustion must return typed MigrationExhaustedRefusal, got: {reg_exhausted}"
        );

        // When no worker had the adapter registered even before exclusions, do not misclassify as
        // migration exhaustion.
        let mut missing = request.clone();
        missing.routing.as_mut().unwrap().lora_name = Some("missing".into());
        let missing_err = reg_policy
            .select(
                &missing,
                RequestPhase::Aggregated,
                None,
                &[101],
                &|| vec![101, 202],
                &|| vec![101, 202],
            )
            .err()
            .expect("unregistered adapter must still fail");
        assert!(
            missing_err
                .downcast_ref::<crate::MigrationExhaustedRefusal>()
                .is_none()
        );
    }
}
