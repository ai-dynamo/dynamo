// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{HashMap, HashSet},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use dashmap::DashMap;
use dynamo_frontend_protocols::request_state::tracker::WORKER_TYPE_DECODE;
use dynamo_lora::{
    LORA_REQUIRES_REGISTRATION, LoadEstimator, LoadEstimatorConfig, LoraAllocationConfig,
    LoraController, LoraFilter, LoraRoutingTable, LoraStateTracker,
    state_tracker::{LoraWorkerObservation, LoraWorkerProjection},
};
use dynamo_router_host::lora_demand::LoraDemand;
use dynamo_router_protocol::worker::WorkerWithDpRank;
use dynamo_runtime::{component::Endpoint, discovery::ModelCardInstanceId, protocols::EndpointId};
use tokio_util::sync::CancellationToken;

use crate::model_manager::CommittedDiscoveryGroup;

type WorkerProjection = HashMap<WorkerWithDpRank, LoraWorkerProjection>;
type EndpointLoraProjection = HashMap<EndpointId, WorkerProjection>;

pub(crate) struct LoraEndpointDomain {
    pub(crate) routing_table: LoraRoutingTable,
    pub(crate) state_tracker: LoraStateTracker,
    pub(crate) load_estimator: Arc<LoadEstimator>,
    pub(crate) demand: Arc<LoraDemand>,
    pub(crate) filter: Arc<LoraFilter>,
    controller_started: AtomicBool,
    controller_cancel: parking_lot::Mutex<Option<CancellationToken>>,
    load_feed: parking_lot::Mutex<Option<tokio::task::JoinHandle<()>>>,
}

impl LoraEndpointDomain {
    fn new() -> Self {
        let routing_table = LoraRoutingTable::new();
        let state_tracker = LoraStateTracker::new();
        let filter = Arc::new(LoraFilter::new(
            routing_table.clone(),
            state_tracker.clone(),
        ));
        let load_estimator = Arc::new(LoadEstimator::new());
        Self {
            routing_table,
            state_tracker,
            demand: LoraDemand::new(load_estimator.clone()),
            load_estimator,
            filter,
            controller_started: AtomicBool::new(false),
            controller_cancel: parking_lot::Mutex::new(None),
            load_feed: parking_lot::Mutex::new(None),
        }
    }

    fn shutdown(&self) {
        if let Some(cancel) = self.controller_cancel.lock().take() {
            cancel.cancel();
        }
        if let Some(feed) = self.load_feed.lock().take() {
            feed.abort();
        }
        self.controller_started.store(false, Ordering::Release);
        self.routing_table.clear();
        self.state_tracker
            .replace_endpoint_projection(HashMap::new());
    }
}

/// Frontend-owned LoRA state, updated inside discovery's catalog transaction.
#[derive(Default)]
pub(crate) struct LoraHost {
    domains: DashMap<EndpointId, Arc<LoraEndpointDomain>>,
    committed_projection: parking_lot::Mutex<EndpointLoraProjection>,
    controller_cancel: parking_lot::Mutex<Option<CancellationToken>>,
}

impl LoraHost {
    pub(crate) fn domain(&self, endpoint: &EndpointId) -> Arc<LoraEndpointDomain> {
        let domain = self
            .domains
            .entry(endpoint.clone())
            .or_insert_with(|| Arc::new(LoraEndpointDomain::new()))
            .clone();
        self.ensure_controller(endpoint, &domain);
        domain
    }

    fn project_groups(
        groups: &DashMap<String, CommittedDiscoveryGroup>,
    ) -> (EndpointLoraProjection, HashSet<String>) {
        let mut pending: HashMap<EndpointId, HashMap<WorkerWithDpRank, LoraWorkerObservation>> =
            HashMap::new();
        let mut advertised_groups = HashSet::new();
        for group in groups.iter() {
            let mut advertised = false;
            let mut adapters = HashMap::<_, Vec<_>>::new();
            for (key, card) in &group.adapters {
                if let (Ok(mut instance), Some(lora)) =
                    (ModelCardInstanceId::from_path(key), &card.lora)
                {
                    instance.model_suffix = None;
                    adapters.entry(instance).or_default().push(lora);
                }
            }
            for (key, card) in &group.cards {
                let Ok(mut instance) = ModelCardInstanceId::from_path(key) else {
                    continue;
                };
                advertised = advertised || super::catalog::advertises_runtime_lora(card);
                let endpoint_id = EndpointId {
                    namespace: instance.namespace.clone(),
                    component: instance.component.clone(),
                    name: instance.endpoint.clone(),
                };
                let worker = WorkerWithDpRank::new(instance.instance_id, 0);
                let worker_projection = pending
                    .entry(endpoint_id)
                    .or_default()
                    .entry(worker)
                    .or_default();
                if let Some(capacity) = card.runtime_config.max_gpu_lora_count {
                    worker_projection.base_capacities.push(capacity);
                }
                worker_projection.is_registration_required |= card
                    .runtime_config
                    .runtime_flag_enabled(LORA_REQUIRES_REGISTRATION);
                instance.model_suffix = None;
                if let Some(registered) = adapters.get(&instance) {
                    worker_projection.adapters.extend(
                        registered
                            .iter()
                            .map(|&lora| (lora.name.clone(), lora.clone())),
                    );
                }
            }
            if advertised {
                advertised_groups.insert(group.key().clone());
            }
        }
        let projection = pending
            .into_iter()
            .map(|(endpoint_id, workers)| {
                let workers = workers
                    .into_iter()
                    .filter_map(|(worker, projection)| {
                        projection
                            .into_projection(worker, &endpoint_id)
                            .map(|projection| (worker, projection))
                    })
                    .collect();
                (endpoint_id, workers)
            })
            .collect();
        (projection, advertised_groups)
    }

    fn union(
        before: &EndpointLoraProjection,
        after: &EndpointLoraProjection,
    ) -> EndpointLoraProjection {
        let mut union = before.clone();
        for (endpoint, workers) in after {
            let endpoint_union = union.entry(endpoint.clone()).or_default();
            for (worker, projection) in workers {
                let Some(existing) = endpoint_union.get_mut(worker) else {
                    endpoint_union.insert(*worker, projection.clone());
                    continue;
                };
                existing.merge(projection);
            }
        }
        union
    }

    /// Stage new adapter registrations before publishing the WorkerSets that can use them.
    pub(crate) fn publish_discovery(
        &self,
        groups: &DashMap<String, CommittedDiscoveryGroup>,
        commit: impl FnOnce(Arc<HashSet<String>>),
    ) {
        let (projection, advertised_groups) = Self::project_groups(groups);
        self.publish_projection(projection, || commit(Arc::new(advertised_groups)));
    }

    fn publish_projection(&self, next: EndpointLoraProjection, commit: impl FnOnce()) {
        let mut current = self.committed_projection.lock();
        for (endpoint, workers) in Self::union(&current, &next) {
            self.replace_endpoint_projection(&endpoint, workers);
        }
        commit();
        // Retire old registrations only once their WorkerSets are no longer discoverable.
        for endpoint in current
            .keys()
            .filter(|endpoint| !next.contains_key(*endpoint))
        {
            self.replace_endpoint_projection(endpoint, HashMap::new());
        }
        for (endpoint, workers) in &next {
            self.replace_endpoint_projection(endpoint, workers.clone());
        }
        *current = next;
        self.prune_idle_domains(&current);
    }

    fn replace_endpoint_projection(&self, endpoint: &EndpointId, workers: WorkerProjection) {
        if let Some(domain) = self.domains.get(endpoint) {
            domain.state_tracker.replace_endpoint_projection(workers);
        } else if !workers.is_empty() {
            self.domain(endpoint)
                .state_tracker
                .replace_endpoint_projection(workers);
        }
    }

    fn prune_idle_domains(&self, committed: &EndpointLoraProjection) {
        let removable = self
            .domains
            .iter()
            .filter(|entry| !committed.contains_key(entry.key()))
            .map(|entry| entry.key().clone())
            .collect::<Vec<_>>();
        for endpoint in removable {
            let Some((_, domain)) = self.domains.remove_if(&endpoint, |_, domain| {
                domain.state_tracker.is_empty()
                    && Arc::strong_count(domain) == 1
                    && Arc::strong_count(&domain.filter) == 1
                    && Arc::strong_count(&domain.demand) == 1
            }) else {
                continue;
            };
            domain.shutdown();
        }
    }

    pub(crate) fn owns_demand(worker_type: &str) -> bool {
        worker_type == WORKER_TYPE_DECODE
    }

    pub(crate) fn start_load_feed(&self, endpoint: Endpoint, worker_type: &str) {
        if !Self::owns_demand(worker_type) {
            return;
        }
        let domain = self.domain(&endpoint.id());
        let mut feed = domain.load_feed.lock();
        if feed.is_none() {
            *feed = Some(domain.demand.start(endpoint));
        }
    }

    fn ensure_controller(&self, endpoint: &EndpointId, domain: &Arc<LoraEndpointDomain>) {
        let Some(cancel_token) = self.controller_cancel.lock().clone() else {
            return;
        };
        let config = LoraAllocationConfig::from_env();
        if !config.enabled || domain.controller_started.swap(true, Ordering::AcqRel) {
            return;
        }
        domain.load_estimator.set_config(LoadEstimatorConfig {
            rate_window: std::time::Duration::from_secs(config.effective_rate_window_secs()),
            buckets_per_second: config.buckets_per_second,
            predictor_type: config.predictor_type,
            ema_alpha: config.ema_alpha,
        });
        let cancel = cancel_token.child_token();
        *domain.controller_cancel.lock() = Some(cancel.clone());
        let _handle = LoraController::start_for_endpoint_with_metrics(
            endpoint.clone(),
            config,
            domain.routing_table.clone(),
            domain.state_tracker.clone(),
            domain.load_estimator.clone(),
            cancel,
            super::controller_metrics(),
        );
    }

    pub(crate) fn start_controllers(&self, cancel_token: CancellationToken) {
        *self.controller_cancel.lock() = Some(cancel_token);
        for domain in self.domains.iter() {
            self.ensure_controller(domain.key(), domain.value());
        }
    }

    #[cfg(test)]
    pub(crate) fn domain_count(&self) -> usize {
        self.domains.len()
    }
}

impl Drop for LoraHost {
    fn drop(&mut self) {
        for domain in self.domains.iter() {
            domain.shutdown();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn publishes_new_registrations_before_catalog_swap_and_retires_old_ones_after() {
        let host = LoraHost::default();
        let endpoint = EndpointId::from("test.worker.generate");
        let worker = WorkerWithDpRank::new(1, 0);
        let projection = |name: &str| {
            HashMap::from([(
                endpoint.clone(),
                HashMap::from([(
                    worker,
                    LoraWorkerProjection {
                        capacity: 4,
                        is_registration_required: true,
                        loras: vec![dynamo_lora::LoraInfo {
                            name: name.into(),
                            max_gpu_lora_count: None,
                        }],
                    },
                )]),
            )])
        };
        host.publish_projection(projection("old"), || {});
        let tracker = host.domain(&endpoint).state_tracker.clone();
        host.publish_projection(projection("new"), || {
            assert!(tracker.is_loaded("old", &worker));
            assert!(tracker.is_loaded("new", &worker));
        });
        assert!(!tracker.is_loaded("old", &worker));
        assert!(tracker.is_loaded("new", &worker));
    }

    #[test]
    fn acquired_domain_is_not_pruned_during_policy_construction() {
        let host = LoraHost::default();
        let endpoint = EndpointId::from("test.worker.generate");
        let domain = host.domain(&endpoint);
        host.publish_projection(HashMap::new(), || {});
        assert_eq!(host.domain_count(), 1);
        assert!(Arc::ptr_eq(&domain, &host.domain(&endpoint)));
        drop(domain);
        host.publish_projection(HashMap::new(), || {});
        assert_eq!(host.domain_count(), 0);
    }

    #[test]
    fn active_demand_keeps_domain_until_exact_lease_release() {
        let host = LoraHost::default();
        let endpoint = EndpointId::from("test.worker.generate");
        let domain = host.domain(&endpoint);
        let estimator = domain.load_estimator.clone();
        let lease = domain.demand.begin_for_testing("adapter".into());
        drop(domain);
        host.publish_projection(HashMap::new(), || {});
        assert_eq!(host.domain_count(), 1);
        assert_eq!(estimator.get_inflight_counts()["adapter"], 1);
        drop(lease);
        host.publish_projection(HashMap::new(), || {});
        assert_eq!(host.domain_count(), 0);
        assert!(estimator.get_inflight_counts().is_empty());
    }

    #[test]
    fn host_shutdown_does_not_release_an_unclaimed_local_lease() {
        let host = LoraHost::default();
        let domain = host.domain(&EndpointId::from("test.worker.generate"));
        let estimator = domain.load_estimator.clone();
        let lease = domain.demand.begin_for_testing("adapter".into());
        drop(host);
        assert_eq!(estimator.get_inflight_counts()["adapter"], 1);
        drop(lease);
        assert!(estimator.get_inflight_counts().is_empty());
    }

    #[tokio::test]
    async fn removed_endpoint_reappears_with_one_fresh_feed() {
        use dynamo_runtime::config::environment_names::zmq_broker as broker;
        use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};

        temp_env::async_with_vars(
            [
                (broker::DYN_ZMQ_BROKER_URL, None::<&str>),
                (broker::DYN_ZMQ_BROKER_ENABLED, None::<&str>),
            ],
            async {
                let runtime = Runtime::from_current().unwrap();
                let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
                    .await
                    .unwrap();
                let endpoint = drt
                    .namespace(format!("lora-host-{}", uuid::Uuid::new_v4()))
                    .unwrap()
                    .component("worker")
                    .unwrap()
                    .endpoint("generate");
                let host = LoraHost::default();
                host.start_load_feed(endpoint.clone(), "prefill");
                host.start_load_feed(endpoint.clone(), "encode");
                assert_eq!(host.domain_count(), 0);
                host.start_load_feed(endpoint.clone(), WORKER_TYPE_DECODE);
                let domain = host.domain(&endpoint.id());
                let old_demand = Arc::downgrade(&domain.demand);
                let old_feed = domain.load_feed.lock().as_ref().unwrap().abort_handle();
                let old_id = domain.load_feed.lock().as_ref().unwrap().id();
                host.start_load_feed(endpoint.clone(), WORKER_TYPE_DECODE);
                assert_eq!(domain.load_feed.lock().as_ref().unwrap().id(), old_id);
                drop(domain);

                host.publish_projection(HashMap::new(), || {});
                assert_eq!(host.domain_count(), 0);
                tokio::time::timeout(std::time::Duration::from_secs(1), async {
                    while !old_feed.is_finished() {
                        tokio::task::yield_now().await;
                    }
                })
                .await
                .expect("retiring a domain aborts its own feed");

                host.start_load_feed(endpoint.clone(), WORKER_TYPE_DECODE);
                let new_domain = host.domain(&endpoint.id());
                assert!(!old_demand.ptr_eq(&Arc::downgrade(&new_domain.demand)));
                tokio::task::yield_now().await;
                let new_id = new_domain.load_feed.lock().as_ref().unwrap().id();
                assert_ne!(new_id, old_id);
                host.start_load_feed(endpoint, WORKER_TYPE_DECODE);
                assert_eq!(new_domain.load_feed.lock().as_ref().unwrap().id(), new_id);
                assert!(!new_domain.load_feed.lock().as_ref().unwrap().is_finished());
                drop(host);
                drt.shutdown();
            },
        )
        .await;
    }
}
