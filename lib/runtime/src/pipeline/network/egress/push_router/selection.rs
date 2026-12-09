// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    cell::OnceCell,
    collections::{HashMap, HashSet},
    sync::Arc,
};

use serde::{Deserialize, Serialize};

use super::{PushRouter, RouterMode, occupancy::OccupancyPermit};
use crate::{
    component::{DeviceType, RoutingInstances},
    engine::Data,
    error::{DynamoError, ErrorType},
    pipeline::error::PipelineError,
    protocols::maybe_error::MaybeError,
    routing_policy::{InstanceSelector, RoutingOccupancyState},
};

/// One instance picked by an [`InstanceSelector`], booked when the selector reads load.
pub(super) struct SelectedInstance {
    pub(super) instance_id: u64,
    pub(super) candidate_count: usize,
    pub(super) load: Option<u64>,
    pub(super) permit: Option<OccupancyPermit>,
}

impl<T, U> PushRouter<T, U>
where
    T: Data + Serialize,
    U: Data + for<'de> Deserialize<'de> + MaybeError,
{
    /// `ResourceExhausted` when workers are routable but all overloaded;
    /// `Unavailable` when no routable workers exist.
    pub(super) fn empty_free_pool_error(
        &self,
        routing_instances: &RoutingInstances,
    ) -> anyhow::Error {
        if !routing_instances.routable_ids().is_empty() {
            let cause = PipelineError::ServiceOverloaded(
                "All workers are busy, please retry later".to_string(),
            );
            return DynamoError::builder()
                .error_type(ErrorType::ResourceExhausted)
                .message("All workers are busy, please retry later")
                .cause(cause)
                .build()
                .into();
        }
        DynamoError::builder()
            .error_type(ErrorType::Unavailable)
            .message(format!(
                "No workers available for endpoint {}",
                self.client.endpoint.id()
            ))
            .build()
            .into()
    }

    fn selector(&self, mode: RouterMode) -> anyhow::Result<&dyn InstanceSelector> {
        self.selectors
            .iter()
            .find(|(selector_mode, _)| *selector_mode == mode)
            .map(|(_, selector)| selector.as_ref())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "no instance selector for {mode:?} routing on endpoint {}",
                    self.client.endpoint.id()
                )
            })
    }

    /// Pick a free instance by `mode`. A selector that reads in-flight counts picks under
    /// the admission lock, and the pick is booked before the lock is released.
    pub(super) fn select_by(
        &self,
        mode: RouterMode,
        request: &T,
    ) -> anyhow::Result<SelectedInstance> {
        let selector = self.selector(mode)?;
        let routing_instances = self.client.routing_instances();
        let candidates = routing_instances.free_ids();
        if candidates.is_empty() {
            return Err(self.empty_free_pool_error(&routing_instances));
        }
        if let Some(instance_id) = self.full_cache_holder(mode, request, candidates) {
            return Ok(SelectedInstance {
                instance_id,
                candidate_count: candidates.len(),
                load: self
                    .occupancy_state
                    .as_deref()
                    .map(|state| state.load(instance_id)),
                permit: None,
            });
        }
        let device_type = self.device_type_lookup();
        if !selector.reads_active_requests() {
            let instance_id = selector
                .select_instance(candidates, &|_| 0, &device_type, false)
                .ok_or_else(|| self.empty_free_pool_error(&routing_instances))?;
            return Ok(SelectedInstance {
                instance_id,
                candidate_count: candidates.len(),
                load: None,
                permit: None,
            });
        }
        let state = self.occupancy_state()?;
        let selection = state.select_and_reserve_with(candidates, |active_requests| {
            selector
                .select_instance(candidates, active_requests, &device_type, false)
                .ok_or_else(|| self.empty_free_pool_error(&routing_instances))
        })?;
        Ok(SelectedInstance {
            instance_id: selection.worker_id(),
            candidate_count: selection.candidate_count(),
            load: Some(selection.load()),
            permit: Some(OccupancyPermit::from_reservation(
                selection.into_reservation(),
            )),
        })
    }

    /// For the EPD device-aware policy (#8750), the least-loaded worker among `candidates`
    /// that holds every embedding `request` needs. Such a request books no occupancy.
    /// None for every other routing mode, and when no candidate holds them all.
    pub fn select_full_cache_holder(&self, request: &T, candidates: &[u64]) -> Option<u64> {
        self.full_cache_holder(self.router_mode, request, candidates)
    }

    fn full_cache_holder(&self, mode: RouterMode, request: &T, candidates: &[u64]) -> Option<u64> {
        // Least loaded among full holders for the EPD device-aware policy (#8750).
        if mode != RouterMode::DeviceAwareWeighted {
            return None;
        }
        let indexer = self.multimodal_cache_indexer.as_ref()?;
        let extractor = self.multimodal_cache_key_extractor.as_ref()?;
        let cache_keys = extractor(request);
        if cache_keys.is_empty() {
            return None;
        }
        let required_hits = cache_keys.iter().collect::<HashSet<_>>().len();
        let load = |instance_id| {
            self.occupancy_state
                .as_deref()
                .map_or(0, |state| state.load(instance_id))
        };
        let mut best = None;
        let mut best_load = u64::MAX;
        let mut ties = 0usize;
        for (instance_id, hits) in indexer.workers_with_cache_key_hits(&cache_keys) {
            if hits < required_hits || !candidates.contains(&instance_id) {
                continue;
            }
            let instance_load = load(instance_id);
            if instance_load < best_load {
                best = Some(instance_id);
                best_load = instance_load;
                ties = 1;
            } else if instance_load == best_load {
                ties += 1;
                if fastrand::usize(..ties) == 0 {
                    best = Some(instance_id);
                }
            }
        }
        best
    }

    /// The device each instance registered with, read from discovery on the first call.
    pub fn device_type_lookup(&self) -> impl Fn(u64) -> Option<DeviceType> + '_ {
        let devices = OnceCell::new();
        move |instance_id| {
            devices
                .get_or_init(|| {
                    self.client
                        .instances()
                        .into_iter()
                        .filter_map(|instance| Some((instance.instance_id, instance.device_type?)))
                        .collect::<HashMap<_, _>>()
                })
                .get(&instance_id)
                .cloned()
        }
    }

    /// Snapshot workers currently eligible for a new routing decision.
    ///
    /// Selection stays outside `PushRouter`; this is the discovery/admission
    /// boundary used by routing hosts that own their policy lifecycle.
    pub fn selectable_worker_ids(&self) -> anyhow::Result<Vec<u64>> {
        self.with_selectable_worker_ids(<[u64]>::to_vec)
    }

    /// Borrow workers currently eligible for a new routing decision.
    pub fn with_selectable_worker_ids<R>(
        &self,
        select: impl FnOnce(&[u64]) -> R,
    ) -> anyhow::Result<R> {
        let routing_instances = self.client.routing_instances();
        if routing_instances.free_ids().is_empty() {
            return Err(self.empty_free_pool_error(&routing_instances));
        }
        Ok(select(routing_instances.free_ids()))
    }

    /// Shared O(1) occupancy capability for load-aware routing hosts.
    pub fn routing_occupancy_state(&self) -> Option<Arc<RoutingOccupancyState>> {
        self.occupancy_state.clone()
    }

    /// Reject an exact target that local fault detection has removed from routing.
    pub fn ensure_routable(&self, instance_id: u64) -> anyhow::Result<()> {
        if self
            .client
            .routing_instances()
            .routable_ids()
            .contains(&instance_id)
        {
            return Ok(());
        }
        anyhow::bail!(
            "instance_id={instance_id} not found for endpoint {}",
            self.client.endpoint.id()
        )
    }

    pub(super) fn ensure_discovered_for_dispatch(&self, instance_id: u64) -> anyhow::Result<()> {
        if self.client.is_instance_live(instance_id) {
            return Ok(());
        }
        Err(DynamoError::builder()
            .error_type(ErrorType::CannotConnect)
            .message(format!(
                "instance_id={instance_id} not found for endpoint {}",
                self.client.endpoint.id()
            ))
            .build()
            .into())
    }

    /// Select the next worker according to the routing mode.
    /// Increments round-robin counter if applicable.
    /// Returns None for modes that require request lifecycle tracking or explicit routing hints.
    pub fn select_next_worker(&self) -> Option<u64> {
        match self.router_mode {
            RouterMode::KV => {
                panic!(
                    "select_next_worker should not be called for {:?} routing mode",
                    self.router_mode
                )
            }
            RouterMode::Direct => None,
            mode => {
                let selector = self.selector(mode).ok()?;
                if selector.reads_active_requests() {
                    return None;
                }
                let routing_instances = self.client.routing_instances();
                let instance_ids = routing_instances.free_ids();
                if instance_ids.is_empty() {
                    return None;
                }
                selector.select_instance(instance_ids, &|_| 0, &self.device_type_lookup(), false)
            }
        }
    }

    /// Peek the next worker according to the routing mode without incrementing the counter.
    /// Useful for checking if a worker is suitable before committing to it.
    ///
    /// `None` for [`RouterMode::Direct`] (caller-supplied routing); panics for
    /// [`RouterMode::KV`], which selects via `kv_chooser::find_best_match`.
    pub fn peek_next_worker(&self) -> Option<u64> {
        // Select among free (admission-eligible) workers — see select_next_worker
        // for the per-mode selection rationale.
        let routing_instances = self.client.routing_instances();
        let instance_ids = routing_instances.free_ids();
        if instance_ids.is_empty() {
            return None;
        }

        match self.router_mode {
            RouterMode::Direct => None,
            RouterMode::KV => {
                panic!(
                    "peek_next_worker should not be called for {:?} routing mode",
                    self.router_mode
                )
            }
            mode => {
                let selector = self.selector(mode).ok()?;
                let device_type = self.device_type_lookup();
                if selector.reads_active_requests() {
                    let state = self.occupancy_state.as_deref()?;
                    selector.select_instance(instance_ids, &|id| state.load(id), &device_type, true)
                } else {
                    selector.select_instance(instance_ids, &|_| 0, &device_type, true)
                }
            }
        }
    }

    #[cfg(any(test, feature = "testing"))]
    #[doc(hidden)]
    pub fn occupancy_for_test(&self, worker_id: u64) -> u64 {
        self.occupancy_state
            .as_deref()
            .map(|state| state.load(worker_id))
            .unwrap_or(0)
    }

    pub(super) async fn select_exact_target(
        &self,
        request: &T,
        pinned_worker: Option<u64>,
    ) -> anyhow::Result<(u64, Option<OccupancyPermit>)> {
        if let Some(instance_id) = pinned_worker {
            let routing_instances = self.client.routing_instances();
            if !routing_instances.routable_ids().contains(&instance_id) {
                return Err(anyhow::anyhow!(
                    "instance_id={instance_id} not found for endpoint {}",
                    self.client.endpoint.id()
                ));
            }
            let permit = self
                .occupancy_state
                .clone()
                .map(|state| OccupancyPermit::acquire(state, instance_id));
            return Ok((instance_id, permit));
        }

        match self.router_mode {
            RouterMode::Direct => Err(anyhow::anyhow!(
                "Worker ID required for exact dispatch in Direct routing mode"
            )),
            RouterMode::KV => Err(anyhow::anyhow!(
                "select_and_dispatch_exact cannot select workers in KV routing mode"
            )),
            mode => self
                .select_by(mode, request)
                .map(|selected| (selected.instance_id, selected.permit)),
        }
    }

    pub(super) fn occupancy_state(&self) -> anyhow::Result<Arc<RoutingOccupancyState>> {
        self.occupancy_state.clone().ok_or_else(|| {
            anyhow::anyhow!(
                "routing occupancy state not initialized for endpoint {}",
                self.client.endpoint.id()
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        DistributedRuntime, Runtime,
        component::Client,
        distributed::DistributedConfig,
        engine::AsyncEngine,
        error::match_error_chain,
        pipeline::{SingleIn, network::egress::push_router::test_support::TestResponse},
    };

    #[tokio::test]
    async fn least_loaded_peek_returns_available_worker_select_stays_none() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt
            .namespace("test_least_loaded_router".to_string())
            .unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();

        endpoint.register_endpoint_instance().await.unwrap();
        client.wait_for_instances().await.unwrap();

        let router = PushRouter::<u64, TestResponse>::for_test(client, RouterMode::LeastLoaded)
            .await
            .unwrap();

        // LeastLoaded selection tracks request occupancy, so the advisory API is
        // separate from select_next_worker().
        assert_eq!(router.select_next_worker(), None);
        assert!(
            router.peek_next_worker().is_some(),
            "LeastLoaded peek must return the available worker for disagg bootstrap"
        );

        rt.shutdown();
    }

    #[tokio::test]
    async fn no_workers_is_reported_as_unavailable() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt
            .namespace("test_no_workers_unavailable".to_string())
            .unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();
        let router = PushRouter::<u64, TestResponse>::for_test(client, RouterMode::RoundRobin)
            .await
            .unwrap();

        let error = router.generate(SingleIn::new(42)).await.unwrap_err();
        assert!(match_error_chain(
            error.as_ref(),
            &[ErrorType::Unavailable],
            &[]
        ));

        rt.shutdown();
    }

    #[tokio::test]
    async fn round_robin_excludes_overloaded_workers_from_candidates() {
        // Long reconcile interval so the synthetic override below survives
        // the test. We still register a real endpoint instance up front so
        // the initial reconcile (which fires immediately when the monitor
        // task spawns) settles on a non-empty source — without that, the
        // first reconcile would clobber the override before it takes effect.
        const TEST_RECONCILE_INTERVAL: std::time::Duration = std::time::Duration::from_secs(3600);

        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt
            .namespace("test_round_robin_excludes_overloaded".to_string())
            .unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());
        let client = Client::with_reconcile_interval(endpoint.clone(), TEST_RECONCILE_INTERVAL)
            .await
            .unwrap();

        endpoint.register_endpoint_instance().await.unwrap();
        let instances = client.wait_for_instances().await.unwrap();
        let real_id = instances[0].id();
        for _ in 0..50 {
            if client.instance_ids_avail().contains(&real_id) {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }

        // Now override with two synthetic IDs and mark one overloaded.
        // round_robin must never select the overloaded one — that's the
        // whole point of selecting from free_ids instead of routable_ids.
        // The post-selection overload check in route() would otherwise return 529
        // one of N requests on each pass, which is the bug this PR closes
        // for non-KV selectors.
        client.override_instance_avail(vec![1, 2]);
        client.set_overloaded_instances(&[1]);

        let router = PushRouter::<u64, TestResponse>::for_test(client, RouterMode::RoundRobin)
            .await
            .unwrap();

        // Round-robin over N requests should land on worker 2 every time.
        // We use peek_next_worker for a side-effect-free probe.
        for _ in 0..6 {
            let selected = router
                .peek_next_worker()
                .expect("peek should succeed with a free worker");
            assert_eq!(
                selected, 2,
                "overloaded worker 1 must not appear in the candidate set"
            );
        }

        rt.shutdown();
    }

    /// Reports `hits` matched cache keys on one worker.
    struct StaticMultimodalCacheIndex {
        worker_id: u64,
        hits: usize,
    }

    impl crate::pipeline::network::egress::push_router::MultimodalCacheIndex
        for StaticMultimodalCacheIndex
    {
        fn workers_with_cache_key_hits(&self, _cache_keys: &[String]) -> Vec<(u64, usize)> {
            vec![(self.worker_id, self.hits)]
        }

        fn remove_worker(&self, _worker_id: u64) {}
    }

    async fn cache_router(
        namespace: &str,
        mode: RouterMode,
        hits: usize,
    ) -> (PushRouter<u64, TestResponse>, u64, Runtime) {
        use crate::pipeline::network::egress::push_router::{
            PushRouterOptions,
            test_support::{options_test_client, test_selectors},
        };
        let (client, rt) = options_test_client(namespace).await;
        let worker = client.instance_ids()[0];
        let router = PushRouter::from_client_with_options(
            client,
            mode,
            PushRouterOptions {
                selectors: Some(test_selectors()),
                multimodal_cache_indexer: Some(Arc::new(StaticMultimodalCacheIndex {
                    worker_id: worker,
                    hits,
                })),
                // Two distinct keys, one repeated: a full hit matches two.
                multimodal_cache_key_extractor: Some(Arc::new(|_| {
                    ["image-a", "image-b", "image-a"].map(String::from).to_vec()
                })),
                ..PushRouterOptions::default()
            },
        )
        .await
        .unwrap();
        (router, worker, rt)
    }

    #[tokio::test]
    async fn device_aware_full_cache_hit_selects_the_holder_without_booking() {
        let (router, worker, rt) = cache_router(
            "test_device_aware_full_cache_hit",
            RouterMode::DeviceAwareWeighted,
            2,
        )
        .await;
        let selected = router
            .select_by(RouterMode::DeviceAwareWeighted, &42)
            .unwrap();
        assert_eq!(selected.instance_id, worker);
        assert!(
            selected.permit.is_none(),
            "full cache hits book no occupancy"
        );
        assert_eq!(router.occupancy_for_test(worker), 0);
        assert_eq!(
            router.full_cache_holder(RouterMode::RoundRobin, &42, &[worker]),
            None,
            "only the device-aware mode reads the cache"
        );
        rt.shutdown();
    }

    #[tokio::test]
    async fn device_aware_partial_cache_hit_books_through_the_selector() {
        let (router, worker, rt) = cache_router(
            "test_device_aware_partial_cache_hit",
            RouterMode::DeviceAwareWeighted,
            1,
        )
        .await;
        assert_eq!(router.select_full_cache_holder(&42, &[worker]), None);
        let selected = router
            .select_by(RouterMode::DeviceAwareWeighted, &42)
            .unwrap();
        assert!(selected.permit.is_some());
        assert_eq!(router.occupancy_for_test(worker), 1);
        rt.shutdown();
    }

    #[tokio::test]
    async fn other_modes_skip_the_cache_step() {
        let (router, worker, rt) =
            cache_router("test_least_loaded_skips_cache", RouterMode::LeastLoaded, 2).await;
        assert_eq!(router.select_full_cache_holder(&42, &[worker]), None);
        let selected = router.select_by(RouterMode::LeastLoaded, &42).unwrap();
        assert!(selected.permit.is_some());
        rt.shutdown();
    }

    /// A least-loaded router answers `device_aware_weighted()` from its own counters, as on
    /// `main`, and a device-aware router answers `least_loaded()`.
    #[tokio::test]
    async fn occupancy_routers_serve_each_others_mode() {
        let (router, _worker, rt) = cache_router(
            "test_least_loaded_serves_device_aware",
            RouterMode::LeastLoaded,
            0,
        )
        .await;
        let selected = router
            .select_by(RouterMode::DeviceAwareWeighted, &42)
            .unwrap();
        assert!(selected.permit.is_some());
        rt.shutdown();

        let (router, _worker, rt) = cache_router(
            "test_device_aware_serves_least_loaded",
            RouterMode::DeviceAwareWeighted,
            0,
        )
        .await;
        let selected = router.select_by(RouterMode::LeastLoaded, &42).unwrap();
        assert!(selected.permit.is_some());
        rt.shutdown();
    }

    #[tokio::test]
    async fn device_aware_peek_returns_available_worker_select_stays_none() {
        let (router, _worker, rt) =
            cache_router("test_device_aware_peek", RouterMode::DeviceAwareWeighted, 0).await;
        assert_eq!(router.select_next_worker(), None);
        assert!(router.peek_next_worker().is_some());
        rt.shutdown();
    }
}
