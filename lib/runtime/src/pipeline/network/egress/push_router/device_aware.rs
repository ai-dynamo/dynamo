// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use super::{PushRouter, RouterMode, occupancy::OccupancyPermit};
use crate::{
    component::{DeviceType, Instance},
    engine::Data,
    pipeline::{ManyOut, SingleIn},
    protocols::maybe_error::MaybeError,
    routing_policy::{
        OccupancyReservation, RouteCandidate, RouteContext, RouteDevice, RouteTarget,
    },
};

struct DeviceAwareCandidates {
    candidates: Vec<RouteCandidate>,
    context: RouteContext,
    embedding_cache_hit: bool,
    request_cache_keys: usize,
}

/// A DeviceAware policy decision whose optional occupancy booking is owned by
/// the caller's request lifecycle.
pub struct DeviceAwareSelection {
    worker_id: u64,
    candidate_count: usize,
    load: u64,
    is_cpu: bool,
    embedding_cache_hit: bool,
    request_cache_keys: usize,
    reservation: Option<OccupancyReservation>,
}

impl DeviceAwareSelection {
    pub fn worker_id(&self) -> u64 {
        self.worker_id
    }

    pub fn candidate_count(&self) -> usize {
        self.candidate_count
    }

    pub fn load(&self) -> u64 {
        self.load
    }

    pub fn is_cpu(&self) -> bool {
        self.is_cpu
    }

    pub fn embedding_cache_hit(&self) -> bool {
        self.embedding_cache_hit
    }

    pub fn request_cache_keys(&self) -> usize {
        self.request_cache_keys
    }

    pub fn into_reservation(self) -> Option<OccupancyReservation> {
        self.reservation
    }
}

impl<T, U> PushRouter<T, U>
where
    T: Data + Serialize,
    U: Data + for<'de> Deserialize<'de> + MaybeError,
{
    /// Select a DeviceAware worker while leaving request-lifecycle cleanup to
    /// the routing host. Request and device metadata is prepared before the
    /// occupancy admission lock is acquired. Without a request, selection
    /// weighs device types only, with no multimodal cache hits.
    pub fn select_device_aware_and_reserve(
        &self,
        request: Option<&T>,
        pinned_worker: Option<u64>,
    ) -> anyhow::Result<DeviceAwareSelection> {
        anyhow::ensure!(
            self.router_mode == RouterMode::DeviceAwareWeighted,
            "{:?} routing is not DeviceAwareWeighted",
            self.router_mode
        );

        let state = self.occupancy_state()?;
        if let Some(worker_id) = pinned_worker {
            self.ensure_routable(worker_id)?;
            let selection = self.device_aware_candidates(request, &[worker_id]);
            let is_cpu = selection
                .candidates
                .first()
                .is_some_and(|candidate| candidate.device == RouteDevice::Cpu);
            let reservation = state.reserve(worker_id);
            let load = reservation.load();
            return Ok(DeviceAwareSelection {
                worker_id,
                candidate_count: 1,
                load,
                is_cpu,
                embedding_cache_hit: selection.embedding_cache_hit,
                request_cache_keys: selection.request_cache_keys,
                reservation: Some(reservation),
            });
        }

        let routing_instances = self.client.routing_instances();
        let instance_ids = routing_instances.free_ids();
        if instance_ids.is_empty() {
            return Err(self.empty_free_pool_error(&routing_instances));
        }
        let selection = self.device_aware_candidates(request, instance_ids);
        let (decision, counter) = state
            .select_and_admit_device_aware(&selection.candidates, selection.context)
            .ok_or_else(|| self.empty_free_pool_error(&routing_instances))?;
        let worker_id = decision.target.worker_id;
        let is_cpu = selection.candidates.iter().any(|candidate| {
            candidate.target.worker_id == worker_id && candidate.device == RouteDevice::Cpu
        });
        let reservation = counter
            .map(|counter| OccupancyReservation::from_counter(state.clone(), worker_id, counter));

        Ok(DeviceAwareSelection {
            worker_id,
            candidate_count: selection.candidates.len(),
            load: state.load(worker_id),
            is_cpu,
            embedding_cache_hit: selection.embedding_cache_hit,
            request_cache_keys: selection.request_cache_keys,
            reservation,
        })
    }

    /// Issue a request using device-aware weighted routing.
    ///
    /// Instances are partitioned by device type (CPU vs non-CPU), then the router
    /// applies a budget policy and selects the least-loaded instance within the
    /// chosen group.
    ///
    /// If only one device class exists (all CPU or all non-CPU), this naturally
    /// degenerates to least-loaded routing over the available instances.
    pub async fn device_aware_weighted(&self, request: SingleIn<T>) -> anyhow::Result<ManyOut<U>> {
        self.device_aware_weighted_prepared(request, |_, _| Ok(()))
            .await
            .map(|(_, stream)| stream)
    }

    pub(super) async fn device_aware_weighted_prepared<M, F>(
        &self,
        request: SingleIn<T>,
        prepare: F,
    ) -> anyhow::Result<(M, ManyOut<U>)>
    where
        F: FnOnce(&mut T, &Instance) -> anyhow::Result<M>,
    {
        let state = self.occupancy_state()?;
        let routing_instances = self.client.routing_instances();
        let instance_ids = routing_instances.free_ids();

        if instance_ids.is_empty() {
            return Err(self.empty_free_pool_error(&routing_instances));
        }

        // Apply a unified policy for all endpoints.
        let endpoint_id = self.client.endpoint.id();

        let selection = self.device_aware_candidates(Some(request.content()), instance_ids);

        // Only full cache hits bypass weighted accounting; partial hits still follow the
        // device-aware ratio because some image encoding remains for this request.
        let (decision, counter) = state
            .select_and_admit_device_aware(&selection.candidates, selection.context)
            .ok_or_else(|| self.empty_free_pool_error(&routing_instances))?;
        let instance_id = decision.target.worker_id;
        let permit = counter
            .map(|counter| OccupancyPermit::from_counter(state.clone(), instance_id, counter));
        let is_cpu = selection.candidates.iter().any(|candidate| {
            candidate.target.worker_id == instance_id && candidate.device == RouteDevice::Cpu
        });
        tracing::info!(
            router_mode = "device-aware-weighted",
            worker_id = instance_id,
            candidate_count = selection.candidates.len(),
            load = state.load(instance_id),
            endpoint = %endpoint_id,
            is_cpu,
            embedding_cache_hit = selection.embedding_cache_hit,
            request_cache_keys = selection.request_cache_keys,
            "Selected worker"
        );

        self.dispatch_selected(instance_id, request, permit, prepare)
            .await
    }

    pub(super) fn peek_device_aware(&self, instance_ids: &[u64]) -> Option<u64> {
        let state = self.occupancy_state.as_deref()?;
        let device_type_map: HashMap<u64, Option<DeviceType>> = self
            .client
            .instances()
            .iter()
            .map(|instance| (instance.instance_id, instance.device_type.clone()))
            .collect();
        let cuda_to_cpu_ratio = std::env::var("DYN_ENCODER_CUDA_TO_CPU_RATIO")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|value| *value >= 1)
            .unwrap_or(8);
        let candidates = instance_ids
            .iter()
            .map(|worker_id| RouteCandidate {
                target: RouteTarget::worker(*worker_id),
                device: if matches!(device_type_map.get(worker_id), Some(Some(DeviceType::Cpu))) {
                    RouteDevice::Cpu
                } else {
                    RouteDevice::Accelerator
                },
                cache_hits: 0,
            })
            .collect::<Vec<_>>();
        state
            .peek_device_aware(
                &candidates,
                RouteContext {
                    required_cache_hits: 0,
                    non_cpu_to_cpu_ratio: cuda_to_cpu_ratio,
                },
            )
            .map(|decision| decision.target.worker_id)
    }

    pub(super) fn select_device_aware_exact(
        &self,
        request: &T,
    ) -> anyhow::Result<(u64, Option<OccupancyPermit>)> {
        let state = self.occupancy_state()?;
        let routing_instances = self.client.routing_instances();
        let instance_ids = routing_instances.free_ids();
        if instance_ids.is_empty() {
            return Err(self.empty_free_pool_error(&routing_instances));
        }
        let selection = self.device_aware_candidates(Some(request), instance_ids);
        let (decision, counter) = state
            .select_and_admit_device_aware(&selection.candidates, selection.context)
            .ok_or_else(|| self.empty_free_pool_error(&routing_instances))?;
        let instance_id = decision.target.worker_id;
        let permit =
            counter.map(|counter| OccupancyPermit::from_counter(state, instance_id, counter));
        Ok((instance_id, permit))
    }

    fn device_aware_candidates(
        &self,
        request: Option<&T>,
        instance_ids: &[u64],
    ) -> DeviceAwareCandidates {
        let device_type_map = self
            .client
            .instances()
            .iter()
            .map(|instance| {
                let device = if matches!(instance.device_type, Some(DeviceType::Cpu)) {
                    RouteDevice::Cpu
                } else {
                    RouteDevice::Accelerator
                };
                (instance.instance_id, device)
            })
            .collect::<HashMap<_, _>>();
        let cuda_to_cpu_ratio = std::env::var("DYN_ENCODER_CUDA_TO_CPU_RATIO")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|value| *value >= 1)
            .unwrap_or(8);

        let (request_cache_keys, cache_matched_candidates) =
            if let (Some(request), Some(indexer), Some(extractor)) = (
                request,
                self.multimodal_cache_indexer.as_ref(),
                self.multimodal_cache_key_extractor.as_ref(),
            ) {
                let request_cache_keys = extractor(request);
                let matched = if request_cache_keys.is_empty() {
                    Vec::new()
                } else {
                    let mut matched = indexer.workers_with_cache_key_hits(&request_cache_keys);
                    matched.retain(|(id, _)| instance_ids.contains(id));
                    matched
                };
                (request_cache_keys, matched)
            } else {
                (Vec::new(), Vec::new())
            };

        let embedding_cache_hit = !cache_matched_candidates.is_empty();
        let cache_hits = cache_matched_candidates
            .into_iter()
            .collect::<HashMap<_, _>>();
        let request_cache_key_count = request_cache_keys
            .iter()
            .collect::<std::collections::HashSet<_>>()
            .len();
        let candidates = instance_ids
            .iter()
            .map(|worker_id| RouteCandidate {
                target: RouteTarget::worker(*worker_id),
                device: device_type_map.get(worker_id).copied().unwrap_or_default(),
                cache_hits: cache_hits.get(worker_id).copied().unwrap_or_default(),
            })
            .collect::<Vec<_>>();

        DeviceAwareCandidates {
            candidates,
            context: RouteContext {
                required_cache_hits: request_cache_key_count,
                non_cpu_to_cpu_ratio: cuda_to_cpu_ratio,
            },
            embedding_cache_hit,
            request_cache_keys: request_cache_keys.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{
        DistributedRuntime, Runtime,
        distributed::DistributedConfig,
        pipeline::network::egress::push_router::{
            MultimodalCacheIndex, PushRouterOptions, test_support::TestResponse,
        },
    };

    struct StaticMultimodalCacheIndex {
        worker_id: u64,
    }

    impl MultimodalCacheIndex for StaticMultimodalCacheIndex {
        fn workers_with_cache_key_hits(&self, cache_keys: &[String]) -> Vec<(u64, usize)> {
            vec![(self.worker_id, cache_keys.len())]
        }

        fn remove_worker(&self, _worker_id: u64) {}
    }

    #[tokio::test]
    async fn device_aware_weighted_peek_returns_available_worker_select_stays_none() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt
            .namespace("test_device_aware_router".to_string())
            .unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();

        endpoint.register_endpoint_instance().await.unwrap();
        client.wait_for_instances().await.unwrap();

        let router =
            PushRouter::<u64, TestResponse>::from_client(client, RouterMode::DeviceAwareWeighted)
                .await
                .unwrap();

        // DeviceAwareWeighted degenerates to least-loaded for peek (device-class
        // partitioning happens at dispatch); select_next_worker stays None.
        assert_eq!(router.select_next_worker(), None);
        assert!(
            router.peek_next_worker().is_some(),
            "DeviceAwareWeighted peek must return the available worker for disagg bootstrap"
        );

        rt.shutdown();
    }

    #[tokio::test]
    async fn device_aware_exact_selection_preserves_full_multimodal_cache_hit() {
        let rt = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let ns = drt
            .namespace("test_device_aware_affinity_cache".to_string())
            .unwrap();
        let component = ns.component("test_component".to_string()).unwrap();
        let endpoint = component.endpoint("test_endpoint".to_string());
        let client = endpoint.client().await.unwrap();
        endpoint.register_endpoint_instance().await.unwrap();
        let cache_worker = client.wait_for_instances().await.unwrap()[0].id();

        let router = PushRouter::<u64, TestResponse>::from_client_with_options(
            client,
            RouterMode::DeviceAwareWeighted,
            PushRouterOptions {
                multimodal_cache_indexer: Some(Arc::new(StaticMultimodalCacheIndex {
                    worker_id: cache_worker,
                })),
                multimodal_cache_key_extractor: Some(Arc::new(|_| vec!["image-key".to_string()])),
                ..PushRouterOptions::default()
            },
        )
        .await
        .unwrap();

        let selection = router
            .select_device_aware_and_reserve(Some(&42), None)
            .unwrap();
        assert_eq!(selection.worker_id(), cache_worker);
        assert!(
            selection.into_reservation().is_none(),
            "full cache hits bypass occupancy charging"
        );

        let selection = router.select_device_aware_and_reserve(None, None).unwrap();
        assert!(
            selection.into_reservation().is_some(),
            "without a request there are no cache hits, so occupancy is charged"
        );

        rt.shutdown();
    }
}
