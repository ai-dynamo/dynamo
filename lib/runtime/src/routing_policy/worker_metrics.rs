// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Experimental endpoint-scoped lock-free store for keyed per-worker scalar metrics.

use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

use dashmap::DashMap;

use crate::component::Endpoint;
use crate::traits::DistributedRuntimeProvider;

/// Whether the experimental worker-metrics store and `WORKER_METRICS` routing input are enabled.
pub fn worker_metrics_enabled() -> bool {
    dynamo_truthy::env_is_truthy(dynamo_env_names::router::DYN_ENABLE_EXPERIMENTAL_WORKER_METRICS)
}

/// Lock-free per-endpoint store of keyed `u64` worker metrics.
#[derive(Debug, Default)]
pub struct WorkerMetricsStore {
    /// Keyed by metric name first so reads borrow `&str` without allocating.
    metrics: DashMap<String, DashMap<u64, Arc<AtomicU64>>>,
}

impl WorkerMetricsStore {
    /// Register a live atomic reading for `worker_id` under `name`.
    pub fn register(&self, worker_id: u64, name: impl Into<String>, handle: Arc<AtomicU64>) {
        self.metrics
            .entry(name.into())
            .or_default()
            .insert(worker_id, handle);
    }

    /// Remove all metric entries for `worker_id`.
    pub fn remove_worker(&self, worker_id: u64) {
        for entry in self.metrics.iter() {
            entry.value().remove(&worker_id);
        }
    }

    /// Read the latest value for `(worker_id, key)`, if present.
    pub fn get(&self, worker_id: u64, key: &str) -> Option<u64> {
        self.metrics
            .get(key)?
            .get(&worker_id)
            .map(|handle| handle.load(Ordering::Relaxed))
    }
}

/// Get or create the shared [`WorkerMetricsStore`] for an endpoint.
pub async fn get_or_create_worker_metrics_store(endpoint: &Endpoint) -> Arc<WorkerMetricsStore> {
    let drt = endpoint.drt();
    let registry = drt.worker_metrics_stores();
    let mut registry = registry.lock().await;

    if let Some(weak) = registry.get(endpoint) {
        if let Some(store) = weak.upgrade() {
            return store;
        }
        registry.remove(endpoint);
    }

    let store = Arc::new(WorkerMetricsStore::default());
    registry.insert(endpoint.clone(), Arc::downgrade(&store));
    store
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn register_get_and_remove_worker() {
        let store = WorkerMetricsStore::default();
        let live = Arc::new(AtomicU64::new(42));
        store.register(1, "estimated_finish_ms", live.clone());
        store.register(2, "estimated_finish_ms", Arc::new(AtomicU64::new(10)));

        assert_eq!(store.get(1, "estimated_finish_ms"), Some(42));
        assert_eq!(store.get(2, "estimated_finish_ms"), Some(10));
        assert_eq!(store.get(1, "unknown"), None);

        live.store(99, Ordering::Relaxed);
        assert_eq!(store.get(1, "estimated_finish_ms"), Some(99));

        store.remove_worker(1);
        assert_eq!(store.get(1, "estimated_finish_ms"), None);
        assert_eq!(store.get(2, "estimated_finish_ms"), Some(10));
    }
}
