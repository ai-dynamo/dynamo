// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use dynamo_router_protocol::WorkerType;
use dynamo_router_protocol::columns::WorkerInfo;

type DecodePoolReader = Arc<dyn Fn() -> Option<DecodePoolCapacity> + Send + Sync>;

/// Cached discovery inputs for one router. Workers appear and disappear as the
/// host processes registration updates; this does not probe worker health.
#[derive(Clone)]
pub struct RequestClassifierContext {
    block_size: Arc<AtomicU32>,
    workers: Arc<dyn Fn() -> Vec<WorkerInfo> + Send + Sync>,
    serving_role: WorkerType,
    decode_pool: Option<DecodePoolReader>,
    decode_pool_changes: Option<Arc<dyn Fn(super::DispatchRecheck) + Send + Sync>>,
}

/// The decode pool behind a disaggregated prefill hop, as the prefill classifier sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodePoolCapacity {
    live_workers: usize,
    kv_capacity_tokens: u64,
}

impl DecodePoolCapacity {
    pub fn new(live_workers: usize, kv_capacity_tokens: u64) -> Self {
        Self {
            live_workers,
            kv_capacity_tokens,
        }
    }

    /// Live decode ranks.
    pub fn live_workers(&self) -> usize {
        self.live_workers
    }

    /// Total KV capacity of the decode ranks that report one, in tokens. In tokens so the
    /// decode pool's own block size never has to reach the prefill classifier.
    pub fn kv_capacity_tokens(&self) -> u64 {
        self.kv_capacity_tokens
    }
}

impl RequestClassifierContext {
    /// The callback must return cached state without blocking I/O.
    pub fn new(
        block_size: u32,
        workers: impl Fn() -> Vec<WorkerInfo> + Send + Sync + 'static,
    ) -> Self {
        Self::with_shared_block_size(Arc::new(AtomicU32::new(block_size)), workers)
    }

    /// The host's constructor: see `host::request_classifier_context`.
    pub(crate) fn with_shared_block_size(
        block_size: Arc<AtomicU32>,
        workers: impl Fn() -> Vec<WorkerInfo> + Send + Sync + 'static,
    ) -> Self {
        Self {
            block_size,
            workers: Arc::new(workers),
            serving_role: WorkerType::Aggregated,
            decode_pool: None,
            decode_pool_changes: None,
        }
    }

    /// The host's constructor for a prefill hop: see `host::prefill_request_classifier_context`.
    pub(crate) fn for_prefill(
        mut self,
        decode_pool: impl Fn() -> Option<DecodePoolCapacity> + Send + Sync + 'static,
    ) -> Self {
        self.serving_role = WorkerType::Prefill;
        self.decode_pool = Some(Arc::new(decode_pool));
        self
    }

    pub(crate) fn with_decode_pool_changes(
        mut self,
        subscribe: impl Fn(super::DispatchRecheck) + Send + Sync + 'static,
    ) -> Self {
        self.decode_pool_changes = Some(Arc::new(subscribe));
        self
    }

    /// Register a notification when the decode pool's capacity changes. Clear any cached
    /// capacity before waking the gate, so its next check reads the changed pool.
    pub fn on_decode_pool_change(&self, recheck: super::DispatchRecheck) {
        if let Some(subscribe) = &self.decode_pool_changes {
            subscribe(recheck);
        }
    }

    /// The KV block size of the workers this context reports. A host that keeps one
    /// classifier while its worker pool is rebuilt changes it, so read it where it is used,
    /// not once when the classifier is built.
    pub fn block_size(&self) -> u32 {
        self.block_size.load(Ordering::Acquire)
    }

    pub fn workers(&self) -> Vec<WorkerInfo> {
        (self.workers)()
    }

    /// The role of the workers this context reports. `Prefill` on the prefill hop of a
    /// disaggregated deployment, where a request's decode runs on another pool;
    /// `Aggregated` otherwise.
    pub fn serving_role(&self) -> WorkerType {
        self.serving_role
    }

    /// The decode pool a prefill hop hands its requests to, read now. `None` outside a prefill
    /// hop, and on one whose decode pool reports no worker configuration yet.
    pub fn decode_pool(&self) -> Option<DecodePoolCapacity> {
        self.decode_pool.as_ref().and_then(|read| read())
    }
}

impl std::fmt::Debug for RequestClassifierContext {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RequestClassifierContext")
            .field("block_size", &self.block_size())
            .field("serving_role", &self.serving_role)
            .finish_non_exhaustive()
    }
}
