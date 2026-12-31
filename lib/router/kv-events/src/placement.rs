// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Publisher-side helpers that turn a worker's placement decision into a [`RouterEvent`].

use serde::{Deserialize, Serialize};

use crate::residency::{KvCacheGroupTag, ResidencyDomain, StorageTier};
use dynamo_router_protocol::worker::{DpRank, WorkerId, WorkerWithDpRank};

use crate::event::{BlockIdMappingUpdate, KvCacheEvent, RouterEvent};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub enum PlacementOwner {
    LocalWorker(WorkerWithDpRank),
    Shared,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub struct Placement {
    pub owner: PlacementOwner,
    pub tier: StorageTier,
    #[serde(default)]
    pub residency_domain: ResidencyDomain,
    /// Set for events of a non-main-attention KV cache group; `None` is the
    /// attention group (and every legacy publisher).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_cache_group: Option<KvCacheGroupTag>,
    /// Hash unit of a sub-block tail store: its blocks are `unit` tokens long
    /// and chain below a full block or the root. `None` for full blocks. Set
    /// only by a normalizer built with partial tails on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partial_tail_unit: Option<std::num::NonZeroU32>,
}

impl Placement {
    pub fn local_worker(worker_id: WorkerId, dp_rank: DpRank, tier: StorageTier) -> Self {
        Self {
            owner: PlacementOwner::LocalWorker(WorkerWithDpRank::new(worker_id, dp_rank)),
            tier,
            residency_domain: ResidencyDomain::Worker,
            kv_cache_group: None,
            partial_tail_unit: None,
        }
    }

    pub fn local_gpu(worker_id: WorkerId, dp_rank: DpRank) -> Self {
        Self::local_worker(worker_id, dp_rank, StorageTier::Device)
    }

    pub fn is_local_gpu(&self) -> bool {
        matches!(self.owner, PlacementOwner::LocalWorker(_)) && self.tier.is_gpu()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PlacementEvent {
    pub placement: Placement,
    pub event: KvCacheEvent,
    /// Session that triggered this store or reuse report, if provided by the engine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// Native aliases for this placement's owner and tier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_id_mapping: Option<Box<BlockIdMappingUpdate>>,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::size_of::<PlacementEvent>() <= 128);

impl PlacementEvent {
    pub fn new(placement: Placement, event: KvCacheEvent) -> Self {
        Self {
            placement,
            event,
            session_id: None,
            block_id_mapping: None,
        }
    }

    /// Routing blocks plus native alias entries: the unit of event batch limits.
    pub fn block_count(&self) -> usize {
        crate::event::event_block_count(&self.event.data, self.block_id_mapping.as_deref())
    }

    pub fn with_session_id(mut self, session_id: impl Into<String>) -> Self {
        self.session_id = Some(session_id.into());
        self
    }

    pub fn local_gpu(worker_id: WorkerId, event: KvCacheEvent) -> Self {
        Self::new(Placement::local_gpu(worker_id, event.dp_rank), event)
    }

    pub fn into_router_event(self) -> Option<RouterEvent> {
        let PlacementOwner::LocalWorker(worker) = self.placement.owner else {
            return None;
        };
        Some(self.into_router_event_for_worker(worker.worker_id))
    }

    /// Use the worker identity assigned by a publisher or attachment.
    pub fn into_router_event_for_worker(self, worker_id: WorkerId) -> RouterEvent {
        let mut event = RouterEvent::with_residency_domain(
            worker_id,
            self.event,
            self.placement.tier,
            self.placement.residency_domain,
        );
        event.session_id = self.session_id;
        event.block_id_mapping = self.block_id_mapping;
        if let Some(kv_cache_group) = self.placement.kv_cache_group {
            event = event.with_kv_cache_group(kv_cache_group);
        }
        if let Some(unit) = self.placement.partial_tail_unit {
            event = event.with_partial_tail_unit(unit);
        }
        event
    }
}
