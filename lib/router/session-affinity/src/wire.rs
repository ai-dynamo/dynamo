// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Replication wire between session-affinity tables: one binding event per published
//! binding. Both ends are affinity tables; the mesh that carries it is a `dynamo-kv-router`
//! adapter.

use serde::{Deserialize, Serialize};

use dynamo_router_protocol::identity::RoutingPartitionId;

use crate::{AffinityTarget, AffinityVersion};

/// One replicated session binding.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AffinityBindingEvent {
    #[serde(flatten)]
    pub partition: RoutingPartitionId,
    pub session_id: String,
    pub worker_id: u64,
    pub dp_rank: Option<u32>,
    pub sequence: u64,
    pub writer_id: u64,
}

impl AffinityBindingEvent {
    /// The bound worker and optional rank this event carries.
    pub fn target(&self) -> AffinityTarget {
        AffinityTarget::new(self.worker_id, self.dp_rank)
    }

    /// The binding's replication version.
    pub fn version(&self) -> AffinityVersion {
        AffinityVersion {
            sequence: self.sequence,
            writer_id: self.writer_id,
        }
    }
}

/// Wire payload for replicated session-affinity bindings carried on `ReplicaBus`
/// (`session_affinity_events`, msgpack-named). Keep field names and types N-2 compatible.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct SessionAffinityUpdate {
    pub(crate) session_id: String,
    pub(crate) worker_id: u64,
    pub(crate) dp_rank: Option<u32>,
    pub(crate) sequence: u64,
    pub(crate) writer_id: u64,
}

impl SessionAffinityUpdate {
    pub(crate) fn target(&self) -> AffinityTarget {
        AffinityTarget::new(self.worker_id, self.dp_rank)
    }

    pub(crate) fn version(&self) -> AffinityVersion {
        AffinityVersion {
            sequence: self.sequence,
            writer_id: self.writer_id,
        }
    }
}

/// Borrowed serialization view of [`SessionAffinityUpdate`] with identical msgpack-named wire bytes.
#[derive(Serialize)]
pub(crate) struct SessionAffinityUpdateRef<'a> {
    pub(crate) session_id: &'a str,
    pub(crate) worker_id: u64,
    pub(crate) dp_rank: Option<u32>,
    pub(crate) sequence: u64,
    pub(crate) writer_id: u64,
}
