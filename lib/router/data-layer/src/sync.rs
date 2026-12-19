// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_router_protocol::worker::WorkerWithDpRank;
use dynamo_state_sync_core::StateSyncHandle;
use serde::{Deserialize, Serialize};

/// Wire delta replicated between router peers over `dynamo_state_sync_core::ReplicaBus`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum DataLayerDelta {
    CustomMetric {
        worker: WorkerWithDpRank,
        name: String,
        value: f64,
        observed_at_ms: u64,
    },
    KvUsedBlocks {
        worker: WorkerWithDpRank,
        blocks: u64,
        observed_at_ms: u64,
    },
}

/// [`DataLayerDelta`] with a borrowed name, so that emitting one allocates nothing. Peers decode
/// it as `DataLayerDelta`: keep the variants, the fields and their order the same.
#[derive(Serialize)]
pub(crate) enum DataLayerDeltaRef<'a> {
    CustomMetric {
        worker: WorkerWithDpRank,
        name: &'a str,
        value: f64,
        observed_at_ms: u64,
    },
    KvUsedBlocks {
        worker: WorkerWithDpRank,
        blocks: u64,
        observed_at_ms: u64,
    },
}

/// Drop guard owning the attached `StateSyncHandle<DataLayerDelta>`.
pub struct DataLayerReplicaHandle {
    handle: StateSyncHandle<DataLayerDelta>,
}

impl DataLayerReplicaHandle {
    pub(crate) fn new(handle: StateSyncHandle<DataLayerDelta>) -> Self {
        Self { handle }
    }

    pub fn replica_id(&self) -> u64 {
        self.handle.replica_id()
    }

    pub fn close(&self) {
        self.handle.shutdown_now();
    }
}
