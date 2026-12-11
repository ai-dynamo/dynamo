// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runtime-free leaf contract for router replica state synchronization.
//!
//! Transport backends (such as `EventPlaneSubjectBus` in `dynamo-state-sync`)
//! implement [`ReplicaBus`]. Consumers attach [`StateSyncHandle`] to synchronize
//! typed msgpack events while keeping a single authoritative local copy of
//! their state.

mod batch;
mod bus;
mod handle;

#[cfg(test)]
mod tests;

pub use bytes::Bytes;

pub use batch::{BatchPolicy, BatchedStateSyncEvent, BatchedStateSyncHandle};
pub use bus::{
    AsyncReplicaPublisher, DEFAULT_CHANNEL_CAPACITY, InboundHandler, InboundItem, ReplicaBus,
    ReplicaBusError, ReplicaChannel, ReplicaEnvelope, ReplicaMessageError, ReplicaPublishError,
    ReplicaPublisher, ReplicaSubscriber, encode_msgpack_into,
};
#[cfg(any(test, feature = "testing"))]
pub use bus::{InMemoryReplicaBus, InMemoryReplicaCluster};
pub use handle::{StateSyncDriver, StateSyncEvent, StateSyncHandle};
