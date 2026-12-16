// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One connection to one engine.

use async_trait::async_trait;
use parking_lot::Mutex;

use super::entry::Entry;
use crate::error::DynamoError;

/// One connection to one engine. A plugin returns it from
/// [`connect`](super::EnginePlugin::connect).
#[async_trait]
pub trait EngineConnection: Send + Sync + 'static {
    /// What the engine serves. The list is for the life of the connection. It can be empty,
    /// for a follower node. Two entries of one connection have different endpoint names.
    ///
    /// The host calls it one time, after `connect`. An [`Entry`] holds parts that cannot be
    /// copied, so a second call can give an empty list. [`EntryList`] does this for a plugin.
    fn entries(&self) -> Vec<Entry>;

    /// Resolves when the connection ends, or when what `connect` reported can be stale, for
    /// example when the engine started again. It is for the whole engine. The host then
    /// withdraws each entry and calls [`close`](Self::close). The direct host connects again; the
    /// sidecar host ends its process, and its supervisor starts it again. The default never
    /// resolves.
    ///
    /// - It reports each loss after `connect` returns, also a loss before the host calls it.
    ///   Keep the loss as state, for example in a `CancellationToken`, not as an event that a
    ///   late call misses.
    /// - Each call after the loss resolves at once with the same error.
    /// - The host drops the future when it stops for a different reason, so it must be cancel
    ///   safe. Do not release a resource in it.
    async fn lost(&self) -> DynamoError {
        std::future::pending().await
    }

    /// Close the client. It does not stop the engine. The host calls it after a loss and when
    /// the host stops, with a time limit. The host ends each open call before it calls `close`:
    /// an item that the stream of a call gives after that, such as an error of the closed
    /// client, does not reach the client.
    /// A second call does nothing.
    async fn close(&self);
}

/// Holds the entries of a connection until the host takes them.
#[derive(Default)]
pub struct EntryList(Mutex<Vec<Entry>>);

impl EntryList {
    pub fn new(entries: Vec<Entry>) -> Self {
        Self(Mutex::new(entries))
    }

    /// The entries, one time. A later call gives an empty list.
    pub fn take(&self) -> Vec<Entry> {
        std::mem::take(&mut *self.0.lock())
    }
}
