// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Velo stream opening handshake, worker association and cancellation.

use crate::{EndpointInstanceId, tombstones::InstanceTombstones};
use dynamo_transports::velo::ResponseTransport;
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    sync::atomic::{AtomicBool, Ordering},
};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;
use velo::{
    InstanceId,
    streaming::{StreamAnchorHandle, StreamController, control::StreamOpenTicket},
};

pub const TRANSPORT_NAME: &str = "velo_response";

/// A worker reports a version mismatch over the stream it opens, so later
/// versions must keep `ResponseAddress`'s `version`, `peer_id`,
/// `peer_address`, `anchor` and `ticket` decodable.
pub const VERSION: u32 = 4;

/// The frontend's response endpoint, carried in every request.
#[derive(Serialize, Deserialize)]
pub struct ResponseAddress<'a> {
    pub version: u32,
    pub transport: ResponseTransport,
    pub peer_id: InstanceId,
    /// Base64 of the frontend's `WorkerAddress`, decoded only for a frontend
    /// the worker has not prepared.
    pub peer_address: &'a str,
    pub anchor: StreamAnchorHandle,
    pub ticket: StreamOpenTicket,
}

struct Registration {
    controller: StreamController,
    done: CancellationToken,
    instance: Option<EndpointInstanceId>,
}

impl Registration {
    fn cancel(&self) {
        self.done.cancel();
        self.controller.cancel();
    }
}

#[derive(Default)]
struct Registrations {
    requests: HashMap<Uuid, Registration>,
    /// Requests still waiting for their prologue. As on TCP, a request leaves
    /// this index when its prologue arrives, so worker removal lets it drain.
    instance_requests: HashMap<EndpointInstanceId, HashSet<Uuid>>,
    tombstones: InstanceTombstones,
}

impl Registrations {
    /// Unlinks an established request from its instance. Returns false when a
    /// cancellation already removed it.
    fn accept(&mut self, id: Uuid) -> bool {
        let Some(registration) = self.requests.get_mut(&id) else {
            return false;
        };
        if let Some(instance) = registration.instance.take()
            && let Some(ids) = self.instance_requests.get_mut(&instance)
        {
            ids.remove(&id);
            if ids.is_empty() {
                self.instance_requests.remove(&instance);
            }
        }
        true
    }

    fn take(&mut self, id: Uuid) -> Option<Registration> {
        let registration = self.requests.remove(&id)?;
        if let Some(instance) = &registration.instance
            && let Some(ids) = self.instance_requests.get_mut(instance)
        {
            ids.remove(&id);
            if ids.is_empty() {
                self.instance_requests.remove(instance);
            }
        }
        Some(registration)
    }
}

/// Tracks live streams and the subset still awaiting the worker prologue.
/// Never notify a controller while holding the registration lock.
#[derive(Default)]
pub struct ResponseRegistrations {
    state: parking_lot::Mutex<Registrations>,
    closing: AtomicBool,
}
impl ResponseRegistrations {
    pub fn is_empty(&self) -> bool {
        self.state.lock().requests.is_empty()
    }

    pub fn completion(&self, id: Uuid) -> Option<CancellationToken> {
        self.state.lock().requests.get(&id).map(|r| r.done.clone())
    }

    pub fn insert(
        &self,
        id: Uuid,
        controller: StreamController,
        done: CancellationToken,
    ) -> anyhow::Result<()> {
        let mut state = self.state.lock();
        anyhow::ensure!(!self.is_closing(), "Velo response service is shut down");
        state.requests.insert(
            id,
            Registration {
                controller,
                done,
                instance: None,
            },
        );
        Ok(())
    }

    pub fn accept(&self, id: Uuid) -> bool {
        self.state.lock().accept(id)
    }

    pub fn is_closing(&self) -> bool {
        self.closing.load(Ordering::Acquire)
    }

    /// Reject new registrations before draining the existing ones. Insert
    /// checks this flag under the same lock that detaches the live requests.
    pub fn close(&self) {
        self.closing.store(true, Ordering::Release);
        let requests = {
            let mut state = self.state.lock();
            state.instance_requests.clear();
            std::mem::take(&mut state.requests)
        };
        for registration in requests.into_values() {
            registration.cancel();
        }
    }

    pub fn complete(&self, id: Uuid) {
        let registration = self.state.lock().take(id);
        if let Some(registration) = registration {
            registration.done.cancel();
        }
    }

    pub fn associate_instance(&self, id: Uuid, instance: &EndpointInstanceId) -> bool {
        let mut state = self.state.lock();
        if state.tombstones.contains(instance) {
            let registration = state.take(id);
            drop(state);
            if let Some(registration) = registration {
                registration.cancel();
            }
            return false;
        }
        if let Some(request) = state.requests.get_mut(&id) {
            debug_assert!(request.instance.is_none(), "registration associated twice");
            request.instance = Some(instance.clone());
            state
                .instance_requests
                .entry(instance.clone())
                .or_default()
                .insert(id);
        }
        true
    }

    pub fn cancel_response(&self, id: Uuid) {
        let registration = self.state.lock().take(id);
        if let Some(registration) = registration {
            registration.cancel();
        }
    }

    pub fn cancel_instance_streams(&self, instance: &EndpointInstanceId) -> usize {
        let registrations = {
            let mut state = self.state.lock();
            state.tombstones.insert(instance);
            let ids = state.instance_requests.remove(instance).unwrap_or_default();
            ids.into_iter()
                .filter_map(|id| state.requests.remove(&id))
                .collect::<Vec<_>>()
        };
        for registration in &registrations {
            registration.cancel();
        }
        registrations.len()
    }

    pub fn clear_instance_tombstone(&self, instance: &EndpointInstanceId) {
        self.state.lock().tombstones.remove(instance);
    }
}
