// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The session scheduler: a router request classifier, dispatch gate and decode picker that
//! seats agent sessions by tenant tier and keeps each promised (tier, class) pair on target.
//!
//! # The path of a turn
//!
//! A turn is one request. A family is a session and its sub-agents: one seat, one place in line.
//!
//! 1. **Read** (`plugin.rs` `classify`, [`classify`], [`inputs`]). Who sent it (tenant, tier,
//!    class), its session and parent, the client's hints, and what each worker has cached.
//! 2. **Refuse at once, or take it in.** A full turn table answers 429. So does a tier that
//!    rotates its seats when a new family would wait too long to get its seat back
//!    (`scheduler/rotation_gate.rs`, [`rotation`]). Otherwise the turn joins its family and the
//!    line, books its context, and gets the time at which it is refused if it still waits
//!    (`scheduler/arrive.rs`, [`session`]).
//! 3. **Ask to go** (`scheduler/gate.rs`). The router asks for the head of each session's lane. A
//!    family with a seat goes, unless its KV or a decode slot is missing. A family without one
//!    goes when no one is ahead of it ([`fairness`]) and the seat checks pass ([`admission`]): its
//!    KV fits, its first token can be on time, and decode keeps its pace ([`forecast`],
//!    [`queue_model`]).
//! 4. **Leave** (`scheduler/progress.rs` `dispatched`). The family takes its seat when the router
//!    sends the turn.
//! 5. **Decode** ([`decode`]). The turn goes to a decode worker within that worker's limit
//!    ([`worker_limits`]), so turns with a goal and turns without one can sit apart.
//! 6. **Finish** (`scheduler/progress.rs`). First token, end, cancel or refusal. The turn is judged
//!    ([`steering`], [`metrics`]). A refused turn gets a plain 429 and keeps its place for its
//!    client's retry.
//!
//! Once a second, and after each step above, a sweep ([`scheduler::State::sweep`]) does the timed
//! work: idle seats end and seats rotate at stopping points (`scheduler/seats.rs`), limits are
//! stepped (`scheduler/limits.rs`), metrics and logs are written (`scheduler/report.rs`,
//! [`telemetry`], [`decision_log`], [`stats`]). Whenever something a held turn waits for may have
//! changed, the router is told to ask again.
//!
//! # Words
//!
//! - **Seat**: a family's right to run turns. **Let in**: the moment a family first gets one.
//! - **Lobby**: the line of sessions that wait for a seat. **Away**: refused, its place kept.
//! - **Stopping point**: a gap in which a family can give up its seat: a hinted pause, the
//!   client's own hint, or a set number of requests.
//! - **Paused**: a family that gave up its seat and may come back.
//! - **HOT**: KV of turns in flight, on the decode GPUs. **TOTAL**: KV of every seated family,
//!   GPU and DRAM.
//! - **Promised**: a (tier, class) pair with an `on_time` goal. **Filler**: the class without one,
//!   which gives way (`batch_yield`) when a promised class needs the room.
//! - **Limits on decode**: a **worker limit** is how many turns one decode worker may run; the
//!   **decode cap** holds a turn when no worker has a free slot; the **live cap** holds a new seat
//!   when the turns it would add are more than decode can run on time.
//!
//! Tier names and their number belong to the operator. Gold, silver and bronze are the example
//! policies' names.
//!
//! [`policy`] is the policy file's format, `policies/` has examples, and `README.md` explains both.

pub mod admission;
pub mod classify;
pub mod clock;
pub mod config;
pub mod decision_log;
pub mod decode;
pub mod decode_ledger;
pub mod decode_limit;
pub mod fairness;
pub mod forecast;
pub mod inputs;
pub mod metrics;
pub mod plugin;
pub mod policy;
pub mod queue_model;
pub mod rotation;
pub mod scheduler;
pub mod session;
pub mod stats;
pub mod steering;
pub mod telemetry;
#[cfg(test)]
mod tier_tests;
pub mod turnover;
pub mod wait_error;
pub mod worker_limits;

pub use clock::Clock;
pub use plugin::{Inputs, SESSION_SCHEDULER_TYPE, SessionGate, SessionScheduler};

use dynamo_kv_router::plugins::{RouterPluginRegistry, RouterPluginRegistryError};

/// A map keyed by client-supplied strings (session, tenant and request ids). The hasher is fast
/// but keyed at random per map, so a client cannot craft ids that collide
/// (FxHash has no key). These maps are only looked up, never iterated where the order could
/// change a decision, so replays stay deterministic.
pub(crate) type IdMap<K, V> = std::collections::HashMap<K, V, ahash::RandomState>;
/// [`IdMap`] as a set.
pub(crate) type IdSet<K> = std::collections::HashSet<K, ahash::RandomState>;

/// Register the session scheduler's plugin types under `session-scheduler`.
pub fn register(registry: &mut RouterPluginRegistry) -> Result<(), RouterPluginRegistryError> {
    // The classifier fills the slot with what the decode picker shares with it.
    let slot = decode::PoolSlot::default();
    plugin::register_classifier(registry, slot.clone())?;
    decode::register_picker(registry, slot)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::hash::BuildHasher;

    use super::{IdMap, IdSet};

    /// Maps keyed by client ids hash with a random key per map: the same id
    /// hashes differently in two maps, so no id set collides in every router.
    #[test]
    fn id_maps_are_keyed_at_random() {
        let a = IdMap::<String, ()>::default();
        let b = IdMap::<String, ()>::default();
        let c = IdSet::<String>::default();
        fn h(s: &impl BuildHasher) -> u64 {
            s.hash_one("session-1")
        }
        assert_ne!(h(a.hasher()), h(b.hasher()));
        assert_ne!(h(a.hasher()), h(c.hasher()));
    }
}
