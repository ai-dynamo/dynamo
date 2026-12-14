// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Session bindings in, constraints out: the Dynamo router's session affinity stage.
//!
//! Session affinity: pin a session id to the worker (and optionally the DP
//! rank) that served it, for as long as requests keep arriving within the TTL.
//!
//! [`SessionAffinity`] is the table. A host acquires a session before
//! selecting a worker: a new session yields an [`AffinityInitialization`] the
//! host commits with the worker it dispatched to; a bound session yields the
//! target and an [`AffinityLease`] that keeps the binding alive until the
//! response stream ends. Bindings are versioned so replicas can exchange them
//! through an [`AffinityReplicaSink`]; the transport is the host's.

use std::pin::Pin;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, Weak};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use dashmap::{DashMap, mapref::entry::Entry};
use dynamo_router_protocol::worker::{DpRank, WorkerId, WorkerWithDpRank};
use dynamo_state_sync_core::{ReplicaBus, ReplicaBusError, StateSyncEvent, StateSyncHandle};
use serde::{Deserialize, Serialize};
use tokio::sync::Notify;
use tokio::sync::futures::OwnedNotified;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use xxhash_rust::xxh3;

pub mod host;
mod wire;

pub use wire::AffinityBindingEvent;

/// A worker affinity target that may apply to every data-parallel rank of a worker.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct WorkerAffinityTarget {
    pub worker_id: WorkerId,
    pub dp_rank: Option<DpRank>,
}

impl WorkerAffinityTarget {
    pub fn new(worker_id: WorkerId, dp_rank: Option<DpRank>) -> Self {
        Self { worker_id, dp_rank }
    }

    /// Whether `worker` is this target; a target without a rank matches every rank.
    pub fn matches(&self, worker: WorkerWithDpRank) -> bool {
        self.worker_id == worker.worker_id
            && self.dp_rank.is_none_or(|dp_rank| dp_rank == worker.dp_rank)
    }
}

impl From<WorkerWithDpRank> for WorkerAffinityTarget {
    fn from(worker: WorkerWithDpRank) -> Self {
        Self::new(worker.worker_id, Some(worker.dp_rank))
    }
}

/// The stage's own name for the target a session binds to.
pub type AffinityTarget = WorkerAffinityTarget;

pub const MAX_SESSION_AFFINITY_TTL_SECS: u64 = 31_536_000;
pub const MAX_SESSION_AFFINITY_ENTRIES: usize = 131_072;
pub const MAX_SESSION_AFFINITY_ID_BYTES: usize = 256;

/// The native binding key shared by the subagents of one parent session.
///
/// Hosts namespace the parent id before calling this helper. The parent keeps
/// its own session key. The reserved prefix separates group keys from HTTP
/// session ids, and hashing keeps the key within the native id-size limit.
pub fn subagent_group_affinity_id(parent_session_id: &str) -> String {
    let digest = blake3::hash(parent_session_id.as_bytes());
    format!("\u{1}sg:{}", digest.to_hex())
}

/// How a bound session treats a dispatch that landed elsewhere.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SessionAffinityMode {
    /// The binding is exact: dispatching to another worker or rank is an error.
    #[default]
    Hard,
    /// The binding follows the dispatch: the session rebinds to where it ran.
    Soft,
}

impl std::str::FromStr for SessionAffinityMode {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "hard" => Ok(Self::Hard),
            "soft" => Ok(Self::Soft),
            _ => Err(format!(
                "invalid session affinity mode {value:?}; expected 'hard' or 'soft'"
            )),
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum AffinityError {
    #[error("{0}")]
    InvalidArgument(String),
    #[error("{0}")]
    ResourceExhausted(String),
    #[error("session affinity table dropped")]
    Dropped,
}

/// Ordering for replicated bindings: higher wins, ties broken by writer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct AffinityVersion {
    pub sequence: u64,
    pub writer_id: u64,
}

/// Receives every binding this table publishes for its replicas.
pub trait AffinityReplicaSink: Send + Sync {
    fn publish(&self, session_id: &str, target: AffinityTarget, version: AffinityVersion);
}

use crate::wire::{SessionAffinityUpdate, SessionAffinityUpdateRef};

/// Owns the [`StateSyncHandle`] attached to a [`SessionAffinity`] table.
pub struct SessionAffinityReplicaHandle {
    handle: StateSyncHandle<SessionAffinityUpdate>,
}

impl SessionAffinityReplicaHandle {
    pub fn shutdown_now(&self) {
        self.handle.shutdown_now();
    }
}

impl Drop for SessionAffinityReplicaHandle {
    fn drop(&mut self) {
        self.shutdown_now();
    }
}

struct HandleAffinitySink {
    handle: StateSyncHandle<SessionAffinityUpdate>,
}

impl AffinityReplicaSink for HandleAffinitySink {
    fn publish(&self, session_id: &str, target: AffinityTarget, version: AffinityVersion) {
        let update = SessionAffinityUpdateRef {
            session_id,
            worker_id: target.worker_id,
            dp_rank: target.dp_rank,
            sequence: version.sequence,
            writer_id: version.writer_id,
        };
        if let Err(error) = self.handle.try_emit_ref(&update) {
            tracing::trace!(
                worker_id = target.worker_id,
                dp_rank = ?target.dp_rank,
                %error,
                "dropping best-effort session affinity update"
            );
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplicaApplyOutcome {
    Inserted,
    Refreshed,
    ReplacedExpired,
    ReplacedNewer,
    IgnoredInitializing,
    IgnoredConflict,
    /// A binding recovered from a worker had already been idle for the TTL or longer.
    IgnoredExpired,
    RejectedSessionId,
    RejectedCapacity,
}

/// Local affinity key. Colliding hashes share a binding; the wire ID stays a string.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct SessionKey(u64);

impl SessionKey {
    #[inline]
    fn new(session_id: &str) -> Self {
        Self(xxh3::xxh3_64(session_id.as_bytes()))
    }
}

enum AffinityEntry {
    Initializing {
        revision: u64,
        notify: Arc<Notify>,
        /// A replica update for this session was ignored while it initialized: a peer
        /// bound it concurrently, with a version this initialization did not see.
        replica_ignored: bool,
    },
    Bound {
        target: AffinityTarget,
        revision: u64,
        version: AffinityVersion,
        active_leases: usize,
        idle_deadline: Instant,
    },
}

/// How a table binds sessions; see [`SessionAffinityMode`] for the
/// dispatch-time semantics of `mode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionAffinityConfig {
    pub ttl: Duration,
    pub mode: SessionAffinityMode,
    pub max_entries: usize,
    pub max_session_id_bytes: usize,
}

impl SessionAffinityConfig {
    pub fn new(ttl: Duration) -> Self {
        Self {
            ttl,
            mode: SessionAffinityMode::default(),
            max_entries: MAX_SESSION_AFFINITY_ENTRIES,
            max_session_id_bytes: MAX_SESSION_AFFINITY_ID_BYTES,
        }
    }

    pub fn with_mode(mut self, mode: SessionAffinityMode) -> Self {
        self.mode = mode;
        self
    }
}

struct ManualClock {
    now: Instant,
    next_reap: Instant,
}

struct Inner {
    manual_now: Option<std::sync::Mutex<ManualClock>>,
    entries: DashMap<SessionKey, AffinityEntry>,
    ttl: Duration,
    mode: SessionAffinityMode,
    max_entries: usize,
    max_session_id_bytes: usize,
    entry_count: AtomicUsize,
    next_revision: AtomicU64,
    next_sequence: AtomicU64,
    cancel: CancellationToken,
    replica: OnceLock<(u64, Arc<dyn AffinityReplicaSink>)>,
    #[cfg(any(test, feature = "testing"))]
    reaper_started: Arc<Notify>,
    #[cfg(any(test, feature = "testing"))]
    waiter_observed: Arc<Notify>,
}

impl Drop for Inner {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

/// The session table. Cheap to clone; the last clone stops the reaper.
#[derive(Clone)]
pub struct SessionAffinity {
    inner: Arc<Inner>,
}

/// A non-owning handle for replica appliers, so a sink task never keeps the
/// table alive.
#[derive(Clone)]
pub struct WeakSessionAffinity {
    inner: Weak<Inner>,
}

impl WeakSessionAffinity {
    pub fn upgrade(&self) -> Option<SessionAffinity> {
        self.inner.upgrade().map(|inner| SessionAffinity { inner })
    }
}

/// A session held for one request until [`SessionAffinity::commit`] binds it
/// to the worker the request was dispatched to.
pub enum Hold {
    /// New (or expired) session: select a worker, then commit it.
    Initialize(AffinityInitialization),
    /// Bound session: route to `target`; the lease releases on drop.
    Bound {
        target: AffinityTarget,
        lease: AffinityLease,
    },
}

impl Hold {
    pub fn target(&self) -> Option<AffinityTarget> {
        match self {
            Self::Initialize(_) => None,
            Self::Bound { target, .. } => Some(*target),
        }
    }

    /// The `(session_id, version)` to stamp on the request about to be dispatched to
    /// `dispatched`: the version [`SessionAffinity::commit`] will publish for that
    /// dispatch, so the worker records the binding the routers end up with. A new
    /// session's version, and the version of a `Soft` rebind to another target, are
    /// reserved here, once, and used by the commit. `None` when the dispatch leaves the
    /// session bound to a worker other than `dispatched`.
    ///
    /// The stamp and the published version differ only when a commit does not bind as
    /// stamped: a joiner bound the initializing session first, a peer bound it while it
    /// initialized, or another request rebound it first.
    pub fn stamp_version(&mut self, dispatched: AffinityTarget) -> Option<(&str, AffinityVersion)> {
        match self {
            Self::Bound { target, lease } => {
                let version = lease.stamp_version(*target, dispatched)?;
                Some((lease.session_id(), version))
            }
            Self::Initialize(init) => init.stamp_version(),
        }
    }

    pub fn invalidate(self) {
        if let Self::Bound { mut lease, .. } = self {
            lease.invalidate();
        }
    }
}

/// One step of acquiring a session.
pub enum AcquireStep {
    Held(Hold),
    /// Another request is initializing this session; await, then retry.
    Wait(Pin<Box<OwnedNotified>>),
}

impl SessionAffinity {
    /// Rejects a TTL outside the supported range; the router validates its config with it.
    pub fn validate_ttl(ttl: Duration) -> Result<(), AffinityError> {
        if !(Duration::from_secs(1)..=Duration::from_secs(MAX_SESSION_AFFINITY_TTL_SECS))
            .contains(&ttl)
        {
            return Err(AffinityError::InvalidArgument(format!(
                "session affinity TTL must be between 1 and {MAX_SESSION_AFFINITY_TTL_SECS} seconds"
            )));
        }
        Ok(())
    }

    pub fn with_config(config: SessionAffinityConfig) -> Result<Self, AffinityError> {
        Self::build(config, None)
    }

    /// Use a host-owned monotonic clock for this table's affinity lifecycle.
    ///
    /// No runtime or background reaper is required. Advance time before acquire,
    /// commit, invalidation, and lease release; dropping the final lease starts
    /// its idle TTL at the most recently supplied time. Other router clocks are
    /// unaffected. The supplied instant plus TTL must fit in the platform range.
    pub fn with_manual_clock(
        config: SessionAffinityConfig,
        now: Instant,
    ) -> Result<Self, AffinityError> {
        Self::build(config, Some(now))
    }

    fn build(
        config: SessionAffinityConfig,
        manual_now: Option<Instant>,
    ) -> Result<Self, AffinityError> {
        Self::validate_ttl(config.ttl)?;
        if let Some(now) = manual_now {
            Self::validate_manual_deadline(now, config.ttl)?;
        }
        let inner = Arc::new(Inner {
            manual_now: manual_now.map(|now| {
                std::sync::Mutex::new(ManualClock {
                    now,
                    next_reap: now + config.ttl.min(Duration::from_secs(30)),
                })
            }),
            entries: DashMap::new(),
            ttl: config.ttl,
            mode: config.mode,
            max_entries: config.max_entries,
            max_session_id_bytes: config.max_session_id_bytes,
            entry_count: AtomicUsize::new(0),
            next_revision: AtomicU64::new(1),
            next_sequence: AtomicU64::new(
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos() as u64,
            ),
            cancel: CancellationToken::new(),
            replica: OnceLock::new(),
            #[cfg(any(test, feature = "testing"))]
            reaper_started: Arc::new(Notify::new()),
            #[cfg(any(test, feature = "testing"))]
            waiter_observed: Arc::new(Notify::new()),
        });
        if manual_now.is_none() {
            Self::spawn_reaper(&inner);
        }
        tracing::debug!(
            ttl_secs = config.ttl.as_secs(),
            mode = ?config.mode,
            max_entries = config.max_entries,
            "Session affinity enabled"
        );
        Ok(Self { inner })
    }

    /// Advance a manual table and run its native idle reaper when due.
    ///
    /// Active leases remain bound. Equal timestamps are allowed; backwards time,
    /// deadline overflow, and use with a runtime-clock table fail without changing
    /// its clock. Hosts serialize advancement with their lifecycle operations.
    /// Lookup and acquisition observe the new time immediately. Full-table idle
    /// collection uses the runtime reaper's `min(ttl, 30s)` cadence, so individual
    /// request events do not each scan every binding. Equal timestamps are a no-op.
    pub fn advance_clock(&self, now: Instant) -> Result<(), AffinityError> {
        let Some(clock) = &self.inner.manual_now else {
            return Err(AffinityError::InvalidArgument(
                "affinity table uses the runtime clock".into(),
            ));
        };
        let mut current = clock.lock().expect("affinity clock poisoned");
        if now < current.now {
            return Err(AffinityError::InvalidArgument(
                "affinity clock cannot move backwards".into(),
            ));
        }
        if now == current.now {
            return Ok(());
        }
        Self::validate_manual_deadline(now, self.inner.ttl)?;
        current.now = now;
        let reap = now >= current.next_reap;
        if reap {
            current.next_reap = now + self.inner.ttl.min(Duration::from_secs(30));
        }
        drop(current);
        if reap {
            self.inner.expire_idle(now);
        }
        Ok(())
    }

    fn validate_manual_deadline(now: Instant, ttl: Duration) -> Result<(), AffinityError> {
        now.checked_add(ttl).ok_or_else(|| {
            AffinityError::InvalidArgument(
                "affinity clock plus TTL exceeds the supported Instant range".into(),
            )
        })?;
        Ok(())
    }

    fn spawn_reaper(inner: &Arc<Inner>) {
        let weak = Arc::downgrade(inner);
        let cancel = inner.cancel.clone();
        let period = inner.ttl.min(Duration::from_secs(30));
        #[cfg(any(test, feature = "testing"))]
        let reaper_started = inner.reaper_started.clone();
        tokio::spawn(async move {
            #[cfg(any(test, feature = "testing"))]
            reaper_started.notify_one();
            loop {
                tokio::select! {
                    _ = cancel.cancelled() => return,
                    _ = tokio::time::sleep(period) => {}
                }
                let Some(inner) = weak.upgrade() else {
                    return;
                };
                inner.expire_idle(inner.now());
            }
        });
    }

    pub fn downgrade(&self) -> WeakSessionAffinity {
        WeakSessionAffinity {
            inner: Arc::downgrade(&self.inner),
        }
    }

    /// Install the replica sink and this replica's writer id. Returns `false`
    /// when a sink is already installed.
    pub fn enable_replication(&self, writer_id: u64, sink: Arc<dyn AffinityReplicaSink>) -> bool {
        self.inner.replica.set((writer_id, sink)).is_ok()
    }

    /// Synchronously attach this table to a [`ReplicaBus`] through [`StateSyncHandle`].
    ///
    /// Preserves all local session-affinity semantics: advances the Lamport clock
    /// before checking `accept_worker`, ignores `Initializing` entries, and refreshes
    /// TTL on equal/newer matching updates. Returns `Ok(None)` when replication is
    /// already enabled.
    pub fn attach_replica_bus(
        &self,
        bus: &dyn ReplicaBus,
        topic: impl Into<String>,
        accept_worker: impl Fn(WorkerId) -> bool + Send + Sync + 'static,
    ) -> Result<Option<SessionAffinityReplicaHandle>, ReplicaBusError> {
        if self.inner.replica.get().is_some() {
            return Ok(None);
        }
        let weak_for_recv = self.downgrade();
        let on_event = move |event: StateSyncEvent<SessionAffinityUpdate>| {
            let Some(table) = weak_for_recv.upgrade() else {
                return;
            };
            match event {
                StateSyncEvent::Delta { item, .. } => {
                    apply_bus_update(&table, &accept_worker, item);
                }
                StateSyncEvent::SequenceGap { source_id, missing } => {
                    tracing::warn!(
                        publisher_id = source_id,
                        missing,
                        "session affinity replica source skipped envelopes"
                    );
                }
            }
        };

        let handle = StateSyncHandle::open(bus, topic, on_event)?;
        let sink = Arc::new(HandleAffinitySink {
            handle: handle.clone(),
        });
        if !self.enable_replication(bus.replica_id(), sink) {
            handle.shutdown_now();
            return Ok(None);
        }
        Ok(Some(SessionAffinityReplicaHandle { handle }))
    }

    pub fn ttl(&self) -> Duration {
        self.inner.ttl
    }

    pub fn mode(&self) -> SessionAffinityMode {
        self.inner.mode
    }

    /// Acquire `session_id` for a request. `requested_target` is an explicit
    /// pin the request carries; a bound session must agree with it.
    pub fn try_acquire(
        &self,
        session_id: &str,
        requested_target: Option<AffinityTarget>,
    ) -> Result<AcquireStep, AffinityError> {
        self.validate_session_id(session_id)?;
        let key = SessionKey::new(session_id);
        let now = self.inner.now();
        match self.inner.entries.entry(key) {
            Entry::Vacant(entry) => {
                self.reserve_entry()?;
                tracing::debug!(
                    session_id = %session_id,
                    "session affinity miss: new session, pinning after worker selection"
                );
                let revision = self.inner.next_revision.fetch_add(1, Ordering::Relaxed);
                let notify = Arc::new(Notify::new());
                entry.insert(AffinityEntry::Initializing {
                    revision,
                    notify: notify.clone(),
                    replica_ignored: false,
                });
                Ok(AcquireStep::Held(Hold::Initialize(
                    AffinityInitialization {
                        coordinator: Arc::downgrade(&self.inner),
                        session_id: session_id.to_string(),
                        key,
                        revision,
                        notify,
                        requested_target,
                        reserved_version: None,
                        active: true,
                    },
                )))
            }
            Entry::Occupied(mut entry) => match entry.get_mut() {
                AffinityEntry::Initializing { notify, .. } => {
                    #[cfg(any(test, feature = "testing"))]
                    self.inner.waiter_observed.notify_one();
                    // Register before releasing the entry so a commit or a
                    // dropped initialization between the two cannot be missed.
                    let mut notified = Box::pin(notify.clone().notified_owned());
                    notified.as_mut().enable();
                    Ok(AcquireStep::Wait(notified))
                }
                AffinityEntry::Bound {
                    active_leases,
                    idle_deadline,
                    ..
                } if *active_leases == 0 && *idle_deadline <= now => {
                    tracing::debug!(
                        session_id = %session_id,
                        "session affinity miss: pin expired (idle past TTL), re-selecting worker"
                    );
                    let revision = self.inner.next_revision.fetch_add(1, Ordering::Relaxed);
                    let notify = Arc::new(Notify::new());
                    *entry.get_mut() = AffinityEntry::Initializing {
                        revision,
                        notify: notify.clone(),
                        replica_ignored: false,
                    };
                    Ok(AcquireStep::Held(Hold::Initialize(
                        AffinityInitialization {
                            coordinator: Arc::downgrade(&self.inner),
                            session_id: session_id.to_string(),
                            key,
                            revision,
                            notify,
                            requested_target,
                            reserved_version: None,
                            active: true,
                        },
                    )))
                }
                AffinityEntry::Bound {
                    target,
                    revision,
                    version,
                    active_leases,
                    ..
                } => {
                    validate_bound_target(session_id, *target, requested_target)?;
                    tracing::debug!(
                        session_id = %session_id,
                        worker_id = target.worker_id,
                        dp_rank = ?target.dp_rank,
                        active_leases = *active_leases + 1,
                        "Session affinity hit: reusing pinned worker"
                    );
                    *active_leases += 1;
                    Ok(AcquireStep::Held(Hold::Bound {
                        target: *target,
                        lease: AffinityLease {
                            coordinator: Arc::downgrade(&self.inner),
                            session_id: session_id.to_string(),
                            key,
                            revision: *revision,
                            version: *version,
                            rebind_version: None,
                            active: true,
                        },
                    }))
                }
            },
        }
    }

    /// Acquire, waiting out another request's initialization. Hosts that need
    /// to abandon the wait on their own signal drive [`Self::try_acquire`].
    pub async fn acquire(
        &self,
        session_id: &str,
        requested_target: Option<AffinityTarget>,
    ) -> Result<Hold, AffinityError> {
        loop {
            match self.try_acquire(session_id, requested_target)? {
                AcquireStep::Wait(notified) => notified.await,
                AcquireStep::Held(hold) => return Ok(hold),
            }
        }
    }

    /// Finish another request's initialization with an already selected target.
    /// The first successful booking owns a bound lease immediately, independent
    /// of whether the original initializer later commits or is cancelled.
    /// `None` means the caller must re-acquire the entry's current state.
    pub fn join_initializing(
        &self,
        session_id: &str,
        target: AffinityTarget,
    ) -> Option<AffinityLease> {
        self.validate_session_id(session_id).ok()?;
        let key = SessionKey::new(session_id);
        let mut entry = self.inner.entries.get_mut(&key)?;
        let AffinityEntry::Initializing {
            revision, notify, ..
        } = entry.value()
        else {
            return None;
        };
        let revision = *revision;
        let notify = Arc::clone(notify);
        let version = self.inner.next_version();
        *entry = AffinityEntry::Bound {
            target,
            revision,
            version,
            // Reserve the initializer's use until it commits or cancels.
            active_leases: 2,
            idle_deadline: self.inner.now() + self.inner.ttl,
        };
        drop(entry);
        notify.notify_waiters();
        let lease = AffinityLease {
            coordinator: Arc::downgrade(&self.inner),
            session_id: session_id.to_string(),
            key,
            revision,
            version,
            rebind_version: None,
            active: true,
        };
        lease.publish(target);
        Some(lease)
    }

    /// Bind the held session to `dispatched`. A `Bound` session dispatched
    /// elsewhere follows the dispatch in `Soft` mode and is invalidated with
    /// an error in `Hard` mode, so its next request re-initializes.
    pub fn commit(
        &self,
        hold: Hold,
        dispatched: AffinityTarget,
    ) -> Result<AffinityLease, AffinityError> {
        match hold {
            Hold::Initialize(initialization) => initialization.commit(dispatched),
            Hold::Bound { target, mut lease } => {
                if self.inner.mode == SessionAffinityMode::Soft {
                    let rebound = AffinityLease::rebound_target(target, dispatched);
                    if target == rebound {
                        lease.publish(target);
                    } else if lease.rebind(target, rebound) {
                        lease.publish(rebound);
                    }
                    return Ok(lease);
                }
                if let Err(error) = validate_dispatch_target(lease.session_id(), target, dispatched)
                {
                    lease.invalidate();
                    return Err(error);
                }
                lease.publish(target);
                Ok(lease)
            }
        }
    }

    /// The bound target, without taking a lease. Read-only.
    pub fn query_target(
        &self,
        session_id: &str,
        requested_target: Option<AffinityTarget>,
    ) -> Result<Option<AffinityTarget>, AffinityError> {
        self.validate_session_id(session_id)?;
        let Some(entry) = self.inner.entries.get(&SessionKey::new(session_id)) else {
            return Ok(None);
        };
        let AffinityEntry::Bound {
            target,
            active_leases,
            idle_deadline,
            ..
        } = entry.value()
        else {
            return Ok(None);
        };
        if *active_leases == 0 && *idle_deadline <= self.inner.now() {
            return Ok(None);
        }
        validate_bound_target(session_id, *target, requested_target)?;
        tracing::debug!(
            session_id = %session_id,
            worker_id = target.worker_id,
            dp_rank = ?target.dp_rank,
            "Session affinity hit: reusing pinned worker"
        );
        Ok(Some(*target))
    }

    pub fn observe_replica_sequence(&self, sequence: u64) {
        self.inner.observe_replica_sequence(sequence);
    }

    pub fn apply_replica_update(
        &self,
        session_id: String,
        target: AffinityTarget,
        version: AffinityVersion,
    ) -> ReplicaApplyOutcome {
        self.inner.apply_replica_update(session_id, target, version)
    }

    /// Apply a session binding recovered from a worker's local indexer,
    /// discounting `idle_ms` (measured on the worker's monotonic clock) from
    /// this table's configured TTL. An entry already idle for `>= ttl` advances
    /// the local sequence and is skipped as [`ReplicaApplyOutcome::IgnoredExpired`].
    pub fn apply_recovered_binding(
        &self,
        session_id: String,
        target: AffinityTarget,
        version: AffinityVersion,
        idle_ms: u64,
    ) -> ReplicaApplyOutcome {
        let remaining = self
            .inner
            .ttl
            .saturating_sub(Duration::from_millis(idle_ms));
        if remaining.is_zero() {
            // Not applied, but its version still orders the next one this table takes.
            self.inner.observe_replica_sequence(version.sequence);
            return ReplicaApplyOutcome::IgnoredExpired;
        }
        self.inner
            .apply_replica_update_with_ttl(session_id, target, version, remaining)
    }

    fn validate_session_id(&self, session_id: &str) -> Result<(), AffinityError> {
        if session_id.len() > self.inner.max_session_id_bytes {
            return Err(AffinityError::InvalidArgument(format!(
                "session affinity ID must not exceed {} bytes",
                self.inner.max_session_id_bytes
            )));
        }
        Ok(())
    }

    fn reserve_entry(&self) -> Result<(), AffinityError> {
        self.inner.reserve_entry().then_some(()).ok_or_else(|| {
            AffinityError::ResourceExhausted("session affinity entry limit reached".to_string())
        })
    }
}

/// Test hooks, also consumed by dependent crates' tests via `testing`.
#[cfg(any(test, feature = "testing"))]
impl SessionAffinity {
    pub fn entry_count(&self) -> usize {
        self.inner.entry_count.load(Ordering::Relaxed)
    }

    pub fn cancellation_token(&self) -> CancellationToken {
        self.inner.cancel.clone()
    }

    pub async fn wait_for_reaper(&self) {
        self.inner.reaper_started.notified().await;
    }

    pub async fn wait_for_initializing_waiter(&self) {
        self.inner.waiter_observed.notified().await;
    }

    pub fn expire_for_test(&self, session_id: &str) {
        let Some(mut entry) = self.inner.entries.get_mut(&SessionKey::new(session_id)) else {
            panic!("session affinity entry missing");
        };
        let AffinityEntry::Bound {
            active_leases,
            idle_deadline,
            ..
        } = entry.value_mut()
        else {
            panic!("session affinity entry is not bound");
        };
        assert_eq!(*active_leases, 0);
        *idle_deadline = self.inner.now();
    }

    pub fn next_version(&self) -> AffinityVersion {
        self.inner.next_version()
    }

    pub fn peek_sequence(&self) -> u64 {
        self.inner.next_sequence.load(Ordering::Relaxed)
    }

    /// Active leases on `session_id`; an unfinished initialization has none.
    pub fn lease_count(&self, session_id: &str) -> Option<usize> {
        let entry = self.inner.entries.get(&SessionKey::new(session_id))?;
        Some(match entry.value() {
            AffinityEntry::Initializing { .. } => 0,
            AffinityEntry::Bound { active_leases, .. } => *active_leases,
        })
    }
}

impl Inner {
    fn now(&self) -> Instant {
        self.manual_now.as_ref().map_or_else(Instant::now, |clock| {
            clock.lock().expect("affinity clock poisoned").now
        })
    }

    fn expire_idle(&self, now: Instant) {
        let mut removed = 0;
        self.entries.retain(|_, entry| {
            let retain = !matches!(entry, AffinityEntry::Bound {
                active_leases: 0, idle_deadline, ..
            } if *idle_deadline <= now);
            removed += usize::from(!retain);
            retain
        });
        self.entry_count.fetch_sub(removed, Ordering::Relaxed);
    }

    fn reserve_entry(&self) -> bool {
        self.entry_count
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |count| {
                (count < self.max_entries).then_some(count + 1)
            })
            .is_ok()
    }

    fn publish_replica_update(
        &self,
        session_id: &str,
        target: AffinityTarget,
        version: AffinityVersion,
    ) {
        if let Some((_, replica)) = self.replica.get() {
            replica.publish(session_id, target, version);
        }
    }

    fn next_version(&self) -> AffinityVersion {
        AffinityVersion {
            sequence: self.next_sequence.fetch_add(1, Ordering::Relaxed),
            writer_id: self.replica.get().map_or(0, |(writer_id, _)| *writer_id),
        }
    }

    fn observe_replica_sequence(&self, sequence: u64) {
        self.next_sequence
            .fetch_max(sequence.saturating_add(1), Ordering::Relaxed);
    }

    /// A peer bound `session_id` and its update is not applied to this table. An
    /// initialization in progress remembers it, so that its commit takes a version above the
    /// peer's instead of the one it reserved.
    fn mark_replica_ignored(&self, session_id: &str) {
        let key = SessionKey::new(session_id);
        // Most such updates are for a session this table does not hold or has already
        // bound. Look under the shard's shared lock, and take the exclusive one only for an
        // initialization in progress.
        let initializing = self
            .entries
            .get(&key)
            .is_some_and(|entry| matches!(entry.value(), AffinityEntry::Initializing { .. }));
        if !initializing {
            return;
        }
        if let Some(mut entry) = self.entries.get_mut(&key)
            && let AffinityEntry::Initializing {
                replica_ignored, ..
            } = entry.value_mut()
        {
            *replica_ignored = true;
        }
    }

    fn apply_replica_update(
        &self,
        session_id: String,
        target: AffinityTarget,
        version: AffinityVersion,
    ) -> ReplicaApplyOutcome {
        self.apply_replica_update_with_ttl(session_id, target, version, self.ttl)
    }

    fn apply_replica_update_with_ttl(
        &self,
        session_id: String,
        target: AffinityTarget,
        version: AffinityVersion,
        ttl: Duration,
    ) -> ReplicaApplyOutcome {
        if session_id.len() > self.max_session_id_bytes {
            return ReplicaApplyOutcome::RejectedSessionId;
        }
        let key = SessionKey::new(&session_id);
        self.observe_replica_sequence(version.sequence);

        let now = self.now();
        match self.entries.entry(key) {
            Entry::Vacant(entry) => {
                if !self.reserve_entry() {
                    return ReplicaApplyOutcome::RejectedCapacity;
                }
                let revision = self.next_revision.fetch_add(1, Ordering::Relaxed);
                entry.insert(AffinityEntry::Bound {
                    target,
                    revision,
                    version,
                    active_leases: 0,
                    idle_deadline: now + ttl,
                });
                ReplicaApplyOutcome::Inserted
            }
            Entry::Occupied(mut entry) => match entry.get_mut() {
                AffinityEntry::Initializing {
                    replica_ignored, ..
                } => {
                    *replica_ignored = true;
                    ReplicaApplyOutcome::IgnoredInitializing
                }
                AffinityEntry::Bound {
                    active_leases,
                    idle_deadline,
                    ..
                } if *active_leases == 0 && *idle_deadline <= now => {
                    let revision = self.next_revision.fetch_add(1, Ordering::Relaxed);
                    *entry.get_mut() = AffinityEntry::Bound {
                        target,
                        revision,
                        version,
                        active_leases: 0,
                        idle_deadline: now + ttl,
                    };
                    ReplicaApplyOutcome::ReplacedExpired
                }
                AffinityEntry::Bound {
                    target: existing,
                    version: existing_version,
                    idle_deadline,
                    ..
                } if *existing == target && version >= *existing_version => {
                    *existing_version = version;
                    *idle_deadline = (*idle_deadline).max(now + ttl);
                    ReplicaApplyOutcome::Refreshed
                }
                AffinityEntry::Bound {
                    target: existing,
                    version: existing_version,
                    idle_deadline,
                    ..
                } if version > *existing_version => {
                    *existing = target;
                    *existing_version = version;
                    *idle_deadline = now + ttl;
                    ReplicaApplyOutcome::ReplacedNewer
                }
                AffinityEntry::Bound { .. } => ReplicaApplyOutcome::IgnoredConflict,
            },
        }
    }
}

/// A session this request is the first to bind. Dropping it uncommitted
/// releases the slot and wakes waiters, unless another request already bound it.
pub struct AffinityInitialization {
    coordinator: Weak<Inner>,
    session_id: String,
    key: SessionKey,
    revision: u64,
    notify: Arc<Notify>,
    requested_target: Option<AffinityTarget>,
    reserved_version: Option<AffinityVersion>,
    active: bool,
}

impl AffinityInitialization {
    fn stamp_version(&mut self) -> Option<(&str, AffinityVersion)> {
        let version = match self.reserved_version {
            Some(v) => v,
            None => {
                let inner = self.coordinator.upgrade()?;
                let v = inner.next_version();
                self.reserved_version = Some(v);
                v
            }
        };
        Some((&self.session_id, version))
    }

    /// Bind the session to the worker the request was dispatched to.
    pub fn commit(mut self, target: AffinityTarget) -> Result<AffinityLease, AffinityError> {
        validate_bound_target(&self.session_id, target, self.requested_target)?;
        let Some(inner) = self.coordinator.upgrade() else {
            return Err(AffinityError::Dropped);
        };
        let Some(mut entry) = inner.entries.get_mut(&self.key) else {
            return Err(AffinityError::InvalidArgument(
                "session affinity initialization was cancelled".to_string(),
            ));
        };
        if let AffinityEntry::Bound {
            target: bound,
            revision,
            version,
            ..
        } = entry.value_mut()
            && *revision == self.revision
        {
            // A successful joiner already owns this binding. A conflicting
            // initializer must release its booking without invalidating it.
            if inner.mode == SessionAffinityMode::Hard {
                validate_dispatch_target(&self.session_id, *bound, target)?;
            }
            let hold = Hold::Bound {
                target: *bound,
                lease: AffinityLease {
                    coordinator: Arc::downgrade(&inner),
                    session_id: self.session_id.clone(),
                    key: self.key,
                    revision: self.revision,
                    version: *version,
                    // A rebind away from the joiner's target publishes what was stamped only
                    // when that version was reserved after the joiner took its own. An
                    // older one would move the binding backwards, and peers would ignore it.
                    rebind_version: self.reserved_version.filter(|reserved| reserved > version),
                    active: true,
                },
            };
            drop(entry);
            self.active = false;
            return SessionAffinity { inner }.commit(hold, target);
        }
        let AffinityEntry::Initializing {
            revision,
            replica_ignored,
            ..
        } = entry.value()
        else {
            return Err(AffinityError::InvalidArgument(
                "session affinity initialization changed".to_string(),
            ));
        };
        if *revision != self.revision {
            return Err(AffinityError::InvalidArgument(
                "session affinity initialization changed".to_string(),
            ));
        }
        // A peer that bound this session meanwhile holds a version above the reserved one.
        // Take a later one, so the peer adopts this binding now rather than this router
        // adopting the peer's when the peer's request ends. The worker's record catches up
        // on the session's next request.
        let version = match self.reserved_version {
            Some(reserved) if !*replica_ignored => reserved,
            _ => inner.next_version(),
        };
        *entry = AffinityEntry::Bound {
            target,
            revision: self.revision,
            version,
            active_leases: 1,
            idle_deadline: inner.now() + inner.ttl,
        };
        drop(entry);
        self.active = false;
        self.notify.notify_waiters();
        let lease = AffinityLease {
            coordinator: Arc::downgrade(&inner),
            session_id: self.session_id.clone(),
            key: self.key,
            revision: self.revision,
            version,
            rebind_version: None,
            active: true,
        };
        lease.publish(target);
        Ok(lease)
    }
}

impl Drop for AffinityInitialization {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let Some(inner) = self.coordinator.upgrade() else {
            return;
        };
        let removed = inner.entries.remove_if_mut(&self.key, |_, entry| {
            match entry {
                AffinityEntry::Initializing { revision, .. } => *revision == self.revision,
                AffinityEntry::Bound {
                    revision,
                    active_leases,
                    ..
                } => {
                    if *revision == self.revision {
                        // A joiner reserved this use. Cancellation never
                        // invalidates its binding or refreshes a newer version.
                        *active_leases -= 1;
                    }
                    false
                }
            }
        });
        if removed.is_some() {
            inner.entry_count.fetch_sub(1, Ordering::Relaxed);
        }
        self.notify.notify_waiters();
    }
}

/// A live use of a bound session. Dropping it releases the use and refreshes
/// the idle deadline.
pub struct AffinityLease {
    coordinator: Weak<Inner>,
    session_id: String,
    key: SessionKey,
    revision: u64,
    version: AffinityVersion,
    /// The version reserved for this request's `Soft` rebind, once it was stamped.
    rebind_version: Option<AffinityVersion>,
    active: bool,
}

impl AffinityLease {
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    fn publish(&self, target: AffinityTarget) {
        if let Some(inner) = self.coordinator.upgrade() {
            inner.publish_replica_update(&self.session_id, target, self.version);
        }
    }

    /// The version a dispatch to `dispatched` leaves this binding at, for the worker to
    /// record: its current one, or, when `Soft` mode will rebind it away from `bound`, the
    /// one reserved for that rebind. `None` when the dispatch leaves the session bound to
    /// another worker (a fallback that keeps a ranked binding, or a dispatch `Hard` mode
    /// rejects): that worker served one request and is not where the session lives.
    fn stamp_version(
        &mut self,
        bound: AffinityTarget,
        dispatched: AffinityTarget,
    ) -> Option<AffinityVersion> {
        if Self::rebound_target(bound, dispatched) == bound {
            return (bound.worker_id == dispatched.worker_id).then_some(self.version);
        }
        if self.rebind_version.is_none() {
            let inner = self.coordinator.upgrade()?;
            if inner.mode != SessionAffinityMode::Soft {
                return None;
            }
            self.rebind_version = Some(inner.next_version());
        }
        self.rebind_version
    }

    /// Move the binding from `expected` to `target` if nothing changed it since
    /// this lease was taken.
    fn rebind(&mut self, expected: AffinityTarget, target: AffinityTarget) -> bool {
        let Some(inner) = self.coordinator.upgrade() else {
            return false;
        };
        let Some(mut entry) = inner.entries.get_mut(&self.key) else {
            return false;
        };
        let AffinityEntry::Bound {
            target: current,
            revision,
            version,
            ..
        } = entry.value_mut()
        else {
            return false;
        };
        if *revision != self.revision || *version != self.version || *current != expected {
            return false;
        }
        let next_version = self
            .rebind_version
            .take()
            .unwrap_or_else(|| inner.next_version());
        *current = target;
        *version = next_version;
        self.version = next_version;
        true
    }

    /// Soft mode: where a bound session that was dispatched to `dispatched`
    /// should now point. A worker-only binding stays worker-only; a ranked
    /// binding follows the dispatched rank when there is one.
    pub fn rebound_target(bound: AffinityTarget, dispatched: AffinityTarget) -> AffinityTarget {
        match bound.dp_rank {
            None => AffinityTarget::new(dispatched.worker_id, None),
            Some(_) => dispatched.dp_rank.map_or(bound, |dp_rank| {
                AffinityTarget::new(dispatched.worker_id, Some(dp_rank))
            }),
        }
    }

    fn release(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        let Some(inner) = self.coordinator.upgrade() else {
            return;
        };
        let (target, version) = {
            let Some(mut entry) = inner.entries.get_mut(&self.key) else {
                return;
            };
            let AffinityEntry::Bound {
                target,
                revision,
                version,
                active_leases,
                idle_deadline,
            } = entry.value_mut()
            else {
                return;
            };
            if *revision != self.revision || *active_leases == 0 {
                return;
            }
            *active_leases -= 1;
            if *version != self.version {
                return;
            }
            *idle_deadline = inner.now() + inner.ttl;
            (*target, *version)
        };
        inner.publish_replica_update(&self.session_id, target, version);
    }

    /// Drop the binding this lease holds (the bound worker is gone). A binding
    /// already replaced by a newer version is left alone and this use released.
    pub fn invalidate(&mut self) {
        if !self.active {
            return;
        }
        let Some(inner) = self.coordinator.upgrade() else {
            self.active = false;
            return;
        };
        let removed = inner.entries.remove_if(&self.key, |_, entry| {
            matches!(
                entry,
                AffinityEntry::Bound { revision, version, .. }
                    if *revision == self.revision && *version == self.version
            )
        });
        match removed {
            Some((
                _,
                AffinityEntry::Bound {
                    target,
                    active_leases,
                    ..
                },
            )) => {
                tracing::debug!(
                    session_id = %self.session_id,
                    worker_id = target.worker_id,
                    dp_rank = ?target.dp_rank,
                    other_holders = active_leases.saturating_sub(1),
                    "invalidated current session affinity binding"
                );
                self.active = false;
                inner.entry_count.fetch_sub(1, Ordering::Relaxed);
            }
            Some((_, AffinityEntry::Initializing { .. })) => {
                unreachable!("bound lease removed an initializing entry")
            }
            None => self.release(),
        }
    }
}

impl Drop for AffinityLease {
    fn drop(&mut self) {
        self.release();
    }
}

/// A bound session must agree with the target the request explicitly asked for.
pub fn validate_bound_target(
    session_id: &str,
    bound: AffinityTarget,
    requested: Option<AffinityTarget>,
) -> Result<(), AffinityError> {
    let Some(requested) = requested else {
        return Ok(());
    };
    if bound.worker_id != requested.worker_id {
        return Err(AffinityError::InvalidArgument(format!(
            "session {session_id} is bound to worker {}, not {}",
            bound.worker_id, requested.worker_id
        )));
    }
    match (bound.dp_rank, requested.dp_rank) {
        (Some(bound), Some(requested)) if bound != requested => {
            Err(AffinityError::InvalidArgument(format!(
                "session {session_id} is bound to DP rank {bound}, not {requested}"
            )))
        }
        (None, Some(requested)) => Err(AffinityError::InvalidArgument(format!(
            "session {session_id} has worker-only affinity and cannot add DP rank {requested}"
        ))),
        _ => Ok(()),
    }
}

/// Hard mode: a bound session must have been dispatched where it is bound.
pub fn validate_dispatch_target(
    session_id: &str,
    bound: AffinityTarget,
    dispatched: AffinityTarget,
) -> Result<(), AffinityError> {
    if bound.worker_id != dispatched.worker_id {
        return Err(AffinityError::InvalidArgument(format!(
            "session {session_id} is bound to worker {}, not {}",
            bound.worker_id, dispatched.worker_id
        )));
    }
    if let Some(bound_rank) = bound.dp_rank {
        match dispatched.dp_rank {
            Some(dispatched_rank) if dispatched_rank == bound_rank => {}
            Some(dispatched_rank) => {
                return Err(AffinityError::InvalidArgument(format!(
                    "session {session_id} is bound to DP rank {bound_rank}, not {dispatched_rank}"
                )));
            }
            None => {
                return Err(AffinityError::InvalidArgument(format!(
                    "session {session_id} is bound to DP rank {bound_rank}, but dispatch did not select a DP rank"
                )));
            }
        }
    }
    Ok(())
}

fn apply_bus_update(
    table: &SessionAffinity,
    accept_worker: &(impl Fn(WorkerId) -> bool + ?Sized),
    update: SessionAffinityUpdate,
) {
    table.observe_replica_sequence(update.sequence);
    if !accept_worker(update.worker_id) {
        // Not applied, but a peer did bind this session: an initialization in progress here
        // must still outrank it when it commits.
        table.inner.mark_replica_ignored(&update.session_id);
        return;
    }
    let target = update.target();
    let version = update.version();
    let outcome = table.apply_replica_update(update.session_id, target, version);
    tracing::trace!(
        worker_id = target.worker_id,
        dp_rank = ?target.dp_rank,
        ?outcome,
        "processed best-effort session affinity update"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const TTL: Duration = Duration::from_secs(10);

    fn table() -> SessionAffinity {
        SessionAffinity::with_config(SessionAffinityConfig::new(TTL)).expect("affinity table")
    }

    fn initialize(table: &SessionAffinity) -> AffinityInitialization {
        match table.try_acquire("s", None).expect("acquire") {
            AcquireStep::Held(Hold::Initialize(init)) => init,
            AcquireStep::Held(Hold::Bound { .. }) => panic!("session is already bound"),
            AcquireStep::Wait(_) => panic!("session is being initialized"),
        }
    }

    #[test]
    fn session_key_is_fixed_width_xxh3() {
        assert_eq!(std::mem::size_of::<SessionKey>(), 8);
        let session_id = "session-key-width";
        let key = SessionKey::new(session_id);
        assert_eq!(key.0, xxh3::xxh3_64(session_id.as_bytes()));
        assert_ne!(key.0 >> 32, 0, "the key must keep all 64 XXH3 bits");
    }

    #[tokio::test(start_paused = true)]
    async fn local_and_replica_tables_lookup_the_same_hashed_key() {
        let local = table();
        let replica = table();
        let session_id = "shared-session";
        let target = AffinityTarget::new(7, Some(5));
        let AcquireStep::Held(Hold::Initialize(initialization)) =
            local.try_acquire(session_id, None).expect("acquire")
        else {
            panic!("new session must initialize");
        };
        let lease = initialization.commit(target).expect("commit");
        assert_eq!(local.query_target(session_id, None).unwrap(), Some(target));
        assert_eq!(
            replica.apply_replica_update(
                session_id.to_string(),
                target,
                AffinityVersion {
                    sequence: 1,
                    writer_id: 2,
                },
            ),
            ReplicaApplyOutcome::Inserted
        );
        assert_eq!(
            replica.query_target(session_id, None).unwrap(),
            Some(target)
        );

        let key = SessionKey::new(session_id);
        assert!(local.inner.entries.contains_key(&key));
        assert!(replica.inner.entries.contains_key(&key));
        assert_eq!(local.entry_count(), 1);
        assert_eq!(replica.entry_count(), 1);
        drop(lease);
    }

    #[tokio::test(start_paused = true)]
    async fn replication_publishes_the_original_session_id() {
        #[derive(Default)]
        struct RecordingSink(std::sync::Mutex<Vec<String>>);

        impl AffinityReplicaSink for RecordingSink {
            fn publish(
                &self,
                session_id: &str,
                _target: AffinityTarget,
                _version: AffinityVersion,
            ) {
                self.0.lock().unwrap().push(session_id.to_string());
            }
        }

        let local = table();
        let sink = Arc::new(RecordingSink::default());
        assert!(local.enable_replication(1, sink.clone()));
        let session_id = "wire-visible-session";
        let AcquireStep::Held(Hold::Initialize(initialization)) =
            local.try_acquire(session_id, None).expect("acquire")
        else {
            panic!("new session must initialize");
        };
        let lease = initialization
            .commit(AffinityTarget::new(7, None))
            .expect("commit");
        assert_eq!(sink.0.lock().unwrap().as_slice(), [session_id.to_string()]);
        assert_eq!(lease.session_id(), session_id);
    }

    /// A synchronous host owns TTL time; active work survives expiry and idle time starts at release.
    #[test]
    fn manual_clock_preserves_active_leases_and_expires_idle_bindings() {
        let epoch = Instant::now();
        let table =
            SessionAffinity::with_manual_clock(SessionAffinityConfig::new(TTL), epoch).unwrap();
        let target = AffinityTarget::new(7, Some(5));
        let lease = initialize(&table).commit(target).unwrap();
        table.advance_clock(epoch + TTL * 2).unwrap();
        assert_eq!(table.query_target("s", None).unwrap(), Some(target));
        assert!(table.advance_clock(epoch).is_err());
        drop(lease);
        table
            .advance_clock(epoch + TTL * 3 - Duration::from_nanos(1))
            .unwrap();
        assert_eq!(table.query_target("s", None).unwrap(), Some(target));
        table.advance_clock(epoch + TTL * 3).unwrap();
        assert_eq!(table.query_target("s", None).unwrap(), None);
        assert_eq!(table.entry_count(), 0);
    }

    /// Lookup/reacquisition expires at the exact TTL even between full-table reaps.
    #[test]
    fn manual_clock_uses_native_reaper_cadence_without_delaying_expiry() {
        let epoch = Instant::now();
        let ttl = Duration::from_secs(60);
        let table =
            SessionAffinity::with_manual_clock(SessionAffinityConfig::new(ttl), epoch).unwrap();
        table.advance_clock(epoch + Duration::from_secs(1)).unwrap();
        drop(
            initialize(&table)
                .commit(AffinityTarget::new(7, Some(5)))
                .unwrap(),
        );
        table.advance_clock(epoch + ttl).unwrap();
        assert_eq!(table.entry_count(), 1);
        table
            .advance_clock(epoch + ttl + Duration::from_secs(1))
            .unwrap();
        // No full-table collection before the next native reaper interval.
        assert_eq!(table.entry_count(), 1);
        assert_eq!(table.query_target("s", None).unwrap(), None);
        let target = AffinityTarget::new(8, Some(6));
        drop(initialize(&table).commit(target).unwrap());
        assert_eq!(table.query_target("s", None).unwrap(), Some(target));
        table
            .advance_clock(epoch + ttl * 2 + Duration::from_secs(1))
            .unwrap();
        assert_eq!(table.entry_count(), 0);
    }

    /// Aborts unblock initialization; invalidation fences old leases from a replacement binding.
    #[test]
    fn manual_clock_keeps_native_abort_and_invalidation_semantics() {
        let epoch = Instant::now();
        let table =
            SessionAffinity::with_manual_clock(SessionAffinityConfig::new(TTL), epoch).unwrap();
        let aborted = initialize(&table);
        assert!(matches!(
            table.try_acquire("s", None).unwrap(),
            AcquireStep::Wait(_)
        ));
        drop(aborted);
        let mut first = initialize(&table)
            .commit(AffinityTarget::new(7, Some(5)))
            .unwrap();
        let AcquireStep::Held(stale) = table.try_acquire("s", None).unwrap() else {
            panic!("bound hold");
        };
        table.advance_clock(epoch + TTL).unwrap();
        first.invalidate();
        let target = AffinityTarget::new(8, Some(6));
        let replacement = initialize(&table).commit(target).unwrap();
        drop((first, stale));
        assert_eq!(table.query_target("s", None).unwrap(), Some(target));
        assert_eq!(table.lease_count("s"), Some(1));
        drop(replacement);
        table.advance_clock(epoch + TTL * 2).unwrap();
        assert_eq!(table.query_target("s", None).unwrap(), None);
    }

    /// Replicated idle bindings use host time too, while invalid clock updates cannot mutate it.
    #[test]
    fn manual_clock_checks_overflow_and_replica_expiry() {
        let epoch = Instant::now();
        let (mut lower, mut upper) = (0, u64::MAX);
        while lower < upper {
            let middle = lower + (upper - lower) / 2 + 1;
            if epoch.checked_add(Duration::from_secs(middle)).is_some() {
                lower = middle;
            } else {
                upper = middle - 1;
            }
        }
        let limit = epoch.checked_add(Duration::from_secs(lower)).unwrap();
        assert!(
            SessionAffinity::with_manual_clock(SessionAffinityConfig::new(TTL), limit).is_err()
        );
        let table =
            SessionAffinity::with_manual_clock(SessionAffinityConfig::new(TTL), epoch).unwrap();
        assert!(table.advance_clock(limit).is_err());
        let target = AffinityTarget::new(7, Some(5));
        assert_eq!(
            table.apply_replica_update(
                "s".into(),
                target,
                AffinityVersion {
                    sequence: 1,
                    writer_id: 2
                }
            ),
            ReplicaApplyOutcome::Inserted
        );
        table
            .advance_clock(epoch + TTL - Duration::from_nanos(1))
            .unwrap();
        assert_eq!(table.query_target("s", None).unwrap(), Some(target));
        table.advance_clock(epoch + TTL).unwrap();
        assert_eq!(table.query_target("s", None).unwrap(), None);
    }

    #[tokio::test]
    async fn runtime_clock_rejects_manual_advancement() {
        assert!(table().advance_clock(Instant::now()).is_err());
    }

    #[tokio::test(start_paused = true)]
    async fn joined_lease_released_before_the_commit_is_not_counted() {
        let table = table();
        let target = AffinityTarget::new(2, Some(0));
        let init = initialize(&table);
        let joined = table
            .join_initializing("s", target)
            .expect("join an initializing session");
        assert_eq!(table.lease_count("s"), Some(2));

        // The joiner finishes while the initializer is still queued.
        drop(joined);
        assert_eq!(
            table.lease_count("s"),
            Some(1),
            "early release leaves the initializer's use"
        );

        tokio::time::advance(TTL + Duration::from_secs(1)).await;
        assert_eq!(table.query_target("s", None).expect("query"), Some(target));

        let lease = init.commit(target).expect("commit");
        assert_eq!(
            table.lease_count("s"),
            Some(1),
            "commit counts only the initializer"
        );
        drop(lease);
        assert_eq!(table.lease_count("s"), Some(0));
        tokio::time::advance(TTL + Duration::from_secs(1)).await;
        assert_eq!(
            table.query_target("s", None).expect("query"),
            None,
            "a binding with no live leases idles out"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn joined_lease_counts_once_the_competing_initialization_commits() {
        let table = table();
        let target = AffinityTarget::new(2, Some(0));
        let init = initialize(&table);
        let AcquireStep::Wait(waiter) = table.try_acquire("s", None).expect("waiter") else {
            panic!("initialization must have a waiter");
        };
        let joined = table
            .join_initializing("s", target)
            .expect("join an initializing session");
        tokio::time::timeout(Duration::from_millis(1), waiter)
            .await
            .expect("joining must wake existing waiters");
        assert_eq!(table.lease_count("s"), Some(2));
        assert!(
            table.join_initializing("x", target).is_none(),
            "no join without an initializer"
        );

        let lease = init.commit(target).expect("commit");
        assert_eq!(table.lease_count("s"), Some(2));
        assert_eq!(table.query_target("s", None).expect("query"), Some(target));

        drop(lease);
        assert_eq!(table.lease_count("s"), Some(1));
        // The joiner's release is a use of the binding: it refreshes the idle
        // deadline, so the binding outlives the initializer's own TTL.
        tokio::time::advance(TTL - Duration::from_secs(1)).await;
        drop(joined);
        assert_eq!(table.lease_count("s"), Some(0));
        tokio::time::advance(Duration::from_secs(2)).await;
        assert_eq!(
            table.query_target("s", None).expect("query"),
            Some(target),
            "joined lease release must refresh the idle deadline"
        );
        tokio::time::advance(TTL).await;
        assert_eq!(table.query_target("s", None).expect("query"), None);
        assert!(
            matches!(
                table.try_acquire("s", None).expect("acquire"),
                AcquireStep::Held(Hold::Initialize(_))
            ),
            "an idled binding re-initializes"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn joined_binding_survives_the_initializer_dropping() {
        let table = table();
        let init = initialize(&table);
        let target = AffinityTarget::new(2, Some(0));
        let joined = table
            .join_initializing("s", target)
            .expect("join an initializing session");
        assert_eq!(table.entry_count(), 1);

        drop(init);
        assert_eq!(table.entry_count(), 1);
        assert_eq!(table.query_target("s", None).expect("query"), Some(target));
        assert_eq!(table.lease_count("s"), Some(1));
        drop(joined);
        assert_eq!(table.lease_count("s"), Some(0));
        tokio::time::advance(TTL + Duration::from_secs(1)).await;
        assert_eq!(table.query_target("s", None).expect("query"), None);

        // Once the completed booking's TTL expires, another target can bind.
        let init = initialize(&table);
        let lease = init
            .commit(AffinityTarget::new(3, Some(0)))
            .expect("commit");
        assert_eq!(table.lease_count("s"), Some(1));
        drop(lease);
        assert_eq!(table.lease_count("s"), Some(0));
    }

    #[tokio::test]
    async fn initializer_cannot_change_the_joined_rank_in_hard_mode() {
        let table = table();
        let init = initialize(&table);
        let target = AffinityTarget::new(2, Some(0));
        let joined = table.join_initializing("s", target).expect("join");
        assert!(init.commit(AffinityTarget::new(2, Some(1))).is_err());
        assert_eq!(table.query_target("s", None).expect("query"), Some(target));
        assert_eq!(table.lease_count("s"), Some(1));
        drop(joined);
        assert_eq!(table.lease_count("s"), Some(0));
    }

    #[tokio::test]
    async fn soft_initializer_follows_dispatch_and_keeps_worker_only_affinity() {
        let table = SessionAffinity::with_config(
            SessionAffinityConfig::new(TTL).with_mode(SessionAffinityMode::Soft),
        )
        .expect("table");
        let init = initialize(&table);
        let joined = table
            .join_initializing("s", AffinityTarget::new(2, None))
            .expect("join");
        let lease = init
            .commit(AffinityTarget::new(3, Some(0)))
            .expect("commit");
        assert_eq!(
            table.query_target("s", None).expect("query"),
            Some(AffinityTarget::new(3, None))
        );
        assert_eq!(table.lease_count("s"), Some(2));
        drop(lease);
        drop(joined);
        assert_eq!(table.lease_count("s"), Some(0));
    }

    #[tokio::test]
    async fn replica_bus_syncs_bindings_and_filters_unknown_workers() {
        use dynamo_state_sync_core::InMemoryReplicaCluster;

        let cluster = InMemoryReplicaCluster::new();
        let bus_a = cluster.add_replica_with_id(101);
        let bus_b = cluster.add_replica_with_id(102);
        let topic = "session_affinity_events";

        let table_a = table();
        let table_b = table();
        let _handle_a = table_a
            .attach_replica_bus(bus_a.as_ref(), topic, |_| true)
            .unwrap()
            .expect("attach A");
        let _handle_b = table_b
            .attach_replica_bus(bus_b.as_ref(), topic, |worker_id| worker_id == 2)
            .unwrap()
            .expect("attach B");

        let init_a = initialize(&table_a);
        let lease_a = init_a.commit(AffinityTarget::new(2, Some(1))).unwrap();
        tokio::time::timeout(Duration::from_secs(2), async {
            while table_b.query_target("s", None).unwrap() != Some(AffinityTarget::new(2, Some(1)))
            {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("B should learn s -> worker 2");

        // Unknown worker is rejected by B while still advancing B's replica sequence.
        let before_seq = table_b.peek_sequence();
        let bumped_seq = before_seq.saturating_add(10_000);
        table_a.observe_replica_sequence(bumped_seq);
        let init_unknown = match table_a.try_acquire("unknown-s", None).unwrap() {
            AcquireStep::Held(Hold::Initialize(init)) => init,
            _ => panic!("expected initialize"),
        };
        let lease_unknown = init_unknown
            .commit(AffinityTarget::new(9, Some(0)))
            .unwrap();
        tokio::time::timeout(Duration::from_secs(2), async {
            while table_b.peek_sequence() <= bumped_seq {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("B clock should advance past rejected worker update");
        assert!(table_b.peek_sequence() > bumped_seq);
        assert_eq!(table_b.query_target("unknown-s", None).unwrap(), None);

        drop(lease_a);
        drop(lease_unknown);
    }

    #[tokio::test]
    async fn handle_affinity_sink_drops_full_and_closed_updates_without_panicking() {
        use dynamo_state_sync_core::{
            ReplicaChannel, ReplicaPublishError, ReplicaPublisher, ReplicaSubscriber,
        };
        use std::sync::atomic::AtomicBool;

        struct RejectingBus {
            closed: AtomicBool,
        }

        impl ReplicaBus for RejectingBus {
            fn replica_id(&self) -> u64 {
                77
            }

            fn open_channel(&self, _topic: &str) -> Result<ReplicaChannel, ReplicaBusError> {
                let (_tx, rx) = tokio::sync::mpsc::channel(1);
                let closed = self.closed.load(Ordering::Relaxed);
                let publisher = ReplicaPublisher::new(77, move |_| {
                    Err(if closed {
                        ReplicaPublishError::Closed
                    } else {
                        ReplicaPublishError::Full
                    })
                });
                Ok(ReplicaChannel::new(publisher, ReplicaSubscriber::new(rx)))
            }
        }

        for closed in [false, true] {
            let bus = RejectingBus {
                closed: AtomicBool::new(closed),
            };
            let t = table();
            let _handle = t
                .attach_replica_bus(&bus, "session_affinity_events", |_| true)
                .unwrap()
                .expect("attach rejecting bus");
            let init = initialize(&t);
            let lease = init.commit(AffinityTarget::new(2, Some(0))).unwrap();
            drop(lease);
            assert_eq!(
                t.query_target("s", None).unwrap(),
                Some(AffinityTarget::new(2, Some(0)))
            );
        }
    }

    /// Records every binding a table publishes, for tests that compare it with a stamp.
    #[derive(Default)]
    struct PublishedBindings(std::sync::Mutex<Vec<(AffinityTarget, AffinityVersion)>>);

    impl PublishedBindings {
        fn last(&self) -> (AffinityTarget, AffinityVersion) {
            *self.0.lock().unwrap().last().expect("a published binding")
        }
    }

    impl AffinityReplicaSink for PublishedBindings {
        fn publish(&self, _session_id: &str, target: AffinityTarget, version: AffinityVersion) {
            self.0.lock().unwrap().push((target, version));
        }
    }

    fn held(table: &SessionAffinity) -> Hold {
        let AcquireStep::Held(hold) = table.try_acquire("s", None).expect("acquire") else {
            panic!("session must be free to hold");
        };
        hold
    }

    /// A joiner can bind an initializing session before or after the initializer stamps its
    /// request. A `Soft` commit to another worker then rebinds past the joiner, and must
    /// publish a version above the joiner's: one reserved before the join is below it, and a
    /// peer would ignore the publish and stay on the joiner's worker.
    #[test]
    fn soft_rebind_past_a_joiner_never_publishes_an_older_version() {
        let start = Instant::now();
        let config = SessionAffinityConfig::new(TTL).with_mode(SessionAffinityMode::Soft);
        let (ours, joined) = (AffinityTarget::new(1, None), AffinityTarget::new(2, None));
        for stamped_before_join in [true, false] {
            let table = SessionAffinity::with_manual_clock(config, start).expect("table");
            let published = Arc::new(PublishedBindings::default());
            assert!(table.enable_replication(1, published.clone()));

            let mut hold = held(&table);
            if stamped_before_join {
                hold.stamp_version(ours).expect("stamp");
            }
            let joiner = table.join_initializing("s", joined).expect("join");
            let (_, stamped) = hold.stamp_version(ours).expect("stamp");
            let lease = table.commit(hold, ours).expect("commit");

            let bindings = published.0.lock().unwrap().clone();
            assert_eq!(bindings.len(), 2, "{bindings:?}");
            assert_eq!((bindings[0].0, bindings[1].0), (joined, ours));
            assert!(bindings[0].1 < bindings[1].1, "{bindings:?}");
            // A version reserved after the join is above it, and is the one published.
            if !stamped_before_join {
                assert_eq!(bindings[1].1, stamped);
            }
            // A peer that applies both publishes follows the rebind.
            let peer = SessionAffinity::with_manual_clock(config, start).expect("peer table");
            for (target, version) in bindings {
                peer.apply_replica_update("s".to_string(), target, version);
            }
            assert_eq!(peer.query_target("s", None).unwrap(), Some(ours));
            drop((lease, joiner));
        }
    }

    /// The worker records the stamp and a cold-booted router ranks workers by it, so the
    /// stamp must be the version the commit publishes, for a new session and for a rebind.
    #[test]
    fn stamp_carries_the_version_commit_publishes_through_a_soft_rebind() {
        let start = Instant::now();
        let config = SessionAffinityConfig::new(TTL).with_mode(SessionAffinityMode::Soft);
        let table = SessionAffinity::with_manual_clock(config, start).expect("table");
        let published = Arc::new(PublishedBindings::default());
        assert!(table.enable_replication(1, published.clone()));
        let (a, b) = (
            AffinityTarget::new(1, Some(0)),
            AffinityTarget::new(2, Some(0)),
        );

        let mut hold = held(&table);
        let (_, on_a) = hold.stamp_version(a).expect("stamp");
        drop(table.commit(hold, a).expect("commit"));
        assert_eq!(published.last(), (a, on_a));

        // A dispatch to the bound worker keeps the binding's version.
        let mut hold = held(&table);
        assert_eq!(hold.stamp_version(a).expect("stamp").1, on_a);
        // Selection then picks another worker: the rebind's version is reserved for the stamp.
        let (_, on_b) = hold.stamp_version(b).expect("stamp");
        assert!(on_b > on_a);
        assert_eq!(hold.stamp_version(b).expect("stamp").1, on_b);
        drop(table.commit(hold, b).expect("commit"));
        assert_eq!(published.last(), (b, on_b));

        // A fallback to another worker that keeps the ranked binding is not stamped: that
        // worker must not report a session that is still bound elsewhere.
        let mut hold = held(&table);
        assert!(hold.stamp_version(AffinityTarget::new(1, None)).is_none());
        assert_eq!(hold.stamp_version(b).expect("stamp").1, on_b);
        drop(hold);

        // What the two workers recorded recovers onto the rebound worker in either order.
        for order in [[(a, on_a), (b, on_b)], [(b, on_b), (a, on_a)]] {
            let booted = SessionAffinity::with_manual_clock(config, start).expect("booted table");
            for (target, version) in order {
                booted.apply_recovered_binding("s".to_string(), target, version, 0);
            }
            assert_eq!(booted.query_target("s", None).unwrap(), Some(b));
        }
    }

    #[test]
    fn commit_outranks_concurrent_peer_binding_while_initializing() {
        let ours = AffinityTarget::new(1, Some(0));
        for accept_worker in [true, false] {
            let table =
                SessionAffinity::with_manual_clock(SessionAffinityConfig::new(TTL), Instant::now())
                    .expect("table");
            let published = Arc::new(PublishedBindings::default());
            assert!(table.enable_replication(1, published.clone()));

            let mut hold = held(&table);
            let (_, stamped) = hold.stamp_version(ours).expect("stamp");
            let peer = AffinityVersion {
                sequence: stamped.sequence + 5,
                writer_id: 2,
            };
            apply_bus_update(
                &table,
                &|_| accept_worker,
                SessionAffinityUpdate {
                    session_id: "s".to_string(),
                    worker_id: 9,
                    dp_rank: Some(0),
                    sequence: peer.sequence,
                    writer_id: peer.writer_id,
                },
            );
            let lease = table.commit(hold, ours).expect("commit");
            let (target, version) = published.last();
            assert_eq!(target, ours);
            assert!(
                version > peer,
                "accept_worker={accept_worker}: {version:?} must outrank {peer:?}"
            );
            drop(lease);
        }
    }

    #[test]
    fn apply_recovered_binding_discounts_idle_ms_and_resolves_soft_rebind_by_version() {
        let start = Instant::now();
        let t = SessionAffinity::with_manual_clock(SessionAffinityConfig::new(TTL), start)
            .expect("manual table");

        assert_eq!(
            t.apply_recovered_binding(
                "s1".to_string(),
                AffinityTarget::new(1, Some(0)),
                AffinityVersion {
                    sequence: 10,
                    writer_id: 1,
                },
                4_000,
            ),
            ReplicaApplyOutcome::Inserted
        );
        assert_eq!(
            t.apply_recovered_binding(
                "s1".to_string(),
                AffinityTarget::new(2, Some(0)),
                AffinityVersion {
                    sequence: 20,
                    writer_id: 1,
                },
                3_000,
            ),
            ReplicaApplyOutcome::ReplacedNewer
        );
        assert_eq!(
            t.query_target("s1", None).unwrap(),
            Some(AffinityTarget::new(2, Some(0)))
        );

        // Already-expired entry (idle_ms >= ttl) is skipped but still advances clock.
        assert_eq!(
            t.apply_recovered_binding(
                "expired".to_string(),
                AffinityTarget::new(3, Some(0)),
                AffinityVersion {
                    sequence: 500,
                    writer_id: 2,
                },
                10_000,
            ),
            ReplicaApplyOutcome::IgnoredExpired
        );
        assert_eq!(t.query_target("expired", None).unwrap(), None);
        assert!(t.peek_sequence() > 500);

        // Advance 7s: s1 (7s remaining after 3s idle) expires cleanly.
        t.advance_clock(start + Duration::from_secs(7)).unwrap();
        assert_eq!(t.query_target("s1", None).unwrap(), None);
    }
}
