// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A pool store over a table that every replica shares, which it polls: the
//! part of a shared registration store that does not depend on the database.
//! A [`PoolTable`] writes one item per pool and reads them all back; this
//! module decides from those items which pools are live, keeps each
//! replica's view of them current, and tells watchers what changed. Design:
//! `lib/global/discovery-service/docs/dynamodb-store.md`.
//!
//! Each item holds its pool's registration, when it was last renewed, and the
//! lease its writer granted ([`Stored`]). A reader decides on its own clock
//! which pools are live, so the store never expires anything; the table's own
//! TTL removes items that nobody has renewed for [`GC_AFTER`].
//!
//! Every replica reads the same items, so a new replica lists every pool at
//! once. Its lists are still `Estimated` for one lease after it starts, as
//! with the memory store: while a rollout moves the service to a table, from
//! memory or from another table, PoolRelays that still register with the old
//! replicas are missing from it. After a failed call to the table, lists are
//! `Estimated` until a lease has passed since reads recovered: no PoolRelay
//! could renew meanwhile, so items may have lapsed. While polls fail,
//! watchers are told the view is `Estimated`, and pools drop out of it as
//! their leases lapse on this replica's clock.
//!
//! With a table replicated across regions, another region's writes arrive
//! late when replication lags. Each item records the region it was written
//! through, and a pool written through another region than the one this
//! replica reads from stays listed for [`PolledConfig::replication_grace`]
//! past its lease, while lists are `Estimated`, rather than being dropped as
//! expired while it still heartbeats there.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::Duration;

use crate::pool_discovery::{
    Completeness, Directory, DiscoveryError, Lease, PoolEvent, PoolListing, PoolRegistrar,
    PoolRegistration, Snapshot, WatchEvent, WatchStream,
};
use async_trait::async_trait;
use dynamo_global_common::PoolKey;
use tokio::sync::broadcast;
use tokio_util::sync::CancellationToken;

use super::clock::{Clock, millis};
use super::memory::{listing, sorted};
use super::stream::{EVENT_BUFFER, watch_stream};

/// How long after its last registration an item stays in the table, through
/// the table's TTL. Garbage collection only: leases decide which pools are
/// live.
pub const GC_AFTER: Duration = Duration::from_secs(7 * 86_400);

/// The shortest poll interval, so a zero interval does not poll back to back.
const MIN_POLL_INTERVAL: Duration = Duration::from_millis(10);
/// The longest wait between polls while they fail.
const MAX_POLL_BACKOFF: Duration = Duration::from_secs(30);

/// Whether a pool registered at `renewed_at_ms` with a lease of `lease_s`
/// seconds is live at `now_ms`, allowing `skew` between the writer's clock
/// and the reader's.
pub fn is_live(renewed_at_ms: u64, lease_s: u64, skew: Duration, now_ms: u64) -> bool {
    live_until_ms(renewed_at_ms, lease_s, skew) >= now_ms
}

/// The last Unix millisecond at which a pool registered at `renewed_at_ms`
/// with a lease of `lease_s` seconds is live, allowing `skew`.
pub fn live_until_ms(renewed_at_ms: u64, lease_s: u64, skew: Duration) -> u64 {
    renewed_at_ms
        .saturating_add(lease_s.saturating_mul(1_000))
        .saturating_add(millis(skew))
}

/// blake3 hex of a registration's JSON.
pub fn hash(registration_json: &str) -> String {
    blake3::hash(registration_json.as_bytes())
        .to_hex()
        .to_string()
}

/// A registration to store, with this replica's time and lease. Its lists
/// are sorted, so the same pool always has the same JSON and hash.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Record {
    pub registration: PoolRegistration,
    /// The registration as JSON.
    pub json: String,
    /// [`hash`] of `json`.
    pub hash: String,
    /// Unix milliseconds on the writer's clock.
    pub renewed_at_ms: u64,
    /// The lease the writer granted, in seconds.
    pub lease_s: u64,
}

impl Record {
    fn new(
        registration: PoolRegistration,
        renewed_at_ms: u64,
        lease_s: u64,
    ) -> Result<Self, DiscoveryError> {
        let json = serde_json::to_string(&registration).map_err(|error| {
            DiscoveryError::Unavailable(
                anyhow::Error::new(error).context("encode the registration"),
            )
        })?;
        Ok(Self {
            hash: hash(&json),
            json,
            registration,
            renewed_at_ms,
            lease_s,
        })
    }
}

/// A pool's item as read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Stored {
    pub registration: PoolRegistration,
    pub hash: String,
    pub renewed_at_ms: u64,
    pub lease_s: u64,
    /// The region the last registration was written through. `None` for an
    /// item written before the store recorded it, or by a writer that did
    /// not know it.
    pub written_in: Option<String>,
}

impl Stored {
    pub fn is_live(&self, skew: Duration, now_ms: u64) -> bool {
        is_live(self.renewed_at_ms, self.lease_s, skew, now_ms)
    }

    /// The last Unix millisecond at which this pool is live, unless it is
    /// renewed.
    pub fn live_until_ms(&self, skew: Duration) -> u64 {
        live_until_ms(self.renewed_at_ms, self.lease_s, skew)
    }
}

/// Where a [`PolledPoolStore`] keeps its items: one per pool, in a table
/// that every replica shares.
#[async_trait]
pub(crate) trait PoolTable: Send + Sync + 'static {
    /// The table, for errors and logs, as `DynamoDB table pools`.
    fn name(&self) -> &str;

    /// Refuses a pool that the table could never store, before any write,
    /// so that the PoolRelay learns why rather than seeing an outage.
    fn check(&self, _key: &PoolKey) -> Result<(), DiscoveryError> {
        Ok(())
    }

    /// Stores `record` with the region this write goes through. No
    /// condition: the whole item is last writer wins.
    async fn write(&self, record: &Record) -> Result<(), DiscoveryError>;

    /// Every pool's item, live or not, and the region of the table replica
    /// that served this read, if known. An item that does not decode is
    /// skipped with a warning, so one bad write cannot hide every pool.
    /// The read sees every write that the replica it reads took before the
    /// read began. An item written through another region than the one that
    /// served the read, or read from a region that is not known, gets the
    /// replication grace.
    async fn read(&self) -> Result<(Vec<Stored>, Option<String>), DiscoveryError>;
}

/// How a [`PolledPoolStore`] reads its table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PolledConfig {
    /// How often a watch reads the table again. At least 10 ms.
    pub poll_interval: Duration,
    /// Clock skew between replicas that a lease allows.
    pub lease_skew: Duration,
    /// With a table replicated across regions, how long past its lease and
    /// the skew a pool stays listed when its last registration was written
    /// through another region than the one this replica reads: that
    /// region's later renewals may still be on their way. Lists are
    /// `Estimated` while such a pool is listed. Zero drops it when its lease
    /// lapses.
    pub replication_grace: Duration,
}

/// Pool registrations in a shared table. Any number of stores, in any
/// number of processes and regions, may share it.
///
/// Any caller may register any pool: V1 assumes a trusted network, and
/// several PoolRelay replicas may register the same pool. The last write
/// wins, so they must send the same registration, lists in any order. The
/// store warns about a pool whose registration keeps switching between two
/// versions.
pub(crate) struct PolledPoolStore {
    lease: Lease,
    poll_interval: Duration,
    shared: Arc<Shared>,
    polling: OnceLock<()>,
    stop: CancellationToken,
}

/// What a read of the table lists.
struct Read {
    /// Each pool, with the last Unix millisecond at which it is listed
    /// unless renewed.
    pools: Vec<(Stored, u64)>,
    /// A pool past its lease is listed because another region's renewal may
    /// be late, so the list may be wrong.
    on_trust: bool,
}

/// What the store and its poller share. The poller holds this, not the
/// store, so dropping the store stops it.
struct Shared {
    table: Arc<dyn PoolTable>,
    clock: Arc<dyn Clock>,
    lease_skew: Duration,
    /// [`PolledConfig::replication_grace`].
    replication_grace: Duration,
    /// The lease the store grants, in milliseconds. Lists are `Estimated` for
    /// this long after the store was made, and after reads recover.
    lease_ms: u64,
    watched: Mutex<Watched>,
    /// One refresh at a time, so each applies a newer read than the last.
    refreshing: tokio::sync::Mutex<()>,
    /// Sent while holding the `watched` lock, so a subscriber that snapshots
    /// and subscribes under it misses no event and sees none twice.
    events: broadcast::Sender<PoolEvent>,
}

/// The pools this replica's watchers know: the live ones as of the last
/// poll, and the ones this replica registered since. Also whether this
/// replica's lists are complete, which `list` shares.
#[derive(Debug, Default)]
struct Watched {
    /// `None` until the first poll.
    pools: Option<HashMap<PoolKey, Seen>>,
    /// Counts this replica's registrations.
    writes: u64,
    /// Watchers have been told that the view is complete.
    exact: bool,
    /// While reads of the table succeed, lists are `Exact` from this time
    /// on, in Unix milliseconds on the store's clock: one lease after the
    /// store was made, or after reads recovered from a failed call.
    complete_at_ms: u64,
    /// A call to the table failed, and no read has succeeded since.
    failing: bool,
    /// Pools whose registration switches back and forth.
    flaps: Flaps,
}

/// Changes in a row back to the version before that make a pool's
/// registration flap. One is a rollback, as of a model changed and changed
/// back.
const FLAPPING_AFTER: u32 = 2;

/// Notices a pool whose registration keeps switching between two versions,
/// as when its PoolRelays send different registrations and each write
/// replaces the other's. Watchers then see the pool change at almost every
/// poll.
#[derive(Debug, Default)]
struct Flaps {
    pools: HashMap<PoolKey, Flap>,
}

#[derive(Debug)]
struct Flap {
    /// The pool's version, by hash, before its last change.
    before: String,
    /// Changes in a row that went back to the version before.
    returns: u32,
    /// The warning has been logged.
    warned: bool,
}

impl Flaps {
    /// Records that `key` changed from version `from` to `to`. True once per
    /// pool, when its changes have gone back to the version before
    /// [`FLAPPING_AFTER`] times in a row.
    fn changed(&mut self, key: &PoolKey, from: &str, to: &str) -> bool {
        let flap = self.pools.entry(key.clone()).or_insert_with(|| Flap {
            before: String::new(),
            returns: 0,
            warned: false,
        });
        flap.returns = if flap.before == to {
            flap.returns.saturating_add(1)
        } else {
            0
        };
        from.clone_into(&mut flap.before);
        if flap.returns < FLAPPING_AFTER || flap.warned {
            return false;
        }
        flap.warned = true;
        true
    }

    /// Forgets a pool that is gone, so it starts over if it comes back.
    fn forget(&mut self, key: &PoolKey) {
        self.pools.remove(key);
    }
}

#[derive(Clone, Debug)]
struct Seen {
    listing: PoolListing,
    hash: String,
    /// When the registration was renewed, in Unix milliseconds on its
    /// writer's clock.
    renewed_at_ms: u64,
    /// `writes` when this replica last registered the pool, until a read
    /// shows that registration or a later one; 0 if a poll set it.
    written: u64,
    /// The last Unix millisecond at which the view lists the pool unless it
    /// is renewed: its renewal plus its lease and the skew, and for a pool
    /// written through another region, the replication grace too.
    live_until_ms: u64,
    /// The last Unix millisecond its own lease and the skew cover. Earlier
    /// than `live_until_ms` only for a pool from another region, which is
    /// listed on trust in between.
    lease_until_ms: u64,
}

impl Watched {
    fn snapshot(&self) -> Option<Snapshot<PoolListing>> {
        let pools = self.pools.as_ref()?;
        Some(Snapshot {
            items: pools.values().map(|seen| seen.listing.clone()).collect(),
            completeness: if self.exact {
                Completeness::Exact
            } else {
                Completeness::Estimated
            },
        })
    }

    /// What `list` serves from the view at `now_ms`; `None` before the first
    /// poll. A pool whose lease has lapsed since the last poll is left out
    /// at once, as a read of the table would. The list is `Exact` only while
    /// watchers were told so, no call to the table has failed since, no pool
    /// is listed past its own lease, and no pool has lapsed since the last
    /// poll, which may have missed its renewal.
    fn listed(&self, now_ms: u64) -> Option<Snapshot<PoolListing>> {
        let pools = self.pools.as_ref()?;
        let mut on_trust = false;
        let items = pools
            .values()
            .filter(|seen| seen.live_until_ms >= now_ms)
            .map(|seen| {
                on_trust |= seen.lease_until_ms < now_ms;
                seen.listing.clone()
            })
            .collect();
        // Renewals through other replicas show only at the next poll, so a
        // pool that lapsed since the last one may still be live.
        let lapsed = pools.values().any(|seen| seen.live_until_ms < now_ms);
        let exact = self.exact && !self.failing && !on_trust && !lapsed;
        Some(Snapshot {
            items,
            completeness: if exact {
                Completeness::Exact
            } else {
                Completeness::Estimated
            },
        })
    }

    /// Records a call to the table that failed.
    fn failed(&mut self) {
        self.failing = true;
    }

    /// Records a read of the table that began at `read_at_ms` and succeeded,
    /// and returns how complete a list from it is. After a failed call, lists
    /// stay `Estimated` for one more lease: PoolRelays could not renew while
    /// the table could not be reached, so their items may have lapsed until
    /// they register again.
    fn read(&mut self, read_at_ms: u64, lease_ms: u64) -> Completeness {
        if self.failing {
            self.failing = false;
            self.complete_at_ms = self.complete_at_ms.max(read_at_ms.saturating_add(lease_ms));
        }
        if read_at_ms >= self.complete_at_ms {
            Completeness::Exact
        } else {
            Completeness::Estimated
        }
    }

    /// Sets whether the view is complete. On a change, once there is a view,
    /// returns the `Resync` that tells watchers.
    fn set_completeness(&mut self, completeness: Completeness) -> Option<PoolEvent> {
        let exact = completeness == Completeness::Exact;
        if self.pools.is_none() || self.exact == exact {
            return None;
        }
        self.exact = exact;
        self.snapshot().map(WatchEvent::Resync)
    }

    /// Drops the pools whose leases have lapsed at `now_ms`, with a `Removed`
    /// for each. While the table cannot be read, no renewal shows, and the
    /// view would otherwise keep every pool for as long as reads fail.
    fn expire(&mut self, now_ms: u64) -> Vec<PoolEvent> {
        let Some(pools) = self.pools.as_mut() else {
            return Vec::new();
        };
        let mut removed = Vec::new();
        pools.retain(|key, seen| {
            let live = seen.live_until_ms >= now_ms;
            if !live {
                removed.push(WatchEvent::Removed(key.clone()));
            }
            live
        });
        removed
    }

    /// Replaces the pools with the live ones a poll read at `now_ms`, and
    /// returns the events that turn one view into the other. A registration
    /// this replica wrote stays, while its lease lasts, until a read shows it
    /// or a later renewal: the read may have begun before the write, or come
    /// from a table replica that the write has not reached yet.
    fn apply_poll(&mut self, mut live: HashMap<PoolKey, Seen>, now_ms: u64) -> Vec<PoolEvent> {
        let before = self.pools.take().unwrap_or_default();
        for (key, seen) in &before {
            let shown = live
                .get(key)
                .is_some_and(|read| read.renewed_at_ms >= seen.renewed_at_ms);
            if seen.written > 0 && !shown && seen.live_until_ms >= now_ms {
                live.insert(key.clone(), seen.clone());
            }
        }
        let mut events = Vec::new();
        for key in before.keys().filter(|key| !live.contains_key(*key)) {
            self.flaps.forget(key);
            events.push(WatchEvent::Removed(key.clone()));
        }
        for (key, seen) in &live {
            match before.get(key) {
                Some(old) if old.hash == seen.hash => {}
                Some(old) => {
                    self.changed(key, &old.hash, &seen.hash);
                    events.push(WatchEvent::Upserted(seen.listing.clone()));
                }
                None => events.push(WatchEvent::Upserted(seen.listing.clone())),
            }
        }
        self.pools = Some(live);
        events
    }

    /// Records that a pool's registration changed, and warns, once, about a
    /// pool whose registration keeps switching between two versions.
    fn changed(&mut self, key: &PoolKey, from: &str, to: &str) {
        if self.flaps.changed(key, from, to) {
            tracing::warn!(
                ?key,
                "this pool's registration keeps switching between two versions, so watchers \
                 see it change at almost every poll. Its PoolRelays send different registrations, \
                 and each write replaces the other's: every PoolRelay of a pool must send the same \
                 model, capabilities, capacity, location and frontends."
            );
        }
    }

    /// Records a registration this replica stored, renewed at
    /// `renewed_at_ms` and live until `live_until_ms`. Returns the `Upserted`
    /// that watchers need, unless they already have the pool as it is.
    fn apply_write(
        &mut self,
        listing: PoolListing,
        hash: String,
        renewed_at_ms: u64,
        live_until_ms: u64,
    ) -> Option<PoolEvent> {
        self.writes += 1;
        let before = self
            .pools
            .as_ref()?
            .get(&listing.key)
            .map(|seen| seen.hash.clone());
        if let Some(before) = &before
            && *before != hash
        {
            self.changed(&listing.key, before, &hash);
        }
        let changed = before.is_none_or(|before| before != hash);
        let event = changed.then(|| WatchEvent::Upserted(listing.clone()));
        let pools = self.pools.as_mut()?;
        pools.insert(
            listing.key.clone(),
            Seen {
                listing,
                hash,
                renewed_at_ms,
                written: self.writes,
                live_until_ms,
                lease_until_ms: live_until_ms,
            },
        );
        event
    }
}

impl PolledPoolStore {
    /// A store over `table`. It neither creates nor checks the table. Its
    /// lists are `Estimated` until a lease has passed on `clock`.
    pub fn new(
        lease: Lease,
        config: PolledConfig,
        table: Arc<dyn PoolTable>,
        clock: Arc<dyn Clock>,
    ) -> Self {
        let lease_ms = millis(lease.duration());
        let watched = Watched {
            complete_at_ms: clock.now_ms().saturating_add(lease_ms),
            ..Watched::default()
        };
        Self {
            lease,
            poll_interval: config.poll_interval.max(MIN_POLL_INTERVAL),
            shared: Arc::new(Shared {
                table,
                clock,
                lease_skew: config.lease_skew,
                replication_grace: config.replication_grace,
                lease_ms,
                watched: Mutex::new(watched),
                refreshing: tokio::sync::Mutex::new(()),
                events: broadcast::channel(EVENT_BUFFER).0,
            }),
            polling: OnceLock::new(),
            stop: CancellationToken::new(),
        }
    }

    pub fn lease(&self) -> Lease {
        self.lease
    }

    pub fn poll_interval(&self) -> Duration {
        self.poll_interval
    }

    pub fn clock(&self) -> Arc<dyn Clock> {
        Arc::clone(&self.shared.clock)
    }

    /// Every trait method runs in a Tokio runtime, so the spawn is safe.
    fn ensure_polling(&self) {
        self.polling.get_or_init(|| {
            tokio::spawn(poll(
                Arc::clone(&self.shared),
                self.poll_interval,
                self.stop.clone(),
            ));
        });
    }
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Watched> {
        self.watched.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The pools to list, on this replica's clock. A failed read is recorded,
    /// so that lists stay `Estimated` until a lease after reads recover.
    async fn live(&self) -> Result<Read, DiscoveryError> {
        let (stored, read_region) = match self.table.read().await {
            Ok(read) => read,
            Err(error) => {
                self.lock().failed();
                return Err(error);
            }
        };
        Ok(self.select(stored, read_region.as_deref(), self.clock.now_ms()))
    }

    /// The pools that items list at `now_ms`: those whose lease and skew
    /// have not run out, and, on trust, those written through another
    /// region's replica that are still within the replication grace.
    fn select(&self, stored: Vec<Stored>, read_region: Option<&str>, now_ms: u64) -> Read {
        let mut on_trust = false;
        let pools = stored
            .into_iter()
            .filter_map(|item| {
                let listed_until_ms = self.listed_until_ms(&item, read_region);
                if listed_until_ms < now_ms {
                    return None;
                }
                on_trust |= !item.is_live(self.lease_skew, now_ms);
                Some((item, listed_until_ms))
            })
            .collect();
        Read { pools, on_trust }
    }

    /// The last Unix millisecond at which `item`'s pool is listed unless it
    /// is renewed: when its lease and the skew run out, or, if it was
    /// written through another region than `read_region`, the one that
    /// served the read, the replication grace later, since that region's
    /// renewals may be late. A read from a region that is not known gets the
    /// grace too; an item written before the store recorded its region does
    /// not.
    fn listed_until_ms(&self, item: &Stored, read_region: Option<&str>) -> u64 {
        let live_until_ms = item.live_until_ms(self.lease_skew);
        let from_another_region = match (item.written_in.as_deref(), read_region) {
            (Some(writer), Some(reader)) => writer != reader,
            (Some(_), None) => true,
            (None, _) => false,
        };
        if from_another_region {
            live_until_ms.saturating_add(millis(self.replication_grace))
        } else {
            live_until_ms
        }
    }

    /// Reads the table and tells watchers what changed since the last read,
    /// and when the view becomes complete or stops being complete.
    async fn refresh(&self) -> Result<(), DiscoveryError> {
        let _one_at_a_time = self.refreshing.lock().await;
        // Before the read: a read that began before the lists became complete
        // may miss a PoolRelay that wrote meanwhile.
        let read_at_ms = self.clock.now_ms();
        let read = self.live().await?;
        let on_trust = read.on_trust;
        let live = read
            .pools
            .into_iter()
            .map(|(item, listed_until_ms)| {
                let seen = Seen {
                    listing: listing(&item.registration),
                    live_until_ms: listed_until_ms,
                    lease_until_ms: item.live_until_ms(self.lease_skew),
                    hash: item.hash,
                    renewed_at_ms: item.renewed_at_ms,
                    written: 0,
                };
                (item.registration.key, seen)
            })
            .collect();
        let mut watched = self.lock();
        let completeness = match watched.read(read_at_ms, self.lease_ms) {
            _ if on_trust => Completeness::Estimated,
            completeness => completeness,
        };
        let mut events = watched.apply_poll(live, self.clock.now_ms());
        // After the poll's changes, so a `Resync` holds the new view.
        events.extend(watched.set_completeness(completeness));
        for event in events {
            // No subscribers is not an error.
            let _ = self.events.send(event);
        }
        Ok(())
    }

    /// What `list` serves now from the view; `None` before the first poll.
    fn listed(&self) -> Option<Snapshot<PoolListing>> {
        let now_ms = self.clock.now_ms();
        self.lock().listed(now_ms)
    }

    /// After a failed poll: drops the pools whose leases have lapsed, and
    /// tells watchers that the view is no longer complete. Nobody can renew
    /// or confirm a pool while the table cannot be reached.
    fn outage(&self) {
        let now_ms = self.clock.now_ms();
        let mut watched = self.lock();
        let mut events = watched.expire(now_ms);
        events.extend(watched.set_completeness(Completeness::Estimated));
        for event in events {
            // No subscribers is not an error.
            let _ = self.events.send(event);
        }
    }
}

/// Refreshes every `every` until `stop`. After a failed refresh, the view
/// drops the pools whose leases have lapsed and stops being complete, and
/// the next refresh waits twice as long, up to [`MAX_POLL_BACKOFF`].
async fn poll(shared: Arc<Shared>, every: Duration, stop: CancellationToken) {
    let mut failures: u32 = 0;
    loop {
        let refreshed = tokio::select! {
            biased;
            () = stop.cancelled() => return,
            refreshed = async {
                tokio::time::sleep(backoff(every, failures)).await;
                shared.refresh().await
            } => refreshed,
        };
        match refreshed {
            Ok(()) if failures > 0 => {
                tracing::info!(
                    table = shared.table.name(),
                    failures,
                    "reading the table works again"
                );
                failures = 0;
            }
            Ok(()) => {}
            Err(error) => {
                failures = failures.saturating_add(1);
                if failures == 1 {
                    tracing::warn!(
                        ?error,
                        table = shared.table.name(),
                        "cannot poll the table; retrying with backoff"
                    );
                } else {
                    tracing::debug!(
                        ?error,
                        table = shared.table.name(),
                        failures,
                        "cannot poll the table"
                    );
                }
                shared.outage();
            }
        }
    }
}

/// `every`, doubled for each failure in a row, up to [`MAX_POLL_BACKOFF`] or
/// `every` if that is longer.
fn backoff(every: Duration, failures: u32) -> Duration {
    let factor = 1_u32.checked_shl(failures).unwrap_or(u32::MAX);
    every
        .saturating_mul(factor)
        .min(MAX_POLL_BACKOFF.max(every))
}

impl Drop for PolledPoolStore {
    fn drop(&mut self) {
        self.stop.cancel();
    }
}

#[async_trait]
impl PoolRegistrar for PolledPoolStore {
    /// Stores the registration with this replica's time and lease. An
    /// unchanged pool only renews its lease. A pool that this replica's
    /// watchers do not have as it is now gets an `Upserted` at once; other
    /// replicas' watchers learn of it at their next poll. Lists in another
    /// order are not a change.
    async fn register(&self, registration: PoolRegistration) -> Result<Lease, DiscoveryError> {
        let registration = sorted(registration);
        self.shared.table.check(&registration.key)?;
        let now_ms = self.shared.clock.now_ms();
        let record = Record::new(registration, now_ms, self.lease.duration().as_secs())?;
        if let Err(error) = self.shared.table.write(&record).await {
            // PoolRelays may not be able to renew, so their items may lapse.
            self.shared.lock().failed();
            return Err(error);
        }
        let live_until_ms = live_until_ms(now_ms, record.lease_s, self.shared.lease_skew);
        let mut watched = self.shared.lock();
        if let Some(event) = watched.apply_write(
            listing(&record.registration),
            record.hash,
            now_ms,
            live_until_ms,
        ) {
            // No subscribers is not an error.
            let _ = self.shared.events.send(event);
        }
        Ok(self.lease)
    }
}

#[async_trait]
impl Directory<PoolListing, PoolKey> for PolledPoolStore {
    /// The live pools, from this replica's view of the table, which a poll
    /// every [`PolledConfig::poll_interval`] keeps current and this
    /// replica's registrations update at once. The first call reads the
    /// table and starts the polls, so a request costs no read of its own. A
    /// pool registered through another replica shows within a poll interval;
    /// one whose lease lapses is left out at once. `Estimated` until a lease
    /// has passed since the store was made, after a failed call to the table
    /// until a lease has passed since reads recovered, and while a pool is
    /// listed on trust; `Exact` otherwise. Fails only if the first read
    /// does.
    async fn list(&self) -> Result<Snapshot<PoolListing>, DiscoveryError> {
        self.ensure_polling();
        if let Some(snapshot) = self.shared.listed() {
            return Ok(snapshot);
        }
        // Before the first poll: read the table now, which starts the view.
        self.shared.refresh().await?;
        self.shared.listed().ok_or_else(|| {
            DiscoveryError::Unavailable(anyhow::anyhow!(
                "no view of {} after reading it",
                self.shared.table.name()
            ))
        })
    }

    /// Reads the table, then follows it by polling every
    /// [`PolledConfig::poll_interval`], and this replica's registrations at
    /// once. A `Resync` tells watchers each time the view becomes complete or
    /// stops being complete, as `list` decides. While polls fail, the view
    /// drops pools as their leases lapse. Fails if the first read does; later
    /// failed polls leave the stream open.
    async fn list_and_watch(
        &self,
        cancel_token: Option<CancellationToken>,
    ) -> Result<WatchStream<PoolListing, PoolKey>, DiscoveryError> {
        self.shared.refresh().await?;
        self.ensure_polling();
        let shared = Arc::clone(&self.shared);
        Ok(watch_stream(
            move || {
                let watched = shared.lock();
                (shared.events.subscribe(), watched.snapshot())
            },
            cancel_token.unwrap_or_default(),
            self.stop.clone(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicBool, Ordering};

    use dynamo_global_common::PoolLocation;

    use super::*;
    use crate::backends::clock::ManualClock;

    fn key(dgd: &str) -> PoolKey {
        PoolKey::new("west", "dynamo", dgd).unwrap()
    }

    fn pool(dgd: &str, model: &str) -> PoolListing {
        PoolListing {
            key: key(dgd),
            location: PoolLocation {
                region: "us-west-2".to_owned(),
                availability_zone: None,
                datacenter: None,
            },
            model: Some(model.to_owned()),
            capabilities: Vec::new(),
            frontends: Vec::new(),
            capacity: Vec::new(),
            relay_identities: Vec::new(),
        }
    }

    /// A poll's view of `pools`, as `(dgd, model)`, with the model as hash.
    fn polled(pools: &[(&str, &str)]) -> HashMap<PoolKey, Seen> {
        polled_renewed_at(pools, 0)
    }

    /// As [`polled`], each renewed at `renewed_at_ms`.
    fn polled_renewed_at(pools: &[(&str, &str)], renewed_at_ms: u64) -> HashMap<PoolKey, Seen> {
        pools
            .iter()
            .map(|(dgd, model)| {
                let seen = Seen {
                    listing: pool(dgd, model),
                    hash: (*model).to_owned(),
                    renewed_at_ms,
                    written: 0,
                    live_until_ms: u64::MAX,
                    lease_until_ms: u64::MAX,
                };
                (key(dgd), seen)
            })
            .collect()
    }

    /// Events as `+dgd/model` and `-dgd`, in any order.
    fn described(events: &[PoolEvent]) -> HashSet<String> {
        events
            .iter()
            .map(|event| match event {
                WatchEvent::Upserted(listing) => format!(
                    "+{}/{}",
                    listing.key.dgd_name(),
                    listing.model.as_deref().unwrap_or_default()
                ),
                WatchEvent::Removed(key) => format!("-{}", key.dgd_name()),
                WatchEvent::Resync(_) => "resync".to_owned(),
            })
            .collect()
    }

    fn set(events: &[&str]) -> HashSet<String> {
        events.iter().map(|event| (*event).to_owned()).collect()
    }

    #[test]
    fn a_poll_publishes_what_changed_since_the_last() {
        let mut watched = Watched::default();
        assert!(watched.snapshot().is_none());
        let first = watched.apply_poll(polled(&[("a", "m1"), ("b", "m1"), ("c", "m1")]), 0);
        assert_eq!(described(&first), set(&["+a/m1", "+b/m1", "+c/m1"]));

        // `a` is renewed, `b` changes, `c` expires or goes away, `d` is new.
        let second = watched.apply_poll(polled(&[("a", "m1"), ("b", "m2"), ("d", "m1")]), 0);
        assert_eq!(described(&second), set(&["+b/m2", "-c", "+d/m1"]));
        let snapshot = watched.snapshot().unwrap();
        assert_eq!(snapshot.completeness, Completeness::Estimated);
        let mut listed: Vec<String> = snapshot
            .items
            .iter()
            .map(|listing| listing.key.dgd_name().to_owned())
            .collect();
        listed.sort();
        assert_eq!(listed, ["a", "b", "d"]);

        // The same view again publishes nothing.
        let third = watched.apply_poll(polled(&[("a", "m1"), ("b", "m2"), ("d", "m1")]), 0);
        assert!(third.is_empty());
    }

    #[test]
    fn watchers_learn_when_the_view_turns_complete_and_back() {
        let mut watched = Watched::default();
        // Before the first poll there is no view to tell about.
        assert!(watched.set_completeness(Completeness::Exact).is_none());
        let _ = watched.apply_poll(polled(&[("a", "m1")]), 0);
        assert_eq!(
            watched.snapshot().unwrap().completeness,
            Completeness::Estimated
        );

        let Some(WatchEvent::Resync(complete)) = watched.set_completeness(Completeness::Exact)
        else {
            panic!("expected a Resync");
        };
        assert_eq!(complete.completeness, Completeness::Exact);
        assert_eq!(complete.items.len(), 1);
        // Only a change is published.
        assert!(watched.set_completeness(Completeness::Exact).is_none());

        let Some(WatchEvent::Resync(partial)) = watched.set_completeness(Completeness::Estimated)
        else {
            panic!("expected a Resync");
        };
        assert_eq!(partial.completeness, Completeness::Estimated);
        assert_eq!(partial.items.len(), 1);
    }

    #[test]
    fn while_the_table_cannot_be_read_lapsed_pools_drop_out() {
        let mut watched = Watched::default();
        let mut view = polled(&[("a", "m1"), ("b", "m1")]);
        view.get_mut(&key("a")).unwrap().live_until_ms = 17_000;
        view.get_mut(&key("b")).unwrap().live_until_ms = 30_000;
        let _ = watched.apply_poll(view, 0);
        // At 17 s `a` is still live; just after, nothing can have renewed it.
        assert!(watched.expire(17_000).is_empty());
        assert_eq!(described(&watched.expire(17_001)), set(&["-a"]));
        assert!(watched.expire(17_001).is_empty());
        let listed: Vec<_> = watched.snapshot().unwrap().items;
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].key, key("b"));
    }

    #[test]
    fn a_registration_is_published_unless_watchers_have_it() {
        let mut watched = Watched::default();
        // Before the first poll nobody watches, so nothing is published.
        assert!(
            watched
                .apply_write(pool("a", "m1"), "m1".to_owned(), 0, u64::MAX)
                .is_none()
        );
        let _ = watched.apply_poll(polled(&[("a", "m1")]), 0);

        assert!(
            watched
                .apply_write(pool("a", "m1"), "m1".to_owned(), 0, u64::MAX)
                .is_none()
        );
        let changed = watched.apply_write(pool("a", "m2"), "m2".to_owned(), 0, u64::MAX);
        assert_eq!(described(&Vec::from_iter(changed)), set(&["+a/m2"]));
        let added = watched.apply_write(pool("b", "m1"), "m1".to_owned(), 0, u64::MAX);
        assert_eq!(described(&Vec::from_iter(added)), set(&["+b/m1"]));
    }

    #[test]
    fn a_poll_does_not_undo_a_registration_it_has_not_seen() {
        let mut watched = Watched::default();
        let _ = watched.apply_poll(polled_renewed_at(&[("a", "m1")], 1_000), 1_000);
        // At 2 s this replica registers a change and a new pool, live until
        // 19 s.
        let _ = watched.apply_write(pool("a", "m2"), "m2".to_owned(), 2_000, 19_000);
        let _ = watched.apply_write(pool("b", "m1"), "m1".to_owned(), 2_000, 19_000);
        // A read that began before them, or that came from a table replica
        // they have not reached yet, undoes neither.
        for now_ms in [3_000, 10_000] {
            let stale = watched.apply_poll(polled_renewed_at(&[("a", "m1")], 1_000), now_ms);
            assert!(stale.is_empty(), "{:?}", described(&stale));
        }

        // A read that shows a later renewal decides: here another replica
        // changed `a` again.
        let next = watched.apply_poll(polled_renewed_at(&[("a", "m3")], 2_500), 11_000);
        assert_eq!(described(&next), set(&["+a/m3"]));
        // `b`, which no read has shown, goes when its lease lapses.
        let lapsed = watched.apply_poll(polled_renewed_at(&[("a", "m3")], 2_500), 19_001);
        assert_eq!(described(&lapsed), set(&["-b"]));
    }

    #[test]
    fn a_read_that_shows_a_registration_takes_over_from_it() {
        let mut watched = Watched::default();
        let _ = watched.apply_poll(polled(&[]), 0);
        let _ = watched.apply_write(pool("a", "m1"), "m1".to_owned(), 2_000, 19_000);
        let shown = watched.apply_poll(polled_renewed_at(&[("a", "m1")], 2_000), 3_000);
        assert!(shown.is_empty(), "{:?}", described(&shown));
        // Once a read has shown it, a later read without it removes it.
        let gone = watched.apply_poll(polled(&[]), 4_000);
        assert_eq!(described(&gone), set(&["-a"]));
    }

    #[test]
    fn failed_polls_back_off() {
        let every = Duration::from_secs(2);
        assert_eq!(backoff(every, 0), every);
        assert_eq!(backoff(every, 1), Duration::from_secs(4));
        assert_eq!(backoff(every, 3), Duration::from_secs(16));
        assert_eq!(backoff(every, 4), MAX_POLL_BACKOFF);
        assert_eq!(backoff(every, u32::MAX), MAX_POLL_BACKOFF);
        // An interval above the cap is kept.
        let long = Duration::from_secs(60);
        assert_eq!(backoff(long, 5), long);
    }

    /// A table that reads from us-west-2 and holds nothing, or fails every
    /// call while `down`, and refuses pools named `refused`.
    #[derive(Default)]
    struct FakeTable {
        down: AtomicBool,
    }

    #[async_trait]
    impl PoolTable for FakeTable {
        fn name(&self) -> &str {
            "fake table"
        }

        fn check(&self, key: &PoolKey) -> Result<(), DiscoveryError> {
            if key.dgd_name() == "refused" {
                return Err(DiscoveryError::Rejected("refused".to_owned()));
            }
            Ok(())
        }

        async fn write(&self, _record: &Record) -> Result<(), DiscoveryError> {
            self.result()
        }

        async fn read(&self) -> Result<(Vec<Stored>, Option<String>), DiscoveryError> {
            self.result()
                .map(|()| (Vec::new(), Some("us-west-2".to_owned())))
        }
    }

    impl FakeTable {
        fn result(&self) -> Result<(), DiscoveryError> {
            if self.down.load(Ordering::Relaxed) {
                return Err(DiscoveryError::Unavailable(anyhow::anyhow!(
                    "the table is down"
                )));
            }
            Ok(())
        }
    }

    /// A store over `table`, with a 15 s lease, 2 s of skew and 60 s of
    /// grace, made at 1 s.
    fn store(table: Arc<FakeTable>) -> PolledPoolStore {
        PolledPoolStore::new(
            Lease::new(5, 15).unwrap(),
            PolledConfig {
                poll_interval: Duration::from_secs(2),
                lease_skew: Duration::from_secs(2),
                replication_grace: Duration::from_secs(60),
            },
            table,
            Arc::new(ManualClock::new(1_000)),
        )
    }

    fn registration(dgd: &str) -> PoolRegistration {
        PoolRegistration {
            key: key(dgd),
            location: pool(dgd, "m1").location,
            model: "m1".to_owned(),
            capabilities: Vec::new(),
            frontends: Vec::new(),
            capacity: Vec::new(),
        }
    }

    /// A pool the table can never store is refused before any write, and is
    /// not an outage: lists stay as complete as they were.
    #[tokio::test]
    async fn a_pool_the_table_refuses_is_rejected_without_an_outage() {
        let store = store(Arc::default());
        let Err(DiscoveryError::Rejected(reason)) = store.register(registration("refused")).await
        else {
            panic!("expected the pool to be rejected");
        };
        assert_eq!(reason, "refused");
        assert!(!store.shared.lock().failing);
        let _lease = store.register(registration("a")).await.unwrap();
    }

    #[test]
    fn a_pool_that_keeps_switching_versions_is_noticed_once() {
        let mut flaps = Flaps::default();
        let a = key("a");
        // A change and its rollback are not flapping.
        assert!(!flaps.changed(&a, "m1", "m2"));
        assert!(!flaps.changed(&a, "m2", "m1"));
        // Going back to the version before once more is.
        assert!(flaps.changed(&a, "m1", "m2"));
        // It is noticed once.
        assert!(!flaps.changed(&a, "m2", "m1"));

        // Changes through ever new versions are not flapping.
        let b = key("b");
        for (from, to) in [("m1", "m2"), ("m2", "m3"), ("m3", "m4")] {
            assert!(!flaps.changed(&b, from, to));
        }

        // A pool that goes away and comes back starts over.
        flaps.forget(&a);
        assert!(!flaps.changed(&a, "m1", "m2"));
        assert!(!flaps.changed(&a, "m2", "m1"));
    }

    /// Two PoolRelays that send different registrations for one pool make
    /// every poll see a change. Each is still published, and the view notes
    /// the flapping.
    #[test]
    fn polls_that_switch_a_pool_between_two_versions_are_noticed() {
        let mut watched = Watched::default();
        let _ = watched.apply_poll(polled(&[("a", "m1")]), 0);
        for model in ["m2", "m1", "m2"] {
            let events = watched.apply_poll(polled(&[("a", model)]), 0);
            assert_eq!(described(&events), set(&[format!("+a/{model}").as_str()]));
        }
        assert!(watched.flaps.pools[&key("a")].warned);
        // It is forgotten once it goes.
        let _ = watched.apply_poll(polled(&[]), 0);
        assert!(watched.flaps.pools.is_empty());
    }

    /// `list` answers from the view between polls, as a read of the table at
    /// that moment would: lapsed pools are left out at once, and the list
    /// says when it may be wrong.
    #[test]
    fn a_list_from_the_view_leaves_out_lapsed_pools_at_once() {
        let mut watched = Watched::default();
        assert!(watched.listed(0).is_none());
        // `here` lapses at 17 s. `there` came through another region: its
        // lease lapses at 17 s, but it is listed until 77 s.
        let mut view = polled(&[("here", "m1"), ("there", "m1")]);
        for (dgd, lease_until_ms, live_until_ms) in
            [("here", 17_000, 17_000), ("there", 17_000, 77_000)]
        {
            let seen = view.get_mut(&key(dgd)).unwrap();
            seen.lease_until_ms = lease_until_ms;
            seen.live_until_ms = live_until_ms;
        }
        let _ = watched.apply_poll(view, 0);
        let _ = watched.set_completeness(Completeness::Exact);
        let names = |snapshot: &Snapshot<PoolListing>| {
            let mut names: Vec<String> = snapshot
                .items
                .iter()
                .map(|listing| listing.key.dgd_name().to_owned())
                .collect();
            names.sort();
            names
        };

        let listed = watched.listed(17_000).unwrap();
        assert_eq!(names(&listed), ["here", "there"]);
        assert_eq!(listed.completeness, Completeness::Exact);
        // Just after, `here` is gone, and `there` is listed on trust.
        let listed = watched.listed(17_001).unwrap();
        assert_eq!(names(&listed), ["there"]);
        assert_eq!(listed.completeness, Completeness::Estimated);
        // A failed call makes the list incomplete at once, before any poll.
        watched.failed();
        let listed = watched.listed(17_000).unwrap();
        assert_eq!(listed.completeness, Completeness::Estimated);
    }

    /// Renewals through other replicas reach the view only through polls.
    /// While a poll hangs, a pool can lapse in the view although it still
    /// renews elsewhere, so a list that leaves it out is not complete.
    #[test]
    fn a_pool_that_lapses_between_polls_makes_the_list_estimated() {
        let mut watched = Watched::default();
        let mut view = polled(&[("renewing", "m1"), ("other", "m1")]);
        let seen = view.get_mut(&key("renewing")).unwrap();
        seen.live_until_ms = 17_000;
        seen.lease_until_ms = 17_000;
        let _ = watched.apply_poll(view, 0);
        let _ = watched.set_completeness(Completeness::Exact);
        assert_eq!(
            watched.listed(17_000).unwrap().completeness,
            Completeness::Exact
        );
        let listed = watched.listed(17_001).unwrap();
        assert_eq!(listed.items.len(), 1);
        assert_eq!(listed.completeness, Completeness::Estimated);
    }

    /// While a rollout moves the service to a table, PoolRelays that still
    /// register with the old replicas are missing from it. After the table
    /// could not be reached, their items may have lapsed until they register
    /// again.
    #[test]
    fn lists_are_estimated_for_a_lease_after_start_and_after_reads_recover() {
        const LEASE_MS: u64 = 15_000;
        // A store made at 1 s.
        let mut watched = Watched {
            complete_at_ms: 16_000,
            ..Watched::default()
        };
        assert_eq!(watched.read(1_000, LEASE_MS), Completeness::Estimated);
        assert_eq!(watched.read(15_999, LEASE_MS), Completeness::Estimated);
        assert_eq!(watched.read(16_000, LEASE_MS), Completeness::Exact);

        // A call fails, and reads work again at 40 s.
        watched.failed();
        assert_eq!(watched.read(40_000, LEASE_MS), Completeness::Estimated);
        assert_eq!(watched.read(54_999, LEASE_MS), Completeness::Estimated);
        assert_eq!(watched.read(55_000, LEASE_MS), Completeness::Exact);
    }

    /// With a table replicated across regions, another region's renewals may
    /// arrive late, so a pool written through another region than the one
    /// this replica reads stays listed, on trust, for the replication grace
    /// after its lease.
    #[tokio::test]
    async fn another_regions_pool_stays_listed_on_trust_for_the_grace() {
        // This store reads the us-west-2 replica, with a 2 s skew and 60 s of
        // grace. A pool renewed at 0 with a 15 s lease is live until 17 s.
        let store = store(Arc::default());
        let stored = |dgd: &str, written_in: Option<&str>| Stored {
            registration: registration(dgd),
            hash: "m1".to_owned(),
            renewed_at_ms: 0,
            lease_s: 15,
            written_in: written_in.map(str::to_owned),
        };
        let items = || {
            vec![
                stored("here", Some("us-west-2")),
                stored("unknown", None),
                stored("there", Some("eu-west-1")),
            ]
        };
        let listed = |read: &Read| {
            let mut names: Vec<String> = read
                .pools
                .iter()
                .map(|(item, _)| item.registration.key.dgd_name().to_owned())
                .collect();
            names.sort();
            names
        };

        let here = Some("us-west-2");
        let read = store.shared.select(items(), here, 17_000);
        assert_eq!(listed(&read), ["here", "there", "unknown"]);
        assert!(!read.on_trust);

        // Past the lease, only the other region's pool stays, on trust.
        let read = store.shared.select(items(), here, 17_001);
        assert_eq!(listed(&read), ["there"]);
        assert!(read.on_trust);
        assert_eq!(read.pools[0].1, 77_000);

        // Past the grace, it goes too.
        let read = store.shared.select(items(), here, 77_001);
        assert!(read.pools.is_empty());
        assert!(!read.on_trust);

        // When the region that served the read is not known, every pool
        // whose writer's region is known gets the grace.
        let read = store.shared.select(items(), None, 17_001);
        assert_eq!(listed(&read), ["here", "there"]);
        assert!(read.on_trust);
    }

    /// A failed read or write is recorded, so lists stay `Estimated` for a
    /// lease after reads recover.
    #[tokio::test]
    async fn a_failed_call_is_recorded() {
        let table = Arc::new(FakeTable::default());
        table.down.store(true, Ordering::Relaxed);
        let store = store(table.clone());
        assert!(!store.shared.lock().failing);
        assert!(store.list().await.is_err());
        assert!(store.shared.lock().failing);

        table.down.store(false, Ordering::Relaxed);
        let listed = store.list().await.unwrap();
        assert_eq!(listed.completeness, Completeness::Estimated);
        assert!(!store.shared.lock().failing);
        table.down.store(true, Ordering::Relaxed);
        let Err(DiscoveryError::Unavailable(_)) = store.register(registration("a")).await else {
            panic!("expected the table to be unavailable");
        };
        assert!(store.shared.lock().failing);
        assert!(store.list_and_watch(None).await.is_err());
    }
}
