// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Booking demand belongs to the LoRA host, not the scheduler or its replica log.

use std::{
    collections::VecDeque,
    future::Future,
    num::NonZeroUsize,
    sync::{
        Arc, OnceLock, Weak,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use dashmap::DashMap;
use dynamo_lora::{DemandEvent, DemandKind, LoadEstimator};
use dynamo_runtime::{
    component::Endpoint,
    traits::DistributedRuntimeProvider,
    transports::event_plane::{EventPublisher, EventSubscriber},
    utils::retry::{Backoff, FailureStreak},
};
use dynamo_slot_tracker::host::active_request_expiry_duration;
use lru::LruCache;
use tokio::{sync::mpsc, time::Instant};
use tokio_util::sync::CancellationToken;

const SUBJECT: &str = "lora_demand";
const CAPACITY: usize = 100_000;
const INITIAL_BACKOFF: Duration = Duration::from_millis(100);
const MAX_BACKOFF: Duration = Duration::from_secs(30);

/// Tracks accepted LoRA bookings locally and relays demand between frontend replicas.
pub struct LoraDemand {
    pub(crate) estimator: Arc<LoadEstimator>,
    incarnation: u64,
    next_attempt: AtomicU64,
    active: DashMap<u64, Arc<str>>,
    tx: OnceLock<mpsc::Sender<DemandEvent>>,
    queue_failed: AtomicBool,
    #[cfg(test)]
    fail_next_publish: AtomicBool,
    #[cfg(test)]
    fail_all_publishes: AtomicBool,
    #[cfg(test)]
    publish_delay_millis: AtomicU64,
}

impl LoraDemand {
    /// Attach booking demand to the endpoint's placement estimator.
    pub fn new(estimator: Arc<LoadEstimator>) -> Arc<Self> {
        Arc::new(Self {
            estimator,
            incarnation: rand::random(),
            next_attempt: AtomicU64::new(0),
            active: DashMap::new(),
            tx: OnceLock::new(),
            queue_failed: AtomicBool::new(false),
            #[cfg(test)]
            fail_next_publish: AtomicBool::new(false),
            #[cfg(test)]
            fail_all_publishes: AtomicBool::new(false),
            #[cfg(test)]
            publish_delay_millis: AtomicU64::new(0),
        })
    }

    pub(crate) fn begin(self: &Arc<Self>, name: String) -> LoraDemandLease {
        let attempt = self.next_attempt.fetch_add(1, Ordering::Relaxed);
        let name: Arc<str> = name.into();
        self.active.insert(attempt, name.clone());
        self.estimator.increment_load(&name);
        self.enqueue(attempt, &name, DemandKind::Accepted);
        LoraDemandLease {
            owner: self.clone(),
            attempt,
        }
    }

    /// Take a lease as the crate's tests do, without a request policy.
    #[cfg(feature = "testing")]
    pub fn begin_for_testing(self: &Arc<Self>, name: String) -> LoraDemandLease {
        self.begin(name)
    }

    fn event(&self, attempt: u64, name: &str, kind: DemandKind) -> DemandEvent {
        DemandEvent {
            incarnation: self.incarnation,
            attempt,
            adapter: name.into(),
            kind,
        }
    }

    fn enqueue(&self, attempt: u64, name: &str, kind: DemandKind) {
        let Some(tx) = self.tx.get() else { return };
        match tx.try_send(self.event(attempt, name, kind)) {
            Ok(()) => self.queue_failed.store(false, Ordering::Relaxed),
            Err(error) if !self.queue_failed.swap(true, Ordering::Relaxed) => {
                tracing::warn!(%error, "LoRA demand publication queue unavailable; local accounting is unaffected");
            }
            Err(_) => {}
        }
    }

    /// Start the endpoint-scoped cross-frontend demand feed once.
    pub fn start(self: &Arc<Self>, endpoint: Endpoint) -> tokio::task::JoinHandle<()> {
        self.start_with_expiry(endpoint, active_request_expiry_duration())
    }

    fn start_with_expiry(
        self: &Arc<Self>,
        endpoint: Endpoint,
        expiry: Duration,
    ) -> tokio::task::JoinHandle<()> {
        let (tx, receiver) = mpsc::channel(CAPACITY);
        let receiver = self.tx.set(tx).ok().map(|()| receiver);
        let owner = Arc::downgrade(self);
        let estimator = self.estimator.clone();
        let cancel = endpoint.drt().child_token();
        tokio::spawn(async move {
            let Some(receiver) = receiver else { return };
            let mut feed = DemandFeed {
                owner,
                receiver,
                peers: PeerDemand::new(estimator, CAPACITY, expiry),
                pending: None,
            };
            let mut backoff = Backoff::new(INITIAL_BACKOFF, MAX_BACKOFF);
            let mut failures = FailureStreak::default();
            loop {
                let connected = tokio::select! {
                    _ = cancel.cancelled() => break,
                    result = feed.peers.expire_while(async { tokio::try_join!(
                        EventPublisher::for_endpoint(&endpoint, SUBJECT),
                        EventSubscriber::for_endpoint(&endpoint, SUBJECT),
                    ) }) => result,
                };
                let result = match connected {
                    Ok((publisher, subscriber)) => {
                        let started = Instant::now();
                        let result = feed.run(publisher, subscriber, &cancel).await;
                        reset_reconnect_after_uptime(
                            started.elapsed(),
                            &mut backoff,
                            &mut failures,
                        );
                        result
                    }
                    Err(error) => Err(error),
                };
                let delay = backoff.next_delay();
                if let Err(error) = result {
                    if failures.fail() || delay == MAX_BACKOFF {
                        tracing::warn!(%error, ?delay, "LoRA demand feed disconnected; reconnecting");
                    } else {
                        tracing::debug!(%error, ?delay, "LoRA demand feed still disconnected");
                    }
                } else {
                    break;
                }
                tokio::select! {
                    _ = cancel.cancelled() => break,
                    _ = feed.peers.expire_while(tokio::time::sleep(delay)) => {},
                }
            }
        })
    }
}

fn reset_reconnect_after_uptime(
    uptime: Duration,
    backoff: &mut Backoff,
    failures: &mut FailureStreak,
) {
    if uptime < MAX_BACKOFF {
        return;
    }
    backoff.reset();
    if let Some(retries) = failures.recover() {
        tracing::info!(
            retries,
            "LoRA demand feed retry backoff reset after sustained connection uptime"
        );
    }
}

/// Removes in-flight LoRA demand on release or drop.
pub struct LoraDemandLease {
    owner: Arc<LoraDemand>,
    attempt: u64,
}

impl Drop for LoraDemandLease {
    fn drop(&mut self) {
        if let Some((_, name)) = self.owner.active.remove(&self.attempt) {
            self.owner.estimator.decrement_load(&name);
            self.owner
                .enqueue(self.attempt, &name, DemandKind::Released);
        }
    }
}

struct DemandFeed {
    owner: Weak<LoraDemand>,
    receiver: mpsc::Receiver<DemandEvent>,
    peers: PeerDemand,
    pending: Option<DemandEvent>,
}

impl DemandFeed {
    async fn run(
        &mut self,
        publisher: EventPublisher,
        subscriber: EventSubscriber,
        cancel: &CancellationToken,
    ) -> anyhow::Result<()> {
        let connection = cancel.child_token();
        let expiry = self.peers.expiry;
        let inbound = async {
            let result =
                receive_demand(&self.owner, subscriber, &mut self.peers, &connection).await;
            connection.cancel();
            result
        };
        let outbound = async {
            let result = publish_demand(
                &self.owner,
                publisher,
                &mut self.receiver,
                &mut self.pending,
                expiry,
                &connection,
            )
            .await;
            connection.cancel();
            result
        };
        tokio::try_join!(inbound, outbound)?;
        Ok(())
    }
}

async fn receive_demand(
    owner: &Weak<LoraDemand>,
    subscriber: EventSubscriber,
    peers: &mut PeerDemand,
    cancel: &CancellationToken,
) -> anyhow::Result<()> {
    let mut subscriber = subscriber.typed::<DemandEvent>();
    let mut keepalive = tokio::time::interval(peers.expiry / 2);
    keepalive.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut invalid_warned = false;
    loop {
        tokio::select! {
            _ = cancel.cancelled() => return Ok(()),
            event = subscriber.next() => {
                let Some(owner) = owner.upgrade() else { return Ok(()) };
                match event {
                    Some(Ok((_, event))) if event.incarnation != owner.incarnation => {
                        peers.apply(event, Instant::now());
                    }
                    Some(Ok(_)) => {},
                    Some(Err(error)) if !invalid_warned => {
                        tracing::warn!(%error, "Invalid LoRA demand event");
                        invalid_warned = true;
                    }
                    Some(Err(_)) => {},
                    None => anyhow::bail!("LoRA demand event stream ended"),
                }
            }
            _ = keepalive.tick() => {
                if owner.strong_count() == 0 {
                    return Ok(());
                }
                peers.expire(Instant::now());
            }
        }
    }
}

async fn publish_demand(
    owner: &Weak<LoraDemand>,
    publisher: EventPublisher,
    receiver: &mut mpsc::Receiver<DemandEvent>,
    pending: &mut Option<DemandEvent>,
    expiry: Duration,
    cancel: &CancellationToken,
) -> anyhow::Result<()> {
    let mut keepalive = tokio::time::interval(expiry / 2);
    keepalive.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut renewals = VecDeque::new();
    let mut warned = false;
    let mut backoff = Duration::from_millis(100);
    loop {
        if pending.is_none() {
            tokio::select! {
                _ = cancel.cancelled() => return Ok(()),
                event = receiver.recv() => {
                    let Some(event) = event else { return Ok(()) };
                    *pending = Some(event);
                }
                _ = std::future::ready(()), if !renewals.is_empty() => {
                    *pending = renewals.pop_front();
                }
                _ = keepalive.tick() => {
                    let Some(owner) = owner.upgrade() else { return Ok(()) };
                    // Drain the previous snapshot before refreshing it, so a busy
                    // publisher cannot repeatedly discard the same renewal tail.
                    if renewals.is_empty() {
                        renewals = owner.active.iter().take(CAPACITY).map(|entry| {
                            owner.event(*entry.key(), entry.value(), DemandKind::Renewed)
                        }).collect();
                    }
                    continue;
                }
            }
        }
        let event = pending.as_ref().unwrap();
        if matches!(event.kind, DemandKind::Renewed)
            && !owner
                .upgrade()
                .is_some_and(|owner| owner.active.contains_key(&event.attempt))
        {
            pending.take();
            continue;
        }
        // Only shutdown can cancel an in-flight send. Peer traffic and timer ticks
        // are handled by the other joined future and cannot starve publication.
        let result = tokio::select! {
            _ = cancel.cancelled() => return Ok(()),
            result = async {
                #[cfg(test)]
                if let Some(owner) = owner.upgrade() {
                    if owner.fail_all_publishes.load(Ordering::Relaxed)
                        || (!matches!(event.kind, DemandKind::Renewed)
                            && owner.fail_next_publish.swap(false, Ordering::Relaxed))
                    {
                        anyhow::bail!("injected demand publication failure");
                    }
                    let delay = owner.publish_delay_millis.load(Ordering::Relaxed);
                    drop(owner);
                    if delay > 0 {
                        tokio::time::sleep(Duration::from_millis(delay)).await;
                    }
                }
                publisher.publish(event).await
            } => result,
        };
        match result {
            Ok(()) => {
                pending.take();
                warned = false;
                backoff = Duration::from_millis(100);
            }
            Err(error) => {
                if backoff >= Duration::from_secs(30) {
                    return Err(error.context("persistent LoRA demand publication failure"));
                }
                if !warned {
                    tracing::warn!(%error, "LoRA demand publication failed; retrying on the existing publisher");
                    warned = true;
                }
                tokio::select! {
                    _ = cancel.cancelled() => return Ok(()),
                    _ = tokio::time::sleep(backoff) => {},
                }
                backoff = (backoff * 2).min(Duration::from_secs(30));
            }
        }
    }
}

#[derive(PartialEq, Eq)]
enum PeerState {
    Live,
    Expired,
    Released,
}

struct PeerAttempt {
    adapter: String,
    state: PeerState,
    arrival_seen: bool,
    touched: Instant,
}

struct PeerDemand {
    estimator: Arc<LoadEstimator>,
    attempts: LruCache<(u64, u64), PeerAttempt>,
    expiry: Duration,
    capacity_warned: bool,
}

impl PeerDemand {
    fn new(estimator: Arc<LoadEstimator>, capacity: usize, expiry: Duration) -> Self {
        Self {
            estimator,
            attempts: LruCache::new(NonZeroUsize::new(capacity).expect("positive demand capacity")),
            expiry,
            capacity_warned: false,
        }
    }

    async fn expire_while<F: Future>(&mut self, work: F) -> F::Output {
        tokio::pin!(work);
        let mut keepalive = tokio::time::interval(self.expiry / 2);
        keepalive.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tokio::select! {
                result = &mut work => return result,
                _ = keepalive.tick() => self.expire(Instant::now()),
            }
        }
    }

    fn apply(&mut self, event: DemandEvent, now: Instant) {
        if matches!(event.kind, DemandKind::Unknown) {
            return;
        }
        let key = (event.incarnation, event.attempt);
        if let Some(attempt) = self.attempts.get_mut(&key) {
            if attempt.adapter != event.adapter || attempt.state == PeerState::Released {
                return;
            }
            match event.kind {
                DemandKind::Released => {
                    if attempt.state == PeerState::Live {
                        self.estimator.decrement_load(&attempt.adapter);
                    }
                    attempt.state = PeerState::Released;
                }
                DemandKind::Accepted if !attempt.arrival_seen => {
                    if attempt.state == PeerState::Live {
                        self.estimator.record_arrival(&attempt.adapter);
                    } else {
                        self.estimator.increment_load(&attempt.adapter);
                    }
                    attempt.arrival_seen = true;
                    attempt.state = PeerState::Live;
                }
                DemandKind::Accepted | DemandKind::Renewed => {
                    if attempt.state == PeerState::Expired {
                        self.estimator.increment_inflight(&attempt.adapter);
                    }
                    attempt.state = PeerState::Live;
                }
                _ => {}
            }
            attempt.touched = now;
            return;
        }
        let state = match event.kind {
            DemandKind::Accepted => {
                self.estimator.increment_load(&event.adapter);
                PeerState::Live
            }
            DemandKind::Renewed => {
                self.estimator.increment_inflight(&event.adapter);
                PeerState::Live
            }
            _ => PeerState::Released,
        };
        if let Some((_, evicted)) = self.attempts.push(
            key,
            PeerAttempt {
                adapter: event.adapter,
                state,
                arrival_seen: matches!(event.kind, DemandKind::Accepted),
                touched: now,
            },
        ) && evicted.state == PeerState::Live
        {
            self.estimator.decrement_load(&evicted.adapter);
            if !self.capacity_warned {
                tracing::warn!(
                    "LoRA peer demand capacity reached; old in-flight estimates may expire"
                );
                self.capacity_warned = true;
            }
        }
    }

    fn expire(&mut self, now: Instant) {
        let expired = self
            .attempts
            .iter()
            .filter(|(_, value)| {
                value.state == PeerState::Live && now.duration_since(value.touched) >= self.expiry
            })
            .map(|(key, _)| *key)
            .collect::<Vec<_>>();
        for key in expired {
            let Some(attempt) = self.attempts.peek_mut(&key) else {
                continue;
            };
            self.estimator.decrement_load(&attempt.adapter);
            attempt.state = PeerState::Expired;
        }
    }

    fn clear(&mut self) {
        for (_, attempt) in self.attempts.iter() {
            if attempt.state == PeerState::Live {
                self.estimator.decrement_load(&attempt.adapter);
            }
        }
        self.attempts.clear();
    }
}

impl Drop for PeerDemand {
    fn drop(&mut self) {
        self.clear();
    }
}

#[cfg(test)]
#[path = "lora_demand_feed_tests.rs"]
mod tests;
