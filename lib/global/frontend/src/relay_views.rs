// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeSet, HashSet};
use std::net::IpAddr;
use std::sync::Arc;

use dynamo_global_common::PoolId;
use dynamo_global_router::{Pool, PoolSignals, RelaySource, ReportReceipt};
use dynamo_global_view_receiver::{ApplyError, PoolViews, StreamToken};
use parking_lot::Mutex;
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;

use crate::discovery::RelayAddresses;
use crate::{DiscoveredPools, PoolSnapshot, RelayPoolState};

type View = Arc<RelayPoolState>;
type Views = PoolViews<RelaySourceKey, PoolId, ReceivedView>;

#[derive(Clone)]
struct ReceivedView {
    state: View,
    serving: Option<(u64, ReportReceipt)>,
    kv: Option<(u64, ReportReceipt)>,
}

impl ReceivedView {
    fn new(
        state: View,
        previous: Option<&Self>,
        pool: &PoolId,
        signals: Option<&PoolSignals>,
    ) -> Self {
        let previous = previous.filter(|old| old.source() == state.source());
        let (serving_sequence, kv_sequence) = state.window_sequences();
        let receipt = signals.map(|signals| signals.receive_report(pool));
        let retain = |sequence, old: Option<(u64, ReportReceipt)>| match sequence {
            Some(sequence) if old.is_some_and(|(old, _)| old == sequence) => old,
            Some(sequence) => receipt.map(|receipt| (sequence, receipt)),
            None => old,
        };
        Self {
            state,
            serving: retain(serving_sequence, previous.and_then(|old| old.serving)),
            kv: retain(kv_sequence, previous.and_then(|old| old.kv)),
        }
    }

    fn source(&self) -> RelaySource {
        self.state.source()
    }
    fn ready_for(&self, model: &str) -> bool {
        self.state.ready_for(model)
    }
    fn ready_models(&self) -> &HashSet<String> {
        self.state.ready_models()
    }
    fn project(&self, pool: &Pool, models: Models, signals: &PoolSignals) {
        let model = match models {
            Models::Configured { .. } => Some(pool.model.as_str()),
            Models::Reported => None,
        };
        self.state.project(
            &pool.id,
            model,
            signals,
            self.serving.map(|(_, receipt)| receipt),
            self.kv.map(|(_, receipt)| receipt),
        );
    }
}

/// What decides the models a candidate pool is routed for.
#[derive(Clone, Copy)]
enum Models {
    /// Each candidate names its model. One that `requires_view` holds for is
    /// routed only while a live view is ready for that model.
    Configured { requires_view: fn(&Pool) -> bool },
    /// The candidates' models are ignored: each is routed for every model
    /// its live views report ready, once per model, and its load counts
    /// every model it serves.
    Reported,
}

/// One Relay Pod reporting one routing pool. Replica names need only be unique within a pool.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct RelaySourceKey {
    pub pool: PoolId,
    pub service: String,
    pub replica: String,
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum ReceiveError {
    #[error(transparent)]
    Apply(#[from] ApplyError),
    #[error("relay view revision gap: expected {expected}, got {received}")]
    RevisionGap { expected: u64, received: u64 },
    #[error("relay view snapshot revision is not newer: current {current}, got {received}")]
    StaleSnapshot { current: u64, received: u64 },
}

struct Inner {
    discovery: watch::Receiver<Arc<PoolSnapshot>>,
    /// The addresses of the PoolRelays that Global Discovery lists for each
    /// pool. `None` for pools from other sources.
    relays: Option<watch::Receiver<Arc<RelayAddresses>>>,
    snapshot: watch::Sender<Arc<PoolSnapshot>>,
    views: Mutex<Views>,
    signals: Option<Arc<PoolSignals>>,
    models: Models,
}

impl Inner {
    fn project_pool(&self, pool: &PoolId, views: &Views) {
        if let Some(signals) = &self.signals
            && let Some(candidate) = self
                .discovery
                .borrow()
                .pools()
                .iter()
                .find(|candidate| &candidate.id == pool)
        {
            for (_, view) in views.pool_views(pool) {
                view.project(candidate, self.models, signals);
            }
        }
    }

    fn forget_source(&self, pool: &PoolId, source: Option<RelaySource>) {
        if let (Some(signals), Some(source)) = (&self.signals, source) {
            signals.forget_source(pool, source);
        }
    }

    fn refresh(&self) {
        let views = self.views.lock();
        let discovery = self.discovery.borrow();
        if let Some(signals) = &self.signals {
            let candidate_ids = discovery
                .pools()
                .iter()
                .map(|pool| &pool.id)
                .collect::<HashSet<_>>();
            for pool in self.snapshot.borrow().pools() {
                if !candidate_ids.contains(&pool.id) {
                    signals.forget(&pool.id);
                }
            }
            for pool in discovery.pools() {
                for (_, view) in views.pool_views(&pool.id) {
                    view.project(pool, self.models, signals);
                }
            }
        }
        let pools = match self.models {
            Models::Configured { requires_view } => discovery
                .pools()
                .iter()
                .filter(|pool| {
                    !requires_view(pool)
                        || views
                            .pool_views(&pool.id)
                            .any(|(_, view)| view.ready_for(&pool.model))
                })
                .cloned()
                .collect(),
            // Any live view ready for a model makes the pool routable for it,
            // as one ready view does for a configured model.
            Models::Reported => discovery
                .pools()
                .iter()
                .flat_map(|pool| {
                    views
                        .pool_views(&pool.id)
                        .flat_map(|(_, view)| view.ready_models())
                        .filter(|model| !model.is_empty())
                        .collect::<BTreeSet<_>>()
                        .into_iter()
                        .map(|model| Pool {
                            model: model.clone(),
                            ..pool.clone()
                        })
                })
                .collect(),
        };
        let next = PoolSnapshot::new(pools);
        self.snapshot.send_if_modified(|current| {
            if **current == next {
                return false;
            }
            *current = Arc::new(next);
            true
        });
    }
}

/// Candidate pools gated by live, model-ready Relay views.
pub struct RelayGatedPoolCatalog {
    inner: Arc<Inner>,
}

impl RelayGatedPoolCatalog {
    /// Each candidate is routed for its own model while a live view is ready
    /// for it.
    pub fn new(discovery: watch::Receiver<Arc<PoolSnapshot>>, cancel: CancellationToken) -> Self {
        Self::with_signals(discovery, cancel, None)
    }
    /// As [`Self::new`], projecting each view's load into `signals`.
    pub fn with_signals(
        discovery: watch::Receiver<Arc<PoolSnapshot>>,
        cancel: CancellationToken,
        signals: Option<Arc<PoolSignals>>,
    ) -> Self {
        let models = Models::Configured {
            requires_view: |_| true,
        };
        Self::build(discovery, None, cancel, signals, models)
    }
    /// Static pools without a configured Relay retain their existing eligibility.
    pub fn for_subscriptions(
        discovery: watch::Receiver<Arc<PoolSnapshot>>,
        cancel: CancellationToken,
        signals: Arc<PoolSignals>,
    ) -> Self {
        let models = Models::Configured {
            requires_view: |pool| pool.relay.is_some(),
        };
        Self::build(discovery, None, cancel, Some(signals), models)
    }
    /// Routes each discovered pool for every model its live views report
    /// ready, aliases and adapters included; its load counts them all.
    pub fn for_discovery(
        discovered: DiscoveredPools,
        cancel: CancellationToken,
        signals: Option<Arc<PoolSignals>>,
    ) -> Self {
        let relays = Some(discovered.relays);
        Self::build(discovered.pools, relays, cancel, signals, Models::Reported)
    }
    fn build(
        discovery: watch::Receiver<Arc<PoolSnapshot>>,
        relays: Option<watch::Receiver<Arc<RelayAddresses>>>,
        cancel: CancellationToken,
        signals: Option<Arc<PoolSignals>>,
        models: Models,
    ) -> Self {
        let (snapshot, _) = watch::channel(Arc::new(PoolSnapshot::default()));
        let inner = Arc::new(Inner {
            discovery: discovery.clone(),
            relays,
            snapshot,
            views: Mutex::new(Views::new()),
            signals,
            models,
        });
        inner.refresh();
        let watcher = Arc::clone(&inner);
        tokio::spawn(async move {
            let mut discovery = discovery;
            loop {
                tokio::select! {
                    _ = cancel.cancelled() => break,
                    changed = discovery.changed() => { if changed.is_err() { break; } watcher.refresh(); }
                }
            }
        });
        Self { inner }
    }
    /// A replacement stream withdraws its predecessor until it sends a snapshot.
    pub(crate) fn open(&self, relay: RelaySourceKey) -> RelayStreamGuard {
        let token = {
            let mut views = self.inner.views.lock();
            let previous = views
                .pool_views(&relay.pool)
                .find(|(source, _)| *source == &relay)
                .map(|(_, view)| view.source());
            let token = views.open(relay.clone());
            self.inner.forget_source(&relay.pool, previous);
            token
        };
        self.inner.refresh();
        RelayStreamGuard {
            inner: Arc::clone(&self.inner),
            token,
            revision: None,
            source: relay,
        }
    }
    pub fn subscribe(&self) -> watch::Receiver<Arc<PoolSnapshot>> {
        self.inner.snapshot.subscribe()
    }

    /// Whether discovery lists `pool`, so that its Relays' views can route.
    pub(crate) fn has_candidate(&self, pool: &PoolId) -> bool {
        self.inner
            .discovery
            .borrow()
            .pools()
            .iter()
            .any(|candidate| &candidate.id == pool)
    }

    /// When discovery lists PoolRelays for `pool`, but not the one at `relay`,
    /// the addresses it lists. An IPv4-mapped `relay` is its IPv4 address.
    pub(crate) fn relay_mismatch(&self, pool: &PoolId, relay: IpAddr) -> Option<Vec<IpAddr>> {
        let relays = self.inner.relays.as_ref()?.borrow();
        let listed = relays.get(pool)?;
        (!listed.contains(&relay.to_canonical())).then(|| listed.clone())
    }
}

/// A receiving task owns this guard. Dropping the task withdraws its Relay view.
pub(crate) struct RelayStreamGuard {
    inner: Arc<Inner>,
    token: StreamToken<RelaySourceKey>,
    revision: Option<u64>,
    source: RelaySourceKey,
}

impl RelayStreamGuard {
    pub(crate) fn replace_state_snapshot(
        &mut self,
        revision: u64,
        state: Option<View>,
    ) -> Result<(), ReceiveError> {
        if let Some(current) = self.revision
            && revision <= current
        {
            return Err(ReceiveError::StaleSnapshot {
                current,
                received: revision,
            });
        }
        {
            let inner = Arc::clone(&self.inner);
            let mut views = inner.views.lock();
            let previous = views
                .pool_views(&self.source.pool)
                .find(|(source, _)| *source == &self.source)
                .map(|(_, view)| view.source());
            let pool = &self.source.pool;
            let view = state.map(|state| {
                let old = views
                    .pool_views(pool)
                    .find(|(source, _)| *source == &self.source)
                    .map(|(_, view)| view);
                let view = ReceivedView::new(state, old, pool, inner.signals.as_deref());
                (pool.clone(), view)
            });
            views.replace_snapshot(&self.token, view)?;
            let next = self.current_source(&views);
            if previous != next {
                inner.forget_source(&self.source.pool, previous);
            }
        }
        self.revision = Some(revision);
        self.inner.refresh();
        Ok(())
    }
    pub(crate) fn upsert_state(&mut self, revision: u64, state: View) -> Result<(), ReceiveError> {
        self.check_revision(revision)?;
        let inner = Arc::clone(&self.inner);
        let mut views = inner.views.lock();
        let pool = &self.source.pool;
        let previous = views
            .pool_views(pool)
            .find(|(source, _)| *source == &self.source)
            .map(|(_, view)| view);
        let readiness_changed =
            previous.is_none_or(|old| old.state.ready_models() != state.ready_models());
        let old_source = previous.map(|view| view.source());
        let received = ReceivedView::new(state, previous, pool, inner.signals.as_deref());
        let new_source = received.source();
        views.upsert(&self.token, pool.clone(), received)?;
        if old_source != Some(new_source) {
            inner.forget_source(pool, old_source);
        }
        if !readiness_changed {
            inner.project_pool(pool, &views);
        }
        drop(views);
        self.revision = Some(revision);
        if readiness_changed {
            self.inner.refresh();
        }
        Ok(())
    }
    pub fn remove(&mut self, revision: u64) -> Result<(), ReceiveError> {
        self.check_revision(revision)?;
        let inner = Arc::clone(&self.inner);
        let mut views = inner.views.lock();
        let previous = self.current_source(&views);
        views.remove(&self.token, &self.source.pool)?;
        inner.forget_source(&self.source.pool, previous);
        drop(views);
        self.revision = Some(revision);
        self.inner.refresh();
        Ok(())
    }
    pub(crate) fn accepted_revision(&self) -> Option<u64> {
        self.revision
    }
    fn check_revision(&mut self, received: u64) -> Result<(), ReceiveError> {
        let Some(expected) = self.revision.and_then(|value| value.checked_add(1)) else {
            return Err(ApplyError::SnapshotRequired.into());
        };
        if received != expected {
            {
                let inner = Arc::clone(&self.inner);
                let mut views = inner.views.lock();
                let previous = self.current_source(&views);
                views.replace_snapshot(&self.token, [])?;
                inner.forget_source(&self.source.pool, previous);
            }
            self.revision = None;
            self.inner.refresh();
            return Err(ReceiveError::RevisionGap { expected, received });
        }
        Ok(())
    }
    fn current_source(&self, views: &Views) -> Option<RelaySource> {
        views
            .pool_views(&self.source.pool)
            .find(|(source, _)| *source == &self.source)
            .map(|(_, view)| view.source())
    }
}

impl Drop for RelayStreamGuard {
    fn drop(&mut self) {
        let disconnected = {
            let inner = Arc::clone(&self.inner);
            let mut views = inner.views.lock();
            let previous = self.current_source(&views);
            let disconnected = views.disconnect(&self.token).is_ok();
            if disconnected {
                inner.forget_source(&self.source.pool, previous);
            }
            disconnected
        };
        if disconnected {
            self.inner.refresh();
        }
    }
}

#[cfg(test)]
#[path = "../tests/common/mod.rs"]
mod fixtures;

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_global_common::{PoolIdDeriver, PoolKey, V1PoolIdDeriver};
    use dynamo_global_router::{Pool, RelaySource};
    use dynamo_pool_relay::wan::grpc::protocol as wire;

    fn state(replica: u64, ready: bool) -> Arc<RelayPoolState> {
        let identity = wire::RelayIdentity {
            drt_instance_id: replica,
            relay_incarnation: 1,
        };
        let catalog = wire::KvPoolCatalogUpdate {
            protocol_version: wire::RELAY_PROTOCOL_VERSION,
            contract_marker: wire::RELAY_CONTRACT_MARKER,
            relay: Some(identity),
            snapshot: Some(wire::KvPoolCatalogSnapshot::default()),
            ..Default::default()
        };
        let readiness = wire::ServingReadinessUpdate {
            protocol_version: wire::RELAY_PROTOCOL_VERSION,
            contract_marker: wire::RELAY_CONTRACT_MARKER,
            relay: Some(identity),
            entries: vec![wire::TopologyEntry {
                canonical_model_id: "model".into(),
                state: if ready {
                    wire::ServingReadinessState::Ready
                } else {
                    wire::ServingReadinessState::Unavailable
                } as i32,
                ..Default::default()
            }],
            ..Default::default()
        };
        Arc::new(
            RelayPoolState::from_updates(
                Arc::new(catalog),
                &readiness,
                None,
                None,
                RelaySource {
                    runtime_id: replica,
                    incarnation: 1,
                },
            )
            .unwrap(),
        )
    }

    #[tokio::test]
    async fn removing_only_ready_view_withdraws_pool_even_when_an_unready_view_remains() {
        let key = PoolKey::new("east", "dynamo", "blue").unwrap();
        let pool = V1PoolIdDeriver.derive(&key);
        let (_sender, candidates) = watch::channel(Arc::new(PoolSnapshot::new(vec![Pool::new(
            &key,
            "model",
            "east",
            vec!["http://pool:8000".parse().unwrap()],
        )])));
        let cancel = CancellationToken::new();
        let catalog = RelayGatedPoolCatalog::new(candidates, cancel.clone());
        let current = catalog.subscribe();
        let source = |replica: &str| RelaySourceKey {
            pool: pool.clone(),
            service: pool.to_string(),
            replica: replica.into(),
        };
        let mut ready = catalog.open(source("1"));
        ready
            .replace_state_snapshot(0, Some(state(1, true)))
            .unwrap();
        let mut unready = catalog.open(source("2"));
        unready
            .replace_state_snapshot(0, Some(state(2, false)))
            .unwrap();
        assert_eq!(current.borrow().pools().len(), 1);
        ready.remove(1).unwrap();
        assert!(current.borrow().pools().is_empty());
        cancel.cancel();
    }
    #[tokio::test]
    async fn subscription_mode_preserves_static_pool_while_relay_pool_waits_for_readiness() {
        let key = PoolKey::new("east", "dynamo", "blue").unwrap();
        let mut subscribed = Pool::new(
            &key,
            "model",
            "east",
            vec!["http://blue:8000".parse().unwrap()],
        );
        subscribed.relay = Some("http://relay:50051".parse().unwrap());
        let static_key = PoolKey::new("east", "dynamo", "static").unwrap();
        let static_pool = Pool::new(
            &static_key,
            "model",
            "east",
            vec!["http://static:8000".parse().unwrap()],
        );
        let static_id = static_pool.id.clone();
        let pool = subscribed.id.clone();
        let (_sender, candidates) =
            watch::channel(Arc::new(PoolSnapshot::new(vec![subscribed, static_pool])));
        let cancel = CancellationToken::new();
        let signals = Arc::new(PoolSignals::new(Arc::new(
            dynamo_global_router::InFlightTracker::new(),
        )));
        let catalog = RelayGatedPoolCatalog::for_subscriptions(candidates, cancel.clone(), signals);
        let current = catalog.subscribe();
        assert_eq!(
            current
                .borrow()
                .pools()
                .iter()
                .map(|p| &p.id)
                .collect::<Vec<_>>(),
            vec![&static_id]
        );
        let mut view = catalog.open(RelaySourceKey {
            pool: pool.clone(),
            service: pool.to_string(),
            replica: "1".into(),
        });
        view.replace_state_snapshot(0, Some(state(1, false)))
            .unwrap();
        assert_eq!(current.borrow().pools().len(), 1);
        view.upsert_state(1, state(1, true)).unwrap();
        assert_eq!(current.borrow().pools().len(), 2);
        drop(view);
        assert_eq!(
            current
                .borrow()
                .pools()
                .iter()
                .map(|p| &p.id)
                .collect::<Vec<_>>(),
            vec![&static_id]
        );
        cancel.cancel();
    }
    fn loaded_state(state: dynamo_global_common::grpc::PoolState) -> Arc<RelayPoolState> {
        use prost::Message;
        Arc::new(
            RelayPoolState::from_updates(
                Arc::new(wire::KvPoolCatalogUpdate::decode(state.catalog).unwrap()),
                &wire::ServingReadinessUpdate::decode(state.readiness).unwrap(),
                Some(Arc::new(
                    wire::ServingLoadUpdate::decode(state.serving_load).unwrap(),
                )),
                Some(Arc::new(
                    wire::KvPoolLoadUpdate::decode(state.kv_load).unwrap(),
                )),
                RelaySource {
                    runtime_id: 1,
                    incarnation: 1,
                },
            )
            .unwrap(),
        )
    }

    #[tokio::test]
    async fn metadata_and_readiness_changes_do_not_renew_expired_load_windows() {
        use prost::Message;
        use std::time::Duration;
        let key = PoolKey::new("east", "dynamo", "blue").unwrap();
        let pool = V1PoolIdDeriver.derive(&key);
        let (_sender, candidates) = watch::channel(Arc::new(PoolSnapshot::new(vec![Pool::new(
            &key,
            "qwen",
            "east",
            vec!["http://pool:8000".parse().unwrap()],
        )])));
        let cancel = CancellationToken::new();
        let signals = Arc::new(PoolSignals::new(Arc::new(
            dynamo_global_router::InFlightTracker::new(),
        )));
        let catalog =
            RelayGatedPoolCatalog::with_signals(candidates, cancel.clone(), Some(signals.clone()));
        let mut view = catalog.open(RelaySourceKey {
            pool: pool.clone(),
            service: pool.to_string(),
            replica: "1".into(),
        });
        let mut raw = super::fixtures::state(true, 1, 1, 10);
        let mut serving = wire::ServingLoadUpdate::decode(raw.serving_load).unwrap();
        serving.window_ms = 20;
        raw.serving_load = serving.encode_to_vec().into();
        let mut kv = wire::KvPoolLoadUpdate::decode(raw.kv_load).unwrap();
        kv.window_ms = 20;
        raw.kv_load = kv.encode_to_vec().into();
        view.replace_state_snapshot(0, Some(loaded_state(raw.clone())))
            .unwrap();
        assert!(signals.occupancy(&pool).is_some());
        tokio::time::timeout(Duration::from_secs(2), async {
            while signals.occupancy(&pool).is_some() {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .unwrap();
        let mut metadata = wire::KvPoolCatalogUpdate::decode(raw.catalog).unwrap();
        metadata.snapshot.as_mut().unwrap().pools[0].registrations[0]
            .aliases
            .push("another-alias".into());
        raw.catalog = metadata.encode_to_vec().into();
        view.upsert_state(1, loaded_state(raw.clone())).unwrap();
        assert!(
            signals.occupancy(&pool).is_none(),
            "metadata must not revive old reports"
        );
        let mut ready = wire::ServingReadinessUpdate::decode(raw.readiness).unwrap();
        ready.entries[0].state = wire::ServingReadinessState::Unavailable as i32;
        raw.readiness = ready.encode_to_vec().into();
        view.upsert_state(2, loaded_state(raw.clone())).unwrap();
        ready.entries[0].state = wire::ServingReadinessState::Ready as i32;
        raw.readiness = ready.encode_to_vec().into();
        view.upsert_state(3, loaded_state(raw)).unwrap();
        assert!(
            signals.occupancy(&pool).is_none(),
            "readiness recovery must preserve report age"
        );
        view.upsert_state(4, loaded_state(super::fixtures::state(true, 1, 1, 11)))
            .unwrap();
        assert!(
            signals.occupancy(&pool).is_some(),
            "a new load sequence restores freshness"
        );
        cancel.cancel();
    }

    #[tokio::test]
    async fn discovery_reprojects_retained_reports_for_late_candidates_and_model_changes() {
        use prost::Message;
        use std::time::Duration;
        let key = PoolKey::new("east", "dynamo", "blue").unwrap();
        let pool = V1PoolIdDeriver.derive(&key);
        let (sender, candidates) = watch::channel(Arc::new(PoolSnapshot::default()));
        let cancel = CancellationToken::new();
        let in_flight = Arc::new(dynamo_global_router::InFlightTracker::new());
        let signals = Arc::new(PoolSignals::new(in_flight.clone()));
        let catalog =
            RelayGatedPoolCatalog::with_signals(candidates, cancel.clone(), Some(signals.clone()));
        let mut current = catalog.subscribe();
        let mut view = catalog.open(RelaySourceKey {
            pool: pool.clone(),
            service: pool.to_string(),
            replica: "1".into(),
        });
        let mut raw = super::fixtures::state(true, 1, 1, 10);
        let mut readiness = wire::ServingReadinessUpdate::decode(raw.readiness).unwrap();
        let mut other = readiness.entries[0].clone();
        other.canonical_model_id = "other".into();
        readiness.entries.push(other);
        raw.readiness = readiness.encode_to_vec().into();
        let mut serving = wire::ServingLoadUpdate::decode(raw.serving_load).unwrap();
        let mut other = serving.models[0].clone();
        other.canonical_model_id = "other".into();
        other
            .load
            .as_mut()
            .unwrap()
            .requests
            .as_mut()
            .unwrap()
            .requests_generating = Some(32);
        serving.models.push(other);
        raw.serving_load = serving.encode_to_vec().into();
        view.replace_state_snapshot(0, Some(loaded_state(raw)))
            .unwrap();
        assert!(signals.occupancy(&pool).is_none());
        let candidate = |model| {
            Pool::new(
                &key,
                model,
                "east",
                vec!["http://pool:8000".parse().unwrap()],
            )
        };
        // Requests admitted after receipt must remain in the load correction after reprojection.
        let request = in_flight.start(&pool);
        sender.send_replace(Arc::new(PoolSnapshot::new(vec![candidate("qwen")])));
        tokio::time::timeout(Duration::from_secs(2), async {
            while current.borrow().pools().is_empty() {
                current.changed().await.unwrap();
            }
        })
        .await
        .unwrap();
        assert_eq!(signals.occupancy(&pool).unwrap().slots, 9.0 / 64.0);
        sender.send_replace(Arc::new(PoolSnapshot::new(vec![candidate("other")])));
        tokio::time::timeout(Duration::from_secs(2), async {
            while current.borrow().pools()[0].model != "other" {
                current.changed().await.unwrap();
            }
        })
        .await
        .unwrap();
        assert_eq!(signals.occupancy(&pool).unwrap().slots, 33.0 / 64.0);
        drop(request);
        sender.send_replace(Arc::new(PoolSnapshot::default()));
        tokio::time::timeout(Duration::from_secs(2), async {
            while !current.borrow().pools().is_empty() {
                current.changed().await.unwrap();
            }
        })
        .await
        .unwrap();
        assert!(signals.occupancy(&pool).is_none());
        cancel.cancel();
    }

    #[tokio::test]
    async fn discovered_pools_take_their_models_from_live_views() {
        use prost::Message;
        let key = PoolKey::new("east", "dynamo", "blue").unwrap();
        // Discovery says where the pool is, not what it serves.
        let candidate = Pool::new(&key, "", "east", vec!["http://pool:8000".parse().unwrap()]);
        let pool = candidate.id.clone();
        let (_sender, candidates) = watch::channel(Arc::new(PoolSnapshot::new(vec![candidate])));
        let cancel = CancellationToken::new();
        let signals = Arc::new(PoolSignals::new(Arc::new(
            dynamo_global_router::InFlightTracker::new(),
        )));
        let catalog = RelayGatedPoolCatalog::for_discovery(
            DiscoveredPools {
                pools: candidates,
                relays: watch::channel(Arc::default()).1,
            },
            cancel.clone(),
            Some(signals.clone()),
        );
        let current = catalog.subscribe();
        let models = || {
            let snapshot = current.borrow();
            assert!(snapshot.pools().iter().all(|listed| listed.id == pool));
            snapshot
                .pools()
                .iter()
                .map(|listed| listed.model.clone())
                .collect::<Vec<_>>()
        };
        let source = |replica: &str| RelaySourceKey {
            pool: pool.clone(),
            service: pool.to_string(),
            replica: replica.into(),
        };
        // Listed, but no Relay has said what it serves.
        assert!(models().is_empty());

        // The fixture serves `qwen-canonical` as `qwen` too; add `other`.
        let mut raw = super::fixtures::state(true, 1, 1, 10);
        let mut readiness = wire::ServingReadinessUpdate::decode(raw.readiness).unwrap();
        let mut other = readiness.entries[0].clone();
        other.canonical_model_id = "other".into();
        readiness.entries.push(other);
        raw.readiness = readiness.encode_to_vec().into();
        let mut serving = wire::ServingLoadUpdate::decode(raw.serving_load).unwrap();
        let mut other = serving.models[0].clone();
        other.canonical_model_id = "other".into();
        other
            .load
            .as_mut()
            .unwrap()
            .requests
            .as_mut()
            .unwrap()
            .requests_generating = Some(32);
        serving.models.push(other);
        raw.serving_load = serving.encode_to_vec().into();
        let mut first = catalog.open(source("1"));
        first
            .replace_state_snapshot(0, Some(loaded_state(raw)))
            .unwrap();
        assert_eq!(models(), ["other", "qwen", "qwen-canonical"]);
        // The pool's load counts every model it serves: 8 + 32 of 64.
        assert_eq!(signals.occupancy(&pool).unwrap().slots, 40.0 / 64.0);

        // A model only another replica reports ready still routes there.
        let mut second = catalog.open(source("2"));
        second
            .replace_state_snapshot(0, Some(state(2, true)))
            .unwrap();
        assert_eq!(models(), ["model", "other", "qwen", "qwen-canonical"]);
        drop(first);
        assert_eq!(models(), ["model"]);
        // A view with nothing ready routes nothing.
        second.upsert_state(1, state(2, false)).unwrap();
        assert!(models().is_empty());
        cancel.cancel();
    }

    #[tokio::test]
    async fn revision_gap_withdraws_only_its_source_until_resnapshot() {
        let key = PoolKey::new("east", "dynamo", "blue").unwrap();
        let candidate = Pool::new(
            &key,
            "model",
            "east",
            vec!["http://pool:8000".parse().unwrap()],
        );
        let pool = candidate.id.clone();
        let (_sender, candidates) = watch::channel(Arc::new(PoolSnapshot::new(vec![candidate])));
        let cancel = CancellationToken::new();
        let catalog = RelayGatedPoolCatalog::new(candidates, cancel.clone());
        let snapshot = catalog.subscribe();
        let source = |replica: &str| RelaySourceKey {
            pool: pool.clone(),
            service: pool.to_string(),
            replica: replica.into(),
        };
        let mut first = catalog.open(source("1"));
        let mut second = catalog.open(source("2"));
        first
            .replace_state_snapshot(5, Some(state(1, true)))
            .unwrap();
        assert_eq!(first.accepted_revision(), Some(5));
        second
            .replace_state_snapshot(5, Some(state(2, true)))
            .unwrap();
        assert!(matches!(
            first.replace_state_snapshot(5, None),
            Err(ReceiveError::StaleSnapshot { .. })
        ));
        assert_eq!(snapshot.borrow().pools().len(), 1);
        assert!(matches!(
            first.upsert_state(7, state(1, true)),
            Err(ReceiveError::RevisionGap { .. })
        ));
        assert_eq!(first.accepted_revision(), None);
        assert_eq!(snapshot.borrow().pools().len(), 1);
        drop(second);
        assert!(snapshot.borrow().pools().is_empty());
        assert!(matches!(
            first.upsert_state(8, state(1, true)),
            Err(ReceiveError::Apply(ApplyError::SnapshotRequired))
        ));
        first
            .replace_state_snapshot(9, Some(state(1, true)))
            .unwrap();
        assert_eq!(first.accepted_revision(), Some(9));
        assert_eq!(snapshot.borrow().pools().len(), 1);
        cancel.cancel();
    }

    #[tokio::test]
    async fn replica_identity_is_scoped_to_its_routing_pool() {
        let pools = ["east", "west"].map(|region| {
            Pool::new(
                &PoolKey::new(region, "dynamo", "blue").unwrap(),
                "model",
                region,
                vec!["http://pool:8000".parse().unwrap()],
            )
        });
        let (_sender, candidates) = watch::channel(Arc::new(PoolSnapshot::new(pools.to_vec())));
        let cancel = CancellationToken::new();
        let catalog = RelayGatedPoolCatalog::new(candidates, cancel.clone());
        let snapshot = catalog.subscribe();
        let mut guards = pools
            .iter()
            .map(|pool| {
                let mut view = catalog.open(RelaySourceKey {
                    pool: pool.id.clone(),
                    service: "relay".into(),
                    replica: "1".into(),
                });
                view.replace_state_snapshot(0, Some(state(1, true)))
                    .unwrap();
                view
            })
            .collect::<Vec<_>>();
        assert_eq!(snapshot.borrow().pools().len(), 2);
        guards.pop();
        assert_eq!(snapshot.borrow().pools().len(), 1);
        cancel.cancel();
    }
}
