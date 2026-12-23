// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Best-effort startup barrier. Count source incarnations, never retry tasks.

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
    time::Duration,
};

use dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig;
use dynamo_router_protocol::identity::CacheOwnerId;
use dynamo_router_protocol::worker::{WorkerId, WorkerWithDpRank};
use parking_lot::Mutex;
use tokio::sync::{Notify, watch};
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use crate::membership::{KvSourceMembershipView, KvSourceStatus, resolve_kv_state_endpoint};

// Reserve the last 30 seconds of the ten-minute startup budget for the index flush.
const MAX_WAIT: Duration = Duration::from_secs(570);
const SETTLE: Duration = Duration::from_millis(100);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Source {
    pub publisher_id: u64,
    /// None for legacy sources; Some for the versioned state-agent protocol.
    pub attachment_generation: Option<u64>,
    pub versioned: bool,
}

#[derive(Clone, Default, Debug)]
pub(crate) struct StartupRecovery(Arc<Inner>);

#[derive(Default, Debug)]
struct Inner {
    state: Mutex<State>,
    changed: Notify,
}

#[derive(Default, Debug)]
struct State {
    closed: bool,
    next_attempt_id: u64,
    attempts: HashMap<WorkerWithDpRank, (Source, u64, bool)>,
    owners: HashMap<CacheOwnerId, (WorkerWithDpRank, u64)>,
    expected: HashMap<WorkerWithDpRank, Expected>,
    completed: usize,
    // Cursor for the last membership snapshot fully processed by WorkerQueryClient.
    membership: Option<watch::Receiver<KvSourceMembershipView>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Expected {
    AwaitingDiscovery,
    Legacy(u64),
    Versioned,
}

impl Expected {
    pub(super) fn from_status(
        status: &KvSourceStatus,
        worker: WorkerWithDpRank,
        view: &KvSourceMembershipView,
    ) -> Option<Self> {
        if view.kv_event_publishing_enabled(worker.worker_id) == Some(false) {
            return None;
        }
        match status {
            KvSourceStatus::ActiveRecoverable(source) => Some(Self::Legacy(source.publisher_id)),
            // Runtime configs can arrive before the event-source discovery snapshot.
            KvSourceStatus::Missing if view.recovery_expected(&worker) == Some(true) => {
                Some(Self::AwaitingDiscovery)
            }
            KvSourceStatus::Suppressed
                if view.resolved_kv_state_endpoint().is_some()
                    && matches!(
                        view.kv_event_source_mode(worker.worker_id),
                        None | Some("framework_v1" | "state_agent_v2")
                    ) =>
            {
                Some(Self::Versioned)
            }
            _ => None,
        }
    }
}

fn configs_synced_with_membership(
    configs: &HashMap<WorkerId, ModelRuntimeConfig>,
    membership: &KvSourceMembershipView,
) -> bool {
    let mut has_publishing = false;
    for (worker_id, config) in configs {
        if config.kv_event_publishing_enabled == Some(false) {
            continue;
        }
        has_publishing = true;
        if !membership
            .kv_event_publishing_enabled
            .contains_key(worker_id)
        {
            return false;
        }
    }
    if !has_publishing {
        return true;
    }
    let publishing_resolution = resolve_kv_state_endpoint(
        &membership.serving_endpoint,
        configs
            .values()
            .filter(|config| config.kv_event_publishing_enabled != Some(false)),
    );
    membership.endpoint_resolution == publishing_resolution
        || membership.endpoint_resolution
            == resolve_kv_state_endpoint(&membership.serving_endpoint, configs.values())
}

impl State {
    fn counted(&self, worker: &WorkerWithDpRank) -> usize {
        let Some((source, _, true)) = self.attempts.get(worker) else {
            return 0;
        };
        usize::from(
            self.expected.get(worker)
                == Some(&if source.versioned {
                    Expected::Versioned
                } else {
                    Expected::Legacy(source.publisher_id)
                }),
        )
    }

    fn invalidate(&mut self, owner: &CacheOwnerId) {
        if let Some((worker, id)) = self.owners.remove(owner)
            && self
                .attempts
                .get(&worker)
                .is_some_and(|entry| entry.1 == id)
        {
            self.completed -= self.counted(&worker);
            self.attempts.remove(&worker);
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct Attempt {
    gate: StartupRecovery,
    worker: WorkerWithDpRank,
    id: u64,
}

impl StartupRecovery {
    pub(super) fn expect(&self, worker: WorkerWithDpRank, expected: Option<Expected>) {
        let mut state = self.0.state.lock();
        if state.closed {
            return;
        }
        state.completed -= state.counted(&worker);
        match expected {
            Some(value) => {
                state.expected.insert(worker, value);
            }
            None => {
                state.expected.remove(&worker);
                // Keep versioned attempts until the V2 scope/projection fence
                // retires them; a brief ambiguity seen only by the legacy
                // membership watch must not erase a still-warm V2 completion.
                if state
                    .attempts
                    .get(&worker)
                    .is_some_and(|(source, _, _)| !source.versioned)
                {
                    state.attempts.remove(&worker);
                }
            }
        }
        state.completed += state.counted(&worker);
    }

    pub(super) fn reconciled(&self, membership: watch::Receiver<KvSourceMembershipView>) {
        let mut state = self.0.state.lock();
        if state.closed {
            return;
        }
        if state
            .membership
            .as_ref()
            .is_some_and(|cursor| matches!(cursor.has_changed(), Ok(false)))
        {
            return;
        }
        state.membership = Some(membership);
        self.0.changed.notify_one();
    }

    pub(super) fn register(
        &self,
        worker: WorkerWithDpRank,
        source: Source,
        owner: Option<CacheOwnerId>,
    ) -> Option<Attempt> {
        let mut state = self.0.state.lock();
        if state.closed {
            return None;
        }
        if let Some(owner) = &owner
            && state
                .owners
                .get(owner)
                .is_some_and(|(previous, _)| *previous != worker)
        {
            state.invalidate(owner);
        }
        let id = match state.attempts.get(&worker) {
            Some((current, id, _)) if *current == source => *id,
            _ => {
                state.completed -= state.counted(&worker);
                state.next_attempt_id += 1;
                let id = state.next_attempt_id;
                state.attempts.insert(worker, (source, id, false));
                self.0.changed.notify_one();
                id
            }
        };
        if let Some(owner) = owner {
            state.owners.insert(owner, (worker, id));
        }
        Some(Attempt {
            gate: self.clone(),
            worker,
            id,
        })
    }

    pub(super) fn invalidate_owners(&self, owners: Option<&HashSet<CacheOwnerId>>) {
        let mut state = self.0.state.lock();
        if state.closed {
            return;
        }
        match owners {
            Some(owners) => {
                for owner in owners {
                    state.invalidate(owner);
                }
            }
            None => {
                let owners: Vec<_> = state.owners.keys().copied().collect();
                for owner in owners {
                    state.invalidate(&owner);
                }
            }
        }
        self.0.changed.notify_one();
    }

    #[cfg(test)]
    pub(super) async fn wait(
        &self,
        membership: watch::Receiver<KvSourceMembershipView>,
        cancel: &CancellationToken,
    ) -> anyhow::Result<()> {
        self.wait_with_runtime_configs(membership, None, cancel)
            .await
    }

    pub(super) async fn wait_with_runtime_configs(
        &self,
        mut membership: watch::Receiver<KvSourceMembershipView>,
        mut runtime_configs: Option<crate::runtime_configs::RuntimeConfigWatch>,
        cancel: &CancellationToken,
    ) -> anyhow::Result<()> {
        let deadline = Instant::now() + MAX_WAIT;
        let mut stable_since = None;
        let mut configs_dirty = true;
        let mut configs_synced = runtime_configs.is_none();
        let mut log = tokio::time::interval(Duration::from_secs(5));
        loop {
            // Register before inspecting state so a completion cannot be lost.
            let changed = self.0.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            anyhow::ensure!(
                !cancel.is_cancelled(),
                "cancelled while waiting for initial KV recovery"
            );
            if configs_dirty {
                membership.borrow_and_update();
                configs_synced = runtime_configs.as_mut().is_none_or(|configs| {
                    let current_configs = configs.borrow_and_update();
                    let current_membership = membership.borrow();
                    configs_synced_with_membership(&current_configs, &current_membership)
                });
                configs_dirty = false;
            }
            let (expected, completed, enough) = {
                let mut state = self.0.state.lock();
                let expected = state.expected.len();
                let completed = state.completed;
                let current = state
                    .membership
                    .as_ref()
                    .is_some_and(|rx| matches!(rx.has_changed(), Ok(false)));
                let enough = current && configs_synced && completed == expected;
                let now = Instant::now();
                let settled =
                    enough && now.duration_since(*stable_since.get_or_insert(now)) >= SETTLE;
                if !enough {
                    stable_since = None;
                }
                if settled || now >= deadline {
                    anyhow::ensure!(
                        !cancel.is_cancelled(),
                        "cancelled while waiting for initial KV recovery"
                    );
                    let runtime_configs_changed = runtime_configs
                        .as_ref()
                        .is_some_and(|rx| matches!(rx.has_changed(), Ok(true)));
                    if (membership.has_changed().map_err(|_| {
                        anyhow::anyhow!("KV membership watch closed during initial recovery")
                    })? || runtime_configs_changed)
                        && now < deadline
                    {
                        configs_dirty = true;
                        stable_since = None;
                        continue;
                    }
                    *state = State {
                        closed: true,
                        ..State::default()
                    };
                    if settled {
                        tracing::info!(
                            expected,
                            completed,
                            "Initial KV recovery attempts reached startup target"
                        );
                    } else {
                        tracing::warn!(
                            expected,
                            completed,
                            "Initial KV recovery wait timed out; remaining recovery continues in background"
                        );
                    }
                    return Ok(());
                }
                (expected, completed, enough)
            };
            let settle_deadline = stable_since.map(|since| since + SETTLE);
            tokio::select! {
                biased;
                _ = cancel.cancelled() => anyhow::bail!("cancelled while waiting for initial KV recovery"),
                result = membership.changed() => {
                    result.map_err(|_| anyhow::anyhow!("KV membership watch closed during initial recovery"))?;
                    configs_dirty = true;
                    stable_since = None;
                }
                result = async {
                    match runtime_configs.as_mut() {
                        Some(configs) => configs.changed().await,
                        None => std::future::pending().await,
                    }
                } => {
                    if result.is_err() {
                        runtime_configs = None;
                        configs_synced = true;
                        configs_dirty = false;
                    } else if let Some(configs) = runtime_configs.as_mut() {
                        let current_configs = configs.borrow_and_update();
                        let current_membership = membership.borrow();
                        configs_synced =
                            configs_synced_with_membership(&current_configs, &current_membership);
                        configs_dirty = false;
                        if !configs_synced {
                            stable_since = None;
                        }
                    }
                }
                _ = changed => { stable_since = None; }
                _ = tokio::time::sleep_until(deadline) => {},
                _ = async {
                    tokio::time::sleep_until(settle_deadline.unwrap_or(deadline)).await;
                }, if enough => {},
                _ = log.tick() => tracing::info!(expected, completed, "Waiting for initial KV recovery attempts"),
            }
        }
    }
}

impl Attempt {
    pub fn finish(&self) {
        let mut state = self.gate.0.state.lock();
        let changed = if let Some((_, id, completed)) = state.attempts.get_mut(&self.worker)
            && *id == self.id
            && !*completed
        {
            *completed = true;
            state.completed += state.counted(&self.worker);
            true
        } else {
            false
        };
        drop(state);
        if changed {
            self.gate.0.changed.notify_one();
        }
    }

    pub fn invalidate(&self) {
        let mut state = self.gate.0.state.lock();
        if state
            .attempts
            .get(&self.worker)
            .is_some_and(|(_, id, _)| *id == self.id)
        {
            state.completed -= state.counted(&self.worker);
            state.attempts.remove(&self.worker);
            drop(state);
            self.gate.0.changed.notify_one();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::membership::{KvEventSource, KvStateEndpointResolution};
    use dynamo_runtime::protocols::EndpointId;

    fn view(count: u64) -> KvSourceMembershipView {
        let endpoint = EndpointId {
            namespace: "test".into(),
            component: "worker".into(),
            name: "generate".into(),
        };
        KvSourceMembershipView {
            serving_endpoint: endpoint.clone(),
            endpoint_resolution: KvStateEndpointResolution::Resolved(endpoint.clone()),
            sources: (0..count)
                .map(|id| {
                    let worker = WorkerWithDpRank::new(id, 0);
                    (
                        worker,
                        KvSourceStatus::ActiveRecoverable(KvEventSource {
                            kv_state_endpoint: endpoint.clone(),
                            worker,
                            publisher_id: id,
                            recovery_target: None,
                        }),
                    )
                })
                .collect(),
            kv_event_publishing_enabled: HashMap::new(),
            kv_event_source_mode: HashMap::new(),
            recovery_expected: HashMap::new(),
        }
    }

    fn register(gate: &StartupRecovery, worker: u64, publisher: u64) -> Attempt {
        gate.register(
            WorkerWithDpRank::new(worker, 0),
            Source {
                publisher_id: publisher,
                attachment_generation: None,
                versioned: false,
            },
            None,
        )
        .unwrap()
    }

    fn reconcile(gate: &StartupRecovery, rx: &watch::Receiver<KvSourceMembershipView>) {
        let mut cursor = rx.clone();
        let view = cursor.borrow_and_update();
        let old = gate.0.state.lock().expected.clone();
        for worker in old
            .keys()
            .filter(|worker| !view.sources.contains_key(worker))
        {
            gate.expect(*worker, None);
        }
        for (worker, status) in &view.sources {
            gate.expect(*worker, Expected::from_status(status, *worker, &view));
        }
        drop(view);
        gate.reconciled(cursor);
    }

    #[tokio::test(start_paused = true)]
    async fn waits_for_every_recoverable_rank() {
        for count in [1, 20] {
            let gate = StartupRecovery::default();
            let (_tx, rx) = watch::channel(view(count));
            let cancel = CancellationToken::new();
            reconcile(&gate, &rx);
            let wait = gate.wait(rx, &cancel);
            tokio::pin!(wait);
            assert!(futures::poll!(&mut wait).is_pending());
            for worker in 0..count - 1 {
                register(&gate, worker, worker).finish();
            }
            assert!(futures::poll!(&mut wait).is_pending());
            tokio::time::advance(SETTLE * 2).await;
            assert!(futures::poll!(&mut wait).is_pending());
            register(&gate, count - 1, count - 1).finish();
            wait.await.unwrap();
            assert!(gate.0.state.lock().closed);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn arrivals_join_the_wait_and_departures_stop_counting() {
        let gate = StartupRecovery::default();
        let (tx, rx) = watch::channel(view(1));
        let cancel = CancellationToken::new();
        reconcile(&gate, &rx);
        let wait = gate.wait(rx.clone(), &cancel);
        tokio::pin!(wait);
        assert!(futures::poll!(&mut wait).is_pending());
        tx.send_replace(view(2));
        register(&gate, 0, 0).finish();
        assert!(futures::poll!(&mut wait).is_pending());
        tokio::time::advance(SETTLE * 2).await;
        assert!(futures::poll!(&mut wait).is_pending());
        // Reconciliation now sees the arrival. Its outstanding rank still blocks.
        reconcile(&gate, &rx);
        assert!(tokio::time::timeout(SETTLE * 2, &mut wait).await.is_err());
        tx.send_replace(view(1));
        reconcile(&gate, &rx);
        wait.await.unwrap();
    }

    #[tokio::test(start_paused = true)]
    async fn replacements_require_a_new_attempt_and_retries_do_not_inflate_progress() {
        let gate = StartupRecovery::default();
        let old = register(&gate, 0, 0);
        let replacement = register(&gate, 0, 100);
        let mut membership = view(2);
        if let KvSourceStatus::ActiveRecoverable(source) = membership
            .sources
            .get_mut(&WorkerWithDpRank::new(0, 0))
            .unwrap()
        {
            source.publisher_id = 100;
        }
        let (_tx, rx) = watch::channel(membership);
        reconcile(&gate, &rx);
        old.finish();
        assert_eq!(gate.0.state.lock().completed, 0);
        replacement.finish();
        for _ in 0..100 {
            register(&gate, 0, 100).finish();
        }
        assert_eq!(gate.0.state.lock().expected.len(), 2);
        assert_eq!(gate.0.state.lock().completed, 1);
        let cancel = CancellationToken::new();
        let wait = gate.wait(rx.clone(), &cancel);
        tokio::pin!(wait);
        assert!(futures::poll!(&mut wait).is_pending());
        register(&gate, 1, 1).finish();
        wait.await.unwrap();
    }

    #[tokio::test(start_paused = true)]
    async fn unresponsive_workers_wait_until_deadline_and_cancellation_errors() {
        for cancelled in [false, true] {
            let gate = StartupRecovery::default();
            let (_tx, rx) = watch::channel(view(1));
            let cancel = CancellationToken::new();
            reconcile(&gate, &rx);
            let wait = gate.wait(rx, &cancel);
            tokio::pin!(wait);
            assert!(futures::poll!(&mut wait).is_pending());
            tokio::time::advance(MAX_WAIT - Duration::from_secs(1)).await;
            assert!(futures::poll!(&mut wait).is_pending());
            if cancelled {
                cancel.cancel();
            } else {
                tokio::time::advance(Duration::from_secs(1)).await;
            }
            assert_eq!(wait.await.is_err(), cancelled);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn membership_churn_does_not_extend_the_deadline() {
        let gate = StartupRecovery::default();
        let (tx, rx) = watch::channel(view(1));
        let cancel = CancellationToken::new();
        reconcile(&gate, &rx);
        let wait = gate.wait(rx.clone(), &cancel);
        tokio::pin!(wait);
        assert!(futures::poll!(&mut wait).is_pending());
        for _ in 0..MAX_WAIT.as_secs() {
            tx.send_replace(view(1));
            assert!(futures::poll!(&mut wait).is_pending());
            tokio::time::advance(Duration::from_secs(1)).await;
        }
        tx.send_replace(view(2));
        wait.await.unwrap();
        assert!(gate.0.state.lock().closed);
    }

    #[tokio::test(start_paused = true)]
    async fn versioned_sources_wait_for_their_own_attempt() {
        let gate = StartupRecovery::default();
        let worker = WorkerWithDpRank::new(0, 0);
        let mut membership = view(1);
        membership
            .sources
            .insert(worker, KvSourceStatus::Suppressed);
        register(&gate, 0, 0).finish(); // An old legacy completion cannot release the V2 gate.
        let (_tx, rx) = watch::channel(membership);
        let cancel = CancellationToken::new();
        reconcile(&gate, &rx);
        let wait = gate.wait(rx.clone(), &cancel);
        tokio::pin!(wait);
        assert!(futures::poll!(&mut wait).is_pending());
        let old = gate
            .register(
                worker,
                Source {
                    publisher_id: 10,
                    attachment_generation: Some(1),
                    versioned: true,
                },
                None,
            )
            .unwrap();
        let replacement = gate
            .register(
                worker,
                Source {
                    publisher_id: 10,
                    attachment_generation: Some(2),
                    versioned: true,
                },
                None,
            )
            .unwrap();
        old.finish();
        assert!(futures::poll!(&mut wait).is_pending());
        replacement.finish();
        wait.await.unwrap();
    }

    #[tokio::test(start_paused = true)]
    async fn empty_and_live_only_membership_do_not_wait_for_nonexistent_recovery() {
        for mut membership in [view(0), view(1)] {
            for status in membership.sources.values_mut() {
                if let KvSourceStatus::ActiveRecoverable(source) = status {
                    *status = KvSourceStatus::ActiveLiveOnly(source.clone());
                }
            }
            let gate = StartupRecovery::default();
            let (_tx, rx) = watch::channel(membership);
            let cancel = CancellationToken::new();
            let started = Instant::now();
            reconcile(&gate, &rx);
            gate.wait(rx, &cancel).await.unwrap();
            assert!(started.elapsed() < MAX_WAIT);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn waits_for_lagging_coordinator_handles_departures_and_mid_wait_arrivals() {
        let gate = StartupRecovery::default();
        let (mem_tx, mem_rx) = watch::channel(view(0));
        let (cfg_tx, cfg_rx) = watch::channel(HashMap::from([
            (0_u64, ModelRuntimeConfig::default()),
            (1_u64, ModelRuntimeConfig::default()),
        ]));
        let cancel = CancellationToken::new();
        reconcile(&gate, &mem_rx);

        let wait = gate.wait_with_runtime_configs(mem_rx.clone(), Some(cfg_rx), &cancel);
        tokio::pin!(wait);

        // Membership view is empty while runtime_configs already has workers 0 and 1:
        // the gate must not settle on the lagging empty view.
        assert!(
            tokio::time::timeout(SETTLE * 3, &mut wait).await.is_err(),
            "must not settle while coordinator lags behind runtime configs"
        );

        // Worker 1 departs before the coordinator publishes both; coordinator publishes worker 0.
        cfg_tx.send_modify(|configs| {
            configs.remove(&1);
        });
        let mut with_worker_0 = view(1);
        with_worker_0
            .kv_event_publishing_enabled
            .insert(0, Some(true));
        mem_tx.send_replace(with_worker_0);
        reconcile(&gate, &mem_rx);

        // Before worker 0 finishes, worker 2 joins runtime_configs while coordinator still lags.
        cfg_tx.send_modify(|configs| {
            configs.insert(2, ModelRuntimeConfig::default());
        });
        register(&gate, 0, 0).finish();
        assert!(
            tokio::time::timeout(SETTLE * 3, &mut wait).await.is_err(),
            "must not settle before coordinator publishes a worker that arrived during the wait"
        );

        // Coordinator catches up with worker 2; gate waits for worker 2's attempt and then settles.
        let endpoint = EndpointId {
            namespace: "test".into(),
            component: "worker".into(),
            name: "generate".into(),
        };
        let worker_2 = WorkerWithDpRank::new(2, 0);
        mem_tx.send_modify(|membership| {
            membership.kv_event_publishing_enabled.insert(2, Some(true));
            membership.sources.insert(
                worker_2,
                KvSourceStatus::ActiveRecoverable(KvEventSource {
                    kv_state_endpoint: endpoint.clone(),
                    worker: worker_2,
                    publisher_id: 2,
                    recovery_target: None,
                }),
            );
        });
        reconcile(&gate, &mem_rx);
        assert!(tokio::time::timeout(SETTLE * 3, &mut wait).await.is_err());

        register(&gate, 2, 2).finish();
        tokio::time::timeout(SETTLE * 3, wait)
            .await
            .expect("gate should settle once coordinator and recovery catch up")
            .unwrap();
    }

    #[tokio::test(start_paused = true)]
    async fn permanently_lagging_coordinator_respects_max_wait_deadline() {
        let gate = StartupRecovery::default();
        let (_mem_tx, mem_rx) = watch::channel(view(0));
        let (_cfg_tx, cfg_rx) =
            watch::channel(HashMap::from([(0_u64, ModelRuntimeConfig::default())]));
        let cancel = CancellationToken::new();
        reconcile(&gate, &mem_rx);

        let started = Instant::now();
        gate.wait_with_runtime_configs(mem_rx, Some(cfg_rx), &cancel)
            .await
            .unwrap();
        assert_eq!(started.elapsed(), MAX_WAIT);
    }

    #[tokio::test(start_paused = true)]
    async fn workers_that_disable_kv_publishing_or_use_unknown_mode_do_not_block_startup() {
        let disabled_worker = WorkerWithDpRank::new(0, 0);
        let unknown_mode_worker = WorkerWithDpRank::new(1, 0);
        let mut membership = view(2);
        membership
            .kv_event_publishing_enabled
            .insert(0, Some(false));
        membership
            .kv_event_source_mode
            .insert(0, Some("state_agent_v2".into()));
        membership.recovery_expected.insert(disabled_worker, true);
        membership.kv_event_publishing_enabled.insert(1, Some(true));
        membership
            .kv_event_source_mode
            .insert(1, Some("unsupported_v99".into()));

        for status in [
            KvSourceStatus::Missing,
            KvSourceStatus::Suppressed,
            membership.sources[&disabled_worker].clone(),
        ] {
            assert_eq!(
                Expected::from_status(&status, disabled_worker, &membership),
                None,
                "explicitly disabled KV publisher must never block startup"
            );
        }
        assert_eq!(
            Expected::from_status(
                &KvSourceStatus::Suppressed,
                unknown_mode_worker,
                &membership
            ),
            None,
            "unknown kv_event_source_mode must not wait for V2 recovery"
        );

        // Even while the membership coordinator lags behind a worker that explicitly
        // disables KV publishing, startup does not stall waiting for it.
        let gate = StartupRecovery::default();
        let (_mem_tx, mem_rx) = watch::channel(view(0));
        let (_cfg_tx, cfg_rx) = watch::channel(HashMap::from([(
            0_u64,
            ModelRuntimeConfig {
                kv_event_publishing_enabled: Some(false),
                kv_event_source_mode: Some("state_agent_v2".into()),
                ..Default::default()
            },
        )]));
        let cancel = CancellationToken::new();
        reconcile(&gate, &mem_rx);

        let started = Instant::now();
        gate.wait_with_runtime_configs(mem_rx, Some(cfg_rx), &cancel)
            .await
            .unwrap();
        assert!(started.elapsed() < MAX_WAIT);
    }

    #[tokio::test(start_paused = true)]
    async fn waits_until_membership_endpoint_resolution_matches_runtime_configs() {
        let custom_endpoint = EndpointId {
            namespace: "test".into(),
            component: "kv".into(),
            name: "state".into(),
        };
        let gate = StartupRecovery::default();
        let mut stale = view(1);
        stale.kv_event_publishing_enabled.insert(0, Some(true));
        let (mem_tx, mem_rx) = watch::channel(stale);
        let (_cfg_tx, cfg_rx) = watch::channel(HashMap::from([(
            0_u64,
            ModelRuntimeConfig {
                kv_state_endpoint: Some(custom_endpoint.clone()),
                ..Default::default()
            },
        )]));
        let cancel = CancellationToken::new();
        reconcile(&gate, &mem_rx);
        register(&gate, 0, 0).finish();

        let wait = gate.wait_with_runtime_configs(mem_rx.clone(), Some(cfg_rx), &cancel);
        tokio::pin!(wait);
        assert!(
            tokio::time::timeout(SETTLE * 3, &mut wait).await.is_err(),
            "must wait while membership still reports the stale serving endpoint"
        );

        let mut synced = view(1);
        synced.endpoint_resolution = KvStateEndpointResolution::Resolved(custom_endpoint);
        synced.kv_event_publishing_enabled.insert(0, Some(true));
        mem_tx.send_replace(synced);
        reconcile(&gate, &mem_rx);
        tokio::time::timeout(SETTLE * 3, wait)
            .await
            .expect("gate should settle once membership endpoint resolution catches up")
            .unwrap();
    }

    #[tokio::test(start_paused = true)]
    async fn disabled_publisher_with_custom_endpoint_does_not_block_startup() {
        let custom_endpoint = EndpointId {
            namespace: "test".into(),
            component: "kv".into(),
            name: "state".into(),
        };

        // Case 1: Only a non-publishing worker exists and it advertises a custom
        // kv_state_endpoint while membership still lags with an empty view.
        let gate = StartupRecovery::default();
        let (_mem_tx, mem_rx) = watch::channel(view(0));
        let (_cfg_tx, cfg_rx) = watch::channel(HashMap::from([(
            0_u64,
            ModelRuntimeConfig {
                kv_event_publishing_enabled: Some(false),
                kv_state_endpoint: Some(custom_endpoint.clone()),
                ..Default::default()
            },
        )]));
        let cancel = CancellationToken::new();
        reconcile(&gate, &mem_rx);

        let started = Instant::now();
        gate.wait_with_runtime_configs(mem_rx, Some(cfg_rx), &cancel)
            .await
            .unwrap();
        assert!(started.elapsed() < MAX_WAIT);

        // Case 2: A publishing worker is synced on the serving endpoint while a lagging
        // non-publishing worker introduces a conflicting custom kv_state_endpoint.
        let gate = StartupRecovery::default();
        let mut synced_publisher = view(1);
        synced_publisher
            .kv_event_publishing_enabled
            .insert(0, Some(true));
        let (_mem_tx, mem_rx) = watch::channel(synced_publisher);
        let (_cfg_tx, cfg_rx) = watch::channel(HashMap::from([
            (
                0_u64,
                ModelRuntimeConfig {
                    kv_event_publishing_enabled: Some(true),
                    ..Default::default()
                },
            ),
            (
                1_u64,
                ModelRuntimeConfig {
                    kv_event_publishing_enabled: Some(false),
                    kv_state_endpoint: Some(custom_endpoint.clone()),
                    ..Default::default()
                },
            ),
        ]));
        reconcile(&gate, &mem_rx);
        register(&gate, 0, 0).finish();

        let started = Instant::now();
        gate.wait_with_runtime_configs(mem_rx, Some(cfg_rx), &cancel)
            .await
            .unwrap();
        assert!(started.elapsed() < MAX_WAIT);

        // Case 3: Once membership catches up to the same mixed config and resolves to
        // Ambiguous, startup still settles promptly without stalling for MAX_WAIT.
        let gate = StartupRecovery::default();
        let mut ambiguous = view(2);
        let endpoints = vec![custom_endpoint.clone(), ambiguous.serving_endpoint.clone()];
        ambiguous.endpoint_resolution = KvStateEndpointResolution::Ambiguous {
            endpoints: endpoints.clone(),
        };
        ambiguous.kv_event_publishing_enabled.insert(0, Some(true));
        ambiguous.kv_event_publishing_enabled.insert(1, Some(false));
        for status in ambiguous.sources.values_mut() {
            *status =
                KvSourceStatus::Ambiguous(crate::membership::KvSourceAmbiguity::EndpointMapping {
                    endpoints: endpoints.clone(),
                });
        }
        let (_mem_tx, mem_rx) = watch::channel(ambiguous);
        let (_cfg_tx, cfg_rx) = watch::channel(HashMap::from([
            (
                0_u64,
                ModelRuntimeConfig {
                    kv_event_publishing_enabled: Some(true),
                    ..Default::default()
                },
            ),
            (
                1_u64,
                ModelRuntimeConfig {
                    kv_event_publishing_enabled: Some(false),
                    kv_state_endpoint: Some(custom_endpoint),
                    ..Default::default()
                },
            ),
        ]));
        reconcile(&gate, &mem_rx);

        let started = Instant::now();
        gate.wait_with_runtime_configs(mem_rx, Some(cfg_rx), &cancel)
            .await
            .unwrap();
        assert!(started.elapsed() < MAX_WAIT);
    }

    #[tokio::test(start_paused = true)]
    async fn suppressed_v2_rank_with_ambiguous_endpoint_does_not_block_startup() {
        let custom_endpoint = EndpointId {
            namespace: "test".into(),
            component: "kv".into(),
            name: "state".into(),
        };
        let v2_worker = WorkerWithDpRank::new(0, 0);
        let disabled_worker = WorkerWithDpRank::new(1, 0);

        let mut ambiguous = view(2);
        let endpoints = vec![custom_endpoint.clone(), ambiguous.serving_endpoint.clone()];
        ambiguous.endpoint_resolution = KvStateEndpointResolution::Ambiguous {
            endpoints: endpoints.clone(),
        };
        ambiguous.kv_event_publishing_enabled.insert(0, Some(true));
        ambiguous
            .kv_event_source_mode
            .insert(0, Some("state_agent_v2".into()));
        ambiguous.kv_event_publishing_enabled.insert(1, Some(false));
        // Simulates `suppress_recognized()` rewriting the V2 worker's `Ambiguous` status to
        // `Suppressed` while the endpoint mapping itself remains unresolved.
        ambiguous
            .sources
            .insert(v2_worker, KvSourceStatus::Suppressed);
        ambiguous.sources.insert(
            disabled_worker,
            KvSourceStatus::Ambiguous(crate::membership::KvSourceAmbiguity::EndpointMapping {
                endpoints,
            }),
        );

        assert_eq!(
            Expected::from_status(&KvSourceStatus::Suppressed, v2_worker, &ambiguous),
            None,
            "suppressed V2 rank must not expect recovery while endpoint mapping is unresolved"
        );

        let gate = StartupRecovery::default();
        let (_mem_tx, mem_rx) = watch::channel(ambiguous);
        let (_cfg_tx, cfg_rx) = watch::channel(HashMap::from([
            (
                0_u64,
                ModelRuntimeConfig {
                    kv_event_publishing_enabled: Some(true),
                    kv_event_source_mode: Some("state_agent_v2".into()),
                    ..Default::default()
                },
            ),
            (
                1_u64,
                ModelRuntimeConfig {
                    kv_event_publishing_enabled: Some(false),
                    kv_state_endpoint: Some(custom_endpoint),
                    ..Default::default()
                },
            ),
        ]));
        let cancel = CancellationToken::new();
        reconcile(&gate, &mem_rx);

        let started = Instant::now();
        gate.wait_with_runtime_configs(mem_rx, Some(cfg_rx), &cancel)
            .await
            .unwrap();
        assert!(started.elapsed() < MAX_WAIT);

        // Once the endpoint mapping resolves, the suppressed V2 rank expects a versioned attempt.
        let mut resolved = view(1);
        resolved.kv_event_publishing_enabled.insert(0, Some(true));
        resolved
            .kv_event_source_mode
            .insert(0, Some("state_agent_v2".into()));
        resolved
            .sources
            .insert(v2_worker, KvSourceStatus::Suppressed);
        assert_eq!(
            Expected::from_status(&KvSourceStatus::Suppressed, v2_worker, &resolved),
            Some(Expected::Versioned)
        );
    }

    #[tokio::test(start_paused = true)]
    async fn brief_endpoint_ambiguity_preserves_warm_v2_attempt_until_fence_retires_it() {
        use dynamo_router_protocol::identity::{
            CacheSemanticsId, ClusterId, IdentitySource, IndexerDomainId, PoolId, RoutingScopeId,
            StableDpSlotId,
        };
        let custom_endpoint = EndpointId {
            namespace: "test".into(),
            component: "kv".into(),
            name: "state".into(),
        };
        let v2_worker = WorkerWithDpRank::new(0, 0);
        let owner = CacheOwnerId::new(
            PoolId::new(
                IndexerDomainId::new(
                    CacheSemanticsId::new([1; 16], IdentitySource::Explicit),
                    RoutingScopeId::new([2; 16], IdentitySource::Explicit),
                ),
                ClusterId::new(3),
            ),
            StableDpSlotId::new([4; 16], IdentitySource::Explicit),
        );

        let resolved_view = || {
            let mut m = view(1);
            m.kv_event_publishing_enabled.insert(0, Some(true));
            m.kv_event_source_mode
                .insert(0, Some("state_agent_v2".into()));
            m.sources.insert(v2_worker, KvSourceStatus::Suppressed);
            m
        };
        let ambiguous_view = || {
            let mut m = view(2);
            let endpoints = vec![custom_endpoint.clone(), m.serving_endpoint.clone()];
            m.endpoint_resolution = KvStateEndpointResolution::Ambiguous {
                endpoints: endpoints.clone(),
            };
            m.kv_event_publishing_enabled.insert(0, Some(true));
            m.kv_event_source_mode
                .insert(0, Some("state_agent_v2".into()));
            m.kv_event_publishing_enabled.insert(1, Some(true));
            m.sources.insert(v2_worker, KvSourceStatus::Suppressed);
            m.sources.insert(
                WorkerWithDpRank::new(1, 0),
                KvSourceStatus::Ambiguous(crate::membership::KvSourceAmbiguity::EndpointMapping {
                    endpoints,
                }),
            );
            m
        };

        // Case 1: Brief ambiguity seen only by legacy reconciliation while V2 binding stays warm.
        let gate = StartupRecovery::default();
        let (mem_tx, mem_rx) = watch::channel(resolved_view());
        let cancel = CancellationToken::new();
        reconcile(&gate, &mem_rx);

        gate.register(
            v2_worker,
            Source {
                publisher_id: 10,
                attachment_generation: Some(1),
                versioned: true,
            },
            Some(owner),
        )
        .unwrap()
        .finish();

        // Start waiting; before SETTLE elapses, a conflicting worker briefly joins and leaves.
        let wait = gate.wait(mem_rx.clone(), &cancel);
        tokio::pin!(wait);
        assert!(futures::poll!(&mut wait).is_pending());

        // Legacy membership reconciliation observes Ambiguous and suspends expectation,
        // while V2 never withdraws the owner because its watch coalesces to the restored endpoint.
        mem_tx.send_replace(ambiguous_view());
        reconcile(&gate, &mem_rx);
        assert_eq!(gate.0.state.lock().expected.len(), 0);
        assert_eq!(gate.0.state.lock().completed, 0);

        // Conflicting worker leaves; endpoint resolves again without any new V2 attempt.
        mem_tx.send_replace(resolved_view());
        reconcile(&gate, &mem_rx);
        assert_eq!(gate.0.state.lock().expected.len(), 1);
        assert_eq!(gate.0.state.lock().completed, 1);

        let started = Instant::now();
        wait.await.unwrap();
        assert!(started.elapsed() < MAX_WAIT);

        // Case 2: When the V2 scope fence actually observes ambiguity and withdraws all owners,
        // the V2 attempt is retired and startup must wait for a fresh V2 attempt once resolved.
        let gate = StartupRecovery::default();
        let (mem_tx, mem_rx) = watch::channel(resolved_view());
        reconcile(&gate, &mem_rx);
        gate.register(
            v2_worker,
            Source {
                publisher_id: 10,
                attachment_generation: Some(1),
                versioned: true,
            },
            Some(owner),
        )
        .unwrap()
        .finish();

        mem_tx.send_replace(ambiguous_view());
        reconcile(&gate, &mem_rx);
        gate.invalidate_owners(None);

        mem_tx.send_replace(resolved_view());
        reconcile(&gate, &mem_rx);
        assert_eq!(gate.0.state.lock().expected.len(), 1);
        assert_eq!(gate.0.state.lock().completed, 0);

        let wait = gate.wait(mem_rx.clone(), &cancel);
        tokio::pin!(wait);
        assert!(tokio::time::timeout(SETTLE * 3, &mut wait).await.is_err());

        gate.register(
            v2_worker,
            Source {
                publisher_id: 10,
                attachment_generation: Some(1),
                versioned: true,
            },
            Some(owner),
        )
        .unwrap()
        .finish();
        tokio::time::timeout(SETTLE * 3, wait)
            .await
            .expect("must settle once replacement V2 attempt completes")
            .unwrap();

        // Case 3: Legacy (non-versioned) attempts are still cleared when expectation becomes None.
        let gate = StartupRecovery::default();
        let legacy_worker = WorkerWithDpRank::new(0, 0);
        gate.expect(legacy_worker, Some(Expected::Legacy(7)));
        register(&gate, 0, 7).finish();
        assert_eq!(gate.0.state.lock().completed, 1);

        gate.expect(legacy_worker, None);
        gate.expect(legacy_worker, Some(Expected::Legacy(7)));
        assert_eq!(
            gate.0.state.lock().completed,
            0,
            "legacy attempts must be cleared when expectation drops to None"
        );
    }
}
