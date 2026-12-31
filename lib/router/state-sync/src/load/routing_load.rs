// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use dynamo_router_protocol::worker::WorkerWithDpRank;
use dynamo_slot_tracker::host::SchedulerLoadSnapshot;
use parking_lot::Mutex;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use dynamo_runtime::component::Client;
use dynamo_runtime::engine::EngineContextGuard;
use dynamo_runtime::pipeline::WorkerLoadMonitor;

use crate::load::{KvWorkerMonitor, LoadThresholdHandle, RoutableThresholds};
use dynamo_frontend_protocols::request_state::tracker::{WORKER_TYPE_DECODE, WORKER_TYPE_PREFILL};
use dynamo_router_protocol::worker_type::WorkerType;

/// Endpoint role whose scheduler and remote metrics feed one load context.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouterLoadSource {
    Decode,
    Aggregated,
    Prefill,
    Encode,
}

impl RouterLoadSource {
    pub const fn metric_label(self) -> &'static str {
        match self {
            Self::Decode | Self::Aggregated => WORKER_TYPE_DECODE,
            Self::Prefill => WORKER_TYPE_PREFILL,
            Self::Encode => WorkerType::Encode.as_str(),
        }
    }

    pub const fn from_worker_type(worker_type: WorkerType) -> Self {
        match worker_type {
            WorkerType::Decode => Self::Decode,
            WorkerType::Aggregated => Self::Aggregated,
            WorkerType::Prefill => Self::Prefill,
            WorkerType::Encode => Self::Encode,
        }
    }

    pub fn from_worker_role_or_metric(
        worker_role: Option<WorkerType>,
        metric_worker_type: &'static str,
    ) -> Self {
        worker_role.map(Self::from_worker_type).unwrap_or_else(|| {
            if metric_worker_type == WORKER_TYPE_PREFILL {
                Self::Prefill
            } else {
                Self::Aggregated
            }
        })
    }

    pub const fn monitors_sequence_load(self) -> bool {
        !matches!(self, Self::Encode)
    }
}

const SCHEDULER_LOAD_CHANNEL_CAPACITY: usize = 256;

#[derive(Debug)]
enum SchedulerLoadCommand {
    Single(SchedulerLoadSnapshot),
    Batch(Vec<SchedulerLoadSnapshot>),
}

impl SchedulerLoadCommand {
    fn into_snapshots(self) -> Vec<SchedulerLoadSnapshot> {
        match self {
            Self::Single(snapshot) => vec![snapshot],
            Self::Batch(snapshots) => snapshots,
        }
    }
}

struct PendingSchedulerLoads {
    capacity: usize,
    queued: VecDeque<SchedulerLoadCommand>,
    overflow_order: VecDeque<WorkerWithDpRank>,
    overflow: HashMap<WorkerWithDpRank, SchedulerLoadSnapshot>,
}

impl PendingSchedulerLoads {
    fn new(capacity: usize) -> Self {
        assert!(
            capacity > 0,
            "scheduler-load channel capacity must be positive"
        );
        Self {
            capacity,
            queued: VecDeque::with_capacity(capacity),
            overflow_order: VecDeque::new(),
            overflow: HashMap::new(),
        }
    }

    fn is_empty(&self) -> bool {
        self.queued.is_empty() && self.overflow.is_empty()
    }

    fn enqueue(&mut self, command: SchedulerLoadCommand) -> bool {
        if self.overflow.is_empty() && self.queued.len() < self.capacity {
            self.queued.push_back(command);
            return false;
        }

        for snapshot in command.into_snapshots() {
            let worker = snapshot.worker;
            if !self.overflow.contains_key(&worker) {
                self.overflow_order.push_back(worker);
            }
            self.overflow.insert(worker, snapshot);
        }
        true
    }

    fn pop(&mut self) -> Option<Vec<SchedulerLoadSnapshot>> {
        if let Some(command) = self.queued.pop_front() {
            return Some(command.into_snapshots());
        }
        if self.overflow.is_empty() {
            return None;
        }

        Some(
            self.overflow_order
                .drain(..)
                .map(|worker| {
                    self.overflow
                        .remove(&worker)
                        .expect("scheduler-load overflow order and values must stay synchronized")
                })
                .collect(),
        )
    }
}

struct SchedulerLoadShared {
    pending: Mutex<PendingSchedulerLoads>,
    coalesced_commands: AtomicU64,
    unexpected_closed: AtomicU64,
}

impl SchedulerLoadShared {
    fn new(capacity: usize) -> Self {
        Self {
            pending: Mutex::new(PendingSchedulerLoads::new(capacity)),
            coalesced_commands: AtomicU64::new(0),
            unexpected_closed: AtomicU64::new(0),
        }
    }

    fn enqueue(&self, command: SchedulerLoadCommand) -> (bool, bool) {
        let mut pending = self.pending.lock();
        let should_wake = pending.is_empty();
        let coalesced = pending.enqueue(command);
        (should_wake, coalesced)
    }

    fn record_coalesced(&self) {
        let count = self.coalesced_commands.fetch_add(1, Ordering::Relaxed) + 1;
        if count.is_power_of_two() {
            tracing::warn!(
                coalesced_commands = count,
                "scheduler-load channel saturated; coalescing latest worker snapshots"
            );
        }
    }

    fn record_unexpected_closed(&self) {
        let count = self.unexpected_closed.fetch_add(1, Ordering::Relaxed) + 1;
        if count.is_power_of_two() {
            tracing::error!(
                closed_publications = count,
                "scheduler-load channel closed before load-context cancellation"
            );
        }
    }

    fn pop(&self) -> Option<Vec<SchedulerLoadSnapshot>> {
        self.pending.lock().pop()
    }
}

/// Nonblocking scheduler-load publication handle owned by one routing load context.
#[derive(Clone)]
pub struct SchedulerLoadSender {
    wake_tx: Option<mpsc::Sender<()>>,
    shared: Arc<SchedulerLoadShared>,
    cancellation_token: CancellationToken,
    busy_thresholds: Option<RoutableThresholds>,
}

impl SchedulerLoadSender {
    pub fn disabled(cancellation_token: CancellationToken) -> Self {
        Self {
            wake_tx: None,
            shared: Arc::new(SchedulerLoadShared::new(SCHEDULER_LOAD_CHANNEL_CAPACITY)),
            cancellation_token,
            busy_thresholds: None,
        }
    }

    /// Hand enforcement of the booked-load checks to the caller's queue, which applies the
    /// returned live handle to the load it books itself. The worker monitor keeps judging
    /// worker-published load against the decode threshold.
    pub fn route_busy_thresholds(&self) -> Option<LoadThresholdHandle> {
        self.busy_thresholds.as_ref().map(RoutableThresholds::route)
    }

    #[inline]
    pub fn publish(&self, snapshot: SchedulerLoadSnapshot) {
        self.try_publish(SchedulerLoadCommand::Single(snapshot));
    }

    #[inline]
    pub fn publish_batch(&self, snapshots: Vec<SchedulerLoadSnapshot>) {
        if snapshots.is_empty() {
            return;
        }
        self.try_publish(SchedulerLoadCommand::Batch(snapshots));
    }

    pub fn is_enabled(&self) -> bool {
        self.wake_tx.is_some()
    }

    fn try_publish(&self, command: SchedulerLoadCommand) {
        let Some(wake_tx) = &self.wake_tx else {
            return;
        };
        if wake_tx.is_closed() {
            if !self.cancellation_token.is_cancelled() {
                self.shared.record_unexpected_closed();
            }
            return;
        }

        let (should_wake, coalesced) = self.shared.enqueue(command);
        if coalesced {
            self.shared.record_coalesced();
        }
        if !should_wake {
            return;
        }

        match wake_tx.try_send(()) {
            Ok(()) | Err(mpsc::error::TrySendError::Full(())) => {}
            Err(mpsc::error::TrySendError::Closed(())) => {
                if !self.cancellation_token.is_cancelled() {
                    self.shared.record_unexpected_closed();
                }
            }
        }
    }
}

pub(crate) struct SchedulerLoadReceiver {
    wake_rx: mpsc::Receiver<()>,
    shared: Arc<SchedulerLoadShared>,
}

impl SchedulerLoadReceiver {
    pub(crate) async fn recv(&mut self) -> Option<Vec<SchedulerLoadSnapshot>> {
        loop {
            if let Some(snapshots) = self.shared.pop() {
                return Some(snapshots);
            }
            self.wake_rx.recv().await?;
        }
    }
}

pub(crate) fn scheduler_load_channel(
    cancellation_token: CancellationToken,
    busy_thresholds: Option<RoutableThresholds>,
) -> (SchedulerLoadSender, SchedulerLoadReceiver) {
    scheduler_load_channel_with_capacity(
        cancellation_token,
        busy_thresholds,
        SCHEDULER_LOAD_CHANNEL_CAPACITY,
    )
}

fn scheduler_load_channel_with_capacity(
    cancellation_token: CancellationToken,
    busy_thresholds: Option<RoutableThresholds>,
    capacity: usize,
) -> (SchedulerLoadSender, SchedulerLoadReceiver) {
    let (wake_tx, wake_rx) = mpsc::channel(1);
    let shared = Arc::new(SchedulerLoadShared::new(capacity));
    (
        SchedulerLoadSender {
            wake_tx: Some(wake_tx),
            shared: shared.clone(),
            cancellation_token,
            busy_thresholds,
        },
        SchedulerLoadReceiver { wake_rx, shared },
    )
}

/// Owns the load lifecycle for one typed routing endpoint.
///
/// Every selection and dispatch plane receives a clone of this context's
/// single endpoint [`Client`]. Decode, aggregated, and prefill contexts
/// are intentionally independent.
pub struct RoutingLoadContext {
    client: Client,
    source: RouterLoadSource,
    scheduler_load: SchedulerLoadSender,
    thresholds: LoadThresholdHandle,
    cancellation_token: CancellationToken,
    monitor: Option<KvWorkerMonitor>,
    _task_guard: Option<EngineContextGuard>,
}

impl RoutingLoadContext {
    pub async fn start(
        client: Client,
        source: RouterLoadSource,
        thresholds: LoadThresholdHandle,
        parent_token: &CancellationToken,
        task_guard: Option<EngineContextGuard>,
    ) -> anyhow::Result<Arc<Self>> {
        let cancellation_token = parent_token.child_token();
        let (scheduler_load, monitor) = if source.monitors_sequence_load() {
            let routable = RoutableThresholds::new(thresholds.clone());
            let (scheduler_load, scheduler_load_rx) =
                scheduler_load_channel(cancellation_token.child_token(), Some(routable.clone()));
            let monitor = KvWorkerMonitor::new(
                client.clone(),
                source,
                scheduler_load_rx,
                routable,
                cancellation_token.child_token(),
                task_guard.clone(),
            );
            monitor.start_monitoring().await?;
            (scheduler_load, Some(monitor))
        } else {
            (
                SchedulerLoadSender::disabled(cancellation_token.child_token()),
                None,
            )
        };

        Ok(Arc::new(Self {
            client,
            source,
            scheduler_load,
            thresholds,
            cancellation_token,
            monitor,
            _task_guard: task_guard,
        }))
    }

    pub fn client(&self) -> &Client {
        &self.client
    }

    pub fn source(&self) -> RouterLoadSource {
        self.source
    }

    pub fn scheduler_load_sender(&self) -> SchedulerLoadSender {
        self.scheduler_load.clone()
    }

    pub fn load_thresholds(&self) -> LoadThresholdHandle {
        self.thresholds.clone()
    }

    pub fn cancellation_token(&self) -> CancellationToken {
        self.cancellation_token.child_token()
    }

    pub fn monitor(&self) -> Option<&KvWorkerMonitor> {
        self.monitor.as_ref()
    }
}

impl Drop for RoutingLoadContext {
    fn drop(&mut self) {
        self.cancellation_token.cancel();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_model_card::router_config::LoadThresholdConfig;
    use dynamo_runtime::transports::event_plane::EventPublisher;
    use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};

    fn snapshot(worker_id: u64, active_decode_blocks: u64) -> SchedulerLoadSnapshot {
        SchedulerLoadSnapshot {
            worker: WorkerWithDpRank::new(worker_id, 0),
            active_decode_blocks,
            active_prefill_tokens: 0,
        }
    }

    #[tokio::test]
    async fn saturated_channel_coalesces_batch_and_later_absolute_state_converges() {
        let token = CancellationToken::new();
        let (sender, mut receiver) = scheduler_load_channel_with_capacity(token, None, 1);

        sender.publish(snapshot(1, 90));
        sender.publish_batch(vec![snapshot(1, 80), snapshot(2, 70)]);

        let expected = vec![snapshot(1, 90), snapshot(1, 80), snapshot(2, 70)];
        let received = tokio::time::timeout(std::time::Duration::from_secs(1), async {
            let mut received = Vec::new();
            while !expected.iter().all(|snapshot| received.contains(snapshot)) {
                received.extend(receiver.recv().await.unwrap());
            }
            received
        })
        .await
        .expect("queued and coalesced scheduler snapshots were not received");
        for snapshot in expected {
            assert!(received.contains(&snapshot));
        }

        sender.publish(snapshot(1, 0));
        assert_eq!(receiver.recv().await.unwrap(), vec![snapshot(1, 0)]);
    }

    #[tokio::test]
    async fn saturated_channel_preserves_queued_updates_before_coalesced_updates() {
        let token = CancellationToken::new();
        let (sender, mut receiver) = scheduler_load_channel_with_capacity(token, None, 2);

        sender.publish(snapshot(2, 20));
        sender.publish(snapshot(1, 10));
        sender.publish(snapshot(1, 30));

        let received = tokio::time::timeout(std::time::Duration::from_secs(1), async {
            let mut received = Vec::new();
            while received.len() < 3 {
                received.extend(receiver.recv().await.unwrap());
            }
            received
        })
        .await
        .expect("queued and coalesced scheduler snapshots were not received");

        assert_eq!(
            received,
            vec![snapshot(2, 20), snapshot(1, 10), snapshot(1, 30)]
        );
    }

    #[tokio::test]
    async fn routed_busy_thresholds_stay_live_and_hand_booked_load_to_the_queue() {
        let runtime = Runtime::from_current().unwrap();
        let distributed =
            DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
                .await
                .unwrap();
        let endpoint = distributed
            .namespace("routed-busy-thresholds".to_string())
            .unwrap()
            .component("workers".to_string())
            .unwrap()
            .endpoint("generate".to_string());
        let client = endpoint.client().await.unwrap();
        let parent_token = distributed.child_token();
        let load_context = RoutingLoadContext::start(
            client,
            RouterLoadSource::Decode,
            LoadThresholdHandle::new(LoadThresholdConfig {
                active_prefill_tokens_threshold_frac: Some(0.5),
                ..Default::default()
            }),
            &parent_token,
            None,
        )
        .await
        .unwrap();
        let monitor = load_context.monitor().unwrap();
        assert!(!monitor.thresholds().is_routed());

        let thresholds = load_context
            .scheduler_load_sender()
            .route_busy_thresholds()
            .expect("a decode context routes its busy thresholds");
        assert!(monitor.thresholds().is_routed());

        // A `/busy_threshold` update reaches the routed handle.
        load_context.load_thresholds().update(&LoadThresholdConfig {
            active_decode_blocks_threshold: Some(0.9),
            ..Default::default()
        });
        assert_eq!(
            thresholds.get(),
            LoadThresholdConfig {
                active_decode_blocks_threshold: Some(0.9),
                active_prefill_tokens_threshold_frac: Some(0.5),
                ..Default::default()
            }
        );

        drop(load_context);
        runtime.shutdown();
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn the_monitor_reads_back_the_kv_use_an_engine_published() {
        let runtime = Runtime::from_current().unwrap();
        let distributed =
            DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
                .await
                .unwrap();
        let endpoint = distributed
            .namespace(format!("monitor-kv-use-{}", uuid::Uuid::new_v4()))
            .unwrap()
            .component("workers".to_string())
            .unwrap()
            .endpoint("generate".to_string());
        endpoint.register_endpoint_instance().await.unwrap();
        let client = endpoint.client().await.unwrap();
        let worker_id = client.wait_for_instances().await.unwrap()[0].id();
        let load_context = RoutingLoadContext::start(
            client,
            RouterLoadSource::Decode,
            LoadThresholdHandle::new(Default::default()),
            &distributed.child_token(),
            None,
        )
        .await
        .unwrap();
        let monitor = load_context.monitor().unwrap();
        let worker = WorkerWithDpRank::new(worker_id, 0);
        assert_eq!(monitor.kv_used_blocks(worker), None);

        let publisher = EventPublisher::for_endpoint(&endpoint, crate::load::KV_METRICS_SUBJECT)
            .await
            .unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            // Published until seen: the subscription may start after the first messages.
            while monitor.kv_used_blocks(worker) != Some(40) {
                publisher
                    .publish(&crate::load::ActiveLoad {
                        worker_id,
                        kv_used_blocks: Some(40),
                        ..Default::default()
                    })
                    .await
                    .unwrap();
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("the monitor must record the published use");
        assert_eq!(
            monitor.kv_used_blocks(WorkerWithDpRank::new(worker_id, 1)),
            None
        );

        drop(load_context);
        distributed.shutdown();
    }

    #[tokio::test]
    async fn encode_context_retains_client_with_sequence_load_monitoring_disabled() {
        let runtime = Runtime::from_current().unwrap();
        let distributed =
            DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
                .await
                .unwrap();
        let endpoint = distributed
            .namespace("encode-routing-load".to_string())
            .unwrap()
            .component("workers".to_string())
            .unwrap()
            .endpoint("generate".to_string());
        let client = endpoint.client().await.unwrap();
        let parent_token = distributed.child_token();

        let load_context = RoutingLoadContext::start(
            client.clone(),
            RouterLoadSource::Encode,
            LoadThresholdHandle::new(Default::default()),
            &parent_token,
            None,
        )
        .await
        .unwrap();

        assert_eq!(load_context.source(), RouterLoadSource::Encode);
        assert_eq!(load_context.client().endpoint.id(), client.endpoint.id());
        assert!(load_context.monitor().is_none());
        assert!(!load_context.scheduler_load_sender().is_enabled());
        assert!(
            load_context
                .scheduler_load_sender()
                .route_busy_thresholds()
                .is_none()
        );
        load_context
            .scheduler_load_sender()
            .publish(snapshot(1, 100));
        assert_eq!(client.overloaded_instance_ids(), None);

        drop(load_context);
        assert!(!parent_token.is_cancelled());
        runtime.shutdown();
    }
}
