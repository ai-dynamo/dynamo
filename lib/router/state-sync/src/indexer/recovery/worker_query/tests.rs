// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use async_trait::async_trait;
use dynamo_kv_events::event::{
    KvCacheEvent, KvCacheEventData, KvCacheRemoveData, KvCacheStoreData, KvCacheStoredBlockData,
};
use dynamo_kv_events::residency::{ResidencyDomain, StorageTier};
use dynamo_kv_hashing::{ExternalSequenceBlockHash, LocalBlockHash};
use dynamo_kv_indexer::host::{KvIndexer, KvIndexerInterface, KvIndexerMetrics, LocalKvIndexer};
use dynamo_router_protocol::identity::{
    CacheOwnerId, CacheSemanticsId, ClusterId, IdentitySource, IndexerDomainId, PoolId,
    RoutingScopeId, StableDpSlotId,
};
use dynamo_router_protocol::worker::{DpRank, WorkerId, WorkerWithDpRank};
use dynamo_runtime::{
    DistributedRuntime, Runtime,
    component::TransportType,
    discovery::{
        Discovery, DiscoveryInstance, DiscoverySpec, EventTransportKind, MockDiscovery,
        SharedMockRegistry,
    },
    distributed::{DiscoveryBackend, DistributedConfig, RequestPlaneMode},
    protocols::EndpointId,
    storage::kv::Selector,
    transports::event_plane::{EventPublisher, EventScope},
};
use std::{
    collections::HashSet,
    path::Path,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
};
use tokio::sync::{Notify, oneshot, watch};

use crate::{
    indexer::{Indexer, LowerTierIndexers},
    membership::{
        KvSourceAmbiguity, KvSourceMembershipCoordinator, KvSourceMembershipView,
        KvStateEndpointResolution,
    },
    metrics::RouterWorkerStatusMetrics,
    runtime_configs::runtime_config_watch,
};
use dynamo_model_card::{
    local_model::runtime_config::ModelRuntimeConfig, model_card::ModelDeploymentCard,
};

#[derive(Default)]
struct MockTransport {
    responses: Mutex<Vec<WorkerKvQueryResponse>>,
    release: Mutex<Option<Arc<Notify>>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TargetCall {
    Admit(PublisherId, u64),
    Replace(PublisherId),
    Reset(PublisherId, RecoveryResetReason),
}

#[derive(Clone, Default)]
struct RecordingTarget {
    calls: Arc<Mutex<Vec<TargetCall>>>,
    initial_completions: Arc<AtomicUsize>,
    indexer: Option<IndexerRecoveryTarget>,
    reject_event_id: Option<u64>,
}

#[derive(Clone)]
struct BlockingTarget {
    blocked_worker: WorkerId,
    blocked_started: Arc<Notify>,
    blocked_release: Arc<Notify>,
    other_admitted: Arc<Notify>,
    calls: Arc<Mutex<Vec<(WorkerId, u64)>>>,
}

impl BlockingTarget {
    fn new(blocked_worker: WorkerId) -> Self {
        Self {
            blocked_worker,
            blocked_started: Arc::new(Notify::new()),
            blocked_release: Arc::new(Notify::new()),
            other_admitted: Arc::new(Notify::new()),
            calls: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

impl RecoveryTarget for RecordingTarget {
    async fn admit_event(
        &self,
        publisher_id: PublisherId,
        event: RouterEvent,
    ) -> anyhow::Result<()> {
        self.calls
            .lock()
            .await
            .push(TargetCall::Admit(publisher_id, event.event.event_id));
        anyhow::ensure!(
            self.reject_event_id != Some(event.event.event_id),
            "injected queue admission failure"
        );
        if let Some(indexer) = &self.indexer {
            return indexer.admit_event(publisher_id, event).await;
        }
        Ok(())
    }

    async fn replace_rank(
        &self,
        publisher_id: PublisherId,
        worker_id: WorkerId,
        dp_rank: DpRank,
        events: Vec<RouterEvent>,
    ) -> anyhow::Result<()> {
        self.calls
            .lock()
            .await
            .push(TargetCall::Replace(publisher_id));
        if let Some(indexer) = &self.indexer {
            return indexer
                .replace_rank(publisher_id, worker_id, dp_rank, events)
                .await;
        }
        Ok(())
    }

    async fn reset_rank(
        &self,
        publisher_id: PublisherId,
        worker_id: WorkerId,
        dp_rank: DpRank,
        reason: RecoveryResetReason,
    ) -> anyhow::Result<()> {
        self.calls
            .lock()
            .await
            .push(TargetCall::Reset(publisher_id, reason));
        if let Some(indexer) = &self.indexer {
            return indexer
                .reset_rank(publisher_id, worker_id, dp_rank, reason)
                .await;
        }
        Ok(())
    }

    async fn complete_initial_recovery(&self, _worker_id: WorkerId, _dp_rank: DpRank) {
        self.initial_completions.fetch_add(1, Ordering::SeqCst);
    }
}

impl RecoveryTarget for BlockingTarget {
    async fn admit_event(
        &self,
        _publisher_id: PublisherId,
        event: RouterEvent,
    ) -> anyhow::Result<()> {
        if event.worker_id == self.blocked_worker && event.event.event_id == 1 {
            self.blocked_started.notify_one();
            self.blocked_release.notified().await;
        }
        self.calls
            .lock()
            .await
            .push((event.worker_id, event.event.event_id));
        if event.worker_id != self.blocked_worker {
            self.other_admitted.notify_one();
        }
        Ok(())
    }

    async fn replace_rank(
        &self,
        _publisher_id: PublisherId,
        _worker_id: WorkerId,
        _dp_rank: DpRank,
        _events: Vec<RouterEvent>,
    ) -> anyhow::Result<()> {
        Ok(())
    }

    async fn reset_rank(
        &self,
        _publisher_id: PublisherId,
        _worker_id: WorkerId,
        _dp_rank: DpRank,
        _reason: RecoveryResetReason,
    ) -> anyhow::Result<()> {
        Ok(())
    }
}

#[async_trait]
impl WorkerQueryTransport for MockTransport {
    async fn query_worker(
        &self,
        _worker_id: WorkerId,
        _dp_rank: DpRank,
        _target: Instance,
        _start_event_id: Option<u64>,
        _end_event_id: Option<u64>,
    ) -> Result<WorkerKvQueryResponse> {
        if let Some(release) = self.release.lock().await.clone() {
            release.notified().await;
        }
        self.responses
            .lock()
            .await
            .pop()
            .context("missing mock recovery response")
    }
}

struct LocalIndexerTransport {
    indexer: LocalKvIndexer,
    requests: Mutex<Vec<(Option<u64>, Option<u64>)>>,
    snapshots: Mutex<Vec<bool>>,
    response_ready: Notify,
    release_response: Semaphore,
    /// Answers the next query in place of the worker, without waiting for release.
    next_answer: Mutex<Option<Result<WorkerKvQueryResponse>>>,
}

impl LocalIndexerTransport {
    fn new(buffer_size: usize) -> Self {
        Self {
            indexer: LocalKvIndexer::new(
                CancellationToken::new(),
                4,
                Arc::new(KvIndexerMetrics::new_unregistered()),
                buffer_size,
            ),
            requests: Mutex::new(Vec::new()),
            snapshots: Mutex::new(Vec::new()),
            response_ready: Notify::new(),
            release_response: Semaphore::new(0),
            next_answer: Mutex::new(None),
        }
    }

    async fn wait_for_response(&self) {
        tokio::time::timeout(Duration::from_secs(5), self.response_ready.notified())
            .await
            .expect("worker should answer the recovery query");
    }
}

#[async_trait]
impl WorkerQueryTransport for LocalIndexerTransport {
    async fn query_worker(
        &self,
        worker_id: WorkerId,
        dp_rank: DpRank,
        _target: Instance,
        start_event_id: Option<u64>,
        end_event_id: Option<u64>,
    ) -> Result<WorkerKvQueryResponse> {
        assert_eq!((worker_id, dp_rank), (42, 4));
        self.requests
            .lock()
            .await
            .push((start_event_id, end_event_id));
        if let Some(answer) = self.next_answer.lock().await.take() {
            return answer;
        }
        // Use production classification, then hold delivery so tests can inject live arrivals.
        let response = self
            .indexer
            .get_events_in_id_range(start_event_id, end_event_id)
            .await;
        self.snapshots
            .lock()
            .await
            .push(matches!(response, WorkerKvQueryResponse::TreeDump { .. }));
        self.response_ready.notify_one();
        self.release_response.acquire().await.unwrap().forget();
        Ok(response)
    }
}

async fn finish_local_response(
    client: &Arc<WorkerQueryClient<RecordingTarget>>,
    transport: &LocalIndexerTransport,
) {
    let slot = client.slots.get(&(42, 4)).unwrap().clone();
    transport.release_response.add_permits(1);
    tokio::time::timeout(Duration::from_secs(5), async {
        while slot.lock().await.rank.recovery_inflight {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("recovery should finish using only the local tail");
}

#[derive(Default)]
struct OrderedCancellationTransport {
    query_started: Notify,
    query_dropped: AtomicBool,
}

struct QueryDropFlag<'a>(&'a AtomicBool);

impl Drop for QueryDropFlag<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

#[derive(Default)]
struct SelectiveTimeoutTransport {
    slow_started: Notify,
}

#[async_trait]
impl WorkerQueryTransport for SelectiveTimeoutTransport {
    async fn query_worker(
        &self,
        worker_id: WorkerId,
        _dp_rank: DpRank,
        _target: Instance,
        _start_event_id: Option<u64>,
        _end_event_id: Option<u64>,
    ) -> Result<WorkerKvQueryResponse> {
        if worker_id == 1 {
            self.slow_started.notify_one();
            std::future::pending().await
        } else {
            Ok(WorkerKvQueryResponse::TooNew {
                requested_start: None,
                requested_end: None,
                newest_available: 0,
            })
        }
    }
}

#[async_trait]
impl WorkerQueryTransport for OrderedCancellationTransport {
    async fn query_worker(
        &self,
        _worker_id: WorkerId,
        _dp_rank: DpRank,
        _target: Instance,
        _start_event_id: Option<u64>,
        _end_event_id: Option<u64>,
    ) -> Result<WorkerKvQueryResponse> {
        let _drop_flag = QueryDropFlag(&self.query_dropped);
        self.query_started.notify_one();
        std::future::pending().await
    }
}

async fn shared_drt(store_path: &Path) -> DistributedRuntime {
    DistributedRuntime::new(
        Runtime::from_current().unwrap(),
        DistributedConfig {
            discovery_backend: DiscoveryBackend::KvStore(Selector::File(store_path.to_path_buf())),
            nats_config: None,
            request_plane: RequestPlaneMode::Tcp,
            response_plane: None,
            event_transport_kind: EventTransportKind::Zmq,
        },
    )
    .await
    .unwrap()
}

fn shared_component(drt: &DistributedRuntime, namespace: &str) -> Component {
    drt.namespace(namespace)
        .unwrap()
        .component("router")
        .unwrap()
}

fn indexer() -> (KvIndexer, Indexer) {
    let metrics = Arc::new(KvIndexerMetrics::new_unregistered());
    let indexer = KvIndexer::new(CancellationToken::new(), 4, metrics);
    (
        indexer.clone(),
        Indexer::Single {
            primary: indexer,
            lower_tier: LowerTierIndexers::new(1, 4),
            approx: None,
            primary_records_routing_decisions: false,
            session_updates: None,
        },
    )
}

fn cache_owner_id() -> CacheOwnerId {
    CacheOwnerId::new(
        PoolId::new(
            IndexerDomainId::new(
                CacheSemanticsId::new([1; 16], IdentitySource::Explicit),
                RoutingScopeId::new([2; 16], IdentitySource::Explicit),
            ),
            ClusterId::new(3),
        ),
        StableDpSlotId::new([4; 16], IdentitySource::Explicit),
    )
}

fn source_for(
    endpoint: &EndpointId,
    worker: WorkerWithDpRank,
    publisher_id: u64,
    recovery_target: Option<Instance>,
) -> KvEventSource {
    KvEventSource {
        kv_state_endpoint: endpoint.clone(),
        worker,
        publisher_id,
        recovery_target,
    }
}

fn source(endpoint: &EndpointId, publisher_id: u64) -> KvEventSource {
    source_for(
        endpoint,
        WorkerWithDpRank::new(42, 4),
        publisher_id,
        Some(Instance {
            namespace: endpoint.namespace.clone(),
            component: endpoint.component.clone(),
            endpoint: format!("query-{publisher_id}"),
            instance_id: publisher_id,
            transport: TransportType::Nats(String::new()),
            device_type: None,
            request_plane_codec: None,
        }),
    )
}

fn store(event_id: u64) -> RouterEvent {
    RouterEvent::new(
        42,
        KvCacheEvent {
            event_id,
            data: KvCacheEventData::Stored(KvCacheStoreData {
                parent_hash: None,
                start_position: None,
                blocks: vec![KvCacheStoredBlockData {
                    block_hash: ExternalSequenceBlockHash(event_id),
                    tokens_hash: LocalBlockHash(event_id),
                    mm_extra_info: None,
                }],
            }),
            dp_rank: 4,
        },
    )
}

fn clear_for(worker: WorkerWithDpRank, event_id: u64) -> RouterEvent {
    RouterEvent::new(
        worker.worker_id,
        KvCacheEvent {
            event_id,
            data: KvCacheEventData::Cleared,
            dp_rank: worker.dp_rank,
        },
    )
}

fn ready_source(source: &KvEventSource) -> KvSourceId {
    source.source_id()
}

#[tokio::test]
async fn direct_transport_gate_requires_the_exact_source_id() {
    let serving = EndpointId::from("test.router.generate");
    let kv_endpoint = EndpointId::from("test.router.kv");
    let worker = WorkerWithDpRank::new(42, 4);
    let source = source_for(&kv_endpoint, worker, 100, None);
    let view = membership_view(
        &serving,
        &kv_endpoint,
        [(worker, KvSourceStatus::ActiveLiveOnly(source.clone()))],
    );
    let (_tx, rx) = watch::channel(view);
    let client = WorkerQueryClient::new_target_for_test(
        RecordingTarget::default(),
        rx,
        Arc::new(MockTransport::default()),
    );

    client
        .sync_membership_with_ready_sources(&HashSet::new())
        .await;
    assert!(!client.publisher_bindings.contains_key(&source.publisher_id));

    client
        .sync_membership_with_ready_sources(&HashSet::from([source_for(
            &kv_endpoint,
            worker,
            99,
            None,
        )
        .source_id()]))
        .await;
    assert!(!client.publisher_bindings.contains_key(&source.publisher_id));

    client
        .sync_membership_with_ready_sources(&HashSet::from([ready_source(&source)]))
        .await;
    assert!(client.publisher_bindings.contains_key(&source.publisher_id));
}

#[tokio::test]
async fn suppressing_an_active_legacy_source_resets_its_rank() {
    let serving = EndpointId::from("test.router.generate");
    let kv_endpoint = EndpointId::from("test.router.kv");
    let worker = WorkerWithDpRank::new(42, 4);
    let source = source_for(&kv_endpoint, worker, 100, None);
    let initial = membership_view(
        &serving,
        &kv_endpoint,
        [(worker, KvSourceStatus::ActiveLiveOnly(source.clone()))],
    );
    let (_tx, rx) = watch::channel(initial.clone());
    let target = RecordingTarget::default();
    let client = WorkerQueryClient::new_target_for_test(
        target.clone(),
        rx,
        Arc::new(MockTransport::default()),
    );
    client.reconcile_view(initial).await;
    client
        .handle_live_batch(100, vec![store_for(worker, 1)])
        .await;
    target.calls.lock().await.clear();

    client
        .reconcile_view(membership_view(
            &serving,
            &kv_endpoint,
            [(worker, KvSourceStatus::Suppressed)],
        ))
        .await;

    assert_eq!(
        target.calls.lock().await.as_slice(),
        &[TargetCall::Reset(100, RecoveryResetReason::Lifecycle)]
    );
    assert!(!client.publisher_bindings.contains_key(&100));
}

#[tokio::test]
async fn transport_fence_resets_before_same_source_reactivation() {
    let serving = EndpointId::from("test.router.generate");
    let kv_endpoint = EndpointId::from("test.router.kv");
    let worker = WorkerWithDpRank::new(42, 4);
    let source = source_for(&kv_endpoint, worker, 100, None);
    let view = membership_view(
        &serving,
        &kv_endpoint,
        [(worker, KvSourceStatus::ActiveLiveOnly(source.clone()))],
    );
    let (_tx, rx) = watch::channel(view);
    let target = RecordingTarget::default();
    let client = WorkerQueryClient::new_target_for_test(
        target.clone(),
        rx,
        Arc::new(MockTransport::default()),
    );
    let ready = HashSet::from([ready_source(&source)]);
    client.sync_membership_with_ready_sources(&ready).await;
    client.handle_live_batch(100, vec![store(1)]).await;
    target.calls.lock().await.clear();

    assert!(client.fence_transport(100).await);
    assert!(!client.publisher_bindings.contains_key(&100));
    client.handle_live_batch(100, vec![store(2)]).await;
    assert_eq!(
        target.calls.lock().await.as_slice(),
        &[TargetCall::Reset(100, RecoveryResetReason::Lifecycle)]
    );

    client.sync_membership_with_ready_sources(&ready).await;
    assert!(client.publisher_bindings.contains_key(&100));
    client.handle_live_batch(100, vec![store(3)]).await;
    assert_eq!(
        target.calls.lock().await.as_slice(),
        &[
            TargetCall::Reset(100, RecoveryResetReason::Lifecycle),
            TargetCall::Admit(100, 3),
        ]
    );
}

#[tokio::test]
async fn independent_source_handlers_enter_worker_query_concurrently_and_keep_fifo() {
    let serving = EndpointId::from("test.router.generate");
    let kv_endpoint = EndpointId::from("test.router.kv");
    let worker_a = WorkerWithDpRank::new(42, 4);
    let worker_b = WorkerWithDpRank::new(43, 4);
    let source_a = source_for(&kv_endpoint, worker_a, 100, None);
    let source_b = source_for(&kv_endpoint, worker_b, 200, None);
    let view = membership_view(
        &serving,
        &kv_endpoint,
        [
            (worker_a, KvSourceStatus::ActiveLiveOnly(source_a.clone())),
            (worker_b, KvSourceStatus::ActiveLiveOnly(source_b.clone())),
        ],
    );
    let (_tx, rx) = watch::channel(view);
    let target = BlockingTarget::new(worker_a.worker_id);
    let client = WorkerQueryClient::new_target_for_test(
        target.clone(),
        rx,
        Arc::new(MockTransport::default()),
    );
    client
        .sync_membership_with_ready_sources(&HashSet::from([
            ready_source(&source_a),
            ready_source(&source_b),
        ]))
        .await;

    let source_a_client = client.clone();
    let source_a_task = tokio::spawn(async move {
        source_a_client
            .handle_live_batch(100, vec![store_for(worker_a, 1), store_for(worker_a, 2)])
            .await;
    });
    tokio::time::timeout(Duration::from_secs(1), target.blocked_started.notified())
        .await
        .expect("source A should block inside admission");

    let source_b_client = client.clone();
    let source_b_task = tokio::spawn(async move {
        source_b_client
            .handle_live_batch(200, vec![store_for(worker_b, 1), store_for(worker_b, 2)])
            .await;
    });
    tokio::time::timeout(Duration::from_secs(1), target.other_admitted.notified())
        .await
        .expect("source B should enter admission while source A is blocked");

    target.blocked_release.notify_one();
    source_a_task.await.unwrap();
    source_b_task.await.unwrap();
    let calls = target.calls.lock().await.clone();
    let a_ids = calls
        .iter()
        .filter_map(|(worker_id, event_id)| (*worker_id == worker_a.worker_id).then_some(*event_id))
        .collect::<Vec<_>>();
    let b_ids = calls
        .iter()
        .filter_map(|(worker_id, event_id)| (*worker_id == worker_b.worker_id).then_some(*event_id))
        .collect::<Vec<_>>();
    assert_eq!(a_ids, vec![1, 2]);
    assert_eq!(b_ids, vec![1, 2]);
}

#[tokio::test]
async fn exact_removal_and_stale_recovery_are_fenced_by_publisher() {
    let serving = EndpointId::from("test.router.generate");
    let kv_endpoint = EndpointId::from("test.router.kv");
    let (kv_indexer, indexer) = indexer();
    let transport = Arc::new(MockTransport::default());
    let worker = WorkerWithDpRank::new(42, 4);
    let old = source(&kv_endpoint, 100);
    let new = source_for(&kv_endpoint, worker, 205, None);
    let initial = membership_view(
        &serving,
        &kv_endpoint,
        [(worker, KvSourceStatus::ActiveRecoverable(old.clone()))],
    );
    let (_tx, rx) = watch::channel(initial.clone());
    let client = WorkerQueryClient::new_for_test(indexer, rx, transport.clone());
    let release = Arc::new(Notify::new());
    *transport.release.lock().await = Some(release.clone());
    transport
        .responses
        .lock()
        .await
        .push(WorkerKvQueryResponse::TreeDump {
            events: vec![store(100)],
            last_event_id: 100,
            reset_scope: ResetScope::All,
        });

    client.reconcile_view(initial).await;
    let old_binding = client
        .publisher_bindings
        .get(&100)
        .expect("source A should be active")
        .binding
        .clone();
    client
        .reconcile_view(membership_view(
            &serving,
            &kv_endpoint,
            [(
                worker,
                KvSourceStatus::Ambiguous(KvSourceAmbiguity::Incarnations {
                    publisher_ids: vec![100, 205],
                }),
            )],
        ))
        .await;
    assert!(!client.publisher_bindings.contains_key(&100));
    assert!(!client.publisher_bindings.contains_key(&205));

    client
        .reconcile_view(membership_view(
            &serving,
            &kv_endpoint,
            [(worker, KvSourceStatus::ActiveLiveOnly(new))],
        ))
        .await;
    assert!(!client.publisher_bindings.contains_key(&100));
    assert!(client.publisher_bindings.contains_key(&205));

    client
        .clone()
        .finish_recovery(
            (worker.worker_id, worker.dp_rank),
            old_binding,
            CancellationToken::new(),
            RecoveryRound::First,
            Ok(WorkerKvQueryResponse::TreeDump {
                events: vec![store(100)],
                last_event_id: 100,
                reset_scope: ResetScope::All,
            }),
        )
        .await;
    release.notify_waiters();
    client.handle_live_batch(100, vec![store(101)]).await;
    client
        .handle_live_batch(205, vec![store_for(worker, 1)])
        .await;
    client
        .handle_live_batch(100, vec![clear_for(worker, 102)])
        .await;
    kv_indexer.flush().await;
    let events = kv_indexer.dump_events().await.unwrap();
    assert!(events.iter().all(|event| event.event.event_id != 100));
    assert!(events.iter().all(|event| event.event.event_id != 101));
    assert!(contains_rank_block(&events, worker, 1));
}

#[tokio::test]
async fn coalesced_view_with_same_source_does_not_reset() {
    let serving = EndpointId::from("test.router.generate");
    let kv_endpoint = EndpointId::from("test.router.kv");
    let worker = WorkerWithDpRank::new(42, 4);
    let source = source_for(&kv_endpoint, worker, 100, None);
    let initial = membership_view(
        &serving,
        &kv_endpoint,
        [(worker, KvSourceStatus::ActiveLiveOnly(source.clone()))],
    );
    let (_tx, rx) = watch::channel(initial.clone());
    let (kv_indexer, indexer) = indexer();
    let client = WorkerQueryClient::new_for_test(indexer, rx, Arc::new(MockTransport::default()));

    client.reconcile_view(initial).await;
    client
        .handle_live_batch(100, vec![store_for(worker, 1)])
        .await;
    kv_indexer.flush().await;
    assert!(contains_block(&kv_indexer.dump_events().await.unwrap(), 1));

    client
        .reconcile_view(membership_view(
            &serving,
            &kv_endpoint,
            [(worker, KvSourceStatus::ActiveLiveOnly(source))],
        ))
        .await;
    kv_indexer.flush().await;
    assert!(contains_block(&kv_indexer.dump_events().await.unwrap(), 1));
    assert!(client.publisher_bindings.contains_key(&100));
}

#[tokio::test]
async fn removed_rank_resets_old_source_before_new_source_appears() {
    let serving = EndpointId::from("test.router.generate");
    let kv_endpoint = EndpointId::from("test.router.kv");
    let worker = WorkerWithDpRank::new(42, 4);
    let initial = membership_view(
        &serving,
        &kv_endpoint,
        [(
            worker,
            KvSourceStatus::ActiveLiveOnly(source_for(&kv_endpoint, worker, 100, None)),
        )],
    );
    let (_tx, rx) = watch::channel(initial.clone());
    let target = RecordingTarget::default();
    let client = WorkerQueryClient::new_target_for_test(
        target.clone(),
        rx,
        Arc::new(MockTransport::default()),
    );

    client.reconcile_view(initial).await;
    target.calls.lock().await.clear();
    client
        .reconcile_view(membership_view(&serving, &kv_endpoint, std::iter::empty()))
        .await;
    assert_eq!(
        target.calls.lock().await.as_slice(),
        &[TargetCall::Reset(100, RecoveryResetReason::Lifecycle)]
    );

    target.calls.lock().await.clear();
    client
        .reconcile_view(membership_view(
            &serving,
            &kv_endpoint,
            [(
                worker,
                KvSourceStatus::ActiveLiveOnly(source_for(&kv_endpoint, worker, 205, None)),
            )],
        ))
        .await;
    assert!(target.calls.lock().await.is_empty());
    assert!(client.publisher_bindings.contains_key(&205));
}

#[tokio::test]
async fn discovery_removal_preserves_stable_cache_owner() {
    let serving = EndpointId::from("test.router.generate");
    let kv_endpoint = EndpointId::from("test.router.kv");
    let worker = WorkerWithDpRank::new(42, 4);
    let initial = membership_view(
        &serving,
        &kv_endpoint,
        [(
            worker,
            KvSourceStatus::ActiveLiveOnly(source_for(&kv_endpoint, worker, 100, None)),
        )],
    );
    let (_tx, rx) = watch::channel(initial.clone());
    let (_primary, indexer) = indexer();
    let lower_tier = match &indexer {
        Indexer::Single { lower_tier, .. } => lower_tier.clone(),
        _ => unreachable!(),
    };
    let client = WorkerQueryClient::new_for_test(indexer, rx, Arc::new(MockTransport::default()));

    client.reconcile_view(initial).await;
    let domain_store = |event_id, domain| {
        let event = KvCacheEvent {
            event_id,
            data: KvCacheEventData::Stored(KvCacheStoreData {
                parent_hash: None,
                start_position: None,
                blocks: vec![KvCacheStoredBlockData {
                    block_hash: ExternalSequenceBlockHash(event_id),
                    tokens_hash: LocalBlockHash(event_id),
                    mm_extra_info: None,
                }],
            }),
            dp_rank: worker.dp_rank,
        };
        match domain {
            ResidencyDomain::Worker => RouterEvent::with_residency_domain(
                worker.worker_id,
                event,
                StorageTier::HostPinned,
                ResidencyDomain::Worker,
            ),
            ResidencyDomain::CacheOwner => RouterEvent::with_cache_owner(
                worker.worker_id,
                event,
                StorageTier::HostPinned,
                cache_owner_id(),
            ),
        }
    };
    client
        .handle_live_batch(
            100,
            vec![
                domain_store(1, ResidencyDomain::Worker),
                domain_store(2, ResidencyDomain::CacheOwner),
            ],
        )
        .await;
    let host_index = lower_tier.get_or_create(StorageTier::HostPinned);
    assert_eq!(host_index.dump_events().await.unwrap().len(), 2);

    client
        .reconcile_view(membership_view(&serving, &kv_endpoint, std::iter::empty()))
        .await;
    let retained = host_index.dump_events().await.unwrap();
    assert_eq!(retained.len(), 1);
    assert_eq!(
        retained[0].residency_domain,
        dynamo_kv_events::residency::WireResidencyDomain::explicit(ResidencyDomain::CacheOwner)
    );
    assert_eq!(retained[0].state_source, Some(cache_owner_id()));
}

#[tokio::test(start_paused = true)]
async fn gap_recovery_runs_during_snapshot_and_snapshots_progress_during_backoff() {
    let serving = EndpointId::from("test.router.generate");
    let kv_endpoint = EndpointId::from("test.router.kv");
    let (_tx, rx) = watch::channel(membership_view(&serving, &kv_endpoint, std::iter::empty()));
    let transport = Arc::new(SelectiveTimeoutTransport::default());
    let client = WorkerQueryClient::new_target_for_test_with_recovery(
        RecordingTarget::default(),
        rx,
        transport.clone(),
        Arc::new(Semaphore::new(1)),
        Arc::new(Semaphore::new(1)),
        Duration::from_millis(20),
    );
    let slow_target = source(&kv_endpoint, 1).recovery_target.unwrap();
    let healthy_target = source(&kv_endpoint, 2).recovery_target.unwrap();
    let slow_client = client.clone();
    let slow = tokio::spawn(async move {
        slow_client
            .fetch_recovery_response((1, 0), slow_target, None, None, RECOVERY_MAX_RETRIES)
            .await
    });
    transport.slow_started.notified().await;

    // The slow gap reaches the worker while the snapshot is still in flight.
    let gap_target = source(&kv_endpoint, 1).recovery_target.unwrap();
    let mut slow_gap =
        Box::pin(client.fetch_recovery_response((1, 1), gap_target, Some(7), None, 1));
    assert!(futures::poll!(&mut slow_gap).is_pending());
    assert!(futures::poll!(Box::pin(transport.slow_started.notified())).is_ready());

    let gap = client.fetch_recovery_response((2, 0), healthy_target.clone(), Some(7), None, 1);
    tokio::pin!(gap);
    assert!(futures::poll!(&mut gap).is_pending());
    drop(slow_gap);
    assert!(matches!(futures::poll!(gap), std::task::Poll::Ready(Ok(_))));

    let response = tokio::time::timeout(
        Duration::from_millis(100),
        client.fetch_recovery_response((2, 0), healthy_target, None, None, RECOVERY_MAX_RETRIES),
    )
    .await
    .expect("healthy recovery remained blocked behind another target's retry backoff")
    .unwrap();
    assert!(matches!(response, WorkerKvQueryResponse::TooNew { .. }));
    slow.abort();
}

#[tokio::test(start_paused = true)]
async fn explicit_dump_failure_is_retried_before_degraded_fallback() {
    let serving = EndpointId::from("test.router.generate");
    let kv_endpoint = EndpointId::from("test.router.kv");
    let (_tx, rx) = watch::channel(membership_view(&serving, &kv_endpoint, std::iter::empty()));
    let transport = Arc::new(MockTransport::default());
    transport.responses.lock().await.extend([
        WorkerKvQueryResponse::TreeDump {
            events: Vec::new(),
            last_event_id: 7,
            reset_scope: ResetScope::All,
        },
        WorkerKvQueryResponse::TreeDumpFailed {
            last_event_id: 6,
            message: "snapshot temporarily unavailable".to_string(),
        },
    ]);
    let client = WorkerQueryClient::new_target_for_test(RecordingTarget::default(), rx, transport);
    let target = source(&kv_endpoint, 1).recovery_target.unwrap();

    let response = client
        .fetch_recovery_response((1, 0), target, None, None, RECOVERY_MAX_RETRIES)
        .await
        .unwrap();

    assert!(matches!(
        response,
        WorkerKvQueryResponse::TreeDump {
            last_event_id: 7,
            reset_scope: ResetScope::All,
            ..
        }
    ));
}

#[tokio::test(start_paused = true)]
async fn exhausted_dump_failures_remain_non_authoritative() {
    let serving = EndpointId::from("test.router.generate");
    let kv_endpoint = EndpointId::from("test.router.kv");
    let (_tx, rx) = watch::channel(membership_view(&serving, &kv_endpoint, std::iter::empty()));
    let transport = Arc::new(MockTransport::default());
    transport
        .responses
        .lock()
        .await
        .extend(
            (0..RECOVERY_MAX_RETRIES).map(|_| WorkerKvQueryResponse::TreeDumpFailed {
                last_event_id: 6,
                message: "snapshot unavailable".to_string(),
            }),
        );
    let client = WorkerQueryClient::new_target_for_test(RecordingTarget::default(), rx, transport);
    let target = source(&kv_endpoint, 1).recovery_target.unwrap();

    let error = client
        .fetch_recovery_response((1, 0), target, None, None, RECOVERY_MAX_RETRIES)
        .await
        .unwrap_err();

    assert!(error.is::<NonAuthoritativeRecoveryError>());
}

#[tokio::test]
async fn stale_target_fault_does_not_reset_or_fence_the_replacement_source() {
    let serving = EndpointId::from("test.router.generate");
    let kv_endpoint = EndpointId::from("test.router.kv");
    let worker = WorkerWithDpRank::new(42, 4);
    let view = membership_view(
        &serving,
        &kv_endpoint,
        [(
            worker,
            KvSourceStatus::ActiveLiveOnly(source_for(&kv_endpoint, worker, 205, None)),
        )],
    );
    let (_tx, rx) = watch::channel(view.clone());
    let target = RecordingTarget::default();
    let client = WorkerQueryClient::new_target_for_test(
        target.clone(),
        rx,
        Arc::new(MockTransport::default()),
    );
    client.reconcile_view(view).await;

    assert_eq!(
        client
            .handle_target_fault(worker.worker_id, worker.dp_rank, 100, true)
            .await,
        TargetFaultDisposition::Stale
    );
    assert!(target.calls.lock().await.is_empty());
    assert!(client.publisher_bindings.contains_key(&205));
}

#[tokio::test]
async fn rejected_source_stays_ineligible_until_exact_identity_changes() {
    let serving = EndpointId::from("test.router.generate");
    let kv_endpoint = EndpointId::from("test.router.kv");
    let worker = WorkerWithDpRank::new(42, 4);
    let source = source_for(&kv_endpoint, worker, 205, None);
    let view = membership_view(
        &serving,
        &kv_endpoint,
        [(worker, KvSourceStatus::ActiveLiveOnly(source.clone()))],
    );
    let (_tx, rx) = watch::channel(view.clone());
    let target = RecordingTarget::default();
    let client =
        WorkerQueryClient::new_target_for_test(target, rx, Arc::new(MockTransport::default()));
    client.reconcile_view(view.clone()).await;

    assert_eq!(
        client
            .reject_source(worker.worker_id, worker.dp_rank, 205)
            .await,
        TargetFaultDisposition::Fenced
    );
    assert!(!client.publisher_bindings.contains_key(&205));
    client.reconcile_view(view).await;
    assert!(!client.publisher_bindings.contains_key(&205));

    client
        .reconcile_view(membership_view(
            &serving,
            &kv_endpoint,
            [(
                worker,
                KvSourceStatus::ActiveLiveOnly(source_for(&kv_endpoint, worker, 206, None)),
            )],
        ))
        .await;
    assert!(client.publisher_bindings.contains_key(&206));
}

#[tokio::test]
async fn live_admission_carries_the_publisher_id() {
    let serving = EndpointId::from("test.router.generate");
    let kv_endpoint = EndpointId::from("test.router.kv");
    let worker = WorkerWithDpRank::new(42, 4);
    let view = membership_view(
        &serving,
        &kv_endpoint,
        [(
            worker,
            KvSourceStatus::ActiveLiveOnly(source_for(&kv_endpoint, worker, 205, None)),
        )],
    );
    let (_tx, rx) = watch::channel(view.clone());
    let target = RecordingTarget::default();
    let client = WorkerQueryClient::new_target_for_test(
        target.clone(),
        rx,
        Arc::new(MockTransport::default()),
    );
    client.reconcile_view(view).await;

    client
        .handle_live_batch(205, vec![store_for(worker, 1)])
        .await;

    assert_eq!(*target.calls.lock().await, vec![TargetCall::Admit(205, 1)]);
}

#[tokio::test]
async fn failed_reset_retains_source_fence_and_slot() {
    let serving = EndpointId::from("test.router.generate");
    let kv_endpoint = EndpointId::from("test.router.kv");
    let worker = WorkerWithDpRank::new(42, 4);
    let initial = membership_view(
        &serving,
        &kv_endpoint,
        [(
            worker,
            KvSourceStatus::ActiveLiveOnly(source_for(&kv_endpoint, worker, 100, None)),
        )],
    );
    let (_tx, rx) = watch::channel(initial.clone());
    let (kv_indexer, indexer) = indexer();
    let client = WorkerQueryClient::new_for_test(indexer, rx, Arc::new(MockTransport::default()));
    client.reconcile_view(initial).await;

    kv_indexer.shutdown();
    kv_indexer.event_sender().closed().await;
    let replacement = membership_view(
        &serving,
        &kv_endpoint,
        [(
            worker,
            KvSourceStatus::ActiveLiveOnly(source_for(&kv_endpoint, worker, 205, None)),
        )],
    );
    client.reconcile_view(replacement.clone()).await;
    client.reconcile_view(replacement).await;

    let key = (worker.worker_id, worker.dp_rank);
    let slot = client.slots.get(&key).unwrap().clone();
    let slot = slot.lock().await;
    assert!(slot.active.is_none());
    assert_eq!(
        slot.pending_reset,
        Some(source_for(&kv_endpoint, worker, 100, None).source_id())
    );
    drop(slot);
    assert!(!client.publisher_bindings.contains_key(&205));

    client
        .reconcile_view(membership_view(&serving, &kv_endpoint, std::iter::empty()))
        .await;
    assert!(client.slots.contains_key(&key));
    assert!(
        client
            .slots
            .get(&key)
            .unwrap()
            .lock()
            .await
            .pending_reset
            .is_some()
    );
}

#[tokio::test]
async fn live_clear_enqueue_failure_does_not_advance_cursor_and_fences_rank() {
    let serving = EndpointId::from("test.router.generate");
    let kv_endpoint = EndpointId::from("test.router.kv");
    let worker = WorkerWithDpRank::new(42, 4);
    let view = membership_view(
        &serving,
        &kv_endpoint,
        [(
            worker,
            KvSourceStatus::ActiveLiveOnly(source_for(&kv_endpoint, worker, 100, None)),
        )],
    );
    let (_tx, rx) = watch::channel(view.clone());
    let (kv_indexer, indexer) = indexer();
    let client = WorkerQueryClient::new_for_test(indexer, rx, Arc::new(MockTransport::default()));
    client.reconcile_view(view).await;
    kv_indexer.shutdown();
    kv_indexer.event_sender().closed().await;

    client
        .handle_live_batch(100, vec![clear_for(worker, 1)])
        .await;

    let slot = client
        .slots
        .get(&(worker.worker_id, worker.dp_rank))
        .unwrap()
        .clone();
    let slot = slot.lock().await;
    assert_eq!(slot.rank.last_admitted_id(), None);
    assert!(slot.pending_reset.is_some());
}

#[tokio::test]
async fn replacement_joins_old_recovery_before_rebinding() {
    let serving = EndpointId::from("test.router.generate");
    let kv_endpoint = EndpointId::from("test.router.kv");
    let worker = WorkerWithDpRank::new(42, 4);
    let shared_target = source(&kv_endpoint, 100).recovery_target.unwrap();
    let initial = membership_view(
        &serving,
        &kv_endpoint,
        [(
            worker,
            KvSourceStatus::ActiveRecoverable(source_for(
                &kv_endpoint,
                worker,
                100,
                Some(shared_target.clone()),
            )),
        )],
    );
    let (_tx, rx) = watch::channel(initial.clone());
    let (_, indexer) = indexer();
    let transport = Arc::new(OrderedCancellationTransport::default());
    let client = WorkerQueryClient::new_for_test(indexer, rx, transport.clone());
    client.reconcile_view(initial).await;
    transport.query_started.notified().await;

    let replacement = membership_view(
        &serving,
        &kv_endpoint,
        [(
            worker,
            KvSourceStatus::ActiveRecoverable(source_for(
                &kv_endpoint,
                worker,
                205,
                Some(shared_target),
            )),
        )],
    );
    client.reconcile_view(replacement).await;
    assert!(transport.query_dropped.load(Ordering::SeqCst));
    assert!(client.publisher_bindings.contains_key(&205));
}

#[tokio::test]
async fn foreign_clear_recovery_fences_rank_without_live_event_salvage() {
    let serving = EndpointId::from("test.router.generate");
    let kv_endpoint = EndpointId::from("test.router.kv");
    let worker = WorkerWithDpRank::new(42, 4);
    let view = membership_view(
        &serving,
        &kv_endpoint,
        [(
            worker,
            KvSourceStatus::ActiveRecoverable(source(&kv_endpoint, 100)),
        )],
    );
    let (_tx, rx) = watch::channel(view.clone());
    let (kv_indexer, indexer) = indexer();
    let transport = Arc::new(MockTransport::default());
    *transport.release.lock().await = Some(Arc::new(Notify::new()));
    let client = WorkerQueryClient::new_for_test(indexer, rx, transport);
    client.reconcile_view(view).await;
    client.handle_live_batch(100, vec![store(1)]).await;
    let binding = client.publisher_bindings.get(&100).unwrap().binding.clone();

    let outcome = client
        .clone()
        .finish_recovery(
            (worker.worker_id, worker.dp_rank),
            binding,
            CancellationToken::new(),
            RecoveryRound::First,
            Ok(WorkerKvQueryResponse::Events {
                events: vec![clear_for(WorkerWithDpRank::new(99, 4), 2)],
                last_event_id: 2,
            }),
        )
        .await;
    assert_eq!(outcome, RecoveryOutcome::Settled);

    let events = kv_indexer.dump_events().await.unwrap();
    assert!(!contains_block(&events, 1));
    let slot = client
        .slots
        .get(&(worker.worker_id, worker.dp_rank))
        .unwrap()
        .clone();
    let slot = slot.lock().await;
    assert!(!slot.rank.recovery_inflight);
    assert!(slot.pending_reset.is_some());
}

#[tokio::test]
async fn clear_tree_dump_reset_failure_keeps_rank_fenced() {
    let serving = EndpointId::from("test.router.generate");
    let kv_endpoint = EndpointId::from("test.router.kv");
    let worker = WorkerWithDpRank::new(42, 4);
    let view = membership_view(
        &serving,
        &kv_endpoint,
        [(
            worker,
            KvSourceStatus::ActiveRecoverable(source(&kv_endpoint, 100)),
        )],
    );
    let (_tx, rx) = watch::channel(view.clone());
    let (kv_indexer, indexer) = indexer();
    let transport = Arc::new(MockTransport::default());
    *transport.release.lock().await = Some(Arc::new(Notify::new()));
    let client = WorkerQueryClient::new_for_test(indexer, rx, transport);
    client.reconcile_view(view).await;
    client.handle_live_batch(100, vec![store(1)]).await;
    let binding = client.publisher_bindings.get(&100).unwrap().binding.clone();
    kv_indexer.shutdown();
    kv_indexer.event_sender().closed().await;

    let outcome = client
        .clone()
        .finish_recovery(
            (worker.worker_id, worker.dp_rank),
            binding,
            CancellationToken::new(),
            RecoveryRound::First,
            Ok(WorkerKvQueryResponse::TreeDump {
                events: vec![clear_for(worker, 2)],
                last_event_id: 2,
                reset_scope: ResetScope::All,
            }),
        )
        .await;
    assert_eq!(outcome, RecoveryOutcome::Settled);

    let slot = client
        .slots
        .get(&(worker.worker_id, worker.dp_rank))
        .unwrap()
        .clone();
    let slot = slot.lock().await;
    assert!(!slot.rank.recovery_inflight);
    assert_eq!(slot.rank.last_admitted_id(), None);
    assert!(slot.pending_reset.is_some());
}

#[tokio::test]
async fn non_authoritative_dump_failure_leaves_state_and_cursor_unchanged() {
    let serving = EndpointId::from("test.router.generate");
    let kv_endpoint = EndpointId::from("test.router.kv");
    let worker = WorkerWithDpRank::new(42, 4);
    let view = membership_view(
        &serving,
        &kv_endpoint,
        [(
            worker,
            KvSourceStatus::ActiveRecoverable(source(&kv_endpoint, 100)),
        )],
    );
    let (_tx, rx) = watch::channel(view.clone());
    let transport = Arc::new(MockTransport::default());
    *transport.release.lock().await = Some(Arc::new(Notify::new()));
    let target = RecordingTarget::default();
    let client = WorkerQueryClient::new_target_for_test(target.clone(), rx, transport);
    client.reconcile_view(view).await;
    client.handle_live_batch(100, vec![store(2)]).await;
    let binding = client.publisher_bindings.get(&100).unwrap().binding.clone();

    let outcome = client
        .clone()
        .finish_recovery(
            (worker.worker_id, worker.dp_rank),
            binding,
            CancellationToken::new(),
            RecoveryRound::First,
            Err(NonAuthoritativeRecoveryError {
                message: "snapshot unavailable".to_string(),
            }
            .into()),
        )
        .await;
    assert_eq!(outcome, RecoveryOutcome::Deferred);

    assert!(target.calls.lock().await.is_empty());
    let slot = client
        .slots
        .get(&(worker.worker_id, worker.dp_rank))
        .unwrap()
        .clone();
    let slot = slot.lock().await;
    assert_eq!(slot.rank.last_admitted_id(), None);
    assert!(!slot.rank.recovery_inflight);
    assert!(slot.pending_reset.is_none());
    drop(slot);
    client.shutdown().await;
}

/// Activate rank (42, 4) on a worker holding events 1 and 2, and wait until the worker
/// has answered the initial recovery query. The answer is held until the test releases it.
async fn activate_local_source(
    buffer_size: usize,
    reject_event_id: Option<u64>,
) -> (
    Arc<WorkerQueryClient<RecordingTarget>>,
    Arc<LocalIndexerTransport>,
    KvIndexer,
    RecordingTarget,
) {
    let serving = EndpointId::from("test.router.generate");
    let kv_endpoint = EndpointId::from("test.router.kv");
    let worker = WorkerWithDpRank::new(42, 4);
    let view = membership_view(
        &serving,
        &kv_endpoint,
        [(
            worker,
            KvSourceStatus::ActiveRecoverable(source(&kv_endpoint, 100)),
        )],
    );
    let (_tx, rx) = watch::channel(view.clone());
    let (kv_indexer, indexer) = indexer();
    let transport = Arc::new(LocalIndexerTransport::new(buffer_size));
    for event in [store(1), store(2)] {
        transport
            .indexer
            .apply_event_with_buffer(event)
            .await
            .unwrap();
    }
    let target = RecordingTarget {
        indexer: Some(IndexerRecoveryTarget::new(indexer)),
        reject_event_id,
        ..Default::default()
    };
    let client = WorkerQueryClient::new_target_for_test(target.clone(), rx, transport.clone());
    client.reconcile_view(view).await;
    transport.wait_for_response().await;
    (client, transport, kv_indexer, target)
}

async fn start_local_recovery(
    buffer_size: usize,
    reject_event_id: Option<u64>,
) -> (
    Arc<WorkerQueryClient<RecordingTarget>>,
    Arc<LocalIndexerTransport>,
    KvIndexer,
    RecordingTarget,
) {
    let (client, transport, kv_indexer, target) =
        activate_local_source(buffer_size, reject_event_id).await;
    finish_local_response(&client, &transport).await;
    assert_eq!(*transport.requests.lock().await, vec![(None, None)]);
    assert_eq!(*transport.snapshots.lock().await, vec![true]);
    assert_eq!(*target.calls.lock().await, vec![TargetCall::Replace(100)]);
    target.calls.lock().await.clear();
    (client, transport, kv_indexer, target)
}

fn dependent_store(event_id: u64, parent: u64) -> RouterEvent {
    let mut event = store(event_id);
    let KvCacheEventData::Stored(data) = &mut event.event.data else {
        unreachable!();
    };
    data.parent_hash = Some(ExternalSequenceBlockHash(parent));
    event
}

async fn assert_gap_recovery(buffer_size: usize, expect_snapshot: bool) {
    let (client, transport, kv_indexer, target) = start_local_recovery(buffer_size, None).await;
    let mut remove = store(3);
    remove.event.data = KvCacheEventData::Removed(KvCacheRemoveData {
        block_hashes: vec![ExternalSequenceBlockHash(2)],
    });
    for event in [remove, dependent_store(4, 1), dependent_store(5, 4)] {
        transport
            .indexer
            .apply_event_with_buffer(event)
            .await
            .unwrap();
    }

    client
        .handle_live_batch(100, vec![dependent_store(5, 4)])
        .await;
    transport.wait_for_response().await;
    assert_eq!(
        *transport.requests.lock().await,
        vec![(None, None), (Some(3), None)]
    );
    assert_eq!(
        *transport.snapshots.lock().await,
        vec![true, expect_snapshot]
    );
    assert!(
        target.calls.lock().await.is_empty(),
        "gap must not pre-clear the rank"
    );
    let before = kv_indexer.dump_events().await.unwrap();
    assert!(contains_block(&before, 1));
    assert!(contains_block(&before, 2));
    let slot = client.slots.get(&(42, 4)).unwrap().clone();
    assert_eq!(slot.lock().await.rank.last_admitted_id(), Some(2));

    // The response covers 5. Out-of-order and duplicate arrivals must replay as 6, 7.
    client
        .handle_live_batch(
            100,
            vec![
                dependent_store(7, 6),
                dependent_store(6, 5),
                dependent_store(7, 6),
                dependent_store(5, 4),
                dependent_store(4, 1),
            ],
        )
        .await;
    finish_local_response(&client, &transport).await;
    let events = kv_indexer.dump_events().await.unwrap();
    for block in [1, 4, 5, 6, 7] {
        assert!(
            contains_block(&events, block),
            "missing dependent block {block}"
        );
    }
    assert!(
        !contains_block(&events, 2),
        "missed remove must be recovered"
    );
    let mut expected_calls = if expect_snapshot {
        vec![TargetCall::Replace(100)]
    } else {
        (3..=5).map(|id| TargetCall::Admit(100, id)).collect()
    };
    expected_calls.extend([TargetCall::Admit(100, 6), TargetCall::Admit(100, 7)]);
    assert_eq!(*target.calls.lock().await, expected_calls);
    assert_eq!(slot.lock().await.rank.last_admitted_id(), Some(7));
    assert!(!slot.lock().await.rank.recovery_inflight);
    assert_eq!(transport.requests.lock().await.len(), 2);
    client.shutdown().await;
}

#[tokio::test]
async fn retained_gap_replays_without_reset() {
    assert_gap_recovery(16, false).await;
}

#[tokio::test]
async fn expired_gap_uses_server_selected_snapshot() {
    assert_gap_recovery(2, true).await;
}

#[derive(Clone, Default)]
struct CapturedLogs(Arc<std::sync::Mutex<Vec<u8>>>);

impl std::io::Write for CapturedLogs {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Keep the callsite-interest cache valid across thread-local capture subscribers.
/// tracing-core's single-dispatcher fast path consults the logging thread's default.
/// A thread without capture can therefore cache Interest::never for a shared callsite;
/// retaining a second dispatcher disables that fast path during capture.
fn tracing_interest_guard() -> tracing::Dispatch {
    tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default())
}

#[tokio::test]
async fn event_lost_during_recovery_is_requeried() {
    // A worker buffer of 2 makes the gap response a snapshot through 5.
    let (client, transport, kv_indexer, target) = start_local_recovery(2, None).await;
    for id in 3..=5 {
        transport
            .indexer
            .apply_event_with_buffer(store(id))
            .await
            .unwrap();
    }
    client.handle_live_batch(100, vec![store(5)]).await;
    transport.wait_for_response().await;

    // While that response is in flight the worker removes block 5 (event 6) and stores
    // block 7. The remove is lost in transit; the store arrives live.
    let mut remove = store(6);
    remove.event.data = KvCacheEventData::Removed(KvCacheRemoveData {
        block_hashes: vec![ExternalSequenceBlockHash(5)],
    });
    for event in [remove, store(7)] {
        transport
            .indexer
            .apply_event_with_buffer(event)
            .await
            .unwrap();
    }
    client.handle_live_batch(100, vec![store(7)]).await;

    transport.release_response.add_permits(1);
    transport.wait_for_response().await;
    assert_eq!(
        *transport.requests.lock().await,
        vec![(None, None), (Some(3), None), (Some(6), None)]
    );
    assert_eq!(
        *target.calls.lock().await,
        vec![TargetCall::Replace(100)],
        "7 must wait behind the missing 6"
    );
    let slot = client.slots.get(&(42, 4)).unwrap().clone();
    assert_eq!(slot.lock().await.rank.last_admitted_id(), Some(5));

    finish_local_response(&client, &transport).await;
    assert_eq!(
        *target.calls.lock().await,
        vec![
            TargetCall::Replace(100),
            TargetCall::Admit(100, 6),
            TargetCall::Admit(100, 7),
        ]
    );
    let events = kv_indexer.dump_events().await.unwrap();
    assert!(
        !contains_block(&events, 5),
        "the lost remove must be recovered"
    );
    assert!(contains_block(&events, 7));
    assert_eq!(slot.lock().await.rank.last_admitted_id(), Some(7));
    client.shutdown().await;
}

#[tokio::test]
async fn second_loss_during_requery_warns_and_continues() {
    let logs = CapturedLogs::default();
    let writer = logs.clone();
    let _interest_guard = tracing_interest_guard();
    let _guard = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .without_time()
            .with_ansi(false)
            .with_max_level(tracing::Level::WARN)
            .with_writer(move || writer.clone())
            .finish(),
    );
    for (pending, expected_tail, final_cursor, skipped_end) in [
        (vec![9, 8, 9, 6], vec![8, 9], 9, 7),
        // Arrival-order eviction drops 7 and 8 beyond the re-query watermark of 6.
        ((7..=1032).collect(), (9..=1032).collect(), 1032, 8),
        // Even the highest observed event can be evicted by older duplicate arrivals.
        ([vec![2000], vec![8; 1024]].concat(), vec![8], 8, 7),
    ] {
        logs.0.lock().unwrap().clear();
        let (client, transport, kv_indexer, target) = start_local_recovery(16, None).await;
        for id in [3, 4] {
            transport
                .indexer
                .apply_event_with_buffer(store(id))
                .await
                .unwrap();
        }
        client.handle_live_batch(100, vec![store(4)]).await;
        transport.wait_for_response().await;
        // 5 is lost while the first response (through 4) is in flight: the one re-query
        // asks for it and returns 5 and 6.
        for id in [5, 6] {
            transport
                .indexer
                .apply_event_with_buffer(store(id))
                .await
                .unwrap();
        }
        client.handle_live_batch(100, vec![store(6)]).await;
        transport.release_response.add_permits(1);
        transport.wait_for_response().await;
        // Events lost while the re-query is in flight are skipped with a warning.
        client
            .handle_live_batch(100, pending.into_iter().map(store).collect())
            .await;
        finish_local_response(&client, &transport).await;

        let expected_calls: Vec<_> = (3..=6)
            .chain(expected_tail.iter().copied())
            .map(|id| TargetCall::Admit(100, id))
            .collect();
        assert_eq!(*target.calls.lock().await, expected_calls);
        let events = kv_indexer.dump_events().await.unwrap();
        for block in expected_tail {
            assert!(contains_block(&events, block));
        }
        let slot = client.slots.get(&(42, 4)).unwrap().clone();
        assert_eq!(
            slot.lock().await.rank.last_admitted_id(),
            Some(final_cursor)
        );
        assert!(!slot.lock().await.rank.recovery_inflight);
        assert_eq!(
            *transport.requests.lock().await,
            vec![(None, None), (Some(3), None), (Some(5), None)],
            "only one re-query per recovery"
        );
        let captured = String::from_utf8(logs.0.lock().unwrap().clone()).unwrap();
        assert!(
            captured.contains("KV recovery local catch-up skipped event IDs"),
            "{captured}"
        );
        assert!(captured.contains("publisher_id: 100"), "{captured}");
        assert!(captured.contains("skipped_start=7"), "{captured}");
        assert!(
            captured.contains(&format!("skipped_end={skipped_end}")),
            "{captured}"
        );
        if final_cursor == 8 {
            assert!(
                captured.contains("skipped_start=9 skipped_end=2000 skipped_count=1992"),
                "{captured}"
            );
        }
        client.shutdown().await;
    }
}

async fn wait_for_initial_completion(target: &RecordingTarget) {
    tokio::time::timeout(Duration::from_secs(5), async {
        while target.initial_completions.load(Ordering::SeqCst) == 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("initial recovery should complete");
}

#[tokio::test]
async fn initial_recovery_completes_after_requery() {
    let (client, transport, kv_indexer, target) = activate_local_source(16, None).await;
    // The initial snapshot covers 1 and 2. Event 3 stores block 3 before the router's
    // subscription takes effect, so only event 4, a store on block 3, arrives live.
    for event in [store(3), dependent_store(4, 3)] {
        transport
            .indexer
            .apply_event_with_buffer(event)
            .await
            .unwrap();
    }
    client
        .handle_live_batch(100, vec![dependent_store(4, 3)])
        .await;

    transport.release_response.add_permits(1);
    transport.wait_for_response().await;
    assert_eq!(
        *transport.requests.lock().await,
        vec![(None, None), (Some(3), None)]
    );
    assert_eq!(
        target.initial_completions.load(Ordering::SeqCst),
        0,
        "initial recovery must not complete before the missing IDs are recovered"
    );

    finish_local_response(&client, &transport).await;
    wait_for_initial_completion(&target).await;
    assert_eq!(
        *target.calls.lock().await,
        vec![
            TargetCall::Replace(100),
            TargetCall::Admit(100, 3),
            TargetCall::Admit(100, 4),
        ]
    );

    // A later store on the recovered block is indexed.
    client
        .handle_live_batch(100, vec![dependent_store(5, 3)])
        .await;
    let events = kv_indexer.dump_events().await.unwrap();
    for block in [3, 4, 5] {
        assert!(contains_block(&events, block), "missing block {block}");
    }
    assert_eq!(target.initial_completions.load(Ordering::SeqCst), 1);
    client.shutdown().await;
}

#[tokio::test]
async fn failed_requery_completes_recovery_without_fencing() {
    let logs = CapturedLogs::default();
    let writer = logs.clone();
    let _interest_guard = tracing_interest_guard();
    let _guard = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .without_time()
            .with_ansi(false)
            .with_max_level(tracing::Level::WARN)
            .with_writer(move || writer.clone())
            .finish(),
    );
    let failures: [fn() -> Result<WorkerKvQueryResponse>; 2] = [
        || Err(anyhow::anyhow!("injected re-query failure")),
        || {
            Ok(WorkerKvQueryResponse::TreeDumpFailed {
                last_event_id: 4,
                message: "injected snapshot failure".to_string(),
            })
        },
    ];
    for failure in failures {
        logs.0.lock().unwrap().clear();
        let (client, transport, kv_indexer, target) = activate_local_source(16, None).await;
        // Event 3 is lost while the initial query is in flight, and the re-query for it
        // fails.
        for id in [3, 4] {
            transport
                .indexer
                .apply_event_with_buffer(store(id))
                .await
                .unwrap();
        }
        client.handle_live_batch(100, vec![store(4)]).await;
        *transport.next_answer.lock().await = Some(failure());
        transport.release_response.add_permits(1);
        wait_for_initial_completion(&target).await;

        assert_eq!(
            *transport.requests.lock().await,
            vec![(None, None), (Some(3), None)],
            "the re-query gets one attempt"
        );
        assert_eq!(
            *target.calls.lock().await,
            vec![TargetCall::Replace(100), TargetCall::Admit(100, 4)]
        );
        let slot = client.slots.get(&(42, 4)).unwrap().clone();
        {
            let slot = slot.lock().await;
            assert!(slot.pending_reset.is_none());
            assert!(!slot.rank.recovery_inflight);
            assert_eq!(slot.rank.last_admitted_id(), Some(4));
        }
        let captured = String::from_utf8(logs.0.lock().unwrap().clone()).unwrap();
        assert!(
            captured.contains("skipped_start=3 skipped_end=3 skipped_count=1"),
            "{captured}"
        );

        // The rank is not fenced: the next live event is admitted.
        client.handle_live_batch(100, vec![store(5)]).await;
        assert_eq!(
            target.calls.lock().await.last(),
            Some(&TargetCall::Admit(100, 5))
        );
        let events = kv_indexer.dump_events().await.unwrap();
        assert!(contains_block(&events, 4));
        assert!(contains_block(&events, 5));
        client.shutdown().await;
    }
}

#[tokio::test]
async fn buffered_recovery_admission_failure_preserves_cursor_and_fences_rank() {
    let (client, transport, kv_indexer, target) = start_local_recovery(16, Some(6)).await;
    for id in [3, 4] {
        transport
            .indexer
            .apply_event_with_buffer(store(id))
            .await
            .unwrap();
    }
    client.handle_live_batch(100, vec![store(4)]).await;
    transport.wait_for_response().await;
    client
        .handle_live_batch(100, vec![store(6), store(5)])
        .await;
    finish_local_response(&client, &transport).await;

    assert_eq!(
        *target.calls.lock().await,
        (3..=6)
            .map(|id| TargetCall::Admit(100, id))
            .collect::<Vec<_>>()
    );
    let events = kv_indexer.dump_events().await.unwrap();
    assert!(
        contains_block(&events, 5),
        "earlier admissions may have succeeded"
    );
    assert!(!contains_block(&events, 6));
    let slot = client.slots.get(&(42, 4)).unwrap().clone();
    assert_eq!(slot.lock().await.rank.last_admitted_id(), Some(2));
    assert!(slot.lock().await.pending_reset.is_some());
    assert!(!slot.lock().await.rank.recovery_inflight);
    assert_eq!(transport.requests.lock().await.len(), 2);
    client.shutdown().await;
}

#[tokio::test]
async fn ahead_tree_dump_and_duplicate_tail_replay_converge() {
    let serving = EndpointId::from("test.router.generate");
    let kv_endpoint = EndpointId::from("test.router.kv");
    let worker = WorkerWithDpRank::new(42, 4);
    let view = membership_view(
        &serving,
        &kv_endpoint,
        [(
            worker,
            KvSourceStatus::ActiveRecoverable(source(&kv_endpoint, 100)),
        )],
    );
    let (_tx, rx) = watch::channel(view.clone());
    let (kv_indexer, indexer) = indexer();
    let transport = Arc::new(MockTransport::default());
    *transport.release.lock().await = Some(Arc::new(Notify::new()));
    let client = WorkerQueryClient::new_for_test(indexer, rx, transport);
    client.reconcile_view(view).await;
    let binding = client.publisher_bindings.get(&100).unwrap().binding.clone();

    // The source captured watermark 1, but its independently advancing index dump already
    // contains event 2. The complete tail after 1 therefore replays event 2 before event 3.
    client
        .handle_live_batch(100, vec![store(2), store(3)])
        .await;
    client
        .clone()
        .finish_recovery(
            (worker.worker_id, worker.dp_rank),
            binding,
            CancellationToken::new(),
            RecoveryRound::First,
            Ok(WorkerKvQueryResponse::TreeDump {
                events: vec![store(1), store(2)],
                last_event_id: 1,
                reset_scope: ResetScope::All,
            }),
        )
        .await;

    let events = kv_indexer.dump_events().await.unwrap();
    for block in 1..=3 {
        assert!(contains_block(&events, block));
    }
    let duplicate_count = events
        .iter()
        .filter_map(|event| match &event.event.data {
            KvCacheEventData::Stored(data) => Some(&data.blocks),
            _ => None,
        })
        .flatten()
        .filter(|block| block.block_hash == ExternalSequenceBlockHash(2))
        .count();
    assert_eq!(duplicate_count, 1);

    let slot = client
        .slots
        .get(&(worker.worker_id, worker.dp_rank))
        .unwrap()
        .clone();
    let slot = slot.lock().await;
    assert_eq!(slot.rank.last_admitted_id(), Some(3));
    assert!(!slot.rank.recovery_inflight);
    drop(slot);
    client.shutdown().await;
}

#[tokio::test]
async fn foreign_event_rejects_the_entire_envelope_before_index_mutation() {
    let serving = EndpointId::from("test.router.generate");
    let kv_endpoint = EndpointId::from("test.router.kv");
    let worker = WorkerWithDpRank::new(42, 4);
    let source = source_for(&kv_endpoint, worker, 100, None);
    let view = membership_view(
        &serving,
        &kv_endpoint,
        [(worker, KvSourceStatus::ActiveLiveOnly(source))],
    );
    let (_tx, rx) = watch::channel(view.clone());
    let (kv_indexer, indexer) = indexer();
    let client = WorkerQueryClient::new_for_test(indexer, rx, Arc::new(MockTransport::default()));
    client.reconcile_view(view).await;

    let foreign = store_for(WorkerWithDpRank::new(99, 4), 2);
    client
        .handle_live_batch(100, vec![store_for(worker, 1), foreign])
        .await;
    kv_indexer.flush().await;

    assert!(kv_indexer.dump_events().await.unwrap().is_empty());
}

#[tokio::test]
async fn live_clear_only_removes_the_emitting_rank() {
    let serving = EndpointId::from("test.router.generate");
    let kv_endpoint = EndpointId::from("test.router.kv");
    let (kv_indexer, indexer) = indexer();
    let rank_4 = WorkerWithDpRank::new(42, 4);
    let rank_5 = WorkerWithDpRank::new(42, 5);
    let source_4 = source_for(&kv_endpoint, rank_4, 100, None);
    let source_5 = source_for(&kv_endpoint, rank_5, 205, None);
    let view = membership_view(
        &serving,
        &kv_endpoint,
        [
            (rank_4, KvSourceStatus::ActiveLiveOnly(source_4)),
            (rank_5, KvSourceStatus::ActiveLiveOnly(source_5)),
        ],
    );
    let (_tx, rx) = watch::channel(view.clone());
    let client = WorkerQueryClient::new_for_test(indexer, rx, Arc::new(MockTransport::default()));
    client.reconcile_view(view).await;

    client
        .handle_live_batch(100, vec![store_for(rank_4, 1)])
        .await;
    client
        .handle_live_batch(205, vec![store_for(rank_5, 1)])
        .await;
    kv_indexer.flush().await;
    assert_eq!(kv_indexer.dump_events().await.unwrap().len(), 2);

    client
        .handle_live_batch(100, vec![clear_for(rank_4, 2)])
        .await;
    kv_indexer.flush().await;
    let events = kv_indexer.dump_events().await.unwrap();
    assert!(!contains_rank_block(&events, rank_4, 1));
    assert!(contains_rank_block(&events, rank_5, 1));
}

#[tokio::test]
async fn recovered_clear_only_removes_the_recovered_rank() {
    let serving = EndpointId::from("test.router.generate");
    let kv_endpoint = EndpointId::from("test.router.kv");
    let (kv_indexer, indexer) = indexer();
    let rank_4 = WorkerWithDpRank::new(42, 4);
    let rank_5 = WorkerWithDpRank::new(42, 5);
    let view = membership_view(
        &serving,
        &kv_endpoint,
        [
            (
                rank_4,
                KvSourceStatus::ActiveLiveOnly(source_for(&kv_endpoint, rank_4, 100, None)),
            ),
            (
                rank_5,
                KvSourceStatus::ActiveLiveOnly(source_for(&kv_endpoint, rank_5, 205, None)),
            ),
        ],
    );
    let (_tx, rx) = watch::channel(view.clone());
    let client = WorkerQueryClient::new_for_test(indexer, rx, Arc::new(MockTransport::default()));
    client.reconcile_view(view).await;
    client
        .handle_live_batch(100, vec![store_for(rank_4, 1)])
        .await;
    client
        .handle_live_batch(205, vec![store_for(rank_5, 1)])
        .await;

    let binding = client.publisher_bindings.get(&100).unwrap().binding.clone();
    client
        .clone()
        .finish_recovery(
            (rank_4.worker_id, rank_4.dp_rank),
            binding,
            CancellationToken::new(),
            RecoveryRound::First,
            Ok(WorkerKvQueryResponse::Events {
                events: vec![clear_for(rank_4, 2)],
                last_event_id: 2,
            }),
        )
        .await;

    kv_indexer.flush().await;
    let events = kv_indexer.dump_events().await.unwrap();
    assert!(!contains_rank_block(&events, rank_4, 1));
    assert!(contains_rank_block(&events, rank_5, 1));
}

struct ControlledRecoveryTransport {
    worker: WorkerWithDpRank,
    calls: AtomicUsize,
    delayed_release: Notify,
    delayed_finished: Notify,
}

struct NotifyOnDrop<'a>(&'a Notify);

impl Drop for NotifyOnDrop<'_> {
    fn drop(&mut self) {
        self.0.notify_one();
    }
}

#[async_trait]
impl WorkerQueryTransport for ControlledRecoveryTransport {
    async fn query_worker(
        &self,
        worker_id: WorkerId,
        dp_rank: DpRank,
        _target: Instance,
        _start_event_id: Option<u64>,
        _end_event_id: Option<u64>,
    ) -> Result<WorkerKvQueryResponse> {
        assert_eq!(worker_id, self.worker.worker_id);
        assert_eq!(dp_rank, self.worker.dp_rank);
        if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
            Ok(WorkerKvQueryResponse::TreeDump {
                events: Vec::new(),
                last_event_id: 0,
                reset_scope: ResetScope::All,
            })
        } else {
            let _finished = NotifyOnDrop(&self.delayed_finished);
            self.delayed_release.notified().await;
            Ok(WorkerKvQueryResponse::Events {
                events: vec![store_for(self.worker, 2)],
                last_event_id: 2,
            })
        }
    }
}

fn store_for(worker: WorkerWithDpRank, event_id: u64) -> RouterEvent {
    let mut event = store(event_id);
    event.worker_id = worker.worker_id;
    event.event.dp_rank = worker.dp_rank;
    event
}

fn store_block_for(worker: WorkerWithDpRank, event_id: u64, block_hash: u64) -> RouterEvent {
    let mut event = store_for(worker, event_id);
    let KvCacheEventData::Stored(data) = &mut event.event.data else {
        unreachable!("store_for always returns a stored event");
    };
    data.blocks[0].block_hash = ExternalSequenceBlockHash(block_hash);
    data.blocks[0].tokens_hash = LocalBlockHash(block_hash);
    event
}

fn contains_block(events: &[RouterEvent], block: u64) -> bool {
    events.iter().any(|event| match &event.event.data {
        KvCacheEventData::Stored(data) => data
            .blocks
            .iter()
            .any(|stored| stored.block_hash == ExternalSequenceBlockHash(block)),
        _ => false,
    })
}

fn contains_rank_block(events: &[RouterEvent], worker: WorkerWithDpRank, block: u64) -> bool {
    events.iter().any(|event| {
        event.worker_id == worker.worker_id
            && event.event.dp_rank == worker.dp_rank
            && match &event.event.data {
                KvCacheEventData::Stored(data) => data
                    .blocks
                    .iter()
                    .any(|stored| stored.block_hash == ExternalSequenceBlockHash(block)),
                _ => false,
            }
    })
}

struct RegisteredTestSource {
    worker: WorkerWithDpRank,
    publisher: EventPublisher,
    instance: DiscoveryInstance,
}

struct TestSourcePublisher {
    worker: WorkerWithDpRank,
    publisher: EventPublisher,
}

async fn create_test_source_publisher(
    drt: &DistributedRuntime,
    kv_endpoint: &EndpointId,
    worker: WorkerWithDpRank,
) -> TestSourcePublisher {
    let publisher = EventPublisher::for_endpoint_id_with_transport(
        drt,
        kv_endpoint,
        KV_EVENT_TOPIC,
        EventTransportKind::Zmq,
    )
    .await
    .unwrap();
    TestSourcePublisher { worker, publisher }
}

async fn advertise_test_source(
    discovery: &dyn Discovery,
    kv_endpoint: &EndpointId,
    source_publisher: TestSourcePublisher,
    recovery_target: Option<Instance>,
) -> RegisteredTestSource {
    let TestSourcePublisher { worker, publisher } = source_publisher;
    let source = source_for(
        kv_endpoint,
        worker,
        publisher.publisher_id(),
        recovery_target,
    );
    let instance = discovery
        .register(DiscoverySpec::EventSource {
            scope: EventScope::Endpoint {
                endpoint: kv_endpoint.clone(),
            },
            topic: KV_EVENT_TOPIC.to_string(),
            publisher_id: source.publisher_id,
            metadata: serde_json::to_value(&source).unwrap(),
        })
        .await
        .unwrap();
    RegisteredTestSource {
        worker,
        publisher,
        instance,
    }
}

async fn register_test_source(
    source_drt: &DistributedRuntime,
    discovery: &dyn Discovery,
    kv_endpoint: &EndpointId,
    worker: WorkerWithDpRank,
    recovery_target: Option<Instance>,
) -> RegisteredTestSource {
    let publisher = create_test_source_publisher(source_drt, kv_endpoint, worker).await;
    advertise_test_source(discovery, kv_endpoint, publisher, recovery_target).await
}

async fn publish_rank_blocks(sources: &[RegisteredTestSource], event_id: u64, block_base: u64) {
    for source in sources {
        source
            .publisher
            .publish(&vec![store_block_for(
                source.worker,
                event_id,
                block_base + u64::from(source.worker.dp_rank),
            )])
            .await
            .unwrap();
    }
}

async fn publish_rank_clears(sources: &[RegisteredTestSource], event_id: u64) {
    for source in sources {
        source
            .publisher
            .publish(&vec![clear_for(source.worker, event_id)])
            .await
            .unwrap();
    }
}

async fn wait_for_index_state(
    kv_indexer: &KvIndexer,
    predicate: impl Fn(&[RouterEvent]) -> bool,
    failure: &'static str,
) -> Vec<RouterEvent> {
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            kv_indexer.flush().await;
            let events = kv_indexer.dump_events().await.unwrap();
            if predicate(&events) {
                return events;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect(failure)
}

fn membership_view(
    serving_endpoint: &EndpointId,
    kv_state_endpoint: &EndpointId,
    sources: impl IntoIterator<Item = (WorkerWithDpRank, KvSourceStatus)>,
) -> KvSourceMembershipView {
    let mut statuses = HashMap::new();
    for (worker, status) in sources {
        statuses.insert(worker, status);
    }
    KvSourceMembershipView {
        serving_endpoint: serving_endpoint.clone(),
        endpoint_resolution: KvStateEndpointResolution::Resolved(kv_state_endpoint.clone()),
        sources: statuses,
        kv_event_publishing_enabled: HashMap::new(),
        kv_event_source_mode: HashMap::new(),
        recovery_expected: HashMap::new(),
    }
}

#[tokio::test]
async fn direct_zmq_multi_node_replacement_isolated_by_global_rank() {
    tokio::time::timeout(Duration::from_secs(30), async {
        let store = tempfile::tempdir().unwrap();
        let frontend_drt = shared_drt(store.path()).await;
        let leader_drt = shared_drt(store.path()).await;
        let node_0_drt = shared_drt(store.path()).await;
        let old_node_1_drt = shared_drt(store.path()).await;
        let namespace = "test-direct-zmq-multi-node";
        let frontend = shared_component(&frontend_drt, namespace);
        let serving = frontend.endpoint("generate");
        let serving_id = serving.id();
        let kv_endpoint = EndpointId {
            namespace: namespace.to_string(),
            component: "router".to_string(),
            name: "kv-state".to_string(),
        };
        let logical_worker_id = leader_drt.connection_id();
        let source_discovery: Arc<dyn Discovery> = Arc::new(MockDiscovery::new(
            Some(frontend_drt.connection_id()),
            SharedMockRegistry::new(),
        ));
        assert_eq!(
            HashSet::from([
                frontend_drt.connection_id(),
                logical_worker_id,
                node_0_drt.connection_id(),
                old_node_1_drt.connection_id(),
            ])
            .len(),
            4
        );

        let discovery = leader_drt.discovery();
        let serving_instance = discovery
            .register(DiscoverySpec::Endpoint {
                namespace: serving_id.namespace.clone(),
                component: serving_id.component.clone(),
                endpoint: serving_id.name.clone(),
                transport: TransportType::Tcp("tcp://127.0.0.1:1".to_string()),
                device_type: None,
                request_plane_codec: None,
            })
            .await
            .unwrap();
        let mut card = ModelDeploymentCard::with_name_only("test-model");
        card.runtime_config = ModelRuntimeConfig {
            data_parallel_start_rank: 0,
            data_parallel_size: 8,
            enable_local_indexer: true,
            kv_state_endpoint: Some(kv_endpoint.clone()),
            ..Default::default()
        };
        let model_instance = discovery
            .register(
                DiscoverySpec::from_model(
                    serving_id.namespace.clone(),
                    serving_id.component.clone(),
                    serving_id.name.clone(),
                    &card,
                )
                .unwrap(),
            )
            .await
            .unwrap();
        let mut configs = runtime_config_watch(&serving, CancellationToken::new())
            .await
            .unwrap();
        configs
            .wait_for(|configs| configs.contains_key(&logical_worker_id))
            .await
            .unwrap();

        let delayed_rank = WorkerWithDpRank::new(logical_worker_id, 4);
        let recovery_transport = Arc::new(ControlledRecoveryTransport {
            worker: delayed_rank,
            calls: AtomicUsize::new(0),
            delayed_release: Notify::new(),
            delayed_finished: Notify::new(),
        });
        // Recovery behavior is injected below. This instance only marks rank 4 recoverable;
        // the direct-ZMQ lifecycle under test does not depend on the request-plane transport.
        let recovery_target = Instance {
            namespace: namespace.to_string(),
            component: "router".to_string(),
            endpoint: "controlled-kv-recovery".to_string(),
            instance_id: old_node_1_drt.connection_id(),
            transport: TransportType::Nats(String::new()),
            device_type: None,
            request_plane_codec: None,
        };

        let mut node_0_sources = Vec::new();
        for dp_rank in 0..4 {
            node_0_sources.push(
                register_test_source(
                    &node_0_drt,
                    source_discovery.as_ref(),
                    &kv_endpoint,
                    WorkerWithDpRank::new(logical_worker_id, dp_rank),
                    None,
                )
                .await,
            );
        }
        let mut old_node_1_sources = Vec::new();
        for dp_rank in 4..8 {
            let worker = WorkerWithDpRank::new(logical_worker_id, dp_rank);
            let recovery_target = (worker == delayed_rank).then(|| recovery_target.clone());
            old_node_1_sources.push(
                register_test_source(
                    &old_node_1_drt,
                    source_discovery.as_ref(),
                    &kv_endpoint,
                    worker,
                    recovery_target,
                )
                .await,
            );
        }

        let replacement_node_1_drt = shared_drt(store.path()).await;
        let _replacement_node_1 = shared_component(&replacement_node_1_drt, namespace);
        assert!(
            ![
                frontend_drt.connection_id(),
                logical_worker_id,
                node_0_drt.connection_id(),
                old_node_1_drt.connection_id(),
            ]
            .contains(&replacement_node_1_drt.connection_id())
        );
        let mut pending_replacement_sources = Vec::new();
        for dp_rank in 4..8 {
            pending_replacement_sources.push(
                create_test_source_publisher(
                    &replacement_node_1_drt,
                    &kv_endpoint,
                    WorkerWithDpRank::new(logical_worker_id, dp_rank),
                )
                .await,
            );
        }

        let (kv_indexer, indexer) = indexer();
        let cancel = CancellationToken::new();
        let membership_coordinator = KvSourceMembershipCoordinator::start(
            serving_id.clone(),
            configs.clone(),
            source_discovery.clone(),
        );
        let membership_watch = membership_coordinator.subscribe();
        let mut membership_observer = membership_watch.clone();
        let client = WorkerQueryClient::new_for_test(
            indexer,
            watch::Receiver::clone(&membership_watch),
            recovery_transport.clone(),
        );
        let (startup_tx, startup_rx) = oneshot::channel();
        let supervisor = tokio::spawn(super::super::direct_zmq::run_direct_zmq_supervisor(
            frontend.clone(),
            serving_id.clone(),
            client,
            membership_watch,
            "test-model".to_string(),
            "decode",
            super::super::subscriber::MismatchMetricScope::Router(
                crate::indexer::KvEventSourceRequirement::Unknown,
            ),
            cancel.child_token(),
            Some(startup_tx),
        ));
        let _cancel_on_unwind = cancel.clone().drop_guard();
        startup_rx
            .await
            .expect("direct-ZMQ supervisor exited before reporting readiness")
            .expect("direct-ZMQ supervisor failed during startup");

        tokio::time::timeout(
            Duration::from_secs(5),
            membership_observer.wait_for(|view| {
                (0..8).all(|dp_rank| {
                    view.sources
                        .get(&WorkerWithDpRank::new(logical_worker_id, dp_rank))
                        .is_some_and(|status| status.active_source().is_some())
                })
            }),
        )
        .await
        .expect("all eight logical ranks did not become active")
        .unwrap();

        let initial_events = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                publish_rank_blocks(&node_0_sources, 1, 100).await;
                publish_rank_blocks(&old_node_1_sources, 1, 100).await;
                kv_indexer.flush().await;
                let events = kv_indexer.dump_events().await.unwrap();
                if (0..8).all(|dp_rank| {
                    contains_rank_block(
                        &events,
                        WorkerWithDpRank::new(logical_worker_id, dp_rank),
                        100 + u64::from(dp_rank),
                    )
                }) {
                    break events;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("distinct state for all eight global ranks was not indexed");
        assert_eq!(
            initial_events
                .iter()
                .map(|event| WorkerWithDpRank::new(event.worker_id, event.event.dp_rank))
                .collect::<HashSet<_>>(),
            (0..8)
                .map(|dp_rank| WorkerWithDpRank::new(logical_worker_id, dp_rank))
                .collect()
        );

        publish_rank_clears(&old_node_1_sources, 2).await;
        wait_for_index_state(
            &kv_indexer,
            |events| {
                (0..4).all(|dp_rank| {
                    contains_rank_block(
                        events,
                        WorkerWithDpRank::new(logical_worker_id, dp_rank),
                        100 + u64::from(dp_rank),
                    )
                }) && events.iter().all(|event| event.event.dp_rank < 4)
            },
            "clearing node-1 ranks disturbed the surviving node-0 rank slice",
        )
        .await;
        publish_rank_blocks(&old_node_1_sources, 3, 150).await;
        wait_for_index_state(
            &kv_indexer,
            |events| {
                (4..8).all(|dp_rank| {
                    contains_rank_block(
                        events,
                        WorkerWithDpRank::new(logical_worker_id, dp_rank),
                        150 + u64::from(dp_rank),
                    )
                })
            },
            "node-1 ranks did not resume after their rank-local clears",
        )
        .await;

        let old_rank_4 = old_node_1_sources
            .iter()
            .find(|source| source.worker == delayed_rank)
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                old_rank_4
                    .publisher
                    .publish(&vec![store_block_for(delayed_rank, 5, 903)])
                    .await
                    .unwrap();
                if recovery_transport.calls.load(Ordering::SeqCst) >= 2 {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("old node-1 recovery did not become in flight");

        let mut replacement_node_1_sources = Vec::new();
        for source_publisher in pending_replacement_sources {
            let dp_rank = source_publisher.worker.dp_rank;
            replacement_node_1_sources.push(
                advertise_test_source(
                    source_discovery.as_ref(),
                    &kv_endpoint,
                    source_publisher,
                    None,
                )
                .await,
            );
            tokio::time::timeout(
                Duration::from_secs(5),
                membership_observer.wait_for(|view| {
                    matches!(
                        view.sources
                            .get(&WorkerWithDpRank::new(logical_worker_id, dp_rank)),
                        Some(KvSourceStatus::Ambiguous(_))
                    )
                }),
            )
            .await
            .unwrap_or_else(|_| panic!("rank {dp_rank} did not observe source overlap"))
            .unwrap();
        }
        assert!(old_node_1_sources.iter().all(|old| {
            replacement_node_1_sources
                .iter()
                .all(|new| old.publisher.publisher_id() != new.publisher.publisher_id())
        }));

        let ambiguity = tokio::time::timeout(Duration::from_secs(5), async {
            membership_observer
                .wait_for(|view| {
                    (0..4).all(|dp_rank| {
                        view.sources
                            .get(&WorkerWithDpRank::new(logical_worker_id, dp_rank))
                            .is_some_and(|status| status.active_source().is_some())
                    }) && (4..8).all(|dp_rank| {
                        matches!(
                            view.sources
                                .get(&WorkerWithDpRank::new(logical_worker_id, dp_rank)),
                            Some(KvSourceStatus::Ambiguous(_))
                        )
                    })
                })
                .await
                .map(|view| view.clone())
        })
        .await;
        match ambiguity {
            Ok(result) => {
                result.unwrap();
            }
            Err(_) => panic!(
                "node-1 publisher overlap did not become rank-local ambiguity: {:?}",
                membership_observer.borrow()
            ),
        }
        let ambiguous_events = wait_for_index_state(
            &kv_indexer,
            |events| {
                (0..4).all(|dp_rank| {
                    contains_rank_block(
                        events,
                        WorkerWithDpRank::new(logical_worker_id, dp_rank),
                        100 + u64::from(dp_rank),
                    )
                }) && events.iter().all(|event| event.event.dp_rank < 4)
            },
            "only the overlapping node-1 rank slice should fail KV closed",
        )
        .await;
        assert_eq!(
            ambiguous_events
                .iter()
                .map(|event| event.event.dp_rank)
                .collect::<HashSet<_>>(),
            HashSet::from([0, 1, 2, 3])
        );
        assert!(configs.borrow().contains_key(&logical_worker_id));

        for source in &old_node_1_sources {
            source_discovery
                .unregister(source.instance.clone())
                .await
                .unwrap();
        }
        tokio::time::timeout(
            Duration::from_secs(5),
            membership_observer.wait_for(|view| {
                (0..8).all(|dp_rank| {
                    view.sources
                        .get(&WorkerWithDpRank::new(logical_worker_id, dp_rank))
                        .is_some_and(|status| status.active_source().is_some())
                })
            }),
        )
        .await
        .expect("replacement node-1 rank slice did not become selectable")
        .unwrap();

        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                publish_rank_blocks(&replacement_node_1_sources, 1, 200).await;
                kv_indexer.flush().await;
                let events = kv_indexer.dump_events().await.unwrap();
                if (4..8).all(|dp_rank| {
                    contains_rank_block(
                        &events,
                        WorkerWithDpRank::new(logical_worker_id, dp_rank),
                        200 + u64::from(dp_rank),
                    )
                }) {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("replacement node-1 state was not activated after the cold reset");

        recovery_transport.delayed_release.notify_waiters();
        tokio::time::timeout(
            Duration::from_secs(5),
            recovery_transport.delayed_finished.notified(),
        )
        .await
        .expect("old node-1 recovery did not finish or cancel after release");
        publish_rank_blocks(&old_node_1_sources, 4, 400).await;
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                publish_rank_blocks(&replacement_node_1_sources, 2, 300).await;
                kv_indexer.flush().await;
                let events = kv_indexer.dump_events().await.unwrap();
                if (4..8).all(|dp_rank| {
                    contains_rank_block(
                        &events,
                        WorkerWithDpRank::new(logical_worker_id, dp_rank),
                        300 + u64::from(dp_rank),
                    )
                }) {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("replacement node-1 publishers stopped applying live state");
        let final_events = kv_indexer.dump_events().await.unwrap();
        for dp_rank in 0..4 {
            assert!(contains_rank_block(
                &final_events,
                WorkerWithDpRank::new(logical_worker_id, dp_rank),
                100 + u64::from(dp_rank),
            ));
        }
        for dp_rank in 4..8 {
            let worker = WorkerWithDpRank::new(logical_worker_id, dp_rank);
            assert!(contains_rank_block(
                &final_events,
                worker,
                200 + u64::from(dp_rank),
            ));
            assert!(contains_rank_block(
                &final_events,
                worker,
                300 + u64::from(dp_rank),
            ));
            assert!(!contains_rank_block(
                &final_events,
                worker,
                100 + u64::from(dp_rank),
            ));
            assert!(!contains_rank_block(
                &final_events,
                worker,
                400 + u64::from(dp_rank),
            ));
        }
        assert!(!contains_rank_block(&final_events, delayed_rank, 2));
        assert!(configs.borrow().contains_key(&logical_worker_id));

        let status_metrics = RouterWorkerStatusMetrics::from_component(&frontend);
        let mismatch_labels = [
            "test-model",
            "decode",
            serving_id.namespace.as_str(),
            serving_id.component.as_str(),
            serving_id.name.as_str(),
        ];
        status_metrics
            .kv_event_source_mismatch_workers
            .with_label_values(&mismatch_labels)
            .set(4);
        cancel.cancel();
        supervisor.await.unwrap();
        assert_eq!(
            status_metrics
                .kv_event_source_mismatch_workers
                .with_label_values(&mismatch_labels)
                .get(),
            0
        );
        for source in &replacement_node_1_sources {
            source_discovery
                .unregister(source.instance.clone())
                .await
                .unwrap();
        }
        for source in &node_0_sources {
            source_discovery
                .unregister(source.instance.clone())
                .await
                .unwrap();
        }
        discovery.unregister(model_instance).await.unwrap();
        discovery.unregister(serving_instance).await.unwrap();
    })
    .await
    .expect("direct ZMQ multi-node KV source lifecycle test timed out");
}
