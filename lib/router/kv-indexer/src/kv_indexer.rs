// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(feature = "bench")]
use std::time::Instant;

use std::time::Duration;
use std::{collections::BTreeMap, sync::Arc};

use async_trait::async_trait;
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

use super::approximate_lru::{ApproximateLruCommandSink, ApproximateLruLane};
use super::types::RoutingDecisionRequest;
use super::{
    ApproximateLruClient, ApproximateLruIncarnation, ApproximateLruLease, ApproximateLruStats,
    ApproximateLruTask, ApproximateRetentionConfig, ContainsWorkerBlockRequest, DumpRequest,
    EventKind, FlushRequest, GetWorkersRequest, KvIndexerInterface, KvIndexerMetrics,
    KvRouterError, MatchDetails, MatchDetailsRequest, MatchObserver, MatchRequest,
    PreBoundEventCounters, RadixTree, ResidentBlockCountsHandle, panic_payload_message,
};
use crate::prelude::*;
use crate::pruning::{BlockEntry, PruneConfig, WorkerPruneManager};
use dynamo_router_protocol::attempt::AttemptId;
use dynamo_tokens::SequenceHash;

enum MatchDetailsTask {
    Request(MatchDetailsRequest),
    Observed(Box<dyn FnOnce(&RadixTree) + Send>),
}

fn apply_event_with_counters(
    trie: &mut RadixTree,
    event: RouterEvent,
    counters: &PreBoundEventCounters,
) -> bool {
    let kind = EventKind::of(&event.event.data);
    let event_id = event.event.event_id;
    let worker_id = event.worker_id;
    let result = trie.apply_event_with_counters(event, Some(counters));
    let result_is_ok = result.is_ok();
    if tracing::enabled!(tracing::Level::TRACE) {
        let tree_size = trie.current_size();
        tracing::trace!(
            "Applied KV event to global radix tree: event_type={kind}, event_id={event_id}, worker_id={worker_id}, success={result_is_ok}, global_radix_tree_size={tree_size}"
        );
    }
    counters.inc(kind, result);
    result_is_ok
}

fn apply_routing_decision_with_prune_tracking(
    trie: &mut RadixTree,
    routing_req: RoutingDecisionRequest,
    prune_manager: &Option<WorkerPruneManager>,
    event_id_counter: &mut u64,
) {
    let Some(pm) = prune_manager.as_ref() else {
        return;
    };

    let Ok(block_entries) = apply_routing_decision(
        trie,
        routing_req.worker,
        &routing_req.local_hashes,
        &routing_req.sequence_hashes,
        event_id_counter,
    ) else {
        return;
    };

    // NOTE: For the TTL approximate indexer, reinserting the same block in another routing
    // decision makes PruneManager reset its expiry to now + TTL. This is TTL since the latest
    // predicted insertion, not since first sighting. Output progress, request-liveness leases,
    // and active request references do not refresh it; this lifecycle is also independent from
    // approximate-LRU ref/deref tracking.
    pm.insert_block_entries(block_entries);
}

/// Stores a routing decision's blocks on `worker` in `trie`, as the TTL approximate index
/// predicts them, and returns the entries whose expiry timers the caller starts.
/// `local_hashes` and `sequence_hashes` are parallel, one entry per block. The event id
/// advances even when the store fails, and then no entries are returned.
pub fn apply_routing_decision(
    trie: &mut RadixTree,
    worker: WorkerWithDpRank,
    local_hashes: &[LocalBlockHash],
    sequence_hashes: &[SequenceHash],
    event_id_counter: &mut u64,
) -> Result<Vec<BlockEntry>, KvCacheEventError> {
    *event_id_counter += 1;

    let hashes = local_hashes.iter().zip(sequence_hashes.iter());
    let stored_event = KvCacheEventData::Stored(KvCacheStoreData {
        parent_hash: None,
        start_position: None,
        blocks: hashes
            .map(|(local_hash, sequence_hash)| KvCacheStoredBlockData {
                tokens_hash: *local_hash,
                block_hash: ExternalSequenceBlockHash(*sequence_hash),
                mm_extra_info: None,
            })
            .collect(),
    });

    let event = RouterEvent::new(
        worker.worker_id,
        KvCacheEvent {
            event_id: *event_id_counter,
            data: stored_event,
            dp_rank: worker.dp_rank,
        },
    );
    trie.apply_event(event)?;

    Ok(sequence_hashes
        .iter()
        .enumerate()
        .map(|(idx, h)| BlockEntry {
            key: ExternalSequenceBlockHash(*h),
            worker,
            seq_position: idx,
        })
        .collect())
}

/// Removes expired approximate-index entries from `trie`: one remove event per worker rank,
/// in prefix order.
pub fn apply_prune_removes(
    trie: &mut RadixTree,
    entries: Vec<BlockEntry>,
    event_id_counter: &mut u64,
) {
    apply_prune_removes_with_manager(trie, entries, None, event_id_counter);
}

fn apply_prune_removes_with_manager(
    trie: &mut RadixTree,
    entries: Vec<BlockEntry>,
    prune_manager: Option<&WorkerPruneManager>,
    event_id_counter: &mut u64,
) {
    let mut entries_by_worker = BTreeMap::<WorkerWithDpRank, Vec<BlockEntry>>::new();
    for entry in entries {
        entries_by_worker
            .entry(entry.worker)
            .or_default()
            .push(entry);
    }

    for (worker, entries) in entries_by_worker {
        let mut entries = match prune_manager {
            Some(manager) => manager.take_pending_expirations(worker, entries),
            None => entries,
        };
        if entries.is_empty() {
            continue;
        }
        entries.sort_unstable_by_key(|entry| entry.seq_position);
        *event_id_counter += 1;
        let event = RouterEvent::new(
            worker.worker_id,
            KvCacheEvent {
                event_id: *event_id_counter,
                data: KvCacheEventData::Removed(KvCacheRemoveData {
                    block_hashes: entries.into_iter().map(|entry| entry.key).collect(),
                }),
                dp_rank: worker.dp_rank,
            },
        );
        let _ = trie.apply_event(event);
    }
}

/// Applies the routing decisions queued so far, and no more than were queued on entry, so
/// producers that keep sending cannot hold the actor here.
fn apply_queued_routing_decisions(
    trie: &mut RadixTree,
    routing_rx: &mut mpsc::Receiver<RoutingDecisionRequest>,
    prune_manager: &Option<WorkerPruneManager>,
    event_id_counter: &mut u64,
) {
    // Without a prune manager a routing decision is not stored, so there is nothing to order.
    if prune_manager.is_none() {
        return;
    }
    for _ in 0..routing_rx.len() {
        let Ok(routing_req) = routing_rx.try_recv() else {
            break;
        };
        apply_routing_decision_with_prune_tracking(
            trie,
            routing_req,
            prune_manager,
            event_id_counter,
        );
    }
}

struct PendingMutationReceivers<'a> {
    mutation_rx: &'a mut mpsc::Receiver<MutationRequest>,
    routing_rx: &'a mut mpsc::Receiver<RoutingDecisionRequest>,
}

enum MutationRequest {
    Event(RouterEvent),
    EventWithAck {
        event: RouterEvent,
        resp: oneshot::Sender<bool>,
    },
    /// Remove every rank of a worker. `resp` is `Some` for a removal that is
    /// waited for (`remove_worker_and_wait`).
    RemoveWorker {
        worker_id: WorkerId,
        resp: Option<oneshot::Sender<()>>,
    },
    /// Remove one rank. `resp` is `Some` for acknowledged resets and removals
    /// (`reset_worker_dp_rank_and_wait`, `remove_worker_dp_rank_and_wait`) and
    /// `None` for fire-and-forget removal.
    RemoveWorkerDpRank {
        worker_id: WorkerId,
        dp_rank: DpRank,
        resp: Option<oneshot::Sender<()>>,
    },
}

struct DirectLruSink {
    sender: flume::Sender<ApproximateLruTask>,
    /// Cancelled when the indexer thread exits.
    lane_exited: CancellationToken,
}

impl ApproximateLruCommandSink for DirectLruSink {
    fn send(&self, mut task: ApproximateLruTask) -> Result<(), KvRouterError> {
        task.observe_enqueue_depth(self.sender.len());
        self.sender
            .send(task)
            .map_err(|_| KvRouterError::IndexerOffline)
    }

    fn lane_exited(&self) -> &CancellationToken {
        &self.lane_exited
    }
}

fn apply_approximate_lru_task(
    trie: &mut RadixTree,
    lane: &mut ApproximateLruLane,
    task: ApproximateLruTask,
    counters: &PreBoundEventCounters,
    prune_manager: &Option<WorkerPruneManager>,
) {
    lane.observe_task(&task);
    let ApproximateLruTask {
        command, response, ..
    } = task;
    let result = lane.apply(command).and_then(|output| {
        let super::approximate_lru::ApproximateLruApplyOutput {
            events,
            reply,
            ttl_update,
        } = output;
        for event in events {
            if !apply_event_with_counters(trie, event, counters) {
                return Err(KvRouterError::IndexerDroppedRequest);
            }
        }
        if let Some(update) = ttl_update {
            let manager = prune_manager.as_ref().ok_or_else(|| {
                KvRouterError::Unsupported(
                    "approximate LRU TTL fallback requires a prune manager".to_string(),
                )
            })?;
            update.apply(manager);
        }
        Ok(reply)
    });
    if let Some(response) = response {
        let _ = response.send(result);
    }
}

/// Cloneable sender for the indexer's FIFO mutation queue.
#[derive(Clone)]
pub struct KvEventSender {
    mutation_tx: mpsc::Sender<MutationRequest>,
}

impl KvEventSender {
    pub async fn send(
        &self,
        event: RouterEvent,
    ) -> Result<(), mpsc::error::SendError<RouterEvent>> {
        self.mutation_tx
            .send(MutationRequest::Event(event))
            .await
            .map_err(|error| match error.0 {
                MutationRequest::Event(event) => mpsc::error::SendError(event),
                MutationRequest::EventWithAck { .. }
                | MutationRequest::RemoveWorker { .. }
                | MutationRequest::RemoveWorkerDpRank { .. } => {
                    unreachable!("event sender only submits event mutations")
                }
            })
    }

    pub async fn closed(&self) {
        self.mutation_tx.closed().await;
    }
}

/// Applies one queued mutation (KV event or worker/rank removal) to the tree.
///
/// KV events and removals share this FIFO, so a removal never overtakes events
/// queued before it.
///
/// Routing decisions arrive on their own queue (`routing_rx`), which the actor polls after
/// this one. A removal therefore first applies the decisions queued so far, so a decision
/// recorded before the removal cannot re-add what it removes.
///
/// NOTE: the queued decisions are counted when the removal is dequeued, not when it was
/// sent, so a decision for the removed worker or rank sent in between is removed too.
fn apply_mutation(
    trie: &mut RadixTree,
    approximate_lru_lane: &mut ApproximateLruLane,
    mutation: MutationRequest,
    counters: &PreBoundEventCounters,
    prune_manager: &Option<WorkerPruneManager>,
    routing_rx: &mut mpsc::Receiver<RoutingDecisionRequest>,
    event_id_counter: &mut u64,
) {
    match mutation {
        MutationRequest::Event(event) => {
            apply_event_with_counters(trie, event, counters);
        }
        MutationRequest::EventWithAck { event, resp } => {
            let _ = resp.send(apply_event_with_counters(trie, event, counters));
        }
        MutationRequest::RemoveWorker { worker_id, resp } => {
            apply_queued_routing_decisions(trie, routing_rx, prune_manager, event_id_counter);
            approximate_lru_lane.forget_worker(worker_id);
            trie.remove_worker(worker_id);
            if let Some(pm) = prune_manager {
                pm.remove_worker(worker_id);
            }
            if let Some(resp) = resp {
                let _ = resp.send(());
            }
        }
        MutationRequest::RemoveWorkerDpRank {
            worker_id,
            dp_rank,
            resp,
        } => {
            apply_queued_routing_decisions(trie, routing_rx, prune_manager, event_id_counter);
            approximate_lru_lane.forget_rank(WorkerWithDpRank::new(worker_id, dp_rank));
            trie.remove_worker_dp_rank(worker_id, dp_rank);
            if let Some(pm) = prune_manager {
                pm.remove_worker_dp_rank(WorkerWithDpRank::new(worker_id, dp_rank));
            }
            if let Some(resp) = resp {
                let _ = resp.send(());
            }
        }
    }
}

/// Applies every queued mutation and routing decision so a flush/dump sees the complete tail.
fn drain_pending_mutations(
    trie: &mut RadixTree,
    approximate_lru_lane: &mut ApproximateLruLane,
    receivers: PendingMutationReceivers<'_>,
    counters: &PreBoundEventCounters,
    prune_manager: &Option<WorkerPruneManager>,
    event_id_counter: &mut u64,
) {
    while let Ok(mutation) = receivers.mutation_rx.try_recv() {
        apply_mutation(
            trie,
            approximate_lru_lane,
            mutation,
            counters,
            prune_manager,
            receivers.routing_rx,
            event_id_counter,
        );
    }

    while let Ok(routing_req) = receivers.routing_rx.try_recv() {
        apply_routing_decision_with_prune_tracking(
            trie,
            routing_req,
            prune_manager,
            event_id_counter,
        );
    }

    if let Some(pm) = prune_manager {
        let entries = pm.drain_due_and_pending(tokio::time::Instant::now());
        apply_prune_removes_with_manager(trie, entries, Some(pm), event_id_counter);
    }
}

/// The KV Indexer, managing the KV store and handling events and match requests.
#[derive(Clone)]
pub struct KvIndexer {
    pub(crate) native_block_ids: Arc<crate::native_block_ids::NativeBlockIds>,
    /// A `CancellationToken` for managing shutdown.
    cancel: CancellationToken,
    /// The FIFO sender shared by KV events and worker/rank removals.
    mutation_tx: mpsc::Sender<MutationRequest>,
    /// A sender for `MatchRequest`s.
    match_tx: mpsc::Sender<MatchRequest>,
    /// A sender for `MatchDetailsRequest`s.
    match_details_tx: mpsc::Sender<MatchDetailsTask>,
    /// A sender for exact worker/block residency checks.
    contains_worker_block_tx: mpsc::Sender<ContainsWorkerBlockRequest>,
    /// A sender for get workers requests.
    get_workers_tx: mpsc::Sender<GetWorkersRequest>,
    /// Starts live per-rank block counts in the actor.
    track_resident_blocks_tx: mpsc::Sender<ResidentBlockCountsHandle>,
    /// The live counts, once a policy reads them. Shared so every clone tracks into one handle.
    resident_blocks: Arc<std::sync::OnceLock<ResidentBlockCountsHandle>>,
    /// A sender for dump requests.
    dump_tx: mpsc::Sender<DumpRequest>,
    /// A sender for flush requests.
    flush_tx: mpsc::Sender<FlushRequest>,
    /// A sender for routing decision requests.
    routing_tx: mpsc::Sender<RoutingDecisionRequest>,
    /// Request-scoped LRU command client for local approximate mode.
    approximate_lru: Option<ApproximateLruClient>,
    /// The size of the KV block this indexer can handle.
    kv_block_size: u32,
    /// How long an approximate entry lives. None in event-driven mode.
    approximate_ttl: Option<Duration>,
    /// Reference counter for Clone-aware Drop.
    /// Only the last clone should cancel the token on drop.
    _ref_count: Arc<()>,
}

impl KvIndexer {
    pub fn approximate_lru_enabled(&self) -> bool {
        self.approximate_lru.is_some()
    }

    /// How long a recorded routing decision stays in this index: the TTL of
    /// approximate mode, or the fallback TTL under LRU retention.
    pub fn approximate_ttl(&self) -> Option<Duration> {
        self.approximate_ttl
    }

    /// Create a new `KvIndexer`.
    ///
    /// ### Arguments
    ///
    /// * `token` - A `CancellationToken` for managing shutdown.
    /// * `prune_config` - Optional TTL configuration for approximate-mode routing decisions.
    ///
    /// ### Returns
    ///
    /// A new `KvIndexer`.
    pub fn new_with_pruning(
        token: CancellationToken,
        kv_block_size: u32,
        metrics: Arc<KvIndexerMetrics>,
        prune_config: Option<PruneConfig>,
    ) -> Self {
        Self::new_with_approximate_retention(
            token,
            kv_block_size,
            metrics,
            prune_config.map(ApproximateRetentionConfig::Ttl),
        )
    }

    pub fn new_with_approximate_retention(
        token: CancellationToken,
        kv_block_size: u32,
        metrics: Arc<KvIndexerMetrics>,
        retention: Option<ApproximateRetentionConfig>,
    ) -> Self {
        #[cfg(test)]
        {
            Self::spawn(token, kv_block_size, metrics, retention, None)
        }
        #[cfg(not(test))]
        {
            Self::spawn(token, kv_block_size, metrics, retention)
        }
    }

    /// Test hook: an indexer whose actor thread parks before dequeuing its first mutation
    /// until the returned sender fires or drops. Everything enqueued meanwhile is applied
    /// afterwards in FIFO order from a real backlog. Only enqueue-only calls are safe while
    /// parked; `flush` or `find_matches` would deadlock.
    #[cfg(test)]
    pub(crate) fn new_parked(
        token: CancellationToken,
        kv_block_size: u32,
        metrics: Arc<KvIndexerMetrics>,
        retention: Option<ApproximateRetentionConfig>,
    ) -> (Self, oneshot::Sender<()>) {
        let (release_tx, release_rx) = oneshot::channel();
        let indexer = Self::spawn(token, kv_block_size, metrics, retention, Some(release_rx));
        (indexer, release_tx)
    }

    fn spawn(
        token: CancellationToken,
        kv_block_size: u32,
        metrics: Arc<KvIndexerMetrics>,
        retention: Option<ApproximateRetentionConfig>,
        #[cfg(test)] park: Option<oneshot::Receiver<()>>,
    ) -> Self {
        let (prune_config, approximate_lru_enabled) = match retention {
            Some(ApproximateRetentionConfig::Ttl(config)) => (Some(config), false),
            Some(ApproximateRetentionConfig::Lru { fallback_ttl }) => (Some(fallback_ttl), true),
            None => (None, false),
        };
        let approximate_ttl = prune_config.as_ref().map(|config| config.ttl);
        super::warn_on_unit_block_size("single", kv_block_size);

        let (mutation_tx, mutation_rx) = mpsc::channel::<MutationRequest>(16384);
        let (match_tx, match_rx) = mpsc::channel::<MatchRequest>(128);
        let (match_details_tx, match_details_rx) = mpsc::channel::<MatchDetailsTask>(128);
        let (contains_worker_block_tx, contains_worker_block_rx) =
            mpsc::channel::<ContainsWorkerBlockRequest>(128);
        let (get_workers_tx, get_workers_rx) = mpsc::channel::<GetWorkersRequest>(16);
        let (track_resident_blocks_tx, track_resident_blocks_rx) =
            mpsc::channel::<ResidentBlockCountsHandle>(1);
        let (dump_tx, dump_rx) = mpsc::channel::<DumpRequest>(16);
        let (flush_tx, flush_rx) = mpsc::channel::<FlushRequest>(16);
        let (routing_tx, mut routing_rx) = mpsc::channel::<RoutingDecisionRequest>(2048);
        let (approximate_lru_tx, approximate_lru_rx) = approximate_lru_enabled
            .then(flume::unbounded::<ApproximateLruTask>)
            .map_or((None, None), |(tx, rx)| (Some(tx), Some(rx)));
        let thread_exited = CancellationToken::new();
        let approximate_lru = approximate_lru_tx.as_ref().map(|sender| {
            ApproximateLruClient::new(Arc::new(DirectLruSink {
                sender: sender.clone(),
                lane_exited: thread_exited.clone(),
            }))
        });

        let cancel_clone = token.clone();
        let native_block_ids = Arc::new(crate::native_block_ids::NativeBlockIds::default());
        let lane_native_block_ids = Arc::clone(&native_block_ids);

        std::thread::spawn(move || {
            let _exited = thread_exited.drop_guard();
            let panic_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("Failed to create indexer runtime");

                runtime.block_on(async move {
                    let cancel = cancel_clone;
                    let mut match_rx = match_rx;
                    let mut match_details_rx = match_details_rx;
                    let mut contains_worker_block_rx = contains_worker_block_rx;
                    let mut mutation_rx = mutation_rx;
                    let mut get_workers_rx = get_workers_rx;
                    let mut track_resident_blocks_rx = track_resident_blocks_rx;
                    let mut dump_rx = dump_rx;
                    let mut flush_rx = flush_rx;
                    let mut trie = RadixTree::new();
                    trie.native_block_ids = lane_native_block_ids;
                    let mut approximate_lru_lane = ApproximateLruLane::default();
                    let approximate_lru_rx = approximate_lru_rx;

                    let prune_manager = prune_config.map(WorkerPruneManager::for_indexer);
                    let mut prune_ready_rx = prune_manager.as_ref().map(|pm| pm.subscribe_ready());
                    let mut event_id_counter = 0u64;
                    let counters = metrics.prebind();

                    #[cfg(test)]
                    if let Some(park) = park {
                        let _ = park.await;
                    }

                    loop {
                        tokio::select! {
                            biased;

                            _ = cancel.cancelled() => {
                                tracing::debug!("KvCacheIndexer progress loop shutting down");
                                return;
                            }

                            Some(counts) = track_resident_blocks_rx.recv() => {
                                trie.track_resident_blocks(counts);
                            }

                            Some(mutation) = mutation_rx.recv() => {
                                apply_mutation(
                                    &mut trie,
                                    &mut approximate_lru_lane,
                                    mutation,
                                    &counters,
                                    &prune_manager,
                                    &mut routing_rx,
                                    &mut event_id_counter,
                                );
                            }

                            Some(req) = match_rx.recv() => {
                                #[cfg(feature = "bench")]
                                let queue_wait = req.created_at.elapsed();
                                #[cfg(feature = "bench")]
                                let seq_len = req.sequence.len();

                                #[cfg(feature = "bench")]
                                let process_start = Instant::now();
                                let matches = trie.find_matches(req.sequence, req.early_exit);
                                #[cfg(feature = "bench")]
                                let process_time = process_start.elapsed();

                                #[cfg(feature = "bench")]
                                tracing::info!(
                                    seq_len,
                                    queue_wait_us = queue_wait.as_micros() as u64,
                                    process_us = process_time.as_micros() as u64,
                                    "indexer: processed find_matches"
                                );
                                let _ = req.resp.send(matches);
                            }

                            Some(task) = match_details_rx.recv() => {
                                match task {
                                    MatchDetailsTask::Request(req) => {
                                        let matches = trie.find_match_details_with_options(
                                            req.sequence,
                                            req.early_exit,
                                            req.retain_kv_transfer_chain,
                                        );
                                        let _ = req.resp.send(matches);
                                    }
                                    MatchDetailsTask::Observed(query) => query(&trie),
                                }
                            }

                            Some(req) = contains_worker_block_rx.recv() => {
                                let resident = trie.contains_worker_block(req.worker, req.block_hash);
                                let _ = req.resp.send(resident);
                            }

                            task = async {
                                let Some(receiver) = approximate_lru_rx.as_ref() else {
                                    return std::future::pending::<Option<ApproximateLruTask>>().await;
                                };
                                receiver.recv_async().await.ok()
                            } => {
                                let Some(task) = task else { continue; };
                                apply_approximate_lru_task(
                                    &mut trie,
                                    &mut approximate_lru_lane,
                                    task,
                                    &counters,
                                    &prune_manager,
                                );
                            }

                            Some(get_workers_req) = get_workers_rx.recv() => {
                                let workers = trie.get_workers();
                                let _ = get_workers_req.resp.send(workers);
                            }

                            Some(dump_req) = dump_rx.recv() => {
                                // NOTE: Dump requests use a separate channel from mutations, so the
                                // actor may observe one while already-accepted mutations are still
                                // queued. Drain them before reading the tree to guarantee the snapshot
                                // is at least as advanced as its advertised recovery watermark.
                                // Including later queued mutations is allowed because recovery replays
                                // the complete tail.
                                drain_pending_mutations(
                                    &mut trie,
                                    &mut approximate_lru_lane,
                                    PendingMutationReceivers {
                                        mutation_rx: &mut mutation_rx,
                                        routing_rx: &mut routing_rx,
                                    },
                                    &counters,
                                    &prune_manager,
                                    &mut event_id_counter,
                                );
                                let events = trie.dump_tree_as_events();
                                let _ = dump_req.resp.send(events);
                            }

                            Some(flush_req) = flush_rx.recv() => {
                                drain_pending_mutations(
                                    &mut trie,
                                    &mut approximate_lru_lane,
                                    PendingMutationReceivers {
                                        mutation_rx: &mut mutation_rx,
                                        routing_rx: &mut routing_rx,
                                    },
                                    &counters,
                                    &prune_manager,
                                    &mut event_id_counter,
                                );
                                let _ = flush_req.resp.send(());
                            }

                            Some(routing_req) = routing_rx.recv() => {
                                apply_routing_decision_with_prune_tracking(
                                    &mut trie,
                                    routing_req,
                                    &prune_manager,
                                    &mut event_id_counter,
                                );
                            }

                            _ = async {
                                if let Some(rx) = prune_ready_rx.as_mut() {
                                    let _ = rx.changed().await;
                                } else {
                                    std::future::pending::<()>().await;
                                }
                            } => {
                                if let Some(pm) = &prune_manager {
                                    loop {
                                        let entries = pm.drain_pending_removes();
                                        if entries.is_empty() {
                                            break;
                                        }
                                        apply_prune_removes_with_manager(
                                            &mut trie,
                                            entries,
                                            Some(pm),
                                            &mut event_id_counter,
                                        );
                                    }
                                }
                            }

                        }
                    }
                });

                tracing::debug!("KvCacheIndexer task completed");
            }));

            if let Err(panic_payload) = panic_result {
                let panic_msg = panic_payload_message(&*panic_payload);
                tracing::error!(
                    target: "dynamo_kv_router::indexer_panic",
                    panic_message = %panic_msg,
                    "KV indexer thread panicked; indexer is now dead and will not process events"
                );
                std::panic::resume_unwind(panic_payload);
            }
        });

        Self {
            cancel: token,
            native_block_ids,
            mutation_tx,
            match_tx,
            match_details_tx,
            contains_worker_block_tx,
            get_workers_tx,
            track_resident_blocks_tx,
            resident_blocks: Arc::default(),
            dump_tx,
            flush_tx,
            routing_tx,
            approximate_lru,
            kv_block_size,
            approximate_ttl,
            _ref_count: Arc::new(()),
        }
    }

    pub fn block_size(&self) -> u32 {
        self.kv_block_size
    }

    pub fn new(
        token: CancellationToken,
        kv_block_size: u32,
        metrics: Arc<KvIndexerMetrics>,
    ) -> Self {
        Self::new_with_pruning(token, kv_block_size, metrics, None)
    }

    pub async fn contains_worker_block(
        &self,
        worker: WorkerWithDpRank,
        block_hash: ExternalSequenceBlockHash,
    ) -> Result<bool, KvRouterError> {
        let (resp_tx, resp_rx) = oneshot::channel();
        self.contains_worker_block_tx
            .send(ContainsWorkerBlockRequest {
                worker,
                block_hash,
                resp: resp_tx,
            })
            .await
            .map_err(|_| KvRouterError::IndexerOffline)?;
        resp_rx
            .await
            .map_err(|_| KvRouterError::IndexerDroppedRequest)
    }

    /// Get a sender that serializes `RouterEvent`s with cold-path reset barriers.
    ///
    /// ### Returns
    ///
    /// A [`KvEventSender`] for `RouterEvent`s.
    pub fn event_sender(&self) -> KvEventSender {
        KvEventSender {
            mutation_tx: self.mutation_tx.clone(),
        }
    }

    /// Remove every rank of a worker and return once the removal is applied.
    /// It takes the queue that [`KvIndexerInterface::remove_worker`] takes,
    /// behind the events accepted before it.
    pub(crate) async fn remove_worker_and_wait(
        &self,
        worker_id: WorkerId,
    ) -> Result<(), KvRouterError> {
        let (resp_tx, resp_rx) = oneshot::channel();
        let removal = MutationRequest::RemoveWorker {
            worker_id,
            resp: Some(resp_tx),
        };
        self.removal_applied(removal, resp_rx).await
    }

    /// [`Self::remove_worker_and_wait`] for one rank of a worker. It takes
    /// the queue that [`KvIndexerInterface::remove_worker_dp_rank`] takes,
    /// with every retention policy.
    pub(crate) async fn remove_worker_dp_rank_and_wait(
        &self,
        worker_id: WorkerId,
        dp_rank: DpRank,
    ) -> Result<(), KvRouterError> {
        let (resp_tx, resp_rx) = oneshot::channel();
        let removal = MutationRequest::RemoveWorkerDpRank {
            worker_id,
            dp_rank,
            resp: Some(resp_tx),
        };
        self.removal_applied(removal, resp_rx).await
    }

    /// Queue a removal and wait for the index's thread to apply it.
    async fn removal_applied(
        &self,
        removal: MutationRequest,
        applied: oneshot::Receiver<()>,
    ) -> Result<(), KvRouterError> {
        self.mutation_tx
            .send(removal)
            .await
            .map_err(|_| KvRouterError::IndexerOffline)?;
        applied
            .await
            .map_err(|_| KvRouterError::IndexerDroppedRequest)
    }

    /// Wait until all mutations accepted before this call have been applied.
    pub async fn flush_and_wait(&self) -> Result<usize, KvRouterError> {
        if let Some(approximate_lru) = &self.approximate_lru {
            let _ = approximate_lru.stats().await?;
        }
        let curr_size = self.mutation_tx.max_capacity() - self.mutation_tx.capacity();
        let (resp_tx, resp_rx) = oneshot::channel();
        self.flush_tx
            .send(FlushRequest { resp: resp_tx })
            .await
            .map_err(|_| KvRouterError::IndexerOffline)?;
        resp_rx
            .await
            .map_err(|_| KvRouterError::IndexerDroppedRequest)?;
        Ok(curr_size)
    }

    pub async fn find_match_details(
        &self,
        sequence: Vec<LocalBlockHash>,
    ) -> Result<MatchDetails, KvRouterError> {
        self.find_match_details_with_options(sequence, false).await
    }

    pub async fn find_match_details_with_options(
        &self,
        sequence: Vec<LocalBlockHash>,
        retain_kv_transfer_chain: bool,
    ) -> Result<MatchDetails, KvRouterError> {
        let (resp_tx, resp_rx) = oneshot::channel();
        self.match_details_tx
            .send(MatchDetailsTask::Request(MatchDetailsRequest::new(
                sequence,
                false,
                retain_kv_transfer_chain,
                resp_tx,
            )))
            .await
            .map_err(|_| KvRouterError::IndexerOffline)?;

        resp_rx
            .await
            .map_err(|_| KvRouterError::IndexerDroppedRequest)
    }

    /// Run an owned evidence collector on the indexer thread and return it with the matches.
    /// The collector is boxed, so that this future and the reply carry a pointer to it.
    pub(crate) async fn find_match_details_with_observer<O: MatchObserver + 'static>(
        &self,
        sequence: Vec<LocalBlockHash>,
        retain_kv_transfer_chain: bool,
        mut observer: Box<O>,
    ) -> Result<(MatchDetails, Box<O>), KvRouterError> {
        let (resp_tx, resp_rx) = oneshot::channel();
        self.match_details_tx
            .send(MatchDetailsTask::Observed(Box::new(move |trie| {
                let details = trie.find_match_details_with_observer(
                    sequence,
                    false,
                    retain_kv_transfer_chain,
                    &mut *observer,
                );
                let _ = resp_tx.send((details, observer));
            })))
            .await
            .map_err(|_| KvRouterError::IndexerOffline)?;
        resp_rx
            .await
            .map_err(|_| KvRouterError::IndexerDroppedRequest)
    }

    /// Test hook: the dump-request channel, so tests can observe snapshot coalescing.
    #[cfg(any(test, feature = "testing"))]
    pub fn snapshot_event_sender(&self) -> mpsc::Sender<DumpRequest> {
        self.dump_tx.clone()
    }

    /// Test hook: reserve every mutation-queue slot; the queue stays full until the guard drops.
    #[cfg(any(test, feature = "testing"))]
    pub async fn saturate_mutation_queue_for_test(&self) -> impl Send + '_ {
        self.mutation_tx
            .reserve_many(self.mutation_tx.max_capacity())
            .await
            .expect("indexer mutation queue closed")
    }

    /// Get a sender for get workers requests.
    ///
    /// ### Returns
    ///
    /// A `mpsc::Sender` for `GetWorkersRequest`s.
    pub fn get_workers_sender(&self) -> mpsc::Sender<GetWorkersRequest> {
        self.get_workers_tx.clone()
    }

    /// Live per-rank block counts, which the actor starts keeping on the first call.
    pub(crate) fn track_resident_blocks(&self) -> ResidentBlockCountsHandle {
        self.resident_blocks
            .get_or_init(|| {
                let counts = ResidentBlockCountsHandle::default();
                // A stopped actor never sees this, and every rank reads None.
                let _ = self.track_resident_blocks_tx.try_send(counts.clone());
                counts
            })
            .clone()
    }
}

#[async_trait]
impl KvIndexerInterface for KvIndexer {
    async fn find_matches(
        &self,
        sequence: Vec<LocalBlockHash>,
    ) -> Result<OverlapScores, KvRouterError> {
        #[cfg(feature = "bench")]
        let start = Instant::now();
        let seq_len = sequence.len();
        let (resp_tx, resp_rx) = oneshot::channel();
        let req = MatchRequest::new(sequence, false, resp_tx);

        if let Err(e) = self.match_tx.send(req).await {
            tracing::error!(
                "Failed to send match request: {:?}; the indexer maybe offline",
                e
            );
            return Err(KvRouterError::IndexerOffline);
        }

        let result = resp_rx
            .await
            .map_err(|_| KvRouterError::IndexerDroppedRequest);

        #[cfg(feature = "bench")]
        {
            let elapsed = start.elapsed();
            tracing::info!(
                seq_len,
                elapsed_us = elapsed.as_micros() as u64,
                "find_matches completed"
            );
        }
        #[cfg(not(feature = "bench"))]
        let _ = seq_len;

        result
    }

    async fn find_matches_for_request(
        &self,
        tokens: &[u32],
        lora_name: Option<&str>,
        cache_namespace: Option<&str>,
        lookahead_tokens: Option<u32>,
    ) -> Result<OverlapScores, KvRouterError> {
        tracing::debug!(
            "Finding matches for request tokens: {:?} / len: {}",
            tokens,
            tokens.len()
        );
        let sequence = compute_block_hash_for_seq(
            tokens,
            self.kv_block_size,
            BlockHashOptions {
                lora_name,
                cache_namespace,
                lookahead_tokens,
                ..Default::default()
            },
        );
        tracing::debug!("Computed sequence: {:?}", sequence);
        self.find_matches(sequence).await
    }

    async fn apply_event(&self, event: RouterEvent) {
        self.event_sender().send(event).await.unwrap();
    }

    async fn remove_worker(&self, worker: WorkerId) {
        self.mutation_tx
            .send(MutationRequest::RemoveWorker {
                worker_id: worker,
                resp: None,
            })
            .await
            .unwrap();
    }

    async fn remove_worker_dp_rank(&self, worker: WorkerId, dp_rank: DpRank) {
        self.mutation_tx
            .send(MutationRequest::RemoveWorkerDpRank {
                worker_id: worker,
                dp_rank,
                resp: None,
            })
            .await
            .unwrap();
    }

    async fn reset_worker_dp_rank_and_wait(
        &self,
        worker_id: WorkerId,
        dp_rank: DpRank,
    ) -> Result<(), KvRouterError> {
        if let Some(approximate_lru) = &self.approximate_lru {
            return approximate_lru
                .reset_rank(WorkerWithDpRank::new(worker_id, dp_rank))
                .await;
        }
        let (resp_tx, resp_rx) = oneshot::channel();
        self.mutation_tx
            .send(MutationRequest::RemoveWorkerDpRank {
                worker_id,
                dp_rank,
                resp: Some(resp_tx),
            })
            .await
            .map_err(|_| KvRouterError::IndexerOffline)?;
        resp_rx
            .await
            .map_err(|_| KvRouterError::IndexerDroppedRequest)
    }

    fn shutdown(&self) {
        self.cancel.cancel();
    }

    async fn dump_events(&self) -> Result<Vec<RouterEvent>, KvRouterError> {
        if let Some(approximate_lru) = &self.approximate_lru {
            let _ = approximate_lru.stats().await?;
        }
        let (resp_tx, resp_rx) = oneshot::channel();
        let dump_req = DumpRequest { resp: resp_tx };

        if let Err(e) = self.dump_tx.send(dump_req).await {
            tracing::error!("Failed to send dump request: {:?}", e);
            return Err(KvRouterError::IndexerOffline);
        }

        resp_rx
            .await
            .map_err(|_| KvRouterError::IndexerDroppedRequest)
    }

    async fn process_routing_decision_for_request(
        &self,
        tokens_with_hashes: &mut TokensWithHashes,
        worker: WorkerWithDpRank,
    ) -> Result<(), KvRouterError> {
        let local_hashes = tokens_with_hashes.get_or_compute_block_hashes().to_vec();
        let sequence_hashes = tokens_with_hashes.get_or_compute_seq_hashes().to_vec();

        self.process_routing_decision_with_hashes(worker, local_hashes, sequence_hashes)
            .await
    }
    async fn flush(&self) -> usize {
        match self.flush_and_wait().await {
            Ok(curr_size) => curr_size,
            Err(error) => {
                tracing::error!(%error, "Failed to flush KV indexer");
                0
            }
        }
    }
}

impl KvIndexer {
    /// Apply one event on the mutation queue and wait for its backend result.
    pub async fn apply_event_and_wait(&self, event: RouterEvent) -> Result<(), KvRouterError> {
        let (resp_tx, resp_rx) = oneshot::channel();
        self.mutation_tx
            .send(MutationRequest::EventWithAck {
                event,
                resp: resp_tx,
            })
            .await
            .map_err(|_| KvRouterError::IndexerOffline)?;
        if !resp_rx
            .await
            .map_err(|_| KvRouterError::IndexerDroppedRequest)?
        {
            return Err(KvRouterError::IndexerDroppedRequest);
        }
        Ok(())
    }

    /// Process a routing decision with pre-computed hashes.
    pub async fn process_routing_decision_with_hashes(
        &self,
        worker: WorkerWithDpRank,
        local_hashes: Vec<LocalBlockHash>,
        sequence_hashes: Vec<SequenceHash>,
    ) -> Result<(), KvRouterError> {
        if self.approximate_lru.is_some() {
            return Err(KvRouterError::Unsupported(
                "approximate LRU routing decisions require an admitted request attempt".to_string(),
            ));
        }
        self.record_ttl_fallback_hashes(worker, local_hashes, sequence_hashes)
            .await
    }

    pub async fn record_ttl_fallback_hashes(
        &self,
        worker: WorkerWithDpRank,
        local_hashes: Vec<LocalBlockHash>,
        sequence_hashes: Vec<SequenceHash>,
    ) -> Result<(), KvRouterError> {
        self.routing_tx
            .send(RoutingDecisionRequest {
                worker,
                local_hashes,
                sequence_hashes,
            })
            .await
            .map_err(|_| KvRouterError::IndexerDroppedRequest)?;
        Ok(())
    }

    pub fn begin_approximate_lru_request(
        &self,
        worker: WorkerWithDpRank,
        incarnation: ApproximateLruIncarnation,
        attempt_id: AttemptId,
    ) -> Option<ApproximateLruLease> {
        self.approximate_lru
            .as_ref()
            .map(|client| client.begin_request(worker, incarnation, attempt_id))
    }

    pub async fn set_approximate_lru_capacity(
        &self,
        worker: WorkerWithDpRank,
        incarnation: ApproximateLruIncarnation,
        capacity: Option<usize>,
    ) -> Result<(), KvRouterError> {
        let Some(approximate_lru) = &self.approximate_lru else {
            return Ok(());
        };
        approximate_lru
            .set_capacity(worker, incarnation, capacity)
            .await
    }

    pub fn set_approximate_lru_capacity_now(
        &self,
        worker: WorkerWithDpRank,
        incarnation: ApproximateLruIncarnation,
        capacity: Option<usize>,
    ) -> Result<(), KvRouterError> {
        let Some(approximate_lru) = &self.approximate_lru else {
            return Ok(());
        };
        approximate_lru.set_capacity_now(worker, incarnation, capacity)
    }

    pub async fn approximate_lru_stats(&self) -> Result<ApproximateLruStats, KvRouterError> {
        let Some(approximate_lru) = &self.approximate_lru else {
            return Ok(ApproximateLruStats::default());
        };
        approximate_lru.stats().await
    }
}

impl Drop for KvIndexer {
    fn drop(&mut self) {
        // Only cancel the token if we're the last reference.
        // This allows clones to be dropped without killing the background task.
        if Arc::strong_count(&self._ref_count) == 1 {
            self.shutdown();
        }
    }
}

#[cfg(test)]
mod fifo_reset_tests {
    use super::*;
    use crate::testing::{create_store_event, make_store_event_with_dp_rank, query_scores};

    #[tokio::test]
    async fn post_reset_event_survives_fifo_rank_reset() {
        let indexer = KvIndexer::new(
            CancellationToken::new(),
            4,
            Arc::new(KvIndexerMetrics::new_unregistered()),
        );
        indexer
            .mutation_tx
            .send(MutationRequest::Event(make_store_event_with_dp_rank(
                7,
                &[1],
                0,
            )))
            .await
            .unwrap();
        let (resp_tx, resp_rx) = oneshot::channel();
        indexer
            .mutation_tx
            .send(MutationRequest::RemoveWorkerDpRank {
                worker_id: 7,
                dp_rank: 0,
                resp: Some(resp_tx),
            })
            .await
            .unwrap();
        indexer
            .mutation_tx
            .send(MutationRequest::Event(make_store_event_with_dp_rank(
                7,
                &[2],
                0,
            )))
            .await
            .unwrap();

        resp_rx.await.unwrap();
        indexer.flush().await;

        let worker = WorkerWithDpRank::new(7, 0);
        let old_scores = indexer.find_matches(vec![LocalBlockHash(1)]).await.unwrap();
        let new_scores = indexer.find_matches(vec![LocalBlockHash(2)]).await.unwrap();
        assert!(!old_scores.scores.contains_key(&worker));
        assert_eq!(new_scores.scores.get(&worker), Some(&1));
    }

    /// Returns an indexer whose actor is parked, plus the sender that releases it.
    ///
    /// Until release, mutations only queue up, so the test fixes their order. Only
    /// enqueue-only calls are safe before release; `flush` or `find_matches` would deadlock.
    fn parked_indexer() -> (KvIndexer, oneshot::Sender<()>) {
        parked_indexer_with(CancellationToken::new(), None)
    }

    fn parked_indexer_with(
        token: CancellationToken,
        retention: Option<ApproximateRetentionConfig>,
    ) -> (KvIndexer, oneshot::Sender<()>) {
        KvIndexer::new_parked(
            token,
            32,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            retention,
        )
    }

    /// Mutations still queued behind the parked actor.
    fn queued_mutations(indexer: &KvIndexer) -> usize {
        indexer.mutation_tx.max_capacity() - indexer.mutation_tx.capacity()
    }

    /// The thread shuts down with an acknowledged LRU task still queued. The client's sender
    /// keeps that task and its reply alive, so the wait must observe the thread's exit.
    #[tokio::test]
    async fn lru_wait_fails_when_indexer_thread_exits_with_it_queued() {
        let token = CancellationToken::new();
        let retention = ApproximateRetentionConfig::Lru {
            fallback_ttl: PruneConfig {
                ttl: std::time::Duration::from_secs(120),
            },
        };
        let (indexer, release) = parked_indexer_with(token.clone(), Some(retention));
        let (result, ()) = tokio::join!(
            tokio::time::timeout(
                std::time::Duration::from_secs(5),
                indexer.approximate_lru_stats()
            ),
            async {
                tokio::task::yield_now().await;
                token.cancel();
                release.send(()).unwrap();
            },
        );
        let result = result.expect("LRU wait hung after the indexer thread exited");
        assert!(
            matches!(result, Err(KvRouterError::IndexerOffline)),
            "returned {result:?}"
        );
    }

    /// Removing one dp_rank must apply after already-queued stores and keep sibling ranks.
    #[tokio::test]
    async fn remove_worker_dp_rank_does_not_overtake_queued_stores() {
        let hashes = [11, 12, 13, 14];
        let (indexer, release) = parked_indexer();
        indexer
            .apply_event(make_store_event_with_dp_rank(7, &hashes, 1))
            .await;
        indexer
            .apply_event(make_store_event_with_dp_rank(7, &hashes, 0))
            .await;
        indexer.remove_worker_dp_rank(7, 0).await;
        assert_eq!(
            queued_mutations(&indexer),
            3,
            "stores must still be queued when the removal is sent"
        );
        release.send(()).unwrap();
        indexer.flush().await;

        let scores = indexer
            .find_matches(hashes.map(LocalBlockHash).to_vec())
            .await
            .unwrap();
        assert!(
            !scores.scores.contains_key(&WorkerWithDpRank::new(7, 0)),
            "removed dp_rank came back from queued stores"
        );
        assert_eq!(
            scores.scores.get(&WorkerWithDpRank::new(7, 1)),
            Some(&4),
            "sibling dp_rank was removed"
        );
    }

    /// Removing a worker must apply after already-queued stores, so it cannot be resurrected.
    #[tokio::test]
    async fn remove_worker_does_not_overtake_queued_stores() {
        let hashes = vec![11, 12, 13, 14];
        let (indexer, release) = parked_indexer();
        indexer
            .apply_event(create_store_event(7, 0, hashes.clone(), None))
            .await;
        indexer
            .apply_event(create_store_event(8, 0, hashes.clone(), None))
            .await;
        indexer.remove_worker(7).await;
        assert_eq!(
            queued_mutations(&indexer),
            3,
            "stores must still be queued when the removal is sent"
        );
        release.send(()).unwrap();
        indexer.flush().await;

        let scores = indexer
            .find_matches(hashes.into_iter().map(LocalBlockHash).collect())
            .await
            .unwrap();
        assert!(
            !scores.scores.contains_key(&WorkerWithDpRank::new(7, 0)),
            "removed worker came back from queued stores"
        );
        assert_eq!(
            scores.scores.get(&WorkerWithDpRank::new(8, 0)),
            Some(&4),
            "other worker's stores were not applied"
        );
    }

    /// A parked indexer whose TTL is long enough that nothing expires during a test.
    fn parked_ttl_indexer() -> (KvIndexer, oneshot::Sender<()>) {
        parked_indexer_with(
            CancellationToken::new(),
            Some(ApproximateRetentionConfig::Ttl(PruneConfig {
                ttl: std::time::Duration::from_secs(120),
            })),
        )
    }

    /// Routing decisions still queued behind the parked actor.
    fn queued_routing_decisions(indexer: &KvIndexer) -> usize {
        indexer.routing_tx.max_capacity() - indexer.routing_tx.capacity()
    }

    async fn record_routing_decision(
        indexer: &KvIndexer,
        worker: WorkerWithDpRank,
        hashes: &[u64],
    ) {
        let local_hashes: Vec<_> = hashes.iter().copied().map(LocalBlockHash).collect();
        let sequence_hashes = compute_seq_hash_for_block(&local_hashes);
        indexer
            .process_routing_decision_with_hashes(worker, local_hashes, sequence_hashes)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn worker_retirement_waits_for_predicted_ttl_side_index() {
        let (primary, release_primary) = parked_indexer();
        let (side, release_side) = parked_ttl_indexer();
        let index = crate::Indexer::Single {
            primary: primary.clone(),
            lower_tier: crate::LowerTierIndexers::new(1, 32),
            approx: Some(crate::SideIndexer::KvIndexer(side.clone())),
            primary_records_routing_decisions: false,
            session_updates: None,
        };
        let worker = WorkerWithDpRank::new(7, 0);
        record_routing_decision(&side, worker, &[11, 12]).await;
        let mut retirement = std::pin::pin!(index.remove_worker_and_wait(worker.worker_id));
        let mut poll_retirement = || {
            retirement
                .as_mut()
                .poll(&mut std::task::Context::from_waker(std::task::Waker::noop()))
        };
        assert!(poll_retirement().is_pending());
        release_primary.send(()).unwrap();
        primary.flush_and_wait().await.unwrap();
        assert!(
            poll_retirement().is_pending(),
            "serial side index is still parked"
        );

        release_side.send(()).unwrap();
        retirement.await.unwrap();
        record_routing_decision(&side, worker, &[21, 22]).await;
        side.flush_and_wait().await.unwrap();
        assert!(
            !query_scores(&side, &[11, 12])
                .await
                .scores
                .contains_key(&worker)
        );
        assert_eq!(
            query_scores(&side, &[21, 22]).await.scores.get(&worker),
            Some(&2)
        );
    }

    #[tokio::test]
    async fn routing_decision_queued_before_remove_worker_does_not_resurrect_it() {
        let hashes = [11, 12, 13, 14];
        let (indexer, release) = parked_ttl_indexer();
        record_routing_decision(&indexer, WorkerWithDpRank::new(7, 0), &hashes).await;
        record_routing_decision(&indexer, WorkerWithDpRank::new(8, 0), &hashes).await;
        indexer.remove_worker(7).await;
        assert_eq!(
            queued_routing_decisions(&indexer),
            2,
            "decisions must still be queued when the removal is sent"
        );
        release.send(()).unwrap();
        indexer.flush().await;

        let scores = query_scores(&indexer, &hashes).await;
        assert!(
            !scores.scores.contains_key(&WorkerWithDpRank::new(7, 0)),
            "removed worker came back from a queued routing decision"
        );
        assert_eq!(
            scores.scores.get(&WorkerWithDpRank::new(8, 0)),
            Some(&4),
            "other worker's routing decision was not applied"
        );
    }

    /// An acknowledged rank reset must apply the routing decisions queued before it: the rank
    /// is empty once the reset returns and stays empty, and the sibling rank keeps its blocks.
    #[tokio::test]
    async fn routing_decision_queued_before_rank_reset_does_not_resurrect_it() {
        let hashes = [11, 12, 13, 14];
        let removed = WorkerWithDpRank::new(7, 0);
        let sibling = WorkerWithDpRank::new(7, 1);
        let (indexer, release) = parked_ttl_indexer();
        record_routing_decision(&indexer, removed, &hashes).await;
        record_routing_decision(&indexer, sibling, &hashes).await;
        let (reset, ()) = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            tokio::join!(indexer.reset_worker_dp_rank_and_wait(7, 0), async {
                while queued_mutations(&indexer) != 1 {
                    tokio::task::yield_now().await;
                }
                assert_eq!(
                    queued_routing_decisions(&indexer),
                    2,
                    "decisions must still be queued when the reset is sent"
                );
                release.send(()).unwrap();
            })
        })
        .await
        .expect("rank reset did not return");
        reset.unwrap();

        let scores = query_scores(&indexer, &hashes).await;
        assert!(
            !scores.scores.contains_key(&removed),
            "rank is not empty when the reset returns"
        );
        indexer.flush().await;
        let scores = query_scores(&indexer, &hashes).await;
        assert!(
            !scores.scores.contains_key(&removed),
            "reset dp_rank came back from a queued routing decision"
        );
        assert_eq!(
            scores.scores.get(&sibling),
            Some(&4),
            "sibling dp_rank's routing decision was not applied"
        );
    }
}

#[cfg(test)]
mod prune_ordering_tests {
    use super::*;

    #[tokio::test(start_paused = true)]
    async fn direct_routing_refresh_invalidates_a_dequeued_expiration() {
        let ttl = std::time::Duration::from_secs(10);
        let manager = WorkerPruneManager::for_indexer(PruneConfig { ttl });
        let worker = WorkerWithDpRank::new(7, 0);
        let hashes = vec![LocalBlockHash(1), LocalBlockHash(2), LocalBlockHash(3)];
        let sequence_hashes = crate::prelude::compute_seq_hash_for_block(&hashes);
        let mut trie = RadixTree::new();
        let mut event_id = 0;
        let route = || RoutingDecisionRequest {
            worker,
            local_hashes: hashes.clone(),
            sequence_hashes: sequence_hashes.clone(),
        };
        apply_routing_decision_with_prune_tracking(
            &mut trie,
            route(),
            &Some(manager.clone()),
            &mut event_id,
        );
        tokio::time::advance(ttl).await;
        let expired = manager.drain_due_and_pending(tokio::time::Instant::now());
        assert_eq!(expired.len(), 3);
        apply_routing_decision_with_prune_tracking(
            &mut trie,
            route(),
            &Some(manager.clone()),
            &mut event_id,
        );
        apply_prune_removes_with_manager(&mut trie, expired, Some(&manager), &mut event_id);
        assert_eq!(
            trie.find_matches(hashes.clone(), false).scores.get(&worker),
            Some(&3)
        );

        tokio::time::advance(ttl).await;
        let expired = manager.drain_due_and_pending(tokio::time::Instant::now());
        apply_prune_removes_with_manager(&mut trie, expired, Some(&manager), &mut event_id);
        assert!(trie.find_matches(hashes, false).scores.is_empty());
        manager.shutdown();
    }
}
