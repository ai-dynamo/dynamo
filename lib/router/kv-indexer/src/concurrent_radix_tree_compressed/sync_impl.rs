// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
#[cfg(feature = "bench")]
use crate::WorkerObservationState;
use crate::approximate_lru::ApproximateLruLane;
use crate::{AnchorCapableSyncIndexer, ApproximateLruTask, ResidentBlockTracker};

/// Publishes `worker`'s block count once a policy reads resident blocks.
fn track(
    resident_blocks: &mut Option<ResidentBlockTracker>,
    lookup: &LaneLookup,
    worker: WorkerWithDpRank,
) {
    if let Some(tracker) = resident_blocks {
        tracker.update(worker, lookup.block_count(worker));
    }
}

// ============================================================================
// SyncIndexer implementation for ConcurrentRadixTreeCompressed
// ============================================================================

impl SyncIndexer for ConcurrentRadixTreeCompressed {
    fn worker(
        &self,
        event_receiver: flume::Receiver<WorkerTask>,
        metrics: Option<Arc<KvIndexerMetrics>>,
    ) -> anyhow::Result<()> {
        self.worker_with_retention(event_receiver.into(), metrics)
    }

    fn worker_with_retention(
        &self,
        mut event_receiver: crate::WorkerTaskReceiver,
        metrics: Option<Arc<KvIndexerMetrics>>,
    ) -> anyhow::Result<()> {
        let mut lookup = LaneLookup::default();
        let counters = metrics.as_ref().map(|m| m.prebind());
        let mut approximate_lru = ApproximateLruLane::default();
        let mut resident_blocks = None;
        #[cfg(feature = "bench")]
        let mut observation = WorkerObservationState::default();

        while let Ok((task, ttl_store)) = event_receiver.recv_for_backend() {
            match task {
                WorkerTask::Event(event) => {
                    let kind = EventKind::of(&event.event.data);
                    let worker = WorkerWithDpRank::new(event.worker_id, event.event.dp_rank);
                    let result = self.apply_event(&mut lookup, event, counters.as_ref());
                    track(&mut resident_blocks, &lookup, worker);
                    let applied = result.is_ok();
                    if result.is_err() {
                        tracing::warn!("Failed to apply event: {:?}", result.as_ref().err());
                    }
                    if let Some(ref c) = counters {
                        c.inc(kind, result);
                    }
                    if let Some(store) = ttl_store {
                        store.complete(applied);
                    }
                }
                WorkerTask::EventWithAck { event, resp } => {
                    let kind = EventKind::of(&event.event.data);
                    let worker = WorkerWithDpRank::new(event.worker_id, event.event.dp_rank);
                    let result = self.apply_event(&mut lookup, event, counters.as_ref());
                    track(&mut resident_blocks, &lookup, worker);
                    let applied = result.is_ok();
                    if result.is_err() {
                        tracing::warn!("Failed to apply event: {:?}", result.as_ref().err());
                    }
                    if let Some(ref c) = counters {
                        c.inc(kind, result);
                    }
                    let _ = resp.send(applied);
                }
                WorkerTask::ApproximateLru(task) => {
                    approximate_lru.observe_task(&task);
                    let ApproximateLruTask {
                        command,
                        response,
                        fallback_prune_manager,
                        ..
                    } = task;
                    let result = approximate_lru.apply(command).and_then(|output| {
                        let crate::approximate_lru::ApproximateLruApplyOutput {
                            events,
                            reply,
                            ttl_update,
                        } = output;
                        for event in events {
                            let kind = EventKind::of(&event.event.data);
                            let worker =
                                WorkerWithDpRank::new(event.worker_id, event.event.dp_rank);
                            let applied = self.apply_event(&mut lookup, event, counters.as_ref());
                            track(&mut resident_blocks, &lookup, worker);
                            if let Some(ref counters) = counters {
                                counters.inc(kind, applied);
                            }
                            if applied.is_err() {
                                return Err(KvRouterError::IndexerDroppedRequest);
                            }
                        }
                        if let Some(update) = ttl_update {
                            let manager = fallback_prune_manager.as_ref().ok_or_else(|| {
                                KvRouterError::Unsupported(
                                    "approximate LRU TTL fallback requires a prune manager"
                                        .to_string(),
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
                #[cfg(feature = "bench")]
                WorkerTask::InstallObservation { writer, resp } => {
                    observation.install(writer, resp);
                }
                #[cfg(feature = "bench")]
                WorkerTask::ObservedEvent {
                    event,
                    correlation_id,
                } => {
                    let kind = EventKind::of(&event.event.data);
                    let worker = WorkerWithDpRank::new(event.worker_id, event.event.dp_rank);
                    let result = self.apply_event(&mut lookup, event, counters.as_ref());
                    track(&mut resident_blocks, &lookup, worker);
                    observation.record(correlation_id, result.is_ok());
                    if result.is_err() {
                        tracing::warn!("Failed to apply event: {:?}", result.as_ref().err());
                    }
                    if let Some(ref c) = counters {
                        c.inc(kind, result);
                    }
                }
                #[cfg(feature = "bench")]
                WorkerTask::SealObservation(resp) => observation.seal(resp),
                #[cfg(feature = "bench")]
                WorkerTask::HarvestObservation(resp) => observation.harvest(resp),
                WorkerTask::Anchor { worker, anchor } => {
                    if let Err(error) = self.apply_anchor(worker, anchor) {
                        tracing::warn!(?error, "Failed to apply anchor");
                    }
                }
                WorkerTask::RemoveWorker {
                    worker_id,
                    sweep_tree,
                    resp,
                } => {
                    approximate_lru.forget_worker(worker_id);
                    self.native_block_ids.remove_worker(worker_id);
                    self.erase_worker_coverage(
                        &mut lookup,
                        WorkerRemovalTarget::WorkerId(worker_id),
                        sweep_tree,
                    );
                    if let Some(tracker) = &mut resident_blocks {
                        tracker.remove(|worker| worker.worker_id == worker_id);
                    }
                    let _ = resp.send(());
                }
                WorkerTask::RemoveWorkerDpRank {
                    worker_id,
                    dp_rank,
                    sweep_tree,
                } => {
                    let rank = WorkerWithDpRank::new(worker_id, dp_rank);
                    approximate_lru.forget_rank(rank);
                    self.native_block_ids.remove_rank(rank);
                    self.erase_worker_coverage(
                        &mut lookup,
                        WorkerRemovalTarget::DpRank(rank),
                        sweep_tree,
                    );
                    if let Some(tracker) = &mut resident_blocks {
                        tracker.remove(|worker| worker == rank);
                    }
                }
                WorkerTask::DumpEvents(_sender) => {
                    let _ = _sender.send(Ok(Vec::new()));
                }
                WorkerTask::Stats(sender) => {
                    let stats = WorkerLookupStats::from_worker_block_counts(lookup.block_counts());
                    let _ = sender.send(stats);
                }
                WorkerTask::ContainsWorkerBlock {
                    worker,
                    block_hash,
                    resp,
                } => {
                    let resident = lookup.contains(worker, block_hash);
                    let _ = resp.send(resident);
                }
                WorkerTask::Flush(sender) => {
                    // A flush offers every dead leaf this lane queued for unlinking first.
                    self.drain_pending_unlinks(&mut lookup, None);
                    let _ = sender.send(());
                }
                WorkerTask::TrackResidentBlocks(counts) => {
                    resident_blocks =
                        Some(ResidentBlockTracker::new(counts, lookup.block_counts()));
                }
                WorkerTask::Terminate => {
                    break;
                }
            }
            // Dead leaves this lane queued are unlinked while it has nothing else to do, in
            // bounded drains, so a drain never holds up the next event for long.
            while !lookup.pending_unlinks.is_empty() && event_receiver.ready_for_maintenance()? {
                self.drain_pending_unlinks(&mut lookup, Some(IDLE_UNLINK_LIMIT));
            }
        }

        tracing::debug!("ConcurrentRadixTreeCompressed worker thread shutting down");
        Ok(())
    }

    fn find_matches(&self, sequence: &[LocalBlockHash], early_exit: bool) -> OverlapScores {
        self.find_matches_impl(sequence, early_exit)
    }

    fn apply_anchor(
        &self,
        worker: WorkerWithDpRank,
        anchor: AnchorTask,
    ) -> Result<(), KvCacheEventError> {
        let anchor_node = {
            let entry = self
                .anchor_nodes
                .entry(anchor.anchor_id)
                .or_insert_with(|| {
                    Arc::new(Node::from_anchor(
                        anchor.anchor_local_hash,
                        anchor.anchor_id,
                    ))
                });
            entry.clone()
        };

        anchor_node.promote_worker_to_full_edge(worker);
        Ok(())
    }

    fn find_matches_from_anchor(
        &self,
        anchor: AnchorRef,
        suffix: &[LocalBlockHash],
    ) -> Result<OverlapScores, KvRouterError> {
        let Some(anchor_node) = self
            .anchor_nodes
            .get(&anchor.anchor_id)
            .map(|entry| entry.clone())
        else {
            return Ok(OverlapScores::new());
        };
        let details = if suffix.len() <= MAX_NO_COPY_ANCHORED_SUFFIX_BLOCKS {
            self.find_details_from_seq(
                Some(anchor_node),
                AnchoredHashSequence {
                    head: anchor.anchor_local_hash,
                    tail: suffix,
                },
                false,
                false,
            )
        } else {
            let mut sequence = Vec::with_capacity(suffix.len() + 1);
            sequence.push(anchor.anchor_local_hash);
            sequence.extend_from_slice(suffix);
            self.find_details_from_seq(
                Some(anchor_node),
                SliceHashSequence(&sequence),
                false,
                false,
            )
        };
        let mut scores = details.overlap_scores;
        let depth_adjustment = anchor.anchor_depth.saturating_sub(1) as u32;
        if depth_adjustment > 0 {
            for score in scores.scores.values_mut() {
                *score += depth_adjustment;
            }
        }
        Ok(scores)
    }

    fn background_maintenance_interval(&self) -> Option<std::time::Duration> {
        self.sweep_schedule.tick
    }

    fn run_background_maintenance(&self) {
        self.sweep_if_due();
    }

    fn timing_report(&self) -> String {
        #[cfg(not(feature = "bench"))]
        {
            String::new()
        }

        #[cfg(feature = "bench")]
        {
            let node_splits = self.bench_metrics.node_splits.load(Ordering::Relaxed);
            let lookup_repair_scans = self
                .bench_metrics
                .lookup_repair_scans
                .load(Ordering::Relaxed);
            let lookup_repair_entries = self
                .bench_metrics
                .lookup_repair_entries
                .load(Ordering::Relaxed);
            format!(
                "ConcurrentRadixTreeCompressed bench metrics:\n  \
                 node splits = {node_splits}\n  \
                 lookup repair scans = {lookup_repair_scans}\n  \
                 lookup repair entries = {lookup_repair_entries}"
            )
        }
    }

    fn dump_events(&self) -> Option<Vec<RouterEvent>> {
        // NOTE: A live CRTC dump is intentionally not a consistent cut. Thread-pool markers
        // drain earlier commands, but mutation lanes may resume while this traversal samples
        // nodes independently. Core CRTC recovery does not use this diagnostic/parity surface;
        // do not add a global mutation gate solely to strengthen its snapshot semantics.
        Some(self.dump_tree_as_events())
    }
}

impl AnchorCapableSyncIndexer for ConcurrentRadixTreeCompressed {}
