// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The optional overlap refresh of a request that waited in the queue. The request stays
//! queued while another task reads its scores again, and the drain waits for that to end.

use super::*;
use dynamo_kv_indexer::max_reusable_blocks;

/// Where a queued request's overlap scores stand. Only the actor touches it.
pub(super) enum HeadRefresh {
    /// The queue does not refresh this request: it has no refresher or no block hashes.
    Never,
    /// Scored when the request was enqueued, from these block hashes.
    Queued(Vec<LocalBlockHash>),
    /// A refresh was started. Its task sends the outcome here. The scores are those the
    /// request's refresh before left untaken: they stay here, off the task, so the request
    /// keeps them however this refresh ends.
    Running(
        oneshot::Receiver<Box<RefreshOutcome>>,
        Option<Box<RefreshedOverlap>>,
    ),
    /// A refresh ended.
    Scored(Box<RefreshOutcome>),
    /// A refresh task ended without an outcome and took the block hashes with it. The
    /// request keeps these scores, of its refresh before, and is not refreshed again.
    Kept(Box<RefreshedOverlap>),
}

/// How a refresh ended.
pub(super) struct RefreshOutcome {
    block_hashes: Vec<LocalBlockHash>,
    /// Refreshed scores the request has not taken yet: this refresh's, or those of the one
    /// before when this one failed or timed out. `None` when no refresh read any: the request
    /// keeps its queued scores.
    scores: Option<RefreshedOverlap>,
    /// When the refresh ended. The scores age from here.
    ended_at: Instant,
}

impl HeadRefresh {
    pub(super) fn new(block_hashes: Option<Vec<LocalBlockHash>>) -> Self {
        block_hashes.map_or(Self::Never, Self::Queued)
    }

    /// The refreshed scores for a request that leaves the queue, if a refresh left any.
    pub(super) fn take_scores(&mut self) -> Option<RefreshedOverlap> {
        match std::mem::replace(self, Self::Never) {
            Self::Scored(outcome) => outcome.scores,
            Self::Kept(scores) => Some(*scores),
            _ => None,
        }
    }

    pub(super) fn scores(&self) -> Option<&RefreshedOverlap> {
        match self {
            Self::Scored(outcome) => outcome.scores.as_ref(),
            Self::Kept(scores) => Some(scores),
            _ => None,
        }
    }
}

/// Refreshes the overlap scores of a head that waited past the threshold, before it leaves
/// the queue.
pub(super) struct HeadRefresher {
    refresher: Arc<dyn OverlapScoresRefresh>,
    /// Scores this old are read again before the request dispatches.
    after: Duration,
    /// The actor's wake channel, which a refresh that ends notifies.
    wake: Arc<CapacityUpdates>,
    /// The engine's block size, for the reusable-block limit a refresh carries.
    block_size: u32,
    /// Whether a refresh was started and the actor has not yet seen it end. One runs at a
    /// time, and the drain waits for it, as it did when the actor awaited the refresh: no
    /// queued request dispatches meanwhile. The pick is made again when the refresh ends,
    /// so a request that arrived meanwhile and outranks the head goes before it.
    is_running: Cell<bool>,
}

/// Records a refresh task's end on the wake channel, however the task ends. A refresher that
/// panics must not leave the drain waiting.
struct RefreshEnded(Arc<CapacityUpdates>);

impl Drop for RefreshEnded {
    fn drop(&mut self) {
        self.0.record_refresh_end();
    }
}

impl HeadRefresher {
    pub(super) fn new(
        refresher: Arc<dyn OverlapScoresRefresh>,
        after: Duration,
        wake: Arc<CapacityUpdates>,
        block_size: u32,
    ) -> Self {
        Self {
            refresher,
            after,
            wake,
            block_size,
            is_running: Cell::new(false),
        }
    }

    pub(super) fn is_running(&self) -> bool {
        self.is_running.get()
    }

    /// The actor saw the running refresh end: the drain resumes.
    pub(super) fn settle(&self) {
        self.is_running.set(false);
    }

    /// Whether the head DRR chose stays queued for a refresh. A head whose scores are at
    /// least the threshold old starts one here and stays. `refresh_ended` says a refresh
    /// ended in this turn: a head that takes its result now goes, whatever the threshold.
    pub(super) fn holds(&self, queued: &QueuedRequest, now: Instant, refresh_ended: bool) -> bool {
        // Younger than the threshold: no refresh can have started, so skip the borrow.
        if now.saturating_duration_since(queued.enqueue_at) < self.after {
            return false;
        }
        let mut refresh = queued.refresh.borrow_mut();
        if let HeadRefresh::Running(outcome, earlier) = &mut *refresh {
            match outcome.try_recv() {
                Ok(mut outcome) => {
                    // A refresh without scores leaves those of the refresh before.
                    if outcome.scores.is_none() {
                        outcome.scores = earlier.take().map(|scores| *scores);
                    }
                    *refresh = HeadRefresh::Scored(outcome);
                    if refresh_ended {
                        return false;
                    }
                }
                // The drain waits for a running refresh, so its head is not chosen meanwhile.
                Err(oneshot::error::TryRecvError::Empty) => return true,
                // The task ended without an outcome, so the request keeps the scores it has.
                Err(oneshot::error::TryRecvError::Closed) => {
                    let kept = earlier.take();
                    *refresh = kept.map_or(HeadRefresh::Never, HeadRefresh::Kept);
                }
            }
        }
        let read_at = match &*refresh {
            HeadRefresh::Queued(_) => queued.enqueue_at,
            HeadRefresh::Scored(outcome) => outcome.ended_at,
            HeadRefresh::Never | HeadRefresh::Running(..) | HeadRefresh::Kept(_) => return false,
        };
        if now.saturating_duration_since(read_at) < self.after {
            return false;
        }
        let (block_hashes, earlier) = match std::mem::replace(&mut *refresh, HeadRefresh::Never) {
            HeadRefresh::Queued(block_hashes) => (block_hashes, None),
            HeadRefresh::Scored(outcome) => (outcome.block_hashes, outcome.scores.map(Box::new)),
            other => {
                *refresh = other;
                return false;
            }
        };
        *refresh = HeadRefresh::Running(self.start(&queued.request, block_hashes), earlier);
        true
    }

    /// Reads the request's scores again on a task of its own, bounded by
    /// [`OVERLAP_REFRESH_TIMEOUT`] counted from here. The task drops the refresh if the
    /// request leaves the queue first.
    fn start(
        &self,
        request: &SchedulingRequest,
        block_hashes: Vec<LocalBlockHash>,
    ) -> oneshot::Receiver<Box<RefreshOutcome>> {
        let (outcome_tx, outcome_rx) = oneshot::channel();
        let refresher = Arc::clone(&self.refresher);
        let retain_kv_transfer_chain = request.retain_kv_transfer_chain;
        // The limit caps hybrid workers, as it did when the request was first scored.
        let reusable_limit = max_reusable_blocks(request.isl_tokens, self.block_size);
        // Copied only when the event below can fire.
        let request_id = tracing::enabled!(tracing::Level::DEBUG)
            .then(|| request.mode.request_id().map(str::to_owned))
            .flatten();
        self.is_running.set(true);
        let ended = RefreshEnded(Arc::clone(&self.wake));
        // The drain waits from now, so the bound counts from now, not from the task's first
        // poll.
        let deadline = Instant::now() + OVERLAP_REFRESH_TIMEOUT;
        tokio::spawn(async move {
            // Declared before the sender, so it drops after it even when the refresh panics:
            // the actor it wakes finds the outcome, or the channel closed.
            let _ended = ended;
            let mut outcome_tx = outcome_tx;
            let refreshed = tokio::select! {
                refreshed = tokio::time::timeout_at(
                    deadline,
                    refresher.refresh_with_limit(
                        &block_hashes,
                        retain_kv_transfer_chain,
                        Some(reusable_limit),
                    ),
                ) => refreshed,
                _ = outcome_tx.closed() => return,
            };
            let timed_out = refreshed.is_err();
            let scores = refreshed.ok().flatten();
            if scores.is_none() {
                tracing::debug!(
                    request_id = request_id.as_deref().unwrap_or("unknown"),
                    timed_out,
                    "overlap refresh ended without scores"
                );
            }
            let _ = outcome_tx.send(Box::new(RefreshOutcome {
                block_hashes,
                scores,
                ended_at: Instant::now(),
            }));
        });
        outcome_rx
    }
}
