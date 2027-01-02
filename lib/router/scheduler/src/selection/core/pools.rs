// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Read-only comparison of prefill partitions. Only the winning partition is admitted.

use super::*;
use crate::selector::{WorkerCapacityExt, worker_selection_request};
use crate::types::SchedulingRequest;
use dynamo_worker_selection::host::{WorkerSelectionPolicyHostExt, WorkerSelectionRequestHostExt};
use dynamo_worker_selection::{
    CandidateData, CandidateRank, CandidateRowSource, RankVisitor, WorkerCapacity, WorkerInputs,
    WorkerLoadInput,
};
use dynamo_worker_selection::{PreparedRows, host::CallerHints};

/// One partition's read-only lookup. Only the winner carries it into dispatch.
pub struct PrefillLookup {
    entry: Arc<SelectionEntry>,
    inputs: run::PreparedSelectionInputs,
    pub(super) timing: LookupTimings,
    track_blocks: bool,
}

struct Comparison {
    started: Instant,
    lookup: std::cell::RefCell<Option<Box<PrefillLookup>>>,
}

tokio::task_local! {
    static COMPARISON: Comparison;
}

impl PrefillLookup {
    /// Scope the comparison to prefill admission, including a fallback without a winner.
    pub async fn dispatch_comparison<F: Future>(
        started: Instant,
        lookup: Option<Box<Self>>,
        dispatch: F,
    ) -> F::Output {
        let comparison = Comparison {
            started,
            lookup: std::cell::RefCell::new(lookup),
        };
        COMPARISON.scope(comparison, dispatch).await
    }

    pub fn comparison_started() -> Option<Instant> {
        COMPARISON.try_with(|comparison| comparison.started).ok()
    }

    pub(super) fn take(
        entry: &SelectionEntry,
        hashes: &[LocalBlockHash],
        tokens: usize,
    ) -> Option<(run::PreparedSelectionInputs, LookupTimings)> {
        // Partition keys and worker IDs can coincide across embedded routers.
        let saved = COMPARISON
            .try_with(|comparison| {
                comparison.lookup.borrow_mut().take_if(|saved| {
                    std::ptr::eq(saved.entry.as_ref(), entry)
                        && saved.inputs.isl_tokens == tokens
                        && saved.inputs.block_hashes == hashes
                })
            })
            .ok()??;
        Some((saved.inputs, saved.timing))
    }
}

impl SelectionCore {
    /// Look up one ordinary token prompt without touching admission or the picker.
    pub async fn prefill_pool(
        &self,
        key: &RoutingPartitionId,
        prompt: PromptView<'_>,
        track_blocks: bool,
    ) -> Option<PrefillLookup> {
        let entry = self.ready_entry(key).ok()?;
        if self.host.cache.shared.is_some()
            || entry.responsibilities.commit_kv_copy
            || entry.hint_capable_workers.load(Ordering::Relaxed)
        {
            return None;
        }
        let mut timing = None;
        let inputs = self
            .prepare_selection_inputs(
                &entry,
                &prompt,
                track_blocks.then_some(self.config.assume_kv_reuse),
                true,
                false,
                false,
                &mut timing,
            )
            .await
            .ok()?;
        Some(PrefillLookup {
            entry,
            inputs,
            timing: timing?,
            track_blocks,
        })
    }
}

impl PrefillLookup {
    /// Compare only after every index has answered. No queue or booking is involved.
    pub fn choose(
        mut pools: Vec<Self>,
        request_id: &str,
        policy: &WorkerSelectionPolicy,
    ) -> Option<(usize, Box<Self>)> {
        let first = pools.first()?;
        let block_size = first.entry.block_size;
        let lookahead = first.entry.lookahead_tokens;
        let tokens = first.inputs.isl_tokens;
        let mut groups = Vec::with_capacity(pools.len());
        // All supported groups use the same unbound request and prefill tracking.
        let mut request = SchedulingRequest {
            mode: ScheduleMode::TrackedWithLifecycle {
                request_id: request_id.to_owned(),
            },
            isl_tokens: tokens,
            caller_hints: CallerHints::NONE,
            track_prefill_tokens: true,
            token_seq: None,
            overlap: Default::default(),
            affinity_target: None,
            pinned_worker: None,
            allowed_worker_ids: None,
            routing_constraints: Default::default(),
            router_config_override: None,
            policy_class: None,
            session_context: None,
            kv_transfer_candidates: None,
            retain_kv_transfer_chain: false,
            shared_cache_hits: None,
            worker_loads: Default::default(),
            resp_tx: None,
        };
        let mut tier_matches = false;
        for pool in &mut pools {
            if pool.entry.block_size != block_size
                || pool.entry.lookahead_tokens != lookahead
                || pool.inputs.isl_tokens != tokens
            {
                return None;
            }
            let inputs = &mut pool.inputs;
            request.token_seq = pool
                .track_blocks
                .then(|| std::mem::take(&mut inputs.sequence_hashes));
            std::mem::swap(&mut request.overlap, &mut inputs.overlap);
            tier_matches |= request.has_tier_matches();
            let rows = pool.entry.scheduler.pool_rows(&request)?;
            std::mem::swap(&mut request.overlap, &mut inputs.overlap);
            if !policy.accepts_prepared(&rows) {
                return None;
            }
            groups.push((pool.entry.as_ref(), rows));
        }
        let request =
            worker_selection_request(&request, block_size, None).with_tier_matches(tier_matches);
        let pick = policy
            .select_rows(&request, &CombinedRows(groups), None, None)
            .ok()?;
        let owner = pick.worker.worker_id as usize;
        Some((owner, Box::new(pools.swap_remove(owner))))
    }
}

// The built-in policy sees a temporary (pool, row) key. Never pass this to admission.
struct CombinedRows<'a>(Vec<(&'a SelectionEntry, PreparedRows)>);
struct Rank<'a>(WorkerWithDpRank, &'a CandidateData, &'a SelectionEntry);

impl CombinedRows<'_> {
    fn rank(&self, key: WorkerWithDpRank) -> Rank<'_> {
        let (entry, candidates) = &self.0[key.worker_id as usize];
        Rank(key, &candidates.rows()[key.dp_rank as usize], entry)
    }
}

impl CandidateRank for Rank<'_> {
    fn worker(&self) -> WorkerWithDpRank {
        self.0
    }

    fn capacity(&self) -> WorkerCapacity {
        self.2
            .workers_tx
            .borrow()
            .get(&self.1.worker.worker_id)
            .map_or_else(WorkerCapacity::default, WorkerCapacity::of)
    }

    fn row(&self, inputs: WorkerInputs) -> CandidateData {
        let row = self.1;
        CandidateData {
            worker: self.worker(),
            inputs,
            raw_cached_tokens: row.raw_cached_tokens,
            cache: row.cache,
            load: row.load,
            transfer: None,
            preferred_taint_multiplier: row.preferred_taint_multiplier,
            dp_size: row.dp_size,
        }
    }
}

impl CandidateRowSource for CombinedRows<'_> {
    fn visit_ranks<V: RankVisitor>(&self, visitor: &mut V) {
        for (pool, (_, candidates)) in self.0.iter().enumerate() {
            for row in 0..candidates.rows().len() {
                let key = WorkerWithDpRank::new(pool as u64, row as u32);
                if visitor.visit(&self.rank(key)) {
                    return;
                }
            }
        }
    }

    fn capacity(&self, worker: WorkerWithDpRank) -> WorkerCapacity {
        self.rank(worker).capacity()
    }

    fn load(&self, worker: WorkerWithDpRank) -> WorkerLoadInput {
        self.rank(worker).1.load
    }
}
