// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Read-only partition queries: loads, potential loads and overlap scores.

use super::*;
use dynamo_kv_indexer::max_reusable_blocks;

impl SelectionCore {
    /// The initialized partitions the filters select, ordered by model name and routing
    /// group: the rows of [`Self::loads`] and [`Self::inspect_loads`].
    fn load_partitions(
        &self,
        model_name: Option<&str>,
        routing_group: Option<&str>,
    ) -> Vec<Arc<SelectionEntry>> {
        let mut entries = self.initialized_entries();
        entries.retain(|entry| {
            model_name.is_none_or(|model_name| entry.key.model_name == model_name)
                && routing_group
                    .is_none_or(|routing_group| entry.key.routing_group == routing_group)
        });
        entries.sort_by(|a, b| {
            (&a.key.model_name, &a.key.routing_group)
                .cmp(&(&b.key.model_name, &b.key.routing_group))
        });
        entries
    }

    pub fn loads(
        &self,
        model_name: Option<&str>,
        routing_group: Option<&str>,
    ) -> Vec<ModelLoadResponse> {
        self.load_partitions(model_name, routing_group)
            .into_iter()
            .map(|entry| ModelLoadResponse {
                model_name: entry.key.model_name.clone(),
                routing_group: entry.key.routing_group.clone(),
                loads: entry
                    .scheduler
                    .get_potential_loads(None, 0, Default::default(), false),
                pending_count: entry.scheduler.pending_count(),
                pending_isl_tokens: entry.scheduler.pending_isl_tokens(),
            })
            .collect()
    }

    /// [`Self::loads`] for an inspection endpoint: adds each worker's oldest request age and
    /// the partition's expired-request count.
    ///
    /// The age scans the active requests of every worker that has one, under that worker's
    /// lock. Call this to answer an inspection request, not from a periodic publisher, and
    /// not on an async worker thread: an async handler runs it with `spawn_blocking`.
    pub fn inspect_loads(
        &self,
        model_name: Option<&str>,
        routing_group: Option<&str>,
    ) -> Vec<ModelLoadInspection> {
        let now = tokio::time::Instant::now();
        self.load_partitions(model_name, routing_group)
            .into_iter()
            .map(|entry| {
                let loads = entry
                    .scheduler
                    .get_potential_loads(None, 0, Default::default(), false)
                    .into_iter()
                    .map(|load| WorkerLoadInspection {
                        // A worker with no request has no age: skip its lock.
                        oldest_request_age_secs: (load.active_requests > 0)
                            .then(|| WorkerWithDpRank::new(load.worker_id, load.dp_rank))
                            .and_then(|worker| entry.scheduler.oldest_request_age(worker, now))
                            .map(|age| age.as_secs()),
                        load,
                    })
                    .collect();
                ModelLoadInspection {
                    model_name: entry.key.model_name.clone(),
                    routing_group: entry.key.routing_group.clone(),
                    loads,
                    pending_count: entry.scheduler.pending_count(),
                    pending_isl_tokens: entry.scheduler.pending_isl_tokens(),
                    expired_requests: entry.scheduler.expired_requests(),
                }
            })
            .collect()
    }

    pub async fn potential_loads(
        &self,
        req: PotentialLoadsRequest,
    ) -> Result<Vec<PotentialLoad>, SelectionError> {
        let key = RoutingPartitionId::new(req.model_name.clone(), req.routing_group.clone());
        let entry = self.ready_entry(&key)?;
        let prepared = self
            .prepare_selection_inputs(
                &entry,
                &req.prompt.view(),
                None,
                Some(
                    self.config
                        .assume_kv_reuse(req.router_config_override.as_ref()),
                ),
                true,
                false,
                false,
                &mut None,
            )
            .await?;
        let track_prefill_tokens = req
            .router_config_override
            .as_ref()
            .and_then(|cfg| cfg.track_prefill_tokens)
            .unwrap_or(self.config.track_prefill_tokens);
        Ok(entry.scheduler.get_potential_loads(
            Some(prepared.sequence_hashes),
            prepared.isl_tokens,
            prepared.overlap.effective_cached_tokens,
            track_prefill_tokens,
        ))
    }

    pub async fn overlap_scores(
        &self,
        req: OverlapScoresRequest,
    ) -> Result<OverlapScoresResponse, SelectionError> {
        let key = RoutingPartitionId::new(req.model_name.clone(), req.routing_group.clone());
        let entry = self.ready_entry(&key)?;
        let prompt = req.prompt.view();
        let max_reusable_blocks = prompt
            .routing_tokens_and_mm_infos()
            .map(|(tokens, _)| tokens.len())
            .or(prompt.isl_tokens)
            .map(|tokens| max_reusable_blocks(tokens, entry.block_size));
        let block_hashes = req
            .prompt
            .view()
            .block_hashes_for_indexer(entry.block_size, entry.lookahead_tokens)?;
        let num_blocks = block_hashes.len();
        let tiered = entry
            .indexer
            .find_tiered_matches_with_limit(
                block_hashes,
                LowerTierQueryOptions::default(),
                max_reusable_blocks,
            )
            .await
            .map_err(|error| SelectionError::Internal(error.to_string()))?;
        let schedulable_workers = self.schedulable_worker_ranks(&key);
        Ok(OverlapAnalysis::new(
            &CacheHitWeights::from(&self.config.selection),
            entry.block_size,
            &tiered,
        )
        .scores_response(num_blocks, schedulable_workers, false, None, None))
    }

    fn schedulable_worker_ranks(&self, key: &RoutingPartitionId) -> Vec<WorkerWithDpRank> {
        let configs = self.catalog.scheduler_configs_for_key(key);
        let mut workers = Vec::new();
        for (worker_id, config) in configs {
            let start = config.data_parallel_start_rank;
            let end = start.saturating_add(config.data_parallel_size);
            for dp_rank in start..end {
                workers.push(WorkerWithDpRank::new(worker_id, dp_rank));
            }
        }
        workers
    }
}
