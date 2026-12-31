// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The worker pools a request classifier reads through `RequestClassifierContext::pool`, built
//! on each read from state the host already keeps.

use std::sync::{Arc, OnceLock};

use dynamo_admission::PoolWorker;
use dynamo_router_protocol::worker::WorkerWithDpRank;
use dynamo_state_sync::indexer::Indexer;
use dynamo_state_sync::load::KvWorkerMonitor;
use dynamo_state_sync::runtime_configs::RuntimeConfigWatch;

use crate::KvRouter;

/// Where the figures of one pool come from.
#[derive(Clone)]
pub(crate) struct PoolSource {
    configs: RuntimeConfigWatch,
    /// Set when the pool's routing host is built with a load monitor.
    monitor: Arc<OnceLock<KvWorkerMonitor>>,
    /// `None` without a KV router, which keeps the index.
    indexer: Option<Indexer>,
    /// `None` without a KV router, which knows it.
    block_size: Option<u32>,
}

impl PoolSource {
    pub(crate) fn new(
        configs: RuntimeConfigWatch,
        monitor: Arc<OnceLock<KvWorkerMonitor>>,
        indexer: Option<Indexer>,
        block_size: Option<u32>,
    ) -> Self {
        Self {
            configs,
            monitor,
            indexer,
            block_size,
        }
    }

    pub(crate) fn configs(&self) -> &RuntimeConfigWatch {
        &self.configs
    }

    pub(crate) fn read(&self) -> Vec<PoolWorker> {
        let monitor = self.monitor.get();
        let owned = self
            .indexer
            .as_ref()
            .and_then(Indexer::cache_owner_block_counts);
        self.rows(
            |worker| monitor?.kv_used_blocks(worker),
            |worker| owned.as_ref()?.get(worker),
        )
    }

    fn rows(
        &self,
        used_kv_blocks: impl Fn(WorkerWithDpRank) -> Option<u64>,
        cache_owner_blocks: impl Fn(WorkerWithDpRank) -> Option<u64>,
    ) -> Vec<PoolWorker> {
        let configs = self.configs.borrow();
        KvRouter::worker_infos_from_configs(&configs)
            .into_iter()
            .map(|info| {
                let config = configs.get(&info.worker().worker_id);
                // Some engines report 0 for a length they do not know.
                let context_length = config.and_then(|config| config.context_length);
                PoolWorker::new(info)
                    .with_block_size(self.block_size)
                    .with_context_length(context_length.filter(|&tokens| tokens > 0))
                    .with_used_kv_blocks(used_kv_blocks(info.worker()))
                    .with_cache_owner_blocks(cache_owner_blocks(info.worker()))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use dynamo_kv_router::plugins::experimental::resident_blocks::CacheOwnerCapacity;
    use dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig;

    use super::*;

    #[test]
    fn a_row_has_the_ranks_capacity_and_its_use_and_follows_registration() {
        let (workers, configs) = tokio::sync::watch::channel(HashMap::from([(
            7,
            ModelRuntimeConfig {
                context_length: Some(131_072),
                total_kv_blocks: Some(100),
                max_num_seqs: Some(32),
                cache_owner_capacity_blocks: Some(400),
                data_parallel_size: 2,
                ..Default::default()
            },
        )]));
        let source = PoolSource::new(configs, Arc::default(), None, Some(64));
        // Rank 1 has not reported, and a load for a worker that left names no row.
        let read = || {
            let use_of =
                |blocks| move |worker| (worker != WorkerWithDpRank::new(7, 1)).then_some(blocks);
            source.rows(use_of(60), use_of(250))
        };
        let rows = read();
        assert_eq!(rows.len(), 2);
        for (dp_rank, row) in rows.iter().enumerate() {
            let info = row.info();
            assert_eq!(info.worker(), WorkerWithDpRank::new(7, dp_rank as u32));
            assert_eq!(info.total_kv_blocks(), Some(100));
            assert_eq!(info.max_num_seqs(), Some(32));
            assert_eq!(info.cache_owner_capacity_blocks(), Some(400));
            assert_eq!(row.block_size(), Some(64));
            assert_eq!(row.context_length(), Some(131_072));
        }
        assert_eq!(rows[0].used_kv_blocks(), Some(60));
        assert_eq!(rows[0].cache_owner_blocks(), Some(250));
        assert_eq!(rows[1].used_kv_blocks(), None);
        assert_eq!(rows[1].cache_owner_blocks(), None);

        workers.send_modify(|workers| {
            for config in workers.values_mut() {
                config.context_length = Some(0);
            }
        });
        assert!(read().iter().all(|row| row.context_length().is_none()));

        workers.send(HashMap::new()).unwrap();
        assert!(read().is_empty());
    }
}
