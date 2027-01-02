// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::replay::default_selector::DefaultWorkerSelector;
use anyhow::Context;
use dynamo_worker_selection::host::SelectionConfig;
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

use crate::common::protocols::{DirectRequest, MockerConfig};
use crate::loadgen::ReplayRequestHashes;
use dynamo_kv_hints::{
    KvHintTransferWorkerMetadata, WorkerKvTransferKeys, WorkerKvTransferKeysCache,
};
use dynamo_kv_indexer::host::RouterHintSourceMetadata;
use dynamo_kv_router::config::KvRouterConfig;
use dynamo_kv_router::plugins::RouterPluginRegistry;
use dynamo_kv_router::plugins::host::RouterPluginRegistryHostExt;
use dynamo_kv_router::plugins::worker_selection::WorkerInputs;
use dynamo_router_protocol::WorkerType;
use dynamo_router_protocol::identity::{
    CacheOwnerId, CacheSemanticsId, ClusterId, IdentitySource, IndexerDomainId, PoolId,
    RoutingPartitionRef, RoutingScopeId, StableDpSlotId,
};
use dynamo_router_protocol::worker::DEFAULT_MAX_BATCHED_TOKENS;
use dynamo_router_protocol::worker::{DpRank, WorkerId, WorkerWithDpRank};
use dynamo_scheduler::host::{LocalScheduler, WorkerConfigLike, WorkerKvTransferKeysExt};
use dynamo_slot_tracker::host::{
    ActiveSequenceEvent, ActiveSequencesMultiWorker, LocalWorkerLoad, SchedulerLoadSnapshot,
    SequencePublisher,
};

/// The cache salt a replay router places the request under. An empty salt is
/// no salt, as in the engine.
pub(super) fn request_cache_salt(request: &DirectRequest) -> Option<&str> {
    request
        .cache_salt
        .as_deref()
        .filter(|salt| !salt.is_empty())
}

/// A salted prompt's block identities. The engine hashes it in AISim's cache
/// namespace and its KV events carry those hashes, so a router looks the
/// request up by the same contract: the block seed behind
/// `BlockHashOptions::cache_namespace` is a different one.
pub(super) fn salted_request_hashes(
    tokens: &[u32],
    block_size: u32,
    cache_salt: &str,
) -> ReplayRequestHashes {
    ReplayRequestHashes::from_tokens_with_cache_salt(tokens, block_size, Some(cache_salt))
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ReplayNoopPublisher;

impl SequencePublisher for ReplayNoopPublisher {
    fn enqueue_event(&self, _event: ActiveSequenceEvent) -> anyhow::Result<()> {
        Ok(())
    }

    fn publish_scheduler_load(&self, _load: SchedulerLoadSnapshot) {}

    fn observe_load(&self, _: &WorkerWithDpRank, _: &str, _: LocalWorkerLoad) {}
}

/// KV fetch hints pair only workers of one type; a replay router serves one pool.
/// Replay workers report no `kv_transfer_domain` or `topology_domains`, so
/// production's island rules never apply offline: replay is one transfer island.
const ROUTER_HINT_WORKER_TYPE: &str = "replay";
/// Marks a rank as a KV fetch source; replay never dials it.
const ROUTER_HINT_ENDPOINT: &str = "aisim-replay://worker";

/// The cache owner of a rank's KVCR-owned memory and disk. Replay has one pool, and a rank
/// keeps its KVCR store for as long as it exists, so the rank itself is the stable slot.
pub(in crate::replay) fn replay_cache_owner(worker: WorkerWithDpRank) -> CacheOwnerId {
    let mut slot = [0; 16];
    slot[..8].copy_from_slice(&worker.worker_id.to_be_bytes());
    slot[8..12].copy_from_slice(&worker.dp_rank.to_be_bytes());
    CacheOwnerId::new(
        PoolId::new(
            IndexerDomainId::new(
                CacheSemanticsId::new([0; 16], IdentitySource::Explicit),
                RoutingScopeId::new([0; 16], IdentitySource::Explicit),
            ),
            ClusterId::new(0),
        ),
        StableDpSlotId::new(slot, IdentitySource::Explicit),
    )
}

pub(super) fn replay_cache_owner_hint_source() -> RouterHintSourceMetadata {
    RouterHintSourceMetadata {
        source_control_endpoint: ROUTER_HINT_ENDPOINT.to_string(),
        worker_type: ROUTER_HINT_WORKER_TYPE.to_string(),
        topology_domains: HashMap::new(),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct ReplayWorkerConfig {
    pub(super) max_num_batched_tokens: u64,
    pub(super) total_kv_blocks: u64,
    pub(super) max_num_seqs: Option<u64>,
    pub(super) data_parallel_start_rank: u32,
    pub(super) data_parallel_size: u32,
    hint_capable: bool,
    /// Whether each rank's KVCR store (`kvcr.local_g2`) is a cache owner. As a live worker
    /// behind a KV state agent, the worker then takes hints and publishes no source endpoint.
    cache_owned: bool,
    /// Derived from the fields above on first use.
    kv_transfer_keys: WorkerKvTransferKeysCache,
}

impl ReplayWorkerConfig {
    /// A worker with these limits that does or does not take KV fetch hints. One that
    /// does is also their source, unless its ranks have cache owners.
    pub(super) fn with_router_hint(&self, router_hint: bool) -> Self {
        Self {
            hint_capable: router_hint,
            kv_transfer_keys: WorkerKvTransferKeysCache::default(),
            ..*self
        }
    }

    pub(super) fn is_cache_owned(&self) -> bool {
        self.cache_owned
    }

    pub(super) fn is_hint_capable(&self) -> bool {
        self.hint_capable
    }
}

impl WorkerConfigLike for ReplayWorkerConfig {
    fn data_parallel_start_rank(&self) -> u32 {
        self.data_parallel_start_rank
    }

    fn data_parallel_size(&self) -> u32 {
        self.data_parallel_size
    }

    fn max_num_batched_tokens(&self) -> Option<u64> {
        Some(self.max_num_batched_tokens)
    }

    fn total_kv_blocks(&self) -> Option<u64> {
        Some(self.total_kv_blocks)
    }

    fn max_num_seqs(&self) -> Option<u64> {
        self.max_num_seqs
    }

    fn kv_hint_transfer_metadata_for_dp_rank(
        &self,
        dp_rank: DpRank,
    ) -> Option<KvHintTransferWorkerMetadata<'_>> {
        let rank = dp_rank.checked_sub(self.data_parallel_start_rank)?;
        if !self.hint_capable || rank >= self.data_parallel_size {
            return None;
        }
        Some(KvHintTransferWorkerMetadata {
            worker_type: ROUTER_HINT_WORKER_TYPE,
            source_control_endpoint: (!self.cache_owned).then_some(ROUTER_HINT_ENDPOINT),
        })
    }

    fn kv_transfer_keys(&self) -> Cow<'_, WorkerKvTransferKeys> {
        Cow::Borrowed(
            self.kv_transfer_keys
                .get_or_init(|| WorkerKvTransferKeys::of(self)),
        )
    }
}

pub(super) type ReplayScheduler =
    LocalScheduler<ReplayNoopPublisher, ReplayWorkerConfig, DefaultWorkerSelector>;

pub(in crate::replay) fn replay_worker_config(args: &MockerConfig) -> ReplayWorkerConfig {
    ReplayWorkerConfig {
        max_num_batched_tokens: if args.max_num_batched_tokens == usize::MAX {
            DEFAULT_MAX_BATCHED_TOKENS
        } else {
            args.max_num_batched_tokens as u64
        },
        total_kv_blocks: args.num_gpu_blocks as u64,
        max_num_seqs: (args.max_num_seqs != usize::MAX).then_some(args.max_num_seqs as u64),
        data_parallel_start_rank: 0,
        data_parallel_size: args.dp_size.max(1),
        hint_capable: false,
        // AISim publishes cache-owner events for exactly these ranks.
        cache_owned: (args.engine.kvcr.as_ref()).is_some_and(|kvcr| kvcr.local_g2.is_some()),
        kv_transfer_keys: WorkerKvTransferKeysCache::default(),
    }
}

pub(super) fn replay_workers_with_configs(
    args: &MockerConfig,
    num_workers: usize,
) -> HashMap<WorkerId, ReplayWorkerConfig> {
    let worker_config = replay_worker_config(args);
    (0..num_workers)
        .map(|worker_idx| (worker_idx as WorkerId, worker_config.clone()))
        .collect()
}

pub(super) fn replay_slots(
    args: &MockerConfig,
    workers_with_configs: &HashMap<WorkerId, ReplayWorkerConfig>,
) -> Arc<ActiveSequencesMultiWorker<ReplayNoopPublisher>> {
    let dp_range = workers_with_configs
        .iter()
        .map(|(&worker_id, config)| {
            (
                worker_id,
                (config.data_parallel_start_rank, config.data_parallel_size),
            )
        })
        .collect();
    // NOTE: Offline replay must retire requests through explicit lifecycle events. Wall-clock
    // expiry is a live-router cleanup heuristic and must not observe simulator CPU time: a
    // healthy replay may spend minutes of wall time advancing seconds of virtual time. Keep
    // expiry disabled here until replay has a liveness-aware definition of a stale request; do
    // not mask replay dead ends by expiring requests that are still live in virtual time.
    Arc::new(ActiveSequencesMultiWorker::new_without_expiry(
        ReplayNoopPublisher,
        args.block_size,
        dp_range,
        false,
        0,
        "replay",
    ))
}

pub(super) fn replay_selector(config: &KvRouterConfig) -> anyhow::Result<DefaultWorkerSelector> {
    replay_selector_with_seed(config, WorkerType::Aggregated, None, None)
}

/// The selector of one replay worker pool. A worker-selection policy that `config` selects for
/// `worker_type` resolves from `router_plugins` (the policies Dynamo ships when `None`) and is
/// built by its registered factory. Otherwise the selector runs Dynamo's default, which
/// `selector_seed` seeds.
pub(super) fn replay_selector_with_seed(
    config: &KvRouterConfig,
    worker_type: WorkerType,
    router_plugins: Option<&RouterPluginRegistry>,
    selector_seed: Option<u64>,
) -> anyhow::Result<DefaultWorkerSelector> {
    if config.request_classifier_config()?.is_some() {
        anyhow::bail!("offline replay does not support request_classifier plugins");
    }
    let selection_config = SelectionConfig::from(config);
    if config
        .selected_worker_selection_policy_instance_for(worker_type)?
        .is_some()
    {
        let factory = replay_plugins(router_plugins)?
            .resolve_for_worker_type(config, worker_type)?
            .context("no worker-selection policy factory resolved")?;
        return Ok(DefaultWorkerSelector::with_policy_factory(
            selection_config,
            "replay",
            factory,
            worker_type,
        ));
    }

    // The default policy scores by this label, so replay passes the one the live router does.
    let label = worker_type.default_selector_label();
    Ok(match selector_seed {
        Some(seed) => DefaultWorkerSelector::new_seeded(Some(selection_config), label, seed),
        None => DefaultWorkerSelector::new(Some(selection_config), label),
    })
}

fn replay_plugins(
    router_plugins: Option<&RouterPluginRegistry>,
) -> anyhow::Result<Cow<'_, RouterPluginRegistry>> {
    Ok(match router_plugins {
        Some(registry) => Cow::Borrowed(registry),
        None => {
            let mut registry = dynamo_router_policies::default_registry();
            dynamo_router_policies::register(&mut registry)?;
            Cow::Owned(registry)
        }
    })
}

/// What the live router's role check decides for one replay worker pool.
pub(super) struct ReplayRole {
    /// The worker inputs whose resources the router starts: the worker selection's plus those
    /// of the role's configured hint policies. Default hint policies start none.
    pub(super) inputs: WorkerInputs,
    /// Whether the router computes KV copy sources for the selected worker: the selection
    /// reads them, or one of the role's hint policies does. A default hint policy counts
    /// here although it starts no index: it uses the one the selection reads.
    pub(super) computes_copy_sources: bool,
}

/// Check one replay worker pool's role as the live router does at startup
/// ([`dynamo_kv_router::plugins::host::check_role`]), rejecting what it rejects.
pub(super) fn replay_role(
    config: &KvRouterConfig,
    worker_type: WorkerType,
    router_plugins: Option<&RouterPluginRegistry>,
    selector: &DefaultWorkerSelector,
) -> anyhow::Result<ReplayRole> {
    let hint_policies = replay_plugins(router_plugins)?
        .resolve_hint_policies(config)?
        .instances(
            &SelectionConfig::from(config),
            worker_type,
            RoutingPartitionRef::new("replay", "default"),
        );
    let hints_read_copy_sources = hint_policies.policies().iter().any(|(_, policy)| {
        policy
            .required_worker_inputs()
            .contains(WorkerInputs::KV_COPY)
    });
    let inputs = selector.check_role(worker_type, hint_policies, config)?;
    Ok(ReplayRole {
        inputs,
        computes_copy_sources: inputs.contains(WorkerInputs::KV_COPY) || hints_read_copy_sources,
    })
}

pub(crate) fn replay_router_config(
    args: &MockerConfig,
    router_config: Option<KvRouterConfig>,
) -> KvRouterConfig {
    let mut config = router_config.unwrap_or_default();
    if let Some(policy) = args.runtime.router_queue_policy {
        config.router_queue_policy = policy;
    }
    config
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_kv_router::plugins::worker_selection::WorkerSelectionPolicyContext;
    use dynamo_scheduler::host::{
        OverlapSignals, ScheduleMode, SchedulingRequest, WorkerSelectionInput, WorkerSelector,
    };
    use dynamo_slot_tracker::host::WorkerLoadProjection;

    #[test]
    fn router_hint_metadata_covers_each_rank_and_keys_are_built_once() {
        let template = ReplayWorkerConfig {
            data_parallel_start_rank: 2,
            data_parallel_size: 2,
            ..replay_worker_config(&MockerConfig::default())
        };
        assert_eq!(template.kv_hint_transfer_metadata_for_dp_rank(2), None);
        assert!(template.kv_transfer_keys().target().is_none());
        let config = template.with_router_hint(true);
        assert!(config.is_hint_capable());
        let endpoint = |rank| {
            config
                .kv_hint_transfer_metadata_for_dp_rank(rank)
                .map(|metadata| (metadata.worker_type, metadata.source_control_endpoint))
        };
        assert_eq!(endpoint(2), Some(("replay", Some(ROUTER_HINT_ENDPOINT))));
        assert_eq!(endpoint(3), Some(("replay", Some(ROUTER_HINT_ENDPOINT))));
        // Ranks outside the worker's range get no metadata.
        assert_eq!(endpoint(1), None);
        assert_eq!(endpoint(4), None);
        // With cache owners the worker still takes hints but is no source.
        let owned = ReplayWorkerConfig {
            cache_owned: true,
            ..template.clone()
        }
        .with_router_hint(true);
        assert!(owned.kv_transfer_keys().target().is_some());
        assert!(!owned.kv_transfer_keys().is_source(2));
        // The hint config derives its own keys, not the template's cached ones,
        // and selections borrow them.
        let keys = config.kv_transfer_keys();
        assert!(matches!(keys, Cow::Borrowed(_)));
        assert_eq!(*keys, WorkerKvTransferKeys::of(&config));
        assert!(keys.target().is_some());
    }

    #[test]
    fn replay_selector_rejects_request_classifier() {
        let policy = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(policy.path(), "request_classifier: {type: test}").unwrap();
        let config = KvRouterConfig {
            router_policy_config: Some(policy.path().display().to_string()),
            ..Default::default()
        };
        let Err(error) = replay_selector(&config) else {
            panic!("classifier ignored")
        };
        assert!(
            error
                .to_string()
                .contains("offline replay does not support request_classifier")
        );
    }

    /// With prefill tracking off, the live default subtracts the cached blocks of an aggregated
    /// worker from its decode load.
    #[test]
    fn default_replay_selector_picks_the_worker_the_live_default_picks() {
        let config = KvRouterConfig {
            router_track_prefill_tokens: false,
            ..Default::default()
        };
        let workers = replay_workers_with_configs(&MockerConfig::default(), 2);
        // `cached` holds 8 of the prompt's 10 blocks and runs 5 more blocks than `other`.
        let [cached, other] = [0, 1].map(WorkerWithDpRank::from_worker_id);
        let load = |active_decode_blocks| WorkerLoadProjection {
            active_decode_blocks,
            ..Default::default()
        };
        let mut overlap = OverlapSignals::default();
        overlap.tier_overlap_blocks.device.insert(cached, 8);
        overlap.effective_overlap_blocks.insert(cached, 8.0);
        overlap.effective_cached_tokens.insert(cached, 128);
        let request = SchedulingRequest {
            mode: ScheduleMode::QueryOnly { request_id: None },
            token_seq: None,
            isl_tokens: 160,
            caller_hints: Default::default(),
            affinity_target: None,
            pinned_worker: None,
            allowed_worker_ids: None,
            routing_constraints: Default::default(),
            router_config_override: None,
            track_prefill_tokens: config.router_track_prefill_tokens,
            policy_class: None,
            session_context: None,
            overlap,
            kv_transfer_candidates: None,
            retain_kv_transfer_chain: false,
            shared_cache_hits: None,
            worker_loads: [(cached, load(20)), (other, load(15))]
                .into_iter()
                .collect(),
            resp_tx: None,
        };
        let pick = |selector: &dyn WorkerSelector<ReplayWorkerConfig>| {
            let eligibility = request.eligibility();
            let input = WorkerSelectionInput::configured(&workers, &request, eligibility, 16);
            selector.select_worker(input).unwrap().worker
        };

        let live = dynamo_router_policies::default_factory()(WorkerSelectionPolicyContext::new(
            &SelectionConfig::from(&config),
            WorkerType::Aggregated,
            RoutingPartitionRef::new("replay", "default"),
        ));
        assert_eq!(pick(&live), cached);
        for seed in [None, Some(42)] {
            let replay =
                replay_selector_with_seed(&config, WorkerType::Aggregated, None, seed).unwrap();
            assert_eq!(pick(&replay), cached, "seed {seed:?}");
        }
    }

    fn policy_config(yaml: &str) -> (tempfile::NamedTempFile, KvRouterConfig) {
        let policy_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(policy_file.path(), yaml).unwrap();
        let config = KvRouterConfig {
            router_policy_config: Some(policy_file.path().display().to_string()),
            ..Default::default()
        };
        (policy_file, config)
    }

    #[test]
    fn replay_selector_builds_the_configured_worker_selection_policy() {
        let inputs = |selector: &DefaultWorkerSelector| {
            WorkerSelector::<ReplayWorkerConfig>::required_worker_inputs(selector)
        };
        let (_policy_file, config) =
            policy_config("worker_selection:\n  aggregated: dynamo-two-tier-cost-fn\n");
        let two_tier = replay_selector(&config).unwrap();
        // Two-tier reads request counts, which the default cost function does not.
        let default = replay_selector(&KvRouterConfig::default()).unwrap();
        assert_ne!(inputs(&two_tier), inputs(&default));

        // Two-tier has no runtime parameters, so a Planner tick reports no policy for it.
        let controls = crate::replay::ReplayRouterControls::new();
        controls.register(WorkerType::Aggregated, two_tier.runtime_control());
        assert!(controls.runtime_configs().unwrap().is_empty());
    }

    #[test]
    fn replay_selector_reports_an_unknown_worker_selection_policy() {
        let (_policy_file, config) = policy_config("worker_selection:\n  aggregated: test\n");
        let Err(error) = replay_selector(&config) else {
            panic!("an unregistered worker-selection policy was accepted")
        };
        assert!(
            error
                .to_string()
                .contains("unknown worker-selection policy type \"test\"")
        );
    }
}
