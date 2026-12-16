// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed KV-cache hints attached to selected backend requests: the kernel's view of
//! `dynamo-kv-hints` (re-exported by name), the [`WorkerConfigLike`] adapter that derives a
//! worker's transfer keys, [`resolve_transfer_sources`], which joins the indexer's
//! candidates with worker keys under a selection scope, and the KV copies hint policies send.

pub use dynamo_kv_hints::{
    KvHint, KvTransferScope, KvTransferSourceChoice, KvTransferSourceSummary,
    ResolvedTransferSource, WorkerKvTransferKeys, WorkerKvTransferKeysCache,
};
pub use dynamo_kv_indexer::{KvTransferCandidateSource, KvTransferCandidates};

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

use crate::disk_hint_diagnostics::Rejection;
use crate::protocols::WorkerConfigLike;
use dynamo_kv_hashing::ExternalSequenceBlockHash;
use dynamo_kv_indexer::{ResidencyOwnerKey, ResidencyRoutingSnapshot};
use dynamo_router_protocol::worker::{WorkerId, WorkerWithDpRank};

/// Derives a worker's hashed hint identity from its runtime config. Lives beside
/// [`WorkerConfigLike`] because the vocabulary crate does not know the config trait; the
/// body is [`WorkerKvTransferKeys::from_worker`] over the config's fields.
pub trait WorkerKvTransferKeysExt: Sized {
    /// Hash the worker's hint labels and collect its source ranks.
    fn of<C: WorkerConfigLike + ?Sized>(config: &C) -> Self;
}

impl WorkerKvTransferKeysExt for WorkerKvTransferKeys {
    fn of<C: WorkerConfigLike + ?Sized>(config: &C) -> Self {
        WorkerKvTransferKeys::from_worker_with_remote_fetch(
            config.data_parallel_start_rank(),
            config.data_parallel_size(),
            |rank| config.kv_hint_transfer_metadata_for_dp_rank(rank),
            |rank| config.remote_fetch_capabilities_for_dp_rank(rank),
            config.topology_domains(),
            config.kv_transfer_domain(),
            config.kv_transfer_enforcement(),
        )
    }
}

/// Resolve a request's transfer candidates into the sources a selection can rank: the root
/// prefixes and the suffix-only intervals, skipping any no target in `scope` can use (ending
/// at or before every target's local prefix, starting beyond every target's local prefix, or
/// longer than the retained chain), dropping worker ranks that publish no source endpoint,
/// and looking cache owners up in the routing snapshot (an owner without topology sits in
/// its attached worker's island).
pub fn resolve_transfer_sources<C: WorkerConfigLike>(
    candidates: &KvTransferCandidates,
    workers: &HashMap<WorkerId, C>,
    scope: &KvTransferScope,
) -> Vec<ResolvedTransferSource> {
    let min_local_prefix_blocks = scope.min_local_prefix_blocks();
    let max_local_prefix_blocks = scope.max_local_prefix_blocks();
    let needs_islands = scope.needs_islands();
    let snapshot = candidates.routing_snapshot.as_deref();
    let mut resolved = Vec::new();
    // A source cannot share more of the prompt than the retained chain.
    let usable = |start: usize, end: usize| {
        start <= max_local_prefix_blocks
            && end > min_local_prefix_blocks
            && end <= candidates.block_hashes.len()
            && start < end
    };
    let roots = candidates
        .owner_prefix_blocks
        .iter()
        .map(|&(source, end)| (source, 0, end));
    let intervals = candidates
        .source_intervals
        .iter()
        .map(|interval| (interval.source, interval.start, interval.end));
    for (source, start, prefix_blocks) in roots
        .chain(intervals)
        .filter(|&(_, start, end)| usable(start, end))
    {
        let (worker_type, attachment, topology) = match source {
            KvTransferCandidateSource::Worker(worker) => {
                let Some(config) = workers.get(&worker.worker_id) else {
                    continue;
                };
                let keys = config.kv_transfer_keys();
                let Some(worker_type) = keys.worker_type() else {
                    continue;
                };
                if !keys.is_source(worker.dp_rank) {
                    continue;
                }
                (worker_type, Some(worker), keys.topology().to_vec())
            }
            KvTransferCandidateSource::DiskCacheOwner(owner) => {
                let Some(owner) = snapshot.and_then(|snapshot| snapshot.disk_hint_source(owner))
                else {
                    continue;
                };
                let keys = &owner.kv_transfer_keys;
                let topology = if keys.topology.is_empty() && needs_islands {
                    workers
                        .get(&owner.worker.worker_id)
                        .map(|config| config.kv_transfer_keys().topology().to_vec())
                        .unwrap_or_default()
                } else {
                    keys.topology.clone()
                };
                (keys.worker_type, Some(owner.worker), topology)
            }
            KvTransferCandidateSource::CacheOwner(owner) => {
                let Some(owner) = snapshot.and_then(|snapshot| snapshot.router_hint_source(owner))
                else {
                    continue;
                };
                let keys = &owner.kv_transfer_keys;
                if !keys.is_source {
                    continue;
                }
                // An owner that publishes no topology is in its attached worker's island.
                let topology = if keys.topology.is_empty() && needs_islands {
                    owner
                        .attached_worker
                        .and_then(|worker| workers.get(&worker.worker_id))
                        .map(|config| config.kv_transfer_keys().topology().to_vec())
                        .unwrap_or_default()
                } else {
                    keys.topology.clone()
                };
                (keys.worker_type, owner.attached_worker, topology)
            }
        };
        resolved.push(ResolvedTransferSource {
            source,
            start,
            prefix_blocks,
            worker_type,
            attachment,
            topology,
        });
    }
    resolved
}

/// Drop stale Disk offers and invalidate local Disk prefixes whose owners changed.
pub(crate) fn retain_current_disk_offers(
    candidates: &mut KvTransferCandidates,
    live: &Arc<ResidencyRoutingSnapshot>,
) -> bool {
    let retained = candidates.routing_snapshot.as_ref();
    if retained.is_some_and(|retained| Arc::ptr_eq(retained, live)) {
        return false;
    }
    let mut dropped = false;
    if !candidates.local_disk_prefix_blocks.is_empty()
        && let Some(retained) = retained
    {
        for worker in retained.workers_with_changed_disk_owners(live) {
            dropped |= candidates
                .local_disk_prefix_blocks
                .remove(&worker)
                .is_some();
        }
    }
    let mut keep = |source| {
        if let KvTransferCandidateSource::DiskCacheOwner(owner) = source {
            let original = retained.and_then(|snapshot| snapshot.disk_hint_source(owner));
            if original.is_none() || original != live.disk_hint_source(owner) {
                dropped = true;
                return false;
            }
        }
        true
    };
    candidates
        .owner_prefix_blocks
        .retain(|&(source, _)| keep(source));
    candidates
        .source_intervals
        .retain(|interval| keep(interval.source));
    dropped
}

/// Whether any worker in the published partition snapshot can receive router hints (worker-level
/// metadata, so one rank suffices).
pub(crate) fn hint_capable_partition<C: WorkerConfigLike>(configs: &HashMap<WorkerId, C>) -> bool {
    configs
        .values()
        .any(|config| config.kv_transfer_keys().target().is_some())
}

/// A KV copy the router found for one target worker: the eligible source with the longest prefix
/// beyond the target's local prefix.
///
/// Only the router constructs one, so a copy always names a source the router offered for that
/// target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvCopySource {
    target: WorkerWithDpRank,
    choice: KvTransferSourceChoice,
    local_prefix_blocks: usize,
}

impl KvCopySource {
    pub(crate) fn new(
        target: WorkerWithDpRank,
        choice: KvTransferSourceChoice,
        local_prefix_blocks: usize,
    ) -> Self {
        Self {
            target,
            choice,
            local_prefix_blocks,
        }
    }

    /// The worker and rank that receives the blocks.
    pub fn target(&self) -> WorkerWithDpRank {
        self.target
    }

    /// The worker or cache owner the blocks come from.
    pub fn source(&self) -> KvTransferCandidateSource {
        self.choice.source
    }

    /// The root-aligned prefix, in blocks, the source holds.
    pub(crate) fn source_prefix_blocks(&self) -> usize {
        self.choice.prefix_blocks
    }

    /// Blocks the copy adds beyond the target's local prefix; at least one.
    pub fn additional_blocks(&self) -> usize {
        self.choice
            .prefix_blocks
            .saturating_sub(self.local_prefix_blocks)
    }
}

/// Where one copy's blocks are, for the booking that sends it. The source address is copied out of
/// the router's snapshots, so hint policies run without holding them. The chain is borrowed: the
/// hint policy that sends the copy picks the range of [`Self::chain`] its action carries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvCopyLocations<'a> {
    source_address: String,
    chain: Cow<'a, [ExternalSequenceBlockHash]>,
    local_prefix_blocks: usize,
    source_prefix_blocks: usize,
    source_tier: Option<&'static str>,
}

impl<'a> KvCopyLocations<'a> {
    /// Preferred source tier for this selected route, if known.
    pub fn source_tier(&self) -> Option<&'static str> {
        self.source_tier
    }

    /// The source's KV control endpoint, from the router's current worker and cache-owner
    /// snapshots. Never empty.
    pub fn source_address(&self) -> &str {
        &self.source_address
    }

    /// The request's root-aligned block hashes: `chain()[i]` is request block `i`. It covers at
    /// least the source's prefix.
    pub fn chain(&self) -> &[ExternalSequenceBlockHash] {
        &self.chain
    }

    /// The target's local prefix used to qualify this source, in blocks.
    pub fn local_prefix_blocks(&self) -> usize {
        self.local_prefix_blocks
    }

    /// The root-aligned prefix, in blocks, the source holds: at least one, and at most
    /// `chain().len()`.
    pub fn source_prefix_blocks(&self) -> usize {
        self.source_prefix_blocks
    }

    pub(crate) fn with_native_chain(mut self, chain: Cow<'a, [ExternalSequenceBlockHash]>) -> Self {
        self.chain = chain;
        self
    }
}

/// Resolve a selected copy to an endpoint and its retained chain. Disk copies require the
/// same readable owner publication in the live snapshot and a compatible current receiver rank.
pub(crate) fn kv_copy_locations<'a, C: WorkerConfigLike>(
    workers: &HashMap<WorkerId, C>,
    candidates: &'a KvTransferCandidates,
    copy: &KvCopySource,
    live_snapshot: Option<&ResidencyRoutingSnapshot>,
) -> Option<KvCopyLocations<'a>> {
    let choice = copy.choice;
    let source_address = match choice.source {
        KvTransferCandidateSource::Worker(worker) => {
            workers
                .get(&worker.worker_id)?
                .kv_hint_transfer_metadata_for_dp_rank(worker.dp_rank)?
                .source_control_endpoint?
        }
        KvTransferCandidateSource::CacheOwner(owner) => candidates
            .routing_snapshot
            .as_ref()?
            .router_hint_source(owner)?
            .metadata
            .source_control_endpoint
            .as_str(),
        KvTransferCandidateSource::DiskCacheOwner(owner) => {
            return disk_copy_locations(workers, candidates, copy, owner, live_snapshot).ok();
        }
    };
    copy_locations(candidates, copy, source_address)
}

fn copy_locations<'a>(
    candidates: &'a KvTransferCandidates,
    copy: &KvCopySource,
    source_address: &str,
) -> Option<KvCopyLocations<'a>> {
    if source_address.is_empty()
        || copy.choice.prefix_blocks == 0
        || copy.choice.prefix_blocks > candidates.block_hashes.len()
    {
        return None;
    }
    Some(KvCopyLocations {
        source_address: source_address.to_string(),
        chain: Cow::Borrowed(&candidates.block_hashes),
        local_prefix_blocks: copy.local_prefix_blocks,
        source_prefix_blocks: copy.choice.prefix_blocks,
        source_tier: match copy.choice.source {
            KvTransferCandidateSource::Worker(_) | KvTransferCandidateSource::CacheOwner(_) => {
                Some("dram")
            }
            KvTransferCandidateSource::DiskCacheOwner(_) => Some("ssd"),
        },
    })
}

pub(crate) fn disk_copy_locations<'a, C: WorkerConfigLike>(
    workers: &HashMap<WorkerId, C>,
    candidates: &'a KvTransferCandidates,
    copy: &KvCopySource,
    owner: ResidencyOwnerKey,
    live_snapshot: Option<&ResidencyRoutingSnapshot>,
) -> Result<KvCopyLocations<'a>, Rejection> {
    let address = disk_source_endpoint(
        workers,
        owner,
        copy.target,
        candidates.routing_snapshot.as_deref(),
        live_snapshot,
    )?;
    if candidates
        .local_disk_prefix_blocks
        .contains_key(&copy.target)
        && let Some((retained, live)) = candidates.routing_snapshot.as_deref().zip(live_snapshot)
        && !std::ptr::eq(retained, live)
        && retained
            .workers_with_changed_disk_owners(live)
            .any(|worker| worker == copy.target)
    {
        return Err(Rejection::StaleOwner);
    }
    copy_locations(candidates, copy, address).ok_or(Rejection::MissingChain)
}

pub(crate) fn disk_source_endpoint<'a, C: WorkerConfigLike>(
    workers: &HashMap<WorkerId, C>,
    owner: ResidencyOwnerKey,
    target: WorkerWithDpRank,
    retained_snapshot: Option<&ResidencyRoutingSnapshot>,
    live_snapshot: Option<&'a ResidencyRoutingSnapshot>,
) -> Result<&'a str, Rejection> {
    let retained = retained_snapshot
        .and_then(|snapshot| snapshot.disk_hint_source(owner))
        .ok_or(Rejection::UnsupportedSource)?;
    let live = live_snapshot
        .and_then(|snapshot| snapshot.disk_hint_source(owner))
        .ok_or(Rejection::StaleOwner)?;
    if live.identity != retained.identity || live.worker != retained.worker {
        return Err(Rejection::StaleOwner);
    }
    if live.worker == target {
        return Err(Rejection::NotSelected);
    }
    let config = workers
        .get(&target.worker_id)
        .ok_or(Rejection::UnsupportedReceiver)?;
    let receiver = config.kv_transfer_keys();
    let hint_target = receiver.target().ok_or(Rejection::UnsupportedReceiver)?;
    if !receiver.supports_disk_protocol_from(target.dp_rank, live) {
        return Err(
            if config
                .remote_fetch_capabilities_for_dp_rank(target.dp_rank)
                .is_some_and(|capabilities| !capabilities.is_empty())
            {
                Rejection::IncompatibleProtocol
            } else {
                Rejection::UnsupportedReceiver
            },
        );
    }
    let topology = &live.kv_transfer_keys.topology;
    let attached_keys = if topology.is_empty() {
        workers
            .get(&live.worker.worker_id)
            .map(WorkerConfigLike::kv_transfer_keys)
    } else {
        None
    };
    let topology = attached_keys
        .as_ref()
        .map_or(topology.as_slice(), |keys| keys.topology());
    if !hint_target.allows_source(live.kv_transfer_keys.worker_type, topology) {
        return Err(Rejection::IncompatibleTopology);
    }
    Ok(&live.metadata.source_control_endpoint)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[test]
    fn disk_diagnostics_require_the_composed_fetch_action() {
        use crate::disk_hint_diagnostics::{self, capture::Capture};
        use dynamo_kv_hints::KvHintAction;

        let capture = Capture::default();
        let _subscriber = tracing::subscriber::set_default(capture.clone());
        let chain = [ExternalSequenceBlockHash(9), ExternalSequenceBlockHash(10)];
        let endpoint = "tcp://disk:9001";
        let locations = KvCopyLocations {
            source_address: endpoint.to_string(),
            chain: Cow::Borrowed(&chain),
            local_prefix_blocks: 1,
            source_prefix_blocks: 2,
            source_tier: None,
        };
        let hint = |kind, source, hashes| {
            KvHint::new(
                "diagnostic-test",
                vec![KvHintAction::unnumbered(
                    kind,
                    "1.0",
                    [
                        ("source_control_endpoint".into(), serde_json::json!(source)),
                        ("block_hashes".into(), serde_json::json!(hashes)),
                    ]
                    .into(),
                )],
            )
        };
        for suppressed in [
            None,
            Some(hint("plugin.action", endpoint, vec![9, 10])),
            Some(hint("kv.fetch", "tcp://legacy:9001", vec![9, 10])),
            Some(hint("kv.fetch", endpoint, vec![10])),
        ] {
            capture.clear();
            disk_hint_diagnostics::booking("diagnostic-test", suppressed.as_ref(), &locations);
            capture.assert_decision("booking", "rejected", "policy");
        }
        capture.clear();
        disk_hint_diagnostics::booking(
            "diagnostic-test",
            Some(&hint("kv.fetch", endpoint, vec![9, 10])),
            &locations,
        );
        capture.assert_decision("booking", "emitted", "");
    }

    use dynamo_kv_hints::{KvHintTransferWorkerMetadata, KvTransferEnforcement};

    /// Two ranks, the second a source, two topology labels, a transfer domain, `preferred`.
    struct Worker {
        topology: HashMap<String, String>,
    }

    impl WorkerConfigLike for Worker {
        fn data_parallel_start_rank(&self) -> u32 {
            4
        }

        fn data_parallel_size(&self) -> u32 {
            2
        }

        fn max_num_batched_tokens(&self) -> Option<u64> {
            None
        }

        fn total_kv_blocks(&self) -> Option<u64> {
            None
        }

        fn kv_hint_transfer_metadata_for_dp_rank(
            &self,
            dp_rank: u32,
        ) -> Option<KvHintTransferWorkerMetadata<'_>> {
            Some(KvHintTransferWorkerMetadata {
                worker_type: "prefill",
                source_control_endpoint: (dp_rank == 5).then_some("tcp://worker:23280"),
            })
        }

        fn topology_domains(&self) -> Option<&HashMap<String, String>> {
            Some(&self.topology)
        }

        fn kv_transfer_domain(&self) -> Option<&str> {
            Some("rdma-island")
        }

        fn kv_transfer_enforcement(&self) -> Option<KvTransferEnforcement> {
            Some(KvTransferEnforcement::Preferred)
        }
    }

    #[test]
    fn adapter_equals_the_direct_call() {
        let config = Worker {
            topology: HashMap::from([
                ("rdma-island".to_string(), "a".to_string()),
                ("zone".to_string(), "z1".to_string()),
            ]),
        };
        let direct = WorkerKvTransferKeys::from_worker(
            4,
            2,
            |rank| config.kv_hint_transfer_metadata_for_dp_rank(rank),
            Some(&config.topology),
            Some("rdma-island"),
            Some(KvTransferEnforcement::Preferred),
        );

        let keys = WorkerKvTransferKeys::of(&config);

        assert_eq!(keys, direct);
        assert!(keys.worker_type().is_some());
        assert!(keys.is_source(5) && !keys.is_source(4));
        assert_eq!(keys.topology().len(), 2);
        assert_eq!(keys.target(), direct.target());
    }
}

#[cfg(test)]
mod summary_tests {
    use dynamo_kv_indexer::KvTransferSourceInterval;
    use std::collections::HashMap;

    use dynamo_router_protocol::worker::WorkerWithDpRank;

    use super::KvTransferCandidates;
    use crate::protocols::WorkerConfigLike;
    use dynamo_kv_indexer::ResidencyOwnerKeyExt;
    use dynamo_router_protocol::worker::WorkerId;
    use std::sync::Arc;

    use super::*;
    use dynamo_kv_events::residency::ResidencyOwner;
    use dynamo_kv_hashing::ExternalSequenceBlockHash;
    use dynamo_kv_hints::KvHintTransferWorkerMetadata;
    use dynamo_kv_indexer::{
        ResidencyProjection, ResidencyRoutingSnapshot, RouterHintSourceMetadata,
    };
    use dynamo_router_protocol::identity::{
        CacheOwnerId, CacheSemanticsId, ClusterId, IdentitySource, IndexerDomainId, PoolId,
        RoutingScopeId, StableDpSlotId,
    };

    struct Worker;

    impl WorkerConfigLike for Worker {
        fn data_parallel_start_rank(&self) -> u32 {
            0
        }

        fn data_parallel_size(&self) -> u32 {
            2
        }

        fn max_num_batched_tokens(&self) -> Option<u64> {
            None
        }

        fn total_kv_blocks(&self) -> Option<u64> {
            None
        }

        fn kv_hint_transfer_metadata_for_dp_rank(
            &self,
            _dp_rank: u32,
        ) -> Option<KvHintTransferWorkerMetadata<'_>> {
            Some(KvHintTransferWorkerMetadata {
                worker_type: "prefill",
                source_control_endpoint: Some("tcp://worker:23280"),
            })
        }
    }

    fn workers() -> HashMap<WorkerId, Worker> {
        (7..=9).map(|worker_id| (worker_id, Worker)).collect()
    }

    fn candidates(sources: Vec<(KvTransferCandidateSource, usize)>) -> KvTransferCandidates {
        KvTransferCandidates {
            block_hashes: (101..=104).map(ExternalSequenceBlockHash).collect(),
            owner_prefix_blocks: sources,
            source_intervals: Vec::new(),
            local_disk_prefix_blocks: Default::default(),
            routing_snapshot: None,
        }
    }

    fn source_for(
        candidates: &KvTransferCandidates,
        target: WorkerWithDpRank,
        local_prefix_blocks: usize,
    ) -> Option<(KvTransferCandidateSource, usize)> {
        let workers = workers();
        let target_keys = workers[&target.worker_id].kv_transfer_keys().target()?;
        let scope = KvTransferScope::of([(target_keys, local_prefix_blocks)]);
        KvTransferSourceSummary::new(
            crate::kv_hints::resolve_transfer_sources(candidates, &workers, &scope),
            scope,
        )
        .source_for(target, target_keys, local_prefix_blocks)
        .map(|choice| (choice.source, choice.prefix_blocks))
    }

    #[test]
    fn longest_prefix_beyond_the_local_one_wins() {
        let target = WorkerWithDpRank::new(7, 0);
        let other_rank = WorkerWithDpRank::new(7, 1);
        let (eight, nine) = (WorkerWithDpRank::new(8, 0), WorkerWithDpRank::new(9, 0));
        let candidates = candidates(vec![
            (target.into(), 4),
            (nine.into(), 3),
            (eight.into(), 3),
            (other_rank.into(), 2),
            // Longer than the retained chain, so it could not be fetched.
            (WorkerWithDpRank::new(9, 1).into(), 5),
        ]);

        // The target is never its own source; equal prefixes go to the lower source.
        assert_eq!(source_for(&candidates, target, 0), Some((eight.into(), 3)));
        assert_eq!(source_for(&candidates, target, 2), Some((eight.into(), 3)));
        assert_eq!(source_for(&candidates, target, 3), None);
        // Another DP rank of the same worker is a separate source.
        let candidates = self::candidates(vec![(target.into(), 4), (other_rank.into(), 2)]);
        assert_eq!(
            source_for(&candidates, target, 0),
            Some((other_rank.into(), 2))
        );
    }

    #[test]
    fn continuation_choices_match_single_source_inventory() {
        let workers = workers();
        let mut rng = fastrand::Rng::with_seed(59);
        for _ in 0..128 {
            // Independent block inventories, including holes, shared starts and
            // expired intervals. Query every target frontier against the same summary.
            let inventories: Vec<_> = (7..=10)
                .flat_map(|id| (0..2).map(move |rank| WorkerWithDpRank::new(id, rank)))
                .map(|worker| (worker, (0..12).map(|_| rng.bool()).collect::<Vec<_>>()))
                .collect();
            let mut candidates = KvTransferCandidates {
                block_hashes: (0..12).map(ExternalSequenceBlockHash).collect(),
                ..Default::default()
            };
            for (worker, blocks) in &inventories {
                let mut pos = 0;
                while pos < blocks.len() {
                    if !blocks[pos] {
                        pos += 1;
                        continue;
                    }
                    let start = pos;
                    while pos < blocks.len() && blocks[pos] {
                        pos += 1;
                    }
                    if start == 0 {
                        candidates.owner_prefix_blocks.push(((*worker).into(), pos));
                    } else {
                        candidates.source_intervals.push(KvTransferSourceInterval {
                            source: (*worker).into(),
                            start,
                            end: pos,
                        });
                    }
                }
            }
            rng.shuffle(&mut candidates.source_intervals);
            let scope = KvTransferScope::all();
            let summary = KvTransferSourceSummary::new(
                resolve_transfer_sources(&candidates, &workers, &scope),
                scope,
            );
            for target in
                (7..=9).flat_map(|id| (0..2).map(move |rank| WorkerWithDpRank::new(id, rank)))
            {
                for local in 0..=12 {
                    let expected = inventories
                        .iter()
                        .filter(|(worker, _)| {
                            *worker != target && workers.contains_key(&worker.worker_id)
                        })
                        .filter_map(|(worker, blocks)| {
                            let end = local
                                + blocks[local..]
                                    .iter()
                                    .take_while(|&&present| present)
                                    .count();
                            (end > local)
                                .then_some((KvTransferCandidateSource::Worker(*worker), end))
                        })
                        .max_by_key(|&(source, end)| (end, std::cmp::Reverse(source)));
                    let keys = workers[&target.worker_id].kv_transfer_keys();
                    let actual = summary
                        .source_for(target, keys.target().unwrap(), local)
                        .map(|choice| (choice.source, choice.prefix_blocks));
                    assert_eq!(actual, expected, "target={target:?}, local={local}");
                    let scope = KvTransferScope::of([(keys.target().unwrap(), local)]);
                    let scoped = KvTransferSourceSummary::new(
                        resolve_transfer_sources(&candidates, &workers, &scope),
                        scope,
                    );
                    let actual = scoped
                        .source_for(target, keys.target().unwrap(), local)
                        .map(|choice| (choice.source, choice.prefix_blocks));
                    assert_eq!(actual, expected, "scoped target={target:?}, local={local}");
                }
            }
        }
    }

    #[test]
    fn cache_owners_attached_to_the_target_are_skipped() {
        let owner = |slot: u8| {
            CacheOwnerId::new(
                PoolId::new(
                    IndexerDomainId::new(
                        CacheSemanticsId::new([1; 16], IdentitySource::Explicit),
                        RoutingScopeId::new([2; 16], IdentitySource::Explicit),
                    ),
                    ClusterId::new(3),
                ),
                StableDpSlotId::new([slot; 16], IdentitySource::Explicit),
            )
        };
        let key = |owner| ResidencyOwner::cache_owner(owner).compact_key();
        let target = WorkerWithDpRank::new(7, 0);
        let other = WorkerWithDpRank::new(8, 0);
        let metadata = RouterHintSourceMetadata {
            source_control_endpoint: "tcp://owner:23280".to_string(),
            worker_type: "prefill".to_string(),
            topology_domains: HashMap::new(),
            remote_fetch_capabilities: Default::default(),
        };
        // The two longest sources both belong to the target.
        let mut candidates = candidates(vec![
            (KvTransferCandidateSource::CacheOwner(key(owner(4))), 4),
            (KvTransferCandidateSource::CacheOwner(key(owner(5))), 3),
            (other.into(), 2),
        ]);
        candidates.routing_snapshot = Some(Arc::new(ResidencyRoutingSnapshot::new(
            ResidencyProjection::default(),
            [
                (owner(4), metadata.clone(), Some(target)),
                (owner(5), metadata, Some(target)),
            ],
        )));

        assert_eq!(source_for(&candidates, target, 0), Some((other.into(), 2)));
        assert_eq!(
            source_for(&candidates, other, 0),
            Some((KvTransferCandidateSource::CacheOwner(key(owner(4))), 4))
        );

        candidates.owner_prefix_blocks.clear();
        candidates.source_intervals = vec![
            KvTransferSourceInterval {
                source: KvTransferCandidateSource::CacheOwner(key(owner(4))),
                start: 1,
                end: 4,
            },
            KvTransferSourceInterval {
                source: other.into(),
                start: 1,
                end: 3,
            },
        ];
        assert_eq!(source_for(&candidates, target, 1), Some((other.into(), 3)));
        assert_eq!(
            source_for(&candidates, other, 1),
            Some((KvTransferCandidateSource::CacheOwner(key(owner(4))), 4))
        );
    }
}
