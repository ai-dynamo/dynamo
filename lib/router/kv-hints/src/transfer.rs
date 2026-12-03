// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The KV fetch source each candidate worker would use.
//!
//! Worker selection credits every candidate for the prefix it could fetch, and
//! the picked worker's hint fetches from that same source, so both read one
//! [`KvTransferSourceSummary`]. A source must share the target's hint worker
//! type, have a control endpoint, and be neither the target nor a cache owner
//! attached to it. When the target sets a `kv_transfer_domain`, the source must
//! also share the target's value for that domain (its island); with `preferred`
//! enforcement, a cross-island source is used only when no same-island source
//! qualifies.

use std::collections::hash_map::Entry;
use std::hash::Hash;

use rustc_hash::FxHashMap;

use dynamo_kv_indexer::{
    KvTransferCandidateSource, RemoteFetchCapabilities, ResidencyRoutingSnapshot,
    ResolvedDiskHintSource,
};
use dynamo_router_protocol::worker::WorkerWithDpRank;

/// A worker's router-hint identity, with its labels hashed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WorkerKvTransferKeys {
    /// Hint worker type; `None` when the worker cannot consume hints.
    worker_type: Option<u64>,
    /// DP ranks with a source control endpoint, ascending.
    source_ranks: Vec<u32>,
    /// Nonempty receiver capabilities, sorted by global DP rank.
    remote_fetch_capabilities: Vec<(u32, RemoteFetchCapabilities)>,
    /// `(domain, value)` topology labels.
    topology: Vec<(u64, u64)>,
    /// The `kv_transfer_domain` this worker fetches within, and its value for it.
    transfer_domain: Option<u64>,
    transfer_island: Option<u64>,
    preferred: bool,
}

impl WorkerKvTransferKeys {
    /// Assemble the keys from already-hashed labels. [`Self::from_worker`] derives them from
    /// the fields of a worker's runtime config; the scheduler kernel's
    /// `WorkerKvTransferKeysExt` reads those fields off its `WorkerConfigLike`.
    pub fn from_parts(
        worker_type: Option<u64>,
        source_ranks: Vec<u32>,
        topology: Vec<(u64, u64)>,
        transfer_domain: Option<u64>,
        preferred: bool,
    ) -> Self {
        Self::from_parts_with_remote_fetch(
            worker_type,
            source_ranks,
            Vec::new(),
            topology,
            transfer_domain,
            preferred,
        )
    }

    pub(crate) fn from_parts_with_remote_fetch(
        worker_type: Option<u64>,
        source_ranks: Vec<u32>,
        remote_fetch_capabilities: Vec<(u32, RemoteFetchCapabilities)>,
        topology: Vec<(u64, u64)>,
        transfer_domain: Option<u64>,
        preferred: bool,
    ) -> Self {
        let transfer_island = transfer_domain.and_then(|domain| island(&topology, domain));
        Self {
            worker_type,
            source_ranks,
            remote_fetch_capabilities,
            topology,
            transfer_domain,
            transfer_island,
            preferred,
        }
    }

    /// Whether `dp_rank` publishes a source control endpoint.
    pub fn is_source(&self, dp_rank: u32) -> bool {
        self.source_ranks.binary_search(&dp_rank).is_ok()
    }

    /// Check transport protocol compatibility with a readable Disk source for
    /// this rank. Source selection also needs its usual topology and role checks.
    pub fn supports_disk_protocol_from(&self, rank: u32, source: &ResolvedDiskHintSource) -> bool {
        self.remote_fetch_for_rank(rank)
            .is_some_and(|capabilities| {
                capabilities.has_common_disk_protocol(&source.metadata.remote_fetch_capabilities)
            })
    }

    fn remote_fetch_for_rank(&self, rank: u32) -> Option<&RemoteFetchCapabilities> {
        self.remote_fetch_capabilities
            .binary_search_by_key(&rank, |(rank, _)| *rank)
            .ok()
            .map(|index| &self.remote_fetch_capabilities[index].1)
    }

    /// Hashed hint worker type; `None` when the worker cannot consume hints.
    pub fn worker_type(&self) -> Option<u64> {
        self.worker_type
    }

    /// `(domain, value)` topology labels, hashed and sorted.
    pub fn topology(&self) -> &[(u64, u64)] {
        &self.topology
    }

    /// What a selection needs to find this worker's source; `None` when the
    /// worker cannot consume hints.
    pub fn target(&self) -> Option<KvTransferTarget> {
        Some(KvTransferTarget {
            worker_type: self.worker_type?,
            transfer_domain: self.transfer_domain,
            transfer_island: self.transfer_island,
            preferred: self.preferred,
        })
    }
}

/// The hashed labels that choose a target worker's source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvTransferTarget {
    worker_type: u64,
    transfer_domain: Option<u64>,
    transfer_island: Option<u64>,
    preferred: bool,
}

impl KvTransferTarget {
    /// Whether the source matches this target's hint role and topology enforcement.
    pub fn allows_source(&self, worker_type: u64, topology: &[(u64, u64)]) -> bool {
        self.worker_type == worker_type
            && (self.preferred
                || self.transfer_domain.is_none()
                || self.transfer_island.is_some_and(|target_island| {
                    self.transfer_domain
                        .and_then(|domain| island(topology, domain))
                        == Some(target_island)
                }))
    }
}

/// The targets a [`KvTransferSourceSummary`] answers, so it groups only the
/// sources they can use.
#[derive(Clone, Debug)]
pub struct KvTransferScope {
    /// The shortest local prefix of any target; shorter sources are skipped.
    min_local_prefix_blocks: usize,
    /// No target can use a continuation starting beyond this depth.
    max_local_prefix_blocks: usize,
    /// Whether some target takes a source from any island: it has no
    /// transfer domain, or `preferred` enforcement allows a fallback.
    any_island: bool,
    /// The islands targets fetch within.
    islands: IslandScope,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IslandScope {
    /// No target fetches within an island.
    Unused,
    /// Every target that fetches within an island uses this `(domain, island)`.
    One(u64, u64),
    Any,
}

impl KvTransferScope {
    /// Every target, for sources summarized before the targets are known.
    pub fn all() -> Self {
        Self {
            min_local_prefix_blocks: 0,
            max_local_prefix_blocks: usize::MAX,
            any_island: true,
            islands: IslandScope::Any,
        }
    }

    /// Exactly these targets, each with its local prefix in blocks.
    pub fn of(targets: impl IntoIterator<Item = (KvTransferTarget, usize)>) -> Self {
        let mut scope = Self::empty();
        for (target, local_prefix_blocks) in targets {
            scope.add_target(target, local_prefix_blocks);
        }
        scope
    }

    /// No targets yet; add them with [`Self::add_target`].
    pub fn empty() -> Self {
        Self {
            min_local_prefix_blocks: usize::MAX,
            max_local_prefix_blocks: 0,
            any_island: false,
            islands: IslandScope::Unused,
        }
    }

    /// Include `target`, with its local prefix in blocks.
    pub fn add_target(&mut self, target: KvTransferTarget, local_prefix_blocks: usize) {
        self.min_local_prefix_blocks = self.min_local_prefix_blocks.min(local_prefix_blocks);
        self.max_local_prefix_blocks = self.max_local_prefix_blocks.max(local_prefix_blocks);
        self.any_island |= target.transfer_domain.is_none() || target.preferred;
        if let (Some(domain), Some(island)) = (target.transfer_domain, target.transfer_island) {
            let one = IslandScope::One(domain, island);
            self.islands = match self.islands {
                IslandScope::Unused => one,
                islands if islands == one => one,
                _ => IslandScope::Any,
            };
        }
    }

    /// Include the additional local Disk coverage usable by a Disk offer.
    pub fn extend_disk_prefix(&mut self, local_disk_prefix_blocks: usize) {
        self.max_local_prefix_blocks = self.max_local_prefix_blocks.max(local_disk_prefix_blocks);
    }

    /// The shortest local prefix of any target in this scope.
    pub fn min_local_prefix_blocks(&self) -> usize {
        self.min_local_prefix_blocks
    }

    /// The longest local prefix of any target in this scope; no target can use a
    /// continuation that starts beyond it.
    pub fn max_local_prefix_blocks(&self) -> usize {
        self.max_local_prefix_blocks
    }

    /// Whether some target fetches within an island, so sources need their topology.
    pub fn needs_islands(&self) -> bool {
        self.islands != IslandScope::Unused
    }

    fn covers(&self, domain: u64, island: u64) -> bool {
        self.islands == IslandScope::Any || self.islands == IslandScope::One(domain, island)
    }
}

fn island(topology: &[(u64, u64)], domain: u64) -> Option<u64> {
    topology
        .iter()
        .find_map(|&(label, value)| (label == domain).then_some(value))
}

/// One eligible KV source as the router resolved it for a selection: who holds the blocks,
/// which request blocks it covers, the hashed hint worker type, the worker it is attached to
/// (which never fetches from it), and its topology labels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedTransferSource {
    /// The source.
    pub source: KvTransferCandidateSource,
    /// The request block the source's coverage starts at: 0 for a root prefix, the interval
    /// start for a continuation a destination can use once its local prefix reaches it.
    pub start: usize,
    /// The request block the source's coverage ends at (exclusive): the prefix length a
    /// destination fetching from it ends up with.
    pub prefix_blocks: usize,
    /// Hashed hint worker type the source serves.
    pub worker_type: u64,
    /// The worker this source belongs to; it never fetches from it.
    pub attachment: Option<WorkerWithDpRank>,
    /// `(domain, value)` topology labels, hashed.
    pub topology: Vec<(u64, u64)>,
}

/// The source a target fetches from, and the resulting prefix length in blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvTransferSourceChoice {
    /// The source the target fetches from.
    pub source: KvTransferCandidateSource,
    /// The prefix the target holds after fetching, in blocks.
    pub prefix_blocks: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct RankedSource {
    choice: KvTransferSourceChoice,
    /// The worker this source belongs to, which never fetches from it.
    attachment: Option<WorkerWithDpRank>,
}

impl RankedSource {
    /// A longer prefix wins, then the lower source.
    fn outranks(&self, other: &Self) -> bool {
        (
            self.choice.prefix_blocks,
            std::cmp::Reverse(self.choice.source),
        ) > (
            other.choice.prefix_blocks,
            std::cmp::Reverse(other.choice.source),
        )
    }

    fn shares_attachment(&self, other: &Self) -> bool {
        self.attachment.is_some() && self.attachment == other.attachment
    }
}

/// A group's best source and the best one attached to a different worker, so
/// the best source not attached to any given target is one of the two.
#[derive(Clone, Copy, PartialEq, Eq)]
struct TopSources {
    best: RankedSource,
    runner_up: Option<RankedSource>,
}

impl TopSources {
    fn offer(&mut self, source: RankedSource) {
        if source.outranks(&self.best) {
            if !source.shares_attachment(&self.best) {
                self.runner_up = Some(self.best);
            }
            self.best = source;
        } else if !source.shares_attachment(&self.best)
            && self
                .runner_up
                .is_none_or(|runner_up| source.outranks(&runner_up))
        {
            self.runner_up = Some(source);
        }
    }

    fn best_for(&self, target: WorkerWithDpRank) -> Option<KvTransferSourceChoice> {
        if self.best.attachment == Some(target) {
            self.runner_up.map(|source| source.choice)
        } else {
            Some(self.best.choice)
        }
    }
}

/// Root-only queries keep the existing inline top two. Continuations retain
/// cumulative top two choices at each start depth where the ranking changes.
/// Expired intervals need no removal: their ends rank below every live interval.
enum SourceBucket {
    Root(TopSources),
    Continuations(Vec<(usize, TopSources)>),
}

impl SourceBucket {
    /// Offers must arrive in nondecreasing start order.
    fn offer(entry: Entry<'_, impl Hash + Eq, Self>, start: usize, source: RankedSource) {
        let bucket = match entry {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let top = TopSources {
                    best: source,
                    runner_up: None,
                };
                entry.insert(if start == 0 {
                    Self::Root(top)
                } else {
                    Self::Continuations(vec![(start, top)])
                });
                return;
            }
        };
        match bucket {
            Self::Root(top) if start == 0 => top.offer(source),
            Self::Root(top) => {
                let mut next = *top;
                next.offer(source);
                if next != *top {
                    *bucket = Self::Continuations(vec![(0, *top), (start, next)]);
                }
            }
            Self::Continuations(by_start) => {
                if let Some((last_start, top)) = by_start.last_mut() {
                    debug_assert!(start >= *last_start);
                    let mut next = *top;
                    next.offer(source);
                    if start == *last_start {
                        *top = next;
                    } else if next != *top {
                        by_start.push((start, next));
                    }
                }
            }
        }
    }

    fn best_for(
        &self,
        worker: WorkerWithDpRank,
        local_prefix: usize,
    ) -> Option<KvTransferSourceChoice> {
        match self {
            Self::Root(top) => top.best_for(worker),
            Self::Continuations(by_start) => {
                let idx = by_start.partition_point(|(start, _)| *start <= local_prefix);
                by_start
                    .get(idx.checked_sub(1)?)
                    .and_then(|(_, top)| top.best_for(worker))
            }
        }
    }
}

#[derive(Default)]
struct SourceBuckets {
    by_type: FxHashMap<u64, SourceBucket>,
    by_island: FxHashMap<(u64, u64, u64), SourceBucket>,
}

impl SourceBuckets {
    fn offer(
        &mut self,
        scope: &KvTransferScope,
        source: &ResolvedTransferSource,
        ranked: RankedSource,
    ) {
        if scope.any_island {
            SourceBucket::offer(self.by_type.entry(source.worker_type), source.start, ranked);
        }
        for &(domain, value) in &source.topology {
            if scope.covers(domain, value) {
                SourceBucket::offer(
                    self.by_island.entry((source.worker_type, domain, value)),
                    source.start,
                    ranked,
                );
            }
        }
    }
}

/// The eligible sources of one request, grouped by hint role, topology and, for Disk,
/// remote fetch protocol. Each receiver checks only the protocol buckets its DP rank advertises.
pub struct KvTransferSourceSummary {
    legacy: SourceBuckets,
    disk: FxHashMap<String, SourceBuckets>,
    scope: KvTransferScope,
}

impl KvTransferSourceSummary {
    /// Summarize the device and host-pinned offers usable by targets in `scope`.
    pub fn new(
        sources: impl IntoIterator<Item = ResolvedTransferSource>,
        scope: KvTransferScope,
    ) -> Self {
        Self::with_snapshot(sources, scope, None)
    }

    /// Summarize sources using the immutable snapshot that supplied their Disk capabilities.
    pub fn with_snapshot(
        sources: impl IntoIterator<Item = ResolvedTransferSource>,
        scope: KvTransferScope,
        snapshot: Option<&ResidencyRoutingSnapshot>,
    ) -> Self {
        let mut summary = Self {
            legacy: SourceBuckets::default(),
            disk: FxHashMap::default(),
            scope,
        };
        // Buckets take offers in nondecreasing start order: roots first, then continuations.
        let mut sources: Vec<_> = sources.into_iter().collect();
        sources.sort_by_key(|source| source.start);
        for source in sources {
            let ranked = RankedSource {
                choice: KvTransferSourceChoice {
                    source: source.source,
                    prefix_blocks: source.prefix_blocks,
                },
                attachment: source.attachment,
            };
            if let KvTransferCandidateSource::DiskCacheOwner(owner) = source.source {
                let Some(disk) = snapshot.and_then(|snapshot| snapshot.disk_hint_source(owner))
                else {
                    continue;
                };
                for protocol in &disk.metadata.remote_fetch_capabilities.disk {
                    if protocol.is_empty() {
                        continue;
                    }
                    if let Some(buckets) = summary.disk.get_mut(protocol) {
                        buckets.offer(&summary.scope, &source, ranked);
                    } else {
                        let mut buckets = SourceBuckets::default();
                        buckets.offer(&summary.scope, &source, ranked);
                        summary.disk.insert(protocol.clone(), buckets);
                    }
                }
            } else {
                summary.legacy.offer(&summary.scope, &source, ranked);
            }
        }
        summary
    }

    /// The best device or host-pinned offer for this target's local frontier.
    pub fn source_for(
        &self,
        worker: WorkerWithDpRank,
        target: KvTransferTarget,
        local_prefix_blocks: usize,
    ) -> Option<KvTransferSourceChoice> {
        self.source_for_target(
            worker,
            target,
            local_prefix_blocks,
            local_prefix_blocks,
            None,
        )
    }

    /// The best offer usable by the target's exact rank, including compatible Disk offers.
    pub fn source_for_keys(
        &self,
        worker: WorkerWithDpRank,
        keys: &WorkerKvTransferKeys,
        local_prefix_blocks: usize,
        local_disk_prefix_blocks: usize,
    ) -> Option<KvTransferSourceChoice> {
        let disk = (!self.disk.is_empty())
            .then(|| keys.remote_fetch_for_rank(worker.dp_rank))
            .flatten();
        self.source_for_target(
            worker,
            keys.target()?,
            local_prefix_blocks,
            local_disk_prefix_blocks,
            disk,
        )
    }

    fn source_for_target(
        &self,
        worker: WorkerWithDpRank,
        target: KvTransferTarget,
        local_prefix_blocks: usize,
        local_disk_prefix_blocks: usize,
        capabilities: Option<&RemoteFetchCapabilities>,
    ) -> Option<KvTransferSourceChoice> {
        debug_assert!(local_prefix_blocks >= self.scope.min_local_prefix_blocks);
        let pick = |buckets: &SourceBuckets, within: Option<(u64, u64)>, prefix_blocks| {
            let bucket = match within {
                Some((domain, island)) => {
                    buckets.by_island.get(&(target.worker_type, domain, island))
                }
                None => buckets.by_type.get(&target.worker_type),
            }?;
            bucket
                .best_for(worker, prefix_blocks)
                .filter(|choice| choice.prefix_blocks > prefix_blocks)
        };
        let best_in = |within| {
            let mut best = pick(&self.legacy, within, local_prefix_blocks);
            if let Some(capabilities) = capabilities {
                for protocol in &capabilities.disk {
                    let Some(choice) = self
                        .disk
                        .get(protocol)
                        .and_then(|buckets| pick(buckets, within, local_disk_prefix_blocks))
                    else {
                        continue;
                    };
                    if best.is_none_or(|best| {
                        choice.prefix_blocks > best.prefix_blocks
                            || (choice.prefix_blocks == best.prefix_blocks
                                && matches!(
                                    best.source,
                                    KvTransferCandidateSource::DiskCacheOwner(_)
                                )
                                && choice.source < best.source)
                    }) {
                        best = Some(choice);
                    }
                }
            }
            best
        };
        let Some(domain) = target.transfer_domain else {
            return best_in(None);
        };
        target
            .transfer_island
            .and_then(|island| best_in(Some((domain, island))))
            .or_else(|| target.preferred.then(|| best_in(None)).flatten())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scope_keeps_one_island_until_targets_differ() {
        let target = |island| KvTransferTarget {
            worker_type: 1,
            transfer_domain: Some(2),
            transfer_island: Some(island),
            preferred: false,
        };
        let one = KvTransferScope::of([(target(3), 0), (target(3), 1)]);
        assert!(one.covers(2, 3) && !one.covers(2, 4) && !one.covers(5, 3));
        let both = KvTransferScope::of([(target(3), 0), (target(4), 0)]);
        assert!(both.covers(2, 3) && both.covers(2, 6));
    }
}
