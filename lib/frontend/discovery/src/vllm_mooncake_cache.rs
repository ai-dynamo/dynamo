// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared KV cache client for the Mooncake pool of vLLM's `MooncakeStoreConnector`.
//!
//! The Mooncake master publishes an event when a pool object is stored or removed. vLLM names an
//! object after its prefix hash of the block, which the router cannot compute from a request's
//! tokens. vLLM's own KV events carry that hash next to the block's tokens, so the router learns
//! which hash each block has from the stored events its KV index applies
//! ([`SharedKvCache::stored_block_observer`]), and keeps it after every worker evicted the block.
//!
//! Every worker can load a pool object, so the hits are one set of block positions for the
//! request, not per worker.
//!
//! Requests read the index while events write it, so no lock is held for longer than a few entries
//! take: the maps are split into shards, each with its own lock, and old entries are dropped a few
//! at a time.

use std::collections::hash_map::Entry;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::time::Duration;

use async_trait::async_trait;
use dashmap::DashMap;
use dynamo_kv_hashing::{ExternalSequenceBlockHash, LocalBlockHash, compute_hash_v2};
use dynamo_kv_indexer::host::{KvRouterError, StoredBlockObserver};
use dynamo_router_host::metrics::RoutingOverheadMetrics;
use dynamo_runtime::protocols::EndpointId;
use dynamo_runtime::transports::zmq::sockets::{connect_sub_socket, multipart_message};
use dynamo_scheduler::host::SharedKvCache;
use dynamo_worker_selection::host::SharedCacheHits;
use futures::StreamExt;
use indexmap::IndexMap;
use parking_lot::{Mutex, RwLock};
use rustc_hash::{FxBuildHasher, FxHashMap};
use tokio::time::Instant;
use tokio_util::sync::{CancellationToken, DropGuard};

use crate::shared_cache::{MooncakeObjectEvent, parse_mooncake_event_frames, tenant_or_default};

const RECONNECT_DELAY: Duration = Duration::from_secs(1);
/// The KV cache group whose objects make a block loadable: vLLM's first, full-attention group.
/// The other groups of a hybrid model store shorter spans under the same block hash.
const ATTENTION_GROUP: &str = "0";
/// Past this many objects the blocks of further ones get no credit, until others are removed. A
/// guard against running out of memory: an object takes up to 95 bytes here and the block it holds
/// up to 125, so about 7 GB at the limit. With objects of 125 KB that is a pool of 4 TB.
const MAX_OBJECTS: usize = if cfg!(test) { 20_000 } else { 32_000_000 };
/// A block that is not in the pool stays known until this many others were learned after it. Its
/// object is usually stored soon after the block is learned, and it can come back later.
const KEEP_LEARNED: u64 = if cfg!(test) { 1_000 } else { 4_000_000 };
/// Objects stored before the share that is not of the key prefix says something.
const PREFIX_SAMPLE: u64 = 1_000;
/// How long an index is kept after its last router, for workers that restart. Loading a large model
/// can take 20 minutes.
const KEEP_UNUSED: Duration = Duration::from_secs(30 * 60);
/// How often that is checked.
const CHECK_UNUSED: Duration = Duration::from_secs(60);
/// How many learned blocks are looked at, and dropped if old, for each new one. With 4, the index
/// holds at most a third more blocks than it has to keep.
const SWEEP_STEPS: usize = 4;
/// A map this many times smaller than the pool grows in well under a millisecond.
const SHARDS: usize = if cfg!(test) { 4 } else { 1024 };

/// The deployment prefix and the block hash that a vLLM object key names, or `None` for a key
/// of another writer or KV cache group. vLLM writes
/// `[cache_prefix@]model[namespace]@tp_rank:T@..@group:G@<block hash as hex>`; the fields in
/// between differ between its versions. Its KV events carry the low 64 bits of the hash.
fn parse_object_key(key: &str) -> Option<(&str, u64)> {
    let (rest, hash) = key.rsplit_once('@')?;
    let (rest, group) = rest.rsplit_once("@group:")?;
    let (prefix, _) = rest.rsplit_once("@tp_rank:")?;
    if group != ATTENTION_GROUP || !hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return None;
    }
    let low = hash.get(hash.len().checked_sub(16)?..)?;
    Some((prefix, u64::from_str_radix(low, 16).ok()?))
}

/// Whether an object of `deployment`, the `[cache_prefix@]model[namespace]` part of its key, is
/// one of `prefix`: all of that part, or its start up to an `@`. So `team` is every model of the
/// cache prefix `team`, `team@model` is one of them, and neither is `team2@model`.
fn has_prefix(deployment: &str, prefix: &str) -> bool {
    let rest = deployment.strip_prefix(prefix.strip_suffix('@').unwrap_or(prefix));
    rest.is_some_and(|rest| rest.is_empty() || rest.starts_with('@'))
}

/// The block an object holds a part of, and the storage media it is on.
struct PoolObject {
    block: u64,
    media: u8,
}

fn medium_bit(medium: Option<&str>) -> u8 {
    match medium {
        Some("disk") => 2,
        _ => 1,
    }
}

/// A block as the router knows it: vLLM's hash of its parent, and its own token hash.
type LearnedKey = (Option<u64>, LocalBlockHash);

/// What vLLM calls a block, and when the router last heard of it.
struct LearnedBlock {
    block: u64,
    /// The value of [`PoolIndex::learned_blocks`] at the time.
    learned_at: u64,
}

/// Part of the learned blocks. The sweep goes round them by position, so it needs no other list.
#[derive(Default)]
struct LearnedShard {
    blocks: IndexMap<LearnedKey, LearnedBlock, FxBuildHasher>,
    next_to_sweep: usize,
}

impl LearnedShard {
    /// Looks at the next few blocks and drops those that are old and not in the pool. Returns how
    /// many it looked at.
    fn sweep(&mut self, now: u64, in_pool: impl Fn(u64) -> bool) -> usize {
        for step in 0..SWEEP_STEPS {
            if self.next_to_sweep >= self.blocks.len() {
                self.next_to_sweep = 0;
            }
            let Some((_, known)) = self.blocks.get_index(self.next_to_sweep) else {
                return step;
            };
            if now.saturating_sub(known.learned_at) > KEEP_LEARNED && !in_pool(known.block) {
                self.blocks.swap_remove_index(self.next_to_sweep);
            } else {
                self.next_to_sweep += 1;
            }
        }
        SWEEP_STEPS
    }
}

/// A map in parts, each behind its own lock.
struct Shards<T>(Box<[RwLock<T>]>);

impl<T: Default> Default for Shards<T> {
    fn default() -> Self {
        Self((0..SHARDS).map(|_| RwLock::default()).collect())
    }
}

impl<T: Default> Shards<T> {
    /// The part for `hash`, the same for equal hashes. Mixed, so that hashes close to each other
    /// do not crowd into a few parts.
    fn of(&self, hash: u64) -> &RwLock<T> {
        let mixed = hash.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32;
        &self.0[mixed as usize % SHARDS]
    }

    fn clear(&self) {
        for shard in &self.0 {
            let old = std::mem::take(&mut *shard.write());
            // Freed without the lock.
            drop(old);
        }
    }
}

/// Where the event stream is. Only the subscriber uses it.
#[derive(Default)]
struct StreamState {
    last_sequence: Option<u64>,
    objects: usize,
    warned_full: bool,
    /// Objects stored so far, and how many of them were not of the key prefix.
    seen: u64,
    skipped: u64,
    warned_skipped: bool,
}

impl StreamState {
    /// True once, when over half of enough objects were skipped.
    fn mostly_skipped(&mut self) -> bool {
        let mostly = self.seen >= PREFIX_SAMPLE && self.skipped * 2 > self.seen;
        mostly && !std::mem::replace(&mut self.warned_skipped, true)
    }
}

/// What one batch did beside updating the pool contents.
#[derive(Debug, Default, PartialEq)]
struct Applied {
    /// Batches were missed, so the pool contents were forgotten.
    missed: bool,
    /// Objects not tracked, because [`MAX_OBJECTS`] are.
    untracked: u64,
}

/// What is in the pool, and what vLLM calls the blocks of a request.
///
/// A request can see a batch of events half applied, or the pool half forgotten. Its hits are a
/// hint, and the engine loads what is there.
///
/// Lock order: `stream`, then a shard of `objects` or of `learned`, never both, then a shard of
/// `blocks`. Never two shards of one map. A request holds one lock at a time.
#[derive(Default)]
struct PoolIndex {
    stream: Mutex<StreamState>,
    /// Stored objects, by a hash of their key.
    objects: Shards<FxHashMap<u64, PoolObject>>,
    /// How many objects are stored for each vLLM block hash. One makes the block loadable.
    blocks: Shards<FxHashMap<u64, u32>>,
    /// vLLM's hash of each block seen.
    learned: Shards<LearnedShard>,
    /// How many new blocks were learned so far.
    learned_blocks: AtomicU64,
    /// The most learned blocks that learning one more has looked at.
    #[cfg(test)]
    most_swept: std::sync::atomic::AtomicUsize,
}

impl PoolIndex {
    fn learned_shard(&self, &(parent, tokens): &LearnedKey) -> &RwLock<LearnedShard> {
        self.learned
            .of(parent.unwrap_or_default().rotate_left(32) ^ tokens.0)
    }

    fn in_pool(&self, block: u64) -> bool {
        self.blocks.of(block).read().contains_key(&block)
    }

    fn learn(
        &self,
        parent: Option<ExternalSequenceBlockHash>,
        blocks: impl Iterator<Item = (LocalBlockHash, ExternalSequenceBlockHash)>,
    ) {
        let mut parent = parent.map(|parent| parent.0);
        for (tokens, ExternalSequenceBlockHash(block)) in blocks {
            let key = (parent, tokens);
            let now = self.learned_blocks.load(Ordering::Relaxed);
            let known = LearnedBlock {
                block,
                learned_at: now,
            };
            let mut shard = self.learned_shard(&key).write();
            if shard.blocks.insert(key, known).is_none() {
                self.learned_blocks.fetch_add(1, Ordering::Relaxed);
                let _swept = shard.sweep(now, |block| self.in_pool(block));
                #[cfg(test)]
                self.most_swept.fetch_max(_swept, Ordering::Relaxed);
            }
            parent = Some(block);
        }
    }

    fn forget_objects(&self, stream: &mut StreamState) {
        self.objects.clear();
        self.blocks.clear();
        stream.objects = 0;
        stream.warned_full = false;
    }

    /// Returns whether the object is tracked.
    fn store(&self, stream: &mut StreamState, key: &str, block: u64, medium: u8) -> bool {
        let key = compute_hash_v2(key.as_bytes(), 0);
        match self.objects.of(key).write().entry(key) {
            Entry::Occupied(mut object) => object.get_mut().media |= medium,
            Entry::Vacant(_) if stream.objects >= MAX_OBJECTS => return false,
            Entry::Vacant(object) => {
                object.insert(PoolObject {
                    block,
                    media: medium,
                });
                stream.objects += 1;
                *self.blocks.of(block).write().entry(block).or_default() += 1;
            }
        }
        true
    }

    fn remove(&self, stream: &mut StreamState, key: &str, medium: u8) {
        let key = compute_hash_v2(key.as_bytes(), 0);
        let mut objects = self.objects.of(key).write();
        let Entry::Occupied(mut object) = objects.entry(key) else {
            return;
        };
        object.get_mut().media &= !medium;
        if object.get().media != 0 {
            return;
        }
        let block = object.remove().block;
        stream.objects -= 1;
        if let Entry::Occupied(mut count) = self.blocks.of(block).write().entry(block) {
            *count.get_mut() -= 1;
            if *count.get() == 0 {
                count.remove();
            }
        }
    }

    /// Applies one batch. The master does not replay events, so after a missing batch the pool
    /// contents are unknown: they are forgotten and build up again from what is stored next.
    fn apply(
        &self,
        key_prefix: Option<&str>,
        sequence: u64,
        events: &[MooncakeObjectEvent],
    ) -> Applied {
        let stream = &mut *self.stream.lock();
        let mut untracked = 0;
        let last = stream.last_sequence.replace(sequence);
        if last == Some(sequence) {
            return Applied::default();
        }
        let missed = last.is_some_and(|last| sequence != last.wrapping_add(1));
        if missed {
            self.forget_objects(stream);
        }
        for event in events {
            if tenant_or_default(&event.tenant_id) != tenant_or_default("") {
                continue;
            }
            if event.event_type == "cleared" {
                self.forget_objects(stream);
                continue;
            }
            let Some(key) = event.object_key.as_deref() else {
                continue;
            };
            let Some((prefix, block)) = parse_object_key(key) else {
                continue;
            };
            stream.seen += u64::from(event.event_type == "stored");
            if let Some(expected) = key_prefix.filter(|expected| !has_prefix(prefix, expected)) {
                stream.skipped += u64::from(event.event_type == "stored");
                if stream.mostly_skipped() {
                    tracing::warn!(
                        key_prefix = expected,
                        skipped = stream.skipped,
                        seen = stream.seen,
                        example = prefix,
                        "Most objects of the Mooncake pool are not of the key prefix and get no credit. This is right only if other deployments fill most of the pool"
                    );
                }
                continue;
            }
            let medium = medium_bit(event.medium.as_deref());
            match event.event_type.as_str() {
                "stored" if !self.store(stream, key, block, medium) => untracked += 1,
                "removed" => self.remove(stream, key, medium),
                _ => {}
            }
        }
        if untracked > 0 && !std::mem::replace(&mut stream.warned_full, true) {
            tracing::warn!(
                MAX_OBJECTS,
                "The router tracks as many Mooncake objects as it can; it gives the blocks of further ones no credit until others are removed"
            );
        }
        Applied { missed, untracked }
    }

    /// The positions of the request's blocks that are in the pool. A block vLLM's hash is not
    /// known for ends the walk, because the hashes after it depend on it.
    fn hits(&self, block_hashes: &[LocalBlockHash]) -> Vec<Range<u32>> {
        let mut hits: Vec<Range<u32>> = Vec::new();
        let mut parent = None;
        for (position, &tokens) in (0u32..).zip(block_hashes) {
            let key = (parent, tokens);
            let shard = self.learned_shard(&key).read();
            let Some(&LearnedBlock { block, .. }) = shard.blocks.get(&key) else {
                break;
            };
            drop(shard);
            if self.in_pool(block) {
                match hits.last_mut() {
                    Some(run) if run.end == position => run.end += 1,
                    _ => hits.push(position..position + 1),
                }
            }
            parent = Some(block);
        }
        hits
    }
}

/// The indexes of vLLM Mooncake pools, one per worker endpoint, shared by the endpoint's routers.
///
/// An index outlives its last router by [`KEEP_UNUSED`]. All workers of an endpoint can restart at
/// once while the pool keeps its blocks, and the Mooncake master does not announce those again: a
/// new index would give no credit for them until they are stored once more.
#[derive(Clone, Default)]
pub struct VllmMooncakeCaches(Arc<DashMap<EndpointId, Arc<VllmMooncakeSharedKvCache>>>);

impl VllmMooncakeCaches {
    /// The index of `endpoint`. The first call starts it, with a subscriber to
    /// `kv_events_endpoint` ([`VllmMooncakeSharedKvCache::start_subscriber`]) that also stops with
    /// `stop`.
    pub fn get_or_start(
        &self,
        endpoint: EndpointId,
        kv_events_endpoint: String,
        key_prefix: Option<String>,
        stop: &CancellationToken,
    ) -> Arc<VllmMooncakeSharedKvCache> {
        let cache = self.0.entry(endpoint.clone()).or_insert_with(|| {
            let cache = VllmMooncakeSharedKvCache::new(stop);
            cache.start_subscriber(kv_events_endpoint, key_prefix);
            let drop_unused = drop_unused(Arc::downgrade(&self.0), endpoint);
            let stop = stop.clone();
            tokio::spawn(async move { stop.run_until_cancelled(drop_unused).await });
            Arc::new(cache)
        });
        Arc::clone(&cache)
    }
}

/// Drop the index of `endpoint` once no router has used it for [`KEEP_UNUSED`].
async fn drop_unused(
    caches: Weak<DashMap<EndpointId, Arc<VllmMooncakeSharedKvCache>>>,
    endpoint: EndpointId,
) {
    let unused = |cache: &Arc<VllmMooncakeSharedKvCache>| Arc::strong_count(cache) == 1;
    let mut unused_since = None;
    loop {
        tokio::time::sleep(CHECK_UNUSED).await;
        let Some(caches) = caches.upgrade() else {
            return;
        };
        if !caches.get(&endpoint).is_some_and(|cache| unused(&cache)) {
            unused_since = None;
            continue;
        }
        let since = *unused_since.get_or_insert_with(Instant::now);
        // Asked again under the entry's lock: a router may have come back for it.
        if since.elapsed() >= KEEP_UNUSED && caches.remove_if(&endpoint, |_, c| unused(c)).is_some()
        {
            tracing::info!(
                %endpoint,
                unused_s = since.elapsed().as_secs(),
                "Dropped the index of the Mooncake pool: no router has used it. If the workers come back, blocks that are in the pool get no credit until they are stored again"
            );
            return;
        }
    }
}

/// Event-driven index of a vLLM Mooncake pool. When it is dropped, its subscriber stops.
pub struct VllmMooncakeSharedKvCache {
    index: Arc<PoolIndex>,
    subscriber: CancellationToken,
    _stop_subscriber: DropGuard,
}

impl VllmMooncakeSharedKvCache {
    /// The subscriber also stops when `cancellation_token` is cancelled.
    pub fn new(cancellation_token: &CancellationToken) -> Self {
        let subscriber = cancellation_token.child_token();
        Self {
            index: Arc::default(),
            _stop_subscriber: subscriber.clone().drop_guard(),
            subscriber,
        }
    }

    /// Follow the events that the Mooncake master publishes on `endpoint`. `key_prefix`: count
    /// only the objects of one deployment, in a pool that several use (see [`has_prefix`]).
    pub fn start_subscriber(&self, endpoint: String, key_prefix: Option<String>) {
        let subscriber = Subscriber {
            index: Arc::clone(&self.index),
            key_prefix,
        };
        let cancel = self.subscriber.clone();
        tokio::spawn(async move {
            let subscribe = subscriber.subscribe(&endpoint);
            cancel.run_until_cancelled(subscribe).await
        });
    }
}

/// Keeps an index up to date from the events of the Mooncake master. It does not keep the cache
/// itself, whose drop ends it.
struct Subscriber {
    index: Arc<PoolIndex>,
    key_prefix: Option<String>,
}

impl Subscriber {
    async fn subscribe(&self, endpoint: &str) {
        loop {
            {
                let stream = &mut *self.index.stream.lock();
                self.index.forget_objects(stream);
                stream.last_sequence = None;
            }
            match connect_sub_socket(endpoint, None).await {
                Ok(mut socket) => {
                    tracing::info!(%endpoint, "Connected to Mooncake KV events");
                    while let Some(message) = socket.next().await {
                        match message {
                            Ok(frames) => self.apply_frames(&multipart_message(frames)),
                            Err(error) => {
                                tracing::warn!(%endpoint, %error, "Mooncake KV event stream failed");
                                break;
                            }
                        }
                    }
                }
                Err(error) => {
                    tracing::warn!(%endpoint, %error, "Failed to connect to Mooncake KV events");
                }
            }
            record_error();
            tokio::time::sleep(RECONNECT_DELAY).await;
        }
    }

    fn apply_frames(&self, frames: &[Vec<u8>]) {
        match parse_mooncake_event_frames(frames) {
            Ok((sequence, events)) => {
                let key_prefix = self.key_prefix.as_deref();
                let applied = self.index.apply(key_prefix, sequence, &events);
                if applied.untracked > 0
                    && let Some(metrics) = RoutingOverheadMetrics::get()
                {
                    metrics.inc_shared_cache_untracked(applied.untracked);
                }
                if applied.missed {
                    record_error();
                    tracing::warn!(
                        sequence,
                        "Missed Mooncake KV events; forgot the pool contents"
                    );
                }
            }
            // The next batch that is read shows the gap this one leaves.
            Err(error) => {
                record_error();
                tracing::warn!(%error, "Dropping invalid Mooncake KV event frame");
            }
        }
    }
}

fn record_error() {
    if let Some(metrics) = RoutingOverheadMetrics::get() {
        metrics.inc_shared_cache_errors();
    }
}

impl StoredBlockObserver for PoolIndex {
    fn stored(
        &self,
        parent: Option<ExternalSequenceBlockHash>,
        blocks: &mut dyn Iterator<Item = (LocalBlockHash, ExternalSequenceBlockHash)>,
    ) {
        self.learn(parent, blocks);
    }
}

#[async_trait]
impl SharedKvCache for VllmMooncakeSharedKvCache {
    async fn check_blocks(
        &self,
        _tokens: &[u32],
        _block_size: u32,
        _cache_namespace: Option<&str>,
        block_hashes: &[LocalBlockHash],
    ) -> Result<SharedCacheHits, KvRouterError> {
        let hits = self.index.hits(block_hashes);
        Ok(SharedCacheHits::from_ranges(hits))
    }

    fn stored_block_observer(&self) -> Option<Arc<dyn StoredBlockObserver>> {
        Some(self.index.clone())
    }
}

#[cfg(test)]
#[path = "vllm_mooncake_cache_tests.rs"]
mod tests;
