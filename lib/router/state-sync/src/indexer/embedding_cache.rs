// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{BTreeSet, HashMap, HashSet, VecDeque},
    sync::{
        Arc, OnceLock, Weak,
        atomic::{AtomicBool, Ordering},
    },
};

use dashmap::DashMap;
use dynamo_router_protocol::worker::WorkerId;
use dynamo_runtime::{
    component::Endpoint,
    discovery::{
        Discovery, DiscoveryEvent, DiscoveryInstanceId, DiscoveryQuery, EventChannelQuery,
    },
    pipeline::MultimodalCacheIndex,
    traits::DistributedRuntimeProvider,
    transports::event_plane::EventSubscriber,
};
use futures::StreamExt;
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;

use dynamo_frontend_protocols::worker::{
    llm_backend::PreprocessedRequest, preprocessor::MultimodalData,
};
use serde::{Deserialize, Serialize};

pub const MULTIMODAL_EMBEDDING_CACHE_SUBJECT: &str = "multimodal_embedding_cache";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultimodalEmbeddingCacheUpdate {
    pub added_keys: Vec<String>,
    pub removed_keys: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultimodalEmbeddingCacheEvent {
    pub worker_id: u64,
    pub update: MultimodalEmbeddingCacheUpdate,
}

fn multimodal_cache_key_from_url(url: &str) -> String {
    blake3::hash(url.as_bytes()).to_hex().to_string()
}

pub fn preprocessed_multimodal_cache_keys(request: &PreprocessedRequest) -> Vec<String> {
    let Some(items) = request
        .multi_modal_data
        .as_ref()
        .and_then(|media| media.get("image_url"))
    else {
        return Vec::new();
    };

    let mut keys = Vec::with_capacity(items.len());
    for item in items {
        match item {
            MultimodalData::Url(url) => keys.push(multimodal_cache_key_from_url(url.as_str())),
            MultimodalData::RawUrl(url) => keys.push(multimodal_cache_key_from_url(url)),
            MultimodalData::Decoded(descriptor) => {
                if let Some(key) = descriptor.content_hash_key() {
                    keys.push(key.to_string());
                }
            }
            MultimodalData::UuidOnly(_) | MultimodalData::Json(_) => {}
        }
    }
    keys.sort();
    keys.dedup();
    keys
}

const RECONNECT_BACKOFF: std::time::Duration = std::time::Duration::from_secs(5);

/// How many removed publishers to remember, so that their queued events are ignored.
const MAX_REMOVED: usize = 1024;

type PublisherId = u64;

/// A restarted worker can keep its worker ID, so each of its publishers holds its own keys.
type Holder = (WorkerId, PublisherId);

#[derive(Default)]
struct Publishers {
    /// Finds the holders to remove by publisher, and by worker as a range.
    workers: HashMap<PublisherId, WorkerId>,
    holders: BTreeSet<Holder>,
    listed: HashSet<PublisherId>,
    removed: HashSet<PublisherId>,
    removed_order: VecDeque<PublisherId>,
}

#[derive(Clone, Default)]
pub struct EmbeddingCacheIndexer {
    key_workers: Arc<DashMap<String, BTreeSet<Holder>>>,
    worker_cache_keys: Arc<DashMap<Holder, HashSet<String>>>,
    /// Locked for every write, so that the two maps above stay in step.
    publishers: Arc<parking_lot::Mutex<Publishers>>,
    started: Arc<AtomicBool>,
}

type SharedIndexerKey = (u64, String);
type SharedIndexerMap = HashMap<SharedIndexerKey, Weak<dyn MultimodalCacheIndex>>;

static SHARED_INDEXERS: OnceLock<Mutex<SharedIndexerMap>> = OnceLock::new();

fn shared_indexer(
    indexers: &mut SharedIndexerMap,
    indexer_key: &SharedIndexerKey,
) -> Option<Arc<dyn MultimodalCacheIndex>> {
    indexers.retain(|_, indexer| indexer.strong_count() > 0);
    indexers.get(indexer_key).and_then(Weak::upgrade)
}

pub async fn try_build_cache_indexer(endpoint: &Endpoint) -> Option<Arc<dyn MultimodalCacheIndex>> {
    let indexer_key = (endpoint.drt().connection_id(), endpoint.id().to_string());
    let mut indexers = SHARED_INDEXERS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .await;

    if let Some(indexer) = shared_indexer(&mut indexers, &indexer_key) {
        return Some(indexer);
    }

    match EmbeddingCacheIndexer::for_endpoint(endpoint).await {
        Ok(indexer) => {
            let indexer: Arc<dyn MultimodalCacheIndex> = indexer;
            indexers.insert(indexer_key, Arc::downgrade(&indexer));
            Some(indexer)
        }
        Err(error) => {
            tracing::warn!(
                error = %error,
                "embedding cache indexer subscriber not available; skipping cache-state sync"
            );
            None
        }
    }
}

impl EmbeddingCacheIndexer {
    pub async fn for_endpoint(endpoint: &Endpoint) -> anyhow::Result<Arc<Self>> {
        let indexer = Arc::new(Self::default());
        indexer.start_subscriber(endpoint).await?;
        Ok(indexer)
    }

    pub fn workers_with_cached_keys<'a, I>(&self, cache_keys: I) -> Vec<WorkerId>
    where
        I: IntoIterator<Item = &'a str>,
    {
        self.worker_cache_key_hits(cache_keys)
            .into_iter()
            .map(|(worker_id, _hits)| worker_id)
            .collect()
    }

    pub fn worker_cache_key_hits<'a, I>(&self, cache_keys: I) -> Vec<(WorkerId, usize)>
    where
        I: IntoIterator<Item = &'a str>,
    {
        let requested = cache_keys.into_iter().collect::<HashSet<_>>();
        if requested.is_empty() {
            return Vec::new();
        }

        // Partial cache hits are useful: for a request with multiple images,
        // a worker that already has some embeddings can still avoid work.
        // Count per-worker hits across the de-duplicated requested keys, then
        // prefer workers with more hits.
        let mut worker_hits = HashMap::<WorkerId, usize>::with_capacity(requested.len());
        for key in requested {
            if let Some(holders) = self.key_workers.get(key) {
                // The holders of one worker are adjacent, and together they are one hit.
                let mut last = None;
                let workers = holders.iter().map(|(worker_id, _)| *worker_id);
                for worker_id in workers.filter(|id| last.replace(*id) != Some(*id)) {
                    *worker_hits.entry(worker_id).or_default() += 1;
                }
            }
        }

        let mut worker_hits = worker_hits.into_iter().collect::<Vec<_>>();
        worker_hits.sort_by(|(left_id, left_hits), (right_id, right_hits)| {
            right_hits
                .cmp(left_hits)
                .then_with(|| left_id.cmp(right_id))
        });
        worker_hits
    }

    /// Apply an event, unless discovery has removed its publisher.
    ///
    /// An unknown publisher is accepted, because its first event can arrive before its record.
    pub fn apply_event(&self, publisher_id: PublisherId, event: &MultimodalEmbeddingCacheEvent) {
        let mut publishers = self.publishers.lock();
        if publishers.removed.contains(&publisher_id) {
            return;
        }
        publishers.workers.insert(publisher_id, event.worker_id);
        publishers.holders.insert((event.worker_id, publisher_id));
        self.apply_delta(
            (event.worker_id, publisher_id),
            event.update.added_keys.iter().cloned().collect(),
            event.update.removed_keys.iter().cloned().collect(),
        );
    }

    pub fn remove_worker(&self, worker_id: WorkerId) {
        let publishers = &mut *self.publishers.lock();
        let holders = publishers
            .holders
            .range((worker_id, 0)..=(worker_id, u64::MAX));
        for holder in holders.copied().collect::<Vec<_>>() {
            self.remove_holder(publishers, holder);
        }
    }

    fn remove_holder(&self, publishers: &mut Publishers, holder: Holder) {
        publishers.workers.remove(&holder.1);
        publishers.holders.remove(&holder);
        let keys = self.worker_cache_keys.remove(&holder);
        for key in keys.into_iter().flat_map(|(_, keys)| keys) {
            self.remove_worker_from_key(&key, holder);
        }
    }

    fn apply_discovery(&self, change: DiscoveryEvent) {
        let publishers = &mut *self.publishers.lock();
        let gone: Vec<_> = match change {
            DiscoveryEvent::Added(channel) => {
                let publisher_id = channel.instance_id();
                publishers.listed.insert(publisher_id);
                if publishers.removed.remove(&publisher_id) {
                    publishers.removed_order.retain(|id| *id != publisher_id);
                }
                return;
            }
            DiscoveryEvent::Removed(DiscoveryInstanceId::EventChannel(id)) => vec![id.instance_id],
            // A new watch reports what left before it started only by its absence.
            DiscoveryEvent::Resync(channels) => {
                let current = channels.iter().map(|c| c.instance_id()).collect();
                publishers.listed.difference(&current).copied().collect()
            }
            _ => return,
        };
        for publisher_id in gone {
            publishers.listed.remove(&publisher_id);
            publishers.removed.insert(publisher_id);
            publishers.removed_order.push_back(publisher_id);
            if let Some(worker_id) = publishers.workers.get(&publisher_id).copied() {
                self.remove_holder(publishers, (worker_id, publisher_id));
            }
        }
        let excess = publishers.removed_order.len().saturating_sub(MAX_REMOVED);
        for publisher_id in publishers.removed_order.drain(..excess) {
            publishers.removed.remove(&publisher_id);
        }
    }

    /// Follow the publisher records in a separate task, so that an outage does not stop events.
    async fn watch_publishers(
        indexer: Weak<Self>,
        discovery: Arc<dyn Discovery>,
        query: DiscoveryQuery,
    ) {
        while indexer.strong_count() > 0 {
            let ended: anyhow::Result<()> = async {
                // The backend can watch from its own task, which must end with this attempt.
                let token = CancellationToken::new();
                let _stop = token.clone().drop_guard();
                tracing::debug!(?query, "Watching embedding cache publishers");
                let mut changes = discovery.list_and_watch(query.clone(), Some(token)).await?;
                while let Some(change) = changes.next().await
                    && let Some(indexer) = indexer.upgrade()
                {
                    indexer.apply_discovery(change?);
                }
                Ok(())
            }
            .await;
            tracing::warn!(?ended, "Embedding cache publisher watch ended");
            tokio::time::sleep(RECONNECT_BACKOFF).await;
        }
    }

    pub async fn start_subscriber(self: &Arc<Self>, endpoint: &Endpoint) -> anyhow::Result<()> {
        if self.started.swap(true, Ordering::AcqRel) {
            tracing::debug!("Embedding cache indexer subscriber already started, skipping");
            return Ok(());
        }

        let cancellation_token = endpoint.drt().child_token();
        let endpoint = endpoint.clone();
        let subscriber = match EventSubscriber::for_endpoint(
            &endpoint,
            MULTIMODAL_EMBEDDING_CACHE_SUBJECT,
        )
        .await
        {
            Ok(subscriber) => subscriber.typed::<MultimodalEmbeddingCacheEvent>(),
            Err(error) => {
                self.started.store(false, Ordering::Release);
                return Err(error);
            }
        };

        let topic = MULTIMODAL_EMBEDDING_CACHE_SUBJECT;
        let query = EventChannelQuery::endpoint_topic(endpoint.id(), topic);
        let query = DiscoveryQuery::EventChannels(query);
        let discovery = endpoint.drt().discovery();
        let watch = Self::watch_publishers(Arc::downgrade(self), discovery, query);
        tokio::spawn(cancellation_token.clone().run_until_cancelled_owned(watch));

        let indexer = Arc::clone(self);
        tokio::spawn(async move {
            let mut subscriber = subscriber;

            'reconnect: loop {
                loop {
                    tokio::select! {
                        _ = cancellation_token.cancelled() => {
                            tracing::debug!("Embedding cache indexer subscriber cancelled");
                            break 'reconnect;
                        }
                        maybe_event = subscriber.next() => {
                            let Some(result) = maybe_event else {
                                tracing::warn!(
                                    "Embedding cache indexer stream ended; reconnecting"
                                );
                                break;
                            };

                            match result {
                                Ok((envelope, event)) => {
                                    indexer.apply_event(envelope.publisher_id, &event)
                                }
                                Err(error) => {
                                    tracing::warn!(
                                        "Error receiving multimodal embedding cache event: {error:?}; reconnecting"
                                    );
                                    break;
                                }
                            }
                        }
                    }
                }

                subscriber = loop {
                    tokio::select! {
                        _ = tokio::time::sleep(RECONNECT_BACKOFF) => {}
                        _ = cancellation_token.cancelled() => {
                            tracing::debug!("Embedding cache indexer subscriber cancelled");
                            break 'reconnect;
                        }
                    }

                    match EventSubscriber::for_endpoint(
                        &endpoint,
                        MULTIMODAL_EMBEDDING_CACHE_SUBJECT,
                    )
                    .await
                    {
                        Ok(subscriber) => {
                            break subscriber.typed::<MultimodalEmbeddingCacheEvent>();
                        }
                        Err(error) => {
                            tracing::warn!(
                                "Failed to reconnect embedding cache indexer subscriber (will retry): {error}"
                            );
                        }
                    }
                };
            }

            indexer.started.store(false, Ordering::Release);
        });

        Ok(())
    }

    fn apply_delta(
        &self,
        holder: Holder,
        added_keys: HashSet<String>,
        removed_keys: HashSet<String>,
    ) {
        let should_remove_worker_entry;

        {
            let mut worker_keys = self.worker_cache_keys.entry(holder).or_default();

            for key in removed_keys {
                if worker_keys.remove(&key) {
                    self.remove_worker_from_key(&key, holder);
                }
            }
            for key in added_keys {
                if worker_keys.insert(key.clone()) {
                    self.add_worker_to_key(key, holder);
                }
            }

            should_remove_worker_entry = worker_keys.is_empty();
        }

        if should_remove_worker_entry {
            self.worker_cache_keys
                .remove_if(&holder, |_, keys| keys.is_empty());
        }
    }

    fn add_worker_to_key(&self, key: String, holder: Holder) {
        self.key_workers.entry(key).or_default().insert(holder);
    }

    fn remove_worker_from_key(&self, key: &str, holder: Holder) {
        if let Some(mut workers) = self.key_workers.get_mut(key) {
            workers.remove(&holder);
        }
        self.key_workers
            .remove_if(key, |_, workers| workers.is_empty());
    }
}

impl MultimodalCacheIndex for EmbeddingCacheIndexer {
    fn workers_with_cache_key_hits(&self, cache_keys: &[String]) -> Vec<(WorkerId, usize)> {
        self.worker_cache_key_hits(cache_keys.iter().map(|key| key.as_str()))
    }

    fn remove_worker(&self, worker_id: WorkerId) {
        EmbeddingCacheIndexer::remove_worker(self, worker_id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_runtime::{
        DistributedRuntime, Runtime,
        component::DeviceType,
        discovery::{
            DiscoveryInstance, DiscoverySpec, DiscoveryStream, EventScope, EventTransport,
        },
        distributed::DistributedConfig,
        error::DynamoError,
        pipeline::{InstanceSelector, PushRouter, PushRouterOptions, RouterMode, SingleIn},
        protocols::maybe_error::MaybeError,
        transports::event_plane::EventPublisher,
    };
    use std::time::Duration;

    const W: WorkerId = 7;
    const OLD: PublisherId = 101;
    const NEW: PublisherId = 102;

    fn channel(publisher_id: PublisherId) -> DiscoveryInstance {
        DiscoveryInstance::EventChannel {
            scope: EventScope::Namespace {
                name: "ns".to_string(),
            },
            topic: MULTIMODAL_EMBEDDING_CACHE_SUBJECT.to_string(),
            instance_id: publisher_id,
            transport: EventTransport::nats("ns"),
        }
    }

    fn added(publisher_id: PublisherId) -> DiscoveryEvent {
        DiscoveryEvent::Added(channel(publisher_id))
    }

    fn removed(publisher_id: PublisherId) -> DiscoveryEvent {
        DiscoveryEvent::Removed(channel(publisher_id).id())
    }

    fn delta(worker_id: WorkerId, add: &[&str], evict: &[&str]) -> MultimodalEmbeddingCacheEvent {
        let keys = |keys: &[&str]| keys.iter().map(|key| key.to_string()).collect();
        MultimodalEmbeddingCacheEvent {
            worker_id,
            update: MultimodalEmbeddingCacheUpdate {
                added_keys: keys(add),
                removed_keys: keys(evict),
            },
        }
    }

    /// Worker `W` runs as publisher `old` and usually comes back under the same ID as `new`.
    ///
    /// `+old` and `-old` list and unlist a publisher, `=new` is a snapshot that lists only it, and
    /// `=` is an empty one. `-w` removes the worker, `old:a` adds a key and `old!a` evicts it.
    #[test]
    fn removed_publishers_lose_their_keys() {
        // A graceful shutdown removes the worker, waits, and only then drops the publisher.
        let cases = "
            live publisher                       | +old old:a                                        | a
            first event before the record        | old:a +old                                        | a
            first event before an old snapshot   | old:a = +old old:b                                | a b
            record never listed (ZMQ broker)     | = old:a new:b                                     | a b
            late event                           | +old old:a -old -w old:late                       |
            late event, silent replacement       | +old old:a -old -w +new old:late                  |
            late first event                     | +old -w -old +new old:late                        |
            replacement reports                  | +old old:a -old -w +new new:b                     | b
            late events, replacement reported    | +old old:a -old -w +new new:b old:late old!b      | b
            event in the grace period            | +old old:a -w old:late -old +new                  |
            old outlives the registration of new | +old old:a -w +new old:late -old                  |
            old outlives the first event of new  | +old old:a -w +new new:b old:late old!b -old      | b
            old listed after new                 | +new +old new:b old:late old!b -old               | b
            both report one key                  | +old +new old:a new:a                             | a
            both report, worker removed          | +old +new old:a new:b -w                           |
            both report one key, old leaves      | +old +new old:a new:a -old                        | a
            both report one key, old evicts it   | +old +new old:a new:a old!a                       | a
            late worker removal                  | +old old:a -old +new new:b -w old:late new:c      | c
            old leaves, worker not removed       | +old old:a -old old:late                          |
            old leaves while the watch is down   | +old old:a =new old:late                          |
            eviction while the watch is down     | +old old:a old!a =old                             |
            snapshot keeps a listed publisher    | +old old:a =old old:b                             | a b
            drain and resume                     | +old old:a -w old:b                               | b
            readiness flap                       | +old old:a -w -old old:late +old old:b            | b
        ";
        for case in cases.trim().lines() {
            let fields: Vec<_> = case.split('|').map(str::trim).collect();
            let [name, steps, expected] = fields[..] else {
                panic!("malformed case: {case}");
            };
            let indexer = EmbeddingCacheIndexer::default();
            indexer.apply_event(1, &delta(W + 1, &["other"], &[]));
            let id = |publisher: &str| match publisher {
                "old" => OLD,
                "new" => NEW,
                _ => panic!("{name}: unknown publisher {publisher}"),
            };
            for step in steps.split_whitespace() {
                if step == "-w" {
                    indexer.remove_worker(W);
                } else if let Some(publisher) = step.strip_prefix('+') {
                    indexer.apply_discovery(added(id(publisher)));
                } else if let Some(publisher) = step.strip_prefix('-') {
                    indexer.apply_discovery(removed(id(publisher)));
                } else if let Some(listed) = step.strip_prefix('=') {
                    let listed = listed.split_terminator(',').map(|p| channel(id(p)));
                    indexer.apply_discovery(DiscoveryEvent::Resync(listed.collect()));
                } else if let Some((publisher, key)) = step.split_once(':') {
                    indexer.apply_event(id(publisher), &delta(W, &[key], &[]));
                } else if let Some((publisher, key)) = step.split_once('!') {
                    indexer.apply_event(id(publisher), &delta(W, &[], &[key]));
                }
            }
            let keys: Vec<_> = expected.split_whitespace().collect();
            let holds = |e: &BTreeSet<Holder>| e.iter().any(|(id, _)| *id == W);
            let held = indexer.key_workers.iter().filter(|e| holds(e.value()));
            let held: BTreeSet<_> = held.map(|e| e.key().clone()).collect();
            assert!(held.iter().eq(&keys), "{name}: {held:?}");
            // A worker counts once per key, however many of its publishers reported it.
            let hits = Vec::from_iter((!keys.is_empty()).then_some((W, keys.len())));
            assert_eq!(indexer.worker_cache_key_hits(keys), hits, "{name}");
            assert_eq!(
                indexer.workers_with_cached_keys(["other"]),
                [W + 1],
                "{name}"
            );
            let mut pairs = 0;
            for entry in indexer.worker_cache_keys.iter() {
                assert!(!entry.is_empty(), "{name}: empty entry");
                pairs += entry.len();
            }
            let reverse: usize = indexer.key_workers.iter().map(|e| e.len()).sum();
            assert_eq!(pairs, reverse, "{name}");
        }
    }

    #[test]
    fn remembers_a_bounded_number_of_removed_publishers() {
        let indexer = EmbeddingCacheIndexer::default();
        let max = MAX_REMOVED as u64;
        for publisher_id in 1000..=1000 + max {
            indexer.apply_discovery(added(publisher_id));
            indexer.apply_event(publisher_id, &delta(W, &["a"], &[]));
        }
        indexer.apply_discovery(DiscoveryEvent::Resync(vec![]));
        assert!(indexer.key_workers.is_empty());

        for change in [removed(OLD), added(OLD), removed(OLD)] {
            indexer.apply_discovery(change);
        }
        for publisher_id in 1..max {
            indexer.apply_discovery(removed(5000 + publisher_id));
        }
        indexer.apply_event(OLD, &delta(W, &["late"], &[]));
        assert!(indexer.key_workers.is_empty());
        indexer.apply_discovery(removed(NEW));
        indexer.apply_event(OLD, &delta(W, &["late"], &[]));
        assert_eq!(indexer.key_workers.len(), 1);

        let publishers = indexer.publishers.lock();
        assert_eq!(publishers.removed.len(), MAX_REMOVED);
        assert_eq!(publishers.removed_order.len(), MAX_REMOVED);
        assert!(publishers.listed.is_empty());
        assert_eq!((publishers.workers.len(), publishers.holders.len()), (1, 1));
    }

    /// Stops a write halfway, once `reached` holds, and checks that it still excludes the others.
    fn assert_excludes_other_writes(
        write: impl FnOnce(&EmbeddingCacheIndexer) + Send,
        reached: impl Fn(&EmbeddingCacheIndexer) -> bool,
    ) {
        let indexer = EmbeddingCacheIndexer::default();
        indexer.apply_event(NEW, &delta(W, &["a"], &[]));
        std::thread::scope(|scope| {
            // The write has to wait for this key, after it has changed the other map.
            let key = indexer.key_workers.get_mut("a").unwrap();
            let writer = scope.spawn(|| write(&indexer));
            let deadline = std::time::Instant::now() + Duration::from_secs(10);
            while !reached(&indexer) && std::time::Instant::now() < deadline {
                std::thread::yield_now();
            }
            let stopped_halfway = reached(&indexer) && !writer.is_finished();
            let excludes = indexer.publishers.is_locked();
            drop(key);
            assert!(stopped_halfway && excludes);
        });
    }

    #[test]
    fn writes_do_not_interleave() {
        let removed_entry =
            |i: &EmbeddingCacheIndexer| i.worker_cache_keys.try_get(&(W, NEW)).is_absent();
        assert_excludes_other_writes(|i| i.remove_worker(W), removed_entry);
        assert_excludes_other_writes(|i| i.apply_discovery(removed(NEW)), removed_entry);
        assert_excludes_other_writes(
            |i| i.apply_event(OLD, &delta(W, &["a"], &[])),
            |i| i.worker_cache_keys.try_get(&(W, OLD)).is_locked(),
        );
    }

    /// Hands out one prepared watch per call, and fails when none is left.
    ///
    /// Each call starts a producer that stops only through its token, like an idle Kubernetes one.
    #[derive(Default)]
    struct ScriptedDiscovery {
        watches: parking_lot::Mutex<VecDeque<DiscoveryStream>>,
        producers: parking_lot::Mutex<Vec<tokio::task::JoinHandle<()>>>,
    }

    #[async_trait::async_trait]
    impl Discovery for ScriptedDiscovery {
        fn instance_id(&self) -> u64 {
            unimplemented!()
        }

        async fn register_internal(&self, _: DiscoverySpec) -> anyhow::Result<DiscoveryInstance> {
            unimplemented!()
        }

        async fn unregister(&self, _: DiscoveryInstance) -> anyhow::Result<()> {
            unimplemented!()
        }

        async fn list(&self, _: DiscoveryQuery) -> anyhow::Result<Vec<DiscoveryInstance>> {
            unimplemented!()
        }

        async fn list_and_watch(
            &self,
            _: DiscoveryQuery,
            token: Option<CancellationToken>,
        ) -> anyhow::Result<DiscoveryStream> {
            let producer = tokio::spawn(token.unwrap().cancelled_owned());
            self.producers.lock().push(producer);
            let watch = self.watches.lock().pop_front();
            watch.ok_or_else(|| anyhow::anyhow!("discovery is down"))
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_failed_watch_is_reopened_and_reconciled() {
        let watch =
            |changes: Vec<_>| -> DiscoveryStream { Box::pin(futures::stream::iter(changes)) };
        let indexer = Arc::new(EmbeddingCacheIndexer::default());
        let discovery = Arc::new(ScriptedDiscovery::default());
        let error = Err(anyhow::anyhow!("discovery went away"));
        // Nothing after the error counts, because the next snapshot replaces it.
        let after_error = Ok(removed(NEW));
        let first = watch(vec![Ok(added(OLD)), Ok(added(NEW)), error, after_error]);
        discovery.watches.lock().extend([first, watch(vec![])]);
        let query = DiscoveryQuery::EventChannels(EventChannelQuery::all());
        let task = tokio::spawn(EmbeddingCacheIndexer::watch_publishers(
            Arc::downgrade(&indexer),
            discovery.clone(),
            query,
        ));

        // The first watch fails, the second one just ends, and the third cannot be opened.
        tokio::time::sleep(RECONNECT_BACKOFF * 5 / 2).await;
        let producers = std::mem::take(&mut *discovery.producers.lock());
        assert_eq!(producers.len(), 3);
        assert!(producers.iter().all(|producer| producer.is_finished()));
        indexer.apply_event(OLD, &delta(W, &["a"], &[]));
        indexer.apply_event(NEW, &delta(W, &["b", "c"], &[]));
        indexer.apply_event(NEW, &delta(W, &[], &["c"]));
        assert_eq!(indexer.key_workers.len(), 2);

        let snapshot = DiscoveryEvent::Resync(vec![channel(NEW)]);
        let changes = futures::stream::iter([Ok(added(NEW)), Ok(snapshot)]);
        let idle = Box::pin(changes.chain(futures::stream::pending()));
        discovery.watches.lock().push_back(idle);
        tokio::time::sleep(RECONNECT_BACKOFF).await;
        indexer.apply_event(OLD, &delta(W, &["late"], &[]));
        assert_eq!(indexer.key_workers.len(), 1);
        assert_eq!(indexer.worker_cache_key_hits(["b"]), [(W, 1)]);

        // The task must not keep an indexer alive that nobody else uses.
        assert!(Arc::into_inner(indexer).is_some());
        let producer = discovery.producers.lock().pop().unwrap();
        assert!(!producer.is_finished());
        task.abort();
        producer.await.unwrap();
    }

    #[derive(Clone, Debug, Serialize, Deserialize)]
    struct Response;

    impl MaybeError for Response {
        fn from_err(_: impl std::error::Error + 'static) -> Self {
            Self
        }

        fn err(&self) -> Option<DynamoError> {
            None
        }
    }

    struct First;

    impl InstanceSelector for First {
        fn reads_active_requests(&self) -> bool {
            true
        }

        fn select_instance(
            &self,
            ids: &[u64],
            _: &dyn Fn(u64) -> u64,
            _: &dyn Fn(u64) -> Option<DeviceType>,
            _: bool,
        ) -> Option<u64> {
            ids.first().copied()
        }
    }

    /// The replacement registers under the same worker ID, over the same runtime.
    #[tokio::test]
    #[serial_test::serial]
    async fn first_request_to_a_same_id_replacement_books_occupancy() {
        use dynamo_runtime::config::environment_names::zmq_broker::*;
        let test = async {
            let runtime = Runtime::from_current().unwrap();
            let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
                .await
                .unwrap();
            let component = drt.namespace("ns").unwrap().component("encode").unwrap();
            let endpoint = component.endpoint("generate");
            endpoint.register_endpoint_instance().await.unwrap();
            let client = endpoint.client().await.unwrap();
            client.wait_for_routable_instances().await.unwrap();
            let indexer = EmbeddingCacheIndexer::for_endpoint(&endpoint)
                .await
                .unwrap();
            let router = PushRouter::<u64, Response>::from_client_with_options(
                client.clone(),
                RouterMode::DeviceAwareWeighted,
                PushRouterOptions {
                    selectors: Some(Arc::new(|_| Some(Arc::new(First)))),
                    multimodal_cache_indexer: Some(indexer.clone()),
                    multimodal_cache_key_extractor: Some(Arc::new(|_| vec!["a".to_string()])),
                    ..PushRouterOptions::default()
                },
            )
            .await
            .unwrap();
            let occupancy = router.routing_occupancy_state().unwrap();
            let load_when_selected = async || {
                let mut load = None;
                let prepare = |_: &mut u64, id| {
                    load = Some(occupancy.load(id));
                    // The booking is made by now, and no worker is listening.
                    anyhow::bail!("stop before dispatch") as anyhow::Result<()>
                };
                let result = router.select_and_dispatch(SingleIn::new(42), prepare).await;
                assert!(result.is_err());
                load
            };

            let subject = MULTIMODAL_EMBEDDING_CACHE_SUBJECT;
            let publisher = EventPublisher::for_endpoint(&endpoint, subject)
                .await
                .unwrap();
            let publisher_id = publisher.publisher_id();
            let other = component.endpoint("other");
            let _other = EventPublisher::for_endpoint(&other, subject).await.unwrap();
            let _topic = EventPublisher::for_endpoint(&endpoint, "other")
                .await
                .unwrap();
            let event = delta(drt.connection_id(), &["a"], &[]);
            // A PUB socket drops what it sends before the subscriber connects.
            let listed = || indexer.publishers.lock().listed.contains(&publisher_id);
            while indexer.key_workers.is_empty() || !listed() {
                publisher.publish(&event).await.unwrap();
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            assert_eq!(load_when_selected().await, Some(0));
            assert_eq!(indexer.publishers.lock().listed.len(), 1);
            let holder = (drt.connection_id(), publisher_id);
            assert!(indexer.worker_cache_keys.contains_key(&holder));

            endpoint.unregister_endpoint_instance().await.unwrap();
            drop(publisher);
            while listed() || !client.instance_ids().is_empty() {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            endpoint.register_endpoint_instance().await.unwrap();
            client.wait_for_routable_instances().await.unwrap();
            indexer.apply_event(publisher_id, &event);
            assert_eq!(load_when_selected().await, Some(1));

            // Only the watch holds a weak reference.
            assert_eq!(Arc::weak_count(&indexer), 1);
            drt.runtime().shutdown();
            while Arc::weak_count(&indexer) > 0 {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        };
        let no_broker =
            [DYN_ZMQ_BROKER_URL, DYN_ZMQ_BROKER_ENABLED].map(|name| (name, None::<&str>));
        let test = tokio::time::timeout(Duration::from_secs(10), test);
        temp_env::async_with_vars(no_broker, test).await.unwrap();
    }

    #[test]
    fn shared_indexer_cache_prunes_dropped_entries() {
        let live_key = (1, "live".to_string());
        let stale_key = (2, "stale".to_string());
        let live: Arc<dyn MultimodalCacheIndex> = Arc::new(EmbeddingCacheIndexer::default());
        let stale: Arc<dyn MultimodalCacheIndex> = Arc::new(EmbeddingCacheIndexer::default());
        let mut indexers = HashMap::from([
            (live_key.clone(), Arc::downgrade(&live)),
            (stale_key.clone(), Arc::downgrade(&stale)),
        ]);
        drop(stale);

        assert!(shared_indexer(&mut indexers, &live_key).is_some());
        assert!(!indexers.contains_key(&stale_key));

        drop(live);
        assert!(shared_indexer(&mut indexers, &live_key).is_none());
        assert!(indexers.is_empty());
    }

    #[test]
    fn delta_removes_stale_worker_keys() {
        let indexer = EmbeddingCacheIndexer::default();

        indexer.apply_event(
            1,
            &MultimodalEmbeddingCacheEvent {
                worker_id: 7,
                update: MultimodalEmbeddingCacheUpdate {
                    added_keys: vec!["b".to_string(), "a".to_string()],
                    removed_keys: vec![],
                },
            },
        );
        indexer.apply_event(
            1,
            &MultimodalEmbeddingCacheEvent {
                worker_id: 7,
                update: MultimodalEmbeddingCacheUpdate {
                    added_keys: vec!["c".to_string()],
                    removed_keys: vec!["a".to_string(), "b".to_string()],
                },
            },
        );

        let worker_keys = indexer.worker_cache_keys.get(&(7, 1)).unwrap();
        assert_eq!(worker_keys.len(), 1);
        assert!(worker_keys.contains("c"));
    }

    #[test]
    fn workers_with_cached_keys_returns_partial_matches_first() {
        let indexer = EmbeddingCacheIndexer::default();

        indexer.apply_event(
            1,
            &MultimodalEmbeddingCacheEvent {
                worker_id: 1,
                update: MultimodalEmbeddingCacheUpdate {
                    added_keys: vec!["a".to_string(), "b".to_string()],
                    removed_keys: vec![],
                },
            },
        );
        indexer.apply_event(
            1,
            &MultimodalEmbeddingCacheEvent {
                worker_id: 2,
                update: MultimodalEmbeddingCacheUpdate {
                    added_keys: vec!["a".to_string()],
                    removed_keys: vec![],
                },
            },
        );

        assert_eq!(indexer.workers_with_cached_keys(["a", "b"]), vec![1, 2]);
        assert_eq!(
            indexer.worker_cache_key_hits(["a", "b"]),
            vec![(1, 2), (2, 1)]
        );
    }

    #[test]
    fn delta_updates_reverse_index() {
        let indexer = EmbeddingCacheIndexer::default();

        indexer.apply_event(
            1,
            &MultimodalEmbeddingCacheEvent {
                worker_id: 3,
                update: MultimodalEmbeddingCacheUpdate {
                    added_keys: vec!["a".to_string(), "b".to_string()],
                    removed_keys: vec![],
                },
            },
        );
        indexer.apply_event(
            1,
            &MultimodalEmbeddingCacheEvent {
                worker_id: 4,
                update: MultimodalEmbeddingCacheUpdate {
                    added_keys: vec!["a".to_string()],
                    removed_keys: vec![],
                },
            },
        );
        indexer.apply_event(
            1,
            &MultimodalEmbeddingCacheEvent {
                worker_id: 3,
                update: MultimodalEmbeddingCacheUpdate {
                    added_keys: vec![],
                    removed_keys: vec!["b".to_string()],
                },
            },
        );

        assert_eq!(indexer.workers_with_cached_keys(["a"]), vec![3, 4]);
        assert_eq!(indexer.workers_with_cached_keys(["a", "b"]), vec![3, 4]);
    }
}
