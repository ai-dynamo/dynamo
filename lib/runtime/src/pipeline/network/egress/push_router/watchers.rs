// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    future::Future,
    hash::Hash,
    sync::{Arc, Weak},
};

use serde::{Deserialize, Serialize};
use tokio_stream::StreamExt as _;

use super::MultimodalCacheIndex;
use crate::{
    component::Endpoint,
    discovery::{DiscoveryEvent, DiscoveryInstance, DiscoveryInstanceId, DiscoveryQuery},
    engine::Data,
    pipeline::StreamingDispatch,
    protocols::{EndpointId, maybe_error::MaybeError},
    traits::DistributedRuntimeProvider,
};

const RECONNECT_BACKOFF: std::time::Duration = std::time::Duration::from_secs(5);

/// At most one `list_and_watch` per endpoint, across all `PushRouter`
/// instances. Entry removed on watcher exit so a later router can re-arm.
static ENDPOINT_WATCHER_ACTIVE: std::sync::OnceLock<dashmap::DashMap<EndpointId, ()>> =
    std::sync::OnceLock::new();

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct RuntimeEndpointId {
    connection_id: u64,
    endpoint_id: EndpointId,
}

impl RuntimeEndpointId {
    fn for_endpoint(endpoint: &Endpoint) -> Self {
        Self {
            connection_id: endpoint.drt().connection_id(),
            endpoint_id: endpoint.id(),
        }
    }
}

type CacheWatcherKey = (RuntimeEndpointId, usize);

/// Routers share a cleanup watcher only for the same endpoint and index.
static ENDPOINT_CACHE_INDEXER_WATCHER_ACTIVE: std::sync::OnceLock<
    dashmap::DashMap<CacheWatcherKey, Weak<CacheWatcher>>,
> = std::sync::OnceLock::new();

/// Releases a watcher dedup entry on every exit path, including panic.
struct GuardRelease<K: Eq + Hash + 'static> {
    map: &'static std::sync::OnceLock<dashmap::DashMap<K, ()>>,
    key: K,
}

impl<K: Eq + Hash + 'static> Drop for GuardRelease<K> {
    fn drop(&mut self) {
        if let Some(map) = self.map.get() {
            map.remove(&self.key);
        }
    }
}

fn spawn_endpoint_watcher<F, Fut>(
    guard: impl Send + 'static,
    endpoint: Endpoint,
    cancel_token: tokio_util::sync::CancellationToken,
    label: &'static str,
    reconnect_on_err: bool,
    on_event: F,
) -> tokio::task::JoinHandle<()>
where
    F: Fn(DiscoveryEvent) -> Fut + Send + 'static,
    Fut: Future<Output = ()> + Send,
{
    let endpoint_name = endpoint.name().to_string();
    let namespace = endpoint.component().namespace().name();
    let component = endpoint.component().name().to_string();

    tokio::spawn(async move {
        let _release = guard;
        'reconnect: loop {
            let query = DiscoveryQuery::Endpoint {
                namespace: namespace.clone(),
                component: component.clone(),
                endpoint: endpoint_name.clone(),
            };

            // A quiet discovery backend may never notice its receiver disappearing.
            let stream_token = cancel_token.child_token();
            let _stream_guard = stream_token.clone().drop_guard();
            let mut stream = match endpoint
                .drt()
                .discovery()
                .list_and_watch(query, Some(stream_token))
                .await
            {
                Ok(stream) => stream,
                Err(error) => {
                    tracing::warn!(
                        endpoint = %endpoint_name,
                        "Failed to start {label} (will retry): {error}"
                    );
                    tokio::select! {
                        () = tokio::time::sleep(RECONNECT_BACKOFF) => continue 'reconnect,
                        () = cancel_token.cancelled() => break 'reconnect,
                    }
                }
            };

            loop {
                tokio::select! {
                    event = stream.next() => {
                        match event {
                            Some(Ok(event)) => on_event(event).await,
                            Some(Err(error)) => {
                                tracing::warn!(
                                    endpoint = %endpoint_name,
                                    "{label} stream error: {error}"
                                );
                                if reconnect_on_err {
                                    continue 'reconnect;
                                }
                            }
                            None => {
                                tracing::warn!(
                                    endpoint = %endpoint_name,
                                    "{label} stream ended; reconnecting"
                                );
                                continue 'reconnect;
                            }
                        }
                    }
                    () = cancel_token.cancelled() => break 'reconnect,
                }
            }
        }

        tracing::debug!(endpoint = %endpoint_name, "{label} exiting");
    })
}

/// Watch discovery for instance removals and cancel pending response-stream
/// registrations on the removed instance, unblocking queued requests with
/// a migratable `Disconnected` error. Uses raw `list_and_watch` events
/// (not a coalesced snapshot diff) so a rapid remove→re-add of the same
/// identity is not silently swallowed. Keyed by full `EndpointInstanceId`.
pub(super) fn spawn_instance_removal_watcher<T, U>(
    endpoint: Endpoint,
    dispatch: Arc<dyn StreamingDispatch<T, U>>,
    cancel_token: tokio_util::sync::CancellationToken,
) where
    T: Data + Serialize + 'static,
    U: Data + for<'de> Deserialize<'de> + MaybeError + 'static,
{
    let key = endpoint.id();
    let map = ENDPOINT_WATCHER_ACTIVE.get_or_init(dashmap::DashMap::new);
    if map.insert(key.clone(), ()).is_some() {
        tracing::debug!(?key, "Instance removal watcher already running, skipping");
        return;
    }
    spawn_endpoint_watcher(
        GuardRelease {
            map: &ENDPOINT_WATCHER_ACTIVE,
            key,
        },
        endpoint,
        cancel_token,
        "Instance removal watcher",
        false,
        move |event| {
            let dispatch = dispatch.clone();
            async move {
                match event {
                    DiscoveryEvent::Removed(DiscoveryInstanceId::Endpoint(eid)) => {
                        dispatch.on_instance_removed(&eid).await;
                    }
                    DiscoveryEvent::Added(DiscoveryInstance::Endpoint(inst)) => {
                        let eid = inst.endpoint_instance_id();
                        dispatch.on_instance_added(&eid).await;
                    }
                    DiscoveryEvent::Added(_)
                    | DiscoveryEvent::Removed(_)
                    | DiscoveryEvent::ModelTaintsUpdated(_)
                    | DiscoveryEvent::Resync(_) => {}
                }
            }
        },
    );
}

/// Shared only by live routers, never by the discovery task.
pub(super) struct CacheWatcher {
    key: CacheWatcherKey,
    // Pin the allocation so its address cannot be reused while this watcher is registered.
    _indexer: Weak<dyn MultimodalCacheIndex>,
    pub(super) task: tokio::task::JoinHandle<()>,
}

impl Drop for CacheWatcher {
    fn drop(&mut self) {
        self.task.abort();
        if let Some(map) = ENDPOINT_CACHE_INDEXER_WATCHER_ACTIVE.get() {
            // Another router may already have replaced this generation.
            map.remove_if(&self.key, |_, current| std::ptr::eq(current.as_ptr(), self));
        }
    }
}

/// Watch discovery removals for cache-aware routers and drop stale worker cache entries.
pub(super) fn spawn_multimodal_cache_cleanup_watcher(
    endpoint: Endpoint,
    indexer: &Arc<dyn MultimodalCacheIndex>,
    cancel_token: tokio_util::sync::CancellationToken,
) -> Arc<CacheWatcher> {
    let key = (
        RuntimeEndpointId::for_endpoint(&endpoint),
        Arc::as_ptr(indexer).addr(),
    );
    let map = ENDPOINT_CACHE_INDEXER_WATCHER_ACTIVE.get_or_init(dashmap::DashMap::new);
    let indexer = Arc::downgrade(indexer);
    // Drop the previous watcher outside the entry lock: its destructor also takes the lock.
    let mut entry = map.entry(key.clone()).or_default();
    let previous = entry.upgrade();
    if let Some(watcher) = previous.as_ref()
        && !watcher.task.is_finished()
    {
        return Arc::clone(watcher);
    }

    let task_indexer = indexer.clone();
    let task = spawn_endpoint_watcher(
        (),
        endpoint,
        cancel_token,
        "Multimodal cache cleanup watcher",
        true,
        move |event| {
            if let DiscoveryEvent::Removed(DiscoveryInstanceId::Endpoint(eid)) = event
                && let Some(indexer) = task_indexer.upgrade()
            {
                indexer.remove_worker(eid.instance_id);
            }
            std::future::ready(())
        },
    );
    let watcher = Arc::new(CacheWatcher {
        key,
        _indexer: indexer,
        task,
    });
    *entry = Arc::downgrade(&watcher);
    drop(entry);
    watcher
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DistributedRuntime, Runtime, distributed::DistributedConfig};

    /// The watcher dedup guard must be released even if the spawned task panics.
    /// Without this, a panic anywhere in the watcher body would leave a stale
    /// `ENDPOINT_WATCHER_ACTIVE` entry, silently disabling orphaned-pending-
    /// request cancellation for that endpoint until process restart.
    ///
    /// We exercise the Drop-guard pattern directly against the same static
    /// rather than driving `spawn_instance_removal_watcher` end-to-end (which
    /// would require staging a panicking discovery stream). The test mirrors
    /// the production code's GuardRelease shape; if the production code stops
    /// using a Drop guard, the integration would regress and the existing
    /// orphan-cancellation tests would fail.
    #[tokio::test]
    async fn watcher_dedup_guard_released_on_panic() {
        let endpoint_id = EndpointId {
            namespace: "panic-test-ns".to_string(),
            component: "panic-test-comp".to_string(),
            name: "panic-test-endpoint".to_string(),
        };

        // Mimic the production code's pre-spawn dedup insert.
        let map = ENDPOINT_WATCHER_ACTIVE.get_or_init(dashmap::DashMap::new);
        map.insert(endpoint_id.clone(), ());

        let endpoint_id_clone = endpoint_id.clone();
        let join = tokio::spawn(async move {
            let _release = GuardRelease {
                map: &ENDPOINT_WATCHER_ACTIVE,
                key: endpoint_id_clone,
            };
            panic!("simulated watcher-task panic");
        });

        let result = join.await;
        assert!(result.is_err() && result.unwrap_err().is_panic());
        assert!(
            !map.contains_key(&endpoint_id),
            "Drop guard must release the dedup entry even on panic"
        );
    }

    /// Normal-exit path: the Drop guard releases the entry when the task
    /// finishes without panicking. This is the everyday case (cancel_token
    /// fires or discovery stream closes).
    #[tokio::test]
    async fn watcher_dedup_guard_released_on_normal_exit() {
        let endpoint_id = EndpointId {
            namespace: "normal-test-ns".to_string(),
            component: "normal-test-comp".to_string(),
            name: "normal-test-endpoint".to_string(),
        };

        let map = ENDPOINT_WATCHER_ACTIVE.get_or_init(dashmap::DashMap::new);
        map.insert(endpoint_id.clone(), ());

        let endpoint_id_clone = endpoint_id.clone();
        tokio::spawn(async move {
            let _release = GuardRelease {
                map: &ENDPOINT_WATCHER_ACTIVE,
                key: endpoint_id_clone,
            };
        })
        .await
        .unwrap();

        assert!(!map.contains_key(&endpoint_id));
    }

    #[tokio::test]
    async fn cache_cleanup_watcher_identity_includes_runtime() {
        let runtime = Runtime::from_current().unwrap();
        let first = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let second = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = |distributed: &DistributedRuntime| {
            distributed
                .namespace("cache-watcher-identity".to_string())
                .unwrap()
                .component("workers".to_string())
                .unwrap()
                .endpoint("generate".to_string())
        };
        let first = RuntimeEndpointId::for_endpoint(&endpoint(&first));
        let second = RuntimeEndpointId::for_endpoint(&endpoint(&second));

        assert_eq!(first.endpoint_id, second.endpoint_id);
        assert_ne!(first.connection_id, second.connection_id);
        assert_ne!(first, second);

        runtime.shutdown();
    }
}
