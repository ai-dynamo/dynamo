// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::time::Duration;

use dynamo_global_discovery_client::{GlobalDiscoveryClient, PoolCache};
use dynamo_global_router::Pool;
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;

use crate::PoolSnapshot;

/// Candidate pools from GDS. Partial lists add and update pools; only complete
/// lists remove them. Relay liveness independently decides which are routable.
pub fn discover_pools(
    client: GlobalDiscoveryClient,
    interval: Duration,
    cancel: CancellationToken,
) -> watch::Receiver<Arc<PoolSnapshot>> {
    let cache = PoolCache::spawn(client, interval, cancel.clone());
    let (sender, receiver) = watch::channel(Arc::new(PoolSnapshot::default()));
    tokio::spawn(async move {
        // Own the cache until the adapter stops, including while discovery is
        // unchanged. Dropping it stops its refresh task.
        let mut discovered = cache.subscribe();
        loop {
            let mut pools = discovered
                .borrow_and_update()
                .values()
                .filter_map(|pool| {
                    let model = pool.model.as_deref()?;
                    Some(Pool::new(
                        &pool.key,
                        model,
                        &pool.location.region,
                        pool.frontends.clone(),
                    ))
                })
                .collect::<Vec<_>>();
            // The cache is a map; stable order avoids changing selectors or
            // notifying subscribers when only the map's iteration order differs.
            normalize_pools(&mut pools);
            let next = Arc::new(PoolSnapshot::new(pools));
            sender.send_if_modified(|current| {
                if **current == *next {
                    return false;
                }
                *current = next;
                true
            });
            tokio::select! {
                _ = cancel.cancelled() => break,
                _ = sender.closed() => break,
                changed = discovered.changed() => {
                    if changed.is_err() {
                        break;
                    }
                },
            }
        }
    });
    receiver
}

/// Orders discovered pools deterministically without dropping distinct pool IDs
/// whose slash-joined `(pool, region)` display names collide.
fn normalize_pools(pools: &mut [Pool]) {
    pools.sort_unstable_by(|a, b| {
        (&a.name, &a.location.region, a.id.as_str()).cmp(&(
            &b.name,
            &b.location.region,
            b.id.as_str(),
        ))
    });
}

#[cfg(test)]
mod tests {
    use dynamo_global_common::PoolKey;

    use super::*;

    #[test]
    fn normalize_pools_preserves_distinct_pool_ids_with_colliding_display_names() {
        let unreachable_qwen = Pool::new(
            &PoolKey::new("a/b", "c", "d").unwrap(),
            "qwen",
            "east",
            Vec::new(),
        );
        let reachable_llama = Pool::new(
            &PoolKey::new("a", "b/c", "d").unwrap(),
            "llama",
            "east",
            vec!["http://llama:8000".parse().unwrap()],
        );
        assert_ne!(unreachable_qwen.id, reachable_llama.id);
        assert_eq!(unreachable_qwen.name, reachable_llama.name);

        let mut forward = vec![reachable_llama.clone(), unreachable_qwen.clone()];
        let mut reversed = vec![unreachable_qwen.clone(), reachable_llama.clone()];
        normalize_pools(&mut forward);
        normalize_pools(&mut reversed);
        let forward_ids = forward.iter().map(|pool| &pool.id).collect::<Vec<_>>();
        let reversed_ids = reversed.iter().map(|pool| &pool.id).collect::<Vec<_>>();
        assert_eq!(forward_ids, reversed_ids);
        assert!(forward_ids[0].as_str() < forward_ids[1].as_str());
        let snapshot = PoolSnapshot::new(forward);

        assert_eq!(snapshot.pools().len(), 2);
        assert_eq!(
            snapshot.models().into_iter().collect::<Vec<_>>(),
            ["llama", "qwen"]
        );
        assert_eq!(snapshot.pools_for("llama").count(), 1);
        assert!(snapshot.pools_for("llama").next().unwrap().is_reachable());
        assert_eq!(snapshot.pools_for("qwen").count(), 1);
    }
}
