// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! DRAM Guard proof of concept: feed the `dram_guard` hint policy from the Guard registrar.
//!
//! The registrar (`components/src/dynamo/dram_guard/registrar.py`) publishes on the event plane
//! of the endpoint `<namespace>.dram_guard.inventory`, reusing the multimodal embedding cache's
//! delta event: `added_keys` and `removed_keys` hold decimal engine block hashes and one
//! `endpoint=<Guard KV control endpoint>` key. This task applies every event to the
//! [`GuardInventory`](dynamo_kv_router::plugins::experimental::dram_guard::GuardInventory)
//! of the router's own routing partition.
//! Events lost while it reconnects are not replayed.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;
use std::time::Duration;

use dynamo_kv_router::plugins::experimental::dram_guard::guard_inventory;
use dynamo_router_protocol::identity::{RoutingPartitionId, RoutingPartitionRef};
use dynamo_runtime::CancellationToken;
use dynamo_runtime::component::Component;
use dynamo_runtime::protocols::EndpointId;
use dynamo_runtime::traits::DistributedRuntimeProvider;
use dynamo_runtime::transports::event_plane::EventSubscriber;
use dynamo_state_sync::indexer::{
    MULTIMODAL_EMBEDDING_CACHE_SUBJECT, MultimodalEmbeddingCacheEvent,
};

/// The registrar's component and endpoint, in the router's namespace.
pub const DRAM_GUARD_COMPONENT: &str = "dram_guard";
pub const DRAM_GUARD_ENDPOINT: &str = "inventory";

const RECONNECT_BACKOFF: Duration = Duration::from_secs(5);

/// Record the first namespace that feeds `partition`; return it the first time a different
/// `namespace` joins that partition (once per partition and namespace pair, not on restarts).
/// The inventory is keyed by partition, not namespace (docs/dram-guard-poc-MISSING.md).
fn other_namespace(partition: RoutingPartitionRef<'_>, namespace: &str) -> Option<String> {
    #[derive(Default)]
    struct Feeds {
        first: HashMap<RoutingPartitionId, String>,
        warned: HashSet<(RoutingPartitionId, String)>,
    }
    static FEEDS: OnceLock<parking_lot::Mutex<Feeds>> = OnceLock::new();
    let mut feeds = FEEDS.get_or_init(Default::default).lock();
    let partition = partition.into_owned();
    let first = feeds
        .first
        .entry(partition.clone())
        .or_insert_with(|| namespace.to_string())
        .clone();
    (first != namespace && feeds.warned.insert((partition, namespace.to_string()))).then_some(first)
}

/// Subscribe to the registrar in `component`'s namespace until `cancel` fires.
pub(crate) fn start_subscriber(
    component: &Component,
    partition: RoutingPartitionRef<'_>,
    cancel: CancellationToken,
) {
    let drt = component.drt().clone();
    let endpoint = EndpointId {
        namespace: component.namespace().name(),
        component: DRAM_GUARD_COMPONENT.to_string(),
        name: DRAM_GUARD_ENDPOINT.to_string(),
    };
    if let Some(first) = other_namespace(partition, &endpoint.namespace) {
        tracing::error!(
            model = partition.model_name,
            routing_group = partition.routing_group,
            first_namespace = %first,
            namespace = %endpoint.namespace,
            "Two namespaces feed one DRAM Guard inventory; their workers may be sent to each \
             other's Guard (PoC limit: one worker generation per model per frontend)"
        );
    }
    let inventory = guard_inventory(partition);
    tokio::spawn(async move {
        loop {
            match EventSubscriber::for_endpoint_id(
                &drt,
                &endpoint,
                MULTIMODAL_EMBEDDING_CACHE_SUBJECT,
            )
            .await
            {
                Ok(subscriber) => {
                    tracing::info!(%endpoint, "Subscribed to the DRAM Guard registrar");
                    let mut subscriber = subscriber.typed::<MultimodalEmbeddingCacheEvent>();
                    loop {
                        tokio::select! {
                            _ = cancel.cancelled() => return,
                            event = subscriber.next() => match event {
                                Some(Ok((_, event))) => inventory
                                    .apply_keys(&event.update.added_keys, &event.update.removed_keys),
                                Some(Err(error)) => {
                                    tracing::warn!(%error, "DRAM Guard registrar event failed; reconnecting");
                                    break;
                                }
                                None => break,
                            },
                        }
                    }
                }
                Err(error) => {
                    tracing::warn!(%error, "Cannot subscribe to the DRAM Guard registrar; retrying");
                }
            }
            tokio::select! {
                _ = cancel.cancelled() => return,
                _ = tokio::time::sleep(RECONNECT_BACKOFF) => {}
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_second_namespace_for_one_partition_is_reported() {
        let a = RoutingPartitionRef::new("model-a", "default");
        assert_eq!(other_namespace(a, "ns"), None);
        assert_eq!(other_namespace(a, "ns"), None);
        assert_eq!(other_namespace(a, "ns-2"), Some("ns".to_string()));
        assert_eq!(other_namespace(a, "ns-2"), None);
        assert_eq!(other_namespace(a, "ns-3"), Some("ns".to_string()));
        let b = RoutingPartitionRef::new("model-b", "default");
        assert_eq!(other_namespace(b, "ns-2"), None);
    }
}
