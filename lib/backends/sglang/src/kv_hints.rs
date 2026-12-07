// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, HashMap};

use dynamo_backend_common::state_agent::{
    CacheOwnerId, InventorySource, KvStateIngressProtocol, RouterHintSourceMetadata,
    is_advertised_tcp_endpoint,
};
use dynamo_backend_common::{DisaggregationMode, DynamoError};
use dynamo_kv_hints::{
    KV_HINT_TRANSFER_CAPABILITY_KEY, KV_HINT_TRANSFER_SOURCE_CONTROL_ENDPOINTS_RUNTIME_KEY,
    KV_HINT_TRANSFER_WORKER_TYPE_RUNTIME_KEY,
};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{client, node::NodeInfo};

#[derive(Clone, Debug, Default)]
pub(crate) struct Endpoints {
    endpoints: BTreeMap<u32, String>,
    owners: BTreeMap<u32, CacheOwnerId>,
    raw: BTreeMap<u32, RawSource>,
}

#[derive(Deserialize)]
struct SchedulerState {
    #[serde(default)]
    kv_hint_sources: Vec<Source>,
    #[serde(default)]
    kv_event_sources: Value,
}

#[derive(Deserialize)]
struct Source {
    #[serde(default)]
    capabilities: Vec<String>,
    dp_rank: Option<u32>,
    source_control_endpoint: Option<String>,
    cache_owner_id: Option<String>,
}

#[derive(Deserialize, Clone, Debug, PartialEq, Eq)]
struct RawSource {
    dp_rank: u32,
    endpoint: String,
    block_size: u32,
    topic: String,
    format: String,
}

pub(crate) fn source_endpoints(states: &[String]) -> Result<Endpoints, DynamoError> {
    let mut endpoints = Endpoints::default();
    let mut event_sources = Vec::new();
    for state in states {
        let state: SchedulerState = serde_json::from_str(state)
            .map_err(|_| client::protocol_error("invalid SGLang scheduler state for KV hints"))?;
        for source in state.kv_hint_sources {
            let inventory = source
                .capabilities
                .iter()
                .any(|key| key == "kvcr_inventory");
            if !source
                .capabilities
                .iter()
                .any(|key| key == KV_HINT_TRANSFER_CAPABILITY_KEY)
            {
                if inventory {
                    return Err(client::protocol_error(
                        "SGLang KVCR inventory requires router_hint",
                    ));
                }
                continue;
            }
            let rank = source.dp_rank.ok_or_else(|| {
                client::protocol_error("SGLang KV hint source has no valid DP rank")
            })?;
            let endpoint = source
                .source_control_endpoint
                .filter(|value| is_advertised_tcp_endpoint(value, !inventory))
                .ok_or_else(|| {
                    client::protocol_error("SGLang KV hint source has no valid TCP endpoint")
                })?;
            insert(&mut endpoints.endpoints, rank, &endpoint)?;
            if inventory {
                let owner = source
                    .cache_owner_id
                    .as_deref()
                    .and_then(|id| id.parse().ok())
                    .ok_or_else(|| {
                        client::protocol_error("SGLang KVCR inventory has no valid CacheOwnerId")
                    })?;
                insert(&mut endpoints.owners, rank, &owner)?;
            }
        }
        if !state.kv_event_sources.is_null() {
            event_sources.push(state.kv_event_sources);
        }
    }
    if !endpoints.owners.is_empty() {
        for value in event_sources {
            let sources: Vec<RawSource> = serde_json::from_value(value).map_err(|_| {
                client::protocol_error("invalid SGLang KVCR inventory event source")
            })?;
            for raw in sources {
                insert(&mut endpoints.raw, raw.dp_rank, &raw)?;
            }
        }
    }
    Ok(endpoints)
}

pub(crate) fn merge_endpoints<'a>(
    reported: impl IntoIterator<Item = &'a Result<Endpoints, DynamoError>>,
) -> Result<Endpoints, DynamoError> {
    let mut endpoints = Endpoints::default();
    for result in reported {
        let result = result.as_ref().map_err(Clone::clone)?;
        for (&rank, endpoint) in &result.endpoints {
            insert(&mut endpoints.endpoints, rank, endpoint)?;
        }
        for (&rank, owner) in &result.owners {
            insert(&mut endpoints.owners, rank, owner)?;
        }
        for (&rank, raw) in &result.raw {
            insert(&mut endpoints.raw, rank, raw)?;
        }
    }
    Ok(endpoints)
}

fn insert<T: Eq + Clone>(
    endpoints: &mut BTreeMap<u32, T>,
    rank: u32,
    endpoint: &T,
) -> Result<(), DynamoError> {
    use std::collections::btree_map::Entry;
    match endpoints.entry(rank) {
        Entry::Occupied(entry) if entry.get() != endpoint => Err(client::protocol_error(
            "SGLang reported conflicting KV hint sources for one DP rank",
        )),
        Entry::Occupied(_) => Ok(()),
        Entry::Vacant(entry) => {
            entry.insert(endpoint.clone());
            Ok(())
        }
    }
}

pub(crate) fn inventory(
    node: &NodeInfo,
    mode: DisaggregationMode,
) -> Result<Vec<InventorySource>, DynamoError> {
    let sources = node
        .engine
        .kv_hint_endpoints
        .as_ref()
        .map_err(Clone::clone)?;
    if sources.owners.is_empty() {
        return Ok(Vec::new());
    }
    let role = role(mode)
        .ok_or_else(|| client::protocol_error("SGLang KVCR inventory requires an LLM worker"))?;
    let ranks = node.start_rank..node.start_rank + node.size;
    if !sources.owners.keys().copied().eq(ranks.clone()) || !sources.raw.keys().copied().eq(ranks) {
        return Err(client::protocol_error(
            "SGLang KVCR inventory and raw event sources must cover every managed DP rank",
        ));
    }
    sources.owners.iter().map(|(&rank, &owner)| {
        let raw = &sources.raw[&rank];
        if raw.format != "dynamo" || raw.block_size == 0 || raw.topic.trim().is_empty() || !is_advertised_tcp_endpoint(&raw.endpoint, false) {
            return Err(client::protocol_error("SGLang KVCR inventory requires addressable Dynamo-format KV events with a nonempty topic"));
        }
        let endpoint = sources.endpoints.get(&rank).ok_or_else(|| client::protocol_error("SGLang KVCR inventory requires router_hint endpoints"))?;
        Ok(InventorySource {
            owner, dp_rank: rank, block_size: raw.block_size,
            ingress_protocol: KvStateIngressProtocol::SglangHiCacheV1,
            raw_endpoint: raw.endpoint.clone(), raw_topic: raw.topic.clone(),
            image_token_id: None, engine_owned_mm_identity: true, process_local_inventory: true,
            router_hint_source: Some(RouterHintSourceMetadata {
                source_control_endpoint: endpoint.clone(), worker_type: role.into(), topology_domains: HashMap::new(),
            }),
        })
    }).collect()
}

fn role(mode: DisaggregationMode) -> Option<&'static str> {
    Some(match mode {
        DisaggregationMode::Aggregated => "aggregated",
        DisaggregationMode::Prefill => "prefill",
        DisaggregationMode::Decode => "decode",
        DisaggregationMode::Encode => return None,
    })
}

pub(crate) fn register(
    node: &NodeInfo,
    mode: DisaggregationMode,
    runtime: &mut HashMap<String, Value>,
) -> Result<(), DynamoError> {
    let Some(role) = role(mode) else {
        return Ok(());
    };
    let endpoints = &node
        .engine
        .kv_hint_endpoints
        .as_ref()
        .map_err(Clone::clone)?
        .endpoints;
    if endpoints.is_empty() {
        return Ok(());
    }
    if !endpoints
        .keys()
        .copied()
        .eq(node.start_rank..node.start_rank + node.size)
    {
        return Err(client::protocol_error(
            "SGLang KV hint sources must cover every managed DP rank",
        ));
    }
    runtime.insert(KV_HINT_TRANSFER_CAPABILITY_KEY.into(), json!(true));
    runtime.insert(KV_HINT_TRANSFER_WORKER_TYPE_RUNTIME_KEY.into(), json!(role));
    runtime.insert(
        KV_HINT_TRANSFER_SOURCE_CONTROL_ENDPOINTS_RUNTIME_KEY.into(),
        json!(endpoints),
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_control_endpoints_are_only_allowed_without_inventory() {
        let mut state = json!({
            "kv_hint_sources": [{
                "capabilities": ["router_hint"],
                "dp_rank": 0,
                "source_control_endpoint": "tcp://[::1]:17771",
                "cache_owner_id": "01010101010101010101010101010101:02020202020202020202020202020202/0303030303030303/00000000000000000000000000000000",
            }],
        });
        assert_eq!(
            source_endpoints(&[state.to_string()]).unwrap().endpoints[&0],
            "tcp://[::1]:17771"
        );
        state["kv_hint_sources"][0]["capabilities"] = json!(["router_hint", "kvcr_inventory"]);
        assert!(source_endpoints(&[state.to_string()]).is_err());
    }

    #[test]
    fn unrelated_event_sources_do_not_require_inventory_fields() {
        let mut state = json!({
            "kv_hint_sources": [{
                "capabilities": ["router_hint"],
                "dp_rank": 0,
                "source_control_endpoint": "tcp://kvcr.example:17771",
                "cache_owner_id": "01010101010101010101010101010101:02020202020202020202020202020202/0303030303030303/00000000000000000000000000000000",
            }],
            "kv_event_sources": [{"dp_rank": 0, "endpoint": "tcp://kvcr.example:23084"}],
        });
        assert_eq!(
            source_endpoints(&[state.to_string()]).unwrap().endpoints[&0],
            "tcp://kvcr.example:17771"
        );
        state["kv_hint_sources"][0]["capabilities"] = json!(["router_hint", "kvcr_inventory"]);
        assert!(source_endpoints(&[state.to_string()]).is_err());
    }
}
