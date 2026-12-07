// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::ops::Range;

use dynamo_backend_common::state_agent::{
    CacheOwnerId, InventorySource, KvStateIngressProtocol, RouterHintSourceMetadata,
    is_advertised_tcp_endpoint, validate_advertise_host,
};
use dynamo_backend_common::{DisaggregationMode, DynamoError, EngineConfig, KvEventSource};
use dynamo_kv_hints::{
    KV_HINT_TRANSFER_CAPABILITY_KEY, KV_HINT_TRANSFER_SOURCE_CONTROL_ENDPOINTS_RUNTIME_KEY,
    KV_HINT_TRANSFER_WORKER_TYPE_RUNTIME_KEY,
};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::client;

pub(crate) fn register(
    transfer: &Value,
    mode: DisaggregationMode,
    ranks: Range<u32>,
    engine: &mut EngineConfig,
) -> Result<bool, DynamoError> {
    let role = match mode {
        DisaggregationMode::Encode => return Ok(false),
        DisaggregationMode::Aggregated => "aggregated",
        DisaggregationMode::Prefill => "prefill",
        DisaggregationMode::Decode => "decode",
    };
    let configs = connector_configs(transfer);
    let mut tiers = configs.into_iter().flat_map(tiers).filter(|tier| {
        tier["router_capabilities"]
            .as_array()
            .is_some_and(|capabilities| {
                capabilities
                    .iter()
                    .any(|v| v == KV_HINT_TRANSFER_CAPABILITY_KEY)
            })
    });
    let Some(tier) = tiers.next() else {
        return Ok(false);
    };
    register_tier(role, ranks, engine, tier, tiers.next().is_some())
}

fn connector_configs(transfer: &Value) -> Vec<&Value> {
    let extra = &transfer["kv_connector_extra_config"];
    match transfer["kv_connector"].as_str() {
        Some("MultiConnector" | "PdConnector") => extra["connectors"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|child| &child["kv_connector_extra_config"])
            .collect::<Vec<_>>(),
        _ => vec![extra],
    }
}

fn tiers(config: &Value) -> impl Iterator<Item = &Value> {
    config["secondary_tiers"].as_array().into_iter().flatten()
}

fn register_tier(
    role: &str,
    ranks: Range<u32>,
    engine: &mut EngineConfig,
    tier: &Value,
    ambiguous: bool,
) -> Result<bool, DynamoError> {
    if ambiguous {
        return Err(client::invalid_argument(
            "KV transfer hints require exactly one router_hint-capable secondary tier",
        ));
    }
    let host = tier["control_advertise_host"]
        .as_str()
        .and_then(|host| validate_advertise_host(host, true))
        .ok_or_else(|| {
            client::invalid_argument(
                "KV transfer hints require a connectable control_advertise_host",
            )
        })?;
    let ports = tier["control_ports"]
        .as_array()
        .filter(|ports| ports.len() == ranks.len() && !ports.is_empty())
        .ok_or_else(|| {
            client::invalid_argument("KV transfer hints require one control port per local DP rank")
        })?;
    let endpoints = ranks
        .zip(ports)
        .map(|(rank, value)| {
            let port = value
                .as_u64()
                .and_then(|port| u16::try_from(port).ok())
                .or_else(|| {
                    value
                        .as_str()
                        .and_then(|port| port.trim().parse::<u16>().ok())
                })
                .filter(|port| *port != 0)
                .ok_or_else(|| {
                    client::invalid_argument("KV transfer hints require valid control ports")
                })?;
            Ok((rank.to_string(), json!(format!("tcp://{host}:{port}"))))
        })
        .collect::<Result<Map<_, _>, DynamoError>>()?;
    engine.runtime_data.extend([
        (KV_HINT_TRANSFER_CAPABILITY_KEY.to_string(), json!(true)),
        (
            KV_HINT_TRANSFER_WORKER_TYPE_RUNTIME_KEY.to_string(),
            json!(role),
        ),
        (
            KV_HINT_TRANSFER_SOURCE_CONTROL_ENDPOINTS_RUNTIME_KEY.to_string(),
            Value::Object(endpoints),
        ),
    ]);
    Ok(true)
}

pub(crate) fn state_agent_enabled(transfer: &Value) -> bool {
    !transfer["kv_connector_extra_config"]["dynamo_state_agent"].is_null()
}

pub(crate) fn cache_owner_capacity_blocks(
    transfer: &Value,
    engine_block_size: u32,
    router_block_size: u32,
) -> Option<u64> {
    let mut kvcr = connector_configs(transfer)
        .into_iter()
        .flat_map(|config| tiers(config).map(move |tier| (config, tier)))
        .filter(|(_, tier)| tier["type"] == "kvcr");
    let (config, tier) = kvcr.next()?;
    if kvcr.next().is_some() || !tier["kvcr_service_socket_path"].is_null() {
        return None;
    }
    let slots = tier["secondary_g2_slots"]
        .as_u64()
        .filter(|&slots| slots > 0)?;
    let chunk_tokens = if config["block_size"].is_null() {
        config["blocks_per_chunk"]
            .as_u64()
            .filter(|&blocks| blocks > 0)
            .unwrap_or(1)
            .checked_mul(u64::from(engine_block_size))?
    } else {
        config["block_size"].as_u64()?
    };
    slots
        .checked_mul(chunk_tokens)?
        .checked_div(u64::from(router_block_size))
        .filter(|&blocks| blocks > 0)
}

pub(crate) fn inventory(
    transfer: &Value,
    mode: DisaggregationMode,
    ranks: Range<u32>,
    block_size: u32,
    events: Vec<KvEventSource>,
    metadata: &EngineConfig,
) -> Result<Vec<InventorySource>, DynamoError> {
    let section = &transfer["kv_connector_extra_config"]["dynamo_state_agent"];
    let host = section["raw_advertise_host"]
        .as_str()
        .and_then(|host| validate_advertise_host(host, false))
        .ok_or_else(|| {
            client::invalid_argument("dynamo_state_agent requires a connectable raw_advertise_host")
        })?;
    let owner_map = section["cache_owner_ids"]
        .as_object()
        .filter(|owners| !ranks.is_empty() && owners.len() == ranks.len())
        .ok_or_else(|| {
            client::invalid_argument(
                "dynamo_state_agent requires one CacheOwnerId per managed global DP rank",
            )
        })?;
    let owners = ranks
        .clone()
        .map(|rank| {
            let raw = owner_map
                .get(&rank.to_string())
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    client::invalid_argument(
                        "missing dynamo_state_agent CacheOwnerId for managed global DP rank",
                    )
                })?;
            let owner = raw
                .parse::<CacheOwnerId>()
                .ok()
                .filter(|owner| owner.to_string() == raw)
                .ok_or_else(|| {
                    client::invalid_argument("invalid canonical dynamo_state_agent CacheOwnerId")
                })?;
            Ok((raw, owner))
        })
        .collect::<Result<Vec<_>, DynamoError>>()?;
    if mode.is_encode() || block_size == 0 || events.len() != ranks.len() {
        return Err(client::invalid_argument(
            "dynamo_state_agent requires an LLM worker with ZMQ KV events for every DP rank",
        ));
    }
    let mut owner_ids = owners.iter().map(|(raw, _)| *raw).collect::<Vec<_>>();
    owner_ids.sort_unstable();
    let digest = Sha256::digest(owner_ids.join("\n"));
    let topic = format!("{:x}", digest)[..16].to_string();
    let configs = connector_configs(transfer);
    let mut kvcr = configs
        .into_iter()
        .flat_map(tiers)
        .filter(|tier| tier["type"] == "kvcr")
        .peekable();
    let process_local_inventory =
        kvcr.peek().is_some() && kvcr.all(|tier| tier["kvcr_service_socket_path"].is_null());
    let endpoints = metadata
        .runtime_data
        .get(KV_HINT_TRANSFER_SOURCE_CONTROL_ENDPOINTS_RUNTIME_KEY);
    let role = metadata
        .runtime_data
        .get(KV_HINT_TRANSFER_WORKER_TYPE_RUNTIME_KEY)
        .and_then(Value::as_str);
    events
        .into_iter()
        .map(|event| {
            let KvEventSource::Zmq {
                endpoint,
                topic: reported_topic,
                dp_rank,
                image_token_id,
                ..
            } = event
            else {
                return Err(client::invalid_argument(
                    "dynamo_state_agent requires ZMQ KV events",
                ));
            };
            if reported_topic != topic || !ranks.contains(&dp_rank) {
                return Err(client::invalid_argument(
                    "vLLM raw event rank/topic does not match dynamo_state_agent configuration",
                ));
            }
            let port = endpoint
                .strip_prefix("tcp://")
                .and_then(|addr| addr.rsplit_once(':'))
                .and_then(|(_, port)| port.parse::<u16>().ok())
                .filter(|port| *port != 0)
                .ok_or_else(|| {
                    client::invalid_argument("dynamo_state_agent requires TCP raw event endpoints")
                })?;
            let router_hint = endpoints
                .and_then(|endpoints| endpoints[dp_rank.to_string()].as_str())
                .zip(role);
            if router_hint.is_some_and(|(endpoint, _)| !is_advertised_tcp_endpoint(endpoint, false))
            {
                return Err(client::invalid_argument(
                    "dynamo_state_agent requires a non-loopback KV hint source control endpoint",
                ));
            }
            let router_hint_source = router_hint.map(|(endpoint, role)| RouterHintSourceMetadata {
                source_control_endpoint: endpoint.into(),
                worker_type: role.into(),
                topology_domains: Default::default(),
            });
            Ok(InventorySource {
                owner: owners[(dp_rank - ranks.start) as usize].1,
                dp_rank,
                block_size,
                ingress_protocol: KvStateIngressProtocol::VllmResidencyV1,
                raw_endpoint: format!("tcp://{host}:{port}"),
                raw_topic: topic.clone(),
                image_token_id,
                engine_owned_mm_identity: false,
                process_local_inventory,
                router_hint_source,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{model::DiscoveredModel, test_fixtures};

    #[test]
    fn inventory_attaches_only_to_the_configured_worker_topic() {
        let owner = "01010101010101010101010101010101:02020202020202020202020202020202/0303030303030303/00000000000000000000000000000000";
        let transfer = json!({"kv_connector_extra_config":{
            "dynamo_state_agent":{"raw_advertise_host":"10.1.2.3","cache_owner_ids":{"4":owner}},
            "secondary_tiers":[{"type":"kvcr","router_capabilities":["router_hint"],
                "control_advertise_host":"10.1.2.3","control_ports":[17771]}]
        }});
        let mut config = EngineConfig::default();
        register(&transfer, DisaggregationMode::Aggregated, 4..5, &mut config).unwrap();
        let event = |topic: String| KvEventSource::Zmq {
            heartbeat_timeout: None,
            endpoint: "tcp://127.0.0.1:23084".into(),
            topic,
            dp_rank: 4,
            image_token_id: None,
            idempotent_stores: false,
        };
        let sources = inventory(
            &transfer,
            DisaggregationMode::Aggregated,
            4..5,
            64,
            vec![event(format!("{:x}", Sha256::digest(owner))[..16].into())],
            &config,
        )
        .unwrap();
        assert_eq!(sources[0].owner.to_string(), owner);
        assert_eq!(sources[0].raw_endpoint, "tcp://10.1.2.3:23084");
        assert_eq!(
            sources[0]
                .router_hint_source
                .as_ref()
                .unwrap()
                .source_control_endpoint,
            "tcp://10.1.2.3:17771"
        );
        assert!(sources[0].process_local_inventory);
        let mut loopback = transfer.clone();
        loopback["kv_connector_extra_config"]["secondary_tiers"][0]["control_advertise_host"] =
            json!("127.0.0.1");
        let mut loopback_config = EngineConfig::default();
        assert!(
            register(
                &loopback,
                DisaggregationMode::Aggregated,
                4..5,
                &mut loopback_config
            )
            .unwrap()
        );
        assert_eq!(
            loopback_config.runtime_data[KV_HINT_TRANSFER_SOURCE_CONTROL_ENDPOINTS_RUNTIME_KEY]["4"],
            "tcp://127.0.0.1:17771"
        );
        assert!(
            inventory(
                &loopback,
                DisaggregationMode::Aggregated,
                4..5,
                64,
                vec![event(format!("{:x}", Sha256::digest(owner))[..16].into())],
                &loopback_config,
            )
            .is_err()
        );
        assert!(
            inventory(
                &transfer,
                DisaggregationMode::Aggregated,
                4..5,
                64,
                vec![event("kv-events".into())],
                &config
            )
            .is_err()
        );
    }

    #[test]
    fn rounds_down_to_whole_router_blocks_without_reporting_zero() {
        let transfer = json!({"kv_connector_extra_config":{
            "secondary_tiers":[{"type":"kvcr","secondary_g2_slots":2}]
        }});
        assert_eq!(cache_owner_capacity_blocks(&transfer, 16, 16), Some(2));
        assert_eq!(cache_owner_capacity_blocks(&transfer, 16, 64), None);
        assert_eq!(cache_owner_capacity_blocks(&transfer, 0, 16), None);
    }

    #[test]
    fn publishes_opted_in_sources_by_global_rank() {
        let model =
            DiscoveredModel::from_proto(test_fixtures::model_info(), test_fixtures::server_info())
                .unwrap();
        let mut engine = model.engine_config(true).unwrap();
        let transfer = json!({"kv_connector":"MultiConnector","kv_connector_extra_config":{"connectors":[
            {"kv_connector_extra_config":{"secondary_tiers":[
                {"type":"kvcr","router_capabilities":["router_hint"],
                 "control_advertise_host":"2001:db8::1","control_ports":[17771,"17772"]}
            ]}}
        ]}});
        assert!(
            !register(
                &json!({}),
                DisaggregationMode::Aggregated,
                4..6,
                &mut engine
            )
            .unwrap()
        );
        assert!(
            !engine
                .runtime_data
                .contains_key(KV_HINT_TRANSFER_CAPABILITY_KEY)
        );
        assert!(register(&transfer, DisaggregationMode::Aggregated, 4..5, &mut engine).is_err());
        for (key, value) in [
            ("control_advertise_host", Value::Null),
            ("control_advertise_host", json!("0.0.0.0")),
            ("control_ports", Value::Null),
            ("control_ports", json!([0, 65536])),
        ] {
            let mut invalid = transfer.clone();
            invalid["kv_connector_extra_config"]["connectors"][0]["kv_connector_extra_config"]["secondary_tiers"]
                [0][key] = value;
            assert!(register(&invalid, DisaggregationMode::Aggregated, 4..6, &mut engine).is_err());
        }
        assert!(
            !engine
                .runtime_data
                .contains_key(KV_HINT_TRANSFER_CAPABILITY_KEY)
        );
        assert!(register(&transfer, DisaggregationMode::Aggregated, 4..6, &mut engine).unwrap());
        assert_eq!(
            engine.runtime_data[KV_HINT_TRANSFER_CAPABILITY_KEY],
            json!(true)
        );
        assert_eq!(
            engine.runtime_data[KV_HINT_TRANSFER_WORKER_TYPE_RUNTIME_KEY],
            json!("aggregated")
        );
        assert_eq!(
            engine.runtime_data[KV_HINT_TRANSFER_SOURCE_CONTROL_ENDPOINTS_RUNTIME_KEY],
            json!({"4":"tcp://[2001:db8::1]:17771","5":"tcp://[2001:db8::1]:17772"})
        );
    }
}
