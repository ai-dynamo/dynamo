// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::net::IpAddr;
use std::ops::Range;

use dynamo_backend_common::state_agent::{
    CacheOwnerId, InventorySource, KvStateIngressProtocol, RouterHintSourceMetadata,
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
        .filter(|host| !host.is_empty())
        .and_then(|host| match host.parse::<IpAddr>() {
            Ok(ip) if ip.is_unspecified() => None,
            Ok(IpAddr::V6(ip)) => Some(format!("[{ip}]")),
            Ok(IpAddr::V4(ip)) => Some(ip.to_string()),
            Err(_) => Some(host.to_string()),
        })
        .ok_or_else(|| {
            client::invalid_argument("KV transfer hints require control_advertise_host")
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
        .filter(|host| {
            !host.is_empty()
                && !host.chars().any(char::is_whitespace)
                && !host.contains(['/', '@', '?', '#', '*'])
                && !host.trim_end_matches('.').eq_ignore_ascii_case("localhost")
        })
        .filter(|host| {
            let literal = host.trim_start_matches('[').trim_end_matches(']');
            match literal.parse::<IpAddr>() {
                Ok(IpAddr::V6(ip)) => {
                    host.starts_with('[')
                        && host.ends_with(']')
                        && !ip.is_unspecified()
                        && !ip.is_loopback()
                        && !ip
                            .to_ipv4_mapped()
                            .is_some_and(|ip| ip.is_unspecified() || ip.is_loopback())
                }
                Ok(IpAddr::V4(ip)) => *host == literal && !ip.is_unspecified() && !ip.is_loopback(),
                Err(_) => {
                    !host.contains(['[', ']', ':'])
                        && !host.chars().all(|c| c.is_ascii_digit() || c == '.')
                }
            }
        })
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
            let router_hint_source = endpoints
                .and_then(|endpoints| endpoints[dp_rank.to_string()].as_str())
                .zip(role)
                .map(|(endpoint, role)| RouterHintSourceMetadata {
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
