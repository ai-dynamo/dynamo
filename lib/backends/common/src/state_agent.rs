// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

pub use dynamo_kv_indexer::host::RouterHintSourceMetadata;
pub use dynamo_router_protocol::identity::CacheOwnerId;
pub use dynamo_state_sync::membership::kv_state_agent::KvStateIngressProtocol;

mod attachment_owner;
pub use attachment_owner::{KvStateAttachmentDescriptor, KvStateAttachmentOwner};
use dynamo_router_protocol::worker::WorkerWithDpRank;
use dynamo_runtime::protocols::EndpointId;
use url::{Host, Url};

pub use dynamo_kv_hints::{
    KV_HINT_TRANSFER_CAPABILITY_KEY, KV_HINT_TRANSFER_SOURCE_CONTROL_ENDPOINTS_RUNTIME_KEY,
    KV_HINT_TRANSFER_WORKER_TYPE_RUNTIME_KEY,
};

pub fn validate_advertise_host(host: &str, allow_loopback: bool) -> Option<String> {
    if host.is_empty()
        || host.chars().any(char::is_whitespace)
        || host.contains(['/', '@', '?', '#', '*', '%', '\\'])
        || (!allow_loopback && host.trim_end_matches('.').eq_ignore_ascii_case("localhost"))
    {
        return None;
    }
    let literal = host
        .strip_prefix('[')
        .and_then(|host| host.strip_suffix(']'));
    if let Ok(ip) = literal.unwrap_or(host).parse::<std::net::Ipv6Addr>() {
        return (!ip.is_unspecified()
            && (allow_loopback || !ip.is_loopback())
            && !ip
                .to_ipv4_mapped()
                .is_some_and(|ip| ip.is_unspecified() || (!allow_loopback && ip.is_loopback())))
        .then(|| format!("[{ip}]"));
    }
    match Host::parse(host).ok()? {
        Host::Ipv4(ip) if !ip.is_unspecified() && (allow_loopback || !ip.is_loopback()) => {
            Some(ip.to_string())
        }
        Host::Domain(host) => Some(host),
        _ => None,
    }
}

pub fn is_advertised_tcp_endpoint(endpoint: &str, allow_loopback: bool) -> bool {
    if endpoint.chars().any(char::is_whitespace) || endpoint.contains('@') {
        return false;
    }
    Url::parse(endpoint).is_ok_and(|url| {
        url.scheme() == "tcp"
            && url.port().is_some_and(|port| port != 0)
            && url.path().is_empty()
            && url.query().is_none()
            && url.fragment().is_none()
            && url
                .host_str()
                .and_then(|host| validate_advertise_host(host, allow_loopback))
                .is_some()
    })
}

#[derive(Clone)]
pub struct InventorySource {
    pub owner: CacheOwnerId,
    pub dp_rank: u32,
    pub block_size: u32,
    pub ingress_protocol: KvStateIngressProtocol,
    pub raw_endpoint: String,
    pub raw_topic: String,
    pub image_token_id: Option<u32>,
    pub engine_owned_mm_identity: bool,
    pub process_local_inventory: bool,
    pub router_hint_source: Option<RouterHintSourceMetadata>,
}

impl InventorySource {
    pub(crate) fn descriptor(
        self,
        worker_id: u64,
        endpoint: EndpointId,
    ) -> KvStateAttachmentDescriptor {
        KvStateAttachmentDescriptor {
            cache_owner_id: self.owner,
            worker: WorkerWithDpRank {
                worker_id,
                dp_rank: self.dp_rank,
            },
            kv_state_endpoint: endpoint,
            indexer_domain_id: self.owner.pool().indexer_domain(),
            kv_block_size: self.block_size,
            ingress_protocol: self.ingress_protocol,
            raw_zmq_endpoint: self.raw_endpoint,
            raw_topic: self.raw_topic,
            image_token_id: self.image_token_id,
            video_token_id: None,
            engine_owned_mm_identity: self.engine_owned_mm_identity,
            process_local_inventory: self.process_local_inventory,
            router_hint_source: self.router_hint_source,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tcp_endpoints_require_connectable_hosts() {
        for host in [
            "localhost.",
            "127.0.0.2",
            "127.1",
            "[::1]",
            "[::ffff:127.0.0.1]",
        ] {
            let endpoint = format!("tcp://{host}:17771");
            assert!(!is_advertised_tcp_endpoint(&endpoint, false), "{host}");
            assert!(is_advertised_tcp_endpoint(&endpoint, true), "{host}");
        }
        for allow_loopback in [false, true] {
            for host in ["0.0.0.0", "[::]", "[::ffff:0.0.0.0]", "*"] {
                assert!(
                    !is_advertised_tcp_endpoint(&format!("tcp://{host}:17771"), allow_loopback),
                    "{host}"
                );
            }
            for host in ["kvcr.example", "10.1.2.3", "[2001:db8::1]"] {
                assert!(
                    is_advertised_tcp_endpoint(&format!("tcp://{host}:17771"), allow_loopback),
                    "{host}"
                );
            }
        }
    }
}
