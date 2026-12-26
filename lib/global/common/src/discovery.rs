// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The JSON of the Global Discovery Service's HTTP API. A reader ignores
//! fields it does not know, so the service can add a field before its clients
//! use it.

use std::net::IpAddr;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use thiserror::Error;
use url::Url;

use crate::pool::{PoolKey, PoolLocation};
use crate::replicas::RouterReplica;

/// `POST /pools` body. A PoolRelay sends it on a timer, and each call is also
/// the pool's heartbeat. It says where the pool is, not what it serves:
/// routers learn a pool's models from its PoolRelays' state streams. Older
/// PoolRelays also send `model`, `capabilities` and `capacity`, which the
/// service ignores.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolRegistration {
    pub key: PoolKey,
    pub location: PoolLocation,
    /// Local frontends the Global Router sends requests to.
    #[serde(default)]
    pub frontends: Vec<Url>,
}

/// `POST /routers` body. The identity names one process incarnation, and the
/// endpoint must reach that replica's Relay receiver directly.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "RouterRegistrationFields")]
pub struct RouterRegistration {
    pub replica: String,
    pub url: Url,
}

#[derive(Debug, Error)]
#[error("invalid router registration: {0}")]
pub struct RouterRegistrationError(pub &'static str);

impl RouterRegistration {
    pub fn validate(&self) -> Result<(), RouterRegistrationError> {
        if self.replica.is_empty()
            || self.replica.len() > 256
            || self
                .replica
                .chars()
                .any(|c| c.is_whitespace() || c.is_control())
        {
            return Err(RouterRegistrationError(
                "replica must be 1–256 bytes without whitespace or controls",
            ));
        }
        let url = &self.url;
        if !matches!(url.scheme(), "http" | "https")
            || url.host().is_none()
            || !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
            || url.path() != "/"
            || url.port() == Some(0)
        {
            return Err(RouterRegistrationError(
                "url must be an HTTP(S) authority without credentials, path, query or fragment",
            ));
        }
        let ip = match url.host() {
            Some(url::Host::Ipv4(ip)) => Some(IpAddr::V4(ip)),
            Some(url::Host::Ipv6(ip)) => Some(IpAddr::V6(ip).to_canonical()),
            Some(url::Host::Domain(domain)) if domain.contains('*') => {
                return Err(RouterRegistrationError("url must not advertise a wildcard"));
            }
            _ => None,
        };
        if ip.is_some_and(|ip| ip.is_unspecified() || ip.is_multicast()) {
            return Err(RouterRegistrationError(
                "url must advertise a unicast address",
            ));
        }
        Ok(())
    }
}

#[derive(Deserialize)]
struct RouterRegistrationFields {
    replica: String,
    url: Url,
}

impl TryFrom<RouterRegistrationFields> for RouterRegistration {
    type Error = RouterRegistrationError;

    fn try_from(fields: RouterRegistrationFields) -> Result<Self, Self::Error> {
        let registration = Self {
            replica: fields.replica,
            url: fields.url,
        };
        registration.validate()?;
        Ok(registration)
    }
}

/// `POST /pools` reply: register again after the heartbeat interval. If the
/// lease passes with no successful registration, the pool drops out of
/// `GET /pools`.
///
/// Both are whole seconds, and the interval is above zero and below the
/// lease. A reply that breaks this does not parse, so it cannot make a
/// PoolRelay register in a tight loop, and every `Lease` can be written as
/// JSON and read back. There is no upper bound: a service bounds the lease it
/// grants, and a client follows any lease it is given.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "LeaseFields")]
#[must_use = "register again after `heartbeat_interval`"]
pub struct Lease {
    heartbeat_interval_s: u64,
    lease_duration_s: u64,
}

impl Lease {
    pub fn new(heartbeat_interval_s: u64, lease_duration_s: u64) -> Result<Self, LeaseError> {
        if heartbeat_interval_s == 0 || heartbeat_interval_s >= lease_duration_s {
            return Err(LeaseError {
                heartbeat_interval_s,
                lease_duration_s,
            });
        }
        Ok(Self {
            heartbeat_interval_s,
            lease_duration_s,
        })
    }

    pub fn heartbeat_interval(&self) -> Duration {
        Duration::from_secs(self.heartbeat_interval_s)
    }

    pub fn duration(&self) -> Duration {
        Duration::from_secs(self.lease_duration_s)
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
#[error(
    "heartbeat interval {heartbeat_interval_s}s must be above zero and below the \
     {lease_duration_s}s lease"
)]
pub struct LeaseError {
    pub heartbeat_interval_s: u64,
    pub lease_duration_s: u64,
}

#[derive(Deserialize)]
struct LeaseFields {
    heartbeat_interval_s: u64,
    lease_duration_s: u64,
}

impl TryFrom<LeaseFields> for Lease {
    type Error = LeaseError;

    fn try_from(fields: LeaseFields) -> Result<Self, Self::Error> {
        Self::new(fields.heartbeat_interval_s, fields.lease_duration_s)
    }
}

/// `GET /pools` reply.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolsResponse {
    pub pools: Vec<PoolListing>,
    /// True when the service lists every pool, so a new router can tell a
    /// full list from a partial one.
    pub complete: bool,
}

/// One pool in `GET /pools`. What it serves comes from its PoolRelays' state
/// streams, not from here. Older services also list `model`, `capabilities`
/// and `capacity`, which readers ignore.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolListing {
    pub key: PoolKey,
    pub location: PoolLocation,
    /// Local frontends the Global Router sends requests to.
    #[serde(default)]
    pub frontends: Vec<Url>,
    /// The PoolRelays that stream this pool's state, by identity: on a trusted
    /// network, the Ready PoolRelay addresses that the pool's imported
    /// EndpointSlices list, as [`address_identity`] writes them. Routers warn
    /// about a state stream for the pool from another address. Empty when the
    /// service does not know the PoolRelays.
    #[serde(default)]
    pub relay_identities: Vec<String>,
}

/// Names a PoolRelay by one of its addresses on a trusted network, as
/// `ip:<address>`. An IPv4-mapped IPv6 address is written as IPv4, as
/// EndpointSlices list it. [`parse_address_identity`] reads it back.
pub fn address_identity(address: IpAddr) -> String {
    format!("ip:{}", address.to_canonical())
}

/// The address that `identity` names when it has the form that
/// [`address_identity`] writes, and `None` for any other identity. An
/// IPv4-mapped IPv6 address comes back as IPv4.
pub fn parse_address_identity(identity: &str) -> Option<IpAddr> {
    let address: IpAddr = identity.strip_prefix("ip:")?.parse().ok()?;
    Some(address.to_canonical())
}

/// `GET /routers` reply: every Global Router replica.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoutersResponse {
    pub routers: Vec<RouterReplica>,
    /// Partial snapshots preserve previously known replicas at the client.
    /// Older services always returned complete lists and omitted this field.
    #[serde(default = "true_by_default")]
    pub complete: bool,
    /// Whether the service takes `POST /pools`. A PoolRelay registers its
    /// pool only while this is true: a service that finds pools through MCS
    /// takes no registrations. Older services always took them.
    #[serde(default = "true_by_default")]
    pub accepts_pool_registrations: bool,
}

fn true_by_default() -> bool {
    true
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;

    fn round_trip<T: Serialize + for<'de> Deserialize<'de>>(json: Value) -> T {
        let parsed: T = serde_json::from_value(json.clone()).unwrap();
        assert_eq!(serde_json::to_value(&parsed).unwrap(), json);
        parsed
    }

    #[test]
    fn json_matches_the_service_and_its_clients() {
        let key =
            json!({"cluster_id": "aws-west", "namespace": "dynamo", "dgd_name": "mocker-west-1"});
        let location =
            json!({"region": "us-west-2", "availability_zone": null, "datacenter": null});
        round_trip::<PoolRegistration>(json!({
            "key": key,
            "location": location,
            "frontends": ["http://10.43.1.2:8000/"]
        }));
        round_trip::<PoolsResponse>(json!({
            "pools": [{
                "key": key,
                "location": location,
                "frontends": [],
                "relay_identities": ["ip:10.43.66.175", "ip:fd00::5"]
            }],
            "complete": true
        }));
        round_trip::<RoutersResponse>(json!({
            "routers": [{"replica": "aws-ohio/global-router-0", "url": "http://10.42.0.5:50051/"}],
            "complete": true,
            "accepts_pool_registrations": false
        }));
        let mapped: IpAddr = "::ffff:10.43.66.175".parse().unwrap();
        assert_eq!(address_identity(mapped), "ip:10.43.66.175");
        assert_eq!(address_identity("fd00::2".parse().unwrap()), "ip:fd00::2");
    }

    #[test]
    fn an_address_identity_parses_back_to_its_address() {
        let address = |text: &str| Some(text.parse::<IpAddr>().unwrap());
        for text in ["10.43.66.175", "fd00::2"] {
            let identity = address_identity(text.parse().unwrap());
            assert_eq!(parse_address_identity(&identity), address(text));
        }
        // Other ways to write the same addresses.
        assert_eq!(
            parse_address_identity("ip:::ffff:10.43.66.175"),
            address("10.43.66.175")
        );
        assert_eq!(parse_address_identity("ip:fd00:0:0::2"), address("fd00::2"));
        // Identities of other kinds name no address.
        for other in [
            "10.43.66.175",
            "ip:",
            "ip:relay.dynamo",
            "spiffe://east/relay",
        ] {
            assert_eq!(parse_address_identity(other), None);
        }
    }

    #[test]
    fn router_registration_rejects_unusable_identity_and_endpoint() {
        let valid = json!({"replica": "east/pod-uid", "url": "http://[fd00::2]:50051/"});
        round_trip::<RouterRegistration>(valid.clone());
        for replica in ["", "two words", "tab\tname", &"x".repeat(257)] {
            let mut body = valid.clone();
            body["replica"] = json!(replica);
            assert!(serde_json::from_value::<RouterRegistration>(body).is_err());
        }
        for url in [
            "ftp://host/",
            "http://0.0.0.0:50051/",
            "http://[::]:50051/",
            "http://224.0.0.1/",
            "http://host:0/",
            "http://user:pass@host/",
            "http://host/path",
            "http://host/?query",
            "http://host/#fragment",
        ] {
            let mut body = valid.clone();
            body["url"] = json!(url);
            assert!(
                serde_json::from_value::<RouterRegistration>(body).is_err(),
                "{url}"
            );
        }
        // An older service always listed every router and took registrations.
        let old: RoutersResponse = serde_json::from_value(json!({"routers": []})).unwrap();
        assert!(old.complete && old.accepts_pool_registrations);
    }

    #[test]
    fn a_lease_parses_unless_it_would_make_a_relay_spin() {
        let lease = round_trip::<Lease>(json!({"heartbeat_interval_s": 5, "lease_duration_s": 15}));
        assert_eq!(lease.heartbeat_interval(), Duration::from_secs(5));
        assert_eq!(lease.duration(), Duration::from_secs(15));
        // The longest lease a client could be given.
        let longest =
            round_trip::<Lease>(json!({"heartbeat_interval_s": 1, "lease_duration_s": u64::MAX}));
        assert_eq!(longest.duration(), Duration::from_secs(u64::MAX));
        for (interval, lease) in [(0, 15), (15, 15), (20, 15)] {
            let body = json!({"heartbeat_interval_s": interval, "lease_duration_s": lease});
            assert!(
                serde_json::from_value::<Lease>(body).is_err(),
                "{interval}s / {lease}s"
            );
        }
    }

    #[test]
    fn a_reply_without_its_list_does_not_parse() {
        // `{}` must not read as "no routers", or a PoolRelay would drop every
        // router connection.
        assert!(serde_json::from_value::<RoutersResponse>(json!({})).is_err());
        assert!(serde_json::from_value::<PoolsResponse>(json!({"complete": true})).is_err());
    }

    #[test]
    fn a_reader_skips_unknown_fields_and_fills_missing_lists() {
        // Either side can add a field, at any depth, before the other reads it.
        let key = json!({"cluster_id": "aws-west", "namespace": "dynamo", "dgd_name": "mocker-west-1", "new": 1});
        let location =
            json!({"region": "us-west-2", "availability_zone": null, "datacenter": null, "new": 1});
        serde_json::from_value::<PoolRegistration>(json!({
            "key": key, "location": location, "new": 1
        }))
        .unwrap();
        // An older PoolRelay still sends a model, capabilities and capacity,
        // even a model a newer reader would not accept.
        serde_json::from_value::<PoolRegistration>(json!({
            "key": key, "location": location, "model": " ",
            "capabilities": ["aggregated"], "capacity": [{"sku": "H100", "workers": 8}]
        }))
        .unwrap();
        // An older service still lists a model and capacity.
        serde_json::from_value::<PoolsResponse>(json!({
            "pools": [{
                "key": key, "location": location, "model": "Qwen/Qwen3-0.6B",
                "capacity": [{"sku": "H100", "workers": 8, "new": 1}], "new": 1
            }],
            "complete": true,
            "new": 1
        }))
        .unwrap();
        let _: Lease = serde_json::from_value(
            json!({"heartbeat_interval_s": 5, "lease_duration_s": 15, "new": 1}),
        )
        .unwrap();
        serde_json::from_value::<RoutersResponse>(json!({
            "routers": [{"replica": "aws-ohio/global-router-0", "url": "http://10.42.0.5:50051/", "new": 1}],
            "new": 1
        }))
        .unwrap();
    }
}
