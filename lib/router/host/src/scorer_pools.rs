// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::HashMap,
    net::{IpAddr, SocketAddr},
    sync::LazyLock,
};

use anyhow::{Context, Result, ensure};
use blake2::{Blake2s, Digest, digest::consts::U16};
use dynamo_frontend_protocols::worker::preprocessor::{PreprocessedRequest, ScorerAssignment};
use dynamo_runtime::config::environment_names::llm as env;
use rand::prelude::IndexedRandom;
use url::Url;

pub struct Pools {
    by_model: HashMap<String, Vec<String>>,
    origins: HashMap<String, Url>,
}

pub fn configured_pools() -> Result<&'static Pools> {
    static POOLS: LazyLock<Result<Pools>> = LazyLock::new(|| {
        let read = |name| {
            std::env::var_os(name)
                .map(|s| {
                    s.into_string()
                        .map_err(|_| anyhow::anyhow!("{name} must be UTF-8"))
                })
                .transpose()
        };
        Pools::parse(
            read(env::DYN_SGLANG_SCORER_POOLS)?.as_deref(),
            read(env::DYN_MONITOR_SCORES_ENDPOINTS)?.as_deref(),
        )
    });
    POOLS.as_ref().map_err(|e| anyhow::anyhow!("{e:#}"))
}

fn scorer_id(addr: SocketAddr) -> String {
    // Match SGLang: BLAKE2s-128 over packed IP bytes and the HTTP port in network order.
    let mut hash = Blake2s::<U16>::new();
    match addr.ip() {
        IpAddr::V4(ip) => hash.update(ip.octets()),
        IpAddr::V6(ip) => hash.update(ip.octets()),
    }
    hash.update(addr.port().to_be_bytes());
    format!("{:x}", hash.finalize())
}

/// Rendezvous hashing keeps a session on the same scorer across frontends and pool reordering.
fn select_owner<'a>(
    owners: &'a [String],
    model: &str,
    salt: Option<&str>,
    session: Option<&str>,
) -> &'a String {
    let selected = if let Some(session) = session {
        let mut key = Blake2s::<U16>::new();
        for field in [model, salt.unwrap_or_default(), session] {
            key.update((field.len() as u64).to_be_bytes());
            key.update(field.as_bytes());
        }
        owners
            .iter()
            .max_by_key(|owner| key.clone().chain_update(owner.as_bytes()).finalize())
    } else {
        owners.choose(&mut rand::rng())
    };
    selected.expect("validated nonempty pool")
}

impl Pools {
    pub fn origins(&self) -> &HashMap<String, Url> {
        &self.origins
    }

    pub fn parse(config: Option<&str>, fixed: Option<&str>) -> Result<Self> {
        let mut by_model: HashMap<String, Vec<String>> =
            serde_json::from_str(config.unwrap_or("{}"))
                .context("invalid DYN_SGLANG_SCORER_POOLS")?;
        let mut origins: HashMap<String, Url> = serde_json::from_str(fixed.unwrap_or("{}"))
            .context("invalid DYN_MONITOR_SCORES_ENDPOINTS")?;
        ensure!(
            fixed.is_none() || !origins.is_empty(),
            "at least one monitor scorer is required"
        );
        for (model, owners) in &mut by_model {
            ensure!(
                !model.is_empty() && !owners.is_empty(),
                "scorer pools need a model and at least one scorer address"
            );
            for owner in owners.iter_mut() {
                let addr: SocketAddr = owner
                    .parse()
                    .with_context(|| format!("invalid scorer address {owner} for {model}"))?;
                ensure!(
                    !addr.ip().is_unspecified() && addr.port() != 0 && !owner.contains('%'),
                    "expected a concrete scorer IP and HTTP port for {model}: {owner}"
                );
                *owner = scorer_id(addr);
                let url = Url::parse(&format!("http://{addr}"))?;
                if let Some(previous) = origins.insert(owner.clone(), url.clone()) {
                    ensure!(
                        previous == url,
                        "conflicting monitor scorer origins for {owner}"
                    );
                }
            }
            owners.sort_unstable();
            ensure!(
                owners.windows(2).all(|w| w[0] != w[1]),
                "duplicate scorer in pool for {model}"
            );
        }
        Ok(Self { by_model, origins })
    }

    pub fn admit(&self, model: &str, request: &mut PreprocessedRequest, session: Option<&str>) {
        if let Some(owners) = self.by_model.get(model) {
            let routing = request.routing.get_or_insert_default();
            let cache_salt = routing.cache_namespace.take();
            let owner = select_owner(owners, model, cache_salt.as_deref(), session);
            routing.cache_namespace = Some(format!(
                "sglang-scorer-v1:{owner}:{}",
                cache_salt.as_deref().unwrap_or_default()
            ));
            request.scorer_assignment = Some(ScorerAssignment {
                owner: owner.clone(),
                cache_salt,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_frontend_protocols::worker::preprocessor::RoutingHints;
    use serde_json::json;

    const A: &str = "489c8830ffcaf9b267f8e8036966e212";
    const B: &str = "b728347217963954a1120776cfb2f56d";
    const IPV4: &str = "10.0.0.7:8001";
    const IPV6: &str = "[fd00::9]:8001";

    #[test]
    fn addresses_resolve_to_sglang_ids_and_trusted_origins() {
        let config = json!({"beam": [IPV4, IPV6], "other-model": [IPV4]}).to_string();
        let fixed = json!({"zone-a": "https://legacy"}).to_string();
        let pools = Pools::parse(Some(&config), Some(&fixed)).unwrap();
        assert_eq!(pools.by_model["beam"], [A, B]);
        assert_eq!(pools.by_model["other-model"], [A]);
        assert_eq!(pools.origins[A].as_str(), "http://10.0.0.7:8001/");
        assert_eq!(pools.origins[B].as_str(), "http://[fd00::9]:8001/");
        assert_eq!(pools.origins["zone-a"].as_str(), "https://legacy/");
        let conflict = json!({A: "http://another-scorer"}).to_string();
        assert!(Pools::parse(Some(&config), Some(&conflict)).is_err());
    }

    #[test]
    fn rejects_invalid_or_duplicate_scorer_addresses() {
        for owners in [
            json!([]),
            json!([A]),
            json!(["scorer:8001"]),
            json!(["0.0.0.0:8001"]),
            json!(["[::]:8001"]),
            json!(["10.0.0.7:0"]),
            json!(["[fd00::9%2]:8001"]),
            json!(["http://10.0.0.7:8001"]),
            json!([IPV6, "[fd00:0:0:0:0:0:0:9]:8001"]),
        ] {
            let config = json!({"model": owners}).to_string();
            assert!(Pools::parse(Some(&config), None).is_err(), "{config}");
        }
    }

    #[test]
    fn sessions_are_stable_across_frontends_and_pool_changes() {
        let owners = ["a", "b", "c"].map(String::from);
        let reordered = ["c", "a", "b"].map(String::from);
        let mut selected = std::collections::HashSet::new();
        for i in 0..128 {
            let session = i.to_string();
            let pick = |pool| select_owner(pool, "beam", Some("tenant"), Some(&session));
            let owner = pick(&owners);
            assert_eq!(owner, pick(&reordered));
            if owner != "c" {
                assert_eq!(owner, pick(&owners[..2]));
            }
            selected.insert(owner);
        }
        assert_eq!(selected.len(), owners.len());
    }

    #[test]
    fn admission_preserves_compute_targets_and_original_tenant_salt() {
        let config = json!({"tiny": [IPV4, IPV6]}).to_string();
        let pools = Pools::parse(Some(&config), None).unwrap();
        for salt in [None, Some("tenant:with:colons")] {
            let mut request = PreprocessedRequest::builder()
                .model("tiny".into())
                .token_ids(vec![1])
                .sampling_options(Default::default())
                .stop_conditions(Default::default())
                .output_options(Default::default())
                .routing(Some(RoutingHints {
                    prefill_worker_id: Some(11),
                    decode_worker_id: Some(22),
                    cache_namespace: salt.map(str::to_string),
                    ..Default::default()
                }))
                .build()
                .unwrap();
            pools.admit("legacy", &mut request, None);
            assert!(request.scorer_assignment.is_none());
            assert_eq!(
                request.routing.as_ref().unwrap().cache_namespace.as_deref(),
                salt
            );
            pools.admit("tiny", &mut request, None);
            let pinned = request.scorer_assignment.as_ref().unwrap();
            assert!([A, B].contains(&pinned.owner.as_str()));
            assert_eq!(pinned.cache_salt.as_deref(), salt);
            let wire = serde_json::to_value(&request).unwrap();
            assert_eq!(
                wire["routing"]["cache_salt"],
                format!(
                    "sglang-scorer-v1:{}:{}",
                    pinned.owner,
                    salt.unwrap_or_default()
                )
            );
            assert_eq!(wire["routing"]["prefill_worker_id"], 11);
            assert_eq!(wire["routing"]["decode_worker_id"], 22);
            let copy: PreprocessedRequest = serde_json::from_value(wire).unwrap();
            assert_eq!(copy.scorer_assignment, request.scorer_assignment);
        }
    }
}
