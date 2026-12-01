// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::HashMap, sync::LazyLock};

use anyhow::{Context, Result, ensure};
use dynamo_frontend_protocols::worker::preprocessor::{PreprocessedRequest, ScorerAssignment};
use dynamo_runtime::config::environment_names::llm as env;
use rand::prelude::IndexedRandom;

pub(crate) struct Pools(HashMap<String, Vec<String>>);

pub(crate) fn configured_pools() -> Result<&'static Pools> {
    static POOLS: LazyLock<Result<Pools>> = LazyLock::new(|| {
        let Some(value) = std::env::var_os(env::DYN_SGLANG_SCORER_POOLS) else {
            return Ok(Pools(HashMap::new()));
        };
        parse_pools(
            value
                .to_str()
                .context("DYN_SGLANG_SCORER_POOLS must be UTF-8")?,
            &std::env::var(env::DYN_MONITOR_SCORES_ENDPOINTS)
                .context("named SGLang scorers require DYN_MONITOR_SCORES_ENDPOINTS")?,
        )
    });
    POOLS.as_ref().map_err(|e| anyhow::anyhow!("{e:#}"))
}

fn parse_pools(config: &str, endpoints: &str) -> Result<Pools> {
    let mut pools: HashMap<String, Vec<String>> =
        serde_json::from_str(config).context("invalid DYN_SGLANG_SCORER_POOLS")?;
    let origins: HashMap<String, String> =
        serde_json::from_str(endpoints).context("invalid DYN_MONITOR_SCORES_ENDPOINTS")?;
    for (model, owners) in &mut pools {
        ensure!(
            !model.is_empty() && !owners.is_empty(),
            "scorer pools need a model and at least one owner"
        );
        owners.sort_unstable();
        ensure!(
            owners.windows(2).all(|w| w[0] != w[1]),
            "duplicate scorer in pool for {model}"
        );
        for owner in owners {
            ensure!(
                owner.len() == 32
                    && owner
                        .bytes()
                        .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)),
                "invalid SGLang scorer ID {owner} for {model}"
            );
            ensure!(
                origins.contains_key(owner),
                "missing HTTP origin for scorer {owner} in {model}"
            );
        }
    }
    Ok(Pools(pools))
}

impl Pools {
    pub(crate) fn admit(&self, model: &str, request: &mut PreprocessedRequest) {
        if let Some(owners) = self.0.get(model) {
            // Choose at admission, before the retry manager clones the request for either PD leg.
            let owner = owners
                .choose(&mut rand::rng())
                .expect("validated nonempty pool");
            let routing = request.routing.get_or_insert_default();
            let cache_salt = routing.cache_namespace.take();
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
    const B: &str = "00001111222233334444555566667777";

    #[test]
    fn each_owner_must_have_a_trusted_read_target() {
        let endpoints = json!({ A: "http://10.0.0.7:8001", "beam": "http://legacy" }).to_string();
        for owners in [
            json!([]),
            json!(["beam"]),
            json!([B]),
            json!([A, A]),
            json!([A.to_uppercase()]),
        ] {
            assert!(parse_pools(&json!({"model": owners}).to_string(), &endpoints).is_err());
        }
        assert!(parse_pools(&json!({"model": [A]}).to_string(), &endpoints).is_ok());
    }

    #[test]
    fn admission_preserves_compute_targets_and_original_tenant_salt() {
        let pools = parse_pools(
            &json!({"tiny": [A,B]}).to_string(),
            &json!({ A: "http://scorer-a", B: "http://scorer-b" }).to_string(),
        )
        .unwrap();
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
            pools.admit("legacy", &mut request);
            assert!(request.scorer_assignment.is_none());
            assert_eq!(
                request.routing.as_ref().unwrap().cache_namespace.as_deref(),
                salt
            );
            pools.admit("tiny", &mut request);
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
