// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Startup parameters and provider registration for the default policy.

use dynamo_kv_router::plugins::worker_selection::*;
use std::sync::Arc;

use super::{Preset, policy_for_role};

/// Policy type of the `kvcr` preset, selected under a `worker_selection` role.
pub const KVCR_POLICY_TYPE: &str = "kvcr";

#[derive(Default, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Parameters {
    overlap_score_credit: Option<f64>,
    overlap_score_credit_decay: Option<f64>,
    prefill_load_scale: Option<f64>,
    decode_active_request_weight: Option<f64>,
    host_cache_hit_weight: Option<f64>,
    disk_cache_hit_weight: Option<f64>,
    shared_cache_multiplier: Option<f64>,
    router_temperature: Option<f64>,
}

/// Only the startup values consumed by the default scorer and picker.
#[derive(Clone, Copy, serde::Serialize)]
pub(super) struct PolicyParameters {
    pub(super) overlap_score_credit: f64,
    pub(super) overlap_score_credit_decay: f64,
    pub(super) prefill_load_scale: f64,
    pub(super) decode_active_request_weight: f64,
    pub(super) host_cache_hit_weight: f64,
    pub(super) disk_cache_hit_weight: f64,
    pub(super) shared_cache_multiplier: f64,
    pub(super) router_temperature: f64,
}

impl From<&SelectionConfig> for PolicyParameters {
    fn from(config: &SelectionConfig) -> Self {
        Parameters::default().resolve(config, None)
    }
}

impl PolicyParameters {
    /// Startup values for a policy serving `role`, with no policy-instance parameters.
    pub(super) fn for_role(config: &SelectionConfig, role: WorkerType) -> Self {
        Parameters::default().resolve(config, Some(role))
    }
}

/// `decode_active_request_weight` prices every active request on a candidate as decode work. A
/// prefill-only worker runs no decode, so it does not inherit the router-wide value (for example
/// `DYN_ROUTER_DECODE_ACTIVE_REQUEST_WEIGHT`): there the term would rank prefill workers by request
/// count alone and outweigh their cached prefix. A prefill policy that wants a per-request cost
/// sets `decode_active_request_weight` in its own parameters.
fn inherited_decode_active_request_weight(
    config: &SelectionConfig,
    role: Option<WorkerType>,
) -> f64 {
    if matches!(role, Some(WorkerType::Prefill)) {
        0.0
    } else {
        config.decode_active_request_weight()
    }
}

impl Parameters {
    fn validate(&self) -> Result<(), WorkerSelectionPolicyProviderError> {
        for (name, value) in [
            ("overlap_score_credit", self.overlap_score_credit),
            (
                "overlap_score_credit_decay",
                self.overlap_score_credit_decay,
            ),
            ("prefill_load_scale", self.prefill_load_scale),
            (
                "decode_active_request_weight",
                self.decode_active_request_weight,
            ),
            ("host_cache_hit_weight", self.host_cache_hit_weight),
            ("disk_cache_hit_weight", self.disk_cache_hit_weight),
            ("shared_cache_multiplier", self.shared_cache_multiplier),
            ("router_temperature", self.router_temperature),
        ] {
            if value.is_some_and(|value| !value.is_finite() || value < 0.0) {
                return Err(WorkerSelectionPolicyProviderError::new(format!(
                    "{name} must be finite and non-negative"
                )));
            }
        }
        Ok(())
    }

    fn resolve(&self, config: &SelectionConfig, role: Option<WorkerType>) -> PolicyParameters {
        let overlap_score_credit = self
            .overlap_score_credit
            .unwrap_or(config.overlap_score_credit());
        // Legacy load-only configs retain tier weights for host accounting. Only explicit
        // policy parameters enable tier scoring independently of device credit.
        let inherited_cache_weight = |weight| {
            if overlap_score_credit == 0.0 {
                0.0
            } else {
                weight
            }
        };
        PolicyParameters {
            overlap_score_credit,
            overlap_score_credit_decay: self
                .overlap_score_credit_decay
                .unwrap_or(config.overlap_score_credit_decay()),
            prefill_load_scale: self
                .prefill_load_scale
                .unwrap_or(config.prefill_load_scale()),
            decode_active_request_weight: self
                .decode_active_request_weight
                .unwrap_or_else(|| inherited_decode_active_request_weight(config, role)),
            host_cache_hit_weight: self
                .host_cache_hit_weight
                .unwrap_or(inherited_cache_weight(config.host_cache_hit_weight())),
            disk_cache_hit_weight: self
                .disk_cache_hit_weight
                .unwrap_or(inherited_cache_weight(config.disk_cache_hit_weight())),
            shared_cache_multiplier: self.shared_cache_multiplier.unwrap_or_else(|| {
                inherited_cache_weight(config.shared_cache_multiplier().unwrap_or(
                    match config.shared_cache_type() {
                        SharedCacheType::None => 0.0,
                        SharedCacheType::Hicache => 0.5,
                    },
                ))
            }),
            router_temperature: self
                .router_temperature
                .unwrap_or(config.router_temperature()),
        }
    }
}

impl PolicyParameters {
    pub(super) fn snapshot(&self) -> serde_json::Map<String, serde_json::Value> {
        let serde_json::Value::Object(parameters) = serde_json::json!(self) else {
            unreachable!("PolicyParameters is a struct that serializes to a JSON object")
        };
        parameters
    }

    pub(super) fn from_runtime(
        values: serde_json::Map<String, serde_json::Value>,
        config: &SelectionConfig,
    ) -> Result<Self, RuntimePolicyError> {
        // Runtime maps are resolved; startup parameters may be absent or null.
        if values.values().any(serde_json::Value::is_null) {
            return Err(RuntimePolicyError::InvalidParameters(
                "resolved runtime parameters must be numbers".into(),
            ));
        }
        let parameters: Parameters = serde_json::from_value(serde_json::Value::Object(values))
            .map_err(|error| RuntimePolicyError::InvalidParameters(error.to_string()))?;
        parameters
            .validate()
            .map_err(|error| RuntimePolicyError::InvalidParameters(error.to_string()))?;
        Ok(parameters.resolve(config, None))
    }
}

/// Register the named default and the `kvcr` preset, which take the same parameters.
pub(crate) fn register(
    registry: &mut RouterPluginRegistry,
) -> Result<(), WorkerSelectionPolicyRegistryError> {
    for (policy_type, preset) in [
        ("dynamo-default-cost-fn", Preset::Default),
        (KVCR_POLICY_TYPE, Preset::Kvcr),
    ] {
        registry.register_worker_selection(
            policy_type,
            Arc::new(move |parameters| {
                let parameters: Parameters = parameters.deserialize()?;
                parameters.validate()?;
                Ok(Arc::new(move |context| {
                    policy_for_role(
                        context.selection_config().clone(),
                        context.worker_type(),
                        parameters.resolve(context.selection_config(), Some(context.worker_type())),
                        preset,
                    )
                }))
            }),
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_kv_router::config::KvRouterConfig;

    fn selection(weight: f64) -> SelectionConfig {
        SelectionConfig::from(&KvRouterConfig {
            decode_active_request_weight: weight,
            ..Default::default()
        })
    }

    #[test]
    fn prefill_does_not_inherit_the_router_wide_decode_request_weight() {
        let config = selection(100_000.0);
        assert_eq!(
            PolicyParameters::for_role(&config, WorkerType::Prefill).decode_active_request_weight,
            0.0
        );
        for role in [WorkerType::Decode, WorkerType::Aggregated] {
            assert_eq!(
                PolicyParameters::for_role(&config, role).decode_active_request_weight,
                100_000.0,
                "role={role:?}"
            );
        }
        // Without a role (the role-less constructors) the router-wide value still applies.
        assert_eq!(
            PolicyParameters::from(&config).decode_active_request_weight,
            100_000.0
        );
    }

    #[test]
    fn an_explicit_prefill_parameter_is_kept() {
        let parameters = Parameters {
            decode_active_request_weight: Some(7.0),
            ..Default::default()
        };
        let resolved = parameters.resolve(&selection(100_000.0), Some(WorkerType::Prefill));
        assert_eq!(resolved.decode_active_request_weight, 7.0);
    }
}
