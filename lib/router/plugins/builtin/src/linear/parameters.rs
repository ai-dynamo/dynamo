// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Startup parameters and provider registration for the linear policy.

use dynamo_kv_router::plugins::worker_selection::*;
use parking_lot::Mutex;
use std::sync::{Arc, Once};

use super::{Preset, policy_for_role};

/// Policy type of the `kvcr` preset, selected under a `worker_selection` role.
pub const KVCR_POLICY_TYPE: &str = "kvcr";

const LINEAR_POLICY_TYPE: &str = "dynamo-linear-cost-fn";
const LEGACY_LINEAR_POLICY_TYPE: &str = "dynamo-default-cost-fn";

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

/// Only the startup values consumed by the linear scorer and picker.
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
        Parameters::default().resolve(config)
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

    fn resolve(&self, config: &SelectionConfig) -> PolicyParameters {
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
                .unwrap_or(config.decode_active_request_weight()),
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
        Ok(parameters.resolve(config))
    }
}

/// The provider that builds `preset` for a role that selects `policy_type`. Its policies draw
/// ties from `rng`.
fn provider(
    policy_type: &'static str,
    preset: Preset,
    rng: Option<Arc<Mutex<fastrand::Rng>>>,
) -> WorkerSelectionPolicyProvider {
    Arc::new(move |parameters| {
        let parameters: Parameters = parameters.deserialize()?;
        parameters.validate()?;
        if policy_type == LEGACY_LINEAR_POLICY_TYPE {
            static WARNED: Once = Once::new();
            WARNED.call_once(|| {
                tracing::warn!(
                    "`{LEGACY_LINEAR_POLICY_TYPE}` is deprecated; use `{LINEAR_POLICY_TYPE}` instead"
                );
            });
        }
        let rng = rng.clone();
        Ok(Arc::new(move |context| {
            policy_for_role(
                context.selection_config().clone(),
                context.worker_type(),
                parameters.resolve(context.selection_config()),
                preset,
                rng.clone(),
            )
        }))
    })
}

/// Add the linear policy, under its current and its deprecated name, if `registry` lacks it.
/// Every host links it through [`crate::with_defaults`], so a host without the policy catalog
/// can still select the cost function that was the default before two-tier.
pub(crate) fn register_missing(
    registry: &mut RouterPluginRegistry,
    rng: Option<Arc<Mutex<fastrand::Rng>>>,
) {
    for policy_type in [LINEAR_POLICY_TYPE, LEGACY_LINEAR_POLICY_TYPE] {
        match registry.register_worker_selection(
            policy_type,
            provider(policy_type, Preset::Linear, rng.clone()),
        ) {
            Ok(()) | Err(WorkerSelectionPolicyRegistryError::Duplicate { .. }) => {}
            Err(error) => unreachable!("{policy_type} is a valid policy type name: {error}"),
        }
    }
}

/// Register `kvcr`, and the linear policy when the host's defaults have not already added it.
pub(crate) fn register(
    registry: &mut RouterPluginRegistry,
    rng: Option<Arc<Mutex<fastrand::Rng>>>,
) -> Result<(), WorkerSelectionPolicyRegistryError> {
    register_missing(registry, rng.clone());
    registry.register_worker_selection(
        KVCR_POLICY_TYPE,
        provider(KVCR_POLICY_TYPE, Preset::Kvcr, rng),
    )
}
