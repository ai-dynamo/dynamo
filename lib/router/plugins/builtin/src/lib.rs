// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Router plugins Dynamo ships.
//!
//! Routing hosts always link the default, the routing modes, and the linear policy through
//! `default_registry`, so every host can select the cost function that was the default before
//! two-tier. The optional custom catalog adds `kvcr`, the named two-tier, SITA, and ThunderAgent
//! providers through `register`. The default itself uses the same public candidate inputs and scorer/picker
//! dispatch as external policies. Sequence tracking, eligibility, and admission remain in
//! dynamo-kv-router.

mod duru;
mod linear;
mod output_length;
pub mod router_modes;
mod sita;
mod sticky_min_load;
mod thunderagent;
mod two_tier_cost_fn;
pub use linear::{
    KVCR_POLICY_TYPE, kvcr_policy, linear_factory, linear_policy, linear_policy_with_rng,
};
pub use two_tier_cost_fn::{default_factory, default_factory_with_rng, startup_policy_parameters};

/// Registry every host links: the required default, the routing modes ([`router_modes`]), and
/// the linear policy (`dynamo-linear-cost-fn` and its deprecated alias), without an optional
/// policy catalog.
pub fn default_registry() -> RouterPluginRegistry {
    with_defaults(RouterPluginRegistry::default())
}

/// `registry` plus what [`default_registry`] holds: the required default, and each routing mode
/// and linear policy name it doesn't already provide. A host applies this to the catalog it
/// installs, so `--router-mode` and `dynamo-linear-cost-fn` resolve however that catalog was
/// built.
pub fn with_defaults(registry: RouterPluginRegistry) -> RouterPluginRegistry {
    let mut registry = registry.with_default_factory(default_factory());
    router_modes::register_missing(&mut registry);
    linear::register_missing(&mut registry, None);
    registry
}

/// A registry holding only the shipped cost-function policies, each breaking ties on `rng`: the
/// two-tier and linear cost functions and `kvcr`. A seeded replay resolves a role that names
/// one of them here instead of in the host's registry, whose policies draw from entropy, so
/// the role replays as reproducibly as the default does under [`default_factory_with_rng`].
/// Every other named policy still draws from entropy in a seeded replay,
/// `dynamo-sticky-min-load` included.
pub fn seeded_registry(
    rng: std::sync::Arc<parking_lot::Mutex<fastrand::Rng>>,
) -> Result<RouterPluginRegistry, RouterPluginRegistryError> {
    let mut registry = RouterPluginRegistry::default();
    linear::register(&mut registry, Some(rng.clone()))?;
    two_tier_cost_fn::register(&mut registry, Some(rng))?;
    Ok(registry)
}

// `default_registry` and `with_defaults` are the host half of this crate: they set the host's
// default policy, which only a host can do.
use dynamo_kv_router::plugins::host::RouterPluginRegistryHostExt;
use dynamo_kv_router::plugins::*;

/// Register the named providers Dynamo ships, without changing the host's default factory.
///
/// `default` is reserved by the registry for Dynamo's built-in worker selector, so no policy here
/// can shadow it. A later catalog that reuses one of these type names fails registration rather
/// than overriding it. The linear policy names are skipped when [`with_defaults`] already added
/// them.
pub fn register(registry: &mut RouterPluginRegistry) -> Result<(), RouterPluginRegistryError> {
    linear::register(registry, None)?;
    // The router's built-in hints run under kvcr by default, so they register with it.
    registry.register_builtin_hint_policies()?;
    sticky_min_load::register(registry)?;
    sita::register(registry)?;
    two_tier_cost_fn::register(registry, None)?;
    thunderagent::register(registry)?;
    duru::register(registry)?;
    output_length::register(registry)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use dynamo_kv_router::config::KvRouterConfig;
    use dynamo_kv_router::plugins::host::RouterPluginRegistryHostExt;
    use dynamo_kv_router::plugins::worker_selection::*;

    use super::*;

    /// Resolve router-policy YAML exactly as the Python bindings do at startup, so these cover the
    /// real configuration path rather than the registrars in isolation.
    fn resolve(
        yaml: &str,
    ) -> (
        KvRouterConfig,
        Result<Option<WorkerSelectionPolicyFactory>, WorkerSelectionPolicyRegistryError>,
    ) {
        let policy_file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(policy_file.path(), yaml).unwrap();
        let config = KvRouterConfig {
            router_policy_config: Some(policy_file.path().display().to_string()),
            ..Default::default()
        };

        let mut registry = default_registry();
        register(&mut registry).unwrap();
        let resolved = registry.resolve(&config);
        (config, resolved)
    }

    /// Catches a policy type name that drifts from its documentation, and proves the documented
    /// instance shape constructs for every stage it selects.
    #[test]
    fn resolves_documented_yaml() {
        let (config, resolved) = resolve(
            r#"
worker_selection:
  aggregated: dynamo-two-tier-cost-fn
  prefill: dynamo-two-tier-cost-fn
  decode: dynamo-two-tier-cost-fn
"#,
        );
        let factory = resolved
            .unwrap()
            .expect("a configured instance resolves to a factory");

        let partition = RoutingPartitionRef::new("model", "default");
        for worker_type in [
            WorkerType::Aggregated,
            WorkerType::Prefill,
            WorkerType::Decode,
        ] {
            factory(WorkerSelectionPolicyContext::new(
                &SelectionConfig::from(&config),
                worker_type,
                partition,
            ));
        }
    }

    /// A role that names the two-tier policy follows the router's thresholds for each key its
    /// `parameters` omit, so the threshold flags and environment variables apply to it.
    #[test]
    fn named_two_tier_role_follows_the_routers_thresholds_for_omitted_keys() {
        use dynamo_worker_selection::host::TwoTierThresholdsHostExt;

        let (mut config, resolved) = resolve(
            r#"
worker_selection:
  aggregated:
    type: dynamo-two-tier-cost-fn
    parameters:
      balance_abs_threshold: 8
"#,
        );
        config.two_tier = config
            .two_tier
            .with_cache_threshold(0.3)
            .with_balance_abs_threshold(64.0);
        let factory = resolved
            .unwrap()
            .expect("a configured instance resolves to a factory");

        let policy = factory(WorkerSelectionPolicyContext::new(
            &SelectionConfig::from(&config),
            WorkerType::Aggregated,
            RoutingPartitionRef::new("model", "default"),
        ));
        let runtime = policy.runtime_config().unwrap();
        let parameters = runtime.parameters();
        assert_eq!(parameters["cache_threshold"], 0.3);
        assert_eq!(parameters["balance_abs_threshold"], 8.0);
        assert_eq!(parameters["balance_rel_threshold"], 1.1);
    }

    #[test]
    fn resolves_sticky_min_load_yaml() {
        let (config, resolved) = resolve(
            r#"
worker_selection:
  aggregated:
    type: dynamo-sticky-min-load
    parameters:
      max_idle_secs: 600
  prefill:
    type: dynamo-sticky-min-load
    parameters:
      max_idle_secs: 600
  decode:
    type: dynamo-sticky-min-load
    parameters:
      max_idle_secs: 600
"#,
        );
        let factory = resolved
            .unwrap()
            .expect("a configured instance resolves to a factory");
        let partition = RoutingPartitionRef::new("model", "default");
        for worker_type in [
            WorkerType::Aggregated,
            WorkerType::Prefill,
            WorkerType::Decode,
        ] {
            factory(WorkerSelectionPolicyContext::new(
                &SelectionConfig::from(&config),
                worker_type,
                partition,
            ));
        }
    }

    /// The documented SITA instance resolves, parameters included, for every role.
    #[test]
    fn resolves_sita_yaml() {
        let (config, resolved) = resolve(
            r#"
worker_selection:
  aggregated:
    type: dynamo-sita
    parameters:
      boundary_1: 1024
      boundary_2: 8192
      small_band_share: 0.5
      spill_threshold: 0.85
      score_load_gamma: 1.2
      overlap_score_credit: 1.0
  prefill: dynamo-sita
  decode: dynamo-sita
"#,
        );
        let factory = resolved
            .unwrap()
            .expect("a configured instance resolves to a factory");
        let partition = RoutingPartitionRef::new("model", "default");
        for worker_type in [
            WorkerType::Aggregated,
            WorkerType::Prefill,
            WorkerType::Decode,
        ] {
            factory(WorkerSelectionPolicyContext::new(
                &SelectionConfig::from(&config),
                worker_type,
                partition,
            ));
        }
    }

    /// `kvcr` resolves by type name and takes the default's parameters.
    #[test]
    fn resolves_kvcr_by_type_name() {
        let (config, resolved) = resolve(
            r#"
worker_selection:
  prefill:
    type: kvcr
    parameters:
      shared_cache_multiplier: 0.5
"#,
        );
        let factory = resolved
            .unwrap()
            .expect("a configured instance resolves to a factory");
        factory(WorkerSelectionPolicyContext::new(
            &SelectionConfig::from(&config),
            WorkerType::Prefill,
            RoutingPartitionRef::new("model", "default"),
        ));
    }

    /// `kv_fetch` is on by default only under `kvcr`: a `kvcr` role runs it without listing it, a
    /// role under another policy runs it only when it lists it, and other policies run no hints by
    /// default.
    #[test]
    fn kv_fetch_is_on_by_default_only_under_kvcr() {
        let policy_file = tempfile::NamedTempFile::new().unwrap();
        let config = |yaml: &str| {
            std::fs::write(policy_file.path(), yaml).unwrap();
            KvRouterConfig {
                router_policy_config: Some(policy_file.path().display().to_string()),
                ..Default::default()
            }
        };
        let mut registry = default_registry();
        register(&mut registry).unwrap();
        let resolved = registry
            .resolve_hint_policies(&config(
                r#"
worker_selection:
  prefill:
    type: kvcr
    hints:
      - type: kv_fetch
        parameters: {min_additional_blocks: 2}
  decode: kvcr
  aggregated: dynamo-default-cost-fn
"#,
            ))
            .unwrap();
        assert_eq!(resolved.names(WorkerType::Prefill), ["kv_fetch"]);
        assert!(!resolved.uses_defaults(WorkerType::Prefill));
        assert_eq!(resolved.names(WorkerType::Decode), ["kv_fetch"]);
        assert!(resolved.uses_defaults(WorkerType::Decode));
        assert!(resolved.names(WorkerType::Aggregated).is_empty());
        assert!(resolved.names(WorkerType::Encode).is_empty());

        // Any other policy runs it only when its role lists it.
        let listed = registry
            .resolve_hint_policies(&config(
                "worker_selection:\n  prefill:\n    type: dynamo-default-cost-fn\n    hints:\n      - type: kv_fetch\n",
            ))
            .unwrap();
        assert_eq!(listed.names(WorkerType::Prefill), ["kv_fetch"]);
        assert!(!listed.uses_defaults(WorkerType::Prefill));

        for parameters in ["{min_additional_blocks: 0}", "{min_blocks: 2}"] {
            let yaml = format!(
                "worker_selection:\n  prefill:\n    type: kvcr\n    hints:\n      - type: kv_fetch\n        parameters: {parameters}\n"
            );
            assert!(
                registry.resolve_hint_policies(&config(&yaml)).is_err(),
                "{parameters}"
            );
        }
    }

    /// An unknown parameter key is a mistake, most often a misremembered threshold name. It must
    /// fail startup rather than silently leaving the default in place.
    #[test]
    fn rejects_an_unknown_parameter_key() {
        let (_config, resolved) = resolve(
            r#"
worker_selection:
  aggregated:
    type: dynamo-two-tier-cost-fn
    parameters:
      cache_affinity_threshold: 0.8
"#,
        );

        let Err(error) = resolved else {
            panic!("an unknown parameter must fail resolution");
        };
        assert!(
            matches!(&error, WorkerSelectionPolicyRegistryError::Provider { policy_type, .. }
                if policy_type == two_tier_cost_fn::POLICY_TYPE),
            "unexpected error: {error}"
        );
        assert!(
            error.to_string().contains("cache_affinity_threshold"),
            "the error should name the offending key: {error}"
        );
    }

    /// The routing modes take no parameters, so a `parameters` block under one is a mistake.
    #[test]
    fn routing_modes_reject_parameters() {
        for policy_type in [
            router_modes::RANDOM,
            router_modes::ROUND_ROBIN,
            router_modes::LEAST_LOADED,
            router_modes::DEVICE_AWARE_WEIGHTED,
        ] {
            let (_config, resolved) = resolve(&format!(
                r#"
worker_selection:
  aggregated:
    type: {policy_type}
    parameters:
      temperature: 0.5
"#
            ));
            let Err(error) = resolved else {
                panic!("{policy_type} must reject parameters");
            };
            assert!(
                matches!(&error, WorkerSelectionPolicyRegistryError::Provider { policy_type: rejected, .. }
                    if rejected == policy_type),
                "unexpected error: {error}"
            );
        }
    }
}
