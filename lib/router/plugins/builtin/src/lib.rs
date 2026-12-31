// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Router plugins Dynamo ships.
//!
//! Routing hosts always link the default through `default_registry`. The optional custom catalog
//! adds the named default, `kvcr`, two-tier, SITA, ThunderAgent and session-scheduler
//! providers through `register`. The default itself uses the same public candidate inputs and scorer/picker
//! dispatch as external policies. Sequence tracking, eligibility, and admission remain in
//! dynamo-kv-router.

mod default;
mod duru;
mod output_length;
pub mod router_modes;
mod sita;
mod sticky_min_load;
mod thunderagent;
mod two_tier_cost_fn;
pub use default::{
    KVCR_POLICY_TYPE, default_factory, default_policy, default_policy_with_rng, kvcr_policy,
    startup_policy_parameters,
};

/// Registry every host links: the required default plus the routing modes
/// ([`router_modes`]), without an optional policy catalog.
pub fn default_registry() -> RouterPluginRegistry {
    with_defaults(RouterPluginRegistry::default())
}

/// `registry` plus what [`default_registry`] holds: the required default and each routing mode it
/// doesn't already provide. A host applies this to the catalog it installs, so `--router-mode`
/// resolves however that catalog was built.
pub fn with_defaults(registry: RouterPluginRegistry) -> RouterPluginRegistry {
    let mut registry = registry.with_default_factory(default_factory());
    router_modes::register_missing(&mut registry);
    registry
}

// `default_registry` and `with_defaults` are the host half of this crate: they set the host's
// default policy, which only a host can do.
use dynamo_kv_router::plugins::host::RouterPluginRegistryHostExt;
use dynamo_kv_router::plugins::*;

/// Register the named providers Dynamo ships, without changing the host's default factory.
///
/// `default` is reserved by the registry for Dynamo's built-in worker selector, so no policy here
/// can shadow it. A later catalog that reuses one of these type names fails registration rather
/// than overriding it.
pub fn register(registry: &mut RouterPluginRegistry) -> Result<(), RouterPluginRegistryError> {
    default::register(registry)?;
    // The router's built-in hints run under kvcr by default, so they register with it.
    registry.register_builtin_hint_policies()?;
    sticky_min_load::register(registry)?;
    sita::register(registry)?;
    two_tier_cost_fn::register(registry)?;
    thunderagent::register(registry)?;
    duru::register(registry)?;
    output_length::register(registry)?;
    dynamo_session_scheduler::register(registry)?;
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

    /// The session scheduler resolves by name as a request classifier and as a decode picker.
    #[test]
    fn resolves_the_session_scheduler_policy_file() {
        let policy = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../session-scheduler/tests/data/unit-policy.yaml"
        ))
        .unwrap();
        let (config, resolved) = resolve(&format!(
            "{policy}\nworker_selection:\n  decode:\n    type: session-scheduler\n"
        ));
        assert!(resolved.unwrap().is_some());
        let mut registry = default_registry();
        register(&mut registry).unwrap();
        let plugins = registry.resolve_plugins(&config).unwrap();
        assert!(plugins.request_classifier().is_some());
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
