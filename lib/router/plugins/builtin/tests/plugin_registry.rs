// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use dynamo_kv_router::config::KvRouterConfig;
use dynamo_kv_router::plugins::host::{RouterPluginRegistryHostExt, RouterPlugins};
use dynamo_kv_router::plugins::request_classifier::*;
use dynamo_kv_router::plugins::worker_selection::*;

struct PassThrough;

impl RequestClassifier for PassThrough {
    fn classify(
        &mut self,
        request: ClassifyRequest,
        _workers: WorkerCandidates<'_>,
    ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
        Ok(request)
    }
}

fn config(yaml: &str) -> (tempfile::NamedTempFile, KvRouterConfig) {
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), yaml).unwrap();
    let config = KvRouterConfig {
        router_policy_config: Some(file.path().display().to_string()),
        ..Default::default()
    };
    (file, config)
}

#[test]
fn builtin_default_does_not_opt_into_custom_frontend_restrictions() {
    let mut registry = dynamo_router_policies::default_registry();
    dynamo_router_policies::register(&mut registry).unwrap();
    let (_file, explicit_default) = config("worker_selection:\n  aggregated: default\n");
    for config in [KvRouterConfig::default(), explicit_default] {
        assert!(registry.resolve(&config).unwrap().is_some());
        let plugins = registry.resolve_plugins(&config).unwrap();
        assert!(plugins.worker_selection().is_some());
        assert!(!plugins.has_custom_worker_selection());
        assert!(!plugins.has_custom_plugins());
    }
}

#[test]
fn builtin_registration_preserves_classifiers_and_resolves_mixed_pools() {
    for selection in ["default", "dynamo-default-cost-fn"] {
        let mut registry = dynamo_router_policies::default_registry();
        registry
            .register_request_classifier(
                "pass-through",
                Arc::new(|_| Ok(Arc::new(|_| Box::new(PassThrough)))),
            )
            .unwrap();
        // Registering named providers must preserve the fallback and classifier providers.
        dynamo_router_policies::register(&mut registry).unwrap();
        let (_file, config) = config(&format!(
            r#"
request_classifier:
  type: pass-through
worker_selection:
  prefill: {selection}
"#
        ));
        let plugins = registry.resolve_plugins(&config).unwrap();
        assert!(!plugins.is_empty());
        assert!(plugins.request_classifier().is_some());
        assert!(plugins.worker_selection().is_some());
        assert!(plugins.has_custom_plugins());
        assert_eq!(
            plugins.has_custom_worker_selection(),
            selection != "default"
        );
        // With only a classifier selected, the host still resolves the builtin policy.
        let factory = registry.resolve(&config).unwrap().unwrap();
        for role in [
            WorkerType::Aggregated,
            WorkerType::Prefill,
            WorkerType::Decode,
            WorkerType::Encode,
        ] {
            factory(WorkerSelectionPolicyContext::new(
                &SelectionConfig::from(&config),
                role,
                RoutingPartitionRef::new("model", "default"),
            ));
        }
    }
}

#[test]
fn programmatic_factory_is_an_explicit_custom_selection() {
    let plugins =
        RouterPlugins::default().with_worker_selection(dynamo_router_policies::default_factory());
    assert!(plugins.has_custom_worker_selection());
    assert!(plugins.has_custom_plugins());
}

#[test]
fn duru_registers_classifier_and_worker_selector_and_rejects_unknown_keys() {
    let mut registry = dynamo_router_policies::default_registry();
    dynamo_router_policies::register(&mut registry).unwrap();

    let (_file, valid) = config(
        r#"
request_classifier:
  type: duru
  parameters:
    alpha: 2.0
    prefill_budget: 256
    max_history_tokens_per_session: 4096
    thunderagent:
      buffer_per_program: 64
worker_selection:
  aggregated: duru
"#,
    );
    let plugins = registry.resolve_plugins(&valid).unwrap();
    assert!(plugins.request_classifier().is_some());
    assert!(plugins.worker_selection().is_some());
    assert!(plugins.has_custom_plugins());

    let (_bad_file, invalid) = config(
        r#"
request_classifier:
  type: duru
  parameters:
    not_a_real_key: true
"#,
    );
    assert!(registry.resolve_plugins(&invalid).is_err());
}

#[test]
fn duru_requires_a_single_class_per_profile() {
    let mut registry = dynamo_router_policies::default_registry();
    dynamo_router_policies::register(&mut registry).unwrap();
    let single = "policy_classes: [{name: standard, quantum: 1}]";
    let multiple = r#"
default_policy_class: standard
policy_classes:
  - {name: standard, quantum: 1}
  - {name: priority, quantum: 4}
"#;
    let model = r#"
models:
  example:
    default_policy_class: standard
    policy_classes:
      - {name: standard, quantum: 1}
      - {name: priority, quantum: 4}
"#;
    let resolve = |classifier: &str, profile: &str| {
        let (_file, config) = config(&format!(
            "request_classifier:\n  type: {classifier}\n{profile}\n"
        ));
        registry.resolve_plugins(&config)
    };

    resolve(
        "duru",
        &format!("{single}\nmodels:\n  example:\n    {single}"),
    )
    .unwrap();
    resolve("thunderagent", multiple).unwrap();
    for profile in [multiple, model] {
        let error = resolve("duru", profile)
            .err()
            .expect("two classes must fail");
        assert!(
            error.to_string().contains("one policy class per profile"),
            "{error}"
        );
    }
}

#[test]
fn duru_rejects_profiles_that_bypass_the_gate() {
    let mut registry = dynamo_router_policies::default_registry();
    dynamo_router_policies::register(&mut registry).unwrap();
    let resolve = |classifier: &str, profile: &str| {
        let (_file, config) = config(&format!(
            "request_classifier:\n  type: {classifier}\n{profile}\n"
        ));
        registry.resolve_plugins(&config)
    };

    for limit in [
        "request_queue_limit_per_worker",
        "raw_isl_token_queue_limit_per_worker",
        "cached_token_queue_limit_per_worker",
    ] {
        let profile =
            |value| format!("policy_classes: [{{name: standard, quantum: 1, {limit}: {value}}}]");
        let valid = profile(1);
        let zero = profile(0);
        resolve("duru", &valid).unwrap();
        resolve("thunderagent", &zero).unwrap();
        for invalid in [&zero, &format!("{valid}\nmodels:\n  example:\n    {zero}")] {
            let error = resolve("duru", invalid)
                .err()
                .expect("zero limits bypass the gate");
            assert!(
                error
                    .to_string()
                    .contains("positive per-worker queue limits"),
                "{limit}: {error}"
            );
        }
    }
}

#[test]
fn registering_named_policies_does_not_replace_the_hosts_default() {
    let fallback = dynamo_router_policies::default_factory();
    let mut registry = dynamo_kv_router::plugins::RouterPluginRegistry::default()
        .with_default_factory(fallback.clone());
    dynamo_router_policies::register(&mut registry).unwrap();
    let resolved = registry
        .resolve(&KvRouterConfig::default())
        .unwrap()
        .unwrap();
    assert!(Arc::ptr_eq(&fallback, &resolved));
}

#[test]
fn prefill_bucket_config_only_enables_the_prefill_picker() {
    let yaml =
        include_str!("../../../../../examples/router/custom-policy-example/prefill-buckets.yaml");
    let mut registry = dynamo_router_policies::default_registry();
    dynamo_router_policies::register(&mut registry).unwrap();
    let (_file, configured) = config(yaml);
    let factory = registry.resolve(&configured).unwrap().unwrap();
    let selection_config = SelectionConfig::from(&configured);
    let partition = RoutingPartitionRef::new("model", "default");
    for role in [
        WorkerType::Prefill,
        WorkerType::Decode,
        WorkerType::Aggregated,
    ] {
        let policy = factory(WorkerSelectionPolicyContext::new(
            &selection_config,
            role,
            partition,
        ));
        assert_eq!(
            policy
                .required_worker_inputs()
                .contains(WorkerInputs::PREFILL_RANKS),
            role == WorkerType::Prefill,
        );
    }

    let (_file, invalid) = config(&yaml.replace("0.25", "1.25"));
    assert!(registry.resolve(&invalid).is_err());

    let missing_threshold = yaml.replace("default_busy_threshold: 0.80", "# Threshold omitted");
    let (_file, invalid) = config(&missing_threshold);
    assert!(registry.resolve(&invalid).is_err());
    let (_file, disabled) = config(&missing_threshold.replace("enabled: true", "enabled: false"));
    assert!(registry.resolve(&disabled).is_ok());
    let (_file, invalid) = config(&yaml.replace("0.80", "-0.80"));
    assert!(registry.resolve(&invalid).is_err());
}
