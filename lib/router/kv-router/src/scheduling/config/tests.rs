// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::tracking_hash::tracking_hash_context;
#[test]
fn router_settings_override_legacy_values_once_and_preserve_process_fields() {
    let policy_file = tempfile::NamedTempFile::new().unwrap();
    let yaml = include_str!("../../../tests/data/router-settings.yaml");
    std::fs::write(policy_file.path(), yaml).unwrap();
    let mut config = KvRouterConfig {
        router_policy_config: Some(policy_file.path().display().to_string()),
        router_predicted_ttl_secs: Some(5.0),
        router_prefill_policy: Some("default".into()),
        policy_model_name: Some("model".into()),
        ..Default::default()
    };
    config.apply_policy_config().unwrap();
    config.validate().unwrap();
    assert_eq!(config.router_event_threads, 2);
    assert_eq!(config.router_ttl_secs, 42.0);
    assert_eq!(config.host_cache_hit_weight, 0.6);
    assert_eq!(config.router_predicted_ttl_secs, None);
    assert!(!config.router_assume_kv_reuse);
    assert!(config.router_track_output_blocks);
    assert_eq!(config.router_prefill_policy.as_deref(), Some("default"));
    assert_eq!(config.policy_model_name.as_deref(), Some("model"));
    assert!(
        !config
            .loaded_policy_config()
            .unwrap()
            .unwrap()
            .has_routing_profiles()
    );
    std::fs::remove_file(policy_file.path()).unwrap();
    config.apply_policy_config().unwrap();
    assert_eq!(config.router_event_threads, 2);
}

#[test]
fn router_settings_apply_to_native_env_startup() {
    let policy_file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(policy_file.path(), "router:\n  use_kv_events: false\n  router_approximate_cache_policy: lru\n  router_event_threads: 2\n").unwrap();
    let config = kv_router_config_from_lookup(|key| match key {
        "DYN_ROUTER_POLICY_CONFIG" => Some(policy_file.path().display().to_string()),
        "DYN_ROUTER_EVENT_THREADS" => Some("8".into()),
        _ => None,
    })
    .unwrap();
    config.validate().unwrap();
    assert!(!config.use_kv_events);
    assert_eq!(
        config.router_approximate_cache_policy,
        ApproximateCachePolicyKind::Lru
    );
    assert_eq!(config.router_event_threads, 2);
}

#[test]
fn router_settings_reject_policy_parameters_and_invalid_types() {
    for setting in [
        "overlap_score_credit: 1",
        "router_policy_config: nested.yaml",
        "use_kv_events: \"false\"",
        "router_event_threads: false",
        "router_event_threads: null",
        "router_approximate_cache_policy: unknown",
    ] {
        let yaml = format!("router:\n  {setting}\n");
        assert!(
            super::super::policy_config::RouterPolicyConfig::from_yaml(&yaml).is_err(),
            "{setting}"
        );
    }
}

#[test]
fn router_settings_still_validate_tracking_dependencies() {
    let policy_file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(
        policy_file.path(),
        "router:\n  router_track_active_blocks: false\n  router_track_output_blocks: true\n",
    )
    .unwrap();
    let mut config = KvRouterConfig {
        router_policy_config: Some(policy_file.path().display().to_string()),
        ..Default::default()
    };
    config.apply_policy_config().unwrap();
    assert!(config.validate().is_err());
}

use super::*;
use dynamo_kv_hashing::multimodal::{BlockExtraInfo, BlockMmObjectInfo};
use dynamo_kv_hashing::routing::compute_seq_hash_for_block;
use dynamo_router_protocol::identity::RoutingPartitionRef;
use std::collections::HashMap;

fn named(name: &str) -> WorkerSelectionPolicySelection {
    WorkerSelectionPolicySelection::Named(name.to_owned())
}

fn test_tracking_scope(block_size: u32) -> TrackingHashScope<'static> {
    TrackingHashScope {
        partition: RoutingPartitionRef::new("model", "default"),
        block_size,
    }
}

fn config_from_values(values: &[(&str, &str)]) -> KvRouterConfig {
    try_config_from_values(values).unwrap()
}

fn try_config_from_values(values: &[(&str, &str)]) -> Result<KvRouterConfig, String> {
    let values: HashMap<&str, &str> = values.iter().copied().collect();
    kv_router_config_from_lookup(|key| values.get(key).map(|value| (*value).to_string()))
}

#[test]
fn prefill_load_model_writes_ais_and_reads_both_spellings() {
    // The v1.7 and v1.8 reader: it writes "aic" and reads both spellings.
    #[derive(Debug, PartialEq, Deserialize)]
    #[serde(rename_all = "lowercase")]
    enum LegacyPrefillLoadModel {
        None,
        #[serde(rename = "aic", alias = "ais")]
        Ais,
    }

    for spelling in ["aic", "ais"] {
        let model: RouterPrefillLoadModel =
            serde_json::from_value(serde_json::json!(spelling)).unwrap();
        assert_eq!(model, RouterPrefillLoadModel::Ais);
        assert_eq!(model.to_string(), "ais");
        let wire = serde_json::to_string(&model).unwrap();
        assert_eq!(wire, r#""ais""#);
        assert_eq!(
            serde_json::from_str::<LegacyPrefillLoadModel>(&wire).unwrap(),
            LegacyPrefillLoadModel::Ais
        );

        let config = config_from_values(&[("DYN_ROUTER_PREFILL_LOAD_MODEL", spelling)]);
        assert_eq!(
            config.router_prefill_load_model,
            RouterPrefillLoadModel::Ais
        );
    }
    assert_eq!(
        serde_json::from_str::<RouterPrefillLoadModel>(r#""none""#).unwrap(),
        RouterPrefillLoadModel::None
    );
    assert_eq!(
        serde_json::from_str::<LegacyPrefillLoadModel>(
            &serde_json::to_string(&RouterPrefillLoadModel::None).unwrap()
        )
        .unwrap(),
        LegacyPrefillLoadModel::None
    );
    assert!(serde_json::from_str::<RouterPrefillLoadModel>(r#""unknown""#).is_err());
}

#[test]
fn router_wide_queue_policy_keeps_its_fcfs_default_and_accepts_edf() {
    // Policy-class YAML defaults to EDF; the router-wide policy, which configures only the
    // synthetic class, keeps its FCFS default and its wire value.
    assert_eq!(RouterQueuePolicy::default(), RouterQueuePolicy::Fcfs);
    let default_wire = serde_json::to_value(KvRouterConfig::default()).unwrap();
    assert_eq!(default_wire["router_queue_policy"], "fcfs");
    for (spelling, policy) in [
        ("edf", RouterQueuePolicy::Edf),
        ("fcfs", RouterQueuePolicy::Fcfs),
        ("lcfs", RouterQueuePolicy::Lcfs),
        ("wspt", RouterQueuePolicy::Wspt),
    ] {
        assert_eq!(spelling.parse::<RouterQueuePolicy>().unwrap(), policy);
        assert_eq!(policy.to_string(), spelling);
        let wire = serde_json::to_value(KvRouterConfig {
            router_queue_policy: policy,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(wire["router_queue_policy"], spelling);
        assert_eq!(
            serde_json::from_value::<KvRouterConfig>(wire)
                .unwrap()
                .router_queue_policy,
            policy
        );
    }

    // An explicit router-wide EDF selects it for the synthetic class.
    let config = config_from_values(&[("DYN_ROUTER_QUEUE_POLICY", "edf")]);
    assert_eq!(config.router_queue_policy, RouterQueuePolicy::Edf);
    assert_eq!(
        config
            .policy_profile(None)
            .unwrap()
            .default_class()
            .queue_policy,
        RouterQueuePolicy::Edf
    );
}

#[test]
fn dynamo_env_config_parses_canonical_settings() {
    let config = config_from_values(&[
        ("DYN_ROUTER_KV_OVERLAP_SCORE_CREDIT", "0.25"),
        ("DYN_ROUTER_KV_OVERLAP_SCORE_CREDIT_DECAY", "0.75"),
        ("DYN_ROUTER_PREFILL_LOAD_SCALE", "2.5"),
        ("DYN_ROUTER_DECODE_ACTIVE_REQUEST_WEIGHT", "32"),
        ("DYN_ROUTER_TEMPERATURE", "0.7"),
        ("DYN_ROUTER_USE_KV_EVENTS", "false"),
        ("DYN_ROUTER_REPLICA_SYNC", "yes"),
        ("DYN_ROUTER_TRACK_ACTIVE_BLOCKS", "0"),
        ("DYN_ROUTER_TRACK_OUTPUT_BLOCKS", "on"),
        ("DYN_ROUTER_ASSUME_KV_REUSE", "false"),
        ("DYN_ROUTER_TRACK_PREFILL_TOKENS", "false"),
        ("DYN_ROUTER_TRACKING_HASH", "keyed-xxh3-v1"),
        (
            "DYN_ROUTER_TRACKING_KEY_FILE",
            "/run/secrets/dynamo/tracking-key",
        ),
        ("DYN_ROUTER_TRACKING_KEY_ID", "2026-01"),
        ("DYN_ROUTER_QUEUE_THRESHOLD", "4.5"),
        ("DYN_ROUTER_TTL_SECS", "300"),
        ("DYN_ROUTER_EVENT_THREADS", "8"),
        ("DYN_ROUTER_QUEUE_POLICY", "wspt"),
        ("DYN_USE_REMOTE_INDEXER", "true"),
        ("DYN_SHARED_CACHE_MULTIPLIER", "0.5"),
        ("DYN_SHARED_CACHE_TYPE", "hicache"),
        ("DYN_ROUTER_HOST_CACHE_HIT_WEIGHT", "0.6"),
        ("DYN_ROUTER_DISK_CACHE_HIT_WEIGHT", "0.3"),
        ("DYN_ROUTER_PREFILL_LOAD_MODEL", "ais"),
        (DYN_ROUTER_PREFILL_POLICY, "prefill-cli"),
        (DYN_ROUTER_DECODE_POLICY, "decode-cli"),
        (DYN_ROUTER_APPROXIMATE_CACHE_POLICY, "lru"),
    ]);

    assert_eq!(config.overlap_score_credit, 0.25);
    assert_eq!(config.overlap_score_credit_decay, 0.75);
    assert_eq!(config.prefill_load_scale, 2.5);
    assert_eq!(config.router_prefill_policy.as_deref(), Some("prefill-cli"));
    assert_eq!(config.router_decode_policy.as_deref(), Some("decode-cli"));
    assert_eq!(config.decode_active_request_weight, 32.0);
    assert_eq!(config.router_temperature, 0.7);
    assert!(!config.use_kv_events);
    assert!(config.router_replica_sync);
    assert!(!config.router_track_active_blocks);
    assert!(config.router_track_output_blocks);
    assert!(!config.router_assume_kv_reuse);
    assert!(!config.router_track_prefill_tokens);
    assert_eq!(
        config.router_tracking_hash,
        TrackingHashAlgorithm::KeyedXxh3V1
    );
    assert_eq!(
        config.router_tracking_key_file,
        Some(PathBuf::from("/run/secrets/dynamo/tracking-key"))
    );
    assert_eq!(config.router_tracking_key_id.as_deref(), Some("2026-01"));
    assert_eq!(config.router_queue_threshold, Some(4.5));
    assert_eq!(config.router_ttl_secs, 300.0);
    assert_eq!(config.router_event_threads, 8);
    assert_eq!(config.router_queue_policy, RouterQueuePolicy::Wspt);
    assert!(config.use_remote_indexer);
    assert_eq!(config.shared_cache_multiplier, Some(0.5));
    assert_eq!(config.shared_cache_type, SharedCacheType::Hicache);
    assert_eq!(config.host_cache_hit_weight, 0.6);
    assert_eq!(config.disk_cache_hit_weight, 0.3);
    assert_eq!(
        config.router_prefill_load_model,
        RouterPrefillLoadModel::Ais
    );
    assert_eq!(
        config.router_approximate_cache_policy,
        ApproximateCachePolicyKind::Lru
    );

    let predicted = config_from_values(&[("DYN_ROUTER_PREDICTED_TTL_SECS", "60")]);
    assert_eq!(predicted.router_predicted_ttl_secs, Some(60.0));
    assert!(predicted.validate().is_ok());
}

#[test]
fn env_lookup_applies_conditional_disagg_value_overrides() {
    // The Rust ext-proc path (`EppState::from_discovery` ->
    // `try_kv_router_config_from_dynamo_env`) has no other way to set these;
    // `DYN_ROUTER_CONDITIONAL_DISAGG_CONFIG` is parsed only by the Python CLI.
    let defaults = config_from_values(&[("DYN_ROUTER_CONDITIONAL_DISAGG", "true")]);
    assert!(defaults.conditional_disagg_enabled);
    assert_eq!(
        defaults.conditional_disagg_policy,
        ConditionalDisaggPolicyKind::IslBounding
    );
    assert_eq!(defaults.conditional_disagg_eff_isl_threshold, 2048);
    assert_eq!(defaults.conditional_disagg_eff_isl_ratio_threshold, 0.7);
    assert_eq!(defaults.conditional_disagg_prefill_busy_threshold, None);
    assert_eq!(defaults.conditional_disagg_decode_busy_threshold, None);

    let config = config_from_values(&[
        ("DYN_ROUTER_CONDITIONAL_DISAGG", "true"),
        ("DYN_ROUTER_CONDITIONAL_DISAGG_POLICY", "prefill_load"),
        ("DYN_ROUTER_CONDITIONAL_DISAGG_EFF_ISL_THRESHOLD", "8192"),
        (
            "DYN_ROUTER_CONDITIONAL_DISAGG_EFF_ISL_RATIO_THRESHOLD",
            "0.25",
        ),
        (
            "DYN_ROUTER_CONDITIONAL_DISAGG_PREFILL_BUSY_THRESHOLD",
            "0.9",
        ),
        ("DYN_ROUTER_CONDITIONAL_DISAGG_DECODE_BUSY_THRESHOLD", "0.1"),
    ]);
    assert!(config.conditional_disagg_enabled);
    assert_eq!(
        config.conditional_disagg_policy,
        ConditionalDisaggPolicyKind::PrefillLoad
    );
    assert_eq!(config.conditional_disagg_eff_isl_threshold, 8192);
    assert_eq!(config.conditional_disagg_eff_isl_ratio_threshold, 0.25);
    assert_eq!(config.conditional_disagg_prefill_busy_threshold, Some(0.9));
    assert_eq!(config.conditional_disagg_decode_busy_threshold, Some(0.1));
    assert!(config.validate().is_ok());
}

#[test]
fn dynamo_env_config_preserves_deprecated_alias_precedence() {
    let config = config_from_values(&[
        ("DYN_ROUTER_KV_OVERLAP_SCORE_CREDIT", "0.25"),
        ("DYN_ROUTER_PREFILL_LOAD_SCALE", "2"),
        ("DYN_ROUTER_KV_OVERLAP_SCORE_WEIGHT", "3"),
        ("DYN_OVERLAP_SCORE_WEIGHT", "4"),
    ]);

    assert_eq!(config.overlap_score_credit, 0.25);
    assert_eq!(config.prefill_load_scale, 3.0);

    let disabled = config_from_values(&[
        ("DYN_ROUTER_KV_OVERLAP_SCORE_CREDIT", "0.75"),
        ("DYN_ROUTER_KV_OVERLAP_SCORE_WEIGHT", "0"),
    ]);
    assert_eq!(disabled.overlap_score_credit, 0.0);
    assert_eq!(disabled.prefill_load_scale, 0.0);
}

#[test]
fn dynamo_env_config_prefers_canonical_use_kv_events_name() {
    let canonical_false = config_from_values(&[("DYN_ROUTER_USE_KV_EVENTS", "false")]);
    assert!(!canonical_false.use_kv_events);

    let legacy_false = config_from_values(&[("DYN_USE_KV_EVENTS", "false")]);
    assert!(!legacy_false.use_kv_events);

    // Canonical name wins when both are set.
    let canonical_wins = config_from_values(&[
        ("DYN_ROUTER_USE_KV_EVENTS", "false"),
        ("DYN_USE_KV_EVENTS", "true"),
    ]);
    assert!(!canonical_wins.use_kv_events);
}

#[test]
fn dynamo_env_config_ignores_unparseable_values_and_validates_ranges() {
    let unparseable = config_from_values(&[
        ("DYN_ROUTER_TEMPERATURE", "warm"),
        ("DYN_ROUTER_TRACK_ACTIVE_BLOCKS", "sometimes"),
    ]);
    let default = KvRouterConfig::default();
    assert_eq!(unparseable.router_temperature, default.router_temperature);
    assert_eq!(
        unparseable.router_track_active_blocks,
        default.router_track_active_blocks
    );

    let amplified = config_from_values(&[("DYN_ROUTER_KV_OVERLAP_SCORE_CREDIT", "1.5")]);
    assert!(amplified.validate().is_ok());

    for value in ["-0.5", "NaN", "inf"] {
        for key in [
            "DYN_ROUTER_KV_OVERLAP_SCORE_CREDIT",
            "DYN_ROUTER_KV_OVERLAP_SCORE_CREDIT_DECAY",
            "DYN_ROUTER_PREFILL_LOAD_SCALE",
            "DYN_ROUTER_DECODE_ACTIVE_REQUEST_WEIGHT",
            "DYN_ROUTER_TEMPERATURE",
        ] {
            let invalid = config_from_values(&[(key, value)]);
            assert!(invalid.validate().is_err(), "{key}={value}");
        }
    }

    let error = try_config_from_values(&[("DYN_ROUTER_TRACKING_HASH", "mystery")]).unwrap_err();
    assert!(error.contains("public-xxh3-v1 or keyed-xxh3-v1"));

    let error =
        try_config_from_values(&[(DYN_ROUTER_APPROXIMATE_CACHE_POLICY, "clock")]).unwrap_err();
    assert!(error.contains("expected 'ttl' or 'lru'"));

    let error = try_config_from_values(&[("DYN_ROUTER_QUEUE_POLICY", "random")]).unwrap_err();
    assert!(error.contains("expected 'edf', 'fcfs', 'lcfs', or 'wspt'"));

    let error = try_config_from_values(&[("DYN_SHARED_CACHE_TYPE", "rdma")]).unwrap_err();
    assert!(error.contains("expected 'none' or 'hicache'"));

    let error = try_config_from_values(&[("DYN_ROUTER_PREFILL_LOAD_MODEL", "fast")]).unwrap_err();
    assert!(error.contains("expected 'none' or 'ais'"));

    assert!(serde_json::to_string(&config_from_values(&[])).is_ok());
}

#[test]
fn dynamo_env_config_validates_ttl_durations() {
    for (variable, field) in [
        ("DYN_ROUTER_TTL_SECS", "router_ttl_secs"),
        ("DYN_ROUTER_PREDICTED_TTL_SECS", "router_predicted_ttl_secs"),
    ] {
        for value in ["-1", "NaN", "inf", "1e100"] {
            let config = config_from_values(&[(variable, value)]);
            let error = config.validate().unwrap_err();
            assert!(error.contains(field), "{variable}={value}: {error}");
        }
        for value in ["0", "0.125", "120"] {
            let config = config_from_values(&[(variable, value)]);
            assert!(config.validate().is_ok(), "{variable}={value}");
        }
    }
}

#[test]
fn serde_rejects_unrepresentable_ttl_durations() {
    for field in ["router_ttl_secs", "router_predicted_ttl_secs"] {
        let mut value = serde_json::to_value(KvRouterConfig::default()).unwrap();
        value[field] = serde_json::json!(1e100);
        let error = serde_json::from_value::<KvRouterConfig>(value).unwrap_err();
        assert!(error.to_string().contains(field), "{field}: {error}");
    }
}

#[test]
fn compute_seq_hashes_for_tracking_uses_mm_hashes() {
    let cfg = KvRouterConfig::default();
    let context = tracking_hash_context(&cfg).unwrap();
    let tokens = vec![1, 2, 3, 4];
    let mm_infos = vec![
        Some(BlockExtraInfo {
            mm_objects: vec![BlockMmObjectInfo {
                mm_hash: 42,
                offsets: vec![],
            }],
        }),
        None,
    ];

    let without_mm = cfg
        .compute_seq_hashes_for_tracking_with_context(
            &context,
            test_tracking_scope(2),
            &tokens,
            None,
            BlockHashOptions::default(),
            None,
        )
        .unwrap();
    let with_mm = cfg
        .compute_seq_hashes_for_tracking_with_context(
            &context,
            test_tracking_scope(2),
            &tokens,
            None,
            BlockHashOptions {
                block_mm_infos: Some(&mm_infos),
                ..Default::default()
            },
            None,
        )
        .unwrap();

    assert_ne!(without_mm, with_mm);
}

#[test]
fn compute_seq_hashes_for_tracking_uses_precomputed_block_hashes() {
    let config = KvRouterConfig::default();
    let context = tracking_hash_context(&config).unwrap();
    let tokens: Vec<u32> = (0..8).collect();
    let precomputed = vec![LocalBlockHash(11), LocalBlockHash(29)];

    let seq_hashes = config.compute_seq_hashes_for_tracking_with_context(
        &context,
        test_tracking_scope(4),
        &tokens,
        None,
        BlockHashOptions::default(),
        Some(&precomputed),
    );

    assert_eq!(seq_hashes, Some(compute_seq_hash_for_block(&precomputed)));
}

#[test]
fn random_seq_hashes_for_tracking_uses_block_count_and_tracking_policy() {
    let config = KvRouterConfig::default();
    assert_eq!(config.random_seq_hashes_for_tracking(3).unwrap().len(), 3);

    let disabled = KvRouterConfig {
        router_track_active_blocks: false,
        ..Default::default()
    };
    assert_eq!(disabled.random_seq_hashes_for_tracking(3), None);
}

#[test]
fn test_kv_router_config_rejects_out_of_range_shared_cache_multiplier() {
    let too_small = KvRouterConfig {
        shared_cache_multiplier: Some(-0.1),
        ..Default::default()
    };
    let too_large = KvRouterConfig {
        shared_cache_multiplier: Some(1.1),
        ..Default::default()
    };

    assert!(too_small.validate().is_err());
    assert!(too_large.validate().is_err());
}

#[test]
fn dynamo_env_config_preserves_only_explicit_shared_cache_multipliers() {
    for cache_type in ["none", "hicache"] {
        let config = config_from_values(&[("DYN_SHARED_CACHE_TYPE", cache_type)]);
        assert_eq!(config.shared_cache_multiplier, None);
        for (value, expected) in [("0", 0.0), ("0.3", 0.3)] {
            let config = config_from_values(&[
                ("DYN_SHARED_CACHE_TYPE", cache_type),
                ("DYN_SHARED_CACHE_MULTIPLIER", value),
            ]);
            assert_eq!(config.shared_cache_multiplier, Some(expected));
        }
    }
}

#[test]
fn yaml_shared_cache_keeps_the_default_in_the_policy() {
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), "router:\n  shared_cache_type: hicache\n").unwrap();
    let path = file.path().to_str().unwrap();
    for (value, expected) in [
        (None, None),
        (Some("0"), Some(0.0)),
        (Some("0.3"), Some(0.3)),
    ] {
        let mut values = vec![("DYN_ROUTER_POLICY_CONFIG", path)];
        if let Some(value) = value {
            values.push(("DYN_SHARED_CACHE_MULTIPLIER", value));
        }
        let config = config_from_values(&values);
        assert_eq!(config.shared_cache_type, SharedCacheType::Hicache);
        assert_eq!(config.shared_cache_multiplier, expected);
    }
}

#[test]
fn shared_cache_multiplier_round_trips_absence_and_legacy_numbers() {
    for multiplier in [None, Some(0.0), Some(0.3)] {
        let config = KvRouterConfig {
            shared_cache_multiplier: multiplier,
            ..Default::default()
        };
        let json = serde_json::to_value(&config).unwrap();
        assert_eq!(
            json.get("shared_cache_multiplier"),
            multiplier.map(serde_json::Value::from).as_ref()
        );
        let decoded: KvRouterConfig = serde_json::from_value(json).unwrap();
        assert_eq!(decoded.shared_cache_multiplier, multiplier);
    }
}

#[test]
fn test_kv_router_config_rejects_local_approx_with_predicted_ttl() {
    let config = KvRouterConfig {
        use_kv_events: false,
        router_predicted_ttl_secs: Some(5.0),
        ..Default::default()
    };

    assert!(config.validate().is_err());
}

#[test]
fn test_kv_router_config_allows_remote_events_with_predicted_ttl() {
    let config = KvRouterConfig {
        use_kv_events: true,
        use_remote_indexer: true,
        router_predicted_ttl_secs: Some(5.0),
        ..Default::default()
    };

    assert!(config.validate().is_ok());
}

#[test]
fn test_kv_router_config_allows_served_events_with_predicted_ttl() {
    let config = KvRouterConfig {
        use_kv_events: true,
        serve_indexer: true,
        router_predicted_ttl_secs: Some(5.0),
        ..Default::default()
    };

    assert!(config.validate().is_ok());
}

#[test]
fn test_kv_router_config_deserializes_policy_path() {
    let policy_file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(
        policy_file.path(),
        "policy_classes:\n  - name: default\n    quantum: 1\n",
    )
    .unwrap();
    let encoded = serde_json::json!({
        "router_policy_config": policy_file.path(),
    })
    .to_string();
    let config: KvRouterConfig = serde_json::from_str(&encoded).unwrap();

    assert_eq!(
        config.router_policy_config.as_deref(),
        Some(policy_file.path().to_str().unwrap())
    );
}

#[test]
fn selected_worker_selection_policy_instance_uses_override_or_yaml_aggregated() {
    let policy_file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(
        policy_file.path(),
        r#"
worker_selection:
  aggregated: custom
"#,
    )
    .unwrap();
    let config = KvRouterConfig {
        router_policy_config: Some(policy_file.path().display().to_string()),
        ..Default::default()
    };

    assert_eq!(
        config
            .selected_worker_selection_policy_instances_from(Ok(None))
            .unwrap(),
        WorkerSelectionPolicySelections {
            aggregated: Some(named("custom")),
            prefill: None,
            decode: None,
            encode: None,
        }
    );

    assert_eq!(
        config
            .selected_worker_selection_policy_instance_from(Ok(None))
            .unwrap(),
        Some("custom".to_string())
    );
    assert_eq!(
        config
            .selected_worker_selection_policy_instance_from(Ok(Some("default".to_string())))
            .unwrap(),
        None
    );
    assert_eq!(
        config
            .selected_worker_selection_policy_instance_from(Ok(Some("".to_string())))
            .unwrap(),
        Some("custom".to_string())
    );
    assert_eq!(
        config
            .selected_worker_selection_policy_instance_from(Ok(Some("override".to_string())))
            .unwrap(),
        Some("override".to_string())
    );
    assert_eq!(
        config
            .selected_worker_selection_policy_instance_from(Ok(Some(" override ".to_string())))
            .unwrap(),
        Some("override".to_string())
    );
}

#[test]
fn selected_worker_selection_policy_instances_apply_stage_precedence() {
    let policy_file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(
        policy_file.path(),
        r#"
worker_selection:
  aggregated: yaml-aggregated
  prefill: yaml-prefill
  decode: yaml-decode
  encode: yaml-encode
"#,
    )
    .unwrap();
    let mut config = KvRouterConfig {
        router_policy_config: Some(policy_file.path().display().to_string()),
        ..Default::default()
    };

    assert_eq!(
        config
            .selected_worker_selection_policy_instances_from(Ok(None))
            .unwrap(),
        WorkerSelectionPolicySelections {
            aggregated: Some(named("yaml-aggregated")),
            prefill: Some(named("yaml-prefill")),
            decode: Some(named("yaml-decode")),
            encode: Some(named("yaml-encode")),
        }
    );

    config.router_prefill_policy = Some("cli-prefill".to_string());
    config.router_decode_policy = Some("default".to_string());
    assert_eq!(
        config
            .selected_worker_selection_policy_instances_from(Ok(Some("global".to_string())))
            .unwrap(),
        WorkerSelectionPolicySelections {
            aggregated: Some(named("global")),
            prefill: Some(named("cli-prefill")),
            decode: None,
            encode: Some(named("global")),
        }
    );

    assert_eq!(
        config
            .selected_worker_selection_policy_instance_for(WorkerType::Encode)
            .unwrap(),
        Some("yaml-encode".to_string())
    );

    let default_policy_file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(
        default_policy_file.path(),
        r#"
worker_selection:
  prefill: default
  decode: default
  encode: default
"#,
    )
    .unwrap();
    let default_config = KvRouterConfig {
        router_policy_config: Some(default_policy_file.path().display().to_string()),
        router_prefill_policy: Some(" default ".to_string()),
        router_decode_policy: Some("default".to_string()),
        ..Default::default()
    };
    let prefill_only_config = KvRouterConfig {
        router_prefill_policy: Some("custom".to_string()),
        ..Default::default()
    };
    let blank_prefill_override_config = KvRouterConfig {
        router_policy_config: Some(policy_file.path().display().to_string()),
        router_prefill_policy: Some(" ".to_string()),
        ..Default::default()
    };
    let global_only_config = KvRouterConfig::default();
    for (name, config, global, expected) in [
        (
            "stage default disables YAML policy",
            &config,
            None,
            vec![
                WorkerType::Aggregated,
                WorkerType::Prefill,
                WorkerType::Encode,
            ],
        ),
        ("defaults only", &default_config, None, Vec::new()),
        (
            "prefill override only",
            &prefill_only_config,
            None,
            vec![WorkerType::Prefill],
        ),
        (
            "global custom policy applies to every role",
            &global_only_config,
            Some("global"),
            vec![
                WorkerType::Aggregated,
                WorkerType::Prefill,
                WorkerType::Decode,
                WorkerType::Encode,
            ],
        ),
        (
            "stage overrides take precedence over global policy",
            &config,
            Some("global"),
            vec![
                WorkerType::Aggregated,
                WorkerType::Prefill,
                WorkerType::Encode,
            ],
        ),
        (
            "blank stage override falls through to YAML",
            &blank_prefill_override_config,
            None,
            vec![
                WorkerType::Aggregated,
                WorkerType::Prefill,
                WorkerType::Decode,
                WorkerType::Encode,
            ],
        ),
    ] {
        assert_eq!(
            config
                .explicit_worker_selection_policy_types_from(Ok(global.map(str::to_owned)))
                .unwrap(),
            expected,
            "{name}"
        );
    }
}

#[test]
fn removed_missing_isl_queue_config_is_rejected_as_unknown() {
    for value in [
        serde_json::json!(null),
        serde_json::json!([]),
        serde_json::json!([{
            "missing_cache_tokens_floor": 0,
            "max_queue_depth": 1,
        }]),
    ] {
        let encoded = serde_json::json!({
            "router_queue_by_incoming_missing_isl": value,
        })
        .to_string();
        let error = serde_json::from_str::<KvRouterConfig>(&encoded).unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("unknown field `router_queue_by_incoming_missing_isl`"),
            "{message}"
        );
    }
}

#[test]
fn session_prefix_index_flag_defaults_off_and_survives_the_wire() {
    assert!(!KvRouterConfig::default().enable_session_prefix_index);

    let from_legacy: KvRouterConfig = serde_json::from_value(serde_json::json!({})).unwrap();
    assert!(!from_legacy.enable_session_prefix_index);

    let enabled = KvRouterConfig {
        enable_session_prefix_index: true,
        ..Default::default()
    };
    let encoded = serde_json::to_value(&enabled).unwrap();
    assert_eq!(
        encoded.get("enable_session_prefix_index"),
        Some(&serde_json::json!(true)),
        "an explicitly enabled flag must be carried on the wire"
    );
    let decoded: KvRouterConfig = serde_json::from_value(encoded).unwrap();
    assert!(decoded.enable_session_prefix_index);
}

#[test]
fn media_prefill_flag_is_omitted_for_legacy_readers_unless_enabled() {
    // v1.6 frontends reject unknown fields in a worker's router config,
    // even when the advertised value is false.
    let wire = serde_json::to_value(KvRouterConfig::default()).unwrap();
    assert!(
        wire.get("conditional_disagg_media_requires_prefill")
            .is_none()
    );
    let decoded: KvRouterConfig = serde_json::from_value(wire).unwrap();
    assert!(!decoded.conditional_disagg_media_requires_prefill);

    let enabled = KvRouterConfig {
        conditional_disagg_enabled: true,
        conditional_disagg_media_requires_prefill: true,
        ..Default::default()
    };
    let wire = serde_json::to_value(enabled).unwrap();
    assert_eq!(wire["conditional_disagg_media_requires_prefill"], true);
    let decoded: KvRouterConfig = serde_json::from_value(wire).unwrap();
    assert!(decoded.conditional_disagg_media_requires_prefill);
}

#[test]
fn kv_router_config_serializes_defaults_and_rejects_durable_kv_events() {
    let _: KvRouterConfig = serde_json::from_value(serde_json::json!({
        "router_snapshot_threshold": 1_000_000,
        "router_reset_states": false,
    }))
    .unwrap();

    let config = KvRouterConfig::default();
    let value = serde_json::to_value(&config).unwrap();
    for (field, expected) in [
        (
            "decode_active_request_weight",
            serde_json::json!(config.decode_active_request_weight),
        ),
        (
            "router_tracking_hash",
            serde_json::to_value(config.router_tracking_hash).unwrap(),
        ),
        (
            "enable_session_prefix_index",
            serde_json::json!(config.enable_session_prefix_index),
        ),
        (
            "conditional_disagg_enabled",
            serde_json::json!(config.conditional_disagg_enabled),
        ),
        (
            "conditional_disagg_policy",
            serde_json::to_value(config.conditional_disagg_policy).unwrap(),
        ),
        (
            "conditional_disagg_eff_isl_threshold",
            serde_json::json!(config.conditional_disagg_eff_isl_threshold),
        ),
        (
            "conditional_disagg_eff_isl_ratio_threshold",
            serde_json::json!(config.conditional_disagg_eff_isl_ratio_threshold),
        ),
    ] {
        assert_eq!(value.get(field), Some(&expected), "{field}");
    }
    for absent_field in [
        "router_tracking_key_file",
        "router_tracking_key_id",
        "conditional_disagg_prefill_busy_threshold",
        "conditional_disagg_decode_busy_threshold",
        "router_approximate_cache_policy",
    ] {
        assert!(value.get(absent_field).is_none(), "{absent_field}");
    }

    let decoded: KvRouterConfig = serde_json::from_value(value.clone()).unwrap();
    assert_eq!(serde_json::to_value(decoded).unwrap(), value);

    let frontend_config = KvRouterConfig {
        router_prefill_policy: Some("prefill-policy".to_string()),
        router_decode_policy: Some("decode-policy".to_string()),
        ..Default::default()
    };
    let value = serde_json::to_value(frontend_config).unwrap();
    assert!(value.get("router_prefill_policy").is_none());
    assert!(value.get("router_decode_policy").is_none());

    for durable_kv_events in [false, true] {
        let error = serde_json::from_value::<KvRouterConfig>(serde_json::json!({
            "durable_kv_events": durable_kv_events,
        }))
        .unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("unknown field `durable_kv_events`"),
            "{message}"
        );
    }
}

#[test]
fn policy_config_is_validated_and_cached_at_startup() {
    let policy_file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(
        policy_file.path(),
        "policy_classes:\n  - name: stable\n    quantum: 7\n",
    )
    .unwrap();
    let config = KvRouterConfig {
        router_policy_config: Some(policy_file.path().display().to_string()),
        ..Default::default()
    };

    config.validate().unwrap();
    std::fs::write(policy_file.path(), "not: [valid").unwrap();

    let profile = config.policy_profile(None).unwrap();
    assert_eq!(profile.default_class().name, "stable");
    assert_eq!(profile.default_class().quantum, 7);
}

#[test]
fn invalid_policy_config_fails_config_validation() {
    let policy_file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(policy_file.path(), "not: [valid").unwrap();
    let config = KvRouterConfig {
        router_policy_config: Some(policy_file.path().display().to_string()),
        ..Default::default()
    };

    let error = config.validate().unwrap_err();
    assert!(
        error.contains(policy_file.path().to_str().unwrap()),
        "{error}"
    );
    assert!(
        error.contains("failed to parse router policy config"),
        "{error}"
    );
}

#[test]
fn policy_config_uses_fast_recheck_with_prefill_load_model() {
    let config = KvRouterConfig {
        router_prefill_load_model: RouterPrefillLoadModel::Ais,
        router_policy_config: Some("/tmp/policy.yaml".to_string()),
        router_queue_threshold: None,
        ..Default::default()
    };

    assert_eq!(
        config.router_queue_recheck_interval(),
        Duration::from_millis(100)
    );
}

#[test]
fn worker_selection_only_config_uses_default_recheck_interval() {
    let policy_file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(
        policy_file.path(),
        r#"
worker_selection:
  aggregated: custom
"#,
    )
    .unwrap();
    let config = KvRouterConfig {
        router_prefill_load_model: RouterPrefillLoadModel::Ais,
        router_policy_config: Some(policy_file.path().display().to_string()),
        ..Default::default()
    };

    config.validate().unwrap();
    assert_eq!(
        config.router_queue_recheck_interval(),
        Duration::from_secs(60)
    );
}

#[test]
fn prefill_load_model_allows_wspt_policy_classes() {
    let config = KvRouterConfig {
        router_prefill_load_model: RouterPrefillLoadModel::Ais,
        router_queue_policy: RouterQueuePolicy::Wspt,
        ..Default::default()
    };

    assert!(config.validate().is_ok());
}

#[test]
fn configured_policy_profile_uses_transient_replay_model_name() {
    let path = std::env::temp_dir().join(format!(
        "dynamo-router-policy-{}.yaml",
        uuid::Uuid::new_v4()
    ));
    std::fs::write(
        &path,
        r#"
policy_classes:
  - name: root
    quantum: 1
models:
  replay-model:
    policy_classes:
      - name: selected
        quantum: 9
"#,
    )
    .unwrap();
    let config = KvRouterConfig {
        router_policy_config: Some(path.display().to_string()),
        ..Default::default()
    }
    .with_policy_model_name(Some("replay-model".to_string()));

    let profile = config.configured_policy_profile().unwrap();
    assert_eq!(profile.default_class().name, "selected");
    assert_eq!(profile.default_class().quantum, 9);
    assert!(
        !serde_json::to_string(&config)
            .unwrap()
            .contains("replay-model")
    );

    std::fs::remove_file(path).unwrap();
}

#[test]
fn test_kv_router_config_maps_deprecated_overlap_weight_alias_to_prefill_scale() {
    let config: KvRouterConfig = serde_json::from_str(r#"{"overlap_score_weight":2.5}"#).unwrap();

    assert_eq!(config.overlap_score_credit, 1.0);
    assert_eq!(config.prefill_load_scale, 2.5);
}

#[test]
fn test_kv_router_config_deprecated_overlap_weight_overrides_canonical_fields() {
    let config: KvRouterConfig = serde_json::from_str(
        r#"{"overlap_score_weight":2.5,"overlap_score_credit":0.5,"prefill_load_scale":3.0}"#,
    )
    .unwrap();

    assert_eq!(config.overlap_score_credit, 0.5);
    assert_eq!(config.prefill_load_scale, 2.5);
}

#[test]
fn test_kv_router_config_deprecated_overlap_weight_zero_overrides_credit() {
    let config: KvRouterConfig = serde_json::from_str(
        r#"{"overlap_score_weight":0.0,"overlap_score_credit":0.5,"prefill_load_scale":3.0}"#,
    )
    .unwrap();

    assert_eq!(config.overlap_score_credit, 0.0);
    assert_eq!(config.prefill_load_scale, 0.0);
}

#[test]
fn test_kv_router_config_deserialize_accepts_credit_above_one() {
    let amplified: KvRouterConfig =
        serde_json::from_str(r#"{"overlap_score_credit":1.5}"#).unwrap();
    let credit_error = serde_json::from_str::<KvRouterConfig>(r#"{"overlap_score_credit":-0.1}"#)
        .unwrap_err()
        .to_string();
    let scale_error = serde_json::from_str::<KvRouterConfig>(r#"{"prefill_load_scale":-0.1}"#)
        .unwrap_err()
        .to_string();

    assert_eq!(amplified.overlap_score_credit, 1.5);
    assert!(credit_error.contains("overlap_score_credit"));
    assert!(scale_error.contains("prefill_load_scale"));
}

#[test]
fn test_router_config_override_maps_deprecated_overlap_weight_alias_to_prefill_scale() {
    let config: RouterConfigOverride =
        serde_json::from_str(r#"{"overlap_score_weight":2.5}"#).unwrap();

    assert_eq!(config.overlap_score_credit, None);
    assert_eq!(config.prefill_load_scale, Some(2.5));
}

#[test]
fn test_router_config_override_maps_deprecated_overlap_weight_zero_to_credit_zero() {
    let config: RouterConfigOverride =
        serde_json::from_str(r#"{"overlap_score_weight":0.0}"#).unwrap();

    assert_eq!(config.overlap_score_credit, Some(0.0));
    assert_eq!(config.prefill_load_scale, Some(0.0));
}

#[test]
fn test_router_config_override_deprecated_overlap_weight_overrides_canonical_fields() {
    let config: RouterConfigOverride = serde_json::from_str(
        r#"{"overlap_score_weight":2.0,"overlap_score_credit":0.5,"prefill_load_scale":3.0}"#,
    )
    .unwrap();

    assert_eq!(config.overlap_score_credit, Some(0.5));
    assert_eq!(config.prefill_load_scale, Some(2.0));
}

#[test]
fn test_router_config_override_deprecated_overlap_weight_zero_overrides_credit() {
    let config: RouterConfigOverride = serde_json::from_str(
        r#"{"overlap_score_weight":0.0,"overlap_score_credit":0.5,"prefill_load_scale":3.0}"#,
    )
    .unwrap();

    assert_eq!(config.overlap_score_credit, Some(0.0));
    assert_eq!(config.prefill_load_scale, Some(0.0));
}

#[test]
fn test_router_config_override_deserialize_accepts_credit_above_one() {
    let amplified: RouterConfigOverride =
        serde_json::from_str(r#"{"overlap_score_credit":1.5}"#).unwrap();
    let credit_error =
        serde_json::from_str::<RouterConfigOverride>(r#"{"overlap_score_credit":-0.1}"#)
            .unwrap_err()
            .to_string();
    let scale_error =
        serde_json::from_str::<RouterConfigOverride>(r#"{"prefill_load_scale":-0.1}"#)
            .unwrap_err()
            .to_string();

    assert_eq!(amplified.overlap_score_credit, Some(1.5));
    assert!(credit_error.contains("overlap_score_credit"));
    assert!(scale_error.contains("prefill_load_scale"));
}

#[test]
fn indexer_features_do_not_depend_on_scoring_credit() {
    for (serve_indexer, enable_session_prefix_index) in [(true, false), (false, true)] {
        let config = KvRouterConfig {
            overlap_score_credit: 0.0,
            use_kv_events: true,
            serve_indexer,
            enable_session_prefix_index,
            ..Default::default()
        };
        assert!(config.validate().is_ok());
    }
}

#[test]
fn scoring_weights_must_be_finite_and_non_negative() {
    let largest = KvRouterConfig {
        overlap_score_credit_decay: f64::MAX,
        prefill_load_scale: f64::MAX,
        decode_active_request_weight: f64::MAX,
        router_temperature: f64::MAX,
        ..Default::default()
    };
    assert!(largest.validate().is_ok());

    for value in [-0.1, f64::NAN, f64::INFINITY] {
        let configs = [
            (
                "overlap_score_credit_decay",
                KvRouterConfig {
                    overlap_score_credit_decay: value,
                    ..Default::default()
                },
            ),
            (
                "prefill_load_scale",
                KvRouterConfig {
                    prefill_load_scale: value,
                    ..Default::default()
                },
            ),
            (
                "decode_active_request_weight",
                KvRouterConfig {
                    decode_active_request_weight: value,
                    ..Default::default()
                },
            ),
            (
                "router_temperature",
                KvRouterConfig {
                    router_temperature: value,
                    ..Default::default()
                },
            ),
        ];
        for (field, config) in configs {
            assert_eq!(
                config.validate(),
                Err(format!("{field} must be finite and non-negative")),
                "{field}={value}"
            );
        }

        let overrides = [
            (
                "prefill_load_scale",
                RouterConfigOverride {
                    prefill_load_scale: Some(value),
                    ..Default::default()
                },
            ),
            (
                "router_temperature",
                RouterConfigOverride {
                    router_temperature: Some(value),
                    ..Default::default()
                },
            ),
        ];
        for (field, config_override) in overrides {
            assert_eq!(
                config_override.validate(),
                Err(format!("{field} must be finite and non-negative")),
                "{field}={value}"
            );
        }
    }
}

#[test]
fn selection_config_carries_every_selection_field() {
    let config = KvRouterConfig {
        overlap_score_credit: 2.0,
        overlap_score_credit_decay: 0.5,
        prefill_load_scale: 3.0,
        decode_active_request_weight: 4.0,
        host_cache_hit_weight: 0.6,
        disk_cache_hit_weight: 0.1,
        router_temperature: 0.7,
        shared_cache_multiplier: Some(0.4),
        shared_cache_type: SharedCacheType::Hicache,
        conditional_disagg_enabled: true,
        ..Default::default()
    };
    let selection = SelectionConfig::from(&config);
    assert_eq!(selection.overlap_score_credit(), 2.0);
    assert_eq!(selection.overlap_score_credit_decay(), 0.5);
    assert_eq!(selection.prefill_load_scale(), 3.0);
    assert_eq!(selection.decode_active_request_weight(), 4.0);
    assert_eq!(selection.host_cache_hit_weight(), 0.6);
    assert_eq!(selection.disk_cache_hit_weight(), 0.1);
    assert_eq!(selection.router_temperature(), 0.7);
    assert_eq!(selection.shared_cache_multiplier(), Some(0.4));
    assert_eq!(selection.shared_cache_type(), SharedCacheType::Hicache);
    assert!(selection.conditional_disagg_enabled());
}

#[test]
fn queueing_enabled_reflects_synthetic_threshold() {
    // With default config, queueing is disabled.
    assert!(!KvRouterConfig::default().queueing_enabled(None).unwrap());
    let with_threshold = KvRouterConfig {
        router_queue_threshold: Some(0.5),
        ..Default::default()
    };
    // With a threshold set, queueing is enabled
    assert!(with_threshold.queueing_enabled(None).unwrap());
}

#[test]
fn disable_queueing_clears_thresholds_and_preserves_classes() {
    let policy_file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(
        policy_file.path(),
        r#"
default_policy_class: interactive
policy_classes:
  - name: interactive
    quantum: 1
    queue_policy: edf
    slo_ttft_ms: 500
    controlled_delay: true
    prefill_busy_threshold_frac: 0.5
  - name: batch
    quantum: 1
    queue_policy: fcfs
    prefill_busy_threshold_frac: 0.8
"#,
    )
    .unwrap();

    let enabled = KvRouterConfig {
        router_queue_threshold: Some(0.5),
        router_prefill_load_model: RouterPrefillLoadModel::Ais,
        router_policy_config: Some(policy_file.path().display().to_string()),
        ..Default::default()
    };
    assert!(enabled.queueing_enabled(None).unwrap());
    assert_eq!(
        enabled.router_queue_recheck_interval(),
        Duration::from_millis(100)
    );

    let disabled = KvRouterConfig {
        disable_queueing: true,
        ..enabled
    };
    assert!(!disabled.queueing_enabled(None).unwrap());
    assert_eq!(
        disabled.router_queue_recheck_interval(),
        Duration::from_secs(60)
    );
    let profile = disabled.policy_profile(None).unwrap();
    assert_eq!(profile.resolve_class_index(Some("interactive")), Ok(0));
    assert_eq!(profile.resolve_class_index(Some("batch")), Ok(1));
}

#[test]
fn conditional_disagg_rejects_request_classifier() {
    let policy_file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(
        policy_file.path(),
        r#"
request_classifier:
  type: thunderagent
"#,
    )
    .unwrap();

    let config = KvRouterConfig {
        conditional_disagg_enabled: true,
        router_policy_config: Some(policy_file.path().display().to_string()),
        ..Default::default()
    };
    let err = config.validate().unwrap_err();
    assert!(err.contains("conditional_disagg_enabled"));
    assert!(err.contains("request_classifier"));
}
