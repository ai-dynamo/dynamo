// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::env::{self, VarError};
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::plugins::worker_selection::config::{
    WorkerSelectionConfig, WorkerSelectionPolicySelection,
};
use crate::tracking_hash::{
    TrackingHashAlgorithm, TrackingHashContext, TrackingHashScope, validate_tracking_hash_options,
};
use dynamo_kv_hashing::LocalBlockHash;
use dynamo_kv_hashing::routing::BlockHashOptions;
use dynamo_router_protocol::WorkerType;
use dynamo_worker_selection::host::{SelectionConfigHostExt, TwoTierThresholdsHostExt};
pub use dynamo_worker_selection::{ConditionalDisaggConfig, ConditionalDisaggPolicyKind};
pub use dynamo_worker_selection::{SelectionConfig, SharedCacheType, TwoTierThresholds};
use dynamo_worker_selection::{
    default_conditional_disagg_eff_isl_ratio_threshold,
    default_conditional_disagg_eff_isl_threshold,
};
use dynamo_worker_selection::{
    default_decode_active_request_weight, default_disk_cache_hit_weight,
    default_host_cache_hit_weight, default_overlap_score_credit_decay, default_prefill_load_scale,
    validate_finite_non_negative, validate_overlap_score_credit, validate_range,
};

pub use dynamo_scheduler::{RouterConfigOverride, RouterPrefillLoadModel};

const fn default_track_prefill_tokens() -> bool {
    true
}

pub const DYN_ROUTER_MIN_INITIAL_WORKERS: &str = "DYN_ROUTER_MIN_INITIAL_WORKERS";

/// Selects a configured custom worker-selection policy instance.
///
/// The reserved value `default` selects Dynamo's built-in worker selector.
pub const DYN_ROUTER_WORKER_SELECTION_POLICY: &str = "DYN_ROUTER_WORKER_SELECTION_POLICY";

/// Selects a configured custom worker-selection policy instance for prefill workers.
pub const DYN_ROUTER_PREFILL_POLICY: &str = "DYN_ROUTER_PREFILL_POLICY";

/// Selects a configured custom worker-selection policy instance for decode workers.
pub const DYN_ROUTER_DECODE_POLICY: &str = "DYN_ROUTER_DECODE_POLICY";

/// Selects the process-local retention policy for a primary approximate indexer.
pub const DYN_ROUTER_APPROXIMATE_CACHE_POLICY: &str = "DYN_ROUTER_APPROXIMATE_CACHE_POLICY";

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct WorkerSelectionPolicySelections {
    pub(crate) aggregated: Option<WorkerSelectionPolicySelection>,
    pub(crate) prefill: Option<WorkerSelectionPolicySelection>,
    pub(crate) decode: Option<WorkerSelectionPolicySelection>,
    pub(crate) encode: Option<WorkerSelectionPolicySelection>,
}

#[derive(Debug, thiserror::Error)]
pub enum WorkerSelectionPolicyConfigError {
    #[error("could not read {DYN_ROUTER_WORKER_SELECTION_POLICY}: {source}")]
    Environment {
        #[source]
        source: VarError,
    },
    #[error("could not load worker_selection from router_policy_config: {source}")]
    Config {
        #[source]
        source: super::policy_config::RouterPolicyConfigError,
    },
}

pub fn min_initial_workers_from_env() -> anyhow::Result<usize> {
    match env::var(DYN_ROUTER_MIN_INITIAL_WORKERS) {
        Ok(value) => value.parse::<usize>().map_err(|error| {
            anyhow::anyhow!(
                "{DYN_ROUTER_MIN_INITIAL_WORKERS} must be a non-negative integer, got {value:?}: {error}"
            )
        }),
        Err(VarError::NotPresent) => Ok(0),
        Err(VarError::NotUnicode(_)) => {
            anyhow::bail!("{DYN_ROUTER_MIN_INITIAL_WORKERS} must be valid unicode")
        }
    }
}

fn validate_min(field: &str, value: f64, min: f64) -> Result<(), String> {
    if value >= min {
        return Ok(());
    }
    Err(format!("{field} must be greater than or equal to {min}"))
}

fn validate_duration_secs(field: &str, value: f64) -> Result<(), String> {
    Duration::try_from_secs_f64(value)
        .map(|_| ())
        .map_err(|error| format!("{field} is not a valid duration: {error}"))
}

pub fn apply_deprecated_overlap_score_weight_override(
    value: f64,
    overlap_score_credit: &mut f64,
    prefill_load_scale: &mut f64,
) {
    *prefill_load_scale = value;
    if value == 0.0 {
        *overlap_score_credit = 0.0;
    }
}

/// Build a [`KvRouterConfig`] from defaults and standard Dynamo environment variables.
pub fn try_kv_router_config_from_dynamo_env() -> Result<KvRouterConfig, String> {
    let config = kv_router_config_from_lookup(|key| env::var(key).ok())?;
    log_env_config(&config);
    Ok(config)
}

fn log_env_config(config: &KvRouterConfig) {
    tracing::info!(
        two_tier = ?config.two_tier,
        overlap_score_credit = config.overlap_score_credit,
        overlap_score_credit_decay = config.overlap_score_credit_decay,
        prefill_load_scale = config.prefill_load_scale,
        decode_active_request_weight = config.decode_active_request_weight,
        router_temperature = config.router_temperature,
        use_kv_events = config.use_kv_events,
        router_replica_sync = config.router_replica_sync,
        router_track_active_blocks = config.router_track_active_blocks,
        router_track_output_blocks = config.router_track_output_blocks,
        router_assume_kv_reuse = config.router_assume_kv_reuse,
        router_track_prefill_tokens = config.router_track_prefill_tokens,
        router_tracking_hash = %config.router_tracking_hash,
        router_tracking_key_id = ?config.router_tracking_key_id,
        router_queue_threshold = ?config.router_queue_threshold,
        router_policy_config = ?config.router_policy_config,
        router_prefill_policy = ?config.router_prefill_policy,
        router_decode_policy = ?config.router_decode_policy,
        conditional_disagg_enabled = config.conditional_disagg_enabled,
        conditional_disagg_media_requires_prefill = config.conditional_disagg_media_requires_prefill,
        conditional_disagg_policy = ?config.conditional_disagg_policy,
        conditional_disagg_eff_isl_threshold = config.conditional_disagg_eff_isl_threshold,
        conditional_disagg_eff_isl_ratio_threshold = config.conditional_disagg_eff_isl_ratio_threshold,
        conditional_disagg_prefill_busy_threshold = ?config.conditional_disagg_prefill_busy_threshold,
        conditional_disagg_decode_busy_threshold = ?config.conditional_disagg_decode_busy_threshold,
        router_predicted_ttl_secs = ?config.router_predicted_ttl_secs,
        router_ttl_secs = config.router_ttl_secs,
        router_event_threads = config.router_event_threads,
        router_queue_policy = %config.router_queue_policy,
        use_remote_indexer = config.use_remote_indexer,
        shared_cache_multiplier = ?config.shared_cache_multiplier,
        shared_cache_type = %config.shared_cache_type,
        host_cache_hit_weight = config.host_cache_hit_weight,
        disk_cache_hit_weight = config.disk_cache_hit_weight,
        router_prefill_load_model = %config.router_prefill_load_model,
        router_approximate_cache_policy = %config.router_approximate_cache_policy,
        "KvRouterConfig initialized (DYN_* env overrides applied)"
    );
}

fn kv_router_config_from_lookup(
    get_env: impl Fn(&str) -> Option<String>,
) -> Result<KvRouterConfig, String> {
    fn parse_f64(get_env: &impl Fn(&str) -> Option<String>, key: &str) -> Option<f64> {
        get_env(key).and_then(|value| value.parse().ok())
    }

    fn parse_usize(get_env: &impl Fn(&str) -> Option<String>, key: &str) -> Option<usize> {
        get_env(key).and_then(|value| value.parse().ok())
    }

    fn parse_u32(get_env: &impl Fn(&str) -> Option<String>, key: &str) -> Option<u32> {
        get_env(key).and_then(|value| value.parse().ok())
    }

    fn parse_bool(get_env: &impl Fn(&str) -> Option<String>, key: &str) -> Option<bool> {
        // Empty or unrecognized values yield None so the default is preserved.
        get_env(key).and_then(|value| dynamo_truthy::parse_bool_opt(&value))
    }

    // TODO(v1.7): Remove these env aliases after the v1.6 policy-YAML
    // migration release; wire compatibility fields have a separate N-2 lifetime.
    let get_env = |key: &str| {
        let value = get_env(key)?;
        // `true` marks a linear cost-function weight, which the default policy does not apply.
        let replacement = match key {
            "DYN_ROUTER_KV_OVERLAP_SCORE_CREDIT" => {
                Some(("linear policy parameters.overlap_score_credit", true))
            }
            "DYN_ROUTER_KV_OVERLAP_SCORE_CREDIT_DECAY" => {
                Some(("linear policy parameters.overlap_score_credit_decay", true))
            }
            "DYN_ROUTER_PREFILL_LOAD_SCALE"
            | "DYN_ROUTER_KV_OVERLAP_SCORE_WEIGHT"
            | "DYN_OVERLAP_SCORE_WEIGHT" => {
                Some(("linear policy parameters.prefill_load_scale", true))
            }
            "DYN_ROUTER_DECODE_ACTIVE_REQUEST_WEIGHT" => Some((
                "linear policy parameters.decode_active_request_weight",
                true,
            )),
            "DYN_ROUTER_TEMPERATURE" => Some(("linear policy parameters.router_temperature", true)),
            "DYN_SHARED_CACHE_MULTIPLIER" => {
                Some(("linear policy parameters.shared_cache_multiplier", true))
            }
            DYN_ROUTER_PREFILL_POLICY => Some(("worker_selection.prefill", false)),
            DYN_ROUTER_DECODE_POLICY => Some(("worker_selection.decode", false)),
            "DYN_ROUTER_QUEUE_THRESHOLD" => {
                Some(("policy_classes[].prefill_busy_threshold_frac", false))
            }
            "DYN_ROUTER_QUEUE_POLICY" => Some(("policy_classes[].queue_policy", false)),
            _ => None,
        };
        match replacement {
            Some((replacement, true)) => {
                // A zero overlap credit is the one additive value the default still reads,
                // and a zero weight alias sets it.
                let exception = if matches!(
                    key,
                    "DYN_ROUTER_KV_OVERLAP_SCORE_CREDIT"
                        | "DYN_ROUTER_KV_OVERLAP_SCORE_WEIGHT"
                        | "DYN_OVERLAP_SCORE_WEIGHT"
                ) {
                    ", except that 0 turns its cache inputs off"
                } else {
                    ""
                };
                tracing::warn!(
                    "{key} is deprecated and will be removed in a future release. The default two-tier policy does not apply it{exception}; select dynamo-linear-cost-fn and set {replacement} in DYN_ROUTER_POLICY_CONFIG."
                );
            }
            Some((replacement, false)) => {
                tracing::warn!(
                    "{key} is deprecated and will be removed in a future release; use {replacement} in DYN_ROUTER_POLICY_CONFIG."
                );
            }
            None => {}
        }
        Some(value)
    };

    let mut config = KvRouterConfig::default();

    if let Some(value) = parse_f64(&get_env, "DYN_ROUTER_CACHE_THRESHOLD") {
        config.two_tier = config.two_tier.with_cache_threshold(value);
    }
    if let Some(value) = parse_f64(&get_env, "DYN_ROUTER_BALANCE_ABS_THRESHOLD") {
        config.two_tier = config.two_tier.with_balance_abs_threshold(value);
    }
    if let Some(value) = parse_f64(&get_env, "DYN_ROUTER_BALANCE_REL_THRESHOLD") {
        config.two_tier = config.two_tier.with_balance_rel_threshold(value);
    }
    if let Some(value) = parse_f64(&get_env, "DYN_ROUTER_KV_OVERLAP_SCORE_CREDIT") {
        config.overlap_score_credit = value;
    }
    if let Some(value) = parse_f64(&get_env, "DYN_ROUTER_KV_OVERLAP_SCORE_CREDIT_DECAY") {
        config.overlap_score_credit_decay = value;
    }
    if let Some(value) = parse_f64(&get_env, "DYN_ROUTER_PREFILL_LOAD_SCALE") {
        config.prefill_load_scale = value;
    }
    if let Some(value) = parse_f64(&get_env, "DYN_ROUTER_DECODE_ACTIVE_REQUEST_WEIGHT") {
        config.decode_active_request_weight = value;
    }
    for key in [
        "DYN_ROUTER_KV_OVERLAP_SCORE_WEIGHT",
        "DYN_OVERLAP_SCORE_WEIGHT",
    ] {
        if let Some(value) = parse_f64(&get_env, key) {
            apply_deprecated_overlap_score_weight_override(
                value,
                &mut config.overlap_score_credit,
                &mut config.prefill_load_scale,
            );
            break;
        }
    }
    if let Some(value) = parse_f64(&get_env, "DYN_ROUTER_TEMPERATURE") {
        config.router_temperature = value;
    }
    // Read the canonical name first, then the Rust-only alias for backward compatibility.
    let use_kv_events = parse_bool(&get_env, "DYN_ROUTER_USE_KV_EVENTS")
        .or_else(|| parse_bool(&get_env, "DYN_USE_KV_EVENTS"));
    if let Some(value) = use_kv_events {
        config.use_kv_events = value;
    }
    if let Some(value) = parse_bool(&get_env, "DYN_ROUTER_REPLICA_SYNC") {
        config.router_replica_sync = value;
    }
    if let Some(value) = parse_bool(&get_env, "DYN_ROUTER_TRACK_ACTIVE_BLOCKS") {
        config.router_track_active_blocks = value;
    }
    if let Some(value) = parse_bool(&get_env, "DYN_ROUTER_TRACK_OUTPUT_BLOCKS") {
        config.router_track_output_blocks = value;
    }
    if let Some(value) = parse_bool(&get_env, "DYN_ROUTER_ASSUME_KV_REUSE") {
        config.router_assume_kv_reuse = value;
    }
    if let Some(value) = parse_bool(&get_env, "DYN_ROUTER_TRACK_PREFILL_TOKENS") {
        config.router_track_prefill_tokens = value;
    }
    if let Some(value) = get_env("DYN_ROUTER_TRACKING_HASH") {
        config.router_tracking_hash = value.parse()?;
    }
    if let Some(value) = get_env("DYN_ROUTER_TRACKING_KEY_FILE") {
        config.router_tracking_key_file = Some(value.into());
    }
    if let Some(value) = get_env("DYN_ROUTER_TRACKING_KEY_ID") {
        config.router_tracking_key_id = Some(value);
    }
    if let Some(value) = parse_f64(&get_env, "DYN_ROUTER_QUEUE_THRESHOLD") {
        config.router_queue_threshold = Some(value);
    }
    if let Some(value) = get_env("DYN_ROUTER_POLICY_CONFIG") {
        config.router_policy_config = Some(value);
    }
    if let Some(value) = get_env(DYN_ROUTER_PREFILL_POLICY) {
        config.router_prefill_policy = Some(value);
    }
    if let Some(value) = get_env(DYN_ROUTER_DECODE_POLICY) {
        config.router_decode_policy = Some(value);
    }
    if let Some(value) = parse_bool(&get_env, "DYN_ROUTER_CONDITIONAL_DISAGG") {
        config.conditional_disagg_enabled = value;
    }
    if let Some(value) = get_env("DYN_ROUTER_CONDITIONAL_DISAGG_POLICY")
        && let Ok(policy) = value.parse()
    {
        config.conditional_disagg_policy = policy;
    }
    if let Some(value) = parse_usize(&get_env, "DYN_ROUTER_CONDITIONAL_DISAGG_EFF_ISL_THRESHOLD") {
        config.conditional_disagg_eff_isl_threshold = value;
    }
    if let Some(value) = parse_f64(
        &get_env,
        "DYN_ROUTER_CONDITIONAL_DISAGG_EFF_ISL_RATIO_THRESHOLD",
    ) {
        config.conditional_disagg_eff_isl_ratio_threshold = value;
    }
    if let Some(value) = parse_f64(
        &get_env,
        "DYN_ROUTER_CONDITIONAL_DISAGG_PREFILL_BUSY_THRESHOLD",
    ) {
        config.conditional_disagg_prefill_busy_threshold = Some(value);
    }
    if let Some(value) = parse_f64(
        &get_env,
        "DYN_ROUTER_CONDITIONAL_DISAGG_DECODE_BUSY_THRESHOLD",
    ) {
        config.conditional_disagg_decode_busy_threshold = Some(value);
    }
    if let Some(value) = parse_f64(&get_env, "DYN_ROUTER_PREDICTED_TTL_SECS") {
        config.router_predicted_ttl_secs = Some(value);
    }
    if let Some(value) = get_env(DYN_ROUTER_APPROXIMATE_CACHE_POLICY) {
        config.router_approximate_cache_policy = value.parse()?;
    }
    if let Some(value) = parse_f64(&get_env, "DYN_ROUTER_TTL_SECS") {
        config.router_ttl_secs = value;
    }
    if let Some(value) = parse_u32(&get_env, "DYN_ROUTER_EVENT_THREADS") {
        config.router_event_threads = value;
    }
    if let Some(value) = get_env("DYN_ROUTER_QUEUE_POLICY") {
        config.router_queue_policy = value.parse()?;
    }
    if let Some(value) = parse_bool(&get_env, "DYN_USE_REMOTE_INDEXER") {
        config.use_remote_indexer = value;
    }
    config.shared_cache_multiplier = parse_f64(&get_env, "DYN_SHARED_CACHE_MULTIPLIER");
    if let Some(value) = get_env("DYN_SHARED_CACHE_TYPE") {
        config.shared_cache_type = value.parse()?;
    }
    if let Some(value) = parse_f64(&get_env, "DYN_ROUTER_HOST_CACHE_HIT_WEIGHT") {
        config.host_cache_hit_weight = value;
    }
    if let Some(value) = parse_f64(&get_env, "DYN_ROUTER_DISK_CACHE_HIT_WEIGHT") {
        config.disk_cache_hit_weight = value;
    }
    if let Some(value) = get_env("DYN_ROUTER_PREFILL_LOAD_MODEL") {
        config.router_prefill_load_model = value.parse()?;
    }

    config.apply_policy_config()?;
    Ok(config)
}

pub use dynamo_kv_indexer::ApproximateCachePolicyKind;

pub use dynamo_admission::RouterQueuePolicy;

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct KvRouterConfigSerde {
    cache_threshold: f64,
    balance_abs_threshold: f64,
    balance_rel_threshold: f64,

    overlap_score_credit: f64,
    overlap_score_credit_decay: f64,
    prefill_load_scale: f64,
    decode_active_request_weight: f64,
    overlap_score_weight: Option<f64>,
    host_cache_hit_weight: f64,
    disk_cache_hit_weight: f64,
    router_temperature: f64,
    use_kv_events: bool,
    router_replica_sync: bool,
    router_track_active_blocks: bool,
    router_track_output_blocks: bool,
    router_assume_kv_reuse: bool,
    router_track_prefill_tokens: bool,
    router_tracking_hash: TrackingHashAlgorithm,
    router_tracking_key_file: Option<PathBuf>,
    router_tracking_key_id: Option<String>,
    router_prefill_load_model: RouterPrefillLoadModel,
    #[serde(rename = "router_snapshot_threshold")]
    _legacy_router_snapshot_threshold: Option<u32>,
    #[serde(rename = "router_reset_states")]
    _legacy_router_reset_states: bool,
    router_ttl_secs: f64,
    router_queue_threshold: Option<f64>,
    router_policy_config: Option<String>,
    router_event_threads: u32,
    skip_initial_worker_wait: bool,
    router_queue_policy: RouterQueuePolicy,
    use_remote_indexer: bool,
    serve_indexer: bool,
    #[serde(default)]
    enable_session_prefix_index: bool,
    shared_cache_multiplier: Option<f64>,
    shared_cache_type: SharedCacheType,
    router_predicted_ttl_secs: Option<f64>,
    conditional_disagg_enabled: bool,
    conditional_disagg_media_requires_prefill: bool,
    conditional_disagg_policy: ConditionalDisaggPolicyKind,
    conditional_disagg_eff_isl_threshold: usize,
    conditional_disagg_eff_isl_ratio_threshold: f64,
    conditional_disagg_prefill_busy_threshold: Option<f64>,
    conditional_disagg_decode_busy_threshold: Option<f64>,
}

impl Default for KvRouterConfigSerde {
    fn default() -> Self {
        let config = KvRouterConfig::default();
        Self {
            cache_threshold: config.two_tier.cache_threshold(),
            balance_abs_threshold: config.two_tier.balance_abs_threshold(),
            balance_rel_threshold: config.two_tier.balance_rel_threshold(),

            overlap_score_credit: config.overlap_score_credit,
            overlap_score_credit_decay: config.overlap_score_credit_decay,
            prefill_load_scale: config.prefill_load_scale,
            decode_active_request_weight: config.decode_active_request_weight,
            overlap_score_weight: None,
            host_cache_hit_weight: config.host_cache_hit_weight,
            disk_cache_hit_weight: config.disk_cache_hit_weight,
            router_temperature: config.router_temperature,
            use_kv_events: config.use_kv_events,
            router_replica_sync: config.router_replica_sync,
            router_track_active_blocks: config.router_track_active_blocks,
            router_track_output_blocks: config.router_track_output_blocks,
            router_assume_kv_reuse: config.router_assume_kv_reuse,
            router_track_prefill_tokens: config.router_track_prefill_tokens,
            router_tracking_hash: config.router_tracking_hash,
            router_tracking_key_file: config.router_tracking_key_file,
            router_tracking_key_id: config.router_tracking_key_id,
            router_prefill_load_model: config.router_prefill_load_model,
            _legacy_router_snapshot_threshold: None,
            _legacy_router_reset_states: false,
            router_ttl_secs: config.router_ttl_secs,
            router_queue_threshold: config.router_queue_threshold,
            router_policy_config: config.router_policy_config,
            router_event_threads: config.router_event_threads,
            skip_initial_worker_wait: config.skip_initial_worker_wait,
            router_queue_policy: config.router_queue_policy,
            use_remote_indexer: config.use_remote_indexer,
            serve_indexer: config.serve_indexer,
            enable_session_prefix_index: config.enable_session_prefix_index,
            shared_cache_multiplier: config.shared_cache_multiplier,
            shared_cache_type: config.shared_cache_type,
            router_predicted_ttl_secs: config.router_predicted_ttl_secs,
            conditional_disagg_enabled: config.conditional_disagg_enabled,
            conditional_disagg_media_requires_prefill: config
                .conditional_disagg_media_requires_prefill,
            conditional_disagg_policy: config.conditional_disagg_policy,
            conditional_disagg_eff_isl_threshold: config.conditional_disagg_eff_isl_threshold,
            conditional_disagg_eff_isl_ratio_threshold: config
                .conditional_disagg_eff_isl_ratio_threshold,
            conditional_disagg_prefill_busy_threshold: config
                .conditional_disagg_prefill_busy_threshold,
            conditional_disagg_decode_busy_threshold: config
                .conditional_disagg_decode_busy_threshold,
        }
    }
}

/// KV Router configuration parameters
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(try_from = "KvRouterConfigSerde")]
pub struct KvRouterConfig {
    // Older frontends reject unknown model-card fields during a rolling upgrade.
    #[serde(flatten, skip_serializing_if = "is_default_two_tier")]
    pub two_tier: TwoTierThresholds,
    /// Device-local prefix-overlap credit multiplier applied to the prefill
    /// load before sampling. Values must be finite and non-negative. Values above
    /// 1.0 give device overlap extra credit. Set to 0.0 to ignore prefix matching.
    pub overlap_score_credit: f64,

    /// Decay rate for device-local overlap credit as active prefill load rises
    /// above the least-loaded eligible worker. A value of 0.0 disables decay.
    #[serde(default = "default_overlap_score_credit_decay")]
    pub overlap_score_credit_decay: f64,

    /// Scale applied after overlap/cache-hit credits reduce the prompt-side
    /// prefill load. Defaults to 1.0.
    pub prefill_load_scale: f64,

    /// Block-equivalent cost added for each active request on a candidate
    /// worker. This can balance decode batch size when per-request decode
    /// compute matters more than resident KV footprint. Defaults to 0.0.
    #[serde(default)]
    pub decode_active_request_weight: f64,

    #[serde(default = "default_host_cache_hit_weight")]
    pub host_cache_hit_weight: f64,

    #[serde(default = "default_disk_cache_hit_weight")]
    pub disk_cache_hit_weight: f64,

    pub router_temperature: f64,

    pub use_kv_events: bool,

    pub router_replica_sync: bool,

    /// Whether to track active blocks in the router (default: true)
    pub router_track_active_blocks: bool,

    /// Whether to track output blocks during generation (default: false)
    /// When enabled, the router adds placeholder blocks as tokens are generated
    /// and applies fractional decay based on progress toward agent_hints.osl.
    pub router_track_output_blocks: bool,

    /// Whether to assume KV cache reuse when tracking active blocks (default: true).
    /// When true, computes actual block hashes for sequence tracking.
    /// When false, generates random hashes (assuming no KV cache reuse).
    pub router_assume_kv_reuse: bool,

    /// Whether to include prompt-side prefill tokens in active load accounting (default: true).
    /// When false, prompt tokens are excluded from active prefill token tracking, queue pressure,
    /// and potential prefill-token load calculations.
    #[serde(default = "default_track_prefill_tokens")]
    pub router_track_prefill_tokens: bool,

    /// Hash algorithm used for router-derived active-sequence identities.
    #[serde(default)]
    pub router_tracking_hash: TrackingHashAlgorithm,

    /// File containing the 32-byte provider key used by keyed tracking mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub router_tracking_key_file: Option<PathBuf>,

    /// Provider-managed epoch identifier mixed into keyed tracking scope derivation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub router_tracking_key_id: Option<String>,

    /// Optional model for estimating effective prompt-side prefill load over time.
    pub router_prefill_load_model: RouterPrefillLoadModel,

    /// TTL for blocks in seconds (only used when use_kv_events is false, default: 120.0)
    pub router_ttl_secs: f64,

    /// Process-local retention policy for a primary approximate indexer.
    ///
    /// This value is deliberately omitted from worker model cards. It is only
    /// meaningful on the router process that owns request guards and releases.
    #[serde(skip)]
    pub router_approximate_cache_policy: ApproximateCachePolicyKind,

    /// Queue threshold fraction for prefill token capacity.
    /// When set, requests are queued if all workers exceed this fraction of max_num_batched_tokens.
    /// If None, queueing is disabled and all requests go directly to ready.
    /// Disabled by default. Must be >= 0. Use 0.0 for maximum queueing sensitivity.
    pub router_queue_threshold: Option<f64>,

    /// Optional startup-only YAML configuration for policy-class queues and custom worker selection.
    pub router_policy_config: Option<String>,

    /// Makes this router's policy-class queue a pass-through while keeping the class names
    /// resolvable: see `PolicyProfile::without_queueing`. Set for a decode set, whose
    /// requests the prefill hop has already admitted.
    ///
    /// This process-local value is not serialized into worker model cards.
    #[serde(skip)]
    pub disable_queueing: bool,

    /// Optional prefill worker-selection instance override.
    ///
    /// This process-local value is not serialized into worker model cards.
    #[serde(skip)]
    pub router_prefill_policy: Option<String>,

    /// Optional decode worker-selection instance override.
    ///
    /// This process-local value is not serialized into worker model cards.
    #[serde(skip)]
    pub router_decode_policy: Option<String>,

    /// Run-level model selector used by offline and online replay.
    #[serde(skip)]
    pub policy_model_name: Option<String>,

    /// Parsed startup policy document. This prevents per-model file reloads.
    #[serde(skip)]
    pub policy_config_cache: OnceLock<super::policy_config::RouterPolicyConfig>,

    /// Number of KV indexer worker threads.
    /// When > 1, uses ConcurrentRadixTreeCompressed with a thread pool for event-driven
    /// and approximate routing writes. Default: 4.
    pub router_event_threads: u32,

    pub skip_initial_worker_wait: bool,

    /// Scheduling policy for the router queue.
    /// "fcfs" (default): first-come first-served with priority bumps — optimizes tail TTFT.
    /// "wspt": weighted shortest processing time (Smith's rule) — optimizes average TTFT.
    pub router_queue_policy: RouterQueuePolicy,

    /// Whether to query a remote KV indexer served from the worker component
    /// instead of maintaining a local radix tree for overlap scoring.
    #[serde(default)]
    pub use_remote_indexer: bool,

    /// Whether this router should serve its local indexer from the worker component.
    #[serde(default)]
    pub serve_indexer: bool,

    /// Enable bounded per-session logical prefix tracking.
    #[serde(default)]
    pub enable_session_prefix_index: bool,

    /// Deprecated default-policy parameter. `None` lets the policy choose its default.
    // TODO(v1.7): Remove with the deprecated flag after the v1.6 migration window.
    // Omit absent values so older readers continue to receive numbers, never null.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shared_cache_multiplier: Option<f64>,

    /// Type of external shared KV cache to query during routing.
    /// "none" (default): disabled. "hicache": query sglang workers for L3 cache state.
    pub shared_cache_type: SharedCacheType,

    /// TTL in seconds applied to entries in the local predict-on-route side
    /// indexer. `None` disables predict-on-route. A value requires
    /// `use_kv_events=true` and enables a secondary approximate indexer
    /// populated by routing decisions; `find_matches` queries both the
    /// event-driven primary and local side indexer and returns the per-worker
    /// maximum overlap.
    pub router_predicted_ttl_secs: Option<f64>,

    /// Enable conditional-disagg bypass. When true, the `PrefillRouter`
    /// may short-circuit selected requests to prefill+decode on a decode worker.
    #[serde(default)]
    pub conditional_disagg_enabled: bool,

    /// Keep media on remote prefill when block-level media routing metadata is absent.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub conditional_disagg_media_requires_prefill: bool,

    /// Which conditional-disagg policy to run.
    #[serde(default)]
    pub conditional_disagg_policy: ConditionalDisaggPolicyKind,

    /// `IslBoundingPolicy` absolute effective-ISL cutoff in tokens.
    #[serde(default = "default_conditional_disagg_eff_isl_threshold")]
    pub conditional_disagg_eff_isl_threshold: usize,

    /// `IslBoundingPolicy` effective-ISL/prompt-token ratio cutoff.
    #[serde(default = "default_conditional_disagg_eff_isl_ratio_threshold")]
    pub conditional_disagg_eff_isl_ratio_threshold: f64,

    /// `PrefillLoadPolicy` busy-line fraction for the chosen prefill worker.
    /// When unset, the prefill-load condition falls back to `router_queue_threshold`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conditional_disagg_prefill_busy_threshold: Option<f64>,

    /// Decode-busy guard fraction for the chosen decode worker. When unset,
    /// the guard is disabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conditional_disagg_decode_busy_threshold: Option<f64>,
}

fn is_default_two_tier(value: &TwoTierThresholds) -> bool {
    *value == TwoTierThresholds::default()
}

impl Default for KvRouterConfig {
    fn default() -> Self {
        Self {
            two_tier: Default::default(),
            overlap_score_credit: 1.0,
            overlap_score_credit_decay: default_overlap_score_credit_decay(),
            prefill_load_scale: default_prefill_load_scale(),
            decode_active_request_weight: default_decode_active_request_weight(),
            host_cache_hit_weight: default_host_cache_hit_weight(),
            disk_cache_hit_weight: default_disk_cache_hit_weight(),
            router_temperature: 0.0,
            use_kv_events: true,
            router_replica_sync: false,
            router_track_active_blocks: true,
            router_track_output_blocks: false,
            router_assume_kv_reuse: true,
            router_track_prefill_tokens: default_track_prefill_tokens(),
            router_tracking_hash: TrackingHashAlgorithm::default(),
            router_tracking_key_file: None,
            router_tracking_key_id: None,
            router_prefill_load_model: RouterPrefillLoadModel::default(),
            router_ttl_secs: 120.0,
            router_approximate_cache_policy: ApproximateCachePolicyKind::default(),
            router_queue_threshold: None,
            router_policy_config: None,
            disable_queueing: false,
            router_prefill_policy: None,
            router_decode_policy: None,
            policy_model_name: None,
            policy_config_cache: OnceLock::new(),
            router_event_threads: 4,
            skip_initial_worker_wait: false,
            router_queue_policy: RouterQueuePolicy::default(),
            use_remote_indexer: false,
            serve_indexer: false,
            enable_session_prefix_index: false,
            shared_cache_multiplier: None,
            shared_cache_type: SharedCacheType::default(),
            router_predicted_ttl_secs: None,
            conditional_disagg_enabled: false,
            conditional_disagg_media_requires_prefill: false,
            conditional_disagg_policy: ConditionalDisaggPolicyKind::default(),
            conditional_disagg_eff_isl_threshold: default_conditional_disagg_eff_isl_threshold(),
            conditional_disagg_eff_isl_ratio_threshold:
                default_conditional_disagg_eff_isl_ratio_threshold(),
            conditional_disagg_prefill_busy_threshold: None,
            conditional_disagg_decode_busy_threshold: None,
        }
    }
}

impl TryFrom<KvRouterConfigSerde> for KvRouterConfig {
    type Error = String;

    fn try_from(compat: KvRouterConfigSerde) -> Result<Self, Self::Error> {
        let mut overlap_score_credit = compat.overlap_score_credit;
        let mut prefill_load_scale = compat.prefill_load_scale;

        if let Some(overlap_score_weight) = compat.overlap_score_weight {
            apply_deprecated_overlap_score_weight_override(
                overlap_score_weight,
                &mut overlap_score_credit,
                &mut prefill_load_scale,
            );
        }

        let config = Self {
            two_tier: TwoTierThresholds::default()
                .with_cache_threshold(compat.cache_threshold)
                .with_balance_abs_threshold(compat.balance_abs_threshold)
                .with_balance_rel_threshold(compat.balance_rel_threshold),
            overlap_score_credit,
            overlap_score_credit_decay: compat.overlap_score_credit_decay,
            prefill_load_scale,
            decode_active_request_weight: compat.decode_active_request_weight,
            host_cache_hit_weight: compat.host_cache_hit_weight,
            disk_cache_hit_weight: compat.disk_cache_hit_weight,
            router_temperature: compat.router_temperature,
            use_kv_events: compat.use_kv_events,
            router_replica_sync: compat.router_replica_sync,
            router_track_active_blocks: compat.router_track_active_blocks,
            router_track_output_blocks: compat.router_track_output_blocks,
            router_assume_kv_reuse: compat.router_assume_kv_reuse,
            router_track_prefill_tokens: compat.router_track_prefill_tokens,
            router_tracking_hash: compat.router_tracking_hash,
            router_tracking_key_file: compat.router_tracking_key_file,
            router_tracking_key_id: compat.router_tracking_key_id,
            router_prefill_load_model: compat.router_prefill_load_model,
            router_ttl_secs: compat.router_ttl_secs,
            router_approximate_cache_policy: ApproximateCachePolicyKind::default(),
            router_queue_threshold: compat.router_queue_threshold,
            router_policy_config: compat.router_policy_config,
            disable_queueing: false,
            router_prefill_policy: None,
            router_decode_policy: None,
            policy_model_name: None,
            policy_config_cache: OnceLock::new(),
            router_event_threads: compat.router_event_threads,
            skip_initial_worker_wait: compat.skip_initial_worker_wait,
            router_queue_policy: compat.router_queue_policy,
            use_remote_indexer: compat.use_remote_indexer,
            serve_indexer: compat.serve_indexer,
            enable_session_prefix_index: compat.enable_session_prefix_index,
            shared_cache_multiplier: compat.shared_cache_multiplier,
            shared_cache_type: compat.shared_cache_type,
            router_predicted_ttl_secs: compat.router_predicted_ttl_secs,
            conditional_disagg_enabled: compat.conditional_disagg_enabled,
            conditional_disagg_media_requires_prefill: compat
                .conditional_disagg_media_requires_prefill,
            conditional_disagg_policy: compat.conditional_disagg_policy,
            conditional_disagg_eff_isl_threshold: compat.conditional_disagg_eff_isl_threshold,
            conditional_disagg_eff_isl_ratio_threshold: compat
                .conditional_disagg_eff_isl_ratio_threshold,
            conditional_disagg_prefill_busy_threshold: compat
                .conditional_disagg_prefill_busy_threshold,
            conditional_disagg_decode_busy_threshold: compat
                .conditional_disagg_decode_busy_threshold,
        };
        config.validate()?;
        Ok(config)
    }
}

fn validate_kv_router_config(config: &KvRouterConfig) -> Result<(), String> {
    validate_tracking_hash_options(
        config.router_tracking_hash,
        config.router_tracking_key_file.is_some(),
        config.router_tracking_key_id.as_deref(),
    )?;
    if config.router_track_output_blocks && !config.router_track_active_blocks {
        return Err(
            "router_track_output_blocks requires router_track_active_blocks=true".to_string(),
        );
    }
    if config.router_prefill_load_model.is_enabled() && !config.router_track_prefill_tokens {
        return Err(
            "router_prefill_load_model requires router_track_prefill_tokens=true".to_string(),
        );
    }
    if config.use_remote_indexer && config.serve_indexer {
        return Err("use_remote_indexer and serve_indexer are mutually exclusive".to_string());
    }
    if config.use_remote_indexer && config.enable_session_prefix_index {
        return Err(
            "enable_session_prefix_index is not supported with use_remote_indexer=true".to_string(),
        );
    }
    if config.enable_session_prefix_index && !config.use_kv_events {
        return Err("enable_session_prefix_index requires use_kv_events=true".to_string());
    }
    if config.router_predicted_ttl_secs.is_some() && !config.use_kv_events {
        return Err("router_predicted_ttl_secs requires use_kv_events=true".to_string());
    }
    if config.use_kv_events
        && config.router_approximate_cache_policy == ApproximateCachePolicyKind::Lru
    {
        return Err(
            "router_approximate_cache_policy=lru requires use_kv_events=false; the local side indexer is TTL-only"
                .to_string(),
        );
    }
    if config.conditional_disagg_enabled
        && matches!(
            config.conditional_disagg_policy,
            ConditionalDisaggPolicyKind::PrefillLoad | ConditionalDisaggPolicyKind::IslOrLoad,
        )
    {
        match (
            config.conditional_disagg_prefill_busy_threshold,
            config.router_queue_threshold,
        ) {
            (Some(threshold), _) => {
                tracing::info!(
                    busy_threshold = threshold,
                    "conditional_disagg prefill-load condition using --router-conditional-disagg-config {{\"prefill_busy_threshold\": ...}}"
                );
            }
            (None, Some(threshold)) => {
                tracing::info!(
                    inherited_threshold = threshold,
                    "conditional_disagg prefill-load condition using --router-queue-threshold because --router-conditional-disagg-config {{\"prefill_busy_threshold\": ...}} is unset"
                );
            }
            (None, None) => {
                return Err(format!(
                    "conditional_disagg policy={:?} needs prefill_busy_threshold, but neither --router-conditional-disagg-config {{\"prefill_busy_threshold\": ...}} nor --router-queue-threshold is set",
                    config.conditional_disagg_policy
                ));
            }
        }
    }
    if config.conditional_disagg_enabled
        && let Some(threshold) = config.conditional_disagg_decode_busy_threshold
    {
        tracing::info!(
            decode_busy_threshold = threshold,
            "conditional_disagg decode-busy guard enabled: bypass is disabled when the selected decode worker's projected decode load exceeds this fraction of KV capacity"
        );
    }
    match config.loaded_policy_config() {
        Err(error) => return Err(format!("router_policy_config: {error}")),
        Ok(Some(policy_config))
            if config.conditional_disagg_enabled
                && policy_config.request_classifier().is_some() =>
        {
            return Err(
                "conditional_disagg_enabled cannot be combined with a request_classifier in router_policy_config"
                    .to_string(),
            );
        }
        Ok(_) => {}
    }
    Ok(())
}

impl KvRouterConfig {
    /// Apply explicit process-wide YAML settings over legacy flags/defaults at startup.
    pub fn apply_policy_config(&mut self) -> Result<(), String> {
        let settings = self
            .loaded_policy_config()
            .map_err(|error| error.to_string())?
            .and_then(|config| config.router())
            .cloned();
        if let Some(settings) = settings {
            settings.apply(self)?;
        }
        Ok(())
    }

    /// Apply the policy file's `router` settings for the last time: later
    /// [`Self::apply_policy_config`] calls leave this config alone. For a caller that
    /// overrides one of those settings and hands the config to code that applies again.
    pub fn finalize_policy_config(&mut self) -> Result<(), String> {
        self.apply_policy_config()?;
        if let Some(policy) = self.policy_config_cache.get_mut() {
            policy.drop_router_settings();
        }
        Ok(())
    }

    pub(crate) fn loaded_policy_config(
        &self,
    ) -> Result<
        Option<&super::policy_config::RouterPolicyConfig>,
        super::policy_config::RouterPolicyConfigError,
    > {
        let Some(path) = self.router_policy_config.as_deref() else {
            return Ok(None);
        };
        if self.policy_config_cache.get().is_none() {
            let parsed = super::policy_config::RouterPolicyConfig::from_path(path)?;
            let _ = self.policy_config_cache.set(parsed);
        }
        Ok(self.policy_config_cache.get())
    }

    pub fn policy_profile(
        &self,
        model_name: Option<&str>,
    ) -> Result<super::policy_config::PolicyProfile, super::policy_config::RouterPolicyConfigError>
    {
        let profile = match self.loaded_policy_config()? {
            None => super::policy_config::PolicyProfile::synthetic(
                self.router_queue_threshold,
                self.router_queue_policy,
            ),
            Some(policy_config) => policy_config.resolve_profile(
                model_name,
                self.router_queue_threshold,
                self.router_queue_policy,
            ),
        };
        Ok(if self.disable_queueing {
            profile.without_queueing()
        } else {
            profile
        })
    }

    /// Return the custom worker-selection configuration from `router_policy_config`, if any.
    pub fn worker_selection_config(
        &self,
    ) -> Result<Option<&WorkerSelectionConfig>, super::policy_config::RouterPolicyConfigError> {
        Ok(self
            .loaded_policy_config()?
            .and_then(super::policy_config::RouterPolicyConfig::worker_selection))
    }

    /// Return the custom request-classifier configuration from `router_policy_config`, if any.
    pub fn request_classifier_config(
        &self,
    ) -> Result<
        Option<&crate::plugins::request_classifier::config::RequestClassifierConfig>,
        super::policy_config::RouterPolicyConfigError,
    > {
        Ok(self
            .loaded_policy_config()?
            .and_then(super::policy_config::RouterPolicyConfig::request_classifier))
    }

    /// Return one configured custom worker-selection instance, if any.
    ///
    /// `DYN_ROUTER_WORKER_SELECTION_POLICY` overrides the role-specific YAML selections. The
    /// reserved value `default`, and an absent selection, both use Dynamo's built-in worker
    /// selector. This method also reports a stage-specific instance so stock builds can reject
    /// unsupported custom policy configuration instead of silently ignoring it.
    pub fn selected_worker_selection_policy_instance(
        &self,
    ) -> Result<Option<String>, WorkerSelectionPolicyConfigError> {
        let selected = match env::var(DYN_ROUTER_WORKER_SELECTION_POLICY) {
            Ok(name) => Ok(Some(name)),
            Err(VarError::NotPresent) => Ok(None),
            Err(source) => Err(source),
        };
        let selected = self.selected_worker_selection_policy_instances_from(selected)?;
        Ok(selected
            .aggregated
            .or(selected.prefill)
            .or(selected.decode)
            .or(selected.encode)
            .map(|selection| selection.label().to_owned()))
    }

    /// Return the custom worker-selection instance selected for one explicit worker role.
    ///
    /// Prefill and decode overrides take precedence over the global environment override. The
    /// global override takes precedence over all YAML role selections.
    pub fn selected_worker_selection_policy_instance_for(
        &self,
        worker_type: WorkerType,
    ) -> Result<Option<String>, WorkerSelectionPolicyConfigError> {
        let selected = match env::var(DYN_ROUTER_WORKER_SELECTION_POLICY) {
            Ok(name) => Ok(Some(name)),
            Err(VarError::NotPresent) => Ok(None),
            Err(source) => Err(source),
        };
        let selected = self.selected_worker_selection_policy_instances_from(selected)?;
        Ok(match worker_type {
            WorkerType::Aggregated => selected.aggregated,
            WorkerType::Prefill => selected.prefill,
            WorkerType::Decode => selected.decode,
            WorkerType::Encode => selected.encode,
        }
        .map(|selection| selection.label().to_owned()))
    }

    /// Return worker roles with a non-default policy selected for that role, by its own
    /// override or its `worker_selection` entry. `DYN_ROUTER_WORKER_SELECTION_POLICY` names
    /// every role at once, so it marks no role as explicitly configured.
    pub fn explicit_worker_selection_policy_types(
        &self,
    ) -> Result<Vec<WorkerType>, WorkerSelectionPolicyConfigError> {
        let selected = match env::var(DYN_ROUTER_WORKER_SELECTION_POLICY) {
            Ok(name) => Ok(Some(name)),
            Err(VarError::NotPresent) => Ok(None),
            Err(source) => Err(source),
        };
        self.explicit_worker_selection_policy_types_from(selected)
    }

    /// `selected` is the global override as the environment holds it. An unreadable value
    /// fails here as it does when the policy is resolved; a readable one marks no role.
    fn explicit_worker_selection_policy_types_from(
        &self,
        selected: Result<Option<String>, VarError>,
    ) -> Result<Vec<WorkerType>, WorkerSelectionPolicyConfigError> {
        selected.map_err(|source| WorkerSelectionPolicyConfigError::Environment { source })?;
        let WorkerSelectionPolicySelections {
            aggregated,
            prefill,
            decode,
            encode,
        } = self.selected_worker_selection_policy_instances_from(Ok(None))?;
        Ok([
            (WorkerType::Aggregated, aggregated),
            (WorkerType::Prefill, prefill),
            (WorkerType::Decode, decode),
            (WorkerType::Encode, encode),
        ]
        .into_iter()
        .filter_map(|(worker_type, selection)| selection.map(|_| worker_type))
        .collect())
    }

    #[cfg(test)]
    fn selected_worker_selection_policy_instance_from(
        &self,
        selected: Result<Option<String>, VarError>,
    ) -> Result<Option<String>, WorkerSelectionPolicyConfigError> {
        let selected = self.selected_worker_selection_policy_instances_from(selected)?;
        Ok(selected
            .aggregated
            .or(selected.prefill)
            .or(selected.decode)
            .or(selected.encode)
            .map(|selection| selection.label().to_owned()))
    }

    pub(crate) fn selected_worker_selection_policy_instances(
        &self,
    ) -> Result<WorkerSelectionPolicySelections, WorkerSelectionPolicyConfigError> {
        let selected = match env::var(DYN_ROUTER_WORKER_SELECTION_POLICY) {
            Ok(name) => Ok(Some(name)),
            Err(VarError::NotPresent) => Ok(None),
            Err(source) => Err(source),
        };
        self.selected_worker_selection_policy_instances_from(selected)
    }

    fn selected_worker_selection_policy_instances_from(
        &self,
        selected: Result<Option<String>, VarError>,
    ) -> Result<WorkerSelectionPolicySelections, WorkerSelectionPolicyConfigError> {
        /// A CLI or environment override names a policy: the reserved `default`, a registered
        /// type, or (deprecated) an `instances:` entry. Blank values fall through.
        fn named(value: Option<&str>) -> Option<WorkerSelectionPolicySelection> {
            value
                .map(str::trim)
                .filter(|name| !name.is_empty())
                .map(|name| WorkerSelectionPolicySelection::Named(name.to_owned()))
        }

        fn custom_only(
            selected: Option<WorkerSelectionPolicySelection>,
        ) -> Option<WorkerSelectionPolicySelection> {
            selected.filter(|selection| !selection.is_default())
        }

        let policy_config = self
            .worker_selection_config()
            .map_err(|source| WorkerSelectionPolicyConfigError::Config { source })?;
        let global = selected
            .map_err(|source| WorkerSelectionPolicyConfigError::Environment { source })?
            .and_then(|name| named(Some(&name)));
        let yaml =
            |select: fn(&WorkerSelectionConfig) -> Option<&WorkerSelectionPolicySelection>| {
                policy_config.and_then(select).cloned()
            };
        let aggregated = global
            .clone()
            .or_else(|| yaml(WorkerSelectionConfig::aggregated));
        let prefill = named(self.router_prefill_policy.as_deref())
            .or_else(|| global.clone())
            .or_else(|| yaml(WorkerSelectionConfig::prefill));
        let decode = named(self.router_decode_policy.as_deref())
            .or_else(|| global.clone())
            .or_else(|| yaml(WorkerSelectionConfig::decode));
        let encode = global.or_else(|| yaml(WorkerSelectionConfig::encode));

        Ok(WorkerSelectionPolicySelections {
            aggregated: custom_only(aggregated),
            prefill: custom_only(prefill),
            decode: custom_only(decode),
            encode: custom_only(encode),
        })
    }

    pub fn with_policy_model_name(mut self, model_name: Option<String>) -> Self {
        self.policy_model_name = model_name;
        self
    }

    pub fn configured_policy_profile(
        &self,
    ) -> Result<super::policy_config::PolicyProfile, super::policy_config::RouterPolicyConfigError>
    {
        self.policy_profile(self.policy_model_name.as_deref())
    }

    pub fn validate(&self) -> Result<(), String> {
        self.two_tier.validate()?;
        validate_overlap_score_credit(self.overlap_score_credit)?;
        validate_finite_non_negative(
            "overlap_score_credit_decay",
            self.overlap_score_credit_decay,
        )?;
        validate_finite_non_negative("prefill_load_scale", self.prefill_load_scale)?;
        validate_finite_non_negative(
            "decode_active_request_weight",
            self.decode_active_request_weight,
        )?;
        validate_range(
            "host_cache_hit_weight",
            self.host_cache_hit_weight,
            0.0,
            1.0,
        )?;
        validate_range(
            "disk_cache_hit_weight",
            self.disk_cache_hit_weight,
            0.0,
            1.0,
        )?;
        validate_finite_non_negative("router_temperature", self.router_temperature)?;
        validate_duration_secs("router_ttl_secs", self.router_ttl_secs)?;
        if let Some(value) = self.router_queue_threshold {
            validate_min("router_queue_threshold", value, 0.0)?;
        }
        if self.router_event_threads == 0 {
            return Err("router_event_threads must be at least 1".to_string());
        }
        if let Some(value) = self.shared_cache_multiplier {
            validate_range("shared_cache_multiplier", value, 0.0, 1.0)?;
        }
        if let Some(value) = self.router_predicted_ttl_secs {
            validate_duration_secs("router_predicted_ttl_secs", value)?;
        }
        validate_range(
            "conditional_disagg_eff_isl_ratio_threshold",
            self.conditional_disagg_eff_isl_ratio_threshold,
            0.0,
            1.0,
        )?;
        if let Some(value) = self.conditional_disagg_prefill_busy_threshold {
            validate_min("conditional_disagg_prefill_busy_threshold", value, 0.0)?;
        }
        if let Some(value) = self.conditional_disagg_decode_busy_threshold {
            validate_min("conditional_disagg_decode_busy_threshold", value, 0.0)?;
        }
        validate_kv_router_config(self)
    }

    pub fn router_queue_recheck_interval(&self) -> Duration {
        const DEFAULT_RECHECK_INTERVAL: Duration = Duration::from_secs(60);
        const PREFILL_LOAD_RECHECK_INTERVAL: Duration = Duration::from_millis(100);

        if self.disable_queueing {
            return DEFAULT_RECHECK_INTERVAL;
        }
        // `validate` parses router_policy_config at startup. Preserve the old
        // conservative behavior if this helper is called before validation, but do
        // not treat a worker-selection-only document as a queue policy profile.
        let has_routing_profiles = self.policy_config_cache.get().map_or(
            self.router_policy_config.is_some(),
            super::policy_config::RouterPolicyConfig::has_routing_profiles,
        );
        if self.router_prefill_load_model.is_enabled()
            && (has_routing_profiles || self.router_queue_threshold.is_some())
        {
            return PREFILL_LOAD_RECHECK_INTERVAL;
        }

        DEFAULT_RECHECK_INTERVAL
    }

    pub fn predict_on_route_enabled(&self) -> bool {
        self.router_predicted_ttl_secs.is_some()
    }

    /// Whether the KV index built from this config can retain the block chain
    /// that KV copy sources need: a local, event-driven primary with no
    /// predict-on-route side indexer. Offline replay, which cannot build that
    /// index, relies on this matching `Indexer::supports_kv_transfer_chain_retention`.
    pub fn supports_kv_transfer_chain_retention(&self) -> bool {
        self.use_kv_events && !self.use_remote_indexer && !self.predict_on_route_enabled()
    }

    pub fn queueing_enabled(
        &self,
        model_name: Option<&str>,
    ) -> Result<bool, super::policy_config::RouterPolicyConfigError> {
        Ok(self
            .policy_profile(model_name)?
            .classes()
            .iter()
            .any(super::policy_config::PolicyClassConfig::queueing_enabled))
    }

    pub fn assume_kv_reuse(&self, config_override: Option<&RouterConfigOverride>) -> bool {
        config_override
            .and_then(|cfg| cfg.assume_kv_reuse)
            .unwrap_or(self.router_assume_kv_reuse)
    }

    pub fn track_prefill_tokens(&self, config_override: Option<&RouterConfigOverride>) -> bool {
        config_override
            .and_then(|cfg| cfg.track_prefill_tokens)
            .unwrap_or(self.router_track_prefill_tokens)
    }

    /// Generate non-reusable sequence identities for a known number of full
    /// blocks. Callers that already have compact block metadata can use this
    /// without materializing the original token sequence solely to recover its
    /// length.
    pub fn random_seq_hashes_for_tracking(&self, num_blocks: usize) -> Option<Vec<u64>> {
        if !self.router_track_active_blocks {
            return None;
        }
        Some(random_sequence_hashes(num_blocks))
    }

    /// Compute sequence hashes with a router-initialized tracking-hash context.
    pub fn compute_seq_hashes_for_tracking_with_context(
        &self,
        tracking_hash: &TrackingHashContext,
        scope: TrackingHashScope<'_>,
        tokens: &[u32],
        config_override: Option<&RouterConfigOverride>,
        hash_options: BlockHashOptions<'_>,
        precomputed_block_hashes: Option<&[LocalBlockHash]>,
    ) -> Option<Vec<u64>> {
        assert_eq!(
            tracking_hash.algorithm(),
            self.router_tracking_hash,
            "tracking hash context must match KvRouterConfig"
        );
        if !self.router_track_active_blocks {
            return None;
        }

        let assume_kv_reuse = self.assume_kv_reuse(config_override);
        Some(tracking_hash.compute_sequence_hashes_for_tracking(
            scope,
            tokens,
            hash_options,
            assume_kv_reuse,
            precomputed_block_hashes,
        ))
    }
}

fn random_sequence_hashes(num_blocks: usize) -> Vec<u64> {
    (0..num_blocks).map(|_| fastrand::u64(..)).collect()
}

impl From<&KvRouterConfig> for dynamo_kv_indexer::IndexerConfig {
    fn from(config: &KvRouterConfig) -> Self {
        Self {
            use_kv_events: config.use_kv_events,
            approximate_cache_policy: config.router_approximate_cache_policy,
            predicted_ttl_secs: config.router_predicted_ttl_secs,
            ttl_secs: config.router_ttl_secs,
        }
    }
}

impl From<&KvRouterConfig> for SelectionConfig {
    fn from(config: &KvRouterConfig) -> Self {
        // One builder per `SelectionConfig` field, in declaration order.
        Self::default()
            .with_two_tier(config.two_tier)
            .with_overlap_score_credit(config.overlap_score_credit)
            .with_overlap_score_credit_decay(config.overlap_score_credit_decay)
            .with_prefill_load_scale(config.prefill_load_scale)
            .with_decode_active_request_weight(config.decode_active_request_weight)
            .with_host_cache_hit_weight(config.host_cache_hit_weight)
            .with_disk_cache_hit_weight(config.disk_cache_hit_weight)
            .with_router_temperature(config.router_temperature)
            .with_shared_cache_multiplier(config.shared_cache_multiplier)
            .with_shared_cache_type(config.shared_cache_type)
            .with_conditional_disagg_enabled(config.conditional_disagg_enabled)
    }
}

impl From<&KvRouterConfig> for ConditionalDisaggConfig {
    fn from(config: &KvRouterConfig) -> Self {
        Self {
            enabled: config.conditional_disagg_enabled,
            policy: config.conditional_disagg_policy,
            eff_isl_threshold: config.conditional_disagg_eff_isl_threshold,
            eff_isl_ratio_threshold: config.conditional_disagg_eff_isl_ratio_threshold,
            prefill_busy_threshold: config.conditional_disagg_prefill_busy_threshold,
            decode_busy_threshold: config.conditional_disagg_decode_busy_threshold,
        }
    }
}

impl From<&KvRouterConfig> for dynamo_scheduler::CacheHitWeights {
    fn from(config: &KvRouterConfig) -> Self {
        Self {
            host: config.host_cache_hit_weight,
            disk: config.disk_cache_hit_weight,
        }
    }
}

impl From<&KvRouterConfig> for dynamo_scheduler::RouterConfig {
    /// The kernel's slice of the flat config. Profiles resolve lazily by model name through
    /// the policy file this config loaded, so a bad file surfaces when its first partition
    /// is created, exactly where `policy_profile` fails today.
    fn from(config: &KvRouterConfig) -> Self {
        let source = config.clone();
        Self {
            selection: SelectionConfig::from(config),
            conditional_disagg: ConditionalDisaggConfig::from(config),
            use_kv_events: config.use_kv_events,
            track_prefill_tokens: config.router_track_prefill_tokens,
            assume_kv_reuse: config.router_assume_kv_reuse,
            queue_recheck_interval: config.router_queue_recheck_interval(),
            profiles: std::sync::Arc::new(move |model: Option<&str>| {
                source.policy_profile(model).map_err(|error| {
                    dynamo_scheduler::RouterConfigError::Validation(error.to_string())
                })
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::tracking_hash::tracking_hash_context;
    #[test]
    fn default_thresholds_preserve_the_model_card_wire_format() {
        let mut config = KvRouterConfig::default();
        let defaults = serde_json::to_value(&config).unwrap();
        for key in [
            "cache_threshold",
            "balance_abs_threshold",
            "balance_rel_threshold",
        ] {
            assert!(defaults.get(key).is_none());
        }
        config.two_tier = config.two_tier.with_cache_threshold(0.25);
        let tuned = serde_json::to_value(&config).unwrap();
        assert_eq!(tuned["cache_threshold"], 0.25);
        let restored: KvRouterConfig = serde_json::from_value(tuned).unwrap();
        assert_eq!(restored.two_tier, config.two_tier);
    }

    #[test]
    fn router_settings_override_legacy_values_once_and_preserve_process_fields() {
        let policy_file = tempfile::NamedTempFile::new().unwrap();
        let yaml = include_str!("../../tests/data/router-settings.yaml");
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

        let error =
            try_config_from_values(&[("DYN_ROUTER_PREFILL_LOAD_MODEL", "fast")]).unwrap_err();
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
                "a global override alone marks no role",
                &global_only_config,
                Some("global"),
                Vec::new(),
            ),
            (
                "a global override leaves role-specific selections explicit",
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
        let config: KvRouterConfig =
            serde_json::from_str(r#"{"overlap_score_weight":2.5}"#).unwrap();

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
        let credit_error =
            serde_json::from_str::<KvRouterConfig>(r#"{"overlap_score_credit":-0.1}"#)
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
}
