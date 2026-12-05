// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic, open-source synthetic multi-regime inference trace generator.
//!
//! Models realistic heterogeneous LLM serving regimes (interactive chat, heavy
//! reasoning, agentic multi-turn prefix loops, long-context cold-prefill batch
//! jobs, and bursty spillover tenants), regional skew, and configurable diurnal
//! and regime drift for rolling-window train/test evaluation.

use std::collections::BTreeMap;
use std::f64::consts::TAU;
use std::path::Path;

use gp_schema::ParamValue;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::TrafficError;
use crate::record::{GroundTruthExecution, TrafficRecord, write_jsonl, write_parquet};

/// Relative traffic shares across the five synthetic serving regimes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RegimeMix {
    pub interactive_chat: f64,
    pub heavy_reasoning: f64,
    pub agentic_loop: f64,
    pub long_context_batch: f64,
    pub bursty_tenant: f64,
}

impl Default for RegimeMix {
    fn default() -> Self {
        Self {
            interactive_chat: 0.35,
            heavy_reasoning: 0.20,
            agentic_loop: 0.25,
            long_context_batch: 0.12,
            bursty_tenant: 0.08,
        }
    }
}

impl RegimeMix {
    fn total(&self) -> f64 {
        self.interactive_chat
            + self.heavy_reasoning
            + self.agentic_loop
            + self.long_context_batch
            + self.bursty_tenant
    }

    fn validate(&self) -> Result<(), TrafficError> {
        for (name, v) in [
            ("interactive_chat", self.interactive_chat),
            ("heavy_reasoning", self.heavy_reasoning),
            ("agentic_loop", self.agentic_loop),
            ("long_context_batch", self.long_context_batch),
            ("bursty_tenant", self.bursty_tenant),
        ] {
            if !v.is_finite() || v < 0.0 {
                return Err(TrafficError::InvalidConfig(format!(
                    "RegimeMix::{name} must be finite and >= 0.0"
                )));
            }
        }
        if self.total() <= 0.0 {
            return Err(TrafficError::InvalidConfig(
                "RegimeMix weights must sum to > 0.0".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Configuration for deterministic multi-regime synthetic trace generation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SyntheticWorkloadConfig {
    /// Deterministic PRNG seed (`ChaCha8Rng`).
    pub seed: u64,
    /// Target model identifier written to every generated record.
    #[serde(default = "default_model")]
    pub model: String,
    /// Starting epoch timestamp in milliseconds.
    #[serde(default = "default_start_timestamp_ms")]
    pub start_timestamp_ms: u64,
    /// Total trace duration in seconds (`>= 1`).
    #[serde(default = "default_duration_secs")]
    pub duration_secs: u64,
    /// Total number of requests to generate (`>= 1`).
    #[serde(default = "default_num_requests")]
    pub num_requests: usize,
    /// Baseline regime mixture weights at the start of the trace.
    #[serde(default)]
    pub regime_mix: RegimeMix,
    /// Regional arrival weights (e.g., `us-east: 0.55, us-west: 0.30, eu-central: 0.15`).
    #[serde(default = "default_region_weights")]
    pub region_weights: BTreeMap<String, f64>,
    /// Diurnal arrival-rate modulation amplitude (`0.0..=0.9`).
    #[serde(default = "default_diurnal_amplitude")]
    pub diurnal_amplitude: f64,
    /// Progressive regime-drift strength across the trace (`0.0..=1.0`). When
    /// `> 0.0`, later windows shift share from `interactive_chat` into
    /// `agentic_loop` and `heavy_reasoning` to test rolling-window generalization.
    #[serde(default = "default_regime_drift_strength")]
    pub regime_drift_strength: f64,
}

fn default_model() -> String {
    "meta-llama/Llama-3.3-70B-Instruct".to_owned()
}

fn default_start_timestamp_ms() -> u64 {
    1_765_000_000_000
}

fn default_duration_secs() -> u64 {
    300
}

fn default_num_requests() -> usize {
    1_000
}

fn default_region_weights() -> BTreeMap<String, f64> {
    BTreeMap::from([
        ("us-east".to_owned(), 0.55),
        ("us-west".to_owned(), 0.30),
        ("eu-central".to_owned(), 0.15),
    ])
}

fn default_diurnal_amplitude() -> f64 {
    0.35
}

fn default_regime_drift_strength() -> f64 {
    0.25
}

impl Default for SyntheticWorkloadConfig {
    fn default() -> Self {
        Self {
            seed: 42,
            model: default_model(),
            start_timestamp_ms: default_start_timestamp_ms(),
            duration_secs: default_duration_secs(),
            num_requests: default_num_requests(),
            regime_mix: RegimeMix::default(),
            region_weights: default_region_weights(),
            diurnal_amplitude: default_diurnal_amplitude(),
            regime_drift_strength: default_regime_drift_strength(),
        }
    }
}

impl SyntheticWorkloadConfig {
    pub fn validate(&self) -> Result<(), TrafficError> {
        if self.duration_secs == 0 {
            return Err(TrafficError::InvalidConfig(
                "duration_secs must be >= 1".to_owned(),
            ));
        }
        if self.num_requests == 0 {
            return Err(TrafficError::InvalidConfig(
                "num_requests must be >= 1".to_owned(),
            ));
        }
        if self.model.trim().is_empty() {
            return Err(TrafficError::InvalidConfig(
                "model must be non-empty".to_owned(),
            ));
        }
        self.regime_mix.validate()?;
        if self.region_weights.is_empty()
            || self
                .region_weights
                .values()
                .any(|w| !w.is_finite() || *w < 0.0)
            || self.region_weights.values().sum::<f64>() <= 0.0
        {
            return Err(TrafficError::InvalidConfig(
                "region_weights must be non-empty with finite non-negative weights summing > 0.0"
                    .to_owned(),
            ));
        }
        if !self.diurnal_amplitude.is_finite() || !(0.0..=0.9).contains(&self.diurnal_amplitude) {
            return Err(TrafficError::InvalidConfig(
                "diurnal_amplitude must be within [0.0, 0.9]".to_owned(),
            ));
        }
        if !self.regime_drift_strength.is_finite()
            || !(0.0..=1.0).contains(&self.regime_drift_strength)
        {
            return Err(TrafficError::InvalidConfig(
                "regime_drift_strength must be within [0.0, 1.0]".to_owned(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
enum Regime {
    InteractiveChat,
    HeavyReasoning,
    AgenticLoop,
    LongContextBatch,
    BurstyTenant,
}

struct AgenticSessionState {
    session_id: String,
    org_id: String,
    app_id: String,
    region: String,
    prefix_hash: String,
    base_tokens: u64,
    turn_index: u32,
    max_turns: u32,
}

/// Seeded deterministic synthetic multi-regime trace generator.
pub struct SyntheticTraceGenerator;

impl SyntheticTraceGenerator {
    /// Generates a deterministic sequence of [`TrafficRecord`]s sorted by
    /// `(timestamp_ms, request_id)`.
    pub fn generate(config: &SyntheticWorkloadConfig) -> Result<Vec<TrafficRecord>, TrafficError> {
        config.validate()?;
        let mut rng = ChaCha8Rng::seed_from_u64(config.seed);

        let duration_ms = config.duration_secs.saturating_mul(1_000);
        let region_cdf = build_cdf(config.region_weights.iter().map(|(k, &v)| (k.as_str(), v)));

        let mut records = Vec::with_capacity(config.num_requests);
        let mut active_sessions: Vec<AgenticSessionState> = Vec::new();
        let mut next_session_seq = 0u64;

        // Concentrate bursty tenant traffic into 3 short burst windows to create
        // realistic burstiness CV and spillover pressure.
        let burst_centers = [
            duration_ms / 5,
            duration_ms / 2,
            (duration_ms.saturating_mul(4)) / 5,
        ];
        let burst_half_width = (duration_ms / 40).max(500);

        for i in 0..config.num_requests {
            let progress = sample_diurnal_progress(&mut rng, config.diurnal_amplitude);
            let mut ts_offset = (progress * duration_ms as f64).round() as u64;
            ts_offset = ts_offset.min(duration_ms);

            let regime = sample_regime(
                &mut rng,
                &config.regime_mix,
                progress,
                config.regime_drift_strength,
            );
            if matches!(regime, Regime::BurstyTenant) {
                let center = burst_centers[rng.random_range(0..burst_centers.len())];
                let jitter = rng.random_range(0..=(burst_half_width * 2));
                ts_offset = center
                    .saturating_add(jitter)
                    .saturating_sub(burst_half_width)
                    .min(duration_ms);
            }

            let timestamp_ms = config.start_timestamp_ms.saturating_add(ts_offset);
            let request_id = format!("syn-{}-{i:06}", config.seed);
            let region = pick_from_cdf(&mut rng, &region_cdf).to_owned();

            let record = match regime {
                Regime::InteractiveChat => build_interactive_chat(
                    &mut rng,
                    timestamp_ms,
                    request_id,
                    &config.model,
                    region,
                ),
                Regime::HeavyReasoning => {
                    build_heavy_reasoning(&mut rng, timestamp_ms, request_id, &config.model, region)
                }
                Regime::AgenticLoop => build_agentic_loop(
                    &mut rng,
                    timestamp_ms,
                    request_id,
                    &config.model,
                    region,
                    &mut active_sessions,
                    &mut next_session_seq,
                ),
                Regime::LongContextBatch => build_long_context_batch(
                    &mut rng,
                    timestamp_ms,
                    request_id,
                    &config.model,
                    region,
                ),
                Regime::BurstyTenant => {
                    build_bursty_tenant(&mut rng, timestamp_ms, request_id, &config.model, region)
                }
            };
            records.push(record);
        }

        records.sort_by(|a, b| {
            a.timestamp_ms
                .cmp(&b.timestamp_ms)
                .then_with(|| a.request_id.cmp(&b.request_id))
        });

        Ok(records)
    }

    /// Generates synthetic records and writes them to a Parquet file.
    pub fn generate_parquet(
        config: &SyntheticWorkloadConfig,
        path: impl AsRef<Path>,
    ) -> Result<Vec<TrafficRecord>, TrafficError> {
        let records = Self::generate(config)?;
        write_parquet(path, &records)?;
        Ok(records)
    }

    /// Generates synthetic records and writes them to a JSONL file.
    pub fn generate_jsonl(
        config: &SyntheticWorkloadConfig,
        path: impl AsRef<Path>,
    ) -> Result<Vec<TrafficRecord>, TrafficError> {
        let records = Self::generate(config)?;
        write_jsonl(path, &records)?;
        Ok(records)
    }
}

fn sample_diurnal_progress(rng: &mut ChaCha8Rng, amplitude: f64) -> f64 {
    if amplitude <= 0.0 {
        return rng.random::<f64>();
    }
    // Rejection sampling against density f(t) = 1 + A * sin(2 * pi * t).
    let max_density = 1.0 + amplitude;
    loop {
        let t = rng.random::<f64>();
        let density = 1.0 + amplitude * (TAU * t).sin();
        if rng.random::<f64>() * max_density <= density {
            return t;
        }
    }
}

fn sample_regime(
    rng: &mut ChaCha8Rng,
    base: &RegimeMix,
    progress: f64,
    drift_strength: f64,
) -> Regime {
    let shift = drift_strength * progress;
    let w_chat = (base.interactive_chat * (1.0 - 0.6 * shift)).max(0.0);
    let w_reason = base.heavy_reasoning * (1.0 + 0.8 * shift);
    let w_agent = base.agentic_loop * (1.0 + 1.0 * shift);
    let w_batch = base.long_context_batch;
    let w_burst = base.bursty_tenant;
    let total = w_chat + w_reason + w_agent + w_batch + w_burst;

    let mut draw = rng.random::<f64>() * total;
    for (regime, weight) in [
        (Regime::InteractiveChat, w_chat),
        (Regime::HeavyReasoning, w_reason),
        (Regime::AgenticLoop, w_agent),
        (Regime::LongContextBatch, w_batch),
        (Regime::BurstyTenant, w_burst),
    ] {
        if draw <= weight {
            return regime;
        }
        draw -= weight;
    }
    Regime::InteractiveChat
}

fn build_cdf<'a>(items: impl Iterator<Item = (&'a str, f64)>) -> Vec<(&'a str, f64)> {
    let raw: Vec<(&'a str, f64)> = items.collect();
    let sum: f64 = raw.iter().map(|(_, w)| *w).sum();
    let mut acc = 0.0;
    raw.into_iter()
        .map(|(k, w)| {
            acc += w / sum;
            (k, acc)
        })
        .collect()
}

fn pick_from_cdf<'a>(rng: &mut ChaCha8Rng, cdf: &[(&'a str, f64)]) -> &'a str {
    let draw = rng.random::<f64>();
    for &(label, threshold) in cdf {
        if draw <= threshold {
            return label;
        }
    }
    cdf.last().map(|(label, _)| *label).unwrap_or("us-east")
}

fn build_interactive_chat(
    rng: &mut ChaCha8Rng,
    timestamp_ms: u64,
    request_id: String,
    model: &str,
    region: String,
) -> TrafficRecord {
    let org_idx = rng.random_range(1..=4);
    let input_tokens = rng.random_range(128..=2048);
    let output_tokens = rng.random_range(48..=320);
    let max_tokens = Some(rng.random_range(512..=1024));
    let prefix_reuse = round4(rng.random_range(0.0..=0.12));
    let cached_tokens = (input_tokens as f64 * prefix_reuse).round() as u64;
    let sla_tier = if rng.random_bool(0.65) {
        "realtime"
    } else {
        "interactive"
    };

    TrafficRecord {
        timestamp_ms,
        request_id,
        model: model.to_owned(),
        org_id: Some(format!("org-chat-{org_idx}")),
        app_id: Some("web-assistant".to_owned()),
        region: Some(region),
        sla_tier: Some(sla_tier.to_owned()),
        input_tokens,
        max_tokens,
        stream: true,
        has_session: false,
        session_id: None,
        prefix_reuse: Some(prefix_reuse),
        prefix_hash: None,
        request_params: BTreeMap::from([("temperature".to_owned(), ParamValue::Float(0.7))]),
        ground_truth: GroundTruthExecution {
            output_tokens,
            reasoning_tokens: 0,
            cached_tokens,
            regime_label: Some("interactive_chat".to_owned()),
        },
    }
}

fn build_heavy_reasoning(
    rng: &mut ChaCha8Rng,
    timestamp_ms: u64,
    request_id: String,
    model: &str,
    region: String,
) -> TrafficRecord {
    // Skewed toward two primary heavy-reasoning orgs so static org priors work.
    let org_id = if rng.random_bool(0.75) {
        "org-reasoning-1"
    } else {
        "org-reasoning-2"
    };
    let input_tokens = rng.random_range(512..=3072);
    let reasoning_tokens = rng.random_range(900..=3000);
    let visible_tokens = rng.random_range(200..=800);
    let output_tokens = reasoning_tokens + visible_tokens;
    let max_tokens = Some(8192);
    let prefix_reuse = round4(rng.random_range(0.0..=0.06));
    let cached_tokens = (input_tokens as f64 * prefix_reuse).round() as u64;

    TrafficRecord {
        timestamp_ms,
        request_id,
        model: model.to_owned(),
        org_id: Some(org_id.to_owned()),
        app_id: Some("reasoning-workbench".to_owned()),
        region: Some(region),
        sla_tier: Some("interactive".to_owned()),
        input_tokens,
        max_tokens,
        stream: true,
        has_session: false,
        session_id: None,
        prefix_reuse: Some(prefix_reuse),
        prefix_hash: None,
        request_params: BTreeMap::from([
            (
                "reasoning_effort".to_owned(),
                ParamValue::String("high".to_owned()),
            ),
            ("temperature".to_owned(), ParamValue::Float(0.2)),
        ]),
        ground_truth: GroundTruthExecution {
            output_tokens,
            reasoning_tokens,
            cached_tokens,
            regime_label: Some("heavy_reasoning".to_owned()),
        },
    }
}

fn build_agentic_loop(
    rng: &mut ChaCha8Rng,
    timestamp_ms: u64,
    request_id: String,
    model: &str,
    region: String,
    active_sessions: &mut Vec<AgenticSessionState>,
    next_session_seq: &mut u64,
) -> TrafficRecord {
    let reuse_existing = !active_sessions.is_empty() && rng.random_bool(0.78);
    let session = if reuse_existing {
        let idx = rng.random_range(0..active_sessions.len());
        let mut s = active_sessions.swap_remove(idx);
        s.turn_index += 1;
        s
    } else {
        *next_session_seq += 1;
        let seq = *next_session_seq;
        let org_id = if rng.random_bool(0.70) {
            "org-agentic-1".to_owned()
        } else {
            "org-agentic-2".to_owned()
        };
        let app_id = if rng.random_bool(0.65) {
            "code-agent".to_owned()
        } else {
            "workflow-agent".to_owned()
        };
        AgenticSessionState {
            session_id: format!("sess-{seq:05}"),
            org_id,
            app_id,
            region,
            prefix_hash: format!("pfx-{seq:05}"),
            base_tokens: rng.random_range(2048..=6144),
            turn_index: 0,
            max_turns: rng.random_range(4..=10),
        }
    };

    let delta_tokens = rng.random_range(384..=1280);
    let input_tokens = session.base_tokens + u64::from(session.turn_index) * delta_tokens;
    let prefix_reuse = round4(if session.turn_index == 0 {
        rng.random_range(0.35..=0.55)
    } else {
        rng.random_range(0.65..=0.92)
    });
    let cached_tokens = (input_tokens as f64 * prefix_reuse).round() as u64;
    let output_tokens = rng.random_range(128..=512);
    // Most agentic turns carry an explicit session header; a minority are
    // hidden multi-turn turns identifiable by prefix_hash + high prefix_reuse.
    let explicit_session = rng.random_bool(0.75);

    let record = TrafficRecord {
        timestamp_ms,
        request_id,
        model: model.to_owned(),
        org_id: Some(session.org_id.clone()),
        app_id: Some(session.app_id.clone()),
        region: Some(session.region.clone()),
        sla_tier: Some("interactive".to_owned()),
        input_tokens,
        max_tokens: Some(2048),
        stream: true,
        has_session: explicit_session,
        session_id: if explicit_session {
            Some(session.session_id.clone())
        } else {
            None
        },
        prefix_reuse: Some(prefix_reuse),
        prefix_hash: Some(session.prefix_hash.clone()),
        request_params: BTreeMap::from([
            (
                "tool_choice".to_owned(),
                ParamValue::String("auto".to_owned()),
            ),
            ("temperature".to_owned(), ParamValue::Float(0.1)),
        ]),
        ground_truth: GroundTruthExecution {
            output_tokens,
            reasoning_tokens: 0,
            cached_tokens,
            regime_label: Some("agentic_loop".to_owned()),
        },
    };

    if session.turn_index + 1 < session.max_turns && active_sessions.len() < 64 {
        active_sessions.push(session);
    }

    record
}

fn build_long_context_batch(
    rng: &mut ChaCha8Rng,
    timestamp_ms: u64,
    request_id: String,
    model: &str,
    region: String,
) -> TrafficRecord {
    let org_id = if rng.random_bool(0.80) {
        "org-batch-1"
    } else {
        "org-batch-2"
    };
    let input_tokens = rng.random_range(12_288..=49_152);
    let output_tokens = rng.random_range(96..=448);
    let prefix_reuse = round4(rng.random_range(0.0..=0.04));
    let cached_tokens = (input_tokens as f64 * prefix_reuse).round() as u64;

    TrafficRecord {
        timestamp_ms,
        request_id,
        model: model.to_owned(),
        org_id: Some(org_id.to_owned()),
        app_id: Some("doc-summarizer".to_owned()),
        region: Some(region),
        sla_tier: Some("batch".to_owned()),
        input_tokens,
        max_tokens: Some(1024),
        stream: false,
        has_session: false,
        session_id: None,
        prefix_reuse: Some(prefix_reuse),
        prefix_hash: None,
        request_params: BTreeMap::from([(
            "service_tier".to_owned(),
            ParamValue::String("flex".to_owned()),
        )]),
        ground_truth: GroundTruthExecution {
            output_tokens,
            reasoning_tokens: 0,
            cached_tokens,
            regime_label: Some("long_context_batch".to_owned()),
        },
    }
}

fn build_bursty_tenant(
    rng: &mut ChaCha8Rng,
    timestamp_ms: u64,
    request_id: String,
    model: &str,
    region: String,
) -> TrafficRecord {
    let input_tokens = rng.random_range(512..=4096);
    let output_tokens = rng.random_range(128..=640);
    let prefix_reuse = round4(rng.random_range(0.0..=0.15));
    let cached_tokens = (input_tokens as f64 * prefix_reuse).round() as u64;

    TrafficRecord {
        timestamp_ms,
        request_id,
        model: model.to_owned(),
        org_id: Some("org-burst-1".to_owned()),
        app_id: Some("realtime-alerts".to_owned()),
        region: Some(region),
        sla_tier: Some("realtime".to_owned()),
        input_tokens,
        max_tokens: Some(1024),
        stream: true,
        has_session: false,
        session_id: None,
        prefix_reuse: Some(prefix_reuse),
        prefix_hash: None,
        request_params: BTreeMap::from([(
            "service_tier".to_owned(),
            ParamValue::String("priority".to_owned()),
        )]),
        ground_truth: GroundTruthExecution {
            output_tokens,
            reasoning_tokens: 0,
            cached_tokens,
            regime_label: Some("bursty_tenant".to_owned()),
        },
    }
}

fn round4(value: f64) -> f64 {
    (value * 10_000.0).round() / 10_000.0
}
