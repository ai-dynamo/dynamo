// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic traffic profiler computing rate/burstiness, SLA tier mix,
//! org/app skew (HHI + static behavioral priors for `RoutingPolicy::org_lists`),
//! ISL/OSL/reasoning-token quantiles, prefix/session locality, regional
//! distribution, and Jensen-Shannon divergence drift metrics.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::TrafficError;
use crate::record::TrafficRecord;

/// Configuration knobs for [`TrafficProfiler`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TrafficProfilerConfig {
    /// Maximum number of top organizations/applications returned in skew lists.
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    /// Bucket duration in milliseconds for peak RPS and burstiness CV.
    #[serde(default = "default_rps_bucket_ms")]
    pub rps_bucket_ms: u64,
    /// Number of equal-duration time windows for temporal JSD drift calculation.
    #[serde(default = "default_drift_windows")]
    pub drift_windows: usize,
    /// Minimum request count before an org is eligible for static `org_priors`.
    #[serde(default = "default_min_org_requests")]
    pub min_org_requests: u64,
    /// Minimum dominant-behavior share (`0.0..=1.0`) required to include an org
    /// in `org_priors`.
    #[serde(default = "default_prior_dominance_threshold")]
    pub prior_dominance_threshold: f64,
}

fn default_top_k() -> usize {
    10
}

fn default_rps_bucket_ms() -> u64 {
    1_000
}

fn default_drift_windows() -> usize {
    4
}

fn default_min_org_requests() -> u64 {
    5
}

fn default_prior_dominance_threshold() -> f64 {
    0.70
}

impl Default for TrafficProfilerConfig {
    fn default() -> Self {
        Self {
            top_k: default_top_k(),
            rps_bucket_ms: default_rps_bucket_ms(),
            drift_windows: default_drift_windows(),
            min_org_requests: default_min_org_requests(),
            prior_dominance_threshold: default_prior_dominance_threshold(),
        }
    }
}

/// Request arrival rate and burstiness summary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RequestRateProfile {
    pub mean_rps: f64,
    pub peak_rps: f64,
    pub p95_rps: f64,
    /// Coefficient of variation (`stddev / mean`) of per-bucket RPS.
    pub burstiness_cv: f64,
}

/// Summary quantiles for a token distribution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TokenQuantiles {
    pub mean: f64,
    pub p50: f64,
    pub p90: f64,
    pub p95: f64,
    pub p99: f64,
    pub max: u64,
}

/// Per-SLA-tier traffic volume and length summary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TierTrafficSummary {
    pub request_count: u64,
    pub share: f64,
    pub isl_p50: f64,
    pub isl_p95: f64,
    pub osl_p50: f64,
    pub osl_p95: f64,
}

/// Per-region traffic share summary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RegionTrafficSummary {
    pub request_count: u64,
    pub share: f64,
}

/// Prefix reuse and multi-turn session locality statistics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PrefixSessionProfile {
    /// Share of requests with `has_session == true`.
    pub explicit_session_share: f64,
    /// Number of distinct non-null `session_id` values.
    pub unique_sessions: u64,
    /// Average turns per unique session.
    pub mean_turns_per_session: f64,
    /// Fraction of unique sessions having 2 or more turns.
    pub multi_turn_session_share: f64,
    /// Mean effective prefix reuse ratio across all requests.
    pub mean_prefix_reuse: f64,
    /// 90th-percentile effective prefix reuse ratio.
    pub p90_prefix_reuse: f64,
    /// Share of requests with effective prefix reuse >= 0.30.
    pub high_prefix_reuse_share: f64,
    /// Ratio `sum(cached_tokens) / sum(input_tokens)`.
    pub cached_token_ratio: f64,
}

/// Behavioral summary for one org or application in [`EntitySkewProfile`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EntityStats {
    pub id: String,
    pub request_count: u64,
    pub share: f64,
    pub isl_p50: f64,
    pub isl_p95: f64,
    pub osl_p50: f64,
    pub osl_p95: f64,
    pub reasoning_token_share: f64,
    pub mean_prefix_reuse: f64,
    pub session_share: f64,
    /// Dominant behavioral bucket (e.g., `"heavy_reasoning"`,
    /// `"agentic_prefix_heavy"`, `"long_context_prefill"`,
    /// `"interactive_short"`, `"general"`).
    pub dominant_behavior: String,
    /// Share of this entity's requests belonging to `dominant_behavior`.
    pub dominant_behavior_share: f64,
}

/// Concentration and skew summary across orgs or apps.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EntitySkewProfile {
    pub unique_entities: u64,
    /// Herfindahl-Hirschman Index (`sum(share_i^2)` in `(0, 1]`).
    pub hhi: f64,
    /// Combined traffic share of `top_entities`.
    pub top_k_share: f64,
    pub top_entities: Vec<EntityStats>,
}

/// Per-window behavioral mixture used for temporal drift inspection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WindowBehaviorSummary {
    pub window_index: usize,
    pub start_ms: u64,
    pub end_ms: u64,
    pub request_count: u64,
    pub rps: f64,
    pub behavior_shares: BTreeMap<String, f64>,
}

/// Temporal and cross-organization Jensen-Shannon divergence (base-2, `[0, 1]`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DriftProfile {
    /// Mean JSD between consecutive equal-duration time windows.
    pub temporal_jsd_mean: f64,
    /// Max pairwise JSD across all non-empty time windows.
    pub temporal_jsd_max: f64,
    /// Mean pairwise JSD across top-K organizations' behavioral distributions.
    pub cross_org_jsd_mean: f64,
    /// Max pairwise JSD across top-K organizations' behavioral distributions.
    pub cross_org_jsd_max: f64,
    pub window_summaries: Vec<WindowBehaviorSummary>,
}

/// Complete quantitative profile of a traffic trace or live telemetry window.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TrafficProfile {
    pub total_requests: u64,
    pub start_timestamp_ms: u64,
    pub end_timestamp_ms: u64,
    pub duration_secs: f64,
    pub rate: RequestRateProfile,
    pub isl_quantiles: TokenQuantiles,
    pub osl_quantiles: TokenQuantiles,
    pub reasoning_tokens_quantiles: TokenQuantiles,
    pub sla_tiers: BTreeMap<String, TierTrafficSummary>,
    pub regions: BTreeMap<String, RegionTrafficSummary>,
    pub prefix_and_sessions: PrefixSessionProfile,
    pub org_skew: EntitySkewProfile,
    pub app_skew: EntitySkewProfile,
    /// Recommended static org-prior lists keyed by behavioral bucket, ready to
    /// embed into `RoutingPolicy::org_lists` without post-generation peeking.
    pub org_priors: BTreeMap<String, Vec<String>>,
    pub drift: DriftProfile,
}

/// Computes [`TrafficProfile`] summaries over slices of [`TrafficRecord`].
pub struct TrafficProfiler;

impl TrafficProfiler {
    pub fn profile(
        records: &[TrafficRecord],
        config: &TrafficProfilerConfig,
    ) -> Result<TrafficProfile, TrafficError> {
        if config.rps_bucket_ms == 0 {
            return Err(TrafficError::InvalidConfig(
                "TrafficProfilerConfig::rps_bucket_ms must be >= 1".to_owned(),
            ));
        }
        if config.drift_windows == 0 {
            return Err(TrafficError::InvalidConfig(
                "TrafficProfilerConfig::drift_windows must be >= 1".to_owned(),
            ));
        }
        if !config.prior_dominance_threshold.is_finite()
            || !(0.0..=1.0).contains(&config.prior_dominance_threshold)
        {
            return Err(TrafficError::InvalidConfig(
                "TrafficProfilerConfig::prior_dominance_threshold must be within [0.0, 1.0]"
                    .to_owned(),
            ));
        }

        if records.is_empty() {
            return Ok(TrafficProfile::default());
        }

        let total_requests = records.len() as u64;
        let start_timestamp_ms = records.iter().map(|r| r.timestamp_ms).min().unwrap_or(0);
        let end_timestamp_ms = records.iter().map(|r| r.timestamp_ms).max().unwrap_or(0);
        let span_ms = end_timestamp_ms.saturating_sub(start_timestamp_ms);
        let duration_secs = (span_ms as f64 / 1_000.0).max(config.rps_bucket_ms as f64 / 1_000.0);

        // Request rate & burstiness CV across fixed-width buckets.
        let rate = compute_rate_profile(
            records,
            start_timestamp_ms,
            end_timestamp_ms,
            config.rps_bucket_ms,
        );

        // Global ISL / OSL / reasoning quantiles.
        let isl_vals: Vec<u64> = records.iter().map(|r| r.input_tokens).collect();
        let osl_vals: Vec<u64> = records
            .iter()
            .map(|r| r.ground_truth.output_tokens)
            .collect();
        let reasoning_vals: Vec<u64> = records
            .iter()
            .map(|r| r.ground_truth.reasoning_tokens)
            .collect();

        let isl_quantiles = compute_token_quantiles(&isl_vals);
        let osl_quantiles = compute_token_quantiles(&osl_vals);
        let reasoning_tokens_quantiles = compute_token_quantiles(&reasoning_vals);

        // SLA tier breakdown.
        let mut by_tier: BTreeMap<String, Vec<&TrafficRecord>> = BTreeMap::new();
        for rec in records {
            let key = rec
                .sla_tier
                .clone()
                .unwrap_or_else(|| "unspecified".to_owned());
            by_tier.entry(key).or_default().push(rec);
        }
        let mut sla_tiers = BTreeMap::new();
        for (tier, group) in by_tier {
            let isls: Vec<u64> = group.iter().map(|r| r.input_tokens).collect();
            let osls: Vec<u64> = group.iter().map(|r| r.ground_truth.output_tokens).collect();
            let isl_q = compute_token_quantiles(&isls);
            let osl_q = compute_token_quantiles(&osls);
            let count = group.len() as u64;
            sla_tiers.insert(
                tier,
                TierTrafficSummary {
                    request_count: count,
                    share: count as f64 / total_requests as f64,
                    isl_p50: isl_q.p50,
                    isl_p95: isl_q.p95,
                    osl_p50: osl_q.p50,
                    osl_p95: osl_q.p95,
                },
            );
        }

        // Regional breakdown.
        let mut region_counts: BTreeMap<String, u64> = BTreeMap::new();
        for rec in records {
            let key = rec
                .region
                .clone()
                .unwrap_or_else(|| "unspecified".to_owned());
            *region_counts.entry(key).or_insert(0) += 1;
        }
        let regions = region_counts
            .into_iter()
            .map(|(region, count)| {
                (
                    region,
                    RegionTrafficSummary {
                        request_count: count,
                        share: count as f64 / total_requests as f64,
                    },
                )
            })
            .collect();

        // Prefix reuse and session locality.
        let prefix_and_sessions = compute_prefix_session_profile(records);

        // Org & app skew + behavioral priors.
        let (org_skew, org_distributions, org_priors) = compute_entity_skew(
            records,
            |r| r.org_id.as_deref(),
            config.top_k,
            config.min_org_requests,
            config.prior_dominance_threshold,
        );
        let (app_skew, _, _) = compute_entity_skew(
            records,
            |r| r.app_id.as_deref(),
            config.top_k,
            config.min_org_requests,
            config.prior_dominance_threshold,
        );

        // Drift metrics (temporal JSD + cross-org JSD).
        let drift = compute_drift_profile(
            records,
            start_timestamp_ms,
            end_timestamp_ms,
            config.drift_windows,
            &org_distributions,
        );

        Ok(TrafficProfile {
            total_requests,
            start_timestamp_ms,
            end_timestamp_ms,
            duration_secs,
            rate,
            isl_quantiles,
            osl_quantiles,
            reasoning_tokens_quantiles,
            sla_tiers,
            regions,
            prefix_and_sessions,
            org_skew,
            app_skew,
            org_priors,
            drift,
        })
    }
}

/// Computes base-2 Jensen-Shannon divergence between two discrete probability
/// distributions over string keys, bounded in `[0.0, 1.0]`.
pub fn jensen_shannon_divergence(p: &BTreeMap<String, f64>, q: &BTreeMap<String, f64>) -> f64 {
    let mut keys = std::collections::BTreeSet::new();
    keys.extend(p.keys().cloned());
    keys.extend(q.keys().cloned());
    if keys.is_empty() {
        return 0.0;
    }

    let mut jsd = 0.0;
    for key in keys {
        let pv = p.get(&key).copied().unwrap_or(0.0).max(0.0);
        let qv = q.get(&key).copied().unwrap_or(0.0).max(0.0);
        let m = 0.5 * (pv + qv);
        if m <= 0.0 {
            continue;
        }
        if pv > 0.0 {
            jsd += 0.5 * pv * (pv / m).log2();
        }
        if qv > 0.0 {
            jsd += 0.5 * qv * (qv / m).log2();
        }
    }
    jsd.clamp(0.0, 1.0)
}

fn effective_prefix_reuse(rec: &TrafficRecord) -> f64 {
    if let Some(ratio) = rec.prefix_reuse
        && ratio.is_finite()
    {
        return ratio.clamp(0.0, 1.0);
    }
    if rec.input_tokens == 0 {
        return 0.0;
    }
    (rec.ground_truth.cached_tokens as f64 / rec.input_tokens as f64).clamp(0.0, 1.0)
}

fn classify_behavior(rec: &TrafficRecord) -> &'static str {
    let reuse = effective_prefix_reuse(rec);
    if rec.ground_truth.reasoning_tokens >= 256
        || (rec.ground_truth.output_tokens >= 1024 && reuse < 0.25)
    {
        "heavy_reasoning"
    } else if reuse >= 0.35 || (rec.has_session && reuse >= 0.20) {
        "agentic_prefix_heavy"
    } else if rec.input_tokens >= 8192 && rec.ground_truth.output_tokens < 512 {
        "long_context_prefill"
    } else if rec.input_tokens <= 4096 && rec.ground_truth.output_tokens <= 512 {
        "interactive_short"
    } else {
        "general"
    }
}

fn compute_rate_profile(
    records: &[TrafficRecord],
    start_ms: u64,
    end_ms: u64,
    bucket_ms: u64,
) -> RequestRateProfile {
    let span_ms = end_ms.saturating_sub(start_ms);
    let num_buckets = ((span_ms / bucket_ms) + 1) as usize;
    let bucket_secs = bucket_ms as f64 / 1_000.0;

    let mut counts = vec![0u64; num_buckets];
    for rec in records {
        let idx = ((rec.timestamp_ms.saturating_sub(start_ms)) / bucket_ms) as usize;
        if let Some(slot) = counts.get_mut(idx) {
            *slot += 1;
        }
    }

    let rps_values: Vec<f64> = counts.iter().map(|&c| c as f64 / bucket_secs).collect();
    let mean_rps = rps_values.iter().sum::<f64>() / rps_values.len() as f64;
    let peak_rps = rps_values.iter().copied().fold(0.0_f64, |a, b| a.max(b));
    let p95_rps = quantile_f64(&rps_values, 0.95);
    let variance = rps_values
        .iter()
        .map(|&v| {
            let d = v - mean_rps;
            d * d
        })
        .sum::<f64>()
        / rps_values.len() as f64;
    let burstiness_cv = if mean_rps > 0.0 {
        variance.sqrt() / mean_rps
    } else {
        0.0
    };

    RequestRateProfile {
        mean_rps,
        peak_rps,
        p95_rps,
        burstiness_cv,
    }
}

fn compute_token_quantiles(values: &[u64]) -> TokenQuantiles {
    if values.is_empty() {
        return TokenQuantiles::default();
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let sum: u128 = sorted.iter().map(|&v| u128::from(v)).sum();
    let mean = sum as f64 / sorted.len() as f64;
    let max = *sorted.last().unwrap_or(&0);
    TokenQuantiles {
        mean,
        p50: quantile_sorted_u64(&sorted, 0.50),
        p90: quantile_sorted_u64(&sorted, 0.90),
        p95: quantile_sorted_u64(&sorted, 0.95),
        p99: quantile_sorted_u64(&sorted, 0.99),
        max,
    }
}

fn quantile_sorted_u64(sorted: &[u64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0] as f64;
    }
    let pos = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] as f64 * (1.0 - frac) + sorted[hi] as f64 * frac
}

fn quantile_f64(values: &[f64], q: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return 0.0;
    }
    sorted.sort_by(f64::total_cmp);
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn compute_prefix_session_profile(records: &[TrafficRecord]) -> PrefixSessionProfile {
    let total = records.len() as f64;
    let mut explicit_sessions = 0u64;
    let mut session_turns: BTreeMap<&str, u64> = BTreeMap::new();
    let mut reuse_vals = Vec::with_capacity(records.len());
    let mut high_reuse_count = 0u64;
    let mut total_input_tokens = 0u128;
    let mut total_cached_tokens = 0u128;

    for rec in records {
        if rec.has_session || rec.session_id.is_some() {
            explicit_sessions += 1;
        }
        if let Some(sid) = rec.session_id.as_deref() {
            *session_turns.entry(sid).or_insert(0) += 1;
        }
        let reuse = effective_prefix_reuse(rec);
        if reuse >= 0.30 {
            high_reuse_count += 1;
        }
        reuse_vals.push(reuse);
        total_input_tokens += u128::from(rec.input_tokens);
        total_cached_tokens += u128::from(rec.ground_truth.cached_tokens);
    }

    let unique_sessions = session_turns.len() as u64;
    let mean_turns_per_session = if unique_sessions > 0 {
        session_turns.values().sum::<u64>() as f64 / unique_sessions as f64
    } else {
        0.0
    };
    let multi_turn_sessions = session_turns.values().filter(|&&c| c >= 2).count() as u64;
    let multi_turn_session_share = if unique_sessions > 0 {
        multi_turn_sessions as f64 / unique_sessions as f64
    } else {
        0.0
    };
    let mean_prefix_reuse = reuse_vals.iter().sum::<f64>() / total;
    let p90_prefix_reuse = quantile_f64(&reuse_vals, 0.90);
    let cached_token_ratio = if total_input_tokens > 0 {
        (total_cached_tokens as f64 / total_input_tokens as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };

    PrefixSessionProfile {
        explicit_session_share: explicit_sessions as f64 / total,
        unique_sessions,
        mean_turns_per_session,
        multi_turn_session_share,
        mean_prefix_reuse,
        p90_prefix_reuse,
        high_prefix_reuse_share: high_reuse_count as f64 / total,
        cached_token_ratio,
    }
}

type EntityDistributionList = Vec<BTreeMap<String, f64>>;

fn compute_entity_skew<'a, F>(
    records: &'a [TrafficRecord],
    extractor: F,
    top_k: usize,
    min_prior_requests: u64,
    dominance_threshold: f64,
) -> (
    EntitySkewProfile,
    EntityDistributionList,
    BTreeMap<String, Vec<String>>,
)
where
    F: Fn(&'a TrafficRecord) -> Option<&'a str>,
{
    let total = records.len() as f64;
    let mut groups: BTreeMap<String, Vec<&'a TrafficRecord>> = BTreeMap::new();
    for rec in records {
        if let Some(id) = extractor(rec) {
            groups.entry(id.to_owned()).or_default().push(rec);
        }
    }

    let unique_entities = groups.len() as u64;
    let mut hhi = 0.0;
    let mut stats_with_dist: Vec<(EntityStats, BTreeMap<String, f64>)> =
        Vec::with_capacity(groups.len());
    let mut priors: BTreeMap<String, Vec<String>> = BTreeMap::new();

    for (id, group) in groups {
        let count = group.len() as u64;
        let share = count as f64 / total;
        hhi += share * share;

        let isls: Vec<u64> = group.iter().map(|r| r.input_tokens).collect();
        let osls: Vec<u64> = group.iter().map(|r| r.ground_truth.output_tokens).collect();
        let isl_q = compute_token_quantiles(&isls);
        let osl_q = compute_token_quantiles(&osls);

        let total_osl: u128 = group
            .iter()
            .map(|r| u128::from(r.ground_truth.output_tokens))
            .sum();
        let total_reasoning: u128 = group
            .iter()
            .map(|r| u128::from(r.ground_truth.reasoning_tokens))
            .sum();
        let reasoning_token_share = if total_osl > 0 {
            (total_reasoning as f64 / total_osl as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mean_prefix_reuse =
            group.iter().map(|r| effective_prefix_reuse(r)).sum::<f64>() / count as f64;
        let session_share = group
            .iter()
            .filter(|r| r.has_session || r.session_id.is_some())
            .count() as f64
            / count as f64;

        let mut behavior_counts: BTreeMap<String, u64> = BTreeMap::new();
        for rec in &group {
            *behavior_counts
                .entry(classify_behavior(rec).to_owned())
                .or_insert(0) += 1;
        }
        let behavior_dist: BTreeMap<String, f64> = behavior_counts
            .iter()
            .map(|(k, &v)| (k.clone(), v as f64 / count as f64))
            .collect();

        let (dominant_behavior, dominant_behavior_share) = behavior_dist
            .iter()
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(a.0)))
            .map(|(k, &v)| (k.clone(), v))
            .unwrap_or_else(|| ("general".to_owned(), 0.0));

        if count >= min_prior_requests && dominant_behavior_share >= dominance_threshold {
            priors
                .entry(dominant_behavior.clone())
                .or_default()
                .push(id.clone());
        }

        stats_with_dist.push((
            EntityStats {
                id,
                request_count: count,
                share,
                isl_p50: isl_q.p50,
                isl_p95: isl_q.p95,
                osl_p50: osl_q.p50,
                osl_p95: osl_q.p95,
                reasoning_token_share,
                mean_prefix_reuse,
                session_share,
                dominant_behavior,
                dominant_behavior_share,
            },
            behavior_dist,
        ));
    }

    stats_with_dist.sort_by(|a, b| {
        b.0.request_count
            .cmp(&a.0.request_count)
            .then_with(|| a.0.id.cmp(&b.0.id))
    });
    for list in priors.values_mut() {
        list.sort();
    }

    let top_slice = stats_with_dist.into_iter().take(top_k).collect::<Vec<_>>();
    let top_k_share = top_slice.iter().map(|(s, _)| s.share).sum();
    let top_distributions = top_slice.iter().map(|(_, d)| d.clone()).collect();
    let top_entities = top_slice.into_iter().map(|(s, _)| s).collect();

    (
        EntitySkewProfile {
            unique_entities,
            hhi,
            top_k_share,
            top_entities,
        },
        top_distributions,
        priors,
    )
}

fn compute_drift_profile(
    records: &[TrafficRecord],
    start_ms: u64,
    end_ms: u64,
    num_windows: usize,
    top_org_distributions: &[BTreeMap<String, f64>],
) -> DriftProfile {
    let span_ms = end_ms.saturating_sub(start_ms).max(1);
    let window_width = (span_ms as f64 / num_windows as f64).max(1.0);

    let mut buckets: Vec<Vec<&TrafficRecord>> = vec![Vec::new(); num_windows];
    for rec in records {
        let offset = rec.timestamp_ms.saturating_sub(start_ms) as f64;
        let idx = ((offset / window_width).floor() as usize).min(num_windows - 1);
        buckets[idx].push(rec);
    }

    let mut window_summaries = Vec::with_capacity(num_windows);
    let mut non_empty_dists: Vec<BTreeMap<String, f64>> = Vec::new();

    for (idx, group) in buckets.into_iter().enumerate() {
        let w_start = start_ms + (idx as f64 * window_width).floor() as u64;
        let w_end = if idx + 1 == num_windows {
            end_ms
        } else {
            start_ms + ((idx + 1) as f64 * window_width).floor() as u64
        };
        let count = group.len() as u64;
        let dur_secs = ((w_end.saturating_sub(w_start)) as f64 / 1_000.0).max(0.001);
        let mut counts: BTreeMap<String, u64> = BTreeMap::new();
        for rec in &group {
            *counts.entry(classify_behavior(rec).to_owned()).or_insert(0) += 1;
        }
        let shares: BTreeMap<String, f64> = if count > 0 {
            counts
                .into_iter()
                .map(|(k, v)| (k, v as f64 / count as f64))
                .collect()
        } else {
            BTreeMap::new()
        };
        if count > 0 {
            non_empty_dists.push(shares.clone());
        }
        window_summaries.push(WindowBehaviorSummary {
            window_index: idx,
            start_ms: w_start,
            end_ms: w_end,
            request_count: count,
            rps: count as f64 / dur_secs,
            behavior_shares: shares,
        });
    }

    let (temporal_jsd_mean, temporal_jsd_max) = if non_empty_dists.len() >= 2 {
        let mut adj_sum = 0.0;
        for pair in non_empty_dists.windows(2) {
            adj_sum += jensen_shannon_divergence(&pair[0], &pair[1]);
        }
        let mean = adj_sum / (non_empty_dists.len() - 1) as f64;
        let mut max_pair = 0.0_f64;
        for i in 0..non_empty_dists.len() {
            for j in (i + 1)..non_empty_dists.len() {
                max_pair = max_pair.max(jensen_shannon_divergence(
                    &non_empty_dists[i],
                    &non_empty_dists[j],
                ));
            }
        }
        (mean, max_pair)
    } else {
        (0.0, 0.0)
    };

    let (cross_org_jsd_mean, cross_org_jsd_max) = pairwise_jsd_stats(top_org_distributions);

    DriftProfile {
        temporal_jsd_mean,
        temporal_jsd_max,
        cross_org_jsd_mean,
        cross_org_jsd_max,
        window_summaries,
    }
}

fn pairwise_jsd_stats(distributions: &[BTreeMap<String, f64>]) -> (f64, f64) {
    if distributions.len() < 2 {
        return (0.0, 0.0);
    }
    let mut sum = 0.0;
    let mut max_val = 0.0_f64;
    let mut pairs = 0u64;
    for i in 0..distributions.len() {
        for j in (i + 1)..distributions.len() {
            let d = jensen_shannon_divergence(&distributions[i], &distributions[j]);
            sum += d;
            max_val = max_val.max(d);
            pairs += 1;
        }
    }
    (sum / pairs as f64, max_val)
}
