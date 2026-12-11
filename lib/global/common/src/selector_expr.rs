// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unified Global Router Selector Expression Language ("ASL").
//!
//! ASL unifies arrival-time request classification, virtual-pool routing,
//! spillover penalties, admission/rejection (`reject`), and runtime pool
//! scoring into a single statically verified, zero-allocation-at-eval
//! expression evaluated per `(request, candidate_pool)` pair.
//!
//! # Static Guarantees
//! - **Bounded complexity:** Enforces [`MAX_EXPR_BYTES`], [`MAX_AST_DEPTH`],
//!   and [`MAX_AST_NODES`] at compile time.
//! - **Static typing:** Every sub-expression is type-checked across
//!   `Num`, `Bool`, `Str`, `OptNum`, `OptBool`, `OptStr`, and `Score`
//!   (`Num` promotes to `Score`; `reject` has type `Score`).
//! - **Arrival-time purity:** Request parameters in
//!   [`FORBIDDEN_POST_GENERATION_KEYS`] are rejected at compile time.
//! - **Static signal & VP analysis:** [`SelectorInputs`] records whether the
//!   compiled expression reads `pool.is_pinned` (enabling zero-RPC affinity
//!   read gating), `pool.kv_util`, `pool.prefill_queue`, `pool.rtt_ms`, and
//!   every virtual pool literal compared against `pool.vp` / `pool.virtual_pool`.
//! - **Zero allocation on hot path:** [`CompiledSelector::eval`] evaluates
//!   purely on the stack with borrowed string slices and never allocates.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::routing_policy::{
    ArrivalContext, CostFunctionConfig, FORBIDDEN_POST_GENERATION_KEYS, NumericOp, ParamValue,
    Predicate, RoutingPolicy,
};
use crate::virtual_pool::{RolloutPhase, VirtualPoolId};

/// Maximum allowed byte length of a [`SelectorPolicy::expr`] string.
pub const MAX_EXPR_BYTES: usize = 16_384;

/// Maximum allowed AST nesting depth of a compiled selector expression.
pub const MAX_AST_DEPTH: usize = 32;

/// Maximum allowed total AST node count of a compiled selector expression.
pub const MAX_AST_NODES: usize = 256;

/// Stack slot capacity for lexically scoped `let` bindings during evaluation.
const MAX_LET_SLOTS: usize = 64;

/// Tolerance for floating-point equality in `==` / `!=` and `ArgMin` ties.
const FLOAT_EQ_EPSILON: f64 = f64::EPSILON;

/// How a router chooses one physical pool from the non-rejected
/// `(pool, cost)` pairs produced by [`CompiledSelector::eval`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum SelectionMode {
    /// Deterministic lowest-cost pool (with tie-breaking across equal minima).
    #[default]
    ArgMin,
    /// Scale-safe Boltzmann / softmax sampling over pool costs:
    /// `w_i = exp(-(cost_i - min_cost) / temperature)`.
    /// Requires `temperature.is_finite() && temperature > 0.0`.
    Softmax { temperature: f64 },
    /// Uniform random choice among top-`k` lowest-cost pools.
    ///
    /// Eligible pools are sorted by cost ascending with `min_cost = costs[0]`:
    /// - When `epsilon == 0.0`, selects uniformly among the first `k` lowest-cost pools.
    /// - When `epsilon > 0.0`, filters pools with `cost <= min_cost + epsilon`,
    ///   takes up to the first `k` lowest-cost pools, and selects uniformly among them.
    ///
    /// Requires `k >= 1` and `epsilon.is_finite() && epsilon >= 0.0`.
    TopKRandom {
        k: usize,
        #[serde(default)]
        epsilon: f64,
    },
}

impl SelectionMode {
    /// Validates parameters of this selection mode.
    pub fn validate(&self) -> Result<(), SelectorError> {
        match self {
            Self::ArgMin => Ok(()),
            Self::Softmax { temperature } => {
                if !temperature.is_finite() || *temperature <= 0.0 {
                    return Err(SelectorError::InvalidSelectionMode {
                        reason: format!(
                            "softmax temperature must be finite and > 0.0, got {temperature}"
                        ),
                    });
                }
                Ok(())
            }
            Self::TopKRandom { k, epsilon } => {
                if *k == 0 {
                    return Err(SelectorError::InvalidSelectionMode {
                        reason: "top_k_random k must be >= 1, got 0".to_owned(),
                    });
                }
                if !epsilon.is_finite() || *epsilon < 0.0 {
                    return Err(SelectorError::InvalidSelectionMode {
                        reason: format!(
                            "top_k_random epsilon must be finite and >= 0.0, got {epsilon}"
                        ),
                    });
                }
                Ok(())
            }
        }
    }

    /// Selects one item from `scored` (pairs of `(item_index, finite_cost)`)
    /// using `u01` (a uniform draw in `[0.0, 1.0)`) and `tie_turn` (for
    /// round-robin tie-breaking in [`SelectionMode::ArgMin`]).
    ///
    /// Returns `None` if `scored` contains no finite costs.
    pub fn select_from_scored(
        &self,
        scored: &[(usize, f64)],
        u01: f64,
        tie_turn: usize,
    ) -> Option<usize> {
        let mut finite: Vec<(usize, f64)> = scored
            .iter()
            .copied()
            .filter(|(_, c)| c.is_finite())
            .collect();
        if finite.is_empty() {
            return None;
        }
        if finite.len() == 1 {
            return Some(finite[0].0);
        }

        let u = if u01.is_finite() {
            u01.clamp(0.0, 1.0 - f64::EPSILON)
        } else {
            0.0
        };

        match *self {
            Self::ArgMin => {
                let mut best = f64::INFINITY;
                for &(_, cost) in &finite {
                    if cost < best {
                        best = cost;
                    }
                }
                let tied: Vec<usize> = finite
                    .iter()
                    .filter(|(_, cost)| (*cost - best).abs() <= 1e-12)
                    .map(|(idx, _)| *idx)
                    .collect();
                if tied.is_empty() {
                    return Some(finite[0].0);
                }
                Some(tied[tie_turn % tied.len()])
            }
            Self::Softmax { temperature } => {
                let min_cost = finite.iter().map(|(_, c)| *c).fold(f64::INFINITY, f64::min);
                let inv_temp = 1.0 / temperature;
                let mut weights: Vec<f64> = Vec::with_capacity(finite.len());
                let mut total = 0.0_f64;
                for &(_, cost) in &finite {
                    let w = (-(cost - min_cost) * inv_temp).exp();
                    let w = if w.is_finite() && w >= 0.0 { w } else { 0.0 };
                    weights.push(w);
                    total += w;
                }
                if !total.is_finite() || total <= 0.0 {
                    // Numerical safety fallback: pick minimum cost item.
                    return finite
                        .iter()
                        .min_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)))
                        .map(|(idx, _)| *idx);
                }
                let target = u * total;
                let mut cumulative = 0.0;
                for ((idx, _), w) in finite.iter().zip(weights.iter()) {
                    cumulative += *w;
                    if target < cumulative {
                        return Some(*idx);
                    }
                }
                finite.last().map(|(idx, _)| *idx)
            }
            Self::TopKRandom { k, epsilon } => {
                finite.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
                let min_cost = finite[0].1;
                let limit = k.max(1).min(finite.len());
                let pool_count = if epsilon == 0.0 {
                    limit
                } else {
                    let cutoff = min_cost + epsilon;
                    let within = finite
                        .iter()
                        .take(limit)
                        .take_while(|(_, c)| *c <= cutoff)
                        .count();
                    within.max(1)
                };
                let pick = ((u * pool_count as f64) as usize).min(pool_count - 1);
                Some(finite[pick].0)
            }
        }
    }
}

/// Prefix-hashing strategy attached to a [`SelectorPolicy`] for computing
/// `pool.hrw_rank` and `pool.hrw_score` without external affinity storage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum PrefixHashMode {
    /// Adaptive multi-chunk branch-point detection (skips shared system/tool/repo
    /// prefixes automatically and commits splits under reuse + spread guards).
    #[default]
    Adaptive,
    /// Hash a fixed chunk depth `fixed_depth` (clamped to the last available chunk).
    FixedDepth,
}

fn default_chunk_size() -> usize {
    4096
}
fn default_max_depth() -> u16 {
    160
}
fn default_half_life_secs() -> u64 {
    30
}
fn default_min_samples() -> f64 {
    32.0
}
fn default_hot_share_factor() -> f64 {
    1.0
}
fn default_probe_samples() -> usize {
    64
}
fn default_confirm_probe_samples() -> usize {
    1024
}
fn default_min_reuse_rate() -> f64 {
    0.20
}
fn default_max_top_child_share() -> f64 {
    0.85
}
fn default_idle_ttl_secs() -> u64 {
    300
}

/// Hot-tunable prefix-hashing knobs carried inside a [`SelectorPolicy`].
///
/// Agents can swap `max_depth`, `mode`, `fixed_depth`, `min_reuse_rate`, etc.
/// atomically at 0ms alongside `expr` as workload prefix shapes shift.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct PrefixHashingConfig {
    #[serde(default)]
    pub mode: PrefixHashMode,
    /// Canonical prompt chunk size in bytes (`>= 64`, default `4096`).
    #[serde(default = "default_chunk_size")]
    pub chunk_size: usize,
    /// Maximum chunk depth inspected during adaptive probing (`>= 1`, default `160`).
    #[serde(default = "default_max_depth")]
    pub max_depth: u16,
    /// Explicit chunk depth used when `mode == PrefixHashMode::FixedDepth`.
    #[serde(default)]
    pub fixed_depth: u16,
    /// Exponential-decay half-life in seconds for terminal traffic weights (`>= 1`).
    #[serde(default = "default_half_life_secs")]
    pub half_life_secs: u64,
    /// Minimum request weight before hot-partition probing activates (`> 0`).
    #[serde(default = "default_min_samples")]
    pub min_samples: f64,
    /// Hotness threshold multiplier relative to `1 / num_pools` (`> 0`).
    #[serde(default = "default_hot_share_factor")]
    pub hot_share_factor: f64,
    /// Stage-1 probe sample window (`>= 1`).
    #[serde(default = "default_probe_samples")]
    pub probe_samples: usize,
    /// Stage-2 depth-locked confirmation probe cap (`>= probe_samples`).
    #[serde(default = "default_confirm_probe_samples")]
    pub confirm_probe_samples: usize,
    /// Minimum repeat fraction required to commit a split (`0.0..=1.0`).
    #[serde(default = "default_min_reuse_rate")]
    pub min_reuse_rate: f64,
    /// Maximum share of the largest child bucket required to commit a split (`(0.0, 1.0]`).
    #[serde(default = "default_max_top_child_share")]
    pub max_top_child_share: f64,
    /// Idle TTL in seconds before stale split entries are pruned (`>= 1`).
    #[serde(default = "default_idle_ttl_secs")]
    pub idle_ttl_secs: u64,
}

impl Default for PrefixHashingConfig {
    fn default() -> Self {
        Self {
            mode: PrefixHashMode::Adaptive,
            chunk_size: default_chunk_size(),
            max_depth: default_max_depth(),
            fixed_depth: 0,
            half_life_secs: default_half_life_secs(),
            min_samples: default_min_samples(),
            hot_share_factor: default_hot_share_factor(),
            probe_samples: default_probe_samples(),
            confirm_probe_samples: default_confirm_probe_samples(),
            min_reuse_rate: default_min_reuse_rate(),
            max_top_child_share: default_max_top_child_share(),
            idle_ttl_secs: default_idle_ttl_secs(),
        }
    }
}

impl PrefixHashingConfig {
    /// Validates all numeric bounds before compiling a [`SelectorPolicy`].
    pub fn validate(&self) -> Result<(), SelectorError> {
        let invalid = |msg: String| SelectorError::InvalidPrefixHashing { reason: msg };
        if self.chunk_size < 64 {
            return Err(invalid(format!(
                "chunk_size must be >= 64 bytes, got {}",
                self.chunk_size
            )));
        }
        if self.max_depth == 0 {
            return Err(invalid("max_depth must be >= 1".to_owned()));
        }
        if self.half_life_secs == 0 {
            return Err(invalid("half_life_secs must be >= 1".to_owned()));
        }
        if !self.min_samples.is_finite() || self.min_samples <= 0.0 {
            return Err(invalid(format!(
                "min_samples must be finite and > 0, got {}",
                self.min_samples
            )));
        }
        if !self.hot_share_factor.is_finite() || self.hot_share_factor <= 0.0 {
            return Err(invalid(format!(
                "hot_share_factor must be finite and > 0, got {}",
                self.hot_share_factor
            )));
        }
        if self.probe_samples == 0 {
            return Err(invalid("probe_samples must be >= 1".to_owned()));
        }
        if self.confirm_probe_samples < self.probe_samples {
            return Err(invalid(format!(
                "confirm_probe_samples ({}) must be >= probe_samples ({})",
                self.confirm_probe_samples, self.probe_samples
            )));
        }
        if !self.min_reuse_rate.is_finite() || !(0.0..=1.0).contains(&self.min_reuse_rate) {
            return Err(invalid(format!(
                "min_reuse_rate must be in [0.0, 1.0], got {}",
                self.min_reuse_rate
            )));
        }
        if !self.max_top_child_share.is_finite()
            || self.max_top_child_share <= 0.0
            || self.max_top_child_share > 1.0
        {
            return Err(invalid(format!(
                "max_top_child_share must be in (0.0, 1.0], got {}",
                self.max_top_child_share
            )));
        }
        if self.idle_ttl_secs == 0 {
            return Err(invalid("idle_ttl_secs must be >= 1".to_owned()));
        }
        Ok(())
    }
}

/// Fast zero-allocation 64-bit SplitMix64 finalizer used for deterministic HRW
/// mixing inside ASL builtins (`hrw_rank_by`, `hrw_score_by`, `hrw_rank_at`,
/// `hrw_score_at`).
#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Deterministic 64-bit hash of an arbitrary string key for stateless HRW.
#[inline]
pub fn hrw_key_hash_str(key: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in key.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    splitmix64(h ^ (key.len() as u64))
}

/// Deterministic Highest-Random-Weight (HRW) score for `(key_hash, pool_id)`.
#[inline]
pub fn hrw_weight(key_hash: u64, pool_id: &str) -> u64 {
    let mut h = splitmix64(key_hash ^ 0x517c_c1b7_2722_0a95);
    for &b in pool_id.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    splitmix64(h ^ (pool_id.len() as u64))
}

/// Normalizes a 64-bit HRW weight into `[0.0, 1.0)` (higher = stronger affinity).
#[inline]
pub fn hrw_score_unit(weight: u64) -> f64 {
    // Use top 53 bits for exact IEEE-754 f64 representation in [0.0, 1.0).
    ((weight >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Computes `pool_id`'s 0-based HRW rank among `candidates` (0 = highest weight).
#[inline]
fn hrw_rank_in_candidates(key_hash: u64, pool_id: &str, candidates: &[&str]) -> usize {
    if candidates.is_empty() {
        return 0;
    }
    let my_weight = hrw_weight(key_hash, pool_id);
    let mut rank = 0usize;
    for &other in candidates {
        if other == pool_id {
            continue;
        }
        let w = hrw_weight(key_hash, other);
        if w > my_weight || (w == my_weight && other < pool_id) {
            rank += 1;
        }
    }
    rank
}

/// Serializable Selector Expression Language ("ASL") policy artifact.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct SelectorPolicy {
    /// Named static organization sets referenced by `in_org_list(expr, 'name')`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub org_lists: BTreeMap<String, BTreeSet<String>>,
    /// Named static application sets referenced by `in_app_list(expr, 'name')`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub app_lists: BTreeMap<String, BTreeSet<String>>,
    /// Human/agent-authored selector expression returning a numeric cost
    /// (lower is better) or `reject`.
    pub expr: String,
    /// Selection strategy over non-rejected `(pool, cost)` pairs.
    #[serde(default)]
    pub selection: SelectionMode,
    /// Optional hot-tunable prefix-hashing configuration for `pool.hrw_rank`
    /// and `pool.hrw_score`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_hashing: Option<PrefixHashingConfig>,
}

impl SelectorPolicy {
    /// Parses, type-checks, and verifies this selector policy, returning a
    /// zero-allocation [`CompiledSelector`].
    pub fn compile(&self) -> Result<CompiledSelector, SelectorError> {
        self.selection.validate()?;
        if let Some(cfg) = &self.prefix_hashing {
            cfg.validate()?;
        }
        validate_selector_lists(&self.org_lists, "org_lists")?;
        validate_selector_lists(&self.app_lists, "app_lists")?;

        if self.expr.len() > MAX_EXPR_BYTES {
            return Err(SelectorError::ExprTooLarge {
                bytes: self.expr.len(),
                max_bytes: MAX_EXPR_BYTES,
            });
        }
        if self.expr.trim().is_empty() {
            return Err(SelectorError::Parse {
                position: 0,
                message: "expression is empty".to_owned(),
            });
        }

        let tokens = lex(&self.expr)?;
        let mut parser = Parser::new(&tokens);
        let parsed = parser.parse_expr(0)?;
        parser.expect_eof()?;

        let mut compiler = Compiler::new(&self.org_lists, &self.app_lists);
        let (ir, ty, _is_vp_alias) = compiler.compile_expr(&parsed, 0)?;

        if !matches!(ty, ExprType::Num | ExprType::Score) {
            return Err(SelectorError::TypeMismatch {
                context: "top-level selector expression",
                expected: "Num or Score".to_owned(),
                found: ty.to_string(),
            });
        }
        if is_unconditional_reject(&ir) {
            return Err(SelectorError::TopLevelReject);
        }

        Ok(CompiledSelector {
            expr_source: self.expr.clone(),
            root: ir,
            org_lists: compiler.compiled_org_lists,
            app_lists: compiler.compiled_app_lists,
            selection: self.selection.clone(),
            prefix_hashing: self.prefix_hashing.clone(),
            inputs: compiler.inputs,
        })
    }
}

/// Borrowed runtime pool state supplied to [`CompiledSelector::eval`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoolEvalContext<'a> {
    pub virtual_pool: &'a str,
    pub pool_id: &'a str,
    pub region: &'a str,
    pub phase: RolloutPhase,
    pub load: f64,
    pub slots: f64,
    pub kv_util: f64,
    pub prefill_queue: f64,
    pub rtt_ms: f64,
    pub is_pinned: bool,
    pub is_local_region: bool,
    pub weight: f64,
    pub in_flight: u64,
    pub max_concurrency: Option<u64>,
    /// Uncached prompt tokens waiting for or undergoing prefill across the pool
    /// (from Relay `PoolOccupancy::active_prefill_tokens`).
    pub active_prefill_tokens: Option<u64>,
    /// 0-based HRW consistent-hash rank of this pool for the request's active
    /// key (`session` -> `prompt_cache_key` -> `prefix_hashing` adaptive/fixed).
    pub hrw_rank: Option<usize>,
    /// Normalized `[0.0, 1.0)` HRW weight for this pool (candidate-set
    /// independent; higher = stronger affinity).
    pub hrw_score: Option<f64>,
    /// Optional per-depth chained prefix hashes for `hrw_rank_at(depth)` and
    /// `hrw_score_at(depth)`. Empty when no prefix bytes/hashes are present.
    pub prefix_chunk_hashes: &'a [u64],
    /// Borrowed slice of eligible candidate pool IDs used by `hrw_rank_at` and
    /// `hrw_rank_by` to compute exact 0-based ranks without allocating.
    pub candidate_pool_ids: &'a [&'a str],
}

impl PoolEvalContext<'_> {
    #[inline]
    pub fn phase_str(&self) -> &'static str {
        match self.phase {
            RolloutPhase::Active => "active",
            RolloutPhase::Canary => "canary",
            RolloutPhase::Draining => "draining",
            RolloutPhase::Inactive => "inactive",
        }
    }
}

/// Static signal & virtual-pool dependency analysis computed at compile time.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct SelectorInputs {
    /// True iff `pool.is_pinned` is referenced anywhere in the expression.
    /// Routers use `!reads_affinity` to skip session affinity store reads.
    pub reads_affinity: bool,
    /// True iff `pool.kv_util` is referenced.
    pub reads_kv: bool,
    /// True iff `pool.prefill_queue` is referenced.
    pub reads_prefill_queue: bool,
    /// True iff `pool.active_prefill_tokens` is referenced.
    pub reads_active_prefill_tokens: bool,
    /// True iff `pool.hrw_rank`, `pool.hrw_score`, `hrw_rank_at`, or
    /// `hrw_score_at` is referenced. Routers use this to gate prompt-body
    /// prefix scanning (`PoolSelector::uses_prefix_key`).
    pub reads_hrw: bool,
    /// True iff `pool.rtt_ms` is referenced.
    pub reads_rtt: bool,
    /// Every string literal compared against `pool.vp` / `pool.virtual_pool`
    /// in `==`, `!=`, `in(...)`, or `match(...)`.
    pub referenced_virtual_pools: BTreeSet<String>,
}

/// Per-tier coverage summary returned inside [`SelectorAuditReport`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct TierAuditSummary {
    pub total_probes: usize,
    pub accepted_probes: usize,
    pub rejected_all_pools: usize,
}

/// Non-blocking nominal audit summary produced by
/// [`CompiledSelector::audit_nominal`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct SelectorAuditReport {
    pub total_probes: usize,
    pub accepted_probes: usize,
    pub rejected_all_pools: usize,
    pub per_tier: BTreeMap<String, TierAuditSummary>,
    pub reachable_virtual_pools: BTreeSet<String>,
}

/// Static expression type inferred by the ASL verifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExprType {
    Num,
    Bool,
    Str,
    OptNum,
    OptBool,
    OptStr,
    Score,
}

impl fmt::Display for ExprType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::Num => "Num",
            Self::Bool => "Bool",
            Self::Str => "Str",
            Self::OptNum => "OptNum",
            Self::OptBool => "OptBool",
            Self::OptStr => "OptStr",
            Self::Score => "Score",
        };
        f.write_str(s)
    }
}

/// Errors produced when parsing, verifying, or binding a [`SelectorPolicy`].
#[derive(Debug, Error, PartialEq)]
pub enum SelectorError {
    #[error("selector expression is {bytes} bytes, exceeding maximum of {max_bytes} bytes")]
    ExprTooLarge { bytes: usize, max_bytes: usize },

    #[error("selector expression parse error at byte {position}: {message}")]
    Parse { position: usize, message: String },

    #[error("selector expression exceeds maximum AST depth of {max_depth}")]
    AstTooDeep { max_depth: usize },

    #[error("selector expression exceeds maximum AST node count of {max_nodes}")]
    TooManyNodes { max_nodes: usize },

    #[error("type mismatch in {context}: expected {expected}, found {found}")]
    TypeMismatch {
        context: &'static str,
        expected: String,
        found: String,
    },

    #[error("unknown identifier `{name}`")]
    UnknownIdentifier { name: String },

    #[error("unknown field `{object}.{field}`")]
    UnknownField { object: &'static str, field: String },

    #[error("unknown function `{name}`")]
    UnknownFunction { name: String },

    #[error("function `{name}` expects {expected} arguments, got {got}")]
    InvalidArity {
        name: String,
        expected: &'static str,
        got: usize,
    },

    #[error("invalid argument in `{context}`: {reason}")]
    InvalidArgument {
        context: &'static str,
        reason: String,
    },

    #[error(
        "selector references forbidden post-generation parameter `{key}`; \
         expressions may only inspect arrival-time observables"
    )]
    ForbiddenPostGenerationParam { key: String },

    #[error("selector references unknown org list `{list}`")]
    UnknownOrgList { list: String },

    #[error("selector references unknown app list `{list}`")]
    UnknownAppList { list: String },

    #[error("named list `{list}` in `{collection}` is invalid: {reason}")]
    InvalidNamedList {
        collection: &'static str,
        list: String,
        reason: &'static str,
    },

    #[error("invalid selection mode: {reason}")]
    InvalidSelectionMode { reason: String },

    #[error("invalid prefix_hashing config: {reason}")]
    InvalidPrefixHashing { reason: String },

    #[error("division by literal zero is forbidden")]
    DivisionByZero,

    #[error("top-level selector expression cannot unconditionally evaluate to `reject`")]
    TopLevelReject,

    #[error("selector references unknown virtual pool `{virtual_pool}`")]
    UnknownVirtualPool { virtual_pool: String },
}

/// Statically verified, zero-allocation-at-eval selector program.
#[derive(Clone, Debug)]
pub struct CompiledSelector {
    expr_source: String,
    root: IrExpr,
    org_lists: Vec<BTreeSet<String>>,
    app_lists: Vec<BTreeSet<String>>,
    selection: SelectionMode,
    prefix_hashing: Option<PrefixHashingConfig>,
    inputs: SelectorInputs,
}

impl CompiledSelector {
    /// Static signal and virtual-pool dependency metadata.
    pub fn inputs(&self) -> &SelectorInputs {
        &self.inputs
    }

    /// Optional hot-tunable prefix-hashing configuration attached to this policy.
    pub fn prefix_hashing(&self) -> Option<&PrefixHashingConfig> {
        self.prefix_hashing.as_ref()
    }

    /// Selection strategy (`ArgMin`, `Softmax`, or `TopKRandom`).
    pub fn selection(&self) -> &SelectionMode {
        &self.selection
    }

    /// Original expression string used to compile this selector.
    pub fn expr(&self) -> &str {
        &self.expr_source
    }

    /// Verifies that every virtual pool literal referenced by `pool.vp` /
    /// `pool.virtual_pool` comparisons exists in `known_vps`.
    pub fn validate_against_virtual_pools<I, S>(&self, known_vps: I) -> Result<(), SelectorError>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let known: BTreeSet<String> = known_vps
            .into_iter()
            .map(|s| s.as_ref().to_owned())
            .collect();
        for vp in &self.inputs.referenced_virtual_pools {
            if !known.contains(vp) {
                return Err(SelectorError::UnknownVirtualPool {
                    virtual_pool: vp.clone(),
                });
            }
        }
        Ok(())
    }

    /// Evaluates this selector on a single `(req, pool)` pair with zero heap
    /// allocation.
    ///
    /// Returns `Some(cost)` when the pool is accepted with a finite cost
    /// (lower is better), or `None` when the pool evaluates to `reject` or
    /// encounters a non-finite runtime arithmetic value (e.g., division by zero).
    #[inline]
    pub fn eval(&self, req: &ArrivalContext, pool: &PoolEvalContext<'_>) -> Option<f64> {
        let mut slots = [EvalVal::Num(0.0); MAX_LET_SLOTS];
        match self.eval_node(&self.root, req, pool, &mut slots) {
            Ok(EvalVal::Num(v)) if v.is_finite() => Some(v),
            Ok(EvalVal::Score(Some(v))) if v.is_finite() => Some(v),
            _ => None,
        }
    }

    /// Non-blocking nominal audit over a synthetic grid of SLA tiers, prompt
    /// lengths, and pool load levels.
    pub fn audit_nominal(&self, known_vps: &[&str]) -> SelectorAuditReport {
        const TIERS: &[(&str, Option<&str>)] = &[
            ("realtime", Some("realtime")),
            ("interactive", Some("interactive")),
            ("batch", Some("batch")),
            ("<unspecified>", None),
        ];
        const INPUT_TOKENS: &[u64] = &[256, 4096, 16_384];
        const LOADS: &[f64] = &[0.1, 0.5, 0.85];

        let mut report = SelectorAuditReport::default();

        for &(tier_label, tier_opt) in TIERS {
            let mut tier_summary = TierAuditSummary::default();
            for &tokens in INPUT_TOKENS {
                let req = ArrivalContext {
                    sla_tier: tier_opt.map(str::to_owned),
                    input_tokens: Some(tokens),
                    stream: Some(true),
                    ..ArrivalContext::default()
                };
                for &load in LOADS {
                    report.total_probes += 1;
                    tier_summary.total_probes += 1;

                    let mut accepted_any = false;
                    for (vp_idx, &vp) in known_vps.iter().enumerate() {
                        let pool = PoolEvalContext {
                            virtual_pool: vp,
                            pool_id: vp,
                            region: "local",
                            phase: RolloutPhase::Active,
                            load,
                            slots: load,
                            kv_util: load,
                            prefill_queue: 0.0,
                            rtt_ms: 0.0,
                            is_pinned: false,
                            is_local_region: true,
                            weight: 1.0,
                            in_flight: (load * 100.0) as u64,
                            max_concurrency: Some(100),
                            active_prefill_tokens: Some(0),
                            hrw_rank: Some(vp_idx),
                            hrw_score: Some(hrw_score_unit(hrw_weight(0x1234_5678, vp))),
                            prefix_chunk_hashes: &[0x1234_5678, 0x9abc_def0],
                            candidate_pool_ids: known_vps,
                        };
                        if self.eval(&req, &pool).is_some() {
                            accepted_any = true;
                            report.reachable_virtual_pools.insert(vp.to_owned());
                        }
                    }

                    if accepted_any {
                        report.accepted_probes += 1;
                        tier_summary.accepted_probes += 1;
                    } else {
                        report.rejected_all_pools += 1;
                        tier_summary.rejected_all_pools += 1;
                    }
                }
            }
            report.per_tier.insert(tier_label.to_owned(), tier_summary);
        }

        report
    }

    fn eval_node<'a>(
        &'a self,
        node: &'a IrExpr,
        req: &'a ArrivalContext,
        pool: &PoolEvalContext<'a>,
        slots: &mut [EvalVal<'a>; MAX_LET_SLOTS],
    ) -> Result<EvalVal<'a>, EvalAbort> {
        match node {
            IrExpr::NumLit(v) => Ok(EvalVal::Num(*v)),
            IrExpr::BoolLit(b) => Ok(EvalVal::Bool(*b)),
            IrExpr::StrLit(s) => Ok(EvalVal::Str(s.as_str())),
            IrExpr::Reject => Ok(EvalVal::Score(None)),
            IrExpr::Var(slot) => Ok(slots[*slot]),
            IrExpr::Let { slot, value, body } => {
                let v = self.eval_node(value, req, pool, slots)?;
                slots[*slot] = v;
                self.eval_node(body, req, pool, slots)
            }
            IrExpr::ReqField(field) => Ok(match field {
                ReqField::Model => EvalVal::OptStr(req.model.as_deref()),
                ReqField::OrgId => EvalVal::OptStr(req.org_id.as_deref()),
                ReqField::AppId => EvalVal::OptStr(req.app_id.as_deref()),
                ReqField::Region => EvalVal::OptStr(req.region.as_deref()),
                ReqField::SlaTier => EvalVal::OptStr(req.sla_tier.as_deref()),
                ReqField::InputTokens => EvalVal::OptNum(req.input_tokens.map(|v| v as f64)),
                ReqField::MaxTokens => EvalVal::OptNum(req.max_tokens.map(|v| v as f64)),
                ReqField::PrefixReuse => {
                    EvalVal::OptNum(req.prefix_reuse.filter(|v| v.is_finite()))
                }
                ReqField::EstimatedPromptTokens => {
                    EvalVal::OptNum(req.estimated_prompt_tokens.map(|v| v as f64))
                }
                ReqField::PromptCacheKey => EvalVal::OptStr(req.prompt_cache_key.as_deref()),
                ReqField::Stream => EvalVal::OptBool(req.stream),
                ReqField::HasSession => EvalVal::Bool(req.has_session),
            }),
            IrExpr::ReqParamNum(key) => {
                let val = req.request_params.get(key.as_str()).and_then(|p| match p {
                    ParamValue::Int(i) => Some(*i as f64),
                    ParamValue::Float(f) if f.is_finite() => Some(*f),
                    _ => None,
                });
                Ok(EvalVal::OptNum(val))
            }
            IrExpr::ReqParamStr(key) => {
                let val = req.request_params.get(key.as_str()).and_then(|p| match p {
                    ParamValue::String(s) => Some(s.as_str()),
                    _ => None,
                });
                Ok(EvalVal::OptStr(val))
            }
            IrExpr::ReqParamBool(key) => {
                let val = req.request_params.get(key.as_str()).and_then(|p| match p {
                    ParamValue::Bool(b) => Some(*b),
                    _ => None,
                });
                Ok(EvalVal::OptBool(val))
            }
            IrExpr::ReqHasParam(key) => {
                Ok(EvalVal::Bool(req.request_params.contains_key(key.as_str())))
            }
            IrExpr::PoolField(field) => Ok(match field {
                PoolField::VirtualPool => EvalVal::Str(pool.virtual_pool),
                PoolField::Id => EvalVal::Str(pool.pool_id),
                PoolField::Region => EvalVal::Str(pool.region),
                PoolField::Phase => EvalVal::Str(pool.phase_str()),
                PoolField::Load => EvalVal::Num(check_finite(pool.load)?),
                PoolField::Slots => EvalVal::Num(check_finite(pool.slots)?),
                PoolField::KvUtil => EvalVal::Num(check_finite(pool.kv_util)?),
                PoolField::PrefillQueue => EvalVal::Num(check_finite(pool.prefill_queue)?),
                PoolField::RttMs => EvalVal::Num(check_finite(pool.rtt_ms)?),
                PoolField::Weight => EvalVal::Num(check_finite(pool.weight)?),
                PoolField::InFlight => EvalVal::Num(pool.in_flight as f64),
                PoolField::MaxConcurrency => {
                    EvalVal::OptNum(pool.max_concurrency.map(|v| v as f64))
                }
                PoolField::ActivePrefillTokens => {
                    EvalVal::OptNum(pool.active_prefill_tokens.map(|v| v as f64))
                }
                PoolField::HrwRank => EvalVal::OptNum(pool.hrw_rank.map(|v| v as f64)),
                PoolField::HrwScore => {
                    EvalVal::OptNum(pool.hrw_score.filter(|v| v.is_finite()))
                }
                PoolField::IsPinned => EvalVal::Bool(pool.is_pinned),
                PoolField::IsLocalRegion => EvalVal::Bool(pool.is_local_region),
            }),
            IrExpr::Not(inner) => {
                let b = self.eval_node(inner, req, pool, slots)?.as_bool()?;
                Ok(EvalVal::Bool(!b))
            }
            IrExpr::Neg(inner) => {
                let v = self.eval_node(inner, req, pool, slots)?.as_num()?;
                Ok(EvalVal::Num(check_finite(-v)?))
            }
            IrExpr::And(lhs, rhs) => {
                let l = self.eval_node(lhs, req, pool, slots)?.as_bool()?;
                if !l {
                    return Ok(EvalVal::Bool(false));
                }
                let r = self.eval_node(rhs, req, pool, slots)?.as_bool()?;
                Ok(EvalVal::Bool(r))
            }
            IrExpr::Or(lhs, rhs) => {
                let l = self.eval_node(lhs, req, pool, slots)?.as_bool()?;
                if l {
                    return Ok(EvalVal::Bool(true));
                }
                let r = self.eval_node(rhs, req, pool, slots)?.as_bool()?;
                Ok(EvalVal::Bool(r))
            }
            IrExpr::Eq { lhs, rhs, negated } => {
                let l = self.eval_node(lhs, req, pool, slots)?;
                let r = self.eval_node(rhs, req, pool, slots)?;
                let eq = eval_values_eq(l, r);
                Ok(EvalVal::Bool(if *negated { !eq } else { eq }))
            }
            IrExpr::Ord { op, lhs, rhs } => {
                let l = self.eval_node(lhs, req, pool, slots)?.as_opt_num()?;
                let r = self.eval_node(rhs, req, pool, slots)?.as_opt_num()?;
                let res = match (l, r) {
                    (Some(a), Some(b)) if a.is_finite() && b.is_finite() => match op {
                        OrdOp::Lt => a < b,
                        OrdOp::Le => a <= b,
                        OrdOp::Gt => a > b,
                        OrdOp::Ge => a >= b,
                    },
                    _ => false,
                };
                Ok(EvalVal::Bool(res))
            }
            IrExpr::Arith { op, lhs, rhs } => {
                let a = self.eval_node(lhs, req, pool, slots)?.as_num()?;
                let b = self.eval_node(rhs, req, pool, slots)?.as_num()?;
                let res = match op {
                    ArithOp::Add => a + b,
                    ArithOp::Sub => a - b,
                    ArithOp::Mul => a * b,
                    ArithOp::Div => {
                        if b == 0.0 || !b.is_finite() {
                            return Err(EvalAbort);
                        }
                        a / b
                    }
                };
                Ok(EvalVal::Num(check_finite(res)?))
            }
            IrExpr::If {
                cond,
                then_branch,
                else_branch,
                promotes_to_score,
            } => {
                let c = self.eval_node(cond, req, pool, slots)?.as_bool()?;
                let val = if c {
                    self.eval_node(then_branch, req, pool, slots)?
                } else {
                    self.eval_node(else_branch, req, pool, slots)?
                };
                if *promotes_to_score {
                    Ok(promote_to_score(val)?)
                } else {
                    Ok(val)
                }
            }
            IrExpr::Match {
                scrutinee,
                arms,
                default,
                promotes_to_score,
            } => {
                let s = self.eval_node(scrutinee, req, pool, slots)?;
                let mut matched_val = None;
                for (pat, arm_expr) in arms {
                    if match_pattern(s, pat) {
                        matched_val = Some(self.eval_node(arm_expr, req, pool, slots)?);
                        break;
                    }
                }
                let val = match matched_val {
                    Some(v) => v,
                    None => self.eval_node(default, req, pool, slots)?,
                };
                if *promotes_to_score {
                    Ok(promote_to_score(val)?)
                } else {
                    Ok(val)
                }
            }
            IrExpr::UnaryMath { op, arg } => {
                let x = self.eval_node(arg, req, pool, slots)?.as_num()?;
                let res = match op {
                    UnaryMathOp::Abs => x.abs(),
                    UnaryMathOp::Log1p => x.ln_1p(),
                    UnaryMathOp::Exp => x.exp(),
                    UnaryMathOp::Sqrt => x.sqrt(),
                };
                Ok(EvalVal::Num(check_finite(res)?))
            }
            IrExpr::BinaryMath { op, a, b } => {
                let av = self.eval_node(a, req, pool, slots)?.as_num()?;
                let bv = self.eval_node(b, req, pool, slots)?.as_num()?;
                let res = match op {
                    BinaryMathOp::Min => av.min(bv),
                    BinaryMathOp::Max => av.max(bv),
                    BinaryMathOp::Hinge => (av - bv).max(0.0),
                    BinaryMathOp::Pow => av.powf(bv),
                };
                Ok(EvalVal::Num(check_finite(res)?))
            }
            IrExpr::Clamp { x, lo, hi } => {
                let xv = self.eval_node(x, req, pool, slots)?.as_num()?;
                let lov = self.eval_node(lo, req, pool, slots)?.as_num()?;
                let hiv = self.eval_node(hi, req, pool, slots)?.as_num()?;
                if lov > hiv {
                    return Err(EvalAbort);
                }
                Ok(EvalVal::Num(check_finite(xv.max(lov).min(hiv))?))
            }
            IrExpr::Coalesce { opt, default } => {
                let ov = self.eval_node(opt, req, pool, slots)?;
                match ov {
                    EvalVal::OptNum(Some(v)) => Ok(EvalVal::Num(check_finite(v)?)),
                    EvalVal::OptStr(Some(s)) => Ok(EvalVal::Str(s)),
                    EvalVal::OptBool(Some(b)) => Ok(EvalVal::Bool(b)),
                    EvalVal::OptNum(None) | EvalVal::OptStr(None) | EvalVal::OptBool(None) => {
                        self.eval_node(default, req, pool, slots)
                    }
                    _ => Err(EvalAbort),
                }
            }
            IrExpr::Has(opt) => {
                let ov = self.eval_node(opt, req, pool, slots)?;
                let present = match ov {
                    EvalVal::OptNum(v) => v.is_some(),
                    EvalVal::OptStr(v) => v.is_some(),
                    EvalVal::OptBool(v) => v.is_some(),
                    _ => return Err(EvalAbort),
                };
                Ok(EvalVal::Bool(present))
            }
            IrExpr::InSet { expr, values } => {
                let v = self.eval_node(expr, req, pool, slots)?;
                let s = match v {
                    EvalVal::Str(s) => Some(s),
                    EvalVal::OptStr(s) => s,
                    _ => return Err(EvalAbort),
                };
                Ok(EvalVal::Bool(s.is_some_and(|needle| {
                    values.iter().any(|candidate| candidate.as_str() == needle)
                })))
            }
            IrExpr::InOrgList { expr, list_idx } => {
                let v = self.eval_node(expr, req, pool, slots)?;
                let s = match v {
                    EvalVal::Str(s) => Some(s),
                    EvalVal::OptStr(s) => s,
                    _ => return Err(EvalAbort),
                };
                let members = &self.org_lists[*list_idx];
                Ok(EvalVal::Bool(
                    s.is_some_and(|needle| members.contains(needle)),
                ))
            }
            IrExpr::InAppList { expr, list_idx } => {
                let v = self.eval_node(expr, req, pool, slots)?;
                let s = match v {
                    EvalVal::Str(s) => Some(s),
                    EvalVal::OptStr(s) => s,
                    _ => return Err(EvalAbort),
                };
                let members = &self.app_lists[*list_idx];
                Ok(EvalVal::Bool(
                    s.is_some_and(|needle| members.contains(needle)),
                ))
            }
            IrExpr::HrwRankAt(depth_expr) => {
                let d = self.eval_node(depth_expr, req, pool, slots)?.as_num()?;
                if !d.is_finite() || d < 0.0 || pool.prefix_chunk_hashes.is_empty() {
                    return Ok(EvalVal::OptNum(None));
                }
                let idx = d.trunc() as usize;
                let Some(&chunk_hash) = pool.prefix_chunk_hashes.get(idx) else {
                    return Ok(EvalVal::OptNum(None));
                };
                let rank = hrw_rank_in_candidates(chunk_hash, pool.pool_id, pool.candidate_pool_ids);
                Ok(EvalVal::OptNum(Some(rank as f64)))
            }
            IrExpr::HrwScoreAt(depth_expr) => {
                let d = self.eval_node(depth_expr, req, pool, slots)?.as_num()?;
                if !d.is_finite() || d < 0.0 || pool.prefix_chunk_hashes.is_empty() {
                    return Ok(EvalVal::OptNum(None));
                }
                let idx = d.trunc() as usize;
                let Some(&chunk_hash) = pool.prefix_chunk_hashes.get(idx) else {
                    return Ok(EvalVal::OptNum(None));
                };
                Ok(EvalVal::OptNum(Some(hrw_score_unit(hrw_weight(
                    chunk_hash,
                    pool.pool_id,
                )))))
            }
            IrExpr::HrwRankBy(key_expr) => {
                let key = match self.eval_node(key_expr, req, pool, slots)? {
                    EvalVal::Str(s) => s,
                    _ => return Err(EvalAbort),
                };
                let key_hash = hrw_key_hash_str(key);
                let rank = hrw_rank_in_candidates(key_hash, pool.pool_id, pool.candidate_pool_ids);
                Ok(EvalVal::Num(rank as f64))
            }
            IrExpr::HrwScoreBy(key_expr) => {
                let key = match self.eval_node(key_expr, req, pool, slots)? {
                    EvalVal::Str(s) => s,
                    _ => return Err(EvalAbort),
                };
                let key_hash = hrw_key_hash_str(key);
                Ok(EvalVal::Num(hrw_score_unit(hrw_weight(
                    key_hash,
                    pool.pool_id,
                ))))
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct EvalAbort;

#[derive(Clone, Copy, Debug)]
enum EvalVal<'a> {
    Num(f64),
    Bool(bool),
    Str(&'a str),
    OptNum(Option<f64>),
    OptBool(Option<bool>),
    OptStr(Option<&'a str>),
    Score(Option<f64>),
}

impl<'a> EvalVal<'a> {
    #[inline]
    fn as_num(self) -> Result<f64, EvalAbort> {
        match self {
            Self::Num(v) => check_finite(v),
            _ => Err(EvalAbort),
        }
    }

    #[inline]
    fn as_opt_num(self) -> Result<Option<f64>, EvalAbort> {
        match self {
            Self::Num(v) => Ok(Some(check_finite(v)?)),
            Self::OptNum(v) => Ok(v),
            _ => Err(EvalAbort),
        }
    }

    #[inline]
    fn as_bool(self) -> Result<bool, EvalAbort> {
        match self {
            Self::Bool(b) => Ok(b),
            _ => Err(EvalAbort),
        }
    }
}

#[inline]
fn check_finite(v: f64) -> Result<f64, EvalAbort> {
    if v.is_finite() { Ok(v) } else { Err(EvalAbort) }
}

#[inline]
fn promote_to_score(v: EvalVal<'_>) -> Result<EvalVal<'_>, EvalAbort> {
    match v {
        EvalVal::Num(n) => Ok(EvalVal::Score(Some(check_finite(n)?))),
        EvalVal::Score(s) => Ok(EvalVal::Score(s)),
        _ => Err(EvalAbort),
    }
}

#[inline]
fn num_eq(a: f64, b: f64) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() <= FLOAT_EQ_EPSILON
}

#[inline]
fn eval_values_eq(a: EvalVal<'_>, b: EvalVal<'_>) -> bool {
    match (a, b) {
        (EvalVal::Num(x), EvalVal::Num(y)) => num_eq(x, y),
        (EvalVal::OptNum(Some(x)), EvalVal::Num(y))
        | (EvalVal::Num(y), EvalVal::OptNum(Some(x))) => num_eq(x, y),
        (EvalVal::OptNum(None), EvalVal::Num(_)) | (EvalVal::Num(_), EvalVal::OptNum(None)) => {
            false
        }
        (EvalVal::OptNum(Some(x)), EvalVal::OptNum(Some(y))) => num_eq(x, y),
        (EvalVal::OptNum(None), EvalVal::OptNum(None)) => true,
        (EvalVal::OptNum(_), EvalVal::OptNum(_)) => false,

        (EvalVal::Bool(x), EvalVal::Bool(y)) => x == y,
        (EvalVal::OptBool(Some(x)), EvalVal::Bool(y))
        | (EvalVal::Bool(y), EvalVal::OptBool(Some(x))) => x == y,
        (EvalVal::OptBool(None), EvalVal::Bool(_)) | (EvalVal::Bool(_), EvalVal::OptBool(None)) => {
            false
        }
        (EvalVal::OptBool(x), EvalVal::OptBool(y)) => x == y,

        (EvalVal::Str(x), EvalVal::Str(y)) => x == y,
        (EvalVal::OptStr(Some(x)), EvalVal::Str(y))
        | (EvalVal::Str(y), EvalVal::OptStr(Some(x))) => x == y,
        (EvalVal::OptStr(None), EvalVal::Str(_)) | (EvalVal::Str(_), EvalVal::OptStr(None)) => {
            false
        }
        (EvalVal::OptStr(x), EvalVal::OptStr(y)) => x == y,

        _ => false,
    }
}

#[inline]
fn match_pattern(val: EvalVal<'_>, pat: &MatchPattern) -> bool {
    match (val, pat) {
        (EvalVal::Str(s), MatchPattern::Str(p)) => s == p.as_str(),
        (EvalVal::OptStr(Some(s)), MatchPattern::Str(p)) => s == p.as_str(),
        (EvalVal::Bool(b), MatchPattern::Bool(p)) => b == *p,
        (EvalVal::OptBool(Some(b)), MatchPattern::Bool(p)) => b == *p,
        (EvalVal::Num(n), MatchPattern::Num(p)) => num_eq(n, *p),
        (EvalVal::OptNum(Some(n)), MatchPattern::Num(p)) => num_eq(n, *p),
        _ => false,
    }
}

// ============================================================================
// Compiled IR
// ============================================================================

#[derive(Clone, Copy, Debug)]
enum ReqField {
    Model,
    OrgId,
    AppId,
    Region,
    SlaTier,
    InputTokens,
    MaxTokens,
    PrefixReuse,
    EstimatedPromptTokens,
    PromptCacheKey,
    Stream,
    HasSession,
}

#[derive(Clone, Copy, Debug)]
enum PoolField {
    VirtualPool,
    Id,
    Region,
    Phase,
    Load,
    Slots,
    KvUtil,
    PrefillQueue,
    RttMs,
    Weight,
    InFlight,
    MaxConcurrency,
    ActivePrefillTokens,
    HrwRank,
    HrwScore,
    IsPinned,
    IsLocalRegion,
}

#[derive(Clone, Copy, Debug)]
enum OrdOp {
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Clone, Copy, Debug)]
enum ArithOp {
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Clone, Copy, Debug)]
enum UnaryMathOp {
    Abs,
    Log1p,
    Exp,
    Sqrt,
}

#[derive(Clone, Copy, Debug)]
enum BinaryMathOp {
    Min,
    Max,
    Hinge,
    Pow,
}

#[derive(Clone, Debug)]
enum MatchPattern {
    Str(String),
    Bool(bool),
    Num(f64),
}

#[derive(Clone, Debug)]
enum IrExpr {
    NumLit(f64),
    BoolLit(bool),
    StrLit(String),
    Reject,
    Var(usize),
    Let {
        slot: usize,
        value: Box<IrExpr>,
        body: Box<IrExpr>,
    },
    ReqField(ReqField),
    ReqParamNum(String),
    ReqParamStr(String),
    ReqParamBool(String),
    ReqHasParam(String),
    PoolField(PoolField),
    Not(Box<IrExpr>),
    Neg(Box<IrExpr>),
    And(Box<IrExpr>, Box<IrExpr>),
    Or(Box<IrExpr>, Box<IrExpr>),
    Eq {
        lhs: Box<IrExpr>,
        rhs: Box<IrExpr>,
        negated: bool,
    },
    Ord {
        op: OrdOp,
        lhs: Box<IrExpr>,
        rhs: Box<IrExpr>,
    },
    Arith {
        op: ArithOp,
        lhs: Box<IrExpr>,
        rhs: Box<IrExpr>,
    },
    If {
        cond: Box<IrExpr>,
        then_branch: Box<IrExpr>,
        else_branch: Box<IrExpr>,
        promotes_to_score: bool,
    },
    Match {
        scrutinee: Box<IrExpr>,
        arms: Vec<(MatchPattern, IrExpr)>,
        default: Box<IrExpr>,
        promotes_to_score: bool,
    },
    UnaryMath {
        op: UnaryMathOp,
        arg: Box<IrExpr>,
    },
    BinaryMath {
        op: BinaryMathOp,
        a: Box<IrExpr>,
        b: Box<IrExpr>,
    },
    Clamp {
        x: Box<IrExpr>,
        lo: Box<IrExpr>,
        hi: Box<IrExpr>,
    },
    Coalesce {
        opt: Box<IrExpr>,
        default: Box<IrExpr>,
    },
    Has(Box<IrExpr>),
    InSet {
        expr: Box<IrExpr>,
        values: Box<[String]>,
    },
    InOrgList {
        expr: Box<IrExpr>,
        list_idx: usize,
    },
    InAppList {
        expr: Box<IrExpr>,
        list_idx: usize,
    },
    HrwRankAt(Box<IrExpr>),
    HrwScoreAt(Box<IrExpr>),
    HrwRankBy(Box<IrExpr>),
    HrwScoreBy(Box<IrExpr>),
}

fn is_unconditional_reject(expr: &IrExpr) -> bool {
    match expr {
        IrExpr::Reject => true,
        IrExpr::Let { body, .. } => is_unconditional_reject(body),
        _ => false,
    }
}

// ============================================================================
// Lexer
// ============================================================================

#[derive(Clone, Debug, PartialEq)]
enum TokenKind {
    Ident(String),
    Number(f64),
    String(String),
    LParen,
    RParen,
    Comma,
    Semi,
    Dot,
    Plus,
    Minus,
    Star,
    Slash,
    Bang,
    Eq,
    EqEq,
    BangEq,
    Lt,
    Le,
    Gt,
    Ge,
    AndAnd,
    OrOr,
    FatArrow,
    Eof,
}

#[derive(Clone, Debug)]
struct Token {
    kind: TokenKind,
    pos: usize,
}

fn lex(src: &str) -> Result<Vec<Token>, SelectorError> {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut tokens = Vec::new();

    while i < bytes.len() {
        let b = bytes[i];
        // Skip ASCII whitespace.
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Skip `//` line comments.
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }

        let pos = i;

        // String literal ('...' or "...").
        if b == b'\'' || b == b'"' {
            let quote = b;
            i += 1;
            let mut out = String::new();
            let mut closed = false;
            while i < bytes.len() {
                let c = bytes[i];
                if c == quote {
                    i += 1;
                    closed = true;
                    break;
                }
                if c == b'\\' {
                    i += 1;
                    if i >= bytes.len() {
                        return Err(SelectorError::Parse {
                            position: pos,
                            message: "unterminated escape in string literal".to_owned(),
                        });
                    }
                    let esc = bytes[i];
                    i += 1;
                    match esc {
                        b'\\' => out.push('\\'),
                        b'\'' => out.push('\''),
                        b'"' => out.push('"'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        other => {
                            return Err(SelectorError::Parse {
                                position: i - 1,
                                message: format!("unknown escape sequence `\\{}`", other as char),
                            });
                        }
                    }
                } else {
                    let ch = src[i..]
                        .chars()
                        .next()
                        .ok_or_else(|| SelectorError::Parse {
                            position: i,
                            message: "invalid utf-8 in string literal".to_owned(),
                        })?;
                    out.push(ch);
                    i += ch.len_utf8();
                }
            }
            if !closed {
                return Err(SelectorError::Parse {
                    position: pos,
                    message: "unterminated string literal".to_owned(),
                });
            }
            tokens.push(Token {
                kind: TokenKind::String(out),
                pos,
            });
            continue;
        }

        // Numeric literal (digits, optional decimal, optional scientific exponent).
        if b.is_ascii_digit() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b'.' {
                if i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit() {
                    i += 1;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                } else {
                    return Err(SelectorError::Parse {
                        position: i,
                        message: "expected digits after decimal point".to_owned(),
                    });
                }
            }
            if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
                i += 1;
                if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                    i += 1;
                }
                let exp_start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if i == exp_start {
                    return Err(SelectorError::Parse {
                        position: start,
                        message: "invalid exponent in numeric literal".to_owned(),
                    });
                }
            }
            let slice = &src[start..i];
            let val: f64 = slice.parse().map_err(|_| SelectorError::Parse {
                position: start,
                message: format!("invalid numeric literal `{slice}`"),
            })?;
            if !val.is_finite() {
                return Err(SelectorError::Parse {
                    position: start,
                    message: format!("non-finite numeric literal `{slice}`"),
                });
            }
            tokens.push(Token {
                kind: TokenKind::Number(val),
                pos,
            });
            continue;
        }

        // Identifier or keyword.
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            tokens.push(Token {
                kind: TokenKind::Ident(src[start..i].to_owned()),
                pos,
            });
            continue;
        }

        // Two-character operators.
        let next = bytes.get(i + 1).copied();
        let two = match (b, next) {
            (b'|', Some(b'|')) => Some(TokenKind::OrOr),
            (b'&', Some(b'&')) => Some(TokenKind::AndAnd),
            (b'=', Some(b'=')) => Some(TokenKind::EqEq),
            (b'!', Some(b'=')) => Some(TokenKind::BangEq),
            (b'<', Some(b'=')) => Some(TokenKind::Le),
            (b'>', Some(b'=')) => Some(TokenKind::Ge),
            (b'=', Some(b'>')) => Some(TokenKind::FatArrow),
            _ => None,
        };
        if let Some(kind) = two {
            i += 2;
            tokens.push(Token { kind, pos });
            continue;
        }

        // Single-character punctuation / operators.
        let one = match b {
            b'(' => TokenKind::LParen,
            b')' => TokenKind::RParen,
            b',' => TokenKind::Comma,
            b';' => TokenKind::Semi,
            b'.' => TokenKind::Dot,
            b'+' => TokenKind::Plus,
            b'-' => TokenKind::Minus,
            b'*' => TokenKind::Star,
            b'/' => TokenKind::Slash,
            b'!' => TokenKind::Bang,
            b'=' => TokenKind::Eq,
            b'<' => TokenKind::Lt,
            b'>' => TokenKind::Gt,
            other => {
                return Err(SelectorError::Parse {
                    position: pos,
                    message: format!("unexpected character `{}`", other as char),
                });
            }
        };
        i += 1;
        tokens.push(Token { kind: one, pos });
    }

    tokens.push(Token {
        kind: TokenKind::Eof,
        pos: src.len(),
    });
    Ok(tokens)
}

// ============================================================================
// Parsed AST & Recursive-Descent Parser
// ============================================================================

#[derive(Clone, Debug)]
enum AstPattern {
    Str(String),
    Bool(bool),
    Num(f64),
    Wildcard,
}

#[derive(Clone, Debug)]
enum AstExpr {
    Num(f64),
    Bool(bool),
    Str(String),
    Reject,
    Ident(String),
    Field {
        object: String,
        field: String,
    },
    MethodCall {
        object: String,
        method: String,
        args: Vec<AstExpr>,
    },
    Call {
        name: String,
        args: Vec<AstExpr>,
    },
    Let {
        name: String,
        value: Box<AstExpr>,
        body: Box<AstExpr>,
    },
    If {
        cond: Box<AstExpr>,
        then_branch: Box<AstExpr>,
        else_branch: Box<AstExpr>,
    },
    Match {
        scrutinee: Box<AstExpr>,
        arms: Vec<(AstPattern, AstExpr)>,
    },
    Unary {
        op: UnaryAstOp,
        expr: Box<AstExpr>,
    },
    Binary {
        op: BinaryAstOp,
        lhs: Box<AstExpr>,
        rhs: Box<AstExpr>,
    },
}

#[derive(Clone, Copy, Debug)]
enum UnaryAstOp {
    Not,
    Neg,
}

#[derive(Clone, Copy, Debug)]
enum BinaryAstOp {
    Or,
    And,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Add,
    Sub,
    Mul,
    Div,
}

struct Parser<'a> {
    tokens: &'a [Token],
    idx: usize,
}

impl<'a> Parser<'a> {
    fn new(tokens: &'a [Token]) -> Self {
        Self { tokens, idx: 0 }
    }

    fn peek(&self) -> &Token {
        &self.tokens[self.idx]
    }

    fn peek_next(&self) -> Option<&Token> {
        self.tokens.get(self.idx + 1)
    }

    fn advance(&mut self) -> &Token {
        let tok = &self.tokens[self.idx];
        if self.idx + 1 < self.tokens.len() {
            self.idx += 1;
        }
        tok
    }

    fn expect(&mut self, expected: &TokenKind, label: &str) -> Result<(), SelectorError> {
        if &self.peek().kind == expected {
            self.advance();
            Ok(())
        } else {
            Err(SelectorError::Parse {
                position: self.peek().pos,
                message: format!("expected {label}, found {:?}", self.peek().kind),
            })
        }
    }

    fn expect_eof(&self) -> Result<(), SelectorError> {
        if self.peek().kind == TokenKind::Eof {
            Ok(())
        } else {
            Err(SelectorError::Parse {
                position: self.peek().pos,
                message: format!("unexpected trailing token {:?}", self.peek().kind),
            })
        }
    }

    fn check_depth(&self, depth: usize) -> Result<(), SelectorError> {
        // Bound parser recursion tightly to prevent stack overflow on hostile input.
        if depth > MAX_AST_DEPTH + 4 {
            return Err(SelectorError::AstTooDeep {
                max_depth: MAX_AST_DEPTH,
            });
        }
        Ok(())
    }

    fn parse_expr(&mut self, depth: usize) -> Result<AstExpr, SelectorError> {
        self.check_depth(depth)?;
        if matches!(&self.peek().kind, TokenKind::Ident(s) if s == "let") {
            return self.parse_let(depth);
        }
        self.parse_or(depth)
    }

    fn parse_let(&mut self, depth: usize) -> Result<AstExpr, SelectorError> {
        self.advance(); // consume `let`
        let (name, pos) = match &self.peek().kind {
            TokenKind::Ident(s) => (s.clone(), self.peek().pos),
            other => {
                return Err(SelectorError::Parse {
                    position: self.peek().pos,
                    message: format!("expected identifier after `let`, found {other:?}"),
                });
            }
        };
        if is_reserved_keyword(&name) {
            return Err(SelectorError::Parse {
                position: pos,
                message: format!("cannot bind reserved keyword `{name}` in `let`"),
            });
        }
        self.advance();
        self.expect(&TokenKind::Eq, "`=` in `let` binding")?;
        let value = self.parse_expr(depth + 1)?;
        self.expect(&TokenKind::Semi, "`;` after `let` binding")?;
        let body = self.parse_expr(depth + 1)?;
        Ok(AstExpr::Let {
            name,
            value: Box::new(value),
            body: Box::new(body),
        })
    }

    fn parse_or(&mut self, depth: usize) -> Result<AstExpr, SelectorError> {
        let mut lhs = self.parse_and(depth)?;
        while self.peek().kind == TokenKind::OrOr {
            self.advance();
            let rhs = self.parse_and(depth + 1)?;
            lhs = AstExpr::Binary {
                op: BinaryAstOp::Or,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_and(&mut self, depth: usize) -> Result<AstExpr, SelectorError> {
        let mut lhs = self.parse_equality(depth)?;
        while self.peek().kind == TokenKind::AndAnd {
            self.advance();
            let rhs = self.parse_equality(depth + 1)?;
            lhs = AstExpr::Binary {
                op: BinaryAstOp::And,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_equality(&mut self, depth: usize) -> Result<AstExpr, SelectorError> {
        let mut lhs = self.parse_comparison(depth)?;
        loop {
            let op = match self.peek().kind {
                TokenKind::EqEq => BinaryAstOp::Eq,
                TokenKind::BangEq => BinaryAstOp::Ne,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_comparison(depth + 1)?;
            lhs = AstExpr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_comparison(&mut self, depth: usize) -> Result<AstExpr, SelectorError> {
        let mut lhs = self.parse_additive(depth)?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Lt => BinaryAstOp::Lt,
                TokenKind::Le => BinaryAstOp::Le,
                TokenKind::Gt => BinaryAstOp::Gt,
                TokenKind::Ge => BinaryAstOp::Ge,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_additive(depth + 1)?;
            lhs = AstExpr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_additive(&mut self, depth: usize) -> Result<AstExpr, SelectorError> {
        let mut lhs = self.parse_multiplicative(depth)?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Plus => BinaryAstOp::Add,
                TokenKind::Minus => BinaryAstOp::Sub,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_multiplicative(depth + 1)?;
            lhs = AstExpr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_multiplicative(&mut self, depth: usize) -> Result<AstExpr, SelectorError> {
        let mut lhs = self.parse_unary(depth)?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Star => BinaryAstOp::Mul,
                TokenKind::Slash => BinaryAstOp::Div,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_unary(depth + 1)?;
            lhs = AstExpr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self, depth: usize) -> Result<AstExpr, SelectorError> {
        self.check_depth(depth)?;
        match self.peek().kind {
            TokenKind::Bang => {
                self.advance();
                let expr = self.parse_unary(depth + 1)?;
                Ok(AstExpr::Unary {
                    op: UnaryAstOp::Not,
                    expr: Box::new(expr),
                })
            }
            TokenKind::Minus => {
                self.advance();
                let expr = self.parse_unary(depth + 1)?;
                Ok(AstExpr::Unary {
                    op: UnaryAstOp::Neg,
                    expr: Box::new(expr),
                })
            }
            _ => self.parse_primary(depth),
        }
    }

    fn parse_primary(&mut self, depth: usize) -> Result<AstExpr, SelectorError> {
        self.check_depth(depth)?;
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Number(v) => {
                self.advance();
                Ok(AstExpr::Num(v))
            }
            TokenKind::String(s) => {
                self.advance();
                Ok(AstExpr::Str(s))
            }
            TokenKind::LParen => {
                self.advance();
                let inner = self.parse_expr(depth + 1)?;
                self.expect(&TokenKind::RParen, "`)`")?;
                Ok(inner)
            }
            TokenKind::Ident(ident) => {
                self.advance();
                match ident.as_str() {
                    "true" => Ok(AstExpr::Bool(true)),
                    "false" => Ok(AstExpr::Bool(false)),
                    "reject" => Ok(AstExpr::Reject),
                    "if" => self.parse_if(depth),
                    "match" => self.parse_match(depth),
                    _ => {
                        if self.peek().kind == TokenKind::Dot {
                            self.advance();
                            let field = match &self.peek().kind {
                                TokenKind::Ident(f) => f.clone(),
                                other => {
                                    return Err(SelectorError::Parse {
                                        position: self.peek().pos,
                                        message: format!(
                                            "expected field name after `.`, found {other:?}"
                                        ),
                                    });
                                }
                            };
                            self.advance();
                            if self.peek().kind == TokenKind::LParen {
                                let args = self.parse_arg_list(depth + 1)?;
                                Ok(AstExpr::MethodCall {
                                    object: ident,
                                    method: field,
                                    args,
                                })
                            } else {
                                Ok(AstExpr::Field {
                                    object: ident,
                                    field,
                                })
                            }
                        } else if self.peek().kind == TokenKind::LParen {
                            let args = self.parse_arg_list(depth + 1)?;
                            Ok(AstExpr::Call { name: ident, args })
                        } else {
                            Ok(AstExpr::Ident(ident))
                        }
                    }
                }
            }
            other => Err(SelectorError::Parse {
                position: tok.pos,
                message: format!("expected expression, found {other:?}"),
            }),
        }
    }

    fn parse_arg_list(&mut self, depth: usize) -> Result<Vec<AstExpr>, SelectorError> {
        self.expect(&TokenKind::LParen, "`(`")?;
        let mut args = Vec::new();
        if self.peek().kind != TokenKind::RParen {
            loop {
                args.push(self.parse_expr(depth)?);
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                    if self.peek().kind == TokenKind::RParen {
                        break;
                    }
                } else {
                    break;
                }
            }
        }
        self.expect(&TokenKind::RParen, "`)`")?;
        Ok(args)
    }

    fn parse_if(&mut self, depth: usize) -> Result<AstExpr, SelectorError> {
        self.expect(&TokenKind::LParen, "`(` after `if`")?;
        let cond = self.parse_expr(depth + 1)?;
        self.expect(&TokenKind::Comma, "`,` after `if` condition")?;
        let then_branch = self.parse_expr(depth + 1)?;
        self.expect(&TokenKind::Comma, "`,` after `if` then-branch")?;
        let else_branch = self.parse_expr(depth + 1)?;
        if self.peek().kind == TokenKind::Comma {
            self.advance();
        }
        self.expect(&TokenKind::RParen, "`)` after `if` else-branch")?;
        Ok(AstExpr::If {
            cond: Box::new(cond),
            then_branch: Box::new(then_branch),
            else_branch: Box::new(else_branch),
        })
    }

    fn parse_match(&mut self, depth: usize) -> Result<AstExpr, SelectorError> {
        self.expect(&TokenKind::LParen, "`(` after `match`")?;
        let scrutinee = self.parse_expr(depth + 1)?;
        self.expect(&TokenKind::Comma, "`,` after `match` scrutinee")?;
        let mut arms = Vec::new();
        loop {
            if self.peek().kind == TokenKind::RParen {
                break;
            }
            let pat = self.parse_pattern()?;
            self.expect(&TokenKind::FatArrow, "`=>` in `match` arm")?;
            let expr = self.parse_expr(depth + 1)?;
            arms.push((pat, expr));
            if self.peek().kind == TokenKind::Comma {
                self.advance();
                if self.peek().kind == TokenKind::RParen {
                    break;
                }
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RParen, "`)` closing `match`")?;
        Ok(AstExpr::Match {
            scrutinee: Box::new(scrutinee),
            arms,
        })
    }

    fn parse_pattern(&mut self) -> Result<AstPattern, SelectorError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::String(s) => {
                self.advance();
                Ok(AstPattern::Str(s))
            }
            TokenKind::Number(n) => {
                self.advance();
                Ok(AstPattern::Num(n))
            }
            TokenKind::Minus => {
                if let Some(Token {
                    kind: TokenKind::Number(n),
                    ..
                }) = self.peek_next()
                {
                    let n = *n;
                    self.advance();
                    self.advance();
                    Ok(AstPattern::Num(-n))
                } else {
                    Err(SelectorError::Parse {
                        position: tok.pos,
                        message: "expected numeric literal after `-` in `match` pattern".to_owned(),
                    })
                }
            }
            TokenKind::Ident(ref s) if s == "_" => {
                self.advance();
                Ok(AstPattern::Wildcard)
            }
            TokenKind::Ident(ref s) if s == "true" => {
                self.advance();
                Ok(AstPattern::Bool(true))
            }
            TokenKind::Ident(ref s) if s == "false" => {
                self.advance();
                Ok(AstPattern::Bool(false))
            }
            other => Err(SelectorError::Parse {
                position: tok.pos,
                message: format!("expected literal or `_` pattern in `match`, found {other:?}"),
            }),
        }
    }
}

fn is_reserved_keyword(name: &str) -> bool {
    matches!(
        name,
        "true" | "false" | "reject" | "let" | "if" | "match" | "in" | "req" | "pool" | "_"
    )
}

// ============================================================================
// Compiler, Type Checker & Static Analyzer
// ============================================================================

#[derive(Clone, Debug)]
struct LocalBinding {
    name: String,
    slot: usize,
    ty: ExprType,
    is_vp_alias: bool,
}

struct Compiler<'a> {
    org_lists: &'a BTreeMap<String, BTreeSet<String>>,
    app_lists: &'a BTreeMap<String, BTreeSet<String>>,
    org_list_indices: BTreeMap<String, usize>,
    app_list_indices: BTreeMap<String, usize>,
    compiled_org_lists: Vec<BTreeSet<String>>,
    compiled_app_lists: Vec<BTreeSet<String>>,
    locals: Vec<LocalBinding>,
    node_count: usize,
    inputs: SelectorInputs,
}

impl<'a> Compiler<'a> {
    fn new(
        org_lists: &'a BTreeMap<String, BTreeSet<String>>,
        app_lists: &'a BTreeMap<String, BTreeSet<String>>,
    ) -> Self {
        Self {
            org_lists,
            app_lists,
            org_list_indices: BTreeMap::new(),
            app_list_indices: BTreeMap::new(),
            compiled_org_lists: Vec::new(),
            compiled_app_lists: Vec::new(),
            locals: Vec::new(),
            node_count: 0,
            inputs: SelectorInputs::default(),
        }
    }

    fn bump_node(&mut self, depth: usize) -> Result<(), SelectorError> {
        if depth > MAX_AST_DEPTH {
            return Err(SelectorError::AstTooDeep {
                max_depth: MAX_AST_DEPTH,
            });
        }
        self.node_count += 1;
        if self.node_count > MAX_AST_NODES {
            return Err(SelectorError::TooManyNodes {
                max_nodes: MAX_AST_NODES,
            });
        }
        Ok(())
    }

    fn intern_org_list(&mut self, name: &str) -> Result<usize, SelectorError> {
        if let Some(&idx) = self.org_list_indices.get(name) {
            return Ok(idx);
        }
        let members = self
            .org_lists
            .get(name)
            .ok_or_else(|| SelectorError::UnknownOrgList {
                list: name.to_owned(),
            })?;
        let idx = self.compiled_org_lists.len();
        self.compiled_org_lists.push(members.clone());
        self.org_list_indices.insert(name.to_owned(), idx);
        Ok(idx)
    }

    fn intern_app_list(&mut self, name: &str) -> Result<usize, SelectorError> {
        if let Some(&idx) = self.app_list_indices.get(name) {
            return Ok(idx);
        }
        let members = self
            .app_lists
            .get(name)
            .ok_or_else(|| SelectorError::UnknownAppList {
                list: name.to_owned(),
            })?;
        let idx = self.compiled_app_lists.len();
        self.compiled_app_lists.push(members.clone());
        self.app_list_indices.insert(name.to_owned(), idx);
        Ok(idx)
    }

    /// Returns `(compiled_ir, inferred_type, is_pool_vp_alias)`.
    fn compile_expr(
        &mut self,
        expr: &AstExpr,
        depth: usize,
    ) -> Result<(IrExpr, ExprType, bool), SelectorError> {
        self.bump_node(depth)?;
        match expr {
            AstExpr::Num(v) => Ok((IrExpr::NumLit(*v), ExprType::Num, false)),
            AstExpr::Bool(b) => Ok((IrExpr::BoolLit(*b), ExprType::Bool, false)),
            AstExpr::Str(s) => Ok((IrExpr::StrLit(s.clone()), ExprType::Str, false)),
            AstExpr::Reject => Ok((IrExpr::Reject, ExprType::Score, false)),
            AstExpr::Ident(name) => {
                let binding = self
                    .locals
                    .iter()
                    .rev()
                    .find(|b| b.name == *name)
                    .ok_or_else(|| SelectorError::UnknownIdentifier { name: name.clone() })?;
                Ok((IrExpr::Var(binding.slot), binding.ty, binding.is_vp_alias))
            }
            AstExpr::Field { object, field } => self.compile_field(object, field),
            AstExpr::MethodCall {
                object,
                method,
                args,
            } => self.compile_method_call(object, method, args),
            AstExpr::Call { name, args } => self.compile_call(name, args, depth),
            AstExpr::Let { name, value, body } => {
                let (val_ir, val_ty, is_vp_alias) = self.compile_expr(value, depth + 1)?;
                let slot = self.locals.len();
                if slot >= MAX_LET_SLOTS {
                    return Err(SelectorError::AstTooDeep {
                        max_depth: MAX_AST_DEPTH,
                    });
                }
                self.locals.push(LocalBinding {
                    name: name.clone(),
                    slot,
                    ty: val_ty,
                    is_vp_alias,
                });
                let result = self.compile_expr(body, depth + 1);
                self.locals.pop();
                let (body_ir, body_ty, body_vp_alias) = result?;
                Ok((
                    IrExpr::Let {
                        slot,
                        value: Box::new(val_ir),
                        body: Box::new(body_ir),
                    },
                    body_ty,
                    body_vp_alias,
                ))
            }
            AstExpr::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let (cond_ir, cond_ty, _) = self.compile_expr(cond, depth + 1)?;
                if cond_ty != ExprType::Bool {
                    return Err(SelectorError::TypeMismatch {
                        context: "if condition",
                        expected: "Bool".to_owned(),
                        found: cond_ty.to_string(),
                    });
                }
                let (then_ir, then_ty, then_vp) = self.compile_expr(then_branch, depth + 1)?;
                let (else_ir, else_ty, else_vp) = self.compile_expr(else_branch, depth + 1)?;
                let (unified, promotes_to_score) =
                    unify_branch_types("if branches", then_ty, else_ty)?;
                Ok((
                    IrExpr::If {
                        cond: Box::new(cond_ir),
                        then_branch: Box::new(then_ir),
                        else_branch: Box::new(else_ir),
                        promotes_to_score,
                    },
                    unified,
                    then_vp && else_vp,
                ))
            }
            AstExpr::Match { scrutinee, arms } => self.compile_match(scrutinee, arms, depth),
            AstExpr::Unary { op, expr } => {
                let (inner_ir, inner_ty, _) = self.compile_expr(expr, depth + 1)?;
                match op {
                    UnaryAstOp::Not => {
                        if inner_ty != ExprType::Bool {
                            return Err(SelectorError::TypeMismatch {
                                context: "unary `!`",
                                expected: "Bool".to_owned(),
                                found: inner_ty.to_string(),
                            });
                        }
                        Ok((IrExpr::Not(Box::new(inner_ir)), ExprType::Bool, false))
                    }
                    UnaryAstOp::Neg => {
                        if inner_ty != ExprType::Num {
                            return Err(SelectorError::TypeMismatch {
                                context: "unary `-`",
                                expected: "Num".to_owned(),
                                found: inner_ty.to_string(),
                            });
                        }
                        Ok((IrExpr::Neg(Box::new(inner_ir)), ExprType::Num, false))
                    }
                }
            }
            AstExpr::Binary { op, lhs, rhs } => self.compile_binary(*op, lhs, rhs, depth),
        }
    }

    fn compile_field(
        &mut self,
        object: &str,
        field: &str,
    ) -> Result<(IrExpr, ExprType, bool), SelectorError> {
        match object {
            "req" => {
                let (rf, ty) = match field {
                    "model" => (ReqField::Model, ExprType::OptStr),
                    "org_id" => (ReqField::OrgId, ExprType::OptStr),
                    "app_id" => (ReqField::AppId, ExprType::OptStr),
                    "region" => (ReqField::Region, ExprType::OptStr),
                    "sla_tier" => (ReqField::SlaTier, ExprType::OptStr),
                    "input_tokens" => (ReqField::InputTokens, ExprType::OptNum),
                    "max_tokens" => (ReqField::MaxTokens, ExprType::OptNum),
                    "prefix_reuse" => (ReqField::PrefixReuse, ExprType::OptNum),
                    "estimated_prompt_tokens" => {
                        (ReqField::EstimatedPromptTokens, ExprType::OptNum)
                    }
                    "prompt_cache_key" => (ReqField::PromptCacheKey, ExprType::OptStr),
                    "stream" => (ReqField::Stream, ExprType::OptBool),
                    "has_session" => (ReqField::HasSession, ExprType::Bool),
                    other => {
                        return Err(SelectorError::UnknownField {
                            object: "req",
                            field: other.to_owned(),
                        });
                    }
                };
                Ok((IrExpr::ReqField(rf), ty, false))
            }
            "pool" => {
                let (pf, ty, is_vp) = match field {
                    "vp" | "virtual_pool" => (PoolField::VirtualPool, ExprType::Str, true),
                    "id" => (PoolField::Id, ExprType::Str, false),
                    "region" => (PoolField::Region, ExprType::Str, false),
                    "phase" => (PoolField::Phase, ExprType::Str, false),
                    "load" => (PoolField::Load, ExprType::Num, false),
                    "slots" => (PoolField::Slots, ExprType::Num, false),
                    "kv_util" => {
                        self.inputs.reads_kv = true;
                        (PoolField::KvUtil, ExprType::Num, false)
                    }
                    "prefill_queue" => {
                        self.inputs.reads_prefill_queue = true;
                        (PoolField::PrefillQueue, ExprType::Num, false)
                    }
                    "rtt_ms" => {
                        self.inputs.reads_rtt = true;
                        (PoolField::RttMs, ExprType::Num, false)
                    }
                    "weight" => (PoolField::Weight, ExprType::Num, false),
                    "in_flight" => (PoolField::InFlight, ExprType::Num, false),
                    "max_concurrency" => (PoolField::MaxConcurrency, ExprType::OptNum, false),
                    "active_prefill_tokens" => {
                        self.inputs.reads_active_prefill_tokens = true;
                        (PoolField::ActivePrefillTokens, ExprType::OptNum, false)
                    }
                    "hrw_rank" => {
                        self.inputs.reads_hrw = true;
                        (PoolField::HrwRank, ExprType::OptNum, false)
                    }
                    "hrw_score" => {
                        self.inputs.reads_hrw = true;
                        (PoolField::HrwScore, ExprType::OptNum, false)
                    }
                    "is_pinned" => {
                        self.inputs.reads_affinity = true;
                        (PoolField::IsPinned, ExprType::Bool, false)
                    }
                    "is_local_region" => (PoolField::IsLocalRegion, ExprType::Bool, false),
                    other => {
                        return Err(SelectorError::UnknownField {
                            object: "pool",
                            field: other.to_owned(),
                        });
                    }
                };
                Ok((IrExpr::PoolField(pf), ty, is_vp))
            }
            other => Err(SelectorError::UnknownIdentifier {
                name: other.to_owned(),
            }),
        }
    }

    fn compile_method_call(
        &mut self,
        object: &str,
        method: &str,
        args: &[AstExpr],
    ) -> Result<(IrExpr, ExprType, bool), SelectorError> {
        if object != "req" {
            return Err(SelectorError::UnknownFunction {
                name: format!("{object}.{method}"),
            });
        }
        let key = expect_single_param_key_arg(&format!("req.{method}"), args)?;
        match method {
            "param_num" => Ok((IrExpr::ReqParamNum(key), ExprType::OptNum, false)),
            "param_str" => Ok((IrExpr::ReqParamStr(key), ExprType::OptStr, false)),
            "param_bool" => Ok((IrExpr::ReqParamBool(key), ExprType::OptBool, false)),
            "has_param" => Ok((IrExpr::ReqHasParam(key), ExprType::Bool, false)),
            other => Err(SelectorError::UnknownFunction {
                name: format!("req.{other}"),
            }),
        }
    }

    fn compile_call(
        &mut self,
        name: &str,
        args: &[AstExpr],
        depth: usize,
    ) -> Result<(IrExpr, ExprType, bool), SelectorError> {
        match name {
            "abs" | "log1p" | "exp" | "sqrt" => {
                if args.len() != 1 {
                    return Err(SelectorError::InvalidArity {
                        name: name.to_owned(),
                        expected: "1",
                        got: args.len(),
                    });
                }
                let (arg_ir, arg_ty, _) = self.compile_expr(&args[0], depth + 1)?;
                if arg_ty != ExprType::Num {
                    return Err(SelectorError::TypeMismatch {
                        context: "math function argument",
                        expected: "Num".to_owned(),
                        found: arg_ty.to_string(),
                    });
                }
                let op = match name {
                    "abs" => UnaryMathOp::Abs,
                    "log1p" => UnaryMathOp::Log1p,
                    "exp" => UnaryMathOp::Exp,
                    "sqrt" => UnaryMathOp::Sqrt,
                    _ => unreachable!(),
                };
                Ok((
                    IrExpr::UnaryMath {
                        op,
                        arg: Box::new(arg_ir),
                    },
                    ExprType::Num,
                    false,
                ))
            }
            "min" | "max" | "hinge" | "pow" => {
                if args.len() != 2 {
                    return Err(SelectorError::InvalidArity {
                        name: name.to_owned(),
                        expected: "2",
                        got: args.len(),
                    });
                }
                let (a_ir, a_ty, _) = self.compile_expr(&args[0], depth + 1)?;
                let (b_ir, b_ty, _) = self.compile_expr(&args[1], depth + 1)?;
                if a_ty != ExprType::Num || b_ty != ExprType::Num {
                    return Err(SelectorError::TypeMismatch {
                        context: "binary math function argument",
                        expected: "(Num, Num)".to_owned(),
                        found: format!("({a_ty}, {b_ty})"),
                    });
                }
                let op = match name {
                    "min" => BinaryMathOp::Min,
                    "max" => BinaryMathOp::Max,
                    "hinge" => BinaryMathOp::Hinge,
                    "pow" => BinaryMathOp::Pow,
                    _ => unreachable!(),
                };
                Ok((
                    IrExpr::BinaryMath {
                        op,
                        a: Box::new(a_ir),
                        b: Box::new(b_ir),
                    },
                    ExprType::Num,
                    false,
                ))
            }
            "clamp" => {
                if args.len() != 3 {
                    return Err(SelectorError::InvalidArity {
                        name: "clamp".to_owned(),
                        expected: "3",
                        got: args.len(),
                    });
                }
                let (x_ir, x_ty, _) = self.compile_expr(&args[0], depth + 1)?;
                let (lo_ir, lo_ty, _) = self.compile_expr(&args[1], depth + 1)?;
                let (hi_ir, hi_ty, _) = self.compile_expr(&args[2], depth + 1)?;
                if x_ty != ExprType::Num || lo_ty != ExprType::Num || hi_ty != ExprType::Num {
                    return Err(SelectorError::TypeMismatch {
                        context: "clamp arguments",
                        expected: "(Num, Num, Num)".to_owned(),
                        found: format!("({x_ty}, {lo_ty}, {hi_ty})"),
                    });
                }
                Ok((
                    IrExpr::Clamp {
                        x: Box::new(x_ir),
                        lo: Box::new(lo_ir),
                        hi: Box::new(hi_ir),
                    },
                    ExprType::Num,
                    false,
                ))
            }
            "coalesce" => {
                if args.len() != 2 {
                    return Err(SelectorError::InvalidArity {
                        name: "coalesce".to_owned(),
                        expected: "2",
                        got: args.len(),
                    });
                }
                let (opt_ir, opt_ty, _) = self.compile_expr(&args[0], depth + 1)?;
                let (def_ir, def_ty, _) = self.compile_expr(&args[1], depth + 1)?;
                let out_ty = match (opt_ty, def_ty) {
                    (ExprType::OptNum, ExprType::Num) => ExprType::Num,
                    (ExprType::OptStr, ExprType::Str) => ExprType::Str,
                    (ExprType::OptBool, ExprType::Bool) => ExprType::Bool,
                    _ => {
                        return Err(SelectorError::TypeMismatch {
                            context: "coalesce arguments",
                            expected: "(OptNum, Num), (OptStr, Str), or (OptBool, Bool)".to_owned(),
                            found: format!("({opt_ty}, {def_ty})"),
                        });
                    }
                };
                Ok((
                    IrExpr::Coalesce {
                        opt: Box::new(opt_ir),
                        default: Box::new(def_ir),
                    },
                    out_ty,
                    false,
                ))
            }
            "has" => {
                if args.len() != 1 {
                    return Err(SelectorError::InvalidArity {
                        name: "has".to_owned(),
                        expected: "1",
                        got: args.len(),
                    });
                }
                let (opt_ir, opt_ty, _) = self.compile_expr(&args[0], depth + 1)?;
                if !matches!(
                    opt_ty,
                    ExprType::OptNum | ExprType::OptStr | ExprType::OptBool
                ) {
                    return Err(SelectorError::TypeMismatch {
                        context: "has argument",
                        expected: "OptNum, OptStr, or OptBool".to_owned(),
                        found: opt_ty.to_string(),
                    });
                }
                Ok((IrExpr::Has(Box::new(opt_ir)), ExprType::Bool, false))
            }
            "has_param" => {
                let key = expect_single_param_key_arg("has_param", args)?;
                Ok((IrExpr::ReqHasParam(key), ExprType::Bool, false))
            }
            "in" => {
                if args.len() < 2 {
                    return Err(SelectorError::InvalidArity {
                        name: "in".to_owned(),
                        expected: "at least 2",
                        got: args.len(),
                    });
                }
                let (target_ir, target_ty, is_vp) = self.compile_expr(&args[0], depth + 1)?;
                if !matches!(target_ty, ExprType::Str | ExprType::OptStr) {
                    return Err(SelectorError::TypeMismatch {
                        context: "in(...) target",
                        expected: "Str or OptStr".to_owned(),
                        found: target_ty.to_string(),
                    });
                }
                let mut values = Vec::with_capacity(args.len() - 1);
                for lit_arg in &args[1..] {
                    match lit_arg {
                        AstExpr::Str(s) => {
                            if is_vp {
                                self.inputs.referenced_virtual_pools.insert(s.clone());
                            }
                            values.push(s.clone());
                        }
                        _ => {
                            return Err(SelectorError::InvalidArgument {
                                context: "in(...)",
                                reason: "set members must be string literals".to_owned(),
                            });
                        }
                    }
                }
                Ok((
                    IrExpr::InSet {
                        expr: Box::new(target_ir),
                        values: values.into_boxed_slice(),
                    },
                    ExprType::Bool,
                    false,
                ))
            }
            "in_org_list" | "in_app_list" => {
                if args.len() != 2 {
                    return Err(SelectorError::InvalidArity {
                        name: name.to_owned(),
                        expected: "2",
                        got: args.len(),
                    });
                }
                let (target_ir, target_ty, _) = self.compile_expr(&args[0], depth + 1)?;
                if !matches!(target_ty, ExprType::Str | ExprType::OptStr) {
                    return Err(SelectorError::TypeMismatch {
                        context: "in_*_list target",
                        expected: "Str or OptStr".to_owned(),
                        found: target_ty.to_string(),
                    });
                }
                let list_name = match &args[1] {
                    AstExpr::Str(s) => s.as_str(),
                    _ => {
                        return Err(SelectorError::InvalidArgument {
                            context: "in_*_list",
                            reason: "list name must be a string literal".to_owned(),
                        });
                    }
                };
                if name == "in_org_list" {
                    let list_idx = self.intern_org_list(list_name)?;
                    Ok((
                        IrExpr::InOrgList {
                            expr: Box::new(target_ir),
                            list_idx,
                        },
                        ExprType::Bool,
                        false,
                    ))
                } else {
                    let list_idx = self.intern_app_list(list_name)?;
                    Ok((
                        IrExpr::InAppList {
                            expr: Box::new(target_ir),
                            list_idx,
                        },
                        ExprType::Bool,
                        false,
                    ))
                }
            }
            "hrw_rank_at" | "hrw_score_at" => {
                if args.len() != 1 {
                    return Err(SelectorError::InvalidArity {
                        name: name.to_owned(),
                        expected: "1",
                        got: args.len(),
                    });
                }
                let (depth_ir, depth_ty, _) = self.compile_expr(&args[0], depth + 1)?;
                if depth_ty != ExprType::Num {
                    return Err(SelectorError::TypeMismatch {
                        context: "hrw_*_at depth argument",
                        expected: "Num".to_owned(),
                        found: depth_ty.to_string(),
                    });
                }
                self.inputs.reads_hrw = true;
                let node = if name == "hrw_rank_at" {
                    IrExpr::HrwRankAt(Box::new(depth_ir))
                } else {
                    IrExpr::HrwScoreAt(Box::new(depth_ir))
                };
                Ok((node, ExprType::OptNum, false))
            }
            "hrw_rank_by" | "hrw_score_by" => {
                if args.len() != 1 {
                    return Err(SelectorError::InvalidArity {
                        name: name.to_owned(),
                        expected: "1",
                        got: args.len(),
                    });
                }
                let (key_ir, key_ty, _) = self.compile_expr(&args[0], depth + 1)?;
                if key_ty != ExprType::Str {
                    return Err(SelectorError::TypeMismatch {
                        context: "hrw_*_by key argument",
                        expected: "Str".to_owned(),
                        found: key_ty.to_string(),
                    });
                }
                let node = if name == "hrw_rank_by" {
                    IrExpr::HrwRankBy(Box::new(key_ir))
                } else {
                    IrExpr::HrwScoreBy(Box::new(key_ir))
                };
                Ok((node, ExprType::Num, false))
            }
            other => Err(SelectorError::UnknownFunction {
                name: other.to_owned(),
            }),
        }
    }

    fn compile_match(
        &mut self,
        scrutinee: &AstExpr,
        arms: &[(AstPattern, AstExpr)],
        depth: usize,
    ) -> Result<(IrExpr, ExprType, bool), SelectorError> {
        if arms.is_empty() {
            return Err(SelectorError::InvalidArgument {
                context: "match",
                reason: "match must contain at least a default `_ => ...` arm".to_owned(),
            });
        }
        let (scrut_ir, scrut_ty, is_vp) = self.compile_expr(scrutinee, depth + 1)?;
        if !matches!(
            scrut_ty,
            ExprType::Str
                | ExprType::OptStr
                | ExprType::Bool
                | ExprType::OptBool
                | ExprType::Num
                | ExprType::OptNum
        ) {
            return Err(SelectorError::TypeMismatch {
                context: "match scrutinee",
                expected: "Str, OptStr, Bool, OptBool, Num, or OptNum".to_owned(),
                found: scrut_ty.to_string(),
            });
        }

        let mut compiled_arms = Vec::with_capacity(arms.len().saturating_sub(1));
        let mut default_expr: Option<(IrExpr, ExprType, bool)> = None;
        let mut unified_ty: Option<ExprType> = None;
        let mut promotes_to_score = false;
        let mut all_vp = true;

        for (i, (pat, arm_ast)) in arms.iter().enumerate() {
            let (arm_ir, arm_ty, arm_vp) = self.compile_expr(arm_ast, depth + 1)?;
            all_vp &= arm_vp;
            if let Some(prev_ty) = unified_ty {
                let (next_ty, prom) = unify_branch_types("match arms", prev_ty, arm_ty)?;
                unified_ty = Some(next_ty);
                promotes_to_score |= prom;
            } else {
                unified_ty = Some(arm_ty);
            }

            match pat {
                AstPattern::Wildcard => {
                    if i + 1 != arms.len() {
                        return Err(SelectorError::InvalidArgument {
                            context: "match",
                            reason: "wildcard `_ => ...` must be the final arm".to_owned(),
                        });
                    }
                    default_expr = Some((arm_ir, arm_ty, arm_vp));
                }
                AstPattern::Str(s) => {
                    if !matches!(scrut_ty, ExprType::Str | ExprType::OptStr) {
                        return Err(SelectorError::TypeMismatch {
                            context: "match string pattern",
                            expected: scrut_ty.to_string(),
                            found: "Str".to_owned(),
                        });
                    }
                    if is_vp {
                        self.inputs.referenced_virtual_pools.insert(s.clone());
                    }
                    compiled_arms.push((MatchPattern::Str(s.clone()), arm_ir));
                }
                AstPattern::Bool(b) => {
                    if !matches!(scrut_ty, ExprType::Bool | ExprType::OptBool) {
                        return Err(SelectorError::TypeMismatch {
                            context: "match bool pattern",
                            expected: scrut_ty.to_string(),
                            found: "Bool".to_owned(),
                        });
                    }
                    compiled_arms.push((MatchPattern::Bool(*b), arm_ir));
                }
                AstPattern::Num(n) => {
                    if !matches!(scrut_ty, ExprType::Num | ExprType::OptNum) {
                        return Err(SelectorError::TypeMismatch {
                            context: "match numeric pattern",
                            expected: scrut_ty.to_string(),
                            found: "Num".to_owned(),
                        });
                    }
                    compiled_arms.push((MatchPattern::Num(*n), arm_ir));
                }
            }
        }

        let Some((default_ir, _, _)) = default_expr else {
            return Err(SelectorError::InvalidArgument {
                context: "match",
                reason: "match must be exhaustive with a final `_ => ...` arm".to_owned(),
            });
        };

        let result_ty = unified_ty.expect("at least default arm exists");
        if result_ty == ExprType::Score {
            promotes_to_score = true;
        }

        Ok((
            IrExpr::Match {
                scrutinee: Box::new(scrut_ir),
                arms: compiled_arms,
                default: Box::new(default_ir),
                promotes_to_score,
            },
            result_ty,
            all_vp,
        ))
    }

    fn compile_binary(
        &mut self,
        op: BinaryAstOp,
        lhs: &AstExpr,
        rhs: &AstExpr,
        depth: usize,
    ) -> Result<(IrExpr, ExprType, bool), SelectorError> {
        let (lhs_ir, lhs_ty, lhs_vp) = self.compile_expr(lhs, depth + 1)?;
        let (rhs_ir, rhs_ty, rhs_vp) = self.compile_expr(rhs, depth + 1)?;

        match op {
            BinaryAstOp::And | BinaryAstOp::Or => {
                if lhs_ty != ExprType::Bool || rhs_ty != ExprType::Bool {
                    return Err(SelectorError::TypeMismatch {
                        context: "logical operator",
                        expected: "(Bool, Bool)".to_owned(),
                        found: format!("({lhs_ty}, {rhs_ty})"),
                    });
                }
                let node = if matches!(op, BinaryAstOp::And) {
                    IrExpr::And(Box::new(lhs_ir), Box::new(rhs_ir))
                } else {
                    IrExpr::Or(Box::new(lhs_ir), Box::new(rhs_ir))
                };
                Ok((node, ExprType::Bool, false))
            }
            BinaryAstOp::Eq | BinaryAstOp::Ne => {
                let compatible = matches!(
                    (lhs_ty, rhs_ty),
                    (
                        ExprType::Num | ExprType::OptNum,
                        ExprType::Num | ExprType::OptNum
                    ) | (
                        ExprType::Bool | ExprType::OptBool,
                        ExprType::Bool | ExprType::OptBool
                    ) | (
                        ExprType::Str | ExprType::OptStr,
                        ExprType::Str | ExprType::OptStr
                    )
                );
                if !compatible {
                    return Err(SelectorError::TypeMismatch {
                        context: "equality comparison",
                        expected: "matching scalar or optional types".to_owned(),
                        found: format!("({lhs_ty}, {rhs_ty})"),
                    });
                }
                if lhs_vp && let IrExpr::StrLit(ref s) = rhs_ir {
                    self.inputs.referenced_virtual_pools.insert(s.clone());
                }
                if rhs_vp && let IrExpr::StrLit(ref s) = lhs_ir {
                    self.inputs.referenced_virtual_pools.insert(s.clone());
                }
                Ok((
                    IrExpr::Eq {
                        lhs: Box::new(lhs_ir),
                        rhs: Box::new(rhs_ir),
                        negated: matches!(op, BinaryAstOp::Ne),
                    },
                    ExprType::Bool,
                    false,
                ))
            }
            BinaryAstOp::Lt | BinaryAstOp::Le | BinaryAstOp::Gt | BinaryAstOp::Ge => {
                if !matches!(lhs_ty, ExprType::Num | ExprType::OptNum)
                    || !matches!(rhs_ty, ExprType::Num | ExprType::OptNum)
                {
                    return Err(SelectorError::TypeMismatch {
                        context: "numeric comparison",
                        expected: "(Num|OptNum, Num|OptNum)".to_owned(),
                        found: format!("({lhs_ty}, {rhs_ty})"),
                    });
                }
                let ord_op = match op {
                    BinaryAstOp::Lt => OrdOp::Lt,
                    BinaryAstOp::Le => OrdOp::Le,
                    BinaryAstOp::Gt => OrdOp::Gt,
                    BinaryAstOp::Ge => OrdOp::Ge,
                    _ => unreachable!(),
                };
                Ok((
                    IrExpr::Ord {
                        op: ord_op,
                        lhs: Box::new(lhs_ir),
                        rhs: Box::new(rhs_ir),
                    },
                    ExprType::Bool,
                    false,
                ))
            }
            BinaryAstOp::Add | BinaryAstOp::Sub | BinaryAstOp::Mul | BinaryAstOp::Div => {
                if lhs_ty != ExprType::Num || rhs_ty != ExprType::Num {
                    return Err(SelectorError::TypeMismatch {
                        context: "arithmetic operator",
                        expected: "(Num, Num)".to_owned(),
                        found: format!("({lhs_ty}, {rhs_ty})"),
                    });
                }
                if matches!(op, BinaryAstOp::Div) && is_literal_zero(&rhs_ir) {
                    return Err(SelectorError::DivisionByZero);
                }
                let arith_op = match op {
                    BinaryAstOp::Add => ArithOp::Add,
                    BinaryAstOp::Sub => ArithOp::Sub,
                    BinaryAstOp::Mul => ArithOp::Mul,
                    BinaryAstOp::Div => ArithOp::Div,
                    _ => unreachable!(),
                };
                Ok((
                    IrExpr::Arith {
                        op: arith_op,
                        lhs: Box::new(lhs_ir),
                        rhs: Box::new(rhs_ir),
                    },
                    ExprType::Num,
                    false,
                ))
            }
        }
    }
}

fn is_literal_zero(expr: &IrExpr) -> bool {
    match expr {
        IrExpr::NumLit(v) => *v == 0.0,
        IrExpr::Neg(inner) => is_literal_zero(inner),
        _ => false,
    }
}

fn unify_branch_types(
    context: &'static str,
    a: ExprType,
    b: ExprType,
) -> Result<(ExprType, bool), SelectorError> {
    if a == b {
        return Ok((a, a == ExprType::Score));
    }
    match (a, b) {
        (ExprType::Num, ExprType::Score) | (ExprType::Score, ExprType::Num) => {
            Ok((ExprType::Score, true))
        }
        _ => Err(SelectorError::TypeMismatch {
            context,
            expected: a.to_string(),
            found: b.to_string(),
        }),
    }
}

fn expect_single_param_key_arg(func_name: &str, args: &[AstExpr]) -> Result<String, SelectorError> {
    if args.len() != 1 {
        return Err(SelectorError::InvalidArity {
            name: func_name.to_owned(),
            expected: "1",
            got: args.len(),
        });
    }
    let key = match &args[0] {
        AstExpr::Str(s) => s,
        _ => {
            return Err(SelectorError::InvalidArgument {
                context: "request parameter lookup",
                reason: format!("{func_name} requires a string literal parameter key"),
            });
        }
    };
    if key.is_empty() || key.trim() != key || key.chars().any(char::is_control) {
        return Err(SelectorError::InvalidArgument {
            context: "request parameter key",
            reason: "key must be non-empty without surrounding whitespace or control characters"
                .to_owned(),
        });
    }
    let lowered = key.to_ascii_lowercase();
    if FORBIDDEN_POST_GENERATION_KEYS.contains(&lowered.as_str()) {
        return Err(SelectorError::ForbiddenPostGenerationParam { key: key.clone() });
    }
    Ok(key.clone())
}

fn validate_selector_lists(
    lists: &BTreeMap<String, BTreeSet<String>>,
    collection: &'static str,
) -> Result<(), SelectorError> {
    for (name, members) in lists {
        if name.is_empty() || name.trim() != name || name.chars().any(char::is_control) {
            return Err(SelectorError::InvalidNamedList {
                collection,
                list: name.clone(),
                reason: "list name must be non-empty without surrounding whitespace or control characters",
            });
        }
        for member in members {
            if member.is_empty() || member.trim() != member || member.chars().any(char::is_control)
            {
                return Err(SelectorError::InvalidNamedList {
                    collection,
                    list: name.clone(),
                    reason: "list members must be non-empty without surrounding whitespace or control characters",
                });
            }
        }
    }
    Ok(())
}

// ============================================================================
// Legacy `RoutingPolicy` -> `SelectorPolicy` Compiler
// ============================================================================

impl RoutingPolicy {
    /// Compiles this legacy rule-based [`RoutingPolicy`] into an equivalent
    /// [`SelectorPolicy`] expression preserving rule priority, spillover tier
    /// ordering, `spillover_threshold`, and exact [`CostFunctionConfig`]
    /// scoring.
    pub fn to_selector_policy(&self) -> SelectorPolicy {
        let mut out = String::new();
        let default_cost_expr = cost_config_to_expr(&self.default_cost_function);
        out.push_str("let default_cost = ");
        out.push_str(&default_cost_expr);
        out.push_str("; ");

        let body = self.compile_rules_slice(&self.rules);
        out.push_str(&body);

        SelectorPolicy {
            org_lists: self.org_lists.clone(),
            app_lists: self.app_lists.clone(),
            expr: out,
            selection: SelectionMode::ArgMin,
            prefix_hashing: None,
        }
    }

    fn compile_rules_slice(&self, rules: &[crate::routing_policy::RoutingRule]) -> String {
        let Some((first, rest)) = rules.split_first() else {
            return chain_score_expr(
                &self.fallback_virtual_pool,
                &self.fallback_spillover_virtual_pools,
                "default_cost",
                self.default_cost_function.spillover_threshold,
            );
        };

        let pred = predicate_to_expr(&first.predicate);
        let cost_expr = match &first.cost_function_override {
            Some(cfg) => cost_config_to_expr(cfg),
            None => "default_cost".to_owned(),
        };
        let threshold = first
            .cost_function_override
            .as_ref()
            .unwrap_or(&self.default_cost_function)
            .spillover_threshold;
        let then_arm = chain_score_expr(
            &first.target_virtual_pool,
            &first.spillover_virtual_pools,
            &cost_expr,
            threshold,
        );
        let else_arm = self.compile_rules_slice(rest);
        format!("if({pred}, {then_arm}, {else_arm})")
    }
}

fn cost_config_to_expr(cfg: &CostFunctionConfig) -> String {
    let mut terms: Vec<String> = Vec::new();
    if cfg.load_weight != 0.0 {
        terms.push(format!("{} * pool.slots", fmt_f64(cfg.load_weight)));
    }
    if cfg.kv_utilization_weight != 0.0 {
        terms.push(format!(
            "{} * pool.kv_util",
            fmt_f64(cfg.kv_utilization_weight)
        ));
    }
    if cfg.prefill_queue_weight != 0.0 {
        terms.push(format!(
            "{} * pool.prefill_queue",
            fmt_f64(cfg.prefill_queue_weight)
        ));
    }
    if cfg.region_rtt_weight != 0.0 {
        terms.push(format!("{} * pool.rtt_ms", fmt_f64(cfg.region_rtt_weight)));
    }
    let hf = cfg.headroom_factor.max(1.0);
    let soft_limit = 1.0 / hf;
    terms.push(format!(
        "hinge(pool.load, {}) * {}",
        fmt_f64(soft_limit),
        fmt_f64(hf)
    ));

    let base = if terms.is_empty() {
        "0.0".to_owned()
    } else {
        terms.join(" + ")
    };

    if cfg.session_affinity_bonus != 0.0 {
        format!(
            "({base} - if(pool.is_pinned, {}, 0.0))",
            fmt_f64(cfg.session_affinity_bonus)
        )
    } else {
        base
    }
}

fn chain_score_expr(
    primary: &VirtualPoolId,
    spillovers: &[VirtualPoolId],
    cost_expr: &str,
    spillover_threshold: f64,
) -> String {
    if spillovers.is_empty() {
        return format!(
            "if(pool.vp == {}, {cost_expr}, reject)",
            quote_str(primary.as_str())
        );
    }

    let thr = fmt_f64(spillover_threshold);
    let mut arms = Vec::with_capacity(1 + spillovers.len());
    arms.push(format!(
        "{} => ({cost_expr} + if(pool.load < {thr}, 0.0, 1000.0))",
        quote_str(primary.as_str())
    ));
    for (i, sp) in spillovers.iter().enumerate() {
        let rank_penalty = ((i + 1) * 100) as f64;
        let sat_penalty = 1000.0 + rank_penalty;
        arms.push(format!(
            "{} => ({cost_expr} + if(pool.load < {thr}, {}, {}))",
            quote_str(sp.as_str()),
            fmt_f64(rank_penalty),
            fmt_f64(sat_penalty),
        ));
    }
    arms.push("_ => reject".to_owned());
    format!("match(pool.vp, {})", arms.join(", "))
}

fn predicate_to_expr(pred: &Predicate) -> String {
    match pred {
        Predicate::Always => "true".to_owned(),
        Predicate::All { predicates } => {
            let parts: Vec<String> = predicates.iter().map(predicate_to_expr).collect();
            format!("({})", parts.join(" && "))
        }
        Predicate::Any { predicates } => {
            let parts: Vec<String> = predicates.iter().map(predicate_to_expr).collect();
            format!("({})", parts.join(" || "))
        }
        Predicate::Not { predicate } => format!("!({})", predicate_to_expr(predicate)),
        Predicate::ModelEq { value } => format!("req.model == {}", quote_str(value)),
        Predicate::OrgEq { value } => format!("req.org_id == {}", quote_str(value)),
        Predicate::OrgIn { values } => format_in_expr("req.org_id", values),
        Predicate::OrgInList { list } => format!("in_org_list(req.org_id, {})", quote_str(list)),
        Predicate::AppEq { value } => format!("req.app_id == {}", quote_str(value)),
        Predicate::AppIn { values } => format_in_expr("req.app_id", values),
        Predicate::AppInList { list } => format!("in_app_list(req.app_id, {})", quote_str(list)),
        Predicate::RegionEq { value } => format!("req.region == {}", quote_str(value)),
        Predicate::RegionIn { values } => format_in_expr("req.region", values),
        Predicate::SlaTierEq { value } => format!("req.sla_tier == {}", quote_str(value)),
        Predicate::SlaTierIn { values } => format_in_expr("req.sla_tier", values),
        Predicate::InputTokens { cmp, value } => {
            format!("req.input_tokens {} {}", cmp_op_str(*cmp), value)
        }
        Predicate::MaxTokens { cmp, value } => {
            format!("req.max_tokens {} {}", cmp_op_str(*cmp), value)
        }
        Predicate::StreamEq { value } => format!("req.stream == {value}"),
        Predicate::HasSession { value } => {
            if *value {
                "req.has_session".to_owned()
            } else {
                "!req.has_session".to_owned()
            }
        }
        Predicate::PrefixReuse { cmp, value } => {
            format!("req.prefix_reuse {} {}", cmp_op_str(*cmp), fmt_f64(*value))
        }
        Predicate::ParamExists { key } => format!("req.has_param({})", quote_str(key)),
        Predicate::ParamEq { key, value } => match value {
            ParamValue::Bool(b) => format!("req.param_bool({}) == {b}", quote_str(key)),
            ParamValue::Int(i) => format!("req.param_num({}) == {i}", quote_str(key)),
            ParamValue::Float(f) => {
                format!("req.param_num({}) == {}", quote_str(key), fmt_f64(*f))
            }
            ParamValue::String(s) => {
                format!("req.param_str({}) == {}", quote_str(key), quote_str(s))
            }
        },
        Predicate::ParamIn { key, values } => {
            format_in_expr(&format!("req.param_str({})", quote_str(key)), values)
        }
        Predicate::ParamNumeric { key, cmp, value } => format!(
            "req.param_num({}) {} {}",
            quote_str(key),
            cmp_op_str(*cmp),
            fmt_f64(*value)
        ),
    }
}

fn format_in_expr(target: &str, values: &BTreeSet<String>) -> String {
    let mut args = Vec::with_capacity(1 + values.len());
    args.push(target.to_owned());
    for v in values {
        args.push(quote_str(v));
    }
    format!("in({})", args.join(", "))
}

fn cmp_op_str(op: NumericOp) -> &'static str {
    match op {
        NumericOp::Lt => "<",
        NumericOp::Le => "<=",
        NumericOp::Eq => "==",
        NumericOp::Ge => ">=",
        NumericOp::Gt => ">",
    }
}

fn quote_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\'' => out.push_str("\\'"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('\'');
    out
}

fn fmt_f64(v: f64) -> String {
    if !v.is_finite() {
        return "0.0".to_owned();
    }
    let v = if v == 0.0 { 0.0 } else { v };
    let s = format!("{v}");
    if !s.contains('.') && !s.contains('e') && !s.contains('E') {
        format!("{s}.0")
    } else {
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::routing_policy::RoutingRule;

    fn base_pool(vp: &str) -> PoolEvalContext<'_> {
        PoolEvalContext {
            virtual_pool: vp,
            pool_id: "pool-1",
            region: "us-east-1",
            phase: RolloutPhase::Active,
            load: 0.25,
            slots: 0.25,
            kv_util: 0.4,
            prefill_queue: 0.1,
            rtt_ms: 12.0,
            is_pinned: false,
            is_local_region: true,
            weight: 1.0,
            in_flight: 5,
            max_concurrency: Some(20),
            active_prefill_tokens: None,
            hrw_rank: None,
            hrw_score: None,
            prefix_chunk_hashes: &[],
            candidate_pool_ids: &[],
        }
    }

    fn policy(expr: &str) -> SelectorPolicy {
        SelectorPolicy {
            org_lists: BTreeMap::from([(
                "vip_orgs".to_owned(),
                BTreeSet::from(["org-gold".to_owned(), "org-silver".to_owned()]),
            )]),
            app_lists: BTreeMap::from([(
                "agentic_apps".to_owned(),
                BTreeSet::from(["code-agent".to_owned()]),
            )]),
            expr: expr.to_owned(),
            selection: SelectionMode::ArgMin,
            prefix_hashing: None,
        }
    }

    #[test]
    fn parses_and_evaluates_full_grammar_and_builtins() {
        let expr = r#"
            // Length-tiered, KV-aware, load-hinge expression exercising every construct
            let tokens = coalesce(req.input_tokens, 512);
            let is_vip = in_org_list(req.org_id, 'vip_orgs') || in_app_list(req.app_id, "agentic_apps");
            let high_reason = req.has_param('reasoning_effort') && req.param_str('reasoning_effort') == 'high';
            let temp = coalesce(req.param_num('temperature'), 0.7);
            let has_max = has(req.max_tokens);
            let base = pool.load + 0.5 * pool.kv_util + 0.2 * pool.prefill_queue + 0.01 * pool.rtt_ms
                + hinge(pool.load, 0.75) * 4.0
                + clamp(abs(-0.2), 0.0, 1.0)
                + min(log1p(1.0), max(sqrt(4.0), pow(2.0, 1.0))) * 0.0
                + exp(0.0) * 0.0
                + if(has_max && temp <= 1.0 && !pool.is_pinned && pool.is_local_region, 0.0, 0.1);
            if(is_vip || high_reason,
                match(pool.vp,
                    'reasoning' => base,
                    'fallback' => base + 10.0,
                    _ => reject,
                ),
                if(tokens <= 2048 && in(pool.virtual_pool, 'short', 'fallback'),
                    if(pool.vp == 'short', base, base + 5.0),
                    if(pool.vp == 'fallback', base, reject),
                ),
            )
        "#;

        let compiled = policy(expr).compile().unwrap();
        assert!(compiled.inputs().reads_affinity);
        assert!(compiled.inputs().reads_kv);
        assert!(compiled.inputs().reads_prefill_queue);
        assert!(compiled.inputs().reads_rtt);
        assert_eq!(
            compiled.inputs().referenced_virtual_pools,
            BTreeSet::from([
                "fallback".to_owned(),
                "reasoning".to_owned(),
                "short".to_owned(),
            ])
        );
        compiled
            .validate_against_virtual_pools(["reasoning", "short", "fallback"])
            .unwrap();
        assert!(matches!(
            compiled.validate_against_virtual_pools(["reasoning", "short"]),
            Err(SelectorError::UnknownVirtualPool { .. })
        ));

        let vip_req = ArrivalContext {
            org_id: Some("org-gold".to_owned()),
            input_tokens: Some(1024),
            max_tokens: Some(512),
            request_params: BTreeMap::from([
                ("temperature".to_owned(), ParamValue::Float(0.2)),
                (
                    "reasoning_effort".to_owned(),
                    ParamValue::String("high".to_owned()),
                ),
            ]),
            ..ArrivalContext::default()
        };

        let reasoning_cost = compiled.eval(&vip_req, &base_pool("reasoning")).unwrap();
        let fallback_cost = compiled.eval(&vip_req, &base_pool("fallback")).unwrap();
        assert!((fallback_cost - reasoning_cost - 10.0).abs() < 1e-9);
        assert_eq!(compiled.eval(&vip_req, &base_pool("short")), None);

        // Non-VIP short prompt routes to short < fallback and rejects reasoning.
        let short_req = ArrivalContext {
            org_id: Some("org-regular".to_owned()),
            input_tokens: Some(1000),
            ..ArrivalContext::default()
        };
        let s_cost = compiled.eval(&short_req, &base_pool("short")).unwrap();
        let f_cost = compiled.eval(&short_req, &base_pool("fallback")).unwrap();
        assert!((f_cost - s_cost - 5.0).abs() < 1e-9);
        assert_eq!(compiled.eval(&short_req, &base_pool("reasoning")), None);
    }

    #[test]
    fn runtime_division_by_zero_and_non_finite_math_reject_safely() {
        let div_zero = policy("1.0 / pool.load").compile().unwrap();
        let mut p = base_pool("fast");
        p.load = 0.0;
        assert_eq!(div_zero.eval(&ArrivalContext::default(), &p), None);
        p.load = 0.5;
        assert_eq!(div_zero.eval(&ArrivalContext::default(), &p), Some(2.0));

        let bad_sqrt = policy("sqrt(pool.load - 1.0)").compile().unwrap();
        p.load = 0.25;
        assert_eq!(bad_sqrt.eval(&ArrivalContext::default(), &p), None);

        let bad_clamp = policy("clamp(pool.load, 2.0, 1.0)").compile().unwrap();
        assert_eq!(bad_clamp.eval(&ArrivalContext::default(), &p), None);
    }

    #[test]
    fn verifier_rejects_invalid_policies() {
        // Type mismatch: arithmetic on Bool / Str / OptNum without coalesce.
        assert!(matches!(
            policy("true + 1.0").compile(),
            Err(SelectorError::TypeMismatch { .. })
        ));
        assert!(matches!(
            policy("req.input_tokens + 1.0").compile(),
            Err(SelectorError::TypeMismatch { .. })
        ));
        // Top-level non-numeric type.
        assert!(matches!(
            policy("pool.vp == 'fast'").compile(),
            Err(SelectorError::TypeMismatch { .. })
        ));
        // Bare top-level reject.
        assert!(matches!(
            policy("reject").compile(),
            Err(SelectorError::TopLevelReject)
        ));
        assert!(matches!(
            policy("let x = pool.load; reject").compile(),
            Err(SelectorError::TopLevelReject)
        ));
        // Division by literal zero.
        assert!(matches!(
            policy("pool.load / 0.0").compile(),
            Err(SelectorError::DivisionByZero)
        ));
        assert!(matches!(
            policy("pool.load / -0").compile(),
            Err(SelectorError::DivisionByZero)
        ));
        // Forbidden post-generation parameter keys (both req.param_* and has_param).
        for bad in [
            "req.param_num('output_tokens') > 10",
            "req.param_str('REASONING_TOKENS') == 'high'",
            "has_param('realized_ttft_ms')",
            "req.has_param('tpot_ms')",
        ] {
            let expr = format!("if({bad}, 1.0, 2.0)");
            assert!(
                matches!(
                    policy(&expr).compile(),
                    Err(SelectorError::ForbiddenPostGenerationParam { .. })
                ),
                "expected forbidden param error for: {expr}"
            );
        }
        // Unknown org/app list.
        assert!(matches!(
            policy("if(in_org_list(req.org_id, 'missing'), 0.0, 1.0)").compile(),
            Err(SelectorError::UnknownOrgList { .. })
        ));
        assert!(matches!(
            policy("if(in_app_list(req.app_id, 'missing'), 0.0, 1.0)").compile(),
            Err(SelectorError::UnknownAppList { .. })
        ));
        // Non-exhaustive match (missing `_ =>`).
        assert!(matches!(
            policy("match(pool.vp, 'fast' => 0.0)").compile(),
            Err(SelectorError::InvalidArgument { .. })
        ));
        // Exceeding MAX_AST_DEPTH.
        let mut deep = "pool.load".to_owned();
        for _ in 0..=MAX_AST_DEPTH {
            deep = format!("abs({deep})");
        }
        assert!(matches!(
            policy(&deep).compile(),
            Err(SelectorError::AstTooDeep { .. })
        ));
        // Exceeding MAX_AST_NODES with a balanced tree (depth 9 <= MAX_AST_DEPTH, 511 nodes > 256).
        let mut wide = "1.0".to_owned();
        for _ in 0..8 {
            wide = format!("({wide} + {wide})");
        }
        assert!(matches!(
            policy(&wide).compile(),
            Err(SelectorError::TooManyNodes { .. })
        ));
        // Invalid SelectionMode parameters.
        let mut bad_softmax = policy("pool.load");
        bad_softmax.selection = SelectionMode::Softmax { temperature: 0.0 };
        assert!(matches!(
            bad_softmax.compile(),
            Err(SelectorError::InvalidSelectionMode { .. })
        ));
        bad_softmax.selection = SelectionMode::Softmax { temperature: -1.0 };
        assert!(matches!(
            bad_softmax.compile(),
            Err(SelectorError::InvalidSelectionMode { .. })
        ));
        let mut bad_topk = policy("pool.load");
        bad_topk.selection = SelectionMode::TopKRandom { k: 0, epsilon: 0.0 };
        assert!(matches!(
            bad_topk.compile(),
            Err(SelectorError::InvalidSelectionMode { .. })
        ));
        bad_topk.selection = SelectionMode::TopKRandom {
            k: 2,
            epsilon: -0.1,
        };
        assert!(matches!(
            bad_topk.compile(),
            Err(SelectorError::InvalidSelectionMode { .. })
        ));
    }

    #[test]
    fn static_inputs_detects_affinity_kv_rtt_and_vp_aliases() {
        let no_aff = policy(
            "let vp = pool.vp; if(vp == 'short', pool.load + 0.5 * pool.kv_util, pool.load + 2.0)",
        )
        .compile()
        .unwrap();
        assert!(!no_aff.inputs().reads_affinity);
        assert!(no_aff.inputs().reads_kv);
        assert!(!no_aff.inputs().reads_prefill_queue);
        assert!(!no_aff.inputs().reads_rtt);
        assert_eq!(
            no_aff.inputs().referenced_virtual_pools,
            BTreeSet::from(["short".to_owned()])
        );

        let with_aff = policy("pool.load - if(pool.is_pinned, 0.3, 0.0)")
            .compile()
            .unwrap();
        assert!(with_aff.inputs().reads_affinity);
        assert!(!with_aff.inputs().reads_kv);
    }

    #[test]
    fn selection_modes_handle_argmin_softmax_stability_and_topk_random() {
        // Large cost offset stability for Softmax: costs ~1e12 must not underflow/NaN.
        let softmax = SelectionMode::Softmax { temperature: 1.0 };
        let scored = [(0, 1e12), (1, 1e12 + 0.0), (2, 1e12 + 100.0)];
        let mut picks = [0usize; 3];
        for i in 0..100 {
            let u = (i as f64) / 100.0;
            let idx = softmax.select_from_scored(&scored, u, i).unwrap();
            picks[idx] += 1;
        }
        assert!(picks[0] >= 45 && picks[1] >= 45 && picks[2] == 0);

        // TopKRandom with epsilon = 0.0 takes top-k lowest cost pools.
        let top2 = SelectionMode::TopKRandom { k: 2, epsilon: 0.0 };
        let scored2 = [(10, 5.0), (20, 1.0), (30, 2.0), (40, 10.0)];
        let picked_low = top2.select_from_scored(&scored2, 0.1, 0).unwrap();
        let picked_high = top2.select_from_scored(&scored2, 0.9, 0).unwrap();
        assert_eq!(picked_low, 20);
        assert_eq!(picked_high, 30);

        // TopKRandom with epsilon > 0.0 restricts to min_cost + epsilon.
        let eps = SelectionMode::TopKRandom { k: 3, epsilon: 0.5 };
        let scored3 = [(10, 1.0), (20, 1.3), (30, 5.0)];
        for i in 0..20 {
            let pick = eps
                .select_from_scored(&scored3, (i as f64) / 20.0, i)
                .unwrap();
            assert!(pick == 10 || pick == 20, "unexpected pick {pick}");
        }

        // Empty / all rejected returns None.
        assert_eq!(SelectionMode::ArgMin.select_from_scored(&[], 0.5, 0), None);
        assert_eq!(softmax.select_from_scored(&[], 0.5, 0), None);
        assert_eq!(top2.select_from_scored(&[], 0.5, 0), None);
    }

    #[test]
    fn audit_nominal_reports_tier_coverage_without_blocking() {
        let compiled =
            policy("if(req.sla_tier == 'realtime' && pool.vp == 'fast', pool.load, reject)")
                .compile()
                .unwrap();
        let report = compiled.audit_nominal(&["fast", "slow"]);
        assert_eq!(report.per_tier["realtime"].rejected_all_pools, 0);
        assert!(report.per_tier["batch"].rejected_all_pools > 0);
        assert_eq!(
            report.reachable_virtual_pools,
            BTreeSet::from(["fast".to_owned()])
        );
    }

    #[test]
    fn legacy_routing_policy_to_selector_policy_round_trip_and_equivalence() {
        let vp = |s: &str| VirtualPoolId::new(s).unwrap();
        let legacy = RoutingPolicy {
            org_lists: BTreeMap::from([(
                "vip".to_owned(),
                BTreeSet::from(["org-gold".to_owned()]),
            )]),
            app_lists: BTreeMap::from([(
                "agents".to_owned(),
                BTreeSet::from(["agent-a".to_owned()]),
            )]),
            rules: vec![
                RoutingRule {
                    id: "vip-rule".to_owned(),
                    description: None,
                    predicate: Predicate::OrgInList {
                        list: "vip".to_owned(),
                    },
                    target_virtual_pool: vp("vp-vip"),
                    spillover_virtual_pools: vec![vp("vp-fallback")],
                    cost_function_override: Some(CostFunctionConfig {
                        load_weight: 2.0,
                        kv_utilization_weight: 1.5,
                        prefill_queue_weight: 0.5,
                        region_rtt_weight: 0.02,
                        session_affinity_bonus: 0.5,
                        headroom_factor: 2.0,
                        spillover_threshold: 0.8,
                    }),
                },
                RoutingRule {
                    id: "short-rt".to_owned(),
                    description: None,
                    predicate: Predicate::All {
                        predicates: vec![
                            Predicate::SlaTierEq {
                                value: "realtime".to_owned(),
                            },
                            Predicate::InputTokens {
                                cmp: NumericOp::Le,
                                value: 4096,
                            },
                            Predicate::StreamEq { value: true },
                        ],
                    },
                    target_virtual_pool: vp("vp-fast"),
                    spillover_virtual_pools: vec![vp("vp-fallback")],
                    cost_function_override: None,
                },
            ],
            fallback_virtual_pool: vp("vp-fallback"),
            fallback_spillover_virtual_pools: vec![],
            default_cost_function: CostFunctionConfig::default(),
        };
        legacy.validate().unwrap();

        let sel_policy = legacy.to_selector_policy();
        let compiled = sel_policy.compile().unwrap();
        compiled
            .validate_against_virtual_pools(["vp-vip", "vp-fast", "vp-fallback"])
            .unwrap();

        // 1. VIP request: routes to vp-vip when below threshold, spills to vp-fallback above threshold,
        //    and rejects unrelated vp-fast.
        let vip_req = ArrivalContext {
            org_id: Some("org-gold".to_owned()),
            ..ArrivalContext::default()
        };
        let mut vip_pool = base_pool("vp-vip");
        vip_pool.load = 0.5;
        vip_pool.slots = 0.5;
        vip_pool.kv_util = 0.2;
        vip_pool.prefill_queue = 0.1;
        vip_pool.rtt_ms = 10.0;
        vip_pool.is_pinned = true;

        // Exact CostFunctionConfig formula check:
        // 2.0*0.5 + 1.5*0.2 + 0.5*0.1 + 0.02*10.0 + hinge(0.5, 0.5)*2.0 - 0.5
        // = 1.0 + 0.3 + 0.05 + 0.2 + 0.0 - 0.5 = 1.05
        let expected_vip = 1.05;
        let actual_vip = compiled.eval(&vip_req, &vip_pool).unwrap();
        assert!(
            (actual_vip - expected_vip).abs() < 1e-9,
            "expected {expected_vip}, got {actual_vip}"
        );
        assert_eq!(compiled.eval(&vip_req, &base_pool("vp-fast")), None);

        // When vp-vip is saturated (>= 0.8) and vp-fallback is below threshold, vp-fallback wins.
        vip_pool.load = 0.9;
        let mut fb_pool = base_pool("vp-fallback");
        fb_pool.load = 0.3;
        let vip_sat_cost = compiled.eval(&vip_req, &vip_pool).unwrap();
        let fb_cost = compiled.eval(&vip_req, &fb_pool).unwrap();
        assert!(fb_cost < vip_sat_cost, "{fb_cost} vs {vip_sat_cost}");

        // 2. Realtime short prompt matches rule 2 -> vp-fast beats vp-fallback.
        let rt_req = ArrivalContext {
            sla_tier: Some("realtime".to_owned()),
            input_tokens: Some(1024),
            stream: Some(true),
            ..ArrivalContext::default()
        };
        let fast_cost = compiled.eval(&rt_req, &base_pool("vp-fast")).unwrap();
        let fb_rt_cost = compiled.eval(&rt_req, &base_pool("vp-fallback")).unwrap();
        assert!(fast_cost < fb_rt_cost);
        assert_eq!(compiled.eval(&rt_req, &base_pool("vp-vip")), None);

        // 3. Unmatched request falls back to vp-fallback only.
        let other_req = ArrivalContext::default();
        assert!(
            compiled
                .eval(&other_req, &base_pool("vp-fallback"))
                .is_some()
        );
        assert_eq!(compiled.eval(&other_req, &base_pool("vp-fast")), None);
        assert_eq!(compiled.eval(&other_req, &base_pool("vp-vip")), None);
    }

    #[test]
    fn operator_precedence_short_circuit_let_shadowing_and_serde_round_trip() {
        // Precedence: `*` before `+`, `&&` before `||`, unary `-` and `!`.
        let prec = policy("1.0 + 2.0 * 3.0 - -4.0 / 2.0").compile().unwrap();
        assert_eq!(
            prec.eval(&ArrivalContext::default(), &base_pool("a")),
            Some(9.0)
        );

        // Short-circuit `||` and `&&` prevent runtime division by zero in unevaluated branch.
        let sc = policy("if(true || (1.0 / 0.0001 > 0.0), if(false && (1.0 / pool.load > 0.0), 99.0, 1.0), 2.0)")
            .compile()
            .unwrap();
        let mut zero_pool = base_pool("a");
        zero_pool.load = 0.0;
        assert_eq!(sc.eval(&ArrivalContext::default(), &zero_pool), Some(1.0));

        // `let` shadowing and non-recursive scoping.
        let shadow = policy("let x = 2.0; let x = x + 3.0; x * 2.0")
            .compile()
            .unwrap();
        assert_eq!(
            shadow.eval(&ArrivalContext::default(), &base_pool("a")),
            Some(10.0)
        );
        assert!(matches!(
            policy("let x = x + 1.0; x").compile(),
            Err(SelectorError::UnknownIdentifier { .. })
        ));

        // `match` on Bool, OptNum, and top-level `has_param` built-in.
        let match_types = policy(
            "let m1 = match(req.has_session, true => 1.0, false => 2.0, _ => 3.0); \
             let m2 = match(req.input_tokens, 512 => 0.5, _ => 1.5); \
             m1 + m2 + if(has_param('tier'), 0.25, 0.0)",
        )
        .compile()
        .unwrap();
        let req = ArrivalContext {
            has_session: true,
            input_tokens: Some(512),
            request_params: BTreeMap::from([("tier".to_owned(), ParamValue::String("pro".into()))]),
            ..ArrivalContext::default()
        };
        assert_eq!(match_types.eval(&req, &base_pool("a")), Some(1.75));

        // Serde round-trip for SelectorPolicy + SelectionMode variants.
        for mode in [
            SelectionMode::ArgMin,
            SelectionMode::Softmax { temperature: 0.25 },
            SelectionMode::TopKRandom { k: 3, epsilon: 0.1 },
        ] {
            let mut p = policy("pool.load + 1e-3 * pool.rtt_ms");
            p.selection = mode;
            let json = serde_json::to_string(&p).unwrap();
            let decoded: SelectorPolicy = serde_json::from_str(&json).unwrap();
            assert_eq!(p, decoded);
        }

        // Legacy policy with `session_affinity_bonus == 0.0` compiles to `!reads_affinity`.
        let no_aff_legacy = RoutingPolicy {
            org_lists: BTreeMap::new(),
            app_lists: BTreeMap::from([("bots".into(), BTreeSet::from(["bot-1".into()]))]),
            rules: vec![RoutingRule {
                id: "complex".into(),
                description: None,
                predicate: Predicate::Any {
                    predicates: vec![
                        Predicate::AppInList {
                            list: "bots".into(),
                        },
                        Predicate::All {
                            predicates: vec![
                                Predicate::PrefixReuse {
                                    cmp: NumericOp::Ge,
                                    value: 0.5,
                                },
                                Predicate::ParamIn {
                                    key: "reasoning_effort".into(),
                                    values: BTreeSet::from(["medium".into(), "high".into()]),
                                },
                                Predicate::ParamNumeric {
                                    key: "temperature".into(),
                                    cmp: NumericOp::Le,
                                    value: 0.7,
                                },
                                Predicate::Not {
                                    predicate: Box::new(Predicate::ParamExists {
                                        key: "bypass".into(),
                                    }),
                                },
                            ],
                        },
                    ],
                },
                target_virtual_pool: VirtualPoolId::new("vp-special").unwrap(),
                spillover_virtual_pools: vec![],
                cost_function_override: None,
            }],
            fallback_virtual_pool: VirtualPoolId::new("vp-default").unwrap(),
            fallback_spillover_virtual_pools: vec![],
            default_cost_function: CostFunctionConfig {
                session_affinity_bonus: 0.0,
                ..CostFunctionConfig::default()
            },
        };
        let compiled_no_aff = no_aff_legacy.to_selector_policy().compile().unwrap();
        assert!(!compiled_no_aff.inputs().reads_affinity);
    }

    #[test]
    fn hrw_and_prefill_signals_static_gating_and_evaluation() {
        // Without HRW / active_prefill_tokens references, static flags stay false.
        let basic = policy("pool.load").compile().unwrap();
        assert!(!basic.inputs().reads_hrw);
        assert!(!basic.inputs().reads_active_prefill_tokens);

        // PR #20508-equivalent bounded-load HRW + proportional active_prefill_tokens spillover.
        let expr = "let eff_tok = max(coalesce(req.input_tokens, coalesce(req.estimated_prompt_tokens, 1024.0)), 1024.0); \
            let rank = coalesce(pool.hrw_rank, 0.0); \
            let prefill_cost = coalesce(pool.active_prefill_tokens, 0.0) / (2.5 * eff_tok); \
            let overloaded = if(pool.load >= 0.80, 1000.0 + pool.load * 100.0, 0.0); \
            let remote = if(pool.is_local_region, 0.0, 10000.0 + pool.rtt_ms); \
            remote + overloaded + rank + prefill_cost";
        let compiled = policy(expr).compile().unwrap();
        assert!(compiled.inputs().reads_hrw);
        assert!(compiled.inputs().reads_active_prefill_tokens);
        assert!(!compiled.inputs().reads_affinity);

        let req = ArrivalContext {
            estimated_prompt_tokens: Some(4096),
            prompt_cache_key: Some("ck-1".to_owned()),
            ..ArrivalContext::default()
        };
        let mut home = base_pool("vp-a");
        home.pool_id = "p0";
        home.hrw_rank = Some(0);
        home.active_prefill_tokens = Some(12_000);

        let mut backup = base_pool("vp-a");
        backup.pool_id = "p1";
        backup.hrw_rank = Some(1);
        backup.active_prefill_tokens = Some(0);

        // Home excess = 12_000 > 2.5 * 4096 (10_240), so backup beats home.
        let s_home = compiled.eval(&req, &home).unwrap();
        let s_backup = compiled.eval(&req, &backup).unwrap();
        assert!(s_backup < s_home, "expected prefill spillover: {s_backup} < {s_home}");

        // Below spillover margin (8_000 < 10_240), home stays preferred.
        home.active_prefill_tokens = Some(8_000);
        assert!(compiled.eval(&req, &home).unwrap() < compiled.eval(&req, &backup).unwrap());
    }

    #[test]
    fn hrw_depth_and_key_builtins_produce_bijective_ranks_and_scores() {
        let by_rank = policy("hrw_rank_by(coalesce(req.prompt_cache_key, 'fallback'))")
            .compile()
            .unwrap();
        // Key-based stateless HRW does not require prompt-body prefix scanning.
        assert!(!by_rank.inputs().reads_hrw);

        let at_rank = policy("coalesce(hrw_rank_at(1.0), 99.0)")
            .compile()
            .unwrap();
        assert!(at_rank.inputs().reads_hrw);

        let at_score = policy("coalesce(hrw_score_at(1.0), -1.0)")
            .compile()
            .unwrap();
        assert!(at_score.inputs().reads_hrw);

        let by_score = policy("hrw_score_by(coalesce(req.app_id, 'default'))")
            .compile()
            .unwrap();

        let candidates = ["p0", "p1", "p2", "p3"];
        let chunks = [0x1111_2222_3333_4444u64, 0xaaaa_bbbb_cccc_dddd];
        let req = ArrivalContext {
            prompt_cache_key: Some("tenant-key-42".to_owned()),
            app_id: Some("code-agent".to_owned()),
            ..ArrivalContext::default()
        };

        let mut key_ranks = BTreeSet::new();
        let mut depth_ranks = BTreeSet::new();
        for &pid in &candidates {
            let mut pool = base_pool("vp-a");
            pool.pool_id = pid;
            pool.prefix_chunk_hashes = &chunks;
            pool.candidate_pool_ids = &candidates;

            key_ranks.insert(by_rank.eval(&req, &pool).unwrap() as usize);
            depth_ranks.insert(at_rank.eval(&req, &pool).unwrap() as usize);

            let sc1 = at_score.eval(&req, &pool).unwrap();
            let sc2 = by_score.eval(&req, &pool).unwrap();
            assert!((0.0..1.0).contains(&sc1));
            assert!((0.0..1.0).contains(&sc2));
        }
        assert_eq!(key_ranks, BTreeSet::from([0, 1, 2, 3]));
        assert_eq!(depth_ranks, BTreeSet::from([0, 1, 2, 3]));

        // Out-of-bounds depth yields None -> coalesce fallback 99.0.
        let oob = policy("coalesce(hrw_rank_at(5.0), 99.0)").compile().unwrap();
        let mut pool = base_pool("vp-a");
        pool.prefix_chunk_hashes = &chunks;
        pool.candidate_pool_ids = &candidates;
        assert_eq!(oob.eval(&req, &pool), Some(99.0));
    }

    #[test]
    fn prefix_hashing_config_validates_bounds_and_serde_roundtrips() {
        let mut pol = policy("coalesce(pool.hrw_rank, 0.0)");
        pol.prefix_hashing = Some(PrefixHashingConfig {
            mode: PrefixHashMode::Adaptive,
            max_depth: 64,
            min_reuse_rate: 0.25,
            ..PrefixHashingConfig::default()
        });
        let compiled = pol.compile().unwrap();
        assert_eq!(compiled.prefix_hashing().unwrap().max_depth, 64);

        let json = serde_json::to_string(&pol).unwrap();
        let roundtrip: SelectorPolicy = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip, pol);

        // Invalid chunk_size (< 64) and max_depth (0) must fail compile().
        let mut bad = pol.clone();
        bad.prefix_hashing.as_mut().unwrap().chunk_size = 32;
        assert!(matches!(
            bad.compile(),
            Err(SelectorError::InvalidPrefixHashing { .. })
        ));

        let mut bad2 = pol.clone();
        bad2.prefix_hashing.as_mut().unwrap().max_depth = 0;
        assert!(matches!(
            bad2.compile(),
            Err(SelectorError::InvalidPrefixHashing { .. })
        ));
    }
}
