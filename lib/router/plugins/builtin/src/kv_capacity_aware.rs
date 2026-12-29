// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! KV-capacity-aware decode worker selection: skip ranks where the post-admission block footprint
//! (`decode_cost_blocks` plus any untracked prompt blocks) would exceed `capacity_fraction`
//! of the rank's capacity, then prefer the fewest requests, then the lowest `(D + W * N) * taint`.
//! Advertised capacity may be an estimate, so the policy never queues or rejects: when no rank
//! fits, it picks the smallest post-admission footprint. See the router configuration guide.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use dynamo_kv_router::plugins::worker_selection::*;
use parking_lot::Mutex;
use rustc_hash::FxHashSet;

/// Policy type selected by `worker_selection.<role>.type`.
pub const POLICY_TYPE: &str = "dynamo-kv-capacity-aware";

/// `capacity_fraction` applies in parts per million, so the fit test is exact: with 0.7 and a
/// capacity of 90, 63 blocks fit, although the f64 product is 62.999...
const PPM: u128 = 1_000_000;

/// Smallest accepted `capacity_fraction` (1 ppm), checked before rounding so values below
/// `0.000001` are rejected as documented.
const MIN_CAPACITY_FRACTION: f64 = 0.000_001;

/// Maximum distinct ranks logged individually for a missing capacity. Once exceeded, one
/// pool-level warning suppresses further missing-capacity warnings so both memory and per-request
/// log volume stay bounded even when a pool has more than `MAX_WARNED_RANKS` ranks.
const MAX_WARNED_RANKS: usize = 16_384;

/// Convert a validated finite positive `capacity_fraction` to parts per million using its shortest
/// round-trip decimal representation, rounded half away from zero to six decimal places.
///
/// Formatting in base 10 avoids binary floating-point scaling drift at decimal halfway boundaries
/// (for example `0.5000155_f64 * 1e6 == 500015.49999999994` rounds down to `500015`, whereas six
/// decimal places gives `500016`). Values that exceed `u128::MAX` ppm saturate to `u128::MAX`.
fn fraction_to_ppm(fraction: f64) -> u128 {
    if !(fraction.is_finite() && fraction > 0.0) {
        return 0;
    }
    let sci = format!("{fraction:e}");
    let (mantissa, exp_str) = sci
        .split_once('e')
        .expect("finite f64 formatted with {:e} always contains 'e'");
    let exp: i32 = exp_str.parse().expect("finite f64 exponent parses as i32");
    let (int_digits, frac_digits) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let frac_len = i32::try_from(frac_digits.len()).expect("mantissa length fits in i32");
    let mut digits = Vec::with_capacity(int_digits.len() + frac_digits.len());
    digits.extend(int_digits.bytes().map(|b| u128::from(b - b'0')));
    digits.extend(frac_digits.bytes().map(|b| u128::from(b - b'0')));

    // Value in ppm is `digits * 10^(exp + 6 - frac_len)`.
    let shift = exp + 6 - frac_len;
    if shift >= 0 {
        let mut acc: u128 = 0;
        for d in digits {
            acc = acc.saturating_mul(10).saturating_add(d);
        }
        for _ in 0..shift {
            acc = acc.saturating_mul(10);
            if acc == u128::MAX {
                break;
            }
        }
        acc
    } else {
        let drop = (-shift) as usize;
        if drop > digits.len() {
            return 0;
        }
        let keep = digits.len() - drop;
        let mut acc: u128 = 0;
        for &d in &digits[..keep] {
            acc = acc.saturating_mul(10).saturating_add(d);
        }
        if digits[keep] >= 5 {
            acc = acc.saturating_add(1);
        }
        acc
    }
}

/// Instance parameters. Every field is optional; unknown keys fail startup.
#[derive(Debug, Clone, Copy, serde::Deserialize)]
#[serde(deny_unknown_fields, default)]
struct Parameters {
    /// Capacity in KV blocks for ranks that do not report `total_kv_blocks`.
    capacity_blocks: Option<u64>,
    /// Share of a rank's capacity a booking may fill; `null` disables the filter.
    capacity_fraction: Option<f64>,
    /// Prefer fewer active requests before the block cost.
    count_priority: bool,
    /// `W` in `D + W * N`.
    decode_active_request_weight: f64,
}

impl Default for Parameters {
    fn default() -> Self {
        Self {
            capacity_blocks: None,
            capacity_fraction: Some(1.0),
            count_priority: true,
            decode_active_request_weight: 0.0,
        }
    }
}

/// Validated, normalized parameters used on the selection hot path.
#[derive(Debug, Clone, Copy)]
struct PolicyConfig {
    capacity_blocks: Option<u64>,
    capacity_fraction_ppm: Option<u128>,
    count_priority: bool,
    decode_active_request_weight: f64,
}

impl Default for PolicyConfig {
    fn default() -> Self {
        Self {
            capacity_blocks: None,
            capacity_fraction_ppm: Some(PPM),
            count_priority: true,
            decode_active_request_weight: 0.0,
        }
    }
}

/// One candidate rank as the rule reads it.
#[derive(Debug, Clone, Copy)]
struct Rank {
    decode_cost: f64,
    fit_blocks: u64,
    requests: usize,
    capacity: Option<u64>,
    taint: Option<f64>,
}

/// A rank's place in the order, lower first. Every fitting rank comes before every other; fitting
/// ranks are ordered by `(count, cost)` and the others by post-admission footprint.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
enum Key {
    Fits { count: usize, cost: f64 },
    Over { footprint: u64 },
}

impl Parameters {
    fn compile(&self) -> Result<PolicyConfig, WorkerSelectionPolicyProviderError> {
        let capacity_fraction_ppm = match self.capacity_fraction {
            Some(fraction) if fraction.is_finite() && fraction >= MIN_CAPACITY_FRACTION => {
                Some(fraction_to_ppm(fraction))
            }
            Some(_) => {
                return Err(WorkerSelectionPolicyProviderError::new(
                    "capacity_fraction must be a finite number of at least 0.000001, or null for no capacity filter",
                ));
            }
            None => None,
        };
        if self.capacity_blocks == Some(0) {
            return Err(WorkerSelectionPolicyProviderError::new(
                "capacity_blocks must be greater than 0",
            ));
        }
        let weight = self.decode_active_request_weight;
        if !(weight.is_finite() && weight >= 0.0) {
            return Err(WorkerSelectionPolicyProviderError::new(
                "decode_active_request_weight must be a finite number greater than or equal to 0",
            ));
        }
        Ok(PolicyConfig {
            capacity_blocks: self.capacity_blocks,
            capacity_fraction_ppm,
            count_priority: self.count_priority,
            decode_active_request_weight: weight,
        })
    }
}

impl PolicyConfig {
    fn fits(&self, rank: &Rank) -> bool {
        match (rank.capacity, self.capacity_fraction_ppm) {
            (Some(capacity), Some(ppm)) => {
                // Saturate: a fraction too large to multiply out means everything fits.
                u128::from(rank.fit_blocks).saturating_mul(PPM)
                    <= ppm.saturating_mul(u128::from(capacity))
            }
            _ => true,
        }
    }

    fn fit_key(&self, rank: &Rank) -> Key {
        let count = if self.count_priority {
            rank.requests
        } else {
            0
        };
        let cost = (rank.decode_cost + self.decode_active_request_weight * rank.requests as f64)
            * rank.taint.unwrap_or(1.0);
        Key::Fits { count, cost }
    }

    fn key_given(&self, rank: &Rank, fit_key: Key) -> Key {
        if self.fits(rank) {
            fit_key
        } else {
            Key::Over {
                footprint: rank.fit_blocks,
            }
        }
    }

    #[cfg(test)]
    fn key(&self, rank: &Rank) -> Key {
        self.key_given(rank, self.fit_key(rank))
    }
}

/// The row with the lowest key, or `None` without rows; ties are drawn uniformly, `draw(n)`
/// returning an index below `n`. `capacity(row)` is looked up only for a row that can still beat
/// the best fitting row.
fn select_row(
    config: &PolicyConfig,
    rows: impl Iterator<Item = usize>,
    rank: impl Fn(usize) -> Rank,
    capacity: impl Fn(usize) -> Option<u64>,
    mut draw: impl FnMut(usize) -> usize,
) -> Option<usize> {
    let filter = config.capacity_fraction_ppm.is_some();
    let mut best: Option<(Key, usize)> = None;
    let mut ties = 0;
    for row in rows {
        let mut rank = rank(row);
        let fit_key = config.fit_key(&rank);
        if let Some((best_key @ Key::Fits { .. }, _)) = best
            && fit_key > best_key
        {
            continue;
        }
        if filter {
            rank.capacity = capacity(row);
        }
        let key = config.key_given(&rank, fit_key);
        match best {
            Some((best_key, _)) if key > best_key => {}
            Some((best_key, _)) if key == best_key => {
                ties += 1;
                if draw(ties) == 0 {
                    best = Some((key, row));
                }
            }
            _ => {
                best = Some((key, row));
                ties = 1;
            }
        }
    }
    best.map(|(_, row)| row)
}

#[derive(Default)]
struct WarnState {
    ranks: FxHashSet<WorkerWithDpRank>,
    suppressed: bool,
}

enum WarnAction {
    None,
    Rank,
    Suppressed,
}

struct KvCapacityAwarePicker {
    config: PolicyConfig,
    /// Fast-path flag set once missing-capacity warnings have been suppressed at `MAX_WARNED_RANKS`,
    /// avoiding both mutex acquisition and repeated warnings on subsequent selections.
    warn_suppressed: AtomicBool,
    /// Distinct ranks already warned about a missing capacity, up to `MAX_WARNED_RANKS`. Once
    /// exceeded, the set is cleared and `suppressed` is set after one pool-level warning.
    warned: Mutex<WarnState>,
    /// Seeded generator for deterministic tests; production picks use the thread's generator.
    rng: Option<Arc<Mutex<fastrand::Rng>>>,
}

impl KvCapacityAwarePicker {
    fn new(config: PolicyConfig, rng: Option<Arc<Mutex<fastrand::Rng>>>) -> Self {
        Self {
            config,
            warn_suppressed: AtomicBool::new(false),
            warned: Mutex::default(),
            rng,
        }
    }

    fn record_unknown(&self, worker: WorkerWithDpRank) -> WarnAction {
        if self.warn_suppressed.load(Ordering::Relaxed) {
            return WarnAction::None;
        }
        let mut warned = self.warned.lock();
        if warned.suppressed || warned.ranks.contains(&worker) {
            return WarnAction::None;
        }
        if warned.ranks.len() >= MAX_WARNED_RANKS {
            warned.suppressed = true;
            warned.ranks.clear();
            warned.ranks.shrink_to_fit();
            self.warn_suppressed.store(true, Ordering::Relaxed);
            return WarnAction::Suppressed;
        }
        warned.ranks.insert(worker);
        WarnAction::Rank
    }

    fn warn_unknown(&self, worker: WorkerWithDpRank) {
        match self.record_unknown(worker) {
            WarnAction::None => {}
            WarnAction::Rank => tracing::warn!(
                policy = POLICY_TYPE,
                worker_id = worker.worker_id,
                dp_rank = worker.dp_rank,
                "no total_kv_blocks reported and no capacity_blocks set; the rank is not filtered"
            ),
            WarnAction::Suppressed => tracing::warn!(
                policy = POLICY_TYPE,
                worker_id = worker.worker_id,
                dp_rank = worker.dp_rank,
                max_warned_ranks = MAX_WARNED_RANKS,
                "no total_kv_blocks reported and no capacity_blocks set; suppressing further \
                 missing-capacity warnings for this pool after {MAX_WARNED_RANKS} ranks"
            ),
        }
    }
}

impl WorkerPicker for KvCapacityAwarePicker {
    fn required_worker_inputs(&self) -> WorkerInputs {
        WorkerInputs::LOAD | WorkerInputs::PREFERRED_TAINT
    }

    fn pick(
        &self,
        request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        let candidates = input.candidates();
        if candidates.is_empty() {
            return Err(WorkerSelectionPolicyError::failed("no eligible worker"));
        }
        if request.info().pinned_worker().is_some() {
            return Ok(0);
        }
        let load = input
            .load()
            .ok_or_else(|| WorkerSelectionPolicyError::failed("load input unavailable"))?;
        if load.len() != candidates.len() {
            return Err(WorkerSelectionPolicyError::failed(
                "load input does not match candidates",
            ));
        }
        let rank = |row: usize| Rank {
            decode_cost: load[row].decode_cost_blocks(),
            fit_blocks: request.potential_decode_blocks(&load[row]),
            requests: load[row].active_requests(),
            capacity: None,
            taint: candidates[row].preferred_taint_multiplier(),
        };
        let capacity = |row: usize| {
            let capacity = input
                .info(row)
                .and_then(|info| info.total_kv_blocks())
                .or(self.config.capacity_blocks);
            if capacity.is_none() {
                self.warn_unknown(candidates[row].worker());
            }
            capacity
        };
        let row = match &self.rng {
            None => select_row(&self.config, 0..candidates.len(), rank, capacity, |n| {
                fastrand::usize(0..n)
            }),
            Some(rng) => {
                // Canonical order only for deterministic replay, as the default picker does.
                let mut rows: Vec<usize> = (0..candidates.len()).collect();
                rows.sort_unstable_by_key(|&row| {
                    let worker = candidates[row].worker();
                    (worker.worker_id, worker.dp_rank)
                });
                let mut rng = rng.lock();
                select_row(&self.config, rows.into_iter(), rank, capacity, |n| {
                    rng.usize(0..n)
                })
            }
        }
        .ok_or_else(|| WorkerSelectionPolicyError::failed("no eligible worker"))?;
        Ok(row)
    }
}

fn provider(
    parameters: &WorkerSelectionPolicyParameters,
) -> Result<WorkerSelectionPolicyFactory, WorkerSelectionPolicyProviderError> {
    let parameters: Parameters = parameters.deserialize()?;
    let config = parameters.compile()?;
    Ok(Arc::new(move |context| {
        let worker_type = context.worker_type();
        if worker_type != WorkerType::Decode {
            tracing::warn!(
                policy = POLICY_TYPE,
                role = worker_type.as_str(),
                "selected for a non-decode pool; it ranks by decode blocks and requests only, \
                 ignoring cache overlap and prefill load"
            );
        }
        WorkerSelectionPolicy::new(
            worker_type.as_str(),
            Vec::new(),
            Box::new(KvCapacityAwarePicker::new(config, None)),
        )
        .with_exclusive_affinity(true)
    }))
}

pub fn register(
    registry: &mut RouterPluginRegistry,
) -> Result<(), WorkerSelectionPolicyRegistryError> {
    registry.register_worker_selection(POLICY_TYPE, Arc::new(provider))
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use dynamo_kv_router::config::KvRouterConfig;
    use dynamo_kv_router::plugins::host::RouterPluginRegistryHostExt;
    use dynamo_scheduler::host::{
        OverlapSignals, RoutingConstraints, ScheduleMode, SchedulingRequest, WorkerConfigLike,
        WorkerSelectionInput, WorkerSelector,
    };
    use dynamo_slot_tracker::WorkerLoadProjection;

    use super::*;

    fn parameters(fraction: f64, count_priority: bool, weight: f64) -> PolicyConfig {
        Parameters {
            capacity_blocks: None,
            capacity_fraction: fraction.is_finite().then_some(fraction),
            count_priority,
            decode_active_request_weight: weight,
        }
        .compile()
        .expect("test parameters are valid")
    }

    /// Ranks given as `(D, N, capacity, taint)`.
    fn ranks(rows: &[(u64, usize, Option<u64>, Option<f64>)]) -> Vec<Rank> {
        rows.iter()
            .map(|&(decode_cost, requests, capacity, taint)| Rank {
                decode_cost: decode_cost as f64,
                fit_blocks: decode_cost,
                requests,
                capacity,
                taint,
            })
            .collect()
    }

    /// Every row at the minimum key, and whether no rank fits.
    fn tie_set(config: &PolicyConfig, ranks: &[Rank]) -> (Vec<usize>, bool) {
        let keys: Vec<Key> = ranks.iter().map(|rank| config.key(rank)).collect();
        let min = keys
            .iter()
            .copied()
            .reduce(|a, b| if b < a { b } else { a })
            .expect("non-empty");
        let ties = (0..keys.len()).filter(|&row| keys[row] == min).collect();
        (ties, matches!(min, Key::Over { .. }))
    }

    fn ties(config: &PolicyConfig, rows: &[(u64, usize, Option<u64>, Option<f64>)]) -> Vec<usize> {
        tie_set(config, &ranks(rows)).0
    }

    const CAP: Option<u64> = Some(1_000);

    /// A rank wins on the fit boundary only while the request still fits on it. In each case the
    /// rank one block over would win if it fit, and the boundary rank, if it did not fit, would
    /// lose to the rank with more requests.
    #[test]
    fn the_fit_test_decides_at_its_boundary() {
        let p = PolicyConfig::default();
        // Exactly at capacity fits; one block more does not.
        assert_eq!(
            ties(
                &p,
                &[
                    (1_000, 1, CAP, None),
                    (1_001, 0, CAP, None),
                    (100, 2, CAP, None)
                ]
            ),
            [0]
        );
        // 0.95 x 16,001 = 15,200.95: 15,200 fits, 15,201 does not.
        let p = parameters(0.95, true, 0.0);
        let cap = Some(16_001);
        assert_eq!(
            ties(
                &p,
                &[
                    (15_200, 1, cap, None),
                    (15_201, 0, cap, None),
                    (100, 2, cap, None)
                ]
            ),
            [0]
        );
        // 0.7 x 90 = 63 exactly, although the f64 product is 62.999...: 63 fits, 64 does not.
        let p = parameters(0.7, true, 0.0);
        let cap = Some(90);
        assert_eq!(
            ties(
                &p,
                &[(63, 1, cap, None), (64, 0, cap, None), (10, 2, cap, None)]
            ),
            [0]
        );
        // 0.5000155 rounded to six decimal places is 0.500016 (500,016 ppm), even though
        // 0.5000155_f64 * 1e6 is 500015.49999999994: at capacity 1,000,000, 500,016 fits and
        // 500,017 does not.
        assert_eq!(fraction_to_ppm(0.500_015_5), 500_016);
        assert_eq!(fraction_to_ppm(0.500_015_4), 500_015);
        assert_eq!(fraction_to_ppm(0.000_001_5), 2);
        assert_eq!(fraction_to_ppm(0.999_999_5), 1_000_000);
        let p = parameters(0.500_015_5, true, 0.0);
        let million = Some(1_000_000);
        assert_eq!(
            ties(
                &p,
                &[
                    (500_016, 1, million, None),
                    (500_017, 0, million, None),
                    (10, 2, million, None),
                ]
            ),
            [0]
        );
        // A huge fraction cannot overflow the fit test; everything fits.
        for fraction in [1e30, 1e300] {
            let p = parameters(fraction, true, 0.0);
            for capacity in [1, u64::MAX] {
                let rank = Rank {
                    decode_cost: u64::MAX as f64,
                    fit_blocks: u64::MAX,
                    requests: 0,
                    capacity: Some(capacity),
                    taint: None,
                };
                assert!(p.fits(&rank), "{fraction} x {capacity}");
            }
        }
        // A rank without a capacity is not filtered.
        let p = parameters(0.7, true, 0.0);
        assert_eq!(
            ties(
                &p,
                &[
                    (5_000, 0, None, None),
                    (10, 1, cap, None),
                    (64, 0, cap, None)
                ]
            ),
            [0]
        );
    }

    /// Among fitting ranks the request count comes first, then `D + W * N`; equal keys tie.
    #[test]
    fn fitting_ranks_are_ordered_by_count_then_cost() {
        let p = PolicyConfig::default();
        assert_eq!(
            ties(
                &p,
                &[
                    (600, 1, CAP, None),
                    (500, 1, CAP, None),
                    (100, 2, CAP, None),
                    (500, 1, CAP, None)
                ]
            ),
            [1, 3]
        );
        // Without count priority, the default cost decides: 2,100 / 2,200 / 1,900.
        let p = parameters(1.0, false, 1_000.0);
        let cap = Some(10_000);
        assert_eq!(
            ties(
                &p,
                &[
                    (100, 2, cap, None),
                    (2_200, 0, cap, None),
                    (900, 1, cap, None)
                ]
            ),
            [2]
        );
        // A fractional W is compared as the default compares it: 11.5 / 11.0 / 11.0.
        let p = parameters(f64::INFINITY, false, 0.5);
        assert_eq!(
            ties(
                &p,
                &[
                    (10, 3, None, None),
                    (11, 0, None, None),
                    (10, 2, None, None)
                ]
            ),
            [1, 2]
        );
    }

    /// When nothing fits, the smallest footprint wins whatever its requests or taint, so a
    /// preferred rank never receives a request it cannot hold.
    #[test]
    fn nothing_fitting_falls_back_to_the_smallest_footprint() {
        let p = PolicyConfig::default();
        let rows = [
            (1_500, 0, CAP, None),
            (1_200, 9, CAP, None),
            (1_300, 1, CAP, Some(0.4)),
        ];
        assert_eq!(tie_set(&p, &ranks(&rows)), (vec![1], true));
        // A preferred rank that does not fit loses; one that fits wins: 900 / 950 x 0.4 = 380.
        assert_eq!(
            ties(
                &p,
                &[
                    (1_100, 0, CAP, Some(0.4)),
                    (900, 1, CAP, None),
                    (950, 1, CAP, Some(0.4))
                ]
            ),
            [2]
        );
    }

    /// The preferred-taint multiplier scales the cost after the count, never the count itself.
    #[test]
    fn taint_scales_the_cost_after_the_count() {
        let p = PolicyConfig::default();
        // Keys: (1, 500), (1, 600 x 0.8 = 480), (2, 100 x 0.4 = 40). A multiplier that also
        // scaled the count would let rank 2 win.
        assert_eq!(
            ties(
                &p,
                &[
                    (500, 1, CAP, None),
                    (600, 1, CAP, Some(0.8)),
                    (100, 2, CAP, Some(0.4))
                ]
            ),
            [1]
        );
    }

    /// With no capacity filter and no count priority, the tie set is that of the default
    /// plain-decode cost `D + W * N`.
    #[test]
    fn degenerate_parameters_tie_exactly_like_the_default_cost() {
        let mut rng = fastrand::Rng::with_seed(96);
        for _ in 0..4000 {
            let n_ranks = rng.usize(1..40);
            let w = [0.0, 500.0, 1000.0, 2000.0][rng.usize(0..4)];
            let rows: Vec<(u64, usize, Option<u64>, Option<f64>)> = (0..n_ranks)
                .map(|_| {
                    let d = rng.u64(0..4) * 1000 + rng.u64(0..3);
                    (d, rng.usize(0..4), Some(16_000), None)
                })
                .collect();
            let (ties, fallback) = tie_set(&parameters(f64::INFINITY, false, w), &ranks(&rows));
            let cost: Vec<f64> = rows.iter().map(|r| r.0 as f64 + w * r.1 as f64).collect();
            let min = cost.iter().cloned().fold(f64::INFINITY, f64::min);
            let expected: Vec<usize> = (0..n_ranks).filter(|&r| cost[r] == min).collect();
            assert_eq!(ties, expected);
            assert!(!fallback);
        }
    }

    /// On random states the tie set equals the one an integer oracle computes, and the picked row
    /// is one of its members.
    #[test]
    fn random_states_match_an_integer_oracle() {
        let mut rng = fastrand::Rng::with_seed(7);
        for _ in 0..4000 {
            let n_ranks = rng.usize(1..33);
            // The fraction as a ratio of integers: 95 / 100 or 1 / 1.
            let (num, den, fraction) = [(95, 100, 0.95), (1, 1, 1.0)][rng.usize(0..2)];
            let rows: Vec<(u64, usize, Option<u64>, Option<f64>)> = (0..n_ranks)
                .map(|_| {
                    let cap = rng.u64(10_000..20_000);
                    (rng.u64(0..25_000), rng.usize(0..10), Some(cap), None)
                })
                .collect();
            let fits = |r: &(u64, usize, Option<u64>, Option<f64>)| r.0 * den <= num * r.2.unwrap();
            let expected: Vec<usize> = if rows.iter().any(fits) {
                let best = rows
                    .iter()
                    .filter(|r| fits(r))
                    .map(|r| (r.1, r.0))
                    .min()
                    .unwrap();
                (0..n_ranks)
                    .filter(|&i| fits(&rows[i]) && (rows[i].1, rows[i].0) == best)
                    .collect()
            } else {
                let best = rows.iter().map(|r| r.0).min().unwrap();
                (0..n_ranks).filter(|&i| rows[i].0 == best).collect()
            };
            let p = parameters(fraction, true, 0.0);
            let rs = ranks(&rows);
            let (ties, fallback) = tie_set(&p, &rs);
            assert_eq!(ties, expected);
            assert_eq!(fallback, !rows.iter().any(fits));
            let picked = select_row(
                &p,
                0..rs.len(),
                |r| Rank {
                    capacity: None,
                    ..rs[r]
                },
                |r| rs[r].capacity,
                |k| rng.usize(0..k),
            );
            assert!(ties.contains(&picked.expect("non-empty")));
        }
    }

    /// The same seeded generator reproduces the same picks.
    #[test]
    fn seeded_picks_repeat() {
        let picks = |seed| {
            let rng = Arc::new(Mutex::new(fastrand::Rng::with_seed(seed)));
            let policy = host_policy(KvCapacityAwarePicker::new(
                PolicyConfig::default(),
                Some(rng),
            ));
            (0..50)
                .map(|_| host_select(&policy, None, &[(0, 0, 0); 24]))
                .collect::<Vec<_>>()
        };
        assert_eq!(picks(11), picks(11));
        assert_ne!(picks(11), picks(12));
    }

    /// A worker advertising `total_kv_blocks` (None: not reported) and taints.
    struct TestWorker {
        capacity: Option<u64>,
        taints: HashSet<String>,
    }

    impl WorkerConfigLike for TestWorker {
        fn data_parallel_start_rank(&self) -> u32 {
            0
        }
        fn data_parallel_size(&self) -> u32 {
            1
        }
        fn max_num_batched_tokens(&self) -> Option<u64> {
            None
        }
        fn total_kv_blocks(&self) -> Option<u64> {
            self.capacity
        }
        fn taints(&self) -> &HashSet<String> {
            &self.taints
        }
    }

    /// The host's `WorkerSelectionPolicy` around `picker`, as `provider` builds it for decode.
    fn host_policy(picker: KvCapacityAwarePicker) -> WorkerSelectionPolicy {
        WorkerSelectionPolicy::new("decode", Vec::new(), Box::new(picker))
    }

    /// Select through the host's policy among workers 1..=k given as
    /// `(booked decode blocks, this request's blocks, active requests)`, each advertising
    /// `total_kv_blocks = reported`; returns the worker id.
    fn host_select(
        policy: &WorkerSelectionPolicy,
        reported: Option<u64>,
        workers: &[(usize, usize, usize)],
    ) -> u64 {
        host_select_with(policy, workers, RoutingConstraints::default(), |_| {
            TestWorker {
                capacity: reported,
                taints: HashSet::new(),
            }
        })
    }

    fn host_select_with(
        policy: &WorkerSelectionPolicy,
        workers: &[(usize, usize, usize)],
        routing_constraints: RoutingConstraints,
        worker: impl Fn(u64) -> TestWorker,
    ) -> u64 {
        host_select_constrained(policy, workers, None, routing_constraints, worker)
    }

    fn host_select_constrained(
        policy: &WorkerSelectionPolicy,
        workers: &[(usize, usize, usize)],
        allowed_worker_ids: Option<HashSet<u64>>,
        routing_constraints: RoutingConstraints,
        worker: impl Fn(u64) -> TestWorker,
    ) -> u64 {
        let tracked_blocks = workers
            .iter()
            .map(|&(_, blocks, _)| blocks)
            .max()
            .unwrap_or(0);
        let mut request = SchedulingRequest {
            mode: ScheduleMode::QueryOnly { request_id: None },
            token_seq: Some((0..tracked_blocks as u64).collect()),
            isl_tokens: tracked_blocks * 16,
            caller_hints: Default::default(),
            affinity_target: None,
            pinned_worker: None,
            allowed_worker_ids,
            routing_constraints,
            router_config_override: None,
            track_prefill_tokens: false,
            policy_class: None,
            session_context: None,
            overlap: OverlapSignals::default(),
            kv_transfer_candidates: None,
            retain_kv_transfer_chain: false,
            shared_cache_hits: None,
            worker_loads: Default::default(),
            resp_tx: None,
        };
        for (i, &(booked, blocks, active)) in workers.iter().enumerate() {
            request.worker_loads.insert(
                WorkerWithDpRank::from_worker_id(i as u64 + 1),
                WorkerLoadProjection {
                    active_decode_blocks: booked,
                    additional_active_blocks: blocks,
                    active_requests: active,
                    ..Default::default()
                },
            );
        }
        let configs: HashMap<u64, TestWorker> = (1..=workers.len() as u64)
            .map(|id| (id, worker(id)))
            .collect();
        policy
            .select_worker(WorkerSelectionInput::configured(
                &configs,
                &request,
                request.eligibility(),
                16,
            ))
            .unwrap()
            .worker
            .worker_id
    }

    /// Through the host: the capacity filter on the advertised `total_kv_blocks`, the count priority
    /// and the over-capacity fallback.
    #[test]
    fn selects_through_the_host_policy() {
        let policy = host_policy(KvCapacityAwarePicker::new(PolicyConfig::default(), None));
        let pick = |workers: &[(usize, usize, usize)]| host_select(&policy, Some(1_000), workers);
        // Worker 1 has the fewest requests but 950 + 100 > 1,000; worker 2 fits with one more request.
        assert_eq!(pick(&[(950, 100, 0), (100, 100, 1), (100, 100, 2)]), 2);
        // Exactly at capacity fits (<=).
        assert_eq!(pick(&[(900, 100, 0), (100, 100, 1)]), 1);
        // Nothing fits: the smallest footprint, whatever its request count.
        assert_eq!(
            pick(&[(1_500, 100, 0), (1_200, 100, 9), (1_300, 100, 1)]),
            2
        );
    }

    /// Through the host, the request's preferred taints reach the picker: among workers with equal
    /// request counts the preferred one wins at a higher cost.
    #[test]
    fn preferred_taints_reach_the_picker_through_the_host() {
        let policy = host_policy(KvCapacityAwarePicker::new(PolicyConfig::default(), None));
        // D = 500 / 600 / 200 with 1 / 1 / 2 requests; workers 2 and 3 carry the "fast" taint.
        let workers = [(400, 100, 1), (500, 100, 1), (100, 100, 2)];
        let worker = |id: u64| TestWorker {
            capacity: Some(10_000),
            taints: if id == 1 {
                HashSet::new()
            } else {
                HashSet::from(["fast".to_string()])
            },
        };
        let preferred = RoutingConstraints {
            preferred_taints: HashMap::from([("fast".to_string(), 1.0)]),
            ..Default::default()
        };
        // exp(-tanh(1)) = 0.47 scales worker 2 to 280, below worker 1's 500; worker 3 has more
        // requests, so its lower cost does not matter.
        assert_eq!(host_select_with(&policy, &workers, preferred, worker), 2);
        assert_eq!(
            host_select_with(&policy, &workers, RoutingConstraints::default(), worker),
            1
        );
    }

    /// The advertised `total_kv_blocks` is the capacity; `capacity_blocks` applies only to a rank that
    /// does not report it (a reported zero counts as not reported). With neither, nothing is filtered.
    #[test]
    fn capacity_is_total_kv_blocks_then_the_parameter() {
        let workers = [(950, 100, 0), (100, 100, 1), (100, 100, 2)];
        let with = |capacity_blocks| {
            let config = Parameters {
                capacity_blocks,
                ..Parameters::default()
            }
            .compile()
            .unwrap();
            host_policy(KvCapacityAwarePicker::new(config, None))
        };
        // The reported capacity wins in both directions.
        assert_eq!(host_select(&with(Some(100_000)), Some(1_000), &workers), 2);
        assert_eq!(host_select(&with(Some(1_000)), Some(100_000), &workers), 1);
        // Not reported, or reported as zero: the parameter applies.
        assert_eq!(host_select(&with(Some(1_000)), None, &workers), 2);
        assert_eq!(host_select(&with(Some(1_000)), Some(0), &workers), 2);
        // Neither: not filtered, so the fewest requests wins.
        assert_eq!(host_select(&with(None), None, &workers), 1);
    }

    /// A decode-only policy YAML alongside the deprecated decode-weight flag, applied and validated
    /// as the Python `KvRouterConfig` constructor does: it resolves, decode skips the worker that
    /// does not fit (which the default `D + 1000 N` would pick), and prefill still constructs.
    #[test]
    fn resolves_alongside_the_decode_weight_flag() {
        const POLICY_YAML: &str = r#"
worker_selection:
  decode:
    type: dynamo-kv-capacity-aware
    parameters:
      capacity_blocks: 20000
      capacity_fraction: 1.0
      count_priority: true
      decode_active_request_weight: 0
"#;
        let configured = |yaml: &str| {
            let file = tempfile::NamedTempFile::new().unwrap();
            std::fs::write(file.path(), yaml).unwrap();
            let mut config = KvRouterConfig {
                router_policy_config: Some(file.path().display().to_string()),
                decode_active_request_weight: 1000.0,
                ..Default::default()
            };
            config.apply_policy_config().unwrap();
            config.validate().unwrap();
            assert_eq!(config.decode_active_request_weight, 1000.0);
            let mut registry = crate::default_registry();
            crate::register(&mut registry).unwrap();
            let factory = registry
                .resolve(&config)
                .unwrap()
                .expect("a configured decode policy resolves");
            (file, config, factory)
        };
        let partition = RoutingPartitionRef::new("model", "default");

        // The YAML resolves and builds both stages.
        let (_file, config, factory) = configured(POLICY_YAML);
        factory(WorkerSelectionPolicyContext::new(
            &SelectionConfig::from(&config),
            WorkerType::Decode,
            partition,
        ));
        factory(WorkerSelectionPolicyContext::new(
            &SelectionConfig::from(&config),
            WorkerType::Prefill,
            partition,
        ));

        // Same shape with a capacity of 1,000 blocks for workers that report none, so the two
        // policies disagree on one state.
        let small = POLICY_YAML.replace("20000", "1000");
        let (_file, config, factory) = configured(&small);
        let workers = [(950, 100, 0), (100, 100, 1), (100, 100, 2)];
        let decode = factory(WorkerSelectionPolicyContext::new(
            &SelectionConfig::from(&config),
            WorkerType::Decode,
            partition,
        ));
        assert_eq!(host_select(&decode, None, &workers), 2);
        // Like the default, the policy binds session-affinity targets.
        assert!(WorkerSelector::<TestWorker>::uses_exclusive_affinity_target(&decode));
        let default_decode = crate::default_policy(SelectionConfig::from(&config), "decode");
        assert_eq!(host_select(&default_decode, None, &workers), 1);

        // Decimal YAML rounding boundary: 0.5000155 rounds to 500,016 ppm, so 500,016 blocks fit
        // at capacity 1,000,000 and beat a rank with more active requests.
        const FRACTION_YAML: &str = r#"
worker_selection:
  decode:
    type: dynamo-kv-capacity-aware
    parameters:
      capacity_fraction: 0.5000155
"#;
        let (_file, config, factory) = configured(FRACTION_YAML);
        let decode = factory(WorkerSelectionPolicyContext::new(
            &SelectionConfig::from(&config),
            WorkerType::Decode,
            partition,
        ));
        assert_eq!(
            host_select(&decode, Some(1_000_000), &[(500_015, 1, 0), (100, 1, 1)],),
            1
        );
        assert_eq!(
            host_select(&decode, Some(1_000_000), &[(500_016, 1, 0), (100, 1, 1)],),
            2
        );
    }

    #[test]
    fn rejects_invalid_parameters() {
        let with = |f: fn(&mut Parameters)| {
            let mut p = Parameters::default();
            f(&mut p);
            p.compile()
        };
        assert!(with(|p| p.capacity_fraction = Some(0.0)).is_err());
        assert!(with(|p| p.capacity_fraction = Some(0.000_000_4)).is_err());
        assert!(with(|p| p.capacity_fraction = Some(0.000_000_5)).is_err());
        assert!(with(|p| p.capacity_fraction = Some(0.000_000_999_999)).is_err());
        assert!(with(|p| p.capacity_fraction = Some(0.000_001)).is_ok());
        assert!(with(|p| p.capacity_fraction = Some(f64::NAN)).is_err());
        assert!(with(|p| p.capacity_fraction = Some(f64::INFINITY)).is_err());
        assert!(with(|p| p.capacity_fraction = Some(f64::NEG_INFINITY)).is_err());
        assert!(with(|p| p.capacity_blocks = Some(0)).is_err());
        assert!(with(|p| p.decode_active_request_weight = -1.0).is_err());
        assert!(with(|p| p.capacity_fraction = None).is_ok());
        assert!(Parameters::default().compile().is_ok());
    }

    /// Any prompt blocks the slot tracker did not hash (a trailing partial block, blocks
    /// excluded by a lookahead window, or an untracked prompt) still count in the scheduler's
    /// post-admission `potential_decode_blocks`; the fit check and over-capacity fallback must
    /// use that exact integer footprint so a full rank never beats a rank that has room.
    #[test]
    fn post_admission_footprint_counts_all_untracked_request_blocks() {
        type WorkerSpec = (u64, Option<(usize, usize, usize)>, Option<u64>);
        let policy = host_policy(KvCapacityAwarePicker::new(PolicyConfig::default(), None));
        let select = |isl_tokens: usize, token_seq: Option<Vec<u64>>, workers: &[WorkerSpec]| {
            let mut request = SchedulingRequest {
                mode: ScheduleMode::QueryOnly { request_id: None },
                token_seq,
                isl_tokens,
                caller_hints: Default::default(),
                affinity_target: None,
                pinned_worker: None,
                allowed_worker_ids: None,
                routing_constraints: RoutingConstraints::default(),
                router_config_override: None,
                track_prefill_tokens: false,
                policy_class: None,
                session_context: None,
                overlap: OverlapSignals::default(),
                kv_transfer_candidates: None,
                retain_kv_transfer_chain: false,
                shared_cache_hits: None,
                worker_loads: Default::default(),
                resp_tx: None,
            };
            let mut configs = HashMap::new();
            for &(id, load, capacity) in workers {
                configs.insert(
                    id,
                    TestWorker {
                        capacity,
                        taints: HashSet::new(),
                    },
                );
                if let Some((booked, additional, active)) = load {
                    request.worker_loads.insert(
                        WorkerWithDpRank::from_worker_id(id),
                        WorkerLoadProjection {
                            active_decode_blocks: booked,
                            additional_active_blocks: additional,
                            active_requests: active,
                            ..Default::default()
                        },
                    );
                }
            }
            policy
                .select_worker(WorkerSelectionInput::configured(
                    &configs,
                    &request,
                    request.eligibility(),
                    16,
                ))
                .unwrap()
        };

        // Lookahead window: 32 tokens / 16-token blocks with 1 lookahead token produces 1 tracked
        // hash out of 2 request blocks. Worker 1 has 100 booked + 1 tracked = 101
        // `decode_cost_blocks`, but 102 post-admission blocks against capacity 101; worker 2 has
        // room (52 <= 101) despite more active requests.
        let lookahead_over = select(
            32,
            Some(vec![0]),
            &[
                (1, Some((100, 1, 0)), Some(101)),
                (2, Some((50, 1, 1)), Some(101)),
            ],
        );
        assert_eq!(lookahead_over.worker.worker_id, 2);
        assert_eq!(lookahead_over.potential_decode_blocks, 52);

        // At capacity 102, worker 1 fits exactly (102 <= 102) and wins on fewer active requests.
        let lookahead_boundary = select(
            32,
            Some(vec![0]),
            &[
                (1, Some((100, 1, 0)), Some(102)),
                (2, Some((50, 1, 1)), Some(102)),
            ],
        );
        assert_eq!(lookahead_boundary.worker.worker_id, 1);
        assert_eq!(lookahead_boundary.potential_decode_blocks, 102);

        // Observed ranks with an untracked prompt (`token_seq = None`): all 2 request blocks are
        // untracked, so worker 1's post-admission footprint is 102 > 101 despite
        // `decode_cost_blocks = 100`.
        let untracked_over = select(
            32,
            None,
            &[
                (1, Some((100, 0, 0)), Some(101)),
                (2, Some((50, 0, 1)), Some(101)),
            ],
        );
        assert_eq!(untracked_over.worker.worker_id, 2);
        assert_eq!(untracked_over.potential_decode_blocks, 52);

        let untracked_boundary = select(
            32,
            None,
            &[
                (1, Some((100, 0, 0)), Some(102)),
                (2, Some((50, 0, 1)), Some(102)),
            ],
        );
        assert_eq!(untracked_boundary.worker.worker_id, 1);
        assert_eq!(untracked_boundary.potential_decode_blocks, 102);

        // 33 tokens / 16-token blocks: 2 complete blocks + 1 partial tail block = 3 blocks.
        // Worker 1 has 100 booked + 2 complete = 102 `decode_cost_blocks`, but 103 post-admission
        // blocks against capacity 102; worker 2 has room (53 <= 102) despite more active requests.
        let result = select(
            33,
            Some(vec![0, 1]),
            &[
                (1, Some((100, 2, 0)), Some(102)),
                (2, Some((50, 2, 1)), Some(102)),
            ],
        );
        assert_eq!(result.worker.worker_id, 2);
        assert_eq!(result.potential_decode_blocks, 53);

        // At capacity 103, worker 1 fits exactly (103 <= 103) and wins on fewer active requests.
        let boundary = select(
            33,
            Some(vec![0, 1]),
            &[
                (1, Some((100, 2, 0)), Some(103)),
                (2, Some((50, 2, 1)), Some(103)),
            ],
        );
        assert_eq!(boundary.worker.worker_id, 1);
        assert_eq!(boundary.potential_decode_blocks, 103);

        // Full active overlap on the 2 complete blocks still adds the 1 partial tail block (101).
        let overlap_tail = select(
            33,
            Some(vec![0, 1]),
            &[
                (1, Some((100, 0, 0)), Some(100)),
                (2, Some((50, 0, 1)), Some(100)),
            ],
        );
        assert_eq!(overlap_tail.worker.worker_id, 2);
        assert_eq!(overlap_tail.potential_decode_blocks, 51);

        // Short prompt (< 1 block): 0 complete blocks, 1 partial tail block (101 > 100).
        let short_prompt = select(
            15,
            Some(vec![]),
            &[
                (1, Some((100, 0, 0)), Some(100)),
                (2, Some((50, 0, 1)), Some(100)),
            ],
        );
        assert_eq!(short_prompt.worker.worker_id, 2);
        assert_eq!(short_prompt.potential_decode_blocks, 51);

        // Unobserved worker (missing load projection): counts full request blocks (3 > 2, 2 > 1).
        let unobserved_tracked = select(
            33,
            Some(vec![0, 1]),
            &[(1, None, Some(2)), (2, Some((0, 2, 1)), Some(10))],
        );
        assert_eq!(unobserved_tracked.worker.worker_id, 2);
        assert_eq!(unobserved_tracked.potential_decode_blocks, 3);

        let unobserved_untracked = select(
            32,
            None,
            &[(1, None, Some(1)), (2, Some((0, 0, 1)), Some(10))],
        );
        assert_eq!(unobserved_untracked.worker.worker_id, 2);
        assert_eq!(unobserved_untracked.potential_decode_blocks, 2);

        // Exact integer accounting above 2^53: an f64 round-trip would collapse 2^53 + 1 to 2^53.
        let two_to_53 = 1usize << 53;
        let high_fit = select(
            32,
            Some(vec![0, 1]),
            &[
                (1, Some((two_to_53 + 1, 0, 0)), Some(two_to_53 as u64)),
                (2, Some((50, 0, 1)), Some(two_to_53 as u64)),
            ],
        );
        assert_eq!(high_fit.worker.worker_id, 2);
        assert_eq!(high_fit.potential_decode_blocks, 50);

        let high_over = select(
            32,
            Some(vec![0, 1]),
            &[
                (1, Some((two_to_53 + 1, 0, 0)), Some(100)),
                (2, Some((two_to_53, 0, 5)), Some(100)),
            ],
        );
        assert_eq!(high_over.worker.worker_id, 2);
        assert_eq!(high_over.potential_decode_blocks, two_to_53);

        // Overflow in the slot-tracker projection saturates instead of panicking or wrapping to 0
        // and falsely passing the capacity check.
        let projection_overflow = select(
            32,
            Some(vec![0, 1]),
            &[
                (1, Some((usize::MAX, 1, 0)), Some(100)),
                (2, Some((50, 1, 1)), Some(100)),
            ],
        );
        assert_eq!(projection_overflow.worker.worker_id, 2);
        assert_eq!(projection_overflow.potential_decode_blocks, 51);
    }

    /// Count `WARN` events emitted by this module while running `f`.
    fn count_warnings(f: impl FnOnce()) -> usize {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct WarnCounter(Arc<AtomicUsize>);
        impl tracing::Subscriber for WarnCounter {
            fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
                *metadata.level() == tracing::Level::WARN
                    && metadata.target() == "dynamo_router_policies::kv_capacity_aware"
            }
            fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
                tracing::span::Id::from_u64(1)
            }
            fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}
            fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {
            }
            fn event(&self, event: &tracing::Event<'_>) {
                if self.enabled(event.metadata()) {
                    self.0.fetch_add(1, Ordering::Relaxed);
                }
            }
            fn enter(&self, _span: &tracing::span::Id) {}
            fn exit(&self, _span: &tracing::span::Id) {}
        }

        let count = Arc::new(AtomicUsize::new(0));
        tracing::subscriber::with_default(WarnCounter(Arc::clone(&count)), f);
        count.load(Ordering::Relaxed)
    }

    /// Switching between disjoint candidate subsets (required taints or `allowed_worker_ids`) does
    /// not drop live ranks from `warned`, so each rank without a known capacity warns once.
    #[test]
    fn warns_once_per_rank_across_disjoint_candidate_sets() {
        let workers = [(100, 100, 0), (100, 100, 0)];

        // Disjoint required taints.
        let policy = host_policy(KvCapacityAwarePicker::new(PolicyConfig::default(), None));
        let worker = |id: u64| TestWorker {
            capacity: None,
            taints: HashSet::from([if id == 1 { "pool-a" } else { "pool-b" }.to_string()]),
        };
        let req_taint = |taint: &str| RoutingConstraints {
            required_taints: HashSet::from([taint.to_string()]),
            ..Default::default()
        };
        let taint_warns: Vec<usize> = ["pool-a", "pool-b", "pool-a", "pool-b", "pool-a", "pool-b"]
            .into_iter()
            .map(|taint| {
                count_warnings(|| {
                    let picked = host_select_with(&policy, &workers, req_taint(taint), worker);
                    assert_eq!(picked, if taint == "pool-a" { 1 } else { 2 });
                })
            })
            .collect();
        assert_eq!(taint_warns, [1, 1, 0, 0, 0, 0]);

        // Disjoint allowed_worker_ids.
        let policy = host_policy(KvCapacityAwarePicker::new(PolicyConfig::default(), None));
        let plain = |_| TestWorker {
            capacity: None,
            taints: HashSet::new(),
        };
        let allowed_warns: Vec<usize> = [1u64, 2, 1, 2, 1, 2]
            .into_iter()
            .map(|id| {
                count_warnings(|| {
                    let picked = host_select_constrained(
                        &policy,
                        &workers,
                        Some(HashSet::from([id])),
                        RoutingConstraints::default(),
                        plain,
                    );
                    assert_eq!(picked, id);
                })
            })
            .collect();
        assert_eq!(allowed_warns, [1, 1, 0, 0, 0, 0]);
    }

    /// `warned` stays bounded by `MAX_WARNED_RANKS`: known ranks never trigger suppression, and
    /// once more than `MAX_WARNED_RANKS` distinct unknown-capacity ranks are observed, one
    /// pool-level warning suppresses all subsequent emissions across later selections.
    #[test]
    fn warned_ranks_suppress_after_cap() {
        let picker = KvCapacityAwarePicker::new(PolicyConfig::default(), None);

        let initial_warns = count_warnings(|| {
            for id in 0..MAX_WARNED_RANKS as u64 {
                picker.warn_unknown(WorkerWithDpRank::from_worker_id(id));
            }
        });
        assert_eq!(initial_warns, MAX_WARNED_RANKS);
        assert_eq!(picker.warned.lock().ranks.len(), MAX_WARNED_RANKS);
        assert!(!picker.warn_suppressed.load(Ordering::Relaxed));

        // Known ranks at the cap neither re-warn nor trigger suppression.
        let repeat_warns = count_warnings(|| {
            picker.warn_unknown(WorkerWithDpRank::from_worker_id(0));
            picker.warn_unknown(WorkerWithDpRank::from_worker_id(
                MAX_WARNED_RANKS as u64 - 1,
            ));
        });
        assert_eq!(repeat_warns, 0);
        assert_eq!(picker.warned.lock().ranks.len(), MAX_WARNED_RANKS);
        assert!(!picker.warn_suppressed.load(Ordering::Relaxed));

        // One more unseen rank emits the single pool-level suppression warning and releases the set.
        let extra = WorkerWithDpRank::from_worker_id(MAX_WARNED_RANKS as u64);
        assert_eq!(count_warnings(|| picker.warn_unknown(extra)), 1);
        assert!(picker.warn_suppressed.load(Ordering::Relaxed));
        assert!(picker.warned.lock().ranks.is_empty());

        // Subsequent checks for new or previously seen ranks emit no further warnings.
        assert_eq!(count_warnings(|| picker.warn_unknown(extra)), 0);
        assert_eq!(
            count_warnings(|| picker.warn_unknown(WorkerWithDpRank::from_worker_id(0))),
            0
        );
        assert_eq!(
            count_warnings(|| {
                picker.warn_unknown(WorkerWithDpRank::from_worker_id(
                    MAX_WARNED_RANKS as u64 + 1,
                ))
            }),
            0
        );

        // Full selections over a cap-plus-one pool of tied unknown-capacity ranks emit
        // MAX_WARNED_RANKS + 1 warnings on the first selection and zero on subsequent selections.
        let pool_size = MAX_WARNED_RANKS + 1;
        let policy = host_policy(KvCapacityAwarePicker::new(PolicyConfig::default(), None));
        let mut request = SchedulingRequest {
            mode: ScheduleMode::QueryOnly { request_id: None },
            token_seq: Some(vec![0]),
            isl_tokens: 16,
            caller_hints: Default::default(),
            affinity_target: None,
            pinned_worker: None,
            allowed_worker_ids: None,
            routing_constraints: RoutingConstraints::default(),
            router_config_override: None,
            track_prefill_tokens: false,
            policy_class: None,
            session_context: None,
            overlap: OverlapSignals::default(),
            kv_transfer_candidates: None,
            retain_kv_transfer_chain: false,
            shared_cache_hits: None,
            worker_loads: Default::default(),
            resp_tx: None,
        };
        let mut configs = HashMap::with_capacity(pool_size);
        for id in 1..=pool_size as u64 {
            configs.insert(
                id,
                TestWorker {
                    capacity: None,
                    taints: HashSet::new(),
                },
            );
            request.worker_loads.insert(
                WorkerWithDpRank::from_worker_id(id),
                WorkerLoadProjection {
                    active_decode_blocks: 100,
                    additional_active_blocks: 1,
                    active_requests: 0,
                    ..Default::default()
                },
            );
        }
        let select_once = || {
            let result = policy
                .select_worker(WorkerSelectionInput::configured(
                    &configs,
                    &request,
                    request.eligibility(),
                    16,
                ))
                .unwrap();
            assert!((1..=pool_size as u64).contains(&result.worker.worker_id));
        };
        assert_eq!(count_warnings(select_once), pool_size);
        assert_eq!(count_warnings(select_once), 0);
        assert_eq!(count_warnings(select_once), 0);
    }
}
