// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The compute forecast: prefill and decode step times fitted online from forward passes, with
//! the measured step table as their prior, and each turn's TTFT from the prefill queue model.
//!
//! [`Fitted`] holds one linear model of a prefill pass and one of a decode step, per worker and
//! for the pool, fitted by decayed least squares. With no recent passes a model returns to the
//! table. [`Forecast`] joins it with [`QueueModel`], which projects when a turn's prefill ends.

use std::collections::BTreeMap;

use crate::config::{QueueModelConfig, StepTable};
use crate::inputs::ForwardPass;
use crate::queue_model::QueueModel;
use dynamo_kv_router::plugins::request_classifier::WorkerWithDpRank;

/// How fast a measured pass or turn ages out of every fit, s.
pub const FIT_TAU_S: f64 = 600.0;
/// Samples (aged) before a learned rate or ratio is used.
pub const FIT_MIN_SAMPLES: f64 = 20.0;

/// The segment `x` falls in and its position in it, clamped to the axis.
fn bracket(axis: &[f64], x: f64) -> (usize, usize, f64) {
    let last = axis.len() - 1;
    if last == 0 || x <= axis[0] {
        return (0, 0, 0.0);
    }
    if x >= axis[last] {
        return (last, last, 0.0);
    }
    let hi = axis.partition_point(|p| *p <= x);
    let lo = hi - 1;
    (lo, hi, (x - axis[lo]) / (axis[hi] - axis[lo]))
}

impl StepTable {
    /// The prefill curve at `work` tokens: piecewise linear, extrapolated past the last point
    /// with the last segment's slope.
    fn curve(&self, work: f64) -> f64 {
        let (xs, ys) = (&self.prefill_tokens, &self.prefill_s);
        let last = xs.len() - 1;
        if last > 0 && work > xs[last] {
            let slope = (ys[last] - ys[last - 1]) / (xs[last] - xs[last - 1]);
            return ys[last] + slope * (work - xs[last]);
        }
        let (lo, hi, t) = bracket(xs, work);
        ys[lo] + (ys[hi] - ys[lo]) * t
    }

    /// One prefill of `new_tokens` over `prefix_tokens` cached: the curve at
    /// `new + prefix_weight x prefix`.
    pub fn prefill_s(&self, new_tokens: u64, prefix_tokens: u64) -> f64 {
        self.curve(new_tokens as f64 + self.prefix_weight * prefix_tokens as f64)
    }

    fn decode_at(&self, b: usize, c: usize) -> f64 {
        self.decode_s[b * self.decode_context.len() + c]
    }

    /// One decode step of `batch` requests at `context_tokens` each: bilinear, clamped to the
    /// grid (so it under-predicts beyond it).
    pub fn decode_s(&self, batch: u64, context_tokens: u64) -> f64 {
        if batch == 0 {
            return 0.0;
        }
        let (b0, b1, tb) = bracket(&self.decode_batch, batch as f64);
        let (c0, c1, tc) = bracket(&self.decode_context, context_tokens as f64);
        let row = |b| self.decode_at(b, c0) + (self.decode_at(b, c1) - self.decode_at(b, c0)) * tc;
        row(b0) + (row(b1) - row(b0)) * tb
    }
}

/// A decayed ratio of measured to forecast, kept within `min` and `max`.
#[derive(Clone, Debug)]
pub struct Calibrator {
    min: f64,
    max: f64,
    forecast: f64,
    measured: f64,
    samples: f64,
    at_s: Option<f64>,
}

impl Calibrator {
    pub fn new(min: f64, max: f64) -> Self {
        Self {
            min,
            max,
            forecast: 0.0,
            measured: 0.0,
            samples: 0.0,
            at_s: None,
        }
    }

    fn decay(&mut self, now_s: f64) {
        if let Some(t) = self.at_s {
            let k = (-(now_s - t).max(0.0) / FIT_TAU_S).exp();
            self.forecast *= k;
            self.measured *= k;
            self.samples *= k;
        }
        self.at_s = Some(self.at_s.map_or(now_s, |t| t.max(now_s)));
    }

    /// One sample: the forecast said `forecast_s`, the engine took `measured_s`.
    pub fn observe(&mut self, now_s: f64, forecast_s: f64, measured_s: f64) {
        if !(forecast_s.is_finite() && measured_s.is_finite() && forecast_s > 0.0)
            || measured_s < 0.0
        {
            return;
        }
        self.decay(now_s);
        self.forecast += forecast_s;
        self.measured += measured_s;
        self.samples += 1.0;
    }

    /// Measured over forecast at `now_s`: 1 until [`FIT_MIN_SAMPLES`] (aged) are in.
    pub fn ratio(&self, now_s: f64) -> f64 {
        let k = self
            .at_s
            .map_or(1.0, |t| (-(now_s - t).max(0.0) / FIT_TAU_S).exp());
        if self.samples * k < FIT_MIN_SAMPLES || self.forecast <= 0.0 {
            return 1.0;
        }
        (self.measured / self.forecast).clamp(self.min, self.max)
    }
}

/// A linear model fitted by decayed, weighted least squares with a fixed prior.
///
/// Minimises `sum_i w_i k_i (y_i - theta . phi_i)^2 + (theta - theta0)' A0 (theta - theta0)`,
/// where `k_i = exp(-(now - t_i) / FIT_TAU_S)` ages each pass out and `w_i = 1 / prior(phi_i)^2`
/// makes the error relative. `A0` is the prior's precision: the table's own points, weighted to
/// count as `prior_samples` passes, so with no recent data the model returns to the table and
/// where data never reach (a prompt longer than any seen) the table still answers. Slopes are
/// kept non-negative (a coefficient the data push below 0 is held at 0 and the rest refitted).
#[derive(Clone, Debug)]
pub struct Lsq<const K: usize> {
    prior_a: [[f64; K]; K],
    prior_b: [f64; K],
    a: [[f64; K]; K],
    b: [f64; K],
    n: f64,
    at_s: Option<f64>,
    theta: [f64; K],
    dirty: bool,
}

/// Solve `m x = v` by Gaussian elimination with partial pivoting, with the coordinates in
/// `fixed` held at 0. `None` when singular.
#[allow(clippy::needless_range_loop)]
fn solve<const K: usize>(m: &[[f64; K]; K], v: &[f64; K], fixed: &[bool; K]) -> Option<[f64; K]> {
    let idx: Vec<usize> = (0..K).filter(|i| !fixed[*i]).collect();
    let n = idx.len();
    let mut a: Vec<Vec<f64>> = idx
        .iter()
        .map(|&i| {
            let mut row: Vec<f64> = idx.iter().map(|&j| m[i][j]).collect();
            row.push(v[i]);
            row
        })
        .collect();
    for col in 0..n {
        let piv = (col..n).max_by(|&x, &y| a[x][col].abs().total_cmp(&a[y][col].abs()))?;
        let pivot = a[piv][col].abs();
        if pivot.is_nan() || pivot <= 1e-12 * m[idx[col]][idx[col]].abs().max(1e-300) {
            return None;
        }
        a.swap(col, piv);
        for r in 0..n {
            if r != col {
                let f = a[r][col] / a[col][col];
                if f != 0.0 {
                    for c in col..=n {
                        a[r][c] -= f * a[col][c];
                    }
                }
            }
        }
    }
    let mut x = [0.0; K];
    for (k, &i) in idx.iter().enumerate() {
        x[i] = a[k][n] / a[k][k];
    }
    Some(x)
}

#[allow(clippy::needless_range_loop)]
impl<const K: usize> Lsq<K> {
    /// A model whose prior is the weighted least-squares fit to `points` (features, seconds),
    /// worth `prior_samples` passes.
    pub fn from_prior(points: &[([f64; K], f64)], prior_samples: f64) -> Self {
        let mut a = [[0.0; K]; K];
        let mut b = [0.0; K];
        for (phi, y) in points {
            let w = 1.0 / (y * y).max(1e-12);
            for i in 0..K {
                b[i] += w * phi[i] * y;
                for j in 0..K {
                    a[i][j] += w * phi[i] * phi[j];
                }
            }
        }
        let scale = prior_samples / points.len().max(1) as f64;
        for i in 0..K {
            b[i] *= scale;
            for j in 0..K {
                a[i][j] *= scale;
            }
        }
        // A little ridge, so features the prior cannot tell apart (requests and the intercept
        // for single-request points) still solve; the data separate them.
        for (i, row) in a.iter_mut().enumerate() {
            row[i] *= 1.0 + 1e-6;
        }
        let mut m = Self {
            prior_a: a,
            prior_b: b,
            a: [[0.0; K]; K],
            b: [0.0; K],
            n: 0.0,
            at_s: None,
            theta: [0.0; K],
            dirty: true,
        };
        m.refit();
        m
    }

    fn refit(&mut self) {
        let mut m = self.prior_a;
        let mut v = self.prior_b;
        for i in 0..K {
            v[i] += self.b[i];
            for j in 0..K {
                m[i][j] += self.a[i][j];
            }
        }
        let mut fixed = [false; K];
        for _ in 0..K {
            let Some(x) = solve(&m, &v, &fixed) else {
                return;
            };
            // The intercept (index 0) may be negative only if the fit says so; slopes may not.
            let neg: Vec<usize> = (1..K).filter(|i| !fixed[*i] && x[*i] < 0.0).collect();
            if neg.is_empty() {
                self.theta = x;
                self.dirty = false;
                return;
            }
            for i in neg {
                fixed[i] = true;
            }
        }
    }

    fn decay(&mut self, now_s: f64) {
        if let Some(t) = self.at_s {
            let k = (-(now_s - t).max(0.0) / FIT_TAU_S).exp();
            if k < 1.0 {
                for i in 0..K {
                    self.b[i] *= k;
                    for j in 0..K {
                        self.a[i][j] *= k;
                    }
                }
                self.n *= k;
            }
        }
        self.at_s = Some(self.at_s.map_or(now_s, |t| t.max(now_s)));
    }

    /// One measured pass: features `phi`, `y` seconds; `scale` the prior's answer for it (the
    /// weight is `1 / scale^2`, so errors count relative to the pass's size).
    pub fn observe(&mut self, now_s: f64, phi: [f64; K], y: f64, scale: f64) {
        if !(y.is_finite() && y > 0.0 && scale.is_finite() && scale > 0.0) {
            return;
        }
        self.decay(now_s);
        let w = 1.0 / (scale * scale);
        for i in 0..K {
            self.b[i] += w * phi[i] * y;
            for j in 0..K {
                self.a[i][j] += w * phi[i] * phi[j];
            }
        }
        self.n += 1.0;
        self.dirty = true;
    }

    /// Passes seen, aged to `now_s`.
    pub fn samples(&self, now_s: f64) -> f64 {
        self.at_s
            .map_or(0.0, |t| self.n * (-(now_s - t).max(0.0) / FIT_TAU_S).exp())
    }

    pub fn theta(&mut self) -> [f64; K] {
        if self.dirty {
            self.refit();
        }
        self.theta
    }

    /// The fitted answer for `phi` (theta must be current: see [`Self::theta`]).
    pub fn predict(&self, phi: [f64; K]) -> f64 {
        (0..K).map(|i| self.theta[i] * phi[i]).sum::<f64>().max(0.0)
    }
}

/// Prefill pass features: 1, requests, new tokens / 1e3, attention work / 1e6. Each request's new
/// tokens attend over its prefix and over half of themselves, with the pass's totals split evenly.
pub fn prefill_phi(requests: u64, new_tokens: u64, prefix_tokens: u64) -> [f64; 4] {
    let n = requests.max(1) as f64;
    let q = new_tokens as f64;
    let p = prefix_tokens as f64;
    [1.0, n, q / 1e3, q * (p + q / 2.0) / n / 1e6]
}

/// Decode step features: 1, batch, summed context / 1e6, sqrt(batch).
pub fn decode_phi(batch: u64, context_tokens: u64) -> [f64; 4] {
    let b = batch as f64;
    [1.0, b, b * context_tokens as f64 / 1e6, b.sqrt()]
}

/// One worker's (or the pool's) fitted prefill and decode models.
#[derive(Clone, Debug)]
pub struct FitPair {
    pub prefill: Lsq<4>,
    pub decode: Lsq<4>,
}

/// The fitted model of the engines' step times.
#[derive(Clone, Debug)]
pub struct Fitted {
    prior: FitPair,
    pub pool: FitPair,
    pub workers: BTreeMap<WorkerWithDpRank, FitPair>,
}

/// Points a prior is fitted to: features and seconds.
type PriorPoints = Vec<([f64; 4], f64)>;

/// What the prior is fitted to: the table's prefill points at a few prefixes, its decode grid.
fn prior_points(table: &StepTable) -> (PriorPoints, PriorPoints) {
    let mut pre = Vec::new();
    for &n in &table.prefill_tokens {
        if n < 1.0 {
            continue;
        }
        for prefix in [0u64, 4096, 16384, 65536] {
            let y = table.prefill_s(n as u64, prefix);
            pre.push((prefill_phi(1, n as u64, prefix), y));
        }
    }
    let mut dec = Vec::new();
    for &b in &table.decode_batch {
        for &c in &table.decode_context {
            let y = table.decode_s(b as u64, c as u64);
            dec.push((decode_phi(b as u64, c as u64), y));
        }
    }
    (pre, dec)
}

/// The prior's weight, in passes.
const FIT_PRIOR_SAMPLES: f64 = 20.0;

impl FitPair {
    fn new(table: &StepTable) -> Self {
        let (pre, dec) = prior_points(table);
        Self {
            prefill: Lsq::from_prior(&pre, FIT_PRIOR_SAMPLES),
            decode: Lsq::from_prior(&dec, FIT_PRIOR_SAMPLES),
        }
    }

    fn observe(&mut self, now_s: f64, pass: &ForwardPass, table: &StepTable) {
        if pass.prefill_tokens > 0 && pass.decode_batch == 0 {
            let reqs = u64::from(pass.prefill_requests.max(1));
            let phi = prefill_phi(reqs, pass.prefill_tokens, pass.prefill_prefix_tokens);
            // Relative to the table's answer, unlike decode: weighting prefill by the fit's own
            // answer is unstable on heavy-tailed passes (on a recorded run, mean error by bucket
            // .03-.08 -> .08-.15).
            let scale = table.prefill_s(pass.prefill_tokens, pass.prefill_prefix_tokens);
            self.prefill.observe(now_s, phi, pass.step_s, scale);
        } else if pass.prefill_tokens == 0 && pass.decode_batch > 0 {
            let b = u64::from(pass.decode_batch);
            let phi = decode_phi(b, pass.mean_context_tokens);
            // The error is relative to the fit's own answer for the pass, not the
            // table's. A table far from the engine (another model's, about 10x high
            // and far steeper in batch) otherwise weights a batch-200 pass 100-1000x less than
            // a batch-5 one, and the fit overstated the step at large batch by about a quarter.
            // The table answers only while the fit has no answer.
            let own = self.decode.predict(phi);
            let scale = if own.is_finite() && own > 0.0 {
                own
            } else {
                table.decode_s(b, pass.mean_context_tokens)
            };
            self.decode.observe(now_s, phi, pass.step_s, scale);
        }
    }

    fn refresh(&mut self) {
        self.prefill.theta();
        self.decode.theta();
    }
}

impl Fitted {
    pub fn new(table: &StepTable) -> Self {
        let prior = FitPair::new(table);
        Self {
            pool: prior.clone(),
            prior,
            workers: BTreeMap::new(),
        }
    }

    pub fn observe(&mut self, now_s: f64, pass: &ForwardPass, table: &StepTable) {
        self.pool.observe(now_s, pass, table);
        self.pool.refresh();
        let w = self
            .workers
            .entry(pass.worker)
            .or_insert_with(|| self.prior.clone());
        w.observe(now_s, pass, table);
        w.refresh();
    }

    /// One prefill of `new_tokens` over `prefix_tokens` cached, on the pool.
    pub fn prefill_s(&self, new_tokens: u64, prefix_tokens: u64) -> f64 {
        self.pool
            .prefill
            .predict(prefill_phi(1, new_tokens, prefix_tokens))
    }

    pub fn decode_s(&self, batch: u64, context_tokens: u64) -> f64 {
        if batch == 0 {
            return 0.0;
        }
        self.pool.decode.predict(decode_phi(batch, context_tokens))
    }

    /// The largest decode batch whose step stays within `limit_s` at `context_tokens`; at most
    /// `cap`.
    pub fn max_batch(&self, context_tokens: u64, limit_s: f64, cap: u64) -> u64 {
        largest_batch(cap, |b| self.decode_s(b, context_tokens) <= limit_s)
    }
}

/// The largest batch in 1..=`cap` that is `ok`, 0 when 1 is not. The step grows with the batch,
/// so a search finds it.
fn largest_batch(cap: u64, ok: impl Fn(u64) -> bool) -> u64 {
    if !ok(1) {
        return 0;
    }
    let (mut lo, mut hi) = (1, cap.max(1));
    if ok(hi) {
        return hi;
    }
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if ok(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// The step table, the model fitted over it, and the prefill queues.
#[derive(Clone, Debug)]
pub struct Forecast {
    pub table: StepTable,
    pub fitted: Fitted,
    pub queue: QueueModel,
}

impl Forecast {
    pub fn new(table: StepTable, queue: QueueModelConfig) -> Self {
        Self {
            fitted: Fitted::new(&table),
            queue: QueueModel::new(queue, &table),
            table,
        }
    }

    pub fn on_forward_pass(&mut self, now_s: f64, pass: &ForwardPass) {
        self.queue.on_pass(now_s, pass);
        self.fitted.observe(now_s, pass, &self.table);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table() -> StepTable {
        StepTable {
            prefill_tokens: vec![0.0, 1000.0, 2000.0],
            prefill_s: vec![0.01, 0.11, 0.31],
            prefix_weight: 0.1,
            decode_batch: vec![1.0, 10.0],
            decode_context: vec![1000.0, 2000.0],
            decode_s: vec![0.010, 0.012, 0.020, 0.030],
        }
    }

    #[test]
    fn prefill_interpolates_and_extrapolates() {
        let t = table();
        assert!((t.prefill_s(500, 0) - 0.06).abs() < 1e-12);
        assert!(
            (t.prefill_s(500, 5000) - 0.11).abs() < 1e-12,
            "prefix at its weight"
        );
        assert!(
            (t.prefill_s(3000, 0) - 0.51).abs() < 1e-12,
            "last slope past the grid"
        );
    }

    #[test]
    fn decode_is_bilinear_and_clamped() {
        let t = table();
        assert_eq!(t.decode_s(0, 1000), 0.0);
        assert!((t.decode_s(1, 1500) - 0.011).abs() < 1e-12);
        assert!((t.decode_s(10, 1000) - 0.020).abs() < 1e-12);
        assert!((t.decode_s(100, 9000) - 0.030).abs() < 1e-12);
    }

    #[test]
    fn max_batch_finds_the_largest_batch_under_the_limit() {
        assert_eq!(largest_batch(1000, |b| b <= 5), 5);
        assert_eq!(largest_batch(1000, |_| false), 0);
        assert_eq!(largest_batch(64, |_| true), 64);
    }

    #[test]
    fn calibration_moves_off_one_after_enough_samples_and_decays() {
        let mut c = Calibrator::new(0.5, 4.0);
        for i in 0..19 {
            c.observe(f64::from(i), 1.0, 2.0);
        }
        assert_eq!(c.ratio(19.0), 1.0, "too few samples");
        for i in 19..40 {
            c.observe(f64::from(i), 1.0, 2.0);
        }
        assert!((c.ratio(40.0) - 2.0).abs() < 1e-9);
        for i in 40..140 {
            c.observe(f64::from(i), 1.0, 10.0);
        }
        assert_eq!(c.ratio(140.0), 4.0, "clamped at max");
        assert_eq!(c.ratio(6000.0), 1.0, "decayed below FIT_MIN_SAMPLES");
    }

    /// An engine that is the table for short prompts and 1.4x slower for long ones (its
    /// attention costs more than the table's prefix weight says). The fitted model learns it
    /// from forward passes.
    #[test]
    fn the_fitted_model_learns_a_shape_the_table_misses() {
        use dynamo_kv_router::plugins::request_classifier::WorkerWithDpRank;
        let table = m1_table();
        // Attention the table misses: +40% at 32k tokens, +2.5% at 8k, nothing at 1k.
        let engine = |n: u64| {
            let x = n as f64 / 32768.0;
            table.prefill_s(n, 0) * (1.0 + 0.4 * x * x)
        };
        let mut fit = Forecast::new(table.clone(), crate::config::tests::QUEUE_MODEL);
        let sizes = [512u64, 1024, 2048, 4096, 8192, 16384, 32768];
        for i in 0..2000 {
            let n = sizes[i % sizes.len()];
            let pass = ForwardPass {
                worker: WorkerWithDpRank::new(1, 0),
                prefill_requests: 1,
                prefill_tokens: n,
                prefill_prefix_tokens: 0,
                decode_batch: 0,
                mean_context_tokens: 0,
                queued_prefill_tokens: 0,
                step_s: engine(n),
            };
            fit.on_forward_pass(f64::from(i as u32) * 0.1, &pass);
        }
        let err = |f: &Forecast, n: u64| (f.fitted.prefill_s(n, 0) / engine(n) - 1.0).abs();
        let worst = |f: &Forecast| sizes.iter().map(|&n| err(f, n)).fold(0.0, f64::max);
        assert!(worst(&fit) < 0.12, "fitted worst error {}", worst(&fit));
    }

    /// With no recent passes the fit returns to the table's shape (its prior), and a
    /// slope the data would push below zero is held at zero.
    #[test]
    fn the_fit_returns_to_its_prior_and_keeps_slopes_non_negative() {
        use dynamo_kv_router::plugins::request_classifier::WorkerWithDpRank;
        let table = m1_table();
        let mut f = Forecast::new(table.clone(), crate::config::tests::QUEUE_MODEL);
        let prior = f.fitted.decode_s(32, 16384);
        for i in 0..2000 {
            f.on_forward_pass(
                f64::from(i) * 0.1,
                &ForwardPass {
                    worker: WorkerWithDpRank::new(1, 0),
                    prefill_requests: 0,
                    prefill_tokens: 0,
                    prefill_prefix_tokens: 0,
                    decode_batch: 32,
                    mean_context_tokens: 16384,
                    queued_prefill_tokens: 0,
                    step_s: 3.0 * table.decode_s(32, 16384),
                },
            );
        }
        let learned = f.fitted.decode_s(32, 16384);
        assert!(
            (learned / (3.0 * table.decode_s(32, 16384)) - 1.0).abs() < 0.05,
            "learned {learned}"
        );
        // Steps that fall with the batch would fit a negative batch slope: it is held at 0.
        let mut down = Fitted::new(&table);
        for i in 0..400u32 {
            let b = [1u64, 16, 64][i as usize % 3];
            let pass = ForwardPass {
                worker: WorkerWithDpRank::new(1, 0),
                prefill_requests: 0,
                prefill_tokens: 0,
                prefill_prefix_tokens: 0,
                decode_batch: b as u32,
                mean_context_tokens: 1024,
                queued_prefill_tokens: 0,
                step_s: 0.03 - 0.0003 * b as f64,
            };
            down.observe(f64::from(i), &pass, &table);
        }
        for k in down.pool.decode.theta().iter().skip(1) {
            assert!(*k >= 0.0, "slopes non-negative: {k}");
        }
        // Long after the last pass, one pass at another point re-anchors on the prior.
        f.on_forward_pass(
            20_000.0,
            &ForwardPass {
                worker: WorkerWithDpRank::new(1, 0),
                prefill_requests: 0,
                prefill_tokens: 0,
                prefill_prefix_tokens: 0,
                decode_batch: 1,
                mean_context_tokens: 1024,
                queued_prefill_tokens: 0,
                step_s: table.decode_s(1, 1024),
            },
        );
        let back = f.fitted.decode_s(32, 16384);
        assert!(
            (back / prior - 1.0).abs() < 0.2,
            "back {back} prior {prior}"
        );
    }

    /// One decode-only pass on worker `w`.
    fn decode_pass(w: u64, batch: u64, context: u64, step_s: f64) -> ForwardPass {
        ForwardPass {
            worker: dynamo_kv_router::plugins::request_classifier::WorkerWithDpRank::new(w, 0),
            prefill_requests: 0,
            prefill_tokens: 0,
            prefill_prefix_tokens: 0,
            decode_batch: batch as u32,
            mean_context_tokens: context,
            queued_prefill_tokens: 0,
            step_s,
        }
    }

    /// An engine whose step grows as sqrt(batch) (4.4 ms at batch 1,
    /// 10.8 at 60, 16.8 at 200) under a table about 15x too steep at large batch, with one pass in
    /// ten at a small batch. Weighting each pass by the fit's own answer, the fit follows the
    /// curve within 2% from batch 10 to 256 (weighted by the table: +7% at 200).
    #[test]
    fn the_decode_fit_weighs_passes_by_its_own_answer_and_follows_the_curve() {
        let table = StepTable {
            decode_batch: vec![1.0, 256.0],
            decode_context: vec![1024.0, 131072.0],
            decode_s: vec![0.004, 0.004, 0.3, 0.3],
            ..m1_table()
        };
        let engine = |b: u64| 0.0035 + 0.00094 * (b as f64).sqrt();
        let fit = {
            let mut f = Fitted::new(&table);
            let (low, high) = (
                [1u64, 4, 8, 12, 16, 20],
                [150u64, 160, 170, 180, 190, 200, 210, 220],
            );
            for i in 0..3000usize {
                let b = if i % 10 == 0 { low[i % 6] } else { high[i % 8] };
                f.observe(
                    i as f64 * 0.1,
                    &decode_pass(1, b, 100_000, engine(b)),
                    &table,
                );
            }
            f
        };
        for b in [10u64, 60, 150, 200, 256] {
            let ratio = fit.decode_s(b, 100_000) / engine(b);
            assert!((ratio - 1.0).abs() < 0.02, "batch {b}: {ratio}");
        }
    }

    /// A recorded GPU run replayed, with another model's table as prior: its decode passes
    /// to t = 1500 s (joins folded; an equal-weight sample of the audit log), each priced
    /// by the pool fit before it is observed. Live, the fit overstated the step by 1.21-1.24x at
    /// batch 120-200 and 1.32x at 200-260 (this replay with the table's weights); the fit now
    /// stays within 1.04x, and within 1.07x at 200-260.
    #[test]
    fn the_decode_fit_tracks_recorded_live_passes() {
        let table: StepTable =
            serde_yaml::from_str(include_str!("../tests/data/recorded-step-table.yaml")).unwrap();
        let rows: Vec<(f64, u64, u64, u64, f64)> =
            include_str!("../tests/data/recorded-decode-passes.csv")
                .lines()
                .filter(|l| !l.starts_with('#') && !l.is_empty())
                .map(|l| {
                    let v: Vec<&str> = l.split(',').collect();
                    (
                        v[0].parse().unwrap(),
                        v[1].parse::<u64>().unwrap() + 1,
                        v[2].parse().unwrap(),
                        v[3].parse().unwrap(),
                        v[4].parse::<f64>().unwrap() / 1e6,
                    )
                })
                .collect();
        assert!(rows.len() > 6000);
        let median = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        let mut f = Fitted::new(&table);
        let mut by = [Vec::new(), Vec::new(), Vec::new()];
        for &(t, w, b, ctx, step) in &rows {
            let bucket = [(120, 160), (160, 200), (200, 260)]
                .iter()
                .position(|&(lo, hi)| b >= lo && b < hi);
            if let Some(k) = bucket.filter(|_| t >= 600.0) {
                by[k].push(f.decode_s(b, ctx) / step);
            }
            f.observe(t, &decode_pass(w, b, ctx, step), &table);
        }
        let [a, b, c] = by.map(median);
        assert!(
            (a - 1.0).abs() < 0.04 && (b - 1.0).abs() < 0.04 && (c - 1.0).abs() < 0.07,
            "batch 120-160 {a:.3}, 160-200 {b:.3}, 200-260 {c:.3}"
        );
    }

    /// The largest batch within a limit follows the fit, not the table.
    #[test]
    fn max_batch_reads_the_fit() {
        let table = m1_table();
        let mut fit = Forecast::new(table.clone(), crate::config::tests::QUEUE_MODEL);
        // The prior alone is close to the table where the table is linear enough.
        let r = fit.fitted.prefill_s(4096, 0) / table.prefill_s(4096, 0);
        assert!((0.7..1.3).contains(&r), "prior vs table {r}");
        // The engine decodes at twice the table's step: the fitted cap is the smaller one.
        for i in 0..600u32 {
            let b = [1u64, 8, 32, 64, 128][i as usize % 5];
            fit.on_forward_pass(
                f64::from(i) * 0.1,
                &ForwardPass {
                    worker: dynamo_kv_router::plugins::request_classifier::WorkerWithDpRank::new(
                        1, 0,
                    ),
                    prefill_requests: 0,
                    prefill_tokens: 0,
                    prefill_prefix_tokens: 0,
                    decode_batch: b as u32,
                    mean_context_tokens: 16384,
                    queued_prefill_tokens: 0,
                    step_s: 2.0 * table.decode_s(b, 16384),
                },
            );
        }
        let b = fit.fitted.max_batch(16384, 0.036, 4096);
        assert!(fit.fitted.decode_s(b, 16384) <= 0.036);
        assert!(fit.fitted.decode_s(b + 1, 16384) > 0.036);
        assert!(
            table.decode_s(b, 16384) < 0.030,
            "the fitted cap {b} is under the table's"
        );
    }

    /// The unit policy's step table (prefill grid and a coarse decode grid).
    fn m1_table() -> StepTable {
        StepTable {
            prefill_tokens: vec![
                0.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0, 8192.0, 16384.0, 32768.0,
            ],
            prefill_s: vec![
                0.028151, 0.031279, 0.038151, 0.044097, 0.053791, 0.07592, 0.100301, 0.162999,
                0.346389, 0.612054, 1.19294,
            ],
            prefix_weight: 0.0124,
            decode_batch: vec![1.0, 32.0, 256.0],
            decode_context: vec![1024.0, 65536.0],
            decode_s: vec![0.0102, 0.0106, 0.0125, 0.03, 0.03, 0.17],
        }
    }
}
