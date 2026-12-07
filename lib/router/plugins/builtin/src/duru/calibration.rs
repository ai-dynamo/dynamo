// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Standalone iteration costs from measured calibration grids.

pub mod measure;
pub mod plan;

use super::{DuruError, Result, events::Phase};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Prefill {
    #[serde(rename = "P")]
    pub p: Vec<f64>,
    #[serde(rename = "D")]
    pub d: Vec<f64>,
    #[serde(rename = "P_discontinuities", default)]
    pub discontinuities: Vec<usize>,
    pub wall_ms: Vec<Vec<f64>>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DecodePoint {
    #[serde(rename = "K")]
    pub k: f64,
    pub wall_ms: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Decode {
    pub grid: Vec<DecodePoint>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Calibration {
    pub schema_version: u32,
    pub timing_metric: String,
    #[serde(rename = "contract")]
    pub runtime_contract: serde_json::Value,
    pub max_prefill: usize,
    pub prefill: Prefill,
    pub decode: Decode,
}
fn axis_valid(axis: &[f64]) -> bool {
    axis.len() >= 2
        && axis.iter().all(|v| v.is_finite() && *v >= 0.0)
        && axis.windows(2).all(|p| p[0] < p[1])
}
fn bracket(axis: &[f64], x: f64) -> (usize, usize, f64) {
    if axis.len() == 1 {
        return (0, 0, 0.0);
    }
    let hi = axis.partition_point(|v| *v <= x).clamp(1, axis.len() - 1);
    (hi - 1, hi, (x - axis[hi - 1]) / (axis[hi] - axis[hi - 1]))
}
impl Calibration {
    pub fn validate(&self, expected: &serde_json::Value) -> Result<()> {
        if self.schema_version != 1
            || self.timing_metric != "engine_service_time_v1"
            || &self.runtime_contract != expected
        {
            return Err(DuruError(
                "calibration schema, timing metric or runtime contract mismatch".into(),
            ));
        }
        let p = &self.prefill;
        let k: Vec<_> = self.decode.grid.iter().map(|v| v.k).collect();
        if self.max_prefill == 0
            || !axis_valid(&p.p)
            || !axis_valid(&p.d)
            || !axis_valid(&k)
            || p.p[0] <= 0.0
            || k[0] <= 0.0
            || p.wall_ms.len() != p.p.len()
            || p.wall_ms
                .iter()
                .any(|r| r.len() != p.d.len() || r.iter().any(|v| !v.is_finite() || *v <= 0.0))
            || self
                .decode
                .grid
                .iter()
                .any(|v| !v.wall_ms.is_finite() || v.wall_ms <= 0.0)
            || p.discontinuities.windows(2).any(|v| v[0] >= v[1])
            || p.discontinuities
                .iter()
                .any(|v| (*v as f64) < p.p[0] || (*v as f64) >= *p.p.last().unwrap())
        {
            return Err(DuruError("invalid calibration grid".into()));
        }
        for region in 0..=p.discontinuities.len() {
            let (first, last) = p.region(region);
            if first == last {
                return Err(DuruError("empty calibration execution regime".into()));
            }
        }
        Ok(())
    }
    /// Returns seconds. Invalid extrapolation uses the calibrated boundary.
    pub fn cost(&self, phase: Phase, p: usize, d: usize, k: usize) -> Option<f64> {
        let value = match phase {
            Phase::Prefill => {
                let t = &self.prefill;
                let value = t.interpolate(p as f64, d as f64);
                let outside = (p as f64) < t.p[0]
                    || (p as f64) > *t.p.last()?
                    || (d as f64) < t.d[0]
                    || (d as f64) > *t.d.last()?;
                if outside && (!value.is_finite() || value <= 0.0) {
                    t.interpolate(
                        (p as f64).clamp(t.p[0], *t.p.last()?),
                        (d as f64).clamp(t.d[0], *t.d.last()?),
                    )
                } else {
                    value
                }
            }
            Phase::Decode => {
                let grid = &self.decode.grid;
                let hi = grid
                    .partition_point(|v| v.k <= k as f64)
                    .clamp(1, grid.len() - 1);
                let (a, b) = (&grid[hi - 1], &grid[hi]);
                let u = (k as f64 - a.k) / (b.k - a.k);
                let value = (1.0 - u) * a.wall_ms + u * b.wall_ms;
                if !value.is_finite() || value <= 0.0 {
                    if (k as f64) < grid[0].k {
                        grid[0].wall_ms * k as f64 / grid[0].k
                    } else {
                        grid.last()?.wall_ms
                    }
                } else {
                    value
                }
            }
        };
        (value.is_finite() && value > 0.0).then_some(value / 1000.0)
    }
    /// One iteration of a solo execution, with a fixed chunk budget and a
    /// context frontier that includes only the agent's reusable history.
    pub(super) fn solo_iteration(
        &self,
        prompt: usize,
        context: usize,
    ) -> Option<(Phase, usize, usize, usize)> {
        let (phase, tokens) = if context < prompt {
            (Phase::Prefill, self.max_prefill.min(prompt - context))
        } else {
            (Phase::Decode, 1)
        };
        Some((phase, tokens, context, context.checked_add(tokens)?))
    }
    pub fn next_five(&self, prompt: usize) -> Option<f64> {
        self.next_five_from(prompt, 0)
    }
    pub(super) fn next_five_from(&self, prompt: usize, cached: usize) -> Option<f64> {
        let mut context = cached.min(prompt.checked_sub(1)?);
        let mut sum = 0.0;
        for _ in 0..5 {
            let (phase, p, d, k) = self.solo_iteration(prompt, context)?;
            sum += self.cost(phase, p, d, k)?;
            context = k;
        }
        Some(sum)
    }
}
impl Prefill {
    fn region(&self, region: usize) -> (usize, usize) {
        let first = if region == 0 {
            0
        } else {
            self.p
                .partition_point(|v| *v <= self.discontinuities[region - 1] as f64)
        };
        let last = if region == self.discontinuities.len() {
            self.p.len()
        } else {
            self.p
                .partition_point(|v| *v <= self.discontinuities[region] as f64)
        };
        (first, last)
    }
    fn interpolate(&self, p: f64, d: f64) -> f64 {
        let region = self.discontinuities.partition_point(|v| (*v as f64) < p);
        let (first, last) = self.region(region);
        let x = if p < self.p[0] || p > *self.p.last().unwrap() {
            p
        } else {
            p.clamp(self.p[first], self.p[last - 1])
        };
        let (i, j, u) = bracket(&self.p[first..last], x);
        let (lo, hi, v) = bracket(&self.d, d);
        let z = &self.wall_ms;
        (1.0 - u) * ((1.0 - v) * z[first + i][lo] + v * z[first + i][hi])
            + u * ((1.0 - v) * z[first + j][lo] + v * z[first + j][hi])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prediction_matches_python_grid_and_contract() {
        let table: Calibration =
            serde_json::from_str(include_str!("../../tests/fixtures/duru-calibration.json"))
                .unwrap();
        table
            .validate(&serde_json::json!({"model":"test"}))
            .unwrap();
        assert!(
            table
                .validate(&serde_json::json!({"model":"other"}))
                .is_err()
        );
        assert!((table.cost(Phase::Prefill, 8, 4, 12).unwrap() - 0.0035).abs() < 1e-12);
        assert!((table.cost(Phase::Decode, 1, 5, 6).unwrap() - 0.002).abs() < 1e-12);
        assert!((table.next_five(8).unwrap() - 0.0146).abs() < 1e-12);
    }
}
