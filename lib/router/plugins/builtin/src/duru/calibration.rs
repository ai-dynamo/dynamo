// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Standalone execution cost calibration and interpolation for Duru.
//!
//! Mirrors Duru's prefill/decode calibration JSON tables (bilinear interpolation with explicit
//! `P_discontinuities` execution-regime boundaries) and provides a linear fallback when no
//! calibration file is configured.

use std::path::Path;

use serde::Deserialize;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum CalibrationError {
    #[error("failed to read calibration file '{path}': {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse calibration JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid calibration table: {0}")]
    Invalid(&'static str),
}

#[derive(Debug, Clone, Deserialize)]
pub struct CalibrationTables {
    pub prefill: PrefillTable,
    pub decode: DecodeTable,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PrefillTable {
    #[serde(rename = "P")]
    pub p: Vec<usize>,
    #[serde(rename = "D")]
    pub d: Vec<usize>,
    #[serde(rename = "P_discontinuities", default)]
    pub p_discontinuities: Vec<usize>,
    pub wall_ms: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DecodeTable {
    pub grid: Vec<DecodePoint>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DecodePoint {
    #[serde(rename = "K")]
    pub k: usize,
    pub wall_ms: f64,
}

#[derive(Debug, Clone)]
pub enum CostModel {
    Calibrated(CalibrationTables),
    LinearFallback {
        prefill_ms_per_token: f64,
        decode_ms_per_step: f64,
    },
}

impl CalibrationTables {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, CalibrationError> {
        let path_ref = path.as_ref();
        let text = std::fs::read_to_string(path_ref).map_err(|source| CalibrationError::Io {
            path: path_ref.display().to_string(),
            source,
        })?;
        Self::from_json_str(&text)
    }

    pub fn from_json_str(text: &str) -> Result<Self, CalibrationError> {
        let tables: Self = serde_json::from_str(text)?;
        tables.validate()?;
        Ok(tables)
    }

    pub fn validate(&self) -> Result<(), CalibrationError> {
        validate_axis(&self.prefill.p)?;
        validate_axis(&self.prefill.d)?;
        let k_axis: Vec<usize> = self.decode.grid.iter().map(|pt| pt.k).collect();
        validate_axis(&k_axis)?;

        if self.prefill.wall_ms.len() != self.prefill.p.len()
            || self
                .prefill
                .wall_ms
                .iter()
                .any(|row| row.len() != self.prefill.d.len())
        {
            return Err(CalibrationError::Invalid(
                "prefill table dimensions do not match its axes",
            ));
        }

        for value in self
            .prefill
            .wall_ms
            .iter()
            .flatten()
            .copied()
            .chain(self.decode.grid.iter().map(|pt| pt.wall_ms))
        {
            if !value.is_finite() || value <= 0.0 {
                return Err(CalibrationError::Invalid(
                    "calibration measurements must be finite and positive",
                ));
            }
        }

        let ps = &self.prefill.p;
        let boundaries = &self.prefill.p_discontinuities;
        if !boundaries.is_empty() {
            if boundaries.windows(2).any(|w| w[0] >= w[1])
                || boundaries
                    .iter()
                    .any(|&b| b < ps[0] || b >= *ps.last().unwrap())
            {
                return Err(CalibrationError::Invalid(
                    "invalid prefill execution boundaries",
                ));
            }
            for test_p in std::iter::once(ps[0]).chain(boundaries.iter().map(|&b| b + 1)) {
                self.predict_prefill_ms(test_p, self.prefill.d[0], false)?;
            }
        }

        Ok(())
    }

    fn predict_prefill_ms(
        &self,
        p: usize,
        d: usize,
        extrapolate: bool,
    ) -> Result<f64, CalibrationError> {
        let ps = &self.prefill.p;
        let (mut i, mut j, mut u) = bracket(ps, p, extrapolate)?;
        let boundaries = &self.prefill.p_discontinuities;
        if !boundaries.is_empty() {
            let region = boundaries.partition_point(|&b| b < p);
            let first = if region == 0 {
                0
            } else {
                ps.partition_point(|&x| x <= boundaries[region - 1])
            };
            let last = if region == boundaries.len() {
                ps.len()
            } else {
                ps.partition_point(|&x| x <= boundaries[region])
            };
            if first == last {
                return Err(CalibrationError::Invalid(
                    "no training points in prefill execution regime",
                ));
            }
            let x = if extrapolate && (p < ps[0] || p > *ps.last().unwrap()) {
                p
            } else {
                p.clamp(ps[first], ps[last - 1])
            };
            let (a, b, weight) = bracket(&ps[first..last], x, extrapolate)?;
            i = first + a;
            j = first + b;
            u = weight;
        }
        let (d_lo, d_hi, v) = bracket(&self.prefill.d, d, extrapolate)?;
        let z = &self.prefill.wall_ms;
        Ok((1.0 - u) * ((1.0 - v) * z[i][d_lo] + v * z[i][d_hi])
            + u * ((1.0 - v) * z[j][d_lo] + v * z[j][d_hi]))
    }

    pub fn prefill_cost_ms(&self, p: usize, d: usize) -> f64 {
        let value = self.predict_prefill_ms(p, d, true).unwrap_or(f64::NAN);
        let outside = p < self.prefill.p[0]
            || p > *self.prefill.p.last().unwrap()
            || d < self.prefill.d[0]
            || d > *self.prefill.d.last().unwrap();
        if outside && (!value.is_finite() || value <= 0.0) {
            let anchor_p = p.clamp(self.prefill.p[0], *self.prefill.p.last().unwrap());
            let anchor_d = d.clamp(self.prefill.d[0], *self.prefill.d.last().unwrap());
            self.predict_prefill_ms(anchor_p, anchor_d, false)
                .unwrap_or(self.prefill.wall_ms[0][0])
        } else {
            value
        }
    }

    pub fn decode_cost_ms(&self, k: usize) -> f64 {
        let grid = &self.decode.grid;
        let (lo, hi, weight) = bracket_by(grid, k, true, |pt| pt.k).unwrap_or((0, 0, 0.0));
        let value = (1.0 - weight) * grid[lo].wall_ms + weight * grid[hi].wall_ms;
        let outside = k < grid[0].k || k > grid.last().unwrap().k;
        if outside && (!value.is_finite() || value <= 0.0) {
            if k < grid[0].k {
                grid[0].wall_ms * (k as f64 / grid[0].k as f64)
            } else {
                grid.last().unwrap().wall_ms
            }
        } else {
            value
        }
    }
}

impl CostModel {
    pub fn prefill_step_secs(&self, p: usize, d: usize) -> f64 {
        let ms = match self {
            Self::Calibrated(tables) => tables.prefill_cost_ms(p, d),
            Self::LinearFallback {
                prefill_ms_per_token,
                ..
            } => p.max(1) as f64 * *prefill_ms_per_token,
        };
        (ms / 1_000.0).max(f64::EPSILON)
    }

    pub fn decode_step_secs(&self, k: usize) -> f64 {
        let ms = match self {
            Self::Calibrated(tables) => tables.decode_cost_ms(k),
            Self::LinearFallback {
                decode_ms_per_step, ..
            } => *decode_ms_per_step,
        };
        (ms / 1_000.0).max(f64::EPSILON)
    }

    /// Five-step standalone cost lookahead for zero-work roots, matching Duru's `next_five`.
    pub fn next_five_secs(
        &self,
        prompt_tokens: usize,
        known_cached_tokens: usize,
        prefill_budget: usize,
    ) -> Option<f64> {
        if prompt_tokens == 0 || prefill_budget == 0 {
            return None;
        }
        let mut d = known_cached_tokens.min(prompt_tokens.saturating_sub(1));
        let mut total = 0.0;
        for _ in 0..5 {
            if d < prompt_tokens {
                let p = prefill_budget.min(prompt_tokens - d);
                total += self.prefill_step_secs(p, d);
                d += p;
            } else {
                d += 1;
                total += self.decode_step_secs(d);
            }
        }
        (total.is_finite() && total > 0.0).then_some(total)
    }

    /// Estimate total standalone work (in seconds) for a completed request from its prompt
    /// length, cached prefix, and final context length.
    pub fn estimate_request_work_secs(
        &self,
        prompt_tokens: usize,
        known_cached_tokens: usize,
        final_context_tokens: usize,
        prefill_budget: usize,
    ) -> f64 {
        let output_tokens = final_context_tokens.saturating_sub(prompt_tokens);
        if output_tokens == 0 {
            return 0.0;
        }
        let budget = prefill_budget.max(1);
        let mut total = 0.0;
        let mut d = known_cached_tokens.min(prompt_tokens);
        while d < prompt_tokens {
            let p = budget.min(prompt_tokens - d);
            total += self.prefill_step_secs(p, d);
            d += p;
        }
        // Prefill produces the first output token.
        for step in 1..output_tokens {
            total += self.decode_step_secs(prompt_tokens + step);
        }
        total
    }
}

fn validate_axis(axis: &[usize]) -> Result<(), CalibrationError> {
    if axis.len() < 2 || axis.windows(2).any(|w| w[0] >= w[1]) {
        return Err(CalibrationError::Invalid(
            "calibration axes must have at least 2 strictly increasing points",
        ));
    }
    Ok(())
}

fn bracket(
    axis: &[usize],
    x: usize,
    extrapolate: bool,
) -> Result<(usize, usize, f64), CalibrationError> {
    bracket_by(axis, x, extrapolate, |v| *v)
}

fn bracket_by<T>(
    axis: &[T],
    x: usize,
    extrapolate: bool,
    key: impl Fn(&T) -> usize,
) -> Result<(usize, usize, f64), CalibrationError> {
    if axis.is_empty() || (!extrapolate && (x < key(&axis[0]) || x > key(axis.last().unwrap()))) {
        return Err(CalibrationError::Invalid("value outside calibrated range"));
    }
    if axis.len() == 1 {
        return Ok((0, 0, 0.0));
    }
    let idx = axis.partition_point(|v| key(v) <= x);
    let high = idx.clamp(1, axis.len() - 1);
    let low = high - 1;
    let weight =
        (x as f64 - key(&axis[low]) as f64) / (key(&axis[high]) as f64 - key(&axis[low]) as f64);
    Ok((low, high, weight))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_JSON: &str = r#"{
        "prefill": {
            "P": [64, 256, 512],
            "D": [0, 512, 1024],
            "P_discontinuities": [256],
            "wall_ms": [
                [10.0, 12.0, 14.0],
                [30.0, 34.0, 38.0],
                [80.0, 88.0, 96.0]
            ]
        },
        "decode": {
            "grid": [
                {"K": 128, "wall_ms": 10.0},
                {"K": 512, "wall_ms": 14.0},
                {"K": 1024, "wall_ms": 20.0}
            ]
        }
    }"#;

    #[test]
    fn rejects_empty_regime_after_first_sample() {
        let mut tables: CalibrationTables = serde_json::from_str(SAMPLE_JSON).unwrap();
        tables.prefill.p_discontinuities = vec![64, 65];
        assert!(tables.validate().is_err());
    }

    #[test]
    fn interpolates_and_respects_prefill_discontinuity() {
        let tables = CalibrationTables::from_json_str(SAMPLE_JSON).unwrap();
        // Inside regime 0 (P <= 256): midpoint of P=64..256 at D=0 is (10 + 30)/2 = 20 ms
        let mid = tables.prefill_cost_ms(160, 0);
        assert!((mid - 20.0).abs() < 1e-6);

        // Regime 1 (P > 256) only has P=512; P=300 must not blend across 256 discontinuity.
        let across = tables.prefill_cost_ms(300, 0);
        assert!((across - 80.0).abs() < 1e-6);

        // Decode midpoint K=320 between 128 (10ms) and 512 (14ms) -> 12ms.
        let decode_mid = tables.decode_cost_ms(320);
        assert!((decode_mid - 12.0).abs() < 1e-6);
    }

    #[test]
    fn first_output_token_is_charged_as_prefill_only() {
        let model = CostModel::LinearFallback {
            prefill_ms_per_token: 0.05,
            decode_ms_per_step: 15.0,
        };
        for (output_tokens, expected_ms) in [(0, 0.0), (1, 3.2), (2, 18.2)] {
            let secs = model.estimate_request_work_secs(64, 0, 64 + output_tokens, 512);
            assert!(
                (secs * 1000.0 - expected_ms).abs() < 1e-9,
                "{output_tokens} output tokens: {secs}s"
            );
        }
    }

    #[test]
    fn next_five_combines_prefill_and_decode_steps() {
        let model = CostModel::Calibrated(CalibrationTables::from_json_str(SAMPLE_JSON).unwrap());
        let est = model.next_five_secs(1024, 0, 512).unwrap();
        // 2 prefill chunks (512 @ d=0 -> 80ms, 512 @ d=512 -> 88ms) + 3 decode steps (~20ms each)
        assert!(est > 0.22 && est < 0.25, "unexpected next_five: {est}");
    }
}
