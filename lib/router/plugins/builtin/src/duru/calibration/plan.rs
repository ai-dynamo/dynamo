// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sparse calibration grids, with probes on both sides of prefill graph boundaries.
use super::super::{DuruError, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub const METRIC: &str = "engine_service_time_v1";
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "phase", rename_all = "snake_case")]
pub enum Case {
    Prefill {
        #[serde(rename = "P")]
        p: usize,
        #[serde(rename = "D")]
        d: usize,
        split: String,
    },
    Decode {
        #[serde(rename = "K")]
        k: usize,
        split: String,
    },
}
impl Case {
    pub fn key(&self) -> (u8, usize, usize) {
        match self {
            Self::Prefill { p, d, .. } => (0, *p, *d),
            Self::Decode { k, .. } => (1, *k, 0),
        }
    }
}
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Plan {
    pub schema_version: u32,
    pub timing_metric: String,
    #[serde(rename = "P")]
    pub p: Vec<usize>,
    #[serde(rename = "D")]
    pub d: Vec<usize>,
    #[serde(rename = "K")]
    pub k: Vec<usize>,
    #[serde(rename = "P_discontinuities")]
    pub discontinuities: Vec<usize>,
    pub cases: Vec<Case>,
    pub cap: usize,
    pub alignment: usize,
    pub max_prefill: usize,
    pub repeats: usize,
    pub warmups: usize,
    pub decode_tokens: usize,
    pub decode_warmup_tokens: usize,
    pub capture_sizes: Vec<usize>,
    pub prefill_graphs: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measurement_only: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub point_selection: Option<String>,
}
#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Options {
    pub cap: usize,
    pub alignment: usize,
    pub max_prefill: usize,
    pub capture_sizes: Vec<usize>,
    pub prefill_graphs: bool,
    pub prefix_points: usize,
    pub decode_points: usize,
    pub repeats: usize,
    pub warmups: usize,
    pub decode_tokens: usize,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            cap: 0,
            alignment: 0,
            max_prefill: 8192,
            capture_sizes: vec![],
            prefill_graphs: false,
            prefix_points: 8,
            decode_points: 12,
            repeats: 10,
            warmups: 3,
            decode_tokens: 80,
        }
    }
}
fn geometric(max: usize, count: usize) -> BTreeSet<usize> {
    (0..count)
        .map(|i| {
            ((max as f64).ln() * i as f64 / (count - 1) as f64)
                .exp()
                .round_ties_even() as usize
        })
        .chain([1, max])
        .collect()
}
impl Options {
    pub fn design(mut self) -> Result<Plan> {
        if self.alignment == 0
            || self.max_prefill < 2
            || self.repeats == 0
            || self.warmups == 0
            || self.decode_tokens < 12
            || self.prefix_points < 2
            || self.decode_points < 2
            || self
                .max_prefill
                .checked_add(self.alignment)
                .is_none_or(|v| self.cap <= v)
            || self
                .decode_tokens
                .checked_add(1)
                .is_none_or(|v| self.cap <= v)
        {
            return Err(DuruError(
                "invalid calibration dimensions or repetition counts".into(),
            ));
        }
        self.capture_sizes.sort_unstable();
        self.capture_sizes.dedup();
        if self.capture_sizes.contains(&0) || (self.prefill_graphs && self.capture_sizes.is_empty())
        {
            return Err(DuruError(
                "provide positive resolved prefill capture sizes".into(),
            ));
        }
        let discontinuities: Vec<_> = if self.prefill_graphs {
            self.capture_sizes
                .iter()
                .copied()
                .filter(|c| *c < self.max_prefill)
                .collect()
        } else {
            vec![]
        };
        let mut p = geometric(self.max_prefill, 12);
        for c in &discontinuities {
            for n in [c - 1, *c, c + 1] {
                if n >= 1 && n <= self.max_prefill {
                    p.insert(n);
                }
            }
        }
        let max_d = (self.cap - self.max_prefill - 1) / self.alignment * self.alignment;
        let d: Vec<_> = geometric(max_d, self.prefix_points)
            .into_iter()
            .map(|n| n / self.alignment * self.alignment)
            .chain([0, self.alignment, max_d])
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let p: Vec<_> = p.into_iter().collect();
        let k: Vec<_> = geometric(self.cap - self.decode_tokens, self.decode_points)
            .into_iter()
            .collect();
        let mut cases = Vec::new();
        for d in &d {
            for p in &p {
                cases.push(Case::Prefill {
                    p: *p,
                    d: *d,
                    split: "train".into(),
                });
            }
        }
        for k in &k {
            cases.push(Case::Decode {
                k: *k,
                split: "train".into(),
            });
        }
        Ok(Plan {
            schema_version: 1,
            timing_metric: METRIC.into(),
            p,
            d,
            k,
            discontinuities,
            cases,
            cap: self.cap,
            alignment: self.alignment,
            max_prefill: self.max_prefill,
            repeats: self.repeats,
            warmups: self.warmups,
            decode_tokens: self.decode_tokens,
            decode_warmup_tokens: 8,
            capture_sizes: self.capture_sizes,
            prefill_graphs: self.prefill_graphs,
            measurement_only: None,
            point_selection: None,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn boundaries_and_alignment() {
        let p = Options {
            cap: 1024,
            alignment: 16,
            max_prefill: 128,
            prefill_graphs: true,
            capture_sizes: vec![1, 32, 64, 128],
            ..Default::default()
        }
        .design()
        .unwrap();
        assert_eq!(p.discontinuities, vec![1, 32, 64]);
        for n in [31, 32, 33, 63, 64, 65] {
            assert!(p.p.contains(&n));
        }
        assert!(p.d.iter().all(|d| d % 16 == 0));
        assert_eq!(p.cases.len(), p.p.len() * p.d.len() + p.k.len());
    }
}
