// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! In-process Duru `LiveU` fairness accounting and candidate priority ordering.

use std::cmp::Ordering;
use std::collections::HashMap;

use tokio::time::Instant;

use super::calibration::CostModel;

/// Tracks per-root accumulated fair-share entitlement `E` and standalone work `W`,
/// producing normalized slowdown `U = E / W` (higher means more underserved).
#[derive(Debug)]
pub struct LiveU {
    capacity: f64,
    last: Option<Instant>,
    agent_root: HashMap<String, String>,
    root_active: HashMap<String, usize>,
    entitlement: HashMap<String, f64>,
    work: HashMap<String, f64>,
}

impl LiveU {
    pub fn new(capacity: f64) -> Self {
        Self {
            capacity: capacity.max(1.0),
            last: None,
            agent_root: HashMap::new(),
            root_active: HashMap::new(),
            entitlement: HashMap::new(),
            work: HashMap::new(),
        }
    }

    /// Advance entitlement accumulation to `now` (monotonic clamp).
    pub fn advance(&mut self, now: Instant) {
        if let Some(last) = self.last {
            let dt = now.saturating_duration_since(last).as_secs_f64();
            if dt > 0.0 {
                let active_roots = self
                    .root_active
                    .values()
                    .filter(|&&count| count > 0)
                    .count();
                if active_roots > 0 {
                    let share = self.capacity / active_roots as f64;
                    for (root, &count) in &self.root_active {
                        if count > 0 {
                            let delta = dt * (count as f64).min(share);
                            *self.entitlement.entry(root.clone()).or_insert(0.0) += delta;
                        }
                    }
                }
            }
        }
        self.last = Some(self.last.map_or(now, |last| last.max(now)));
    }

    pub fn set_capacity(&mut self, capacity: f64, now: Instant) {
        self.advance(now);
        if capacity.is_finite() && capacity > 0.0 {
            self.capacity = capacity;
        }
    }

    pub fn ensure_agent(&mut self, root: &str, agent: &str, now: Instant) {
        self.advance(now);
        if self.agent_root.contains_key(agent) {
            return;
        }
        self.agent_root.insert(agent.to_owned(), root.to_owned());
        *self.root_active.entry(root.to_owned()).or_insert(0) += 1;
        self.entitlement.entry(root.to_owned()).or_insert(0.0);
        self.work.entry(root.to_owned()).or_insert(0.0);
    }

    pub fn end_agent(&mut self, agent: &str, now: Instant) {
        self.advance(now);
        let Some(root) = self.agent_root.remove(agent) else {
            return;
        };
        if let Some(count) = self.root_active.get_mut(&root) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                self.root_active.remove(&root);
            }
        }
    }

    pub fn record_work(&mut self, root: &str, work_secs: f64, now: Instant) {
        self.advance(now);
        if work_secs.is_finite() && work_secs > 0.0 {
            *self.work.entry(root.to_owned()).or_insert(0.0) += work_secs;
        }
    }

    pub fn measured(&self, root: &str) -> Option<f64> {
        let w = self.work.get(root).copied().unwrap_or(0.0);
        if !w.is_finite() || w <= 0.0 {
            return None;
        }
        let e = self.entitlement.get(root).copied().unwrap_or(0.0);
        let u = e / w;
        u.is_finite().then_some(u)
    }

    /// Effective score for ranking: measured `E / W` when `W > 0`, else five-step lookahead
    /// `E / next_five` for zero-work roots.
    pub fn effective_score(
        &self,
        root: &str,
        prompt_tokens: usize,
        known_cached_tokens: usize,
        model: &CostModel,
        prefill_budget: usize,
    ) -> Option<f64> {
        if let Some(u) = self.measured(root) {
            return Some(u);
        }
        let e = self.entitlement.get(root).copied()?;
        let lookahead = model.next_five_secs(prompt_tokens, known_cached_tokens, prefill_budget)?;
        let u = e / lookahead;
        u.is_finite().then_some(u)
    }

    /// Earliest instant at which `root`'s effective score will reach `alpha` if active counts
    /// and capacity stay unchanged, or `None` if `root` is not accruing entitlement or already
    /// meets `alpha`.
    pub fn next_alpha_crossing(
        &self,
        root: &str,
        lookahead_secs: Option<f64>,
        alpha: f64,
        now: Instant,
    ) -> Option<Instant> {
        if !alpha.is_finite() || alpha <= 0.0 {
            return None;
        }
        let count = self.root_active.get(root).copied().unwrap_or(0);
        if count == 0 {
            return None;
        }
        let active_roots = self.root_active.values().filter(|&&c| c > 0).count();
        if active_roots == 0 {
            return None;
        }
        let rate = (count as f64).min(self.capacity / active_roots as f64);
        if !rate.is_finite() || rate <= 0.0 {
            return None;
        }
        let denom = self
            .work
            .get(root)
            .copied()
            .filter(|w| w.is_finite() && *w > 0.0)
            .or(lookahead_secs)?;
        let e = self.entitlement.get(root).copied().unwrap_or(0.0);
        let needed_e = alpha * denom;
        if e >= needed_e {
            return None;
        }
        let dt_secs = (needed_e - e) / rate;
        if !dt_secs.is_finite() || dt_secs <= 0.0 {
            return None;
        }
        now.checked_add(std::time::Duration::from_secs_f64(dt_secs.min(86_400.0)))
    }
}

/// Pure Duru ordering and alpha-exception helpers.
pub struct DuruPolicy;

impl DuruPolicy {
    /// Higher finite effective `U` sorts first; unscored (`None`) candidates sort after scored
    /// ones; ties break by earliest arrival, then request id.
    pub fn cmp_candidates(
        a_score: Option<f64>,
        a_arrival: Instant,
        a_id: &str,
        b_score: Option<f64>,
        b_arrival: Instant,
        b_id: &str,
    ) -> Ordering {
        let a_valid = a_score.filter(|v| v.is_finite());
        let b_valid = b_score.filter(|v| v.is_finite());
        match (a_valid, b_valid) {
            (Some(sa), Some(sb)) => sb
                .total_cmp(&sa)
                .then_with(|| a_arrival.cmp(&b_arrival))
                .then_with(|| a_id.cmp(b_id)),
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (None, None) => a_arrival.cmp(&b_arrival).then_with(|| a_id.cmp(b_id)),
        }
    }

    /// True when `alpha` is configured and the candidate's score meets or exceeds `alpha`.
    pub fn may_force_admit(alpha: Option<f64>, score: Option<f64>) -> bool {
        alpha.is_some_and(|threshold| score.is_some_and(|u| u.is_finite() && u >= threshold))
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[test]
    fn underserved_root_gets_higher_u_and_ranks_first() {
        let t0 = Instant::now();
        let mut live = LiveU::new(1.0);
        live.ensure_agent("heavy", "s-heavy", t0);
        live.ensure_agent("light", "s-light", t0);

        let t1 = t0 + Duration::from_secs(10);
        live.record_work("heavy", 8.0, t1);
        live.record_work("light", 1.0, t1);

        let u_heavy = live.measured("heavy").unwrap();
        let u_light = live.measured("light").unwrap();
        assert!((u_heavy - 5.0 / 8.0).abs() < 1e-6);
        assert!((u_light - 5.0).abs() < 1e-6);
        assert_eq!(
            DuruPolicy::cmp_candidates(Some(u_light), t1, "r2", Some(u_heavy), t0, "r1"),
            Ordering::Less
        );
        assert!(DuruPolicy::may_force_admit(Some(2.0), Some(u_light)));
        assert!(!DuruPolicy::may_force_admit(Some(2.0), Some(u_heavy)));
    }

    #[test]
    fn zero_work_root_uses_next_five_lookahead() {
        let t0 = Instant::now();
        let mut live = LiveU::new(1.0);
        live.ensure_agent("fresh", "s-fresh", t0);
        live.advance(t0 + Duration::from_secs(2));

        let model = CostModel::LinearFallback {
            prefill_ms_per_token: 0.1,
            decode_ms_per_step: 10.0,
        };
        assert!(live.measured("fresh").is_none());
        let score = live.effective_score("fresh", 512, 0, &model, 512).unwrap();
        assert!(score > 0.0);
    }
}
