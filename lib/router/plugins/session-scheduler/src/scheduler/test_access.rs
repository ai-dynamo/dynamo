// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What the tests read or set in the scheduler that a router never does.

use std::time::Duration;

use tokio::time::Instant;

use super::State;
use crate::admission::{PrefillMeter, SeatInputs};
use crate::fairness;
use crate::rotation::{self as rot, TierRotation};
use crate::turnover::TurnoverMeter;

impl State {
    pub fn seat_inputs_for_test(&self, now: Instant) -> SeatInputs<'_> {
        self.seat_inputs(now)
    }

    /// When the turn of `request` was first offered.
    pub fn first_offer_for_test(&self, request: &str) -> Instant {
        self.turns[request].first_offer
    }

    pub fn set_protect_cap_for_test(&mut self, tier: &str, cap: f64) {
        self.protect_caps.insert(tier.to_owned(), cap);
    }

    pub fn set_protect_scale_for_test(&mut self, tier: &str, scale: f64) {
        self.protect.entry(tier.to_owned()).or_default().scale = scale;
    }

    /// Move the start back past the steering windows' warm-up.
    pub fn warm_for_test(&mut self) {
        self.epoch -= Duration::from_secs(700);
    }

    /// The TOTAL budget the idle-seat headroom and the parked stats read now, tokens.
    pub fn caps_total_for_test(&self) -> u64 {
        self.caps_total()
    }

    pub fn meter_for_test(&self) -> &PrefillMeter {
        &self.meter
    }

    /// Forget every tier's seat turnover: no tier is backlogged (tests).
    pub fn rotation_meters_clear_for_test(&mut self) {
        self.rotation_meters.clear();
    }

    pub fn rotation_for_test(&self, tier: &str) -> Option<&TierRotation> {
        self.rotation.get(tier)
    }

    /// Set `tier`'s seat turnover to `given_up` seats over a full [`rot::TURNOVER_TAU_S`] of backlog,
    /// read now (tests).
    pub fn set_rotation_rate_for_test(&mut self, tier: &str, given_up: f64, now: Instant) {
        let m = TurnoverMeter::steady(self.secs(now), rot::TURNOVER_TAU_S, given_up, false);
        self.rotation_meters.insert(tier.to_owned(), m);
    }

    /// Mark `tier` late on its seated turns until the next `refresh_at_risk`.
    pub fn set_seated_at_risk_for_test(&mut self, tier: &str) {
        let pair = (self.config.shed_rank(tier), self.tier_class(tier));
        self.seated_at_risk.push(pair);
    }

    /// Put `n` judged turns of `tier` (`met` on time), back after a long think, in its window.
    pub fn returning_turns_for_test(&mut self, tier: &str, now: Instant, n: usize, met: usize) {
        let at = self.secs(now);
        let w = self.returning_turns.entry(tier.to_owned()).or_default();
        w.extend((0..n).map(|i| (at, i < met)));
    }

    pub fn apply_rotations_for_test(&mut self, rotations: &[fairness::Rotation], now: Instant) {
        self.apply_rotations(rotations, now);
    }
}
