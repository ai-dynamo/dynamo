// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! How wrong the wait forecast for new families has been, and what to multiply it by.
//!
//! Seats come free in bursts, so a forecast from the average rate is too short for some families
//! even when the average is right. Each new family's forecast is kept until the family has its seat,
//! and compared with the wait it really had. The next forecasts are multiplied by the factor that
//! would have covered the wanted share of the recent families (`let_in_on_time`).
//!
//! - The factor is never under 1: it does not let more families in than the plain forecast does.
//! - With fewer than [`MIN_JUDGED`] families to judge it is 1, the plain forecast.

use std::collections::VecDeque;

/// The latest families whose wait is known, per tier. Enough to span several bursts.
const JUDGED: usize = 128;
/// Families needed before the forecast is corrected.
pub const MIN_JUDGED: usize = 20;

/// A new family that was let into the line, until it has its seat.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Expected {
    /// When it joined the line, seconds on the scheduler's clock.
    pub joined_s: f64,
    /// The wait forecast then, before correction.
    pub forecast_s: f64,
}

/// One tier's recent forecasts against real waits.
#[derive(Clone, Debug, Default)]
pub struct WaitErrors {
    /// Real wait over forecast wait, and whether it was within the limit, oldest first.
    judged: VecDeque<(f64, bool)>,
}

impl WaitErrors {
    /// A family got its seat, or gave up waiting, `waited_s` after it joined the line.
    pub fn judge(&mut self, e: Expected, waited_s: f64, limit_s: f64) {
        if self.judged.len() == JUDGED {
            self.judged.pop_front();
        }
        self.judged
            .push_back((waited_s / e.forecast_s, waited_s <= limit_s));
    }

    /// How many families it judges by.
    pub fn judged(&self) -> usize {
        self.judged.len()
    }

    /// The share of the judged families that were seated within the limit.
    pub fn within_limit(&self) -> Option<f64> {
        let met = self.judged.iter().filter(|(_, met)| *met).count();
        (!self.judged.is_empty()).then(|| met as f64 / self.judged.len() as f64)
    }

    /// The factor that would have covered `share` of the recent families. A family still in line
    /// (`waiting`: its wait so far over its forecast) counts once it has waited longer than the
    /// judged families' factor allowed, so a stall is seen before it ends.
    pub fn correction(&self, share: f64, waiting: impl Iterator<Item = f64>) -> f64 {
        let mut ratios: Vec<f64> = self.judged.iter().map(|(ratio, _)| *ratio).collect();
        if ratios.len() < MIN_JUDGED {
            return 1.0;
        }
        let known = cover(&mut ratios, share);
        ratios.extend(waiting.filter(|ratio| *ratio > known));
        cover(&mut ratios, share).max(1.0)
    }
}

/// The smallest of `ratios` that at least `share` of them do not exceed.
fn cover(ratios: &mut [f64], share: f64) -> f64 {
    ratios.sort_by(f64::total_cmp);
    let n = (share * ratios.len() as f64).ceil() as usize;
    ratios[n.clamp(1, ratios.len()) - 1]
}

#[cfg(test)]
mod tests {
    use super::*;

    const HUNDRED: Expected = Expected {
        joined_s: 0.0,
        forecast_s: 100.0,
    };

    fn errors(waits: impl IntoIterator<Item = f64>) -> WaitErrors {
        let mut e = WaitErrors::default();
        for waited in waits {
            e.judge(HUNDRED, waited, 180.0);
        }
        e
    }

    /// Nine in ten of these waited at most 190 s on a forecast of 100 s.
    #[test]
    fn the_factor_covers_the_wanted_share_of_recent_families() {
        let e = errors((0..100).map(|i| 101.0 + f64::from(i)));
        assert!((e.correction(0.9, std::iter::empty()) - 1.9).abs() < 1e-9);
        assert!((e.correction(0.5, std::iter::empty()) - 1.5).abs() < 1e-9);
        assert_eq!(e.within_limit(), Some(0.8));
    }

    #[test]
    fn too_few_families_leave_the_plain_forecast() {
        let waits = |n| std::iter::repeat_n(300.0, n);
        let none = std::iter::empty;
        assert_eq!(errors(waits(MIN_JUDGED - 1)).correction(0.9, none()), 1.0);
        assert_eq!(errors(waits(MIN_JUDGED)).correction(0.9, none()), 3.0);
        assert_eq!(WaitErrors::default().within_limit(), None);
    }

    /// Families that waited less than forecast do not let more families in.
    #[test]
    fn the_factor_is_never_under_one() {
        assert_eq!(errors([10.0; 50]).correction(0.9, std::iter::empty()), 1.0);
    }

    /// A stall shows while it lasts, through the families still in line.
    #[test]
    fn families_still_in_line_count_once_they_are_late() {
        let e = errors([100.0; 40]);
        assert_eq!(e.correction(0.9, [0.5, 0.9].into_iter()), 1.0);
        assert_eq!(e.correction(0.9, [2.5; 10].into_iter()), 2.5);
    }

    #[test]
    fn old_families_are_forgotten() {
        let e = errors([500.0; JUDGED].into_iter().chain([100.0; JUDGED]));
        assert_eq!(e.judged(), JUDGED);
        assert_eq!(e.correction(0.9, std::iter::empty()), 1.0);
    }
}
