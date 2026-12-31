// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The seat turnover meter: how fast a tier's waiters get seats while the tier is backlogged.
//! Rotation admission projects the cycle-back wait from it (see [`crate::rotation`]).
//!
//! A waiter gets a seat for one of two reasons: a seated family gave its seat up, or the pool took
//! one more family. The first is the steady turnover, and is remembered long. The second lasts only
//! while the pool fills, so only the growth of the last [`GROWTH_S`] counts. A meter that took both
//! as turnover would remember the filling of an empty pool for a long time after it was full, and
//! promise waits far too short.
//!
//! A tier is backlogged while a top-level waiter has waited at least
//! [`crate::rotation::BACKLOG_WAIT_S`], and only seats given up in that time count: with no queue a
//! freed seat says nothing about a queue's pace. The meter arms once its decayed backlogged time
//! reaches `min_backlog_s`, and disarms a few `tau_s` after the backlog clears. Armed, with no seat
//! given up and no growth, nothing turns over and the projected wait is unbounded.

use std::collections::VecDeque;

/// The pool's growth is read over this long, s.
pub const GROWTH_S: f64 = 120.0;

/// One tier's seat turnover while backlogged.
///
/// `given_up` and `backlog_s` decay by `exp(-dt / tau)`: the seats given up while backlogged, and
/// the backlogged time (so it is at most `tau`). The backlogged indicator is piecewise constant
/// between sweeps.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TurnoverMeter {
    at_s: Option<f64>,
    backlogged: bool,
    given_up: f64,
    backlog_s: f64,
    /// Seatings since the last sweep.
    seated: u64,
    /// The tier's seats at the sweeps of the last [`GROWTH_S`], oldest first.
    seats: VecDeque<(f64, u64)>,
}

impl TurnoverMeter {
    /// Decay both sums to `now_s` and add the backlogged time since the last update.
    pub fn advance(&mut self, now_s: f64, tau_s: f64) {
        let Some(at) = self.at_s else {
            self.at_s = Some(now_s);
            return;
        };
        let dt = now_s - at;
        if dt <= 0.0 {
            return;
        }
        let keep = (-dt / tau_s).exp();
        self.given_up *= keep;
        self.backlog_s *= keep;
        if self.backlogged {
            self.backlog_s += tau_s * (1.0 - keep);
        }
        self.at_s = Some(now_s);
    }

    /// A family took a seat.
    pub fn seated(&mut self) {
        self.seated += 1;
    }

    /// One sweep: the tier holds `seats` now, and is backlogged from now on or not. The seats
    /// given up since the last sweep are those the seatings do not explain. A family that takes its
    /// own seat back after an idle end counts as one less: no waiter got that seat.
    pub fn sweep(&mut self, now_s: f64, tau_s: f64, backlogged: bool, seats: u64) {
        self.advance(now_s, tau_s);
        if let Some((_, before)) = self.seats.back()
            && self.backlogged
        {
            let given_up = (before + self.seated) as f64 - seats as f64;
            self.given_up = (self.given_up + given_up).max(0.0);
        }
        self.seated = 0;
        self.backlogged = backlogged;
        self.seats.push_back((now_s, seats));
        while self.seats.len() > 2 && self.seats[1].0 <= now_s - GROWTH_S {
            self.seats.pop_front();
        }
    }

    /// Seats the pool added per second over the last [`GROWTH_S`]; 0 while it shrank.
    fn growth(&self) -> f64 {
        match (self.seats.front(), self.seats.back()) {
            (Some((from, before)), Some((to, now))) if to > from => {
                now.saturating_sub(*before) as f64 / (to - from)
            }
            _ => 0.0,
        }
    }

    /// Seats a queue gets per second, once armed (`min_backlog_s` of decayed backlogged time);
    /// `None` while not armed.
    pub fn rate(&self, min_backlog_s: f64) -> Option<f64> {
        (self.backlog_s >= min_backlog_s).then(|| self.given_up / self.backlog_s + self.growth())
    }

    /// A meter that read `given_up` seats over `backlog_s` backlogged seconds at `at_s` (tests).
    #[cfg(test)]
    pub fn steady(at_s: f64, backlog_s: f64, given_up: f64, backlogged: bool) -> Self {
        Self {
            at_s: Some(at_s),
            backlogged,
            given_up,
            backlog_s,
            ..Self::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TAU: f64 = 600.0;

    /// A full pool with a backlog, where a family gives its seat to a waiter every 20 s, reads
    /// 0.05 per second. The meter arms once its decayed backlogged time reaches the minimum.
    #[test]
    fn a_full_pool_reads_the_seats_given_up() {
        let mut m = TurnoverMeter::default();
        m.sweep(0.0, TAU, true, 10);
        assert_eq!(m.rate(120.0), None, "not armed at the start");
        for t in 1..=3_600 {
            if t % 20 == 0 {
                m.seated();
            }
            m.sweep(f64::from(t), TAU, true, 10);
        }
        let r = m.rate(120.0).expect("armed after an hour backlogged");
        assert!((r - 0.05).abs() < 0.002, "{r}");
    }

    /// While the pool fills, its growth counts, so newcomers are not turned away from room. Two
    /// minutes after it is full the rate is the turnover alone.
    #[test]
    fn the_filling_of_the_pool_counts_only_while_it_lasts() {
        let mut m = TurnoverMeter::default();
        // One new seat a second for ten minutes, then full. A family gives its seat up every 10 s.
        for t in 0..=720_u32 {
            m.seated += u64::from(t > 0 && t <= 600) + u64::from(t > 0 && t % 10 == 0);
            m.sweep(f64::from(t), 1_800.0, true, u64::from(t.min(600)));
            if t == 600 {
                let r = m.rate(90.0).unwrap();
                assert!((r - 1.1).abs() < 0.02, "filling: {r}");
            }
        }
        let r = m.rate(90.0).unwrap();
        assert!((r - 0.1).abs() < 0.01, "full: {r}");
    }

    /// A pool that shrinks counts what it gives up, and no growth.
    #[test]
    fn a_shrinking_pool_has_no_growth() {
        let mut m = TurnoverMeter::default();
        for t in 0..=300_u32 {
            m.sweep(f64::from(t), TAU, true, u64::from(100 - t / 10));
        }
        let r = m.rate(120.0).unwrap();
        assert!((r - 0.1).abs() < 0.01, "{r}");
    }

    /// A seat that ended for idleness and went back to its own family turned nothing over.
    #[test]
    fn a_family_back_in_its_own_seat_is_no_turnover() {
        let mut m = TurnoverMeter::default();
        for t in 0..=300_u32 {
            m.sweep(f64::from(t), TAU, true, if t % 10 == 5 { 9 } else { 10 });
        }
        assert!(m.rate(120.0).unwrap() < 0.001, "{:?}", m.rate(120.0));
    }

    /// Time not backlogged adds nothing to the backlogged time and decays both sums alike, so
    /// the rate stays what the backlog measured, and the meter disarms once the backlog is
    /// long gone.
    #[test]
    fn quiet_time_keeps_the_rate_and_disarms_the_meter() {
        let mut m = TurnoverMeter::default();
        for t in 0..1_800 {
            m.seated += u64::from(t % 20 == 0);
            m.sweep(f64::from(t), TAU, true, 10);
        }
        m.sweep(1_800.0, TAU, false, 10);
        let before = m.rate(120.0).unwrap();
        // Seats given up with nobody waiting do not count.
        m.sweep(2_100.0, TAU, false, 4);
        let after = m.rate(120.0).unwrap();
        assert!((before - after).abs() < 1e-9, "{before} {after}");
        m.advance(1_800.0 + 3.0 * TAU, TAU);
        assert_eq!(m.rate(120.0), None, "disarmed three time constants later");
    }
}
