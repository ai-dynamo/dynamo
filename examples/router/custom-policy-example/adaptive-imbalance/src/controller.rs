// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One tick of the control loop: load snapshot in, an `Update` out (or `None` when nothing changes).
//! Owns the smoothed imbalance, the engaged/disengaged state (hysteresis) and the dwell counter.

use std::time::Instant;

use crate::Parameters;
use crate::math::{imbalance, largest_of_differing, sigmoid, smooth, weights_for};
use crate::state::{LoadSnapshot, Weights};

/// A change of the engaged state during one tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transition {
    Engaged,
    Disengaged,
}

/// What one tick publishes: the new weights and, when the engaged state flipped, which way.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Update {
    pub weights: Weights,
    pub transition: Option<Transition>,
    /// A worker had at least `saturation_hold` of its sequence slots (`slot_capacity`, or its
    /// advertised `max_num_seqs`) in flight in this tick's sample.
    pub saturated: bool,
}

pub struct Controller {
    params: Parameters,
    baseline: Weights,
    smoothed: f64,
    engaged: bool,
    cycles_in_state: u32,
    last: Weights,
}

impl Controller {
    pub fn new(params: &Parameters, baseline: Weights) -> Self {
        Self {
            params: params.clone(),
            baseline,
            smoothed: 0.0,
            engaged: false,
            // Start "long settled" so the first engage is not delayed by the dwell; only flips back are.
            cycles_in_state: u32::MAX,
            last: baseline,
        }
    }

    /// Advance one cycle at time `now`. Returns `Some` only when the published set should change.
    /// A missing snapshot, or one older than `stale_after_ms`, is no observation: the loop holds its
    /// state and only the dwell clock advances. The scorer refreshes the snapshot only when it scores a
    /// request, and a full pool can receive no request for seconds, so a quiet request path is not
    /// evidence of an idle pool. The weights only matter for the next request, which publishes a fresh
    /// sample.
    pub fn tick(&mut self, snapshot: &LoadSnapshot, now: Instant) -> Option<Update> {
        let fresh = snapshot
            .taken_at
            .is_some_and(|t| now.saturating_duration_since(t) <= self.params.stale_after());
        self.cycles_in_state = self.cycles_in_state.saturating_add(1);
        if !fresh || snapshot.active_requests.len() < 2 {
            return None; // no usable observation this cycle, keep what we have
        }
        let raw = imbalance(&snapshot.active_requests);
        self.smoothed = smooth(self.smoothed, raw, self.params.smoothing);
        // The imbalance only measures how even the load is: an even spread over full workers falls
        // below exit_threshold although no worker has a free slot, and a wave can fill the cache-hit
        // workers before the imbalance reaches enter_threshold. A full worker therefore both engages
        // and holds the loop.
        let saturated = snapshot
            .active_requests
            .iter()
            .enumerate()
            .any(|(idx, &active)| {
                let advertised = snapshot.slot_capacities.get(idx).copied().flatten();
                self.params
                    .saturation_requests(advertised)
                    .is_some_and(|full| active >= full)
            });

        // Hysteresis with dwell: enter above enter_threshold or on a full worker, leave below
        // exit_threshold once no worker is full, and never flip before dwell_cycles have passed in
        // the current state.
        let can_flip = self.cycles_in_state >= self.params.dwell_cycles;
        let mut transition = None;
        if !self.engaged && can_flip && (saturated || self.smoothed > self.params.enter_threshold) {
            self.engaged = true;
            self.cycles_in_state = 0;
            transition = Some(Transition::Engaged);
        } else if self.engaged
            && can_flip
            && !saturated
            && self.smoothed < self.params.exit_threshold
        {
            self.engaged = false;
            self.cycles_in_state = 0;
            transition = Some(Transition::Disengaged);
        }

        // The split jumps from 0 to the sigmoid value on engage and back to 0 on disengage, on purpose:
        // the hysteresis band and the dwell bound how often that step can happen. While a worker is full
        // the split does not fall below its value at enter_threshold, or the low imbalance of an even
        // full pool would keep the affinity weights while the loop is engaged.
        let curve = |x: f64| sigmoid(x, self.params.sigmoid_midpoint, self.params.sigmoid_slope);
        let split = if !self.engaged {
            0.0
        } else if saturated {
            curve(self.smoothed).max(curve(self.params.enter_threshold))
        } else {
            curve(self.smoothed)
        };
        let next = Weights {
            set: weights_for(
                self.baseline.set,
                split,
                self.params.gain,
                self.params.spread_active_request_weight,
            ),
            imbalance: self.smoothed,
            split,
            // The spread compares request counts, which among workers of different sizes prefers a
            // full small worker to a half-empty large one. Only an engaged loop with a spread weight
            // has a spread to scale; without one the scorer's capacity lookups would add nothing.
            reference_slots: if split > 0.0 && self.params.spread_active_request_weight > 0.0 {
                largest_of_differing(&snapshot.slot_capacities)
            } else {
                None
            },
        };
        // The set is deterministic in `split`, so an exact compare is enough.
        // A transition always moves the split between 0 and a positive sigmoid value, so it is never dropped here.
        if next.split == self.last.split && next.reference_slots == self.last.reference_slots {
            return None;
        }
        self.last = next;
        Some(Update {
            weights: next,
            transition,
            saturated,
        })
    }

    /// Observed workers in `snapshot` with no known sequence slots: the YAML sets no
    /// `slot_capacity` and the worker advertises no `max_num_seqs`. Such a worker never counts
    /// as full, so it neither engages nor holds the loop.
    pub fn workers_without_capacity(&self, snapshot: &LoadSnapshot) -> usize {
        // A YAML `slot_capacity` covers every worker, so there is nothing to count.
        if self.params.slot_capacity.is_some() {
            return 0;
        }
        (0..snapshot.active_requests.len())
            .filter(|&idx| {
                let advertised = snapshot.slot_capacities.get(idx).copied().flatten();
                self.params.saturation_requests(advertised).is_none()
            })
            .count()
    }

    #[cfg(test)]
    pub fn engaged(&self) -> bool {
        self.engaged
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::WeightSet;

    fn baseline() -> Weights {
        Weights {
            set: WeightSet {
                overlap_score_credit: 1.0,
                prefill_load_scale: 1.0,
                decode_active_request_weight: 0.5,
            },
            imbalance: 0.0,
            split: 0.0,
            reference_slots: None,
        }
    }
    fn snap(v: &[f64], taken_at: Instant) -> LoadSnapshot {
        snap_advertised(v, &[], taken_at)
    }
    fn snap_advertised(v: &[f64], capacities: &[Option<u64>], taken_at: Instant) -> LoadSnapshot {
        LoadSnapshot {
            active_requests: v.to_vec(),
            slot_capacities: capacities.to_vec(),
            taken_at: Some(taken_at),
        }
    }
    /// One tick on a snapshot taken at the same instant the loop reads it.
    fn tick_fresh(c: &mut Controller, v: &[f64]) -> Option<Update> {
        let now = Instant::now();
        c.tick(&snap(v, now), now)
    }
    fn tick_advertised(
        c: &mut Controller,
        v: &[f64],
        capacities: &[Option<u64>],
    ) -> Option<Update> {
        let now = Instant::now();
        c.tick(&snap_advertised(v, capacities, now), now)
    }
    fn params() -> Parameters {
        Parameters {
            smoothing: 0.3,
            sigmoid_midpoint: 0.5,
            sigmoid_slope: 10.0,
            gain: 4.0,
            dwell_cycles: 2,
            enter_threshold: 0.6,
            exit_threshold: 0.4,
            ..Parameters::default()
        }
    }

    #[test]
    fn sparse_load_spread_by_chance_never_engages() {
        // Background traffic at under one request per worker: the counts look skewed only by chance.
        let mut c = Controller::new(&params(), baseline());
        for i in 0..40 {
            let sample: &[f64] = if i % 2 == 0 {
                &[1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            } else {
                &[3.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 0.0]
            };
            assert!(tick_fresh(&mut c, sample).is_none(), "engaged on tick {i}");
        }
    }

    #[test]
    fn even_load_never_engages_or_publishes() {
        let mut c = Controller::new(&params(), baseline());
        for _ in 0..20 {
            assert!(tick_fresh(&mut c, &[5.0, 4.0, 6.0, 5.0]).is_none());
        }
        assert!(!c.engaged());
    }

    #[test]
    fn hotspot_engages_and_lowers_credit_then_drains_back() {
        let mut c = Controller::new(&params(), baseline());
        let mut last = None;
        let mut transitions = Vec::new();
        for _ in 0..8 {
            if let Some(u) = tick_fresh(&mut c, &[30.0, 4.0, 2.0, 5.0]) {
                transitions.extend(u.transition);
                last = Some(u.weights);
            }
        }
        let hot = last.expect("hotspot must publish new weights");
        assert!(c.engaged());
        assert_eq!(
            transitions,
            vec![Transition::Engaged],
            "engaging is reported once; later updates while engaged carry no transition"
        );
        assert!(
            hot.set.overlap_score_credit < 0.2,
            "credit={}",
            hot.set.overlap_score_credit
        );
        assert!(hot.set.prefill_load_scale > 3.0);

        let mut back = None;
        for _ in 0..12 {
            if let Some(u) = tick_fresh(&mut c, &[9.0, 9.0, 8.0, 9.0]) {
                back = Some(u);
            }
        }
        let calm = back.expect("draining must publish again");
        assert!(!c.engaged());
        assert_eq!(calm.weights.set, baseline().set);
        assert_eq!(calm.transition, Some(Transition::Disengaged));
    }

    #[test]
    fn hotspot_raises_the_active_request_weight_from_a_zero_baseline() {
        // The router default has no active-request term; a hotspot must still turn one on,
        // and draining must return it to exactly 0.
        let zero = Weights {
            set: WeightSet {
                decode_active_request_weight: 0.0,
                ..baseline().set
            },
            ..baseline()
        };
        let mut c = Controller::new(&params(), zero);
        let mut hot = None;
        for _ in 0..8 {
            if let Some(u) = tick_fresh(&mut c, &[30.0, 4.0, 2.0, 5.0]) {
                hot = Some(u.weights);
            }
        }
        let hot = hot.expect("hotspot must publish new weights");
        assert!(
            hot.set.decode_active_request_weight > 30.0,
            "decode_active_request_weight={}",
            hot.set.decode_active_request_weight
        );
        let mut calm = None;
        for _ in 0..12 {
            if let Some(u) = tick_fresh(&mut c, &[9.0, 9.0, 8.0, 9.0]) {
                calm = Some(u.weights);
            }
        }
        assert_eq!(calm.expect("draining must publish again").set, zero.set);
    }

    #[test]
    fn dwell_blocks_an_immediate_flip_back() {
        let p = Parameters {
            dwell_cycles: 3,
            ..params()
        };
        let mut c = Controller::new(&p, baseline());
        // one hot tick: smoothed 0.7 > enter 0.6, engages and starts the dwell clock
        let engaged = tick_fresh(&mut c, &[30.0, 4.0, 2.0, 5.0]);
        assert!(c.engaged());
        assert_eq!(
            engaged.and_then(|u| u.transition),
            Some(Transition::Engaged)
        );
        // calm cycles 1 and 2 are below dwell_cycles: still engaged although smoothed < exit
        for _ in 0..2 {
            let held = tick_fresh(&mut c, &[5.0, 5.0, 5.0, 5.0]);
            assert!(c.engaged());
            assert_eq!(held.and_then(|u| u.transition), None);
        }
        // calm cycle 3 reaches the dwell: disengages
        let released = tick_fresh(&mut c, &[5.0, 5.0, 5.0, 5.0]);
        assert!(!c.engaged());
        assert_eq!(
            released.and_then(|u| u.transition),
            Some(Transition::Disengaged)
        );
    }

    #[test]
    fn single_worker_snapshot_is_ignored() {
        let mut c = Controller::new(&params(), baseline());
        assert!(tick_fresh(&mut c, &[30.0]).is_none());
        assert!(tick_fresh(&mut c, &[]).is_none());
    }

    #[test]
    fn gap_longer_than_stale_after_holds_the_engaged_weights() {
        // A closed-loop client with long requests stops sending while the pool stays full. No new
        // request means no new sample, not an idle pool, so the loop keeps what it last observed.
        let p = params();
        let mut c = Controller::new(&p, baseline());
        for _ in 0..8 {
            tick_fresh(&mut c, &[30.0, 4.0, 2.0, 5.0]);
        }
        assert!(c.engaged());

        let taken_at = Instant::now();
        let hot = snap(&[30.0, 4.0, 2.0, 5.0], taken_at);
        for i in 1..=12 {
            let now = taken_at + p.stale_after() + p.interval() * i;
            assert!(
                c.tick(&hot, now).is_none(),
                "a stale sample must not change the published weights (tick {i})"
            );
        }
        assert!(c.engaged());

        // Requests resume on the still-hot pool: the next wave is routed engaged, with no
        // disengage/engage round trip through the dwell.
        let resumed = tick_fresh(&mut c, &[30.0, 4.0, 2.0, 5.0]);
        assert!(c.engaged());
        assert_eq!(resumed.and_then(|u| u.transition), None);
    }

    #[test]
    fn idle_pool_after_a_gap_drains_back_to_baseline() {
        let p = params();
        let mut c = Controller::new(&p, baseline());
        for _ in 0..8 {
            tick_fresh(&mut c, &[30.0, 4.0, 2.0, 5.0]);
        }
        let taken_at = Instant::now();
        let hot = snap(&[30.0, 4.0, 2.0, 5.0], taken_at);
        for i in 1..=12 {
            c.tick(&hot, taken_at + p.stale_after() + p.interval() * i);
        }

        // The first request after the gap samples an idle pool; the loop drains to baseline.
        let mut back = None;
        for _ in 0..12 {
            if let Some(u) = tick_fresh(&mut c, &[0.0, 0.0, 0.0, 0.0]) {
                back = Some(u);
            }
        }
        let calm = back.expect("an idle sample must drain the weights");
        assert!(!c.engaged());
        assert_eq!(calm.weights.set, baseline().set);
        assert_eq!(calm.weights.split, 0.0);
        assert_eq!(calm.transition, Some(Transition::Disengaged));
    }

    #[test]
    fn gap_shorter_than_stale_after_keeps_the_loop_engaged() {
        let p = params();
        let mut c = Controller::new(&p, baseline());
        for _ in 0..8 {
            tick_fresh(&mut c, &[30.0, 4.0, 2.0, 5.0]);
        }
        assert!(c.engaged());

        // No request for eight intervals, but still inside the staleness window: the loop holds.
        let taken_at = Instant::now();
        let hot = snap(&[30.0, 4.0, 2.0, 5.0], taken_at);
        for i in 1..=8 {
            let now = taken_at + p.interval() * i;
            assert!(
                now - taken_at < p.stale_after(),
                "test premise: inside the window"
            );
            c.tick(&hot, now);
        }
        assert!(c.engaged());
    }

    fn slot_params() -> Parameters {
        Parameters {
            slot_capacity: Some(32),
            ..params()
        }
    }
    /// Every worker near its 32 slots and the load even: the pool after a burst wave was spread.
    const FULL_EVEN: [f64; 4] = [30.0, 31.0, 29.0, 32.0];
    const HOT: [f64; 4] = [30.0, 4.0, 2.0, 5.0];

    #[test]
    fn full_even_pool_holds_the_engaged_spread() {
        // Benchmark burst: the loop spreads the first wave evenly, which drops the imbalance to
        // about 0.2 while every worker is full. Disengaging there routed the next waves with the
        // affinity weights onto workers without a free slot.
        let p = slot_params();
        let mut c = Controller::new(&p, baseline());
        for _ in 0..8 {
            tick_fresh(&mut c, &HOT);
        }
        assert!(c.engaged());

        let mut transitions = Vec::new();
        for _ in 0..20 {
            if let Some(u) = tick_fresh(&mut c, &FULL_EVEN) {
                transitions.extend(u.transition);
            }
        }
        assert!(c.engaged(), "a full pool must not disengage the loop");
        assert!(transitions.is_empty(), "transitions={transitions:?}");
        let floor = sigmoid(p.enter_threshold, p.sigmoid_midpoint, p.sigmoid_slope);
        assert!(
            c.last.split >= floor,
            "split {} must stay at or above the engage-level split {floor}",
            c.last.split
        );
        assert!(
            c.last.set.overlap_score_credit <= baseline().set.overlap_score_credit * (1.0 - floor),
            "credit={}",
            c.last.set.overlap_score_credit
        );
    }

    #[test]
    fn pool_that_drains_below_the_slot_hold_disengages() {
        let mut c = Controller::new(&slot_params(), baseline());
        for _ in 0..8 {
            tick_fresh(&mut c, &HOT);
        }
        for _ in 0..20 {
            tick_fresh(&mut c, &FULL_EVEN);
        }
        assert!(c.engaged());

        let mut back = None;
        for _ in 0..12 {
            if let Some(u) = tick_fresh(&mut c, &[9.0, 9.0, 8.0, 9.0]) {
                back = Some(u);
            }
        }
        let calm = back.expect("a pool with free slots must drain the weights");
        assert!(!c.engaged());
        assert_eq!(calm.weights.set, baseline().set);
        assert_eq!(calm.transition, Some(Transition::Disengaged));
    }

    #[test]
    fn without_known_sequence_slots_a_full_even_pool_disengages() {
        let mut c = Controller::new(&params(), baseline());
        for _ in 0..8 {
            tick_fresh(&mut c, &HOT);
        }
        for _ in 0..20 {
            tick_fresh(&mut c, &FULL_EVEN);
        }
        assert!(
            !c.engaged(),
            "the hold is off with neither slot_capacity nor an advertised max_num_seqs"
        );
        assert_eq!(c.last.set, baseline().set);
    }

    #[test]
    fn full_even_pool_engages_the_loop() {
        // Benchmark burst: the loop disengaged on the first wave, which spread evenly at about 25
        // requests per worker. When that wave finished, the next one went with the affinity weights
        // to three workers (45 to 47 in flight) while the imbalance stayed below enter_threshold.
        let p = slot_params();
        let mut c = Controller::new(&p, baseline());
        let u = tick_fresh(&mut c, &FULL_EVEN).expect("a full worker must engage the loop");
        assert!(c.engaged());
        assert_eq!(u.transition, Some(Transition::Engaged));
        assert!(u.saturated);
        let floor = sigmoid(p.enter_threshold, p.sigmoid_midpoint, p.sigmoid_slope);
        assert_eq!(u.weights.split, floor);
    }

    #[test]
    fn saturation_engage_waits_for_the_dwell() {
        let mut c = Controller::new(&slot_params(), baseline());
        for _ in 0..8 {
            tick_fresh(&mut c, &HOT);
        }
        assert!(c.engaged());
        let mut disengaged = false;
        for _ in 0..12 {
            let u = tick_fresh(&mut c, &[9.0, 9.0, 8.0, 9.0]);
            if u.is_some_and(|u| u.transition == Some(Transition::Disengaged)) {
                disengaged = true;
                break;
            }
        }
        assert!(disengaged);

        // dwell_cycles is 2: the first full tick after the disengage is still inside the dwell.
        assert!(tick_fresh(&mut c, &FULL_EVEN).is_none());
        assert!(!c.engaged());
        let u = tick_fresh(&mut c, &FULL_EVEN).expect("engage once the dwell has passed");
        assert_eq!(u.transition, Some(Transition::Engaged));
        assert!(c.engaged());
    }

    #[test]
    fn even_pool_below_the_slot_hold_stays_off() {
        // 26 of 32 slots is below saturation_hold × slot_capacity = 27.2.
        let mut c = Controller::new(&slot_params(), baseline());
        for _ in 0..20 {
            assert!(tick_fresh(&mut c, &[26.0, 25.0, 26.0, 24.0]).is_none());
        }
        assert!(!c.engaged());
    }

    #[test]
    fn without_known_sequence_slots_a_full_even_pool_does_not_engage() {
        let mut c = Controller::new(&params(), baseline());
        for _ in 0..20 {
            assert!(tick_fresh(&mut c, &FULL_EVEN).is_none());
        }
        assert!(!c.engaged());
    }

    #[test]
    fn advertised_max_num_seqs_engages_saturation_hold_without_yaml_slot_capacity() {
        let mut c = Controller::new(&params(), baseline());
        let u = tick_advertised(&mut c, &FULL_EVEN, &[Some(32); 4])
            .expect("advertised max_num_seqs engages saturation hold");
        assert!(c.engaged());
        assert_eq!(u.transition, Some(Transition::Engaged));
        assert!(u.saturated);
    }

    #[test]
    fn yaml_slot_capacity_wins_over_the_advertised_max_num_seqs() {
        // 29 to 32 in flight is full against the advertised 32, but not against the YAML's 64.
        let p = Parameters {
            slot_capacity: Some(64),
            ..params()
        };
        let mut c = Controller::new(&p, baseline());
        for _ in 0..20 {
            assert!(tick_advertised(&mut c, &FULL_EVEN, &[Some(32); 4]).is_none());
        }
        assert!(!c.engaged());
    }

    #[test]
    fn each_worker_is_full_against_its_own_advertised_capacity() {
        // 30 in flight fills a 32-slot worker but not a 64-slot one, and 10 fills neither. One
        // tick on these samples stays below enter_threshold, so only a full worker engages.
        for (active, capacities, full) in [
            ([30.0, 10.0], [Some(64), Some(32)], false),
            ([30.0, 10.0], [None, Some(32)], false),
            ([30.0, 10.0], [Some(32), Some(64)], true),
            ([10.0, 30.0], [Some(64), Some(32)], true),
            ([10.0, 30.0], [Some(32), None], false),
        ] {
            let mut c = Controller::new(&params(), baseline());
            let update = tick_advertised(&mut c, &active, &capacities);
            assert_eq!(
                c.engaged(),
                full,
                "active={active:?} capacities={capacities:?}"
            );
            assert_eq!(
                update.is_some_and(|u| u.saturated),
                full,
                "active={active:?} capacities={capacities:?}"
            );
        }
    }

    #[test]
    fn an_engaged_loop_publishes_the_largest_capacity_only_when_workers_differ() {
        // 32 of 32 slots is full, 40 of 64 is not: one tick engages on the full worker.
        let mut c = Controller::new(&params(), baseline());
        let u = tick_advertised(&mut c, &[32.0, 40.0], &[Some(32), Some(64)])
            .expect("a full worker engages the loop");
        assert_eq!(u.weights.reference_slots, Some(64));

        // Workers of one size need no scaling, so the scorer keeps skipping the capacity lookups.
        let mut c = Controller::new(&params(), baseline());
        let u = tick_advertised(&mut c, &FULL_EVEN, &[Some(32); 4])
            .expect("a full worker engages the loop");
        assert_eq!(u.weights.reference_slots, None);
    }

    #[test]
    fn no_reference_capacity_is_published_without_a_spread_weight() {
        // With spread_active_request_weight 0 the scaled term is zero for every worker, so the
        // scorer must not be sent to look capacities up.
        let p = Parameters {
            spread_active_request_weight: 0.0,
            ..params()
        };
        let mut c = Controller::new(&p, baseline());
        let u = tick_advertised(&mut c, &[32.0, 40.0], &[Some(32), Some(64)])
            .expect("a full worker engages the loop");
        assert!(c.engaged());
        assert_eq!(u.weights.reference_slots, None);
    }

    #[test]
    fn a_disengaged_loop_publishes_nothing_for_differing_capacities() {
        let mut c = Controller::new(&params(), baseline());
        for _ in 0..5 {
            assert!(tick_advertised(&mut c, &[5.0, 6.0], &[Some(32), Some(64)]).is_none());
        }
        assert!(!c.engaged());
    }

    #[test]
    fn a_new_largest_capacity_is_published_while_the_split_holds() {
        let mut c = Controller::new(&params(), baseline());
        let engaged = tick_advertised(&mut c, &FULL_EVEN, &[Some(32); 4])
            .expect("a full worker engages the loop");
        // A 64-slot worker replaces a 32-slot one. Three workers are still full and the load is as
        // even as before, so the split stays at its floor and only the reference changes.
        let u = tick_advertised(
            &mut c,
            &FULL_EVEN,
            &[Some(32), Some(32), Some(32), Some(64)],
        )
        .expect("the new reference must reach the scorer");
        assert_eq!(u.weights.split, engaged.weights.split);
        assert_eq!(u.weights.reference_slots, Some(64));
        assert_eq!(u.transition, None);
    }

    #[test]
    fn workers_without_capacity_counts_those_with_neither_source() {
        let now = Instant::now();
        let snapshot =
            |capacities: &[Option<u64>]| snap_advertised(&[1.0, 2.0, 3.0], capacities, now);
        let advertised = Controller::new(&params(), baseline());
        assert_eq!(
            advertised.workers_without_capacity(&snapshot(&[Some(32), None, Some(64)])),
            1
        );
        assert_eq!(
            advertised.workers_without_capacity(&snapshot(&[Some(32); 3])),
            0
        );
        assert_eq!(
            advertised.workers_without_capacity(&snapshot(&[None; 3])),
            3,
            "the standalone EPP registers workers without max_num_seqs"
        );
        assert_eq!(
            advertised.workers_without_capacity(&snapshot(&[Some(32)])),
            2,
            "a worker past the end of the capacities reads as unreported"
        );
        assert_eq!(
            advertised.workers_without_capacity(&LoadSnapshot::default()),
            0,
            "no sample yet"
        );

        // With a YAML slot_capacity the scorer publishes no capacities and none is needed.
        let configured = Controller::new(&slot_params(), baseline());
        assert_eq!(configured.workers_without_capacity(&snapshot(&[])), 0);
    }

    #[test]
    fn missing_snapshot_keeps_the_baseline() {
        let mut c = Controller::new(&params(), baseline());
        let empty = LoadSnapshot::default();
        for _ in 0..10 {
            assert!(c.tick(&empty, Instant::now()).is_none());
        }
        assert!(!c.engaged());
    }
}
