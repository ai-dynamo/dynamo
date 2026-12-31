// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Capacity-aware canary steps: secure the replacement pool's share of GPUs
//! before moving the same share of traffic, without rolling back or starving
//! the rollout when the fleet is short of GPUs.
//!
//! Each step first asks for the canary's replicas as a surge at the model's
//! own priority (a floor on the canary pool, which the allocator may fill
//! from spare GPUs or from lower-priority pools). Only time during which the
//! allocator refuses that request for lack of capacity counts toward the
//! surge timeout; waiting for replicas that are already granted, or behind
//! other in-flight changes, does not. After the timeout the step swaps
//! capacity within the model: it caps the outgoing pool so the GPUs it gives
//! up go to the canary. A swap needs nothing from outside the model, so a
//! low-priority rollout always finishes. A swap never caps the outgoing pool
//! below its minimum, nor below the demand of the traffic it keeps after the
//! step, and it is decided only after the model as a whole has not been short
//! of GPUs for `swap_settle_ms`, so one quiet capacity sample cannot trigger
//! it. Otherwise the step holds with a reported reason until demand eases. A
//! swap that has landed is kept.
//!
//! This module is pure policy over [`PoolCapacity`] views; the orchestrator
//! reads the views and applies the resulting bounds through
//! [`crate::DeploymentDriver`].

use std::time::Duration;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::RolloutError;

/// Reason reported while a step holds instead of swapping.
pub const HOLD_NO_SWAP: &str = "model short of GPUs; holding instead of swapping";

/// One pool's capacity as the GPU allocator sees it, in replicas.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PoolCapacity {
    pub gpus_per_replica: u32,
    /// Replicas the allocator has granted (the pool's desired count).
    pub target_replicas: u32,
    /// Granted replicas that are ready to serve.
    pub ready_replicas: u32,
    #[serde(default)]
    pub min_replicas: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_replicas: Option<u32>,
    /// Replicas the pool's own load calls for, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub demand_replicas: Option<u32>,
    /// The allocator considered this pool's latest request and refused it for
    /// lack of capacity, with no other change for it in flight. Must stay set
    /// while the refusal stands, including across unchanged re-requests.
    #[serde(default)]
    pub capacity_blocked: bool,
}

impl PoolCapacity {
    /// The pool's own demand exceeds what it has been granted.
    pub fn short(&self) -> bool {
        self.demand_replicas
            .is_some_and(|demand| demand > self.target_replicas)
    }

    fn gpus(&self, replicas: u32) -> u64 {
        u64::from(replicas) * u64::from(self.gpus_per_replica.max(1))
    }
}

/// Bound the rollout places on one pool's replica count, on top of the
/// pool's own demand. `None` (in [`crate::DeploymentDriver::set_replica_bound`])
/// releases it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ReplicaBound {
    /// Keep at least `replicas`, requested at the pool's priority (surge).
    Floor { replicas: u32 },
    /// Keep at most `replicas`; what the pool gives up goes to the other
    /// version of the same model (swap).
    Cap { replicas: u32 },
}

/// Configuration for capacity-aware canary steps.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct CapacityStepConfig {
    /// Time the allocator may refuse a step's surge for lack of capacity
    /// before the step swaps capacity from the outgoing pool.
    pub surge_timeout_ms: u64,
    /// Interval between capacity checks while securing a step.
    pub poll_interval_ms: u64,
    /// Time the model must have been continuously not short of GPUs before
    /// a step may swap capacity from the outgoing pool.
    pub swap_settle_ms: u64,
    /// While a step holds for lack of GPUs, raise the committed canary weight
    /// to the canary's ready share of the model's GPUs, never above the
    /// step's own weight. Applies only once a canary step has passed its
    /// health check; a rollback still returns all traffic to the outgoing
    /// pool. Off by default: the committed weight then stays at the last
    /// judged step, which bounds the canary's exposure.
    pub raise_weight_while_held: bool,
    /// Capacity-neutral steps: grow the replacement by at most this many
    /// replicas (`k`) above the outgoing pool's starting size `N`, and cap the
    /// outgoing pool by the same amount once each step has passed its health
    /// check. Traffic follows ready replicas: each committed weight is the
    /// replacement's share of both pools' ready replicas, so a replica of
    /// either version carries the same load. The model then never holds more
    /// than `N + k` replicas through the rollout's bounds, and never fewer
    /// than `N` ready. A rollback runs the same moves in reverse, `k`
    /// replicas at a time (see [`capacity_neutral_plan`]). Step weights come
    /// from replica shares, so `RolloutConfig::canary_weights` is ignored.
    /// `None` keeps the configured weights.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_surge_replicas: Option<u32>,
}

impl Default for CapacityStepConfig {
    fn default() -> Self {
        Self {
            surge_timeout_ms: 60_000,
            poll_interval_ms: 5_000,
            swap_settle_ms: 60_000,
            raise_weight_while_held: false,
            max_surge_replicas: None,
        }
    }
}

impl CapacityStepConfig {
    pub fn validate(&self) -> Result<(), RolloutError> {
        if self.poll_interval_ms == 0 {
            return Err(RolloutError::InvalidConfig {
                reason: "capacity.poll_interval_ms must be > 0".to_string(),
            });
        }
        if self.max_surge_replicas == Some(0) {
            return Err(RolloutError::InvalidConfig {
                reason: "capacity.max_surge_replicas must be >= 1".to_string(),
            });
        }
        Ok(())
    }
}

/// Replacement replica counts of capacity-neutral steps for an outgoing pool
/// of `replicas`, growing by at most `max_surge` per step; the last entry is
/// `replicas` (the cutover).
pub fn capacity_neutral_steps(replicas: u32, max_surge: u32) -> Vec<u32> {
    let surge = max_surge.max(1);
    let mut steps = Vec::new();
    let mut next = 0;
    while next < replicas {
        next = next.saturating_add(surge).min(replicas);
        steps.push(next);
    }
    steps
}

/// Replacement's share of the two pools' ready replicas: the weight at which
/// a replica of either version carries the same load.
pub fn ready_share(canary_ready: u32, outgoing_ready: u32) -> f64 {
    let total = canary_ready.saturating_add(outgoing_ready);
    if total == 0 {
        0.0
    } else {
        f64::from(canary_ready) / f64::from(total)
    }
}

/// One step of a capacity-neutral rollout, as planned when every replica
/// starts and stops as asked.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NeutralStep {
    /// Replacement replicas the step waits for.
    pub replicas: u32,
    /// Outgoing replicas while the step is judged.
    pub outgoing_replicas: u32,
    /// Weight committed and judged once the step's replicas are ready: the
    /// replacement's share of both pools' replicas. `1.0` for the cutover.
    pub weight: f64,
    /// Weight once the outgoing pool has been capped to `N - replicas` after
    /// the step passed, kept while the next step's replicas start.
    pub weight_after_cap: f64,
}

/// Plan of a capacity-neutral rollout of `replicas` (`N`) with a surge of
/// `max_surge` (`k`): the replacement grows by `k` per step while the
/// outgoing pool keeps what the previous step left it, so both pools together
/// hold at most `N + k`, and after each cap exactly `N`. The last entry is
/// the cutover, at weight `1.0`, once the replacement has `N`.
pub fn capacity_neutral_plan(replicas: u32, max_surge: u32) -> Vec<NeutralStep> {
    let mut outgoing = replicas;
    capacity_neutral_steps(replicas, max_surge)
        .into_iter()
        .map(|new| {
            let step = NeutralStep {
                replicas: new,
                outgoing_replicas: outgoing,
                weight: if new >= replicas {
                    1.0
                } else {
                    ready_share(new, outgoing)
                },
                weight_after_cap: ready_share(new, replicas - new),
            };
            outgoing = replicas - new;
            step
        })
        .collect()
}

/// What a step needs next, from [`CapacityStep::observe`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CapacityAction {
    /// The canary has the step's replicas ready.
    Ready,
    /// Replicas are granted or requested; keep waiting.
    Wait,
    /// Swapping capacity from the outgoing pool (bounds in the step).
    Swap,
    /// Holding instead of swapping; see the reason.
    Hold { reason: String },
}

/// Capacity state of one canary step.
#[derive(Clone, Debug, PartialEq)]
pub struct CapacityStep {
    /// Traffic share the step is for.
    pub weight: f64,
    /// Traffic share the canary already serves while the step is secured.
    pub committed_weight: f64,
    /// Model GPUs (both pools' grants) when the step started.
    pub total_gpus: u64,
    /// Canary replica floor for this step.
    pub canary_floor: u32,
    /// Outgoing replica cap while swapping.
    pub outgoing_cap: Option<u32>,
    /// Replacement's traffic share once a swap has landed, which sizes what
    /// the outgoing pool must keep for its remaining traffic.
    swap_weight: f64,
    surge_waited: Duration,
    /// How long the model has been continuously not short of GPUs.
    settled_for: Duration,
    /// The last swap decision was a hold.
    holding: bool,
}

impl CapacityStep {
    /// Starts a step from the committed traffic share `committed_weight` to
    /// `weight`.
    pub fn enter(
        weight: f64,
        committed_weight: f64,
        outgoing: &PoolCapacity,
        canary: &PoolCapacity,
    ) -> Self {
        let total_gpus =
            outgoing.gpus(outgoing.target_replicas) + canary.gpus(canary.target_replicas);
        let per_replica = f64::from(canary.gpus_per_replica.max(1));
        let wanted = (weight * total_gpus as f64 / per_replica).ceil() as u32;
        let mut floor = wanted.max(canary.min_replicas).max(1);
        if let Some(max) = canary.max_replicas {
            floor = floor.min(max);
        }
        Self {
            weight,
            committed_weight,
            total_gpus,
            canary_floor: floor,
            outgoing_cap: None,
            swap_weight: weight,
            surge_waited: Duration::ZERO,
            settled_for: Duration::ZERO,
            holding: false,
        }
    }

    /// Starts a capacity-neutral step: the replacement needs `replicas` of the
    /// model's `total_replicas` (the outgoing pool's starting size) while the
    /// outgoing pool keeps `outgoing_replicas`. The step is for the
    /// replacement's share of those replicas (`1.0` at `total_replicas`). A
    /// swap still measures against `total_replicas`, so it caps the outgoing
    /// pool to what the replacement leaves of `N`.
    pub fn enter_neutral(
        replicas: u32,
        total_replicas: u32,
        outgoing_replicas: u32,
        committed_weight: f64,
        outgoing: &PoolCapacity,
        canary: &PoolCapacity,
    ) -> Self {
        let mut floor = replicas.max(canary.min_replicas).max(1);
        if let Some(max) = canary.max_replicas {
            floor = floor.min(max);
        }
        let weight = if replicas >= total_replicas {
            1.0
        } else {
            ready_share(replicas, outgoing_replicas)
        };
        Self {
            weight,
            committed_weight,
            total_gpus: outgoing.gpus(total_replicas),
            canary_floor: floor,
            outgoing_cap: None,
            // A swap leaves the outgoing pool what the replacement leaves of N.
            swap_weight: f64::from(replicas.min(total_replicas)) / f64::from(total_replicas.max(1)),
            surge_waited: Duration::ZERO,
            settled_for: Duration::ZERO,
            holding: false,
        }
    }

    /// Seconds of capacity refusal counted toward the surge timeout.
    pub fn surge_waited(&self) -> Duration {
        self.surge_waited
    }

    /// Canary's ready GPUs as a share of the model's GPUs for this step.
    /// Traffic never outruns this: at share `s` the canary serves `s` of the
    /// load with `s` of the step's GPUs.
    pub fn ready_fraction(&self, canary: &PoolCapacity) -> f64 {
        let ready = canary.gpus(canary.ready_replicas);
        let total = self.total_gpus.max(ready);
        if total == 0 {
            0.0
        } else {
            ready as f64 / total as f64
        }
    }

    /// Advances the step by `elapsed` since the last observation.
    pub fn observe(
        &mut self,
        elapsed: Duration,
        outgoing: &PoolCapacity,
        canary: &PoolCapacity,
        surge_timeout: Duration,
        swap_settle: Duration,
    ) -> CapacityAction {
        if outgoing.short() || canary.short() {
            self.settled_for = Duration::ZERO;
        } else {
            self.settled_for += elapsed;
        }
        if canary.ready_replicas >= self.canary_floor {
            return CapacityAction::Ready;
        }
        if canary.target_replicas >= self.canary_floor {
            return CapacityAction::Wait;
        }
        if canary.capacity_blocked {
            self.surge_waited += elapsed;
        }
        if self.surge_waited < surge_timeout {
            return CapacityAction::Wait;
        }
        self.decide_swap(outgoing, canary, swap_settle)
    }

    /// Replicas the outgoing pool needs for the traffic it keeps after this
    /// step, scaled from its current demand at the committed share.
    fn outgoing_demand_after_step(&self, outgoing: &PoolCapacity) -> Option<u32> {
        let demand = outgoing.demand_replicas?;
        let kept_now = 1.0 - self.committed_weight;
        let kept_after = (1.0 - self.swap_weight).max(0.0);
        if kept_now <= 0.0 {
            return Some(0);
        }
        let needed = f64::from(demand) * (kept_after / kept_now).min(1.0);
        Some((needed - 1e-9).ceil().max(0.0) as u32)
    }

    fn hold(&mut self) -> CapacityAction {
        self.outgoing_cap = None;
        self.holding = true;
        CapacityAction::Hold {
            reason: HOLD_NO_SWAP.to_string(),
        }
    }

    fn decide_swap(
        &mut self,
        outgoing: &PoolCapacity,
        canary: &PoolCapacity,
        swap_settle: Duration,
    ) -> CapacityAction {
        if let Some(cap) = self.outgoing_cap
            && outgoing.target_replicas <= cap
        {
            // Landed: the outgoing pool's demand only falls once traffic
            // follows the moved capacity, so keep the swap.
            return CapacityAction::Swap;
        }
        let out_per = u64::from(outgoing.gpus_per_replica.max(1));
        let can_per = u64::from(canary.gpus_per_replica.max(1));
        let reserved = outgoing.gpus(outgoing.min_replicas);
        let swap_floor = (self.total_gpus.saturating_sub(reserved) / can_per) as u32;
        let floor = self
            .canary_floor
            .min(swap_floor)
            .max(canary.min_replicas)
            .max(1);
        let cap = ((self.total_gpus.saturating_sub(canary.gpus(floor)) / out_per) as u32)
            .max(outgoing.min_replicas);
        // Never decide on one sample: the model must have stayed not short
        // for the settle time. Before that, keep holding if a hold was
        // reported, else keep waiting.
        if outgoing.short() || canary.short() {
            return self.hold();
        }
        if self.settled_for < swap_settle {
            return if self.holding {
                self.hold()
            } else {
                CapacityAction::Wait
            };
        }
        // Never cap the outgoing pool below what the traffic it keeps after
        // this step needs.
        if self
            .outgoing_demand_after_step(outgoing)
            .is_some_and(|needed| cap < needed)
        {
            return self.hold();
        }
        self.holding = false;
        self.canary_floor = floor;
        self.outgoing_cap = Some(cap);
        CapacityAction::Swap
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pool(target: u32, ready: u32, demand: Option<u32>, blocked: bool) -> PoolCapacity {
        PoolCapacity {
            gpus_per_replica: 1,
            target_replicas: target,
            ready_replicas: ready,
            min_replicas: 1,
            max_replicas: None,
            demand_replicas: demand,
            capacity_blocked: blocked,
        }
    }

    const SECOND: Duration = Duration::from_secs(1);
    const SURGE: Duration = Duration::from_secs(60);
    const SETTLE: Duration = Duration::from_secs(30);

    /// Raising a held step's weight is opt-in, also when the field is absent
    /// from a stored configuration.
    #[test]
    fn raise_weight_while_held_is_off_by_default() {
        assert!(!CapacityStepConfig::default().raise_weight_while_held);
        let parsed: CapacityStepConfig =
            serde_json::from_value(serde_json::json!({"surge_timeout_ms": 1000})).unwrap();
        assert!(!parsed.raise_weight_while_held);
        assert_eq!(parsed.surge_timeout_ms, 1000);
    }

    #[test]
    fn step_floor_is_the_share_of_model_gpus() {
        let step = CapacityStep::enter(
            0.25,
            0.0,
            &pool(8, 8, Some(8), false),
            &pool(0, 0, None, false),
        );
        assert_eq!(step.total_gpus, 8);
        assert_eq!(step.canary_floor, 2);
        let mut capped = pool(0, 0, None, false);
        capped.max_replicas = Some(1);
        let step = CapacityStep::enter(0.5, 0.0, &pool(8, 8, Some(8), false), &capped);
        assert_eq!(step.canary_floor, 1);
    }

    #[test]
    fn ready_canary_completes_the_step() {
        let old = pool(8, 8, Some(8), false);
        let mut step = CapacityStep::enter(0.25, 0.0, &old, &pool(0, 0, None, false));
        assert_eq!(
            step.observe(SECOND, &old, &pool(2, 1, None, false), SURGE, SETTLE),
            CapacityAction::Wait
        );
        assert_eq!(
            step.observe(SECOND, &old, &pool(2, 2, None, false), SURGE, SETTLE),
            CapacityAction::Ready
        );
    }

    /// Fix 2: waiting for granted replicas to start, or behind other changes,
    /// never counts toward the surge timeout; only capacity refusals do.
    #[test]
    fn surge_time_counts_only_while_refused_for_capacity() {
        let old = pool(8, 8, Some(8), false);
        let mut step = CapacityStep::enter(0.25, 0.0, &old, &pool(0, 0, None, false));
        for _ in 0..600 {
            // Not blocked: queued behind other changes.
            assert_eq!(
                step.observe(SECOND, &old, &pool(0, 0, None, false), SURGE, SETTLE),
                CapacityAction::Wait
            );
        }
        assert_eq!(step.surge_waited(), Duration::ZERO);
        for _ in 0..59 {
            assert_eq!(
                step.observe(SECOND, &old, &pool(0, 0, None, true), SURGE, SETTLE),
                CapacityAction::Wait
            );
        }
        assert_eq!(
            step.observe(SECOND, &old, &pool(0, 0, None, true), SURGE, SETTLE),
            CapacityAction::Swap
        );
        assert_eq!(step.outgoing_cap, Some(6));
        assert_eq!(step.canary_floor, 2);
    }

    fn held() -> CapacityAction {
        CapacityAction::Hold {
            reason: HOLD_NO_SWAP.to_string(),
        }
    }

    /// Fix 2: a swap never caps the outgoing pool while the model is short;
    /// the step holds with a reason instead, and swaps only once demand has
    /// stayed eased for the settle time.
    #[test]
    fn swap_holds_while_the_model_is_short() {
        let short_old = pool(8, 8, Some(12), false);
        let canary = pool(0, 0, None, true);
        let mut step = CapacityStep::enter(0.25, 0.0, &short_old, &canary);
        assert_eq!(
            step.observe(SURGE, &short_old, &canary, SURGE, SETTLE),
            held()
        );
        assert_eq!(step.outgoing_cap, None);
        // Demand eases: the step keeps holding until it has stayed eased for
        // the settle time, then swaps.
        let eased = pool(8, 8, Some(6), false);
        for _ in 0..29 {
            assert_eq!(step.observe(SECOND, &eased, &canary, SURGE, SETTLE), held());
            assert_eq!(step.outgoing_cap, None);
        }
        assert_eq!(
            step.observe(SECOND, &eased, &canary, SURGE, SETTLE),
            CapacityAction::Swap
        );
        assert_eq!(step.outgoing_cap, Some(6));
    }

    /// One poll in which the outgoing pool's demand dips to its grant does
    /// not trigger a swap: the model must stay not short for the settle time.
    #[test]
    fn a_one_poll_dip_in_demand_does_not_swap() {
        let short_old = pool(8, 8, Some(12), false);
        let canary = pool(0, 0, None, true);
        let mut step = CapacityStep::enter(0.25, 0.0, &short_old, &canary);
        assert_eq!(
            step.observe(SURGE, &short_old, &canary, SURGE, SETTLE),
            held()
        );
        // At its grant the outgoing pool could give up 2 replicas and still
        // serve the 0.75 it keeps, but one such sample is not enough.
        let dip = pool(8, 8, Some(8), false);
        assert_eq!(
            step.observe(5 * SECOND, &dip, &canary, SURGE, SETTLE),
            held()
        );
        assert_eq!(step.outgoing_cap, None);
        assert_eq!(
            step.observe(5 * SECOND, &short_old, &canary, SURGE, SETTLE),
            held()
        );
        assert_eq!(step.outgoing_cap, None);
    }

    /// Even after the model has been not short for the settle time, a swap
    /// never caps the outgoing pool below the demand of the traffic it keeps
    /// after the step.
    #[test]
    fn swap_never_caps_the_outgoing_pool_below_its_remaining_demand() {
        // 5 GPUs; moving from 0.1 to 0.5 leaves the outgoing pool 2 GPUs, but
        // its demand of 4 at a 0.9 share is about 2.2 at 0.5, so 3 replicas.
        let old = pool(4, 4, Some(4), false);
        let canary = pool(1, 1, Some(1), true);
        let mut step = CapacityStep::enter(0.5, 0.1, &old, &canary);
        assert_eq!(step.observe(SURGE, &old, &canary, SURGE, SETTLE), held());
        assert_eq!(step.outgoing_cap, None);
        // With demand 3 at 0.9 the remaining traffic needs 2: the swap goes.
        let lighter = pool(4, 4, Some(3), false);
        assert_eq!(
            step.observe(SECOND, &lighter, &canary, SURGE, SETTLE),
            CapacityAction::Swap
        );
        assert_eq!(step.outgoing_cap, Some(2));
    }

    /// Without a recent shortage, a step whose settle time has not passed
    /// waits rather than reporting a hold.
    #[test]
    fn swap_waits_for_the_settle_time_without_reporting_a_hold() {
        let old = pool(8, 8, Some(8), false);
        let canary = pool(0, 0, None, true);
        let mut step = CapacityStep::enter(0.25, 0.0, &old, &canary);
        let settle = Duration::from_secs(120);
        assert_eq!(
            step.observe(SURGE, &old, &canary, SURGE, settle),
            CapacityAction::Wait
        );
        assert_eq!(
            step.observe(SURGE, &old, &canary, SURGE, settle),
            CapacityAction::Swap
        );
    }

    #[test]
    fn swap_proceeds_when_the_outgoing_pool_has_room() {
        // Outgoing pool is at its demand and not short: capping it to 6 cuts
        // below demand 8, but the model is not short, so the swap goes ahead.
        let old = pool(8, 8, Some(8), false);
        let canary = pool(0, 0, None, true);
        let mut step = CapacityStep::enter(0.25, 0.0, &old, &canary);
        assert_eq!(
            step.observe(SURGE, &old, &canary, SURGE, SETTLE),
            CapacityAction::Swap
        );
        assert_eq!(step.outgoing_cap, Some(6));
    }

    #[test]
    fn landed_swap_is_kept_when_the_model_turns_short() {
        let old = pool(8, 8, Some(8), false);
        let canary = pool(0, 0, None, true);
        let mut step = CapacityStep::enter(0.25, 0.0, &old, &canary);
        assert_eq!(
            step.observe(SURGE, &old, &canary, SURGE, SETTLE),
            CapacityAction::Swap
        );
        // The cap landed; the outgoing pool now wants more than it has.
        let landed = pool(6, 6, Some(8), false);
        assert_eq!(
            step.observe(SECOND, &landed, &canary, SURGE, SETTLE),
            CapacityAction::Swap
        );
        assert_eq!(step.outgoing_cap, Some(6));
    }

    #[test]
    fn swap_never_caps_the_outgoing_pool_below_its_minimum() {
        let mut old = pool(4, 4, Some(4), false);
        old.min_replicas = 2;
        let canary = pool(0, 0, None, true);
        let mut step = CapacityStep::enter(1.0, 0.0, &old, &canary);
        assert_eq!(step.canary_floor, 4);
        assert_eq!(
            step.observe(SURGE, &old, &canary, SURGE, SETTLE),
            CapacityAction::Swap
        );
        assert_eq!(step.canary_floor, 2);
        assert_eq!(step.outgoing_cap, Some(2));
    }

    #[test]
    fn capacity_neutral_steps_grow_by_the_surge() {
        assert_eq!(capacity_neutral_steps(16, 4), vec![4, 8, 12, 16]);
        assert_eq!(capacity_neutral_steps(5, 2), vec![2, 4, 5]);
        assert_eq!(capacity_neutral_steps(3, 8), vec![3]);
        assert_eq!(capacity_neutral_steps(0, 4), Vec::<u32>::new());
    }

    #[test]
    fn ready_share_splits_traffic_by_ready_replicas() {
        assert_eq!(ready_share(4, 16), 0.2);
        assert_eq!(ready_share(4, 12), 0.25);
        assert_eq!(ready_share(0, 16), 0.0);
        assert_eq!(ready_share(16, 0), 1.0);
        assert_eq!(ready_share(0, 0), 0.0);
    }

    fn step(replicas: u32, outgoing_replicas: u32, weight: f64, after: f64) -> NeutralStep {
        NeutralStep {
            replicas,
            outgoing_replicas,
            weight,
            weight_after_cap: after,
        }
    }

    /// Each weight is the replacement's share of both pools' replicas, so a
    /// replica of either version carries the same load: 4 of 20, then 4 of 16
    /// once the outgoing pool is capped to 12, then 8 of 20, and so on.
    #[test]
    fn capacity_neutral_plan_moves_traffic_with_replicas() {
        assert_eq!(
            capacity_neutral_plan(16, 4),
            vec![
                step(4, 16, 0.2, 0.25),
                step(8, 12, 0.4, 0.5),
                step(12, 8, 0.6, 0.75),
                step(16, 4, 1.0, 1.0),
            ]
        );
        assert_eq!(
            capacity_neutral_plan(5, 2),
            vec![
                step(2, 5, 2.0 / 7.0, 0.4),
                step(4, 3, 4.0 / 7.0, 0.8),
                step(5, 1, 1.0, 1.0),
            ]
        );
        assert_eq!(capacity_neutral_plan(3, 8), vec![step(3, 3, 1.0, 1.0)]);
    }

    /// Over any plan: at most `N + k` replicas, exactly `N` after each cap,
    /// weights never go down, and each weight gives a replica of either
    /// version the same share of the load.
    #[test]
    fn capacity_neutral_plan_invariants() {
        for n in 1..=24 {
            for k in 1..=n + 1 {
                let plan = capacity_neutral_plan(n, k);
                let mut last = 0.0;
                for s in &plan {
                    assert!(s.replicas + s.outgoing_replicas <= n + k, "{n} {k} {s:?}");
                    assert!(s.weight >= last && s.weight_after_cap >= s.weight);
                    last = s.weight_after_cap;
                    if s.replicas < n {
                        let per_new = s.weight / f64::from(s.replicas);
                        let per_old = (1.0 - s.weight) / f64::from(s.outgoing_replicas);
                        assert!((per_new - per_old).abs() < 1e-12, "{n} {k} {s:?}");
                        let per_new = s.weight_after_cap / f64::from(s.replicas);
                        let per_old = (1.0 - s.weight_after_cap) / f64::from(n - s.replicas);
                        assert!((per_new - per_old).abs() < 1e-12, "{n} {k} {s:?}");
                    }
                }
                assert_eq!(plan.last().map(|s| (s.replicas, s.weight)), Some((n, 1.0)));
            }
        }
    }

    #[test]
    fn max_surge_replicas_is_optional_and_at_least_one() {
        let parsed: CapacityStepConfig = serde_json::from_value(serde_json::json!({})).unwrap();
        assert_eq!(parsed.max_surge_replicas, None);
        let parsed: CapacityStepConfig =
            serde_json::from_value(serde_json::json!({"max_surge_replicas": 4})).unwrap();
        assert_eq!(parsed.max_surge_replicas, Some(4));
        assert!(parsed.validate().is_ok());
        let zero = CapacityStepConfig {
            max_surge_replicas: Some(0),
            ..CapacityStepConfig::default()
        };
        assert!(matches!(
            zero.validate(),
            Err(RolloutError::InvalidConfig { .. })
        ));
    }

    /// A neutral step's floor is its replica count, measured against the
    /// starting size even while the outgoing pool still holds its surge.
    #[test]
    fn neutral_step_floor_is_its_replica_count() {
        let old = pool(16, 16, Some(16), false);
        let step = CapacityStep::enter_neutral(4, 16, 16, 0.0, &old, &pool(0, 0, None, false));
        assert_eq!(step.canary_floor, 4);
        assert_eq!(step.total_gpus, 16);
        assert_eq!(step.weight, 0.2);
        let step = CapacityStep::enter_neutral(8, 16, 12, 0.25, &old, &pool(4, 4, None, false));
        assert_eq!(step.canary_floor, 8);
        assert_eq!(step.weight, 0.4);
        let step = CapacityStep::enter_neutral(16, 16, 4, 0.75, &old, &pool(12, 12, None, false));
        assert_eq!(step.weight, 1.0);
        // Blocked surge: the swap caps the outgoing pool (12 left after the
        // first step) to the rest of N.
        let old = pool(12, 12, Some(12), false);
        let mut step = CapacityStep::enter_neutral(8, 16, 12, 0.25, &old, &pool(4, 4, None, true));
        assert_eq!(
            step.observe(SURGE, &old, &pool(4, 4, None, true), SURGE, SETTLE),
            CapacityAction::Swap
        );
        assert_eq!(step.outgoing_cap, Some(8));
    }

    #[test]
    fn ready_fraction_uses_the_step_total() {
        let old = pool(8, 8, Some(8), false);
        let step = CapacityStep::enter(0.25, 0.0, &old, &pool(0, 0, None, false));
        assert!((step.ready_fraction(&pool(2, 2, None, false)) - 0.25).abs() < 1e-9);
        assert!((step.ready_fraction(&pool(2, 1, None, false)) - 0.125).abs() < 1e-9);
    }
}
