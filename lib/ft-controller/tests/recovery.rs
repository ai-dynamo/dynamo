// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The controller against a fake vLLM world over real HTTP.

mod common;

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow};
use common::{
    FakeWorld, FrontEnd, PAUSED, PEER_FAILURE, RETIRED, Running, SCALING, STORE_PORT_BASE, Status,
    Timing, file_store, ms, settings, store_host, wait_until,
};
use dynamo_ft_controller::controller::{ConfigError, Event, Outcome, Settings};
use dynamo_ft_controller::decision::StoreAddr;
use dynamo_ft_controller::engine::{ApplyError, EngineFt, HttpEngine, http_client};
use dynamo_ft_controller::protocol::{
    ApplyRequest, EngineStatus, Instruction, pause_order, round_params,
};
use dynamo_ft_controller::round::{
    FileRoundStore, MemoryRoundStore, RoundRecord, RoundStore, pause_id,
};
use serde_json::{Value, json};

fn assert_clean(fake: &FakeWorld) {
    assert_eq!(fake.violations(), Vec::<String>::new());
}

/// The test settings, with `--pause-survivors` when `pause` is set.
fn pause_settings(world: &str, pause: bool) -> Settings {
    let mut config = settings(world);
    config.policy.pause_survivors = pause;
    config
}

/// The ranks that got a pause, in order.
fn paused_ranks(fake: &FakeWorld) -> Vec<u32> {
    let mut ranks: Vec<u32> = fake.pauses().iter().map(|pause| pause.rank).collect();
    ranks.sort_unstable();
    ranks
}

fn order_ranks(fake: &FakeWorld, request_id: &str) -> Vec<u32> {
    let mut ranks: Vec<u32> = fake
        .orders()
        .iter()
        .filter(|order| order.request_id == request_id)
        .map(|order| order.rank)
        .collect();
    ranks.sort_unstable();
    ranks
}

/// When the first order of round `request_id` reached a front end.
fn first_order_at(fake: &FakeWorld, request_id: &str) -> Instant {
    fake.orders()
        .iter()
        .filter(|order| order.request_id == request_id)
        .map(|order| order.at)
        .min()
        .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_dead_rank_is_scaled_down_with_one_shared_request_id() {
    a_dead_rank_is_scaled_down(FrontEnd::Python034).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rust_front_end_a_dead_rank_is_scaled_down() {
    a_dead_rank_is_scaled_down(FrontEnd::RustPr69913).await;
}

async fn a_dead_rank_is_scaled_down(front_end: FrontEnd) {
    let fake = FakeWorld::start_as(front_end, 4, Timing::default()).await;
    let state = tempfile::tempdir().unwrap();
    let mut controller = Running::start(
        &fake,
        settings("w-scale"),
        file_store(state.path(), "w-scale"),
    );
    controller.formed().await;

    fake.engine_dies(2);
    let (rounds, recovery) = controller.recovered().await;

    assert_eq!(rounds.len(), 1);
    let round = &rounds[0];
    assert_eq!(round.instruction, Instruction::ScaleDown);
    assert_eq!(round.removed, [2]);
    assert_eq!(round.survivors, [0, 1, 3]);
    assert_eq!(round.params, json!({"removed_dp_ranks": [2]}));
    assert_eq!(round.store, None);
    assert_eq!(round.next_store_port, u32::from(STORE_PORT_BASE));
    assert!(!round.escalated);
    assert!(
        round.request_id.starts_with("w-scale-e1-r1-"),
        "{}",
        round.request_id
    );
    // Every survivor got the order exactly once, with the same request id.
    assert_eq!(fake.orders().len(), 3);
    assert_eq!(order_ranks(&fake, &round.request_id), [0, 1, 3]);

    assert_eq!(recovery.removed, [2]);
    assert_eq!(recovery.survivors, [0, 1, 3]);
    assert_eq!(recovery.rounds, 1);
    assert_eq!(recovery.request_id, round.request_id);
    let line = recovery.to_string();
    assert!(
        line.starts_with("FT_CONTROLLER_RECOVERED world=w-scale "),
        "{line}"
    );
    for field in [
        "removed=[2]",
        "detect_s=",
        "round_s=",
        "total_s=",
        "request_id=w-scale-e1-r1-",
    ] {
        assert!(line.contains(field), "{field} missing from {line}");
    }

    // The round was recorded before it was sent, and marked once it
    // recovered the world.
    let saved = FileRoundStore::new(state.path(), "w-scale")
        .last()
        .unwrap()
        .unwrap();
    assert_eq!(
        saved,
        RoundRecord {
            recovered: true,
            ..round.clone()
        }
    );

    assert_eq!(fake.members(), BTreeSet::from([0, 1, 3]));
    for rank in [0, 1, 3] {
        assert_eq!(fake.status(rank), Status::Healthy);
    }
    assert_clean(&fake);
    assert_eq!(controller.stop().await, Outcome::Stopped);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn losing_the_store_host_moves_the_store_and_later_rounds_move_it_again() {
    losing_the_store_host_moves_the_store(FrontEnd::Python034).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rust_front_end_losing_the_store_host_moves_the_store() {
    losing_the_store_host_moves_the_store(FrontEnd::RustPr69913).await;
}

async fn losing_the_store_host_moves_the_store(front_end: FrontEnd) {
    let fake = FakeWorld::start_as(front_end, 4, Timing::default()).await;
    let state = tempfile::tempdir().unwrap();
    let mut controller = Running::start(
        &fake,
        settings("w-store"),
        file_store(state.path(), "w-store"),
    );
    controller.formed().await;

    // Rank 0 hosts the store: the new store goes to the lowest survivor.
    fake.engine_dies(0);
    let (first, _) = controller.recovered().await;
    assert_eq!(first.len(), 1);
    assert_eq!(
        first[0].params,
        json!({"removed_dp_ranks": [0], "dp_master_ip": store_host(1), "dp_store_port": STORE_PORT_BASE})
    );
    assert_eq!(first[0].next_store_port, u32::from(STORE_PORT_BASE) + 1);

    // The store host survives this time, but every round after a store round
    // carries a store address again, on a new port.
    fake.engine_dies(2);
    let (second, recovery) = controller.recovered().await;
    assert_eq!(second.len(), 1);
    assert_eq!(
        second[0].store,
        Some(StoreAddr {
            host: store_host(1),
            port: STORE_PORT_BASE + 1
        })
    );
    assert_eq!(second[0].removed, [2]);
    assert_eq!(recovery.survivors, [1, 3]);
    assert_ne!(first[0].request_id, second[0].request_id);
    assert_eq!(fake.members(), BTreeSet::from([1, 3]));
    assert_clean(&fake);
    controller.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn idle_survivors_are_woken_before_the_round() {
    let fake = FakeWorld::start(4, Timing::default()).await;
    fake.set_idle(1, true);
    fake.set_idle(3, true);
    let state = tempfile::tempdir().unwrap();
    let mut controller = Running::start(
        &fake,
        settings("w-wake"),
        file_store(state.path(), "w-wake"),
    );
    controller.formed().await;

    fake.engine_dies(2);
    let (rounds, _) = controller.recovered().await;
    assert_eq!(rounds.len(), 1);
    assert_eq!(rounds[0].removed, [2]);

    let wakes = fake.wakes();
    let woken: BTreeSet<u32> = wakes.iter().map(|wake| wake.rank).collect();
    assert_eq!(
        woken,
        BTreeSet::from([1, 3]),
        "only idle survivors are woken"
    );
    let first_order = fake.orders().iter().map(|order| order.at).min().unwrap();
    assert!(
        wakes.iter().all(|wake| wake.at < first_order),
        "wakes come before the round"
    );
    assert_clean(&fake);
    controller.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn all_alive_but_unhealthy_is_retried_on_every_rank() {
    all_alive_but_unhealthy_is_retried(FrontEnd::Python034).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rust_front_end_all_alive_but_unhealthy_is_retried() {
    all_alive_but_unhealthy_is_retried(FrontEnd::RustPr69913).await;
}

async fn all_alive_but_unhealthy_is_retried(front_end: FrontEnd) {
    let fake = FakeWorld::start_as(front_end, 4, Timing::default()).await;
    let state = tempfile::tempdir().unwrap();
    let mut controller = Running::start(
        &fake,
        settings("w-retry"),
        file_store(state.path(), "w-retry"),
    );
    controller.formed().await;

    fake.transient_fault();
    let (rounds, recovery) = controller.recovered().await;
    assert_eq!(rounds.len(), 1);
    assert_eq!(rounds[0].instruction, Instruction::Retry);
    assert_eq!(rounds[0].params, json!({}));
    assert!(rounds[0].removed.is_empty());
    assert_eq!(order_ranks(&fake, &rounds[0].request_id), [0, 1, 2, 3]);
    assert_eq!(recovery.instruction, Instruction::Retry);
    assert!(recovery.to_string().contains("removed=[]"));
    assert_eq!(fake.members(), BTreeSet::from([0, 1, 2, 3]));
    assert_clean(&fake);
    controller.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_poll_between_the_202_and_the_mark_is_not_a_lost_order() {
    // The Python front end marks an order `recovering` only after its 202.
    // Behind a `BaseHTTPMiddleware` a status poll can land in between and
    // still show the rank as it was before the order. The controller waits
    // on: an order a survivor does not show yet may still start.
    let fake = FakeWorld::start_as(FrontEnd::Python034, 4, Timing::default()).await;
    fake.late_marks();
    let state = tempfile::tempdir().unwrap();
    let mut controller = Running::start(
        &fake,
        settings("w-late"),
        file_store(state.path(), "w-late"),
    );
    controller.formed().await;

    fake.engine_dies(2);
    let (rounds, recovery) = controller.recovered().await;
    assert_eq!(rounds.len(), 1);
    assert_eq!(rounds[0].removed, [2]);
    assert_eq!(order_ranks(&fake, &rounds[0].request_id), [0, 1, 3]);
    assert_eq!(recovery.rounds, 1);
    // Each survivor answered one poll between its 202 and its mark.
    assert_eq!(fake.stale_polls(), 3);
    assert_clean(&fake);
    assert_eq!(controller.stop().await, Outcome::Stopped);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_survivor_dying_mid_round_escalates() {
    let fake = FakeWorld::start(4, Timing::default()).await;
    fake.die_on_order(1);
    let state = tempfile::tempdir().unwrap();
    let controller = {
        let mut controller =
            Running::start(&fake, settings("w-mid"), file_store(state.path(), "w-mid"));
        controller.formed().await;
        controller
    };
    let escalator = controller.escalator.clone();

    fake.engine_dies(3);
    let Outcome::Escalated(reason) = controller.outcome().await else {
        panic!("expected an escalation");
    };
    assert!(reason.contains("rank 1"), "{reason}");
    // Rank 1's multi-line error stays on one line.
    assert!(!reason.contains('\n'), "{reason}");
    assert_eq!(
        *escalator.calls.lock().unwrap(),
        [("w-mid".to_string(), reason.clone())]
    );
    // One round only: the controller did not try again with a dead survivor.
    let ids: BTreeSet<String> = fake
        .orders()
        .into_iter()
        .map(|order| order.request_id)
        .collect();
    assert_eq!(ids.len(), 1);
    // The supervisor restarts the whole world, so the record says so.
    let last = FileRoundStore::new(state.path(), "w-mid")
        .last()
        .unwrap()
        .unwrap();
    assert!(last.escalated);
    assert_clean(&fake);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lost_order_is_never_followed_by_another_round() {
    let fake = FakeWorld::start(4, Timing::default()).await;
    let state = tempfile::tempdir().unwrap();
    let mut config = settings("w-lost");
    config.round_timeout = Some(Duration::from_secs(1));
    let mut controller = Running::start(&fake, config, file_store(state.path(), "w-lost"));
    controller.formed().await;
    let escalator = controller.escalator.clone();

    // Rank 3's front end answers the round's order but never takes it up.
    // Ranks 0 and 2 wait for it at check-in, time out and stay unhealthy
    // (vLLM 0.34.0). Nothing shows that rank 3's order can no longer start,
    // so no new round may follow: the round escalates when its time runs
    // out.
    fake.drop_next_order(3);
    fake.engine_dies(1);
    let Outcome::Escalated(reason) = controller.outcome().await else {
        panic!("expected an escalation");
    };
    assert!(
        reason.contains("not taken up [3]") && reason.contains("may still start"),
        "{reason}"
    );
    let ids: BTreeSet<String> = fake
        .orders()
        .into_iter()
        .map(|order| order.request_id)
        .collect();
    assert_eq!(ids.len(), 1, "{ids:?}");
    let last = FileRoundStore::new(state.path(), "w-lost")
        .last()
        .unwrap()
        .unwrap();
    assert!(ids.contains(&last.request_id), "{ids:?}");
    assert_eq!(order_ranks(&fake, &last.request_id), [0, 2, 3]);
    let lost: Vec<(u32, String)> = fake
        .orders()
        .into_iter()
        .filter(|order| order.dropped)
        .map(|order| (order.rank, order.request_id))
        .collect();
    assert_eq!(lost, [(3, last.request_id.clone())]);
    assert!(last.escalated);
    assert_eq!(escalator.calls.lock().unwrap().len(), 1);
    assert_clean(&fake);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_new_round_waits_until_a_late_order_has_failed() {
    let fake = FakeWorld::start(4, Timing::default()).await;
    let state = tempfile::tempdir().unwrap();
    let mut controller = Running::start(
        &fake,
        settings("w-late"),
        file_store(state.path(), "w-late"),
    );
    controller.formed().await;

    // Every engine faults. Rank 3's front end answers the first round's
    // order at once but takes it up only 1 s later, after ranks 0 to 2 timed
    // out at check-in (300 ms). Rank 3 then passes check-in on their stale
    // keys and waits in the group rebuild without them. vLLM 0.34.0 waits
    // there past its own recovery clock, so the round would escalate when
    // its time runs out; the fake fails the vote after `recovery_delay`
    // instead. The test checks the controller's rule: a new round only once
    // rank 3's order of the first round has failed.
    let delay = Duration::from_secs(1);
    fake.delay_next_order(3, delay);
    fake.transient_fault();
    let (rounds, recovery) = controller.recovered().await;

    assert_eq!(rounds.len(), 2);
    assert_ne!(rounds[0].request_id, rounds[1].request_id);
    for round in &rounds {
        assert_eq!(round.instruction, Instruction::Retry);
        assert_eq!(order_ranks(&fake, &round.request_id), [0, 1, 2, 3]);
    }
    let first = &rounds[0].request_id;
    let orders = fake.orders();
    let taken_up = orders
        .iter()
        .find(|order| order.rank == 3 && order.request_id == *first)
        .map(|order| order.at + delay)
        .unwrap();
    for rank in 0..3 {
        let failed = fake.failed_at(rank, first).unwrap();
        assert!(failed < taken_up, "rank {rank} failed the first round late");
    }
    let late = fake
        .failed_at(3, first)
        .expect("rank 3 never failed the first round");
    assert!(late >= taken_up);
    // No order of the second round went out before rank 3 failed the first.
    for order in orders
        .iter()
        .filter(|order| order.request_id == rounds[1].request_id)
    {
        assert!(
            order.at > late,
            "rank {} got the second round before rank 3 failed the first",
            order.rank
        );
    }
    assert_eq!(recovery.rounds, 2);
    assert_eq!(recovery.request_id, rounds[1].request_id);
    // The fake flags an order sent to a rank whose earlier order may still
    // start.
    assert_clean(&fake);
    assert_eq!(controller.stop().await, Outcome::Stopped);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_failed_store_round_rebuilds_the_store_on_a_new_port() {
    let fake = FakeWorld::start(4, Timing::default()).await;
    fake.refuse_store_port(STORE_PORT_BASE);
    let state = tempfile::tempdir().unwrap();
    let mut controller = Running::start(
        &fake,
        settings("w-port"),
        file_store(state.path(), "w-port"),
    );
    controller.formed().await;

    fake.engine_dies(0);
    let (rounds, recovery) = controller.recovered().await;
    assert_eq!(rounds.len(), 2);
    let ports: Vec<u16> = rounds
        .iter()
        .map(|round| round.store.as_ref().unwrap().port)
        .collect();
    assert_eq!(ports, [STORE_PORT_BASE, STORE_PORT_BASE + 1]);
    for round in &rounds {
        assert_eq!(round.removed, [0]);
        assert_eq!(round.store.as_ref().unwrap().host, store_host(1));
        assert_eq!(order_ranks(&fake, &round.request_id), [1, 2, 3]);
    }
    assert_ne!(rounds[0].request_id, rounds[1].request_id);
    assert_eq!(recovery.rounds, 2);
    assert_eq!(recovery.request_id, rounds[1].request_id);
    assert_clean(&fake);
    controller.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_round_budget_bounds_failed_rounds() {
    let fake = FakeWorld::start(3, Timing::default()).await;
    for port in STORE_PORT_BASE..STORE_PORT_BASE + 3 {
        fake.refuse_store_port(port);
    }
    let state = tempfile::tempdir().unwrap();
    let mut controller = Running::start(
        &fake,
        settings("w-budget"),
        file_store(state.path(), "w-budget"),
    );
    controller.formed().await;

    fake.engine_dies(0);
    let Outcome::Escalated(reason) = controller.outcome().await else {
        panic!("expected an escalation");
    };
    assert!(reason.contains("round budget of 3"), "{reason}");
    let ids: BTreeSet<String> = fake
        .orders()
        .into_iter()
        .map(|order| order.request_id)
        .collect();
    assert_eq!(ids.len(), 3);
    assert_clean(&fake);
}

/// A [`RoundStore`] whose disk is full.
struct FullDisk;

impl RoundStore for FullDisk {
    fn begin_epoch(&self) -> Result<u64> {
        Ok(1)
    }

    fn save(&self, _record: &RoundRecord) -> Result<()> {
        Err(anyhow!("no space left on device"))
    }

    fn last(&self) -> Result<Option<RoundRecord>> {
        Ok(None)
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_round_that_cannot_be_recorded_is_never_sent() {
    let fake = FakeWorld::start(3, Timing::default()).await;
    let mut controller = Running::start(&fake, settings("w-disk"), Arc::new(FullDisk));
    controller.formed().await;
    let escalator = controller.escalator.clone();

    fake.engine_dies(2);
    let Outcome::Escalated(reason) = controller.outcome().await else {
        panic!("expected an escalation");
    };
    assert!(
        reason.contains("cannot record round w-disk-e1-r1-"),
        "{reason}"
    );
    assert!(reason.contains("no space left on device"), "{reason}");
    assert!(fake.orders().is_empty(), "an unrecorded round was sent");
    assert_eq!(escalator.calls.lock().unwrap().len(), 1);
    assert_clean(&fake);
}

/// A [`RoundStore`] whose disk is slow: recording a new round takes `delay`.
/// Marking a record escalated or recovered is quick.
struct SlowDisk {
    delay: Duration,
    records: MemoryRoundStore,
}

impl SlowDisk {
    fn new(delay: Duration) -> Self {
        Self {
            delay,
            records: MemoryRoundStore::default(),
        }
    }
}

impl RoundStore for SlowDisk {
    fn begin_epoch(&self) -> Result<u64> {
        self.records.begin_epoch()
    }

    fn save(&self, record: &RoundRecord) -> Result<()> {
        if !record.escalated && !record.recovered {
            std::thread::sleep(self.delay);
        }
        self.records.save(record)
    }

    fn last(&self) -> Result<Option<RoundRecord>> {
        self.records.last()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_round_whose_time_runs_out_while_it_is_recorded_is_never_sent() {
    let fake = FakeWorld::start(3, Timing::default()).await;
    let disk = Arc::new(SlowDisk::new(ms(700)));
    let mut config = settings("w-slow");
    // Less than the save takes: the round's time runs out while it is
    // being recorded.
    config.policy.recovery_deadline = ms(600);
    let mut controller = Running::start(&fake, config, disk.clone());
    controller.formed().await;
    let escalator = controller.escalator.clone();

    fake.engine_dies(2);
    let Outcome::Escalated(reason) = controller.outcome().await else {
        panic!("expected an escalation");
    };
    assert!(reason.contains("recorded but not sent"), "{reason}");
    assert!(fake.orders().is_empty(), "a round was sent after its end");
    assert_eq!(escalator.calls.lock().unwrap().len(), 1);
    // The supervisor restarts the whole world, so the record says so.
    assert!(disk.last().unwrap().unwrap().escalated);
    assert_clean(&fake);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_round_is_timed_from_when_it_is_sent() {
    let fake = FakeWorld::start(4, Timing::default()).await;
    let save = ms(500);
    let mut controller = Running::start(&fake, settings("w-timed"), Arc::new(SlowDisk::new(save)));
    controller.formed().await;

    fake.engine_dies(2);
    let (rounds, recovery) = controller.recovered().await;
    assert_eq!(rounds.len(), 1);
    // The slow save counts before the round is sent, not in the round.
    assert!(recovery.detect >= save, "{recovery:?}");
    assert!(recovery.round < save, "{recovery:?}");
    assert_clean(&fake);
    assert_eq!(controller.stop().await, Outcome::Stopped);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_unreachable_rank_during_a_fault_escalates() {
    an_unreachable_rank_escalates(FrontEnd::Python034).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rust_front_end_an_unreachable_rank_during_a_fault_escalates() {
    an_unreachable_rank_escalates(FrontEnd::RustPr69913).await;
}

async fn an_unreachable_rank_escalates(front_end: FrontEnd) {
    // Rank 2's front end hangs (its process is gone), or answers 503 (the
    // Python front end's gate in front of a retired rank; #69913 has none).
    let gates: &[bool] = match front_end {
        FrontEnd::Python034 | FrontEnd::PythonPr65200 => &[false, true],
        FrontEnd::RustPr69913 => &[false],
    };
    for &gated in gates {
        let fake = FakeWorld::start_as(front_end, 4, Timing::default()).await;
        let state = tempfile::tempdir().unwrap();
        let config = settings("w-gone");
        let grace = config.policy.unreachable_grace;
        // Before the controller starts, so before any poll that could fail.
        let fault_at = Instant::now();
        let mut controller = Running::start(&fake, config, file_store(state.path(), "w-gone"));
        controller.formed().await;
        let escalator = controller.escalator.clone();

        // The busy survivors report the fault, but nothing proves rank 2
        // dead: no round goes out, and once rank 2 has been unreachable for
        // the grace the controller escalates.
        if gated {
            fake.answer_503(2, Some(RETIRED));
            fake.transient_fault();
        } else {
            fake.kill(2);
        }
        let Outcome::Escalated(reason) = controller.outcome().await else {
            panic!("gated={gated}: expected an escalation");
        };
        assert!(
            fault_at.elapsed() >= grace,
            "gated={gated}: escalated {:?} after the fault, before the grace",
            fault_at.elapsed()
        );
        assert!(
            reason.contains("ranks [2]") && reason.contains("cannot be proven dead"),
            "gated={gated}: {reason}"
        );
        assert!(
            !reason.contains("recovery deadline"),
            "gated={gated}: {reason}"
        );
        assert_eq!(reason.contains("HTTP 503"), gated, "{reason}");
        assert!(fake.orders().is_empty(), "gated={gated}: a round was sent");
        assert_eq!(
            *escalator.calls.lock().unwrap(),
            [("w-gone".to_string(), reason.clone())]
        );
        let recorded = FileRoundStore::new(state.path(), "w-gone").last().unwrap();
        assert!(recorded.is_none(), "gated={gated}: a round was recorded");
        assert_clean(&fake);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_unreachable_rank_with_healthy_survivors_is_not_escalated() {
    unreachable_rank_with_healthy_survivors(FrontEnd::Python034, false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pause_survivors_an_unreachable_rank_with_healthy_survivors_pauses_nobody() {
    // Lost contact is no fault report from vLLM, so --pause-survivors pauses
    // nobody: this test allows no pause, so the fake flags any.
    unreachable_rank_with_healthy_survivors(FrontEnd::PythonPr65200, true).await;
}

async fn unreachable_rank_with_healthy_survivors(front_end: FrontEnd, pause: bool) {
    let fake = FakeWorld::start_as(front_end, 4, Timing::default()).await;
    let state = tempfile::tempdir().unwrap();
    let mut config = pause_settings("w-partition", pause);
    config.policy.recovery_deadline = ms(300);
    let mut controller = Running::start(&fake, config, file_store(state.path(), "w-partition"));
    controller.formed().await;
    let escalator = controller.escalator.clone();

    // The controller loses contact with rank 2, which keeps working. No
    // survivor faults, so no recovery deadline runs and nothing escalates,
    // however long it lasts.
    let lost_at = Instant::now();
    fake.partition(2);
    // Three wakes per survivor take 100 + 200 + 400 ms: past the 400 ms
    // unreachable grace and the 300 ms recovery deadline.
    wait_until(|| [0, 1, 3].iter().all(|&rank| fake.wakes_of(rank) >= 3)).await;
    assert!(lost_at.elapsed() >= ms(700), "{:?}", lost_at.elapsed());
    for rank in [0, 1, 3] {
        let wakes = fake.wakes_of(rank);
        assert!(wakes <= 5, "rank {rank} was woken {wakes} times");
    }
    assert_eq!(fake.wakes_of(2), 0);

    // Contact is back and every rank is healthy: the fault clears.
    fake.heal(2);
    controller.cleared().await;
    assert!(fake.orders().is_empty());
    assert!(fake.pauses().is_empty());
    assert!(escalator.calls.lock().unwrap().is_empty());
    assert_clean(&fake);
    assert_eq!(controller.stop().await, Outcome::Stopped);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn idle_survivors_are_woken_when_a_rank_becomes_unreachable() {
    idle_survivors_woken_when_a_rank_becomes_unreachable(FrontEnd::Python034, false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pause_survivors_idle_survivors_are_woken_when_a_rank_becomes_unreachable() {
    // A lost rank that never reported `dead` is no pause trigger either, so
    // the survivors get the usual wakes. Once a woken survivor reports the
    // fault, that is a trigger, but rank 2 still does not answer, and that
    // keeps pausing off: a survivor whose wake has not landed yet is not
    // paused. The rule is also covered in decision.rs, by
    // `suspicion_alone_or_a_survivor_out_of_contact_only_wakes`.
    idle_survivors_woken_when_a_rank_becomes_unreachable(FrontEnd::PythonPr65200, true).await;
}

async fn idle_survivors_woken_when_a_rank_becomes_unreachable(front_end: FrontEnd, pause: bool) {
    let fake = FakeWorld::start_as(front_end, 4, Timing::default()).await;
    for rank in [0, 1, 3] {
        fake.set_idle(rank, true);
    }
    let state = tempfile::tempdir().unwrap();
    let mut config = pause_settings("w-idle-gone", pause);
    // Each step here lasts one 250 ms status timeout, as rank 2 hangs. With
    // the usual 400 ms grace, rank 2 counts as lost in the second step, and
    // once a woken survivor reports the fault that step escalates before it
    // wakes anyone: a survivor whose first poll timed out on a busy machine
    // would never be woken. 1 s leaves it two more steps.
    config.policy.unreachable_grace = ms(1000);
    let mut controller = Running::start(&fake, config, file_store(state.path(), "w-idle-gone"));
    controller.formed().await;

    // Rank 2's process dies while the world is idle. Nobody notices until
    // the controller wakes the survivors; their fault report, while rank 2
    // stays unreachable, escalates. Without the wakes nothing would happen.
    fake.kill(2);
    let Outcome::Escalated(reason) = controller.outcome().await else {
        panic!("expected an escalation");
    };
    assert!(
        reason.contains("ranks [2]") && reason.contains("cannot be proven dead"),
        "{reason}"
    );
    let woken: BTreeSet<u32> = fake.wakes().iter().map(|wake| wake.rank).collect();
    assert_eq!(woken, BTreeSet::from([0, 1, 3]));
    assert!(fake.orders().is_empty());
    assert!(fake.pauses().is_empty());
    assert_clean(&fake);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_resize_that_answers_503_on_every_rank_is_ridden_out() {
    let fake = FakeWorld::start(4, Timing::default()).await;
    let state = tempfile::tempdir().unwrap();
    let config = settings("w-resize");
    let grace = config.policy.unreachable_grace;
    let mut controller = Running::start(&fake, config, file_store(state.path(), "w-resize"));
    controller.formed().await;
    let escalator = controller.escalator.clone();

    // vLLM's resize gate answers 503 at every rank for longer than the
    // grace. That is no fault report: the controller keeps polling, wakes
    // nobody (no rank answers healthy) and acts on nothing.
    for rank in 0..4 {
        fake.answer_503(rank, Some(SCALING));
    }
    tokio::time::sleep(grace + ms(200)).await;
    // Still polling past the grace: two more polls of rank 0 mean at least
    // one whole poll-and-decide step ran after it with every gate still on.
    let past_grace = fake.polls(0);
    wait_until(|| fake.polls(0) >= past_grace + 2).await;
    assert!(fake.wakes().is_empty());
    for rank in 0..4 {
        fake.answer_503(rank, None);
    }
    controller.cleared().await;
    assert!(fake.orders().is_empty());
    assert!(escalator.calls.lock().unwrap().is_empty());
    assert_clean(&fake);
    assert_eq!(controller.stop().await, Outcome::Stopped);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_status_blip_within_the_grace_still_retries() {
    let fake = FakeWorld::start(4, Timing::default()).await;
    let state = tempfile::tempdir().unwrap();
    let mut controller = Running::start(
        &fake,
        settings("w-blip"),
        file_store(state.path(), "w-blip"),
    );
    controller.formed().await;
    let escalator = controller.escalator.clone();

    // Every engine faults while rank 2's front end answers 503 for a few
    // polls, well within the 400 ms grace. Once it answers again, unhealthy
    // like the others, the world is retried as usual.
    let polls = fake.polls(2);
    fake.answer_503(2, Some(SCALING));
    fake.transient_fault();
    wait_until(|| fake.polls(2) >= polls + 3).await;
    fake.answer_503(2, None);
    let (rounds, recovery) = controller.recovered().await;
    assert_eq!(rounds.len(), 1);
    assert_eq!(rounds[0].instruction, Instruction::Retry);
    assert_eq!(order_ranks(&fake, &rounds[0].request_id), [0, 1, 2, 3]);
    assert_eq!(recovery.survivors, [0, 1, 2, 3]);
    assert!(escalator.calls.lock().unwrap().is_empty());
    assert_clean(&fake);
    assert_eq!(controller.stop().await, Outcome::Stopped);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_store_host_that_reported_dead_then_became_unreachable_is_scaled_down() {
    let fake = FakeWorld::start(4, Timing::default()).await;
    for rank in [1, 2, 3] {
        fake.set_idle(rank, true);
    }
    let state = tempfile::tempdir().unwrap();
    let mut config = settings("w-sticky");
    // The idle survivors notice the dead peer only when woken: wake them
    // late, after rank 0 has become unreachable.
    config.policy.wake_after = ms(300);
    let mut controller = Running::start(&fake, config, file_store(state.path(), "w-sticky"));
    controller.formed().await;

    // Rank 0, the store host, reports dead (the controller decides on that
    // answer at least once), then its front end exits.
    let polls = fake.polls(0);
    fake.engine_dies(0);
    wait_until(|| fake.polls(0) >= polls + 3).await;
    fake.partition(0);
    let unreachable_at = Instant::now();
    let (rounds, recovery) = controller.recovered().await;
    // The survivors were woken, faulted and got the round only after rank 0
    // had become unreachable.
    let wakes = fake.wakes();
    assert!(!wakes.is_empty());
    assert!(wakes.iter().all(|wake| wake.at > unreachable_at));
    assert_eq!(rounds.len(), 1);
    assert_eq!(rounds[0].instruction, Instruction::ScaleDown);
    assert_eq!(rounds[0].removed, [0]);
    assert_eq!(
        rounds[0].params,
        json!({"removed_dp_ranks": [0], "dp_master_ip": store_host(1), "dp_store_port": STORE_PORT_BASE})
    );
    assert_eq!(order_ranks(&fake, &rounds[0].request_id), [1, 2, 3]);
    assert_eq!(recovery.survivors, [1, 2, 3]);
    assert_clean(&fake);
    assert_eq!(controller.stop().await, Outcome::Stopped);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn without_fault_tolerance_routes_the_controller_never_forms() {
    // Ranks started without --enable-fault-tolerance answer 404 on the
    // fault-tolerance routes, in both front ends (with different bodies,
    // which the controller does not read). That is no status, so the
    // controller never forms and never acts, even on a dead engine.
    for front_end in [FrontEnd::Python034, FrontEnd::RustPr69913] {
        let fake = FakeWorld::start_as(front_end, 2, Timing::default()).await;
        fake.disable_ft();
        let state = tempfile::tempdir().unwrap();
        let mut controller = Running::start(
            &fake,
            settings("w-no-ft"),
            file_store(state.path(), "w-no-ft"),
        );
        fake.engine_dies(1);
        for _ in 0..2 {
            let silent = controller
                .next_matching(|event| match event {
                    Event::StillForming { silent, .. } => Some(silent),
                    Event::Formed => panic!("{front_end:?}: formed without the routes"),
                    _ => None,
                })
                .await;
            assert_eq!(silent, [0, 1], "{front_end:?}");
        }
        assert_eq!(controller.stop().await, Outcome::Stopped, "{front_end:?}");
        assert!(fake.orders().is_empty(), "{front_end:?}");
        assert!(fake.wakes().is_empty(), "{front_end:?}");
        assert_clean(&fake);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn each_front_end_refuses_malformed_orders_in_its_own_words() {
    // Which orders each front end accepts, and what the controller's HTTP
    // client reports for a refusal. The controller never sends a malformed
    // order. It sends `pause` only with --pause-survivors: vLLM main with
    // vllm#65200 takes it, vLLM 0.34.0 and #69913 refuse it.
    for front_end in [
        FrontEnd::Python034,
        FrontEnd::RustPr69913,
        FrontEnd::PythonPr65200,
    ] {
        let fake = FakeWorld::start_as(front_end, 1, Timing::default()).await;
        // A refused pause is then no mistake: the controller may try.
        fake.expect_pauses();
        // These calls check answers, not timing, and one that fails ends the
        // test, so they get far longer than the controller's 250 ms.
        let client = http_client().unwrap();
        let url = fake.url(0).parse().unwrap();
        let patient = Duration::from_secs(5);
        let engine = HttpEngine::new(client.clone(), &url, patient, patient).unwrap();
        let (kind, checks_abort, knows_pause) = match front_end {
            FrontEnd::Python034 => ("Bad Request", false, false),
            FrontEnd::RustPr69913 => ("BadRequestError", true, false),
            FrontEnd::PythonPr65200 => ("Bad Request", true, true),
        };
        let refusal = |message: &str| {
            let error = json!({"message": message, "type": kind, "param": null, "code": 400});
            json!({"error": error})
        };
        let retry = |request_id: &str, params: Value| ApplyRequest {
            instruction: Instruction::Retry.into(),
            params,
            request_id: request_id.to_string(),
        };

        // The retry that `--retry-abort` makes passes both.
        let params = round_params(Instruction::Retry, &[], None, true);
        engine.apply(&retry("abort-true", params)).await.unwrap();

        // vLLM 0.34.0 is the only front end that takes a non-boolean
        // `abort`: #69913 refuses it, and so does vLLM main, as vLLM 0.35.0
        // does (`entrypoints/serve/fault_tolerance/api_router.py:32-33`).
        match engine
            .apply(&retry("abort-yes", json!({"abort": "yes"})))
            .await
        {
            Ok(()) => assert!(!checks_abort, "{front_end:?}"),
            Err(ApplyError::Refused { status: 400, body }) => {
                assert!(checks_abort, "{front_end:?}: {body}");
                let body: Value = serde_json::from_str(&body).unwrap();
                assert_eq!(body, refusal("'abort' must be a boolean."));
            }
            Err(error) => panic!("{front_end:?}: {error}"),
        }

        let pause = json!({"instruction": "pause", "params": {}, "request_id": "pause"});
        let response = client
            .post(format!("{}/v1/fault_tolerance/apply", fake.url(0)))
            .json(&pause)
            .send()
            .await
            .unwrap();
        if knows_pause {
            assert_eq!(response.status(), 202, "{front_end:?}");
        } else {
            assert_eq!(response.status(), 400, "{front_end:?}");
            let body: Value = response.json().await.unwrap();
            assert_eq!(body, refusal("Invalid instruction: 'pause'."));
        }
        // A pause is no order, taken or not.
        let pauses = fake.pauses();
        assert_eq!(pauses.len(), 1, "{front_end:?}");
        assert_eq!(pauses[0].refused, !knows_pause, "{front_end:?}");

        let taken: Vec<String> = fake
            .orders()
            .into_iter()
            .map(|order| order.request_id)
            .collect();
        // The fake records each malformed order it refuses as a mistake, and
        // a pause taken in a world where nothing has faulted.
        let mut expected = Vec::new();
        if checks_abort {
            assert_eq!(taken, ["abort-true"]);
            expected.push("refused as malformed");
        } else {
            assert_eq!(taken, ["abort-true", "abort-yes"]);
        }
        if knows_pause {
            expected.push("no front end has reported a fault");
        }
        let violations = fake.violations();
        assert_eq!(
            violations.len(),
            expected.len(),
            "{front_end:?}: {violations:?}"
        );
        for (violation, expected) in violations.iter().zip(expected) {
            assert!(
                violation.contains(expected),
                "{front_end:?}: {violations:?}"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_dead_answer_in_the_poll_that_completes_formation_is_not_lost() {
    // Rank 2 is dead before the controller starts. Its front end answers
    // `dead` to the poll that completes formation, then exits.
    let fake = FakeWorld::start(4, Timing::default()).await;
    fake.front_end_exits_after_dead(2);
    fake.engine_dies(2);
    let state = tempfile::tempdir().unwrap();
    let mut controller = Running::start(
        &fake,
        settings("w-formed-dead"),
        file_store(state.path(), "w-formed-dead"),
    );
    controller.formed().await;

    // The controller decided on that poll, so rank 2 counts as dead and is
    // scaled down, not escalated as unreachable.
    let (rounds, recovery) = controller.recovered().await;
    assert_eq!(fake.polls(2), 1, "rank 2 answered more than once");
    assert_eq!(rounds.len(), 1);
    assert_eq!(rounds[0].instruction, Instruction::ScaleDown);
    assert_eq!(rounds[0].removed, [2]);
    assert_eq!(order_ranks(&fake, &rounds[0].request_id), [0, 1, 3]);
    assert_eq!(recovery.survivors, [0, 1, 3]);
    assert!(controller.escalator.calls.lock().unwrap().is_empty());
    assert_clean(&fake);
    assert_eq!(controller.stop().await, Outcome::Stopped);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ranks_that_never_answer_keep_reminding_while_forming() {
    let fake = FakeWorld::start(3, Timing::default()).await;
    fake.partition(2);
    let state = tempfile::tempdir().unwrap();
    let mut controller = Running::start(
        &fake,
        settings("w-forming"),
        file_store(state.path(), "w-forming"),
    );

    // remind_every is 200 ms in the tests.
    for _ in 0..2 {
        let (silent, waited) = controller
            .next_matching(|event| match event {
                Event::StillForming { silent, waited } => Some((silent, waited)),
                Event::Formed => panic!("formed without rank 2"),
                _ => None,
            })
            .await;
        assert_eq!(silent, [2]);
        assert!(waited >= ms(200), "{waited:?}");
    }
    fake.heal(2);
    controller.formed().await;
    assert_eq!(controller.stop().await, Outcome::Stopped);
}

/// The last round of an earlier controller of `world` (ranks 0 to 2): a
/// scale_down of rank 2, which no controller saw recover.
fn removed_rank_2(world: &str) -> RoundRecord {
    RoundRecord {
        world: world.to_string(),
        epoch: 4,
        seq: 1,
        request_id: format!("{world}-e4-r1-0000abcd"),
        instruction: Instruction::ScaleDown,
        params: json!({"removed_dp_ranks": [2]}),
        removed: vec![2],
        survivors: vec![0, 1],
        store: None,
        sent_at: "2026-11-25T10:00:00.000Z".to_string(),
        not_after: "2026-11-25T10:01:50.000Z".to_string(),
        next_store_port: u32::from(STORE_PORT_BASE),
        escalated: false,
        recovered: false,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_rank_the_last_round_removed_is_refused_at_start() {
    let fake = FakeWorld::start(3, Timing::default()).await;
    let state = tempfile::tempdir().unwrap();
    let rounds = FileRoundStore::new(state.path(), "w-stale");
    // The world kept running without rank 2 after this round.
    let mut record = removed_rank_2("w-stale");
    rounds.save(&record).unwrap();

    let refused = Running::start(
        &fake,
        settings("w-stale"),
        file_store(state.path(), "w-stale"),
    )
    .result()
    .await
    .unwrap_err();
    assert!(refused.is::<ConfigError>(), "{refused:#}");
    let message = refused.to_string();
    assert!(
        message.contains("[2]") && message.contains("w-stale-e4-r1-0000abcd"),
        "{message}"
    );
    // The record is written before the orders go out, so the round may never
    // have been sent.
    assert!(
        message.contains("(recorded 2026-11-25T10:00:00.000Z)"),
        "{message}"
    );
    assert!(
        message.contains("if that round never recovered the world, restart the whole world"),
        "{message}"
    );
    assert_eq!(fake.polls(0), 0, "a refused controller polls nothing");
    assert!(!state.path().join("w-stale.epoch.json").exists());

    // After an escalation the supervisor restarts the whole world, so every
    // rank is a member again.
    record.escalated = true;
    rounds.save(&record).unwrap();
    let mut controller = Running::start(
        &fake,
        settings("w-stale"),
        file_store(state.path(), "w-stale"),
    );
    controller.formed().await;
    assert_eq!(controller.stop().await, Outcome::Stopped);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_survivor_left_out_of_the_ranks_is_refused_at_start() {
    let fake = FakeWorld::start(4, Timing::default()).await;
    let state = tempfile::tempdir().unwrap();
    let rounds = FileRoundStore::new(state.path(), "w-short");
    // The world kept running with ranks 0, 1 and 2 after a round that
    // removed rank 3.
    let mut record = RoundRecord {
        params: json!({"removed_dp_ranks": [3]}),
        removed: vec![3],
        survivors: vec![0, 1, 2],
        recovered: true,
        ..removed_rank_2("w-short")
    };
    rounds.save(&record).unwrap();

    // Rank 2 is left out: no round would reach it, and vLLM's check-in waits
    // for it, so no round could recover the world.
    let refused = Running::start_ranks(
        &fake,
        [0, 1],
        settings("w-short"),
        file_store(state.path(), "w-short"),
    )
    .result()
    .await
    .unwrap_err();
    assert!(refused.is::<ConfigError>(), "{refused:#}");
    let message = refused.to_string();
    assert!(
        message.contains("leaves out members [2]") && !message.contains("lists ranks"),
        "{message}"
    );
    assert!(
        message.contains("w-short-e4-r1-0000abcd") && message.contains("survivors [0, 1, 2]"),
        "{message}"
    );
    // A listed rank that is no survivor and a survivor left out are named
    // together.
    let refused = Running::start_ranks(
        &fake,
        [0, 1, 3],
        settings("w-short"),
        file_store(state.path(), "w-short"),
    )
    .result()
    .await
    .unwrap_err();
    assert!(refused.is::<ConfigError>(), "{refused:#}");
    let message = refused.to_string();
    assert!(
        message.contains("lists ranks [3]") && message.contains("leaves out members [2]"),
        "{message}"
    );
    assert!((0..4).all(|rank| fake.polls(rank) == 0));
    assert!(fake.orders().is_empty());
    assert!(fake.wakes().is_empty());
    assert!(!state.path().join("w-short.epoch.json").exists());

    // After an escalation the supervisor restarts the whole world, so any
    // --rank list is accepted.
    record.escalated = true;
    rounds.save(&record).unwrap();
    let mut controller = Running::start_ranks(
        &fake,
        [0, 1],
        settings("w-short"),
        file_store(state.path(), "w-short"),
    );
    controller.formed().await;
    assert_eq!(controller.stop().await, Outcome::Stopped);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_restart_after_an_unconfirmed_removal_escalates_instead_of_sending_a_round() {
    restart_after_an_unconfirmed_removal(false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pause_survivors_a_restart_after_an_unconfirmed_removal_wakes_instead_of_pausing() {
    // Idle rank 0 is still healthy: it is woken, never paused, since no
    // round can follow.
    restart_after_an_unconfirmed_removal(true).await;
}

async fn restart_after_an_unconfirmed_removal(pause: bool) {
    // The last controller recorded a scale_down of rank 2 and stopped before
    // any order went out: the engines still count rank 2 as a member, and
    // the survivors still wait for a round.
    let front_end = if pause {
        FrontEnd::PythonPr65200
    } else {
        FrontEnd::Python034
    };
    let fake = FakeWorld::start_as(front_end, 3, Timing::default()).await;
    fake.set_idle(0, pause);
    fake.engine_dies(2);
    let faulted: &[u32] = if pause { &[1] } else { &[0, 1] };
    wait_until(|| {
        faulted
            .iter()
            .all(|&rank| fake.status(rank) == Status::Unhealthy)
    })
    .await;
    let state = tempfile::tempdir().unwrap();
    let rounds = FileRoundStore::new(state.path(), "w-unsent");
    rounds.save(&removed_rank_2("w-unsent")).unwrap();

    // The restarted controller lists the recorded survivors only. A retry to
    // them could not pass vLLM's check-in without rank 2, round after round.
    let controller = Running::start_ranks(
        &fake,
        [0, 1],
        pause_settings("w-unsent", pause),
        file_store(state.path(), "w-unsent"),
    );
    let escalator = controller.escalator.clone();
    let Outcome::Escalated(reason) = controller.outcome().await else {
        panic!("expected an escalation");
    };
    assert!(
        reason.contains("w-unsent-e4-r1-0000abcd") && reason.contains("may not have been applied"),
        "{reason}"
    );
    assert!(fake.orders().is_empty(), "a round was sent");
    assert!(fake.pauses().is_empty(), "a pause was sent");
    if pause {
        assert!(fake.wakes_of(0) >= 1, "rank 0 was not woken");
    }
    assert_eq!(escalator.calls.lock().unwrap().len(), 1);
    // The supervisor restarts the whole world, so the next controller may
    // list every rank again.
    assert!(rounds.last().unwrap().unwrap().escalated);
    assert_clean(&fake);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_restart_after_a_recovered_removal_sends_rounds_as_usual() {
    let fake = FakeWorld::start(4, Timing::default()).await;
    let state = tempfile::tempdir().unwrap();
    let mut first = Running::start(
        &fake,
        settings("w-confirmed"),
        file_store(state.path(), "w-confirmed"),
    );
    first.formed().await;
    fake.engine_dies(3);
    first.recovered().await;
    // The record says that the round recovered the world.
    let record = FileRoundStore::new(state.path(), "w-confirmed")
        .last()
        .unwrap()
        .unwrap();
    assert_eq!(record.removed, [3]);
    assert!(record.recovered);
    assert_eq!(first.stop().await, Outcome::Stopped);

    // A fault strikes while no controller runs. The restarted controller
    // never sees every rank healthy, but it trusts the record and retries.
    fake.transient_fault();
    wait_until(|| (0..3).all(|rank| fake.status(rank) == Status::Unhealthy)).await;
    let mut second = Running::start(
        &fake,
        settings("w-confirmed"),
        file_store(state.path(), "w-confirmed"),
    );
    let (rounds, recovery) = second.recovered().await;
    assert_eq!(rounds.len(), 1);
    assert_eq!(rounds[0].instruction, Instruction::Retry);
    assert_eq!(order_ranks(&fake, &rounds[0].request_id), [0, 1, 2]);
    assert_eq!(recovery.survivors, [0, 1, 2]);
    assert!(second.escalator.calls.lock().unwrap().is_empty());
    assert_clean(&fake);
    assert_eq!(second.stop().await, Outcome::Stopped);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_removal_a_restarted_controller_confirms_is_recorded() {
    let fake = FakeWorld::start(3, Timing::default()).await;
    let state = tempfile::tempdir().unwrap();
    let rounds = FileRoundStore::new(state.path(), "w-mark");
    let mut first = Running::start(
        &fake,
        settings("w-mark"),
        file_store(state.path(), "w-mark"),
    );
    first.formed().await;
    fake.engine_dies(2);
    first.recovered().await;
    assert_eq!(first.stop().await, Outcome::Stopped);
    // That controller stopped before it could record that its scale_down of
    // rank 2 recovered the world.
    let mut record = rounds.last().unwrap().unwrap();
    assert_eq!(record.removed, [2]);
    record.recovered = false;
    rounds.save(&record).unwrap();

    // A dry run that sees every rank healthy writes nothing.
    let mut config = settings("w-mark");
    config.dry_run = true;
    let mut dry = Running::start(&fake, config, file_store(state.path(), "w-mark"));
    dry.formed().await;
    assert_eq!(dry.stop().await, Outcome::Stopped);
    assert_eq!(rounds.last().unwrap(), Some(record.clone()));

    // A controller that sees every rank healthy records that the round took
    // effect.
    let mut second = Running::start(
        &fake,
        settings("w-mark"),
        file_store(state.path(), "w-mark"),
    );
    second.formed().await;
    assert_eq!(second.stop().await, Outcome::Stopped);
    assert_eq!(
        rounds.last().unwrap(),
        Some(RoundRecord {
            recovered: true,
            ..record
        })
    );

    // A fault strikes while no controller runs. The next controller never
    // sees every rank healthy, but it trusts the record and retries.
    fake.transient_fault();
    wait_until(|| {
        [0, 1]
            .iter()
            .all(|&rank| fake.status(rank) == Status::Unhealthy)
    })
    .await;
    let mut third = Running::start(
        &fake,
        settings("w-mark"),
        file_store(state.path(), "w-mark"),
    );
    let (sent, recovery) = third.recovered().await;
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].instruction, Instruction::Retry);
    assert_eq!(order_ranks(&fake, &sent[0].request_id), [0, 1]);
    assert_eq!(recovery.survivors, [0, 1]);
    assert!(third.escalator.calls.lock().unwrap().is_empty());
    assert_clean(&fake);
    assert_eq!(third.stop().await, Outcome::Stopped);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dry_run_sends_nothing_writes_nothing_and_keeps_watching() {
    for (front_end, idle, pause) in [
        (FrontEnd::Python034, false, false),
        (FrontEnd::Python034, true, false),
        (FrontEnd::PythonPr65200, true, true),
    ] {
        let case = format!("{front_end:?} idle={idle} pause={pause}");
        let fake = FakeWorld::start_as(front_end, 4, Timing::default()).await;
        fake.set_idle(1, idle);
        let parent = tempfile::tempdir().unwrap();
        let state = parent.path().join("state");
        let mut config = pause_settings("w-dry", pause);
        config.dry_run = true;
        config.policy.recovery_deadline = ms(600);
        let mut controller = Running::start_patient(&fake, config, file_store(&state, "w-dry"));
        controller.formed().await;
        let escalator = controller.escalator.clone();
        // A dry run records the pauses it would send, so it reports at most
        // 3 per rank and incident, as a real run sends; without that record
        // it would report one on every poll.
        let check_pauses = |paused: &[u32]| {
            if pause {
                assert!(
                    (1..=3).contains(&paused.len()) && paused.iter().all(|&rank| rank == 1),
                    "{case}: {paused:?}"
                );
            } else {
                assert!(paused.is_empty(), "{case}: {paused:?}");
            }
        };

        // Busy survivors make the controller decide a round; an idle one
        // makes it decide a wake, or a pause with --pause-survivors. Either
        // way nothing goes out, and where it would escalate it says so and
        // goes on. The rank dies between two rounds of status polls: a round
        // that saw a busy survivor still healthy next to the dead rank would
        // pause that survivor too.
        fake.engine_dies_between_polls(3).await;
        let (reason, paused) = controller.would_escalate().await;
        // A dry run sends no pause, so no pause deadline applies.
        assert!(
            reason.contains("recovery deadline") && !reason.contains("pause deadline"),
            "{case}: {reason}"
        );
        check_pauses(&paused);

        // The supervisor restarts the world; the dry run watches it again.
        fake.restart_world();
        controller.cleared().await;
        fake.engine_dies_between_polls(2).await;
        let (again, paused) = controller.would_escalate().await;
        assert!(
            again.contains("recovery deadline") && !again.contains("pause deadline"),
            "{case}: {again}"
        );
        check_pauses(&paused);

        assert_eq!(controller.stop().await, Outcome::Stopped);
        assert!(fake.orders().is_empty(), "{case}");
        assert!(fake.wakes().is_empty(), "{case}");
        assert!(fake.pauses().is_empty(), "{case}");
        assert!(escalator.calls.lock().unwrap().is_empty(), "{case}");
        assert!(!state.exists(), "dry run created the state directory");
        assert_clean(&fake);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn request_ids_never_repeat_across_incidents_and_restarts() {
    request_ids_never_repeat(false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pause_survivors_request_ids_never_repeat_across_incidents_and_restarts() {
    // Pauses have their own counter, so they never use up round numbers,
    // and no id is sent twice.
    request_ids_never_repeat(true).await;
}

async fn request_ids_never_repeat(pause: bool) {
    let front_end = if pause {
        FrontEnd::PythonPr65200
    } else {
        FrontEnd::Python034
    };
    let fake = FakeWorld::start_as(front_end, 4, Timing::default()).await;
    if pause {
        fake.expect_pauses();
        fake.set_idle(1, true);
    }
    let state = tempfile::tempdir().unwrap();
    let mut ids = Vec::new();

    let mut first = Running::start_patient(
        &fake,
        pause_settings("w-ids", pause),
        file_store(state.path(), "w-ids"),
    );
    first.formed().await;
    // Each fault starts between two rounds of status polls, so only idle
    // rank 1 is ever paused (see `FakeWorld::between_polls`).
    fake.engine_dies_between_polls(3).await;
    ids.push(first.recovered().await.1.request_id);
    fake.transient_fault_between_polls().await;
    ids.push(first.recovered().await.1.request_id);
    assert_eq!(first.stop().await, Outcome::Stopped);

    // A restarted controller (same state directory) starts a new epoch.
    let mut second = Running::start_patient(
        &fake,
        pause_settings("w-ids", pause),
        file_store(state.path(), "w-ids"),
    );
    second.formed().await;
    fake.transient_fault_between_polls().await;
    ids.push(second.recovered().await.1.request_id);
    second.stop().await;

    for (id, prefix) in ids
        .iter()
        .zip(["w-ids-e1-r1-", "w-ids-e1-r2-", "w-ids-e2-r1-"])
    {
        assert!(id.starts_with(prefix), "{id} should start with {prefix}");
    }
    let unique: BTreeSet<&String> = ids.iter().collect();
    assert_eq!(unique.len(), ids.len(), "{ids:?}");
    let pauses = fake.pauses();
    if pause {
        // Idle rank 1 was paused once in each incident.
        assert_eq!(pauses.len(), 3, "{pauses:?}");
        let prefixes = ["w-ids-e1-p1-", "w-ids-e1-p2-", "w-ids-e2-p1-"];
        for (sent, prefix) in pauses.iter().zip(prefixes) {
            assert_eq!(sent.rank, 1, "{sent:?}");
            assert!(
                sent.request_id.starts_with(prefix),
                "{} should start with {prefix}",
                sent.request_id
            );
        }
    } else {
        assert!(pauses.is_empty(), "{pauses:?}");
    }
    // The fake also checks every order and pause for a reused id.
    assert_clean(&fake);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_idle_world_is_paused_and_recovers_without_the_backend_timeout() {
    // A woken idle survivor meets the dead peer in its next step, which
    // hangs until the collective timeout (vLLM's
    // --cpu-distributed-timeout-seconds; 2 s here). A paused one stops at
    // once and is ready for a round.
    let timing = Timing {
        wake_hang: Duration::from_secs(2),
        ..Timing::default()
    };
    for pause in [true, false] {
        let fake = FakeWorld::start_as(FrontEnd::PythonPr65200, 4, timing).await;
        if pause {
            fake.expect_pauses();
        }
        for rank in [0, 1, 3] {
            fake.set_idle(rank, true);
        }
        let state = tempfile::tempdir().unwrap();
        let mut controller = Running::start_patient(
            &fake,
            pause_settings("w-pause", pause),
            file_store(state.path(), "w-pause"),
        );
        controller.formed().await;

        fake.engine_dies(2);
        if pause {
            // The controller reports the batch of pauses it sent.
            let paused = controller
                .next_matching(|event| match event {
                    Event::Paused(ranks) => Some(ranks),
                    _ => None,
                })
                .await;
            assert_eq!(paused, [0, 1, 3]);
        }
        let (rounds, recovery) = controller.recovered().await;
        assert_eq!(rounds.len(), 1, "pause={pause}");
        assert_eq!(rounds[0].removed, [2], "pause={pause}");
        assert_eq!(
            order_ranks(&fake, &rounds[0].request_id),
            [0, 1, 3],
            "pause={pause}"
        );
        if pause {
            // One pause per survivor, all in one batch with one request id,
            // all taken and all before the round; no survivor was woken.
            let pauses = fake.pauses();
            assert_eq!(paused_ranks(&fake), [0, 1, 3]);
            let ids: BTreeSet<&str> = pauses.iter().map(|sent| sent.request_id.as_str()).collect();
            assert_eq!(ids.len(), 1, "{ids:?}");
            assert!(
                pauses[0].request_id.starts_with("w-pause-e1-p1-"),
                "{}",
                pauses[0].request_id
            );
            assert!(
                pauses.iter().all(|sent| sent.took && !sent.refused),
                "{pauses:?}"
            );
            let first_order = fake.orders().iter().map(|order| order.at).min().unwrap();
            assert!(pauses.iter().all(|sent| sent.at < first_order));
            assert!(fake.wakes().is_empty(), "{:?}", fake.wakes());
            for rank in [0, 1, 3] {
                assert_eq!(fake.fault_info(rank), PAUSED, "rank {rank}");
            }
            assert!(recovery.total < timing.wake_hang, "{recovery:?}");
        } else {
            assert!(fake.pauses().is_empty());
            assert!(recovery.total >= timing.wake_hang, "{recovery:?}");
        }
        assert_clean(&fake);
        assert_eq!(controller.stop().await, Outcome::Stopped);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn front_ends_that_refuse_pause_get_wakes_instead() {
    // vLLM 0.34.0 and 0.35.0 and #69913 refuse `pause` with HTTP 400; so
    // does rank 3 of a world of mixed versions. A rank that refused is woken
    // instead. After the first refusal no rank gets a pause for the rest of
    // the run: a round waits for every survivor, so pausing only some of
    // them would only start their recovery clocks early.
    for (front_end, refusing) in [
        (FrontEnd::Python034, [0, 1, 3].as_slice()),
        (FrontEnd::RustPr69913, [0, 1, 3].as_slice()),
        (FrontEnd::PythonPr65200, [3].as_slice()),
    ] {
        let fake = FakeWorld::start_as(front_end, 4, Timing::default()).await;
        fake.expect_pauses();
        fake.refuse_pause(3);
        for rank in [0, 1, 3] {
            fake.set_idle(rank, true);
        }
        let state = tempfile::tempdir().unwrap();
        let mut controller = Running::start_patient(
            &fake,
            pause_settings("w-old", true),
            file_store(state.path(), "w-old"),
        );
        controller.formed().await;

        fake.engine_dies(2);
        let (rounds, _) = controller.recovered().await;
        assert_eq!(rounds.len(), 1, "{front_end:?}");
        assert_eq!(rounds[0].removed, [2], "{front_end:?}");
        // Each survivor got one pause, in one batch.
        assert_eq!(paused_ranks(&fake), [0, 1, 3], "{front_end:?}");
        let wakes = fake.wakes();
        for pause in fake.pauses() {
            let refused = refusing.contains(&pause.rank);
            assert_eq!(pause.refused, refused, "{front_end:?}: {pause:?}");
            assert_eq!(pause.took, !refused, "{front_end:?}: {pause:?}");
            let woken: Vec<Instant> = wakes
                .iter()
                .filter(|wake| wake.rank == pause.rank)
                .map(|wake| wake.at)
                .collect();
            if refused {
                assert!(
                    !woken.is_empty() && woken.iter().all(|&at| at > pause.at),
                    "{front_end:?}: rank {} was not woken after its refusal",
                    pause.rank
                );
            } else {
                assert!(
                    woken.is_empty(),
                    "{front_end:?}: rank {} took the pause but was woken",
                    pause.rank
                );
            }
        }

        // The next incident gets no pause at all, only wakes.
        fake.engine_dies(1);
        let (rounds, _) = controller.recovered().await;
        assert_eq!(rounds.len(), 1, "{front_end:?}");
        assert_eq!(rounds[0].removed, [1], "{front_end:?}");
        assert_eq!(
            fake.pauses().len(),
            3,
            "{front_end:?}: a pause after a refusal"
        );
        assert_clean(&fake);
        assert_eq!(controller.stop().await, Outcome::Stopped);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_pause_that_does_not_take_is_sent_again_then_the_rank_is_woken() {
    // Rank 3's front end answers every pause with 202, but its engine never
    // pauses, and vLLM records nothing that would tell. A rank still healthy
    // `wake_after` after a pause gets another one, up to 3, and is then
    // woken.
    let fake = FakeWorld::start_as(FrontEnd::PythonPr65200, 4, Timing::default()).await;
    fake.expect_pauses();
    for rank in [0, 1, 3] {
        fake.set_idle(rank, true);
    }
    fake.ignore_pauses(3);
    let state = tempfile::tempdir().unwrap();
    let mut controller = Running::start_patient(
        &fake,
        pause_settings("w-ignored", true),
        file_store(state.path(), "w-ignored"),
    );
    controller.formed().await;

    fake.engine_dies(2);
    let (rounds, _) = controller.recovered().await;
    assert_eq!(rounds.len(), 1);
    assert_eq!(rounds[0].removed, [2]);
    assert_eq!(order_ranks(&fake, &rounds[0].request_id), [0, 1, 3]);

    let ignored = fake.pauses_of(3);
    assert_eq!(ignored.len(), 3, "{ignored:?}");
    let ids: BTreeSet<&str> = ignored
        .iter()
        .map(|pause| pause.request_id.as_str())
        .collect();
    assert_eq!(ids.len(), 3, "{ids:?}");
    assert!(
        ignored.iter().all(|pause| !pause.took && !pause.refused),
        "{ignored:?}"
    );
    let last_pause = ignored.iter().map(|pause| pause.at).max().unwrap();
    let woken: Vec<Instant> = fake
        .wakes()
        .iter()
        .filter(|wake| wake.rank == 3)
        .map(|wake| wake.at)
        .collect();
    assert!(
        !woken.is_empty() && woken.iter().all(|&at| at > last_pause),
        "rank 3 was not woken after its last pause"
    );
    for rank in [0, 1] {
        let pauses = fake.pauses_of(rank);
        assert_eq!(pauses.len(), 1, "rank {rank}: {pauses:?}");
        assert!(pauses[0].took, "rank {rank}: {pauses:?}");
        assert_eq!(fake.wakes_of(rank), 0, "rank {rank} was woken");
    }
    assert_clean(&fake);
    assert_eq!(controller.stop().await, Outcome::Stopped);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_pause_answered_with_429_is_sent_again_and_pauses_stay_on() {
    // A gateway in front of rank 3 answers its first pause with HTTP 429,
    // so that pause never arrives. Only a 400 means that a front end does
    // not know `pause`; any other answer counts as a pause that may not
    // have arrived. So rank 3 gets another pause `wake_after` later and no
    // wake, and the next incident is paused too.
    let fake = FakeWorld::start_as(FrontEnd::PythonPr65200, 4, Timing::default()).await;
    fake.expect_pauses();
    for rank in [0, 1, 3] {
        fake.set_idle(rank, true);
    }
    fake.answer_next_pause_with(3, 429);
    let mut config = pause_settings("w-429", true);
    // The gap checked below runs from when the fake got each pause, so a
    // first pause held up on a busy machine shortens it: leave far more
    // room than such a delay.
    config.policy.wake_after = Duration::from_secs(1);
    let wake_after = config.policy.wake_after;
    let state = tempfile::tempdir().unwrap();
    let mut controller = Running::start_patient(&fake, config, file_store(state.path(), "w-429"));
    controller.formed().await;

    fake.engine_dies(2);
    let (rounds, _) = controller.recovered().await;
    assert_eq!(rounds.len(), 1);
    assert_eq!(rounds[0].removed, [2]);
    assert_eq!(order_ranks(&fake, &rounds[0].request_id), [0, 1, 3]);
    let lost = fake.pauses_of(3);
    assert_eq!(lost.len(), 2, "{lost:?}");
    assert!(!lost[0].took && !lost[0].refused, "{lost:?}");
    assert!(lost[1].took, "{lost:?}");
    assert_ne!(lost[0].request_id, lost[1].request_id);
    let gap = lost[1].at.duration_since(lost[0].at);
    assert!(
        gap >= wake_after / 2,
        "the second pause came {gap:?} after the first"
    );
    for rank in [0, 1] {
        assert_eq!(fake.pauses_of(rank).len(), 1, "rank {rank}");
    }

    // The 429 did not turn pauses off.
    fake.engine_dies(1);
    let (rounds, _) = controller.recovered().await;
    assert_eq!(rounds.len(), 1);
    assert_eq!(rounds[0].removed, [1]);
    assert_eq!(order_ranks(&fake, &rounds[0].request_id), [0, 3]);
    assert_eq!(fake.pauses_of(0).len(), 2);
    assert_eq!(fake.pauses_of(3).len(), 3);
    assert!(fake.wakes().is_empty(), "{:?}", fake.wakes());
    assert_clean(&fake);
    assert_eq!(controller.stop().await, Outcome::Stopped);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_pause_answered_with_503_is_not_sent_again_and_the_rank_is_woken() {
    // Something in front of rank 3 answers its pause with HTTP 503. Such a
    // pause may still be on its way and arrive after the round, and vLLM
    // would then stop the recovered engine; a second pause could only add
    // to that. So rank 3 gets wakes, not another pause.
    let fake = FakeWorld::start_as(FrontEnd::PythonPr65200, 4, Timing::default()).await;
    fake.expect_pauses();
    for rank in [0, 1, 3] {
        fake.set_idle(rank, true);
    }
    fake.answer_next_pause_with(3, 503);
    let state = tempfile::tempdir().unwrap();
    let mut controller = Running::start_patient(
        &fake,
        pause_settings("w-503", true),
        file_store(state.path(), "w-503"),
    );
    controller.formed().await;

    fake.engine_dies(2);
    let (rounds, _) = controller.recovered().await;
    assert_eq!(rounds.len(), 1);
    assert_eq!(rounds[0].removed, [2]);
    assert_eq!(order_ranks(&fake, &rounds[0].request_id), [0, 1, 3]);
    let lost = fake.pauses_of(3);
    assert_eq!(lost.len(), 1, "{lost:?}");
    assert!(!lost[0].took && !lost[0].refused, "{lost:?}");
    assert!(fake.wakes_of(3) > 0, "rank 3 was not woken");
    for rank in [0, 1] {
        let pauses = fake.pauses_of(rank);
        assert_eq!(pauses.len(), 1, "rank {rank}: {pauses:?}");
        assert!(pauses[0].took, "rank {rank}: {pauses:?}");
        assert_eq!(fake.wakes_of(rank), 0, "rank {rank} was woken");
    }
    assert_clean(&fake);
    assert_eq!(controller.stop().await, Outcome::Stopped);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_pause_that_shows_only_after_a_poll_is_not_sent_again() {
    // vLLM main answers a pause with 202 before it handles it, so a status
    // poll can still show the rank `healthy` after that answer. Here every
    // pause, and every order, reaches its engine only after one more status
    // poll. The controller must not take that poll for a pause that did not
    // arrive: no second pause, no wake, and then the usual round.
    let fake = FakeWorld::start_as(FrontEnd::PythonPr65200, 4, Timing::default()).await;
    fake.expect_pauses();
    fake.late_marks();
    for rank in [0, 1, 3] {
        fake.set_idle(rank, true);
    }
    let state = tempfile::tempdir().unwrap();
    let mut config = pause_settings("w-late-pause", true);
    // Far longer than one poll-and-decide step, so a slow step on a busy
    // machine cannot turn the stale `healthy` poll into a second pause.
    config.policy.wake_after = Duration::from_secs(5);
    let mut controller =
        Running::start_patient(&fake, config, file_store(state.path(), "w-late-pause"));
    controller.formed().await;

    fake.engine_dies(2);
    let (rounds, _) = controller.recovered().await;
    assert_eq!(rounds.len(), 1);
    assert_eq!(rounds[0].removed, [2]);
    assert_eq!(order_ranks(&fake, &rounds[0].request_id), [0, 1, 3]);
    let pauses = fake.pauses();
    assert_eq!(paused_ranks(&fake), [0, 1, 3]);
    assert!(pauses.iter().all(|pause| pause.took), "{pauses:?}");
    assert!(fake.wakes().is_empty(), "{:?}", fake.wakes());
    for rank in [0, 1, 3] {
        assert_eq!(fake.fault_info(rank), PAUSED, "rank {rank}");
    }
    // Each survivor answered one poll between its pause's 202 and the
    // pause, and one between its order's 202 and the order's mark.
    assert_eq!(fake.stale_polls(), 6);
    assert_clean(&fake);
    assert_eq!(controller.stop().await, Outcome::Stopped);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_restarted_controller_rounds_survivors_a_pause_left_unhealthy() {
    // An earlier controller (epoch 1) saw rank 2 report dead, paused ranks 0
    // and 1, and stopped. Pauses leave no record: a restarted controller
    // sees two `unhealthy` survivors, as after any fault, and rank 3 still
    // healthy.
    for pause in [true, false] {
        let fake = FakeWorld::start_as(FrontEnd::PythonPr65200, 4, Timing::default()).await;
        fake.expect_pauses();
        for rank in [0, 1, 3] {
            fake.set_idle(rank, true);
        }
        let state = tempfile::tempdir().unwrap();
        let earlier = file_store(state.path(), "w-left").begin_epoch().unwrap();
        fake.engine_dies(2);
        // These calls only set the scene, and one that fails ends the test,
        // so they get far longer than the controller's 250 ms: a busy
        // machine must not fail them.
        let client = http_client().unwrap();
        let engine = |rank: u32| {
            let url = fake.url(rank).parse().unwrap();
            let patient = Duration::from_secs(5);
            HttpEngine::new(client.clone(), &url, patient, patient).unwrap()
        };
        assert_eq!(engine(2).status().await.unwrap().status, EngineStatus::Dead);
        let order = pause_order(pause_id("w-left", earlier, 1));
        for rank in [0, 1] {
            engine(rank).apply(&order).await.unwrap();
        }
        wait_until(|| {
            [0, 1]
                .iter()
                .all(|&rank| fake.status(rank) == Status::Unhealthy)
        })
        .await;
        assert_eq!(fake.status(3), Status::Healthy);

        let mut controller = Running::start_patient(
            &fake,
            pause_settings("w-left", pause),
            file_store(state.path(), "w-left"),
        );
        let (rounds, recovery) = controller.recovered().await;
        assert_eq!(rounds.len(), 1, "pause={pause}");
        assert_eq!(rounds[0].instruction, Instruction::ScaleDown);
        assert_eq!(rounds[0].removed, [2], "pause={pause}");
        assert_eq!(
            order_ranks(&fake, &rounds[0].request_id),
            [0, 1, 3],
            "pause={pause}"
        );
        assert_eq!(recovery.survivors, [0, 1, 3]);
        for rank in [0, 1] {
            assert_eq!(fake.pauses_of(rank).len(), 1, "pause={pause}: rank {rank}");
            assert_eq!(fake.fault_info(rank), PAUSED, "pause={pause}: rank {rank}");
            assert_eq!(
                fake.wakes_of(rank),
                0,
                "pause={pause}: rank {rank} was woken"
            );
        }
        // Only rank 3 still needed a pause, or a wake.
        let pauses = fake.pauses_of(3);
        if pause {
            assert_eq!(pauses.len(), 1, "{pauses:?}");
            assert!(
                pauses[0].request_id.starts_with("w-left-e2-p1-"),
                "{}",
                pauses[0].request_id
            );
            assert!(pauses[0].took);
            assert_eq!(fake.wakes_of(3), 0);
            assert_eq!(fake.fault_info(3), PAUSED);
        } else {
            assert!(pauses.is_empty(), "{pauses:?}");
            assert!(fake.wakes_of(3) >= 1);
            assert_eq!(fake.fault_info(3), PEER_FAILURE);
        }
        assert_clean(&fake);
        assert_eq!(controller.stop().await, Outcome::Stopped);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_paused_busy_survivor_starts_the_deadline_at_its_real_fault() {
    // Busy survivors meet the dead peer in a step that hangs until the
    // collective timeout (1 s here). A pause shows `diagnosing` at once, but
    // cannot end that step, and vLLM's own recovery clock starts only once
    // the engine reports `unhealthy`. So the recovery deadline starts there
    // too, and the round keeps the whole deadline.
    let stuck = Duration::from_secs(1);
    let timing = Timing {
        stuck_step: stuck,
        ..Timing::default()
    };
    let fake = FakeWorld::start_as(FrontEnd::PythonPr65200, 4, timing).await;
    fake.expect_pauses();
    let mut config = pause_settings("w-stuck", true);
    // Three of `start_patient`'s 5 s call timeouts, so a slow poll cannot
    // escalate a world that is recovering.
    config.policy.pause_deadline = Duration::from_secs(16);
    config.policy.recovery_deadline = Duration::from_secs(30);
    let deadline = config.policy.recovery_deadline;
    let state = tempfile::tempdir().unwrap();
    let mut controller = Running::start_patient(&fake, config, file_store(state.path(), "w-stuck"));
    controller.formed().await;

    let died_at = Instant::now();
    fake.engine_dies(2);
    let (rounds, _recovery) = controller.recovered().await;
    assert_eq!(rounds.len(), 1);
    assert_eq!(rounds[0].removed, [2]);
    assert_eq!(paused_ranks(&fake), [0, 1, 3]);
    assert!(fake.pauses().iter().all(|pause| pause.took));
    assert!(fake.wakes().is_empty());
    // The round waited for the stuck steps, measured from the fault itself,
    // and the survivors reported their real fault, not the pause.
    let first_order = first_order_at(&fake, &rounds[0].request_id);
    assert!(first_order.duration_since(died_at) >= stuck / 2);
    for rank in [0, 1, 3] {
        assert_eq!(fake.fault_info(rank), PEER_FAILURE, "rank {rank}");
    }
    // Had the pause's `diagnosing` started the deadline, the round would
    // have lost the stuck second.
    let sent_at = humantime::parse_rfc3339(&rounds[0].sent_at).unwrap();
    let not_after = humantime::parse_rfc3339(&rounds[0].not_after).unwrap();
    let left = not_after.duration_since(sent_at).unwrap();
    assert!(
        left > deadline - stuck / 2,
        "the round got {left:?} of the {deadline:?} deadline"
    );
    assert_clean(&fake);
    assert_eq!(controller.stop().await, Outcome::Stopped);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_paused_survivor_stuck_past_the_pause_deadline_escalates() {
    // Busy survivors meet the dead peer in a step that hangs far longer than
    // the pause deadline (60 s here, as when vLLM's
    // --cpu-distributed-timeout-seconds is not set). A pause shows
    // `diagnosing` at once and starts no recovery deadline, so the pause
    // deadline ends the wait. It does so next to an idle survivor whose
    // pause took and whose `unhealthy` runs the recovery deadline, and after
    // another front end refused its pause with 400, which turns pauses off.
    let timing = Timing {
        stuck_step: Duration::from_secs(60),
        ..Timing::default()
    };
    for (idle, refuse, named) in [
        (false, false, "[0, 1, 3]"),
        (true, false, "[1, 3]"),
        (false, true, "[0, 1]"),
    ] {
        let case = format!("idle={idle} refuse={refuse}");
        let fake = FakeWorld::start_as(FrontEnd::PythonPr65200, 4, timing).await;
        fake.expect_pauses();
        fake.set_idle(0, idle);
        if idle {
            // Its pause settles on its own: no poll may show it `diagnosing`.
            fake.settle_before_status(0);
        }
        if refuse {
            fake.refuse_pause(3);
        }
        let state = tempfile::tempdir().unwrap();
        let mut config = pause_settings("w-overdue", true);
        config.policy.pause_deadline = Duration::from_secs(1);
        let pause_deadline = config.policy.pause_deadline;
        // Before the controller starts, so before any poll that could send a pause.
        let died = Instant::now();
        let mut controller =
            Running::start_patient(&fake, config, file_store(state.path(), "w-overdue"));
        controller.formed().await;
        let escalator = controller.escalator.clone();

        fake.engine_dies(2);
        let Outcome::Escalated(reason) = controller.outcome().await else {
            panic!("{case}: expected an escalation");
        };
        assert!(
            reason.contains("pause deadline of 1.000s")
                && reason.contains(&format!("paused survivors {named}"))
                && !reason.contains("recovery deadline"),
            "{case}: {reason}"
        );
        assert!(
            died.elapsed() >= pause_deadline,
            "{case}: escalated after {:?}",
            died.elapsed()
        );
        assert!(fake.orders().is_empty(), "{case}: {:?}", fake.orders());
        assert_eq!(paused_ranks(&fake), [0, 1, 3], "{case}");
        for pause in fake.pauses() {
            let refused = refuse && pause.rank == 3;
            assert_eq!(pause.refused, refused, "{case}: {pause:?}");
            assert_eq!(pause.took, !refused, "{case}: {pause:?}");
        }
        if !refuse {
            assert_eq!(fake.wakes_of(3), 0, "{case}");
        }
        if idle {
            assert_eq!(fake.fault_info(0), PAUSED, "{case}");
        }
        assert_eq!(escalator.calls.lock().unwrap().len(), 1, "{case}");
        assert_clean(&fake);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stragglers_within_the_pause_deadline_join_the_round() {
    // Idle rank 0's pause takes at once, and its `unhealthy` starts the
    // recovery deadline. Busy ranks 1 and 3 stay `diagnosing` for their 1 s
    // stuck step, within the pause deadline, then join the round. The pause
    // deadline covers three of `start_patient`'s 5 s call timeouts, so a slow
    // poll cannot escalate a world that is recovering.
    let stuck = Duration::from_secs(1);
    let timing = Timing {
        stuck_step: stuck,
        ..Timing::default()
    };
    let fake = FakeWorld::start_as(FrontEnd::PythonPr65200, 4, timing).await;
    fake.expect_pauses();
    fake.set_idle(0, true);
    let state = tempfile::tempdir().unwrap();
    let mut config = pause_settings("w-stragglers", true);
    config.policy.pause_deadline = Duration::from_secs(16);
    config.policy.recovery_deadline = Duration::from_secs(30);
    let mut controller =
        Running::start_patient(&fake, config, file_store(state.path(), "w-stragglers"));
    controller.formed().await;

    let died_at = Instant::now();
    fake.engine_dies(2);
    let (rounds, _recovery) = controller.recovered().await;
    assert_eq!(rounds.len(), 1);
    assert_eq!(rounds[0].removed, [2]);
    assert_eq!(order_ranks(&fake, &rounds[0].request_id), [0, 1, 3]);
    // The round waited for the stragglers' stuck steps, measured from the
    // fault itself and not from when the controller first saw it.
    let first_order = first_order_at(&fake, &rounds[0].request_id);
    assert!(first_order.duration_since(died_at) >= stuck / 2);
    assert_eq!(fake.fault_info(0), PAUSED);
    for rank in [1, 3] {
        assert_eq!(fake.fault_info(rank), PEER_FAILURE, "rank {rank}");
    }
    assert!(fake.wakes().is_empty(), "{:?}", fake.wakes());
    assert_clean(&fake);
    assert_eq!(controller.stop().await, Outcome::Stopped);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pauses_every_front_end_refuses_start_no_pause_deadline() {
    // vLLM 0.34.0 refuses every pause with 400, so no survivor counts as
    // paused. The woken idle survivors meet the dead peer in a step that
    // hangs for 2 s, past the 1 s pause deadline, then report the fault.
    // Their `diagnosing` is their own fault report, and the usual round
    // follows. `diagnosing` lasts 200 ms here, so a status poll surely sees
    // it: had a refused pause held a survivor, that poll would escalate.
    let timing = Timing {
        wake_hang: Duration::from_secs(2),
        detect_delay: ms(200),
        ..Timing::default()
    };
    let fake = FakeWorld::start_as(FrontEnd::Python034, 4, timing).await;
    fake.expect_pauses();
    for rank in [0, 1, 3] {
        fake.set_idle(rank, true);
    }
    let state = tempfile::tempdir().unwrap();
    let mut config = pause_settings("w-refused", true);
    config.policy.pause_deadline = Duration::from_secs(1);
    let mut controller =
        Running::start_patient(&fake, config, file_store(state.path(), "w-refused"));
    controller.formed().await;

    fake.engine_dies(2);
    let (rounds, recovery) = controller.recovered().await;
    assert_eq!(rounds.len(), 1);
    assert_eq!(rounds[0].instruction, Instruction::ScaleDown);
    assert_eq!(rounds[0].removed, [2]);
    assert!(recovery.total >= timing.wake_hang, "{recovery:?}");
    assert_eq!(paused_ranks(&fake), [0, 1, 3]);
    let pauses = fake.pauses();
    assert!(
        pauses.iter().all(|pause| pause.refused && !pause.took),
        "{pauses:?}"
    );
    for rank in [0, 1, 3] {
        assert!(fake.wakes_of(rank) >= 1, "rank {rank} was not woken");
    }
    assert_clean(&fake);
    assert_eq!(controller.stop().await, Outcome::Stopped);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pauses_that_never_show_start_no_pause_deadline() {
    // Every survivor's front end answers its pauses with 202, but no engine
    // pauses, and the woken engines then hang in their step for 60 s, so
    // every survivor keeps answering `healthy`. Nothing shows that a pause
    // stopped one, so the pause deadline holds none of them, and no survivor
    // fault starts the recovery deadline: the controller only waits.
    let timing = Timing {
        wake_hang: Duration::from_secs(60),
        ..Timing::default()
    };
    let fake = FakeWorld::start_as(FrontEnd::PythonPr65200, 4, timing).await;
    fake.expect_pauses();
    for rank in [0, 1, 3] {
        fake.set_idle(rank, true);
        fake.ignore_pauses(rank);
    }
    let state = tempfile::tempdir().unwrap();
    let mut config = pause_settings("w-unseen", true);
    config.policy.pause_deadline = ms(300);
    let mut controller =
        Running::start_patient(&fake, config, file_store(state.path(), "w-unseen"));
    controller.formed().await;
    let escalator = controller.escalator.clone();

    fake.engine_dies(2);
    wait_until(|| {
        [0, 1, 3]
            .iter()
            .all(|&rank| fake.pauses_of(rank).len() == 3 && fake.wakes_of(rank) >= 1)
    })
    .await;
    // More than 3 times the pause deadline.
    tokio::time::sleep(Duration::from_secs(1)).await;

    let calls = escalator.calls.lock().unwrap().clone();
    assert!(calls.is_empty(), "{calls:?}");
    assert!(fake.orders().is_empty(), "{:?}", fake.orders());
    let pauses = fake.pauses();
    assert!(
        pauses.iter().all(|pause| !pause.took && !pause.refused),
        "{pauses:?}"
    );
    for rank in [0, 1, 3] {
        assert_eq!(fake.status(rank), Status::Healthy, "rank {rank}");
    }
    assert_eq!(controller.stop().await, Outcome::Stopped);
    assert_clean(&fake);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn losing_every_rank_escalates() {
    let fake = FakeWorld::start(2, Timing::default()).await;
    let state = tempfile::tempdir().unwrap();
    let mut controller = Running::start(
        &fake,
        settings("w-none"),
        file_store(state.path(), "w-none"),
    );
    controller.formed().await;
    let escalator = controller.escalator.clone();

    fake.engine_dies(0);
    fake.engine_dies(1);
    let Outcome::Escalated(reason) = controller.outcome().await else {
        panic!("expected an escalation");
    };
    assert!(reason.contains("no survivors"), "{reason}");
    assert_eq!(escalator.calls.lock().unwrap().len(), 1);
    assert!(fake.orders().is_empty());
}
