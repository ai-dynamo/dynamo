// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The controller against a fake vLLM world over real HTTP.

mod common;

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow};
use common::{
    FakeWorld, FrontEnd, RETIRED, RecordingEscalator, Running, SCALING, STORE_PORT_BASE, Status,
    Timing, file_store, ms, settings, store_host, wait_until,
};
use dynamo_ft_controller::controller::{ConfigError, Controller, Event, Outcome, Rank};
use dynamo_ft_controller::decision::StoreAddr;
use dynamo_ft_controller::engine::{ApplyError, EngineFt, HttpEngine, http_client};
use dynamo_ft_controller::protocol::{
    ApplyRequest, EngineReport, EngineStatus, Instruction, round_params,
};
use dynamo_ft_controller::round::{FileRoundStore, MemoryRoundStore, RoundRecord, RoundStore};
use serde_json::{Value, json};

fn assert_clean(fake: &FakeWorld) {
    assert_eq!(fake.violations(), Vec::<String>::new());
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
        FrontEnd::Python034 => &[false, true],
        FrontEnd::RustPr69913 => &[false],
    };
    for &gated in gates {
        let fake = FakeWorld::start_as(front_end, 4, Timing::default()).await;
        let state = tempfile::tempdir().unwrap();
        let config = settings("w-gone");
        let grace = config.policy.unreachable_grace;
        let mut controller = Running::start(&fake, config, file_store(state.path(), "w-gone"));
        controller.formed().await;
        let escalator = controller.escalator.clone();

        // The busy survivors report the fault, but nothing proves rank 2
        // dead: no round goes out, and once rank 2 has been unreachable for
        // the grace the controller escalates.
        let fault_at = Instant::now();
        if gated {
            fake.answer_503(2, Some(RETIRED));
            fake.transient_fault();
        } else {
            fake.kill(2);
        }
        let Outcome::Escalated(reason) = controller.outcome().await else {
            panic!("gated={gated}: expected an escalation");
        };
        // A poll that started just before the fault can be the first to fail.
        assert!(
            fault_at.elapsed() >= grace - ms(20),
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
    let fake = FakeWorld::start(4, Timing::default()).await;
    let state = tempfile::tempdir().unwrap();
    let mut config = settings("w-partition");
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
    assert!(escalator.calls.lock().unwrap().is_empty());
    assert_clean(&fake);
    assert_eq!(controller.stop().await, Outcome::Stopped);
}

async fn within_deadline(test: impl Future<Output = ()>) {
    tokio::time::timeout(Duration::from_secs(10), test)
        .await
        .expect("wake test exceeded 10 s");
}

async fn expect_wake(controller: &mut Running, expected: &[u32]) {
    match controller.next_event().await {
        Event::Woke(ranks) => assert_eq!(ranks, expected),
        other => panic!("expected a wake to {expected:?}, got {other:?}"),
    }
}

async fn start_blocked_wake() -> (FakeWorld, Running, tokio::sync::oneshot::Sender<()>) {
    let fake = FakeWorld::start(3, Timing::default()).await;
    let mut config = settings("w-slow-wake");
    config.policy.wake_max_gap = Duration::from_secs(2);
    let mut controller = Running::start_ranks_with_wake_timeout(
        &fake,
        fake.members(),
        config,
        Arc::new(MemoryRoundStore::default()),
        Duration::from_secs(30),
    );
    controller.formed().await;
    let release = fake.block_next_completion(0);
    fake.answer_503(2, Some(SCALING));
    expect_wake(&mut controller, &[0, 1]).await;
    wait_until(|| fake.wakes_of(0) >= 1 && fake.wakes_of(1) >= 1).await;
    (fake, controller, release)
}

async fn restore_contact(fake: &FakeWorld, mut controller: Running, rank: u32) {
    fake.answer_503(rank, None);
    controller.cleared().await;
    assert!(fake.orders().is_empty());
    assert!(controller.escalator.calls.lock().unwrap().is_empty());
    assert_clean(fake);
    assert_eq!(controller.stop().await, Outcome::Stopped);
}

#[tokio::test]
async fn a_slow_wake_does_not_overlap_or_advance_backoff() {
    within_deadline(async {
        let (fake, mut controller, release) = start_blocked_wake().await;
        wait_until(|| fake.wakes_of(1) >= 3).await;
        assert_eq!(fake.wakes_of(0), 1, "overlapping wakes to rank 0");
        expect_wake(&mut controller, &[1]).await;
        expect_wake(&mut controller, &[1]).await;

        // Both ranks were due together. Counting the two skipped attempts
        // would delay rank 0 another 800 ms, well beyond five 20 ms polls.
        let polls = fake.polls(0);
        release.send(()).unwrap();
        wait_until(|| fake.wakes_of(0) >= 2).await;
        assert!(
            fake.polls(0) <= polls + 5,
            "rank 0 did not retry within five polls"
        );
        expect_wake(&mut controller, &[0]).await;

        restore_contact(&fake, controller, 2).await;
    })
    .await;
}

#[tokio::test]
async fn a_pending_wake_survives_incident_clearance() {
    within_deadline(async {
        let (fake, mut controller, release) = start_blocked_wake().await;
        fake.answer_503(2, None);
        controller.cleared().await;

        fake.answer_503(2, Some(SCALING));
        expect_wake(&mut controller, &[1]).await;
        wait_until(|| fake.wakes_of(1) >= 2).await;
        assert_eq!(fake.wakes_of(0), 1);

        release.send(()).unwrap();
        expect_wake(&mut controller, &[0]).await;
        wait_until(|| fake.wakes_of(0) >= 2).await;
        restore_contact(&fake, controller, 2).await;
    })
    .await;
}

#[tokio::test]
async fn a_failed_model_lookup_allows_another_wake() {
    within_deadline(async {
        let fake = FakeWorld::start(2, Timing::default()).await;
        let mut controller = Running::start(
            &fake,
            settings("w-model"),
            Arc::new(MemoryRoundStore::default()),
        );
        controller.formed().await;
        fake.fail_next_model_lookup(0);
        fake.answer_503(1, Some(SCALING));

        // Only the second wake gets as far as the completion endpoint.
        expect_wake(&mut controller, &[0]).await;
        expect_wake(&mut controller, &[0]).await;
        wait_until(|| fake.wakes_of(0) >= 1).await;
        restore_contact(&fake, controller, 1).await;
        assert_eq!(fake.wakes_of(0), 1);
    })
    .await;
}

struct PanicOnce {
    status: EngineStatus,
    attempts: AtomicUsize,
}

#[async_trait::async_trait]
impl EngineFt for PanicOnce {
    async fn status(&self) -> Result<EngineReport> {
        Ok(EngineReport::with_status(self.status.clone()))
    }

    async fn apply(&self, _: &ApplyRequest) -> Result<(), ApplyError> {
        panic!("unexpected recovery order")
    }

    async fn wake(&self) -> Result<()> {
        if self.attempts.fetch_add(1, Ordering::Relaxed) == 0 {
            panic!("first wake panicked");
        }
        Ok(())
    }
}

#[tokio::test]
async fn a_panicked_wake_is_retried_after_backoff() {
    let engine = |status| {
        Arc::new(PanicOnce {
            status,
            attempts: AtomicUsize::new(0),
        })
    };
    let survivor = engine(EngineStatus::Healthy);
    let ranks = [(0, survivor.clone()), (1, engine(EngineStatus::Dead))]
        .into_iter()
        .map(|(rank, engine)| {
            let store_host = store_host(rank);
            (rank, Rank { engine, store_host })
        })
        .collect();
    let config = settings("w-panic");
    let earliest_retry = 3 * config.policy.wake_after;
    let controller = Controller::new(
        config,
        ranks,
        Arc::new(MemoryRoundStore::default()),
        Arc::new(RecordingEscalator::default()),
    )
    .unwrap();
    within_deadline(async {
        let started = Instant::now();
        let retried = wait_until(|| survivor.attempts.load(Ordering::Relaxed) >= 2);
        assert_eq!(controller.run(retried).await.unwrap(), Outcome::Stopped);
        assert!(started.elapsed() >= earliest_retry);
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn idle_survivors_are_woken_when_a_rank_becomes_unreachable() {
    let fake = FakeWorld::start(4, Timing::default()).await;
    for rank in [0, 1, 3] {
        fake.set_idle(rank, true);
    }
    let state = tempfile::tempdir().unwrap();
    let mut controller = Running::start(
        &fake,
        settings("w-idle-gone"),
        file_store(state.path(), "w-idle-gone"),
    );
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
    // client reports for a refusal. The controller can send neither refused
    // order; vllm#65200's `pause` is in neither front end yet.
    for front_end in [FrontEnd::Python034, FrontEnd::RustPr69913] {
        let fake = FakeWorld::start_as(front_end, 1, Timing::default()).await;
        let client = http_client().unwrap();
        let url = fake.url(0).parse().unwrap();
        let engine = HttpEngine::new(client.clone(), &url, ms(250), ms(250)).unwrap();
        let (kind, checks_abort) = match front_end {
            FrontEnd::Python034 => ("Bad Request", false),
            FrontEnd::RustPr69913 => ("BadRequestError", true),
        };
        let refusal = |message: &str| {
            let error = json!({"message": message, "type": kind, "param": null, "code": 400});
            json!({"error": error})
        };
        let retry = |request_id: &str, params: Value| ApplyRequest {
            instruction: Instruction::Retry,
            params,
            request_id: request_id.to_string(),
        };

        // The retry that `--retry-abort` makes passes both.
        let params = round_params(Instruction::Retry, &[], None, true);
        engine.apply(&retry("abort-true", params)).await.unwrap();

        // Only #69913 checks that `abort` is a boolean.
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
        assert_eq!(response.status(), 400, "{front_end:?}");
        let body: Value = response.json().await.unwrap();
        assert_eq!(body, refusal("Invalid instruction: 'pause'."));

        let taken: Vec<String> = fake
            .orders()
            .into_iter()
            .map(|order| order.request_id)
            .collect();
        let refused = fake.violations();
        if checks_abort {
            assert_eq!(taken, ["abort-true"]);
            assert_eq!(refused.len(), 2, "{refused:?}");
        } else {
            assert_eq!(taken, ["abort-true", "abort-yes"]);
            assert_eq!(refused.len(), 1, "{refused:?}");
        }
        assert!(
            refused
                .iter()
                .all(|violation| violation.contains("refused as malformed")),
            "{refused:?}"
        );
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
    // The last controller recorded a scale_down of rank 2 and stopped before
    // any order went out: the engines still count rank 2 as a member, and
    // the survivors still wait for a round.
    let fake = FakeWorld::start(3, Timing::default()).await;
    fake.engine_dies(2);
    wait_until(|| {
        [0, 1]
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
        settings("w-unsent"),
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
    for idle in [false, true] {
        let fake = FakeWorld::start(4, Timing::default()).await;
        fake.set_idle(1, idle);
        let parent = tempfile::tempdir().unwrap();
        let state = parent.path().join("state");
        let mut config = settings("w-dry");
        config.dry_run = true;
        config.policy.recovery_deadline = ms(600);
        let mut controller = Running::start(&fake, config, file_store(&state, "w-dry"));
        controller.formed().await;
        let escalator = controller.escalator.clone();

        // Busy survivors make the controller decide a round; an idle one
        // makes it decide a wake. Either way nothing goes out, and where it
        // would escalate it says so and goes on.
        fake.engine_dies(3);
        let reason = controller.would_escalate().await;
        assert!(reason.contains("deadline"), "idle={idle}: {reason}");

        // The supervisor restarts the world; the dry run watches it again.
        fake.restart_world();
        controller.cleared().await;
        fake.engine_dies(2);
        let again = controller.would_escalate().await;
        assert!(again.contains("deadline"), "idle={idle}: {again}");

        assert_eq!(controller.stop().await, Outcome::Stopped);
        assert!(fake.orders().is_empty(), "idle={idle}");
        assert!(fake.wakes().is_empty(), "idle={idle}");
        assert!(escalator.calls.lock().unwrap().is_empty(), "idle={idle}");
        assert!(!state.exists(), "dry run created the state directory");
        assert_clean(&fake);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn request_ids_never_repeat_across_incidents_and_restarts() {
    let fake = FakeWorld::start(4, Timing::default()).await;
    let state = tempfile::tempdir().unwrap();
    let mut ids = Vec::new();

    let mut first = Running::start(&fake, settings("w-ids"), file_store(state.path(), "w-ids"));
    first.formed().await;
    fake.engine_dies(3);
    ids.push(first.recovered().await.1.request_id);
    fake.transient_fault();
    ids.push(first.recovered().await.1.request_id);
    assert_eq!(first.stop().await, Outcome::Stopped);

    // A restarted controller (same state directory) starts a new epoch.
    let mut second = Running::start(&fake, settings("w-ids"), file_store(state.path(), "w-ids"));
    second.formed().await;
    fake.transient_fault();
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
    // The fake also checks every order for a reused id.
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
