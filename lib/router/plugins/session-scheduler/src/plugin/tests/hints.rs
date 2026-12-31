// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A client's hints at their largest: what they may not do to anyone else.

use super::wiring::Feed;
use super::*;
use crate::inputs::{Hints, TurnHints};
use dynamo_kv_router::plugins::request_classifier::RequestInfo;

const CONTEXT: u32 = 1_000;

/// The hints the test sets, on every request from then on.
#[derive(Default)]
struct SaidHints(Mutex<Hints>);

impl TurnHints for SaidHints {
    fn hints(&self, _: &RequestInfo<'_>) -> Hints {
        *self.0.lock()
    }
}

/// One aggregated worker of 1,600,000 tokens, HBM and DRAM alike, that reports `context_length`.
fn one_worker(
    config: SessionSchedulerConfig,
    context_length: Option<u32>,
) -> (SessionScheduler, Arc<SaidHints>) {
    let capacity =
        WorkerCapacity::new(None, Some(100_000)).with_cache_owner_capacity_blocks(Some(100_000));
    let worker = PoolWorker::new(WorkerInfo::new(WorkerWithDpRank::new(1, 0), capacity));
    let feed = Feed::new();
    feed.put(
        WorkerType::Aggregated,
        worker.with_context_length(context_length),
    );
    let context = feed.serve(RequestClassifierContext::new(16, Vec::new));
    let hints = Arc::new(SaidHints::default());
    let inputs = Inputs {
        identity: Arc::new(test_identity()),
        hints: hints.clone(),
        forward_passes: None,
        ..Inputs::live(&context)
    };
    (SessionScheduler::new(config, inputs), hints)
}

fn largest() -> [Hints; 3] {
    let none = Hints::default();
    [
        Hints {
            osl_tokens: Some(u64::from(u32::MAX)),
            ..none
        },
        Hints {
            next_turn_tokens: Some(u64::MAX),
            ..none
        },
        Hints {
            next_think_s: Some(u64::MAX as f64 / 1000.0),
            ..none
        },
    ]
}

/// A gold session says `hint` on a new turn, then on one of its seat; new sessions of every
/// tier behind it still take a seat at once. So too where the only worker reports no context
/// length, or one that its KV cannot hold.
#[tokio::test(start_paused = true)]
async fn the_largest_hint_takes_no_other_session_its_seat_or_its_place() {
    let lengths = [Some(CONTEXT), None, Some(2_000_000)];
    for (hint, length) in largest().into_iter().flat_map(|h| lengths.map(|l| (h, l))) {
        let (s, hints) = one_worker(kv_only(), length);
        // Bronze gives way only to what waits, not to a tier that runs late.
        let mut s = on_time(warm(s));
        let gate = s.dispatch_gate().unwrap();
        for turn in ["a1", "a2"] {
            let a = ctx("a", "gold", false);
            *hints.0.lock() = hint;
            offer(&mut s, turn, &a, 100);
            *hints.0.lock() = Hints::default();
            let others = [
                ("gold", "standard"),
                ("silver", "standard"),
                ("bronze", "best_effort"),
            ]
            .map(|(tier, class)| {
                let id = format!("{tier}-{turn}");
                let c = ctx_class(&id, tier, class);
                (id, c)
            });
            for (id, c) in &others {
                offer(&mut s, id, c, 100);
            }
            assert_eq!(
                gate.check(&head(turn, &a)),
                go(),
                "{turn}: {hint:?} {length:?}"
            );
            gate.dispatched(&head(turn, &a), None);
            for (id, c) in &others {
                assert_eq!(
                    gate.check(&head(id, c)),
                    go(),
                    "{id} beside {hint:?} {length:?}"
                );
                gate.dispatched(&head(id, c), None);
            }
            complete(&mut s, turn, 200).await;
        }
    }
}

/// The seats of a `protect` tier count the hinted next turn of each of its sessions: as one
/// context at the most, whatever the client says.
#[tokio::test(start_paused = true)]
async fn the_largest_hint_counts_as_one_context_in_the_tier_cap() {
    let cap = async |context_length, said: Hints| {
        let mut c = kv_only();
        c.admission.fairness.batch_yield = None;
        let (s, hints) = one_worker(c, context_length);
        let mut s = warm(s);
        let gate = s.dispatch_gate().unwrap();
        for i in 0..4 {
            *hints.0.lock() = if i == 0 { said } else { Hints::default() };
            let id = format!("g{i}");
            seat_done(&mut s, gate.as_ref(), &id, "gold", 100).await;
        }
        pass(&s, 60).await;
        let state = s.inner().state.lock();
        let cap = state.protect_cap("gold").unwrap();
        (cap.typical_ctx.unwrap(), cap.kv_seats.unwrap())
    };
    for hint in largest() {
        let (ctx, seats) = cap(Some(CONTEXT), hint).await;
        assert!(ctx <= (3.0 * 100.0 + 1_000.0) / 4.0, "{ctx} with {hint:?}");
        assert!(seats >= 4_000.0, "{seats} seats with {hint:?}");
        // No worker reports its context length: the KV of one worker, which no request exceeds.
        let (ctx, seats) = cap(None, hint).await;
        assert!(ctx <= (3.0 * 100.0 + 1_600_000.0) / 4.0, "{ctx}");
        assert!(seats > 3.0, "{seats} seats with {hint:?}");
    }
}

/// A hint a session keeps is judged again on each turn, as its context grows.
#[tokio::test(start_paused = true)]
async fn a_kept_hint_never_books_more_than_one_context() {
    let (mut s, hints) = one_worker(kv_only(), Some(CONTEXT));
    let gate = s.dispatch_gate().unwrap();
    hints.0.lock().osl_tokens = Some(u64::from(u32::MAX));
    seat_done(&mut s, gate.as_ref(), "a", "gold", 100).await;
    *hints.0.lock() = Hints::default();
    offer(&mut s, "a2", &ctx("a", "gold", false), 900);
    let state = s.inner().state.lock();
    assert_eq!(state.table.get("a").unwrap().turn_tokens(), 1_000);
}

/// A hinted pause counts as `idle_end_s` at the most: a seat idle that long ends anyway.
#[tokio::test(start_paused = true)]
async fn the_longest_hinted_pause_is_the_idle_limit() {
    let mut c = kv_only();
    c.admission.sessions.idle_end_s = 7_200.0;
    let (mut s, hints) = one_worker(c, Some(CONTEXT));
    hints.0.lock().next_think_s = Some(f64::MAX);
    offer(&mut s, "a1", &ctx("a", "gold", false), 100);
    let state = s.inner().state.lock();
    let think = state.table.get("a").unwrap().hints.next_think_s;
    assert_eq!(think, Some(7_200.0));
}
