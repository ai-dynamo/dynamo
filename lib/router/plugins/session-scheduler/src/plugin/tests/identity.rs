// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whose session a request is: a client picks its ids, the gateway says its tenant, tier and
//! class.

use super::*;

const ID: &str = "run-42";

/// `tenant`'s session [`ID`] in `tier`, sent with `parent`.
fn of(tenant: &str, tier: &str, parent: Option<&str>, last: bool) -> SessionContext {
    let headers = [
        ("x-dynamo-meta-tenant", tenant),
        ("x-dynamo-meta-tenant-tier", tier),
    ]
    .map(|(name, value)| (name.to_owned(), vec![value.to_owned()]));
    let id = if parent.is_some() { "sub" } else { ID };
    SessionContext::new(
        id.into(),
        parent.map(Into::into),
        last.then_some(true),
        None,
    )
    .with_agent_headers(Arc::new(headers.into()))
}

fn seat(s: &mut SessionScheduler, gate: &dyn DispatchGate, turn: &str, c: &SessionContext) {
    offer(s, turn, c, 100);
    assert_eq!(gate.check(&head(turn, c)), go(), "{turn}");
    gate.dispatched(&head(turn, c), None);
}

/// Two tenants use one session id: each has its own seat in its own tier, and one's last
/// request leaves the other's seat alone.
#[tokio::test(start_paused = true)]
async fn an_id_names_a_session_of_its_own_tenant_only() {
    let mut s = scheduler(kv_only(), 10_000);
    let gate = s.dispatch_gate().unwrap();
    seat(
        &mut s,
        gate.as_ref(),
        "a1",
        &of("acme", "gold", None, false),
    );
    complete(&mut s, "a1", 200).await;
    let other = of("other", "bronze", None, true);
    seat(&mut s, gate.as_ref(), "b1", &other);
    assert_eq!((seats(&s, "gold"), seats(&s, "bronze")), (1, 1));
    complete(&mut s, "b1", 200).await;
    assert_eq!((seats(&s, "gold"), seats(&s, "bronze")), (1, 0));
}

/// A sub-agent rides the seat of a parent of its own tenant, and of no other.
#[tokio::test(start_paused = true)]
async fn a_parent_id_names_a_session_of_its_own_tenant_only() {
    for (tenant, families) in [("acme", 1), ("other", 2)] {
        let mut s = scheduler(kv_only(), 10_000);
        let gate = s.dispatch_gate().unwrap();
        seat(
            &mut s,
            gate.as_ref(),
            "a1",
            &of("acme", "gold", None, false),
        );
        let sub = of(tenant, "gold", Some(ID), false);
        seat(&mut s, gate.as_ref(), "b1", &sub);
        assert_eq!(seats(&s, "gold"), families, "{tenant}");
    }
}

/// A refused turn is one tenant's: another's request under the same id is no retry of it.
#[tokio::test(start_paused = true)]
async fn a_refused_turn_waits_for_its_own_tenants_retry() {
    let first_offers = async |tenant: &str| {
        let mut s = scheduler(kv_only(), 1_000);
        let gate = s.dispatch_gate().unwrap();
        seat(&mut s, gate.as_ref(), "g1", &ctx("g", "gold", false));
        offer(&mut s, "a1", &of("acme", "gold", None, false), 900);
        pass(&s, 600).await;
        refuse(&mut s, "a1").await;
        offer(&mut s, "a2", &of(tenant, "gold", None, false), 900);
        let state = s.inner().state.lock();
        Instant::now() - state.first_offer_for_test("a2")
    };
    assert_eq!(first_offers("acme").await, Duration::from_secs(600));
    assert_eq!(first_offers("other").await, Duration::ZERO);
}

/// The logs name a session by the id its client sent, whatever the tenant.
#[tokio::test(start_paused = true)]
async fn the_logs_have_the_ids_the_clients_sent() {
    let dir = std::env::temp_dir().join(format!("ss-ids-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut s =
        scheduler(kv_only(), 1_000).with_log(crate::decision_log::DecisionLog::in_dir(&dir));
    let gate = s.dispatch_gate().unwrap();
    seat(
        &mut s,
        gate.as_ref(),
        "a1",
        &of("acme", "gold", None, false),
    );
    seat(
        &mut s,
        gate.as_ref(),
        "a2",
        &of("acme", "gold", Some(ID), false),
    );
    // Held for KV, and one held behind it.
    let big = of("other", "gold", None, false);
    offer(&mut s, "b1", &big, 900);
    assert!(is_hold(gate.check(&head("b1", &big))));
    let behind = of("third", "gold", None, false);
    offer(&mut s, "c1", &behind, 100);
    assert!(is_hold(gate.check(&head("c1", &behind))));
    s.tick();
    drop(gate);
    drop(s);
    let read = |name: &str| std::fs::read_to_string(dir.join(name)).unwrap();
    let (hold, seat_log) = (read("scheduler.hold.jsonl"), read("scheduler.seat.jsonl"));
    assert!(
        hold.contains(r#"BehindEarlier { ahead: \"run-42\" }"#),
        "{hold}"
    );
    for line in hold.lines().chain(seat_log.lines()) {
        let line: serde_json::Value = serde_json::from_str(line).unwrap();
        let session = line["session"].as_str().unwrap();
        assert!([ID, "sub"].contains(&session), "{line}");
        assert_eq!(line["family"], ID, "{line}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A session keeps the tier and class of its first request. A later request with others is
/// counted.
#[tokio::test(start_paused = true)]
async fn a_session_keeps_its_first_tier_and_class() {
    let mut s = scheduler(kv_only(), 10_000);
    let gate = s.dispatch_gate().unwrap();
    seat(
        &mut s,
        gate.as_ref(),
        "a1",
        &of("acme", "silver", None, false),
    );
    complete(&mut s, "a1", 200).await;
    assert_eq!(s.stats().pair_changes, 0);
    seat(
        &mut s,
        gate.as_ref(),
        "a2",
        &of("acme", "gold", None, false),
    );
    assert_eq!((seats(&s, "gold"), seats(&s, "silver")), (0, 1));
    assert_eq!(s.stats().pair_changes, 1);
}

/// A tier the policy does not have is served as the default tier and counted. A request without a
/// tier is not a mistake.
#[tokio::test(start_paused = true)]
async fn a_tier_the_policy_does_not_have_is_counted() {
    let mut s = scheduler(kv_only(), 10_000);
    let gate = s.dispatch_gate().unwrap();
    let request = of("acme", "platinum", None, false);
    seat(&mut s, gate.as_ref(), "a1", &request);
    assert_eq!(seats(&s, "bronze"), 1);
    assert_eq!(s.stats().unknown_tiers, 1);
    let untagged = SessionContext::new("b".into(), None, None, None);
    seat(&mut s, gate.as_ref(), "b1", &untagged);
    assert_eq!(seats(&s, "bronze"), 2);
    assert_eq!(s.stats().unknown_tiers, 1);
}
