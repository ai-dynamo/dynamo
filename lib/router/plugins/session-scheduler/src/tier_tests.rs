// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tier names and their number belong to the operator. The same traffic runs on policies whose
//! tiers are renamed, and on policies with two and with four tiers.

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use std::time::Duration;

    use dynamo_kv_router::plugins::experimental::dispatch_gate::{DispatchDecision, DispatchHead};
    use dynamo_kv_router::plugins::request_classifier::*;
    use dynamo_kv_router::plugins::testing::{classify, classify_request};
    use tokio::time::Instant;

    use crate::classify::session_key;
    use crate::config::SessionSchedulerConfig;
    use crate::plugin::tests::{complete, first_token, refuse, scheduler_dram};
    use crate::policy::PolicyParameters;
    use crate::telemetry::Telemetry;

    const T2S20: &str = include_str!("../policies/m1-groups-gb200-dsv41-t2s20.yaml");

    /// A tier of the test traffic: its name, and the class its gateway sends.
    pub(crate) type TrafficTier<'a> = (&'a str, &'a str);

    /// The shipped policy with its tiers replaced, `order` best first, on a shared pool small enough that seats run
    /// out.
    fn policy(order: &[&str], tiers: &str) -> Result<SessionSchedulerConfig, String> {
        let classes = crate::config::tests::policy_classes(T2S20);
        let file: serde_yaml::Value = serde_yaml::from_str(T2S20).unwrap();
        let mut parameters = file["request_classifier"]["parameters"].clone();
        parameters["tiers"] = serde_yaml::from_str(tiers).unwrap();
        parameters["tier_order"] = serde_yaml::to_value(order).unwrap();
        parameters["engine_and_cache"]["capacity_tokens"] = 1_500_000_u64.into();
        let policy: PolicyParameters =
            serde_yaml::from_value(parameters).map_err(|e| e.to_string())?;
        policy.resolve(&classes).map_err(|e| e.to_string())
    }

    /// The shipped policy's three tiers, named by the operator.
    pub(crate) fn three_tiers([top, middle, last]: [&str; 3]) -> SessionSchedulerConfig {
        let tiers = format!(
            "{top}: {{on_time: 0.9, when_full: protect, max_wait_s: 600}}\n\
         {middle}: {{on_time: 0.7, when_full: cycle, max_wait_s: 600, cycle_stops: 8, \
         min_seat_s: 120}}\n\
         {last}: {{class: best_effort, when_full: share, max_wait_s: 3600}}"
        );
        policy(&[top, middle, last], &tiers).unwrap()
    }

    /// What happened, second by second, with each tier as its place in the traffic's list.
    #[derive(Default)]
    pub(crate) struct Trace {
        events: Vec<String>,
        /// Turns sent to the engines and turns refused, per tier.
        sent: BTreeMap<usize, usize>,
        refused: BTreeMap<usize, usize>,
    }

    enum Client {
        Thinks(Instant),
        Waits {
            request: String,
            tokens: usize,
        },
        Runs {
            request: String,
            tokens: usize,
            first: Option<Instant>,
            end: Instant,
        },
    }

    /// The turns of a session.
    const TURNS: u64 = 25;

    /// 72 sessions, every fourth a sub-agent of the one before it in its tier, arrive over ten
    /// minutes and send [`TURNS`] turns each, every one
    /// ending at a stopping point. Arrivals, sizes and thinks come from one fixed sequence.
    pub(crate) async fn run(
        config: SessionSchedulerConfig,
        tiers: &[TrafficTier<'_>],
        telemetry: Option<Telemetry>,
    ) -> Trace {
        let mut s = scheduler_dram(config, 1_000_000, 1_000_000);
        if let Some(telemetry) = telemetry {
            s.inner().state.lock().telemetry = telemetry;
        }
        let gate = s.dispatch_gate().unwrap();
        let mut seed = 7_u64;
        let mut random = move |below: u64| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) % below
        };
        let start = Instant::now();
        let mut trace = Trace::default();
        let mut clients: Vec<(usize, String, [SessionContext; 2], u64, Client)> = (0..72)
            .map(|i| {
                let tier = i % tiers.len();
                let (name, class) = tiers[tier];
                let sub = (i / tiers.len()) % 4 == 3;
                let of = if sub { i - tiers.len() } else { i };
                let tenant = format!("customer{}", of % (2 * tiers.len()));
                let key = session_key(Some(&tenant), &format!("s{i}"));
                let headers = [
                    ("x-dynamo-meta-tenant", tenant),
                    ("x-dynamo-meta-tenant-tier", name.to_owned()),
                    ("x-dynamo-meta-policy-class", class.to_owned()),
                    ("x-dynamo-hint-stopping-point", "true".to_owned()),
                ];
                let headers = headers.map(|(k, v)| (k.to_owned(), vec![v]));
                let parent = sub.then(|| format!("s{of}"));
                let headers = Arc::new(BTreeMap::from(headers));
                let session = [None, Some(true)].map(|last| {
                    SessionContext::new(format!("s{i}"), parent.clone(), last, None)
                        .with_agent_headers(headers.clone())
                });
                let at = start + Duration::from_secs(random(600));
                (tier, key, session, 0, Client::Thinks(at))
            })
            .collect();
        let mut seats = vec![None; clients.len()];
        // The best-effort tier gets its seats once the others are done, after about an hour.
        for second in 0..5400 {
            let now = Instant::now();
            s.tick();
            for (i, (tier, _, session, turn, client)) in clients.iter_mut().enumerate() {
                let next = *turn + u64::from(matches!(client, Client::Thinks(_)));
                let session = &session[usize::from(next == TURNS)];
                let mut happened = |what: &str| {
                    trace.events.push(format!("{second} s{i} {what}"));
                };
                match client {
                    Client::Thinks(until) if now >= *until && *turn < TURNS => {
                        *turn += 1;
                        let request = format!("s{i}-{turn}");
                        let tokens = (20_000 + 2_000 * *turn + random(40_000)) as usize;
                        let offered =
                            classify_request(tokens, Some(&request), Some(session.clone()), None);
                        if classify(&mut s, offered).is_ok() {
                            *client = Client::Waits { request, tokens };
                        } else {
                            happened("refused at arrival");
                            *trace.refused.entry(*tier).or_default() += 1;
                            *client = Client::Thinks(now + Duration::from_secs(60 + random(60)));
                        }
                    }
                    Client::Waits { request, tokens } => {
                        let class = tiers[*tier].1;
                        let head =
                            DispatchHead::new(Some(request), Some(session), 1, None, class, now);
                        let due = s.inner().state.lock().turns[request.as_str()].due_at;
                        if let DispatchDecision::Go { .. } = gate.check(&head) {
                            gate.dispatched(&head, None);
                            happened("sent");
                            *trace.sent.entry(*tier).or_default() += 1;
                            *client = Client::Runs {
                                request: request.clone(),
                                tokens: *tokens,
                                first: Some(now + Duration::from_secs(1 + random(3))),
                                end: now + Duration::from_secs(5 + random(30)),
                            };
                        } else if due.is_some_and(|due| now >= due) {
                            let request = request.clone();
                            happened("refused after its wait");
                            *trace.refused.entry(*tier).or_default() += 1;
                            refuse(&mut s, &request).await;
                            *client = Client::Thinks(now + Duration::from_secs(60 + random(60)));
                        }
                    }
                    Client::Runs { request, first, .. } if first.is_some_and(|at| now >= at) => {
                        let request = request.clone();
                        *first = None;
                        first_token(&mut s, &request).await;
                    }
                    Client::Runs {
                        request,
                        tokens,
                        end,
                        ..
                    } if now >= *end => {
                        let (request, tokens) = (request.clone(), *tokens);
                        complete(&mut s, &request, tokens).await;
                        *client = Client::Thinks(now + Duration::from_secs(2 + random(40)));
                    }
                    _ => {}
                }
            }
            {
                let state = s.inner().state.lock();
                for (i, (_, key, ..)) in clients.iter().enumerate() {
                    let seat = state.table.get(key).map(|s| s.state);
                    if seat != seats[i] {
                        trace.events.push(format!("{second} s{i} {seat:?}"));
                        seats[i] = seat;
                    }
                }
            }
            tokio::time::advance(Duration::from_secs(1)).await;
        }
        trace
    }

    /// Names that sort in another order give the same decisions as the shipped names. The shipped
    /// names sort last, top, middle. The first set below reverses every pair of them, the second
    /// puts the tiers in rank order.
    #[tokio::test(start_paused = true)]
    async fn renamed_tiers_get_the_same_decisions() {
        let decisions = async |names: [&str; 3]| {
            let traffic = [
                (names[0], "standard"),
                (names[1], "standard"),
                (names[2], "best_effort"),
            ];
            run(three_tiers(names), &traffic, None).await
        };
        let shipped = decisions(["gold", "silver", "bronze"]).await;
        let (sent, refused) = (&shipped.sent, &shipped.refused);
        assert!((0..3).all(|t| sent[&t] > 0), "every tier runs: {sent:?}");
        assert!(!refused.is_empty(), "the pool is short of seats: {sent:?}");
        let paused = shipped.events.iter().any(|e| e.ends_with("Some(Paused)"));
        assert!(paused, "the middle tier takes turns");
        for names in [["mid", "alpha", "zulu"], ["alpha", "mid", "zulu"]] {
            let renamed = decisions(names).await;
            let differs = shipped
                .events
                .iter()
                .zip(&renamed.events)
                .find(|(a, b)| a != b);
            assert_eq!(differs, None, "{names:?}");
            assert_eq!(shipped.events.len(), renamed.events.len(), "{names:?}");
        }
    }

    /// Two and four tiers load, rank as written, and serve every tier.
    #[tokio::test(start_paused = true)]
    async fn two_and_four_tiers_run_in_the_written_order() {
        let top = "a_paid: {on_time: 0.9, when_full: protect, max_wait_s: 600}\n";
        let two_goals = "z_basic: {on_time: 0.6, when_full: cycle, max_wait_s: 600}";
        let one_goal = "z_basic: {class: best_effort, when_full: share, max_wait_s: 900}";
        let four = "m_first: {on_time: 0.95, when_full: protect, max_wait_s: 300}\n\
                z_second: {on_time: 0.9, when_full: protect, max_wait_s: 600}\n\
                a_third: {on_time: 0.7, when_full: cycle, max_wait_s: 600}\n\
                k_last: {class: best_effort, when_full: share, max_wait_s: 3600}";
        let cases: [(String, &[TrafficTier<'_>]); 3] = [
            (
                format!("{top}{two_goals}"),
                &[("a_paid", "standard"), ("z_basic", "standard")],
            ),
            (
                format!("{top}{one_goal}"),
                &[("a_paid", "standard"), ("z_basic", "best_effort")],
            ),
            (
                four.to_owned(),
                &[
                    ("m_first", "standard"),
                    ("z_second", "standard"),
                    ("a_third", "standard"),
                    ("k_last", "best_effort"),
                ],
            ),
        ];
        for (tiers, traffic) in cases {
            let order: Vec<&str> = traffic.iter().map(|(name, _)| *name).collect();
            let config = policy(&order, &tiers).unwrap();
            assert_eq!(config.admission.fairness.tier_order, order);
            let trace = run(config, traffic, None).await;
            let served = (0..traffic.len()).all(|t| trace.sent.get(&t).is_some_and(|n| *n > 0));
            assert!(served, "{order:?}: {:?}", trace.sent);
        }
    }

    /// Behind a better tier of the same class whose line never ends, a lower tier with a floor seat
    /// is served in every quarter of an hour, whatever it does when full. A `share` tier has no
    /// floor unless one is written (`advanced.tiers.<tier>.floor_seats`).
    #[tokio::test(start_paused = true)]
    async fn a_lower_tier_is_served_behind_a_line_that_never_ends() {
        const QUARTER: u64 = 900;
        let top = "top: {on_time: 0.9, when_full: protect, max_wait_s: 600}\n";
        let traffic = [[("top", "standard"); 5].as_slice(), &[("low", "standard")]].concat();
        for when_full in ["protect", "cycle", "share"] {
            let low = format!("low: {{on_time: 0.6, when_full: {when_full}, max_wait_s: 600}}");
            let mut config = policy(&["top", "low"], &format!("{top}{low}")).unwrap();
            let floor = &mut config
                .admission
                .tenant_tiers
                .get_mut("low")
                .unwrap()
                .floor_seats;
            *floor = (*floor).max(1);
            let trace = run(config, &traffic, None).await;
            // Per quarter hour: turns of the lower tier sent, and turns of the top tier that
            // waited too long, so its line never emptied.
            let count = |quarter: u64, low: bool, what: &str| {
                let events = trace.events.iter().filter(|e| {
                    let mut words = e.splitn(3, ' ');
                    let at: u64 = words.next().unwrap().parse().unwrap();
                    let session: usize = words.next().unwrap()[1..].parse().unwrap();
                    let is_low = session % traffic.len() == traffic.len() - 1;
                    at / QUARTER == quarter && is_low == low && words.next() == Some(what)
                });
                events.count()
            };
            for quarter in 0..3 {
                assert!(count(quarter, false, "refused after its wait") > 0);
                let sent = count(quarter, true, "sent");
                assert!(sent > 0, "{when_full}, quarter {quarter}");
            }
        }
    }
}
