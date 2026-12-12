// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use futures::{FutureExt, StreamExt};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use dynamo_runtime::pipeline::context::Controller;

/// A gate with these explicit per-rank limits, whose process has not
/// reported its ranks: one rank's worth of capacity, every request
/// unspecified.
fn gate(
    engine_request_limit: usize,
    engine_request_waiting_limit: usize,
    request_queue_limit: usize,
) -> Arc<BackendAdmissionGate> {
    BackendAdmissionGate::new(ExplicitLimits {
        engine_request_limit: Some(engine_request_limit),
        engine_request_waiting_limit: Some(engine_request_waiting_limit),
        request_queue_limit: Some(request_queue_limit),
    })
}

/// [`gate`] for a process serving ranks `start..start + count`.
fn ranked_gate(limits: (usize, usize, usize), start: u32, count: u32) -> Arc<BackendAdmissionGate> {
    let gate = gate(limits.0, limits.1, limits.2);
    gate.record_engine_capacity(None, start, count);
    gate
}

const UNSPECIFIED: AdmissionRank = AdmissionRank::Unspecified;

fn rank(rank: u32) -> AdmissionRank {
    AdmissionRank::Rank(rank)
}

/// Published process totals as (engine requests, engine-waiting requests,
/// queued): the sum over every `dp_rank` series, which is the whole
/// process.
fn published(gate: &Arc<BackendAdmissionGate>) -> (i64, i64, i64) {
    let state = gate.state.lock();
    state.series.values().fold((0, 0, 0), |sum, metrics| {
        let (requests, waiting, queued) = metrics.series.published();
        (sum.0 + requests, sum.1 + waiting, sum.2 + queued)
    })
}

/// Published occupancy of one `dp_rank` series.
fn published_at(gate: &Arc<BackendAdmissionGate>, at: AdmissionRank) -> (i64, i64, i64) {
    gate.state.lock().series(at).published()
}

/// Outcome counters of one `dp_rank` series as (received, admitted direct,
/// admitted from the queue, rejected, cancelled).
fn outcomes_at(gate: &Arc<BackendAdmissionGate>, at: AdmissionRank) -> (u64, u64, u64, u64, u64) {
    gate.state.lock().series(at).outcomes()
}

/// Outcome counters summed over every `dp_rank` series.
fn outcomes(gate: &Arc<BackendAdmissionGate>) -> (u64, u64, u64, u64, u64) {
    let state = gate.state.lock();
    state.series.values().fold((0, 0, 0, 0, 0), |sum, metrics| {
        let o = metrics.series.outcomes();
        (
            sum.0 + o.0,
            sum.1 + o.1,
            sum.2 + o.2,
            sum.3 + o.3,
            sum.4 + o.4,
        )
    })
}

fn receives(gate: &Arc<BackendAdmissionGate>) -> u64 {
    outcomes(gate).0
}

/// Requests passed into the engine as (direct, queue).
fn admissions(gate: &Arc<BackendAdmissionGate>) -> (u64, u64) {
    let o = outcomes(gate);
    (o.1, o.2)
}

fn rejections(gate: &Arc<BackendAdmissionGate>) -> u64 {
    outcomes(gate).3
}

fn cancellations(gate: &Arc<BackendAdmissionGate>) -> u64 {
    outcomes(gate).4
}

/// Requests queued process-wide.
fn queued(gate: &Arc<BackendAdmissionGate>) -> usize {
    gate.state.lock().queued.total()
}

/// Authoritative occupancy of one rank as (engine requests, engine-waiting
/// requests, queued).
fn occupancy(gate: &Arc<BackendAdmissionGate>, at: AdmissionRank) -> (usize, usize, usize) {
    let state = gate.state.lock();
    (
        state.engine_requests.count(at),
        state.engine_requests_waiting.count(at),
        state.queued.count(at),
    )
}

/// The scheduling tests drive [`BackendAdmissionGate::acquire`] directly:
/// FIFO order, refunds and both limits are decided before an engine is ever
/// involved, and a permit is what those transitions move around. Calling
/// [`EnginePermit::end_waiting`] and dropping the permit stand in for the
/// response that ends a request's wait and the end of its stream. The
/// stream-returning [`BackendAdmissionGate::admit`], which does both from
/// the engine's own stream, is covered separately.
type Acquired = Result<(EnginePermit, AdmissionSource), DynamoError>;

fn permit(acquired: Acquired) -> EnginePermit {
    acquired.expect("expected admission").0
}

/// [`BackendAdmissionGate::acquire`], counting the admission at the
/// handoff as [`BackendAdmissionGate::admit`] does, so the outcome counters
/// read as they would for a real engine.
async fn handoff(
    gate: &Arc<BackendAdmissionGate>,
    context: Option<&Arc<dyn AsyncEngineContext>>,
    dp_rank: Option<u32>,
) -> Acquired {
    let acquired = gate.acquire(context, dp_rank).await;
    if let Ok((permit, source)) = &acquired {
        permit.series.admitted(*source);
    }
    acquired
}

/// Yield, never sleep, until the queue holds `expected` requests.
async fn await_queued(gate: &Arc<BackendAdmissionGate>, expected: usize) {
    for _ in 0..1_000 {
        if queued(gate) == expected {
            return;
        }
        tokio::task::yield_now().await;
    }
    panic!(
        "the queue holds {} requests, never {expected}",
        queued(gate)
    );
}

/// Spawn an acquisition for `dp_rank` — it only resolves once the gate
/// decides, so a queueing request can never be awaited on the test task —
/// and return once it has joined a FIFO.
async fn spawn_queued_at(
    gate: &Arc<BackendAdmissionGate>,
    dp_rank: Option<u32>,
    context: Option<Arc<dyn AsyncEngineContext>>,
) -> tokio::task::JoinHandle<Acquired> {
    let before = queued(gate);
    let handle = tokio::spawn({
        let gate = Arc::clone(gate);
        async move { handoff(&gate, context.as_ref(), dp_rank).await }
    });
    await_queued(gate, before + 1).await;
    handle
}

/// [`spawn_queued_at`] without a rank or a context.
async fn spawn_queued_admit(gate: &Arc<BackendAdmissionGate>) -> tokio::task::JoinHandle<Acquired> {
    spawn_queued_at(gate, None, None).await
}

/// The outcome of a spawned request, failing rather than hanging if the gate
/// never decides it.
async fn outcome<T>(handle: tokio::task::JoinHandle<T>) -> T {
    tokio::time::timeout(Duration::from_secs(5), handle)
        .await
        .expect("the gate must decide promptly")
        .expect("the request task completes")
}

/// The `(type, message)` pair a refusal carries, or `None` once admitted.
fn refusal(acquired: &Acquired) -> Option<(ErrorType, &str)> {
    acquired
        .as_ref()
        .err()
        .map(|error| (error.error_type(), error.message()))
}

/// Refused as an overload of the whole worker.
fn is_queue_full(acquired: &Acquired) -> bool {
    refusal(acquired) == Some((ErrorType::WorkerOverloaded, OVERLOADED_MESSAGE))
}

/// Refused as an overload of DP rank `dp_rank` alone.
fn is_rank_full(acquired: &Acquired, dp_rank: u32) -> bool {
    refusal(acquired)
        == Some((
            ErrorType::WorkerRankOverloaded(dp_rank),
            RANK_OVERLOADED_MESSAGE,
        ))
}

fn is_cancelled(acquired: &Acquired) -> bool {
    refusal(acquired) == Some((ErrorType::Cancelled, CANCELLED_MESSAGE))
}

fn stoppable() -> (Arc<Controller>, Arc<dyn AsyncEngineContext>) {
    let controller = Arc::new(Controller::default());
    let context: Arc<dyn AsyncEngineContext> = controller.clone();
    (controller, context)
}

///////////////////// CONFIGURATION /////////////////////

/// Explicit settings resolved from exactly these environment values.
fn resolve_from(env: &[(&str, &str)]) -> Result<ExplicitLimits, DynamoError> {
    ExplicitLimits::resolve(|name| {
        env.iter()
            .find(|(key, _)| *key == name)
            .map(|(_, value)| value.to_string())
    })
}

/// Explicit settings resolved from exactly these valid environment values.
fn explicit_from(env: &[(&str, &str)]) -> ExplicitLimits {
    resolve_from(env).unwrap_or_else(|error| panic!("{env:?}: {error}"))
}

/// With nothing set, both engine limits are unlimited and there is no
/// queue, which leaves admission control disabled.
#[test]
fn unset_settings_keep_their_defaults() {
    let defaults = explicit_from(&[]);
    assert_eq!(defaults, ExplicitLimits::default());
    assert_eq!(
        AdmissionLimits::resolve(&defaults, 1),
        AdmissionLimits {
            engine_request_limit: None,
            engine_request_waiting_limit: None,
            request_queue_limit: 0,
            rank_count: 1,
        }
    );
    assert!(!defaults.admission_enabled());
}

/// The canonical name outranks its legacy alias, and a value that is not a
/// positive integer is passed over rather than hiding the next source. It
/// configures the full-request limit and nothing else.
#[test]
fn the_engine_request_limit_reads_the_canonical_name_then_its_legacy_alias() {
    const CANONICAL: &str = DYN_BACKEND_ADMISSION_ENGINE_REQUEST_LIMIT;
    const LEGACY: &str = DYN_ENGINE_REQUEST_LIMIT;
    for (env, expected) in [
        (vec![(CANONICAL, "7")], Some(7)),
        (vec![(LEGACY, "5")], Some(5)),
        (vec![(CANONICAL, "7"), (LEGACY, "5")], Some(7)),
        (vec![(CANONICAL, "7"), (LEGACY, "invalid")], Some(7)),
        (vec![(CANONICAL, "7"), (LEGACY, "0")], Some(7)),
        (vec![(CANONICAL, " 7 ")], Some(7)),
        (vec![(CANONICAL, "0"), (LEGACY, "5")], Some(5)),
        (vec![(CANONICAL, "-1"), (LEGACY, "5")], Some(5)),
        (vec![(CANONICAL, "invalid"), (LEGACY, "5")], Some(5)),
        (vec![(CANONICAL, ""), (LEGACY, "5")], Some(5)),
        (vec![(CANONICAL, "0"), (LEGACY, "0")], None),
        (vec![(CANONICAL, "99999999999999999999999999999999")], None),
    ] {
        let resolved = explicit_from(&env);
        assert_eq!(resolved.engine_request_limit, expected, "{env:?}");
        assert_eq!(
            (
                resolved.engine_request_waiting_limit,
                resolved.request_queue_limit
            ),
            (None, None),
            "{env:?} configures the full-request limit alone"
        );
    }
}

/// The waiting limit's canonical name outranks the name it was renamed
/// from, which still configures it as an alias. Neither name of the
/// full-request limit reaches it.
#[test]
fn the_engine_request_waiting_limit_reads_the_canonical_name_then_its_former_name() {
    const CANONICAL: &str = DYN_BACKEND_ADMISSION_ENGINE_REQUEST_WAITING_LIMIT;
    const FORMER: &str = DYN_BACKEND_ADMISSION_ENGINE_WAIT_LIMIT;
    for (env, expected) in [
        (vec![(CANONICAL, "3")], Some(3)),
        (vec![(CANONICAL, " 3 ")], Some(3)),
        (vec![(FORMER, "4")], Some(4)),
        (vec![(CANONICAL, "3"), (FORMER, "4")], Some(3)),
        (vec![(CANONICAL, "0"), (FORMER, "4")], Some(4)),
        (vec![(CANONICAL, "invalid"), (FORMER, "4")], Some(4)),
        (vec![(CANONICAL, "0")], None),
        (vec![(CANONICAL, "-1")], None),
        (vec![(FORMER, "invalid")], None),
    ] {
        assert_eq!(
            explicit_from(&env).engine_request_waiting_limit,
            expected,
            "{env:?}"
        );
    }
    for name in [
        DYN_BACKEND_ADMISSION_ENGINE_REQUEST_LIMIT,
        DYN_ENGINE_REQUEST_LIMIT,
    ] {
        assert_eq!(
            explicit_from(&[(name, "5")]).engine_request_waiting_limit,
            None,
            "{name}"
        );
    }
}

/// Zero is a valid queue limit under either name: it disables queueing.
#[test]
fn the_queue_limit_accepts_zero_and_reads_the_canonical_name_then_its_legacy_alias() {
    const CANONICAL: &str = DYN_BACKEND_ADMISSION_REQUEST_QUEUE_LIMIT;
    const LEGACY: &str = DYN_DYNAMO_REQUEST_QUEUE_LIMIT;
    for (env, expected) in [
        (vec![(CANONICAL, "17")], Some(17)),
        (vec![(LEGACY, "9")], Some(9)),
        (vec![(CANONICAL, "17"), (LEGACY, "9")], Some(17)),
        (vec![(CANONICAL, "17"), (LEGACY, "invalid")], Some(17)),
        (vec![(CANONICAL, "0")], Some(0)),
        (vec![(LEGACY, "0")], Some(0)),
        (vec![(CANONICAL, " 0 "), (LEGACY, "9")], Some(0)),
        (vec![(CANONICAL, "0"), (LEGACY, "-1")], Some(0)),
        (vec![(CANONICAL, "-1"), (LEGACY, "9")], Some(9)),
        (vec![(CANONICAL, "invalid")], None),
        (vec![(CANONICAL, "")], None),
    ] {
        // A positive queue limit needs an engine limit to queue behind.
        let env = [env, vec![(DYN_BACKEND_ADMISSION_ENGINE_REQUEST_LIMIT, "1")]].concat();
        assert_eq!(explicit_from(&env).request_queue_limit, expected, "{env:?}");
    }
}

/// A positive queue limit with neither engine limit set fails, naming the
/// setting that supplied it and how to set an engine limit. Zero stays
/// valid alone, and any queue limit is valid beside either engine limit.
#[test]
fn a_positive_queue_limit_requires_an_engine_limit() {
    const QUEUE: &str = DYN_BACKEND_ADMISSION_REQUEST_QUEUE_LIMIT;
    const LEGACY_QUEUE: &str = DYN_DYNAMO_REQUEST_QUEUE_LIMIT;
    for (env, source) in [
        (vec![(QUEUE, "4")], QUEUE),
        (vec![(LEGACY_QUEUE, "4")], LEGACY_QUEUE),
        (vec![(QUEUE, "4"), (LEGACY_QUEUE, "0")], QUEUE),
        (vec![(QUEUE, "invalid"), (LEGACY_QUEUE, "4")], LEGACY_QUEUE),
        // An invalid engine limit is passed over, so it sets none.
        (
            vec![
                (QUEUE, "4"),
                (DYN_BACKEND_ADMISSION_ENGINE_REQUEST_LIMIT, "0"),
            ],
            QUEUE,
        ),
    ] {
        let error = resolve_from(&env).unwrap_err();
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert_eq!(
            error.message(),
            format!(
                "Backend admission request queue limit {source}=4 requires an engine \
                 limit: set DYN_BACKEND_ADMISSION_ENGINE_REQUEST_LIMIT (or \
                 --engine-request-limit) or \
                 DYN_BACKEND_ADMISSION_ENGINE_REQUEST_WAITING_LIMIT, or set {source} to 0"
            ),
            "{env:?}"
        );
    }
    for (env, expected) in [
        (vec![(QUEUE, "0")], 0),
        (vec![(LEGACY_QUEUE, "0")], 0),
        (vec![(QUEUE, "0"), (LEGACY_QUEUE, "4")], 0),
        (vec![(QUEUE, "4"), (DYN_ENGINE_REQUEST_LIMIT, "1")], 4),
        (
            vec![
                (LEGACY_QUEUE, "4"),
                (DYN_BACKEND_ADMISSION_ENGINE_WAIT_LIMIT, "1"),
            ],
            4,
        ),
    ] {
        assert_eq!(
            explicit_from(&env).request_queue_limit,
            Some(expected),
            "{env:?}"
        );
    }
}

/// A valid canonical value ends the search: the alias it shadows is never
/// read, so an invalid alias can neither replace it nor be warned about.
#[test]
fn a_valid_canonical_value_never_reads_its_shadowed_alias() {
    let env = [
        (DYN_BACKEND_ADMISSION_ENGINE_REQUEST_LIMIT, "7"),
        (DYN_ENGINE_REQUEST_LIMIT, "invalid"),
        (DYN_BACKEND_ADMISSION_ENGINE_REQUEST_WAITING_LIMIT, "3"),
        (DYN_BACKEND_ADMISSION_ENGINE_WAIT_LIMIT, "invalid"),
        (DYN_BACKEND_ADMISSION_REQUEST_QUEUE_LIMIT, "0"),
        (DYN_DYNAMO_REQUEST_QUEUE_LIMIT, "-1"),
    ];
    let read = std::cell::RefCell::new(Vec::new());
    let resolved = ExplicitLimits::resolve(|name| {
        read.borrow_mut().push(name.to_string());
        env.iter()
            .find(|(key, _)| *key == name)
            .map(|(_, value)| value.to_string())
    })
    .unwrap();
    assert_eq!(
        resolved,
        ExplicitLimits {
            engine_request_limit: Some(7),
            engine_request_waiting_limit: Some(3),
            request_queue_limit: Some(0),
        }
    );
    assert_eq!(
        *read.borrow(),
        [
            DYN_BACKEND_ADMISSION_ENGINE_REQUEST_LIMIT,
            DYN_BACKEND_ADMISSION_ENGINE_REQUEST_WAITING_LIMIT,
            DYN_BACKEND_ADMISSION_REQUEST_QUEUE_LIMIT,
        ]
    );
}

/// Reports never change a per-rank limit, default or explicit: a reported
/// `max_num_seqs` changes none, and a reported rank count only multiplies
/// each worker-wide limit, once, leaving unlimited ones unlimited. Queue
/// storage holds the whole worker-wide queue, so the default allocates
/// none.
#[test]
fn reports_set_only_the_rank_count_the_limits_aggregate_over() {
    let reports = [(Some(8), 0, 1), (Some(256), 4, 4), (None, 4, 3)];
    let defaults = BackendAdmissionGate::new(ExplicitLimits::default());
    for (max_num_seqs, start, count) in reports {
        defaults.record_engine_capacity(max_num_seqs, start, count);
    }
    {
        let state = defaults.state.lock();
        assert_eq!(
            state.limits,
            AdmissionLimits {
                engine_request_limit: None,
                engine_request_waiting_limit: None,
                request_queue_limit: 0,
                rank_count: 3,
            }
        );
        assert_eq!(
            (
                state.engine_requests.aggregate_limit,
                state.engine_requests_waiting.aggregate_limit,
                state.queued.aggregate_limit,
            ),
            (None, None, Some(0))
        );
        assert_eq!(state.slots.capacity(), 0, "no queue, no queue storage");
    }

    let configured = BackendAdmissionGate::new(ExplicitLimits {
        engine_request_limit: Some(5),
        engine_request_waiting_limit: Some(3),
        request_queue_limit: Some(7),
    });
    for (max_num_seqs, start, count) in reports {
        configured.record_engine_capacity(max_num_seqs, start, count);
    }
    let state = configured.state.lock();
    assert_eq!(
        state.limits,
        AdmissionLimits {
            engine_request_limit: Some(5),
            engine_request_waiting_limit: Some(3),
            request_queue_limit: 7,
            rank_count: 3,
        }
    );
    assert_eq!(
        (
            state.engine_requests.aggregate_limit,
            state.engine_requests_waiting.aggregate_limit,
            state.queued.aggregate_limit,
        ),
        (Some(15), Some(9), Some(21))
    );
    assert_eq!(
        state.slots.capacity(),
        28,
        "queue storage held four ranks' queues once, and never shrinks"
    );
}

/// Each setting resolves on its own: one engine limit set leaves the other
/// unlimited and no queue, and a queue limit set alone leaves both engine
/// limits unlimited. Explicit values stay per-rank.
#[test]
fn each_setting_resolves_independently() {
    let request_only = ExplicitLimits {
        engine_request_limit: Some(5),
        ..ExplicitLimits::default()
    };
    let waiting_only = ExplicitLimits {
        engine_request_waiting_limit: Some(3),
        ..ExplicitLimits::default()
    };
    assert_eq!(
        [
            AdmissionLimits::resolve(&request_only, 2),
            AdmissionLimits::resolve(&waiting_only, 2)
        ],
        [
            AdmissionLimits {
                engine_request_limit: Some(5),
                engine_request_waiting_limit: None,
                request_queue_limit: 0,
                rank_count: 2,
            },
            AdmissionLimits {
                engine_request_limit: None,
                engine_request_waiting_limit: Some(3),
                request_queue_limit: 0,
                rank_count: 2,
            },
        ]
    );
    for queue in [0, 1_000] {
        let queue_only = ExplicitLimits {
            request_queue_limit: Some(queue),
            ..ExplicitLimits::default()
        };
        let limits = AdmissionLimits::resolve(&queue_only, 2);
        assert_eq!(
            (
                limits.request_queue_limit,
                limits.aggregate(limits.request_queue_limit)
            ),
            (queue, queue * 2)
        );
        assert_eq!(
            (
                limits.engine_request_limit,
                limits.engine_request_waiting_limit
            ),
            (None, None)
        );
    }
}

/// Either engine limit enables admission control, under any of its names;
/// with neither set, by default or with a queue limit of zero, it is
/// disabled.
#[test]
fn only_an_engine_limit_enables_admission_control() {
    for (env, enabled) in [
        (vec![], false),
        (
            vec![(DYN_BACKEND_ADMISSION_REQUEST_QUEUE_LIMIT, "0")],
            false,
        ),
        (vec![(DYN_DYNAMO_REQUEST_QUEUE_LIMIT, "0")], false),
        (
            vec![(DYN_BACKEND_ADMISSION_ENGINE_REQUEST_LIMIT, "0")],
            false,
        ),
        (
            vec![(DYN_BACKEND_ADMISSION_ENGINE_REQUEST_LIMIT, "4")],
            true,
        ),
        (vec![(DYN_ENGINE_REQUEST_LIMIT, "4")], true),
        (
            vec![(DYN_BACKEND_ADMISSION_ENGINE_REQUEST_WAITING_LIMIT, "2")],
            true,
        ),
        (vec![(DYN_BACKEND_ADMISSION_ENGINE_WAIT_LIMIT, "2")], true),
        (
            vec![
                (DYN_BACKEND_ADMISSION_ENGINE_REQUEST_LIMIT, "4"),
                (DYN_BACKEND_ADMISSION_ENGINE_REQUEST_WAITING_LIMIT, "2"),
                (DYN_BACKEND_ADMISSION_REQUEST_QUEUE_LIMIT, "8"),
            ],
            true,
        ),
    ] {
        let explicit = explicit_from(&env);
        assert_eq!(explicit.admission_enabled(), enabled, "{env:?}");
        assert_eq!(
            BackendAdmissionGate::new(explicit).enabled,
            enabled,
            "{env:?}"
        );
    }
}

/// The warning compares each finite, nonzero limit with the reported
/// capacity, per rank and process-wide, and fires only beyond ten times
/// it. An unlimited engine limit and no queue never trigger it.
#[test]
fn capacity_warnings_name_every_limit_more_than_ten_times_the_capacity() {
    let limits = AdmissionLimits {
        engine_request_limit: Some(2_561),
        engine_request_waiting_limit: Some(2_560),
        request_queue_limit: 40_000,
        rank_count: 2,
    };
    assert_eq!(
        CapacityWarning::check(&limits, 256),
        [
            CapacityWarning {
                setting: DYN_BACKEND_ADMISSION_ENGINE_REQUEST_LIMIT,
                per_rank_limit: 2_561,
                max_num_seqs: 256,
                rank_count: 2,
            },
            CapacityWarning {
                setting: DYN_BACKEND_ADMISSION_REQUEST_QUEUE_LIMIT,
                per_rank_limit: 40_000,
                max_num_seqs: 256,
                rank_count: 2,
            },
        ]
    );
    let unlimited = AdmissionLimits::resolve(&ExplicitLimits::default(), 2);
    assert!(CapacityWarning::check(&unlimited, 256).is_empty());
    let within = AdmissionLimits {
        engine_request_limit: Some(2_560),
        request_queue_limit: 2_560,
        ..unlimited
    };
    assert!(CapacityWarning::check(&within, 256).is_empty());
}

/// The warning is evaluated when capacity first arrives, never guessed
/// before it, and not repeated by a report that changes nothing. A disabled
/// gate is never warned about: even its queue holds nothing back.
#[test]
fn the_capacity_warning_is_evaluated_once_per_change() {
    let gate = BackendAdmissionGate::new(ExplicitLimits {
        engine_request_limit: Some(10_000),
        ..ExplicitLimits::default()
    });
    let report = |gate: &Arc<BackendAdmissionGate>, max_num_seqs, count| {
        gate.state
            .lock()
            .apply_report(max_num_seqs, Some(RankRange { start: 0, count }))
            .warnings
            .len()
    };
    assert_eq!(report(&gate, None, 1), 0, "no capacity, no guess");
    assert_eq!(
        report(&gate, Some(256), 1),
        1,
        "evaluated when capacity arrives"
    );
    assert_eq!(report(&gate, Some(256), 1), 0, "not repeated");
    assert_eq!(
        report(&gate, Some(256), 2),
        1,
        "re-evaluated when the limits change"
    );
    assert_eq!(
        report(&gate, Some(2_000), 2),
        0,
        "and when capacity changes"
    );

    let disabled = BackendAdmissionGate::new(ExplicitLimits {
        request_queue_limit: Some(10_000),
        ..ExplicitLimits::default()
    });
    assert_eq!(report(&disabled, Some(256), 1), 0);
}

/// Assert that `line` is the configuration record at INFO, ending in
/// exactly its message and fields: the three per-rank limits, then the
/// detected DP ranks and `max_num_seqs`.
fn assert_configuration(
    line: &str,
    [request, waiting, queue]: [&str; 3],
    [dp_ranks, max_num_seqs]: [&str; 2],
) {
    let expected = format!(
        "Backend admission configuration engine_request_limit={request} \
         engine_request_waiting_limit={waiting} request_queue_limit={queue} \
         detected_dp_ranks={dp_ranks} detected_max_num_seqs={max_num_seqs}"
    );
    assert!(
        line.contains("INFO") && line.ends_with(&expected),
        "{expected}: {line}"
    );
}

/// The configuration is logged once as the gate is created, at INFO and
/// with nothing at WARN, whether admission control is disabled — by
/// default, or with a queue limit of zero — or enabled: each per-rank
/// limit, whichever name set it, unset engine limits as `unlimited`, and
/// the detected DP ranks and `max_num_seqs`, `unavailable` until reported.
#[test]
fn the_configuration_is_logged_at_info_as_the_gate_is_created() {
    for (env, limits) in [
        (vec![], ["unlimited", "unlimited", "0"]),
        (
            vec![(DYN_DYNAMO_REQUEST_QUEUE_LIMIT, "0")],
            ["unlimited", "unlimited", "0"],
        ),
        (
            vec![(DYN_BACKEND_ADMISSION_ENGINE_REQUEST_WAITING_LIMIT, "3")],
            ["unlimited", "3", "0"],
        ),
        (
            vec![
                (DYN_ENGINE_REQUEST_LIMIT, "4"),
                (DYN_BACKEND_ADMISSION_ENGINE_WAIT_LIMIT, "2"),
                (DYN_DYNAMO_REQUEST_QUEUE_LIMIT, "8"),
            ],
            ["4", "2", "8"],
        ),
    ] {
        let (_, logged) = logged(tracing::Level::INFO, || {
            BackendAdmissionGate::new(explicit_from(&env))
        });
        let lines: Vec<_> = logged.lines().collect();
        assert_eq!(lines.len(), 1, "{env:?}: {logged}");
        assert_configuration(lines[0], limits, ["unavailable"; 2]);
    }
}

/// A report that changes the detected DP ranks or `max_num_seqs` logs the
/// configuration again, once and at INFO, with them; one that changes
/// neither — a repeat, or one without `max_num_seqs`, which keeps the last
/// — logs nothing. The limits logged stay the configured ones, enabled or
/// not: the detected capacity never sets them.
#[test]
fn the_configuration_is_logged_again_only_when_the_detected_capacity_changes() {
    let request_limit = ExplicitLimits {
        engine_request_limit: Some(5),
        ..ExplicitLimits::default()
    };
    for (settings, limits) in [
        (ExplicitLimits::default(), ["unlimited", "unlimited", "0"]),
        (request_limit, ["5", "unlimited", "0"]),
    ] {
        let gate = BackendAdmissionGate::new(settings);
        for (report, detected) in [
            ((None, 0, 1), Some(["[0, 1)", "unavailable"])),
            ((Some(256), 0, 1), Some(["[0, 1)", "256"])),
            ((Some(256), 0, 1), None),
            ((None, 0, 1), None),
            ((Some(256), 4, 2), Some(["[4, 6)", "256"])),
            ((None, 4, 3), Some(["[4, 7)", "256"])),
            ((Some(128), 4, 3), Some(["[4, 7)", "128"])),
        ] {
            let ((), logged) = logged(tracing::Level::INFO, || {
                gate.record_engine_capacity(report.0, report.1, report.2)
            });
            let Some(detected) = detected else {
                assert_eq!(logged, "", "{report:?}");
                continue;
            };
            let lines: Vec<_> = logged.lines().collect();
            assert_eq!(lines.len(), 1, "{report:?}: {logged}");
            assert_configuration(lines[0], limits, detected);
        }
    }
}

/// Invalid settings and reports are still warned about, while the
/// configuration they leave in force is logged at INFO: an invalid setting
/// is passed over for the next source, and a report of zero `max_num_seqs`
/// or DP ranks changes nothing, so it logs no configuration.
#[test]
fn invalid_settings_and_reports_are_still_warned_about() {
    let (gate, created) = logged(tracing::Level::INFO, || {
        BackendAdmissionGate::new(explicit_from(&[
            (DYN_BACKEND_ADMISSION_ENGINE_REQUEST_LIMIT, "0"),
            (DYN_ENGINE_REQUEST_LIMIT, "5"),
        ]))
    });
    let lines: Vec<_> = created.lines().collect();
    assert_eq!(lines.len(), 2, "{created}");
    for expected in [
        "WARN",
        "Ignoring invalid backend admission setting",
        "env=\"DYN_BACKEND_ADMISSION_ENGINE_REQUEST_LIMIT\"",
    ] {
        assert!(lines[0].contains(expected), "{expected}: {created}");
    }
    assert_configuration(lines[1], ["5", "unlimited", "0"], ["unavailable"; 2]);

    let ((), reported) = logged(tracing::Level::INFO, || {
        gate.record_engine_capacity(Some(0), 0, 0)
    });
    let lines: Vec<_> = reported.lines().collect();
    assert_eq!(lines.len(), 2, "{reported}");
    for (line, expected) in lines
        .into_iter()
        .zip(["max_num_seqs of 0", "data_parallel_size of 0"])
    {
        assert!(
            line.contains("WARN") && line.contains(expected),
            "{expected}: {reported}"
        );
    }
}

///////////////////// RANK CLASSIFICATION /////////////////////

/// Start rank 4 serving two ranks serves 4 and 5. Both boundaries are
/// served; a rank below the start, at the exclusive end or beyond it falls
/// back to unspecified with a warning naming the rank and the range. A
/// missing rank is unspecified without a warning.
#[test]
fn supplied_ranks_are_used_only_inside_the_reported_range() {
    let served = RankRange { start: 4, count: 2 };
    assert_eq!(served.to_string(), "[4, 6)");
    assert_eq!(served.ranks().collect::<Vec<_>>(), [4, 5]);
    for supplied in [4, 5] {
        assert_eq!(
            classify(Some(supplied), Some(served)),
            (rank(supplied), None)
        );
    }
    for supplied in [0, 3, 6, 7, u32::MAX] {
        assert_eq!(
            classify(Some(supplied), Some(served)),
            (
                UNSPECIFIED,
                Some(RankFallback::OutOfRange { supplied, served })
            ),
            "{supplied}"
        );
    }
    assert_eq!(classify(None, Some(served)), (UNSPECIFIED, None));
}

/// Before the process reports its ranks every request is unspecified; a
/// supplied rank — even zero — warns that rank setup is unavailable rather
/// than establishing rank zero.
#[test]
fn every_request_is_unspecified_before_ranks_are_reported() {
    for supplied in [0, 3] {
        assert_eq!(
            classify(Some(supplied), None),
            (
                UNSPECIFIED,
                Some(RankFallback::RanksUnreported { supplied })
            )
        );
    }
    assert_eq!(classify(None, None), (UNSPECIFIED, None));
}

/// A single-rank process serves its one rank; any other supplied rank
/// falls back to unspecified with a warning, and a missing rank is
/// unspecified without one — never attributed to rank zero.
#[test]
fn a_single_rank_process_treats_other_ranks_as_unspecified() {
    let served = RankRange { start: 0, count: 1 };
    assert_eq!(classify(Some(0), Some(served)), (rank(0), None));
    assert_eq!(
        classify(Some(1), Some(served)),
        (
            UNSPECIFIED,
            Some(RankFallback::OutOfRange {
                supplied: 1,
                served
            })
        )
    );
    assert_eq!(classify(None, Some(served)), (UNSPECIFIED, None));
}

/// Everything the gate logs at warning level or above while `run` runs.
fn warnings_during(run: impl FnOnce()) -> String {
    logged(tracing::Level::WARN, run).1
}

/// What `run` returns, and everything the gate logs at `level` or above
/// while it runs.
fn logged<T>(level: tracing::Level, run: impl FnOnce() -> T) -> (T, String) {
    // Tracing caches each callsite's interest process-wide. While at most
    // one dispatcher is registered, it takes a new callsite's interest from
    // the registering thread's default alone, so a concurrent test without
    // a subscriber could disable a callsite this capture needs. A permanent
    // dispatcher that records nothing makes it consult every registered
    // dispatcher, this capture's included.
    static IDLE_DISPATCHER: OnceLock<tracing::Dispatch> = OnceLock::new();
    IDLE_DISPATCHER
        .get_or_init(|| tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default()));

    #[derive(Clone, Default)]
    struct Captured(Arc<std::sync::Mutex<Vec<u8>>>);

    impl std::io::Write for Captured {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let captured = Captured::default();
    let writer = captured.clone();
    let _interest_guard = crate::test_utils::tracing_interest_guard();
    let subscriber = tracing_subscriber::fmt()
        .with_writer(move || writer.clone())
        .with_ansi(false)
        .with_max_level(level)
        .finish();
    let returned = tracing::subscriber::with_default(subscriber, run);
    let logged = String::from_utf8(captured.0.lock().unwrap().clone()).unwrap();
    (returned, logged)
}

#[test]
fn getting_an_uninitialized_gate_logs_and_returns_an_error() {
    let holder = WorkerAdmissionGate::default();
    let (error, output) = logged(tracing::Level::ERROR, || {
        holder.get().err().expect("the gate is not initialized")
    });
    assert_eq!(error.error_type(), ErrorType::Internal);
    assert_eq!(
        error.message(),
        "Backend admission gate has not been initialized"
    );
    assert!(output.contains("ERROR"), "{output}");
    assert!(output.contains(error.message()), "{output}");
    assert!(
        holder.0.get().is_none(),
        "retrieval must not initialize the gate"
    );
}

/// A supplied rank the gate cannot use warns with the rank, and the range
/// once it is known — before the ranks are reported, and outside them on a
/// single-rank process — while a request without a rank warns about
/// nothing. Neither is rejected.
#[test]
fn only_an_unusable_supplied_rank_warns() {
    let gate = gate(4, 4, 0);
    let admit = |dp_rank| {
        let acquired = gate.acquire(None, dp_rank).now_or_never();
        permit(acquired.expect("admitted without waiting"))
    };

    let unreported = warnings_during(|| drop(admit(Some(0))));
    assert!(unreported.contains("WARN"), "{unreported}");
    assert!(unreported.contains("dp_rank=0"), "{unreported}");
    assert!(unreported.contains("not reported"), "{unreported}");

    gate.record_engine_capacity(None, 0, 1);
    let out_of_range = warnings_during(|| drop(admit(Some(1))));
    assert!(out_of_range.contains("dp_rank=1"), "{out_of_range}");
    assert!(
        out_of_range.contains("served_dp_ranks=[0, 1)"),
        "{out_of_range}"
    );

    assert_eq!(warnings_during(|| drop(admit(None))), "");
    assert_eq!(warnings_during(|| drop(admit(Some(0)))), "");
    assert_eq!(outcomes_at(&gate, UNSPECIFIED).3, 0, "never rejected");
}

/// The gate classifies with the ranks reported when the request arrives,
/// counts the fallback under `unspecified`, and admits it rather than
/// rejecting it for its rank.
#[tokio::test]
async fn the_gate_admits_fallback_ranks_as_unspecified() {
    let gate = gate(4, 4, 0);
    let before_ranks = permit(handoff(&gate, None, Some(4)).await);
    assert_eq!(before_ranks.rank, UNSPECIFIED);

    gate.record_engine_capacity(None, 4, 2);
    let served = permit(handoff(&gate, None, Some(5)).await);
    let below = permit(handoff(&gate, None, Some(3)).await);
    let at_end = permit(handoff(&gate, None, Some(6)).await);
    assert_eq!(
        (served.rank, below.rank, at_end.rank),
        (rank(5), UNSPECIFIED, UNSPECIFIED)
    );
    assert_eq!(occupancy(&gate, UNSPECIFIED), (3, 3, 0));
    assert_eq!(occupancy(&gate, rank(5)), (1, 1, 0));
    assert_eq!(outcomes_at(&gate, UNSPECIFIED), (3, 3, 0, 0, 0));
    assert_eq!(outcomes_at(&gate, rank(5)), (1, 1, 0, 0, 0));
}

///////////////////// DP-RANK COUNTING /////////////////////

impl DpRankCounts {
    /// `total` is always the ranks' counts plus the unspecified count.
    fn assert_consistent(&self) {
        assert_eq!(
            self.total,
            self.ranks.values().sum::<usize>() + self.unspecified,
            "{self:?}"
        );
    }
}

/// A specified request counts at its rank and in the total; an unspecified
/// one only in the total; release undoes exactly what was counted.
#[test]
fn specified_and_unspecified_requests_count_at_their_own_scopes() {
    let mut counts = DpRankCounts::new(Some(2), 3);
    counts.acquire(rank(1));
    counts.acquire(UNSPECIFIED);
    assert_eq!(
        (
            counts.count(rank(1)),
            counts.count(UNSPECIFIED),
            counts.total()
        ),
        (1, 1, 2)
    );
    assert_eq!(counts.count(rank(0)), 0);
    counts.assert_consistent();

    counts.release(UNSPECIFIED);
    assert_eq!(
        (
            counts.count(rank(1)),
            counts.count(UNSPECIFIED),
            counts.total()
        ),
        (1, 0, 1)
    );
    counts.release(rank(1));
    assert_eq!(counts.total(), 0);
    assert!(counts.ranks.is_empty(), "a drained rank is dropped");
    counts.assert_consistent();
}

/// The plan's example: three ranks with limit 2, one request per rank, then
/// an unspecified request and another rank-2 request give rank counts
/// `[1, 1, 2]`, unspecified `1`, and a process count of `5` of `6`.
#[test]
fn three_ranks_with_limit_two_share_their_aggregate_with_unspecified_work() {
    let mut counts = DpRankCounts::new(Some(2), 3);
    for rank_id in 0..3 {
        counts.acquire(rank(rank_id));
    }
    counts.acquire(UNSPECIFIED);
    assert!(counts.has_room(rank(2)));
    counts.acquire(rank(2));
    assert_eq!(
        (0..3).map(|r| counts.count(rank(r))).collect::<Vec<_>>(),
        [1, 1, 2]
    );
    assert_eq!(counts.count(UNSPECIFIED), 1);
    assert_eq!((counts.total(), counts.aggregate_limit), (5, Some(6)));
    counts.assert_consistent();

    // Rank 2 is at its own limit; the others and unspecified work still fit.
    assert!(!counts.has_room(rank(2)));
    assert!(counts.has_room(rank(0)));
    assert!(counts.has_room(UNSPECIFIED));
    // One more of anything exhausts the aggregate for everyone.
    counts.acquire(UNSPECIFIED);
    assert_eq!(counts.total(), 6);
    for at in [rank(0), rank(1), rank(2), UNSPECIFIED] {
        assert!(!counts.has_room(at), "{at:?}");
    }
    counts.assert_consistent();
}

/// The per-rank and aggregate boundaries are exact, and unspecified work
/// has no capacity beyond the aggregate.
#[test]
fn per_rank_and_aggregate_limits_bound_exactly() {
    let mut counts = DpRankCounts::new(Some(2), 2);
    counts.acquire(rank(7));
    assert!(counts.has_room(rank(7)));
    counts.acquire(rank(7));
    assert!(!counts.has_room(rank(7)), "rank 7 at its limit");
    assert!(counts.has_room(rank(8)));
    assert!(counts.has_room(UNSPECIFIED));

    counts.acquire(UNSPECIFIED);
    counts.acquire(UNSPECIFIED);
    assert_eq!(counts.total(), 4);
    assert!(
        !counts.has_room(rank(8)),
        "unspecified work used rank 8's share"
    );
    assert!(
        !counts.has_room(UNSPECIFIED),
        "and has nothing of its own beyond it"
    );

    counts.release(rank(7));
    assert!(counts.has_room(rank(7)) && counts.has_room(rank(8)));
    counts.assert_consistent();
}

/// An unlimited measure always has room, at every rank and worker-wide,
/// and still counts each request at its own scope.
#[test]
fn an_unlimited_measure_always_has_room_and_still_counts() {
    let mut counts = DpRankCounts::new(None, 2);
    for _ in 0..1_000 {
        counts.acquire(rank(7));
        counts.acquire(UNSPECIFIED);
    }
    assert!(counts.has_room(rank(7)) && counts.has_room(UNSPECIFIED));
    assert_eq!(
        (
            counts.count(rank(7)),
            counts.count(UNSPECIFIED),
            counts.total()
        ),
        (1_000, 1_000, 2_000)
    );
    counts.set_limits(None, 4);
    assert_eq!(counts.aggregate_limit, None);
    counts.assert_consistent();
}

/// New limits keep every count; a lower one only blocks until the counts
/// fall below it.
#[test]
fn changing_limits_keeps_every_count() {
    let mut counts = DpRankCounts::new(Some(4), 2);
    for _ in 0..3 {
        counts.acquire(rank(0));
    }
    counts.acquire(UNSPECIFIED);
    counts.set_limits(Some(1), 1);
    assert_eq!(
        (
            counts.count(rank(0)),
            counts.count(UNSPECIFIED),
            counts.total()
        ),
        (3, 1, 4)
    );
    assert!(!counts.has_room(rank(0)) && !counts.has_room(UNSPECIFIED));
    for _ in 0..3 {
        counts.release(rank(0));
    }
    assert!(
        !counts.has_room(UNSPECIFIED),
        "still at the lower aggregate"
    );
    counts.release(UNSPECIFIED);
    assert!(counts.has_room(rank(0)));
    counts.assert_consistent();
}

///////////////////// QUEUE STORAGE /////////////////////

/// A waiter whose arrival stands in for its identity.
fn waiter(arrival: u64) -> Waiter {
    Waiter {
        grant: oneshot::channel().0,
        arrival,
        context: None,
    }
}

impl QueueSlots {
    /// Arrivals in `fifo` from head to tail, checking every link both ways.
    fn arrivals(&self, fifo: &Fifo) -> Vec<u64> {
        let mut arrivals = Vec::new();
        let (mut prev, mut index) = (NIL, fifo.head);
        while index != NIL {
            let slot = self.slot(index);
            assert_eq!(slot.prev, prev, "backward link of slot {index}");
            arrivals.push(
                slot.waiter
                    .as_ref()
                    .expect("a linked slot is queued")
                    .arrival,
            );
            prev = index;
            index = slot.next;
        }
        assert_eq!(fifo.tail, prev, "tail");
        arrivals
    }

    /// Slots on the free list.
    fn free_slots(&self) -> usize {
        let (mut count, mut index) = (0, self.free);
        while index != NIL {
            assert!(self.slot(index).waiter.is_none());
            count += 1;
            index = self.slot(index).next;
        }
        count
    }
}

fn filled(slots: &mut QueueSlots, fifo: &mut Fifo, count: u64) -> Vec<QueueHandle> {
    (0..count)
        .map(|arrival| {
            slots
                .push_back(fifo, waiter(arrival))
                .unwrap_or_else(|_| panic!("room for {arrival}"))
        })
        .collect()
}

/// `A ↔ B ↔ C ↔ D`: removing `C` joins `B` and `D`; removing the head or
/// tail moves that end. The survivors keep FIFO order with intact links.
#[test]
fn removal_unlinks_exactly_one_entry_at_the_head_middle_or_tail() {
    let mut slots = QueueSlots::with_capacity(4);
    let mut fifo = Fifo::new();
    let handles = filled(&mut slots, &mut fifo, 4);

    assert_eq!(
        slots.remove(&mut fifo, handles[2]).map(|w| w.arrival),
        Some(2)
    );
    assert_eq!(slots.arrivals(&fifo), [0, 1, 3]);
    assert_eq!(
        slots.remove(&mut fifo, handles[0]).map(|w| w.arrival),
        Some(0)
    );
    assert_eq!(slots.arrivals(&fifo), [1, 3]);
    assert_eq!(
        slots.remove(&mut fifo, handles[3]).map(|w| w.arrival),
        Some(3)
    );
    assert_eq!(slots.arrivals(&fifo), [1]);
    assert_eq!(slots.pop_front(&mut fifo).map(|w| w.arrival), Some(1));
    assert!(fifo.is_empty() && slots.arrivals(&fifo).is_empty());
    assert_eq!(slots.free_slots(), 4, "every slot is reusable");
}

/// A handle is good for exactly one removal: once its entry leaves, by
/// removal or dequeue, it reaches nothing — not even the request that
/// reuses its slot.
#[test]
fn a_stale_handle_never_reaches_the_request_reusing_its_slot() {
    let mut slots = QueueSlots::with_capacity(1);
    let mut fifo = Fifo::new();
    let stale = slots.push_back(&mut fifo, waiter(0)).ok().unwrap();
    assert_eq!(slots.pop_front(&mut fifo).map(|w| w.arrival), Some(0));
    let reused = slots.push_back(&mut fifo, waiter(1)).ok().unwrap();
    assert_eq!(reused.slot, stale.slot, "the slot was reused");

    assert!(slots.remove(&mut fifo, stale).is_none());
    assert_eq!(slots.arrivals(&fifo), [1], "the newer request is untouched");
    assert_eq!(slots.remove(&mut fifo, reused).map(|w| w.arrival), Some(1));
    assert!(slots.remove(&mut fifo, reused).is_none(), "and only once");
}

/// Several FIFOs share the pool without touching each other's links.
#[test]
fn fifos_sharing_the_pool_stay_independent() {
    let mut slots = QueueSlots::with_capacity(6);
    let (mut even, mut odd) = (Fifo::new(), Fifo::new());
    let mut handles = Vec::new();
    for arrival in 0..6 {
        let fifo = if arrival % 2 == 0 {
            &mut even
        } else {
            &mut odd
        };
        handles.push(slots.push_back(fifo, waiter(arrival)).ok().unwrap());
    }
    assert!(
        slots.push_back(&mut even, waiter(6)).is_err(),
        "the pool is full"
    );
    assert_eq!(
        slots.remove(&mut odd, handles[3]).map(|w| w.arrival),
        Some(3)
    );
    assert_eq!(slots.arrivals(&even), [0, 2, 4]);
    assert_eq!(slots.arrivals(&odd), [1, 5]);
    // The freed slot goes to whichever queue needs it next.
    assert!(slots.push_back(&mut even, waiter(6)).is_ok());
    assert_eq!(slots.arrivals(&even), [0, 2, 4, 6]);
}

/// Every operation touches at most a fixed number of slots — itself and its
/// two neighbours — at the head, middle or tail of a queue of any length:
/// nothing scans.
#[test]
fn every_queue_operation_does_constant_work_at_any_length() {
    let cost = |length: u64, position: usize| {
        let mut slots = QueueSlots::with_capacity(length as usize);
        let mut fifo = Fifo::new();
        let handles = filled(&mut slots, &mut fifo, length);
        let before = slots.steps;
        slots.remove(&mut fifo, handles[position]).expect("queued");
        let removal = slots.steps - before;
        let before = slots.steps;
        slots.pop_front(&mut fifo).expect("queued");
        let dequeue = slots.steps - before;
        let before = slots.steps;
        slots.push_back(&mut fifo, waiter(u64::MAX)).ok().unwrap();
        (removal, dequeue, slots.steps - before)
    };
    for length in [8, 1_000, 100_000] {
        for position in [0, length as usize / 2, length as usize - 1] {
            let (removal, dequeue, enqueue) = cost(length, position);
            assert!(removal <= 3, "removal at {position} of {length}: {removal}");
            assert!(dequeue <= 2, "dequeue from {length}: {dequeue}");
            assert!(enqueue <= 2, "enqueue onto {length}: {enqueue}");
        }
    }
}

/// Repeated cancellation and replacement reuses the same storage, at
/// constant work per operation, and cancelling `k` entries costs O(k) in
/// total, whatever order they go in.
#[test]
fn cancellation_reuses_bounded_storage_with_linear_total_work() {
    const QUEUED: u64 = 4_096;
    let mut slots = QueueSlots::with_capacity(QUEUED as usize);
    let mut fifo = Fifo::new();
    let mut handles = filled(&mut slots, &mut fifo, QUEUED);

    // Churn: cancel one entry and queue its replacement, many times over.
    let before = slots.steps;
    for (round, arrival) in (0..10_000usize).zip(QUEUED..) {
        let index = (round * 7_919) % handles.len();
        slots.remove(&mut fifo, handles[index]).expect("queued");
        handles[index] = slots
            .push_back(&mut fifo, waiter(arrival))
            .ok()
            .expect("the freed slot is reused");
    }
    assert!(
        slots.steps - before <= 10_000 * 5,
        "constant work per churn"
    );
    assert_eq!(slots.capacity(), QUEUED as usize, "storage never grew");
    assert_eq!(slots.arrivals(&fifo).len(), QUEUED as usize);

    // Mass cancellation, in an order unrelated to the queue's.
    let before = slots.steps;
    for index in (0..handles.len()).map(|i| (i * 2_053) % handles.len()) {
        slots.remove(&mut fifo, handles[index]).expect("queued");
    }
    assert!(fifo.is_empty());
    assert!(
        slots.steps - before <= 3 * QUEUED as usize,
        "linear total work: {}",
        slots.steps - before
    );
    assert_eq!(slots.free_slots(), QUEUED as usize);
}

/// Growing the pool keeps every live handle and the queue's order.
#[test]
fn growing_the_pool_preserves_live_entries() {
    let mut slots = QueueSlots::with_capacity(2);
    let mut fifo = Fifo::new();
    let handles = filled(&mut slots, &mut fifo, 2);
    slots.reserve(5);
    slots.reserve(3);
    assert_eq!(slots.capacity(), 5, "never shrinks");
    let more: Vec<_> = (2..5)
        .map(|arrival| slots.push_back(&mut fifo, waiter(arrival)).ok().unwrap())
        .collect();
    assert_eq!(slots.arrivals(&fifo), [0, 1, 2, 3, 4]);
    assert_eq!(
        slots.remove(&mut fifo, handles[1]).map(|w| w.arrival),
        Some(1)
    );
    assert_eq!(slots.remove(&mut fifo, more[1]).map(|w| w.arrival), Some(3));
    assert_eq!(slots.arrivals(&fifo), [0, 2, 4]);
}

///////////////////// ENGINE LIMITS /////////////////////

/// The request limit is unlimited, but the one request still waiting holds
/// all the waiting capacity, so the next request queues until its wait
/// ends. The request that answered keeps its request capacity, which is
/// counted and published although unlimited.
#[tokio::test]
async fn the_waiting_limit_alone_holds_admission_until_a_wait_ends() {
    let gate = BackendAdmissionGate::new(ExplicitLimits {
        engine_request_waiting_limit: Some(1),
        request_queue_limit: Some(4),
        ..ExplicitLimits::default()
    });
    let mut waiting = permit(gate.acquire(None, None).await);
    let queued = spawn_queued_admit(&gate).await;
    assert_eq!(published(&gate), (1, 1, 1));

    waiting.end_waiting();
    let (admitted, source) = outcome(queued).await.expect("admitted from the queue");
    assert_eq!(source, AdmissionSource::Queue);
    assert_eq!(
        published(&gate),
        (2, 1, 0),
        "the answering request still holds request capacity"
    );

    drop((admitted, waiting));
    assert_eq!(published(&gate), (0, 0, 0));
}

/// The waiting limit is unlimited, and the one admitted request's wait has
/// ended, but it keeps its request capacity until it finishes. Waiting
/// occupancy is counted and published although unlimited.
#[tokio::test]
async fn the_request_limit_alone_holds_admission_until_a_request_finishes() {
    let gate = BackendAdmissionGate::new(ExplicitLimits {
        engine_request_limit: Some(1),
        request_queue_limit: Some(4),
        ..ExplicitLimits::default()
    });
    let mut running = permit(gate.acquire(None, None).await);
    running.end_waiting();
    let queued = spawn_queued_admit(&gate).await;
    assert_eq!(published(&gate), (1, 0, 1));

    drop(running);
    let (admitted, source) = outcome(queued).await.expect("admitted from the queue");
    assert_eq!(source, AdmissionSource::Queue);
    assert_eq!(published(&gate), (1, 1, 0));

    drop(admitted);
    assert_eq!(published(&gate), (0, 0, 0));
}

/// With both limits exhausted, an ended wait frees waiting capacity but
/// admits nothing while request capacity is still full.
#[tokio::test]
async fn an_ended_wait_admits_only_when_the_request_limit_has_room() {
    let gate = gate(2, 1, 4);
    let mut running = permit(gate.acquire(None, None).await);
    running.end_waiting();
    let mut waiting = permit(gate.acquire(None, None).await);
    let queued = spawn_queued_admit(&gate).await;
    assert_eq!(published(&gate), (2, 1, 1), "both limits are exhausted");

    waiting.end_waiting();
    assert_eq!(
        published(&gate),
        (2, 0, 1),
        "waiting capacity alone admits nothing"
    );

    drop(running);
    let (admitted, _) = outcome(queued).await.expect("admitted from the queue");
    assert_eq!(published(&gate), (2, 1, 0));

    drop((admitted, waiting));
    assert_eq!(published(&gate), (0, 0, 0));
}

/// The mirror case: a request that finishes frees request capacity but
/// admits nothing while waiting capacity is still full.
#[tokio::test]
async fn a_completion_admits_only_when_the_waiting_limit_has_room() {
    let gate = gate(2, 1, 4);
    let mut running = permit(gate.acquire(None, None).await);
    running.end_waiting();
    let mut waiting = permit(gate.acquire(None, None).await);
    let queued = spawn_queued_admit(&gate).await;
    assert_eq!(published(&gate), (2, 1, 1), "both limits are exhausted");

    drop(running);
    assert_eq!(
        published(&gate),
        (1, 1, 1),
        "request capacity alone admits nothing"
    );

    waiting.end_waiting();
    let (admitted, _) = outcome(queued).await.expect("admitted from the queue");
    assert_eq!(published(&gate), (2, 1, 0));

    drop((admitted, waiting));
    assert_eq!(published(&gate), (0, 0, 0));
}

/// Waiting capacity is released once, when the wait ends, however often
/// that is reported; request capacity is released once, at the end. A
/// second request holds both kinds throughout, so a repeated release would
/// show as a count below it rather than vanish at zero.
#[tokio::test]
async fn each_kind_of_capacity_is_released_exactly_once() {
    let gate = gate(10, 10, 0);
    let _held = permit(gate.acquire(None, None).await);
    let mut permit = permit(gate.acquire(None, None).await);
    assert_eq!(published(&gate), (2, 2, 0));

    permit.end_waiting();
    permit.end_waiting();
    assert_eq!(published(&gate), (2, 1, 0));

    drop(permit);
    assert_eq!(published(&gate), (1, 1, 0));
}

///////////////////// QUEUE /////////////////////

#[tokio::test]
async fn zero_queue_rejects_without_capacity_and_admits_after_release() {
    // Whichever engine limit is set, the other unlimited or not.
    for (request_limit, waiting_limit) in [(Some(1), Some(1)), (Some(1), None), (None, Some(1))] {
        let gate = BackendAdmissionGate::new(ExplicitLimits {
            engine_request_limit: request_limit,
            engine_request_waiting_limit: waiting_limit,
            request_queue_limit: Some(0),
        });
        let held = permit(gate.acquire(None, None).await);
        let overflow = gate
            .acquire(None, None)
            .now_or_never()
            .expect("must not wait");
        assert!(is_queue_full(&overflow));
        assert_eq!(published(&gate), (1, 1, 0));
        assert_eq!(rejections(&gate), 1);

        drop(held);
        let next = permit(
            gate.acquire(None, None)
                .now_or_never()
                .expect("capacity is free"),
        );
        assert_eq!(published(&gate), (1, 1, 0));
        drop(next);
        assert_eq!(published(&gate), (0, 0, 0));
    }
}

#[tokio::test]
async fn n_direct_admissions_then_exactly_q_queued_then_reject() {
    let gate = gate(2, 2, 3);
    let held = vec![
        permit(gate.acquire(None, None).await),
        permit(gate.acquire(None, None).await),
    ];
    let mut waiters = Vec::new();
    for _ in 0..3 {
        waiters.push(spawn_queued_admit(&gate).await);
    }
    assert_eq!(
        published(&gate),
        (2, 2, 3),
        "queued requests hold no engine capacity"
    );

    assert!(
        is_queue_full(&gate.acquire(None, None).await),
        "the Q+1th request must be shed"
    );
    assert_eq!(queued(&gate), 3, "a rejection must not consume queue space");

    drop(held);
    for waiter in waiters {
        drop(permit(outcome(waiter).await));
    }
    assert_eq!(published(&gate), (0, 0, 0));
}

#[tokio::test]
async fn queue_is_fifo_and_a_new_request_never_bypasses_an_older_waiter() {
    let gate = gate(1, 1, 8);
    let held = permit(gate.acquire(None, None).await);

    let order = Arc::new(Mutex::new(Vec::new()));
    let mut handles = Vec::new();
    // Each arrival joins behind the waiters already queued, so the last one
    // in must also be the last one served.
    for index in 0..5usize {
        let before = queued(&gate);
        handles.push(tokio::spawn({
            let gate = Arc::clone(&gate);
            let order = Arc::clone(&order);
            async move {
                let permit = permit(gate.acquire(None, None).await);
                order.lock().push(index);
                drop(permit);
            }
        }));
        await_queued(&gate, before + 1).await;
    }

    drop(held);
    for handle in handles {
        outcome(handle).await;
    }
    assert_eq!(
        *order.lock(),
        vec![0, 1, 2, 3, 4],
        "queued requests must be admitted oldest first"
    );
    assert_eq!(published(&gate), (0, 0, 0));
}

///////////////////// DP RANKS /////////////////////

/// A rank at its own limit queues its next request but never blocks
/// another rank, which is admitted directly while the aggregate has room.
#[tokio::test]
async fn a_full_rank_never_blocks_another_rank() {
    let gate = ranked_gate((1, 1, 2), 4, 2);
    let four = permit(gate.acquire(None, Some(4)).await);
    let queued_four = spawn_queued_at(&gate, Some(4), None).await;
    assert_eq!(occupancy(&gate, rank(4)), (1, 1, 1));

    let five = gate
        .acquire(None, Some(5))
        .now_or_never()
        .expect("rank 5 has room and must not wait");
    let (five, source) = five.expect("admitted");
    assert_eq!((five.rank, source), (rank(5), AdmissionSource::Direct));
    assert_eq!(occupancy(&gate, rank(5)), (1, 1, 0));

    drop(four);
    let (queued_four, source) = outcome(queued_four).await.expect("admitted");
    assert_eq!(
        (queued_four.rank, source),
        (rank(4), AdmissionSource::Queue)
    );
    drop((queued_four, five));
    assert_eq!(published(&gate), (0, 0, 0));
}

/// Each rank's queue is FIFO, and its queue limit is its own: a full queue
/// on one rank rejects there, and a release on one rank admits that rank's
/// oldest request and nothing from another rank's queue.
#[tokio::test]
async fn each_rank_has_its_own_fifo_and_queue_limit() {
    let gate = ranked_gate((1, 1, 2), 0, 2);
    let zero = permit(gate.acquire(None, Some(0)).await);
    let one = permit(gate.acquire(None, Some(1)).await);
    let zero_a = spawn_queued_at(&gate, Some(0), None).await;
    let one_a = spawn_queued_at(&gate, Some(1), None).await;
    let zero_b = spawn_queued_at(&gate, Some(0), None).await;
    let one_b = spawn_queued_at(&gate, Some(1), None).await;
    assert_eq!(occupancy(&gate, rank(0)), (1, 1, 2));
    assert_eq!(occupancy(&gate, rank(1)), (1, 1, 2));
    assert!(
        is_queue_full(&gate.acquire(None, Some(0)).await),
        "rank 0's queue is full"
    );
    assert_eq!(outcomes_at(&gate, rank(0)).3, 1, "rejected under rank 0");
    assert_eq!(outcomes_at(&gate, rank(1)).3, 0);

    // Releasing rank 0 admits rank 0's oldest request, and only that one.
    drop(zero);
    let zero_a = permit(outcome(zero_a).await);
    assert_eq!(zero_a.rank, rank(0));
    assert_eq!(occupancy(&gate, rank(0)), (1, 1, 1), "0b still waits");
    assert_eq!(occupancy(&gate, rank(1)), (1, 1, 2), "rank 1 is untouched");

    drop(one);
    let one_a = permit(outcome(one_a).await);
    assert_eq!(one_a.rank, rank(1));
    assert_eq!(occupancy(&gate, rank(1)), (1, 1, 1), "1b still waits");

    drop(zero_a);
    assert_eq!(permit(outcome(zero_b).await).rank, rank(0));
    drop(one_a);
    assert_eq!(permit(outcome(one_b).await).rank, rank(1));
    assert_eq!(published(&gate), (0, 0, 0));
}

/// Unspecified work shares the aggregate with every rank and has no
/// capacity of its own, so it interferes both ways: it can use a rank's
/// unused share, and a rank can use what unspecified work leaves.
#[tokio::test]
async fn unspecified_and_ranked_work_share_the_aggregate_both_ways() {
    let gate = ranked_gate((2, 2, 0), 0, 2);
    // Unspecified work fills the aggregate of 4 by itself.
    let unspecified: Vec<_> = futures::future::join_all((0..4).map(|_| gate.acquire(None, None)))
        .await
        .into_iter()
        .map(permit)
        .collect();
    assert_eq!(occupancy(&gate, UNSPECIFIED), (4, 4, 0));
    assert!(
        is_queue_full(&gate.acquire(None, Some(0)).await),
        "rank 0 is empty, but unspecified work used its share"
    );
    assert!(is_queue_full(&gate.acquire(None, None).await));

    // Freed aggregate capacity goes to ranked work, up to the rank's own limit.
    drop(unspecified);
    let ranked: Vec<_> = futures::future::join_all((0..2).map(|_| gate.acquire(None, Some(1))))
        .await
        .into_iter()
        .map(permit)
        .collect();
    assert!(
        is_rank_full(&gate.acquire(None, Some(1)).await, 1),
        "rank 1 is at its own limit, but the aggregate has room for other work"
    );
    let more_unspecified: Vec<_> =
        futures::future::join_all((0..2).map(|_| gate.acquire(None, None)))
            .await
            .into_iter()
            .map(permit)
            .collect();
    assert!(
        is_queue_full(&gate.acquire(None, Some(0)).await),
        "rank 1 and unspecified work together fill the aggregate"
    );
    assert_eq!(gate.state.lock().engine_requests.total(), 4);
    drop((ranked, more_unspecified));
    assert_eq!(published(&gate), (0, 0, 0));
}

/// Unspecified requests queue in their own FIFO against the aggregate queue
/// limit only, consuming the same capacity as every rank's queue.
#[tokio::test]
async fn unspecified_requests_queue_against_the_aggregate_queue_limit() {
    let gate = ranked_gate((1, 1, 1), 0, 2);
    let held: Vec<_> = futures::future::join_all([Some(0), Some(1)].map(|r| gate.acquire(None, r)))
        .await
        .into_iter()
        .map(permit)
        .collect();
    // Aggregate queue limit 2: two unspecified requests fill it.
    let first = spawn_queued_at(&gate, None, None).await;
    let second = spawn_queued_at(&gate, None, None).await;
    assert_eq!(occupancy(&gate, UNSPECIFIED).2, 2);
    assert!(
        is_queue_full(&gate.acquire(None, Some(0)).await),
        "rank 0's queue is empty, but the aggregate queue is full"
    );
    drop(held);
    for waiter in [first, second] {
        assert_eq!(permit(outcome(waiter).await).rank, UNSPECIFIED);
    }
    assert_eq!(published(&gate), (0, 0, 0));
}

/// A refusal names its rank exactly while the worker could still take
/// other work, by either path: entering the engine, or queueing. Once it
/// could do neither, every refusal is the whole worker's, as an
/// unspecified request's always is — including one naming a rank the
/// worker does not serve.
#[tokio::test]
async fn a_refusal_names_its_rank_only_while_the_worker_can_take_other_work() {
    // Without queues the aggregate queue is always full, yet rank 5 can
    // still enter the engine while rank 4 is at its own limit.
    let gate = ranked_gate((1, 1, 0), 4, 2);
    let four = permit(gate.acquire(None, Some(4)).await);
    assert!(is_rank_full(&gate.acquire(None, Some(4)).await, 4));
    let five = permit(
        gate.acquire(None, Some(5))
            .now_or_never()
            .expect("rank 5 enters"),
    );
    for dp_rank in [Some(4), Some(5), None] {
        assert!(
            is_queue_full(&gate.acquire(None, dp_rank).await),
            "{dp_rank:?}"
        );
    }
    drop((four, five));

    let gate = ranked_gate((1, 1, 1), 4, 2);
    let four = permit(gate.acquire(None, Some(4)).await);
    let queued_four = spawn_queued_at(&gate, Some(4), None).await;
    assert!(is_rank_full(&gate.acquire(None, Some(4)).await, 4));
    let five = permit(
        gate.acquire(None, Some(5))
            .now_or_never()
            .expect("rank 5 enters"),
    );
    // The aggregate engine limits are full now, but other work can queue.
    assert!(is_rank_full(&gate.acquire(None, Some(4)).await, 4));
    let queued_five = spawn_queued_at(&gate, Some(5), None).await;
    for dp_rank in [Some(4), Some(5), None, Some(6)] {
        assert!(
            is_queue_full(&gate.acquire(None, dp_rank).await),
            "{dp_rank:?}"
        );
    }
    assert_eq!(
        outcomes_at(&gate, rank(4)).3,
        3,
        "each counted under rank 4"
    );
    assert_eq!(outcomes_at(&gate, rank(5)).3, 1);
    assert_eq!(outcomes_at(&gate, UNSPECIFIED).3, 2);

    drop(four);
    let queued_four = permit(outcome(queued_four).await);
    drop(five);
    drop((queued_four, permit(outcome(queued_five).await)));
    assert_eq!(published(&gate), (0, 0, 0));
}

/// Queue storage that could not grow refuses requests the queue limits
/// would still take, and blocks queueing for every rank alike, not just
/// the refused request's: such a refusal names its rank only while other
/// work can still enter the engine.
#[tokio::test]
async fn a_refusal_for_want_of_queue_storage_names_its_rank_only_while_other_work_can_enter() {
    let gate = ranked_gate((1, 1, 2), 4, 2);
    // As if growing it had failed: one slot, under a worker-wide queue
    // limit of four.
    gate.state.lock().slots = QueueSlots::with_capacity(1);
    let four = permit(gate.acquire(None, Some(4)).await);
    let queued_four = spawn_queued_at(&gate, Some(4), None).await;
    assert!(is_rank_full(&gate.acquire(None, Some(4)).await, 4));
    let five = permit(
        gate.acquire(None, Some(5))
            .now_or_never()
            .expect("rank 5 enters"),
    );
    for dp_rank in [Some(5), None] {
        assert!(
            is_queue_full(&gate.acquire(None, dp_rank).await),
            "{dp_rank:?}"
        );
    }
    assert_eq!(queued(&gate), 1);

    drop(four);
    let queued_four = permit(outcome(queued_four).await);
    drop((five, queued_four));
    assert_eq!(published(&gate), (0, 0, 0));
}

/// Released capacity goes to the oldest request that can use it, across
/// queues: an older unspecified request goes before a younger ranked one.
#[tokio::test]
async fn released_capacity_goes_to_the_oldest_eligible_request_across_queues() {
    let gate = ranked_gate((2, 2, 4), 0, 1);
    let held: Vec<_> = futures::future::join_all((0..2).map(|_| gate.acquire(None, Some(0))))
        .await
        .into_iter()
        .map(permit)
        .collect();
    let older_unspecified = spawn_queued_at(&gate, None, None).await;
    let younger_ranked = spawn_queued_at(&gate, Some(0), None).await;

    let mut held = held.into_iter();
    drop(held.next());
    let admitted = permit(outcome(older_unspecified).await);
    assert_eq!(admitted.rank, UNSPECIFIED);
    assert_eq!(
        occupancy(&gate, rank(0)).2,
        1,
        "the younger request still waits"
    );
    drop(admitted);
    assert_eq!(permit(outcome(younger_ranked).await).rank, rank(0));
}

/// For each occupancy gauge, every served rank and `unspecified` have their
/// own series, and the series sum to the process occupancy without double
/// counting.
#[tokio::test]
async fn each_gauge_has_a_series_per_served_rank_and_unspecified() {
    let gate = ranked_gate((1, 1, 2), 4, 2);
    let four = permit(gate.acquire(None, Some(4)).await);
    let mut five = permit(gate.acquire(None, Some(5)).await);
    five.end_waiting();
    let queued_four = spawn_queued_at(&gate, Some(4), None).await;
    let unspecified_queued = spawn_queued_at(&gate, None, None).await;

    assert_eq!(published_at(&gate, rank(4)), (1, 1, 1));
    assert_eq!(published_at(&gate, rank(5)), (1, 0, 0));
    assert_eq!(published_at(&gate, UNSPECIFIED), (0, 0, 1));
    let state_totals = {
        let state = gate.state.lock();
        (
            state.engine_requests.total() as i64,
            state.engine_requests_waiting.total() as i64,
            state.queued.total() as i64,
        )
    };
    assert_eq!(published(&gate), state_totals);
    assert_eq!(published(&gate), (2, 1, 2));
    let labels: std::collections::BTreeSet<String> = gate
        .state
        .lock()
        .series
        .keys()
        .map(|rank| rank.label())
        .collect();
    assert_eq!(
        labels,
        ["4", "5", "unspecified"].map(String::from).into(),
        "served ranks and unspecified, and no aggregate series"
    );

    drop((four, five));
    drop(permit(outcome(queued_four).await));
    drop(permit(outcome(unspecified_queued).await));
    assert_eq!(published(&gate), (0, 0, 0));
    for at in [rank(4), rank(5), UNSPECIFIED] {
        assert_eq!(published_at(&gate, at), (0, 0, 0), "{at:?}");
    }
}

///////////////////// REPORTS WITH LIVE REQUESTS /////////////////////

/// Unspecified requests admitted or queued before ranks are reported keep
/// their unspecified accounting and label once ranks arrive, and release
/// exactly what they took.
#[tokio::test]
async fn requests_keep_their_classification_when_ranks_arrive() {
    let gate = gate(1, 1, 2);
    let early = permit(gate.acquire(None, Some(0)).await);
    let early_queued = spawn_queued_at(&gate, Some(0), None).await;
    assert_eq!(occupancy(&gate, UNSPECIFIED), (1, 1, 1));

    // Two ranks double the aggregate, which admits the queued request at
    // once — still as unspecified work, not reassigned to rank 0.
    gate.record_engine_capacity(Some(1), 0, 2);
    let early_queued = permit(outcome(early_queued).await);
    assert_eq!(early_queued.rank, UNSPECIFIED);
    assert_eq!(occupancy(&gate, UNSPECIFIED), (2, 2, 0));
    assert_eq!(occupancy(&gate, rank(0)), (0, 0, 0));
    assert_eq!(published_at(&gate, UNSPECIFIED), (2, 2, 0));
    assert_eq!(published_at(&gate, rank(0)), (0, 0, 0));

    // Unspecified work now fills the aggregate, so ranked work waits for
    // it, and enters once unspecified work releases exactly what it held.
    let ranked = spawn_queued_at(&gate, Some(0), None).await;
    drop(early);
    let ranked = permit(outcome(ranked).await);
    assert_eq!(ranked.rank, rank(0));
    assert_eq!(occupancy(&gate, UNSPECIFIED), (1, 1, 0));
    assert_eq!(occupancy(&gate, rank(0)), (1, 1, 0));
    drop((early_queued, ranked));
    assert_eq!(published(&gate), (0, 0, 0));
}

/// A late rank report raises the worker-wide limits and admits queued work
/// at once; a lower rank count evicts nothing and admits again only once
/// occupancy falls below it. Queue handles and permits survive both.
#[tokio::test]
async fn rank_count_changes_never_disturb_live_requests() {
    let gate = ranked_gate((1, 1, 2), 0, 1);
    let held = permit(gate.acquire(None, None).await);
    let first = spawn_queued_at(&gate, None, None).await;
    let second = spawn_queued_at(&gate, None, None).await;
    assert_eq!(occupancy(&gate, UNSPECIFIED), (1, 1, 2));

    // Three ranks: both queued requests now fit.
    gate.record_engine_capacity(None, 0, 3);
    let first = permit(outcome(first).await);
    let second = permit(outcome(second).await);
    assert_eq!(occupancy(&gate, UNSPECIFIED), (3, 3, 0));

    // One rank again, below occupancy: nothing is evicted, and a new
    // request queues until occupancy is below the new limit.
    gate.record_engine_capacity(None, 0, 1);
    assert_eq!(occupancy(&gate, UNSPECIFIED), (3, 3, 0));
    let third = spawn_queued_at(&gate, None, None).await;
    drop(held);
    drop(first);
    assert_eq!(
        occupancy(&gate, UNSPECIFIED),
        (1, 1, 1),
        "still at the lower limit"
    );
    drop(second);
    let third = permit(outcome(third).await);
    assert_eq!(occupancy(&gate, UNSPECIFIED), (1, 1, 0));
    drop(third);
    assert_eq!(published(&gate), (0, 0, 0));
}

/// Changing the rank count rescales the aggregate once; a rank no longer
/// served keeps its live requests, admitted and queued, under its own label
/// until they finish, while new requests naming it fall back to
/// unspecified.
#[tokio::test]
async fn rank_changes_keep_requests_under_the_rank_they_were_admitted_as() {
    let gate = ranked_gate((1, 1, 1), 0, 3);
    assert_eq!(gate.state.lock().engine_requests.aggregate_limit, Some(3));
    let two = permit(gate.acquire(None, Some(2)).await);
    let queued_two = spawn_queued_at(&gate, Some(2), None).await;

    gate.record_engine_capacity(None, 0, 2);
    assert_eq!(gate.state.lock().engine_requests.aggregate_limit, Some(2));
    assert_eq!(occupancy(&gate, rank(2)), (1, 1, 1));
    let fallback = permit(gate.acquire(None, Some(2)).await);
    assert_eq!(fallback.rank, UNSPECIFIED, "rank 2 is no longer served");

    drop(two);
    let queued_two = permit(outcome(queued_two).await);
    assert_eq!(queued_two.rank, rank(2));
    assert_eq!(published_at(&gate, rank(2)), (1, 1, 0));
    drop((queued_two, fallback));
    assert_eq!(published(&gate), (0, 0, 0));
}

///////////////////// SCHEDULE /////////////////////

impl GateState {
    /// The schedule holds exactly the head of every queue whose rank's own
    /// limits have room, under that head's arrival, and each queue records
    /// the arrival it is scheduled under; no queue is empty or out of FIFO
    /// order; and no scheduled head is left waiting while the process-wide
    /// limits have room.
    fn assert_schedule_exact(&self) {
        let mut expected = BTreeMap::new();
        for (&rank, fifo) in &self.queues {
            let arrivals = self.slots.arrivals(fifo);
            assert!(!arrivals.is_empty(), "{rank:?}: an empty queue is dropped");
            assert!(arrivals.is_sorted(), "{rank:?}: FIFO order {arrivals:?}");
            let scheduled = self.has_rank_engine_room(rank).then_some(arrivals[0]);
            assert_eq!(fifo.scheduled, scheduled, "{rank:?}");
            expected.extend(scheduled.map(|arrival| (arrival, rank)));
        }
        assert_eq!(self.schedule, expected);
        assert!(
            self.schedule.is_empty() || !self.has_aggregate_engine_room(),
            "a scheduled head is left waiting while the gate has room: {:?}",
            self.schedule
        );
    }
}

/// The schedule, oldest first, once it is checked exact.
fn scheduled(gate: &Arc<BackendAdmissionGate>) -> Vec<(u64, AdmissionRank)> {
    let state = gate.state.lock();
    state.assert_schedule_exact();
    state
        .schedule
        .iter()
        .map(|(&arrival, &rank)| (arrival, rank))
        .collect()
}

/// Queues the scheduler has examined so far.
fn schedule_steps(gate: &Arc<BackendAdmissionGate>) -> usize {
    gate.state.lock().schedule_steps
}

/// A request waiting in its FIFO, polled only when a test asks.
type QueuedRequest = Pin<Box<dyn Future<Output = Acquired>>>;

/// A request for `dp_rank` that joins its FIFO: polled exactly once, so it
/// registers there, and never again until a test asks, so the gate's
/// decisions about it can be read one at a time without spawning.
fn queue_at(
    gate: &Arc<BackendAdmissionGate>,
    dp_rank: Option<u32>,
    context: Option<Arc<dyn AsyncEngineContext>>,
) -> QueuedRequest {
    let gate = Arc::clone(gate);
    let mut request: QueuedRequest =
        Box::pin(async move { gate.acquire(context.as_ref(), dp_rank).await });
    assert!(
        (&mut request).now_or_never().is_none(),
        "the request must queue"
    );
    request
}

/// The gate's decision on a queued request, if it has made one.
fn decided(request: &mut QueuedRequest) -> Option<Acquired> {
    request.now_or_never()
}

/// While only the process-wide limits are full, the head of every queue
/// whose rank has room stays scheduled, so process-wide room freed by any
/// request — unspecified, or of another rank — goes straight to the oldest
/// of them, across rank and unspecified queues alike, while an older head
/// whose own rank is full waits for that rank to free room. A head admitted
/// hands its queue to the request behind it, under its own arrival.
#[tokio::test]
async fn freed_process_wide_room_goes_to_the_oldest_scheduled_head() {
    let gate = ranked_gate((1, 1, 4), 0, 3);
    let zero = permit(handoff(&gate, None, Some(0)).await);
    let unspecified = permit(handoff(&gate, None, None).await);
    let two = permit(handoff(&gate, None, Some(2)).await);
    // Oldest first: rank 0's request, whose rank is full; rank 1's;
    // unspecified; and rank 1's again, behind its first.
    let mut queued_zero = queue_at(&gate, Some(0), None);
    let mut queued_one = queue_at(&gate, Some(1), None);
    let mut queued_unspecified = queue_at(&gate, None, None);
    let mut queued_one_again = queue_at(&gate, Some(1), None);
    assert_eq!(
        scheduled(&gate),
        [(1, rank(1)), (2, UNSPECIFIED)],
        "heads stay scheduled while only the process is full"
    );

    drop(unspecified);
    let one = permit(decided(&mut queued_one).expect("unspecified work's room"));
    assert_eq!(one.rank, rank(1));
    assert!(decided(&mut queued_zero).is_none());
    assert!(decided(&mut queued_unspecified).is_none());
    assert_eq!(
        scheduled(&gate),
        [(2, UNSPECIFIED)],
        "rank 1 is full, so the head behind its first waits unscheduled"
    );

    drop(two);
    let unspecified = permit(decided(&mut queued_unspecified).expect("rank 2's room"));
    assert_eq!(unspecified.rank, UNSPECIFIED);
    assert!(scheduled(&gate).is_empty(), "ranks 0 and 1 are full");

    drop(zero);
    let zero = permit(decided(&mut queued_zero).expect("rank 0's own room"));
    assert_eq!(zero.rank, rank(0));
    drop(one);
    let one = permit(decided(&mut queued_one_again).expect("rank 1's own room"));
    assert_eq!(one.rank, rank(1));
    assert!(scheduled(&gate).is_empty());

    drop((zero, one, unspecified));
    assert_eq!(published(&gate), (0, 0, 0));
    assert!(gate.state.lock().queues.is_empty());
}

/// Cancelling a queued head hands the schedule to the request behind it,
/// under that request's own arrival, and cancelling one behind the head
/// changes nothing; an offer the scheduled head refuses is refunded to the
/// oldest scheduled head of any queue.
#[tokio::test]
async fn cancelled_heads_and_refused_offers_keep_the_schedule_exact() {
    let gate = ranked_gate((2, 2, 4), 0, 2);
    // Rank 1 and unspecified work fill the process; rank 0 has room of its
    // own.
    let mut held: Vec<_> = futures::future::join_all(
        [Some(1), Some(1), None, None].map(|dp_rank| handoff(&gate, None, dp_rank)),
    )
    .await
    .into_iter()
    .map(permit)
    .collect();
    let controllers: Vec<_> = (0..3).map(|_| stoppable()).collect();
    let mut zero: Vec<_> = controllers
        .iter()
        .map(|(_, context)| queue_at(&gate, Some(0), Some(Arc::clone(context))))
        .collect();
    let mut later_unspecified = queue_at(&gate, None, None);
    assert_eq!(scheduled(&gate), [(0, rank(0)), (3, UNSPECIFIED)]);

    controllers[1].0.stop_generating();
    assert!(is_cancelled(&decided(&mut zero[1]).expect("observed")));
    assert_eq!(
        scheduled(&gate),
        [(0, rank(0)), (3, UNSPECIFIED)],
        "a request behind the head changes nothing"
    );
    controllers[0].0.stop_generating();
    assert!(is_cancelled(&decided(&mut zero[0]).expect("observed")));
    assert_eq!(
        scheduled(&gate),
        [(2, rank(0)), (3, UNSPECIFIED)],
        "the request behind the head takes its place, under its own arrival"
    );

    // Unspecified work frees room, offered to rank 0's head, whose caller
    // then leaves: the refund goes to the oldest scheduled head left.
    drop(held.pop());
    assert_eq!(occupancy(&gate, rank(0)), (1, 1, 0), "offered");
    controllers[2].0.stop_generating();
    assert!(is_cancelled(&decided(&mut zero[2]).expect("observed")));
    let later = permit(decided(&mut later_unspecified).expect("refunded room"));
    assert_eq!(later.rank, UNSPECIFIED);
    assert!(scheduled(&gate).is_empty());
    assert_eq!(cancellations(&gate), 3);

    drop((held, later));
    assert_eq!(published(&gate), (0, 0, 0));
}

/// A change of ranks reschedules every queue, including the queue of a
/// rank no longer served, whose requests keep their rank and their place
/// in the schedule. A higher rank count admits the oldest heads its
/// worker-wide room fits, a retired rank's among them; a lower one evicts
/// nothing.
#[tokio::test]
async fn rank_changes_reschedule_every_queue_including_retired_ranks() {
    let gate = ranked_gate((2, 2, 4), 0, 3);
    // Ranks 2 and 0 and unspecified work fill the worker-wide limits, while
    // each rank keeps room of its own.
    let held: Vec<_> = futures::future::join_all(
        [Some(2), Some(0), None, None, None, None].map(|dp_rank| handoff(&gate, None, dp_rank)),
    )
    .await
    .into_iter()
    .map(permit)
    .collect();
    let mut two = queue_at(&gate, Some(2), None);
    let mut zero = queue_at(&gate, Some(0), None);
    let mut two_again = queue_at(&gate, Some(2), None);
    assert_eq!(
        scheduled(&gate),
        [(0, rank(2)), (1, rank(0))],
        "heads stay scheduled while only the process is full"
    );

    // Rank 2 is retired; its queue stays, under its own rank, and still
    // scheduled, while the process is still full.
    gate.record_engine_capacity(None, 0, 2);
    assert_eq!(scheduled(&gate), [(0, rank(2)), (1, rank(0))]);
    assert_eq!(occupancy(&gate, rank(2)), (1, 1, 2));

    // Ranks 3 to 6 alone are served now, which retires rank 0 too, with
    // room for two more worker-wide: they go to the two oldest heads,
    // retired rank 2's, which fills its rank, and retired rank 0's, each
    // under its own rank.
    gate.record_engine_capacity(None, 3, 4);
    let admitted_two = permit(decided(&mut two).expect("the oldest scheduled head"));
    let admitted_zero = permit(decided(&mut zero).expect("the next oldest"));
    assert_eq!((admitted_two.rank, admitted_zero.rank), (rank(2), rank(0)));
    assert!(
        scheduled(&gate).is_empty(),
        "rank 2 is full, so the head behind its first waits unscheduled"
    );

    // Back below occupancy: nothing is evicted.
    gate.record_engine_capacity(None, 3, 2);
    assert!(decided(&mut two_again).is_none());
    assert_eq!(occupancy(&gate, rank(2)), (2, 2, 1));
    assert_eq!(occupancy(&gate, rank(0)), (2, 2, 0));

    drop(two_again);
    drop((held, admitted_two, admitted_zero));
    assert_eq!(published(&gate), (0, 0, 0));
    assert!(scheduled(&gate).is_empty());
}

/// Admitting from the queues examines only the queues the transition
/// changes, however many wait: freeing process-wide room examines just the
/// admitted head's queue, picked and then rescheduled, with 8 queues
/// waiting or 1,024. Only a change of limits or ranks examines every queue,
/// once.
#[tokio::test]
async fn a_transition_examines_only_the_queues_it_changes() {
    for ranks in [8u32, 1_024] {
        let gate = ranked_gate((1, 1, 1), 0, ranks);
        // Unspecified work fills the process, so every rank's request
        // queues with room of its own, and every head is scheduled.
        let mut held: Vec<_> = (0..ranks)
            .map(|_| permit(gate.acquire(None, None).now_or_never().expect("room")))
            .collect();
        // Queued from the highest rank down, so the oldest head is not the
        // lowest rank.
        let mut queued: Vec<_> = (0..ranks)
            .rev()
            .map(|dp_rank| queue_at(&gate, Some(dp_rank), None))
            .collect();
        assert_eq!(scheduled(&gate).len(), ranks as usize);

        for (index, request) in queued.iter_mut().enumerate().take(3) {
            let before = schedule_steps(&gate);
            drop(held.pop());
            assert_eq!(
                schedule_steps(&gate) - before,
                2,
                "{ranks} queues: only the admitted head's queue is examined"
            );
            let admitted = permit(decided(request).expect("the oldest head"));
            assert_eq!(admitted.rank, rank(ranks - 1 - index as u32));
            held.push(admitted);
        }

        let queues = gate.state.lock().queues.len();
        let before = schedule_steps(&gate);
        gate.record_engine_capacity(None, 0, ranks + 1);
        assert_eq!(
            schedule_steps(&gate) - before,
            queues + 2,
            "{ranks} queues: a change of ranks examines every queue once, then admits \
             the one head it made room for"
        );
        assert_eq!(scheduled(&gate).len(), queues - 1);

        drop(queued);
        drop(held);
        assert_eq!(published(&gate), (0, 0, 0));
    }
}

/// The schedule stays exact through any sequence of transitions: arrivals
/// with and without a usable rank, admissions, ended waits, completions,
/// cancellations observed while queued or first seen at the dequeue,
/// refused offers, abandoned waiters, and reports that raise, lower and
/// retire ranks. Every request is accounted for once at the end, with both
/// engine limits set, and with either one unlimited.
#[tokio::test]
async fn the_schedule_stays_exact_through_every_kind_of_transition() {
    for (request_limit, waiting_limit) in [(Some(2), Some(1)), (None, Some(1)), (Some(1), None)] {
        let gate = BackendAdmissionGate::new(ExplicitLimits {
            engine_request_limit: request_limit,
            engine_request_waiting_limit: waiting_limit,
            request_queue_limit: Some(2),
        });
        // The driver polls every request itself, all within this one task
        // poll, so Tokio's cooperative budget must not apply: spent, it
        // would leave a granted request pending until it was cancelled.
        tokio::task::unconstrained(async { fuzz_the_schedule(&gate) }).await;
    }
}

/// Drive `gate` through random transitions, checking its schedule and
/// counts after each, then drain it and check every request's outcome.
fn fuzz_the_schedule(gate: &Arc<BackendAdmissionGate>) {
    let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next = |bound: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % bound as u64) as usize
    };
    let mut permits: Vec<EnginePermit> = Vec::new();
    let mut waiting: Vec<(QueuedRequest, Arc<Controller>)> = Vec::new();
    for _ in 0..5_000 {
        match next(8) {
            0 | 1 => {
                let dp_rank = match next(6) {
                    5 => None,
                    dp_rank => Some(dp_rank as u32),
                };
                let (controller, context) = stoppable();
                let arriving = Arc::clone(gate);
                let mut request: QueuedRequest =
                    Box::pin(async move { handoff(&arriving, Some(&context), dp_rank).await });
                match (&mut request).now_or_never() {
                    Some(Ok((permit, _))) => permits.push(permit),
                    Some(Err(_)) => {}
                    None => waiting.push((request, controller)),
                }
            }
            2 if !permits.is_empty() => {
                permits.swap_remove(next(permits.len()));
            }
            3 if !permits.is_empty() => {
                let index = next(permits.len());
                permits[index].end_waiting();
            }
            4 if !waiting.is_empty() => {
                let index = next(waiting.len());
                waiting[index].1.stop_generating();
            }
            5 if !waiting.is_empty() => {
                // Abandoned: the whole waiting future is dropped.
                drop(waiting.swap_remove(next(waiting.len())));
            }
            6 => waiting.retain_mut(|(request, _)| match decided(request) {
                Some(Ok((permit, _))) => {
                    permits.push(permit);
                    false
                }
                Some(Err(_)) => false,
                None => true,
            }),
            7 => {
                let max_num_seqs = 1 + next(3) as u64;
                let rank_count = 1 + next(4) as u32;
                gate.record_engine_capacity(Some(max_num_seqs), 0, rank_count);
            }
            _ => {}
        }
        let state = gate.state.lock();
        state.assert_schedule_exact();
        for counts in [
            &state.engine_requests,
            &state.engine_requests_waiting,
            &state.queued,
        ] {
            counts.assert_consistent();
        }
    }

    drop(waiting);
    drop(permits);
    assert_eq!(published(gate), (0, 0, 0));
    assert!(scheduled(gate).is_empty());
    let counted = outcomes(gate);
    let (received, direct, queue, rejected, cancelled) = counted;
    assert_eq!(received, direct + queue + rejected + cancelled);
    let limits = gate.state.lock().limits;
    assert!(
        direct > 0 && queue > 0 && rejected > 0 && cancelled > 0,
        "every outcome occurs under {limits:?}: {counted:?}"
    );
}

///////////////////// CANCELLATION AND REFUND /////////////////////

/// An already-cancelled arrival neither queues nor enters the engine, and
/// counts one cancellation under its rank — not a rejection.
#[tokio::test]
async fn an_already_cancelled_arrival_is_neither_queued_nor_admitted() {
    let gate = ranked_gate((1, 1, 4), 0, 1);
    let (controller, context) = stoppable();
    controller.stop_generating();
    let refused = gate.acquire(Some(&context), Some(0)).await;
    assert!(is_cancelled(&refused));
    assert_eq!(published(&gate), (0, 0, 0));
    assert_eq!(outcomes_at(&gate, rank(0)), (1, 0, 0, 0, 1));

    // Also when the gate is full and it would otherwise have queued.
    let _held = permit(handoff(&gate, None, Some(0)).await);
    assert!(is_cancelled(&gate.acquire(Some(&context), Some(0)).await));
    assert_eq!(queued(&gate), 0);
    assert_eq!(outcomes_at(&gate, rank(0)), (3, 1, 0, 0, 2));
}

#[tokio::test]
async fn a_dropped_queued_waiter_frees_its_queue_place_immediately() {
    let gate = gate(1, 1, 1);
    let held = permit(gate.acquire(None, None).await);

    let waiter = spawn_queued_admit(&gate).await;
    assert!(
        is_queue_full(&gate.acquire(None, None).await),
        "queue is full"
    );

    waiter.abort();
    let _ = waiter.await;
    await_queued(&gate, 0).await;
    assert_eq!(cancellations(&gate), 1);

    // The freed queue place is reusable: this request queues rather than
    // being shed.
    let reuse = spawn_queued_admit(&gate).await;
    drop(held);
    drop(permit(outcome(reuse).await));
    assert_eq!(published(&gate), (0, 0, 0));
}

/// Cancellation observed in a queued request's context removes it at once
/// — from the head, middle or tail, without waiting to reach the head or
/// for capacity — frees its place for the next arrival, lowers the gauge,
/// counts once, and leaves the survivors in FIFO order.
#[tokio::test]
async fn an_observed_queued_cancellation_frees_its_place_at_once() {
    for cancelled in 0..3usize {
        let gate = ranked_gate((1, 1, 3), 0, 1);
        let held = permit(handoff(&gate, None, Some(0)).await);
        let mut controllers = Vec::new();
        let mut waiters = Vec::new();
        let order = Arc::new(Mutex::new(Vec::new()));
        for index in 0..3usize {
            let (controller, context) = stoppable();
            controllers.push(controller);
            let before = queued(&gate);
            waiters.push(tokio::spawn({
                let gate = Arc::clone(&gate);
                let order = Arc::clone(&order);
                async move {
                    let acquired = handoff(&gate, Some(&context), Some(0)).await;
                    if acquired.is_ok() {
                        order.lock().push(index);
                    }
                    acquired.map(|(permit, _)| drop(permit))
                }
            }));
            await_queued(&gate, before + 1).await;
        }
        assert_eq!(published_at(&gate, rank(0)), (1, 1, 3));

        controllers[cancelled].stop_generating();
        let refused = outcome(waiters.remove(cancelled)).await;
        assert_eq!(
            refused.err().map(|error| error.error_type()),
            Some(ErrorType::Cancelled)
        );
        assert_eq!(published_at(&gate, rank(0)), (1, 1, 2), "removed at once");
        assert_eq!(outcomes_at(&gate, rank(0)).4, 1);
        // The freed place is reusable straight away.
        let replacement = spawn_queued_at(&gate, Some(0), None).await;

        drop(held);
        for waiter in waiters {
            outcome(waiter).await.expect("survivor admitted");
        }
        drop(permit(outcome(replacement).await));
        let survivors: Vec<_> = (0..3).filter(|index| *index != cancelled).collect();
        assert_eq!(*order.lock(), survivors, "cancelled {cancelled}");
        assert_eq!(outcomes_at(&gate, rank(0)), (5, 1, 3, 0, 1));
        assert_eq!(published(&gate), (0, 0, 0));
    }
}

/// The race the dequeue check cannot see: capacity is offered while the
/// caller is still there, then the caller leaves before taking it, so both
/// outcomes are ready when the request is next polled. Cancellation must
/// win the offer that is already there, refund both kinds to the next
/// request in FIFO order, and count once.
#[tokio::test]
async fn cancellation_beats_a_simultaneous_offer_and_refunds_both_kinds() {
    let gate = gate(1, 1, 4);
    let held = permit(handoff(&gate, None, None).await);

    // Waiter A is cancellable; poll it exactly once so it registers in the
    // FIFO and then stops being polled.
    let (controller, context) = stoppable();
    let mut doomed = Box::pin(gate.acquire(Some(&context), None));
    assert!(futures::poll!(&mut doomed).is_pending());

    // Waiter B queues behind it and is the one that must inherit the
    // capacity.
    let survivor = spawn_queued_admit(&gate).await;

    // The released capacity is offered to A while its caller is still
    // there, and then the caller stops, before A is polled again.
    drop(held);
    assert_eq!(
        published(&gate),
        (1, 1, 1),
        "the capacity was offered to the live head"
    );
    controller.stop_generating();
    assert!(
        is_cancelled(&doomed.await),
        "a cancelled request must not be admitted by a racing offer"
    );

    // The refund covers both kinds, so the next live waiter is admitted.
    let survivor = permit(outcome(survivor).await);
    assert_eq!(published(&gate), (1, 1, 0));
    drop(survivor);
    assert_eq!(published(&gate), (0, 0, 0));
    assert_eq!(cancellations(&gate), 1);
    assert_eq!(
        admissions(&gate),
        (1, 1),
        "only the holder and the survivor"
    );
    assert_eq!(
        Arc::strong_count(&gate),
        1,
        "tickets and permits must not retain the gate"
    );
}

/// A request whose cancellation is first observed at its dequeue decision
/// is discarded there: no engine capacity, one cancellation, and FIFO
/// processing continues with the next request.
#[tokio::test]
async fn a_cancellation_first_seen_at_the_dequeue_decision_is_discarded() {
    let gate = gate(1, 1, 4);
    let held = permit(handoff(&gate, None, None).await);
    let (controller, context) = stoppable();
    // Queued, then never polled again, so only the dequeue check can see
    // its stop.
    let mut doomed = Box::pin(gate.acquire(Some(&context), None));
    assert!(futures::poll!(&mut doomed).is_pending());
    let next = spawn_queued_admit(&gate).await;
    controller.stop_generating();

    drop(held);
    let next = permit(outcome(next).await);
    assert_eq!(
        published(&gate),
        (1, 1, 0),
        "the next request got the capacity"
    );
    assert_eq!(cancellations(&gate), 1, "counted at the dequeue");
    assert!(
        is_cancelled(&doomed.await),
        "and the discarded request learns it"
    );
    assert_eq!(cancellations(&gate), 1, "without counting again");
    assert_eq!(admissions(&gate), (1, 1));
    drop(next);
    assert_eq!(published(&gate), (0, 0, 0));
}

/// A queued request that leaves without being admitted is a cancellation
/// exactly once, whether its own future observed the stop or the whole task
/// was dropped first. Neither shape is a rejection.
#[tokio::test]
async fn a_queued_cancellation_counts_once_whether_observed_or_dropped() {
    let gate = gate(1, 1, 4);
    let _held = permit(gate.acquire(None, None).await);

    // Observed: the waiting request is polled again and sees the stop.
    let (controller, context) = stoppable();
    let waiting = spawn_queued_at(&gate, None, Some(context)).await;
    controller.stop_generating();
    assert!(is_cancelled(&outcome(waiting).await));
    assert_eq!(queued(&gate), 0, "cancellation frees the queue place");
    assert_eq!(cancellations(&gate), 1, "counted where observed");

    // Dropped: the task is aborted, so only the ticket's own `Drop` can
    // account for it.
    let abandoned = spawn_queued_admit(&gate).await;
    abandoned.abort();
    let _ = abandoned.await;
    await_queued(&gate, 0).await;
    assert_eq!(cancellations(&gate), 2);

    assert_eq!(rejections(&gate), 0);
    assert_eq!(published(&gate), (1, 1, 0));
}

/// Cancelling every queued request — in any order, from every queue —
/// releases each place once, rank and aggregate, and counts each once.
#[tokio::test]
async fn mass_cancellation_releases_every_place_once() {
    let gate = ranked_gate((1, 1, 50), 0, 2);
    let held: Vec<_> = futures::future::join_all([Some(0), Some(1)].map(|r| gate.acquire(None, r)))
        .await
        .into_iter()
        .map(permit)
        .collect();
    let mut controllers = Vec::new();
    let mut waiters = Vec::new();
    for index in 0..100u32 {
        let (controller, context) = stoppable();
        controllers.push(controller);
        let dp_rank = (index % 3 != 2).then_some(index % 2);
        waiters.push(spawn_queued_at(&gate, dp_rank, Some(context)).await);
    }
    assert_eq!(queued(&gate), 100);
    for index in (0..100).map(|i| (i * 37) % 100) {
        controllers[index].stop_generating();
    }
    for waiter in waiters {
        assert!(is_cancelled(&outcome(waiter).await));
    }
    assert_eq!(queued(&gate), 0);
    assert!(gate.state.lock().queues.is_empty());
    assert_eq!(cancellations(&gate), 100);
    assert_eq!(published(&gate), (2, 2, 0));
    drop(held);
    assert_eq!(published(&gate), (0, 0, 0));
}

/// Cancellation after admission is not the gate's: the request stays an
/// admission, and its permit releases normally.
#[tokio::test]
async fn a_cancellation_after_admission_is_not_a_gate_cancellation() {
    let gate = gate(1, 1, 4);
    let held = permit(gate.acquire(None, None).await);
    let (controller, context) = stoppable();
    let queued = spawn_queued_at(&gate, None, Some(Arc::clone(&context))).await;
    drop(held);
    let (admitted, source) = outcome(queued).await.expect("admitted");
    assert_eq!(source, AdmissionSource::Queue);

    controller.stop_generating();
    assert_eq!(cancellations(&gate), 0);
    drop(admitted);
    assert_eq!(published(&gate), (0, 0, 0));
    assert_eq!(cancellations(&gate), 0);
}

#[test]
fn shedding_is_a_worker_scoped_overload() {
    // Backpressure on this one worker. A pool-scoped `ResourceExhausted`
    // would claim the whole pool is out of room, and a `Backend` error
    // would report a fault that did not happen.
    let error = reject(Rejection::QueueFull { dp_rank: None }, None);
    assert_eq!(error.error_type(), ErrorType::WorkerOverloaded);
    assert_eq!(error.message(), OVERLOADED_MESSAGE);

    // The same overload, limited to one DP rank.
    let error = reject(Rejection::QueueFull { dp_rank: Some(4) }, None);
    assert_eq!(error.error_type(), ErrorType::WorkerRankOverloaded(4));
    assert_eq!(error.message(), RANK_OVERLOADED_MESSAGE);
}

#[test]
fn a_cancellation_is_not_an_overload() {
    // The caller went away. Reporting that as backpressure would migrate or
    // shed against a worker that never refused the request.
    let error = reject(Rejection::Cancelled, None);
    assert_eq!(error.error_type(), ErrorType::Cancelled);
    assert_eq!(error.message(), CANCELLED_MESSAGE);
}

///////////////////// THE ADMITTED STREAM /////////////////////

/// A stand-in engine response: a sequence number, and what its backend says
/// it carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Item {
    n: usize,
    output: ResponseOutput,
}

impl AdmissionResponse for Item {
    fn admission_output(&self) -> ResponseOutput {
        self.output
    }
}

/// Metadata or control only: a bootstrap announcement, a cache report.
fn interim(n: usize) -> Item {
    Item {
        n,
        output: ResponseOutput::INTERIM,
    }
}

/// A generated token that completes nothing.
fn token(n: usize) -> Item {
    Item {
        n,
        output: ResponseOutput {
            generated_token: true,
            completion: false,
        },
    }
}

/// The backend's completion response, carrying no token.
fn completion(n: usize) -> Item {
    Item {
        n,
        output: ResponseOutput {
            generated_token: false,
            completion: true,
        },
    }
}

/// A last token, carried by the completion response itself.
fn last_token(n: usize) -> Item {
    Item {
        n,
        output: ResponseOutput {
            generated_token: true,
            completion: true,
        },
    }
}

/// A stand-in engine: it records that it ran, then returns the two tokens
/// its stream yields, on its own context.
async fn generate(
    ran: Arc<AtomicUsize>,
    context: Arc<dyn AsyncEngineContext>,
) -> anyhow::Result<EngineStream<Item>> {
    ran.fetch_add(1, Ordering::SeqCst);
    Ok(dynamo_runtime::engine::ResponseStream::new(
        Box::pin(futures::stream::iter([token(1), token(2)])),
        context,
    ))
}

/// A stand-in engine whose stream yields exactly `items`, then ends.
async fn generate_items(items: Vec<Item>) -> anyhow::Result<EngineStream<Item>> {
    Ok(dynamo_runtime::engine::ResponseStream::new(
        Box::pin(futures::stream::iter(items)),
        engine_context(),
    ))
}

/// A stand-in engine whose stream yields `items`, then stays open without
/// another response until it is dropped.
async fn generate_then_hold(items: Vec<Item>) -> anyhow::Result<EngineStream<Item>> {
    Ok(dynamo_runtime::engine::ResponseStream::new(
        Box::pin(futures::stream::iter(items).chain(futures::stream::pending())),
        engine_context(),
    ))
}

/// A stand-in engine whose stream ends without a single response.
async fn generate_nothing() -> anyhow::Result<EngineStream<Item>> {
    generate_items(Vec::new()).await
}

fn engine_context() -> Arc<dyn AsyncEngineContext> {
    Arc::new(Controller::default())
}

async fn admit_two(gate: &Arc<BackendAdmissionGate>, ran: &Arc<AtomicUsize>) -> EngineStream<Item> {
    gate.admit_inner(None, None, generate(Arc::clone(ran), engine_context()))
        .await
        .expect("admitted")
}

/// Admit a stream of `items`, alongside a stream that holds both kinds of
/// capacity throughout, so a repeated release would show as a count below
/// it rather than vanish at zero.
async fn admit_items_beside_a_held_one(
    gate: &Arc<BackendAdmissionGate>,
    items: Vec<Item>,
) -> (EngineStream<Item>, EngineStream<Item>) {
    let held = gate
        .admit_inner(None, None, generate_then_hold(Vec::new()))
        .await
        .expect("admitted");
    let stream = gate
        .admit_inner(None, None, generate_items(items))
        .await
        .expect("admitted");
    (held, stream)
}

/// The stream is the engine's own. It holds waiting capacity until its
/// first token and request capacity until it ends, each released exactly
/// once: a second stream holds both kinds throughout, so a repeated release
/// would show as a count below it.
#[tokio::test]
async fn an_admitted_stream_holds_each_kind_of_capacity_for_its_own_lifetime() {
    let gate = gate(10, 10, 0);
    let ran = Arc::new(AtomicUsize::new(0));
    let _held = admit_two(&gate, &ran).await;
    let context = engine_context();
    let mut stream = gate
        .admit_inner(None, None, generate(Arc::clone(&ran), Arc::clone(&context)))
        .await
        .expect("admitted");
    assert_eq!(ran.load(Ordering::SeqCst), 2);
    assert_eq!(
        published(&gate),
        (2, 2, 0),
        "obtaining the stream is not a response"
    );
    assert!(
        Arc::ptr_eq(&stream.context(), &context),
        "the engine's own context must be delegated, not replaced"
    );

    // The items are the engine's, unchanged.
    assert_eq!(stream.next().await, Some(token(1)));
    assert_eq!(
        published(&gate),
        (2, 1, 0),
        "the first token releases waiting capacity only"
    );
    assert_eq!(stream.next().await, Some(token(2)));
    assert_eq!(
        published(&gate),
        (2, 1, 0),
        "a later token releases nothing"
    );
    assert_eq!(stream.next().await, None);
    assert_eq!(
        published(&gate),
        (1, 1, 0),
        "the end of the stream releases request capacity"
    );
    drop(stream);
    assert_eq!(
        published(&gate),
        (1, 1, 0),
        "and dropping it releases nothing more"
    );
}

/// A first token admits the next queued request while the stream that
/// answered keeps running and keeps its request capacity until it ends.
#[tokio::test]
async fn the_first_token_admits_a_queued_request_while_its_stream_continues() {
    let gate = gate(2, 1, 4);
    let ran = Arc::new(AtomicUsize::new(0));
    let mut first = admit_two(&gate, &ran).await;
    let queued = spawn_queued_admit(&gate).await;
    assert_eq!(
        published(&gate),
        (1, 1, 1),
        "no token yet, so the next waits"
    );

    assert_eq!(first.next().await, Some(token(1)));
    let (admitted, source) = outcome(queued).await.expect("admitted from the queue");
    assert_eq!(source, AdmissionSource::Queue);
    assert_eq!(
        published(&gate),
        (2, 1, 0),
        "the queued request waits for its own first token"
    );

    assert_eq!(first.next().await, Some(token(2)));
    assert_eq!(first.next().await, None);
    assert_eq!(published(&gate), (1, 1, 0));
    drop(admitted);
    assert_eq!(published(&gate), (0, 0, 0));
}

/// Interim responses — a bootstrap announcement, a cache report — leave the
/// request waiting; its first token ends the wait, exactly once, and every
/// response reaches the caller unchanged.
#[tokio::test]
async fn interim_responses_leave_a_request_waiting_until_its_first_token() {
    let gate = gate(10, 10, 0);
    let items = vec![interim(1), interim(2), token(3), token(4), last_token(5)];
    let (_held, mut stream) = admit_items_beside_a_held_one(&gate, items.clone()).await;
    assert_eq!(published(&gate), (2, 2, 0));

    let mut seen = Vec::new();
    for (index, expected) in [(2, 2, 0), (2, 2, 0), (2, 1, 0), (2, 1, 0), (2, 1, 0)]
        .into_iter()
        .enumerate()
    {
        seen.push(stream.next().await.expect("the engine's response"));
        assert_eq!(published(&gate), expected, "after response {index}");
    }
    assert_eq!(seen, items, "responses pass through unchanged");
    assert_eq!(stream.next().await, None);
    assert_eq!(
        published(&gate),
        (1, 1, 0),
        "the end releases request capacity once"
    );
    drop(stream);
    assert_eq!(published(&gate), (1, 1, 0));
}

/// A completion that carries no token ends its request's wait at once,
/// while its stream stays open: the freed waiting capacity admits the next
/// request then, not when the stream finally ends, and the open stream
/// keeps its request capacity. A token after it releases nothing more.
#[tokio::test]
async fn a_tokenless_completion_ends_the_wait_while_its_stream_stays_open() {
    let gate = gate(10, 1, 4);
    let mut stream = gate
        .admit_inner(
            None,
            None,
            generate_then_hold(vec![interim(1), completion(2), token(3)]),
        )
        .await
        .expect("admitted");
    let queued = spawn_queued_admit(&gate).await;
    assert_eq!(published(&gate), (1, 1, 1));

    assert_eq!(stream.next().await, Some(interim(1)));
    assert_eq!(
        published(&gate),
        (1, 1, 1),
        "an interim response ends no wait"
    );
    assert_eq!(stream.next().await, Some(completion(2)));
    let (next, _) = outcome(queued).await.expect("admitted from the queue");
    assert_eq!(
        published(&gate),
        (2, 1, 0),
        "the completion ended the wait; its stream is still open"
    );
    assert_eq!(stream.next().await, Some(token(3)));
    assert_eq!(
        published(&gate),
        (2, 1, 0),
        "a token after the completion releases nothing more"
    );
    assert!(
        futures::poll!(stream.next()).is_pending(),
        "the stream is held open"
    );

    drop(stream);
    assert_eq!(
        published(&gate),
        (1, 1, 0),
        "dropping the open stream releases its request capacity only"
    );
    drop(next);
    assert_eq!(published(&gate), (0, 0, 0));
}

/// A token ends the wait even when the completion comes later, as a
/// prefill's may: neither the completion nor anything else after the token
/// releases more, and the end releases request capacity once.
#[tokio::test]
async fn a_token_before_the_completion_ends_the_wait_at_the_token() {
    let gate = gate(10, 10, 0);
    let items = vec![interim(1), token(2), interim(3), completion(4), interim(5)];
    let (_held, mut stream) = admit_items_beside_a_held_one(&gate, items.clone()).await;

    let mut seen = Vec::new();
    for (index, expected) in [(2, 2, 0), (2, 1, 0), (2, 1, 0), (2, 1, 0), (2, 1, 0)]
        .into_iter()
        .enumerate()
    {
        seen.push(stream.next().await.expect("the engine's response"));
        assert_eq!(published(&gate), expected, "after response {index}");
    }
    assert_eq!(seen, items, "responses pass through unchanged");
    assert_eq!(stream.next().await, None);
    assert_eq!(published(&gate), (1, 1, 0));
}

/// A completion response that also carries the last token ends the wait
/// once, however many qualifying responses follow.
#[tokio::test]
async fn a_completion_carrying_a_token_ends_the_wait_once() {
    let gate = gate(10, 10, 0);
    let (_held, mut stream) = admit_items_beside_a_held_one(
        &gate,
        vec![last_token(1), last_token(2), completion(3), token(4)],
    )
    .await;

    assert_eq!(stream.next().await, Some(last_token(1)));
    assert_eq!(published(&gate), (2, 1, 0));
    while stream.next().await.is_some() {
        assert_eq!(published(&gate), (2, 1, 0));
    }
    assert_eq!(published(&gate), (1, 1, 0));
}

/// The gate reads a response's classification only while its request still
/// waits, so never after the first response that ends the wait — a token
/// or a completion, whichever comes first — however many follow: what lets
/// a backend stop classifying its responses there, and leave every later
/// one interim.
#[tokio::test]
async fn the_gate_reads_no_classification_after_the_wait_ends() {
    /// An [`Item`] that counts how often the gate reads it.
    #[derive(Debug)]
    struct Read {
        item: Item,
        reads: Arc<AtomicUsize>,
    }

    impl AdmissionResponse for Read {
        fn admission_output(&self) -> ResponseOutput {
            self.reads.fetch_add(1, Ordering::SeqCst);
            self.item.output
        }
    }

    // Each sequence, with the index of the response that ends its wait.
    let token_first = vec![interim(1), token(2), completion(3), token(4), last_token(5)];
    let completion_first = vec![interim(1), interim(2), completion(3), token(4), token(5)];
    let both_at_once = vec![last_token(1), completion(2), token(3)];
    for (items, decisive) in [(token_first, 1), (completion_first, 2), (both_at_once, 0)] {
        let gate = gate(10, 10, 0);
        let reads = Arc::new(AtomicUsize::new(0));
        let responses: Vec<_> = items
            .iter()
            .map(|&item| Read {
                item,
                reads: Arc::clone(&reads),
            })
            .collect();
        let mut stream = gate
            .admit_inner(None, None, async {
                let stream: EngineStream<Read> = dynamo_runtime::engine::ResponseStream::new(
                    Box::pin(futures::stream::iter(responses)),
                    engine_context(),
                );
                Ok(stream)
            })
            .await
            .expect("admitted");
        for (index, item) in items.iter().enumerate() {
            assert_eq!(stream.next().await.map(|read| read.item), Some(*item));
            assert_eq!(
                reads.load(Ordering::SeqCst),
                index.min(decisive) + 1,
                "response {decisive} ends the wait"
            );
        }
        assert!(stream.next().await.is_none());
        assert_eq!(published(&gate), (0, 0, 0));
    }
}

/// A stream of interim responses only — a prefill that announces its
/// handoff and then simply ends — releases both kinds at its end, once.
#[tokio::test]
async fn a_stream_of_interim_responses_releases_both_kinds_once_at_its_end() {
    let gate = gate(10, 10, 0);
    let (_held, mut stream) =
        admit_items_beside_a_held_one(&gate, vec![interim(1), interim(2)]).await;
    assert_eq!(stream.next().await, Some(interim(1)));
    assert_eq!(stream.next().await, Some(interim(2)));
    assert_eq!(published(&gate), (2, 2, 0));
    assert_eq!(stream.next().await, None);
    assert_eq!(published(&gate), (1, 1, 0));
    drop(stream);
    assert_eq!(published(&gate), (1, 1, 0));
}

/// Only an annotated response's data can carry output: an error frame, and
/// an event or comment without data, are interim whatever else they hold.
#[test]
fn annotations_carry_output_only_in_their_data() {
    let data = Annotated::from_data(last_token(1));
    assert_eq!(data.admission_output(), last_token(1).output);
    assert_eq!(
        Annotated::<Item>::from_error("engine failed").admission_output(),
        ResponseOutput::INTERIM
    );
    let mut error_with_data = Annotated::from_data(token(1));
    error_with_data.event = Some("error".to_string());
    assert_eq!(error_with_data.admission_output(), ResponseOutput::INTERIM);
    let event_only = Annotated::<Item> {
        data: None,
        id: None,
        event: Some("worker_instance_id".to_string()),
        comment: Some(vec!["7".to_string()]),
        error: None,
    };
    assert_eq!(event_only.admission_output(), ResponseOutput::INTERIM);
}

/// One rule, whatever the worker's role: a response ends its request's
/// wait when it carries a generated token, is the completion, or both; an
/// interim response never does.
#[test]
fn a_token_or_a_completion_ends_the_wait() {
    assert!(!ResponseOutput::INTERIM.ends_wait());
    for item in [token(1), completion(1), last_token(1)] {
        assert!(item.output.ends_wait(), "{item:?}");
    }
}

#[tokio::test]
async fn a_stream_that_ends_without_a_response_releases_both_kinds_once() {
    let gate = gate(10, 10, 0);
    let ran = Arc::new(AtomicUsize::new(0));
    let _held = admit_two(&gate, &ran).await;
    let mut empty = gate
        .admit_inner(None, None, generate_nothing())
        .await
        .expect("admitted");
    assert_eq!(published(&gate), (2, 2, 0));

    assert_eq!(
        empty.next().await,
        None,
        "the engine ended without answering"
    );
    assert_eq!(
        published(&gate),
        (1, 1, 0),
        "an empty end releases both kinds"
    );
    drop(empty);
    assert_eq!(
        published(&gate),
        (1, 1, 0),
        "and dropping the ended stream releases nothing more"
    );
}

/// Cancellation, task abort and a client that goes away all end in a drop.
#[tokio::test]
async fn a_stream_dropped_before_its_wait_ends_releases_both_kinds() {
    let gate = gate(10, 10, 0);
    let (_held, mut stream) =
        admit_items_beside_a_held_one(&gate, vec![interim(1), token(2)]).await;
    assert_eq!(stream.next().await, Some(interim(1)));
    assert_eq!(published(&gate), (2, 2, 0));

    drop(stream);
    assert_eq!(published(&gate), (1, 1, 0));
}

#[tokio::test]
async fn a_stream_dropped_after_its_wait_ends_releases_only_request_capacity() {
    let gate = gate(10, 10, 0);
    let ran = Arc::new(AtomicUsize::new(0));
    let _held = admit_two(&gate, &ran).await;
    let mut stream = admit_two(&gate, &ran).await;
    assert_eq!(stream.next().await, Some(token(1)));
    assert_eq!(published(&gate), (2, 1, 0));

    drop(stream);
    assert_eq!(
        published(&gate),
        (1, 1, 0),
        "waiting capacity is not released a second time"
    );
}

#[tokio::test]
async fn aborting_admit_while_generate_is_pending_releases_both_kinds() {
    // Capacity is reserved before `generate` is polled, so the window
    // between admission and a stream existing has no wrapper to release it
    // — only dropping the `admit` future itself can.
    let gate = gate(1, 1, 4);
    let running = Arc::new(AtomicUsize::new(0));
    let task = tokio::spawn({
        let gate = Arc::clone(&gate);
        let running = Arc::clone(&running);
        async move {
            gate.admit_inner(None, None, async move {
                running.fetch_add(1, Ordering::SeqCst);
                std::future::pending::<anyhow::Result<EngineStream<Item>>>().await
            })
            .await
        }
    });
    while running.load(Ordering::SeqCst) == 0 {
        tokio::task::yield_now().await;
    }
    assert_eq!(published(&gate), (1, 1, 0), "held while generate runs");

    task.abort();
    let _ = task.await;
    assert_eq!(
        published(&gate),
        (0, 0, 0),
        "aborting mid-generate releases both"
    );
}

#[tokio::test]
async fn a_failed_generate_releases_both_kinds_and_keeps_its_own_error() {
    let gate = gate(1, 1, 0);

    let error = gate
        .admit_inner(None, None, async {
            Err::<EngineStream<Item>, _>(anyhow::anyhow!("engine failed to start"))
        })
        .await
        .expect_err("the engine failed");
    assert_eq!(error.to_string(), "engine failed to start");
    assert!(
        error.downcast_ref::<DynamoError>().is_none(),
        "an engine failure must pass through untouched"
    );
    assert_eq!(
        published(&gate),
        (0, 0, 0),
        "a failed generate frees both at once"
    );
}

#[tokio::test]
async fn a_refused_request_never_reaches_the_engine() {
    let gate = gate(1, 1, 0);
    let ran = Arc::new(AtomicUsize::new(0));
    let _held = admit_two(&gate, &ran).await;

    let error = gate
        .admit_inner(None, None, generate(Arc::clone(&ran), engine_context()))
        .await
        .expect_err("the second request is refused");
    assert_eq!(
        ran.load(Ordering::SeqCst),
        1,
        "a refused request must not run the engine"
    );

    // The refusal reaches the caller as the standardized error, through the
    // engine's own result type.
    let rejection = error
        .downcast_ref::<DynamoError>()
        .expect("a refusal is a DynamoError");
    assert_eq!(rejection.error_type(), ErrorType::WorkerOverloaded);
    assert_eq!(rejection.message(), OVERLOADED_MESSAGE);
}

/// An already-cancelled request must not reach the engine even when the gate
/// is idle. Direct admission never awaits, so nothing downstream of the
/// decision would ever notice the caller had gone.
#[tokio::test]
async fn an_already_cancelled_request_never_reaches_the_engine() {
    let gate = gate(1, 1, 4);
    let ran = Arc::new(AtomicUsize::new(0));
    let (controller, context) = stoppable();
    controller.stop_generating();

    let error = gate
        .admit_inner(
            Some(&context),
            None,
            generate(Arc::clone(&ran), engine_context()),
        )
        .await
        .expect_err("a cancelled request must be refused");

    assert_eq!(
        ran.load(Ordering::SeqCst),
        0,
        "generate must never be polled"
    );
    let rejection = error
        .downcast_ref::<DynamoError>()
        .expect("a refusal is a DynamoError");
    assert_eq!(rejection.error_type(), ErrorType::Cancelled);
    assert_eq!(rejection.message(), CANCELLED_MESSAGE);
    assert_eq!(
        published(&gate),
        (0, 0, 0),
        "nothing was reserved or queued"
    );
}

#[tokio::test]
async fn encoder_release_reaches_its_producer_when_worker_admission_is_full() {
    use dynamo_frontend_protocols::worker::{
        llm_backend::LLMEngineOutput, preprocessor::PreprocessedRequest,
    };
    struct Producer(Arc<AtomicUsize>);
    #[async_trait::async_trait]
    impl
        AsyncEngine<
            SingleIn<PreprocessedRequest>,
            ManyOut<Annotated<LLMEngineOutput>>,
            anyhow::Error,
        > for Producer
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> anyhow::Result<ManyOut<Annotated<LLMEngineOutput>>> {
            let stream: futures::stream::BoxStream<'static, Annotated<LLMEngineOutput>> =
                if request.is_encoder_result_release() {
                    assert_eq!(
                        request.encoder_result,
                        Some(serde_json::json!({"ref": "original"}))
                    );
                    self.0.fetch_add(1, Ordering::SeqCst);
                    Box::pin(futures::stream::once(async {
                        Annotated::from_data(LLMEngineOutput::stop())
                    }))
                } else {
                    Box::pin(futures::stream::pending())
                };
            Ok(dynamo_runtime::engine::ResponseStream::new(
                stream,
                request.context(),
            ))
        }
    }
    fn request(tokens: Vec<u32>) -> PreprocessedRequest {
        PreprocessedRequest::builder()
            .model("mock".to_string())
            .token_ids(tokens)
            .stop_conditions(Default::default())
            .sampling_options(Default::default())
            .output_options(Default::default())
            .build()
            .unwrap()
    }
    let releases = Arc::new(AtomicUsize::new(0));
    let gate = gate(1, 1, 0);
    let served = AdmissionEngine::new_with_cleanup(
        gate.clone(),
        Arc::new(Producer(releases.clone())),
        PreprocessedRequest::is_encoder_result_release,
    );
    let held = served
        .generate(SingleIn::new(request(vec![1])))
        .await
        .unwrap();
    assert_eq!(published(&gate), (1, 1, 0));
    let refused = served
        .generate(SingleIn::new(request(vec![2])))
        .await
        .err()
        .unwrap();
    assert_eq!(
        refused.downcast_ref::<DynamoError>().unwrap().error_type(),
        ErrorType::WorkerOverloaded
    );
    let mut release = request(Vec::new());
    release.encoder_result = Some(serde_json::json!({"ref": "original"}));
    release.extra_args = Some(serde_json::json!({"release_encoder_result": true}));
    let ack: Vec<_> = served
        .generate(SingleIn::new(release.clone()))
        .await
        .unwrap()
        .collect()
        .await;
    assert_eq!(releases.load(Ordering::SeqCst), 1);
    assert_eq!(ack.len(), 1);
    assert_eq!(
        ack[0].data.as_ref().unwrap().finish_reason,
        Some(dynamo_frontend_protocols::worker::FinishReason::Stop)
    );
    assert_eq!(
        published(&gate),
        (1, 1, 0),
        "cleanup consumes no inference quota"
    );
    release.token_ids = Arc::new(vec![3]);
    let refused = served.generate(SingleIn::new(release)).await.err().unwrap();
    assert_eq!(
        refused.downcast_ref::<DynamoError>().unwrap().error_type(),
        ErrorType::WorkerOverloaded
    );
    drop(held);
    assert_eq!(published(&gate), (0, 0, 0));
}

///////////////////// DISABLED ADMISSION CONTROL /////////////////////

#[tokio::test]
async fn the_disabled_native_gate_forwards_without_reading_admission_metadata() {
    struct Request;
    impl AdmissionRequest for Request {
        fn dp_rank(&self) -> Option<u32> {
            panic!("an unlimited gate needs no admission rank");
        }
    }

    struct Response;
    impl AdmissionResponse for Response {
        fn admission_output(&self) -> ResponseOutput {
            panic!("an unlimited gate needs no response classification");
        }
    }

    struct Inner;
    #[async_trait::async_trait]
    impl AsyncEngine<SingleIn<Request>, ManyOut<Response>, anyhow::Error> for Inner {
        async fn generate(&self, request: SingleIn<Request>) -> anyhow::Result<ManyOut<Response>> {
            Ok(dynamo_runtime::engine::ResponseStream::new(
                Box::pin(futures::stream::iter([Response, Response])),
                request.context(),
            ))
        }
    }

    for queue in [None, Some(4)] {
        let gate = BackendAdmissionGate::new(ExplicitLimits {
            request_queue_limit: queue,
            ..ExplicitLimits::default()
        });
        let inner: ServiceEngine<SingleIn<Request>, ManyOut<Response>> = Arc::new(Inner);
        let served: ServiceEngine<SingleIn<Request>, ManyOut<Response>> =
            AdmissionEngine::new(Arc::clone(&gate), Arc::clone(&inner));
        assert!(
            !Arc::ptr_eq(&served, &inner),
            "the admission gate stays in the request path"
        );
        let responses = served.generate(SingleIn::new(Request)).await.unwrap();
        assert_eq!(responses.count().await, 2);
        assert_eq!(outcomes(&gate), (0, 0, 0, 0, 0));
        assert_eq!(published(&gate), (0, 0, 0));
    }
}

/// With neither engine limit set, by default or with only a queue limit,
/// every request goes straight to the engine without the gate's lock: here
/// another thread holds it throughout. However many requests the engine
/// holds, with a rank or without, even one already cancelled, none is
/// counted, queued or refused, and each stream is the engine's own.
#[test]
fn a_disabled_gate_passes_every_request_straight_to_the_engine() {
    for queue in [None, Some(4)] {
        let gate = BackendAdmissionGate::new(ExplicitLimits {
            request_queue_limit: queue,
            ..ExplicitLimits::default()
        });
        gate.record_engine_capacity(Some(1), 0, 1);
        let ran = Arc::new(AtomicUsize::new(0));
        let (controller, cancelled) = stoppable();
        controller.stop_generating();
        let requests = [
            (None, None),
            (None, Some(0)),
            (None, Some(7)),
            (Some(cancelled), None),
        ];

        let lock = gate.state.lock();
        let (sender, received) = std::sync::mpsc::channel();
        std::thread::spawn({
            let (gate, ran) = (Arc::clone(&gate), Arc::clone(&ran));
            move || {
                let streams: Vec<_> = requests
                    .into_iter()
                    .map(|(context, dp_rank)| {
                        gate.admit_inner(
                            context.as_ref(),
                            dp_rank,
                            generate(Arc::clone(&ran), engine_context()),
                        )
                        .now_or_never()
                    })
                    .collect();
                let _ = sender.send(streams);
            }
        });
        let streams = received
            .recv_timeout(Duration::from_secs(5))
            .expect("admitted while another thread holds the gate's lock");
        drop(lock);

        assert_eq!(ran.load(Ordering::SeqCst), 4, "every request ran");
        for stream in streams {
            let stream = stream.expect("never waits").expect("never refused");
            let items: Vec<_> = futures::executor::block_on(stream.collect());
            assert_eq!(items, [token(1), token(2)]);
        }
        assert_eq!(published(&gate), (0, 0, 0));
        assert_eq!(outcomes(&gate), (0, 0, 0, 0, 0), "nothing is counted");
        assert_eq!(
            gate.state.lock().series.len(),
            2,
            "rank 0 and unspecified exist at zero"
        );
    }
}

///////////////////// METRICS /////////////////////

/// [`spawn_queued_admit`] through the public interface, with the
/// [`generate`] stand-in as the engine.
async fn spawn_queued_generate(
    gate: &Arc<BackendAdmissionGate>,
    ran: &Arc<AtomicUsize>,
    context: Option<Arc<dyn AsyncEngineContext>>,
) -> tokio::task::JoinHandle<anyhow::Result<EngineStream<Item>>> {
    let before = queued(gate);
    let handle = tokio::spawn({
        let gate = Arc::clone(gate);
        let ran = Arc::clone(ran);
        async move {
            gate.admit_inner(context.as_ref(), None, generate(ran, engine_context()))
                .await
        }
    });
    await_queued(gate, before + 1).await;
    handle
}

/// The typed refusal an `admit` error carries.
fn admit_refusal(admitted: &anyhow::Result<EngineStream<Item>>) -> Option<(ErrorType, &str)> {
    admitted
        .as_ref()
        .err()
        .and_then(|error| error.downcast_ref::<DynamoError>())
        .map(|error| (error.error_type(), error.message()))
}

/// The gauges come from the gate's own counts, so they follow every
/// transition: direct admission, enqueue, an ended wait with a queued
/// handoff, completion, and drain.
#[tokio::test]
async fn the_gauges_follow_every_transition() {
    let gate = gate(2, 1, 4);
    assert_eq!(published(&gate), (0, 0, 0));
    let mut held = permit(gate.acquire(None, None).await);
    assert_eq!(published(&gate), (1, 1, 0), "direct admission");
    let waiter = spawn_queued_admit(&gate).await;
    assert_eq!(published(&gate), (1, 1, 1), "enqueue");
    held.end_waiting();
    let mut granted = permit(outcome(waiter).await);
    assert_eq!(published(&gate), (2, 1, 0), "ended wait and handoff");
    drop(held);
    assert_eq!(published(&gate), (1, 1, 0), "completion");
    granted.end_waiting();
    assert_eq!(
        published(&gate),
        (1, 0, 0),
        "the handed-off request answers"
    );
    drop(granted);
    assert_eq!(published(&gate), (0, 0, 0), "drain");
}

/// Ranks published so far.
fn publications(gate: &Arc<BackendAdmissionGate>) -> usize {
    gate.state.lock().publications
}

/// One transition can change many ranks, each several times — here a rank
/// report doubles the worker-wide limits, which admits a queued request on
/// each of 512 ranks, changing both its queue and its engine counts — and
/// publishes each of them exactly once, from the authoritative counts,
/// leaving none listed for the next transition, which publishes only the
/// rank it changes.
#[tokio::test]
async fn a_transition_publishes_each_rank_it_changes_once() {
    const RANKS: u32 = 512;
    let gate = ranked_gate((2, 2, 1), 0, RANKS);
    // Unspecified work and one request on each rank fill the worker-wide
    // limits, so each rank's next request queues with room of its own.
    let mut held: Vec<_> = (0..RANKS)
        .map(|_| None)
        .chain((0..RANKS).map(Some))
        .map(|dp_rank| permit(gate.acquire(None, dp_rank).now_or_never().expect("room")))
        .collect();
    let queued: Vec<_> = (0..RANKS)
        .map(|dp_rank| queue_at(&gate, Some(dp_rank), None))
        .collect();

    let before = publications(&gate);
    gate.record_engine_capacity(None, 0, 2 * RANKS);
    assert_eq!(publications(&gate) - before, RANKS as usize);
    for dp_rank in 0..RANKS {
        assert_eq!(occupancy(&gate, rank(dp_rank)), (2, 2, 0), "{dp_rank}");
        assert_eq!(published_at(&gate, rank(dp_rank)), (2, 2, 0), "{dp_rank}");
    }
    {
        let state = gate.state.lock();
        assert!(state.touched.is_empty());
        assert!(state.series.values().all(|metrics| !metrics.touched));
    }

    let before = publications(&gate);
    drop(held.pop());
    assert_eq!(publications(&gate) - before, 1, "only the rank it changes");
    assert_eq!(published_at(&gate, rank(RANKS - 1)), (1, 1, 0));

    drop((queued, held));
    assert_eq!(published(&gate), (0, 0, 0));
}

/// A transition never republishes a rank it does not change: a value
/// written straight into another rank's series survives it, until a
/// transition of that rank publishes its counts.
#[tokio::test]
async fn a_transition_leaves_the_ranks_it_does_not_change_alone() {
    let gate = ranked_gate((2, 2, 0), 0, 2);
    gate.state.lock().series(rank(1)).set_occupancy(7, 7, 7);
    let zero = permit(gate.acquire(None, Some(0)).await);
    assert_eq!(published_at(&gate, rank(1)), (7, 7, 7));
    let one = permit(gate.acquire(None, Some(1)).await);
    assert_eq!(published_at(&gate, rank(1)), (1, 1, 0));
    drop((zero, one));
    assert_eq!(published(&gate), (0, 0, 0));
}

/// Every request the gate receives is counted once on entry, and once more
/// as admitted only when it is handed to the engine — directly, or after
/// waiting in the queue. Waiting is not an admission, a shed or
/// already-cancelled request is never one, and an engine that fails after
/// the handoff does not undo one.
#[tokio::test]
async fn every_request_is_received_once_and_admitted_only_at_the_engine_handoff() {
    let gate = gate(2, 1, 1);
    let ran = Arc::new(AtomicUsize::new(0));
    assert_eq!((receives(&gate), admissions(&gate)), (0, (0, 0)));

    let mut held = admit_two(&gate, &ran).await;
    assert_eq!(
        (receives(&gate), admissions(&gate)),
        (1, (1, 0)),
        "free capacity is a direct admission"
    );

    let queued = spawn_queued_generate(&gate, &ran, None).await;
    assert_eq!(
        (receives(&gate), admissions(&gate)),
        (2, (1, 0)),
        "waiting in the queue is not an admission"
    );

    let shed = gate
        .admit_inner(None, None, generate(Arc::clone(&ran), engine_context()))
        .await;
    assert_eq!(
        admit_refusal(&shed),
        Some((ErrorType::WorkerOverloaded, OVERLOADED_MESSAGE))
    );
    assert_eq!(
        (receives(&gate), admissions(&gate)),
        (3, (1, 0)),
        "a shed request is received but never admitted"
    );
    assert_eq!(rejections(&gate), 1);

    let (controller, context) = stoppable();
    controller.stop_generating();
    let cancelled = gate
        .admit_inner(
            Some(&context),
            None,
            generate(Arc::clone(&ran), engine_context()),
        )
        .await;
    assert_eq!(
        admit_refusal(&cancelled),
        Some((ErrorType::Cancelled, CANCELLED_MESSAGE))
    );
    assert_eq!(
        (receives(&gate), admissions(&gate)),
        (4, (1, 0)),
        "nor is one already cancelled on arrival"
    );
    assert_eq!(cancellations(&gate), 1);
    assert_eq!(rejections(&gate), 1, "which is not a rejection");

    // The holder's first token hands waiting capacity to the queued
    // request, which is admitted as it is handed to the engine.
    assert_eq!(held.next().await, Some(token(1)));
    let queued = outcome(queued).await.expect("admitted from the queue");
    assert_eq!(
        (receives(&gate), admissions(&gate)),
        (4, (1, 1)),
        "a queued request is admitted at the handoff"
    );
    assert_eq!(
        ran.load(Ordering::SeqCst),
        2,
        "only the admitted requests ran"
    );

    // Never answered, so dropping it frees both kinds for the next one,
    // whose engine then fails.
    drop(queued);
    let failed = gate
        .admit_inner(None, None, async {
            Err::<EngineStream<Item>, _>(anyhow::anyhow!("engine failed to start"))
        })
        .await;
    assert!(failed.is_err());
    assert_eq!(
        (receives(&gate), admissions(&gate)),
        (5, (2, 1)),
        "an engine failure after the handoff stays an admission"
    );

    // Every request received is accounted for exactly once.
    let (direct, queue) = admissions(&gate);
    assert_eq!(
        receives(&gate),
        direct + queue + rejections(&gate) + cancellations(&gate)
    );
}

/// The settled identity `receive = admit_direct + admit_queue + rejection +
/// cancellation` holds for each `dp_rank` series as well as in total.
#[tokio::test]
async fn the_settled_accounting_identity_holds_per_rank() {
    let gate = ranked_gate((1, 1, 1), 0, 2);
    let zero = permit(handoff(&gate, None, Some(0)).await);
    let queued_zero = spawn_queued_at(&gate, Some(0), None).await;
    assert!(is_rank_full(&gate.acquire(None, Some(0)).await, 0));
    let (controller, context) = stoppable();
    let queued_one_cancelled = {
        let _one = permit(handoff(&gate, None, Some(1)).await);
        let waiter = spawn_queued_at(&gate, Some(1), Some(context)).await;
        controller.stop_generating();
        outcome(waiter).await
    };
    assert!(is_cancelled(&queued_one_cancelled));
    // Rank 1 has gone quiet, which leaves aggregate room for this one.
    let unspecified = permit(
        handoff(&gate, None, None)
            .now_or_never()
            .expect("aggregate room is free"),
    );
    drop(zero);
    drop(permit(outcome(queued_zero).await));
    drop(unspecified);

    for at in [rank(0), rank(1), UNSPECIFIED] {
        let (received, direct, queue, rejected, cancelled) = outcomes_at(&gate, at);
        assert_eq!(received, direct + queue + rejected + cancelled, "{at:?}");
    }
    assert_eq!(outcomes_at(&gate, rank(0)), (3, 1, 1, 1, 0));
    assert_eq!(outcomes_at(&gate, rank(1)), (2, 1, 0, 0, 1));
    assert_eq!(outcomes_at(&gate, UNSPECIFIED), (1, 1, 0, 0, 0));
}

/// A request cancelled while queued, whether its own future observed the
/// stop or the whole task was dropped, is received and cancelled but never
/// admitted, and never reaches the engine.
#[tokio::test]
async fn a_request_cancelled_while_queued_is_received_but_never_admitted() {
    let gate = gate(1, 1, 4);
    let ran = Arc::new(AtomicUsize::new(0));
    let _held = admit_two(&gate, &ran).await;

    // Observed: the waiting request is polled again and sees the stop.
    let (controller, context) = stoppable();
    let waiting = spawn_queued_generate(&gate, &ran, Some(context)).await;
    controller.stop_generating();
    assert_eq!(
        admit_refusal(&outcome(waiting).await),
        Some((ErrorType::Cancelled, CANCELLED_MESSAGE))
    );

    // Dropped: the task is aborted while it waits.
    let abandoned = spawn_queued_generate(&gate, &ran, None).await;
    abandoned.abort();
    let _ = abandoned.await;
    await_queued(&gate, 0).await;

    assert_eq!(
        ran.load(Ordering::SeqCst),
        1,
        "only the holder reached the engine"
    );
    assert_eq!(receives(&gate), 3, "both cancelled requests were received");
    assert_eq!(
        admissions(&gate),
        (1, 0),
        "neither cancelled request was admitted"
    );
    assert_eq!(cancellations(&gate), 2);
    assert_eq!(rejections(&gate), 0);
}

/// A candidate whose caller has already gone is absent, not admitted. Its
/// receiver stays open, so the gate's offer succeeds and only the ticket can
/// refuse it: the capacity must not count as an admission or reach the
/// engine, and must move on to the next request in FIFO order.
#[tokio::test]
async fn a_cancelled_candidate_is_never_admitted_and_its_capacity_moves_on() {
    let gate = gate(10, 1, 8);
    let ran = Arc::new(AtomicUsize::new(0));
    let mut held = admit_two(&gate, &ran).await;

    let (controller, context) = stoppable();
    let mut doomed = Box::pin(gate.admit_inner(
        Some(&context),
        None,
        generate(Arc::clone(&ran), engine_context()),
    ));
    assert!(futures::poll!(&mut doomed).is_pending());
    let next = spawn_queued_generate(&gate, &ran, None).await;
    assert_eq!(published(&gate), (1, 1, 2));

    // Offered while its caller is still there, then stopped before it is
    // polled again.
    assert_eq!(held.next().await, Some(token(1)));
    assert_eq!(
        published(&gate),
        (2, 1, 1),
        "the capacity was offered to the candidate"
    );
    controller.stop_generating();

    assert_eq!(
        admit_refusal(&doomed.await),
        Some((ErrorType::Cancelled, CANCELLED_MESSAGE)),
        "cancellation wins the offer"
    );

    let _next = outcome(next).await.expect("admitted from the queue");
    assert_eq!(
        published(&gate),
        (2, 1, 0),
        "the refund went to the next request in FIFO order"
    );
    assert_eq!(
        ran.load(Ordering::SeqCst),
        2,
        "the candidate never reached the engine"
    );
    assert_eq!(
        admissions(&gate),
        (1, 1),
        "the candidate was never admitted"
    );
    assert_eq!(cancellations(&gate), 1);
    assert_eq!(rejections(&gate), 0);
    assert_eq!(receives(&gate), 3);
}

/// Collectors are per gate: one gate's counts are invisible to another. The
/// family a gate registers is covered in
/// [`metrics`].
#[tokio::test]
async fn each_gate_owns_its_collectors() {
    let one = gate(1, 1, 0);
    let two = gate(1, 1, 0);
    let _held = permit(one.acquire(None, None).await);
    assert!(is_queue_full(&one.acquire(None, None).await));
    assert_eq!((rejections(&one), rejections(&two)), (1, 0));
    assert_eq!((published(&one), published(&two)), ((1, 1, 0), (0, 0, 0)));
}

/// A native worker's ingress reads the rank from the body as sent, under
/// either request-plane codec: `routing.dp_rank` when it is set, and no rank
/// when it, or `routing`, is missing or null.
#[tokio::test]
async fn worker_ingress_reads_routing_dp_rank_from_the_body() {
    use dynamo_runtime::pipeline::network::{
        IngressRequestDecoder, RequestPlanePayloadCodec, SerdeIngressPayloadAdapter,
    };
    use serde_json::{Value, json};

    let body = |routing: Option<Value>| {
        let mut body = json!({
            "model": "m",
            "token_ids": [1, 2, 3],
            "stop_conditions": {},
            "sampling_options": {},
            "output_options": {},
        });
        if let Some(routing) = routing {
            body["routing"] = routing;
        }
        body
    };
    let cases = [
        (
            body(Some(json!({"dp_rank": 5, "prefill_dp_rank": 3}))),
            Some(5),
        ),
        (body(Some(json!({"dp_rank": null}))), None),
        (body(Some(json!({"backend_instance_id": 7}))), None),
        (body(Some(Value::Null)), None),
        (body(None), None),
    ];
    for (body, expected) in cases {
        for codec in [
            RequestPlanePayloadCodec::Json,
            RequestPlanePayloadCodec::Msgpack,
        ] {
            let request: PreprocessedRequest = SerdeIngressPayloadAdapter
                .decode_request(codec, codec.encode(&body).unwrap().into())
                .await
                .unwrap();
            assert_eq!(request.dp_rank(), expected, "{body}");
        }
    }
}

/// A token, a terminal and a token-less handoff announcement each carry
/// what they say, independently; early usage completes nothing.
#[test]
fn engine_outputs_classify_their_tokens_and_completion_independently() {
    use dynamo_frontend_protocols::TokenIdType;
    use dynamo_frontend_protocols::worker::FinishReason;
    use dynamo_protocols::types::CompletionUsage;

    let output =
        |token_ids: Vec<TokenIdType>, finish_reason: Option<FinishReason>| LLMEngineOutput {
            token_ids,
            finish_reason,
            ..LLMEngineOutput::stop()
        };
    let classified = |generated_token, completion| ResponseOutput {
        generated_token,
        completion,
    };

    let bootstrap = LLMEngineOutput {
        disaggregated_params: Some(Box::new(serde_json::json!({"bootstrap_room": 7}))),
        ..output(vec![], None)
    };
    assert_eq!(bootstrap.admission_output(), ResponseOutput::INTERIM);
    let early_usage = LLMEngineOutput {
        completion_usage: Some(CompletionUsage {
            prompt_tokens: 3,
            completion_tokens: 1,
            total_tokens: 4,
            prompt_tokens_details: None,
            completion_tokens_details: None,
        }),
        disaggregated_params: Some(Box::new(serde_json::json!("dummy"))),
        ..output(vec![42], None)
    };
    assert_eq!(early_usage.admission_output(), classified(true, false));
    assert_eq!(
        output(vec![], Some(FinishReason::Length)).admission_output(),
        classified(false, true),
        "a token-less terminal handoff completes the request"
    );
    assert_eq!(
        output(vec![42], Some(FinishReason::Stop)).admission_output(),
        classified(true, true)
    );
    assert_eq!(
        Annotated::from_data(output(vec![42], None)).admission_output(),
        classified(true, false)
    );
    assert_eq!(
        Annotated::<LLMEngineOutput>::from_error("engine failed").admission_output(),
        ResponseOutput::INTERIM
    );
}
