// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A fake vLLM world for the integration tests: one axum front end per rank
//! serving vLLM's fault-tolerance routes, as the Python front end of vLLM
//! 0.34.0, the Rust front end of vllm#69913, or the Python front end of vLLM
//! main with vllm#65200 does ([`FrontEnd`]), plus a controller harness.
//!
//! The engine side follows vLLM 0.34.0 (`core_client.py`,
//! `engine_core_sentinel.py`):
//! - A busy engine notices a dead peer by itself; an idle one only when a
//!   request runs (a wake). Noticing goes `diagnosing`, then `unhealthy`.
//!   The step that meets the dead peer can be made to hang first, as vLLM's
//!   collective timeout does ([`Timing::wake_hang`], [`Timing::stuck_step`]).
//! - The front end keeps `ft_state`, `last_ft_request_id` and `ft_error` for
//!   the last order. Every status the engine pushes replaces that entry and
//!   drops them, so after a successful round only `healthy` is left.
//! - An order to an engine that is not `unhealthy` fails (`ft_state` failed,
//!   reason in `ft_error`). An order while another one is in flight at the
//!   same front end is rejected without any change to the status.
//! - A round is one instruction and request id at every survivor. Each must
//!   check in within the check-in timeout (vLLM: 10 s); check-ins are never
//!   deleted. A check-in timeout, an invalid order or a store that cannot be
//!   rebuilt fails the round and leaves the engine `unhealthy`. Only a failed
//!   vote after check-in ends a scale_down with the engine `dead`.
//! - An engine that takes its order up after the others gave the round up
//!   passes check-in on their stale keys, then waits in the group rebuild,
//!   where they take no part. vLLM waits there up to 1800 s by default, past
//!   the engine's own 120 s recovery clock; the fake fails the vote after
//!   `recovery_delay` instead, a short stand-in for that wait.
//! - Only a scale_down that removes the store's host (the lowest live rank)
//!   rebuilds the store, on the round's `dp_master_ip` and `dp_store_port`.
//! - While an elastic-EP resize runs, and once a rank is retired, the Python
//!   front end answers HTTP 503 on every route but `/health` and
//!   `/is_scaling_elastic_ep` (`entrypoints/serve/elastic_ep/middleware.py:51-63`).
//!   The fake does so on its status route only ([`FakeWorld::answer_503`]);
//!   the engine behind it keeps running.
//!
//! On the routes the controller uses, the two front ends answer alike except
//! in these ways:
//! - Only the Python one has the elastic-EP 503 gate; #69913's resize routes
//!   answer 501 (`server/src/routes.rs:150-152`).
//! - The Python one answers an order (202) before its recovery task marks it
//!   `recovering`; #69913 marks it before it answers. So only the Python one
//!   can lose an order after its 202 ([`FakeWorld::drop_next_order`]), take
//!   it up late ([`FakeWorld::delay_next_order`]), or let a status poll in
//!   before the mark ([`FakeWorld::late_marks`]). By default the fake marks
//!   at once, as #69913 does.
//! - Their 400 bodies differ in `type`, and only #69913 refuses a
//!   non-boolean `abort` (vLLM main does too, as 0.35.0 does:
//!   [`FrontEnd::PythonPr65200`]). Their 404 bodies differ.
//!
//! The controller reads none of those bodies on its recovery paths, so a
//! recovery test run in both modes shows that the controller works with
//! both; it does not tell them apart. `/health` (200 while faulted in both)
//! and inference while faulted (503 in both) are not modelled: the
//! controller reads neither.
//!
//! vLLM main adds a third order, `pause` (vllm#65200). Only
//! [`FrontEnd::PythonPr65200`] knows it; the other two refuse it with 400
//! `Invalid instruction: 'pause'.`, as vLLM 0.35.0 does too. A pause is no
//! round, so the fake keeps it apart from the orders ([`FakeWorld::pauses`]):
//! - Only a `healthy` engine takes it: vLLM checks the status and nothing
//!   else. It reports `diagnosing` at once and, `detect_delay` later,
//!   `unhealthy` with `fault_info` `FaultTolerancePause`. A pause does not
//!   cut short a step stuck on the dead peer: that engine reports the real
//!   fault when the step ends. A pause any other engine gets changes
//!   nothing.
//! - The front end answers 202 whatever happens, and records nothing. It
//!   handles the pause after that answer: the fake does so at once, or with
//!   [`FakeWorld::late_marks`] only after one more status poll, which still
//!   shows the engine `healthy`.
//! - Something in front of the front end, such as a gateway, can answer a
//!   pause itself ([`FakeWorld::answer_next_pause_with`]): that pause never
//!   arrives.
//!
//! Every controller mistake the fake can see (a reused request id, an order
//! to a rank that is not a survivor or is unreachable, an order that removes
//! a rank whose front end never reported `dead`, orders that differ between
//! ranks, a missing store address, an order while another is in flight or
//! while an earlier order may still start, an order the front end refuses
//! as malformed; a pause in a test that expects none
//! ([`FakeWorld::expect_pauses`]), to a rank that is not a survivor, before
//! any front end has reported a fault, with params, or while a round may
//! still run at the rank) is recorded in [`FakeWorld::violations`]. A pause
//! that an older front end refuses is no mistake in a test that expects
//! pauses: the controller may try.

#![allow(dead_code)]

pub mod shell_quote;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use anyhow::Result;
use async_trait::async_trait;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use dynamo_ft_controller::controller::{Controller, Event, Outcome, Rank, Recovery, Settings};
use dynamo_ft_controller::decision::Policy;
use dynamo_ft_controller::engine::{HttpEngine, http_client};
use dynamo_ft_controller::escalate::Escalator;
use dynamo_ft_controller::round::{FileRoundStore, RoundRecord, RoundStore};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;

/// First store port the test controllers use.
pub const STORE_PORT_BASE: u16 = 40000;

/// vLLM's 503 error while an elastic-EP resize runs.
pub const SCALING: &str = "The model is currently scaling. Please try again later.";

/// vLLM's 503 error from a retired data-parallel rank.
pub const RETIRED: &str = "This data-parallel rank has been retired and is awaiting shutdown.";

/// The `fault_info` of an engine that met a dead peer.
pub const PEER_FAILURE: &str = "EPPeerFailure";

/// The `fault_info` of an engine that a pause stopped (vllm#65200).
pub const PAUSED: &str = "FaultTolerancePause";

/// The vLLM front end a rank runs. Sources: vLLM v0.34.0, and vllm#69913 at
/// fbaf15596d (`rust/src/...` paths below).
///
/// The #69913 mode is a frozen copy of fbaf15596d: no test compares it with
/// upstream. Whenever #69913 moves, re-read these spans at its new head and
/// update this fake and the #69913 tests in `src/protocol.rs` and
/// `src/engine.rs`: `server/src/routes.rs:150-152,245-249`,
/// `server/src/routes/fault_tolerance.rs:25-144`,
/// `server/src/error.rs:74-121`,
/// `engine-core-client/src/client/imp.rs:375-532,957-965`,
/// `engine-core-client/src/protocol/fault_tolerance.rs:24`,
/// `server/src/routes/tests.rs:17010-17320`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrontEnd {
    /// `vllm serve`, vLLM 0.34.0. It marks an order `recovering` in a
    /// background task that runs after its 202 answer
    /// (`entrypoints/serve/fault_tolerance/api_router.py:69-77`,
    /// `v1/engine/core_client.py:1493-1508`). Behind its default, pure ASGI
    /// middleware that task marks the order before another request is
    /// served (inferred from Starlette and uvicorn), so the fake marks it at
    /// once; [`FakeWorld::late_marks`] lets a poll in first.
    Python034,
    /// `VLLM_USE_RUST_FRONTEND=1 vllm serve` with vllm#69913. It marks an
    /// order `recovering` before it answers 202
    /// (`server/src/routes/fault_tolerance.rs:127`,
    /// `engine-core-client/src/client/imp.rs:409-438,511-519`).
    RustPr69913,
    /// `vllm serve` from vLLM main with vllm#65200 (merge commit
    /// 31e19466055f): the 0.34.0 mode plus the `pause` order
    /// (`v1/fault_tolerance/utils.py`, `handle_fault` in
    /// `v1/engine/core_client.py`, `pause` in `engine_core_sentinel.py`),
    /// and the check that `abort` is a boolean, which vLLM 0.35.0 added
    /// (`entrypoints/serve/fault_tolerance/api_router.py:32-33`). Nothing
    /// else that changed in main since 0.34.0 is modelled.
    PythonPr65200,
}

pub fn ms(millis: u64) -> Duration {
    Duration::from_millis(millis)
}

/// Waits (at most 10 s, polling every 10 ms) until `done` is true.
pub async fn wait_until(mut done: impl FnMut() -> bool) {
    let reached = tokio::time::timeout(Duration::from_secs(10), async {
        while !done() {
            tokio::time::sleep(ms(10)).await;
        }
    })
    .await;
    assert!(reached.is_ok(), "the condition was not reached within 10 s");
}

/// Fake engine timing, scaled down from vLLM's.
#[derive(Clone, Copy, Debug)]
pub struct Timing {
    /// vLLM's `_ROUND_CHECKIN_TIMEOUT_SEC` (10 s).
    pub checkin_timeout: Duration,
    /// Wait before survivors are healthy again (vLLM: the round's own work,
    /// such as reloading experts from disk, plus what is left of a stuck
    /// all2all kernel's timeout).
    pub recovery_delay: Duration,
    /// How long `diagnosing` lasts once an engine notices a fault.
    pub detect_delay: Duration,
    /// How long a woken idle engine's step hangs on the dead peer before
    /// the engine notices the fault (vLLM: the collective timeout,
    /// `--cpu-distributed-timeout-seconds`, up to 1800 s when it is not
    /// set). Zero by default.
    pub wake_hang: Duration,
    /// The same for a busy engine's step, which a pause cannot cut short.
    /// Zero by default.
    pub stuck_step: Duration,
}

impl Default for Timing {
    fn default() -> Self {
        Self {
            checkin_timeout: ms(300),
            recovery_delay: ms(50),
            detect_delay: ms(20),
            wake_hang: Duration::ZERO,
            stuck_step: Duration::ZERO,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Healthy,
    Diagnosing,
    Unhealthy,
    Dead,
}

impl Status {
    fn as_str(self) -> &'static str {
        match self {
            Self::Healthy => "healthy",
            Self::Diagnosing => "diagnosing",
            Self::Unhealthy => "unhealthy",
            Self::Dead => "dead",
        }
    }
}

/// An order as one front end received it.
#[derive(Clone, Debug)]
pub struct Order {
    pub rank: u32,
    pub request_id: String,
    pub instruction: String,
    pub params: Value,
    pub at: Instant,
    /// Lost on the way: it never reached the engine.
    pub dropped: bool,
}

/// A wake request as one front end received it.
#[derive(Clone, Debug)]
pub struct Wake {
    pub rank: u32,
    pub at: Instant,
}

/// A pause as one front end received it.
#[derive(Clone, Debug)]
pub struct Pause {
    pub rank: u32,
    pub request_id: String,
    pub at: Instant,
    /// The front end does not know `pause` and answered 400.
    pub refused: bool,
    /// The engine took it: it was `healthy` and does not ignore pauses.
    pub took: bool,
}

/// The front end's record of the last order it handled.
#[derive(Clone, Debug)]
struct Ft {
    state: &'static str,
    request_id: String,
    error: Option<String>,
}

struct Engine {
    status: Status,
    /// Kept by the front end; dropped by every status push.
    ft: Option<Ft>,
    /// Reported while `unhealthy`: [`PEER_FAILURE`], or [`PAUSED`] once a
    /// pause stopped the engine. Kept after a recovery, so a test can read
    /// how the last fault was reported.
    fault_info: &'static str,
    /// A step that meets the dead peer hangs and has not failed yet (see
    /// [`World::meet_fault`]). A pause shows `diagnosing` at once, but cannot
    /// stop the engine before the step ends.
    stuck: bool,
    /// vLLM main only: the front end answers a pause with 202, but the
    /// engine never pauses.
    ignores_pauses: bool,
    /// The front end does not know `pause` and refuses it with HTTP 400.
    refuses_pause: bool,
    /// Something in front of the front end answers the next pause with this
    /// HTTP status, so that pause never arrives.
    next_pause_answer: Option<u16>,
    /// Serves no traffic, so it notices a dead peer only when woken.
    idle: bool,
    /// Answers a status poll only once a pause has settled, so that no poll
    /// shows the `diagnosing` of a pause that settles on its own. Only for
    /// an engine whose pause does settle.
    settle_before_status: bool,
    /// The front end does not answer (process gone, or the controller's
    /// network cannot reach it).
    unreachable: bool,
    /// The front end answers its status route with HTTP 503 and this error,
    /// as vLLM's gate does while an elastic-EP resize runs or once a rank is
    /// retired. The engine behind it keeps running.
    gate: Option<&'static str>,
    /// The front end has answered a status poll with `dead`.
    served_dead: bool,
    /// The front end exits right after it first answers `dead`.
    exit_after_dead: bool,
    /// Dies when the next order arrives, before checking in.
    die_on_order: bool,
    /// The next order is lost before it reaches the engine.
    drop_next_order: bool,
    /// The front end takes the next order up this long after answering it.
    delay_next_order: Option<Duration>,
    /// An order the front end answered but has not taken up yet: it may
    /// still start.
    pending: Option<String>,
    /// Every request id this rank received, across world restarts.
    request_ids: BTreeSet<String>,
    polls: u64,
    /// Orders and pauses answered with 202 that the front end has not handed
    /// to its engine yet (see [`FakeWorld::late_marks`]).
    held: Vec<PendingOrder>,
}

impl Engine {
    fn new() -> Self {
        Self {
            status: Status::Healthy,
            ft: None,
            fault_info: PEER_FAILURE,
            stuck: false,
            ignores_pauses: false,
            refuses_pause: false,
            next_pause_answer: None,
            idle: false,
            settle_before_status: false,
            unreachable: false,
            gate: None,
            served_dead: false,
            exit_after_dead: false,
            die_on_order: false,
            drop_next_order: false,
            delay_next_order: None,
            pending: None,
            request_ids: BTreeSet::new(),
            polls: 0,
            held: Vec::new(),
        }
    }

    /// The engine pushes a status: the front end replaces its entry.
    fn push(&mut self, status: Status) {
        self.status = status;
        self.ft = None;
    }

    fn set_ft(&mut self, state: &'static str, request_id: &str, error: Option<String>) {
        self.ft = Some(Ft {
            state,
            request_id: request_id.to_string(),
            error,
        });
    }

    fn in_flight(&self) -> Option<&str> {
        self.ft
            .as_ref()
            .filter(|ft| ft.state == "recovering")
            .map(|ft| ft.request_id.as_str())
    }
}

struct World {
    timing: Timing,
    front_end: FrontEnd,
    /// The ranks run with `--enable-fault-tolerance`.
    ft_routes: bool,
    /// See [`FakeWorld::late_marks`].
    late_marks: bool,
    /// See [`FakeWorld::stale_polls`].
    stale_polls: u64,
    ranks: u32,
    /// Ranks the engines consider part of the world (vLLM's committed view).
    members: BTreeSet<u32>,
    engines: BTreeMap<u32, Engine>,
    /// A fault is active: a request at a healthy engine makes it notice.
    faulted: bool,
    /// Check-ins per request id. Never deleted, like vLLM's keys.
    checkins: HashMap<String, BTreeSet<u32>>,
    /// When each rank's part of a round failed in `run_round` (an invalid
    /// order, a store that cannot be rebuilt, a check-in timeout or a failed
    /// vote), per request id. The refusals in `World::start` (an engine that
    /// is not `unhealthy`, `die_on_order`) are not recorded. A member that
    /// gave a round up takes no part in its group rebuild.
    failed: HashMap<String, BTreeMap<u32, Instant>>,
    first_order: HashMap<String, (String, Value)>,
    orders: Vec<Order>,
    wakes: Vec<Wake>,
    /// Pauses are no orders: they never show in `orders`.
    pauses: Vec<Pause>,
    /// See [`FakeWorld::expect_pauses`].
    expect_pauses: bool,
    /// Some front end has served a status other than `healthy` since the
    /// world was last all healthy: vLLM itself reported a fault. The
    /// controller may pause only after that, never on lost contact alone.
    fault_served: bool,
    violations: Vec<String>,
    /// Some round carried a store address.
    store_carried: bool,
    /// Ports a store was rebuilt on, with the round that took each.
    store_ports: BTreeMap<u64, String>,
    refused_ports: BTreeSet<u64>,
}

type Shared = Arc<Mutex<World>>;

#[derive(Clone)]
struct Front {
    world: Shared,
    rank: u32,
}

/// The fake world and its front ends.
#[derive(Clone)]
pub struct FakeWorld {
    world: Shared,
    urls: BTreeMap<u32, String>,
}

impl FakeWorld {
    /// A world behind vLLM 0.34.0's Python front ends.
    pub async fn start(ranks: u32, timing: Timing) -> Self {
        Self::start_as(FrontEnd::Python034, ranks, timing).await
    }

    pub async fn start_as(front_end: FrontEnd, ranks: u32, timing: Timing) -> Self {
        let world = Arc::new(Mutex::new(World {
            timing,
            front_end,
            ft_routes: true,
            late_marks: false,
            stale_polls: 0,
            ranks,
            members: (0..ranks).collect(),
            engines: (0..ranks).map(|rank| (rank, Engine::new())).collect(),
            faulted: false,
            checkins: HashMap::new(),
            failed: HashMap::new(),
            first_order: HashMap::new(),
            orders: Vec::new(),
            wakes: Vec::new(),
            pauses: Vec::new(),
            expect_pauses: false,
            fault_served: false,
            violations: Vec::new(),
            store_carried: false,
            store_ports: BTreeMap::new(),
            refused_ports: BTreeSet::new(),
        }));
        let mut urls = BTreeMap::new();
        for rank in 0..ranks {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            urls.insert(rank, format!("http://{}", listener.local_addr().unwrap()));
            let app = Router::new()
                .route("/v1/fault_tolerance/status", get(status))
                .route("/v1/fault_tolerance/apply", post(apply))
                .route("/v1/models", get(models))
                .route("/v1/completions", post(completions))
                .with_state(Front {
                    world: world.clone(),
                    rank,
                });
            tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        }
        Self { world, urls }
    }

    fn lock(&self) -> MutexGuard<'_, World> {
        self.world.lock().unwrap()
    }

    fn engine(&self, rank: u32, change: impl FnOnce(&mut Engine)) {
        change(self.lock().engines.get_mut(&rank).unwrap());
    }

    pub fn url(&self, rank: u32) -> &str {
        &self.urls[&rank]
    }

    /// The rank's process dies: its front end stops answering, and the
    /// survivors run into the fault.
    pub fn kill(&self, rank: u32) {
        let mut world = self.lock();
        world.engines.get_mut(&rank).unwrap().unreachable = true;
        world.faulted = true;
        self.busy_engines_notice(world);
    }

    /// The controller loses contact with the rank, which keeps working: no
    /// engine sees a fault.
    pub fn partition(&self, rank: u32) {
        self.engine(rank, |engine| engine.unreachable = true);
    }

    /// The controller reaches the rank again.
    pub fn heal(&self, rank: u32) {
        self.engine(rank, |engine| engine.unreachable = false);
    }

    /// The rank's front end answers its status route with HTTP 503 and
    /// `{"error": error}`, as the Python front end's elastic-EP gate does;
    /// `None` serves it again. The engine behind it keeps running and still
    /// notices faults. #69913 has no such gate.
    pub fn answer_503(&self, rank: u32, error: Option<&'static str>) {
        let mut world = self.lock();
        assert_ne!(world.front_end, FrontEnd::RustPr69913);
        world.engines.get_mut(&rank).unwrap().gate = error;
    }

    /// The rank's front end exits right after it first answers a status poll
    /// with `dead`: from then on it does not answer.
    pub fn front_end_exits_after_dead(&self, rank: u32) {
        self.engine(rank, |engine| engine.exit_after_dead = true);
    }

    /// The rank's engine dies; its front end reports `dead`.
    pub fn engine_dies(&self, rank: u32) {
        self.dies(self.lock(), rank);
    }

    /// [`FakeWorld::engine_dies`] between two rounds of status polls (see
    /// [`FakeWorld::between_polls`]).
    pub async fn engine_dies_between_polls(&self, rank: u32) {
        let world = self.between_polls().await;
        self.dies(world, rank);
    }

    fn dies(&self, mut world: MutexGuard<'_, World>, rank: u32) {
        world.engines.get_mut(&rank).unwrap().push(Status::Dead);
        world.faulted = true;
        self.busy_engines_notice(world);
    }

    /// A fault every engine sees while nobody dies.
    pub fn transient_fault(&self) {
        self.fault(self.lock());
    }

    /// [`FakeWorld::transient_fault`] between two rounds of status polls
    /// (see [`FakeWorld::between_polls`]).
    pub async fn transient_fault_between_polls(&self) {
        let world = self.between_polls().await;
        self.fault(world);
    }

    fn fault(&self, mut world: MutexGuard<'_, World>) {
        world.faulted = true;
        self.busy_engines_notice(world);
    }

    /// The world's lock, taken when every reachable member has answered the
    /// same number of status polls: no round of polls is half answered. The
    /// controller polls the members with one HTTP call each, so a fault made
    /// in between can show in some answers of a round and not in others,
    /// such as a busy survivor still `healthy` next to a peer already `dead`,
    /// which gets that survivor a pause too. A fault made under this lock
    /// shows in every answer of a round or in none. This holds while the
    /// controller polls every member and every reachable member has answered
    /// every poll, so not while a round is in flight (it polls only the
    /// round's survivors) nor after a member was unreachable.
    async fn between_polls(&self) -> MutexGuard<'_, World> {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            {
                let world = self.lock();
                let settled = {
                    let mut polls = world
                        .members
                        .iter()
                        .filter(|rank| !world.engines[rank].unreachable)
                        .map(|rank| world.engines[rank].polls);
                    let first = polls.next();
                    polls.all(|count| Some(count) == first)
                };
                if settled {
                    return world;
                }
            }
            assert!(
                Instant::now() < deadline,
                "no moment between two rounds of status polls within 5 s"
            );
            tokio::time::sleep(ms(1)).await;
        }
    }

    /// The supervisor restarts the whole world: every rank is back, healthy,
    /// on its original store.
    pub fn restart_world(&self) {
        let mut world = self.lock();
        world.members = (0..world.ranks).collect();
        world.faulted = false;
        world.fault_served = false;
        world.store_carried = false;
        world.store_ports.clear();
        for engine in world.engines.values_mut() {
            engine.push(Status::Healthy);
            engine.fault_info = PEER_FAILURE;
            engine.stuck = false;
            engine.ignores_pauses = false;
            engine.unreachable = false;
            engine.gate = None;
            engine.served_dead = false;
            engine.exit_after_dead = false;
            engine.die_on_order = false;
            engine.drop_next_order = false;
            engine.delay_next_order = None;
            engine.next_pause_answer = None;
            engine.pending = None;
        }
    }

    pub fn set_idle(&self, rank: u32, idle: bool) {
        self.engine(rank, |engine| engine.idle = idle);
    }

    /// Rank `rank` answers no status poll while its pause is still settling
    /// (see [`settle_pause`]). Set it only for a rank whose pause settles.
    pub fn settle_before_status(&self, rank: u32) {
        self.engine(rank, |engine| engine.settle_before_status = true);
    }

    /// The ranks run without `--enable-fault-tolerance`: neither front end
    /// serves the fault-tolerance routes (Python 0.34.0
    /// `entrypoints/launchers/api_server/routers.py:92-97`; #69913
    /// `server/src/routes.rs:245-249`), so both answer 404.
    pub fn disable_ft(&self) {
        self.lock().ft_routes = false;
    }

    /// Python front end only: a status poll gets in between an order's 202
    /// and its `recovering` mark, as it can behind a `BaseHTTPMiddleware`
    /// (inferred; see the README's Front ends). The front end then hands
    /// each order to its engine only once it has answered one more status
    /// poll, so the controller always meets that window. vLLM main handles
    /// a pause after its 202 too, so a pause then also reaches its engine
    /// only after that poll, which still shows the engine `healthy`.
    pub fn late_marks(&self) {
        let mut world = self.lock();
        assert_ne!(world.front_end, FrontEnd::RustPr69913);
        world.late_marks = true;
    }

    /// Status polls answered while their front end held an order or a pause
    /// it had already answered with 202 (see [`FakeWorld::late_marks`]).
    pub fn stale_polls(&self) -> u64 {
        self.lock().stale_polls
    }

    /// Rebuilding the store on `port` fails (say, the port is taken).
    pub fn refuse_store_port(&self, port: u16) {
        self.lock().refused_ports.insert(u64::from(port));
    }

    /// The rank dies when its next order arrives, before checking in.
    pub fn die_on_order(&self, rank: u32) {
        self.engine(rank, |engine| engine.die_on_order = true);
    }

    /// The rank's next order is lost on the way: its front end answers, but
    /// the engine never sees the order. Python front end only: #69913 marks
    /// an order before it answers 202.
    pub fn drop_next_order(&self, rank: u32) {
        let mut world = self.lock();
        assert_ne!(world.front_end, FrontEnd::RustPr69913);
        world.engines.get_mut(&rank).unwrap().drop_next_order = true;
    }

    /// The rank's front end answers its next order at once (202), but takes
    /// it up only `delay` later: vLLM's recovery task runs after the answer.
    /// Python front end only: #69913 marks an order before it answers 202.
    pub fn delay_next_order(&self, rank: u32, delay: Duration) {
        let mut world = self.lock();
        assert_ne!(world.front_end, FrontEnd::RustPr69913);
        world.engines.get_mut(&rank).unwrap().delay_next_order = Some(delay);
    }

    /// Pauses are allowed in this test. Off by default: then any pause is a
    /// violation, even one that a front end refuses. So the tests without
    /// `--pause-survivors` show that the controller then sends none, and the
    /// tests that turn it on but do not call this show that it sends none in
    /// their case (lost contact, an unconfirmed removal, a dry run).
    pub fn expect_pauses(&self) {
        self.lock().expect_pauses = true;
    }

    /// vLLM main only: the rank's front end answers a pause with 202, but its
    /// engine never pauses, as when the pause fails after the answer (vLLM
    /// records nothing then).
    pub fn ignore_pauses(&self, rank: u32) {
        let mut world = self.lock();
        assert_eq!(world.front_end, FrontEnd::PythonPr65200);
        world.engines.get_mut(&rank).unwrap().ignores_pauses = true;
    }

    /// The rank's front end does not know `pause` and refuses it with HTTP
    /// 400, as vLLM 0.35.0 does: a world of mixed vLLM versions.
    pub fn refuse_pause(&self, rank: u32) {
        self.engine(rank, |engine| engine.refuses_pause = true);
    }

    /// Something in front of the rank's front end, such as a gateway,
    /// answers the rank's next pause with HTTP `status` (say 429), so that
    /// pause never arrives.
    pub fn answer_next_pause_with(&self, rank: u32, status: u16) {
        self.engine(rank, |engine| engine.next_pause_answer = Some(status));
    }

    pub fn pauses(&self) -> Vec<Pause> {
        self.lock().pauses.clone()
    }

    pub fn pauses_of(&self, rank: u32) -> Vec<Pause> {
        self.lock()
            .pauses
            .iter()
            .filter(|pause| pause.rank == rank)
            .cloned()
            .collect()
    }

    /// The `fault_info` the rank reported in its last fault.
    pub fn fault_info(&self, rank: u32) -> &'static str {
        self.lock().engines[&rank].fault_info
    }

    /// When the rank's part of round `request_id` failed in `run_round`, if
    /// it did. A refusal when the order was taken up (`World::start`) is not
    /// recorded, so it gives `None`.
    pub fn failed_at(&self, rank: u32, request_id: &str) -> Option<Instant> {
        self.lock().failed.get(request_id)?.get(&rank).copied()
    }

    pub fn orders(&self) -> Vec<Order> {
        self.lock().orders.clone()
    }

    pub fn wakes(&self) -> Vec<Wake> {
        self.lock().wakes.clone()
    }

    pub fn wakes_of(&self, rank: u32) -> usize {
        self.lock()
            .wakes
            .iter()
            .filter(|wake| wake.rank == rank)
            .count()
    }

    pub fn violations(&self) -> Vec<String> {
        self.lock().violations.clone()
    }

    pub fn members(&self) -> BTreeSet<u32> {
        self.lock().members.clone()
    }

    pub fn status(&self, rank: u32) -> Status {
        self.lock().engines[&rank].status
    }

    pub fn polls(&self, rank: u32) -> u64 {
        self.lock().engines[&rank].polls
    }

    /// Every busy engine that is still healthy runs into the fault in its
    /// current step ([`World::meet_fault`]). The steps start under the lock
    /// that made the fault, so no status poll sees the fault without them.
    fn busy_engines_notice(&self, mut world: MutexGuard<'_, World>) {
        let hang = world.timing.stuck_step;
        let busy: Vec<u32> = world
            .members
            .iter()
            .copied()
            .filter(|rank| {
                let engine = &world.engines[rank];
                !engine.idle && !engine.unreachable && engine.status == Status::Healthy
            })
            .collect();
        let started: Vec<u32> = busy
            .into_iter()
            .filter(|&rank| world.meet_fault(rank, hang))
            .collect();
        drop(world);
        for rank in started {
            notice(&self.world, rank, hang);
        }
    }
}

/// Finishes the step that [`World::meet_fault`] started: once it has hung
/// for `hang` (vLLM: the collective timeout), the engine reports
/// `diagnosing`, and `detect_delay` later `unhealthy`. A pause during the
/// hang shows `diagnosing` at once, but the engine stops only when the step
/// ends, and then reports the real fault.
fn notice(world: &Shared, rank: u32, hang: Duration) {
    let world = world.clone();
    tokio::spawn(async move {
        if !hang.is_zero() {
            tokio::time::sleep(hang).await;
            let mut world = world.lock().unwrap();
            let engine = world.engines.get_mut(&rank).unwrap();
            // A restart in the meantime cleared `stuck`.
            if !std::mem::take(&mut engine.stuck)
                || engine.unreachable
                || !matches!(engine.status, Status::Healthy | Status::Diagnosing)
            {
                return;
            }
            engine.fault_info = PEER_FAILURE;
            engine.push(Status::Diagnosing);
        }
        let delay = world.lock().unwrap().timing.detect_delay;
        tokio::time::sleep(delay).await;
        let mut world = world.lock().unwrap();
        let engine = world.engines.get_mut(&rank).unwrap();
        if engine.status == Status::Diagnosing {
            engine.push(Status::Unhealthy);
        }
    });
}

/// A paused engine that is not stuck in a step stops at once: it reports
/// `unhealthy` with [`PAUSED`] `detect_delay` after the pause (vLLM: after
/// its pending GPU work).
fn settle_pause(world: &Shared, rank: u32) {
    let world = world.clone();
    tokio::spawn(async move {
        let delay = world.lock().unwrap().timing.detect_delay;
        tokio::time::sleep(delay).await;
        let mut world = world.lock().unwrap();
        let engine = world.engines.get_mut(&rank).unwrap();
        if engine.status == Status::Diagnosing {
            engine.fault_info = PAUSED;
            engine.push(Status::Unhealthy);
        }
    });
}

async fn hang_if_unreachable(front: &Front) {
    let unreachable = front.world.lock().unwrap().engines[&front.rank].unreachable;
    if unreachable {
        std::future::pending::<()>().await;
    }
}

/// The 404 of a route that is not served: FastAPI's default body (Python),
/// axum's empty one (Rust).
fn not_found(front_end: FrontEnd) -> Response {
    match front_end {
        FrontEnd::Python034 | FrontEnd::PythonPr65200 => {
            (StatusCode::NOT_FOUND, Json(json!({"detail": "Not Found"}))).into_response()
        }
        FrontEnd::RustPr69913 => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn status(State(front): State<Front>) -> Response {
    hang_if_unreachable(&front).await;
    loop {
        let settling = {
            let world = front.world.lock().unwrap();
            let engine = &world.engines[&front.rank];
            engine.settle_before_status && engine.status == Status::Diagnosing
        };
        if !settling {
            break;
        }
        tokio::time::sleep(ms(1)).await;
    }
    let mut world = front.world.lock().unwrap();
    if !world.ft_routes {
        return not_found(world.front_end);
    }
    let engine = world.engines.get_mut(&front.rank).unwrap();
    engine.polls += 1;
    if let Some(error) = engine.gate {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": error})),
        )
            .into_response();
    }
    if engine.status == Status::Dead {
        engine.served_dead = true;
        // This answer still goes out; later polls hang.
        if engine.exit_after_dead {
            engine.unreachable = true;
        }
    }
    let mut entry = json!({"id": front.rank, "status": engine.status.as_str()});
    if engine.status == Status::Unhealthy {
        entry["fault_info"] = json!(engine.fault_info);
    }
    if let Some(ft) = &engine.ft {
        entry["ft_state"] = json!(ft.state);
        entry["last_ft_request_id"] = json!(ft.request_id);
        if let Some(error) = &ft.error {
            entry["ft_error"] = json!(error);
        }
    }
    let served_fault = engine.status != Status::Healthy;
    let held = std::mem::take(&mut engine.held);
    world.stale_polls += u64::from(!held.is_empty());
    world.fault_served |= served_fault;
    // This answer still shows the rank as it was before the held orders and
    // pauses; only now does the front end hand them to its engine.
    let mut settles = false;
    let mut taken: Vec<(PendingOrder, Take)> = Vec::new();
    for order in held {
        if order.instruction == "pause" {
            settles |= world.pause(front.rank, &order.request_id, &order.params);
        } else {
            let take = world.receive(
                front.rank,
                &order.request_id,
                &order.instruction,
                &order.params,
            );
            taken.push((order, take));
        }
    }
    drop(world);
    if settles {
        settle_pause(&front.world, front.rank);
    }
    for (order, take) in taken {
        run_order(&front.world, front.rank, order, take);
    }
    (
        StatusCode::OK,
        Json(json!({"schema_version": 1, "total_engines": 1, "engines": [entry]})),
    )
        .into_response()
}

async fn models(State(front): State<Front>) -> Json<Value> {
    hang_if_unreachable(&front).await;
    Json(json!({"object": "list", "data": [{"id": "fake-model", "object": "model"}]}))
}

async fn completions(State(front): State<Front>, Json(body): Json<Value>) -> Json<Value> {
    hang_if_unreachable(&front).await;
    let hang = {
        let mut world = front.world.lock().unwrap();
        if body["model"] != "fake-model" || body["max_tokens"] != 1 {
            world
                .violations
                .push(format!("unexpected wake request {body}"));
        }
        world.wakes.push(Wake {
            rank: front.rank,
            at: Instant::now(),
        });
        // The step that runs this request meets the dead peer.
        let hang = world.timing.wake_hang;
        (world.faulted && world.meet_fault(front.rank, hang)).then_some(hang)
    };
    if let Some(hang) = hang {
        notice(&front.world, front.rank, hang);
    }
    Json(json!({
        "id": "cmpl-fake",
        "object": "text_completion",
        "model": "fake-model",
        "choices": [{"index": 0, "text": "pong", "finish_reason": "length"}],
    }))
}

/// Why a front end refuses an order body, in its own words. Python 0.34.0
/// (`entrypoints/serve/fault_tolerance/api_router.py:20-35`) and #69913
/// (`server/src/routes/fault_tolerance.rs:25-107`) give the same messages
/// for a string instruction. vLLM 0.34.0 is the only front end that takes
/// a non-boolean `abort`: #69913 refuses it, and so does vLLM main, as
/// vLLM 0.35.0 does (`entrypoints/serve/fault_tolerance/api_router.py:32-33`).
/// For other JSON instructions, which the controller cannot send, all differ
/// from the fake: they treat any falsy value (`false`, `0`, `[]`, `{}`) as
/// missing, and Python prints the value with `str()`. `knows_pause`: the
/// front end has vllm#65200.
fn malformed(front_end: FrontEnd, knows_pause: bool, body: &Value) -> Option<String> {
    let Some(body) = body.as_object() else {
        return Some("Request body must be a JSON object.".to_string());
    };
    match body.get("instruction") {
        None | Some(Value::Null) => return Some("'instruction' is required.".to_string()),
        Some(Value::String(text)) if text.is_empty() => {
            return Some("'instruction' is required.".to_string());
        }
        // Python 0.34.0 and #69913 allow only `retry` and `scale_down`
        // (Python `v1/fault_tolerance/utils.py:10`, #69913
        // `engine-core-client/src/protocol/fault_tolerance.rs:24`); vLLM main
        // with vllm#65200 also allows `pause` (the same Python file).
        Some(Value::String(text))
            if matches!(text.as_str(), "retry" | "scale_down")
                || (knows_pause && text == "pause") => {}
        Some(Value::String(text)) => return Some(format!("Invalid instruction: '{text}'.")),
        Some(other) => return Some(format!("Invalid instruction: '{other}'.")),
    }
    let params = match body.get("params") {
        None => None,
        Some(Value::Object(params)) => Some(params),
        Some(_) => return Some("'params' must be an object.".to_string()),
    };
    if front_end != FrontEnd::Python034
        && params
            .and_then(|params| params.get("abort"))
            .is_some_and(|abort| !abort.is_boolean())
    {
        return Some("'abort' must be a boolean.".to_string());
    }
    match body.get("request_id") {
        Some(Value::String(id)) if !id.is_empty() => None,
        _ => Some("'request_id' must be a non-empty string.".to_string()),
    }
}

/// A 400 in each front end's OpenAI-style error body. Python 0.34.0 names
/// the HTTP status (`entrypoints/serve/exception_handling/handlers/http.py:24-31`);
/// #69913 names an error class (`server/src/error.rs:74-79`).
fn bad_request(front_end: FrontEnd, message: &str) -> Response {
    let kind = match front_end {
        FrontEnd::Python034 | FrontEnd::PythonPr65200 => "Bad Request",
        FrontEnd::RustPr69913 => "BadRequestError",
    };
    let body = json!({"error": {"message": message, "type": kind, "param": null, "code": 400}});
    (StatusCode::BAD_REQUEST, Json(body)).into_response()
}

async fn apply(State(front): State<Front>, Json(body): Json<Value>) -> Response {
    let rank = front.rank;
    let request_id = body["request_id"].as_str().unwrap_or_default().to_string();
    let instruction = body["instruction"].as_str().unwrap_or_default().to_string();
    let params = body["params"].clone();
    {
        let mut world = front.world.lock().unwrap();
        if world.engines[&rank].unreachable || world.engines[&rank].gate.is_some() {
            world.violations.push(format!(
                "order {request_id} sent to unreachable rank {rank}"
            ));
        }
    }
    hang_if_unreachable(&front).await;
    let order = PendingOrder {
        request_id: request_id.clone(),
        instruction,
        params,
    };
    let order = {
        let mut world = front.world.lock().unwrap();
        if order.instruction == "pause" {
            let answer = world
                .engines
                .get_mut(&rank)
                .unwrap()
                .next_pause_answer
                .take();
            if let Some(code) = answer {
                // Answered in front of the front end: the pause never arrives.
                world.pause_not_delivered(rank, &request_id, false);
                return StatusCode::from_u16(code).unwrap().into_response();
            }
        }
        if !world.ft_routes {
            return not_found(world.front_end);
        }
        let knows_pause = world.knows_pause(rank);
        if let Some(message) = malformed(world.front_end, knows_pause, &body) {
            if order.instruction == "pause" && !knows_pause {
                world.pause_not_delivered(rank, &request_id, true);
            } else {
                world
                    .violations
                    .push(format!("order {body} refused as malformed: {message}"));
            }
            return bad_request(world.front_end, &message);
        }
        if order.instruction == "pause" {
            // A pause is no round: it never reaches `receive` or `start`.
            // vLLM main handles it after the 202 too, so with late marks the
            // next status answer hands it on (see `status`).
            if world.late_marks {
                world.engines.get_mut(&rank).unwrap().held.push(order);
                return accepted(&request_id);
            }
            let settles = world.pause(rank, &request_id, &order.params);
            drop(world);
            if settles {
                settle_pause(&front.world, rank);
            }
            return accepted(&request_id);
        }
        if world.late_marks {
            // Handed on by the next status answer (see `status`).
            world.engines.get_mut(&rank).unwrap().held.push(order);
            None
        } else {
            let take = world.receive(rank, &order.request_id, &order.instruction, &order.params);
            Some((order, take))
        }
    };
    if let Some((order, take)) = order {
        run_order(&front.world, rank, order, take);
    }
    accepted(&request_id)
}

/// The 202 to an order or a pause: the same body in both front ends (Python
/// `api_router.py:70-77`, #69913 `server/src/routes/fault_tolerance.rs:129-135`).
fn accepted(request_id: &str) -> Response {
    let body = json!({
        "message": "Request accepted; poll /v1/fault_tolerance/status for updates.",
        "request_id": request_id,
    });
    (StatusCode::ACCEPTED, Json(body)).into_response()
}

/// An order a front end has answered with 202.
struct PendingOrder {
    request_id: String,
    instruction: String,
    params: Value,
}

/// Runs the engine's part of an order its front end has handed on, when
/// [`World::receive`] says so.
fn run_order(world: &Shared, rank: u32, order: PendingOrder, take: Take) {
    let PendingOrder {
        request_id,
        instruction,
        params,
    } = order;
    match take {
        Take::Now => {
            tokio::spawn(run_round(
                world.clone(),
                rank,
                request_id,
                instruction,
                params,
            ));
        }
        Take::Later(delay) => {
            let world = world.clone();
            tokio::spawn(async move {
                tokio::time::sleep(delay).await;
                let started = world.lock().unwrap().start(rank, &request_id, &instruction);
                if started {
                    run_round(world, rank, request_id, instruction, params).await;
                }
            });
        }
        Take::Never => {}
    }
}

/// When the front end's recovery task takes an order up.
enum Take {
    /// At once, and the engine works on it.
    Now,
    /// This long after the 202 answer.
    Later(Duration),
    /// Never: the order was lost, or rejected at once.
    Never,
}

fn removed_ranks(params: &Value) -> BTreeSet<u32> {
    params["removed_dp_ranks"]
        .as_array()
        .map(|ranks| {
            ranks
                .iter()
                .map(|rank| u32::try_from(rank.as_u64().unwrap()).unwrap())
                .collect()
        })
        .unwrap_or_default()
}

fn store_port(params: &Value) -> Option<u64> {
    match (params.get("dp_master_ip"), params.get("dp_store_port")) {
        (None, None) => None,
        (Some(Value::String(_)), Some(port)) => Some(port.as_u64().unwrap()),
        other => panic!("malformed store address {other:?}"),
    }
}

impl World {
    fn is_gone(&self, rank: u32) -> bool {
        let engine = &self.engines[&rank];
        engine.unreachable || engine.status == Status::Dead
    }

    /// The store's host: the lowest live rank.
    fn store_host(&self) -> Option<u32> {
        self.members.first().copied()
    }

    /// Records an order as its front end receives it and checks it for
    /// controller mistakes. Returns when the front end takes it up.
    fn receive(&mut self, rank: u32, id: &str, instruction: &str, params: &Value) -> Take {
        let engine = self.engines.get_mut(&rank).unwrap();
        let dropped = std::mem::take(&mut engine.drop_next_order);
        let delay = engine.delay_next_order.take();
        self.orders.push(Order {
            rank,
            request_id: id.to_string(),
            instruction: instruction.to_string(),
            params: params.clone(),
            at: Instant::now(),
            dropped,
        });

        // What the controller must never do.
        let removed = removed_ranks(params);
        if !self.members.contains(&rank) || removed.contains(&rank) {
            self.violations.push(format!(
                "order {id} sent to rank {rank}, which is not a survivor"
            ));
        }
        // Only a rank whose front end answered `dead` may be removed: an
        // unreachable rank may be alive behind a network fault.
        for &gone in &removed {
            if !self.engines[&gone].served_dead {
                self.violations.push(format!(
                    "order {id} removes rank {gone}, whose front end never reported dead"
                ));
            }
        }
        match self.first_order.get(id) {
            Some((first, first_params)) if first != instruction || first_params != params => {
                self.violations
                    .push(format!("order {id} differs between ranks"));
            }
            Some(_) => {}
            None => {
                self.first_order
                    .insert(id.to_string(), (instruction.to_string(), params.clone()));
            }
        }
        if store_port(params).is_some() {
            self.store_carried = true;
        } else if self.store_carried {
            self.violations.push(format!(
                "round {id} carries no store address after a store round"
            ));
        }
        if !self
            .engines
            .get_mut(&rank)
            .unwrap()
            .request_ids
            .insert(id.to_string())
        {
            self.violations
                .push(format!("request id {id} reused at rank {rank}"));
        }
        let in_flight = self.engines[&rank].in_flight().map(str::to_string);
        if let Some(other) = in_flight {
            // vLLM rejects it without touching the status.
            self.violations.push(format!(
                "order {id} sent to rank {rank} while round {other} is in flight there"
            ));
            return Take::Never;
        }
        // Either order may now start first, and both rounds race here.
        if let Some(other) = self.engines[&rank].pending.clone() {
            self.violations.push(format!(
                "order {id} sent to rank {rank} while its order of round {other} may still start"
            ));
        }
        if dropped {
            return Take::Never;
        }
        if let Some(delay) = delay {
            self.engines.get_mut(&rank).unwrap().pending = Some(id.to_string());
            return Take::Later(delay);
        }
        if self.start(rank, id, instruction) {
            Take::Now
        } else {
            Take::Never
        }
    }

    /// The front end takes the order up (vLLM's `handle_fault`), then the
    /// engine (`handle_command`). True when the engine starts working on it.
    fn start(&mut self, rank: u32, id: &str, instruction: &str) -> bool {
        let engine = self.engines.get_mut(&rank).unwrap();
        if engine.pending.as_deref() == Some(id) {
            engine.pending = None;
        }
        // vLLM's rules: the front end rejects the order while another one is
        // in flight, without touching the status; otherwise it marks it in
        // flight, and the engine takes it only from `unhealthy`.
        if engine.in_flight().is_some() {
            return false;
        }
        if engine.die_on_order {
            engine.push(Status::Dead);
            engine.set_ft(
                "failed",
                id,
                Some("engine core died\nTraceback (most recent call last): ...".to_string()),
            );
            return false;
        }
        if engine.status != Status::Unhealthy {
            let error = format!(
                "[FT] Rejecting {instruction} on engine {rank}: status is {}",
                engine.status.as_str().to_ascii_uppercase()
            );
            engine.set_ft("failed", id, Some(error));
            return false;
        }
        engine.set_ft("recovering", id, None);
        true
    }

    /// The engine's part of round `id` failed: the front end records it, and
    /// the engine's status stays as it is.
    fn fail(&mut self, rank: u32, id: &str, error: String) {
        self.failed
            .entry(id.to_string())
            .or_default()
            .entry(rank)
            .or_insert_with(Instant::now);
        self.engines
            .get_mut(&rank)
            .unwrap()
            .set_ft("failed", id, Some(error));
    }

    /// The rank's engine runs a step that touches the dead peer, if it is
    /// healthy and in no such step yet. With no `hang` it reports
    /// `diagnosing` at once; otherwise the step hangs that long first. True
    /// when [`notice`] must finish the step.
    fn meet_fault(&mut self, rank: u32, hang: Duration) -> bool {
        let engine = self.engines.get_mut(&rank).unwrap();
        if engine.status != Status::Healthy || engine.unreachable || engine.stuck {
            return false;
        }
        if hang.is_zero() {
            engine.fault_info = PEER_FAILURE;
            engine.push(Status::Diagnosing);
        } else {
            engine.stuck = true;
        }
        true
    }

    /// The rank's front end knows `pause` (vllm#65200).
    fn knows_pause(&self, rank: u32) -> bool {
        self.front_end == FrontEnd::PythonPr65200 && !self.engines[&rank].refuses_pause
    }

    /// The checks every pause gets, whether its front end knows `pause` or
    /// not.
    fn check_pause(&mut self, rank: u32, id: &str) {
        if !self.expect_pauses {
            self.violations.push(format!(
                "pause {id} sent to rank {rank} in a test that expects none"
            ));
        }
        // One set per rank for rounds and pauses alike.
        if !self
            .engines
            .get_mut(&rank)
            .unwrap()
            .request_ids
            .insert(id.to_string())
        {
            self.violations
                .push(format!("request id {id} reused at rank {rank}"));
        }
    }

    /// A pause that never reached the engine: a front end without `pause`
    /// refused it with 400 (`refused`), or something in front of the front
    /// end answered it ([`FakeWorld::answer_next_pause_with`]). No mistake by
    /// itself: the controller cannot tell old front ends from new ones
    /// without trying.
    fn pause_not_delivered(&mut self, rank: u32, id: &str, refused: bool) {
        self.check_pause(rank, id);
        self.pauses.push(Pause {
            rank,
            request_id: id.to_string(),
            at: Instant::now(),
            refused,
            took: false,
        });
    }

    /// A front end with vllm#65200 answers a pause with 202, whatever the
    /// engine then does. vLLM's rule: only a `healthy` engine takes it, and
    /// reports `diagnosing` at once; nothing else changes, and nothing is
    /// recorded for the status route. Checks the pause for controller
    /// mistakes. True when the engine then stops by itself (see
    /// [`settle_pause`]); false when it took no pause or is stuck in a step
    /// (see [`notice`]).
    fn pause(&mut self, rank: u32, id: &str, params: &Value) -> bool {
        self.check_pause(rank, id);
        if !self.members.contains(&rank) {
            self.violations.push(format!(
                "pause {id} sent to rank {rank}, which is not a survivor"
            ));
        }
        if !self.fault_served {
            self.violations.push(format!(
                "pause {id} sent to rank {rank} while no front end has reported a fault"
            ));
        }
        if *params != json!({}) {
            self.violations
                .push(format!("pause {id} carries params {params}"));
        }
        let engine = &self.engines[&rank];
        let round = engine
            .in_flight()
            .or(engine.pending.as_deref())
            .map(str::to_string);
        if let Some(round) = round {
            self.violations.push(format!(
                "pause {id} sent to rank {rank} while round {round} may still run there"
            ));
        }
        let engine = self.engines.get_mut(&rank).unwrap();
        let took = engine.status == Status::Healthy && !engine.ignores_pauses;
        if took {
            engine.push(Status::Diagnosing);
        }
        let settles = took && !engine.stuck;
        self.pauses.push(Pause {
            rank,
            request_id: id.to_string(),
            at: Instant::now(),
            refused: false,
            took,
        });
        settles
    }
}

/// How an engine's part of a round starts.
enum Start {
    CheckIn,
    /// The order is invalid or the store cannot be rebuilt.
    Fail(String),
}

/// One engine's part of a round.
async fn run_round(world: Shared, rank: u32, id: String, instruction: String, params: Value) {
    let removed = removed_ranks(&params);
    let scale_down = instruction == "scale_down";
    let (timing, expected) = {
        let mut world = world.lock().unwrap();
        let expected: BTreeSet<u32> = world.members.difference(&removed).copied().collect();
        let host = world.store_host();
        let newly_dead = removed.iter().any(|rank| world.members.contains(rank));
        let start = if scale_down
            && (removed.is_empty()
                || removed.iter().any(|&gone| gone >= world.ranks)
                || removed.contains(&rank)
                || !newly_dead
                || expected.is_empty())
        {
            Start::Fail(format!(
                "Invalid removed_dp_ranks {removed:?} for engine {rank}"
            ))
        } else if let Some(host) = host.filter(|host| scale_down && removed.contains(host)) {
            match store_port(&params) {
                None => {
                    world.violations.push(format!(
                        "round {id} removes store host {host} without a new store"
                    ));
                    Start::Fail(format!(
                        "dp_store_port and dp_master_ip required when the store master (rank {host}) is removed"
                    ))
                }
                Some(port) if world.refused_ports.contains(&port) => {
                    Start::Fail(format!("cannot bind the coordination store on port {port}"))
                }
                Some(port) => match world.store_ports.get(&port) {
                    Some(owner) if *owner != id => Start::Fail(format!(
                        "cannot bind the coordination store on port {port}: round {owner} took it"
                    )),
                    _ => {
                        world.store_ports.insert(port, id.clone());
                        Start::CheckIn
                    }
                },
            }
        } else {
            // vLLM ignores a store address unless the round removes the
            // store's host.
            Start::CheckIn
        };
        if let Start::Fail(error) = start {
            world.fail(rank, &id, error);
            return;
        }
        world.checkins.entry(id.clone()).or_default().insert(rank);
        (world.timing, expected)
    };

    let deadline = Instant::now() + timing.checkin_timeout;
    loop {
        let complete = world
            .lock()
            .unwrap()
            .checkins
            .get(&id)
            .is_some_and(|checked_in| expected.is_subset(checked_in));
        if complete {
            break;
        }
        if Instant::now() >= deadline {
            let error = format!(
                "[FT] Not all engines joined recovery round '{id}' within {:?}",
                timing.checkin_timeout
            );
            world.lock().unwrap().fail(rank, &id, error);
            return;
        }
        tokio::time::sleep(ms(5)).await;
    }

    tokio::time::sleep(timing.recovery_delay).await;
    let mut world = world.lock().unwrap();
    // Every survivor votes on the outcome over the rebuilt group. A member
    // that is gone, or that gave the round up before this engine checked in
    // (on stale keys; vLLM then waits in the rebuild, see the module doc),
    // takes no part in the rebuild, so the vote fails.
    let member_gave_up = world
        .failed
        .get(&id)
        .is_some_and(|failed| failed.keys().any(|member| expected.contains(member)));
    if member_gave_up || expected.iter().any(|&member| world.is_gone(member)) {
        if scale_down {
            // Terminal: vLLM requires a full restart.
            world.engines.get_mut(&rank).unwrap().push(Status::Dead);
        }
        world.fail(rank, &id, "[FT] Recovery vote failed".to_string());
        return;
    }
    if scale_down {
        world.members.retain(|member| !removed.contains(member));
    }
    world.engines.get_mut(&rank).unwrap().push(Status::Healthy);
    let all_healthy = world
        .members
        .iter()
        .all(|member| world.engines[member].status == Status::Healthy);
    if all_healthy {
        world.faulted = false;
        world.fault_served = false;
    }
}

/// Controller settings scaled for tests: 20 ms polls, a 400 ms grace for a
/// rank that is unreachable during a fault, and a 3 s pause deadline: longer
/// than the 1 s stuck step of
/// `a_paused_busy_survivor_starts_the_deadline_at_its_real_fault`, shorter
/// than the 5 s recovery deadline.
pub fn settings(world: &str) -> Settings {
    Settings {
        world: world.to_string(),
        poll_interval: ms(20),
        policy: Policy {
            unreachable_grace: ms(400),
            wake_after: ms(100),
            wake_max_gap: ms(400),
            max_rounds: 3,
            recovery_deadline: Duration::from_secs(5),
            pause_survivors: false,
            pause_deadline: Duration::from_secs(3),
        },
        round_timeout: None,
        retry_abort: false,
        store_port_base: STORE_PORT_BASE,
        dry_run: false,
        remind_every: ms(200),
    }
}

/// The store address rank `rank` advertises in the tests.
pub fn store_host(rank: u32) -> String {
    format!("10.0.0.{rank}")
}

pub fn file_store(dir: &Path, world: &str) -> Arc<dyn RoundStore> {
    Arc::new(FileRoundStore::new(dir, world))
}

/// Records escalations instead of running a command.
#[derive(Default)]
pub struct RecordingEscalator {
    pub calls: Mutex<Vec<(String, String)>>,
}

#[async_trait]
impl Escalator for RecordingEscalator {
    async fn escalate(&self, world: &str, reason: &str) -> Result<()> {
        self.calls
            .lock()
            .unwrap()
            .push((world.to_string(), reason.to_string()));
        Ok(())
    }
}

/// A controller running against a fake world.
pub struct Running {
    pub events: mpsc::UnboundedReceiver<Event>,
    pub escalator: Arc<RecordingEscalator>,
    stop: Option<oneshot::Sender<()>>,
    task: JoinHandle<Result<Outcome>>,
}

impl Running {
    /// Starts a controller for the fake's current members over real HTTP.
    pub fn start(fake: &FakeWorld, settings: Settings, rounds: Arc<dyn RoundStore>) -> Self {
        Self::start_ranks(fake, fake.members(), settings, rounds)
    }

    /// Starts a controller for `ranks` of the fake over real HTTP.
    pub fn start_ranks(
        fake: &FakeWorld,
        ranks: impl IntoIterator<Item = u32>,
        settings: Settings,
        rounds: Arc<dyn RoundStore>,
    ) -> Self {
        Self::start_timed(fake, ranks, settings, rounds, ms(250))
    }

    /// Like [`Running::start`], but each call to a front end may take 5 s
    /// instead of 250 ms. For tests in which every front end keeps
    /// answering: a slow answer on a busy machine then only delays a step.
    /// With 250 ms it would count as lost contact, which turns pausing off
    /// for that step and can wake a survivor that the test expects paused,
    /// or it would hide a pause's answer from the controller. The grace of
    /// [`settings`] (400 ms) no longer covers a call that times out, so a
    /// front end that stopped answering would count as lost at once.
    pub fn start_patient(
        fake: &FakeWorld,
        settings: Settings,
        rounds: Arc<dyn RoundStore>,
    ) -> Self {
        let patient = Duration::from_secs(5);
        Self::start_timed(fake, fake.members(), settings, rounds, patient)
    }

    fn start_timed(
        fake: &FakeWorld,
        ranks: impl IntoIterator<Item = u32>,
        settings: Settings,
        rounds: Arc<dyn RoundStore>,
        call_timeout: Duration,
    ) -> Self {
        let client = http_client().unwrap();
        let ranks = ranks
            .into_iter()
            .map(|rank| {
                let url = fake.url(rank).parse().unwrap();
                let engine =
                    HttpEngine::new(client.clone(), &url, call_timeout, call_timeout).unwrap();
                let member = Rank {
                    engine: Arc::new(engine),
                    store_host: store_host(rank),
                };
                (rank, member)
            })
            .collect();
        let escalator = Arc::new(RecordingEscalator::default());
        let (events_tx, events) = mpsc::unbounded_channel();
        let (stop, stopped) = oneshot::channel::<()>();
        let controller = Controller::new(settings, ranks, rounds, escalator.clone())
            .unwrap()
            .with_events(events_tx);
        let task = tokio::spawn(controller.run(async move {
            // Dropping the sender stops the controller too.
            let _ = stopped.await;
        }));
        Self {
            events,
            escalator,
            stop: Some(stop),
            task,
        }
    }

    pub async fn next_event(&mut self) -> Event {
        let next = tokio::time::timeout(Duration::from_secs(10), self.events.recv())
            .await
            .expect("timed out waiting for a controller event");
        match next {
            Some(event) => event,
            None => panic!("the controller ended: {:?}", (&mut self.task).await),
        }
    }

    /// Waits for the first event `pick` returns something for.
    pub async fn next_matching<T>(&mut self, mut pick: impl FnMut(Event) -> Option<T>) -> T {
        loop {
            if let Some(found) = pick(self.next_event().await) {
                return found;
            }
        }
    }

    /// Waits until the controller watches the world.
    pub async fn formed(&mut self) {
        self.next_matching(|event| matches!(event, Event::Formed).then_some(()))
            .await;
    }

    /// Waits for the next recovery; returns the rounds sent on the way.
    pub async fn recovered(&mut self) -> (Vec<RoundRecord>, Recovery) {
        let mut rounds = Vec::new();
        loop {
            match self.next_event().await {
                Event::RoundSent(record) => rounds.push(record),
                Event::Recovered(recovery) => return (rounds, recovery),
                Event::WouldEscalate(reason) => panic!("would escalate: {reason}"),
                _ => {}
            }
        }
    }

    /// Waits until the fault clears without any round.
    pub async fn cleared(&mut self) {
        self.next_matching(|event| match event {
            Event::Cleared => Some(()),
            Event::RoundSent(record) => panic!("round {} sent", record.request_id),
            Event::WouldEscalate(reason) => panic!("would escalate: {reason}"),
            _ => None,
        })
        .await;
    }

    /// Dry run: waits until the controller would escalate. Returns why, and
    /// the ranks it would have paused on the way, once per pause. A round or
    /// a pause that a dry run sends fails the test.
    pub async fn would_escalate(&mut self) -> (String, Vec<u32>) {
        let mut paused = Vec::new();
        let reason = self
            .next_matching(|event| match event {
                Event::WouldPause(ranks) => {
                    paused.extend(ranks);
                    None
                }
                Event::WouldEscalate(reason) => Some(reason),
                Event::RoundSent(record) => panic!("dry run sent round {}", record.request_id),
                Event::Paused(ranks) => panic!("dry run paused ranks {ranks:?}"),
                _ => None,
            })
            .await;
        (reason, paused)
    }

    /// Waits for the controller to end by itself; returns what `run` did.
    pub async fn result(mut self) -> Result<Outcome> {
        tokio::time::timeout(Duration::from_secs(10), &mut self.task)
            .await
            .expect("the controller did not end")
            .expect("the controller task panicked")
    }

    /// Waits for the controller to end by itself (an escalation).
    pub async fn outcome(self) -> Outcome {
        self.result().await.expect("the controller failed")
    }

    pub async fn stop(mut self) -> Outcome {
        if let Some(stop) = self.stop.take() {
            stop.send(()).unwrap();
        }
        self.outcome().await
    }
}
