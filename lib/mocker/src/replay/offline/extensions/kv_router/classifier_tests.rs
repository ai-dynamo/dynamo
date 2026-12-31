// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Offline replay with a small stand-in classifier that holds, admits, refuses and ticks.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

use async_trait::async_trait;
use dynamo_admission::host::RequestProgress;
use dynamo_admission::{
    ClassifyEvent, ClassifyRequest, DispatchRecheck, ForwardPass, RequestClassifier,
    RequestClassifierContext, RequestClassifierError, RequestInputs,
};
use dynamo_kv_router::plugins::request_classifier::{
    RequestClassifierFactory, RequestClassifierProvider,
};
use dynamo_kv_router::plugins::worker_selection::{
    WorkerInputView, WorkerInputs, WorkerPicker, WorkerScorer, WorkerSelectionPolicy,
    WorkerSelectionPolicyError, WorkerSelectionPolicyFactory, WorkerSelectionPolicyParameters,
    WorkerSelectionRequest,
};
use dynamo_worker_selection::WorkerCandidates;
use tokio::sync::broadcast;

use super::*;
use crate::common::protocols::{DirectRequest, NativeHostOffloadConfig};
use aisim_core::replay::{DECODE_POOL_WORKER_BASE, ReplayRequestContext};

const DECODE_0: u64 = DECODE_POOL_WORKER_BASE as u64;

/// What the stand-in does, and what it saw.
#[derive(Default)]
struct Script {
    /// Requests that `classify` refuses, once each.
    refuse: HashSet<u128>,
    refuse_all: bool,
    /// Requests that the gate holds.
    hold: HashSet<u128>,
    /// The deadline of a hold, in ms after the head entered the queue.
    hold_for_ms: Option<u64>,
    /// How many requests may be between their dispatch and their end. More are held.
    seats: Option<usize>,
    /// Each request's explicit expiry, in ms after it reached the router.
    expiry_in_ms: Option<u64>,
    /// The worker that `Go` names.
    target: Option<u64>,
    keys_lanes: bool,
    /// Whether it declares the prompt and output tokens too, as Duru does.
    reads_tokens: bool,
    tick_interval_ms: Option<u64>,
    wakeup_ms: Option<u64>,

    /// One line per call: replay ms, what, request.
    log: Vec<String>,
    /// Each decode pick: the request, and the workers it could go to.
    decode_picks: Vec<(u128, Vec<u64>)>,
    /// What `classify` read of each request.
    seen: Vec<Classified>,
    progress: Vec<RequestProgress>,
    open: HashSet<String>,
    most_open: usize,
    recheck: Option<DispatchRecheck>,
    context: Option<RequestClassifierContext>,
    epoch: Option<Instant>,
    passes: Option<broadcast::Receiver<Arc<ForwardPass>>>,
}

#[derive(Debug, Clone, PartialEq)]
struct Classified {
    session: Option<String>,
    is_final: Option<bool>,
    /// The turn id and the hints.
    headers: BTreeMap<String, Vec<String>>,
    metadata: BTreeMap<String, String>,
    output_tokens: Option<u32>,
}

type SharedScript = Arc<Mutex<Script>>;

impl Script {
    fn ms(&self, at: Instant) -> u64 {
        at.duration_since(self.epoch.unwrap()).as_millis() as u64
    }

    fn at_ms(&self, ms: u64) -> Instant {
        self.epoch.unwrap() + Duration::from_millis(ms)
    }

    fn now(&self) -> Instant {
        self.context.as_ref().unwrap().now()
    }

    fn write(&mut self, what: &str) {
        let line = format!("{} {what}", self.ms(self.now()));
        self.log.push(line);
    }
}

fn number(request_id: &str) -> u128 {
    Uuid::parse_str(request_id).unwrap().as_u128()
}

struct StandIn(SharedScript);

#[async_trait]
impl RequestClassifier for StandIn {
    fn required_request_inputs(&self) -> RequestInputs {
        if self.0.lock().reads_tokens {
            return RequestInputs::METADATA
                | RequestInputs::PROMPT_TOKENS
                | RequestInputs::OUTPUT_TOKENS;
        }
        RequestInputs::METADATA
    }

    fn classify(
        &mut self,
        mut request: ClassifyRequest,
        _workers: WorkerCandidates<'_>,
    ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
        let mut script = self.0.lock();
        assert_eq!(request.ingress_at(), script.now(), "one clock");
        let request_id = request.info().request_id().unwrap().to_owned();
        let session = request.info().session_context();
        let session_id = session.map(|session| session.session_id().to_owned());
        let classified = Classified {
            session: session_id.clone(),
            is_final: session.and_then(SessionContext::session_final),
            headers: session.map_or_else(BTreeMap::new, |s| s.agent_headers().clone()),
            metadata: request.progress().metadata().clone(),
            output_tokens: request.info().expected_output_tokens(),
        };
        script.seen.push(classified);
        script.progress.push(request.progress().clone());
        let number = number(&request_id);
        script.write(&format!("classify {number}"));
        if script.refuse_all || script.refuse.remove(&number) {
            return Err("full".into());
        }
        if script.keys_lanes {
            request.set_lane_key(session_id.as_deref().unwrap_or(&request_id));
        }
        if let Some(ms) = script.expiry_in_ms {
            request.set_expiry_at(request.ingress_at() + Duration::from_millis(ms));
        }
        Ok(request)
    }

    async fn on_event(&mut self, event: ClassifyEvent) {
        let mut script = self.0.lock();
        assert_eq!(event.at(), script.now(), "one clock");
        let (what, request_id, ended) = match &event {
            ClassifyEvent::Sent {
                request_id, worker, ..
            } => (format!("sent to {}", worker.worker_id), request_id, false),
            ClassifyEvent::PrefillDone {
                request_id,
                engine_cached_tokens,
                ..
            } => (
                format!("prefilled {engine_cached_tokens:?}"),
                request_id,
                false,
            ),
            ClassifyEvent::DecodeSent {
                request_id,
                worker_id,
                ..
            } => (format!("decode on {worker_id}"), request_id, false),
            ClassifyEvent::Responding { request_id, .. } => {
                ("responding".to_owned(), request_id, false)
            }
            ClassifyEvent::Completed {
                request_id,
                context_tokens,
                ..
            } => (
                format!("completed {}", context_tokens.unwrap()),
                request_id,
                true,
            ),
            ClassifyEvent::Aborted {
                request_id, reason, ..
            } => (format!("aborted {reason:?}"), request_id, true),
            other => panic!("an event the replay does not report: {other:?}"),
        };
        script.write(&format!("{what} {}", number(request_id)));
        if ended && script.open.remove(request_id) {
            script.recheck.as_ref().unwrap().notify();
        }
    }

    fn tick_interval(&self) -> Option<Duration> {
        self.0.lock().tick_interval_ms.map(Duration::from_millis)
    }

    fn tick(&mut self) {
        self.0.lock().write("tick");
    }

    fn next_wakeup(&self) -> Option<Instant> {
        let script = self.0.lock();
        script.wakeup_ms.map(|ms| script.at_ms(ms))
    }

    fn dispatch_gate(&self) -> Option<Arc<dyn DispatchGate>> {
        Some(Arc::new(StandInGate(Arc::clone(&self.0))))
    }
}

struct StandInGate(SharedScript);

impl DispatchGate for StandInGate {
    fn check(&self, head: &DispatchHead<'_>) -> DispatchDecision {
        let mut script = self.0.lock();
        let number = number(head.info().request_id().unwrap());
        let is_full = script.seats.is_some_and(|seats| script.open.len() >= seats);
        if is_full || script.hold.contains(&number) {
            script.write(&format!("hold {number}"));
            let until = script
                .hold_for_ms
                .map(|ms| head.queued_at() + Duration::from_millis(ms));
            return DispatchDecision::Hold { until };
        }
        DispatchDecision::go(script.target.map(WorkerWithDpRank::from_worker_id))
    }

    fn dispatched(&self, head: &DispatchHead<'_>, _target: Option<WorkerWithDpRank>) {
        let mut script = self.0.lock();
        let request_id = head.info().request_id().unwrap();
        script.write(&format!("go {}", number(request_id)));
        script.open.insert(request_id.to_owned());
        script.most_open = script.most_open.max(script.open.len());
    }

    fn attach(&self, recheck: DispatchRecheck) {
        self.0.lock().recheck = Some(recheck);
    }
}

struct NoCost;

impl WorkerScorer for NoCost {
    fn required_worker_inputs(&self) -> WorkerInputs {
        WorkerInputs::NONE
    }

    fn score(
        &self,
        _request: &WorkerSelectionRequest<'_>,
        _candidates: WorkerCandidates<'_>,
        costs: &mut [f64],
    ) -> Result<(), WorkerSelectionPolicyError> {
        costs.fill(0.0);
        Ok(())
    }
}

/// Picks the first decode worker by id and records what it could pick.
struct FirstWorker(SharedScript);

impl WorkerPicker for FirstWorker {
    fn required_worker_inputs(&self) -> WorkerInputs {
        WorkerInputs::NONE
    }

    fn pick(
        &self,
        request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        let rows = input.candidates().iter().map(|row| row.worker().worker_id);
        let rows: Vec<u64> = rows.collect();
        let first = (0..rows.len()).min_by_key(|&row| rows[row]).unwrap();
        let mut ids = rows;
        ids.sort_unstable();
        let request = number(request.info().request_id().unwrap());
        self.0.lock().decode_picks.push((request, ids));
        Ok(first)
    }
}

/// The stand-in as plugin type `stand-in`, and a policy file that names it.
struct Host {
    script: SharedScript,
    registry: RouterPluginRegistry,
    config: KvRouterConfig,
    _policy: tempfile::NamedTempFile,
}

impl Host {
    fn new(script: Script) -> Self {
        Self::with_policy(
            script,
            "request_classifier: {type: stand-in}\nworker_selection: {decode: stand-in}\n",
        )
    }

    fn with_policy(script: Script, policy_yaml: &str) -> Self {
        let script = Arc::new(Mutex::new(script));
        let mut registry = dynamo_router_policies::default_registry();
        dynamo_router_policies::register(&mut registry).unwrap();
        let shared = Arc::clone(&script);
        let provider: RequestClassifierProvider = Arc::new(move |_parameters| {
            let shared = Arc::clone(&shared);
            let factory: RequestClassifierFactory = Arc::new(move |context| {
                let mut script = shared.lock();
                script.epoch = Some(context.now());
                script.passes = Some(context.forward_passes());
                script.context = Some(context);
                Box::new(StandIn(Arc::clone(&shared)))
            });
            Ok(factory)
        });
        registry
            .register_request_classifier("stand-in", provider)
            .unwrap();
        let shared = Arc::clone(&script);
        let provider = move |_parameters: &WorkerSelectionPolicyParameters| {
            let shared = Arc::clone(&shared);
            let factory: WorkerSelectionPolicyFactory = Arc::new(move |context| {
                WorkerSelectionPolicy::new(
                    context.worker_type().as_str(),
                    vec![Box::new(NoCost) as Box<dyn WorkerScorer>],
                    Box::new(FirstWorker(Arc::clone(&shared))),
                )
            });
            Ok(factory)
        };
        registry
            .register_worker_selection("stand-in", Arc::new(provider))
            .unwrap();
        let policy = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(policy.path(), policy_yaml).unwrap();
        let config = KvRouterConfig {
            router_policy_config: Some(policy.path().display().to_string()),
            ..Default::default()
        };
        Self {
            script,
            registry,
            config,
            _policy: policy,
        }
    }

    fn placement(&self, workers: usize, worker_type: WorkerType) -> KvRouterPlacement {
        let topology: Vec<WorkerTopology> = (0..workers)
            .map(|worker_id| WorkerTopology {
                worker_id,
                scheduler_ids: vec![worker_id],
                router_hint: false,
            })
            .collect();
        let args = MockerConfig::from_value(serde_json::json!({
            "engine": {"block_size": 64, "max_num_batched_tokens": 256}
        }))
        .unwrap();
        KvRouterPlacement::new_with_selector_seed(
            &args,
            Some(self.config.clone()),
            None,
            &topology,
            Some(7),
            worker_type,
            Some(&self.registry),
        )
        .unwrap()
    }

    fn disaggregated(&self) -> (KvRouterPlacement, KvRouterPlacement) {
        let prefill = self.placement(1, WorkerType::Prefill);
        let mut decode = self.placement(1, WorkerType::Decode);
        prefill.share_classifier_with(&mut decode).unwrap();
        (prefill, decode)
    }

    fn log(&self) -> Vec<String> {
        self.script.lock().log.clone()
    }

    fn release(&self) {
        let mut script = self.script.lock();
        script.hold.clear();
        script.recheck.as_ref().unwrap().notify();
    }
}

/// Request `number` of session `session`: 128 prompt tokens and a reply of 32.
fn request(number: u128, session: &str) -> DirectRequest {
    DirectRequest {
        tokens: (0..128).map(|token| token + number as u32 * 1000).collect(),
        max_output_tokens: 32,
        uuid: Some(Uuid::from_u128(number)),
        replay_context: Some(ReplayRequestContext {
            session_id: Some(session.to_owned()),
            ..Default::default()
        }),
        ..Default::default()
    }
}

/// Places `request` at `now_ms`. Returns its worker, or `None` while it waits.
fn place(router: &mut KvRouterPlacement, request: &DirectRequest, now_ms: f64) -> Option<usize> {
    let session = request
        .replay_context
        .as_ref()
        .and_then(|context| context.session_id.clone());
    let metadata = KvReplayMetadata::default();
    match PlacementPolicy::place(router, request, metadata, session, now_ms)
        .unwrap()
        .decision
    {
        PlacementDecision::Immediate(placement) => Some(placement.scheduler_id),
        PlacementDecision::Queued => None,
    }
}

type Router =
    dyn PlacementPolicy<DirectRequest, Metadata = KvReplayMetadata, Observation = RouterEventBatch>;

/// What the replay releases when it visits `now_ms`.
fn visit(router: &mut Router, now_ms: f64) -> Vec<u128> {
    let released = router.advance_clock(now_ms).unwrap();
    released.iter().map(|p| p.request_id.as_u128()).collect()
}

fn send(router: &mut Router, number: u128, now_ms: f64) {
    router
        .dispatch_committed(Uuid::from_u128(number), now_ms)
        .unwrap();
}

fn end(router: &mut Router, number: u128, now_ms: f64) -> Vec<u128> {
    let released = router
        .request_terminal(Uuid::from_u128(number), now_ms)
        .unwrap();
    released.iter().map(|p| p.request_id.as_u128()).collect()
}

/// Clients that send a refused request again until `horizon_s`, as a users schedule's do.
fn retrying_clients(horizon_s: f64) -> ReplayClients {
    let schedule = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(
        schedule.path(),
        serde_json::json!({"horizon_s": horizon_s}).to_string(),
    )
    .unwrap();
    ReplayClients::new(Some(schedule.path()), None).unwrap()
}

#[test]
fn an_aggregated_request_reports_its_whole_life() {
    let host = Host::new(Script::default());
    let mut router = host.placement(2, WorkerType::Aggregated);
    let worker = place(&mut router, &request(1, "a"), 5.0).unwrap();
    send(&mut router, 1, 6.0);
    let router: &mut Router = &mut router;
    router.prefill_completed(Uuid::from_u128(1), 50.0).unwrap();
    end(router, 1, 400.0);
    assert_eq!(
        host.log(),
        [
            "5 classify 1".to_owned(),
            "5 go 1".to_owned(),
            format!("6 sent to {worker} 1"),
            "50 responding 1".to_owned(),
            "400 completed 160 1".to_owned(),
        ]
    );
}

#[test]
fn a_disaggregated_request_reports_both_pools_on_one_clock() {
    let host = Host::new(Script::default());
    let (mut prefill, mut decode) = host.disaggregated();
    let first = request(1, "a");
    place(&mut prefill, &first, 0.0).unwrap();
    send(&mut prefill, 1, 0.0);
    let router: &mut Router = &mut prefill;
    router
        .prefill_started(Uuid::from_u128(1), 64, 10.0)
        .unwrap();
    // The end of the prefill route is the KV hand-off.
    end(&mut prefill, 1, 100.0);
    place(&mut decode, &first, 100.0).unwrap();
    send(&mut decode, 1, 210.0);
    let router: &mut Router = &mut decode;
    router
        .decode_first_token(Uuid::from_u128(1), 230.0)
        .unwrap();
    end(router, 1, 900.0);
    assert_eq!(
        host.log(),
        [
            "0 classify 1".to_owned(),
            "0 go 1".to_owned(),
            "0 sent to 0 1".to_owned(),
            "100 prefilled Some(64) 1".to_owned(),
            format!("210 decode on {DECODE_0} 1"),
            "230 responding 1".to_owned(),
            "900 completed 160 1".to_owned(),
        ]
    );
}

#[test]
fn a_classifier_that_reads_tokens_sees_the_prompt_and_the_reply_as_it_grows() {
    let host = Host::new(Script {
        reads_tokens: true,
        ..Default::default()
    });
    let (mut prefill, mut decode) = host.disaggregated();
    let first = request(1, "a");
    place(&mut prefill, &first, 0.0).unwrap();
    let progress = host.script.lock().progress[0].clone();
    assert_eq!(progress.prompt_tokens(), Some(first.tokens.as_slice()));
    send(&mut prefill, 1, 0.0);
    end(&mut prefill, 1, 100.0);
    place(&mut decode, &first, 100.0).unwrap();
    send(&mut decode, 1, 210.0);
    let router: &mut Router = &mut decode;
    let pass = |running| ForwardPassSnapshot {
        num_decode_requests: running,
        ..Default::default()
    };
    // Another request's pass, before this one has its first token.
    router.pass_metrics(DECODE_POOL_WORKER_BASE, 0, &pass(1), 220.0);
    assert_eq!(progress.output_token_count(), 0);
    router
        .decode_first_token(Uuid::from_u128(1), 230.0)
        .unwrap();
    assert_eq!(progress.output_token_count(), 1);
    router.pass_metrics(DECODE_POOL_WORKER_BASE, 0, &pass(1), 250.0);
    router.pass_metrics(DECODE_POOL_WORKER_BASE, 0, &pass(0), 260.0);
    assert_eq!(progress.output_token_count(), 2);
    end(router, 1, 900.0);
    assert_eq!(progress.output_token_count(), 32, "the whole reply");
}

/// A plugin that classifies requests and picks their decode worker joins the two by these ids.
#[test]
fn the_decode_picker_sees_the_workers_and_requests_the_classifier_sees() {
    let host = Host::new(Script::default());
    let prefill = host.placement(1, WorkerType::Prefill);
    let mut decode = host.placement(3, WorkerType::Decode);
    prefill.share_classifier_with(&mut decode).unwrap();
    let pool = |host: &Host| -> Vec<u64> {
        let context = host.script.lock().context.clone().unwrap();
        let ranks = context.pool(WorkerType::Decode);
        ranks
            .iter()
            .map(|rank| rank.info().worker().worker_id)
            .collect()
    };
    let topology = |worker_id| WorkerTopology {
        worker_id,
        scheduler_ids: vec![worker_id],
        router_hint: false,
    };

    // The simulated worker is still named by its own number.
    assert_eq!(place(&mut decode, &request(1, "a"), 0.0), Some(0));
    let router: &mut Router = &mut decode;
    router.worker_draining(topology(0), 1.0).unwrap();
    router.worker_ready(topology(3), 1.0).unwrap();
    assert_eq!(pool(&host), [DECODE_0 + 1, DECODE_0 + 2, DECODE_0 + 3]);
    assert_eq!(place(&mut decode, &request(2, "b"), 2.0), Some(1));
    end(&mut decode, 1, 3.0);
    let router: &mut Router = &mut decode;
    router.worker_removed(topology(0), 3.0).unwrap();
    assert_eq!(
        host.script.lock().decode_picks,
        [
            (1, vec![DECODE_0, DECODE_0 + 1, DECODE_0 + 2]),
            (2, vec![DECODE_0 + 1, DECODE_0 + 2, DECODE_0 + 3]),
        ]
    );
}

#[test]
fn a_cancel_in_prefill_is_an_abort_and_not_a_hand_off() {
    let host = Host::new(Script::default());
    let (mut prefill, _decode) = host.disaggregated();
    place(&mut prefill, &request(1, "a"), 0.0).unwrap();
    send(&mut prefill, 1, 0.0);
    let router: &mut Router = &mut prefill;
    assert!(!router.cancel_pending(Uuid::from_u128(1)));
    end(router, 1, 50.0);
    assert_eq!(host.log().last().unwrap(), "50 aborted Cancelled 1");
}

#[test]
fn a_hold_blocks_one_lane_until_the_gate_notifies() {
    let host = Host::new(Script {
        hold: HashSet::from([1]),
        keys_lanes: true,
        ..Default::default()
    });
    let mut router = host.placement(2, WorkerType::Aggregated);
    assert_eq!(place(&mut router, &request(1, "a"), 0.0), None);
    assert!(place(&mut router, &request(2, "b"), 10.0).is_some());
    // The gate is not asked again before it says so.
    assert!(visit(&mut router, 500.0).is_empty());
    host.release();
    assert_eq!(visit(&mut router, 600.0), [1]);
    assert_eq!(
        host.log(),
        [
            "0 classify 1",
            "0 hold 1",
            "10 classify 2",
            "10 go 2",
            "600 go 1",
        ]
    );
}

#[test]
fn a_hold_deadline_is_a_wake_up_and_asks_the_gate_again() {
    let host = Host::new(Script {
        hold: HashSet::from([1]),
        hold_for_ms: Some(1000),
        ..Default::default()
    });
    let mut router = host.placement(1, WorkerType::Aggregated);
    let router_policy: &mut Router = &mut router;
    assert_eq!(router_policy.next_wakeup_ms(), None);
    assert_eq!(place(&mut router, &request(1, "a"), 0.0), None);
    let router: &mut Router = &mut router;
    assert_eq!(router.next_wakeup_ms(), Some(1000.0));
    assert!(visit(router, 999.0).is_empty());
    host.script.lock().hold.clear();
    assert_eq!(visit(router, 1000.0), [1]);
    assert_eq!(router.next_wakeup_ms(), None);
}

#[test]
fn a_refused_request_is_sent_again_after_a_backoff_and_classified_again() {
    let host = Host::new(Script {
        refuse: HashSet::from([1]),
        ..Default::default()
    });
    let mut router = host
        .placement(1, WorkerType::Aggregated)
        .with_clients(retrying_clients(60.0));
    assert_eq!(place(&mut router, &request(1, "a"), 1000.0), None);
    let router: &mut Router = &mut router;
    assert_eq!(router.pending_count(), 1, "its client still holds it");
    assert_eq!(router.next_wakeup_ms(), Some(3000.0));
    assert!(visit(router, 2999.0).is_empty());
    assert_eq!(visit(router, 3000.0), [1]);
    assert_eq!(router.pending_count(), 0);
    assert_eq!(
        host.log(),
        [
            "1000 classify 1",
            "1000 aborted Error 1",
            "3000 classify 1",
            "3000 go 1",
        ]
    );
}

#[test]
fn a_client_gives_up_at_the_horizon_and_one_without_a_schedule_at_once() {
    for (clients, given_up_at_ms) in [
        // The waits are 2, 4 and 8 s, and the next retry would be at 14 + 16 s.
        (retrying_clients(30.0), 14_000.0),
        (ReplayClients::default(), 0.0),
    ] {
        let host = Host::new(Script {
            refuse_all: true,
            ..Default::default()
        });
        let mut router = host
            .placement(1, WorkerType::Aggregated)
            .with_clients(clients);
        assert_eq!(place(&mut router, &request(1, "a"), 0.0), None);
        let router: &mut Router = &mut router;
        let mut now_ms = 0.0;
        let given_up = loop {
            let given_up = router.take_abandoned();
            if !given_up.is_empty() {
                break given_up;
            }
            now_ms = router.next_wakeup_ms().expect("a retry is due");
            visit(router, now_ms);
        };
        assert_eq!(given_up, [Uuid::from_u128(1)]);
        assert_eq!(now_ms, given_up_at_ms);
        assert_eq!(router.pending_count(), 0);
    }
}

#[test]
fn a_request_held_past_its_expiry_is_refused() {
    let host = Host::new(Script {
        hold: HashSet::from([1]),
        expiry_in_ms: Some(5000),
        ..Default::default()
    });
    let mut router = host
        .placement(1, WorkerType::Aggregated)
        .with_clients(retrying_clients(60.0));
    assert_eq!(place(&mut router, &request(1, "a"), 0.0), None);
    let router: &mut Router = &mut router;
    assert_eq!(router.next_wakeup_ms(), Some(5000.0));
    assert!(visit(router, 5000.0).is_empty());
    host.script.lock().hold.clear();
    assert_eq!(visit(router, 7000.0), [1]);
    assert_eq!(
        host.log(),
        [
            "0 classify 1",
            "0 hold 1",
            "5000 aborted QueueDeadline 1",
            "7000 classify 1",
            "7000 go 1",
        ]
    );
}

#[test]
fn a_tick_comes_at_the_wake_up_and_once_per_interval_while_requests_are_open() {
    let host = Host::new(Script {
        tick_interval_ms: Some(1000),
        wakeup_ms: Some(300),
        ..Default::default()
    });
    let mut router = host.placement(1, WorkerType::Aggregated);
    place(&mut router, &request(1, "a"), 0.0).unwrap();
    send(&mut router, 1, 0.0);
    let router: &mut Router = &mut router;
    for due_ms in [300.0, 1300.0, 2300.0] {
        assert_eq!(router.next_wakeup_ms(), Some(due_ms));
        visit(router, due_ms);
    }
    end(router, 1, 2500.0);
    assert_eq!(router.next_wakeup_ms(), None, "an idle replay can end");
    let log = host.log();
    let ticks: Vec<_> = log.iter().filter(|line| line.ends_with("tick")).collect();
    assert_eq!(ticks, ["300 tick", "1300 tick", "2300 tick"]);
}

/// Dynamo's default selection keeps to an affinity target while that worker is registered.
#[test]
fn the_request_goes_to_the_gates_target_while_that_worker_is_registered() {
    for (target, expected) in [(0, &[0][..]), (1, &[1]), (9, &[0, 1])] {
        let host = Host::new(Script {
            target: Some(target),
            ..Default::default()
        });
        let mut router = host.placement(2, WorkerType::Aggregated);
        let worker = place(&mut router, &request(1, "a"), 0.0).unwrap();
        assert!(expected.contains(&worker), "target {target}, got {worker}");
    }
}

/// The headers and hints that a live frontend would read reach the classifier as they do there.
#[test]
fn client_headers_reach_the_classifier_as_the_frontend_attaches_them() {
    let host = Host::new(Script::default());
    let mut router = host.placement(1, WorkerType::Aggregated);
    let mut with_headers = request(1, "replay-session");
    let context = with_headers.replay_context.as_mut().unwrap();
    context.metadata = serde_json::json!({"client": {
        "headers": {
            "x-dynamo-session-id": "s",
            "x-dynamo-session-final": "true",
            "x-dynamo-turn-id": "t7",
            "x-dynamo-hint-compacted": "true",
            "x-dynamo-meta-tenant": "acme",
            "x-dynamo-meta-tier": "first",
        },
        "nvext": {"agent_hints": {"osl": 9, "next_request_ms": 1500, "next_new_tokens": 40}},
    }});
    place(&mut router, &with_headers, 0.0).unwrap();
    place(&mut router, &request(2, "plain"), 0.0).unwrap();
    let metadata = [("tenant", "acme"), ("tier", "first")]
        .map(|(key, value)| (key.to_owned(), value.to_owned()));
    let headers = [
        ("x-dynamo-hint-compacted", "true"),
        ("x-dynamo-hint-next-new-tokens", "40"),
        ("x-dynamo-hint-next-request-ms", "1500"),
        ("x-dynamo-turn-id", "t7"),
    ]
    .map(|(name, value)| (name.to_owned(), vec![value.to_owned()]));
    assert_eq!(
        host.script.lock().seen,
        [
            Classified {
                session: Some("s".to_owned()),
                is_final: Some(true),
                headers: BTreeMap::from(headers),
                metadata: BTreeMap::from(metadata),
                output_tokens: Some(9),
            },
            Classified {
                session: Some("plain".to_owned()),
                is_final: None,
                headers: BTreeMap::new(),
                metadata: BTreeMap::new(),
                output_tokens: Some(32),
            },
        ]
    );
}

#[test]
fn conversation_affinity_and_a_classifier_do_not_mix() {
    let host = Host::new(Script::default());
    let affinity = crate::replay::ConversationAffinityConfig {
        mode: crate::replay::ConversationAffinityMode::Session,
        ttl_seconds: 60.0,
    };
    let error = host
        .placement(1, WorkerType::Aggregated)
        .with_conversation_affinity(Some(affinity))
        .err()
        .unwrap();
    assert!(error.to_string().contains("not both"), "{error}");
}

/// Four users of the same two-request session, played twice each, on a 60 s schedule.
fn users_schedule(dir: &Path) -> PathBuf {
    std::fs::write(
        dir.join("templates.jsonl"),
        concat!(
            r#"{"schema":"aisim.users.templates","block_size":4,"templates":1}"#,
            "\n",
            r#"{"i":0,"blocks":3,"nodes":[["t0r0","main",12,4,0.0,[],-1,0,[0,1,2]]]}"#,
            "\n",
        ),
    )
    .unwrap();
    let user = |tenant: &str| {
        serde_json::json!({
            "cls": "default", "tenant": tenant, "tier": "first",
            "entries": [{"tmpl": 0}, {"tmpl": 0}],
        })
    };
    let plan = ["a", "b", "c", "d"].map(user);
    let schedule = dir.join("schedule.json");
    std::fs::write(
        &schedule,
        serde_json::json!({
            "schema": "aisim.users.schedule",
            "horizon_s": 60.0,
            "client_headers": true,
            "templates": "templates.jsonl",
            "plan": plan,
        })
        .to_string(),
    )
    .unwrap();
    schedule
}

fn engine(worker_type: WorkerType) -> MockerConfig {
    MockerConfig::from_value(serde_json::json!({
        "engine": {
            "worker_type": worker_type,
            "block_size": 4,
            "num_gpu_blocks": 128,
            "max_num_batched_tokens": 64,
            "kv_cache_bytes_per_token": 2048,
            "native_host_offload": NativeHostOffloadConfig::new(64).cluster_shared("kv"),
        }
    }))
    .unwrap()
}

/// Plays the users schedule through the public offline entry point on `target`.
fn replay_users(
    script: Script,
    is_disaggregated: bool,
) -> (crate::replay::TraceSimulationReport, Host, Vec<String>) {
    replay_users_on(Host::new(script), is_disaggregated)
}

fn replay_users_on(
    mut host: Host,
    is_disaggregated: bool,
) -> (crate::replay::TraceSimulationReport, Host, Vec<String>) {
    let dir = tempfile::tempdir().unwrap();
    host.config.shared_cache_type = SharedCacheType::VllmMooncake;
    let refusal_log = dir.path().join("refusals.jsonl");
    let scope = crate::replay::ReplayScope {
        router_plugins: Some(host.registry.clone()),
        determinism: aisim_core::replay::ReplayDeterminism::CanonicalV1,
        users: Some(users_schedule(dir.path())),
        refusal_log: Some(refusal_log.clone()),
        overlap_refresh_after: Some(Duration::from_secs(10)),
        handoff_latency_ms: 110.0,
        ..Default::default()
    };
    // The schedule replaces this traffic.
    let traffic: aisim_core::replay::TrafficSpec = serde_json::from_value(serde_json::json!({
        "source_type": "synthetic", "load_type": "concurrency", "concurrency": 4,
        "isl": 12, "osl": 4, "request_count": 1,
    }))
    .unwrap();
    let target = if is_disaggregated {
        crate::replay::OfflineReplayTarget::Disaggregated(Box::new(
            crate::replay::OfflineDisaggReplayConfig {
                prefill_args: engine(WorkerType::Prefill),
                decode_args: engine(WorkerType::Decode),
                num_prefill_workers: 2,
                num_decode_workers: 2,
            },
        ))
    } else {
        crate::replay::OfflineReplayTarget::Aggregated {
            args: Box::new(engine(WorkerType::Aggregated)),
            num_workers: 2,
        }
    };
    let config = host.config.clone();
    let (report, _) = crate::replay::with_replay_scope(scope, || {
        crate::replay::simulate_offline_traffic(
            target,
            Some(config),
            None,
            traffic,
            crate::replay::ReplayRouterMode::KvRouter,
            true,
            None,
            crate::replay::SlaThresholds::default(),
            crate::replay::ReplayRuntimeObservers::default(),
        )
    })
    .unwrap()
    .unwrap();
    let refusals = std::fs::read_to_string(refusal_log)
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect();
    (report, host, refusals)
}

/// The kinds of call that the log has for each request, in order.
fn lives(log: &[String]) -> BTreeMap<String, Vec<String>> {
    let mut lives = BTreeMap::<String, Vec<String>>::new();
    for line in log {
        let words: Vec<&str> = line.split(' ').collect();
        if words[1] != "tick" {
            lives
                .entry(words[words.len() - 1].to_owned())
                .or_default()
                .push(words[1].to_owned());
        }
    }
    lives
}

#[test]
fn a_users_replay_runs_a_policy_file_with_a_classifier_end_to_end() {
    for is_disaggregated in [false, true] {
        let run = || {
            replay_users(
                Script {
                    seats: Some(2),
                    keys_lanes: true,
                    tick_interval_ms: Some(20),
                    ..Default::default()
                },
                is_disaggregated,
            )
        };
        let (report, host, refusals) = run();
        assert_eq!(report.request_counts.completed_requests, 8);
        assert_eq!(refusals.len(), 8, "one offer each: {refusals:?}");

        let log = host.log();
        let life: &[&str] = if is_disaggregated {
            &[
                "classify",
                "go",
                "sent",
                "prefilled",
                "decode",
                "responding",
                "completed",
            ]
        } else {
            &["classify", "go", "sent", "responding", "completed"]
        };
        let lives = lives(&log);
        assert_eq!(lives.len(), 8);
        for (number, calls) in &lives {
            let calls: Vec<_> = calls.iter().filter(|call| *call != "hold").collect();
            assert_eq!(calls, life, "request {number}");
        }
        assert!(log.iter().any(|line| line.contains(" hold ")));
        assert!(log.iter().any(|line| line.ends_with(" tick")));

        let mut script = host.script.lock();
        assert_eq!(script.most_open, 2, "the gate's limit binds");
        let tenants: HashSet<_> = script
            .seen
            .iter()
            .map(|seen| seen.metadata["tenant"].clone())
            .collect();
        assert_eq!(tenants.len(), 4);
        let mut passes = script.passes.take().unwrap();
        let mut reporting = HashSet::new();
        while let Ok(pass) = passes.try_recv() {
            reporting.insert(pass.worker.worker_id >= DECODE_0);
        }
        let context = script.context.clone().unwrap();
        drop(script);
        if is_disaggregated {
            assert_eq!(reporting, HashSet::from([false, true]));
            for (role, first) in [(WorkerType::Prefill, 0), (WorkerType::Decode, DECODE_0)] {
                let pool = context.pool(role);
                let ids: Vec<_> = pool
                    .iter()
                    .map(|row| row.info().worker().worker_id)
                    .collect();
                assert_eq!(ids, [first, first + 1]);
                assert!(pool.iter().all(|row| row.used_kv_blocks().is_some()));
            }
        } else {
            assert_eq!(reporting, HashSet::from([false]));
        }

        let (_, again, _) = run();
        assert_eq!(log, again.log(), "the same input gives the same run");
    }
}

#[test]
fn a_users_replay_runs_the_session_policies_that_ship_with_the_router() {
    for name in ["thunderagent", "duru"] {
        for is_disaggregated in [false, true] {
            let role = if is_disaggregated {
                "prefill"
            } else {
                "aggregated"
            };
            let policy = format!(
                "request_classifier: {{type: {name}}}\nworker_selection: {{{role}: {name}}}\n"
            );
            let run = || {
                let host = Host::with_policy(Script::default(), &policy);
                let (report, _, refusals) = replay_users_on(host, is_disaggregated);
                (report.request_counts.completed_requests, refusals)
            };
            let first = run();
            assert_eq!(first.0, 8, "{name}");
            assert_eq!(first, run(), "{name}: the same input gives the same run");
        }
    }
}

/// The only trace of a request that has no answer when the replay ends.
#[test]
fn a_users_replay_without_a_classifier_logs_its_offers_too() {
    for is_disaggregated in [false, true] {
        let host = Host::with_policy(Script::default(), "worker_selection: {decode: stand-in}\n");
        let (report, _, refusals) = replay_users_on(host, is_disaggregated);
        assert_eq!(report.request_counts.completed_requests, 8);
        assert_eq!(refusals.len(), 8, "one offer each: {refusals:?}");
        assert!(
            refusals
                .iter()
                .all(|line| line.contains(r#""kind":"offer""#))
        );
    }
}

#[test]
fn a_users_replay_ends_when_the_classifier_refuses_everyone() {
    let (report, _host, refusals) = replay_users(
        Script {
            refuse_all: true,
            tick_interval_ms: Some(1000),
            ..Default::default()
        },
        true,
    );
    assert_eq!(report.request_counts.completed_requests, 0);
    let count = |kind: &str| {
        let kind = format!("\"kind\":\"{kind}\"");
        refusals.iter().filter(|line| line.contains(&kind)).count()
    };
    assert_eq!(count("refused"), count("offer") + count("retry"));
    assert!(count("retry") > 0);
}

/// Two workers of `engine`, whose classifier reads nothing here.
fn pool_router(shared_cache_type: SharedCacheType, args: &MockerConfig) -> OfflineReplayRouter {
    let config = KvRouterConfig {
        shared_cache_type,
        ..Default::default()
    };
    OfflineReplayRouter::new(args, Some(config), None, 2).unwrap()
}

#[test]
fn a_cluster_shared_host_tier_is_a_shared_cache_when_the_config_names_the_pool() {
    let ranks = [0, 1].map(WorkerWithDpRank::from_worker_id);
    let lookup = |shared_cache_type, args: &MockerConfig| {
        let router = pool_router(shared_cache_type, args);
        let mut tiered = TieredMatchDetails::default();
        let device = &mut tiered.device.overlap_scores.scores;
        device.insert(ranks[0], 5);
        device.insert(ranks[1], 1);
        // The pool holds blocks 1..4: beyond the device prefix of rank 1 and inside rank 0's.
        let host = tiered
            .lower_tier
            .entry(StorageTier::HostPinned)
            .or_default();
        host.hits.insert(ranks[1], 3);
        let pool = router.take_pool_hits(&mut tiered);
        let has_host_tier = tiered.lower_tier.contains_key(&StorageTier::HostPinned);
        let runs = |hits: SharedCacheHits| {
            let runs = hits.ranges().iter();
            runs.map(|run| (run.start, run.end)).collect::<Vec<_>>()
        };
        (pool.map(runs), has_host_tier)
    };
    let shared = engine(WorkerType::Prefill);
    let mut own = shared.clone();
    own.engine.native_host_offload = Some(NativeHostOffloadConfig::new(64));
    use SharedCacheType::{None as NoPool, VllmMooncake};
    assert_eq!(lookup(VllmMooncake, &shared), (Some(vec![(0, 4)]), false));
    assert_eq!(lookup(NoPool, &shared), (None, true));
    assert_eq!(lookup(VllmMooncake, &own), (None, true));
}

#[test]
fn a_request_that_waited_long_reads_its_cached_prefix_again() {
    let keeps_old_prefix = |refresh_after_s: Option<u64>, waited_s| {
        let mut router = pool_router(SharedCacheType::None, &engine(WorkerType::Aggregated));
        router.overlap_refresh_after = refresh_after_s.map(Duration::from_secs);
        let request = request(1, "a");
        let mut pending = router
            .build_pending_request(&request, request.max_output_tokens, None, None)
            .unwrap();
        // It arrived when worker 0 held two of its blocks. The index holds none now.
        let device = &mut pending.overlap.tier_overlap_blocks.device;
        device.insert(WorkerWithDpRank::from_worker_id(0), 2);
        let now = pending.queued_at + Duration::from_secs(waited_s);
        router.refresh_overlap(&mut pending, now);
        !pending.overlap.tier_overlap_blocks.device.is_empty()
    };
    assert!(keeps_old_prefix(None, 60));
    assert!(keeps_old_prefix(Some(10), 9));
    assert!(!keeps_old_prefix(Some(10), 10));
}
