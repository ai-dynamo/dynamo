// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Topology B against in-process workers: an adapter and a target prefill worker, each behind a
//! round-robin routing host of one worker, and the target's decoders behind `next`.

use std::{
    collections::HashMap,
    sync::{
        Mutex,
        atomic::{AtomicU32, AtomicUsize, Ordering},
    },
};

use dynamo_kv_router::plugins::{
    request_classifier::{
        ClassifyEvent, ClassifyRequest, RequestClassifier, RequestClassifierError,
    },
    worker_selection::WorkerCandidates,
};
use dynamo_model_card::{
    local_model::runtime_config::ModelRuntimeConfig,
    spec_decode::{DRAFT_PREFILL_SERVER_KEY, SpecDecodeOrder},
};
use dynamo_runtime::{
    component::Instance,
    error::ErrorType,
    pipeline::{
        AddressedRequest, AsyncEngine, Error, ManyIn, Operator, RouterMode, SingleIn,
        StreamingDispatch, async_trait,
        network::{StreamPrologueError, egress::addressed_router::pre_stream_failure_error},
    },
    protocols::EndpointId,
};
use dynamo_state_sync::load::RouterLoadSource;
use serde_json::json;
use tokio::sync::{Notify, mpsc, watch};

use super::super::test_workers::*;
use super::super::{SamplingDefaults, SpecDecodeSettings, TargetDecoders};
use super::*;
use crate::{
    prefill_router::{PrefillBinding, PrefillLifecycleState},
    worker_set_target::WorkerSetTargetId,
};

/// The draft decoder the adapter is paired with, and another.
const PAIRED: &str = "draft-decoder-a";
const ELSEWHERE: &str = "draft-decoder-b";
/// The target's decoders: one paired with `PAIRED`, one with `ELSEWHERE`.
const DECODER: u64 = 11;
const OTHER_DECODER: u64 = 12;
/// Another decoder paired with `PAIRED`.
const SECOND_DECODER: u64 = 13;
/// The target's decode endpoint, whose decoders' KV-transfer domains the provider holds.
const DECODE_ENDPOINT: &str = "test.decoders.generate";
/// How long the adapter waits before its first frame when a test needs the target's prefill
/// to have ended first.
const AFTER_PREFILL: Duration = Duration::from_millis(200);
/// How long a slow target prefill takes: long enough for a session to fail while it runs.
const SLOW_PREFILL: Duration = Duration::from_millis(300);
/// The target's context length, from its decoders' card.
const CONTEXT_LENGTH: u32 = 64;

fn descriptor(draft_decoder: &str) -> SessionDescriptor {
    SessionDescriptor {
        descriptor: json!({"attach": "session-1"}),
        draft_decoder: Some(draft_decoder.to_string()),
    }
}

/// An adapter's "ready" frame for a session on `draft_decoder`.
fn ready(draft_decoder: &str) -> Annotated<LLMEngineOutput> {
    let mut params = json!({});
    params[format::BLOCK_KEY] = descriptor(draft_decoder).block();
    frame(params)
}

fn overloaded() -> DynamoError {
    DynamoError::builder()
        .class(ErrorClass::WorkerOverloaded)
        .message("draft decoder full")
        .build()
}

/// The adapter's first frame.
#[derive(Clone)]
enum Answer {
    /// "ready" for `PAIRED`, then nothing until stopped.
    Ready,
    /// "ready" for `PAIRED`, then an error item once the test says the session is lost.
    ReadyThenLost,
    /// This frame, then nothing until stopped.
    Frame(Box<Annotated<LLMEngineOutput>>),
    /// Nothing until stopped.
    Never,
    /// The admission gate's refusal, before the adapter's handler runs.
    Refuse,
}

/// An adapter's admission-gate refusal as the request plane delivers it: the worker's overload,
/// decoded from the response prologue with the legacy type `ResourceExhausted`, as the cause of
/// a pre-stream `CannotConnect`.
fn gate_refusal() -> DynamoError {
    let message = "Server overloaded: worker at capacity";
    let refusal = DynamoError::builder()
        .class(ErrorClass::WorkerOverloaded)
        .message(message)
        .build();
    let delivered: DynamoError =
        serde_json::from_value(serde_json::to_value(refusal).unwrap()).unwrap();
    pre_stream_failure_error(StreamPrologueError::new(message, delivered))
}

impl Answer {
    fn frame(frame: Annotated<LLMEngineOutput>) -> Self {
        Self::Frame(Box::new(frame))
    }
}

/// A session the adapter holds until its stream ends.
struct Held(Arc<AtomicUsize>);

impl Drop for Held {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

struct AdapterWorker {
    legs: Legs,
    answer: Answer,
    /// The wait before the first frame.
    delay: Duration,
    lose: Arc<Notify>,
    /// The sessions whose streams have not ended.
    open: Arc<AtomicUsize>,
}

#[async_trait]
impl StreamingDispatch<PreprocessedRequest, Annotated<LLMEngineOutput>> for AdapterWorker {
    async fn generate(
        &self,
        request: SingleIn<AddressedRequest<PreprocessedRequest>>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
        if matches!(self.answer, Answer::Refuse) {
            tokio::time::sleep(self.delay).await;
            return Err(gate_refusal().into());
        }
        let (addressed, context) = request.into_parts();
        let context = context.context();
        self.legs
            .record("session", context.clone(), addressed.into_parts().0);
        self.open.fetch_add(1, Ordering::SeqCst);
        let held = Held(self.open.clone());
        let (answer, delay, lose, stopped) = (
            self.answer.clone(),
            self.delay,
            self.lose.clone(),
            context.clone(),
        );
        let outputs = async_stream::stream! {
            let _held = held;
            let stopped_first = tokio::select! {
                _ = tokio::time::sleep(delay) => false,
                _ = stopped.stopped() => true,
            };
            if stopped_first {
                return;
            }
            let watch_loss = matches!(answer, Answer::ReadyThenLost);
            match answer {
                Answer::Ready | Answer::ReadyThenLost => yield ready(PAIRED),
                Answer::Frame(frame) => yield *frame,
                Answer::Never | Answer::Refuse => {}
            }
            let lost = watch_loss
                && tokio::select! {
                    _ = lose.notified() => true,
                    _ = stopped.stopped() => false,
                };
            if lost {
                yield Annotated::from_err(disconnected("adapter"));
                return;
            }
            stopped.stopped().await;
            // The session released.
            yield Annotated::from_data(LLMEngineOutput::cancelled());
        };
        Ok(ResponseStream::new(Box::pin(outputs), context))
    }

    async fn generate_bidirectional(
        &self,
        _instance: Instance,
        _address: String,
        _input: ManyIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
        anyhow::bail!("bidirectional dispatch is unused in these tests")
    }
}

/// What a target decoder does after its first token.
#[derive(Clone, Copy)]
enum Then {
    /// Another token and a stop.
    Finish,
    /// An error item.
    Fail,
    /// Nothing until stopped, then an end without a terminal.
    Hold,
}

/// The target's decoders, as `next` reaches them.
struct Decoder {
    legs: Legs,
    then: Then,
    /// The `policy-class` metadata of each decode leg's context.
    policy_classes: Mutex<Vec<Option<String>>>,
    /// Whether a lifecycle was parked in each decode leg's migration state when the leg came:
    /// a decode host's selection would take it.
    parked: Mutex<Vec<bool>>,
}

impl Decoder {
    fn new(legs: &Legs, then: Then) -> Arc<Self> {
        Arc::new(Self {
            legs: legs.clone(),
            then,
            policy_classes: Mutex::default(),
            parked: Mutex::default(),
        })
    }
}

#[async_trait]
impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
    for Decoder
{
    async fn generate(
        &self,
        request: SingleIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
        let policy_class = request.metadata().get("policy-class").cloned();
        self.policy_classes.lock().unwrap().push(policy_class);
        let parked = request.migration_state.as_ref().is_some_and(|state| {
            let parked = state.take_request_lifecycle();
            let found = parked.is_some();
            if let Some(lifecycle) = parked {
                state.store_request_lifecycle(lifecycle);
            }
            found
        });
        self.parked.lock().unwrap().push(parked);
        let (request, context) = request.into_parts();
        let context = context.context();
        self.legs.record("decode", context.clone(), request);
        let (then, stopped) = (self.then, context.clone());
        let outputs = async_stream::stream! {
            yield tokens(vec![5]);
            match then {
                Then::Finish => {
                    yield tokens(vec![7]);
                    yield Annotated::from_data(LLMEngineOutput::stop());
                }
                Then::Fail => yield Annotated::from_err(disconnected("decoder")),
                Then::Hold => stopped.stopped().await,
            }
        };
        Ok(ResponseStream::new(Box::pin(outputs), context))
    }
}

/// The taint of KV-transfer zone `name`.
fn zone(name: &str) -> String {
    format!("dynamo.topology/zone={name}")
}

/// The KV-transfer constraints of a worker in zone `name`.
fn in_zone(name: &str) -> RoutingConstraints {
    RoutingConstraints {
        required_taints: [zone(name)].into(),
        ..Default::default()
    }
}

/// A runtime config with the pairing taint for `draft_decoder`.
fn paired(draft_decoder: &str, limit: Option<u64>) -> ModelRuntimeConfig {
    ModelRuntimeConfig {
        taints: [format::draft_decoder_taint(draft_decoder)].into(),
        max_num_seqs: limit,
        ..Default::default()
    }
}

/// The one worker behind `binding`, once its routing host sees it.
async fn worker_of(binding: &PrefillBinding) -> u64 {
    within(async {
        loop {
            if let Some(worker_id) = binding.router.available_worker_ids().into_iter().next() {
                return worker_id;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
}

/// A Topology B target's workers and settings.
struct Setup {
    answer: Answer,
    delay: Duration,
    prefill: Prefill,
    /// The adapter's `max_num_seqs`.
    limit: Option<u64>,
    /// The target's live decoders and the draft decoders they are paired with.
    decoders: Vec<(u64, &'static str)>,
    /// The KV-transfer zones of those decoders that have one.
    zones: Vec<(u64, &'static str)>,
    /// The decode set's routing mode.
    mode: RouterMode,
    settings: SpecDecodeSettings,
    /// The address one live draft prefill server publishes; none without.
    draft_prefill_server: Option<Value>,
    /// Whether the target's prefill worker and its decoders can stop a prefill at any time.
    cancel_anytime: bool,
    /// The classifier the target's prefill hop runs, with the policy file of its classes; a
    /// round-robin prefill hop without one when `None`.
    classifier: Option<(Box<dyn RequestClassifier>, String)>,
    /// The target's context length, from its decoders' card.
    context_length: Option<u32>,
    /// The sampling values the target model's generation config gives.
    sampling_defaults: SamplingDefaults,
    /// The decoders' card says `release_only: true`.
    takes_release: bool,
    /// The adapter's card says `cache_salt: true`.
    cache_salt: bool,
    /// The release limit the adapter's card gives.
    release_timeout: Option<Duration>,
}

impl Setup {
    fn new(answer: Answer, prefill: Prefill) -> Self {
        Self {
            answer,
            delay: Duration::ZERO,
            prefill,
            limit: Some(4),
            decoders: vec![(DECODER, PAIRED), (OTHER_DECODER, ELSEWHERE)],
            zones: Vec::new(),
            mode: RouterMode::RoundRobin,
            settings: SpecDecodeSettings::default(),
            draft_prefill_server: None,
            cancel_anytime: false,
            classifier: None,
            context_length: Some(CONTEXT_LENGTH),
            sampling_defaults: SamplingDefaults::default(),
            takes_release: true,
            cache_salt: false,
            release_timeout: None,
        }
    }

    /// The first frame comes once the target's prefill has ended.
    fn after_prefill(mut self) -> Self {
        self.delay = AFTER_PREFILL;
        self
    }
}

struct Target {
    router: Arc<PrefillRouter>,
    provider: Arc<ZonedProvider>,
    legs: Legs,
    /// The target's live decoders.
    live: watch::Sender<Vec<u64>>,
    /// The adapter's worker id.
    adapter: u64,
    lose: Arc<Notify>,
    open: Arc<AtomicUsize>,
}

/// A router whose decode set is a Topology B target linked to `DRAFT`, with one adapter.
async fn start(setup: Setup) -> Target {
    let legs = Legs::default();
    let provider = Arc::new(ZonedProvider::default());
    provider.set_cancel_anytime(setup.cancel_anytime);
    let mut router = PrefillRouter::disabled(provider.clone(), setup.mode, None);
    {
        let router = Arc::get_mut(&mut router).unwrap();
        router.model_name = TARGET.to_string();
        router.decode_supports_prefill_cancellation = setup.cancel_anytime;
    }
    let binding = match setup.classifier {
        Some((classifier, policy_file)) => {
            let (binding, runtime) =
                classified_prefill_binding("target", &legs, setup.prefill, classifier, policy_file)
                    .await;
            // An activated binding shares the runtime it installs with its router.
            let shared = (Arc::new(AtomicU32::new(16)), runtime);
            assert!(router.classifier_runtime.set(shared).is_ok());
            binding
        }
        None => prefill_binding("target", &legs, setup.prefill).await,
    };
    router.binding.store(Some(binding));
    router
        .lifecycle
        .store(PrefillLifecycleState::Active as u8, Ordering::Release);

    let lose = Arc::new(Notify::new());
    let open = Arc::new(AtomicUsize::new(0));
    let worker = AdapterWorker {
        legs: legs.clone(),
        answer: setup.answer,
        delay: setup.delay,
        lose: lose.clone(),
        open: open.clone(),
    };
    let (endpoint_id, host) = host(RouterLoadSource::Decode, Arc::new(worker)).await;
    let binding = Arc::new(PrefillBinding {
        target_id: WorkerSetTargetId::Legacy(endpoint_id.clone()),
        endpoint_id,
        router: host,
        prefill_router_mode: RouterMode::RoundRobin,
        encoder_result_requires_prefill: false,
        owns_request_classifier: false,
    });
    let adapter = worker_of(&binding).await;
    let mut sets = vec![Arc::new(DraftBinding {
        stage: DraftStage::Adapter,
        binding,
        configs: watch::channel(HashMap::from([(adapter, paired(PAIRED, setup.limit))])).1,
        drop_token_ids: Vec::new(),
        cache_salt: setup.cache_salt,
        release_timeout: setup.release_timeout,
    })];
    if let Some(address) = setup.draft_prefill_server {
        // Dynamo never sends a draft prefill server a request.
        let binding = prefill_binding("draft", &legs, Prefill::Fail).await;
        let server = worker_of(&binding).await;
        let config = ModelRuntimeConfig {
            runtime_data: HashMap::from([(DRAFT_PREFILL_SERVER_KEY.to_string(), address)]),
            ..Default::default()
        };
        sets.push(Arc::new(DraftBinding {
            stage: DraftStage::Prefill,
            binding,
            configs: watch::channel(HashMap::from([(server, config)])).1,
            drop_token_ids: Vec::new(),
            cache_salt: false,
            release_timeout: None,
        }));
    }

    let decode_endpoint = EndpointId::from(DECODE_ENDPOINT);
    for &(decoder, name) in &setup.zones {
        provider.set_worker_kv_transfer(decode_endpoint.clone(), decoder, in_zone(name));
    }
    let (live, live_rx) = watch::channel(setup.decoders.iter().map(|(id, _)| *id).collect());
    let decoders = TargetDecoders {
        endpoint_id: decode_endpoint,
        live: live_rx,
        configs: watch::channel(
            setup
                .decoders
                .iter()
                .map(|&(id, draft_decoder)| {
                    let mut config = paired(draft_decoder, None);
                    let zones = setup.zones.iter().filter(|(zoned, _)| *zoned == id);
                    config.taints.extend(zones.map(|(_, name)| zone(name)));
                    (id, config)
                })
                .collect(),
        )
        .1,
        context_length: setup.context_length,
        takes_release: setup.takes_release,
        sampling_defaults: setup.sampling_defaults,
    };
    assert!(router.spec_decode.decoders.set(decoders).is_ok());
    assert!(router.spec_decode.settings.set(setup.settings).is_ok());
    router.spec_decode.published.store(Arc::new(DraftBindings {
        link: Some((SpecDecodeOrder::Session, DRAFT.to_string())),
        sets,
    }));
    Target {
        router,
        provider,
        legs,
        live,
        adapter,
        lose,
        open,
    }
}

impl Target {
    /// Put the target's prefill worker in KV-transfer zone `name`.
    fn prefill_in_zone(&self, name: &str) {
        let endpoint_id = self.router.binding.load_full().unwrap().endpoint_id.clone();
        self.provider
            .endpoints
            .set_kv_transfer(endpoint_id, Ok(in_zone(name)));
    }

    /// Wait until the adapter has ended every session's stream, and this frontend counts none
    /// open.
    async fn released(&self) {
        within(async {
            while self.open.load(Ordering::SeqCst) != 0
                || !self.router.spec_decode.sessions.lock().is_empty()
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await;
    }
}

fn block_of(request: &PreprocessedRequest) -> Option<&Value> {
    request
        .extra_args
        .as_ref()
        .and_then(|args| args.get(format::BLOCK_KEY))
}

fn decode_worker_id(request: &PreprocessedRequest) -> Option<u64> {
    request
        .routing
        .as_ref()
        .and_then(|routing| routing.decode_worker_id)
}

fn required_taints(request: &PreprocessedRequest) -> Vec<String> {
    let mut taints: Vec<_> = request
        .routing
        .as_ref()
        .and_then(|routing| routing.routing_constraints.as_ref())
        .map(|constraints| constraints.required_taints.iter().cloned().collect())
        .unwrap_or_default();
    taints.sort();
    taints
}

/// Whether `error` is the stock path's for a target prefill stopped before its result.
fn prefill_cancelled(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        matches!(
            cause.downcast_ref::<crate::prefill_router::PrefillError>(),
            Some(crate::prefill_router::PrefillError::Cancelled)
        )
    })
}

/// The release request that frees the target prefill's staged KV: the release block,
/// `max_tokens` 1, the prefill's result, no pairing, and a stopped context.
fn assert_frees_staged_kv(legs: &Legs) {
    let (context, decode) = legs.get("decode");
    assert!(context.is_stopped());
    assert_eq!(block_of(&decode), Some(&format::release_block()));
    assert_eq!(decode.stop_conditions.max_tokens, Some(1));
    assert!(
        decode.prefill_result.is_some(),
        "the release carries the staged KV"
    );
    let taints = required_taints(&decode);
    assert!(
        taints
            .iter()
            .all(|taint| format::draft_decoder_from_taint(taint).is_none()),
        "{taints:?}"
    );
}

#[test]
fn the_roomiest_paired_adapters_are_chosen() {
    let candidates = |limits: &[(u64, &'static str, Option<u64>)]| {
        limits
            .iter()
            .map(|&(worker_id, draft_decoder, limit)| Candidate {
                worker_id,
                draft_decoder,
                limit,
            })
            .collect::<Vec<_>>()
    };
    let wanted = HashSet::from([PAIRED.to_string()]);
    let none = HashSet::new();
    let open = HashMap::from([(1, 1), (2, 0), (3, 2)]);
    let open = |worker_id: u64| open.get(&worker_id).copied().unwrap_or(0);

    // Most room wins; another draft decoder's adapter never does.
    let some = candidates(&[
        (1, PAIRED, Some(4)),
        (2, PAIRED, Some(4)),
        (4, ELSEWHERE, None),
    ]);
    assert_eq!(
        roomiest(some, &wanted, &none, &[], open),
        Ok(vec![(2, PAIRED)])
    );
    // Equals tie; no limit is the most room.
    let tied = candidates(&[
        (1, PAIRED, Some(5)),
        (2, PAIRED, Some(4)),
        (3, PAIRED, Some(4)),
    ]);
    assert_eq!(
        roomiest(tied, &wanted, &none, &[], open),
        Ok(vec![(1, PAIRED), (2, PAIRED)])
    );
    let unlimited = candidates(&[(1, PAIRED, Some(4)), (5, PAIRED, None)]);
    assert_eq!(
        roomiest(unlimited, &wanted, &none, &[], open),
        Ok(vec![(5, PAIRED)])
    );
    // Paired but without room, or paired with nothing wanted.
    let full = candidates(&[
        (1, PAIRED, Some(1)),
        (3, PAIRED, Some(2)),
        (6, PAIRED, Some(0)),
    ]);
    assert_eq!(
        roomiest(full, &wanted, &none, &[], open),
        Err(NoAdapter::Full)
    );
    let unpaired = candidates(&[(4, ELSEWHERE, None)]);
    assert_eq!(
        roomiest(unpaired, &wanted, &none, &[], open),
        Err(NoAdapter::Unpaired)
    );
    assert_eq!(
        roomiest(Vec::new(), &wanted, &none, &[], open),
        Err(NoAdapter::Unpaired)
    );
    // Paired only with decoders whose domain holds no target prefill worker.
    let elsewhere = HashSet::from([ELSEWHERE.to_string()]);
    let unpaired = candidates(&[(4, ELSEWHERE, None)]);
    assert_eq!(
        roomiest(unpaired, &wanted, &elsewhere, &[], open),
        Err(NoAdapter::OutOfDomain)
    );
    // Room on a wanted adapter wins over that.
    let mixed = candidates(&[(4, ELSEWHERE, None), (2, PAIRED, Some(4))]);
    assert_eq!(
        roomiest(mixed, &wanted, &elsewhere, &[], open),
        Ok(vec![(2, PAIRED)])
    );
}

/// Migration's retry skips the adapters an earlier attempt failed on, however much room they
/// have; an untried adapter without room is still full, and with every paired adapter tried
/// none is left.
#[test]
fn a_retry_skips_the_adapters_an_earlier_attempt_failed_on() {
    let wanted = HashSet::from([PAIRED.to_string()]);
    let none = HashSet::new();
    let open = |worker_id: u64| if worker_id == 1 { 1 } else { 0 };
    let two = || {
        [(1, Some(4)), (2, Some(4))].map(|(worker_id, limit)| Candidate {
            worker_id,
            draft_decoder: PAIRED,
            limit,
        })
    };
    assert_eq!(
        roomiest(two(), &wanted, &none, &[], open),
        Ok(vec![(2, PAIRED)])
    );
    assert_eq!(
        roomiest(two(), &wanted, &none, &[2], open),
        Ok(vec![(1, PAIRED)])
    );
    assert_eq!(
        roomiest(two(), &wanted, &none, &[2, 1], open),
        Err(NoAdapter::Tried)
    );
    let one_full = [(1, Some(1)), (2, Some(4))].map(|(worker_id, limit)| Candidate {
        worker_id,
        draft_decoder: PAIRED,
        limit,
    });
    assert_eq!(
        roomiest(one_full, &wanted, &none, &[2], open),
        Err(NoAdapter::Full)
    );
}

#[test]
fn a_session_slot_counts_until_dropped() {
    let sessions = OpenSessions::default();
    let take = |adapter| SessionSlot::take(&sessions, &mut sessions.lock(), adapter);
    let first = take(1);
    let second = take(1);
    let other = take(2);
    assert_eq!(*sessions.lock(), HashMap::from([(1, 2), (2, 1)]));
    drop(first);
    drop(other);
    assert_eq!(*sessions.lock(), HashMap::from([(1, 1)]));
    drop(second);
    assert!(sessions.lock().is_empty());
}

#[test]
fn a_ready_frame_must_follow_the_format() {
    let adapter = Adapter {
        worker_id: 1,
        draft_decoder: PAIRED.to_string(),
    };
    assert_eq!(
        read_ready(Some(ready(PAIRED)), &adapter).unwrap(),
        descriptor(PAIRED)
    );
    let reason_of = |first| reason(&read_ready(first, &adapter).unwrap_err());
    assert_eq!(reason_of(None), "backend.stream_incomplete");
    assert_eq!(
        reason_of(Some(Annotated::from_err(overloaded()))),
        "capacity.worker_overloaded"
    );
    let mut with_tokens = ready(PAIRED);
    with_tokens.data.as_mut().unwrap().token_ids = vec![5];
    let mut other_version = json!({});
    other_version[format::BLOCK_KEY] = json!({"version": 2, "descriptor": 1});
    let mut no_descriptor = json!({});
    no_descriptor[format::BLOCK_KEY] = json!({"version": 1, "draft_decoder": PAIRED});
    let block = |block: Value| {
        let mut params = json!({});
        params[format::BLOCK_KEY] = block;
        frame(params)
    };
    for (case, first) in [
        ("tokens", with_tokens),
        ("no block", frame(json!({"kv_transfer_params": {}}))),
        ("no params", tokens(Vec::new())),
        ("other version", frame(other_version)),
        ("no descriptor", frame(no_descriptor)),
        ("another draft decoder", ready(ELSEWHERE)),
        // The adapter names its draft decoder; the frontend checks it against the pairing.
        (
            "no draft decoder",
            block(json!({"version": 1, "descriptor": {"attach": "session-1"}})),
        ),
        (
            "the old nested shape",
            block(json!({
                "version": 1,
                "session": {"descriptor": {"attach": "session-1"}, "draft_decoder": PAIRED},
            })),
        ),
        (
            "two roles",
            block(json!({"version": 1, "descriptor": 1, "release_only": true})),
        ),
        ("a release", block(format::release_block())),
    ] {
        assert_eq!(reason_of(Some(first)), "backend.protocol", "{case}");
    }
}

/// The session request reaches the chosen adapter; decode carries the session's block and the
/// pairing taint, pinned to a paired decoder; the session ends with decode.
#[tokio::test]
async fn a_ready_session_carries_decode_to_a_paired_decoder() {
    let target = start(Setup::new(Answer::Ready, Prefill::Succeed)).await;
    let request = SingleIn::new(incoming());
    let client = request.context();
    let decoder = Decoder::new(&target.legs, Then::Finish);
    let output = within(target.router.generate(request, decoder))
        .await
        .unwrap();
    // The client never sees the ready frame.
    assert_eq!(
        within(token_ids(output)).await,
        vec![vec![5], vec![7], vec![]]
    );
    target.released().await;

    let legs = &target.legs;
    assert_eq!(legs.names(), ["decode", "session", "target"]);
    let (session_context, session) = legs.get("session");
    assert!(session_context.is_stopped());
    assert!(
        session_context
            .id()
            .starts_with(&format!("{}-", client.id())),
        "{}",
        session_context.id()
    );
    assert_eq!(session.model, DRAFT);
    assert_eq!(session.token_ids.as_ref(), &vec![1, IMAGE_TOKEN, 2]);
    assert_eq!(session.stop_conditions.max_tokens, Some(16));
    assert!(session.migration_state.is_none());
    assert_eq!(
        session
            .routing
            .as_ref()
            .and_then(|routing| routing.decode_worker_id),
        Some(target.adapter)
    );
    assert_eq!(
        block_of(&session),
        Some(&format::session_request_block(None))
    );

    let (_, prefill) = legs.get("target");
    assert_eq!(prefill.model, TARGET);
    assert_eq!(prefill.stop_conditions.max_tokens, Some(1));

    let (_, decode) = legs.get("decode");
    assert_eq!(block_of(&decode), Some(&descriptor(PAIRED).block()));
    // The shape of the adapter's ready block.
    assert_eq!(
        block_of(&decode),
        Some(
            &json!({"version": 1, "descriptor": {"attach": "session-1"}, "draft_decoder": PAIRED})
        )
    );
    assert_eq!(
        required_taints(&decode),
        [format::draft_decoder_taint(PAIRED)]
    );
    assert_eq!(
        decode
            .routing
            .as_ref()
            .and_then(|routing| routing.decode_worker_id),
        Some(DECODER)
    );
    assert_eq!(decode.stop_conditions.max_tokens, Some(16));
}

/// KV routing honors the pairing taint, so decode is not pinned; nor is it when the request
/// names its decoder, which also decides the adapter.
#[tokio::test]
async fn decode_is_pinned_only_where_routing_ignores_the_taint() {
    let mut setup = Setup::new(Answer::Ready, Prefill::Succeed);
    setup.mode = RouterMode::KV;
    let target = start(setup).await;
    let decoder = Decoder::new(&target.legs, Then::Finish);
    let output = within(target.router.generate(SingleIn::new(incoming()), decoder))
        .await
        .unwrap();
    assert_eq!(
        within(token_ids(output)).await,
        vec![vec![5], vec![7], vec![]]
    );
    let (_, decode) = target.legs.get("decode");
    assert_eq!(
        required_taints(&decode),
        [format::draft_decoder_taint(PAIRED)]
    );
    assert!(
        decode
            .routing
            .as_ref()
            .and_then(|routing| routing.decode_worker_id)
            .is_none()
    );

    // Of two decoders paired with the session's draft decoder, the one the request names.
    let mut setup = Setup::new(Answer::Ready, Prefill::Succeed);
    setup.decoders.push((SECOND_DECODER, PAIRED));
    let target = start(setup).await;
    let mut request = incoming();
    request.routing_mut().decode_worker_id = Some(SECOND_DECODER);
    let decoder = Decoder::new(&target.legs, Then::Finish);
    let output = within(target.router.generate(SingleIn::new(request), decoder))
        .await
        .unwrap();
    assert_eq!(
        within(token_ids(output)).await,
        vec![vec![5], vec![7], vec![]]
    );
    let (_, decode) = target.legs.get("decode");
    assert_eq!(
        decode
            .routing
            .as_ref()
            .and_then(|routing| routing.decode_worker_id),
        Some(SECOND_DECODER)
    );
}

/// A refusal after the target's prefill ended fails with the adapter's reason, sends the
/// release request that frees the staged KV, and stops every leg but the completed prefill.
#[tokio::test]
async fn a_refused_session_fails_and_frees_the_staged_kv() {
    let answer = Answer::frame(Annotated::from_err(overloaded()));
    let target = start(Setup::new(answer, Prefill::Succeed).after_prefill()).await;
    let request = incoming();
    let state = request.migration_state.clone().unwrap();
    let decoder = Decoder::new(&target.legs, Then::Hold);
    let Err(error) = within(target.router.generate(SingleIn::new(request), decoder)).await else {
        panic!("served without a session");
    };
    assert_eq!(reason(&error), "capacity.worker_overloaded");
    assert!(crate::migration::is_migratable(error.as_ref()));
    assert!(!state.take_stop_for_retry());
    assert_eq!(state.excluded_worker_ids(), [target.adapter]);
    assert_eq!(target.legs.names(), ["decode", "session", "target"]);
    assert_frees_staged_kv(&target.legs);
    // The target prefill completed first, and nothing stops it after.
    target.legs.stopped_but(&["target"]).await;
    target.released().await;
}

/// An adapter's gate refusing the session records the adapter for Migration, and not the target
/// prefill worker the refusal stopped, whose request carries no Migration state. The retry
/// skips the adapter; with no untried adapter left it fails before any leg starts, as an
/// overload (529) that Migration does not retry again.
#[tokio::test]
async fn a_retry_skips_an_adapter_an_earlier_attempt_failed_on() {
    // Delivered as is, the refusal would make Migration's exhaustion a 503.
    let raw = MigrationState::default();
    raw.record_failure(1, Some(gate_refusal()));
    assert_eq!(
        raw.exhausted_error().unwrap().error_type(),
        ErrorType::Unavailable
    );

    let mut setup = Setup::new(Answer::Refuse, Prefill::Hold);
    // The prefill reaches its worker before the refusal, which stops it.
    setup.delay = AFTER_PREFILL;
    setup.cancel_anytime = true;
    let target = start(setup).await;
    let request = incoming();
    let state = request.migration_state.clone().unwrap();
    let decoder = Decoder::new(&target.legs, Then::Hold);
    let Err(error) = within(target.router.generate(SingleIn::new(request), decoder)).await else {
        panic!("served without a session");
    };
    assert!(crate::migration::is_migratable(error.as_ref()));
    assert_eq!(target.legs.names(), ["target"]);
    let (prefill_context, prefill) = target.legs.get("target");
    assert!(prefill.migration_state.is_none());
    within(prefill_context.stopped()).await;
    assert_eq!(state.excluded_worker_ids(), [target.adapter]);
    target.released().await;

    // Migration's retry: the same state.
    let mut retry = incoming();
    retry.migration_state = Some(state);
    let decoder = Decoder::new(&target.legs, Then::Hold);
    let Err(error) = within(target.router.generate(SingleIn::new(retry), decoder)).await else {
        panic!("a session went to an adapter an earlier attempt failed on");
    };
    assert_eq!(reason(&error), "capacity.pool_exhausted");
    assert!(dynamo_runtime::error::request_was_rejected(error.as_ref()));
    assert!(!crate::migration::is_migratable(error.as_ref()));
    assert_eq!(target.legs.names(), ["target"]);
    assert!(target.router.spec_decode.sessions.lock().is_empty());
}

/// After an adapter's gate refuses a session, routing holds the adapter back as overloaded for
/// a moment and would refuse a session pinned to it without sending it. Until then the adapter
/// has no room: a request fails as overloaded before any leg starts. Then it has room again.
#[tokio::test]
async fn an_adapter_held_back_as_overloaded_has_no_room() {
    // The refusal stops the target prefill.
    let mut setup = Setup::new(Answer::Refuse, Prefill::Hold);
    setup.cancel_anytime = true;
    let target = start(setup).await;
    let held_back = || {
        let published = target.router.spec_decode.published.load();
        published.sets[0].binding.router.overloaded_worker_ids()
    };
    let decoder = Decoder::new(&target.legs, Then::Hold);
    let Err(error) = within(target.router.generate(SingleIn::new(incoming()), decoder)).await
    else {
        panic!("served without a session");
    };
    assert!(dynamo_runtime::error::request_was_rejected(error.as_ref()));
    assert_eq!(held_back(), HashSet::from([target.adapter]));
    target.legs.stopped_but(&[]).await;
    target.released().await;

    let decoder = Decoder::new(&target.legs, Then::Hold);
    let Err(error) = within(target.router.generate(SingleIn::new(incoming()), decoder)).await
    else {
        panic!("a session went to an adapter routing holds back");
    };
    assert_eq!(reason(&error), "capacity.worker_overloaded");
    assert!(
        format!("{error:#}").contains("held back as overloaded"),
        "{error:#}"
    );
    assert_eq!(target.legs.names(), ["target"]);
    assert!(target.router.spec_decode.sessions.lock().is_empty());

    within(async {
        while !held_back().is_empty() {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await;
    let decoder = Decoder::new(&target.legs, Then::Hold);
    let Err(error) = within(target.router.generate(SingleIn::new(incoming()), decoder)).await
    else {
        panic!("served without a session");
    };
    assert!(dynamo_runtime::error::request_was_rejected(error.as_ref()));
    assert_eq!(target.legs.names(), ["target", "target"]);
    target.legs.stopped_but(&[]).await;
    target.released().await;
}

/// No ready frame within the session time limit fails with `capacity.worker_overloaded`.
#[tokio::test]
async fn no_ready_frame_within_the_limit_fails_as_overloaded() {
    let mut setup = Setup::new(Answer::Never, Prefill::Succeed);
    setup.settings.session_timeout = AFTER_PREFILL;
    let target = start(setup).await;
    let request = incoming();
    let state = request.migration_state.clone().unwrap();
    let decoder = Decoder::new(&target.legs, Then::Hold);
    let Err(error) = within(target.router.generate(SingleIn::new(request), decoder)).await else {
        panic!("served without a session");
    };
    assert_eq!(reason(&error), "capacity.worker_overloaded");
    assert!(crate::migration::is_migratable(error.as_ref()));
    assert_eq!(state.excluded_worker_ids(), [target.adapter]);
    assert_frees_staged_kv(&target.legs);
    // The target prefill completed first, and nothing stops it after.
    target.legs.stopped_but(&["target"]).await;
    target.released().await;
}

/// A failed target prefill stops the session, opened or not, and surfaces with its own reason.
#[tokio::test]
async fn a_failed_prefill_stops_the_session() {
    for answer in [Answer::Ready, Answer::Never] {
        let target = start(Setup::new(answer, Prefill::Fail)).await;
        let request = incoming();
        let state = request.migration_state.clone().unwrap();
        let decoder = Decoder::new(&target.legs, Then::Hold);
        let result = within(target.router.generate(SingleIn::new(request), decoder)).await;
        let (error, migratable) = within(failure(result)).await;
        assert!(migratable, "{error}");
        assert!(error.contains("prefill disconnected"), "{error}");
        // The adapter did not fail: a retry may use it.
        assert!(state.excluded_worker_ids().is_empty());
        // The session request may not have been sent before the prefill failed.
        assert!(!target.legs.names().contains(&"decode"));
        // The target prefill ended by itself.
        target.legs.stopped_but(&["target"]).await;
        target.released().await;
    }
}

/// The session lost during decode stops decode and fails with a reason Migration retries.
#[tokio::test]
async fn a_session_lost_during_decode_stops_decode() {
    let target = start(Setup::new(Answer::ReadyThenLost, Prefill::Succeed)).await;
    let request = incoming();
    let state = request.migration_state.clone().unwrap();
    let decoder = Decoder::new(&target.legs, Then::Hold);
    let mut output = within(target.router.generate(SingleIn::new(request), decoder))
        .await
        .unwrap();
    let first = within(output.next()).await.unwrap();
    assert_eq!(first.data.unwrap().token_ids, [5]);
    target.lose.notify_one();
    let error = within(output.next())
        .await
        .unwrap()
        .err()
        .expect("not an error");
    assert_eq!(error.reason().as_str(), "backend.disconnected");
    assert!(crate::migration::is_migratable(&error));
    assert!(within(output.next()).await.is_none());
    assert!(!state.take_stop_for_retry());
    assert_eq!(state.excluded_worker_ids(), [target.adapter]);
    // The target's prefill ended before decode started.
    target.legs.stopped_but(&["target"]).await;
    target.released().await;
}

/// Decode failing ends the session at once.
#[tokio::test]
async fn a_failed_decode_stops_the_session() {
    let target = start(Setup::new(Answer::Ready, Prefill::Succeed)).await;
    let decoder = Decoder::new(&target.legs, Then::Fail);
    let mut output = within(target.router.generate(SingleIn::new(incoming()), decoder))
        .await
        .unwrap();
    let first = within(output.next()).await.unwrap();
    assert_eq!(first.data.unwrap().token_ids, [5]);
    let error = within(output.next())
        .await
        .unwrap()
        .err()
        .expect("not an error");
    assert!(
        error.to_string().contains("decoder disconnected"),
        "{error}"
    );
    assert!(within(output.next()).await.is_none());
    let (session_context, _) = target.legs.get("session");
    within(session_context.stopped()).await;
    target.released().await;
}

/// The client leaving stops every leg, during decode or, where the target prefill can stop at
/// any time, before the session is ready.
#[tokio::test]
async fn the_client_leaving_stops_every_leg() {
    let target = start(Setup::new(Answer::Ready, Prefill::Succeed)).await;
    let request = SingleIn::new(incoming());
    let client = request.context();
    let decoder = Decoder::new(&target.legs, Then::Hold);
    let output = within(target.router.generate(request, decoder))
        .await
        .unwrap();
    client.stop_generating();
    within(output.collect::<Vec<_>>()).await;
    target.legs.stopped_but(&["target"]).await;
    target.released().await;

    let mut setup = Setup::new(Answer::Never, Prefill::Hold);
    setup.cancel_anytime = true;
    let target = start(setup).await;
    let request = SingleIn::new(incoming());
    let client = request.context();
    let decoder = Decoder::new(&target.legs, Then::Hold);
    let router = target.router.clone();
    let generate = tokio::spawn(async move { router.generate(request, decoder).await });
    within(async {
        while target.legs.names() != ["session", "target"] {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    client.stop_generating();
    let Err(error) = within(generate).await.unwrap() else {
        panic!("served a client that left");
    };
    // As on the stock path, the stopped prefill's error.
    assert!(prefill_cancelled(&error), "{error:#}");
    assert_eq!(target.legs.names(), ["session", "target"]);
    target.legs.stopped_but(&[]).await;
    target.released().await;
}

/// No adapter with room, or none paired with a live decoder, fails before any leg starts.
#[tokio::test]
async fn without_a_paired_adapter_with_room_no_leg_starts() {
    let mut full = Setup::new(Answer::Ready, Prefill::Succeed);
    full.limit = Some(1);
    let target = start(full).await;
    target
        .router
        .spec_decode
        .sessions
        .lock()
        .insert(target.adapter, 1);
    let decoder = Decoder::new(&target.legs, Then::Finish);
    let Err(error) = within(target.router.generate(SingleIn::new(incoming()), decoder)).await
    else {
        panic!("served beyond the adapter's limit");
    };
    assert_eq!(reason(&error), "capacity.worker_overloaded");
    assert!(target.legs.names().is_empty());

    let mut unpaired = Setup::new(Answer::Ready, Prefill::Succeed);
    unpaired.decoders = vec![(OTHER_DECODER, ELSEWHERE)];
    let target = start(unpaired).await;
    let decoder = Decoder::new(&target.legs, Then::Finish);
    let Err(error) = within(target.router.generate(SingleIn::new(incoming()), decoder)).await
    else {
        panic!("served without a paired decoder");
    };
    assert_eq!(reason(&error), "backend.unavailable");
    assert!(!crate::migration::is_migratable(error.as_ref()));
    assert!(target.legs.names().is_empty());

    // A request that names a decoder paired with another draft decoder.
    let target = start(Setup::new(Answer::Ready, Prefill::Succeed)).await;
    let mut request = incoming();
    request.routing_mut().decode_worker_id = Some(OTHER_DECODER);
    let decoder = Decoder::new(&target.legs, Then::Finish);
    let Err(error) = within(target.router.generate(SingleIn::new(request), decoder)).await else {
        panic!("served on an adapter the named decoder is not paired with");
    };
    assert_eq!(reason(&error), "backend.unavailable");
    assert!(target.legs.names().is_empty());
    assert!(target.router.spec_decode.sessions.lock().is_empty());
}

/// A retry's session does not go to a draft decoder whose every paired decoder an earlier
/// attempt failed on: it goes to another, or, with none, fails before any leg starts.
#[tokio::test]
async fn a_retry_skips_a_draft_decoder_whose_decoders_were_excluded() {
    let target = start(Setup::new(Answer::Ready, Prefill::Succeed)).await;
    let request = incoming();
    request
        .migration_state
        .as_ref()
        .unwrap()
        .record_failure(DECODER, None);
    let decoder = Decoder::new(&target.legs, Then::Finish);
    let Err(error) = within(target.router.generate(SingleIn::new(request), decoder)).await else {
        panic!("a session went to a draft decoder with no decoder left to try");
    };
    assert_eq!(reason(&error), "backend.unavailable");
    assert!(target.legs.names().is_empty());
    assert!(target.router.spec_decode.sessions.lock().is_empty());

    // Another decoder paired with the same draft decoder is still there to try.
    let mut setup = Setup::new(Answer::Ready, Prefill::Succeed);
    setup.decoders = vec![
        (DECODER, PAIRED),
        (SECOND_DECODER, PAIRED),
        (OTHER_DECODER, ELSEWHERE),
    ];
    let target = start(setup).await;
    let request = incoming();
    request
        .migration_state
        .as_ref()
        .unwrap()
        .record_failure(DECODER, None);
    let decoder = Decoder::new(&target.legs, Then::Finish);
    let output = within(target.router.generate(SingleIn::new(request), decoder))
        .await
        .unwrap();
    assert_eq!(
        within(token_ids(output)).await,
        vec![vec![5], vec![7], vec![]]
    );
    let (_, decode) = target.legs.get("decode");
    assert_eq!(
        decode
            .routing
            .as_ref()
            .and_then(|routing| routing.decode_worker_id),
        Some(SECOND_DECODER)
    );
    target.released().await;
}

/// Two KV-transfer domains. The session is planned on a decoder paired with the adapter's
/// draft decoder whose domain holds a target prefill worker, and the target's prefill is kept
/// in that domain: by its routing constraints, which KV routing honors, and by a pin in
/// routing modes that ignore them when the prefill workers span domains. Decode follows, to a
/// paired decoder in the same domain.
#[tokio::test]
async fn the_session_and_the_prefill_follow_a_paired_decoders_domain() {
    for mode in [RouterMode::KV, RouterMode::RoundRobin, RouterMode::Random] {
        let mut setup = Setup::new(Answer::Ready, Prefill::Succeed);
        setup.mode = mode;
        setup.decoders = vec![
            (DECODER, PAIRED),
            (SECOND_DECODER, PAIRED),
            (OTHER_DECODER, ELSEWHERE),
        ];
        setup.zones = vec![
            (DECODER, "zone-a"),
            (SECOND_DECODER, "zone-b"),
            (OTHER_DECODER, "zone-b"),
        ];
        let target = start(setup).await;
        target.prefill_in_zone("zone-b");
        let decoder = Decoder::new(&target.legs, Then::Finish);
        let output = within(target.router.generate(SingleIn::new(incoming()), decoder))
            .await
            .unwrap();
        assert_eq!(
            within(token_ids(output)).await,
            vec![vec![5], vec![7], vec![]]
        );
        let (_, prefill) = target.legs.get("target");
        assert_eq!(required_taints(&prefill), [zone("zone-b")], "{mode:?}");
        let (_, decode) = target.legs.get("decode");
        assert_eq!(
            required_taints(&decode),
            [format::draft_decoder_taint(PAIRED), zone("zone-b")],
            "{mode:?}"
        );
        // KV routing honors the taints; the other modes get a decoder chosen here.
        let pinned = (mode != RouterMode::KV).then_some(SECOND_DECODER);
        assert_eq!(decode_worker_id(&decode), pinned, "{mode:?}");
        target.released().await;
    }
}

/// An adapter whose draft decoder's paired decoders are all in domains without a target
/// prefill worker is not chosen. With no other adapter, the request fails before any leg with
/// `backend.worker_unavailable`, which Migration retries: also when Migration excluded the
/// paired decoder that was in the prefill worker's domain.
#[tokio::test]
async fn an_adapter_without_a_paired_decoder_in_a_prefill_domain_is_not_chosen() {
    let mut setup = Setup::new(Answer::Ready, Prefill::Succeed);
    setup.zones = vec![(DECODER, "zone-a"), (OTHER_DECODER, "zone-b")];
    let target = start(setup).await;
    target.prefill_in_zone("zone-b");
    let decoder = Decoder::new(&target.legs, Then::Finish);
    let Err(error) = within(target.router.generate(SingleIn::new(incoming()), decoder)).await
    else {
        panic!("a session was planned on a decoder no prefill worker can push to");
    };
    assert_eq!(reason(&error), "backend.worker_unavailable");
    assert!(crate::migration::is_migratable(error.as_ref()));
    assert!(target.legs.names().is_empty());
    assert!(target.router.spec_decode.sessions.lock().is_empty());

    let mut setup = Setup::new(Answer::Ready, Prefill::Succeed);
    setup.decoders = vec![
        (DECODER, PAIRED),
        (SECOND_DECODER, PAIRED),
        (OTHER_DECODER, ELSEWHERE),
    ];
    setup.zones = vec![(DECODER, "zone-a"), (SECOND_DECODER, "zone-b")];
    let target = start(setup).await;
    target.prefill_in_zone("zone-b");
    let request = incoming();
    request
        .migration_state
        .as_ref()
        .unwrap()
        .record_failure(SECOND_DECODER, None);
    let decoder = Decoder::new(&target.legs, Then::Finish);
    let Err(error) = within(target.router.generate(SingleIn::new(request), decoder)).await else {
        panic!("a session was planned on an excluded decoder");
    };
    assert_eq!(reason(&error), "backend.worker_unavailable");
    assert!(crate::migration::is_migratable(error.as_ref()));
    assert!(target.legs.names().is_empty());
}

/// The decoder decode was planned on leaves while the legs run, and no other paired decoder is
/// in the target prefill worker's domain: in a routing mode that ignores taints, the attempt
/// fails with a reason Migration retries, and the release request that frees the staged KV
/// is pinned to a decoder in that domain, paired or not. In KV routing, which honors taints,
/// the release carries the domain's taints and no pin.
#[tokio::test]
async fn the_release_goes_to_a_decoder_in_the_prefill_workers_domain() {
    let zoned = |answer, mode| {
        let mut setup = Setup::new(answer, Prefill::Succeed).after_prefill();
        setup.mode = mode;
        setup.decoders = vec![
            (DECODER, PAIRED),
            (SECOND_DECODER, PAIRED),
            (OTHER_DECODER, ELSEWHERE),
        ];
        setup.zones = vec![
            (DECODER, "zone-b"),
            (SECOND_DECODER, "zone-a"),
            (OTHER_DECODER, "zone-b"),
        ];
        setup
    };
    for mode in [RouterMode::RoundRobin, RouterMode::Random] {
        let target = start(zoned(Answer::Ready, mode)).await;
        target.prefill_in_zone("zone-b");
        let request = SingleIn::new(incoming());
        let decoder = Decoder::new(&target.legs, Then::Hold);
        let router = target.router.clone();
        let generate = tokio::spawn(async move { router.generate(request, decoder).await });
        within(async {
            while target.legs.names() != ["session", "target"] {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await;
        // Before the adapter's ready frame.
        target
            .live
            .send_replace(vec![SECOND_DECODER, OTHER_DECODER]);
        let Err(error) = within(generate).await.unwrap() else {
            panic!("decode went to a decoder outside the prefill worker's domain");
        };
        assert_eq!(reason(&error), "backend.worker_unavailable", "{mode:?}");
        assert!(crate::migration::is_migratable(error.as_ref()));
        assert_frees_staged_kv(&target.legs);
        let (_, stopped) = target.legs.get("decode");
        assert_eq!(required_taints(&stopped), [zone("zone-b")], "{mode:?}");
        assert_eq!(decode_worker_id(&stopped), Some(OTHER_DECODER), "{mode:?}");
        target.legs.stopped_but(&["target"]).await;
        target.released().await;
    }

    let refused = Answer::frame(Annotated::from_err(overloaded()));
    let target = start(zoned(refused, RouterMode::KV)).await;
    target.prefill_in_zone("zone-b");
    let decoder = Decoder::new(&target.legs, Then::Hold);
    let Err(error) = within(target.router.generate(SingleIn::new(incoming()), decoder)).await
    else {
        panic!("served without a session");
    };
    assert_eq!(reason(&error), "capacity.worker_overloaded");
    assert_frees_staged_kv(&target.legs);
    let (_, stopped) = target.legs.get("decode");
    assert_eq!(required_taints(&stopped), [zone("zone-b")]);
    assert_eq!(decode_worker_id(&stopped), None);
    target.legs.stopped_but(&["target"]).await;
    target.released().await;
}

/// The decoders a pin chooses from: live, not excluded by Migration, in the domain, and paired
/// with the session's draft decoder when there is one.
#[tokio::test]
async fn a_pin_chooses_a_live_decoder_in_the_domain() {
    let mut setup = Setup::new(Answer::Ready, Prefill::Succeed);
    setup.decoders = vec![
        (DECODER, PAIRED),
        (SECOND_DECODER, PAIRED),
        (OTHER_DECODER, ELSEWHERE),
    ];
    setup.zones = vec![
        (DECODER, "zone-a"),
        (SECOND_DECODER, "zone-b"),
        (OTHER_DECODER, "zone-b"),
    ];
    let target = start(setup).await;
    let router = &target.router;
    let request = incoming();
    let zone_b = in_zone("zone-b");
    let pin = |draft_decoder| router.decoder_in_domain(&request, draft_decoder, Some(&zone_b));
    assert_eq!(pin(Some(PAIRED)), Some(SECOND_DECODER));
    assert_eq!(pin(Some(ELSEWHERE)), Some(OTHER_DECODER));
    let state = request.migration_state.as_ref().unwrap();
    state.record_failure(SECOND_DECODER, None);
    assert_eq!(pin(Some(PAIRED)), None);
    // Any decoder, for a release, which needs no session.
    assert_eq!(pin(None), Some(OTHER_DECODER));
    target.live.send_replace(vec![DECODER, SECOND_DECODER]);
    assert_eq!(pin(None), None);
    assert_eq!(
        router.decoder_in_domain(&request, None, None),
        Some(DECODER)
    );
}

/// An adapter that left after it was chosen fails the session with
/// `backend.worker_unavailable`, which Migration retries, and sends it nothing.
#[tokio::test]
async fn an_adapter_gone_before_dispatch_fails_as_worker_unavailable() {
    let target = start(Setup::new(Answer::Ready, Prefill::Succeed)).await;
    let adapters = target
        .router
        .draft_bindings()
        .stage(DraftStage::Adapter)
        .unwrap()
        .clone();
    let gone = Adapter {
        worker_id: target.adapter + 1,
        draft_decoder: PAIRED.to_string(),
    };
    let request = prefill_attempt_context(
        session_request(&incoming(), DRAFT, None, gone.worker_id),
        &Context::new(()),
    )
    .unwrap();
    let request_context = request.context();
    let sessions = &target.router.spec_decode.sessions;
    let slot = SessionSlot::take(sessions, &mut sessions.lock(), gone.worker_id);
    let Err(error) = within(open_session(adapters, request, gone, slot, None)).await else {
        panic!("a session opened on an adapter that left");
    };
    assert_eq!(reason(&error), "backend.worker_unavailable");
    assert!(crate::migration::is_migratable(error.as_ref()));
    assert!(request_context.is_stopped());
    assert!(target.legs.names().is_empty());
    assert!(sessions.lock().is_empty());
}

/// With the frontend flag on, the session request names a live draft prefill server; with no
/// server, nothing starts.
#[tokio::test]
async fn the_chosen_draft_prefill_server_rides_in_the_session_request() {
    let address = json!({"host": "draft-prefill.invalid", "port": 9000});
    let mut setup = Setup::new(Answer::Ready, Prefill::Succeed);
    setup.settings.choose_draft_prefill = true;
    setup.draft_prefill_server = Some(address.clone());
    let target = start(setup).await;
    let decoder = Decoder::new(&target.legs, Then::Finish);
    let output = within(target.router.generate(SingleIn::new(incoming()), decoder))
        .await
        .unwrap();
    assert_eq!(
        within(token_ids(output)).await,
        vec![vec![5], vec![7], vec![]]
    );
    assert_eq!(target.legs.names(), ["decode", "session", "target"]);
    let (_, session) = target.legs.get("session");
    assert_eq!(
        block_of(&session),
        Some(&format::session_request_block(Some(address)))
    );

    let mut setup = Setup::new(Answer::Ready, Prefill::Succeed);
    setup.settings.choose_draft_prefill = true;
    let target = start(setup).await;
    let decoder = Decoder::new(&target.legs, Then::Finish);
    let Err(error) = within(target.router.generate(SingleIn::new(incoming()), decoder)).await
    else {
        panic!("served without a draft prefill server");
    };
    assert_eq!(reason(&error), "backend.unavailable");
    assert!(target.legs.names().is_empty());
}

/// A session target is ready once a live adapter is paired with a live decoder, and, when its
/// frontend chooses a draft prefill server per session, a draft prefill server is live.
#[tokio::test]
async fn readiness_needs_a_draft_prefill_server_only_with_the_flag() {
    let target = start(Setup::new(Answer::Ready, Prefill::Succeed)).await;
    assert_eq!(target.router.spec_decode_ready(), Some(true));

    let mut setup = Setup::new(Answer::Ready, Prefill::Succeed);
    setup.settings.choose_draft_prefill = true;
    let target = start(setup).await;
    assert_eq!(target.router.spec_decode_ready(), Some(false));

    let mut setup = Setup::new(Answer::Ready, Prefill::Succeed);
    setup.settings.choose_draft_prefill = true;
    setup.draft_prefill_server = Some(json!({"host": "draft-prefill.invalid", "port": 9000}));
    let target = start(setup).await;
    assert_eq!(target.router.spec_decode_ready(), Some(true));
}

/// A ready frame for a draft decoder other than the one the adapter's pairing names fails with
/// `backend.protocol`, which Migration does not retry, and frees the staged KV.
#[tokio::test]
async fn a_ready_frame_for_another_draft_decoder_fails_as_a_protocol_error() {
    let answer = Answer::frame(ready(ELSEWHERE));
    let target = start(Setup::new(answer, Prefill::Succeed).after_prefill()).await;
    let decoder = Decoder::new(&target.legs, Then::Hold);
    let Err(error) = within(target.router.generate(SingleIn::new(incoming()), decoder)).await
    else {
        panic!("served on a session the adapter is not paired with");
    };
    assert_eq!(reason(&error), "backend.protocol");
    assert!(!crate::migration::is_migratable(error.as_ref()));
    assert_frees_staged_kv(&target.legs);
    // The target prefill completed first, and nothing stops it after.
    target.legs.stopped_but(&["target"]).await;
    target.released().await;
}

/// Without a prefill worker and decoders that can stop a prefill at any time, a session refused,
/// or not ready in time, while the target prefill runs does not stop the prefill. The attempt
/// waits for it, sends exactly one release request that frees the KV it staged, and fails
/// with the session's reason.
#[tokio::test]
async fn a_session_failure_during_the_prefill_lets_the_prefill_complete() {
    let refused = Answer::frame(Annotated::from_err(overloaded()));
    for (answer, timeout) in [(refused, None), (Answer::Never, Some(AFTER_PREFILL / 4))] {
        let mut setup = Setup::new(answer, Prefill::After(SLOW_PREFILL));
        if let Some(timeout) = timeout {
            setup.settings.session_timeout = timeout;
        }
        let target = start(setup).await;
        let request = incoming();
        let state = request.migration_state.clone().unwrap();
        let decoder = Decoder::new(&target.legs, Then::Hold);
        let Err(error) = within(target.router.generate(SingleIn::new(request), decoder)).await
        else {
            panic!("served without a session");
        };
        assert_eq!(reason(&error), "capacity.worker_overloaded");
        assert_eq!(state.excluded_worker_ids(), [target.adapter]);
        assert_eq!(target.legs.names(), ["decode", "session", "target"]);
        let (prefill_context, _) = target.legs.get("target");
        assert!(!prefill_context.is_stopped());
        assert_frees_staged_kv(&target.legs);
        let (_, stopped) = target.legs.get("decode");
        assert!(stopped.prefill_result.is_some());
        target.released().await;
    }
}

/// With a prefill worker and decoders that both can stop a prefill at any time, the same
/// failures stop the target prefill, as the stock path stops it for a client that leaves. A
/// prefill stopped before its result gets no release request.
#[tokio::test]
async fn a_session_failure_stops_a_prefill_that_can_stop_at_any_time() {
    let refused = Answer::frame(Annotated::from_err(overloaded()));
    for (answer, timeout) in [(refused, None), (Answer::Never, Some(AFTER_PREFILL / 4))] {
        let mut setup = Setup::new(answer, Prefill::Hold);
        setup.cancel_anytime = true;
        if let Some(timeout) = timeout {
            setup.settings.session_timeout = timeout;
        }
        let target = start(setup).await;
        let decoder = Decoder::new(&target.legs, Then::Hold);
        let Err(error) = within(target.router.generate(SingleIn::new(incoming()), decoder)).await
        else {
            panic!("served without a session");
        };
        assert_eq!(reason(&error), "capacity.worker_overloaded");
        assert_eq!(target.legs.names(), ["session", "target"]);
        target.legs.stopped_but(&[]).await;
        target.released().await;
    }
}

/// The client leaving before "ready" stops the session. The target prefill is stopped only where
/// both sides can stop it at any time, and the request fails with the stopped prefill's error, as
/// on the stock path. Otherwise the prefill completes, a release request frees its staged KV,
/// and the request fails as cancelled.
#[tokio::test]
async fn the_client_leaving_before_ready_stops_the_prefill_only_under_the_stock_rule() {
    for cancel_anytime in [false, true] {
        let prefill = if cancel_anytime {
            Prefill::Hold
        } else {
            Prefill::After(SLOW_PREFILL)
        };
        let mut setup = Setup::new(Answer::Never, prefill);
        setup.cancel_anytime = cancel_anytime;
        let target = start(setup).await;
        let request = SingleIn::new(incoming());
        let client = request.context();
        let decoder = Decoder::new(&target.legs, Then::Hold);
        let router = target.router.clone();
        let generate = tokio::spawn(async move { router.generate(request, decoder).await });
        within(async {
            while target.legs.names() != ["session", "target"] {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await;
        client.stop_generating();
        let Err(error) = within(generate).await.unwrap() else {
            panic!("served a client that left");
        };
        let (prefill_context, _) = target.legs.get("target");
        if cancel_anytime {
            // As on the stock path, the stopped prefill's error.
            assert!(prefill_cancelled(&error), "{error:#}");
            assert_eq!(target.legs.names(), ["session", "target"]);
            target.legs.stopped_but(&[]).await;
        } else {
            assert_eq!(reason(&error), "request.cancelled");
            assert_eq!(target.legs.names(), ["decode", "session", "target"]);
            assert!(!prefill_context.is_stopped());
            assert_frees_staged_kv(&target.legs);
            target.legs.stopped_but(&["target"]).await;
        }
        target.released().await;
    }
}

/// A classifier that gives every request backend priority 7 and the `batch` class, and reports
/// the lifecycle's events: `sent`, `responding` and `completed` with the worker,
/// `aborted` with the worker if any and whether an error came with it.
struct Classifier(mpsc::UnboundedSender<String>);

#[async_trait]
impl RequestClassifier for Classifier {
    fn classify(
        &mut self,
        mut request: ClassifyRequest,
        _workers: WorkerCandidates<'_>,
    ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
        request.set_backend_priority(7);
        request.set_policy_class("batch");
        Ok(request)
    }

    async fn on_event(&mut self, event: ClassifyEvent) {
        let event = match event {
            ClassifyEvent::Sent { worker, .. } => format!("sent {}", worker.worker_id),
            ClassifyEvent::Responding { worker, .. } => format!("responding {}", worker.worker_id),
            ClassifyEvent::Completed { worker, .. } => format!("completed {}", worker.worker_id),
            ClassifyEvent::Aborted { worker, error, .. } => format!(
                "aborted {:?} error={}",
                worker.map(|worker| worker.worker_id),
                error.is_some()
            ),
            _ => return,
        };
        let _ = self.0.send(event);
    }
}

/// The classes the classifier's policy class must be one of.
fn policy_file() -> tempfile::NamedTempFile {
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(
        file.path(),
        r#"
default_policy_class: interactive
policy_classes:
  - name: interactive
    quantum: 1
    queue_policy: fcfs
  - name: batch
    quantum: 1
    queue_policy: fcfs
"#,
    )
    .unwrap();
    file
}

/// A target whose prefill hop owns the classifier, and the classifier's events.
async fn classified(
    answer: Answer,
    policy_file: &tempfile::NamedTempFile,
) -> (Target, mpsc::UnboundedReceiver<String>) {
    let (events, received) = mpsc::unbounded_channel();
    let mut setup = Setup::new(answer, Prefill::Succeed);
    let path = policy_file.path().display().to_string();
    setup.classifier = Some((Box::new(Classifier(events)), path));
    (start(setup).await, received)
}

/// The target prefill worker a request's prefill went to.
fn prefill_worker(legs: &Legs) -> u64 {
    let (_, prefill) = legs.get("target");
    prefill
        .routing
        .as_ref()
        .and_then(|routing| routing.prefill_worker_id)
        .expect("routed to no prefill worker")
}

async fn next_event(events: &mut mpsc::UnboundedReceiver<String>) -> String {
    within(events.recv())
        .await
        .expect("the classifier's events ended")
}

/// When the target's prefill hop owns the classifier, a Topology B request runs its lifecycle:
/// the prefill worker is reported, the classifier's backend priority and policy class reach the
/// decode request, and the end of decode completes the lifecycle.
#[tokio::test]
async fn a_classified_request_reports_its_prefill_worker_and_completes() {
    let policy_file = policy_file();
    let (target, mut events) = classified(Answer::Ready, &policy_file).await;
    let decoder = Decoder::new(&target.legs, Then::Finish);
    let output = within(
        target
            .router
            .generate(SingleIn::new(incoming()), decoder.clone()),
    )
    .await
    .unwrap();
    assert_eq!(
        within(token_ids(output)).await,
        vec![vec![5], vec![7], vec![]]
    );
    let worker = prefill_worker(&target.legs);
    assert_eq!(next_event(&mut events).await, format!("sent {worker}"));
    assert_eq!(
        next_event(&mut events).await,
        format!("responding {worker}")
    );
    assert_eq!(next_event(&mut events).await, format!("completed {worker}"));

    let (_, decode) = target.legs.get("decode");
    assert_eq!(block_of(&decode), Some(&descriptor(PAIRED).block()));
    assert_eq!(
        decode.routing.as_ref().and_then(|routing| routing.priority),
        Some(7)
    );
    assert_eq!(
        *decoder.policy_classes.lock().unwrap(),
        [Some("batch".to_string())]
    );
    target.released().await;
}

/// A session that fails is, for the lifecycle, a failed attempt: parked for Migration's retry,
/// or aborted when the request cannot be replayed. It is parked only after the release request
/// that frees the staged KV, whose decode host would otherwise take it.
#[tokio::test]
async fn a_failed_session_parks_the_lifecycle_or_aborts_it() {
    let policy_file = policy_file();
    let refused = || Answer::frame(Annotated::from_err(overloaded()));

    let (target, mut events) = classified(refused(), &policy_file).await;
    let request = incoming();
    let state = request.migration_state.clone().unwrap();
    let decoder = Decoder::new(&target.legs, Then::Hold);
    let Err(error) = within(
        target
            .router
            .generate(SingleIn::new(request), decoder.clone()),
    )
    .await
    else {
        panic!("served without a session");
    };
    assert!(crate::migration::is_migratable(error.as_ref()));
    let worker = prefill_worker(&target.legs);
    assert_eq!(next_event(&mut events).await, format!("sent {worker}"));
    assert_frees_staged_kv(&target.legs);
    assert_eq!(*decoder.parked.lock().unwrap(), [false]);
    assert!(
        state.take_request_lifecycle().is_some(),
        "the lifecycle was not parked for the retry"
    );
    target.released().await;

    // Without Migration's state, nothing can replay the request.
    let (target, mut events) = classified(refused(), &policy_file).await;
    let mut request = incoming();
    request.migration_state = None;
    let decoder = Decoder::new(&target.legs, Then::Hold);
    let Err(error) = within(target.router.generate(SingleIn::new(request), decoder)).await else {
        panic!("served without a session");
    };
    assert_eq!(reason(&error), "capacity.worker_overloaded");
    let worker = prefill_worker(&target.legs);
    assert_eq!(next_event(&mut events).await, format!("sent {worker}"));
    assert_eq!(
        next_event(&mut events).await,
        format!("aborted {:?} error=true", Some(worker))
    );
    target.released().await;
}

/// The normalized class of the first `DynamoError` in the chain, which decides the HTTP status.
fn class_of(error: &anyhow::Error) -> ErrorClass {
    error
        .chain()
        .find_map(|cause| cause.downcast_ref::<DynamoError>())
        .map(|error| error.class().normalized())
        .unwrap_or_else(|| panic!("no class: {error:#}"))
}

/// A request without a seed or `max_tokens` gets both before either leg is built, so that the
/// session, the target's prefill and decode carry the same values: a 31-bit seed, and the
/// target's context length less the prompt, at least 1. A client's own values stay.
#[tokio::test]
async fn the_seed_and_max_tokens_the_client_left_open_are_the_same_on_every_leg() {
    let prompt = 3;
    // The context length, the client's seed and `max_tokens`, and the `max_tokens` sent.
    for (context_length, seed, max_tokens, sent) in [
        (CONTEXT_LENGTH, None, None, CONTEXT_LENGTH - prompt),
        (CONTEXT_LENGTH, Some(7), Some(16), 16),
        // A prompt that fills the context still leaves room for one token.
        (2, None, None, 1),
    ] {
        let mut setup = Setup::new(Answer::Ready, Prefill::Succeed);
        setup.context_length = Some(context_length);
        let target = start(setup).await;
        let mut request = incoming();
        assert_eq!(request.token_ids.len(), prompt as usize);
        request.sampling_options.seed = seed;
        request.stop_conditions.max_tokens = max_tokens;
        let decoder = Decoder::new(&target.legs, Then::Finish);
        let output = within(target.router.generate(SingleIn::new(request), decoder))
            .await
            .unwrap();
        assert_eq!(
            within(token_ids(output)).await,
            vec![vec![5], vec![7], vec![]]
        );
        let (_, session) = target.legs.get("session");
        let (_, prefill) = target.legs.get("target");
        let (_, decode) = target.legs.get("decode");
        let chosen = session
            .sampling_options
            .seed
            .expect("the session has no seed");
        assert!((0..1 << 31).contains(&chosen), "{chosen}");
        if let Some(seed) = seed {
            assert_eq!(chosen, seed);
        }
        assert_eq!(prefill.sampling_options.seed, Some(chosen));
        assert_eq!(decode.sampling_options.seed, Some(chosen));
        assert_eq!(session.stop_conditions.max_tokens, Some(sent));
        assert_eq!(decode.stop_conditions.max_tokens, Some(sent));
        // The stock prefill leg generates one token.
        assert_eq!(prefill.stop_conditions.max_tokens, Some(1));
        target.released().await;
    }
}

/// The temperature, `top_p` and `top_k` a request leaves open come from the target model's
/// generation config before either leg is built, the same on every leg. A client's own values
/// stay, and a value the config does not give stays open.
#[tokio::test]
async fn the_sampling_values_the_client_left_open_come_from_the_generation_config() {
    let config = SamplingDefaults {
        temperature: Some(0.6),
        top_p: Some(0.95),
        top_k: Some(20),
    };
    let only_temperature = SamplingDefaults {
        temperature: Some(0.7),
        ..Default::default()
    };
    // The generation config, the client's values, and the values every leg carries.
    for (defaults, client, sent) in [
        (config, SamplingDefaults::default(), config),
        (
            config,
            SamplingDefaults {
                temperature: Some(0.0),
                top_k: Some(-1),
                ..Default::default()
            },
            SamplingDefaults {
                temperature: Some(0.0),
                top_p: Some(0.95),
                top_k: Some(-1),
            },
        ),
        (
            only_temperature,
            SamplingDefaults::default(),
            only_temperature,
        ),
        (SamplingDefaults::default(), config, config),
    ] {
        let mut setup = Setup::new(Answer::Ready, Prefill::Succeed);
        setup.sampling_defaults = defaults;
        let target = start(setup).await;
        let mut request = incoming();
        request.sampling_options.temperature = client.temperature;
        request.sampling_options.top_p = client.top_p;
        request.sampling_options.top_k = client.top_k;
        let decoder = Decoder::new(&target.legs, Then::Finish);
        let output = within(target.router.generate(SingleIn::new(request), decoder))
            .await
            .unwrap();
        assert_eq!(
            within(token_ids(output)).await,
            vec![vec![5], vec![7], vec![]]
        );
        for leg in ["session", "target", "decode"] {
            let options = target.legs.get(leg).1.sampling_options;
            let carried = SamplingDefaults {
                temperature: options.temperature,
                top_p: options.top_p,
                top_k: options.top_k,
            };
            assert_eq!(carried, sent, "{leg}");
        }
        target.released().await;
    }
}

/// A session target whose decoders' card gives no context length is not ready, and a request
/// that leaves `max_tokens` open fails as unavailable before any leg starts.
#[tokio::test]
async fn without_a_context_length_a_session_target_is_not_ready() {
    let mut setup = Setup::new(Answer::Ready, Prefill::Succeed);
    setup.context_length = None;
    let target = start(setup).await;
    assert_eq!(target.router.spec_decode_ready(), Some(false));
    let mut request = incoming();
    request.stop_conditions.max_tokens = None;
    let decoder = Decoder::new(&target.legs, Then::Finish);
    let Err(error) = within(target.router.generate(SingleIn::new(request), decoder)).await else {
        panic!("served without max_tokens or a context length");
    };
    assert_eq!(reason(&error), "backend.unavailable");
    assert!(format!("{error:#}").contains("context length"), "{error:#}");
    assert!(!crate::migration::is_migratable(error.as_ref()));
    assert!(target.legs.names().is_empty());
    assert!(target.router.spec_decode.sessions.lock().is_empty());
}

/// A request with a cache salt keeps it in its session request, and goes only to adapters whose
/// card says they keep the caches of different salts apart. Without such adapters it fails with
/// `request.invalid_argument`, a 400 that Migration does not retry, before any leg starts.
#[tokio::test]
async fn a_salted_request_goes_only_to_adapters_that_keep_salts_apart() {
    let salted = || {
        let mut request = incoming();
        request.routing_mut().cache_namespace = Some("tenant-a".to_string());
        request
    };
    let cache_namespace = |request: &PreprocessedRequest| {
        request
            .routing
            .as_ref()
            .and_then(|routing| routing.cache_namespace.clone())
    };
    let target = start(Setup::new(Answer::Ready, Prefill::Succeed)).await;
    let decoder = Decoder::new(&target.legs, Then::Finish);
    let Err(error) = within(target.router.generate(SingleIn::new(salted()), decoder)).await else {
        panic!("a salted request went to adapters that do not keep salts apart");
    };
    assert_eq!(reason(&error), "request.invalid_argument");
    assert_eq!(class_of(&error), ErrorClass::InvalidRequest, "a 400");
    assert!(format!("{error:#}").contains("cache salt"), "{error:#}");
    assert!(!crate::migration::is_migratable(error.as_ref()));
    assert!(target.legs.names().is_empty());
    assert!(target.router.spec_decode.sessions.lock().is_empty());

    // An unsalted request still goes to them, and its session request has no salt.
    let decoder = Decoder::new(&target.legs, Then::Finish);
    let output = within(target.router.generate(SingleIn::new(incoming()), decoder))
        .await
        .unwrap();
    assert_eq!(
        within(token_ids(output)).await,
        vec![vec![5], vec![7], vec![]]
    );
    let (_, session) = target.legs.get("session");
    assert_eq!(cache_namespace(&session), None);
    target.released().await;

    let mut setup = Setup::new(Answer::Ready, Prefill::Succeed);
    setup.cache_salt = true;
    let target = start(setup).await;
    let decoder = Decoder::new(&target.legs, Then::Finish);
    let output = within(target.router.generate(SingleIn::new(salted()), decoder))
        .await
        .unwrap();
    assert_eq!(
        within(token_ids(output)).await,
        vec![vec![5], vec![7], vec![]]
    );
    let (_, session) = target.legs.get("session");
    assert_eq!(cache_namespace(&session).as_deref(), Some("tenant-a"));
    assert_eq!(decode_worker_id(&session), Some(target.adapter));
    let (_, decode) = target.legs.get("decode");
    assert_eq!(cache_namespace(&decode).as_deref(), Some("tenant-a"));
    target.released().await;
}

/// A stopped session's background drain waits for the release limit the adapter's card gives,
/// and a margin; 900 s when the card gives none.
#[tokio::test]
async fn the_drain_limit_comes_from_the_adapters_card() {
    for (release_timeout, limit) in [
        (Some(Duration::from_secs(660)), Duration::from_secs(690)),
        (
            Some(Duration::from_millis(2500)),
            Duration::from_millis(32_500),
        ),
        (None, Duration::from_secs(900)),
    ] {
        let mut setup = Setup::new(Answer::Ready, Prefill::Succeed);
        setup.release_timeout = release_timeout;
        let target = start(setup).await;
        let adapters = target
            .router
            .draft_bindings()
            .stage(DraftStage::Adapter)
            .unwrap()
            .clone();
        assert_eq!(drain_timeout(&adapters), limit, "{release_timeout:?}");
    }
}

/// An adapter that refuses a session as an invalid request fails the request with its reason,
/// a 400 that Migration does not retry: the adapter is not recorded as failed, and routing does
/// not hold it back as overloaded. A target prefill that completed still gets its release.
#[tokio::test]
async fn an_adapters_invalid_argument_fails_the_request_without_a_retry() {
    for (class, expected) in [
        (
            ErrorClass::Backend(BackendError::InvalidArgument),
            "backend.invalid_argument",
        ),
        (ErrorClass::InvalidArgument, "request.invalid_argument"),
    ] {
        let invalid = DynamoError::builder()
            .class(class)
            .message("the session request is invalid")
            .build();
        let answer = Answer::frame(Annotated::from_err(invalid));
        let target = start(Setup::new(answer, Prefill::Succeed).after_prefill()).await;
        let request = incoming();
        let state = request.migration_state.clone().unwrap();
        let decoder = Decoder::new(&target.legs, Then::Hold);
        let Err(error) = within(target.router.generate(SingleIn::new(request), decoder)).await
        else {
            panic!("served without a session");
        };
        assert_eq!(reason(&error), expected);
        assert_eq!(class_of(&error), ErrorClass::InvalidRequest, "a 400");
        assert!(!crate::migration::is_migratable(error.as_ref()));
        assert!(state.excluded_worker_ids().is_empty());
        assert!(state.exhausted_error().is_none());
        assert!(!state.take_stop_for_retry());
        let published = target.router.spec_decode.published.load();
        assert!(
            published.sets[0]
                .binding
                .router
                .overloaded_worker_ids()
                .is_empty()
        );
        assert_eq!(target.legs.names(), ["decode", "session", "target"]);
        assert_frees_staged_kv(&target.legs);
        target.legs.stopped_but(&["target"]).await;
        target.released().await;
    }
}

/// A failed session's staged KV gets a release request only where a decoder takes one: none
/// when the target decoders' card does not say `release_only: true`, or when no live decoder
/// can take the KV. The request still fails with the session's reason.
#[tokio::test]
async fn no_release_without_a_decoder_that_takes_one() {
    let refused = || Answer::frame(Annotated::from_err(overloaded()));
    let mut setup = Setup::new(refused(), Prefill::Succeed).after_prefill();
    setup.takes_release = false;
    let target = start(setup).await;
    let decoder = Decoder::new(&target.legs, Then::Hold);
    let Err(error) = within(target.router.generate(SingleIn::new(incoming()), decoder)).await
    else {
        panic!("served without a session");
    };
    assert_eq!(reason(&error), "capacity.worker_overloaded");
    assert_eq!(target.legs.names(), ["session", "target"]);
    target.released().await;

    // Every decoder in the prefill worker's domain leaves before the session fails.
    let mut setup = Setup::new(refused(), Prefill::Succeed).after_prefill();
    setup.decoders = vec![(DECODER, PAIRED), (SECOND_DECODER, PAIRED)];
    setup.zones = vec![(DECODER, "zone-b"), (SECOND_DECODER, "zone-a")];
    let target = start(setup).await;
    target.prefill_in_zone("zone-b");
    let request = SingleIn::new(incoming());
    let decoder = Decoder::new(&target.legs, Then::Hold);
    let router = target.router.clone();
    let generate = tokio::spawn(async move { router.generate(request, decoder).await });
    within(async {
        while target.legs.names() != ["session", "target"] {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    target.live.send_replace(vec![SECOND_DECODER]);
    let Err(error) = within(generate).await.unwrap() else {
        panic!("served without a session");
    };
    assert_eq!(reason(&error), "capacity.worker_overloaded");
    assert_eq!(target.legs.names(), ["session", "target"]);
    target.released().await;
}
