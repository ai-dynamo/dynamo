// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::KvRouter;
use crate::prefill_router::provider::TestEndpointProvider;
use dynamo_kv_router::config::KvRouterConfig;
use dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig;
use dynamo_router_protocol::worker_type::WorkerType;
use dynamo_runtime::protocols::maybe_error::MaybeError;
use dynamo_runtime::{
    DistributedRuntime, Runtime,
    component::{Client, Endpoint},
    distributed::DistributedConfig,
    pipeline::{AddressedRequest, ManyIn, StreamingDispatch},
};
use dynamo_state_sync::load::{LoadThresholdHandle, RouterLoadSource, RoutingLoadContext};
use serde_json::json;

type Recorded = (
    PreprocessedRequest,
    Option<u64>,
    Arc<dyn AsyncEngineContext>,
);

/// A mock worker. It records each request and sends its frame when the test opens the gate.
struct MockWorker {
    frame: LLMEngineOutput,
    /// After the frame, keep the request open until the request stops.
    stays_open: bool,
    gate: Arc<tokio::sync::Notify>,
    requests: Mutex<Vec<Recorded>>,
    /// When set, the frame after the gate is this error and not `frame`.
    failure: Mutex<Option<DynamoError>>,
}

impl MockWorker {
    fn new(disaggregated_params: serde_json::Value, stays_open: bool) -> Arc<Self> {
        Arc::new(Self {
            frame: LLMEngineOutput {
                disaggregated_params: Some(Box::new(disaggregated_params)),
                ..LLMEngineOutput::length()
            },
            stays_open,
            gate: Arc::new(tokio::sync::Notify::new()),
            requests: Mutex::new(Vec::new()),
            failure: Mutex::new(None),
        })
    }
}

#[async_trait]
impl StreamingDispatch<PreprocessedRequest, Annotated<LLMEngineOutput>> for MockWorker {
    async fn generate(
        &self,
        request: SingleIn<AddressedRequest<PreprocessedRequest>>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
        let (addressed, context) = request.transfer(());
        let (request, _, instance) = addressed.into_parts();
        let context = context.context();
        self.requests.lock().push((
            request,
            instance.map(|instance| instance.id()),
            context.clone(),
        ));
        let (frame, stays_open, gate) = (self.frame.clone(), self.stays_open, self.gate.clone());
        let failure = self.failure.lock().clone();
        let request_context = context.clone();
        let stream = async_stream::stream! {
            gate.notified().await;
            if let Some(failure) = failure {
                yield Annotated::from_err(failure);
                return;
            }
            yield Annotated::from_data(frame);
            if stays_open {
                request_context.stopped().await;
            }
        };
        Ok(ResponseStream::new(Box::pin(stream), context))
    }

    async fn generate_bidirectional(
        &self,
        _instance: dynamo_runtime::component::Instance,
        _address: String,
        _input: ManyIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
        unreachable!("the session order sends unary requests")
    }
}

/// The decode host. It records each decode request and answers with one token.
#[derive(Default)]
struct RecordingDecode {
    requests: Mutex<Vec<PreprocessedRequest>>,
    /// For each request: was its context stopped when the request came?
    stopped: Mutex<Vec<bool>>,
    /// When set, the decode request ends with an error.
    failure: Mutex<Option<DecodeFailure>>,
}

/// How a decode request ends with an error.
#[derive(Clone, Copy, Debug)]
enum DecodeFailure {
    /// The request fails at its start: there is no stream.
    AtStart,
    /// The stream of the request has an error item and then ends.
    InStream,
}

#[async_trait]
impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
    for RecordingDecode
{
    async fn generate(
        &self,
        request: SingleIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
        let (request, context) = request.into_parts();
        self.stopped.lock().push(context.context().is_stopped());
        self.requests.lock().push(request);
        let failure = *self.failure.lock();
        let output = match failure {
            Some(DecodeFailure::AtStart) => {
                return Err(DynamoError::msg("the decoder refused the request").into());
            }
            Some(DecodeFailure::InStream) => {
                Annotated::from_err(DynamoError::msg("the decoder ended the request"))
            }
            None => Annotated::from_data(LLMEngineOutput {
                token_ids: vec![7],
                finish_reason: Some(FinishReason::Stop),
                ..Default::default()
            }),
        };
        Ok(ResponseStream::new(
            Box::pin(stream::once(async move { output })),
            context.context(),
        ))
    }
}

/// The worker sets of the one draft model of a test.
struct DraftModel(DraftModelPools);

impl DraftModelProvider for DraftModel {
    fn draft_model_pools(&self, _model: &str) -> Option<DraftModelPools> {
        Some(self.0.clone())
    }
}

fn card_block(block: serde_json::Value) -> ModelRuntimeConfig {
    let mut config = ModelRuntimeConfig::default();
    config
        .runtime_data
        .insert(DISAGG_SPEC_DECODE.to_string(), block);
    config
}

fn router(provider: Arc<TestEndpointProvider>) -> Arc<PrefillRouter> {
    let (_activation_tx, activation_rx) = oneshot::channel();
    PrefillRouter::new(
        activation_rx,
        provider,
        RouterMode::KV,
        16,
        None,
        None,
        None,
        SessionAffinityMode::Hard,
        "target".to_string(),
        "session-order".to_string(),
        LoadThresholdHandle::new(Default::default()),
        CancellationToken::new(),
    )
}

const PAIRED_DECODER: u64 = 101;
const UNPAIRED_DECODER: u64 = 102;
const DRAFT_PREFILL_URL: &str = "http://192.0.2.7:18481";

/// The cards of one test. Each value is the `disagg_spec_decode` block of a card.
struct Cards {
    adapter: serde_json::Value,
    draft_prefill: serde_json::Value,
    paired_decoder: serde_json::Value,
}

impl Default for Cards {
    fn default() -> Self {
        Self {
            adapter: json!({"version": 1, "pairing": "pair-a", "sessions": 1}),
            draft_prefill: json!({"version": 1, "url": DRAFT_PREFILL_URL}),
            paired_decoder: json!({"version": 1, "order": "session", "pairing": "pair-a"}),
        }
    }
}

type CardSender = watch::Sender<HashMap<u64, ModelRuntimeConfig>>;

/// One target model with the session order: a prefill worker, a decoder of the pair of the
/// adapter and a decoder of a different pair. One draft model: an adapter and a draft prefill
/// worker.
struct Rig {
    target_router: Arc<PrefillRouter>,
    prefill_worker: Arc<MockWorker>,
    adapter: Arc<MockWorker>,
    adapter_id: u64,
    decode: Arc<RecordingDecode>,
    prefill_params: serde_json::Value,
    descriptor: serde_json::Value,
    /// The cards of the target decoders. A test can change them.
    decoder_cards: CardSender,
    // The cards and the live workers stay for the full test.
    _cards: Vec<CardSender>,
    _workers: Vec<(Endpoint, Client, u64)>,
    _distributed: DistributedRuntime,
}

impl Rig {
    async fn new(cards: Cards) -> Self {
        let distributed = DistributedRuntime::new(
            Runtime::from_current().unwrap(),
            DistributedConfig::process_local(),
        )
        .await
        .unwrap();
        let provider = Arc::new(TestEndpointProvider::default());

        // One live worker for each endpoint: target prefill, adapter and draft prefill.
        let mut workers = Vec::new();
        for component in ["prefill", "adapter", "draft-prefill"] {
            let endpoint = distributed
                .namespace("session-order")
                .unwrap()
                .component(component)
                .unwrap()
                .endpoint("generate");
            let client = endpoint.client().await.unwrap();
            endpoint.register_endpoint_instance().await.unwrap();
            let worker_id = client.wait_for_instances().await.unwrap()[0].id();
            workers.push((endpoint, client, worker_id));
        }
        let binding = |index: usize, dispatch: Option<Arc<MockWorker>>| {
            let (endpoint, client, _) = workers[index].clone();
            let distributed = distributed.clone();
            async move {
                let load_context = RoutingLoadContext::start(
                    client.clone(),
                    RouterLoadSource::Prefill,
                    LoadThresholdHandle::new(Default::default()),
                    &distributed.child_token(),
                    None,
                )
                .await
                .unwrap();
                let host = RoutingHost::builder(client, RouterMode::RoundRobin)
                    .load_context(load_context)
                    .dispatch(dispatch.map(|dispatch| dispatch as crate::LlmDispatch))
                    .build()
                    .await
                    .unwrap();
                Arc::new(PrefillBinding {
                    target_id: WorkerSetTargetId::Legacy(endpoint.id()),
                    endpoint_id: endpoint.id(),
                    router: Arc::new(host),
                    prefill_router_mode: RouterMode::RoundRobin,
                    encoder_result_requires_prefill: false,
                    owns_request_classifier: false,
                })
            }
        };
        // The cards of the adapter, of the draft prefill worker and of the target decoders.
        let (adapter_endpoint, _, adapter_id) = workers[1].clone();
        let (draft_prefill_endpoint, _, draft_prefill_id) = workers[2].clone();
        let (adapter_sender, adapter_cards) =
            watch::channel(HashMap::from([(adapter_id, card_block(cards.adapter))]));
        let (draft_prefill_sender, draft_prefill_cards) = watch::channel(HashMap::from([(
            draft_prefill_id,
            card_block(cards.draft_prefill),
        )]));
        provider.configs.lock().extend([
            (adapter_endpoint.id(), adapter_cards),
            (draft_prefill_endpoint.id(), draft_prefill_cards),
        ]);
        let (decoder_sender, decoder_cards) = watch::channel(HashMap::from([
            (PAIRED_DECODER, card_block(cards.paired_decoder)),
            (
                UNPAIRED_DECODER,
                card_block(json!({"version": 1, "order": "session", "pairing": "pair-b"})),
            ),
        ]));

        let prefill_params = json!({"remote_block_ids": [1, 2]});
        let descriptor = json!({
            "request_id": 41,
            "prefilled_relay": "adapter:9000",
            "draft_api": "adapter:49120",
        });
        let prefill_worker = MockWorker::new(prefill_params.clone(), false);
        let adapter = MockWorker::new(
            json!({"disagg_spec_decode": {"version": 1, "descriptor": descriptor}}),
            true,
        );

        let draft_prefill_router = router(provider.clone());
        draft_prefill_router.set_test_binding(Some(binding(2, None).await));
        let draft_model = DraftModel(DraftModelPools {
            adapters: adapter_endpoint,
            prefill: Some(draft_prefill_router),
        });
        let target_router = router(provider);
        target_router.set_test_binding(Some(binding(0, Some(prefill_worker.clone())).await));
        let mut session_order = SessionOrder::new(
            "draft".to_string(),
            Arc::new(draft_model),
            decoder_cards,
            4096,
        );
        session_order.dispatch = Some(adapter.clone() as crate::LlmDispatch);
        target_router.set_session_order(session_order);

        Self {
            target_router,
            prefill_worker,
            adapter,
            adapter_id,
            decode: Arc::new(RecordingDecode::default()),
            prefill_params,
            descriptor,
            decoder_cards: decoder_sender,
            _cards: vec![adapter_sender, draft_prefill_sender],
            _workers: workers,
            _distributed: distributed,
        }
    }

    /// Send one client request through the target router.
    fn send(
        &self,
        request: PreprocessedRequest,
    ) -> tokio::task::JoinHandle<Result<ManyOut<Annotated<LLMEngineOutput>>, Error>> {
        let (target_router, decode) = (self.target_router.clone(), self.decode.clone());
        tokio::spawn(async move { target_router.generate(SingleIn::new(request), decode).await })
    }

    /// Wait until the prefill leg and the adapter request are open at the same time.
    async fn legs_are_open(&self) {
        within(async {
            while self.prefill_worker.requests.lock().is_empty()
                || self.adapter.requests.lock().is_empty()
            {
                tokio::task::yield_now().await;
            }
        })
        .await;
    }
}

/// The result of the future. The test fails when the future is not complete in 5 s.
async fn within<T>(future: impl Future<Output = T>) -> T {
    tokio::time::timeout(std::time::Duration::from_secs(5), future)
        .await
        .expect("the step is not complete in 5 s")
}

#[tokio::test]
async fn session_order_sends_decode_after_prefill_result_and_adapter_first_frame() {
    let rig = Rig::new(Cards::default()).await;
    let (prefill_worker, adapter, decode) = (&rig.prefill_worker, &rig.adapter, &rig.decode);
    let mut task = rig.send(inference_request());

    rig.legs_are_open().await;
    // The prefill result alone does not start the decode request.
    prefill_worker.gate.notify_one();
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(100), &mut task)
            .await
            .is_err()
    );
    assert!(decode.requests.lock().is_empty());
    adapter.gate.notify_one();
    let mut response = within(task).await.unwrap().unwrap();

    assert_eq!(adapter.requests.lock().len(), 1);
    let (adapter_request, adapter_instance, adapter_context) = adapter.requests.lock()[0].clone();
    assert_eq!(adapter_instance, Some(rig.adapter_id));
    assert_eq!(
        adapter_request.extra_args,
        Some(json!({"disagg_spec_decode": {
            "version": 1,
            "draft_prefill_url": DRAFT_PREFILL_URL,
        }}))
    );
    let seed = adapter_request.sampling_options.seed.unwrap();
    assert!((0..=i64::from(i32::MAX)).contains(&seed));
    assert_eq!(adapter_request.stop_conditions.max_tokens, Some(4093));

    let decode_request = decode.requests.lock()[0].clone();
    assert_eq!(
        decode_request.extra_args,
        Some(json!({"disagg_spec_decode": {"version": 1, "descriptor": rig.descriptor}}))
    );
    assert_eq!(
        decode_request.prefill_result.unwrap().disaggregated_params,
        rig.prefill_params
    );
    assert_eq!(
        decode_request.routing.unwrap().allowed_worker_ids,
        Some(HashSet::from([PAIRED_DECODER]))
    );
    assert_eq!(decode_request.sampling_options.seed, Some(seed));
    assert_eq!(decode_request.stop_conditions.max_tokens, Some(4093));

    // The client gets only the decode stream. The end of that stream stops the adapter request.
    let output = response.next().await.unwrap().data.unwrap();
    assert_eq!(output.token_ids, vec![7]);
    assert!(!adapter_context.is_stopped());
    assert!(response.next().await.is_none());
    assert!(adapter_context.is_stopped());
}

/// The adapter refuses the session after the prefill leg completed its transfer. Return the
/// error of the client request.
async fn refuse_after_prefill(rig: &Rig) -> Error {
    *rig.adapter.failure.lock() = Some(
        DynamoError::builder()
            .class(ErrorClass::InvalidArgument)
            .message("the draft decoder refused the session")
            .build(),
    );
    let mut task = rig.send(inference_request());
    rig.legs_are_open().await;
    rig.prefill_worker.gate.notify_one();
    // The prefill leg completes: the blocks of the transfer wait for a decoder.
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(100), &mut task)
            .await
            .is_err()
    );
    rig.adapter.gate.notify_one();
    match within(task).await.unwrap() {
        Ok(_) => panic!("the request must fail"),
        Err(error) => error,
    }
}

#[tokio::test]
async fn adapter_failure_after_prefill_sends_only_a_release_request() {
    let rig = Rig::new(Cards {
        paired_decoder: json!({
            "version": 1, "order": "session", "pairing": "pair-a", "release_only": true,
        }),
        ..Cards::default()
    })
    .await;
    let error = refuse_after_prefill(&rig).await;
    assert!(
        format!("{error:#}").contains("refused the session"),
        "{error:#}"
    );

    // The release request is the only request to a decoder. It has the result of the
    // transfer and no descriptor.
    within(async {
        while rig.decode.requests.lock().is_empty() {
            tokio::task::yield_now().await;
        }
    })
    .await;
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    assert_eq!(rig.decode.requests.lock().len(), 1);
    let release = rig.decode.requests.lock()[0].clone();
    assert_eq!(
        release.extra_args,
        Some(json!({"disagg_spec_decode": {"version": 1, "release_only": true}}))
    );
    assert_eq!(
        release.prefill_result.unwrap().disaggregated_params,
        rig.prefill_params
    );
    assert!(release.staged_kv_cleanup);
    assert_eq!(release.stop_conditions.max_tokens, Some(1));
    assert_eq!(
        release.routing.unwrap().allowed_worker_ids,
        Some(HashSet::from([PAIRED_DECODER]))
    );
    // The decode backend ends a stopped request when its transfer completed.
    assert_eq!(*rig.decode.stopped.lock(), vec![true]);
}

#[tokio::test]
async fn adapter_failure_after_prefill_sends_nothing_to_a_decoder_that_cannot_release() {
    let rig = Rig::new(Cards::default()).await;
    refuse_after_prefill(&rig).await;
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    assert!(rig.decode.requests.lock().is_empty());
}

/// Wait for the one release request and return it.
async fn release_request(rig: &Rig) -> PreprocessedRequest {
    within(async {
        while rig.decode.requests.lock().is_empty() {
            tokio::task::yield_now().await;
        }
    })
    .await;
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    assert_eq!(rig.decode.requests.lock().len(), 1);
    let release = rig.decode.requests.lock()[0].clone();
    assert_eq!(
        release.extra_args,
        Some(json!({"disagg_spec_decode": {"version": 1, "release_only": true}}))
    );
    assert_eq!(release.stop_conditions.max_tokens, Some(1));
    assert_eq!(*rig.decode.stopped.lock(), vec![true]);
    release
}

/// Give the decoder of the different pair the release capability.
fn other_pair_can_release(rig: &Rig) {
    rig.decoder_cards.send_modify(|cards| {
        let block =
            json!({"version": 1, "order": "session", "pairing": "pair-b", "release_only": true});
        cards.insert(UNPAIRED_DECODER, card_block(block));
    });
}

/// A release has no draft session, thus a decoder of a different pair can do it.
#[tokio::test]
async fn release_request_goes_to_a_decoder_of_a_different_pair() {
    let rig = Rig::new(Cards::default()).await;
    other_pair_can_release(&rig);
    refuse_after_prefill(&rig).await;
    let release = release_request(&rig).await;
    assert_eq!(
        release.routing.unwrap().allowed_worker_ids,
        Some(HashSet::from([UNPAIRED_DECODER]))
    );
}

/// The adapter refuses the session while the prefill leg is in progress. The prefill worker
/// does not permit a stop at any time, thus the prefill leg completes, and its transfer gets
/// a release request.
#[tokio::test]
async fn adapter_failure_during_prefill_waits_for_the_prefill_leg_and_sends_a_release() {
    let rig = Rig::new(Cards {
        paired_decoder: json!({
            "version": 1, "order": "session", "pairing": "pair-a", "release_only": true,
        }),
        ..Cards::default()
    })
    .await;
    *rig.adapter.failure.lock() = Some(
        DynamoError::builder()
            .class(ErrorClass::InvalidArgument)
            .message("the draft decoder refused the session")
            .build(),
    );
    let mut task = rig.send(inference_request());
    rig.legs_are_open().await;
    let (_, _, prefill_context) = rig.prefill_worker.requests.lock()[0].clone();
    rig.adapter.gate.notify_one();
    // The request does not fail before the prefill leg ends, and the prefill leg has no stop.
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(100), &mut task)
            .await
            .is_err()
    );
    assert!(!prefill_context.is_stopped());
    assert!(rig.decode.requests.lock().is_empty());

    rig.prefill_worker.gate.notify_one();
    let error = match within(task).await.unwrap() {
        Ok(_) => panic!("the request must fail"),
        Err(error) => error,
    };
    // The error of the client request is the error of the adapter.
    assert!(
        format!("{error:#}").contains("refused the session"),
        "{error:#}"
    );
    let release = release_request(&rig).await;
    assert_eq!(
        release.prefill_result.unwrap().disaggregated_params,
        rig.prefill_params
    );
}

/// The adapter has no free session and says so with the class of a full worker. The session
/// order sends the adapter request one time: the adapter does each new try.
#[tokio::test]
async fn refusal_of_a_full_adapter_fails_the_request_after_one_try() {
    let rig = Rig::new(Cards::default()).await;
    *rig.adapter.failure.lock() = Some(
        DynamoError::builder()
            .class(ErrorClass::CapacityExhausted)
            .message("the draft decoder has no free session")
            .build(),
    );
    let task = rig.send(inference_request());
    rig.legs_are_open().await;
    rig.adapter.gate.notify_one();
    rig.prefill_worker.gate.notify_one();
    let error = match within(task).await.unwrap() {
        Ok(_) => panic!("the request must fail"),
        Err(error) => error,
    };
    assert!(
        format!("{error:#}").contains("no free session"),
        "{error:#}"
    );
    assert_eq!(rig.adapter.requests.lock().len(), 1);
    // The client gets the overload status: the class comes from the adapter, not from text.
    assert!(
        dynamo_runtime::error::request_was_rejected(error.as_ref()),
        "{error:#}"
    );
}

#[tokio::test]
async fn session_order_fails_early_without_the_url_of_a_draft_prefill_server() {
    let rig = Rig::new(Cards {
        draft_prefill: json!({"version": 1}),
        ..Cards::default()
    })
    .await;
    let error = match within(rig.send(inference_request())).await.unwrap() {
        Ok(_) => panic!("the request must fail"),
        Err(error) => error,
    };
    assert!(
        format!("{error:#}").contains("no draft prefill server with a URL"),
        "{error:#}"
    );
    // No leg started.
    assert!(rig.prefill_worker.requests.lock().is_empty());
    assert!(rig.adapter.requests.lock().is_empty());
    assert!(rig.decode.requests.lock().is_empty());
}

/// The decode request ends with an error. The session order then stops the adapter request,
/// and the adapter closes the draft session.
#[tokio::test]
async fn decode_error_stops_the_adapter_request() {
    for failure in [DecodeFailure::InStream, DecodeFailure::AtStart] {
        let rig = Rig::new(Cards::default()).await;
        *rig.decode.failure.lock() = Some(failure);
        let task = rig.send(inference_request());
        rig.legs_are_open().await;
        let (_, _, adapter_context) = rig.adapter.requests.lock()[0].clone();
        rig.prefill_worker.gate.notify_one();
        rig.adapter.gate.notify_one();
        match within(task).await.unwrap() {
            Ok(mut response) => {
                // The session is open while the client reads the stream.
                assert!(!adapter_context.is_stopped(), "{failure:?}");
                assert!(response.next().await.unwrap().err().is_some());
                assert!(response.next().await.is_none());
            }
            Err(error) => {
                assert!(
                    format!("{error:#}").contains("refused the request"),
                    "{error:#}"
                );
            }
        }
        assert_eq!(rig.decode.requests.lock().len(), 1, "{failure:?}");
        assert!(adapter_context.is_stopped(), "{failure:?}");
    }
}

fn restricted_request(decoders: &[u64]) -> PreprocessedRequest {
    let mut request = inference_request();
    request.routing_mut().allowed_worker_ids = Some(decoders.iter().copied().collect());
    request
}

#[tokio::test]
async fn request_restricted_to_a_different_pair_fails_before_a_leg_starts() {
    let rig = Rig::new(Cards::default()).await;
    // The two sets are disjoint: the request permits only a decoder of a different pair.
    let task = rig.send(restricted_request(&[UNPAIRED_DECODER]));
    let error = match within(task).await.unwrap() {
        Ok(_) => panic!("the request must fail"),
        Err(error) => error,
    };
    assert!(
        format!("{error:#}").contains("permits no target decoder"),
        "{error:#}"
    );
    assert!(rig.prefill_worker.requests.lock().is_empty());
    assert!(rig.adapter.requests.lock().is_empty());
    assert!(rig.decode.requests.lock().is_empty());
}

#[tokio::test]
async fn decode_request_keeps_the_restriction_of_the_request() {
    const ABSENT_DECODER: u64 = 999;
    let rig = Rig::new(Cards::default()).await;
    let task = rig.send(restricted_request(&[PAIRED_DECODER, ABSENT_DECODER]));
    rig.legs_are_open().await;
    rig.prefill_worker.gate.notify_one();
    rig.adapter.gate.notify_one();
    let _response = within(task).await.unwrap().unwrap();
    // The pairing does not add a decoder, and the restriction does not add a pair.
    let decode_request = rig.decode.requests.lock()[0].clone();
    assert_eq!(
        decode_request.routing.unwrap().allowed_worker_ids,
        Some(HashSet::from([PAIRED_DECODER]))
    );
}

#[tokio::test]
async fn decode_request_fails_when_no_permitted_decoder_is_in_the_pair() {
    let rig = Rig::new(Cards::default()).await;
    let task = rig.send(restricted_request(&[PAIRED_DECODER]));
    rig.legs_are_open().await;
    // The permitted decoder leaves the pair after the session opened. A different decoder
    // comes into the pair: the request does not permit it.
    rig.decoder_cards.send_modify(|cards| {
        let block = json!({"version": 1, "order": "session", "pairing": "pair-a"});
        cards.insert(UNPAIRED_DECODER, card_block(block));
        cards.remove(&PAIRED_DECODER);
    });
    rig.prefill_worker.gate.notify_one();
    rig.adapter.gate.notify_one();
    let error = match within(task).await.unwrap() {
        Ok(_) => panic!("the request must fail"),
        Err(error) => error,
    };
    assert!(
        format!("{error:#}").contains("permits no target decoder"),
        "{error:#}"
    );
    assert!(rig.decode.requests.lock().is_empty());
}

/// The pair of the adapter has no decoder when the two legs are complete. The decode request
/// cannot start, and the completed transfer gets a release request.
#[tokio::test]
async fn decode_request_without_a_decoder_of_the_pair_releases_the_transfer() {
    let rig = Rig::new(Cards::default()).await;
    let task = rig.send(inference_request());
    rig.legs_are_open().await;
    other_pair_can_release(&rig);
    rig.decoder_cards.send_modify(|cards| {
        cards.remove(&PAIRED_DECODER);
    });
    rig.prefill_worker.gate.notify_one();
    rig.adapter.gate.notify_one();
    let error = match within(task).await.unwrap() {
        Ok(_) => panic!("the request must fail"),
        Err(error) => error,
    };
    assert!(
        format!("{error:#}").contains("permits no target decoder"),
        "{error:#}"
    );
    let release = release_request(&rig).await;
    assert_eq!(
        release.routing.unwrap().allowed_worker_ids,
        Some(HashSet::from([UNPAIRED_DECODER]))
    );
    assert_eq!(
        release.prefill_result.unwrap().disaggregated_params,
        rig.prefill_params
    );
}

#[test]
fn session_order_needs_the_kv_router_mode() {
    use crate::prefill_router::check_session_order_router_mode;
    assert!(check_session_order_router_mode(RouterMode::KV).is_ok());
    for router_mode in [
        RouterMode::RoundRobin,
        RouterMode::Random,
        RouterMode::LeastLoaded,
        RouterMode::Direct,
    ] {
        let error = check_session_order_router_mode(router_mode).unwrap_err();
        assert!(error.to_string().contains("KV router mode"), "{error}");
    }
}

fn salted_request(salt: &str) -> PreprocessedRequest {
    let mut request = inference_request();
    request.routing_mut().cache_namespace = Some(salt.to_string());
    request
}

#[tokio::test]
async fn request_with_a_cache_salt_fails_when_the_draft_side_mixes_salts() {
    let rig = Rig::new(Cards::default()).await;
    let error = match within(rig.send(salted_request("tenant-a"))).await.unwrap() {
        Ok(_) => panic!("the request must fail"),
        Err(error) => error,
    };
    let error = error.downcast_ref::<DynamoError>().unwrap();
    assert_eq!(error.class(), ErrorClass::InvalidRequest);
    assert!(
        error.public_message().unwrap().contains("nvext.cache_salt"),
        "{error}"
    );
    // No leg started.
    assert!(rig.prefill_worker.requests.lock().is_empty());
    assert!(rig.adapter.requests.lock().is_empty());

    // A request without a salt uses the same adapter.
    let _task = rig.send(inference_request());
    rig.legs_are_open().await;
}

#[tokio::test]
async fn request_with_a_cache_salt_uses_an_adapter_that_keeps_salts_apart() {
    let rig = Rig::new(Cards {
        adapter: json!({"version": 1, "pairing": "pair-a", "sessions": 1, "cache_salt": true}),
        ..Cards::default()
    })
    .await;
    let _task = rig.send(salted_request("tenant-a"));
    rig.legs_are_open().await;
    // The adapter gets the salt with the request and sends it to the draft decoder.
    let (adapter_request, _, _) = rig.adapter.requests.lock()[0].clone();
    assert_eq!(
        adapter_request.routing.unwrap().cache_namespace.as_deref(),
        Some("tenant-a")
    );
}

/// Two requests have the same tokens and different cache salts. The choice of the draft
/// prefill server and its record in the predicted cache state use the salt: the prefix of
/// one salt is not a hit for the other salt.
#[tokio::test]
async fn draft_prefill_choice_keeps_two_cache_salts_apart() {
    let distributed = DistributedRuntime::new(
        Runtime::from_current().unwrap(),
        DistributedConfig::process_local(),
    )
    .await
    .unwrap();
    let endpoint = distributed
        .namespace("session-order-salt")
        .unwrap()
        .component("draft-prefill")
        .unwrap()
        .endpoint("generate");
    let client = endpoint.client().await.unwrap();
    // The selection gives only a worker whose card has the URL of its server.
    let card = || card_block(json!({"version": 1, "url": DRAFT_PREFILL_URL}));
    let (_cards, cards) = watch::channel(HashMap::from([(7, card()), (8, card())]));
    let provider = Arc::new(TestEndpointProvider::default());
    provider.configs.lock().insert(endpoint.id(), cards.clone());
    let config = KvRouterConfig {
        router_temperature: 0.0,
        use_kv_events: false,
        skip_initial_worker_wait: true,
        ..Default::default()
    };
    let chooser = Arc::new(
        KvRouter::new_with_worker_role(
            endpoint.clone(),
            client.clone(),
            cards,
            None,
            16,
            crate::SelectionPolicySource::Registry,
            Some(config),
            None,
            Some(WorkerType::Prefill),
            "prefill",
            Some("session-order-salt".to_string()),
            0,
            None,
            None,
        )
        .await
        .unwrap(),
    );
    let host = RoutingHost::builder(client, RouterMode::KV)
        .kv_router(chooser.clone())
        .build()
        .await
        .unwrap();
    let draft_prefill = router(provider);
    draft_prefill.set_test_binding(Some(Arc::new(PrefillBinding {
        target_id: WorkerSetTargetId::Legacy(endpoint.id()),
        endpoint_id: endpoint.id(),
        router: Arc::new(host),
        prefill_router_mode: RouterMode::KV,
        encoder_result_requires_prefill: false,
        owns_request_classifier: false,
    })));

    // Four blocks of 16 tokens.
    let tokens: Vec<u32> = (0..64).collect();
    let selection = draft_prefill
        .select_draft_prefill("request-a", &tokens, Some("tenant-a"))
        .await
        .unwrap();
    let first = selection.reservation.worker();
    let hits = |worker, salt: Option<&'static str>| {
        let (chooser, tokens) = (chooser.clone(), tokens.clone());
        async move {
            chooser
                .get_overlap_blocks(&tokens, None, worker, None, salt)
                .await
                .unwrap()
        }
    };
    assert_eq!(hits(first, Some("tenant-a")).await, 4);
    assert_eq!(hits(first, Some("tenant-b")).await, 0);
    assert_eq!(hits(first, None).await, 0);

    // The second salt has its own record.
    let selection = draft_prefill
        .select_draft_prefill("request-b", &tokens, Some("tenant-b"))
        .await
        .unwrap();
    let second = selection.reservation.worker();
    assert_eq!(hits(second, Some("tenant-b")).await, 4);
    assert_eq!(hits(second, None).await, 0);
    // The record of the first salt did not change.
    assert_eq!(hits(first, Some("tenant-a")).await, 4);
}
