// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::prefill_router::provider::TestEndpointProvider;
use dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig;
use dynamo_runtime::{
    DistributedRuntime, Runtime,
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
    /// The number of requests that get the refusal of a full draft decoder as their first frame.
    refusals: std::sync::atomic::AtomicUsize,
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
            refusals: std::sync::atomic::AtomicUsize::new(0),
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
        let request_context = context.clone();
        let refuse = self
            .refusals
            .fetch_update(
                std::sync::atomic::Ordering::SeqCst,
                std::sync::atomic::Ordering::SeqCst,
                |count| count.checked_sub(1),
            )
            .is_ok();
        let stream = async_stream::stream! {
            if refuse {
                yield Annotated {
                    data: None,
                    id: None,
                    event: Some("error".to_string()),
                    comment: None,
                    error: Some(
                        DynamoError::builder()
                            .class(ErrorClass::CapacityExhausted)
                            .message("the draft decoder is full")
                            .build(),
                    ),
                };
                return;
            }
            gate.notified().await;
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
        self.requests.lock().push(request);
        let output = Annotated::from_data(LLMEngineOutput {
            token_ids: vec![7],
            finish_reason: Some(FinishReason::Stop),
            ..Default::default()
        });
        Ok(ResponseStream::new(
            Box::pin(stream::once(async move { output })),
            context.context(),
        ))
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

#[tokio::test]
async fn session_order_sends_decode_after_prefill_result_and_adapter_first_frame() {
    const PAIRED_DECODER: u64 = 101;
    const UNPAIRED_DECODER: u64 = 102;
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
            })
        }
    };
    // The cards of the adapter and of the draft prefill worker.
    let (adapter_endpoint, _, adapter_id) = workers[1].clone();
    let (draft_prefill_endpoint, _, draft_prefill_id) = workers[2].clone();
    let (_adapter_cards, adapter_cards) = watch::channel(HashMap::from([(
        adapter_id,
        card_block(json!({"version": 1, "pairing": "pair-a", "sessions": 1})),
    )]));
    let (_draft_prefill_cards, draft_prefill_cards) = watch::channel(HashMap::from([(
        draft_prefill_id,
        card_block(json!({"version": 1, "url": "http://192.0.2.7:18481"})),
    )]));
    provider.configs.lock().extend([
        (adapter_endpoint.id(), adapter_cards),
        (draft_prefill_endpoint.id(), draft_prefill_cards),
    ]);
    let (_decoder_cards, decoder_cards) = watch::channel(HashMap::from([
        (
            PAIRED_DECODER,
            card_block(json!({"version": 1, "order": "session", "pairing": "pair-a"})),
        ),
        (
            UNPAIRED_DECODER,
            card_block(json!({"version": 1, "order": "session", "pairing": "pair-b"})),
        ),
    ]));

    let prefill_params = json!({"remote_block_ids": [1, 2]});
    let descriptor = json!({
        "request_id": 41,
        "prompt_sha256": "00ff",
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
    *provider.draft_pools.lock() = Some(DraftModelPools {
        adapters: adapter_endpoint,
        prefill: Some(draft_prefill_router),
    });
    let target_router = router(provider);
    target_router.set_test_binding(Some(binding(0, Some(prefill_worker.clone())).await));
    let mut session_order = SessionOrder::new("draft".to_string(), decoder_cards, 4096);
    // The draft decoder is full for the first try: the first frame is a refusal.
    adapter
        .refusals
        .store(1, std::sync::atomic::Ordering::SeqCst);
    session_order.dispatch = Some(adapter.clone() as crate::LlmDispatch);
    target_router.set_session_order(session_order);

    let decode = Arc::new(RecordingDecode::default());
    let mut task = tokio::spawn({
        let (target_router, decode) = (target_router.clone(), decode.clone());
        async move {
            target_router
                .generate(SingleIn::new(inference_request()), decode)
                .await
        }
    });

    // The prefill leg and the adapter request are open at the same time.
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while prefill_worker.requests.lock().is_empty() || adapter.requests.lock().is_empty() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    // The prefill result alone does not start the decode request.
    prefill_worker.gate.notify_one();
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(100), &mut task)
            .await
            .is_err()
    );
    assert!(decode.requests.lock().is_empty());
    adapter.gate.notify_one();
    let mut response = tokio::time::timeout(std::time::Duration::from_secs(5), task)
        .await
        .unwrap()
        .unwrap()
        .unwrap();

    // The adapter refused the first try. The session order sent the request again.
    assert_eq!(adapter.requests.lock().len(), 2);
    let (adapter_request, adapter_instance, adapter_context) = adapter.requests.lock()[1].clone();
    assert_eq!(adapter_instance, Some(adapter_id));
    assert_eq!(
        adapter_request.extra_args,
        Some(json!({"disagg_spec_decode": {
            "version": 1,
            "draft_prefill_url": "http://192.0.2.7:18481",
        }}))
    );
    let seed = adapter_request.sampling_options.seed.unwrap();
    assert!((0..=i64::from(i32::MAX)).contains(&seed));
    assert_eq!(adapter_request.stop_conditions.max_tokens, Some(4093));

    let decode_request = decode.requests.lock()[0].clone();
    assert_eq!(
        decode_request.extra_args,
        Some(json!({"disagg_spec_decode": {"version": 1, "descriptor": descriptor}}))
    );
    assert_eq!(
        decode_request.prefill_result.unwrap().disaggregated_params,
        prefill_params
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

#[test]
fn is_full_finds_the_refusal_of_a_full_draft_decoder() {
    use crate::prefill_router::session_order::is_full;
    let class = DynamoError::builder()
        .class(ErrorClass::CapacityExhausted)
        .message("busy")
        .build();
    assert!(is_full(&class));
    for text in [
        "the draft decoder has no free session: draft session capacity is occupied",
        "the draft session connection failed: Connection reset by peer (os error 104)",
    ] {
        assert!(is_full(&DynamoError::msg(text)));
    }
    assert!(!is_full(&DynamoError::msg(
        "the draft decoder refused the session: bad request"
    )));
}
