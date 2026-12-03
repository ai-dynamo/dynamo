// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod automatic;

use super::*;
use dynamo_kv_events::event::{KvCacheEvent, KvCacheEventData, RouterEvent};
use dynamo_kv_events::residency::StorageTier;
use dynamo_kv_hashing::{
    multimodal::{
        BlockExtraInfo, BlockMmObjectInfo, mark_mm_hash_for_extra_key, pad_value_for_mm_hash,
    },
    routing::{BlockHashOptions, compute_block_hash_for_seq},
};
use dynamo_kv_indexer::host::RoutingDecisionHashes;
use dynamo_kv_indexer::testing::flush;
use dynamo_kv_router::plugins::request_classifier::{
    ClassifyEvent, ClassifyRequest, RequestClassifier, RequestClassifierError, WorkerCandidates,
};
use dynamo_router_protocol::worker::WorkerWithDpRank;
use dynamo_state_sync::indexer::{Indexer, test_util::store_event};
use dynamo_worker_selection::host::{ConditionalDisaggDecisionInput, ConditionalDisaggPolicy};

#[derive(Clone, Copy)]
enum Media<'a> {
    Text,
    UuidOnly,
    NativeWithoutRouting,
    Blocks(&'a [usize]),
    Pads(&'a [(usize, usize)]),
    RepeatedImage { transferred: usize },
    Mixed,
    Grouped,
    Marked { valid: bool },
    PaddedTail,
    PromptLogprobs,
}

fn request_with_media(media: Media<'_>, seed: u32) -> PreprocessedRequest {
    let media_layout = match media {
        Media::RepeatedImage { .. } | Media::Mixed => Media::Pads(&[(1, 3), (17, 20)]),
        Media::Grouped | Media::Marked { .. } | Media::PromptLogprobs => Media::Pads(&[(1, 3)]),
        Media::PaddedTail => Media::Pads(&[(45, 49)]),
        layout => layout,
    };
    let mut request = inference_request();
    let mut tokens: Vec<u32> = (seed..seed + 64).collect();
    request.token_ids = Arc::new(tokens.clone());
    let mut blocks = vec![None; 4];
    let count = match media_layout {
        Media::Text => {
            Arc::make_mut(&mut request.token_ids)[0] = pad_value_for_mm_hash(200);
            return request;
        }
        Media::UuidOnly => {
            request.multi_modal_uuids = Some(HashMap::from([(
                "image".into(),
                vec![Some("worker-cached-image".into())],
            )]));
            return request;
        }
        Media::NativeWithoutRouting => {
            request.extra_args = Some(serde_json::json!({
                "vllm_tito": {"features": {"mm_hashes": {"image": ["hash"]}}}
            }));
            return request;
        }
        Media::Blocks(positions) => {
            for (identity, &position) in positions.iter().enumerate() {
                blocks[position] = Some(BlockExtraInfo {
                    mm_objects: vec![BlockMmObjectInfo {
                        mm_hash: identity as u64,
                        offsets: vec![],
                    }],
                });
            }
            positions.len()
        }
        Media::Pads(spans) => {
            blocks.clear();
            let mut hashes = Vec::new();
            for (index, &(start, end)) in spans.iter().enumerate() {
                let hash = 200 + index as u64;
                hashes.push(format!("{hash:016x}"));
                tokens[start..end].fill(pad_value_for_mm_hash(hash));
            }
            request.extra_args = Some(serde_json::json!({"mm_hashes": hashes}));
            spans.len()
        }
        _ => unreachable!("special cases have a concrete media layout"),
    };
    request.mm_routing_info = Some(MmRoutingInfo {
        routing_token_ids: tokens,
        block_mm_infos: blocks,
        expanded_prompt_len: 64,
    });
    request.multi_modal_data = Some(HashMap::from([(
        "image_url".to_string(),
        (0..count)
            .map(|index| MultimodalData::RawUrl(format!("https://example.org/image-{index}.png")))
            .collect(),
    )]));
    let routing = request.mm_routing_info.as_mut().unwrap();
    let hash = || format!("{:016x}{}", 200, "1".repeat(48));
    match media {
        Media::RepeatedImage { transferred } => {
            routing.routing_token_ids[17..20].fill(pad_value_for_mm_hash(200));
            let hash = hash();
            let specs =
                vec![serde_json::json!({"field_name": "__pickled_kwargs_item__"}); transferred];
            request.extra_args = Some(serde_json::json!({
                "mm_hashes_by_modality": {"image": [&hash, &hash]},
                "mm_kwargs_nixl": {"tensor_specs": specs, "mm_hashes": [&hash, &hash]}
            }));
            if transferred == count {
                request.multi_modal_data = None;
            }
        }
        Media::Mixed => {
            routing.routing_token_ids[1..3].copy_from_slice(&request.token_ids[1..3]);
            routing.block_mm_infos = vec![
                Some(BlockExtraInfo {
                    mm_objects: vec![BlockMmObjectInfo {
                        mm_hash: 200,
                        offsets: vec![(1, 3)],
                    }],
                }),
                None,
            ];
            request.extra_args = Some(serde_json::json!({
                "mm_hashes_by_modality": {"image": ["00000000000000c8"], "video": ["00000000000000c9"]}
            }));
        }
        Media::Grouped => {
            request.extra_args =
                Some(serde_json::json!({"mm_hashes_by_modality": {"image": [hash()]}}));
        }
        Media::Marked { valid } => {
            let marker = if valid {
                mark_mm_hash_for_extra_key(200)
            } else {
                hash()
            };
            request.extra_args = Some(serde_json::json!({"dynamo_mm_routing_hashes": [marker]}));
        }
        Media::PaddedTail => {
            routing.expanded_prompt_len = 49;
            routing.routing_token_ids[49..].fill(0);
        }
        Media::PromptLogprobs => request.output_options.prompt_logprobs = Some(1),
        _ => {}
    }
    request
}

#[tokio::test]
async fn plans_media_bypass_for_the_actual_rank_and_indexed_prefix() {
    let (runtime, host, _) = conditional_test_host(true, None).await;
    let worker = *host.available_worker_ids().iter().next().unwrap();
    let router = active_conditional_router_with(KvRouterConfig {
        conditional_disagg_enabled: true,
        conditional_disagg_media_requires_prefill: true,
        conditional_disagg_eff_isl_ratio_threshold: 2.0,
        ..Default::default()
    });
    assert!(router.decode_routing_host.set(host.clone()).is_ok());

    // The labels are only used for failure output. Request and cache inputs are
    // selected independently, including for the repeated-image cases.
    use Media::*;
    use StorageTier::{Device, Disk, HostPinned};
    let cases = [
        ("text / zero overlap", Text, &[][..], true),
        ("UUID only / unknown", UuidOnly, &[], false),
        ("native media / unknown", NativeWithoutRouting, &[], false),
        (
            "block metadata / fully covered",
            Blocks(&[0]),
            &[(1, Device, 1)],
            true,
        ),
        ("text prefix only", Blocks(&[1]), &[(1, Device, 1)], false),
        ("media / zero overlap", Blocks(&[0]), &[], false),
        (
            "two objects / all covered",
            Blocks(&[0, 1]),
            &[(1, Device, 2)],
            true,
        ),
        (
            "two objects / partially covered",
            Blocks(&[0, 1]),
            &[(1, Device, 1)],
            false,
        ),
        (
            "pad ends on boundary",
            Pads(&[(17, 32)]),
            &[(1, Device, 2)],
            true,
        ),
        (
            "pad spans boundary",
            Pads(&[(17, 33)]),
            &[(1, Device, 2)],
            false,
        ),
        (
            "pad starts on boundary",
            Pads(&[(32, 33)]),
            &[(1, Device, 2)],
            false,
        ),
        (
            "two pad objects",
            Pads(&[(1, 3), (17, 32)]),
            &[(1, Device, 2)],
            true,
        ),
        (
            "second occurrence uncovered",
            RepeatedImage { transferred: 1 },
            &[(1, Device, 1)],
            false,
        ),
        (
            "both occurrences covered",
            RepeatedImage { transferred: 2 },
            &[(1, Device, 2)],
            true,
        ),
        (
            "mixed block metadata and pad",
            Mixed,
            &[(1, Device, 1)],
            false,
        ),
        ("grouped hashes", Grouped, &[(1, Device, 1)], true),
        (
            "valid vLLM marker",
            Marked { valid: true },
            &[(1, Device, 1)],
            true,
        ),
        (
            "invalid vLLM marker",
            Marked { valid: false },
            &[(1, Device, 1)],
            false,
        ),
        (
            "other rank is warm",
            Blocks(&[1]),
            &[(0, Device, 2), (1, Device, 1)],
            false,
        ),
        (
            "host credit rounds up",
            Blocks(&[1]),
            &[(1, Device, 1), (1, HostPinned, 1)],
            false,
        ),
        (
            "disk credit rounds up",
            Blocks(&[1]),
            &[(1, Device, 1), (1, Disk, 2)],
            false,
        ),
        (
            "media in final aligned block",
            Pads(&[(60, 64)]),
            &[(1, Device, 4)],
            false,
        ),
        (
            "media in final padded block",
            PaddedTail,
            &[(1, Device, 4)],
            false,
        ),
        (
            "media with prompt logprobs",
            PromptLogprobs,
            &[(1, Device, 2)],
            false,
        ),
    ];
    let mut mismatches = Vec::new();
    for (index, (name, media, cache, expect_bypass)) in cases.into_iter().enumerate() {
        let mut request = request_with_media(media, 1000 + index as u32 * 64);
        let hints = request.routing_mut();
        hints.decode_worker_id = Some(worker);
        hints.dp_rank = Some(1);
        let (tokens, block_mm_infos) = request.block_mm_routing_info();
        let hashes: Vec<u64> = compute_block_hash_for_seq(
            tokens,
            16,
            BlockHashOptions {
                block_mm_infos,
                ..Default::default()
            },
        )
        .into_iter()
        .map(|hash| hash.0)
        .collect();
        let indexer = host.kv_router().indexer();
        let mut prefix = [0; 2];
        for (event, &(rank, tier, blocks)) in cache.iter().enumerate() {
            let start = prefix[rank as usize];
            let end = start + blocks;
            indexer
                .try_apply_event(store_event(
                    worker,
                    rank,
                    (index * 4 + event + 1) as u64,
                    &hashes[..start],
                    &hashes[start..end],
                    tier,
                ))
                .await
                .unwrap();
            prefix[rank as usize] = end;
            if tier != Device {
                let (Indexer::Single { lower_tier, .. } | Indexer::Concurrent { lower_tier, .. }) =
                    indexer
                else {
                    panic!("fixture requires a local indexer");
                };
                lower_tier
                    .get(tier)
                    .unwrap()
                    .flush_and_wait()
                    .await
                    .unwrap();
            }
        }
        flush(indexer).await;

        let mut request = SingleIn::new(request);
        if cache.iter().any(|&(_, tier, _)| tier != Device) {
            let signals = host
                .preview_kv_route(&request, RequestPhase::Decode)
                .await
                .unwrap()
                .signals;
            assert_eq!(signals.overlap_blocks, 2, "{name}");
        }
        let plan = router
            .plan_conditional_disagg_decode(&mut request, name)
            .await
            .unwrap();
        let bypass = plan.is_some();
        if let Some(decision) = plan {
            assert_eq!(decision.plan.worker().worker_id, worker, "{name}");
            assert_eq!(decision.plan.worker().dp_rank, 1, "{name}");
            decision.plan.abort(None).await;
        }
        if bypass != expect_bypass {
            mismatches.push((name, expect_bypass, bypass));
        }
    }
    assert!(
        mismatches.is_empty(),
        "coverage decisions (case, expected, actual) {mismatches:?}"
    );
    runtime.shutdown();
}

#[tokio::test]
async fn missing_cache_evidence_keeps_media_on_prefill_only_when_enabled() {
    let (runtime, host, _) = conditional_test_host(false, None).await;
    let mut mismatches = Vec::new();
    for (enabled, expect_bypass) in [(false, true), (true, false)] {
        let router = active_conditional_router_with(KvRouterConfig {
            conditional_disagg_enabled: true,
            conditional_disagg_media_requires_prefill: enabled,
            conditional_disagg_eff_isl_ratio_threshold: 2.0,
            ..Default::default()
        });
        assert!(router.decode_routing_host.set(host.clone()).is_ok());
        let mut request = SingleIn::new(request_with_media(Media::Pads(&[(0, 3)]), 25));
        let plan = router
            .plan_conditional_disagg_decode(&mut request, "unknown-cache")
            .await
            .unwrap();
        let bypass = plan.is_some();
        if let Some(decision) = plan {
            decision.plan.abort(None).await;
        }
        if bypass != expect_bypass {
            mismatches.push((enabled, expect_bypass, bypass));
        }
    }
    assert!(
        mismatches.is_empty(),
        "coverage decisions (enabled, expected, actual) {mismatches:?}"
    );
    runtime.shutdown();
}

#[tokio::test]
async fn predicted_overlap_does_not_prove_media_coverage() {
    let (runtime, host, _) = conditional_test_host(true, Some(60.0)).await;
    let worker = *host.available_worker_ids().iter().next().unwrap();
    let mut request = request_with_media(Media::Pads(&[(0, 3)]), 25);
    request.routing_mut().decode_worker_id = Some(worker);
    request.routing_mut().dp_rank = Some(1);
    let mut request = SingleIn::new(request);
    let (tokens, _) = request.block_mm_routing_info();
    let hashes = compute_block_hash_for_seq(tokens, 16, BlockHashOptions::default());
    let indexer = host.kv_router().indexer();
    indexer
        .record_routing_decision_hashes(
            WorkerWithDpRank::new(worker, 1),
            RoutingDecisionHashes::from_local_hashes(hashes),
        )
        .await
        .unwrap();
    flush(indexer).await;
    let preview = host
        .preview_kv_route(&request, RequestPhase::Decode)
        .await
        .unwrap();
    assert!(preview.signals.overlap_blocks > 0);
    let router = active_conditional_router_with(KvRouterConfig {
        conditional_disagg_enabled: true,
        conditional_disagg_media_requires_prefill: true,
        conditional_disagg_eff_isl_ratio_threshold: 2.0,
        ..Default::default()
    });
    assert!(router.decode_routing_host.set(host).is_ok());
    assert!(
        router
            .plan_conditional_disagg_decode(&mut request, "prediction")
            .await
            .unwrap()
            .is_none()
    );
    runtime.shutdown();
}

struct EvictDuringPolicy {
    host: Arc<RoutingHost>,
    worker: WorkerWithDpRank,
}

#[async_trait]
impl ConditionalDisaggPolicy for EvictDuringPolicy {
    fn is_enabled(&self) -> bool {
        true
    }

    async fn should_bypass_remote_prefill(&self, input: ConditionalDisaggDecisionInput) -> bool {
        assert_eq!(input.decode_chosen_cached_tokens, 16);
        self.host
            .kv_router()
            .indexer()
            .try_apply_event(RouterEvent::new(
                self.worker.worker_id,
                KvCacheEvent {
                    event_id: 2,
                    data: KvCacheEventData::Cleared,
                    dp_rank: self.worker.dp_rank,
                },
            ))
            .await
            .unwrap();
        true
    }
}

struct ContinuationClassifier {
    calls: Arc<AtomicUsize>,
    terminal: tokio::sync::mpsc::UnboundedSender<ClassifyEvent>,
}

#[async_trait]
impl RequestClassifier for ContinuationClassifier {
    fn classify(
        &mut self,
        request: ClassifyRequest,
        _: WorkerCandidates<'_>,
    ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        Ok(request)
    }

    async fn on_event(&mut self, event: ClassifyEvent) {
        if matches!(
            event,
            ClassifyEvent::Completed { .. } | ClassifyEvent::Aborted { .. }
        ) {
            self.terminal.send(event).unwrap();
        }
    }
}

async fn active_requests(host: &RoutingHost) -> usize {
    host.kv_router()
        .get_potential_loads(&[], None, None, None, None)
        .await
        .unwrap()
        .iter()
        .map(|load| load.active_requests)
        .sum()
}

struct ContinuationPrefillDispatch {
    decode: Arc<RoutingHost>,
    dispatched: Arc<Mutex<Vec<WorkerWithDpRank>>>,
}

#[async_trait]
impl dynamo_runtime::pipeline::StreamingDispatch<PreprocessedRequest, Annotated<LLMEngineOutput>>
    for ContinuationPrefillDispatch
{
    async fn generate(
        &self,
        request: SingleIn<dynamo_runtime::pipeline::AddressedRequest<PreprocessedRequest>>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
        let (addressed, context) = request.into_parts();
        let (request, _, instance) = addressed.into_parts();
        assert_eq!(request.phase(), RequestPhase::Prefill);
        assert_eq!(request.stop_conditions.max_tokens, Some(1));
        assert_eq!(
            active_requests(&self.decode).await,
            0,
            "previewed decode booking must be released before prefill"
        );
        let selected = WorkerWithDpRank::new(
            instance.unwrap().id(),
            request.routing.as_ref().unwrap().dp_rank.unwrap(),
        );
        self.dispatched.lock().push(selected);
        let output = Annotated::from_data(LLMEngineOutput {
            token_ids: vec![5],
            finish_reason: Some(FinishReason::Length),
            disaggregated_params: Some(Box::new(serde_json::json!({"ctx_request_id": 42}))),
            ..Default::default()
        });
        Ok(ResponseStream::new(
            Box::pin(stream::iter([output])),
            context.context(),
        ))
    }

    async fn generate_bidirectional(
        &self,
        _instance: dynamo_runtime::component::Instance,
        _address: String,
        _input: dynamo_runtime::pipeline::ManyIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
        unreachable!("the routing host dispatches unary requests")
    }
}

struct ContinuationDecode {
    host: Arc<RoutingHost>,
    prefill: WorkerWithDpRank,
    prefill_dispatches: Arc<Mutex<Vec<WorkerWithDpRank>>>,
}

#[async_trait]
impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
    for ContinuationDecode
{
    async fn generate(
        &self,
        request: SingleIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
        assert_eq!(request.phase(), RequestPhase::Decode);
        assert_eq!(self.prefill_dispatches.lock().as_slice(), &[self.prefill]);
        assert_eq!(
            request.routing.as_ref().unwrap().prefill_worker_id,
            Some(self.prefill.worker_id)
        );
        assert!(request.staged_kv_cleanup);
        assert_eq!(
            request
                .prefill_result
                .as_ref()
                .unwrap()
                .disaggregated_params["ctx_request_id"],
            42
        );
        self.host.generate(request).await
    }
}

async fn continuation_prefill_host(
    runtime: dynamo_runtime::Runtime,
    dispatch: ContinuationPrefillDispatch,
) -> (Arc<PrefillBinding>, WorkerWithDpRank) {
    let (router, endpoint_id, worker) = conditional_test_worker(
        runtime,
        crate::worker_type::WorkerType::Prefill,
        false,
        None,
        Arc::new(dispatch),
    )
    .await;
    (
        Arc::new(PrefillBinding {
            target_id: WorkerSetTargetId::Legacy(endpoint_id.clone()),
            endpoint_id,
            router,
            prefill_router_mode: RouterMode::KV,
        }),
        WorkerWithDpRank::new(worker, 0),
    )
}

#[tokio::test]
async fn admission_rechecks_media_after_the_previewed_prefix_is_evicted() {
    use std::time::Duration;

    let (runtime, host, decode_dispatch) = conditional_test_host(true, None).await;
    let worker = WorkerWithDpRank::new(*host.available_worker_ids().iter().next().unwrap(), 1);
    let mut request = request_with_media(Media::Pads(&[(0, 3)]), 25);
    request.routing_mut().decode_worker_id = Some(worker.worker_id);
    request.routing_mut().dp_rank = Some(worker.dp_rank);
    let request = SingleIn::new(request);
    let request_id = request.context().id().to_string();
    let calls = Arc::new(AtomicUsize::new(0));
    let (terminal, mut terminal_events) = tokio::sync::mpsc::unbounded_channel();
    host.kv_router()
        .install_request_classifier(Box::new(ContinuationClassifier {
            calls: calls.clone(),
            terminal,
        }))
        .unwrap();
    let (tokens, _) = request.block_mm_routing_info();
    let hashes = compute_block_hash_for_seq(tokens, 16, BlockHashOptions::default());
    let indexer = host.kv_router().indexer();
    indexer
        .try_apply_event(store_event(
            worker.worker_id,
            worker.dp_rank,
            1,
            &[],
            &[hashes[0].0],
            StorageTier::Device,
        ))
        .await
        .unwrap();
    flush(indexer).await;
    let preview = host
        .preview_kv_route(&request, RequestPhase::Decode)
        .await
        .unwrap();
    assert_eq!(preview.signals.overlap_blocks, 1);
    assert_eq!(preview.signals.worker, worker);

    let prefill_dispatches = Arc::new(Mutex::new(Vec::new()));
    let (binding, prefill) = continuation_prefill_host(
        runtime.clone(),
        ContinuationPrefillDispatch {
            decode: host.clone(),
            dispatched: prefill_dispatches.clone(),
        },
    )
    .await;

    let mut router = PrefillRouter::disabled_with_session_affinity_mode(
        Arc::new(ModelManager::new()),
        RouterMode::KV,
        None,
        SessionAffinityMode::Hard,
    );
    let setup = Arc::get_mut(&mut router).unwrap();
    setup.conditional_disagg_media_requires_prefill = true;
    setup.conditional_disagg_policy = Box::new(EvictDuringPolicy {
        host: host.clone(),
        worker,
    });
    assert!(setup.decode_routing_host.set(host.clone()).is_ok());
    setup.binding.store(Some(binding.clone()));
    setup
        .lifecycle
        .store(PrefillLifecycleState::Active as u8, Ordering::Release);

    let downstream = Arc::new(ContinuationDecode {
        host: host.clone(),
        prefill,
        prefill_dispatches,
    });
    let output = tokio::time::timeout(Duration::from_secs(3), async {
        let response = router.generate(request, downstream).await.unwrap();
        response.collect::<Vec<_>>().await
    })
    .await
    .unwrap();
    assert_eq!(output.len(), 1);
    assert!(output[0].error.is_none());
    assert_eq!(output[0].data.as_ref().unwrap().token_ids, [7]);
    assert_eq!(decode_dispatch.targets.lock().as_slice(), &[worker]);
    assert!(
        !decode_dispatch.annotations.lock()[0]
            .iter()
            .any(|annotation| annotation == BYPASS_REMOTE_PREFILL_ANNOTATION)
    );

    let result = tokio::time::timeout(Duration::from_secs(3), terminal_events.recv())
        .await
        .unwrap()
        .unwrap();
    assert!(
        matches!(result, ClassifyEvent::Completed { request_id: id, worker: target, .. } if id == request_id && target == worker)
    );
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert!(terminal_events.try_recv().is_err());
    assert_eq!(active_requests(&host).await, 0);
    assert_eq!(active_requests(&binding.router).await, 0);
    runtime.shutdown();
}
