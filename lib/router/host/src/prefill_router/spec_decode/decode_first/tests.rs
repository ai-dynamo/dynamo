// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Topology A against in-process workers: a decoder, and target and draft prefill workers, each
//! behind a round-robin routing host of one worker.

use std::{collections::HashMap, sync::atomic::Ordering};

use dynamo_frontend_protocols::worker::preprocessor::MultimodalData;
use dynamo_runtime::{
    component::Instance,
    pipeline::{
        AddressedRequest, AsyncEngine, Error, ManyIn, Operator, RouterMode, SingleIn,
        StreamingDispatch, async_trait,
    },
    protocols::EndpointId,
};
use dynamo_scheduler::host::RoutingConstraints;
use dynamo_state_sync::load::RouterLoadSource;
use serde_json::{Value, json};
use tokio::sync::watch;

use super::super::test_workers::*;
use super::super::{DraftBinding, SamplingDefaults, SpecDecodeSettings, TargetDecoders};
use super::*;
use crate::prefill_router::{PrefillLifecycleState, provider::TestEndpointProvider};
use dynamo_model_card::spec_decode::SpecDecodeOrder;

const DECODE_ENDPOINT: &str = "test.decode.generate";
/// The worker id decode records in the request's tracker when dispatched through `next`.
const DECODE_WORKER_ID: u64 = 1;

/// A first frame's params: `block` and an opaque transfer detail.
fn params_with(block: Value) -> Value {
    let mut params = serde_json::Map::new();
    params.insert(format::BLOCK_KEY.to_string(), block);
    params.insert("kv_transfer_params".to_string(), json!({"to": "decoder"}));
    Value::Object(params)
}

/// The decoder's first frame.
#[derive(Clone)]
enum First {
    /// The acceptance of every offered model.
    AcceptOffered,
    /// This frame, whatever was offered.
    Frame(Box<Annotated<LLMEngineOutput>>),
    /// Nothing until decode is stopped.
    Never,
}

impl First {
    fn frame(frame: Annotated<LLMEngineOutput>) -> Self {
        Self::Frame(Box::new(frame))
    }
}

/// What the decoder does after its first frame.
#[derive(Clone, Copy)]
enum Then {
    /// A token and a stop.
    Finish,
    /// An error item.
    Fail,
    /// Nothing until decode is stopped, then an end without a terminal.
    Hold,
}

#[derive(Clone)]
struct Decoder {
    legs: Legs,
    first: First,
    then: Then,
}

impl Decoder {
    fn new(legs: &Legs, first: First, then: Then) -> Arc<Self> {
        Arc::new(Self {
            legs: legs.clone(),
            first,
            then,
        })
    }

    fn respond(
        &self,
        request: PreprocessedRequest,
        context: Arc<dyn AsyncEngineContext>,
    ) -> ManyOut<Annotated<LLMEngineOutput>> {
        let offered = format::parse_offer(request.extra_args.as_ref())
            .unwrap()
            .unwrap_or_default();
        self.legs.record("decode", context.clone(), request);
        let (first, then, stopped) = (self.first.clone(), self.then, context.clone());
        let outputs = async_stream::stream! {
            match first {
                First::AcceptOffered => {
                    yield frame(params_with(format::accept_block(&offered)));
                }
                First::Frame(frame) => yield *frame,
                First::Never => {
                    stopped.stopped().await;
                    return;
                }
            }
            match then {
                Then::Finish => {
                    yield tokens(vec![7]);
                    yield Annotated::from_data(LLMEngineOutput::stop());
                }
                Then::Fail => yield Annotated::from_err(disconnected("decoder")),
                Then::Hold => stopped.stopped().await,
            }
        };
        ResponseStream::new(Box::pin(outputs), context)
    }
}

/// Decode dispatched through `next`, when the router has no decode routing host.
#[async_trait]
impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
    for Decoder
{
    async fn generate(
        &self,
        request: SingleIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
        let (request, context) = request.into_parts();
        if let Some(tracker) = request.tracker.as_ref() {
            tracker.record_worker(DECODE_WORKER_ID, None, "decode");
        }
        Ok(self.respond(request, context.context()))
    }
}

/// Decode dispatched through the router's decode routing host.
#[async_trait]
impl StreamingDispatch<PreprocessedRequest, Annotated<LLMEngineOutput>> for Decoder {
    async fn generate(
        &self,
        request: SingleIn<AddressedRequest<PreprocessedRequest>>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
        let (addressed, context) = request.into_parts();
        Ok(self.respond(addressed.into_parts().0, context.context()))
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

/// The workers of one Topology A target.
struct Workers {
    target: Option<Prefill>,
    draft: Option<Prefill>,
    drop_token_ids: Vec<u32>,
}

impl Workers {
    fn both(prefill: Prefill) -> Self {
        Self {
            target: Some(prefill),
            draft: Some(prefill),
            drop_token_ids: Vec::new(),
        }
    }
}

struct Target {
    router: Arc<PrefillRouter>,
    provider: Arc<TestEndpointProvider>,
    legs: Legs,
}

/// A decode-first router whose decode set is a Topology A target linked to `DRAFT`.
async fn target(workers: Workers) -> Target {
    let legs = Legs::default();
    let provider = Arc::new(TestEndpointProvider::default());
    let mut router = PrefillRouter::disabled(provider.clone(), RouterMode::RoundRobin, None);
    {
        let router = Arc::get_mut(&mut router).unwrap();
        router.decode_first = Some(EndpointId::from(DECODE_ENDPOINT));
        router.model_name = TARGET.to_string();
    }
    if let Some(prefill) = workers.target {
        let binding = prefill_binding("target", &legs, prefill).await;
        router.binding.store(Some(binding));
        router
            .lifecycle
            .store(PrefillLifecycleState::Active as u8, Ordering::Release);
    }
    let mut sets = Vec::new();
    if let Some(prefill) = workers.draft {
        sets.push(Arc::new(DraftBinding {
            stage: DraftStage::Prefill,
            binding: prefill_binding("draft", &legs, prefill).await,
            configs: watch::channel(HashMap::new()).1,
            drop_token_ids: workers.drop_token_ids,
            cache_salt: false,
            release_timeout: None,
        }));
    }
    let decoders = TargetDecoders {
        endpoint_id: EndpointId::from(DECODE_ENDPOINT),
        live: watch::channel(Vec::new()).1,
        configs: watch::channel(HashMap::new()).1,
        context_length: None,
        takes_release: false,
        sampling_defaults: SamplingDefaults::default(),
    };
    assert!(router.spec_decode.decoders.set(decoders).is_ok());
    router.spec_decode.published.store(Arc::new(DraftBindings {
        link: Some((SpecDecodeOrder::DecodeFirst, DRAFT.to_string())),
        sets,
    }));
    Target {
        router,
        provider,
        legs,
    }
}

impl Target {
    /// Route decode through a routing host of its own, as the frontend does, instead of `next`.
    async fn with_decode_host(&mut self, decoder: Arc<Decoder>) -> EndpointId {
        let (endpoint_id, host) = host(RouterLoadSource::Decode, decoder).await;
        Arc::get_mut(&mut self.router).unwrap().decode_first = Some(endpoint_id.clone());
        assert!(self.router.decode_routing_host.set(host).is_ok());
        endpoint_id
    }

    fn prefill_endpoint(&self, stage: Option<DraftStage>) -> EndpointId {
        match stage {
            None => self.router.binding.load_full().unwrap().endpoint_id.clone(),
            Some(stage) => self
                .router
                .draft_bindings()
                .stage(stage)
                .unwrap()
                .binding
                .endpoint_id
                .clone(),
        }
    }
}

fn with_image(mut request: PreprocessedRequest) -> PreprocessedRequest {
    request.multi_modal_data = Some(Arc::new(HashMap::from([(
        "image_url".to_string(),
        vec![MultimodalData::RawUrl(
            "http://media.invalid/cat.png".to_string(),
        )],
    )])));
    request
}

fn offered(request: &PreprocessedRequest) -> Vec<String> {
    format::parse_offer(request.extra_args.as_ref())
        .unwrap()
        .expect("decode carries no offer")
}

fn prefill_model(request: &PreprocessedRequest) -> String {
    format::parse_prefill_model(request.extra_args.as_ref())
        .unwrap()
        .expect("prefill carries no block")
}

fn required(taint: &str) -> RoutingConstraints {
    RoutingConstraints {
        required_taints: [taint.to_string()].into(),
        ..Default::default()
    }
}

/// A1: each accepted model gets a prefill of its own, and the client never sees the
/// acceptance.
#[tokio::test]
async fn each_accepted_model_gets_a_prefill_of_its_own() {
    let Target { router, legs, .. } = target(Workers::both(Prefill::Succeed)).await;
    let decoder = Decoder::new(&legs, First::AcceptOffered, Then::Finish);
    let output = within(router.generate(SingleIn::new(incoming()), decoder))
        .await
        .unwrap();
    assert_eq!(within(token_ids(output)).await, vec![vec![7], vec![]]);

    assert_eq!(legs.names(), ["decode", "draft", "target"]);
    let (decode_context, decode) = legs.get("decode");
    assert_eq!(offered(&decode), [TARGET, DRAFT]);
    assert_eq!(decode.stop_conditions.max_tokens, Some(16));
    assert!(decode.decode_admission.is_none());
    let mut ids = Vec::new();
    for (leg, model) in [("target", TARGET), ("draft", DRAFT)] {
        let (context, prefill) = legs.get(leg);
        assert_eq!(prefill.model, model);
        assert_eq!(prefill_model(&prefill), model);
        assert_eq!(prefill.stop_conditions.max_tokens, Some(1));
        assert!(prefill.migration_state.is_none());
        assert_eq!(
            prefill
                .decode_admission
                .as_ref()
                .map(|admission| &admission.disaggregated_params),
            Some(&params_with(format::accept_block(&[TARGET, DRAFT])))
        );
        assert!(
            context
                .id()
                .starts_with(&format!("{}-", decode_context.id())),
            "{}",
            context.id()
        );
        ids.push(context.id().to_string());
    }
    assert_ne!(ids[0], ids[1]);
    // Decode ended, so it takes no more pushes.
    legs.stopped_but(&["decode"]).await;
}

/// A2: a decoder that accepts nothing, or answers without the block, decodes alone.
#[tokio::test]
async fn a_decoder_that_accepts_nothing_decodes_alone() {
    for first in [
        First::frame(frame(params_with(format::accept_block::<&str>(&[])))),
        First::frame(tokens(vec![5])),
    ] {
        let Target { router, legs, .. } = target(Workers::both(Prefill::Succeed)).await;
        let decoder = Decoder::new(&legs, first, Then::Finish);
        let output = within(router.generate(SingleIn::new(incoming()), decoder))
            .await
            .unwrap();
        let outputs = within(token_ids(output)).await;
        assert_eq!(outputs.last(), Some(&vec![]));
        assert_eq!(outputs[outputs.len() - 2], vec![7]);
        assert_eq!(legs.names(), ["decode"]);
    }
}

/// A3 and A4: a model with no prefill worker is left out of the offer.
#[tokio::test]
async fn a_model_without_prefill_workers_is_not_offered() {
    let cases = [
        (Some(Prefill::Succeed), None, vec![TARGET]),
        (None, Some(Prefill::Succeed), vec![DRAFT]),
        (None, None, vec![]),
    ];
    for (target_prefill, draft_prefill, expected) in cases {
        let Target { router, legs, .. } = target(Workers {
            target: target_prefill,
            draft: draft_prefill,
            drop_token_ids: Vec::new(),
        })
        .await;
        let decoder = Decoder::new(&legs, First::AcceptOffered, Then::Finish);
        let output = within(router.generate(SingleIn::new(incoming()), decoder))
            .await
            .unwrap();
        assert_eq!(within(token_ids(output)).await, vec![vec![7], vec![]]);
        assert_eq!(offered(&legs.get("decode").1), expected);
        let mut prefills: Vec<_> = legs
            .names()
            .into_iter()
            .filter(|leg| *leg != "decode")
            .collect();
        prefills.sort();
        let mut expected_legs: Vec<_> = expected
            .iter()
            .map(|model| if *model == TARGET { "target" } else { "draft" })
            .collect();
        expected_legs.sort();
        assert_eq!(prefills, expected_legs);
    }
}

/// A5: a refusal at the offer reaches the client as decode's own error.
#[tokio::test]
async fn a_refusal_at_the_offer_streams_as_is() {
    let Target { router, legs, .. } = target(Workers::both(Prefill::Succeed)).await;
    let overloaded = DynamoError::builder()
        .class(ErrorClass::WorkerOverloaded)
        .message("decoder full")
        .build();
    let decoder = Decoder::new(
        &legs,
        First::frame(Annotated::from_err(overloaded)),
        Then::Finish,
    );
    let mut output = within(router.generate(SingleIn::new(incoming()), decoder))
        .await
        .unwrap();
    let error = within(output.next()).await.unwrap().err().unwrap();
    assert_eq!(error.reason().as_str(), "capacity.worker_overloaded");
    assert_eq!(legs.names(), ["decode"]);
}

/// A6: no acceptance within the limit stops decode and fails with `capacity.worker_overloaded`,
/// excluding that decoder from a retry.
#[tokio::test]
async fn a_late_acceptance_stops_decode_and_fails_as_overloaded() {
    let Target { router, legs, .. } = target(Workers::both(Prefill::Succeed)).await;
    router
        .spec_decode
        .settings
        .set(SpecDecodeSettings {
            acceptance_timeout: Duration::from_millis(50),
            ..Default::default()
        })
        .unwrap();
    let request = incoming();
    let state = request.migration_state.clone().unwrap();
    let request = SingleIn::new(request);
    let client = request.context();
    let decoder = Decoder::new(&legs, First::Never, Then::Finish);
    let Err(error) = within(router.generate(request, decoder)).await else {
        panic!("a late acceptance was served");
    };
    assert_eq!(reason(&error), "capacity.worker_overloaded");
    assert!(crate::migration::is_migratable(error.as_ref()));
    assert_eq!(state.excluded_worker_ids(), [DECODE_WORKER_ID]);
    assert!(client.is_stopped());
    assert_eq!(legs.names(), ["decode"]);
}

/// A7: a failed prefill stops decode and the other prefill, and surfaces with its own reason.
#[tokio::test]
async fn a_failed_prefill_stops_decode_and_the_other_prefill() {
    for failing in ["target", "draft"] {
        let workers = Workers {
            target: Some(if failing == "target" {
                Prefill::Fail
            } else {
                Prefill::Hold
            }),
            draft: Some(if failing == "draft" {
                Prefill::Fail
            } else {
                Prefill::Hold
            }),
            drop_token_ids: Vec::new(),
        };
        let Target { router, legs, .. } = target(workers).await;
        let decoder = Decoder::new(&legs, First::AcceptOffered, Then::Hold);
        let result = within(router.generate(SingleIn::new(incoming()), decoder)).await;
        let (error, migratable) = within(failure(result)).await;
        assert!(migratable, "{failing}: {error}");
        assert!(error.contains("prefill disconnected"), "{failing}: {error}");
        assert!(legs.names().contains(&failing), "{failing}");
        legs.stopped_but(&[]).await;
    }
}

/// A8: decode failing, or ending, stops every prefill.
#[tokio::test]
async fn decode_ending_stops_every_prefill() {
    let Target { router, legs, .. } = target(Workers::both(Prefill::Hold)).await;
    let decoder = Decoder::new(&legs, First::AcceptOffered, Then::Fail);
    let result = within(router.generate(SingleIn::new(incoming()), decoder)).await;
    let (error, migratable) = within(failure(result)).await;
    assert!(migratable, "{error}");
    assert!(error.contains("decoder disconnected"), "{error}");
    legs.stopped_but(&["decode"]).await;

    let Target { router, legs, .. } = target(Workers::both(Prefill::Hold)).await;
    let decoder = Decoder::new(&legs, First::AcceptOffered, Then::Finish);
    let output = within(router.generate(SingleIn::new(incoming()), decoder))
        .await
        .unwrap();
    assert_eq!(within(token_ids(output)).await, vec![vec![7], vec![]]);
    legs.stopped_but(&["decode"]).await;
}

/// A9: the client leaving stops every leg at once, whatever the workers advertise.
#[tokio::test]
async fn the_client_leaving_stops_every_leg() {
    let Target { router, legs, .. } = target(Workers::both(Prefill::Hold)).await;
    let request = SingleIn::new(incoming());
    let client = request.context();
    let decoder = Decoder::new(&legs, First::AcceptOffered, Then::Hold);
    let output = within(router.generate(request, decoder)).await.unwrap();
    assert_eq!(legs.names(), ["decode", "draft", "target"]);
    client.stop_generating();
    legs.stopped_but(&[]).await;
    // Whatever the stream still yields reaches no one; it ends.
    within(output.collect::<Vec<_>>()).await;
}

/// A10: an acceptance that breaks the format fails with `backend.protocol`, which Migration
/// does not retry, and ends decode.
#[tokio::test]
async fn an_acceptance_outside_the_format_fails_as_a_protocol_error() {
    let mut with_tokens = frame(params_with(format::accept_block(&[TARGET])));
    with_tokens.data.as_mut().unwrap().token_ids = vec![5];
    let cases = [
        (
            "not offered",
            frame(params_with(format::accept_block(&["other-model"]))),
        ),
        (
            "twice",
            frame(params_with(format::accept_block(&[TARGET, TARGET]))),
        ),
        (
            "unknown version",
            frame(params_with(
                json!({"version": 2, "accept": {"models": [TARGET]}}),
            )),
        ),
        ("no accept", frame(params_with(json!({"version": 1})))),
        ("no block", frame(json!({"kv_transfer_params": {}}))),
        ("tokens", with_tokens),
    ];
    for (case, first) in cases {
        let Target { router, legs, .. } = target(Workers::both(Prefill::Succeed)).await;
        let request = SingleIn::new(incoming());
        let client = request.context();
        let decoder = Decoder::new(&legs, First::frame(first), Then::Hold);
        let Err(error) = within(router.generate(request, decoder)).await else {
            panic!("{case}: served");
        };
        assert_eq!(reason(&error), "backend.protocol", "{case}");
        assert!(!crate::migration::is_migratable(error.as_ref()), "{case}");
        assert!(client.is_stopped(), "{case}");
        assert_eq!(legs.names(), ["decode"], "{case}");
    }
}

/// A11: the offer and every prefill follow the chosen decoder's KV-transfer domain.
#[tokio::test]
async fn the_offer_and_the_prefills_follow_the_decoders_transfer_domain() {
    let zone_a = || required("dynamo.topology/zone=zone-a");
    let zone_b = || required("dynamo.topology/zone=zone-b");
    let mut target = target(Workers::both(Prefill::Succeed)).await;
    let decoder = Decoder::new(&target.legs, First::AcceptOffered, Then::Finish);
    let decode_endpoint = target.with_decode_host(decoder).await;
    let provider = &target.provider;
    provider.set_kv_transfer(decode_endpoint, Ok(zone_b()));
    provider.set_kv_transfer(target.prefill_endpoint(None), Ok(zone_b()));
    provider.set_kv_transfer(
        target.prefill_endpoint(Some(DraftStage::Prefill)),
        Ok(zone_a()),
    );
    let unused_next = Decoder::new(&Legs::default(), First::Never, Then::Hold);
    let output = within(
        target
            .router
            .generate(SingleIn::new(incoming()), unused_next),
    )
    .await
    .unwrap();
    assert_eq!(within(token_ids(output)).await, vec![vec![7], vec![]]);

    let legs = &target.legs;
    assert_eq!(legs.names(), ["decode", "target"]);
    assert_eq!(offered(&legs.get("decode").1), [TARGET]);
    let (_, prefill) = legs.get("target");
    let constraints = prefill
        .routing
        .as_ref()
        .and_then(|routing| routing.routing_constraints.as_ref())
        .unwrap();
    assert_eq!(constraints.required_taints, zone_b().required_taints);
}

/// A12: with a drop list, the target's prefill keeps the images and the draft's gets the
/// prompt without the dropped ids and no multimodal input.
#[tokio::test]
async fn images_reach_the_target_and_a_stripped_prompt_reaches_the_draft() {
    let Target { router, legs, .. } = target(Workers {
        target: Some(Prefill::Succeed),
        draft: Some(Prefill::Succeed),
        drop_token_ids: vec![IMAGE_TOKEN],
    })
    .await;
    let decoder = Decoder::new(&legs, First::AcceptOffered, Then::Finish);
    let output = within(router.generate(SingleIn::new(with_image(incoming())), decoder))
        .await
        .unwrap();
    assert_eq!(within(token_ids(output)).await, vec![vec![7], vec![]]);

    let (_, target_prefill) = legs.get("target");
    assert_eq!(target_prefill.token_ids.as_ref(), &vec![1, IMAGE_TOKEN, 2]);
    assert!(target_prefill.multi_modal_data.is_some());
    let (_, draft_prefill) = legs.get("draft");
    assert_eq!(draft_prefill.token_ids.as_ref(), &vec![1, 2]);
    assert!(draft_prefill.multi_modal_data.is_none());
}

/// A13: a prompt with images and no target prefill worker for the chosen decoder fails with
/// `backend.worker_unavailable` before decode is dispatched; a retry avoids that decoder.
#[tokio::test]
async fn images_without_a_target_prefill_worker_for_the_decoder_fail_before_decode() {
    let images = || Workers {
        target: Some(Prefill::Succeed),
        draft: Some(Prefill::Succeed),
        drop_token_ids: vec![IMAGE_TOKEN],
    };

    // No target prefill binding: decode goes through `next`, and is never sent.
    let Target { router, legs, .. } = target(Workers {
        target: None,
        ..images()
    })
    .await;
    let decoder = Decoder::new(&legs, First::AcceptOffered, Then::Finish);
    let Err(error) = within(router.generate(SingleIn::new(with_image(incoming())), decoder)).await
    else {
        panic!("served without a target prefill worker");
    };
    assert_eq!(reason(&error), "backend.worker_unavailable");
    assert!(legs.names().is_empty());

    // The chosen decoder's domain holds no target prefill worker.
    let mut target = target(images()).await;
    let decoder = Decoder::new(&target.legs, First::AcceptOffered, Then::Finish);
    let decode_endpoint = target.with_decode_host(decoder).await;
    target
        .provider
        .set_kv_transfer(decode_endpoint, Ok(required("dynamo.topology/zone=zone-b")));
    target.provider.set_kv_transfer(
        target.prefill_endpoint(None),
        Ok(required("dynamo.topology/zone=zone-a")),
    );
    let request = with_image(incoming());
    let state = request.migration_state.clone().unwrap();
    let unused_next = Decoder::new(&Legs::default(), First::Never, Then::Hold);
    let Err(error) = within(target.router.generate(SingleIn::new(request), unused_next)).await
    else {
        panic!("served without a target prefill worker in the decoder's domain");
    };
    assert_eq!(reason(&error), "backend.worker_unavailable");
    assert!(crate::migration::is_migratable(error.as_ref()));
    assert_eq!(state.excluded_worker_ids().len(), 1);
    assert!(target.legs.names().is_empty());
}

/// A14: images without a drop list are refused before any leg.
#[tokio::test]
async fn images_without_a_drop_list_are_refused_before_any_leg() {
    let Target { router, legs, .. } = target(Workers::both(Prefill::Succeed)).await;
    let decoder = Decoder::new(&legs, First::AcceptOffered, Then::Finish);
    let Err(error) = within(router.generate(SingleIn::new(with_image(incoming())), decoder)).await
    else {
        panic!("images were served without a drop list");
    };
    assert_eq!(reason(&error), "request.invalid_argument");
    assert!(legs.names().is_empty());
}

/// A prompt with images needs the target's prefill: an acceptance that leaves the target
/// out fails with `backend.protocol` before any prefill, and ends decode.
#[tokio::test]
async fn images_need_the_target_in_the_acceptance() {
    let Target { router, legs, .. } = target(Workers {
        target: Some(Prefill::Succeed),
        draft: Some(Prefill::Succeed),
        drop_token_ids: vec![IMAGE_TOKEN],
    })
    .await;
    let request = SingleIn::new(with_image(incoming()));
    let client = request.context();
    let draft_only = frame(params_with(format::accept_block(&[DRAFT])));
    let decoder = Decoder::new(&legs, First::frame(draft_only), Then::Hold);
    let Err(error) = within(router.generate(request, decoder)).await else {
        panic!("served a prompt with images without the target's prefill");
    };
    assert_eq!(reason(&error), "backend.protocol");
    assert!(!crate::migration::is_migratable(error.as_ref()));
    assert!(client.is_stopped());
    assert_eq!(legs.names(), ["decode"]);
    legs.stopped_but(&[]).await;
}

/// A decoder that answers a prompt with images with output but no acceptance skipped the
/// target's KV: the request fails with `backend.protocol`, which Migration does not retry, and
/// decode ends. A refusal still streams as is, and so does output without an acceptance for a
/// text prompt.
#[tokio::test]
async fn images_answered_without_an_acceptance_fail_as_a_protocol_error() {
    let images = || Workers {
        target: Some(Prefill::Succeed),
        draft: Some(Prefill::Succeed),
        drop_token_ids: vec![IMAGE_TOKEN],
    };
    for first in [tokens(vec![5]), tokens(Vec::new())] {
        let Target { router, legs, .. } = target(images()).await;
        let request = SingleIn::new(with_image(incoming()));
        let client = request.context();
        let decoder = Decoder::new(&legs, First::frame(first), Then::Hold);
        let Err(error) = within(router.generate(request, decoder)).await else {
            panic!("served a prompt with images without the target's KV");
        };
        assert_eq!(reason(&error), "backend.protocol");
        assert!(!crate::migration::is_migratable(error.as_ref()));
        assert!(client.is_stopped());
        assert_eq!(legs.names(), ["decode"]);
        legs.stopped_but(&[]).await;
    }

    let Target { router, legs, .. } = target(images()).await;
    let overloaded = DynamoError::builder()
        .class(ErrorClass::WorkerOverloaded)
        .message("decoder full")
        .build();
    let decoder = Decoder::new(
        &legs,
        First::frame(Annotated::from_err(overloaded)),
        Then::Finish,
    );
    let mut output = within(router.generate(SingleIn::new(with_image(incoming())), decoder))
        .await
        .unwrap();
    let error = within(output.next()).await.unwrap().err().unwrap();
    assert_eq!(error.reason().as_str(), "capacity.worker_overloaded");
    assert_eq!(legs.names(), ["decode"]);

    let Target { router, legs, .. } = target(images()).await;
    let decoder = Decoder::new(&legs, First::frame(tokens(vec![5])), Then::Finish);
    let output = within(router.generate(SingleIn::new(incoming()), decoder))
        .await
        .unwrap();
    assert_eq!(
        within(token_ids(output)).await,
        vec![vec![5], vec![7], vec![]]
    );
    assert_eq!(legs.names(), ["decode"]);
}

/// A router that is not a speculative-decoding target sends no offer.
#[tokio::test]
async fn plain_decode_first_sends_no_offer() {
    let legs = Legs::default();
    let mut router = PrefillRouter::disabled(
        Arc::new(TestEndpointProvider::default()),
        RouterMode::RoundRobin,
        None,
    );
    Arc::get_mut(&mut router).unwrap().decode_first = Some(EndpointId::from(DECODE_ENDPOINT));
    router.binding.store(Some(
        prefill_binding("target", &legs, Prefill::Succeed).await,
    ));
    router
        .lifecycle
        .store(PrefillLifecycleState::Active as u8, Ordering::Release);
    let admission = frame(json!({"kv_transfer_params": {"to": "decoder"}}));
    let decoder = Decoder::new(&legs, First::frame(admission), Then::Finish);
    let output = within(router.generate(SingleIn::new(incoming()), decoder))
        .await
        .unwrap();
    assert_eq!(within(token_ids(output)).await, vec![vec![7], vec![]]);
    assert_eq!(legs.names(), ["decode", "target"]);
    for leg in ["decode", "target"] {
        let (_, request) = legs.get(leg);
        assert!(
            request
                .extra_args
                .as_ref()
                .and_then(|args| args.get(format::BLOCK_KEY))
                .is_none(),
            "{leg}"
        );
    }
}
