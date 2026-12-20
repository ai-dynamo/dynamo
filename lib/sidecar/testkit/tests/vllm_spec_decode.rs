// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Disaggregated speculative decoding on the vLLM sidecar: the real sidecar process in front of
//! a CPU vLLM Mocker, reached over the request plane. One test per request-conversion rule
//! (`dynamo_vllm`'s `spec_decode` module), and one per rule the common backend applies to a
//! prefill worker or a worker that registered a speculative-decoding role or block.

use std::sync::Arc;

use dynamo_backend_common::{
    BackendError, DisaggregationMode, DynamoError, ErrorType, FinishReason,
};
use dynamo_backend_common::{LLMEngineOutput, PreprocessedRequest};
use dynamo_frontend_protocols::worker::preprocessor::{DecodeAdmission, PrefillResult};
use dynamo_model_card::model_card::ModelDeploymentCard;
use dynamo_router_protocol::worker_type::WorkerType;
use dynamo_runtime::pipeline::{AsyncEngine, AsyncEngineContextProvider, Context};
use dynamo_sidecar_testkit::bounded;
use dynamo_sidecar_testkit::control::{Controller, Event, RequestHandle, RequestPlan};
use serde_json::{Value, json};

#[path = "support/process.rs"]
#[allow(dead_code)]
mod process;
#[allow(dead_code)]
mod support;

use process::{Environment, Process, Router, outputs};
use support::{FixtureConfig, ProcessFixture, SidecarFixture, vllm};

/// The flags of a Topology B target decoder paired with draft decoder `dd-0`, with the default
/// descriptor key.
const DEFAULT_KEY_SESSION_DECODER: &[&str] = &[
    "--model-role",
    "target",
    "--draft-model",
    "draft-model",
    "--disagg-spec-decode",
    r#"{"version": 1, "order": "session"}"#,
    "--spec-decode-draft-decoder",
    "dd-0",
];

/// The flags of a Topology B target decoder paired with draft decoder `dd-0`.
const SESSION_DECODER: &[&str] = &[
    "--model-role",
    "target",
    "--draft-model",
    "draft-model",
    "--disagg-spec-decode",
    r#"{"version": 1, "order": "session"}"#,
    "--spec-decode-draft-decoder",
    "dd-0",
    "--spec-decode-descriptor-key",
    "session_descriptor",
];

/// The flags of a Topology A draft prefill worker.
const DRAFT_PREFILL: &[&str] = &[
    "--model-role",
    "draft",
    "--disagg-spec-decode",
    r#"{"version": 1}"#,
];

/// A vLLM Mocker in one role, and a sidecar process with some flags in front of it.
struct Worker {
    control: Controller<vllm::Adapter>,
    peer: vllm::Fixture,
    child: Process,
    router: Arc<Router>,
}

impl Worker {
    async fn start(env: &Environment, mode: DisaggregationMode, flags: &[&str]) -> Self {
        let control = Controller::default();
        let peer = vllm::Fixture::start(
            control.clone(),
            FixtureConfig {
                model: env.model.clone(),
                disaggregation_mode: mode,
                ..Default::default()
            },
        )
        .await;
        let child = env.spawn_with_args::<vllm::Fixture>(&peer.endpoint(), mode, 5, flags);
        let router = env
            .ready(if mode.is_prefill() {
                "prefill"
            } else {
                "backend"
            })
            .await;
        Self {
            control,
            peer,
            child,
            router,
        }
    }

    /// Send `request`, registered with the Mocker as `id`, and collect its outputs.
    async fn send(
        &self,
        id: &str,
        request: Context<PreprocessedRequest>,
    ) -> (
        RequestHandle<vllm::Adapter>,
        Vec<Result<LLMEngineOutput, DynamoError>>,
    ) {
        let handle = self.control.request(id, RequestPlan::default());
        let stream = bounded("request ingress", self.router.generate(request))
            .await
            .unwrap();
        (handle, outputs(stream).await)
    }

    /// Send `request` and expect the worker to refuse it before vLLM sees it.
    async fn refused(&self, id: &str, request: Context<PreprocessedRequest>) -> DynamoError {
        let (handle, mut outputs) = self.send(id, request).await;
        assert_eq!(outputs.len(), 1, "{outputs:?}");
        assert!(!handle.reached(Event::Received), "{id} reached vLLM");
        outputs.pop().unwrap().expect_err("a refusal")
    }

    /// Send `request` and expect the worker to refuse it before a response stream, as the vLLM
    /// conversion refuses a request, and before vLLM sees it.
    async fn refused_before_streaming(
        &self,
        id: &str,
        request: Context<PreprocessedRequest>,
    ) -> DynamoError {
        let handle = self.control.request(id, RequestPlan::default());
        let error = bounded("request ingress", self.router.generate(request))
            .await
            .expect_err("refused before a response stream")
            .downcast::<DynamoError>()
            .unwrap();
        assert!(!handle.reached(Event::Received), "{id} reached vLLM");
        error
    }

    async fn shutdown(mut self) {
        self.child.shutdown().await;
        self.peer.shutdown().await;
    }
}

fn request(
    env: &Environment,
    id: &str,
    max_tokens: u32,
    extra_args: Option<Value>,
) -> Context<PreprocessedRequest> {
    let mut request = env.request(id, max_tokens);
    request.extra_args = extra_args;
    request
}

fn block(block: Value) -> Option<Value> {
    Some(json!({ "disagg_spec_decode": block }))
}

/// A session descriptor with a value of every JSON kind, and an integer a double cannot hold.
fn descriptor() -> Value {
    json!({
        "session_id": "s-1",
        "slot": 7,
        "epoch": 9_007_199_254_740_993_u64,
        "weight": 0.25,
        "ready": false,
        "lease": null,
        "endpoint": {"host": "10.0.0.7", "port": 5600},
    })
}

fn session(draft_decoder: &str) -> Option<Value> {
    block(json!({
        "version": 1,
        "descriptor": descriptor(),
        "draft_decoder": draft_decoder
    }))
}

fn release() -> Option<Value> {
    block(json!({"version": 1, "release_only": true}))
}

/// Stage KV for `request` as a vLLM prefill hands it to decode, in the shape the Mocker's
/// decode role takes.
fn staged(mut request: Context<PreprocessedRequest>, id: &str) -> Context<PreprocessedRequest> {
    request.prefill_result = Some(PrefillResult {
        disaggregated_params: json!({
            "do_remote_decode": false,
            "do_remote_prefill": true,
            "remote_engine_id": "prefill-0",
            "remote_request_id": id,
            "remote_host": "127.0.0.1",
            "remote_port": 0,
            "remote_block_ids": [[0]],
            "mocker_request_id": id,
        }),
        prompt_tokens_details: None,
    });
    request
}

fn admitted(mut request: Context<PreprocessedRequest>) -> Context<PreprocessedRequest> {
    request.decode_admission = Some(DecodeAdmission {
        disaggregated_params: json!({"push_to": "decoder-0", "blocks": [[3, 4]]}),
    });
    request
}

/// Give `request` an admission whose parameters are not a JSON object.
fn malformed(mut request: Context<PreprocessedRequest>) -> Context<PreprocessedRequest> {
    request.decode_admission = Some(DecodeAdmission {
        disaggregated_params: json!(["push_to", "decoder-0"]),
    });
    request
}

/// The `kv_transfer_params` vLLM received.
fn native_kv(handle: &RequestHandle<vllm::Adapter>) -> Value {
    use dynamo_vllm::proto::kv_cache_parameters::KvTransferParamsEncoding::KvTransferParams;
    let native = handle.native_request().expect("vLLM received the request");
    let Some(KvTransferParams(params)) = native.kv.unwrap().kv_transfer_params_encoding else {
        panic!("vLLM received no kv_transfer_params");
    };
    dynamo_backend_common::transport::struct_to_json_v14(params, "vLLM", "kv_transfer_params")
        .unwrap()
}

/// Every output is data, and the last one ends the request.
fn served(outputs: Vec<Result<LLMEngineOutput, DynamoError>>) -> Vec<LLMEngineOutput> {
    let outputs: Vec<_> = outputs
        .into_iter()
        .collect::<Result<_, _>>()
        .expect("served without an error");
    assert!(
        outputs.last().unwrap().finish_reason.is_some(),
        "{outputs:?}"
    );
    outputs
}

fn spec_decode_card(cards: &[ModelDeploymentCard], role: WorkerType) -> &ModelDeploymentCard {
    cards
        .iter()
        .find(|card| card.worker_type == Some(role))
        .unwrap()
}

#[tokio::test]
async fn vllm_spec_decode_flags_register_the_card_fields_and_the_pairing_taint() {
    let env = Environment::new().await;
    let decoder = Worker::start(&env, DisaggregationMode::Decode, SESSION_DECODER).await;
    let draft_prefill = Worker::start(&env, DisaggregationMode::Prefill, DRAFT_PREFILL).await;
    let cards = env.cards().await;
    assert_eq!(cards.len(), 2);

    let card = spec_decode_card(&cards, WorkerType::Decode);
    assert_eq!(card.model_role.as_deref(), Some("target"));
    assert_eq!(card.draft_model.as_deref(), Some("draft-model"));
    // A session target decoder adds that it takes a release request.
    assert_eq!(
        card.disagg_spec_decode,
        Some(json!({"version": 1, "order": "session", "release_only": true}))
    );
    assert!(
        card.runtime_config
            .taints
            .contains("dynamo.spec_decode/draft_decoder=dd-0"),
        "{:?}",
        card.runtime_config.taints
    );

    let card = spec_decode_card(&cards, WorkerType::Prefill);
    assert_eq!(card.model_role.as_deref(), Some("draft"));
    assert_eq!(card.draft_model, None);
    assert_eq!(card.disagg_spec_decode, Some(json!({"version": 1})));
    assert!(
        !card
            .runtime_config
            .taints
            .iter()
            .any(|taint| taint.starts_with("dynamo.spec_decode/")),
        "{:?}",
        card.runtime_config.taints
    );

    decoder.shutdown().await;
    draft_prefill.shutdown().await;
}

#[tokio::test]
async fn vllm_sidecar_takes_the_block_out_of_extra_args() {
    let env = Environment::new().await;
    // A worker that registered nothing, as a Topology A target prefill worker does.
    let worker = Worker::start(&env, DisaggregationMode::Aggregated, &[]).await;
    let (handle, outputs) = worker
        .send(
            "with-block",
            request(
                &env,
                "with-block",
                3,
                block(json!({"version": 1, "model": env.model})),
            ),
        )
        .await;
    let outputs = served(outputs);
    assert_eq!(
        outputs.last().unwrap().finish_reason,
        Some(FinishReason::Length)
    );
    assert!(
        handle
            .native_request()
            .unwrap()
            .kv
            .unwrap()
            .kv_transfer_params_encoding
            .is_none()
    );

    // Any other unknown key is still refused.
    let error = worker
        .refused_before_streaming(
            "unknown-key",
            request(&env, "unknown-key", 3, Some(json!({"other": true}))),
        )
        .await;
    assert!(
        dynamo_runtime::error::match_error_chain(
            &error,
            &[ErrorType::Backend(BackendError::InvalidArgument)],
            &[],
        ),
        "{error}"
    );
    worker.shutdown().await;
}

#[tokio::test]
async fn vllm_prefill_merges_its_decode_admission_into_kv_transfer_params() {
    // A plain decode-first target prefill, which registered nothing, and a draft prefill.
    for flags in [&[][..], DRAFT_PREFILL] {
        let env = Environment::new().await;
        let worker = Worker::start(&env, DisaggregationMode::Prefill, flags).await;
        let id = format!("admitted-{}", flags.len());
        let (handle, outputs) = worker
            .send(
                &id,
                admitted(request(
                    &env,
                    &id,
                    1,
                    block(json!({"version": 1, "model": "draft-model"})),
                )),
            )
            .await;
        served(outputs);
        assert_eq!(
            native_kv(&handle),
            json!({"do_remote_decode": true, "push_to": "decoder-0", "blocks": [[3, 4]]}),
            "{flags:?}"
        );
        worker.shutdown().await;
    }

    // A target prefill without an admission runs as a plain prefill, and so does one whose
    // admission's parameters are not a JSON object.
    let env = Environment::new().await;
    let worker = Worker::start(&env, DisaggregationMode::Prefill, &[]).await;
    let (handle, outputs) = worker.send("plain", request(&env, "plain", 1, None)).await;
    served(outputs);
    assert_eq!(native_kv(&handle), json!({"do_remote_decode": true}));
    let (handle, outputs) = worker
        .send("malformed", malformed(request(&env, "malformed", 1, None)))
        .await;
    served(outputs);
    assert_eq!(native_kv(&handle), json!({"do_remote_decode": true}));
    worker.shutdown().await;
}

#[tokio::test]
async fn vllm_session_decoder_passes_the_descriptor_as_json_text_under_its_key() {
    let env = Environment::new().await;
    let worker = Worker::start(&env, DisaggregationMode::Decode, SESSION_DECODER).await;
    let (handle, outputs) = worker
        .send(
            "session",
            staged(request(&env, "session", 3, session("dd-0")), "session"),
        )
        .await;
    let outputs = served(outputs);
    assert_eq!(
        outputs.last().unwrap().finish_reason,
        Some(FinishReason::Length)
    );
    let kv = native_kv(&handle);
    // One string, which parses back to the descriptor exactly, the integer above 2^53 included.
    let text = kv["session_descriptor"]
        .as_str()
        .expect("the descriptor as one string");
    assert_eq!(serde_json::from_str::<Value>(text).unwrap(), descriptor());
    // The connector's keys are as the prefill handed them over.
    assert_eq!(kv["mocker_request_id"], json!("session"));
    assert_eq!(kv["remote_port"], json!("0"));
    worker.shutdown().await;
}

#[tokio::test]
async fn vllm_session_decoder_refuses_a_handoff_that_already_has_the_descriptor_key() {
    let env = Environment::new().await;
    let worker = Worker::start(&env, DisaggregationMode::Decode, SESSION_DECODER).await;
    let mut taken = staged(request(&env, "taken-key", 3, session("dd-0")), "taken-key");
    taken.prefill_result.as_mut().unwrap().disaggregated_params["session_descriptor"] =
        json!("the connector's");
    let error = worker.refused_before_streaming("taken-key", taken).await;
    assert!(
        dynamo_runtime::error::match_error_chain(&error, &[ErrorType::BackendProtocol], &[]),
        "{error}"
    );
    assert!(
        error.to_string().contains("\"session_descriptor\""),
        "{error}"
    );
    worker.shutdown().await;
}

#[tokio::test]
async fn vllm_session_decoder_refuses_a_session_without_a_handoff() {
    let env = Environment::new().await;
    let worker = Worker::start(&env, DisaggregationMode::Decode, SESSION_DECODER).await;
    let error = worker
        .refused_before_streaming(
            "no-handoff",
            request(&env, "no-handoff", 3, session("dd-0")),
        )
        .await;
    assert!(
        dynamo_runtime::error::match_error_chain(&error, &[ErrorType::BackendProtocol], &[]),
        "{error}"
    );
    assert!(
        error.to_string().contains("needs a prefill handoff"),
        "{error}"
    );
    worker.shutdown().await;
}

#[tokio::test]
async fn vllm_worker_refuses_a_block_at_an_unknown_version() {
    // A draft prefill, and a target prefill, which registered nothing.
    for flags in [DRAFT_PREFILL, &[][..]] {
        let env = Environment::new().await;
        let worker = Worker::start(&env, DisaggregationMode::Prefill, flags).await;
        let error = worker
            .refused(
                "v2",
                admitted(request(
                    &env,
                    "v2",
                    1,
                    block(json!({"version": 2, "model": "draft-model"})),
                )),
            )
            .await;
        assert_eq!(
            error.error_type(),
            ErrorType::BackendProtocol,
            "{flags:?}: {error}"
        );
        assert!(
            error.to_string().contains("unsupported block version 2"),
            "{flags:?}: {error}"
        );
        if flags.is_empty() {
            // A request without the block reaches vLLM as before.
            let (handle, outputs) = worker.send("plain", request(&env, "plain", 1, None)).await;
            served(outputs);
            assert!(handle.reached(Event::Received));
            assert_eq!(native_kv(&handle), json!({"do_remote_decode": true}));
        }
        worker.shutdown().await;
    }
}

#[tokio::test]
async fn vllm_draft_prefill_refuses_a_request_without_an_admission() {
    let env = Environment::new().await;
    let worker = Worker::start(&env, DisaggregationMode::Prefill, DRAFT_PREFILL).await;
    let unadmitted = |id: &str| {
        request(
            &env,
            id,
            1,
            block(json!({"version": 1, "model": "draft-model"})),
        )
    };
    let error = worker.refused("unadmitted", unadmitted("unadmitted")).await;
    assert_eq!(error.error_type(), ErrorType::InvalidArgument, "{error}");
    assert!(
        error.to_string().contains("needs a decode admission"),
        "{error}"
    );

    // An admission whose parameters are not a JSON object counts as none. The conversion
    // refuses it, before a response stream, for the same reason.
    let error = worker
        .refused_before_streaming("malformed", malformed(unadmitted("malformed")))
        .await;
    assert!(
        dynamo_runtime::error::match_error_chain(&error, &[ErrorType::InvalidArgument], &[]),
        "{error}"
    );
    assert!(
        error.to_string().contains("needs a decode admission"),
        "{error}"
    );
    worker.shutdown().await;
}

#[tokio::test]
async fn vllm_session_decoder_refuses_a_request_without_the_session_block() {
    let env = Environment::new().await;
    let worker = Worker::start(&env, DisaggregationMode::Decode, SESSION_DECODER).await;
    let error = worker
        .refused("no-session", request(&env, "no-session", 3, None))
        .await;
    assert_eq!(error.error_type(), ErrorType::BackendProtocol, "{error}");
    assert!(
        error.to_string().contains("needs the session block"),
        "{error}"
    );

    // Staged KV does not let it through either. (Nor does a stop, which let the old stopped
    // leg through: the common backend's adapter tests cover that, since a client that stopped
    // a request does not see its refusal.)
    let unblocked = staged(request(&env, "staged-no-block", 3, None), "staged-no-block");
    let error = worker.refused("staged-no-block", unblocked).await;
    assert_eq!(error.error_type(), ErrorType::BackendProtocol, "{error}");
    assert!(
        error.to_string().contains("needs the session block"),
        "{error}"
    );

    // A health-check probe skips the rules: the same staged request without a block is served.
    // (Unstaged, the vLLM conversion would refuse it, as it does every decode request without
    // the prefill's handoff.)
    let mut probe = staged(request(&env, "probe", 3, None), "probe");
    probe.is_probe = true;
    let (handle, outputs) = worker.send("probe", probe).await;
    served(outputs);
    assert!(handle.reached(Event::Received));
    worker.shutdown().await;
}

#[tokio::test]
async fn vllm_session_decoder_refuses_a_session_on_another_draft_decoder() {
    let env = Environment::new().await;
    let worker = Worker::start(&env, DisaggregationMode::Decode, SESSION_DECODER).await;
    let error = worker
        .refused(
            "other-pairing",
            staged(
                request(&env, "other-pairing", 3, session("dd-1")),
                "other-pairing",
            ),
        )
        .await;
    assert_eq!(error.error_type(), ErrorType::BackendProtocol, "{error}");
    assert!(error.to_string().contains("\"dd-1\""), "{error}");
    worker.shutdown().await;
}

#[tokio::test]
async fn vllm_session_decoder_serves_a_release_so_vllm_frees_its_staged_kv() {
    let env = Environment::new().await;
    let worker = Worker::start(&env, DisaggregationMode::Decode, SESSION_DECODER).await;

    // The frontend stops the release as it sends it: it reaches vLLM with the staged KV and
    // the release marker under the descriptor key.
    let handle = worker.control.request("release", RequestPlan::default());
    let stopped = staged(request(&env, "release", 1, release()), "release");
    stopped.context().stop_generating();
    let stream = bounded("release ingress", worker.router.generate(stopped))
        .await
        .unwrap();
    stream.context().stop_generating();
    // The sidecar defers a decode request's cancellation until vLLM has received its KV.
    let outputs = outputs(stream).await;
    assert!(
        outputs
            .iter()
            .all(|output| output.as_ref().is_ok_and(|output| !matches!(
                output.finish_reason,
                Some(FinishReason::Stop | FinishReason::Length)
            ))),
        "{outputs:?}"
    );
    bounded("release reaches vLLM", handle.wait(Event::Received)).await;
    let kv = native_kv(&handle);
    assert_eq!(kv["do_remote_prefill"], json!(true));
    assert_eq!(kv["session_descriptor"], json!(r#"{"release_only":true}"#));
    bounded("release freed", handle.wait(Event::Dropped)).await;

    // A release without the prefill's handoff has no KV to free, and never reaches vLLM.
    let error = worker
        .refused("bare-release", request(&env, "bare-release", 1, release()))
        .await;
    assert_eq!(error.error_type(), ErrorType::BackendProtocol, "{error}");
    assert!(
        error
            .to_string()
            .contains("needs the target prefill's handoff"),
        "{error}"
    );
    worker.peer.scheduler_idle().await;
    worker.shutdown().await;
}

#[tokio::test]
async fn vllm_session_decoder_takes_a_block_without_a_draft_decoder_under_the_default_key() {
    let env = Environment::new().await;
    let worker = Worker::start(
        &env,
        DisaggregationMode::Decode,
        DEFAULT_KEY_SESSION_DECODER,
    )
    .await;
    let unnamed = block(json!({"version": 1, "descriptor": descriptor()}));
    let (handle, outputs) = worker
        .send(
            "unnamed",
            staged(request(&env, "unnamed", 3, unnamed), "unnamed"),
        )
        .await;
    served(outputs);
    let kv = native_kv(&handle);
    let text = kv["disagg_spec_decode"]
        .as_str()
        .expect("the descriptor as one string, under the default key");
    assert_eq!(serde_json::from_str::<Value>(text).unwrap(), descriptor());
    worker.shutdown().await;
}
