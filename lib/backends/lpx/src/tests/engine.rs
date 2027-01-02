// SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The sidecar engine driven against the in-process fake.

use tonic_v14 as tonic;

use std::sync::Arc;
use std::sync::atomic::Ordering;

use dynamo_backend_common::transport::startup_deadline;
use dynamo_backend_common::{FinishReason, GuidedDecodingOptions};
use dynamo_parsers::tool_calling::{
    StructuralTagSchemaMode, ToolCallFormatBuildContext, ToolChoice, ToolDefinition,
    parsers::get_tool_parser_map,
};
use tracing::Instrument;
use tracing_subscriber::{Layer, layer::SubscriberExt};

use super::fake::Behavior;
use super::*;
use crate::client::OpenEngineClient;
use crate::pb;

async fn open(
    engine: &LpxEngine,
    request: PreprocessedRequest,
    context: Arc<dyn dynamo_backend_common::AsyncEngineContext>,
) -> futures::stream::BoxStream<'static, Result<LLMEngineOutput, DynamoError>> {
    engine
        .generate(request, GenerateContext::new(context, None))
        .await
        .expect("generate opens a stream")
}

async fn next_within(
    stream: &mut futures::stream::BoxStream<'static, Result<LLMEngineOutput, DynamoError>>,
) -> Result<LLMEngineOutput, DynamoError> {
    tokio::time::timeout(Duration::from_secs(5), stream.next())
        .await
        .expect("an item within the deadline")
        .expect("the stream has an item")
}

/// A client for `server`, as the engine opens one.
async fn client(server: &FakeServer) -> OpenEngineClient {
    let endpoint = GrpcEndpoint::parse(&server.endpoint, "--grpc-endpoint").unwrap();
    let deadline = startup_deadline(Duration::from_secs(5)).unwrap();
    OpenEngineClient::connect("lpx-test", &endpoint, transport(), deadline)
        .await
        .expect("connect")
}

// ---------------------------------------------------------------------------
// Bootstrap
// ---------------------------------------------------------------------------

/// A connected engine that stalls or reports UNAVAILABLE once is asked again,
/// instead of failing or holding the bootstrap until the startup deadline.
#[tokio::test]
async fn a_stalled_or_unavailable_model_info_call_is_retried() {
    for (stalls, status) in [(1, None), (0, Some(tonic::Code::Unavailable))] {
        let fake = FakeEngine::new(AGG);
        *fake.0.model_info_stalls.lock().unwrap() = stalls;
        *fake.0.model_info_status.lock().unwrap() = status;
        let server = FakeServer::start(fake).await;
        let deadline = startup_deadline(Duration::from_secs(5)).unwrap();
        let info = client(&server)
            .await
            .wait_for_model_info(
                deadline,
                Duration::from_millis(10),
                Duration::from_millis(200),
            )
            .await
            .expect("the second call answers before the deadline");
        assert_eq!(info.served_model_name, SERVED);
        assert_eq!(server.fake.0.model_info_calls.load(Ordering::SeqCst), 2);
    }
}

#[tokio::test]
async fn a_stalled_server_info_call_stops_at_the_startup_deadline() {
    let fake = FakeEngine::new(AGG);
    *fake.0.server_info_stalls.lock().unwrap() = 1;
    let server = FakeServer::start(fake).await;
    let client = client(&server).await;
    let deadline = startup_deadline(Duration::from_millis(100)).unwrap();
    let error = client
        .server_info(deadline)
        .await
        .expect_err("GetServerInfo must stop at the startup deadline");
    assert_backend(&error, BackendError::ConnectionTimeout);
    assert!(
        error.to_string().contains("--grpc-startup-deadline-secs"),
        "{error}"
    );
}

/// An answer that cannot change by waiting ends the wait at once.
#[tokio::test]
async fn unimplemented_and_not_found_end_the_wait() {
    for code in [tonic::Code::Unimplemented, tonic::Code::NotFound] {
        let fake = FakeEngine::new(AGG);
        *fake.0.model_info_status.lock().unwrap() = Some(code);
        let server = FakeServer::start(fake).await;
        let Err(error) = discover(options(&server.endpoint)).await else {
            panic!("the bootstrap must fail");
        };
        assert!(error.to_string().contains("GetModelInfo"), "{error}");
        assert_eq!(server.fake.0.model_info_calls.load(Ordering::SeqCst), 1);
    }
}

/// An agent template written for the TensorRT-LLM sidecar passes
/// `--served-model-name`; the bootstrap checks it, a blank one included,
/// against the name the engine reports.
#[tokio::test]
async fn the_bootstrap_rejects_a_served_model_name_the_engine_does_not_report() {
    let server = FakeServer::start(FakeEngine::new(AGG)).await;
    for name in ["llama32-3b", " "] {
        let mut options = options(&server.endpoint);
        options.served_model_name = Some(name.to_string());
        let error = discover(options).await.err().expect("the names differ");
        assert_backend(&error, BackendError::InvalidArgument);
        let message = error.to_string();
        for needle in [
            format!("served_model_name {SERVED:?}"),
            format!("--served-model-name is {:?}", name.trim()),
        ] {
            assert!(message.contains(&needle), "{message} should name {needle}");
        }
    }
}

// ---------------------------------------------------------------------------
// Streaming. Status failures belong to the testkit's wire baseline; the
// conversion tests map each in-band error.
// ---------------------------------------------------------------------------

/// A failure the engine reports in-band after streaming tokens ends the
/// stream there, as a migratable error when the engine marks it retryable.
#[tokio::test]
async fn an_in_band_error_ends_the_stream() {
    let fake = FakeEngine::new(AGG).with_behavior(Behavior::ErrorAfterFirstToken);
    *fake.0.model_info.lock().unwrap() =
        model_with_guide_and_cache_salt(pb::GuidedDecodingMode::StructuralTag);
    let server = FakeServer::start(fake).await;
    let engine = discover_and_start(&server, AGG).await;
    for guide in [
        None,
        Some(GuidedDecodingOptions {
            structural_tag: Some(hermes_tag(&ToolChoice::Auto, false, "Rome")),
            ..Default::default()
        }),
    ] {
        let mut request = request();
        request.sampling_options.guided_decoding = guide;
        let outputs = collect(&engine, request).await;
        let [Ok(token), Err(error)] = outputs.as_slice() else {
            panic!("one token, then the error, then nothing: {outputs:?}");
        };
        assert_eq!(token.token_ids, [fake::FIRST_TOKEN]);
        assert!(token.finish_reason.is_none());
        assert_backend(error, BackendError::EngineShutdown);
    }
}

#[tokio::test]
async fn a_cache_namespace_is_forwarded_as_the_cache_salt() {
    let fake = FakeEngine::new(AGG);
    *fake.0.model_info.lock().unwrap() = model_with_cache_salt(true);
    let server = FakeServer::start(fake).await;
    let engine = discover_and_start(&server, AGG).await;
    for (namespace, salt) in [
        (Some("tenant"), Some("tenant")),
        (Some(" tenant "), Some(" tenant ")),
        (Some(""), None),
        (None, None),
    ] {
        let mut request = request();
        request.routing_mut().cache_namespace = namespace.map(str::to_owned);
        let outputs = collect(&engine, request).await;
        let terminal = outputs.last().unwrap().as_ref().expect("accepted");
        assert_eq!(terminal.finish_reason, Some(FinishReason::Stop));
        let sent = std::mem::take(&mut *server.fake.0.requests.lock().unwrap());
        assert_eq!(sent.len(), 1);
        assert_eq!(
            sent[0].kv,
            salt.map(|salt| pb::KvOptions {
                cache_salt: Some(salt.to_owned()),
                ..Default::default()
            })
        );
    }
}

fn model_with_guide_and_cache_salt(mode: pb::GuidedDecodingMode) -> pb::ModelInfo {
    let mut model = model_with_cache_salt(true);
    model.generation.as_mut().unwrap().guided_decoding = Some(pb::GuidedDecodingCapabilities {
        supported: Some(true),
        modes: vec![mode as i32],
    });
    model
}

fn hermes_tag(choice: &ToolChoice, starts_in_reasoning: bool, city: &str) -> Value {
    let tools = [ToolDefinition {
        name: "weather".into(),
        parameters: Some(json!({
            "type":"object", "properties":{"city":{"type":"string","enum":[city]}},
            "required":["city"], "additionalProperties":false
        })),
        strict: Some(true),
    }];
    get_tool_parser_map()["hermes"]
        .structural_tag_builder
        .as_ref()
        .unwrap()
        .build_tool_call_format(&ToolCallFormatBuildContext {
            tool_choice: choice,
            tools: &tools,
            parallel_tool_calls: Some(false),
            schema_mode: StructuralTagSchemaMode::Auto,
            starts_in_reasoning,
        })
        .unwrap()
        .unwrap()
}

#[tokio::test]
async fn structural_tag_registration_requires_explicit_support() {
    use pb::GuidedDecodingMode::{JsonSchema, StructuralTag};
    for (mode, supported) in [
        (JsonSchema, Some(true)),
        (StructuralTag, None),
        (StructuralTag, Some(false)),
        (StructuralTag, Some(true)),
    ] {
        let fake = FakeEngine::new(AGG);
        let mut model = model_with_guide_and_cache_salt(mode);
        model
            .generation
            .as_mut()
            .unwrap()
            .guided_decoding
            .as_mut()
            .unwrap()
            .supported = supported;
        *fake.0.model_info.lock().unwrap() = model;
        let server = FakeServer::start(fake).await;
        let mut config = options(&server.endpoint);
        config.worker.structural_tag = Some(Default::default());
        let result = discover(config).await;
        if mode == StructuralTag && supported == Some(true) {
            let (engine, worker) = result.unwrap();
            assert!(worker.structural_tag.is_some());
            engine.start(0).await.unwrap();
            for choice in [
                ToolChoice::Auto,
                ToolChoice::Required,
                ToolChoice::Named("weather".into()),
            ] {
                for open in [false, true] {
                    let tag = hermes_tag(&choice, open, "Rome");
                    assert_eq!(
                        tag["format"]["type"],
                        if open && !matches!(choice, ToolChoice::Auto) {
                            "sequence"
                        } else {
                            "triggered_tags"
                        }
                    );
                    let mut request = request();
                    request.require_reasoning = open;
                    request.sampling_options.guided_decoding = Some(GuidedDecodingOptions {
                        structural_tag: Some(tag.clone()),
                        ..Default::default()
                    });
                    let outputs =
                        tokio::time::timeout(Duration::from_secs(5), collect(&engine, request))
                            .await
                            .unwrap();
                    let [Ok(first), Ok(last)] = outputs.as_slice() else {
                        panic!("expected one token and a stop, got {outputs:?}");
                    };
                    assert_eq!(first.token_ids, [fake::FIRST_TOKEN]);
                    assert!(first.extra_args.is_none());
                    assert!(first.finish_reason.is_none());
                    assert_eq!(last.token_ids, [fake::EOS_TOKEN]);
                    assert_eq!(last.finish_reason, Some(FinishReason::Stop));
                    let sent = std::mem::take(&mut *server.fake.0.requests.lock().unwrap());
                    assert_eq!(sent.len(), 1);
                    assert_eq!(
                        sent[0].guided.as_ref().unwrap().guide,
                        Some(pb::guided_decoding::Guide::StructuralTag(tag.to_string()))
                    );
                }
            }
            engine.cleanup().await.unwrap();
        } else {
            assert!(
                result
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("GUIDED_DECODING_MODE_STRUCTURAL_TAG")
            );

            // Plain registration is valid, but a tag must still fail before Generate.
            let engine = discover_and_start(&server, AGG).await;
            let mut request = request();
            request.sampling_options.guided_decoding = Some(GuidedDecodingOptions {
                structural_tag: Some(hermes_tag(&ToolChoice::Auto, true, "Rome")),
                ..Default::default()
            });
            let outputs = tokio::time::timeout(Duration::from_secs(5), collect(&engine, request))
                .await
                .unwrap();
            assert_backend(
                outputs[0].as_ref().expect_err("unavailable structural tag"),
                BackendError::InvalidArgument,
            );
            assert!(server.fake.requests().is_empty());
            engine.cleanup().await.unwrap();
        }
    }
}

#[tokio::test]
async fn json_guides_reach_the_engine_but_backend_overrides_choices_and_regex_do_not() {
    use pb::GuidedDecodingMode::{Choice, JsonObject, JsonSchema, Regex};
    let fake = FakeEngine::new(AGG);
    let mut model = model_with_guide_and_cache_salt(JsonObject);
    model
        .generation
        .as_mut()
        .unwrap()
        .guided_decoding
        .as_mut()
        .unwrap()
        .modes
        .extend([Choice as i32, JsonSchema as i32, Regex as i32]);
    *fake.0.model_info.lock().unwrap() = model;
    let server = FakeServer::start(fake).await;
    let engine = discover_and_start(&server, AGG).await;
    let mut request = request();
    let send = |request| tokio::time::timeout(Duration::from_secs(5), collect(&engine, request));
    request.routing_mut().cache_namespace = Some("tenant".into());
    for options in [
        GuidedDecodingOptions {
            choice: Some(vec!["A".into(), "B".into()]),
            ..Default::default()
        },
        GuidedDecodingOptions {
            json: Some(json!({"type":"object"})),
            backend: Some(String::new()),
            ..Default::default()
        },
        GuidedDecodingOptions {
            regex: Some("A+".into()),
            ..Default::default()
        },
    ] {
        request.sampling_options.guided_decoding = Some(options);
        let outputs = send(request.clone()).await.expect("rejection");
        assert_backend(
            outputs[0].as_ref().expect_err("unsupported guide"),
            BackendError::InvalidArgument,
        );
    }
    assert!(server.fake.requests().is_empty());
    let schema = json!({"type":"object","required":["answer"]});
    request.sampling_options.guided_decoding = Some(GuidedDecodingOptions {
        json: Some(schema.clone()),
        ..Default::default()
    });
    let outputs = send(request.clone()).await.expect("schema");
    assert_eq!(
        outputs[0].as_ref().unwrap().extra_args.as_deref(),
        Some(&json!({"immediate_json":true}))
    );
    assert_eq!(
        outputs.last().unwrap().as_ref().unwrap().finish_reason,
        Some(FinishReason::Stop)
    );
    request.sampling_options.guided_decoding = Some(GuidedDecodingOptions {
        json: Some(serde_json::json!({"type":"object"})),
        ..Default::default()
    });
    let outputs = send(request).await.expect("completion");
    assert_eq!(
        outputs.last().unwrap().as_ref().unwrap().finish_reason,
        Some(FinishReason::Stop)
    );
    let sent = server.fake.requests();
    assert_eq!(sent.len(), 2);
    assert_eq!(
        sent[0].guided.as_ref().unwrap().guide,
        Some(pb::guided_decoding::Guide::JsonSchema(schema.to_string()))
    );
    for rpc in &sent {
        assert_eq!(
            rpc.kv.as_ref().unwrap().cache_salt.as_deref(),
            Some("tenant")
        );
        assert!(rpc.guided.as_ref().unwrap().backend.is_empty());
    }
    assert_eq!(
        sent[1].guided,
        Some(pb::GuidedDecoding {
            guide: Some(pb::guided_decoding::Guide::JsonObject(
                pb::JsonObjectConstraint {}
            )),
            ..Default::default()
        })
    );
}

#[tokio::test]
async fn a_guided_decode_preserves_the_session_and_salt_even_on_rejection() {
    use pb::GuidedDecodingMode::{Choice, JsonObject};

    for mode in [Choice, JsonObject] {
        let fake = FakeEngine::new(DECODE);
        *fake.0.model_info.lock().unwrap() = model_with_guide_and_cache_salt(mode);
        let server = FakeServer::start(fake).await;
        let engine = discover_and_start(&server, DECODE).await;
        let (mut request, kv) = namespaced_decode_request(Some("tenant"));
        request.stop_conditions.max_tokens = Some(7);
        request.require_reasoning = true;
        request.sampling_options.guided_decoding = Some(GuidedDecodingOptions {
            json: Some(json!({"type":"object"})),
            ..Default::default()
        });

        let outputs = tokio::time::timeout(Duration::from_secs(5), collect(&engine, request))
            .await
            .expect("decode or cleanup");
        let sent = server.fake.requests();
        assert_eq!(sent.len(), 1);
        assert_eq!(sent[0].kv, Some(kv));
        let budget = sent[0].stopping.as_ref().unwrap().max_tokens;
        if mode == JsonObject {
            assert_eq!(
                outputs.last().unwrap().as_ref().unwrap().finish_reason,
                Some(FinishReason::Stop)
            );
            assert_eq!(budget, Some(7));
            assert_eq!(
                sent[0].guided.as_ref().unwrap().guide,
                Some(pb::guided_decoding::Guide::JsonObject(
                    pb::JsonObjectConstraint {}
                ))
            );
        } else {
            let [Err(error)] = outputs.as_slice() else {
                panic!("expected only the guide rejection, got {outputs:?}");
            };
            assert_backend(error, BackendError::InvalidArgument);
            assert_eq!(
                error.message(),
                "engine does not advertise guided decoding mode GUIDED_DECODING_MODE_JSON_OBJECT"
            );
            assert_eq!(budget, Some(1));
            assert!(sent[0].guided.is_none());
        }
    }
}

#[tokio::test]
async fn split_schema_and_tag_rejections_send_one_cleanup_for_the_original_session() {
    use pb::GuidedDecodingMode::{Choice, JsonSchema, StructuralTag};
    use pb::guided_decoding::Guide;
    for mode in [JsonSchema, StructuralTag] {
        for supported in [true, false] {
            let fake = FakeEngine::new(DECODE);
            *fake.0.model_info.lock().unwrap() =
                model_with_guide_and_cache_salt(if supported { mode } else { Choice });
            let server = FakeServer::start(fake).await;
            let mut config = options(&server.endpoint);
            config.worker.disaggregation_mode = DECODE;
            config.transport = transport();
            config.transport.max_message_size_bytes = NonZeroUsize::new(4096).unwrap();
            let (engine, _) = discover(config).await.unwrap();
            engine.start(0).await.unwrap();

            // Only the enum value changes across the transport size limit.
            for city in ["Rome", &"x".repeat(5000)] {
                let (mut request, kv) = namespaced_decode_request(Some("tenant"));
                request.stop_conditions.max_tokens = Some(7);
                let mut guided = GuidedDecodingOptions::default();
                let expected = if mode == JsonSchema {
                    let schema = json!({"type":"string","enum":[city]});
                    guided.json = Some(schema.clone());
                    Guide::JsonSchema(schema.to_string())
                } else {
                    let tag = hermes_tag(&ToolChoice::Required, false, city);
                    guided.structural_tag = Some(tag.clone());
                    Guide::StructuralTag(tag.to_string())
                };
                request.sampling_options.guided_decoding = Some(guided);
                let outputs =
                    tokio::time::timeout(Duration::from_secs(5), collect(&engine, request))
                        .await
                        .expect("decode or cleanup");
                let sent = std::mem::take(&mut *server.fake.0.requests.lock().unwrap());
                assert_eq!(sent.len(), 1);
                assert_eq!(sent[0].kv, Some(kv));
                let budget = sent[0].stopping.as_ref().unwrap().max_tokens;
                if supported && city == "Rome" {
                    assert_eq!(
                        outputs.last().unwrap().as_ref().unwrap().finish_reason,
                        Some(FinishReason::Stop)
                    );
                    assert_eq!(budget, Some(7));
                    assert_eq!(sent[0].guided.as_ref().unwrap().guide, Some(expected));
                } else {
                    let [Err(error)] = outputs.as_slice() else {
                        panic!("expected only the local rejection, got {outputs:?}");
                    };
                    assert_backend(error, BackendError::InvalidArgument);
                    let reason = if supported {
                        "exceeds the 4096-byte limit"
                    } else {
                        mode.as_str_name()
                    };
                    assert!(error.message().contains(reason), "{error}");
                    assert_eq!(budget, Some(1));
                    assert!(sent[0].guided.is_none());
                }
            }
            engine.cleanup().await.unwrap();
        }
    }
}

#[tokio::test]
async fn an_oversized_json_request_attempts_cleanup_once_and_returns_the_size_error() {
    let fake = FakeEngine::new(DECODE);
    *fake.0.model_info.lock().unwrap() =
        model_with_guide_and_cache_salt(pb::GuidedDecodingMode::JsonObject);
    let server = FakeServer::start(fake).await;
    let mut options = options(&server.endpoint);
    options.worker.disaggregation_mode = DECODE;
    options.transport = transport();
    options.transport.max_message_size_bytes = NonZeroUsize::new(4096).unwrap();
    let (engine, _) = discover(options).await.unwrap();
    engine.start(0).await.unwrap();

    // A cleanup must also fit. Its size error must not replace the original rejection.
    let (mut request, _) = namespaced_decode_request(Some("tenant"));
    request.token_ids = Arc::new(vec![u32::MAX; 1024]);
    request.sampling_options.guided_decoding = Some(GuidedDecodingOptions {
        json: Some(json!({"type":"object"})),
        backend: Some(String::new()),
        ..Default::default()
    });
    let outputs = tokio::time::timeout(Duration::from_secs(5), collect(&engine, request))
        .await
        .expect("local rejection");
    let [Err(error)] = outputs.as_slice() else {
        panic!("expected guide rejection")
    };
    assert_backend(error, BackendError::InvalidArgument);
    assert_eq!(
        error.message(),
        "LPX does not support a guided decoding backend override"
    );
    assert!(server.fake.requests().is_empty());

    let (mut request, kv) = namespaced_decode_request(Some("tenant"));
    // The one-token cleanup keeps the prompt and session but omits the stops.
    request.stop_conditions.stop_token_ids = Some((0..1024).collect());
    request.sampling_options.guided_decoding = Some(GuidedDecodingOptions {
        json: Some(json!({"type":"object"})),
        ..Default::default()
    });
    let outputs = tokio::time::timeout(Duration::from_secs(5), collect(&engine, request))
        .await
        .expect("cleanup");
    let [Err(error)] = outputs.as_slice() else {
        panic!("expected only the size rejection, got {outputs:?}");
    };
    assert_backend(error, BackendError::InvalidArgument);
    assert!(error.message().contains("exceeds the 4096-byte limit"));
    let sent = server.fake.requests();
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].kv, Some(kv));
    assert_eq!(sent[0].stopping.as_ref().unwrap().max_tokens, Some(1));
    assert!(sent[0].guided.is_none());

    // Each of these IDs fits in one byte. The upper bound alone would
    // incorrectly reject this request.
    let (mut request, _) = namespaced_decode_request(Some("tenant"));
    request.token_ids = Arc::new(vec![1; 1024]);
    let outputs = tokio::time::timeout(Duration::from_secs(5), collect(&engine, request))
        .await
        .expect("decode");
    assert_eq!(
        outputs.last().unwrap().as_ref().unwrap().finish_reason,
        Some(FinishReason::Stop)
    );
    assert_eq!(server.fake.requests().len(), 2);
}

/// The client sees a failed RPC both before and after the server claims
/// the session. Neither case permits a second handoff.
#[tokio::test]
async fn a_failed_cleanup_preserves_cancellation_or_rejection_without_replay() {
    for behavior in [
        Behavior::RefuseHandoff,
        Behavior::LoseHandoffReply,
        Behavior::ExpiredHandoff,
    ] {
        for cancelled in [false, true] {
            let fake = FakeEngine::new(DECODE).with_behavior(behavior);
            *fake.0.model_info.lock().unwrap() =
                model_with_guide_and_cache_salt(pb::GuidedDecodingMode::JsonObject);
            let server = FakeServer::start(fake).await;
            let engine = discover_and_start(&server, DECODE).await;
            let (mut request, kv) = namespaced_decode_request(Some("tenant"));
            let context = dynamo_backend_common::testing::mock_context();
            let mut guide = GuidedDecodingOptions::default();
            if cancelled {
                context.stop_generating();
                guide.json = Some(json!({"type":"object"}));
            } else {
                guide.structural_tag = Some(hermes_tag(&ToolChoice::Required, false, "Rome"));
            }
            request.sampling_options.guided_decoding = Some(guide);
            let mut stream =
                tokio::time::timeout(Duration::from_secs(5), open(&engine, request, context))
                    .await
                    .expect("cleanup dispatch");
            let terminal = next_within(&mut stream).await;
            if cancelled {
                assert_eq!(
                    terminal.unwrap().finish_reason,
                    Some(FinishReason::Cancelled)
                );
            } else {
                let error = terminal.expect_err("local rejection");
                assert_backend(&error, BackendError::InvalidArgument);
                assert!(
                    error
                        .message()
                        .contains("GUIDED_DECODING_MODE_STRUCTURAL_TAG")
                );
            }
            assert!(stream.next().await.is_none());
            let sent = server.fake.requests();
            assert_eq!(sent.len(), 1);
            assert_eq!(sent[0].stopping.as_ref().unwrap().max_tokens, Some(1));
            assert!(sent[0].guided.is_none());
            assert_eq!(sent[0].kv, Some(kv.clone()));
            let claimed = server.fake.0.claimed_sessions.lock().unwrap();
            if matches!(behavior, Behavior::LoseHandoffReply) {
                assert_eq!(*claimed, [kv.session.unwrap().session_id]);
            } else {
                assert!(claimed.is_empty());
            }
        }
    }
}

#[tokio::test]
async fn an_ambiguous_guided_dispatch_never_sends_a_second_handoff() {
    let fake = FakeEngine::new(DECODE).with_behavior(Behavior::LoseHandoffReply);
    *fake.0.model_info.lock().unwrap() =
        model_with_guide_and_cache_salt(pb::GuidedDecodingMode::JsonObject);
    let server = FakeServer::start(fake).await;
    let engine = discover_and_start(&server, DECODE).await;
    let (mut request, kv) = namespaced_decode_request(Some("tenant"));
    request.sampling_options.guided_decoding = Some(GuidedDecodingOptions {
        json: Some(json!({"type":"object"})),
        ..Default::default()
    });
    let context = dynamo_backend_common::testing::mock_context();
    let result = tokio::time::timeout(
        Duration::from_secs(5),
        engine.generate(request, GenerateContext::new(context, None)),
    )
    .await
    .expect("dispatch");
    let Err(error) = result else {
        panic!("expected a retryable dispatch error")
    };
    assert!(error.message().contains("ambiguous dispatch"));
    let sent = server.fake.requests();
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].kv, Some(kv));
    assert!(sent[0].guided.is_some());
}

/// A local rejection still dispatches the handoff, then drops the stream
/// without waiting for tokens or for the frontend to consume the error.
#[tokio::test]
async fn a_rejected_decode_leg_still_dispatches_its_handoff() {
    rejected_decode_case(None).await;
    rejected_decode_case(Some("tenant")).await;
}

async fn rejected_decode_case(namespace: Option<&str>) {
    let fake = FakeEngine::new(DECODE).with_behavior(Behavior::HangBeforeFirstToken);
    *fake.0.model_info.lock().unwrap() = model_with_cache_salt(namespace.is_some());
    let server = FakeServer::start(fake).await;
    let engine = discover_and_start(&server, DECODE).await;
    let context = dynamo_backend_common::testing::mock_context();
    let (mut request, kv) = namespaced_decode_request(namespace);
    request.output_options.logprobs = Some(1);
    request.routing_mut().lora_name = Some("adapter".to_string());
    let token_ids = request.token_ids.clone();
    let mut stream = open(&engine, request, context.clone()).await;
    server.fake.wait_for_drop(context.id()).await;
    let error = next_within(&mut stream).await.expect_err("local rejection");
    assert_backend(&error, BackendError::InvalidArgument);
    assert_eq!(
        error.message(),
        "logprobs are not supported by the LPX sidecar"
    );
    assert!(stream.next().await.is_none());

    assert_eq!(
        server.fake.requests(),
        [pb::GenerateRequest {
            request_id: context.id().to_string(),
            input: Some(pb::generate_request::Input::TokenIds(pb::TokenIds {
                ids: token_ids.as_ref().clone(),
            })),
            kv: Some(kv),
            sampling: Some(pb::SamplingParams {
                num_sequences: Some(1),
                ..Default::default()
            }),
            stopping: Some(pb::StoppingOptions {
                max_tokens: Some(1),
                ..Default::default()
            }),
            ..Default::default()
        }]
    );
}

#[tokio::test]
async fn an_unsupported_cache_namespace_prevents_decode_and_cleanup_dispatch() {
    for model in [fake::model_info(), model_with_cache_salt(false)] {
        let fake = FakeEngine::new(DECODE);
        *fake.0.model_info.lock().unwrap() = model;
        let server = FakeServer::start(fake).await;
        let engine = discover_and_start(&server, DECODE).await;
        let (request, _) = namespaced_decode_request(Some("tenant"));
        let outputs = collect(&engine, request).await;
        let [Err(error)] = outputs.as_slice() else {
            panic!("expected only the namespace rejection, got {outputs:?}");
        };
        assert_backend(error, BackendError::InvalidArgument);
        assert_eq!(
            error.message(),
            "cache namespace isolation is not supported by lpx-test"
        );
        assert!(server.fake.requests().is_empty(), "unexpected Generate");
    }
}

#[tokio::test]
async fn a_rejected_decode_leg_returns_its_error_when_cleanup_dispatch_times_out() {
    let fake = FakeEngine::new(DECODE).with_behavior(Behavior::NeverOpens);
    let server = FakeServer::start(fake).await;
    let engine = started(&server, DECODE).await;
    let context = dynamo_backend_common::testing::mock_context();
    let mut request = decode_request();
    request.output_options.logprobs = Some(1);
    let expected_error =
        crate::convert::build_generate_request(&request, context.id(), &discovered(DECODE))
            .expect_err("logprobs are unsupported");

    tokio::time::pause();
    let dispatch = open(&engine, request, context);
    tokio::pin!(dispatch);
    let waiting_since = std::time::Instant::now();
    while server.fake.requests().is_empty() {
        assert!(
            waiting_since.elapsed() < Duration::from_secs(5),
            "Generate was sent"
        );
        assert!(futures::poll!(&mut dispatch).is_pending());
        // Keep the runtime runnable so networking cannot advance paused time.
        tokio::task::yield_now().await;
    }

    tokio::time::advance(crate::client::RPC_TIMEOUT).await;
    let mut stream = tokio::time::timeout(Duration::from_secs(1), dispatch)
        .await
        .expect("cleanup dispatch stops at its deadline");
    let error = next_within(&mut stream).await.expect_err("local rejection");
    assert_backend(&error, BackendError::InvalidArgument);
    assert_eq!(error.to_string(), expected_error.to_string());
    assert!(stream.next().await.is_none());
}

#[tokio::test]
async fn a_cancelled_decode_leg_finishes_when_cleanup_dispatch_times_out() {
    let fake = FakeEngine::new(DECODE).with_behavior(Behavior::NeverOpens);
    let server = FakeServer::start(fake).await;
    let engine = started(&server, DECODE).await;
    let context = dynamo_backend_common::testing::mock_context();
    context.stop_generating();

    tokio::time::pause();
    let dispatch = open(&engine, decode_request(), context);
    tokio::pin!(dispatch);
    let waiting_since = std::time::Instant::now();
    while server.fake.requests().is_empty() {
        assert!(
            waiting_since.elapsed() < Duration::from_secs(5),
            "Generate was sent"
        );
        assert!(futures::poll!(&mut dispatch).is_pending());
        // Keep the runtime runnable so networking cannot advance paused time.
        tokio::task::yield_now().await;
    }

    tokio::time::advance(crate::client::RPC_TIMEOUT).await;
    let mut stream = tokio::time::timeout(Duration::from_secs(1), dispatch)
        .await
        .expect("cleanup dispatch stops at its deadline");
    let terminal = next_within(&mut stream).await.expect("terminal");
    assert_eq!(terminal.finish_reason, Some(FinishReason::Cancelled));
    assert!(stream.next().await.is_none());
    let sent = server.fake.requests();
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].stopping.as_ref().unwrap().max_tokens, Some(1));
}

// ---------------------------------------------------------------------------
// Abort
// ---------------------------------------------------------------------------

#[tokio::test]
async fn abort_is_sent_with_the_request_id() {
    let server = FakeServer::start(FakeEngine::new(AGG)).await;
    let engine = started(&server, AGG).await;
    let context = dynamo_backend_common::testing::mock_context();
    let request_id = context.id().to_string();
    engine.abort(context).await;
    assert_eq!(
        server.fake.0.aborts.lock().unwrap().as_slice(),
        [request_id]
    );
}

// ---------------------------------------------------------------------------
// Decode-leg cancellation. Aggregated cancellation and cleanup belong to the
// testkit's wire baseline, which runs them for the LPX sidecar.
// ---------------------------------------------------------------------------

/// The frontend dispatches a decode leg whose prefill finished even after the
/// client left, and only that leg's `Generate` releases the prefill worker's
/// blocks. Known cancellation before dispatch uses a one-token cleanup;
/// cancellation after dispatch cannot reduce the budget already sent. Once the
/// engine has the cleanup, the sidecar drops the stream without waiting for a token.
#[tokio::test]
async fn a_decode_leg_cancelled_before_dispatch_is_still_sent() {
    cancelled_decode_case(None).await;
    cancelled_decode_case(Some("tenant")).await;
}

async fn cancelled_decode_case(namespace: Option<&str>) {
    let fake = FakeEngine::new(DECODE).with_behavior(Behavior::HangBeforeFirstToken);
    *fake.0.model_info.lock().unwrap() = model_with_cache_salt(namespace.is_some());
    let server = FakeServer::start(fake).await;
    let engine = discover_and_start(&server, DECODE).await;
    let context = dynamo_backend_common::testing::mock_context();
    context.stop_generating();
    let (request, kv) = namespaced_decode_request(namespace);
    let mut stream = open(&engine, request, context.clone()).await;
    let terminal = next_within(&mut stream).await.expect("terminal");
    assert_eq!(terminal.finish_reason, Some(FinishReason::Cancelled));
    let sent = server.fake.requests();
    assert_eq!(sent.len(), 1, "Generate was sent");
    assert_eq!(sent[0].kv, Some(kv));
    let stopping = sent[0].stopping.as_ref().expect("stopping");
    assert_eq!(stopping.max_tokens, Some(1));
    assert_eq!(stopping.min_tokens, None);
    server.fake.wait_for_drop(context.id()).await;
}

/// A cancellation that arrives while `Generate` is in flight must not abandon
/// a decode leg the engine may already hold. Shutdown still wins.
#[tokio::test]
async fn a_cancelled_decode_dispatch_is_not_abandoned_mid_flight() {
    for guided in [false, true] {
        let fake = FakeEngine::new(DECODE).with_behavior(Behavior::NeverOpens);
        *fake.0.model_info.lock().unwrap() =
            model_with_guide_and_cache_salt(pb::GuidedDecodingMode::JsonObject);
        let server = FakeServer::start(fake).await;
        let engine = Arc::new(discover_and_start(&server, DECODE).await);
        let context = dynamo_backend_common::testing::mock_context();
        let mut request = decode_request();
        if guided {
            request.sampling_options.guided_decoding = Some(GuidedDecodingOptions {
                json: Some(json!({"type":"object"})),
                ..Default::default()
            });
        }
        let mut dispatch = tokio::spawn({
            let engine = Arc::clone(&engine);
            let context = context.clone();
            async move {
                engine
                    .generate(request, GenerateContext::new(context, None))
                    .await
            }
        });
        while server.fake.requests().is_empty() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        context.stop_generating();

        assert!(
            tokio::time::timeout(Duration::from_millis(50), &mut dispatch)
                .await
                .is_err(),
            "cancellation must leave the handoff pending until shutdown"
        );
        engine.cleanup().await.expect("cleanup");
        let mut stream = tokio::time::timeout(Duration::from_secs(5), dispatch)
            .await
            .expect("shutdown releases the dispatch")
            .expect("dispatch task")
            .expect("generate");
        let terminal = next_within(&mut stream).await.expect("terminal");
        assert_eq!(terminal.finish_reason, Some(FinishReason::Cancelled));
    }
}

// ---------------------------------------------------------------------------
// Trace metadata
// ---------------------------------------------------------------------------

#[tokio::test]
async fn trace_context_rides_in_generate_metadata() {
    let server = FakeServer::start(FakeEngine::new(AGG)).await;
    let engine = started(&server, AGG).await;
    collect(&engine, request()).await;
    let recorded = server.fake.0.metadata.lock().unwrap().pop().unwrap();
    assert!(recorded.is_empty());
    // Only the request span has the trace fields this layer requires.
    let subscriber = tracing_subscriber::registry().with(
        dynamo_runtime::logging::DistributedTraceIdLayer.with_filter(
            tracing_subscriber::filter::filter_fn(|metadata| metadata.name() == "handle_payload"),
        ),
    );
    let _default = tracing::subscriber::set_default(subscriber);
    let traceparent = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01";
    for (tracestate, expected) in [
        ("vendor=value", Some("vendor=value")),
        ("caf\u{e9}=1", None),
    ] {
        let span = tracing::info_span!(
            "handle_payload",
            trace_id = "0af7651916cd43dd8448eb211c80319c",
            span_id = "b7ad6b7169203331",
            tracestate,
        );
        collect(&engine, request()).instrument(span).await;
        let recorded = server.fake.0.metadata.lock().unwrap().pop().unwrap();
        assert_eq!(
            recorded.get("traceparent").map(String::as_str),
            Some(traceparent)
        );
        assert_eq!(recorded.get("tracestate").map(String::as_str), expected);
    }
}
